// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file ClusterJudge.h
/// \brief A track judged cluster by cluster by a trained model, in place of the
///        follow's trim: each cluster's chance to belong to the track from how
///        well it fits the rest of it, the least likely one dropped while it is
///        below the model's cut, the rest fitted and judged again
///        (`fit`, `searchSides`, `fill`, `drop`): the host's and a device's.

#ifndef GTRK_TRACKING_CLUSTERJUDGE_H_
#define GTRK_TRACKING_CLUSTERJUDGE_H_

#include "GenericTracking/Base/DenseSolve.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/FollowedTrackInputs.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/ShapeLikelihood.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "GPUCommonMath.h"

#include <cfloat>
#include <cstddef>
#include <cstdint>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#endif

namespace o2::gtrk
{

/// What the judge found about a track's clusters, which the score after the
/// follow reads behind its own inputs. A cluster's doubt is 1 less the chance
/// that it belongs to the track, the sum that of -log(chance).
struct TrackDoubts {
  float worst = 0.F;       ///< the largest doubt of the clusters left
  float sum = 0.F;         ///< the clusters left
  float worstBefore = 0.F; ///< the largest doubt before any was dropped
  float sumBefore = 0.F;
  float dropped = 0.F; ///< the number of clusters dropped
};
inline constexpr std::uint32_t kNTrackDoubts = sizeof(TrackDoubts) / sizeof(float);

namespace cluster_judge
{

/// Each pass's filtered states of a fit of at most \a K measurements, by
/// measurement: what the outward pass holds after each (those inside it and
/// itself), and the inward one. A fit's observer (`NoFitObserver`).
template <std::uint32_t K>
struct PassStates {
  struct Entry {
    BoundParameters state;
    CovarianceFactors factors;
    o2::gtrk::detail::PassReference reference;
    bool set = false;
  };
  Entry* outward = nullptr; ///< \a K of them
  Entry* inward = nullptr;

  GPUhdi() void operator()(PropagationDirection /*direction*/, std::int32_t /*index*/, Scalar /*chi2*/) const {}
  GPUhdi() void state(PropagationDirection direction, std::int32_t index, const BoundParameters& state, const CovarianceFactors& factors, const o2::gtrk::detail::PassReference& reference) const
  {
    auto& entry = (direction == PropagationDirection::kForward ? outward : inward)[index];
    entry.state = state;
    entry.factors = factors;
    entry.reference = reference;
    entry.set = true;
  }
};

/// One side's prediction against the cluster (`FollowStage::rowEvidence`): all
/// 0 where that side has no state.
struct SideEvidence {
  float window = 0.F;
  float found = 0.F;   ///< the cluster passes the gate
  float passing = 0.F; ///< the free rows passing it, the cluster among them
  float chi2 = 0.F;
  float determinant = 0.F; ///< of the innovation covariance [cm^4]
  float logSize = 0.F;     ///< `logSizeRatioAlong`
  float density = 0.F;     ///< the layer's rows in the track's time box [1/cm^2]
};

/// How well a cluster fits the rest of its track, predicted without its own
/// update.
struct ClusterEvidence {
  SideEvidence before; ///< from the clusters inside it
  SideEvidence after;  ///< from those outside it
  float bothChi2 = -1.F;
  float bothSqrtDet = -1.F; ///< [cm^2]
  std::uint8_t layer = 0U;
  std::uint8_t part = 0U;  ///< 0 the road, 1 the inward follow, 2 the outward one
  std::uint8_t sides = 0U; ///< `bothChi2`'s: 1 the clusters inside it, 2 those outside it
};

/// What the model reads of a cluster itself, but for its layer: `SideEvidence`
/// of both sides, the prediction from both and which part of the track it is.
inline constexpr std::uint32_t kNClusterValues = 20U;

/// The fewest clusters the judge leaves a track: without one of them the rest
/// still determine a state to judge it with (`kPassStart`).
inline constexpr std::uint32_t kFewestClusters = static_cast<std::uint32_t>(o2::gtrk::detail::kPassStart) + 1U;

/// A track's clusters, innermost first: the first \a inward the inward
/// follow's, the last \a outward the outward one's.
template <DetectorLayout Det>
struct JudgedRows {
  ClusterList<maxChainLayers<Det>> rows{};
  std::uint32_t count = 0U;
  std::uint32_t inward = 0U;
  std::uint32_t outward = 0U;
};

/// Track \a track of \a tracks as it is.
template <DetectorLayout Det, typename Tracks>
[[nodiscard]] GPUhdi() JudgedRows<Det> judgedRowsOf(const Tracks& tracks, std::uint32_t track)
{
  return {.rows = tracks.clusters[track], .count = tracks.count[track], .inward = tracks.addedInward[track], .outward = tracks.addedOutward[track]};
}

/// \a from without its cluster \a place.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() JudgedRows<Det> withoutRow(const JudgedRows<Det>& from, std::uint32_t place)
{
  using Rows = ClusterList<maxChainLayers<Det>>;
  JudgedRows<Det> next;
  next.count = from.count - 1U;
  next.inward = from.inward - (place < from.inward ? 1U : 0U);
  next.outward = from.outward - (place >= from.count - from.outward ? 1U : 0U);
  for (std::uint32_t i = 0; i < maxChainLayers<Det>; ++i) {
    next.rows.index[i] = i < next.count ? from.rows.index[i < place ? i : i + 1U] : Rows::kNoCluster;
  }
  return next;
}

/// What a track is judged with: its iteration's parameters, the mask its follow
/// read and what the follow's searches read.
template <DetectorLayout Det>
struct Judging {
  const IterationParameters<Det>* parameters = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  const std::uint8_t* used = nullptr;
  const std::uint32_t* maxCandidateWidthPS = nullptr;
  SensorCellsView cells;
  follow::LayerOccupancy occupancy{};
};

namespace detail
{

/// The time box of \a track's clusters but the one at \a without, of at least two.
template <DetectorLayout Det, typename Columns>
[[nodiscard]] GPUhdi() TimeEstPS timeBoxWithout(const Columns& measurements, const JudgedRows<Det>& track, std::uint32_t without)
{
  const std::uint32_t first = without == 0U ? 1U : 0U;
  auto box = timeBoxAt(measurements, track.rows.index[first]);
  for (std::uint32_t i = first + 1U; i < track.count; ++i) {
    if (i != without) {
      box += timeBoxAt(measurements, track.rows.index[i]);
    }
  }
  return box;
}

/// Both sides' evidence of cluster \a i of \a track, whose fit left \a states,
/// into \a out, which has its layer. The lanes of \a group search together, and
/// the first writes.
template <DetectorLayout Det, bool Shape, typename Group>
GPUhdi() void readSides(const Judging<Det>& in, const JudgedRows<Det>& track, const PassStates<maxChainLayers<Det>>& states, std::uint32_t i, ClusterEvidence& out, const Group& group)
{
  using Stage = FollowStage<Det, Shape>;
  const Stage search{in.parameters, in.frame, in.geometry, in.propagator, typename Stage::TrackView{}, in.used, in.maxCandidateWidthPS, in.cells, nullptr, true, nullptr, 0U};
  const auto& measurements = in.frame->measurements();
  const std::uint32_t row = track.rows.index[i];
  const auto layer = static_cast<LayerID>(out.layer);
  const auto box = timeBoxWithout<Det>(measurements, track, i);
  for (const auto direction : {PropagationDirection::kForward, PropagationDirection::kBackward}) {
    const bool forward = direction == PropagationDirection::kForward;
    if (forward ? i == 0U : i + 1U == track.count) {
      continue;
    }
    const auto& from = forward ? states.outward[i - 1U] : states.inward[i + 1U];
    if (!from.set) {
      continue;
    }
    const auto seen = search.rowEvidence(from.state, from.factors, layer, box, direction, row, group);
    if (group.lane() != 0U) {
      continue;
    }
    auto& into = forward ? out.before : out.after;
    into.window = seen.window ? 1.F : 0.F;
    into.found = seen.found ? 1.F : 0.F;
    into.passing = static_cast<float>(seen.passing);
    into.chi2 = seen.chi2;
    into.determinant = seen.determinant;
    if (seen.window) {
      into.density = follow::layerDensity(in.occupancy, layer, seen.box);
    }
    if (seen.found && in.frame->shapes() != nullptr) {
      Scalar along[3]{};
      unitDirectionOf(seen.phi, seen.theta, along);
      into.logSize = logSizeRatioAlong<Det>(*in.frame->shapes(), *in.geometry, measurements, row, layer, along);
    }
  }
}

/// The symmetric \a a inverted in place; false where it is not positive
/// definite.
[[nodiscard]] GPUhdi() bool invert(ExactScalar (&a)[kNBoundParams][kNBoundParams])
{
  const dense::MatrixView<ExactScalar> factor{.data = &a[0][0], .stride = kNBoundParams};
  if (!dense::choleskyFactor(factor, kNBoundParams)) {
    return false;
  }
  ExactScalar inverse[kNBoundParams][kNBoundParams]{};
  dense::choleskyInverse(factor, kNBoundParams, dense::MatrixView<ExactScalar>{.data = &inverse[0][0], .stride = kNBoundParams});
  for (std::uint32_t row = 0; row < kNBoundParams; ++row) {
    for (std::uint32_t column = 0; column < kNBoundParams; ++column) {
      a[row][column] = inverse[row][column];
    }
  }
  return true;
}

/// The inverse of the covariance \a factors stand for, U^-T D^-1 U^-1, into
/// \a information; false where that is not positive. From the factors: the
/// covariance multiplied out and inverted would amplify their rounding by its
/// conditioning.
[[nodiscard]] GPUhdi() bool informationOf(const CovarianceFactors& factors, ExactScalar (&information)[kNBoundParams][kNBoundParams])
{
  if (!positiveDiagonal(factors)) {
    return false;
  }
  // The inverse of U, unit upper triangular as U is, column by column.
  ExactScalar inverse[kNBoundParams][kNBoundParams]{};
  for (std::uint32_t column = 0; column < kNBoundParams; ++column) {
    inverse[column][column] = 1.;
    for (std::uint32_t row = column; row-- > 0U;) {
      for (std::uint32_t k = row + 1U; k <= column; ++k) {
        inverse[row][column] -= static_cast<ExactScalar>(factors.upper[o2::gtrk::detail::strictUpperIndex(row, k)]) * inverse[k][column];
      }
    }
  }
  for (std::uint32_t a = 0; a < kNBoundParams; ++a) {
    for (std::uint32_t b = 0; b < kNBoundParams; ++b) {
      information[a][b] = 0.;
      for (std::uint32_t k = 0; k <= (a < b ? a : b); ++k) {
        information[a][b] += inverse[k][a] * inverse[k][b] / static_cast<ExactScalar>(factors.diagonal[k]);
      }
    }
  }
  return true;
}

/// The material of a fit of a track's clusters.
using FitSpan = o2::gtrk::detail::SpanMaterial<o2::gtrk::detail::LinkSteps>;

/// \a from, a pass's state in \a direction on the measurement before \a at of
/// the \a count of \a chain, carried to \a at as the pass's step is
/// (`filterStep`, before its update), into \a state and \a factors; false where
/// that fails. A kink the pass took there is not in it: the prediction is what
/// the cluster is judged by. \a material is the fit's; the solve is double, as
/// the pass's.
template <DetectorLayout Det>
[[nodiscard]] GPUdi() bool predictFrom(const Judging<Det>& in, const FitSpan& material, const RowChain<Det>& chain, std::uint32_t at, std::uint32_t count, PropagationDirection direction, const typename PassStates<maxChainLayers<Det>>::Entry& from, BoundTrackState& state, CovarianceFactors& factors)
{
  static_cast<BoundParameters&>(state) = from.state;
  factors = from.factors;
  const auto n = static_cast<std::int32_t>(count);
  const auto index = static_cast<std::int32_t>(at);
  Scalar reference = o2::gtrk::detail::referenceFor(from.reference, n, direction, [&] { return o2::gtrk::detail::leaveOneOutQOverP(in.propagator, *in.geometry, chain, n, index); });
  SolenoidJacobian jacobian;
  StepNoise noise;
  return o2::gtrk::detail::predictStep<false>(in.propagator, *in.geometry, material, chain[index], direction, state, reference, jacobian, noise, 1.F) == PropagationStatus::kOk && transportFactors(jacobian, noise, factors);
}

/// The predictions of measurement \a at of \a chain from the clusters inside
/// it and from those outside it combined, against it: the sum of their
/// informations I = P^-1. Never the filtered state less the cluster's own
/// update, H^T R^-1 H: where the rest says little about the position, what is
/// left is the rounding of the state. Only a side whose clusters determine a
/// state no sooner than with this one (`startPass`) gives that, for the
/// directions the others leave open. In double: the inverses span the squares
/// of cm and of 1/GeV.
/// None where the clusters it rests on, \a at of them inside the measurement
/// and the rest of \a count outside it, are fewer than determine a state
/// (`kPassStart`): what is left of the information is then rounding.
template <DetectorLayout Det>
GPUhdi() void readBoth(const Judging<Det>& in, const FitSpan& material, const RowChain<Det>& chain, std::uint32_t at, std::uint32_t count, const PassStates<maxChainLayers<Det>>& states, ClusterEvidence& out)
{
  const auto m = chain[static_cast<std::int32_t>(at)];
  const auto loc0 = static_cast<ExactScalar>(m.loc0);
  const auto loc1 = static_cast<ExactScalar>(m.loc1);
  const auto r00 = static_cast<ExactScalar>(m.varLoc0);
  const auto r01 = static_cast<ExactScalar>(m.covLoc01);
  const auto r11 = static_cast<ExactScalar>(m.varLoc1);
  ExactScalar information[kNBoundParams][kNBoundParams]{};
  ExactScalar weighted[kNBoundParams]{};
  ExactScalar phiReference = 0.;
  std::uint8_t sides = 0U;
  for (std::uint32_t pass = 0; pass < 2U; ++pass) {
    const bool forward = pass == 0U;
    const auto* const side = forward ? states.outward : states.inward;
    const bool determined = forward ? at > 0U && side[at - 1U].set : at + 1U < count && side[at + 1U].set;
    BoundTrackState state;
    CovarianceFactors factors;
    if (determined) {
      if (!predictFrom(in, material, chain, at, count, forward ? PropagationDirection::kForward : PropagationDirection::kBackward, side[forward ? at - 1U : at + 1U], state, factors)) {
        continue;
      }
    } else if (side[at].set) {
      static_cast<BoundParameters&>(state) = side[at].state;
      factors = side[at].factors;
    } else {
      continue;
    }
    ExactScalar p[kNBoundParams][kNBoundParams]{};
    if (!informationOf(factors, p)) {
      continue;
    }
    ExactScalar x[kNBoundParams]{};
    for (std::uint32_t a = 0; a < kNBoundParams; ++a) {
      x[a] = static_cast<ExactScalar>(state.par[a]);
    }
    if (sides == 0U) {
      phiReference = x[kPhi];
    } else {
      x[kPhi] = phiReference + toPMPiOf(x[kPhi] - phiReference);
    }
    for (std::uint32_t a = 0; a < kNBoundParams; ++a) {
      for (std::uint32_t b = 0; b < kNBoundParams; ++b) {
        weighted[a] += p[a][b] * x[b];
      }
    }
    if (!determined) {
      const ExactScalar rDet = (r00 * r11) - (r01 * r01);
      const ExactScalar w00 = r11 / rDet;
      const ExactScalar w01 = -r01 / rDet;
      const ExactScalar w11 = r00 / rDet;
      weighted[kLoc0] -= (w00 * loc0) + (w01 * loc1);
      weighted[kLoc1] -= (w01 * loc0) + (w11 * loc1);
      p[kLoc0][kLoc0] -= w00;
      p[kLoc0][kLoc1] -= w01;
      p[kLoc1][kLoc0] -= w01;
      p[kLoc1][kLoc1] -= w11;
    }
    for (std::uint32_t a = 0; a < kNBoundParams; ++a) {
      for (std::uint32_t b = 0; b < kNBoundParams; ++b) {
        information[a][b] += p[a][b];
      }
    }
    sides |= static_cast<std::uint8_t>(1U << pass);
  }
  const std::uint32_t support = ((sides & 1U) != 0U ? at : 0U) + ((sides & 2U) != 0U ? count - 1U - at : 0U);
  if (support < static_cast<std::uint32_t>(o2::gtrk::detail::kPassStart) || !invert(information)) {
    return;
  }
  ExactScalar expected[2]{};
  for (std::uint32_t b = 0; b < kNBoundParams; ++b) {
    expected[0] += information[kLoc0][b] * weighted[b];
    expected[1] += information[kLoc1][b] * weighted[b];
  }
  const ExactScalar s00 = information[kLoc0][kLoc0] + r00;
  const ExactScalar s01 = information[kLoc0][kLoc1] + r01;
  const ExactScalar s11 = information[kLoc1][kLoc1] + r11;
  const ExactScalar det = (s00 * s11) - (s01 * s01);
  if (!(det > 0.) || !(information[kLoc0][kLoc0] > 0.) || !(information[kLoc1][kLoc1] > 0.)) {
    return;
  }
  const ExactScalar d0 = loc0 - expected[0];
  const ExactScalar d1 = loc1 - expected[1];
  const ExactScalar chi2 = ((d0 * d0 * s11) - (2. * d0 * d1 * s01) + (d1 * d1 * s00)) / det;
  if (!isFiniteOf(chi2) || chi2 < 0.) {
    return;
  }
  out.bothChi2 = static_cast<float>(chi2);
  out.bothSqrtDet = static_cast<float>(sqrtOf(det));
  out.sides = sides;
}

/// \a evidence as the model reads it. The bounds keep the logarithms finite
/// and the counts and chi2 of rare clusters from setting the inputs' scale.
GPUhdi() void clusterValues(const ClusterEvidence& evidence, float* out)
{
  using o2::gpu::CAMath;
  for (const auto* side : {&evidence.before, &evidence.after}) {
    *out++ = side->window;
    *out++ = side->found;
    *out++ = CAMath::Min(side->passing, 20.F);
    *out++ = CAMath::Min(side->chi2, 100.F);
    *out++ = side->found > 0.F ? logOf(CAMath::Max(side->determinant, 1.e-20F)) : 0.F;
    *out++ = side->logSize;
    *out++ = side->window > 0.F ? logOf(CAMath::Max(side->density, 1.e-12F)) : 0.F;
  }
  const bool both = evidence.sides != 0U;
  *out++ = both ? logOf(CAMath::Max(evidence.bothChi2, 0.F) + 1.e-2F) : 0.F;
  *out++ = both ? logOf(CAMath::Max(evidence.bothSqrtDet, 1.e-20F)) : 0.F;
  *out++ = static_cast<float>(evidence.sides & 1U);
  *out++ = static_cast<float>(evidence.sides >> 1U);
  *out++ = evidence.part == 1U ? 1.F : 0.F;
  *out++ = evidence.part == 2U ? 1.F : 0.F;
}

} // namespace detail

/// The working memory of one track's reading, the caller's: too much for the
/// stack of a device's thread.
template <DetectorLayout Det>
struct ReadScratch {
  PassStates<maxChainLayers<Det>>::Entry outward[maxChainLayers<Det>];
  PassStates<maxChainLayers<Det>>::Entry inward[maxChainLayers<Det>];
  ClusterEvidence evidence[maxChainLayers<Det>];
  TrackFitResult fit;
  [[nodiscard]] GPUhdi() PassStates<maxChainLayers<Det>> states() { return {.outward = outward, .inward = inward}; }
};

/// \a track fitted into \a scratch, and the evidence of its clusters begun:
/// their layers and parts, and where the fit succeeds the prediction from both
/// sides. `searchSides` gives the rest.
template <DetectorLayout Det>
GPUhdi() void fitToJudge(const Judging<Det>& in, const JudgedRows<Det>& track, ReadScratch<Det>& scratch)
{
  for (std::uint32_t i = 0; i < track.count; ++i) {
    scratch.outward[i].set = false;
    scratch.inward[i].set = false;
  }
  const auto states = scratch.states();
  const RowChain<Det> chain{.frame = in.frame, .rows = track.rows.index};
  scratch.fit = fitMeasurements(in.propagator, *in.geometry, o2::gtrk::detail::LinkSteps{}, chain, static_cast<std::int32_t>(track.count), kinkBudget(*in.parameters), states);
  const auto& measurements = in.frame->measurements();
  for (std::uint32_t i = 0; i < track.count; ++i) {
    auto& out = scratch.evidence[i];
    out = {};
    out.layer = static_cast<std::uint8_t>(in.geometry->surface(measurements.surface[track.rows.index[i]]).layer);
    out.part = i < track.inward ? 1U : (i >= track.count - track.outward ? 2U : 0U);
  }
  if (scratch.fit.status == PropagationStatus::kOk) {
    const auto material = o2::gtrk::detail::spanMaterial(*in.geometry, o2::gtrk::detail::LinkSteps{}, chain, static_cast<std::int32_t>(track.count));
    for (std::uint32_t i = 0; i < track.count; ++i) {
      detail::readBoth(in, material, chain, i, track.count, states, scratch.evidence[i]);
    }
  }
}

/// The searches of cluster \a i of \a track, whose fit (`fitToJudge`) succeeded,
/// into its evidence, by the lanes of \a group together.
template <DetectorLayout Det, bool Shape, typename Group = SoloGroup>
GPUhdi() void searchSides(const Judging<Det>& in, const JudgedRows<Det>& track, ReadScratch<Det>& scratch, std::uint32_t i, const Group& group = {})
{
  detail::readSides<Det, Shape>(in, track, scratch.states(), i, scratch.evidence[i], group);
}

/// The searches of all of \a track's clusters, one after the other.
template <DetectorLayout Det, bool Shape>
GPUhdi() void searchAll(const Judging<Det>& in, const JudgedRows<Det>& track, ReadScratch<Det>& scratch)
{
  for (std::uint32_t i = 0; i < track.count; ++i) {
    searchSides<Det, Shape>(in, track, scratch, i);
  }
}

/// \a track fitted, and the evidence of each of its clusters into \a scratch;
/// what the evidence rests on is missing where the fit fails.
template <DetectorLayout Det, bool Shape>
GPUhdi() TrackFitResult readEvidence(const Judging<Det>& in, const JudgedRows<Det>& track, ReadScratch<Det>& scratch)
{
  fitToJudge(in, track, scratch);
  if (scratch.fit.status == PropagationStatus::kOk) {
    searchAll<Det, Shape>(in, track, scratch);
  }
  return scratch.fit;
}

} // namespace cluster_judge

/// All the judge's model reads of a cluster: the track's inputs
/// (`FollowedTrackInput`), the cluster's own values, one input per layer, the
/// values of the cluster inside it and of the one outside it.
template <DetectorLayout Det>
inline constexpr std::uint32_t kNClusterJudgeInputs = kNFollowedTrackInputs<Det> + (3U * cluster_judge::kNClusterValues) + static_cast<std::uint32_t>(Detector<Det>::nLayers);

/// What the score after the follow reads of a track: its inputs, and what the
/// judge found.
template <DetectorLayout Det>
inline constexpr std::uint32_t kNJudgedTrackInputs = kNFollowedTrackInputs<Det> + kNTrackDoubts;

namespace cluster_judge
{

/// What the model reads of each cluster of \a track, \a fit and \a evidence
/// its, into \a inputs, `kNClusterJudgeInputs` each.
template <DetectorLayout Det>
GPUhdi() void fillInputs(const Judging<Det>& in, const JudgedRows<Det>& track, const TrackFitResult& fit, const ClusterEvidence* evidence, float* inputs)
{
  constexpr std::uint32_t kWidth = kNClusterJudgeInputs<Det>;
  constexpr std::uint32_t kTrack = kNFollowedTrackInputs<Det>;
  constexpr std::uint32_t kOwn = kTrack;
  constexpr std::uint32_t kLayer = kOwn + kNClusterValues;
  constexpr std::uint32_t kInside = kLayer + static_cast<std::uint32_t>(Detector<Det>::nLayers);
  constexpr std::uint32_t kOutside = kInside + kNClusterValues;
  for (std::uint32_t k = 0; k < track.count * kWidth; ++k) {
    inputs[k] = 0.F;
  }
  followed_track::versionInputs<Det>(fit, track.rows, track.count, track.outward, track.inward, trackTimeBox(in.frame->measurements(), track.rows.index, track.count), *in.frame, *in.geometry, in.propagator, inputs);
  for (std::uint32_t i = 0; i < track.count; ++i) {
    float* const own = inputs + (std::size_t{i} * kWidth);
    if (i != 0U) {
      for (std::uint32_t k = 0; k < kTrack; ++k) {
        own[k] = inputs[k];
      }
    }
    detail::clusterValues(evidence[i], own + kOwn);
    own[kLayer + evidence[i].layer] = 1.F;
    if (i != 0U) {
      detail::clusterValues(evidence[i - 1U], own + kInside);
    }
    if (i + 1U != track.count) {
      detail::clusterValues(evidence[i + 1U], own + kOutside);
    }
  }
}

/// A track on its way through the judge.
template <DetectorLayout Det>
struct Walk {
  JudgedRows<Det> now;  ///< what is judged next
  JudgedRows<Det> kept; ///< what the track becomes: the last clusters judged whose fit passes the road's chi2 cut, or all of them
  TrackDoubts doubts;
  std::uint32_t whole = 0U; ///< the clusters it came with
  bool passes = false;      ///< `now`'s fit, by the road's chi2 cut
  bool judged = false;      ///< at least once: else its fit failed, and it stays as it is
  bool ended = false;
};

/// The walk of a track that has \a rows.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() Walk<Det> walkOf(const JudgedRows<Det>& rows)
{
  return {.now = rows, .kept = rows, .doubts = {}, .whole = rows.count};
}

/// \a walk's clusters fitted (`fitToJudge`); a fit that fails ends the walk.
/// Their searches (`searchSides`) and `fill` follow.
template <DetectorLayout Det>
GPUhdi() void fit(const Judging<Det>& in, Walk<Det>& walk, ReadScratch<Det>& scratch)
{
  fitToJudge(in, walk.now, scratch);
  walk.ended = scratch.fit.status != PropagationStatus::kOk;
  if (!walk.ended) {
    walk.passes = passesRoadChi2(*in.parameters, scratch.fit);
  }
}

/// What the model reads of \a walk's clusters, \a scratch its reading, into
/// \a inputs (`fillInputs`); 0 where its fit failed.
template <DetectorLayout Det>
GPUhdi() void fill(const Judging<Det>& in, const Walk<Det>& walk, const ReadScratch<Det>& scratch, float* inputs)
{
  if (!walk.ended) {
    fillInputs<Det>(in, walk.now, scratch.fit, scratch.evidence, inputs);
  } else {
    for (std::uint32_t k = 0; k < walk.now.count * kNClusterJudgeInputs<Det>; ++k) {
      inputs[k] = 0.F;
    }
  }
}

/// \a walk after the model gave its clusters \a chances: the least likely one,
/// the innermost of equals, dropped where it is below \a cut and more than
/// `kFewestClusters` are left; else the walk ends.
template <DetectorLayout Det>
GPUhdi() void drop(Walk<Det>& walk, const float* chances, float cut)
{
  std::uint32_t least = 0U;
  float logs = 0.F;
  for (std::uint32_t i = 0; i < walk.now.count; ++i) {
    least = chances[i] < chances[least] ? i : least;
    logs += logOf(o2::gpu::CAMath::Max(chances[i], FLT_MIN));
  }
  if (!walk.judged) {
    walk.doubts.worstBefore = 1.F - chances[least];
    walk.doubts.sumBefore = -logs;
  }
  if (!walk.judged || walk.passes) {
    walk.kept = walk.now;
    walk.doubts.worst = 1.F - chances[least];
    walk.doubts.sum = -logs;
    walk.doubts.dropped = static_cast<float>(walk.whole - walk.now.count);
  }
  walk.judged = true;
  if (chances[least] < cut && walk.now.count > kFewestClusters) {
    walk.now = withoutRow(walk.now, least);
  } else {
    walk.ended = true;
  }
}

/// \a fit of \a rows written as track \a track of \a tracks.
template <DetectorLayout Det, typename Tracks>
GPUhdi() void write(const Judging<Det>& in, const TrackFitResult& fit, const JudgedRows<Det>& rows, const Tracks& tracks, std::uint32_t track)
{
  writeFit(tracks, track, fit, rows.rows, static_cast<std::uint8_t>(rows.count), trackTimeBox(in.frame->measurements(), rows.rows.index, rows.count));
  tracks.addedOutward[track] = static_cast<std::uint8_t>(rows.outward);
  tracks.addedInward[track] = static_cast<std::uint8_t>(rows.inward);
}

/// \a kept, some of a track's clusters, fitted and written as track \a track of
/// \a tracks. In double: the fit is stored.
template <DetectorLayout Det, typename Tracks>
GPUhdi() void rewrite(const Judging<Det>& in, const JudgedRows<Det>& kept, const Tracks& tracks, std::uint32_t track)
{
  const auto fit = fitMeasurements(in.propagator, *in.geometry, o2::gtrk::detail::LinkSteps{}, RowChain<Det>{.frame = in.frame, .rows = kept.rows.index}, static_cast<std::int32_t>(kept.count), kinkBudget(*in.parameters));
  write(in, fit, kept, tracks, track);
}

/// \a proposal, a follow's of a track, without the rows that are not among
/// \a kept.
template <DetectorLayout Det>
GPUhdi() void keepInProposal(const JudgedRows<Det>& kept, FollowProposal<maxChainLayers<Det>>& proposal)
{
  const auto keep = [&](std::uint32_t* rows, std::uint8_t& count) {
    std::uint8_t left = 0U;
    for (std::uint32_t i = 0; i < count; ++i) {
      bool found = false;
      for (std::uint32_t k = 0; k < kept.count; ++k) {
        found = found || kept.rows.index[k] == rows[i];
      }
      if (found) {
        rows[left++] = rows[i];
      }
    }
    count = left;
  };
  keep(proposal.outward, proposal.outwardCount);
  keep(proposal.inward, proposal.inwardCount);
}

/// Track \a track of \a tracks as \a walk leaves it, \a proposal its follow's,
/// and what the model of the tracks reads of it into \a inputs
/// (`kNJudgedTrackInputs`): its own inputs only where its fit is there.
template <DetectorLayout Det, typename Tracks>
GPUhdi() void settle(const Judging<Det>& in, const Walk<Det>& walk, const Tracks& tracks, std::uint32_t track, FollowProposal<maxChainLayers<Det>>& proposal, float* inputs)
{
  if (walk.kept.count != walk.whole) {
    rewrite<Det>(in, walk.kept, tracks, track);
    keepInProposal<Det>(walk.kept, proposal);
  }
  for (std::uint32_t k = 0; k < kNFollowedTrackInputs<Det>; ++k) {
    inputs[k] = 0.F;
  }
  if (tracks.status[track] == PropagationStatus::kOk) {
    followed_track::fillInputs<Det>(tracks, track, *in.frame, *in.geometry, in.propagator, inputs);
  }
  float* const found = inputs + kNFollowedTrackInputs<Det>;
  found[0] = walk.doubts.worst;
  found[1] = walk.doubts.sum;
  found[2] = walk.doubts.worstBefore;
  found[3] = walk.doubts.sumBefore;
  found[4] = walk.doubts.dropped;
}

/// Where \a row is among \a rows, which hold it.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() std::uint32_t placeOf(const JudgedRows<Det>& rows, std::uint32_t row)
{
  std::uint32_t place = 0U;
  while (place + 1U < rows.count && rows.rows.index[place] != row) {
    ++place;
  }
  return place;
}

/// Track \a track of \a tracks, which has \a rows, fitted and written without
/// its cluster \a place; false, and the track as it was, where the fit fails.
template <DetectorLayout Det, typename Tracks>
[[nodiscard]] GPUhdi() bool takeOut(const Judging<Det>& in, const JudgedRows<Det>& rows, std::uint32_t place, const Tracks& tracks, std::uint32_t track)
{
  const auto without = withoutRow(rows, place);
  // The double solve: the fit is written as the track.
  const auto fit = refitRows<ExactScalar>(*in.parameters, *in.frame, *in.geometry, in.propagator, o2::gtrk::detail::LinkSteps{}, without.rows.index, without.count, o2::gpu::CAMath::Max(static_cast<std::uint32_t>(tracks.kinks[track]), static_cast<std::uint32_t>(in.parameters->maxKinks)));
  if (fit.status != PropagationStatus::kOk) {
    return false;
  }
  write(in, fit, without, tracks, track);
  return true;
}

/// \a rows with \a row, matched beyond their last one, behind them; false, and
/// the rows as they were, where a track holds no more or the row is outside
/// their time box.
template <DetectorLayout Det, typename Columns>
[[nodiscard]] GPUhdi() bool withMatched(const Columns& measurements, std::uint32_t row, JudgedRows<Det>& rows)
{
  if (rows.count == maxChainLayers<Det> || !trackTimeBox(measurements, rows.rows.index, rows.count).isCompatible(timeBoxAt(measurements, row))) {
    return false;
  }
  rows.rows.index[rows.count++] = row;
  ++rows.outward;
  return true;
}

} // namespace cluster_judge

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
namespace cluster_judge
{

/// The tracks one call of the model judges together. Independent of the thread
/// count, so that the chances are.
inline constexpr std::uint32_t kBatch = 64U;

/// \a walk's clusters read behind what \a inputs hold; nothing where the fit
/// fails, which ends the walk.
template <DetectorLayout Det>
void append(const Judging<Det>& in, Walk<Det>& walk, std::vector<float>& inputs)
{
  ReadScratch<Det> scratch;
  fit(in, walk, scratch);
  if (walk.ended) {
    return;
  }
  if (in.parameters->shapeTest) {
    searchAll<Det, true>(in, walk.now, scratch);
  } else {
    searchAll<Det, false>(in, walk.now, scratch);
  }
  const auto first = static_cast<std::uint32_t>(inputs.size());
  inputs.resize(first + (walk.now.count * kNClusterJudgeInputs<Det>));
  fill(in, walk, scratch, &inputs[first]);
}

/// \a walks to their ends on the calling thread: read, judged by \a model, the
/// least likely cluster dropped (`drop`), round by round. \a inputs and
/// \a chances are working memory. \a observe(i, walk, chances) sees walks[i]
/// with its clusters' chances before the drop.
template <DetectorLayout Det, typename Observe>
void judge(const Judging<Det>& in, const CutModel& model, std::span<Walk<Det>> walks, std::vector<float>& inputs, std::vector<float>& chances, const Observe& observe)
{
  std::vector<std::uint32_t> live(walks.size());
  for (std::uint32_t i = 0; i < live.size(); ++i) {
    live[i] = i;
  }
  while (!live.empty()) {
    inputs.clear();
    std::erase_if(live, [&](std::uint32_t i) {
      append(in, walks[i], inputs);
      return walks[i].ended;
    });
    if (live.empty()) {
      return;
    }
    chances.resize(inputs.size() / kNClusterJudgeInputs<Det>);
    model.model->score(inputs, chances);
    const float* own = chances.data();
    std::erase_if(live, [&](std::uint32_t i) {
      auto& walk = walks[i];
      const std::uint32_t count = walk.now.count;
      observe(i, std::as_const(walk), own);
      drop(walk, own, model.cut);
      own += count;
      return walk.ended;
    });
  }
}

/// An inactive layer's row judged after its matching, for a study.
template <DetectorLayout Det>
struct JudgedInactiveRow {
  const Judging<Det>* judging = nullptr;
  JudgedRows<Det> track;    ///< with the row
  std::uint32_t place = 0U; ///< the row's among them
  std::uint32_t iteration = 0U;
  float chance = 0.F;
  bool matched = false; ///< after the last iteration, not within one
};

} // namespace cluster_judge

/// The host's judge of an iteration's tracks after the follow, and of the
/// inactive layers' rows they get after it.
template <DetectorLayout Det>
class ClusterJudge
{
 public:
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using Tracks = TrackRefit<Det>::Tracks;
  using Judging = cluster_judge::Judging<Det>;
  using JudgedRow = cluster_judge::JudgedInactiveRow<Det>;
  using RowObserver = std::function<void(const JudgedRow&)>;

  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mMemoryPool = std::move(pool);
    clearStorage();
  }
  void clearStorage() noexcept { deepVectorClear(mMemoryPool.get(), mScores); }

  /// Sees every inactive layer's row judged, on the calling thread.
  void setRowObserver(RowObserver observer) { mRowObserver = std::move(observer); }

  /// The tracks of \a tracks from \a trackOffset on, as the follow's refit left
  /// them, shortened in place, and their \a proposals with them, down to
  /// `kFewestClusters`; and each one's score by the model of the tracks, from
  /// its fit and what the judge found. \a forEachTask(count, body) runs body(i)
  /// for every i below count, each a task of its own.
  template <typename ForEachTask>
  [[nodiscard]] StageStatus run(const ForEachTask& forEachTask, const Judging& in, const ClusterJudgeModels& models, Tracks& tracks, std::uint32_t trackOffset, std::span<FollowProposal<kMaxClusters>> proposals)
  {
    return guardOutOfMemory([&] {
      const auto view = tracks.view();
      const auto count = static_cast<std::uint32_t>(tracks.size() - trackOffset);
      clearResizeBoundedVector(mScores, count, mMemoryPool.get(), 0.F);
      forEachTask((count + cluster_judge::kBatch - 1U) / cluster_judge::kBatch, [&](std::uint32_t batch) {
        const std::uint32_t first = batch * cluster_judge::kBatch;
        const std::uint32_t end = std::min(first + cluster_judge::kBatch, count);
        std::vector<cluster_judge::Walk<Det>> walks;
        std::vector<std::uint32_t> of;
        for (std::uint32_t at = first; at < end; ++at) {
          if (view.status[trackOffset + at] == PropagationStatus::kOk) {
            walks.push_back(cluster_judge::walkOf(cluster_judge::judgedRowsOf<Det>(view, trackOffset + at)));
            of.push_back(at);
          }
        }
        std::vector<float> inputs;
        std::vector<float> chances;
        cluster_judge::judge<Det>(in, models.clusters, std::span{walks}, inputs, chances, [](std::uint32_t /*i*/, const auto& /*walk*/, const float* /*chances*/) {});
        inputs.resize(walks.size() * std::size_t{kNJudgedTrackInputs<Det>});
        chances.resize(walks.size());
        for (std::uint32_t i = 0; i < of.size(); ++i) {
          cluster_judge::settle<Det>(in, walks[i], view, trackOffset + of[i], proposals[of[i]], &inputs[i * kNJudgedTrackInputs<Det>]);
        }
        if (!walks.empty()) {
          models.tracks.model->score(inputs, chances);
        }
        for (std::uint32_t i = 0; i < of.size(); ++i) {
          mScores[of[i]] = chances[i];
        }
      });
      return StageStatus::kComplete;
    });
  }

  /// The last `run`'s, by track from its trackOffset on; 0 for one whose refit
  /// had failed before it.
  [[nodiscard]] std::span<const float> scores() const { return mScores; }

  /// Of the rows \a taken just put into \a tracks by the iteration \a in is of,
  /// each marked in \a used (\a in's mask), those that the model of the inactive
  /// layers' rows finds unlikely taken out again and free. How many. One row of a
  /// track at most.
  template <typename ForEachTask>
  [[nodiscard]] StageStatus takeOut(const ForEachTask& forEachTask, const Judging& in, const ClusterJudgeModels& models, std::uint32_t iteration, Tracks& tracks, std::span<const TrackRow> taken, std::span<std::uint8_t> used, std::uint32_t& out)
  {
    return guardOutOfMemory([&] {
      const auto view = tracks.view();
      const auto count = static_cast<std::uint32_t>(taken.size());
      free(taken, used);
      BoundedVector<std::uint8_t> leaves(count, 0U, mMemoryPool.get());
      BoundedVector<JudgedRow> judged(mRowObserver ? count : 0U, mMemoryPool.get());
      forEachTask(count, [&](std::uint32_t i) {
        const auto track = taken[i].track;
        const auto rows = cluster_judge::judgedRowsOf<Det>(view, track);
        const auto place = cluster_judge::placeOf(rows, taken[i].row);
        float chance = 0.F;
        const bool read = chanceOf(in, models.inactiveRows, rows, place, chance);
        if (read && mRowObserver) {
          judged[i] = {.judging = &in, .track = rows, .place = place, .iteration = iteration, .chance = chance, .matched = false};
        }
        if (read && chance < models.inactiveRows.cut && cluster_judge::takeOut<Det>(in, rows, place, view, track)) {
          leaves[i] = 1U;
        }
      });
      observe(judged);
      out = 0U;
      for (std::uint32_t i = 0; i < count; ++i) {
        out += leaves[i];
        used[taken[i].row] = leaves[i] != 0U ? kFree : kExclusive;
      }
      return StageStatus::kComplete;
    });
  }

  /// Of the rows \a matched to \a tracks after the last iteration, by track then
  /// along it, each marked in \a used, those that stay into \a kept: a track's
  /// one after the other along it, each with the track and those already
  /// accepted. A row outside their time box, one with which the fit fails, one
  /// the model finds unlikely and one past the most a track holds are refused and
  /// free. \a judgingOf(i) is
  /// iteration i's `Judging`, its mask \a used.
  template <typename ForEachTask, typename JudgingOf>
  [[nodiscard]] StageStatus refuse(const ForEachTask& forEachTask, const JudgingOf& judgingOf, const ClusterJudgeModels& models, const Tracks& tracks, std::span<const TrackRow> matched, std::span<std::uint8_t> used, BoundedVector<TrackRow>& kept)
  {
    return guardOutOfMemory([&] {
      const auto view = tracks.view();
      const auto count = static_cast<std::uint32_t>(matched.size());
      free(matched, used);
      BoundedVector<std::uint32_t> firsts{mMemoryPool.get()};
      for (std::uint32_t i = 0; i < count; ++i) {
        if (i == 0U || matched[i].track != matched[i - 1U].track) {
          firsts.push_back(i);
        }
      }
      BoundedVector<std::uint8_t> stays(count, 0U, mMemoryPool.get());
      BoundedVector<Judging> judgings(mRowObserver ? firsts.size() : 0U, mMemoryPool.get());
      BoundedVector<JudgedRow> judged(mRowObserver ? count : 0U, mMemoryPool.get());
      forEachTask(static_cast<std::uint32_t>(firsts.size()), [&](std::uint32_t k) {
        const auto track = matched[firsts[k]].track;
        const std::uint32_t iteration = view.iteration[track];
        const Judging in = judgingOf(iteration);
        if (mRowObserver) {
          judgings[k] = in;
        }
        const auto& measurements = in.frame->measurements();
        auto accepted = cluster_judge::judgedRowsOf<Det>(view, track);
        for (std::uint32_t i = firsts[k]; i < count && matched[i].track == track; ++i) {
          auto rows = accepted;
          float chance = 0.F;
          if (!cluster_judge::withMatched<Det>(measurements, matched[i].row, rows) || !chanceOf(in, models.inactiveRows, rows, rows.count - 1U, chance)) {
            continue;
          }
          if (mRowObserver) {
            judged[i] = {.judging = &judgings[k], .track = rows, .place = rows.count - 1U, .iteration = iteration, .chance = chance, .matched = true};
          }
          if (!(chance < models.inactiveRows.cut)) {
            stays[i] = 1U;
            accepted = rows;
          }
        }
      });
      observe(judged);
      kept.clear();
      for (std::uint32_t i = 0; i < count; ++i) {
        if (stays[i] != 0U) {
          kept.push_back(matched[i]);
          used[matched[i].row] = kExclusive;
        }
      }
      return StageStatus::kComplete;
    });
  }

 private:
  static void free(std::span<const TrackRow> rows, std::span<std::uint8_t> used)
  {
    for (const auto& taken : rows) {
      used[taken.row] = kFree;
    }
  }

  /// The chance of \a rows' cluster \a place by \a model; false where their fit
  /// fails.
  [[nodiscard]] static bool chanceOf(const Judging& in, const CutModel& model, const cluster_judge::JudgedRows<Det>& rows, std::uint32_t place, float& chance)
  {
    auto walk = cluster_judge::walkOf(rows);
    std::vector<float> inputs;
    cluster_judge::append(in, walk, inputs);
    if (walk.ended) {
      return false;
    }
    std::vector<float> chances(rows.count);
    model.model->score(inputs, chances);
    chance = chances[place];
    return true;
  }

  /// \a judged to the observer, on the mask they were judged with.
  void observe(std::span<const JudgedRow> judged) const
  {
    for (const auto& row : judged) {
      if (row.judging != nullptr) {
        mRowObserver(row);
      }
    }
  }

  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  BoundedVector<float> mScores;
  RowObserver mRowObserver;
};
#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_CLUSTERJUDGE_H_

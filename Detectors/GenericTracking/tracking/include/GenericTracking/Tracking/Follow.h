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

/// \file Follow.h
/// \brief A track followed beyond its rows, outward and then inward, as a CKF
///        follows it (the crossing, the window and the update are
///        CandidateWindow.h's): one step's search, the observer, the stage
///        (`FollowStage`), the passes after it, and the host's orchestration
///        (`Follow`).
///
/// After an iteration's refit each of its tracks is followed, and, with
/// `followEarlier`, every earlier iteration's track first. The rows proposed
/// then pass the bidding between the tracks followed in their order, the
/// combination, the refit under the road fit's
/// chi2 cut, and the marks: the bid is over one iteration's tracks, and the
/// marks freeze the rows kept, so that later iterations do not build on them.

#ifndef GTRK_TRACKING_FOLLOW_H_
#define GTRK_TRACKING_FOLLOW_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/CandidateWindow.h"
#include "GenericTracking/Tracking/CovarianceTransport.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/MeasurementGrid.h"
#include "GenericTracking/Tracking/MeasurementUpdate.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/ShapeLikelihood.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Tracking/WorkCounters.h"

#include "CommonConstants/MathConstants.h"
#include "GPUCommonAlgorithmCore.h"
#include "GPUCommonMath.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/FollowedTrackInputs.h"
#include "GenericTracking/Tracking/Profile.h"

#include <memory>
#include <vector>
#endif

namespace o2::gtrk
{

/// Rows a track's follow would add in each direction. Outward rows are in
/// increasing road order; inward rows are in the order they are found,
/// outermost to innermost, and are reversed only when the combined RowChain
/// is read.
template <std::size_t K>
struct FollowProposal {
  std::uint32_t outward[K]{};
  std::uint32_t inward[K]{};
  std::uint8_t outwardCount = 0U;
  std::uint8_t inwardCount = 0U;
};

namespace follow
{

/// The lowest momentum [GeV] at which the follow follows a track, from its
/// state as the follow starts. Below it the scattering and energy loss the
/// windows are sized by, which depend on the momentum and not on the field,
/// would open them across whole layers; such a track is left as its road.
inline constexpr Scalar kMinMomentumGeV = 0.01F;

/// What a follow's observer sees (`FollowStage::follow`); the default sees
/// nothing and compiles to nothing:
///  - each direction's start, and each step: the layer it leaves, its
///    parameters, its covariance's factors and the rows the direction has
///    taken;
///  - each target the step searches, with its window;
///  - each row the search visits, with its outcome (`visit`) and the update's
///    chi2 (0 where the update was not made);
///  - a ranking by confirmation (the lookahead), with the rows passing;
///  - each hole test, with whether the track crosses a sensor;
///  - the row a step takes and its chi2;
///  - the last row dropped as nothing confirms it (the unconfirmed drop), refused at the
///    layout's end (`followEndMaxSqrtDet`);
///  - the outward walk's tail beginning (`inactiveLayerTail`), its steps
///    then as the walk's;
///  - the end.
struct NoObserver {
  GPUhdi() GPUAlwaysInline() void begin(PropagationDirection /*direction*/) const {}
  GPUhdi() GPUAlwaysInline() void step(LayerID /*layer*/, const BoundParameters& /*state*/, const CovarianceFactors& /*factors*/, std::uint32_t /*rows*/) const {}
  GPUhdi() GPUAlwaysInline() void target(LayerID /*layer*/, const CandidateWindow& /*window*/) const {}
  GPUhdi() GPUAlwaysInline() void candidate(LayerID /*layer*/, std::uint32_t /*row*/, StepOutcome /*outcome*/, Scalar /*chi2*/) const {}
  GPUhdi() GPUAlwaysInline() void lookahead(std::uint32_t /*passing*/) const {}
  GPUhdi() GPUAlwaysInline() void hole(LayerID /*layer*/, bool /*crossed*/) const {}
  /// the lookahead's confirmation of a nominal row (`confirm`): the row, its chi2, and
  /// the next step's row confirming it and that row's chi2 (kNoCluster: none).
  GPUhdi() GPUAlwaysInline() void lookaheadConfirmation(std::uint32_t /*row*/, Scalar /*chi2*/, std::uint32_t /*next*/, Scalar /*nextChi2*/) const {}
  GPUhdi() GPUAlwaysInline() void taken(std::uint32_t /*row*/, Scalar /*chi2*/) const {}
  GPUhdi() GPUAlwaysInline() void unconfirmed(std::uint32_t /*row*/) const {}
  /// The last row refused at the layout's end (`followEndMaxSqrtDet`).
  GPUhdi() GPUAlwaysInline() void refusedEnd(std::uint32_t /*row*/) const {}
  GPUhdi() GPUAlwaysInline() void tail() const {}
  GPUhdi() GPUAlwaysInline() void end(FollowEnd /*why*/) const {}
};

/// What a step's search reads: the iteration, the frame and its grid, the
/// sensors with their link material, the field and the used mask; with
/// \a Rate, the rows' rate, the layers' rows in time too.
template <DetectorLayout Det, bool Rate = false>
struct StepContext {
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  const Propagator* propagator = nullptr;
  const std::uint8_t* used = nullptr;
};

/// A step's row: the row, its update's chi2, and the state updated with it.
struct Child {
  std::uint32_t row = std::numeric_limits<std::uint32_t>::max();
  Scalar chi2 = 0.F;
  BoundParameters state;
  CovarianceFactors factors;
};

/// A step's row with its update's innovation covariance's determinant
/// [cm^4], which the follow's end decisions read. A type of its own, so that
/// the searches without them keep `Child`.
struct DensityChild : Child {
  Scalar determinant = 0.F;
};

/// A search's row type with or without \a Determinant.
template <bool Determinant>
using ChildOf = std::conditional_t<Determinant, DensityChild, Child>;

/// Every row's time box by layer, for the density of a layer's rows that a
/// time window lets through by chance: layer l's rows from offsets[l] to
/// offsets[l + 1], their boxes' starts ascending in `lower` and their ends
/// ascending in `upper` (each sorted on its own), and the layer's sensors'
/// area [cm2] in `area`. Every row counts, held or free.
struct LayerOccupancy {
  const std::uint32_t* offsets = nullptr;
  const std::uint32_t* lower = nullptr;
  const std::uint32_t* upper = nullptr;
  const Scalar* area = nullptr;
};

/// Each layer's sensors' area [cm2], `LayerOccupancy::area`'s.
template <DetectorLayout Det>
[[nodiscard]] std::array<Scalar, static_cast<std::size_t>(Detector<Det>::nLayers)> layerAreas(const TrackingGeometry<Det>& geometry)
{
  std::array<Scalar, static_cast<std::size_t>(Detector<Det>::nLayers)> area{};
  for (const auto& surface : geometry.surfaces()) {
    if (surface.layer < area.size()) {
      area[surface.layer] += 4.F * surface.bounds.halfX * surface.bounds.halfY;
    }
  }
  return area;
}

/// \a frame's rows' time boxes by layer into \a offsets (the layers' count
/// and one), \a lower and \a upper (one per row), each layer's starts and
/// ends sorted on their own (`LayerOccupancy`); \a forEach(count, body) runs
/// body(layer) for each layer, the sorts. On the host.
template <DetectorLayout Det, typename ForEach>
void fillLayerOccupancy(const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, std::span<std::uint32_t> offsets, std::span<std::uint32_t> lower, std::span<std::uint32_t> upper, const ForEach& forEach)
{
  constexpr auto kLayers = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  const auto& measurements = frame.measurements();
  const auto rows = frame.size();
  std::ranges::fill(offsets, 0U);
  for (std::uint32_t row = 0; row < rows; ++row) {
    ++offsets[geometry.surface(measurements.surface[row]).layer + 1U];
  }
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    offsets[layer + 1U] += offsets[layer];
  }
  std::array<std::uint32_t, kLayers> next{};
  std::copy_n(offsets.begin(), kLayers, next.begin());
  for (std::uint32_t row = 0; row < rows; ++row) {
    const auto at = next[geometry.surface(measurements.surface[row]).layer]++;
    const auto box = timeBoxAt(measurements, row);
    lower[at] = box.lower();
    upper[at] = box.upper();
  }
  forEach(kLayers, [&](std::uint32_t layer) {
    std::sort(lower.begin() + offsets[layer], lower.begin() + offsets[layer + 1U]);
    std::sort(upper.begin() + offsets[layer], upper.begin() + offsets[layer + 1U]);
  });
}

/// The rows of \a layer that \a window's time test lets through -- a start
/// up to latestPS and an end after afterPS; a box no wider than the layer's
/// widest starts after earliestPS when it ends after afterPS -- over the
/// layer's area [1/cm2]. Two binary searches: the starts up to latestPS
/// less the ends up to afterPS, which all start before it.
[[nodiscard]] GPUhdi() Scalar layerDensity(const LayerOccupancy& occupancy, LayerID layer, const CandidateWindow& window)
{
  const std::uint32_t first = occupancy.offsets[layer];
  const std::uint32_t count = occupancy.offsets[layer + 1U] - first;
  const auto countUpTo = [&](const std::uint32_t* values, std::int64_t bound) {
    return o2::gpu::CAAlgo::partitionPoint(first, count, [&](std::uint32_t at) { return std::int64_t{values[at]} <= bound; }) - first;
  };
  const std::uint32_t started = countUpTo(occupancy.lower, window.latestPS);
  const std::uint32_t ended = countUpTo(occupancy.upper, static_cast<std::int64_t>(window.afterPS));
  const Scalar area = occupancy.area[layer];
  return area > 0.F && started > ended ? static_cast<Scalar>(started - ended) / area : 0.F;
}

/// The context with the rows' rate (`StepContext`'s Rate).
template <DetectorLayout Det>
struct StepContext<Det, true> : StepContext<Det, false> {
  LayerOccupancy occupancy{};
};

/// Whether an update's Gaussian density g = exp(-chi2 / 2) / (2 pi sqrt(det))
/// [1/cm2], \a determinant the innovation covariance's det [cm^4], times a
/// size ratio exp(\a logSize) (`logSizeRatioAlong`; 0 without one), lies
/// below \a density [1/cm2]: in logs, chi2 + log det - 2 logSize above
/// -2 log(2 pi density). A determinant or a density that is not positive
/// decides nothing: false.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool gaussianBelow(Scalar chi2, Scalar determinant, Scalar logSize, Scalar density)
{
  return determinant > 0.F && density > 0.F && chi2 + logOf(determinant) - (2.F * logSize) > -2.F * logOf(kTwoPi<Scalar> * density);
}

/// Whether \a row, passing a step's gate with \a chi2 and the innovation
/// covariance's determinant \a determinant [cm^4] into the updated direction
/// (\a phi, \a theta), is less likely the track's than a chance row of
/// \a layer, whose rows in the step's time window have the density \a rho
/// [1/cm2] (`layerDensity`): its Gaussian density
/// g = exp(-chi2 / 2) / (2 pi sqrt(det)) times its size ratio r along the
/// direction (`logSizeRatioAlong`, the frame's shares; 1 without them) below
/// rho (`gaussianBelow`). A determinant that is not positive, or an empty
/// layer, decides nothing.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool unlikelyRow(const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, std::uint32_t row, LayerID layer, Scalar chi2, Scalar determinant, Scalar phi, Scalar theta, Scalar rho)
{
  if (!(determinant > 0.F) || !(rho > 0.F)) {
    return false;
  }
  Scalar size = 0.F;
  if (frame.shapes() != nullptr) {
    Scalar dir[3]{};
    unitDirectionOf(phi, theta, dir);
    size = logSizeRatioAlong<Det>(*frame.shapes(), geometry, frame.measurements(), row, layer, dir);
  }
  return gaussianBelow(chi2, determinant, size, rho);
}

/// What the rows' rate adds to a stage of its variant: with \a Rate the
/// layers' rows in time (`occupancy`), without it nothing -- an empty base,
/// so that the off variant's stage keeps its layout.
template <bool Rate>
struct RateInputs {
  GPUhdi() explicit RateInputs(const LayerOccupancy& /*occupancy*/) {}
};
template <>
struct RateInputs<true> {
  LayerOccupancy occupancy;
  GPUhdi() explicit RateInputs(const LayerOccupancy& layers) : occupancy(layers) {}
};

/// What the nominal step from a state sees of one row on its layer
/// (`FollowStage::rowEvidence`): whether the window could be made, how many
/// rows pass the gate, the free ones and the row itself, and the row's own
/// update -- its chi2 and the innovation covariance's determinant [cm^4] --
/// where it passes.
struct RowEvidence {
  bool window = false;
  bool found = false;
  std::uint32_t passing = 0U;
  Scalar chi2 = 0.F;
  Scalar determinant = 0.F;
  Scalar phi = 0.F; ///< the row's update's direction
  Scalar theta = 0.F;
  CandidateWindow box{};
};

/// Where \a child's update writes its determinant (`updateCandidate`):
/// nowhere for a `Child`.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar* determinantOf(Child& /*child*/) { return nullptr; }
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar* determinantOf(DensityChild& child) { return &child.determinant; }

/// The rows a search sees though the mask holds them (`visitInline`): none.
struct NoHeldRow {
  GPUhdi() GPUAlwaysInline() constexpr bool operator()(std::uint32_t /*row*/) const { return false; }
};

/// One search of a step: each row of \a layer the grid holds in \a window, in
/// the grid's order, through the step's tests in the order `StepOutcome`
/// names them: free, or held by the mask and \a heldToo(row), inside the
/// window's spatial bounds, its segment from (\a r, \a z) -- where the track
/// stands -- crossing none of \a holes (0: no test, LinkHoles.h), and the
/// update of \a state (its covariance \a factors) with it under the gate
/// (`updateCandidate`), every row's step taking \a traversed, the window's
/// material (`predictedWindow`). With \a Determinant a candidate holds its
/// update's determinant.
/// \a report(row, outcome, chi2) sees every row; \a counter counts the
/// updates made.
///
/// The lanes of \a group walk the window in step
/// (`MeasurementGrid::visitCandidates`), each its share of the rows, and
/// every lane calls \a step(candidate) at every step of the walk:
/// \a candidate its row passing the gate, with the state updated with it and
/// its factors, or none there (its row `kNoCluster`). So \a step may call
/// the group's collectives. One lane has nothing to keep in step: it calls
/// \a step for each row passing the gate alone, right after its report, in
/// the grid's order. \a Inlined: the transport of each row inlined
/// (`updateCandidate`). With \a Shape, the iteration's `shapeTest`, a usable
/// update is refused where the row's slope interval does not hold the
/// updated state's direction (`slopeAdmits`, StepOutcome::kShape), before
/// the gate. With \a Rate, the iteration's `rowRate`, a row passing the gate
/// is refused where it is less likely the track's than a chance row of its
/// layer in \a window (`unlikelyRow`, StepOutcome::kRate); its candidate then
/// holds the update's determinant. The body, inlined where it is called; the
/// follow calls `visit`.
template <bool Determinant = false, bool Inlined = false, bool Shape = false, bool Rate = false, DetectorLayout Det, typename Group, typename Report, typename Step, typename HeldToo = NoHeldRow>
GPUhdi() GPUAlwaysInline() void visitInline(const StepContext<Det, Rate>& context, const BoundParameters& state, const CovarianceFactors& factors, Scalar r, Scalar z, LayerID layer, PropagationDirection direction, const CandidateWindow& window, const detail::StepMaterial& traversed, std::uint64_t holes, WorkCounter counter, const Group& group, const Report& report, const Step& step, const HeldToo& heldToo = {})
{
  constexpr bool kDeterminant = Determinant || Rate;
  const auto& parameters = *context.parameters;
  const auto& frame = *context.frame;
  const FollowGridScope followCounts;
  // The layer's chance density in the window, taken at the first row that
  // passes the gate, so that a search without one does not pay for it.
  [[maybe_unused]] Scalar rho = 0.F;          // NOLINT(misc-const-correctness): written under if constexpr (Rate), which the check does not see
  [[maybe_unused]] bool densityTaken = false; // NOLINT(misc-const-correctness): as rho
  // The tests before the update, each reported where it refuses the row.
  const auto reaches = [&](std::uint32_t row) {
    if (context.used[row] != kFree && !heldToo(row)) {
      report(row, StepOutcome::kUsed, 0.F);
      return false;
    }
    const auto measurement = frame.measurement(row);
    if (!spatiallyCompatible(window, measurement.phi, secondCoordinate<Det>(layer, measurement.r, measurement.z))) {
      report(row, StepOutcome::kOutsideWindow, 0.F);
      return false;
    }
    if (holes != 0U && segmentLeavesHole(holes, parameters.barrelLayers, parameters.layerSpans, r, z, measurement.r, measurement.z)) {
      report(row, StepOutcome::kHole, 0.F);
      return false;
    }
    return true;
  };
  // The update into \a candidate, its row set where it passes the gate.
  const auto update = [&](std::uint32_t row, ChildOf<kDeterminant>& candidate) {
    countWork(counter);
    countSearchWork(SearchCounter::kUpdates);
    Scalar chi2 = 0.F;
    // The follow's states steer its own steps only (a proposal hands on
    // rows; the refit fits them again): a float solve.
    const bool usable = updateCandidate<kDeterminant, Inlined, Scalar>(*context.propagator, *context.geometry, detail::GivenMaterial{traversed}, measurementAt(frame.measurements(), row), direction, state, factors, candidate.state, candidate.factors, chi2, determinantOf(candidate));
    if (!usable) {
      report(row, StepOutcome::kNoUpdate, 0.F);
      return;
    }
    if constexpr (Shape) {
      const auto measurement = frame.measurement(row);
      Scalar dir[3]{};
      unitDirectionOf(candidate.state.phi(), candidate.state.theta(), dir);
      if (!slopeAdmits(measurement.slopeLow, measurement.slopeHigh, measurement.x, measurement.y, measurement.r, dir[0], dir[1], dir[2])) {
        report(row, StepOutcome::kShape, chi2);
        return;
      }
    }
    const bool passes = chi2 <= parameters.clusterChi2Max;
    countSearchWork(SearchCounter::kPassing, passes ? 1U : 0U);
    if constexpr (Rate) {
      if (passes && !densityTaken) {
        rho = layerDensity(context.occupancy, layer, window);
        densityTaken = true;
      }
      if (passes && unlikelyRow(frame, *context.geometry, row, layer, chi2, candidate.determinant, candidate.state.phi(), candidate.state.theta(), rho)) {
        countWork(WorkCounter::kFollowRateRefused);
        countSearchWork(SearchCounter::kRateRefused);
        report(row, StepOutcome::kRate, chi2);
        return;
      }
    }
    report(row, passes ? StepOutcome::kPasses : StepOutcome::kChi2, chi2);
    if (passes) {
      candidate.row = row;
      candidate.chi2 = chi2;
    }
  };
  if constexpr (Group::kLanes == 1U) {
    // One lane: the grid's walk of one thread, the candidate of the row
    // alone, made where it is updated.
    frame.grid().visitCandidates(layer, window, frame.grid().geometry().allBlocks(), [&](std::uint32_t row) {
      if (!reaches(row)) {
        return;
      }
      ChildOf<kDeterminant> candidate;
      update(row, candidate);
      if (candidate.row != std::numeric_limits<std::uint32_t>::max()) {
        step(candidate);
      }
    });
  } else {
    // A group: one candidate a lane for the window, its row reset at every
    // step; the state and its factors are written by the update before they
    // are read.
    ChildOf<kDeterminant> candidate;
    frame.grid().visitCandidates(
      layer, window, frame.grid().geometry().allBlocks(),
      [&](std::uint32_t row, bool has) {
        candidate.row = std::numeric_limits<std::uint32_t>::max();
        if (has && reaches(row)) {
          update(row, candidate);
        }
        step(candidate);
      },
      group);
  }
}

/// `visitInline`, never inlined on the device: one copy for each call site,
/// which the kernels then do not absorb.
template <bool Determinant = false, bool Shape = false, bool Rate = false, DetectorLayout Det, typename Group, typename Report, typename Step>
GPUhdnii() void visit(const StepContext<Det, Rate>& GPUrestrict() context, const BoundParameters& GPUrestrict() state, const CovarianceFactors& GPUrestrict() factors, Scalar r, Scalar z, LayerID layer, PropagationDirection direction, const CandidateWindow& GPUrestrict() window, const detail::StepMaterial& GPUrestrict() traversed, std::uint64_t holes, WorkCounter counter, const Group& group, const Report& report, const Step& step)
{
  visitInline<Determinant, false, Shape, Rate>(context, state, factors, r, z, layer, direction, window, traversed, holes, counter, group, report, step);
}

/// \a candidate of lane \a from of \a group, on every lane: its row, chi2,
/// parameters, surface and factors (and with \a Determinant its determinant).
template <typename Group, typename Row>
[[nodiscard]] GPUhdi() GPUAlwaysInline() decltype(auto) shared(const Group& group, const Row& candidate, std::uint32_t from)
{
  if constexpr (Group::kLanes == 1U) {
    // The candidate itself: one lane has it already.
    static_cast<void>(group);
    static_cast<void>(from);
    return candidate;
  } else {
    struct Wire {
      std::uint32_t row;
      Scalar chi2;
      Scalar par[kNBoundParams];
      SensorID surface;
      Scalar surfacePhi;
      CovarianceFactors factors;
    };
    Wire wire{
      .row = candidate.row,
      .chi2 = candidate.chi2,
      .par = {},
      .surface = candidate.state.surface,
      .surfacePhi = candidate.state.surfacePhi,
      .factors = candidate.factors,
    };
    for (std::int32_t i = 0; i < kNBoundParams; ++i) {
      wire.par[i] = candidate.state.par[i];
    }
    wire = group.broadcast(wire, from);
    Row out;
    if constexpr (std::is_same_v<Row, DensityChild>) {
      out.determinant = group.broadcast(candidate.determinant, from);
    }
    out.row = wire.row;
    out.chi2 = wire.chi2;
    for (std::int32_t i = 0; i < kNBoundParams; ++i) {
      out.state.par[i] = wire.par[i];
    }
    out.state.surface = wire.surface;
    out.state.surfacePhi = wire.surfacePhi;
    out.factors = wire.factors;
    return out;
  }
}

/// The witness of a confirmation: the row the next step takes, by the
/// nominal pass's choice -- the smallest chi2, the row breaking ties -- or
/// none (`kNoCluster`).
struct Witness {
  std::uint32_t row = std::numeric_limits<std::uint32_t>::max();
  Scalar chi2 = 0.F;
};

/// Whether \a row with \a chi2 beats \a best: the nominal pass's choice, as
/// the one-lane walk makes it row by row. Over the usable, gated chi2 (no
/// NaN) a strict total order on the rows, so the choice does not depend on
/// the order the rows come in.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool beats(std::uint32_t row, Scalar chi2, const Witness& best) { return best.row == std::numeric_limits<std::uint32_t>::max() || chi2 < best.chi2 || (!(best.chi2 < chi2) && row < best.row); }

/// The sum of the lanes' \a own, below 2^32, on every lane of \a group: bit by
/// bit, each counted over the lanes.
template <typename Group>
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint32_t sumOf(const Group& group, std::uint32_t own)
{
  if constexpr (Group::kLanes == 1U) {
    static_cast<void>(group);
    return own;
  } else {
    std::uint32_t sum = 0U;
    for (std::uint32_t bit = 0; bit < 32U && group.ballot((own >> bit) != 0U) != 0U; ++bit) {
      sum += o2::gpu::CAMath::Popcount64(group.ballot(((own >> bit) & 1U) != 0U)) << bit;
    }
    return sum;
  }
}

/// The best of the lanes' \a own witnesses (`beats`), on every lane of
/// \a group.
template <typename Group>
[[nodiscard]] GPUhdi() GPUAlwaysInline() Witness bestOf(const Group& group, const Witness& own)
{
  if constexpr (Group::kLanes == 1U) {
    return own;
  } else {
    Witness best;
    for (auto lanes = group.ballot(own.row != std::numeric_limits<std::uint32_t>::max()); lanes != 0U; lanes &= lanes - 1U) {
      const auto other = group.broadcast(own, o2::gpu::CAMath::Ctz64(lanes));
      if (beats(other.row, other.chi2, best)) {
        best = other;
      }
    }
    return best;
  }
}

/// The most links leaving or entering one layer of \a Det: the targets a
/// step orders.
template <DetectorLayout Det>
inline constexpr std::uint32_t maxDegree = [] {
  std::uint32_t most = 1U;
  for (std::uint32_t layer = 0; layer < static_cast<std::uint32_t>(Detector<Det>::nLayers); ++layer) {
    most = std::max(most, outLinks<Det>.count(static_cast<LayerID>(layer)));
    most = std::max(most, inLinks<Det>.count(static_cast<LayerID>(layer)));
  }
  return most;
}();

/// One direction of a track's follow: where it stands, its covariance's
/// factors, the rows it took, the last one's chi2 (the unconfirmed drop removes it), the holes it
/// crossed, whether its latest step, one that took no row, crossed a
/// sensor without a row (and whether one of those crossings was certain, inside
/// a sensor by n sigma), and whether that step passed a crossing it cannot
/// place on a sensor or in a gap.
template <std::size_t K>
struct Branch {
  BoundParameters state;
  CovarianceFactors factors;
  std::uint32_t rows[K]{};
  Scalar lastChi2 = 0.F;
  Scalar lastDeterminant = 0.F; ///< the last row's update's determinant [cm^4], which the end decisions read
  std::uint32_t count = 0U;
  std::uint32_t holes = 0U;
  bool crossed = false;
  bool uncertain = false; ///< the latest step passed a crossing within n sigma of a sensor's edge
  Scalar stepX2X0 = 0.F;  ///< x/X0 of the step that reached the last row; before the walk's first, the road's step into its end row
};

/// A layer a step may reach: its nominal crossing and its distance from the
/// track, squared.
struct Target {
  Scalar distance2 = 0.F;
  LayerID layer = 0;
  LayerCrossingPrediction prediction;
};

/// Where a track's inward follow starts in an iteration with the beam
/// constraint: \a inner updated with the beam line, \a innermost the track's
/// innermost row -- the nominal update, or, where the iteration has a kink
/// allowance and the nominal update is above the gate, the update with the
/// scattering inside scaled by it, as `clearsBeamLine` admitted the road.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() BoundTrackState beamLineStart(const Propagator& propagator, const IterationParameters<Det>& parameters, const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame, const BoundTrackState& inner, std::uint32_t innermost)
{
  const auto prediction = predictBeamLine(propagator, parameters, geometry.planeOf(inner), pairPointAt(frame.measurements(), innermost), inner);
  BoundTrackState constrained;
  static_cast<void>(updateWithBeamLineAllowance(parameters, prediction, inner, constrained));
  return constrained;
}

/// `beamLineStart` of each track followed, before its follow.
template <DetectorLayout Det>
struct StartAtBeamLine {
  const IterationParameters<Det>* parameters = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  ColumnsConstView<TrackOf<maxChainLayers<Det>>::template RecordT> tracks;
  BoundTrackState* starts = nullptr;
  std::uint32_t trackOffset = 0U;

  GPUhdi() void operator()(std::uint32_t element) const
  {
    const std::uint32_t track = trackOffset + element;
    if (tracks.status[track] == PropagationStatus::kOk) {
      starts[element] = beamLineStart(propagator, *parameters, *geometry, *frame, tracks.state[track], tracks.clusters[track].index[0]);
    }
  }
};

} // namespace follow

/// One track's follow: outward from its outward
/// state, then inward from its inner state, into its proposal. It reads the
/// grid and the used mask, and writes only its own proposal.
///
/// A step, in either direction:
///  - **Navigation.** The layers every link of the layout reaches from the
///    one the track stands on (enters it, inward), skip links included, in
///    the order the track crosses them: by the distance of the nominal
///    crossing from the track. The first with a free row within the gate
///    gives the step's row. A layer the state cannot be carried to is
///    passed.
///  - **The window.** The prediction's own (`predictedWindow`) and the
///    track's time box, which every row taken narrows, outward then inward.
///  - **Holes.** A layer without a row is a hole only where the track crosses
///    one of its sensors within its bounds (SensorCells.h); a gap costs
///    nothing. Past the iteration's `followHoles` the direction ends; each
///    direction has its own count.
///  - **The lookahead.** Where more than one row passes, each is taken and the next step
///    made from there: the rows it confirms rank first, by their chi2 plus
///    the confirming row's; the others by their chi2; then the row.
///  - **The unconfirmed drop.** Outward, a walk whose last step crossed a sensor without a row
///    drops its last row, which nothing confirms. Inward it ends on its last row: a particle
///    produced after that sensor left nothing there.
///
/// Inward starts from \a inwardStarts, one state per track followed: the inner
/// states, or, where the iteration has the beam constraint, those updated with
/// the beam line (`follow::StartAtBeamLine`). It does not run where the
/// iteration shares innermost rows (\a inward).
/// The directions share one capacity, the longest chain less the track's
/// rows.
///
/// Where the iteration has `followEndMaxSqrtDet` or `followKeepDensity` (0,
/// either off), a direction's end is decided on its last row's own update,
/// V = H P H^T + R and the chi2:
///  - **inward at the layout's end** -- the layer it stands on has no
///    inward link -- the last row goes where sqrt|V| is above
///    `followEndMaxSqrtDet`: a prediction carried that far admits strangers;
///  - **outward, where the unconfirmed drop would remove it**, the last row stays where its
///    Gaussian density g = exp(-chi2 / 2) / (2 pi sqrt|V|) is above
///    `followKeepDensity`: the keep's chi2 with a penalty for a wide
///    prediction.
///
/// With \a Rate, the iteration's `rowRate`, every search -- the nominal
/// step's, the lookahead's, the kink step's, the tail's -- refuses a row
/// passing the gate that is less likely the track's than a chance row of its
/// layer in the track's time box (`follow::unlikelyRow`, \a occupancy's
/// density): the step selects among the rest, a hole where none is left.
template <DetectorLayout Det, bool Shape = false, bool Rate = false>
class FollowStage : private follow::RateInputs<Rate>
{
 public:
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using TrackView = ColumnsConstView<TrackOf<kMaxClusters>::template RecordT>;
  using Proposal = FollowProposal<kMaxClusters>;
  using Branch = follow::Branch<kMaxClusters>;
  using Child = follow::DensityChild;

  GPUhdi() FollowStage(const IterationParameters<Det>* parameters, const TimeFrame<Det>* frame, const TrackingGeometry<Det>* geometry, const Propagator& propagator, TrackView tracks, const std::uint8_t* used, const std::uint32_t* maxCandidateWidthPS, SensorCellsView cells, Proposal* proposals, bool inward, const BoundTrackState* inwardStarts, std::uint32_t trackOffset, follow::LayerOccupancy occupancy = {})
    : follow::RateInputs<Rate>(occupancy),
      mParameters(parameters),
      mFrame(frame),
      mGeometry(geometry),
      mPropagator(propagator),
      mTracks(tracks),
      mUsed(used),
      mMaxCandidateWidthPS(maxCandidateWidthPS),
      mCells(cells),
      mProposals(proposals),
      mInward(inward),
      mInwardStarts(inwardStarts),
      mTrackOffset(trackOffset)
  {
  }

  GPUhdi() void operator()(std::uint32_t track) const { together(track, SoloGroup{}); }

  /// `operator()` for the lanes of \a group, which follow \a track together:
  /// every lane makes the same decisions, the
  /// first writes the proposal.
  template <typename Group>
  GPUhdi() void together(std::uint32_t track, const Group& group) const
  {
    const std::uint32_t input = mTrackOffset + track;
    Proposal proposal;
    for (std::uint32_t i = 0; i < kMaxClusters; ++i) {
      proposal.outward[i] = ClusterList<kMaxClusters>::kNoCluster;
      proposal.inward[i] = ClusterList<kMaxClusters>::kNoCluster;
    }
    if (mTracks.status[input] == PropagationStatus::kOk) {
      follow(mTracks.state[input], mTracks.outwardState[input], mInwardStarts[track], mTracks.clusters[input], mTracks.count[input], proposal, follow::NoObserver{}, group);
    }
    if (group.lane() == 0U) {
      mProposals[track] = proposal;
    }
  }

  /// A track's follow from \a inner and \a outer, its inner and outward
  /// states, inward from \a inwardStart, its \a count rows \a rows giving the
  /// time box, into \a proposal's rows (empty before), \a observe seeing every
  /// decision: what `operator()` does for a track, for the bench's replay too.
  /// The lanes of \a group follow it together.
  template <typename Observer, typename Group = SoloGroup>
  GPUhdi() void follow(const BoundTrackState& inner, const BoundTrackState& outer, const BoundTrackState& inwardStart, const ClusterList<kMaxClusters>& rows, std::uint32_t count, Proposal& proposal, const Observer& observe, const Group& group = {}) const
  {
    // A track as long as a chain can be is not followed, nor one below the
    // follow's momentum minimum (`follow::kMinMomentumGeV`).
    if (count >= kMaxClusters || o2::gpu::CAMath::Abs(inner.qOverP()) * follow::kMinMomentumGeV > 1.F) {
      return;
    }
    const auto capacity = kMaxClusters - count;
    auto box = trackTimeBox(mFrame->measurements(), rows.index, count);
    const std::uint64_t heldLayers = heldInactive(rows, count);
    // The road's rows next to each end, whose steps into the end rows a kink
    // step there takes (`walk`).
    const auto& measurements = mFrame->measurements();
    const LayerID beforeOuter = mGeometry->surface(measurements.surface[rows.index[count - 2U]]).layer;
    const LayerID beforeInner = mGeometry->surface(measurements.surface[rows.index[1]]).layer;
    proposal.outwardCount = walk(outer, beforeOuter, PropagationDirection::kForward, proposal.outward, capacity, box, heldLayers, observe, group);
    if (const auto left = capacity - proposal.outwardCount; mInward && left != 0U) {
      proposal.inwardCount = walk(inwardStart, beforeInner, PropagationDirection::kBackward, proposal.inward, left, box, heldLayers, observe, group);
    }
  }

  /// What a nominal step from \a state, its covariance \a factors, in
  /// \a direction within the time \a box would see on \a layer: the free rows
  /// passing the gate and \a row's own update among them, free or held by the
  /// mask, as a row of the track itself is. No window where no link of the
  /// layout leads from the state's layer to \a layer, or the window cannot be
  /// made. The lanes of \a group search the window each its own rows, and each
  /// has the whole evidence after it.
  template <typename Group = SoloGroup>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() follow::RowEvidence rowEvidence(const BoundParameters& state, const CovarianceFactors& factors, LayerID layer, const TimeEstPS& box, PropagationDirection direction, std::uint32_t row, const Group& group = {}) const
  {
    follow::RowEvidence evidence;
    follow::Target targets[follow::maxDegree<Det>];
    const std::uint32_t nTargets = targetsOf(state, direction, targets);
    for (std::uint32_t t = 0; t < nTargets; ++t) {
      const auto& target = targets[t];
      if (target.layer != layer) {
        continue;
      }
      Scalar reach[2]{};
      detail::StepMaterial traversed;
      if (!targetWindow(state, factors, box, target, direction, evidence.box, reach, traversed)) {
        return evidence;
      }
      evidence.window = true;
      const FollowSearchScope searchCounts{FollowSearch::kTrim, target.layer, direction, evidence.box.phiHalfWidth, evidence.box.secondHalfWidth};
      follow::visitInline<true, true, Shape, Rate>(
        context(), state, factors, 0.F, 0.F, target.layer, direction, evidence.box, traversed, 0U, WorkCounter::kFollowTrimUpdates, group, [](std::uint32_t /*row*/, StepOutcome /*outcome*/, Scalar /*chi2*/) {},
        [&](const follow::DensityChild& candidate) {
          evidence.passing += candidate.row != ClusterList<kMaxClusters>::kNoCluster ? 1U : 0U;
          if (candidate.row == row) {
            evidence.found = true;
            evidence.chi2 = candidate.chi2;
            evidence.determinant = candidate.determinant;
            evidence.phi = candidate.state.phi();
            evidence.theta = candidate.state.theta();
          }
        },
        [row](std::uint32_t at) { return at == row; });
      evidence.passing = follow::sumOf(group, evidence.passing);
      if constexpr (Group::kLanes > 1U) {
        // One lane had the row itself, where it passes.
        if (const auto had = group.ballot(evidence.found); had != 0U) {
          struct Update {
            Scalar chi2, determinant, phi, theta;
          };
          const auto update = group.broadcast(Update{evidence.chi2, evidence.determinant, evidence.phi, evidence.theta}, o2::gpu::CAMath::Ctz64(had));
          evidence.found = true;
          evidence.chi2 = update.chi2;
          evidence.determinant = update.determinant;
          evidence.phi = update.phi;
          evidence.theta = update.theta;
        }
      }
      return evidence;
    }
    return evidence;
  }

  /// One direction of a follow from \a start: at most \a capacity rows into
  /// \a rows, \a box the track's time box; how many rows. The lanes of
  /// \a group walk it together.
  template <typename Observer, typename Group = SoloGroup>
  GPUhdi() GPUAlwaysInline() std::uint8_t walk(const BoundTrackState& start, LayerID before, PropagationDirection direction, std::uint32_t* rows, std::uint32_t capacity, TimeEstPS& box, std::uint64_t heldLayers, const Observer& observe, const Group& group = {}) const
  {
    observe.begin(direction);
    Branch branch;
    branch.state = static_cast<const BoundParameters&>(start); // the covariance travels as its factors
    branch.factors = factorCovariance(start.cov);
    branch.stepX2X0 = stepInto(branch, before, direction);
    auto end = FollowEnd::kCapacity;
    std::uint32_t kinkSteps = 0U;
    // The inactive layers' tail resumes from the state and time box before
    // the last row when the unconfirmed drop removes it.
    [[maybe_unused]] BoundParameters beforeLast = branch.state;            // NOLINT(misc-const-correctness): written only for layouts with inactive layers
    [[maybe_unused]] CovarianceFactors beforeLastFactors = branch.factors; // NOLINT(misc-const-correctness): as beforeLast
    [[maybe_unused]] TimeEstPS beforeLastBox = box;                        // NOLINT(misc-const-correctness): as beforeLast
    while (branch.count < capacity) {
      const LayerID current = mGeometry->surface(branch.state.surface).layer;
      observe.step(current, branch.state, branch.factors, branch.count);
      follow::Target targets[follow::maxDegree<Det>];
      const std::uint32_t nTargets = targetsOf(branch.state, direction, targets);
      if (nTargets == 0U) {
        end = FollowEnd::kNoTarget;
        break;
      }
      branch.crossed = false;
      branch.uncertain = false;
      const std::uint32_t holesBefore = branch.holes;
      Child child;
      bool stepFound = nominal(branch, box, direction, targets, nTargets, child, observe, group);
      // A row beyond an uncertain crossing, one that may be a hole, is taken
      // only where the next step confirms it; else the walk ends, as on holes.
      if (stepFound && branch.uncertain) {
        std::uint32_t next = ClusterList<kMaxClusters>::kNoCluster;
        Scalar witness = 0.F;
        stepFound = confirmation(branch, box, direction, child, next, witness, WorkCounter::kFollowUpdates, group);
        if (!stepFound) {
          end = FollowEnd::kHoles;
          break;
        }
      }
      if (stepFound) {
        observe.taken(child.row, child.chi2);
        if constexpr (Detector<Det>::inactiveLayers != 0U) {
          beforeLast = branch.state;
          beforeLastFactors = branch.factors;
          beforeLastBox = box;
        }
        take(branch, box, child);
        continue;
      }
      // The kink step: a step that ends the walk at a hole, up to the
      // iteration's maxKinks times a direction, taken again with a kink at the
      // row the track stands on (`widenForKink`). Its row is taken only where
      // the next step finds a row from it, or, inward, where no step follows,
      // which nothing can confirm: the layout-end refusal then judges it as
      // any innermost row.
      if (kinkSteps < static_cast<std::uint32_t>(mParameters->maxKinks) && branch.crossed && mParameters->kinkScale2 > 1.F) {
        ++kinkSteps;
        Branch retry = branch;
        retry.holes = holesBefore;
        retry.crossed = false;
        Child kinked;
        std::uint32_t next = ClusterList<kMaxClusters>::kNoCluster;
        Scalar witness = 0.F;
        const bool found = widenForKink(retry, box, targets[0], direction) && nominal(retry, box, direction, targets, nTargets, kinked, follow::NoObserver{}, group);
        bool confirmed = found && confirmation(retry, box, direction, kinked, next, witness, WorkCounter::kFollowUpdates, group);
        if (found && !confirmed && direction == PropagationDirection::kBackward) {
          Branch ahead = retry;
          auto aheadBox = box;
          take(ahead, aheadBox, kinked);
          follow::Target beyond[follow::maxDegree<Det>];
          confirmed = targetsOf(ahead.state, direction, beyond) == 0U;
        }
        if (confirmed) {
          observe.taken(kinked.row, kinked.chi2);
          if constexpr (Detector<Det>::inactiveLayers != 0U) {
            beforeLast = branch.state;
            beforeLastFactors = branch.factors;
            beforeLastBox = box;
          }
          branch.holes = retry.holes;
          branch.stepX2X0 = retry.stepX2X0;
          take(branch, box, kinked);
          continue;
        }
      }
      end = branch.holes > mParameters->followHoles ? FollowEnd::kHoles : FollowEnd::kNoRow;
      break;
    }
    // The unconfirmed drop, outward only: the last step crossed a sensor
    // without a row, so the last row, which nothing confirms, goes -- unless
    // its density is high (`densityKept`). Inward a crossing without a row is
    // no evidence against the last row: a particle produced after that sensor
    // has none there; the inward rows face the trim after the refit
    // (`TrimAmbiguous`).
    [[maybe_unused]] bool dropped = false;
    if (direction == PropagationDirection::kForward && branch.crossed && branch.count != 0U && !densityKept(branch)) {
      --branch.count;
      dropped = true;
      countWork(WorkCounter::kFollowUnconfirmed);
      observe.unconfirmed(branch.rows[branch.count]);
    }
    // At every exit: a row taken as the last the capacity allows leaves
    // the loop before the search for targets. Never where the unconfirmed drop removed a
    // row: a layer without an inward link has no targets, so the walk
    // crossed nothing there.
    if (refusesLayoutEnd(branch, direction)) {
      --branch.count;
      countWork(WorkCounter::kFollowEndRefused);
      observe.refusedEnd(branch.rows[branch.count]);
    }
    if constexpr (Detector<Det>::inactiveLayers != 0U) {
      // The inactive layers' tail: outward, where the walk ended before them
      // without a hole -- no row in a gap, or no link on -- one nominal step after another
      // from its last state onto the inactive layers it has no row on,
      // nearest crossing first (`inactiveLayerTail`), until a step takes none.
      // Where the unconfirmed drop removed the last row, from the state
      // before that row.
      if (dropped) {
        branch.state = beforeLast;
        branch.factors = beforeLastFactors;
        box = beforeLastBox;
      }
      // A hole ends the tail too: past an active sensor the track crossed
      // without a row the particle has most often ended, and an inactive
      // layer's row there is another's.
      if (direction == PropagationDirection::kForward && end != FollowEnd::kCapacity && end != FollowEnd::kHoles) {
        observe.tail();
        while (branch.count < capacity) {
          observe.step(mGeometry->surface(branch.state.surface).layer, branch.state, branch.factors, branch.count);
          Child child;
          if (!inactiveLayerTail(branch, heldLayers, box, direction, child, observe, group)) {
            break;
          }
          countWork(WorkCounter::kFollowInactiveTail);
          observe.taken(child.row, child.chi2);
          take(branch, box, child);
        }
      }
    }
    observe.end(end);
    for (std::uint32_t i = 0; i < branch.count; ++i) {
      rows[i] = branch.rows[i];
    }
    return static_cast<std::uint8_t>(branch.count);
  }

 private:
  /// The density keep, asked where the unconfirmed drop (outward) would remove \a branch's last row:
  /// whether it has its density g
  /// not below the iteration's `followKeepDensity` (`follow::gaussianBelow`).
  /// A determinant that is not positive never keeps.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool densityKept(const Branch& branch) const
  {
    const Scalar key = mParameters->followKeepDensity;
    const bool kept = key > 0.F && branch.lastDeterminant > 0.F && !follow::gaussianBelow(branch.lastChi2, branch.lastDeterminant, 0.F, key);
    countWork(WorkCounter::kFollowDensityKept, kept ? 1U : 0U);
    return kept;
  }

  /// The layout-end refusal: whether \a branch, inward, stands at the layout's
  /// end -- no inward link from its layer, not a search whose every
  /// prediction failed -- on a row with sqrt|V| above the
  /// iteration's `followEndMaxSqrtDet`.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool refusesLayoutEnd(const Branch& branch, PropagationDirection direction) const
  {
    const Scalar key = mParameters->followEndMaxSqrtDet;
    if (direction != PropagationDirection::kBackward || !(key > 0.F) || branch.count == 0U) {
      return false;
    }
    const LayerID current = mGeometry->surface(branch.state.surface).layer;
    return mParameters->allInLinkOffsets[current] == mParameters->allInLinkOffsets[current + 1U] && branch.lastDeterminant > key * key;
  }

  /// What a step's search reads (`follow::visit`).
  [[nodiscard]] GPUhdi() GPUAlwaysInline() follow::StepContext<Det, Rate> context() const
  {
    const follow::StepContext<Det> nominal{.parameters = mParameters, .frame = mFrame, .geometry = mGeometry, .propagator = &mPropagator, .used = mUsed};
    if constexpr (Rate) {
      follow::StepContext<Det, true> rated;
      static_cast<follow::StepContext<Det>&>(rated) = nominal;
      rated.occupancy = this->occupancy;
      return rated;
    } else {
      return nominal;
    }
  }

  /// The window of a step from \a state (its covariance \a factors) to
  /// \a target: the track's time \a box, narrowed to the prediction
  /// (`follow::predictedWindow`), its \a reach and the material it crossed, \a traversed,
  /// beside. False where the prediction fails.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool targetWindow(const BoundParameters& state, const CovarianceFactors& factors, const TimeEstPS& box, const follow::Target& target, PropagationDirection direction, CandidateWindow& window, Scalar (&reach)[2], detail::StepMaterial& traversed) const
  {
    window = follow::openWindow(*mParameters, target.layer, target.prediction, box, mMaxCandidateWidthPS[target.layer]);
    return follow::predictedWindow(mPropagator, *mParameters, *mGeometry, detail::LinkSteps{}, state, factors, target.layer, direction, target.prediction, window, reach, &traversed);
  }

  /// The x/X0 of the road's step into the row \a branch starts on, from its
  /// row on \a before, the road's layer before it in \a direction: the
  /// walk's first `stepX2X0`, the material a kink step at the start row
  /// takes from the step that reached it, as from any later row's. The step
  /// is looked up backward from the start (a link's material is the same
  /// both ways); 0 where it makes no window.
  [[nodiscard]] GPUhdi() Scalar stepInto(const Branch& branch, LayerID before, PropagationDirection direction) const
  {
    const auto back = direction == PropagationDirection::kForward ? PropagationDirection::kBackward : PropagationDirection::kForward;
    detail::StepMaterial traversed;
    return follow::windowMaterial(mPropagator, *mParameters, *mGeometry, detail::LinkSteps{}, branch.state, branch.factors, before, back, traversed) ? traversed.nearerX2X0 + traversed.fartherX2X0 : 0.F;
  }

  /// \a branch's covariance with a kink on the surface it stands on: the
  /// angles' variance raised by the scattering of the material on both sides
  /// of its row -- the step that reached it and the nearer half of the step
  /// toward \a target -- its theta0 scaled to the iteration's kink sigma
  /// (kinkScale2 - 1 more). Both sides, since a gap's material is booked to
  /// the nearer half of the step across it: a wall just before the row lies
  /// in the previous step. Whether the target's window could be made.
  [[nodiscard]] GPUhdi() bool widenForKink(Branch& branch, const TimeEstPS& box, const follow::Target& target, PropagationDirection direction) const
  {
    CandidateWindow window;
    Scalar reach[2]{};
    detail::StepMaterial traversed;
    if (!targetWindow(branch.state, branch.factors, box, target, direction, window, reach, traversed)) {
      return false;
    }
    const Scalar around = traversed.nearerX2X0 + branch.stepX2X0;
    const Scalar theta0 = highlandTheta0(around, around, mPropagator.momentum(branch.state.qOverP()), mPropagator.massGeV, mPropagator.absCharge);
    const auto extra = scatteringNoise(theta0 * sqrtOf(mParameters->kinkScale2 - 1.F), branch.state.theta());
    Scalar cov[kBoundCovSize]{};
    covarianceFromFactors(branch.factors, cov);
    cov[covIndex(kPhi, kPhi)] += extra.phi;
    cov[covIndex(kTheta, kTheta)] += extra.theta;
    branch.factors = factorCovariance(cov);
    return true;
  }

  /// The layers a step from \a state may reach in \a direction, into
  /// \a targets, nearest crossing first; how many.
  [[nodiscard]] GPUhdi() std::uint32_t targetsOf(const BoundParameters& state, PropagationDirection direction, follow::Target* targets) const
  {
    return targetsOf(state, direction, targets, mGeometry->surface(state.surface).layer);
  }

  /// The layers \a current's links lead to, as `targetsOf` from \a state:
  /// past a layer the state crossed in a gap, the links on from it.
  [[nodiscard]] GPUhdi() std::uint32_t targetsOf(const BoundParameters& state, PropagationDirection direction, follow::Target* targets, LayerID current) const
  {
    const bool forward = direction == PropagationDirection::kForward;
    const auto* offsets = forward ? mParameters->allOutLinkOffsets : mParameters->allInLinkOffsets;
    const auto* indices = forward ? mParameters->allOutLinkIndices : mParameters->allInLinkIndices;
    // The state's part of every link's crossing, once.
    const auto start = layerCrossingStart(mPropagator, mGeometry->planeOf(state), state);
    const Scalar* here = start.position;
    std::uint32_t nTargets = 0U;
    for (auto at = offsets[current]; at < offsets[current + 1U]; ++at) {
      const auto link = indices[at];
      const LayerID layer = forward ? mParameters->linkTargets[link] : mParameters->linkSources[link];
      const auto prediction = predictLayerCrossing(*mParameters, start, layer, direction);
      if (prediction.status != PropagationStatus::kOk) {
        continue;
      }
      Scalar point[3]{};
      follow::crossingPoint(*mParameters, layer, prediction, point);
      const Scalar dx = point[0] - here[0];
      const Scalar dy = point[1] - here[1];
      const Scalar dz = point[2] - here[2];
      const follow::Target target{.distance2 = (dx * dx) + (dy * dy) + (dz * dz), .layer = layer, .prediction = prediction};
      // With one link there is nothing to sort; compiling the loop out also
      // spares GCC's -Warray-bounds a subscript it cannot prove unreachable.
      // The link tables are `outLinks<Det>`/`inLinks<Det>`'s (Iteration.h), so
      // a layer's links never outnumber `maxDegree<Det>`, the targets' size.
      if constexpr (follow::maxDegree<Det> > 1U) {
        std::uint32_t slot = nTargets++;
        while (slot > 0U && (target.distance2 < targets[slot - 1U].distance2 || (!(targets[slot - 1U].distance2 < target.distance2) && target.layer < targets[slot - 1U].layer))) {
          targets[slot] = targets[slot - 1U];
          --slot;
        }
        targets[slot] = target;
      } else {
        targets[nTargets++] = target;
      }
    }
    return nTargets;
  }

  /// The nominal pass's walk over \a branch's \a nTargets \a targets: per
  /// target its window (`predictedWindow`; a target the state cannot be
  /// carried to is passed, the track taken not to cross it), and
  /// \a search(target, window, traversed) with the material the window
  /// crossed, whether it found a row there; a target
  /// without one crossed in a sensor is a hole, counted on the branch, past
  /// the iteration's holes the pass ends; one crossed in a gap, or too near a
  /// sensor's edge to tell (the branch then `uncertain`), adds the targets
  /// beyond it. With \a Rate, a search that sets \a refused (rows in the
  /// gate, all refused on their rate) on an active layer ends the step there.
  /// Whether a search found a row.
  template <typename Observer, typename Search>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool overTargets(Branch& branch, const TimeEstPS& box, PropagationDirection direction, const follow::Target* targets, std::uint32_t nTargets, const Observer& observe, const Search& search) const
  {
    // A target the state crosses in a gap, or may, adds the layers its own
    // links lead to, from the same state, in order of distance: the track
    // reaches them without a row on the gap's layer.
    constexpr std::uint32_t kCapacity = 2U * follow::maxDegree<Det>;
    follow::Target list[kCapacity];
    std::uint32_t n = 0U;
    for (; n < nTargets; ++n) {
      list[n] = targets[n];
    }
    std::uint32_t misses = 0U;
    for (std::uint32_t t = 0; t < n; ++t) {
      const follow::Target target = list[t];
      CandidateWindow window;
      Scalar reach[2]{};
      detail::StepMaterial traversed;
      if (!targetWindow(branch.state, branch.factors, box, target, direction, window, reach, traversed)) {
        continue;
      }
      observe.target(target.layer, window);
      noteStepSearches(misses++);
      bool refused = false;
      if (search(target, window, traversed, refused)) {
        return true;
      }
      if constexpr (Rate) {
        // Every row in the gate is likelier a chance row than the track's:
        // the layer is not a gap to step over. Going on from the same state
        // would search the layers beyond in ever wider windows, where the
        // rule refuses again.
        if (refused && !Detector<Det>::isInactiveLayer(target.layer)) {
          countWork(WorkCounter::kFollowRateStops);
          return false;
        }
      }
      bool certain = false;
      const bool crossed = crossesSensor(branch.state, branch.factors, target, reach, traversed, direction, certain);
      observe.hole(target.layer, crossed);
      branch.crossed = branch.crossed || crossed;
      if (crossed && certain && ++branch.holes > mParameters->followHoles) {
        return false;
      }
      branch.uncertain = branch.uncertain || (crossed && !certain);
      if (!crossed || !certain) {
        follow::Target more[follow::maxDegree<Det>];
        const std::uint32_t m = targetsOf(branch.state, direction, more, target.layer);
        for (std::uint32_t k = 0; k < m && n < kCapacity; ++k) {
          bool listed = false;
          for (std::uint32_t i = 0; i < n; ++i) {
            listed = listed || list[i].layer == more[k].layer;
          }
          if (listed) {
            continue;
          }
          std::uint32_t slot = n++;
          while (slot > t + 1U && more[k].distance2 < list[slot - 1U].distance2) {
            list[slot] = list[slot - 1U];
            --slot;
          }
          list[slot] = more[k];
        }
      }
    }
    return false;
  }

  /// The inactive layers (\a Det's `inactiveLayers`) \a rows' first \a count
  /// lie on: a walk's tail adds no row there.
  [[nodiscard]] GPUhdi() std::uint64_t heldInactive(const ClusterList<kMaxClusters>& rows, std::uint32_t count) const
  {
    if constexpr (Detector<Det>::inactiveLayers == 0U) {
      return 0U;
    } else {
      std::uint64_t held = 0U;
      const auto& measurements = mFrame->measurements();
      const auto add = [&](std::uint32_t row) { held |= std::uint64_t{1} << mGeometry->surface(measurements.surface[row]).layer; };
      for (std::uint32_t i = 0; i < count; ++i) {
        add(rows.index[i]);
      }
      return held & Detector<Det>::inactiveLayers;
    }
  }

  /// The inactive layers' tail of \a branch's walk (\a Det's
  /// `inactiveLayers`, those of the follow's layers): the inactive layers neither it nor the track
  /// (\a heldLayers, `heldInactive`) holds a row on and its state crosses
  /// ahead, nearest first, searched as a nominal step is (`nominal`), the
  /// holes not counted. Whether it found a row, into \a child.
  template <typename Observer, typename Group>
  [[nodiscard]] GPUhdi() bool inactiveLayerTail(Branch& branch, std::uint64_t heldLayers, const TimeEstPS& box, PropagationDirection direction, Child& child, const Observer& observe, const Group& group) const
  {
    follow::Target targets[follow::maxDegree<Det>];
    std::uint32_t nTargets = 0U;
    const auto& from = mGeometry->planeOf(branch.state);
    Scalar here[3]{};
    surfaceToGlobal(from, branch.state.loc0(), branch.state.loc1(), here);
    for (std::uint64_t left = Detector<Det>::inactiveLayers; left != 0U && nTargets < follow::maxDegree<Det>; left &= left - 1U) {
      const auto layer = static_cast<LayerID>(o2::gpu::CAMath::Ctz64(left));
      bool held = ((heldLayers >> layer) & 1U) != 0U || mGeometry->surface(branch.state.surface).layer == layer;
      for (std::uint32_t i = 0; i < branch.count; ++i) {
        held = held || mGeometry->surface(mFrame->measurements().surface[branch.rows[i]]).layer == layer;
      }
      if (held) {
        continue;
      }
      const auto prediction = predictLayerCrossing(mPropagator, *mParameters, from, branch.state, layer, direction);
      if (prediction.status != PropagationStatus::kOk) {
        continue;
      }
      Scalar point[3]{};
      follow::crossingPoint(*mParameters, layer, prediction, point);
      const Scalar d2 = ((point[0] - here[0]) * (point[0] - here[0])) + ((point[1] - here[1]) * (point[1] - here[1])) + ((point[2] - here[2]) * (point[2] - here[2]));
      std::uint32_t slot = nTargets++;
      while (slot > 0U && d2 < targets[slot - 1U].distance2) {
        targets[slot] = targets[slot - 1U];
        --slot;
      }
      targets[slot] = {.distance2 = d2, .layer = layer, .prediction = prediction};
    }
    if (nTargets == 0U) {
      return false;
    }
    Branch tail = branch;
    tail.holes = 0U;
    return nominal(tail, box, direction, targets, nTargets, child, observe, group);
  }

  /// The nominal pass of a step of \a branch over its \a nTargets
  /// \a targets (`overTargets`): the first target with a row in the gate
  /// gives \a child -- the row, or, with more than one, the lookahead's best confirmed
  /// (`confirm`). Whether it found a row; its updates count as the follow's.
  ///
  /// The lanes of \a group search a window in step: after each step of the
  /// walk the rows that passed, in lane order -- the grid's order -- are
  /// counted for the whole window; the first stays on its lane until a second
  /// comes, then both are confirmed, and every later one as it comes, each
  /// confirmation by the whole group from the row's state on every lane.
  template <typename Observer, typename Group>
  [[nodiscard]] GPUhdi() bool nominal(Branch& branch, const TimeEstPS& box, PropagationDirection direction, const follow::Target* targets, std::uint32_t nTargets, Child& child, const Observer& observe, const Group& group) const
  {
    return overTargets(branch, box, direction, targets, nTargets, observe, [&](const follow::Target& target, const CandidateWindow& window, const detail::StepMaterial& traversed, [[maybe_unused]] bool& refused) {
      std::uint32_t passing = 0U;
      std::uint32_t firstLane = 0U; // \a child holds the first passing row on this lane
      Confirmed confirmed;
      const FollowSearchScope searchCounts{FollowSearch::kNominal, target.layer, direction, window.phiHalfWidth, window.secondHalfWidth};
      follow::visit<true, Shape, Rate>(
        context(), branch.state, branch.factors, 0.F, 0.F, target.layer, direction, window, traversed, 0U, WorkCounter::kFollowUpdates, group,
        [&](std::uint32_t row, StepOutcome outcome, Scalar chi2) {
          if constexpr (Rate) {
            refused = refused || outcome == StepOutcome::kRate;
          }
          observe.candidate(target.layer, row, outcome, chi2);
        },
        [&](const Child& candidate) {
          for (auto lanes = group.ballot(candidate.row != ClusterList<kMaxClusters>::kNoCluster); lanes != 0U; lanes &= lanes - 1U) {
            const auto from = static_cast<std::uint32_t>(o2::gpu::CAMath::Ctz64(lanes));
            if (++passing == 1U) {
              firstLane = from;
              if (group.lane() == from) {
                child = candidate;
              }
              continue;
            }
            if (passing == 2U) {
              confirm(branch, box, direction, follow::shared(group, child, firstLane), confirmed, observe, group);
            }
            confirm(branch, box, direction, follow::shared(group, candidate, from), confirmed, observe, group);
          }
        });
      if constexpr (Rate) {
        refused = group.ballot(refused) != 0U;
      }
      if (passing == 0U) {
        return false;
      }
      branch.stepX2X0 = traversed.nearerX2X0 + traversed.fartherX2X0;
      if (passing == 1U) {
        if constexpr (Group::kLanes > 1U) {
          child = follow::shared(group, child, firstLane);
        }
      } else {
        countWork(WorkCounter::kFollowLookaheads);
        observe.lookahead(passing);
        child = confirmed.child;
      }
      return true;
    });
  }

  /// The nominal pass of a step of \a branch as a confirmation sees it
  /// (`overTargets`): the first target with a row in the gate gives
  /// \a witness, its smallest chi2, the row breaking ties. Whether it found
  /// one; its updates count on \a counter. The lanes of \a group search a
  /// window each its own rows, and agree on the best after it.
  template <typename Group>
  [[nodiscard]] GPUhdi() bool witnessOf(Branch& branch, const TimeEstPS& box, PropagationDirection direction, const follow::Target* targets, std::uint32_t nTargets, follow::Witness& witness, WorkCounter counter, const Group& group) const
  {
    return overTargets(branch, box, direction, targets, nTargets, follow::NoObserver{}, [&](const follow::Target& target, const CandidateWindow& window, const detail::StepMaterial& traversed, [[maybe_unused]] bool& refused) {
      follow::Witness own;
      const FollowSearchScope searchCounts{FollowSearch::kWitness, target.layer, direction, window.phiHalfWidth, window.secondHalfWidth};
      follow::visit<false, Shape, Rate>(
        context(), branch.state, branch.factors, 0.F, 0.F, target.layer, direction, window, traversed, 0U, counter, group,
        [&](std::uint32_t /*row*/, [[maybe_unused]] StepOutcome outcome, Scalar /*chi2*/) {
          if constexpr (Rate) {
            refused = refused || outcome == StepOutcome::kRate;
          }
        },
        [&](const follow::Child& candidate) {
          if (candidate.row != ClusterList<kMaxClusters>::kNoCluster && follow::beats(candidate.row, candidate.chi2, own)) {
            own = {.row = candidate.row, .chi2 = candidate.chi2};
          }
        });
      witness = follow::bestOf(group, own);
      if constexpr (Rate) {
        refused = group.ballot(refused) != 0U;
      }
      return witness.row != ClusterList<kMaxClusters>::kNoCluster;
    });
  }

  /// The lookahead: of the rows of a window passing
  /// the gate, where more than one does, the one the next step confirms, by
  /// its chi2 plus the confirming row's; where none is confirmed, the
  /// smallest chi2; the row breaks ties. `nominal` hands it each passing row
  /// in the window's order from the second on, the first with it.
  struct Confirmed {
    Child child; // its row kNoCluster
    bool confirmed = false;
    Scalar key = 0.F;
  };

  /// \a taken, a row passing the gate from \a branch, against \a best; the
  /// lanes of \a group together. \a observe sees the confirmation.
  template <typename Observer, typename Group>
  GPUhdi() void confirm(const Branch& branch, const TimeEstPS& box, PropagationDirection direction, const Child& taken, Confirmed& best, const Observer& observe, const Group& group) const
  {
    std::uint32_t next = ClusterList<kMaxClusters>::kNoCluster;
    Scalar witness = 0.F;
    const bool confirmed = confirmation(branch, box, direction, taken, next, witness, WorkCounter::kFollowUpdates, group);
    const Scalar key = confirmed ? taken.chi2 + witness : taken.chi2;
    observe.lookaheadConfirmation(taken.row, taken.chi2, next, witness);
    const bool better = best.child.row == ClusterList<kMaxClusters>::kNoCluster || (confirmed != best.confirmed ? confirmed : follow::beats(taken.row, key, follow::Witness{.row = best.child.row, .chi2 = best.key}));
    if (better) {
      best.child = taken;
      best.confirmed = confirmed;
      best.key = key;
    }
  }

  /// What confirms \a taken, a row passing the gate from \a branch: the
  /// next step's row by the nominal pass from past it, into \a next and
  /// \a chi2, its updates counted on \a counter. Whether it does. The lanes
  /// of \a group together.
  template <typename Group>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool confirmation(const Branch& branch, const TimeEstPS& box, PropagationDirection direction, const Child& taken, std::uint32_t& next, Scalar& chi2, WorkCounter counter, const Group& group) const
  {
    Branch probe = branch;
    auto probeBox = box;
    take(probe, probeBox, taken);
    follow::Target targets[follow::maxDegree<Det>];
    const std::uint32_t nTargets = targetsOf(probe.state, direction, targets);
    if (nTargets == 0U) {
      return false;
    }
    follow::Witness witness;
    if (!witnessOf(probe, probeBox, direction, targets, nTargets, witness, counter, group)) {
      return false;
    }
    next = witness.row;
    chi2 = witness.chi2;
    return true;
  }

  /// \a branch past \a child's row; \a box narrowed by it.
  GPUhdi() GPUAlwaysInline() void take(Branch& branch, TimeEstPS& box, const Child& child) const
  {
    branch.rows[branch.count++] = child.row;
    branch.state = child.state;
    branch.factors = child.factors;
    branch.lastChi2 = child.chi2;
    branch.lastDeterminant = child.determinant;
    branch.crossed = false;
    box += timeBoxAt(mFrame->measurements(), child.row);
  }

  /// Whether \a state crosses a sensor of \a target's layer within its
  /// bounds in \a direction: carried to each sensor listed near its nominal
  /// crossing, as far from it as the layer's envelope \a reach lets the
  /// crossing move; a curved sensor is tested on its tangent plane at the
  /// crossing's angle. \a certain: whether a crossing lies inside its sensor
  /// by n sigma of the state's covariance carried there with the \a traversed
  /// material (`factors`); one the covariance cannot be carried to counts as
  /// certain.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool crossesSensor(const BoundParameters& state, const CovarianceFactors& factors, const follow::Target& target, const Scalar* reach, const detail::StepMaterial& traversed, PropagationDirection direction, bool& certain) const
  {
    certain = false;
    const Scalar nSigma = sqrtOf(mParameters->clusterChi2Max);
    // An inactive layer is never a hole, nor a crossing the unconfirmed drop reads (LayerSpec.h).
    if constexpr (Detector<Det>::inactiveLayers != 0U) {
      if (Detector<Det>::isInactiveLayer(target.layer)) {
        return false;
      }
    }
    countWork(WorkCounter::kFollowHoleTests);
    const auto& from = mGeometry->planeOf(state);
    Scalar point[3]{};
    follow::crossingPoint(*mParameters, target.layer, target.prediction, point);
    const Scalar curvature = pointPropagator(mPropagator, from, state).curvature(state.qOverP(), 1.F);
    const bool crossed = mCells.anySensor(target.layer, target.prediction.phi, reach[0], target.prediction.second, reach[1], [&](std::uint32_t id) {
      const TrackingSurface plane = mGeometry->planeAt(static_cast<SensorID>(id), point);
      // One float solve, as the crossing's, for the crossing -- within the
      // sensor's bounds and half a turn -- and the covariance carried there,
      // which only tells whether the crossing is certain.
      BoundParameters carried;
      CovarianceFactors carriedFactors;
      PropagationResult reached;
      const bool transported = follow::transportCandidate<Scalar>(mPropagator, *mGeometry, detail::GivenMaterial{traversed}, from, plane, direction, state, factors, carried, carriedFactors, nullptr, &reached);
      if (reached.status != PropagationStatus::kOk || follow::beyondHalfTurn(curvature * reached.pathLength)) {
        return false;
      }
      if (!transported) {
        certain = true;
        return true;
      }
      Scalar cov[kBoundCovSize]{};
      covarianceFromFactors(carriedFactors, cov);
      const Scalar margin0 = nSigma * sqrtOf(cov[covIndex(kLoc0, kLoc0)]);
      const Scalar margin1 = nSigma * sqrtOf(cov[covIndex(kLoc1, kLoc1)]);
      certain = certain || (o2::gpu::CAMath::Abs(carried.loc0()) <= plane.bounds.halfX - margin0 && o2::gpu::CAMath::Abs(carried.loc1()) <= plane.bounds.halfY - margin1);
      return true;
    });
    countWork(WorkCounter::kFollowHoles, crossed ? 1U : 0U);
    return crossed;
  }

  const IterationParameters<Det>* GPUrestrict() mParameters = nullptr;
  const TimeFrame<Det>* mFrame = nullptr;
  const TrackingGeometry<Det>* mGeometry = nullptr;
  Propagator mPropagator;
  TrackView mTracks;
  const std::uint8_t* mUsed = nullptr;
  const std::uint32_t* mMaxCandidateWidthPS = nullptr;
  SensorCellsView mCells;
  Proposal* mProposals = nullptr;
  bool mInward = true;
  const BoundTrackState* mInwardStarts;
  std::uint32_t mTrackOffset = 0U;
};

namespace follow
{

template <std::size_t K>
struct Bid {
  const FollowProposal<K>* proposals = nullptr;
  std::uint32_t* slots = nullptr;
  std::uint32_t trackOffset = 0U;
  std::uint32_t trackCount = 0U;

  GPUhdi() void operator()(std::uint32_t track) const
  {
    const std::uint32_t priority = trackCount - (trackOffset + track);
    const auto& proposal = proposals[track];
    for (std::uint32_t i = 0; i < proposal.outwardCount; ++i) {
      o2::gpu::CAMath::AtomicMax(slots + proposal.outward[i], priority);
    }
    for (std::uint32_t i = 0; i < proposal.inwardCount; ++i) {
      o2::gpu::CAMath::AtomicMax(slots + proposal.inward[i], priority);
    }
  }
};

/// Keep each direction only through the first row on which another track has
/// the higher output-order priority. A later row won by this track is still
/// dropped: one bidding round does not retry a truncated continuation.
/// \a earlier counts the earlier iterations' follow apart.
template <std::size_t K>
struct Resolve {
  FollowProposal<K>* proposals = nullptr;
  const std::uint32_t* slots = nullptr;
  std::uint32_t trackOffset = 0U;
  std::uint32_t trackCount = 0U;
  bool earlier = false;

  GPUhdi() void operator()(std::uint32_t track) const
  {
    const std::uint32_t priority = trackCount - (trackOffset + track);
    auto& proposal = proposals[track];
    const auto proposed = static_cast<std::uint32_t>(proposal.outwardCount) + proposal.inwardCount;
    proposal.outwardCount = kept(proposal.outward, proposal.outwardCount, priority);
    proposal.inwardCount = kept(proposal.inward, proposal.inwardCount, priority);
    const auto left = static_cast<std::uint32_t>(proposal.outwardCount) + proposal.inwardCount;
    countWork(earlier ? WorkCounter::kFollowEarlierProposed : WorkCounter::kFollowProposed, proposed);
    countWork(earlier ? WorkCounter::kFollowEarlierOutbid : WorkCounter::kFollowOutbid, proposed - left);
  }

 private:
  [[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint8_t kept(const std::uint32_t* rows, std::uint8_t count, std::uint32_t priority) const
  {
    for (std::uint8_t i = 0U; i < count; ++i) {
      if (slots[rows[i]] != priority) {
        return i;
      }
    }
    return count;
  }
};

template <std::size_t K>
struct Combine {
  const ClusterList<K>* original = nullptr;
  const std::uint8_t* originalCount = nullptr;
  const FollowProposal<K>* proposals = nullptr;
  ClusterList<K>* rows = nullptr;
  std::uint8_t* counts = nullptr;
  std::uint32_t trackOffset = 0U;

  GPUhdi() void operator()(std::uint32_t element) const
  {
    const std::uint32_t track = trackOffset + element;
    const auto& proposal = proposals[element];
    ClusterList<K> combined;
    for (std::uint32_t i = 0; i < K; ++i) {
      combined.index[i] = ClusterList<K>::kNoCluster;
    }
    for (std::uint32_t i = 0; i < proposal.inwardCount; ++i) {
      combined.index[i] = proposal.inward[proposal.inwardCount - i - 1U];
    }
    const std::uint32_t kept = originalCount[track];
    for (std::uint32_t i = 0; i < kept; ++i) {
      combined.index[static_cast<std::uint32_t>(proposal.inwardCount) + i] = original[track].index[i];
    }
    for (std::uint32_t i = 0; i < proposal.outwardCount; ++i) {
      combined.index[static_cast<std::uint32_t>(proposal.inwardCount) + kept + i] = proposal.outward[i];
    }
    rows[element] = combined;
    counts[element] = static_cast<std::uint8_t>(kept + proposal.inwardCount + proposal.outwardCount);
  }
};

/// The second chance of a follow's rows whose refit on their track was
/// refused: \a accept(rows, count, outward, inward) tries the track's
/// \a trackCount rows \a track with the first \a outward outward and the
/// first \a inward inward rows of \a proposal, innermost first, for the
/// proposal's prefixes in the walks' order -- the outward rows first, then
/// the inward ones -- the longest first, the whole proposal left out. The
/// first it accepts is kept: \a proposal's counts become its. Whether one
/// was; without, \a proposal is as it was.
template <std::size_t K, typename Accept>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool keepPrefix(const std::uint32_t* track, std::uint32_t trackCount, FollowProposal<K>& proposal, const Accept& accept)
{
  const std::uint32_t outwardAdded = proposal.outwardCount;
  const std::uint32_t inwardAdded = proposal.inwardCount;
  for (std::uint32_t length = outwardAdded + inwardAdded; length-- > 1U;) {
    const auto outward = length < outwardAdded ? length : outwardAdded;
    const auto inward = length - outward;
    ClusterList<K> prefix{};
    std::uint32_t n = 0U;
    for (std::uint32_t i = inward; i-- > 0U;) {
      prefix.index[n++] = proposal.inward[i];
    }
    for (std::uint32_t i = 0; i < trackCount; ++i) {
      prefix.index[n++] = track[i];
    }
    for (std::uint32_t i = 0; i < outward; ++i) {
      prefix.index[n++] = proposal.outward[i];
    }
    if (accept(prefix, static_cast<std::uint8_t>(n), static_cast<std::uint8_t>(outward), static_cast<std::uint8_t>(inward))) {
      proposal.outwardCount = static_cast<std::uint8_t>(outward);
      proposal.inwardCount = static_cast<std::uint8_t>(inward);
      return true;
    }
  }
  return false;
}

/// The extended refit of each followed track. A refit the cut refuses or
/// that fails is tried again on shorter lists of the follow's rows
/// (`keepPrefix`); the rows beyond the one kept stay free. How short a track
/// may end is the cuts after the follow's.
template <DetectorLayout Det>
struct Refit {
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using TrackView = ColumnsView<TrackOf<kMaxClusters>::template RecordT>;

  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  TrackView tracks;
  FollowProposal<kMaxClusters>* proposals = nullptr;
  const ClusterList<kMaxClusters>* rows = nullptr;
  const std::uint8_t* counts = nullptr;
  std::uint32_t trackOffset = 0U;
  bool earlier = false;

  GPUhdi() void operator()(std::uint32_t element) const
  {
    const std::uint32_t track = trackOffset + element;
    auto& proposal = proposals[element];
    const auto added = static_cast<std::uint32_t>(proposal.outwardCount) + proposal.inwardCount;
    if (added == 0U) {
      return;
    }
    const std::uint8_t count = counts[element];
    const auto& combined = rows[element];
    if (accept(track, combined, count, proposal.outwardCount, proposal.inwardCount)) {
      return;
    }
    // The combined rows are the inward ones innermost first, the track's, the
    // outward ones.
    const bool shorter = keepPrefix(combined.index + proposal.inwardCount, count - added, proposal, [&](const ClusterList<kMaxClusters>& prefix, std::uint8_t n, std::uint8_t outward, std::uint8_t inward) { return accept(track, prefix, n, outward, inward); });
    if (!shorter) {
      proposal.outwardCount = 0U;
      proposal.inwardCount = 0U;
    }
    countWork(earlier ? WorkCounter::kFollowEarlierRefitRejected : WorkCounter::kFollowRefitRejected, added - proposal.outwardCount - proposal.inwardCount);
  }

 private:
  /// The track with \a list's rows (\a n of them, \a outward and \a inward
  /// of them the follow's) refitted: whether the fit passes the road's chi2
  /// cut; then it is written as the track, its added counts grown -- added
  /// to what an earlier follow added: an earlier iteration's track is
  /// followed again with `followEarlier`.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool accept(std::uint32_t track, const ClusterList<kMaxClusters>& list, std::uint8_t n, std::uint8_t outward, std::uint8_t inward) const
  {
    // The double solve: the fit is written as the track.
    const auto fit = fitMeasurements(propagator, *geometry, detail::LinkSteps{}, RowChain<Det>{.frame = frame, .rows = list.index}, static_cast<std::int32_t>(n), kinkBudget(*parameters));
    if (!passesRoadChi2(*parameters, fit)) {
      return false;
    }
    writeFit(tracks, track, fit, list, n, trackTimeBox(frame->measurements(), list.index, n));
    tracks.addedOutward[track] = static_cast<std::uint8_t>(tracks.addedOutward[track] + outward);
    tracks.addedInward[track] = static_cast<std::uint8_t>(tracks.addedInward[track] + inward);
    return true;
  }
};

/// The trim of doubtful end rows, after the refit, at both ends: a track
/// whose last row is one its follow added outward, or whose first row is one
/// it added inward, is refitted without it. Where that fit
/// passes the road's chi2 cut and the track one row shorter keeps the cuts
/// after the follow (`keptAfterFollow`), the row is dropped and the track
/// written with that fit if, from the fit's state at that end,
///  - on an active layer two rows or more of that layer pass the nominal
///    gate (free rows, the row itself among them -- nothing is marked
///    before `Mark`): an ambiguous row; or
///  - the row is less likely the track's than a chance row of its layer: the
///    Gaussian density of the prediction at the row,
///    exp(-chi2 / 2) / (2 pi sqrt(det S)), S the update's innovation
///    covariance, times how much more likely its cluster's spans are for the
///    track's crossing than for a row of the layer (`logSizeRatioAlong`, the
///    frame's shares), below the density of the layer's rows in the track's
///    time box (`layerDensity`); or it does not pass the nominal gate at
///    all.
/// Else the track stays as the refit left it. After a drop the new end row
/// is tested the same way while it is one the follow added there; the
/// outward end first. The rows dropped are not marked: they are free for the
/// iterations after.
template <DetectorLayout Det, bool Shape = false>
struct TrimAmbiguous {
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using TrackView = ColumnsView<TrackOf<kMaxClusters>::template RecordT>;

  /// The search of the step's rows, as a nominal step makes it (with \a Shape,
  /// the iteration's shape test).
  FollowStage<Det, Shape> search;
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  TrackView tracks;
  FollowProposal<kMaxClusters>* proposals = nullptr;
  std::uint32_t trackOffset = 0U;
  /// The layers' rows in time (`layerDensity`).
  LayerOccupancy occupancy{};

  GPUhdi() void operator()(std::uint32_t element) const
  {
    const std::uint32_t track = trackOffset + element;
    if (tracks.status[track] != PropagationStatus::kOk) {
      return;
    }
    trim(element, PropagationDirection::kForward);
    trim(element, PropagationDirection::kBackward);
  }

  /// The trim of \a element's last rows in \a direction: outward its last
  /// rows the follow added, inward its first (innermost) ones.
  GPUhdi() void trim(std::uint32_t element, PropagationDirection direction) const
  {
    const std::uint32_t track = trackOffset + element;
    auto& proposal = proposals[element];
    const bool outwardEnd = direction == PropagationDirection::kForward;
    std::uint32_t added = outwardEnd ? proposal.outwardCount : proposal.inwardCount;
    std::uint32_t count = tracks.count[track];
    // The outward rows are the track's last, the inward ones its first, innermost first (`Combine`).
    ClusterList<kMaxClusters> rows = tracks.clusters[track];
    while (added != 0U && count > 1U) {
      const std::uint32_t row = outwardEnd ? rows.index[count - 1U] : rows.index[0];
      const LayerID layer = geometry->surface(frame->measurements().surface[row]).layer;
      ClusterList<kMaxClusters> shorterRows = rows;
      if (outwardEnd) {
        shorterRows.index[count - 1U] = ClusterList<kMaxClusters>::kNoCluster;
      } else {
        for (std::uint32_t i = 0; i + 1U < count; ++i) {
          shorterRows.index[i] = rows.index[i + 1U];
        }
        shorterRows.index[count - 1U] = ClusterList<kMaxClusters>::kNoCluster;
      }
      const auto shorter = static_cast<std::uint8_t>(count - 1U);
      countWork(WorkCounter::kFollowTrimFits);
      // The double solve: the fit is written as the track (`writeFit`).
      const auto fit = fitMeasurements(propagator, *geometry, detail::LinkSteps{}, RowChain<Det>{.frame = frame, .rows = shorterRows.index}, static_cast<std::int32_t>(shorter), kinkBudget(*parameters));
      if (!passesRoadChi2(*parameters, fit) || !keptAfterFollow(*parameters, shorter, fit.state)) {
        return;
      }
      const auto box = trackTimeBox(frame->measurements(), shorterRows.index, shorter);
      const auto& from = outwardEnd ? fit.outwardState : fit.state;
      const auto evidence = search.rowEvidence(from, factorCovariance(from.cov), layer, box, direction, row);
      // An inactive layer's row is not ambiguous: its layer holds no hole.
      const bool ambiguous = !Detector<Det>::isInactiveLayer(layer) && evidence.passing >= 2U;
      bool unlikely = false;
      if (!ambiguous && evidence.window) {
        unlikely = !evidence.found || unlikelyRow(*frame, *geometry, row, layer, evidence.chi2, evidence.determinant, evidence.phi, evidence.theta, layerDensity(occupancy, layer, evidence.box));
      }
      if (!ambiguous && !unlikely) {
        return;
      }
      if (unlikely) {
        countWork(evidence.found ? WorkCounter::kFollowTrimUnlikely : WorkCounter::kFollowTrimOutsideGate);
      }
      writeFit(tracks, track, fit, shorterRows, shorter, box);
      --added;
      if (outwardEnd) {
        tracks.addedOutward[track] = static_cast<std::uint8_t>(tracks.addedOutward[track] - 1U);
        proposal.outwardCount = static_cast<std::uint8_t>(added);
      } else {
        tracks.addedInward[track] = static_cast<std::uint8_t>(tracks.addedInward[track] - 1U);
        proposal.inwardCount = static_cast<std::uint8_t>(added);
      }
      rows = shorterRows;
      count = shorter;
      countWork(WorkCounter::kFollowTrimmed);
    }
  }
};

template <std::size_t K>
struct Mark {
  const FollowProposal<K>* proposals = nullptr;
  std::uint8_t* used = nullptr;

  GPUhdi() void operator()(std::uint32_t track) const
  {
    const auto& proposal = proposals[track];
    for (std::uint32_t i = 0; i < proposal.outwardCount; ++i) {
      used[proposal.outward[i]] = kExclusive;
    }
    for (std::uint32_t i = 0; i < proposal.inwardCount; ++i) {
      used[proposal.inward[i]] = kExclusive;
    }
  }
};

} // namespace follow

template <DetectorLayout Det>
class Follow;

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the passes run from the host, not in a kernel unit
namespace follow
{

/// What the trim reads of the row next beyond a version's end, from that
/// version's state there (`TrimAmbiguous`).
struct TrimEvidence {
  std::uint32_t tested = 0U; ///< 0 where the version holds every added row there
  std::uint32_t window = 0U;
  std::uint32_t found = 0U;
  std::uint32_t passing = 0U;
  std::uint32_t unlikely = 0U; ///< `unlikelyRow`
  float chi2 = 0.F;
  float determinant = 0.F;
  float logSize = 0.F;
  float density = 0.F;
};

/// A track the trim could leave: the refitted track with the first \a outward
/// of the rows added outward and the first \a inward of those added inward,
/// fitted anew, with a trained score's inputs.
template <DetectorLayout Det>
struct TrimVersion {
  std::uint32_t outward = 0U;
  std::uint32_t inward = 0U;
  std::uint32_t count = 0U;
  std::uint32_t passes = 0U; ///< the road's chi2 cut
  TrimEvidence beyondOuter{};
  TrimEvidence beyondInner{};
  float pt = 0.F;
  ClusterList<maxChainLayers<Det>> rows{};
  std::array<float, kNFollowedTrackInputs<Det>> inputs{};
};

/// Every version of each track the trim is about to read, the whole track
/// first, for a study's replay of the trim.
template <DetectorLayout Det, bool Shape>
struct RecordTrimVersions {
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;

  TrimAmbiguous<Det, Shape> trim;
  std::vector<TrimVersion<Det>>* versions = nullptr;

  void operator()(std::uint32_t element) const
  {
    const std::uint32_t track = trim.trackOffset + element;
    auto& own = versions[element];
    own.clear();
    if (trim.tracks.status[track] != PropagationStatus::kOk) {
      return;
    }
    const auto& proposal = trim.proposals[element];
    const std::uint32_t outwardAdded = proposal.outwardCount;
    const std::uint32_t inwardAdded = proposal.inwardCount;
    const std::uint32_t count = trim.tracks.count[track];
    const ClusterList<kMaxClusters> all = trim.tracks.clusters[track];
    own.reserve(std::size_t{outwardAdded + 1U} * (inwardAdded + 1U));
    for (std::uint32_t outward = outwardAdded + 1U; outward-- > 0U;) {
      for (std::uint32_t inward = inwardAdded + 1U; inward-- > 0U;) {
        auto& version = own.emplace_back();
        version.outward = outward;
        version.inward = inward;
        const std::uint32_t first = inwardAdded - inward;
        version.count = count - first - (outwardAdded - outward);
        for (std::uint32_t i = 0; i < kMaxClusters; ++i) {
          version.rows.index[i] = i < version.count ? all.index[first + i] : ClusterList<kMaxClusters>::kNoCluster;
        }
        fit(version, all, first, count);
      }
    }
  }

 private:
  void fit(TrimVersion<Det>& version, const ClusterList<kMaxClusters>& all, std::uint32_t first, std::uint32_t count) const
  {
    const auto fit = fitMeasurements(trim.propagator, *trim.geometry, detail::LinkSteps{}, RowChain<Det>{.frame = trim.frame, .rows = version.rows.index}, static_cast<std::int32_t>(version.count), kinkBudget(*trim.parameters));
    version.passes = passesRoadChi2(*trim.parameters, fit) ? 1U : 0U;
    if (fit.status != PropagationStatus::kOk) {
      return;
    }
    const auto box = trackTimeBox(trim.frame->measurements(), version.rows.index, version.count);
    if (first + version.count < count) {
      version.beyondOuter = evidence(fit.outwardState, box, PropagationDirection::kForward, all.index[first + version.count]);
    }
    if (first != 0U) {
      version.beyondInner = evidence(fit.state, box, PropagationDirection::kBackward, all.index[first - 1U]);
    }
    version.pt = o2::gpu::CAMath::Abs(sinOf(fit.state.theta()) / fit.state.qOverP());
    followed_track::versionInputs(fit, version.rows, version.count, version.outward, version.inward, box, *trim.frame, *trim.geometry, trim.propagator, version.inputs.data());
  }

  [[nodiscard]] TrimEvidence evidence(const BoundTrackState& from, const TimeEstPS& box, PropagationDirection direction, std::uint32_t row) const
  {
    const auto& measurements = trim.frame->measurements();
    const LayerID layer = trim.geometry->surface(measurements.surface[row]).layer;
    const auto seen = trim.search.rowEvidence(from, factorCovariance(from.cov), layer, box, direction, row);
    TrimEvidence evidence{.tested = 1U, .window = seen.window ? 1U : 0U, .found = seen.found ? 1U : 0U, .passing = seen.passing, .chi2 = seen.chi2, .determinant = seen.determinant};
    if (seen.window) {
      evidence.density = layerDensity(trim.occupancy, layer, seen.box);
    }
    if (seen.found) {
      evidence.unlikely = unlikelyRow(*trim.frame, *trim.geometry, row, layer, seen.chi2, seen.determinant, seen.phi, seen.theta, evidence.density) ? 1U : 0U;
      if (trim.frame->shapes() != nullptr) {
        Scalar dir[3]{};
        unitDirectionOf(seen.phi, seen.theta, dir);
        evidence.logSize = logSizeRatioAlong<Det>(*trim.frame->shapes(), *trim.geometry, measurements, row, layer, dir);
      }
    }
    return evidence;
  }
};

/// What the follow's passes read and write (`runSequence`): the iteration's
/// parameters as the passes read them and as the host decides on them (one
/// object on the host, the device's copy and the host's on a device), the
/// track model, the tracks from \a trackOffset to \a trackCount, the used
/// mask (\a rowCount rows) and the passes' storage, one element per track
/// followed -- the inward starts only as many as `ownStarts`.
template <DetectorLayout Det>
struct Inputs {
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using TrackView = ColumnsView<TrackOf<kMaxClusters>::template RecordT>;
  using ConstTrackView = ColumnsConstView<TrackOf<kMaxClusters>::template RecordT>;

  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const IterationParameters<Det>* choices = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  TrackView tracks;
  ConstTrackView constTracks;
  std::uint32_t trackOffset = 0U;
  std::uint32_t trackCount = 0U;
  bool inward = false;
  bool earlier = false;
  std::uint8_t* used = nullptr;
  std::uint32_t rowCount = 0U;
  const std::uint32_t* maxCandidateWidthPS = nullptr;
  SensorCellsView cells;
  FollowProposal<kMaxClusters>* proposals = nullptr;
  std::uint32_t* bids = nullptr;
  ClusterList<kMaxClusters>* rows = nullptr;
  std::uint8_t* counts = nullptr;
  BoundTrackState* starts = nullptr;                 ///< `ownStarts` of them
  LayerOccupancy occupancy{};                        ///< the layers' rows in time (`TrimAmbiguous`)
  std::vector<TrimVersion<Det>>* versions = nullptr; ///< one per track, where a study records them (`RecordTrimVersions`)
  bool trim = true;                                  ///< false where the cluster judge shortens the tracks instead (ClusterJudge.h)
};

/// The host's launches of the follow's passes: each in its profile zone,
/// none of its own for the earlier iterations' tracks (`Follow::run`).
template <typename ForEach>
struct HostLaunch {
  ForEach* forEach;
  bool earlier = false;

  [[nodiscard]] profile::Phase phase(profile::Phase own) const { return earlier ? profile::Phase::kNone : own; }

  template <typename Body>
  void pass(profile::Phase own, std::uint32_t count, const Body& body) const
  {
    const profile::Zone zone{phase(own)};
    (*forEach)(count, body);
  }

  template <typename Stage>
  void propose(profile::Phase own, std::uint32_t count, const Stage& stage) const
  {
    pass(own, count, stage);
  }

  /// The bids zeroed in parallel, as the selection's slots are.
  void clearBids(std::uint32_t* bids, std::uint32_t rows) const
  {
    const profile::Zone zone{phase(profile::Phase::kFollowPropose)};
    (*forEach)(rows, [bids](std::uint32_t row) { bids[row] = 0U; });
  }

  /// A study's record of each track before the trim (`RecordTrimVersions`).
  template <typename Record>
  void record(std::uint32_t count, const Record& record) const
  {
    if (record.versions != nullptr) {
      (*forEach)(count, record);
    }
  }
};

/// How many of \a tracks need an inward start of their own
/// (`StartAtBeamLine`): all where an iteration of \a choices follows \a inward
/// with the beam constraint, else none, the inner states being the starts.
template <DetectorLayout Det>
[[nodiscard]] std::uint32_t ownStarts(const IterationParameters<Det>& choices, bool inward, std::uint32_t tracks)
{
  return inward && choices.beamConstraint ? tracks : 0U;
}

/// The follow over \a in's tracks, the host's and a device's alike: the bids
/// cleared, the inward starts of their own (`ownStarts`), the proposals, then
/// bid, resolve, combine, the refit, the trim of the ambiguous last rows (on
/// the iteration's own tracks) and the mark. The shape test and the rows' rate
/// are each its own instantiation. \a launch runs a pass (`pass(phase, count,
/// body)`), the proposals (`propose(phase, count, stage)`: a device's lanes)
/// and `clearBids(bids, rows)`.
template <DetectorLayout Det, typename Launch>
void runSequence(const Launch& launch, const Inputs<Det>& in)
{
  using profile::Phase;
  constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  const IterationParameters<Det>& choices = *in.choices;
  const std::uint32_t elements = in.trackCount - in.trackOffset;
  launch.clearBids(in.bids, in.rowCount);
  const BoundTrackState* starts = in.constTracks.state + in.trackOffset;
  if (ownStarts(choices, in.inward, elements) != 0U) {
    launch.pass(Phase::kFollowPropose, elements, StartAtBeamLine<Det>{in.parameters, in.frame, in.geometry, in.propagator, in.constTracks, in.starts, in.trackOffset});
    starts = in.starts;
  }
  withBools(
    [&]<bool Shape, bool Rate>(std::bool_constant<Shape>, std::bool_constant<Rate>) {
      const FollowStage<Det, Shape, Rate> stage{in.parameters, in.frame, in.geometry, in.propagator, in.constTracks, in.used, in.maxCandidateWidthPS, in.cells, in.proposals, in.inward, starts, in.trackOffset, in.occupancy};
      launch.propose(Phase::kFollowPropose, elements, stage);
    },
    choices.shapeTest, choices.rowRate);
  launch.pass(Phase::kFollowResolve, elements, Bid<kMaxClusters>{in.proposals, in.bids, in.trackOffset, in.trackCount});
  launch.pass(Phase::kFollowResolve, elements, Resolve<kMaxClusters>{in.proposals, in.bids, in.trackOffset, in.trackCount, in.earlier});
  launch.pass(Phase::kFollowResolve, elements, Combine<kMaxClusters>{in.constTracks.clusters, in.constTracks.count, in.proposals, in.rows, in.counts, in.trackOffset});
  launch.pass(Phase::kFollowRefit, elements, Refit<Det>{in.parameters, in.frame, in.geometry, in.propagator, in.tracks, in.proposals, in.rows, in.counts, in.trackOffset, in.earlier});
  // The ambiguous last rows trimmed, on the iteration's own
  // tracks, before the marks.
  if (!in.earlier) {
    withBools([&]<bool Shape>(std::bool_constant<Shape>) {
      const FollowStage<Det, Shape> search{in.parameters, in.frame, in.geometry, in.propagator, in.constTracks, in.used, in.maxCandidateWidthPS, in.cells, nullptr, false, nullptr, in.trackOffset};
      const TrimAmbiguous<Det, Shape> trim{
        .search = search,
        .parameters = in.parameters,
        .frame = in.frame,
        .geometry = in.geometry,
        .propagator = in.propagator,
        .tracks = in.tracks,
        .proposals = in.proposals,
        .trackOffset = in.trackOffset,
        .occupancy = in.occupancy,
      };
      launch.record(elements, RecordTrimVersions<Det, Shape>{.trim = trim, .versions = in.versions});
      if (in.trim) {
        launch.pass(Phase::kFollowRefit, elements, trim);
      }
    },
              choices.shapeTest);
  }
  launch.pass(Phase::kFollowMark, elements, Mark<kMaxClusters>{in.proposals, in.used});
}

} // namespace follow
#endif

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
/// Host orchestration and bounded storage of the follow: propose, then bid,
/// resolve, combine, refit, trim the
/// ambiguous last rows (`follow::TrimAmbiguous`) and mark. The
/// tracker runs it on an iteration's own tracks and, with `followEarlier`,
/// on the earlier iterations' tracks first; a device runs the same sequence
/// (`follow::runSequence`) with its own launches.
template <DetectorLayout Det>
class Follow
{
 public:
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  static constexpr auto kLayerCount = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  using Proposal = FollowProposal<kMaxClusters>;
  using Tracks = TrackRefit<Det>::Tracks;

  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mMemoryPool = std::move(pool);
    clearStorage();
  }

  /// The arrays back to the pool.
  void clearStorage() noexcept { deepVectorClear(mMemoryPool.get(), mProposals, mBids, mRows, mCounts); }

  /// Follow the tracks from \a trackOffset on, inward too with \a inward,
  /// each layer's candidates bound by \a maxCandidateWidthPS, the frame's
  /// widest time box there, the sensors
  /// near a crossing from \a cells. \a earlier: the earlier iterations'
  /// tracks (`followEarlier`), counted and timed apart -- within the
  /// caller's `kFollowEarlier` zone, no phase of its own.
  template <typename ForEach>
  [[nodiscard]] StageStatus run(ForEach forEach, const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, Tracks& tracks, std::uint32_t trackOffset, bool inward, bool earlier, std::span<std::uint8_t> used, std::span<const std::uint32_t, kLayerCount> maxCandidateWidthPS, SensorCellsView cells, follow::LayerOccupancy occupancy, std::vector<follow::TrimVersion<Det>>* versions = nullptr, bool trim = true)
  {
    using profile::Phase;
    return guardOutOfMemory([&] {
      const auto trackCount = tracks.size();
      const auto elements = trackCount - trackOffset;
      BoundedVector<BoundTrackState> starts(std::pmr::polymorphic_allocator<BoundTrackState>{mMemoryPool.get()});
      {
        const profile::Zone zone{earlier ? Phase::kNone : Phase::kFollowPropose};
        resizeBoundedVector(mProposals, elements, mMemoryPool.get());
        resizeBoundedVector(mBids, used.size(), mMemoryPool.get());
        resizeBoundedVector(mRows, elements, mMemoryPool.get());
        resizeBoundedVector(mCounts, elements, mMemoryPool.get());
        resizeBoundedVector(starts, follow::ownStarts(parameters, inward, elements));
      }
      follow::runSequence(follow::HostLaunch<ForEach>{.forEach = &forEach, .earlier = earlier}, follow::Inputs<Det>{
                                                                                                  .parameters = &parameters,
                                                                                                  .choices = &parameters,
                                                                                                  .frame = &frame,
                                                                                                  .geometry = &geometry,
                                                                                                  .propagator = propagator,
                                                                                                  .tracks = tracks.view(),
                                                                                                  .constTracks = static_cast<const Tracks&>(tracks).view(),
                                                                                                  .trackOffset = trackOffset,
                                                                                                  .trackCount = trackCount,
                                                                                                  .inward = inward,
                                                                                                  .earlier = earlier,
                                                                                                  .used = used.data(),
                                                                                                  .rowCount = static_cast<std::uint32_t>(used.size()),
                                                                                                  .maxCandidateWidthPS = maxCandidateWidthPS.data(),
                                                                                                  .cells = cells,
                                                                                                  .proposals = mProposals.data(),
                                                                                                  .bids = mBids.data(),
                                                                                                  .rows = mRows.data(),
                                                                                                  .counts = mCounts.data(),
                                                                                                  .starts = starts.data(),
                                                                                                  .occupancy = occupancy,
                                                                                                  .versions = versions,
                                                                                                  .trim = trim,
                                                                                                });
      return StageStatus::kComplete;
    });
  }

  /// Each track's proposal after the passes: the rows it took.
  [[nodiscard]] std::span<const Proposal> proposals() const { return mProposals; }
  [[nodiscard]] std::span<Proposal> proposals() { return mProposals; }

  /// Proposal \a first + i taken from proposal kept[i], for every i, as the
  /// tracker drops short tracks in parallel: \a kept ascends
  /// and kept[i] >= first + i, so the moves go through a scratch.
  /// \a forEach(count, body) runs body(i) for i in [0, count).
  template <typename Index, typename ForEach>
  void keepProposals(std::span<const Index> kept, Index first, const ForEach& forEach)
  {
    const auto count = static_cast<Index>(kept.size());
    const auto move = [&](auto& values) {
      using Value = std::remove_reference_t<decltype(values)>::value_type;
      BoundedVector<Value> scratch(std::pmr::polymorphic_allocator<Value>{mMemoryPool.get()});
      resizeBoundedVector(scratch, count);
      forEach(count, [&](Index at) { scratch[at] = values[kept[at]]; });
      forEach(count, [&](Index at) { values[first + at] = scratch[at]; });
    };
    move(mProposals);
  }
  void truncateProposals(std::uint32_t count) { mProposals.resize(count); }

 private:
  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  BoundedVector<Proposal> mProposals;
  BoundedVector<std::uint32_t> mBids;
  BoundedVector<ClusterList<kMaxClusters>> mRows;
  BoundedVector<std::uint8_t> mCounts;
};
#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_FOLLOW_H_

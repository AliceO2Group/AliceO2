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

/// \file JoinStudy.h
/// \brief The track join (TrackJoin.h) run again on each iteration's tracks
///        as the join left them, nothing applied: every pair its search
///        lists, why it refuses one, and the truth's pairs it does not list.
///
/// Per iteration, after the tracker's join (its tracks after the follow, the
/// length cut and the join): the join's own steps -- its search (`join::Find`,
/// both ways, the earlier tracks' ends and starts listed as the join lists
/// them), its score (`join::Score`), each piece's least score (`join::Pick`)
/// and one piece per earlier track (`host_algorithms::firstPerKey`) -- and per
/// pair what the join makes of it (`JoinPair`). Against the truth: the two
/// tracks' particles (a good track's, else the majority's), the pair the same
/// particle, a parent and its daughter (either way), two daughters of one
/// mother, unrelated, or with a fake; and every pair of one particle's good
/// tracks, an earlier one and a piece with no layer in common, that the search
/// did not list (kind `missed`), with the search's reach.
///
/// `JoinPair`, `testJoinPair` and `reachJoinPair` serve the bench's clone
/// joins too.

#ifndef GTRK_STUDY_JOINSTUDY_H_
#define GTRK_STUDY_JOINSTUDY_H_

#include "GenericTracking/Base/HostAlgorithms.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/CandidateWindow.h"
#include "GenericTracking/Tracking/ElementFunctors.h"
#include "GenericTracking/Tracking/MeasurementGrid.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackJoin.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Study/TrackComparison.h"
#include "GenericTracking/Study/TrackingInput.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace o2::gtrk::study
{

/// What the join makes of one pair of tracks: the piece (a later
/// iteration's track), its partner, which of them is the inner track, the
/// join's tests without a fit (`join::pairAdmitted`, and the facts it
/// combines), the joined rows' fit (`join::joinedFit`, the one the score
/// makes), the road's chi2 cut inward on it (`passesRoadChi2`), the
/// degrees of freedom the join adds and the score (`join::pairScore`,
/// infinite where refused: a refused pair that passes inward and adds degrees
/// of freedom was refused by the outward pass's chi2); and, asked for a pair
/// the search did not list, whether the search reaches the partner's layer
/// from the piece's end (`join::reached`) and the partner's row against the
/// piece's window there.
struct JoinPair {
  std::uint32_t piece = 0U;
  std::uint32_t partner = 0U;
  bool pieceInner = false;
  LayerID innerLayer = 0; ///< the junction: the inner track's outermost row's layer
  LayerID outerLayer = 0; ///< and the outer track's innermost row's
  bool admitted = false;
  bool disjoint = false; ///< no layer in common
  bool time = false;     ///< the time boxes overlap
  bool charge = false;   ///< the charges agree
  PropagationStatus status = PropagationStatus::kOk;
  double chi2 = std::numeric_limits<double>::quiet_NaN();
  std::int32_t ndf = 0;
  double outwardChi2 = std::numeric_limits<double>::quiet_NaN();
  std::int32_t kinks = 0;
  std::int32_t outwardKinks = 0;
  std::int32_t kinkAt = 99; ///< the inward pass's last kink against the junction, 99 for none
  bool passes = false;
  std::int32_t addedNdf = 0;
  Scalar score = std::numeric_limits<Scalar>::infinity();
  std::int32_t linked = -1;                                      ///< -1 not asked
  double endDistance = std::numeric_limits<double>::quiet_NaN(); ///< the larger of its distances in the window's half widths

  [[nodiscard]] std::uint32_t inner() const { return pieceInner ? piece : partner; }
  [[nodiscard]] std::uint32_t outer() const { return pieceInner ? partner : piece; }
};

/// \a pair's tests and fit (`JoinPair`) on \a view's tracks, each with its
/// iteration's \a parameters (every iteration's).
template <DetectorLayout Det, typename View>
void testJoinPair(const IterationParameters<Det>* parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, const View& view, JoinPair& pair)
{
  const auto inner = pair.inner();
  const auto outer = pair.outer();
  const auto& measurements = frame.measurements();
  pair.innerLayer = geometry.surface(measurements.surface[view.clusters[inner].index[view.count[inner] - 1U]]).layer;
  pair.outerLayer = geometry.surface(measurements.surface[view.clusters[outer].index[0]]).layer;
  pair.admitted = join::pairAdmitted(frame, geometry, view, inner, outer);
  pair.disjoint = (rowLayers(measurements, geometry, view.clusters[inner].index, view.count[inner]) & rowLayers(measurements, geometry, view.clusters[outer].index, view.count[outer])) == 0U;
  pair.time = TimeEstPS{.start = view.timePS[inner], .width = view.widthPS[inner]}.isCompatible({.start = view.timePS[outer], .width = view.widthPS[outer]});
  pair.charge = (view.outwardState[inner].qOverP() > 0.F) == (view.state[outer].qOverP() > 0.F);
  if (!pair.admitted) {
    return;
  }
  // The fit the score makes, for what the score keeps of it only as a refusal.
  const auto& own = parameters[view.iteration[inner]];
  ClusterList<maxChainLayers<Det>> rows;
  std::uint8_t count = 0U;
  const auto fit = join::joinedFit<Scalar>(own, frame, geometry, propagator, view, inner, outer, rows, count);
  pair.status = fit.status;
  pair.chi2 = static_cast<double>(fit.chi2);
  pair.ndf = fit.ndf;
  pair.outwardChi2 = static_cast<double>(fit.outwardChi2);
  pair.kinks = fit.kinks;
  pair.outwardKinks = fit.outwardKinks;
  pair.kinkAt = fit.kinkMeasurement < 0 ? 99 : fit.kinkMeasurement - static_cast<std::int32_t>(view.count[inner]);
  pair.passes = passesRoadChi2(own, fit);
  pair.addedNdf = fit.ndf - view.ndf[inner] - view.ndf[outer];
  pair.score = join::pairScore(parameters, frame, geometry, propagator, view, inner, outer);
}

/// \a pair's reach (`JoinPair`): the search from the piece's end -- inward
/// from its inner state where it is the outer track, else outward -- each
/// layer's candidates bound by \a widthPS.
template <DetectorLayout Det, typename View, typename Widths>
void reachJoinPair(const IterationParameters<Det>* parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, const View& view, const Widths& widthPS, JoinPair& pair)
{
  const auto& measurements = frame.measurements();
  const bool inward = !pair.pieceInner;
  const auto piece = pair.piece;
  const auto direction = inward ? PropagationDirection::kBackward : PropagationDirection::kForward;
  const BoundTrackState& state = inward ? view.state[piece] : view.outwardState[piece];
  const auto pieceEnd = inward ? view.clusters[piece].index[0] : view.clusters[piece].index[view.count[piece] - 1U];
  const auto partnerEnd = inward ? view.clusters[pair.partner].index[view.count[pair.partner] - 1U] : view.clusters[pair.partner].index[0];
  const LayerID target = geometry.surface(measurements.surface[partnerEnd]).layer;
  const auto& own = parameters[view.iteration[piece]];
  pair.linked = ((join::reached(own, geometry.surface(measurements.surface[pieceEnd]).layer, direction) >> target) & 1U) != 0U ? 1 : 0;
  const TimeEstPS box{.start = view.timePS[piece], .width = view.widthPS[piece]};
  CandidateWindow window;
  if (!follow::layerWindow(propagator, own, geometry, state, factorCovariance(state.cov), target, direction, box, widthPS[target], window)) {
    return;
  }
  const auto measurement = frame.measurement(partnerEnd);
  const double dPhi = std::abs(std::remainder(static_cast<double>(measurement.phi) - static_cast<double>(window.phiCentre), 2. * kPi<double>)) / static_cast<double>(window.phiHalfWidth);
  const double dSecond = std::abs(static_cast<double>(secondCoordinate<Det>(target, measurement.r, measurement.z)) - static_cast<double>(window.secondCentre)) / static_cast<double>(window.secondHalfWidth);
  pair.endDistance = std::max(dPhi, dSecond);
}

/// The columns of a `JoinPair`, from the junction's layers on, and its values
/// in the same order.
inline constexpr std::string_view kJoinPairColumns = "innerLayer,outerLayer,admitted,disjoint,time,charge,status,chi2,ndf,outwardChi2,kinks,outwardKinks,kinkAt,passes,addedNdf,score,linked,endDistance";
[[nodiscard]] inline std::string joinPairValues(const JoinPair& pair)
{
  return std::format("{},{},{:d},{:d},{:d},{:d},{},{:.4g},{},{:.4g},{},{},{},{:d},{},{:.4g},{},{:.3f}", static_cast<std::int32_t>(pair.innerLayer), static_cast<std::int32_t>(pair.outerLayer), pair.admitted, pair.disjoint, pair.time, pair.charge, static_cast<std::int32_t>(pair.status), pair.chi2, pair.ndf, pair.outwardChi2, pair.kinks,
                     pair.outwardKinks, pair.kinkAt, pair.passes, pair.addedNdf, static_cast<double>(pair.score), pair.linked, pair.endDistance);
}

template <DetectorLayout Det>
class JoinStudy
{
 public:
  JoinStudy(const std::string& path, const TrackingTruth& truth) : mOut(path), mTruth(&truth)
  {
    if (!mOut) {
      throw std::runtime_error("cannot write " + path);
    }
    mOut << "kind,iteration,piece,partner,partnerIteration,pieceInner,countInner,countOuter," << kJoinPairColumns << ",best,winner,truth,particleInner,particleOuter,pdgInner,pdgOuter,originPiece,ptPiece,etaPiece\n";
  }

  /// The join again after one iteration (\a iteration, \a tracker's).
  template <typename Observation, typename Tracker>
  void observe(const Observation& iteration, const Tracker& tracker, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator)
  {
    const auto& tracks = *iteration.tracks;
    const auto view = tracks.view();
    const auto size = static_cast<std::uint32_t>(tracks.size());
    const auto offset = iteration.trackOffset;
    if (offset == 0U || offset == size) {
      return;
    }
    const auto pieces = size - offset;
    const IterationParameters<Det>* parameters = &tracker.iteration(0U);
    const auto widthPS = frameBounds(frame).widthPS;
    const HasRows hasRows{.status = view.status, .count = view.count};
    // The join's own decisions (`TrackJoin::choose`), serially: each piece's
    // pairs past the tests without a fit, their scores, each piece's least,
    // one piece per earlier track.
    detail::TaskArena arena(1);
    TrackJoin<Det> join(arena);
    join.setMemoryPool(std::make_shared<BoundedMemoryResource>());
    const auto serial = [](std::uint32_t count, const auto& body) {
      for (std::uint32_t i = 0; i < count; ++i) {
        body(i);
      }
    };
    if (join.choose(serial, pieces, parameters, frame, geometry, propagator, view, size, offset, std::span<const std::uint32_t, TrackJoin<Det>::kLayerCount>{widthPS}) != StageStatus::kComplete) {
      return;
    }
    const auto pairs = join.pairs().view();
    const auto pairOffsets = join.pairs().offsets();
    const auto partners = pairs.partner;
    const auto pieceInner = pairs.pieceInner;
    const auto scores = join.scores();
    const auto choices = join.choices();
    std::vector<std::uint8_t> won(pieces, 0U);
    for (const auto at : join.joined()) {
      won[at] = 1U;
    }
    const auto particleOf = [&](std::uint32_t track) { return trackParticle(mTruth->rows, std::span<const std::uint32_t>{view.clusters[track].index, view.count[track]}); };
    std::unordered_set<std::uint64_t> listed;
    for (std::uint32_t at = 0; at < pieces; ++at) {
      // The pair the piece chose: the first of its least score.
      bool chosen = false;
      for (auto k = pairOffsets[at]; k < pairOffsets[at + 1U]; ++k) {
        const auto piece = offset + at;
        listed.insert((std::uint64_t{piece} << 32U) | partners[k]);
        Pair pair{.join = {.piece = piece, .partner = partners[k], .pieceInner = pieceInner[k] != 0U}};
        const auto& choice = choices[at];
        pair.best = !chosen && choice.partner == partners[k] && choice.pieceInner == pair.join.pieceInner && exactlyEqual(choice.score, scores[k]);
        chosen = chosen || pair.best;
        pair.winner = pair.best && won[at] != 0U;
        testJoinPair(parameters, frame, geometry, propagator, view, pair.join);
        write(iteration.iteration, view, pair, particleOf);
      }
    }
    // The truth's pairs: one particle's good tracks, an earlier one and a
    // piece with no layer in common, the search's or not.
    const auto& measurements = frame.measurements();
    const auto layersOf = [&](std::uint32_t track) { return rowLayers(measurements, geometry, view.clusters[track].index, view.count[track]); };
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> earlierOf;
    for (std::uint32_t track = 0; track < offset; ++track) {
      if (hasRows(track)) {
        if (const auto [particle, good] = particleOf(track); good) {
          earlierOf[particle].push_back(track);
        }
      }
    }
    for (auto piece = offset; piece < size; ++piece) {
      if (!hasRows(piece)) {
        continue;
      }
      const auto [particle, good] = particleOf(piece);
      const auto found = earlierOf.find(particle);
      if (!good || found == earlierOf.end()) {
        continue;
      }
      for (const auto partner : found->second) {
        if ((layersOf(piece) & layersOf(partner)) != 0U || listed.contains((std::uint64_t{piece} << 32U) | partner)) {
          continue;
        }
        // The way the join would take them: the piece outer unless only the
        // other way passes its tests without a fit.
        const bool inner = !join::pairAdmitted(frame, geometry, view, partner, piece) && join::pairAdmitted(frame, geometry, view, piece, partner);
        Pair missed{.kind = "missed", .join = {.piece = piece, .partner = partner, .pieceInner = inner}};
        reachJoinPair(parameters, frame, geometry, propagator, view, widthPS, missed.join);
        testJoinPair(parameters, frame, geometry, propagator, view, missed.join);
        write(iteration.iteration, view, missed, particleOf);
      }
    }
  }

  /// The listed pairs, those the score refused, the pieces' choices and the
  /// winners, and the truth's pairs the search did not list, over the run.
  [[nodiscard]] std::vector<std::string> summary() const
  {
    return {std::format("join study: {} candidate pairs, {} refused, {} chosen, {} winners; {} pairs of one particle's good tracks not listed", mCounts[0], mCounts[1], mCounts[2], mCounts[3], mCounts[4])};
  }

 private:
  struct Pair {
    const char* kind = "candidate";
    JoinPair join;
    bool best = false;
    bool winner = false;
  };

  template <typename View, typename ParticleOf>
  void write(std::uint32_t iteration, const View& view, const Pair& pair, const ParticleOf& particleOf)
  {
    const auto& join = pair.join;
    const auto inner = join.inner();
    const auto outer = join.outer();
    const auto [innerParticle, innerGood] = particleOf(inner);
    const auto [outerParticle, outerGood] = particleOf(outer);
    const char* truth = "unrelated";
    const auto* innerTree = mTruth->trees.find(innerParticle);
    const auto* outerTree = mTruth->trees.find(outerParticle);
    if (!innerGood || !outerGood) {
      truth = "fake";
    } else if (innerParticle == outerParticle) {
      truth = "same";
    } else if (outerTree != nullptr && outerTree->mother == innerParticle) {
      truth = "daughter";
    } else if (innerTree != nullptr && innerTree->mother == outerParticle) {
      truth = "mother";
    } else if (outerTree != nullptr && innerTree != nullptr && outerTree->mother != kNoTreeParticle && outerTree->mother == innerTree->mother) {
      truth = "sibling";
    }
    const auto pieceParticle = join.pieceInner ? innerParticle : outerParticle;
    const auto found = mTruth->particles.find(pieceParticle);
    const bool known = found != mTruth->particles.end();
    const auto pdg = [&](std::uint64_t particle) {
      const auto at = mTruth->particles.find(particle);
      return at != mTruth->particles.end() ? at->second.pdg : 0;
    };
    mOut << std::format("{},{},{},{},{},{:d},{},{},{},{:d},{:d},{},{},{},{},{},{},{:.4f},{:.4f}\n", pair.kind, iteration, join.piece, join.partner, static_cast<std::int32_t>(view.iteration[join.partner]), join.pieceInner, view.count[inner],
                        view.count[outer], joinPairValues(join), pair.best, pair.winner, truth, innerParticle, outerParticle, pdg(innerParticle), pdg(outerParticle), known ? static_cast<std::int32_t>(found->second.origin) : -1,
                        known ? static_cast<double>(found->second.pt) : -1., known ? static_cast<double>(found->second.eta) : 0.);
    const bool missed = pair.kind == std::string_view{"missed"};
    ++mCounts[missed ? 4U : 0U];
    if (!missed) {
      mCounts[1] += std::isinf(join.score) ? 1U : 0U;
      mCounts[2] += pair.best ? 1U : 0U;
      mCounts[3] += pair.winner ? 1U : 0U;
    }
  }

  std::ofstream mOut;
  const TrackingTruth* mTruth = nullptr;
  std::array<std::uint32_t, 5> mCounts{};
};

} // namespace o2::gtrk::study

#endif

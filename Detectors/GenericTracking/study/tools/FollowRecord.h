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

/// \file FollowRecord.h
/// \brief The follow stage replayed by the bench's studies: the stage as an
///        iteration ran it, its walks recorded step by step through its
///        observer, the track it proposes, one step of it to a plane with
///        its window's material, and the layers' rows its rate reads.

#ifndef GTRK_STUDY_FOLLOWRECORD_H_
#define GTRK_STUDY_FOLLOWRECORD_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/CandidateWindow.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/MeasurementUpdate.h"
#include "GenericTracking/Tracking/SensorCells.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk::study
{

/// No row, a road's `ClusterList::kNoCluster`.
inline constexpr std::uint32_t kNoFollowRow = std::numeric_limits<std::uint32_t>::max();

/// A timeframe's rows by layer, as the follow's rate reads them
/// (`follow::LayerOccupancy`).
template <DetectorLayout Det>
class LayerRows
{
 public:
  LayerRows(const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry) : mOffsets(kLayers + 1U), mLower(frame.size()), mUpper(frame.size()), mAreas(follow::layerAreas(geometry))
  {
    follow::fillLayerOccupancy(frame, geometry, std::span{mOffsets}, std::span{mLower}, std::span{mUpper}, [](std::uint32_t count, const auto& body) {
      for (std::uint32_t layer = 0; layer < count; ++layer) {
        body(layer);
      }
    });
  }

  [[nodiscard]] follow::LayerOccupancy view() const { return {.offsets = mOffsets.data(), .lower = mLower.data(), .upper = mUpper.data(), .area = mAreas.data()}; }

 private:
  static constexpr auto kLayers = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  std::vector<std::uint32_t> mOffsets;
  std::vector<std::uint32_t> mLower;
  std::vector<std::uint32_t> mUpper;
  std::array<Scalar, kLayers> mAreas;
};

/// A row a step of the follow visited: what became of it and its update's
/// chi2.
struct FollowCandidate {
  std::uint32_t row = 0U;
  StepOutcome outcome = StepOutcome::kPasses;
  Scalar chi2 = 0.F;
  LayerID layer = 0;
};

/// A layer a step searched and its window.
struct FollowTarget {
  LayerID layer = 0;
  CandidateWindow window;
};

/// One step of a replayed follow: the layer it stepped from, its state and
/// factors before it, the row it stepped from, what it visited, the row it
/// took and that row's chi2, and whether it looked ahead.
struct FollowStep {
  LayerID layer = 0;
  BoundTrackState state;
  CovarianceFactors factors;
  std::uint32_t from = 0U;
  std::vector<FollowCandidate> candidates;
  std::vector<FollowTarget> targets;
  std::uint32_t choice = 0U;
  Scalar choiceChi2 = 0.F;
  bool lookahead = false;
  /// The lookahead's confirmations at a step more than one row passed:
  /// each passing row, its chi2, the next step's row that confirmed it
  /// (kNoFollowRow: none) and that row's chi2.
  struct Lookahead {
    std::uint32_t row = 0U;
    Scalar chi2 = 0.F;
    std::uint32_t next = 0U;
    Scalar nextChi2 = 0.F;
  };
  std::vector<Lookahead> lookaheads;
  /// The step's targets without a row, each with whether `crossesSensor`
  /// called it crossed.
  std::vector<std::pair<LayerID, bool>> holes;
};

/// One direction of a replayed follow: its steps and the rows it proposed,
/// in the order found; how it ended, the row the
/// unconfirmed drop removed (kNoFollowRow: none), the last row refused after it
/// at the layout's end (`followEndMaxSqrtDet`), and the first of the steps
/// the outward walk's tail made (`FollowStage::inactiveLayerTail`; the step
/// count without a tail).
struct FollowWalk {
  std::vector<FollowStep> steps;
  std::vector<std::uint32_t> raw;
  FollowEnd end = FollowEnd::kCapacity;
  std::uint32_t dropped = kNoFollowRow;
  std::uint32_t refused = kNoFollowRow;
  std::uint32_t tailFrom = std::numeric_limits<std::uint32_t>::max();
};

/// The follow's observer, writing each direction into its walk; \a from
/// follows the row each step starts from.
struct FollowRecorder : follow::NoObserver {
  mutable FollowWalk* walk = nullptr;
  std::uint32_t* from = nullptr;
  FollowWalk* outward = nullptr;
  FollowWalk* inward = nullptr;
  std::uint32_t outerFrom = kNoFollowRow;
  std::uint32_t innerFrom = kNoFollowRow;
  void begin(PropagationDirection direction) const
  {
    walk = direction == PropagationDirection::kForward ? outward : inward;
    *from = direction == PropagationDirection::kForward ? outerFrom : innerFrom;
  }
  void step(LayerID layer, const BoundParameters& state, const CovarianceFactors& factors, std::uint32_t /*rows*/) const
  {
    FollowStep one;
    one.layer = layer;
    one.state = withCovariance(state, factors);
    one.factors = factors;
    one.from = *from;
    one.choice = kNoFollowRow;
    walk->steps.push_back(std::move(one));
  }
  void target(LayerID layer, const CandidateWindow& window) const { walk->steps.back().targets.push_back({.layer = layer, .window = window}); }
  void hole(LayerID layer, bool crossed) const { walk->steps.back().holes.emplace_back(layer, crossed); }
  void candidate(LayerID layer, std::uint32_t row, StepOutcome outcome, Scalar chi2) const { walk->steps.back().candidates.push_back({.row = row, .outcome = outcome, .chi2 = chi2, .layer = layer}); }
  void taken(std::uint32_t row, Scalar chi2) const
  {
    walk->steps.back().choice = row;
    walk->steps.back().choiceChi2 = chi2;
    *from = row;
  }
  void lookahead(std::uint32_t /*passing*/) const { walk->steps.back().lookahead = true; }
  void lookaheadConfirmation(std::uint32_t row, Scalar chi2, std::uint32_t next, Scalar nextChi2) const { walk->steps.back().lookaheads.push_back({.row = row, .chi2 = chi2, .next = next, .nextChi2 = nextChi2}); }
  void unconfirmed(std::uint32_t row) const { walk->dropped = row; }
  void refusedEnd(std::uint32_t row) const { walk->refused = row; }
  void tail() const { walk->tailFrom = static_cast<std::uint32_t>(walk->steps.size()); }
  void end(FollowEnd why) const { walk->end = why; }
};

/// \a rows as a track's row list, no row past them.
template <std::size_t K>
[[nodiscard]] ClusterList<K> paddedRoad(std::span<const std::uint32_t> rows)
{
  ClusterList<K> road;
  std::ranges::fill(road.index, ClusterList<K>::kNoCluster);
  std::ranges::copy(rows, road.index);
  return road;
}

/// The rows of \a road with those a follow added, innermost first: \a inward
/// and \a outward in the order the walks took them.
[[nodiscard]] inline std::vector<std::uint32_t> followedChain(std::span<const std::uint32_t> inward, std::span<const std::uint32_t> road, std::span<const std::uint32_t> outward)
{
  std::vector<std::uint32_t> chain(inward.rbegin(), inward.rend());
  chain.insert(chain.end(), road.begin(), road.end());
  chain.insert(chain.end(), outward.begin(), outward.end());
  return chain;
}

/// \a body(refollow) with the follow of \a iteration (an iteration's
/// observation) as it ran: with the shape test or without,
/// reading the used mask \a used, the frames' widths \a widthPS and the
/// sensor cells \a cells, its tracks from \a first. refollow(inner, outer,
/// road, count, observe) follows the first count rows of road outward from
/// the state outer, inward from inner, updated with the beam line where the
/// iteration has the constraint, observe seeing every decision; it returns
/// the proposal.
template <DetectorLayout Det, typename Observation, typename Prop, typename Body>
void withFollow(const Observation& iteration, const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Prop& propagator, const std::uint8_t* used, const std::uint32_t* widthPS, const SensorCellsView& cells, std::uint32_t first, const Body& body)
{
  withBools(
    [&]<bool Shape>(std::bool_constant<Shape>) {
      const FollowStage<Det, Shape> stage{&parameters, &frame, &geometry, propagator, iteration.tracks->view(), used, widthPS, cells, nullptr, parameters.sharedInnermost == 0U, nullptr, first};
      body([&](const BoundTrackState& inner, const BoundTrackState& outer, const ClusterList<maxChainLayers<Det>>& road, std::uint32_t count, const auto& observe) {
        FollowProposal<maxChainLayers<Det>> proposal{};
        const auto inwardStart = parameters.beamConstraint ? follow::beamLineStart(propagator, parameters, geometry, frame, inner, road.index[0]) : inner;
        stage.follow(inner, outer, inwardStart, road, count, proposal, observe);
        return proposal;
      });
    },
    parameters.shapeTest);
}

/// Both walks of \a refollow (`withFollow`) from \a inner and \a outer on the
/// first \a count rows of \a road, recorded into \a inward and \a outward
/// through the stage's own sequencing (outward first, its narrowed time box
/// and walked count carried into the inward walk), with the rows each
/// proposes; the proposal.
template <typename Refollow, std::size_t K>
FollowProposal<K> recordFollow(const Refollow& refollow, const BoundTrackState& inner, const BoundTrackState& outer, const ClusterList<K>& road, std::uint32_t count, FollowWalk& inward, FollowWalk& outward)
{
  std::uint32_t from = road.index[0];
  const FollowRecorder recorder{{}, &inward, &from, &outward, &inward, road.index[count - 1U], road.index[0]};
  const auto proposal = refollow(inner, outer, road, count, recorder);
  outward.raw.assign(proposal.outward, proposal.outward + proposal.outwardCount);
  inward.raw.assign(proposal.inward, proposal.inward + proposal.inwardCount);
  return proposal;
}

/// The follow's step from \a state (\a factors) to \a plane in \a direction
/// with its window's material on the plane's layer (`follow::windowMaterial`),
/// as the window's candidates take it: the state there and its factors;
/// false where either fails.
template <DetectorLayout Det, typename Prop>
[[nodiscard]] bool followStepTo(const Prop& propagator, const IterationParameters<Det>& parameters, const TrackingGeometry<Det>& geometry, const BoundParameters& state, const CovarianceFactors& factors, const TrackingSurface& plane, PropagationDirection direction, BoundParameters& predicted, CovarianceFactors& predictedFactors)
{
  detail::StepMaterial traversed;
  return follow::windowMaterial(propagator, parameters, geometry, detail::LinkSteps{}, state, factors, plane.layer, direction, traversed) &&
         follow::transportCandidate(propagator, geometry, detail::GivenMaterial{traversed}, plane, direction, state, factors, predicted, predictedFactors);
}

/// That step to \a measurement's plane, updated with it: the state, its
/// factors and the update's chi2; false where any part fails.
template <DetectorLayout Det, typename Prop>
[[nodiscard]] bool followUpdateAt(const Prop& propagator, const IterationParameters<Det>& parameters, const TrackingGeometry<Det>& geometry, const BoundParameters& state, const CovarianceFactors& factors, const Measurement& measurement, PropagationDirection direction, BoundParameters& updated, CovarianceFactors& updatedFactors, Scalar& chi2)
{
  detail::StepMaterial traversed;
  return follow::windowMaterial(propagator, parameters, geometry, detail::LinkSteps{}, state, factors, geometry.planeOf(measurement).layer, direction, traversed) &&
         follow::updateCandidate(propagator, geometry, detail::GivenMaterial{traversed}, measurement, direction, state, factors, updated, updatedFactors, chi2);
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_FOLLOWRECORD_H_

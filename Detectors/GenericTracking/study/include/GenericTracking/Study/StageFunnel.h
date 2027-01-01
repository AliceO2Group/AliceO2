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

/// \file StageFunnel.h
/// \brief Where the findable particles are lost, stage by stage, in the
///        tracker's own run.
///
/// A particle above the pT floor with measurements on a chain of `minLayers`
/// layers is findable (TrackComparison.h). The funnel observes every
/// slice of every iteration and records, per findable particle, the longest
/// chain in clusters that is entirely its own -- every measurement carries it
/// among its labels -- at each stage: tracklets joined end to end, kept
/// triplets joined by a shared tracklet, kept triplets joined by kept
/// neighbours, the roads the walk gives, and the roads that passed the fit
/// and the pT floor (the selection's records). The longest of any iteration
/// counts. A particle without a good track is lost at the first stage whose
/// chain is shorter than `minLayers`; with a record of its own, at the
/// selection.
///
/// For the tracklets, the reason: each consecutive pair of the particle's own
/// measurements (two on a layout link, the segment crossing no other layer it
/// has a measurement on) on a link no iteration kept is tested again with the
/// parameters of each iteration that takes the link, in the order the stage
/// tests -- a measurement held by an earlier iteration's track, the source interval,
/// time, the turning point, the curvature (the pair's circle through the beam
/// line below the iteration's pT_min), the longitudinal test -- and what passes
/// them all was dropped for being on no path of minClusters, where the stage
/// drops those, or lost elsewhere: the grid's window, or the slicing. A
/// dropped one was made, so it counts for the tracklets' chain, and what its
/// particle misses beyond is the triplets' loss. An iteration from the seeding
/// vertices records no reasons, and its tracklets' chain is of the kept alone.
///
/// A particle is seeded in an iteration if one of that iteration's roads,
/// before the road fit, is entirely its own.
///
/// Beyond the stages, for the bench: the length funnel (`lengthReport`, the
/// found against their ceiling) and every record's chi2 (`recordChi2`, for
/// `--fakes-out`), whose inputs are kept only when asked (`keepReportInputs`).

#ifndef GTRK_STUDY_STAGEFUNNEL_H_
#define GTRK_STUDY_STAGEFUNNEL_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Base/Statistics.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LinkHoles.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackletContinuations.h"
#include "GenericTracking/Tracking/TrackletStage.h"
#include "GenericTracking/Study/Alice/Hits.h"
#include "GenericTracking/Study/MCTruth.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Study/TrackComparison.h"
#include "GenericTracking/Study/Validation.h"

#include "DetectorsBase/MatLayerCylSet.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace o2::gtrk::study
{

/// The stages of the funnel, in order; kFound last.
enum class FunnelStage : std::uint8_t { kTracklets,
                                        kTriplets,
                                        kNeighbours,
                                        kRoads,
                                        kFit,
                                        kTrackSelection,
                                        kFound,
                                        kCount };
inline constexpr std::size_t kFunnelStages = static_cast<std::size_t>(FunnelStage::kCount);
inline constexpr std::array<const char*, kFunnelStages> kFunnelStageNames{"tracklets", "triplets", "neighbours", "roads", "road fit", "selection", "found"};

/// Why a pair of a particle's measurements was not kept, in the order the
/// tracklet stage tests.
/// The curvature test is split by the particle's pT: below the iteration's
/// pT_min the loss is the iteration's choice; above it, the pair's circle
/// through the beam line is not the particle's.
enum class PairLoss : std::uint8_t { kLinkNotTaken,
                                     kUsed,
                                     kSourceInterval,
                                     kTime,
                                     kTurning,
                                     kCurvatureBelowPtMin,
                                     kCurvature,
                                     kLongitudinal,
                                     kWindow,
                                     kSourceWindow,
                                     kHole,
                                     kNoContinuation,
                                     kElsewhere,
                                     kCount };
inline constexpr std::size_t kPairLosses = static_cast<std::size_t>(PairLoss::kCount);
inline constexpr std::array<const char*, kPairLosses> kPairLossNames{"link not taken", "used", "source interval", "time", "turning point", "curvature below pT_min", "curvature above pT_min", "longitudinal", "outside the query's cells", "outside the source's disc window", "crosses another layer", "on no path", "window or slicing"};

/// The losses of a pair on a link the iteration takes: the pair cut's
/// (pairCutLoss), in its order, and those past it (lossPastCut).
inline constexpr std::array<PairLoss, 10> kPairCutLosses{PairLoss::kSourceInterval, PairLoss::kTime, PairLoss::kTurning, PairLoss::kCurvature, PairLoss::kLongitudinal, PairLoss::kWindow, PairLoss::kSourceWindow, PairLoss::kHole, PairLoss::kNoContinuation, PairLoss::kElsewhere};

/// The loss of a pair on \a link that passed the whole pair cut: on a link that
/// may not both start and end a path of minClusters (\a ends) the tracklet
/// stage drops it where it is on none.
template <DetectorLayout Det>
[[nodiscard]] PairLoss lossPastCut(const LinkPathEnds<Det>& ends, std::uint32_t link)
{
  return ends.mayStart[link] && ends.mayEnd[link] ? PairLoss::kElsewhere : PairLoss::kNoContinuation;
}

/// The pair cut on a pair of rows on \a link from \a vertex: the first test the
/// tracklet stage applies that it fails -- the source interval, time, the
/// turning point, the curvature, the longitudinal test -- or kElsewhere if it
/// passes them all; and the spatial terms as far as they were evaluated.
/// Includes the query's cells, the source's own disc window where the
/// iteration takes it (`discPairWindow`), and the direct-pair rule; the
/// stage's used, shape and bound tests are not replayed.
struct PairCutVerdict {
  PairLoss loss = PairLoss::kElsewhere;
  PairTerms terms{};
  bool emptyDirectRange = false; ///< no direct part of the query, rather than a pair crossing a hole
};

template <DetectorLayout Det>
[[nodiscard]] PairCutVerdict pairCutLoss(const TimeFrame<Det>& frame, const IterationParameters<Det>& parameters, const SeedingVertex& vertex, std::uint32_t link, std::uint32_t sourceRow, std::uint32_t targetRow)
{
  PairCutVerdict verdict;
  const auto sourceMeasurement = frame.measurement(sourceRow);
  const auto targetMeasurement = frame.measurement(targetRow);
  const auto source = pairPoint(sourceMeasurement);
  const auto target = pairPoint(targetMeasurement);
  const auto from = Det::layerLinks[link].from;
  const Scalar second = secondCoordinate<Det>(from, source.r, source.z);
  if (second < parameters.sourceMin[link] || second > parameters.sourceMax[link]) {
    verdict.loss = PairLoss::kSourceInterval;
    return verdict;
  }
  if (!timeBox(sourceMeasurement).isCompatible(timeBox(targetMeasurement))) {
    verdict.loss = PairLoss::kTime;
    return verdict;
  }
  const auto to = Det::layerLinks[link].to;
  // Only this target's membership matters: its width gives the same spatial
  // cells and suffices for the temporal extent of a compatible pair.
  auto window = candidateWindow(parameters.windows[link], timeBox(sourceMeasurement), sourceMeasurement.phi, source.r, source.z, timeBox(targetMeasurement).width);
  // The tracklet stage's disc window per source, an iteration with a minimum
  // momentum: the query's window, and part of the acceptance.
  const bool discWindow = parameters.discWindowMinP > 0.F && parameters.windows[link].kind == PairKind::kDisc;
  if (discWindow && !discPairWindow<Det>(parameters, to, source, sourceScattering<Det>(*parameters.material, parameters.pairCut, vertex, from, source), parameters.betweenBound[link], vertex.varTransverse, window)) {
    verdict.loss = PairLoss::kSourceWindow;
    return verdict;
  }
  const auto unclipped = window;
  const auto holes = parameters.holeLayers[link];
  if (holes != 0U) {
    const auto& span = parameters.layerSpans[to];
    const auto direct = directPairRange(holes, parameters.barrelLayers, parameters.layerSpans, to, source.r, source.z, span.low, span.high);
    const Scalar low = std::max(direct.low, window.secondCentre - window.secondHalfWidth);
    const Scalar high = std::min(direct.high, window.secondCentre + window.secondHalfWidth);
    if (!(low <= high)) {
      verdict.loss = PairLoss::kHole;
      verdict.emptyDirectRange = true;
      return verdict;
    }
    window.secondCentre = 0.5F * (low + high);
    window.secondHalfWidth = 0.5F * (high - low);
  }
  const auto& grid = frame.grid();
  const Scalar phi = targetMeasurement.phi < 0.F ? targetMeasurement.phi + kTwoPi<Scalar> : targetMeasurement.phi;
  const auto phiBin = grid.geometry().phiBinOf(to, phi);
  const auto secondBin = grid.geometry().secondBinOf(to, secondCoordinate<Det>(to, target.r, target.z));
  const auto visited = [&](const CandidateWindow& query) {
    const auto cells = grid.cellSpan(to, query, grid.geometry().allBlocks());
    const bool inPhi = (phiBin >= cells.firstPhi && phiBin < cells.phiEnd) || phiBin < cells.wrapEnd;
    const bool inSecond = secondBin >= cells.firstSecond && secondBin <= cells.lastSecond;
    return !cells.blocks.empty() && inPhi && inSecond;
  };
  if (!visited(window)) {
    // Outside the query only for its clip to the direct part: the pair
    // crosses another layer's envelope, not the window.
    verdict.loss = holes != 0U && visited(unclipped) ? PairLoss::kHole : PairLoss::kWindow;
    return verdict;
  }
  if (discWindow && !spatiallyCompatible(window, targetMeasurement.phi, target.r)) {
    verdict.loss = holes != 0U && spatiallyCompatible(unclipped, targetMeasurement.phi, target.r) ? PairLoss::kHole : PairLoss::kSourceWindow;
    return verdict;
  }
  const auto directPair = [&] {
    if (verdict.loss == PairLoss::kElsewhere && holes != 0U && segmentLeavesHole(holes, parameters.barrelLayers, parameters.layerSpans, source.r, source.z, target.r, target.z)) {
      verdict.loss = PairLoss::kHole;
    }
    return verdict;
  };
  Scalar spanX = 0.F;
  Scalar scatter = sourceScattering<Det>(*parameters.material, parameters.pairCut, vertex, from, source, spanX);
  Scalar between = 0.F;
  if (parameters.betweenBound[link] > 0.F) {
    const auto pair = betweenScattering<Det>(*parameters.material, parameters.pairCut, betweenSource<Det>(source, from, tablePointOf(parameters.pairCut, source)), link, to, vertex, source, target, spanX);
    between = pair.between;
    scatter *= pair.sourceScale;
  }
  if (parameters.impactMax > 0.F) {
    // A displaced iteration's test (TrackletStage.h, `displacedPairOf`): its
    // transverse part as the curvature, its z as the longitudinal test.
    const auto result = displacedPairOf(parameters, vertex, source, scatter, target, between);
    if (!result.transverse) {
      verdict.loss = PairLoss::kCurvature;
    } else if (!result.longitudinal) {
      verdict.loss = PairLoss::kLongitudinal;
    }
    return directPair();
  }
  verdict.terms = transversePairTerms(parameters.pairCut, vertex, source, scatter, target, between);
  if (!verdict.terms.beforeTurn) {
    verdict.loss = PairLoss::kTurning;
  } else if (!transverseCompatible(parameters.pairCut, verdict.terms)) {
    verdict.loss = PairLoss::kCurvature;
  } else {
    addLongitudinalPairTerms(verdict.terms, parameters.pairCut, vertex, source, scatter, target, between);
    if (!longitudinalCompatible(parameters.pairCut, verdict.terms)) {
      verdict.loss = PairLoss::kLongitudinal;
    }
  }
  return directPair();
}

/// Why a particle with a chain of kept triplets and neighbours of its own got
/// no road of its own: its outermost triplet below the iteration's start
/// level, raised above its own chain's level by a predecessor not its own (the
/// walk descends one level at a time) -- inside its chain, the walk leaving
/// it for the other's; below it, no triplet of its own before its innermost,
/// so the walk descends through the whole chain and on into the other's; or
/// with a triplet of its own before it but no neighbour to it (the neighbour
/// cut, or ordered generation linking only the highest level that has one) --
/// continued outward by a successor not its own (so not a start), or ending
/// off the iteration's end layers.
enum class RoadLoss : std::uint8_t { kNoChain,
                                     kStartLevel,
                                     kRaised,
                                     kRaisedBelow,
                                     kRaisedUnlinked,
                                     kContinued,
                                     kEndLayer,
                                     kOther,
                                     kCount };
inline constexpr std::size_t kRoadLosses = static_cast<std::size_t>(RoadLoss::kCount);
inline constexpr std::array<const char*, kRoadLosses> kRoadLossNames{"no chain this iteration", "below the start level", "raised inside its chain", "raised below its chain", "raised, own predecessor not linked", "continued by another's successor", "off the end layers", "other"};

/// Why a particle's longest road of its own was no record: its boxes share
/// no time, the fit's chi2, its propagation, the iteration's pT floor for the
/// road's length, the beam line; other if the road fit stage's tests take it
/// (`roadFitRefusal`).
enum class FitLoss : std::uint8_t { kNoRoad,
                                    kChi2,
                                    kPropagation,
                                    kPtFloor,
                                    kBeamLine,
                                    kOther,
                                    kTime,
                                    kCount };
inline constexpr std::size_t kFitLosses = static_cast<std::size_t>(FitLoss::kCount);
inline constexpr std::array<const char*, kFitLosses> kFitLossNames{"no road this iteration", "chi2", "propagation", "pT floor by length", "beam line", "other", "time"};

/// What a missed particle's fake -- a track it labels, with a measurement not
/// its own -- got wrong: one measurement, the innermost; one elsewhere; more.
enum class FakeKind : std::uint8_t { kNone,
                                     kInnermost,
                                     kOtherOne,
                                     kMore,
                                     kCount };
inline constexpr std::size_t kFakeKinds = static_cast<std::size_t>(FakeKind::kCount);
inline constexpr std::array<const char*, kFakeKinds> kFakeKindNames{"no fake of its own", "one wrong, the innermost", "one wrong elsewhere", "more wrong"};

/// What became of a particle's longest record of its own in an iteration,
/// after the road fit, in the order a record goes on (a later one is
/// further): not selected while no selected record holds a row of the
/// particle; not selected while one does -- a fake, a fake most of whose rows
/// are the particle's, another particle's good record -- or selected, then
/// dropped after the follow (its refit failed, fewer rows than the iteration
/// keeps, below the iteration's pT floor for its row count;
/// `keptAfterFollow`) or kept, with a row not the particle's or with its own
/// rows only.
enum class AfterFit : std::uint8_t { kNotSelected,
                                     kLostToFake,
                                     kLostToOwnFake,
                                     kLostToGood,
                                     kRefitFailed,
                                     kDroppedLength,
                                     kDroppedPtFloor,
                                     kKeptForeign,
                                     kKept,
                                     kCount };
inline constexpr std::size_t kAfterFits = static_cast<std::size_t>(AfterFit::kCount);
inline constexpr std::array<const char*, kAfterFits> kAfterFitNames{"not selected, no selected record on its rows", "lost to a fake", "lost to a fake mostly its own", "lost to another's good record", "refit failed", "dropped, too few rows after the follow", "dropped, below the pT floor for its rows", "kept with a row not its own", "kept, its own rows"};

/// The first stage a particle's chains fall short of \a minimum at, from the
/// longest chain of each stage; kTrackSelection if all reach it, kFound if found.
[[nodiscard]] inline FunnelStage firstLoss(const std::array<std::uint32_t, 5>& longest, std::uint32_t minimum, bool found)
{
  if (found) {
    return FunnelStage::kFound;
  }
  for (std::size_t stage = 0; stage < longest.size(); ++stage) {
    if (longest[stage] < minimum) {
      return static_cast<FunnelStage>(stage);
    }
  }
  return FunnelStage::kTrackSelection;
}

/// The longest chain in nodes ending at each node of \a edges that one ends
/// at; \a layerOf ranks the nodes so that every edge points to a higher rank.
template <typename LayerOf>
[[nodiscard]] std::unordered_map<std::uint32_t, std::uint32_t> chainLengths(std::vector<std::pair<std::uint32_t, std::uint32_t>> edges, LayerOf layerOf)
{
  std::ranges::sort(edges, {}, [&](const auto& edge) { return layerOf(edge.first); });
  std::unordered_map<std::uint32_t, std::uint32_t> length;
  for (const auto& [from, to] : edges) {
    const auto before = length.find(from);
    const std::uint32_t reached = (before == length.end() ? 1U : before->second) + 1U;
    auto& at = length[to];
    at = std::max(at, reached);
  }
  return length;
}

/// The longest chain in nodes of \a edges; 0 without any.
template <typename LayerOf>
[[nodiscard]] std::uint32_t longestChain(std::vector<std::pair<std::uint32_t, std::uint32_t>> edges, LayerOf layerOf)
{
  std::uint32_t result = 0U;
  for (const auto& [node, length] : chainLengths(std::move(edges), layerOf)) {
    result = std::max(result, length);
  }
  return result;
}

/// What the cut after the follow does with a track (`keptAfterFollow`):
/// keeps it, or drops it as its refit failed, for too few rows, or below the
/// iteration's pT floor for its rows.
enum class FollowCut : std::uint8_t { kKept,
                                      kRefitFailed,
                                      kTooFewRows,
                                      kPtFloor };

/// The cut after the follow on a track of \a count rows, \a state its refit.
template <DetectorLayout Det>
[[nodiscard]] FollowCut followCutOf(const IterationParameters<Det>& parameters, std::uint32_t count, const BoundTrackState& state)
{
  if (keptAfterFollow(parameters, count, state)) {
    return FollowCut::kKept;
  }
  return count < parameters.minClustersAfterFollow ? FollowCut::kTooFewRows : FollowCut::kPtFloor;
}

/// The cut after the follow on the track of selected record \a at as an
/// iteration's observation (Tracker.h `IterationObservation`) has it.
template <DetectorLayout Det, typename Observation>
[[nodiscard]] FollowCut followCutOf(const IterationParameters<Det>& parameters, const Observation& iteration, std::uint32_t at)
{
  if (iteration.followEndStatus[at] != PropagationStatus::kOk) {
    return FollowCut::kRefitFailed;
  }
  return followCutOf(parameters, iteration.followEndCount[at], iteration.followEndState[at]);
}

/// Where a particle's row lies against a track's rows of that particle, by
/// the distance from the particle's vertex, hypot(r, z - vz): nearer than
/// the nearest, further than the furthest, or between.
enum class RowSide : std::uint8_t { kInner,
                                    kBetween,
                                    kOuter };

/// A track's rows of a particle, to place the particle's other rows against
/// (`RowSide`).
class RowPlacement
{
 public:
  /// The rows of \a particle (vertex z \a vz [cm]) among \a track.
  RowPlacement(std::span<const TruthRow> rows, std::span<const std::uint32_t> track, std::uint64_t particle, float vz) : mRows{rows}, mVz{vz}
  {
    for (const auto row : track) {
      if (mRows[row].carries(particle)) {
        mLayers |= std::uint64_t{1} << mRows[row].layer;
        mNearest = std::min(mNearest, distance(row));
        mFurthest = std::max(mFurthest, distance(row));
      }
    }
  }

  /// The layers of the track's rows of the particle.
  [[nodiscard]] std::uint64_t layers() const { return mLayers; }

  [[nodiscard]] RowSide side(std::uint32_t row) const
  {
    const auto at = distance(row);
    return at < mNearest ? RowSide::kInner : (at > mFurthest ? RowSide::kOuter : RowSide::kBetween);
  }

 private:
  [[nodiscard]] float distance(std::uint32_t row) const { return std::hypot(mRows[row].r, mRows[row].z - mVz); }

  std::span<const TruthRow> mRows;
  float mVz = 0.F;
  std::uint64_t mLayers = 0U;
  float mNearest = std::numeric_limits<float>::max();
  float mFurthest = 0.F;
};

template <DetectorLayout Det, typename Controller>
class StageFunnel
{
  /// Each layer's position in layerOrder: every link points to a higher one,
  /// which the layer IDs do not (an FT3 disc links to a TRK barrel layer).
  static constexpr auto kLayerRank = [] {
    std::array<std::uint32_t, Detector<Det>::nLayers> rank{};
    for (std::uint32_t position = 0; position < layerOrder<Det>.size(); ++position) {
      rank[layerOrder<Det>[position]] = position;
    }
    return rank;
  }();
  /// The barrel layers, for the hole test (`segmentLeavesHole`).
  static constexpr std::uint64_t kBarrels = barrelLayerBits<Det>();

  /// The rank (kLayerRank) of \a row's layer.
  [[nodiscard]] std::uint32_t layerRankOf(std::uint32_t row) const { return kLayerRank[mRows[row].layer]; }

 public:
  using Frame = TimeFrame<Det>;
  using SliceObservation = Controller::SliceObservation;
  using IterationObservation = Controller::IterationObservation;

  /// \a minPtGeV: each iteration's pT_min. Throws std::invalid_argument for
  /// more iterations than a seeded mask holds.
  StageFunnel(const Frame& frame, std::span<const TruthRow> rows, const ParticleTable& truth, const ComparisonSettings& settings, const SeedingVertex& beamLine, std::vector<double> minPtGeV)
    : mRows{rows},
      mSettings{settings},
      mBeamLine{beamLine},
      mFrame{&frame},
      mMinPtGeV{std::move(minPtGeV)}
  {
    if (mMinPtGeV.size() > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::digits)) {
      throw std::invalid_argument(std::format("stage funnel: {} iterations, a seeded mask holds {}", mMinPtGeV.size(), std::numeric_limits<std::uint64_t>::digits));
    }
    forEachFindable(particleLayers(rows, settings), truth, settings, [&](std::uint64_t id, const ParticleTruth& particle, const ParticleLayers&) {
      mIndex[id] = static_cast<std::uint32_t>(mParticles.size());
      mParticles.push_back({
        .id = id,
        .pt = particle.pt,
        .vz = particle.vz,
        .species = std::abs(particle.pdg),
        .group = groupOf(particle),
        .bin = productionBin(particle, settings),
        .rows = {},
        .longestBy = {},
        .reasons = {},
        .roadLosses = {},
        .fitLosses = {},
        .recordChi2 = {},
        .pairsKept = {},
        .lostPairs = {},
        .droppedPairs = {},
        .fitRoadLayers = {},
        .raisedFits = {},
        .afterFit = {},
      });
    });
    // Each row's findable particles, and each particle's rows.
    mRowOffsets.assign(rows.size() + 1U, 0U);
    for (std::uint32_t row = 0; row < rows.size(); ++row) {
      mRowOffsets[row + 1U] = mRowOffsets[row];
      for (std::uint8_t i = 0; i < rows[row].count; ++i) {
        const auto found = mIndex.find(rows[row].particles[i]);
        if (found != mIndex.end()) {
          mRowParticles.push_back(found->second);
          mParticles[found->second].rows.push_back(row);
          ++mRowOffsets[row + 1U];
        }
      }
    }
  }

  void observeSlice(const Controller& tracker, const SliceObservation& slice)
  {
    beginIteration();
    const auto& parameters = tracker.iteration(slice.iteration);
    const auto& result = *slice.result;
    const auto tracklets = result.tracklets->view();
    const auto triplets = result.triplets->view();
    for (std::uint32_t i = 0; i < result.tracklets->size(); ++i) {
      const std::array<std::uint32_t, 2> ends{tracklets.source[i], tracklets.target[i]};
      bool owned = false;
      forEachOwner(ends, [&](std::uint32_t particle) {
        mPairs[particle].emplace_back(ends[0], ends[1]);
        owned = true;
      });
      if (owned) {
        mKept.insert(packKey(ends[0], ends[1]));
      }
    }
    for (std::uint32_t i = 0; i < result.triplets->size(); ++i) {
      const auto first = triplets.first[i];
      const std::array<std::uint32_t, 3> rows{tracklets.source[first], tracklets.target[first], tracklets.target[triplets.second[i]]};
      // The road counts of the slice that owns it: its first measurement in the core.
      const auto core = slice.slice->core[parameters.linkSources[tracklets.link[first]]];
      const bool owned = rows[0] >= core.begin && rows[0] < core.end;
      forEachOwner(rows, [&](std::uint32_t particle) {
        mTriplets[particle].emplace_back(packKey(rows[0], rows[1]), packKey(rows[1], rows[2]));
        if (owned) {
          mTripletInfo[particle][{packKey(rows[0], rows[1]), rows[2]}] = {
            .level = triplets.level[i],
            .successorAbove = slice.roads->successorAbove()[i] != 0U,
            .endLayer = parameters.linkTargets[tracklets.link[triplets.second[i]]],
          };
        }
      });
    }
    const auto from = result.neighbours->view().from;
    const auto offsets = result.neighbours->offsets();
    for (std::uint32_t to = 0; to + 1U < offsets.size(); ++to) {
      const auto shared = triplets.first[to];
      const auto b = tracklets.source[shared];
      const auto c = tracklets.target[shared];
      const auto d = tracklets.target[triplets.second[to]];
      for (auto edge = offsets[to]; edge < offsets[to + 1U]; ++edge) {
        const std::array<std::uint32_t, 4> rows{tracklets.source[triplets.first[from[edge]]], b, c, d};
        forEachOwner(rows, [&](std::uint32_t particle) { mNeighbours[particle].push_back(rows); });
      }
    }
    constexpr std::size_t kMax = maxChainLayers<Det>;
    const auto walk = slice.roads->walk(*result.triplets, *result.neighbours);
    for (std::uint32_t road = 0; road < slice.roads->roadCount(); ++road) {
      std::array<std::uint32_t, kMax - 2U> chain{};
      const auto length = walk(road, chain.data());
      std::array<std::uint32_t, kMax> rows{};
      rows[0] = tracklets.source[triplets.first[chain[0]]];
      rows[1] = tracklets.target[triplets.first[chain[0]]];
      for (std::uint32_t i = 0; i < length; ++i) {
        rows[i + 2U] = tracklets.target[triplets.second[chain[i]]];
      }
      const auto count = length + 2U;
      forEachOwner(std::span<const std::uint32_t>{rows.data(), count}, [&](std::uint32_t particle) {
        raise(particle, slice.iteration, FunnelStage::kRoads, count);
        mParticles[particle].seededBy |= std::uint64_t{1} << slice.iteration;
        auto& own = mOwnRoad[particle];
        if (count > own.size()) {
          own.assign(rows.begin(), rows.begin() + count);
        }
      });
    }
    const auto records = slice.records->view();
    for (std::uint32_t record = 0; record < slice.records->size(); ++record) {
      const auto count = static_cast<std::uint32_t>(records.count[record]);
      const std::span<const std::uint32_t> rows{records.clusters[record].index, count};
      const auto chi2 = static_cast<float>(records.chi2[record]);
      if (mKeepRecordChi2s) {
        const auto [kept, inserted] = mRecordChi2.try_emplace(recordKey(slice.iteration, rows), chi2);
        if (!inserted) {
          kept->second = std::min(kept->second, chi2);
        }
      }
      forEachOwner(rows, [&](std::uint32_t particle) {
        auto& p = mParticles[particle];
        const auto before = slice.iteration < p.longestBy.size() ? p.longestBy[slice.iteration][static_cast<std::size_t>(FunnelStage::kFit)] : 0U;
        raise(particle, slice.iteration, FunnelStage::kFit, count);
        p.recordChi2.resize(std::max<std::size_t>(p.recordChi2.size(), slice.iteration + 1U), -1.F);
        auto& best = p.recordChi2[slice.iteration];
        if (count > before || best < 0.F) {
          best = chi2;
        } else if (count == before) {
          best = std::min(best, chi2);
        }
        auto& own = mOwnRecord[particle];
        if (count > own) {
          mOwnRecordRows[particle].assign(rows.begin(), rows.end());
        }
        own = std::max(own, count);
      });
    }
  }

  /// The end of an iteration: its chains, the reasons for its lost pairs, and
  /// the used mask the next one reads.
  void observeIteration(const Controller& tracker, const IterationObservation& iteration)
  {
    beginIteration();
    const auto layerOf = [this](std::uint32_t row) { return layerRankOf(row); };
    if (mKeepOwnKept) {
      for (const auto& [particle, edges] : mPairs) {
        auto& kept = mOwnKept[particle];
        for (const auto& [a, b] : edges) {
          kept.insert(packKey(a, b));
        }
      }
    }
    if (iteration.iteration == 0U) {
      // The layers' spans from the loaded geometry, for the hole test.
      for (std::uint32_t layer = 0; layer < mSpans.size(); ++layer) {
        mSpans[layer] = layerSpan<Det>(static_cast<LayerID>(layer));
      }
    }
    mPathEnds.resize(std::max<std::size_t>(mPathEnds.size(), iteration.iteration + 1U));
    mPathEnds[iteration.iteration] = linkPathEnds(tracker.iteration(iteration.iteration));
    lostPairReasons(tracker.iteration(iteration.iteration), iteration.iteration);
    for (std::uint32_t particle = 0; particle < mParticles.size(); ++particle) {
      if (auto& dropped = mParticles[particle].droppedPairs; !dropped.empty()) {
        auto& edges = mPairs[particle];
        edges.insert(edges.end(), dropped.begin(), dropped.end());
        dropped.clear();
      }
    }
    for (auto& [particle, edges] : mPairs) {
      raise(particle, iteration.iteration, FunnelStage::kTracklets, longestChain(std::move(edges), layerOf));
    }
    for (auto& [particle, edges] : mTriplets) {
      // A triplet is an edge between its two tracklets; one more measurement each.
      std::vector<std::pair<std::uint32_t, std::uint32_t>> compact;
      std::unordered_map<std::uint64_t, std::uint32_t> ids;
      std::vector<std::uint32_t> layers;
      const auto id = [&](std::uint64_t key) {
        const auto [at, inserted] = ids.try_emplace(key, static_cast<std::uint32_t>(ids.size()));
        if (inserted) {
          layers.push_back(layerRankOf(static_cast<std::uint32_t>(key >> 32U)));
        }
        return at->second;
      };
      for (const auto& [first, second] : edges) {
        compact.emplace_back(id(first), id(second));
      }
      raise(particle, iteration.iteration, FunnelStage::kTriplets, longestChain(std::move(compact), [&](std::uint32_t node) { return layers[node]; }) + 1U);
    }
    for (auto& [particle, chains] : mNeighbours) {
      std::vector<std::pair<std::uint32_t, std::uint32_t>> compact;
      std::map<std::pair<std::uint64_t, std::uint32_t>, std::uint32_t> ids;
      std::vector<std::uint32_t> layers;
      const auto id = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        const auto [at, inserted] = ids.try_emplace({packKey(a, b), c}, static_cast<std::uint32_t>(ids.size()));
        if (inserted) {
          layers.push_back(layerRankOf(a));
        }
        return at->second;
      };
      for (const auto& rows : chains) {
        compact.emplace_back(id(rows[0], rows[1], rows[2]), id(rows[1], rows[2], rows[3]));
      }
      // The chain's outermost triplet: the longest chain's end.
      std::uint32_t longest = 0U;
      std::uint32_t end = 0U;
      for (const auto& [node, length] : chainLengths(std::move(compact), [&](std::uint32_t node) { return layers[node]; })) {
        if (length > longest) {
          longest = length;
          end = node;
        }
      }
      raise(particle, iteration.iteration, FunnelStage::kNeighbours, longest + 2U);
      if (longest + 2U >= static_cast<std::uint32_t>(mSettings.minLayers)) {
        const auto key = std::ranges::find_if(ids, [&](const auto& entry) { return entry.second == end; })->first;
        roadLoss(particle, iteration.iteration, tracker.iteration(iteration.iteration), longest, key, chains);
      }
    }
    {
      const auto& parameters = tracker.iteration(iteration.iteration);
      mTakenLinks.resize(std::max<std::size_t>(mTakenLinks.size(), iteration.iteration + 1U));
      auto& taken = mTakenLinks[iteration.iteration];
      for (std::uint32_t link = 0; link < Det::layerLinks.size(); ++link) {
        taken[link] = linkTaken(parameters, link);
      }
    }
    fitLosses(tracker.iteration(iteration.iteration), iteration.iteration);
    raisedFitLosses(tracker.iteration(iteration.iteration), iteration.iteration);
    afterFit(tracker.iteration(iteration.iteration), iteration);
    mIterations = std::max(mIterations, iteration.iteration + 1U);
    mUsed.assign(iteration.used.begin(), iteration.used.end());
    mPairs.clear();
    mTriplets.clear();
    mTripletInfo.clear();
    mRaisedChain.clear();
    mNeighbours.clear();
    mKept.clear();
    mOwnRoad.clear();
    mOwnRecord.clear();
    mOwnRecordRows.clear();
  }

  /// What only the bench's reports read, kept from here on (none by
  /// default): each particle's own kept pairs, for `lengthReport`, and with
  /// \a recordChi2s every record's chi2, for `recordChi2`.
  void keepReportInputs(bool recordChi2s)
  {
    mKeepOwnKept = true;
    mKeepRecordChi2s = recordChi2s;
  }

  /// The road fit to refit the roads that were no record with: the run's.
  void setRoadFit(const TrackingGeometry<Det>& tracking, const o2::base::MatLayerCylSet& material, const Propagator& propagator)
  {
    mTracking = &tracking;
    mMaterial = &material;
    mPropagator = propagator;
  }

  /// What one iteration did with a findable particle: its longest chain of its
  /// own at each stage (FunnelStage, tracklets to the road fit), its
  /// consecutive pairs' links the iteration took and did not keep, by the
  /// first test each fails, if its chain of neighbours reached the minimum without a road,
  /// why, and if its road was no record, why.
  struct IterationStages {
    std::array<std::uint32_t, 5> longest{};
    std::array<std::uint32_t, kPairLosses> lostPairs{};
    RoadLoss roadLoss = RoadLoss::kNoChain;
    FitLoss fitLoss = FitLoss::kNoRoad;
    float recordChi2 = -1.F; ///< the best chi2 of its longest records; -1 without one
  };

  /// Particle \a id's in \a iteration; none for a particle not findable.
  [[nodiscard]] std::optional<IterationStages> stages(std::uint64_t id, std::uint32_t iteration) const
  {
    const auto found = mIndex.find(id);
    if (found == mIndex.end()) {
      return std::nullopt;
    }
    const auto& particle = mParticles[found->second];
    IterationStages result;
    if (iteration < particle.longestBy.size()) {
      result.longest = particle.longestBy[iteration];
    }
    if (iteration < particle.reasons.size()) {
      result.lostPairs = particle.reasons[iteration];
    }
    if (iteration < particle.roadLosses.size()) {
      result.roadLoss = particle.roadLosses[iteration];
    }
    if (iteration < particle.fitLosses.size()) {
      result.fitLoss = particle.fitLosses[iteration];
    }
    if (iteration < particle.recordChi2.size()) {
      result.recordChi2 = particle.recordChi2[iteration];
    }
    return result;
  }

  /// Particle \a id's verdict over the whole run: the first stage without a chain of its own as long as the minimum,
  /// as if not found; of its consecutive pairs on the links no iteration kept
  /// (`lostPairReasons`), the test most fail first over the iterations whose
  /// pT_min it clears and that take the link; why its chain
  /// of neighbours gave no road, and why its longest road of its own was no
  /// record, with that road's layers -- each in the last iteration that saw
  /// one, and every reason any iteration gave, a bit per RoadLoss and FitLoss;
  /// for a chain raised from below, the fit of its own part.
  /// None where nothing was lost; none at all for a particle not findable.
  struct ParticleVerdict {
    FunnelStage lostAt = FunnelStage::kTrackSelection;
    std::optional<PairLoss> pairLoss;
    std::optional<RoadLoss> roadLoss;
    std::optional<FitLoss> fitLoss;
    std::uint64_t fitRoadLayers = 0U; ///< the refused road's layers, a bit each; 0 without a fit loss
    std::uint8_t roadLosses = 0U;     ///< a bit per RoadLoss of any iteration, kNoChain's never
    std::uint8_t fitLosses = 0U;      ///< a bit per FitLoss of any iteration, kNoRoad's never
    std::optional<FitLoss> raisedFit; ///< the fit of a raised chain's own part, kOther if it takes it (`raisedFitLosses`)
  };
  /// A particle's outward leg as the stages could join it: its layers with a
  /// measurement in the order it crossed them, each once; the longest chain
  /// along that order whose every step a layout link joins, and the longest
  /// whose every step one iteration whose pT_min it clears takes; the first
  /// consecutive pair no link joins, and the first a link joins but no such
  /// iteration takes, each as 100 x from + to, -1 for none.
  struct LegLinks {
    std::uint8_t rows = 0U;
    std::uint8_t linked = 0U;
    std::uint8_t taken = 0U;
    std::int32_t absent = -1;
    std::int32_t notTaken = -1;
  };
  /// LegLinks of particle \a id from \a leg, the layers of its MC crossings
  /// on its outward leg in time order (TrackingQA.h `outwardLeg`); none for a
  /// particle not findable.
  [[nodiscard]] std::optional<LegLinks> legLinks(std::uint64_t id, std::span<const LayerID> leg) const
  {
    const auto found = mIndex.find(id);
    if (found == mIndex.end()) {
      return std::nullopt;
    }
    const auto& particle = mParticles[found->second];
    const std::uint64_t measured = layerMaskOf(mRows, particle.rows);
    std::vector<LayerID> path;
    std::uint64_t seen = 0U;
    for (const auto layer : leg) {
      if (((measured >> layer) & 1U) != 0U && ((seen >> layer) & 1U) == 0U) {
        path.push_back(layer);
        seen |= std::uint64_t{1} << layer;
      }
    }
    LegLinks result{.rows = static_cast<std::uint8_t>(path.size())};
    // The longest chain along the path whose steps \a joins accepts.
    std::vector<std::uint32_t> length(path.size());
    const auto longest = [&](const auto& joins) {
      std::uint32_t best = 0U;
      for (std::size_t j = 0; j < path.size(); ++j) {
        length[j] = 1U;
        for (std::size_t i = 0; i < j; ++i) {
          if (const auto link = linkOf<Det>(path[i], path[j]); link != kNoLink && joins(link)) {
            length[j] = std::max(length[j], length[i] + 1U);
          }
        }
        best = std::max(best, length[j]);
      }
      return static_cast<std::uint8_t>(best);
    };
    result.linked = longest([](std::uint32_t) { return true; });
    std::vector<bool> anyTakes(Det::layerLinks.size(), false);
    for (std::size_t iteration = 0; iteration < mTakenLinks.size(); ++iteration) {
      if (iteration < mMinPtGeV.size() && static_cast<double>(particle.pt) < mMinPtGeV[iteration]) {
        continue;
      }
      const auto& taken = mTakenLinks[iteration];
      result.taken = std::max(result.taken, longest([&](std::uint32_t link) { return taken[link]; }));
      for (std::uint32_t link = 0; link < Det::layerLinks.size(); ++link) {
        anyTakes[link] = anyTakes[link] || taken[link];
      }
    }
    for (std::size_t i = 0; i + 1U < path.size(); ++i) {
      const auto link = linkOf<Det>(path[i], path[i + 1U]);
      const auto pair = (100 * static_cast<std::int32_t>(path[i])) + static_cast<std::int32_t>(path[i + 1U]);
      if (link == kNoLink && result.absent < 0) {
        result.absent = pair;
      } else if (link != kNoLink && !anyTakes[link] && result.notTaken < 0) {
        result.notTaken = pair;
      }
    }
    return result;
  }

  [[nodiscard]] std::optional<ParticleVerdict> particleVerdict(std::uint64_t id) const
  {
    const auto found = mIndex.find(id);
    if (found == mIndex.end()) {
      return std::nullopt;
    }
    const auto& particle = mParticles[found->second];
    std::array<std::uint32_t, kPairLosses> lost{};
    for (const auto& pair : particle.lostPairs) {
      if (particle.pairsKept.test(pair.link) || (pair.iteration < mMinPtGeV.size() && static_cast<double>(particle.pt) < mMinPtGeV[pair.iteration])) {
        continue;
      }
      ++lost[static_cast<std::size_t>(pair.loss)];
    }
    ParticleVerdict result{
      .lostAt = firstLoss(particle.longest, static_cast<std::uint32_t>(mSettings.minLayers), false),
      .pairLoss = std::nullopt,
      .roadLoss = std::nullopt,
      .fitLoss = std::nullopt,
      .fitRoadLayers = 0U,
      .roadLosses = 0U,
      .fitLosses = 0U,
      .raisedFit = std::nullopt,
    };
    if (const auto* const most = std::ranges::max_element(lost); *most > 0U) {
      result.pairLoss = static_cast<PairLoss>(most - lost.begin());
    }
    for (const auto loss : particle.roadLosses) {
      if (loss != RoadLoss::kNoChain) {
        result.roadLoss = loss;
        result.roadLosses |= static_cast<std::uint8_t>(1U << static_cast<std::uint32_t>(loss));
      }
    }
    for (std::size_t iteration = 0; iteration < particle.fitLosses.size(); ++iteration) {
      if (const auto loss = particle.fitLosses[iteration]; loss != FitLoss::kNoRoad) {
        result.fitLoss = loss;
        result.fitRoadLayers = particle.fitRoadLayers[iteration];
        result.fitLosses |= static_cast<std::uint8_t>(1U << static_cast<std::uint32_t>(loss));
      }
    }
    for (const auto loss : particle.raisedFits) {
      if (loss != FitLoss::kNoRoad) {
        result.raisedFit = loss;
      }
    }
    return result;
  }

  /// The chi2 of \a iteration's record on exactly \a rows, in any order
  /// (the best of its duplicates); none if no slice gave one, or without
  /// `keepReportInputs(true)` (for the road fakes).
  [[nodiscard]] std::optional<float> recordChi2(std::uint32_t iteration, std::span<const std::uint32_t> rows) const
  {
    const auto found = mRecordChi2.find(recordKey(iteration, rows));
    if (found == mRecordChi2.end()) {
      return std::nullopt;
    }
    return found->second;
  }

  /// Each findable particle's iterations with a road of its own, a bit each,
  /// by particle id.
  [[nodiscard]] std::unordered_map<std::uint64_t, std::uint64_t> seededBy() const
  {
    std::unordered_map<std::uint64_t, std::uint64_t> result;
    for (const auto& particle : mParticles) {
      result[particle.id] = particle.seededBy;
    }
    return result;
  }

  /// The report, against the run's \a tracks.
  [[nodiscard]] std::vector<std::string> report(const TrackRows& tracks) const
  {
    std::vector<bool> found(mParticles.size(), false);
    std::vector<FakeKind> fakes(mParticles.size(), FakeKind::kNone);
    for (const auto& track : tracks) {
      const auto particle = goodParticle(mRows, track);
      const auto at = mIndex.find(particle);
      if (at != mIndex.end()) {
        found[at->second] = true;
        continue;
      }
      // A fake: its label is the findable particle most of its measurements carry.
      std::uint32_t label = 0U;
      std::uint32_t most = 0U;
      for (const auto row : track) {
        for (auto candidate = mRowOffsets[row]; candidate < mRowOffsets[row + 1U]; ++candidate) {
          const auto id = mParticles[mRowParticles[candidate]].id;
          const auto count = static_cast<std::uint32_t>(std::ranges::count_if(track, [&](std::uint32_t other) { return mRows[other].carries(id); }));
          if (count > most) {
            most = count;
            label = mRowParticles[candidate];
          }
        }
      }
      if (most == 0U || most == track.size()) {
        continue;
      }
      const auto id = mParticles[label].id;
      const auto innermost = *std::ranges::min_element(track, {}, [&](std::uint32_t row) { return mRows[row].layer; });
      auto kind = FakeKind::kMore;
      if (most + 1U == track.size()) {
        kind = mRows[innermost].carries(id) ? FakeKind::kOtherOne : FakeKind::kInnermost;
      }
      auto& fake = fakes[label];
      fake = fake == FakeKind::kNone ? kind : std::min(fake, kind);
    }
    const auto bins = mSettings.productionEdges.size() + 1U;
    struct Row {
      std::uint64_t findable = 0U;
      std::array<std::uint64_t, kFunnelStages> byStage{};
      std::vector<std::array<std::uint64_t, kPairLosses>> reasons;
      std::vector<std::array<std::uint64_t, kRoadLosses>> roadLosses;
      std::vector<std::array<std::uint64_t, kFitLosses>> fitLosses;
      std::array<std::uint64_t, kFakeKinds> fakes{}; ///< of the missed
      /// Lost at the selection, by their records' furthest `AfterFit`.
      std::array<std::uint64_t, kAfterFits> afterFit{};
      /// Lost at the road fit, by species: all of them, and by the chi2 in the
      /// last iteration that gave them a road.
      std::map<std::int32_t, std::array<std::uint64_t, 2>> fitBySpecies;
    };
    // Physical primaries, material, other decays: one row each; V0s and
    // hyperons, decays in flight: one per production bin, then their sum.
    std::vector<std::pair<std::string, Row>> rows;
    const auto rowOf = [&](const Particle& particle) -> std::size_t {
      switch (particle.group) {
        case kPrimary:
          return 0U;
        case kV0:
          return 1U + particle.bin;
        case kInFlight:
          return 2U + bins + particle.bin;
        case kOtherDecay:
          return 3U + (2U * bins);
        default:
          return 4U + (2U * bins);
      }
    };
    rows.resize(5U + (2U * bins));
    std::string edges = "0";
    for (const auto edge : mSettings.productionEdges) {
      edges += std::format(", {:.1f}", edge);
    }
    const auto binName = [&](std::size_t bin) {
      const auto low = bin == 0U ? 0. : mSettings.productionEdges[bin - 1U];
      return bin < mSettings.productionEdges.size() ? std::format("[{:.1f},{:.1f})", low, mSettings.productionEdges[bin]) : std::format("[{:.1f},inf)", low);
    };
    rows[0].first = "physical primaries";
    for (std::size_t bin = 0; bin < bins; ++bin) {
      rows[1U + bin].first = "V0s, hyperons " + binName(bin);
      rows[2U + bins + bin].first = "in flight " + binName(bin);
    }
    rows[1U + bins].first = "V0s, hyperons, all";
    rows[2U + (2U * bins)].first = "in flight, all";
    rows[3U + (2U * bins)].first = "other decays";
    rows[4U + (2U * bins)].first = "material";
    const auto add = [&](Row& row, const Particle& particle, FunnelStage stage, FakeKind fake) {
      ++row.findable;
      ++row.byStage[static_cast<std::size_t>(stage)];
      if (stage != FunnelStage::kFound) {
        ++row.fakes[static_cast<std::size_t>(fake)];
      }
      if (stage == FunnelStage::kTrackSelection) {
        auto furthest = AfterFit::kNotSelected;
        for (const auto& record : particle.afterFit) {
          furthest = std::max(furthest, record.fate);
        }
        ++row.afterFit[static_cast<std::size_t>(furthest)];
      }
      if (stage == FunnelStage::kFit) {
        auto last = FitLoss::kNoRoad;
        for (const auto loss : particle.fitLosses) {
          last = loss == FitLoss::kNoRoad ? last : loss;
        }
        auto& species = row.fitBySpecies[particle.species];
        ++species[0];
        species[1] += last == FitLoss::kChi2 ? 1U : 0U;
        row.fitLosses.resize(std::max<std::size_t>(row.fitLosses.size(), mIterations));
        for (std::uint32_t iteration = 0; iteration < mIterations; ++iteration) {
          const auto loss = iteration < particle.fitLosses.size() ? particle.fitLosses[iteration] : FitLoss::kNoRoad;
          ++row.fitLosses[iteration][static_cast<std::size_t>(loss)];
        }
      }
      if (stage == FunnelStage::kRoads) {
        row.roadLosses.resize(std::max<std::size_t>(row.roadLosses.size(), mIterations));
        for (std::uint32_t iteration = 0; iteration < mIterations; ++iteration) {
          const auto loss = iteration < particle.roadLosses.size() ? particle.roadLosses[iteration] : RoadLoss::kNoChain;
          ++row.roadLosses[iteration][static_cast<std::size_t>(loss)];
        }
      }
      if (stage == FunnelStage::kTracklets) {
        row.reasons.resize(std::max(row.reasons.size(), particle.reasons.size()));
        for (std::size_t iteration = 0; iteration < particle.reasons.size(); ++iteration) {
          for (std::size_t reason = 0; reason < kPairLosses; ++reason) {
            row.reasons[iteration][reason] += particle.reasons[iteration][reason];
          }
        }
      }
    };
    for (std::size_t index = 0; index < mParticles.size(); ++index) {
      const auto& particle = mParticles[index];
      const auto stage = firstLoss(particle.longest, static_cast<std::uint32_t>(mSettings.minLayers), found[index]);
      add(rows[rowOf(particle)].second, particle, stage, fakes[index]);
      if (particle.group == kV0) {
        add(rows[1U + bins].second, particle, stage, fakes[index]);
      } else if (particle.group == kInFlight) {
        add(rows[2U + (2U * bins)].second, particle, stage, fakes[index]);
      }
    }
    std::vector<std::string> lines{
      std::format("stage funnel: the findable above {} GeV on a chain of {} layers, production {} [cm] in bins from {}; "
                  "found %, then the missed by the first stage without a chain of {} of their own (% of the findable)",
                  mSettings.minPtGeV, mSettings.minLayers, mSettings.productionAlongZ ? "|z|" : "radius", edges, mSettings.minLayers)};
    std::string seeded = std::format("  seeded, a road of its own, of {} findable, by iteration:", mParticles.size());
    for (std::uint32_t iteration = 0; iteration < mIterations; ++iteration) {
      seeded += std::format(" {} {}", iteration, std::ranges::count_if(mParticles, [&](const Particle& p) { return ((p.seededBy >> iteration) & 1U) != 0U; }));
    }
    lines.push_back(seeded + std::format(", any {}", std::ranges::count_if(mParticles, [](const Particle& p) { return p.seededBy != 0U; })));
    for (const auto& [name, row] : rows) {
      if (row.findable == 0U) {
        continue;
      }
      std::string line = std::format("  {:<28} {:>6} findable, found {:5.1f} %; lost at", name, row.findable, percent(row.byStage[static_cast<std::size_t>(FunnelStage::kFound)], row.findable));
      for (std::size_t stage = 0; stage + 1U < kFunnelStages; ++stage) {
        line += std::format(" {} {:.1f}", kFunnelStageNames[stage], percent(row.byStage[stage], row.findable));
      }
      lines.push_back(line);
      for (std::size_t iteration = 0; iteration < row.reasons.size(); ++iteration) {
        std::uint64_t total = 0U;
        for (const auto count : row.reasons[iteration]) {
          total += count;
        }
        std::string reasons = std::format("    lost at tracklets, iteration {}: {} links of consecutive pairs not kept:", iteration, total);
        for (std::size_t reason = 0; reason < kPairLosses; ++reason) {
          reasons += std::format(" {} {:.1f}", kPairLossNames[reason], percent(row.reasons[iteration][reason], total));
        }
        lines.push_back(reasons);
      }
      for (std::size_t iteration = 0; iteration < row.roadLosses.size(); ++iteration) {
        const auto lost = row.byStage[static_cast<std::size_t>(FunnelStage::kRoads)];
        std::string reasons = std::format("    lost at roads, iteration {}, of {}:", iteration, lost);
        for (std::size_t reason = 0; reason < kRoadLosses; ++reason) {
          reasons += std::format(" {} {:.1f}", kRoadLossNames[reason], percent(row.roadLosses[iteration][reason], lost));
        }
        lines.push_back(reasons);
      }
      for (std::size_t iteration = 0; iteration < row.fitLosses.size(); ++iteration) {
        const auto lost = row.byStage[static_cast<std::size_t>(FunnelStage::kFit)];
        std::string reasons = std::format("    lost at the road fit, iteration {}, of {}:", iteration, lost);
        for (std::size_t reason = 0; reason < kFitLosses; ++reason) {
          reasons += std::format(" {} {:.1f}", kFitLossNames[reason], percent(row.fitLosses[iteration][reason], lost));
        }
        lines.push_back(reasons);
      }
      const auto missed = row.findable - row.byStage[static_cast<std::size_t>(FunnelStage::kFound)];
      std::string fakeLine = std::format("    the {} missed, by their fake:", missed);
      for (std::size_t kind = 0; kind < kFakeKinds; ++kind) {
        fakeLine += std::format(" {} {:.1f}", kFakeKindNames[kind], percent(row.fakes[kind], missed));
      }
      lines.push_back(fakeLine);
      const auto atSelection = row.byStage[static_cast<std::size_t>(FunnelStage::kTrackSelection)];
      if (atSelection != 0U) {
        std::string afterLine = std::format("    lost at the selection, of {}, by the furthest of their records:", atSelection);
        for (std::size_t fate = 0; fate < kAfterFits; ++fate) {
          afterLine += std::format(" {} {:.1f}", kAfterFitNames[fate], percent(row.afterFit[fate], atSelection));
        }
        lines.push_back(afterLine);
      }
      if (!row.fitBySpecies.empty()) {
        std::string species = "    lost at the road fit by species, all (by chi2):";
        for (const auto& [pdg, counts] : row.fitBySpecies) {
          species += std::format(" {} {} ({})", speciesName(pdg), counts[0], counts[1]);
        }
        lines.push_back(species);
      }
    }
    return lines;
  }

  /// Every findable particle's records of its own (`afterFit`), one CSV line
  /// per particle and iteration with one, appended to \a path, the header
  /// first when the file is new or empty: its id, group, |PDG|, pT, whether
  /// it is found among \a tracks, the iteration, the record's rows, the fate,
  /// the winner's owner and shared rows, after the follow its track's rows
  /// and its own among them, and the layers (`AfterFitRecord`, in hex).
  void writeAfterFit(const std::string& path, const TrackRows& tracks) const
  {
    std::vector<bool> found(mParticles.size(), false);
    for (const auto& track : tracks) {
      if (const auto at = mIndex.find(goodParticle(mRows, track)); at != mIndex.end()) {
        found[at->second] = true;
      }
    }
    auto out = appendCsv(path, "id,group,species,pt,found,iteration,record,fate,winner,shared,followCount,followOwn,recordLayers,followLayers,missingInner,missingOuter,missingBetween");
    for (std::size_t index = 0; index < mParticles.size(); ++index) {
      const auto& p = mParticles[index];
      for (const auto& record : p.afterFit) {
        out << std::format("{},{},{},{:.9g},{},{},{},{},{},{},{},{},{:x},{:x},{:x},{:x},{:x}\n", p.id, kWinnerNames[p.group], p.species, p.pt, found[index] ? 1 : 0, record.iteration, record.record, static_cast<std::int32_t>(record.fate), kWinnerNames[record.winner], record.shared, record.followCount, record.followOwn, record.recordLayers, record.followLayers, record.missingInner, record.missingOuter, record.missingBetween);
      }
    }
  }

  /// Why the particles found are found shorter than they could be:
  /// for each findable particle with a
  /// good track among \a tracks, its ceiling -- the longest chain its own
  /// measurements make over the layout's links, any link, whatever an
  /// iteration takes -- against its longest good track, and, if shorter, the
  /// first stage whose longest chain of its own, over the iterations, falls
  /// below the ceiling; the selection if its records reached it.
  ///
  /// A particle short at the tracklets with a direct pair not kept: each
  /// pair of its longest chain of direct pairs that no iteration kept, by the
  /// first test it fails in the iteration of its track, \a iterations[i]
  /// being track i's.
  [[nodiscard]] std::vector<std::string> lengthReport(const TrackRows& tracks, std::span<const std::uint32_t> iterations, const Controller& tracker) const
  {
    std::vector<std::uint32_t> found(mParticles.size(), 0U);
    std::vector<std::uint32_t> foundIn(mParticles.size(), 0U);
    for (std::size_t track = 0; track < tracks.size(); ++track) {
      const auto at = mIndex.find(goodParticle(mRows, tracks[track]));
      if (at != mIndex.end() && tracks[track].size() > found[at->second]) {
        found[at->second] = static_cast<std::uint32_t>(tracks[track].size());
        foundIn[at->second] = iterations[track];
      }
    }
    constexpr std::size_t kLayerBits = std::numeric_limits<std::uint64_t>::digits;
    const auto links = [] {
      std::array<std::uint64_t, kLayerBits> result{};
      for (const auto& link : Det::layerLinks) {
        result[link.from] |= std::uint64_t{1} << link.to;
      }
      return result;
    }();
    const std::uint64_t barrels = barrelLayerBits<Det>();
    std::array<LayerSpan, kLayerBits> spans{};
    for (std::uint32_t layer = 0; layer < Detector<Det>::nLayers; ++layer) {
      spans[layer] = layerSpan<Det>(static_cast<LayerID>(layer));
    }
    struct Counts {
      std::uint64_t found = 0U;
      std::uint64_t complete = 0U;
      std::uint64_t belowLayers = 0U; ///< the ceiling below its distinct layers
      std::array<std::uint64_t, kFunnelStages - 1U> shortAt{};
      std::array<std::uint64_t, kFunnelStages - 1U> missingAt{};      ///< ceiling - found, summed
      std::array<std::uint64_t, kFunnelStages - 1U> stageShortfall{}; ///< ceiling - that stage's chain, summed
      /// Short at the tracklets: their chain as long as the direct pairs'
      /// longest, so only a pair over a layer crossed without a row joins the
      /// rest; or shorter, a direct pair not kept.
      std::array<std::uint64_t, 2> trackletsBy{};
      std::uint64_t overMiss = 0U;                           ///< of them, the direct pairs' longest below the ceiling
      std::array<std::uint64_t, kPairLosses> missingPairs{}; ///< the direct pairs not kept, by reason
      std::array<std::uint64_t, kPairLosses> firstMissing{}; ///< the innermost of each particle's
      std::map<std::pair<LayerID, LayerID>, std::uint64_t> missingLinks;
    };
    std::array<Counts, 2> counts; // physical primaries, all
    for (std::uint32_t index = 0; index < mParticles.size(); ++index) {
      if (found[index] == 0U) {
        continue;
      }
      const auto& particle = mParticles[index];
      std::vector<std::pair<std::uint32_t, std::uint32_t>> edges;
      std::uint64_t layers = 0U;
      for (const auto a : particle.rows) {
        layers |= std::uint64_t{1} << mRows[a].layer;
        for (const auto b : particle.rows) {
          if (((links[mRows[a].layer] >> mRows[b].layer) & 1U) != 0U) {
            edges.emplace_back(a, b);
          }
        }
      }
      // The same over the direct pairs alone, which cross no other layer
      // inside its span: what an iteration without skips can join.
      std::vector<std::pair<std::uint32_t, std::uint32_t>> direct;
      for (const auto& [a, b] : edges) {
        const auto holes = linkHoleLayers<Det>(mRows[a].layer, mRows[b].layer);
        if (!segmentLeavesHole(holes, barrels, spans.data(), mRows[a].r, mRows[a].z, mRows[b].r, mRows[b].z)) {
          direct.emplace_back(a, b);
        }
      }
      const auto layerOrderOf = [this](std::uint32_t row) { return layerRankOf(row); };
      const auto directPath = longestPath(direct, layerOrderOf);
      const auto directCeiling = static_cast<std::uint32_t>(directPath.size());
      const auto ceiling = std::max(longestChain(std::move(edges), layerOrderOf), found[index]);
      std::size_t stage = kFunnelStages - 2U; // the selection
      for (std::size_t s = 0; s < particle.longest.size(); ++s) {
        if (particle.longest[s] < ceiling) {
          stage = s;
          break;
        }
      }
      for (std::size_t group = 0; group < counts.size(); ++group) {
        if (group == 0U && particle.group != kPrimary) {
          continue;
        }
        auto& count = counts[group];
        ++count.found;
        count.belowLayers += ceiling < static_cast<std::uint32_t>(std::popcount(layers)) ? 1U : 0U;
        if (found[index] >= ceiling) {
          ++count.complete;
          continue;
        }
        ++count.shortAt[stage];
        if (stage == 0U) {
          ++count.trackletsBy[particle.longest[0] >= directCeiling ? 0U : 1U];
          count.overMiss += directCeiling < ceiling ? 1U : 0U;
          if (particle.longest[0] < directCeiling) {
            const auto& parameters = tracker.iteration(foundIn[index]);
            const auto kept = mOwnKept.find(index);
            bool first = true;
            for (std::size_t i = 1; i < directPath.size(); ++i) {
              const auto a = directPath[i - 1U];
              const auto b = directPath[i];
              if (kept != mOwnKept.end() && kept->second.contains(packKey(a, b))) {
                continue;
              }
              const auto link = linkOf<Det>(mRows[a].layer, mRows[b].layer);
              auto loss = link == kNoLink || !linkTaken(parameters, link) ? PairLoss::kLinkNotTaken : cutLoss(parameters, foundIn[index], link, a, b);
              if (loss == PairLoss::kCurvature && foundIn[index] < mMinPtGeV.size() && static_cast<double>(particle.pt) < mMinPtGeV[foundIn[index]]) {
                loss = PairLoss::kCurvatureBelowPtMin;
              }
              ++count.missingPairs[static_cast<std::size_t>(loss)];
              ++count.missingLinks[{mRows[a].layer, mRows[b].layer}];
              if (first) {
                ++count.firstMissing[static_cast<std::size_t>(loss)];
                first = false;
              }
            }
          }
        }
        count.missingAt[stage] += ceiling - found[index];
        count.stageShortfall[stage] += stage < particle.longest.size() ? ceiling - particle.longest[stage] : 0U;
      }
    }
    std::vector<std::string> lines{
      "length funnel: the found against their ceiling, the longest chain of their own over the layout's links; the shorter by the first stage "
      "whose longest chain of their own falls below it: particles (layers the found track misses, layers that stage's chain misses)"};
    constexpr std::array<const char*, 2> kNames{"physical primaries", "all"};
    for (std::size_t group = 0; group < counts.size(); ++group) {
      const auto& count = counts[group];
      std::string line = std::format("  {:<18} {} found, complete {:.1f} %, ceiling below their layers {:.1f} %; shorter at", kNames[group], count.found, percent(count.complete, count.found), percent(count.belowLayers, count.found));
      for (std::size_t stage = 0; stage < count.shortAt.size(); ++stage) {
        line += std::format(" {} {} ({}, {})", kFunnelStageNames[stage], count.shortAt[stage], count.missingAt[stage], count.stageShortfall[stage]);
      }
      lines.push_back(line);
      lines.push_back(
        std::format("    short at the tracklets: {} with a chain as long as their direct pairs' longest (only a pair over a layer crossed "
                    "without a row joins the rest), {} with a direct pair not kept; {} whose direct pairs' longest is below the ceiling",
                    count.trackletsBy[0], count.trackletsBy[1], count.overMiss));
      std::string reasons = "    their direct pairs not kept, by the first test failing in the iteration of their track, all (the innermost):";
      for (std::size_t reason = 0; reason < kPairLosses; ++reason) {
        reasons += std::format(" {} {} ({})", kPairLossNames[reason], count.missingPairs[reason], count.firstMissing[reason]);
      }
      lines.push_back(reasons);
      std::vector<std::pair<std::uint64_t, std::pair<LayerID, LayerID>>> byLink;
      byLink.reserve(count.missingLinks.size());
      for (const auto& [link, pairs] : count.missingLinks) {
        byLink.emplace_back(pairs, link);
      }
      std::ranges::sort(byLink, std::greater{});
      std::string top = "    by link (layers), the most:";
      for (std::size_t i = 0; i < std::min<std::size_t>(byLink.size(), 12U); ++i) {
        top += std::format(" {}-{}: {}", byLink[i].second.first, byLink[i].second.second, byLink[i].first);
      }
      lines.push_back(top);
    }
    return lines;
  }

  /// The longest chain of \a edges, as its nodes in order; \a orderOf orders
  /// the nodes' layers.
  template <typename OrderOf>
  [[nodiscard]] static std::vector<std::uint32_t> longestPath(std::vector<std::pair<std::uint32_t, std::uint32_t>> edges, OrderOf orderOf)
  {
    std::ranges::sort(edges, {}, [&](const auto& edge) { return orderOf(edge.first); });
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> best; ///< node: length, predecessor
    std::uint32_t end = 0U;
    std::uint32_t longest = 0U;
    for (const auto& [from, to] : edges) {
      const auto before = best.find(from);
      const std::uint32_t reached = (before == best.end() ? 1U : before->second.first) + 1U;
      auto& at = best[to];
      if (reached > at.first) {
        at = {reached, from};
        if (reached > longest) {
          longest = reached;
          end = to;
        }
      }
    }
    std::vector<std::uint32_t> path;
    if (longest == 0U) {
      return path;
    }
    for (std::uint32_t node = end;;) {
      path.push_back(node);
      const auto at = best.find(node);
      if (at == best.end()) {
        break;
      }
      node = at->second.second;
    }
    std::ranges::reverse(path);
    return path;
  }

 private:
  enum Group : std::uint8_t { kPrimary,
                              kV0,
                              kInFlight,
                              kOtherDecay,
                              kMaterial };

  /// A link of a particle's consecutive pairs an iteration took and did not
  /// keep: the iteration, the link, the furthest test its pairs reached.
  struct LostPair {
    std::uint32_t iteration = 0U;
    std::uint32_t link = 0U;
    PairLoss loss = PairLoss::kElsewhere;
  };

  /// The particles a winning record belongs to (`AfterFitRecord::winner`):
  /// the groups, then a particle not findable, then none (a fake).
  static constexpr std::uint8_t kWinnerNotFindable = kMaterial + 1U;
  static constexpr std::uint8_t kWinnerNone = kMaterial + 2U;
  static constexpr std::array<const char*, kMaterial + 3U> kWinnerNames{"primary", "v0", "inflight", "otherdecay", "material", "notfindable", "none"};

  /// One iteration's `AfterFit` of a particle with a record of its own at
  /// least `minLayers` long: the record's rows, the fate; not selected, the
  /// selected record sharing most rows with it, its owner (kWinner*, or a
  /// Group) and the rows they share; selected, its track's rows after the
  /// follow and how many of them are the particle's. Layers a bit each: the
  /// record's, the particle's own rows on the track after the follow, and
  /// the particle's layers that track lacks, placed by the distance from the
  /// beam axis at the particle's production z, hypot(r, z - vz), against the
  /// track's own rows: nearer than all (inner), beyond all (outer), between.
  struct AfterFitRecord {
    std::uint32_t iteration = 0U;
    std::uint8_t record = 0U;
    AfterFit fate = AfterFit::kNotSelected;
    std::uint8_t winner = kWinnerNone;
    std::uint8_t shared = 0U;
    std::uint8_t followCount = 0U;
    std::uint8_t followOwn = 0U;
    std::uint64_t recordLayers = 0U;
    std::uint64_t followLayers = 0U;
    std::uint64_t missingInner = 0U;
    std::uint64_t missingOuter = 0U;
    std::uint64_t missingBetween = 0U;
  };

  struct Particle {
    std::uint64_t id = 0U;
    float pt = 0.F;           ///< [GeV]
    float vz = 0.F;           ///< the production vertex's z [cm]
    std::int32_t species = 0; ///< |PDG code|
    Group group = kMaterial;
    std::size_t bin = 0U;
    std::vector<std::uint32_t> rows;
    std::array<std::uint32_t, 5> longest{};                      ///< per stage, tracklets to the fit
    std::vector<std::array<std::uint32_t, 5>> longestBy;         ///< the same per iteration
    std::uint64_t seededBy = 0U;                                 ///< a bit per iteration with a road of its own
    std::vector<std::array<std::uint32_t, kPairLosses>> reasons; ///< per iteration
    std::vector<RoadLoss> roadLosses;                            ///< per iteration
    std::vector<FitLoss> fitLosses;                              ///< per iteration
    std::vector<float> recordChi2;                               ///< per iteration, the best chi2 of its longest records
    /// The links of its consecutive pairs some iteration kept
    /// (`lostPairReasons`), a bit each.
    std::bitset<Det::layerLinks.size()> pairsKept;
    std::vector<LostPair> lostPairs; ///< every iteration's pairs of its own not kept there
    /// The current iteration's pairs of its own made but on no path.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> droppedPairs;
    std::vector<std::uint64_t> fitRoadLayers; ///< per iteration, the layers of the road `fitLosses` fitted, a bit each
    std::vector<FitLoss> raisedFits;          ///< per iteration, the fit of a raised chain's own part (`raisedFitLosses`)
    std::vector<AfterFitRecord> afterFit;     ///< the iterations with a record of its own (`afterFit`)
  };

  /// What \a iteration's selection, refit, follow and cut after it
  /// (\a parameters) did with each particle's longest record of its own at
  /// least `minLayers` long (`AfterFit`): a selected record all of whose
  /// rows carry the particle is its own; any selected record holding one of
  /// its rows competes, the one sharing most rows with the record the winner.
  void afterFit(const IterationParameters<Det>& parameters, const IterationObservation& iteration)
  {
    const auto minimum = static_cast<std::uint32_t>(mSettings.minLayers);
    const auto records = iteration.selection->records();
    const auto selected = iteration.selection->selected();
    mSelectedAt.assign(mRows.size(), kNoIndex);
    const auto rowsOf = [&](std::uint32_t at) { return std::span<const std::uint32_t>{records.clusters[selected[at]].index, static_cast<std::size_t>(records.count[selected[at]])}; };
    for (std::uint32_t at = 0; at < selected.size(); ++at) {
      for (const auto row : rowsOf(at)) {
        if (mSelectedAt[row] == kNoIndex) {
          mSelectedAt[row] = at;
        }
      }
    }
    const bool followed = !iteration.followEndCount.empty();
    for (const auto& [particle, own] : mOwnRecordRows) {
      if (own.size() < minimum) {
        continue;
      }
      auto& p = mParticles[particle];
      const auto carries = [&](std::uint32_t row) { return mRows[row].carries(p.id); };
      AfterFitRecord result{.iteration = iteration.iteration, .record = static_cast<std::uint8_t>(own.size())};
      const auto layerBit = [&](std::uint32_t row) { return std::uint64_t{1} << mRows[row].layer; };
      for (const auto row : own) {
        result.recordLayers |= layerBit(row);
      }
      // The selected records on any of the particle's rows: its own first.
      std::vector<std::uint32_t> competing;
      for (const auto row : p.rows) {
        if (mSelectedAt[row] != kNoIndex) {
          competing.push_back(mSelectedAt[row]);
        }
      }
      std::ranges::sort(competing);
      competing.erase(std::ranges::unique(competing).begin(), competing.end());
      const auto mine = std::ranges::find_if(competing, [&](std::uint32_t at) { return std::ranges::all_of(rowsOf(at), carries); });
      if (mine != competing.end()) {
        const auto at = *mine;
        if (!followed) {
          result.fate = AfterFit::kKept;
        } else {
          const auto count = iteration.followEndCount[at];
          const std::span<const std::uint32_t> rows{iteration.followEndClusters[at].index, count};
          result.followCount = count;
          result.followOwn = static_cast<std::uint8_t>(std::ranges::count_if(rows, carries));
          placeMissing(p, rows, result);
          switch (followCutOf(parameters, iteration, at)) {
            case FollowCut::kRefitFailed:
              result.fate = AfterFit::kRefitFailed;
              break;
            case FollowCut::kTooFewRows:
              result.fate = AfterFit::kDroppedLength;
              break;
            case FollowCut::kPtFloor:
              result.fate = AfterFit::kDroppedPtFloor;
              break;
            case FollowCut::kKept:
              result.fate = result.followOwn < count ? AfterFit::kKeptForeign : AfterFit::kKept;
              break;
          }
        }
      } else {
        // The winner: the selected record sharing most rows with the own one.
        std::uint32_t best = kNoIndex;
        std::uint32_t most = 0U;
        for (const auto at : competing) {
          const auto rows = rowsOf(at);
          const auto shared = static_cast<std::uint32_t>(std::ranges::count_if(rows, [&](std::uint32_t row) { return std::ranges::find(own, row) != own.end(); }));
          if (shared > most) {
            most = shared;
            best = at;
          }
        }
        if (best == kNoIndex) {
          result.fate = AfterFit::kNotSelected;
        } else {
          const auto rows = rowsOf(best);
          result.shared = static_cast<std::uint8_t>(most);
          std::uint8_t winner = kWinnerNone;
          forEachCommonParticle(mRows, rows, [&](std::uint64_t id) {
            if (winner == kWinnerNone) {
              const auto at = mIndex.find(id);
              winner = at != mIndex.end() ? static_cast<std::uint8_t>(mParticles[at->second].group) : kWinnerNotFindable;
            }
          });
          result.winner = winner;
          if (winner != kWinnerNone) {
            result.fate = AfterFit::kLostToGood;
          } else {
            result.fate = 2U * static_cast<std::size_t>(std::ranges::count_if(rows, carries)) > rows.size() ? AfterFit::kLostToOwnFake : AfterFit::kLostToFake;
          }
        }
      }
      p.afterFit.push_back(result);
    }
  }

  /// \a result's layers of particle \a p after the follow: those of its
  /// own rows among \a rows (the track), and of its rows on layers the track
  /// lacks, placed against the track's own rows (`AfterFitRecord`).
  void placeMissing(const Particle& p, std::span<const std::uint32_t> rows, AfterFitRecord& result) const
  {
    const RowPlacement placement{mRows, rows, p.id, p.vz};
    result.followLayers |= placement.layers();
    for (const auto row : p.rows) {
      const auto bit = std::uint64_t{1} << mRows[row].layer;
      if ((result.followLayers & bit) != 0U) {
        continue;
      }
      const auto side = placement.side(row);
      (side == RowSide::kInner ? result.missingInner : (side == RowSide::kOuter ? result.missingOuter : result.missingBetween)) |= bit;
    }
  }

  /// Why each particle's longest road of its own in \a iteration, if it
  /// reaches the minimum and gave no record as long, was no record.
  void fitLosses(const IterationParameters<Det>& parameters, std::uint32_t iteration)
  {
    if (mTracking == nullptr || !mPropagator) {
      return;
    }
    const auto minimum = static_cast<std::uint32_t>(mSettings.minLayers);
    for (const auto& [particle, rows] : mOwnRoad) {
      if (rows.size() < minimum) {
        continue;
      }
      const auto record = mOwnRecord.find(particle);
      if (record != mOwnRecord.end() && record->second >= minimum) {
        continue;
      }
      auto& losses = mParticles[particle].fitLosses;
      losses.resize(std::max<std::size_t>(losses.size(), iteration + 1U), FitLoss::kNoRoad);
      auto& layers = mParticles[particle].fitRoadLayers;
      layers.resize(std::max<std::size_t>(layers.size(), iteration + 1U), 0U);
      for (const auto row : rows) {
        layers[iteration] |= std::uint64_t{1} << mRows[row].layer;
      }
      losses[iteration] = fitLoss(parameters, *mPropagator, rows);
    }
  }

  /// The fit of the own part of each chain the walk raised from below it
  /// (`raisedHow`) with no record of its own: kOther if the fit, the floor
  /// and the beam line all take it -- a road without the other's triplets
  /// below would have been a record.
  void raisedFitLosses(const IterationParameters<Det>& parameters, std::uint32_t iteration)
  {
    if (mTracking == nullptr || !mPropagator) {
      return;
    }
    const auto minimum = static_cast<std::uint32_t>(mSettings.minLayers);
    for (const auto& [particle, rows] : mRaisedChain) {
      const auto record = mOwnRecord.find(particle);
      if (rows.size() < minimum || (record != mOwnRecord.end() && record->second >= minimum)) {
        continue;
      }
      auto& fits = mParticles[particle].raisedFits;
      fits.resize(std::max<std::size_t>(fits.size(), iteration + 1U), FitLoss::kNoRoad);
      fits[iteration] = fitLoss(parameters, *mPropagator, rows);
    }
  }

  /// Why the road of \a rows is no record (`roadFitRefusal`): its boxes
  /// share no time, the fit's chi2 or propagation, the pT floor for its
  /// length, the beam line; kOther if none.
  [[nodiscard]] FitLoss fitLoss(const IterationParameters<Det>& parameters, const Propagator& propagator, const std::vector<std::uint32_t>& rows) const
  {
    switch (roadFitRefusal(parameters, propagator, *mTracking, *mMaterial, *mFrame, std::span<const std::uint32_t>{rows})) {
      case FitRefusal::kTime:
        return FitLoss::kTime;
      case FitRefusal::kChi2:
        return FitLoss::kChi2;
      case FitRefusal::kPropagation:
        return FitLoss::kPropagation;
      case FitRefusal::kPtFloor:
        return FitLoss::kPtFloor;
      case FitRefusal::kBeamLine:
        return FitLoss::kBeamLine;
      case FitRefusal::kTaken:
        break;
    }
    return FitLoss::kOther;
  }

  /// What the road counting saw of a triplet.
  struct TripletInfo {
    std::uint32_t level = 0U;
    bool successorAbove = false;
    LayerID endLayer = 0;
  };

  /// Why \a particle's chain of \a length triplets ending at \a end is no road
  /// of its own in \a iteration; \a chains, its neighbours.
  void roadLoss(std::uint32_t particle, std::uint32_t iteration, const IterationParameters<Det>& parameters, std::uint32_t length, const std::pair<std::uint64_t, std::uint32_t>& end, const std::vector<std::array<std::uint32_t, 4>>& chains)
  {
    auto& losses = mParticles[particle].roadLosses;
    losses.resize(std::max<std::size_t>(losses.size(), iteration + 1U), RoadLoss::kNoChain);
    const auto& infos = mTripletInfo[particle];
    const auto found = infos.find(end);
    auto loss = RoadLoss::kOther;
    if (found != infos.end()) {
      const auto& info = found->second;
      if (info.level > length) {
        std::vector<std::uint32_t> own;
        loss = raisedHow(infos, end, chains, mTriplets[particle], own);
        if (loss != RoadLoss::kRaised) {
          mRaisedChain[particle] = std::move(own);
        }
      } else if (info.level < parameters.minRoadStartLevel) {
        loss = RoadLoss::kStartLevel;
      } else if (parameters.roadEndLayers != 0U && ((parameters.roadEndLayers >> info.endLayer) & 1U) == 0U) {
        loss = RoadLoss::kEndLayer;
      } else if (parameters.roadEndLayers == 0U && info.successorAbove) {
        loss = RoadLoss::kContinued;
      }
    }
    losses[iteration] = loss;
  }

  /// How a chain whose end \a end is raised loses its road: the walk from
  /// it, descending through triplets of its own exactly one level below
  /// (\a chains, its neighbours), reaches one without a neighbour of its own
  /// below -- with no triplet of its own before it (\a triplets, as pairs of
  /// tracklets) or with one -- or never does: it leaves the chain. In the
  /// first two, \a own is the walked part of the chain, its rows innermost
  /// first: the road the walk would give without the other's triplets below.
  [[nodiscard]] static RoadLoss raisedHow(const std::map<std::pair<std::uint64_t, std::uint32_t>, TripletInfo>& infos, const std::pair<std::uint64_t, std::uint32_t>& end, const std::vector<std::array<std::uint32_t, 4>>& chains, const std::vector<std::pair<std::uint64_t, std::uint64_t>>& triplets, std::vector<std::uint32_t>& own)
  {
    using Key = std::pair<std::uint64_t, std::uint32_t>;
    std::vector<Key> stack{end};
    std::map<Key, Key> above{{end, end}}; // each triplet walked, and the one it was walked from
    while (!stack.empty()) {
      const auto current = stack.back();
      stack.pop_back();
      const auto level = infos.at(current).level;
      bool predecessor = false;
      for (const auto& rows : chains) {
        if (packKey(rows[1], rows[2]) != current.first || rows[3] != current.second) {
          continue;
        }
        const std::pair<std::uint64_t, std::uint32_t> below{packKey(rows[0], rows[1]), rows[2]};
        const auto found = infos.find(below);
        if (found == infos.end()) {
          continue;
        }
        predecessor = true;
        if (found->second.level + 1U == level && above.try_emplace(below, current).second) {
          stack.push_back(below);
        }
      }
      if (!predecessor) {
        own = {static_cast<std::uint32_t>(current.first >> 32U), static_cast<std::uint32_t>(current.first), current.second};
        for (auto at = current; at != end;) {
          at = above.at(at);
          own.push_back(at.second);
        }
        const bool before = std::ranges::any_of(triplets, [&](const auto& triplet) { return triplet.second == current.first; });
        return before ? RoadLoss::kRaisedUnlinked : RoadLoss::kRaisedBelow;
      }
    }
    return RoadLoss::kRaised;
  }

  [[nodiscard]] static Group groupOf(const ParticleTruth& truth)
  {
    switch (truth.origin) {
      case ParticleOrigin::kPhysicalPrimary:
        return kPrimary;
      case ParticleOrigin::kDecay: {
        const auto family = decayFamily(truth.motherPdg);
        if (family == DecayFamily::kOther) {
          return kOtherDecay;
        }
        return inFlight(family) ? kInFlight : kV0;
      }
      default:
        return kMaterial;
    }
  }

  /// The first iteration reads an empty mask.
  void beginIteration()
  {
    if (mUsed.empty()) {
      mUsed.assign(mRows.size(), std::uint8_t{0});
    }
  }

  /// Calls \a body with every findable particle all of \a rows carry.
  template <typename Body>
  void forEachOwner(std::span<const std::uint32_t> rows, Body body) const
  {
    forEachCommonParticle(mRows, rows, [&](std::uint64_t id) {
      if (const auto at = mIndex.find(id); at != mIndex.end()) {
        body(at->second);
      }
    });
  }

  /// A record's key: \a iteration and its rows, sorted, hashed (FNV-1a).
  [[nodiscard]] static std::uint64_t recordKey(std::uint32_t iteration, std::span<const std::uint32_t> rows)
  {
    std::vector<std::uint32_t> sorted(rows.begin(), rows.end());
    std::ranges::sort(sorted);
    std::uint64_t hash = 14695981039346656037ULL;
    const auto mix = [&](std::uint64_t value) {
      hash ^= value;
      hash *= 1099511628211ULL;
    };
    mix(iteration);
    for (const auto row : sorted) {
      mix(row);
    }
    return hash;
  }

  void raise(std::uint32_t particle, std::uint32_t iteration, FunnelStage stage, std::uint32_t length)
  {
    auto& p = mParticles[particle];
    auto& longest = p.longest[static_cast<std::size_t>(stage)];
    longest = std::max(longest, length);
    p.longestBy.resize(std::max<std::size_t>(p.longestBy.size(), iteration + 1U));
    auto& here = p.longestBy[iteration][static_cast<std::size_t>(stage)];
    here = std::max(here, length);
  }

  /// Every findable particle's links of its consecutive pairs that this
  /// iteration took and did not keep, by the furthest test their pairs reach.
  void lostPairReasons(const IterationParameters<Det>& parameters, std::uint32_t iteration)
  {
    // The cut's vertex is the beam line's here; an iteration from the vertex
    // list keeps none.
    if (parameters.vertexSource != VertexSource::kBeamLine) {
      return;
    }
    // Each particle its own: in parallel, the same as one after the other.
    detail::parallelFor(mArena, 0U, mParticles.size(), kParticlesPerTask, [&](std::size_t begin, std::size_t end) {
      for (std::size_t index = begin; index < end; ++index) {
        lostPairReasons(parameters, iteration, mParticles[index]);
      }
    });
  }

  /// lostPairReasons for one particle: its consecutive pairs -- two rows on
  /// a layout link \a parameters takes, the segment between them crossing no
  /// other layer the particle has a row on -- each link once, kept in the
  /// iteration or lost at the furthest test one of its pairs reached. A link
  /// the iteration does not take loses nothing here (`legLinks` tells those).
  void lostPairReasons(const IterationParameters<Det>& parameters, std::uint32_t iteration, Particle& particle) const
  {
    auto& reasons = particle.reasons;
    reasons.resize(std::max<std::size_t>(reasons.size(), iteration + 1U));
    const std::uint64_t layers = layerMaskOf(mRows, particle.rows);
    struct LinkState {
      std::uint32_t link = 0U;
      bool kept = false;
      PairLoss furthest = PairLoss::kLinkNotTaken;
    };
    std::vector<LinkState> links;
    for (const auto source : particle.rows) {
      for (const auto target : particle.rows) {
        const auto& a = mRows[source];
        const auto& b = mRows[target];
        const auto link = linkOf<Det>(a.layer, b.layer);
        if (link == kNoLink || !linkTaken(parameters, link) || segmentLeavesHole(linkHoleLayers<Det>(a.layer, b.layer) & layers, kBarrels, mSpans.data(), a.r, a.z, b.r, b.z)) {
          continue;
        }
        auto at = std::ranges::find(links, link, &LinkState::link);
        if (at == links.end()) {
          links.push_back({.link = link});
          at = links.end() - 1;
        }
        if (at->kept) {
          continue;
        }
        if (mKept.contains(packKey(source, target))) {
          at->kept = true;
          continue;
        }
        auto loss = pairLoss(parameters, iteration, link, source, target);
        if (loss == PairLoss::kNoContinuation) {
          particle.droppedPairs.emplace_back(source, target);
        }
        if (loss == PairLoss::kCurvature && iteration < mMinPtGeV.size() && static_cast<double>(particle.pt) < mMinPtGeV[iteration]) {
          loss = PairLoss::kCurvatureBelowPtMin;
        }
        at->furthest = std::max(at->furthest, loss);
      }
    }
    for (const auto& one : links) {
      if (one.kept) {
        particle.pairsKept.set(one.link);
      } else {
        ++reasons[iteration][static_cast<std::size_t>(one.furthest)];
        particle.lostPairs.push_back({.iteration = iteration, .link = one.link, .loss = one.furthest});
      }
    }
  }

  /// Why a pair on \a link, which \a iteration takes, was not kept: the pair
  /// cut's test it fails, or what is past the cut.
  [[nodiscard]] PairLoss cutLoss(const IterationParameters<Det>& parameters, std::uint32_t iteration, std::uint32_t link, std::uint32_t sourceRow, std::uint32_t targetRow) const
  {
    const auto loss = pairCutLoss(*mFrame, parameters, mBeamLine, link, sourceRow, targetRow).loss;
    return loss == PairLoss::kElsewhere ? lossPastCut(mPathEnds[iteration], link) : loss;
  }

  [[nodiscard]] PairLoss pairLoss(const IterationParameters<Det>& parameters, std::uint32_t iteration, std::uint32_t link, std::uint32_t sourceRow, std::uint32_t targetRow) const
  {
    if (!linkTaken(parameters, link)) {
      return PairLoss::kLinkNotTaken;
    }
    if (mUsed[sourceRow] != 0U || mUsed[targetRow] != 0U) {
      return PairLoss::kUsed;
    }
    return cutLoss(parameters, iteration, link, sourceRow, targetRow);
  }

  static constexpr std::size_t kParticlesPerTask = 256U;

  std::span<const TruthRow> mRows;
  ComparisonSettings mSettings;
  SeedingVertex mBeamLine;
  const Frame* mFrame = nullptr;
  const TrackingGeometry<Det>* mTracking = nullptr;
  const o2::base::MatLayerCylSet* mMaterial = nullptr;
  std::optional<Propagator> mPropagator;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> mOwnRoad;       ///< each particle's longest road of its own, this iteration
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> mRaisedChain;   ///< the own part of a chain raised from below it, this iteration
  std::unordered_map<std::uint32_t, std::uint32_t> mOwnRecord;                  ///< and its longest record
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> mOwnRecordRows; ///< that record's rows
  std::vector<std::uint32_t> mSelectedAt;                                       ///< each row's first selected record (`afterFit`)
  std::unordered_map<std::uint64_t, float> mRecordChi2;                         ///< every record's chi2 by recordKey
  std::vector<double> mMinPtGeV;
  std::vector<Particle> mParticles;
  std::vector<std::bitset<Det::layerLinks.size()>> mTakenLinks; ///< per iteration, the layout links it takes
  std::vector<LinkPathEnds<Det>> mPathEnds;                     ///< per iteration, the links that may start and end a path
  std::array<LayerSpan, Detector<Det>::nLayers> mSpans{};       ///< every layer's span, set at the first iteration
  detail::TaskArena mArena;                                     ///< lostPairReasons' threads: every core
  std::unordered_map<std::uint64_t, std::uint32_t> mIndex;
  std::vector<std::uint32_t> mRowOffsets;
  std::vector<std::uint32_t> mRowParticles;
  // The open iteration's, over its slices.
  std::unordered_map<std::uint32_t, std::vector<std::pair<std::uint32_t, std::uint32_t>>> mPairs;
  std::unordered_map<std::uint32_t, std::vector<std::pair<std::uint64_t, std::uint64_t>>> mTriplets;
  std::unordered_map<std::uint32_t, std::map<std::pair<std::uint64_t, std::uint32_t>, TripletInfo>> mTripletInfo;
  std::unordered_map<std::uint32_t, std::vector<std::array<std::uint32_t, 4>>> mNeighbours;
  std::unordered_set<std::uint64_t> mKept;
  std::unordered_map<std::uint32_t, std::unordered_set<std::uint64_t>> mOwnKept; ///< each particle's own kept pairs, over the iterations
  std::vector<std::uint8_t> mUsed;                                               ///< the mask the open iteration read
  bool mKeepOwnKept = false;                                                     ///< `keepReportInputs`
  bool mKeepRecordChi2s = false;
  std::uint32_t mIterations = 0U; ///< observed
};

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_STAGEFUNNEL_H_

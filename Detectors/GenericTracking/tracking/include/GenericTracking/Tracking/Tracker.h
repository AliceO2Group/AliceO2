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

/// \file Tracker.h
/// \brief The timeframe's tracking: every iteration over every slice, the
///        global selection between them, and the refit of the tracks.

#ifndef GTRK_TRACKING_TRACKER_H_
#define GTRK_TRACKING_TRACKER_H_

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Base/CapacityEstimator.h"
#include "GenericTracking/Base/HostAlgorithms.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/ClusterJudge.h"
#include "GenericTracking/Tracking/CpuBackend.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/ElementFunctors.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/FollowedTrackInputs.h"
#include "GenericTracking/Tracking/GridSizing.h"
#include "GenericTracking/Tracking/InactiveMatch.h"
#include "GenericTracking/Tracking/InactiveRows.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LooperTag.h"
#include "GenericTracking/Tracking/NeighbourStage.h"
#include "GenericTracking/Tracking/OverlapPartners.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/Profile.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/RoadCount.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TimeFrameScratch.h"
#include "GenericTracking/Tracking/TrackJoin.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Tracking/TrackSelection.h"
#include "GenericTracking/Tracking/TrackSelectionInputs.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Tracking/TrackletSort.h"
#include "GenericTracking/Tracking/TrackletStage.h"
#include "GenericTracking/Tracking/TripletStage.h"

#include "GPUCommonAlgorithmCore.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk
{

/// The stages whose per-thread staging the `CapacityEstimator` predicts, its
/// site indices.
enum class StagingSite : std::uint8_t {
  kTracklets = 0,
  kTriplets,
  kNeighbours,
  kRecords,
};
static_assert(static_cast<std::size_t>(StagingSite::kRecords) + 1U == CapacityEstimator::kSites);

/// The tracking of a timeframe:
/// every iteration, one after another, over every slice, the global
/// selection between them into the used mask, and the refit of the
/// selected tracks.
///
/// One slice of one iteration runs tracklets, triplets, neighbours and
/// levels (`runSlice`), then the roads and their fit. Every stage works the
/// core and whatever in the halo lies within the gate (`SliceReach::gatePS`)
/// of it, so the output the core owns does not depend on the slicing.
/// Sources and targets, and the
/// targets' variance bounds, come from the halo. The scratch and
/// backend retain their allocations across calls; a failed run returns its
/// StageStatus and no usable output.
template <DetectorLayout Det>
class Tracker
{
 public:
  using Frame = TimeFrame<Det>;
  using Scratch = TimeFrameScratch<Det>;
  using Tracklets = Scratch::Tracklets;
  using Triplets = Scratch::Triplets;
  using Neighbours = Scratch::Neighbours;
  using VertexWindows = VertexWindowParameters<Det>;
  using Index = Tracklets::Index;
  static constexpr std::uint32_t kLayerCount = Scratch::kLayerCount;
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using Records = StageOutput<TrackSelectionRecordOf<kMaxClusters>::template RecordT>;

  /// A slice's tracklets, the triplets built from them with their levels and
  /// each triplet's predecessors, all valid until the next run.
  struct Result {
    StageStatus status = StageStatus::kComplete;
    const Tracklets* tracklets = nullptr;
    const Triplets* triplets = nullptr;
    const Neighbours* neighbours = nullptr;
  };

  using Phase = profile::Phase;

  /// What one iteration of a timeframe did.
  struct IterationSummary {
    StageStatus status = StageStatus::kComplete;
    std::uint32_t slices = 0U;
    std::uint32_t roads = 0U;      ///< fitted, over the slices
    std::uint32_t records = 0U;    ///< passing the fit, over the slices
    std::uint32_t duplicates = 0U; ///< records found by more than one slice
    std::uint32_t mismatches = 0U; ///< duplicates that differ: must be none
    std::uint32_t rounds = 0U;
    std::uint32_t tracks = 0U;
    /// Selected tracks whose two-pass refit failed, dropped after the follow
    /// (which skips them); `tracks` counts them.
    std::uint32_t refitFailures = 0U;
    /// The iteration's tracks its follow grew, and the rows it added outward
    /// and inward.
    std::uint32_t tracksFollowed = 0U;
    std::uint32_t clustersFollowedOutward = 0U;
    std::uint32_t clustersFollowedInward = 0U;
    /// With followEarlier, the earlier iterations' tracks its follow grew,
    /// and their rows.
    std::uint32_t tracksFollowedEarlier = 0U;
    std::uint32_t clustersFollowedEarlierOutward = 0U;
    std::uint32_t clustersFollowedEarlierInward = 0U;
    /// Tracks below the iteration's length after the follow or, judged, below
    /// the score's cut, dropped; `tracks` counts them.
    std::uint32_t tracksDropped = 0U;
    /// The iteration's tracks joined to an earlier iteration's (TrackJoin.h),
    /// which takes their rows; `tracks` counts them.
    std::uint32_t tracksJoined = 0U;
    /// The iteration's tracks absorbed into another piece of their looper
    /// (LooperTag.h), and the earlier tracks that took a new first piece;
    /// `tracks` counts the absorbed.
    std::uint32_t tracksAbsorbed = 0U;
    std::uint32_t looperSwaps = 0U;
    std::uint32_t looperPairs = 0U;
    /// Tracks that took an inactive layer's row on their whole fit
    /// (InactiveRows.h).
    std::uint32_t inactiveRows = 0U;
    /// The overlap partners proposed, lost to another track, refused with
    /// their track's fit, and claimed, and the tracks they went to
    /// (OverlapPartners.h).
    OverlapPartners<Det>::Counts overlapPartners;
    std::size_t recordBytes = 0U; ///< the selection records held for the iteration
    std::int64_t haloPS = 0;
    /// Every phase of the iteration, from `iteration` down; empty with
    /// profiling off.
    profile::Profile profile;

    /// The wall time of \a phase in the iteration, over all its slices.
    [[nodiscard]] double seconds(Phase phase) const { return profile[phase].seconds; }
  };

  /// The timeframe's tracks, all iterations' in iteration order, each
  /// iteration's best first, with each iteration's summary.
  struct TimeframeResult {
    StageStatus status = StageStatus::kComplete;
    /// The tracks committed (TrackStore.h): their fields, their references,
    /// and the tables other components add.
    const TrackStore<Det>* store = nullptr;
    std::vector<IterationSummary> iterations;
    /// The run's phases: `run`, `begin timeframe`, and the iterations' summed.
    profile::Profile profile;
    /// After the last iteration, the tracks with overlap partners fitted with
    /// them (`OverlapPartners::finish`).
    OverlapPartners<Det>::Finished partners;
    /// After the last iteration, the inactive layers' rows matched to the
    /// tracks (InactiveMatch.h).
    std::uint32_t matches = 0U;
  };

  /// What a run left after its first iterations, all that a later iteration
  /// or the run's end reads: the tracks, the used mask, the pieces the looper
  /// tag absorbed and the iterations' summaries, their profiles empty
  /// (`resume` does not run them).
  struct Checkpoint {
    std::vector<typename TrackRefit<Det>::Tracks::Record> tracks;
    std::vector<std::uint8_t> used;
    std::vector<IterationSummary> summaries;
    std::vector<PartnerClaim> claims;                            ///< the overlap partners claimed, not fitted yet
    std::vector<typename LooperTag<Det>::Ghosts::Record> ghosts; ///< the absorbed pieces, which a later piece may continue
    std::vector<TrackRow> legs;                                  ///< their rows, not committed yet
  };

  /// One tracker for every iteration of \a iterations, their parameters built
  /// once here.
  Tracker(std::span<const IterationSettings> iterations, const VertexConstraint& beamSpot, const LinkMaterial<Det>& material, std::shared_ptr<BoundedMemoryResource> memoryPool, Index chunkSize, std::int32_t maxConcurrency = 0)
    : mBeamLine(seedingVertex(beamSpot)),
      mMemoryPool(std::move(memoryPool)),
      mArena(maxConcurrency),
      mTrackletStage(mArena),
      mTripletStage(mArena),
      mNeighbourStage(mArena),
      mRecordStage(mArena),
      mPartners(mArena),
      mJoin(mArena),
      mLooperTag(mArena),
      mInactiveRows(mArena),
      mChunkSize(chunkSize)
  {
    if (iterations.empty()) {
      throw std::invalid_argument("a tracker without iterations");
    }
    for (std::uint32_t iteration = 0; iteration < iterations.size(); ++iteration) {
      const auto& settings = iterations[iteration];
      // An earlier iteration with the same windows has the same links'
      // windows and bounds: derived once (`iterationParameters`).
      const IterationParameters<Det>* alike = nullptr;
      for (std::uint32_t earlier = 0; earlier < iteration && alike == nullptr; ++earlier) {
        if (windowKeyOf(mWindowSettings[earlier], mIterations[earlier].vertexSource) == windowKeyOf(settings.windows, settings.vertexSource)) {
          alike = &mIterations[earlier];
        }
      }
      mWindowSettings.push_back(settings.windows);
      mIterations.push_back(iterationParameters<Det>(settings, beamSpot, material, alike));
    }
    mScratch.setMemoryPool(mMemoryPool);
    mTrackletStage.setMemoryPool(mMemoryPool);
    mTripletStage.setMemoryPool(mMemoryPool);
    mNeighbourStage.setMemoryPool(mMemoryPool);
    mRecordStage.setMemoryPool(mMemoryPool);
    mRoads.setMemoryPool(mMemoryPool);
    mRecords.setMemoryPool(mMemoryPool);
    mTrackletStage.setPhases({.reset = Phase::kTrackletReset, .generate = Phase::kTrackletGenerate, .scan = Phase::kTrackletScan, .place = Phase::kTrackletPlace});
    mTripletStage.setPhases({.reset = Phase::kTripletReset, .generate = Phase::kTripletGenerate, .scan = Phase::kTripletScan, .place = Phase::kTripletPlace});
    mNeighbourStage.setPhases({.reset = Phase::kNeighbourReset, .generate = Phase::kNeighbourGenerate, .scan = Phase::kNeighbourScan, .place = Phase::kNeighbourPlace});
    mRecordStage.setPhases({.reset = Phase::kRoadFitReset, .generate = Phase::kRoadFitGenerate, .scan = Phase::kRoadFitScan, .place = Phase::kRoadFitPlace});
    mTrackSelection.setMemoryPool(mMemoryPool);
    mRefit.setMemoryPool(mMemoryPool);
    mStore.setMemoryPool(mMemoryPool);
    mPartners.setMemoryPool(mMemoryPool);
    mFollow.setMemoryPool(mMemoryPool);
    mFollowEarlier.setMemoryPool(mMemoryPool);
    mJoin.setMemoryPool(mMemoryPool);
    mLooperTag.setMemoryPool(mMemoryPool);
    mInactiveRows.setMemoryPool(mMemoryPool);
    mMatch.setMemoryPool(mMemoryPool);
    mClusterJudge.setMemoryPool(mMemoryPool);
    deepVectorClear(mMemoryPool.get(), mUsed, mUsedBeforeTrackSelection, mFollowUsed, mKeptTracks, mChangedTracks, mClaims, mPartnerCandidates);
    mDropScratch.setMemoryResource(mMemoryPool.get());
  }

  /// A tracker of one iteration.
  Tracker(const IterationSettings& settings, const VertexConstraint& beamSpot, const LinkMaterial<Det>& material, std::shared_ptr<BoundedMemoryResource> memoryPool, Index chunkSize, std::int32_t maxConcurrency = 0)
    : Tracker(std::span<const IterationSettings>{&settings, 1U}, beamSpot, material, std::move(memoryPool), chunkSize, maxConcurrency)
  {
  }

  /// What the road fit and the refit need: the sensors with their link
  /// material and the field. Required by `run(frame, ...)`, not by `runSlice`.
  void setTrackModel(const TrackingGeometry<Det>& geometry, const Propagator& propagator)
  {
    mGeometry = &geometry;
    mPropagator = propagator;
    // The sensors by place, once, where an iteration follows or the layout
    // has overlap partners.
    if (overlapLayers<Det> != 0U || std::ranges::any_of(mIterations, [](const auto& parameters) { return parameters.follow; })) {
      mSensorCells = SensorCells<Det>(geometry);
    }
  }

  [[nodiscard]] std::uint32_t iterationCount() const { return static_cast<std::uint32_t>(mIterations.size()); }
  [[nodiscard]] const IterationParameters<Det>& iteration(std::uint32_t index) const { return mIterations[index]; }

  /// Start a timeframe: every row free, and each stage's staging at what the
  /// estimator learned (`stageStaging`).
  [[nodiscard]] StageStatus beginTimeframe(const Frame& frame)
  {
    return guardOutOfMemory([&] {
      clearResizeBoundedVector(mUsed, frame.size(), mMemoryPool.get(), std::uint8_t{kFree});
      mRows = frame.size();
      // The layers' rows in time for the follow's last-row trim; none for a
      // tracker that does not follow (the seeding-vertex pass's) or has no track
      // model (a run of the slice stages alone, `runSlice`).
      if (mGeometry != nullptr && std::ranges::any_of(mIterations, [](const auto& iteration) { return iteration.follow; })) {
        buildOccupancy(frame);
      }
      if (mClusterJudgeModels || mIterationObserver) {
        clearResizeBoundedVector(mFollowUsed, frame.size(), mMemoryPool.get(), std::uint8_t{kFree});
      }
      stageStaging(StagingSite::kTracklets, mTrackletStage);
      stageStaging(StagingSite::kTriplets, mTripletStage);
      stageStaging(StagingSite::kNeighbours, mNeighbourStage);
      stageStaging(StagingSite::kRecords, mRecordStage);
      return StageStatus::kComplete;
    });
  }

  /// The end of a timeframe, after its caller has read `run`'s result:
  /// the estimator learns each
  /// stage's largest staging use, and everything that grew with the timeframe
  /// goes back to the pool -- what each iteration releases
  /// (`releaseIterationStorage`), the shared records, the tracks and the used
  /// masks. The result, its tracks included, is invalid after.
  void endTimeframe() noexcept
  {
    learnStaging(StagingSite::kTracklets, mTrackletStage);
    learnStaging(StagingSite::kTriplets, mTripletStage);
    learnStaging(StagingSite::kNeighbours, mNeighbourStage);
    learnStaging(StagingSite::kRecords, mRecordStage);
    releaseIterationStorage();
    mLooperTag.clear();
    mTrackSelection.clearStorage();
    mRefit.clearStorage();
    mStore.clearStorage();
    mClusterJudge.clearStorage();
    deepVectorClear(mMemoryPool.get(), mUsed, mUsedBeforeTrackSelection, mFollowUsed, mClaims);
    deepVectorClear(mMemoryPool.get(), mOccupancyOffsets, mOccupancyLower, mOccupancyUpper);
    deepVectorClear(mMemoryPool.get(), mInactiveCandidates, mPartnerCandidates);
    deepVectorClear(mTouched);
    deepVectorClear(mTrimVersions);
    deepVectorClear(mFollowedInputs);
    deepVectorClear(mFollowStartInner);
    deepVectorClear(mFollowStart);
    deepVectorClear(mFollowStartCount);
    deepVectorClear(mFollowKept);
    deepVectorClear(mFollowEndClusters);
    deepVectorClear(mFollowEndCount);
    deepVectorClear(mFollowEndState);
    deepVectorClear(mFollowEndStatus);
    deepVectorClear(mSelectedProposals);
  }

  /// The committed tracks (TrackStore.h): a component that adds a table of
  /// its own (`addTable`) does so here, before the run.
  [[nodiscard]] TrackStore<Det>& trackStore() { return mStore; }
  [[nodiscard]] const TrackStore<Det>& trackStore() const { return mStore; }

  /// The tracks as the tracker builds and extends them, rows inline: what the
  /// store commits, and what a checkpoint holds. Valid as the store is.
  [[nodiscard]] const TrackRefit<Det>::Tracks& workingTracks() const { return mRefit.tracks(); }

  /// The used mask, per row: what the selection has taken so far.
  [[nodiscard]] std::span<const std::uint8_t> used() const { return mUsed; }

  /// Iteration \a iteration's graph on the used mask as it stands, without
  /// the selection, the refit or the follow (for the truth-removal study):
  /// every slice of \a plan, tracklets to the
  /// numbered roads -- with \a fit, also the road fit's records -- and \a
  /// visit(result, roads, records, fitSeconds) after each slice while its
  /// graph lives, records null and fitSeconds 0 without \a fit. After `beginTimeframe`. An iteration that
  /// follows the earlier tracks has no graph of its own: std::invalid_argument. Returns the first status short of complete.
  template <typename Visit>
  [[nodiscard]] StageStatus runGraph(std::uint32_t iteration, const Frame& frame, const TimeframePlan<Det>& plan, bool fit, const Visit& visit)
  {
    plan.check(frame, mIterations);
    if (mIterations[iteration].followEarlier) {
      throw std::invalid_argument("iteration " + std::to_string(iteration) + " follows the earlier tracks: no graph of its own");
    }
    for (const auto& slicePlan : plan.slices) {
      const auto sliced = runPlannedSlice(iteration, frame, plan, slicePlan, slicePlan.slice, plan.beamLine, plan.vertices, plan.vertexWindows[iteration], true);
      if (sliced.status != StageStatus::kComplete) {
        return sliced.status;
      }
      const auto counted = countRoads();
      if (counted != StageStatus::kComplete) {
        return counted;
      }
      double fitSeconds = 0.;
      if (fit) {
        const auto start = std::chrono::steady_clock::now();
        const auto fitted = guardOutOfMemory([&] { return fitRoads(frame, iteration, mRecords); });
        if (fitted != StageStatus::kComplete) {
          return fitted;
        }
        fitSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      }
      visit(sliced, std::as_const(mRoads), fit ? &std::as_const(mRecords) : nullptr, fitSeconds);
    }
    return StageStatus::kComplete;
  }

  /// Hold \a rows exclusively, as a selection takes them: the next
  /// iteration's tracklet stage skips them.
  void holdRows(std::span<const std::uint32_t> rows)
  {
    for (const auto row : rows) {
      mUsed[row] = kExclusive;
    }
  }

  /// The used mask \a used, a checkpoint's: the rows as a run's first
  /// iterations left them, after `beginTimeframe`.
  void restoreUsed(std::span<const std::uint8_t> used)
  {
    if (used.size() != mUsed.size()) {
      throw std::invalid_argument("a used mask of " + std::to_string(used.size()) + " rows for a frame of " + std::to_string(mUsed.size()));
    }
    std::ranges::copy(used, mUsed.begin());
  }

  /// The plan of a timeframe for this tracker's iterations: every slice of
  /// \a sliceWidthBlocks blocks with the halo the frame's reach needs
  /// (`SliceReach::haloPS`), from the frame's \a bounds. \a vertices
  /// are the timeframe's seeding-vertex list, sorted by time, for the iterations that
  /// use it.
  [[nodiscard]] TimeframePlan<Det> planTimeframe(const Frame& frame, const HaloBounds<Det>& bounds, std::span<const SeedingVertex> vertices, std::int32_t sliceWidthBlocks) const { return o2::gtrk::planTimeframe<Det>(frame, bounds, mIterations, mWindowSettings, mBeamLine, vertices, sliceWidthBlocks); }

  /// The whole timeframe as \a plan has it: for every iteration, every slice,
  /// then the selection, the refit and the follow. \a plan must be this
  /// tracker's plan of \a frame -- std::invalid_argument otherwise -- and
  /// outlive the run.
  [[nodiscard]] TimeframeResult run(const Frame& frame, const TimeframePlan<Det>& plan) { return runIterations(frame, plan, nullptr, iterationCount()); }

  /// The first \a iterations iterations of `run(frame, plan)`, the same as
  /// far as they go: what `checkpoint` keeps.
  [[nodiscard]] TimeframeResult run(const Frame& frame, const TimeframePlan<Det>& plan, std::uint32_t iterations)
  {
    if (iterations > iterationCount()) {
      throw std::invalid_argument(std::to_string(iterations) + " iterations of a tracker of " + std::to_string(mIterations.size()));
    }
    return runIterations(frame, plan, nullptr, iterations);
  }

  /// What \a result, this tracker's last `run` and complete, left: its
  /// tracks, the used mask, its iterations' summaries, the overlap
  /// partners claimed and the looper tag's ghosts and legs. Before
  /// `endTimeframe`, which releases them, and not of a run of every iteration:
  /// it has fitted the partners and matched the inactive layers, which a run
  /// resumed from it would do again.
  [[nodiscard]] Checkpoint checkpoint(const TimeframeResult& result)
  {
    if (result.status != StageStatus::kComplete || result.store == nullptr) {
      throw std::invalid_argument("a checkpoint of an incomplete run");
    }
    if (result.iterations.size() == iterationCount()) {
      throw std::invalid_argument("a checkpoint of a run of every iteration");
    }
    Checkpoint state;
    const auto& tracks = mRefit.tracks();
    state.tracks.reserve(tracks.size());
    for (std::uint32_t track = 0; track < tracks.size(); ++track) {
      state.tracks.push_back(tracks.read(track));
    }
    state.used.assign(mUsed.begin(), mUsed.end());
    state.claims.assign(mClaims.begin(), mClaims.end());
    const auto& ghosts = mLooperTag.ghosts();
    state.ghosts.reserve(ghosts.size());
    for (std::uint32_t ghost = 0; ghost < ghosts.size(); ++ghost) {
      state.ghosts.push_back(ghosts.read(ghost));
    }
    const auto legs = mLooperTag.legs();
    state.legs.assign(legs.begin(), legs.end());
    state.summaries = result.iterations;
    for (auto& summary : state.summaries) {
      summary.profile = {};
    }
    return state;
  }

  /// `run(frame, plan)` from \a from: what its iterations left, then this
  /// tracker's iterations after those.
  /// The whole run's result where those iterations were this tracker's first
  /// ones on the same frame and plan: the caller checks the settings. Without
  /// an iteration observer where \a from has ghosts: it does not hold the rows
  /// the looper tag records for one.
  [[nodiscard]] TimeframeResult resume(const Frame& frame, const TimeframePlan<Det>& plan, const Checkpoint& from)
  {
    const auto first = static_cast<std::uint32_t>(from.summaries.size());
    if (first > iterationCount() || from.used.size() != frame.size()) {
      throw std::invalid_argument("a checkpoint of " + std::to_string(first) + " iterations on " + std::to_string(from.used.size()) + " rows for a tracker of " + std::to_string(mIterations.size()) + " on " + std::to_string(frame.size()));
    }
    if (mIterationObserver && !from.ghosts.empty()) {
      throw std::invalid_argument("an iteration observer on a run resumed after the looper tag absorbed pieces");
    }
    return runIterations(frame, plan, &from, iterationCount());
  }

  /// Profile every `run`, or leave the profiles empty (the default).
  void setProfiling(bool enabled) { mProfiling = enabled; }

  /// The tracker's arena, its stages' and loops' threads: for a pass that
  /// shares them (SeedingVertexPass).
  [[nodiscard]] detail::TaskArena& arena() noexcept { return mArena; }

  /// Record every zone and parallel chunk of the next runs into \a trace, or
  /// nothing with nullptr, the default. The trace must outlive the runs.
  void setTrace(profile::Trace* trace) { mTrace = trace; }

  /// One slice of iteration \a iteration, tracklets to levels, reading the used
  /// mask as `beginTimeframe` and the selections since left it: \a slicePlan,
  /// one of \a plan's slices (or planned alike), with \a plan's frame-wide
  /// bounds. \a vertexWindows are \a plan's for the iteration (`planTimeframe`);
  /// a beam-line iteration does not read them.
  [[nodiscard]] Result runSlice(std::uint32_t iteration, const Frame& frame, const TimeframePlan<Det>& plan, const SlicePlan<Det>& slicePlan, std::span<const SeedingVertex> vertices, const VertexWindows& vertexWindows)
  {
    assert(iteration < mIterations.size());
    return runPlannedSlice(iteration, frame, plan, slicePlan, slicePlan.slice, mBeamLine, vertices, vertexWindows, false);
  }

  /// A completed slice of `run`, as an observer sees it: after its roads and
  /// before the selection, with the used mask it read still in place. Every
  /// pointer is valid while the observer runs.
  struct SliceObservation {
    std::uint32_t iteration = 0U;
    const Frame* frame = nullptr;
    const Frame::TimeSlice* slice = nullptr;
    const Result* result = nullptr;
    const RoadCount* roads = nullptr; ///< the slice's road counts, starts and offsets
    const Records* records = nullptr; ///< the slice's selection records
  };
  using SliceObserver = std::function<void(const Tracker&, const SliceObservation&)>;

  /// A completed iteration of `run`: its selection, refit and follow
  /// done. The selection's records() are every slice's, appended in order.
  struct IterationObservation {
    std::uint32_t iteration = 0U;
    const GlobalTrackSelection<kMaxClusters>* selection = nullptr;
    const IterationSummary* summary = nullptr;
    std::span<const std::uint8_t> used;                        ///< the mask after the iteration
    const TrackRefit<Det>::Tracks* tracks = nullptr;           ///< every iteration's so far
    std::uint32_t trackOffset = 0U;                            ///< this iteration's first in `tracks`
    std::span<const typename Follow<Det>::Proposal> proposals; ///< one per track of it; empty without the follow
    /// With followEarlier, one per earlier track: their follow before this
    /// iteration's seeds.
    std::span<const typename Follow<Det>::Proposal> earlierProposals;
    /// With the follow, each selected record's track as the follow started
    /// from it (one per selected record, in its order): its inner and outward
    /// states and its rows then (the first `followStartCount` of its
    /// clusters), for a replay; and for each of the iteration's tracks its
    /// selected record's place among them (`followKept`); empty without the
    /// follow.
    std::span<const BoundTrackState> followStartInner;
    std::span<const BoundTrackState> followStart;
    std::span<const std::uint8_t> followStartCount;
    std::span<const std::uint32_t> followKept;
    /// With the follow, the used mask as the follow read it, before its
    /// rows and the length cut; empty without.
    std::span<const std::uint8_t> followUsed;
    /// With the follow, each selected record's track as the follow and its
    /// refit left it, before the length cut and the pT floor after the follow
    /// drop any (one per selected record, in its order): its rows, their
    /// count, its state and its refit's status; empty without the follow.
    std::span<const ClusterList<kMaxClusters>> followEndClusters;
    std::span<const std::uint8_t> followEndCount;
    std::span<const BoundTrackState> followEndState;
    std::span<const PropagationStatus> followEndStatus;
    /// With the follow, the follow's proposal for each selected record's
    /// track, before the cut after the follow drops any (one per selected
    /// record, in its order), for a replay of the dropped tracks' follow;
    /// empty without.
    std::span<const typename Follow<Det>::Proposal> selectedProposals;
    /// With the follow and `observeFollowedInputs`, the inputs
    /// (`FollowedTrackInput`) of each selected record's track, before the cut
    /// after the follow, 0 for one whose refit failed.
    std::span<const float> followedInputs;
    /// Each selected record's track's score by the cluster judge
    /// (`ClusterJudge::scores`); empty without one.
    std::span<const float> followedScores;
    /// With `observeTrimVersions`, what the trim could leave of every track
    /// this iteration followed (`follow::TrimVersion`); empty else.
    std::span<const std::vector<follow::TrimVersion<Det>>> trimVersions;
    /// The looper tag's edges this iteration: which later pieces it took and
    /// the pieces before them.
    std::span<const typename LooperTag<Det>::Edge> looperEdges;
  };
  using IterationObserver = std::function<void(const Tracker&, const IterationObservation&)>;

  /// Called by `run` after every completed slice -- QA that repeats a slice's
  /// work elsewhere, such as on a device. Nothing it does changes the tracking.
  void setSliceObserver(SliceObserver observer) { mSliceObserver = std::move(observer); }
  /// Called by `run` after every completed iteration, as the slice observer.
  void setIterationObserver(IterationObserver observer) { mIterationObserver = std::move(observer); }

  /// The model that scores each selection's records from the next run on
  /// (`scoreRecords`); null, the selection takes them in the quality order.
  void setTrackSelectionModel(std::shared_ptr<const TrackSelectionModel> model) { mTrackSelectionModel = std::move(model); }

  /// The models that judge each iteration's tracks cluster by cluster after the
  /// follow, in place of its trim (ClusterJudge.h), and with them the inactive
  /// layers' rows the tracks get later, from the next timeframe on. A track is
  /// kept from its score's cut on, its iteration's length after the follow and
  /// pT floors not read; the clusters dropped are free for the iterations after.
  /// Null, the trim, these and every row matched.
  void setClusterJudge(std::shared_ptr<const ClusterJudgeModels> models)
  {
    if (models && std::ranges::none_of(mIterations, [](const auto& parameters) { return parameters.follow; })) {
      throw std::invalid_argument("the cluster judge judges the tracks after the follow, and no iteration follows");
    }
    if (models && (!models->clusters.model || !models->tracks.model || (models->inactiveRows.model != nullptr) != (Detector<Det>::inactiveLayers != 0U))) {
      throw std::invalid_argument("the cluster judge needs a model of the clusters, one of the tracks, and one of the inactive layers' rows for a layout that has them and for no other");
    }
    mClusterJudgeModels = std::move(models);
  }
  /// Sees every inactive layer's row the judge judges, for a study.
  void setJudgedRowObserver(ClusterJudge<Det>::RowObserver observer) { mClusterJudge.setRowObserver(std::move(observer)); }
  /// Fill the inputs of every track after the follow for the iteration
  /// observer (`IterationObservation::followedInputs`), without a model too.
  void observeFollowedInputs(bool enabled) { mObserveFollowedInputs = enabled; }
  /// Record every version of each track the follow's trim could leave
  /// (`IterationObservation::trimVersions`).
  void observeTrimVersions(bool enabled) { mObserveTrimVersions = enabled; }
  /// The source map of the last slice: its halo rows.
  [[nodiscard]] const Scratch::Sources& sources() const { return mScratch.sources(); }
  /// The beam line as a seeding vertex, which a beam-line iteration reads.
  [[nodiscard]] const SeedingVertex& beamLine() const { return mBeamLine; }
  /// The most tracklets, triplets and neighbours one slice placed.
  [[nodiscard]] std::uint32_t trackletHighWater() const { return mTrackletHighWater; }
  [[nodiscard]] std::uint32_t tripletHighWater() const { return mTripletHighWater; }
  [[nodiscard]] std::uint32_t neighbourHighWater() const { return mNeighbourHighWater; }
  [[nodiscard]] std::uint32_t stagingHighWater() const { return mStagingHighWater; }
  [[nodiscard]] std::uint32_t stagingPredictionMisses() const { return mStagingPredictionMisses; }
  [[nodiscard]] std::size_t memoryHighWater() const { return mMemoryPool->getPeakMemory(); }

 private:
  [[nodiscard]] const IterationParameters<Det>& parameters() const { return mIterations[mIteration]; }

  /// \a site's staging for the timeframe, in \a backend: what the estimator
  /// learned from the timeframes before.
  template <typename StageBackend>
  void stageStaging(StagingSite site, StageBackend& backend)
  {
    auto& granted = mGranted[static_cast<std::uint32_t>(site)];
    granted = mEstimator.perThread(static_cast<std::uint32_t>(site), mRows);
    backend.prepareStagingPerThread(granted);
    backend.resetLargestUse();
  }

  /// Teach the estimator what \a backend's buffers held over the timeframe.
  template <typename StageBackend>
  void learnStaging(StagingSite site, const StageBackend& backend)
  {
    mEstimator.learn(static_cast<std::uint32_t>(site), backend.largestUse(), mGranted[static_cast<std::uint32_t>(site)], mRows, backend.grewSinceReset());
    mStagingPredictionMisses += backend.grewSinceReset() ? 1U : 0U;
  }

  /// `run` from \a from (none: the start) to iteration \a last.
  [[nodiscard]] TimeframeResult runIterations(const Frame& frame, const TimeframePlan<Det>& plan, const Checkpoint* from, std::uint32_t last);

  /// `runIterations` without its profile's activation: the iterations after
  /// \a from's (from the first without one) to \a last into \a result.
  void runTimeframe(const Frame& frame, const TimeframePlan<Det>& plan, TimeframeResult& result, const Checkpoint* from, std::uint32_t last)
  {
    {
      const profile::Zone zone{Phase::kBegin};
      result.status = beginTimeframe(frame);
    }
    if (result.status != StageStatus::kComplete) {
      return;
    }
    mRefit.clear();
    mStore.clear();
    mLooperTag.clear();
    mLooperTag.setRecording(static_cast<bool>(mIterationObserver));
    mClaims.clear();
    std::uint32_t first = 0U;
    if (from != nullptr) {
      first = static_cast<std::uint32_t>(from->summaries.size());
      std::ranges::copy(from->used, mUsed.begin());
      // The tracks into the pool: a limit ends the run with a status, as anywhere.
      result.status = guardOutOfMemory([&] {
        auto& tracks = mRefit.tracks();
        tracks.resize(static_cast<std::uint32_t>(from->tracks.size()));
        for (std::uint32_t track = 0; track < from->tracks.size(); ++track) {
          tracks.write(track, from->tracks[track]);
        }
        mClaims.assign(from->claims.begin(), from->claims.end());
        mLooperTag.restore(from->ghosts, from->legs);
        return StageStatus::kComplete;
      });
      if (result.status == StageStatus::kComplete) {
        result.status = commitTracks();
      }
      if (result.status != StageStatus::kComplete) {
        return;
      }
      result.iterations = from->summaries;
    }
    for (std::uint32_t iteration = first; iteration < last; ++iteration) {
      IterationSummary summary;
      profiled(summary.profile, Phase::kIteration, [&] { runIteration(iteration, frame, plan, summary); });
      result.profile += summary.profile;
      result.iterations.push_back(summary);
      if (summary.status != StageStatus::kComplete) {
        result.status = summary.status;
        return;
      }
    }
    if (last == iterationCount()) {
      const profile::Zone zone{Phase::kOverlapPartners};
      result.status = finishPartners(frame, result.partners);
      if (result.status != StageStatus::kComplete) {
        return;
      }
    }
    if constexpr (Detector<Det>::inactiveLayers != 0U) {
      if (last == iterationCount()) {
        const profile::Zone zone{Phase::kInactiveMatch};
        result.status = matchInactive(frame, plan, result.matches);
        if (result.status != StageStatus::kComplete) {
          return;
        }
      }
    }
    if (last == iterationCount()) {
      // The absorbed pieces' rows, after each kept track's other references.
      const auto legs = mLooperTag.legs();
      if (!legs.empty()) {
        result.status = mStore.recommitMatched(spreadForEach(), spreadChunk(static_cast<Index>(legs.size())), legs, ReferenceRole::kLooperLeg);
        if (result.status != StageStatus::kComplete) {
          return;
        }
      }
    }
    result.store = &mStore;
  }

  /// The tracks not committed yet into the store (TrackStore::commit).
  [[nodiscard]] StageStatus commitTracks()
  {
    const auto count = mRefit.size() - mStore.size();
    return mStore.commit(spreadForEach(), spreadChunk(count), std::as_const(mRefit).tracks());
  }

  /// After the last iteration, the inactive layers' rows matched to the
  /// tracks (InactiveMatch.h), how many into \a matches, and the store's
  /// matched tracks committed again with them.
  [[nodiscard]] StageStatus matchInactive(const Frame& frame, const TimeframePlan<Det>& plan, std::uint32_t& matches)
  {
    auto status = mMatch.run(spreadForEach(), mIterations.data(), frame, *mGeometry, mPropagator, std::as_const(mRefit).tracks(), std::span<std::uint8_t>{mUsed}, plan.layerMaxWidthPS);
    auto matched = mMatch.matched();                 // NOLINT(misc-const-correctness): written under if constexpr, which the check does not see
    BoundedVector<TrackRow> kept{mMemoryPool.get()}; // NOLINT(misc-const-correctness): as matched
    if constexpr (Detector<Det>::inactiveLayers != 0U) {
      if (mClusterJudgeModels && status == StageStatus::kComplete) {
        status = mClusterJudge.refuse(forEachIn(1U), [&](std::uint32_t iteration) { return judging(iteration, frame, plan, mUsed.data()); }, *mClusterJudgeModels, std::as_const(mRefit).tracks(), matched, std::span<std::uint8_t>{mUsed}, kept);
        matched = kept;
      }
    }
    matches = static_cast<std::uint32_t>(matched.size());
    if (status == StageStatus::kComplete && matches != 0U) {
      status = mStore.recommitMatched(spreadForEach(), spreadChunk(matches), matched);
    }
    mMatch.clearStorage();
    return status;
  }

  /// After the last iteration, every track with overlap partners fitted with
  /// them (`OverlapPartners::finish`) and committed again with them, what it
  /// did into \a finished.
  [[nodiscard]] StageStatus finishPartners(const Frame& frame, OverlapPartners<Det>::Finished& finished)
  {
    if (mClaims.empty()) {
      return StageStatus::kComplete;
    }
    auto status = mPartners.finish(fitForEach(), mIterations.data(), frame, *mGeometry, mPropagator, mRefit.tracks(), std::span<const PartnerClaim>{mClaims}, std::span<std::uint8_t>{mUsed});
    finished = mPartners.finished();
    if (status == StageStatus::kComplete) {
      status = mStore.recommitPartnered(spreadForEach(), spreadChunk(static_cast<Index>(mPartners.listed().size())), std::as_const(mRefit).tracks(), mPartners.listed(), mPartners.offsets(), mPartners.partners());
    }
    mPartners.clearStorage();
    return status;
  }

  /// What one iteration grew, back to the pool at its end, after its
  /// observers: the slices' storage -- the
  /// scratch, the staging and chunk lists a failed slice left
  /// (`releasePlacedStaging`), the road counts, the
  /// records -- and the selection's records' and the follows'. Kept from one iteration
  /// to the next, each buffer would hold the largest size any iteration gave
  /// it, whichever shape the next one has. The staging sizes the estimator
  /// granted stay; the next iteration allocates its own.
  void releaseIterationStorage() noexcept
  {
    mScratch.clearStorage();
    mTrackletStage.releaseStorage();
    mTripletStage.releaseStorage();
    mNeighbourStage.releaseStorage();
    mRecordStage.releaseStorage();
    mRoads.clearStorage();
    mRecords.clearStorage();
    mTrackSelection.clearRecordStorage();
    mFollow.clearStorage();
    mFollowEarlier.clearStorage();
    mJoin.clearStorage();
    mLooperTag.clearStorage();
    mInactiveRows.clearStorage();
    mMatch.clearStorage();
    mPartners.clearStorage();
    deepVectorClear(mMemoryPool.get(), mKeptTracks, mChangedTracks);
    mDropScratch.setMemoryResource(mMemoryPool.get());
  }

  /// Iteration \a iteration of `run`: its slices, the selection, the refit
  /// and the follow, into \a summary, whose status says how far it got.
  void runIteration(std::uint32_t iteration, const Frame& frame, const TimeframePlan<Det>& plan, IterationSummary& summary)
  {
    const auto forEach = hostForEach();
    const auto fits = fitForEach();
    // The selection's sorts on the tracker's threads, as its loops.
    const auto sort = [&](std::span<std::uint32_t> indices, const auto& less) { mNeighbourStage.sortIndices(indices, less); };
    summary.haloPS = plan.haloPS;
    mTrackSelection.clear();
    mPartnerCandidates.clear();
    // With followEarlier the earlier iterations' tracks are followed first,
    // with this iteration's settings: the rows they take are theirs before
    // this iteration's seeds are made.
    const bool earlier = mIterations[iteration].followEarlier && mRefit.size() != 0U;
    if (earlier) {
      const profile::Zone zone{Phase::kFollowEarlier};
      summary.status = runFollow(mFollowEarlier, mIterations[iteration], frame, plan, 0U, true);
      tallyFollow(mFollowEarlier, summary.tracksFollowedEarlier, summary.clustersFollowedEarlierOutward, summary.clustersFollowedEarlierInward);
      if (summary.status == StageStatus::kComplete) {
        // The tracks it extended or trimmed in place, committed again.
        summary.status = mStore.recommitChanged(spreadForEach(), spreadChunk(mStore.size()), std::as_const(mRefit).tracks(), mChangedTracks);
      }
      if (summary.status == StageStatus::kComplete) {
        summary.status = notePartnerCandidates();
      }
      if (summary.status != StageStatus::kComplete) {
        return;
      }
    }
    for (const auto& slicePlan : plan.slices) {
      if (summary.status != StageStatus::kComplete) {
        break;
      }
      const auto sliced = runPlannedSlice(iteration, frame, plan, slicePlan, slicePlan.slice, plan.beamLine, plan.vertices, plan.vertexWindows[iteration], true);
      summary.status = sliced.status;
      if (summary.status == StageStatus::kComplete) {
        {
          const profile::Zone zone{Phase::kRoads};
          // Guarded whole: the fit's setup allocates before its stage's own
          // guard.
          summary.status = guardOutOfMemory([&] { return runRoads(frame, summary, iteration); });
        }
        if (mSliceObserver && summary.status == StageStatus::kComplete) {
          const profile::Zone zone{Phase::kObservers};
          mSliceObserver(*this, {
                                  .iteration = iteration,
                                  .frame = &frame,
                                  .slice = &slicePlan.slice,
                                  .result = &sliced,
                                  .roads = &mRoads,
                                  .records = &mRecords,
                                });
        }
      }
      ++summary.slices;
    }
    if (summary.status != StageStatus::kComplete) {
      return;
    }

    {
      const profile::Zone zone{Phase::kTrackSelection};
      // The mask as the selection finds it, for the drop after the follow:
      // any selected track's refit may fail.
      summary.status = guardOutOfMemory([&] {
        // Overwritten whole: kept from iteration to iteration, copied in parallel.
        resizeBoundedVector(mUsedBeforeTrackSelection, mUsed.size(), mMemoryPool.get());
        copyInParallel(std::span<const std::uint8_t>{mUsed}, std::span<std::uint8_t>{mUsedBeforeTrackSelection});
        return StageStatus::kComplete;
      });
      if (summary.status != StageStatus::kComplete) {
        return;
      }
      const auto select = [&](const auto& scorer) { return mTrackSelection.select(forEach, sort, mIterations[iteration].sharedInnermost, mUsed, scorer); };
      if (mTrackSelectionModel) {
        summary.status = select([&](std::span<const Index> ranked, std::span<float> scores) {
          scoreRecords<Det, kMaxClusters>(*mTrackSelectionModel, mTrackSelection.records(), ranked, frame, *mGeometry, forEachIn(1U), [&](std::span<std::uint64_t> keys) { mNeighbourStage.sortKeys(keys); }, mMemoryPool.get(), scores);
        });
      } else {
        summary.status = select(NoScorer{});
      }
    }
    summary.records = mTrackSelection.recordCount();
    summary.recordBytes = summary.records * sizeof(typename BoundedColumns<TrackSelectionRecordOf<kMaxClusters>::template RecordT>::Record);
    summary.duplicates = mTrackSelection.duplicates();
    summary.mismatches = mTrackSelection.mismatches();
    summary.rounds = mTrackSelection.rounds();
    summary.tracks = static_cast<std::uint32_t>(mTrackSelection.selected().size());
    const auto trackOffset = mRefit.size();
    bool followed = false;
    bool started = false;
    if (summary.status == StageStatus::kComplete) {
      {
        const profile::Zone zone{Phase::kRefit};
        summary.status = mRefit.run(fits, mTrackSelection, mIterations[iteration], frame, *mGeometry, mPropagator, static_cast<std::uint8_t>(iteration));
      }
      const auto status = mRefit.tracks().view().status;
      for (auto track = trackOffset; track < mRefit.size(); ++track) {
        summary.refitFailures += static_cast<std::uint32_t>(status[track] != PropagationStatus::kOk);
      }
      if (summary.status == StageStatus::kComplete && mIterations[iteration].follow) {
        // What the follow starts from, kept only for an observer's replay.
        started = static_cast<bool>(mIterationObserver);
        if (started || mClusterJudgeModels) {
          copyInParallel(std::span<const std::uint8_t>{mUsed}, std::span<std::uint8_t>{mFollowUsed});
        }
        if (started) {
          const auto view = std::as_const(mRefit.tracks()).view();
          mFollowStartInner.assign(view.state + trackOffset, view.state + mRefit.size());
          mFollowStart.assign(view.outwardState + trackOffset, view.outwardState + mRefit.size());
          mFollowStartCount.assign(view.count + trackOffset, view.count + mRefit.size());
          mFollowKept.resize(mFollowStart.size());
          std::iota(mFollowKept.begin(), mFollowKept.end(), 0U);
        }
        {
          const profile::Zone zone{Phase::kFollow};
          mTrimVersions.resize(mObserveTrimVersions ? mRefit.size() - trackOffset : 0U);
          summary.status = runFollow(mFollow, mIterations[iteration], frame, plan, trackOffset, false);
        }
        if (mClusterJudgeModels && summary.status == StageStatus::kComplete) {
          const profile::Zone zone{Phase::kClusterJudge};
          summary.status = mClusterJudge.run(forEachIn(1U), judging(iteration, frame, plan, mFollowUsed.data()), *mClusterJudgeModels, mRefit.tracks(), trackOffset, mFollow.proposals());
        }
        if (summary.status == StageStatus::kComplete) {
          tallyFollow(mFollow, summary.tracksFollowed, summary.clustersFollowedOutward, summary.clustersFollowedInward);
        }
        followed = summary.status == StageStatus::kComplete;
        if (started && followed) {
          const auto view = std::as_const(mRefit.tracks()).view();
          mFollowEndClusters.assign(view.clusters + trackOffset, view.clusters + mRefit.size());
          mFollowEndCount.assign(view.count + trackOffset, view.count + mRefit.size());
          mFollowEndState.assign(view.state + trackOffset, view.state + mRefit.size());
          mFollowEndStatus.assign(view.status + trackOffset, view.status + mRefit.size());
          mSelectedProposals.assign(mFollow.proposals().begin(), mFollow.proposals().end());
        }
      }
    }
    const bool judged = followed && mClusterJudgeModels != nullptr;
    mFollowedInputs.clear();
    if (followed && mObserveFollowedInputs) {
      fillFollowedInputs(frame, trackOffset);
    }
    if ((summary.refitFailures != 0U || dropsAfterFollow(mIterations[iteration]) || judged) && summary.status == StageStatus::kComplete) {
      const profile::Zone zone{Phase::kLengthCut};
      summary.status = guardOutOfMemory([&] {
        summary.tracksDropped = dropTracks(mIterations[iteration], trackOffset, followed, started, judged) - summary.refitFailures;
        return StageStatus::kComplete;
      });
    }
    // The join of the iteration's tracks to the earlier iterations' ones.
    if (summary.status == StageStatus::kComplete && trackOffset != 0U) {
      const profile::Zone zone{Phase::kJoin};
      summary.status = joinTracks(frame, plan, trackOffset, followed, started, summary.tracksJoined);
    }
    // The looper tag: the iteration's later pieces of loopers absorbed into their first ones.
    if (summary.status == StageStatus::kComplete) {
      const profile::Zone zone{Phase::kLooperTag};
      summary.status = tagLoopers(iteration, plan, trackOffset, followed, started, summary);
    }
    if constexpr (Detector<Det>::inactiveLayers != 0U) {
      const auto joined = std::span<const std::uint32_t>{mTouched};
      if (summary.status == StageStatus::kComplete) {
        summary.status = gatherInactiveCandidates(trackOffset, joined);
      }
      if (summary.status == StageStatus::kComplete) {
        const profile::Zone zone{Phase::kInactiveRows};
        summary.status = mInactiveRows.run(spreadForEach(), spreadChunk(static_cast<Index>(mInactiveCandidates.size())), mIterations[iteration], frame, *mGeometry, mPropagator, mRefit.tracks(), std::span<const std::uint32_t>{mInactiveCandidates}, std::span<std::uint8_t>{mUsed}, plan.layerMaxWidthPS, mSensorCells.view());
        summary.inactiveRows = static_cast<std::uint32_t>(mInactiveRows.changed().size());
        if (mClusterJudgeModels && summary.status == StageStatus::kComplete) {
          std::uint32_t out = 0U;
          summary.status = guardOutOfMemory([&] {
            BoundedVector<TrackRow> taken{mMemoryPool.get()};
            mInactiveRows.taken(mInactiveCandidates, taken);
            return mClusterJudge.takeOut(forEachIn(1U), judging(iteration, frame, plan, mUsed.data()), *mClusterJudgeModels, iteration, mRefit.tracks(), taken, std::span<std::uint8_t>{mUsed}, out);
          });
          summary.inactiveRows -= out;
        }
      }
    }
    const auto changedEarlier = [&](std::span<const std::uint32_t> changed) { return !changed.empty() && changed.front() < trackOffset; };
    if (summary.status == StageStatus::kComplete && (summary.tracksJoined != 0U || summary.looperSwaps != 0U || changedEarlier(mInactiveRows.changed()))) {
      // The earlier tracks the join or the inactive rows changed, committed again.
      summary.status = mStore.recommitChanged(spreadForEach(), spreadChunk(mStore.size()), std::as_const(mRefit).tracks(), mChangedTracks);
      if (summary.status == StageStatus::kComplete) {
        summary.status = notePartnerCandidates();
      }
    }
    if constexpr (overlapLayers<Det> != 0U) {
      if (summary.status == StageStatus::kComplete) {
        const profile::Zone zone{Phase::kOverlapPartners};
        summary.status = claimPartners(iteration, frame, plan, trackOffset);
        summary.overlapPartners = mPartners.counts();
      }
    }
    if (summary.status == StageStatus::kComplete) {
      // The iteration's tracks as the follow and the length cut left them.
      const profile::Zone zone{Phase::kCommit};
      summary.status = commitTracks();
    }
    if (mIterationObserver && summary.status == StageStatus::kComplete) {
      const profile::Zone zone{Phase::kObservers};
      mIterationObserver(*this, {
                                  .iteration = iteration,
                                  .selection = &mTrackSelection,
                                  .summary = &summary,
                                  .used = mUsed,
                                  .tracks = &mRefit.tracks(),
                                  .trackOffset = trackOffset,
                                  .proposals = followed ? mFollow.proposals() : std::span<const typename Follow<Det>::Proposal>{},
                                  .earlierProposals = earlier ? mFollowEarlier.proposals() : std::span<const typename Follow<Det>::Proposal>{},
                                  .followStartInner = started ? std::span<const BoundTrackState>{mFollowStartInner} : std::span<const BoundTrackState>{},
                                  .followStart = started ? std::span<const BoundTrackState>{mFollowStart} : std::span<const BoundTrackState>{},
                                  .followStartCount = started ? std::span<const std::uint8_t>{mFollowStartCount} : std::span<const std::uint8_t>{},
                                  .followKept = started ? std::span<const std::uint32_t>{mFollowKept} : std::span<const std::uint32_t>{},
                                  .followUsed = started ? std::span<const std::uint8_t>{mFollowUsed} : std::span<const std::uint8_t>{},
                                  .followEndClusters = started && followed ? std::span<const ClusterList<kMaxClusters>>{mFollowEndClusters} : std::span<const ClusterList<kMaxClusters>>{},
                                  .followEndCount = started && followed ? std::span<const std::uint8_t>{mFollowEndCount} : std::span<const std::uint8_t>{},
                                  .followEndState = started && followed ? std::span<const BoundTrackState>{mFollowEndState} : std::span<const BoundTrackState>{},
                                  .followEndStatus = started && followed ? std::span<const PropagationStatus>{mFollowEndStatus} : std::span<const PropagationStatus>{},
                                  .selectedProposals = started && followed ? std::span<const typename Follow<Det>::Proposal>{mSelectedProposals} : std::span<const typename Follow<Det>::Proposal>{},
                                  .followedInputs = mFollowedInputs,
                                  .followedScores = judged ? mClusterJudge.scores() : std::span<const float>{},
                                  .trimVersions = followed ? std::span<const std::vector<follow::TrimVersion<Det>>>{mTrimVersions} : std::span<const std::vector<follow::TrimVersion<Det>>>{},
                                  .looperEdges = mLooperTag.edges(),
                                });
    }
    releaseIterationStorage();
  }

  /// \a follow run on the tracks from \a trackOffset with \a parameters
  /// (`Follow::run`), \a earlier for the earlier iterations' tracks.
  [[nodiscard]] StageStatus runFollow(Follow<Det>& follow, const IterationParameters<Det>& parameters, const Frame& frame, const TimeframePlan<Det>& plan, std::uint32_t trackOffset, bool earlier)
  {
    if (mOccupancyOffsets.empty()) {
      throw std::logic_error("the follow needs the track model set before the timeframe began (setTrackModel, beginTimeframe)");
    }
    return follow.run(fitForEach(), parameters, frame, *mGeometry, mPropagator, mRefit.tracks(), trackOffset, parameters.sharedInnermost == 0U, earlier, mUsed, plan.layerMaxWidthPS, mSensorCells.view(), occupancy(), !earlier && mObserveTrimVersions ? mTrimVersions.data() : nullptr, mClusterJudgeModels == nullptr);
  }

  /// \a follow's proposals tallied into \a tracks, \a outward and \a inward.
  static void tallyFollow(const Follow<Det>& follow, std::uint32_t& tracks, std::uint32_t& outward, std::uint32_t& inward)
  {
    const auto proposals = follow.proposals();
    const FollowChanged<typename Follow<Det>::Proposal> changed{.proposals = proposals.data()};
    for (Index at = 0; at < proposals.size(); ++at) {
      tracks += changed(at) ? 1U : 0U;
      outward += proposals[at].outwardCount;
      inward += proposals[at].inwardCount;
    }
  }

  /// \a body() with its profile \a into open and \a phase's zone, where
  /// profiling is on; plain otherwise.
  template <typename Body>
  void profiled(profile::Profile& into, Phase phase, const Body& body)
  {
    if (!mProfiling) {
      body();
      return;
    }
    const profile::Activation activation{into, mMemoryPool.get(), mTrace};
    const profile::Zone zone{phase};
    body();
  }

  /// The tracks from \a trackOffset on whose refit failed, and those that
  /// \a parameters do not keep after the follow (`keptAfterFollow`: fewer
  /// clusters than its length after it, or below its pT floor; with \a judged by
  /// the judge's score instead), dropped: the others keep their order, and their proposals with them when
  /// \a followed, and their selected records' places (`mFollowKept`) when
  /// \a started kept the follow's start for an observer. The used mask becomes the one before the
  /// selection plus the rows of every kept track, marked as they are now: a dropped track's rows
  /// no kept one holds are free again, an earlier iteration's are untouched.
  /// Returns how many were dropped.
  std::uint32_t dropTracks(const IterationParameters<Det>& parameters, std::uint32_t trackOffset, bool followed, bool started, bool judged)
  {
    auto& tracks = mRefit.tracks();
    const auto view = std::as_const(tracks).view();
    const auto count = tracks.size() - trackOffset;
    const auto chunk = spreadChunk(count);
    const auto forEach = forEachIn(chunk);
    // The kept tracks, as offsets from trackOffset, in order (the serial
    // loop's result, in parallel).
    const KeptAfterFollow<Det> keep{.parameters = &parameters, .count = view.count + trackOffset, .state = view.state + trackOffset, .status = view.status + trackOffset};
    if (judged) {
      host_algorithms::compactIndices(forEach, count, chunk, KeptByScore{.status = keep.status, .scores = mClusterJudge.scores().data(), .least = mClusterJudgeModels->tracks.cut}, mKeptTracks);
    } else {
      host_algorithms::compactIndices(forEach, count, chunk, keep, mKeptTracks);
    }
    const auto kept = static_cast<Index>(mKeptTracks.size());
    // Their rows as they are now; two kept tracks sharing a row write the same value.
    forEachIn(spreadChunk(kept))(kept, [&](Index at) {
      const auto track = trackOffset + mKeptTracks[at];
      for (std::uint8_t i = 0U; i < view.count[track]; ++i) {
        const auto row = view.clusters[track].index[i];
        std::atomic_ref<std::uint8_t>{mUsedBeforeTrackSelection[row]}.store(mUsed[row], std::memory_order_relaxed);
      }
    });
    const std::uint32_t dropped = count - kept;
    keepTracks(trackOffset, followed, started);
    copyInParallel(std::span<const std::uint8_t>{mUsedBeforeTrackSelection}, std::span<std::uint8_t>{mUsed});
    return dropped;
  }

  /// What iteration \a iteration's tracks are judged with, \a used the mask.
  [[nodiscard]] cluster_judge::Judging<Det> judging(std::uint32_t iteration, const Frame& frame, const TimeframePlan<Det>& plan, const std::uint8_t* used) const
  {
    return {
      .parameters = &mIterations[iteration],
      .frame = &frame,
      .geometry = mGeometry,
      .propagator = mPropagator,
      .used = used,
      .maxCandidateWidthPS = plan.layerMaxWidthPS.data(),
      .cells = mSensorCells.view(),
      .occupancy = occupancy(),
    };
  }

  /// The inputs of the tracks from \a trackOffset on after the follow, for the
  /// iteration observer.
  void fillFollowedInputs(const Frame& frame, std::uint32_t trackOffset)
  {
    const auto view = std::as_const(mRefit.tracks()).view();
    const auto count = static_cast<Index>(mRefit.size() - trackOffset);
    constexpr std::uint32_t kInputs = kNFollowedTrackInputs<Det>;
    mFollowedInputs.assign(count * std::size_t{kInputs}, 0.F);
    fitForEach()(count, [&](Index at) {
      if (view.status[trackOffset + at] == PropagationStatus::kOk) {
        followed_track::fillInputs<Det>(view, trackOffset + at, frame, *mGeometry, mPropagator, &mFollowedInputs[at * kInputs]);
      }
    });
  }

  /// The earlier tracks `TrackStore::recommitChanged` just listed as
  /// changed, noted as the iteration's overlap partners' candidates.
  [[nodiscard]] StageStatus notePartnerCandidates()
  {
    return guardOutOfMemory([&] {
      mPartnerCandidates.insert(mPartnerCandidates.end(), mChangedTracks.begin(), mChangedTracks.end());
      return StageStatus::kComplete;
    });
  }

  /// Iteration \a iteration's overlap partners (`OverlapPartners::run`) for
  /// its tracks, from \a trackOffset, and the earlier ones it changed: the
  /// new claims merged into the run's, which stay ordered by track.
  [[nodiscard]] StageStatus claimPartners(std::uint32_t iteration, const Frame& frame, const TimeframePlan<Det>& plan, std::uint32_t trackOffset)
  {
    auto status = guardOutOfMemory([&] {
      std::ranges::sort(mPartnerCandidates);
      const auto unique = std::ranges::unique(mPartnerCandidates);
      mPartnerCandidates.erase(unique.begin(), unique.end());
      for (auto track = trackOffset; track < mRefit.size(); ++track) {
        mPartnerCandidates.push_back(track);
      }
      return StageStatus::kComplete;
    });
    if (status != StageStatus::kComplete || mPartnerCandidates.empty()) {
      return status;
    }
    status = mPartners.run(fitForEach(), fitChunk(static_cast<Index>(mPartnerCandidates.size())), mIterations.data(), iteration, frame, *mGeometry, mPropagator, mSensorCells.view(), std::span<const SensorFootprint>{mSensorCells.footprints()}, mRefit.tracks(), std::span<const std::uint32_t>{mPartnerCandidates}, std::span<const PartnerClaim>{mClaims}, std::span<std::uint8_t>{mUsed}, std::span<const std::uint32_t>{plan.layerMaxWidthPS}, std::span<const Scalar>{plan.layerMaxLocVariance});
    if (status != StageStatus::kComplete) {
      return status;
    }
    return guardOutOfMemory([&] {
      const auto claims = mPartners.claims();
      const auto middle = static_cast<std::ptrdiff_t>(mClaims.size());
      mClaims.insert(mClaims.end(), claims.begin(), claims.end());
      std::inplace_merge(mClaims.begin(), mClaims.begin() + middle, mClaims.end(), [](const PartnerClaim& a, const PartnerClaim& b) { return a.track < b.track; });
      return StageStatus::kComplete;
    });
  }

  /// The join of the tracks from \a trackOffset on to the earlier ones
  /// (TrackJoin.h): the joined ones removed (`keepTracks`), the earlier ones
  /// that took them committed again; how many into \a joined.
  [[nodiscard]] StageStatus joinTracks(const Frame& frame, const TimeframePlan<Det>& plan, std::uint32_t trackOffset, bool followed, bool started, std::uint32_t& joined)
  {
    auto& tracks = mRefit.tracks();
    const auto status = mJoin.run(spreadForEach(), spreadChunk(tracks.size() - trackOffset), mIterations.data(), frame, *mGeometry, mPropagator, tracks, trackOffset, plan.layerMaxWidthPS);
    joined = static_cast<std::uint32_t>(mJoin.joined().size());
    if (status != StageStatus::kComplete || joined == 0U) {
      return status;
    }
    return guardOutOfMemory([&] {
      keepAllBut(tracks.size() - trackOffset, mJoin.joined());
      keepTracks(trackOffset, followed, started);
      return StageStatus::kComplete;
    });
  }

  /// The looper tag after the join (LooperTag.h): the iteration's later
  /// pieces removed (`keepTracks`), an earlier slot that takes a new first
  /// piece written over by it (its rows looper legs; its overlap partners'
  /// claims stay, the partners' finish releases those that do not fit), the
  /// earlier tracks the join or a swap changed into `mTouched` (ascending).
  [[nodiscard]] StageStatus tagLoopers(std::uint32_t iteration, const TimeframePlan<Det>& plan, std::uint32_t trackOffset, bool followed, bool started, IterationSummary& summary)
  {
    auto& tracks = mRefit.tracks();
    const auto joined = summary.tracksJoined != 0U ? mJoin.changed() : std::span<const std::uint32_t>{};
    const auto status = mLooperTag.run(spreadForEach(), spreadChunk(tracks.size() - trackOffset), mIterations[iteration], *mGeometry, mPropagator, tracks, trackOffset, plan.vertices);
    if (status != StageStatus::kComplete) {
      return status;
    }
    return guardOutOfMemory([&] {
      const auto swaps = mLooperTag.swaps();
      const auto removed = mLooperTag.removed();
      summary.looperPairs = mLooperTag.lastPairs();
      summary.looperSwaps = static_cast<std::uint32_t>(swaps.size());
      summary.tracksAbsorbed = static_cast<std::uint32_t>(removed.size()) - summary.looperSwaps;
      mTouched.assign(joined.begin(), joined.end());
      for (const auto& swap : swaps) {
        tracks.write(swap.slot, tracks.read(swap.from));
        mTouched.push_back(swap.slot);
      }
      std::ranges::sort(mTouched);
      mTouched.erase(std::ranges::unique(mTouched).begin(), mTouched.end());
      keepAllBut(tracks.size() - trackOffset, removed);
      mLooperTag.commit(trackOffset, std::span<const std::uint32_t>{mKeptTracks});
      if (!removed.empty()) {
        keepTracks(trackOffset, followed, started);
      }
      return StageStatus::kComplete;
    });
  }

  /// The candidates of the inactive layers' rows: the earlier tracks the
  /// join changed (\a joined, ascending), then the tracks from
  /// \a trackOffset on.
  [[nodiscard]] StageStatus gatherInactiveCandidates(std::uint32_t trackOffset, std::span<const std::uint32_t> joined)
  {
    return guardOutOfMemory([&] {
      const auto own = mRefit.size() - trackOffset;
      resizeBoundedVector(mInactiveCandidates, joined.size() + own, mMemoryPool.get());
      std::ranges::copy(joined, mInactiveCandidates.begin());
      for (std::uint32_t at = 0; at < own; ++at) {
        mInactiveCandidates[joined.size() + at] = trackOffset + at;
      }
      return StageStatus::kComplete;
    });
  }

  /// `mKeptTracks`: the offsets in [0, \a count) but those of \a removed
  /// (ascending).
  void keepAllBut(Index count, std::span<const std::uint32_t> removed)
  {
    resizeBoundedVector(mKeptTracks, count - static_cast<Index>(removed.size()), mMemoryPool.get());
    for (Index at = 0, next = 0, kept = 0; at < count; ++at) {
      if (next < removed.size() && removed[next] == at) {
        ++next;
        continue;
      }
      mKeptTracks[kept++] = at;
    }
  }

  /// The tracks from \a trackOffset on, of them only those `mKeptTracks`
  /// lists (offsets from \a trackOffset, ascending): the others removed, the
  /// kept ones in their order, their proposals with them when \a followed,
  /// and their selected records' places (`mFollowKept`) when \a started
  /// kept the follow's start for an observer.
  void keepTracks(std::uint32_t trackOffset, bool followed, bool started)
  {
    auto& tracks = mRefit.tracks();
    const auto kept = static_cast<Index>(mKeptTracks.size());
    // Up to the first dropped track every kept one stays where it is; from it
    // on each moves down, through a scratch: in place, a parallel move would
    // overwrite tracks still to be read.
    const auto first = o2::gpu::CAAlgo::partitionPoint(Index{0U}, kept, [&](Index at) { return mKeptTracks[at] == at; });
    const auto moved = kept - first;
    if (moved != 0U) {
      const auto forEachMoved = forEachIn(spreadChunk(moved));
      mDropScratch.resizeRewritten(moved);
      forEachMoved(moved, [&](Index at) { mDropScratch.write(at, tracks.read(trackOffset + mKeptTracks[first + at])); });
      forEachMoved(moved, [&](Index at) { tracks.write(trackOffset + first + at, mDropScratch.read(at)); });
      if (followed) {
        mFollow.keepProposals(std::span<const Index>{mKeptTracks}.subspan(first), first, forEachMoved);
      }
      if (started) {
        for (Index at = first; at < kept; ++at) {
          mFollowKept[at] = mFollowKept[mKeptTracks[at]];
        }
      }
    }
    tracks.resize(trackOffset + kept);
    if (followed) {
      mFollow.truncateProposals(kept);
    }
    if (started) {
      mFollowKept.resize(kept);
    }
  }

  /// \a from copied into \a to (as long), on the host threads.
  template <typename T>
  void copyInParallel(std::span<const T> from, std::span<T> to)
  {
    const auto count = static_cast<Index>(from.size());
    forEachIn(spreadChunk(count))(count, [&](Index at) { to[at] = from[at]; });
  }

  /// The tracklet stage over host memory of \a inputs, as `runPlannedSlice`
  /// runs it, reading \a beamLine for a beam-line iteration (the general
  /// one, or the beam-line one for a beam-line iteration, which makes the
  /// same tracklets).
  template <VertexSource Source, bool Shape, bool DiscWindow, bool Displaced>
  [[nodiscard]] TrackletStageFor<Det, Source, Shape, DiscWindow, Displaced> trackletStage(const TrackletInputs<Det>& inputs, const Frame& frame, const SeedingVertex& beamLine, std::span<const SeedingVertex> vertices, const VertexWindows& vertexWindows) const
  {
    return {*inputs.parameters, *inputs.sources, frame, inputs.targetBlocks, beamLine, vertices, inputs.maxCandidateWidthPS, vertexWindows, mUsed.data(), inputs.gate};
  }

  struct LayeredNeighbours {
    NeighbourStage<Det> body;
    std::array<Index, kLayerCount + 1U> layerBoundaries;
    LayerDepthGroups<Det> layerGroups = ::o2::gtrk::layerDepthGroups<Det>;
    template <typename Emitter>
    void operator()(Index element, Emitter& emitter) const
    {
      body(element, emitter);
    }
  };

  /// One planned slice of iteration \a iteration, tracklets to levels, with
  /// \a plan's frame-wide bounds; the stage reads \a beamLine or \a
  /// vertices, as the iteration chose, and its gate the core ranges of \a
  /// owner, the slice the caller keeps.
  [[nodiscard]] Result runPlannedSlice(std::uint32_t iteration, const Frame& frame, const TimeframePlan<Det>& plan, const SlicePlan<Det>& slicePlan, const Frame::TimeSlice& owner, const SeedingVertex& beamLine, std::span<const SeedingVertex> vertices, const VertexWindows& vertexWindows, bool countRoads);

  /// The tracklet stage, its tracklets kept only where they can be on a
  /// triplet path of the iteration's minClusters (TrackletContinuations.h).
  /// On such a path every tracklet but the first is the second of an accepted
  /// triplet, so inside the dip-angle window of its predecessor, and every
  /// tracklet but the last the first of one, so with its successor inside its
  /// own window. The layers are made depth by depth: a tracklet on a link that
  /// may not start a path is made only inside a window of a kept tracklet into
  /// its source, merged before its depth is made; the tracklets each depth
  /// made add their windows into their targets before the next is made. Then
  /// each source's staged tracklets are put in the sort's order and a backward
  /// sweep keeps those whose link may end a path or with a kept tracklet out of
  /// their target in their window. Every tracklet of such a path stays, so the
  /// kept triplets, their levels and the roads do not change.
  template <typename Stage>
  struct ContinuingTracklets {
    Tracker* tracker = nullptr;
    const Stage* stage = nullptr;
    const Frame* frame = nullptr;
    const TimeframePlan<Det>* plan = nullptr;
    LinkPathEnds<Det> ends;
    std::array<Index, kLayerCount + 1U> layerBoundaries{};
    LayerDepthGroups<Det> layerGroups = ::o2::gtrk::layerDepthGroups<Det>;

    ContinuingTracklets(Tracker* owner, const Stage* made, const Frame* measurements, const TimeframePlan<Det>* timeframe, const LinkPathEnds<Det>& pathEnds)
      : tracker(owner), stage(made), frame(measurements), plan(timeframe), ends(pathEnds)
    {
      const auto& sources = tracker->mScratch.sources();
      std::copy(sources.offsets.begin(), sources.offsets.end(), layerBoundaries.begin());
      tracker->mScratch.trackletContinuations().beginWindows(static_cast<std::uint32_t>(tracker->mArena.maxConcurrency()), kLayerCount);
    }

    [[nodiscard]] ContinuationWindows<Det> windows() const
    {
      return {.parameters = &tracker->parameters(), .ends = &ends, .sources = &tracker->mScratch.sources(), .frame = frame, .targetBounds = plan->layerTargetBounds.data()};
    }

    /// The emitter of one source: a tracklet only where it may start a path or
    /// lies in a window into its source. Kept small: it is inlined into the
    /// stage's candidate loop; the windows are added in a pass of their own.
    template <typename Emitter>
    struct Continuing {
      const ContinuingTracklets* owner = nullptr;
      Emitter* emitter = nullptr;
      LayerID layer = 0U;
      Index key = 0U; ///< the source's number in its layer times the layer's slots

      void emit(const Tracklet& tracklet)
      {
        const auto& pathEnds = owner->ends;
        if (pathEnds.mayStart[tracklet.link] || owner->tracker->mScratch.trackletContinuations().covers(layer, key + pathEnds.slot[tracklet.link], tracklet.lambda)) {
          emitter->emit(tracklet);
        }
      }
    };

    template <typename Emitter>
    void operator()(Index element, Emitter& emitter) const
    {
      const auto& sources = tracker->mScratch.sources();
      const LayerID layer = sources.row(element).layer;
      Continuing<Emitter> continuing{.owner = this, .emitter = &emitter, .layer = layer, .key = (element - sources.offsets[layer]) * ends.slots[layer]};
      (*stage)(element, continuing);
    }

    /// The windows of the tracklets the group before made, each on its
    /// target's out-links that may not start a path; then those into the
    /// layers of depth group \a group merged, the group before's given back.
    template <typename Generated>
    void beforeGroup(std::uint32_t group, const Generated& previous) const
    {
      const profile::Zone zone{Phase::kTrackletWindows};
      auto& continuations = tracker->mScratch.trackletContinuations();
      const auto& sources = tracker->mScratch.sources();
      const auto out = windows();
      previous.forEach([&](Index /*element*/, const auto& tracklets, Index at) {
        const auto thread = static_cast<std::uint32_t>(detail::currentArenaThreadIndex());
        out.forEach(tracklets, at, [&](LayerID layer, std::uint32_t slot, const DipWindow& window) {
          const Index source = sources.element(layer, tracklets.target[at]) - sources.offsets[layer];
          continuations.add(thread, layer, (source * ends.slots[layer]) + slot, window);
        });
      });
      if (group > 0U) {
        for (auto at = layerGroups.groups[group - 1U]; at < layerGroups.groups[group]; ++at) {
          continuations.release(layerGroups.order[at]);
        }
      }
      for (auto at = layerGroups.groups[group]; at < layerGroups.groups[group + 1U]; ++at) {
        const LayerID layer = layerGroups.order[at];
        continuations.merge(layer, static_cast<Index>(sources.ranges[layer].size() * ends.slots[layer]), tracker->hostForEach());
      }
    }

    template <typename Staged>
    void filterStaged(const Staged& staged) const
    {
      const profile::Zone zone{Phase::kTrackletContinuations};
      auto& continuations = tracker->mScratch.trackletContinuations();
      for (auto at = layerGroups.groups[layerGroups.count - 1U]; at < layerGroups.groups[layerGroups.count]; ++at) {
        continuations.release(layerGroups.order[at]);
      }
      continuations.prepare(staged.size(), tracker->hostForEach());
      const auto layerSegments = [&](LayerID layer, const auto& body) { staged.forEachSegment(layerBoundaries[layer], layerBoundaries[layer + 1U], body); };
      for (std::uint32_t layer = 0U; layer < kLayerCount; ++layer) {
        layerSegments(static_cast<LayerID>(layer), [&](Index /*element*/, const auto& segment) { sortTrackletSegmentOnHost(segment.columns, segment.first, segment.first + segment.count); });
      }
      // A target's kept tracklets are final once the layers after it in depth
      // are swept.
      const auto out = windows();
      const auto segmentOf = [&](Index element) { return staged.segment(element); };
      const auto kept = [&](const auto& segment, Index at) { return continuations.kept(segment.raw + (at - segment.first)); };
      for (auto group = layerGroups.count; group-- > 0U;) {
        for (auto layerAt = layerGroups.groups[group]; layerAt < layerGroups.groups[group + 1U]; ++layerAt) {
          layerSegments(layerGroups.order[layerAt], [&](Index /*element*/, const auto& segment) {
            for (Index i = 0U; i < segment.count; ++i) {
              const Index at = segment.first + i;
              if (!ends.mayEnd[segment.columns.link[at]] && !out.continued(segment.columns, at, segmentOf, kept)) {
                continuations.drop(segment.raw + i);
              }
            }
          });
        }
      }
      staged.compact([&](Index /*element*/, const auto& /*tracklets*/, Index /*at*/, Index record) { return continuations.kept(record); });
      continuations.clearStorage();
    }
  };

  /// The triplet stage, its staged triplets kept only where they are on a
  /// triplet path of the iteration's minClusters: the bounds built from the staged triplets, then each chunk's
  /// compacted before the place. The others make no neighbour, as element or
  /// as predecessor (NeighbourStage.h), and in a low-pT pass they are most of
  /// the triplets.
  template <typename Stage>
  struct OnPathTriplets {
    Tracker* tracker = nullptr;
    const Stage* stage = nullptr;

    template <typename Emitter>
    void operator()(Index element, Emitter& emitter) const
    {
      (*stage)(element, emitter);
    }

    template <typename Staged>
    void filterStaged(const Staged& staged) const
    {
      const profile::Zone zone{Phase::kTripletPaths};
      auto& scratch = tracker->mScratch;
      auto& paths = scratch.tripletPaths();
      paths.build(tracker->parameters(), scratch.sources(), scratch.tracklets(), scratch.permutation(), [&](Index begin, Index end, const auto& body) { staged.forEach(begin, end, [&](Index element, const auto& triplets, Index at) { body(element, triplets.first[at], triplets.second[at]); }); }, tracker->hostForEach());
      staged.compact([&](Index /*element*/, const auto& triplets, Index at, Index /*raw*/) { return paths.onPath(triplets.first[at], triplets.second[at]); });
    }
  };

  /// The fit of the counted roads with iteration \a owner's settings into
  /// \a records, whose staging is that iteration's. An iteration with the
  /// beam constraint fits on the stage that also tests the beam line; the
  /// host alone makes it.
  [[nodiscard]] StageStatus fitRoads(const Frame& frame, std::uint32_t owner, Records& records);

  /// The slice's roads, fitted, into the selection.
  [[nodiscard]] StageStatus runRoads(const Frame& frame, IterationSummary& summary, std::uint32_t iteration)
  {
    const auto counted = countRoads();
    if (counted != StageStatus::kComplete) {
      return counted;
    }
    summary.roads += mRoads.roadCount();
    const auto fitted = fitRoads(frame, iteration, mRecords);
    if (fitted != StageStatus::kComplete) {
      return fitted;
    }
    const profile::Zone zone{Phase::kTrackSelectionAppend};
    return mTrackSelection.append(mRecords, spreadForEach());
  }

  /// The slice's roads numbered from the counts that came with the
  /// neighbours (`runNeighbours`, countRoads): `RoadCount::run`.
  [[nodiscard]] StageStatus countRoads();

  /// The slice's source map in the scratch, and the other inputs of its
  /// tracklet stage, from its plan and \a plan's widths, in mTrackletInputs.
  void beginTrackletSlice(const TimeframePlan<Det>& plan, const SlicePlan<Det>& slicePlan, const Frame::TimeSlice& owner)
  {
    mScratch.beginSlice(slicePlan.sources);
    mTrackletInputs = slicePlan.inputs(parameters(), plan.layerMaxWidthPS);
    mTrackletInputs.sources = &mScratch.sources();
    mTrackletInputs.gate.core = owner.core.data();
  }

  /// The triplet stage over the slice's sorted tracklets: the first-tracklet
  /// order, then generate/scan/place with \a plan's target bounds.
  [[nodiscard]] StageStatus runTriplets(const Frame& frame, const TimeframePlan<Det>& plan)
  {
    const profile::Zone zone{Phase::kTriplets};
    auto& permutation = mScratch.permutation();
    const auto& tracklets = mScratch.tracklets();
    auto& trackletPaths = mScratch.trackletPaths();
    {
      const profile::Zone pathsZone{Phase::kTrackletPaths};
      trackletPaths.build(parameters(), mScratch.sources(), tracklets, hostForEach());
    }
    const auto paths = trackletPaths.bounds();
    auto ordered = StageStatus::kComplete;
    {
      const profile::Zone permutationZone{Phase::kPermutation};
      ordered = permutation.build(parameters(), mScratch.sources(), tracklets, paths, hostForEach(), mChunkSize);
    }
    if (ordered != StageStatus::kComplete) {
      return ordered;
    }
    auto& triplets = mScratch.triplets();
    std::optional<profile::Zone> setup{std::in_place, Phase::kTripletSetup};
    triplets.prepare(permutation.size());
    const auto result = withShapeTest(parameters().shapeTest, [&](auto shape) {
      const TripletStage<Det, decltype(shape)::value> stage{parameters(), mScratch.sources(), frame, tracklets, plan.layerTargetBounds.data(), permutation.data(), paths};
      setup.reset();
      return mTripletStage.run(triplets, mChunkSize, OnPathTriplets<TripletStage<Det, decltype(shape)::value>>{this, &stage});
    });
    if (result == StageStatus::kComplete) {
      mTripletHighWater = std::max(mTripletHighWater, triplets.size());
      releasePlacedStaging(mTripletStage);
    }
    return result;
  }

  /// The neighbour stage over every triplet, pulling its predecessors from
  /// the triplets ending with its first tracklet.
  [[nodiscard]] StageStatus runNeighbours(const Frame& frame, const Frame::TimeSlice& owner, bool countRoads)
  {
    const profile::Zone zone{Phase::kNeighbours};
    auto& triplets = mScratch.triplets();
    auto& ending = mScratch.ending();
    auto indexed = StageStatus::kComplete;
    {
      const profile::Zone indexZone{Phase::kEndIndex};
      // One task per chunk or bucket of the index's two-level sort.
      indexed = ending.build(mScratch.tracklets().size(), triplets, forEachIn(1U), fitChunkCount());
    }
    if (indexed != StageStatus::kComplete) {
      return indexed;
    }
    const auto& tripletPaths = mScratch.tripletPaths();
    const auto paths = tripletPaths.bounds();
    auto& neighbours = mScratch.neighbours();
    std::optional<profile::Zone> setup{std::in_place, Phase::kNeighbourSetup};
    neighbours.prepare(triplets.size());
    // Layer by layer, each triplet's level final when it is generated, and
    // with \a countRoads the road counts with it (`RoadCounter`).
    RoadCounter counts;
    if (countRoads) {
      mRoads.prepare(hostForEach(), triplets.size());
      // A start-layer mask empties the core of the layers roads may not start on.
      const auto startLayers = parameters().roadStartLayers;
      if (startLayers != 0U) {
        mRoadCores = roadCores(std::span<const MeasurementRange, kLayerCount>{owner.core}, startLayers);
      }
      counts = mRoads.counter(parameters().linkSources, startLayers != 0U ? mRoadCores.data() : owner.core.data());
    }
    // Each layer's first triplet: its first permuted tracklet's (`TripletPaths::layerElements`).
    std::array<Index, kLayerCount + 1U> boundaries{};
    for (std::uint32_t layer = 0U; layer <= kLayerCount; ++layer) {
      boundaries[layer] = triplets.offsets()[tripletPaths.layerElements()[layer]];
    }
    const NeighbourStage<Det> stage{parameters(), frame, mScratch.tracklets(), triplets, ending, paths, triplets.view().level, counts};
    setup.reset();
    const auto result = mNeighbourStage.run(neighbours, mChunkSize, LayeredNeighbours{stage, boundaries});
    if (result == StageStatus::kComplete) {
      mNeighbourHighWater = std::max(mNeighbourHighWater, neighbours.size());
      releasePlacedStaging(mNeighbourStage);
    }
    return result;
  }

  /// \a stage's staging back to the pool once its output is placed, in the
  /// iteration's last slice: nothing reads it after. An earlier slice's stays
  /// for the next slice, which would only allocate it again.
  template <typename Stage>
  void releasePlacedStaging(Stage& stage) noexcept
  {
    if (mLastSlice) {
      stage.releaseStorage();
    }
  }

  /// body(i) for every i in [0, count) on the host threads, in chunks of the
  /// stages' size: the host algorithms' `forEach` (HostAlgorithms.h).
  [[nodiscard]] auto hostForEach() { return forEachIn(mChunkSize); }

  /// `hostForEach` in chunks of \a chunk elements.
  [[nodiscard]] auto forEachIn(Index chunk)
  {
    return [this, chunk](Index count, const auto& body) { mNeighbourStage.forEachElement(count, chunk, body); };
  }

  /// `kFitChunksPerThread` chunks per thread of the tracker's arena.
  [[nodiscard]] Index fitChunkCount() const { return kFitChunksPerThread * static_cast<Index>(std::max(mNeighbourStage.maxConcurrency(), 1)); }

  /// The chunk of a loop over \a elements fits -- the road
  /// fit, the refit, the follow's passes: about
  /// `kFitChunksPerThread` chunks per thread, so that the threads end
  /// together, and never above the stages' chunk. The output does not depend
  /// on the chunking (StageOutput.h).
  [[nodiscard]] Index fitChunk(Index elements) const
  {
    const auto chunks = fitChunkCount();
    return std::clamp<Index>((elements + chunks - 1U) / chunks, 1U, mChunkSize);
  }

  /// \a frame's rows' time boxes by layer, each layer's starts and ends
  /// sorted, and its sensors' area (`follow::LayerOccupancy`): the chance
  /// density the follow's last-row trim compares a row with.
  void buildOccupancy(const Frame& frame)
  {
    clearResizeBoundedVector(mOccupancyOffsets, static_cast<std::size_t>(Detector<Det>::nLayers) + 1U, mMemoryPool.get(), 0U);
    resizeBoundedVector(mOccupancyLower, frame.size(), mMemoryPool.get());
    resizeBoundedVector(mOccupancyUpper, frame.size(), mMemoryPool.get());
    follow::fillLayerOccupancy(frame, *mGeometry, std::span{mOccupancyOffsets}, std::span{mOccupancyLower}, std::span{mOccupancyUpper}, fitForEach());
    mOccupancyArea = follow::layerAreas(*mGeometry);
  }

  [[nodiscard]] follow::LayerOccupancy occupancy() const { return {.offsets = mOccupancyOffsets.data(), .lower = mOccupancyLower.data(), .upper = mOccupancyUpper.data(), .area = mOccupancyArea.data()}; }

  /// `hostForEach` in fit chunks (`fitChunk`).
  [[nodiscard]] auto fitForEach()
  {
    return [this](Index count, const auto& body) { mNeighbourStage.forEachElement(count, fitChunk(count), body); };
  }

  /// The chunk of a loop over \a elements that are cheap, as copies: the
  /// elements spread over `kFitChunksPerThread` chunks per thread, however
  /// many.
  [[nodiscard]] Index spreadChunk(Index elements) const
  {
    const auto chunks = fitChunkCount();
    return std::max<Index>((elements + chunks - 1U) / chunks, 1U);
  }

  /// `hostForEach` in spread chunks (`spreadChunk`).
  [[nodiscard]] auto spreadForEach()
  {
    return [this](Index count, const auto& body) { mNeighbourStage.forEachElement(count, spreadChunk(count), body); };
  }

  std::vector<SearchWindowParams> mWindowSettings;
  std::vector<IterationParameters<Det>> mIterations;
  std::uint32_t mIteration = 0U;
  bool mLastSlice = false; ///< the running slice is the timeframe's last (`releasePlacedStaging`)
  SeedingVertex mBeamLine;
  TrackletInputs<Det> mTrackletInputs;
  SliceObserver mSliceObserver;
  IterationObserver mIterationObserver;
  std::shared_ptr<const TrackSelectionModel> mTrackSelectionModel;
  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  Scratch mScratch;
  /// The one arena of the tracker's stages and loops, and of a vertexing
  /// pass's: TBB's workers
  /// stay with it from one loop to the next.
  detail::TaskArena mArena;
  CpuStage<TrackletT> mTrackletStage;
  CpuStage<TripletT> mTripletStage;
  CpuStage<NeighbourT> mNeighbourStage;
  CpuStage<TrackSelectionRecordOf<kMaxClusters>::template RecordT> mRecordStage;
  RoadCount mRoads;
  std::array<MeasurementRange, kLayerCount> mRoadCores{}; ///< the slice's core as the road counting reads it, with a start-layer mask
  Records mRecords;
  GlobalTrackSelection<kMaxClusters> mTrackSelection;
  TrackRefit<Det> mRefit;
  TrackStore<Det> mStore;
  OverlapPartners<Det> mPartners;
  TrackJoin<Det> mJoin;                             ///< the iteration's tracks joined to the earlier ones
  LooperTag<Det> mLooperTag;                        ///< the iteration's later pieces of loopers absorbed
  std::vector<std::uint32_t> mTouched;              ///< the earlier tracks the join or the looper tag changed
  InactiveRows<Det> mInactiveRows;                  ///< inactive layers' rows on the whole track's fit
  InactiveMatch<Det> mMatch;                        ///< inactive layers' rows matched after the last iteration
  BoundedVector<std::uint32_t> mInactiveCandidates; ///< its tracks: the iteration's and the joined earlier ones
  Follow<Det> mFollow;                              ///< the iteration's own tracks'
  Follow<Det> mFollowEarlier;                       ///< the earlier iterations' tracks', with followEarlier
  /// What the follow started from, one per selected record, and each kept
  /// track's record among them, for an iteration observer only.
  std::vector<BoundTrackState> mFollowStartInner;
  std::vector<BoundTrackState> mFollowStart;
  std::vector<std::uint8_t> mFollowStartCount;
  std::vector<std::uint32_t> mFollowKept;
  /// What the follow left, before the length cut, for an iteration observer only.
  std::vector<ClusterList<kMaxClusters>> mFollowEndClusters;
  std::vector<std::uint8_t> mFollowEndCount;
  std::vector<BoundTrackState> mFollowEndState;
  std::vector<PropagationStatus> mFollowEndStatus;
  /// What the follow proposed, before the cut after it, for an iteration observer only.
  std::vector<typename Follow<Det>::Proposal> mSelectedProposals;
  std::shared_ptr<const ClusterJudgeModels> mClusterJudgeModels;
  ClusterJudge<Det> mClusterJudge;
  bool mObserveFollowedInputs = false;
  bool mObserveTrimVersions = false;
  std::vector<std::vector<follow::TrimVersion<Det>>> mTrimVersions;
  std::vector<float> mFollowedInputs;
  SensorCells<Det> mSensorCells;
  // Every row's time box by layer, for the last-row trim's chance density (`buildOccupancy`).
  BoundedVector<std::uint32_t> mOccupancyOffsets;
  BoundedVector<std::uint32_t> mOccupancyLower;
  BoundedVector<std::uint32_t> mOccupancyUpper;
  std::array<Scalar, static_cast<std::size_t>(Detector<Det>::nLayers)> mOccupancyArea{};
  BoundedVector<std::uint8_t> mUsed;
  BoundedVector<std::uint8_t> mUsedBeforeTrackSelection; ///< the mask as the selection found it (`dropTracks`)
  BoundedVector<std::uint8_t> mFollowUsed;               ///< the mask as the follow found it, for the judge or an iteration observer
  BoundedVector<Index> mKeptTracks;                      ///< `dropTracks`' kept tracks
  TrackRefit<Det>::Tracks mDropScratch;                  ///< `dropTracks`' moved tracks
  BoundedVector<Index> mChangedTracks;                   ///< `TrackStore::recommitChanged`'s scratch
  BoundedVector<std::uint32_t> mPartnerCandidates;       ///< the iteration's earlier tracks changed, then its own: the overlap partners' candidates
  BoundedVector<PartnerClaim> mClaims;                   ///< the run's overlap partners, ordered by track
  const TrackingGeometry<Det>* mGeometry = nullptr;
  Propagator mPropagator;
  profile::Trace* mTrace = nullptr;
  bool mProfiling = false;
  CapacityEstimator mEstimator;
  std::uint32_t mRows = 0U;                                        ///< the timeframe's measurement rows
  std::array<std::uint32_t, CapacityEstimator::kSites> mGranted{}; ///< per stage, the staging granted per thread
  Index mChunkSize = 1U;
  static constexpr Index kFitChunksPerThread = 8U; ///< `fitChunk`
  std::uint32_t mTrackletHighWater = 0U;
  std::uint32_t mStagingHighWater = 0U;
  std::uint32_t mStagingPredictionMisses = 0U;
  std::uint32_t mTripletHighWater = 0U;
  std::uint32_t mNeighbourHighWater = 0U;
};

// What runs the stages is defined out of the class, so not inline: a unit that
// declares its layout's tracker `extern template` calls the instantiation of
// src/Tracker.cxx.in and does not compile the stages for the tracker again.

template <DetectorLayout Det>
auto Tracker<Det>::runIterations(const Frame& frame, const TimeframePlan<Det>& plan, const Checkpoint* from, std::uint32_t last) -> TimeframeResult
{
  plan.check(frame, mIterations);
  TimeframeResult result;
  profiled(result.profile, Phase::kRun, [&] { runTimeframe(frame, plan, result, from, last); });
  return result;
}

template <DetectorLayout Det>
auto Tracker<Det>::runPlannedSlice(std::uint32_t iteration, const Frame& frame, const TimeframePlan<Det>& plan, const SlicePlan<Det>& slicePlan, const Frame::TimeSlice& owner, const SeedingVertex& beamLine, std::span<const SeedingVertex> vertices, const VertexWindows& vertexWindows, bool countRoads) -> Result
{
  assert(iteration < mIterations.size() && mUsed.size() == frame.size());
  const profile::Zone zone{Phase::kSlices};
  mIteration = iteration;
  mLastSlice = owner.coreBlocks.end == frame.grid().geometry().blockCount();
  const StageStatus status = guardOutOfMemory([&] {
    auto result = StageStatus::kComplete;
    {
      const profile::Zone trackletZone{Phase::kTracklets};
      std::optional<profile::Zone> setup{std::in_place, Phase::kTrackletSetup};
      beginTrackletSlice(plan, slicePlan, owner);
      const auto& parameters = *mTrackletInputs.parameters;
      const auto ends = linkPathEnds(parameters);
      result = withTrackletVariant(parameters, [&](auto source, auto shape, auto discWindow, auto displaced) {
        const auto stage = trackletStage<decltype(source)::value, decltype(shape)::value, decltype(discWindow)::value, decltype(displaced)::value>(mTrackletInputs, frame, beamLine, vertices, vertexWindows);
        setup.reset();
        if (!ends.open) {
          return mTrackletStage.run(mScratch.tracklets(), mChunkSize, ContinuingTracklets<std::remove_cvref_t<decltype(stage)>>{this, &stage, &frame, &plan, ends});
        }
        return mTrackletStage.run(mScratch.tracklets(), mChunkSize, stage);
      });
      if (result == StageStatus::kComplete) {
        mStagingHighWater = std::max(mStagingHighWater, mTrackletStage.stagingCapacity());
        releasePlacedStaging(mTrackletStage);
      }
      if (result == StageStatus::kComplete && ends.open) {
        // Each source's tracklets in (link, lambda, target) order, which the
        // triplet stage searches; ContinuingTracklets sorts them staged.
        const profile::Zone sortZone{Phase::kTrackletSort};
        auto& tracklets = mScratch.tracklets();
        const auto view = tracklets.view();
        const auto offsets = tracklets.offsets();
        mTrackletStage.forEachElement(tracklets.elementCount(), mChunkSize, [&](Index element) { sortTrackletSegmentOnHost(view, offsets[element], offsets[element + 1U]); });
      }
    }
    if (result != StageStatus::kComplete) {
      return result;
    }
    const auto triplets = runTriplets(frame, plan);
    if (triplets != StageStatus::kComplete) {
      return triplets;
    }
    return runNeighbours(frame, owner, countRoads);
  });
  if (status == StageStatus::kComplete) {
    mTrackletHighWater = std::max(mTrackletHighWater, mScratch.tracklets().size());
  }
  const bool complete = status == StageStatus::kComplete;
  return {
    .status = status,
    .tracklets = complete ? &mScratch.tracklets() : nullptr,
    .triplets = complete ? &mScratch.triplets() : nullptr,
    .neighbours = complete ? &mScratch.neighbours() : nullptr,
  };
}

template <DetectorLayout Det>
auto Tracker<Det>::fitRoads(const Frame& frame, std::uint32_t owner, Records& records) -> StageStatus
{
  const auto roads = mRoads.roadCount();
  mIteration = owner;
  const auto& fitted = mIterations[owner];
  std::optional<profile::Zone> setup{std::in_place, Phase::kRoadFitSetup};
  records.prepare(roads);
  const auto result = withRoadFitVariant(fitted, [&]<bool BeamLine, bool LastStepAllowance, bool Size>(std::bool_constant<BeamLine>, std::bool_constant<LastStepAllowance>, std::bool_constant<Size>) {
    const RoadFitStage<Det, BeamLine, LastStepAllowance, Size> stage{fitted, frame, *mGeometry, mPropagator, mScratch.tracklets(), mScratch.triplets(), mRoads.walk(mScratch.triplets(), mScratch.neighbours())};
    setup.reset();
    return mRecordStage.run(records, fitChunk(roads), stage);
  });
  if (result == StageStatus::kComplete) {
    releasePlacedStaging(mRecordStage);
  }
  return result;
}

template <DetectorLayout Det>
auto Tracker<Det>::countRoads() -> StageStatus
{
  return guardOutOfMemory([&] {
    const profile::Zone zone{Phase::kRoadCount};
    return mRoads.run(hostForEach(), roadStartRule(parameters()), mScratch.tracklets(), mScratch.triplets(), mChunkSize);
  });
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRACKER_H_

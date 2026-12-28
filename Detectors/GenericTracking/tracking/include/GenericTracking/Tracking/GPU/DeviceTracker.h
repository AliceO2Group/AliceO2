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

/// \file DeviceTracker.h
/// \brief A timeframe's tracking on a device: every slice of every
///        iteration, each iteration's selection, refit and follow, and
///        the tracks.
///
/// A host interface without a vendor type, implemented once per backend
/// library and detector (GPU/cuda/DeviceTracker.cuh). It owns a
/// device arena, a stream, the iterations' parameters, the device copy of
/// the current timeframe with its plan and used mask, and the tracks. It
/// runs a TimeframePlan, the host tracker's own (SlicePlan.h), so both run
/// on the same numbers; `run` drives it alone, a comparison call by call.

#ifndef GTRK_TRACKING_GPU_DEVICETRACKER_H_
#define GTRK_TRACKING_GPU_DEVICETRACKER_H_

#ifdef GPUCA_GPUCODE_COMPILEKERNELS
#error "host-only header included in a kernel unit"
#endif

#include "GenericTracking/Base/Columns.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceStageOutput.h"
#include "GenericTracking/Tracking/GPU/DeviceTrackSelectionModel.h"
#include "GenericTracking/Tracking/InactiveMatch.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LooperTag.h"
#include "GenericTracking/Tracking/Neighbour.h"
#include "GenericTracking/Tracking/OverlapPartners.h"
#include "GenericTracking/Tracking/Profile.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/SeedingVertexStage.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/Triplet.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <vector>

namespace o2::gtrk
{

/// What a slice leaves on the device, downloaded for a comparison with the
/// host tracker's: its stages up to the roads, whose fit runs in batches
/// (the records: `DeviceIterationDownload`). The stage outputs are the host types, so the
/// existing comparisons apply.
template <DetectorLayout Det>
struct DeviceSliceDownload {
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;

  explicit DeviceSliceDownload(const std::shared_ptr<BoundedMemoryResource>& pool)
  {
    tracklets.setMemoryPool(pool);
    triplets.setMemoryPool(pool);
    neighbours.setMemoryPool(pool);
  }

  StageOutput<TrackletT> tracklets;
  StageOutput<TripletT> triplets; ///< with their final levels
  StageOutput<NeighbourT> neighbours;
  std::vector<std::uint32_t> chained;
  std::vector<std::uint32_t> successorAbove;
  std::vector<std::uint32_t> roads;
  std::vector<std::uint32_t> starts;
  std::vector<std::uint32_t> roadOffsets;
};

/// What an iteration leaves on the device, downloaded for a comparison: the
/// records of every slice's roads, in slice order;
/// the selection's order and choice, the follow's proposals, the
/// iteration's tracks and the used mask after it.
template <DetectorLayout Det>
struct DeviceIterationDownload {
 private:
  // Own the allocator until after the columns have been destroyed.
  std::shared_ptr<BoundedMemoryResource> mPool;

 public:
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using Records = BoundedColumns<TrackSelectionRecordOf<kMaxClusters>::template RecordT>;
  using Tracks = TrackRefit<Det>::Tracks;
  using Proposal = Follow<Det>::Proposal;

  explicit DeviceIterationDownload(const std::shared_ptr<BoundedMemoryResource>& pool) : mPool(pool)
  {
    records.setMemoryResource(mPool.get());
    tracks.setMemoryResource(mPool.get());
  }

  Records records;
  std::vector<std::uint32_t> ranked;   ///< the unique records, best first, as indices into `records`
  std::vector<std::uint32_t> selected; ///< the accepted ones, best first
  std::vector<Proposal> proposals;     ///< one per track after the follow's refit; none without the follow
  Tracks tracks;                       ///< the iteration's, refitted and extended
  std::vector<std::uint8_t> used;      ///< the mask after the iteration
};

/// The tracker on a device, for a detector. Its calls follow a lifecycle of
/// nested scopes:
///
///   attach            the device memory to work in, the tracker's only one
///                     until detach: nothing of an earlier block stays
///   configureRun      the run: parameters, geometry (with its link material), propagator
///   beginTimeframe    a timeframe: measurements, offsets, the plan, used mask
///   beginIteration    an iteration: its slices' roads fitted in batches that
///                     fill the device, the records kept as they come
///   runSlice          a slice of the plan, as many as the iteration has
///   endIteration      the last batch fitted, the iteration's records gathered
///                     and selected, the tracks refitted, extended and kept;
///                     the next may begin
///   finishPartners    after the last iteration, the tracks with overlap
///                     partners fitted with them
///   downloadTracks    every iteration's tracks so far
///   endTimeframe      the timeframe closed: the host frame and plan no
///                     longer read
///   detach            the queued work finished and the block let go: the
///                     run and the timeframe gone with it
///
/// The tracking device attaches and configures every timeframe: its block may
/// be another one each time (the GPU reconstruction's pool after the TPC).
///
/// A timeframe as the tracking device runs it, the seeding vertexer's pass first if
/// the run has one: `findTimeframeVertices`, then `trackTimeframe`.
///
/// A call out of order throws std::logic_error. A failure inside a call
/// closes what that call opened; a failed slice fails its iteration, whose
/// later slices are refused and whose endIteration returns the failure.
template <DetectorLayout Det>
class DeviceTracker
{
 public:
  /// What the last slice did.
  struct SliceReport {
    std::uint32_t trackletsMade = 0U; ///< before those on no path of minClusters were dropped
    std::uint32_t tracklets = 0U;
    std::uint32_t permutation = 0U; ///< first tracklets the triplet stage worked
    std::uint32_t triplets = 0U;
    std::uint32_t neighbours = 0U;
    std::uint32_t chained = 0U;
    std::uint32_t roads = 0U;
    std::uint32_t readbacks = 0U;
    bool stagingPredictionMissed = false; ///< by any of the stages
    /// The flat runs: the tracklet stage's
    /// where the backend runs it flat (its candidates past `cheap`), the
    /// triplet stage's (its window candidates over the first tracklets).
    std::uint32_t trackletSources = 0U; ///< the sources with a query the flat tracklet run listed
    FlatRunReport trackletRun;
    FlatRunReport tripletRun;
  };

  /// What the last iteration's end did: its road fit, its selection, refit
  /// and follow.
  struct IterationReport {
    std::uint32_t records = 0U;
    std::uint32_t duplicates = 0U;
    std::uint32_t mismatches = 0U; ///< duplicates that differ: must be none -- a record found by more than one slice is the same record in each
    std::uint32_t rounds = 0U;
    std::uint32_t tracks = 0U;
    std::uint32_t readbacks = 0U;       ///< of the road fit, the selection, the length cut, the join and the inactive rows
    std::uint32_t tracksJoined = 0U;    ///< pieces the join put onto an earlier track (TrackJoin.h)
    std::uint32_t looperPairs = 0U;     ///< the looper tag's pairs scored (LooperTag.h)
    std::uint32_t tracksAbsorbed = 0U;  ///< its later pieces absorbed
    std::uint32_t looperSwaps = 0U;     ///< its earlier tracks that took a new first piece
    std::uint32_t inactiveRows = 0U;    ///< tracks that took an inactive layer's row (InactiveRows.h)
    std::uint32_t overlapPartners = 0U; ///< overlap partners claimed (OverlapPartners.h)
    std::size_t arenaPeakBytes = 0U;    ///< the whole arena, both ends, at its largest from beginIteration to endIteration
  };
  using Tracks = TrackRefit<Det>::Tracks;

  DeviceTracker() = default;
  virtual ~DeviceTracker() = default;
  DeviceTracker(const DeviceTracker&) = delete;
  DeviceTracker& operator=(const DeviceTracker&) = delete;
  DeviceTracker(DeviceTracker&&) = delete;
  DeviceTracker& operator=(DeviceTracker&&) = delete;

  /// The model that scores each selection's records from the next iteration's
  /// end on, as the host's `Tracker::setTrackSelectionModel`; kept across attach
  /// and configureRun. Null, the quality order.
  virtual void setTrackSelectionModel(std::shared_ptr<DeviceTrackSelectionModel> model) = 0;
  /// The cluster judge of the tracks after each follow and of the inactive
  /// layers' rows (ClusterJudge.h), as the host's `Tracker::setClusterJudge`, from
  /// the next configureRun on; kept across attach and configureRun. Null, the
  /// follow's trim.
  virtual void setClusterJudge(std::shared_ptr<const DeviceClusterJudgeModels> models) = 0;

  /// Work in \a block: what the tracker held goes (detach), configureRun is
  /// due before the next timeframe.
  virtual void attach(DeviceBlock block) = 0;
  /// Finish the queued work, then close the run and every scope inside it and
  /// let go of the block: it may be reused once this returns.
  virtual void detach() noexcept = 0;

  /// Rebuild the run: every open scope closed, the arena reset, then every
  /// iteration's parameters and the geometry with its link material uploaded
  /// and the propagator kept. kOutOfMemory, and no run configured, if the
  /// arena refuses.
  [[nodiscard]] virtual StageStatus configureRun(std::span<const IterationParameters<Det>> iterations, const TrackingGeometry<Det>& geometry, const Propagator& propagator) = 0;

  /// Upload \a frame -- its measurement columns and grid offsets -- the
  /// device part of \a plan and a used mask with every row free, replacing
  /// the previous timeframe, its tracks and any open iteration. \a plan must
  /// be of \a frame and of the configured run, std::invalid_argument before
  /// anything changes otherwise; both must outlive the timeframe.
  [[nodiscard]] virtual StageStatus beginTimeframe(const TimeFrame<Det>& frame, const TimeframePlan<Det>& plan) = 0;

  /// The staging every staged stage starts its next run with (the flat runs
  /// have none); each then keeps what its runs needed. 2^20
  /// records by default.
  virtual void setStagingCapacity(std::uint32_t records) = 0;
  /// The flat runs' chunks held to \a pairs at most (0: the arena's free
  /// bytes decide): a test hook, so that chunks
  /// cut inside sources and first tracklets on a fixture; never a tracker's.
  virtual void setFlatChunkPairs(std::uint32_t pairs) = 0;
  /// The captured roads at which a batch's fit is due, the device's resident
  /// threads by default: a test hook, so that a fixture's slices are fitted
  /// in several batches; never a tracker's.
  virtual void setRoadBatch(std::uint32_t roads) = 0;

  /// Open iteration \a iteration of the configured ones; the previous
  /// iteration's records go.
  virtual void beginIteration(std::uint32_t iteration) = 0;

  /// Run slice \a slice of the open iteration's plan, tracklets to roads,
  /// as the host tracker runs it; the roads captured so far are fitted once
  /// they fill the device (setRoadBatch), the rest at endIteration. With \a download, the slice's outputs come
  /// down into it.
  [[nodiscard]] virtual StageStatus runSlice(std::uint32_t slice, DeviceSliceDownload<Det>* download) = 0;

  /// Close the open iteration: its last roads fitted, the records gathered
  /// and selected, the selected ones refitted and extended, the tracks kept for the timeframe and the
  /// used mask committed; with \a download brought down. The first failure
  /// of its slices or of its end, if any: a failed iteration leaves the used
  /// mask and the tracks as they were before it.
  [[nodiscard]] virtual StageStatus endIteration(DeviceIterationDownload<Det>* download) = 0;

  /// After the run's last iteration, every track with overlap partners
  /// fitted on its rows and partners and taking that fit, a track whose fit
  /// with them fails losing them (the host's `OverlapPartners::finish`).
  /// Not with an iteration open.
  [[nodiscard]] virtual StageStatus finishPartners() = 0;

  /// After `finishPartners`, the inactive layers' rows matched to the
  /// tracks (the host's `InactiveMatch::run`), their rows marked used. Not
  /// with an iteration open.
  [[nodiscard]] virtual StageStatus matchInactive() = 0;

  /// Every iteration's tracks so far, in iteration order, each iteration's
  /// best first, into \a tracks; not with an iteration open.
  virtual void downloadTracks(Tracks& tracks) = 0;

  /// Those tracks' overlap partners (OverlapPartners.h), as `finishPartners`
  /// left them: per track where its partners begin in \a partners, into
  /// \a offsets (one more than the tracks), each track's in path order; both
  /// empty without any. Not with an iteration open.
  virtual void downloadPartners(std::vector<std::uint32_t>& offsets, std::vector<OverlapPartner>& partners) = 0;

  /// The matches `matchInactive` made, by track, then along the track, into
  /// \a matched; empty without any. Not with an iteration open.
  virtual void downloadMatches(std::vector<TrackRow>& matched) = 0;
  /// The looper tag's legs of the timeframe (LooperTag.h), by track then row.
  virtual void downloadLooperLegs(std::vector<TrackRow>& legs) = 0;

  /// The seeding-vertex pass: iteration \a pass
  /// of the configured run -- the pass, configured after the tracking's --
  /// slice by slice as its plan has them, tracklets and triplets, then the
  /// seeding vertexer on them with \a settings for the frames the slice's core owns
  /// (`OwnedFrames`), \a beamSpot giving the vertices' transverse spread.
  /// The vertices, sorted by
  /// time and each frame's by z, and their contributors into \a result, as
  /// `SeedingVertexPass::find` gives them; its counts too, but no per-triplet
  /// claims and no beam estimate. Not with an
  /// iteration open; the used mask and the tracks stay as they are.
  [[nodiscard]] virtual StageStatus findVertices(std::uint32_t pass, const SeedingVertexerSettings& settings, const VertexConstraint& beamSpot, SeedingVertexerResult& result) = 0;

  /// Replace the open timeframe's plan with \a plan, of the same frame and
  /// the same run (std::invalid_argument before anything changes
  /// otherwise): its device part uploaded -- the slices, the vertex windows,
  /// the seeds -- the measurements, the used mask and the tracks kept. The
  /// tracking's plan with the seeding vertexer's list, after `findVertices`. Not with
  /// an iteration open; \a plan must outlive the timeframe.
  [[nodiscard]] virtual StageStatus replacePlan(const TimeframePlan<Det>& plan) = 0;

  /// Close the open timeframe, and any iteration in it: from here until the
  /// next beginTimeframe no call reads its host frame or plan. The stages
  /// keep the staging they learnt.
  virtual void endTimeframe() noexcept = 0;

  /// What a timeframe's calls did, each part on the host's clock.
  struct TimeframeReport {
    double uploadSeconds = 0.;     ///< the frame and its first plan (beginTimeframe)
    double vertexSeconds = 0.;     ///< the seeding vertexer's pass (findVertices)
    double planUploadSeconds = 0.; ///< the tracking's plan with the seeding vertexer's list (replacePlan)
    std::vector<double> iterationSeconds;
    std::vector<IterationReport> iterations;
    std::vector<std::vector<SliceReport>> slices; ///< per iteration, per slice run
    double downloadSeconds = 0.;
  };

  /// A timeframe's vertices: \a frame and \a plan -- the run's every
  /// iteration, the pass last, with an empty seeding-vertex list -- uploaded, then
  /// the pass, iteration \a pass, into \a result (findVertices). The
  /// timeframe stays open for trackTimeframe; \a frame and \a plan must
  /// outlive it.
  [[nodiscard]] StageStatus findTimeframeVertices(const TimeFrame<Det>& frame, const TimeframePlan<Det>& plan, std::uint32_t pass, const SeedingVertexerSettings& settings, const VertexConstraint& beamSpot, SeedingVertexerResult& result, TimeframeReport& report)
  {
    report = {};
    auto start = Clock::now();
    StageStatus status = beginTimeframe(frame, plan);
    report.uploadSeconds = profile::secondsSince(start);
    if (status != StageStatus::kComplete) {
      return status;
    }
    start = Clock::now();
    status = findVertices(pass, settings, beamSpot, result);
    report.vertexSeconds = profile::secondsSince(start);
    return status;
  }

  /// A timeframe's tracks: its iterations [0, \a iterations) as \a plan
  /// has them -- the run's tracking, the seeding-vertex pass after them not among
  /// them -- then the run's end (`finishPartners`, `matchInactive`), then
  /// every track into \a tracks. With \a replaced, \a plan
  /// -- the tracking's, with the seeding vertexer's list -- replaces the open
  /// timeframe's (findTimeframeVertices'); else \a frame and \a plan begin
  /// the timeframe. Stops at the first failure and returns it, as
  /// Tracker::run does; tracks the host cannot hold are kOutOfMemory. \a
  /// frame and \a plan must outlive the timeframe.
  [[nodiscard]] StageStatus trackTimeframe(const TimeFrame<Det>& frame, const TimeframePlan<Det>& plan, std::uint32_t iterations, bool replaced, Tracks& tracks, TimeframeReport& report)
  {
    if (!replaced) {
      report = {};
    }
    auto start = Clock::now();
    StageStatus status = replaced ? replacePlan(plan) : beginTimeframe(frame, plan);
    (replaced ? report.planUploadSeconds : report.uploadSeconds) = profile::secondsSince(start);
    for (std::uint32_t iteration = 0; iteration < iterations && status == StageStatus::kComplete; ++iteration) {
      start = Clock::now();
      beginIteration(iteration);
      report.slices.emplace_back();
      StageStatus slices = StageStatus::kComplete;
      for (std::uint32_t slice = 0; slice < plan.slices.size() && slices == StageStatus::kComplete; ++slice) {
        slices = runSlice(slice, nullptr);
        if (slices == StageStatus::kComplete) {
          report.slices.back().push_back(lastSlice());
        }
      }
      status = endIteration(nullptr);
      report.iterationSeconds.push_back(profile::secondsSince(start));
      report.iterations.push_back(lastIteration());
    }
    if (status == StageStatus::kComplete) {
      status = finishPartners();
    }
    if (status == StageStatus::kComplete) {
      status = matchInactive();
    }
    if (status != StageStatus::kComplete) {
      return status;
    }
    start = Clock::now();
    try {
      downloadTracks(tracks);
    } catch (const std::bad_alloc&) {
      return StageStatus::kOutOfMemory;
    }
    report.downloadSeconds = profile::secondsSince(start);
    return StageStatus::kComplete;
  }

  /// The configured run's iterations.
  [[nodiscard]] virtual std::uint32_t iterationCount() const = 0;
  [[nodiscard]] virtual const SliceReport& lastSlice() const = 0;
  [[nodiscard]] virtual const IterationReport& lastIteration() const = 0;
  /// The arena's size, what each end holds now, and the largest part of it
  /// used so far.
  [[nodiscard]] virtual std::size_t arenaBytes() const = 0;
  [[nodiscard]] virtual std::size_t arenaUsedBytes(ArenaEnd end) const = 0;
  [[nodiscard]] virtual std::size_t arenaPeakBytes() const = 0;

 private:
  using Clock = std::chrono::steady_clock;
};

} // namespace o2::gtrk

#endif // GTRK_TRACKING_GPU_DEVICETRACKER_H_

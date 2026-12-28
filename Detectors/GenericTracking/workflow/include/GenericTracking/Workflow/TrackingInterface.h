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

/// \file TrackingInterface.h
/// \brief One detector's tracking on a timeframe of measurements, for the
///        device that holds the run's conditions.
///
/// It owns what the tracking is made of: the geometry, the material's budgets
/// and scattering table, the tracking geometry, the tracker and the
/// seeding vertexer. It borrows the run's conditions (`TrackingConditions`): the
/// field, the measurement depths and the material LUT stay the enclosing
/// device's, which requests them; the interface makes no request of its own.
///
/// Per timeframe, in this order:
/// - `configureFor`: `configure` on the first timeframe and for a new shipped
///   beam line;
/// - `checkInput`: the columns, the grid offsets, the variances, the seeds;
/// - `vertices`: the input seeds, or the seeding vertexer's;
/// - `track`: plan and run;
/// - `endTimeframe`, through the guard `endTimeframeOnExit` taken at the
///   top: on success, on a failure, on an exception. It ends what began, and
///   the results are invalid after.
///
/// A timeframe that does not complete: out of memory (`memoryLimitGB`) is
/// dropped with `dropTFUponFailure`, the result then reported as dropped;
/// without it, and for every other status, the run fails.

#ifndef GTRK_WORKFLOW_TRACKINGINTERFACE_H_
#define GTRK_WORKFLOW_TRACKINGINTERFACE_H_

#include "GenericTracking/Base/FrameTiming.h"
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/ClusterJudge.h"
#include "GenericTracking/Tracking/GPU/DeviceTrackSelectionModel.h"
#include "GenericTracking/Tracking/GPU/DeviceTracker.h"
#include "GenericTracking/Tracking/LinkMaterialFill.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/SeedingVertexPass.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackSelectionInputs.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"
#include "GenericTracking/Tracking/Tracker.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Workflow/BeamLine.h"
#include "GenericTracking/Workflow/GeometryProvider.h"
#include "GenericTracking/Workflow/GridConfig.h"
#include "GenericTracking/Workflow/MaterialLUT.h"
#include "GenericTracking/Workflow/RecoParam.h"
#include "GenericTracking/GPU/DeviceBackend.h"
#include "GenericTracking/GPU/DeviceContext.h"

#include "DetectorsBase/MatLayerCylSet.h"

#include <fairlogger/Logger.h>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace o2::gtrk::workflow
{

/// Whether every one of \a columns has \a rows rows.
template <class Columns>
[[nodiscard]] bool measurementColumnsHaveSize(const Columns& columns, std::size_t rows)
{
  return columns.apply([rows](const auto&... column) { return ((column.size() == rows) && ...); });
}

/// Whether a measurement's variances can enter the fit: finite and positive,
/// the spatial block positive definite. A zero variance divides the update's
/// whitening and the U-D factorisation by zero, and nothing downstream
/// reports the NaN that makes.
[[nodiscard]] inline bool measurementVariancesValid(Scalar varLoc0, Scalar covLoc01, Scalar varLoc1) { return isFiniteOf(varLoc0) && isFiniteOf(covLoc01) && isFiniteOf(varLoc1) && varLoc0 > 0.F && varLoc1 > 0.F && covLoc01 * covLoc01 < varLoc0 * varLoc1; }

/// What the tracking borrows from the device that holds the run's conditions.
struct TrackingConditions {
  double bzKiloGauss = 0.;                            ///< the run's nominal field
  std::vector<double> depthsCM;                       ///< each layer's measurement depth; empty for 0 on every layer
  const o2::base::MatLayerCylSet* material = nullptr; ///< the run's material LUT (MaterialLUT.h)
};

/// The view of \a conditions (Conditions.h's, any detector's, with the
/// material LUT: `Conditions<Det, true>`), once in for the timeframe.
template <class Conditions>
  requires requires(const Conditions& conditions) { conditions.materialLut(); }
[[nodiscard]] TrackingConditions trackingConditions(const Conditions& conditions)
{
  return {.bzKiloGauss = nominalBzKiloGauss(), .depthsCM = conditions.measurementDepthsCM(), .material = conditions.materialLut()};
}

template <DetectorLayout Det>
class TrackingInterface
{
 public:
  using Material = o2::base::MatLayerCylSet;
  using Controller = Tracker<Det>;
  using SeedingVertexing = SeedingVertexPass<Det>;
  using Frame = TimeFrame<Det>;
  using TimeframeResult = Controller::TimeframeResult;
  using Device = DeviceTracker<Det>;

  /// \a withVertices: the native seeds (DataSpecs.h's `kExternalSeedingVertices`) are an input.
  explicit TrackingInterface(bool withVertices) : mWithVertices(withVertices) {}

  /// Where the tracking runs, \a device: on a GPU backend, the GPU -- its
  /// reconstruction and the device tracker's arena (DeviceContext) -- before
  /// any timeframe; nothing on the host.
  void initDevice(TrackingDevice device)
  {
    mDeviceOptions = std::move(device);
    if (mDeviceOptions.backend.empty()) {
      return;
    }
    const std::array<std::size_t, 1> arena{mDeviceOptions.arenaMB << 20U};
    mContext = std::make_unique<DeviceContext>(mDeviceOptions.backend, mDeviceOptions.device, arena);
    mBlock = mContext->block(0U);
    const auto& properties = mContext->backend().properties();
    LOGP(info, "the tracking on {} device {}: {} ({}), arena {} MB{}", mContext->backend().backend(), mDeviceOptions.device, properties.name, properties.architecture, mBlock.bytes >> 20U, mDeviceOptions.arenaMB == 0U ? " (the whole device)" : "");
  }

  /// The tracking on \a reconstruction's GPU, which its owner initialised
  /// (the GPU reconstruction workflow's): a borrowing context, and each
  /// timeframe's device memory from `useBlock`.
  void initDevice(o2::gpu::GPUReconstruction& reconstruction)
  {
    mContext = std::make_unique<DeviceContext>(reconstruction);
    mDeviceOptions = {.backend = std::string{mContext->backend().backend()}};
    const auto& properties = mContext->backend().properties();
    LOGP(info, "the tracking on {} inside the GPU reconstruction: {} ({}), in the pool's free memory after the TPC", mContext->backend().backend(), properties.name, properties.architecture);
  }

  /// The next timeframe's device memory, on a borrowed reconstruction: set
  /// before its vertices and tracking, valid until its end.
  void useBlock(DeviceBlock block) { mBlock = block; }

  /// The GPU's context; a GPU backend's only.
  [[nodiscard]] const DeviceContext& context() const { return *mContext; }

  /// The GPU released, the device tracker before its context: at the end
  /// of the processing, not at the process's exit.
  void releaseDevice() noexcept
  {
    mDevice.reset();
    mDeviceTrackSelectionModel.reset();
    mDeviceClusterJudgeModels.reset();
    mContext.reset();
  }

  /// The model \a onnx, an ONNX file's bytes, for the selections of the
  /// tracker that runs, the host's or the device's: of the one there is and of
  /// every one configured after. After initDevice.
  void loadTrackSelectionModel(std::span<const char> onnx)
  {
    if (mContext) {
      setDeviceTrackSelectionModel(loadDeviceTrackSelectionModel(onnx, kNTrackSelectionInputs<Det>, mContext->backend().backend(), mContext->device()));
    } else {
      setTrackSelectionModel(gtrk::loadTrackSelectionModel(onnx, kNTrackSelectionInputs<Det>));
    }
  }
  /// One of the cluster judge's models, an ONNX file's bytes \a onnx, for the
  /// next `loadClusterJudge`.
  void setClusterJudgeFile(ClusterJudgeRole role, std::span<const char> onnx)
  {
    mClusterJudgeFiles[static_cast<std::size_t>(role)].assign(onnx.begin(), onnx.end());
    mClusterJudgeFilesNew = true;
  }
  /// The judge's models of the files set, for the tracker there is and every one
  /// configured after; nothing where none is new. After initDevice.
  void loadClusterJudge()
  {
    if (!mClusterJudgeFilesNew) {
      return;
    }
    if (mContext) {
      setDeviceClusterJudge(loadDeviceClusterJudgeModels(mClusterJudgeFiles, kNClusterJudgeInputs<Det>, kNJudgedTrackInputs<Det>, Detector<Det>::inactiveLayers != 0U, mContext->backend().backend(), mContext->device()));
    } else {
      loadHostClusterJudge();
    }
    mClusterJudgeFilesNew = false;
  }
  /// The files' models for the host tracker, whichever tracker runs: a device
  /// run's reference.
  void loadHostClusterJudge()
  {
    mClusterJudgeModels = loadClusterJudgeModels(mClusterJudgeFiles, kNClusterJudgeInputs<Det>, kNJudgedTrackInputs<Det>, Detector<Det>::inactiveLayers != 0U);
    if (mTracker) {
      mTracker->setClusterJudge(mClusterJudgeModels);
    }
  }
  /// The device tracker's (`DeviceTracker::setClusterJudge`).
  void setDeviceClusterJudge(std::shared_ptr<const DeviceClusterJudgeModels> models)
  {
    mDeviceClusterJudgeModels = std::move(models);
    if (mDevice) {
      mDevice->setClusterJudge(mDeviceClusterJudgeModels);
    }
  }
  /// The host tracker's model (`Tracker::setTrackSelectionModel`), and the device
  /// tracker's (`DeviceTracker::setTrackSelectionModel`), as above.
  void setTrackSelectionModel(std::shared_ptr<const TrackSelectionModel> model)
  {
    mTrackSelectionModel = std::move(model);
    if (mTracker) {
      mTracker->setTrackSelectionModel(mTrackSelectionModel);
    }
  }
  void setDeviceTrackSelectionModel(std::shared_ptr<DeviceTrackSelectionModel> model)
  {
    mDeviceTrackSelectionModel = std::move(model);
    if (mDevice) {
      mDevice->setTrackSelectionModel(mDeviceTrackSelectionModel);
    }
  }

  [[nodiscard]] bool configured() const { return mTracker != nullptr; }

  /// `configure` from \a conditions (Conditions.h's, with the material LUT)
  /// if the trackers are not built for \a shipped: on the first timeframe,
  /// and for a new beam line. Whether it did.
  template <class Conditions>
  bool configureFor(const Conditions& conditions, const MeasurementGeometry<Det>& shipped)
  {
    if (mTracker && shipped.beamLine == mBeamLine) {
      return false;
    }
    configure(trackingConditions(conditions), shipped);
    return true;
  }

  /// Place the geometry before deriving a standalone grid from its layer
  /// envelopes. A workflow can leave this to configure, using its shipped grid.
  void initGeometry(std::span<const double> depthsCM)
  {
    if (!mGeometry) {
      mGeometry = makeGeometry<Det>(depthsCM);
    }
  }

  /// On the first call the geometry, the material's budgets and scattering
  /// table and the tracking geometry, from \a conditions; on every call the
  /// trackers, for \a shipped's beam line and grid.
  void configure(const TrackingConditions& conditions, const MeasurementGeometry<Det>& shipped)
  {
    const auto& param = recoParam<Det>();
    LOGP(info, "the field: nominal Bz {} kG, from the run's GRPMagField", conditions.bzKiloGauss);
    mBzKiloGauss = conditions.bzKiloGauss;
    const bool first = mMaterial == nullptr;
    initGeometry(conditions.depthsCM);
    // The beam line and the grid the measurements are relative to, the producer's.
    mBeamLine = shipped.beamLine;
    // None until the new one is complete: a failure leaves nothing configured.
    mTracker.reset();
    LOGP(info, "the beam line, the trackers' constraint: {}", describe(mBeamLine));
    mGrid.emplace(shipped.grid);
    mFrames.clear();
    for (std::uint32_t layer = 0; layer < GridGeometry<Det>::kLayerCount; ++layer) {
      mFrames.push_back(shipped.grid.frames(static_cast<LayerID>(layer)));
    }
    if (first) {
      configureMaterial(conditions.material);
    }
    const auto beamSpot = beamSpotConstraint(mBeamLine, param);
    const auto chunkSize = static_cast<Controller::Index>(kHostChunkSize);
    // The tracker takes each iteration's configured source.
    std::vector<IterationSettings> settings;
    for (std::uint32_t iteration = 0; iteration < iterationCount(param); ++iteration) {
      settings.push_back(iterationSettings(param, iteration));
      if (settings.back().vertexSource == VertexSource::kSeedingVertices && !mWithVertices && !param.seedingVertexer) {
        LOGP(fatal, "iteration {} seeds from the seeding vertices (GTRKReco<DET>.iterationVertexSource), and this device has none: an input of seeds or GTRKReco<DET>.seedingVertexer", iteration);
        return;
      }
    }
    // GTRKReco<DET>.seedingVertexer: the seeding vertexer's list, in place of an input one.
    if (param.seedingVertexer && mWithVertices) {
      LOGP(fatal, "GTRKReco<DET>.seedingVertexer finds the seeding vertices, and an input supplies one: take one or the other");
      return;
    }
    mSeedingVertexing.reset();
    // The road fit and the refit: the sensors, the material LUT, the field.
    if (!mTracking) {
      mTracking = std::make_unique<TrackingGeometry<Det>>(*mGeometry);
    }
    configureLinkMaterial(param, beamSpot);
    // One pool for the seeding vertexer and the tracker: memoryLimitGB bounds what
    // both hold at once (the seeding vertexer's pass stays while the tracking runs).
    mPool = trackerMemoryPool(param);
    if (param.seedingVertexer) {
      mSeedingVertexing = std::make_unique<SeedingVertexing>(seedingVertexPassSettings(param), seedingVertexerSettings(param), beamSpot, mTracking->material(), mPool, chunkSize, std::max(param.threads, 0));
      LOGP(info, "the seeding vertexer: a pass at {} GeV on layers 0-2, window {} um, claim {} um, at least {} contributors", param.seedingVertexerMinPtGeV, param.seedingVertexerWindowUM, param.seedingVertexerClaimUM, param.seedingVertexerMinContributors);
    }
    mTrackerSource = iterationSettings(param, 0).vertexSource;
    mTrackerLabel = sourceLabel(settings);
    auto tracker = std::make_unique<Controller>(settings, beamSpot, mTracking->material(), mPool, chunkSize, std::max(param.threads, 0));
    if (param.memoryLimitGB > 0.) {
      LOGP(info, "the tracker's memory, its seeding vertexer's included, limited to {:.3f} GB (GTRKReco<DET>.memoryLimitGB)", param.memoryLimitGB);
    }
    tracker->setTrackModel(*mTracking, propagator());
    if (!param.mlTrackSelectionModel.empty() && !mTrackSelectionModel && !mDeviceTrackSelectionModel) {
      LOGP(fatal, "GTRKReco<DET>.mlTrackSelectionModel is {}, and this device loaded none", param.mlTrackSelectionModel);
      return;
    }
    tracker->setTrackSelectionModel(mTrackSelectionModel);
    if (!param.mlClusterJudge.empty() && !mClusterJudgeModels && !mDeviceClusterJudgeModels) {
      LOGP(fatal, "GTRKReco<DET>.mlClusterJudge is {}, and this device loaded no models", param.mlClusterJudge);
      return;
    }
    tracker->setClusterJudge(mClusterJudgeModels);
    if (mContext) {
      configureDevice(*tracker, settings);
    }
    mTracker = std::move(tracker);
  }

  /// The input's checks: every column \a columns as long as the others, the
  /// grid's prefix \a offsets over its \a bucketCount buckets ending at the
  /// row count, every measurement's variances fit for the fit, \a seeds
  /// time-sorted with finite z. Nullptr if it may be tracked, else why not.
  template <class Columns>
  [[nodiscard]] static const char* checkInput(const Columns& columns, std::span<const std::uint32_t> offsets, std::uint32_t bucketCount, std::span<const SeedingVertex> seeds)
  {
    if (!std::ranges::is_sorted(seeds, {}, &SeedingVertex::timePS) || !std::ranges::all_of(seeds, [](const SeedingVertex& seed) { return std::isfinite(seed.z); })) {
      return "seeding vertices are not time-sorted or finite";
    }
    const auto n = columns.loc0.size();
    const bool validOffsets = n <= std::numeric_limits<std::uint32_t>::max() && offsets.size() == bucketCount + 1U && offsets.front() == 0U && offsets.back() == n && std::ranges::is_sorted(offsets);
    if (!measurementColumnsHaveSize(columns, n) || !validOffsets) {
      return "measurement column lengths or grid offsets are invalid";
    }
    for (std::uint32_t row = 0; row < n; ++row) {
      if (!measurementVariancesValid(columns.varLoc0[row], columns.covLoc01[row], columns.varLoc1[row])) {
        return "a measurement has a variance the fit cannot take: not finite, not positive, or a singular spatial block";
      }
    }
    return nullptr;
  }

  /// The timeframe's seeding-vertex list: \a input, or the seeding vertexer's on \a frame,
  /// whose bounds are \a bounds (the producer's), which keeps its triplets'
  /// claims with \a keepClaims. Valid until endTimeframe, as \a frame must be: a
  /// device keeps it for the tracking.
  struct Vertices {
    std::span<const SeedingVertex> seeds;
    const SeedingVertexerResult* found = nullptr;   ///< the seeding vertexer's list and contributors, host or device; none without it
    const SeedingVertexing::Result* pass = nullptr; ///< the seeding vertexer's on the host, with its claims; none without it or on a GPU
    double seconds = 0.;
    double planSeconds = 0.; ///< the initial device plan, before upload and vertex finding
    bool dropped = false;    ///< out of memory, dropped (dropTFUponFailure): no tracking
  };
  [[nodiscard]] Vertices vertices(const Frame& frame, const HaloBounds<Det>& bounds, std::span<const SeedingVertex> input, bool keepClaims)
  {
    if (!mSeedingVertexing) {
      return {.seeds = input};
    }
    const auto& param = recoParam<Det>();
    const auto start = std::chrono::steady_clock::now();
    mVertexFrame = &frame;
    if (mDevice) {
      // The run's every iteration, the pass last, with an empty list.
      mDevicePlan = planTimeframe<Det>(frame, bounds, mDeviceIterations, mDeviceWindows, mTracker->beamLine(), {}, frame.grid().geometry().blocksPerSlice(param.sliceWidthPS));
      const double planSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      if (!beginDeviceTimeframe()) {
        return {.seeds = {}, .seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), .planSeconds = planSeconds, .dropped = true};
      }
      const auto status = mDevice->findTimeframeVertices(frame, mDevicePlan, static_cast<std::uint32_t>(mDeviceIterations.size() - 1U), mSeedingVertexing->settings(), beamSpotConstraint(mBeamLine, param), mDeviceFound, mDeviceReport);
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      if (status != StageStatus::kComplete) {
        return {.seeds = {}, .seconds = seconds, .planSeconds = planSeconds, .dropped = dropOrFail(status, "the seeding-vertex pass")};
      }
      return {.seeds = mDeviceFound.vertices, .found = &mDeviceFound, .seconds = seconds, .planSeconds = planSeconds};
    }
    mPass.emplace(mSeedingVertexing->find(frame, bounds, frame.grid().geometry().blocksPerSlice(param.sliceWidthPS), keepClaims));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (mPass->status != StageStatus::kComplete) {
      return {.seeds = {}, .pass = &*mPass, .seconds = seconds, .dropped = dropOrFail(mPass->status, "the seeding-vertex pass")};
    }
    return {.seeds = mPass->found.vertices, .found = &mPass->found, .pass = &*mPass, .seconds = seconds};
  }

  /// The tracker's run on \a frame, whose bounds are \a bounds, from \a seeds.
  /// Valid until endTimeframe.
  struct Tracked {
    TimeframeResult result;
    double seconds = 0.;
    double planSeconds = 0.; ///< included in seconds: the tracking plan, before the run
    bool dropped = false;    ///< out of memory, dropped (dropTFUponFailure): no tracks
  };
  [[nodiscard]] Tracked track(const Frame& frame, const HaloBounds<Det>& bounds, std::span<const SeedingVertex> seeds)
  {
    const auto& param = recoParam<Det>();
    const auto blocksPerSlice = frame.grid().geometry().blocksPerSlice(param.sliceWidthPS);
    const auto start = std::chrono::steady_clock::now();
    if (mDevice) {
      return trackOnDevice(frame, bounds, seeds, blocksPerSlice, start);
    }
    mTracked = true;
    const auto plan = mTracker->planTimeframe(frame, bounds, seeds, blocksPerSlice);
    const double planSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Tracked tracked{.result = mTracker->run(frame, plan), .planSeconds = planSeconds};
    tracked.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (tracked.result.status != StageStatus::kComplete) {
      tracked.dropped = dropOrFail(tracked.result.status, "the tracking");
    }
    return tracked;
  }

  /// The end of the timeframe: what began, the seeding vertexer's and the tracker's
  /// storage, back to the pool, the staging learnt. Its results are invalid
  /// after.
  void endTimeframe() noexcept
  {
    mLastArenaPeak = 0U;
    if (mDeviceTimeframe) {
      mDevice->endTimeframe();
      mLastArenaPeak = mDevice->arenaPeakBytes();
      mDevice->detach();
      mDeviceTracks.setMemoryResource(mDevicePool.get());
      mDeviceStore.clearStorage();
      mDevicePlan = {};
      mDeviceTrackingPlan = {};
      mDeviceFound = {};
      mDeviceTimeframe = false;
      mVertexFrame = nullptr;
    }
    if (mTracked) {
      mTracker->endTimeframe();
      mTracked = false;
    }
    if (mVertexFrame != nullptr && !mDevice) {
      mSeedingVertexing->endTimeframe();
    }
    mVertexFrame = nullptr;
    mPass.reset();
  }

  /// Calls endTimeframe when it goes out of scope.
  class TimeframeGuard
  {
   public:
    explicit TimeframeGuard(TrackingInterface& tracking) : mTracking(&tracking) {}
    TimeframeGuard(const TimeframeGuard&) = delete;
    TimeframeGuard& operator=(const TimeframeGuard&) = delete;
    TimeframeGuard(TimeframeGuard&&) = delete;
    TimeframeGuard& operator=(TimeframeGuard&&) = delete;
    ~TimeframeGuard() { mTracking->endTimeframe(); }

   private:
    TrackingInterface* mTracking;
  };

  /// The guard of one timeframe, taken at its top.
  [[nodiscard]] TimeframeGuard endTimeframeOnExit() { return TimeframeGuard{*this}; }

  /// The timeframes dropped so far (dropTFUponFailure).
  [[nodiscard]] std::uint32_t droppedTimeframes() const { return mDropped; }

  [[nodiscard]] const std::shared_ptr<BoundedMemoryResource>& pool() const { return mPool; }
  [[nodiscard]] SeedingVertexing* vertexing() { return mSeedingVertexing.get(); }
  [[nodiscard]] const Device::TimeframeReport& deviceReport() const { return mDeviceReport; }
  [[nodiscard]] const DeviceProperties& deviceProperties() const { return mContext->backend().properties(); }
  [[nodiscard]] std::size_t deviceArenaPeakBytes() const { return mDevice->arenaPeakBytes(); }
  /// The device arena's peak in the last timeframe that ended, 0 before one.
  [[nodiscard]] std::size_t lastArenaPeakBytes() const { return mLastArenaPeak; }

  [[nodiscard]] Controller& tracker() { return *mTracker; }
  [[nodiscard]] const Controller& tracker() const { return *mTracker; }
  [[nodiscard]] const Geometry<Det>& geometry() const { return *mGeometry; }
  [[nodiscard]] const TrackingGeometry<Det>& tracking() const { return *mTracking; }
  [[nodiscard]] const Material& material() const { return *mMaterial; }
  [[nodiscard]] const LinkMaterial<Det>& linkMaterial() const { return mTracking->material(); }
  [[nodiscard]] const BeamLine& beamLine() const { return mBeamLine; }
  [[nodiscard]] const GridGeometry<Det>& grid() const
  {
    if (!mGrid) {
      throw std::logic_error("GenericTracking: the grid is asked for before the producer shipped it");
    }
    return *mGrid;
  }
  [[nodiscard]] const std::vector<FrameTiming>& frames() const { return mFrames; }
  /// The tracker's first iteration's source, and its sources as the log lines name them.
  [[nodiscard]] VertexSource trackerSource() const { return mTrackerSource; }
  [[nodiscard]] const std::string& trackerLabel() const { return mTrackerLabel; }
  /// The track model's propagator: the run's field, the charged pion's mass.
  [[nodiscard]] Propagator propagator() const { return {.bzKiloGauss = static_cast<Scalar>(mBzKiloGauss)}; }

 private:
  /// The material LUT, once per run.
  void configureMaterial(const Material* material)
  {
    mMaterial = material;
    if (mMaterial == nullptr) {
      LOGP(fatal, "no material LUT from the CCDB ({})", materialLutPath<Det>());
    }
  }

  /// The seeding's, the follow's and the fits' material (LinkMaterial.h) from
  /// the LUT and the placed layers, over the vertices' z every iteration and
  /// the seeding vertexer reach about \a beamSpot: on every beam line.
  void configureLinkMaterial(const RecoSettings& param, const VertexConstraint& beamSpot)
  {
    const auto filling = std::chrono::steady_clock::now();
    const auto vertexZ = fillRunLinkMaterial<Det>(mTracking->material(), param, beamSpot, *mMaterial);
    LOGP(info, "the link material: {} layers, {} links, vertices at z {:.2f} .. {:.2f} cm, {:.1f} MB, filled in {:.2f} s", LinkMaterial<Det>::kLayers, LinkMaterial<Det>::kLinks, vertexZ.low, vertexZ.high, sizeof(LinkMaterial<Det>) / 1e6, std::chrono::duration<double>(std::chrono::steady_clock::now() - filling).count());
    const auto bands = detail::lutBands<Det>(*mMaterial);
    LOGP(info, "its layers' bands in the LUT's cells:\n{}", describeBands(bands, Detector<Det>::nBarrelLayers));
  }

  /// The device tracker, made once, and the run it is configured with every
  /// timeframe (beginDeviceTimeframe): the host tracker's iterations, \a
  /// settings their windows, with the pass last if the seeding vertexer runs. On
  /// the first timeframe and on every new beam line.
  void configureDevice(const Controller& tracker, const std::vector<IterationSettings>& settings)
  {
    if (!mDevice) {
      mDevice = mContext->backend().makeTracker<Det>(DeviceBlock{});
      mDevicePool = trackerMemoryPool(recoParam<Det>());
      mDeviceTracks.setMemoryResource(mDevicePool.get());
      mDeviceStore.setMemoryPool(mDevicePool);
      mDevice->setTrackSelectionModel(mDeviceTrackSelectionModel);
      mDevice->setClusterJudge(mDeviceClusterJudgeModels);
    }
    mDeviceIterations.clear();
    mDeviceWindows.clear();
    for (std::uint32_t iteration = 0; iteration < tracker.iterationCount(); ++iteration) {
      mDeviceIterations.push_back(tracker.iteration(iteration));
      mDeviceWindows.push_back(settings[iteration].windows);
    }
    if (mSeedingVertexing) {
      mDeviceIterations.push_back(mSeedingVertexing->passParameters());
      mDeviceWindows.push_back(seedingVertexPassSettings(recoParam<Det>()).windows);
    }
  }

  /// The timeframe's device work begun, once per timeframe: the block
  /// attached and the run configured on it. False if the timeframe is dropped:
  /// the block does not hold the run (dropTFUponFailure).
  [[nodiscard]] bool beginDeviceTimeframe()
  {
    if (mDeviceTimeframe) {
      return true;
    }
    mDeviceTimeframe = true; // endTimeframe detaches
    mDevice->attach(mBlock);
    const auto status = mDevice->configureRun(mDeviceIterations, *mTracking, propagator());
    return status == StageStatus::kComplete || !dropOrFail(status, "the run's data on the device");
  }

  /// The tracking on the device: with the seeding vertexer, the tracking's plan
  /// with its list replacing the timeframe's; else the timeframe begun with
  /// the tracking's plan from \a seeds.
  [[nodiscard]] Tracked trackOnDevice(const Frame& frame, const HaloBounds<Det>& bounds, std::span<const SeedingVertex> seeds, std::int32_t blocksPerSlice, std::chrono::steady_clock::time_point start)
  {
    const bool replaced = mVertexFrame != nullptr;
    if (replaced && mVertexFrame != &frame) {
      throw std::invalid_argument("the tracking on another frame than the seeding vertexer's, which the device holds");
    }
    const std::uint32_t iterations = mTracker->iterationCount();
    // After the device's seeding vertexer, its plan of this frame with the vertices.
    if (replaced) {
      mDeviceTrackingPlan = planWithVertices<Det>(mDevicePlan, mDeviceWindows, seeds);
    } else {
      mDeviceTrackingPlan = mSeedingVertexing != nullptr ? planTimeframe<Det>(frame, bounds, mDeviceIterations, mDeviceWindows, mTracker->beamLine(), seeds, blocksPerSlice) : mTracker->planTimeframe(frame, bounds, seeds, blocksPerSlice);
    }
    Tracked tracked;
    tracked.planSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (!beginDeviceTimeframe()) {
      tracked.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      tracked.dropped = true;
      return tracked;
    }
    tracked.result.status = mDevice->trackTimeframe(frame, mDeviceTrackingPlan, iterations, replaced, mDeviceTracks, mDeviceReport);
    if (tracked.result.status == StageStatus::kComplete) {
      // The device's tracks, downloaded with their rows inline, and their
      // overlap partners, committed here.
      mDeviceStore.clear();
      const auto serial = [](std::uint32_t n, const auto& body) {
        for (std::uint32_t i = 0; i < n; ++i) {
          body(i);
        }
      };
      mDevice->downloadPartners(mDevicePartnerOffsets, mDevicePartners);
      tracked.result.status = mDevicePartnerOffsets.empty() ? mDeviceStore.commit(serial, 1024U, std::as_const(mDeviceTracks)) : mDeviceStore.commit(serial, 1024U, std::as_const(mDeviceTracks), std::span<const std::uint32_t>{mDevicePartnerOffsets}, std::span<const OverlapPartner>{mDevicePartners});
      // Their inactive layers' matches after their references.
      mDevice->downloadMatches(mDeviceMatches);
      tracked.result.matches = static_cast<std::uint32_t>(mDeviceMatches.size());
      if (tracked.result.status == StageStatus::kComplete && !mDeviceMatches.empty()) {
        tracked.result.status = mDeviceStore.recommitMatched(serial, 1024U, std::span<const TrackRow>{mDeviceMatches});
      }
      // The looper tag's legs after them (LooperTag.h).
      mDevice->downloadLooperLegs(mDeviceLegs);
      if (tracked.result.status == StageStatus::kComplete && !mDeviceLegs.empty()) {
        tracked.result.status = mDeviceStore.recommitMatched(serial, 1024U, std::span<const TrackRow>{mDeviceLegs}, ReferenceRole::kLooperLeg);
      }
      tracked.result.store = &mDeviceStore;
    }
    tracked.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (tracked.result.status != StageStatus::kComplete) {
      tracked.dropped = dropOrFail(tracked.result.status, "the tracking");
    }
    return tracked;
  }

  /// A timeframe whose \a what ended with \a status: dropped, if it ran out
  /// of memory and dropTFUponFailure is on; else the run fails.
  bool dropOrFail(StageStatus status, const char* what)
  {
    if (status == StageStatus::kOutOfMemory && recoParam<Det>().dropTFUponFailure) {
      ++mDropped;
      LOGP(error, "{} ran out of memory (GTRKReco<DET>.memoryLimitGB, or the device's --gtrk-gpu-arena-mb): the timeframe dropped, {} so far (GTRKReco<DET>.dropTFUponFailure)", what, mDropped);
      return true;
    }
    LOGP(fatal, "{} failed with status {}", what, static_cast<std::int32_t>(status));
    return false;
  }

  bool mWithVertices = false;
  double mBzKiloGauss = 0.;
  std::unique_ptr<const Geometry<Det>> mGeometry;
  const Material* mMaterial = nullptr; ///< the condition's (MaterialLUT.h)
  std::unique_ptr<TrackingGeometry<Det>> mTracking;
  /// The LUT the tracking geometry's material tables were filled from.
  BeamLine mBeamLine;                                              ///< the producer's, the trackers were built for
  std::optional<GridGeometry<Det>> mGrid;                          ///< the grid's layout, the producer's (MeasurementGeometry)
  std::vector<FrameTiming> mFrames;                                ///< each layer's readout frames, the grid's
  ClusterJudgeFiles mClusterJudgeFiles;                            ///< as delivered
  bool mClusterJudgeFilesNew = false;                              ///< since the last `loadClusterJudge`
  std::shared_ptr<const ClusterJudgeModels> mClusterJudgeModels;   ///< the host tracker's; null, the follow's trim
  std::shared_ptr<const TrackSelectionModel> mTrackSelectionModel; ///< the host tracker's; null, the quality order
  std::shared_ptr<BoundedMemoryResource> mPool;
  std::unique_ptr<Controller> mTracker;                ///< each iteration from its configured source (GTRKReco<DET>.iterationVertexSource)
  std::unique_ptr<SeedingVertexing> mSeedingVertexing; ///< the seeding vertexer before the tracking (GTRKReco<DET>.seedingVertexer); none without
  std::optional<typename SeedingVertexing::Result> mPass;
  VertexSource mTrackerSource = VertexSource::kBeamLine;
  std::string mTrackerLabel;
  TrackingDevice mDeviceOptions;
  std::unique_ptr<DeviceContext> mContext;                                   ///< the GPU, on a GPU backend: its reconstruction, the arena's block and the runtime
  DeviceBlock mBlock;                                                        ///< the device memory each timeframe attaches
  std::shared_ptr<DeviceTrackSelectionModel> mDeviceTrackSelectionModel;     ///< the device tracker's, in memory of the context's device; null, the quality order
  std::shared_ptr<const DeviceClusterJudgeModels> mDeviceClusterJudgeModels; ///< likewise; null, the follow's trim
  std::unique_ptr<Device> mDevice;                                           ///< the device tracker, on the context; released before it
  std::vector<IterationParameters<Det>> mDeviceIterations;                   ///< as configured on the device: the host tracker's, then the pass
  std::vector<SearchWindowParams> mDeviceWindows;                            ///< the same iterations' windows
  /// The timeframe's, which the device reads until endTimeframe: the plan
  /// of the seeding vertexer's pass, the tracking's plan, the seeding vertexer's list, the
  /// tracks downloaded into the pool, the calls' report.
  TimeframePlan<Det> mDevicePlan;
  TimeframePlan<Det> mDeviceTrackingPlan;
  SeedingVertexerResult mDeviceFound;
  std::shared_ptr<BoundedMemoryResource> mDevicePool;
  TrackRefit<Det>::Tracks mDeviceTracks;
  TrackStore<Det> mDeviceStore;                     ///< `mDeviceTracks` committed
  std::vector<std::uint32_t> mDevicePartnerOffsets; ///< the device's partners (`DeviceTracker::downloadPartners`)
  std::vector<OverlapPartner> mDevicePartners;
  std::vector<TrackRow> mDeviceMatches; ///< the device's matches (`DeviceTracker::downloadMatches`)
  std::vector<TrackRow> mDeviceLegs;    ///< the device's looper legs (`DeviceTracker::downloadLooperLegs`)
  Device::TimeframeReport mDeviceReport;
  bool mDeviceTimeframe = false;       ///< the device holds a timeframe
  const Frame* mVertexFrame = nullptr; ///< the seeding vertexer's this timeframe; null where it did not run
  bool mTracked = false;               ///< the tracker ran this timeframe
  std::uint32_t mDropped = 0U;
  std::size_t mLastArenaPeak = 0U;
};

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_TRACKINGINTERFACE_H_

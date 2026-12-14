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

/// \file PrimaryVertexerDevice.h
/// \brief The primary vertexer's task (PrimaryVertexerSpec.h), instantiated
///        by ALICE 3's units (PrimaryVertexerTRKFT3.cxx,
///        PrimaryVertexerTRKFT3TOF.cxx).
///
/// Per timeframe: the conditions; the track model -- the tracking geometry
/// and its link material, as the tracker builds its own -- on the first
/// timeframe and for a new shipped beam line; the primary vertexing of the
/// tracker's tracks (PrimaryVertexing.h's `runPrimaryVertexing`, the bench's
/// primary vertex study's too) under GTRKPVertex<DET> (PVertexParam.h). The
/// tracks' references are rows of the producer's measurement message, which
/// is an input too. Every product is published, empty when there are no
/// tracks. The task arena and the memory pool are the device's, made once;
/// every array of a timeframe is the pool's and goes back to it at the
/// timeframe's end. With MC the clusters' labels are an input, and each
/// vertex's collision (`primaryVertexLabels`) a product.

#ifndef GTRK_WORKFLOW_PRIMARYVERTEXERDEVICE_H_
#define GTRK_WORKFLOW_PRIMARYVERTEXERDEVICE_H_

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Workflow/BeamLine.h"
#include "GenericTracking/Workflow/Conditions.h"
#include "GenericTracking/Workflow/DataSpecs.h"
#include "GenericTracking/Workflow/GeometryProvider.h"
#include "GenericTracking/Workflow/GridConfig.h"
#include "GenericTracking/Workflow/PVertexParam.h"
#include "GenericTracking/Workflow/PrimaryVertexerSpec.h"
#include "GenericTracking/Workflow/RecoParam.h"
#include "GenericTracking/Workflow/TrackModel.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"
#include "GenericTracking/Vertexing/PrimaryVertexing.h"

#include "Framework/ConcreteDataMatcher.h"
#include "Framework/DataProcessorSpec.h"
#include "Framework/InitContext.h"
#include "Framework/Logger.h"
#include "Framework/ProcessingContext.h"
#include "Framework/Task.h"
#include "Framework/TimingInfo.h"
#include "Framework/TypeTraits.h"
#include "SimulationDataFormat/ConstMCTruthContainer.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCEventLabel.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace o2::gtrk::workflow
{

template <DetectorLayout Det>
class PrimaryVertexerTask : public o2::framework::Task
{
 public:
  using RunConditions = Conditions<Det, true>;
  /// With the TOF's layers the vertices take the tracks' fine times.
  static constexpr bool kFineTime = kPrimaryVertexFineTime<Det>;

  PrimaryVertexerTask(std::shared_ptr<RunConditions> conditions, bool useMC) : mConditions(std::move(conditions)), mUseMC(useMC) {}

  void init(o2::framework::InitContext& ic) final
  {
    mConditions->init(ic);
    const auto& param = recoParam<Det>();
    mPool = trackerMemoryPool(param);
    mArena = std::make_unique<detail::TaskArena>(std::max(param.threads, 0));
  }

  void finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj) final { mConditions->finaliseCCDB(matcher, obj); }

  void run(o2::framework::ProcessingContext& pc) final
  {
    using o2::framework::Output;
    using Clock = std::chrono::steady_clock;
    static_assert(o2::framework::is_messageable<PrimaryVertex>::value, "a primary vertex goes as its bytes");
    mConditions->checkUpdates(pc);
    const auto orbit = pc.services().get<o2::framework::TimingInfo>().firstTForbit;
    auto& vertexMessage = pc.outputs().make<std::vector<PrimaryVertex>>(Output{gDataOrigin, description<Det>(kPrimaryVertices), 0});
    auto& contributorMessage = pc.outputs().make<std::vector<std::uint32_t>>(Output{gDataOrigin, description<Det>(kPrimaryVertexContributors), 0});
    static_assert(o2::framework::is_messageable<PrimaryVertexAssociation>::value, "an association goes as its bytes");
    auto& associationMessage = pc.outputs().make<std::vector<PrimaryVertexAssociation>>(Output{gDataOrigin, description<Det>(kPrimaryVertexAssociations), 0});
    auto& associationRangeMessage = pc.outputs().make<std::vector<std::uint32_t>>(Output{gDataOrigin, description<Det>(kPrimaryVertexAssociationRanges), 0});
    auto* labelMessage = mUseMC ? &pc.outputs().make<std::vector<o2::MCEventLabel>>(Output{gDataOrigin, description<Det>(kPrimaryVertexMCTruth), 0}) : nullptr;
    const auto trackSpan = pc.inputs().get<gsl::span<TrackRecord<Det>>>("tracks");
    const auto offsetSpan = pc.inputs().get<gsl::span<std::uint32_t>>("trackOffsets");
    const auto referenceSpan = pc.inputs().get<gsl::span<TrackReferenceRecord<Det>>>("trackReferences");
    const std::span<const TrackRecord<Det>> tracks{trackSpan.data(), trackSpan.size()};
    const std::span<const std::uint32_t> offsets{offsetSpan.data(), offsetSpan.size()};
    const std::span<const TrackReferenceRecord<Det>> references{referenceSpan.data(), referenceSpan.size()};
    if (tracks.empty()) {
      LOGP(info, "{}: the timeframe at orbit {}: no tracks, empty products", Det::name, orbit);
      return;
    }
    const auto input = readTimeframe<Det>(pc, false);
    mModel.configureFor(input.shipped.beamLine, *mConditions);
    const TimeFrame<Det> frame{measurementView(input.columns), input.shipped.grid, input.offsets, &input.shipped.shapes};
    const Propagator prop{.bzKiloGauss = static_cast<Scalar>(nominalBzKiloGauss())};
    HitTimeResolution<Det> resolution{}; // NOLINT(misc-const-correctness): written under if constexpr (kFineTime), which the check does not see
    if constexpr (kFineTime) {
      resolution = mConditions->hitTimeResolutionPS();
    }
    const auto vertexed = runPrimaryVertexing<Det>(prop, mModel.tracking(), frame, tracks, offsets, references, mModel.beamLine(), resolution, pvertexParam<Det>(), *mArena, *mPool);
    const auto& vertices = vertexed.vertices;
    const auto& contributors = vertexed.contributors;
    LOGP(info, "{}: the timeframe at orbit {}: {:.3f} s perigee projection of {} tracks", Det::name, orbit, vertexed.projectionSeconds, tracks.size());
    if constexpr (kFineTime) {
      const auto timed = std::ranges::count_if(vertexed.trackTimes, [](const PrimaryVertexTrackTime& time) { return std::ranges::any_of(time.hypotheses, [](const PrimaryVertexTimeHypothesis& hypothesis) { return hypothesis.sigmaPS > 0.F; }); });
      LOGP(info, "{}: the timeframe at orbit {}: {:.3f} s per-track primary vertex timing, {} of {} usable tracks with a time", Det::name, orbit, vertexed.timingSeconds, timed, vertexed.timedTracks.size());
    }
    // The finder's: the final fit's and those it dropped or released.
    const auto& fitting = vertexed.fitting;
    const auto& statuses = fitting.statuses;
    const auto dropped = std::accumulate(statuses.begin() + 1, statuses.end(), 0U) + fitting.emptied;
    LOGP(info, "{}: the timeframe at orbit {}: {} primary vertices, {}/{} assigned tracks, {:.3f} s vertex finding", Det::name, orbit, vertices.size() + dropped, contributors.size() + fitting.releasedTracks + fitting.outliers, tracks.size(), vertexed.findingSeconds);
    if constexpr (kFineTime) {
      const auto timed = std::ranges::count_if(vertices, [](const PrimaryVertex& vertex) { return vertex.t0Contributors != 0U; });
      LOGP(info, "{}: the timeframe at orbit {}: {} fine-time candidate splits, {} tracks reassigned with time, {}/{} primary vertices with t0", Det::name, orbit, vertexed.finding.timeSplits, vertexed.finding.timeReassignments, timed, vertices.size());
    }
    std::string failures;
    for (std::uint32_t status = 1; status < statuses.size(); ++status) {
      if (statuses[status] != 0U) {
        failures += std::format(" {}:{}", status, statuses[status]);
      }
    }
    LOGP(info, "{}: the timeframe at orbit {}: {} primary vertices, {}/{} assigned tracks after the final fit, {:.3f} s; failed fits by VertexFitStatus{}, their {} tracks released; {} outlying contributors released, {} vertices left with fewer than two", Det::name, orbit, vertices.size(), contributors.size(), tracks.size(), vertexed.fitSeconds, failures.empty() ? " none" : failures, fitting.releasedTracks, fitting.outliers, fitting.emptied);
    if (labelMessage != nullptr) {
      const auto labelling = Clock::now();
      const auto clusterLabels = pc.inputs().get<o2::dataformats::ConstMCTruthContainer<o2::MCCompLabel>>("labels");
      const auto clusters = frame.measurements().clusterIndex;
      const auto rowParticlesOf = [&](std::uint32_t row) {
        const auto all = clusterLabels.getLabels(clusters[row]);
        return rowParticles(std::span<const o2::MCCompLabel>{all.data(), all.size()});
      };
      const auto labels = primaryVertexLabels<Det>(offsets, references, vertices, contributors, rowParticlesOf, *mArena, *mPool);
      labelMessage->assign(labels.begin(), labels.end());
      LOGP(info, "{}: the timeframe at orbit {}: {:.3f} s primary vertex MC labels", Det::name, orbit, std::chrono::duration<double>(Clock::now() - labelling).count());
    }
    const auto& association = vertexed.association;
    const auto unassociated = association.offsets.back() - association.offsets[vertices.size()];
    LOGP(info, "{}: the timeframe at orbit {}: {} track-vertex associations of {} tracks, {} compatible with no vertex, {:.3f} s association", Det::name, orbit,
         association.offsets[vertices.size()], tracks.size() - contributors.size() - unassociated, unassociated, vertexed.associationSeconds);
    vertexMessage.assign(vertices.begin(), vertices.end());
    contributorMessage.assign(contributors.begin(), contributors.end());
    associationMessage.assign(association.entries.begin(), association.entries.end());
    associationRangeMessage.assign(association.offsets.begin(), association.offsets.end());
  }

 private:
  std::shared_ptr<RunConditions> mConditions; ///< the run's field, geometry and material LUT (Conditions.h)
  TrackModel<Det> mModel;                     ///< what the tracks are carried through
  /// Every per-timeframe array, released at the timeframe's end, bounded by
  /// GTRKReco<DET>.memoryLimitGB as the tracker's.
  std::shared_ptr<BoundedMemoryResource> mPool;
  std::unique_ptr<detail::TaskArena> mArena; ///< GTRKReco<DET>.threads
  bool mUseMC = false;                       ///< the clusters' labels in, the vertices' out
};

template <DetectorLayout Det>
o2::framework::DataProcessorSpec getPrimaryVertexerSpec(bool useMC)
{
  using namespace o2::framework;
  auto inputs = measurementInputs<Det>(false);
  inputs.emplace_back("tracks", gDataOrigin, description<Det>(kTracks), 0, Lifetime::Timeframe);
  inputs.emplace_back("trackOffsets", gDataOrigin, description<Det>(kTrackOffsets), 0, Lifetime::Timeframe);
  inputs.emplace_back("trackReferences", gDataOrigin, description<Det>(kTrackReferences), 0, Lifetime::Timeframe);
  const auto conditions = std::make_shared<Conditions<Det, true>>(inputs);
  std::vector<OutputSpec> outputs{{gDataOrigin, description<Det>(kPrimaryVertices), 0, Lifetime::Timeframe},
                                  {gDataOrigin, description<Det>(kPrimaryVertexContributors), 0, Lifetime::Timeframe},
                                  {gDataOrigin, description<Det>(kPrimaryVertexAssociations), 0, Lifetime::Timeframe},
                                  {gDataOrigin, description<Det>(kPrimaryVertexAssociationRanges), 0, Lifetime::Timeframe}};
  if (useMC) {
    inputs.emplace_back("labels", gDataOrigin, description<Det>(kClustersMCTruth), 0, Lifetime::Timeframe);
    outputs.emplace_back(gDataOrigin, description<Det>(kPrimaryVertexMCTruth), 0, Lifetime::Timeframe);
  }
  return DataProcessorSpec{
    .name = deviceName<Det>("primary-vertexer"),
    .inputs = inputs,
    .outputs = outputs,
    .algorithm = AlgorithmSpec{adaptFromTask<PrimaryVertexerTask<Det>>(conditions, useMC)},
    .options = Options{},
  };
}

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_PRIMARYVERTEXERDEVICE_H_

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

/// \file SecondaryVertexerDevice.h
/// \brief The secondary vertexer's task (SecondaryVertexerSpec.h),
///        instantiated by ALICE 3's units (SecondaryVertexerTRKFT3.cxx,
///        SecondaryVertexerTRKFT3TOF.cxx).
///
/// Per timeframe: the conditions; the track model (TrackModel.h); the
/// tracks' groups from the primary vertexer's association, their refits
/// into the daughter table and the secondary vertexing of them
/// (SecondaryVertexing.h's `runSecondaryVertexing`, the bench's decay finder
/// study's too) under GTRKSVertex<DET> (SVertexParam.h), its products made
/// as the study makes them (SecondaryVertexProducts.h) and their digests
/// logged (`describeSecondaryVertexing`). The tracks' references are rows of
/// the producer's measurement message, which is an input too. With MC, the
/// records' labels (`secondaryVertexLabels`): each track's from its rows'
/// clusters' labels (TrackLabel.h's `trackParticle`, the study's rule).
/// Every product is published, empty without tracks or vertices. The task
/// arena and the memory pool are the device's, made once; every array of a
/// timeframe is the pool's and goes back to it at the timeframe's end.

#ifndef GTRK_WORKFLOW_SECONDARYVERTEXERDEVICE_H_
#define GTRK_WORKFLOW_SECONDARYVERTEXERDEVICE_H_

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackLabel.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Workflow/Conditions.h"
#include "GenericTracking/Workflow/DataSpecs.h"
#include "GenericTracking/Workflow/GridConfig.h"
#include "GenericTracking/Workflow/RecoParam.h"
#include "GenericTracking/Workflow/SVertexParam.h"
#include "GenericTracking/Workflow/SecondaryVertexerSpec.h"
#include "GenericTracking/Workflow/TrackModel.h"
#include "GenericTracking/Vertexing/DaughterTable.h"
#include "GenericTracking/Vertexing/DecayCandidateFit.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"
#include "GenericTracking/Vertexing/SecondaryVertex.h"
#include "GenericTracking/Vertexing/SecondaryVertexProducts.h"
#include "GenericTracking/Vertexing/SecondaryVertexing.h"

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

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace o2::gtrk::workflow
{

template <DetectorLayout Det>
class SecondaryVertexerTask : public o2::framework::Task
{
 public:
  using RunConditions = Conditions<Det, true>;

  SecondaryVertexerTask(std::shared_ptr<RunConditions> conditions, bool fullRecords, bool useMC) : mConditions(std::move(conditions)), mFullRecords(fullRecords), mUseMC(useMC) {}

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
    static_assert(o2::framework::is_messageable<SecondaryPair>::value, "the products go as their bytes");
    static_assert(o2::framework::is_messageable<SecondaryCascade>::value, "the products go as their bytes");
    static_assert(o2::framework::is_messageable<SecondaryThreeBody>::value, "the products go as their bytes");
    static_assert(o2::framework::is_messageable<SecondaryPairRecord>::value, "their full records go as their bytes");
    static_assert(o2::framework::is_messageable<SecondaryCascadeRecord>::value, "their full records go as their bytes");
    static_assert(o2::framework::is_messageable<SecondaryThreeBodyRecord>::value, "their full records go as their bytes");
    mConditions->checkUpdates(pc);
    const auto orbit = pc.services().get<o2::framework::TimingInfo>().firstTForbit;
    auto& pairMessage = pc.outputs().make<std::vector<SecondaryPair>>(Output{gDataOrigin, kSecondaryPairs, 0});
    auto& cascadeMessage = pc.outputs().make<std::vector<SecondaryCascade>>(Output{gDataOrigin, kSecondaryCascades, 0});
    auto& threeBodyMessage = pc.outputs().make<std::vector<SecondaryThreeBody>>(Output{gDataOrigin, kSecondaryThreeBodies, 0});
    auto* pairRecordMessage = mFullRecords ? &pc.outputs().make<std::vector<SecondaryPairRecord>>(Output{gDataOrigin, kSecondaryPairRecords, 0}) : nullptr;
    auto* cascadeRecordMessage = mFullRecords ? &pc.outputs().make<std::vector<SecondaryCascadeRecord>>(Output{gDataOrigin, kSecondaryCascadeRecords, 0}) : nullptr;
    auto* threeBodyRecordMessage = mFullRecords ? &pc.outputs().make<std::vector<SecondaryThreeBodyRecord>>(Output{gDataOrigin, kSecondaryThreeBodyRecords, 0}) : nullptr;
    auto& cascadeRowMessage = pc.outputs().make<std::vector<std::uint32_t>>(Output{gDataOrigin, kSecondaryCascadeRows, 0});
    auto* cascadeRowChi2Message = mFullRecords ? &pc.outputs().make<std::vector<float>>(Output{gDataOrigin, kSecondaryCascadeRowChi2, 0}) : nullptr;
    auto* pairLabelMessage = mUseMC ? &pc.outputs().make<std::vector<o2::MCCompLabel>>(Output{gDataOrigin, kSecondaryPairMCTruth, 0}) : nullptr;
    auto* cascadeLabelMessage = mUseMC ? &pc.outputs().make<std::vector<o2::MCCompLabel>>(Output{gDataOrigin, kSecondaryCascadeMCTruth, 0}) : nullptr;
    auto* threeBodyLabelMessage = mUseMC ? &pc.outputs().make<std::vector<o2::MCCompLabel>>(Output{gDataOrigin, kSecondaryThreeBodyMCTruth, 0}) : nullptr;
    const auto trackSpan = pc.inputs().get<gsl::span<TrackRecord<Det>>>("tracks");
    const auto offsetSpan = pc.inputs().get<gsl::span<std::uint32_t>>("trackOffsets");
    const auto referenceSpan = pc.inputs().get<gsl::span<TrackReferenceRecord<Det>>>("trackReferences");
    const auto vertexSpan = pc.inputs().get<gsl::span<PrimaryVertex>>("vertices");
    const auto entrySpan = pc.inputs().get<gsl::span<PrimaryVertexAssociation>>("associations");
    const auto rangeSpan = pc.inputs().get<gsl::span<std::uint32_t>>("associationRanges");
    const std::span<const TrackRecord<Det>> tracks{trackSpan.data(), trackSpan.size()};
    const std::span<const std::uint32_t> offsets{offsetSpan.data(), offsetSpan.size()};
    const std::span<const TrackReferenceRecord<Det>> references{referenceSpan.data(), referenceSpan.size()};
    const std::span<const PrimaryVertex> vertices{vertexSpan.data(), vertexSpan.size()};
    if (tracks.empty() || vertices.empty()) {
      LOGP(info, "{}: the timeframe at orbit {}: {} tracks, {} primary vertices, empty products", Det::name, orbit, tracks.size(), vertices.size());
      return;
    }
    const auto start = Clock::now();
    const auto input = readTimeframe<Det>(pc, false);
    mModel.configureFor(input.shipped.beamLine, *mConditions);
    const TimeFrame<Det> frame{measurementView(input.columns), input.shipped.grid, input.offsets, &input.shipped.shapes};
    const Propagator prop{.bzKiloGauss = static_cast<Scalar>(nominalBzKiloGauss())};
    auto& pool = *mPool;
    const auto groups = secondaryVertexGroups<Det>(tracks, vertices, std::span<const PrimaryVertexAssociation>{entrySpan.data(), entrySpan.size()}, std::span<const std::uint32_t>{rangeSpan.data(), rangeSpan.size()}, pool);
    const auto points = secondaryVertexPoints(vertices, pool);
    const auto& settings = svertexParam<Det>();
    const auto channels = secondaryVertexChannels(settings);
    const auto species = secondaryVertexSpecies(channels);
    DaughterTable<Det> table(std::span<const Species>{species});
    table.setMemoryResource(&pool);
    if (const auto status = fillSecondaryVertexDaughters(table, groups, prop, mModel.tracking(), frame, offsets, references, *mArena); status != StageStatus::kComplete) {
      throw std::runtime_error(std::format("{}: the timeframe at orbit {}: the daughter table could not be filled (StageStatus {})", Det::name, orbit, static_cast<std::uint32_t>(status)));
    }
    const auto filled = std::chrono::duration<double>(Clock::now() - start).count();
    BoundedVector<TimeEstPS> trackTimes(&pool);
    trackTimes.reserve(tracks.size());
    for (const auto& track : tracks) {
      trackTimes.push_back({.start = track.timePS, .width = track.widthPS});
    }
    const DaughterSource<Det> daughters{.table = &table, .trackOffsets = offsets, .references = references, .trackTimes = trackTimes, .frame = &frame, .geometry = &mModel.tracking(), .propagator = prop};
    SecondaryVertexProducts products(mFullRecords, pool);
    const auto report = runSecondaryVertexing(daughters, groups, std::span<const MeasuredPoint>{points}, std::span<const SecondaryVertexChannel>{channels}, settings, *mArena, pool, products);
    if (report.status != StageStatus::kComplete) {
      throw std::runtime_error(std::format("{}: the timeframe at orbit {}: the secondary vertexing ran out of memory", Det::name, orbit));
    }
    LOGP(info, "{}: the timeframe at orbit {}: {} tracks in {} groups, {} daughter-table entries, {:.3f} s", Det::name, orbit, tracks.size(), groups.groups(), table.size(), filled);
    LOGP(info, "{}: the timeframe at orbit {}: {}", Det::name, orbit, describeSecondaryVertexing(report, products));
    LOGP(info, "{}: the timeframe at orbit {}: {:.3f} s secondary vertexing (pairs {:.3f}, cascades {:.3f}, three-body decays {:.3f}; the hand-offs beside them {:.3f})", Det::name, orbit, report.pairSeconds + report.cascadeSeconds + report.threeBodySeconds, report.pairSeconds,
         report.cascadeSeconds, report.threeBodySeconds, report.handOnSeconds);
    pairMessage.assign(products.pairs().begin(), products.pairs().end());
    cascadeMessage.assign(products.cascades().begin(), products.cascades().end());
    threeBodyMessage.assign(products.threeBodies().begin(), products.threeBodies().end());
    cascadeRowMessage.assign(products.cascadeRows().begin(), products.cascadeRows().end());
    if (mFullRecords) {
      pairRecordMessage->assign(products.pairRecords().begin(), products.pairRecords().end());
      cascadeRecordMessage->assign(products.cascadeRecords().begin(), products.cascadeRecords().end());
      threeBodyRecordMessage->assign(products.threeBodyRecords().begin(), products.threeBodyRecords().end());
      cascadeRowChi2Message->assign(products.cascadeRowChi2().begin(), products.cascadeRowChi2().end());
    }
    if (mUseMC) {
      const auto labelling = Clock::now();
      const auto clusterLabels = pc.inputs().get<o2::dataformats::ConstMCTruthContainer<o2::MCCompLabel>>("labels");
      const auto clusters = frame.measurements().clusterIndex;
      const auto nTracks = static_cast<std::uint32_t>(tracks.size());
      BoundedVector<o2::MCCompLabel> trackLabels(nTracks, o2::MCCompLabel{}, &pool);
      detail::parallelFor(*mArena, 0U, nTracks, 256U, [&](std::uint32_t first, std::uint32_t last) {
        BoundedVector<RowParticles> rows(&pool);
        BoundedVector<std::uint32_t> order(&pool);
        for (auto t = first; t < last; ++t) {
          rows.clear();
          for (const auto& ref : references.subspan(offsets[t], offsets[t + 1U] - offsets[t])) {
            const auto all = clusterLabels.getLabels(clusters[ref.row]);
            rows.push_back(rowParticles(std::span<const o2::MCCompLabel>{all.data(), all.size()}));
          }
          order.resize(rows.size());
          std::iota(order.begin(), order.end(), 0U);
          trackLabels[t] = trackLabel(trackParticle(rows, std::span<const std::uint32_t>{order}));
        }
      });
      const auto rowParticlesOf = [&](std::uint32_t row) {
        const auto all = clusterLabels.getLabels(clusters[row]);
        return rowParticles(std::span<const o2::MCCompLabel>{all.data(), all.size()});
      };
      const auto labels = secondaryVertexLabels<Det>(products, std::span<const o2::MCCompLabel>{trackLabels}, rowParticlesOf, pool);
      pairLabelMessage->assign(labels.pairs.begin(), labels.pairs.end());
      cascadeLabelMessage->assign(labels.cascades.begin(), labels.cascades.end());
      threeBodyLabelMessage->assign(labels.threeBodies.begin(), labels.threeBodies.end());
      LOGP(info, "{}: the timeframe at orbit {}: {}, {:.3f} s", Det::name, orbit, describeSecondaryVertexLabels(labels), std::chrono::duration<double>(Clock::now() - labelling).count());
    }
  }

 private:
  std::shared_ptr<RunConditions> mConditions; ///< the run's field, geometry and material LUT (Conditions.h)
  TrackModel<Det> mModel;                     ///< what the tracks are carried through
  /// Every per-timeframe array, released at the timeframe's end, bounded by
  /// GTRKReco<DET>.memoryLimitGB as the tracker's.
  std::shared_ptr<BoundedMemoryResource> mPool;
  std::unique_ptr<detail::TaskArena> mArena; ///< GTRKReco<DET>.threads
  bool mFullRecords = false;                 ///< the full records published beside the index records
  bool mUseMC = false;                       ///< the clusters' labels in, the records' out
};

template <DetectorLayout Det>
o2::framework::DataProcessorSpec getSecondaryVertexerSpec(bool fullRecords, bool useMC)
{
  using namespace o2::framework;
  auto inputs = measurementInputs<Det>(false);
  inputs.emplace_back("tracks", gDataOrigin, description<Det>(kTracks), 0, Lifetime::Timeframe);
  inputs.emplace_back("trackOffsets", gDataOrigin, description<Det>(kTrackOffsets), 0, Lifetime::Timeframe);
  inputs.emplace_back("trackReferences", gDataOrigin, description<Det>(kTrackReferences), 0, Lifetime::Timeframe);
  inputs.emplace_back("vertices", gDataOrigin, description<Det>(kPrimaryVertices), 0, Lifetime::Timeframe);
  inputs.emplace_back("associations", gDataOrigin, description<Det>(kPrimaryVertexAssociations), 0, Lifetime::Timeframe);
  inputs.emplace_back("associationRanges", gDataOrigin, description<Det>(kPrimaryVertexAssociationRanges), 0, Lifetime::Timeframe);
  const auto conditions = std::make_shared<Conditions<Det, true>>(inputs);
  std::vector<OutputSpec> outputs{{gDataOrigin, kSecondaryPairs, 0, Lifetime::Timeframe},
                                  {gDataOrigin, kSecondaryCascades, 0, Lifetime::Timeframe},
                                  {gDataOrigin, kSecondaryThreeBodies, 0, Lifetime::Timeframe},
                                  {gDataOrigin, kSecondaryCascadeRows, 0, Lifetime::Timeframe}};
  if (fullRecords) {
    outputs.emplace_back(gDataOrigin, kSecondaryPairRecords, 0, Lifetime::Timeframe);
    outputs.emplace_back(gDataOrigin, kSecondaryCascadeRecords, 0, Lifetime::Timeframe);
    outputs.emplace_back(gDataOrigin, kSecondaryThreeBodyRecords, 0, Lifetime::Timeframe);
    outputs.emplace_back(gDataOrigin, kSecondaryCascadeRowChi2, 0, Lifetime::Timeframe);
  }
  if (useMC) {
    inputs.emplace_back("labels", gDataOrigin, description<Det>(kClustersMCTruth), 0, Lifetime::Timeframe);
    outputs.emplace_back(gDataOrigin, kSecondaryPairMCTruth, 0, Lifetime::Timeframe);
    outputs.emplace_back(gDataOrigin, kSecondaryCascadeMCTruth, 0, Lifetime::Timeframe);
    outputs.emplace_back(gDataOrigin, kSecondaryThreeBodyMCTruth, 0, Lifetime::Timeframe);
  }
  return DataProcessorSpec{
    .name = deviceName<Det>("secondary-vertexer"),
    .inputs = inputs,
    .outputs = outputs,
    .algorithm = AlgorithmSpec{adaptFromTask<SecondaryVertexerTask<Det>>(conditions, fullRecords, useMC)},
    .options = Options{},
  };
}

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_SECONDARYVERTEXERDEVICE_H_

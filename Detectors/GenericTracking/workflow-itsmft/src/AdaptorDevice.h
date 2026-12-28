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

/// \file AdaptorDevice.h
/// \brief The O2-format adaptor of the ITS and the MFT: the tracking device's
///        products as what O2's own tracker of the detector publishes.
///
/// The ITS's: ITS/TRACKS, TRACKCLSID, ITSTrackROF, VERTICES, VERTICESROF,
/// IRFRAMES, with MC TRACKSMCTR, VERTICESMCTR, VERTICESMCPUR; the MFT's:
/// MFT/TRACKS, TRACKCLSID, MFTTrackROF, with MC TRACKSMCTR; both META/<DET>TRACKER
/// once. The parameters are the
/// states' own (O2Parameters.h), an ITS track's inner ones with its innermost
/// layer's material in front of the sensor (`addInnerBandScattering`), the
/// labels the study's rule (TrackLabel.h), a track's time and readout frame
/// ITS's rule on its clusters' frames.

#ifndef GTRK_WORKFLOW_ADAPTORDEVICE_H_
#define GTRK_WORKFLOW_ADAPTORDEVICE_H_

#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Alice/Clusters.h"
#include "GenericTracking/Tracking/LinkMaterialFill.h"
#include "GenericTracking/Tracking/TrackLabel.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Workflow/DataSpecs.h"
#include "GenericTracking/Workflow/GeometryProvider.h"
#include "GenericTracking/Workflow/GridConfig.h"
#include "GenericTracking/Workflow/MaterialLUT.h"
#include "GenericTracking/Workflow/O2Parameters.h"
#include "GenericTracking/Workflow/RecoParam.h"
#include "GenericTracking/WorkflowITSMFT/AdaptorSpec.h"
#include "GenericTracking/WorkflowITSMFT/ConditionsITSMFT.h"

#include "AdaptorHelpers.h"
#include "ROFTiming.h"

#include "CommonConstants/LHCConstants.h"
#include "CommonDataFormat/IRFrame.h"
#include "CommonUtils/ConfigurableParam.h"
#include "DataFormatsITS/TrackITS.h"
#include "DataFormatsITS/Vertex.h"
#include "DataFormatsITSMFT/CompCluster.h"
#include "DataFormatsITSMFT/ROFRecord.h"
#include "DataFormatsITSMFT/TopologyDictionary.h"
#include "DataFormatsMFT/TrackMFT.h"
#include "Framework/CCDBParamSpec.h"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/DataProcessorSpec.h"
#include "Framework/DeviceSpec.h"
#include "Framework/Logger.h"
#include "Framework/Task.h"
#include "Framework/TimingInfo.h"
#include "ITSBase/GeometryTGeo.h"
#include "ITSMFTTracking/ROFViews.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"

#include <TMap.h>
#include <TObjString.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace o2::gtrk::workflow
{

namespace adaptor
{

/// The description of O2's tracker metadata of \a Det, META/<DET>TRACKER.
template <DetectorLayout Det>
[[nodiscard]] o2::header::DataDescription metaDescription()
{
  o2::header::DataDescription result;
  result.runtimeInit((detectorOrigin<Det>().template as<std::string>() + "TRACKER").c_str());
  return result;
}

/// META/<DET>TRACKER once, on the first timeslice: the configuration that
/// made the tracks, `GTRKReco<DET>` as JSON, as O2's trackers publish theirs.
template <DetectorLayout Det>
void publishConfiguration(o2::framework::ProcessingContext& pc, bool& published)
{
  if (published) {
    return;
  }
  published = true;
  if (pc.services().get<const o2::framework::DeviceSpec>().inputTimesliceId != 0) {
    return;
  }
  const auto name = RecoParam<Det>::Instance().getName();
  TMap md;
  md.SetOwnerKeyValue();
  md.Add(new TObjString(name.c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(name).c_str()));
  if constexpr (std::same_as<Det, detectors::ITS>) {
    md.Add(new TObjString("fastMultConfig"), new TObjString(o2::conf::ConfigurableParam::asJSON("fastMultConfig").c_str()));
  }
  pc.outputs().snapshot(o2::framework::Output{"META", metaDescription<Det>(), 0}, md);
}

/// The material in front of an ITS track's innermost sensor.
struct InnerMaterial {
  std::unique_ptr<const o2::base::MatLayerCylSet> lut; ///< the adaptor's (MaterialLUT.h's `innerMaterialLutPath`), from the first timeframe on
  std::array<LayerBand, kInnermostLayers> bands{};     ///< its layers' material bands (`lutBand`)
};

/// The device's own inputs and conditions, both detectors'.
template <DetectorLayout Det>
class AdaptorTask : public o2::framework::Task
{
 public:
  using Record = TrackRecord<Det>;
  static constexpr bool kITS = std::same_as<Det, detectors::ITS>;

  AdaptorTask(bool useMC, bool staggered, std::shared_ptr<Conditions<Det>> conditions)
    : mUseMC(useMC), mStaggered(staggered), mConditions(std::move(conditions)) {}

  void init(o2::framework::InitContext& ic) final { mConditions->init(ic); }

  void finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj) final
  {
    if (matcher == o2::framework::ConcreteDataMatcher(detectorOrigin<Det>(), "CLUSDICT", 0)) {
      mDictionary = static_cast<const o2::itsmft::TopologyDictionary*>(obj);
      return;
    }
    mConditions->finaliseCCDB(matcher, obj);
  }

  void run(o2::framework::ProcessingContext& pc) final
  {
    mConditions->checkUpdates(pc);
    pc.inputs().get<o2::itsmft::TopologyDictionary*>("dictionary");
    adaptor::publishConfiguration<Det>(pc, mConfigurationPublished);
    if (!mGeometry) {
      // The run's geometry, as the tracker's (TrackingInterface::configure);
      // it places the layers, which `lutBand` looks up in the LUT.
      auto geometry = std::make_unique<const TrackingGeometry<Det>>(*makeGeometry<Det>(mConditions->measurementDepthsCM()));
      if constexpr (kITS) {
        mInnerMaterial.lut = takeMaterialLut<Det>(pc);
        for (std::uint32_t layer = 0; layer < kInnermostLayers; ++layer) {
          mInnerMaterial.bands[layer] = o2::gtrk::detail::lutBand<Det>(*mInnerMaterial.lut, static_cast<LayerID>(layer));
        }
      }
      // Last: what throws above is tried again with the next timeframe.
      mGeometry = std::move(geometry);
    }
    const auto orbit = pc.services().get<o2::framework::TimingInfo>().firstTForbit;
    const auto records = pc.inputs().get<gsl::span<Record>>("tracks");
    const auto offsets = pc.inputs().get<gsl::span<std::uint32_t>>("trackOffsets");
    const auto references = pc.inputs().get<gsl::span<TrackReferenceRecord<Det>>>("trackReferences");
    const adaptor::ExportRows exported{std::span<const std::uint32_t>{offsets.data(), offsets.size()}, std::span<const TrackReferenceRecord<Det>>{references.data(), references.size()}};
    const auto rows = pc.inputs().get<gsl::span<std::uint32_t>>("clusterIndex");
    const auto input = readITSMFTInput(pc, mUseMC, mStaggered ? Detector<Det>::nLayers : 1);
    const std::span<const std::uint32_t> clusterIndex{rows.data(), rows.size()};
    const auto frames = adaptor::clusterFrames(input, orbit);
    const auto pixels = adaptor::pixelCounts(input, *mDictionary);
    const auto timings = mConditions->frameTiming();
    const auto clock = mStaggered ? adaptor::clockLayer(timings) : 0U;
    // The clock layer's frames as O2's tracker times them.
    const auto clockTiming = rofTiming<Det>(static_cast<std::int32_t>(clock), 0U, 0);
    const auto frameRecords = input.streams()[clock].rofs;
    const double bz = nominalBzKiloGauss();

    const auto layerOf = [&](std::uint32_t row) { return mGeometry->surface(input.cluster(clusterIndex[row]).getSensorID()).layer; };
    if constexpr (kITS) {
      runITS(pc, records, exported, clusterIndex, frameRecords, frames, pixels, input, timings, clockTiming, bz, orbit, layerOf);
    } else {
      runMFT(pc, records, exported, clusterIndex, frameRecords, frames, pixels, input, timings, clock, clockTiming, bz, orbit, layerOf);
    }
  }

 private:
  template <typename LayerOf>
  void runITS(o2::framework::ProcessingContext& pc, gsl::span<const Record> records, const adaptor::ExportRows& exported, std::span<const std::uint32_t> clusterIndex, std::span<const o2::itsmft::ROFRecord> rofs, const adaptor::ClusterFrames& frames, std::span<const std::uint32_t> pixels, const ITSMFTInput& input, std::span<const FrameTiming> timings, const o2::itsmft::tracking::ROFTimingLayer& rofTiming, double bz, std::uint32_t orbit, const LayerOf& layerOf)
  {
    using o2::framework::Output;
    const auto& origin = detectorOrigin<Det>();
    const auto selectedROFs = pc.inputs().get<gsl::span<std::uint8_t>>("selectedROFs");
    auto& irFrames = pc.outputs().make<std::vector<o2::dataformats::IRFrame>>(Output{origin, "IRFRAMES", 0});
    auto& clusterIds = pc.outputs().make<std::vector<std::int32_t>>(Output{origin, "TRACKCLSID", 0});
    auto& tracks = pc.outputs().make<std::vector<o2::its::TrackITS>>(Output{origin, "TRACKS", 0});
    auto& trackROFs = pc.outputs().make<std::vector<o2::itsmft::ROFRecord>>(Output{origin, "ITSTrackROF", 0});
    auto& vertices = pc.outputs().make<std::vector<o2::its::Vertex>>(Output{origin, "VERTICES", 0});
    auto& vertexROFs = pc.outputs().make<std::vector<o2::itsmft::ROFRecord>>(Output{origin, "VERTICESROF", 0});

    // ITS's frame of a time (rofTiming): its lower edge's, 0 before the first.
    const auto length = static_cast<std::int64_t>(rofTiming.mROFLength);
    const auto delay = static_cast<std::int32_t>(rofTiming.mROFDelay);
    // A vertex's frame as a track's: the lower edge of its time with the half
    // width at most half a frame. Its box's own lower edge lies a margin
    // before its frame starts, in the frame before.
    const auto vertexFrame = [&](const o2::its::Vertex& vertex) {
      const auto time = vertex.getTimeStamp().makeSymmetrical();
      return static_cast<std::int64_t>(rofTiming.getROF(o2::its::TimeStamp(time.getTimeStamp(), std::min(time.getTimeStampError(), static_cast<float>(length) / 2.F))));
    };

    // A cluster in more than one track's innermost place: ITS's shared flag.
    std::vector<std::uint8_t> innermost(clusterIndex.empty() ? 0U : *std::ranges::max_element(clusterIndex) + 1U, 0U);
    for (std::uint32_t track = 0; track < records.size(); ++track) {
      auto& uses = innermost[clusterIndex[exported.of(track).front()]];
      uses = static_cast<std::uint8_t>(std::min(uses + 1, 2));
    }

    struct Converted {
      o2::its::TrackITS track;
      o2::MCCompLabel label;
      std::uint32_t record = 0;
      std::int64_t frame = 0;
    };
    std::vector<Converted> converted;
    converted.reserve(records.size());
    std::uint32_t turned = 0U;
    std::array<bool, TrackRefit<Det>::kMaxClusters> carried{};
    for (std::uint32_t track = 0; track < records.size(); ++track) {
      const auto& record = records[track];
      const auto rows = exported.of(track);
      auto* const geometry = o2::its::GeometryTGeo::Instance();
      const double sensorAlpha = geometry->getSensorRefAlpha(static_cast<std::int32_t>(record.state.surface));
      const double alpha = frameAlpha(record.state, sensorAlpha);
      turned += std::cos(static_cast<double>(record.state.phi()) - sensorAlpha) < 0. ? 1U : 0U;
      auto& out = converted.emplace_back();
      out.record = track;
      out.track = o2::its::TrackITS{toTrackParCov(record.state, mGeometry->planeOf(record.state), alpha, bz)};
      const auto innerLayer = mGeometry->surface(record.state.surface).layer;
      adaptor::addInnerBandScattering(out.track, *mInnerMaterial.lut, static_cast<float>(mInnerMaterial.bands.at(innerLayer).low));
      const double outerAlpha = frameAlpha(record.outwardState, geometry->getSensorRefAlpha(static_cast<std::int32_t>(record.outwardState.surface)));
      out.track.getParamOut() = toTrackParCov(record.outwardState, mGeometry->planeOf(record.outwardState), outerAlpha, bz);
      out.track.setChi2(record.chi2);
      out.track.setNumberOfClusters(static_cast<std::int32_t>(rows.size()));
      if (mUseMC) {
        out.label = adaptor::trackLabel(rows, clusterIndex, input, std::span<bool>{carried.data(), rows.size()});
      }
      std::uint32_t pattern = 0U;
      for (std::uint32_t i = 0; i < rows.size(); ++i) {
        const auto layer = layerOf(rows[i]);
        pattern |= 1U << layer;
        pattern |= mUseMC && carried[i] ? 1U << (16U + layer) : 0U;
        out.track.setClusterSize(layer, static_cast<std::int32_t>(pixels[clusterIndex[rows[i]]]));
      }
      out.track.setPattern(pattern);
      out.track.setSharedClusters(innermost[clusterIndex[rows.front()]] > 1U);
      const auto time = adaptor::trackTime(record, rows, clusterIndex, frames, timings, layerOf);
      const float half = std::min(static_cast<float>(time.upper - time.lower) / 2.F, static_cast<float>(length) / 2.F);
      const float centre = static_cast<float>(time.lower + time.upper) / 2.F;
      out.track.getTimeStamp() = o2::its::TimeStamp(centre, half);
      out.frame = rofTiming.getROF(out.track.getTimeStamp());
    }
    // ITS's order: by the time's lower edge, the tracker's order within.
    std::ranges::stable_sort(converted, {}, [](const Converted& c) { return c.track.getTimeStamp().getTimeStamp() - c.track.getTimeStamp().getTimeStampError(); });

    // The seeding vertexer's vertices, at the beam line's x and y.
    const auto shipped = pc.inputs().get<MeasurementGeometry<Det>>("measurementGeometry");
    const auto seeds = pc.inputs().get<gsl::span<SeedingVertex>>("seedingVertices");
    const auto contributors = pc.inputs().get<gsl::span<std::uint32_t>>("seedingContributors");
    for (std::uint32_t v = 0; v < seeds.size(); ++v) {
      const auto& seed = seeds[v];
      const std::array<float, o2::its::Vertex::kNCov> cov{seed.varTransverse, 0.F, seed.varTransverse, 0.F, 0.F, seed.varZ};
      auto& vertex = vertices.emplace_back(o2::math_utils::Point3D<float>(static_cast<float>(shipped.beamLine.x), static_cast<float>(shipped.beamLine.y), seed.z), cov, static_cast<ushort>(std::min<std::uint32_t>(contributors[v], std::numeric_limits<ushort>::max())), 0.F);
      const auto lower = bcOfPS(seed.timePS);
      vertex.setTimeStamp(o2::its::TimeEstBC(static_cast<std::uint32_t>(lower), static_cast<std::uint32_t>(bcOfPS(static_cast<std::int64_t>(seed.timePS) + seed.widthPS) - lower)));
    }
    // By frame, as the frame records count them, then by time and contributors.
    std::ranges::stable_sort(vertices, [&](const o2::its::Vertex& a, const o2::its::Vertex& b) {
      const auto frameA = vertexFrame(a);
      const auto frameB = vertexFrame(b);
      if (frameA != frameB) {
        return frameA < frameB;
      }
      return a.getTimeStamp().lower() != b.getTimeStamp().lower() ? a.getTimeStamp().lower() < b.getTimeStamp().lower() : a.getNContributors() > b.getNContributors();
    });

    // The clock's frames of the timeframe, as ITS's (`setBCData`), and more
    // if a track or vertex lies beyond them.
    std::int64_t frameCount = (o2::constants::lhc::LHCMaxBunches / length) * mConditions->orbitsPerTimeframe();
    for (const auto& c : converted) {
      frameCount = std::max(frameCount, c.frame + 1);
    }
    for (const auto& vertex : vertices) {
      frameCount = std::max(frameCount, vertexFrame(vertex) + 1);
    }
    adaptor::fillClockRecords(trackROFs, static_cast<std::uint32_t>(frameCount), static_cast<std::int32_t>(length), delay, orbit);
    vertexROFs = trackROFs;
    // As ITS: the standard vertexing mode on the input's frames, with the seeding vertexer.
    if (recoParam<Det>().seedingVertexer) {
      for (std::size_t i = 0; i < std::min(rofs.size(), vertexROFs.size()); ++i) {
        vertexROFs[i].setFlag(o2::itsmft::ROFRecord::VtxStdMode);
      }
    }

    std::vector<std::int32_t> entries(static_cast<std::size_t>(frameCount) + 1U, 0);
    tracks.reserve(converted.size());
    for (auto& c : converted) {
      const auto rows = exported.of(c.record);
      c.track.setFirstClusterEntry(static_cast<std::int32_t>(clusterIds.size()));
      for (std::size_t i = rows.size(); i-- > 0;) { // outermost first
        clusterIds.push_back(input.externalIndex(clusterIndex[rows[i]]));
      }
      tracks.push_back(c.track);
      ++entries[static_cast<std::size_t>(c.frame)];
    }
    std::exclusive_scan(entries.begin(), entries.end(), entries.begin(), 0);
    for (std::size_t i = 0; i < trackROFs.size(); ++i) {
      trackROFs[i].setFirstEntry(entries[i]);
      trackROFs[i].setNEntries(entries[i + 1] - entries[i]);
      trackROFs[i].setFlags(vertexROFs[i].getFlags());
      // The tracker's selected frames; none without a selection, every frame selected.
      if (selectedROFs.empty() || (i < selectedROFs.size() && selectedROFs[i] != 0U)) {
        auto& irFrame = irFrames.emplace_back(trackROFs[i].getBCData(), trackROFs[i].getBCData() + (length - 1));
        irFrame.info = static_cast<std::uint64_t>(trackROFs[i].getNEntries());
      }
    }
    std::ranges::fill(entries, 0);
    for (const auto& vertex : vertices) {
      ++entries[static_cast<std::size_t>(vertexFrame(vertex))];
    }
    std::exclusive_scan(entries.begin(), entries.end(), entries.begin(), 0);
    for (std::size_t i = 0; i < vertexROFs.size(); ++i) {
      vertexROFs[i].setFirstEntry(entries[i]);
      vertexROFs[i].setNEntries(entries[i + 1] - entries[i]);
    }

    if (mUseMC) {
      auto& trackLabels = pc.outputs().make<std::vector<o2::MCCompLabel>>(Output{origin, "TRACKSMCTR", 0});
      trackLabels.reserve(converted.size());
      for (const auto& c : converted) {
        trackLabels.push_back(c.label);
      }
      // No vertex truth: the products do not say which clusters contributed.
      pc.outputs().make<std::vector<o2::MCCompLabel>>(Output{origin, "VERTICESMCTR", 0}, vertices.size());
      pc.outputs().make<std::vector<float>>(Output{origin, "VERTICESMCPUR", 0}, vertices.size(), 0.F);
    }
    LOGP(info, "{}: the timeframe at orbit {}: {} tracks ({} in a frame turned by pi), {} vertices, {} readout frames", Det::name, orbit, tracks.size(), turned, vertices.size(), trackROFs.size());
  }

  template <typename LayerOf>
  void runMFT(o2::framework::ProcessingContext& pc, gsl::span<const Record> records, const adaptor::ExportRows& exported, std::span<const std::uint32_t> clusterIndex, std::span<const o2::itsmft::ROFRecord> rofs, const adaptor::ClusterFrames& frames, std::span<const std::uint32_t> pixels, const ITSMFTInput& input, std::span<const FrameTiming> timings, std::uint32_t clock, const o2::itsmft::tracking::ROFTimingLayer& rofTiming, double bz, std::uint32_t orbit, const LayerOf& layerOf)
  {
    using o2::framework::Output;
    const auto& origin = detectorOrigin<Det>();
    auto& trackROFs = pc.outputs().make<std::vector<o2::itsmft::ROFRecord>>(Output{origin, "MFTTrackROF", 0}, rofs.begin(), rofs.end());
    auto& clusterIds = pc.outputs().make<std::vector<std::int32_t>>(Output{origin, "TRACKCLSID", 0});
    auto& tracks = pc.outputs().make<std::vector<o2::mft::TrackMFT>>(Output{origin, "TRACKS", 0});

    const auto length = static_cast<std::int32_t>(rofTiming.mROFLength);
    const auto delay = static_cast<std::int32_t>(rofTiming.mROFDelay);

    struct Converted {
      o2::mft::TrackMFT track;
      o2::MCCompLabel label;
      std::uint32_t record = 0;
      std::uint32_t frame = 0;
    };
    std::vector<Converted> converted;
    converted.reserve(records.size());
    std::uint32_t crossing = 0U;
    std::array<bool, TrackRefit<Det>::kMaxClusters> carried{};
    for (std::uint32_t track = 0; track < records.size(); ++track) {
      const auto& record = records[track];
      const auto rows = exported.of(track);
      auto& out = converted.emplace_back();
      out.record = track;
      const auto inner = toTrackParCovFwd(record.state, mGeometry->planeOf(record.state), bz, record.chi2);
      static_cast<o2::track::TrackParCovFwd&>(out.track) = inner;
      out.track.setOutParam(toTrackParCovFwd(record.outwardState, mGeometry->planeOf(record.outwardState), bz, record.outwardChi2));
      out.track.setCA(true);
      out.track.setNumberOfPoints(static_cast<std::int32_t>(rows.size()));
      if (mUseMC) {
        out.label = adaptor::trackLabel(rows, clusterIndex, input, std::span<bool>{carried.data(), rows.size()});
      }
      for (const auto row : rows) {
        out.track.setClusterSize(layerOf(row), static_cast<std::int32_t>(pixels[clusterIndex[row]]));
      }
      // Preserve the monolithic MFT's earliest-record convention. Per-layer
      // record numbers have different clocks: use the interval's lower edge
      // on the fastest layer's clock instead.
      if (mStaggered) {
        const auto time = adaptor::trackTime(record, rows, clusterIndex, frames, timings, layerOf);
        const float half = std::min(static_cast<float>(time.upper - time.lower) / 2.F, static_cast<float>(length) / 2.F);
        const float centre = static_cast<float>(time.lower + time.upper) / 2.F;
        out.frame = rofTiming.getROF(o2::its::TimeStamp(centre, half));
      } else {
        out.frame = adaptor::earliestRecord(rows, clusterIndex, frames);
        for (const auto row : rows) {
          if (frames.record[clusterIndex[row]] != out.frame) {
            ++crossing;
            break;
          }
        }
      }
    }
    if (mStaggered) {
      auto count = static_cast<std::uint32_t>(o2::constants::lhc::LHCMaxBunches / length) * static_cast<std::uint32_t>(mConditions->orbitsPerTimeframe());
      for (const auto& track : converted) {
        count = std::max(count, track.frame + 1U);
      }
      adaptor::fillClockRecords(trackROFs, count, length, delay, orbit);
    }
    std::ranges::stable_sort(converted, {}, &Converted::frame);

    std::vector<std::int32_t> entries(trackROFs.size() + 1U, 0);
    tracks.reserve(converted.size());
    for (auto& c : converted) {
      c.track.setExternalClusterIndexOffset(static_cast<std::int32_t>(clusterIds.size()));
      for (const auto row : exported.of(c.record)) { // innermost first
        clusterIds.push_back(input.externalIndex(clusterIndex[row]));
      }
      tracks.push_back(c.track);
      ++entries[c.frame];
    }
    std::exclusive_scan(entries.begin(), entries.end(), entries.begin(), 0);
    for (std::size_t i = 0; i < trackROFs.size(); ++i) {
      trackROFs[i].setFirstEntry(entries[i]);
      trackROFs[i].setNEntries(entries[i + 1] - entries[i]);
    }
    if (mUseMC) {
      auto& trackLabels = pc.outputs().make<std::vector<o2::MCCompLabel>>(Output{origin, "TRACKSMCTR", 0});
      trackLabels.reserve(converted.size());
      for (const auto& c : converted) {
        trackLabels.push_back(c.label);
      }
    }
    LOGP(info, "{}: the timeframe at orbit {}: {} tracks, {} readout frames; {}", Det::name, orbit, tracks.size(), trackROFs.size(),
         mStaggered ? std::format("clock layer {}", clock) : std::format("{} across readout frames, timed by the earlier", crossing));
  }

  bool mUseMC = false;
  bool mStaggered = false;
  bool mConfigurationPublished = false;
  std::shared_ptr<Conditions<Det>> mConditions;           ///< the run's geometry, field, frames and orbits per timeframe
  std::unique_ptr<const TrackingGeometry<Det>> mGeometry; ///< the planes the tracker's states are bound to
  /// The ITS's; none for the MFT.
  [[no_unique_address]] std::conditional_t<kITS, InnerMaterial, std::monostate> mInnerMaterial{};
  const o2::itsmft::TopologyDictionary* mDictionary = nullptr; ///< the CCDB cache's: the clusters' pixel counts
};

} // namespace adaptor

template <DetectorLayout Det>
o2::framework::DataProcessorSpec getAdaptorSpec(bool useMC, bool staggered)
{
  using namespace o2::framework;
  constexpr bool kITS = std::same_as<Det, detectors::ITS>;
  const auto origin = detectorOrigin<Det>();
  std::vector<InputSpec> inputs{
    InputSpec{"tracks", gDataOrigin, description<Det>(kTracks), 0, Lifetime::Timeframe},
    InputSpec{"trackOffsets", gDataOrigin, description<Det>(kTrackOffsets), 0, Lifetime::Timeframe},
    InputSpec{"trackReferences", gDataOrigin, description<Det>(kTrackReferences), 0, Lifetime::Timeframe},
    InputSpec{"clusterIndex", gDataOrigin, description<Det>(kMeasurements), static_cast<std::uint32_t>(MeasurementColumn::clusterIndex), Lifetime::Timeframe},
    InputSpec{"dictionary", origin, "CLUSDICT", 0, Lifetime::Condition, ccdbParamSpec(origin.template as<std::string>() + "/Calib/ClusterDictionary")}};
  addITSMFTClusterInputs(inputs, origin, useMC, staggered ? Detector<Det>::nLayers : 1);
  std::vector<OutputSpec> outputs{{origin, "TRACKS", 0, Lifetime::Timeframe}, {origin, "TRACKCLSID", 0, Lifetime::Timeframe}, {"META", adaptor::metaDescription<Det>(), 0, Lifetime::Sporadic}};
  if constexpr (kITS) {
    inputs.emplace_back("measurementGeometry", gDataOrigin, description<Det>(kMeasurementGeometry), 0, Lifetime::Timeframe);
    inputs.emplace_back("seedingVertices", gDataOrigin, description<Det>(kSeedingVertices), 0, Lifetime::Timeframe);
    inputs.emplace_back("selectedROFs", gDataOrigin, description<Det>(kSelectedROFs), 0, Lifetime::Timeframe);
    inputs.emplace_back("seedingContributors", gDataOrigin, description<Det>(kSeedingVertexContributors), 0, Lifetime::Timeframe);
    outputs.emplace_back(origin, "ITSTrackROF", 0, Lifetime::Timeframe);
    outputs.emplace_back(origin, "VERTICES", 0, Lifetime::Timeframe);
    outputs.emplace_back(origin, "VERTICESROF", 0, Lifetime::Timeframe);
    outputs.emplace_back(origin, "IRFRAMES", 0, Lifetime::Timeframe);
  } else {
    outputs.emplace_back(origin, "MFTTrackROF", 0, Lifetime::Timeframe);
  }
  if (useMC) {
    outputs.emplace_back(origin, "TRACKSMCTR", 0, Lifetime::Timeframe);
    if constexpr (kITS) {
      outputs.emplace_back(origin, "VERTICESMCTR", 0, Lifetime::Timeframe);
      outputs.emplace_back(origin, "VERTICESMCPUR", 0, Lifetime::Timeframe);
    }
  }
  const auto conditions = std::make_shared<Conditions<Det>>(inputs);
  if constexpr (kITS) {
    inputs.push_back(innerMaterialLutInput());
  }
  return DataProcessorSpec{
    .name = deviceName<Det>("adaptor"),
    .inputs = inputs,
    .outputs = outputs,
    .algorithm = AlgorithmSpec{adaptFromTask<adaptor::AdaptorTask<Det>>(useMC, staggered, conditions)},
  };
}

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_ADAPTORDEVICE_H_

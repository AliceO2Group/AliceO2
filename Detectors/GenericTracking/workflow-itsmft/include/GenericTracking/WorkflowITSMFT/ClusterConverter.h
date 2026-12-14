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

/// \file ClusterConverter.h
/// \brief The cluster converter of the ITS, ITS3 and the MFT, one format
///        (`o2::itsmft::CompClusterExt`): ITS.cxx's, MFT.cxx's and ITS3.cxx's.
///
/// What differs between them is how a stream's compact clusters are decoded
/// into local ones (Alice/Clusters.h), `ClusterDecoder`: the ITS's and the
/// MFT's here, with the detector's topology dictionary; ITS3's in its own
/// library (WorkflowITS3), with ITS3's dictionary and its tiles' orientation.

#ifndef GTRK_WORKFLOWITSMFT_CLUSTERCONVERTER_H_
#define GTRK_WORKFLOWITSMFT_CLUSTERCONVERTER_H_

#include "GenericTracking/Base/FrameTiming.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Alice/Clusters.h"
#include "GenericTracking/Workflow/ClusterConverterSpec.h"
#include "GenericTracking/Workflow/DataSpecs.h"
#include "GenericTracking/WorkflowITSMFT/Clusters.h"
#include "GenericTracking/WorkflowITSMFT/ConditionsITSMFT.h"
#include "GenericTracking/WorkflowITSMFT/ITSMFTInput.h"
#include "GenericTracking/WorkflowITSMFT/ITSROFSelection.h"
#include "GenericTracking/WorkflowITSMFT/Placement.h"

#include "DataFormatsITSMFT/TopologyDictionary.h"
#include "Framework/CCDBParamSpec.h"
#include "Framework/ConcreteDataMatcher.h"
#include "Framework/DataProcessorSpec.h"
#include "Framework/InputRecord.h"
#include "Framework/Logger.h"
#include "Framework/ProcessingContext.h"
#include "Framework/Task.h"
#include "Framework/TimingInfo.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace o2::gtrk::workflow
{

/// How \a Det's compact clusters become local ones: its condition inputs
/// (`addInputs`, `checkUpdates` at the top of the device's run,
/// `finaliseCCDB`), a stream's decode (the call) and the local x of our
/// sensor's origin (`xOrigin`, `toClusters`).
template <DetectorLayout Det>
class ClusterDecoder;

/// The ITS's and the MFT's: the detector's topology dictionary
/// (`<DET>/Calib/ClusterDictionary`).
template <DetectorLayout Det>
  requires std::same_as<Det, detectors::ITS> || std::same_as<Det, detectors::MFT>
class ClusterDecoder<Det>
{
 public:
  /// The active matrix's centre in ALICE's local x (Placement.h).
  [[nodiscard]] static double xOrigin() { return alice::kActiveCentreX; }

  static void addInputs(std::vector<o2::framework::InputSpec>& inputs)
  {
    const auto origin = detectorOrigin<Det>();
    inputs.emplace_back("dictionary", origin, "CLUSDICT", 0, o2::framework::Lifetime::Condition, o2::framework::ccdbParamSpec(origin.template as<std::string>() + "/Calib/ClusterDictionary"));
  }

  /// Delivers a new dictionary through finaliseCCDB. A member, as ITS3's,
  /// which builds its tiles here.
  void checkUpdates(o2::framework::ProcessingContext& pc) { pc.inputs().get<o2::itsmft::TopologyDictionary*>("dictionary"); }

  void finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj)
  {
    if (matcher == o2::framework::ConcreteDataMatcher(detectorOrigin<Det>(), "CLUSDICT", 0)) {
      mDictionary = static_cast<const o2::itsmft::TopologyDictionary*>(obj);
      LOGP(info, "{} topology dictionary from the CCDB: {} patterns", Det::name, mDictionary->getSize());
    }
  }

  [[nodiscard]] std::vector<alice::LocalCluster> operator()(const ITSMFTInput::Stream& stream) const { return alice::localClusters(stream.compact, stream.patterns, *mDictionary); }

 private:
  const o2::itsmft::TopologyDictionary* mDictionary = nullptr; ///< the CCDB cache's
};

/// O2's compact clusters of the ITS, ITS3 or the MFT, as the O2 cluster
/// reader publishes them -- ITS3's with the ITS's origin -- turned into
/// GTRK/<DET>CLUSTERS for the measurement producer and GTRK/<DET>CLUSMCTR
/// for the MC truth, with the detector's frames (`<DET>/Config/AlpideParam`,
/// ITS3's the ITS's). The order is O2's, so a measurement's cluster index
/// addresses streams concatenated in layer order. The ITS's also selects its
/// frames (ITSROFSelection.h).
template <DetectorLayout Det>
class ClusterConverterTask : public o2::framework::Task
{
 public:
  ClusterConverterTask(bool useMC, bool staggered, ITSTriggers triggers) : mUseMC(useMC), mStreams(staggered ? Detector<Det>::nLayers : 1), mTriggers(triggers) {}

  void finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj) final
  {
    if (matcher == o2::framework::ConcreteDataMatcher(Conditions<Det>::origin(), "ALPIDEPARAM", 0)) {
      return; // the CCDB fetch updates the singleton
    }
    mDecoder.finaliseCCDB(matcher, obj);
  }

  void run(o2::framework::ProcessingContext& pc) final
  {
    mDecoder.checkUpdates(pc);
    pc.inputs().get<AlpideParamOf<Det>*>("alpideParam");
    const auto input = readITSMFTInput(pc, mUseMC, mStreams);
    const auto orbit = pc.services().get<o2::framework::TimingInfo>().firstTForbit;
    const auto timings = Conditions<Det>::frameTiming();
    // One stream holds every layer, whose frames must then be alike.
    if (mStreams == 1 && std::ranges::any_of(timings, [&](const FrameTiming& timing) { return timing != timings.front(); })) {
      throw std::runtime_error(std::format("{}: staggered timing needs per-layer cluster input (--enable-its-staggering or --enable-mft-staggering)", Det::name));
    }
    const auto clusters = convertITSMFTInput(input, timings, orbit, ClusterDecoder<Det>::xOrigin(), mDecoder);
    std::size_t rofCount = 0U;
    for (const auto& stream : input.streams()) {
      rofCount += stream.rofs.size();
    }
    LOGP(info, "{}: {} clusters in {} readout frames from {} streams for the timeframe at orbit {}", Det::name, clusters.size(), rofCount, mStreams, orbit);
    if constexpr (std::same_as<Det, detectors::ITS>) {
      shipFrameMask(pc, selectFrames(pc, input, mTriggers));
    }
    const auto labels = mUseMC ? concatenateLabels(input) : ITSMFTInput::Labels{};
    publishClusters<Det>(pc, clusters, mUseMC ? &labels : nullptr);
  }

 private:
  bool mUseMC;
  std::int32_t mStreams;
  ITSTriggers mTriggers; ///< the ITS's frame selection's (ITSROFSelection.h)
  ClusterDecoder<Det> mDecoder;
};

/// The converter's device for the ITS, ITS3 or the MFT; the ITS's ships its
/// frame mask, selected with \a triggers (ITSROFSelection.h).
template <DetectorLayout Det>
o2::framework::DataProcessorSpec getITSMFTClusterConverterSpec(bool useMC, bool staggered, ITSTriggers triggers)
{
  using namespace o2::framework;
  const auto origin = Conditions<Det>::origin();
  std::vector<InputSpec> inputs;
  addITSMFTClusterInputs(inputs, origin, useMC, staggered ? Detector<Det>::nLayers : 1);
  ClusterDecoder<Det>::addInputs(inputs);
  inputs.emplace_back("alpideParam", origin, "ALPIDEPARAM", 0, Lifetime::Condition, ccdbParamSpec(origin.template as<std::string>() + "/Config/AlpideParam"));
  if constexpr (std::same_as<Det, detectors::ITS>) {
    addFrameSelectionInputs(inputs, triggers);
  }
  const auto outputs = [&] {
    if constexpr (std::same_as<Det, detectors::ITS>) {
      auto withMask = clusterConverterOutputs<Det>(useMC);
      addFrameMaskOutputs(withMask);
      return withMask;
    } else {
      return clusterConverterOutputs<Det>(useMC);
    }
  }();
  return DataProcessorSpec{
    .name = deviceName<Det>("cluster-converter"),
    .inputs = inputs,
    .outputs = outputs,
    .algorithm = AlgorithmSpec{adaptFromTask<ClusterConverterTask<Det>>(useMC, staggered, triggers)},
    .options = Options{},
  };
}

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOWITSMFT_CLUSTERCONVERTER_H_

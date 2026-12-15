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

/// @file   EntropyEncoderSpec.cxx
/// @author Michael Lettrich, Matthias Richter
/// @since  2020-01-16
/// @brief  ProcessorSpec for the TPC cluster entropy encoding

#include "TPCWorkflow/EntropyEncoderSpec.h"
#include "DataFormatsTPC/CompressedClusters.h"
#include "DataFormatsTPC/ZeroSuppression.h"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/CCDBParamSpec.h"
#include "Headers/DataHeader.h"
#include "TPCReconstruction/TPCFastTransformHelperO2.h"
#include "GPUO2InterfaceConfiguration.h"
#include "GPUO2InterfaceUtils.h"
#include "GPUParam.h"
#include "DataFormatsTPC/ClusterNative.h"
#include "TPCClusterDecompressionFilter.inc"
#include "TPCCalibration/VDriftHelper.h"
#include "DetectorsBase/GRPGeomHelper.h"

using namespace o2::framework;
using namespace o2::header;
using namespace o2::base;

namespace o2
{
namespace tpc
{
EntropyEncoderSpec::~EntropyEncoderSpec() = default;

EntropyEncoderSpec::EntropyEncoderSpec(bool fromFile, bool selIR, std::shared_ptr<o2::base::GRPGeomRequest> pgg, const std::string& ctfdictOpt) : mCTFCoder(o2::ctf::CTFCoderBase::OpType::Encoder, ctfdictOpt), mFromFile(fromFile), mSelIR(selIR)
{
  if (mSelIR) {
    mGRPRequest = pgg;
    GRPGeomHelper::instance().setRequest(mGRPRequest);
  }
  mTimer.Stop();
  mTimer.Reset();
}

void EntropyEncoderSpec::finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj)
{
  if (mCTFCoder.finaliseCCDB<CTF>(matcher, obj)) {
    return;
  }
  if (mSelIR && mTPCVDriftHelper->accountCCDBInputs(matcher, obj)) {
    return;
  }
  if (mSelIR && GRPGeomHelper::instance().finaliseCCDB(matcher, obj)) {
    return;
  }
}

void EntropyEncoderSpec::init(o2::framework::InitContext& ic)
{
  mCTFCoder.init<CTF>(ic);
  mCTFCoder.setCombineColumns(!ic.options().get<bool>("no-ctf-columns-combining"));

  mFastTransform = std::move(TPCFastTransformHelperO2::instance()->create(0));

  mParam = GPUO2InterfaceUtils::getFullParam(0.f, 0, &mConfig, &mConfParam, &mAutoContinuousMaxTimeBin);

  if (mSelIR) {
    mTPCVDriftHelper.reset(new VDriftHelper);
  }

  mNThreads = ic.options().get<unsigned int>("nThreads-tpc-encoder");
  mMaxZ = ic.options().get<float>("irframe-clusters-maxz");
  mMaxEta = ic.options().get<float>("irframe-clusters-maxeta");

  mEtaFactor = 1.f / (tanf(2 * atanf(expf(-mMaxEta))));
}

void EntropyEncoderSpec::run(ProcessingContext& pc)
{
  if (mSelIR) {
    GRPGeomHelper::instance().checkUpdates(pc);
    if (GRPGeomHelper::instance().getGRPECS()->isDetReadOut(o2::detectors::DetID::TPC) && mConfParam->tpcTriggeredMode ^ !GRPGeomHelper::instance().getGRPECS()->isDetContinuousReadOut(o2::detectors::DetID::TPC)) {
      LOG(fatal) << "configKeyValue tpcTriggeredMode does not match GRP isDetContinuousReadOut(TPC) setting";
    }

    mConfig->configGRP.grpContinuousMaxTimeBin = GPUO2InterfaceUtils::getTpcMaxTimeBinFromNHbf(GRPGeomHelper::instance().getGRPECS()->getNHBFPerTF());
    mConfig->configGRP.solenoidBzNominalGPU = GPUO2InterfaceUtils::getNominalGPUBz(*GRPGeomHelper::instance().getGRPMagField());
    mParam->UpdateSettings(&mConfig->configGRP);

    mTPCVDriftHelper->extractCCDBInputs(pc);
    if (mTPCVDriftHelper->isUpdated()) {
      TPCFastTransformHelperO2::instance()->updateCalibration(*mFastTransform, 0, mTPCVDriftHelper->getVDriftObject().corrFact, mTPCVDriftHelper->getVDriftObject().refVDrift, mTPCVDriftHelper->getVDriftObject().getTimeOffset());
    }
  }

  mCTFCoder.updateTimeDependentParams(pc, true);

  CompressedClusters clusters;
  static o2::tpc::detail::TriggerInfo trigComp;

  if (mFromFile) {
    auto tmp = pc.inputs().get<CompressedClustersROOT*>("input");
    if (tmp == nullptr) {
      LOG(error) << "invalid input";
      return;
    }
    clusters = *tmp;
  } else {
    auto tmp = pc.inputs().get<CompressedClustersFlat*>("input");
    if (tmp == nullptr) {
      LOG(error) << "invalid input";
      return;
    }
    clusters = *tmp;
  }
  auto triggers = pc.inputs().get<gsl::span<o2::tpc::TriggerInfoDLBZS>>("trigger");
  auto cput = mTimer.CpuTime();
  mTimer.Start(false);
  auto& buffer = pc.outputs().make<std::vector<o2::ctf::BufferType>>(Output{"TPC", "CTFDATA", 0});
  std::vector<bool> rejectHits, rejectTracks, rejectTrackHits, rejectTrackHitsReduced;
  CompressedClusters clustersFiltered = clusters;
  std::vector<std::pair<std::vector<unsigned int>, std::vector<unsigned short>>> tmpBuffer;

  // prepare trigger info
  trigComp.clear();
  for (const auto& trig : triggers) {
    for (int it = 0; it < o2::tpc::TriggerWordDLBZS::MaxTriggerEntries; it++) {
      if (trig.triggerWord.isValid(it)) {
        trigComp.deltaOrbit.push_back(trig.orbit);
        trigComp.deltaBC.push_back(trig.triggerWord.getTriggerBC(it));
        trigComp.triggerType.push_back(trig.triggerWord.getTriggerType(it));
      } else {
        break;
      }
    }
  }

  if (mSelIR) {
    mCTFCoder.setSelectedIRFrames(pc.inputs().get<gsl::span<o2::dataformats::IRFrame>>("selIRFrames"));
    auto chkFunc = [&](const o2::InteractionRecord& chkVal, float chkExt) { return mCTFCoder.getIRFramesSelector().check(o2::dataformats::IRFrame(chkVal, chkVal + 1), chkExt, 0) < 0; };
    const auto& tinfo = pc.services().get<o2::framework::TimingInfo>();
    o2::gpu::TPCClusterDecompressionFilter::runFilter(*mParam, *mFastTransform, clusters, clustersFiltered, rejectHits, rejectTracks, rejectTrackHits, rejectTrackHitsReduced, tmpBuffer, mNThreads, tinfo.firstTForbit, chkFunc, mEtaFactor, mMaxZ);
  }

  // transform trigger info to differential form
  uint32_t prevOrbit = -1;
  uint16_t prevBC = -1;
  if (trigComp.triggerType.size()) {
    prevOrbit = trigComp.firstOrbit = trigComp.deltaOrbit[0];
    prevBC = trigComp.deltaBC[0];
    trigComp.deltaOrbit[0] = 0;
    for (size_t it = 1; it < trigComp.triggerType.size(); it++) {
      if (trigComp.deltaOrbit[it] == prevOrbit) {
        auto bc = trigComp.deltaBC[it];
        trigComp.deltaBC[it] -= prevBC;
        prevBC = bc;
        trigComp.deltaOrbit[it] = 0;
      } else {
        auto orb = trigComp.deltaOrbit[it];
        trigComp.deltaOrbit[it] -= prevOrbit;
        prevOrbit = orb;
      }
    }
  }

  auto iosize = mCTFCoder.encode(buffer, clusters, clustersFiltered, trigComp, mSelIR ? &rejectHits : nullptr, mSelIR ? &rejectTracks : nullptr, mSelIR ? &rejectTrackHits : nullptr, mSelIR ? &rejectTrackHitsReduced : nullptr);
  pc.outputs().snapshot({"ctfrep", 0}, iosize);
  mTimer.Stop();
  if (mSelIR) {
    mCTFCoder.getIRFramesSelector().clear();
  }
  LOG(info) << iosize.asString() << " in " << mTimer.CpuTime() - cput << " s";
}

void EntropyEncoderSpec::endOfStream(EndOfStreamContext& ec)
{
  LOGF(info, "TPC Entropy Encoding total timing: Cpu: %.3e Real: %.3e s in %d slots",
       mTimer.CpuTime(), mTimer.RealTime(), mTimer.Counter() - 1);
}

DataProcessorSpec getEntropyEncoderSpec(bool inputFromFile, bool selIR, const std::string& ctfdictOpt, uint32_t compClustersFlatSubspec)
{
  std::vector<InputSpec> inputs;
  header::DataDescription inputType = inputFromFile ? header::DataDescription("COMPCLUSTERS") : header::DataDescription("COMPCLUSTERSFLAT");
  inputs.emplace_back("input", "TPC", inputType, inputFromFile ? 0 : compClustersFlatSubspec, Lifetime::Timeframe);
  inputs.emplace_back("trigger", "TPC", "TRIGGERWORDS", 0, Lifetime::Timeframe);

  if (ctfdictOpt.empty() || ctfdictOpt == "ccdb") {
    inputs.emplace_back("ctfdict", "TPC", "CTFDICT", 0, Lifetime::Condition, ccdbParamSpec("TPC/Calib/CTFDictionaryTree"));
  }

  std::shared_ptr<o2::base::GRPGeomRequest> ggreq;
  if (selIR) {
    inputs.emplace_back("selIRFrames", "CTF", "SELIRFRAMES", 0, Lifetime::Timeframe);
    ggreq = std::make_shared<o2::base::GRPGeomRequest>(false, true, false, true, false, o2::base::GRPGeomRequest::None, inputs, true);
    o2::tpc::VDriftHelper::requestCCDBInputs(inputs);
  }
  return DataProcessorSpec{
    "tpc-entropy-encoder", // process id
    inputs,
    Outputs{{"TPC", "CTFDATA", 0, Lifetime::Timeframe},
            {{"ctfrep"}, "TPC", "CTFENCREP", 0, Lifetime::Timeframe}},
    AlgorithmSpec{adaptFromTask<EntropyEncoderSpec>(inputFromFile, selIR, ggreq, ctfdictOpt)},
    Options{{"no-ctf-columns-combining", VariantType::Bool, false, {"Do not combine correlated columns in CTF"}},
            {"irframe-margin-bwd", VariantType::UInt32, 0u, {"margin in BC to add to the IRFrame lower boundary when selection is requested"}},
            {"irframe-margin-fwd", VariantType::UInt32, 0u, {"margin in BC to add to the IRFrame upper boundary when selection is requested"}},
            {"irframe-clusters-maxeta", VariantType::Float, 1.5f, {"Max eta for non-assigned clusters"}},
            {"irframe-clusters-maxz", VariantType::Float, 25.f, {"Max z for non assigned clusters (combined with maxeta)"}},
            {"mem-factor", VariantType::Float, 1.f, {"Memory allocation margin factor"}},
            {"nThreads-tpc-encoder", VariantType::UInt32, 1u, {"number of threads to use for decoding"}},
            {"ans-version", VariantType::String, {"version of ans entropy coder implementation to use"}}}};
}
} // namespace tpc
} // namespace o2

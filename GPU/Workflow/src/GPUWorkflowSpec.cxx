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

/// @file   GPUWorkflowSpec.cxx
/// @author Matthias Richter, David Rohr
/// @since  2018-04-18
/// @brief  Processor spec for running TPC CA tracking

#include "GPUO2ConfigurableParam.h"
#include "GPUWorkflow/GPUWorkflowSpec.h"
#include "Headers/DataHeader.h"
#include "Framework/DeviceSpec.h"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/Logger.h"
#include "Framework/CallbackService.h"
#include "Framework/CCDBParamSpec.h"
#include "DataFormatsTPC/CompressedClusters.h"
#include "DataFormatsTPC/RawDataTypes.h"
#include "DataFormatsGlobalTracking/TrackTuneParams.h"
#include "DetectorsBase/MatLayerCylSet.h"
#include "DetectorsBase/Propagator.h"
#include "DetectorsRaw/HBFUtils.h"
#include "DetectorsBase/GRPGeomHelper.h"
#include "CommonUtils/NameConf.h"
#include "GPUO2InterfaceConfiguration.h"
#include "utils/stdfilelock.h"
#include "GPUO2InterfaceQA.h"
#include "GPUO2Interface.h"
#include "GPUO2InterfaceUtils.h"
#include "ORTRootSerializer.h"
#include "GPUNewCalibValues.h"
#include "display/GPUDisplayInterface.h"
#include "TPCBase/Sector.h"
#include "TPCBase/Utils.h"
#include "TPCCalibration/VDriftHelper.h"
#include "TPCBaseRecSim/DeadChannelMapCreator.h"
#include "TRDBase/Geometry.h"
#include "TRDBase/GeometryFlat.h"
#include "GPUTRDRecoParam.h"
#include "ITSBase/GeometryTGeo.h"
#include "ITSMFTTracking/ITSTrackingConfigParam.h"
#include "GPUWorkflowInternal.h"
#include "GPUDataTypesQA.h"
#include "TPCBaseRecSim/CDBTypes.h"
#include "TPCBase/FEEConfig.h"

// For calibObjectStructTPC, ideally should be done in a better way, but have no idea how
#include "TPCFastTransformPOD.h"
#include "TPCPadGainCalib.h"
#include "CalibdEdxContainer.h"
#include "TPCZSLinkMapping.h"

#include <TStopwatch.h>
#include <TMap.h>
#include <TObjString.h>

#include <memory>
#include <vector>
#include <iomanip>
#include <stdexcept>
#include <regex>
#include <chrono>
#include <unordered_set>
#include <span>
#include <format>
#include <array>
#include <cstddef>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

using namespace o2::framework;
using namespace o2::header;
using namespace o2::gpu;
using namespace o2::base;
using namespace o2::dataformats;
using namespace o2::gpu::gpurecoworkflow_internals;

GPURecoWorkflowSpec::GPURecoWorkflowSpec(GPURecoWorkflowSpec::CompletionPolicyData* policyData, Config const& specconfig, std::vector<int32_t> const& tpcsectors, uint64_t tpcSectorMask, std::shared_ptr<o2::base::GRPGeomRequest>& ggr, std::function<bool(o2::framework::DataProcessingHeader::StartTime)>** gPolicyOrder) : o2::framework::Task(), mPolicyData(policyData), mTPCSectorMask(tpcSectorMask), mTPCSectors(tpcsectors), mSpecConfig(specconfig), mGGR(ggr)
{
  if (mSpecConfig.outputCAClusters && !mSpecConfig.caClusterer && !mSpecConfig.decompressTPC && !mSpecConfig.useFilteredOutputSpecs) {
    throw std::runtime_error("inconsistent configuration: cluster output is only possible if CA clusterer or CompCluster decompression is activated");
  }

  mConfig.reset(new GPUO2InterfaceConfiguration);
  mConfParam.reset(new GPUSettingsO2);
  mTFSettings.reset(new GPUSettingsTF);
  mTimer.reset(new TStopwatch);
  mPipeline.reset(new GPURecoWorkflowSpec_PipelineInternals);

  if (mSpecConfig.enableDoublePipeline == 1 && gPolicyOrder) {
    *gPolicyOrder = &mPolicyOrder;
  }
}

GPURecoWorkflowSpec::~GPURecoWorkflowSpec() = default;
GPURecoWorkflowSpec::calibObjectStructTPC::calibObjectStructTPC() = default;
GPURecoWorkflowSpec::calibObjectStructTPC::calibObjectStructTPC(calibObjectStructTPC&&) = default;
GPURecoWorkflowSpec::calibObjectStructTPC::~calibObjectStructTPC() = default;

void GPURecoWorkflowSpec::init(InitContext& ic)
{
  GRPGeomHelper::instance().setRequest(mGGR);
  GPUO2InterfaceConfiguration& config = *mConfig.get();

  // Create configuration object and fill settings
  mConfig->configGRP.solenoidBzNominalGPU = 0;
  mTFSettings->hasSimStartOrbit = 1;
  auto& hbfu = o2::raw::HBFUtils::Instance();
  mTFSettings->simStartOrbit = hbfu.getFirstIRofTF(o2::InteractionRecord(0, hbfu.orbitFirstSampled)).orbit;

  *mConfParam = mConfig->ReadConfigurableParam();

  if (mConfParam->display) {
    mDisplayFrontend.reset(GPUDisplayFrontendInterface::getFrontend(mConfig->configDisplay.displayFrontend.c_str()));
    mConfig->configProcessing.eventDisplay = mDisplayFrontend.get();
    if (mConfig->configProcessing.eventDisplay != nullptr) {
      LOG(info) << "Event display enabled";
    } else {
      throw std::runtime_error("GPU Event Display frontend could not be created!");
    }
  }
  if (mSpecConfig.decompressTPC && mSpecConfig.tpcSelIRFrames) {
    initFunctionCTFFilter(ic);
  }
  if (mSpecConfig.enableDoublePipeline) {
    mConfig->configProcessing.doublePipeline = 1;
  }

  mAutoSolenoidBz = mConfParam->solenoidBzNominalGPU == -1e6f;
  mAutoContinuousMaxTimeBin = mConfig->configGRP.grpContinuousMaxTimeBin < 0;
  if (mAutoContinuousMaxTimeBin) {
    mConfig->configGRP.grpContinuousMaxTimeBin = GPUO2InterfaceUtils::getTpcMaxTimeBinFromNHbf(mConfParam->overrideNHbfPerTF ? mConfParam->overrideNHbfPerTF : 256);
  }
  if (mConfig->configProcessing.deviceNum == -2) {
    int32_t myId = ic.services().get<const o2::framework::DeviceSpec>().inputTimesliceId;
    int32_t idMax = ic.services().get<const o2::framework::DeviceSpec>().maxInputTimeslices;
    mConfig->configProcessing.deviceNum = myId;
    LOG(info) << "GPU device number selected from pipeline id: " << myId << " / " << idMax;
  }
  if (mConfig->configProcessing.debugLevel >= 3 && mVerbosity == 0) {
    mVerbosity = 1;
  }
  mConfig->configProcessing.runMC = mSpecConfig.processMC;
  if (mSpecConfig.outputQA) {
    if (!mSpecConfig.processMC && !mConfig->configQA.clusterRejectionHistograms) {
      throw std::runtime_error("Need MC information to create QA plots");
    }
    if (!mSpecConfig.processMC) {
      mConfig->configQA.noMC = true;
    }
    mConfig->configQA.shipToQC = true;
    if (!mConfig->configProcessing.runQA) {
      mConfig->configQA.enableLocalOutput = false;
      mQATaskMask = (mSpecConfig.processMC ? gpudatatypes::gpuqa::tasksAllMC : gpudatatypes::gpuqa::tasksNone) | (mConfig->configQA.clusterRejectionHistograms ? gpudatatypes::gpuqa::taskClusterCounts : gpudatatypes::gpuqa::tasksNone);
      mConfig->configProcessing.runQA = -mQATaskMask;
    }
  }
  mConfig->configInterface.outputToExternalBuffers = true;
  const bool runTracking = mSpecConfig.outputTracks || mSpecConfig.outputCompClustersRoot || mSpecConfig.outputCompClustersFlat;

  // Configure the "GPU workflow" i.e. which steps we run on the GPU (or CPU)
  if (runTracking) {
    mConfig->configWorkflow.steps.set(gpudatatypes::RecoStep::TPCConversion,
                                      gpudatatypes::RecoStep::TPCSectorTracking,
                                      gpudatatypes::RecoStep::TPCMerging);
    mConfig->configWorkflow.outputs.set(gpudatatypes::InOutType::TPCMergedTracks);
  }
  GPUO2Interface::ApplySyncSettings(mConfig->configProcessing, mConfig->configReconstruction, mConfig->configWorkflow.steps, mConfParam->synchronousProcessing > 0, mConfParam->synchronousProcessing < 0, runTracking ? mConfParam->rundEdx : -2);

  if (mSpecConfig.outputCompClustersRoot || mSpecConfig.outputCompClustersFlat) {
    mConfig->configWorkflow.steps.setBits(gpudatatypes::RecoStep::TPCCompression, true);
    mConfig->configWorkflow.outputs.setBits(gpudatatypes::InOutType::TPCCompressedClusters, true);
  }
  mConfig->configWorkflow.inputs.set(gpudatatypes::InOutType::TPCClusters);
  if (mSpecConfig.caClusterer) { // Override some settings if we have raw data as input
    mConfig->configWorkflow.inputs.set(gpudatatypes::InOutType::TPCRaw);
    mConfig->configWorkflow.steps.setBits(gpudatatypes::RecoStep::TPCClusterFinding, true);
    mConfig->configWorkflow.outputs.setBits(gpudatatypes::InOutType::TPCClusters, true);
  }
  if (mSpecConfig.decompressTPC) {
    mConfig->configWorkflow.steps.setBits(gpudatatypes::RecoStep::TPCCompression, false);
    mConfig->configWorkflow.steps.setBits(gpudatatypes::RecoStep::TPCDecompression, true);
    mConfig->configWorkflow.inputs.set(gpudatatypes::InOutType::TPCCompressedClusters);
    mConfig->configWorkflow.outputs.setBits(gpudatatypes::InOutType::TPCClusters, true);
    mConfig->configWorkflow.outputs.setBits(gpudatatypes::InOutType::TPCCompressedClusters, false);
    if (mTPCSectorMask != 0xFFFFFFFFF) {
      throw std::invalid_argument("Cannot run TPC decompression with a sector mask");
    }
  }
  if (mSpecConfig.runTRDTracking) {
    mConfig->configWorkflow.inputs.setBits(gpudatatypes::InOutType::TRDTracklets, true);
    mConfig->configWorkflow.steps.setBits(gpudatatypes::RecoStep::TRDTracking, true);
  }
  if (mSpecConfig.runITSTracking) {
    mConfig->configWorkflow.inputs.setBits(gpudatatypes::InOutType::ITSClusters, true);
    mConfig->configWorkflow.outputs.setBits(gpudatatypes::InOutType::ITSTracks, true);
    mConfig->configWorkflow.steps.setBits(gpudatatypes::RecoStep::ITSTracking, true);
  }
  if (mSpecConfig.outputSharedClusterMap) {
    mConfig->configProcessing.outputSharedClusterMap = true;
  }
  if (!mSpecConfig.outputTracks) {
    mConfig->configProcessing.createO2Output = 0; // Disable O2 TPC track format output if no track output requested
  }
  mConfig->configWorkflow.steps.setBits(gpudatatypes::RecoStep::TPCTriggerHandling, mSpecConfig.tpcTriggerHandling);

  if (mConfParam->transformationFile.size() || mConfParam->transformationSCFile.size()) {
    LOG(fatal) << "Deprecated configurable param options GPU_global.transformationFile or transformationSCFile used\n"
               << "Instead, link the corresponding file as <somedir>/TPC/Calib/CorrectionMap/snapshot.root and use it via\n"
               << "--condition-remap file://<somdir>=TPC/Calib/CorrectionMap option";
  }
  /* if (config.configProcessing.doublePipeline && ic.services().get<ThreadPool>().poolSize != 2) {
    throw std::runtime_error("double pipeline requires exactly 2 threads");
  } */
  if (config.configProcessing.doublePipeline && (mSpecConfig.readTRDtracklets || mSpecConfig.runITSTracking || !(mSpecConfig.zsOnTheFly || mSpecConfig.zsDecoder))) {
    LOG(fatal) << "GPU two-threaded pipeline works only with TPC-only processing, and with ZS input";
  }

  if (mSpecConfig.enableDoublePipeline != 2) {
    mGPUReco = std::make_unique<GPUO2Interface>();

    // initialize TPC calib objects
    initFunctionTPCCalib(ic);

    // mConfig->configCalib.buffer = mCalibObjects.mBuffer; // TODO WRONG
    if (mConfig->configCalib.fastTransform == nullptr) {
      throw std::invalid_argument("GPU workflow: initialization of the TPC transformation failed");
    }

    if (mConfParam->matLUTFile.size()) {
      LOGP(info, "Loading matlut file {}", mConfParam->matLUTFile.c_str());
      mConfig->configCalib.matLUT = o2::base::MatLayerCylSet::loadFromFile(mConfParam->matLUTFile.c_str());
      if (mConfig->configCalib.matLUT == nullptr) {
        LOGF(fatal, "Error loading matlut file");
      }
    } else if (mConfig->configProcessing.lateO2MatLutProvisioningSize <= 0) {
      mConfig->configProcessing.lateO2MatLutProvisioningSize = 55 * 1024 * 1024;
    }

    if (mSpecConfig.readTRDtracklets) {
      mTRDGeometry = std::make_unique<o2::trd::GeometryFlat>();
      mConfig->configCalib.trdGeometry = mTRDGeometry.get();

      mTRDRecoParam = std::make_unique<GPUTRDRecoParam>();
      mConfig->configCalib.trdRecoParam = mTRDRecoParam.get();
    }

    mConfig->configProcessing.willProvideO2PropagatorLate = true;
    mConfig->configProcessing.o2PropagatorUseGPUField = true;
    if (mConfig->configReconstruction.tpc.trackReferenceX == 1000.f) {
      mConfig->configReconstruction.tpc.trackReferenceX = 83.f;
    }

    if (mConfParam->printSettings && (mConfParam->printSettings > 1 || ic.services().get<const o2::framework::DeviceSpec>().inputTimesliceId == 0)) {
      mConfig->configProcessing.printSettings = true;
      if (mConfParam->printSettings > 1) {
        mConfig->PrintParam();
      }
    }

    // Configuration is prepared, initialize the tracker.
    if (mGPUReco->Initialize(config) != 0) {
      throw std::invalid_argument("GPU Reconstruction initialization failed");
    }
    if (mSpecConfig.outputQA) {
      mQA = std::make_unique<GPUO2InterfaceQA>(mConfig.get());
    }
    if (mSpecConfig.outputErrorQA) {
      mGPUReco->setErrorCodeOutput(&mErrorQA);
    }

    // initialize ITS
    if (mSpecConfig.runITSTracking) {
      initFunctionITS(ic);
    }
  }

  if (mSpecConfig.enableDoublePipeline) {
    initPipeline(ic);
    if (mConfParam->dump >= 2) {
      LOG(fatal) << "Cannot use dump-only mode with multi-threaded pipeline";
    }
  }

  auto& callbacks = ic.services().get<CallbackService>();
  callbacks.set<CallbackService::Id::RegionInfoCallback>([this](fair::mq::RegionInfo const& info) {
    if (info.size == 0) {
      return;
    }
    if (mSpecConfig.enableDoublePipeline) {
      std::lock_guard lk(mPipeline->regionInfoMutex);
      mRegionInfos.emplace_back(info);
    }
    if (mSpecConfig.enableDoublePipeline == 2) {
      return;
    }
    if (mConfParam->registerSelectedSegmentIds != -1 && info.managed && info.id != (uint32_t)mConfParam->registerSelectedSegmentIds) {
      return;
    }
    std::optional<stdfilelock> memRegLock;
    if (mConfParam->mutexMemReg) {
      memRegLock.emplace("/tmp/o2_gpu_memlock_mutex.lock");
    }
    std::chrono::time_point<std::chrono::high_resolution_clock> start, end;
    if (mConfParam->benchmarkMemoryRegistration) {
      start = std::chrono::high_resolution_clock::now();
    }
    if (mGPUReco->registerMemoryForGPU(info.ptr, info.size)) {
      throw std::runtime_error("Error registering memory for GPU");
    }
    if (mConfParam->benchmarkMemoryRegistration) {
      end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> elapsed_seconds = end - start;
      LOG(info) << "Memory registration time (0x" << info.ptr << ", " << info.size << " bytes): " << elapsed_seconds.count() << " s";
    }
    memRegLock.reset();
  });

  mTimer->Stop();
  mTimer->Reset();
}

void GPURecoWorkflowSpec::stop()
{
  LOGF(info, "GPU Reconstruction total timing: Cpu: %.3e Real: %.3e s in %d slots", mTimer->CpuTime(), mTimer->RealTime(), mTimer->Counter() - 1);
  handlePipelineStop();
}

void GPURecoWorkflowSpec::endOfStream(EndOfStreamContext& ec)
{
  if (mSpecConfig.runITSTracking) {
    endOfStreamITS();
  }
  handlePipelineEndOfStream(ec);
}

void GPURecoWorkflowSpec::finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj)
{
  if (mSpecConfig.enableDoublePipeline != 2) {
    finaliseCCDBTPC(matcher, obj);
    if (mSpecConfig.runITSTracking) {
      finaliseCCDBITS(matcher, obj);
    }
  }
  if (GRPGeomHelper::instance().finaliseCCDB(matcher, obj)) {
    mGRPGeomUpdated = true;
    return;
  }
}

void GPURecoWorkflowSpec::cleanOldCalibsTPCPtrs(calibObjectStructTPC& oldCalibObjects)
{
  if (mOldCalibObjects.size() > 0) {
    mOldCalibObjects.pop();
  }
  mOldCalibObjects.emplace(std::move(oldCalibObjects));
}

void GPURecoWorkflowSpec::storeConfigs(ProcessingContext& pc)
{
  // TPC ConfigurableCarams are somewhat special, need to construct by hand
  o2::conf::ConfigurableParam::write(o2::base::NameConf::getConfigOutputFileName(pc.services().get<const o2::framework::DeviceSpec>().name, "rec_tpc"), "GPU_rec_tpc,GPU_rec,GPU_proc_param,GPU_proc,GPU_global,trackTuneParams");
  TMap md;
  md.SetOwnerKeyValue();
  md.Add(new TObjString(o2::gpu::internal::GPUConfigurableParamGPUSettingsRecTPC::Instance().getName().c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(o2::gpu::internal::GPUConfigurableParamGPUSettingsRecTPC::Instance().getName()).c_str()));
  md.Add(new TObjString(o2::gpu::internal::GPUConfigurableParamGPUSettingsRec::Instance().getName().c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(o2::gpu::internal::GPUConfigurableParamGPUSettingsRec::Instance().getName()).c_str()));
  md.Add(new TObjString(o2::gpu::internal::GPUConfigurableParamGPUSettingsProcessingParam::Instance().getName().c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(o2::gpu::internal::GPUConfigurableParamGPUSettingsProcessingParam::Instance().getName()).c_str()));
  md.Add(new TObjString(o2::gpu::internal::GPUConfigurableParamGPUSettingsProcessing::Instance().getName().c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(o2::gpu::internal::GPUConfigurableParamGPUSettingsProcessing::Instance().getName()).c_str()));
  md.Add(new TObjString(o2::gpu::internal::GPUConfigurableParamGPUSettingsO2::Instance().getName().c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(o2::gpu::internal::GPUConfigurableParamGPUSettingsO2::Instance().getName()).c_str()));
  md.Add(new TObjString(o2::globaltracking::TrackTuneParams::Instance().getName().c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(o2::globaltracking::TrackTuneParams::Instance().getName()).c_str()));
  if (mSpecConfig.runITSTracking) {
    const auto& vtconf = o2::its::VertexerParamConfig::Instance();
    const auto& trconf = o2::its::TrackerParamConfig::Instance();
    o2::conf::ConfigurableParam::write(o2::base::NameConf::getConfigOutputFileName(pc.services().get<const o2::framework::DeviceSpec>().name, vtconf.getName()), vtconf.getName());
    o2::conf::ConfigurableParam::write(o2::base::NameConf::getConfigOutputFileName(pc.services().get<const o2::framework::DeviceSpec>().name, trconf.getName()), trconf.getName());
    md.Add(new TObjString(vtconf.getName().c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(vtconf.getName()).c_str()));
    md.Add(new TObjString(trconf.getName().c_str()), new TObjString(o2::conf::ConfigurableParam::asJSON(trconf.getName()).c_str()));
  }
  pc.outputs().snapshot(Output{"META", "GPUTRACKER", 0}, md);
}

void GPURecoWorkflowSpec::doCalibUpdates(o2::framework::ProcessingContext& pc, calibObjectStructTPC& oldCalibObjects)
{
  GPUCalibObjectsConst newCalibObjects;
  GPUNewCalibValues newCalibValues;
  // check for updates of TPC calibration objects
  bool needCalibUpdate = false;
  if (mGRPGeomUpdated) {
    mGRPGeomUpdated = false;
    needCalibUpdate = true;

    if (mSpecConfig.runITSTracking && !mITSGeometryCreated) {
      o2::its::GeometryTGeo* geom = o2::its::GeometryTGeo::Instance();
      geom->fillMatrixCache(o2::math_utils::bit2Mask(o2::math_utils::TransformType::T2L, o2::math_utils::TransformType::T2GRot, o2::math_utils::TransformType::T2G));
      mITSGeometryCreated = true;
    }

    if (mAutoSolenoidBz) {
      newCalibValues.newSolenoidField = true;
      newCalibValues.solenoidField = mConfig->configGRP.solenoidBzNominalGPU = GPUO2InterfaceUtils::getNominalGPUBz(*GRPGeomHelper::instance().getGRPMagField());
      // Propagator::Instance()->setBz(newCalibValues.solenoidField); // Take value from o2::Propagator::UpdateField from GRPGeomHelper
      LOG(info) << "Updating solenoid field " << newCalibValues.solenoidField;
    }
    if (mAutoContinuousMaxTimeBin) {
      newCalibValues.newContinuousMaxTimeBin = true;
      newCalibValues.continuousMaxTimeBin = mConfig->configGRP.grpContinuousMaxTimeBin = GPUO2InterfaceUtils::getTpcMaxTimeBinFromNHbf(mTFSettings->nHBFPerTF);
      LOG(info) << "Updating max time bin " << newCalibValues.continuousMaxTimeBin << " (" << mTFSettings->nHBFPerTF << " orbits)";
    }

    if (!mPropagatorInstanceCreated) {
      newCalibObjects.o2Propagator = mConfig->configCalib.o2Propagator = Propagator::Instance();
      if (mConfig->configProcessing.o2PropagatorUseGPUField) {
        mGPUReco->UseGPUPolynomialFieldInPropagator(Propagator::Instance());
      }
      mPropagatorInstanceCreated = true;
    }

    if (!mMatLUTCreated) {
      if (mConfParam->matLUTFile.size() == 0) {
        newCalibObjects.matLUT = GRPGeomHelper::instance().getMatLUT();
        LOG(info) << "Loaded material budget lookup table";
      }
      mMatLUTCreated = true;
    }
    if (mSpecConfig.readTRDtracklets) {
      if (!mTRDGeometryCreated) {
        auto gm = o2::trd::Geometry::instance();
        gm->createPadPlaneArray();
        gm->createClusterMatrixArray();
        mTRDGeometry = std::make_unique<o2::trd::GeometryFlat>(*gm);
        newCalibObjects.trdGeometry = mConfig->configCalib.trdGeometry = mTRDGeometry.get();
        LOG(info) << "Loaded TRD geometry";
        mTRDGeometryCreated = true;
      }
      if (!mTRDRecoParamCreated) {
        mTRDRecoParam = std::make_unique<GPUTRDRecoParam>();
        mTRDRecoParam->init(mConfig->configGRP.solenoidBzNominalGPU, &mConfig->configReconstruction);
        newCalibObjects.trdRecoParam = mConfig->configCalib.trdRecoParam = mTRDRecoParam.get();
        mTRDRecoParamCreated = true;
      }
    }
  }
  needCalibUpdate = fetchCalibsCCDBTPC(pc, newCalibObjects, oldCalibObjects) || needCalibUpdate;
  if (mSpecConfig.runITSTracking) {
    needCalibUpdate = fetchCalibsCCDBITS(pc) || needCalibUpdate;
  }
  if (mTPCCutAtTimeBin != mConfig->configGRP.tpcCutTimeBin) {
    newCalibValues.newTPCTimeBinCut = true;
    newCalibValues.tpcTimeBinCut = mConfig->configGRP.tpcCutTimeBin = mTPCCutAtTimeBin;
    needCalibUpdate = true;
  }
  if (mSpecConfig.nnLoadFromCCDB) {
    auto dumpToFile = [](const char* buffer, std::size_t validSize, const std::string& path) {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      if (!out.is_open()) {
        throw std::runtime_error("Failed to open output file: " + path);
      }

      out.write(buffer, static_cast<std::streamsize>(validSize));
      if (!out) {
        throw std::runtime_error("Failed while writing data to: " + path);
      }
    };
    for (int i = 0; i < 3; i++) {
      newCalibObjects.nnClusterizerNetworks[i] = mConfig->configCalib.nnClusterizerNetworks[i];
      if (mSpecConfig.nnDumpToFile && newCalibObjects.nnClusterizerNetworks[i]) {
        std::string path = std::format("tpc_nn_clusterizer_{}.onnx", i);
        dumpToFile(newCalibObjects.nnClusterizerNetworks[i]->getONNXModel(), newCalibObjects.nnClusterizerNetworks[i]->getONNXModelSize(), path);
        LOG(info) << "Dumped TPC clusterizer NN " << i << " to file " << path;
      }
    }
  }
  if (needCalibUpdate) {
    LOG(info) << "Updating GPUReconstruction calibration objects";
    mGPUReco->UpdateCalibration(newCalibObjects, newCalibValues);
  }
}

Options GPURecoWorkflowSpec::options()
{
  Options opts;
  if (mSpecConfig.enableDoublePipeline) {
    bool send = mSpecConfig.enableDoublePipeline == 2;
    char* o2jobid = getenv("O2JOBID");
    char* numaid = getenv("NUMAID");
    int32_t chanid = o2jobid ? atoi(o2jobid) : (numaid ? atoi(numaid) : 0);
    std::string chan = std::format("name=gpu-prepare-channel,type={},method={},address=ipc://@gpu-prepare-channel-{}-{{timeslice0}},transport=shmem,rateLogging=0", send ? "push" : "pull", send ? "connect" : "bind", chanid);
    opts.emplace_back(o2::framework::ConfigParamSpec{"channel-config", o2::framework::VariantType::String, std::move(chan), {"Out-of-band channel config"}});
  }
  if (mSpecConfig.enableDoublePipeline == 2) {
    return opts;
  }
  if (mSpecConfig.decompressTPC && mSpecConfig.tpcSelIRFrames) { // Same options as the TPC entropy encoder
    opts.emplace_back(ConfigParamSpec{"irframe-margin-bwd", VariantType::UInt32, 0u, {"margin in BC to add to the IRFrame lower boundary when selection is requested"}});
    opts.emplace_back(ConfigParamSpec{"irframe-margin-fwd", VariantType::UInt32, 0u, {"margin in BC to add to the IRFrame upper boundary when selection is requested"}});
    opts.emplace_back(ConfigParamSpec{"irframe-clusters-maxeta", VariantType::Float, 1.5f, {"Max eta for non-assigned clusters"}});
    opts.emplace_back(ConfigParamSpec{"irframe-clusters-maxz", VariantType::Float, 25.f, {"Max z for non assigned clusters (combined with maxeta)"}});
  }
  return opts;
}

Inputs GPURecoWorkflowSpec::inputs()
{
  Inputs inputs;
  if (mSpecConfig.zsDecoder) {
    // All ZS raw data is published with subspec 0 by the o2-raw-file-reader-workflow and DataDistribution
    // creates subspec fom CRU and endpoint id, we create one single input route subscribing to all TPC/RAWDATA
    inputs.emplace_back(InputSpec{"zsraw", ConcreteDataTypeMatcher{"TPC", "RAWDATA"}, Lifetime::Timeframe});
    if (mSpecConfig.askDISTSTF) {
      inputs.emplace_back("stdDist", "FLP", "DISTSUBTIMEFRAME", 0, Lifetime::Timeframe);
    }
  }
  if (mSpecConfig.enableDoublePipeline == 2) {
    if (!mSpecConfig.zsDecoder) {
      LOG(fatal) << "Double pipeline mode can only work with zsraw input";
    }
    return inputs;
  } else if (mSpecConfig.enableDoublePipeline == 1) {
    inputs.emplace_back("pipelineprepare", gDataOriginGPU, "PIPELINEPREPARE", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.enableDoublePipeline != 2 && (mSpecConfig.outputTracks || mSpecConfig.caClusterer)) {
    // calibration objects for TPC clusterization
    inputs.emplace_back("tpcgain", gDataOriginTPC, "PADGAINFULL", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalPadGainFull)));
    inputs.emplace_back("tpcaltrosync", gDataOriginTPC, "ALTROSYNCSIGNAL", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::AltroSyncSignal)));
  }
  if (mSpecConfig.enableDoublePipeline != 2 && mSpecConfig.outputTracks) {
    // calibration objects for TPC tracking
    const auto mapSources = mSpecConfig.tpcDeadMapSources;
    if (mapSources != 0) {
      tpc::SourcesDeadMap sources((mapSources > -1) ? static_cast<tpc::SourcesDeadMap>(mapSources) : tpc::SourcesDeadMap::All);
      if ((sources & tpc::SourcesDeadMap::IDCPadStatus) == tpc::SourcesDeadMap::IDCPadStatus) {
        inputs.emplace_back("tpcidcpadflags", gDataOriginTPC, "IDCPADFLAGS", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalIDCPadStatusMapA), {}, 1)); // time-dependent
      }
      if ((sources & tpc::SourcesDeadMap::FEEConfig) == tpc::SourcesDeadMap::FEEConfig) {
        inputs.emplace_back("tpcruninfo", gDataOriginTPC, "TPCRUNINFO", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::ConfigRunInfo)));
      }
    }

    inputs.emplace_back("tpcgainresidual", gDataOriginTPC, "PADGAINRESIDUAL", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalPadGainResidual), {}, 1)); // time-dependent
    if (mSpecConfig.tpcUseMCTimeGain) {
      inputs.emplace_back("tpctimegain", gDataOriginTPC, "TIMEGAIN", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalTimeGainMC), {}, 1)); // time-dependent
    } else {
      inputs.emplace_back("tpctimegain", gDataOriginTPC, "TIMEGAIN", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalTimeGain), {}, 1)); // time-dependent
    }
    inputs.emplace_back("tpctopologygain", gDataOriginTPC, "TOPOLOGYGAIN", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalTopologyGain)));
    inputs.emplace_back("tpcthreshold", gDataOriginTPC, "PADTHRESHOLD", 0, Lifetime::Condition, ccdbParamSpec("TPC/Config/FEEPad"));
    o2::tpc::VDriftHelper::requestCCDBInputs(inputs);
    inputs.emplace_back("corrMap", o2::header::gDataOriginTPC, "TPCCORRMAP", 0, Lifetime::Timeframe);
    if (mSpecConfig.enableCTPLumi) {
      inputs.emplace_back("lumiCTP", o2::header::gDataOriginCTP, "LUMICTP", 0, Lifetime::Timeframe);
    }
  }
  if (mSpecConfig.decompressTPC && mSpecConfig.tpcSelIRFrames) {
    inputs.emplace_back("selIRFrames", "CTF", "SELIRFRAMES", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.decompressTPC) {
    inputs.emplace_back(InputSpec{"input", ConcreteDataTypeMatcher{gDataOriginTPC, mSpecConfig.decompressTPCFromROOT ? o2::header::DataDescription("COMPCLUSTERS") : o2::header::DataDescription("COMPCLUSTERSFLAT")}, Lifetime::Timeframe});
  } else if (mSpecConfig.caClusterer) {
    // We accept digits and MC labels also if we run on ZS Raw data, since they are needed for MC label propagation
    if ((!mSpecConfig.zsOnTheFly || mSpecConfig.processMC) && !mSpecConfig.zsDecoder) {
      inputs.emplace_back(InputSpec{"input", ConcreteDataTypeMatcher{gDataOriginTPC, "DIGITS"}, Lifetime::Timeframe});
      mPolicyData->emplace_back(o2::framework::InputSpec{"digits", o2::framework::ConcreteDataTypeMatcher{"TPC", "DIGITS"}});
    }
  } else if (mSpecConfig.runTPCTracking) {
    inputs.emplace_back(InputSpec{"input", ConcreteDataTypeMatcher{gDataOriginTPC, "CLUSTERNATIVE"}, Lifetime::Timeframe});
    mPolicyData->emplace_back(o2::framework::InputSpec{"clusters", o2::framework::ConcreteDataTypeMatcher{"TPC", "CLUSTERNATIVE"}});
  }
  if (mSpecConfig.processMC) {
    if (mSpecConfig.caClusterer) {
      if (!mSpecConfig.zsDecoder) {
        inputs.emplace_back(InputSpec{"mclblin", ConcreteDataTypeMatcher{gDataOriginTPC, "DIGITSMCTR"}, Lifetime::Timeframe});
        mPolicyData->emplace_back(o2::framework::InputSpec{"digitsmc", o2::framework::ConcreteDataTypeMatcher{"TPC", "DIGITSMCTR"}});
      }
    } else if (mSpecConfig.runTPCTracking) {
      inputs.emplace_back(InputSpec{"mclblin", ConcreteDataTypeMatcher{gDataOriginTPC, "CLNATIVEMCLBL"}, Lifetime::Timeframe});
      mPolicyData->emplace_back(o2::framework::InputSpec{"clustersmc", o2::framework::ConcreteDataTypeMatcher{"TPC", "CLNATIVEMCLBL"}});
    }
  }

  if (mSpecConfig.zsOnTheFly) {
    inputs.emplace_back(InputSpec{"zsinput", ConcreteDataTypeMatcher{"TPC", "TPCZS"}, Lifetime::Timeframe});
    inputs.emplace_back(InputSpec{"zsinputsizes", ConcreteDataTypeMatcher{"TPC", "ZSSIZES"}, Lifetime::Timeframe});
  }
  if (mSpecConfig.readTRDtracklets) {
    inputs.emplace_back("trdctracklets", o2::header::gDataOriginTRD, "CTRACKLETS", 0, Lifetime::Timeframe);
    inputs.emplace_back("trdtracklets", o2::header::gDataOriginTRD, "TRACKLETS", 0, Lifetime::Timeframe);
    inputs.emplace_back("trdtriggerrec", o2::header::gDataOriginTRD, "TRKTRGRD", 0, Lifetime::Timeframe);
    inputs.emplace_back("trdtrigrecmask", o2::header::gDataOriginTRD, "TRIGRECMASK", 0, Lifetime::Timeframe);
  }

  if (mSpecConfig.runITSTracking) {
    for (unsigned int iLay{0}; iLay < (mSpecConfig.itsStaggered ? 7 : 1); ++iLay) {
      inputs.emplace_back("compClusters", "ITS", "COMPCLUSTERS", iLay, Lifetime::Timeframe);
      inputs.emplace_back("patterns", "ITS", "PATTERNS", iLay, Lifetime::Timeframe);
      inputs.emplace_back("ROframes", "ITS", "CLUSTERSROF", iLay, Lifetime::Timeframe);
      if (mSpecConfig.processMC) {
        inputs.emplace_back("itsmclabels", "ITS", "CLUSTERSMCTR", iLay, Lifetime::Timeframe);
      }
    }
    if (mSpecConfig.itsTriggerType == 1) {
      inputs.emplace_back("phystrig", "ITS", "PHYSTRIG", 0, Lifetime::Timeframe);
    } else if (mSpecConfig.itsTriggerType == 2) {
      inputs.emplace_back("phystrig", "TRD", "TRKTRGRD", 0, Lifetime::Timeframe);
    }
    if (mSpecConfig.enableDoublePipeline != 2) {
      if (mSpecConfig.isITS3) {
        inputs.emplace_back("cldict", "IT3", "CLUSDICT", 0, Lifetime::Condition, ccdbParamSpec("IT3/Calib/ClusterDictionary"));
        inputs.emplace_back("alppar", "ITS", "ALPIDEPARAM", 0, Lifetime::Condition, ccdbParamSpec("ITS/Config/AlpideParam"));
      } else {
        inputs.emplace_back("itscldict", "ITS", "CLUSDICT", 0, Lifetime::Condition, ccdbParamSpec("ITS/Calib/ClusterDictionary"));
        inputs.emplace_back("itsalppar", "ITS", "ALPIDEPARAM", 0, Lifetime::Condition, ccdbParamSpec("ITS/Config/AlpideParam"));
      }
      if (mSpecConfig.itsOverrBeamEst) {
        inputs.emplace_back("meanvtx", "GLO", "MEANVERTEX", 0, Lifetime::Condition, ccdbParamSpec("GLO/Calib/MeanVertex", {}, 1));
      }
    }
  }

  // NN clusterizer
  *mConfParam = mConfig->ReadConfigurableParam();
  if (mConfig->configProcessing.nn.nnLoadFromCCDB) {

    LOG(info) << "(NN CLUS) Enabling fetching of TPC NN clusterizer from CCDB";
    mSpecConfig.nnLoadFromCCDB = true;
    mSpecConfig.nnDumpToFile = mConfig->configProcessing.nn.nnCCDBDumpToFile;
    GPUSettingsProcessingNNclusterizer& nnClusterizerSettings = mConfig->configProcessing.nn;

    std::map<std::string, std::string> metadata;
    metadata["inputDType"] = nnClusterizerSettings.nnInferenceInputDType;              // FP16 or FP32
    metadata["outputDType"] = nnClusterizerSettings.nnInferenceOutputDType;            // FP16 or FP32
    metadata["nnCCDBWithMomentum"] = nnClusterizerSettings.nnCCDBWithMomentum;         // 0, 1 -> Only for regression model
    metadata["nnCCDBLayerType"] = nnClusterizerSettings.nnCCDBClassificationLayerType; // FC, CNN
    metadata["nnCCDBInteractionRate"] = nnClusterizerSettings.nnCCDBInteractionRate;   // in kHz
    metadata["nnCCDBBeamType"] = nnClusterizerSettings.nnCCDBBeamType;                 // pp, pPb, PbPb
    metadata["nnCCDBExtraMetadata"] = nnClusterizerSettings.nnCCDBExtraMetadata;       // Extra metadata for CCDB

    auto convert_map_to_metadata = [](const std::map<std::string, std::string>& inputMap, std::vector<o2::framework::CCDBMetadata>& outputMetadata) {
      for (const auto& [key, value] : inputMap) {
        if (value != "") {
          outputMetadata.push_back({key, value});
        }
      }
    };

    mSpecConfig.nnEvalMode = o2::utils::Str::tokenize(nnClusterizerSettings.nnEvalMode, ':');
    if (mSpecConfig.nnEvalMode.size() < 2) {
      throw std::runtime_error("Too few entries in nnEvalMode");
    }
    if (mConfParam->printSettings) {
      auto printSettings = [](const std::map<std::string, std::string>& settings) {
        LOG(info) << "(NN CLUS) NN Clusterizer CCDB settings:";
        for (const auto& [key, value] : settings) {
          LOG(info) << "  " << key << " : " << value;
        }
      };
      printSettings(metadata);
    }

    if (mSpecConfig.nnEvalMode[0] == "c1") {
      metadata["nnCCDBEvalType"] = "classification_c1";
      std::vector<o2::framework::CCDBMetadata> ccdb_metadata;
      convert_map_to_metadata(metadata, ccdb_metadata);
      inputs.emplace_back("nn_classification_c1", gDataOriginTPC, "NNCLUSTERIZER_C1", 0, Lifetime::Condition, ccdbParamSpec(nnClusterizerSettings.nnCCDBPath + "/" + metadata["nnCCDBEvalType"], ccdb_metadata, 0));
    } else if (mSpecConfig.nnEvalMode[0] == "c2") {
      metadata["nnCCDBLayerType"] = nnClusterizerSettings.nnCCDBRegressionLayerType;
      metadata["nnCCDBEvalType"] = "classification_c2";
      std::vector<o2::framework::CCDBMetadata> ccdb_metadata;
      convert_map_to_metadata(metadata, ccdb_metadata);
      inputs.emplace_back("nn_classification_c2", gDataOriginTPC, "NNCLUSTERIZER_C2", 0, Lifetime::Condition, ccdbParamSpec(nnClusterizerSettings.nnCCDBPath + "/" + metadata["nnCCDBEvalType"], ccdb_metadata, 0));
    }

    metadata["nnCCDBEvalType"] = "regression_c1";
    metadata["nnCCDBLayerType"] = nnClusterizerSettings.nnCCDBRegressionLayerType;
    std::vector<o2::framework::CCDBMetadata> ccdb_metadata;
    convert_map_to_metadata(metadata, ccdb_metadata);
    inputs.emplace_back("nn_regression_c1", gDataOriginTPC, "NNCLUSTERIZER_R1", 0, Lifetime::Condition, ccdbParamSpec(nnClusterizerSettings.nnCCDBPath + "/" + metadata["nnCCDBEvalType"], ccdb_metadata, 0));

    if (mSpecConfig.nnEvalMode[1] == "r2") {
      metadata["nnCCDBEvalType"] = "regression_c2";
      std::vector<o2::framework::CCDBMetadata> ccdb_metadata;
      convert_map_to_metadata(metadata, ccdb_metadata);
      inputs.emplace_back("nn_regression_c2", gDataOriginTPC, "NNCLUSTERIZER_R2", 0, Lifetime::Condition, ccdbParamSpec(nnClusterizerSettings.nnCCDBPath + "/" + metadata["nnCCDBEvalType"], ccdb_metadata, 0));
    }
  }

  return inputs;
};

Outputs GPURecoWorkflowSpec::outputs()
{
  constexpr static size_t NSectors = o2::tpc::Sector::MAXSECTOR;
  std::vector<OutputSpec> outputSpecs;
  if (mSpecConfig.enableDoublePipeline == 2) {
    outputSpecs.emplace_back(gDataOriginGPU, "PIPELINEPREPARE", 0, Lifetime::Timeframe);
    return outputSpecs;
  }
  if (mSpecConfig.outputTracks) {
    outputSpecs.emplace_back(gDataOriginTPC, mSpecConfig.useFilteredOutputSpecs ? (DataDescription) "TRACKSF" : (DataDescription) "TRACKS", 0, Lifetime::Timeframe);
    outputSpecs.emplace_back(gDataOriginTPC, mSpecConfig.useFilteredOutputSpecs ? (DataDescription) "CLUSREFSF" : (DataDescription) "CLUSREFS", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.processMC && mSpecConfig.outputTracks) {
    outputSpecs.emplace_back(gDataOriginTPC, mSpecConfig.useFilteredOutputSpecs ? (DataDescription) "TRACKSMCLBLF" : (DataDescription) "TRACKSMCLBL", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.outputCompClustersRoot) {
    outputSpecs.emplace_back(gDataOriginTPC, "COMPCLUSTERS", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.outputCompClustersFlat) {
    outputSpecs.emplace_back(gDataOriginTPC, "COMPCLUSTERSFLAT", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.outputCAClusters) {
    for (auto const& sector : mTPCSectors) {
      mClusterOutputIds.emplace_back(sector);
    }
    if (mSpecConfig.sendClustersPerSector) {
      outputSpecs.emplace_back(gDataOriginTPC, "CLUSTERNATIVETMP", NSectors, Lifetime::Timeframe); // Dummy buffer the TPC tracker writes the inital linear clusters to
      for (const auto sector : mTPCSectors) {
        outputSpecs.emplace_back(gDataOriginTPC, mSpecConfig.useFilteredOutputSpecs ? (DataDescription) "CLUSTERNATIVEF" : (DataDescription) "CLUSTERNATIVE", sector, Lifetime::Timeframe);
      }
    } else {
      outputSpecs.emplace_back(gDataOriginTPC, mSpecConfig.useFilteredOutputSpecs ? (DataDescription) "CLUSTERNATIVEF" : (DataDescription) "CLUSTERNATIVE", NSectors, Lifetime::Timeframe);
    }
    if (mSpecConfig.processMC) {
      if (mSpecConfig.sendClustersPerSector) {
        for (const auto sector : mTPCSectors) {
          outputSpecs.emplace_back(gDataOriginTPC, mSpecConfig.useFilteredOutputSpecs ? DataDescription("CLNATIVEMCLBLF") : DataDescription("CLNATIVEMCLBL"), sector, Lifetime::Timeframe);
        }
      } else {
        outputSpecs.emplace_back(gDataOriginTPC, mSpecConfig.useFilteredOutputSpecs ? DataDescription("CLNATIVEMCLBLF") : DataDescription("CLNATIVEMCLBL"), NSectors, Lifetime::Timeframe);
      }
    }
  }
  if (mSpecConfig.outputSharedClusterMap) {
    outputSpecs.emplace_back(gDataOriginTPC, "CLSHAREDMAP", 0, Lifetime::Timeframe);
    outputSpecs.emplace_back(gDataOriginTPC, "TPCOCCUPANCYMAP", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.tpcTriggerHandling) {
    outputSpecs.emplace_back(gDataOriginTPC, "TRIGGERWORDS", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.outputQA) {
    outputSpecs.emplace_back(gDataOriginTPC, "TRACKINGQA", 0, Lifetime::Timeframe);
  }
  if (mSpecConfig.outputErrorQA) {
    outputSpecs.emplace_back(gDataOriginGPU, "ERRORQA", 0, Lifetime::Timeframe);
  }
  outputSpecs.emplace_back("META", "GPUTRACKER", 0, Lifetime::Sporadic);

  if (mSpecConfig.runITSTracking) {
    outputSpecs.emplace_back(gDataOriginITS, "TRACKS", 0, Lifetime::Timeframe);
    outputSpecs.emplace_back(gDataOriginITS, "TRACKCLSID", 0, Lifetime::Timeframe);
    outputSpecs.emplace_back(gDataOriginITS, "ITSTrackROF", 0, Lifetime::Timeframe);
    outputSpecs.emplace_back(gDataOriginITS, "VERTICES", 0, Lifetime::Timeframe);
    outputSpecs.emplace_back(gDataOriginITS, "VERTICESROF", 0, Lifetime::Timeframe);
    outputSpecs.emplace_back(gDataOriginITS, "IRFRAMES", 0, Lifetime::Timeframe);

    if (mSpecConfig.processMC) {
      outputSpecs.emplace_back(gDataOriginITS, "VERTICESMCTR", 0, Lifetime::Timeframe);
      outputSpecs.emplace_back(gDataOriginITS, "VERTICESMCPUR", 0, Lifetime::Timeframe);
      outputSpecs.emplace_back(gDataOriginITS, "TRACKSMCTR", 0, Lifetime::Timeframe);
    }
  }

  return outputSpecs;
};

void GPURecoWorkflowSpec::deinitialize()
{
  ExitPipeline();
  mQA.reset(nullptr);
  mDisplayFrontend.reset(nullptr);
  mGPUReco.reset(nullptr);
}

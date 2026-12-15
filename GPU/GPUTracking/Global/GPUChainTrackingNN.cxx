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

/// \file GPUChainTrackingNN.cxx
/// \author Christian Sonnabend
/// All neural network clusterizer code of the tracking chain (ONNX Runtime and SOFIE backends), including all backend specific preprocessor conditions

#include "GPUChainTracking.h"
#include "GPUChainTrackingNN.h"
#include "GPUChainTrackingDefs.h"
#include "GPUChainTrackingDebug.h"
#include "GPULogging.h"
#include "GPUConstantMem.h"
#include "GPUTPCCFDeconvolution.h"
#include "GPUTPCNNClusterizer.h"
#include "GPUReconstructionKernelIncludes.h"
#include "DataFormatsTPC/Constants.h"
#if defined(GPUCA_HAS_ONNX) || defined(GPUCA_HAS_SOFIE)
#include "GPUTPCNNClusterizerKernels.h"
#include "ORTRootSerializer.h"
#endif
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

using namespace o2::gpu;
using namespace o2::tpc;

void GPUChainTracking::RegisterNNProcessor(uint32_t iSector)
{
#if defined(GPUCA_HAS_ONNX) || defined(GPUCA_HAS_SOFIE)
  processors()->tpcNNClusterer[iSector].mISector = iSector;
  mRec->RegisterGPUProcessor(&processors()->tpcNNClusterer[iSector], GetRecoStepsGPU() & RecoStep::TPCClusterFinding);
#endif
}

void GPUChainTracking::RegisterNNDeviceProcessor(uint32_t iSector)
{
#if defined(GPUCA_HAS_ONNX) || defined(GPUCA_HAS_SOFIE)
  mRec->RegisterGPUDeviceProcessor(&processorsShadow()->tpcNNClusterer[iSector], &processors()->tpcNNClusterer[iSector]);
#endif
}

void GPUChainTracking::ReleaseNNClusterizer()
{
#ifdef GPUCA_HAS_SOFIE
  if (!mSofieApplications.empty()) {
    const auto context = GetThreadContext();
    SynchronizeGPU();
    mSofieApplications.clear();
  }
#endif
}

void GPUChainTracking::InitSofieClusterizer(bool deferCCDB)
{
  const auto& settings = GetProcessingSettings().nn;
  if (settings.mlFramework != "ORT" && settings.mlFramework != "SOFIE") {
    throw std::runtime_error("ml-framework must be ORT or SOFIE");
  }
  if (!settings.applyNNclusterizer) {
    return;
  }
  if (settings.mlFramework == "ORT") {
#ifndef GPUCA_HAS_ONNX
    throw std::runtime_error("ORT was requested but GPUCA_BUILD_ORT is disabled or ONNXRuntime is unavailable");
#endif
    return;
  }
#ifdef GPUCA_HAS_SOFIE
  std::array<std::string_view, 3> buffers{};
  if (settings.nnLoadFromCCDB) {
    for (size_t i = 0; i < buffers.size(); i++) {
      const auto* network = processors()->calibObjects.nnClusterizerNetworks[i];
      if (network && network->getONNXModelSize()) {
        buffers[i] = std::string_view(network->getONNXModel(), network->getONNXModelSize());
      }
    }
  }
  const auto* previous = mSofieApplications.empty() ? nullptr : mSofieApplications.front().get();
  if (previous && (!settings.nnLoadFromCCDB || previous->hasSofieBuffers(buffers))) {
    return;
  }
  const bool hip = mRec->GetDeviceType() == GPUReconstruction::DeviceType::HIP;
  if ((!hip && mRec->GetDeviceType() != GPUReconstruction::DeviceType::CUDA) || !(GetRecoStepsGPU() & RecoStep::TPCClusterFinding)) {
    throw std::runtime_error("SOFIE requires TPC cluster finding on CUDA or HIP");
  }
  const int lanes = GetProcessingSettings().nTPCClustererLanes;
  if (lanes < 1 || lanes > 4 || static_cast<uint32_t>(lanes) > mRec->NStreams()) {
    throw std::runtime_error("SOFIE clusterizer requires 1..4 lanes and a stream for each lane");
  }
  if (deferCCDB && settings.nnLoadFromCCDB) {
    return;
  }
  GPUInfo("SOFIE: %s, backend=%s, device=%d, lanes=%d, source=%s, batch capacity=%u",
          previous ? "CCDB model change detected; reloading" : "initializing",
          hip ? "HIP" : "CUDA", GetNativeGPUDevice(), lanes,
          settings.nnLoadFromCCDB ? "CCDB" : "local ONNX files", settings.nnClusterizerBatchedMode);
  std::vector<std::unique_ptr<GPUTPCNNClusterizerHost>> applications;
  for (int lane = 0; lane < lanes; lane++) {
    auto host = std::make_unique<GPUTPCNNClusterizerHost>();
    host->initSofie(settings, GetNativeGPUStream(lane), GetNativeGPUDevice(), hip, lane ? applications.front().get() : nullptr, buffers, lane ? nullptr : previous);
    GPUTPCNNClusterizer check;
    host->initClusterizer(settings, check);
    applications.push_back(std::move(host));
  }
  if (previous) {
    SynchronizeGPU();
  }
  const bool reloaded = previous != nullptr;
  mSofieApplications = std::move(applications);
  GPUInfo("SOFIE: %s succeeded; inference backend active on device %d with %d lanes",
          reloaded ? "CCDB model reload" : "initialization", GetNativeGPUDevice(), lanes);
#else
  throw std::runtime_error("SOFIE was requested but GPUCA_BUILD_SOFIE is disabled");
#endif
}

std::unique_ptr<GPUChainTrackingNNState> GPUChainTracking::RunTPCClusterizerNN_prepare(bool doGPU)
{
  auto state = std::make_unique<GPUChainTrackingNNState>(GetProcessingSettings().nTPCClustererLanes);
#if defined(GPUCA_HAS_ONNX) || defined(GPUCA_HAS_SOFIE)
  const GPUSettingsProcessingNNclusterizer& nn_settings = GetProcessingSettings().nn;
  auto& nnApplications = state->applications;
  HighResTimer** nnTimers = state->timers; // Maximum of 4 lanes supported

  if (nn_settings.applyNNclusterizer) {
    InitSofieClusterizer();
    int32_t deviceId = nn_settings.mlFramework == "SOFIE" ? GetNativeGPUDevice() : -1;
    int32_t numLanes = GetProcessingSettings().nTPCClustererLanes;
#ifdef GPUCA_HAS_ONNX
    int32_t maxThreads = mRec->getNKernelHostThreads(true);
#endif
    // bool recreateMemoryAllocator = false;

    if (GetProcessingSettings().debugLevel >= 1) {
      static constexpr const char* nnTimerNames[3] = {"GPUTPCNNClusterizer_ONNXClassification_0_", "GPUTPCNNClusterizer_ONNXRegression_1_", "GPUTPCNNClusterizer_ONNXRegression2_2_"};
      [&]<int32_t... I>(std::integer_sequence<int32_t, I...>) { ((nnTimers[I] = &getTimer<GPUTPCNNClusterizer, I>(nnTimerNames[I % 3], I)), ...); }(std::make_integer_sequence<int32_t, 12>()); // TODO: Move to for constexpr with C++26
    }

    mRec->runParallelOuterLoop(doGPU, numLanes, [&](uint32_t lane) {
      if (nn_settings.mlFramework == "SOFIE") {
#ifdef GPUCA_HAS_SOFIE
        if (mSofieApplications.size() != static_cast<size_t>(numLanes)) {
          throw std::runtime_error("SOFIE clusterizer must be initialized before processing");
        }
        nnApplications[lane].useSofie(*mSofieApplications[lane]);
        return;
#else
        throw std::runtime_error("SOFIE was not enabled in this build");
#endif
      }
#ifdef GPUCA_HAS_ONNX
      nnApplications[lane].init(nn_settings, GetProcessingSettings().deterministicGPUReconstruction);
      auto initModel = [&](auto& model, int32_t iModel) {
        if (!nnApplications[lane].mModelsUsed[iModel]) {
          return;
        }
        SetONNXGPUStream(*model.getSessionOptions(), lane, &deviceId);
        model.setDeviceId(deviceId);
        if (model.getIntraOpNumThreads() > maxThreads) {
          model.setIntraOpNumThreads(maxThreads);
        }
        model.initEnvironment();
        // Registering this once seems to be enough, even with different environmnents / models. ONNX apparently uses this per device and stores the OrtAllocator internally. All models will then use the volatile allocation.
        // But environment must be valid, so we init the model environment first and use it here afterwards.
        // Either this is done in one environment with lane == 0 or by recreating the allocator using recreateMemoryAllocator.
        // TODO: Volatile allocation works for reserving, but not yet for allocations when binding the input tensor
        // if (lane == 0) {
        //   nnApplications[lane].directOrtAllocator(model.getEnv(), model.getMemoryInfo(), mRec, recreateMemoryAllocator);
        // }
        // recreateMemoryAllocator = true;
        if (!nn_settings.nnLoadFromCCDB) {
          model.initSession(); // loads from file
        } else {
          model.initSessionFromBuffer(processors()->calibObjects.nnClusterizerNetworks[iModel]->getONNXModel(), processors()->calibObjects.nnClusterizerNetworks[iModel]->getONNXModelSize()); // loads from CCDB
        }
      };
      initModel(nnApplications[lane].mModelClass, 0);
      initModel(nnApplications[lane].mModelReg1, 1);
      initModel(nnApplications[lane].mModelReg2, 2);
      if (nn_settings.nnClusterizerVerbosity > 0) {
        LOG(info) << "(ORT) Allocated ONNX stream for lane " << lane << " and device " << deviceId;
      }
#endif
    });
    const int16_t maxFragmentLen = GetProcessingSettings().overrideClusterizerFragmentLen;
    const uint32_t maxAllowedTimebin = param().par.continuousTracking ? std::max<int32_t>(param().continuousMaxTimeBin, maxFragmentLen) : constants::TPC_MAX_TIME_BIN_TRIGGERED;
    std::vector<uint32_t> nnMaxClusters(numLanes, 0); // The buffers are shared by all sectors of a lane
    for (int32_t sector = 0; sector < NSECTORS; sector++) {
      nnMaxClusters[sector % numLanes] = std::max(nnMaxClusters[sector % numLanes], processors()->tpcClusterer[sector].mNMaxClusters);
    }
    for (int32_t sector = 0; sector < NSECTORS; sector++) {
      GPUTPCNNClusterizer& clustererNN = processors()->tpcNNClusterer[sector];
      GPUTPCNNClusterizer& clustererNNShadow = doGPU ? processorsShadow()->tpcNNClusterer[sector] : clustererNN;
      int32_t lane = sector % numLanes;
      clustererNN.mDeviceId = deviceId;
      clustererNN.mISector = sector;
      clustererNN.mNnClusterizerTotalClusters = nnMaxClusters[lane];
      nnApplications[lane].initClusterizer(nn_settings, clustererNN, maxFragmentLen, maxAllowedTimebin);
      if (doGPU) {
        clustererNNShadow.mDeviceId = deviceId;
        clustererNNShadow.mISector = sector;
        clustererNNShadow.mNnClusterizerTotalClusters = nnMaxClusters[lane];
        nnApplications[lane].initClusterizer(nn_settings, clustererNNShadow, maxFragmentLen, maxAllowedTimebin);
      }
      if (nn_settings.nnClusterizerVerbosity > 2) {
        LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Processor initialized. Sector " << sector << ", lane " << lane << ", max clusters " << clustererNN.mNnClusterizerTotalClusters << " (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
      }
      AllocateRegisteredMemory(clustererNN.mMemoryId);
      if (nn_settings.nnClusterizerVerbosity > 2) {
        LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Memory registered for memoryId " << clustererNN.mMemoryId << " (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
      }
    }
    if (doGPU) {
      if (nn_settings.nnClusterizerVerbosity > 2) {
        LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Writing to constant memory...";
      }
      WriteToConstantMemory(RecoStep::TPCClusterFinding, &GPUConstantMem::tpcNNClusterer, processorsShadow()->tpcNNClusterer, mRec->NStreams() - 1);
      if (nn_settings.nnClusterizerVerbosity > 2) {
        LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Writing to constant memory done";
      }
    }
  }
#endif
  return state;
}

void GPUChainTracking::RunTPCClusterizerNN(GPUChainTrackingNNState& nnState, GPUTPCClusterFinder& clusterer, uint32_t iSector, int32_t lane, bool doGPU, bool propagateMCLabels)
{
#if defined(GPUCA_HAS_ONNX) || defined(GPUCA_HAS_SOFIE)
  const GPUSettingsProcessingNNclusterizer& nn_settings = GetProcessingSettings().nn;
  auto& nnApplications = nnState.applications;
  HighResTimer** nnTimers = nnState.timers;
  GPUTPCNNClusterizer& clustererNN = processors()->tpcNNClusterer[lane];
  GPUTPCNNClusterizer& clustererNNShadow = doGPU ? processorsShadow()->tpcNNClusterer[lane] : clustererNN;
  GPUTPCNNClusterizerHost& nnApplication = nnApplications[lane];

  nnApplication.bindSofieWorkspace(clustererNNShadow.mSofieWorkspace, clustererNNShadow.mSofieWorkspaceSize);

  // int withMC = (doGPU && propagateMCLabels);

  if (nn_settings.nnClusterizerApplyCfDeconvolution) {
    runKernel<GPUTPCCFDeconvolution>({GetGrid(clusterer.mPmemory->counters.nPositions, lane), {iSector}}, true);
  } else if (clustererNNShadow.mNnClusterizerSetDeconvolutionFlags) {
    runKernel<GPUTPCCFDeconvolution>({GetGrid(clusterer.mPmemory->counters.nPositions, lane), {iSector}}, false);
  }

  // float time_clusterizer = 0, time_fill = 0, time_networks = 0;
  if (nn_settings.nnClusterizerVerbosity > 2) {
    LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Starting loop over batched data. clustererNNShadow.mNnClusterizerBatchedMode=" << clustererNNShadow.mNnClusterizerBatchedMode << ", numLoops=" << std::ceil((float)clusterer.mPmemory->counters.nClusters / clustererNNShadow.mNnClusterizerBatchedMode) << ", numClusters=" << clusterer.mPmemory->counters.nClusters << ". (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
  }
  for (int batch = 0; batch < std::ceil((float)clusterer.mPmemory->counters.nClusters / clustererNNShadow.mNnClusterizerBatchedMode); batch++) {
    if (nn_settings.nnClusterizerVerbosity > 3) {
      LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Start. Loop=" << batch << ". (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
    }
    uint batchStart = batch * clustererNNShadow.mNnClusterizerBatchedMode;
    size_t iSize = CAMath::Min((uint)clustererNNShadow.mNnClusterizerBatchedMode, (uint)(clusterer.mPmemory->counters.nClusters - batchStart));

    // Filling the data
    if (mRec->IsGPU() || GetProcessingSettings().nn.nnClusterizerForceGpuInputFill) {
      // Fills element by element of each input matrix -> better parallelizability, but worse on CPU due to unnecessary computations
      runKernel<GPUTPCNNClusterizerKernels, GPUTPCNNClusterizerKernels::fillInputNNGPU>({GetGrid(iSize * clustererNNShadow.mNnClusterizerRowTimeSizeThreads, lane), krnlRunRangeNone}, iSector, clustererNNShadow.mNnInferenceInputDType, propagateMCLabels, batchStart);
    } else {
      // Fills the whole input matrix at once -> better performance on CPU, but worse parallelizability
      runKernel<GPUTPCNNClusterizerKernels, GPUTPCNNClusterizerKernels::fillInputNNCPU>({GetGrid(iSize, lane), krnlRunRangeNone}, iSector, clustererNNShadow.mNnInferenceInputDType, propagateMCLabels, batchStart);
    }
    if (nn_settings.nnClusterizerVerbosity > 3) {
      LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Done filling data. Loop=" << batch << ". (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
    }

    if (clustererNNShadow.mNnClusterizerSetDeconvolutionFlags) {
      runKernel<GPUTPCNNClusterizerKernels, GPUTPCNNClusterizerKernels::publishDeconvolutionFlags>({GetGrid(iSize, lane), krnlRunRangeNone}, iSector, clustererNNShadow.mNnInferenceInputDType, propagateMCLabels, batchStart); // Publishing the deconvolution flags
      if (nn_settings.nnClusterizerVerbosity > 3) {
        LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Done setting deconvolution flags. Loop=" << batch << ". (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
      }
    }

    // NN evaluations
    auto runInference = [&](int32_t iModel, auto* output32, auto* output16, int32_t iTimer) { // Inference with the input / output data types of the settings (0 = float32, 1 = float16)
      const bool timer = GetProcessingSettings().debugLevel >= 1 && (doGPU || lane < 4);      // nnTimers has 3 timers per lane
      if (timer) {
        nnTimers[3 * lane + iTimer]->Start();
      }
      if (clustererNNShadow.mNnInferenceInputDType == 0 && clustererNNShadow.mNnInferenceOutputDType == 0) {
        nnApplication.inference(iModel, clustererNNShadow.mInputData_32, iSize, output32);
      } else if (clustererNNShadow.mNnInferenceInputDType == 0) {
        nnApplication.inference(iModel, clustererNNShadow.mInputData_32, iSize, output16);
      } else if (clustererNNShadow.mNnInferenceOutputDType == 0) {
        nnApplication.inference(iModel, clustererNNShadow.mInputData_16, iSize, output32);
      } else {
        nnApplication.inference(iModel, clustererNNShadow.mInputData_16, iSize, output16);
      }
      if (timer) {
        nnTimers[3 * lane + iTimer]->Stop();
      }
    };
    if (clustererNNShadow.mNnClusterizerUseClassification) {
      runInference(0, clustererNNShadow.mModelProbabilities_32, clustererNNShadow.mModelProbabilities_16, 0);
      if (nn_settings.nnClusterizerVerbosity > 3) {
        LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Done with NN classification inference. Loop=" << batch << ". (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
      }
    }
    if (!clustererNNShadow.mNnClusterizerUseCfRegression) {
      runInference(1, clustererNNShadow.mOutputDataReg1_32, clustererNNShadow.mOutputDataReg1_16, 1);
      if (nnApplication.modelOutputs(0) > 1 && nnApplication.mModelsUsed[2]) {
        runInference(2, clustererNNShadow.mOutputDataReg2_32, clustererNNShadow.mOutputDataReg2_16, 2);
      }
      if (nn_settings.nnClusterizerVerbosity > 3) {
        LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Done with NN regression inference. Loop=" << batch << ". (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
      }
    }

    // Publishing kernels for class labels and regression results
    // In case classification should not be used, this kernel should still be executed to fill the mOutputDataClass array with default values
    if (nnApplication.modelOutputs(0) == 1) {
      runKernel<GPUTPCNNClusterizerKernels, GPUTPCNNClusterizerKernels::determineClass1Labels>({GetGrid(iSize, lane), krnlRunRangeNone}, iSector, clustererNNShadow.mNnInferenceOutputDType, propagateMCLabels, batchStart); // Assigning class labels
    } else {
      runKernel<GPUTPCNNClusterizerKernels, GPUTPCNNClusterizerKernels::determineClass2Labels>({GetGrid(iSize, lane), krnlRunRangeNone}, iSector, clustererNNShadow.mNnInferenceOutputDType, propagateMCLabels, batchStart); // Assigning class labels
    }
    if (!clustererNNShadow.mNnClusterizerUseCfRegression) {
      runKernel<GPUTPCNNClusterizerKernels, GPUTPCNNClusterizerKernels::publishClass1Regression>({GetGrid(iSize, lane), krnlRunRangeNone}, iSector, clustererNNShadow.mNnInferenceOutputDType, propagateMCLabels, batchStart); // Publishing class 1 regression results
      if (nnApplication.modelOutputs(0) > 1 && nnApplication.mModelsUsed[2]) {
        runKernel<GPUTPCNNClusterizerKernels, GPUTPCNNClusterizerKernels::publishClass2Regression>({GetGrid(iSize, lane), krnlRunRangeNone}, iSector, clustererNNShadow.mNnInferenceOutputDType, propagateMCLabels, batchStart); // Publishing class 2 regression results
      }
    }
    if (nn_settings.nnClusterizerVerbosity > 3) {
      LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Done publishing. Loop=" << batch << ". (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
    }
  }

  if (clustererNNShadow.mNnClusterizerUseCfRegression) {
    if (!nn_settings.nnClusterizerApplyCfDeconvolution) { // If it is already applied don't do it twice, otherwise apply now
      runKernel<GPUTPCCFDeconvolution>({GetGrid(clusterer.mPmemory->counters.nPositions, lane), {iSector}}, true);
    }
    DoDebugAndDump(RecoStep::TPCClusterFinding, GPUChainTrackingDebugFlags::TPCClustererChargeMapSplit, clusterer, &GPUTPCClusterFinder::DumpChargeMap, *mDebugFile, "Split Charges");
    runKernel<GPUTPCNNClusterizerKernels, GPUTPCNNClusterizerKernels::runCfClusterizer>({GetGrid(clusterer.mPmemory->counters.nClusters, lane), krnlRunRangeNone}, iSector, clustererNNShadow.mNnInferenceInputDType, propagateMCLabels, 0); // Running the CF regression kernel - no batching needed: batchStart = 0
    if (nn_settings.nnClusterizerVerbosity > 3) {
      LOG(info) << "(NNCLUS, GPUChainTrackingClusterizer, this=" << this << ") Done with CF regression. (clustererNN=" << &clustererNN << ", clustererNNShadow=" << &clustererNNShadow << ")";
    }
  }
#else
  GPUFatal("Project not compiled with neural network clusterization. Aborting.");
#endif
}

void GPUChainTracking::RunTPCClusterizerNN_finalize(GPUChainTrackingNNState& nnState, int32_t lane)
{
#ifdef GPUCA_HAS_ONNX
  if (GetProcessingSettings().nn.applyNNclusterizer && GetProcessingSettings().nn.mlFramework == "ORT") {
    if (GetProcessingSettings().nn.nnClusterizerVerbosity > 0) {
      LOG(info) << "(ORT) Environment releasing...";
    }
    GPUTPCNNClusterizerHost& nnApplication = nnState.applications[lane];
    nnApplication.mModelClass.release(true);
    nnApplication.mModelReg1.release(true);
    nnApplication.mModelReg2.release(true);
  }
#endif
}

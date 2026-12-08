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

/// \file standalone.cxx
/// \author David Rohr

#ifndef GPUCA_STANDALONE
#include "GPUO2ExternalUser.h" // Compiled like O2 code using the GPU interface: full O2 headers (e.g. MatLayerCylSet::rectifyPtrFromFile), ROOT before the GPU headers
#include "CCDB/BasicCCDBManager.h"
#include "DetectorsBase/MatLayerCylSet.h"
#include "TPCBase/Mapper.h"
#endif

#include "utils/qconfig.h"
#include "GPUReconstruction.h"
#include "GPUReconstructionTimeframe.h"
#include "GPUReconstructionConvert.h"
#include "GPUChainTracking.h"
#include "GPUChainTrackingGetters.inc"
#include "GPUTPCDef.h"
#include "GPUQA.h"
#include "GPUParam.h"
#include "display/GPUDisplayInterface.h"
#include "genEvents.h"

#include "GPUTPCGMMergedTrack.h"
#define GPUSETTINGS_ALL
#include "GPUSettings.h"
#include "GPUConstantMem.h"

#include "GPUO2DataTypes.h"
#include "GPUChainITS.h"

// For creating default objects
#include "TPCReconstruction/TPCFastTransformHelperO2.h"
#include "CalibdEdxContainer.h"
#include "TPCFastTransformPOD.h"
#include "GPUTRDRecoParam.h"
#include "TPCZSLinkMapping.h"

#include "DataFormatsTPC/CompressedClusters.h"

#include <fstream>
#include <filesystem>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <thread>
#include <future>
#include <atomic>
#include "utils/stdspinlock.h"
#include <vector>
#include <map>
#include <sstream>
#include <format>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef _WIN32
#include <unistd.h>
#include <sched.h>
#include <csignal>
#include <sys/types.h>
#include <sys/wait.h>
#include <sys/select.h>
#include <cfenv>
#include <clocale>
#include <sys/stat.h>
#endif
#include "utils/timer.h"
#include "utils/qmaths_helpers.h"
#include "utils/vecpod.h"
#include "standaloneMultiProcess.h"

using namespace o2::gpu;

// #define BROKEN_EVENTS

namespace o2::gpu
{
extern GPUSettingsStandalone configStandalone;
}

GPUReconstruction *rec, *recAsync, *recPipeline;
uint32_t syncAsyncDecodedClusters = 0;
GPUChainTracking *chainTracking, *chainTrackingAsync, *chainTrackingPipeline;
GPUChainITS *chainITS, *chainITSAsync, *chainITSPipeline;
std::string eventsDir;
std::unique_ptr<char, GPUReconstruction::alignedDefaultBufferDeleter> outputmemory(nullptr, GPUReconstruction::alignedDefaultBufferDeleter()), outputmemoryPipeline(nullptr, GPUReconstruction::alignedDefaultBufferDeleter()), inputmemory(nullptr, GPUReconstruction::alignedDefaultBufferDeleter());
std::unique_ptr<GPUDisplayFrontendInterface> eventDisplay;
std::unique_ptr<GPUReconstructionTimeframe> tf;
int32_t nEventsInDirectory = 0;
std::atomic<uint32_t> nIteration, nIterationEnd;
GPUStandaloneMultiProcess gMultiProcess;
bool benchmark = false, benchmarkGPU = false; // From configStandalone.benchmark

std::vector<GPUTrackingInOutPointers> ioPtrEvents;
std::vector<GPUChainTracking::InOutMemory> ioMemEvents;

int32_t ReadConfiguration(int argc, char** argv)
{
  int32_t qcRet = qConfig::qConfigParse(argc, (const char**)argv);
  if (qcRet) {
    if (qcRet != qConfig::qcrHelp) {
      printf("Error parsing command line parameters\n");
    }
    return 1;
  }
  if (configStandalone.listRecoSteps) {
    printf("RecoSteps (bitmask for --recoSteps / --recoStepsGPU):\n");
    for (int32_t i = 0; i < gpudatatypes::N_RECO_STEPS; i++) {
      printf("%10d (0x%04x): %s\n", 1 << i, 1 << i, gpudatatypes::RECO_STEP_NAMES[i]);
    }
  }
  if (configStandalone.printSettings > 1) {
    printf("Config Dump before ReadConfiguration\n");
    qConfig::qConfigPrint();
  }
  benchmark = configStandalone.benchmark && configStandalone.benchmark[0];
  if (benchmark) { // comes first, affects below options
    std::istringstream benchmarkStream(configStandalone.benchmark);
    std::string mode, dev, timing;
    std::getline(std::getline(std::getline(benchmarkStream, mode, '-'), dev, '-'), timing);
    const bool gpu = benchmarkGPU = dev == "gpu", kernel = timing == "kernel", steps = timing == "steps";
    const bool nSet = configStandalone.nEvents != -1 && configStandalone.nEvents != configStandalone.StartEvent + 1;
    const bool pipeline = gpu && (mode == "sync" || mode == "combined") && !kernel && !steps;
    const int32_t iterations = nSet ? configStandalone.nEvents - configStandalone.StartEvent : configStandalone.runs;
    const std::pair<bool, const char*> checks[] = {
      {(mode != "sync" && mode != "async" && mode != "combined" && mode != "alldetectors") || (!gpu && dev != "cpu") || (!kernel && !steps && timing != "wall"), "format must be [sync|async|combined|alldetectors]-[gpu|cpu]-[wall|steps|kernel]"},
      {(configStandalone.testSync && mode != "sync") || (configStandalone.testAsync && mode != "async") || configStandalone.testSyncAsync, "--sync / --async / --syncAsync contradict the mode"},
      {configStandalone.recoSteps != -1, "--recoSteps must not be set"},
      {configStandalone.proc.debugLevel != -1 && configStandalone.proc.debugLevel != kernel, "--debug contradicts the timing mode"},
      {!nSet && configStandalone.runs == 1, "-n or --runs required"},
      {nSet && configStandalone.runs != 1 && configStandalone.runs != iterations, "-n (minus -s) and --runs differ"},
      {iterations < (pipeline ? 10 : 5), "at least 5 iterations needed, 10 with double pipeline"}};
    for (const auto& [failed, msg] : checks) {
      if (failed) {
        printf("Invalid --benchmark %s: %s\n", configStandalone.benchmark, msg);
        return 1;
      }
    }
    configStandalone.testSync = mode == "sync";
    configStandalone.testAsync = mode == "async";
    configStandalone.runGPU = gpu ? 2 : 0;
    configStandalone.runGPUforce = true;
    configStandalone.runTRD = mode == "alldetectors" ? 1 : (mode == "async" ? configStandalone.runTRD : 0);
    configStandalone.timeFrameTime = !kernel;
    configStandalone.proc.debugLevel = kernel;
    configStandalone.proc.recoTaskTiming = steps;
    configStandalone.proc.debugSilent = 1;
    configStandalone.proc.doublePipeline = pipeline;
    if (gpu) {
      configStandalone.proc.forceMemoryPoolSize = configStandalone.proc.forceMemoryPoolSize == 1 ? 12000000000 : configStandalone.proc.forceMemoryPoolSize;
      configStandalone.inputcontrolmem = configStandalone.inputcontrolmem ? configStandalone.inputcontrolmem : 6000000000;
      configStandalone.outputcontrolmem = configStandalone.outputcontrolmem ? configStandalone.outputcontrolmem : 10000000000;
    }
    configStandalone.runs = nSet && !pipeline ? 1 : iterations;
    configStandalone.nEvents = nSet ? configStandalone.nEvents : configStandalone.StartEvent + 1;
    configStandalone.preloadEvents |= nSet && pipeline;
  }
  if (configStandalone.proc.debugLevel == -1) {
    configStandalone.proc.debugLevel = 0;
  }
#ifndef _WIN32
  setlocale(LC_ALL, "en_US.utf-8");
  setlocale(LC_NUMERIC, "en_US.utf-8");
  if (configStandalone.cpuAffinity != -1) {
#ifdef __linux__
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(configStandalone.cpuAffinity, &mask);

    printf("Setting affinitiy to restrict on CPU core %d\n", configStandalone.cpuAffinity);
    if (0 != sched_setaffinity(0, sizeof(mask), &mask)) {
      printf("Error setting CPU affinity\n");
      return 1;
    }
#else
    printf("CPU affinity not supported on this platform\n");
    return 1;
#endif
  }
  if (configStandalone.fifoScheduler) {
#ifdef __linux__
    printf("Setting FIFO scheduler\n");
    sched_param param;
    sched_getparam(0, &param);
    param.sched_priority = 1;
    if (0 != sched_setscheduler(0, SCHED_FIFO, &param)) {
      printf("Error setting scheduler\n");
      return 1;
    }
#else
    printf("FIFO scheduler not supported on this platform\n");
    return 1;
#endif
  }
#ifdef __FAST_MATH__
  if (configStandalone.fpe == 1) {
#else
  if (configStandalone.fpe) {
#endif
#ifdef __linux__
    feenableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
#else
    printf("Trapping floating point exceptions not supported on this platform\n");
#endif
  }
  bool detMode = false, noFTZMode = false;
#ifdef GPUCA_DETERMINISTIC_MODE
  detMode = true;
#endif
#ifdef GPUCA_DETERMINISTIC_NO_FTZ
  noFTZMode = true;
#endif
  if (configStandalone.flushDenormals >= 1 || (configStandalone.flushDenormals == -1 && (configStandalone.proc.deterministicGPUReconstruction >= 1 || (configStandalone.proc.deterministicGPUReconstruction == -1 && detMode)) && !noFTZMode)) {
    disable_denormals();
  }

#else
  if (configStandalone.cpuAffinity != -1) {
    printf("Affinity setting not supported on Windows\n");
    return 1;
  }
  if (configStandalone.fifoScheduler) {
    printf("FIFO Scheduler setting not supported on Windows\n");
    return 1;
  }
  if (configStandalone.fpe == 1) {
    printf("FPE not supported on Windows\n");
    return 1;
  }
#endif
#ifdef GPUCA_RUN2
#warning Why was configStandalone.rec.tpc.mergerReadFromTrackerDirectly = 0 needed?
  configStandalone.proc.inKernelParallel = false;
  configStandalone.proc.createO2Output = 0;
  if (configStandalone.rundEdx == -1) {
    configStandalone.rundEdx = 0;
  }
#endif
#ifndef GPUCA_BUILD_QA
  if (configStandalone.proc.runQA || configStandalone.eventGenerator) {
    printf("QA not enabled in build\n");
    return 1;
  }
#endif
  if (configStandalone.setO2Settings && configStandalone.runGPU && !(configStandalone.testAsync || configStandalone.testSyncAsync)) {
    configStandalone.proc.rtc.enable = 1;
    configStandalone.proc.doublePipeline = 1;
  }
  if (configStandalone.proc.doublePipeline && configStandalone.testSyncAsync) {
    printf("Cannot run asynchronous processing with double pipeline\n");
    return 1;
  }
  if (configStandalone.dumpEvents == 2 && !configStandalone.testSyncAsync) {
    printf("dumpEvents 2 requires syncAsync\n");
    return 1;
  }
  if (configStandalone.testSyncAsyncMC) {
    if (!configStandalone.testSyncAsync || configStandalone.QA.noMC) {
      printf("testSyncAsyncMC requires syncAsync and cannot be used with QA.noMC\n");
      return 1;
    }
    configStandalone.proc.tpcSortClusters = true;
  }
  if (configStandalone.multiProcess > 1 && (!configStandalone.preloadEvents || configStandalone.dumpEvents || configStandalone.proc.debugLevel >= 6 || configStandalone.proc.debugDumpFinal || configStandalone.promptOnExit)) {
    printf("multiProcess requires preloadEvents and is incompatible with dumpEvents, debug >= 6, debugDumpFinal and promptOnExit\n");
    return 1;
  }
  if (configStandalone.proc.doublePipeline && (configStandalone.runs < 4 || !configStandalone.outputcontrolmem)) {
    printf("Double pipeline mode needs at least 4 runs per event and external output. To cycle though multiple events, use --preloadEvents and --runs n for n iterations round-robin\n");
    return 1;
  }
  if (configStandalone.TF.bunchSim && configStandalone.TF.nMerge) {
    printf("Cannot run --MERGE and --SIMBUNCHES togeterh\n");
    return 1;
  }
  if (configStandalone.TF.bunchSim > 1) {
    configStandalone.TF.timeFrameLen = 1.e9 * configStandalone.TF.bunchSim / configStandalone.TF.interactionRate;
  }
  if (configStandalone.TF.nMerge) {
    double len = configStandalone.TF.nMerge - 1;
    if (configStandalone.TF.randomizeDistance) {
      len += 0.5;
    }
    if (configStandalone.TF.shiftFirstEvent) {
      len += 0.5;
    }
    configStandalone.TF.timeFrameLen = (len * configStandalone.TF.averageDistance / GPUReconstructionTimeframe::TPCZ + 1) * GPUReconstructionTimeframe::DRIFT_TIME;
  }
  if (configStandalone.QA.inputHistogramsOnly && configStandalone.QA.compareInputs.size() == 0) {
    printf("Can only produce QA pdf output when input files are specified!\n");
    return 1;
  }
  if (configStandalone.QA.enableLocalOutput && !configStandalone.QA.inputHistogramsOnly && configStandalone.QA.output == "" && configStandalone.QA.plotsDir != "") {
    configStandalone.QA.output = configStandalone.QA.plotsDir + "/output.root";
  }
  if (configStandalone.QA.inputHistogramsOnly) {
    configStandalone.rundEdx = false;
    configStandalone.noEvents = true;
  }
  if (configStandalone.QA.dumpToROOTLevel >= 1) {
    configStandalone.proc.outputSharedClusterMap = true;
  }
  if (configStandalone.eventDisplay) {
    configStandalone.promptOnExit = 0;
  }
  if (configStandalone.proc.debugLevel >= 4) {
    if (configStandalone.proc.inKernelParallel) {
      configStandalone.proc.inKernelParallel = 1;
    } else {
      configStandalone.proc.nHostThreads = 1;
    }
  }
  if (configStandalone.setO2Settings) {
    if (configStandalone.runGPU && configStandalone.proc.debugLevel <= 1) {
      if (!(configStandalone.inputcontrolmem && configStandalone.outputcontrolmem)) {
        printf("setO2Settings requires the usage of --inputMemory and --outputMemory as in O2\n");
        return 1;
      }
      if (configStandalone.proc.forceHostMemoryPoolSize < 1024) {
        configStandalone.proc.forceHostMemoryPoolSize = 1024 * 1024 * 1024;
      }
    }
    configStandalone.rec.tpc.trackReferenceX = 83;
    configStandalone.proc.outputSharedClusterMap = 1;
    configStandalone.proc.clearO2OutputFromGPU = 1;
    configStandalone.QA.clusterRejectionHistograms = 1;
    configStandalone.proc.tpcIncreasedMinClustersPerRow = 500000;
    configStandalone.proc.ignoreNonFatalGPUErrors = 1;
    if (configStandalone.testSync && configStandalone.rundEdx == -1) {
      configStandalone.rundEdx = 1;
      configStandalone.proc.qcRunFraction = 0.f;
    }
  }

  if (configStandalone.outputcontrolmem) {
    bool forceEmptyMemory = getenv("LD_PRELOAD") && strstr(getenv("LD_PRELOAD"), "valgrind") != nullptr;
    outputmemory.reset(GPUReconstruction::alignedDefaultBufferAllocator<char>(configStandalone.outputcontrolmem));
    if (forceEmptyMemory) {
      printf("Valgrind detected, emptying GPU output memory to avoid false positive undefined reads");
      memset(outputmemory.get(), 0, configStandalone.outputcontrolmem);
    }
    if (configStandalone.proc.doublePipeline) {
      outputmemoryPipeline.reset(GPUReconstruction::alignedDefaultBufferAllocator<char>(configStandalone.outputcontrolmem));
      if (forceEmptyMemory) {
        memset(outputmemoryPipeline.get(), 0, configStandalone.outputcontrolmem);
      }
    }
  }
  if (configStandalone.inputcontrolmem) {
    inputmemory.reset(GPUReconstruction::alignedDefaultBufferAllocator<char>(configStandalone.inputcontrolmem));
  }

  configStandalone.proc.showOutputStat = true;

  if (configStandalone.runGPU && configStandalone.gpuType == "AUTO") {
    if (GPUReconstruction::CheckInstanceAvailable(GPUReconstruction::DeviceType::CUDA, configStandalone.proc.debugLevel >= 2)) {
      configStandalone.gpuType = "CUDA";
    } else if (GPUReconstruction::CheckInstanceAvailable(GPUReconstruction::DeviceType::HIP, configStandalone.proc.debugLevel >= 2)) {
      configStandalone.gpuType = "HIP";
    } else if (GPUReconstruction::CheckInstanceAvailable(GPUReconstruction::DeviceType::OCL, configStandalone.proc.debugLevel >= 2)) {
      configStandalone.gpuType = "OCL";
    } else if (GPUReconstruction::CheckInstanceAvailable(GPUReconstruction::DeviceType::METAL, configStandalone.proc.debugLevel >= 2)) {
      configStandalone.gpuType = "METAL";
    } else {
      if (configStandalone.runGPU > 1 && configStandalone.runGPUforce) {
        printf("No GPU backend / device found, running on CPU is disabled due to runGPUforce\n");
        return 1;
      }
      configStandalone.runGPU = false;
      configStandalone.gpuType = "CPU";
    }
  }

  if (configStandalone.printSettings) {
    configStandalone.proc.printSettings = true;
  }
  if (configStandalone.printSettings > 1) {
    printf("Config Dump after ReadConfiguration\n");
    qConfig::qConfigPrint();
  }

  return (0);
}

void CreateTrivialCalibObjects([[maybe_unused]] int64_t timestamp) // Timestamp of the CCDB objects (O2 build), 1: now
{
  GPUCalibObjectsConst calib;

  aligned_unique_buffer_ptr<TPCFastTransformPOD> tmpFastTransformBuffer;
  TPCFastTransformPOD::create(tmpFastTransformBuffer, *o2::tpc::TPCFastTransformHelperO2::instance()->create(0));
  calib.fastTransform = tmpFastTransformBuffer.get();
  auto tmpTRDGeometry = std::make_unique<o2::trd::GeometryFlat>();
  calib.trdGeometry = tmpTRDGeometry.get();
  auto tmpTRDRecoParam = std::make_unique<GPUTRDRecoParam>();
  calib.trdRecoParam = tmpTRDRecoParam.get();
  auto tmpdEdxCalibContainer = std::make_unique<o2::tpc::CalibdEdxContainer>();
  tmpdEdxCalibContainer->setDefaultZeroSupresssionThreshold();
  tmpdEdxCalibContainer->setDefaultPolTopologyCorrection();
  calib.dEdxCalibContainer = tmpdEdxCalibContainer.get();
  auto tmpTPCPadGainCalib = std::make_unique<TPCPadGainCalib>();
  calib.tpcPadGain = tmpTPCPadGainCalib.get();
#ifndef GPUCA_STANDALONE
  auto tmpTPCZSLinkMapping = std::make_unique<TPCZSLinkMapping>(o2::tpc::Mapper::instance());
  calib.tpcZSLinkMapping = tmpTPCZSLinkMapping.get();
  auto& ccdb = o2::ccdb::BasicCCDBManager::instance(); // Default CCDB server (NameConf), objects owned by the manager
  ccdb.setFatalWhenNull(false);                        // Without CCDB access, write the other objects
  if (timestamp != 1) {
    ccdb.setTimestamp(timestamp);
  }
  if (auto* matLUT = ccdb.get<o2::base::MatLayerCylSet>("GLO/Param/MatLUT")) {
    calib.matLUT = o2::base::MatLayerCylSet::rectifyPtrFromFile(matLUT);
  } else {
    printf("Could not fetch the material LUT from the CCDB, not written\n");
  }
#endif

  chainTracking->SetCalibObjects(calib);
  rec->DumpSettings("./");
  printf("Wrote trivial calibration objects to current folder\n");
}

int32_t SetupReconstruction()
{
  if (!configStandalone.eventGenerator) {
    if (configStandalone.noEvents) {
      eventsDir = "NON_EXISTING";
      configStandalone.rundEdx = false;
    } else if (rec->ReadSettings(eventsDir.c_str())) {
      printf("Error reading event config file\n");
      return 1;
    }
    const char* tmptext = configStandalone.noEvents ? "Using default event settings, no event dir loaded" : "Read event settings from dir ";
    printf("%s%s (solenoidBz: %f, constBz %d, maxTimeBin %d)\n", tmptext, configStandalone.noEvents ? "" : eventsDir.c_str(), rec->GetGRPSettings().solenoidBzNominalGPU, (int32_t)rec->GetGRPSettings().constBz, rec->GetGRPSettings().grpContinuousMaxTimeBin);
    if (configStandalone.testSyncAsync) {
      recAsync->ReadSettings(eventsDir.c_str());
    }
    if (configStandalone.proc.doublePipeline) {
      recPipeline->ReadSettings(eventsDir.c_str());
    }
  }

  chainTracking->mConfigQA = &configStandalone.QA;
  chainTracking->mConfigDisplay = &configStandalone.display;
  if (configStandalone.testSyncAsync) {
    chainTrackingAsync->mConfigQA = &configStandalone.QA;
    chainTrackingAsync->mConfigDisplay = &configStandalone.display;
  }

  GPUSettingsGRP grp = rec->GetGRPSettings();
  GPUSettingsRec recSet;
  GPUSettingsProcessing procSet;
  recSet = configStandalone.rec;
  procSet = configStandalone.proc;
  GPURecoStepConfiguration steps;

  if (configStandalone.setO2Settings && grp.doCompClusterDecode) {
    procSet.tpcInputWithClusterRejection = 1;
  }

  if (configStandalone.solenoidBzNominalGPU != -1e6f) {
    grp.solenoidBzNominalGPU = configStandalone.solenoidBzNominalGPU;
  }
  if (configStandalone.constBz) {
    grp.constBz = true;
  }
  if (configStandalone.TF.nMerge || configStandalone.TF.bunchSim) {
    if (grp.grpContinuousMaxTimeBin) {
      printf("ERROR: requested to overlay continuous data - not supported\n");
      return 1;
    }
    if (!configStandalone.cont) {
      printf("Continuous mode forced\n");
      configStandalone.cont = true;
    }
    if (chainTracking->GetTPCTransform()) {
      grp.grpContinuousMaxTimeBin = configStandalone.TF.timeFrameLen * ((double)GPUReconstructionTimeframe::TPCZ / (double)GPUReconstructionTimeframe::DRIFT_TIME) / chainTracking->GetTPCTransform()->getVDrift();
    }
  }
  if (configStandalone.setMaxTimeBin != -2) {
    grp.grpContinuousMaxTimeBin = configStandalone.setMaxTimeBin;
  } else if (configStandalone.cont && grp.grpContinuousMaxTimeBin == 0) {
    grp.grpContinuousMaxTimeBin = -1;
  }
  if (grp.grpContinuousMaxTimeBin < -1 && !configStandalone.noEvents) {
    printf("Invalid maxTimeBin %d\n", grp.grpContinuousMaxTimeBin);
    return 1;
  }
  if (rec->GetDeviceType() == GPUReconstruction::DeviceType::CPU) {
    printf("Standalone Test Framework for CA Tracker - Using CPU\n");
  } else {
    printf("Standalone Test Framework for CA Tracker - Using GPU\n");
  }

  configStandalone.proc.forceMemoryPoolSize = (configStandalone.proc.forceMemoryPoolSize == 1 && configStandalone.eventDisplay) ? 2 : configStandalone.proc.forceMemoryPoolSize;
  if (configStandalone.eventDisplay) {
    eventDisplay.reset(GPUDisplayFrontendInterface::getFrontend(configStandalone.display.displayFrontend.c_str()));
    if (eventDisplay.get() == nullptr) {
      throw std::runtime_error("Requested display not available");
    }
    printf("Enabling event display (%s backend)\n", eventDisplay->frontendName());
    procSet.eventDisplay = eventDisplay.get();
    if (!configStandalone.QA.noMC) {
      procSet.runMC = true;
    }
  }

  if (procSet.runQA && !configStandalone.QA.noMC) {
    procSet.runMC = true;
  }

  steps.steps = gpudatatypes::RecoStep::AllRecoSteps;
  steps.outputs.clear();
  if (configStandalone.runTRD != -1) {
    steps.steps.setBits(gpudatatypes::RecoStep::TRDTracking, configStandalone.runTRD > 0);
  } else if (chainTracking->GetTRDGeometry() == nullptr) {
    steps.steps.setBits(gpudatatypes::RecoStep::TRDTracking, false);
  }
  if (configStandalone.runCompression != -1) {
    steps.steps.setBits(gpudatatypes::RecoStep::TPCCompression, configStandalone.runCompression > 0);
  }
  if (configStandalone.runTransformation != -1) {
    steps.steps.setBits(gpudatatypes::RecoStep::TPCConversion, configStandalone.runTransformation > 0);
  }
  steps.steps.setBits(gpudatatypes::RecoStep::Refit, configStandalone.runRefit);
  if (!configStandalone.runMerger) {
    steps.steps.setBits(gpudatatypes::RecoStep::TPCMerging, false);
    steps.steps.setBits(gpudatatypes::RecoStep::TRDTracking, false);
    steps.steps.setBits(gpudatatypes::RecoStep::TPCdEdx, false);
    steps.steps.setBits(gpudatatypes::RecoStep::TPCCompression, false);
    steps.steps.setBits(gpudatatypes::RecoStep::Refit, false);
  }

  if (configStandalone.TF.bunchSim || configStandalone.TF.nMerge) {
    steps.steps.setBits(gpudatatypes::RecoStep::TRDTracking, false);
  }
  steps.inputs.set(gpudatatypes::InOutType::TPCClusters, gpudatatypes::InOutType::TRDTracklets);
  steps.steps.setBits(gpudatatypes::RecoStep::TPCDecompression, false);
  steps.inputs.setBits(gpudatatypes::InOutType::TPCCompressedClusters, false);
  if (grp.doCompClusterDecode) {
    steps.inputs.setBits(gpudatatypes::InOutType::TPCCompressedClusters, true);
    steps.inputs.setBits(gpudatatypes::InOutType::TPCClusters, false);
    steps.steps.setBits(gpudatatypes::RecoStep::TPCCompression, false);
    steps.steps.setBits(gpudatatypes::RecoStep::TPCClusterFinding, false);
    steps.steps.setBits(gpudatatypes::RecoStep::TPCDecompression, true);
  } else if (grp.needsClusterer) {
    steps.inputs.setBits(gpudatatypes::InOutType::TPCRaw, true);
    steps.inputs.setBits(gpudatatypes::InOutType::TPCClusters, false);
  } else {
    steps.steps.setBits(gpudatatypes::RecoStep::TPCClusterFinding, false);
  }

  GPUSettingsRec recSetAsync = recSet;
  GPUSettingsProcessing procSetAsync = procSet;
  GPURecoStepConfiguration stepsAsync = steps;

  // Set settings for synchronous
  GPUChainTracking::ApplySyncSettings(procSet, recSet, steps.steps, (configStandalone.testSyncAsync && !configStandalone.testSyncAsyncNoSyncSettings) || configStandalone.testSync, configStandalone.testAsync && !configStandalone.testSyncAsync, configStandalone.rundEdx);
  int32_t runAsyncQA = procSet.runQA && !configStandalone.testSyncAsyncQcInSync ? procSet.runQA : 0;
  if (configStandalone.testSyncAsync) {
    procSet.eventDisplay = nullptr;
    if (!configStandalone.testSyncAsyncQcInSync) {
      procSet.runQA = false;
    }
  }

  const auto finalizeSteps = [](GPURecoStepConfiguration& stepsCfg, GPUSettingsProcessing& procCfg) {
    if (configStandalone.recoSteps >= 0) {
      stepsCfg.steps &= configStandalone.recoSteps;
    } else {
      stepsCfg.steps.setBits(gpudatatypes::RecoStep::TPCTriggerHandling, stepsCfg.steps.isSet(gpudatatypes::RecoStep::TPCClusterFinding));
    }
    if (configStandalone.recoStepsGPU >= 0) {
      stepsCfg.stepsGPUMask &= configStandalone.recoStepsGPU;
    }

    stepsCfg.outputs.setBits(gpudatatypes::InOutType::TPCMergedTracks, stepsCfg.steps.isSet(gpudatatypes::RecoStep::TPCMerging));
    stepsCfg.outputs.setBits(gpudatatypes::InOutType::TPCCompressedClusters, stepsCfg.steps.isSet(gpudatatypes::RecoStep::TPCCompression));
    stepsCfg.outputs.setBits(gpudatatypes::InOutType::TRDTracks, stepsCfg.steps.isSet(gpudatatypes::RecoStep::TRDTracking));
    stepsCfg.outputs.setBits(gpudatatypes::InOutType::TPCClusters, stepsCfg.steps.isSet(gpudatatypes::RecoStep::TPCClusterFinding) || stepsCfg.steps.isSet(gpudatatypes::RecoStep::TPCDecompression));

    if (stepsCfg.steps.isSet(gpudatatypes::RecoStep::TRDTracking)) {
      if (procCfg.createO2Output && !procCfg.trdTrackModelO2) {
        procCfg.createO2Output = 1; // Must not be 2, to make sure TPC GPU tracks are still available for TRD
      }
    }
  };
  finalizeSteps(steps, procSet);

  rec->SetSettings(&grp, &recSet, &procSet, &steps);
  if (configStandalone.proc.doublePipeline) {
    recPipeline->SetSettings(&grp, &recSet, &procSet, &steps);
  }
  if (configStandalone.testSyncAsync) {
    // Set settings for asynchronous
    stepsAsync.steps.setBits(gpudatatypes::RecoStep::TPCDecompression, true);
    stepsAsync.steps.setBits(gpudatatypes::RecoStep::TPCdEdx, true);
    stepsAsync.steps.setBits(gpudatatypes::RecoStep::TPCCompression, false);
    stepsAsync.steps.setBits(gpudatatypes::RecoStep::TPCClusterFinding, false);
    stepsAsync.inputs.setBits(gpudatatypes::InOutType::TPCRaw, false);
    stepsAsync.inputs.setBits(gpudatatypes::InOutType::TPCClusters, false);
    stepsAsync.inputs.setBits(gpudatatypes::InOutType::TPCCompressedClusters, true);
    procSetAsync.runMC = configStandalone.testSyncAsyncMC;
    procSetAsync.runQA = runAsyncQA;
    procSetAsync.eventDisplay = eventDisplay.get();
    procSetAsync.runCompressionStatistics = 0;
    if (recSetAsync.tpc.rejectionStrategy >= GPUSettings::RejectionStrategyB) {
      procSetAsync.tpcInputWithClusterRejection = 1;
    }
    GPUChainTracking::ApplySyncSettings(procSetAsync, recSetAsync, stepsAsync.steps, false, configStandalone.testSyncAsyncNoSyncSettings < 2, configStandalone.rundEdx);
    finalizeSteps(stepsAsync, procSetAsync);
    recAsync->SetSettings(&grp, &recSetAsync, &procSetAsync, &stepsAsync);
  }

  const auto setupTriggerOutput = [](GPUChainTracking* chain) {
    struct TriggerOutput {
      GPUOutputControl control;
      std::vector<char> buffer;
    };
    static std::map<GPUChainTracking*, std::unique_ptr<TriggerOutput>> outputs;
    if (chain && chain->GetRecoSteps().isSet(gpudatatypes::RecoStep::TPCTriggerHandling)) {
      auto& out = *(outputs[chain] = std::make_unique<TriggerOutput>());
      out.control.set([&out](size_t size) -> void* {
        if (out.buffer.size() < size) {
          out.buffer.resize(size);
        }
        return out.buffer.data();
      });
      chain->SetSubOutputControl(GPUTrackingOutputs::getIndex(&GPUTrackingOutputs::tpcTriggerWords), &out.control);
    }
  };
  for (GPUChainTracking* chain : {chainTracking, chainTrackingAsync, chainTrackingPipeline}) {
    setupTriggerOutput(chain);
  }

  if (configStandalone.outputcontrolmem) {
    rec->SetOutputControl(outputmemory.get(), configStandalone.outputcontrolmem);
    if (configStandalone.proc.doublePipeline) {
      recPipeline->SetOutputControl(outputmemoryPipeline.get(), configStandalone.outputcontrolmem);
    }
  }

  o2::base::Propagator* prop = nullptr;
  prop = o2::base::Propagator::Instance(true);
  prop->setGPUField(&rec->GetParam().polynomialField);
  prop->setNominalBz(rec->GetParam().bzkG);
  prop->setMatLUT(chainTracking->GetMatLUT());
  chainTracking->SetO2Propagator(prop);
  if (chainTrackingAsync) {
    chainTrackingAsync->SetO2Propagator(prop);
  }
  if (chainTrackingPipeline) {
    chainTrackingPipeline->SetO2Propagator(prop);
  }
  procSet.o2PropagatorUseGPUField = true;

  if (rec->Init()) {
    printf("Error initializing GPUReconstruction!\n");
    return 1;
  }
  if (configStandalone.outputcontrolmem && rec->IsGPU()) {
    if (rec->registerMemoryForGPU(outputmemory.get(), configStandalone.outputcontrolmem) || (configStandalone.proc.doublePipeline && recPipeline->registerMemoryForGPU(outputmemoryPipeline.get(), configStandalone.outputcontrolmem))) {
      printf("ERROR registering memory for the GPU!!!\n");
      return 1;
    }
  }
  if (configStandalone.inputcontrolmem && rec->IsGPU()) {
    if (rec->registerMemoryForGPU(inputmemory.get(), configStandalone.inputcontrolmem)) {
      printf("ERROR registering input memory for the GPU!!!\n");
      return 1;
    }
  }
  if (configStandalone.proc.debugLevel >= 4) {
    rec->PrintKernelOccupancies();
  }
  return (0);
}

int32_t ReadEvent(int32_t n)
{
  if (configStandalone.inputcontrolmem && !configStandalone.preloadEvents) {
    rec->SetInputControl(inputmemory.get(), configStandalone.inputcontrolmem);
  }
  int32_t r = chainTracking->ReadData(std::format("{}" GPUCA_EVDUMP_FILE ".{}.dump", eventsDir, n).c_str());
  if (r) {
    return r;
  }
#if !defined(GPUCA_RUN2) && defined(GPUCA_BUILD_QA) && defined(GPUCA_STANDALONE)
  if ((configStandalone.proc.runQA || configStandalone.eventDisplay) && !configStandalone.QA.noMC) {
    GPUChainTracking* chain = (configStandalone.testSyncAsyncMC && !configStandalone.testSyncAsyncQcInSync) ? chainTrackingAsync : chainTracking;
    chain->ForceInitQA();
    chain->GetQA()->UpdateChain(chain);
    if (chain->GetQA()->ReadO2MCData(std::format("{}mc.{}.dump", eventsDir, n).c_str()) &&
        chain->GetQA()->ReadO2MCData((eventsDir + "mc.0.dump").c_str()) && configStandalone.proc.runQA) {
      throw std::runtime_error("Error reading O2 MC dump");
    }
  }
#endif
  return 0;
}

int32_t LoadEvent(int32_t iEvent, int32_t x)
{
  if (configStandalone.TF.bunchSim) {
    if (tf->LoadCreateTimeFrame(iEvent)) {
      return 1;
    }
  } else if (configStandalone.TF.nMerge) {
    if (tf->LoadMergedEvents(iEvent)) {
      return 1;
    }
  } else {
    if (ReadEvent(iEvent)) {
      return 1;
    }
  }
  if (benchmark && ((configStandalone.testAsync ? !chainTracking->mIOPtrs.tpcCompressedClusters : !chainTracking->mIOPtrs.tpcZS) || (configStandalone.runTRD > 0 && !chainTracking->mIOPtrs.nTRDTracklets))) {
    printf("Benchmark needs ZS raw input for sync / combined / alldetectors, compressed clusters for async, and TRD tracklets for alldetectors\n");
    return 1;
  }
  bool encodeZS = configStandalone.encodeZS == -1 ? (chainTracking->mIOPtrs.tpcPackedDigits && !chainTracking->mIOPtrs.tpcZS) : (bool)configStandalone.encodeZS;
  bool zsFilter = configStandalone.zsFilter == -1 ? (!encodeZS && chainTracking->mIOPtrs.tpcPackedDigits && !chainTracking->mIOPtrs.tpcZS) : (bool)configStandalone.zsFilter;
  if (encodeZS || zsFilter) {
    if (!chainTracking->mIOPtrs.tpcPackedDigits) {
      printf("Need digit input to run ZS\n");
      return 1;
    }
    if (zsFilter) {
      chainTracking->ConvertZSFilter(configStandalone.zsVersion >= 2);
    }
    if (encodeZS) {
      chainTracking->ConvertZSEncoder(configStandalone.zsVersion);
    }
  }
  if (!configStandalone.runTransformation) {
    chainTracking->mIOPtrs.clustersNative = nullptr;
  } else {
    for (int32_t i = 0; i < chainTracking->NSECTORS; i++) {
      if (chainTracking->mIOPtrs.rawClusters[i]) {
        if (configStandalone.proc.debugLevel >= 2) {
          printf("Converting Legacy Raw Cluster to Native\n");
        }
        chainTracking->ConvertRun2RawToNative();
        break;
      }
    }
  }

  if (configStandalone.stripDumpedEvents) {
    if (chainTracking->mIOPtrs.tpcZS) {
      chainTracking->mIOPtrs.tpcPackedDigits = nullptr;
    }
  }

  if (!chainTracking->mIOPtrs.clustersNative && !chainTracking->mIOPtrs.tpcPackedDigits && !chainTracking->mIOPtrs.tpcZS && !chainTracking->mIOPtrs.tpcCompressedClusters) {
    printf("Need cluster native data for on-the-fly TPC transform\n");
    return 1;
  }

  ioPtrEvents[x] = chainTracking->mIOPtrs;
  ioMemEvents[x] = std::move(chainTracking->mIOMem);
  chainTracking->mIOMem = decltype(chainTracking->mIOMem)();
  return 0;
}

void OutputStat(GPUChainTracking* t, size_t* nTracksTotal = nullptr, size_t* nClustersTotal = nullptr)
{
  int32_t nTracks = 0;
  if (t->GetProcessingSettings().createO2Output) {
    nTracks += t->mIOPtrs.nOutputTracksTPCO2;
  } else {
    nTracks = std::count_if(t->mIOPtrs.mergedTracks, t->mIOPtrs.mergedTracks + t->mIOPtrs.nMergedTracks, [](const auto& trk) { return trk.OK(); });
  }
  if (nTracksTotal && nClustersTotal) {
    static std::atomic_flag statMutex;
    stdspinlock spinlock(statMutex);
    *nTracksTotal += nTracks;
    *nClustersTotal += t->mIOPtrs.nMergedTrackHits;
  }
}

int32_t RunBenchmark(GPUReconstruction* recUse, GPUChainTracking* chainTrackingUse, int32_t runs, int32_t iEvent, size_t* nTracksTotal, size_t* nClustersTotal, int32_t threadId = 0, HighResTimer* timerPipeline = nullptr)
{
  int32_t iRun = 0, iteration = 0;
  while ((iteration = nIteration.fetch_add(1)) < runs) {
    if (configStandalone.runs > 1) {
      printf("Run %d (thread %d)\n", iteration + 1, threadId);
    }
    if (configStandalone.runsInit > 0 && configStandalone.proc.debugCSV.empty()) {
      recUse->SetResetTimers(iRun + (benchmark ? iEvent - configStandalone.StartEvent : 0) < configStandalone.runsInit);
    }
    if (benchmark && !configStandalone.proc.doublePipeline) {
      recUse->SetDebugLevelTmp(-100, iteration != runs - 1 || iEvent != configStandalone.nEvents - 1);
    }
    if (configStandalone.outputcontrolmem) {
      recUse->SetOutputControl(threadId ? outputmemoryPipeline.get() : outputmemory.get(), configStandalone.outputcontrolmem);
    }

    if (configStandalone.testSyncAsync) {
      printf("Running synchronous phase\n");
    }
    const GPUTrackingInOutPointers& ioPtrs = ioPtrEvents[!configStandalone.preloadEvents ? 0 : (configStandalone.proc.doublePipeline ? (iteration % ioPtrEvents.size()) : (iEvent - configStandalone.StartEvent))];
    chainTrackingUse->mIOPtrs = ioPtrs;
    if (timerPipeline && iRun == 0 && !gMultiProcess.Barrier("pipeline start", 2)) { // Both pipeline threads (of all processes with multiProcess) start their first timed iteration together
      nIteration.store(runs);
      return 1;
    }
    if (iteration == (configStandalone.proc.doublePipeline ? 2 : (configStandalone.runs - 1))) {
      if (configStandalone.proc.doublePipeline && timerPipeline) {
        timerPipeline->Start();
      }
      if (configStandalone.controlProfiler) {
        rec->startGPUProfiling();
      }
    }
    int32_t tmpRetVal = recUse->RunChains();
    int32_t iterationEnd = nIterationEnd.fetch_add(1);
    if (iterationEnd == configStandalone.runs - 1) {
      if (configStandalone.proc.doublePipeline && timerPipeline) {
        timerPipeline->Stop();
        if (!gMultiProcess.Barrier("pipeline end")) {
          tmpRetVal = 1;
        }
      }
      if (configStandalone.controlProfiler) {
        rec->endGPUProfiling();
      }
    }

    if (tmpRetVal == GPUReconstruction::retValValue::retOk || tmpRetVal == GPUReconstruction::retValValue::retDoExit) {
      OutputStat(chainTrackingUse, iRun == 0 ? nTracksTotal : nullptr, iRun == 0 ? nClustersTotal : nullptr);
    }

    if (tmpRetVal == GPUReconstruction::retValValue::retOk && configStandalone.testSyncAsync) {
      vecpod<char> compressedTmpMem(chainTracking->mIOPtrs.tpcCompressedClusters->totalDataSize);
      memcpy(compressedTmpMem.data(), (const void*)chainTracking->mIOPtrs.tpcCompressedClusters, chainTracking->mIOPtrs.tpcCompressedClusters->totalDataSize);
      o2::tpc::CompressedClusters tmp(*chainTracking->mIOPtrs.tpcCompressedClusters);
      syncAsyncDecodedClusters = tmp.nAttachedClusters + tmp.nUnattachedClusters;
      printf("Running asynchronous phase from %'u compressed clusters\n", syncAsyncDecodedClusters);

      chainTrackingAsync->mIOPtrs = ioPtrs;
      chainTrackingAsync->mIOPtrs.tpcCompressedClusters = (o2::tpc::CompressedClustersFlat*)compressedTmpMem.data();
      chainTrackingAsync->mIOPtrs.tpcZS = nullptr;
      chainTrackingAsync->mIOPtrs.tpcPackedDigits = nullptr;
      chainTrackingAsync->mIOPtrs.mcInfosTPC = nullptr;
      chainTrackingAsync->mIOPtrs.nMCInfosTPC = 0;
      chainTrackingAsync->mIOPtrs.mcInfosTPCCol = nullptr;
      chainTrackingAsync->mIOPtrs.nMCInfosTPCCol = 0;
      chainTrackingAsync->mIOPtrs.mcLabelsTPC = nullptr;
      chainTrackingAsync->mIOPtrs.nMCLabelsTPC = 0;
      for (int32_t i = 0; i < chainTracking->NSECTORS; i++) {
        chainTrackingAsync->mIOPtrs.clusterData[i] = nullptr;
        chainTrackingAsync->mIOPtrs.nClusterData[i] = 0;
        chainTrackingAsync->mIOPtrs.rawClusters[i] = nullptr;
        chainTrackingAsync->mIOPtrs.nRawClusters[i] = 0;
      }
      chainTrackingAsync->mIOPtrs.clustersNative = nullptr;
      if (configStandalone.testSyncAsyncMC) {
        chainTrackingAsync->GenerateCompressionMCLabels(*chainTracking);
      }
      if (configStandalone.dumpEvents == 2 && iRun == 0) {
        chainTrackingAsync->DumpData(std::format("event.{}.dump", iEvent - configStandalone.StartEvent).c_str());
        if (iEvent == configStandalone.StartEvent) {
          GPUSettingsGRP grpAsync = recAsync->GetGRPSettings();
          grpAsync.needsClusterer = 0;
          grpAsync.doCompClusterDecode = 1;
          recAsync->DumpSettings("", &grpAsync);
        }
      }
      if (configStandalone.runsInit > 0 && configStandalone.proc.debugCSV.empty()) {
        recAsync->SetResetTimers(iRun < configStandalone.runsInit);
      }
      tmpRetVal = recAsync->RunChains();
      if (tmpRetVal == GPUReconstruction::retValValue::retOk || tmpRetVal == GPUReconstruction::retValValue::retDoExit) {
        OutputStat(chainTrackingAsync, nullptr, nullptr);
      }
      recAsync->ClearAllocatedMemory();
    }
    recUse->ClearAllocatedMemory();

    if (tmpRetVal == GPUReconstruction::retValValue::retDoExit) {
      configStandalone.continueOnError = 0; // Forced exit from event display loop
      configStandalone.promptOnExit = 0;
    }
    if (tmpRetVal == GPUReconstruction::retValValue::retNonFatalErrorCode && configStandalone.proc.ignoreNonFatalGPUErrors) {
      printf("GPU Standalone Benchmark: Non-FATAL GPU error occurred, ignoring\n");
    } else if (tmpRetVal && !configStandalone.continueOnError) {
      if (tmpRetVal != GPUReconstruction::retValValue::retDoExit) {
        printf("GPU Standalone Benchmark: Error occurred\n");
      }
      nIteration.store(runs); // Stop also the other thread of the double pipeline
      return 1;
    }
    iRun++;
  }
  if (configStandalone.proc.doublePipeline) {
    recUse->ClearAllocatedMemory();
  }
  nIteration.store(runs);
  return 0;
}

int32_t main(int argc, char** argv)
{
  std::unique_ptr<GPUReconstruction> recUnique, recUniqueAsync, recUniquePipeline;

  if (ReadConfiguration(argc, argv) || gMultiProcess.Init(configStandalone.multiProcess, []() { configStandalone.proc.debugLevel = -1; })) {
    return 1;
  }
  configStandalone.proc.runsStandalone = true;
  eventsDir = std::string(configStandalone.absoluteEventsDir ? "" : "events/") + configStandalone.eventsDir + "/";

  GPUSettingsDeviceBackend deviceSet;
  deviceSet.deviceType = configStandalone.runGPU ? gpudatatypes::GetDeviceType(configStandalone.gpuType.c_str()) : gpudatatypes::DeviceType::CPU;
  deviceSet.forceDeviceType = configStandalone.runGPUforce;
  deviceSet.master = nullptr;
  recUnique.reset(GPUReconstruction::CreateInstance(deviceSet));
  rec = recUnique.get();
  deviceSet.master = rec;
  if (configStandalone.testSyncAsync) {
    recUniqueAsync.reset(GPUReconstruction::CreateInstance(deviceSet));
    recAsync = recUniqueAsync.get();
  }
  if (configStandalone.proc.doublePipeline) {
    recUniquePipeline.reset(GPUReconstruction::CreateInstance(deviceSet));
    recPipeline = recUniquePipeline.get();
  }
  if (rec == nullptr || (configStandalone.testSyncAsync && recAsync == nullptr) || (configStandalone.proc.doublePipeline && recPipeline == nullptr)) {
    printf("Error initializing GPUReconstruction\n");
    return 1;
  }
  if (benchmark && rec->IsGPU() != benchmarkGPU) {
    printf("Invalid --benchmark %s: device type contradicts the benchmark\n", configStandalone.benchmark);
    return 1;
  }
  if (benchmark && benchmarkGPU && rec->backendSupportsRTC()) {
    configStandalone.proc.rtc.enable = configStandalone.proc.rtc.cacheOutput = true;
  }
  rec->SetDebugLevelTmp(configStandalone.proc.debugLevel);
  chainTracking = rec->AddChain<GPUChainTracking>();
  if (configStandalone.testSyncAsync) {
    if (configStandalone.proc.debugLevel >= 3) {
      recAsync->SetDebugLevelTmp(configStandalone.proc.debugLevel);
    }
    chainTrackingAsync = recAsync->AddChain<GPUChainTracking>();
  }
  if (configStandalone.proc.doublePipeline) {
    if (configStandalone.proc.debugLevel >= 3) {
      recPipeline->SetDebugLevelTmp(configStandalone.proc.debugLevel);
    }
    chainTrackingPipeline = recPipeline->AddChain<GPUChainTracking>();
    chainTrackingPipeline->SetQAFromForeignChain(chainTracking);
  }
  if (!configStandalone.proc.doublePipeline) {
    chainITS = rec->AddChain<GPUChainITS>();
    if (configStandalone.testSyncAsync) {
      chainITSAsync = recAsync->AddChain<GPUChainITS>();
    }
  }

  if (configStandalone.recreateTrivialCalibObjects) {
    CreateTrivialCalibObjects(configStandalone.recreateTrivialCalibObjects);
    return 0;
  }

  if (SetupReconstruction()) {
    return 1;
  }

  if (configStandalone.seed == -1) {
    std::random_device rd;
    configStandalone.seed = (int32_t)rd();
    printf("Using random seed %d\n", configStandalone.seed);
  }

  GPUReconstruction::SeedRandom(configStandalone.seed);

  nEventsInDirectory = 0;
  if (!configStandalone.noEvents) {
    while (std::filesystem::exists(std::format("{}" GPUCA_EVDUMP_FILE ".{}.dump", eventsDir, nEventsInDirectory))) {
      nEventsInDirectory++;
    }
  }

  if (configStandalone.TF.bunchSim || configStandalone.TF.nMerge) {
    tf = std::make_unique<GPUReconstructionTimeframe>(chainTracking, ReadEvent, nEventsInDirectory);
  }

  if (configStandalone.eventGenerator) {
    genEvents::RunEventGenerator(chainTracking, eventsDir);
    return 0;
  }

  int32_t nEvents = configStandalone.nEvents;
  if (configStandalone.TF.bunchSim) {
    nEvents = configStandalone.nEvents > 0 ? configStandalone.nEvents : 1;
  } else {
    if (nEvents == -1 || nEvents > nEventsInDirectory) {
      if (nEvents >= 0) {
        printf("Only %d events available in directory %s (%d events requested)\n", nEventsInDirectory, eventsDir.c_str(), nEvents);
        if (benchmark) {
          return 1;
        }
      }
      nEvents = nEventsInDirectory;
    }
    if (nEvents == 0 && !configStandalone.noEvents) {
      printf("No event data found in event folder\n");
    }
    if (configStandalone.TF.nMerge > 1) {
      nEvents /= configStandalone.TF.nMerge;
    }
  }

  if (configStandalone.preloadEvents && configStandalone.StartEvent >= nEvents) {
    printf("Start event %d beyond the %d available events\n", configStandalone.StartEvent, nEvents);
    return 1;
  }
  ioPtrEvents.resize(configStandalone.preloadEvents ? (nEvents - configStandalone.StartEvent) : 1);
  ioMemEvents.resize(configStandalone.preloadEvents ? (nEvents - configStandalone.StartEvent) : 1);
  if (configStandalone.preloadEvents) {
    printf("Preloading events%s", configStandalone.proc.debugLevel >= 2 ? "\n" : "");
    fflush(stdout);
    for (int32_t i = 0; i < nEvents - configStandalone.StartEvent; i++) {
      if (LoadEvent(configStandalone.StartEvent + i, i)) {
        return 1;
      }
      printf(configStandalone.proc.debugLevel >= 2 ? "Loading event %d\n" : " %d", i + configStandalone.StartEvent);
      fflush(stdout);
    }
    printf("\n");
  }

  std::unique_ptr<std::thread> pipelineThread;
  if (configStandalone.proc.doublePipeline) {
    pipelineThread = std::make_unique<std::thread>([]() { rec->RunPipelineWorker(); });
  }

  int32_t retVal = 1;
  double timePerEvent = 0.; // Exchanged between the processes with multiProcess
  if (!gMultiProcess.Barrier("start")) {
    goto breakrun;
  }
  for (int32_t iRunOuter = 0; iRunOuter < configStandalone.runs2; iRunOuter++) {
    if (configStandalone.QA.inputHistogramsOnly) {
      chainTracking->ForceInitQA();
      break;
    }
    if (configStandalone.runs2 > 1) {
      printf("\nRUN2: %d\n", iRunOuter);
    }
    size_t nTracksTotal = 0;
    size_t nClustersTotal = 0;
    int32_t nEventsProcessed = 0;

    if (configStandalone.noEvents) {
      nEvents = 1;
      configStandalone.StartEvent = 0;
      chainTracking->ClearIOPointers();
    }

    for (int32_t iEvent = configStandalone.StartEvent; iEvent < nEvents; iEvent++) {
      if (iEvent != configStandalone.StartEvent) {
        printf("\n");
      }
      if (!configStandalone.noEvents && !configStandalone.preloadEvents) {
        HighResTimer timerLoad;
        timerLoad.Start();
        if (LoadEvent(iEvent, 0)) {
          goto breakrun;
        }
        if (configStandalone.dumpEvents == 1) {
          chainTracking->DumpData(std::format("event.{}.dump", nEventsProcessed).c_str());
          if (nEventsProcessed == 0) {
            rec->DumpSettings();
          }
        }

        if (configStandalone.overrideMaxTimebin && (chainTracking->mIOPtrs.clustersNative || chainTracking->mIOPtrs.tpcPackedDigits || chainTracking->mIOPtrs.tpcZS)) {
          GPUSettingsGRP grp = rec->GetGRPSettings();
          if (grp.grpContinuousMaxTimeBin == 0) {
            printf("Cannot override max time bin for non-continuous data!\n");
          } else {
            grp.grpContinuousMaxTimeBin = chainTracking->mIOPtrs.tpcZS ? GPUReconstructionConvert::GetMaxTimeBin(*chainTracking->mIOPtrs.tpcZS) : (chainTracking->mIOPtrs.tpcPackedDigits ? GPUReconstructionConvert::GetMaxTimeBin(*chainTracking->mIOPtrs.tpcPackedDigits) : GPUReconstructionConvert::GetMaxTimeBin(*chainTracking->mIOPtrs.clustersNative));
            printf("Max time bin set to %d\n", grp.grpContinuousMaxTimeBin);
            rec->UpdateSettings(&grp);
            if (recAsync) {
              recAsync->UpdateSettings(&grp);
            }
            if (recPipeline) {
              recPipeline->UpdateSettings(&grp);
            }
          }
        }
        printf("Loading time: %'d us\n", (int32_t)(1000000 * timerLoad.GetCurrentElapsedTime()));
      }

      nIteration.store(0);
      nIterationEnd.store(0);
      double pipelineWalltime = 1.;
      if (configStandalone.noEvents) {
        printf("No processing, no events loaded\n");
      } else if (configStandalone.proc.doublePipeline) {
        printf(configStandalone.preloadEvents ? "Processing Events %d to %d in Pipeline\n" : "Processing Event %d in Pipeline %d times\n", iEvent, configStandalone.preloadEvents ? std::min(iEvent + configStandalone.runs - 1, nEvents - 1) : configStandalone.runs);
        HighResTimer timerPipeline;
        if (configStandalone.proc.debugLevel < 2 && (RunBenchmark(rec, chainTracking, 1, iEvent, &nTracksTotal, &nClustersTotal) || RunBenchmark(recPipeline, chainTrackingPipeline, 2, iEvent, &nTracksTotal, &nClustersTotal))) {
          goto breakrun;
        }
        auto pipeline1 = std::async(std::launch::async, RunBenchmark, rec, chainTracking, configStandalone.runs, iEvent, &nTracksTotal, &nClustersTotal, 0, &timerPipeline);
        auto pipeline2 = std::async(std::launch::async, RunBenchmark, recPipeline, chainTrackingPipeline, configStandalone.runs, iEvent, &nTracksTotal, &nClustersTotal, 1, &timerPipeline);
        if (pipeline1.get() || pipeline2.get()) {
          goto breakrun;
        }
        timePerEvent = pipelineWalltime = timerPipeline.GetElapsedTime() / (configStandalone.runs - 2);
        printf("Pipeline wall time: %f, %d iterations, %f per event\n", timerPipeline.GetElapsedTime(), configStandalone.runs - 2, pipelineWalltime);
      } else {
        printf("Processing Event %d\n", iEvent);
        if (RunBenchmark(rec, chainTracking, configStandalone.runs, iEvent, &nTracksTotal, &nClustersTotal)) {
          goto breakrun;
        }
        timePerEvent = rec->GetStatWallTime() / 1000000.;
      }
      nEventsProcessed++;

      if (configStandalone.timeFrameTime) { // TODO: Update output and computation
        double nClusters = chainTracking->GetProcessors()->tpcMerger.NClusters();
        if (nClusters > 0) {
          const int32_t nOrbits = 32;
          const double colRate = 50000;
          const double orbitRate = 11245;
          const double nClsPerTF = 755851. * nOrbits * colRate / orbitRate;
          double timePerTF = (configStandalone.proc.doublePipeline ? pipelineWalltime : ((configStandalone.proc.debugLevel ? rec->GetStatKernelTime() : rec->GetStatWallTime()) / 1000000.)) * nClsPerTF / nClusters;
          const double nGPUsReq = timePerTF * orbitRate / nOrbits;
          std::string stat = std::format("Sync phase: {:.2f} sec per {} orbit TF, {:.1f} GPUs required", timePerTF, nOrbits, nGPUsReq);
          if (configStandalone.testSyncAsync) {
            timePerTF = (configStandalone.proc.debugLevel ? recAsync->GetStatKernelTime() : recAsync->GetStatWallTime()) / 1000000. * nClsPerTF / nClusters;
            stat += std::format(" - Async phase: {:f} sec per TF", timePerTF);
          }
          printf("%s (Measured %s time - Extrapolated from %d clusters to %d)\n", stat.c_str(), configStandalone.proc.debugLevel ? "kernel" : "wall", (int32_t)nClusters, (int32_t)nClsPerTF);
        }
      }
      if (configStandalone.testSyncAsync && chainTracking->mIOPtrs.clustersNative && chainTrackingAsync->mIOPtrs.clustersNative) {
        uint32_t rejected = chainTracking->mIOPtrs.clustersNative->nClustersTotal - syncAsyncDecodedClusters;
        float rejectionPercentage = (rejected) * 100.f / chainTracking->mIOPtrs.clustersNative->nClustersTotal;
        printf("Cluster Rejection: Sync: %'u, Compressed %'u, Async %'u, Rejected %'u (%7.2f%%)\n", chainTracking->mIOPtrs.clustersNative->nClustersTotal, syncAsyncDecodedClusters, chainTrackingAsync->mIOPtrs.clustersNative->nClustersTotal, rejected, rejectionPercentage);
      }

      if (configStandalone.preloadEvents && configStandalone.proc.doublePipeline) {
        break;
      }
    }
    if (nEventsProcessed > 1) {
      printf("Total: %zu clusters, %zu tracks\n", nClustersTotal, nTracksTotal);
    }
  }
  retVal = 0;

breakrun:
  if (rec->GetProcessingSettings().memoryAllocationStrategy == GPUMemoryResource::ALLOCATION_GLOBAL) {
    rec->PrintMemoryMax();
  }
  fflush(stdout); // Deinitialization can print to stderr, which must not end up within buffered stdout lines

#ifndef _WIN32
  if (configStandalone.proc.runQA && configStandalone.fpe) {
#ifdef __linux__
    fedisableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
#endif
  }
#endif

  if (configStandalone.proc.doublePipeline) {
    rec->TerminatePipelineWorker();
    pipelineThread->join();
  }

  rec->Finalize();
  if (configStandalone.outputcontrolmem && rec->IsGPU()) {
    if (rec->unregisterMemoryForGPU(outputmemory.get()) || (configStandalone.proc.doublePipeline && recPipeline->unregisterMemoryForGPU(outputmemoryPipeline.get()))) {
      printf("Error unregistering memory\n");
    }
  }
  rec->Exit();
  if (const auto [average, maximum] = gMultiProcess.Finish(retVal, timePerEvent); average >= 0.) {
    printf("Multi-process: %u processes, average per event per process: %f (average %f, max %f)\n", configStandalone.multiProcess, average / configStandalone.multiProcess, average, maximum);
  }

  if (configStandalone.promptOnExit) {
    printf("Press a key to exit!\n");
    getchar();
  }
  return retVal;
}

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

/// \file GPUChainTrackingTRD.cxx
/// \author David Rohr

#include "GPUChainTracking.h"
#include "GPULogging.h"
#include "GPUO2DataTypes.h"
#include "GPUTRDTrackletWord.h"
#include "GPUTRDTrackletLabels.h"
#include "GPUTRDTrack.h"
#include "GPUTRDTracker.h"
#include "GPUTrackingInputProvider.h"
#include "GPUTRDTrackerKernels.h"
#include "GPUConstantMem.h"
#include "utils/strtag.h"
#include <stdexcept>
#include <type_traits>

using namespace o2::gpu;
using namespace o2::trd;

int32_t GPUChainTracking::RunTRDTracking()
{
  return GetProcessingSettings().trdTrackModelO2 ? RunTRDTrackingInternal<GPUTRDTrackerKernels::o2Version>() : RunTRDTrackingInternal<GPUTRDTrackerKernels::gpuVersion>();
}

template <int32_t I>
int32_t GPUChainTracking::RunTRDTrackingInternal()
{
  auto& Tracker = processors()->getTRDTracker<I>();
  if (!Tracker.IsInitialized()) {
    return 1;
  }

  Tracker.Reset();
  if (mIOPtrs.nTRDTracklets == 0) {
    mIOPtrs.nTRDTracks = 0;
    mIOPtrs.trdTracks = nullptr;
    mIOPtrs.trdTracksO2 = nullptr;
    return 0;
  }
  if (GetRecoStepsGPU() & RecoStep::TPCMerging) {
    SynchronizeStream(OutputStream()); // TODO: Improve the TRD tracking to select / load the TPC tracks on the GPU, and get rid of this synchronization. For now, we need the TPC tracks on the host.
  }

  bool isTriggeredEvent = (param().continuousMaxTimeBin == 0);

  if (!isTriggeredEvent) {
    Tracker.SetProcessPerTimeFrame(true);
  }

  Tracker.SetGenerateSpacePoints(mIOPtrs.trdSpacePoints == nullptr);

  mRec->PushNonPersistentMemory(qStr2Tag("TRDTRACK"));
  SetupGPUProcessor(&Tracker, true);

  constexpr bool gpuVersion = I == GPUTRDTrackerKernels::gpuVersion;
  static_assert(gpuVersion || I == GPUTRDTrackerKernels::o2Version, "Invalid TRD tracker version");
  const auto getTrack = [this](uint32_t i) -> const auto& {
    if constexpr (gpuVersion) {
      return mIOPtrs.mergedTracks[i];
    } else {
      return mIOPtrs.outputTracksTPCO2[i];
    }
  };
  const auto toTRDTrack = [](const auto& trk) {
    if constexpr (gpuVersion) {
      return GPUTRDTrackGPU(trk.OuterParam());
    } else {
      return GPUTRDTrack(trk);
    }
  };
  const uint32_t nTracks = gpuVersion ? mIOPtrs.nMergedTracks : mIOPtrs.nOutputTracksTPCO2;
  for (uint32_t i = 0; i < nTracks; i++) {
    const auto& trk = getTrack(i);
    if (!Tracker.PreCheckTrackTRDCandidate(trk)) {
      continue;
    }
    const auto trktrd = toTRDTrack(trk);
    if (!Tracker.CheckTrackTRDCandidate(trktrd)) {
      continue;
    }
    typename std::remove_reference_t<decltype(Tracker)>::HelperTrackAttributes trkAttribs, *trkAttribsPtr{nullptr};
    if (!isTriggeredEvent) {
      const float tpcTBinMUS = 0.199606f;
      if constexpr (gpuVersion) {
        trkAttribs.mTime = trk.GetParam().GetTOffset() * tpcTBinMUS;
        trkAttribs.mTimeAddMax = 50.f;                             // half of a TPC drift time in us
        trkAttribs.mTimeSubMax = 50.f;                             // half of a TPC drift time in us
        trkAttribs.mSide = trk.CCE() ? 0 : (trk.CSide() ? 1 : -1); // 1 / -1: only C-side / A-side clusters
      } else {
        trkAttribs.mTime = trk.getTime0() * tpcTBinMUS;
        trkAttribs.mTimeAddMax = trk.getDeltaTFwd() * tpcTBinMUS;
        trkAttribs.mTimeSubMax = trk.getDeltaTBwd() * tpcTBinMUS;
        trkAttribs.mSide = trk.hasASideClustersOnly() ? -1 : (trk.hasCSideClustersOnly() ? 1 : 0);
      }
      trkAttribsPtr = &trkAttribs;
    }
    if (Tracker.LoadTrack(trktrd, i, false, trkAttribsPtr)) {
      return 1;
    }
  }

  DoTRDGPUTracking<I>();

  mIOPtrs.nTRDTracks = Tracker.NTracks();
  mIOPtrs.trdTracks = nullptr;
  mIOPtrs.trdTracksO2 = nullptr;
  if constexpr (gpuVersion) {
    mIOPtrs.trdTracks = Tracker.Tracks();
  } else {
    mIOPtrs.trdTracksO2 = Tracker.Tracks();
  }
  mRec->PopNonPersistentMemory(RecoStep::TRDTracking, qStr2Tag("TRDTRACK"));

  return 0;
}

template <int32_t I, class T>
int32_t GPUChainTracking::DoTRDGPUTracking(T* externalInstance)
{
  bool doGPU = GetRecoStepsGPU() & RecoStep::TRDTracking;
  auto* Tracker = &processors()->getTRDTracker<I>();
  auto* TrackerShadow = doGPU ? &processorsShadow()->getTRDTracker<I>() : Tracker;
  if (externalInstance) {
    if constexpr (std::is_same_v<decltype(Tracker), decltype(externalInstance)>) {
      Tracker = externalInstance;
    } else {
      throw std::runtime_error("Must not provide external instance that does not match template type");
    }
  }
  Tracker->PrepareTracking(this);

  int32_t useStream = 0;

  const auto& holdContext = GetThreadContext();
  SetupGPUProcessor(Tracker, false);
  if (doGPU) {
    TrackerShadow->OverrideGPUGeometry(reinterpret_cast<GPUTRDGeometry*>(mFlatObjectsDevice.mCalibObjects.trdGeometry));
    mInputsHost->mNTRDTracklets = mInputsShadow->mNTRDTracklets = processorsShadow()->ioPtrs.nTRDTracklets = mIOPtrs.nTRDTracklets;
    mInputsHost->mNTRDTriggerRecords = mInputsShadow->mNTRDTriggerRecords = processorsShadow()->ioPtrs.nTRDTriggerRecords = mIOPtrs.nTRDTriggerRecords;
    mInputsHost->mDoSpacepoints = mInputsShadow->mDoSpacepoints = !Tracker->GenerateSpacepoints();
    AllocateRegisteredMemory(mInputsHost->mResourceTRD);
    processorsShadow()->ioPtrs.trdTracklets = mInputsShadow->mTRDTracklets;
    processorsShadow()->ioPtrs.trdSpacePoints = Tracker->GenerateSpacepoints() ? TrackerShadow->SpacePoints() : mInputsShadow->mTRDSpacePoints;
    if constexpr (std::is_same_v<decltype(processorsShadow()->ioPtrs.trdTracks), decltype(TrackerShadow->Tracks())>) {
      processorsShadow()->ioPtrs.trdTracks = TrackerShadow->Tracks();
    } else {
      processorsShadow()->ioPtrs.trdTracks = nullptr;
    }
    processorsShadow()->ioPtrs.nTRDTracks = mIOPtrs.nTRDTracks;
    processorsShadow()->ioPtrs.trdTriggerTimes = mInputsShadow->mTRDTriggerTimes;
    processorsShadow()->ioPtrs.trdTrackletIdxFirst = mInputsShadow->mTRDTrackletIdxFirst;
    GPUMemCpy(RecoStep::TRDTracking, mInputsShadow->mTRDTracklets, mIOPtrs.trdTracklets, sizeof(*mIOPtrs.trdTracklets) * mIOPtrs.nTRDTracklets, useStream, true);
    if (!Tracker->GenerateSpacepoints()) {
      GPUMemCpy(RecoStep::TRDTracking, mInputsShadow->mTRDSpacePoints, mIOPtrs.trdSpacePoints, sizeof(*mIOPtrs.trdSpacePoints) * mIOPtrs.nTRDTracklets, useStream, true);
    }
    GPUMemCpy(RecoStep::TRDTracking, mInputsShadow->mTRDTriggerTimes, mIOPtrs.trdTriggerTimes, sizeof(*mIOPtrs.trdTriggerTimes) * mIOPtrs.nTRDTriggerRecords, useStream, true);
    GPUMemCpy(RecoStep::TRDTracking, mInputsShadow->mTRDTrackletIdxFirst, mIOPtrs.trdTrackletIdxFirst, sizeof(*mIOPtrs.trdTrackletIdxFirst) * mIOPtrs.nTRDTriggerRecords, useStream, true);
    if (mIOPtrs.trdTrigRecMask) {
      processorsShadow()->ioPtrs.trdTrigRecMask = mInputsShadow->mTRDTrigRecMask;
      GPUMemCpy(RecoStep::TRDTracking, mInputsShadow->mTRDTrigRecMask, mIOPtrs.trdTrigRecMask, sizeof(*mIOPtrs.trdTrigRecMask) * mIOPtrs.nTRDTriggerRecords, useStream, true);
    } else {
      processorsShadow()->ioPtrs.trdTrigRecMask = nullptr;
    }
    WriteToConstantMemory(RecoStep::TRDTracking, &GPUConstantMem::ioPtrs, processorsShadow()->ioPtrs, useStream);
    WriteToConstantMemory(RecoStep::TRDTracking, (char*)&processors()->getTRDTracker<I>() - (char*)processors(), TrackerShadow, sizeof(*TrackerShadow), useStream);
  }

  TransferMemoryResourcesToGPU(RecoStep::TRDTracking, Tracker, useStream);
  const auto prop = getKernelProperties<GPUTRDTrackerKernels, I>();
  const uint32_t nBlocks = std::min<uint32_t>(prop.minBlocks * BlockCount(), mRec->GetMaxBackendThreads() / prop.nThreads); // The kernel uses per-thread scratch memory indexed by the global id, allocated for GetMaxBackendThreads() threads
  runKernel<GPUTRDTrackerKernels, I>(GetGridBlk(nBlocks, useStream), externalInstance ? Tracker : nullptr);
  TransferMemoryResourcesToHost(RecoStep::TRDTracking, Tracker, useStream);
  SynchronizeStream(useStream);

  if (GetProcessingSettings().debugLevel >= 2 && !GetProcessingSettings().debugSilent) {
    GPUInfo("GPU TRD tracker Finished");
  }
  return (0);
}

template int32_t GPUChainTracking::DoTRDGPUTracking<GPUTRDTrackerKernels::gpuVersion>(GPUTRDTrackerGPU*);
template int32_t GPUChainTracking::DoTRDGPUTracking<GPUTRDTrackerKernels::gpuVersion>(GPUTRDTracker*);
template int32_t GPUChainTracking::DoTRDGPUTracking<GPUTRDTrackerKernels::o2Version>(GPUTRDTracker*);
template int32_t GPUChainTracking::DoTRDGPUTracking<GPUTRDTrackerKernels::o2Version>(GPUTRDTrackerGPU*);

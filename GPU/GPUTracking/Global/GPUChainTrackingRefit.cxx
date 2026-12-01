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

/// \file GPUChainTrackingRefit.cxx
/// \author David Rohr

#include "GPUChainTracking.h"
#include "GPUChainTrackingGetters.inc"
#include "GPULogging.h"
#include "GPUO2DataTypes.h"
#include "GPUTrackingRefit.h"
#include "GPUConstantMem.h"
#include "GPUTrackingRefitKernel.h"
#include "GPUChainTrackingDebug.h"
#include "DetectorsBase/Propagator.h"
#include <stdexcept>

using namespace o2::gpu;

int32_t GPUChainTracking::RunRefit()
{
  bool doGPU = GetRecoStepsGPU() & RecoStep::Refit;
  if (!param().rec.trackingRefitGPUModel && (GetO2Propagator() == nullptr || GetO2Propagator()->getMatLUT() == nullptr)) {
    throw std::runtime_error("Track refit with the TrackParCov model (trackingRefitGPUModel = 0) needs the material LUT, but none is loaded");
  }
  if (GetRecoStepsGPU() & RecoStep::TPCMerging) {
    SynchronizeStream(OutputStream()); // TODO: Fix synchronization: merger does not need to copy if we run the refit in the first place
  }
  GPUTrackingRefitProcessor& Refit = processors()->trackingRefit;
  GPUTrackingRefitProcessor& RefitShadow = doGPU ? processorsShadow()->trackingRefit : Refit;

  [[maybe_unused]] const auto& holdContext = GetThreadContext();
  SetupGPUProcessor(&Refit, false);
  RefitShadow.SetPtrsFromGPUConstantMem(processorsShadow(), doGPU ? &processorsDevice()->param : nullptr);
  RefitShadow.SetPropagator(doGPU ? processorsShadow()->calibObjects.o2Propagator : GetO2Propagator());
  GPUTPCGMMerger& Merger = processors()->tpcMerger;
  GPUTPCGMMerger& MergerShadow = doGPU ? processorsShadow()->tpcMerger : Merger;
  const bool o2Tracks = param().rec.trackingRefitO2Tracks;
  RefitShadow.mPTracks = MergerShadow.MergedTracks();
  if (o2Tracks) {
    RefitShadow.mPTracksO2 = MergerShadow.OutputTracksTPCO2();
    RefitShadow.mNTracksO2 = Merger.NOutputTracksTPCO2();
    RefitShadow.SetTrackHitReferences(MergerShadow.OutputClusRefsTPCO2());
  }
  WriteToConstantMemory(RecoStep::Refit, (char*)&processors()->trackingRefit - (char*)processors(), &RefitShadow, sizeof(RefitShadow), 0);
  if (o2Tracks) {
    if (param().rec.trackingRefitGPUModel) {
      runKernel<GPUTrackingRefitKernel, GPUTrackingRefitKernel::mode2O2asGPU>(GetGrid(Merger.NOutputTracksTPCO2(), 0));
    } else {
      runKernel<GPUTrackingRefitKernel, GPUTrackingRefitKernel::mode3O2asTrackParCov>(GetGrid(Merger.NOutputTracksTPCO2(), 0));
    }
    TransferMemoryResourceLinkToHost(RecoStep::Refit, Merger.MemoryResOutputO2(), 0);
  } else {
    if (param().rec.trackingRefitGPUModel) {
      runKernel<GPUTrackingRefitKernel, GPUTrackingRefitKernel::mode0asGPU>(GetGrid(mIOPtrs.nMergedTracks, 0));
    } else {
      runKernel<GPUTrackingRefitKernel, GPUTrackingRefitKernel::mode1asTrackParCov>(GetGrid(mIOPtrs.nMergedTracks, 0));
    }
    TransferMemoryResourceLinkToHost(RecoStep::Refit, Merger.MemoryResOutput(), 0);
  }
  SynchronizeStream(0);
  if (o2Tracks) {
    DoDebugAndDump(RecoStep::Refit, GPUChainTrackingDebugFlags::TrackingRefit, false, Merger, &GPUTPCGMMerger::DumpFinalO2, *mDebugFile, "Tracking Refit O2 Tracks");
  } else {
    DoDebugAndDump(RecoStep::Refit, GPUChainTrackingDebugFlags::TrackingRefit, false, Merger, &GPUTPCGMMerger::DumpRefit, *mDebugFile, "Tracking Refit");
  }
  return 0;
}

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

/// \file GPUTPCGMPropagator.inc
/// \author Sergey Gorbunov, David Rohr

#ifndef GPUTPCGMPROPAGATOR_INC_H
#define GPUTPCGMPROPAGATOR_INC_H

#include "GPUTPCGMPropagator.h"
#include "GPUParam.h"

namespace o2::gpu
{

GPUdi() GPUAlwaysInline() int32_t GPUTPCGMPropagator::RejectCluster(float chi2Y, float chi2Z, uint8_t clusterState, const GPUParam& param)
{
  if (chi2Y > param.rec.tpc.maxChi2Y || chi2Z > param.rec.tpc.maxChi2Z) {
    return 2;
  }
  if (chi2Z > param.rec.tpc.maxChi2ZSplitSharedEdgeSingle && (clusterState & (GPUTPCGMMergedTrackHit::flagSplit | GPUTPCGMMergedTrackHit::flagShared | GPUTPCGMMergedTrackHit::flagEdge | GPUTPCGMMergedTrackHit::flagSingle))) {
    return 2;
  }
  if (chi2Y > param.rec.tpc.maxChi2YSplitShared && (clusterState & (GPUTPCGMMergedTrackHit::flagSplit | GPUTPCGMMergedTrackHit::flagShared))) {
    return 2;
  }
  if (chi2Y > param.rec.tpc.maxChi2YEdge && (clusterState & GPUTPCGMMergedTrackHit::flagEdge)) {
    return 2;
  }
  if (chi2Y > param.rec.tpc.maxChi2YSingle && (clusterState & GPUTPCGMMergedTrackHit::flagSingle)) {
    return 2;
  }
  return 0;
}

} // namespace o2::gpu

#endif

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

/// \file GPUChainTrackingNN.h
/// \author Christian Sonnabend

#ifndef GPUCHAINTRACKINGNN_H
#define GPUCHAINTRACKINGNN_H

#include "GPUTPCNNClusterizerHost.h"
#include <cstddef>
#include <vector>

class HighResTimer;

namespace o2::gpu
{

// State of the NN clusterizer during a single RunTPCClusterizer call. The implementation (and all ONNX / SOFIE specific code) is in GPUChainTrackingNN.cxx
struct GPUChainTrackingNNState {
  explicit GPUChainTrackingNNState(size_t nLanes) : applications(nLanes) {}
  std::vector<GPUTPCNNClusterizerHost> applications; // One application per lane
  HighResTimer* timers[12] = {};                     // 3 timers per lane (classification, regression 1, regression 2), maximum of 4 lanes supported
};

} // namespace o2::gpu

#endif

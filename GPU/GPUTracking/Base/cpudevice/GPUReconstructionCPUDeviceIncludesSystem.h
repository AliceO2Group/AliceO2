// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file GPUReconstructionCPUDeviceIncludesSystem.h
/// \author David Rohr

#ifndef O2_GPU_GPURECONSTRUCTIONCPUDEVICEINCLUDESSYSTEM_H
#define O2_GPU_GPURECONSTRUCTIONCPUDEVICEINCLUDESSYSTEM_H

#ifndef GPUCA_GPUCODE_GENRTC
#include "GPUStdSystemHeaders.h"
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <climits>
#if __cplusplus >= 202302L && __has_include(<stdfloat>)
#include <stdfloat>
#endif

#endif // O2_GPU_GPURECONSTRUCTIONCPUDEVICEINCLUDESSYSTEM_H

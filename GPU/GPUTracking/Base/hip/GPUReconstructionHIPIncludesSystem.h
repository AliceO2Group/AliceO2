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

/// \file GPUReconstructionHIPIncludesSystem.h
/// \author David Rohr

#ifndef O2_GPU_RECONSTRUCTIONHIPINCLUDESSYSTEM_H
#define O2_GPU_RECONSTRUCTIONHIPINCLUDESSYSTEM_H

#ifndef GPUCA_GPUCODE_GENRTC
#include "GPUStdSystemHeaders.h"
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#if __cplusplus >= 202302L
#include <mdspan> // BUG: hipcub uses std::extents with C++23 without including <mdspan>
#endif
#include <hipcub/hipcub.hpp>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>
#include <hip/hip_fp16.h>

#endif // O2_GPU_RECONSTRUCTIONHIPINCLUDESSYSTEM_H

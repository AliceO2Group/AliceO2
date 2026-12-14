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

/// \file RoadSummaryBodies.cuh
/// \brief The road glue's chained count (RoadGlue.cuh): a block reduction,
///        so in a header of its own, the only body that needs O2's
///        GPUCommonAlgorithm.h (and with it CUB).

#ifndef GTRK_TRACKING_GPU_ROADSUMMARYBODIES_CUH_
#define GTRK_TRACKING_GPU_ROADSUMMARYBODIES_CUH_

#include "Platform.cuh"

// O2's block collectives (work_group_count): in a kernel unit
// (GPUCA_GPUCODE_COMPILEKERNELS) they expect CUB and thrust included first,
// as O2's own kernel units have them from GPUReconstruction{CUDA,HIP}IncludesSystem.h.
#ifdef GPUCA_GPUCODE_COMPILEKERNELS
#ifdef __HIPCC__
#include <hipcub/hipcub.hpp>
#else
#include <cub/cub.cuh>
#endif
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#endif
#include "GPUCommonAlgorithm.h"

#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::road_glue::detail
{

/// The chained count -- the triplets above level 1, those with predecessors --
/// without their indices: one sum per block, one atomic add each. Every
/// thread of a block takes part in its sum (`launchGrid`), past the last
/// element too.
struct SummarizeLevels {
  const std::uint32_t* levels = nullptr;
  std::uint32_t count = 0U;
  std::uint32_t* chainedCount = nullptr;
  GPUdi() void operator()() const
  {
    const std::uint32_t element = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::uint32_t sum = work_group_count(element < count && levels[element] > 1U);
    if (threadIdx.x == 0U) {
      atomicAdd(chainedCount, sum);
    }
  }
};

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::road_glue::detail

#endif

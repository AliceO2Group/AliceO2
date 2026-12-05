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

/// \file GPUReconstructionCPUDeviceKernelsRTC.cxx
/// \author David Rohr

#include "GPUReconstructionCPUDevice.h"

using namespace o2::gpu;

// Entry point of an RTC-compiled kernel, running the blocks [iBlockStart, iBlockEnd) with one thread per block. Must match the rtcKernel function pointer type in GPUReconstructionCPUDevice.cxx.
#define GPUCA_CPUDEVICE_KRNL_RTC(x_class, x_attributes, x_arguments, x_forward, x_types, ...)                                                                                                                                                         \
  extern "C" __attribute__((visibility("default"))) void GPUCA_M_CAT(krnl_, GPUCA_M_KRNL_NAME(x_class))(GPUConstantMem * pConstant, int32_t _iSector_internal, uint32_t nBlocks, uint32_t iBlockStart, uint32_t iBlockEnd GPUCA_M_STRIP(x_arguments)) \
  {                                                                                                                                                                                                                                                   \
    for (uint32_t iBlock = iBlockStart; iBlock < iBlockEnd; iBlock++) {                                                                                                                                                                               \
      typename GPUCA_M_STRIP_FIRST(x_class)::GPUSharedMemory smem;                                                                                                                                                                                    \
      GPUCA_M_STRIP_FIRST(x_class)::template Thread<GPUCA_M_KRNL_NUM(x_class)>(nBlocks, 1, iBlock, 0, smem, GPUCA_M_STRIP_FIRST(x_class)::Processor(*pConstant)[_iSector_internal] GPUCA_M_STRIP(x_forward));                                         \
    }                                                                                                                                                                                                                                                 \
  }

void GPUReconstructionCPUDevice::getGPURTCBackendCode(std::vector<std::string>& kernels, std::vector<std::string>& macroDefinitions)
{
  internal::rtchelpers::getRTCMacroDefinitions(macroDefinitions);
#define GPUCA_KRNL(...) kernels.emplace_back(GPUCA_M_STR(GPUCA_CPUDEVICE_KRNL_RTC(__VA_ARGS__)));
#include "GPUReconstructionKernelList.h"
#undef GPUCA_KRNL
}

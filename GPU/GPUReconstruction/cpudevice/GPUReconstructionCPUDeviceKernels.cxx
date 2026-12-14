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

/// \file GPUReconstructionCPUDeviceKernels.cxx
/// \author David Rohr

#include "GPUReconstructionCPUDevice.h"
#include "GPUReconstructionCPUDeviceInternals.h"

using namespace o2::gpu;

template <class T, int32_t I, typename... Args>
inline void GPUReconstructionCPUDevice::runKernelBackend(const krnlSetupTime& _xyz, const Args&... args)
{
  auto& x = _xyz.x;
  auto& y = _xyz.y;
  auto& z = _xyz.z;
  if (x.nThreads != 1) {
    throw std::runtime_error("CPUDevice backend supports only kernels with nThreads = 1");
  }
  const uint32_t nBlocks = x.nBlocks;
  const int32_t iSector = y.index;
  GPUConstantMem* constantMem = mDeviceConstantMem;
  using rtcKernel = void (*)(GPUConstantMem*, int32_t, uint32_t, uint32_t, uint32_t, Args...);
  rtcKernel rtc = mInternals->rtcKernels.size() ? reinterpret_cast<rtcKernel>(mInternals->rtcKernels[GetKernelNum<T, I>()]) : nullptr;

  // The kernel arguments are captured by value, since the kernel runs asynchronously in the command queue
  EnqueueTask(x.stream, z.evList, z.nEvents, z.ev, [nBlocks, iSector, constantMem, rtc, ... args = args]() {
    const auto run = [&](uint32_t iBegin, uint32_t iEnd) {
      if (rtc) {
        rtc(constantMem, iSector, nBlocks, iBegin, iEnd, args...);
      } else {
        for (uint32_t iBlock = iBegin; iBlock < iEnd; iBlock++) {
          typename T::GPUSharedMemory smem;
          T::template Thread<I>(nBlocks, 1, iBlock, 0, smem, T::Processor(*constantMem)[iSector], args...);
        }
      }
    };
    runKernelBlocks(nBlocks, [](const void* ctx, uint32_t iBegin, uint32_t iEnd) { (*static_cast<const decltype(run)*>(ctx))(iBegin, iEnd); }, &run);
  });
}

void GPUReconstructionCPUDevice::runKernelBlocks(uint32_t nBlocks, void (*run)(const void* ctx, uint32_t iBegin, uint32_t iEnd), const void* ctx)
{
  tbb::this_task_arena::isolate([&] { // Do not pick up tasks of other command queues while waiting inside parallel_for
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, nBlocks, 1), [&](const tbb::blocked_range<uint32_t>& r) { run(ctx, r.begin(), r.end()); });
  });
}

template <>
inline void GPUReconstructionCPUDevice::runKernelBackend<GPUMemClean16, 0>(const krnlSetupTime& _xyz, void* const& ptr, uint64_t const& size)
{
  EnqueueTask(_xyz.x.stream, _xyz.z.evList, _xyz.z.nEvents, _xyz.z.ev, [ptr, size]() { memset(ptr, 0, size); });
}

#include "GPUReconstructionProcessingKernels.inc"
template void GPUReconstructionProcessing::KernelInterface<GPUReconstructionCPUDevice, GPUReconstructionDeviceBase>::runKernelVirtual(const int num, const void* args);

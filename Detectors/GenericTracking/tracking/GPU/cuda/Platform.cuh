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

/// \file Platform.cuh
/// \brief The few spellings that differ between CUDA and HIP, and the wave
///        width and launch shape, for device headers included by the
///        backends' .cu sources.
///
/// hipify-perl translates the .cu files it is given, not the headers they
/// include, so a header with vendor code writes
/// both branches, as ITS's Utils.h does.
/// Triple-chevron launches and the atomic intrinsics are spelled the same on
/// both and need nothing here.

#ifndef GTRK_TRACKING_GPU_PLATFORM_CUH_
#define GTRK_TRACKING_GPU_PLATFORM_CUH_

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"

#include "GPUDefParametersWrapper.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace o2::gtrk::gpu
{

inline constexpr std::int32_t kWarpSize = GPUCA_WARP_SIZE;
static_assert(kWarpSize > 0, "no GPUCA_GPUTYPE_* with a warp size");

/// The lanes that walk one source together in a flat run's fill
/// (`FlatTracklets`, FlatStage.cuh), per backend: more lanes spread a
/// source's rows and write its candidates side by side, and each repeats the
/// source's preparation, so the best count depends on the device's memory and
/// its per-thread scratch. A power of two up to the warp size; 1 is one thread
/// a source.
#ifdef __HIPCC__
inline constexpr std::uint32_t kFillLanes = 1U;
#else
inline constexpr std::uint32_t kFillLanes = 4U;
#endif

#if defined(__CUDA_ARCH__)
static_assert(kWarpSize == 32);
#elif defined(__HIP_DEVICE_COMPILE__)
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == kWarpSize);
#endif
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

} // namespace o2::gtrk::gpu

#ifndef GTRK_BACKEND_NAMESPACE
#error "GTRK_BACKEND_NAMESPACE must name this backend's private namespace"
#endif

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE
{

#ifdef __HIPCC__
using NativeStream = hipStream_t;
#else
using NativeStream = cudaStream_t;
#endif

/// The native stream behind \a stream, made current on its runtime's device.
inline NativeStream nativeStream(DeviceRuntime& runtime, DeviceStream& stream) { return static_cast<NativeStream>(runtime.nativeStream(stream)); }

/// What the 64-bit atomics take on both vendors.
using Counter = unsigned long long;

/// A failed runtime call is a runtime error: \a call's status, \a where it was made.
#ifdef __HIPCC__
inline void check(hipError_t status, const char* where)
{
  if (status != hipSuccess) {
    throw std::runtime_error(std::string{where} + ": " + hipGetErrorString(status));
  }
}
#else
inline void check(cudaError_t status, const char* where)
{
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string{where} + ": " + cudaGetErrorString(status));
  }
}
#endif

/// A failed launch is a runtime error, not a rung of the overflow ladder.
inline void checkLaunch()
{
#ifdef __HIPCC__
  check(hipGetLastError(), "kernel launch");
#else
  check(cudaGetLastError(), "kernel launch");
#endif
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE

#endif // GTRK_TRACKING_GPU_PLATFORM_CUH_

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

/// \file KernelLaunch.cuh
/// \brief The definitions of `forEach` and `launchGrid`, for the kernel units
///        generated from the kernel lists (gpu/kernels.cmake) alone: each unit
///        holds one kernel, its launch parameters (`KernelEntry`) and the
///        launcher's explicit instantiation; every other unit sees the
///        declarations of DeviceAlgorithms.cuh and calls the instantiation.

#ifndef GTRK_TRACKING_GPU_KERNELLAUNCH_CUH_
#define GTRK_TRACKING_GPU_KERNELLAUNCH_CUH_

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#error "KernelLaunch.cuh is included by the kernel units gpu/kernels.cmake generates, nowhere else"
#endif

#include "LaneGroup.cuh"
#include "Platform.cuh"

#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::algorithms
{

namespace detail
{

/// A kernel's identity: the launcher and its template arguments.
template <std::uint32_t L, typename Body>
struct ForEach;
template <typename Body>
struct Grid;

/// A kernel's block size and its launch, specialised by the kernel's own unit
/// (gpu/cuda/KernelUnit.cu.in) from its row of the launch parameters: never
/// defined for any other kernel, so no other unit can instantiate one.
template <typename Kernel>
struct KernelEntry;

/// A launch's grid: \a blocks by \a rows blocks (blockIdx.x, blockIdx.y) of
/// \a threads threads.
struct LaunchShape {
  std::uint32_t blocks = 0U;
  std::uint32_t threads = 0U;
  std::uint32_t rows = 1U;
};

/// The blocks of \a Threads threads that cover \a threads threads: one
/// thread per element (a capped grid would make a thread loop over several
/// elements, and a warp's lanes drift apart on the divergent bodies). A block
/// is a power of two of whole warps, so that the last block of a launch of up
/// to 2^32 threads indexes its threads in 32 bits. Past what a grid's first
/// dimension takes, an error.
template <std::uint32_t Threads>
[[nodiscard]] LaunchShape launchFor(std::uint64_t threads, std::uint32_t rows = 1U)
{
  static_assert(Threads > 0U && (Threads & (Threads - 1U)) == 0U, "a block is a power of two of threads");
  static_assert(Threads % static_cast<std::uint32_t>(kWarpSize) == 0U, "a block is whole warps");
  const std::uint64_t blocks = (threads / Threads) + static_cast<std::uint64_t>(threads % Threads != 0U);
  if (blocks > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::length_error("a launch of more blocks than a grid counts");
  }
  return {.blocks = static_cast<std::uint32_t>(blocks), .threads = Threads, .rows = rows};
}

/// \a body.together(item, group) for the item of the thread's group of `L`
/// consecutive threads (`WarpGroup`), or \a body(item) with one lane. No
/// grid-stride loop: the launch covers every item, and a group past the last
/// does nothing as a whole.
template <std::uint32_t L, typename Body>
GPUdi() void forEachItem(const Body& body, std::uint32_t count)
{
  if constexpr (L == 1U) {
    const std::uint32_t item = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (item < count) {
      body(item);
    }
  } else {
    const std::uint64_t item = ((std::uint64_t{blockIdx.x} * blockDim.x) + threadIdx.x) / L;
    if (item < count) {
      body.together(static_cast<std::uint32_t>(item), WarpGroup<L>{});
    }
  }
}

/// \a body() on every thread of the grid: the body reads its place itself.
template <typename Body>
GPUdi() void gridItem(const Body& body, std::uint32_t /*count*/)
{
  body();
}

} // namespace detail

template <std::uint32_t L, typename Body>
void forEach(DeviceRuntime& runtime, DeviceStream& stream, std::uint32_t count, const Body& body)
{
  if (count == 0U) {
    return;
  }
  using Entry = detail::KernelEntry<detail::ForEach<L, Body>>;
  static_assert(Entry::kThreads % L == 0U, "a block holds whole groups");
  Entry::launch(detail::launchFor<Entry::kThreads>(std::uint64_t{count} * L), nativeStream(runtime, stream), body, count);
  checkLaunch();
}

template <typename Body>
void launchGrid(DeviceRuntime& runtime, DeviceStream& stream, std::size_t threads, std::uint32_t rows, const Body& body)
{
  if (threads == 0U || rows == 0U) {
    return;
  }
  using Entry = detail::KernelEntry<detail::Grid<Body>>;
  Entry::launch(detail::launchFor<Entry::kThreads>(threads, rows), nativeStream(runtime, stream), body, 0U);
  checkLaunch();
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::algorithms

#endif

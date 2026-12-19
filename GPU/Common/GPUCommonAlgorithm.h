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

/// \file GPUCommonAlgorithm.h
/// \author David Rohr

#ifndef GPUCOMMONALGORITHM_H
#define GPUCOMMONALGORITHM_H

#include "GPUCommonAlgorithmCore.h"

#if (((defined(__CUDACC__) && !defined(__clang__)) || defined(__HIPCC__))) && !defined(GPUCA_GPUCODE_HOSTONLY)

#include "GPUCommonAlgorithmThrust.h"

#else

namespace o2::gpu
{

template <class T>
GPUdi() void GPUCommonAlgorithm::sortDeviceDynamic(T* begin, T* end)
{
#ifndef GPUCA_GPUCODE
  GPUCommonAlgorithm::sort(begin, end);
#else
  GPUCommonAlgorithm::sortDeviceDynamic(begin, end, [](auto&& x, auto&& y) { return x < y; });
#endif
}

template <class T, class S>
GPUdi() void GPUCommonAlgorithm::sortDeviceDynamic(T* begin, T* end, const S& comp)
{
  GPUCommonAlgorithm::sort(begin, end, comp);
}

} // namespace o2::gpu

#endif // THRUST

// ----------------------------- WORK GROUP FUNCTIONS -----------------------------

#ifdef __OPENCL__
// Nothing to do, work_group functions available
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

template <class T>
GPUdi() auto warp_scan_inclusive_add_FUNC(T v) -> decltype(+v) // OpenCL has no 8 / 16 bit subgroup operations: widen, and return the sum promoted (callers pass !!pred, a bool would truncate it)
{
  return sub_group_scan_inclusive_add(+v);
}
template <class T>
GPUdi() T warp_broadcast_FUNC(T v, int32_t i)
{
  return (T)sub_group_broadcast(+v, i);
}

#define warp_scan_inclusive_add(v) warp_scan_inclusive_add_FUNC(v)
#define warp_broadcast(v, i) warp_broadcast_FUNC(v, i)

[[nodiscard]] GPUdi() int32_t work_group_count(bool pred)
{
  return work_group_reduce_add((int32_t)pred);
}

#elif (defined(__CUDACC__) || defined(__HIPCC__))
// CUDA and HIP work the same way using cub, need just different header

#if !defined(GPUCA_GPUCODE_COMPILEKERNELS) && !defined(GPUCA_GPUCODE_HOSTONLY)
#if defined(__CUDACC__)
#include <cub/cub.cuh>
#elif defined(__HIPCC__)
#include <hipcub/hipcub.hpp>
#endif
#endif

#define work_group_scan_inclusive_add(v) work_group_scan_inclusive_add_FUNC(v, smem)
template <class T, class S>
GPUdi() T work_group_scan_inclusive_add_FUNC(T v, S& smem)
{
  typename S::BlockScan(smem.cubTmpMem).InclusiveSum(v, v);
  __syncthreads();
  return v;
}

#define work_group_broadcast(v, i) work_group_broadcast_FUNC(v, i, smem)
template <class T, class S>
GPUdi() T work_group_broadcast_FUNC(T v, int32_t i, S& smem)
{
  if ((int32_t)threadIdx.x == i) {
    smem.tmpBroadcast = v;
  }
  __syncthreads();
  T retVal = smem.tmpBroadcast;
  __syncthreads();
  return retVal;
}

#define work_group_reduce_add(v) work_group_reduce_add_FUNC(v, smem)
template <class T, class S>
GPUdi() T work_group_reduce_add_FUNC(T v, S& smem)
{
  v = typename S::BlockReduce(smem.cubReduceTmpMem).Sum(v);
  __syncthreads();
  v = work_group_broadcast(v, 0);
  return v;
}

#define warp_scan_inclusive_add(v) warp_scan_inclusive_add_FUNC(v, smem)
template <class T, class S>
GPUdi() T warp_scan_inclusive_add_FUNC(T v, S& smem)
{
  typename S::WarpScan(smem.cubWarpTmpMem).InclusiveSum(v, v);
  return v;
}

#define warp_broadcast(v, i) warp_broadcast_FUNC(v, i)
template <class T>
GPUdi() T warp_broadcast_FUNC(T v, int32_t i)
{
#ifdef __CUDACC__
  return __shfl_sync(0xFFFFFFFF, v, i);
#else // HIP
  return __shfl(v, i);
#endif
}

template <class T>
GPUdi() T warp_shuffle_xor(T v, int32_t laneMask)
{
#ifdef __CUDACC__
  return __shfl_xor_sync(0xFFFFFFFF, v, laneMask);
#else // HIP
  return __shfl_xor(v, laneMask);
#endif
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_add(T v)
{
  for (int32_t m = Width / 2; m > 0; m >>= 1) {
    v += warp_shuffle_xor(v, m);
  }
  return v;
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_min(T v)
{
  for (int32_t m = Width / 2; m > 0; m >>= 1) {
    const T o = warp_shuffle_xor(v, m);
    v = o < v ? o : v;
  }
  return v;
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_max(T v)
{
  for (int32_t m = Width / 2; m > 0; m >>= 1) {
    const T o = warp_shuffle_xor(v, m);
    v = o > v ? o : v;
  }
  return v;
}

[[nodiscard]] GPUdi() bool work_group_any(bool pred)
{
  return __syncthreads_or(pred);
}

[[nodiscard]] GPUdi() uint32_t work_group_count(bool pred)
{
  return __syncthreads_count(pred);
}

#elif defined(__METAL__)
// MSL has only SIMD-group collectives: work-group scans run per SIMD group (GPUCA_WARP_SIZE consecutive threads, 32-bit lanes, narrower counts widened), then across the group totals via smem; the thread index comes from the caller like smem.
// Sums are returned promoted (callers pass !!pred, a bool would truncate them); barriers fence threadgroup memory only, a device-memory fence as in GPUbarrier() costs the stream compaction ~10%.

template <class T>
GPUdi() auto warp_scan_inclusive_add(T v) -> decltype(+v)
{
  return simd_prefix_inclusive_sum((int32_t)v);
}

template <class T>
GPUdi() T warp_broadcast(T v, int32_t i)
{
  return (T)simd_shuffle((int32_t)v, (ushort)i);
}

template <class T>
GPUdi() T warp_shuffle_xor(T v, int32_t laneMask)
{
  return simd_shuffle_xor(v, (ushort)laneMask);
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_add(T v)
{
  for (int32_t m = Width / 2; m > 0; m >>= 1) {
    v += warp_shuffle_xor(v, m);
  }
  return v;
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_min(T v)
{
  for (int32_t m = Width / 2; m > 0; m >>= 1) {
    const T o = warp_shuffle_xor(v, m);
    v = o < v ? o : v;
  }
  return v;
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_max(T v)
{
  for (int32_t m = Width / 2; m > 0; m >>= 1) {
    const T o = warp_shuffle_xor(v, m);
    v = o > v ? o : v;
  }
  return v;
}

#define work_group_scan_inclusive_add(v) work_group_scan_inclusive_add_FUNC(v, smem, iThread, nThreads)
template <class T, class S>
GPUdi() auto work_group_scan_inclusive_add_FUNC(T v, S& smem, int32_t iThread, int32_t nThreads) -> decltype(+v)
{
  const int32_t iWarp = iThread / GPUCA_WARP_SIZE;
  const int32_t nWarps = (nThreads + GPUCA_WARP_SIZE - 1) / GPUCA_WARP_SIZE;
  int32_t x = simd_prefix_inclusive_sum((int32_t)v);
  if (iThread % GPUCA_WARP_SIZE == GPUCA_WARP_SIZE - 1 || iThread == nThreads - 1) {
    smem.warpPredicateSum[iWarp] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (iWarp == 0) {
    const int32_t s = simd_prefix_inclusive_sum(iThread < nWarps ? smem.warpPredicateSum[iThread] : 0);
    if (iThread < nWarps) {
      smem.warpPredicateSum[iThread] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (iWarp > 0) {
    x += smem.warpPredicateSum[iWarp - 1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return x;
}

#define work_group_broadcast(v, i) work_group_broadcast_FUNC(v, i, smem, iThread)
template <class T, class S>
GPUdi() T work_group_broadcast_FUNC(T v, int32_t i, S& smem, int32_t iThread)
{
  if (iThread == i) {
    smem.tmpBroadcast = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  T retVal = smem.tmpBroadcast;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return retVal;
}

#define work_group_reduce_add(v) work_group_reduce_add_FUNC(v, smem, iThread, nThreads)
template <class T, class S>
GPUdi() auto work_group_reduce_add_FUNC(T v, S& smem, int32_t iThread, int32_t nThreads) -> decltype(+v)
{
  return work_group_broadcast_FUNC(work_group_scan_inclusive_add_FUNC(v, smem, iThread, nThreads), nThreads - 1, smem, iThread);
}

#define work_group_count(pred) ((uint32_t)work_group_reduce_add_FUNC((int32_t)(pred), smem, iThread, nThreads))
#define work_group_any(pred) (work_group_count(pred) != 0)

#else
// Trivial implementation for the CPU

template <class T>
GPUdi() T work_group_scan_inclusive_add(T v)
{
  return v;
}

template <class T>
GPUdi() T work_group_reduce_add(T v)
{
  return v;
}

template <class T>
GPUdi() T work_group_broadcast(T v, int32_t i)
{
  return v;
}

template <class T>
GPUdi() T warp_scan_inclusive_add(T v)
{
  return v;
}

template <class T>
GPUdi() T warp_broadcast(T v, int32_t i)
{
  return v;
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_add(T v)
{
  return v;
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_min(T v)
{
  return v;
}

template <int32_t Width, class T>
GPUdi() T warp_reduce_max(T v)
{
  return v;
}

[[nodiscard]] GPUdi() bool work_group_any(bool pred)
{
  return pred;
}

[[nodiscard]] GPUdi() uint32_t work_group_count(bool pred)
{
  return pred;
}

#endif

#endif

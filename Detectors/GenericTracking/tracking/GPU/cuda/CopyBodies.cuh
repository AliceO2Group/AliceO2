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

/// \file CopyBodies.cuh
/// \brief The device runtime's batched copy (DeviceBackend.cu's
///        copyEachOnDevice): its batch and its functor, so that a kernel unit
///        includes them alone.

#ifndef GTRK_TRACKING_GPU_COPYBODIES_CUH_
#define GTRK_TRACKING_GPU_COPYBODIES_CUH_

#include "Platform.cuh"

#include <cstddef>
#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::backend_detail
{

/// The copies of one copyEachOnDevice launch, each in units of 2^unitShift
/// bytes, the widest of 16, 8, 4 or 1 dividing both addresses, and the
/// `tail` bytes after the last whole unit.
struct CopyBatch {
  static constexpr std::uint32_t kCopies = 32U;
  struct Copy {
    std::byte* to;
    const std::byte* from;
    std::size_t units;
    std::uint32_t unitShift;
    std::uint32_t tail;
  };
  Copy copies[kCopies];
};

template <std::size_t Bytes>
struct alignas(Bytes) CopyUnit {
  std::byte bytes[Bytes];
};

template <std::size_t Bytes>
GPUdi() void copyUnit(const CopyBatch::Copy& copy, std::size_t unit)
{
  reinterpret_cast<CopyUnit<Bytes>*>(copy.to)[unit] = reinterpret_cast<const CopyUnit<Bytes>*>(copy.from)[unit];
}

/// Copy blockIdx.y of \a batch, one unit a thread, the first `tail` threads
/// also a byte of the tail (`launchGrid`, one row a copy).
struct CopyEach {
  CopyBatch batch;
  GPUdi() void operator()() const
  {
    const CopyBatch::Copy& copy = batch.copies[blockIdx.y];
    const std::size_t unit = (std::size_t{blockIdx.x} * blockDim.x) + threadIdx.x;
    if (unit < copy.tail) {
      const std::size_t at = (copy.units << copy.unitShift) + unit;
      copy.to[at] = copy.from[at];
    }
    if (unit >= copy.units) {
      return;
    }
    switch (copy.unitShift) {
      case 4U:
        copyUnit<16U>(copy, unit);
        break;
      case 3U:
        copyUnit<8U>(copy, unit);
        break;
      case 2U:
        copyUnit<4U>(copy, unit);
        break;
      default:
        copyUnit<1U>(copy, unit);
        break;
    }
  }
};

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::backend_detail

#endif

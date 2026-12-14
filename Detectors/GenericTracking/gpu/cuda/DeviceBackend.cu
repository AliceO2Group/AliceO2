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

/// \file DeviceBackend.cu
/// \brief The CUDA backend, hipified verbatim for HIP: the runtime's
///        services and the makers of the device products.

#include "Platform.cuh"
#include <cuda_runtime.h>

#include "GenericTracking/Tracking/GPU/DeviceTracker.h"
#include "GenericTracking/GPU/DeviceBackend.h"
#include "GenericTracking/Vertexing/GPU/DeviceSecondaryVertexFitter.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>

#ifndef GTRK_BACKEND_NAMESPACE
#error "GTRK_BACKEND_NAMESPACE must name this backend's private namespace"
#endif

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE
{

/// Defined in DeviceTracker.cuh and DeviceSecondaryVertexFitter.cuh, each
/// instantiated for each layout by its own translation unit
/// (DeviceTracker.cu.in, DeviceSecondaryVertexFitter.cu.in).
template <DetectorLayout Det>
std::unique_ptr<DeviceTracker<Det>> makeDeviceTracker(DeviceRuntime& runtime, DeviceBlock block);
template <DetectorLayout Det>
std::unique_ptr<DeviceSecondaryVertexFitter<Det, LinkMaterial<Det>>> makeDeviceSecondaryVertexFitter(DeviceRuntime& runtime, DeviceBlock block);

namespace
{

/// The makers of every layout of `DeviceTrackerLayouts`.
template <DetectorLayout... Ds>
constexpr DeviceTrackerMakers trackerMakersOf(std::type_identity<std::tuple<Ds...>> /*layouts*/)
{
  return {&makeDeviceTracker<Ds>...};
}

/// The makers of every layout of `DeviceSecondaryVertexFitterLayouts`.
template <DetectorLayout... Ds>
constexpr DeviceSecondaryVertexFitterMakers secondaryVertexFitterMakersOf(std::type_identity<std::tuple<Ds...>> /*layouts*/)
{
  return {&makeDeviceSecondaryVertexFitter<Ds>...};
}

#ifdef GTRK_BACKEND_HIP
constexpr std::string_view kBackend = "HIP";
#else
constexpr std::string_view kBackend = "CUDA";
#endif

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
/// also a byte of the tail.
GPUg() void GTRK_KERNEL_BOUNDS copyEachKernel(CopyBatch batch)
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

class Runtime final : public DeviceBackend
{
 public:
  explicit Runtime(std::int32_t device)
  {
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    mProperties.name = properties.name;
#ifdef GTRK_BACKEND_HIP
    mProperties.architecture = properties.gcnArchName;
#else
    mProperties.architecture = "sm_" + std::to_string((properties.major * 10) + properties.minor);
#endif
    mProperties.warpSize = properties.warpSize;
    mProperties.residentThreads = properties.multiProcessorCount * properties.maxThreadsPerMultiProcessor;
    mProperties.multiprocessors = properties.multiProcessorCount;
    // The free memory is the current device's: ask \a device's, then leave the current one as it was.
    std::int32_t current = 0;
    check(cudaGetDevice(&current), "cudaGetDevice");
    check(cudaSetDevice(device), "cudaSetDevice");
    std::size_t total = 0;
    check(cudaMemGetInfo(&mProperties.freeMemoryBytes, &total), "cudaMemGetInfo");
    check(cudaSetDevice(current), "cudaSetDevice");
  }

  ~Runtime() final = default;

  [[nodiscard]] const char* backend() const noexcept final { return kBackend.data(); }
  [[nodiscard]] const DeviceProperties& properties() const noexcept final { return mProperties; }

  void copyToDevice(void* to, const void* from, std::size_t bytes, DeviceStream& stream) final { copy(to, from, bytes, cudaMemcpyHostToDevice, stream); }
  void copyToHost(void* to, const void* from, std::size_t bytes, DeviceStream& stream) final { copy(to, from, bytes, cudaMemcpyDeviceToHost, stream); }
  void copyOnDevice(void* to, const void* from, std::size_t bytes, DeviceStream& stream) final { copy(to, from, bytes, cudaMemcpyDeviceToDevice, stream); }

  void copyEachOnDevice(std::span<const DeviceCopy> copies, DeviceStream& stream) final
  {
    // Zero-byte copies take no slot: a launch has at least one unit.
    while (!copies.empty()) {
      CopyBatch batch{};
      std::uint32_t taken = 0U;
      std::size_t largest = 0U;
      for (; !copies.empty() && taken < CopyBatch::kCopies; copies = copies.subspan(1U)) {
        const DeviceCopy& copy = copies.front();
        if (copy.bytes == 0U) {
          continue;
        }
        const auto bits = reinterpret_cast<std::uintptr_t>(copy.to) | reinterpret_cast<std::uintptr_t>(copy.from) | (std::uintptr_t{1} << 4U);
        const std::int32_t zeros = std::countr_zero(bits);
        const std::uint32_t shift = zeros >= 2 ? static_cast<std::uint32_t>(zeros) : 0U; // no 2-byte unit
        const std::size_t units = copy.bytes >> shift;
        const auto tail = static_cast<std::uint32_t>(copy.bytes - (units << shift));
        batch.copies[taken] = {
          .to = static_cast<std::byte*>(copy.to),
          .from = static_cast<const std::byte*>(copy.from),
          .units = units,
          .unitShift = shift,
          .tail = tail,
        };
        largest = std::max({largest, units, std::size_t{tail}});
        ++taken;
      }
      if (taken == 0U) {
        return;
      }
      const auto threads = static_cast<std::size_t>(kBlockSize);
      if (largest > std::size_t{std::numeric_limits<std::int32_t>::max()} * threads) {
        throw std::length_error("copyEachOnDevice: a copy of more units than a launch counts");
      }
      const dim3 grid{static_cast<std::uint32_t>((largest + threads - 1U) / threads), taken};
      copyEachKernel<<<grid, threads, 0U, nativeStreamOf(stream)>>>(batch);
      checkLaunch();
    }
  }

  void fill(void* to, std::uint8_t value, std::size_t bytes, DeviceStream& stream) final { check(cudaMemsetAsync(to, static_cast<std::int32_t>(value), bytes, nativeStreamOf(stream)), "cudaMemsetAsync"); }

 protected:
  [[nodiscard]] void* createStreamHandle() final
  {
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    return stream;
  }

 private:
  [[nodiscard]] static cudaStream_t nativeStreamOf(DeviceStream& stream) { return static_cast<cudaStream_t>(nativeStream(stream)); }

  static void copy(void* to, const void* from, std::size_t bytes, cudaMemcpyKind kind, DeviceStream& stream) { check(cudaMemcpyAsync(to, from, bytes, kind, nativeStreamOf(stream)), "cudaMemcpyAsync"); }

  void destroyStreamHandle(void* handle) noexcept final { static_cast<void>(cudaStreamDestroy(static_cast<cudaStream_t>(handle))); }

  void synchronizeStreamHandle(void* handle) final { check(cudaStreamSynchronize(static_cast<cudaStream_t>(handle)), "cudaStreamSynchronize"); }

  [[nodiscard]] const DeviceTrackerMakers& trackerMakers() const final
  {
    static constexpr DeviceTrackerMakers kMakers = trackerMakersOf(std::type_identity<DeviceTrackerLayouts>{});
    return kMakers;
  }
  [[nodiscard]] const DeviceSecondaryVertexFitterMakers& secondaryVertexFitterMakers() const final
  {
    static constexpr DeviceSecondaryVertexFitterMakers kMakers = secondaryVertexFitterMakersOf(std::type_identity<DeviceSecondaryVertexFitterLayouts>{});
    return kMakers;
  }

  DeviceProperties mProperties;
};

} // namespace

/// For O2's GPU backend of the same name, which links this library
/// (GPUReconstruction::GetGenericTrackingRuntime). Fills \a runtime here, so
/// that the backend's unit needs DeviceBackend declared only, none of the
/// tracking's headers.
void makeRuntime(std::unique_ptr<DeviceBackend>* runtime, std::int32_t device) { *runtime = std::make_unique<Runtime>(device); }

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE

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

#include "GenericTracking/GPU/DeviceContext.h"

#include "GPUO2ExternalUser.h" // first of O2's GPU headers outside GPU/

#include "GenericTracking/GPU/DeviceBackend.h"

#include "GPUChainGenericTracking.h"

#include "GPUMemoryResource.h"
#include "GPUReconstruction.h"
#include "GPUSettings.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>

namespace o2::gtrk
{

namespace
{
/// The backend's name as GPUReconstruction::CreateInstance spells it.
std::string upperCase(std::string_view backend)
{
  std::string type{backend};
  std::ranges::transform(type, type.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return type;
}

/// GenericTracking's backend on \a device, made by \a reconstruction's (\a type).
std::unique_ptr<DeviceBackend> backendOf(o2::gpu::GPUReconstruction& reconstruction, const std::string& type, std::int32_t device)
{
  std::unique_ptr<DeviceBackend> backend;
  reconstruction.GetGenericTrackingRuntime(&backend, device);
  if (backend == nullptr) {
    throw std::runtime_error(std::format("GPU backend {}: no GenericTracking backend (O2's GPUTracking{} is built without GTrkGPU{})", type, type, type));
  }
  return backend;
}

/// The whole of \a device: its free memory but the reserve O2's GPU
/// reconstruction keeps where it takes a whole device itself
/// (GPUReconstructionCUDA, which HIP does not offer): 40 MB a multiprocessor,
/// and 512 MB more on a device of 10 GB or more. Read by a backend of its own
/// before the reconstruction allocates anything.
std::size_t wholeDevice(o2::gpu::GPUReconstruction& reconstruction, const std::string& type, std::int32_t device)
{
  const auto properties = backendOf(reconstruction, type, device)->properties();
  constexpr std::size_t kMB = std::size_t{1} << 20U;
  const std::size_t reserve = (40U * kMB * static_cast<std::size_t>(properties.multiprocessors)) + (properties.freeMemoryBytes >= (10U << 10U) * kMB ? 512U * kMB : 0U);
  if (properties.freeMemoryBytes <= reserve) {
    throw std::runtime_error(std::format("GPU backend {}: device {} has {} MB free, not more than O2's reserve", type, device, properties.freeMemoryBytes / kMB));
  }
  return properties.freeMemoryBytes - reserve;
}
} // namespace

DeviceContext::DeviceContext(std::string_view backend, std::int32_t device, std::span<const std::size_t> blockBytes)
  : mOwned(o2::gpu::GPUReconstruction::CreateInstance(upperCase(backend).c_str(), true)),
    mReconstruction(mOwned.get())
{
  const std::string type = upperCase(backend);
  if (mReconstruction == nullptr) {
    throw std::runtime_error(std::format("GPU backend {}: no GPU reconstruction", type));
  }
  mChain = mReconstruction->AddChain<GPUChainGenericTracking>();
  for (const auto bytes : blockBytes) {
    static_cast<void>(mChain->AddBlock(bytes == 0U ? wholeDevice(*mReconstruction, type, device) : bytes));
  }
  const o2::gpu::GPUSettingsGRP grp;
  o2::gpu::GPUSettingsProcessing processing;
  processing.deviceNum = device;
  // The pool is the blocks the chain reports, and the pinned host pool what
  // the reconstruction keeps there itself.
  processing.forceMemoryPoolSize = 0;
  processing.forceHostMemoryPoolSize = GPUChainGenericTracking::HostMemoryBytes();
  mReconstruction->SetSettings(&grp, nullptr, &processing);
  if (mReconstruction->Init() != 0) {
    throw std::runtime_error(std::format("GPU backend {}: device {} does not initialise", type, device));
  }
  mBackend = backendOf(*mReconstruction, type, device);
}

DeviceContext::DeviceContext(o2::gpu::GPUReconstruction& reconstruction) : mReconstruction(&reconstruction)
{
  if (!reconstruction.IsGPU()) {
    throw std::runtime_error("GenericTracking: the GPU reconstruction to borrow from runs on no GPU");
  }
  const auto& processing = reconstruction.GetProcessingSettings();
  if (processing.memoryAllocationStrategy != o2::gpu::GPUMemoryResource::ALLOCATION_GLOBAL || processing.keepDisplayMemory || processing.disableMemoryReuse) {
    throw std::runtime_error("GenericTracking: the GPU reconstruction's pool cannot lend its memory (it needs the global allocation, without keepDisplayMemory or disableMemoryReuse)");
  }
  mBackend = backendOf(reconstruction, o2::gpu::gpudatatypes::DEVICE_TYPE_NAMES[reconstruction.GetDeviceType()], reconstruction.GetDeviceId());
}

DeviceContext::~DeviceContext() = default;

std::int32_t DeviceContext::device() const { return mReconstruction->GetDeviceId(); }

DeviceContext::Borrowed::Borrowed(o2::gpu::GPUReconstruction& reconstruction, std::uint64_t tag) : mReconstruction(&reconstruction), mTag(tag)
{
  mReconstruction->PushNonPersistentMemory(mTag);
  // All of the free memory, measured first: the allocation cannot fail. None
  // if nothing is free (a zero-size one still moves the pool's end).
  const std::size_t bytes = mReconstruction->DeviceMemoryGap();
  if (bytes == 0U) {
    return;
  }
  try {
    mBlock = {.data = mReconstruction->AllocateDirectMemory(bytes, o2::gpu::GPUMemoryResource::MEMORY_GPU | o2::gpu::GPUMemoryResource::MEMORY_STACK), .bytes = bytes};
  } catch (...) {
    mReconstruction->PopNonPersistentMemory(o2::gpu::gpudatatypes::RecoStep::GenericTracking, mTag);
    throw;
  }
}

DeviceContext::Borrowed::~Borrowed() { mReconstruction->PopNonPersistentMemory(o2::gpu::gpudatatypes::RecoStep::GenericTracking, mTag); }

std::unique_ptr<DeviceContext::Borrowed> DeviceContext::borrow(std::uint64_t tag) const
{
  if (mOwned != nullptr) {
    throw std::logic_error("GenericTracking: borrow on a GPU reconstruction of its own");
  }
  return std::unique_ptr<Borrowed>{new Borrowed(*mReconstruction, tag)};
}

DeviceBlock DeviceContext::block(std::uint32_t index) const
{
  if (mChain == nullptr) {
    throw std::logic_error("GenericTracking: no blocks on a borrowed GPU reconstruction");
  }
  return mChain->GetBlock(index);
}

} // namespace o2::gtrk

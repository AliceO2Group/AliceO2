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

/// \file GPUChainGenericTracking.h
/// \brief The device memory of GenericTracking's device products.
///
/// A holder, as O2's GPUChainITS: the products run outside the chain, on
/// their backend (GPUReconstruction::GetGenericTrackingRuntime). The chain
/// sets aside one permanent block of the reconstruction's device pool per
/// product, of the size its creator asks for before Init, and hands it out
/// after Init.
/// DeviceContext's alone.

#ifndef GTRK_GPU_GPUCHAINGENERICTRACKING_H_
#define GTRK_GPU_GPUCHAINGENERICTRACKING_H_

#include "GPUO2ExternalUser.h" // first of O2's GPU headers outside GPU/

#include "GenericTracking/Tracking/GPU/DeviceArena.h"

#include "GPUChain.h"
#include "GPUProcessor.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace o2::gtrk
{

class GPUChainGenericTracking final : public o2::gpu::GPUChain
{
 public:
  /// As GPUReconstruction::AddChain makes it.
  explicit GPUChainGenericTracking(o2::gpu::GPUReconstruction* rec);

  GPUChainGenericTracking(const GPUChainGenericTracking&) = delete;
  GPUChainGenericTracking(GPUChainGenericTracking&&) = delete;
  GPUChainGenericTracking& operator=(const GPUChainGenericTracking&) = delete;
  GPUChainGenericTracking& operator=(GPUChainGenericTracking&&) = delete;
  ~GPUChainGenericTracking() final;
  int32_t Init() final { return 0; }
  int32_t PrepareEvent() final { return 0; }
  int32_t Finalize() final { return 0; }
  int32_t RunChain() final { return 0; }

  void RegisterPermanentMemoryAndProcessors() final;
  void RegisterGPUProcessors() final {}
  /// The blocks on the device; on the host the processors' shadow, which the
  /// device reconstruction keeps in its pinned pool.
  void MemorySize(size_t& gpuMem, size_t& pageLockedHostMem) final;
  /// What MemorySize reports on the host: the pinned pool a reconstruction
  /// holding only this chain needs (forceHostMemoryPoolSize).
  static size_t HostMemoryBytes();

  /// A block of \a bytes, before Init; its index for GetBlock.
  std::uint32_t AddBlock(size_t bytes);
  /// Block \a index, after Init.
  [[nodiscard]] DeviceBlock GetBlock(std::uint32_t index) const;

 private:
  /// A block's processor: the host-side one registers the resource, its
  /// device mirror places it (a device allocation needs the linked pair).
  struct BlockProcessor : public o2::gpu::GPUProcessor {
    size_t mBytes = 0;
    void* SetPointersBlock(void* mem);
  };
  struct BlockPair {
    BlockProcessor host;
    BlockProcessor device;
    int16_t resource = -1;
  };
  std::vector<std::unique_ptr<BlockPair>> mBlocks;
};

} // namespace o2::gtrk

#endif // GTRK_GPU_GPUCHAINGENERICTRACKING_H_

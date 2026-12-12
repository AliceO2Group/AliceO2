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

/// \file DeviceRuntime.h
/// \brief A GPU backend's services, vendor-neutral: streams, copies, fills
///        and the device's properties.
///
/// What every device code calls (the arenas, the storage, the trackers' and
/// the fitters' device code). A backend's runtime is its `DeviceBackend`
/// (GenericTracking/GPU/DeviceBackend.h), which also makes the device
/// products; the device memory is O2's GPU reconstruction's pool, of which
/// each product gets a block.

#ifndef GTRK_TRACKING_GPU_DEVICERUNTIME_H_
#define GTRK_TRACKING_GPU_DEVICERUNTIME_H_

#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceStream.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace o2::gtrk
{

/// One device-to-device copy of copyEachOnDevice.
struct DeviceCopy {
  void* to = nullptr;
  const void* from = nullptr;
  std::size_t bytes = 0U;
};

struct DeviceProperties {
  std::string name;
  std::string architecture;
  std::int32_t warpSize = 0;
  std::int32_t residentThreads = 0; ///< the multiprocessors' threads at once, all of them
  std::int32_t multiprocessors = 0;
  std::size_t freeMemoryBytes = 0; ///< the device's free memory when the runtime was made
};

/// Every call runs on the device current on the calling thread: the one
/// the reconstruction initialised.
class DeviceRuntime
{
 public:
  DeviceRuntime() = default;
  virtual ~DeviceRuntime() = default;
  DeviceRuntime(const DeviceRuntime&) = delete;
  DeviceRuntime& operator=(const DeviceRuntime&) = delete;
  DeviceRuntime(DeviceRuntime&&) = delete;
  DeviceRuntime& operator=(DeviceRuntime&&) = delete;

  [[nodiscard]] virtual const char* backend() const noexcept = 0;
  [[nodiscard]] virtual const DeviceProperties& properties() const noexcept = 0;

  [[nodiscard]] DeviceStream createStream();

  virtual void copyToDevice(void* to, const void* from, std::size_t bytes, DeviceStream& stream) = 0;
  virtual void copyToHost(void* to, const void* from, std::size_t bytes, DeviceStream& stream) = 0;
  virtual void copyOnDevice(void* to, const void* from, std::size_t bytes, DeviceStream& stream) = 0;
  /// Every copy of \a copies, none overlapping another's destination or
  /// source, by one kernel (a few for many copies) instead of a copy each.
  virtual void copyEachOnDevice(std::span<const DeviceCopy> copies, DeviceStream& stream) = 0;
  virtual void fill(void* to, std::uint8_t value, std::size_t bytes, DeviceStream& stream) = 0;

  /// Backend launchers use this to recover cudaStream_t/hipStream_t without
  /// exposing either type in a public header.
  [[nodiscard]] static void* nativeStream(DeviceStream& stream);

 protected:
  [[nodiscard]] virtual void* createStreamHandle() = 0;

 private:
  friend class DeviceStream;

  virtual void destroyStreamHandle(void* handle) noexcept = 0;
  virtual void synchronizeStreamHandle(void* handle) = 0;
};

} // namespace o2::gtrk

#endif // GTRK_TRACKING_GPU_DEVICERUNTIME_H_

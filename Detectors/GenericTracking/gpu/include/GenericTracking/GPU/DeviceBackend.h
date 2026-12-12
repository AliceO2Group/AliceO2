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

/// \file DeviceBackend.h
/// \brief A GPU backend: its runtime's services (DeviceRuntime.h) and the
///        makers of every device product it is built with, the trackers and
///        the secondary vertexing's fitters.
///
/// Made by the backend's library (GTrkGPUCUDA, GTrkGPUHIP) for the device
/// O2's GPU reconstruction initialised, through the reconstruction's backend
/// (GPUReconstruction::GetGenericTrackingRuntime). Above the tracking and the
/// vertexing: it names the products of both, which take only its services.

#ifndef GTRK_GPU_DEVICEBACKEND_H_
#define GTRK_GPU_DEVICEBACKEND_H_

#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/ITS3.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Detectors/TRKFT3TOF.h"
#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/LinkMaterial.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace o2::gtrk
{

/// Declared only: the backend names the products it makes, their users
/// include their headers.
template <DetectorLayout Det>
class DeviceTracker;
template <DetectorLayout Det, typename Material>
class DeviceSecondaryVertexFitter;

/// The layouts the backends build a device tracker for, and those they build
/// a secondary vertexing fitter for (the layouts with a secondary vertexer).
/// The backends' build compiles one unit per layout of each from its own
/// lists of the same layouts (gpu/CMakeLists.txt).
using DeviceTrackerLayouts = std::tuple<detectors::ITS, detectors::ITS3, detectors::MFT, detectors::TRKFT3, detectors::TRKFT3TOF>;
using DeviceSecondaryVertexFitterLayouts = std::tuple<detectors::TRKFT3, detectors::TRKFT3TOF>;

/// A backend's maker of \a D's device tracker, of its secondary vertexing
/// fitter, on its runtime, the product's arena on a block.
template <DetectorLayout D>
using DeviceTrackerMaker = std::unique_ptr<DeviceTracker<D>> (*)(DeviceRuntime& runtime, DeviceBlock block);
template <DetectorLayout D>
using DeviceSecondaryVertexFitterMaker = std::unique_ptr<DeviceSecondaryVertexFitter<D, LinkMaterial<D>>> (*)(DeviceRuntime& runtime, DeviceBlock block);

namespace device_backend_detail
{
template <typename Layouts>
struct Makers;
template <DetectorLayout... Ds>
struct Makers<std::tuple<Ds...>> {
  using Trackers = std::tuple<DeviceTrackerMaker<Ds>...>;
  using SecondaryVertexFitters = std::tuple<DeviceSecondaryVertexFitterMaker<Ds>...>;
};

template <typename D, typename Layouts>
inline constexpr bool kListed = false;
template <typename D, typename... Ds>
inline constexpr bool kListed<D, std::tuple<Ds...>> = (std::is_same_v<D, Ds> || ...);
} // namespace device_backend_detail

/// A backend's makers, one per layout of each list.
using DeviceTrackerMakers = device_backend_detail::Makers<DeviceTrackerLayouts>::Trackers;
using DeviceSecondaryVertexFitterMakers = device_backend_detail::Makers<DeviceSecondaryVertexFitterLayouts>::SecondaryVertexFitters;

class DeviceBackend : public DeviceRuntime
{
 public:
  /// The device tracker for \a D, its arena on \a block; std::runtime_error
  /// for a layout the backends are not built for.
  template <DetectorLayout D>
  [[nodiscard]] std::unique_ptr<DeviceTracker<D>> makeTracker(DeviceBlock block)
  {
    if constexpr (device_backend_detail::kListed<D, DeviceTrackerLayouts>) {
      return std::get<DeviceTrackerMaker<D>>(trackerMakers())(*this, block);
    } else {
      throw std::runtime_error(std::string{"GPU backend "} + backend() + ": no device tracker is built for " + D::name);
    }
  }

  /// The device fitter of the secondary vertexing's candidates for \a D
  /// (DeviceSecondaryVertexFitter.h), its arena on \a block;
  /// std::runtime_error for a layout without one.
  template <DetectorLayout D>
  [[nodiscard]] std::unique_ptr<DeviceSecondaryVertexFitter<D, LinkMaterial<D>>> makeSecondaryVertexFitter(DeviceBlock block)
  {
    if constexpr (device_backend_detail::kListed<D, DeviceSecondaryVertexFitterLayouts>) {
      return std::get<DeviceSecondaryVertexFitterMaker<D>>(secondaryVertexFitterMakers())(*this, block);
    } else {
      throw std::runtime_error(std::string{"GPU backend "} + backend() + ": no secondary vertexing fitter is built for " + D::name);
    }
  }

 private:
  [[nodiscard]] virtual const DeviceTrackerMakers& trackerMakers() const = 0;
  [[nodiscard]] virtual const DeviceSecondaryVertexFitterMakers& secondaryVertexFitterMakers() const = 0;
};

} // namespace o2::gtrk

#endif // GTRK_GPU_DEVICEBACKEND_H_

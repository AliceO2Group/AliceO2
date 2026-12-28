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
/// \file DeviceTrackSelectionModel.h
/// \brief The trained score of the selection's records on a device.

#ifndef GTRK_TRACKING_GPU_DEVICETRACKSELECTIONMODEL_H_
#define GTRK_TRACKING_GPU_DEVICETRACKSELECTIONMODEL_H_

#ifdef GPUCA_GPUCODE_COMPILEKERNELS
#error "host-only header included in a kernel unit"
#endif

#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace o2::gtrk
{

/// `TrackSelectionModel` for records on a device: the model behind the device
/// tracker's boundary, whatever library runs it.
class DeviceTrackSelectionModel
{
 public:
  DeviceTrackSelectionModel() = default;
  virtual ~DeviceTrackSelectionModel() = default;
  DeviceTrackSelectionModel(const DeviceTrackSelectionModel&) = delete;
  DeviceTrackSelectionModel& operator=(const DeviceTrackSelectionModel&) = delete;
  DeviceTrackSelectionModel(DeviceTrackSelectionModel&&) = delete;
  DeviceTrackSelectionModel& operator=(DeviceTrackSelectionModel&&) = delete;

  /// The scores of \a records records, whose \a inputs (`TrackSelectionInput`)
  /// follow each other, into \a scores, both on the device: after the work
  /// queued on \a stream and before what is queued on it next. Temporaries
  /// from \a arena's scratch end; what the model's library allocates for itself
  /// is beside the arena, in none of its figures, and allocated by the time the
  /// model is there: a call needs no more.
  [[nodiscard]] virtual StageStatus score(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, float* inputs, std::uint32_t records, float* scores) = 0;
};

/// The ONNX model \a onnx (as `loadTrackSelectionModel`'s) on device \a device of
/// the GPU backend \a backend, run by ONNX Runtime in device memory of its own.
/// Throws std::runtime_error for another shape, for a backend other than CUDA,
/// for an ONNX Runtime without CUDA, for a model it cannot run whole there and
/// for a device without room for it.
[[nodiscard]] std::unique_ptr<DeviceTrackSelectionModel> loadDeviceTrackSelectionModel(std::span<const char> onnx, std::uint32_t nInputs, std::string_view backend, std::int32_t device);

/// `CutModel` on a device.
struct DeviceCutModel {
  std::shared_ptr<DeviceTrackSelectionModel> model;
  float cut = 0.F;
};

/// `ClusterJudgeModels` on a device.
struct DeviceClusterJudgeModels {
  DeviceCutModel clusters;
  DeviceCutModel tracks;
  DeviceCutModel inactiveRows;
};

/// `loadClusterJudgeModels` for device \a device of the GPU backend \a backend,
/// each model as `loadDeviceTrackSelectionModel`'s, which says where that throws.
[[nodiscard]] std::shared_ptr<const DeviceClusterJudgeModels> loadDeviceClusterJudgeModels(const ClusterJudgeFiles& files, std::uint32_t nClusterInputs, std::uint32_t nTrackInputs, bool inactiveLayers, std::string_view backend, std::int32_t device);

} // namespace o2::gtrk

#endif // GTRK_TRACKING_GPU_DEVICETRACKSELECTIONMODEL_H_

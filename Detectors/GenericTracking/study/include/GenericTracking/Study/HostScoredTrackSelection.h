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

/// \file HostScoredTrackSelection.h
/// \brief A device tracker's selection scored by the host's model.

#ifndef GTRK_STUDY_HOSTSCOREDTRACKSELECTION_H_
#define GTRK_STUDY_HOSTSCOREDTRACKSELECTION_H_

#include "GenericTracking/Tracking/GPU/DeviceTrackSelectionModel.h"
#include "GenericTracking/Tracking/TrackSelectionInputs.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace o2::gtrk::study
{

/// The inputs copied to the host, scored there in the host tracker's batches,
/// and the scores copied back: from equal inputs the host tracker's own
/// scores, so that what the device does around the model compares with it.
class HostScoredTrackSelection final : public DeviceTrackSelectionModel
{
 public:
  HostScoredTrackSelection(std::shared_ptr<const TrackSelectionModel> model, std::uint32_t nInputs) : mModel(std::move(model)), mNInputs(nInputs) {}

  [[nodiscard]] StageStatus score(DeviceRuntime& runtime, DeviceArena& /*arena*/, DeviceStream& stream, float* inputs, std::uint32_t records, float* scores) final
  {
    std::vector<float> values(std::size_t{records} * mNInputs);
    std::vector<float> scored(records);
    runtime.copyToHost(values.data(), inputs, values.size() * sizeof(float), stream);
    stream.synchronize();
    for (std::uint32_t first = 0; first < records; first += kScoreBatch) {
      const std::uint32_t n = std::min(kScoreBatch, records - first);
      const auto begin = values.begin() + static_cast<std::ptrdiff_t>(std::size_t{first} * mNInputs);
      std::vector<float> batch(begin, begin + static_cast<std::ptrdiff_t>(std::size_t{n} * mNInputs));
      mModel->score(batch, std::span<float>{scored}.subspan(first, n));
    }
    runtime.copyToDevice(scores, scored.data(), scored.size() * sizeof(float), stream);
    stream.synchronize();
    return StageStatus::kComplete;
  }

 private:
  std::shared_ptr<const TrackSelectionModel> mModel;
  std::uint32_t mNInputs = 0U;
};

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_HOSTSCOREDTRACKSELECTION_H_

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

/// \file TrackSelectionModel.h
/// \brief The trained model that scores the selection's records, an ONNX model
///        run by ONNX Runtime (O2's `o2::ml::OrtModel`), kept behind the
///        tracking library's boundary.

#ifndef GTRK_TRACKING_TRACKSELECTIONMODEL_H_
#define GTRK_TRACKING_TRACKSELECTIONMODEL_H_

#ifdef GPUCA_GPUCODE_COMPILEKERNELS
#error "host-only header included in a kernel unit"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace o2::gtrk
{

class TrackSelectionModel
{
 public:
  TrackSelectionModel() = default;
  virtual ~TrackSelectionModel() = default;
  TrackSelectionModel(const TrackSelectionModel&) = delete;
  TrackSelectionModel& operator=(const TrackSelectionModel&) = delete;
  TrackSelectionModel(TrackSelectionModel&&) = delete;
  TrackSelectionModel& operator=(TrackSelectionModel&&) = delete;

  /// The scores of the records whose \a inputs (`TrackSelectionInput`) follow each
  /// other, one per element of \a scores, on the calling thread; several
  /// threads may call it at once.
  virtual void score(std::vector<float>& inputs, std::span<float> scores) const = 0;
};

/// The model of the ONNX file whose bytes are \a onnx, which are not needed
/// after. Its one input takes \a nInputs values per
/// record, its one output gives the score. Throws std::runtime_error for
/// another shape.
[[nodiscard]] std::shared_ptr<const TrackSelectionModel> loadTrackSelectionModel(std::span<const char> onnx, std::uint32_t nInputs);

/// A trained model and its cut: what scores below it is refused.
template <typename Model>
struct CutModelOf {
  std::shared_ptr<Model> model;
  float cut = 0.F;
};
using CutModel = CutModelOf<const TrackSelectionModel>;

/// The cluster judge's models (ClusterJudge.h), trained together: of a track's
/// clusters, of the track after it, and of an inactive layer's row matched to a
/// track later (none for a layout without inactive layers).
template <typename Model>
struct ClusterJudgeModelsOf {
  CutModelOf<Model> clusters;
  CutModelOf<Model> tracks;
  CutModelOf<Model> inactiveRows;
};
using ClusterJudgeModels = ClusterJudgeModelsOf<const TrackSelectionModel>;

/// Which of them.
enum class ClusterJudgeRole : std::uint8_t { kClusters,
                                             kTracks,
                                             kInactiveRows,
                                             kCount };

/// The ONNX files' bytes, by `ClusterJudgeRole`; empty for none.
using ClusterJudgeFiles = std::array<std::vector<char>, static_cast<std::size_t>(ClusterJudgeRole::kCount)>;

/// \a role as the CCDB's folder and the files' metadata name it.
[[nodiscard]] constexpr std::string_view clusterJudgeRoleName(ClusterJudgeRole role) { return std::array<std::string_view, static_cast<std::size_t>(ClusterJudgeRole::kCount)>{"Clusters", "Tracks", "InactiveRows"}[static_cast<std::size_t>(role)]; }

/// The judge's models of \a files, taking \a nClusterInputs values per cluster
/// and \a nTrackInputs per track. Each file's metadata hold its "cut", its
/// "role" (`clusterJudgeRoleName`) and the "set" it was trained in, the same
/// for all: two of the models take the same inputs, and a score is of the judge
/// it was trained behind. Throws std::runtime_error where they do not fit.
[[nodiscard]] std::shared_ptr<const ClusterJudgeModels> loadClusterJudgeModels(const ClusterJudgeFiles& files, std::uint32_t nClusterInputs, std::uint32_t nTrackInputs, bool inactiveLayers);

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRACKSELECTIONMODEL_H_

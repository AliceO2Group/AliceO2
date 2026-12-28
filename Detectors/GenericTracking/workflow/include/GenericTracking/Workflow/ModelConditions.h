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

/// \file ModelConditions.h
/// \brief The tracking's trained models, CCDB objects: each an ONNX file's bytes
///        in O2's `o2::tpc::ORTRootSerializer`.
///
/// Optional: `GTRKReco<DET>.mlTrackSelectionModel` is the CCDB path of the one
/// that scores the selections, `GTRKReco<DET>.mlClusterJudge` the folder of the
/// cluster judge's (`clusterJudgePath`). Empty, no input is declared and
/// nothing fetched. Else every device that tracks declares them, and what the
/// CCDB delivers goes to the device's `TrackingInterface`, which runs it where
/// the tracking runs. A run is of one collision system, so the objects' validity
/// picks the system's models.

#ifndef GTRK_WORKFLOWS_MODELCONDITIONS_H_
#define GTRK_WORKFLOWS_MODELCONDITIONS_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"
#include "GenericTracking/Workflow/DataSpecs.h"
#include "GenericTracking/Workflow/RecoParam.h"
#include "GenericTracking/Workflow/TrackingInterface.h"

#include "ORTRootSerializer.h"

#include "Framework/CCDBParamSpec.h"
#include "Framework/ConcreteDataMatcher.h"
#include "Framework/InputRecord.h"
#include "Framework/InputSpec.h"
#include "Framework/ProcessingContext.h"
#include "Headers/DataHeader.h"

#include <fairlogger/Logger.h>

#include <span>
#include <string>
#include <vector>

namespace o2::gtrk::workflow
{

/// The ONNX file in \a object.
[[nodiscard]] inline std::span<const char> onnxOf(const o2::tpc::ORTRootSerializer& object) { return {object.getONNXModel(), object.getONNXModelSize()}; }

/// The CCDB path of one of the cluster judge's models in \a folder
/// (`GTRKReco<DET>.mlClusterJudge`).
[[nodiscard]] inline std::string clusterJudgePath(const std::string& folder, ClusterJudgeRole role) { return folder + "/" + std::string{clusterJudgeRoleName(role)}; }

/// \a Det's models as condition inputs of a device that tracks (see above).
template <DetectorLayout Det>
struct ModelConditions {
  static void declare(std::vector<o2::framework::InputSpec>& inputs)
  {
    for (const auto& model : models()) {
      inputs.emplace_back(inputBinding<Det>(model.binding), detectorOrigin<Det>(), model.description, 0, o2::framework::Lifetime::Condition, o2::framework::ccdbParamSpec(model.path));
    }
  }

  /// At the top of the device's run: delivers new ones through finaliseCCDB, the
  /// cluster judge's into \a interface together, once all of them are there.
  static void checkUpdates(o2::framework::ProcessingContext& pc, TrackingInterface<Det>& interface)
  {
    for (const auto& model : models()) {
      pc.inputs().get<o2::tpc::ORTRootSerializer*>(inputBinding<Det>(model.binding).c_str());
    }
    interface.loadClusterJudge();
  }

  /// Whether \a matcher is a model, which \a interface then takes.
  static bool finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj, TrackingInterface<Det>& interface)
  {
    for (const auto& model : models()) {
      if (!(matcher == o2::framework::ConcreteDataMatcher(detectorOrigin<Det>(), model.description, 0))) {
        continue;
      }
      if (obj == nullptr) {
        LOGP(fatal, "{}'s model from the CCDB ({}) cannot be read", Det::name, model.path);
        return true;
      }
      const auto onnx = onnxOf(*static_cast<const o2::tpc::ORTRootSerializer*>(obj));
      if (model.judges) {
        interface.setClusterJudgeFile(model.role, onnx);
      } else {
        interface.loadTrackSelectionModel(onnx);
      }
      LOGP(info, "{}'s model from the CCDB ({}, {} bytes)", Det::name, model.path, onnx.size());
      return true;
    }
    return false;
  }

 private:
  struct Model {
    const char* binding = nullptr;
    o2::header::DataDescription description;
    std::string path;
    bool judges = false; ///< one of the cluster judge's, else the selection's
    ClusterJudgeRole role = ClusterJudgeRole::kClusters;
  };

  /// The configured ones.
  [[nodiscard]] static std::vector<Model> models()
  {
    std::vector<Model> all;
    const auto& param = recoParam<Det>();
    if (!param.mlTrackSelectionModel.empty()) {
      all.push_back({.binding = "trackSelectionModel", .description = {"TRACKSELMODEL"}, .path = param.mlTrackSelectionModel});
    }
    if (!param.mlClusterJudge.empty()) {
      all.push_back({.binding = "clusterJudgeClusters", .description = {"JUDGECLUSTERS"}, .path = clusterJudgePath(param.mlClusterJudge, ClusterJudgeRole::kClusters), .judges = true, .role = ClusterJudgeRole::kClusters});
      all.push_back({.binding = "clusterJudgeTracks", .description = {"JUDGETRACKS"}, .path = clusterJudgePath(param.mlClusterJudge, ClusterJudgeRole::kTracks), .judges = true, .role = ClusterJudgeRole::kTracks});
      if constexpr (Detector<Det>::inactiveLayers != 0U) {
        all.push_back({.binding = "clusterJudgeInactive", .description = {"JUDGEINACTIVE"}, .path = clusterJudgePath(param.mlClusterJudge, ClusterJudgeRole::kInactiveRows), .judges = true, .role = ClusterJudgeRole::kInactiveRows});
      }
    }
    return all;
  }
};

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOWS_MODELCONDITIONS_H_

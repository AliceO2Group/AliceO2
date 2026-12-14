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

#ifndef ALICEO2_SIMDATAFORMAT_STACKPARAM_H_
#define ALICEO2_SIMDATAFORMAT_STACKPARAM_H_

#include "CommonUtils/ConfigurableParam.h"
#include "CommonUtils/ConfigurableParamHelper.h"

namespace o2
{
namespace sim
{

// configuration parameters for simulation Stack
struct StackParam : public o2::conf::ConfigurableParamHelper<StackParam> {
  // Enable only for complete unpruned truth production; version-stamps MCTracks.
  bool recordDetectorContributions = false;
  bool storeSecondaries = true;
  bool pruneKine = true;
  std::string transportPrimary = "all";
  std::string transportPrimaryFileName = "";
  std::string transportPrimaryFuncName = "";
  bool transportPrimaryInvert = false;
  // simnet.birth.v1: 34 raw birth features. The ONNX graph selects its inputs,
  // embeds preprocessing/domain guards and returns [batch,1] class-1 probability.
  // Class 1 means no recorded hits in the entire subtree. Invalid scores keep tracks.
  std::string transportPrimaryOnnxCCDBPath = "";
  // Local deployment graph, mutually exclusive with the CCDB path.
  std::string transportPrimaryOnnxModelFile = "";
  // Optional flattened copy of a tree-ensemble ONNX model (pruning_chain/lib/onnx_trees.py). Scores are then computed
  // natively, which avoids the fixed cost of one onnxruntime call per batch; the ONNX model is still loaded and the two
  // are compared on test rows at start-up (mismatch aborts).
  std::string transportPrimaryOnnxNativeTrees = "";
  // Tracks whose straight-line flight reaches a plane z = z0 within R <= rmax are never rejected: "z0:rmax;z0:rmax" in cm,
  // e.g. "335:40;-84.5:40;1700:40;-1950:40" for the FT0 and FDD acceptance. Empty disables.
  std::string transportPrimaryOnnxProtectCones = "";
  // Rejection threshold per particle type and momentum bin (file "simnet-thresholds-v1", see TrackTransportRules.h).
  // Replaces transportPrimaryOnnxThreshold for the tracks it covers. Empty disables.
  std::string transportPrimaryOnnxThresholdTable = "";
  // Record birth scores in MCTrack and transport every track for unbiased truth.
  // Requires pruneKine=false and storeSecondaries=true. No threshold is needed.
  bool transportPrimaryOnnxShadow = false;
  // Parallel simulation: one event-merged CSV per output prefix. Empty disables.
  // Only active in shadow mode; "auto" gives <prefix>_transport_scores.csv.
  std::string transportPrimaryOnnxCsv = "auto";
  // Export input roots only; subtree truth still uses every transport descendant.
  bool transportPrimaryOnnxCsvRootsOnly = false;
  std::string transportPrimaryOnnxModelLabel = ""; // short model identifier in CSV rows
  // Double preserves validation cuts just above tied float32 scores.
  double transportPrimaryOnnxThreshold = -1.; // require explicit configuration
  int transportPrimaryOnnxOutputIndex = 0;
  bool transportPrimaryOnnxApplySigmoid = false; // probability already in graph
  // Saved roots-v3 models only saw simulation roots, including injected tracks.
  // Enable only for a model trained/validated on transport secondaries too.
  bool transportPrimaryOnnxSecondaries = false;
  // Scoring and rejection are separate. Shadow mode still scores protected tracks.
  // Keep these defaults until corrected contribution truth and independent validation exist.
  bool transportPrimaryOnnxProtectOpticalPhotons = true;
  bool transportPrimaryOnnxProtectSecondaries = true;

  // boilerplate stuff + make principal key "Stack"
  O2ParamDef(StackParam, "Stack");
};

} // namespace sim
} // namespace o2

#endif // ALICEO2_SIMDATAFORMAT_STACKPARAM_H_

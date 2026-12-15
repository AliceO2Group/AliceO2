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

/// \file Stack.cxx
/// \brief Implementation of the Stack class
/// \author M. Al-Turany, S. Wenzel - June 2014

#include "DetectorsBase/Stack.h"
#include "DetectorsBase/Detector.h"
#include <DetectorsBase/VMCSeederService.h>
#include "DetectorsCommonDataFormats/DetID.h"
#include "SimulationDataFormat/MCTrack.h"

#include "FairDetector.h"      // for FairDetector
#include <fairlogger/Logger.h> // for FairLogger
#include "FairRootManager.h"
#include "SimulationDataFormat/BaseHits.h"
#include "SimulationDataFormat/StackParam.h"
#include "CommonUtils/ConfigurationMacroHelper.h"
#include "CCDB/BasicCCDBManager.h"
#include "ML/OrtInterface.h"
#include "DetectorsBase/TrackTransportUtils.h"

#include "TLorentzVector.h" // for TLorentzVector
#include "TParticle.h"      // for TParticle
#include "TRefArray.h"      // for TRefArray
#include "TVirtualMC.h"     // for VMC
#include "TMCProcess.h"     // for VMC Particle Production Process
#include "TParticlePDG.h"
#include "TGeoManager.h"
#include "TGeoNavigator.h"
#include "TGeoCache.h"
#include "TGeoMedium.h"
#include "TGeoVolume.h"

#include <algorithm>
#include <cassert>
#include <cstddef> // for NULL
#include <array>
#include <cmath>
#include <map>
#include <fstream>
#include <iterator>
#include <memory>
#include <limits>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <unordered_map>
#include <sstream>
#include "DetectorsBase/SimRandom.h"

using std::cout;
using std::endl;
using std::pair;
using namespace o2::data;

namespace
{
// Versioned raw birth-feature superset; selection and preprocessing live in ONNX.
constexpr size_t OnnxFeatureCount = o2::data::detail::TrackTransportFeatureCount;

// Gradient-boosted trees of a simnet.birth.v1 model, flattened from the ONNX TreeEnsembleClassifier by
// pruning_chain/lib/onnx_trees.py (format documented there). Evaluating a few dozen small trees natively takes about a
// microsecond, whereas every onnxruntime call has a fixed cost of ~20 us that dominates when the batches hold only a few
// sibling tracks.
// -confKey splits on ';', so several planes are given as "z:rmax,z:rmax" there; the class itself splits on ';'.
o2::data::detail::ConeProtection makeCones(std::string text)
{
  std::replace(text.begin(), text.end(), ',', ';');
  return o2::data::detail::ConeProtection(text);
}

class NativeTrees
{
 public:
  explicit NativeTrees(const std::string& path)
  {
    std::ifstream in(path);
    std::string magic;
    size_t nSelected = 0, nTrees = 0, nNodes = 0;
    in >> magic >> nSelected >> nTrees >> nNodes >> mBase;
    if (!in || magic != "simnet-trees-v1" || nSelected == 0 || nSelected > MaxSelected || nTrees == 0 || nNodes == 0) {
      throw std::runtime_error("Cannot read native tree file " + path);
    }
    mSelected.resize(nSelected);
    for (auto& column : mSelected) {
      in >> column;
      if (column >= OnnxFeatureCount) {
        throw std::runtime_error("Native tree file " + path + " selects a column outside the birth features");
      }
    }
    mRoots.resize(nTrees);
    for (auto& root : mRoots) {
      in >> root;
    }
    mNodes.resize(nNodes);
    for (auto& node : mNodes) {
      in >> node.feature >> node.value >> node.trueChild >> node.falseChild;
    }
    if (!in) {
      throw std::runtime_error("Truncated native tree file " + path);
    }
    for (const auto root : mRoots) {
      if (root >= nNodes) {
        throw std::runtime_error("Native tree file " + path + " has an invalid root");
      }
    }
    for (const auto& node : mNodes) {
      const bool leaf = node.feature < 0;
      if (!leaf && (static_cast<size_t>(node.feature) >= nSelected || node.trueChild >= nNodes || node.falseChild >= nNodes)) {
        throw std::runtime_error("Native tree file " + path + " has an invalid node");
      }
    }
  }

  // row: the 34 raw birth features. NaN when a selected feature is not finite (the track is kept).
  float evaluate(const float* row) const
  {
    std::array<float, MaxSelected> x;
    for (size_t i = 0; i < mSelected.size(); ++i) {
      x[i] = row[mSelected[i]];
    }
    return evaluateSelected(x.data());
  }

  const std::vector<uint32_t>& selected() const { return mSelected; }

  // x holds the selected columns only, in the order of selected(). NaN when one of them is not finite.
  float evaluateSelected(const float* x) const
  {
    for (size_t i = 0; i < mSelected.size(); ++i) {
      if (!std::isfinite(x[i])) {
        return std::numeric_limits<float>::quiet_NaN();
      }
    }
    float sum = static_cast<float>(mBase);
    for (const auto root : mRoots) {
      auto n = root;
      while (mNodes[n].feature >= 0) {
        n = x[mNodes[n].feature] <= mNodes[n].value ? mNodes[n].trueChild : mNodes[n].falseChild;
      }
      sum += mNodes[n].value;
    }
    return 1.f / (1.f + std::exp(-sum));
  }

 private:
  struct Node {
    int feature = -1; // column in the selected row, negative for leaves
    float value = 0.f; // threshold, or leaf value
    uint32_t trueChild = 0, falseChild = 0;
  };
  static constexpr size_t MaxSelected = 64;
  double mBase = 0.;
  std::vector<uint32_t> mSelected;
  std::vector<uint32_t> mRoots;
  std::vector<Node> mNodes;
};

class OnnxTrackTransport
{
 public:
  explicit OnnxTrackTransport(const o2::sim::StackParam& param)
    : mThreshold(param.transportPrimaryOnnxThreshold),
      mOutputIndex(param.transportPrimaryOnnxOutputIndex),
      mApplySigmoid(param.transportPrimaryOnnxApplySigmoid)
  {
    if (!param.transportPrimaryOnnxShadow && (!std::isfinite(mThreshold) || mThreshold < 0. || mThreshold > std::nextafter(1., std::numeric_limits<double>::infinity()))) {
      throw std::runtime_error("ONNX pruning requires an explicit probability threshold (or nextafter(1,+inf) to keep all)");
    }
    if (param.transportPrimaryOnnxShadow && !param.transportPrimaryOnnxCsv.empty() && !param.recordDetectorContributions) {
      throw std::runtime_error("Shadow CSV v2 requires Stack.recordDetectorContributions=true");
    }
    if (mApplySigmoid || mOutputIndex != 0) {
      throw std::runtime_error("simnet.birth.v1 outputs one probability: set OnnxApplySigmoid=false and OnnxOutputIndex=0");
    }
    if (param.transportPrimaryOnnxShadow && (param.pruneKine || !param.storeSecondaries)) {
      throw std::runtime_error("ONNX shadow mode requires Stack.pruneKine=false and Stack.storeSecondaries=true to retain scored tracks and ancestry");
    }
    if (param.transportPrimaryOnnxCCDBPath.empty() == param.transportPrimaryOnnxModelFile.empty()) {
      throw std::runtime_error("Set exactly one of Stack.transportPrimaryOnnxCCDBPath and Stack.transportPrimaryOnnxModelFile");
    }
    const auto modelLocation = param.transportPrimaryOnnxModelFile.empty() ? param.transportPrimaryOnnxCCDBPath : param.transportPrimaryOnnxModelFile;
    if (!param.transportPrimaryOnnxModelFile.empty()) {
      std::ifstream file(param.transportPrimaryOnnxModelFile, std::ios::binary);
      if (!file) {
        throw std::runtime_error("Cannot open ONNX model " + modelLocation);
      }
      mModelBytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
      if (file.bad()) {
        throw std::runtime_error("Failed reading ONNX model " + modelLocation);
      }
    } else {
      auto& ccdbManager = o2::ccdb::BasicCCDBManager::instance();
      auto& ccdb = ccdbManager.getCCDBAccessor();
      std::map<std::string, std::string> headers;
      const auto createdNotAfter = ccdbManager.getCreatedNotAfter();
      const auto createdNotBefore = ccdbManager.getCreatedNotBefore();
      ccdb.loadFileToMemory(mModelBytes, param.transportPrimaryOnnxCCDBPath, {},
                            ccdbManager.getTimestamp(), &headers, {},
                            createdNotAfter ? std::to_string(createdNotAfter) : "",
                            createdNotBefore ? std::to_string(createdNotBefore) : "");
    }
    if (mModelBytes.empty()) {
      throw std::runtime_error("Empty ONNX model at " + modelLocation);
    }

    std::unordered_map<std::string, std::string> options{{"model-path", modelLocation},
                                                         {"device-type", "CPU"},
                                                         {"intra-op-num-threads", "1"},
                                                         {"inter-op-num-threads", "1"},
                                                         {"enable-optimizations", "99"},
                                                         {"logging-level", "2"},
                                                         {"onnx-environment-name", "primary-transport-pruning"}};
    mModel.init(options);
    mModel.initSessionFromBuffer(mModelBytes.data(), mModelBytes.size());
    if (!param.transportPrimaryOnnxShadow &&
        mModel.getModelMetadata("simnet.label_schema") != "detector-contribution.v1") {
      throw std::runtime_error("Hard pruning requires detector-contribution.v1 training truth; legacy models are shadow-only");
    }

    const auto inputShapes = mModel.getNumInputNodes();
    if (inputShapes.size() != 1 || inputShapes[0].size() != 2 ||
        (inputShapes[0][0] != 1 && inputShapes[0][0] != -1) ||
        inputShapes[0][1] != OnnxFeatureCount ||
        mModel.getInputNames() != std::vector<std::string>{"birth_features_v1"}) {
      throw std::runtime_error("track transport ONNX model must have one birth_features_v1 float input with 34 features");
    }
    const auto outputShapes = mModel.getNumOutputNodes();
    if (!o2::data::detail::validTrackTransportOutput(outputShapes, mOutputIndex) ||
        outputShapes[0].size() != 2 || outputShapes[0][1] != 1 ||
        mModel.getOutputNames() != std::vector<std::string>{"probability_hit_free_subtree"}) {
      throw std::runtime_error("track transport ONNX model must output probability_hit_free_subtree as [batch,1]");
    }
    if (!param.transportPrimaryOnnxNativeTrees.empty()) {
      mNative = std::make_unique<NativeTrees>(param.transportPrimaryOnnxNativeTrees);
      crossCheckNativeTrees();
      LOG(info) << "Track scoring uses the native trees of " << param.transportPrimaryOnnxNativeTrees
                << " (verified against the ONNX model)";
    }
  }

  // The flattened trees must reproduce the ONNX model: compare them on deterministic pseudo-random rows (and one row with a
  // non-finite input) before the model is allowed to reject any track.
  void crossCheckNativeTrees()
  {
    constexpr size_t Rows = 512;
    std::vector<float> matrix(Rows * OnnxFeatureCount);
    uint64_t state = 0x9e3779b97f4a7c15ull;
    auto uniform = [&state]() {
      state = state * 6364136223846793005ull + 1442695040888963407ull;
      return static_cast<float>((state >> 40) & 0xffffff) / 16777216.f;
    };
    for (size_t r = 0; r < Rows; ++r) {
      for (size_t f = 0; f < OnnxFeatureCount; ++f) {
        // a wide mixture of scales and signs so that most leaves are reached
        const float scale = std::pow(10.f, 6.f * uniform() - 3.f);
        matrix[r * OnnxFeatureCount + f] = (uniform() < 0.3f ? -1.f : 1.f) * scale * (uniform() < 0.2f ? 1.f : uniform() * 10.f);
      }
    }
    matrix[3 * OnnxFeatureCount + 2] = std::numeric_limits<float>::quiet_NaN();
    std::vector<std::vector<float>> inputs(1, matrix);
    const auto expected = mModel.inference<float, float>(inputs);
    if (expected.size() < Rows) {
      throw std::runtime_error("native tree cross-check: unexpected ONNX output size");
    }
    for (size_t r = 0; r < Rows; ++r) {
      const float native = mNative->evaluate(&matrix[r * OnnxFeatureCount]);
      const float onnx = expected[r];
      const bool bothNaN = std::isnan(native) && std::isnan(onnx);
      if (!bothNaN && !(std::abs(native - onnx) <= 1e-5f)) {
        throw std::runtime_error("native trees disagree with the ONNX model on cross-check row " + std::to_string(r) +
                                 ": native " + std::to_string(native) + " onnx " + std::to_string(onnx));
      }
    }
  }

  // Scores a batch of birth states with a single model evaluation. The decision of every track is a pure function of its
  // own features, so it does not depend on which tracks it is batched with.
  void score(const std::vector<TParticle>& particles, const std::vector<double>& motherPdgs,
             double eventX, double eventY, double eventZ, std::vector<float>& scores)
  {
    const size_t n = particles.size();
    scores.assign(n, std::numeric_limits<float>::quiet_NaN());
    if (n == 0) {
      return;
    }
    TGeoNavigator* navigator = nullptr;
    if (gGeoManager && gGeoManager->IsClosed()) {
      // Private per-thread navigators preserve the engine's geometry state.
      std::lock_guard<std::mutex> lock(mNavigatorMutex);
      auto& entry = mNavigators[std::this_thread::get_id()];
      if (!entry) {
        entry = std::make_unique<TGeoNavigator>(gGeoManager);
        entry->BuildCache();
        entry->GetCache()->BuildInfoBranch();
      }
      navigator = entry.get();
    }
    if (mNative) {
      // Native trees: no feature matrix and no onnxruntime call; only the columns the trees read are computed (the geometry
      // lookup for the medium only if one of them is the medium); the same validity rule as for the ONNX output applies.
      const auto& columns = mNative->selected();
      const bool needMedium = std::find(columns.begin(), columns.end(), 17u) != columns.end();
      std::array<float, 64> row;
      for (size_t i = 0; i < n; ++i) {
        const auto& particle = particles[i];
        float medium = std::numeric_limits<float>::quiet_NaN();
        if (needMedium && navigator && std::isfinite(particle.Vx()) && std::isfinite(particle.Vy()) && std::isfinite(particle.Vz())) {
          navigator->CdTop();
          auto* node = navigator->FindNode(particle.Vx(), particle.Vy(), particle.Vz());
          if (node && node->GetVolume() && node->GetVolume()->GetMedium()) {
            medium = o2::data::detail::trackTransportMediumCode(node->GetVolume()->GetMedium()->GetName());
          }
        }
        o2::data::detail::fillSelectedTrackTransportFeatures(particle, motherPdgs[i], medium, eventX, eventY, eventZ,
                                                             columns.data(), columns.size(), row.data());
        const float value = mNative->evaluateSelected(row.data());
        if (std::isfinite(value) && value >= 0.f && value <= 1.f) {
          scores[i] = value;
        }
      }
      return;
    }
    // Features of all tracks as one row-major [n, OnnxFeatureCount] matrix; rows with an invalid feature vector are skipped
    // and keep a NaN score (the track is kept).
    std::vector<float> matrix;
    matrix.reserve(n * OnnxFeatureCount);
    std::vector<size_t> rowOf;
    rowOf.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const auto& particle = particles[i];
      // Missing medium stays NaN: only graphs that select it must keep the track.
      float medium = std::numeric_limits<float>::quiet_NaN();
      if (navigator && std::isfinite(particle.Vx()) && std::isfinite(particle.Vy()) && std::isfinite(particle.Vz())) {
        navigator->CdTop();
        auto* node = navigator->FindNode(particle.Vx(), particle.Vy(), particle.Vz());
        if (node && node->GetVolume() && node->GetVolume()->GetMedium()) {
          medium = o2::data::detail::trackTransportMediumCode(node->GetVolume()->GetMedium()->GetName());
        }
      }
      auto features = o2::data::detail::makeTrackTransportFeatures(particle, motherPdgs[i], medium, eventX, eventY, eventZ);
      if (!o2::data::detail::validTrackTransportFeatures(features)) {
        continue;
      }
      matrix.insert(matrix.end(), features.begin(), features.end());
      rowOf.push_back(i);
    }
    const size_t rows = rowOf.size();
    for (size_t first = 0; first < rows; first += MaxBatch) {
      const size_t count = std::min(MaxBatch, rows - first);
      std::vector<std::vector<float>> inputs(1);
      inputs[0].assign(matrix.begin() + first * OnnxFeatureCount, matrix.begin() + (first + count) * OnnxFeatureCount);
      // OrtModel mutates its shape buffers during inference. Stack clones share
      // this classifier, so protect the session and those buffers together.
      std::lock_guard<std::mutex> lock(mMutex);
      auto output = mModel.inference<float, float>(inputs);
      if (output.size() < count || static_cast<size_t>(mOutputIndex) != 0) {
        throw std::runtime_error("Stack.transportPrimaryOnnxOutputIndex is outside the model output");
      }
      for (size_t k = 0; k < count; ++k) {
        const float value = output[k];
        const size_t i = rowOf[first + k];
        if (std::isfinite(value) && value >= 0.f && value <= 1.f) {
          scores[i] = value;
          continue;
        }
        ++mInvalidScores;
        if (mInvalidScores <= 5 || mInvalidScores % 100000 == 0) {
          std::ostringstream missing;
          const float* row = &inputs[0][k * OnnxFeatureCount];
          for (size_t f = 0; f < OnnxFeatureCount; ++f) {
            if (!std::isfinite(row[f])) {
              missing << o2::data::detail::TrackTransportFeatureNames[f] << ' ';
            }
          }
          LOG(warning) << "ONNX invalid score #" << mInvalidScores << " pdg=" << particles[i].GetPdgCode()
                       << " motherPdg=" << motherPdgs[i] << " raw_nonfinite_features=[" << missing.str()
                       << "] (may include unused inputs); track kept";
        }
      }
    }
  }

 private:
  std::vector<char> mModelBytes; // Must outlive the session (members are destroyed in reverse order).
  o2::ml::OrtModel mModel;
  std::unique_ptr<NativeTrees> mNative; // optional replacement of the onnxruntime call
  static constexpr size_t MaxBatch = 8192; // bounds the input tensor of one model evaluation
  std::mutex mMutex;          // the model session and its shape buffers
  std::mutex mNavigatorMutex; // the navigator map
  std::map<std::thread::id, std::unique_ptr<TGeoNavigator>> mNavigators;
  double mThreshold;
  int mOutputIndex;
  bool mApplySigmoid;
  uint64_t mInvalidScores = 0;
};

// a TParticle copied from a per-thread prototype per PDG code, avoiding the ROOT-locked PDG lookup
TParticle makeParticle(int pdg, int status, int mother1, int mother2, int daughter1, int daughter2,
                       double px, double py, double pz, double e, double vx, double vy, double vz, double t)
{
  thread_local std::unordered_map<int, TParticle> prototypes;
  auto it = prototypes.find(pdg);
  if (it == prototypes.end()) {
    TParticle p(pdg, status, mother1, mother2, daughter1, daughter2, px, py, pz, e, vx, vy, vz, t);
    if (p.GetPDG(1)) { // unknown codes may still be added to TDatabasePDG later
      prototypes.emplace(pdg, p);
    }
    return p;
  }
  TParticle p(it->second); // the copy keeps the PDG record and the mass
  p.SetStatusCode(status);
  p.SetFirstMother(mother1);
  p.SetLastMother(mother2);
  p.SetFirstDaughter(daughter1);
  p.SetLastDaughter(daughter2);
  p.SetMomentum(px, py, pz, e);
  p.SetProductionVertex(vx, vy, vz, t);
  return p;
}
} // namespace

// small helper function to append to vector at arbitrary position
template <typename T, typename I>
void insertInVector(std::vector<T>& v, I index, T e)
{
  auto currentsize = v.size();
  if (index >= currentsize) {
    const auto newsize = std::max(index + 1, (I)(1 + currentsize * 1.2));
    v.resize(newsize, T(-1));
  }
  // new size must at least be as large as index
  // assert(index < v.size());
  v[index] = e;
}

Stack::Stack(Int_t size)
  : FairGenericStack(),
    mStack(),
    mParticles(),
    mTracks(new std::vector<o2::MCTrack>),
    mTrackIDtoParticlesEntry(1000000, -1),
    mIndexMap(),
    mIndexOfCurrentTrack(-1),
    mIndexOfCurrentPrimary(-1),
    mNumberOfPrimaryParticles(0),
    mNumberOfEntriesInParticles(0),
    mNumberOfEntriesInTracks(0),
    mNumberOfPrimariesforTracking(0),
    mNumberOfPrimariesPopped(0),
    mStoreMothers(kTRUE),
    mStoreSecondaries(kTRUE),
    mMinHits(1),
    mEnergyCut(0.),
    mTrackRefs(new std::vector<o2::TrackReference>),
    mIsG4Like(false)
{
  auto vmc = TVirtualMC::GetMC();
  if (vmc) {
    mIsG4Like = !(vmc->SecondariesAreOrdered());
  }

  auto& param = o2::sim::StackParam::Instance();
  if (param.recordDetectorContributions &&
      (param.pruneKine || !param.storeSecondaries ||
       (param.transportPrimary != "all" && !(param.transportPrimary == "onnx" && param.transportPrimaryOnnxShadow)))) {
    throw std::runtime_error("Contribution truth requires complete unpruned transport: pruneKine=false, storeSecondaries=true, transportPrimary=all or ONNX shadow");
  }
  TransportFcn transportPrimary;
  if (param.transportPrimary.compare("none") == 0) {
    transportPrimary = [](const TParticle& p, const std::vector<TParticle>& particles) {
      return false;
    };
  } else if (param.transportPrimary.compare("all") == 0) {
    transportPrimary = [](const TParticle& p, const std::vector<TParticle>& particles) {
      return true;
    };
  } else if (param.transportPrimary.compare("barrel") == 0) {
    transportPrimary = [](const TParticle& p, const std::vector<TParticle>& particles) {
      return (std::fabs(p.Eta()) < 2.0);
    };
  } else if (param.transportPrimary.compare("external") == 0) {
    transportPrimary = o2::conf::GetFromMacro<o2::data::Stack::TransportFcn>(param.transportPrimaryFileName,
                                                                             param.transportPrimaryFuncName,
                                                                             "o2::data::Stack::TransportFcn", "stack_transport_primary");
    if (!transportPrimary) {
      LOG(fatal) << "Failed to retrieve external \'transportPrimary\' function: problem with configuration ";
    }
    LOG(info) << "Successfully retrieve external \'transportPrimary\' frunction: " << param.transportPrimaryFileName;
  } else if (param.transportPrimary.compare("onnx") == 0) {
    try {
      auto classifier = std::make_shared<OnnxTrackTransport>(param);
      mTransportTrack = [classifier](const std::vector<TParticle>& particles, const std::vector<double>& motherPdgs,
                                     double eventX, double eventY, double eventZ, std::vector<float>& scores) {
        classifier->score(particles, motherPdgs, eventX, eventY, eventZ, scores);
      };
      mOnnxThreshold = param.transportPrimaryOnnxThreshold;
      mOnnxApplySigmoid = param.transportPrimaryOnnxApplySigmoid;
      mOnnxInvert = param.transportPrimaryInvert;
      mOnnxSecondaries = param.transportPrimaryOnnxSecondaries;
      mOnnxShadow = param.transportPrimaryOnnxShadow;
      mOnnxProtectOptical = param.transportPrimaryOnnxProtectOpticalPhotons;
      mOnnxProtectSecondaries = param.transportPrimaryOnnxProtectSecondaries;
      mOnnxCones = makeCones(param.transportPrimaryOnnxProtectCones);
      if (!param.transportPrimaryOnnxThresholdTable.empty()) {
        mOnnxThresholds = o2::data::detail::ThresholdTable(param.transportPrimaryOnnxThresholdTable);
        LOG(info) << "Track rejection thresholds per particle type and momentum from " << param.transportPrimaryOnnxThresholdTable;
      }
      if (!mOnnxCones.empty()) {
        LOG(info) << "Tracks flying towards " << mOnnxCones.size() << " protected planes (" << param.transportPrimaryOnnxProtectCones
                  << ") are never rejected";
      }
      // ONNX runs at PreTrack, where geometry and the birth state are available,
      // also in parallel simulation. Secondaries require an explicit opt-in.
      transportPrimary = [](const TParticle&, const std::vector<TParticle>&) { return true; };
      LOG(info) << "Successfully configured ONNX track transport model "
                << (param.transportPrimaryOnnxModelFile.empty() ? param.transportPrimaryOnnxCCDBPath : param.transportPrimaryOnnxModelFile)
                << "; score secondaries=" << param.transportPrimaryOnnxSecondaries
                << "; shadow (keep all)=" << param.transportPrimaryOnnxShadow;
    } catch (const std::exception& error) {
      LOG(fatal) << "Failed to configure ONNX track transport pruning: " << error.what();
    }
  } else {
    LOG(fatal) << "unsupported \'trasportPrimary\' mode: " << param.transportPrimary;
  }

  if (param.transportPrimaryInvert && param.transportPrimary != "onnx") {
    mTransportPrimary = [transportPrimary](const TParticle& p, const std::vector<TParticle>& particles) { return !transportPrimary(p, particles); };
  } else {
    mTransportPrimary = transportPrimary;
  }
}

Stack::Stack(const Stack& rhs)
  : FairGenericStack(rhs),
    mStack(),
    mParticles(),
    mTrackIDtoParticlesEntry(rhs.mTrackIDtoParticlesEntry.size(), -1),
    mTracks(nullptr),
    mIndexMap(),
    mIndexOfCurrentTrack(-1),
    mIndexOfCurrentPrimary(-1),
    mNumberOfPrimaryParticles(0),
    mNumberOfEntriesInParticles(0),
    mNumberOfEntriesInTracks(0),
    mNumberOfPrimariesforTracking(0),
    mNumberOfPrimariesPopped(0),
    mStoreMothers(rhs.mStoreMothers),
    mStoreSecondaries(rhs.mStoreSecondaries),
    mPruneKinematics(rhs.mPruneKinematics),
    mMinHits(rhs.mMinHits),
    mEnergyCut(rhs.mEnergyCut),
    mCleanupThreshold(rhs.mCleanupThreshold),
    mIsG4Like(rhs.mIsG4Like),
    mIsExternalMode(rhs.mIsExternalMode),
    mDoTrackSeeding(rhs.mDoTrackSeeding),
    mTransportPrimary(rhs.mTransportPrimary),
    mTransportTrack(rhs.mTransportTrack),
    mTrackRefs(new std::vector<o2::TrackReference>)
{
  LOG(debug) << "copy constructor called";
  mTracks = new std::vector<MCTrack>();
  mOnnxThreshold = rhs.mOnnxThreshold;
  mOnnxApplySigmoid = rhs.mOnnxApplySigmoid;
  mOnnxInvert = rhs.mOnnxInvert;
  mOnnxSecondaries = rhs.mOnnxSecondaries;
  mOnnxShadow = rhs.mOnnxShadow;
  mOnnxProtectOptical = rhs.mOnnxProtectOptical;
  mOnnxProtectSecondaries = rhs.mOnnxProtectSecondaries;
  mOnnxCones = rhs.mOnnxCones;
  mOnnxThresholds = rhs.mOnnxThresholds;
}

Stack::~Stack()
{
  if (mTransportTrack && (mScoredRoots + mScoredSecondaries) > 0) {
    if (mNumberOfEntriesInParticles > mNumberOfPrimaryParticles) {
      mTracksCreated += mNumberOfEntriesInParticles - mNumberOfPrimaryParticles;
    }
    LOG(info) << "ONNX track scoring: " << mTracksCreated << " secondaries created, " << mScoredRoots << " roots and "
              << mScoredSecondaries << " secondaries scored in " << mScoreBatches << " model evaluations, "
              << mProtectedSkipped << " protected tracks not scored, rejected " << mRejectedRoots << " roots and "
              << mRejectedSecondaries << " secondaries";
  }
  if (mTracks) {
    delete mTracks;
  }
}

Stack& Stack::operator=(const Stack& rhs)
{
  LOG(fatal) << "operator= called";
  // check assignment to self
  if (this == &rhs) {
    return *this;
  }

  // base class assignment
  FairGenericStack::operator=(rhs);
  mTracks = new std::vector<MCTrack>(rhs.mTracks->size());
  mIndexOfCurrentTrack = -1;
  mIndexOfCurrentPrimary = -1;
  mNumberOfPrimaryParticles = 0;
  mNumberOfEntriesInParticles = 0;
  mNumberOfEntriesInTracks = 0;
  mNumberOfPrimariesforTracking = 0;
  mNumberOfPrimariesPopped = 0;
  mStoreMothers = rhs.mStoreMothers;
  mStoreSecondaries = rhs.mStoreSecondaries;
  mMinHits = rhs.mMinHits;
  mEnergyCut = rhs.mEnergyCut;
  mIsG4Like = rhs.mIsG4Like;
  mTransportPrimary = rhs.mTransportPrimary;
  mTransportTrack = rhs.mTransportTrack;
  mOnnxThreshold = rhs.mOnnxThreshold;
  mOnnxApplySigmoid = rhs.mOnnxApplySigmoid;
  mOnnxInvert = rhs.mOnnxInvert;
  mOnnxSecondaries = rhs.mOnnxSecondaries;
  mOnnxShadow = rhs.mOnnxShadow;
  mOnnxProtectOptical = rhs.mOnnxProtectOptical;
  mOnnxProtectSecondaries = rhs.mOnnxProtectSecondaries;
  mOnnxCones = rhs.mOnnxCones;
  mOnnxThresholds = rhs.mOnnxThresholds;

  return *this;
}

void Stack::PushTrack(Int_t toBeDone, Int_t parentId, Int_t pdgCode, Double_t px, Double_t py, Double_t pz, Double_t e,
                      Double_t vx, Double_t vy, Double_t vz, Double_t time, Double_t polx, Double_t poly, Double_t polz,
                      TMCProcess proc, Int_t& ntr, Double_t weight, Int_t is)
{
  PushTrack(toBeDone, parentId, pdgCode, px, py, pz, e, vx, vy, vz, time, polx, poly, polz, proc, ntr, weight, is, -1);
}

void Stack::PushTrack(Int_t toBeDone, Int_t parentId, Int_t pdgCode, Double_t px, Double_t py, Double_t pz, Double_t e,
                      Double_t vx, Double_t vy, Double_t vz, Double_t time, Double_t polx, Double_t poly, Double_t polz,
                      TMCProcess proc, Int_t& ntr, Double_t weight, Int_t is, Int_t secondparentId)
{
  PushTrack(toBeDone, parentId, pdgCode, px, py, pz, e, vx, vy, vz, time, polx, poly, polz, proc, ntr, weight, is, secondparentId, -1, -1, proc);
}

void Stack::PushTrack(Int_t toBeDone, Int_t parentId, Int_t pdgCode, Double_t px, Double_t py, Double_t pz, Double_t e,
                      Double_t vx, Double_t vy, Double_t vz, Double_t time, Double_t polx, Double_t poly, Double_t polz,
                      TMCProcess proc, Int_t& ntr, Double_t weight, Int_t is, Int_t secondparentId, Int_t daughter1Id, Int_t daughter2Id,
                      TMCProcess proc2)
{
  //  printf("Pushing %s toBeDone %5d parentId %5d pdgCode %5d is %5d entries %5d \n",
  //   proc == kPPrimary ? "Primary:   " : "Secondary: ",
  //   toBeDone, parentId, pdgCode, is, mNumberOfEntriesInParticles);

  //
  // This method is called
  //
  // - during serial   simulation directly from the event generator
  // - during parallel simulation to fill the stack of the primary generator device
  // - in all cases to push a secondary particle
  //
  //
  // Create new TParticle and add it to the TParticle array

  Int_t trackId = mNumberOfEntriesInParticles;
  // Set track variable
  ntr = trackId;
  //  Int_t daughter1Id = -1;
  //  Int_t daughter2Id = -1;
  Int_t iStatus = (proc == kPPrimary) ? is : trackId;
  TParticle p = makeParticle(pdgCode, iStatus, parentId, secondparentId, daughter1Id, daughter2Id, px, py, pz, e, vx, vy, vz, time);
  p.SetPolarisation(polx, poly, polz);
  p.SetWeight(weight);
  p.SetUniqueID(proc);                                           // using the unique ID to transfer process ID
  p.SetBit(ParticleStatus::kPrimary, proc == kPPrimary ? 1 : 0); // set primary bit
  p.SetBit(ParticleStatus::kToBeDone, toBeDone == 1 ? 1 : 0);    // set to be done bit
  mNumberOfEntriesInParticles++;

  insertInVector(mTrackIDtoParticlesEntry, trackId, (int)(mParticles.size()));

  handleTransportPrimary(p); // handle selective transport of primary particles

  // Push particle on the stack if toBeDone is set
  if (p.TestBit(ParticleStatus::kPrimary)) {
    // This is a particle from the primary particle generator
    //
    // SetBit is used to pass information about the primary particle to the stack during transport.
    // Sime particles have already decayed or are partons from a shower. They are needed for the
    // event history in the stack, but not for transport.
    //

    // primary particles might have been pushed with a second creation process
    // in case we pushed a secondary track of a previous simulation to be continued.
    // We save therefore in the UniqueID the correct process
    // while the particle will still be treated as a primary given its bit settings
    p.SetUniqueID(proc2);

    mIndexMap[trackId] = trackId;
    p.SetBit(ParticleStatus::kKeep, 1);
    if (p.TestBit(ParticleStatus::kToBeDone)) {
      mNumberOfPrimariesforTracking++;
    }
    mNumberOfPrimaryParticles++;
    mPrimaryParticles.push_back(p);
    mTracks->emplace_back(p);
    if (o2::sim::StackParam::Instance().recordDetectorContributions) {
      mTracks->back().initializeDetectorContributions();
    }
  } else {
    mParticles.emplace_back(p);
    if (o2::sim::StackParam::Instance().recordDetectorContributions) {
      mParticles.back().initializeDetectorContributions();
    }
    mCurrentParticle0 = p;
    if (mTransportTrack && mOnnxSecondaries) {
      // Queue the birth state; a protected track is never scored (outside of shadow mode), so it is not queued.
      if (mOnnxShadow || (o2::data::detail::trackTransportProtection(pdgCode, false, mOnnxProtectOptical, mOnnxProtectSecondaries) == 0 &&
                          !mOnnxCones.protects(vx, vy, vz, px, py, pz))) {
        mPendingScores.push_back({trackId, parentId, pdgCode, px, py, pz, e, vx, vy, vz, time});
      }
    }
  }
  mStack.push(p);
}

void Stack::handleTransportPrimary(TParticle& p)
{
  // this function tests whether we really want to transport
  // this particle and sets the relevant bits accordingly

  if (!p.TestBit(ParticleStatus::kToBeDone) || !p.TestBit(ParticleStatus::kPrimary)) {
    return;
  }

  if (!mTransportPrimary(p, mPrimaryParticles)) {
    p.SetBit(ParticleStatus::kToBeDone, 0);
    p.SetBit(ParticleStatus::kInhibited, 1);
  }
}

double Stack::getPrimaryMotherPdg(int trackID) const
{
  const auto& particle = mPrimaryParticles.at(trackID);
  // Parallel workers receive context from the full event. Serial transport keeps
  // the complete primary array, so a local lookup is correct only in that case.
  return mPrimaryMotherPdgs.empty() ? o2::data::detail::trackTransportPrimaryMotherPdg(particle, mPrimaryParticles) : mPrimaryMotherPdgs.at(trackID);
}

void Stack::setTrackRules(const std::string& cones, o2::data::detail::ThresholdTable thresholds)
{
  mOnnxCones = makeCones(cones);
  mOnnxThresholds = std::move(thresholds);
}

void Stack::setTrackScorer(TrackScoreFcn scorer, double threshold, bool scoreSecondaries, bool shadow, bool protectOptical, bool protectSecondaries)
{
  mTransportTrack = std::move(scorer);
  mOnnxThreshold = threshold;
  mOnnxSecondaries = scoreSecondaries;
  mOnnxShadow = shadow;
  mOnnxProtectOptical = protectOptical;
  mOnnxProtectSecondaries = protectSecondaries;
}

o2::MCTrack* Stack::trackForScoring(int trackId)
{
  // Read ancestry from the indexed MCTrack, never mCurrentParticle0: Geant4
  // owns its secondary queue and that cache can describe a different sibling.
  if (trackId < 0) {
    return nullptr;
  }
  if (trackId < static_cast<int>(mPrimaryParticles.size())) {
    return trackId < static_cast<int>(mTracks->size()) ? &(*mTracks)[trackId] : nullptr;
  }
  if (trackId < static_cast<int>(mTrackIDtoParticlesEntry.size())) {
    const int entry = mTrackIDtoParticlesEntry[trackId];
    if (entry >= 0 && entry < static_cast<int>(mParticles.size())) {
      return &mParticles[entry];
    }
  }
  return nullptr;
}

double Stack::motherPdgForScoring(int parentId)
{
  if (parentId < 0) {
    return 0.;
  }
  const auto* mother = trackForScoring(parentId);
  return mother ? mother->GetPdgCode() : std::numeric_limits<double>::quiet_NaN();
}

void Stack::scorePendingTracks(double eventX, double eventY, double eventZ)
{
  // Every secondary that was created since the last evaluation and still has no score is scored now, in one model call.
  std::vector<TParticle> particles;
  std::vector<double> motherPdgs;
  std::vector<MCTrack*> tracks;
  particles.reserve(mPendingScores.size());
  motherPdgs.reserve(mPendingScores.size());
  tracks.reserve(mPendingScores.size());
  for (const auto& pending : mPendingScores) {
    auto* track = trackForScoring(pending.trackId);
    if (!track || track->getTransportModelScore() != -1.f) {
      continue;
    }
    particles.push_back(makeParticle(pending.pdg, pending.trackId, pending.parentId, -1, -1, -1, pending.px, pending.py,
                                     pending.pz, pending.e, pending.vx, pending.vy, pending.vz, pending.t));
    motherPdgs.push_back(motherPdgForScoring(pending.parentId));
    tracks.push_back(track);
  }
  mPendingScores.clear();
  if (particles.empty()) {
    return;
  }
  std::vector<float> scores;
  mTransportTrack(particles, motherPdgs, eventX, eventY, eventZ, scores);
  ++mScoreBatches;
  mScoredSecondaries += particles.size();
  for (size_t i = 0; i < tracks.size(); ++i) {
    // Shadow scores are saved on the MCTrack itself, surviving secondary reordering
    // and parallel event merging. Full transport supplies the truth afterwards.
    tracks[i]->setTransportModelScore(scores[i], mOnnxShadow);
  }
}

bool Stack::transportTrack(const TParticle& particle, double eventX, double eventY, double eventZ)
{
  if (!mTransportTrack) {
    return true;
  }
  const int id = mIndexOfCurrentTrack;
  const bool isRoot = id >= 0 && id < static_cast<int>(mPrimaryParticles.size());
  if (!isRoot && !mOnnxSecondaries) {
    return true;
  }
  auto* current = trackForScoring(id);
  if (!current) {
    return true;
  }
  // Protected tracks can never be rejected: decide that before paying for a score. Shadow mode scores them anyway,
  // its scores are the truth tables of the threshold scans.
  const uint8_t protection = o2::data::detail::trackTransportProtection(
                               particle.GetPdgCode(), isRoot, mOnnxProtectOptical, mOnnxProtectSecondaries) |
                             (mOnnxCones.protects(particle.Vx(), particle.Vy(), particle.Vz(), particle.Px(), particle.Py(), particle.Pz()) ? 4 : 0);
  current->setTransportModelProtection(protection);
  if (protection != 0 && !mOnnxShadow) {
    ++mProtectedSkipped;
    return true;
  }
  if (current->getTransportModelScore() == -1.f) {
    // Not scored together with its siblings yet: score the whole queue of created secondaries now.
    scorePendingTracks(eventX, eventY, eventZ);
  }
  if (current->getTransportModelScore() == -1.f) {
    // A root, or a track that was not queued: score it alone from the engine's birth state.
    const std::vector<TParticle> particles{particle};
    const std::vector<double> motherPdgs{isRoot ? getPrimaryMotherPdg(id) : motherPdgForScoring(current->getMotherTrackId())};
    std::vector<float> scores;
    mTransportTrack(particles, motherPdgs, eventX, eventY, eventZ, scores);
    ++mScoreBatches;
    ++(isRoot ? mScoredRoots : mScoredSecondaries);
    current->setTransportModelScore(scores[0], mOnnxShadow);
  } else if (isRoot) {
    ++mScoredRoots;
  }
  const float score = current->getTransportModelScore();
  const double threshold = mOnnxThresholds.empty() ? mOnnxThreshold
                                                   : mOnnxThresholds.lookup(particle.GetPdgCode(), particle.Px(), particle.Py(), particle.Pz(), mOnnxThreshold);
  if (mOnnxShadow ||
      o2::data::detail::transportFromOnnxScore(score, threshold, mOnnxApplySigmoid, mOnnxInvert)) {
    return true;
  }
  ++(isRoot ? mRejectedRoots : mRejectedSecondaries);
  // Keep bookkeeping and ancestry, but mark the birth track as inhibited.
  // Do not alter the primary completion count: its PreTrack/FinishPrimary
  // lifecycle has already started and will still be completed by the engine.
  auto inhibit = [](TParticle& p) {
    p.SetBit(ParticleStatus::kToBeDone, 0);
    p.SetBit(ParticleStatus::kInhibited, 1);
  };
  inhibit(mCurrentParticle);
  if (id >= 0 && id < static_cast<int>(mPrimaryParticles.size())) {
    inhibit(mPrimaryParticles[id]);
    (*mTracks)[id].setToBeDone(false);
    (*mTracks)[id].setInhibited(true);
  } else if (id >= 0 && id < static_cast<int>(mTrackIDtoParticlesEntry.size())) {
    const int entry = mTrackIDtoParticlesEntry[id];
    if (entry >= 0 && entry < static_cast<int>(mParticles.size())) {
      mParticles[entry].setToBeDone(false);
      mParticles[entry].setInhibited(true);
    }
  }
  return false;
}

void Stack::PushTrack(int toBeDone, TParticle& p)
{
  //  printf("stack -> Pushing Primary toBeDone %5d %5d parentId %5d pdgCode %5d is %5d entries %5d \n", toBeDone, p.TestBit(ParticleStatus::kToBeDone), p.GetFirstMother(), p.GetPdgCode(), p.GetStatusCode(),  mNumberOfEntriesInParticles);

  // This method is called
  //
  // - during parallel simulation to push primary particles (called by the stack itself)
  if (p.TestBit(ParticleStatus::kPrimary)) {
    // one to one mapping for primaries
    mIndexMap[mNumberOfPrimaryParticles] = mNumberOfPrimaryParticles;
    mNumberOfPrimaryParticles++;
    mPrimaryParticles.push_back(p);
    // Push particle on the stack
    if (p.TestBit(ParticleStatus::kToBeDone)) {
      mNumberOfPrimariesforTracking++;
    }
    mStack.push(p);
    mTracks->emplace_back(p);
    if (o2::sim::StackParam::Instance().recordDetectorContributions) {
      mTracks->back().initializeDetectorContributions();
    }
  }
}

/// Set the current track number
/// Declared in TVirtualMCStack
/// \param iTrack track number
void Stack::SetCurrentTrack(Int_t iTrack)
{
  mIndexOfCurrentTrack = iTrack;
  if (iTrack < mPrimaryParticles.size()) {
    auto& p = mPrimaryParticles[iTrack];
    mCurrentParticle = p;
    mIndexOfCurrentPrimary = iTrack;
  } else {
    mCurrentParticle = mCurrentParticle0;
  }
}

// calculates a hash based on particle properties
// hash may serve as seed for this track
ULong_t Stack::getHash(TParticle const& p)
{
  auto asLong = [](double x) {
    return (ULong_t) * (reinterpret_cast<ULong_t*>(&x));
  };

  ULong_t hash;
  o2::MCTrackT<double> track(p);

  hash = asLong(track.GetStartVertexCoordinatesX());
  hash ^= asLong(track.GetStartVertexCoordinatesY());
  hash ^= asLong(track.GetStartVertexCoordinatesZ());
  hash ^= asLong(track.GetStartVertexCoordinatesT());
  hash ^= asLong(track.GetStartVertexMomentumX());
  hash ^= asLong(track.GetStartVertexMomentumY());
  hash ^= asLong(track.GetStartVertexMomentumZ());
  hash += (ULong_t)track.GetPdgCode();
  return hash;
}

TParticle* Stack::PopNextTrack(Int_t& iTrack)
{

  // This functions is mainly used by Geant3?
  Int_t nprod = (int)(mParticles.size());

  // If end of stack: Return empty pointer
  if (mStack.empty()) {
    iTrack = -1;
    return nullptr;
  }
  Bool_t found = kFALSE;

  TParticle* nextParticle = nullptr;
  while (!found && !mStack.empty()) {
    // get next particle from stack
    mCurrentParticle = mStack.top();
    // remove particle from the top
    mStack.pop();
    // test if primary to be transported
    if (mCurrentParticle.TestBit(ParticleStatus::kToBeDone)) {
      if (mCurrentParticle.TestBit(ParticleStatus::kPrimary)) {
        // particle is primary and needs to be tracked -> indicates that previous particle finished
        mNumberOfPrimariesPopped++;
        mIndexOfCurrentPrimary = mStack.size();
        mIndexOfCurrentTrack = mIndexOfCurrentPrimary;
      } else {
        mIndexOfCurrentTrack = mCurrentParticle.GetStatusCode();
      }
      iTrack = mIndexOfCurrentTrack;
      if (mDoTrackSeeding) {
        auto hash = getHash(mCurrentParticle);
        // LOG(info) << "SEEDING NEW TRACK USING HASH" << hash;
        // init seed per track
        o2::base::simRandom()->SetSeed(hash);
        o2::base::VMCSeederService::instance().setSeed();
        // NOTE: THE BETTER PLACE WOULD BE IN PRETRACK HOOK BUT THIS DOES NOT SEEM TO WORK
        // WORKS ONLY WITH G3 SINCE G4 DOES NOT CALL THIS FUNCTION
      } // .trackSeed ?
      nextParticle = &mCurrentParticle;
      found = kTRUE;
    } else {
      iTrack = -1;
      nextParticle = nullptr;
    }
  } // while
  return nextParticle;
}

TParticle* Stack::PopPrimaryForTracking(Int_t iPrim)
{
  // This function is used by Geant4 to setup their own internal stack
  //  printf("PopPrimary for tracking %5d %5d \n", iPrim, mNumberOfPrimaryParticles);
  // Remark: Contrary to what the interface name is suggesting
  // this is not a pop operation (but rather a get)

  // Test for index
  if (iPrim < 0 || iPrim >= mNumberOfPrimaryParticles) {
    LOG(fatal) << "Stack::PopPrimaryForTracking: Stack: Primary index out of range! " << iPrim << " ";
    return nullptr;
  }
  // Return the iPrim-th TParticle from the fParticle array. This should be
  // a primary.
  auto particle = &mPrimaryParticles[iPrim];
  if (particle->TestBit(ParticleStatus::kToBeDone)) {
    return particle;
  } else {
    return nullptr;
  }
}

void Stack::updateEventStats()
{
  if (mMCEventStats) {
    mMCEventStats->setNHits(mHitCounter);
    mMCEventStats->setNTransportedTracks(mNumberOfEntriesInParticles);
    mMCEventStats->setNKeptTracks(mTracks->size());
  }
  if (mTransportTrack && (mScoredRoots + mScoredSecondaries) > 0) {
    // Running totals of this worker: the last line of its log holds the sums over all its events (the destructor does not run).
    LOG(info) << "ONNX track scoring so far: " << mScoredRoots << " roots and " << mScoredSecondaries << " secondaries scored in "
              << mScoreBatches << " model evaluations, " << mProtectedSkipped << " protected not scored, rejected " << mRejectedRoots
              << " roots and " << mRejectedSecondaries << " secondaries";
  }
}

void Stack::FillTrackArray()
{
  /// This interface is not implemented since we are filtering/filling the output array
  /// after each primary ... just give a summary message
  LOG(info) << "Stack: " << mTracks->size() << " out of " << mNumberOfEntriesInParticles << " stored \n";
}

void Stack::FinishPrimary()
{
  // Here transport of a primary and all its secondaries is finished
  // we can do some cleanup of the memory structures
  mPrimariesDone++;
  LOG(debug) << "Finish primary hook " << mPrimariesDone;
  // preserve particles and theire ancestors that produced hits

  auto selected = selectTracks();

  // loop over current particle buffer
  // - build index map indicesKept
  // - update mother index information
  int indexOld = 0;
  int indexNew = 0;
  int indexoffset = mTracks->size();
  int neglected = 0;
  std::vector<int> indicesKept((int)(mParticles.size()));
  std::vector<MCTrack> tmpTracks;
  Int_t ic = 0;

  // mTrackIDtoParticlesEntry
  // trackID to mTrack -> index in mParticles
  //
  // indicesKept
  // index in mParticles -> index in mTrack - highWaterMark
  //
  // mReorderIndices
  // old (mTrack-highWaterMark) -> new (mTrack-highWaterMark)
  //

  for (auto& particle : mParticles) {
    if (particle.getStore() || !mPruneKinematics) {
      // map the global track index to the new persistent index
      auto imother = particle.getMotherTrackId();
      // here mother is relative to the mParticles array
      if (imother >= 0) {
        // daughter of a secondary: obtain index from lookup table
        imother = indicesKept[imother];
        particle.SetMotherTrackId(imother);
      }
      // at this point we have the correct mother index in mParticles or
      // a negative one which is a pointer to a primary
      tmpTracks.emplace_back(particle);
      indicesKept[indexOld] = indexNew;
      indexNew++;
    } else {
      indicesKept[indexOld] = -1;
      neglected++;
    }
    indexOld++;
    mTracksDone++;
  }
  Int_t ntr = (int)(tmpTracks.size());
  std::vector<int> reOrderedIndices(ntr);
  std::vector<int> invreOrderedIndices(ntr);
  for (Int_t i = 0; i < ntr; i++) {
    invreOrderedIndices[i] = i;
    reOrderedIndices[i] = i;
  }

  if (mIsG4Like) {
    ReorderKine(tmpTracks, reOrderedIndices);
    for (Int_t i = 0; i < ntr; i++) {
      Int_t index = reOrderedIndices[i];
      invreOrderedIndices[index] = i;
    }
  }
  for (Int_t i = 0; i < ntr; i++) {
    Int_t index = reOrderedIndices[i];
    auto& particle = tmpTracks[index];
    Int_t imo = particle.getMotherTrackId();
    Int_t imo0 = imo;
    if (imo >= 0) {
      imo = invreOrderedIndices[imo];
    }
    imo += indexoffset;
    particle.SetMotherTrackId(imo);
    mTracks->emplace_back(particle);
    auto& mother = mTracks->at(imo);
    if (mother.getFirstDaughterTrackId() == -1) {
      mother.SetFirstDaughterTrackId((int)(mTracks->size()) - 1);
    }
    mother.SetLastDaughterTrackId((int)(mTracks->size()) - 1);
  }

  //
  // Update index map
  //
  Int_t imax = mNumberOfEntriesInParticles;
  Int_t imin = imax - mParticles.size();
  for (Int_t idTrack = imin; idTrack < imax; idTrack++) {
    Int_t index1 = mTrackIDtoParticlesEntry[idTrack];
    Int_t index2 = indicesKept[index1];
    if (index2 == -1) {
      continue;
    }
    Int_t index3 = (mIsG4Like) ? invreOrderedIndices[index2] : index2;
    mIndexMap[idTrack] = index3 + indexoffset;
  }

  // we can now clear the particles buffer!
  reOrderedIndices.clear();
  invreOrderedIndices.clear();
  mParticles.clear();
  tmpTracks.clear();
  mTransportedIDs.clear();
  mTrackIDtoParticlesEntry.clear();
  mIndexOfPrimaries.clear();
}

void Stack::UpdateTrackIndex(TRefArray* detList)
{
  // we can avoid any updating in case no tracks have been filtered out
  // check this like this
  if (mIndexMap.size() == 0) {
    LOG(info) << "No TrackIndex update necessary\n";
    return;
  }

  // we are getting the detectorlist from FairRoot as TRefArray
  // at each call, but this list never changes so we cache it here
  // as the right type to avoid repeated dynamic casts
  if (mActiveDetectors.size() == 0) {
    if (detList == nullptr) {
      LOG(fatal) << "No detList passed to Stack";
    }
    auto iter = detList->MakeIterator();
    while (auto det = iter->Next()) {
      auto o2det = dynamic_cast<o2::base::Detector*>(det);
      if (o2det) {
        mActiveDetectors.emplace_back(o2det);
      } else {
        LOG(info) << "Found nonconforming detector " << det->GetName();
      }
    }
  }

  LOG(debug) << "Stack::UpdateTrackIndex: Stack: Updating track indices...";
  Int_t nColl = 0;

  // update track references
  // use some caching since repeated trackIDs
  for (auto& ref : *mTrackRefs) {
    const auto id = ref.getTrackID();
    auto iter = mIndexMap.find(id);
    if (iter == mIndexMap.end()) {
      LOG(info) << "Invalid trackref ... needs to be rmoved \n";
      ref.setTrackID(-1);
    } else {
      ref.setTrackID(iter->second);
    }
  }

  // sort trackrefs according to new track index
  // then according to track length
  std::sort(mTrackRefs->begin(), mTrackRefs->end(), [](const o2::TrackReference& a, const o2::TrackReference& b) {
    if (a.getTrackID() == b.getTrackID()) {
      return a.getLength() < b.getLength();
    }
    return a.getTrackID() < b.getTrackID();
  });

  for (auto det : mActiveDetectors) {
    // update the track indices by delegating to specialized detector functions
    det->updateHitTrackIndices(mIndexMap);
  } // List of active detectors

  LOG(debug) << "Stack::UpdateTrackIndex: ...stack and " << nColl << " collections updated.";
}

void Stack::Reset()
{

  if (mNumberOfEntriesInParticles > mNumberOfPrimaryParticles) {
    mTracksCreated += mNumberOfEntriesInParticles - mNumberOfPrimaryParticles;
  }
  mIndexOfCurrentTrack = -1;
  mNumberOfPrimaryParticles = mNumberOfEntriesInParticles = mNumberOfEntriesInTracks = 0;
  while (!mStack.empty()) {
    mStack.pop();
  }
  mParticles.clear();
  mPendingScores.clear();
  mTracks->clear();
  if (!mIsExternalMode && (mPrimariesDone != mNumberOfPrimariesforTracking)) {
    LOG(fatal) << "Inconsistency in primary particles treated " << mPrimariesDone << " vs expected "
               << mNumberOfPrimariesforTracking << "\n(This points to a flaw in the stack logic)";
  }
  mPrimariesDone = 0;
  mNumberOfPrimariesforTracking = 0;
  mNumberOfPrimariesPopped = 0;
  mPrimaryParticles.clear();
  mPrimaryMotherPdgs.clear();
  mTrackRefs->clear();
  mTrackIDtoParticlesEntry.clear();
  mIndexMap.clear();
  mHitCounter = 0;
}

void Stack::Register()
{
  FairRootManager::Instance()->RegisterAny("MCTrack", mTracks, kTRUE);
  FairRootManager::Instance()->RegisterAny("TrackRefs", mTrackRefs, kTRUE);
}

void Stack::Print(Int_t iVerbose) const
{
  cout << "-I- Stack: Number of primaries        = " << mNumberOfPrimaryParticles << endl;
  cout << "              Total number of particles  = " << mNumberOfEntriesInParticles << endl;
  cout << "              Number of tracks in output = " << mNumberOfEntriesInTracks << endl;
  if (iVerbose) {
    for (auto& track : *mTracks) {
      track.Print();
    }
  }
}

void Stack::Print(Option_t* option) const
{
  Int_t verbose = 0;
  if (option) {
    verbose = 1;
  }
  Print(verbose);
}

void Stack::addDetectorContribution(int iDet)
{
  const auto& hitBits = o2::base::Detector::getDetId2HitBitIndex();
  const int bit = iDet >= 0 && iDet < static_cast<int>(hitBits.size()) ? hitBits[iDet] : -1;
  if (bit < 0 || bit >= MCTrack::NHITBITS || mIndexOfCurrentTrack < 0) {
    if (!o2::sim::StackParam::Instance().recordDetectorContributions) {
      return; // no contribution truth requested; a stack without registered detectors has no hit bits to account on
    }
    throw std::runtime_error("Invalid detector/current track for contribution accounting");
  }
  if (mIndexOfCurrentTrack < mNumberOfPrimaryParticles) {
    mTracks->at(mIndexOfCurrentTrack).setDetectorContribution(bit);
  } else {
    const int entry = mTrackIDtoParticlesEntry.at(mIndexOfCurrentTrack);
    mParticles.at(entry).setDetectorContribution(bit);
  }
}

void Stack::addHit(int iDet)
{
  addDetectorContribution(iDet);
  // translate detector ID to bit id
  const auto bitID = o2::base::Detector::getDetId2HitBitIndex()[iDet];

  if (mIndexOfCurrentTrack < mNumberOfPrimaryParticles) {
    auto& part = mTracks->at(mIndexOfCurrentTrack);
    part.setHit(bitID);

  } else {
    Int_t iTrack = mTrackIDtoParticlesEntry[mIndexOfCurrentTrack];
    auto& part = mParticles[iTrack];
    part.setHit(bitID);
  }
  mCurrentParticle.SetBit(ParticleStatus::kHasHits, 1);
  mHitCounter++;
}
void Stack::addHitFromPrimary(int iDet, int iPrimary)
{
  // primaries are the first entries of mTracks, in the same order as mPrimaryParticles
  if (iPrimary < 0 || iPrimary >= mNumberOfPrimaryParticles) {
    LOG(error) << "Stack::addHitFromPrimary: invalid primary index " << iPrimary << " (" << mNumberOfPrimaryParticles << " primaries)";
    return;
  }
  const auto bitID = o2::base::Detector::getDetId2HitBitIndex()[iDet];
  mTracks->at(iPrimary).setHit(bitID);
  mHitCounter++;
}
void Stack::modifiesHit(int iDet)
{
  // Preserve detector-resolved truth alongside the upstream aggregate flag.
  addDetectorContribution(iDet);
  // flag only; hit mask, kHasHits and hit counter stay untouched
  if (mIndexOfCurrentTrack < mNumberOfPrimaryParticles) {
    mTracks->at(mIndexOfCurrentTrack).setContributesToAHit();
  } else {
    Int_t iTrack = mTrackIDtoParticlesEntry[mIndexOfCurrentTrack];
    mParticles[iTrack].setContributesToAHit();
  }
}
void Stack::addHit(int iDet, Int_t iTrack)
{
  mHitCounter++;
  auto& part = mParticles[iTrack];
  // fetch the bit encoding for hits
  const auto bitID = o2::base::Detector::getDetId2HitBitIndex()[iDet];
  part.setHit(bitID);
  part.setDetectorContribution(bitID);
  mCurrentParticle.SetBit(ParticleStatus::kHasHits, 1);
}

Int_t Stack::GetCurrentParentTrackNumber() const
{
  TParticle* currentPart = GetCurrentTrack();
  if (currentPart) {
    return currentPart->GetFirstMother();
  } else {
    return -1;
  }
}

bool Stack::selectTracks()
{
  bool tracksdiscarded = false;
  // Check particles in the fParticle array
  int prim = -1; // counter how many primaries seen (mainly to constrain search in motherindex remapping)
  LOG(debug) << "Stack: Entering track selection on " << mParticles.size() << " tracks";
  for (auto& thisPart : mParticles) {
    Bool_t store = kTRUE;
    // Get track parameters
    Bool_t isPrimary = (thisPart.getProcess() == 0);
    Int_t iMother = thisPart.getMotherTrackId();
    auto& mother = mParticles[iMother];
    Bool_t motherIsPrimary = (iMother < mNumberOfPrimaryParticles);

    if (isPrimary) {
      prim++;
      // for primaries we are done quickly
      // in fact the primary has already been stored
      // so this should not happen
      store = kTRUE;
    } else {
      // for other particles we potentially need to correct the mother indices
      if (!motherIsPrimary) {
        // the mapping is from the index in the stack to the index in mParticles
        thisPart.SetMotherTrackId(mTrackIDtoParticlesEntry[iMother]);
      } else {
        // for a secondary which is a direct decendant of a primary use a negative index which will be restored later
        thisPart.SetMotherTrackId(iMother - (int)(mTracks->size()));
      }
      // no secondaries; also done
      if (!mStoreSecondaries) {
        store = kFALSE;
        tracksdiscarded = true;
      } else {
        // Calculate number of hits created by this track
        // Note: we only distinguish between no hit and more than 0 hits
        int nHits = thisPart.hasHits();
        // Check for cuts (store primaries in any case)
        if (nHits < mMinHits) {
          store = kFALSE;
          tracksdiscarded = true;
        }
        // only if we have non-trival energy cut
        if (mEnergyCut > 0.) {
          Double_t energy = thisPart.GetEnergy();
          Double_t mass = thisPart.GetMass();
          Double_t eKin = energy - mass;
          if (eKin < mEnergyCut) {
            store = kFALSE;
            tracksdiscarded = true;
          }
        }
        if (keepPhysics(thisPart)) {
          store = kTRUE;
          tracksdiscarded = false;
        }
      }
    }

    store = store || thisPart.getStore();
    thisPart.setStore(store);
  }

  // If flag is set, flag recursively mothers of selected tracks
  //
  if (mStoreMothers) {
    for (auto& particle : mParticles) {
      if (particle.getStore()) {
        Int_t iMother = particle.getMotherTrackId();
        while (iMother >= 0) {
          auto& mother = mParticles[iMother];
          mother.setStore(true);
          iMother = mother.getMotherTrackId();
        } // while mother
      }   // store ?
    }     // particle loop
  }

  return !tracksdiscarded;
}

bool Stack::isPrimary(const MCTrack& part)
{
  /** check if primary **/
  if (part.getProcess() == kPPrimary || part.getMotherTrackId() < 0) {
    return true;
  }
  /** not primary **/
  return false;
}

bool Stack::isFromPrimaryDecayChain(const MCTrack& part)
{
  /** check if the particle is from the
      decay chain of a primary particle **/

  /** check if from decay **/
  if (part.getProcess() != kPDecay) {
    return false;
  }
  /** check if mother is primary **/
  auto imother = part.getMotherTrackId();
  auto mother = mParticles[imother];
  if (isPrimary(mother)) {
    return true;
  }
  /** else check if mother is from primary decay **/
  return isFromPrimaryDecayChain(mother);
}

bool Stack::isFromPrimaryPairProduction(const MCTrack& part)
{
  /** check if the particle is from
      pair production from a particle
      belonging to the primary decay chain **/

  /** check if from pair production **/
  if (part.getProcess() != kPPair) {
    return false;
  }
  /** check if mother is primary **/
  auto imother = part.getMotherTrackId();
  auto mother = mParticles[imother];
  if (isPrimary(mother)) {
    return true;
  }
  /** else check if mother is from primary decay **/
  return isFromPrimaryDecayChain(mother);
}

bool Stack::keepPhysics(const MCTrack& part)
{
  //
  // Some particles have to kept on the stack for reasons motivated
  // by physics analysis. Decision is put here.
  //

  if (isPrimary(part)) {
    return true;
  }
  if (isFromPrimaryDecayChain(part)) {
    return true;
  }
  if (isFromPrimaryPairProduction(part)) {
    return true;
  }

  return false;
}

TClonesArray* Stack::GetListOfParticles()
{
  LOG(fatal) << "Stack::GetListOfParticles interface not implemented\n";
  return nullptr;
}

bool Stack::isTrackDaughterOf(int trackid, int parentid) const
{
  // a daughter trackid should be larger than parentid
  if (trackid < parentid) {
    return false;
  }

  if (trackid == parentid) {
    return true;
  }

  auto mother = getMotherTrackId(trackid);
  while (mother != -1) {
    if (mother == parentid) {
      return true;
    }
    mother = getMotherTrackId(mother);
  }
  return false;
}

void Stack::fillParentIDs(std::vector<int>& parentids) const
{
  parentids.clear();
  int mother = mIndexOfCurrentTrack;
  do {
    if (mother != -1) {
      parentids.push_back(mother);
    }
    mother = getMotherTrackId(mother);
  } while (mother != -1);
}

void Stack::ReorderKine(std::vector<MCTrack>& particles, std::vector<int>& reOrderedIndices)
{
  //
  // Particles are ordered in a way that descendants of a particle appear next to each other.
  // This has the advantage that their position in the stack can be identified by two number,
  // for example the index of the first and last descentant.
  // The result of the ordering is returned via the look-up table reOrderedIndices
  //

  Int_t ntr = (int)(particles.size());
  std::vector<bool> done(ntr, false);

  int indexoffset = mTracks->size();
  Int_t index = 0;
  Int_t imoOld = 0;
  for (Int_t i = 0; i < ntr; i++) {
    reOrderedIndices[i] = i;
  }

  for (Int_t i = -1; i < ntr; i++) {
    if (i != -1) {
      // secondaries
      if (!done[i]) {
        reOrderedIndices[index] = i;
        index++;
        done[i] = true;
      }
      imoOld = i;
    } else {
      // current primary
      imoOld = mIndexOfCurrentPrimary - indexoffset;
    }
    for (Int_t j = i + 1; j < ntr; j++) {
      if (!done[j]) {
        if ((particles[j]).getMotherTrackId() == imoOld) {
          reOrderedIndices[index] = j;
          index++;
          done[j] = true;
        } // child found
      }   // done
    }     // j
  }       // i
}

FairGenericStack* Stack::CloneStack() const { return new o2::data::Stack(*this); }

ClassImp(o2::data::Stack);

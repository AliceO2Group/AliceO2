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

/// \file TrackSelectionModel.cxx

#include "GenericTracking/Tracking/TrackSelectionModel.h"

#include "GenericTracking/Base/ParseNumber.h"
#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceTrackSelectionModel.h"
#include "GenericTracking/Tracking/StageOutput.h"

#include "ML/OrtInterface.h"

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_session_options_config_keys.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <format>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace o2::gtrk
{

namespace
{

/// OrtModel asks for a file's path; a session from memory does not read it.
constexpr const char* kNoPath = "from memory";

/// A dimension the model leaves open, as ONNX Runtime gives it.
constexpr std::int64_t kAnySize = -1;

/// \a model's session from \a onnx. ONNX Runtime's first session of a process
/// turns the flushing of denormals off for the calling thread and those it starts
/// after, which O2's GPU libraries had turned on for all: the thread's mode is
/// kept, or this process would round otherwise than the ones without a model.
void startSession(o2::ml::OrtModel& model, std::span<const char> onnx)
{
  class KeptMode
  {
   public:
    KeptMode() { std::fegetenv(&mMode); }
    ~KeptMode() { std::fesetenv(&mMode); }
    KeptMode(const KeptMode&) = delete;
    KeptMode& operator=(const KeptMode&) = delete;
    KeptMode(KeptMode&&) = delete;
    KeptMode& operator=(KeptMode&&) = delete;

   private:
    std::fenv_t mMode{};
  };
  const KeptMode kept;
  model.initSessionFromBuffer(onnx.data(), onnx.size());
}

/// Throws unless \a model, \a name, takes \a nInputs floats per record and gives one, for
/// any number of records.
void requireShape(o2::ml::OrtModel& model, std::uint32_t nInputs, std::string_view name = "track selection")
{
  const auto takes = [](const std::vector<std::vector<std::int64_t>>& nodes, std::int64_t width) { return nodes.size() == 1U && nodes[0].size() == 2U && nodes[0][0] == kAnySize && nodes[0][1] == width; };
  const auto floats = [](const Ort::TypeInfo& type) { return type.GetTensorTypeAndShapeInfo().GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
  if (!takes(model.getNumInputNodes(), std::int64_t{nInputs}) || !takes(model.getNumOutputNodes(), 1) || !floats(model.getSession()->GetInputTypeInfo(0)) || !floats(model.getSession()->GetOutputTypeInfo(0))) {
    throw std::runtime_error(std::format("the {} model: not one input of {} floats per record and one output of one, for any number of records", name, nInputs));
  }
}

/// What \a model's file holds under \a key in its metadata; empty where it does
/// not.
std::string metadataOf(o2::ml::OrtModel& model, const char* key)
{
  const Ort::AllocatorWithDefaultOptions allocator;
  const auto value = model.getSession()->GetModelMetadata().LookupCustomMetadataMapAllocated(key, allocator);
  return value ? std::string{value.get()} : std::string{};
}

class OnnxTrackSelectionModel final : public TrackSelectionModel
{
 public:
  OnnxTrackSelectionModel(std::span<const char> onnx, std::uint32_t nInputs, std::string_view name = "track selection")
  {
    // One thread per call: the caller spreads the records over its own threads.
    mModel.init({{"model-path", kNoPath}, {"device-type", "CPU"}, {"intra-op-num-threads", "1"}, {"inter-op-num-threads", "1"}, {"enable-optimizations", "99"}, {"logging-level", "2"}});
    startSession(mModel, onnx);
    requireShape(mModel, nInputs, name);
    const Ort::AllocatorWithDefaultOptions allocator;
    mInput = mModel.getSession()->GetInputNameAllocated(0, allocator).get();
    mOutput = mModel.getSession()->GetOutputNameAllocated(0, allocator).get();
  }

  [[nodiscard]] std::string metadata(const char* key) const { return metadataOf(mModel, key); }

  void score(std::vector<float>& inputs, std::span<float> scores) const final
  {
    const auto records = static_cast<std::int64_t>(scores.size());
    const std::array<std::int64_t, 2> inputShape{records, static_cast<std::int64_t>(inputs.size() / scores.size())};
    const std::array<std::int64_t, 2> scoreShape{records, 1};
    // The session writes into the scores, and throws where the model gives
    // another number of them.
    const auto input = Ort::Value::CreateTensor<float>(*mModel.getMemoryInfo(), inputs.data(), inputs.size(), inputShape.data(), inputShape.size());
    auto output = Ort::Value::CreateTensor<float>(*mModel.getMemoryInfo(), scores.data(), scores.size(), scoreShape.data(), scoreShape.size());
    const char* const inputName = mInput.c_str();
    const char* const outputName = mOutput.c_str();
    mModel.getSession()->Run(Ort::RunOptions{nullptr}, &inputName, &input, 1U, &outputName, &output, 1U);
  }

 private:
  // A run changes nothing in the session, but OrtModel gives it to no const.
  mutable o2::ml::OrtModel mModel;
  std::string mInput;
  std::string mOutput;
};

class CUDATrackSelectionModel final : public DeviceTrackSelectionModel
{
 public:
  CUDATrackSelectionModel(std::span<const char> onnx, std::uint32_t nInputs, std::int32_t device, std::string_view name = "track selection") : mNInputs(nInputs)
  {
    mModel.init({{"model-path", kNoPath}, {"device-type", "CUDA"}, {"enable-optimizations", "99"}, {"logging-level", "2"}});
    // TF32 keeps ten bits of the products' mantissa: without it the scores
    // are the host's but for rounding. The memory grows by what is asked for.
    Ort::CUDAProviderOptions cuda;
    cuda.Update({{"device_id", std::to_string(device)}, {"use_tf32", "0"}, {"arena_extend_strategy", "kSameAsRequested"}});
    auto& session = *mModel.getSessionOptions();
    // Every node runs on the card: no pool of host threads per session.
    session.SetIntraOpNumThreads(1);
    session.AppendExecutionProvider_CUDA_V2(*cuda);
    // A node left to the host would copy its tensors there and back.
    session.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    *mModel.getMemoryInfo() = Ort::MemoryInfo("Cuda", OrtAllocatorType::OrtDeviceAllocator, device, OrtMemType::OrtMemTypeDefault);
    startSession(mModel, onnx);
    requireShape(mModel, nInputs, name);
    // The first batch loads the libraries' kernels and allocates the session's
    // tensors; every later one is of the same size and takes the same memory.
    mAllocator = std::make_unique<Ort::Allocator>(*mModel.getSession(), *mModel.getMemoryInfo());
    mInputs = std::make_unique<Ort::MemoryAllocation>(mAllocator->GetAllocation(std::size_t{kBatch} * nInputs * sizeof(float)));
    mScores = std::make_unique<Ort::MemoryAllocation>(mAllocator->GetAllocation(std::size_t{kBatch} * sizeof(float)));
    mModel.inference<float, float>(static_cast<float*>(mInputs->get()), std::int64_t{kBatch}, static_cast<float*>(mScores->get()));
  }

  [[nodiscard]] std::string metadata(const char* key) { return metadataOf(mModel, key); }

  [[nodiscard]] StageStatus score(DeviceRuntime& runtime, DeviceArena& /*arena*/, DeviceStream& stream, float* inputs, std::uint32_t records, float* scores) final
  {
    // The session runs on a stream of its own, and has finished when a call
    // returns.
    stream.synchronize();
    const std::uint32_t whole = records - records % kBatch;
    for (std::uint32_t first = 0; first < whole; first += kBatch) {
      mModel.inference<float, float>(inputs + std::size_t{first} * mNInputs, std::int64_t{kBatch}, scores + first);
    }
    if (const std::uint32_t rest = records - whole; rest != 0U) {
      runtime.copyOnDevice(mInputs->get(), inputs + std::size_t{whole} * mNInputs, std::size_t{rest} * mNInputs * sizeof(float), stream);
      stream.synchronize();
      mModel.inference<float, float>(static_cast<float*>(mInputs->get()), std::int64_t{kBatch}, static_cast<float*>(mScores->get()));
      runtime.copyOnDevice(scores + whole, mScores->get(), std::size_t{rest} * sizeof(float), stream);
    }
    return StageStatus::kComplete;
  }

 private:
  /// The records of every call of the session, the last batch filled up with
  /// whatever its buffer holds: calls of one size need no more memory than the
  /// first. The size trades that memory against the fixed cost of a call.
  static constexpr std::uint32_t kBatch = 1U << 15U;

  std::uint32_t mNInputs = 0U;
  o2::ml::OrtModel mModel;
  // A batch's inputs and scores in the session's memory: released before it.
  std::unique_ptr<Ort::Allocator> mAllocator;
  std::unique_ptr<Ort::MemoryAllocation> mInputs;
  std::unique_ptr<Ort::MemoryAllocation> mScores;
};

/// The judge's models of \a files (`loadClusterJudgeModels`), each one's
/// \a make(onnx, nInputs, name).
template <typename Models, typename Make>
std::shared_ptr<const Models> judgeModels(const ClusterJudgeFiles& files, std::uint32_t nClusterInputs, std::uint32_t nTrackInputs, bool inactiveLayers, const Make& make)
{
  std::string set;
  const auto load = [&](ClusterJudgeRole which, std::uint32_t nInputs) {
    const auto& onnx = files[static_cast<std::size_t>(which)];
    const auto role = clusterJudgeRoleName(which);
    const auto name = std::format("cluster judge's {}", role);
    if (onnx.empty()) {
      throw std::runtime_error(std::format("no {} model", name));
    }
    try {
      auto model = make(onnx, nInputs, name);
      if (const auto found = model->metadata("role"); found != role) {
        throw std::runtime_error(std::format(R"(the {} model: its file says role "{}")", name, found));
      }
      const auto own = model->metadata("set");
      if (own.empty() || (!set.empty() && own != set)) {
        throw std::runtime_error(std::format(R"(the {} model: trained in the set "{}", the others in "{}")", name, own, set));
      }
      set = own;
      const auto text = model->metadata("cut");
      const auto cut = parseNumber<float>(text);
      if (!cut || !(*cut > 0.F) || !(*cut < 1.F)) {
        throw std::runtime_error(std::format(R"(the {} model: the cut "{}" in its file is not between 0 and 1)", name, text));
      }
      return decltype(Models::clusters){.model = std::move(model), .cut = *cut};
    } catch (const Ort::Exception& failed) {
      throw std::runtime_error(std::format("the {} model: {}", name, failed.what()));
    }
  };
  Models models{.clusters = load(ClusterJudgeRole::kClusters, nClusterInputs), .tracks = load(ClusterJudgeRole::kTracks, nTrackInputs), .inactiveRows = {}};
  if (inactiveLayers) {
    models.inactiveRows = load(ClusterJudgeRole::kInactiveRows, nClusterInputs);
  }
  return std::make_shared<const Models>(std::move(models));
}

} // namespace

std::shared_ptr<const TrackSelectionModel> loadTrackSelectionModel(std::span<const char> onnx, std::uint32_t nInputs)
{
  try {
    return std::make_shared<const OnnxTrackSelectionModel>(onnx, nInputs);
  } catch (const Ort::Exception& error) {
    throw std::runtime_error(std::format("the track selection model: {}", error.what()));
  }
}

std::shared_ptr<const ClusterJudgeModels> loadClusterJudgeModels(const ClusterJudgeFiles& files, std::uint32_t nClusterInputs, std::uint32_t nTrackInputs, bool inactiveLayers)
{
  return judgeModels<ClusterJudgeModels>(files, nClusterInputs, nTrackInputs, inactiveLayers, [](std::span<const char> onnx, std::uint32_t nInputs, std::string_view name) { return std::make_shared<const OnnxTrackSelectionModel>(onnx, nInputs, name); });
}

std::unique_ptr<DeviceTrackSelectionModel> loadDeviceTrackSelectionModel(std::span<const char> onnx, std::uint32_t nInputs, std::string_view backend, std::int32_t device)
{
  if (backend != "CUDA") {
    throw std::runtime_error(std::format("the track selection model (GTRKReco<DET>.mlTrackSelectionModel) runs on the host and on CUDA, not on {}", backend));
  }
  try {
    return std::make_unique<CUDATrackSelectionModel>(onnx, nInputs, device);
  } catch (const Ort::Exception& error) {
    throw std::runtime_error(std::format("the track selection model on CUDA: {}", error.what()));
  }
}

std::shared_ptr<const DeviceClusterJudgeModels> loadDeviceClusterJudgeModels(const ClusterJudgeFiles& files, std::uint32_t nClusterInputs, std::uint32_t nTrackInputs, bool inactiveLayers, std::string_view backend, std::int32_t device)
{
  if (backend != "CUDA") {
    throw std::runtime_error(std::format("the cluster judge (GTRKReco<DET>.mlClusterJudge) runs on the host and on CUDA, not on {}", backend));
  }
  return judgeModels<DeviceClusterJudgeModels>(files, nClusterInputs, nTrackInputs, inactiveLayers, [&](std::span<const char> onnx, std::uint32_t nInputs, std::string_view name) { return std::make_shared<CUDATrackSelectionModel>(onnx, nInputs, device, name); });
}

} // namespace o2::gtrk

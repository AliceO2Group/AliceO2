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

/// \file     sofie_gpu_inference.cxx
/// \author   Christian Sonnabend <christian.sonnabend@cern.ch>
/// \brief    A test for inferencing an ONNX model with SOFIE on a GPU (CUDA or HIP), compared with ONNXRuntime on the CPU
///           The GPU runtime library is loaded dynamically, such that the test does not depend on a CUDA / HIP compiler.

#include <SOFIE/RGPUModel.hxx>
#include <SOFIE/RModelParser_ONNX.hxx>
#ifdef SOFIE_TEST_WITH_ORT
#include <onnxruntime_cxx_api.h>
#endif

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

struct Arguments {
  std::string modelPath;
  std::string backend;      // cuda | hip
  std::string architecture; // sm_80, gfx908, ...
  std::string compiler;     // nvcc / hipcc, empty: found in PATH by SOFIE
  int deviceId = 0;
  size_t batch = 64;
  size_t expectedInputElements = 0;
  size_t expectedOutputElements = 0;
  double tolerance = 1.e-3; // absolute and relative
};

std::string toLower(std::string value)
{
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

void usage(const char* argv0)
{
  std::cerr << "usage: " << argv0
            << " --model MODEL.onnx --backend cuda|hip --architecture ARCH [--compiler PATH] [--device-id N]"
               " [--batch N] [--expected-input-elements N] [--expected-output-elements N] [--tolerance X]\n";
}

Arguments parseArguments(int argc, char** argv)
{
  Arguments args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto needValue = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value for ") + name);
      }
      return argv[++i];
    };
    if (arg == "--model") {
      args.modelPath = needValue("--model");
    } else if (arg == "--backend") {
      args.backend = toLower(needValue("--backend"));
    } else if (arg == "--architecture") {
      args.architecture = needValue("--architecture");
    } else if (arg == "--compiler") {
      args.compiler = needValue("--compiler");
    } else if (arg == "--device-id") {
      args.deviceId = std::stoi(needValue("--device-id"));
    } else if (arg == "--batch") {
      args.batch = std::stoull(needValue("--batch"));
    } else if (arg == "--expected-input-elements") {
      args.expectedInputElements = std::stoull(needValue("--expected-input-elements"));
    } else if (arg == "--expected-output-elements") {
      args.expectedOutputElements = std::stoull(needValue("--expected-output-elements"));
    } else if (arg == "--tolerance") {
      args.tolerance = std::stod(needValue("--tolerance"));
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  if (args.modelPath.empty()) {
    throw std::runtime_error("--model is required");
  }
  if (args.backend != "cuda" && args.backend != "hip") {
    throw std::runtime_error("--backend must be one of: cuda, hip");
  }
  if (args.architecture.empty()) {
    throw std::runtime_error("--architecture is required (e.g. sm_80 or gfx908)");
  }
  if (args.batch == 0) {
    throw std::runtime_error("--batch must be positive");
  }
  return args;
}

// Minimal access to the GPU runtime (identical signatures for CUDA and HIP, only the prefix differs)
class GPURuntime
{
 public:
  explicit GPURuntime(const std::string& backend) : mPrefix(backend)
  {
    const std::vector<std::string> libraries = backend == "hip" ? std::vector<std::string>{"libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.7"}
                                                                : std::vector<std::string>{"libcudart.so", "libcudart.so.13", "libcudart.so.12"};
    for (const auto& library : libraries) {
      mHandle = dlopen(library.c_str(), RTLD_NOW | RTLD_GLOBAL);
      if (mHandle) {
        break;
      }
    }
    if (!mHandle) {
      throw std::runtime_error("Could not load the " + backend + " runtime library (" + libraries.front() + "), is it in LD_LIBRARY_PATH?");
    }
    mSetDevice = load<int (*)(int)>("SetDevice");
    mMalloc = load<int (*)(void**, size_t)>("Malloc");
    mFree = load<int (*)(void*)>("Free");
    mMemcpy = load<int (*)(void*, const void*, size_t, int)>("Memcpy");
    mStreamCreate = load<int (*)(void**)>("StreamCreate");
    mStreamSynchronize = load<int (*)(void*)>("StreamSynchronize");
    mStreamDestroy = load<int (*)(void*)>("StreamDestroy");
    mGetDeviceCount = load<int (*)(int*)>("GetDeviceCount");
  }
  ~GPURuntime()
  {
    if (mHandle) {
      dlclose(mHandle);
    }
  }
  GPURuntime(const GPURuntime&) = delete;
  GPURuntime& operator=(const GPURuntime&) = delete;

  int deviceCount() const
  {
    int n = 0;
    check(mGetDeviceCount(&n), "GetDeviceCount");
    return n;
  }
  void setDevice(int device) const { check(mSetDevice(device), "SetDevice"); }
  void* malloc(size_t bytes) const
  {
    void* ptr = nullptr;
    check(mMalloc(&ptr, bytes), "Malloc");
    return ptr;
  }
  void free(void* ptr) const { mFree(ptr); }
  void toDevice(void* dst, const void* src, size_t bytes) const { check(mMemcpy(dst, src, bytes, 1), "Memcpy (host to device)"); }
  void toHost(void* dst, const void* src, size_t bytes) const { check(mMemcpy(dst, src, bytes, 2), "Memcpy (device to host)"); }
  void* createStream() const
  {
    void* stream = nullptr;
    check(mStreamCreate(&stream), "StreamCreate");
    return stream;
  }
  void synchronize(void* stream) const { check(mStreamSynchronize(stream), "StreamSynchronize"); }
  void destroyStream(void* stream) const { mStreamDestroy(stream); }

 private:
  template <class F>
  F load(const char* name) const
  {
    void* symbol = dlsym(mHandle, (mPrefix + name).c_str());
    if (!symbol) {
      throw std::runtime_error("Missing symbol " + mPrefix + name + " in the GPU runtime library");
    }
    return reinterpret_cast<F>(symbol);
  }
  void check(int error, const char* what) const
  {
    if (error != 0) {
      throw std::runtime_error(std::string("GPU runtime error ") + std::to_string(error) + " in " + mPrefix + what);
    }
  }

  std::string mPrefix;
  void* mHandle = nullptr;
  int (*mSetDevice)(int) = nullptr;
  int (*mMalloc)(void**, size_t) = nullptr;
  int (*mFree)(void*) = nullptr;
  int (*mMemcpy)(void*, const void*, size_t, int) = nullptr;
  int (*mStreamCreate)(void**) = nullptr;
  int (*mStreamSynchronize)(void*) = nullptr;
  int (*mStreamDestroy)(void*) = nullptr;
  int (*mGetDeviceCount)(int*) = nullptr;
};

// RAII device buffer
class DeviceBuffer
{
 public:
  DeviceBuffer(const GPURuntime& runtime, size_t bytes) : mRuntime(runtime), mPtr(runtime.malloc(std::max<size_t>(bytes, 1))) {}
  ~DeviceBuffer() { mRuntime.free(mPtr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void* get() const { return mPtr; }

 private:
  const GPURuntime& mRuntime;
  void* mPtr;
};

#ifdef SOFIE_TEST_WITH_ORT
// Reference: ONNXRuntime on the CPU, one row at a time (the model batch dimension is not necessarily dynamic)
std::vector<float> referenceOutput(const std::string& modelPath, const std::vector<float>& input, size_t batch, size_t inputSize, size_t outputSize)
{
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "sofie-gpu-inference-reference");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  Ort::Session session(env, modelPath.c_str(), options);
  Ort::AllocatorWithDefaultOptions allocator;
  Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  if (session.GetInputCount() != 1) {
    throw std::runtime_error("the reference comparison supports models with exactly one input");
  }
  auto inputName = session.GetInputNameAllocated(0, allocator);
  std::vector<std::string> outputNames;
  std::vector<const char*> outputNamePointers;
  for (size_t i = 0; i < session.GetOutputCount(); ++i) {
    outputNames.emplace_back(session.GetOutputNameAllocated(i, allocator).get());
  }
  for (const auto& name : outputNames) {
    outputNamePointers.push_back(name.c_str());
  }
  const char* inputNamePointer = inputName.get();
  const int64_t shape[2] = {1, static_cast<int64_t>(inputSize)};
  std::vector<float> reference;
  reference.reserve(batch * outputSize);
  for (size_t row = 0; row < batch; ++row) {
    std::vector<float> rowData(input.begin() + row * inputSize, input.begin() + (row + 1) * inputSize);
    Ort::Value value = Ort::Value::CreateTensor<float>(memoryInfo, rowData.data(), rowData.size(), shape, 2);
    auto outputs = session.Run(Ort::RunOptions{nullptr}, &inputNamePointer, &value, 1, outputNamePointers.data(), outputNamePointers.size());
    for (auto& output : outputs) {
      const float* data = output.GetTensorData<float>();
      reference.insert(reference.end(), data, data + output.GetTensorTypeAndShapeInfo().GetElementCount());
    }
  }
  if (reference.size() != batch * outputSize) {
    throw std::runtime_error("ONNXRuntime reference has " + std::to_string(reference.size() / batch) + " outputs per row, SOFIE has " + std::to_string(outputSize));
  }
  return reference;
}
#endif

} // namespace

int main(int argc, char** argv)
{
  try {
    const auto args = parseArguments(argc, argv);
    using Model = SOFIE::RGPUModel;

    GPURuntime runtime(args.backend);
    if (runtime.deviceCount() <= args.deviceId) {
      throw std::runtime_error("GPU device " + std::to_string(args.deviceId) + " is not available (" + std::to_string(runtime.deviceCount()) + " devices found)");
    }
    runtime.setDevice(args.deviceId);

    SOFIE::RModelParser_ONNX parser;
    Model model(parser.Parse(args.modelPath));
    if (model.GetPrecision() != Model::Precision::Float32) {
      throw std::runtime_error("this test only supports FP32 models");
    }
    const size_t inputSize = model.InputSize();
    const size_t outputSize = model.OutputSize();
    std::cout << "model " << args.modelPath << " input_elements=" << inputSize << " output_elements=" << outputSize << "\n";
    if (args.expectedInputElements != 0 && inputSize != args.expectedInputElements) {
      throw std::runtime_error("model input element count is " + std::to_string(inputSize) + ", expected " + std::to_string(args.expectedInputElements));
    }
    if (args.expectedOutputElements != 0 && outputSize != args.expectedOutputElements) {
      throw std::runtime_error("model output element count is " + std::to_string(outputSize) + ", expected " + std::to_string(args.expectedOutputElements));
    }

    // Compile the model for the target GPU (runtime compilation with nvcc / hipcc)
    model.Compile({args.backend == "hip" ? Model::Backend::HIP : Model::Backend::CUDA, args.compiler, args.architecture});
    std::cout << "compilation for " << args.backend << " / " << args.architecture << " succeeded\n";

    void* stream = runtime.createStream();
    {
      const size_t maxBatch = std::max<size_t>(args.batch, 256);
      auto session = model.CreateSession(stream, args.deviceId, maxBatch);
      std::unique_ptr<DeviceBuffer> workspace;
      if (session->WorkspaceSize()) {
        workspace = std::make_unique<DeviceBuffer>(runtime, session->WorkspaceSize() + Model::WorkspaceAlignment());
        const size_t address = reinterpret_cast<size_t>(workspace->get());
        const size_t aligned = (address + Model::WorkspaceAlignment() - 1) / Model::WorkspaceAlignment() * Model::WorkspaceAlignment();
        session->SetWorkspace(reinterpret_cast<void*>(aligned), session->WorkspaceSize());
      }

      // Deterministic input, different for every row
      std::vector<float> input(args.batch * inputSize);
      for (size_t row = 0; row < args.batch; ++row) {
        for (size_t j = 0; j < inputSize; ++j) {
          input[row * inputSize + j] = (static_cast<int>((row * 7 + j) % 23) - 11) * 0.03125f;
        }
      }
      DeviceBuffer deviceInput(runtime, input.size() * sizeof(float));
      DeviceBuffer deviceOutput(runtime, args.batch * outputSize * sizeof(float));
      runtime.toDevice(deviceInput.get(), input.data(), input.size() * sizeof(float));

      session->Infer(deviceInput.get(), deviceOutput.get(), args.batch);
      runtime.synchronize(stream);

      std::vector<float> output(args.batch * outputSize);
      runtime.toHost(output.data(), deviceOutput.get(), output.size() * sizeof(float));

      for (size_t i = 0; i < output.size(); ++i) {
        if (!std::isfinite(output[i])) {
          throw std::runtime_error("SOFIE output " + std::to_string(i) + " is not finite");
        }
      }
      bool constant = true;
      for (size_t i = 1; i < output.size() && constant; ++i) {
        constant = output[i] == output[0];
      }
      if (constant) {
        throw std::runtime_error("all SOFIE outputs are identical, the inference did not process the input");
      }

#ifdef SOFIE_TEST_WITH_ORT
      const auto reference = referenceOutput(args.modelPath, input, args.batch, inputSize, outputSize);
      double maxDifference = 0.;
      size_t worst = 0;
      for (size_t i = 0; i < output.size(); ++i) {
        const double difference = std::abs(static_cast<double>(output[i]) - reference[i]);
        if (difference > args.tolerance * (1. + std::abs(static_cast<double>(reference[i])))) {
          std::ostringstream message;
          message << "SOFIE (" << args.backend << ") and ONNXRuntime (CPU) differ at row " << i / outputSize << ", output " << i % outputSize
                  << ": " << output[i] << " vs " << reference[i] << " (tolerance " << args.tolerance << ")";
          throw std::runtime_error(message.str());
        }
        if (difference > maxDifference) {
          maxDifference = difference;
          worst = i;
        }
      }
      std::cout << "compared with ONNXRuntime CPU: max_abs_difference=" << maxDifference << " (row " << worst / outputSize << ", output " << worst % outputSize << ")\n";
#else
      std::cout << "built without ONNXRuntime, skipping the comparison with the CPU reference\n";
#endif
      std::cout << "backend=" << args.backend << " architecture=" << args.architecture << " batch=" << args.batch << " total_outputs=" << output.size() << "\n";
    }
    runtime.destroyStream(stream);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
  }
  usage(argv[0]);
  return 1;
}

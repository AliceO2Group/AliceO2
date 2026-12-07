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

/// \file GPUReconstructionOCL.cxx
/// \author David Rohr

#include "GPUReconstructionOCLIncludesHost.h"
#include "GPUDefParametersLoad.inc"
#include "GPUConstantMem.h"

#include <map>
#include <format>
#include <array>
#include <exception>
#include <span>
#include <string>
#include <type_traits>
#include <algorithm>
#include <memory>
#include <vector>

static_assert(std::is_convertible_v<cl_event, void*>, "OpenCL event type incompatible to deviceEvent");

#define GPUErrorReturn(...) \
  {                         \
    GPUError(__VA_ARGS__);  \
    return (1);             \
  }

#include "utils/qGetLdBinarySymbols.h"
QGET_LD_BINARY_SYMBOLS(GPUReconstructionOCLCode_src);
QGET_LD_BINARY_SYMBOLS(GPUReconstructionOCLFlags_base);
QGET_LD_BINARY_SYMBOLS(GPUReconstructionOCLFlags_math);
QGET_LD_BINARY_SYMBOLS(GPUReconstructionOCLFlags_no_fast_math);
#ifdef OPENCL_ENABLED_SPIRV
QGET_LD_BINARY_SYMBOLS(GPUReconstructionOCLCode_spirv);
#endif

GPUReconstruction* GPUReconstruction_Create_OCL(const GPUSettingsDeviceBackend& cfg) { return new GPUReconstructionOCL(cfg); }

GPUReconstructionOCL::GPUReconstructionOCL(const GPUSettingsDeviceBackend& cfg) : GPUReconstructionProcessing::KernelInterface<GPUReconstructionOCL, GPUReconstructionDeviceBase>(cfg, sizeof(GPUReconstructionDeviceBase))
{
  if (mMaster == nullptr) {
    mInternalsOwner = std::make_unique<GPUReconstructionOCLInternals>();
    mInternals = mInternalsOwner.get();
    *mParDevice = o2::gpu::internal::GPUDefParametersLoad();
  }
  mDeviceBackendSettings->deviceType = DeviceType::OCL;
}

GPUReconstructionOCL::~GPUReconstructionOCL()
{
  Exit(); // Make sure we destroy everything (in particular the ITS tracker) before we exit
}

static_assert(sizeof(cl_int) <= sizeof(int64_t) && CL_SUCCESS == 0);
int32_t GPUReconstructionOCL::GPUChkErrInternal(const int64_t retval, const char* file, int32_t line) const
{
  // Check for OPENCL Error and in the case of an error display the corresponding error string
  if (retval != CL_SUCCESS) {
    GPUError("OpenCL Error: %ld / %s (%s:%d)", retval, convertErrorToString(retval), file, line);
  }
  return retval != CL_SUCCESS;
}

namespace o2::gpu::internal
{
template <class T, class F, class... Args>
T clInfo(F func, Args... args) // Query an OpenCL info value, e.g. clInfo<cl_uint>(clGetDeviceInfo, device, CL_DEVICE_MAX_COMPUTE_UNITS), std::string for string values
{
  if constexpr (std::is_same_v<T, std::string>) {
    size_t size = 0;
    func(args..., 0, nullptr, &size);
    std::string retVal(size ? size - 1 : 0, '\0');
    if (size) {
      func(args..., size, retVal.data(), nullptr);
    }
    return retVal;
  } else {
    T retVal{};
    func(args..., sizeof(retVal), &retVal, nullptr);
    return retVal;
  }
}
} // namespace o2::gpu::internal

int32_t GPUReconstructionOCL::InitDevice_Runtime()
{
  // Propagate processing settings to PoCL runtime.
  // Won't affect other OpenCL runtimes.
  if (int nThreads = mProcessingSettings->nHostThreads; nThreads > 0) {
    auto nThreadsStr = std::to_string(nThreads);
    setenv("POCL_CPU_MAX_CU_COUNT", nThreadsStr.c_str(), 1);
  }

  if (GetProcessingSettings().rtc.enable && GetProcessingSettings().rtctech.runTest == 2) {
#ifdef OPENCL_ENABLED_SPIRV
    // TODO: Clean up mWarpSize initialization to be either 1 or 32 in OpenCL.
    mWarpSize = GetProcessingSettings().rtc.overrideWarpSize != -1 ? GetProcessingSettings().rtc.overrideWarpSize : GPUCA_WARP_SIZE;
    std::vector<char> spirv;
    try {
      genAndLoadRTC(spirv);
    } catch (const std::exception& e) {
      GPUErrorReturn("OpenCL RTC failed: %s", e.what());
    }
    exit(0);
#else
    GPUErrorReturn("OpenCL RTC requires SPIR-V support");
#endif
  }

  if (mMaster == nullptr) {
    cl_int ocl_error;
    cl_uint num_platforms;
    if (GPUChkErrI(clGetPlatformIDs(0, nullptr, &num_platforms))) {
      GPUErrorReturn("Error getting OpenCL Platform Count");
    }
    if (num_platforms == 0) {
      GPUErrorReturn("No OpenCL Platform found");
    }
    if (GetProcessingSettings().debugLevel >= 2) {
      GPUInfo("%d OpenCL Platforms found", num_platforms);
    }

    // Query platforms and devices
    std::vector<cl_platform_id> platforms(num_platforms);
    if (GPUChkErrI(clGetPlatformIDs(num_platforms, platforms.data(), nullptr))) {
      GPUErrorReturn("Error getting OpenCL Platforms");
    }

    std::string platform_profile, platform_version, platform_name, platform_vendor;
    float platform_version_f = 0;
    auto queryPlatform = [&](auto platform) {
      platform_profile = internal::clInfo<std::string>(clGetPlatformInfo, platform, CL_PLATFORM_PROFILE);
      platform_version = internal::clInfo<std::string>(clGetPlatformInfo, platform, CL_PLATFORM_VERSION);
      platform_name = internal::clInfo<std::string>(clGetPlatformInfo, platform, CL_PLATFORM_NAME);
      platform_vendor = internal::clInfo<std::string>(clGetPlatformInfo, platform, CL_PLATFORM_VENDOR);
      if (sscanf(platform_version.c_str(), "OpenCL %f", &platform_version_f) != 1) {
        platform_version_f = 0;
      }
    };

    std::vector<cl_device_id> devices;
    struct deviceInfo {
      std::string name, vendor, ilVersion, version, extensions;
      cl_device_type type;
      cl_uint freq, shaders, nbits;
      cl_bool endian, genericAddressSpace;
    };
    auto queryDevice = [](cl_device_id device) {
      return deviceInfo{.name = internal::clInfo<std::string>(clGetDeviceInfo, device, CL_DEVICE_NAME),
                        .vendor = internal::clInfo<std::string>(clGetDeviceInfo, device, CL_DEVICE_VENDOR),
                        .ilVersion = internal::clInfo<std::string>(clGetDeviceInfo, device, CL_DEVICE_IL_VERSION),
                        .version = internal::clInfo<std::string>(clGetDeviceInfo, device, CL_DEVICE_VERSION),
                        .extensions = internal::clInfo<std::string>(clGetDeviceInfo, device, CL_DEVICE_EXTENSIONS),
                        .type = internal::clInfo<cl_device_type>(clGetDeviceInfo, device, CL_DEVICE_TYPE),
                        .freq = internal::clInfo<cl_uint>(clGetDeviceInfo, device, CL_DEVICE_MAX_CLOCK_FREQUENCY),
                        .shaders = internal::clInfo<cl_uint>(clGetDeviceInfo, device, CL_DEVICE_MAX_COMPUTE_UNITS),
                        .nbits = internal::clInfo<cl_uint>(clGetDeviceInfo, device, CL_DEVICE_ADDRESS_BITS),
                        .endian = internal::clInfo<cl_bool>(clGetDeviceInfo, device, CL_DEVICE_ENDIAN_LITTLE),
                        .genericAddressSpace = internal::clInfo<cl_bool>(clGetDeviceInfo, device, CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT)};
    };
    deviceInfo dev;

    cl_uint deviceCount, bestDevice = (cl_uint)-1, bestPlatform = (cl_uint)-1;
    double bestDeviceSpeed = -1;
    for (uint32_t iPlatform = 0; iPlatform < num_platforms; iPlatform++) {
      if (GetProcessingSettings().backend.platformNum >= 0) {
        if (GetProcessingSettings().backend.platformNum >= (int32_t)num_platforms) {
          GPUErrorReturn("Invalid platform specified");
        }
        iPlatform = GetProcessingSettings().backend.platformNum;
      }
      std::string platformUsageInfo;
      bool platformCompatible = false;
      queryPlatform(platforms[iPlatform]);
      if (clGetDeviceIDs(platforms[iPlatform], CL_DEVICE_TYPE_ALL, 0, nullptr, &deviceCount) != CL_SUCCESS) {
        if (GetProcessingSettings().backend.platformNum >= 0) {
          GPUErrorReturn("No device in requested platform or error obtaining device count");
        }
        deviceCount = 0;
        platformUsageInfo += " - no devices";
      } else {
        if (platform_version_f >= 2.1f) {
          platformUsageInfo += " - OpenCL 2.2 capable";
          platformCompatible = true;
        }
      }

      if (GetProcessingSettings().backend.platformNum >= 0 || (GetProcessingSettings().debugLevel >= 2 && !GetProcessingSettings().debugSilent)) {
        GPUInfo("%s Platform %d: (%s %s) %s %s (Compatible: %s)%s", GetProcessingSettings().backend.platformNum >= 0 ? "Enforced" : "Available", iPlatform, platform_profile.c_str(), platform_version.c_str(), platform_vendor.c_str(), platform_name.c_str(), platformCompatible ? "yes" : "no", GetProcessingSettings().debugLevel >= 2 ? platformUsageInfo.c_str() : "");
      }

      if (platformCompatible || GetProcessingSettings().backend.platformNum >= 0 || (GetProcessingSettings().backend.platformNum == -2 && deviceCount)) {
        if (deviceCount > devices.size()) {
          devices.resize(deviceCount);
        }
        if (clGetDeviceIDs(platforms[iPlatform], CL_DEVICE_TYPE_ALL, deviceCount, devices.data(), nullptr) != CL_SUCCESS) {
          if (GetProcessingSettings().backend.platformNum >= 0) {
            GPUErrorReturn("Error getting OpenCL devices");
          }
          continue;
        }

        for (uint32_t i = 0; i < deviceCount; i++) {
          if (GetProcessingSettings().deviceNum >= 0) {
            if (GetProcessingSettings().deviceNum >= (signed)deviceCount) {
              if (GetProcessingSettings().backend.platformNum >= 0) {
                GPUErrorReturn("Requested device ID %d does not exist", GetProcessingSettings().deviceNum);
              }
              break;
            }
            i = GetProcessingSettings().deviceNum;
          }
          bool deviceOK = true;
          dev = queryDevice(devices[i]);
          std::string deviceFailure;
          if (GetProcessingSettings().gpuDeviceOnly && ((dev.type & CL_DEVICE_TYPE_CPU) || !(dev.type & CL_DEVICE_TYPE_GPU))) {
            deviceOK = false;
            deviceFailure += " - No GPU device";
          }
          if (dev.nbits / 8 != sizeof(void*)) {
            deviceOK = false;
            deviceFailure += " - No 64 bit device";
          }
          if (!dev.endian) {
            deviceOK = false;
            deviceFailure += " - No Little Endian Mode";
          }
          float deviceVersionF = 0;
          if (sscanf(dev.version.c_str(), "OpenCL %f", &deviceVersionF) == 1 && deviceVersionF >= 3.0f && !dev.genericAddressSpace) { // Optional since OpenCL 3.0, mandatory in 2.x
            deviceOK = false;
            deviceFailure += " - No generic address space";
          }
          if (!GetProcessingSettings().backend.compileFromSources) {
            size_t pos = 0;
            while ((pos = dev.ilVersion.find("SPIR-V", pos)) != std::string::npos) {
              float spirvVersion = 0;
              if (sscanf(dev.ilVersion.c_str() + pos, "SPIR-V_%f", &spirvVersion) == 1 && spirvVersion >= GPUCA_OCL_SPIRV_VERSION) {
                break;
              }
              pos += strlen("SPIR-V_0.0");
            }
            if (pos == std::string::npos) {
              deviceOK = false;
              deviceFailure += std::format(" - No SPIR-V {} ({})", GPUCA_OCL_SPIRV_VERSION, dev.ilVersion);
            }
          }

          double deviceSpeed = (double)dev.freq * (double)dev.shaders;
          if (GetProcessingSettings().debugLevel >= 2 && !GetProcessingSettings().debugSilent) {
            GPUInfo("  Device %s%2d: %s %s (Frequency %d, Shaders %d, %d bit) (Speed Value: %ld)%s %s", deviceOK ? " " : "[", i, dev.vendor.c_str(), dev.name.c_str(), (int32_t)dev.freq, (int32_t)dev.shaders, (int32_t)dev.nbits, (int64_t)deviceSpeed, deviceOK ? " " : " ]", deviceOK ? "" : deviceFailure.c_str());
          }
          if (!deviceOK) {
            if (GetProcessingSettings().deviceNum >= 0) {
              GPUInfo("Unsupported device requested on platform %d: (%d)", iPlatform, GetProcessingSettings().deviceNum);
              break;
            }
            continue;
          }
          if (deviceSpeed > bestDeviceSpeed) {
            bestDevice = i;
            bestPlatform = iPlatform;
            bestDeviceSpeed = deviceSpeed;
            mOclVersion = platform_version_f;
            mOclBackendType = platform_version.find("PoCL") != std::string::npos ? 1 : (platform_name == "rusticl" ? 2 : 0);
          }
          if (GetProcessingSettings().deviceNum >= 0) {
            break;
          }
        }
      }
      if (GetProcessingSettings().backend.platformNum >= 0) {
        break;
      }
    }

    if (bestDevice == (cl_uint)-1) {
      GPUErrorReturn("Did not find compatible OpenCL Platform / Device, aborting OPENCL Initialization");
    }
    mInternals->platform = platforms[bestPlatform];
    GPUChkErr(clGetDeviceIDs(mInternals->platform, CL_DEVICE_TYPE_ALL, devices.size(), devices.data(), nullptr));
    mInternals->device = devices[bestDevice];
    dev = queryDevice(mInternals->device);

    const cl_ulong deviceGlobalMem = internal::clInfo<cl_ulong>(clGetDeviceInfo, mInternals->device, CL_DEVICE_GLOBAL_MEM_SIZE);
    const cl_ulong deviceConstantBuffer = internal::clInfo<cl_ulong>(clGetDeviceInfo, mInternals->device, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE);
    const cl_ulong deviceLocalMem = internal::clInfo<cl_ulong>(clGetDeviceInfo, mInternals->device, CL_DEVICE_LOCAL_MEM_SIZE);
    const size_t deviceMaxWorkGroup = internal::clInfo<size_t>(clGetDeviceInfo, mInternals->device, CL_DEVICE_MAX_WORK_GROUP_SIZE);
    const auto deviceMaxWorkItems = internal::clInfo<std::array<size_t, 3>>(clGetDeviceInfo, mInternals->device, CL_DEVICE_MAX_WORK_ITEM_SIZES);
    const std::string deviceVersion = internal::clInfo<std::string>(clGetDeviceInfo, mInternals->device, CL_DEVICE_VERSION);
    int versionMajor = 0, versionMinor = 0;
    sscanf(deviceVersion.c_str(), "OpenCL %d.%d", &versionMajor, &versionMinor);
    if (GetProcessingSettings().debugLevel >= 2) {
      GPUInfo("Using OpenCL platform %d / device %d: %s %s with properties:", bestPlatform, bestDevice, dev.vendor.c_str(), dev.name.c_str());
      GPUInfo("\tVersion = %s", deviceVersion.c_str());
      GPUInfo("\tFrequency = %d", (int32_t)dev.freq);
      GPUInfo("\tShaders = %d", (int32_t)dev.shaders);
      GPUInfo("\tGLobalMemory = %ld", (int64_t)deviceGlobalMem);
      GPUInfo("\tContantMemoryBuffer = %ld", (int64_t)deviceConstantBuffer);
      GPUInfo("\tLocalMemory = %ld", (int64_t)deviceLocalMem);
      GPUInfo("\tmaxThreadsPerBlock = %ld", (int64_t)deviceMaxWorkGroup);
      GPUInfo("\tmaxThreadsDim = %ld %ld %ld", (int64_t)deviceMaxWorkItems[0], (int64_t)deviceMaxWorkItems[1], (int64_t)deviceMaxWorkItems[2]);
      GPUInfo(" ");
    }
#ifndef GPUCA_NO_CONSTANT_MEMORY
    if (gGPUConstantMemBufferSize > deviceConstantBuffer) {
      GPUErrorReturn("Insufficient constant memory available on GPU %d < %d!", (int32_t)deviceConstantBuffer, (int32_t)gGPUConstantMemBufferSize);
    }
#endif

    mDeviceName = dev.name.c_str();
    mDeviceName += " (OpenCL)";
    mMultiprocessorCount = dev.shaders;
    mWarpSize = 32;
    mMaxBackendThreads = std::max<int32_t>(mMaxBackendThreads, (dev.type & CL_DEVICE_TYPE_CPU) ? std::max<int32_t>(4 * mMultiprocessorCount, deviceMaxWorkGroup) : deviceMaxWorkGroup * mMultiprocessorCount); // CPU devices run few work-items at a time: limit per-thread scratch memory (TRD), but allow at least one work-group

    mInternals->context = clCreateContext(nullptr, 1, &mInternals->device, nullptr, nullptr, &ocl_error);
    if (GPUChkErrI(ocl_error)) {
      GPUErrorReturn("Could not create OPENCL Device Context!");
    }
    bool initDone = false;
    const auto releaseOnError = [&](void*) { // Releases the context and all objects in it on any error return below
      if (!initDone) {
        mInternals->release(mHostMemoryBase);
        mHostMemoryBase = nullptr;
      }
    };
    std::unique_ptr<void, decltype(releaseOnError)> releaseGuard(this, releaseOnError);

    if (GetOCLPrograms()) {
      return 1;
    }

    if (GetProcessingSettings().debugLevel >= 2) {
      GPUInfo("OpenCL program and kernels loaded successfully");
    }

    const bool deviceAddressExt = dev.extensions.find("cl_ext_buffer_device_address") != std::string::npos; // Guarantees a fixed device address of the buffer, which the processors store
    if (deviceAddressExt) {
      const cl_mem_properties props[] = {CL_MEM_DEVICE_PRIVATE_ADDRESS_EXT, CL_TRUE, 0};
      mInternals->mem_gpu = clCreateBufferWithProperties(mInternals->context, props, CL_MEM_READ_WRITE, mDeviceMemorySize, nullptr, &ocl_error);
    } else {
      GPUWarning("OpenCL device does not support cl_ext_buffer_device_address, persistent device buffer addresses are not guaranteed");
      mInternals->mem_gpu = clCreateBuffer(mInternals->context, CL_MEM_READ_WRITE, mDeviceMemorySize, nullptr, &ocl_error);
    }
    if (GPUChkErrI(ocl_error)) {
      GPUErrorReturn("OPENCL Memory Allocation Error");
    }

    mInternals->mem_constant = clCreateBuffer(mInternals->context, CL_MEM_READ_ONLY, gGPUConstantMemBufferSize, nullptr, &ocl_error);
    if (GPUChkErrI(ocl_error)) {
      GPUErrorReturn("OPENCL Constant Memory Allocation Error");
    }

    if (dev.type & CL_DEVICE_TYPE_CPU) {
      if (GetProcessingSettings().deviceTimers && GetProcessingSettings().debugLevel >= 2) {
        GPUInfo("Disabling device timers for CPU device");
      }
      mProcessingSettings->deviceTimers = 0;
    }
    for (int32_t i = 0; i < mNStreams; i++) {
#ifdef CL_VERSION_2_0
      cl_queue_properties prop = 0;
      if (versionMajor >= 2 && IsGPU() && GetProcessingSettings().deviceTimers) {
        prop |= CL_QUEUE_PROFILING_ENABLE;
      }
      mInternals->command_queue[i] = clCreateCommandQueueWithProperties(mInternals->context, mInternals->device, &prop, &ocl_error);
      if (GetProcessingSettings().deviceTimers && ocl_error == CL_INVALID_QUEUE_PROPERTIES) {
        GPUError("GPU device timers not supported by OpenCL platform, disabling");
        mProcessingSettings->deviceTimers = 0;
        prop = 0;
        mInternals->command_queue[i] = clCreateCommandQueueWithProperties(mInternals->context, mInternals->device, &prop, &ocl_error);
      }
#else
      mInternals->command_queue[i] = clCreateCommandQueue(mInternals->context, mInternals->device, 0, &ocl_error);
#endif
      if (GPUChkErrI(ocl_error)) {
        GPUErrorReturn("Error creating OpenCL command queue");
      }
    }
    if (GPUChkErrI(clEnqueueMigrateMemObjects(mInternals->command_queue[0], 1, &mInternals->mem_gpu, 0, 0, nullptr, nullptr))) {
      GPUErrorReturn("Error migrating buffer");
    }
    if (GPUChkErrI(clEnqueueMigrateMemObjects(mInternals->command_queue[0], 1, &mInternals->mem_constant, 0, 0, nullptr, nullptr))) {
      GPUErrorReturn("Error migrating buffer");
    }

    mInternals->mem_host = clCreateBuffer(mInternals->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, mHostMemorySize, nullptr, &ocl_error);
    if (GPUChkErrI(ocl_error)) {
      GPUErrorReturn("Error allocating pinned host memory");
    }

    const char* krnlGetPtr = "__kernel void krnlGetPtr(__global char* gpu_mem, __global char* constant_mem, __global size_t* host_mem) {if (get_global_id(0) == 0) {host_mem[0] = (size_t) gpu_mem; host_mem[1] = (size_t) constant_mem;}}";
    cl_program program = clCreateProgramWithSource(mInternals->context, 1, (const char**)&krnlGetPtr, nullptr, &ocl_error);
    if (GPUChkErrI(ocl_error)) {
      GPUErrorReturn("Error creating program object");
    }
    ocl_error = clBuildProgram(program, 1, &mInternals->device, "", nullptr, nullptr);
    if (GPUChkErrI(ocl_error)) {
      GPUImportant("Build Log:\n\n%s\n\n", internal::clInfo<std::string>(clGetProgramBuildInfo, program, mInternals->device, CL_PROGRAM_BUILD_LOG).c_str());
      PrintOCLBackendHint();
      GPUErrorReturn("Error compiling program");
    }
    cl_kernel kernel = clCreateKernel(program, "krnlGetPtr", &ocl_error);
    if (GPUChkErrI(ocl_error)) {
      GPUErrorReturn("Error creating kernel");
    }

    if (GPUChkErrI(OCLsetKernelParameters(kernel, mInternals->mem_gpu, mInternals->mem_constant, mInternals->mem_host)) ||
        GPUChkErrI(clExecuteKernelA(mInternals->command_queue[0], kernel, 16, 16, nullptr)) ||
        GPUChkErrI(clFinish(mInternals->command_queue[0])) ||
        GPUChkErrI(clReleaseKernel(kernel)) ||
        GPUChkErrI(clReleaseProgram(program))) {
      GPUErrorReturn("Error obtaining device memory ptr");
    }

    if (GetProcessingSettings().debugLevel >= 2) {
      GPUInfo("Mapping hostmemory");
    }
    mHostMemoryBase = clEnqueueMapBuffer(mInternals->command_queue[0], mInternals->mem_host, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, mHostMemorySize, 0, nullptr, nullptr, &ocl_error);
    if (GPUChkErrI(ocl_error)) {
      GPUErrorReturn("Error allocating Page Locked Host Memory");
    }

    mDeviceMemoryBase = mInternals->mem_gpu_ptr = ((void**)mHostMemoryBase)[0];
    if (deviceAddressExt) {
      cl_mem_device_address_ext deviceAddress = 0;
      if (GPUChkErrI(clGetMemObjectInfo(mInternals->mem_gpu, CL_MEM_DEVICE_ADDRESS_EXT, sizeof(deviceAddress), &deviceAddress, nullptr)) || deviceAddress != (cl_mem_device_address_ext)mDeviceMemoryBase) {
        GPUErrorReturn("Device memory address from cl_ext_buffer_device_address (0x%llx) does not match the address obtained in the kernel (%p)", (unsigned long long)deviceAddress, mDeviceMemoryBase);
      }
    }
    mDeviceConstantMem = (GPUConstantMem*)((void**)mHostMemoryBase)[1];

    if (GetProcessingSettings().debugLevel >= 1) {
      GPUInfo("Memory ptrs: GPU (%ld bytes): %p - Host (%ld bytes): %p", (int64_t)mDeviceMemorySize, mDeviceMemoryBase, (int64_t)mHostMemorySize, mHostMemoryBase);
      memset(mHostMemoryBase, 0xDD, mHostMemorySize);
    }

    initDone = true;
    GPUInfo("OPENCL Initialization successful (%d: %s %s (Frequency %d, Shaders %d), %ld / %ld bytes host / global memory, Stack frame %d, Constant memory %ld)", bestDevice, dev.vendor.c_str(), dev.name.c_str(), (int32_t)dev.freq, (int32_t)dev.shaders, (int64_t)mHostMemorySize, (int64_t)mDeviceMemorySize, -1, (int64_t)gGPUConstantMemBufferSize);
  } else {
    GPUReconstructionOCL* master = dynamic_cast<GPUReconstructionOCL*>(mMaster);
    mMultiprocessorCount = master->mMultiprocessorCount;
    mWarpSize = master->mWarpSize;
    mMaxBackendThreads = master->mMaxBackendThreads;
    mDeviceName = master->mDeviceName;
    mDeviceConstantMem = master->mDeviceConstantMem;
    mInternals = master->mInternals;
  }

  return (0);
}

int32_t GPUReconstructionOCL::ExitDevice_Runtime()
{
  // Uninitialize OPENCL
  SynchronizeGPU();

  if (mMaster == nullptr) {
    mInternals->release(mHostMemoryBase);
    GPUInfo("OPENCL Uninitialized");
  }
  mDeviceMemoryBase = nullptr;
  mHostMemoryBase = nullptr;

  return (0);
}

size_t GPUReconstructionOCL::GPUMemCpy(void* dst, const void* src, size_t size, int32_t stream, int32_t toGPU, deviceEvent* ev, deviceEvent* evList, int32_t nEvents)
{
  if (evList == nullptr) {
    nEvents = 0;
  }
  if (GetProcessingSettings().debugLevel >= 3) {
    stream = -1;
  }
  if (stream == -1) {
    SynchronizeGPU();
  }
  if (size == 0) {
    if (ev || nEvents) { // Workaround for OCL runtimes, which can throw an error in case size = 0
      GPUChkErr(clEnqueueMarkerWithWaitList(mInternals->command_queue[stream == -1 ? 0 : stream], nEvents, evList->getEventList<cl_event>(), ev->getEventList<cl_event>()));
    }
  } else if (toGPU == -2) {
    GPUChkErr(clEnqueueCopyBuffer(mInternals->command_queue[stream == -1 ? 0 : stream], mInternals->mem_gpu, mInternals->mem_gpu, (char*)src - (char*)mInternals->mem_gpu_ptr, (char*)dst - (char*)mInternals->mem_gpu_ptr, size, nEvents, evList->getEventList<cl_event>(), ev->getEventList<cl_event>()));
    if (stream == -1) {
      GPUChkErr(clFinish(mInternals->command_queue[0]));
    }
  } else if (toGPU) {
    GPUChkErr(clEnqueueWriteBuffer(mInternals->command_queue[stream == -1 ? 0 : stream], mInternals->mem_gpu, stream == -1, (char*)dst - (char*)mInternals->mem_gpu_ptr, size, src, nEvents, evList->getEventList<cl_event>(), ev->getEventList<cl_event>()));
  } else {
    GPUChkErr(clEnqueueReadBuffer(mInternals->command_queue[stream == -1 ? 0 : stream], mInternals->mem_gpu, stream == -1, (char*)src - (char*)mInternals->mem_gpu_ptr, size, dst, nEvents, evList->getEventList<cl_event>(), ev->getEventList<cl_event>()));
  }
  if (GetProcessingSettings().serializeGPU & 2) {
    GPUDebug(("GPUMemCpy " + std::to_string(toGPU)).c_str(), stream, true);
  }
  return size;
}

size_t GPUReconstructionOCL::WriteToConstantMemory(size_t offset, const void* src, size_t size, int32_t stream, deviceEvent* ev)
{
  if (stream == -1) {
    SynchronizeGPU();
  }
  GPUChkErr(clEnqueueWriteBuffer(mInternals->command_queue[stream == -1 ? 0 : stream], mInternals->mem_constant, stream == -1, offset, size, src, 0, nullptr, ev->getEventList<cl_event>()));
  if (GetProcessingSettings().serializeGPU & 2) {
    GPUDebug("WriteToConstantMemory", stream, true);
  }
  return size;
}

void GPUReconstructionOCL::ReleaseEvent(deviceEvent ev) { GPUChkErr(clReleaseEvent(ev.get<cl_event>())); }

void GPUReconstructionOCL::RecordMarker(deviceEvent* ev, int32_t stream) { GPUChkErr(clEnqueueMarkerWithWaitList(mInternals->command_queue[stream], 0, nullptr, ev->getEventList<cl_event>())); }

void GPUReconstructionOCL::SynchronizeGPU()
{
  for (int32_t i = 0; i < mNStreams; i++) {
    GPUChkErr(clFinish(mInternals->command_queue[i]));
  }
}

void GPUReconstructionOCL::SynchronizeStream(int32_t stream) { GPUChkErr(clFinish(mInternals->command_queue[stream])); }

void GPUReconstructionOCL::SynchronizeEvents(deviceEvent* evList, int32_t nEvents) { GPUChkErr(clWaitForEvents(nEvents, evList->getEventList<cl_event>())); }

void GPUReconstructionOCL::StreamWaitForEvents(int32_t stream, deviceEvent* evList, int32_t nEvents)
{
  if (nEvents) {
    GPUChkErr(clEnqueueMarkerWithWaitList(mInternals->command_queue[stream], nEvents, evList->getEventList<cl_event>(), nullptr));
  }
}

bool GPUReconstructionOCL::IsEventDone(deviceEvent* evList, int32_t nEvents)
{
  cl_int eventdone;
  for (auto& ev : std::span(evList, nEvents)) {
    GPUChkErr(clGetEventInfo(ev.get<cl_event>(), CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(eventdone), &eventdone, nullptr));
    if (eventdone != CL_COMPLETE) {
      return false;
    }
  }
  return true;
}

int32_t GPUReconstructionOCL::GPUDebug(const char* state, int32_t stream, bool force)
{
  // Wait for OPENCL-Kernel to finish and check for OPENCL errors afterwards, in case of debugmode
  if (!force && GetProcessingSettings().debugLevel <= 0) {
    return (0);
  }
  for (int32_t i = 0; i < mNStreams; i++) {
    if (GPUChkErrI(clFinish(mInternals->command_queue[i]))) {
      GPUError("OpenCL Error while synchronizing (%s) (Stream %d/%d)", state, stream, i);
    }
  }
  if (GetProcessingSettings().debugLevel >= 3 && !GetProcessingSettings().debugSilent) {
    GPUInfo("GPU Sync Done");
  }
  return (0);
}

void GPUReconstructionOCL::PrintOCLBackendHint()
{
  static bool printed = false;
  if (mOclBackendType && !printed) {
    printed = true;
    if (mOclBackendType == 1) {
      GPUError("OpenCL runtime is PoCL: run with POCL_DEBUG=error to get the details of the failure");
    } else if (mOclBackendType == 2) {
      GPUInfo("OpenCL runtime is rusticl: run with MESA_SPIRV_LOG_LEVEL=info RUSTICL_DEBUG=program to get the details of the failure, RUSTICL_FEATURES=fp64 enables double precision if the driver does not by default");
    }
  }
}

std::string GPUReconstructionOCL::oclBuildFlags(bool baseFlags, bool noFastMath) const
{
  return (baseFlags ? std::string(_binary_GPUReconstructionOCLFlags_base_start, _binary_GPUReconstructionOCLFlags_base_len) + " " : std::string()) +
         (noFastMath ? std::string(_binary_GPUReconstructionOCLFlags_no_fast_math_start, _binary_GPUReconstructionOCLFlags_no_fast_math_len) : std::string(_binary_GPUReconstructionOCLFlags_math_start, _binary_GPUReconstructionOCLFlags_math_len));
}

int32_t GPUReconstructionOCL::GetOCLPrograms()
{
  cl_int ocl_error;
  const bool useSpirv = mOclVersion >= 2.1f && !GetProcessingSettings().backend.compileFromSources;
  std::string buildFlags;
  if (GetProcessingSettings().rtc.enable) {
#ifdef OPENCL_ENABLED_SPIRV
    if (!useSpirv) {
      GPUErrorReturn("OpenCL RTC requires SPIR-V, not available with compileFromSources or OpenCL < 2.1");
    }
#else
    GPUErrorReturn("OpenCL RTC requires SPIR-V support");
#endif
  }

#ifdef OPENCL_ENABLED_SPIRV // clang-format off
  if (useSpirv) {
    if (GetProcessingSettings().rtc.enable) {
      std::vector<char> rtcSpirv;
      try {
        genAndLoadRTC(rtcSpirv);
      } catch (const std::exception& e) { // Error return like all other failures of the device initialization
        GPUErrorReturn("OpenCL RTC failed: %s", e.what());
      }
      mInternals->program = clCreateProgramWithIL(mInternals->context, rtcSpirv.data(), rtcSpirv.size(), &ocl_error);
      buildFlags = oclBuildFlags(false, GetProcessingSettings().rtc.deterministic);
      GPUInfo("Reading OpenCL program from RTC SPIR-V IL (Platform version %4.2f)", mOclVersion);
    } else {
      mInternals->program = clCreateProgramWithIL(mInternals->context, _binary_GPUReconstructionOCLCode_spirv_start, _binary_GPUReconstructionOCLCode_spirv_len, &ocl_error);
      buildFlags = oclBuildFlags(false, false); // The embedded SPIR-V is compiled with the default math flags of the build
      GPUInfo("Reading OpenCL program from SPIR-V IL (Platform version %4.2f)", mOclVersion);
    }
  } else
#endif // clang-format on
  {
    buildFlags = GetProcessingSettings().backend.overrideSourceBuildFlags != "" ? GetProcessingSettings().backend.overrideSourceBuildFlags : oclBuildFlags(true, GetProcessingSettings().rtc.deterministic);
    GPUInfo("Compiling OpenCL program from sources (Platform version %4.2f)", mOclVersion);
    size_t program_sizes[1] = {_binary_GPUReconstructionOCLCode_src_len};
    char* programs_sources[1] = {_binary_GPUReconstructionOCLCode_src_start};
    mInternals->program = clCreateProgramWithSource(mInternals->context, (cl_uint)1, (const char**)&programs_sources, program_sizes, &ocl_error);
  }

  if (GPUChkErrI(ocl_error)) {
    GPUError("Error creating OpenCL program from binary");
    PrintOCLBackendHint();
    return 1;
  }

  if (GPUChkErrI(clBuildProgram(mInternals->program, 1, &mInternals->device, buildFlags.c_str(), nullptr, nullptr))) {
    cl_build_status status;
    if (GPUChkErrI(clGetProgramBuildInfo(mInternals->program, mInternals->device, CL_PROGRAM_BUILD_STATUS, sizeof(status), &status, nullptr)) == 0 && status == CL_BUILD_ERROR) {
      GPUError("Build options: %s\nBuild Log:\n\n%s\n", buildFlags.c_str(), internal::clInfo<std::string>(clGetProgramBuildInfo, mInternals->program, mInternals->device, CL_PROGRAM_BUILD_LOG).c_str());
    }
    PrintOCLBackendHint();
    return 1;
  }

  return AddKernels();
}

const char* GPUReconstructionOCL::convertErrorToString(int32_t errorcode)
{
  static const std::map<cl_int, const char*> error_map = {
    {CL_SUCCESS, "CL_SUCCESS"},
    {CL_DEVICE_NOT_FOUND, "CL_DEVICE_NOT_FOUND"},
    {CL_DEVICE_NOT_AVAILABLE, "CL_DEVICE_NOT_AVAILABLE"},
    {CL_COMPILER_NOT_AVAILABLE, "CL_COMPILER_NOT_AVAILABLE"},
    {CL_MEM_OBJECT_ALLOCATION_FAILURE, "CL_MEM_OBJECT_ALLOCATION_FAILURE"},
    {CL_OUT_OF_RESOURCES, "CL_OUT_OF_RESOURCES"},
    {CL_OUT_OF_HOST_MEMORY, "CL_OUT_OF_HOST_MEMORY"},
    {CL_PROFILING_INFO_NOT_AVAILABLE, "CL_PROFILING_INFO_NOT_AVAILABLE"},
    {CL_MEM_COPY_OVERLAP, "CL_MEM_COPY_OVERLAP"},
    {CL_IMAGE_FORMAT_MISMATCH, "CL_IMAGE_FORMAT_MISMATCH"},
    {CL_IMAGE_FORMAT_NOT_SUPPORTED, "CL_IMAGE_FORMAT_NOT_SUPPORTED"},
    {CL_BUILD_PROGRAM_FAILURE, "CL_BUILD_PROGRAM_FAILURE"},
    {CL_MAP_FAILURE, "CL_MAP_FAILURE"},
    {CL_MISALIGNED_SUB_BUFFER_OFFSET, "CL_MISALIGNED_SUB_BUFFER_OFFSET"},
    {CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST, "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST"},
    {CL_COMPILE_PROGRAM_FAILURE, "CL_COMPILE_PROGRAM_FAILURE"},
    {CL_LINKER_NOT_AVAILABLE, "CL_LINKER_NOT_AVAILABLE"},
    {CL_LINK_PROGRAM_FAILURE, "CL_LINK_PROGRAM_FAILURE"},
    {CL_DEVICE_PARTITION_FAILED, "CL_DEVICE_PARTITION_FAILED"},
    {CL_KERNEL_ARG_INFO_NOT_AVAILABLE, "CL_KERNEL_ARG_INFO_NOT_AVAILABLE"},
    {CL_INVALID_VALUE, "CL_INVALID_VALUE"},
    {CL_INVALID_DEVICE_TYPE, "CL_INVALID_DEVICE_TYPE"},
    {CL_INVALID_PLATFORM, "CL_INVALID_PLATFORM"},
    {CL_INVALID_DEVICE, "CL_INVALID_DEVICE"},
    {CL_INVALID_CONTEXT, "CL_INVALID_CONTEXT"},
    {CL_INVALID_QUEUE_PROPERTIES, "CL_INVALID_QUEUE_PROPERTIES"},
    {CL_INVALID_COMMAND_QUEUE, "CL_INVALID_COMMAND_QUEUE"},
    {CL_INVALID_HOST_PTR, "CL_INVALID_HOST_PTR"},
    {CL_INVALID_MEM_OBJECT, "CL_INVALID_MEM_OBJECT"},
    {CL_INVALID_IMAGE_FORMAT_DESCRIPTOR, "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR"},
    {CL_INVALID_IMAGE_SIZE, "CL_INVALID_IMAGE_SIZE"},
    {CL_INVALID_SAMPLER, "CL_INVALID_SAMPLER"},
    {CL_INVALID_BINARY, "CL_INVALID_BINARY"},
    {CL_INVALID_BUILD_OPTIONS, "CL_INVALID_BUILD_OPTIONS"},
    {CL_INVALID_PROGRAM, "CL_INVALID_PROGRAM"},
    {CL_INVALID_PROGRAM_EXECUTABLE, "CL_INVALID_PROGRAM_EXECUTABLE"},
    {CL_INVALID_KERNEL_NAME, "CL_INVALID_KERNEL_NAME"},
    {CL_INVALID_KERNEL_DEFINITION, "CL_INVALID_KERNEL_DEFINITION"},
    {CL_INVALID_KERNEL, "CL_INVALID_KERNEL"},
    {CL_INVALID_ARG_INDEX, "CL_INVALID_ARG_INDEX"},
    {CL_INVALID_ARG_VALUE, "CL_INVALID_ARG_VALUE"},
    {CL_INVALID_ARG_SIZE, "CL_INVALID_ARG_SIZE"},
    {CL_INVALID_KERNEL_ARGS, "CL_INVALID_KERNEL_ARGS"},
    {CL_INVALID_WORK_DIMENSION, "CL_INVALID_WORK_DIMENSION"},
    {CL_INVALID_WORK_GROUP_SIZE, "CL_INVALID_WORK_GROUP_SIZE"},
    {CL_INVALID_WORK_ITEM_SIZE, "CL_INVALID_WORK_ITEM_SIZE"},
    {CL_INVALID_GLOBAL_OFFSET, "CL_INVALID_GLOBAL_OFFSET"},
    {CL_INVALID_EVENT_WAIT_LIST, "CL_INVALID_EVENT_WAIT_LIST"},
    {CL_INVALID_EVENT, "CL_INVALID_EVENT"},
    {CL_INVALID_OPERATION, "CL_INVALID_OPERATION"},
    {CL_INVALID_GL_OBJECT, "CL_INVALID_GL_OBJECT"},
    {CL_INVALID_BUFFER_SIZE, "CL_INVALID_BUFFER_SIZE"},
    {CL_INVALID_MIP_LEVEL, "CL_INVALID_MIP_LEVEL"},
    {CL_INVALID_GLOBAL_WORK_SIZE, "CL_INVALID_GLOBAL_WORK_SIZE"},
    {CL_INVALID_PROPERTY, "CL_INVALID_PROPERTY"},
    {CL_INVALID_IMAGE_DESCRIPTOR, "CL_INVALID_IMAGE_DESCRIPTOR"},
    {CL_INVALID_COMPILER_OPTIONS, "CL_INVALID_COMPILER_OPTIONS"},
    {CL_INVALID_LINKER_OPTIONS, "CL_INVALID_LINKER_OPTIONS"},
    {CL_INVALID_DEVICE_PARTITION_COUNT, "CL_INVALID_DEVICE_PARTITION_COUNT"},
    {CL_INVALID_PIPE_SIZE, "CL_INVALID_PIPE_SIZE"},
    {CL_INVALID_DEVICE_QUEUE, "CL_INVALID_DEVICE_QUEUE"},
    {CL_INVALID_SPEC_ID, "CL_INVALID_SPEC_ID"},
    {CL_MAX_SIZE_RESTRICTION_EXCEEDED, "CL_MAX_SIZE_RESTRICTION_EXCEEDED"}};
  auto entry = error_map.find(errorcode);
  return (entry != error_map.end()) ? entry->second : "Unknown Errorcode";
}

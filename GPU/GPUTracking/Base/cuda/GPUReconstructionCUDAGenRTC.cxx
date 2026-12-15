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

/// \file GPUReconstructionCUDAGenRTC.cu
/// \author David Rohr

#define GPUCA_GPUCODE_HOSTONLY

#include "GPUReconstructionCUDA.h"
#include "GPUReconstructionRTCHelpers.inc"
#include "GPUKernelsWith1Warp.inc"
#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <vector>

using namespace o2::gpu;
namespace rtchelpers = o2::gpu::internal::rtchelpers;

#include "utils/qGetLdBinarySymbols.h"
QGET_LD_BINARY_SYMBOLS(GPUReconstructionCUDArtc_src);
QGET_LD_BINARY_SYMBOLS(GPUReconstructionCUDArtc_command);
QGET_LD_BINARY_SYMBOLS(GPUReconstructionCUDArtc_command_arch);
QGET_LD_BINARY_SYMBOLS(GPUReconstructionCUDArtc_command_no_fast_math);

void GPUReconstructionCUDA::loadRTCParameters() { rtchelpers::loadLaunchBounds(GetProcessingSettings(), *mParDevice); }

int32_t GPUReconstructionCUDA::genRTC(std::string& filename, uint32_t& nCompile)
{
  const auto& proc = GetProcessingSettings();
  const std::string_view rtcSource(_binary_GPUReconstructionCUDArtc_src_start, _binary_GPUReconstructionCUDArtc_src_len);
  std::vector<std::string> kernels, macroDefinitions;
  getGPURTCBackendCode(kernels, macroDefinitions);
  const std::string rtcparam = rtchelpers::paramCode(proc, param(), macroDefinitions, true);
  rtchelpers::tmpFilename(filename, "/tmp/o2cagpu_rtc_");

  const std::string kernelsall = rtchelpers::joinKernels(kernels);

  const std::string baseCommand = rtchelpers::baseCommand(proc, std::string_view(_binary_GPUReconstructionCUDArtc_command_start, _binary_GPUReconstructionCUDArtc_command_len)) + " " +
                                  (proc.rtctech.overrideArchitecture != "" ? proc.rtctech.overrideArchitecture : std::string(_binary_GPUReconstructionCUDArtc_command_arch_start, _binary_GPUReconstructionCUDArtc_command_arch_len));
  const std::string noFastMath(_binary_GPUReconstructionCUDArtc_command_no_fast_math_start, _binary_GPUReconstructionCUDArtc_command_no_fast_math_len);

  if constexpr (std::string_view("CUDA") == "HIP") { // Check if we are RTC-compiling for HIP
    if (proc.backend.overrideEUSperCU > 0) {
      mParDevice->par_AMD_EUS_PER_CU = proc.backend.overrideEUSperCU;
    } else if (mParDevice->par_AMD_EUS_PER_CU <= 0) {
      GPUFatal("AMD_EUS_PER_CU not set in the parameters provided for the AMD GPU, you can override this via --BACKENDoverrideEUSperCU [n]");
    }
  }
  for (uint32_t i = 0; i < GetNKernels(); i++) {
    if (std::find(gpuKernelsWith1Warp.begin(), gpuKernelsWith1Warp.end(), GetKernelName(i)) != gpuKernelsWith1Warp.end()) {
      mParDevice->par_LB_maxThreads[i] = mWarpSize;
    }
  }
  const std::string launchBounds = rtchelpers::launchBoundsCode(proc, *mParDevice, mParDevice->par_AMD_EUS_PER_CU ? (mParDevice->par_AMD_EUS_PER_CU * mWarpSize) : 0, mWarpSize);
  if (proc.rtctech.printLaunchBounds >= 2) {
    return 1;
  }

  nCompile = proc.rtc.compilePerKernel ? kernels.size() : 1;
  const std::string compilerVersions = getBackendVersions();
  rtchelpers::Cache cache(proc, "cuda", {rtcSource, rtcparam, baseCommand, kernelsall, launchBounds, compilerVersions});
  if (!cache.load(filename, mRtcBinExtension, nCompile)) {
    rtchelpers::compile(proc, nCompile, "CUDA", [&](uint32_t i) {
      const std::string fileBase = std::format("{}_{}", filename, i);
      if (proc.debugLevel >= 3 && !proc.debugSilent) {
        printf("Compiling %s\n", (fileBase + mRtcSrcExtension).c_str());
      }
      const bool deterministic = rtchelpers::deterministic(proc, GetKernelName(i));
      const std::string kernel = std::string("extern \"C\" {") + (proc.rtc.compilePerKernel ? kernels[i] : kernelsall) + "}";
      rtchelpers::writeSource(fileBase + mRtcSrcExtension, deterministic, rtcparam, launchBounds, rtcSource, kernel);
      const std::string command = baseCommand + (deterministic ? " " + noFastMath : "") + " -c " + fileBase + mRtcSrcExtension + " -o " + fileBase + mRtcBinExtension;
      rtchelpers::runCommand(proc, command, fileBase + mRtcSrcExtension, "Error during CUDA compilation");
    });
    cache.store(filename, mRtcBinExtension, nCompile);
  }
  return 0;
}

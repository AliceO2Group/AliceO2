// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file GPUReconstructionOCLGenRTC.cxx
/// \author David Rohr

#include "GPUReconstructionOCLIncludesHost.h"
#include "GPUReconstructionRTCHelpers.inc"
#include "GPUKernelsWith1Warp.inc"
#include "utils/qGetLdBinarySymbols.h"

#include <algorithm>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace o2::gpu;
namespace rtchelpers = o2::gpu::internal::rtchelpers;

QGET_LD_BINARY_SYMBOLS(GPUReconstructionOCLrtc_src);
QGET_LD_BINARY_SYMBOLS(GPUReconstructionOCLrtc_command);
QGET_LD_BINARY_SYMBOLS(GPUReconstructionOCLrtc_command_no_fast_math);

static constexpr const char* RTC_SRC_EXTENSION = ".cl";
static constexpr const char* RTC_BIN_EXTENSION = ".spirv";

void GPUReconstructionOCL::loadRTCParameters() { rtchelpers::loadLaunchBounds(GetProcessingSettings(), *mParDevice); }

int32_t GPUReconstructionOCL::genRTC(std::string& filename, uint32_t& nCompile)
{
  const auto& proc = GetProcessingSettings();
  if (proc.rtc.compilePerKernel) {
    GPUError("OpenCL RTC supports only rtc.compilePerKernel = 0");
    return 1;
  }
  const std::string_view rtcSource(_binary_GPUReconstructionOCLrtc_src_start, _binary_GPUReconstructionOCLrtc_src_len); // Contains the kernel definitions
  const std::vector<std::string> macroDefinitions = {"GPUdi() inline", "GPUconstexpr() __constant"};                    // OpenCL device macros used by the RTC parameter code (GPUCommonDefAPI.h), the embedded source is already preprocessed
  constexpr const char* typesPrelude =
    "typedef unsigned long uint64_t;\ntypedef unsigned int uint32_t;\ntypedef unsigned short uint16_t;\ntypedef unsigned char uint8_t;\ntypedef signed long int64_t;\ntypedef signed int int32_t;\ntypedef signed short int16_t;\ntypedef signed char int8_t;\n" // As in GPUReconstructionOCL.cl, needed before the parameter code, no system headers in OpenCL
    "namespace std { struct string {}; template <class T> struct vector {}; }\n";                                                                                                                                                                                // Stand-ins for the members of the host-only settings structs printed by the parameter code, unused in device code
  const std::string rtcparam = rtchelpers::paramCode(proc, param(), macroDefinitions, 2, typesPrelude);
  rtchelpers::tmpFilename(filename, "/tmp/o2cagpu_rtc_ocl_");

  const std::string baseCommand = rtchelpers::baseCommand(proc, std::string_view(_binary_GPUReconstructionOCLrtc_command_start, _binary_GPUReconstructionOCLrtc_command_len)) + " " + oclBuildFlags(true, proc.rtc.deterministic) + " " +
                                  (proc.rtc.deterministic ? std::string(_binary_GPUReconstructionOCLrtc_command_no_fast_math_start, _binary_GPUReconstructionOCLrtc_command_no_fast_math_len) : "");

  for (uint32_t i = 0; i < GetNKernels(); i++) {
    if (std::find(gpuKernelsWith1Warp.begin(), gpuKernelsWith1Warp.end(), GetKernelName(i)) != gpuKernelsWith1Warp.end()) {
      mParDevice->par_LB_maxThreads[i] = mWarpSize;
    }
  }
  const std::string launchBounds = rtchelpers::launchBoundsCode(proc, *mParDevice, 0, mWarpSize);
  if (proc.rtctech.printLaunchBounds >= 2) {
    return 1;
  }

  nCompile = 1;
  const std::string compilerVersions = getBackendVersions();
  rtchelpers::Cache cache(proc, "opencl", {rtcSource, rtcparam, baseCommand, launchBounds, compilerVersions});
  if (!cache.load(filename, RTC_BIN_EXTENSION, nCompile)) {
    rtchelpers::compile(proc, nCompile, "OpenCL", [&](uint32_t i) {
      const std::string fileBase = std::format("{}_{}", filename, i);
      if (proc.debugLevel >= 3 && !proc.debugSilent) {
        printf("Compiling %s\n", (fileBase + RTC_SRC_EXTENSION).c_str());
      }
      rtchelpers::writeSource(fileBase + RTC_SRC_EXTENSION, proc.rtc.deterministic, rtcparam, launchBounds, rtcSource, "");
      const std::string command = baseCommand + " -c " + fileBase + RTC_SRC_EXTENSION + " -o " + fileBase + RTC_BIN_EXTENSION;
      rtchelpers::runCommand(proc, command, fileBase + RTC_SRC_EXTENSION, "Error during OpenCL RTC compilation");
    });
    cache.store(filename, RTC_BIN_EXTENSION, nCompile);
  }
  return 0;
}

void GPUReconstructionOCL::genAndLoadRTC(std::vector<char>& spirv)
{
  std::string filename = "";
  uint32_t nCompile = 0;
  if (genRTC(filename, nCompile)) {
    throw std::runtime_error("Runtime compilation failed");
  }
  const std::string fileBase = filename + "_0";
  const auto size = std::filesystem::file_size(fileBase + RTC_BIN_EXTENSION);
  if (!size) {
    throw std::runtime_error("Empty OpenCL RTC SPIR-V binary");
  }
  if (GetProcessingSettings().rtctech.runTest != 2) {
    unique_file fp(fopen((fileBase + RTC_BIN_EXTENSION).c_str(), "rb"));
    spirv.resize(size);
    if (!fp || fread(spirv.data(), 1, spirv.size(), fp.get()) != spirv.size()) {
      throw std::runtime_error("Error reading OpenCL RTC SPIR-V binary");
    }
  }
  if (!GetProcessingSettings().rtctech.keepTempFiles) {
    remove((fileBase + RTC_SRC_EXTENSION).c_str());
    remove((fileBase + RTC_BIN_EXTENSION).c_str());
  }
}

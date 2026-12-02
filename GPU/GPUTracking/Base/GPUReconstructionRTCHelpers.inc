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

/// \file GPUReconstructionRTCHelpers.inc
/// \author David Rohr

// Backend-independent helpers for the genRTC functions of the RTC backends, include only once per backend source file

#include "GPUSettings.h"
#include "GPUParamRTC.h"
#include "GPUDefParametersLoad.inc"
#include "GPUNoFastMathKernels.h"
#include "GPULogging.h"
#include "Framework/SHA1.h"
#include "utils/timer.h"
#include "utils/unique_file.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <iterator>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <oneapi/tbb.h>

namespace o2::gpu::internal::rtchelpers
{

static std::string paramCode(const GPUSettingsProcessing& proc, const GPUParam& param, const std::vector<std::string>& macroDefinitions, bool gpuConstexprArrayInConstantMem) // RTC defines and parameters, common to all compilations; macroDefinitions: device macros used by the generated code (the embedded source is already preprocessed), stringified by the backend
{
  std::string defines;
  for (const auto& def : macroDefinitions) {
    defines += "#define " + def + "\n";
  }
  return defines + "#define GPUCA_RTC_CODE\n" +
         (proc.rtc.optSpecialCode ? "#define GPUCA_RTC_SPECIAL_CODE(...) __VA_ARGS__\n" : "#define GPUCA_RTC_SPECIAL_CODE(...)\n") +
         (proc.rtc.optConstexpr ? "#define GPUCA_RTC_CONSTEXPR constexpr\n" : "#define GPUCA_RTC_CONSTEXPR\n") +
         GPUParamRTC::generateRTCCode(param, proc.rtc.optConstexpr, gpuConstexprArrayInConstantMem);
}

static void tmpFilename(std::string& filename, const char* defaultPrefix)
{
  filename = std::format("{}{}_{}", filename == "" ? defaultPrefix : filename, getpid(), GPUReconstruction::GetRandom());
}

static std::string joinKernels(const std::vector<std::string>& kernels)
{
  std::string retVal;
  for (const auto& kernel : kernels) {
    retVal += kernel + "\n";
  }
  return retVal;
}

static std::string baseCommand(const GPUSettingsProcessing& proc, std::string_view embeddedCommand) // Prepended command + compiler command (embedded or from O2_GPU_RTC_OVERRIDE_CMD)
{
  const char* overrideCmd = getenv("O2_GPU_RTC_OVERRIDE_CMD");
  return (proc.rtctech.prependCommand != "" ? (proc.rtctech.prependCommand + " ") : "") + (overrideCmd ? std::string(overrideCmd) : std::string(embeddedCommand));
}

static void loadLaunchBounds(const GPUSettingsProcessing& proc, GPUDefParameters& par)
{
  if (proc.rtctech.loadLaunchBoundsFromFile.size()) {
    unique_file fp(fopen(proc.rtctech.loadLaunchBoundsFromFile.c_str(), "rb"));
    if (!fp) {
      throw std::runtime_error("Cannot open launch bounds parameter module file");
    }
    if (std::filesystem::file_size(proc.rtctech.loadLaunchBoundsFromFile) != sizeof(par)) {
      throw std::runtime_error("launch bounds parameter file has incorrect size");
    }
    if (fread(&par, 1, sizeof(par), fp.get()) != sizeof(par)) {
      throw std::runtime_error("Error reading launch bounds parameter file");
    }
  }
  std::vector<std::string> overrides;
  for (const auto part : proc.rtctech.overrideRTCParameters | std::views::split(';')) {
    const std::string_view s(part.begin(), part.end());
    if (const size_t first = s.find_first_not_of(' '); first != s.npos) {
      overrides.emplace_back(s.substr(first, s.find_last_not_of(' ') - first + 1));
    }
  }
  o2::gpu::internal::GPUDefParametersOverride(par, overrides);
}

static std::string launchBoundsCode(const GPUSettingsProcessing& proc, const GPUDefParameters& par, int32_t minBlockFactor, uint32_t warpSize)
{
  std::string retVal = std::format("{}#define GPUCA_WARP_SIZE {}\n", GPUDefParametersExport(par, true, minBlockFactor), warpSize);
  if (proc.rtctech.printLaunchBounds || (proc.debugLevel >= 3 && !proc.debugSilent)) {
    GPUInfo("RTC Launch Bounds:\n%s", retVal.c_str());
    fflush(stdout);
  }
  return retVal;
}

static bool deterministic(const GPUSettingsProcessing& proc, const std::string& kernelName)
{
  return proc.rtc.deterministic || (proc.rtc.compilePerKernel && noFastMathKernels.contains(kernelName));
}

static void writeSource(const std::string& file, bool deterministic, const std::string& param, const std::string& launchBounds, std::string_view source, const std::string& kernel)
{
  const std::string deterministicStr = deterministic ? "#define GPUCA_DETERMINISTIC_CODE(det, indet) det\n" : "#define GPUCA_DETERMINISTIC_CODE(det, indet) indet\n";
  unique_file fp(fopen(file.c_str(), "w+b"));
  if (!fp) {
    throw std::runtime_error("Error opening file");
  }
  for (std::string_view part : {std::string_view(deterministicStr), std::string_view(param), std::string_view(launchBounds), source, std::string_view(kernel)}) {
    if (fwrite(part.data(), 1, part.size(), fp.get()) != part.size()) {
      throw std::runtime_error("Error writing file");
    }
  }
}

static void runCommand(const GPUSettingsProcessing& proc, std::string command, const std::string& sourceFile, const char* errorMessage)
{
  if (proc.debugLevel < 0) {
    command += " > /dev/null 2>&1"; // No "&>", system() runs a POSIX shell
  } else if (proc.debugLevel < 2) {
    command += " > /dev/null";
  }
  if (proc.debugLevel >= 3 && !proc.debugSilent) {
    printf("Running command %s\n", command.c_str());
  }
  if (system(command.c_str())) {
    if (proc.debugLevel >= 3) {
      printf("Source code file: %s", sourceFile.c_str());
    }
    throw std::runtime_error(errorMessage);
  }
}

template <class T>
static void compile(const GPUSettingsProcessing& proc, uint32_t nCompile, const char* backend, T&& compileOne)
{
  if (proc.debugLevel >= 0) {
    GPUInfo("Starting %s RTC Compilation", backend);
  }
  HighResTimer rtcTimer;
  rtcTimer.ResetStart();
  tbb::parallel_for<uint32_t>(0, nCompile, compileOne, tbb::simple_partitioner());
  if (proc.debugLevel >= 0) {
    GPUInfo("RTC Compilation finished (%f seconds)", rtcTimer.GetCurrentElapsedTime());
  }
}

class Cache // RTC cache file <cacheFolder>/rtc.<backend>.cache.<id> (no id with rtctech.ignoreCacheValid) (if rtc.cacheOutput), id from the SHAs of the inputs, locked per backend while the object exists. Usage: if (!cache.load(...)) { compile; cache.store(...); }
{
 public:
  static constexpr uint32_t N_SHA = 6;
  using Inputs = std::array<std::string_view, N_SHA>; // source, param, command line, kernel definitions, launch bounds, compiler versions

  Cache(const GPUSettingsProcessing& proc, const char* backend, const Inputs& inputs) : mProc(proc), mPrefix(std::string("rtc.") + backend + ".cache.")
  {
    if (!mProc.rtc.cacheOutput) {
      return;
    }
    char shaSettings[21]; // Only for the id, the settings are compared with operator== on load (the raw bytes include padding)
    for (uint32_t i = 0; i < N_SHA; i++) {
      o2::framework::internal::SHA1(mSHA[i], inputs[i].data(), inputs[i].size());
    }
    o2::framework::internal::SHA1(shaSettings, (const char*)&mProc.rtc, sizeof(mProc.rtc));
    uint64_t id = 0;
    for (uint32_t i = 0; i <= N_SHA; i++) {
      for (uint32_t j = 0; j < 20; j += 5) {
        uint64_t block = 0;
        memcpy(&block, (i < N_SHA ? mSHA[i] : shaSettings) + j, 5);
        id ^= block;
      }
    }
    mFileName = mProc.rtctech.ignoreCacheValid ? mPrefix.substr(0, mPrefix.size() - 1) : std::format("{}{:010X}", mPrefix, id); // Without id for ignoreCacheValid, to find the cache file for any input
    mFile = mProc.rtctech.cacheFolder + "/" + mFileName;
    if (mProc.rtctech.cacheFolder != ".") {
      std::filesystem::create_directories(mProc.rtctech.cacheFolder);
    }
    if (mProc.rtctech.cacheMutex) {
      mode_t mask = S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH | S_IWOTH;
      mFd = open((mProc.rtctech.cacheFolder + "/cache_" + backend + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, mask);
      if (mFd == -1) {
        throw std::runtime_error("Error opening rtc cache mutex lock file");
      }
      fchmod(mFd, mask);
      if (lockf(mFd, F_LOCK, 0)) {
        close(mFd);
        mFd = -1;
        throw std::runtime_error("Error locking rtc cache mutex file");
      }
    }
  }
  ~Cache()
  {
    if (mFd != -1) {
      if (lockf(mFd, F_ULOCK, 0)) {
        GPUError("Error unlocking RTC cache mutex file");
      }
      close(mFd);
    }
  }
  Cache(const Cache&) = delete;
  Cache& operator=(const Cache&) = delete;

  bool load(const std::string& filename, const char* binExtension, uint32_t nCompile)
  {
    if (!mProc.rtc.cacheOutput) {
      return false;
    }
    unique_file fp(fopen(mFile.c_str(), "rb"));
    if (!fp) {
      return false;
    }
    bool retVal = read(fp.get(), filename, binExtension, nCompile);
    if (retVal) {
      GPUInfo("Using RTC cache file %s", mFileName.c_str());
      std::error_code ec;
      std::filesystem::last_write_time(mFile, std::filesystem::file_time_type::clock::now(), ec);
    }
    return retVal;
  }

  void store(const std::string& filename, const char* binExtension, uint32_t nCompile)
  {
    if (!mProc.rtc.cacheOutput) {
      return;
    }
    unique_file fp(fopen(mFile.c_str(), "w+b"));
    if (!fp) {
      throw std::runtime_error("Cannot open cache file for writing");
    }
    GPUInfo("Storing RTC compilation result in cache file %s", mFileName.c_str());
    for (uint32_t i = 0; i < N_SHA; i++) {
      if (fwrite(mSHA[i], 1, 20, fp.get()) != 20) {
        throw std::runtime_error("Error writing cache file");
      }
    }
    if (fwrite(&mProc.rtc, sizeof(mProc.rtc), 1, fp.get()) != 1) {
      throw std::runtime_error("Error writing cache file");
    }
    std::vector<char> buffer;
    for (uint32_t i = 0; i < nCompile; i++) {
      const std::string binFile = std::format("{}_{}{}", filename, i, binExtension);
      unique_file fp2(fopen(binFile.c_str(), "rb"));
      if (!fp2) {
        throw std::runtime_error("Cannot open RTC binary file");
      }
      size_t size = std::filesystem::file_size(binFile);
      buffer.resize(size);
      if (fread(buffer.data(), 1, size, fp2.get()) != size) {
        throw std::runtime_error("Error reading RTC binary file");
      }
      if (fwrite(&size, sizeof(size), 1, fp.get()) != 1 || fwrite(buffer.data(), 1, size, fp.get()) != size) {
        throw std::runtime_error("Error writing cache file");
      }
    }
    removeOldFiles();
  }

 private:
  void removeOldFiles() const // Keeps the rtctech.cacheSize most recent cache files of this backend, including the one just written
  {
    if (mProc.rtctech.cacheSize == 0 || mProc.rtctech.ignoreCacheValid) {
      return;
    }
    std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> files;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(mProc.rtctech.cacheFolder)) {
      const std::string name = entry.path().filename().string();
      if (name.starts_with(mPrefix) && name != mFileName && entry.is_regular_file(ec)) {
        files.emplace_back(entry.last_write_time(ec), entry.path());
      }
    }
    if (files.size() < mProc.rtctech.cacheSize) {
      return;
    }
    std::ranges::sort(files, std::greater<>()); // Most recent first
    for (const auto& file : files | std::views::drop(mProc.rtctech.cacheSize - 1)) {
      std::filesystem::remove(file.second, ec);
    }
  }

  bool read(FILE* fp, const std::string& filename, const char* binExtension, uint32_t nCompile)
  {
    static constexpr const char* names[N_SHA] = {"source", "param", "command line", "kernel definitions", "launch bounds", "compiler versions"};
    for (uint32_t i = 0; i < N_SHA; i++) {
      char sharead[20];
      if (fread(sharead, 1, 20, fp) != 20) {
        throw std::runtime_error("Cache file corrupt");
      }
      if (mProc.debugLevel >= 3) {
        auto hex = [](const char* sha) {
          std::string retVal;
          for (uint32_t j = 0; j < 20; j++) {
            std::format_to(std::back_inserter(retVal), "{:02X}", (uint8_t)sha[j]);
          }
          return retVal;
        };
        GPUInfo("SHA for %s: expected %s, read %s", names[i], hex(mSHA[i]).c_str(), hex(sharead).c_str());
      }
      if (!mProc.rtctech.ignoreCacheValid && memcmp(sharead, mSHA[i], 20)) {
        GPUInfo("Cache file content outdated (%s)", names[i]);
        return false;
      }
    }
    GPUSettingsProcessingRTC cachedSettings;
    static_assert(std::is_trivially_copyable_v<GPUSettingsProcessingRTC> == true, "GPUSettingsProcessingRTC must be POD");
    if (fread(&cachedSettings, sizeof(cachedSettings), 1, fp) != 1) {
      throw std::runtime_error("Cache file corrupt");
    }
    if (!mProc.rtctech.ignoreCacheValid && cachedSettings != mProc.rtc) {
      GPUInfo("Cache file content outdated (rtc parameters)");
      return false;
    }
    std::vector<char> buffer;
    for (uint32_t i = 0; i < nCompile; i++) {
      size_t len;
      if (fread(&len, sizeof(len), 1, fp) != 1) {
        throw std::runtime_error("Cache file corrupt");
      }
      buffer.resize(len);
      if (fread(buffer.data(), 1, len, fp) != len) {
        throw std::runtime_error("Cache file corrupt");
      }
      unique_file fp2(fopen(std::format("{}_{}{}", filename, i, binExtension).c_str(), "w+b"));
      if (!fp2) {
        throw std::runtime_error("Cannot open tmp file");
      }
      if (fwrite(buffer.data(), 1, len, fp2.get()) != len) {
        throw std::runtime_error("Error writing file");
      }
    }
    return true;
  }

  const GPUSettingsProcessing& mProc;
  const std::string mPrefix;
  std::string mFileName, mFile;
  char mSHA[N_SHA][21];
  int32_t mFd = -1;
};

} // namespace o2::gpu::internal::rtchelpers

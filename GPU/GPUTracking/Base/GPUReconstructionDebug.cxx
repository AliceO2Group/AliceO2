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

/// \file GPUReconstructionDebug.cxx
/// \author David Rohr

#include "GPUReconstruction.h"
#include "GPUReconstructionCPU.h"
#include "GPULogging.h"
#include "GPUSettings.h"

#include <csignal>
#include <functional>
#include <unordered_map>
#include <mutex>
#include <filesystem>
#include <chrono>
#include <format>
#include <iostream>
#include <string>
#include <bit>
#include <cstddef>
#include <memory>
#include <system_error>
#include <utility>

using namespace o2::gpu;

struct GPUReconstruction::debugInternal {
  std::function<void(int32_t, siginfo_t*, void*)> signalCallback;
  std::function<void()> debugCallback = nullptr;
  std::function<void()> reinstallCallback = nullptr;
  std::unordered_map<int32_t, struct sigaction> oldActions;
  size_t debugCount = 0;
  static void globalCallback(int32_t signal, siginfo_t* info, void* ucontext)
  {
    GPUReconstruction::mDebugData->signalCallback(signal, info, ucontext);
  }
};

std::unique_ptr<GPUReconstruction::debugInternal> GPUReconstruction::mDebugData;

void GPUReconstruction::debugInit()
{
  if (GetProcessingSettings().debugOnFailure) {
    static std::mutex initMutex;
    {
      std::lock_guard<std::mutex> guard(initMutex);
      if (mDebugData) {
        GPUFatal("Error handlers for debug dumps already set, cannot set them again");
      }
      mDebugData = std::make_unique<debugInternal>();
    }
    mDebugEnabled = true;
    if ((GetProcessingSettings().debugOnFailure & 1) || (GetProcessingSettings().debugOnFailure & 2)) {
      struct sigaction sa{}, oldsa;
      sa.sa_sigaction = GPUReconstruction::debugInternal::globalCallback;
      sa.sa_flags = SA_SIGINFO;
      uint32_t mask = GetProcessingSettings().debugOnFailureSignalMask == (uint32_t)-1 ? ((1 << SIGINT) | (1 << SIGABRT) | (1 << SIGBUS) | (1 << SIGTERM) | (1 << SIGSEGV)) : GetProcessingSettings().debugOnFailureSignalMask;
      for (uint32_t m = mask; m; m &= m - 1) { // loop over the set bits
        int32_t i = std::countr_zero(m);
        if (sigaction(i, &sa, &oldsa)) {
          GPUFatal("Error installing signal handler for error dump on signal %d", i);
        }
        mDebugData->oldActions.emplace(i, oldsa);
      }

      mDebugData->signalCallback = [this, &oldActions = mDebugData->oldActions, myAction = std::move(sa)](int32_t signal, siginfo_t* info, void* ucontext) {
        static std::mutex callbackMutex;
        std::lock_guard<std::mutex> guard(callbackMutex);
        if (mDebugData->debugCallback) {
          GPUInfo("Running debug callback for signal %d", signal);
          mDebugData->debugCallback();
          mDebugData->debugCount++;
        }
        mDebugData->debugCallback = nullptr;
        if (!GetProcessingSettings().debugOnFailureNoForwardSignal) {
          sigaction(signal, &oldActions[signal], nullptr);
          raise(signal);
          mDebugData->reinstallCallback = [signal, myAction]() { sigaction(signal, &myAction, nullptr); };
        }
      };
    }
  }
}

void GPUReconstruction::debugExit()
{
  if (!mDebugEnabled) {
    return;
  }
  if (mDebugData) {
    for (auto& [signal, action] : mDebugData->oldActions) {
      if (sigaction(signal, &action, nullptr)) {
        GPUFatal("Error restoring signal handler for signal %d", signal);
      }
    }
  }
  mDebugEnabled = false;
}

void GPUReconstruction::setDebugDumpCallback(std::function<void()>&& callback)
{
  if (mMaster) {
    if (mDebugData->reinstallCallback) {
      mDebugData->reinstallCallback();
      mDebugData->reinstallCallback = nullptr;
    }
    mMaster->setDebugDumpCallback(std::move(callback));
  } else if (mDebugEnabled && mDebugData) {
    mDebugData->debugCallback = std::move(callback);
  }
}

std::string GPUReconstruction::getDebugFolder(const std::string& prefix)
{
  const std::filesystem::path target_dir = GetProcessingSettings().debugOnFailureDirectory;

  std::size_t total_size = 0;
  std::size_t subfolder_count = 0;

  if (!std::filesystem::exists(target_dir) || !std::filesystem::is_directory(target_dir)) {
    GPUError("Invalid debugOnFailureDirectory %s", GetProcessingSettings().debugOnFailureDirectory.c_str());
    return "";
  }

  for (const auto& entry : std::filesystem::directory_iterator(target_dir)) {
    if (entry.is_directory()) {
      subfolder_count++;

      for (const auto& subentry : std::filesystem::directory_iterator(entry.path())) {
        if (subentry.is_regular_file()) {
          std::error_code ec;
          auto size = std::filesystem::file_size(subentry.path(), ec);
          if (!ec) {
            total_size += size;
          }
        }
      }
    }
  }

  if ((GetProcessingSettings().debugOnFailureMaxFiles && subfolder_count >= GetProcessingSettings().debugOnFailureMaxFiles) || (GetProcessingSettings().debugOnFailureMaxSize && (total_size >> 30) >= GetProcessingSettings().debugOnFailureMaxSize)) {
    GPUError("Cannot store debug dump files, target storage exceeded: %zu dumps, %zu bytes", subfolder_count, total_size);
    return "";
  }

  const std::string dateTime = std::format("{:%Y-%m-%d_%H-%M-%S}_UTC", std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now())); // UTC, since std::chrono::current_zone() can throw

  int32_t attempt = 0;
  std::string outname;
  while (true) {
    if (attempt++ >= 512) {
      GPUError("Error creating debug dump folder");
      return "";
    }

    outname = std::format("{}/debug_{}{}{}_{}", GetProcessingSettings().debugOnFailureDirectory, prefix, prefix == "" ? "" : "_", dateTime, attempt);
    std::error_code ec;
    bool created = std::filesystem::create_directory(outname, ec);
    if (!ec && created) {
      break;
    }
  }

  GPUInfo("Debug dump to %s", outname.c_str());
  return outname;
}

bool GPUReconstruction::triggerDebugDump()
{
  if (mMaster) {
    return mMaster->triggerDebugDump();
  } else if (mDebugEnabled && mDebugData && mDebugData->debugCallback) {
    GPUInfo("Running triggered debug callback");
    mDebugData->debugCallback();
    mDebugData->debugCount++;
    mDebugData->debugCallback = nullptr;
    return true;
  }
  return false;
}

GPUReconstructionCPU::debugWriter::debugWriter(std::string filenameCSV, bool markdown, uint32_t statNEvents, bool silent) : mMarkdown{markdown}, mSilent{silent}, mStatNEvents{statNEvents}
{
  if (!filenameCSV.empty()) {
    streamCSV.open(filenameCSV, std::ios::out | std::ios::app);
  }
}

void GPUReconstructionCPU::debugWriter::header()
{
  if (streamCSV.is_open() && !streamCSV.tellp()) {
    streamCSV << "type,count,name,gpu (us),cpu (us),cpu/total,total (us),GB/s,bytes,bytes/call\n";
  }

  if (mMarkdown) {
    std::cout << "|   |  count | name                                      |  gpu (us) |  cpu (us) | cpu/tot |  tot (us) |      GB/s |         bytes |    bytes/call |\n";
    std::cout << "|---|--------|-------------------------------------------|-----------|-----------|---------|-----------|-----------|---------------|---------------|\n";
  }
}

void GPUReconstructionCPU::debugWriter::row(char type, uint32_t count, const std::string& name, double gpu_time, double cpu_time, double total_time, std::size_t memSize, const std::string& nEventReport)
{
  double scale = 1000000.0 / mStatNEvents;
  auto cell = [](bool valid, double v, int32_t width, int32_t prec, const char* sep) { return valid ? std::format("{:{}.{}f}{}", v, width, prec, sep) : std::format("{:{}}{}", "", width, sep); };
  const std::string countStr = count ? std::to_string(count) : "";
  const bool hasGPU = gpu_time != -1.0, hasCPU = cpu_time != -1.0, hasTotal = total_time != -1.0;

  if (streamCSV.is_open()) {
    streamCSV << std::format("{},{},{},{}{}{}{}", type, countStr, name, cell(hasGPU, gpu_time * scale, 0, 0, ","), cell(hasCPU, cpu_time * scale, 0, 0, ","), cell(hasCPU && hasTotal, cpu_time / total_time, 0, 2, ","), cell(hasTotal, total_time * scale, 0, 0, ","));
    if (memSize != 0 && count != 0) {
      streamCSV << std::format("{:.3f},{},{}", memSize / gpu_time * 1e-9, memSize / mStatNEvents, memSize / mStatNEvents / count);
    } else {
      streamCSV << ",,";
    }
    streamCSV << std::endl;
  }

  if (mMarkdown) {
    std::cout << std::format("| {} | {:>6} | {:42}|{}{}{}{}", type, countStr, name, cell(hasGPU, gpu_time * scale, 10, 0, " |"), cell(hasCPU, cpu_time * scale, 10, 0, " |"), cell(hasCPU && hasTotal, cpu_time / total_time, 8, 2, " |"), cell(hasTotal, total_time * scale, 10, 0, " |"));
    if (memSize != 0 && count != 0) {
      std::cout << std::format("{:10.3f} |{:14} |{:14} |", memSize / gpu_time * 1e-9, memSize / mStatNEvents, memSize / mStatNEvents / count);
    } else {
      std::cout << "           |               |               |";
    }
    std::cout << std::endl;
  } else if (!mSilent) {
    if (name.starts_with("GPU")) {
      char bandwidth[256] = "";
      if (memSize && mStatNEvents && gpu_time != 0.0) {
        snprintf(bandwidth, 256, " (%8.3f GB/s - %'14zu bytes - %'14zu per call)", memSize / gpu_time * 1e-9, memSize / mStatNEvents, memSize / mStatNEvents / count);
      }
      printf("Execution Time: Task (%c %8ux): %50s Time: %'10.0f us%s\n", type, count, name.c_str(), gpu_time * scale, bandwidth);
    } else if (name.starts_with("TPC")) {
      std::size_t n = name.find('(');
      std::string basename = name.substr(0, n - 1);
      std::string postfix = name.substr(n + 1, name.size() - n - 2);
      if (total_time != -1.0) {
        printf("Execution Time: Step              : %11s %38s Time: %'10.0f us %64s ( Total Time : %'14.0f us, CPU Time : %'14.0f us, %'7.2fx )\n", postfix.c_str(),
               basename.c_str(), gpu_time * scale, "", total_time * scale, cpu_time * scale, cpu_time / total_time);
      } else {
        printf("Execution Time: Step (D %8ux): %11s %38s Time: %'10.0f us (%8.3f GB/s - %'14zu bytes - %'14zu per call)\n", count, postfix.c_str(), basename.c_str(), gpu_time * scale,
               memSize / gpu_time * 1e-9, memSize / mStatNEvents, memSize / mStatNEvents / count);
      }
    } else if (name == "Prepare") {
      printf("Execution Time: General Step      : %50s Time: %'10.0f us\n", name.c_str(), gpu_time * scale);
    } else if (name == "Wall") {
      if (gpu_time != -1.0) {
        printf("Execution Time: Total   : %50s Time: %'10.0f us%s\n", "Total Kernel", gpu_time * scale, nEventReport.c_str());
      }
      printf("Execution Time: Total   : %50s Time: %'10.0f us ( CPU Time : %'10.0f us, %7.2fx ) %s\n", "Total Wall", total_time * scale, cpu_time * scale, cpu_time / total_time, nEventReport.c_str());
    }
  }
}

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
///
/// \file Common.h
/// \author: mconcas@cern.ch

#ifndef GPU_BENCHMARK_UTILS_H
#define GPU_BENCHMARK_UTILS_H

#include <cstdio>
#include <iostream>
#include <sstream>
#include <type_traits>
#include <vector>
#include <string>
#include <cmath>
#include <utility>

#if defined(__HIPCC__)
#include "hip/hip_runtime.h"
#endif

#include <boost/program_options.hpp>

#define KNRM "\x1B[0m"
#define KRED "\x1B[31m"
#define KGRN "\x1B[32m"
#define KYEL "\x1B[33m"
#define configLU "\x1B[34m"
#define KMAG "\x1B[35m"
#define KCYN "\x1B[36m"
#define KWHT "\x1B[37m"

#define GB (1024 * 1024 * 1024)

#define failed(...)                       \
  printf("%serror: ", KRED);              \
  printf(__VA_ARGS__);                    \
  printf("\n");                           \
  printf("error: TEST FAILED\n%s", KNRM); \
  exit(EXIT_FAILURE);
#endif

template <typename T>
void discardResult(const T&)
{
}

enum class Test {
  Read,
  Write,
  Copy,
  RandomRead,
  RandomWrite,
  RandomCopy
};

inline std::ostream& operator<<(std::ostream& os, Test test)
{
  switch (test) {
    case Test::Read:
      os << "read";
      break;
    case Test::Write:
      os << "write";
      break;
    case Test::Copy:
      os << "copy";
      break;
    case Test::RandomRead:
      os << "random read";
      break;
    case Test::RandomWrite:
      os << "random write";
      break;
    case Test::RandomCopy:
      os << "random copy";
      break;
  }
  return os;
}

enum class Mode {
  Sequential,
  Concurrent,
  Distributed
};

inline std::ostream& operator<<(std::ostream& os, Mode mode)
{
  switch (mode) {
    case Mode::Sequential:
      os << "sequential";
      break;
    case Mode::Concurrent:
      os << "concurrent";
      break;
    case Mode::Distributed:
      os << "distributed";
      break;
  }
  return os;
}

enum class KernelConfig {
  Single,
  Multi,
  All,
  Manual
};

inline std::ostream& operator<<(std::ostream& os, KernelConfig config)
{
  switch (config) {
    case KernelConfig::Single:
      os << "single";
      break;
    case KernelConfig::Multi:
      os << "multiple";
      break;
    case KernelConfig::All:
      os << "all";
      break;
    case KernelConfig::Manual:
      os << "manual";
      break;
  }
  return os;
}

template <class T>
inline std::string getType()
{
  if constexpr (std::is_same_v<T, int8_t>) {
    return std::string{"int8_t"};
  } else if constexpr (std::is_same_v<T, size_t>) {
    return std::string{"uint64_t"};
  } else if constexpr (std::is_same_v<T, int32_t>) {
    return std::string{"int32_t"};
  } else if constexpr (std::is_same_v<T, int4>) {
    return std::string{"int4"};
  } else {
    return std::string{"unknown"};
  }
}

inline std::string getTestName(Mode mode, Test test, KernelConfig blocks)
{
  std::string tname;
  tname += (mode == Mode::Sequential) ? "seq_" : "conc_";
  tname += (test == Test::Read) ? "read_" : (test == Test::Write) ? "write_"
                                                                  : "copy_";
  tname += (blocks == KernelConfig::Single) ? "SB" : "MB";
  return tname;
}

// Return pointer to custom offset (GB)
template <class chunk_t>
inline chunk_t* getCustomPtr(chunk_t* scratchPtr, float startGB)
{
  return reinterpret_cast<chunk_t*>(reinterpret_cast<char*>(scratchPtr) + (static_cast<size_t>(GB * startGB) & 0xFFFFFFFFFFFFF000));
}

inline float computeThroughput(Test test, float result, float chunkSizeGB, int32_t ntests)
{
  // https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
  // Eff_bandwidth (GB/s) = (B_r + B_w) / (~1e9 * Time (s))

  return 1e3 * chunkSizeGB * (float)ntests / result;
}

template <class chunk_t>
inline size_t getBufferCapacity(float chunkSizeGB, int32_t prime)
{
  auto chunkCapacity = (static_cast<size_t>(GB * chunkSizeGB) & 0xFFFFFFFFFFFFF000) / sizeof(chunk_t);
  if (!prime) {
    return chunkCapacity;
  } else {
    return (chunkCapacity % prime == 0) ? (chunkCapacity - 0x1000) : chunkCapacity;
  }
}

inline bool is_prime(const int32_t n)
{
  bool isPrime = true;
  if (n == 0 || n == 1) {
    isPrime = false;
  } else {
    for (int32_t i = 2; i <= sqrt(n); ++i) {
      if (n % i == 0) {
        isPrime = false;
        break;
      }
    }
  }

  return isPrime;
}

namespace o2
{
namespace benchmark
{
struct benchmarkOpts {
  benchmarkOpts() = default;

  int32_t deviceId = 0;
  std::vector<Test> tests = {Test::Read, Test::Write, Test::Copy};
  std::vector<Mode> modes = {Mode::Sequential, Mode::Concurrent};
  std::vector<KernelConfig> pools = {KernelConfig::Single, KernelConfig::Multi};
  std::vector<std::string> dtypes = {"int8_t", "int32_t", "uint64_t"};
  std::vector<std::pair<float, float>> testChunks;
  float chunkReservedGB = 1.f;
  float threadPoolFraction = 1.f;
  float freeMemoryFractionToAllocate = 0.95f;
  int32_t numThreads = -1;
  int32_t numBlocks = -1;
  int32_t kernelLaunches = 1;
  int32_t nTests = 1;
  bool raw = false;
  int32_t streams = 8;
  int32_t prime = 0;
  std::string outFileName = "benchmark_result";
  bool dumpChunks = false;
};

template <class chunk_t>
struct gpuState {
  int32_t getMaxChunks()
  {
    return (double)scratchSize / (chunkReservedGB * GB);
  }

  int32_t getNKernelLaunches() { return iterations; }
  int32_t getStreamsPoolSize() { return streams; }

  // Configuration
  size_t nMaxThreadsPerDimension;
  int32_t iterations;
  int32_t streams;

  float chunkReservedGB; // Size of each partition (GB)

  // General containers and state
  chunk_t* scratchPtr;                             // Pointer to scratch buffer
  size_t scratchSize;                              // Size of scratch area (B)
  std::vector<chunk_t*> partAddrOnHost;            // Pointers to scratch partitions on host vector
  std::vector<std::pair<float, float>> testChunks; // Vector of definitions for arbitrary chunks

  // Static info
  size_t totalMemory;
  size_t nMultiprocessors;
  size_t nMaxThreadsPerBlock;
};

} // namespace benchmark
} // namespace o2

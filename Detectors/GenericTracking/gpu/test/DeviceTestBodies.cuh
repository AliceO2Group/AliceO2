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

/// \file DeviceTestBodies.cuh
/// \brief The device tests' functors (DeviceTestKernels.cu), apart from their
///        launches, so that a kernel unit of the test library includes them
///        alone.

#ifndef GTRK_GPU_TEST_DEVICETESTBODIES_CUH_
#define GTRK_GPU_TEST_DEVICETESTBODIES_CUH_

#include "FlatBodies.cuh"
#include "Platform.cuh"

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/RoadCount.h"

// The flat run's chunk storage, on the host side of its launching unit.
#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#endif

#include "DeviceTestKernels.h"
#include "UniformMaterial.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::test_detail
{

/// rows[i] = trigRow(ys[i], xs[i]).
struct TrigRows {
  const double* ys = nullptr;
  const double* xs = nullptr;
  TrigRow* rows = nullptr;
  GPUdi() void operator()(std::uint32_t i) const { rows[i] = trigRow(ys[i], xs[i]); }
};

/// The elements a listed run generates: every one that emits, and every
/// third of the rest.
struct ListedSynthetic {
  synthetic::Count count;
  GPUdi() bool operator()(std::uint32_t element) const { return count(element) != 0U || element % 3U == 0U; }
};

/// The flat form's synthetic stage:
/// element e's candidates are the rows e * 1000 + k, its context the element
/// itself, which the test checks against the row, so a pair tested with
/// another element's context is caught.
struct FlatSynthetic {
  synthetic::Count counter;
  synthetic::Accept accept;
  std::uint32_t skewElement = ~0U; ///< the element whose fill meets `skew` candidates more than its count
  std::int32_t skew = 0;
  std::uint32_t* contexts = nullptr;
  std::uint32_t sourceBegin = 0U;
  [[nodiscard]] FlatSynthetic walk() const { return *this; }
  [[nodiscard]] GPUdi() std::uint32_t count(std::uint32_t element) const { return counter(element); }
  template <typename Sink>
  GPUdi() void fill(std::uint32_t element, std::uint32_t position, Sink& sink) const
  {
    contexts[position - sourceBegin] = element;
    const std::uint32_t candidates = static_cast<std::uint32_t>(static_cast<std::int32_t>(counter(element)) + (element == skewElement ? skew : 0));
    for (std::uint32_t k = 0; k < candidates; ++k) {
      sink.put((element * 1000U) + k, position);
    }
  }
  [[nodiscard]] GPUdi() std::uint32_t sourceOf(const flat::CandidatePair& pair) const { return pair.key; }
  [[nodiscard]] GPUdi() bool test(std::uint32_t, const flat::CandidatePair& pair) const
  {
    // The pair's candidate index from its element's context: a pair tested
    // with another element's context lands outside that element's count.
    const std::uint32_t element = contexts[pair.key - sourceBegin];
    const std::uint32_t k = pair.row - (element * 1000U);
    return k < counter(element) && accept(pair.row);
  }
  [[nodiscard]] GPUdi() Tracklet emit(std::uint32_t, const flat::CandidatePair& pair, std::uint32_t element) const { return synthetic::syntheticRecord(element, pair.row - (element * 1000U)); }
  /// The chunk's storage on the scratch end of \a arena (the launching unit's host side).
  [[nodiscard]] bool beginChunk(DeviceArena& arena, std::uint32_t begin, std::uint32_t sources, std::uint32_t);
  [[nodiscard]] std::size_t contextBytes(std::uint32_t sources) const { return std::size_t{sources} * sizeof(std::uint32_t); }
  [[nodiscard]] std::size_t pairBytes() const { return 0U; }
};

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
inline bool FlatSynthetic::beginChunk(DeviceArena& arena, std::uint32_t begin, std::uint32_t sources, std::uint32_t)
{
  sourceBegin = begin;
  DeviceSpan<std::uint32_t> storage;
  if (!storage.allocate(arena, std::max(sources, 1U), ArenaEnd::kScratch)) {
    return false;
  }
  contexts = storage.data();
  return true;
}
#endif

/// Every element: the flat run over all of them, as a list.
struct AllElements {
  GPUdi() bool operator()(std::uint32_t) const { return true; }
};

struct PropagateProbe {
  const PropagationProbe* probes;
  PropagationAnswer* answers;
  GPUdi() void operator()(std::uint32_t row) const
  {
    const auto& probe = probes[row];
    auto state = probe.before;
    const auto result = propagate(probe.prop, state, probe.from, probe.to, probe.direction);
    answers[row] = {.after = state, .result = result};
  }
};

struct SelectByMask {
  const std::uint8_t* mask = nullptr;
  GPUdi() bool operator()(std::uint32_t index) const { return mask[index] != 0U; }
};

/// One pass of the chain: value i rises to value i-1 plus one.
struct ChainStep {
  std::uint32_t* values = nullptr;
  std::uint32_t threshold = 0U;
  std::uint32_t* flags = nullptr;
  GPUdi() void operator()(std::uint32_t element) const
  {
    const std::uint32_t index = element + 1U;
    const std::uint32_t previous = *static_cast<const volatile std::uint32_t*>(values + index - 1U);
    if (previous == 0U) {
      return; // not reached yet
    }
    const std::uint32_t raised = previous + 1U;
    if (*static_cast<const volatile std::uint32_t*>(values + index) < raised) {
      o2::gpu::CAMath::AtomicMax(values + index, raised);
      o2::gpu::CAMath::AtomicMax(flags, 1U);
    }
    if (raised > threshold) {
      o2::gpu::CAMath::AtomicMax(flags + 1, 1U);
    }
  }
};

struct CountAtLevel {
  TrackletConstView tracklets;
  TripletConstView triplets;
  const std::uint32_t* offsets = nullptr;
  const std::uint32_t* from = nullptr;
  RoadCounter counts;
  std::uint32_t level = 0U;

  GPUdi() void operator()(std::uint32_t element) const
  {
    if (triplets.level[element] != level) {
      return;
    }
    counts.base(element, tracklets, triplets);
    if (level > 1U) {
      std::uint64_t sum = 0U;
      for (auto edge = offsets[element]; edge < offsets[element + 1U]; ++edge) {
        if (triplets.level[from[edge]] + 1U == level) {
          counts.add(from[edge], sum);
        }
      }
      counts.finish(element, sum);
    }
  }
};

/// `lane_group_script::run` for one item, its group's lanes in step.
struct LaneGroupBody {
  std::uint64_t* folded = nullptr;
  template <typename Group>
  GPUdi() void together(std::uint32_t item, const Group& group) const
  {
    const auto words = lane_group_script::run(group, item);
    const std::uint32_t at = 2U * ((item * Group::kLanes) + group.lane());
    folded[at] = words[0];
    folded[at + 1U] = words[1];
  }
};

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::test_detail

#endif

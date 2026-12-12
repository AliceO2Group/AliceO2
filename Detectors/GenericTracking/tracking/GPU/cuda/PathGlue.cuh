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

/// \file PathGlue.cuh
/// \brief TrackletPaths and TripletPaths on a device: layer sweeps in stream
///        order.

#ifndef GTRK_TRACKING_GPU_PATHGLUE_CUH_
#define GTRK_TRACKING_GPU_PATHGLUE_CUH_

#include "DeviceAlgorithms.cuh"

#include "GenericTracking/Tracking/GPU/DeviceStageOutput.h"
#include "GenericTracking/Tracking/TrackletPaths.h"
#include "GenericTracking/Tracking/Triplet.h"

#include "GPUCommonAlgorithm.h"

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue
{

/// The path bounds of a slice on the device, in the caller's scope: per
/// element its prefix and suffix, and each layer's first permuted element and
/// first kept triplet.
struct DevicePathBounds {
  DeviceSpan<std::uint8_t> prefix;
  DeviceSpan<std::uint8_t> suffix;
  DeviceSpan<std::uint32_t> layerElements; ///< per layer, the first permuted element whose tracklet starts on it or after
  DeviceSpan<std::uint32_t> layerTriplets; ///< canonical triplet ranges for ordered neighbour generation
  [[nodiscard]] TrackletPathBounds view(std::uint32_t minClusters) const { return {prefix.data(), suffix.data(), minClusters}; }
  [[nodiscard]] bool allocate(DeviceArena& arena, std::uint32_t count) { return prefix.allocate(arena, count) && suffix.allocate(arena, count); }
};

namespace path_detail
{
using Index = std::uint32_t;

struct InitializePrefix {
  Index* prefix;
  GPUdi() void operator()(Index element) const { prefix[element] = 1U; }
};

struct PackPrefix {
  const Index* prefix;
  std::uint8_t* packed;
  GPUdi() void operator()(Index element) const { packed[element] = static_cast<std::uint8_t>(prefix[element]); }
};

/// One step of TrackletPaths::build's forward (prefix) and reverse (suffix)
/// sweeps together, which share no array: the first `forwardSize` threads the
/// source elements of \a forward, the rest those of \a reverse.
template <DetectorLayout Det>
struct MeasurementPaths {
  TrackletConstView tracklets;
  const Index* offsets = nullptr;
  LayerRowMap<Det> sources;
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  LayerID forward = 0;
  Index forwardSize = 0U;
  LayerID reverse = 0;
  Index* prefix = nullptr;
  std::uint8_t* suffix = nullptr;
  GPUdi() void operator()(Index local) const
  {
    if (local < forwardSize) {
      raiseTargetPrefixes(*parameters, sources, tracklets, offsets, sources.offsets[forward] + local, prefix);
    } else {
      const Index element = sources.offsets[reverse] + (local - forwardSize);
      const TrackletPathBounds partial{.prefix = nullptr, .suffix = suffix, .minClusters = 0U};
      suffix[element] = static_cast<std::uint8_t>(measurementPathSuffix(partial, *parameters, sources, tracklets, offsets, reverse, element));
    }
  }
};

template <DetectorLayout Det>
struct InitializeTriplets {
  TrackletConstView tracklets;
  const IterationParameters<Det>* GPUrestrict() parameters;
  Index* prefix; ///< the scratch's wide prefix, for the forward sweep's atomic maxima
  std::uint8_t* suffix;
  Index trackletCount;
  const Index* trackletOffsets;
  const Index* permutation;
  Index firstCount;
  std::array<Index, LayerRowMap<Det>::kLayerCount + 1U> sourceOffsets;
  Index* firstRanges;
  GPUdi() void operator()(Index edge) const
  {
    if (edge < sourceOffsets.size()) {
      const Index first = trackletOffsets[sourceOffsets[edge]];
      firstRanges[edge] = o2::gpu::CAAlgo::partitionPoint(Index{0U}, firstCount, [&](Index index) { return permutation[index] < first; });
    }
    if (edge >= trackletCount) {
      return;
    }
    startTripletPath(*parameters, tracklets, edge, prefix, suffix);
  }
};

// Dynamic ranges are read on the device, without downloading layer counts.
// One step of both sweeps, which share no array, over a layer's permuted
// elements, one thread each: blockIdx.y 0 the forward sweep on \a forward,
// each triplet raising its second tracklet's prefix (wide atomics; every
// triplet ending on the element's tracklet starts on an earlier layer of the
// order); 1 the reverse sweep on \a reverse, one writer per element (the end
// index is not built yet). A template, as every kernel of a header.
template <typename = void>
GPUg() void GTRK_KERNEL_BOUNDS tripletPathsKernel(TripletConstView triplets, const Index* GPUrestrict() permutation, const Index* GPUrestrict() tripletOffsets, const Index* GPUrestrict() firstRanges, LayerID forward, LayerID reverse, Index* prefix, std::uint8_t* suffix)
{
  const bool isForward = blockIdx.y == 0U;
  const LayerID layer = isForward ? forward : reverse;
  const Index begin = firstRanges[layer];
  const Index end = firstRanges[layer + 1U];
  const Index stride = blockDim.x * gridDim.x;
  for (Index local = blockIdx.x * blockDim.x + threadIdx.x; local < end - begin; local += stride) {
    const Index element = begin + local;
    const Index first = permutation[element];
    if (isForward) {
      const Index length = prefix[first] + 1U;
      for (Index edge = tripletOffsets[element]; edge < tripletOffsets[element + 1U]; ++edge) {
        atomicMax(prefix + triplets.second[edge], length);
      }
    } else {
      std::uint32_t length = suffix[first];
      for (Index edge = tripletOffsets[element]; edge < tripletOffsets[element + 1U]; ++edge) {
        length = extendedSuffix(length, suffix[triplets.second[edge]]);
      }
      suffix[first] = static_cast<std::uint8_t>(length);
    }
  }
}

/// The triplets of each permuted element on a triplet path
/// (`TripletPaths::onPath`).
struct CountOnPath {
  TripletConstView triplets;
  const Index* offsets;
  TrackletPathBounds paths;
  Index elements;
  Index* counts;
  GPUdi() void operator()(Index element) const
  {
    Index kept = 0U;
    if (element < elements) {
      for (Index edge = offsets[element]; edge < offsets[element + 1U]; ++edge) {
        kept += paths.onPath(triplets.first[edge], triplets.second[edge]) ? 1U : 0U;
      }
    }
    counts[element] = kept;
  }
};

struct OnPath {
  TripletConstView triplets;
  TrackletPathBounds paths;
  GPUdi() bool operator()(Index edge) const { return paths.onPath(triplets.first[edge], triplets.second[edge]); }
};

struct LayerTriplets {
  const Index* layerElements;
  const Index* offsets;
  Index* layerTriplets;
  GPUdi() void operator()(Index layer) const { layerTriplets[layer] = offsets[layerElements[layer]]; }
};
} // namespace path_detail

/// TrackletPaths::build on the device: per source element of the slice,
/// stream-ordered layer sweeps, no host synchronisation or transfer between
/// layers. The prefix's maxima are 32-bit atomics on the scratch end, packed
/// to bytes at the end.
template <DetectorLayout Det>
[[nodiscard]] StageStatus trackletPaths(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, const IterationParameters<Det>* parameters, const LayerRowMap<Det>& sources, TrackletConstView tracklets, const std::uint32_t* offsets, DevicePathBounds& bounds)
{
  static_assert(maxChainLayers<Det> <= 255U);
  const auto count = sources.size();
  if (!bounds.allocate(arena, count)) {
    return StageStatus::kOutOfMemory;
  }
  if (count == 0U) {
    return StageStatus::kComplete;
  }
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<std::uint32_t> prefix;
  if (!prefix.allocate(arena, count, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, count, path_detail::InitializePrefix{prefix.data()});
  // Step i of the forward sweep (order[i]) and of the reverse sweep
  // (order[n - 1 - i]) in one launch; each sees its own earlier steps done.
  const auto& order = layerDepthGroups<Det>.order;
  for (std::uint32_t step = 0; step < order.size(); ++step) {
    const LayerID forward = order[step];
    const LayerID reverse = order[order.size() - 1U - step];
    const auto forwardSize = static_cast<std::uint32_t>(sources.ranges[forward].size());
    const auto size = forwardSize + static_cast<std::uint32_t>(sources.ranges[reverse].size());
    algorithms::forEach(runtime, stream, size, path_detail::MeasurementPaths<Det>{tracklets, offsets, sources, parameters, forward, forwardSize, reverse, prefix.data(), bounds.suffix.data()});
  }
  algorithms::forEach(runtime, stream, count, path_detail::PackPrefix{prefix.data(), bounds.prefix.data()});
  return StageStatus::kComplete;
}

/// TripletPaths::build on the device, from the triplets alone, before their
/// end index: per tracklet its prefix and suffix, and each layer's range of
/// \a permutation (the triplet stage's first tracklets, in tracklet order) in
/// `layerElements`.
template <DetectorLayout Det>
[[nodiscard]] StageStatus tripletPaths(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, const IterationParameters<Det>* parameters, const LayerRowMap<Det>& sources, TrackletConstView tracklets, std::uint32_t trackletCount, const std::uint32_t* trackletOffsets, TripletConstView triplets, const std::uint32_t* tripletOffsets, const std::uint32_t* permutation, std::uint32_t firstCount, DevicePathBounds& bounds)
{
  static_assert(maxChainLayers<Det> <= 255U);
  constexpr auto kBoundaries = static_cast<std::uint32_t>(LayerRowMap<Det>::kLayerCount + 1U);
  if (!bounds.allocate(arena, trackletCount) || !bounds.layerElements.allocate(arena, kBoundaries) || !bounds.layerTriplets.allocate(arena, kBoundaries)) {
    return StageStatus::kOutOfMemory;
  }
  if (trackletCount == 0U) {
    return StageStatus::kComplete;
  }
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<std::uint32_t> prefix;
  if (!prefix.allocate(arena, trackletCount, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  // Each layer's range of the permutation, worked out in the initialisation's
  // launch, once per boundary.
  algorithms::forEach(runtime, stream, std::max(trackletCount, kBoundaries), path_detail::InitializeTriplets<Det>{tracklets, parameters, prefix.data(), bounds.suffix.data(), trackletCount, trackletOffsets, permutation, firstCount, sources.offsets, bounds.layerElements.data()});
  // Grid-stride loops cover skewed layer populations without a count readback.
  const auto shape = launchFor(std::max(1U, firstCount / LayerRowMap<Det>::kLayerCount));
  // Step i of the forward sweep (order[i]) and of the reverse sweep
  // (order[n - 1 - i]) in one launch, a direction per grid row; a layer
  // without sources has an empty range of the permutation.
  const auto empty = [&](LayerID layer) { return sources.offsets[layer] == sources.offsets[layer + 1U]; };
  const auto& order = layerDepthGroups<Det>.order;
  for (std::uint32_t step = 0; step < order.size(); ++step) {
    const LayerID forward = order[step];
    const LayerID reverse = order[order.size() - 1U - step];
    if (empty(forward) && empty(reverse)) {
      continue;
    }
    path_detail::tripletPathsKernel<><<<dim3{shape.blocks, 2U}, shape.threads, 0U, nativeStream(runtime, stream)>>>(triplets, permutation, tripletOffsets, bounds.layerElements.data(), forward, reverse, prefix.data(), bounds.suffix.data());
    checkLaunch();
  }
  algorithms::forEach(runtime, stream, trackletCount, path_detail::PackPrefix{prefix.data(), bounds.prefix.data()});
  return StageStatus::kComplete;
}

/// \a triplets kept where they are on a triplet path of \a paths, in arena
/// order, into \a kept with their elements' counts and offsets, and the
/// bounds' layer ranges of triplets moved to them: the host's filter before
/// the place (`Tracker::OnPathTriplets`). One readback, the kept count.
[[nodiscard]] inline StageStatus onPathTriplets(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, TrackletPathBounds paths, const DeviceStageOutput<TripletT>& triplets, DeviceStageOutput<TripletT>& kept, DevicePathBounds& bounds)
{
  const auto elements = triplets.elementCount();
  if (!kept.prepare(arena, elements)) {
    return StageStatus::kOutOfMemory;
  }
  const TripletConstView view = triplets.view();
  algorithms::forEach(runtime, stream, elements + 1U, path_detail::CountOnPath{view, triplets.offsets().data(), paths, elements, kept.counts().data()});
  auto status = algorithms::exclusiveScan(runtime, arena, stream, std::as_const(kept.counts()).data(), kept.offsets().data(), elements + 1U);
  if (status != StageStatus::kComplete) {
    return status;
  }
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<std::uint32_t> indices;
  std::uint32_t total = 0U;
  status = algorithms::selectIndices(runtime, arena, stream, triplets.size(), path_detail::OnPath{view, paths}, indices, total, ArenaEnd::kScratch);
  if (status != StageStatus::kComplete) {
    return status;
  }
  if (!kept.allocateOutput(arena, total)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, total, algorithms::GatherColumns<TripletConstView, DeviceColumns<TripletT>::View>{view, indices.data(), kept.view()});
  kept.setSize(total);
  algorithms::forEach(runtime, stream, static_cast<std::uint32_t>(bounds.layerElements.size()), path_detail::LayerTriplets{bounds.layerElements.data(), kept.offsets().data(), bounds.layerTriplets.data()});
  return StageStatus::kComplete;
}
} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue

#endif // GTRK_TRACKING_GPU_PATHGLUE_CUH_

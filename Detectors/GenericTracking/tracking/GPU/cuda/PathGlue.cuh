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
#include "PathBodies.cuh"

#include "GenericTracking/Tracking/GPU/DeviceStageOutput.h"
#include "GenericTracking/Tracking/TrackletPaths.h"
#include "GenericTracking/Tracking/Triplet.h"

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
  const std::uint32_t threads = std::max(1U, firstCount / LayerRowMap<Det>::kLayerCount);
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
    algorithms::launchGrid(runtime, stream, threads, 2U, path_detail::TripletPaths{triplets, permutation, tripletOffsets, bounds.layerElements.data(), forward, reverse, prefix.data(), bounds.suffix.data()});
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
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<std::uint32_t> indices;
  std::uint32_t total = 0U;
  const auto status = algorithms::selectOfElements(runtime, arena, stream, triplets.offsets().data(), elements, triplets.size(), path_detail::OnPath{view, paths}, kept.counts().data(), kept.offsets().data(), indices, total);
  if (status != StageStatus::kComplete) {
    return status;
  }
  if (!kept.allocateOutput(arena, total)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, total, algorithms::GatherColumns<TripletConstView, DeviceColumns<TripletT>::View>{view, indices.data(), kept.view()});
  kept.setSize(total);
  algorithms::forEach(runtime, stream, static_cast<std::uint32_t>(bounds.layerElements.size()), algorithms::Gather<std::uint32_t>{.from = kept.offsets().data(), .indices = bounds.layerElements.data(), .to = bounds.layerTriplets.data()});
  return StageStatus::kComplete;
}
} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue

#endif // GTRK_TRACKING_GPU_PATHGLUE_CUH_

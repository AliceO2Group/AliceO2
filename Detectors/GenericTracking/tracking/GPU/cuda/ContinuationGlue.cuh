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

/// \file ContinuationGlue.cuh
/// \brief The tracklets that can be on a triplet path of the iteration's
///        minClusters (TrackletContinuations.h), on a device.
///
/// Forward, while the flat run makes them: the layers in parts
/// (`continuationParts`), before each part the windows of the tracklets made
/// so far into its layers (`sourceWindows`), which the run's test reads.
/// Backward, on the sorted tracklets: a sweep over the layers from the
/// deepest, then the kept ones gathered (`continuedTracklets`).
///
/// Included by the .cu that instantiates a tracker, in the backend's
/// namespace.

#ifndef GTRK_TRACKING_GPU_CONTINUATIONGLUE_CUH_
#define GTRK_TRACKING_GPU_CONTINUATIONGLUE_CUH_

#include "ContinuationBodies.cuh"
#include "DeviceAlgorithms.cuh"

#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceStageOutput.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LayerRowMap.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/TrackletContinuations.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue
{

/// Adjacent layers whose sources' tracklets are made together.
struct ContinuationPart {
  std::uint32_t firstLayer = 0U;
  std::uint32_t endLayer = 0U;
  std::uint64_t layers = 0U;  ///< a bit per layer of it
  std::uint64_t reached = 0U; ///< and per target layer of its out-links
  std::uint32_t slots = 0U;   ///< the most out-links of one of them that may not start a path
};

/// The parts of an iteration in the order they are made: first the layers
/// whose out-links may all start a path, which need no window, then the others
/// by depth, so that every tracklet into a layer is there before the layer's
/// own. Adjacent layers that need nothing of each other are one part.
template <DetectorLayout Det>
[[nodiscard]] std::vector<ContinuationPart> continuationParts(const IterationParameters<Det>& parameters, const LinkPathEnds<Det>& ends)
{
  static_assert(IterationParameters<Det>::kLayerCount <= 64U);
  std::vector<ContinuationPart> parts;
  const auto add = [&](std::uint32_t layer, bool joined) {
    if (!joined || parts.empty() || parts.back().endLayer != layer) {
      parts.push_back({.firstLayer = layer, .endLayer = layer});
    }
    auto& part = parts.back();
    part.endLayer = layer + 1U;
    part.layers |= std::uint64_t{1U} << layer;
    for (auto out = parameters.outLinkOffsets[layer]; out < parameters.outLinkOffsets[layer + 1U]; ++out) {
      part.reached |= std::uint64_t{1U} << parameters.linkTargets[parameters.outLinkIndices[out]];
    }
    part.slots = std::max(part.slots, ends.slots[layer]);
  };
  for (std::uint32_t layer = 0U; layer < IterationParameters<Det>::kLayerCount; ++layer) {
    if (ends.slots[layer] == 0U) {
      add(layer, true);
    }
  }
  constexpr auto groups = layerDepthGroups<Det>;
  for (std::uint32_t group = 0U; group < groups.count; ++group) {
    bool joined = false;
    for (auto at = groups.groups[group]; at < groups.groups[group + 1U]; ++at) {
      if (ends.slots[groups.order[at]] != 0U) {
        add(groups.order[at], joined);
        joined = true;
      }
    }
  }
  return parts;
}

/// The windows of the tracklets in \a chunks into the layers of \a part, of a
/// frame of \a rows measurements, into \a into, whose link arrays the caller
/// has set; the storage in the caller's scratch scope. A readback for each
/// chunk, its tracklets into those layers, counted into \a readbacks.
template <DetectorLayout Det>
[[nodiscard]] StageStatus sourceWindows(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, const ContinuationWindows<Det>& windows, std::span<const DeviceColumns<TrackletT>> chunks, const ContinuationPart& part, std::uint32_t rows, SourceWindows& into, std::uint32_t& readbacks)
{
  into.count = 0U;
  into.slotsPerRow = part.slots;
  // The tracklets into the part's layers, listed on the base end: beside the
  // chunks, which stay, and below what this call leaves on the scratch end.
  auto lists = arena.scope();
  std::vector<DeviceSpan<std::uint32_t>> listed(chunks.size());
  std::vector<std::uint32_t> listedCounts(chunks.size());
  std::uint64_t entries = 0U;
  for (std::uint32_t k = 0U; k < listed.size(); ++k) {
    const TrackletConstView tracklets = chunks[k].view();
    const auto status = algorithms::selectIndices(runtime, arena, stream, chunks[k].size(), continuation_detail::IntoLayers{.links = tracklets.link, .linkTargets = windows.parameters->linkTargets, .layers = part.layers}, listed[k], listedCounts[k]);
    if (status != StageStatus::kComplete) {
      return status;
    }
    readbacks += chunks[k].size() != 0U ? 1U : 0U;
    entries += std::uint64_t{listedCounts[k]} * part.slots;
  }
  const std::uint64_t numbers = std::uint64_t{rows} * part.slots;
  // The sort's item count is an int on CUB and hipCUB.
  if (entries > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) || numbers >= std::numeric_limits<std::uint32_t>::max()) {
    return StageStatus::kIndexOverflow;
  }
  if (entries == 0U) {
    return StageStatus::kComplete;
  }
  const auto count = static_cast<std::uint32_t>(entries);
  const auto none = static_cast<std::uint32_t>(numbers);
  DeviceSpan<std::uint64_t> keys;
  DeviceSpan<std::uint64_t> reaches;
  if (!keys.allocate(arena, count, ArenaEnd::kScratch) || !reaches.allocate(arena, count, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<std::uint64_t> addedKeys;
  DeviceSpan<std::uint64_t> addedReaches;
  DeviceSpan<std::uint64_t> sortedReaches;
  if (!addedKeys.allocate(arena, count, ArenaEnd::kScratch) || !addedReaches.allocate(arena, count, ArenaEnd::kScratch) || !sortedReaches.allocate(arena, count, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  std::uint32_t at = 0U;
  for (std::uint32_t k = 0U; k < listed.size(); ++k) {
    algorithms::forEach(runtime, stream, listedCounts[k], continuation_detail::AddWindows<Det>{.windows = windows, .tracklets = chunks[k].view(), .listed = std::as_const(listed[k]).data(), .slotsPerRow = part.slots, .none = none, .keys = addedKeys.data() + at, .reaches = addedReaches.data() + at});
    at += listedCounts[k] * part.slots;
  }
  StageStatus status = algorithms::sortPairs(runtime, arena, stream, std::as_const(addedKeys).data(), keys.data(), std::as_const(addedReaches).data(), sortedReaches.data(), count, 32 + algorithms::keyBits(none));
  if (status == StageStatus::kComplete) {
    status = algorithms::inclusiveScan(runtime, arena, stream, std::as_const(sortedReaches).data(), reaches.data(), count, algorithms::MaxOf{});
  }
  into.keys = keys.data();
  into.reaches = reaches.data();
  into.count = count;
  return status;
}

/// Of the sorted tracklets \a made, those whose link may end a path or with a
/// kept tracklet out of their target in their window: their counts and offsets
/// into \a kept, prepared for the same elements, and their columns, in the same
/// order, into \a columns. \a ends, \a parameters and \a sources on the host,
/// \a windows' on the device. The storage in the caller's scratch scope; its
/// readbacks, the layers' first tracklets and the kept count, counted into
/// \a readbacks.
template <DetectorLayout Det>
[[nodiscard]] StageStatus continuedTracklets(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, const ContinuationWindows<Det>& windows, const LinkPathEnds<Det>& ends, const IterationParameters<Det>& parameters, const DeviceStageOutput<TrackletT>& made, DeviceStageOutput<TrackletT>& kept, DeviceColumns<TrackletT>& columns, std::uint32_t& readbacks)
{
  constexpr auto kBoundaries = static_cast<std::uint32_t>(LayerRowMap<Det>::kLayerCount + 1U);
  const std::uint32_t count = made.size();
  const std::uint32_t elements = made.elementCount();
  const TrackletConstView tracklets = made.view();
  const std::uint32_t* const offsets = made.offsets().data();
  DeviceSpan<std::uint8_t> flags;
  DeviceSpan<std::uint32_t> layerTracklets;
  if (!flags.allocate(arena, count, ArenaEnd::kScratch) || !layerTracklets.allocate(arena, kBoundaries, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  runtime.fill(flags.data(), 1U, count, stream);
  algorithms::forEach(runtime, stream, kBoundaries, algorithms::Gather<std::uint32_t>{.from = offsets, .indices = windows.sources->offsets.data(), .to = layerTracklets.data()});
  std::array<std::uint32_t, kBoundaries> first{};
  download(layerTracklets, first.data(), kBoundaries, stream);
  stream.synchronize();
  ++readbacks;
  // From the deepest layer: a target's flags are final before a source's.
  const auto& order = layerDepthGroups<Det>.order;
  for (auto step = static_cast<std::uint32_t>(order.size()); step-- > 0U;) {
    const LayerID layer = order[step];
    const auto* const links = parameters.outLinkIndices;
    if (std::any_of(links + parameters.outLinkOffsets[layer], links + parameters.outLinkOffsets[layer + 1U], [&](auto link) { return !ends.mayEnd[link]; })) {
      algorithms::forEach(runtime, stream, first[layer + 1U] - first[layer], continuation_detail::KeepContinued<Det>{.windows = windows, .tracklets = tracklets, .offsets = offsets, .first = first[layer], .kept = flags.data()});
    }
  }
  DeviceSpan<std::uint32_t> indices;
  std::uint32_t total = 0U;
  const auto status = algorithms::selectOfElements(runtime, arena, stream, offsets, elements, count, algorithms::NonZero<std::uint8_t>{std::as_const(flags).data()}, kept.counts().data(), kept.offsets().data(), indices, total);
  if (status != StageStatus::kComplete) {
    return status;
  }
  readbacks += count != 0U ? 1U : 0U;
  if (!columns.allocate(arena, total, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, total, algorithms::GatherColumns<TrackletConstView, DeviceColumns<TrackletT>::View>{.from = tracklets, .indices = std::as_const(indices).data(), .to = columns.view()});
  return StageStatus::kComplete;
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue

#endif // GTRK_TRACKING_GPU_CONTINUATIONGLUE_CUH_

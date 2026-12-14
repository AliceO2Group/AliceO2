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

/// \file TrackletContinuations.h
/// \brief Which tracklets can be on a triplet path of the iteration's
///        minClusters: each one, unless its link may start such a path, inside
///        the triplet stage's dip-angle window of a kept tracklet into its
///        source (tested as it is made), and, unless its link may end one, with
///        a kept tracklet out of its target inside its own window (tested on
///        the staged tracklets).

#ifndef GTRK_TRACKING_TRACKLETCONTINUATIONS_H_
#define GTRK_TRACKING_TRACKLETCONTINUATIONS_H_

#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LayerRowMap.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackletSort.h"
#include "GenericTracking/Tracking/TripletCut.h"
#include "GenericTracking/Tracking/TripletWindow.h"

#include "GPUCommonDef.h"

#include <array>
#include <cstdint>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/TrackletPaths.h"

#include <algorithm>
#include <memory>
#include <memory_resource>
#include <utility>
#include <vector>
#endif

namespace o2::gtrk
{

/// Per link of an iteration, whether a triplet path of its minClusters
/// measurements may start or end with a tracklet on it: from the iteration's
/// links alone, so a bound on any slice's paths (`TrackletPaths`). A path
/// starting on the link holds at most the source and the target's longest
/// chain of links to a layer where a road may end; one ending on it at most
/// the target and the source's longest chain of links into it.
template <DetectorLayout Det>
struct LinkPathEnds {
  static constexpr std::uint32_t kLinkCount = IterationParameters<Det>::kLinkCount;
  static constexpr std::uint32_t kLayerCount = IterationParameters<Det>::kLayerCount;
  std::array<bool, kLinkCount> mayStart{};
  std::array<bool, kLinkCount> mayEnd{};
  /// A link that may not start a path: its number among its source layer's
  /// out-links that may not (the windows' slot); per layer their count.
  std::array<std::uint32_t, kLinkCount> slot{};
  std::array<std::uint32_t, kLayerCount> slots{};
  /// Whether no tracklet can be removed: every link may start and end a path.
  bool open = true;
};

/// A slice's tracklets' windows on their targets' out-links, the triplet
/// stage's own (TripletWindow.h), on the host or a device.
template <DetectorLayout Det>
struct ContinuationWindows {
  using Index = StageRows::Index;
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const LinkPathEnds<Det>* ends = nullptr;
  const LayerRowMap<Det>* sources = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const TripletTargetBounds* targetBounds = nullptr; ///< per layer

  /// \a body(layer, slot, window) for tracklet \a at of \a tracklets on each
  /// out-link of its target, on \a layer, that may not start a path; none
  /// where the target is no source of the slice.
  template <typename Tracklets, typename Body>
  GPUhdi() GPUAlwaysInline() void forEach(const Tracklets& tracklets, Index at, const Body& body) const
  {
    const std::uint32_t link = tracklets.link[at];
    const LayerID layer = parameters->linkTargets[link];
    if (ends->slots[layer] == 0U || !sources->contains(layer, tracklets.target[at])) {
      return;
    }
    const auto terms = termsOf(link, tracklets.source[at], tracklets.target[at]);
    for (auto out = parameters->outLinkOffsets[layer]; out < parameters->outLinkOffsets[layer + 1U]; ++out) {
      const std::uint32_t second = parameters->outLinkIndices[out];
      if (!ends->mayStart[second]) {
        body(layer, ends->slot[second], tripletWindowEdges(*parameters, terms, second, tracklets.lambda[at], targetBounds));
      }
    }
  }

  /// Whether a tracklet out of the target of tracklet \a at of \a tracklets
  /// lies in its window on that link and is kept. \a segmentOf(element): that
  /// source's tracklets, `count` rows of `columns` from `first` in the sort's
  /// order; \a kept(segment, row) whether one of them is.
  template <typename Tracklets, typename SegmentOf, typename Kept>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool continued(const Tracklets& tracklets, Index at, const SegmentOf& segmentOf, const Kept& kept) const
  {
    const std::uint32_t link = tracklets.link[at];
    const LayerID layer = parameters->linkTargets[link];
    if (!sources->contains(layer, tracklets.target[at])) {
      return false;
    }
    const auto middle = segmentOf(sources->element(layer, tracklets.target[at]));
    if (middle.count == 0U) {
      return false;
    }
    const auto terms = termsOf(link, tracklets.source[at], tracklets.target[at]);
    for (auto out = parameters->outLinkOffsets[layer]; out < parameters->outLinkOffsets[layer + 1U]; ++out) {
      const std::uint32_t second = parameters->outLinkIndices[out];
      const auto scan = tripletWindowScan(middle.columns, middle.first, middle.first + middle.count, second, [&] { return tripletWindowEdges(*parameters, terms, second, tracklets.lambda[at], targetBounds); });
      for (Index row = scan.begin; row < scan.end && middle.columns.lambda[row] <= scan.high; ++row) {
        if (kept(middle, row)) {
          return true;
        }
      }
    }
    return false;
  }

 private:
  [[nodiscard]] GPUhdi() GPUAlwaysInline() TripletFirstTerms<Det> termsOf(std::uint32_t link, Index source, Index target) const
  {
    const auto columns = frame->measurements();
    const PairPoint first = pairPointAt(columns, source);
    const PairPoint middle = pairPointAt(columns, target);
    std::uint32_t middlePhi = 0U;
    Scalar middleSecond = 0.F;
    const auto material = tripletWindowMaterial(*parameters, link, first, middle, middlePhi, middleSecond);
    return tripletWindowTerms(*parameters, material, middlePhi, middleSecond, first, middle);
  }
};

#ifndef GPUCA_GPUCODE_COMPILEKERNELS

template <DetectorLayout Det>
[[nodiscard]] LinkPathEnds<Det> linkPathEnds(const IterationParameters<Det>& parameters)
{
  constexpr auto groups = layerDepthGroups<Det>;
  std::array<std::uint32_t, IterationParameters<Det>::kLayerCount> suffix{};
  std::array<std::uint32_t, IterationParameters<Det>::kLayerCount> prefix{};
  // Every link goes to a larger depth: going back, the targets' suffixes are
  // final first; going forward, the sources' prefixes.
  for (auto group = groups.count; group-- > 0U;) {
    for (auto at = groups.groups[group]; at < groups.groups[group + 1U]; ++at) {
      const LayerID layer = groups.order[at];
      std::uint32_t length = roadMayEnd(parameters.roadEndLayers, layer) ? 1U : 0U;
      for (auto out = parameters.outLinkOffsets[layer]; out < parameters.outLinkOffsets[layer + 1U]; ++out) {
        length = extendedSuffix(length, suffix[parameters.linkTargets[parameters.outLinkIndices[out]]]);
      }
      suffix[layer] = length;
    }
  }
  for (std::uint32_t group = 0U; group < groups.count; ++group) {
    for (auto at = groups.groups[group]; at < groups.groups[group + 1U]; ++at) {
      const LayerID layer = groups.order[at];
      std::uint32_t length = 1U;
      for (auto in = parameters.inLinkOffsets[layer]; in < parameters.inLinkOffsets[layer + 1U]; ++in) {
        length = std::max(length, prefix[parameters.linkSources[parameters.inLinkIndices[in]]] + 1U);
      }
      prefix[layer] = length;
    }
  }
  LinkPathEnds<Det> ends;
  const auto minClusters = static_cast<std::int64_t>(parameters.minClusters);
  for (std::uint32_t link = 0U; link < LinkPathEnds<Det>::kLinkCount; ++link) {
    const LayerID source = parameters.linkSources[link];
    const LayerID target = parameters.linkTargets[link];
    ends.mayStart[link] = suffix[target] != 0U && std::int64_t{suffix[target]} + 1 >= minClusters;
    ends.mayEnd[link] = roadMayEnd(parameters.roadEndLayers, target) && std::int64_t{prefix[source]} + 1 >= minClusters;
  }
  for (std::uint32_t layer = 0U; layer < IterationParameters<Det>::kLayerCount; ++layer) {
    for (auto out = parameters.outLinkOffsets[layer]; out < parameters.outLinkOffsets[layer + 1U]; ++out) {
      const auto link = parameters.outLinkIndices[out];
      ends.open = ends.open && ends.mayStart[link] && ends.mayEnd[link];
      if (!ends.mayStart[link]) {
        ends.slot[link] = ends.slots[layer]++;
      }
    }
  }
  return ends;
}

/// The host's continuation windows of a slice and its staged tracklets' flags.
///
/// Forward, as the tracklets are made depth by depth: each kept tracklet adds
/// its windows on its target's out-links that may not start a path, and before
/// a depth group is made the windows into its layers are merged, per source and
/// out-link, into disjoint intervals; a tracklet on such a link is made only in
/// one (`covers`).
///
/// Backward, on the staged tracklets numbered in their raw order
/// (`CpuStage::Staged`): which are kept.
class TrackletContinuations
{
 public:
  using Index = StageRows::Index;

  /// A window on a source's out-link: the source and slot as \a key (the
  /// source's number in its layer times the layer's slots, plus the slot), its
  /// edges as the sort orders dips (`trackletLambdaKey`), so that an edge or a
  /// dip it makes 0 (a denormal) never leaves a window the triplet stage's
  /// search has it in.
  struct Window {
    Index key = 0U;
    std::uint32_t low = 0U;
    std::uint32_t high = 0U;
  };

  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mPool = std::move(pool);
    clearStorage();
  }

  void clearStorage() noexcept
  {
    for (auto& layers : mAdded) {
      for (auto& added : layers) {
        deepVectorClear(added, mPool.get());
      }
    }
    for (auto& layer : mMerged) {
      deepVectorClear(mPool.get(), layer.offsets, layer.ends, layer.windows);
    }
    deepVectorClear(mKept, mPool.get());
  }

  /// No window yet, for \a threads threads and \a layers layers: those of a
  /// run that failed are given back.
  void beginWindows(std::uint32_t threads, std::uint32_t layers)
  {
    clearStorage();
    mAdded.resize(threads);
    for (auto& added : mAdded) {
      while (added.size() < layers) {
        added.emplace_back(std::pmr::polymorphic_allocator<Window>{mPool.get()});
      }
    }
    mMerged.resize(layers);
  }

  /// Add a window of \a key into \a layer, from arena thread \a thread.
  void add(std::uint32_t thread, LayerID layer, Index key, const DipWindow& window)
  {
    // A window whose edges are not ordered holds nothing: a walk from its low
    // edge takes no candidate.
    if (window.low <= window.high) {
      mAdded[thread][layer].push_back({.key = key, .low = trackletLambdaKey(window.low), .high = trackletLambdaKey(window.high)});
    }
  }

  /// The windows into \a layer with \a keys keys merged: each key's sorted by
  /// their low edge and joined where they overlap or touch. The added ones are
  /// given back.
  template <typename ForEach>
  void merge(LayerID layer, Index keys, const ForEach& forEach)
  {
    auto& merged = mMerged[layer];
    resizeBoundedVector(merged.offsets, keys + 1U, mPool.get());
    resizeBoundedVector(merged.ends, keys, mPool.get());
    std::ranges::fill(merged.offsets, Index{0U});
    Index total = 0U;
    for (const auto& added : mAdded) {
      for (const auto& window : added[layer]) {
        ++merged.offsets[window.key + 1U];
      }
      total += static_cast<Index>(added[layer].size());
    }
    for (Index key = 0U; key < keys; ++key) {
      merged.offsets[key + 1U] += merged.offsets[key];
      merged.ends[key] = merged.offsets[key];
    }
    resizeBoundedVector(merged.windows, total, mPool.get());
    for (auto& added : mAdded) {
      for (const auto& window : added[layer]) {
        merged.windows[merged.ends[window.key]++] = window;
      }
      deepVectorClear(added[layer], mPool.get());
    }
    forEach(keys, [&](Index key) {
      const auto first = merged.windows.begin() + merged.offsets[key];
      const auto last = merged.windows.begin() + merged.ends[key];
      std::sort(first, last, [](const Window& a, const Window& b) { return a.low < b.low; });
      auto out = first;
      for (auto in = first; in != last; ++in) {
        if (out != first && in->low <= (out - 1)->high) {
          (out - 1)->high = std::max((out - 1)->high, in->high);
        } else {
          *out++ = *in;
        }
      }
      merged.ends[key] = static_cast<Index>(out - merged.windows.begin());
    });
  }

  /// Give back \a layer's merged windows.
  void release(LayerID layer)
  {
    auto& merged = mMerged[layer];
    deepVectorClear(mPool.get(), merged.offsets, merged.ends, merged.windows);
  }

  /// Whether \a lambda lies in a merged window of \a key on \a layer.
  [[nodiscard]] bool covers(LayerID layer, Index key, Scalar lambda) const
  {
    const auto& merged = mMerged[layer];
    const auto first = merged.windows.begin() + merged.offsets[key];
    const auto last = merged.windows.begin() + merged.ends[key];
    const auto dip = trackletLambdaKey(lambda);
    // The last window starting at or below the dip; the windows are disjoint,
    // so it is the one that may hold it.
    const auto after = std::upper_bound(first, last, dip, [](std::uint32_t value, const Window& window) { return value < window.low; });
    return after != first && (after - 1)->high >= dip;
  }

  /// \a records staged, every one kept.
  template <typename ForEach>
  void prepare(Index records, const ForEach& forEach)
  {
    resizeBoundedVector(mKept, records, mPool.get());
    forEach(records, [&](Index at) { mKept[at] = 1U; });
  }

  [[nodiscard]] bool kept(Index record) const { return mKept[record] != 0U; }
  void drop(Index record) { mKept[record] = 0U; }

 private:
  struct Merged {
    BoundedVector<Index> offsets;
    BoundedVector<Index> ends;
    BoundedVector<Window> windows;
  };

  std::shared_ptr<BoundedMemoryResource> mPool;
  std::vector<std::vector<BoundedVector<Window>>> mAdded; ///< per arena thread, per layer
  std::vector<Merged> mMerged;                            ///< per layer
  BoundedVector<std::uint8_t> mKept;
};

#endif

} // namespace o2::gtrk

#endif

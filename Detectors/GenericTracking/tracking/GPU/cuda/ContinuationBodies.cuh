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

/// \file ContinuationBodies.cuh
/// \brief The kernels of ContinuationGlue.cuh's passes and the windows the
///        tracklet stage's flat run tests, apart from the passes, so that a
///        kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_CONTINUATIONBODIES_CUH_
#define GTRK_TRACKING_GPU_CONTINUATIONBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/TrackletContinuations.h"
#include "GenericTracking/Tracking/TrackletSort.h"

#include "GPUCommonAlgorithmCore.h"

#include <array>
#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue
{

/// The dip-angle windows of the tracklets into some layers' measurements, for
/// the tracklets out of them. A window's number is its measurement's row times
/// `slotsPerRow` plus the out-link's slot (`LinkPathEnds::slot`). `keys`: each
/// window's number in the high word, its low edge (`trackletLambdaKey`, whose
/// integer order is the dips') in the low word, ascending; `reaches`: the
/// largest (number, high edge) up to there, which within one number is its
/// largest high edge.
struct SourceWindows {
  const bool* mayStart = nullptr;      ///< per link (`LinkPathEnds`)
  const std::uint32_t* slot = nullptr; ///< per link
  const std::uint64_t* keys = nullptr;
  const std::uint64_t* reaches = nullptr;
  std::uint32_t count = 0U;
  std::uint32_t slotsPerRow = 0U;

  [[nodiscard]] GPUdi() static std::uint64_t keyOf(std::uint32_t number, Scalar edge) { return (std::uint64_t{number} << 32U) | std::uint64_t{trackletLambdaKey(edge)}; }

  /// Whether a tracklet from \a row with dip \a lambda on \a link, which may
  /// not start a path, lies in one of its windows: in one that starts at or
  /// below it, the last of which holds the largest high edge of them all. An
  /// edge the key makes 0 (a denormal) only widens its window.
  [[nodiscard]] GPUdi() bool hold(std::uint32_t row, std::uint32_t link, Scalar lambda) const
  {
    const std::uint32_t number = (row * slotsPerRow) + slot[link];
    const std::uint64_t key = keyOf(number, lambda);
    const auto after = o2::gpu::CAAlgo::partitionPoint(0U, count, [&](std::uint32_t at) { return keys[at] <= key; });
    return after != 0U && reaches[after - 1U] >= key;
  }
};

namespace continuation_detail
{
using Index = std::uint32_t;

/// Where each layer's sources begin in the ascending list of \a count
/// elements \a listed.
template <DetectorLayout Det>
struct ListedStarts {
  std::array<Index, LayerRowMap<Det>::kLayerCount + 1U> layerElements;
  const Index* listed = nullptr;
  Index count = 0U;
  Index* starts = nullptr;
  GPUdi() void operator()(Index edge) const
  {
    starts[edge] = o2::gpu::CAAlgo::partitionPoint(Index{0U}, count, [&](Index at) { return listed[at] < layerElements[edge]; });
  }
};

/// Whether a tracklet's target is on one of the layers in \a layers.
struct IntoLayers {
  const std::uint16_t* links = nullptr; ///< per tracklet
  const LayerID* linkTargets = nullptr; ///< per link
  std::uint64_t layers = 0U;
  GPUdi() bool operator()(Index at) const { return ((layers >> linkTargets[links[at]]) & 1U) != 0U; }
};

/// The windows of the tracklets \a listed, `slotsPerRow` entries each, those
/// one does not need numbered \a none: one past the last window's number, so
/// they sort behind every window.
template <DetectorLayout Det>
struct AddWindows {
  ContinuationWindows<Det> windows;
  TrackletConstView tracklets;
  const Index* listed = nullptr;
  std::uint32_t slotsPerRow = 0U;
  std::uint32_t none = 0U;
  std::uint64_t* keys = nullptr;
  std::uint64_t* reaches = nullptr;
  GPUdi() void operator()(Index i) const
  {
    const Index at = listed[i];
    Index out = i * slotsPerRow;
    const Index end = out + slotsPerRow;
    windows.forEach(tracklets, at, [&](LayerID /*layer*/, std::uint32_t slot, const DipWindow& window) {
      // A window whose edges are not ordered holds nothing: a walk from its
      // low edge takes no candidate.
      if (window.low <= window.high) {
        const std::uint32_t number = (tracklets.target[at] * slotsPerRow) + slot;
        keys[out] = SourceWindows::keyOf(number, window.low);
        reaches[out] = SourceWindows::keyOf(number, window.high);
        ++out;
      }
    });
    for (; out < end; ++out) {
      keys[out] = std::uint64_t{none} << 32U;
      reaches[out] = std::uint64_t{none} << 32U;
    }
  }
};

/// The backward sweep's step over the tracklets of one layer's sources, from
/// tracklet \a first on: one whose link may not end a path stays only with a
/// kept tracklet out of its target in its window.
template <DetectorLayout Det>
struct KeepContinued {
  ContinuationWindows<Det> windows;
  TrackletConstView tracklets;
  const Index* offsets = nullptr;
  Index first = 0U;
  std::uint8_t* kept = nullptr;

  /// A source's tracklets.
  struct Segment {
    TrackletConstView columns;
    Index first = 0U;
    Index count = 0U;
  };

  GPUdi() void operator()(Index i) const
  {
    const Index at = first + i;
    if (windows.ends->mayEnd[tracklets.link[at]]) {
      return;
    }
    const auto segmentOf = [&](Index element) { return Segment{.columns = tracklets, .first = offsets[element], .count = offsets[element + 1U] - offsets[element]}; };
    if (!windows.continued(tracklets, at, segmentOf, [&](const Segment& /*segment*/, Index row) { return kept[row] != 0U; })) {
      kept[at] = 0U;
    }
  }
};

} // namespace continuation_detail

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue

#endif

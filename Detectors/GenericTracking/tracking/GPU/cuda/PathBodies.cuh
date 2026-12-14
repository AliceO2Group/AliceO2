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

/// \file PathBodies.cuh
/// \brief The triplet-path glue's device functors (PathGlue.cuh), apart from their launches, so that a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_PATHBODIES_CUH_
#define GTRK_TRACKING_GPU_PATHBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/TrackletPaths.h"
#include "GenericTracking/Tracking/Triplet.h"

#include "GPUCommonAlgorithmCore.h"

#include <array>
#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue
{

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

/// One step of both sweeps, which share no array, over a layer's permuted
/// elements, one thread each and a grid-stride loop (`launchGrid`): row
/// (blockIdx.y) 0 the forward sweep on \a forward, each triplet raising its
/// second tracklet's prefix (wide atomics; every triplet ending on the
/// element's tracklet starts on an earlier layer of the order); row 1 the
/// reverse sweep on \a reverse, one writer per element (the end index is not
/// built yet). Dynamic ranges are read on the device, without downloading
/// layer counts.
struct TripletPaths {
  TripletConstView triplets;
  const Index* permutation = nullptr;
  const Index* tripletOffsets = nullptr;
  const Index* firstRanges = nullptr;
  LayerID forward = 0;
  LayerID reverse = 0;
  Index* prefix = nullptr;
  std::uint8_t* suffix = nullptr;
  GPUdi() void operator()() const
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
};

/// Whether a triplet is on a triplet path (`TripletPaths::onPath`).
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

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue

#endif

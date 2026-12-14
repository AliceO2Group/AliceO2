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

/// \file SliceBodies.cuh
/// \brief The slice glue's device functors (SliceGlue.cuh), apart from their launches, so that a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_SLICEBODIES_CUH_
#define GTRK_TRACKING_GPU_SLICEBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LayerRowMap.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/TrackletPaths.h"
#include "GenericTracking/Tracking/TrackletSort.h"
#include "GenericTracking/Tracking/Triplet.h"
#include "GenericTracking/Tracking/TripletPermutation.h"

#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue
{

using Index = std::uint32_t;

namespace detail
{

/// Whether a tracklet's middle measurement is a source of the slice with
/// tracklets of its own, on a tracklet path of the iteration's minClusters:
/// the triplet stage's first tracklets, as TripletPermutation::build.
template <DetectorLayout Det>
struct EligibleFirst {
  TrackletConstView tracklets;
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const LayerRowMap<Det>* sources = nullptr;
  const Index* offsets = nullptr;
  TrackletPathBounds paths;
  GPUdi() bool operator()(Index first) const { return firstTrackletEligible(*parameters, *sources, tracklets, offsets, paths, first); }
};

/// The end index's sort keys: each triplet's second tracklet, the triplet as
/// its value, and the tracklet's count of them.
struct EndIndexKeys {
  TripletConstView triplets;
  Index* keys = nullptr;
  Index* values = nullptr;
  Index* perTracklet = nullptr;
  GPUdi() void operator()(Index triplet) const
  {
    const Index second = triplets.second[triplet];
    keys[triplet] = second;
    values[triplet] = triplet;
    atomicAdd(perTracklet + second, 1U);
  }
};

/// Whether a triplet has predecessors: its neighbour range is not empty.
struct HasPredecessors {
  const Index* neighbourOffsets = nullptr;
  GPUdi() bool operator()(Index triplet) const { return neighbourOffsets[triplet + 1U] != neighbourOffsets[triplet]; }
};

/// The tracklet sort's first pass: each tracklet's target as its key, its
/// row as its value.
struct TrackletTargetKeys {
  const Index* target = nullptr;
  Index* keys = nullptr;
  Index* slots = nullptr;
  GPUdi() void operator()(Index i) const
  {
    keys[i] = target[i];
    slots[i] = i;
  }
};

/// Its second: the link and lambda of the row each position holds after the
/// first pass.
struct TrackletLinkLambdaKeys {
  const std::uint16_t* link = nullptr;
  const Scalar* lambda = nullptr;
  const Index* slots = nullptr;
  std::uint64_t* keys = nullptr;
  GPUdi() void operator()(Index i) const
  {
    const Index row = slots[i];
    keys[i] = trackletLinkLambdaKey(link[row], lambda[row]);
  }
};

} // namespace detail

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::glue

#endif

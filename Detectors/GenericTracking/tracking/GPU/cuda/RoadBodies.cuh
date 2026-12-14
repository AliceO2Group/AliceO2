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

/// \file RoadBodies.cuh
/// \brief The road glue's device functors (RoadGlue.cuh), apart from their launches, so that a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_ROADBODIES_CUH_
#define GTRK_TRACKING_GPU_ROADBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/MeasurementRange.h"
#include "GenericTracking/Tracking/RoadCount.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/Triplet.h"

#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::road_glue
{

using Index = std::uint32_t;

namespace detail
{

/// RoadStartRule over device arrays.
struct IsStart {
  TrackletConstView tracklets;
  TripletConstView triplets;
  const std::uint32_t* successorAbove = nullptr;
  const std::uint32_t* roads = nullptr;
  RoadStartRule rule;
  GPUdi() bool operator()(Index triplet) const { return rule(tracklets, triplets, successorAbove, roads, triplet); }
};

/// Each start's road count in 64 bits.
struct WidenStartCounts {
  const Index* starts = nullptr;
  const std::uint32_t* roads = nullptr;
  std::uint64_t* counts = nullptr;
  GPUdi() void operator()(Index start) const { counts[start] = roads[starts[start]]; }
};

struct NarrowOffsets {
  const std::uint64_t* wide = nullptr;
  Index* offsets = nullptr;
  GPUdi() void operator()(Index at) const { offsets[at] = static_cast<Index>(wide[at]); }
};

} // namespace detail

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::road_glue

#endif

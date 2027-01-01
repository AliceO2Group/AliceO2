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

/// \file FixedPointReferences.h
/// \brief The levels and the road counts by sweeps to their fixed point, the
///        independent path the tests hold the ordered one to.
///
/// The tracker writes both during the neighbour stage, a stratum at a time
/// (`NeighbourStage` with its ready levels and `RoadCounter`). Here
/// they come from the whole neighbour graph instead: every triplet's level
/// from its predecessors' until nothing rises, and
/// the roads through it from those exactly one level below, the same way.

#ifndef GTRK_TEST_FIXEDPOINTREFERENCES_H_
#define GTRK_TEST_FIXEDPOINTREFERENCES_H_

#include "GenericTracking/Tracking/Neighbour.h"
#include "GenericTracking/Tracking/RoadCount.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/Triplet.h"

#include "GPUCommonMath.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace o2::gtrk
{

/// The triplets with predecessors, in arena order: the elements the sweeps
/// visit.
inline std::vector<StageOutput<TripletT>::Index> chainedTriplets(const StageOutput<NeighbourT>& neighbours)
{
  const auto offsets = neighbours.offsets();
  std::vector<StageOutput<TripletT>::Index> chained;
  for (StageOutput<TripletT>::Index triplet = 0U; triplet + 1U < offsets.size(); ++triplet) {
    if (offsets[triplet + 1U] != offsets[triplet]) {
      chained.push_back(triplet);
    }
  }
  return chained;
}

/// The levels of \a triplets from the whole graph of \a neighbours, swept
/// over the triplets with predecessors until one changes nothing;
/// \a forEach(elements, update) runs update(element) for every element,
/// serially or in parallel. The sweeps that changed a level.
///
/// Levels are updated in place, one buffer, with an atomic max: a sweep may
/// read a predecessor already raised in the same sweep, so how many sweeps
/// the levels take depends on the schedule, but the fixed point -- a longest
/// path, a maximum -- does not.
template <typename ForEach>
StageOutput<TripletT>::Index fixedPointLevels(ForEach forEach, const StageOutput<NeighbourT>& neighbours, StageOutput<TripletT>& triplets)
{
  using Index = StageOutput<TripletT>::Index;
  const auto chained = chainedTriplets(neighbours);
  Index changed = 0U;
  const Index* const offsets = neighbours.offsets().data();
  const Index* const from = neighbours.view().from;
  std::uint32_t* const level = triplets.view().level;
  // A triplet with predecessors raises its level to one above their highest.
  const auto update = [&](Index element) {
    const Index self = chained[element];
    std::uint32_t highest = 0U;
    for (Index neighbour = offsets[self]; neighbour < offsets[self + 1U]; ++neighbour) {
      highest = std::max(highest, o2::gpu::CAMath::AtomicLoad(level + from[neighbour]));
    }
    if (highest + 1U > o2::gpu::CAMath::AtomicLoad(level + self)) {
      o2::gpu::CAMath::AtomicMax(level + self, highest + 1U);
      o2::gpu::CAMath::AtomicMax(&changed, Index{1U});
    }
  };
  Index sweeps = 0U;
  while (true) {
    changed = 0U;
    forEach(static_cast<Index>(chained.size()), update);
    if (changed == 0U) {
      return sweeps;
    }
    ++sweeps;
  }
}

/// \a count's successor flags and road counts by sweeps to their fixed point
/// over the whole graph of \a neighbours (its triplets with predecessors),
/// then its starts by \a startRule and their numbering as the
/// tracker's (`RoadCount::run`). \a linkSources maps a link to its
/// source layer, \a core the slice's rows per layer. \a forEach as
/// `fixedPointLevels`'s.
///
/// The counts in place too: every count starts at or below its final value
/// and a sum of such counts is too, so counts only rise, and the atomic max
/// stores them safely against the concurrent reads; the fixed point is
/// unique.
template <typename ForEach>
[[nodiscard]] StageStatus fixedPointRoads(RoadCount& count, ForEach forEach, const LayerID* linkSources, const MeasurementRange* core, const RoadStartRule& startRule, const StageOutput<TrackletT>& tracklets, const StageOutput<TripletT>& triplets, const StageOutput<NeighbourT>& neighbours, RoadCount::Index chunkSize = 256U)
{
  using Index = RoadCount::Index;
  const auto status = guardOutOfMemory([&] {
    const Index triplet = triplets.size();
    count.prepare(forEach, triplet);
    const auto counts = count.counter(linkSources, core);
    forEach(triplet, [&](Index t) { counts.roads[t] = 0U; });
    const auto view = triplets.view();
    const Index* const offsets = neighbours.offsets().data();
    const Index* const from = neighbours.view().from;
    // Every predecessor exactly one level below a triplet has a successor.
    forEach(triplet, [&](Index successor) {
      for (Index edge = offsets[successor]; edge < offsets[successor + 1U]; ++edge) {
        if (view.level[from[edge]] + 1U == view.level[successor]) {
          o2::gpu::CAMath::AtomicMax(counts.successorAbove + from[edge], std::uint32_t{1U});
        }
      }
    });
    // One road at level 1 where the first measurement is in the core.
    const auto trackletView = tracklets.view();
    forEach(triplet, [&](Index t) { counts.roads[t] = view.level[t] == 1U && roadOwned(trackletView, view, linkSources, core, t) ? 1U : 0U; });
    Index changed = 0U;
    Index overflow = 0U;
    const auto chained = chainedTriplets(neighbours);
    // A triplet with predecessors has the roads of those one level below.
    const auto update = [&](Index element) {
      const Index self = chained[element];
      std::uint64_t sum = 0U;
      for (Index edge = offsets[self]; edge < offsets[self + 1U]; ++edge) {
        if (view.level[from[edge]] + 1U == view.level[self]) {
          sum += o2::gpu::CAMath::AtomicLoad(counts.roads + from[edge]);
        }
      }
      const auto reached = saturatedRoads(sum, &overflow);
      if (reached > o2::gpu::CAMath::AtomicLoad(counts.roads + self)) {
        o2::gpu::CAMath::AtomicMax(counts.roads + self, reached);
        o2::gpu::CAMath::AtomicMax(&changed, Index{1U});
      }
    };
    while (true) {
      changed = 0U;
      forEach(static_cast<Index>(chained.size()), update);
      if (changed == 0U) {
        break;
      }
    }
    return overflow != 0U ? StageStatus::kIndexOverflow : StageStatus::kComplete;
  });
  if (status != StageStatus::kComplete) {
    return status;
  }
  return count.run(forEach, startRule, tracklets, triplets, chunkSize);
}

} // namespace o2::gtrk

#endif // GTRK_TEST_FIXEDPOINTREFERENCES_H_

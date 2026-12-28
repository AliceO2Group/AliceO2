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

/// \file ClusterJudgeBodies.cuh
/// \brief The bodies of the cluster judge's kernels (ClusterJudgeGlue.cuh),
///        apart from its launches, so that a kernel unit includes them alone:
///        what each does with a track is ClusterJudge.h's.

#ifndef GTRK_TRACKING_GPU_CLUSTERJUDGEBODIES_CUH_
#define GTRK_TRACKING_GPU_CLUSTERJUDGEBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/ClusterJudge.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/InactiveRows.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/TrackRefit.h"

#include "GPUCommonAlgorithmCore.h"

#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::cluster_judge_glue::detail
{

template <DetectorLayout Det>
using TrackView = ColumnsView<TrackOf<maxChainLayers<Det>>::template RecordT>;

/// The walk of each track, ended where its refit had failed.
template <DetectorLayout Det>
struct BeginTracks {
  TrackView<Det> tracks;
  cluster_judge::Walk<Det>* walks = nullptr;
  GPUdi() void operator()(std::uint32_t track) const
  {
    walks[track] = cluster_judge::walkOf(cluster_judge::judgedRowsOf<Det>(tracks, track));
    walks[track].ended = tracks.status[track] != PropagationStatus::kOk;
  }
};

/// Whether a walk goes on.
template <DetectorLayout Det>
struct Live {
  const cluster_judge::Walk<Det>* walks = nullptr;
  GPUdi() bool operator()(std::uint32_t walk) const { return !walks[walk].ended; }
};

/// The clusters of each live walk.
template <DetectorLayout Det>
struct WalkCounts {
  const cluster_judge::Walk<Det>* walks = nullptr;
  const std::uint32_t* live = nullptr;
  std::uint32_t* counts = nullptr;
  GPUdi() void operator()(std::uint32_t at) const { counts[at] = walks[live[at]].now.count; }
};

/// Some live walks and where their clusters are among the model's records: walk
/// `live[at]`'s from `offsets[at] - base` on.
template <DetectorLayout Det>
struct Chunk {
  cluster_judge::Walk<Det>* walks = nullptr;
  const std::uint32_t* live = nullptr;
  const std::uint32_t* offsets = nullptr;
  std::uint32_t base = 0U;
  [[nodiscard]] GPUdi() cluster_judge::Walk<Det>& walk(std::uint32_t at) const { return walks[live[at]]; }
  [[nodiscard]] GPUdi() std::uint32_t record(std::uint32_t at) const { return offsets[at] - base; }
};

/// Whose parameters a walk is judged with: `judging`'s, or, with \a iterationOf
/// and the walks of several iterations, `judging`'s are the first one's.
template <DetectorLayout Det>
[[nodiscard]] GPUdi() cluster_judge::Judging<Det> judgingOf(const cluster_judge::Judging<Det>& judging, const std::uint8_t* iterationOf, std::uint32_t walk)
{
  auto own = judging;
  if (iterationOf != nullptr) {
    own.parameters += iterationOf[walk];
  }
  return own;
}

/// Each walk's clusters fitted (`cluster_judge::fit`), or the walk ended.
template <DetectorLayout Det>
struct Fit {
  cluster_judge::Judging<Det> judging;
  const std::uint8_t* iterationOf = nullptr; ///< by walk (`judgingOf`)
  Chunk<Det> chunk;
  cluster_judge::ReadScratch<Det>* scratch = nullptr; ///< one per walk of the chunk
  GPUdi() void operator()(std::uint32_t at) const { cluster_judge::fit(judgingOf(judging, iterationOf, chunk.live[at]), chunk.walk(at), scratch[at]); }
};

/// The lanes that search a cluster's windows together: every round waits for
/// its longest search, and a short soft track's windows hold far more rows
/// than most. More lanes cost the rounds of many tracks, whose windows are
/// small.
inline constexpr std::uint32_t kSearchLanes = 8U;

/// The searches of each cluster in the chunk (`cluster_judge::searchSides`),
/// `kSearchLanes` lanes a cluster; with \a iterationOf the clusters of the
/// other \a Shape are another launch's.
template <DetectorLayout Det, bool Shape>
struct Search {
  cluster_judge::Judging<Det> judging;
  const std::uint8_t* iterationOf = nullptr; ///< by walk (`judgingOf`)
  Chunk<Det> chunk;
  std::uint32_t walks = 0U; ///< the chunk's
  cluster_judge::ReadScratch<Det>* scratch = nullptr;
  template <typename Group>
  GPUdi() void together(std::uint32_t record, const Group& group) const
  {
    const auto at = o2::gpu::CAAlgo::partitionPoint(std::uint32_t{0}, walks, [&](std::uint32_t i) { return chunk.record(i) <= record; }) - 1U;
    const auto& walk = chunk.walk(at);
    const auto own = judgingOf(judging, iterationOf, chunk.live[at]);
    if (walk.ended || (iterationOf != nullptr && own.parameters->shapeTest != Shape)) {
      return;
    }
    cluster_judge::searchSides<Det, Shape>(own, walk.now, scratch[at], record - chunk.record(at), group);
  }
};

/// What the model reads of each walk's clusters (`cluster_judge::fill`).
template <DetectorLayout Det>
struct Fill {
  cluster_judge::Judging<Det> judging;
  Chunk<Det> chunk;
  const cluster_judge::ReadScratch<Det>* scratch = nullptr;
  float* inputs = nullptr;
  GPUdi() void operator()(std::uint32_t at) const { cluster_judge::fill(judging, chunk.walk(at), scratch[at], inputs + (std::size_t{chunk.record(at)} * kNClusterJudgeInputs<Det>)); }
};

/// The least likely cluster of each walk dropped, or the walk ended
/// (`cluster_judge::drop`).
template <DetectorLayout Det>
struct Drop {
  Chunk<Det> chunk;
  const float* chances = nullptr;
  float cut = 0.F;
  GPUdi() void operator()(std::uint32_t at) const
  {
    auto& walk = chunk.walk(at);
    if (!walk.ended) {
      cluster_judge::drop(walk, chances + chunk.record(at), cut);
    }
  }
};

/// Each track from \a first on as its walk leaves it, and what the model of the
/// tracks reads of it (`cluster_judge::settle`).
template <DetectorLayout Det>
struct Settle {
  cluster_judge::Judging<Det> judging;
  const cluster_judge::Walk<Det>* walks = nullptr;
  TrackView<Det> tracks;
  FollowProposal<maxChainLayers<Det>>* proposals = nullptr;
  std::uint32_t first = 0U;
  float* inputs = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto track = first + at;
    cluster_judge::settle<Det>(judging, walks[track], tracks, track, proposals[track], inputs + (at * kNJudgedTrackInputs<Det>));
  }
};

/// The rows the tracks took on the inactive layers and their tracks.
struct ListTaken {
  const std::uint32_t* candidates = nullptr;
  const inactive::Choice* choices = nullptr;
  const std::uint32_t* order = nullptr;
  std::uint32_t* tracks = nullptr;
  std::uint32_t* rows = nullptr;
  GPUdi() void operator()(std::uint32_t i) const
  {
    tracks[i] = candidates[order[i]];
    rows[i] = choices[order[i]].row;
  }
};

/// The walk of each listed track.
template <DetectorLayout Det>
struct BeginListed {
  TrackView<Det> tracks;
  const std::uint32_t* listed = nullptr;
  cluster_judge::Walk<Det>* walks = nullptr;
  GPUdi() void operator()(std::uint32_t i) const { walks[i] = cluster_judge::walkOf(cluster_judge::judgedRowsOf<Det>(tracks, listed[i])); }
};

/// The rows that stay on their tracks used, the others free.
struct MarkRows {
  const std::uint32_t* rows = nullptr;
  const std::uint8_t* stays = nullptr;
  std::uint8_t* used = nullptr;
  GPUdi() void operator()(std::uint32_t i) const { used[rows[i]] = stays[i] != 0U ? kExclusive : kFree; }
};

/// Each walk's track without the row it took where that is unlikely
/// (`cluster_judge::takeOut`), and whether it stays.
template <DetectorLayout Det>
struct TakeOut {
  cluster_judge::Judging<Det> judging;
  Chunk<Det> chunk;
  TrackView<Det> tracks;
  const std::uint32_t* listed = nullptr; ///< by walk, its track
  const std::uint32_t* rows = nullptr;   ///< and the row
  const float* chances = nullptr;
  float cut = 0.F;
  std::uint8_t* stays = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto i = chunk.live[at];
    const auto& walk = chunk.walk(at);
    const auto place = cluster_judge::placeOf(walk.now, rows[i]);
    const bool unlikely = !walk.ended && chances[chunk.record(at) + place] < cut;
    stays[i] = unlikely && cluster_judge::takeOut<Det>(judging, walk.now, place, tracks, listed[i]) ? 0U : 1U;
  }
};

/// Each walk's iteration, and its track's walk to come: the tracks with rows
/// matched after the last iteration, track \a k's from `firsts[k]` on.
template <DetectorLayout Det>
struct BeginMatched {
  TrackView<Det> tracks;
  const std::uint32_t* firsts = nullptr;
  const std::uint32_t* listed = nullptr; ///< by matched row, its track
  cluster_judge::Walk<Det>* walks = nullptr;
  std::uint8_t* iterationOf = nullptr;
  GPUdi() void operator()(std::uint32_t k) const
  {
    const auto track = listed[firsts[k]];
    walks[k] = cluster_judge::walkOf(cluster_judge::judgedRowsOf<Det>(tracks, track));
    iterationOf[k] = tracks.iteration[track];
  }
};

/// The \a slot-th row matched to each walk's track put to what it has kept
/// (`cluster_judge::withMatched`), to be judged; ended where there is none.
template <DetectorLayout Det>
struct Offer {
  const TimeFrame<Det>* frame = nullptr;
  const std::uint32_t* firsts = nullptr;
  const std::uint32_t* rows = nullptr;
  std::uint32_t slot = 0U;
  cluster_judge::Walk<Det>* walks = nullptr;
  GPUdi() void operator()(std::uint32_t k) const
  {
    auto& walk = walks[k];
    const auto i = firsts[k] + slot;
    walk.now = walk.kept;
    walk.ended = i >= firsts[k + 1U] || !cluster_judge::withMatched<Det>(frame->measurements(), rows[i], walk.now);
  }
};

/// The offered row kept unless it is unlikely.
template <DetectorLayout Det>
struct Accept {
  Chunk<Det> chunk;
  const std::uint32_t* firsts = nullptr;
  std::uint32_t slot = 0U;
  const float* chances = nullptr;
  float cut = 0.F;
  std::uint8_t* stays = nullptr; ///< by matched row
  GPUdi() void operator()(std::uint32_t at) const
  {
    auto& walk = chunk.walk(at);
    if (!walk.ended && !(chances[chunk.record(at) + walk.now.count - 1U] < cut)) {
      walk.kept = walk.now;
      stays[firsts[chunk.live[at]] + slot] = 1U;
    }
  }
};

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::cluster_judge_glue::detail

#endif // GTRK_TRACKING_GPU_CLUSTERJUDGEBODIES_CUH_

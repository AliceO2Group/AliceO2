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

/// \file ClusterJudgeGlue.cuh
/// \brief The cluster judge on a device: the host's `ClusterJudge` over device
///        storage.
///
/// The host judges a batch of tracks to its end; here every track still walking
/// goes one round further together, so that a launch fills the device:
///
///   live      the walks that go on, listed
///   read      their clusters' inputs, chunk by chunk: the tracks fitted (`Fit`), each cluster's windows searched
///             by several lanes (`Search`), the inputs filled (`Fill`)
///   score     the model on a chunk's clusters
///   drop      each walk's least likely cluster, or its end (`Drop`)
///
/// A walk loses a cluster a round or ends: the rounds are at most the longest
/// chain's. A chunk is as many whole tracks as the device runs threads and the
/// arena's free bytes hold. Outputs go to the caller's spans, everything else to the scratch
/// end.

#ifndef GTRK_TRACKING_GPU_CLUSTERJUDGEGLUE_CUH_
#define GTRK_TRACKING_GPU_CLUSTERJUDGEGLUE_CUH_

#include "ClusterJudgeBodies.cuh"
#include "DeviceAlgorithms.cuh"
#include "Platform.cuh"

#include "GenericTracking/Tracking/ClusterJudge.h"
#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#include "GenericTracking/Tracking/GPU/DeviceTrackSelectionModel.h"
#include "GenericTracking/Tracking/StageOutput.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::cluster_judge_glue
{

using Index = std::uint32_t;

/// Where the judge runs, and its count of readbacks.
struct Place {
  DeviceRuntime& runtime;
  DeviceArena& arena;
  DeviceStream& stream;
  std::uint32_t& readbacks;
};

/// As many of \a count elements of \a bytes each as fill the device
/// (`residentThreads`) and the arena has free; at least one, whose allocation
/// then fails.
[[nodiscard]] inline Index chunkOf(const Place& on, Index count, std::size_t bytes)
{
  const auto& arena = on.arena;
  // Each allocation begins at a multiple of the alignment, and a chunk makes
  // three.
  constexpr std::size_t kAlignments = 3U * kArenaAlignment;
  const std::size_t free = arena.capacity() - arena.used();
  const std::size_t fit = free > kAlignments ? (free - kAlignments) / bytes : 0U;
  return static_cast<Index>(std::clamp<std::size_t>(fit, 1U, std::min(count, static_cast<Index>(on.runtime.properties().residentThreads))));
}

/// The iterations whose walks a round reads: those that test the shapes of the
/// clusters, and those that do not, each a launch of its own.
struct Shapes {
  bool without = false;
  bool with = false;
};

/// The \a count walks \a live lists of \a walks read, chunk by chunk, and their
/// clusters scored by \a model; \a use(n, chunk, chances) after each chunk of n.
/// \a judging and \a iterationOf as `detail::Fit`'s.
template <DetectorLayout Det, typename Use>
[[nodiscard]] StageStatus readAndScore(const Place& on, const cluster_judge::Judging<Det>& judging, const std::uint8_t* iterationOf, Shapes shapes, DeviceTrackSelectionModel& model, cluster_judge::Walk<Det>* walks, const Index* live, Index count, const Use& use)
{
  constexpr std::size_t kInputs = kNClusterJudgeInputs<Det>;
  auto& [runtime, arena, stream, readbacks] = on;
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<Index> counts;
  DeviceSpan<Index> offsets;
  if (!counts.allocate(arena, std::size_t{count} + 1U, ArenaEnd::kScratch) || !offsets.allocate(arena, std::size_t{count} + 1U, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, count, detail::WalkCounts<Det>{.walks = walks, .live = live, .counts = counts.data()});
  Index clusters = 0U;
  const auto status = algorithms::scanCounts(runtime, arena, stream, counts.data(), offsets.data(), count, clusters);
  ++readbacks;
  if (status != StageStatus::kComplete) {
    return status;
  }
  const Index size = chunkOf(on, count, sizeof(cluster_judge::ReadScratch<Det>) + (maxChainLayers<Det> * (kInputs + 1U) * sizeof(float)));
  // Where each chunk begins, among the walks and among their clusters.
  std::vector<Index> firsts;
  for (Index first = 0; first < count; first += size) {
    firsts.push_back(first);
  }
  firsts.push_back(count);
  std::vector<Index> records{0U, clusters};
  if (firsts.size() > 2U) {
    records.resize(firsts.size());
    if (!algorithms::downloadEntries(runtime, arena, stream, std::as_const(offsets).data(), firsts, records.data())) {
      return StageStatus::kOutOfMemory;
    }
    stream.synchronize();
    ++readbacks;
  }
  Index most = 0U;
  for (std::size_t c = 0; c + 1U < firsts.size(); ++c) {
    most = std::max(most, records[c + 1U] - records[c]);
  }
  DeviceSpan<cluster_judge::ReadScratch<Det>> states;
  DeviceSpan<float> inputs;
  DeviceSpan<float> chances;
  if (!states.allocate(arena, size, ArenaEnd::kScratch) || !inputs.allocate(arena, most * kInputs, ArenaEnd::kScratch) || !chances.allocate(arena, most, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  for (std::size_t c = 0; c + 1U < firsts.size(); ++c) {
    const Index n = firsts[c + 1U] - firsts[c];
    const Index nRecords = records[c + 1U] - records[c];
    const detail::Chunk<Det> chunk{.walks = walks, .live = live + firsts[c], .offsets = std::as_const(offsets).data() + firsts[c], .base = records[c]};
    algorithms::forEach(runtime, stream, n, detail::Fit<Det>{.judging = judging, .iterationOf = iterationOf, .chunk = chunk, .scratch = states.data()});
    if (shapes.without) {
      algorithms::forEach<detail::kSearchLanes>(runtime, stream, nRecords, detail::Search<Det, false>{.judging = judging, .iterationOf = iterationOf, .chunk = chunk, .walks = n, .scratch = states.data()});
    }
    if (shapes.with) {
      algorithms::forEach<detail::kSearchLanes>(runtime, stream, nRecords, detail::Search<Det, true>{.judging = judging, .iterationOf = iterationOf, .chunk = chunk, .walks = n, .scratch = states.data()});
    }
    algorithms::forEach(runtime, stream, n, detail::Fill<Det>{.judging = judging, .chunk = chunk, .scratch = std::as_const(states).data(), .inputs = inputs.data()});
    const auto scored = model.score(runtime, arena, stream, inputs.data(), nRecords, chances.data());
    if (scored != StageStatus::kComplete) {
      return scored;
    }
    use(n, chunk, std::as_const(chances).data());
  }
  return StageStatus::kComplete;
}

/// The host's `ClusterJudge::run` for the \a count tracks \a tracks: judged,
/// shortened in place and their \a proposals with them, and their \a scores.
template <DetectorLayout Det>
[[nodiscard]] StageStatus run(const Place& on, const cluster_judge::Judging<Det>& judging, bool shape, const DeviceClusterJudgeModels& models, const detail::TrackView<Det>& tracks, Index count, FollowProposal<maxChainLayers<Det>>* proposals, float* scores)
{
  auto& [runtime, arena, stream, readbacks] = on;
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<cluster_judge::Walk<Det>> walks;
  if (!walks.allocate(arena, count, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, count, detail::BeginTracks<Det>{.tracks = tracks, .walks = walks.data()});
  while (true) {
    auto round = arena.scope(ArenaEnd::kScratch);
    DeviceSpan<Index> live;
    Index nLive = 0U;
    auto status = algorithms::selectIndices(runtime, arena, stream, count, detail::Live<Det>{std::as_const(walks).data()}, live, nLive, ArenaEnd::kScratch);
    ++readbacks;
    if (status == StageStatus::kComplete && nLive != 0U) {
      status = readAndScore<Det>(on, judging, nullptr, {.without = !shape, .with = shape}, *models.clusters.model, walks.data(), std::as_const(live).data(), nLive, [&](Index n, const detail::Chunk<Det>& chunk, const float* chances) {
        algorithms::forEach(runtime, stream, n, detail::Drop<Det>{.chunk = chunk, .chances = chances, .cut = models.clusters.cut});
      });
    }
    if (status != StageStatus::kComplete) {
      return status;
    }
    if (nLive == 0U) {
      break;
    }
  }
  constexpr std::size_t kInputs = kNJudgedTrackInputs<Det>;
  const Index size = chunkOf(on, count, kInputs * sizeof(float));
  DeviceSpan<float> inputs;
  if (!inputs.allocate(arena, size * kInputs, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  for (Index first = 0; first < count; first += size) {
    const Index n = std::min(size, count - first);
    algorithms::forEach(runtime, stream, n, detail::Settle<Det>{.judging = judging, .walks = std::as_const(walks).data(), .tracks = tracks, .proposals = proposals, .first = first, .inputs = inputs.data()});
    const auto status = models.tracks.model->score(runtime, arena, stream, inputs.data(), n, scores + first);
    if (status != StageStatus::kComplete) {
      return status;
    }
  }
  return StageStatus::kComplete;
}

/// The host's `ClusterJudge::takeOut` for the \a count rows \a order lists of
/// \a choices, the \a candidates' (`InactiveRows.h`): how many leave their tracks
/// again into \a out.
template <DetectorLayout Det>
[[nodiscard]] StageStatus takeOut(const Place& on, const cluster_judge::Judging<Det>& judging, bool shape, const DeviceClusterJudgeModels& models, const detail::TrackView<Det>& tracks, const Index* candidates, const inactive::Choice* choices, const Index* order, Index count, std::uint8_t* used, Index& out)
{
  auto& [runtime, arena, stream, readbacks] = on;
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<Index> listed;
  DeviceSpan<Index> rows;
  DeviceSpan<Index> all;
  DeviceSpan<std::uint8_t> stays;
  DeviceSpan<cluster_judge::Walk<Det>> walks;
  if (!listed.allocate(arena, count, ArenaEnd::kScratch) || !rows.allocate(arena, count, ArenaEnd::kScratch) || !all.allocate(arena, count, ArenaEnd::kScratch) || !stays.allocate(arena, count, ArenaEnd::kScratch) || !walks.allocate(arena, count, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, count, detail::ListTaken{.candidates = candidates, .choices = choices, .order = order, .tracks = listed.data(), .rows = rows.data()});
  algorithms::forEach(runtime, stream, count, algorithms::Iota{.out = all.data(), .first = 0U});
  algorithms::forEach(runtime, stream, count, detail::BeginListed<Det>{.tracks = tracks, .listed = std::as_const(listed).data(), .walks = walks.data()});
  // Free while they are judged, as the host's.
  runtime.fill(stays.data(), std::uint8_t{0U}, count, stream);
  const detail::MarkRows mark{.rows = std::as_const(rows).data(), .stays = std::as_const(stays).data(), .used = used};
  algorithms::forEach(runtime, stream, count, mark);
  auto status = readAndScore<Det>(on, judging, nullptr, {.without = !shape, .with = shape}, *models.inactiveRows.model, walks.data(), std::as_const(all).data(), count, [&](Index n, const detail::Chunk<Det>& chunk, const float* chances) {
    algorithms::forEach(runtime, stream, n, detail::TakeOut<Det>{.judging = judging, .chunk = chunk, .tracks = tracks, .listed = std::as_const(listed).data(), .rows = std::as_const(rows).data(), .chances = chances, .cut = models.inactiveRows.cut, .stays = stays.data()});
  });
  if (status != StageStatus::kComplete) {
    return status;
  }
  algorithms::forEach(runtime, stream, count, mark);
  DeviceSpan<Index> staying;
  Index nStaying = 0U;
  status = algorithms::selectIndices(runtime, arena, stream, count, algorithms::NonZero<std::uint8_t>{std::as_const(stays).data()}, staying, nStaying, ArenaEnd::kScratch);
  ++readbacks;
  out = count - nStaying;
  return status;
}

/// The host's `ClusterJudge::refuse` for \a matched, by track then along it,
/// \a slots of a track at most: those refused erased, their rows free.
/// \a judging has the first iteration's parameters.
template <DetectorLayout Det>
[[nodiscard]] StageStatus refuse(const Place& on, const cluster_judge::Judging<Det>& judging, Shapes shapes, const DeviceClusterJudgeModels& models, const detail::TrackView<Det>& tracks, std::vector<TrackRow>& matched, Index slots, std::uint8_t* used)
{
  auto& [runtime, arena, stream, readbacks] = on;
  const auto count = static_cast<Index>(matched.size());
  std::vector<Index> hostTracks(count);
  std::vector<Index> hostRows(count);
  std::vector<Index> hostFirsts;
  for (Index i = 0; i < count; ++i) {
    hostTracks[i] = matched[i].track;
    hostRows[i] = matched[i].row;
    if (i == 0U || matched[i].track != matched[i - 1U].track) {
      hostFirsts.push_back(i);
    }
  }
  const auto nTracks = static_cast<Index>(hostFirsts.size());
  hostFirsts.push_back(count);
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<Index> listed;
  DeviceSpan<Index> rows;
  DeviceSpan<Index> firsts;
  DeviceSpan<std::uint8_t> stays;
  DeviceSpan<std::uint8_t> iterationOf;
  DeviceSpan<cluster_judge::Walk<Det>> walks;
  if (!listed.allocate(arena, count, ArenaEnd::kScratch) || !rows.allocate(arena, count, ArenaEnd::kScratch) || !firsts.allocate(arena, hostFirsts.size(), ArenaEnd::kScratch) || !stays.allocate(arena, count, ArenaEnd::kScratch) || !iterationOf.allocate(arena, nTracks, ArenaEnd::kScratch) || !walks.allocate(arena, nTracks, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  upload(hostTracks.data(), listed, count, stream);
  upload(hostRows.data(), rows, count, stream);
  upload(hostFirsts.data(), firsts, hostFirsts.size(), stream);
  stream.synchronize(); // a failure below ends the host's arrays
  runtime.fill(stays.data(), std::uint8_t{0U}, count, stream);
  const detail::MarkRows mark{.rows = std::as_const(rows).data(), .stays = std::as_const(stays).data(), .used = used};
  algorithms::forEach(runtime, stream, count, mark);
  algorithms::forEach(runtime, stream, nTracks, detail::BeginMatched<Det>{.tracks = tracks, .firsts = std::as_const(firsts).data(), .listed = std::as_const(listed).data(), .walks = walks.data(), .iterationOf = iterationOf.data()});
  for (Index slot = 0; slot < slots; ++slot) {
    auto round = arena.scope(ArenaEnd::kScratch);
    algorithms::forEach(runtime, stream, nTracks, detail::Offer<Det>{.frame = judging.frame, .firsts = std::as_const(firsts).data(), .rows = std::as_const(rows).data(), .slot = slot, .walks = walks.data()});
    DeviceSpan<Index> live;
    Index nLive = 0U;
    auto status = algorithms::selectIndices(runtime, arena, stream, nTracks, detail::Live<Det>{std::as_const(walks).data()}, live, nLive, ArenaEnd::kScratch);
    ++readbacks;
    if (status == StageStatus::kComplete && nLive != 0U) {
      status = readAndScore<Det>(on, judging, std::as_const(iterationOf).data(), shapes, *models.inactiveRows.model, walks.data(), std::as_const(live).data(), nLive, [&](Index n, const detail::Chunk<Det>& chunk, const float* chances) {
        algorithms::forEach(runtime, stream, n, detail::Accept<Det>{.chunk = chunk, .firsts = std::as_const(firsts).data(), .slot = slot, .chances = chances, .cut = models.inactiveRows.cut, .stays = stays.data()});
      });
    }
    if (status != StageStatus::kComplete) {
      return status;
    }
  }
  algorithms::forEach(runtime, stream, count, mark);
  std::vector<std::uint8_t> hostStays(count);
  gtrk::download(stays, hostStays.data(), count, stream);
  stream.synchronize();
  ++readbacks;
  Index kept = 0U;
  for (Index i = 0; i < count; ++i) {
    if (hostStays[i] != 0U) {
      matched[kept++] = matched[i];
    }
  }
  matched.resize(kept);
  return StageStatus::kComplete;
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::cluster_judge_glue

#endif // GTRK_TRACKING_GPU_CLUSTERJUDGEGLUE_CUH_

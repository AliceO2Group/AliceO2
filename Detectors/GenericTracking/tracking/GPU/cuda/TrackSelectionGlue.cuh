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

/// \file TrackSelectionGlue.cuh
/// \brief An iteration's global selection on a device: GlobalTrackSelection::select
///        over device storage.
///
/// Only storage, sorts, scans, key packing and orchestration are here; the
/// selection's logic is TrackSelection.h's -- sortedKey, compareKeys, sameRecord,
/// BidReset, Bid, Decide, Prune -- called as it is:
///
///   keys        each record's sorted cluster set, word-major, kNoCluster
///               remapped to the row count so a word fits bit_width(rows)
///   dedup order K stable radix passes from the last word to the first,
///               starting from the identity: (key, record index) order
///   runs        heads where the key changes; each position's head by an
///               inclusive max-scan; duplicates and mismatches counted
///   quality     one stable radix pass on `track_selection::qualityKey` over the
///               unique records, in key order: ranked()
///   score       with a scorer (scoreRecords), the ranks it keeps in the
///               order of their scores: ranked() from there on
///   rounds      Prune, then BidReset, Bid, Decide, Prune while any record
///               is live, one flag read per pass
///   selected    the accepted ranks, as record indices, best first
///
/// Outputs go to the base end in the caller's scope, temporaries to the
/// scratch end. Included by the .cu that instantiates a tracker, and by the
/// test kernels, in the backend's namespace.

#ifndef GTRK_TRACKING_GPU_TRACKSELECTIONGLUE_CUH_
#define GTRK_TRACKING_GPU_TRACKSELECTIONGLUE_CUH_

#include "DeviceAlgorithms.cuh"
#include "Platform.cuh"
#include "TrackSelectionBodies.cuh"

#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#include "GenericTracking/Tracking/GPU/DeviceTrackSelectionModel.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/TrackSelection.h"
#include "GenericTracking/Tracking/TrackSelectionInputs.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::track_selection_glue
{

using Index = std::uint32_t;

/// What the selection read back and where it left its result.
struct Selected {
  DeviceSpan<Index> ranked;   ///< the unique records, with a scorer those it keeps, best first, as record indices
  DeviceSpan<Index> selected; ///< the accepted records, best first, as record indices
  Index unique = 0U;
  Index duplicates = 0U;
  Index mismatches = 0U;
  Index rounds = 0U;
  Index tracks = 0U; ///< entries of `selected`
  std::uint32_t readbacks = 0U;
  DeviceSpan<Index> slots; ///< the rounds' `slotAll`, one per row, for the follow's bids to reuse; it clears them first
};

/// The place of every ranked record among the holders of each of its rows
/// (`track_selection::RowPlace`), into \a places at rank * K + position: the
/// holders sorted by row and rank, where each row and each length on it
/// begins by a max-scan, so that no element walks a row's holders. \a clusters
/// and \a count by record, \a ranked in the quality order.
template <std::size_t K>
[[nodiscard]] StageStatus placeRows(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, const ClusterList<K>* clusters, const std::uint8_t* count, const Index* ranked, Index nRanked, Index rows, track_selection::RowPlace* places, std::uint32_t& readbacks)
{
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<Index> counts;
  DeviceSpan<Index> offsets;
  if (!counts.allocate(arena, std::size_t{nRanked} + 1U, ArenaEnd::kScratch) || !offsets.allocate(arena, std::size_t{nRanked} + 1U, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, nRanked, detail::RankCounts{.count = count, .ranked = ranked, .counts = counts.data()});
  Index holders = 0U;
  StageStatus status = algorithms::scanCounts(runtime, arena, stream, counts.data(), offsets.data(), nRanked, holders);
  ++readbacks;
  if (status != StageStatus::kComplete) {
    return status;
  }
  DeviceSpan<std::uint64_t> keys;
  DeviceSpan<std::uint64_t> sorted;
  DeviceSpan<Index> rowFirst;
  DeviceSpan<Index> lengthFirst;
  DeviceSpan<Index> begin;
  DeviceSpan<Index> sameLength;
  DeviceSpan<Index> end;
  if (!keys.allocate(arena, holders, ArenaEnd::kScratch) || !sorted.allocate(arena, holders, ArenaEnd::kScratch) || !rowFirst.allocate(arena, holders, ArenaEnd::kScratch) || !lengthFirst.allocate(arena, holders, ArenaEnd::kScratch) || !begin.allocate(arena, holders, ArenaEnd::kScratch) || !sameLength.allocate(arena, holders, ArenaEnd::kScratch) || !end.allocate(arena, holders, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, nRanked, detail::WriteHolders<K>{.clusters = clusters, .ranked = ranked, .offsets = std::as_const(offsets).data(), .keys = keys.data()});
  status = algorithms::sortKeys(runtime, arena, stream, std::as_const(keys).data(), sorted.data(), holders, 32 + algorithms::keyBits(rows));
  if (status != StageStatus::kComplete) {
    return status;
  }
  const detail::ClustersOfRank clustersOf{.count = count, .ranked = ranked};
  algorithms::forEach(runtime, stream, holders, detail::MarkHolders<K>{.keys = std::as_const(sorted).data(), .clusters = clustersOf, .rowFirst = rowFirst.data(), .lengthFirst = lengthFirst.data()});
  status = algorithms::inclusiveScan(runtime, arena, stream, std::as_const(rowFirst).data(), begin.data(), holders, algorithms::MaxOf{});
  if (status != StageStatus::kComplete) {
    return status;
  }
  status = algorithms::inclusiveScan(runtime, arena, stream, std::as_const(lengthFirst).data(), sameLength.data(), holders, algorithms::MaxOf{});
  if (status != StageStatus::kComplete) {
    return status;
  }
  algorithms::forEach(runtime, stream, holders, detail::WriteRowEnds{.begin = std::as_const(begin).data(), .holders = holders, .end = end.data()});
  algorithms::forEach(runtime, stream, holders, detail::PlaceHolders<K>{.keys = std::as_const(sorted).data(), .clusters = clustersOf, .begin = std::as_const(begin).data(), .sameLength = std::as_const(sameLength).data(), .end = std::as_const(end).data(), .places = places});
  return StageStatus::kComplete;
}

/// The host's `scoreRecords` on the device: the inputs of the \a nRanked
/// records \a ranked of \a records, in the quality order, and their \a scores
/// by \a model.
template <DetectorLayout Det, typename RecordView>
[[nodiscard]] StageStatus scoreRecords(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, DeviceTrackSelectionModel& model, const RecordView& records, const Index* ranked, Index nRanked, Index rows, const TimeFrame<Det>* frame, const TrackingGeometry<Det>* geometry, float* scores, std::uint32_t& readbacks)
{
  constexpr std::size_t K = maxChainLayers<Det>;
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<track_selection::RowPlace> places;
  if (!places.allocate(arena, std::size_t{nRanked} * K, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  const StageStatus placed = placeRows<K>(runtime, arena, stream, records.clusters, records.count, ranked, nRanked, rows, places.data(), readbacks);
  if (placed != StageStatus::kComplete) {
    return placed;
  }
  // After the holders' arrays are released: the larger of the two peaks, not their sum.
  DeviceSpan<float> inputs;
  if (!inputs.allocate(arena, std::size_t{nRanked} * kNTrackSelectionInputs<Det>, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, nRanked, detail::FillInputs<Det, RecordView>{.records = records, .ranked = ranked, .nRanked = nRanked, .places = std::as_const(places).data(), .frame = frame, .geometry = geometry, .inputs = inputs.data()});
  return model.score(runtime, arena, stream, inputs.data(), nRanked, scores);
}

/// \a result's ranked records by \a scorer: those scored below
/// `kMinTrackSelectionScore` out, the others the highest first, equal ones in the
/// quality order. scorer(ranked, nRanked, scores) writes the scores of the
/// records \a ranked, given in the quality order, and returns its status.
template <typename Scorer>
[[nodiscard]] StageStatus rankByScore(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, const Scorer& scorer, Selected& result)
{
  const Index unique = result.unique;
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<float> scores;
  if (!scores.allocate(arena, unique, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  StageStatus status = scorer(std::as_const(result.ranked).data(), unique, scores.data());
  if (status != StageStatus::kComplete) {
    return status;
  }
  DeviceSpan<Index> kept;
  Index keptCount = 0U;
  status = algorithms::selectIndices(runtime, arena, stream, unique, detail::ScoredToKeep{std::as_const(scores).data()}, kept, keptCount, ArenaEnd::kScratch);
  ++result.readbacks;
  if (status != StageStatus::kComplete) {
    return status;
  }
  DeviceSpan<Index> keys;
  DeviceSpan<Index> sortedKeys;
  DeviceSpan<Index> order;
  DeviceSpan<Index> ranked;
  if (!keys.allocate(arena, keptCount, ArenaEnd::kScratch) || !sortedKeys.allocate(arena, keptCount, ArenaEnd::kScratch) || !order.allocate(arena, keptCount, ArenaEnd::kScratch) || !ranked.allocate(arena, keptCount)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, keptCount, detail::ScoreKeys{.scores = std::as_const(scores).data(), .kept = std::as_const(kept).data(), .keys = keys.data()});
  status = algorithms::sortPairs(runtime, arena, stream, std::as_const(keys).data(), sortedKeys.data(), std::as_const(kept).data(), order.data(), keptCount, 32);
  if (status != StageStatus::kComplete) {
    return status;
  }
  algorithms::forEach(runtime, stream, keptCount, algorithms::Gather<Index>{.from = std::as_const(result.ranked).data(), .indices = std::as_const(order).data(), .to = ranked.data()});
  result.ranked = ranked;
  result.unique = keptCount;
  return StageStatus::kComplete;
}

/// GlobalTrackSelection::select over \a records (\a recordCount of them) into \a
/// mask (\a rows entries): the same ranked and selected records, duplicates,
/// mismatches and rounds. A record's \a sharedInnermost innermost clusters
/// are shareable. With a \a scorer the records are taken by its score
/// (`rankByScore`); with `NoScorer`, in the quality order.
template <std::size_t K, typename RecordView, typename Scorer = NoScorer>
[[nodiscard]] StageStatus select(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, const RecordView& records, Index recordCount, std::uint8_t* mask, Index rows, std::uint32_t sharedInnermost, Selected& result, [[maybe_unused]] const Scorer& scorer = {})
{
  result = {};
  algorithms::detail::requireItems(recordCount);
  if (recordCount == 0U) {
    // No rounds, but the next iteration may follow the earlier tracks again,
    // and that follow bids in the slots.
    if (!result.ranked.allocate(arena, 0U) || !result.selected.allocate(arena, 0U) || !result.slots.allocate(arena, rows)) {
      return StageStatus::kOutOfMemory;
    }
    return StageStatus::kComplete;
  }
  const std::int32_t keyEndBit = algorithms::keyBits(rows);

  // The unique records in key order, their duplicates counted.
  DeviceSpan<Index> unique;
  {
    auto scratch = arena.scope(ArenaEnd::kScratch);
    DeviceSpan<Index> keys;
    DeviceSpan<Index> word;
    DeviceSpan<Index> sortedWord;
    DeviceSpan<Index> permutation;
    DeviceSpan<Index> nextPermutation;
    if (!keys.allocate(arena, K * std::size_t{recordCount}, ArenaEnd::kScratch) || !word.allocate(arena, recordCount, ArenaEnd::kScratch) || !sortedWord.allocate(arena, recordCount, ArenaEnd::kScratch) || !permutation.allocate(arena, recordCount, ArenaEnd::kScratch) || !nextPermutation.allocate(arena, recordCount, ArenaEnd::kScratch)) {
      return StageStatus::kOutOfMemory;
    }
    algorithms::forEach(runtime, stream, recordCount, detail::WriteKeys<K>{.clusters = records.clusters, .count = records.count, .records = recordCount, .noCluster = rows, .keys = keys.data()});
    algorithms::forEach(runtime, stream, recordCount, algorithms::Iota{.out = permutation.data()});
    Index* current = permutation.data();
    Index* next = nextPermutation.data();
    for (auto w = static_cast<std::uint32_t>(K); w-- > 0U;) {
      algorithms::forEach(runtime, stream, recordCount, algorithms::Gather<Index>{.from = std::as_const(keys).data() + (w * recordCount), .indices = current, .to = word.data()});
      const StageStatus sorted = algorithms::sortPairs(runtime, arena, stream, std::as_const(word).data(), sortedWord.data(), current, next, recordCount, keyEndBit);
      if (sorted != StageStatus::kComplete) {
        return sorted;
      }
      std::swap(current, next);
    }

    DeviceSpan<std::uint8_t> head;
    DeviceSpan<Index> headPosition;
    DeviceSpan<Index> runHead;
    DeviceSpan<Index> counts;
    if (!head.allocate(arena, recordCount, ArenaEnd::kScratch) || !headPosition.allocate(arena, recordCount, ArenaEnd::kScratch) || !runHead.allocate(arena, recordCount, ArenaEnd::kScratch) || !counts.allocate(arena, 2U, ArenaEnd::kScratch)) {
      return StageStatus::kOutOfMemory;
    }
    algorithms::forEach(runtime, stream, recordCount,
                        detail::MarkHeads<K>{
                          .keys = std::as_const(keys).data(),
                          .permutation = current,
                          .records = recordCount,
                          .head = head.data(),
                          .headPosition = headPosition.data(),
                        });
    const StageStatus scanned = algorithms::inclusiveScan(runtime, arena, stream, std::as_const(headPosition).data(), runHead.data(), recordCount, algorithms::MaxOf{});
    if (scanned != StageStatus::kComplete) {
      return scanned;
    }
    runtime.fill(counts.data(), 0U, 2U * sizeof(Index), stream);
    algorithms::forEach(runtime, stream, recordCount,
                        detail::CountDuplicates<RecordView>{
                          .records = records,
                          .permutation = current,
                          .head = std::as_const(head).data(),
                          .runHead = std::as_const(runHead).data(),
                          .counts = counts.data(),
                        });
    // Read back with the heads' count: selectIndices synchronises.
    std::array<Index, 2> counted{};
    download(counts, counted.data(), 2U, stream);
    ++result.readbacks;

    // The heads' positions on the scratch end, then their records: `unique`
    // on the base end.
    DeviceSpan<Index> positions;
    Index heads = 0U;
    const StageStatus selected = algorithms::selectIndices(runtime, arena, stream, recordCount, algorithms::NonZero<std::uint8_t>{std::as_const(head).data()}, positions, heads, ArenaEnd::kScratch);
    ++result.readbacks;
    if (selected != StageStatus::kComplete) {
      return selected;
    }
    result.duplicates = counted[0];
    result.mismatches = counted[1];
    result.unique = heads;
    if (!unique.allocate(arena, heads)) {
      return StageStatus::kOutOfMemory;
    }
    algorithms::forEach(runtime, stream, heads, algorithms::Gather<Index>{.from = current, .indices = std::as_const(positions).data(), .to = unique.data()});
  }

  // The quality order.
  if (!result.ranked.allocate(arena, result.unique)) {
    return StageStatus::kOutOfMemory;
  }
  {
    const Index uniqueCount = result.unique;
    auto scratch = arena.scope(ArenaEnd::kScratch);
    DeviceSpan<std::uint64_t> keys;
    DeviceSpan<std::uint64_t> sortedKeys;
    if (!keys.allocate(arena, uniqueCount, ArenaEnd::kScratch) || !sortedKeys.allocate(arena, uniqueCount, ArenaEnd::kScratch)) {
      return StageStatus::kOutOfMemory;
    }
    algorithms::forEach(runtime, stream, uniqueCount,
                        detail::QualityKeys<RecordView>{
                          .records = records,
                          .unique = std::as_const(unique).data(),
                          .keys = keys.data(),
                        });
    const StageStatus sorted = algorithms::sortPairs(runtime, arena, stream, std::as_const(keys).data(), sortedKeys.data(), std::as_const(unique).data(), result.ranked.data(), uniqueCount, track_selection::kQualityKeyBits);
    if (sorted != StageStatus::kComplete) {
      return sorted;
    }
  }

  if constexpr (!std::is_same_v<Scorer, NoScorer>) {
    const StageStatus scored = rankByScore(runtime, arena, stream, scorer, result);
    if (scored != StageStatus::kComplete) {
      return scored;
    }
  }
  const Index uniqueCount = result.unique;

  // The rank arrays and the rounds.
  DeviceSpan<ClusterList<K>> rankClusters;
  DeviceSpan<std::uint8_t> rankCount;
  DeviceSpan<Index> priority;
  DeviceSpan<std::uint8_t> live;
  DeviceSpan<std::uint8_t> accepted;
  DeviceSpan<Index> slotAll;
  DeviceSpan<Index> slotExclusive;
  if (!rankClusters.allocate(arena, uniqueCount) || !rankCount.allocate(arena, uniqueCount) || !priority.allocate(arena, uniqueCount) || !live.allocate(arena, uniqueCount) || !accepted.allocate(arena, uniqueCount) || !slotAll.allocate(arena, rows) || !slotExclusive.allocate(arena, rows)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, uniqueCount,
                      track_selection::RankFill<K>{
                        .clusters = records.clusters,
                        .count = records.count,
                        .ranked = std::as_const(result.ranked).data(),
                        .unique = uniqueCount,
                        .rankClusters = rankClusters.data(),
                        .rankCount = rankCount.data(),
                        .priority = priority.data(),
                        .live = live.data(),
                        .accepted = accepted.data(),
                      });
  runtime.fill(slotAll.data(), 0U, std::size_t{rows} * sizeof(Index), stream);
  runtime.fill(slotExclusive.data(), 0U, std::size_t{rows} * sizeof(Index), stream);
  const track_selection::BidReset<K> reset{rankClusters.data(), rankCount.data(), live.data(), slotAll.data(), slotExclusive.data()};
  const track_selection::Bid<K> bid{rankClusters.data(), rankCount.data(), live.data(), priority.data(), slotAll.data(), slotExclusive.data(), sharedInnermost};
  const track_selection::Decide<K> decide{rankClusters.data(), rankCount.data(), live.data(), accepted.data(), priority.data(), slotAll.data(), slotExclusive.data(), mask, sharedInnermost};
  // The first pass prunes the records an earlier iteration's tracks exclude;
  // each later one is a round. A pass that leaves a record live raises the
  // flag, so the raising passes are the host's rounds; each round accepts at
  // least the best live record, so there are at most `uniqueCount`.
  bool first = true;
  const auto rounds = algorithms::sweepToFixedPoint<1U>(runtime, arena, stream, uniqueCount, [&](Index* flags) {
    if (!first) {
      algorithms::forEach(runtime, stream, uniqueCount, reset);
      algorithms::forEach(runtime, stream, uniqueCount, bid);
      algorithms::forEach(runtime, stream, uniqueCount, decide);
    }
    first = false;
    algorithms::forEach(runtime, stream, uniqueCount, track_selection::Prune<K>{rankClusters.data(), rankCount.data(), live.data(), mask, sharedInnermost, flags});
  });
  if (rounds.status != StageStatus::kComplete) {
    return rounds.status;
  }
  result.rounds = rounds.changingSweeps;
  result.slots = slotAll;
  result.readbacks += rounds.changingSweeps + 1U;

  // The accepted ranks, best first, on the scratch end, then as record
  // indices.
  auto scratch = arena.scope(ArenaEnd::kScratch);
  DeviceSpan<Index> acceptedRanks;
  Index tracks = 0U;
  const StageStatus compacted = algorithms::selectIndices(runtime, arena, stream, uniqueCount, algorithms::NonZero<std::uint8_t>{std::as_const(accepted).data()}, acceptedRanks, tracks, ArenaEnd::kScratch);
  ++result.readbacks;
  if (compacted != StageStatus::kComplete) {
    return compacted;
  }
  if (!result.selected.allocate(arena, tracks)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, tracks, algorithms::Gather<Index>{.from = std::as_const(result.ranked).data(), .indices = std::as_const(acceptedRanks).data(), .to = result.selected.data()});
  result.tracks = tracks;
  return StageStatus::kComplete;
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::track_selection_glue

#endif // GTRK_TRACKING_GPU_TRACKSELECTIONGLUE_CUH_

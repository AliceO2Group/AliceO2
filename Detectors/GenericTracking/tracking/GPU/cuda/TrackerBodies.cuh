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

/// \file TrackerBodies.cuh
/// \brief The device tracker's own functors (DeviceTracker.cuh), apart from
///        its launches, so that a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_TRACKERBODIES_CUH_
#define GTRK_TRACKING_GPU_TRACKERBODIES_CUH_

#include "ContinuationBodies.cuh"
#include "FlatBodies.cuh"
#include "LaneGroup.cuh"
#include "Platform.cuh"

#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/ElementFunctors.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/InactiveMatch.h"
#include "GenericTracking/Tracking/InactiveRows.h"
#include "GenericTracking/Tracking/LooperTag.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/NeighbourStage.h"
#include "GenericTracking/Tracking/OverlapPartners.h"
#include "GenericTracking/Tracking/RoadCount.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/TrackJoin.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Tracking/TrackletStage.h"
#include "GenericTracking/Tracking/TripletStage.h"

#include "GPUCommonAlgorithmCore.h"

// The flat runs' chunk storage, on the host side of their launching units.
#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceStageOutput.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#include "GenericTracking/Tracking/GPU/DeviceTracker.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE
{

namespace tracker_detail
{

/// The lanes that follow one track together, on every iteration: a step's
/// window holds many
/// candidates, each an update, and the lookahead confirms every row passing
/// by the next step's search -- long windows a group shares. 16 on both
/// backends, for warps of 32 and waves of 64 alike.
inline constexpr std::uint32_t kFollowLanes = 16U;

/// Whether a source has a query (`TrackletWalk::hasQuery`), for the
/// tracklet launch's list.
template <typename Walk>
struct HasQuery {
  Walk walk;
  GPUdi() bool operator()(std::uint32_t source) const { return walk.hasQuery(source); }
};

/// The kept tracks' rows in \a mask as \a after has them: the mask before the
/// selection plus what the kept tracks hold, as the host's `dropTracks`
/// rebuilds it. Two kept tracks sharing a row store the same byte.
template <std::size_t K>
struct RestoreRows {
  const ClusterList<K>* clusters = nullptr;
  const std::uint8_t* count = nullptr;
  const std::uint8_t* after = nullptr;
  std::uint8_t* mask = nullptr;
  GPUdi() void operator()(std::uint32_t track) const
  {
    for (std::uint32_t position = 0; position < count[track]; ++position) {
      const auto row = clusters[track].index[position];
      mask[row] = after[row];
    }
  }
};

/// A listed proposal's key (`choiceKey`: its row, then its chi2) and its
/// place, for the arbitration (`firstPerKey`).
struct PartnerKeys {
  const std::uint32_t* row = nullptr;
  const Scalar* chi2 = nullptr;
  const std::uint32_t* listed = nullptr;
  std::uint64_t* keys = nullptr;
  std::uint32_t* positions = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto position = listed[at];
    keys[at] = choiceKey<false>(row[position], chi2[position]);
    positions[at] = position;
  }
};

/// Whether the sorted entry at \a at is the first of its key's high half
/// (`choiceKey`'s thing chosen): a flag per entry, by its place.
struct FirstOfKey {
  const std::uint64_t* keys = nullptr;
  const std::uint32_t* sorted = nullptr;
  std::uint8_t* won = nullptr;
  GPUdi() void operator()(std::uint32_t at) const { won[sorted[at]] = (at == 0U || (keys[at] >> 32U) != (keys[at - 1U] >> 32U)) ? 1U : 0U; }
};

/// Per track \a at, where its winners begin among the winners ordered by
/// track: the first whose track is not below it.
struct LowerBounds {
  const std::uint32_t* tracks = nullptr;
  std::uint32_t count = 0U;
  std::uint32_t* offsets = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    offsets[at] = o2::gpu::CAAlgo::partitionPoint(0U, count, [&](std::uint32_t i) { return tracks[i] < at; });
  }
};

/// A track index as columns: the candidates of the next iteration's overlap
/// partners the follow of earlier tracks changed.
struct TrackIndexColumns {
  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  template <template <class> class C>
  struct RecordT {
    // NOLINTNEXTLINE(readability-identifier-naming): the columns are named after the fields
    MEMLAYOUT_APPLY(RecordT, track)
    C<std::uint32_t> track;
  };
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)
};

/// Per candidate \a at, its range of the claims ordered by track: the first
/// claim of its track and the first of the next.
struct HeldRange {
  const std::uint32_t* candidates = nullptr;
  const std::uint32_t* claimTracks = nullptr; ///< ascending
  std::uint32_t claimCount = 0U;
  std::uint32_t* begin = nullptr;
  std::uint32_t* end = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto bound = [&](std::uint32_t track) { return o2::gpu::CAAlgo::partitionPoint(0U, claimCount, [&](std::uint32_t i) { return claimTracks[i] < track; }); };
    begin[at] = bound(candidates[at]);
    end[at] = bound(candidates[at] + 1U);
  }
};

/// A candidate's partners to fit: those it holds and its winners, where it
/// has winners; none else.
struct EntryCounts {
  const std::uint32_t* winnerOffsets = nullptr;
  const std::uint32_t* heldBegin = nullptr;
  const std::uint32_t* heldEnd = nullptr;
  std::uint32_t* counts = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto winners = winnerOffsets[at + 1U] - winnerOffsets[at];
    counts[at] = winners != 0U ? (heldEnd[at] - heldBegin[at]) + winners : 0U;
  }
};

/// A candidate's partners to fit into its place: those it holds, then its
/// winners, flagged fresh, in their order of proposal.
struct FillEntries {
  const std::uint32_t* winnerOffsets = nullptr;
  const std::uint32_t* winners = nullptr;
  const std::uint32_t* proposedRow = nullptr;
  const Scalar* proposedPath = nullptr;
  const std::uint32_t* heldBegin = nullptr;
  const std::uint32_t* heldEnd = nullptr;
  const std::uint32_t* heldRows = nullptr;
  const Scalar* heldPaths = nullptr;
  const std::uint32_t* offsets = nullptr;
  std::uint32_t* rows = nullptr;
  Scalar* paths = nullptr;
  std::uint8_t* fresh = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    if (winnerOffsets[at + 1U] == winnerOffsets[at]) {
      return;
    }
    auto to = offsets[at];
    for (auto from = heldBegin[at]; from < heldEnd[at]; ++from, ++to) {
      rows[to] = heldRows[from];
      paths[to] = heldPaths[from];
      fresh[to] = 0U;
    }
    for (auto from = winnerOffsets[at]; from < winnerOffsets[at + 1U]; ++from, ++to) {
      rows[to] = proposedRow[winners[from]];
      paths[to] = proposedPath[winners[from]];
      fresh[to] = 1U;
    }
  }
};

/// A candidate's new claims: its winners where its fit with them was kept.
struct ClaimCounts {
  const std::uint32_t* winnerOffsets = nullptr;
  const std::uint8_t* kept = nullptr;
  std::uint32_t* counts = nullptr;
  GPUdi() void operator()(std::uint32_t at) const { counts[at] = kept[at] != 0U ? winnerOffsets[at + 1U] - winnerOffsets[at] : 0U; }
};

/// A kept candidate's fresh partners claimed, from \a claimOffsets[at] on,
/// each taken in the used mask.
struct PlaceClaims {
  const std::uint32_t* candidates = nullptr;
  const std::uint8_t* kept = nullptr;
  const std::uint32_t* offsets = nullptr;
  const std::uint32_t* rows = nullptr;
  const Scalar* paths = nullptr;
  const std::uint8_t* fresh = nullptr;
  const std::uint32_t* claimOffsets = nullptr;
  ColumnsView<PartnerClaimColumns::template RecordT> claims;
  std::uint8_t* used = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    if (kept[at] == 0U) {
      return;
    }
    auto to = claimOffsets[at];
    for (auto from = offsets[at]; from < offsets[at + 1U]; ++from) {
      if (fresh[from] == 0U) {
        continue;
      }
      claims.track[to] = candidates[at];
      claims.row[to] = rows[from];
      claims.path[to] = paths[from];
      ++to;
      used[rows[from]] = kExclusive;
    }
  }
};

/// The rows of the partners of a track whose fit with them failed, freed.
struct ReleaseRows {
  const std::uint8_t* kept = nullptr;
  const std::uint32_t* offsets = nullptr;
  const std::uint32_t* rows = nullptr;
  std::uint8_t* used = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    if (kept[at] != 0U) {
      return;
    }
    for (auto from = offsets[at]; from < offsets[at + 1U]; ++from) {
      used[rows[from]] = kFree;
    }
  }
};

/// A chunk's storage of the tracklet stage's flat run, which its fill writes and
/// its test and emit read: the contexts of its sources (`SourceContext`, the
/// vertex cache, `BetweenSource`) and of each one's queries (`QueryContext`, the
/// vertex intervals). A pair's key is the source's slot in the chunk (24 bits)
/// and its query's position among the source's out-links (8).
template <typename Walk>
struct FlatTrackletChunk {
  using SourceContext = typename Walk::SourceContext;
  using QueryContext = typename Walk::QueryContext;
  using CompatibleVertex = typename Walk::CompatibleVertex;
  using Between = typename Walk::Between;
  static constexpr std::uint32_t kVertexCapacity = Walk::kVertexCapacity;
  static constexpr std::uint32_t kQueryBits = 8U;
  struct Source {
    SourceContext context;
    CompatibleVertex vertices[kVertexCapacity];
    Between between;
  };
  struct Query {
    QueryContext context;
    SecondRange intervals[kVertexCapacity];
    bool hasIntervals = false;
  };
  /// A fill's bookkeeping over one source's walk (`note`).
  struct FillState {
    bool stored = false;
    std::uint32_t query = 0U;
    std::uint32_t lastLink = 0U;
  };
  std::uint32_t queriesPerSource = 1U; ///< the most out-links of a layer
  Source* sources = nullptr;           ///< per chunk element
  Query* queries = nullptr;            ///< per chunk element, `queriesPerSource` each
  std::uint32_t sourceBegin = 0U;

  [[nodiscard]] GPUdi() std::uint32_t sourceOf(const flat::CandidatePair& pair) const { return (pair.key >> kQueryBits) + sourceBegin; }
  [[nodiscard]] GPUdi() const Source& source(const flat::CandidatePair& pair) const { return sources[pair.key >> kQueryBits]; }
  [[nodiscard]] GPUdi() const Query& query(const flat::CandidatePair& pair) const { return queries[((pair.key >> kQueryBits) * queriesPerSource) + (pair.key & ((1U << kQueryBits) - 1U))]; }
  /// A candidate's key, its source and query noted in \a state: the source's
  /// context stored at its first candidate, a query's at its first; a
  /// query's number counts the queries with candidates before it. \a store
  /// whether this thread writes the contexts.
  [[nodiscard]] GPUdi() std::uint32_t note(FillState& state, std::uint32_t slot, bool store, const SourceContext& source, const CompatibleVertex* cachedVertices, const Between& between, const QueryContext& context, const SecondRange* intervals) const
  {
    if (!state.stored) {
      if (store) {
        sources[slot].context = source;
        for (std::uint32_t i = 0; i < source.cachedCount; ++i) {
          sources[slot].vertices[i] = cachedVertices[i];
        }
        sources[slot].between = between;
        keep(slot, 0U, context, intervals);
      }
      state.stored = true;
      state.lastLink = context.linkIndex;
      state.query = 0U;
    } else if (context.linkIndex != state.lastLink) {
      state.lastLink = context.linkIndex;
      ++state.query;
      if (store) {
        keep(slot, state.query, context, intervals);
      }
    }
    return (slot << kQueryBits) | state.query;
  }
  GPUdi() void keep(std::uint32_t slot, std::uint32_t query, const QueryContext& context, const SecondRange* intervals) const
  {
    Query& out = queries[(slot * queriesPerSource) + query];
    out.context = context;
    out.hasIntervals = intervals != nullptr;
    if (intervals != nullptr) {
      for (std::uint32_t i = 0; i < kVertexCapacity; ++i) {
        out.intervals[i] = intervals[i];
      }
    }
  }
};

/// The walk of the tracklet stage's flat run (`FlatTracklets`), what its count,
/// fill and emit kernels take: the candidates per source
/// (`TrackletWalk::forEachCandidate`), their contexts, and the record `record`.
template <typename Walk>
struct FlatTrackletWalk {
  using Chunk = FlatTrackletChunk<Walk>;
  /// The lanes that walk one source together in the fill: one thread a
  /// source, or a group of lanes (`WarpGroup`).
  static constexpr std::uint32_t kFillLanes = gpu::kFillLanes;
  Walk walk;
  Chunk chunk;

  [[nodiscard]] GPUdi() std::uint32_t count(std::uint32_t element) const { return walk.candidateCount(element); }
  template <typename Sink>
  GPUdi() void fill(std::uint32_t element, std::uint32_t position, Sink& sink) const
  {
    const std::uint32_t slot = position - chunk.sourceBegin;
    typename Chunk::FillState state;
    const auto one = [&](const typename Walk::SourceContext& source, const typename Walk::CompatibleVertex* cachedVertices, const typename Walk::Between& between, const typename Walk::QueryContext& context, const SecondRange* intervals, const MeasurementView&, std::uint32_t targetRow) { sink.put(targetRow, chunk.note(state, slot, true, source, cachedVertices, between, context, intervals)); };
    walk.forEachCandidate(element, one);
  }
  /// `fill` by the lanes of \a group in step (`forEachCandidate`): a step's
  /// candidates in lane order at the sink's next positions, so the list is
  /// the serial walk's. The bookkeeping on the step's ballot, alike on every
  /// lane; lane 0 stores.
  template <typename Sink, typename Group>
  GPUdi() void fill(std::uint32_t element, std::uint32_t position, Sink& sink, const Group& group) const
  {
    const std::uint32_t slot = position - chunk.sourceBegin;
    const std::uint32_t lane = group.lane();
    typename Chunk::FillState state;
    const auto step = [&](const typename Walk::SourceContext& source, const typename Walk::CompatibleVertex* cachedVertices, const typename Walk::Between& between, const typename Walk::QueryContext& context, const SecondRange* intervals, const MeasurementView&, std::uint32_t targetRow, bool has) {
      const std::uint64_t mask = group.ballot(has);
      if (mask == 0U) {
        return;
      }
      sink.putStep(mask, lane, has, targetRow, chunk.note(state, slot, lane == 0U, source, cachedVertices, between, context, intervals));
    };
    walk.forEachCandidate(element, step, group);
  }
  [[nodiscard]] GPUdi() std::uint32_t sourceOf(const flat::CandidatePair& pair) const { return chunk.sourceOf(pair); }
  [[nodiscard]] GPUdi() Tracklet emit(std::uint32_t, const flat::CandidatePair& pair, std::uint32_t) const
  {
    const auto& source = chunk.source(pair);
    const PairPoint target = pairPointAt(walk.columns(), pair.row);
    return walk.record(source.context.at.row, pair.row, chunk.query(pair).context.linkIndex, source.context.point, target);
  }
};

/// The tracklet stage as a flat run: the walk of `FlatTrackletWalk`, the test
/// `testCandidate` and, on a link that may not start a triplet path, a window
/// of the tracklets into the source (`glue::SourceWindows`).
template <typename Stage>
struct FlatTracklets {
  using Walk = FlatTrackletWalk<typename Stage::Walk>;
  using Chunk = typename Walk::Chunk;
  Stage stage;
  glue::SourceWindows windows; ///< into the sources of the part under way
  Chunk chunk;

  [[nodiscard]] Walk walk() const { return {.walk = stage, .chunk = chunk}; }
  [[nodiscard]] GPUdi() bool test(std::uint32_t, const flat::CandidatePair& pair) const
  {
    const auto& source = chunk.source(pair);
    const auto& query = chunk.query(pair);
    const MeasurementView columns = stage.columns();
    const PairPoint target = pairPointAt(columns, pair.row);
    BetweenMemo memos[Stage::kVertexCapacity];
    const std::uint32_t link = query.context.linkIndex;
    return stage.testCandidate(source.context, source.vertices, memos, source.between, query.context, query.hasIntervals ? query.intervals : nullptr, columns, pair.row, target) && (windows.mayStart[link] || windows.hold(source.context.at.row, link, Stage::dipOf(source.context.point, target)));
  }
  /// The chunk's storage on the scratch end of \a arena (the launching units' host side).
  [[nodiscard]] bool beginChunk(DeviceArena& arena, std::uint32_t begin, std::uint32_t count, std::uint32_t);

  [[nodiscard]] std::size_t contextBytes(std::uint32_t count) const { return std::size_t{count} * (sizeof(typename Chunk::Source) + (std::size_t{chunk.queriesPerSource} * sizeof(typename Chunk::Query))); }
  [[nodiscard]] std::size_t pairBytes() const { return 0U; }
};

/// A chunk's storage of the triplet stage's flat run: the first tracklets'
/// contexts (`FirstContext`), which its fill writes, and the pairs' fits, which
/// its test does where it passes.
template <DetectorLayout Det>
struct FlatTripletChunk {
  using Context = typename TripletWalk<Det>::FirstContext;
  Context* contexts = nullptr;      ///< per chunk element
  TripletFitResult* fits = nullptr; ///< per chunk pair, where the test passed
  std::uint8_t* kinked = nullptr;
  std::uint32_t sourceBegin = 0U;

  [[nodiscard]] GPUdi() const Context& context(const flat::CandidatePair& pair) const { return contexts[pair.key - sourceBegin]; }
};

/// The walk of the triplet stage's flat run (`FlatTriplets`), what its count,
/// fill and emit kernels take: the candidates per first tracklet
/// (`TripletWalk::prepareFirst` and `forEachWindowCandidate`), its context, and
/// the record from the fit the test kept.
template <DetectorLayout Det>
struct FlatTripletWalk {
  TripletWalk<Det> walk;
  FlatTripletChunk<Det> chunk;

  [[nodiscard]] GPUdi() std::uint32_t count(std::uint32_t element) const { return walk.candidateCount(element); }
  template <typename Sink>
  GPUdi() void fill(std::uint32_t element, std::uint32_t position, Sink& sink) const
  {
    typename FlatTripletChunk<Det>::Context context;
    if (!walk.prepareFirst(element, context)) {
      return; // no candidates: the context is never read
    }
    chunk.contexts[position - chunk.sourceBegin] = context;
    const auto one = [&](std::uint32_t candidateIndex) { sink.put(candidateIndex, position); };
    walk.forEachWindowCandidate(context, one);
  }
  [[nodiscard]] GPUdi() std::uint32_t sourceOf(const flat::CandidatePair& pair) const { return pair.key; }
  [[nodiscard]] GPUdi() Triplet emit(std::uint32_t k, const flat::CandidatePair& pair, std::uint32_t) const { return walk.record(chunk.context(pair), pair.row, chunk.fits[k], chunk.kinked[k] != 0U); }
};

/// The triplet stage as a flat run: the walk of `FlatTripletWalk`, the test
/// `testCandidate` with its fit kept per pair for `record`; with \a Shape,
/// the shape-testing stage.
template <DetectorLayout Det, bool Shape = false>
struct FlatTriplets {
  using Stage = TripletStage<Det, Shape>;
  Stage stage;
  FlatTripletChunk<Det> chunk;

  [[nodiscard]] FlatTripletWalk<Det> walk() const { return {.walk = stage, .chunk = chunk}; }
  [[nodiscard]] GPUdi() bool test(std::uint32_t k, const flat::CandidatePair& pair) const
  {
    TripletFitResult fit;
    bool isKinked = false;
    typename Stage::GapRowMemo memo;
    if (!stage.testCandidate(chunk.context(pair), pair.row, memo, fit, isKinked)) {
      return false;
    }
    chunk.fits[k] = fit;
    chunk.kinked[k] = isKinked ? std::uint8_t{1} : std::uint8_t{0};
    return true;
  }
  /// The chunk's storage on the scratch end of \a arena (the launching units' host side).
  [[nodiscard]] bool beginChunk(DeviceArena& arena, std::uint32_t begin, std::uint32_t sources, std::uint32_t pairs);

  [[nodiscard]] std::size_t contextBytes(std::uint32_t sources) const { return std::size_t{sources} * sizeof(typename FlatTripletChunk<Det>::Context); }
  [[nodiscard]] std::size_t pairBytes() const { return sizeof(TripletFitResult) + 1U; }
};

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
template <typename Stage>
bool FlatTracklets<Stage>::beginChunk(DeviceArena& arena, std::uint32_t begin, std::uint32_t count, std::uint32_t)
{
  if (count > (std::uint32_t{1U} << (32U - Chunk::kQueryBits))) {
    return false; // more sources in the chunk than the key numbers: the run fails for memory
  }
  chunk.sourceBegin = begin;
  DeviceSpan<typename Chunk::Source> sourceStorage;
  DeviceSpan<typename Chunk::Query> queryStorage;
  if (!sourceStorage.allocate(arena, std::max<std::size_t>(count, 1U), ArenaEnd::kScratch) || !queryStorage.allocate(arena, std::max<std::size_t>(std::size_t{count} * chunk.queriesPerSource, 1U), ArenaEnd::kScratch)) {
    return false;
  }
  chunk.sources = sourceStorage.data();
  chunk.queries = queryStorage.data();
  return true;
}

template <DetectorLayout Det, bool Shape>
bool FlatTriplets<Det, Shape>::beginChunk(DeviceArena& arena, std::uint32_t begin, std::uint32_t sources, std::uint32_t pairs)
{
  chunk.sourceBegin = begin;
  DeviceSpan<typename FlatTripletChunk<Det>::Context> contextStorage;
  DeviceSpan<TripletFitResult> fitStorage;
  DeviceSpan<std::uint8_t> kinkedStorage;
  if (!contextStorage.allocate(arena, std::max<std::size_t>(sources, 1U), ArenaEnd::kScratch) || !fitStorage.allocate(arena, std::max<std::size_t>(pairs, 1U), ArenaEnd::kScratch) || !kinkedStorage.allocate(arena, std::max<std::size_t>(pairs, 1U), ArenaEnd::kScratch)) {
    return false;
  }
  chunk.contexts = contextStorage.data();
  chunk.fits = fitStorage.data();
  chunk.kinked = kinkedStorage.data();
  return true;
}
#endif

/// A slice's roads as the iteration's fit takes them (`RoadRows`): each
/// road's rows and their count.
template <std::size_t K>
struct CapturedRoadOf {
  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  template <template <class> class C>
  struct RecordT {
    // NOLINTNEXTLINE(readability-identifier-naming): the columns are named after the fields
    MEMLAYOUT_APPLY(RecordT, rows, count)
    C<ClusterList<K>> rows;
    C<std::uint8_t> count;
  };
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)
};

/// One road of a slice captured into \a roads, by its index.
template <DetectorLayout Det>
struct CaptureRoad {
  RoadRows<Det> rows;
  ColumnsView<CapturedRoadOf<maxChainLayers<Det>>::template RecordT> roads;

  GPUdi() void operator()(std::uint32_t road) const
  {
    roads.count[road] = static_cast<std::uint8_t>(rows.capture(road, roads.rows[road].index));
  }
};

/// The fit of the captured roads, one element per road: \a fit
/// (`RoadRowsFit`) on its rows where they are.
template <typename Fit, std::size_t K>
struct CapturedRoadFit {
  Fit fit;
  ColumnsConstView<CapturedRoadOf<K>::template RecordT> roads;

  template <typename Emitter>
  GPUdi() void operator()(std::uint32_t road, Emitter& emitter) const
  {
    fit(roads.rows[road].index, roads.count[road], emitter);
  }
};

/// The fit's order of the captured roads, a key and the index per road:
/// the road's layer pattern in the high word, its first row's azimuth in the
/// low word, so that the roads a warp fits in turn have the same layers and
/// neighbouring material cells.
template <DetectorLayout Det, std::size_t K>
struct RoadOrderKey {
  const TrackingGeometry<Det>* geometry;
  const TimeFrame<Det>* frame;
  ColumnsConstView<CapturedRoadOf<K>::template RecordT> roads;
  std::uint64_t* keys;
  std::uint32_t* indices;

  GPUdi() void operator()(std::uint32_t road) const
  {
    const std::uint32_t* rows = roads.rows[road].index;
    const auto columns = frame->measurements();
    std::uint32_t pattern = 0U;
    for (std::uint32_t i = 0; i < roads.count[road]; ++i) {
      pattern |= 1U << geometry->surface(columns.surface[rows[i]]).layer;
    }
    keys[road] = (static_cast<std::uint64_t>(pattern) << 32U) | orderedBits(atan2Of(columns.y[rows[0]], columns.x[rows[0]]));
    indices[road] = road;
  }
};

/// The listed tracks' outermost and innermost rows.
template <std::size_t K>
struct EndRows {
  const ClusterList<K>* clusters = nullptr;
  const std::uint8_t* count = nullptr;
  const std::uint32_t* listed = nullptr;
  std::uint32_t* ends = nullptr;
  std::uint32_t* starts = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto track = listed[at];
    ends[at] = clusters[track].index[count[track] - 1U];
    starts[at] = clusters[track].index[0];
  }
};

/// The swaps' sources and targets: the new first piece over its earlier slot.
struct LooperSwapRows {
  const std::uint32_t* swaps = nullptr; ///< new tracks' offsets
  const std::uint32_t* target = nullptr;
  std::uint32_t earlier = 0U;
  std::uint32_t* sources = nullptr;
  std::uint32_t* targets = nullptr;
  GPUdi() void operator()(std::uint32_t i) const
  {
    sources[i] = earlier + swaps[i];
    targets[i] = target[swaps[i]];
  }
};

/// Each kept new track's place among them.
struct RankOf {
  const std::uint32_t* kept = nullptr;
  std::uint32_t* rank = nullptr;
  GPUdi() void operator()(std::uint32_t i) const { rank[kept[i]] = i; }
};

/// A slot that is a new track moved to its kept place.
struct RemapSlots {
  const std::uint32_t* rank = nullptr;
  std::uint32_t earlier = 0U;
  std::uint32_t* slots = nullptr;
  GPUdi() void operator()(std::uint32_t i) const
  {
    if (slots[i] >= earlier) {
      slots[i] = earlier + rank[slots[i] - earlier];
    }
  }
};

/// Each circle's box width, for the widest.
struct BoxWidth {
  const looper::Circle* circles = nullptr;
  std::uint32_t* widths = nullptr;
  GPUdi() void operator()(std::uint32_t at) const { widths[at] = circles[at].box.width; }
};

/// The joined pieces' partners.
struct PartnersOf {
  const join::Choice* choices = nullptr;
  const std::uint32_t* joined = nullptr;
  std::uint32_t* partners = nullptr;
  GPUdi() void operator()(std::uint32_t at) const { partners[at] = choices[joined[at]].partner; }
};

/// A listed row's sort key, its sensor then its box start, and the row.
template <DetectorLayout Det>
struct SensorTimeKeys {
  const TimeFrame<Det>* frame = nullptr;
  const std::uint32_t* listed = nullptr;
  std::uint64_t* keys = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto measurements = frame->measurements();
    const auto row = listed[at];
    keys[at] = (std::uint64_t{measurements.surface[row]} << 32U) | std::uint64_t{measurements.timePS[row]};
  }
};

/// Each row's layer and its box's start (or, with \a ends, end) as one key:
/// sorted, the layers' rows in time (`follow::LayerOccupancy`, `SensorBegins`
/// over the layers).
template <DetectorLayout Det>
struct LayerTimeKeys {
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  bool ends = false;
  std::uint64_t* keys = nullptr;
  GPUdi() void operator()(std::uint32_t row) const
  {
    const auto measurements = frame->measurements();
    const auto box = timeBoxAt(measurements, row);
    keys[row] = (std::uint64_t{geometry->surface(measurements.surface[row]).layer} << 32U) | std::uint64_t{ends ? box.upper() : box.lower()};
  }
};

/// From the sorted keys: each entry's box start, and per sensor where its
/// rows begin -- the entry that starts a sensor's run fills the sensors from
/// the previous run's on, the last also those after it.
struct SensorBegins {
  const std::uint64_t* keys = nullptr;
  std::uint32_t count = 0U;
  std::uint32_t sensors = 0U;
  std::uint32_t* starts = nullptr;
  std::uint32_t* begin = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    starts[at] = static_cast<std::uint32_t>(keys[at]);
    const auto sensor = static_cast<std::uint32_t>(keys[at] >> 32U);
    const std::uint32_t previous = at == 0U ? 0U : static_cast<std::uint32_t>(keys[at - 1U] >> 32U) + 1U;
    if (at == 0U || sensor != static_cast<std::uint32_t>(keys[at - 1U] >> 32U)) {
      for (std::uint32_t s = previous; s <= sensor; ++s) {
        begin[s] = at;
      }
    }
    if (at + 1U == count) {
      for (std::uint32_t s = sensor + 1U; s <= sensors; ++s) {
        begin[s] = count;
      }
    }
  }
};

/// The winning choices: their rows marked used, their track, row and place
/// along the track listed.
struct TakeMatches {
  const match::Choice* choices = nullptr;
  const std::uint32_t* order = nullptr;
  std::uint32_t slots = 0U;
  std::uint8_t* used = nullptr;
  std::uint32_t* tracks = nullptr;
  std::uint32_t* rows = nullptr;
  Scalar* distance2 = nullptr;
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto& choice = choices[order[at]];
    used[choice.row] = kExclusive;
    tracks[at] = order[at] / slots;
    rows[at] = choice.row;
    distance2[at] = choice.distance2;
  }
};

} // namespace tracker_detail

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE

#endif

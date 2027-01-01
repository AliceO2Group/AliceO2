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

#include "Framework/ASoAHelpers.h"
#include "Framework/GroupedCombinations.h"
#include "Framework/GroupSlicer.h"
#include "Framework/TableBuilder.h"
#include "Framework/AnalysisDataModel.h"
#include <benchmark/benchmark.h>
#include <numeric>
#include <random>

namespace o2::aod
{
// A table with no index to collisions, so GroupSlicer passes it whole
namespace unrelated
{
DECLARE_SOA_COLUMN(A, a, float);
DECLARE_SOA_COLUMN(B, b, float);
DECLARE_SOA_COLUMN(C, c, float);
DECLARE_SOA_COLUMN(D, d, float);
DECLARE_SOA_COLUMN(E, e, float);
DECLARE_SOA_COLUMN(F, f, float);
DECLARE_SOA_COLUMN(G, g, float);
DECLARE_SOA_COLUMN(H, h, float);
} // namespace unrelated
DECLARE_SOA_TABLE(Unrelated, "AOD", "UNRELATED", unrelated::A, unrelated::B, unrelated::C, unrelated::D,
                  unrelated::E, unrelated::F, unrelated::G, unrelated::H);
} // namespace o2::aod

using namespace o2::framework;
using namespace o2::soa;

// Derived-data-like input: many collisions, and tracks in only a few of them.
// Per-collision slicing then produces mostly empty tables, so the cost of
// making a table dominates over the cost of iterating its rows.

namespace
{
constexpr int64_t defaultCollisionsPerTrack = 100; // 1% of the collisions have a track

using BinningType = ColumnBinningPolicy<o2::aod::collision::PosX, o2::aod::collision::PosY>;

struct SparseData {
  std::shared_ptr<arrow::Table> collisionTable;
  std::shared_ptr<arrow::Table> trackTable;
  std::shared_ptr<arrow::Table> unrelatedTable;
  ArrowTableSlicingCache slicingCache;
  SliceCache cache{nullptr};
  // The same index registered as unsorted: a key can be in only one of the
  // lists of a cache, as the sorted list is searched first
  ArrowTableSlicingCache unsortedSlicingCache;
  SliceCache unsortedCache{nullptr};

  explicit SparseData(int64_t nCollisions, int64_t collisionsPerTrack = defaultCollisionsPerTrack)
    : slicingCache{{{getLabelFromType<o2::aod::StoredTracks>(),
                     getMatcherFromTypeForKey<o2::aod::StoredTracks>(key()), key()}}},
      unsortedSlicingCache{{}, {{getLabelFromType<o2::aod::StoredTracks>(), getMatcherFromTypeForKey<o2::aod::StoredTracks>(key()), key()}}}
  {
    std::default_random_engine e1(1234567891);
    std::uniform_real_distribution<float> uniform_dist(0.f, 1.f);
    std::uniform_real_distribution<float> uniform_dist_x(-0.065f, 0.073f);
    std::uniform_real_distribution<float> uniform_dist_y(-0.320f, 0.360f);
    std::uniform_int_distribution<int> uniform_dist_int(0, 5);

    TableBuilder colBuilder;
    auto rowWriterCol = colBuilder.cursor<o2::aod::Collisions>();
    for (auto i = 0; i < nCollisions; ++i) {
      rowWriterCol(0, uniform_dist_int(e1),
                   uniform_dist_x(e1), uniform_dist_y(e1), uniform_dist(e1),
                   uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
                   uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
                   uniform_dist_int(e1), uniform_dist(e1),
                   uniform_dist_int(e1),
                   uniform_dist(e1), uniform_dist(e1));
    }
    collisionTable = colBuilder.finalize();

    TableBuilder trackBuilder;
    auto rowWriterTrack = trackBuilder.cursor<o2::aod::StoredTracks>();
    for (auto colIndex = 0; colIndex < nCollisions; colIndex += collisionsPerTrack) {
      rowWriterTrack(0, colIndex, 0,
                     uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
                     uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
                     uniform_dist(e1));
    }
    trackTable = trackBuilder.finalize();

    TableBuilder unrelatedBuilder;
    auto rowWriterUnrelated = unrelatedBuilder.cursor<o2::aod::Unrelated>();
    for (auto i = 0; i < 100; ++i) {
      rowWriterUnrelated(0, uniform_dist(e1), uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
                         uniform_dist(e1), uniform_dist(e1), uniform_dist(e1), uniform_dist(e1));
    }
    unrelatedTable = unrelatedBuilder.finalize();

    auto s = slicingCache.updateCacheEntry(0, trackTable);
    cache = SliceCache{&slicingCache};
    auto su = unsortedSlicingCache.updateCacheEntryUnsorted(0, trackTable);
    unsortedCache = SliceCache{&unsortedSlicingCache};
  }

  static std::string key()
  {
    return "fIndex" + cutString(getLabelFromType<o2::aod::Collisions>());
  }
};

void setCounters(benchmark::State& state, int64_t slices, int64_t rows)
{
  state.counters["Slices"] = static_cast<double>(slices);
  state.counters["Rows"] = static_cast<double>(rows);
  state.counters["Slices/s"] = benchmark::Counter(static_cast<double>(slices) * state.iterations(), benchmark::Counter::kIsRate);
}
} // namespace

// The path of a process(Collision const&, Tracks const&) signature: the slices
// are passed to the invoked function directly, as AnalysisTask does
static void BM_SparseGroupSlicer(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  o2::aod::StoredTracks tracks{data.trackTable};
  auto associated = std::make_tuple(tracks);

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    GroupSlicer slicer(collisions, associated, data.slicingCache);
    for (auto& slice : slicer) {
      [&](auto&&... tables) {
        (tables.bindInternalIndicesTo(&std::get<std::decay_t<decltype(tables)>>(associated)), ...);
        rows += (tables.size() + ...);
      }(slice.template prepareArgument<o2::aod::StoredTracks>());
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseGroupSlicer)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

// The same with a second associated table that has no index to collisions,
// as in process(Collision const&, Tracks const&, Unrelated const&): GroupSlicer
// passes that table whole for every collision
static void BM_SparseGroupSlicerUnrelated(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  o2::aod::StoredTracks tracks{data.trackTable};
  o2::aod::Unrelated unrelated{data.unrelatedTable};
  auto associated = std::make_tuple(tracks, unrelated);

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    GroupSlicer slicer(collisions, associated, data.slicingCache);
    for (auto& slice : slicer) {
      [&](auto&&... tables) {
        (tables.bindInternalIndicesTo(&std::get<std::decay_t<decltype(tables)>>(associated)), ...);
        rows += (tables.size() + ...);
      }(slice.template prepareArgument<o2::aod::StoredTracks>(), slice.template prepareArgument<o2::aod::Unrelated>());
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseGroupSlicerUnrelated)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

// The path of a process(Collision const&, SmallGroups<Tracks> const&) signature:
// the tracks are sliced through the unsorted cache. All tracks are selected, so
// the slices view the rows of each group in the slicing cache.
// The second argument is the number of collisions per track: 100 is the sparse
// case, 1 gives every collision a track, so that every group has rows.
template <typename T>
void runGroupSlicerSmallGroups(benchmark::State& state, T const& tracks, SparseData& data)
{
  o2::aod::Collisions collisions{data.collisionTable};
  auto associated = std::make_tuple(tracks);

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    GroupSlicer slicer(collisions, associated, data.unsortedSlicingCache);
    for (auto& slice : slicer) {
      [&](auto&&... tables) {
        (tables.bindInternalIndicesTo(&std::get<std::decay_t<decltype(tables)>>(associated)), ...);
        rows += (tables.size() + ...);
      }(slice.template prepareArgument<T>());
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

static void BM_SparseGroupSlicerSmallGroups(benchmark::State& state)
{
  SparseData data(state.range(0), state.range(1));
  SelectionVector all(data.trackTable->num_rows());
  std::iota(all.begin(), all.end(), 0);
  SmallGroups<o2::aod::StoredTracks> tracks{{data.trackTable}, std::move(all)};
  runGroupSlicerSmallGroups(state, tracks, data);
}

BENCHMARK(BM_SparseGroupSlicerSmallGroups)->ArgsProduct({benchmark::CreateRange(1 << 10, 1 << 16, 8), {defaultCollisionsPerTrack, 1}});

// The same with a filter that rejects every other track: the rows of each group
// are intersected with the selection of the full table into a new selection
static void BM_SparseGroupSlicerSmallGroupsPartial(benchmark::State& state)
{
  SparseData data(state.range(0), state.range(1));
  SelectionVector half;
  for (int64_t i = 0; i < data.trackTable->num_rows(); i += 2) {
    half.push_back(i);
  }
  SmallGroups<o2::aod::StoredTracks> tracks{{data.trackTable}, std::move(half)};
  runGroupSlicerSmallGroups(state, tracks, data);
}

BENCHMARK(BM_SparseGroupSlicerSmallGroupsPartial)->ArgsProduct({benchmark::CreateRange(1 << 10, 1 << 16, 8), {defaultCollisionsPerTrack, 1}});

// The same with SmallGroupsUnfiltered, or SmallGroups with no selection on the
// full table: the slices view the rows of each group in the slicing cache
static void BM_SparseGroupSlicerSmallGroupsUnfiltered(benchmark::State& state)
{
  SparseData data(state.range(0), state.range(1));
  SmallGroupsUnfiltered<o2::aod::StoredTracks> tracks{{data.trackTable}, SelectionVector{}};
  runGroupSlicerSmallGroups(state, tracks, data);
}

BENCHMARK(BM_SparseGroupSlicerSmallGroupsUnfiltered)->ArgsProduct({benchmark::CreateRange(1 << 10, 1 << 16, 8), {defaultCollisionsPerTrack, 1}});

static void BM_SparseSliceByCached(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  o2::aod::StoredTracks tracks{data.trackTable};

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    for (auto const& collision : collisions) {
      auto slice = tracks.sliceByCached(o2::aod::track::collisionId, collision.globalIndex(), data.cache);
      rows += slice.size();
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseSliceByCached)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

static void BM_SparseFilteredSliceByCached(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  SelectionVector all(data.trackTable->num_rows());
  std::iota(all.begin(), all.end(), 0);
  Filtered<o2::aod::StoredTracks> tracks{{data.trackTable}, std::move(all)};

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    for (auto const& collision : collisions) {
      auto slice = tracks.sliceByCached(o2::aod::track::collisionId, collision.globalIndex(), data.cache);
      rows += slice.size();
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseFilteredSliceByCached)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

// Slicing with a sorted Preslice, as a task does with sliceBy
static void BM_SparseSliceBy(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  o2::aod::StoredTracks tracks{data.trackTable};
  Preslice<o2::aod::StoredTracks> perCollision = o2::aod::track::collisionId;
  perCollision.updateSliceInfo(data.slicingCache.getCacheFor(perCollision.getBindingKey()));

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    for (auto const& collision : collisions) {
      auto slice = tracks.sliceBy(perCollision, collision.globalIndex());
      rows += slice.size();
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseSliceBy)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

static void BM_SparseFilteredSliceBy(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  SelectionVector all(data.trackTable->num_rows());
  std::iota(all.begin(), all.end(), 0);
  Filtered<o2::aod::StoredTracks> tracks{{data.trackTable}, std::move(all)};
  Preslice<o2::aod::StoredTracks> perCollision = o2::aod::track::collisionId;
  perCollision.updateSliceInfo(data.slicingCache.getCacheFor(perCollision.getBindingKey()));

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    for (auto const& collision : collisions) {
      auto slice = tracks.sliceBy(perCollision, collision.globalIndex());
      rows += slice.size();
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseFilteredSliceBy)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

// Slicing with an unsorted Preslice: the slices are filtered tables
static void BM_SparseSliceByUnsorted(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  o2::aod::StoredTracks tracks{data.trackTable};
  PresliceUnsorted<o2::aod::StoredTracks> perCollision = o2::aod::track::collisionId;
  perCollision.updateSliceInfo(data.unsortedSlicingCache.getCacheUnsortedFor(perCollision.getBindingKey()));

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    for (auto const& collision : collisions) {
      auto slice = tracks.sliceBy(perCollision, collision.globalIndex());
      rows += slice.size();
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseSliceByUnsorted)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

static void BM_SparseFilteredSliceByUnsorted(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  SelectionVector all(data.trackTable->num_rows());
  std::iota(all.begin(), all.end(), 0);
  Filtered<o2::aod::StoredTracks> tracks{{data.trackTable}, std::move(all)};
  PresliceUnsorted<o2::aod::StoredTracks> perCollision = o2::aod::track::collisionId;
  perCollision.updateSliceInfo(data.unsortedSlicingCache.getCacheUnsortedFor(perCollision.getBindingKey()));

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    for (auto const& collision : collisions) {
      auto slice = tracks.sliceBy(perCollision, collision.globalIndex());
      rows += slice.size();
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseFilteredSliceByUnsorted)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

static void BM_SparseSliceByCachedUnsorted(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  o2::aod::StoredTracks tracks{data.trackTable};

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    for (auto const& collision : collisions) {
      auto slice = tracks.sliceByCachedUnsorted(o2::aod::track::collisionId, collision.globalIndex(), data.unsortedCache);
      rows += slice.size();
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseSliceByCachedUnsorted)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

static void BM_SparseFilteredSliceByCachedUnsorted(benchmark::State& state)
{
  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  SelectionVector all(data.trackTable->num_rows());
  std::iota(all.begin(), all.end(), 0);
  Filtered<o2::aod::StoredTracks> tracks{{data.trackTable}, std::move(all)};

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    for (auto const& collision : collisions) {
      auto slice = tracks.sliceByCachedUnsorted(o2::aod::track::collisionId, collision.globalIndex(), data.unsortedCache);
      rows += slice.size();
      ++slices;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseFilteredSliceByCachedUnsorted)->RangeMultiplier(8)->Range(1 << 10, 1 << 16);

// Event mixing: every collision pair slices the tracks of both collisions
static void BM_SparseMixedPairs(benchmark::State& state)
{
  constexpr int numEventsToMix = 5;
  std::vector<double> xBins{VARIABLE_WIDTH, -0.064, -0.062, -0.060, 0.066, 0.068, 0.070, 0.072};
  std::vector<double> yBins{VARIABLE_WIDTH, -0.320, -0.301, -0.300, 0.330, 0.340, 0.350, 0.360};
  BinningType binningOnPositions{{xBins, yBins}, true};

  SparseData data(state.range(0));
  o2::aod::Collisions collisions{data.collisionTable};
  o2::aod::StoredTracks tracks{data.trackTable};

  int64_t slices = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    slices = 0;
    rows = 0;
    auto tracksTuple = std::make_tuple(tracks);
    SameKindPair<o2::aod::Collisions, o2::aod::StoredTracks, BinningType> pairs{binningOnPositions, numEventsToMix - 1, -1, collisions, tracksTuple, &data.cache};
    for (auto& [c1, tracks1, c2, tracks2] : pairs) {
      rows += tracks1.size() + tracks2.size();
      slices += 2;
    }
    benchmark::DoNotOptimize(rows);
  }
  setCounters(state, slices, rows);
}

BENCHMARK(BM_SparseMixedPairs)->RangeMultiplier(8)->Range(1 << 10, 1 << 13);

// A table made directly from an arrow table, as for the inputs of every timeframe
static void BM_TableFromArrow(benchmark::State& state)
{
  SparseData data(1 << 10);
  int64_t tables = 0;
  int64_t rows = 0;
  for (auto _ : state) {
    tables = 0;
    rows = 0;
    for (auto i = 0; i < state.range(0); ++i) {
      o2::aod::StoredTracks tracks{data.trackTable};
      rows += tracks.size();
      ++tables;
    }
    benchmark::DoNotOptimize(rows);
  }
  state.counters["Tables/s"] = benchmark::Counter(static_cast<double>(tables) * state.iterations(), benchmark::Counter::kIsRate);
}

BENCHMARK(BM_TableFromArrow)->Arg(1 << 12);

BENCHMARK_MAIN();

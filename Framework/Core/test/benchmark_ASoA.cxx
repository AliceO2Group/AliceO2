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

#include "Framework/ASoA.h"
#include "Framework/TableBuilder.h"
#include "Framework/AnalysisDataModel.h"
#include <benchmark/benchmark.h>
#include <random>
#include <vector>
#include <numeric>

using namespace o2::framework;
using namespace arrow;
using namespace o2::soa;
using namespace o2::aod;

namespace o2::aod
{
namespace test
{
DECLARE_SOA_COLUMN_FULL(X, x, float, "x");
DECLARE_SOA_COLUMN_FULL(Y, y, float, "y");
DECLARE_SOA_COLUMN_FULL(Z, z, float, "z");
DECLARE_SOA_DYNAMIC_COLUMN(Sum, sum, [](float x, float y) { return x + y; });
DECLARE_SOA_DYNAMIC_COLUMN(SumFreeArgs, sumFreeArgs, [](float x, float y, float freeArg) { return x + y + freeArg; });
} // namespace test

DECLARE_SOA_TABLE(TestTable, "AOD", "TESTTBL", test::X, test::Y, test::Z, test::Sum<test::X, test::Y>);

namespace test
{
DECLARE_SOA_COLUMN_FULL(W, w, float, "w");
} // namespace test

DECLARE_SOA_TABLE(TestTableW, "AOD", "TESTTBLW", test::W);
} // namespace o2::aod

#ifdef __APPLE__
constexpr unsigned int maxrange = 10;
#else
constexpr unsigned int maxrange = 15;
#endif

static void BM_SimpleForLoop(benchmark::State& state)
{
  struct XYZ {
    float x;
    float y;
    float z;
  };
  std::vector<XYZ> foo;
  foo.resize(state.range(0));

  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  for (auto i = 0; i < state.range(0); ++i) {
    foo[i] = XYZ{uniform_dist(e1), uniform_dist(e1), uniform_dist(e1)};
  }

  for (auto _ : state) {
    float sum = 0;
    for (auto& _ : foo) {
      benchmark::DoNotOptimize(sum++);
    }
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}

BENCHMARK(BM_SimpleForLoop)->Range(8, 8 << maxrange);

static void BM_TrackForLoop(benchmark::State& state)
{
  struct TestTrack {
    float a;
    float b;
    float c;
    float d;
    float e;
    float f;
  };
  std::vector<TestTrack> foo;
  foo.resize(state.range(0));

  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  for (auto i = 0; i < state.range(0); ++i) {
    foo[i] = TestTrack{
      uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
      uniform_dist(e1), uniform_dist(e1), uniform_dist(e1)};
  }

  for (auto _ : state) {
    float sum = 0;
    for (auto& xyz : foo) {
      sum += xyz.a + xyz.d;
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}

BENCHMARK(BM_TrackForLoop)->Range(8, 8 << maxrange);

static void BM_WholeTrackForLoop(benchmark::State& state)
{
  struct TestTrack {
    float a;
    float b;
    float c;
    float d;
    float e;
    float f;
  };
  std::vector<TestTrack> foo;
  foo.resize(state.range(0));

  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  for (auto i = 0; i < state.range(0); ++i) {
    foo[i] = TestTrack{
      uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
      uniform_dist(e1), uniform_dist(e1), uniform_dist(e1)};
  }

  for (auto _ : state) {
    float sum = 0;
    for (auto& xyz : foo) {
      sum += xyz.a + xyz.b + xyz.c + xyz.d + xyz.e + xyz.f;
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 6);
}

BENCHMARK(BM_WholeTrackForLoop)->Range(8, 8 << maxrange);

static void BM_TrackForPhi(benchmark::State& state)
{
  struct TestTrack {
    float a;
    float b;
    float c;
    float d;
    float e;
    float f;
  };
  std::vector<TestTrack> foo;
  foo.resize(state.range(0));

  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  for (auto i = 0; i < state.range(0); ++i) {
    foo[i] = TestTrack{
      uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
      uniform_dist(e1), uniform_dist(e1), uniform_dist(e1)};
  }

  for (auto _ : state) {
    size_t i = 0;
    std::vector<float> result;
    result.resize(state.range(0));
    for (auto& track : foo) {
      result[i++] = asin(track.a) + track.d + M_PI;
    }
    benchmark::DoNotOptimize(result);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}

BENCHMARK(BM_TrackForPhi)->Range(8, 8 << maxrange);

static void BM_SimpleForLoopWithOp(benchmark::State& state)
{
  struct XYZ {
    float x;
    float y;
    float z;
  };
  std::vector<XYZ> foo;
  foo.resize(state.range(0));

  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  for (auto i = 0; i < state.range(0); ++i) {
    foo[i] = XYZ{uniform_dist(e1), uniform_dist(e1), uniform_dist(e1)};
  }

  for (auto _ : state) {
    float sum = 0;
    for (auto& xyz : foo) {
      sum += xyz.x + xyz.y;
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}

BENCHMARK(BM_SimpleForLoopWithOp)->Range(8, 8 << maxrange);

static void BM_ASoASimpleForLoop(benchmark::State& state)
{
  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  TableBuilder builder;
  auto rowWriter = builder.persist<float, float, float>({"x", "y", "z"});
  for (auto i = 0; i < state.range(0); ++i) {
    rowWriter(0, uniform_dist(e1), uniform_dist(e1), uniform_dist(e1));
  }
  auto table = builder.finalize();

  using Test = o2::soa::InPlaceTable<"A/0"_h, test::X>;

  for (auto _ : state) {
    float sum = 0;
    Test tests{table};
    for (auto& _ : tests) {
      sum++;
    }
    benchmark::DoNotOptimize(sum++);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}

BENCHMARK(BM_ASoASimpleForLoop)->Range(8, 8 << maxrange);

static void BM_ASoASimpleForLoopWithOp(benchmark::State& state)
{
  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  TableBuilder builder;
  auto rowWriter = builder.persist<float, float, float>({"x", "y", "z"});
  for (auto i = 0; i < state.range(0); ++i) {
    rowWriter(0, uniform_dist(e1), uniform_dist(e1), uniform_dist(e1));
  }
  auto table = builder.finalize();

  using Test = o2::soa::InPlaceTable<"A/0"_h, test::X, test::Y>;

  for (auto _ : state) {
    Test tests{table};
    float sum = 0;
    for (auto& test : tests) {
      sum += test.x() + test.y();
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}

BENCHMARK(BM_ASoASimpleForLoopWithOp)->Range(8, 8 << maxrange);

static void BM_ASoADynamicColumnPresent(benchmark::State& state)
{
  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  TableBuilder builder;
  auto rowWriter = builder.persist<float, float, float>({"x", "y", "z"});
  for (auto i = 0; i < state.range(0); ++i) {
    rowWriter(0, uniform_dist(e1), uniform_dist(e1), uniform_dist(e1));
  }
  auto table = builder.finalize();

  using Test = o2::soa::InPlaceTable<"A/0"_h, test::X, test::Y, test::Z, test::Sum<test::X, test::Y>>;

  for (auto _ : state) {
    Test tests{table};
    float sum = 0;
    for (auto& test : tests) {
      sum += test.x() + test.y();
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}

BENCHMARK(BM_ASoADynamicColumnPresent)->Range(8, 8 << maxrange);

static void BM_ASoADynamicColumnPresentGetGetterByLabel(benchmark::State& state)
{
  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  TableBuilder builder;
  auto rowWriter = builder.persist<float, float, float>({"x", "y", "z"});
  for (auto i = 0; i < state.range(0); ++i) {
    rowWriter(0, uniform_dist(e1), uniform_dist(e1), uniform_dist(e1));
  }
  auto table = builder.finalize();

  using Test = o2::soa::InPlaceTable<"A/0"_h, test::X, test::Y, test::Z, test::Sum<test::X, test::Y>>;

  for (auto _ : state) {
    Test tests{table};
    float sum = 0;
    auto xGetter = o2::soa::row_helpers::getColumnGetterByLabel<float, Test>("x");
    auto yGetter = o2::soa::row_helpers::getColumnGetterByLabel<float, Test>("y");
    for (auto& test : tests) {
      sum += xGetter(test) + yGetter(test);
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}

BENCHMARK(BM_ASoADynamicColumnPresentGetGetterByLabel)->Range(8, 8 << maxrange);

static void BM_ASoADynamicColumnCall(benchmark::State& state)
{
  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  TableBuilder builder;
  auto rowWriter = builder.persist<float, float, float>({"x", "y", "z"});
  for (auto i = 0; i < state.range(0); ++i) {
    rowWriter(0, uniform_dist(e1), uniform_dist(e1), uniform_dist(e1));
  }
  auto table = builder.finalize();

  using Test = o2::soa::InPlaceTable<"A/0"_h, test::X, test::Y, test::Sum<test::X, test::Y>>;

  Test tests{table};
  for (auto _ : state) {
    float sum = 0;
    for (auto& test : tests) {
      sum += test.sum();
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}
BENCHMARK(BM_ASoADynamicColumnCall)->Range(8, 8 << maxrange);

static void BM_ASoADynamicColumnCallGetGetterByLabel(benchmark::State& state)
{
  // Seed with a real random value, if available
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);

  TableBuilder builder;
  auto rowWriter = builder.persist<float, float, float>({"x", "y", "z"});
  for (auto i = 0; i < state.range(0); ++i) {
    rowWriter(0, uniform_dist(e1), uniform_dist(e1), uniform_dist(e1));
  }
  auto table = builder.finalize();

  // SumFreeArgs presence checks if dynamic columns get() is handled correctly during compilation
  using Test = o2::soa::InPlaceTable<"A/0"_h, test::X, test::Y, test::Sum<test::X, test::Y>, test::SumFreeArgs<test::X, test::Y>>;

  Test tests{table};
  for (auto _ : state) {
    float sum = 0;
    auto sumGetter = o2::soa::row_helpers::getColumnGetterByLabel<float, Test>("Sum");
    for (auto& test : tests) {
      sum += sumGetter(test);
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetBytesProcessed(state.iterations() * state.range(0) * sizeof(float) * 2);
}
BENCHMARK(BM_ASoADynamicColumnCallGetGetterByLabel)->Range(8, 8 << maxrange);

// Copies of table iterators: a wide table, as each column of an iterator is copied and bound
namespace
{
std::shared_ptr<arrow::Table> makeTracks(int64_t n)
{
  std::default_random_engine e1(1234567891);
  std::uniform_real_distribution<float> uniform_dist(0, 1);
  TableBuilder builder;
  auto rowWriter = builder.cursor<o2::aod::StoredTracks>();
  for (auto i = 0; i < n; ++i) {
    rowWriter(0, i, 0, uniform_dist(e1), uniform_dist(e1), uniform_dist(e1),
              uniform_dist(e1), uniform_dist(e1), uniform_dist(e1), uniform_dist(e1));
  }
  return builder.finalize();
}

SelectionVector allRows(int64_t n)
{
  SelectionVector rows(n);
  std::iota(rows.begin(), rows.end(), 0);
  return rows;
}
} // namespace

// Copy assignment of an iterator
static void BM_ASoAIteratorAssign(benchmark::State& state)
{
  o2::aod::StoredTracks tracks{makeTracks(state.range(0))};
  auto target = tracks.begin();
  auto source = tracks.begin();

  for (auto _ : state) {
    float sum = 0;
    for (auto i = 0; i < state.range(0); ++i) {
      source.setCursor(i);
      target = source;
      sum += target.x();
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetItemsProcessed(state.iterations() * state.range(0));
}

BENCHMARK(BM_ASoAIteratorAssign)->Arg(1 << 14);

// Assignment of a filtered iterator to an unfiltered one
static void BM_ASoAFilteredToUnfilteredAssign(benchmark::State& state)
{
  auto table = makeTracks(state.range(0));
  o2::aod::StoredTracks tracks{table};
  Filtered<o2::aod::StoredTracks> filtered{{table}, allRows(state.range(0))};
  auto target = tracks.begin();

  for (auto _ : state) {
    float sum = 0;
    for (auto const& row : filtered) {
      target = row;
      sum += target.x();
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetItemsProcessed(state.iterations() * state.range(0));
}

BENCHMARK(BM_ASoAFilteredToUnfilteredAssign)->Arg(1 << 14);

// Access by row number to a filtered table, as for an index to it
static void BM_ASoAFilteredRawIteratorAt(benchmark::State& state)
{
  auto table = makeTracks(state.range(0));
  Filtered<o2::aod::StoredTracks> filtered{{table}, allRows(state.range(0))};

  for (auto _ : state) {
    float sum = 0;
    for (auto i = 0; i < state.range(0); ++i) {
      sum += filtered.rawIteratorAt(i).x();
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetItemsProcessed(state.iterations() * state.range(0));
}

BENCHMARK(BM_ASoAFilteredRawIteratorAt)->Arg(1 << 14);

// The begin iterator of a join
static void BM_ASoAJoinBegin(benchmark::State& state)
{
  auto table = makeTracks(state.range(0));
  TableBuilder builder;
  auto rowWriter = builder.cursor<o2::aod::TestTableW>();
  for (auto i = 0; i < state.range(0); ++i) {
    rowWriter(0, 1.f);
  }
  Join<o2::aod::StoredTracks, o2::aod::TestTableW> joined{{ArrowTableRef{table}, ArrowTableRef{builder.finalize()}}};

  for (auto _ : state) {
    float sum = 0;
    for (auto i = 0; i < state.range(0); ++i) {
      sum += joined.begin().x();
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetItemsProcessed(state.iterations() * state.range(0));
}

BENCHMARK(BM_ASoAJoinBegin)->Arg(1 << 14);

BENCHMARK_MAIN();

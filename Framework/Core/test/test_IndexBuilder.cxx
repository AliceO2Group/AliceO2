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

#include "Framework/AnalysisDataModel.h"
#include "../src/IndexJSONHelpers.h"
#include <catch_amalgamated.hpp>
#include <random>

using namespace o2::framework;
using namespace arrow;
using namespace o2::soa;
using namespace o2::aod;

namespace o2::aod
{
O2ORIGIN("TST");
namespace coords
{
DECLARE_SOA_COLUMN_FULL(X, x, float, "x");
DECLARE_SOA_COLUMN_FULL(Y, y, float, "y");
DECLARE_SOA_COLUMN_FULL(Z, z, float, "z");
} // namespace coords
DECLARE_SOA_TABLE(Points, "TST", "POINTS", Index<>, coords::X, coords::Y, coords::Z);

namespace extra_1
{
DECLARE_SOA_INDEX_COLUMN(Point, point);
DECLARE_SOA_COLUMN_FULL(D, d, float, "d");
} // namespace extra_1
DECLARE_SOA_TABLE(Distances, "TST", "DISTANCES", Index<>, extra_1::PointId, extra_1::D);

namespace extra_2
{
DECLARE_SOA_INDEX_COLUMN(Point, point);
DECLARE_SOA_COLUMN_FULL(IsTrue, istrue, bool, "istrue");
} // namespace extra_2
DECLARE_SOA_TABLE(Flags, "TST", "Flags", Index<>, extra_2::PointId, extra_2::IsTrue);

namespace extra_3
{
DECLARE_SOA_INDEX_COLUMN(Point, point);
DECLARE_SOA_COLUMN_FULL(Category, category, int32_t, "category");
} // namespace extra_3
DECLARE_SOA_TABLE(Categorys, "TST", "Categories", Index<>, extra_3::PointId, extra_3::Category);

namespace test_indices
{
DECLARE_SOA_INDEX_COLUMN(Point, point);
DECLARE_SOA_INDEX_COLUMN(Distance, distance);
DECLARE_SOA_INDEX_COLUMN(Flag, flag);
DECLARE_SOA_INDEX_COLUMN(Category, category);
} // namespace test_indices

DECLARE_SOA_INDEX_TABLE(IDXs, Points, "Index1", test_indices::PointId, test_indices::DistanceId, test_indices::FlagId, test_indices::CategoryId);
DECLARE_SOA_INDEX_TABLE(IDX2s, Points, "Index2", test_indices::DistanceId, test_indices::PointId, test_indices::FlagId, test_indices::CategoryId);
} // namespace o2::aod

TEST_CASE("TestIndexBuilder")
{
  TableBuilder b1;
  auto w1 = b1.cursor<Points>();
  TableBuilder b2;
  auto w2 = b2.cursor<Distances>();
  TableBuilder b3;
  auto w3 = b3.cursor<Flags>();
  TableBuilder b4;
  auto w4 = b4.cursor<Categorys>();

  for (auto i = 0; i < 10; ++i) {
    w1(0, i * 2., i * 3., i * 4.);
  }

  std::array<int, 7> d{0, 1, 2, 4, 7, 8, 9};
  std::array<int, 5> f{0, 1, 2, 5, 8};
  std::array<int, 7> c{0, 1, 2, 3, 5, 7, 8};

  for (auto i : d) {
    w2(0, i, i * 10.);
  }

  for (auto i : f) {
    w3(0, i, static_cast<bool>(i % 2));
  }

  for (auto i : c) {
    w4(0, i, i + 2);
  }

  auto t1 = b1.finalize();
  Points st1{t1};
  auto t2 = b2.finalize();
  Distances st2{t2};
  auto t3 = b3.finalize();
  Flags st3{t3};
  auto t4 = b4.finalize();
  Categorys st4{t4};

  auto map = getIndexMapping<o2::aod::MetadataTrait<o2::aod::Hash<"Index1/0"_h>>::metadata>();
  auto schema1 = o2::aod::MetadataTrait<o2::aod::Hash<"Index1/0"_h>>::metadata::getSchema();
  std::vector<o2::framework::IndexColumnBuilder> builders1;
  auto t5 = IndexBuilder::materialize(builders1, {t1, t2, t3, t4}, map, schema1, true);
  // auto t5 = IndexBuilder::materialize({t1, t2, t3, t4}, map, schema1, true);
  REQUIRE(t5->num_rows() == 4);
  IDXsFrom<o2::aod::Hash<"TST"_h>> idxt{t5};
  idxt.bindExternalIndices(&st1, &st2, &st3, &st4);
  for (auto& row : idxt) {
    REQUIRE(row.distance().pointId() == row.pointId());
    REQUIRE(row.flag().pointId() == row.pointId());
    REQUIRE(row.category().pointId() == row.pointId());
  }

  map = getIndexMapping<o2::aod::MetadataTrait<o2::aod::Hash<"Index2/0"_h>>::metadata>();
  auto schema2 = o2::aod::MetadataTrait<o2::aod::Hash<"Index2/0"_h>>::metadata::getSchema();
  std::vector<o2::framework::IndexColumnBuilder> builders2;
  auto t6 = IndexBuilder::materialize(builders2, {t2, t1, t3, t4}, map, schema2, false);
  REQUIRE(t6->num_rows() == st2.size());
  IDX2sFrom<o2::aod::Hash<"TST"_h>> idxs{t6};
  std::array<int, 7> fs{0, 1, 2, -1, -1, 4, -1};
  std::array<int, 7> cs{0, 1, 2, -1, 5, 6, -1};
  idxs.bindExternalIndices(&st1, &st2, &st3, &st4);
  auto i = 0;
  for (auto const& row : idxs) {
    REQUIRE(row.has_distance());
    REQUIRE(row.has_point());
    if (row.has_flag()) {
      REQUIRE(row.flag().pointId() == row.pointId());
    }
    if (row.has_category()) {
      REQUIRE(row.category().pointId() == row.pointId());
    }
    REQUIRE(row.flagId() == fs[i]);
    REQUIRE(row.categoryId() == cs[i]);
    ++i;
  }
}

namespace o2::aod
{
namespace extra_4
{
DECLARE_SOA_COLUMN_FULL(Bin, bin, int, "bin");
DECLARE_SOA_COLUMN_FULL(Color, color, int, "color");
} // namespace extra_4

DECLARE_SOA_TABLE(BinnedPoints, "TST", "BinnedPoints", Index<>, extra_4::Bin, test_indices::PointId);
DECLARE_SOA_TABLE(ColoredPoints, "TST", "ColoredPoints", Index<>, extra_4::Color, test_indices::PointId);

namespace test_indices
{
DECLARE_SOA_SLICE_INDEX_COLUMN(BinnedPoint, binsSlice);
DECLARE_SOA_ARRAY_INDEX_COLUMN(ColoredPoint, colorsList);
} // namespace test_indices

DECLARE_SOA_INDEX_TABLE(IDX3s, Points, "Index3", test_indices::PointId, test_indices::BinnedPointIdSlice, test_indices::ColoredPointIds);
} // namespace o2::aod

TEST_CASE("AdvancedIndexTables")
{
  TableBuilder b1;
  auto w1 = b1.cursor<Points>();
  for (auto i = 0; i < 10; ++i) {
    w1(0, i * 2., i * 3., i * 4.);
  }
  auto t1 = b1.finalize();
  Points st1{t1};

  TableBuilder b2;
  auto w2 = b2.cursor<BinnedPoints>();
  std::array<int, 3> skipPoints = {2, 6, 9};
  std::array<int, 10> sizes = {5, 3, 0, 12, 4, 1, 0, 8, 2, 0};
  auto count = 0;
  for (auto i = 0; i < 10; ++i) {
    if (i == skipPoints[count]) {
      ++count;
      continue;
    }
    for (auto j = 0; j < sizes[i]; ++j) {
      w2(0, j + 1, i);
    }
  }
  auto t2 = b2.finalize();
  BinnedPoints st2{t2};

  TableBuilder b3;
  auto w3 = b3.cursor<ColoredPoints>();
  std::array<int, 20> pointIds1 = {19, 2, 10, 5, 7, 17, 1, 3, 9, 12, 17, 6, 4, 13, 8, 5, 16, 15, 18, 0};
  std::array<int, 20> pointIds2 = {3, 19, 2, 6, 4, 13, 11, 5, 7, 11, 1, 9, 12, 17, 8, 14, 16, 2, 18, 0};
  std::array<int, 20> pointIds3 = {19, 2, 9, 15, 1, 3, 9, 12, 17, 18, 0, 10, 5, 7, 11, 6, 4, 13, 9, 14};
  for (int i = 0; i < 20; ++i) {
    w3(0, i, pointIds1[i]);
  }
  for (int i = 0; i < 20; ++i) {
    w3(0, i + 20, pointIds2[i]);
  }
  for (int i = 0; i < 20; ++i) {
    w3(0, i + 40, pointIds3[i]);
  }
  auto tc = b3.finalize();
  ColoredPoints st3{tc};

  std::array<int, 10> colorsizes = {3, 3, 4, 3, 3, 4, 3, 3, 2, 5};
  std::array<std::vector<int>, 10> colorvalues = {{{19, 39, 50},
                                                   {6, 30, 44},
                                                   {1, 22, 37, 41},
                                                   {7, 20, 45},
                                                   {12, 24, 56},
                                                   {3, 15, 27, 52},
                                                   {11, 23, 55},
                                                   {4, 28, 53},
                                                   {14, 34},
                                                   {8, 31, 42, 46, 58}}};

  auto map = getIndexMapping<o2::aod::MetadataTrait<o2::aod::Hash<"Index3/0"_h>>::metadata>();
  auto schema3 = o2::aod::MetadataTrait<o2::aod::Hash<"Index3/0"_h>>::metadata::getSchema();
  std::vector<o2::framework::IndexColumnBuilder> builders3;
  auto t3 = IndexBuilder::materialize(builders3, {t1, t2, tc}, map, schema3, false);
  REQUIRE(t3->num_rows() == st1.size());
  IDX3sFrom<o2::aod::Hash<"TST"_h>> idxs{t3};
  idxs.bindExternalIndices(&st1, &st2, &st3);
  count = 0;
  for (auto const& row : idxs) {
    REQUIRE(row.has_point());
    if (row.has_binsSlice()) {
      auto slice = row.binsSlice();
      REQUIRE(slice.size() == sizes[count]);
      for (auto const& bin : slice) {
        REQUIRE(bin.pointId() == row.pointId());
      }
    }
    auto colors = row.colorsList();
    REQUIRE(colors.size() == (size_t)colorsizes[count]);
    for (auto j = 0U; j < colors.size(); ++j) {
      REQUIRE(colors[j].color() == colorvalues[count][j]);
    }
    ++count;
  }
}

TEST_CASE("IndexRecordsSerialization")
{
  auto map = getIndexMapping<o2::aod::MetadataTrait<o2::aod::Hash<"Index1/0"_h>>::metadata>();

  std::stringstream osm;
  IndexJSONHelpers::write(osm, map);

  std::stringstream ism;
  ism.str(osm.str());
  auto rmap = IndexJSONHelpers::read(ism);
  REQUIRE(map == rmap);

  map = getIndexMapping<o2::aod::MetadataTrait<o2::aod::Hash<"Index2/0"_h>>::metadata>();

  osm.clear();
  osm.str("");
  IndexJSONHelpers::write(osm, map);

  ism.clear();
  ism.str(osm.str());
  rmap = IndexJSONHelpers::read(ism);
  REQUIRE(map == rmap);

  map = getIndexMapping<o2::aod::MetadataTrait<o2::aod::Hash<"Index3/0"_h>>::metadata>();

  osm.clear();
  osm.str("");
  IndexJSONHelpers::write(osm, map);

  ism.clear();
  ism.str(osm.str());
  rmap = IndexJSONHelpers::read(ism);
  REQUIRE(map == rmap);
}

namespace
{
std::shared_ptr<arrow::ChunkedArray> makeColumn(std::vector<int> const& values, size_t chunkSize)
{
  arrow::ArrayVector chunks;
  for (size_t start = 0; start == 0 || start < values.size(); start += chunkSize) {
    arrow::Int32Builder builder;
    auto end = std::min(values.size(), start + chunkSize);
    REQUIRE(builder.AppendValues(values.data() + start, end - start).ok());
    chunks.push_back(builder.Finish().ValueOrDie());
  }
  return std::make_shared<arrow::ChunkedArray>(chunks);
}

std::shared_ptr<arrow::Int32Array> flatResult(std::shared_ptr<arrow::ChunkedArray> const& result)
{
  if (result->type()->id() == arrow::Type::FIXED_SIZE_LIST) {
    return std::static_pointer_cast<arrow::Int32Array>(std::static_pointer_cast<arrow::FixedSizeListArray>(result->chunk(0))->values());
  }
  return std::static_pointer_cast<arrow::Int32Array>(result->chunk(0));
}

// Look up increasing keys as IndexBuilder::materialize does and compare with a linear search:
// SingleBuilder gives the last row holding the key, SliceBuilder the first and the last
template <typename B>
void checkIncreasingQueries(std::vector<int> const& values, std::vector<int> const& queries, size_t chunkSize = 1000)
{
  B builder{makeColumn(values, chunkSize), arrow::default_memory_pool()};
  std::vector<int> expected;
  for (auto q : queries) {
    auto first = std::ranges::find(values, q);
    auto last = std::find_if(first, values.end(), [q](int v) { return v != q; });
    REQUIRE(builder.find(q) == (first != values.end()));
    builder.fill(q);
    if constexpr (std::same_as<B, SliceBuilder>) {
      expected.push_back(first == values.end() ? -1 : first - values.begin());
    }
    expected.push_back(first == values.end() ? -1 : last - values.begin() - 1);
  }
  auto result = flatResult(builder.result());
  REQUIRE(result->length() == (int64_t)expected.size());
  for (auto i = 0U; i < expected.size(); ++i) {
    REQUIRE(result->Value(i) == expected[i]);
  }
}
} // namespace

TEST_CASE("IndexBuilderFindWithGaps")
{
  checkIncreasingQueries<SingleBuilder>({2, 5, 9, 10, 11, 12, 13}, {13});
  checkIncreasingQueries<SingleBuilder>({0, 1, 2, 3, 4, 5, 6, 7}, {7});
  checkIncreasingQueries<SingleBuilder>({-1, -1, 0, 3, 4, 8, 9, 10, 11, 12, 14}, {0, 3, 14});
  checkIncreasingQueries<SingleBuilder>({3, -1, 5, -1, 8}, {3, 5, 8});
  checkIncreasingQueries<SliceBuilder>({-1, 1, 5}, {5});
  checkIncreasingQueries<SliceBuilder>({4, -1, 8}, {4, 8});
}

TEST_CASE("IndexBuilderFindMatchesLinearSearch")
{
  std::mt19937 gen(4242);
  auto uniform = [&gen](int lo, int hi) { return std::uniform_int_distribution<int>{lo, hi}(gen); };
  for (auto trial = 0; trial < 2000; ++trial) {
    // sorted sparse key column, possibly with unassigned (-1) rows at the front and repeated keys
    std::vector<int> values(uniform(0, 3), -1);
    auto n = uniform(1, 80);
    auto repeat = trial % 2 == 0 ? 1 : 3;
    for (auto key = uniform(0, 3); (int)values.size() < n; key += uniform(1, 12)) {
      values.insert(values.end(), uniform(1, repeat), key);
    }
    std::vector<int> queries;
    for (auto q = uniform(0, 5); q <= values.back() + 2; q += uniform(1, 15)) {
      queries.push_back(q);
    }
    auto chunkSize = (size_t)uniform(1, 100);
    checkIncreasingQueries<SingleBuilder>(values, queries, chunkSize);
    checkIncreasingQueries<SliceBuilder>(values, queries, chunkSize);
  }
}

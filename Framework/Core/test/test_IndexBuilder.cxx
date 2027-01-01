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

namespace o2::aod
{
DECLARE_SOA_INDEX_TABLE(IDX4s, Points, "Index4", test_indices::PointId, test_indices::FlagId, test_indices::BinnedPointIdSlice, test_indices::ColoredPointIds);
DECLARE_SOA_INDEX_TABLE(IDX5s, Points, "Index5", test_indices::DistanceId, test_indices::FlagId, test_indices::BinnedPointIdSlice, test_indices::ColoredPointIds);
} // namespace o2::aod

namespace
{
/// The tables of one dataframe: the number of points and the PointId column of each of the others
struct IndexSources {
  int points;
  std::vector<int> distances;
  std::vector<int> flags;
  std::vector<int> binned;
  std::vector<int> colored;
};

template <typename T, typename V>
std::shared_ptr<arrow::Table> makeSource(std::vector<int> const& pointIds)
{
  TableBuilder builder;
  auto writer = builder.cursor<T>();
  for (auto id : pointIds) {
    writer(0, id, V{});
  }
  return builder.finalize();
}

template <typename T>
std::shared_ptr<arrow::Table> makeBinnedSource(std::vector<int> const& pointIds)
{
  TableBuilder builder;
  auto writer = builder.cursor<T>();
  for (auto id : pointIds) {
    writer(0, 0, id);
  }
  return builder.finalize();
}

template <typename IDX>
void checkBuilderReuse(std::vector<IndexSources> const& dataframes, bool exclusive)
{
  using metadata = typename o2::aod::MetadataTrait<o2::aod::Hash<IDX::ref.desc_hash>>::metadata;
  constexpr bool fromPoints = std::same_as<IDX, IDX4s>;
  auto map = getIndexMapping<metadata>();
  auto schema = metadata::getSchema();
  std::vector<IndexColumnBuilder> reused;

  for (auto df = 0U; df < dataframes.size(); ++df) {
    auto const& sources = dataframes[df];
    TableBuilder builder;
    auto writer = builder.cursor<Points>();
    for (auto i = 0; i < sources.points; ++i) {
      writer(0, 0.f, 0.f, 0.f);
    }
    std::vector<std::shared_ptr<arrow::Table>> tables{
      fromPoints ? builder.finalize() : makeSource<Distances, float>(sources.distances),
      makeSource<Flags, bool>(sources.flags),
      makeBinnedSource<BinnedPoints>(sources.binned),
      makeBinnedSource<ColoredPoints>(sources.colored)};

    std::vector<IndexColumnBuilder> fresh;
    auto expected = IndexBuilder::materialize(fresh, std::vector{tables}, map, schema, exclusive);
    auto result = IndexBuilder::materialize(reused, std::vector{tables}, map, schema, exclusive);
    INFO("dataframe " << df << ", exclusive " << exclusive << "\nexpected " << expected->ToString() << "\nresult " << result->ToString());
    REQUIRE(result->ValidateFull().ok());
    CHECK(result->Equals(*expected));

    // the array column has all the rows of the source which hold the key, in order
    if (exclusive) {
      continue;
    }
    auto lists = std::static_pointer_cast<arrow::ListArray>(result->column(3)->chunk(0));
    auto values = std::static_pointer_cast<arrow::Int32Array>(lists->values());
    REQUIRE(lists->length() == (fromPoints ? sources.points : (int)sources.distances.size()));
    for (auto row = 0; row < lists->length(); ++row) {
      auto key = fromPoints ? row : sources.distances[row];
      std::vector<int> found;
      for (auto i = lists->value_offset(row); i < lists->value_offset(row + 1); ++i) {
        found.push_back(values->Value(i));
      }
      std::vector<int> wanted;
      for (auto i = 0; i < (int)sources.colored.size(); ++i) {
        if (sources.colored[i] == key) {
          wanted.push_back(i);
        }
      }
      CHECK(found == wanted);
    }
  }
}
} // namespace

TEST_CASE("IndexBuilderReusedForSeveralDataframes")
{
  // The builders live as long as the device, each dataframe has to give what new builders give
  std::vector<IndexSources> dataframes{
    {6, {0, 1, 3, 5}, {0, 2, 3, 5}, {0, 0, 1, 3, 3, 3, 5}, {5, 3, 0, 3, 1, 5, -1, 0}},
    {6, {1, 2, 3, 4}, {1, 2, 3}, {-1, 1, 2, 2, 3}, {2, 2, 1, -1, 3, 0}},
    {3, {0, 2}, {0, 1, 2}, {0, 2}, {2, 0}},                                      // smaller
    {2, {0, 1}, {}, {}, {}},                                                     // nothing to match
    {2, {0, 1}, {0, 1}, {0, 1, 1}, {1, 0, 1}},                                   // filled again
    {2, {0, 1}, {-1, -1}, {-1, -1}, {-1, -1}},                                   // nothing assigned
    {0, {}, {}, {}, {}},                                                         // empty dataframe
    {8, {0, 2, 3, 6, 7}, {1, 2, 3, 6}, {0, 2, 3, 3, 6, 7}, {7, 6, 3, 3, 2, 0}}}; // larger

  for (auto exclusive : {false, true}) {
    checkBuilderReuse<IDX4s>(dataframes, exclusive);
    checkBuilderReuse<IDX5s>(dataframes, exclusive);
  }
}

TEST_CASE("IndexBuilderArrayWithoutValidKeys")
{
  std::vector<IndexSources> dataframes{
    {2, {0, 1}, {0, 1}, {0, 1}, {-2, -3}},
    {2, {0, 1}, {0, 1}, {0, 1}, {1, -2, 0}},
    {2, {0, 1}, {0, 1}, {0, 1}, {-2, -3}}};
  checkBuilderReuse<IDX4s>(dataframes, false);
  checkBuilderReuse<IDX4s>({dataframes[1], dataframes[0]}, false);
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

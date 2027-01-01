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
#include <catch_amalgamated.hpp>

using namespace o2::framework;
using namespace arrow;
using namespace o2::soa;
using namespace o2::aod;

namespace o2::aod
{
namespace col
{
DECLARE_SOA_COLUMN(X, x, float);
DECLARE_SOA_COLUMN(Y, y, float);
DECLARE_SOA_COLUMN(Z, z, float);
DECLARE_SOA_COLUMN(D, d, float);
} // namespace col

DECLARE_SOA_TABLE(XY, "AOD", "XY", col::X, col::Y);
DECLARE_SOA_TABLE(ZD, "AOD", "ZD", col::Z, col::D);
} // namespace o2::aod

TEST_CASE("Tracking PID flag encoding")
{
  constexpr uint32_t otherFlags = 0x07ffffffu;
  for (uint32_t pid = 0; pid < 32; ++pid) {
    const auto flags = o2::aod::track::encodePIDForTracking(pid);
    CHECK((flags & otherFlags) == 0u);
    CHECK(o2::aod::track::decodePIDForTracking(flags | otherFlags) == pid);
    if (pid < 16) {
      CHECK(flags == (pid << 28));
    }
  }
}

TEST_CASE("TestJoinedTablesContains")
{
  TableBuilder XYBuilder;
  // FIXME: using full tracks, instead of stored because of unbound dynamic
  //        column (normalized phi)
  auto xyWriter = XYBuilder.cursor<XY>();
  xyWriter(0, 0, 0);
  auto tXY = XYBuilder.finalize();

  TableBuilder ZDBuilder;
  auto zdWriter = ZDBuilder.cursor<ZD>();
  zdWriter(0, 7, 1);
  auto tZD = ZDBuilder.finalize();

  using Test = o2::soa::Join<XY, ZD>;

  Test tests{{tXY, tZD}};
  REQUIRE(tests.asArrowTableRef()->num_columns() != 0);
  REQUIRE(tests.asArrowTableRef()->num_columns() ==
          tXY->num_columns() + tZD->num_columns());
  auto tests2 = join(XY{tXY}, ZD{tZD});
  static_assert(std::same_as<Test::table_t, decltype(tests2)::table_t>,
                "Joined tables should have the same type, regardless how we construct them");

  using FullTracks = o2::soa::Join<o2::aod::Tracks, o2::aod::TracksExtra, o2::aod::TracksCov>;
  REQUIRE(FullTracks::contains<o2::aod::Tracks>());
  REQUIRE(!FullTracks::contains<o2::aod::Collisions>());
}

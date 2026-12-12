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

/// \file testPrimaryVertexing.cxx
/// \brief The primary vertexing's rows of a track and its final fit's
///        refusals: the vertices it drops and the ranges it closes up.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK primary vertexing
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Vertexing/PrimaryVertexing.h"

#include "BandMaterial.h"
#include "GridTestSupport.h"
#include "ToyBarrel3.h"
#include "ToyBarrel8.h"

#include <boost/test/unit_test.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <span>
#include <vector>

namespace o2::gtrk::workflow
{
namespace
{

using Toy = detectors::ToyBarrel3;
using Reference = TrackReferenceRecord<Toy>;

constexpr auto kLayerRow = static_cast<std::uint8_t>(ReferenceRole::kLayerRow);
constexpr auto kPartner = static_cast<std::uint8_t>(ReferenceRole::kOverlapPartner);
constexpr auto kOutlier = static_cast<std::uint8_t>(ReferenceRole::kOutlier);
constexpr auto kMatch = static_cast<std::uint8_t>(ReferenceRole::kMatch);

/// A frame of six rows at the given global x (y and z zero), on a grid of
/// one cell per layer and time block.
struct SixRows {
  MeasurementStore columns;
  GridGeometry<Toy> grid;
  std::array<std::uint32_t, 10> offsets{0, 1, 2, 2, 3, 4, 4, 4, 5, 6};

  explicit SixRows(const std::array<Scalar, 6>& x) : grid(gridOf())
  {
    resizeMeasurementColumns(columns, 6);
    for (std::uint32_t row = 0; row < 6; ++row) {
      columns.x[row] = x[row];
      columns.clusterIndex[row] = row;
    }
  }
  [[nodiscard]] TimeFrame<Toy> frame() const { return {measurementView(columns), grid, offsets}; }

  static GridGeometry<Toy> gridOf()
  {
    GridParams params;
    params.blockWidth = 10'000;
    return test::cappedGrid<Toy>(30., test::withToyFrames(params), SearchWindowParams{}, VertexConstraint{}, 1, 1);
  }
};

} // namespace

/// The vertexing's rows of a track in path order: its fit's rows -- layer
/// rows and overlap partners, in the store's order -- then its matched rows
/// by their distance from its last fitted row; never an outlier nor a row of
/// another piece (a looper leg's).
BOOST_AUTO_TEST_CASE(TheVertexingRowsAreTheFitsThenTheMatchesByDistance)
{
  const SixRows rows({1.F, 2.F, 3.F, 4.F, 30.F, 10.F});
  const auto frame = rows.frame();
  const std::vector<Reference> chain{
    {.row = 0, .source = kOwnRows, .role = kLayerRow},
    {.row = 1, .source = kOwnRows, .role = static_cast<std::uint8_t>(kLayerRow | kOutlier)},
    {.row = 4, .source = kOwnRows, .role = kMatch},
    {.row = 2, .source = kOwnRows, .role = kPartner},
    {.row = 3, .source = 1, .role = kLayerRow},
    {.row = 5, .source = kOwnRows, .role = kMatch},
  };
  std::array<std::uint32_t, kMaxRefitRows> out{};
  const auto n = refitPathRows<Toy>(frame, std::span<const Reference>{chain}, std::span{out});
  BOOST_REQUIRE_EQUAL(n, 4U);
  BOOST_TEST(out[0] == 0U);
  BOOST_TEST(out[1] == 2U);
  BOOST_TEST(out[2] == 5U); // 7 cm from row 2
  BOOST_TEST(out[3] == 4U); // 27 cm
}

/// More rows than the time takes: one more than the buffer holds.
BOOST_AUTO_TEST_CASE(TooManyVertexingRowsAreCountedPastTheBuffer)
{
  const SixRows rows({1.F, 2.F, 3.F, 4.F, 5.F, 6.F});
  const auto frame = rows.frame();
  const std::vector<Reference> chain(kMaxRefitRows + 5U, Reference{.row = 0, .source = kOwnRows, .role = kLayerRow});
  std::array<std::uint32_t, kMaxRefitRows> out{};
  BOOST_TEST(refitPathRows<Toy>(frame, std::span<const Reference>{chain}, std::span{out}) == kMaxRefitRows + 1U);
}

namespace
{

using Barrel = detectors::ToyBarrel8;

/// A straight track (no field) from \a origin through the point at
/// (\a loc0, \a loc1) of the innermost layer's first sensor, 100 um and 1
/// mrad errors.
BoundTrackState trackFrom(const TrackingGeometry<Barrel>& geometry, const Vec3F& origin, Scalar loc0, Scalar loc1)
{
  BoundTrackState state;
  state.surface = firstSensorOfLayer<Barrel>(0);
  state.par[kLoc0] = loc0;
  state.par[kLoc1] = loc1;
  Scalar point[3]{};
  surfaceToGlobal(geometry.surface(state.surface), loc0, loc1, point);
  const Scalar dx = point[0] - origin[0];
  const Scalar dy = point[1] - origin[1];
  state.par[kPhi] = std::atan2(dy, dx);
  state.par[kTheta] = std::atan2(std::hypot(dx, dy), point[2] - origin[2]);
  state.par[kQOverP] = 1.F;
  state.variance(kLoc0) = 1.e-4F;
  state.variance(kLoc1) = 1.e-4F;
  state.variance(kPhi) = 1.e-6F;
  state.variance(kTheta) = 1.e-6F;
  state.variance(kQOverP) = 1.e-4F;
  return state;
}

} // namespace

/// The final fit drops a vertex whose fit fails and one the outlier test
/// leaves with fewer than two tracks, and closes the ranges up: of three
/// vertices -- three tracks 1 mm (ten z errors) apart in z, whose outer two
/// the test releases; a fit on a track without a finite state; four tracks
/// of one collision with one 1 mm away -- only the last stays, first in the
/// contributors, without its outlier, its time box its remaining tracks'.
BOOST_AUTO_TEST_CASE(TheFinalFitDropsAndClosesUp)
{
  const auto geometry = std::make_unique<TrackingGeometry<Barrel>>(toyGeometry<Barrel>());
  geometry->material() = noMaterial<Barrel>();
  const Propagator prop{.bzKiloGauss = 0.F};
  const Vec3F collision{0.F, 0.F, 0.1F};
  const Vec3F away{0.F, 0.F, 0.2F};
  std::vector<TrackRecord<Barrel>> tracks(10);
  const auto set = [&](std::uint32_t t, const Vec3F& origin, Scalar loc0, Scalar loc1) {
    tracks[t].state = trackFrom(*geometry, origin, loc0, loc1);
    tracks[t].status = PropagationStatus::kOk;
  };
  // The three tracks 1 mm apart.
  set(0, {0.F, 0.F, 0.6F}, -0.1F, -0.5F);
  set(1, {0.F, 0.F, 0.7F}, 0.2F, 0.6F);
  set(2, {0.F, 0.F, 0.8F}, -0.2F, 0.1F);
  // A fit on a track without a finite state.
  set(3, collision, -0.2F, -0.8F);
  set(4, collision, 0.1F, 0.3F);
  tracks[4].state.par[kLoc1] = std::numeric_limits<Scalar>::quiet_NaN();
  // The collision's four and its outlier.
  set(5, collision, -0.25F, -1.F);
  set(6, collision, 0.1F, -0.3F);
  set(7, away, 0.05F, 0.2F);
  set(8, collision, 0.2F, 0.5F);
  set(9, collision, -0.05F, 1.2F);
  std::vector<PrimaryVertexTrack> perigees(tracks.size());
  for (std::uint32_t t = 0; t < perigees.size(); ++t) {
    perigees[t].time = {.start = 1000U + (10U * t), .width = 200U};
    perigees[t].siliconTime = perigees[t].time;
  }

  auto& pool = *std::pmr::get_default_resource();
  detail::TaskArena arena{1};
  BoundedVector<PrimaryVertex> vertices(&pool);
  BoundedVector<std::uint32_t> contributors(&pool);
  const std::array<std::uint32_t, 10> members{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  contributors.assign(members.begin(), members.end());
  const auto vertexAt = [&](const Vec3F& position, std::uint32_t first, std::uint32_t count) {
    auto& vertex = vertices.emplace_back();
    vertex.position = position;
    vertex.firstContributor = first;
    vertex.contributors = count;
  };
  vertexAt({0.F, 0.F, 0.7F}, 0, 3);
  vertexAt(collision, 3, 2);
  vertexAt(collision, 5, 5);
  const BeamLine beam{.sigmaX = 0.002, .sigmaY = 0.002, .sigmaZ = 6.};
  const auto report = fitPrimaryVertices<Barrel>(prop, *geometry, tracks, perigees, 0U, beamLinePrior(beam), chiSquareQuantile(2, 4.), vertices, contributors, arena, pool);

  BOOST_REQUIRE_EQUAL(vertices.size(), 1U);
  const auto& kept = vertices.front();
  BOOST_TEST(kept.firstContributor == 0U);
  BOOST_REQUIRE_EQUAL(kept.contributors, 4U);
  BOOST_REQUIRE_EQUAL(contributors.size(), 4U);
  const std::array<std::uint32_t, 4> expected{5, 6, 8, 9};
  for (std::uint32_t k = 0; k < expected.size(); ++k) {
    BOOST_TEST(contributors[k] == expected[k]);
  }
  BOOST_TEST(std::abs(kept.position[2] - collision[2]) < 0.01F);
  // The intersection of tracks 5, 6, 8 and 9's boxes.
  BOOST_TEST(kept.timeBox.start == 1090U);
  BOOST_TEST(kept.timeBox.width == 160U);
  BOOST_TEST(report.statuses[static_cast<std::uint32_t>(VertexFitStatus::kOk)] == 1U);
  BOOST_TEST(report.releasedTracks == 2U); // the failed fit's two
  BOOST_TEST(report.emptied == 1U);
  BOOST_TEST(report.outliers == 4U); // the three tracks apart and the collision's outlier
}

} // namespace o2::gtrk::workflow

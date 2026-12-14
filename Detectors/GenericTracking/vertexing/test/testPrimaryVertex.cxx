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

#define BOOST_TEST_MODULE GTrkPrimaryVertex
#define BOOST_TEST_DYN_LINK
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"

#include "BandMaterial.h"
#include "ToyBarrel8.h"

#include <boost/test/unit_test.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <span>
#include <vector>

using namespace o2::gtrk;

namespace
{
/// A TOF hit's time resolution [ps], ALICE 3's.
constexpr Scalar kHitSigmaPS = 20.F;

/// A beam line at the origin, 20 um wide, collisions at their nominal BC
/// (no luminous length, so no spread of their times).
constexpr BeamLine kBeam{.sigmaX = 0.002, .sigmaY = 0.002, .sigmaZ = 0.};

void addCollision(std::vector<PrimaryVertexTrack>& tracks, Vec3F point, std::int32_t count, TimeEstPS time)
{
  for (std::int32_t i = 0; i < count; ++i) {
    const auto cosPhi = std::cos(static_cast<Scalar>(i));
    const auto sinPhi = std::sin(static_cast<Scalar>(i));
    const Scalar cotTheta = 0.6F - 0.1F * static_cast<Scalar>(i);
    tracks.push_back({.time = time, .siliconTime = time, .d0 = -sinPhi * point[0] + cosPhi * point[1], .z = point[2] - (cosPhi * point[0] + sinPhi * point[1]) * cotTheta, .varianceD = 1.e-5F, .varianceZ = 4.e-5F, .covarianceDZ = 5.e-6F, .cosPhi = cosPhi, .sinPhi = sinPhi, .cotTheta = cotTheta});
  }
}

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();

/// The finder's products and each track's vertex, kNone for none, read
/// back from the vertices' ranges, which must partition the contributors in
/// vertex order, each range in track order.
struct Found {
  BoundedVector<PrimaryVertex> vertices;
  BoundedVector<std::uint32_t> contributors;
  std::vector<std::uint32_t> owners;
};

Found findVertices(std::span<const PrimaryVertexTrack> tracks, const BeamLine& beam, std::int32_t threads, const PrimaryVertexFitOptions& options = {}, PrimaryVertexFitReport* report = nullptr)
{
  detail::TaskArena arena{threads};
  auto& pool = *std::pmr::get_default_resource();
  Found found{.vertices = BoundedVector<PrimaryVertex>(&pool), .contributors = BoundedVector<std::uint32_t>(&pool), .owners = std::vector<std::uint32_t>(tracks.size(), kNone)};
  findPrimaryVertices(tracks, beam, PrimaryVertexSettings{}, arena, pool, found.vertices, found.contributors, options, report);
  std::uint32_t next = 0;
  for (std::uint32_t v = 0; v < found.vertices.size(); ++v) {
    const auto& vertex = found.vertices[v];
    BOOST_REQUIRE_EQUAL(vertex.firstContributor, next);
    next += vertex.contributors;
    BOOST_REQUIRE_LE(next, found.contributors.size());
    for (auto k = vertex.firstContributor; k < next; ++k) {
      const auto track = found.contributors[k];
      BOOST_REQUIRE_LT(track, tracks.size());
      BOOST_REQUIRE(k == vertex.firstContributor || found.contributors[k - 1U] < track);
      BOOST_REQUIRE_EQUAL(found.owners[track], kNone);
      found.owners[track] = v;
    }
  }
  BOOST_REQUIRE_EQUAL(next, found.contributors.size());
  return found;
}

/// Each vertex's box is its contributors' intersection and holds its
/// nominal bunch crossing.
void checkSupport(const std::vector<PrimaryVertexTrack>& tracks, const Found& found)
{
  std::vector<TimeEstPS> intersections(found.vertices.size(), {.start = 0U, .width = std::numeric_limits<std::uint32_t>::max()});
  for (std::size_t i = 0; i < tracks.size(); ++i) {
    if (found.owners[i] != kNone) {
      auto& intersection = intersections[found.owners[i]];
      BOOST_REQUIRE(intersection.isCompatible(tracks[i].time));
      intersection += tracks[i].time;
    }
  }
  for (std::size_t i = 0; i < found.vertices.size(); ++i) {
    const auto& vertex = found.vertices[i];
    BOOST_CHECK_EQUAL(vertex.timeBox.start, intersections[i].start);
    BOOST_CHECK_EQUAL(vertex.timeBox.width, intersections[i].width);
    BOOST_CHECK(vertex.timeBox.contains(vertex.bcPS));
  }
}
} // namespace

/// A straight track from a sensor of the innermost layer to its perigee
/// about an offset beam point B: from the point P where it crosses the
/// sensor, along its transverse direction u = (cos phi, sin phi), d0 =
/// (P - B) . (-sin phi, cos phi) and z = P_z + ((B - P) . u) cot theta; the
/// material in front of the sensor widens it.
BOOST_AUTO_TEST_CASE(ProjectInwardToOffsetBeamLine)
{
  using Barrel = detectors::ToyBarrel8;
  const auto detector = toyGeometry<Barrel>();
  const auto geometry = std::make_unique<TrackingGeometry<Barrel>>(detector);
  geometry->material() = noMaterial<Barrel>();
  BoundTrackState state;
  state.surface = firstSensorOfLayer<Barrel>(0);
  const auto& plane = geometry->surface(state.surface);
  state.par[kLoc0] = 0.003F;
  state.par[kLoc1] = 0.5F;
  state.par[kPhi] = std::atan2(plane.normal[1], plane.normal[0]);
  state.par[kTheta] = std::atan2(1.F, 0.25F);
  state.par[kQOverP] = 1.F;
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    state.variance(i) = 1.e-4F;
  }
  const Propagator prop{.bzKiloGauss = 0.F};
  constexpr Scalar kBeamX = 0.08F;
  constexpr Scalar kBeamY = -0.04F;
  const BeamLine beam{.x = kBeamX, .y = kBeamY, .sigmaX = 0.01, .sigmaY = 0.01, .sigmaZ = 0.};
  const TimeEstPS time{.start = 2'700'000'000U, .width = 35U};
  Scalar crossing[3]{};
  surfaceToGlobal(plane, state.loc0(), state.loc1(), crossing);
  const Scalar cosPhi = std::cos(state.phi());
  const Scalar sinPhi = std::sin(state.phi());
  const Scalar d0 = (-sinPhi * (crossing[0] - kBeamX)) + (cosPhi * (crossing[1] - kBeamY));
  const Scalar z = crossing[2] + (((cosPhi * (kBeamX - crossing[0])) + (sinPhi * (kBeamY - crossing[1]))) * 0.25F);
  const auto at = projectPrimaryVertexTrack(prop, *geometry, state, time, time, beam);
  BOOST_CHECK_SMALL(at.d0 - d0, 1.e-5F);
  BOOST_CHECK_SMALL(at.z - z, 1.e-5F);
  BOOST_CHECK_GT(at.varianceD, state.variance(kLoc0));
  BOOST_CHECK_GT(at.varianceZ, state.variance(kLoc1));
  BOOST_CHECK_EQUAL(at.time.start, time.start);
  BOOST_CHECK_EQUAL(at.time.width, time.width);
  geometry->material() = *bandMaterial<Barrel>(0.01);
  const auto inMaterial = projectPrimaryVertexTrack(prop, *geometry, state, time, time, beam);
  BOOST_CHECK_GT(inMaterial.varianceD, at.varianceD);
  BOOST_CHECK_GT(inMaterial.varianceZ, at.varianceZ);
}

BOOST_AUTO_TEST_CASE(SpatialFitAndBoxIntersection)
{
  constexpr Scalar kBeamX = 0.08F;
  constexpr Scalar kBeamY = -0.04F;
  const BeamLine beam{.x = kBeamX, .y = kBeamY, .sigmaX = 0.01, .sigmaY = 0.01, .sigmaZ = 0.};
  const Vec3F relative{0.003F, -0.002F, -2.30F};
  std::vector<PrimaryVertexTrack> tracks;
  constexpr auto base = static_cast<std::uint32_t>(psOfBC(110'000)) - 20U;
  addCollision(tracks, relative, 12, {.start = base, .width = 49});
  tracks[0].time = {.start = base + 9, .width = 38};
  tracks[3].time = {.start = base + 14, .width = 41};
  tracks.push_back({}); // invalid time and covariance
  tracks.push_back(tracks.front());
  tracks.back().d0 += 0.5F; // displaced track

  auto found = findVertices(tracks, beam, 2);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 1);
  BOOST_CHECK_SMALL(found.vertices.front().position[0] - kBeamX - relative[0], 1.e-4F);
  BOOST_CHECK_SMALL(found.vertices.front().position[1] - kBeamY - relative[1], 1.e-4F);
  BOOST_CHECK_SMALL(found.vertices.front().position[2] - relative[2], 1.e-4F);
  BOOST_CHECK_GT(found.vertices.front().covariance[0], 0.F);
  BOOST_CHECK_GT(found.vertices.front().covariance[2], 0.F);
  BOOST_CHECK_GT(found.vertices.front().covariance[5], 0.F);
  BOOST_CHECK_EQUAL(found.vertices.front().timeBox.start, base + 14);
  BOOST_CHECK_EQUAL(found.vertices.front().timeBox.width, 33U);
  BOOST_CHECK_EQUAL(found.vertices.front().contributors, 12U);
  BOOST_CHECK_EQUAL(found.owners[12], kNone);
  BOOST_CHECK_EQUAL(found.owners[13], kNone);
  checkSupport(tracks, found);
}

BOOST_AUTO_TEST_CASE(DisjointTouchingBoxesAndDistinctZ)
{
  std::vector<PrimaryVertexTrack> tracks;
  const Vec3F point{0.F, 0.F, 0.05F};
  constexpr auto t0 = static_cast<std::uint32_t>(psOfBC(100));
  constexpr auto t1 = static_cast<std::uint32_t>(psOfBC(101));
  constexpr auto t2 = static_cast<std::uint32_t>(psOfBC(102));
  // These boxes overlap in ps in the gap between the two nominal BCs.
  addCollision(tracks, point, 5, {.start = t0, .width = t1 - t0});
  addCollision(tracks, point, 7, {.start = t1 - 2, .width = t2 - t1 + 2});
  addCollision(tracks, {0.F, 0.F, -0.20F}, 6, {.start = t0, .width = t2 - t0});
  // A broad track can vote for either time but can contribute only once.
  addCollision(tracks, point, 1, {.start = t0 - 10, .width = t2 - t0 + 15});
  // A peak whose boxes miss every BC has no time support.
  addCollision(tracks, {0.F, 0.F, 1.F}, 5, {.start = t0 + 1, .width = 15});

  auto found = findVertices(tracks, kBeam, 1);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 3);
  BOOST_CHECK_SMALL(found.vertices[0].position[2] + 0.20F, 1.e-5F);
  BOOST_CHECK_SMALL(found.vertices[1].position[2] - 0.05F, 1.e-5F);
  BOOST_CHECK_SMALL(found.vertices[2].position[2] - 0.05F, 1.e-5F);
  for (std::uint32_t i = 0; i < 5; ++i) {
    BOOST_CHECK_EQUAL(found.owners[i], 1U);
  }
  for (std::uint32_t i = 5; i < 12; ++i) {
    BOOST_CHECK_EQUAL(found.owners[i], 2U);
  }
  for (std::uint32_t i = 19; i < tracks.size(); ++i) {
    BOOST_CHECK_EQUAL(found.owners[i], kNone);
  }
  checkSupport(tracks, found);

  const auto expected = found.vertices;
  const auto expectedOwners = found.owners;
  const auto fourThreads = findVertices(tracks, kBeam, 4);
  BOOST_TEST(fourThreads.owners == expectedOwners, boost::test_tools::per_element());
  BOOST_REQUIRE_EQUAL(fourThreads.vertices.size(), expected.size());
  for (std::size_t i = 0; i < fourThreads.vertices.size(); ++i) {
    BOOST_TEST(fourThreads.vertices[i].position == expected[i].position, boost::test_tools::per_element());
    BOOST_CHECK_EQUAL(fourThreads.vertices[i].timeBox.start, expected[i].timeBox.start);
    BOOST_CHECK_EQUAL(fourThreads.vertices[i].timeBox.width, expected[i].timeBox.width);
  }

  const auto none = findVertices({}, kBeam, 1);
  BOOST_CHECK(none.vertices.empty());
  BOOST_CHECK(none.contributors.empty());
}

BOOST_AUTO_TEST_CASE(PairwiseOverlapDoesNotCreateACommonTime)
{
  const Vec3F point{0.F, 0.F, 0.2F};
  std::vector<PrimaryVertexTrack> tracks;
  addCollision(tracks, point, 1, frameBox(100, 102, 0));
  addCollision(tracks, point, 1, frameBox(101, 103, 0));
  addCollision(tracks, point, 1, frameBox(102, 104, 0));
  auto found = findVertices(tracks, kBeam, 2);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 1);
  BOOST_CHECK_EQUAL(found.vertices.front().contributors, 2U);
  checkSupport(tracks, found);
}

BOOST_AUTO_TEST_CASE(WideTracksDoNotFormASecondVertex)
{
  // Tracks of millimetre z resolution, compatible with the collision but
  // measured beyond its fit window, join it by their own reach instead of
  // seeding a candidate of their own; their weight moves it by their mean.
  constexpr auto t0 = static_cast<std::uint32_t>(psOfBC(100));
  const TimeEstPS box{.start = t0 - 10U, .width = 20U};
  std::vector<PrimaryVertexTrack> tracks;
  addCollision(tracks, {0.F, 0.F, 0.F}, 50, box);
  addCollision(tracks, {0.F, 0.F, 0.6F}, 40, box);
  for (std::size_t i = 50; i < tracks.size(); ++i) {
    tracks[i].varianceZ = 0.3F * 0.3F;
  }
  Scalar weights = 0.F;
  Scalar weightedZ = 0.F;
  for (const auto& track : tracks) {
    weights += 1.F / track.varianceZ;
    weightedZ += track.z / track.varianceZ;
  }
  auto found = findVertices(tracks, kBeam, 1);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 1);
  BOOST_CHECK_SMALL(found.vertices.front().position[2] - weightedZ / weights, 1.e-4F);
  BOOST_CHECK_EQUAL(found.vertices.front().contributors, tracks.size());
  checkSupport(tracks, found);
}

BOOST_AUTO_TEST_CASE(EarlyCollisionKeepsItsTimedTracks)
{
  // A collision 300 ps before BC 100: its silicon frame starts at the BC,
  // its TOF boxes end at their hits, before it.
  constexpr auto bc = static_cast<std::uint32_t>(psOfBC(100));
  constexpr auto width = static_cast<std::uint32_t>(psOfBC(1));
  std::vector<PrimaryVertexTrack> tracks;
  addCollision(tracks, {0.F, 0.F, 0.1F}, 6, frameBox(100, 110, 0));
  addCollision(tracks, {0.F, 0.F, 0.1F}, 4, {.start = bc - 300U - width, .width = width});
  const auto found = findVertices(tracks, kBeam, 1);
  for (const auto& vertex : found.vertices) {
    BOOST_CHECK_LT(vertex.contributors, tracks.size());
  }
  // A 6 cm luminous length: 200 ps of collision-time spread.
  const auto wideBeam = findVertices(tracks, {.sigmaX = kBeam.sigmaX, .sigmaY = kBeam.sigmaY, .sigmaZ = 6.}, 1);
  BOOST_REQUIRE_EQUAL(wideBeam.vertices.size(), 1);
  BOOST_CHECK_EQUAL(wideBeam.vertices.front().contributors, tracks.size());
  BOOST_CHECK_EQUAL(wideBeam.vertices.front().bcPS, bc);
}

BOOST_AUTO_TEST_CASE(AmbiguousTrackGoesToTheLargerVertex)
{
  // A track of half-millimetre z resolution between two collisions 1 mm
  // apart, a little closer to the smaller one.
  const auto box = frameBox(100, 101, 0);
  std::vector<PrimaryVertexTrack> tracks;
  addCollision(tracks, {0.F, 0.F, 0.F}, 30, box);
  addCollision(tracks, {0.F, 0.F, 0.1F}, 3, box);
  addCollision(tracks, {0.F, 0.F, 0.06F}, 1, box);
  tracks.back().varianceZ = 0.05F * 0.05F;
  auto found = findVertices(tracks, kBeam, 1);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 2);
  const auto larger = found.vertices[0].contributors > found.vertices[1].contributors ? 0U : 1U;
  BOOST_CHECK_SMALL(found.vertices[larger].position[2], 1.e-3F);
  BOOST_CHECK_EQUAL(found.owners.back(), larger);
  checkSupport(tracks, found);
}

BOOST_AUTO_TEST_CASE(SameZCollisionsInAdjacentBCsStayApart)
{
  std::vector<PrimaryVertexTrack> tracks;
  const auto early = frameBox(100, 101, 0);
  const auto late = frameBox(101, 102, 0);
  addCollision(tracks, {0.F, 0.F, 0.01F}, 8, early);
  addCollision(tracks, {0.F, 0.F, 0.13F}, 9, early);
  addCollision(tracks, {0.F, 0.F, 0.01F}, 5, late);
  addCollision(tracks, {0.F, 0.F, 0.01F}, 1, frameBox(100, 102, 0));

  auto found = findVertices(tracks, kBeam, 4);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 3);
  checkSupport(tracks, found);
  BOOST_CHECK_SMALL(found.vertices[0].position[2] - 0.01F, 1.e-5F);
  BOOST_CHECK_SMALL(found.vertices[1].position[2] - 0.13F, 1.e-5F);
  BOOST_CHECK_SMALL(found.vertices[2].position[2] - 0.01F, 1.e-5F);
}

BOOST_AUTO_TEST_CASE(VertexTimeUsesIntervalWeightedMassHypotheses)
{
  const auto bc = static_cast<std::uint32_t>(psOfBC(15000));
  const auto epoch = static_cast<double>(bc);
  const TimeEstPS box{.start = bc, .width = 1U};
  std::vector<PrimaryVertexTrack> tracks;
  addCollision(tracks, {0.F, 0.F, 0.012F}, 4, box);
  std::vector<PrimaryVertexTrackTime> times(tracks.size());
  for (std::size_t i = 0; i < 2U; ++i) {
    times[i].hypotheses[0] = {.timePS = epoch + 400., .sigmaPS = 25.F, .weight = 0.05F};
    times[i].hypotheses[1] = {.timePS = epoch + 80. + 20. * static_cast<double>(i), .sigmaPS = 25.F, .weight = 1.F};
  }
  PrimaryVertexFitReport report;
  auto found = findVertices(tracks, kBeam, 1, {.trackTimes = times, .timeResolutionPS = kHitSigmaPS}, &report);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 1U);
  const auto result = found.vertices.front();
  BOOST_CHECK_EQUAL(result.t0Contributors, 2U);
  BOOST_CHECK_EQUAL(result.bcPS, bc);
  BOOST_CHECK_SMALL(result.t0PS - 90.F, 0.05F);
  BOOST_CHECK_GT(result.t0SigmaPS, 25.F / std::sqrt(2.F));

  for (std::size_t i = 0; i < 2U; ++i) {
    times[i].hypotheses[0].weight = 1.F;
  }
  const auto unweighted = findVertices(tracks, kBeam, 1, {.trackTimes = times, .timeResolutionPS = kHitSigmaPS}, &report);
  BOOST_REQUIRE_EQUAL(unweighted.vertices.size(), 1U);
  BOOST_CHECK_EQUAL(unweighted.vertices.front().t0Contributors, 0U);
  BOOST_CHECK_EQUAL(unweighted.vertices.front().contributors, 4U);
}

BOOST_AUTO_TEST_CASE(TrackTimeResolvesAnAmbiguousSpatialAssignment)
{
  const auto bc = static_cast<std::uint32_t>(psOfBC(100));
  const auto epoch = static_cast<double>(bc);
  const TimeEstPS box{.start = bc, .width = 1U};
  std::vector<PrimaryVertexTrack> tracks;
  addCollision(tracks, {0.F, 0.F, -0.06F}, 6, box);
  addCollision(tracks, {0.F, 0.F, 0.06F}, 6, box);
  addCollision(tracks, {0.F, 0.F, 0.05F}, 2, box);
  tracks[12].varianceZ = tracks[13].varianceZ = 0.01F;

  auto found = findVertices(tracks, kBeam, 1);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 2U);
  BOOST_CHECK_EQUAL(found.owners[12], found.owners[6]);
  BOOST_CHECK_EQUAL(found.owners[13], found.owners[6]);

  std::vector<PrimaryVertexTrackTime> times(tracks.size());
  for (std::size_t i = 0; i < 12U; ++i) {
    times[i].hypotheses[0] = {.timePS = epoch + (i < 6U ? -175. : 175.), .sigmaPS = 25.F};
  }
  times[12].hypotheses[1] = {.timePS = epoch - 175., .sigmaPS = 25.F};
  PrimaryVertexFitReport report;
  const auto withTimes = findVertices(tracks, kBeam, 1, {.trackTimes = times, .timeResolutionPS = kHitSigmaPS}, &report);
  BOOST_REQUIRE_EQUAL(withTimes.vertices.size(), 2U);
  BOOST_CHECK_EQUAL(report.timeSplits, 0U);
  BOOST_CHECK_EQUAL(report.timeReassignments, 1U);
  BOOST_CHECK_EQUAL(withTimes.owners[12], withTimes.owners[0]);
  BOOST_CHECK_EQUAL(withTimes.owners[13], withTimes.owners[6]);
  checkSupport(tracks, withTimes);
}

BOOST_AUTO_TEST_CASE(FineTimeSeparatesTwoCollisionsInOneCrossing)
{
  const auto bc = static_cast<std::uint32_t>(psOfBC(100));
  const TimeEstPS box{.start = bc, .width = 1U};
  std::vector<PrimaryVertexTrack> tracks;
  addCollision(tracks, {0.F, 0.F, 0.012F}, 6, box);
  addCollision(tracks, {0.F, 0.F, 0.014F}, 6, box);
  const auto found = findVertices(tracks, kBeam, 1);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 1U);

  std::vector<PrimaryVertexTrackTime> times(tracks.size());
  for (std::size_t i = 0; i < times.size(); ++i) {
    const auto centrePS = static_cast<double>(bc) + (i < 6 ? -125. : 125.);
    times[i].hypotheses[i % 6 < 4 ? 0 : 1] = {.timePS = centrePS, .sigmaPS = 25.F};
  }
  PrimaryVertexFitReport report;
  const auto withTimes = findVertices(tracks, kBeam, 1, {.trackTimes = times, .timeResolutionPS = kHitSigmaPS}, &report);
  BOOST_REQUIRE_EQUAL(withTimes.vertices.size(), 2U);
  BOOST_CHECK_EQUAL(report.timeSplits, 1U);
  BOOST_CHECK_NE(withTimes.owners[0], withTimes.owners[6]);
  for (std::size_t i = 0; i < tracks.size(); ++i) {
    BOOST_CHECK_EQUAL(withTimes.owners[i], withTimes.owners[(i / 6) * 6]);
  }
  checkSupport(tracks, withTimes);

  // Two outliers do not establish a peak. The remaining tracks have no TOF.
  for (std::size_t i = 0; i < times.size(); ++i) {
    times[i] = {};
    if (i < 8) {
      times[i].hypotheses[0] = {.timePS = static_cast<double>(bc) + (i < 6 ? 0. : 220.), .sigmaPS = 25.F};
    }
  }
  const auto outliers = findVertices(tracks, kBeam, 1, {.trackTimes = times, .timeResolutionPS = kHitSigmaPS}, &report);
  BOOST_CHECK_EQUAL(outliers.vertices.size(), 1U);
  BOOST_CHECK_EQUAL(report.timeSplits, 0U);
}

BOOST_AUTO_TEST_CASE(AlternativeMassDoesNotCountAsASecondCollision)
{
  const auto bc = static_cast<std::uint32_t>(psOfBC(100));
  const TimeEstPS box{.start = bc, .width = 1U};
  std::vector<PrimaryVertexTrack> tracks;
  addCollision(tracks, {0.F, 0.F, 0.012F}, 10, box);
  std::vector<PrimaryVertexTrackTime> times(tracks.size());
  for (std::size_t i = 0; i < 8U; ++i) {
    times[i].hypotheses[0] = {.timePS = static_cast<double>(bc) + (i < 4 ? 0. : 125.), .sigmaPS = 25.F};
    if (i >= 4) {
      times[i].hypotheses[1] = {.timePS = static_cast<double>(bc), .sigmaPS = 25.F};
    }
  }
  PrimaryVertexFitReport report;
  const auto found = findVertices(tracks, kBeam, 1, {.trackTimes = times, .timeResolutionPS = kHitSigmaPS}, &report);
  BOOST_REQUIRE_EQUAL(found.vertices.size(), 1U);
  BOOST_CHECK_EQUAL(report.timeSplits, 0U);
  checkSupport(tracks, found);
}

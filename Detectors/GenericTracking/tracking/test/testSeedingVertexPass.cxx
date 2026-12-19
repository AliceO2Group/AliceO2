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

/// \file testSeedingVertexPass.cxx
/// \brief The seeding vertexer before the tracking: one vertex per collision from the pass over the innermost
///        layers, the same list at any thread count, and the seeding-vertex
///        iterations finding with it the tracks they find with the true
///        vertices.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK SeedingVertexPass
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/SeedingVertexPass.h"
#include "GenericTracking/Tracking/Tracker.h"

#include "BandMaterial.h"
#include "ToyBarrel8Fixture.h"
#include "UniformMaterial.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace o2::gtrk
{

namespace
{

using namespace toybarrel8;
using Pass = SeedingVertexPass<Det>;

/// Two collisions of eight tracks each, 500 ns apart, every track 0.5 to 2.6
/// GeV from the origin.
constexpr std::uint32_t kCollisions = 2U;
constexpr std::uint32_t kTracksPerCollision = 8U;
constexpr std::uint32_t kTracks = kCollisions * kTracksPerCollision;
constexpr std::array<double, kCollisions> kStartNS{37., 537.};
constexpr double kDurationNS = 600.;

std::vector<Hit> hits()
{
  std::vector<Hit> result;
  for (std::uint32_t track = 0; track < kTracks; ++track) {
    const auto k = static_cast<double>(track);
    const double pt = 0.5 + (0.3 * static_cast<double>(track % kTracksPerCollision));
    const auto one = sensorHelixHits(std::fmod(0.3 + (2.1 * k), kTwoPi<double>), 0.03 * std::cos(1.3 * k), pt, kStartNS[track / kTracksPerCollision]);
    BOOST_REQUIRE(one.size() == kLayers);
    result.insert(result.end(), one.begin(), one.end());
  }
  return result;
}

/// The pass: the beam line, the three innermost layers, no holes, 0.3 GeV.
IterationSettings passSettings()
{
  auto settings = iterationSettings();
  settings.windows.minPtGeV = 0.3;
  settings.minClusters = 3;
  settings.maxKinks = 0;
  settings.skipLinks = false;
  settings.layerMask = 0b111U;
  settings.follow = false;
  return settings;
}

const LinkMaterial<Det>& noScattering() { return noMaterial<Det>(); }

/// The pass's slices: three blocks, as the tracking's in these tests.
constexpr std::int32_t kSliceBlocks = 3;

Pass::Result findVertices(const Fixture& fixture, std::int32_t threads, std::int32_t sliceBlocks = kSliceBlocks)
{
  Pass pass{passSettings(), SeedingVertexerSettings{}, Fixture::kBeamConstraint, noScattering(), std::make_shared<BoundedMemoryResource>(), 2U, threads};
  auto result = pass.find(*fixture.frame, frameBounds(*fixture.frame), sliceBlocks);
  BOOST_REQUIRE(result.status == StageStatus::kComplete);
  return result;
}

/// A track as compared: its iteration, its rows and its chi2's bits.
struct Found {
  std::uint8_t iteration = 0U;
  std::vector<std::uint32_t> rows;
  std::uint32_t chi2 = 0U;
  bool operator==(const Found&) const = default;
};

/// The tracks of two seeding-vertex iterations, at 1 and 0.3 GeV, seeded from
/// \a vertices.
std::vector<Found> trackFrom(const Fixture& fixture, std::span<const SeedingVertex> vertices)
{
  auto first = iterationSettings();
  first.vertexSource = VertexSource::kSeedingVertices;
  auto second = first;
  second.windows.minPtGeV = 0.3;
  const std::vector<IterationSettings> settings{first, second};
  Tracker<Det> tracker{settings, Fixture::kBeamConstraint, noScattering(), std::make_shared<BoundedMemoryResource>(), 2U, 1};
  tracker.setTrackModel(trackingGeometry(), Propagator{});
  const auto result = tracker.run(*fixture.frame, tracker.planTimeframe(*fixture.frame, frameBounds(*fixture.frame), vertices, 3));
  BOOST_REQUIRE(result.status == StageStatus::kComplete);
  std::vector<Found> tracks;
  tracks.reserve(result.store->size());
  const auto view = result.store->tracks().view();
  for (std::uint32_t i = 0; i < result.store->size(); ++i) {
    const auto rows = result.store->rows(i);
    tracks.push_back({
      .iteration = view.iteration[i],
      .rows = {rows.begin(), rows.end()},
      .chi2 = std::bit_cast<std::uint32_t>(view.chi2[i]),
    });
  }
  return tracks;
}

} // namespace

/// After `endTimeframe` the pass's pool holds what it held before `find`, the
/// seeding vertexer's work arrays included; the result is the caller's, off the pool.
BOOST_AUTO_TEST_CASE(EndTimeframeGivesTheMemoryBack)
{
  const Fixture fixture{hits(), kDurationNS};
  for (const std::int32_t threads : {1, 4}) {
    BOOST_TEST_CONTEXT("threads " << threads)
    {
      const auto memory = std::make_shared<BoundedMemoryResource>();
      Pass pass{passSettings(), SeedingVertexerSettings{}, Fixture::kBeamConstraint, noScattering(), memory, 2U, threads};
      const auto before = memory->getUsedMemory();
      for (std::int32_t timeframe = 0; timeframe < 2; ++timeframe) {
        const auto result = pass.find(*fixture.frame, frameBounds(*fixture.frame), kSliceBlocks);
        BOOST_REQUIRE(result.status == StageStatus::kComplete);
        BOOST_TEST(result.found.vertices.size() == kCollisions);
        BOOST_TEST(memory->getUsedMemory() > before);
        BOOST_TEST(memory->getPeakMemory() > before);
        pass.endTimeframe();
        BOOST_TEST(memory->getUsedMemory() == before);
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(OneVertexPerCollision)
{
  const Fixture fixture{hits(), kDurationNS};
  const auto result = findVertices(fixture, 1);
  const auto& found = result.found;
  // Every track's one triplet on layers 0-1-2 is a candidate; a combinatorial
  // one besides them fails the candidates' cuts.
  BOOST_TEST(found.triplets > kTracks);
  BOOST_TEST(found.candidates == kTracks);
  BOOST_REQUIRE(found.vertices.size() == kCollisions);
  for (std::uint32_t collision = 0; collision < kCollisions; ++collision) {
    BOOST_TEST_CONTEXT("collision " << collision)
    {
      const auto& vertex = found.vertices[collision];
      BOOST_TEST(found.contributors[collision] == kTracksPerCollision);
      BOOST_TEST(std::abs(vertex.z) < 5.e-4F);
      // Its box holds the collision's tick: the vertices come in time order.
      const auto startPS = static_cast<std::uint32_t>(kStartNS[collision] * 1000.);
      BOOST_TEST(vertex.timePS <= startPS);
      BOOST_TEST(startPS < vertex.timePS + vertex.widthPS);
    }
  }
}

BOOST_AUTO_TEST_CASE(TheListDoesNotDependOnTheThreads)
{
  const Fixture fixture{hits(), kDurationNS};
  const auto one = findVertices(fixture, 1).found;
  const auto four = findVertices(fixture, 4).found;
  BOOST_REQUIRE(one.vertices.size() == four.vertices.size());
  for (std::size_t v = 0; v < one.vertices.size(); ++v) {
    BOOST_TEST(one.vertices[v].timePS == four.vertices[v].timePS);
    BOOST_TEST(one.vertices[v].widthPS == four.vertices[v].widthPS);
    BOOST_TEST(sameBits(one.vertices[v].z, four.vertices[v].z));
    BOOST_TEST(sameBits(one.vertices[v].varZ, four.vertices[v].varZ));
    BOOST_TEST(one.contributors[v] == four.contributors[v]);
  }
}

/// Each slice finds its core's frames' vertices: the list and the claims
/// are the timeframe's in one slice, at any width.
BOOST_AUTO_TEST_CASE(TheListDoesNotDependOnTheSlices)
{
  const Fixture fixture{hits(), kDurationNS};
  const auto find = [&](std::int32_t width) {
    Pass pass{passSettings(), SeedingVertexerSettings{}, Fixture::kBeamConstraint, noScattering(), std::make_shared<BoundedMemoryResource>(), 2U, 2};
    auto result = pass.find(*fixture.frame, frameBounds(*fixture.frame), width, true);
    BOOST_REQUIRE(result.status == StageStatus::kComplete);
    std::ranges::sort(result.claims, {}, [](const TripletClaim& claim) { return std::pair{claim.rows, claim.vertex}; });
    return result;
  };
  const auto whole = find(fixture.geometry.blockCount());
  BOOST_REQUIRE(whole.found.vertices.size() == kCollisions);
  for (const std::int32_t width : {1, 2, kSliceBlocks}) {
    BOOST_TEST_CONTEXT("slices of " << width << " blocks")
    {
      const auto sliced = find(width);
      BOOST_TEST(sliced.found.candidates == whole.found.candidates);
      BOOST_REQUIRE(sliced.found.vertices.size() == whole.found.vertices.size());
      for (std::size_t v = 0; v < whole.found.vertices.size(); ++v) {
        BOOST_TEST(sliced.found.vertices[v].timePS == whole.found.vertices[v].timePS);
        BOOST_TEST(sliced.found.vertices[v].widthPS == whole.found.vertices[v].widthPS);
        BOOST_TEST(sameBits(sliced.found.vertices[v].z, whole.found.vertices[v].z));
        BOOST_TEST(sameBits(sliced.found.vertices[v].varZ, whole.found.vertices[v].varZ));
        BOOST_TEST(sliced.found.contributors[v] == whole.found.contributors[v]);
      }
      BOOST_TEST(std::ranges::equal(sliced.claims, whole.claims, [](const TripletClaim& a, const TripletClaim& b) { return a.rows == b.rows && a.vertex == b.vertex; }));
    }
  }
}

/// The list seeds the seeding-vertex iterations: they find every track, the
/// same tracks as from the collisions' true vertices.
BOOST_AUTO_TEST_CASE(ItsListSeedsTheVertexListIterations)
{
  const Fixture fixture{hits(), kDurationNS};
  const auto found = findVertices(fixture, 1).found;
  std::vector<SeedingVertex> truth;
  truth.reserve(kCollisions);
  for (const double startNS : kStartNS) {
    truth.push_back({.timePS = static_cast<std::uint32_t>(startNS * 1000.), .widthPS = 0U, .z = 0.F, .varZ = 1.e-4F, .varTransverse = 1.e-6F});
  }
  const auto fromPass = trackFrom(fixture, found.vertices);
  BOOST_TEST(fromPass.size() == kTracks);
  BOOST_TEST((fromPass == trackFrom(fixture, truth)));
}

} // namespace o2::gtrk

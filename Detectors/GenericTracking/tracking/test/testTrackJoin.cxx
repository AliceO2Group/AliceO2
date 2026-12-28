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

/// \file testTrackJoin.cxx
/// \brief The join (TrackJoin.h) on ToyBarrel8: a helix's rows on the inner
///        four layers as an earlier iteration's track, its rows on the outer
///        four as the iteration's piece.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK track join
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TrackJoin.h"
#include "GenericTracking/Tracking/TrackRefit.h"

#include "BandMaterial.h"
#include "GridTestSupport.h"
#include "SerialReferences.h"
#include "ToyBarrel8Fixture.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace o2::gtrk
{

namespace
{
using toybarrel8::Det;
using toybarrel8::Fixture;
using Tracks = TrackRefit<Det>::Tracks;
using Rows = ClusterList<maxChainLayers<Det>>;
constexpr std::uint32_t kLayers = 8U;
constexpr std::uint32_t kSplit = 4U; ///< the piece's first layer

IterationParameters<Det> joinParameters() { return iterationParameters<Det>(test::toyIteration(test::toyWindows()), VertexConstraint{}, noMaterial<Det>()); }

/// \a fixture's rows on the layers from \a first up to \a last, innermost first.
std::vector<std::uint32_t> rowsOn(const Fixture& fixture, std::uint32_t first, std::uint32_t last)
{
  std::vector<std::uint32_t> rows;
  for (std::uint32_t layer = first; layer < last; ++layer) {
    rows.push_back(fixture.row(layer));
  }
  return rows;
}

/// A track per list of \a fixture's rows, fitted as the iteration's refit
/// fits them (`refitRows`, without a kink), all of iteration 0.
Tracks fittedTracks(const Fixture& fixture, const IterationParameters<Det>& parameters, const std::vector<std::vector<std::uint32_t>>& lists, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  Tracks tracks;
  tracks.setMemoryResource(pool.get());
  tracks.resize(static_cast<std::uint32_t>(lists.size()));
  const auto view = tracks.view();
  for (std::uint32_t track = 0; track < tracks.size(); ++track) {
    Rows rows;
    if (lists[track].size() > std::size(rows.index)) {
      BOOST_ERROR("track " << track << " has more rows than a road holds");
      return tracks;
    }
    std::ranges::fill(rows.index, Rows::kNoCluster);
    std::ranges::copy(lists[track], rows.index);
    const auto count = static_cast<std::uint8_t>(lists[track].size());
    const auto fit = refitRows<ExactScalar>(parameters, *fixture.frame, toybarrel8::trackingGeometry(), Propagator{}, detail::LinkSteps{}, rows.index, count, 0U);
    BOOST_REQUIRE(fit.status == PropagationStatus::kOk);
    writeFit(view, track, fit, rows, count, trackTimeBox(fixture.frame->measurements(), rows.index, count));
    view.iteration[track] = 0U;
    view.addedOutward[track] = 0U;
    view.addedInward[track] = 0U;
  }
  return tracks;
}

struct JoinResult {
  std::vector<std::uint32_t> joined;
  std::vector<std::uint32_t> changed;
};

/// The join of \a tracks' last (the piece) to the ones before it.
JoinResult joinLast(const Fixture& fixture, const IterationParameters<Det>& parameters, Tracks& tracks, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  detail::TaskArena arena{1};
  TrackJoin<Det> join(arena);
  join.setMemoryPool(pool);
  const auto bounds = frameBounds(*fixture.frame);
  const auto status = join.run(SerialForEach{}, 64U, &parameters, *fixture.frame, toybarrel8::trackingGeometry(), Propagator{}, tracks, tracks.size() - 1U, bounds.widthPS);
  BOOST_REQUIRE(status == StageStatus::kComplete);
  return {.joined = {join.joined().begin(), join.joined().end()}, .changed = {join.changed().begin(), join.changed().end()}};
}

} // namespace

/// The piece's inward search finds the earlier track's outermost row on the
/// layer before its own; the pair's joined refit passes the road's cut, and
/// the earlier track takes the eight rows in path order, with the added rows'
/// counts of the two ends.
BOOST_AUTO_TEST_CASE(APieceJoinsTheEarlierTrackItContinues)
{
  const auto hits = toybarrel8::sensorHelixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto parameters = joinParameters();
  auto tracks = fittedTracks(fixture, parameters, {rowsOn(fixture, 0U, kSplit), rowsOn(fixture, kSplit, kLayers)}, pool);
  tracks.view().addedInward[0] = 1U;
  tracks.view().addedOutward[0] = 2U;
  tracks.view().addedInward[1] = 2U;
  tracks.view().addedOutward[1] = 1U;

  const auto result = joinLast(fixture, parameters, tracks, pool);
  BOOST_REQUIRE_EQUAL(result.joined.size(), 1U);
  BOOST_TEST(result.joined[0] == 0U);
  BOOST_REQUIRE_EQUAL(result.changed.size(), 1U);
  BOOST_TEST(result.changed[0] == 0U);
  const auto view = tracks.view();
  BOOST_REQUIRE_EQUAL(static_cast<std::uint32_t>(view.count[0]), kLayers);
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    BOOST_TEST(view.clusters[0].index[layer] == fixture.row(layer));
  }
  BOOST_TEST(view.addedInward[0] == 1U);
  BOOST_TEST(view.addedOutward[0] == 1U);
}

/// The same helix's outer rows from a collision 60 ns later: the time
/// boxes do not overlap, and the piece stays apart.
BOOST_AUTO_TEST_CASE(APieceOfAnotherCollisionIsNotJoined)
{
  auto hits = toybarrel8::sensorHelixHits(0.42, 0.025, 1.8);
  const auto later = toybarrel8::sensorHelixHits(0.42, 0.025, 1.8, 60.);
  BOOST_REQUIRE(hits.size() == kLayers);
  BOOST_REQUIRE(later.size() == kLayers);
  std::copy(later.begin() + kSplit, later.end(), hits.begin() + kSplit);
  const Fixture fixture{hits, 100.};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto parameters = joinParameters();
  auto tracks = fittedTracks(fixture, parameters, {rowsOn(fixture, 0U, kSplit), rowsOn(fixture, kSplit, kLayers)}, pool);
  const auto view = tracks.view();
  const TimeEstPS earlier{.start = view.timePS[0], .width = view.widthPS[0]};
  const TimeEstPS piece{.start = view.timePS[1], .width = view.widthPS[1]};
  BOOST_REQUIRE(!earlier.isCompatible(piece));

  const auto result = joinLast(fixture, parameters, tracks, pool);
  BOOST_TEST(result.joined.empty());
  BOOST_TEST(result.changed.empty());
  BOOST_TEST(static_cast<std::uint32_t>(view.count[0]) == kSplit);
}

} // namespace o2::gtrk

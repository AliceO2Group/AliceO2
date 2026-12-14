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

/// \file testInactiveMatch.cxx
/// \brief The match of an inactive layer's free row to a track that ends
///        before the layer (InactiveMatch.h): taken where the row is more
///        likely the track's than a chance row, left free where it is not.
///
/// ToyLastInactive8 is ToyBarrel8's eight layers with the last one inactive,
/// as ALICE 3's oTOF.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK inactive match
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/InactiveMatch.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/SlicePlan.h"

#include "AnalyticLayout.h"
#include "BandMaterial.h"
#include "FollowFixture.h"
#include "GridTestSupport.h"
#include "SerialReferences.h"
#include "ToyBarrel8.h"
#include "ToyBarrel8Fixture.h"

#include <boost/test/unit_test.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace o2::gtrk
{

namespace detectors
{

/// ToyBarrel8 with layer 7 inactive (see above).
struct ToyLastInactive8 {
  static constexpr const char* name = "ToyLastInactive8";
  static constexpr auto barrelSpecs = ToyBarrel8::barrelSpecs;
  static constexpr std::array<DiscLayerSpec, 0> discSpecs{};
  static constexpr std::uint64_t inactiveLayers = std::uint64_t{1} << 7U;
  static constexpr auto layerLinks = ToyBarrel8::layerLinks;
  static constexpr auto barrelLayers = placedLayers(barrelSpecs);
  static constexpr auto discLayers = placedLayers(discSpecs);
  static constexpr std::int32_t nSensors = countSensors(barrelLayers, discLayers);
};

inline const bool kToyLastInactive8Published = publishToy<ToyLastInactive8>();

} // namespace detectors

namespace
{
using Det = detectors::ToyLastInactive8;
using toybarrel8::Hit;
using Fixture = toybarrel8::FixtureOf<Det>;
constexpr std::uint32_t kLayers = 8U;
constexpr LayerID kInactive = 7;

/// The match of a track fitted on layers 0-6 of \a hits, layer 7's row
/// among them: the matches, and the rows' use after the stage.
struct Matched {
  std::vector<TrackRow> matches;
  std::vector<std::uint8_t> used;
  std::uint32_t inactiveRow = 0U;
};

Matched matchLastLayer(const std::vector<Hit>& hits)
{
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  std::vector<std::uint32_t> rows;
  rows.reserve(kInactive);
  for (std::uint32_t layer = 0; layer < kInactive; ++layer) {
    rows.push_back(fixture.row(layer));
  }
  auto tracks = toybarrel8::fittedRows(fixture, rows, pool);
  // The track's box: its rows' (the fixture's rows all share one).
  const auto view = tracks.view();
  view.timePS[0] = fixture.columns.timePS[rows.front()];
  view.widthPS[0] = fixture.columns.widthPS[rows.front()];
  // A gate of 100 sigma: it and the window it sizes admit the row moved
  // below, so that only the likelihood ratio decides.
  const IterationSettings settings{.windows = test::toyWindows(), .vertexSource = VertexSource::kBeamLine};
  auto parameters = iterationParameters<Det>(settings, VertexConstraint{}, noMaterial<Det>());
  parameters.clusterChi2Max = 1.e4F;
  const auto bounds = frameBounds(*fixture.frame);
  Matched result{.matches = {}, .used = std::vector<std::uint8_t>(fixture.frame->size(), kFree), .inactiveRow = fixture.row(kInactive)};
  InactiveMatch<Det> match;
  match.setMemoryPool(pool);
  const auto status = match.run(SerialForEach{}, &parameters, *fixture.frame, toybarrel8::trackingGeometry<Det>(), Propagator{}, std::as_const(tracks), std::span<std::uint8_t>{result.used}, std::span<const std::uint32_t, kLayers>{bounds.widthPS});
  BOOST_REQUIRE(status == StageStatus::kComplete);
  result.matches.assign(match.matched().begin(), match.matched().end());
  return result;
}

} // namespace

/// The row on the track's helix, its sensor's only free row in the track's
/// time: far more likely the track's than a chance row, matched and taken.
BOOST_AUTO_TEST_CASE(TheRowOnTheTracksPathIsMatched)
{
  const auto hits = toybarrel8::sensorHelixHits<Det>(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  const auto result = matchLastLayer(hits);
  BOOST_REQUIRE_EQUAL(result.matches.size(), 1U);
  BOOST_TEST(result.matches[0].track == 0U);
  BOOST_TEST(result.matches[0].row == result.inactiveRow);
  BOOST_TEST(result.used[result.inactiveRow] == kExclusive);
}

/// The same row moved 0.5 mm along z, some 20 sigma: inside the gate, but its
/// Gaussian density at the prediction lies below the sensor's density of
/// rows by chance (one over its 2 cm2), a likelihood ratio below one. Not
/// matched; the row stays free.
BOOST_AUTO_TEST_CASE(ARowLessLikelyThanAChanceRowIsLeftFree)
{
  auto hits = toybarrel8::sensorHelixHits<Det>(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  hits[kInactive].point.z -= 0.05F;
  hits[kInactive].loc1 -= 0.05F;
  const auto result = matchLastLayer(hits);
  BOOST_TEST(result.matches.empty());
  BOOST_TEST(result.used[result.inactiveRow] == kFree);
}

} // namespace o2::gtrk

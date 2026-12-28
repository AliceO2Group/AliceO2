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

/// \file testInactiveLayers.cxx
/// \brief Inactive layers (LayerSpec.h), as ALICE 3's TOF in TRKFT3TOF: never
///        a hole, found by the follow's walk and after the outward walk (the
///        tail).
///
/// ToyInactive8 is ToyBarrel8's eight layers with layers 3 and 7 inactive:
/// layer 3 sits between 2 and 4, which also link directly (2 -> 4); layer 7
/// is the last, as ALICE 3's oTOF.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK inactive layers
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Tracking/ClusterJudge.h"
#include "GenericTracking/Tracking/CpuBackend.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/InactiveRows.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LinkHoles.h"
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
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

namespace o2::gtrk
{

namespace detectors
{

/// ToyBarrel8 with layers 3 and 7 inactive (see above).
struct ToyInactive8 {
  static constexpr const char* name = "ToyInactive8";
  static constexpr auto barrelSpecs = ToyBarrel8::barrelSpecs;
  static constexpr std::array<DiscLayerSpec, 0> discSpecs{};
  static constexpr std::uint64_t inactiveLayers = (std::uint64_t{1} << 3U) | (std::uint64_t{1} << 7U);
  static constexpr std::array<LayerLink, 8> layerLinks{{
    {.from = 0, .to = 1, .sourceMin = -1.50, .sourceMax = 1.50},
    {.from = 1, .to = 2, .sourceMin = -1.50, .sourceMax = 1.50},
    {.from = 2, .to = 3, .sourceMin = -1.50, .sourceMax = 1.50},
    {.from = 2, .to = 4, .sourceMin = -1.50, .sourceMax = 1.50},
    {.from = 3, .to = 4, .sourceMin = -1.50, .sourceMax = 1.50},
    {.from = 4, .to = 5, .sourceMin = -1.50, .sourceMax = 1.50},
    {.from = 5, .to = 6, .sourceMin = -1.50, .sourceMax = 1.50},
    {.from = 6, .to = 7, .sourceMin = -1.50, .sourceMax = 1.50},
  }};
  static constexpr auto barrelLayers = placedLayers(barrelSpecs);
  static constexpr auto discLayers = placedLayers(discSpecs);
  static constexpr std::int32_t nSensors = countSensors(barrelLayers, discLayers);
};

inline const bool kToyInactive8Published = publishToy<ToyInactive8>();

} // namespace detectors

namespace
{
using Det = detectors::ToyInactive8;
using toybarrel8::HeldOccupancy;
using toybarrel8::Hit;
using Fixture = toybarrel8::FixtureOf<Det>;
using Tracks = toybarrel8::FollowTracks<Det>;
using Proposal = FollowProposal<maxChainLayers<Det>>;
constexpr std::uint32_t kLayers = 8U;

const TrackingGeometry<Det>& trackingGeometry() { return toybarrel8::trackingGeometry<Det>(); }

/// A helix from the origin on every layer (`sensorHelixHits`).
std::vector<Hit> helixHits(double phi0, double slope, double ptGeV) { return toybarrel8::sensorHelixHits<Det>(phi0, slope, ptGeV); }

/// The track of \a fixture's rows on \a layers, innermost first, fitted.
Tracks fittedTrack(const Fixture& fixture, std::initializer_list<std::uint32_t> layers, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  std::vector<std::uint32_t> rows;
  for (const auto layer : layers) {
    rows.push_back(fixture.row(layer));
  }
  return toybarrel8::fittedRows(fixture, rows, pool);
}

IterationParameters<Det> followParameters()
{
  IterationSettings settings{.windows = test::toyWindows(), .vertexSource = VertexSource::kBeamLine};
  settings.follow = true;
  return iterationParameters<Det>(settings, VertexConstraint{}, noMaterial<Det>());
}

Proposal followTrack(const Fixture& fixture, const Tracks& tracks, const std::vector<std::uint8_t>& used, const IterationParameters<Det>& parameters)
{
  const auto widths = frameBounds(*fixture.frame).widthPS;
  std::vector<Proposal> proposals(tracks.size());
  const FollowStage<Det, false, false> stage{&parameters, fixture.frame.get(), &trackingGeometry(), Propagator{}, tracks.view(), used.data(), widths.data(), toybarrel8::toyCells<Det>().view(), proposals.data(), true, 0U};
  stage(0U);
  return proposals.front();
}

} // namespace

/// The follow takes an inactive layer's row with the iteration's cluster gate.
BOOST_AUTO_TEST_CASE(InactiveLayersUseTheIterationsClusterGate)
{
  static_assert(Detector<Det>::isInactiveLayer(3) && Detector<Det>::isInactiveLayer(7) && !Detector<Det>::isInactiveLayer(2));
  static_assert(Detector<detectors::ToyBarrel8>::inactiveLayers == 0U);
  auto hits = helixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  for (const std::uint32_t layer : {3U, 7U}) {
    hits[layer].point.z += 0.002F;
    hits[layer].loc1 += 0.002F;
  }
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, {0, 1, 2, 4, 5}, pool);
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  auto parameters = followParameters();

  const auto accepted = followTrack(fixture, tracks, used, parameters);
  BOOST_REQUIRE_EQUAL(static_cast<std::int32_t>(accepted.outwardCount), 2);
  BOOST_TEST(accepted.outward[1] == fixture.row(7));

  parameters.clusterChi2Max = 0.1F;
  const auto rejected = followTrack(fixture, tracks, used, parameters);
  BOOST_REQUIRE_EQUAL(static_cast<std::int32_t>(rejected.outwardCount), 1);
  BOOST_TEST(rejected.outward[0] == fixture.row(6));
}

/// An inactive layer is a layer a link passes over as any other: 2 -> 4
/// passes layer 3, as ToyBarrel8's 2 -> 4 does; whether it is a hole is the
/// iteration's mask's (Iteration.h, `holeLayers`), the truth's never.
BOOST_AUTO_TEST_CASE(AnInactiveLayerIsPassedAsAnyOther)
{
  BOOST_TEST(linkHoleLayers<Det>(2, 4) == (std::uint64_t{1} << 3U));
  BOOST_TEST(linkHoleLayers<detectors::ToyBarrel8>(2, 4) == (std::uint64_t{1} << 3U));
  BOOST_TEST(linkHoleLayers<Det>(1, 4) == ((std::uint64_t{1} << 2U) | (std::uint64_t{1} << 3U)));
}

/// A step over the inactive layer crosses its material: the follow's step on
/// the direct link 2 -> 4 holds what the steps 2 -> 3 and 3 -> 4 through it
/// hold, outward and inward, as ALICE 3's ML6 -> ML7 and ML6 -> iTOF -> ML7.
BOOST_AUTO_TEST_CASE(AStepOverTheInactiveLayerCrossesItsMaterial)
{
  static_cast<void>(trackingGeometry()); // the layout's envelopes
  std::array<double, kLayers> x2X0{};
  x2X0.fill(0.005);
  x2X0[3] = 0.02;
  const auto material = bandMaterial<Det>(x2X0);
  // A straight line from the beam line through the layers' nominal surfaces.
  constexpr double kPhi = 0.3;
  constexpr double kSlope = 0.1;
  const auto at = [](LayerID layer) {
    const double r = PlacedEnvelopes<Det>::get(layer).position;
    return std::array{static_cast<Scalar>(r * std::cos(kPhi)), static_cast<Scalar>(r * std::sin(kPhi)), static_cast<Scalar>(0.2 + (kSlope * r))};
  };
  const auto total = [&](LayerID from, LayerID to) {
    const auto step = material->step(from, to, at(from).data(), at(to).data());
    BOOST_TEST(step.found);
    return static_cast<double>(step.before + step.after);
  };
  const double direct = total(2, 4);
  const double through = total(2, 3) + total(3, 4);
  BOOST_TEST(direct == through, boost::test_tools::tolerance(1.e-2));
  BOOST_TEST(total(4, 2) == direct, boost::test_tools::tolerance(1.e-2));
  BOOST_TEST(total(4, 3) + total(3, 2) == through, boost::test_tools::tolerance(1.e-2));
  // The inactive layer's band is most of it.
  BOOST_TEST(direct > x2X0[3]);
}

/// Without their rows the inactive layers cost nothing: no hole on layer 7
/// with none allowed, and the track keeps layer 6's row.
BOOST_AUTO_TEST_CASE(WithoutTheirRowsTheInactiveLayersCostNothing)
{
  const auto hits = helixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, {0, 1, 2, 4, 5}, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(3)] = kExclusive;
  used[fixture.row(7)] = kExclusive;
  const auto proposal = followTrack(fixture, tracks, used, followParameters());
  BOOST_REQUIRE_EQUAL(static_cast<std::int32_t>(proposal.outwardCount), 1);
  BOOST_TEST(proposal.outward[0] == fixture.row(6));
}

/// The tail: where the outward walk ends before an inactive layer without
/// a hole too many -- here layer 6, whose row another track holds, the one
/// hole allowed -- a step from the walk's last state onto the inactive layers
/// it has no row on takes layer 7's row. With no hole allowed the hole ends
/// the walk and the tail too: past it the particle has most often ended.
BOOST_AUTO_TEST_CASE(TheTailReachesTheInactiveLayerPastTheWalksEnd)
{
  const auto hits = helixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, {0, 1, 2, 3, 4, 5}, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(6)] = kExclusive;
  auto parameters = followParameters();
  parameters.followHoles = 1U;
  const auto proposal = followTrack(fixture, tracks, used, parameters);
  BOOST_REQUIRE_EQUAL(static_cast<std::int32_t>(proposal.outwardCount), 1);
  BOOST_TEST(proposal.outward[0] == fixture.row(7));
  // A hole too many: no tail.
  BOOST_TEST(followTrack(fixture, tracks, used, followParameters()).outwardCount == 0U);
  // Taken too, the tail finds nothing.
  used[fixture.row(7)] = kExclusive;
  BOOST_TEST(followTrack(fixture, tracks, used, parameters).outwardCount == 0U);
}

/// Layer 6's hole (the one allowed) drops the row on layer 5. The tail can
/// take layer 7 whose time overlaps the retained rows but is disjoint from
/// layer 5's.
BOOST_AUTO_TEST_CASE(TheTailUsesTheTimeBoxBeforeTheUnconfirmedRow)
{
  const auto hits = helixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  const auto boxOf = [](const Hit& hit) {
    if (hit.point.layer == 5) {
      return TimeEstPS{.start = 4'000U, .width = 2'000U};
    }
    if (hit.point.layer == 7) {
      return TimeEstPS{.start = 10'000U, .width = 2'000U};
    }
    return test::toyTimeBox(hit.timeNS);
  };
  const Fixture fixture{hits, 20., test::toyGridParameters(), boxOf};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, {0, 1, 2, 3}, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(6)] = kExclusive;
  auto parameters = followParameters();
  parameters.followHoles = 1U;
  const auto proposal = followTrack(fixture, tracks, used, parameters);
  BOOST_REQUIRE_EQUAL(static_cast<std::int32_t>(proposal.outwardCount), 2);
  BOOST_TEST(proposal.outward[0] == fixture.row(4));
  BOOST_TEST(proposal.outward[1] == fixture.row(7));
}

/// The follow's passes (`Follow::run`): the track takes the outward rows,
/// the inactive layer 7's among them, in path order and owns them.
BOOST_AUTO_TEST_CASE(TheTrackHoldsItsOutwardRowsInPathOrderAndOwnsThem)
{
  const auto hits = helixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  auto tracks = fittedTrack(fixture, {0, 1, 2, 3, 4, 5}, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto parameters = followParameters();
  Follow<Det> follow;
  follow.setMemoryPool(pool);
  const HeldOccupancy<Det> occupancy{*fixture.frame, trackingGeometry()};
  const auto status = follow.run(SerialForEach{}, parameters, *fixture.frame, trackingGeometry(), Propagator{}, tracks, 0U, true, false, used, frameBounds(*fixture.frame).widthPS, toybarrel8::toyCells<Det>().view(), occupancy.view());
  BOOST_REQUIRE(status == StageStatus::kComplete);
  const auto view = tracks.view();
  BOOST_REQUIRE_EQUAL(static_cast<std::uint32_t>(view.count[0]), kLayers);
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    BOOST_TEST(view.clusters[0].index[layer] == fixture.row(layer));
    // The follow owns the rows it adds; the road's are the selection's.
    const bool added = layer == 6U || layer == 7U;
    BOOST_TEST(used[fixture.row(layer)] == (added ? kExclusive : kFree));
  }
}

/// A row put into a track counts to the outward end's added rows next to them
/// or among them, to the inward end's among them, within the road to neither.
BOOST_AUTO_TEST_CASE(ARowPutIntoATrackIsCountedToItsEnd)
{
  const auto hits = helixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  // Its place, and the counts then: two inward and one outward before it.
  for (const auto& [at, inward, outward] : {std::array{0U, 3U, 1U}, std::array{1U, 3U, 1U}, std::array{2U, 2U, 1U}, std::array{5U, 2U, 1U}, std::array{6U, 2U, 2U}, std::array{7U, 2U, 2U}}) {
    auto tracks = fittedTrack(fixture, {0, 1, 2, 3, 4, 5, 6, 7}, pool);
    const auto view = tracks.view();
    view.addedInward[0] = 2U;
    view.addedOutward[0] = 1U;
    countAddedRow(view, 0U, at);
    BOOST_TEST(view.addedInward[0] == inward);
    BOOST_TEST(view.addedOutward[0] == outward);
  }
}

/// The judge on the inactive layers' rows (ClusterJudge.h): the unlikely one is
/// taken out of the track and free, the other stays and is used; and so after
/// the last iteration, where a row outside the track's time box is refused
/// without the model.
BOOST_AUTO_TEST_CASE(TheJudgeRefusesAnUnlikelyInactiveRow)
{
  // Layer 3's cluster is unlikely.
  class Model final : public TrackSelectionModel
  {
   public:
    void score(std::vector<float>& inputs, std::span<float> scores) const final
    {
      for (std::uint32_t i = 0; i < scores.size(); ++i) {
        scores[i] = inputs[(i * kNClusterJudgeInputs<Det>)+kNFollowedTrackInputs<Det> + cluster_judge::kNClusterValues + 3U] > 0.5F ? 0.1F : 0.9F;
      }
      ++calls;
    }
    mutable std::uint32_t calls = 0U;
  };
  const auto hits = helixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  const auto parameters = followParameters();
  const auto pool = std::make_shared<BoundedMemoryResource>();
  ClusterJudge<Det> judge;
  judge.setMemoryPool(pool);
  const auto model = std::make_shared<const Model>();
  const ClusterJudgeModels models{.clusters = {}, .tracks = {}, .inactiveRows = {.model = model, .cut = 0.5F}};
  // Layer 7's row in time with the others, then not.
  for (const bool inTime : {true, false}) {
    const Fixture fixture{hits, 20., test::toyGridParameters(), [&](const Hit& hit) { return TimeEstPS{.start = hit.point.layer == 7 && !inTime ? 0U : 5'000U, .width = 4'000U}; }};
    const HeldOccupancy<Det> occupancy{*fixture.frame, trackingGeometry()};
    const auto widths = frameBounds(*fixture.frame).widthPS;
    const std::vector<std::uint8_t> free(fixture.frame->size(), kFree);
    std::vector<std::uint8_t> used(fixture.frame->size(), kExclusive);
    const cluster_judge::Judging<Det> in{.parameters = &parameters, .frame = fixture.frame.get(), .geometry = &trackingGeometry(), .propagator = Propagator{}, .used = used.data(), .allFree = free.data(), .maxCandidateWidthPS = widths.data(), .cells = toybarrel8::toyCells<Det>().view(), .occupancy = occupancy.view()};
    if (inTime) {
      auto tracks = fittedTrack(fixture, {0, 1, 2, 3, 4, 5, 6, 7}, pool);
      tracks.view().addedInward[0] = 4U;
      tracks.view().addedOutward[0] = 1U;
      const auto takeOut = [&](std::uint32_t layer) {
        const std::array<TrackRow, 1> taken{{{.track = 0U, .row = fixture.row(layer)}}};
        std::uint32_t out = 0U;
        BOOST_REQUIRE(judge.takeOut(SerialForEach{}, in, models, 0U, tracks, taken, used, out) == StageStatus::kComplete);
        return out;
      };
      BOOST_TEST(takeOut(7U) == 0U);
      BOOST_TEST(used[fixture.row(7)] == kExclusive);
      BOOST_TEST(takeOut(3U) == 1U);
      BOOST_TEST(used[fixture.row(3)] == kFree);
      BOOST_TEST(static_cast<std::uint32_t>(tracks.view().count[0]) == kLayers - 1U);
      BOOST_TEST(tracks.view().clusters[0].index[3] == fixture.row(4));
      BOOST_TEST(tracks.view().addedInward[0] == 3U);
      BOOST_TEST(tracks.view().addedOutward[0] == 1U);
      used[fixture.row(3)] = kExclusive;
    }
    const auto tracks = fittedTrack(fixture, {0, 1, 2}, pool);
    const std::array<TrackRow, 2> matched{{{.track = 0U, .row = fixture.row(3)}, {.track = 0U, .row = fixture.row(7)}}};
    BoundedVector<TrackRow> kept{pool.get()};
    const auto calls = model->calls;
    BOOST_REQUIRE(judge.refuse(SerialForEach{}, [&](std::uint32_t /*iteration*/) { return in; }, models, tracks, matched, used, kept) == StageStatus::kComplete);
    BOOST_TEST(model->calls - calls == (inTime ? 2U : 1U));
    BOOST_REQUIRE(kept.size() == (inTime ? 1U : 0U));
    if (inTime) {
      BOOST_TEST(kept.front().row == fixture.row(7));
    }
    BOOST_TEST(used[fixture.row(3)] == kFree);
    BOOST_TEST(used[fixture.row(7)] == (inTime ? kExclusive : kFree));
  }
}

/// The gate's cover (`certainCrossing`): a rectangle, |u| <= 2 and |v| <= 1,
/// is whole under two sensors that overlap, a sheared one among them; not
/// under two whose edges leave a gap between them, though each of its four
/// corners lies on one of them; nor under one that leaves a strip.
BOOST_AUTO_TEST_CASE(TheGateCoverSeesAGapBetweenItsCorners)
{
  // A sensor as its four half-planes a u + b v <= c.
  struct Edges {
    Scalar a[4];
    Scalar b[4];
    Scalar c[4];
  };
  const auto box = [](Scalar u0, Scalar u1, Scalar v0, Scalar v1) { return Edges{.a = {1.F, -1.F, 0.F, 0.F}, .b = {0.F, 0.F, 1.F, -1.F}, .c = {u1, -u0, v1, -v0}}; };
  const auto covered = [](std::initializer_list<Edges> sensors) {
    inactive::GateCover cover(2.F, 1.F);
    for (const auto& sensor : sensors) {
      cover.subtract(sensor.a, sensor.b, sensor.c);
    }
    BOOST_TEST(!cover.exceeded);
    return cover.count == 0U;
  };
  // Sheared: its edges along u + v / 2 = -0.2 and 3.
  const Edges sheared{.a = {1.F, -1.F, 0.F, 0.F}, .b = {0.5F, -0.5F, 1.F, -1.F}, .c = {3.F, 0.2F, 2.F, 2.F}};
  BOOST_TEST(covered({box(-3.F, 0.1F, -2.F, 2.F), box(-0.1F, 3.F, -2.F, 2.F)}));
  BOOST_TEST(covered({box(-3.F, 0.4F, -2.F, 2.F), sheared}));
  BOOST_TEST(!covered({box(-3.F, -0.1F, -2.F, 2.F), box(0.1F, 3.F, -2.F, 2.F)}));
  BOOST_TEST(!covered({box(-3.F, 0.F, -2.F, 2.F), sheared}));
  BOOST_TEST(!covered({box(-3.F, 3.F, -2.F, 0.9F)}));
}

} // namespace o2::gtrk

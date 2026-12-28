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

/// \file testLooperTag.cxx
/// \brief The looper tag (LooperTag.h) on ToyBarrel8: a 40 MeV pion from the
///        origin turns back at 13.3 cm, short of layer 6 at 14 cm, and
///        crosses layers 0-5 on the way out and again on the way back.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK looper tag
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Digest.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LooperTag.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Tracking/Tracker.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "BandMaterial.h"
#include "GridTestSupport.h"
#include "SerialReferences.h"
#include "ToyBarrel8Fixture.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk
{

namespace
{
using toybarrel8::Det;
using toybarrel8::Fixture;
using toybarrel8::Hit;
using Tracks = TrackRefit<Det>::Tracks;
using Rows = ClusterList<maxChainLayers<Det>>;
/// The layers below the turn: layer 6 sits at 14 cm.
constexpr std::uint32_t kCrossed = 6U;
constexpr double kPtGeV = 0.04;
constexpr double kSlope = 0.01;
constexpr double kPhi0 = 0.42;

/// A helix from the origin: its direction, dip slope and signed curvature [1/cm].
struct Helix {
  double phi0 = 0.;
  double slope = 0.;
  double curvature = 0.;

  void at(double arc, double (&position)[3]) const
  {
    const double direction = phi0 + (curvature * arc);
    position[0] = (std::sin(direction) - std::sin(phi0)) / curvature;
    position[1] = (std::cos(phi0) - std::cos(direction)) / curvature;
    position[2] = slope * arc;
  }

  /// The hit on \a layer where the helix crosses it on the way out, or with
  /// \a back on the way back, \a turns turns later: on the first sensor
  /// whose plane it meets inside the sensor's bounds, within a quarter of the
  /// arc between the two crossings (or the way out's) of where it crosses the
  /// layer's radius.
  [[nodiscard]] Hit hitOn(LayerID layer, bool back, std::uint32_t turns = 0U) const
  {
    const auto& geometry = toybarrel8::trackingGeometry();
    const double turn = kTwoPi<double> / std::abs(curvature);
    const double out = 2. * std::asin(0.5 * std::abs(curvature) * layerDistance<Det>(layer)) / std::abs(curvature);
    const double crossing = (turns * turn) + (back ? turn - out : out);
    const double reach = 0.25 * std::min(out, turn - (2. * out));
    for (SensorID sensor = firstSensorOfLayer<Det>(layer); sensor < firstSensorOfLayer<Det>(static_cast<LayerID>(layer + 1)); ++sensor) {
      const auto& surface = geometry.surface(sensor);
      const auto height = [&](double arc) {
        double position[3]{};
        at(arc, position);
        double local[3];
        surfaceToLocal(surface, position, local);
        return local[2];
      };
      double low = crossing - reach;
      double high = crossing + reach;
      if ((height(low) < 0.) == (height(high) < 0.)) {
        continue;
      }
      for (std::uint32_t i = 0; i < 100; ++i) {
        const double middle = 0.5 * (low + high);
        ((height(middle) < 0.) == (height(low) < 0.) ? low : high) = middle;
      }
      const double arc = 0.5 * (low + high);
      double position[3]{};
      at(arc, position);
      const Scalar global[3]{static_cast<Scalar>(position[0]), static_cast<Scalar>(position[1]), static_cast<Scalar>(position[2])};
      Scalar local[3]{};
      surfaceToLocal(surface, global, local);
      if (!surface.bounds.isInside(local[0], local[1])) {
        continue;
      }
      return {
        .point = {.layer = layer, .x = global[0], .y = global[1], .z = global[2], .r = static_cast<Scalar>(std::hypot(position[0], position[1])), .phi = static_cast<Scalar>(to02PiOf(std::atan2(position[1], position[0])))},
        .timeNS = test::kToyTrackTimeNS + (arc * std::hypot(1., slope) / static_cast<double>(constants::physics::LightSpeedCm2NS)),
        .surface = sensor,
        .loc0 = local[0],
        .loc1 = local[1],
      };
    }
    BOOST_FAIL("no sensor crossed");
    return {};
  }
};

/// The looper of the file's description, its charge's sign \a sign.
Helix looperHelix(double phi0, double slope, double sign) { return {.phi0 = phi0, .slope = slope, .curvature = sign / curvatureRadius(kPtGeV, 20.)}; }

/// \a helix's hits on layers \a first to 5 on the way out, or back, \a turns
/// turns later, appended to \a hits; their indices, innermost first.
std::vector<std::uint32_t> addPiece(std::vector<Hit>& hits, const Helix& helix, bool back, std::uint32_t turns = 0U, std::uint32_t first = 0U)
{
  std::vector<std::uint32_t> indices;
  for (std::uint32_t layer = first; layer < kCrossed; ++layer) {
    indices.push_back(static_cast<std::uint32_t>(hits.size()));
    hits.push_back(helix.hitOn(static_cast<LayerID>(layer), back, turns));
  }
  return indices;
}

IterationParameters<Det> tagParameters() { return iterationParameters<Det>(test::toyIteration(test::toyWindows()), VertexConstraint{}, noMaterial<Det>()); }

/// A track per list of \a fixture's hits, fitted as the iteration's refit
/// fits them (`refitRows`, without a kink), all of iteration 0.
Tracks fittedTracks(const Fixture& fixture, const IterationParameters<Det>& parameters, const std::vector<std::vector<std::uint32_t>>& lists, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  Tracks tracks;
  tracks.setMemoryResource(pool.get());
  tracks.resize(static_cast<std::uint32_t>(lists.size()));
  const auto view = tracks.view();
  for (std::uint32_t track = 0; track < tracks.size(); ++track) {
    Rows rows;
    std::ranges::fill(rows.index, Rows::kNoCluster);
    std::ranges::transform(lists[track], rows.index, [&](std::uint32_t hit) { return fixture.row(hit); });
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

/// The iteration's tag of \a tracks' last (the new track) against the ones
/// before it, the frame's \a vertices for the vertex test: the new tracks
/// it removes.
std::vector<std::uint32_t> removedByTag(const IterationParameters<Det>& parameters, const Tracks& tracks, std::span<const SeedingVertex> vertices, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  detail::TaskArena arena{1};
  LooperTag<Det> tag(arena);
  tag.setMemoryPool(pool);
  const auto status = tag.run(SerialForEach{}, 64U, parameters, toybarrel8::trackingGeometry(), Propagator{}, tracks, tracks.size() - 1U, vertices);
  BOOST_REQUIRE(status == StageStatus::kComplete);
  // The circles alone make the two pieces a candidate pair.
  BOOST_TEST(tag.lastPairs() == 1U);
  return {tag.removed().begin(), tag.removed().end()};
}

/// The collision at the origin, at the toys' track time.
constexpr std::array<SeedingVertex, 1> kVertex{{{.timePS = 0U, .widthPS = 40'000U, .z = 0.F, .varZ = 1.e-4F, .varTransverse = 1.e-6F}}};

/// body(i) for i below n, the highest first: the other order a device's
/// threads may take.
struct ReversedForEach {
  template <typename Body>
  void operator()(std::uint32_t count, const Body& body) const
  {
    for (std::uint32_t i = count; i > 0U; --i) {
      body(i - 1U);
    }
  }
};

/// What the tag decides for the iteration's new tracks, and the legs and
/// ghosts it writes (a ghost by its time box's start).
struct Decisions {
  std::vector<std::uint8_t> removed;
  std::vector<std::uint8_t> swap;
  std::vector<std::uint32_t> target;
  std::vector<std::uint32_t> legTrack;
  std::vector<std::uint32_t> legRow;
  std::vector<std::uint32_t> ghostTimePS;
  std::vector<std::uint32_t> ghostSurvivor;
  bool operator==(const Decisions&) const = default;
};

/// The tag's decisions from its edges on (\a sortedKeys, \a sortedEarly as
/// `EdgeKeys` and the sort leave them), through the element functors both
/// backends run, each in the order \a forEach takes the elements: the new
/// tracks those of \a tracks from \a earlier on, the pool's ghosts \a ghosts.
template <typename ForEach>
Decisions decideFromEdges(const ForEach& forEach, const Tracks& tracks, std::uint32_t earlier, const LooperTag<Det>::Ghosts& ghosts, std::span<const std::uint64_t> sortedKeys, std::span<const std::uint32_t> sortedEarly)
{
  const auto view = tracks.view();
  const auto ghostView = ghosts.view();
  using View = std::remove_const_t<decltype(view)>;
  using LooperPool = looper::Pool<View, std::remove_const_t<decltype(ghostView)>>;
  const LooperPool pool{.tracks = view, .ghosts = ghostView, .trackCount = tracks.size()};
  const auto poolSize = tracks.size() + ghosts.size();
  const auto fresh = tracks.size() - earlier;
  const auto edgeCount = static_cast<std::uint32_t>(sortedKeys.size());
  std::vector<std::uint32_t> previous(poolSize, kNoIndex);
  std::vector<std::uint8_t> hasChild(poolSize, 0U);
  forEach(edgeCount, looper::FirstOfLater{.keys = sortedKeys.data(), .early = sortedEarly.data(), .previous = previous.data(), .hasChild = hasChild.data()});
  std::vector<std::uint32_t> root(poolSize);
  std::vector<std::uint32_t> jump(poolSize);
  forEach(poolSize, looper::JumpStart{.previous = previous.data(), .root = root.data()});
  for (std::uint32_t reach = 1U; reach < poolSize; reach *= 2U) {
    forEach(poolSize, looper::Jump{.from = root.data(), .to = jump.data()});
    std::swap(root, jump);
  }
  std::vector<std::uint32_t> kept(poolSize);
  forEach(poolSize, looper::KeptStart<LooperPool>{.previous = previous.data(), .hasChild = hasChild.data(), .pool = pool, .earlier = earlier, .kept = kept.data()});
  forEach(poolSize, looper::KeptMin<LooperPool>{.previous = previous.data(), .root = root.data(), .pool = pool, .earlier = earlier, .kept = kept.data()});
  forEach(poolSize, looper::KeptRoot{.previous = previous.data(), .hasChild = hasChild.data(), .kept = kept.data()});
  std::vector<std::uint32_t> claim(earlier, kNoIndex);
  forEach(fresh, looper::SwapClaim{.previous = previous.data(), .kept = kept.data(), .earlier = earlier, .claim = claim.data()});
  Decisions decisions;
  decisions.removed.resize(fresh);
  decisions.swap.resize(fresh);
  decisions.target.resize(fresh);
  std::vector<std::uint32_t> legCount(fresh);
  forEach(fresh, looper::Decide<View>{.previous = previous.data(), .root = root.data(), .kept = kept.data(), .claim = claim.data(), .tracks = view, .earlier = earlier, .removed = decisions.removed.data(), .swap = decisions.swap.data(), .legCount = legCount.data(), .target = decisions.target.data()});
  std::vector<std::uint32_t> legOffsets(fresh + 1U, 0U);
  std::vector<std::uint32_t> listed;
  for (std::uint32_t at = 0; at < fresh; ++at) {
    legOffsets[at + 1U] = legOffsets[at] + legCount[at];
    if (decisions.removed[at] != 0U) {
      listed.push_back(at);
    }
  }
  BoundedColumns<looper::LegColumns::template RecordT> legs;
  LooperTag<Det>::Ghosts newGhosts;
  legs.resize(legOffsets[fresh]);
  newGhosts.resize(static_cast<std::uint32_t>(listed.size()));
  forEach(static_cast<std::uint32_t>(listed.size()), looper::WriteAbsorbed<View, decltype(legs.view()), decltype(newGhosts.view())>{.tracks = view, .earlier = earlier, .listed = listed.data(), .swap = decisions.swap.data(), .target = decisions.target.data(), .legOffsets = legOffsets.data(), .legs = legs.view(), .ghosts = newGhosts.view()});
  const auto written = std::as_const(legs).view();
  decisions.legTrack.assign(written.track, written.track + legs.size());
  decisions.legRow.assign(written.row, written.row + legs.size());
  const auto made = std::as_const(newGhosts).view();
  decisions.ghostTimePS.assign(made.timePS, made.timePS + newGhosts.size());
  decisions.ghostSurvivor.assign(made.survivor, made.survivor + newGhosts.size());
  return decisions;
}

} // namespace

/// The way back, found as a track of its own -- fitted outward, its charge
/// and direction wrong -- carries through the turn onto the way out and is
/// absorbed. Its beam-line crossing lies a turn's pitch (4 mm) from the
/// vertex the way out comes from: the vertex test does not part them.
BOOST_AUTO_TEST_CASE(TheWayBackOfALooperIsAbsorbed)
{
  const auto helix = looperHelix(kPhi0, kSlope, 1.);
  std::vector<Hit> hits;
  const auto out = addPiece(hits, helix, false);
  const auto back = addPiece(hits, helix, true);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto parameters = tagParameters();
  const auto tracks = fittedTracks(fixture, parameters, {out, back}, pool);

  const auto removed = removedByTag(parameters, tracks, kVertex, pool);
  BOOST_REQUIRE_EQUAL(removed.size(), 1U);
  BOOST_TEST(removed[0] == 0U);
}

/// Two primaries of one collision, back to back with opposite charges, lie
/// on one circle through the vertex, as a looper's two pieces do: with the
/// vertex both pass, they are two particles and neither is absorbed; without
/// it the new one is.
BOOST_AUTO_TEST_CASE(TwoPrimariesOnOneCircleThroughTheirVertexStayApart)
{
  std::vector<Hit> hits;
  const auto first = addPiece(hits, looperHelix(kPhi0, kSlope, 1.), false);
  const auto second = addPiece(hits, looperHelix(kPhi0 + kPi<double>, -kSlope, -1.), false);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto parameters = tagParameters();
  const auto tracks = fittedTracks(fixture, parameters, {first, second}, pool);

  BOOST_TEST(removedByTag(parameters, tracks, kVertex, pool).empty());
  const auto removed = removedByTag(parameters, tracks, {}, pool);
  BOOST_REQUIRE_EQUAL(removed.size(), 1U);
  BOOST_TEST(removed[0] == 0U);
}

/// A slot's track and its ghost are separate pieces of the pool, so two
/// trees can be kept in one earlier slot: here slot 1 (S), whose earlier
/// piece G is a ghost, with the new first pieces A (track 2, its edge to S)
/// and B (track 3, its edge to G) and no edge between them. One of them
/// takes the slot -- the lower index, A -- and the other is absorbed into it
/// like a later piece: S's old rows and B's own become legs, once each, and
/// ghosts of S's and B's states survive in slot 1. The decisions do not
/// depend on the order the elements are taken in, as on a device.
BOOST_AUTO_TEST_CASE(TwoTreesKeptInOneSlotSwapOnce)
{
  // Tracks: 0 an earlier one apart, 1 = S (earlier), 2 = A and 3 = B (new); ghost 4 = G.
  constexpr std::uint32_t kEarlier = 2U;
  const std::vector<std::vector<std::uint32_t>> rows{{10U, 11U, 12U}, {20U, 21U, 22U}, {30U, 31U, 32U, 33U}, {40U, 41U, 42U}};
  const std::vector<std::uint32_t> timesPS{50U, 100U, 200U, 300U};
  Tracks tracks;
  tracks.resize(static_cast<std::uint32_t>(rows.size()));
  const auto view = tracks.view();
  for (std::uint32_t track = 0; track < tracks.size(); ++track) {
    std::ranges::fill(view.clusters[track].index, Rows::kNoCluster);
    std::ranges::copy(rows[track], view.clusters[track].index);
    view.count[track] = static_cast<std::uint8_t>(rows[track].size());
    view.timePS[track] = timesPS[track];
    view.widthPS[track] = 10U;
  }
  LooperTag<Det>::Ghosts ghosts;
  ghosts.resize(1U);
  const auto ghostView = ghosts.view();
  ghostView.timePS[0] = 150U;
  ghostView.widthPS[0] = 10U;
  ghostView.survivor[0] = 1U;
  // The edges sorted by key (later piece, then score): S after A, G after B.
  const std::vector<std::uint64_t> keys{(std::uint64_t{1U} << 32U) | orderedBits(1.F), (std::uint64_t{4U} << 32U) | orderedBits(2.F)};
  const std::vector<std::uint32_t> early{2U, 3U};

  const auto decisions = decideFromEdges(SerialForEach{}, tracks, kEarlier, ghosts, keys, early);
  BOOST_TEST((decisions.removed == std::vector<std::uint8_t>{1U, 1U}));
  BOOST_TEST((decisions.swap == std::vector<std::uint8_t>{1U, 0U}));
  BOOST_TEST((decisions.target == std::vector<std::uint32_t>{1U, 1U}));
  BOOST_TEST((decisions.legTrack == std::vector<std::uint32_t>(6U, 1U)));
  BOOST_TEST((decisions.legRow == std::vector<std::uint32_t>{20U, 21U, 22U, 40U, 41U, 42U}));
  BOOST_TEST((decisions.ghostTimePS == std::vector<std::uint32_t>{100U, 300U}));
  BOOST_TEST((decisions.ghostSurvivor == std::vector<std::uint32_t>{1U, 1U}));
  BOOST_TEST((decideFromEdges(ReversedForEach{}, tracks, kEarlier, ghosts, keys, early) == decisions));
}

/// A looper's way out and way back, six clusters each, are the first
/// iteration's, the next turn's way out, one cluster short, the second's: the
/// way back is absorbed before the checkpoint, and the last piece after it, as
/// the way back's continuation. The run resumed from the checkpoint is the
/// whole run, the absorbed pieces' rows included.
BOOST_AUTO_TEST_CASE(ARunResumedAfterAnAbsorptionIsTheWholeRun)
{
  const auto helix = looperHelix(kPhi0, 0.0005, 1.);
  // Momentum orders the pieces: the last one's is the lowest, by far more than
  // a float's rounding and less than the fit's error. On one helix rounding
  // would order them, and a last piece put first takes the slot instead.
  auto later = helix;
  later.curvature *= 1.0001;
  std::vector<Hit> hits;
  addPiece(hits, helix, false);
  addPiece(hits, helix, true);
  addPiece(hits, later, false, 1U, 1U);
  const Fixture fixture{hits};
  auto windows = test::toyWindows();
  windows.minPtGeV = 0.5 * kPtGeV;
  const std::vector<IterationSettings> settings{test::toyIteration(windows, 6), test::toyIteration(windows, 5)};
  const auto makeTracker = [&] {
    auto tracker = std::make_unique<Tracker<Det>>(settings, Fixture::kBeamConstraint, noMaterial<Det>(), std::make_shared<BoundedMemoryResource>(), 2U, 1);
    tracker->setTrackModel(toybarrel8::trackingGeometry(), Propagator{});
    return tracker;
  };
  // A plan is its tracker's: each plans its own.
  const auto planOf = [&](const Tracker<Det>& tracker) { return tracker.planTimeframe(*fixture.frame, frameBounds(*fixture.frame), {}, 3); };

  auto whole = makeTracker();
  const auto expected = whole->run(*fixture.frame, planOf(*whole));
  BOOST_REQUIRE(expected.status == StageStatus::kComplete);
  BOOST_REQUIRE_EQUAL(expected.iterations.size(), 2U);
  BOOST_TEST(expected.iterations[0].tracksAbsorbed == 1U);
  BOOST_TEST(expected.iterations[1].tracksAbsorbed == 1U);
  BOOST_TEST(expected.store->size() == 1U);

  auto first = makeTracker();
  const auto part = first->run(*fixture.frame, planOf(*first), 1U);
  BOOST_REQUIRE(part.status == StageStatus::kComplete);
  auto resumed = makeTracker();
  const auto result = resumed->resume(*fixture.frame, planOf(*resumed), first->checkpoint(part));
  BOOST_REQUIRE(result.status == StageStatus::kComplete);
  BOOST_TEST(result.store->size() == expected.store->size());
  BOOST_TEST(trackingDigest(result, resumed->used()) == trackingDigest(expected, whole->used()));
}

} // namespace o2::gtrk

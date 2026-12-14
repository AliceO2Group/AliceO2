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

/// \file testTrackletContinuations.cxx
/// \brief The tracklets kept for the paths of an iteration's minClusters: the
///        links' ends against every path of links, the merged windows against
///        the windows one by one, and the tracker's tracklets against those of
///        all pairs that lie on a chain of windows between a link that may
///        start a path and one that may end one.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK TrackletContinuations
#include "GenericTracking/Tracking/TrackletContinuations.h"
#include "GenericTracking/Tracking/TrackletSort.h"
#include "GenericTracking/Tracking/TrackletStage.h"

#include "SerialReferences.h"
#include "ToyBarrel4Disc8.h"
#include "ToyBarrel8Fixture.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <vector>

namespace o2::gtrk
{
namespace
{

using namespace toybarrel8;

/// The links that start and end a path of links with at least minClusters
/// layers and an allowed last layer, every path walked.
template <DetectorLayout Layout>
void checkLinkEnds(const IterationParameters<Layout>& parameters)
{
  constexpr auto kLinks = IterationParameters<Layout>::kLinkCount;
  std::array<bool, kLinks> starts{};
  std::array<bool, kLinks> ends{};
  std::vector<std::uint32_t> path;
  const auto walk = [&](const auto& self, LayerID layer) -> void { // NOLINT(misc-no-recursion)
    if (!path.empty() && path.size() + 1U >= parameters.minClusters && roadMayEnd(parameters.roadEndLayers, layer)) {
      starts[path.front()] = true;
      ends[path.back()] = true;
    }
    for (auto out = parameters.outLinkOffsets[layer]; out < parameters.outLinkOffsets[layer + 1U]; ++out) {
      path.push_back(parameters.outLinkIndices[out]);
      self(self, parameters.linkTargets[path.back()]);
      path.pop_back();
    }
  };
  for (std::uint32_t layer = 0U; layer < IterationParameters<Layout>::kLayerCount; ++layer) {
    walk(walk, static_cast<LayerID>(layer));
  }
  const auto result = linkPathEnds(parameters);
  bool open = true;
  for (std::uint32_t layer = 0U; layer < IterationParameters<Layout>::kLayerCount; ++layer) {
    std::uint32_t slots = 0U;
    for (auto out = parameters.outLinkOffsets[layer]; out < parameters.outLinkOffsets[layer + 1U]; ++out) {
      const auto link = parameters.outLinkIndices[out];
      BOOST_TEST(result.mayStart[link] == starts[link]);
      BOOST_TEST(result.mayEnd[link] == ends[link]);
      open = open && starts[link] && ends[link];
      if (!starts[link]) {
        BOOST_TEST(result.slot[link] == slots);
        ++slots;
      }
    }
    BOOST_TEST(result.slots[layer] == slots);
  }
  BOOST_TEST(result.open == open);
}

/// The slicing fixture's tracks among unrelated hits: tracklets that go
/// nowhere, some of them for a few layers.
std::vector<Hit> hitsWithNoise()
{
  auto hits = sliceHits();
  boost::random::mt19937 random{4711U};
  const boost::random::uniform_real_distribution<double> phi{0., kTwoPi<double>};
  const boost::random::uniform_real_distribution<double> slope{-0.1, 0.1};
  const boost::random::uniform_real_distribution<double> pt{0.8, 4.};
  const boost::random::uniform_real_distribution<double> time{0., kSliceDurationNS};
  for (std::uint32_t noise = 0U; noise < 400U; ++noise) {
    const double phi0 = phi(random);
    const double dip = slope(random);
    const double momentum = pt(random);
    const double at = time(random);
    const std::uint32_t first = random() % kLayers;
    const auto last = std::min(first + (random() % 4U), kLayers - 1U);
    for (std::uint32_t layer = first; layer <= last; ++layer) {
      hits.push_back({.point = helixAt(phi0, dip, momentum, static_cast<LayerID>(layer)), .timeNS = at});
    }
  }
  return hits;
}

} // namespace

/// A layout with links past a layer whose layers are not in depth order.
BOOST_AUTO_TEST_CASE(TheLinksEndsMatchEveryPathOfLinks)
{
  for (const std::int32_t minClusters : {3, 4, 5, 6, 7}) {
    for (const std::uint64_t roadEndLayers : {std::uint64_t{0U}, std::uint64_t{1U} << 3U, (std::uint64_t{1U} << 6U) | (std::uint64_t{1U} << 10U)}) {
      for (const bool skips : {false, true}) {
        auto settings = test::toyIteration(windowParameters(), minClusters);
        settings.roadEndLayers = roadEndLayers;
        settings.skipLinks = skips;
        BOOST_TEST_CONTEXT(minClusters << " clusters, end layers " << roadEndLayers << ", skips " << skips) { checkLinkEnds(iterationParameters<detectors::ToyBarrel4Disc8>(settings, Fixture::kBeamConstraint, noMaterial<detectors::ToyBarrel4Disc8>())); }
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(MergedWindowsHoldWhatOneOfThemHolds)
{
  constexpr std::uint32_t kKeys = 5U;
  constexpr LayerID kLayer = 1U;
  constexpr Scalar kInfinity = std::numeric_limits<Scalar>::infinity();
  constexpr Scalar kSmallestNormal = std::numeric_limits<Scalar>::min();
  // Few values, so that windows touch, share edges and end at a tested dip.
  constexpr std::array<Scalar, 11> kEdges{-kInfinity, -1.F, -0.5F, -0.25F, -kSmallestNormal, -0.F, 0.F, kSmallestNormal, 0.25F, 0.5F, 1.F};
  boost::random::mt19937 random{47U};
  TrackletContinuations continuations;
  continuations.setMemoryPool(freshPool());
  for (std::uint32_t round = 0U; round < 200U; ++round) {
    std::array<std::vector<DipWindow>, kKeys> windows;
    continuations.beginWindows(2U, 2U);
    for (std::uint32_t at = 0U; at < round % 20U; ++at) {
      const std::uint32_t key = random() % kKeys;
      // Some with their edges reversed: they hold nothing.
      const DipWindow window{.low = kEdges[random() % kEdges.size()], .high = kEdges[random() % kEdges.size()]};
      windows[key].push_back(window);
      continuations.add(at % 2U, kLayer, key, window);
    }
    continuations.merge(kLayer, kKeys, SerialForEach{});
    for (std::uint32_t key = 0U; key < kKeys; ++key) {
      for (const Scalar dip : {-2.F, -1.F, -0.75F, -0.5F, -0.3F, -0.25F, -0.1F, -kSmallestNormal, 0.F, kSmallestNormal, 0.1F, 0.25F, 0.4F, 0.5F, 1.F, 2.F}) {
        const bool held = std::ranges::any_of(windows[key], [&](const DipWindow& window) { return window.low <= dip && dip <= window.high; });
        BOOST_TEST(continuations.covers(kLayer, key, dip) == held);
      }
    }
    continuations.release(kLayer);
  }
}

BOOST_AUTO_TEST_CASE(TheTrackerKeepsTheTrackletsOnAChainOfWindows)
{
  const Fixture fixture{hitsWithNoise(), kSliceDurationNS};
  const Frame::TimeSlice slice{*fixture.frame, fixture.geometry.allBlocks(), 0};
  const auto& scattering = noMaterial<Det>();
  for (const std::int32_t minClusters : {4, 6, 8}) {
    const auto settings = test::toyIteration(windowParameters(), minClusters);
    const auto parameters = iterationParameters<Det>(settings, Fixture::kBeamConstraint, scattering);
    const auto ends = linkPathEnds(parameters);
    const auto sources = TimeFrameScratch<Det>::makeSources(slice.halo);
    const auto targetBounds = boundsOver(*fixture.frame, std::span<const MeasurementRange, HaloBounds<Det>::kLayerCount>{slice.halo}).target;
    const auto maxCandidateWidthPS = boundsOver(*fixture.frame, std::span<const MeasurementRange, HaloBounds<Det>::kLayerCount>{slice.halo}).widthPS;

    // Every tracklet of the stage, each source's sorted.
    const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
    const auto vertexWindows = vertexWindowParameters<Det>(parameters, settings.windows, {});
    const auto beamLine = seedingVertex(Fixture::kBeamConstraint);
    const TrackletStage<Det> stage{parameters, sources, *fixture.frame, slice.haloBlocks, beamLine, {}, maxCandidateWidthPS, vertexWindows, used.data()};
    TrackletOutput all;
    all.setMemoryPool(freshPool());
    all.prepare(sources.size());
    BOOST_REQUIRE(runSerial(all, stage) == StageStatus::kComplete);
    sortTrackletSegments(all);

    // The pairs the triplet stage would take as candidates, then the tracklets
    // a chain of them joins to a link that may start a path and to one that
    // may end one.
    const auto made = all.view();
    const auto points = fixture.frame->measurements();
    std::vector<std::vector<std::uint32_t>> next(all.size());
    for (std::uint32_t first = 0U; first < all.size(); ++first) {
      const auto firstPoint = pairPointAt(points, made.source[first]);
      const auto middle = pairPointAt(points, made.target[first]);
      std::uint32_t middlePhi = 0U;
      Scalar middleSecond = 0.F;
      const auto material = tripletWindowMaterial(parameters, made.link[first], firstPoint, middle, middlePhi, middleSecond);
      const auto terms = tripletWindowTerms(parameters, material, middlePhi, middleSecond, firstPoint, middle);
      for (std::uint32_t second = 0U; second < all.size(); ++second) {
        if (made.source[second] == made.target[first]) {
          const auto window = tripletWindowEdges(parameters, terms, made.link[second], made.lambda[first], targetBounds.data());
          if (window.low <= made.lambda[second] && made.lambda[second] <= window.high) {
            next[first].push_back(second);
          }
        }
      }
    }
    std::vector<bool> begun(all.size());
    std::vector<bool> ended(all.size());
    for (std::uint32_t at = 0U; at < all.size(); ++at) {
      begun[at] = ends.mayStart[made.link[at]];
      ended[at] = ends.mayEnd[made.link[at]];
    }
    for (std::uint32_t step = 0U; step < kLayers; ++step) {
      for (std::uint32_t first = 0U; first < all.size(); ++first) {
        for (const auto second : next[first]) {
          begun[second] = begun[second] || begun[first];
          ended[first] = ended[first] || ended[second];
        }
      }
    }
    // The kept tracklets' rows in the stage's output.
    std::vector<std::uint32_t> expected;
    for (std::uint32_t at = 0U; at < all.size(); ++at) {
      if (begun[at] && ended[at]) {
        expected.push_back(at);
      }
    }
    BOOST_TEST(expected.size() > 0U);
    BOOST_TEST(expected.size() < all.size());

    for (const std::int32_t threads : {1, 4}) {
      for (const std::uint32_t chunk : {1U, 64U}) {
        Controller tracker{settings, Fixture::kBeamConstraint, scattering, freshPool(), chunk, threads};
        BOOST_REQUIRE(tracker.beginTimeframe(*fixture.frame) == StageStatus::kComplete);
        const auto result = test::runSlice(tracker, 0U, *fixture.frame, slice, {});
        BOOST_REQUIRE(result.status == StageStatus::kComplete);
        const auto kept = result.tracklets->view();
        BOOST_TEST_CONTEXT(minClusters << " clusters, " << threads << " threads, chunks of " << chunk)
        {
          BOOST_REQUIRE(result.tracklets->size() == expected.size());
          bool same = true;
          for (std::uint32_t at = 0U; at < expected.size(); ++at) {
            same = same && kept.source[at] == made.source[expected[at]] && kept.target[at] == made.target[expected[at]] && kept.link[at] == made.link[expected[at]] && exactlyEqual(kept.lambda[at], made.lambda[expected[at]]);
          }
          BOOST_TEST(same);
        }
      }
    }
    BOOST_TEST_MESSAGE(minClusters << " clusters: " << expected.size() << " of " << all.size() << " tracklets kept");
  }
}

} // namespace o2::gtrk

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

/// \file ToyBarrel8Fixture.h
/// \brief Timeframes of helices on the deep ToyBarrel8, for the tests of the
///        neighbour stage, the level sweep, the roads, the follow, the
///        iterations and the seeding-vertex pass; the sensors, the hits on
///        them and the fixture for any toy of ToyBarrel8's layers (as
///        testInactiveLayers.cxx's).

#ifndef GTRK_TEST_TOYBARREL8FIXTURE_H_
#define GTRK_TEST_TOYBARREL8FIXTURE_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Tracking/CpuBackend.h"
#include "GenericTracking/Tracking/MeasurementGridBuilder.h"
#include "GenericTracking/Tracking/Tracker.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "BandMaterial.h"
#include "GridTestSupport.h"
#include "ToyBarrel8.h"
#include "UniformMaterial.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace o2::gtrk
{
extern template class Tracker<detectors::ToyBarrel8>; // ToyBarrel8Tracker.cxx
} // namespace o2::gtrk

namespace o2::gtrk::toybarrel8
{

using Det = detectors::ToyBarrel8;
using Frame = TimeFrame<Det>;
using TrackletOutput = StageOutput<TrackletT>;
using Triplets = StageOutput<TripletT>;
using Controller = Tracker<Det>;
constexpr std::uint32_t kLayers = 8U;
/// The helices of the fixtures by index: direction, dip slope and pT.
constexpr std::uint32_t kHelixTracks = 5U;

using InputPoint = test::FramePoint;

inline SearchWindowParams windowParameters() { return test::toyWindows(); }

inline IterationSettings iterationSettings() { return test::toyIteration(windowParameters()); }

/// Where a track from the origin with direction \a phi0, dip slope \a slope
/// and \a ptGeV crosses \a layer.
inline InputPoint helixAt(double phi0, double slope, double ptGeV, LayerID layer) { return test::toyHelixAt<Det>(phi0, slope, ptGeV, layer); }

inline InputPoint helixPoint(std::uint32_t track, LayerID layer)
{
  constexpr std::array<double, kHelixTracks> kPhi{{0.10, 1.35, 3.05, 4.75, 5.80}};
  constexpr std::array<double, kHelixTracks> kSlope{{0.04, -0.05, 0.03, -0.02, 0.01}};
  constexpr std::array<double, kHelixTracks> kPt{{1.2, 1.8, 3.0, 1.4, 2.0}};
  return helixAt(kPhi[track], kSlope[track], kPt[track], layer);
}

/// One measurement of a fixture; its index in the list is its cluster index.
struct Hit {
  InputPoint point;
  double timeNS = 10.;
  /// The sensor and local position, for hits made by sensorHelixHits; the
  /// other fixtures leave them unset, as the stages before the fit read only
  /// the global position.
  SensorID surface = kInvalidSensorID;
  Scalar loc0 = 0.F;
  Scalar loc1 = 0.F;
};

/// The sensors of \a Toy, built once, with the link material without any
/// (`noMaterial`): the iterations' and the device tracker's.
template <DetectorLayout Toy = Det>
const TrackingGeometry<Toy>& trackingGeometry()
{
  static const auto detector = toyGeometry<Toy>();
  static const auto tracking = [] {
    auto geometry = std::make_unique<TrackingGeometry<Toy>>(detector);
    geometry->material() = noMaterial<Toy>();
    return geometry;
  }();
  return *tracking;
}

/// A helix from the origin: its direction, dip slope and signed curvature [1/cm].
struct OriginHelix {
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
};

/// \a helix's hit on the first sensor of \a layer whose plane it meets
/// inside the sensor's bounds between the arcs \a begin and \a end; nothing if
/// it meets none. The global position and the local one are the same point,
/// and the time is the flight time from the origin at \a startNS, at the speed
/// of light.
template <DetectorLayout Toy = Det>
std::optional<Hit> hitBetween(const OriginHelix& helix, LayerID layer, double begin, double end, double startNS)
{
  const auto& tracking = trackingGeometry<Toy>();
  for (SensorID sensor = firstSensorOfLayer<Toy>(layer); sensor < firstSensorOfLayer<Toy>(static_cast<LayerID>(layer + 1)); ++sensor) {
    const auto& surface = tracking.surface(sensor);
    const auto height = [&](double arc) {
      double position[3]{};
      helix.at(arc, position);
      double local[3];
      surfaceToLocal(surface, position, local);
      return local[2];
    };
    double low = begin;
    double high = end;
    if ((height(low) < 0.) == (height(high) < 0.)) {
      continue;
    }
    for (std::int32_t i = 0; i < 100; ++i) {
      const double middle = 0.5 * (low + high);
      ((height(middle) < 0.) == (height(low) < 0.) ? low : high) = middle;
    }
    const double arc = 0.5 * (low + high);
    double position[3]{};
    helix.at(arc, position);
    const Scalar global[3]{static_cast<Scalar>(position[0]), static_cast<Scalar>(position[1]), static_cast<Scalar>(position[2])};
    Scalar local[3]{};
    surfaceToLocal(surface, global, local);
    if (!surface.bounds.isInside(local[0], local[1])) {
      continue;
    }
    return Hit{
      .point =
        {
          .layer = layer,
          .x = global[0],
          .y = global[1],
          .z = global[2],
          .r = static_cast<Scalar>(std::hypot(position[0], position[1])),
          .phi = static_cast<Scalar>(to02PiOf(std::atan2(position[1], position[0]))),
        },
      .timeNS = startNS + (arc * std::hypot(1., helix.slope) / static_cast<double>(constants::physics::LightSpeedCm2NS)),
      .surface = sensor,
      .loc0 = local[0],
      .loc1 = local[1],
    };
  }
  return std::nullopt;
}

/// The hits of a helix from the origin on the sensors it crosses
/// (`hitBetween`), one per layer, near where it crosses the layer's radius.
template <DetectorLayout Toy = Det>
std::vector<Hit> sensorHelixHits(double phi0, double slope, double ptGeV, double startNS = 10.)
{
  const OriginHelix helix{.phi0 = phi0, .slope = slope, .curvature = 1. / curvatureRadius(ptGeV, 20.)};
  std::vector<Hit> hits;
  for (std::uint32_t layer = 0; layer < static_cast<std::uint32_t>(Detector<Toy>::nLayers); ++layer) {
    const auto id = static_cast<LayerID>(layer);
    const double crossing = 2. * std::asin(0.5 * helix.curvature * layerDistance<Toy>(id)) / helix.curvature;
    if (const auto hit = hitBetween<Toy>(helix, id, 0.8 * crossing, 1.3 * crossing, startNS)) {
      hits.push_back(*hit);
    }
  }
  return hits;
}

/// \a point moved along z and r-phi [cm].
inline InputPoint moved(InputPoint point, double dz, double dRPhi)
{
  const double phi = static_cast<double>(point.phi) + (dRPhi / static_cast<double>(point.r));
  point.x = static_cast<Scalar>(static_cast<double>(point.r) * std::cos(phi));
  point.y = static_cast<Scalar>(static_cast<double>(point.r) * std::sin(phi));
  point.phi = static_cast<Scalar>(phi);
  point.z += static_cast<Scalar>(dz);
  return point;
}

/// One timeframe of hits on \a Toy, a measurement each: its cluster index
/// its hit's.
template <DetectorLayout Toy>
struct FixtureOf : test::FrameFixture<Toy> {
  static constexpr VertexConstraint kBeamConstraint{.z = 0., .sigmaZ = 0.02, .sigmaTransverse = 0.001};

  explicit FixtureOf(const std::vector<Hit>& hits, double durationNS = 20.)
    : FixtureOf(hits, durationNS, test::toyGridParameters(), [](const Hit& hit) { return test::toyTimeBox(hit.timeNS); })
  {
  }

  /// With the grid's \a params and each hit's box from \a boxOf.
  template <typename BoxOf>
  FixtureOf(const std::vector<Hit>& hits, double durationNS, const GridParams& params, const BoxOf& boxOf)
    : test::FrameFixture<Toy>(
        test::cappedGrid<Toy>(durationNS, params, windowParameters(), kBeamConstraint, 16, 8), static_cast<std::uint32_t>(hits.size()), [&](std::uint32_t i) { return hits[i].point; }, [&](std::uint32_t i) { return boxOf(hits[i]); }, test::variedVariances,
        [&](MeasurementStore& columns, std::uint32_t i, std::uint32_t row) {
          columns.surface[row] = hits[i].surface;
          columns.loc0[row] = hits[i].loc0;
          columns.loc1[row] = hits[i].loc1;
          columns.varLoc0[row] = columns.varRPhi[row];
          columns.varLoc1[row] = columns.varZ[row];
        })
  {
  }

  [[nodiscard]] static constexpr std::uint32_t logicalIndex(std::uint32_t track, std::uint32_t layer) { return test::logicalIndex(static_cast<std::uint32_t>(Detector<Toy>::nLayers), track, layer); }
};

using Fixture = FixtureOf<Det>;

/// The parameters of `iterationSettings` with the fixture's beam constraint,
/// without material.
inline IterationParameters<Det> defaultParameters()
{
  return iterationParameters<Det>(iterationSettings(), Fixture::kBeamConstraint, noMaterial<Det>());
}

/// The triplet whose measurements are the rows \a a, \a b, \a c.
inline std::uint32_t findTriplet(const TrackletOutput& tracklets, const Triplets& triplets, std::uint32_t a, std::uint32_t b, std::uint32_t c)
{
  const auto trackletView = tracklets.view();
  const auto view = triplets.view();
  for (std::uint32_t index = 0; index < triplets.size(); ++index) {
    const auto first = view.first[index];
    const auto second = view.second[index];
    if (trackletView.source[first] == a && trackletView.target[first] == b && trackletView.target[second] == c) {
      return index;
    }
  }
  return triplets.size();
}

namespace levels
{

/// The level fixture's cluster indices: track 0 through all eight layers,
/// a second hit next to it on layer 3, track 1 without its layer-3 hit, and
/// track 2 with hits on layers 5-7 only.
constexpr std::uint32_t kSecondOnLayer3 = 8U;
constexpr std::array<std::uint32_t, kLayers> kTrack1{{9U, 10U, 11U, 0U, 12U, 13U, 14U, 15U}}; // [3] unused: no hit
constexpr std::array<std::uint32_t, 3> kTrack2{{16U, 17U, 18U}};

inline std::vector<Hit> levelHits()
{
  std::vector<Hit> hits;
  hits.reserve(kTrack2.back() + 1U);
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    hits.push_back({.point = helixPoint(0U, static_cast<LayerID>(layer))});
  }
  hits.push_back({.point = moved(helixPoint(0U, 3), 0.0005, 0.)});
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    if (layer != 3U) {
      hits.push_back({.point = helixPoint(1U, static_cast<LayerID>(layer))});
    }
  }
  for (std::uint32_t layer = 5; layer < kLayers; ++layer) {
    hits.push_back({.point = helixPoint(2U, static_cast<LayerID>(layer))});
  }
  return hits;
}

} // namespace levels

/// The slicing fixture: tracks through all eight layers, spread over the
/// timeframe. Every other track's timestamps step one clock period after
/// layers 2 and 5 -- each pair, triplet and `a-d` span stays within the time
/// cut, and the chain crosses several 20 ns blocks. Every third track has a
/// second hit on layer 3, so some triplets have two predecessors.
constexpr double kSliceDurationNS = 1100.;
constexpr std::uint32_t kSliceTracks = 12U;

inline std::vector<Hit> sliceHits()
{
  constexpr std::array<double, kLayers> kSteps{{0., 0., 0., 25., 25., 25., 50., 50.}};
  std::vector<Hit> hits;
  for (std::uint32_t track = 0; track < kSliceTracks; ++track) {
    const double phi0 = std::fmod(0.3 + (0.9 * static_cast<double>(track)), kTwoPi<double>);
    const double slope = (track % 2U == 0U ? 0.03 : -0.02) + (0.002 * static_cast<double>(track));
    const double pt = 1.2 + (0.3 * static_cast<double>(track % 4U));
    const double start = 37. + (83. * static_cast<double>(track));
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
      const double step = track % 2U == 0U ? kSteps[layer] : 0.;
      hits.push_back({.point = helixAt(phi0, slope, pt, static_cast<LayerID>(layer)), .timeNS = start + step});
    }
    if (track % 3U == 0U) {
      const double step = track % 2U == 0U ? kSteps[3] : 0.;
      hits.push_back({.point = moved(helixAt(phi0, slope, pt, 3), 0.0005, 0.), .timeNS = start + step});
    }
  }
  return hits;
}

/// The iterations' event: twelve tracks on the sensors over 1.1 us, the even
/// ones stiff, 2 to 3 GeV, the odd ones soft, 0.4 to 0.7 GeV. The first of
/// `iterations`, down to 1 GeV, takes the stiff ones, the second, down to 0.3
/// GeV, works around their rows.
namespace iterated
{

constexpr std::uint32_t kTracks = 12U;
constexpr double kDurationNS = 1100.;

constexpr bool stiff(std::uint32_t track) { return track % 2U == 0U; }
constexpr double startNSOf(std::uint32_t track) { return 37. + (83. * static_cast<double>(track)); }

/// The hits of track \a track from the origin at \a startNS, the first
/// track's direction \a phi0.
inline std::vector<Hit> trackHits(std::uint32_t track, double startNS, double phi0 = 0.3)
{
  const auto k = static_cast<double>(track);
  const double pt = stiff(track) ? 2. + (0.2 * static_cast<double>(track % 5U)) : 0.4 + (0.06 * static_cast<double>(track % 5U));
  return sensorHelixHits(std::fmod(phi0 + (0.9 * k), kTwoPi<double>), 0.03 * std::cos(1.3 * k), pt, startNS);
}

inline std::vector<IterationSettings> iterations(VertexSource source = VertexSource::kBeamLine)
{
  auto first = iterationSettings();
  first.vertexSource = source;
  auto second = first;
  second.windows.minPtGeV = 0.3;
  return {first, second};
}

/// One vertex per track, at its start time on the beam axis: a point box.
inline std::vector<SeedingVertex> trackVertices()
{
  std::vector<SeedingVertex> vertices;
  vertices.reserve(kTracks);
  for (std::uint32_t track = 0; track < kTracks; ++track) {
    const std::uint32_t timePS = 37'000U + (83'000U * track);
    vertices.push_back({.timePS = timePS, .widthPS = 0U, .z = 0.F, .varZ = 4.e-4F, .varTransverse = 1.e-6F});
  }
  return vertices;
}

} // namespace iterated

/// The seeding-vertex pass's event: two collisions of eight tracks each, 500
/// ns apart, every track 0.5 to 2.6 GeV from the origin.
namespace collisions
{

constexpr std::uint32_t kCollisions = 2U;
constexpr std::uint32_t kTracksPerCollision = 8U;
constexpr std::uint32_t kTracks = kCollisions * kTracksPerCollision;
constexpr std::array<double, kCollisions> kStartNS{37., 537.};
constexpr double kDurationNS = 600.;

inline std::vector<Hit> hits()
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
inline IterationSettings passSettings()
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

} // namespace collisions

/// A track as the tests compare it: its iteration, its rows and its chi2's
/// bits.
struct Found {
  std::uint8_t iteration = 0U;
  std::vector<std::uint32_t> rows;
  std::uint32_t chi2 = 0U;
  bool operator==(const Found&) const = default;
};

inline std::vector<Found> found(const Controller::TimeframeResult& result)
{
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

} // namespace o2::gtrk::toybarrel8

#endif // GTRK_TEST_TOYBARREL8FIXTURE_H_

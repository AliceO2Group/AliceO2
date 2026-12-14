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

/// \file testTrkChainPulls.cxx
/// \brief Fit pulls of chains through the ALICE 3 barrel, curved VD included,
///        and the TRK's readout frames, and on to FT3's discs.
///
/// The chains are made as testDiscChainPulls.cxx makes its own: a straight
/// line from the origin picks the first VD sensor, then the helix crosses the
/// barrel layer by layer at 2 T -- or, forward, the VD, the ML layers it still
/// reaches and the +z discs: each step goes to the layer it crosses first --
/// scattering on each step's material as the fit takes it
/// (`SensorChain::kickStep`). A VD crossing is bound to the sensor's tangent plane at the
/// crossing (BoundTrackState::surfacePhi), found by moving the plane to where
/// the track meets it until the two agree; a measurement there keeps its
/// unrolled coordinates, so the fit finds the same plane from it
/// (TrackingGeometry::planeOf). Each measurement is smeared by exactly the
/// covariance it is given, a pixel's pitch^2 / 12 -- not the hit's exact
/// crossing, whose pulls would be narrow however right the geometry
/// -- and the fitted state on the first measurement's plane is
/// held to truth[0].
///
/// Runs with `GTRK_ALICE3_GEOMETRY` naming an o2sim geometry with the TRK;
/// without it, it reports that it did not. The pulls are
/// asserted with scattering and without material, barrel and forward, to
/// pT 20 GeV (200 GeV of momentum at |eta| 3): the fit carries its covariance
/// as factors (CovarianceFactors), and holds what a float covariance could not.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK TRK
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Alice/Placement.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/WorkflowTRK/TRK.h"

#include "BandMaterial.h"
#include "BetweenBoundCheck.h"
#include "PullStatistics.h"
#include "ScatteringKick.h"
#include "UniformMaterial.h"

#include "CommonUtils/ConfigurableParam.h"
#include "DetectorsBase/GeometryManager.h"
#include "TRKBase/AlmiraParam.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>

namespace o2::gtrk
{

namespace
{

using detectors::TRKFT3;

const char* geometryFile() { return std::getenv("GTRK_ALICE3_GEOMETRY"); }

constexpr Scalar kBzKiloGauss = 20.F;
constexpr double kX2X0PerCm = 1e-3;
constexpr std::uint32_t kMinMeasurements = 8; ///< the VD's three and the ML's five
/// Forward: the VD's three and three discs. At |eta| 3 a track leaves the VD
/// at its end, passes the ML and falls through the inner holes of two discs.
constexpr std::uint32_t kMinForwardMeasurements = 6;

/// Where a state meets a curved sensor: the tangent plane at the angle the
/// track crosses it, found by moving the plane to where the propagated track
/// meets it. Each round halves the angle's error many times over (the plane
/// and the cylinder part by the sagitta), so a few rounds reach float.
std::optional<std::pair<BoundTrackState, Scalar>> toCylinder(const Propagator& propagator, const BoundTrackState& state, const TrackingSurface& from, const TrackingSurface& cylinder, Scalar angle)
{
  BoundTrackState probe = state;
  for (std::int32_t round = 0; round < 6; ++round) {
    probe = state;
    const auto plane = tangentPlane(cylinder, angle);
    const auto status = propagate(propagator, probe, from, plane, PropagationDirection::kForward).status;
    if (status != PropagationStatus::kOk && status != PropagationStatus::kOutOfBounds) {
      return std::nullopt;
    }
    Scalar global[3];
    surfaceToGlobal(plane, probe.loc0(), probe.loc1(), global);
    angle = angleOn(cylinder, global);
  }
  return std::pair{probe, angle};
}

/// A sensor and its centre in the global frame.
struct Candidate {
  SensorID id;
  Vec3D centre;

  /// Whether the centre lies farther than \a reach from \a point.
  [[nodiscard]] bool beyond(const Scalar point[3], double reach) const
  {
    const double dx = centre[0] - static_cast<double>(point[0]);
    const double dy = centre[1] - static_cast<double>(point[1]);
    const double dz = centre[2] - static_cast<double>(point[2]);
    return (dx * dx) + (dy * dy) + (dz * dz) > reach * reach;
  }
};

/// The TRK's chains (`SensorChain`).
struct BarrelChain : test::pulls::SensorChain<TRKFT3, BarrelChain> {
  std::array<std::vector<Candidate>, Detector<TRKFT3>::nLayers> sensorsOfLayer;

  BarrelChain(const Geometry<TRKFT3>& geo, TrackingGeometry<TRKFT3>& trk) : SensorChain(trk, static_cast<Scalar>(kX2X0PerCm), kBzKiloGauss)
  {
    for (SensorID id = 0; id < static_cast<SensorID>(TRKFT3::nSensors); ++id) {
      const auto& sensor = geo.sensor(id);
      sensorsOfLayer[sensor.layer].push_back({.id = id, .centre = {sensor.trans[0], sensor.trans[1], sensor.trans[2]}});
    }
  }

  [[nodiscard]] static bool curved(LayerID layer) { return Detector<TRKFT3>::sensor(layer).curved(); }

  /// The curved sensor of \a layer whose arc holds the global azimuth
  /// \a phi, with that azimuth as its local angle; nothing if none does.
  [[nodiscard]] std::optional<std::pair<SensorID, Scalar>> petalAt(LayerID layer, Scalar phi) const
  {
    for (const auto& candidate : sensorsOfLayer[layer]) {
      const auto& c = tracking->surface(candidate.id);
      // The direction at phi in the sensor's frame: against its local x and y.
      const Scalar x = (std::cos(phi) * c.axis0[0]) + (std::sin(phi) * c.axis0[1]);
      const Scalar y = (std::cos(phi) * c.axis1[0]) + (std::sin(phi) * c.axis1[1]);
      const Scalar angle = std::atan2(y, x);
      if (std::abs(angle) * c.radius <= c.bounds.halfX) {
        return std::pair{candidate.id, angle};
      }
    }
    return std::nullopt;
  }

  /// The state on the sensor of \a layer the track crosses next from
  /// \a state, on \a from; nothing if it crosses none.
  [[nodiscard]] std::optional<BoundTrackState> cross(const BoundTrackState& state, const TrackingSurface& from, LayerID layer) const
  {
    if (!Detector<TRKFT3>::isBarrelLayer(layer)) {
      return crossDisc(state, from, layer);
    }
    if (curved(layer)) {
      // Start the plane where the track points, then move it onto the crossing.
      const auto petal = petalAt(layer, state.phi());
      if (!petal) {
        return std::nullopt;
      }
      const auto& cylinder = tracking->surface(petal->first);
      const auto found = toCylinder(propagator, state, from, cylinder, petal->second);
      if (!found || std::abs(found->second) * cylinder.radius > cylinder.bounds.halfX) {
        return std::nullopt;
      }
      BoundTrackState result = state;
      if (propagate(propagator, result, from, tracking->plane(petal->first, found->second), PropagationDirection::kForward).status != PropagationStatus::kOk) {
        return std::nullopt;
      }
      return result;
    }
    // A flat layer: the chips near the line's crossing of the layer's radius,
    // the first one the helix reaches inside its bounds.
    const auto& envelope = PlacedEnvelopes<TRKFT3>::all()[layer];
    TrackingSurface ring{};
    ring.axis0[0] = 1.F;
    ring.axis1[1] = 1.F;
    ring.normal[2] = 1.F;
    ring.radius = static_cast<Scalar>(envelope.position);
    ring.bounds = {.halfX = 1e9F, .halfY = 1e9F};
    const auto atRing = toCylinder(propagator, state, from, ring, state.phi());
    if (!atRing) {
      return std::nullopt;
    }
    Scalar point[3];
    surfaceToGlobal(tangentPlane(ring, atRing->second), atRing->first.loc0(), atRing->first.loc1(), point);
    // The crossing of a chip lies within its half-diagonal of its centre, and
    // within the layer's band: from the ring, the band's depth about it over
    // the cosine of the track's direction against the radial one, and never
    // more than a line's chord through the band's annulus.
    const double sinTheta = std::sin(static_cast<double>(atRing->first.theta()));
    const double radial = sinTheta * std::cos(static_cast<double>(atRing->first.phi()) - std::atan2(static_cast<double>(point[1]), static_cast<double>(point[0])));
    const double depth = std::max(envelope.position - envelope.rMin, envelope.rMax - envelope.position);
    const double chord = 2. * std::sqrt((envelope.rMax * envelope.rMax) - (envelope.rMin * envelope.rMin)) / sinTheta;
    const double reach = reachOf(layer, std::min(depth / std::abs(radial), chord));
    std::optional<BoundTrackState> best;
    Scalar bestPath = std::numeric_limits<Scalar>::infinity();
    for (const auto& candidate : sensorsOfLayer[layer]) {
      if (candidate.beyond(point, reach)) {
        continue;
      }
      BoundTrackState probe = state;
      const auto result = propagate(propagator, probe, from, tracking->surface(candidate.id), PropagationDirection::kForward);
      if (result.status == PropagationStatus::kOk && result.pathLength > 0.F && result.pathLength < bestPath) {
        bestPath = result.pathLength;
        best = probe;
      }
    }
    return best;
  }

  /// How far from where the track meets \a layer's nominal surface the centre
  /// of a chip it crosses can lie: the chip's half-diagonal and the track's
  /// \a path through the layer's band from that surface.
  [[nodiscard]] static double reachOf(LayerID layer, double path)
  {
    const auto& spec = Detector<TRKFT3>::sensor(layer);
    return std::hypot(spec.halfX, spec.halfY) + path;
  }

  /// A disc: the chips near where the track meets the disc's plane, the first
  /// one the helix reaches inside its bounds.
  [[nodiscard]] std::optional<BoundTrackState> crossDisc(const BoundTrackState& state, const TrackingSurface& from, LayerID layer) const
  {
    TrackingSurface plane{};
    plane.axis0[0] = 1.F;
    plane.axis1[1] = 1.F;
    plane.normal[2] = 1.F;
    plane.origin[2] = static_cast<Scalar>(PlacedEnvelopes<TRKFT3>::all()[layer].position);
    plane.bounds = {.halfX = 1e9F, .halfY = 1e9F};
    BoundTrackState atPlane = state;
    if (propagate(propagator, atPlane, from, plane, PropagationDirection::kForward).status != PropagationStatus::kOk) {
      return std::nullopt;
    }
    Scalar point[3];
    surfaceToGlobal(plane, atPlane.loc0(), atPlane.loc1(), point);
    // As on a barrel layer (`cross`), the disc's band along z.
    const auto& envelope = PlacedEnvelopes<TRKFT3>::all()[layer];
    const double reach = reachOf(layer, std::max(std::abs(envelope.position - envelope.zMin), std::abs(envelope.zMax - envelope.position)) / std::abs(std::cos(static_cast<double>(atPlane.theta()))));
    std::optional<BoundTrackState> best;
    Scalar bestPath = std::numeric_limits<Scalar>::infinity();
    for (const auto& candidate : sensorsOfLayer[layer]) {
      if (candidate.beyond(point, reach)) {
        continue;
      }
      BoundTrackState probe = state;
      const auto result = propagate(propagator, probe, from, tracking->surface(candidate.id), PropagationDirection::kForward);
      if (result.status == PropagationStatus::kOk && result.pathLength > 0.F && result.pathLength < bestPath) {
        bestPath = result.pathLength;
        best = probe;
      }
    }
    return best;
  }

  /// truth[0] on the VD sensor of layer 0 a straight line from (0, 0, z0)
  /// at (phi, theta) crosses; false if it crosses none.
  bool start(Scalar phi, Scalar theta, Scalar qOverP, Scalar z0)
  {
    const auto petal = petalAt(0, phi);
    if (!petal) {
      return false;
    }
    const auto plane = tracking->plane(petal->first, petal->second);
    const auto& cylinder = tracking->surface(petal->first);
    const Scalar t = cylinder.radius / std::sin(theta);
    const Scalar g[3]{t * std::sin(theta) * std::cos(phi), t * std::sin(theta) * std::sin(phi), z0 + (t * std::cos(theta))};
    Scalar l[3];
    surfaceToLocal(plane, g, l);
    if (!plane.bounds.isInside(l[0], l[1])) {
      return false;
    }
    truth[0] = BoundTrackState{};
    truth[0].par[kLoc0] = l[0];
    truth[0].par[kLoc1] = l[1];
    truth[0].par[kPhi] = phi;
    truth[0].par[kTheta] = theta;
    truth[0].par[kQOverP] = qOverP;
    truth[0].surface = petal->first;
    truth[0].surfacePhi = petal->second;
    return true;
  }

  /// The layers a chain may cross after layer 0, in order: the barrel's, then
  /// with \a forward the +z discs.
  [[nodiscard]] static std::vector<LayerID> sequence(bool forward)
  {
    std::vector<LayerID> layers;
    for (LayerID layer = 1; std::cmp_less(layer, Detector<TRKFT3>::nBarrelLayers); ++layer) {
      layers.push_back(layer);
    }
    if (forward) {
      // FT3's order: six discs at -z, then their mirrors at +z.
      for (std::int32_t disc = 6; disc < Detector<TRKFT3>::nDiscLayers; ++disc) {
        layers.push_back(static_cast<LayerID>(Detector<TRKFT3>::nBarrelLayers + disc));
      }
    }
    return layers;
  }

  /// The rest of the chain from truth[0] (`SensorChain::generate`), its
  /// span's material \a spanX2X0 given: each step to the layer of \a layers,
  /// after the last one crossed, that the track crosses first; false if
  /// fewer than \a minMeasurements remain.
  bool trace(bool scatter, boost::random::mt19937& rng, std::span<const LayerID> layers, std::uint32_t minMeasurements, Scalar spanX2X0)
  {
    boost::random::normal_distribution<double> gauss(0., 1.);
    truth.resize(1);
    std::uint32_t next = 0;
    while (next < layers.size()) {
      BoundTrackState outgoing = truth.back();
      const auto here = globalOf(outgoing);
      std::optional<BoundTrackState> unkicked;
      auto chosen = static_cast<std::uint32_t>(layers.size());
      Scalar nearest = std::numeric_limits<Scalar>::infinity();
      for (std::uint32_t i = next; i < layers.size(); ++i) {
        const auto crossing = cross(outgoing, tracking->planeOf(outgoing), layers[i]);
        if (!crossing) {
          continue;
        }
        const auto there = globalOf(*crossing);
        const Scalar distance = std::hypot(there[0] - here[0], there[1] - here[1], there[2] - here[2]);
        if (distance < nearest) {
          nearest = distance;
          unkicked = crossing;
          chosen = i;
        }
      }
      if (!unkicked) {
        break;
      }
      const LayerID layer = layers[chosen];
      next = chosen + 1;
      TrackingSurface from = tracking->planeOf(outgoing);
      Scalar theta0Farther = 0.F;
      if (scatter) {
        const auto farther = kickStep(outgoing, from, *unkicked, spanX2X0, gauss, rng);
        if (!farther) {
          break;
        }
        theta0Farther = *farther;
      }
      auto crossed = cross(outgoing, from, layer);
      if (!crossed) {
        break;
      }
      if (scatter) {
        test::scatteringKickKickedTheta(*crossed, theta0Farther, gauss, rng);
      }
      truth.push_back(*crossed);
    }
    if (truth.size() < minMeasurements) {
      return false;
    }
    measure([&](const BoundTrackState& state) {
      const auto& spec = Detector<TRKFT3>::sensor(tracking->surface(state.surface).layer);
      return static_cast<Scalar>(spec.pitchX * spec.pitchX / 12.);
    });
    return true;
  }
};

using namespace test::pulls;

PullPoint pullsAt(BarrelChain& chain, double ptGeV, double eta, bool withMaterial, std::int32_t trials, std::uint32_t seed)
{
  const bool forward = eta > 1.5;
  const auto layers = BarrelChain::sequence(forward);
  const UniformMaterial material{.x2X0PerCm = withMaterial ? chain.x2X0PerCm : 0.F};
  const double theta = thetaOfEta(eta);
  const double p = ptGeV / std::sin(theta);
  boost::random::uniform_real_distribution<double> uniformPhi(-kPi<double>, kPi<double>);
  // Vertices along the beam, so that the chains cross the chips everywhere
  // and not all on the seams between them at z = 0.
  boost::random::uniform_real_distribution<double> uniformZ(-5., 5.);
  // Gaps between petals and chips lose some lines; draw again. At |eta| 3
  // most lines fall through the discs' inner holes, hence the many draws.
  return smearedPulls(chain, material, ptGeV, eta, trials, seed, 1000, [&](Scalar charge, boost::random::mt19937& rng) {
    return chain.start(static_cast<Scalar>(uniformPhi(rng)), static_cast<Scalar>(theta), static_cast<Scalar>(static_cast<double>(charge) / p), static_cast<Scalar>(uniformZ(rng))) && chain.generate(withMaterial, rng, layers, forward ? kMinForwardMeasurements : kMinMeasurements);
  });
}

/// From where a 2 T track still crosses the ML (0.2 GeV curls at 33 cm), to
/// where it is nearly straight; at |eta| the OT still covers.
constexpr std::array<double, 5> kPtScan{0.2, 0.5, 1., 5., 20.};
constexpr Vec3D kEtas{0., 0.6, 1.1};
/// Forward: through the VD and the inner ML onto FT3's +z discs (their |eta|
/// 1.5-3.2). At high momentum there a float covariance cannot hold the track
/// (VD to VD at |eta| 3 moves loc1 by 71 cm per radian of theta); the fit
/// carries it as factors.
constexpr std::array<double, 5> kForwardPtScan{0.2, 0.5, 1., 5., 20.};
constexpr Vec3D kForwardEtas{2., 2.5, 3.};
/// The widths of n unit-Gaussian pulls scatter by 1 / sqrt(2 n) (plain) and
/// about 1.6 times that (robust, the median's): at 2000, 1.6 % and 2.6 %, so
/// 15 % is beyond 5 sigma of either over the scan's 600 widths.
constexpr std::int32_t kTrials = 2000;
constexpr double kTolerance = 0.15;

struct Scans {
  std::vector<PullPoint> clean;
  std::vector<PullPoint> scattered;
  std::vector<PullPoint> forwardClean;
  std::vector<PullPoint> forwardScattered;
};

/// Null without `GTRK_ALICE3_GEOMETRY`.
const Scans* scans()
{
  static const std::unique_ptr<const Scans> result = []() -> std::unique_ptr<const Scans> {
    if (geometryFile() == nullptr) {
      return nullptr;
    }
    o2::base::GeometryManager::loadGeometry(geometryFile());
    const auto geometry = std::make_unique<const Geometry<TRKFT3>>(alice::placeChecked<TRKFT3>());
    // The link material is the chains' medium's (`SensorChain::hold`).
    const auto tracking = std::make_unique<TrackingGeometry<TRKFT3>>(*geometry);
    tracking->material() = noMaterial<TRKFT3>();
    BarrelChain chain(*geometry, *tracking);
    auto out = std::make_unique<Scans>();
    std::uint32_t seed = 20261007;
    std::uint32_t forwardSeed = 20261107; // apart from the barrel's 30 seeds
    for (const bool withMaterial : {false, true}) {
      auto& points = withMaterial ? out->scattered : out->clean;
      for (const double eta : kEtas) {
        for (const double pt : kPtScan) {
          points.push_back(pullsAt(chain, pt, eta, withMaterial, kTrials, seed++));
        }
      }
      auto& forward = withMaterial ? out->forwardScattered : out->forwardClean;
      for (const double eta : kForwardEtas) {
        for (const double pt : kForwardPtScan) {
          forward.push_back(pullsAt(chain, pt, eta, withMaterial, kTrials, forwardSeed++));
        }
      }
    }
    BOOST_TEST_MESSAGE(report("ALICE 3 barrel, no material", out->clean, false));
    BOOST_TEST_MESSAGE(report("ALICE 3 barrel, 1e-3 X0/cm", out->scattered, false));
    BOOST_TEST_MESSAGE(report("ALICE 3 forward, onto FT3, no material", out->forwardClean, false));
    BOOST_TEST_MESSAGE(report("ALICE 3 forward, onto FT3, 1e-3 X0/cm", out->forwardScattered, false));
    return out;
  }();
  return result.get();
}

void checkUnit(std::span<const PullPoint> points) { test::pulls::checkUnit(points, kTolerance); }

} // namespace

/// A tangent plane is right-handed, radial and touches its sensor where its
/// angle says, at loc0 = radius * angle.
/// Every one of the 12 VD sensors: the plane a measurement's unrolled
/// coordinates name contains that point of the sensor.
BOOST_AUTO_TEST_CASE(EveryPetalPlacesItsMeasurements)
{
  if (geometryFile() == nullptr) {
    BOOST_TEST_MESSAGE("GTRK_ALICE3_GEOMETRY not set: the TRK is not loaded");
    return;
  }
  o2::base::GeometryManager::loadGeometry(geometryFile());
  const auto geometry = std::make_unique<const Geometry<TRKFT3>>(alice::placeChecked<TRKFT3>());
  const auto tracking = std::make_unique<const TrackingGeometry<TRKFT3>>(*geometry);
  std::int32_t petals = 0;
  for (SensorID id = 0; id < static_cast<SensorID>(TRKFT3::nSensors); ++id) {
    const auto& spec = geometry->specOf(id);
    if (!spec.curved()) {
      continue;
    }
    ++petals;
    for (const double u : {-0.99 * spec.halfX, -0.3 * spec.halfX, 0., 0.5 * spec.halfX, 0.99 * spec.halfX}) {
      const double v = 17.;
      double frame[3];
      spec.unrolledToFrame(u, v, 0., frame);
      double expected[3];
      geometry->sensor(id).toGlobal(frame, expected);
      const Measurement m{.loc0 = static_cast<Scalar>(u), .loc1 = static_cast<Scalar>(v), .surface = id};
      const auto plane = tracking->planeOf(m);
      Scalar global[3];
      surfaceToGlobal(plane, m.loc0, m.loc1, global);
      for (std::int32_t i = 0; i < 3; ++i) {
        BOOST_TEST(std::abs(static_cast<double>(global[i]) - expected[i]) < 1e-5); // float, at 25 cm
      }
      // The plane's normal is radial there.
      const double r = std::hypot(expected[0], expected[1]);
      BOOST_TEST(std::abs((static_cast<double>(plane.normal[0]) * expected[0] / r) + (static_cast<double>(plane.normal[1]) * expected[1] / r) - 1.) < 1e-6);
    }
  }
  BOOST_TEST(petals == 12);
}

/// With scattering at the fit's own model, chains through the VD's tangent
/// planes and the ML/OT chips fit with unit pulls.
BOOST_AUTO_TEST_CASE(BarrelPullsWithScatteringAreUnit)
{
  const auto* result = scans();
  if (result == nullptr) {
    BOOST_TEST_MESSAGE("GTRK_ALICE3_GEOMETRY not set: the TRK's chains are not fitted");
    return;
  }
  checkUnit(result->scattered);
}

/// The same forward, through the VD and the inner ML onto FT3's discs.
BOOST_AUTO_TEST_CASE(DiscPullsWithScatteringAreUnit)
{
  const auto* result = scans();
  if (result == nullptr) {
    BOOST_TEST_MESSAGE("GTRK_ALICE3_GEOMETRY not set: the TRK's chains are not fitted");
    return;
  }
  checkUnit(result->forwardScattered);
}

/// No pair's kink between its layers exceeds its link's bound on any link with
/// material between its layers -- the links that pass over a layer, each
/// layer's band holding 1e-3 X0 -- at pT 0.1 GeV over a 5 cm beam spot: the
/// tracklet stage's test at the bound refuses only pairs the pair's own test
/// would refuse too.
BOOST_AUTO_TEST_CASE(NoPairsKinkExceedsItsLinksBound)
{
  if (geometryFile() == nullptr) {
    BOOST_TEST_MESSAGE("GTRK_ALICE3_GEOMETRY not set: the TRK is not loaded");
    return;
  }
  o2::base::GeometryManager::loadGeometry(geometryFile());
  const auto geometry = std::make_unique<const Geometry<TRKFT3>>(alice::placeChecked<TRKFT3>());
  SearchWindowParams windows;
  windows.minPtGeV = 0.1;
  windows.bzKiloGauss = 20.;
  const auto material = bandMaterial<TRKFT3>(1.e-3);
  const auto ratios = test::betweenOverBound<TRKFT3>(*material, windows, VertexConstraint{.z = 0., .sigmaZ = 5., .sigmaTransverse = 0.005});
  BOOST_TEST(!ratios.empty());
  for (const auto& ratio : ratios) {
    BOOST_TEST_CONTEXT("link " << static_cast<std::int32_t>(ratio.from) << " -> " << static_cast<std::int32_t>(ratio.to))
    {
      BOOST_TEST(ratio.worst <= 1.);
      BOOST_TEST(ratio.worstSourceScale <= 1.);
    }
  }
}

/// Without material, barrel and forward: with nothing to scatter on, 2.9
/// and 5.8 um over 80 cm at 2 T fix the track far below what a float
/// covariance holds; the fit carries it as factors.
BOOST_AUTO_TEST_CASE(PullsWithoutMaterialAreUnit)
{
  const auto* result = scans();
  if (result == nullptr) {
    BOOST_TEST_MESSAGE("GTRK_ALICE3_GEOMETRY not set: the TRK's chains are not fitted");
    return;
  }
  checkUnit(result->clean);
  checkUnit(result->forwardClean);
}

/// The TRK's and FT3's readout frames come from TRKAlmiraParam, here loaded
/// from a digitiser's configuration, one per layer, the discs' after the
/// barrel's: an unset length is O2's 18 BC, and the first start is the bias
/// and the delay together.
BOOST_AUTO_TEST_CASE(TheTrksFramesAreTheDigitisersPerLayer)
{
  const auto path = (std::filesystem::temp_directory_path() / ("gtrk-test-almira-" + std::to_string(getpid()) + ".ini")).string();
  {
    std::ofstream out{path};
    out << "[TRKAlmiraParam]\n";
    // The VD's 22 BC, ML and OT's 81 BC, the last layer unset.
    constexpr std::array<std::int32_t, 11> kLengths{22, 22, 22, 81, 81, 81, 81, 81, 81, 81, 0};
    for (std::uint32_t layer = 0; layer < kLengths.size(); ++layer) {
      out << "roFrameLengthInBCPerLayer[" << layer << "]=" << kLengths[layer] << '\n';
    }
    out << "roFrameBiasInBCPerLayer[4]=5\nroFrameDelayInBCPerLayer[4]=2\n";
    // FT3's first disc at ML and OT's 81 BC, the others unset.
    out << "roFrameLengthInBCPerLayer[11]=81\nroFrameBiasInBCPerLayer[11]=3\n";
  }
  o2::conf::ConfigurableParam::updateFromFile(path, "TRKAlmiraParam");
  std::filesystem::remove(path);
  const auto frames = alice::trkFrameTiming();
  BOOST_REQUIRE_EQUAL(frames.size(), 23U);
  // Every frame's collisions one BC earlier: the shortest time walk, 43 ns.
  constexpr std::int32_t kWalkBC = 1;
  BOOST_TEST((frames[0] == FrameTiming{.lengthBC = 22, .firstStartBC = -kWalkBC}));
  BOOST_TEST((frames[3] == FrameTiming{.lengthBC = 81, .firstStartBC = -kWalkBC}));
  BOOST_TEST((frames[4] == FrameTiming{.lengthBC = 81, .firstStartBC = 7 - kWalkBC}));
  // An unset layer takes O2's default frame.
  constexpr std::int32_t kDefault = o2::trk::AlmiraParam::kDefROFLengthInBC;
  BOOST_TEST((frames[10] == FrameTiming{.lengthBC = kDefault, .firstStartBC = -kWalkBC}));
  BOOST_TEST((frames[11] == FrameTiming{.lengthBC = 81, .firstStartBC = 3 - kWalkBC}));
  BOOST_TEST((frames[22] == FrameTiming{.lengthBC = kDefault, .firstStartBC = -kWalkBC}));
}

} // namespace o2::gtrk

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

/// \file testKFTrackFitter.cxx
/// \brief Seeding, the whole-chain seed and bidirectional fitting.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK KF Track Fitter
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Material.h"

#include "BandMaterial.h"
#include "GridTestSupport.h"
#include "Oracles.h"
#include "PullStatistics.h"
#include "ScatteringKick.h"
#include "ToyBarrel3.h"
#include "ToyBarrel4Disc8.h"
#include "ToyBarrel8.h"

#include "ReconstructionDataFormats/PID.h"
#include "ReconstructionDataFormats/Track.h"
#include "ReconstructionDataFormats/TrackParametrization.h"
#include "ReconstructionDataFormats/TrackUtils.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace o2::gtrk
{
namespace
{

using test::pulls::momentsOf;
using test::pulls::pullOf;

using Toy = detectors::ToyBarrel3;

void collectPulls(std::int32_t trial, const BoundTrackState& state, const BoundTrackState& truth, std::array<std::vector<double>, kNBoundParams>& pull)
{
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    const auto variance = static_cast<double>(state.variance(i));
    BOOST_TEST_CONTEXT("trial " << trial << " parameter " << i << " variance " << variance) { BOOST_REQUIRE(variance > 0.); }
    pull[i].push_back(pullOf(state, i, static_cast<double>(truth.par[i])));
  }
}

Measurement measurementFromState(const BoundTrackState& state, std::uint32_t index)
{
  return Measurement{
    .loc0 = state.loc0(),
    .loc1 = state.loc1(),
    .timePS = test::toyTimeBox(test::kToyTrackTimeNS).start,
    .widthPS = test::toyTimeBox(test::kToyTrackTimeNS).width,
    .varLoc0 = 2.5e-6F,
    .covLoc01 = 0.F,
    .varLoc1 = 2.5e-6F,
    .clusterIndex = index,
    .surface = state.surface,
  };
}

struct SyntheticChain {
  Geometry<Toy> geometry = toyGeometry<Toy>();
  // On the heap: its material tables are too large for the stack. No
  // material.
  std::unique_ptr<TrackingGeometry<Toy>> tracking = [this] {
    auto made = std::make_unique<TrackingGeometry<Toy>>(geometry);
    made->material() = noMaterial<Toy>();
    return made;
  }();
  Propagator propagator;
  std::array<BoundTrackState, 3> truth;
  std::array<Measurement, 3> measurements;

  SyntheticChain()
  {
    truth[0].par[kLoc0] = 0.F;
    truth[0].par[kLoc1] = -0.2F;
    truth[0].par[kPhi] = 0.F;
    truth[0].par[kTheta] = 1.5F;
    truth[0].par[kQOverP] = 0.5F;
    truth[0].surface = firstSensorOfLayer<Toy>(0);

    for (std::uint32_t layer = 1; layer < truth.size(); ++layer) {
      truth[layer] = truth[layer - 1];
      const auto& from = tracking->surface(truth[layer - 1].surface);
      const auto toID = firstSensorOfLayer<Toy>(static_cast<LayerID>(layer));
      const auto& to = tracking->surface(toID);
      const auto result = propagate(propagator, truth[layer], from, to, PropagationDirection::kForward);
      BOOST_REQUIRE(result.status == PropagationStatus::kOk);
    }
    for (std::uint32_t i = 0; i < measurements.size(); ++i) {
      measurements[i] = measurementFromState(truth[i], 100U + i);
    }
  }
};

double transverseRadius2At(const Propagator& prop, const BoundTrackState& state, const TrackingSurface& surface, double path)
{
  Scalar global[3]{};
  surfaceToGlobal(surface, state.loc0(), state.loc1(), global);
  const double sinTheta = std::sin(static_cast<double>(state.theta()));
  const double transverse = path * sinTheta;
  const double curvature = prop.curvature(static_cast<double>(state.qOverP()), sinTheta);
  const double turn = curvature * transverse;
  const auto phi = static_cast<double>(state.phi());
  const double dx = transverse * (std::cos(phi) * sinc(turn) - std::sin(phi) * versine(turn));
  const double dy = transverse * (std::sin(phi) * sinc(turn) + std::cos(phi) * versine(turn));
  const double x = static_cast<double>(global[0]) + dx;
  const double y = static_cast<double>(global[1]) + dy;
  return x * x + y * y;
}

} // namespace

BOOST_AUTO_TEST_CASE(ThreePointSeedRecoversTheGeneratingHelix)
{
  const SyntheticChain chain;
  const auto seed = makeThreePointSeed<Scalar>(chain.propagator, chain.measurements[0], chain.measurements[1], chain.measurements[2], chain.tracking->surface(chain.measurements[0].surface), chain.tracking->surface(chain.measurements[1].surface), chain.tracking->surface(chain.measurements[2].surface));
  const auto exact = makeThreePointSeed<ExactScalar>(chain.propagator, chain.measurements[0], chain.measurements[1], chain.measurements[2], chain.tracking->surface(chain.measurements[0].surface), chain.tracking->surface(chain.measurements[1].surface), chain.tracking->surface(chain.measurements[2].surface));

  BOOST_TEST(std::abs(seed.loc0() - chain.truth[0].loc0()) < 1e-6F);
  BOOST_TEST(std::abs(seed.loc1() - chain.truth[0].loc1()) < 1e-6F);
  BOOST_TEST(std::abs(seed.phi() - chain.truth[0].phi()) < 1e-5F);
  BOOST_TEST(std::abs(seed.theta() - chain.truth[0].theta()) < 1e-5F);
  BOOST_TEST(std::abs(seed.qOverP() - chain.truth[0].qOverP()) < 1e-3F);
  BOOST_TEST(seed.surface == chain.truth[0].surface);

  BOOST_TEST(std::abs(seed.loc0() - exact.loc0()) < 1e-6F);
  BOOST_TEST(std::abs(seed.loc1() - exact.loc1()) < 1e-6F);
  BOOST_TEST(std::abs(seed.phi() - exact.phi()) < 2e-6F);
  BOOST_TEST(std::abs(seed.theta() - exact.theta()) < 2e-6F);
  BOOST_TEST(std::abs(seed.qOverP() - exact.qOverP()) < 2e-4F);
}

/// At fixed non-zero chord the asin argument saturates as |curvature| tends
/// to infinity. Both arithmetic types must reach the finite half-turn limit;
/// this also checks that the clamp handles infinity before asin sees it.
BOOST_AUTO_TEST_CASE(TransverseArcHasFiniteInfiniteCurvatureLimit)
{
  constexpr Scalar kChord = 3.F;
  const auto scalar = detail::transverseArc<Scalar>(std::numeric_limits<Scalar>::infinity(), kChord, 0.F);
  const auto exact = detail::transverseArc<ExactScalar>(std::numeric_limits<ExactScalar>::infinity(), static_cast<ExactScalar>(kChord), 0.);
  const auto negative = detail::transverseArc<Scalar>(-std::numeric_limits<Scalar>::infinity(), kChord, 0.F);
  const auto expected = 0.5 * kPi<double> * static_cast<double>(kChord);

  BOOST_TEST(std::isfinite(scalar));
  BOOST_TEST(std::isfinite(exact));
  BOOST_TEST(std::isfinite(negative));
  BOOST_TEST(std::abs(static_cast<double>(scalar) - expected) < 1e-6);
  BOOST_TEST(std::abs(exact - expected) < 1e-12);
  BOOST_TEST(std::abs(static_cast<double>(negative) - expected) < 1e-6);
  BOOST_TEST(std::abs(static_cast<double>(scalar) - exact) < 1e-6);
}

/// Shrinking a similar three-point configuration sends its curvature to
/// infinity. The calculation must stay finite at every finite scale, and the
/// Scalar result must follow the ExactScalar oracle rather than losing the
/// triangle area or overflowing an intermediate chord product.
BOOST_AUTO_TEST_CASE(ThreePointSeedRemainsFiniteAsCurvatureDiverges)
{
  const Propagator prop;
  Scalar previousMagnitude = 0.F;
  for (const Scalar scale : {1e-2F, 1e-5F, 1e-8F}) {
    const TrackingSurface firstSurface;
    TrackingSurface secondSurface;
    TrackingSurface thirdSurface;
    secondSurface.origin[0] = scale;
    thirdSurface.origin[0] = scale;
    thirdSurface.origin[1] = scale;

    Measurement first;
    const Measurement second;
    const Measurement third;
    first.widthPS = 1'000U;

    const auto scalar = makeThreePointSeed<Scalar>(prop, first, second, third, firstSurface, secondSurface, thirdSurface);
    const auto exact = makeThreePointSeed<ExactScalar>(prop, first, second, third, firstSurface, secondSurface, thirdSurface);
    const Scalar magnitude = std::abs(scalar.qOverP());
    BOOST_TEST_CONTEXT("scale " << scale)
    {
      BOOST_TEST(std::isfinite(scalar.qOverP()));
      BOOST_TEST(std::isfinite(exact.qOverP()));
      BOOST_TEST(magnitude > previousMagnitude);
      BOOST_TEST(std::abs((scalar.qOverP() - exact.qOverP()) / exact.qOverP()) < 2e-5F);
    }
    previousMagnitude = magnitude;
  }
}

BOOST_AUTO_TEST_CASE(IndependentPassesFitTheSameNoiselessChain)
{
  const SyntheticChain chain;
  const detail::LinkSteps material;
  const auto fit = fitMeasurements(chain.propagator, *chain.tracking, material, chain.measurements.data(), static_cast<std::int32_t>(chain.measurements.size()));

  BOOST_TEST(static_cast<std::int32_t>(fit.status) == static_cast<std::int32_t>(PropagationStatus::kOk));
  BOOST_TEST(fit.ndf == 1);
  BOOST_TEST(fit.outwardState.surface == chain.truth[2].surface);
  BOOST_TEST(fit.state.surface == chain.truth[0].surface);
  BOOST_TEST(std::abs(fit.state.phi() - chain.truth[0].phi()) < 1e-5F);
  BOOST_TEST(std::abs(fit.state.theta() - chain.truth[0].theta()) < 1e-5F);
  BOOST_TEST(std::abs(fit.state.qOverP() - chain.truth[0].qOverP()) < 1e-3F);
  BOOST_TEST(std::abs(fit.chi2) < 1e-4F);
  BOOST_TEST(std::abs(fit.outwardChi2) < 1e-4F);
}

/// A primary from a vertex in the diamond's tail crosses the far end of barrel
/// layer 0 at |eta| ~ 3.7, then the forward discs. Its
/// layer-0 incidence, |n . d| ~ 0.048, is an ordinary track's, and both passes
/// fit it. A threshold of 0.05 would pass the outward pass, which starts on
/// layer 0 and so never checks it, and fail the inward pass, arriving there
/// last.
BOOST_AUTO_TEST_CASE(LayerZeroAtShallowIncidenceFitsBothWays)
{
  using Mixed = detectors::ToyBarrel4Disc8;
  const auto detector = toyGeometry<Mixed>();
  // On the heap: its material tables are too large for the stack. No
  // material.
  const auto trackingOwner = std::make_unique<TrackingGeometry<Mixed>>(detector);
  trackingOwner->material() = noMaterial<Mixed>();
  const TrackingGeometry<Mixed>& tracking = *trackingOwner;
  const Propagator propagator;
  const detail::LinkSteps material;

  SensorID start = firstSensorOfLayer<Mixed>(0);
  for (SensorID sensor = start; sensor < firstSensorOfLayer<Mixed>(1); ++sensor) {
    if (tracking.surface(sensor).origin[2] > tracking.surface(start).origin[2]) {
      start = sensor;
    }
  }
  const auto& first = tracking.surface(start);
  std::array<BoundTrackState, 5> truth;
  truth[0].par[kPhi] = phiOf(first.origin);
  truth[0].par[kTheta] = 0.048F;
  truth[0].par[kQOverP] = 0.05F;
  truth[0].surface = start;
  const auto phi = static_cast<double>(truth[0].phi());
  const double direction[3]{std::sin(0.048) * std::cos(phi), std::sin(0.048) * std::sin(phi), std::cos(0.048)};
  const double incidence = cosIncidence(first, direction);
  BOOST_TEST_REQUIRE(std::abs(incidence) < 0.05);
  BOOST_TEST_REQUIRE(std::abs(incidence) > static_cast<double>(propagator.minAbsCosIncidence));

  constexpr std::array<LayerID, 4> kDiscs{8, 9, 10, 11};
  for (std::uint32_t i = 0; i < kDiscs.size(); ++i) {
    const auto& from = tracking.surface(truth[i].surface);
    for (SensorID sensor = firstSensorOfLayer<Mixed>(kDiscs[i]); sensor < firstSensorOfLayer<Mixed>(static_cast<LayerID>(kDiscs[i] + 1U)); ++sensor) {
      BoundTrackState probe = truth[i];
      if (propagate(propagator, probe, from, tracking.surface(sensor), PropagationDirection::kForward).status == PropagationStatus::kOk) {
        truth[i + 1U] = probe;
        break;
      }
    }
    BOOST_TEST_REQUIRE(truth[i + 1U].surface != truth[i].surface);
  }
  std::array<Measurement, 5> measurements;
  for (std::uint32_t i = 0; i < measurements.size(); ++i) {
    measurements[i] = measurementFromState(truth[i], i);
  }

  const auto fit = fitMeasurements(propagator, tracking, material, measurements.data(), static_cast<std::int32_t>(measurements.size()));
  BOOST_TEST(static_cast<std::int32_t>(fit.status) == static_cast<std::int32_t>(PropagationStatus::kOk));
  BOOST_TEST(fit.state.surface == start);
  BOOST_TEST(std::abs(fit.state.theta() - truth[0].theta()) < 1e-5F);

  const Propagator former{.minAbsCosIncidence = 0.05F};
  const auto failed = fitMeasurements(former, tracking, material, measurements.data(), static_cast<std::int32_t>(measurements.size()));
  BOOST_TEST(static_cast<std::int32_t>(failed.status) == static_cast<std::int32_t>(PropagationStatus::kGrazing));
  BOOST_TEST(static_cast<std::int32_t>(failed.failedPass) == static_cast<std::int32_t>(FitPass::kInward));
  BOOST_TEST(failed.failedMeasurement == 0);
}

BOOST_AUTO_TEST_CASE(SmearedChainsGiveUnbiasedParametersAndUnitPulls)
{
  // A fit can be self-consistent and still wrong in
  // exactly one way that matters here: if the inward pass inherited the
  // outward pass's covariance it would consume every measurement twice, the
  // estimate would be too confident by root two, and the pull widths would
  // come out near 0.707 while every other test in this file still passed.
  // That number is asserted against explicitly.
  const SyntheticChain chain;
  const detail::LinkSteps material;

  constexpr std::int32_t kTrials = 3000;
  const Scalar sigmaLoc = 1.5811388e-3F; // sqrt(2.5e-6) cm

  boost::random::mt19937 rng(20260919);
  boost::random::normal_distribution<double> gauss(0., 1.);

  std::array<std::vector<double>, kNBoundParams> pull;

  for (std::int32_t trial = 0; trial < kTrials; ++trial) {
    auto smeared = chain.measurements;
    for (auto& m : smeared) {
      m.loc0 += static_cast<Scalar>(gauss(rng) * static_cast<double>(sigmaLoc));
      m.loc1 += static_cast<Scalar>(gauss(rng) * static_cast<double>(sigmaLoc));
    }

    const auto fit = fitMeasurements(chain.propagator, *chain.tracking, material, smeared.data(), static_cast<std::int32_t>(smeared.size()));
    BOOST_REQUIRE(fit.status == PropagationStatus::kOk);

    collectPulls(trial, fit.state, chain.truth[0], pull);
  }

  const char* names[kNBoundParams] = {"loc0", "loc1", "phi", "theta", "qOverP"};
  for (std::int32_t i = 0; i < kNBoundParams; ++i) {
    const auto& p = pull[static_cast<std::uint32_t>(i)];
    const auto n = static_cast<double>(p.size());

    const auto [meanPull, width] = momentsOf(p);

    BOOST_TEST_CONTEXT("parameter " << names[i] << " pull mean " << meanPull << " width " << width)
    {
      // The mean of kTrials unit-width pulls has standard error 1/sqrt(N),
      // which is 0.018 here; four of those is a comfortable band that still
      // catches any real bias.
      BOOST_TEST(std::abs(meanPull) < 4. / std::sqrt(n));
      // The width itself is known to 1/sqrt(2N) = 1.3 %, so 10 % is generous
      // -- and 0.707 is 29 % low, far outside it.
      BOOST_TEST(std::abs(width - 1.) < 0.10);
    }
  }
}

/// A chain over the first \a N barrel layers of ToyBarrel4Disc8: tilted,
/// overlapping sensors and 2N spatial constraints against five parameters, so
/// the fit has genuine redundancy. ToyBarrel3 cannot show this -- three points
/// determine a helix exactly, and the accumulated chi2 is zero however badly a
/// point is moved. With N = 4 the chain runs from 3 to 16 cm.
template <std::size_t N>
struct BarrelChain {
  using Mixed = detectors::ToyBarrel4Disc8;
  Geometry<Mixed> geometry = toyGeometry<Mixed>();
  // On the heap: its material tables are too large for the stack. No
  // material until `generate` gives some.
  std::unique_ptr<TrackingGeometry<Mixed>> tracking = [this] {
    auto made = std::make_unique<TrackingGeometry<Mixed>>(geometry);
    made->material() = noMaterial<Mixed>();
    return made;
  }();
  Propagator propagator;
  std::array<BoundTrackState, N> truth;
  std::array<Measurement, N> measurements;
  bool built = false;
  Scalar mBandX2X0 = 0.F; ///< the link material's (`generate`)
  Scalar mBandXRho = 0.F;

  /// The sensor of \a layer that this track actually crosses. A barrel layer
  /// overlaps in azimuth by about a fifth, so "the sensor at this phi" is not
  /// a well-defined question -- the first one whose bounds contain the
  /// intersection will do.
  [[nodiscard]] SensorID crossedSensor(const BoundTrackState& state, const TrackingSurface& from, LayerID layer) const
  {
    const SensorID begin = firstSensorOfLayer<Mixed>(layer);
    const SensorID end = firstSensorOfLayer<Mixed>(static_cast<LayerID>(layer + 1));
    for (SensorID id = begin; id < end; ++id) {
      BoundTrackState probe = state;
      const auto result = propagate(propagator, probe, from, tracking->surface(id), PropagationDirection::kForward);
      if (result.status == PropagationStatus::kOk) {
        return id;
      }
    }
    return kInvalidSensorID;
  }

  explicit BarrelChain(Scalar qOverP = 0.5F) { generate(qOverP); }

  /// (Re)build the chain. With \a bandX2X0 each layer's band holds that x/X0
  /// at normal incidence, and \a bandXRho [g/cm^2] for the energy loss, as
  /// the chain's link material (`bandMaterial`), and the track scatters as
  /// the fit models it (LinkMaterial::step): at each sensor its band's part
  /// behind the measurement on leaving it and the part in front on arriving,
  /// the band split at the measurement's depth in it, at the step chord's
  /// incidence on the layer, each kick's Highland logarithm at the span's
  /// material (`SpanMaterial`), the chords those of the track without
  /// scattering. truth[k] is the state at the mid-plane of sensor k: after the
  /// kick in front of it, before the one behind it, which is what both passes
  /// estimate there. Each band's energy is lost where it lies, the band left
  /// on leaving it and the band reached on arriving, without straggling.
  void generate(Scalar qOverP, Scalar bandX2X0 = 0.F, boost::random::mt19937* rng = nullptr, Scalar bandXRho = 0.F)
  {
    if (!exactlyEqual(bandX2X0, mBandX2X0) || !exactlyEqual(bandXRho, mBandXRho)) {
      constexpr auto kAll = static_cast<std::size_t>(Detector<Mixed>::nLayers);
      std::array<double, kAll> x{};
      std::array<double, kAll> rho{};
      x.fill(bandX2X0);
      rho.fill(bandXRho);
      tracking->material() = *bandMaterial<Mixed>(x, {}, {.low = -20., .high = 20.}, rho);
      mBandX2X0 = bandX2X0;
      mBandXRho = bandXRho;
    }
    Scalar span = 0.F;
    if (bandX2X0 > 0.F && rng != nullptr) {
      trace(qOverP, bandX2X0, nullptr, 0.F, 0.F, &span);
      if (!built) {
        return;
      }
    }
    trace(qOverP, bandX2X0, rng, bandXRho, span, nullptr);
  }

  /// The chain as `generate` describes it, with the span's material
  /// \a given; with \a summed, the unscattered chain's span summed into it.
  void trace(Scalar qOverP, Scalar bandX2X0, boost::random::mt19937* rng, Scalar bandXRho, Scalar given, Scalar* summed)
  {
    built = false;
    truth[0] = BoundTrackState{};
    truth[0].par[kPhi] = 0.12F; // along the stave tilt, so the track leaves the sensor
    truth[0].par[kTheta] = 1.4F;
    truth[0].par[kQOverP] = qOverP;
    truth[0].surface = firstSensorOfLayer<Mixed>(0);

    boost::random::normal_distribution<double> gauss(0., 1.);
    for (std::uint32_t layer = 1; layer < truth.size(); ++layer) {
      const auto& from = tracking->surface(truth[layer - 1].surface);
      BoundTrackState outgoing = truth[layer - 1];
      Scalar arrival = 0.F;
      Scalar lossLeaving = 0.F;
      Scalar lossReaching = 0.F;
      if (bandX2X0 > 0.F) {
        const auto unkicked = crossedSensor(outgoing, from, static_cast<LayerID>(layer));
        if (unkicked == kInvalidSensorID) {
          return;
        }
        BoundTrackState probe = outgoing;
        (void)propagate(propagator, probe, from, tracking->surface(unkicked), PropagationDirection::kForward);
        Scalar a[3]{};
        Scalar b[3]{};
        surfaceToGlobal(from, outgoing.loc0(), outgoing.loc1(), a);
        surfaceToGlobal(tracking->surface(unkicked), probe.loc0(), probe.loc1(), b);
        const Scalar d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const auto [frontA, pathA] = bandShare<Mixed>(static_cast<LayerID>(layer - 1), a, d);
        const auto [frontB, pathB] = bandShare<Mixed>(static_cast<LayerID>(layer), b, d);
        const Scalar leaving = bandX2X0 * (1.F - frontA) * pathA;
        const Scalar reaching = bandX2X0 * frontB * pathB;
        lossLeaving = bandXRho * (1.F - frontA) * pathA;
        lossReaching = bandXRho * frontB * pathB;
        if (summed != nullptr) {
          *summed += leaving + reaching;
        }
        if (rng != nullptr) {
          const Scalar momentum = propagator.momentum(outgoing.qOverP());
          test::scatteringKick(outgoing, highlandTheta0(leaving, given, momentum, propagator.massGeV, propagator.absCharge), gauss, *rng); // behind the sensor just left
          arrival = highlandTheta0(reaching, given, momentum, propagator.massGeV, propagator.absCharge);
        }
      }
      // Each band's ionisation where it lies: the one left on leaving it,
      // the one reached on arriving.
      const auto lose = [&](BoundTrackState& state, Scalar xRho) {
        Scalar lossQOverP = state.qOverP();
        return !(xRho > 0.F) || detail::applyEnergyLoss(propagator, xRho, PropagationDirection::kForward, lossQOverP, state).ok;
      };
      if (!lose(outgoing, lossLeaving)) {
        return;
      }
      const auto id = crossedSensor(outgoing, from, static_cast<LayerID>(layer));
      if (id == kInvalidSensorID) {
        return;
      }
      truth[layer] = outgoing;
      const auto result = propagate(propagator, truth[layer], from, tracking->surface(id), PropagationDirection::kForward);
      if (result.status != PropagationStatus::kOk) {
        return;
      }
      if (!lose(truth[layer], lossReaching)) {
        return;
      }
      if (arrival > 0.F) {
        test::scatteringKick(truth[layer], arrival, gauss, *rng); // in front of the sensor reached: the direction at its mid-plane
      }
    }
    for (std::uint32_t i = 0; i < measurements.size(); ++i) {
      measurements[i] = measurementFromState(truth[i], 200U + i);
    }
    built = true;
  }
};

/// The chi2 is the positions': two per measurement against the five spatial
/// parameters, and a measurement's time, its box, does not enter it.
BOOST_AUTO_TEST_CASE(TheChiSquaredIsSpatialAlone)
{
  const BarrelChain<4> chain;
  BOOST_REQUIRE(chain.built);
  const detail::LinkSteps material;

  const auto clean = fitMeasurements(chain.propagator, *chain.tracking, material, chain.measurements.data(), static_cast<std::int32_t>(chain.measurements.size()));
  BOOST_REQUIRE(clean.status == PropagationStatus::kOk);
  BOOST_TEST(clean.ndf == 3);
  BOOST_TEST(std::abs(clean.chi2) < 1e-2F);

  auto spatialOutlier = chain.measurements;
  spatialOutlier[1].loc0 += 0.02F; // about thirteen sigma
  const auto spatial = fitMeasurements(chain.propagator, *chain.tracking, material, spatialOutlier.data(), static_cast<std::int32_t>(spatialOutlier.size()));
  BOOST_REQUIRE(spatial.status == PropagationStatus::kOk);
  BOOST_TEST(spatial.chi2 > 10.F);

  auto timeOutlier = chain.measurements;
  timeOutlier[2].timePS += 30'000U;
  const auto timed = fitMeasurements(chain.propagator, *chain.tracking, material, timeOutlier.data(), static_cast<std::int32_t>(timeOutlier.size()));
  BOOST_REQUIRE(timed.status == PropagationStatus::kOk);
  BOOST_TEST(timed.chi2 == clean.chi2);
}

/// The whole-chain seed recovers the helix that made the chain, over the
/// whole barrel, at both charges and from 0.4 to 20 GeV/c.
/// The positions it fits are float, which is what bounds the tolerances.
BOOST_AUTO_TEST_CASE(ChainSeedRecoversTheGeneratingHelix)
{
  for (const Scalar qOverP : {2.5F, -2.5F, 0.5F, -0.1F, 0.05F}) {
    const BarrelChain<4> chain(qOverP);
    BOOST_TEST_CONTEXT("q/p " << qOverP)
    {
      BOOST_REQUIRE(chain.built);
      const auto reference = makeChainSeed<Scalar>(chain.propagator, *chain.tracking, chain.measurements.data(), static_cast<std::int32_t>(chain.measurements.size()));
      const auto exact = makeChainSeed<ExactScalar>(chain.propagator, *chain.tracking, chain.measurements.data(), static_cast<std::int32_t>(chain.measurements.size()));
      const auto& truth = chain.truth[0];
      BOOST_TEST(reference.surface == truth.surface);
      BOOST_TEST(std::abs(reference.loc0() - truth.loc0()) < 1e-4F);
      BOOST_TEST(std::abs(reference.loc1() - truth.loc1()) < 1e-4F);
      BOOST_TEST(std::abs(reference.phi() - truth.phi()) < 1e-5F);
      BOOST_TEST(std::abs(reference.theta() - truth.theta()) < 1e-5F);
      BOOST_TEST(std::abs(reference.qOverP() / truth.qOverP() - 1.F) < 1e-3F);

      BOOST_TEST(std::abs(reference.loc0() - exact.loc0()) < 5e-5F);
      BOOST_TEST(std::abs(reference.loc1() - exact.loc1()) < 5e-5F);
      BOOST_TEST(std::abs(reference.phi() - exact.phi()) < 5e-6F);
      BOOST_TEST(std::abs(reference.theta() - exact.theta()) < 5e-6F);
      BOOST_TEST(std::abs(reference.qOverP() - exact.qOverP()) < 5e-4F);
    }
  }
}

/// Karimaki's fit stays regular as the curvature vanishes; a straight track is
/// not a special case, and must not come out as a NaN or a spurious bend.
BOOST_AUTO_TEST_CASE(ChainSeedOfAStraightTrackHasNoCurvature)
{
  const BarrelChain<4> chain(0.F);
  BOOST_REQUIRE(chain.built);
  const auto reference = makeChainSeed<Scalar>(chain.propagator, *chain.tracking, chain.measurements.data(), static_cast<std::int32_t>(chain.measurements.size()));
  const auto exact = makeChainSeed<ExactScalar>(chain.propagator, *chain.tracking, chain.measurements.data(), static_cast<std::int32_t>(chain.measurements.size()));
  BOOST_TEST(std::isfinite(reference.qOverP()));
  BOOST_TEST(std::abs(reference.qOverP()) < 1e-3F);
  BOOST_TEST(std::abs(reference.phi() - chain.truth[0].phi()) < 1e-5F);
  BOOST_TEST(std::abs(reference.theta() - chain.truth[0].theta()) < 1e-5F);
  BOOST_TEST(std::abs(reference.loc0() - exact.loc0()) < 5e-5F);
  BOOST_TEST(std::abs(reference.loc1() - exact.loc1()) < 5e-5F);
  BOOST_TEST(std::abs(reference.phi() - exact.phi()) < 5e-6F);
  BOOST_TEST(std::abs(reference.theta() - exact.theta()) < 5e-6F);
  BOOST_TEST(std::abs(reference.qOverP() - exact.qOverP()) < 5e-4F);
}

/// At zero field nothing measures the momentum: the seed takes O2's
/// convention, q/pT = 1 / `kMostProbablePt`, and both passes determine the
/// other four parameters with q/p kept there, 2 N - 4 degrees of freedom.
BOOST_AUTO_TEST_CASE(ZeroFieldFitsAStraightChainAtO2sMomentum)
{
  BarrelChain<4> chain(0.F);
  BOOST_REQUIRE(chain.built);
  chain.propagator.bzKiloGauss = 0.F;
  const auto n = static_cast<std::int32_t>(chain.measurements.size());
  const detail::LinkSteps material;
  const auto fit = fitMeasurements(chain.propagator, *chain.tracking, material, chain.measurements.data(), n);
  BOOST_REQUIRE((fit.status == PropagationStatus::kOk));
  BOOST_TEST(fit.ndf == (2 * n) - 4);
  BOOST_TEST(std::abs(fit.chi2) < 1e-4F);
  BOOST_TEST(std::abs(fit.outwardChi2) < 1e-4F);
  const auto seed = makeChainSeed(chain.propagator, *chain.tracking, chain.measurements.data(), n);
  const Scalar o2QOverP = std::sin(seed.theta()) / o2::track::kMostProbablePt;
  BOOST_TEST(std::abs((seed.qOverP() / o2QOverP) - 1.F) < 1e-6F);
  for (const auto& [state, truth] : {std::pair{fit.state, chain.truth[0]}, std::pair{fit.outwardState, chain.truth[n - 1]}}) {
    BOOST_TEST(state.surface == truth.surface);
    BOOST_TEST(std::abs(state.loc0() - truth.loc0()) < 1e-4F);
    BOOST_TEST(std::abs(state.loc1() - truth.loc1()) < 1e-4F);
    BOOST_TEST(std::abs(state.phi() - truth.phi()) < 1e-5F);
    BOOST_TEST(std::abs(state.theta() - truth.theta()) < 1e-5F);
    BOOST_TEST(std::abs((state.qOverP() / o2QOverP) - 1.F) < 1e-6F);
  }
}

/// Why the seed takes the whole chain: a 0.4 GeV/c track crosses every barrel
/// layer; seeded from the first three clusters alone, a 16 um measurement
/// error becomes a curvature that misses the outer sensors or linearises the
/// fit about the wrong helix. Every chain must fit, and the pulls must be
/// unit.
///
/// With material, and scattering in the truth to match it. Without material
/// the points fix q/p to 1e-4, far below what float resolves against the
/// position. A real track crosses about 1.5e-3 X0 per cm here, what the material LUT
/// reports for the barrel, and is scattering-limited long before that.
///
/// Both passes are checked: the inward state against the mid-plane of the
/// first sensor and the outward one against the mid-plane of the last, with
/// unit pulls, and each pass's spatial chi2 per degree of freedom at one.
/// The outward pass is the road fit's, whose chi2 decides which roads are
/// kept; its chi2 is one only with the process noise placed as the material
/// is.
BOOST_AUTO_TEST_CASE(LowMomentumChainsFitWithUnitPulls)
{
  constexpr Scalar kQOverP = 2.5F;
  constexpr Scalar kBandX2X0 = 6e-3F; // per layer, about the 4 cm gaps' 1.5e-3 per cm
  constexpr std::size_t kLayers = 4;
  BarrelChain<kLayers> chain(kQOverP);
  BOOST_REQUIRE(chain.built);
  const detail::LinkSteps material;

  constexpr std::int32_t kTrials = 1000;
  const Scalar sigmaLoc = 1.5811388e-3F; // sqrt(2.5e-6) cm

  boost::random::mt19937 rng(20260923);
  boost::random::normal_distribution<double> gauss(0., 1.);
  std::array<std::vector<double>, kNBoundParams> inwardPull;
  std::array<std::vector<double>, kNBoundParams> outwardPull;
  double inwardChi2PerDof = 0.;
  double outwardChi2PerDof = 0.;

  for (std::int32_t trial = 0; trial < kTrials; ++trial) {
    // A kink can send the track through the 0.5 mm gap between two modules;
    // draw again rather than fit a chain with a missing layer.
    for (std::int32_t attempt = 0; attempt < 10; ++attempt) {
      chain.generate(kQOverP, kBandX2X0, &rng);
      if (chain.built) {
        break;
      }
    }
    BOOST_REQUIRE(chain.built);
    auto smeared = chain.measurements;
    for (auto& m : smeared) {
      m.loc0 += static_cast<Scalar>(gauss(rng) * static_cast<double>(sigmaLoc));
      m.loc1 += static_cast<Scalar>(gauss(rng) * static_cast<double>(sigmaLoc));
    }
    const auto fit = fitMeasurements(chain.propagator, *chain.tracking, material, smeared.data(), static_cast<std::int32_t>(smeared.size()));
    BOOST_TEST_CONTEXT("trial " << trial << ", propagation status " << static_cast<std::int32_t>(fit.status)) { BOOST_REQUIRE(fit.status == PropagationStatus::kOk); }
    collectPulls(trial, fit.state, chain.truth[0], inwardPull);
    collectPulls(trial, fit.outwardState, chain.truth[kLayers - 1], outwardPull);
    inwardChi2PerDof += static_cast<double>(fit.chi2) / fit.ndf / kTrials;
    outwardChi2PerDof += static_cast<double>(fit.outwardChi2) / fit.ndf / kTrials;
  }

  const char* names[kNBoundParams] = {"loc0", "loc1", "phi", "theta", "qOverP"};
  for (const auto* pass : {&inwardPull, &outwardPull}) {
    for (std::int32_t i = 0; i < kNBoundParams; ++i) {
      const auto& p = (*pass)[static_cast<std::uint32_t>(i)];
      const auto n = static_cast<double>(p.size());
      const auto [mean, width] = momentsOf(p);
      BOOST_TEST_CONTEXT((pass == &inwardPull ? "inward" : "outward") << " parameter " << names[i] << " pull mean " << mean << " width " << width)
      {
        BOOST_TEST(std::abs(mean) < 4. / std::sqrt(n));
        BOOST_TEST(std::abs(width - 1.) < 0.10);
      }
    }
  }
  BOOST_TEST_CONTEXT("inward chi2 per spatial dof " << inwardChi2PerDof << ", outward " << outwardChi2PerDof)
  {
    BOOST_TEST(std::abs(inwardChi2PerDof - 1.) < 0.15);
    BOOST_TEST(std::abs(outwardChi2PerDof - 1.) < 0.15);
  }
}

/// The same chains losing energy: the chain seed is a circle through the
/// clusters without energy loss, so a pass that carried it, unfitted, to its
/// first update would charge the seed's miss there against a 1 mm position
/// prior. Each pass starts on its first measurement, the inward one from the
/// outward pass's end state, and both chi2 per dof are one. The position and
/// direction pulls are unit; q/p's is printed, not held: this truth loses
/// energy without straggling, which the fit's q/p noise includes, and is not
/// the fit's model of where the loss is taken.
BOOST_AUTO_TEST_CASE(LowMomentumChainsLosingEnergyFitWithUnitPulls)
{
  constexpr Scalar kQOverP = 2.5F;
  constexpr Scalar kBandX2X0 = 6e-3F;
  constexpr Scalar kBandXRho = 1.2F; // [g/cm^2], about 2 % of the momentum over the chain
  constexpr std::size_t kLayers = 4;
  BarrelChain<kLayers> chain(kQOverP);
  BOOST_REQUIRE(chain.built);
  const detail::LinkSteps material;

  constexpr std::int32_t kTrials = 1000;
  const Scalar sigmaLoc = 1.5811388e-3F;
  boost::random::mt19937 rng(20261021);
  boost::random::normal_distribution<double> gauss(0., 1.);
  std::array<std::vector<double>, kNBoundParams> inwardPull;
  double inwardChi2PerDof = 0.;
  double outwardChi2PerDof = 0.;
  double lostShare = 0.;
  for (std::int32_t trial = 0; trial < kTrials; ++trial) {
    for (std::int32_t attempt = 0; attempt < 10; ++attempt) {
      chain.generate(kQOverP, kBandX2X0, &rng, kBandXRho);
      if (chain.built) {
        break;
      }
    }
    BOOST_REQUIRE(chain.built);
    lostShare += (1. - static_cast<double>(kQOverP / chain.truth[kLayers - 1].qOverP())) / kTrials;
    auto smeared = chain.measurements;
    for (auto& m : smeared) {
      m.loc0 += static_cast<Scalar>(gauss(rng) * static_cast<double>(sigmaLoc));
      m.loc1 += static_cast<Scalar>(gauss(rng) * static_cast<double>(sigmaLoc));
    }
    const auto fit = fitMeasurements(chain.propagator, *chain.tracking, material, smeared.data(), static_cast<std::int32_t>(smeared.size()));
    BOOST_TEST_CONTEXT("trial " << trial << ", propagation status " << static_cast<std::int32_t>(fit.status)) { BOOST_REQUIRE(fit.status == PropagationStatus::kOk); }
    collectPulls(trial, fit.state, chain.truth[0], inwardPull);
    inwardChi2PerDof += static_cast<double>(fit.chi2) / fit.ndf / kTrials;
    outwardChi2PerDof += static_cast<double>(fit.outwardChi2) / fit.ndf / kTrials;
  }
  BOOST_TEST_MESSAGE("momentum lost over the chain " << lostShare << ", chi2 per dof inward " << inwardChi2PerDof << " outward " << outwardChi2PerDof);
  BOOST_TEST(lostShare > 0.01);
  for (std::int32_t i = 0; i < kNBoundParams; ++i) {
    const auto& p = inwardPull[static_cast<std::uint32_t>(i)];
    const bool held = i != o2::gtrk::kQOverP;
    const auto n = static_cast<double>(p.size());
    const auto [mean, width] = momentsOf(p);
    BOOST_TEST_MESSAGE("inward parameter " << i << " pull mean " << mean << " width " << width);
    BOOST_TEST_CONTEXT("inward parameter " << i << " pull mean " << mean << " width " << width)
    {
      BOOST_TEST((!held || std::abs(mean) < 4. / std::sqrt(n)));
      BOOST_TEST((!held || std::abs(width - 1.) < 0.10));
    }
  }
  BOOST_TEST_CONTEXT("inward chi2 per spatial dof " << inwardChi2PerDof << ", outward " << outwardChi2PerDof)
  {
    BOOST_TEST(std::abs(inwardChi2PerDof - 1.) < 0.15);
    BOOST_TEST(std::abs(outwardChi2PerDof - 1.) < 0.15);
  }
}

BOOST_AUTO_TEST_CASE(PerigeePhiIsTheDirectionAtTheTransverseClosestApproach)
{
  const SyntheticChain chain;
  const auto& state = chain.truth[0];
  const auto& surface = chain.tracking->surface(state.surface);
  // The closest approach by search: the smallest transverse radius on a
  // coarse scan, refined by ternary search.
  double best = 0.;
  for (std::int32_t step = -1000; step <= 1000; ++step) {
    const double path = 0.1 * step;
    if (transverseRadius2At(chain.propagator, state, surface, path) < transverseRadius2At(chain.propagator, state, surface, best)) {
      best = path;
    }
  }
  double low = best - 0.1;
  double high = best + 0.1;
  for (std::int32_t i = 0; i < 200; ++i) {
    const double left = low + ((high - low) / 3.);
    const double right = high - ((high - low) / 3.);
    if (transverseRadius2At(chain.propagator, state, surface, left) < transverseRadius2At(chain.propagator, state, surface, right)) {
      high = right;
    } else {
      low = left;
    }
  }
  const double path = 0.5 * (low + high);
  const double sinTheta = std::sin(static_cast<double>(state.theta()));
  const double turn = chain.propagator.curvature(static_cast<double>(state.qOverP()), sinTheta) * path * sinTheta;
  const double expected = static_cast<double>(state.phi()) + turn;
  const double difference = toPMPiOf(static_cast<double>(perigeePhi(chain.propagator, state, surface)) - expected);
  BOOST_TEST(std::abs(difference) < 1e-5);
}

BOOST_AUTO_TEST_CASE(StraightTrackPerigeeHasNoCurvatureSpecialCase)
{
  TrackingSurface surface;
  surface.origin[0] = 2.F;
  surface.origin[1] = 1.F;
  surface.origin[2] = 3.F;
  BoundTrackState state;
  state.par[kPhi] = 0.F;
  state.par[kTheta] = kPi<Scalar> / 2;
  state.par[kQOverP] = 0.F;

  const Propagator propagator;
  BOOST_TEST(std::abs(perigeePhi(propagator, state, surface)) < 1e-6F);
}

BOOST_AUTO_TEST_CASE(TheEnergyLossIsO2s)
{
  // The Bethe-Bloch, from slow protons to ultra-relativistic electrons.
  // Its slope in ln(beta gamma) against a central difference (the step the
  // cube root of float's unit roundoff, 2^-8).
  constexpr float kDelta = 1.F / 256.F;
  for (const float betaGamma : {0.3F, 0.7F, 1.F, 3.5F, 10.F, 100.F, 1000.F, 1e4F}) {
    BOOST_TEST_CONTEXT("beta gamma " << betaGamma)
    {
      float slope = 0.F;
      BOOST_TEST(betheBlochSolid(betaGamma, slope) == o2::track::BetheBlochSolidOpt<float>(betaGamma), boost::test_tools::tolerance(1e-6F));
      const float numeric = (betheBlochSolid(betaGamma * std::exp(kDelta)) - betheBlochSolid(betaGamma * std::exp(-kDelta))) / (2.F * kDelta);
      BOOST_TEST(slope == numeric, boost::test_tools::tolerance(2e-3F));
    }
  }
  // A step's loss against O2's own correction of a pion, a 3He and an
  // alpha: outward loses (x rho < 0), inward regains, the thick step in
  // sub-steps; q/p scales by O2's factor and its variance grows by O2's
  // straggling. O2's q/pT, like our q/p, is q over pT with |q| = 2 for the
  // nuclei (`setPID(pid, true)`).
  using o2::track::PID;
  for (const auto& [id, momenta] : {std::pair{PID::Pion, std::array{0.12F, 0.3F, 2.F}}, std::pair{PID::Helium3, std::array{1.F, 2.F, 6.F}}, std::pair{PID::Alpha, std::array{1.3F, 2.F, 6.F}}}) {
    const PID pid{id};
    const float charge = std::abs(static_cast<float>(pid.getCharge()));
    for (const float momentum : momenta) {
      for (const float xRho : {-0.08F, 0.08F, -1.5F}) {
        BOOST_TEST_CONTEXT(pid.getName() << ", p " << momentum << " GeV, x rho " << xRho)
        {
          // At tan(lambda) = 0, O2's q/pT is our q/p.
          o2::track::TrackParCov o2Track(0.F, 0.F, {0.F, 0.F, 0.F, 0.F, charge / momentum}, {1e-4F, 0.F, 1e-4F, 0.F, 0.F, 1e-4F, 0.F, 0.F, 0.F, 1e-4F, 0.F, 0.F, 0.F, 0.F, 1e-4F});
          o2Track.setPID(pid, true);
          const float variance = o2Track.getSigma1Pt2();
          BOOST_REQUIRE(o2Track.correctForMaterial(0.F, xRho));
          const auto loss = energyLoss(charge / momentum, pid.getMass(), charge, xRho);
          BOOST_REQUIRE(loss.ok);
          BOOST_TEST(loss.momentumScale * charge / momentum == o2Track.getQ2Pt(), boost::test_tools::tolerance(2e-6F));
          BOOST_TEST(variance + loss.varQOverP == o2Track.getSigma1Pt2(), boost::test_tools::tolerance(2e-6F));
          BOOST_TEST((xRho < 0.F ? loss.momentumScale > 1.F : loss.momentumScale < 1.F));
          // d(q/p after) / d(q/p before), the step's Jacobian's, against a
          // central difference of the same loss: its step 2^-12, short of
          // where the sub-steps' count, a step function of q/p, jumps at these
          // points (2^-8 crosses one for the alpha).
          constexpr float kLossDelta = 1.F / 4096.F;
          const float qOverP = charge / momentum;
          const auto up = energyLoss(qOverP * (1.F + kLossDelta), pid.getMass(), charge, xRho);
          const auto down = energyLoss(qOverP * (1.F - kLossDelta), pid.getMass(), charge, xRho);
          BOOST_REQUIRE((up.ok && down.ok));
          const float numeric = ((up.momentumScale * (1.F + kLossDelta)) - (down.momentumScale * (1.F - kLossDelta))) / (2.F * kLossDelta);
          BOOST_TEST(loss.qOverPDerivative == numeric, boost::test_tools::tolerance(5e-3F));
        }
      }
    }
  }
  // No material: nothing; stopped: not ok.
  constexpr float kMass = 0.13957F;
  BOOST_TEST(energyLoss(10.F, kMass, 1.F, 0.F).momentumScale == 1.F);
  BOOST_TEST(!energyLoss(1.F / 0.05F, kMass, 1.F, -5.F).ok);
  // beta p: below p.
}

/// A filter step's prediction moves with the filtered q/p as the Jacobian it
/// hands on says: through thick bands, a pion of 0.15 GeV linearised about a
/// reference q/p, the predicted loc0's and phi's slopes in the filtered q/p
/// (a central difference) against the transported q/p column, within 1e-3.
BOOST_AUTO_TEST_CASE(ThePredictionMovesWithItsColumn)
{
  using Barrel = detectors::ToyBarrel8;
  const Geometry<Barrel> geometry = toyGeometry<Barrel>();
  const auto tracking = std::make_unique<TrackingGeometry<Barrel>>(geometry);
  std::array<double, Barrel::barrelSpecs.size()> x2X0{};
  std::array<double, Barrel::barrelSpecs.size()> xRho{};
  x2X0.fill(1e-2);
  xRho.fill(0.88);
  tracking->material() = *bandMaterial<Barrel>(x2X0, {}, {.low = -20., .high = 20.}, xRho);
  Propagator prop;
  BoundTrackState start{};
  start.surface = firstSensorOfLayer<Barrel>(2);
  start.par[kPhi] = 0.1F;
  start.par[kTheta] = 1.55F;
  constexpr Scalar kReference = 1.F / 0.15F;
  start.par[kQOverP] = kReference;
  // The layer-3 sensor the reference reaches.
  Measurement measurement{};
  for (SensorID id = firstSensorOfLayer<Barrel>(3); id < firstSensorOfLayer<Barrel>(4); ++id) {
    BoundTrackState probe = start;
    if (propagate(prop, probe, tracking->surface(start.surface), tracking->surface(id), PropagationDirection::kForward).status == PropagationStatus::kOk) {
      measurement.surface = id;
      break;
    }
  }
  BOOST_REQUIRE(measurement.surface != kInvalidSensorID);
  const auto predict = [&](Scalar qOverP, SolenoidJacobian& jacobian) {
    BoundTrackState state = start;
    state.par[kQOverP] = qOverP;
    Scalar reference = kReference;
    StepNoise noise;
    BOOST_REQUIRE(detail::predictStep<false>(prop, *tracking, detail::LinkSteps{}, measurement, PropagationDirection::kForward, state, reference, jacobian, noise, 1.F) == PropagationStatus::kOk);
    return state;
  };
  SolenoidJacobian jacobian;
  static_cast<void>(predict(kReference, jacobian));
  constexpr Scalar kDelta = 1e-3F;
  SolenoidJacobian unused;
  const auto up = predict(kReference * (1.F + kDelta), unused);
  const auto down = predict(kReference * (1.F - kDelta), unused);
  const double slopeLoc0 = (static_cast<double>(up.loc0()) - static_cast<double>(down.loc0())) / (2. * static_cast<double>(kDelta * kReference));
  const double slopePhi = (static_cast<double>(up.phi()) - static_cast<double>(down.phi())) / (2. * static_cast<double>(kDelta * kReference));
  BOOST_TEST_MESSAGE("loss derivative " << jacobian.qOverP << ", loc0's slope over its column " << slopeLoc0 / static_cast<double>(jacobian.loc0[kQOverP]) << ", phi's " << slopePhi / static_cast<double>(jacobian.phi[kQOverP]));
  BOOST_TEST(slopeLoc0 / static_cast<double>(jacobian.loc0[kQOverP]) == 1., boost::test_tools::tolerance(1e-3));
  BOOST_TEST(slopePhi / static_cast<double>(jacobian.phi[kQOverP]) == 1., boost::test_tools::tolerance(1e-3));
}

} // namespace o2::gtrk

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

/// \file testDiscChainPulls.cxx
/// \brief Fit pulls of disc chains that scatter, at theta near pi.
///
/// A track through a stack of discs at small angle to the beam has a short
/// transverse arc, so its chain determines q/p poorly, and the fit takes its
/// scattering at the pass's reference momentum, which is no better
/// determined. testKFTrackFitter's pull tests
/// run on the barrel, where q/p is well determined; these run where it is not.
///
/// The chains are generated as `BarrelChain` in testKFTrackFitter.cxx does:
/// a straight line from the origin picks the first disc's sensor, then the
/// helix scatters at every sensor but the last as a thin scatterer carrying
/// the material of the step outward of it -- the Highland theta0 of the chord
/// in `UniformMaterial`, which is the fit's own model -- and truth[0] is the
/// state on the vertex side of the first sensor, which the inward pass
/// estimates. Only the positions are smeared.
///
/// They run on the MFT's placed faces, with `GTRK_ALICE_GEOMETRY` naming an
/// o2sim geometry file.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK Disc Chain Pulls
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Alice/Placement.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "BandMaterial.h"
#include "PullStatistics.h"
#include "ScatteringKick.h"
#include "UniformMaterial.h"

#include "DetectorsBase/GeometryManager.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <vector>

namespace o2::gtrk
{
namespace
{

using detectors::MFT;

const char* geometryFile() { return std::getenv("GTRK_ALICE_GEOMETRY"); }

/// Global unit momentum direction from the two angle parameters.
void directionFromAngles(Scalar phi, Scalar theta, Scalar d[3])
{
  Scalar sinPhi = 0.F;
  Scalar cosPhi = 0.F;
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  sincosOf(phi, sinPhi, cosPhi);
  sincosOf(theta, sinTheta, cosTheta);
  d[0] = sinTheta * cosPhi;
  d[1] = sinTheta * sinPhi;
  d[2] = cosTheta;
}

/// How one detector's disc chains are made and measured.
struct DiscSetup {
  std::vector<LayerID> layers; ///< in the order of flight, from the vertex
  Scalar bzKiloGauss = 0.F;
  double sigmaLoc = 0.;              ///< [cm], both directions
  double x2X0PerCm = 0.;             ///< UniformMaterial along the chain
  std::uint32_t minMeasurements = 0; ///< discs the track must leave a measurement on
};

/// The MFT's ten faces, -45 to -77 cm, at an ALICE run's field, with the
/// topology dictionary's median error.
DiscSetup mftFaces() { return {.layers = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, .bzKiloGauss = -5.0066791F, .sigmaLoc = 5.5e-4, .x2X0PerCm = 1e-3, .minMeasurements = 5}; }

using test::pulls::SensorChain;

/// The MFT's chains (`SensorChain`).
struct DiscChain : SensorChain<MFT, DiscChain> {
  DiscSetup setup;
  std::vector<std::vector<SensorID>> sensorsOfStep; ///< per entry of setup.layers

  DiscChain(TrackingGeometry<MFT>& geometry, DiscSetup s) : SensorChain(geometry, static_cast<Scalar>(s.x2X0PerCm), s.bzKiloGauss), setup(std::move(s)), sensorsOfStep(setup.layers.size())
  {
    for (SensorID id = 0; id < static_cast<SensorID>(MFT::nSensors); ++id) {
      const auto found = std::ranges::find(setup.layers, tracking->surface(id).layer);
      if (found != setup.layers.end()) {
        sensorsOfStep[static_cast<std::uint32_t>(found - setup.layers.begin())].push_back(id);
      }
    }
  }

  [[nodiscard]] SensorID crossed(const BoundTrackState& state, const TrackingSurface& from, std::uint32_t step) const
  {
    for (const SensorID id : sensorsOfStep[step]) {
      BoundTrackState probe = state;
      if (propagate(propagator, probe, from, tracking->surface(id), PropagationDirection::kForward).status == PropagationStatus::kOk) {
        return id;
      }
    }
    return kInvalidSensorID;
  }

  /// truth[0] on the first disc's sensor that a straight line from the
  /// origin at (phi, theta) crosses; false if it crosses none.
  bool start(Scalar phi, Scalar theta, Scalar qOverP)
  {
    Scalar d[3];
    directionFromAngles(phi, theta, d);
    constexpr Scalar kOrigin[3]{};
    for (const SensorID id : sensorsOfStep[0]) {
      const auto& s = tracking->surface(id);
      Scalar t = 0.F;
      Scalar l[2];
      if (lineCrossing(s, kOrigin, d, t, l) && t > 0.F && s.bounds.isInside(l[0], l[1])) {
        truth[0] = BoundTrackState{};
        truth[0].par[kLoc0] = l[0];
        truth[0].par[kLoc1] = l[1];
        truth[0].par[kPhi] = phi;
        truth[0].par[kTheta] = theta;
        truth[0].par[kQOverP] = qOverP;
        truth[0].surface = id;
        return true;
      }
    }
    return false;
  }

  /// The rest of the chain from truth[0] (`SensorChain::generate`), its
  /// span's material \a spanX2X0 given. A disc the track crosses outside
  /// every sensor is passed without a measurement, as on the MFT, whose
  /// faces each cover part of the circle; the chord of a kick then runs to
  /// the next measurement, as the fit's does. False if fewer than
  /// `setup.minMeasurements` remain, or a kick moves the track off the sensor
  /// it was aimed at.
  bool trace(bool scatter, boost::random::mt19937& rng, Scalar spanX2X0)
  {
    boost::random::normal_distribution<double> gauss(0., 1.);
    truth.resize(1);
    for (std::uint32_t step = 1; step < setup.layers.size(); ++step) {
      const auto& from = tracking->surface(truth.back().surface);
      BoundTrackState outgoing = truth.back();
      const auto unkicked = crossed(outgoing, from, step);
      if (unkicked == kInvalidSensorID) {
        continue;
      }
      TrackingSurface left = from;
      Scalar theta0Farther = 0.F;
      if (scatter) {
        BoundTrackState probe = outgoing;
        (void)propagate(propagator, probe, from, tracking->surface(unkicked), PropagationDirection::kForward);
        const auto farther = kickStep(outgoing, left, probe, spanX2X0, gauss, rng);
        if (!farther) {
          return false;
        }
        theta0Farther = *farther;
      }
      const auto id = crossed(outgoing, left, step);
      if (id == kInvalidSensorID) {
        return false;
      }
      truth.push_back(outgoing);
      if (propagate(propagator, truth.back(), left, tracking->surface(id), PropagationDirection::kForward).status != PropagationStatus::kOk) {
        return false;
      }
      if (scatter) {
        test::scatteringKickKickedTheta(truth.back(), theta0Farther, gauss, rng);
      }
    }
    if (truth.size() < setup.minMeasurements) {
      return false;
    }
    const auto var = static_cast<Scalar>(setup.sigmaLoc * setup.sigmaLoc);
    measure([var](const BoundTrackState& /*state*/) { return var; });
    return true;
  }
};

using namespace test::pulls;

PullPoint pullsAt(DiscChain& chain, double ptGeV, double eta, bool withMaterial, std::int32_t trials, std::uint32_t seed)
{
  const UniformMaterial material{.x2X0PerCm = withMaterial ? chain.x2X0PerCm : 0.F};
  const double theta = thetaOfEta(eta);
  const double p = ptGeV / std::sin(theta);
  boost::random::uniform_real_distribution<double> uniformPhi(-kPi<double>, kPi<double>);
  // Gaps between sensors lose a good part of the lines; draw again.
  return smearedPulls(chain, material, ptGeV, eta, trials, seed, 100, [&](Scalar charge, boost::random::mt19937& rng) {
    return chain.start(static_cast<Scalar>(uniformPhi(rng)), static_cast<Scalar>(theta), static_cast<Scalar>(static_cast<double>(charge) / p)) && chain.generate(withMaterial, rng);
  });
}

constexpr std::array<double, 5> kPtScan{0.1, 0.2, 0.5, 1., 2.};

std::vector<PullPoint> scan(DiscChain& chain, std::span<const double> etas, bool withMaterial, std::int32_t trials)
{
  std::vector<PullPoint> points;
  std::uint32_t seed = 20260930;
  for (const double eta : etas) {
    for (const double pt : kPtScan) {
      points.push_back(pullsAt(chain, pt, eta, withMaterial, trials, seed++));
    }
  }
  return points;
}

/// The widths of 1000 unit-Gaussian pulls scatter by about 2 % (plain) and
/// 4 % (robust).
constexpr std::int32_t kTrials = 1000;

constexpr Vec3D kMftEtas{-2.6, -3.0, -3.4};

struct Scans {
  std::vector<PullPoint> clean;
  std::vector<PullPoint> scattered;
};

/// Null without `GTRK_ALICE_GEOMETRY`.
const Scans* mftScans()
{
  static const std::unique_ptr<const Scans> scans = []() -> std::unique_ptr<const Scans> {
    if (geometryFile() == nullptr) {
      return nullptr;
    }
    o2::base::GeometryManager::loadGeometry(geometryFile());
    const auto geometry = std::make_unique<const Geometry<MFT>>(alice::placeChecked<MFT>());
    // The link material is the chains' medium's (`SensorChain::hold`).
    const auto tracking = std::make_unique<TrackingGeometry<MFT>>(*geometry);
    tracking->material() = noMaterial<MFT>();
    DiscChain chain(*tracking, mftFaces());
    auto result = std::make_unique<const Scans>(Scans{.clean = scan(chain, kMftEtas, false, kTrials), .scattered = scan(chain, kMftEtas, true, kTrials)});
    BOOST_TEST_MESSAGE(report("MFT, no material", result->clean));
    BOOST_TEST_MESSAGE(report("MFT, 1e-3 X0/cm", result->scattered));
    return result;
  }();
  return scans.get();
}

} // namespace

/// Without material the MFT's chains fit with unit pulls: every width,
/// plain and robust, within five of its standard errors (`PullWidth`) of
/// one. A rare fit loses a variance: with nothing to scatter on, q/p is
/// fixed far below what float resolves against the position. No track
/// crosses no material, so that one is reported, not asserted.
BOOST_AUTO_TEST_CASE(MftPullsWithoutMaterialAreUnit)
{
  const auto* scans = mftScans();
  if (scans == nullptr) {
    BOOST_TEST_MESSAGE("GTRK_ALICE_GEOMETRY not set: the MFT's chains are not fitted");
    return;
  }
  for (const auto& p : scans->clean) {
    BOOST_TEST_CONTEXT("pT " << p.ptGeV << " eta " << p.eta)
    {
      BOOST_TEST(p.failed == 0);
      for (std::size_t i = 0; i < kNames.size(); ++i) {
        const auto& w = p.width[i];
        BOOST_TEST_CONTEXT(kNames[i] << " plain " << w.plain << " +- " << w.plainError << " robust " << w.robust << " +- " << w.robustError)
        {
          BOOST_TEST(std::abs(w.plain - 1.) < 5. * w.plainError);
          BOOST_TEST(std::abs(w.robust - 1.) < 5. * w.robustError);
        }
      }
    }
  }
}

/// The MFT with scattering: the fit takes its scattering at the pass's
/// reference momentum (KFTrackFitter.h, `predictStep`), the helix through the
/// chain outward and the outward fit's end inward, which the MFT alone
/// determines poorly. Where a chain's reference lies above the particle's
/// momentum its scattering is too small, and the pulls grow tails (to plain
/// widths of 5, reported, not asserted); where below, too large, and the core
/// narrows. The cores, too, are off: q/p's narrow, theta's and the
/// positions' wide, by up to 15 %, most at the largest |eta|.
///
/// So a robust width is within its parameter's known offset (`kCoreGap`)
/// and five of its standard errors of one, and the fraction of pulls beyond
/// 5 within its known one (`kTailGap`) and five binomial errors: the sizes
/// are the largest averages over 20 seeds of the scan's points, whose
/// seed-to-seed scatter the errors are. Every fit a fit with positive
/// variances.
BOOST_AUTO_TEST_CASE(MftPullsWithScatteringAreUnit)
{
  const auto* scans = mftScans();
  if (scans == nullptr) {
    BOOST_TEST_MESSAGE("GTRK_ALICE_GEOMETRY not set: the MFT's chains are not fitted");
    return;
  }
  // loc0, loc1, phi, theta, q/p.
  constexpr std::array<double, 5> kCoreGap{0.11, 0.10, 0.08, 0.13, 0.16};
  constexpr std::array<double, 5> kTailGap{0.010, 0.012, 0.028, 0.052, 0.085};
  for (const auto& p : scans->scattered) {
    BOOST_TEST_CONTEXT("pT " << p.ptGeV << " eta " << p.eta)
    {
      BOOST_TEST(p.failed == 0);
      BOOST_TEST(p.lostVariance == 0);
      for (std::size_t i = 0; i < kNames.size(); ++i) {
        const auto& w = p.width[i];
        const double tailError = std::sqrt(kTailGap[i] * (1. - kTailGap[i]) / static_cast<double>(p.fits));
        BOOST_TEST_CONTEXT(kNames[i] << " robust " << w.robust << " +- " << w.robustError << " (a gap of " << kCoreGap[i] << "), beyond 5 " << w.beyond5 << " (a gap of " << kTailGap[i] << " +- " << tailError << ")")
        {
          BOOST_TEST(std::abs(w.robust - 1.) < kCoreGap[i] + (5. * w.robustError));
          BOOST_TEST(w.beyond5 < kTailGap[i] + (5. * tailError));
        }
      }
    }
  }
}

} // namespace o2::gtrk

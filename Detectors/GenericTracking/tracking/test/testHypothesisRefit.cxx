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

/// \file testHypothesisRefit.cxx
/// \brief A refit under a species' hypothesis: the species' fitter, mass and |q|, the state carried to the vertex.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK Hypothesis Refit
#include "GenericTracking/Tracking/HypothesisRefit.h"

#include "ElectronChain.h"
#include "PullStatistics.h"
#include "StageOutputComparison.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/test/unit_test.hpp>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

namespace o2::gtrk
{
namespace
{

using test::ElectronChain;
using test::medianWidth;
using test::pulls::momentsOf;
using test::pulls::pullOf;
constexpr auto kLayers = static_cast<std::int32_t>(ElectronChain::kLayers);

} // namespace

/// Any species but an electron: the Kalman fit at its mass and |q|, the same
/// status and, where it fits, the same states to the bit; the nuclei of
/// charge two included. A heavy one may stop in the bands at the chain's
/// momentum (4LHe at 0.5 GeV has beta 0.13): then both fits stop.
BOOST_AUTO_TEST_CASE(AHadronIsTheKalmanFitAtItsMass)
{
  const test::ChainBands material{.x2X0 = 5e-3F, .xRho = 0.11F};
  ElectronChain chain;
  boost::random::mt19937 rng(1051);
  for (const auto species : {Species::kMuon, Species::kPion, Species::kKaon, Species::kProton, Species::kDeuteron, Species::kTriton, Species::kHelium3, Species::kHelium4, Species::kSigmaMinus, Species::kHyperHelium4}) {
    while (!chain.generate(2.F, material, true, rng, true)) {
    }
    Propagator prop = chain.propagator;
    prop.setSpecies(species);
    const auto kalman = fitMeasurements(prop, *chain.tracking, material, chain.measurements.data(), kLayers);
    const auto refit = refitWithHypothesis(chain.propagator, *chain.tracking, material, chain.measurements.data(), kLayers, species, 0.F, 0.F);
    BOOST_TEST_CONTEXT(nameOf(species))
    {
      BOOST_TEST((refit.status == kalman.status));
      if (kalman.status == PropagationStatus::kOk) {
        BOOST_TEST(sameBitsEach(refit.innermost.par, kalman.state.par));
        BOOST_TEST(sameBitsEach(refit.innermost.cov, kalman.state.cov));
        BOOST_TEST(refit.chi2 == kalman.chi2);
        BOOST_TEST(refit.perigeeMixture.size == 0);
        BOOST_TEST(refit.innermostMomentum == prop.absCharge / std::abs(kalman.state.qOverP()));
      } else {
        BOOST_TEST_MESSAGE(nameOf(species) << ": both fits end with status " << static_cast<std::uint32_t>(kalman.status));
      }
    }
  }
}

/// From a vertex through the bands: pions and 3He (no radiation; q/p of
/// 3He is 2 / p), the Kalman fit carried to the perigee plane about the
/// vertex, unit pulls of d0, z0, phi, theta and q/p there, the vertex at the
/// origin and displaced; electrons (Bethe and
/// Heitler's losses sampled), the mixture's q/p marginal covers the true q/p
/// at the vertex (the PIT flat) and the mode beats the electron-mass Kalman
/// fit carried alike.
BOOST_AUTO_TEST_CASE(TheVertexStateIsCalibrated)
{
  const test::ChainBands material{.x2X0 = 2e-2F, .xRho = 0.44F}; // 2 % X0 per layer, the first's front part from the vertex
  // A pull width's standard error is 1 / sqrt(2 N): with 4000 hadrons far
  // inside the 0.1 asked.
  constexpr std::int32_t kHadrons = 4000;
  constexpr std::int32_t kElectrons = 1000;
  ElectronChain chain;
  boost::random::mt19937 rng(1052);
  // Pions (0.5 GeV) and 3He (6 GeV), from the origin and from a vertex
  // displaced in the transverse plane. The fit takes the scattering at its
  // own momentum estimate (`fitMeasurements`): where that estimate is coarse
  // and theta0 falls steeply with p (low beta), a track whose momentum it
  // overestimates gets too little noise, and the pulls widen beyond 1. At
  // 6 GeV 3He's beta is 0.9.
  constexpr std::array<const char*, kNBoundParams> kNames{"d0", "z0", "phi", "theta", "q/p"};
  for (const auto& [id, x, y] : {std::tuple{Species::kPion, 0.F, 0.F}, std::tuple{Species::kPion, 0.3F, -0.2F}, std::tuple{Species::kHelium3, 0.F, 0.F}, std::tuple{Species::kHelium3, 0.3F, -0.2F}}) {
    chain.propagator.setSpecies(id);
    const Scalar momentum = id == Species::kPion ? 0.5F : 6.F;
    chain.vertexX = x;
    chain.vertexY = y;
    std::array<std::vector<double>, kNBoundParams> pulls;
    for (std::int32_t track = 0; track < kHadrons; ++track) {
      const Scalar qOverP = (track % 2 == 0 ? 1.F : -1.F) * chain.propagator.absCharge / momentum;
      while (!chain.generate(qOverP, material, false, rng, true)) {
      }
      const auto refit = refitWithHypothesis(chain.propagator, *chain.tracking, material, chain.measurements.data(), kLayers, id, x, y);
      BOOST_REQUIRE(refit.status == PropagationStatus::kOk);
      // The truth on the refit's perigee plane: through the vertex, as the
      // track; its direction and q/p there the vertex's.
      const double truth[kNBoundParams] = {0., 0., chain.vertex.phi(), chain.vertex.theta(), chain.vertex.qOverP()};
      for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
        pulls[i].push_back(pullOf(refit.perigee, i, truth[i]));
      }
    }
    std::string line = fmt::format("{} from the vertex at ({}, {}) cm, at the vertex, pull mean and standard deviation:", nameOf(id), x, y);
    for (std::int32_t i = 0; i < kNBoundParams; ++i) {
      const auto [mean, width] = momentsOf(pulls[static_cast<std::uint32_t>(i)]);
      line += fmt::format("  {} {:+.3f} {:.3f}", kNames[static_cast<std::uint32_t>(i)], mean, width);
      BOOST_TEST_CONTEXT(nameOf(id) << ", vertex (" << x << ", " << y << "), " << kNames[static_cast<std::uint32_t>(i)] << " mean " << mean << " width " << width)
      {
        BOOST_TEST(std::abs(mean) < 0.1);
        BOOST_TEST(std::abs(width - 1.) < 0.1);
      }
    }
    BOOST_TEST_MESSAGE(line);
  }
  chain.vertexX = 0.F;
  chain.vertexY = 0.F;
  // Electrons.
  chain.propagator.setSpecies(Species::kElectron);
  std::vector<double> pit;
  std::vector<double> mode;
  std::vector<double> kalman;
  std::vector<double> d0Pull;
  for (std::int32_t track = 0; track < kElectrons; ++track) {
    const Scalar qOverP = (track % 2 == 0 ? 2.F : -2.F);
    while (!chain.generate(qOverP, material, true, rng, true)) {
    }
    const auto* measurements = chain.measurements.data();
    const auto electron = refitWithHypothesis(chain.propagator, *chain.tracking, material, measurements, kLayers, Species::kElectron, 0.F, 0.F);
    // The electron-mass Kalman fit carried alike: the hadron path at the electron's mass.
    const auto kalmanFit = fitMeasurements(chain.propagator, *chain.tracking, material, measurements, kLayers);
    if (electron.status != PropagationStatus::kOk || kalmanFit.status != PropagationStatus::kOk) {
      continue;
    }
    BoundTrackState carried = kalmanFit.state;
    auto factors = factorCovariance(carried.cov);
    const auto& innermostSurface = chain.tracking->planeOf(measurements[0]);
    const auto plane = perigeePlaneOf(chain.propagator, carried, innermostSurface, 0.F, 0.F);
    if (detail::hypothesis::carryInward(chain.propagator, chain.tracking->material(), innermostSurface, plane, carried, factors) != PropagationStatus::kOk) {
      continue;
    }
    const double u = chain.vertex.qOverP();
    pit.push_back(marginalCdf(electron.perigeeMixture, u));
    mode.push_back(static_cast<double>(electron.perigeeMomentum) * std::abs(u));
    kalman.push_back(std::abs(u / static_cast<double>(carried.qOverP())));
    d0Pull.push_back(static_cast<double>(electron.perigee.loc0()) / std::sqrt(static_cast<double>(electron.perigee.variance(kLoc0))));
  }
  const auto tails = [](const std::vector<double>& v) { return static_cast<double>(std::ranges::count_if(v, [](double p) { return p < 0.05 || p > 0.95; })) / static_cast<double>(v.size()); };
  const auto low = [](const std::vector<double>& v) { return static_cast<double>(std::ranges::count_if(v, [](double r) { return r < 0.9; })) / static_cast<double>(v.size()); };
  double pitMean = 0.;
  for (const double p : pit) {
    pitMean += p / static_cast<double>(pit.size());
  }
  const auto [modeMedian, modeWidth] = medianWidth(mode);
  const auto [kalmanMedian, kalmanWidth] = medianWidth(kalman);
  const auto [d0Median, d0Width] = medianWidth(d0Pull);
  BOOST_TEST_MESSAGE(fmt::format(
    "electrons at the vertex: {} fits, q/p PIT mean {:.3f}, outside 5-95 % {:.1f} %; p / p_true median, width, < 0.9: mode {:.3f} {:.3f} {:.1f} %, "
    "Kalman {:.3f} {:.3f} {:.1f} %; d0 pull median {:+.3f}, robust width {:.3f}",
    pit.size(), pitMean, 100. * tails(pit), modeMedian, modeWidth, 100. * low(mode), kalmanMedian, kalmanWidth, 100. * low(kalman), d0Median, d0Width));
  BOOST_TEST(pit.size() > 950U);
  BOOST_TEST(std::abs(pitMean - 0.5) < 0.03);
  BOOST_TEST(std::abs(tails(pit) - 0.1) < 0.035);
  BOOST_TEST(low(mode) < 0.8 * low(kalman));
  BOOST_TEST(modeWidth < 0.9 * kalmanWidth);
}

} // namespace o2::gtrk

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

/// \file testTrackTime.cxx
/// \brief A track's time under a hypothesis: the flight and its time row, and
///        the estimate the six-parameter Kalman filter would give.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK Track Time
#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Tracking/TrackTime.h"

#include "ElectronChain.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/test/unit_test.hpp>
#include <fmt/format.h>

#include <array>
#include <cmath>
#include <vector>

namespace o2::gtrk
{
namespace
{

using test::ElectronChain;
constexpr std::int32_t kLayers = static_cast<std::int32_t>(ElectronChain::kLayers);
/// Two timed layers, as the iTOF and the oTOF: the middle and the last.
constexpr std::uint64_t kTimed = (std::uint64_t{1} << 3) | (std::uint64_t{1} << 7);
constexpr std::array kSpecies{Species::kPion, Species::kKaon, Species::kProton};
/// Two per cent of X0 on every layer, as a silicon layer's.
constexpr test::ChainBands kSilicon{.x2X0 = 2e-2F, .xRho = 0.44F};

/// A pion's track from the origin at \a qOverP: the chain (its measurements
/// and the true state on the perigee plane) generated without material, so
/// that the flight is the propagation's alone.
ElectronChain pionChain(Scalar qOverP, boost::random::mt19937& rng)
{
  ElectronChain chain;
  chain.propagator.setSpecies(Species::kPion);
  while (!chain.generate(qOverP, {}, false, rng, true)) {
  }
  return chain;
}

/// The material the flight steps through (`flightTimes`, the link
/// material's): \a bands on every layer of \a chain.
void withBands(ElectronChain& chain, const test::ChainBands& bands)
{
  std::array<double, ElectronChain::kLayers> x2X0{};
  std::array<double, ElectronChain::kLayers> xRho{};
  x2X0.fill(bands.x2X0);
  xRho.fill(bands.xRho);
  chain.tracking->material() = *bandMaterial<ElectronChain::Barrel>(x2X0, {}, {.low = -20., .high = 20.}, xRho);
}

Propagator withSpecies(Propagator prop, Species species)
{
  prop.setSpecies(species);
  return prop;
}

/// The six-parameter Kalman filter, dense and in double: (dx, t), dx's prior
/// C about the fit, t diffuse; each timed measurement z_k = t + tau_k + G_k dx.
struct DenseTimeFilter {
  double state[6]{};
  double p[6][6]{};
  double chi2 = 0.;
  std::int32_t updates = 0;
  DenseTimeFilter(const Scalar (&cov)[kBoundCovSize], double diffuse)
  {
    for (std::uint32_t i = 0; i < 5; ++i) {
      for (std::uint32_t j = 0; j < 5; ++j) {
        p[i][j] = cov[covIndex(i, j)];
      }
    }
    p[5][5] = diffuse;
  }
  void update(double residual, const Scalar (&gradient)[kNBoundParams], double variance)
  {
    double h[6]{};
    for (std::int32_t i = 0; i < 5; ++i) {
      h[i] = gradient[i];
    }
    h[5] = 1.;
    double ph[6]{};
    double s = variance;
    double predicted = 0.;
    for (std::int32_t i = 0; i < 6; ++i) {
      predicted += h[i] * state[i];
      for (std::int32_t j = 0; j < 6; ++j) {
        ph[i] += p[i][j] * h[j];
      }
      s += h[i] * ph[i];
    }
    const double innovation = residual - predicted;
    // The first innovation is over the diffuse variance: what determines t,
    // which an exact diffuse start leaves out of the chi2.
    if (updates++ > 0) {
      chi2 += innovation * innovation / s;
    }
    for (std::int32_t i = 0; i < 6; ++i) {
      state[i] += ph[i] / s * innovation;
    }
    for (std::int32_t i = 0; i < 6; ++i) {
      for (std::int32_t j = 0; j < 6; ++j) {
        p[i][j] -= ph[i] * ph[j] / s;
      }
    }
  }
};

/// A random covariance: A A^T plus a diagonal, at the scale of a fit's.
void randomCovariance(boost::random::mt19937& rng, Scalar (&cov)[kBoundCovSize])
{
  boost::random::normal_distribution<double> gauss;
  const double scale[5] = {2e-3, 3e-3, 1e-3, 1e-3, 1e-2};
  double a[5][5];
  for (auto& row : a) {
    for (double& x : row) {
      x = gauss(rng);
    }
  }
  for (std::uint32_t i = 0; i < 5; ++i) {
    for (std::uint32_t j = 0; j <= i; ++j) {
      double sum = i == j ? 0.5 : 0.;
      for (std::uint32_t k = 0; k < 5; ++k) {
        sum += a[i][k] * a[j][k];
      }
      cov[covIndex(i, j)] = static_cast<Scalar>(sum * scale[i] * scale[j]);
    }
  }
}

} // namespace

/// Without material the flight is the path over beta c, the same path for
/// every hypothesis, and the steps' paths add to the single propagation's.
BOOST_AUTO_TEST_CASE(WithoutMaterialTheFlightIsThePathOverBetaC)
{
  boost::random::mt19937 rng(2101);
  for (const Scalar qOverP : {2.F, -1.F, 0.5F}) {
    const auto chain = pionChain(qOverP, rng);
    std::array<FlightTimes, kSpecies.size()> flights;
    for (std::size_t h = 0; h < kSpecies.size(); ++h) {
      flights[h] = flightTimes(withSpecies(chain.propagator, kSpecies[h]), *chain.tracking, detail::LayerMaterial{}, chain.vertex, chain.vertexPlane, chain.measurements.data(), kLayers, kTimed);
      BOOST_REQUIRE(flights[h].status == PropagationStatus::kOk);
      BOOST_REQUIRE_EQUAL(flights[h].count, 2U);
      for (std::uint32_t k = 0; k < 2; ++k) {
        const double expected = static_cast<double>(flights[h].pathCM[k]) * static_cast<double>(inverseBeta(qOverP, massOf(kSpecies[h]), 1.F)) / static_cast<double>(o2::constants::physics::LightSpeedCm2PS);
        // Float sums over the chain's steps.
        BOOST_TEST(flights[h].flightPS[k] == expected, boost::test_tools::tolerance(2e-6));
        BOOST_TEST(flights[h].pathCM[k] == flights[0].pathCM[k], boost::test_tools::tolerance(1e-7F));
      }
    }
    // One propagation from the perigee plane onto the last timed sensor.
    BoundParameters direct = static_cast<const BoundParameters&>(chain.vertex);
    const auto result = propagate(chain.propagator, direct, chain.vertexPlane, chain.tracking->planeOf(chain.measurements[7]), PropagationDirection::kForward);
    BOOST_REQUIRE(result.status == PropagationStatus::kOk);
    BOOST_TEST(flights[0].pathCM[1] == result.pathLength, boost::test_tools::tolerance(1e-5F));
  }
}

namespace
{
/// The anchored paths of the extrapolation's own crossings of every
/// measurement's plane from the chain's vertex.
template <typename Chain>
std::array<AnchoredPath, kLayers> crossings(const Chain& chain)
{
  std::array<AnchoredPath, kLayers> paths{};
  BoundParameters state = static_cast<const BoundParameters&>(chain.vertex);
  TrackingSurface from = chain.vertexPlane;
  for (std::uint32_t i = 0; i < ElectronChain::kLayers; ++i) {
    const TrackingSurface to = chain.tracking->planeOf(chain.measurements[i]);
    BOOST_REQUIRE(propagate(chain.propagator, state, from, to, PropagationDirection::kForward).status == PropagationStatus::kOk);
    if (i > 0) {
      paths[i] = anchoredPath(chain.propagator, *chain.tracking, state, from);
      BOOST_REQUIRE(paths[i].status == PropagationStatus::kOk);
    }
    from = to;
  }
  return paths;
}
} // namespace

/// Anchors on the extrapolation's own trajectory give its flight: each
/// step's path taken back from the measurement it reaches is the step's.
BOOST_AUTO_TEST_CASE(AnchorsOnTheTrajectoryGiveItsFlight)
{
  boost::random::mt19937 rng(2105);
  for (const Scalar qOverP : {2.F, -1.F}) {
    const auto chain = pionChain(qOverP, rng);
    const auto paths = crossings(chain);
    for (const auto id : kSpecies) {
      const auto prop = withSpecies(chain.propagator, id);
      const auto plain = flightTimes(prop, *chain.tracking, detail::LayerMaterial{}, chain.vertex, chain.vertexPlane, chain.measurements.data(), kLayers, kTimed);
      const auto anchored = flightTimes(prop, *chain.tracking, detail::LayerMaterial{}, chain.vertex, chain.vertexPlane, chain.measurements.data(), kLayers, kTimed, paths.data());
      BOOST_REQUIRE(anchored.status == PropagationStatus::kOk);
      for (std::uint32_t k = 0; k < 2; ++k) {
        BOOST_TEST(anchored.flightPS[k] == plain.flightPS[k], boost::test_tools::tolerance(1e-5F));
      }
    }
  }
}

/// The time row: every derivative of the flight with respect to the
/// reference is its central difference without material, and with anchors,
/// which hold the anchored steps' paths; through material the q/p row, the
/// energy loss's momentum dependence. The loss's change with the position
/// and the direction, through the bands' incidence, the row leaves out
/// (`flightTimes`).
BOOST_AUTO_TEST_CASE(TheTimeRowIsTheFlightsDerivative)
{
  boost::random::mt19937 rng(2102);
  constexpr double kStep[kNBoundParams]{2e-2, 2e-2, 2e-3, 2e-3, 2e-3};
  constexpr const char* kNames[kNBoundParams]{"loc0", "loc1", "phi", "theta", "q/p"};
  for (const auto& bands : {test::ChainBands{}, kSilicon}) {
    for (const Scalar qOverP : {2.F, -1.F}) {
      auto chain = pionChain(qOverP, rng);
      const auto paths = crossings(chain);
      withBands(chain, bands);
      for (const bool anchored : {false, true}) {
        for (const auto id : kSpecies) {
          const auto prop = withSpecies(chain.propagator, id);
          const auto at = [&](const BoundParameters& reference) { return flightTimes(prop, *chain.tracking, detail::LayerMaterial{}, reference, chain.vertexPlane, chain.measurements.data(), kLayers, kTimed, anchored ? paths.data() : nullptr); };
          const auto nominal = at(chain.vertex);
          BOOST_REQUIRE(nominal.status == PropagationStatus::kOk);
          for (std::int32_t x = 0; x < kNBoundParams; ++x) {
            if (bands.xRho > 0.F && x != kQOverP) {
              continue;
            }
            const double eps = x == kQOverP ? kStep[x] * static_cast<double>(std::abs(qOverP)) : kStep[x];
            BoundParameters up = static_cast<const BoundParameters&>(chain.vertex);
            BoundParameters down = static_cast<const BoundParameters&>(chain.vertex);
            up.par[x] += static_cast<Scalar>(eps);
            down.par[x] -= static_cast<Scalar>(eps);
            const auto fu = at(up);
            const auto fd = at(down);
            BOOST_REQUIRE(fu.status == PropagationStatus::kOk);
            BOOST_REQUIRE(fd.status == PropagationStatus::kOk);
            for (std::uint32_t k = 0; k < 2; ++k) {
              const double numeric = (static_cast<double>(fu.flightPS[k]) - static_cast<double>(fd.flightPS[k])) / (2. * eps);
              const double analytic = nominal.gradient[k][x];
              BOOST_TEST_CONTEXT(fmt::format("material {} q/p {} {} anchored {} d/d{} at timed {}: analytic {} numeric {}", bands.xRho, qOverP, nameOf(id), anchored, kNames[x], k, analytic, numeric))
              {
                // Float flights of a few thousand ps: 1e-3 ps of rounding over 2 eps.
                BOOST_TEST(std::abs(numeric - analytic) <= 0.01 * std::abs(analytic) + 2e-3 / eps);
              }
            }
          }
        }
      }
    }
  }
}

/// Through material a heavier hypothesis loses more momentum, so its flight
/// grows beyond the flight at its starting momentum, and grows more slowly
/// for a pion.
BOOST_AUTO_TEST_CASE(TheEnergyLossSlowsTheHeavierHypotheses)
{
  boost::random::mt19937 rng(2103);
  auto chain = pionChain(2.F, rng);
  double previousExcess = -1.;
  for (const auto id : kSpecies) {
    const auto prop = withSpecies(chain.propagator, id);
    withBands(chain, kSilicon);
    const auto with = flightTimes(prop, *chain.tracking, detail::LayerMaterial{}, chain.vertex, chain.vertexPlane, chain.measurements.data(), kLayers, kTimed);
    withBands(chain, {});
    const auto without = flightTimes(prop, *chain.tracking, detail::LayerMaterial{}, chain.vertex, chain.vertexPlane, chain.measurements.data(), kLayers, kTimed);
    BOOST_REQUIRE(with.status == PropagationStatus::kOk);
    BOOST_REQUIRE(without.status == PropagationStatus::kOk);
    const double excess = with.flightPS[1] - without.flightPS[1];
    BOOST_TEST_MESSAGE(fmt::format("{} at 0.5 GeV: flight {:.1f} ps, of which energy loss {:.2f} ps; momentum at the last timed layer {:.4f} GeV", nameOf(id), with.flightPS[1], excess, with.momentumGeV[1]));
    BOOST_TEST(excess > 0.);
    BOOST_TEST(excess > previousExcess);
    BOOST_TEST(with.momentumGeV[1] < 0.5F);
    previousExcess = excess;
  }
}

/// The estimate is the six-parameter Kalman filter's time, variance and chi2,
/// t diffuse, with and without a prior at the reference; its covariance with
/// the reference parameters is the one a Monte Carlo of the fit's errors
/// gives, and its pull is unit.
BOOST_AUTO_TEST_CASE(TheEstimateIsTheSixParameterFiltersTime)
{
  boost::random::mt19937 rng(2104);
  boost::random::normal_distribution<double> gauss;
  for (std::uint32_t trial = 0; trial < 50; ++trial) {
    FlightTimes flight;
    flight.status = PropagationStatus::kOk;
    flight.count = 1 + (trial % kMaxTimedMeasurements);
    TimedMeasurement measurements[kMaxTimedMeasurements]{};
    for (std::uint32_t k = 0; k < flight.count; ++k) {
      flight.flightPS[k] = static_cast<Scalar>(1000. * (1. + k + (0.1 * gauss(rng))));
      for (std::int32_t x = 0; x < kNBoundParams; ++x) {
        flight.gradient[k][x] = static_cast<Scalar>(gauss(rng) * (x == kQOverP ? 500. : 50.));
      }
      measurements[k] = {.timePS = static_cast<Scalar>(1000. * (10. + k + gauss(rng))), .variancePS2 = static_cast<Scalar>(400. * (1. + k))};
    }
    Scalar cov[kBoundCovSize];
    randomCovariance(rng, cov);
    const TimedMeasurement prior{.timePS = 9000.F, .variancePS2 = 1000.F};
    for (const bool withPrior : {false, true}) {
      const auto estimate = estimateTrackTime(flight, measurements, cov, withPrior ? &prior : nullptr);
      BOOST_REQUIRE(estimate.ok);
      // Diffuse against residuals of thousands of ps: 1e12 ps^2 moves
      // nothing at this precision, where 1e16 would leave the dense filter's
      // own P - K S K^T short of digits.
      DenseTimeFilter filter(cov, 1e12);
      const Scalar zero[kNBoundParams]{};
      for (std::uint32_t k = 0; k < flight.count; ++k) {
        filter.update(static_cast<double>(measurements[k].timePS) - static_cast<double>(flight.flightPS[k]), flight.gradient[k], measurements[k].variancePS2);
      }
      if (withPrior) {
        filter.update(prior.timePS, zero, prior.variancePS2);
      }
      BOOST_TEST_CONTEXT(fmt::format("trial {} n {} prior {}", trial, flight.count, withPrior))
      {
        BOOST_TEST(estimate.ndf == static_cast<std::int32_t>(flight.count) - (withPrior ? 0 : 1));
        BOOST_TEST(estimate.timePS == filter.state[5], boost::test_tools::tolerance(1e-5));
        BOOST_TEST(estimate.variancePS2 == filter.p[5][5], boost::test_tools::tolerance(1e-4));
        BOOST_TEST(std::abs(static_cast<double>(estimate.chi2) - filter.chi2) <= 1e-4 * (1. + filter.chi2));
      }
    }
  }

  // The covariance with the reference: the fit's error dx shifts every
  // predicted flight by G dx, and the time by -(u / sum u)^T G dx.
  FlightTimes flight;
  flight.status = PropagationStatus::kOk;
  flight.count = 2;
  const Scalar gradient[2][kNBoundParams] = {{10.F, -20.F, 50.F, 30.F, 400.F}, {20.F, 10.F, -40.F, 60.F, 1200.F}};
  for (std::int32_t k = 0; k < 2; ++k) {
    for (std::int32_t x = 0; x < kNBoundParams; ++x) {
      flight.gradient[k][x] = gradient[k][x];
    }
  }
  Scalar cov[kBoundCovSize];
  randomCovariance(rng, cov);
  double l[5][5]{};
  for (std::uint32_t i = 0; i < 5; ++i) {
    for (std::uint32_t j = 0; j <= i; ++j) {
      double sum = cov[covIndex(i, j)];
      for (std::uint32_t k = 0; k < j; ++k) {
        sum -= l[i][k] * l[j][k];
      }
      l[i][j] = i == j ? std::sqrt(sum) : sum / l[j][j];
    }
  }
  constexpr double kTrue = 3250.;
  constexpr double kTau[2] = {700., 3100.};
  constexpr double kSigma[2] = {20., 25.};
  constexpr std::int32_t kSamples = 40000;
  double crossSum[kNBoundParams]{};
  double pullSum = 0.;
  double pull2Sum = 0.;
  std::vector<double> chi2s;
  TrackTime estimate;
  for (std::int32_t sample = 0; sample < kSamples; ++sample) {
    double z[5];
    double dx[5]{};
    for (double& v : z) {
      v = gauss(rng);
    }
    for (std::int32_t i = 0; i < 5; ++i) {
      for (std::int32_t k = 0; k <= i; ++k) {
        dx[i] += l[i][k] * z[k];
      }
    }
    TimedMeasurement measurements[2]{};
    for (std::int32_t k = 0; k < 2; ++k) {
      double shift = 0.;
      for (std::int32_t x = 0; x < kNBoundParams; ++x) {
        shift += static_cast<double>(gradient[k][x]) * dx[x];
      }
      flight.flightPS[k] = static_cast<Scalar>(kTau[k] + shift);
      measurements[k] = {.timePS = static_cast<Scalar>(kTrue + kTau[k] + (kSigma[k] * gauss(rng))), .variancePS2 = static_cast<Scalar>(kSigma[k] * kSigma[k])};
    }
    estimate = estimateTrackTime(flight, measurements, cov);
    BOOST_REQUIRE(estimate.ok);
    const double error = static_cast<double>(estimate.timePS) - kTrue;
    for (std::int32_t x = 0; x < kNBoundParams; ++x) {
      crossSum[x] += error * dx[x];
    }
    const double pull = error / static_cast<double>(std::sqrt(estimate.variancePS2));
    pullSum += pull;
    pull2Sum += pull * pull;
    chi2s.push_back(estimate.chi2);
  }
  const double pullMean = pullSum / kSamples;
  const double pullWidth = std::sqrt((pull2Sum / kSamples) - (pullMean * pullMean));
  double chi2Mean = 0.;
  for (const double c : chi2s) {
    chi2Mean += c / kSamples;
  }
  BOOST_TEST_MESSAGE(fmt::format("time pull {:+.4f} +- {:.4f}, chi2 mean {:.4f} (1 dof)", pullMean, pullWidth, chi2Mean));
  BOOST_TEST(std::abs(pullMean) < 0.02);
  BOOST_TEST(std::abs(pullWidth - 1.) < 0.02);
  BOOST_TEST(std::abs(chi2Mean - 1.) < 0.03);
  for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
    const double empirical = crossSum[x] / kSamples;
    const double predicted = estimate.covState[x];
    const double scale = std::sqrt(static_cast<double>(estimate.variancePS2) * static_cast<double>(cov[covIndex(x, x)]));
    BOOST_TEST_CONTEXT(fmt::format("cov(t, x{}): predicted {:.4e} empirical {:.4e} (scale {:.2e})", x, predicted, empirical, scale))
    {
      BOOST_TEST(std::abs(empirical - predicted) < 0.03 * scale);
    }
  }
}

/// The intervals' log determinant is that of the covariance of the
/// intervals between the residuals, A V A^T with A's rows e_k - e_0, V =
/// diag(sigma_k^2) + G C G^T, for every number of timed measurements, with
/// and without a prior; 0 for a single residual.
BOOST_AUTO_TEST_CASE(TheIntervalDeterminantIsTheIntervalsCovariance)
{
  boost::random::mt19937 rng(2106);
  boost::random::normal_distribution<double> gauss;
  constexpr std::uint32_t kMax = kMaxTimedMeasurements + 1;
  for (std::uint32_t trial = 0; trial < 40; ++trial) {
    FlightTimes flight;
    flight.status = PropagationStatus::kOk;
    flight.count = 1 + (trial % kMaxTimedMeasurements);
    TimedMeasurement measurements[kMaxTimedMeasurements]{};
    for (std::uint32_t k = 0; k < flight.count; ++k) {
      flight.flightPS[k] = static_cast<Scalar>(1000. * (1. + k + (0.1 * gauss(rng))));
      for (std::int32_t x = 0; x < kNBoundParams; ++x) {
        flight.gradient[k][x] = static_cast<Scalar>(gauss(rng) * (x == kQOverP ? 500. : 50.));
      }
      measurements[k] = {.timePS = static_cast<Scalar>(1000. * (10. + k + (0.05 * gauss(rng)))), .variancePS2 = static_cast<Scalar>(400. * (1. + k))};
    }
    Scalar cov[kBoundCovSize];
    randomCovariance(rng, cov);
    const TimedMeasurement prior{.timePS = 9000.F, .variancePS2 = 1000.F};
    for (const bool withPrior : {false, true}) {
      const auto estimate = estimateTrackTime(flight, measurements, cov, withPrior ? &prior : nullptr);
      BOOST_REQUIRE(estimate.ok);
      const std::uint32_t n = flight.count + (withPrior ? 1U : 0U);
      double v[kMax][kMax]{};
      for (std::uint32_t a = 0; a < n; ++a) {
        for (std::uint32_t b = 0; b < n; ++b) {
          if (a < flight.count && b < flight.count) {
            for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
              for (std::uint32_t y = 0; y < kNBoundParams; ++y) {
                v[a][b] += static_cast<double>(flight.gradient[a][x]) * static_cast<double>(cov[covIndex(x, y)]) * static_cast<double>(flight.gradient[b][y]);
              }
            }
          }
        }
        v[a][a] += a < flight.count ? static_cast<double>(measurements[a].variancePS2) : static_cast<double>(prior.variancePS2);
      }
      // The intervals' covariance, then its determinant by Cholesky.
      const std::uint32_t m = n - 1;
      double d[kMax][kMax]{};
      for (std::uint32_t a = 0; a < m; ++a) {
        for (std::uint32_t b = 0; b < m; ++b) {
          d[a][b] = v[a + 1][b + 1] - v[a + 1][0] - v[0][b + 1] + v[0][0];
        }
      }
      double logDeterminant = 0.;
      for (std::uint32_t a = 0; a < m; ++a) {
        for (std::uint32_t b = 0; b <= a; ++b) {
          double sum = d[a][b];
          for (std::uint32_t k = 0; k < b; ++k) {
            sum -= d[a][k] * d[b][k];
          }
          d[a][b] = a == b ? std::sqrt(sum) : sum / d[b][b];
        }
        logDeterminant += 2. * std::log(d[a][a]);
      }
      BOOST_TEST_CONTEXT(fmt::format("trial {} n {} prior {}: {} against {}", trial, n, withPrior, estimate.intervalLogDeterminant, logDeterminant))
      {
        BOOST_TEST(std::abs(static_cast<double>(estimate.intervalLogDeterminant) - logDeterminant) < 1e-4 * (1. + std::abs(logDeterminant)));
      }
    }
  }
}

/// A single measurement is all t: no chi2, no degree of freedom; nothing
/// measured, no time.
BOOST_AUTO_TEST_CASE(OneMeasurementIsAllTime)
{
  FlightTimes flight;
  flight.status = PropagationStatus::kOk;
  Scalar cov[kBoundCovSize]{};
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    cov[varIndex(i)] = 1e-4F;
  }
  BOOST_TEST(!estimateTrackTime(flight, nullptr, cov).ok);
  flight.count = 1;
  flight.flightPS[0] = 3000.F;
  flight.gradient[0][kQOverP] = 2000.F;
  const TimedMeasurement measurement{.timePS = 10000.F, .variancePS2 = 400.F};
  const auto estimate = estimateTrackTime(flight, &measurement, cov);
  BOOST_REQUIRE(estimate.ok);
  BOOST_TEST(estimate.timePS == 7000.F, boost::test_tools::tolerance(1e-6F));
  BOOST_TEST(estimate.variancePS2 == 400.F + 4e6F * 1e-4F, boost::test_tools::tolerance(1e-5F));
  BOOST_CHECK_SMALL(estimate.chi2, 1e-6F); // zero but for the rounding of a difference of two equal terms
  BOOST_TEST(estimate.ndf == 0);
  BOOST_TEST(estimate.intervalLogDeterminant == 0.F);
  BOOST_TEST(estimate.covState[kQOverP] == -0.2F, boost::test_tools::tolerance(1e-5F));
}

} // namespace o2::gtrk

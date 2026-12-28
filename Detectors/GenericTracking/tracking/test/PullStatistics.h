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

/// \file PullStatistics.h
/// \brief Pulls, their moments and widths, reports and closure checks, and
///        what the simulated sensor chains of the pull tests share.
#ifndef GTRK_TEST_PULLSTATISTICS_H_
#define GTRK_TEST_PULLSTATISTICS_H_
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Statistics.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackFitterUtils.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "BandMaterial.h"
#include "GridTestSupport.h"
#include "ScatteringKick.h"
#include "UniformMaterial.h"

#include "MathUtils/detail/trigonometric.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/test/unit_test.hpp>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>
namespace o2::gtrk::test::pulls
{
/// A sample's mean and width (the sample standard deviation).
struct Moments {
  double mean = 0.;
  double width = 0.;
};

inline Moments momentsOf(std::span<const double> values)
{
  const auto n = static_cast<double>(values.size());
  double mean = 0.;
  for (const double value : values) {
    mean += value / n;
  }
  double variance = 0.;
  for (const double value : values) {
    variance += (value - mean) * (value - mean);
  }
  return {.mean = mean, .width = std::sqrt(variance / (n - 1.))};
}

/// The standard errors of `momentsOf`'s mean and width over \a values, from
/// their own second and fourth central moments: tails widen the width's
/// beyond a Gaussian's 1 / sqrt(2 n).
struct StandardErrors {
  double mean = 0.;
  double width = 0.;
};

inline StandardErrors standardErrorsOf(std::span<const double> values)
{
  const auto n = static_cast<double>(values.size());
  const auto [mean, width] = momentsOf(values);
  double fourth = 0.;
  for (const double value : values) {
    const double d = (value - mean) * (value - mean);
    fourth += d * d / n;
  }
  const double variance = width * width;
  return {.mean = width / std::sqrt(n), .width = std::sqrt(std::max(fourth - variance * variance, 0.) / (4. * n * variance))};
}

/// Unit pulls: \a values' mean within five of its standard error of zero,
/// their width within \a widthGap (a known excess) and five of its standard
/// error of one (`standardErrorsOf`).
inline void checkUnitPulls(std::span<const double> values, double widthGap = 0.)
{
  const auto [mean, width] = momentsOf(values);
  const auto error = standardErrorsOf(values);
  BOOST_TEST_CONTEXT("pull mean " << mean << " +- " << error.mean << ", width " << width << " +- " << error.width << ", a gap of " << widthGap)
  {
    BOOST_TEST(std::abs(mean) < 5. * error.mean);
    BOOST_TEST(std::abs(width - 1.) < widthGap + (5. * error.width));
  }
}

/// The standard error of a mean chi2 per degree of freedom over \a n fits of
/// \a ndf degrees of freedom each: sqrt(2 / (ndf n)).
inline double chi2PerNdfError(double ndf, double n) { return std::sqrt(2. / (ndf * n)); }

/// The pull of parameter \a parameter of \a fitted against \a truth, phi's
/// difference taken in [-pi, pi].
inline double pullOf(const BoundTrackState& fitted, std::uint32_t parameter, double truth)
{
  double difference = static_cast<double>(fitted.par[parameter]) - truth;
  if (parameter == kPhi) {
    math_utils::detail::bringToPMPi<double>(difference);
  }
  return difference / std::sqrt(static_cast<double>(fitted.variance(parameter)));
}

/// One pull distribution: its plain width (the sample standard deviation),
/// its robust width (1.4826 times the median absolute deviation), and the
/// fraction beyond 5 -- a tail shows in the first and the last, not the second.
/// The widths' standard errors are the sample's own: the plain one's from its
/// fourth moment (`standardErrorsOf`), the robust one's from the density of
/// the absolute deviations at their median, estimated from the order
/// statistics sqrt(n) to either side (1.17 / sqrt(n) for a Gaussian).
struct PullWidth {
  double plain = 0.;
  double robust = 0.;
  double beyond5 = 0.;
  double plainError = 0.;
  double robustError = 0.;
};

inline PullWidth widthOf(std::vector<double> pulls)
{
  PullWidth w;
  const auto n = static_cast<double>(pulls.size());
  for (const double p : pulls) {
    w.beyond5 += std::abs(p) > 5. ? 1. / n : 0.;
  }
  w.plain = momentsOf(pulls).width;
  w.plainError = standardErrorsOf(pulls).width;
  w.robust = robustSigma(pulls);
  if (pulls.size() < 4U) {
    return w;
  }
  std::ranges::sort(pulls);
  const double centre = pulls[pulls.size() / 2U];
  std::vector<double> deviations(pulls.size());
  std::ranges::transform(pulls, deviations.begin(), [centre](double p) { return std::abs(p - centre); });
  std::ranges::sort(deviations);
  const std::size_t half = deviations.size() / 2U;
  const auto k = std::min(static_cast<std::size_t>(std::ceil(std::sqrt(n))), half);
  const double span = deviations[std::min(half + k, deviations.size() - 1U)] - deviations[half - k];
  w.robustError = 1.4826 * std::sqrt(n) * span / (4. * static_cast<double>(k));
  return w;
}

/// The pulls of the fitted state against truth[0] for loc0, loc1, phi, theta
/// and q/p.
struct PullPoint {
  double ptGeV = 0.;
  double eta = 0.;
  std::int32_t fits = 0;
  std::int32_t failed = 0;
  std::int32_t lostVariance = 0; ///< fits with a variance that is not positive
  std::array<PullWidth, 5> width{};
};

constexpr std::array<const char*, 5> kNames{"loc0", "loc1", "phi", "theta", "q/p"};
/// Collect fitted-state pulls, each trial's fit from \a trialFit.
template <typename Chain, typename Trial>
PullPoint collectPulls(const Chain& chain, double ptGeV, double eta, std::int32_t trials, const Trial& trialFit)
{
  std::array<std::vector<double>, 5> pulls;
  PullPoint point{.ptGeV = ptGeV, .eta = eta};
  for (std::int32_t trial = 0; trial < trials; ++trial) {
    const auto fit = trialFit(trial);
    if (fit.status != PropagationStatus::kOk) {
      ++point.failed;
      continue;
    }
    ++point.fits;
    bool positive = true;
    for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
      positive = positive && fit.state.variance(i) > 0.F;
    }
    if (!positive) {
      ++point.lostVariance;
      continue;
    }
    for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
      pulls[i].push_back(pullOf(fit.state, i, static_cast<double>(chain.truth[0].par[i])));
    }
  }
  for (std::size_t i = 0; i < pulls.size(); ++i) {
    point.width[i] = widthOf(pulls[i]);
  }
  return point;
}

/// The plane across the chord from \a a to \a b at the fraction \a f of
/// it, its normal along the chord: where a chain's step takes a kick on the
/// way (`SensorChain::kickStep`).
inline TrackingSurface planeAcross(const std::array<Scalar, 3>& a, const std::array<Scalar, 3>& b, Scalar f)
{
  TrackingSurface plane{};
  const Scalar length = std::hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  const Scalar n[3] = {(b[0] - a[0]) / length, (b[1] - a[1]) / length, (b[2] - a[2]) / length};
  // axis0 across n and the beam (across n and x where n is near the beam), axis1 = n x axis0.
  const bool alongBeam = std::abs(n[2]) > std::hypot(n[0], n[1]);
  Scalar axis0[3] = {alongBeam ? 0.F : n[1], alongBeam ? n[2] : -n[0], alongBeam ? -n[1] : 0.F};
  const Scalar norm = std::hypot(axis0[0], axis0[1], axis0[2]);
  for (auto& value : axis0) {
    value /= norm;
  }
  const Scalar axis1[3] = {(n[1] * axis0[2]) - (n[2] * axis0[1]), (n[2] * axis0[0]) - (n[0] * axis0[2]), (n[0] * axis0[1]) - (n[1] * axis0[0])};
  for (std::uint32_t i = 0; i < 3; ++i) {
    plane.origin[i] = a[i] + (f * (b[i] - a[i]));
    plane.axis0[i] = axis0[i];
    plane.axis1[i] = axis1[i];
    plane.normal[i] = n[i];
  }
  plane.bounds = {.halfX = std::numeric_limits<Scalar>::infinity(), .halfY = std::numeric_limits<Scalar>::infinity()};
  return plane;
}

/// What the simulated chains of the pull tests share: the true states
/// (truth[0] the state the inward pass estimates) and their measurements, the
/// link material held as the chain's medium, and the kicks of a step. Each
/// step scatters on its material as the fit takes it from the link material
/// (LinkMaterial::step, `StepMaterial`): the nearer part where its mean and
/// spread place it, the farther part on reaching the next sensor
/// (`kickStep`), so truth[k] is the state at sensor k's mid-plane. A chain
/// takes only steps the link material holds (`linkSpan`).
/// \a Chain, the detector's, makes the rest of the chain from truth[0]:
/// `trace(scatter, rng, args..., spanX2X0)`, false where it makes none.
template <DetectorLayout Det, typename Chain>
struct SensorChain {
  TrackingGeometry<Det>* tracking;
  Scalar x2X0PerCm; ///< the medium's when scattering
  Propagator propagator;
  UniformMaterial filled{}; ///< the medium the link material holds (`hold`)
  std::vector<BoundTrackState> truth = std::vector<BoundTrackState>(1);
  std::vector<Measurement> measurements;

  /// The link material as \a medium's, filled when it changes.
  void hold(const UniformMaterial& medium)
  {
    if (!exactlyEqual(medium.x2X0PerCm, filled.x2X0PerCm) || !exactlyEqual(medium.rho, filled.rho)) {
      fillFromMedium<Det>(tracking->material(), medium);
      filled = medium;
    }
  }

  /// The layer of the sensor \a state is on.
  [[nodiscard]] LayerID layerOf(const BoundTrackState& state) const { return tracking->surface(state.surface).layer; }

  /// Where \a state is, globally.
  [[nodiscard]] std::array<Scalar, 3> globalOf(const BoundTrackState& state) const
  {
    std::array<Scalar, 3> g{};
    surfaceToGlobal(tracking->planeOf(state), state.loc0(), state.loc1(), g.data());
    return g;
  }

  /// The chain from truth[0], scattering if \a scatter; false where it
  /// takes a step the link material does not hold (`linkSpan`). The kicks'
  /// Highland logarithm is at the span's material (`SpanMaterial`): the
  /// chain's without scattering.
  template <typename... Args>
  bool generate(bool scatter, boost::random::mt19937& rng, const Args&... args)
  {
    auto& chain = static_cast<Chain&>(*this);
    Scalar spanX2X0 = 0.F;
    if (scatter) {
      if (!chain.trace(false, rng, args..., 0.F)) {
        return false;
      }
      const auto span = linkSpan();
      if (!span) {
        return false;
      }
      spanX2X0 = *span;
    }
    return chain.trace(scatter, rng, args..., spanX2X0) && linkSpan().has_value();
  }

  /// The material of the chain's span as the fit takes it
  /// (`detail::spanMaterial`): the link material's steps between consecutive
  /// truth states. Nothing if a step is none the link material holds: the
  /// fit refuses it (kNoMaterial), and the tracking, which follows the
  /// layout's links, never makes it. The links are traced over the layers'
  /// envelopes, so a line through the gaps of two layers can cross a pair
  /// that is no link.
  [[nodiscard]] std::optional<Scalar> linkSpan() const
  {
    Scalar span = 0.F;
    for (std::uint32_t k = 1; k < truth.size(); ++k) {
      const auto a = globalOf(truth[k - 1]);
      const auto b = globalOf(truth[k]);
      const auto step = tracking->material().step(layerOf(truth[k - 1]), layerOf(truth[k]), a.data(), b.data());
      if (!step.found) {
        return std::nullopt;
      }
      span += step.before + step.after;
    }
    return span;
  }

  /// Kicks \a outgoing, on \a from, by the material of its step to
  /// \a unkicked, its crossing without the kick, as the fit takes it
  /// (LinkMaterial::step, `StepMaterial`), in a span of \a spanX2X0: the
  /// nearer part in two kicks, on planes across the chord
  /// (`planeAcross`), placed and shared so that they have the step's mean
  /// place and spread. \a from ends as the plane \a outgoing is on.
  /// Returns the theta0 of what is kicked on arrival: the farther part and a
  /// kick at the chord's end; nothing where the link material holds no such
  /// step or a plane is not reached.
  std::optional<Scalar> kickStep(BoundTrackState& outgoing, TrackingSurface& from, const BoundTrackState& unkicked, Scalar spanX2X0, boost::random::normal_distribution<double>& gauss, boost::random::mt19937& rng) const
  {
    std::array<Scalar, 3> a{};
    surfaceToGlobal(from, outgoing.loc0(), outgoing.loc1(), a.data());
    const auto b = globalOf(unkicked);
    const auto step = tracking->material().step(layerOf(outgoing), layerOf(unkicked), a.data(), b.data());
    if (!step.found) {
      return std::nullopt;
    }
    const Scalar momentum = propagator.momentum(outgoing.qOverP());
    const auto theta0 = [&](Scalar x2X0) { return highlandTheta0(x2X0, spanX2X0, momentum, propagator.massGeV, propagator.absCharge); };
    // Shares 1 - <f> and <f> of the nearer part at <f> - s sqrt(<f> / (1 -
    // <f>)) and <f> + s sqrt((1 - <f>) / <f>), s^2 its spread: its mean and
    // spread, and both places in [0, 1], since places in [0, 1] spread by at
    // most <f> (1 - <f>). The bounds hold to rounding.
    const Scalar mean = std::clamp(1.F - step.lever, 0.F, 1.F);
    const Scalar deviation = std::sqrt(step.spread);
    const bool split = mean > 0.F && mean < 1.F;
    const std::array<Scalar, 2> places{split ? mean - (deviation * std::sqrt(mean / (1.F - mean))) : mean, split ? mean + (deviation * std::sqrt((1.F - mean) / mean)) : mean};
    const std::array<Scalar, 2> shares{split ? 1.F - mean : 1.F, split ? mean : 0.F};
    Scalar arrival2 = theta0(step.after) * theta0(step.after);
    for (std::uint32_t k = 0; k < 2; ++k) {
      if (!(shares[k] > 0.F)) {
        continue;
      }
      const Scalar kick = theta0(shares[k] * step.before);
      const Scalar f = std::clamp(places[k], 0.F, 1.F);
      if (f >= 1.F) {
        arrival2 += kick * kick;
        continue;
      }
      if (f > 0.F) {
        const auto plane = planeAcross(a, b, f);
        if (propagate(propagator, outgoing, from, plane, PropagationDirection::kForward).status != PropagationStatus::kOk) {
          return std::nullopt;
        }
        from = plane;
      }
      scatteringKickKickedTheta(outgoing, kick, gauss, rng);
    }
    return std::sqrt(arrival2);
  }

  /// \a outgoing scattered on its step (`kickStep`) and on arrival, on the
  /// sensor \a cross(state, from) finds for the kicked state; nothing where
  /// the step cannot be made or the kicked state crosses none.
  template <typename Cross>
  std::optional<BoundTrackState> scattered(BoundTrackState outgoing, const BoundTrackState& unkicked, Scalar spanX2X0, boost::random::normal_distribution<double>& gauss, boost::random::mt19937& rng, const Cross& cross) const
  {
    TrackingSurface from = tracking->planeOf(outgoing);
    const auto theta0Farther = kickStep(outgoing, from, unkicked, spanX2X0, gauss, rng);
    if (!theta0Farther) {
      return std::nullopt;
    }
    std::optional<BoundTrackState> arrived = cross(outgoing, from);
    if (arrived) {
      scatteringKickKickedTheta(*arrived, *theta0Farther, gauss, rng);
    }
    return arrived;
  }

  /// The measurements of truth, exact, each with the variance
  /// \a varianceOf(state) in both directions.
  template <typename VarianceOf>
  void measure(const VarianceOf& varianceOf)
  {
    measurements.clear();
    for (std::uint32_t i = 0; i < truth.size(); ++i) {
      const Scalar var = varianceOf(truth[i]);
      measurements.push_back(Measurement{
        .loc0 = truth[i].loc0(),
        .loc1 = truth[i].loc1(),
        .timePS = toyTimeBox(kToyTrackTimeNS).start,
        .widthPS = toyTimeBox(kToyTrackTimeNS).width,
        .varLoc0 = var,
        .covLoc01 = 0.F,
        .varLoc1 = var,
        .clusterIndex = i,
        .surface = truth[i].surface,
      });
    }
  }

 private:
  /// Only \a Chain, which derives from it, makes one.
  friend Chain;
  SensorChain(TrackingGeometry<Det>& geometry, Scalar x2X0, Scalar bzKiloGauss) : tracking(&geometry), x2X0PerCm(x2X0) { propagator.bzKiloGauss = bzKiloGauss; }
};

/// The pulls of \a trials fits of \a chain with \a material, at \a ptGeV
/// and \a eta: each trial's chain made by \a build(charge, rng) within
/// \a attempts draws, the charge alternating, its measurements smeared by
/// their variances.
template <typename Chain, typename Build>
PullPoint smearedPulls(Chain& chain, const UniformMaterial& material, double ptGeV, double eta, std::int32_t trials, std::uint32_t seed, std::int32_t attempts, const Build& build)
{
  chain.hold(material);
  boost::random::mt19937 rng(seed);
  boost::random::normal_distribution<double> gauss(0., 1.);
  return collectPulls(chain, ptGeV, eta, trials, [&](std::int32_t trial) {
    const Scalar charge = (trial % 2) != 0 ? 1.F : -1.F;
    bool built = false;
    for (std::int32_t attempt = 0; attempt < attempts && !built; ++attempt) {
      built = build(charge, rng);
    }
    BOOST_REQUIRE_MESSAGE(built, "no chain in " << attempts << " draws at pT " << ptGeV << " eta " << eta << (material.x2X0PerCm > 0.F ? "" : ", no material"));
    auto smeared = chain.measurements;
    for (auto& m : smeared) {
      m.loc0 += static_cast<Scalar>(gauss(rng) * std::sqrt(static_cast<double>(m.varLoc0)));
      m.loc1 += static_cast<Scalar>(gauss(rng) * std::sqrt(static_cast<double>(m.varLoc1)));
    }
    return fitMeasurements(chain.propagator, *chain.tracking, material, smeared.data(), static_cast<std::int32_t>(smeared.size()));
  });
}

inline std::string report(const std::string& title, std::span<const PullPoint> points, bool tails = true)
{
  std::string out = fmt::format("{}: plain / robust pull width{}\n", title, tails ? ", % beyond 5" : "");
  out += fmt::format("{:>5} {:>5} {:>5} {:>4}", "pT", "eta", "fits", "lost");
  for (const auto* name : kNames) {
    out += fmt::format(" {:>{}}", name, tails ? 19 : 13);
  }
  out += '\n';
  for (const auto& p : points) {
    out += fmt::format("{:5.2f} {:5.1f} {:5d} {:4d}", p.ptGeV, p.eta, p.fits, p.lostVariance);
    for (const auto& w : p.width) {
      out += fmt::format("   {:5.2f} / {:4.2f}", w.plain, w.robust);
      if (tails) {
        out += fmt::format(" {:4.1f}", 100. * w.beyond5);
      }
    }
    out += '\n';
  }
  return out;
}

/// Unit pulls at every point: no fit failed, every width, plain and robust,
/// within five of its standard errors (`PullWidth`) of one, and, unless
/// \a mayLoseVariance, no fit without a positive variance.
inline void checkUnit(std::span<const PullPoint> points, bool mayLoseVariance = false)
{
  for (const auto& p : points) {
    BOOST_TEST_CONTEXT("pT " << p.ptGeV << " eta " << p.eta)
    {
      BOOST_TEST(p.failed == 0);
      if (!mayLoseVariance) {
        BOOST_TEST(p.lostVariance == 0);
      }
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
} // namespace o2::gtrk::test::pulls
#endif // GTRK_TEST_PULLSTATISTICS_H_

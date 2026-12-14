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

/// \file testGSFTrackFitter.cxx
/// \brief The Gaussian-sum filter: its Kalman limit, its closure against an enumeration of every loss path.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK GSF Track Fitter
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Base/Statistics.h"
#include "GenericTracking/Tracking/GSFTrackFitter.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Propagator.h"

#include "ElectronChain.h"
#include "StageOutputComparison.h"
#include "ToyBarrel4Disc8.h"
#include "UniformMaterial.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/test/unit_test.hpp>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <thread>
#include <vector>

namespace o2::gtrk
{
namespace
{

using test::ElectronChain;
using test::medianWidth;

/// A loss of two components whatever the thickness: small and frequent, or
/// large and rare.
struct TwoLosses {
  static constexpr std::int32_t kComponents = 2;
  static constexpr Scalar kMaxX2X0 = FLT_MAX;
  static constexpr BetheHeitlerComponent kLosses[kComponents] = {{.weight = 0.7F, .mean = 0.97F, .variance = 1e-4F},
                                                                 {.weight = 0.3F, .mean = 0.7F, .variance = 4e-3F}};
  static std::int32_t mixture(Scalar /*x2X0*/, BetheHeitlerComponent (&components)[kComponents])
  {
    components[0] = kLosses[0];
    components[1] = kLosses[1];
    return kComponents;
  }
};

/// A chain over the first \a N barrel layers of ToyBarrel4Disc8, smeared, on
/// uniform material: generated without radiation (the closure and the
/// Kalman limit do not need the chain to follow the model).
template <std::size_t N>
struct Chain {
  using Mixed = detectors::ToyBarrel4Disc8;
  Geometry<Mixed> geometry = toyGeometry<Mixed>();
  /// The medium between the layers, its link material filled once.
  static constexpr UniformMaterial kMedium{.x2X0PerCm = 2e-3F, .rho = 0.3F};
  // On the heap: its material tables are too large for the stack.
  std::unique_ptr<TrackingGeometry<Mixed>> tracking = [this] {
    static const auto table = [] {
      auto made = std::make_unique<LinkMaterial<Mixed>>();
      fillFromMedium<Mixed>(*made, kMedium);
      return made;
    }();
    auto made = std::make_unique<TrackingGeometry<Mixed>>(geometry);
    made->material() = *table;
    return made;
  }();
  Propagator propagator;
  std::array<Measurement, N> measurements;
  bool built = false;

  Chain(Scalar qOverP, boost::random::mt19937& rng)
  {
    propagator.massGeV = 0.000511F;
    BoundTrackState state{};
    state.par[kPhi] = 0.12F;
    state.par[kTheta] = 1.4F;
    state.par[kQOverP] = qOverP;
    state.surface = firstSensorOfLayer<Mixed>(0);
    boost::random::normal_distribution<double> gauss;
    constexpr Scalar kSigma = 5e-4F;
    for (std::uint32_t layer = 0; layer < N; ++layer) {
      if (layer > 0) {
        const auto& from = tracking->surface(state.surface);
        bool crossed = false;
        for (SensorID id = firstSensorOfLayer<Mixed>(static_cast<LayerID>(layer)); id < firstSensorOfLayer<Mixed>(static_cast<LayerID>(layer + 1)) && !crossed; ++id) {
          BoundTrackState probe = state;
          if (propagate(propagator, probe, from, tracking->surface(id), PropagationDirection::kForward).status == PropagationStatus::kOk) {
            state = probe;
            crossed = true;
          }
        }
        if (!crossed) {
          return;
        }
      }
      auto& m = measurements[layer];
      m = Measurement{};
      m.surface = state.surface;
      m.loc0 = state.loc0() + static_cast<Scalar>(gauss(rng)) * kSigma;
      m.loc1 = state.loc1() + static_cast<Scalar>(gauss(rng)) * kSigma;
      m.varLoc0 = kSigma * kSigma;
      m.varLoc1 = kSigma * kSigma;
      m.clusterIndex = layer;
    }
    built = true;
  }
};

/// What one configuration of fits gives against the truth on the vertex
/// end (the inward pass on the first plane).
struct Coverage {
  std::int32_t fits = 0;
  std::int32_t failed = 0;       ///< the filter failed, the Kalman fit did not
  std::int32_t kalmanFailed = 0; ///< both may: skipped
  /// The filter failed on a track that kept less than `kStrippedShare` of
  /// its momentum, reported only. Radiated down to 20 to 50 MeV, beyond the
  /// mixture's components, such a track barely reaches the last layer, which
  /// every component, its loss overestimated, curls short of; the Kalman fit
  /// still ends there, with a chi2 of 40 to 400 at its 11 degrees of freedom.
  std::int32_t stripped = 0;
  std::vector<double> pit;
  std::vector<double> outwardPit;  ///< the outward pass's on the last plane
  std::vector<double> kalmanRatio; ///< p / p_true of the Kalman fit
  std::vector<double> modeRatio;   ///< of the momentum's mode
  std::vector<double> meanRatio;   ///< of the collapsed mean q/p
  std::vector<double> collapsedPull;
  std::vector<double> outwardKalmanRatio; ///< on the last plane
  std::vector<double> outwardModeRatio;
  std::vector<double> innerLoss; ///< radiated between rows 0 and 2: the outward pass's start
  std::vector<double> outerLoss; ///< between rows 5 and 7: the inward pass's start
  double seconds = 0.;
  double kalmanSeconds = 0.;

  static double meanOf(const std::vector<double>& values)
  {
    double sum = 0.;
    for (const double p : values) {
      sum += p;
    }
    return sum / static_cast<double>(values.size());
  }
  /// The share outside [0.05, 0.95]: 10 % for a calibrated marginal.
  static double tailsOf(const std::vector<double>& values)
  {
    double n = 0.;
    for (const double p : values) {
      n += (p < 0.05 || p > 0.95) ? 1. : 0.;
    }
    return n / static_cast<double>(values.size());
  }
  /// The share of momenta more than 10 % off, either way.
  static double offOf(const std::vector<double>& ratios)
  {
    double n = 0.;
    for (const double r : ratios) {
      n += std::abs(r - 1.) > 0.1 ? 1. : 0.;
    }
    return n / static_cast<double>(ratios.size());
  }
  /// The share of momenta more than 10 % low.
  static double lowOf(const std::vector<double>& ratios)
  {
    double n = 0.;
    for (const double r : ratios) {
      n += r < 0.9 ? 1. : 0.;
    }
    return n / static_cast<double>(ratios.size());
  }
};

/// The share of its momentum below which a track has radiated beyond the
/// mixture's reach (`Coverage::stripped`): over 60 seeds of every
/// configuration, each track the filter failed kept 23 % or less.
constexpr double kStrippedShare = 1. / 3.;

/// \a body(i) for every i in [0, \a n), on every hardware thread; each i
/// writes only its own results, and the checks are made after, on this one.
template <typename Body>
void forEachTrack(std::size_t n, const Body& body)
{
  std::atomic<std::size_t> next{0U};
  const auto work = [&] {
    for (std::size_t i = next++; i < n; i = next++) {
      body(i);
    }
  };
  std::vector<std::jthread> threads;
  for (std::uint32_t t = 1; t < std::max(1U, std::thread::hardware_concurrency()); ++t) {
    threads.emplace_back(work);
  }
  work();
}

/// A generated track: what the fits read and what they are held to.
struct GeneratedTrack {
  std::array<Measurement, ElectronChain::kLayers> measurements;
  Scalar firstQOverP = 0.F; ///< the truth's on the first plane
  Scalar lastQOverP = 0.F;  ///< on the last
  double innerLoss = 0.;
  double outerLoss = 0.;
};

/// The share of its first plane's momentum \a track keeps on its last.
double keptShare(const GeneratedTrack& track) { return std::abs(static_cast<double>(track.firstQOverP) / static_cast<double>(track.lastQOverP)); }

/// \a tracks of \a pGeV through \a material, alternating in charge, from
/// \a rng in order: the fits draw nothing, so fitting them after, in any
/// order, gives what fitting each as it is made does.
std::vector<GeneratedTrack> generateTracks(ElectronChain& chain, double pGeV, const test::ChainBands& material, bool radiate, std::int32_t tracks, boost::random::mt19937& rng)
{
  std::vector<GeneratedTrack> generated(static_cast<std::size_t>(tracks));
  for (std::int32_t track = 0; track < tracks; ++track) {
    const auto qOverP = static_cast<Scalar>((track % 2 == 0 ? 1. : -1.) / pGeV);
    while (!chain.generate(qOverP, material, radiate, rng)) {
    }
    generated[static_cast<std::size_t>(track)] = {.measurements = chain.measurements,
                                                  .firstQOverP = chain.truth[0].qOverP(),
                                                  .lastQOverP = chain.truth[ElectronChain::kLayers - 1].qOverP(),
                                                  .innerLoss = chain.radiatedBetween(0, 2),
                                                  .outerLoss = chain.radiatedBetween(ElectronChain::kLayers - 3, ElectronChain::kLayers - 1)};
  }
  return generated;
}

template <typename Loss = BetheHeitlerLoss, std::int32_t K = Loss::kMixture>
Coverage coverage(double pGeV, const test::ChainBands& material, bool radiate, std::int32_t tracks, std::uint32_t seed)
{
  ElectronChain chain;
  boost::random::mt19937 rng(seed);
  const auto generated = generateTracks(chain, pGeV, material, radiate, tracks, rng);
  /// One track's fits, reduced to what the coverage takes.
  struct Fitted {
    PropagationStatus gsfStatus = PropagationStatus::kOk;
    PropagationStatus kalmanStatus = PropagationStatus::kOk;
    double seconds = 0.;
    double kalmanSeconds = 0.;
    double pit = 0.;
    double outwardPit = 0.;
    double kalmanRatio = 0.;
    double modeRatio = 0.;
    double meanRatio = 0.;
    double collapsedPull = 0.;
    double outwardKalmanRatio = 0.;
    double outwardModeRatio = 0.;
  };
  std::vector<Fitted> fitted(generated.size());
  forEachTrack(generated.size(), [&](std::size_t track) {
    const auto& t = generated[track];
    auto& f = fitted[track];
    const auto begin = std::chrono::steady_clock::now();
    const auto gsf = fitGaussianSum<Loss, K>(chain.propagator, *chain.tracking, material, t.measurements.data(), static_cast<std::int32_t>(ElectronChain::kLayers));
    f.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const auto kalmanBegin = std::chrono::steady_clock::now();
    const auto kalman = fitMeasurements(chain.propagator, *chain.tracking, material, t.measurements.data(), static_cast<std::int32_t>(ElectronChain::kLayers));
    f.kalmanSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - kalmanBegin).count();
    f.gsfStatus = gsf.fit.status;
    f.kalmanStatus = kalman.status;
    if (kalman.status != PropagationStatus::kOk || gsf.fit.status != PropagationStatus::kOk) {
      return;
    }
    const double u = t.firstQOverP;
    const double p = 1. / std::abs(u);
    f.pit = marginalCdf(gsf.mixture, u);
    f.outwardPit = marginalCdf(gsf.outwardMixture, t.lastQOverP);
    f.kalmanRatio = 1. / std::abs(static_cast<double>(kalman.state.qOverP())) / p;
    f.modeRatio = static_cast<double>(gsf.momentumMode) / p;
    f.meanRatio = 1. / std::abs(static_cast<double>(gsf.fit.state.qOverP())) / p;
    f.collapsedPull = (static_cast<double>(gsf.fit.state.qOverP()) - u) / std::sqrt(static_cast<double>(gsf.fit.state.variance(kQOverP)));
    const double pLast = 1. / std::abs(static_cast<double>(t.lastQOverP));
    f.outwardKalmanRatio = 1. / std::abs(static_cast<double>(kalman.outwardState.qOverP())) / pLast;
    f.outwardModeRatio = static_cast<double>(gsf.outwardMomentumMode) / pLast;
  });
  Coverage out;
  for (std::size_t track = 0; track < generated.size(); ++track) {
    const auto& f = fitted[track];
    out.seconds += f.seconds;
    out.kalmanSeconds += f.kalmanSeconds;
    if (f.kalmanStatus != PropagationStatus::kOk) {
      ++out.kalmanFailed; // a track the fit's propagation cannot follow (a curler's turning point)
      continue;
    }
    if (f.gsfStatus != PropagationStatus::kOk) {
      ++(keptShare(generated[track]) < kStrippedShare ? out.stripped : out.failed);
      continue;
    }
    ++out.fits;
    out.pit.push_back(f.pit);
    out.outwardPit.push_back(f.outwardPit);
    out.kalmanRatio.push_back(f.kalmanRatio);
    out.modeRatio.push_back(f.modeRatio);
    out.meanRatio.push_back(f.meanRatio);
    out.collapsedPull.push_back(f.collapsedPull);
    out.outwardKalmanRatio.push_back(f.outwardKalmanRatio);
    out.outwardModeRatio.push_back(f.outwardModeRatio);
    out.innerLoss.push_back(generated[track].innerLoss);
    out.outerLoss.push_back(generated[track].outerLoss);
  }
  return out;
}

std::string describe(const std::string& label, const Coverage& c)
{
  const auto [kalman, kalmanWidth] = medianWidth(c.kalmanRatio);
  const auto [mode, modeWidth] = medianWidth(c.modeRatio);
  const auto [mean, meanWidth] = medianWidth(c.meanRatio);
  return fmt::format("{:<34} {:5d} {:2d}/{:d}/{:<2d} {:.3f} {:5.1f} %  {:.3f} {:5.1f} %   {:.3f} {:.3f} {:5.1f} %   {:.3f} {:.3f} {:5.1f} %   {:.3f} {:.3f}   {:6.3f} {:6.3f}",
                     label, c.fits, c.failed, c.stripped, c.kalmanFailed, Coverage::meanOf(c.pit), 100. * Coverage::tailsOf(c.pit), Coverage::meanOf(c.outwardPit), 100. * Coverage::tailsOf(c.outwardPit),
                     kalman, kalmanWidth, 100. * Coverage::lowOf(c.kalmanRatio), mode, modeWidth, 100. * Coverage::lowOf(c.modeRatio), mean, meanWidth,
                     1e3 * c.seconds / std::max(1, c.fits), 1e3 * c.kalmanSeconds / std::max(1, c.fits));
}

} // namespace

/// One component that never loses: the filter is the Kalman fit -- its inward
/// pass, from the same outward end, to the bit: the same start, the same
/// steps, the same arithmetic. The outward passes differ in their reference
/// alone: the component steps at its own q/p, the Kalman fit at the
/// leave-one-out helix's (`runPass`).
BOOST_AUTO_TEST_CASE(WithoutLossItIsTheKalmanFit)
{
  boost::random::mt19937 rng(105);
  const detail::LinkSteps material;
  std::int32_t fits = 0;
  for (std::int32_t trial = 0; trial < 50; ++trial) {
    const Chain<4> chain(trial % 2 == 0 ? 3.F : -5.F, rng);
    BOOST_REQUIRE(chain.built);
    const auto gsf = fitGaussianSum<NoRadiationLoss>(chain.propagator, *chain.tracking, material, chain.measurements.data(), 4);
    BOOST_REQUIRE(gsf.fit.status == PropagationStatus::kOk);
    const auto kalman = fitInward(chain.propagator, *chain.tracking, material, chain.measurements.data(), 4, gsf.fit.outwardState);
    BOOST_REQUIRE(kalman.status == PropagationStatus::kOk);
    BOOST_TEST(gsf.outwardMixture.size == 1);
    BOOST_TEST(gsf.mixture.size == 1);
    BOOST_TEST(sameBitsEach(gsf.fit.state.par, kalman.state.par));
    BOOST_TEST(sameBitsEach(gsf.fit.state.cov, kalman.state.cov));
    BOOST_TEST(gsf.fit.chi2 == kalman.chi2);
    BOOST_TEST(gsf.fit.ndf == kalman.ndf);
    ++fits;
  }
  BOOST_TEST(fits == 50);
}

/// Every loss path enumerated: each plane the filter branches at -- the two
/// the start leaves, the one after it and the last -- takes one chosen loss
/// component, each path is filtered alone with the same steps (the diffuse
/// start's, then the filter's; its reference q/p the seed's scaled with each
/// loss), and its weight is the product of its loss
/// weights and its measurements' likelihoods (the start's diffuse one). The
/// unreduced filter (capacity for every path) holds exactly these paths, in
/// the order of the branching, with the normalised weights.
BOOST_AUTO_TEST_CASE(UnreducedItIsEveryLossPath)
{
  constexpr std::int32_t kLayers = 4;     // ToyBarrel4Disc8's barrel
  constexpr std::int32_t kBranchings = 4; // every plane
  constexpr std::int32_t kPaths = 16;
  boost::random::mt19937 rng(1050);
  const detail::LinkSteps material;
  double worstState = 0.;
  double worstWeight = 0.;
  for (std::int32_t trial = 0; trial < 20; ++trial) {
    const Chain<kLayers> chain(trial % 2 == 0 ? 2.F : -4.F, rng);
    BOOST_REQUIRE(chain.built);
    const auto* measurements = chain.measurements.data();
    const auto gsf = fitGaussianSum<TwoLosses, kPaths>(chain.propagator, *chain.tracking, material, measurements, kLayers);
    BOOST_REQUIRE(gsf.fit.status == PropagationStatus::kOk);
    const auto seed = makeChainSeed(chain.propagator, *chain.tracking, measurements, kLayers);
    const auto span = detail::spanMaterial(*chain.tracking, material, measurements, kLayers);
    for (const auto direction : {PropagationDirection::kForward, PropagationDirection::kBackward}) {
      const bool outward = direction == PropagationDirection::kForward;
      const auto& mixture = outward ? gsf.outwardMixture : gsf.mixture;
      BOOST_REQUIRE(mixture.size == kPaths);
      const std::int32_t first = outward ? 0 : kLayers - 1;
      const std::int32_t increment = outward ? 1 : -1;
      double logWeight[kPaths];
      BoundTrackState state[kPaths];
      CovarianceFactors factors[kPaths];
      for (std::int32_t path = 0; path < kPaths; ++path) {
        const auto lossOf = [&](std::int32_t b) { return TwoLosses::kLosses[(path >> (kBranchings - 1 - b)) & 1]; };
        state[path] = outward ? seed : gsf.fit.outwardState;
        logWeight[path] = 0.;
        Scalar chi2 = 0.F;
        // The pass's reference (PassReference), scaled with each loss.
        detail::PassReference reference{.qOverP = state[path].qOverP()};
        const auto scaleReference = [&](const BetheHeitlerComponent& loss) {
          reference.qOverP *= betheHeitlerScale(loss, direction);
          reference.lossScale *= betheHeitlerScale(loss, direction);
        };
        const auto referenceTo = [&](std::int32_t index) { return detail::referenceFor(reference, kLayers, direction, [&] { return detail::leaveOneOutQOverP(chain.propagator, *chain.tracking, measurements, kLayers, index); }); };
        detail::DiffuseFactors diffuse;
        BOOST_REQUIRE(detail::startDiffuse(chain.propagator, measurements[first], state[path], diffuse));
        std::int32_t plane = first;
        for (std::int32_t b = 0; b < detail::kPassStart - 1; ++b, plane += increment) {
          const auto loss = lossOf(b);
          logWeight[path] += std::log(static_cast<double>(loss.weight));
          BOOST_REQUIRE(detail::gsf::applyBetheHeitler(loss, direction, state[path], diffuse));
          scaleReference(loss);
          Scalar density = 0.F;
          const Scalar stepReference = referenceTo(plane + increment);
          Scalar carried = stepReference;
          BOOST_REQUIRE((detail::diffuseStepBody<true>(chain.propagator, *chain.tracking, span, measurements[plane + increment], direction, state[path], diffuse, chi2, carried, &density) == PropagationStatus::kOk));
          detail::advanceReference(reference, kLayers, direction, stepReference, carried);
          logWeight[path] -= 0.5 * static_cast<double>(density);
        }
        BOOST_REQUIRE(diffuse.rank == 0);
        factors[path] = diffuse.star;
        for (std::int32_t b = detail::kPassStart - 1; b < kBranchings; ++b, plane += increment) {
          const auto loss = lossOf(b);
          logWeight[path] += std::log(static_cast<double>(loss.weight));
          BOOST_REQUIRE(applyBetheHeitler(loss, direction, state[path], factors[path]));
          scaleReference(loss);
          if (b + 1 < kBranchings) {
            Scalar logLikelihood = 0.F;
            // Past the start, outward, the path's own q/p (`runPass`).
            const Scalar stepReference = outward ? state[path].qOverP() : referenceTo(plane + increment);
            Scalar carried = stepReference;
            BOOST_REQUIRE((detail::filterStepBody<false, true>(chain.propagator, *chain.tracking, span, measurements[plane + increment], direction, state[path], factors[path], chi2, carried, 1.F, &logLikelihood) == PropagationStatus::kOk));
            detail::advanceReference(reference, kLayers, direction, stepReference, carried);
            logWeight[path] += static_cast<double>(logLikelihood);
          }
        }
        covarianceFromFactors(factors[path], state[path].cov);
      }
      double maxLog = -1e300;
      for (const double l : logWeight) {
        maxLog = std::max(maxLog, l);
      }
      double sum = 0.;
      for (const double l : logWeight) {
        sum += std::exp(l - maxLog);
      }
      for (std::uint32_t path = 0; path < kPaths; ++path) {
        const double expected = std::exp(logWeight[path] - maxLog) / sum;
        const double got = std::exp(static_cast<double>(mixture.components[path].logWeight));
        worstWeight = std::max(worstWeight, std::abs(got - expected));
        for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
          const double sigma = std::sqrt(static_cast<double>(state[path].variance(i)));
          worstState = std::max(worstState, std::abs(static_cast<double>(mixture.components[path].state.par[i] - state[path].par[i])) / sigma);
        }
        for (std::uint32_t i = 0; i < kBoundCovSize; ++i) {
          const double scale = std::abs(static_cast<double>(state[path].cov[i])) + 1e-30;
          worstState = std::max(worstState, std::abs(static_cast<double>(mixture.components[path].state.cov[i] - state[path].cov[i])) / scale);
        }
      }
    }
  }
  BOOST_TEST_MESSAGE(fmt::format("every loss path: worst weight difference {:.2e}, worst state difference {:.2e} (sigma or relative)", worstWeight, worstState));
  BOOST_TEST(worstWeight < 1e-5);
  BOOST_TEST(worstState < 1e-5);
}

/// Sampled Bethe-Heitler losses, independent of the mixture: each pass's q/p
/// marginal covers the true q/p on its end plane (the probability integral
/// transform flat: its mean a half, a tenth of it outside 5-95 %). The
/// momentum's posterior is skewed, so neither its mode nor its mean is
/// unbiased; both are reported beside the Kalman fit's momentum, which takes
/// no radiation and which the mode beats on thick material (asserted: fewer
/// momenta more than 10 % low, a narrower core). Without radiation the
/// filter is as calibrated. One component (K 1) is not: reported only, with
/// the convergence in K and the cost per fit.
BOOST_AUTO_TEST_CASE(TheMixtureCoversSampledLosses)
{
  const test::ChainBands thin{.x2X0 = 5e-3F, .xRho = 0.11F};  // silicon's ratio, 0.5 % X0 per layer
  const test::ChainBands thick{.x2X0 = 2e-2F, .xRho = 0.44F}; // 2 % X0 per layer
  constexpr std::int32_t kTracks = 1000;
  struct Row {
    std::string label;
    Coverage coverage;
    bool calibrated; ///< asserted: flat PIT on both ends
  };
  std::vector<Row> rows;
  for (const double p : {0.2, 0.5, 2.0}) {
    rows.push_back({.label = fmt::format("thin, p {:.1f} GeV", p), .coverage = coverage<>(p, thin, true, kTracks, 105), .calibrated = true});
  }
  for (const double p : {0.2, 0.5}) {
    rows.push_back({.label = fmt::format("thick, p {:.1f} GeV", p), .coverage = coverage<>(p, thick, true, kTracks, 106), .calibrated = true});
  }
  rows.push_back({.label = "thick, p 0.5 GeV, K 1", .coverage = coverage<BetheHeitlerLoss, 1>(0.5, thick, true, kTracks, 106), .calibrated = false});
  rows.push_back({.label = "thick, p 0.5 GeV, K 4", .coverage = coverage<BetheHeitlerLoss, 4>(0.5, thick, true, kTracks, 106), .calibrated = false});
  // Reported only, and K 24 costs five times the default per fit: the first
  // quarter of the tracks. TheReductionConverges holds the default to it.
  rows.push_back({.label = "thick, p 0.5 GeV, K 24", .coverage = coverage<BetheHeitlerLoss, 24>(0.5, thick, true, kTracks / 4, 106), .calibrated = false});
  // Who owns which loss: the ionisation alone (the no-loss model on tracks without radiation, the Kalman fit's
  // own q/p coverage), the radiation alone (no ionisation), and a radiation the tracks do not have.
  rows.push_back({.label = "thick, p 0.5 GeV, ionisation only", .coverage = coverage<NoRadiationLoss>(0.5, thick, false, kTracks, 107), .calibrated = false});
  const test::ChainBands thickNoIonisation{.x2X0 = thick.x2X0, .xRho = 0.F};
  rows.push_back({.label = "thick, p 0.5 GeV, radiation only", .coverage = coverage<>(0.5, thickNoIonisation, true, kTracks, 108), .calibrated = true});
  rows.push_back({.label = "thick, p 0.5 GeV, tracks without radiation", .coverage = coverage<>(0.5, thick, false, kTracks, 107), .calibrated = false});
  BOOST_TEST_MESSAGE("                                    fits fail/s/KF inward PIT       outward PIT      Kalman p/p_true          mode p/p_true            mean p/p_true   ms/fit");
  BOOST_TEST_MESSAGE("                                                   mean  5-95 %     mean  5-95 %     median width  <0.9       median width  <0.9       median width    GSF  Kalman");
  for (const auto& row : rows) {
    BOOST_TEST_MESSAGE(describe(row.label, row.coverage));
    if (!row.calibrated) {
      continue;
    }
    const auto& c = row.coverage;
    BOOST_TEST_CONTEXT(row.label)
    {
      BOOST_TEST(c.failed == 0);
      // Flat: the PIT mean within five of its standard errors of 1/2
      // (sqrt(1 / 12 n), 0.009 at 1000 tracks), the share in the outer
      // 10 % within five of its binomial errors of 0.1 (0.95 %).
      const auto n = static_cast<double>(c.pit.size());
      const double meanError = std::sqrt(1. / (12. * n));
      const double tailError = std::sqrt(0.1 * 0.9 / n);
      BOOST_TEST(std::abs(Coverage::meanOf(c.pit) - 0.5) < 5. * meanError);
      BOOST_TEST(std::abs(Coverage::meanOf(c.outwardPit) - 0.5) < 5. * meanError);
      BOOST_TEST(std::abs(Coverage::tailsOf(c.pit) - 0.1) < 5. * tailError);
      BOOST_TEST(std::abs(Coverage::tailsOf(c.outwardPit) - 0.1) < 5. * tailError);
      if (row.label.starts_with("thick")) {
        BOOST_TEST(Coverage::lowOf(c.modeRatio) < 0.8 * Coverage::lowOf(c.kalmanRatio));
        BOOST_TEST(medianWidth(c.modeRatio).second < 0.9 * medianWidth(c.kalmanRatio).second);
      }
    }
  }
}

/// (iv) The start: tracks that radiated a fifth of their momentum or more
/// between the rows a pass's start takes (rows 0-2 the outward pass's, near
/// the vertex; rows 5-7 the inward pass's), reported apart. Selected by
/// their true loss, so the probability integral transforms are not flat for
/// them (they sit in the posterior's low tail) and are reported only; asserted:
/// the momentum at each end beats the Kalman fit's on these tracks (fewer more
/// than 10 % off: the Kalman fit errs low at the vertex end and high at the
/// last plane). A loss inside a pass's own start leaves that pass calibrated
/// at its far end (the start branches); a loss on the last rows a pass takes
/// is beyond what its remaining measurements show (the inward pass at the
/// vertex end, after a loss between the innermost rows): both fits keep most
/// of it there.
BOOST_AUTO_TEST_CASE(LargeLossesInsideAStart)
{
  const test::ChainBands thick{.x2X0 = 2e-2F, .xRho = 0.44F};
  const auto all = coverage<>(0.5, thick, true, 4000, 109);
  const auto subset = [&](const std::vector<double>& loss, const std::vector<double>& values) {
    std::vector<double> out;
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (loss[i] > 0.2) {
        out.push_back(values[i]);
      }
    }
    return out;
  };
  BOOST_TEST_MESSAGE("                       tracks  inward PIT      outward PIT     vertex end p/p_true: Kalman / GSF mode       last plane p/p_true: Kalman / GSF mode");
  BOOST_TEST_MESSAGE("                               mean 5-95 %     mean 5-95 %     median width >10 % off                       median width >10 % off");
  for (const auto& [label, loss] : {std::pair<const char*, const std::vector<double>*>{"all", nullptr}, {"lost > 20 % in rows 0-2", &all.innerLoss}, {"lost > 20 % in rows 5-7", &all.outerLoss}}) {
    const auto pick = [&, selected = loss](const std::vector<double>& values) { return selected == nullptr ? values : subset(*selected, values); };
    const auto pit = pick(all.pit);
    const auto outwardPit = pick(all.outwardPit);
    const auto kalman = pick(all.kalmanRatio);
    const auto mode = pick(all.modeRatio);
    const auto outwardKalman = pick(all.outwardKalmanRatio);
    const auto outwardMode = pick(all.outwardModeRatio);
    const auto row = [&](const std::vector<double>& r) {
      const auto [median, width] = medianWidth(r);
      return fmt::format("{:.3f} {:.3f} {:4.1f} %", median, width, 100. * Coverage::offOf(r));
    };
    BOOST_TEST_MESSAGE(fmt::format("{:<24} {:5d}  {:.3f} {:4.1f} %    {:.3f} {:4.1f} %    {} / {}    {} / {}", label, pit.size(), Coverage::meanOf(pit), 100. * Coverage::tailsOf(pit),
                                   Coverage::meanOf(outwardPit), 100. * Coverage::tailsOf(outwardPit), row(kalman), row(mode), row(outwardKalman), row(outwardMode)));
    BOOST_TEST_CONTEXT(label)
    {
      BOOST_TEST(pit.size() > 100U);
      BOOST_TEST(Coverage::offOf(mode) < Coverage::offOf(kalman));
      BOOST_TEST(Coverage::offOf(outwardMode) < Coverage::offOf(outwardKalman));
    }
  }
}

/// The reduction: K = 1, 4, one component per loss component (6) and the
/// default (12, two per loss component) against K = 24 on the same tracks,
/// per track, in the reference's standard deviations (the collapsed
/// vertex-end state) and in the momentum's mode, relative. The merge cost
/// reads q/p alone: what it gives up about the other parameters shows here.
/// Asserted on the default; one per loss component moves the mode by more
/// than a fifth of the resolution on more tracks than the quantile allows.
/// The default fits every track K 24 fits, but those radiated beyond the
/// mixture's reach (`kStrippedShare`), which are reported and left out. The
/// smaller K's lose a few more such, a single Gaussian more, reported per K
/// with their rows.
BOOST_AUTO_TEST_CASE(TheReductionConverges)
{
  const test::ChainBands thick{.x2X0 = 2e-2F, .xRho = 0.44F};
  ElectronChain chain;
  boost::random::mt19937 rng(110);
  constexpr std::int32_t kTracks = 300;
  constexpr auto kLayers = static_cast<std::int32_t>(ElectronChain::kLayers);
  // q/p 2: generateTracks's 1 / p at 0.5 GeV.
  const auto generated = generateTracks(chain, 0.5, thick, true, kTracks, rng);
  /// Per track and K: the parameters' |difference| / sigma, the mode's relative one.
  using Differences = std::array<double, kNBoundParams + 1>;
  struct Compared {
    bool reference = false;          ///< the K 24 fit converged: the track counts
    std::array<bool, 4> converged{}; ///< per K, its fit
    bool stripped = false;           ///< the default's did not, on a track beyond the mixture's reach
    std::array<Differences, 4> difference{};
  };
  std::vector<Compared> compared(generated.size());
  forEachTrack(generated.size(), [&](std::size_t track) {
    const auto* measurements = generated[track].measurements.data();
    auto& c = compared[track];
    const auto reference = fitGaussianSum<BetheHeitlerLoss, 24>(chain.propagator, *chain.tracking, thick, measurements, kLayers);
    if (reference.fit.status != PropagationStatus::kOk) {
      return;
    }
    c.reference = true;
    const auto compare = [&](std::uint32_t slot, const auto& gsf) {
      if (gsf.fit.status != PropagationStatus::kOk) {
        return;
      }
      c.converged[slot] = true;
      for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
        double d = static_cast<double>(gsf.fit.state.par[i]) - static_cast<double>(reference.fit.state.par[i]);
        if (i == kPhi) {
          math_utils::detail::bringToPMPi<double>(d);
        }
        c.difference[slot][i] = std::abs(d) / std::sqrt(static_cast<double>(reference.fit.state.variance(i)));
      }
      c.difference[slot][kNBoundParams] = std::abs(static_cast<double>(gsf.momentumMode / reference.momentumMode) - 1.);
    };
    compare(0, fitGaussianSum<BetheHeitlerLoss, 1>(chain.propagator, *chain.tracking, thick, measurements, kLayers));
    compare(1, fitGaussianSum<BetheHeitlerLoss, 4>(chain.propagator, *chain.tracking, thick, measurements, kLayers));
    compare(2, fitGaussianSum<BetheHeitlerLoss, BetheHeitlerLoss::kComponents>(chain.propagator, *chain.tracking, thick, measurements, kLayers));
    compare(3, fitGaussianSum(chain.propagator, *chain.tracking, thick, measurements, kLayers));
    c.stripped = !c.converged[3] && keptShare(generated[track]) < kStrippedShare;
  });
  std::array<std::array<std::vector<double>, kNBoundParams + 1>, 4> difference; // per K: the parameters, the mode
  std::int32_t stripped = 0;
  std::array<std::int32_t, 4> lost{}; // per K, the tracks K 24 fits and it does not
  for (const auto& c : compared) {
    if (!c.reference) {
      continue;
    }
    if (c.stripped) {
      ++stripped;
      continue;
    }
    BOOST_TEST(c.converged[3]);
    for (std::uint32_t slot = 0; slot < 4; ++slot) {
      if (!c.converged[slot]) {
        ++lost[slot];
        continue;
      }
      for (std::uint32_t i = 0; i <= kNBoundParams; ++i) {
        difference[slot][i].push_back(c.difference[slot][i]);
      }
    }
  }
  BOOST_TEST_MESSAGE(stripped << " track(s) radiated beyond the mixture's reach the default K loses, left out");
  BOOST_TEST_MESSAGE("against K 24, |difference| / sigma (median, 95 %) of loc0 loc1 phi theta q/p; the mode, relative");
  const std::int32_t ks[] = {1, 4, BetheHeitlerLoss::kComponents, BetheHeitlerLoss::kMixture};
  for (std::uint32_t slot = 0; slot < 4; ++slot) {
    std::string line = fmt::format("K {:2d}, {} lost:", ks[slot], lost[slot]);
    for (std::uint32_t i = 0; i <= kNBoundParams; ++i) {
      line += fmt::format("  {:.3f} {:.3f}", quantile(difference[slot][i], 0.5), quantile(difference[slot][i], 0.95));
    }
    BOOST_TEST_MESSAGE(line);
  }
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    BOOST_TEST_CONTEXT("the default K, parameter " << i) { BOOST_TEST(quantile(difference[3][i], 0.95) < 0.1); }
  }
  BOOST_TEST(quantile(difference[3][kNBoundParams], 0.95) < 0.02); // a fifth of the resolution here
}

BOOST_AUTO_TEST_CASE(TheMixtureCollapseAloneIsFinishMixtureWithoutTheMode)
{
  // finishMixture = collapseMixture, then the momentum's mode: the same
  // collapse to the bit, for callers that take no mode.
  GSFMixture<4> mixture;
  constexpr std::uint32_t kComponents = 3;
  mixture.size = kComponents;
  for (std::uint32_t k = 0; k < kComponents; ++k) {
    auto& component = mixture.components[k];
    component.logWeight = static_cast<Scalar>(-0.5 * k);
    component.state.par[kQOverP] = static_cast<Scalar>(1. + (0.2 * k));
    component.state.par[kPhi] = static_cast<Scalar>(0.1 * k);
    for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
      component.state.covAt(i, i) = static_cast<Scalar>(0.01 * (1 + i + k));
    }
    component.factors = factorCovariance(component.state.cov);
  }
  auto alone = mixture;
  BoundTrackState finished;
  BoundTrackState collapsed;
  Scalar mode = 0.F;
  detail::gsf::finishMixture(mixture, finished, mode);
  detail::gsf::collapseMixture(alone, collapsed);
  // One component: the finished state is the collapse's, bit for bit.
  BOOST_TEST(sameBitsEach(finished.par, collapsed.par));
  BOOST_TEST(sameBitsEach(finished.cov, collapsed.cov));
  BOOST_TEST(mode == detail::gsf::momentumModeOf(alone));
}

/// The momentum's mode of a mixture that measures no curvature: one Gaussian
/// in q/p of mean 0 and sigma s has the momentum density u^2 N(u; 0, s^2) in
/// u = q/p, whose maxima are at |u| = sqrt(2) s, the mode 1 / (sqrt(2) s).
BOOST_AUTO_TEST_CASE(ACentredComponentHasItsMomentumMode)
{
  GSFMixture<2> mixture;
  mixture.size = 1;
  auto& c = mixture.components[0];
  constexpr Scalar kSigma = 0.5F;
  c.logWeight = 0.F;
  c.state.par[kQOverP] = 0.F;
  c.state.cov[covIndex(kQOverP, kQOverP)] = kSigma * kSigma;
  const Scalar mode = detail::gsf::momentumModeOf(mixture);
  BOOST_TEST_MESSAGE("mode " << mode << ", expected " << 1. / (std::numbers::sqrt2 * static_cast<double>(kSigma)));
  BOOST_TEST(static_cast<double>(mode) == 1. / (std::numbers::sqrt2 * static_cast<double>(kSigma)), boost::test_tools::tolerance(1e-4));
}

/// Runnalls' reduction of a mixture with two equally light components beside
/// a heavy one (log weights 0, -120, -120, beyond float's linear range): the
/// two light ones, the cheapest pair, merge into one of their combined weight
/// and moments, the heavy one untouched.
BOOST_AUTO_TEST_CASE(TwoNegligibleComponentsMergeFirst)
{
  GSFMixture<3> from;
  from.size = 3;
  const std::array<Scalar, 3> logWeights{0.F, -120.F, -120.F};
  const std::array<Scalar, 3> means{1.F, 2.F, 2.2F};
  std::uint32_t k = 0;
  for (auto& c : from.components) {
    c.logWeight = logWeights[k];
    c.state.par[kQOverP] = means[k];
    for (auto& d : c.factors.diagonal) {
      d = 1e-2F;
    }
    ++k;
  }
  GSFMixture<2> to;
  detail::gsf::reduce(from, to);
  BOOST_REQUIRE(to.size == 2);
  // The heavy one first, as it was; the merged one at the light ones' mean.
  const auto& heavy = to.components[0].state.qOverP() < 1.5F ? to.components[0] : to.components[1];
  const auto& light = to.components[0].state.qOverP() < 1.5F ? to.components[1] : to.components[0];
  BOOST_TEST_MESSAGE("heavy q/p " << heavy.state.qOverP() << ", merged q/p " << light.state.qOverP() << ", log weight " << light.logWeight);
  BOOST_TEST(static_cast<double>(light.state.qOverP()) == 2.1, boost::test_tools::tolerance(1e-5));
}

/// Two components of one weight and mean whose variances differ by 1e-4
/// relatively cost little to merge, more than an identical pair and less
/// than a pair whose variances differ by 10 %: their cost, of the square of
/// that difference, survives float rounding.
BOOST_AUTO_TEST_CASE(NearlyEqualComponentsHaveTheirMergeCost)
{
  const Scalar identical = detail::gsf::logMergeCost(0.F, 1.F, 1e-4F, 0.F, 1.F, 1e-4F);
  const Scalar near = detail::gsf::logMergeCost(0.F, 1.F, 1e-4F, 0.F, 1.F, 1.0001e-4F);
  const Scalar far = detail::gsf::logMergeCost(0.F, 1.F, 1e-4F, 0.F, 1.F, 1.1e-4F);
  BOOST_TEST_MESSAGE("log costs: identical " << identical << ", 1e-4 apart " << near << ", 10 % apart " << far);
  BOOST_TEST(near > identical);
  BOOST_TEST(near < far);
}

} // namespace o2::gtrk

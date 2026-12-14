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

/// \file testFitTruth.cxx
/// \brief The truth the fit tests are held to (TruthPhysics.h,
///        TruthTransport.h), held itself to independent references: PDG's
///        stopping powers, its spectrum's moments, the fit's helix in vacuum.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK Fit Truth
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "BandMaterial.h"
#include "PullStatistics.h"
#include "ToyBarrel8.h"
#include "TruthDetector.h"
#include "TruthPhysics.h"
#include "TruthTransport.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>
#include <fmt/format.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace o2::gtrk
{
namespace
{

using namespace test::truth;

constexpr double kMuonMass = 0.10565839;

/// PDG's muon ionization dE/dx [MeV cm^2/g] (Atomic and Nuclear Properties,
/// 2024) at kinetic energies 10, 20, 50, 100, 200, 500, 1000, 2000, 5000 and
/// 10000 MeV.
constexpr std::array<double, 10> kKinetic{10., 20., 50., 100., 200., 500., 1000., 2000., 5000., 10000.};
struct Reference {
  const char* name;
  Medium medium;
  std::array<double, 10> dedx;
};
const std::array<Reference, 5> kReferences{{
  {.name = "Si", .medium = kSilicon, .dedx = {6.363, 3.912, 2.345, 1.849, 1.678, 1.703, 1.803, 1.922, 2.074, 2.177}},
  {.name = "Be", .medium = kBeryllium, .dedx = {6.491, 3.945, 2.333, 1.818, 1.622, 1.613, 1.685, 1.774, 1.888, 1.969}},
  {.name = "C", .medium = kCarbon, .dedx = {7.117, 4.332, 2.564, 1.994, 1.778, 1.771, 1.855, 1.961, 2.102, 2.200}},
  {.name = "water", .medium = kWater, .dedx = {7.902, 4.817, 2.867, 2.256, 2.015, 2.005, 2.098, 2.216, 2.373, 2.482}},
  {.name = "polyimide", .medium = kPolyimide, .dedx = {7.299, 4.449, 2.648, 2.074, 1.851, 1.843, 1.929, 2.038, 2.182, 2.282}},
}};

using Barrel = detectors::ToyBarrel8;

/// ToyBarrel8's material: at each layer's radius r a silicon sensor
/// [r - 50 um, r + 50 um] and a carbon support [r + 60 um, r + 360 um],
/// |z| <= 5 cm; a beryllium beam pipe [1.0, 1.05] cm.
AnalyticDetector barrelDetector()
{
  AnalyticDetector detector;
  detector.volumes.push_back({.rMin = 1.0, .rMax = 1.05, .zMin = -5., .zMax = 5., .medium = kBeryllium});
  for (const auto& spec : Barrel::barrelSpecs) {
    detector.volumes.push_back({.rMin = spec.r - 0.005, .rMax = spec.r + 0.005, .zMin = -5., .zMax = 5., .medium = kSilicon});
    detector.volumes.push_back({.rMin = spec.r + 0.006, .rMax = spec.r + 0.036, .zMin = -5., .zMax = 5., .medium = kCarbon});
  }
  return detector;
}

/// Each layer's sensor range.
std::vector<std::pair<SensorID, SensorID>> barrelLayers()
{
  std::vector<std::pair<SensorID, SensorID>> layers;
  layers.reserve(Barrel::barrelSpecs.size());
  for (LayerID l = 0; l < static_cast<LayerID>(Barrel::barrelSpecs.size()); ++l) {
    layers.emplace_back(firstSensorOfLayer<Barrel>(l), firstSensorOfLayer<Barrel>(static_cast<LayerID>(l + 1)));
  }
  return layers;
}

/// The truth's mean loss over \a xRho [g/cm^2] from momentum \a p, along
/// the momentum (\a xRho > 0) or against it: dT/dx = -+S(T) by fourth-order
/// Runge-Kutta in 4000 steps. The momentum after, 0 if it stopped.
double truthMomentumAfter(const Medium& medium, const Particle& particle, double p, double xRho)
{
  constexpr std::int32_t kSteps = 4000;
  const double h = std::abs(xRho) / kSteps;
  const double sign = xRho > 0. ? -1. : 1.;
  const auto momentumOf = [&](double t) { return std::sqrt(t * (t + (2. * particle.mass))); };
  const auto rate = [&](double t) { return t > 0. ? sign * stoppingPower(medium, particle, momentumOf(t)) : 0.; };
  double t = kinematicsOf(particle, p).kinetic;
  for (std::int32_t i = 0; i < kSteps; ++i) {
    const double k1 = rate(t);
    const double k2 = rate(t + (0.5 * h * k1));
    const double k3 = rate(t + (0.5 * h * k2));
    const double k4 = rate(t + (h * k3));
    t += h * (k1 + (2. * k2) + (2. * k3) + k4) / 6.;
    if (!(t > 0.)) {
      return 0.;
    }
  }
  return momentumOf(t);
}

/// The heavy species and momenta the loss tests take: a slow pion, a kaon, a
/// proton, a deuteron and 3He.
struct LossCase {
  Species species;
  double p;
  double xRho;
};
constexpr std::array<LossCase, 6> kLossCases{{
  {.species = Species::kPion, .p = 0.1, .xRho = 0.1},
  {.species = Species::kPion, .p = 0.1, .xRho = 0.44},
  {.species = Species::kKaon, .p = 0.4, .xRho = 0.44},
  {.species = Species::kProton, .p = 0.3, .xRho = 0.44},
  {.species = Species::kDeuteron, .p = 0.6, .xRho = 0.44},
  {.species = Species::kHelium3, .p = 2., .xRho = 0.44},
}};

} // namespace

/// Bethe's mean loss with the full maximum transfer and Sternheimer's density
/// effect against PDG's muon tables, which add the shell, Barkas and Bloch
/// corrections: within 1 % from 50 MeV, within 3 % at 10 and 20 MeV, where
/// the shell correction grows.
BOOST_AUTO_TEST_CASE(TheStoppingPowerIsPDGs)
{
  const Particle muon{.mass = kMuonMass, .charge = 1., .collisions = Collisions::kHeavy};
  for (const auto& reference : kReferences) {
    std::string line = fmt::format("{:10s}", reference.name);
    for (std::uint32_t i = 0; i < kKinetic.size(); ++i) {
      const double t = kKinetic[i] * 1e-3;
      const double p = std::sqrt(t * (t + (2. * kMuonMass)));
      const double ours = stoppingPower(reference.medium, muon, p) * 1e3;
      const double ratio = ours / reference.dedx[i];
      line += fmt::format(" {:.4f}", ratio);
      BOOST_TEST_CONTEXT(reference.name << " at T " << kKinetic[i] << " MeV: " << ours << " against " << reference.dedx[i])
      {
        BOOST_TEST(std::abs(ratio - 1.) < (kKinetic[i] < 50. ? 0.03 : 0.01));
      }
    }
    BOOST_TEST_MESSAGE(line);
  }
}

/// A step's loss drawn from the spectrum (`drawLoss`) has the spectrum's
/// mean (Bethe's) and variance (C Tmax (1 - beta^2 / 2)): a 0.3 GeV proton
/// and a 0.5 GeV pion through 100 um of silicon, each within its statistical
/// error.
BOOST_AUTO_TEST_CASE(TheDrawnLossHasTheSpectrumsMoments)
{
  boost::random::mt19937_64 rng(2101);
  for (const auto& [particle, p] : {std::pair{Particle{.mass = 0.938272, .charge = 1.}, 0.3}, std::pair{Particle{.mass = 0.13957, .charge = 1.}, 0.5}}) {
    const double xRho = kSilicon.density * 0.01;
    const auto spectrum = heavySpectrum(kSilicon, particle, p, xRho, 10. * kSilicon.meanExcitation);
    constexpr std::int32_t kDraws = 400000;
    double sum = 0.;
    double square = 0.;
    for (std::int32_t i = 0; i < kDraws; ++i) {
      const double loss = drawLoss(spectrum, rng);
      sum += loss;
      square += loss * loss;
    }
    const double mean = sum / kDraws;
    const double variance = (square / kDraws) - (mean * mean);
    BOOST_TEST_MESSAGE(fmt::format("mass {} GeV at {} GeV: mean {:.4e} ({:.4e}), variance {:.4e} ({:.4e}), hard transfers per draw {:.2f}", particle.mass, p, mean, spectrum.mean, variance, spectrum.variance, spectrum.hardCount));
    BOOST_TEST(std::abs(mean - spectrum.mean) < 5. * std::sqrt(spectrum.variance / kDraws));
    // The variance's estimate is slow for a spectrum reaching Tmax: its
    // standard error is sqrt((k4 + 2 variance^2) / N), the fourth cumulant
    // k4 = C Tmax^3 (1/3 - beta^2 / 4) the transfers' integral of T^4 -- 0.3 %
    // of the variance for the proton, 7.7 % for the pion, whose rare transfers
    // near its 13 MeV Tmax carry it. Within 5 of them, as the mean.
    const double cumulant4 = spectrum.c * spectrum.tmax * spectrum.tmax * spectrum.tmax * ((1. / 3.) - (spectrum.beta2 / 4.));
    const double varianceError = std::sqrt((cumulant4 + (2. * spectrum.variance * spectrum.variance)) / kDraws);
    BOOST_TEST(std::abs(variance - spectrum.variance) < 5. * varianceError);
  }
}

/// Without material the truth's helix is the fit's: from layer 0 of
/// ToyBarrel8, both charges and three momenta, every later crossing's
/// position within 1e-4 cm and direction within 1e-5 of the fit's
/// propagation from the true state on the first sensor.
BOOST_AUTO_TEST_CASE(TheHelixInVacuumIsTheFits)
{
  const Geometry<Barrel> geometry = toyGeometry<Barrel>();
  const auto tracking = std::make_unique<TrackingGeometry<Barrel>>(geometry);
  const AnalyticDetector nothing;
  Settings settings;
  settings.physics = {.collisions = false, .fluctuations = false, .scattering = false, .radiation = false};
  const auto layers = barrelLayers();
  boost::random::mt19937_64 rng(2102);
  const Propagator prop;
  for (const double charge : {1., -1.}) {
    for (const double pt : {0.15, 0.5, 2.}) {
      Transport transport(nothing, Particle{.mass = 0.13957, .charge = charge}, settings);
      State start;
      start.x = {0., 0., 0.};
      start.p = {pt * std::cos(0.3), pt * std::sin(0.3), 0.05 * pt};
      std::vector<Hit> hits;
      BOOST_REQUIRE(transport.chain(start, *tracking, layers, hits, rng));
      const auto first = boundOf(hits[0], charge);
      BoundTrackState state{};
      for (std::uint32_t i = 0; i < 5; ++i) {
        state.par[i] = static_cast<Scalar>(first[i]);
      }
      state.surface = hits[0].sensor;
      for (std::uint32_t k = 1; k < hits.size(); ++k) {
        const auto& from = tracking->surface(hits[k - 1].sensor);
        const auto& to = tracking->surface(hits[k].sensor);
        BOOST_REQUIRE(propagate(prop, state, from, to, PropagationDirection::kForward).status == PropagationStatus::kOk);
        const auto truth = boundOf(hits[k], charge);
        BOOST_TEST_CONTEXT("charge " << charge << ", pT " << pt << ", layer " << k)
        {
          BOOST_TEST(std::abs(static_cast<double>(state.loc0()) - truth[0]) < 1e-4);
          BOOST_TEST(std::abs(static_cast<double>(state.loc1()) - truth[1]) < 1e-4);
          BOOST_TEST(std::abs(static_cast<double>(state.phi()) - truth[2]) < 1e-5);
          BOOST_TEST(std::abs(static_cast<double>(state.theta()) - truth[3]) < 1e-5);
        }
      }
    }
  }
}

/// The Kalman fit (`fitMeasurements`) of tracks the truth carries through
/// ToyBarrel8's material (`barrelDetector`), its link material filled from
/// the same detector: the pulls at the innermost (the inward pass) and the
/// outermost measurement (the outward pass), per charge and charge-aligned.
/// Each species and charge on its own thread with its own seed, the checks
/// on this one.
///
/// A pull's mean and width - 1 are each within five of their standard
/// errors (`standardErrorsOf`, from the sample's own moments, its tails
/// included) of zero, or of their known offset: where the fit's loss, its
/// straggling and its steps' material differ from the truth's, the pulls are
/// off, by up to 0.25 at low momentum and by 0.02 to 0.06 in many places,
/// those `kGaps`. Each is within five standard errors of its size, which
/// guards it against growing without failing on its scatter: one of the 160
/// checks fails by chance about once in ten thousand samples.
BOOST_AUTO_TEST_CASE(TheKalmanFitOnTheTruth)
{
  const Geometry<Barrel> geometry = toyGeometry<Barrel>();
  const auto tracking = std::make_unique<TrackingGeometry<Barrel>>(geometry);
  const auto detector = barrelDetector();
  fillFromMedium(tracking->material(), detector);
  const auto layers = barrelLayers();
  constexpr double kSigma = 5e-4;
  constexpr std::int32_t kTracks = 2000;
  constexpr std::array<const char*, kNBoundParams> kNames{"loc0", "loc1", "phi", "theta", "q/p"};
  struct Configuration {
    Species species;
    double p;
    double sign;
  };
  struct Outcome {
    std::string line;
    std::array<std::array<test::pulls::Moments, kNBoundParams>, 2> pulls{};         ///< innermost, outermost
    std::array<std::array<test::pulls::StandardErrors, kNBoundParams>, 2> errors{}; ///< theirs
    std::int32_t failed = 0;
    std::int32_t lost = 0;
  };
  /// A pull moment the fit misses, for either charge: its offset (the mean,
  /// or the width - 1) in magnitude, the larger of the two charges' averages
  /// over 20 seeds, rounded up; the seed-to-seed scatter is the standard
  /// error's. Those at least four of the 20-seed average's own standard
  /// errors from zero.
  struct Gap {
    Species species;
    double p;
    std::uint32_t where; ///< 0 innermost, 1 outermost
    std::uint32_t parameter;
    bool width;
    double size;
  };
  constexpr std::array<Gap, 18> kGaps{{
    // The 0.1 GeV pion: the inward pass's theta pulls grow tails (its steps'
    // scattering at the fit's momentum), the outward pass's q/p is biased
    // against the charge (the loss).
    {.species = Species::kPion, .p = 0.1, .where = 0U, .parameter = kTheta, .width = true, .size = 0.23},
    {.species = Species::kPion, .p = 0.1, .where = 1U, .parameter = kQOverP, .width = false, .size = 0.08},
    // The 0.3 GeV proton (beta 0.3): the inward pass's theta and q/p widen
    // (the straggling), the outward pass's phi and q/p are biased (the loss
    // and its bend).
    {.species = Species::kProton, .p = 0.3, .where = 0U, .parameter = kTheta, .width = true, .size = 0.06},
    {.species = Species::kProton, .p = 0.3, .where = 0U, .parameter = kQOverP, .width = true, .size = 0.07},
    {.species = Species::kProton, .p = 0.3, .where = 1U, .parameter = kPhi, .width = false, .size = 0.09},
    {.species = Species::kProton, .p = 0.3, .where = 1U, .parameter = kQOverP, .width = false, .size = 0.24},
    // Smaller, a few % of a standard deviation: the same causes, and 3He's
    // q/p biased against its charge at both ends (its loss).
    {.species = Species::kPion, .p = 0.1, .where = 1U, .parameter = kPhi, .width = false, .size = 0.03},
    {.species = Species::kPion, .p = 0.5, .where = 0U, .parameter = kQOverP, .width = false, .size = 0.03},
    {.species = Species::kPion, .p = 0.5, .where = 1U, .parameter = kQOverP, .width = false, .size = 0.03},
    {.species = Species::kProton, .p = 0.3, .where = 0U, .parameter = kLoc1, .width = false, .size = 0.02},
    {.species = Species::kProton, .p = 0.3, .where = 0U, .parameter = kPhi, .width = false, .size = 0.04},
    {.species = Species::kProton, .p = 0.3, .where = 0U, .parameter = kPhi, .width = true, .size = 0.03},
    {.species = Species::kProton, .p = 0.3, .where = 0U, .parameter = kQOverP, .width = false, .size = 0.03},
    {.species = Species::kProton, .p = 0.3, .where = 1U, .parameter = kTheta, .width = true, .size = 0.03},
    {.species = Species::kHelium3, .p = 2., .where = 0U, .parameter = kQOverP, .width = false, .size = 0.05},
    {.species = Species::kHelium3, .p = 2., .where = 0U, .parameter = kQOverP, .width = true, .size = 0.02},
    {.species = Species::kHelium3, .p = 2., .where = 1U, .parameter = kQOverP, .width = false, .size = 0.06},
    {.species = Species::kHelium3, .p = 2., .where = 1U, .parameter = kQOverP, .width = true, .size = 0.02},
  }};
  const auto gapOf = [&](Species species, double p, std::uint32_t where, std::uint32_t parameter, bool width) -> std::optional<double> {
    for (const auto& gap : kGaps) {
      if (gap.species == species && exactlyEqual(gap.p, p) && gap.where == where && gap.parameter == parameter && gap.width == width) {
        return gap.size;
      }
    }
    return std::nullopt;
  };
  std::vector<Configuration> configurations;
  for (const auto& [species, p] : {std::pair{Species::kPion, 0.1}, std::pair{Species::kPion, 0.5}, std::pair{Species::kProton, 0.3}, std::pair{Species::kHelium3, 2.}}) {
    for (const double sign : {1., -1.}) {
      configurations.push_back({.species = species, .p = p, .sign = sign});
    }
  }
  std::vector<Outcome> outcomes(configurations.size());
  const auto runConfiguration = [&](std::size_t index) {
    const auto& [species, p, sign] = configurations[index];
    auto& out = outcomes[index];
    boost::random::mt19937_64 rng(2103U + index);
    const boost::random::uniform_real_distribution<double> azimuth(0., 2. * std::numbers::pi);
    Propagator prop;
    prop.setSpecies(species);
    const Particle particle{.mass = static_cast<double>(prop.massGeV), .charge = sign * static_cast<double>(prop.absCharge)};
    Transport transport(detector, particle, Settings{});
    std::array<std::vector<double>, kNBoundParams> inner;
    std::array<std::vector<double>, kNBoundParams> outer;
    std::vector<double> residual;
    for (std::int32_t track = 0; track < kTracks; ++track) {
      const double phi = azimuth(rng);
      const double theta = 1.55;
      State start;
      start.p = {p * std::sin(theta) * std::cos(phi), p * std::sin(theta) * std::sin(phi), p * std::cos(theta)};
      std::vector<Hit> hits;
      if (!transport.chain(start, *tracking, layers, hits, rng)) {
        ++out.lost;
        continue;
      }
      std::vector<Measurement> measurements;
      measurements.reserve(hits.size());
      for (std::uint32_t i = 0; i < hits.size(); ++i) {
        measurements.push_back(measurementOf(hits[i], kSigma, i, rng));
      }
      const auto fit = fitMeasurements(prop, *tracking, detail::LinkSteps{}, measurements.data(), static_cast<std::int32_t>(measurements.size()));
      if (fit.status != PropagationStatus::kOk) {
        ++out.failed;
        continue;
      }
      const auto first = boundOf(hits.front(), particle.charge);
      const auto last = boundOf(hits.back(), particle.charge);
      for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
        inner[i].push_back(test::pulls::pullOf(fit.state, i, first[i]));
        outer[i].push_back(test::pulls::pullOf(fit.outwardState, i, last[i]));
      }
      residual.push_back(static_cast<double>(fit.state.qOverP()) / first[kQOverP] - 1.);
    }
    out.line = fmt::format("{} {} at {} GeV: {} fitted, {} failed, {} lost; innermost", nameOf(species), sign > 0. ? "+" : "-", p, inner[0].size(), out.failed, out.lost);
    for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
      out.pulls[0][i] = test::pulls::momentsOf(inner[i]);
      out.errors[0][i] = test::pulls::standardErrorsOf(inner[i]);
      out.line += fmt::format("  {} {:+.3f} {:.3f}", kNames[i], out.pulls[0][i].mean, out.pulls[0][i].width);
    }
    out.line += "; outermost";
    for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
      out.pulls[1][i] = test::pulls::momentsOf(outer[i]);
      out.errors[1][i] = test::pulls::standardErrorsOf(outer[i]);
      out.line += fmt::format("  {} {:+.3f} {:.3f}", kNames[i], out.pulls[1][i].mean, out.pulls[1][i].width);
    }
    const auto r = test::pulls::momentsOf(residual);
    out.line += fmt::format("; (q/p) / truth - 1 at the innermost {:+.4f} +- {:.4f}", r.mean, r.width);
  };
  {
    std::vector<std::jthread> threads;
    threads.reserve(configurations.size());
    for (std::size_t index = 0; index < configurations.size(); ++index) {
      threads.emplace_back(runConfiguration, index);
    }
  }
  for (std::size_t index = 0; index < configurations.size(); ++index) {
    const auto& [species, p, sign] = configurations[index];
    const auto& out = outcomes[index];
    BOOST_TEST_MESSAGE(out.line);
    for (std::uint32_t where = 0; where < 2U; ++where) {
      for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
        const auto& m = out.pulls[where][i];
        const auto& e = out.errors[where][i];
        for (const bool width : {false, true}) {
          const double offset = width ? m.width - 1. : m.mean;
          const double error = width ? e.width : e.mean;
          const auto gap = gapOf(species, p, where, i, width);
          BOOST_TEST_CONTEXT(nameOf(species) << (sign > 0. ? "+" : "-") << " at " << p << " GeV, " << (where == 0U ? "innermost " : "outermost ") << kNames[i] << " pull " << (width ? "width - 1 " : "mean ") << offset << " +- " << error << (gap ? " (a gap of " : "") << gap.value_or(0.) << (gap ? ")" : ""))
          {
            BOOST_TEST(std::abs(offset) < gap.value_or(0.) + (5. * error));
          }
        }
      }
    }
    // A fit failure is rare (none to two in 2000); the truth loses about
    // 1.5 % of the 0.1 GeV pions (stopped, looping or past a sensor), the
    // others' none to two.
    BOOST_TEST(out.failed < kTracks / 200);
    BOOST_TEST(out.lost < kTracks / 20);
  }
}

/// The fit's loss over a step (`energyLoss`) in silicon, against the
/// truth's integrated through it: within 0.5 % of the loss.
/// Fails while the loss is O2's sub-stepped Bethe-Bloch with the heavy
/// particle's transfer limit: 3 checks.
BOOST_AUTO_TEST_CASE(TheFitsLossInSiliconIsTheTruths, *boost::unit_test::expected_failures(3))
{
  for (const auto& c : kLossCases) {
    Propagator prop;
    prop.setSpecies(c.species);
    const Particle particle{.mass = static_cast<double>(prop.massGeV), .charge = static_cast<double>(prop.absCharge)};
    const double truthAfter = truthMomentumAfter(kSilicon, particle, c.p, c.xRho);
    const auto loss = energyLoss(static_cast<Scalar>(particle.charge / c.p), prop.massGeV, prop.absCharge, static_cast<Scalar>(-c.xRho));
    BOOST_REQUIRE(loss.ok);
    const double fitAfter = c.p / static_cast<double>(loss.momentumScale);
    const double ratio = (c.p - fitAfter) / (c.p - truthAfter);
    BOOST_TEST_MESSAGE(fmt::format("{} at {} GeV through {} g/cm^2: momentum lost, fit over truth {:.4f}", nameOf(c.species), c.p, c.xRho, ratio));
    BOOST_TEST_CONTEXT(nameOf(c.species) << " at " << c.p << " GeV through " << c.xRho << " g/cm^2") { BOOST_TEST(std::abs(ratio - 1.) < 5e-3); }
  }
}

/// A step's loss along the momentum, then its regain against it over the
/// same material, gives the momentum back: within 1e-4 of the loss.
/// Fails while each sub-step takes dE/dx at its start, either way: 6 checks.
BOOST_AUTO_TEST_CASE(TheRegainUndoesTheLoss, *boost::unit_test::expected_failures(6))
{
  for (const auto& c : kLossCases) {
    Propagator prop;
    prop.setSpecies(c.species);
    const auto qOverP = static_cast<Scalar>(static_cast<double>(prop.absCharge) / c.p);
    const auto out = energyLoss(qOverP, prop.massGeV, prop.absCharge, static_cast<Scalar>(-c.xRho));
    BOOST_REQUIRE(out.ok);
    const Scalar after = qOverP * out.momentumScale;
    const auto back = energyLoss(after, prop.massGeV, prop.absCharge, static_cast<Scalar>(c.xRho));
    BOOST_REQUIRE(back.ok);
    const double lost = 1. - (1. / static_cast<double>(out.momentumScale));
    const double returned = static_cast<double>(after * back.momentumScale / qOverP) - 1.;
    BOOST_TEST_MESSAGE(fmt::format("{} at {} GeV through {} g/cm^2: momentum lost {:.4f}, the round trip's error over it {:+.2e}", nameOf(c.species), c.p, c.xRho, lost, returned / lost));
    BOOST_TEST_CONTEXT(nameOf(c.species) << " at " << c.p << " GeV through " << c.xRho << " g/cm^2") { BOOST_TEST(std::abs(returned / lost) < 1e-4); }
  }
}

/// A particle that has not the momentum to cross a step stops in it: 3He at
/// 30 MeV/c through 10 um of silicon has a range far shorter.
/// Fails while Bethe's bracket is clamped to no loss below its domain.
BOOST_AUTO_TEST_CASE(ASlowNucleusStopsInItsStep, *boost::unit_test::expected_failures(1))
{
  Propagator prop;
  prop.setSpecies(Species::kHelium3);
  const auto loss = energyLoss(prop.absCharge / 0.03F, prop.massGeV, prop.absCharge, static_cast<Scalar>(-kSilicon.density * 1e-3));
  BOOST_TEST_MESSAGE(fmt::format("3He at 30 MeV/c through 10 um of silicon: ok {}, momentum scale {}", loss.ok, loss.momentumScale));
  BOOST_TEST(!loss.ok);
}

/// An electron's collision loss over a step against the truth's (Berger and
/// Seltzer's): within 0.5 %.
/// Fails while an electron takes the heavy particle's formula: 5 checks.
BOOST_AUTO_TEST_CASE(TheElectronsLossIsMollers, *boost::unit_test::expected_failures(5))
{
  for (const double p : {0.02, 0.1, 0.3, 1., 5.}) {
    const Particle electron{.mass = kElectronMass, .charge = -1., .collisions = Collisions::kElectron};
    constexpr double kXRho = 0.044;
    const double truthAfter = truthMomentumAfter(kSilicon, electron, p, kXRho);
    const auto loss = energyLoss(static_cast<Scalar>(-1. / p), static_cast<Scalar>(kElectronMass), 1.F, static_cast<Scalar>(-kXRho));
    BOOST_REQUIRE(loss.ok);
    const double ratio = (p - (p / static_cast<double>(loss.momentumScale))) / (p - truthAfter);
    BOOST_TEST_MESSAGE(fmt::format("electron at {} GeV through {} g/cm^2: collision loss, fit over truth {:.4f}", p, kXRho, ratio));
    BOOST_TEST_CONTEXT("electron at " << p << " GeV") { BOOST_TEST(std::abs(ratio - 1.) < 5e-3); }
  }
}

/// The straggling a step adds to q/p (`EnergyLoss::varQOverP`) against the
/// variance of the truth's spectrum over the step, carried to q/p: the
/// standard deviations within 5 %.
/// Fails while the straggling is O2's 0.0007 sqrt(dE): 6 checks.
BOOST_AUTO_TEST_CASE(TheStragglingIsTheSpectrums, *boost::unit_test::expected_failures(6))
{
  for (const auto& c : kLossCases) {
    Propagator prop;
    prop.setSpecies(c.species);
    const Particle particle{.mass = static_cast<double>(prop.massGeV), .charge = static_cast<double>(prop.absCharge)};
    const auto spectrum = heavySpectrum(kSilicon, particle, c.p, c.xRho, kSilicon.meanExcitation * 10.);
    // d(q/p) / dE = -|q| E / p^3, at the step's start (a thin step).
    const double energy = std::hypot(c.p, particle.mass);
    const double truth = particle.charge * energy / (c.p * c.p * c.p) * std::sqrt(spectrum.variance);
    const auto loss = energyLoss(static_cast<Scalar>(particle.charge / c.p), prop.massGeV, prop.absCharge, static_cast<Scalar>(-c.xRho));
    BOOST_REQUIRE(loss.ok);
    const double ratio = std::sqrt(static_cast<double>(loss.varQOverP)) / truth;
    BOOST_TEST_MESSAGE(fmt::format("{} at {} GeV through {} g/cm^2: q/p straggling sigma, fit over the spectrum's {:.3f}", nameOf(c.species), c.p, c.xRho, ratio));
    BOOST_TEST_CONTEXT(nameOf(c.species) << " at " << c.p << " GeV through " << c.xRho << " g/cm^2") { BOOST_TEST(std::abs(ratio - 1.) < 0.05); }
  }
}

/// The prediction through a lossy gap is the particle's mean path: a 0.1 GeV
/// pion through ToyBarrel8 with a silicon foam (0.2 g/cm^3) filling the gap
/// between layers 3 and 4, the truth with its mean loss alone; the fit's
/// prediction on layer 4 from the true state on layer 3, linearised about the
/// true q/p, against the truth there: loc0 within 0.5 um, q/p within 2e-4.
/// Fails while the gap's loss is taken half at each end of the step, which
/// bends the step by half again the loss's sagitta: 1 check.
BOOST_AUTO_TEST_CASE(ThePredictionThroughALossyGapIsTheMeanPath, *boost::unit_test::expected_failures(1))
{
  const Geometry<Barrel> geometry = toyGeometry<Barrel>();
  const auto tracking = std::make_unique<TrackingGeometry<Barrel>>(geometry);
  AnalyticDetector detector;
  Medium foam = kSilicon;
  foam.density = 0.2;
  detector.volumes.push_back({.rMin = 8.1, .rMax = 9.9, .zMin = -5., .zMax = 5., .medium = foam});
  fillFromMedium(tracking->material(), detector);
  Settings settings;
  settings.physics = {.collisions = true, .fluctuations = false, .scattering = false, .radiation = false};
  const Propagator prop;
  const Particle particle{.mass = static_cast<double>(prop.massGeV), .charge = 1.};
  Transport transport(detector, particle, settings);
  State start;
  constexpr double kMomentum = 0.1;
  start.p = {kMomentum * std::sin(1.55) * std::cos(0.2), kMomentum * std::sin(1.55) * std::sin(0.2), kMomentum * std::cos(1.55)};
  std::vector<Hit> hits;
  boost::random::mt19937_64 rng(2104);
  BOOST_REQUIRE(transport.chain(start, *tracking, barrelLayers(), hits, rng));
  const auto from = boundOf(hits[3], particle.charge);
  const auto to = boundOf(hits[4], particle.charge);
  BoundTrackState state{};
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    state.par[i] = static_cast<Scalar>(from[i]);
  }
  state.surface = hits[3].sensor;
  Measurement measurement{};
  measurement.surface = hits[4].sensor;
  Scalar reference = state.qOverP();
  SolenoidJacobian jacobian;
  StepNoise noise;
  BOOST_REQUIRE(detail::predictStep<false>(prop, *tracking, detail::LinkSteps{}, measurement, PropagationDirection::kForward, state, reference, jacobian, noise, 1.F) == PropagationStatus::kOk);
  const double loc0 = static_cast<double>(state.loc0()) - to[0];
  const double qOverP = (static_cast<double>(state.qOverP()) / to[kQOverP]) - 1.;
  BOOST_TEST_MESSAGE(fmt::format("momentum lost in the gap {:.4f}; predicted loc0 - truth {:+.2f} um, q/p / truth - 1 {:+.2e}", 1. - (from[kQOverP] / to[kQOverP]), 1e4 * loc0, qOverP));
  BOOST_TEST(std::abs(loc0) < 0.5e-4);
  BOOST_TEST(std::abs(qOverP) < 2e-4);
}

} // namespace o2::gtrk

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

/// \file TruthPhysics.h
/// \brief A charged particle's collisions with matter, written apart from the
///        fit's model (Material.h): the truth the fit tests are held to.
///
/// Nothing here is the fit's: the mean loss is Bethe's with the full maximum
/// energy transfer and Sternheimer's density effect for heavy particles and
/// Berger and Seltzer's for electrons and positrons, each material with its
/// own constants (PDG, Atomic and Nuclear Properties); a step's loss is drawn
/// from the free-electron spectrum of energy transfers -- the transfers below
/// a cut as their mean and a Gaussian of their variance, those above it one
/// by one -- so its mean and variance are the spectrum's, its tail Landau's;
/// the scattering is Highland's theta0 of the track's whole material,
/// spread over its steps in proportion to their x/X0; an electron's
/// bremsstrahlung keeps the energy fraction Bethe and Heitler give.
/// Everything in double, on the host.

#ifndef GTRK_TEST_TRUTHPHYSICS_H_
#define GTRK_TEST_TRUTHPHYSICS_H_

#include <boost/random/gamma_distribution.hpp>
#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/poisson_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace o2::gtrk::test::truth
{

/// The electron's mass [GeV].
inline constexpr double kElectronMass = 0.51099895e-3;
/// K = 4 pi N_A r_e^2 m_e c^2 [GeV cm^2 / g].
inline constexpr double kBetheK = 0.307075e-3;

/// A material's constants: density, Z/A, mean excitation energy, radiation
/// length, and Sternheimer's density-effect parameters a, k, x0, x1, Cbar,
/// delta0 (delta = delta0 10^(2 (x - x0)) below x0 for a conductor), x the
/// decimal logarithm of beta gamma.
struct Medium {
  double density = 0.;         ///< [g/cm^3]
  double zOverA = 0.;          ///< <Z/A>
  double meanExcitation = 0.;  ///< I [GeV]
  double radiationLength = 0.; ///< X0 [g/cm^2]
  double a = 0.;
  double k = 0.;
  double x0 = 0.;
  double x1 = 0.;
  double cBar = 0.;
  double delta0 = 0.;

  /// The radiation length in cm.
  [[nodiscard]] double radiationLengthCm() const { return radiationLength / density; }
};

/// PDG's constants (Atomic and Nuclear Properties, 2024).
inline constexpr Medium kSilicon{.density = 2.329, .zOverA = 14. / 28.0855, .meanExcitation = 173.0e-9, .radiationLength = 21.82, .a = 0.1492, .k = 3.2546, .x0 = 0.2015, .x1 = 2.8716, .cBar = 4.4355, .delta0 = 0.14};
inline constexpr Medium kBeryllium{.density = 1.848, .zOverA = 4. / 9.0121831, .meanExcitation = 63.7e-9, .radiationLength = 65.19, .a = 0.8039, .k = 2.4339, .x0 = 0.0592, .x1 = 1.6922, .cBar = 2.7847, .delta0 = 0.14};
inline constexpr Medium kCarbon{.density = 2.000, .zOverA = 6. / 12.0107, .meanExcitation = 78.0e-9, .radiationLength = 42.70, .a = 0.2024, .k = 3.0036, .x0 = -0.0351, .x1 = 2.4860, .cBar = 2.9925, .delta0 = 0.10};
inline constexpr Medium kWater{.density = 1.000, .zOverA = 0.55509, .meanExcitation = 79.7e-9, .radiationLength = 36.08, .a = 0.0912, .k = 3.4773, .x0 = 0.2400, .x1 = 2.8004, .cBar = 3.5017, .delta0 = 0.};
inline constexpr Medium kPolyimide{.density = 1.420, .zOverA = 0.51264, .meanExcitation = 79.6e-9, .radiationLength = 40.58, .a = 0.1597, .k = 3.1921, .x0 = 0.1509, .x1 = 2.5631, .cBar = 3.3497, .delta0 = 0.};

/// Which collision law a particle follows.
enum class Collisions : std::uint8_t {
  kHeavy,    ///< Bethe's, the transfers' spectrum the free-electron one
  kElectron, ///< Moller's
  kPositron, ///< Bhabha's
};

/// A particle: its mass [GeV], its charge [e] with sign, its collision law.
struct Particle {
  double mass = 0.;
  double charge = 1.;
  Collisions collisions = Collisions::kHeavy;
};

/// Sternheimer's density effect delta at \a betaGamma.
[[nodiscard]] inline double densityEffect(const Medium& m, double betaGamma)
{
  const double x = std::log10(betaGamma);
  const double ln10 = std::numbers::ln10;
  if (x >= m.x1) {
    return (2. * ln10 * x) - m.cBar;
  }
  if (x >= m.x0) {
    return (2. * ln10 * x) - m.cBar + (m.a * std::pow(m.x1 - x, m.k));
  }
  return m.delta0 * std::pow(10., 2. * (x - m.x0));
}

/// The largest energy a heavy particle of \a betaGamma and \a mass gives a
/// free electron at rest [GeV].
[[nodiscard]] inline double maxTransfer(double betaGamma, double mass)
{
  const double gamma = std::sqrt(1. + (betaGamma * betaGamma));
  const double r = kElectronMass / mass;
  return 2. * kElectronMass * betaGamma * betaGamma / (1. + (2. * gamma * r) + (r * r));
}

/// The kinematics at momentum \a p [GeV].
struct Kinematics {
  double betaGamma = 0.;
  double beta2 = 0.;
  double gamma = 0.;
  double kinetic = 0.; ///< T [GeV]
};

[[nodiscard]] inline Kinematics kinematicsOf(const Particle& particle, double p)
{
  Kinematics k;
  k.betaGamma = p / particle.mass;
  const double bg2 = k.betaGamma * k.betaGamma;
  k.beta2 = bg2 / (1. + bg2);
  k.gamma = std::sqrt(1. + bg2);
  k.kinetic = (p * p) / (std::sqrt((p * p) + (particle.mass * particle.mass)) + particle.mass);
  return k;
}

/// The mean collision stopping power [GeV cm^2 / g] of \a particle at
/// momentum \a p in \a m: Bethe's (PDG eq. 34.5) for a heavy particle,
/// Berger and Seltzer's (ICRU 37) for an electron or a positron.
[[nodiscard]] inline double stoppingPower(const Medium& m, const Particle& particle, double p)
{
  const auto k = kinematicsOf(particle, p);
  const double delta = densityEffect(m, k.betaGamma);
  const double z2 = particle.charge * particle.charge;
  if (particle.collisions == Collisions::kHeavy) {
    const double tmax = maxTransfer(k.betaGamma, particle.mass);
    const double bracket = (0.5 * std::log(2. * kElectronMass * k.betaGamma * k.betaGamma * tmax / (m.meanExcitation * m.meanExcitation))) - k.beta2 - (0.5 * delta);
    return kBetheK * z2 * m.zOverA / k.beta2 * bracket;
  }
  const double tau = k.kinetic / kElectronMass;
  const double iRel = m.meanExcitation / kElectronMass;
  double f = 0.;
  if (particle.collisions == Collisions::kElectron) {
    f = 1. - k.beta2 + ((((tau * tau) / 8.) - (((2. * tau) + 1.) * std::numbers::ln2)) / ((tau + 1.) * (tau + 1.)));
  } else {
    const double y = tau + 2.;
    f = (2. * std::numbers::ln2) - ((k.beta2 / 12.) * (23. + (14. / y) + (10. / (y * y)) + (4. / (y * y * y))));
  }
  const double bracket = std::log((tau * tau) * (tau + 2.) / (2. * iRel * iRel)) + f - delta;
  return 0.5 * kBetheK * m.zOverA / k.beta2 * bracket;
}

/// A heavy particle's energy transfers over \a xRho [g/cm^2] at fixed
/// kinematics: the free-electron spectrum dN/dT = C / T^2 (1 - beta^2 T /
/// Tmax), C = K/2 z^2 Z/A / beta^2 xRho, split at \a cut (`restricted`). Its
/// mean and variance are those of all transfers; `soft*` the part below the
/// cut, `hardCount` the mean number above it.
struct HeavySpectrum {
  double c = 0.;
  double tmax = 0.;
  double cut = 0.;
  double beta2 = 0.;
  double softMean = 0.;
  double softVariance = 0.;
  double hardCount = 0.;
  double mean = 0.;     ///< all transfers' mean: Bethe's loss
  double variance = 0.; ///< all transfers' variance: C Tmax (1 - beta^2 / 2)
};

[[nodiscard]] inline HeavySpectrum heavySpectrum(const Medium& m, const Particle& particle, double p, double xRho, double cut)
{
  const auto k = kinematicsOf(particle, p);
  HeavySpectrum s;
  s.beta2 = k.beta2;
  s.tmax = maxTransfer(k.betaGamma, particle.mass);
  s.cut = std::min(cut, s.tmax);
  s.c = 0.5 * kBetheK * particle.charge * particle.charge * m.zOverA / k.beta2 * xRho;
  s.mean = stoppingPower(m, particle, p) * xRho;
  // Above the cut: mean C (ln(Tmax / cut) - beta^2 (1 - cut / Tmax)); the
  // rest of Bethe's mean (PDG's restricted loss, eq. 34.12) below it.
  const double hardMean = s.c * (std::log(s.tmax / s.cut) - (k.beta2 * (1. - (s.cut / s.tmax))));
  s.softMean = s.mean - hardMean;
  s.softVariance = s.c * (s.cut - (k.beta2 * s.cut * s.cut / (2. * s.tmax)));
  s.hardCount = s.c * ((1. / s.cut) - (1. / s.tmax) - (k.beta2 / s.tmax * std::log(s.tmax / s.cut)));
  s.variance = s.c * s.tmax * (1. - (0.5 * k.beta2));
  return s;
}

/// One draw of the energy lost under \a spectrum [GeV]: the soft transfers'
/// mean and a Gaussian of their variance, and the hard ones, their number
/// Poisson's, each from 1 / T^2 on [cut, Tmax] kept with probability
/// 1 - beta^2 T / Tmax.
[[nodiscard]] inline double drawLoss(const HeavySpectrum& s, boost::random::mt19937_64& rng)
{
  boost::random::normal_distribution<double> gauss;
  const boost::random::uniform_real_distribution<double> uniform;
  double loss = s.softMean + (std::sqrt(s.softVariance) * gauss(rng));
  if (s.hardCount > 0.) {
    // The count of all draws from 1 / T^2, each kept as above: Poisson with
    // the mean of the unthinned spectrum.
    const double unthinned = s.c * ((1. / s.cut) - (1. / s.tmax));
    const boost::random::poisson_distribution<std::int64_t, double> count(unthinned);
    for (std::int64_t n = count(rng); n > 0; --n) {
      const double u = uniform(rng);
      const double t = s.cut * s.tmax / (s.tmax - (u * (s.tmax - s.cut)));
      if (uniform(rng) < 1. - (s.beta2 * t / s.tmax)) {
        loss += t;
      }
    }
  }
  return loss;
}

/// Highland's theta0 [rad] for a crossing of \a x2X0 radiation lengths in
/// all, of \a particle at momentum \a p (PDG eq. 34.15).
[[nodiscard]] inline double highlandTheta0(const Particle& particle, double p, double x2X0)
{
  if (!(x2X0 > 0.)) {
    return 0.;
  }
  const auto k = kinematicsOf(particle, p);
  const double z = std::abs(particle.charge);
  const double beta = std::sqrt(k.beta2);
  return 0.0136 / (beta * p) * z * std::sqrt(x2X0) * (1. + (0.038 * std::log(x2X0 * z * z / k.beta2)));
}

/// The energy fraction an electron keeps after \a x2X0 radiation lengths,
/// drawn from Bethe and Heitler's model: -ln z Gamma-distributed with shape
/// x2X0 / ln 2.
template <typename Engine>
[[nodiscard]] double drawRadiationFraction(double x2X0, Engine& rng)
{
  if (!(x2X0 > 0.)) {
    return 1.;
  }
  const boost::random::gamma_distribution<double> gamma(x2X0 / std::numbers::ln2, 1.);
  return std::exp(-gamma(rng));
}

} // namespace o2::gtrk::test::truth

#endif // GTRK_TEST_TRUTHPHYSICS_H_

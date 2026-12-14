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

/// \file Material.h
/// \brief What a propagation step crossed, and the scattering it causes.

#ifndef GTRK_TRACKING_MATERIAL_H_
#define GTRK_TRACKING_MATERIAL_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Definitions.h"

#include "GPUCommonMath.h"

#include <cstdint>
#include <type_traits>

namespace o2::gtrk
{

/// beta p [GeV] at momentum \a momentumGeV for the mass hypothesis
/// \a massGeV (`Propagator::massGeV`, positive): what Highland's formula
/// divides by.
GPUhdi() GPUAlwaysInline() Scalar betaMomentum(Scalar momentumGeV, Scalar massGeV) { return momentumGeV * momentumGeV / hypotOf(momentumGeV, massGeV); }

/// Highland's logarithmic factor 1 + 0.038 ln(r) at \a logRatio = ln r, r the
/// scatterer's x/X0 z^2 / beta^2 (`highlandTheta0`), in T.
template <typename T>
[[nodiscard]] GPUhdi() GPUAlwaysInline() T highlandLogFactor(T logRatio)
{
  return T(1) + (T(0.038) * logRatio);
}

/// Highland's scattering angle for \a x2X0 of material, in radians (PDG,
/// eq. 34.16):
///
/// theta0 = (13.6 MeV z / beta c p) sqrt(x/X0) [1 + 0.038 ln(X/X0 z^2 / beta^2)]
///
/// with beta and p from \a momentumGeV and the mass hypothesis \a massGeV,
/// z the hypothesis's |q| \a absCharge. An infinite momentum -- q/p = 0, a
/// chain that measures no curvature -- scatters by nothing.
/// 13.6 MeV is 0.0136 in the GeV this state is parameterised in. The
/// logarithm is taken at \a logX2X0: the whole scatterer the deflection is
/// taken over. Highland's formula is the width of the central part of the
/// deflection of a scatterer as a whole, whose single scatters give it tails
/// beyond a Gaussian's; the steps of a thicker scatterer each taken with its
/// own logarithm, their variances added, give a deflection too narrow for the
/// whole (Lynch and Dahl, NIM B 58 (1991) 6: the formula is applied to the
/// total thickness). A step that is a part of \a logX2X0 takes its share of
/// the whole's variance, in proportion to its \a x2X0. A step alone passes
/// its own material for both. O2's `correctForMaterial` leaves out the
/// logarithmic term.
///
/// The logarithmic correction turns negative below X/X0 z^2 / beta^2 =
/// exp(-1/0.038), about 4e-12, which is far outside anything a detector
/// produces but is guarded because a negative sigma is worse than a zero one.
/// In the precision T of \a x2X0, the others converted to it.
template <typename T>
GPUhdi() GPUAlwaysInline() T highlandTheta0(T x2X0, std::type_identity_t<T> logX2X0, std::type_identity_t<T> momentumGeV, std::type_identity_t<T> massGeV, std::type_identity_t<T> absCharge)
{
  if (x2X0 <= T(0) || logX2X0 <= T(0) || momentumGeV <= T(0)) {
    return T(0);
  }
  // 1 / beta^2 = 1 + (m / p)^2: finite, 1, at an infinite momentum, where
  // p^2 / (p^2 + m^2) is inf / inf.
  const T massOverP = massGeV / momentumGeV;
  const T inverseBeta2 = T(1) + (massOverP * massOverP);
  const T corr = highlandLogFactor(logOf(logX2X0 * (absCharge * absCharge) * inverseBeta2));
  if (corr <= T(0)) {
    return T(0);
  }
  return (T(0.0136) * absCharge * sqrtOf(inverseBeta2) / momentumGeV) * sqrtOf(x2X0) * corr;
}

/// Highland's `theta0^2 (beta p)^2` at normal incidence (`highlandTheta0`),
/// `(0.0136 GeV)^2 x (1 + 0.038 ln(x' / beta^2))^2`, of \a x = x/X0 along the
/// path, its logarithm at \a logX = ln x' -- the scatterer as a whole: the
/// table's own material, a node's at normal incidence, a gap's along its
/// chord, so that no lookup takes a logarithm -- and \a logBeta2 =
/// ln(beta^2); 0 without material or where the logarithm turns it negative.
/// In the precision T of \a x.
template <typename T>
  requires std::is_floating_point_v<T>
[[nodiscard]] GPUhdi() GPUAlwaysInline() T materialKick(T x, std::type_identity_t<T> logX, std::type_identity_t<T> logBeta2)
{
  if (!(x > T(0))) {
    return T(0);
  }
  const T highland = highlandLogFactor(logX - logBeta2);
  return highland > T(0) ? T(0.0136) * T(0.0136) * x * highland * highland : T(0);
}

/// The Bethe-Bloch coefficient K = 4 pi N_A r_e^2 m_e c^2 [GeV cm^2 / g],
/// O2's.
inline constexpr Scalar kBetheBlochK = 0.307075e-3F;

/// Silicon's mean Z/A, O2's: a MatLUT carries no material's, so every loss
/// takes silicon's (`energyLoss`).
inline constexpr Scalar kSiliconZOverA = 0.49848F;

/// O2's mean Bethe-Bloch for silicon, `o2::track::BetheBlochSolidOpt`, at
/// \a betaGamma, in GeV / (g/cm^2): its constants and its arithmetic, for
/// host and device alike, where O2's is device-only in a GPU translation
/// unit. testKFTrackFitter.cxx's `TheEnergyLossIsO2s` holds it to O2's.
/// Its derivative with respect to ln(betaGamma) in \a slope, of the same
/// arithmetic (0 where the loss is clamped to 0).
GPUhdi() GPUAlwaysInline() Scalar betheBlochSolid(Scalar betaGamma, Scalar& slope)
{
  // O2's 2.303, not ln 10: the same numbers as O2.
  constexpr Scalar kP1 = 0.20F * 2.303F;        // NOLINT(modernize-use-std-numbers)
  constexpr Scalar kP2 = 3.00F * 2.303F;        // NOLINT(modernize-use-std-numbers)
  constexpr Scalar kLhwI = -1.7175226F;         // log(28.816e-9 sqrt(rho Z/A) / I)
  constexpr Scalar kLog2MeToMeanI = 8.6839805F; // log(2 m_e / I)
  const Scalar bg2 = betaGamma * betaGamma;
  const Scalar beta2 = bg2 / (1.F + bg2);
  Scalar d2 = 0.F;
  Scalar d2Slope = 0.F;
  const Scalar x = logOf(betaGamma);
  if (x > kP2) {
    d2 = kLhwI - 0.5F + x;
    d2Slope = 1.F;
  } else if (x > kP1) {
    const Scalar r = (kP2 - x) / (kP2 - kP1);
    d2 = kLhwI - 0.5F + x + ((0.5F - kLhwI - kP1) * r * r * r);
    d2Slope = 1.F - (3.F * (0.5F - kLhwI - kP1) * r * r / (kP2 - kP1));
  }
  // 1 / beta^2 = 1 + 1 / bg2: its slope -2 / bg2; beta^2's 2 bg2 / (1 + bg2)^2.
  const Scalar bracket = kLog2MeToMeanI + x + x - beta2 - d2;
  const Scalar dedx = kBetheBlochK * kSiliconZOverA / beta2 * bracket;
  if (!(dedx > 0.F)) {
    slope = 0.F;
    return 0.F;
  }
  const Scalar beta2Slope = 2.F * beta2 / (1.F + bg2);
  slope = kBetheBlochK * kSiliconZOverA * ((-2.F / bg2 * bracket) + ((2.F - beta2Slope - d2Slope) / beta2));
  return dedx;
}

/// `betheBlochSolid` alone.
GPUhdi() GPUAlwaysInline() Scalar betheBlochSolid(Scalar betaGamma)
{
  Scalar slope = 0.F;
  return betheBlochSolid(betaGamma, slope);
}

/// One step's energy loss, as O2 corrects for it
/// (`TrackParametrizationWithError::correctForMaterial`, with a linearisation
/// reference).
struct EnergyLoss {
  Scalar momentumScale = 1.F; ///< p before over p after: the factor on q/p
  Scalar varQOverP = 0.F;     ///< the straggling, added to q/p's variance
  /// d(q/p after) / d(q/p before): the factor and the loss's own momentum
  /// dependence (dE/dx ~ 1/beta^2 for a slow particle), what carries q/p's
  /// variance across the step.
  Scalar qOverPDerivative = 1.F;
  bool ok = true; ///< false: stopped, or below 10 MeV after it
};

/// The mean energy lost -- or, against the momentum, regained -- over
/// \a xRho [g/cm^2] by a particle of mass \a massGeV and |q| \a absCharge
/// at \a qOverP (q/p with that q): O2's Bethe-Bloch for silicon
/// (`betheBlochSolid`) [GeV / (g/cm^2)] times z^2, in sub-steps of at most 2.5 % of the kinetic energy, and
/// O2's straggling, 0.0007 sqrt(|dE|) [GeV] on the energy, and the derivative
/// of the sub-steps' arithmetic with respect to the q/p it starts at, the
/// number of sub-steps held (a step function of it). \a xRho is negative
/// along the momentum. A MatLUT carries no material's I or Z/A, which is why
/// silicon's stand in for all of it, as in O2. An infinite momentum -- q/p =
/// 0, a chain that measures no curvature -- loses no fraction of itself.
GPUhdi() EnergyLoss energyLoss(Scalar qOverP, Scalar massGeV, Scalar absCharge, Scalar xRho)
{
  EnergyLoss result;
  if (!(o2::gpu::GPUCommonMath::Abs(xRho) > 0.F) || exactlyEqual(qOverP, 0.F)) {
    return result;
  }
  constexpr Scalar kMinMomentum = 0.01F;          // O2's kMinP
  constexpr Scalar kStepsPerKineticEnergy = 40.F; // O2's ELoss2EKinThreshInv
  constexpr std::int32_t kMaxSteps = 50;          // O2's MaxELossIter
  xRho *= absCharge * absCharge;                  // the loss goes with z^2
  const Scalar mass2 = massGeV * massGeV;
  const Scalar massInv = 1.F / massGeV;
  const Scalar p0 = absCharge / o2::gpu::GPUCommonMath::Abs(qOverP);
  const Scalar e0 = sqrtOf((p0 * p0) + mass2);
  Scalar p = p0;
  Scalar e = e0;
  Scalar slope = 0.F;
  Scalar dE = betheBlochSolid(p * massInv, slope) * xRho;
  std::int32_t steps = 1 + static_cast<std::int32_t>(o2::gpu::GPUCommonMath::Abs(dE) / (e - massGeV) * kStepsPerKineticEnergy);
  steps = steps > kMaxSteps ? kMaxSteps : steps;
  if (steps > 1) {
    dE /= static_cast<Scalar>(steps);
    xRho /= static_cast<Scalar>(steps);
  }
  // d/dp0 of e, p and the next sub-step's dE (dE's slope in ln(p) over p).
  Scalar dEnergy = p0 / e0;
  Scalar dLoss = slope * xRho / p0;
  Scalar dMomentum = 1.F;
  while (steps-- > 0) {
    e += dE;
    dEnergy += dLoss;
    if (!(e > massGeV)) {
      result.ok = false;
      return result;
    }
    p = sqrtOf((e * e) - mass2);
    dMomentum = e / p * dEnergy;
    if (steps > 0) {
      dE = betheBlochSolid(p * massInv, slope) * xRho;
      dLoss = slope * xRho / p * dMomentum;
      dEnergy = p / e * dMomentum;
    }
  }
  if (p < kMinMomentum) {
    result.ok = false;
    return result;
  }
  result.momentumScale = p0 / p;
  // q/p = q / p: d(q/p) / d(q/p0) = (p0 / p)^2 dp / dp0.
  result.qOverPDerivative = result.momentumScale * result.momentumScale * dMomentum;
  const Scalar sigmaQOverP = 0.0007F * sqrtOf(o2::gpu::GPUCommonMath::Abs(e - e0)) * e0 / (p0 * p0) * o2::gpu::GPUCommonMath::Abs(qOverP);
  result.varQOverP = sigmaQOverP * sigmaQOverP;
  return result;
}

/// The variances a step's scattering adds to phi and theta, for a covariance
/// kept as factors (StepNoise): zero for no material.
struct ScatteringNoise {
  Scalar phi = 0.F;
  Scalar theta = 0.F;
};

GPUhdi() GPUAlwaysInline() ScatteringNoise scatteringNoise(Scalar theta0, Scalar theta)
{
  if (theta0 <= 0.F) {
    return {};
  }
  const Scalar t2 = theta0 * theta0;
  const auto sinTheta = sinOf(theta);
  return {.phi = t2 / (sinTheta * sinTheta), .theta = t2};
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_MATERIAL_H_

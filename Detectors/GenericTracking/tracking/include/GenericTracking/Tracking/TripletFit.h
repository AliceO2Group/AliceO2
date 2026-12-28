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

/// \file TripletFit.h
/// \brief The General Triplet Track Fit factor for one GTRK triplet.
///
/// Adapted from O2 ITSMFTTracking/TripletFitting.h and TripletFitting.cxx.
/// The measurement covariance of the kinks needs their gradient along the
/// nine measurement axes of the three points; `kinkGradient` differentiates
/// the kinks by hand, in reverse through the few intermediates they are made
/// of, where ITS stores a nine-coordinate Jacobian.

#ifndef GTRK_TRACKING_TRIPLETFIT_H_
#define GTRK_TRACKING_TRIPLETFIT_H_

#include "GenericTracking/Base/DenseSolve.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/LinkMaterial.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/Triplet.h"

#include "GPUCommonMath.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace o2::gtrk
{

struct TripletKinkVector {
  Scalar theta = 0.F;
  Scalar phi = 0.F;
};

/// The measurement axes of a triplet: radial, r-phi and z of each of its
/// three points, direction `3 slot + axis`.
inline constexpr std::uint32_t kTripletAxes = 9;

/// What the fits read of a triplet `a b c` beyond its points' errors: the
/// kinks `psi` at `b` and their slopes `rho` in the curvature, sin(theta) from
/// `a` to `c`, and the gradient of `psi + kappa rho` along the measurement
/// axes, kappa the triplet's reference curvature. The triplet fit and the
/// neighbour fit of two adjacent triplets each make them from the points
/// where a fit needs them, not stored: they would outweigh the triplet's
/// own record.
struct KinkTerms {
  TripletKinkVector psi{};
  TripletKinkVector rho{};
  Scalar sineTheta = 0.F;
  Scalar theta[kTripletAxes]{};
  Scalar phi[kTripletAxes]{};
};

/// The kinks `psi` at the middle point, theta and phi, and their slopes `rho`
/// in the curvature.
struct TripletKinks {
  TripletKinkVector psi{};
  TripletKinkVector rho{};
  bool valid = false;
};

struct TripletKinkCovariance {
  Scalar thetaTheta = 0.F;
  Scalar thetaPhi = 0.F;
  Scalar phiPhi = 0.F;
};

struct TripletFitFactor {
  TripletKinkVector psi{};
  TripletKinkVector rho{};
  TripletKinkCovariance covariance{};

  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool isValid() const { return o2::gpu::GPUCommonMath::Abs(rho.phi) > 0.F; }
};

/// The triplet fit's curvature is its own parameter, the 3D curvature: it is
/// proportional to q/p, and the transverse curvature is it over sin(theta).
/// Adjacent triplets share it, which is why it is the one stored.
struct TripletFitResult {
  Scalar curvature = 0.F;
  Scalar varCurvature = 0.F;
  Scalar chi2 = 0.F;
};

/// A triplet's transverse chords, a -> b, b -> c and a -> c: made once per
/// candidate for the curvature test, the kinks and the reference dip,
/// the same expressions each made.
struct TripletChords {
  Scalar length01 = 0.F;
  Scalar length12 = 0.F;
  Scalar length02 = 0.F;
};

[[nodiscard]] GPUhdi() GPUAlwaysInline() TripletChords tripletChords(const PairPoint& first, const PairPoint& middle, const PairPoint& third)
{
  const Scalar dx01 = middle.x - first.x;
  const Scalar dy01 = middle.y - first.y;
  const Scalar dx12 = third.x - middle.x;
  const Scalar dy12 = third.y - middle.y;
  const Scalar dx02 = third.x - first.x;
  const Scalar dy02 = third.y - first.y;
  return {.length01 = hypotOf(dx01, dy01), .length12 = hypotOf(dx12, dy12), .length02 = hypotOf(dx02, dy02)};
}

/// The kinks, the reference curvature `kappa = -psi.phi / rho.phi`, and the
/// gradient of `psi.theta + kappa rho.theta` and `psi.phi + kappa rho.phi`
/// along the measurement axes: what the covariance of the kinks is made of.
struct KinkGradient {
  TripletKinks kinks;
  Scalar kappa = 0.F;
  Scalar theta[kTripletAxes]{};
  Scalar phi[kTripletAxes]{};
};

namespace detail
{

/// An adjoint of the two combinations at once.
struct KinkAdjoint {
  Scalar theta = 0.F;
  Scalar phi = 0.F;
};

[[nodiscard]] GPUhdi() GPUAlwaysInline() KinkAdjoint operator*(const KinkAdjoint& adjoint, Scalar factor) { return {.theta = adjoint.theta * factor, .phi = adjoint.phi * factor}; }

GPUhdi() GPUAlwaysInline() KinkAdjoint& operator+=(KinkAdjoint& adjoint, const KinkAdjoint& other)
{
  adjoint.theta += other.theta;
  adjoint.phi += other.phi;
  return adjoint;
}

GPUhdi() GPUAlwaysInline() KinkAdjoint& operator-=(KinkAdjoint& adjoint, const KinkAdjoint& other)
{
  adjoint.theta -= other.theta;
  adjoint.phi -= other.phi;
  return adjoint;
}

/// One segment of the helix between two points: its chord, delta z and the
/// values the kinks read, and the slopes of its half angle, arc factor and
/// angle cotangent in the half sine, for the reverse pass.
struct SegmentForward {
  Scalar chord = 0.F;
  Scalar deltaZ = 0.F;
  Scalar halfAngle = 0.F;
  Scalar asinOverArgument = 0.F;
  Scalar angleCotangent = 0.F;
  Scalar bendingAngle = 0.F;
  Scalar arc = 0.F;
  Scalar cotangent = 0.F;
  Scalar sine = 0.F;
  Scalar cosine = 0.F;
  Scalar index = 0.F;
  Scalar theta = 0.F;
  Scalar halfAngleSlope = 0.F;        ///< d halfAngle / d halfSine
  Scalar asinOverArgumentSlope = 0.F; ///< d asinOverArgument / d halfSine
  Scalar angleCotangentSlope = 0.F;   ///< d angleCotangent / d halfSine
  bool valid = false;
};

[[nodiscard]] GPUhdi() SegmentForward segmentForward(Scalar curvature, Scalar chord, Scalar deltaZ)
{
  SegmentForward segment{.chord = chord, .deltaZ = deltaZ};
  const Scalar halfSine = 0.5F * curvature * chord;
  if (o2::gpu::GPUCommonMath::Abs(halfSine) >= 1.F) {
    return segment;
  }
  // A = asin(h) / h and its slope (`asinOverArgumentWithDerivative`), the
  // angle cotangent G = A r, r = cos(asin h) = sqrt((1 - h)(1 + h)), and
  // G' = r A' - h A / r: no term cancels as h -> 0.
  const auto quotient = detail::asinOverArgumentWithDerivative(halfSine);
  const Scalar halfAngle = quotient.angle;
  const Scalar root = sqrtOf((1.F - halfSine) * (1.F + halfSine));
  segment.asinOverArgument = quotient.value;
  segment.angleCotangent = quotient.value * root;
  segment.asinOverArgumentSlope = quotient.derivative;
  segment.angleCotangentSlope = (root * quotient.derivative) - (halfSine * quotient.value / root);
  segment.halfAngle = halfAngle;
  segment.halfAngleSlope = 1.F / root;
  segment.bendingAngle = 2.F * halfAngle;
  segment.arc = chord * segment.asinOverArgument;
  segment.cotangent = deltaZ / segment.arc;
  segment.sine = 1.F / sqrtOf(1.F + segment.cotangent * segment.cotangent);
  segment.cosine = segment.cotangent * segment.sine;
  segment.index = 1.F / (segment.angleCotangent * segment.sine * segment.sine + segment.cosine * segment.cosine);
  segment.theta = atan2Of(segment.arc, deltaZ);
  segment.valid = segment.arc > 0.F && segment.sine > 0.F && segment.index > 0.F;
  return segment;
}

/// The adjoints a segment's outputs received.
struct SegmentAdjoint {
  KinkAdjoint bendingAngle;
  KinkAdjoint arc;
  KinkAdjoint cotangent;
  KinkAdjoint sine;
  KinkAdjoint cosine;
  KinkAdjoint index;
  KinkAdjoint theta;
};

/// A segment's adjoints carried back to its curvature, chord and delta z.
GPUhdi() void segmentBackward(const SegmentForward& s, SegmentAdjoint adjoint, Scalar curvature, KinkAdjoint& curvatureAdjoint, KinkAdjoint& chordAdjoint, KinkAdjoint& deltaZAdjoint)
{
  // theta = atan2(arc, deltaZ)
  const Scalar radius2 = s.arc * s.arc + s.deltaZ * s.deltaZ;
  adjoint.arc += adjoint.theta * (s.deltaZ / radius2);
  deltaZAdjoint -= adjoint.theta * (s.arc / radius2);
  // index = 1 / (angleCotangent sine^2 + cosine^2)
  const KinkAdjoint denominator = adjoint.index * (-(s.index * s.index));
  const KinkAdjoint angleCotangent = denominator * (s.sine * s.sine);
  adjoint.sine += denominator * (2.F * s.angleCotangent * s.sine);
  adjoint.cosine += denominator * (2.F * s.cosine);
  // cosine = cotangent sine
  adjoint.cotangent += adjoint.cosine * s.sine;
  adjoint.sine += adjoint.cosine * s.cotangent;
  // sine = (1 + cotangent^2)^(-1/2)
  adjoint.cotangent -= adjoint.sine * (s.cotangent * s.sine * s.sine * s.sine);
  // cotangent = deltaZ / arc
  deltaZAdjoint += adjoint.cotangent * (1.F / s.arc);
  adjoint.arc -= adjoint.cotangent * (s.cotangent / s.arc);
  // arc = chord asinOverArgument
  chordAdjoint += adjoint.arc * s.asinOverArgument;
  const KinkAdjoint asinOverArgument = adjoint.arc * s.chord;
  // bendingAngle = 2 halfAngle, and the three functions of the half sine
  KinkAdjoint halfSine = adjoint.bendingAngle * (2.F * s.halfAngleSlope);
  halfSine += asinOverArgument * s.asinOverArgumentSlope;
  halfSine += angleCotangent * s.angleCotangentSlope;
  // halfSine = curvature chord / 2
  curvatureAdjoint += halfSine * (0.5F * s.chord);
  chordAdjoint += halfSine * (0.5F * curvature);
}

/// A chord's adjoint carried to its two coordinate differences.
GPUhdi() GPUAlwaysInline() void chordBackward(const KinkAdjoint& chordAdjoint, Scalar dx, Scalar dy, Scalar chord, KinkAdjoint& dxAdjoint, KinkAdjoint& dyAdjoint)
{
  dxAdjoint += chordAdjoint * (dx / chord);
  dyAdjoint += chordAdjoint * (dy / chord);
}

} // namespace detail

/// The kinks and their gradient: the forward pass computes the kinks, the
/// reverse pass carries the adjoints of `psi + kappa rho` back through the
/// chords, the curvature and each segment's half sine, arc, cotangent, sine,
/// cosine and index to the three points, and projects them on each point's
/// radial, r-phi and z axes. Invalid where the kinks are not defined.
/// \a chords are the points' (`tripletChords`).
[[nodiscard]] GPUhdi() GPUAlwaysInline() KinkGradient kinkGradient(const TripletChords& chords, const PairPoint& first, const PairPoint& middle, const PairPoint& third)
{
  KinkGradient result;
  const Scalar dx01 = middle.x - first.x;
  const Scalar dy01 = middle.y - first.y;
  const Scalar dz01 = middle.z - first.z;
  const Scalar dx12 = third.x - middle.x;
  const Scalar dy12 = third.y - middle.y;
  const Scalar dz12 = third.z - middle.z;
  const Scalar dx02 = third.x - first.x;
  const Scalar dy02 = third.y - first.y;
  const Scalar length01 = chords.length01;
  const Scalar length12 = chords.length12;
  const Scalar length02 = chords.length02;
  if (!(length01 > 0.F) || !(length12 > 0.F) || !(length02 > 0.F)) {
    return result;
  }
  const Scalar cross = dx01 * dy12 - dy01 * dx12;
  const Scalar lengths = length01 * length12 * length02;
  const Scalar curvature = 2.F * cross / lengths;
  const auto s1 = detail::segmentForward(curvature, length01, dz01);
  const auto s2 = detail::segmentForward(curvature, length12, dz12);
  if (!s1.valid || !s2.valid) {
    return result;
  }

  const Scalar psiPhi = 0.5F * (s1.bendingAngle * s1.index + s2.bendingAngle * s2.index);
  const Scalar psiTheta = s2.theta - s1.theta + (1.F - s2.index) * s2.cotangent - (1.F - s1.index) * s1.cotangent;
  const Scalar rhoPhi = -0.5F * (s1.arc * s1.index / s1.sine + s2.arc * s2.index / s2.sine);
  const Scalar maximumLength = length01 > length12 ? length01 : length12;
  // Below this the slope's closed form cancels; its expansion to first order.
  const bool straight = 0.5F * o2::gpu::GPUCommonMath::Abs(curvature) * maximumLength < 1.e-4F;
  Scalar rhoTheta = 0.F;
  if (straight) {
    rhoTheta = curvature * (length12 * length12 * s2.cosine - length01 * length01 * s1.cosine) / 12.F;
  } else {
    rhoTheta = ((1.F - s1.index) * s1.cotangent / s1.sine - (1.F - s2.index) * s2.cotangent / s2.sine) / curvature;
  }
  if (!(o2::gpu::GPUCommonMath::Abs(rhoPhi) > 0.F)) {
    return result;
  }
  result.kinks = {.psi = {.theta = psiTheta, .phi = psiPhi}, .rho = {.theta = rhoTheta, .phi = rhoPhi}, .valid = true};
  const Scalar kappa = -psiPhi / rhoPhi;
  result.kappa = kappa;

  // The adjoints of psi.theta + kappa rho.theta and psi.phi + kappa rho.phi.
  using Adjoint = detail::KinkAdjoint;
  const Adjoint psiThetaAdjoint{.theta = 1.F, .phi = 0.F};
  const Adjoint psiPhiAdjoint{.theta = 0.F, .phi = 1.F};
  const Adjoint rhoThetaAdjoint{.theta = kappa, .phi = 0.F};
  const Adjoint rhoPhiAdjoint{.theta = 0.F, .phi = kappa};
  detail::SegmentAdjoint a1;
  detail::SegmentAdjoint a2;
  Adjoint curvatureAdjoint;
  Adjoint length01Adjoint;
  Adjoint length12Adjoint;

  // rhoPhi = -(arc index / sine)_1 / 2 - (arc index / sine)_2 / 2
  const Adjoint half = rhoPhiAdjoint * -0.5F;
  a1.arc += half * (s1.index / s1.sine);
  a1.index += half * (s1.arc / s1.sine);
  a1.sine -= half * (s1.arc * s1.index / (s1.sine * s1.sine));
  a2.arc += half * (s2.index / s2.sine);
  a2.index += half * (s2.arc / s2.sine);
  a2.sine -= half * (s2.arc * s2.index / (s2.sine * s2.sine));
  // psiPhi = (bendingAngle index)_1 / 2 + (bendingAngle index)_2 / 2
  a1.bendingAngle += psiPhiAdjoint * (0.5F * s1.index);
  a1.index += psiPhiAdjoint * (0.5F * s1.bendingAngle);
  a2.bendingAngle += psiPhiAdjoint * (0.5F * s2.index);
  a2.index += psiPhiAdjoint * (0.5F * s2.bendingAngle);
  // psiTheta = theta_2 - theta_1 + (1 - index_2) cotangent_2 - (1 - index_1) cotangent_1
  a2.theta += psiThetaAdjoint;
  a1.theta -= psiThetaAdjoint;
  a2.index -= psiThetaAdjoint * s2.cotangent;
  a2.cotangent += psiThetaAdjoint * (1.F - s2.index);
  a1.index += psiThetaAdjoint * s1.cotangent;
  a1.cotangent -= psiThetaAdjoint * (1.F - s1.index);
  if (straight) {
    // rhoTheta = curvature (length12^2 cosine_2 - length01^2 cosine_1) / 12
    const Scalar difference = length12 * length12 * s2.cosine - length01 * length01 * s1.cosine;
    curvatureAdjoint += rhoThetaAdjoint * (difference / 12.F);
    const Adjoint differenceAdjoint = rhoThetaAdjoint * (curvature / 12.F);
    length12Adjoint += differenceAdjoint * (2.F * length12 * s2.cosine);
    a2.cosine += differenceAdjoint * (length12 * length12);
    length01Adjoint -= differenceAdjoint * (2.F * length01 * s1.cosine);
    a1.cosine -= differenceAdjoint * (length01 * length01);
  } else {
    // rhoTheta = ((1 - index_1) cotangent_1 / sine_1 - (1 - index_2) cotangent_2 / sine_2) / curvature
    const Adjoint numerator = rhoThetaAdjoint * (1.F / curvature);
    curvatureAdjoint -= rhoThetaAdjoint * (rhoTheta / curvature);
    a1.index -= numerator * (s1.cotangent / s1.sine);
    a1.cotangent += numerator * ((1.F - s1.index) / s1.sine);
    a1.sine -= numerator * ((1.F - s1.index) * s1.cotangent / (s1.sine * s1.sine));
    a2.index += numerator * (s2.cotangent / s2.sine);
    a2.cotangent -= numerator * ((1.F - s2.index) / s2.sine);
    a2.sine += numerator * ((1.F - s2.index) * s2.cotangent / (s2.sine * s2.sine));
  }

  Adjoint dz01Adjoint;
  Adjoint dz12Adjoint;
  detail::segmentBackward(s1, a1, curvature, curvatureAdjoint, length01Adjoint, dz01Adjoint);
  detail::segmentBackward(s2, a2, curvature, curvatureAdjoint, length12Adjoint, dz12Adjoint);

  // curvature = 2 cross / (length01 length12 length02)
  const Adjoint crossAdjoint = curvatureAdjoint * (2.F / lengths);
  const Adjoint lengthsAdjoint = curvatureAdjoint * (-curvature / lengths);
  length01Adjoint += lengthsAdjoint * (length12 * length02);
  length12Adjoint += lengthsAdjoint * (length01 * length02);
  const Adjoint length02Adjoint = lengthsAdjoint * (length01 * length12);
  // cross = dx01 dy12 - dy01 dx12
  Adjoint dx01Adjoint = crossAdjoint * dy12;
  Adjoint dy12Adjoint = crossAdjoint * dx01;
  Adjoint dy01Adjoint = crossAdjoint * (-dx12);
  Adjoint dx12Adjoint = crossAdjoint * (-dy01);
  Adjoint dx02Adjoint;
  Adjoint dy02Adjoint;
  detail::chordBackward(length01Adjoint, dx01, dy01, length01, dx01Adjoint, dy01Adjoint);
  detail::chordBackward(length12Adjoint, dx12, dy12, length12, dx12Adjoint, dy12Adjoint);
  detail::chordBackward(length02Adjoint, dx02, dy02, length02, dx02Adjoint, dy02Adjoint);

  // The differences to the points, the points to their measurement axes.
  Adjoint xAdjoint[3];
  Adjoint yAdjoint[3];
  Adjoint zAdjoint[3];
  xAdjoint[0] -= dx01Adjoint;
  xAdjoint[0] -= dx02Adjoint;
  xAdjoint[1] += dx01Adjoint;
  xAdjoint[1] -= dx12Adjoint;
  xAdjoint[2] += dx12Adjoint;
  xAdjoint[2] += dx02Adjoint;
  yAdjoint[0] -= dy01Adjoint;
  yAdjoint[0] -= dy02Adjoint;
  yAdjoint[1] += dy01Adjoint;
  yAdjoint[1] -= dy12Adjoint;
  yAdjoint[2] += dy12Adjoint;
  yAdjoint[2] += dy02Adjoint;
  zAdjoint[0] -= dz01Adjoint;
  zAdjoint[1] += dz01Adjoint;
  zAdjoint[1] -= dz12Adjoint;
  zAdjoint[2] += dz12Adjoint;
  const PairPoint* points[3]{&first, &middle, &third};
  for (std::int32_t slot = 0; slot < 3; ++slot) {
    const Scalar inverseR = 1.F / points[slot]->r;
    const Scalar radialX = points[slot]->x * inverseR;
    const Scalar radialY = points[slot]->y * inverseR;
    const std::int32_t radial = 3 * slot;
    result.theta[radial] = xAdjoint[slot].theta * radialX + yAdjoint[slot].theta * radialY;
    result.phi[radial] = xAdjoint[slot].phi * radialX + yAdjoint[slot].phi * radialY;
    result.theta[radial + 1] = yAdjoint[slot].theta * radialX - xAdjoint[slot].theta * radialY;
    result.phi[radial + 1] = yAdjoint[slot].phi * radialX - xAdjoint[slot].phi * radialY;
    result.theta[radial + 2] = zAdjoint[slot].theta;
    result.phi[radial + 2] = zAdjoint[slot].phi;
  }
  return result;
}

/// The same, the chords made here.
[[nodiscard]] GPUhdi() GPUAlwaysInline() KinkGradient kinkGradient(const PairPoint& first, const PairPoint& middle, const PairPoint& third) { return kinkGradient(tripletChords(first, middle, third), first, middle, third); }

namespace detail
{

[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar axisVariance(const PairPoint& point, std::int32_t axis)
{
  if (axis == 0) {
    return point.varR;
  }
  if (axis == 1) {
    return point.varRPhi;
  }
  return point.varZ;
}

/// The chord a -> c's sin(theta), its transverse length \a transverse.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar referenceSinTheta(Scalar transverse, const PairPoint& first, const PairPoint& third)
{
  const Scalar dz = third.z - first.z;
  return transverse / hypotOf(transverse, dz);
}

[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar referenceSinTheta(const PairPoint& first, const PairPoint& third)
{
  const Scalar dx = third.x - first.x;
  const Scalar dy = third.y - first.y;
  return referenceSinTheta(hypotOf(dx, dy), first, third);
}

GPUhdi() GPUAlwaysInline() void addCovariance(TripletKinkCovariance& covariance, Scalar variance, Scalar thetaDerivative, Scalar phiDerivative)
{
  covariance.thetaTheta += variance * thetaDerivative * thetaDerivative;
  covariance.thetaPhi += variance * thetaDerivative * phiDerivative;
  covariance.phiPhi += variance * phiDerivative * phiDerivative;
}

/// The curvature that minimises `(psi + kappa rho)' V^-1 (psi + kappa rho)`,
/// its variance and the chi2 left, from the three contractions with `V^-1`.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool curvatureFit(Scalar psiPrecisionPsi, Scalar rhoPrecisionPsi, Scalar rhoPrecisionRho, TripletFitResult& result)
{
  if (!(rhoPrecisionRho > 0.F)) {
    return false;
  }
  const Scalar curvature = -rhoPrecisionPsi / rhoPrecisionRho;
  const Scalar varCurvature = 1.F / rhoPrecisionRho;
  const Scalar removedCurvatureTerm = rhoPrecisionPsi * rhoPrecisionPsi / rhoPrecisionRho;
  Scalar chi2 = psiPrecisionPsi - removedCurvatureTerm;
  const Scalar scale = o2::gpu::GPUCommonMath::Max(o2::gpu::GPUCommonMath::Abs(psiPrecisionPsi), o2::gpu::GPUCommonMath::Abs(removedCurvatureTerm));
  const Scalar tolerance = 128.F * std::numeric_limits<Scalar>::epsilon() * scale;
  if (chi2 < 0.F && chi2 >= -tolerance) {
    chi2 = 0.F;
  }
  if (!(varCurvature > 0.F) || chi2 < 0.F) {
    return false;
  }
  result = {.curvature = curvature, .varCurvature = varCurvature, .chi2 = chi2};
  return true;
}

} // namespace detail

/// A triplet's material (LinkMaterial.h): the middle layer's node at normal
/// incidence and the gaps of its two links along its two chords
/// (`gapAlong`), the second's once the third point is known.
struct TripletMaterial {
  Scalar node = 0.F;    ///< the middle layer's band, x/X0 at normal incidence
  Scalar spanLog = 0.F; ///< ln of the triplet's span's x/X0, the node's and both gaps': Highland's logarithm for all three
  bool barrel = true;   ///< the middle layer's kind
  MaterialGap first;    ///< `a -> b`
  MaterialGap second;   ///< `b -> c`
  /// The same with its span's logarithm (`spanLog`) from its parts.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() TripletMaterial withSpan() const
  {
    TripletMaterial out = *this;
    const Scalar x = node + first.x + second.x;
    out.spanLog = x > 0.F ? logOf(x) : 0.F;
    return out;
  }
};

/// The material of the triplet `a b c` on the links \a abLink and
/// \a bcLink.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() TripletMaterial tripletMaterial(const LinkMaterial<Det>& material, std::uint32_t abLink, std::uint32_t bcLink, const PairPoint& a, const PairPoint& b, const PairPoint& c)
{
  const LayerID first = material.linkFrom[abLink];
  const LayerID middle = material.linkTo[abLink];
  const LayerID third = material.linkTo[bcLink];
  const Scalar middleSecond = secondCoordinate<Det>(middle, b.r, b.z);
  const auto& node = material.node(middle, b.x, b.y, middleSecond);
  const TripletMaterial out{
    .node = node.x,
    .barrel = Detector<Det>::isBarrelLayer(middle),
    .first = gapAlong<Det>(material.gap(material.gapRow(abLink, a.x, a.y, secondCoordinate<Det>(first, a.r, a.z)), middle, middleSecond), first, middle, a, b),
    .second = gapAlong<Det>(material.gap(material.gapRow(bcLink, b.x, b.y, middleSecond), third, secondCoordinate<Det>(third, c.r, c.z)), middle, third, b, c),
  };
  return out.withSpan();
}

/// The material of a triplet's first tracklet `a b` on \a abLink: the
/// middle node and the first gap (`TripletMaterial`), with where `b` reads
/// its second links' gaps, \a middlePhi and \a middleSecond
/// (`gapRowAt`, then `secondGapAt`): once for every third point.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() TripletMaterial firstTripletMaterial(const LinkMaterial<Det>& material, std::uint32_t abLink, const PairPoint& a, const PairPoint& b, std::uint32_t& middlePhi, Scalar& middleSecond)
{
  using Table = LinkMaterial<Det>;
  const LayerID first = material.linkFrom[abLink];
  const LayerID middle = material.linkTo[abLink];
  middleSecond = secondCoordinate<Det>(middle, b.r, b.z);
  // One azimuth of `b` for both of its bins: the gaps' and the node's.
  const Scalar bPhi = atan2Of(b.y, b.x);
  middlePhi = static_cast<std::uint32_t>(Table::phiBinOf(bPhi, Table::kGapPhi));
  const auto& node = material.nodeAt(middle, bPhi, middleSecond);
  const TripletMaterial out{
    .node = node.x,
    .barrel = Detector<Det>::isBarrelLayer(middle),
    .first = gapAlong<Det>(material.gap(material.gapRow(abLink, a.x, a.y, secondCoordinate<Det>(first, a.r, a.z)), middle, middleSecond), first, middle, a, b),
    .second = {},
  };
  return out.withSpan();
}

/// The second gap of a triplet on \a bcLink from its middle \a b to \a c,
/// from the gap row \a gapRow of `b` on that link (`gapRowAt`), along the
/// chord (`gapAlong`).
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() MaterialGap secondGapAt(const LinkMaterial<Det>& material, std::uint32_t bcLink, std::uint32_t gapRow, const PairPoint& b, const PairPoint& c)
{
  const LayerID third = material.linkTo[bcLink];
  return gapAlong<Det>(material.gap(gapRow, third, secondCoordinate<Det>(third, c.r, c.z)), material.linkFrom[bcLink], third, b, c);
}

/// The space-angle scattering variance of the middle layer's node, at pT_min
/// and for a track at polar angle theta: Highland at the node's path, a
/// barrel layer's `1/sin(theta)`, a disc's `1/|cos(theta)|`, over
/// `(beta p)^2 = (beta pT)^2 / sin^2(theta)`.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar middleScattering(const TripletMaterial& material, const PairCut& cut, Scalar sineTheta)
{
  if (!(sineTheta > 0.F)) {
    return 0.F;
  }
  const Scalar cosineTheta = sqrtClampedOf(1.F - sineTheta * sineTheta);
  const Scalar path = material.barrel ? 1.F / sineTheta : (cosineTheta > 0.F ? 1.F / cosineTheta : 0.F);
  return materialKick(material.node * path, material.spanLog, cut.logBeta2) * sineTheta * sineTheta * cut.invBetaMomentum2;
}

/// A gap's space-angle variance at pT_min, its x along the triplet's chord (`gapAlong`), weighted by
/// \a lever, at polar angle theta, Highland's logarithm at \a spanLog.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar gapScattering(const MaterialGap& gap, Scalar lever, Scalar spanLog, const PairCut& cut, Scalar sineTheta) { return materialKick(gap.x, spanLog, cut.logBeta2) * lever * sineTheta * sineTheta * cut.invBetaMomentum2; }

/// The variance of the kink at a triplet's middle point: the middle layer's
/// node and the two gaps. A kink a fraction `t` of the way from `a` to `b`
/// turns the angle between the chords at `b` by `theta t`; one from `b` to
/// `c` by `theta (1 - t)`: the first gap's `<t^2>`, the second's
/// `1 - 2 <t> + <t^2>`. \a middleScale multiplies the node's variance alone:
/// the kink allowance of a kinked triplet.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar tripletScattering(const TripletMaterial& material, const PairCut& cut, Scalar sineTheta, Scalar middleScale = 1.F)
{
  return (middleScattering(material, cut, sineTheta) * middleScale) + gapScattering(material.first, material.first.m2, material.spanLog, cut, sineTheta) + gapScattering(material.second, 1.F - (2.F * material.second.m1) + material.second.m2, material.spanLog, cut, sineTheta);
}

/// A triplet's kink terms from its \a chords (`tripletChords`); false where
/// its kinks are not defined.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool makeKinkTerms(const TripletChords& chords, const PairPoint& first, const PairPoint& middle, const PairPoint& third, KinkTerms& terms)
{
  const auto gradient = kinkGradient(chords, first, middle, third);
  const Scalar sineTheta = detail::referenceSinTheta(chords.length02, first, third);
  if (!gradient.kinks.valid || !(sineTheta > 0.F)) {
    return false;
  }
  terms.psi = gradient.kinks.psi;
  terms.rho = gradient.kinks.rho;
  terms.sineTheta = sineTheta;
  for (std::uint32_t direction = 0; direction < kTripletAxes; ++direction) {
    terms.theta[direction] = gradient.theta[direction];
    terms.phi[direction] = gradient.phi[direction];
  }
  return true;
}

/// The same, the chords made here.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool makeKinkTerms(const PairPoint& first, const PairPoint& middle, const PairPoint& third, KinkTerms& terms) { return makeKinkTerms(tripletChords(first, middle, third), first, middle, third, terms); }

/// The fit factor of a triplet from its kink terms and its points' errors.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool makeTripletFitFactor(const KinkTerms& terms, const PairPoint& first, const PairPoint& middle, const PairPoint& third, Scalar angularVariance, TripletFitFactor& result)
{
  const Scalar sineTheta = terms.sineTheta;
  TripletFitFactor scratch{
    .psi = terms.psi,
    .rho = terms.rho,
    .covariance = {.thetaTheta = angularVariance, .thetaPhi = 0.F, .phiPhi = angularVariance / (sineTheta * sineTheta)},
  };
  for (std::int32_t hit = 0; hit < 3; ++hit) {
    const PairPoint* point = &third;
    if (hit == 0) {
      point = &first;
    } else if (hit == 1) {
      point = &middle;
    }
    for (std::int32_t axis = 0; axis < 3; ++axis) {
      const std::int32_t direction = (3 * hit) + axis;
      detail::addCovariance(scratch.covariance, detail::axisVariance(*point, axis), terms.theta[direction], terms.phi[direction]);
    }
  }
  if (!scratch.isValid()) {
    return false;
  }
  result = scratch;
  return true;
}

[[nodiscard]] GPUhdi() GPUAlwaysInline() bool fitTriplet(const TripletFitFactor& factor, TripletFitResult& result)
{
  const Scalar determinant = factor.covariance.thetaTheta * factor.covariance.phiPhi - factor.covariance.thetaPhi * factor.covariance.thetaPhi;
  if (!(determinant > 0.F)) {
    return false;
  }
  const Scalar inverseThetaTheta = factor.covariance.phiPhi / determinant;
  const Scalar inverseThetaPhi = -factor.covariance.thetaPhi / determinant;
  const Scalar inversePhiPhi = factor.covariance.thetaTheta / determinant;
  const Scalar precisionPsiTheta = inverseThetaTheta * factor.psi.theta + inverseThetaPhi * factor.psi.phi;
  const Scalar precisionPsiPhi = inverseThetaPhi * factor.psi.theta + inversePhiPhi * factor.psi.phi;
  const Scalar precisionRhoTheta = inverseThetaTheta * factor.rho.theta + inverseThetaPhi * factor.rho.phi;
  const Scalar precisionRhoPhi = inverseThetaPhi * factor.rho.theta + inversePhiPhi * factor.rho.phi;
  const Scalar rhoPrecisionPsi = factor.rho.theta * precisionPsiTheta + factor.rho.phi * precisionPsiPhi;
  const Scalar rhoPrecisionRho = factor.rho.theta * precisionRhoTheta + factor.rho.phi * precisionRhoPhi;
  const Scalar psiPrecisionPsi = factor.psi.theta * precisionPsiTheta + factor.psi.phi * precisionPsiPhi;
  return detail::curvatureFit(psiPrecisionPsi, rhoPrecisionPsi, rhoPrecisionRho, result);
}

/// The triplet fit from its kink \a terms (`makeKinkTerms`), with the
/// triplet's \a material at pT_min, the middle node's times \a middleScale.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool fitTriplet(const KinkTerms& terms, const PairPoint& first, const PairPoint& middle, const PairPoint& third, const TripletMaterial& material, const PairCut& cut, TripletFitResult& result, Scalar middleScale = 1.F)
{
  TripletFitFactor factor;
  return makeTripletFitFactor(terms, first, middle, third, tripletScattering(material, cut, terms.sineTheta, middleScale), factor) && fitTriplet(factor, result);
}

/// The same with the kink terms made here; \a terms receives them.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool fitTriplet(const PairPoint& first, const PairPoint& middle, const PairPoint& third, const TripletMaterial& material, const PairCut& cut, TripletFitResult& result, KinkTerms& terms, Scalar middleScale = 1.F)
{
  return makeKinkTerms(first, middle, third, terms) && fitTriplet(terms, first, middle, third, material, cut, result, middleScale);
}

namespace detail
{

constexpr std::int32_t kAdjacentKinks = 4;

[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar dot(const Scalar (&left)[kAdjacentKinks], const Scalar (&right)[kAdjacentKinks])
{
  Scalar result = 0.F;
  for (std::int32_t i = 0; i < kAdjacentKinks; ++i) {
    result += left[i] * right[i];
  }
  return result;
}

} // namespace detail

/// Adjacent triplets `a b c` and `b c d` fitted with one curvature:
/// ITSMFTTracking's `fitAdjacentTripletFactors`. The four kinks -- theta and phi at `b` and at
/// `c` -- are correlated through the shared measurements `b` and `c`; their
/// covariance is the scattering at `b` and `c`, \a varianceSecond and \a
/// varianceThird as space-angle variances, plus the four measurements' errors
/// carried by each triplet's kink gradient, its slope taken at its own
/// reference curvature as in makeTripletFitFactor. The chi2 has three
/// degrees of freedom. \a first and \a second are the kink terms of `a b c`
/// and `b c d`. \a covarianceSecondThird is the space-angle covariance of
/// the kinks at `b` and `c` that one scattering between them gives both
/// (`adjacentScattering`).
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool fitAdjacentTriplets(const KinkTerms& first, const KinkTerms& second, const PairPoint& a, const PairPoint& b, const PairPoint& c, const PairPoint& d, Scalar varianceSecond, Scalar varianceThird, TripletFitResult& result, Scalar covarianceSecondThird = 0.F)
{
  const Scalar sineFirst = first.sineTheta;
  const Scalar sineSecond = second.sineTheta;
  const Scalar psi[detail::kAdjacentKinks]{first.psi.theta, first.psi.phi, second.psi.theta, second.psi.phi};
  const Scalar rho[detail::kAdjacentKinks]{first.rho.theta, first.rho.phi, second.rho.theta, second.rho.phi};

  Scalar covariance[detail::kAdjacentKinks][detail::kAdjacentKinks]{};
  covariance[0][0] = varianceSecond;
  covariance[1][1] = varianceSecond / (sineFirst * sineFirst);
  covariance[2][2] = varianceThird;
  covariance[3][3] = varianceThird / (sineSecond * sineSecond);
  covariance[2][0] = covarianceSecondThird;
  covariance[3][1] = covarianceSecondThird / (sineFirst * sineSecond);
  for (std::int32_t hit = 0; hit < 4; ++hit) {
    const PairPoint* point = &d;
    if (hit == 0) {
      point = &a;
    } else if (hit == 1) {
      point = &b;
    } else if (hit == 2) {
      point = &c;
    }
    for (std::int32_t axis = 0; axis < 3; ++axis) {
      Scalar gradient[detail::kAdjacentKinks]{};
      if (hit < 3) {
        const std::int32_t direction = (3 * hit) + axis;
        gradient[0] = first.theta[direction];
        gradient[1] = first.phi[direction];
      }
      if (hit > 0) {
        const std::int32_t direction = (3 * (hit - 1)) + axis;
        gradient[2] = second.theta[direction];
        gradient[3] = second.phi[direction];
      }
      const Scalar variance = detail::axisVariance(*point, axis);
      for (std::int32_t row = 0; row < detail::kAdjacentKinks; ++row) {
        for (std::int32_t column = 0; column <= row; ++column) {
          covariance[row][column] += variance * gradient[row] * gradient[column];
        }
      }
    }
  }

  // The kinks whitened by the covariance's Cholesky factor L: the curvature
  // fit needs only contractions with C^-1 = L^-T L^-1, so L^-1 alone.
  constexpr std::integral_constant<std::int32_t, detail::kAdjacentKinks> kKinks{};
  const dense::MatrixView<Scalar> lower{.data = &covariance[0][0], .stride = detail::kAdjacentKinks};
  if (!dense::choleskyFactor(lower, kKinks)) {
    return false;
  }
  Scalar whitenedPsi[detail::kAdjacentKinks]{psi[0], psi[1], psi[2], psi[3]};
  Scalar whitenedRho[detail::kAdjacentKinks]{rho[0], rho[1], rho[2], rho[3]};
  dense::forwardSolve(lower, kKinks, whitenedPsi);
  dense::forwardSolve(lower, kKinks, whitenedRho);
  return detail::curvatureFit(detail::dot(whitenedPsi, whitenedPsi), detail::dot(whitenedRho, whitenedPsi), detail::dot(whitenedRho, whitenedRho), result);
}

/// The kink variances at `b` and `c` of adjacent triplets `a b c` and `b c d`
/// and their covariance: each middle node at the polar angle of its own
/// triplet, and the gaps. The shared gap `b -> c`, its material a fraction
/// `t` of the way, turns the kink at `b` by `theta (1 - t)` and the one at
/// `c` by `theta t`: both, together, `<t> - <t^2>` of it. One deflection per
/// element of material for both kinks: Highland's logarithm at the four
/// points' span, the two nodes' and the three gaps' x/X0, for every term, so
/// the shared gap's two kinks and their covariance are one kick's.
struct AdjacentScattering {
  Scalar second = 0.F;
  Scalar third = 0.F;
  Scalar covariance = 0.F;
};

/// \a secondScale and \a thirdScale multiply the nodes' own scattering at `b`
/// and `c`: the kink allowance of a kinked triplet (1 otherwise). \a abc and
/// \a bcd are the triplets' materials (`tripletMaterial`); their shared gap is
/// the same.
[[nodiscard]] GPUhdi() GPUAlwaysInline() AdjacentScattering adjacentScattering(const TripletMaterial& abc, const TripletMaterial& bcd, const PairCut& cut, Scalar sineFirst, Scalar sineSecond, Scalar secondScale = 1.F, Scalar thirdScale = 1.F)
{
  const auto& shared = abc.second;
  const Scalar span = abc.node + bcd.node + abc.first.x + shared.x + bcd.second.x;
  const Scalar spanLog = span > 0.F ? logOf(span) : 0.F;
  TripletMaterial first = abc;
  TripletMaterial second = bcd;
  first.spanLog = spanLog;
  second.spanLog = spanLog;
  const Scalar sharedKick = materialKick(shared.x, spanLog, cut.logBeta2) * cut.invBetaMomentum2;
  return {
    .second = tripletScattering(first, cut, sineFirst, secondScale),
    .third = tripletScattering(second, cut, sineSecond, thirdScale),
    .covariance = sharedKick * (shared.m1 - shared.m2) * sineFirst * sineSecond,
  };
}

/// The same, with the scattering at `b` and `c` at pT_min from the triplets'
/// materials, each at the polar angle of its own triplet.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool fitAdjacentTriplets(const KinkTerms& first, const KinkTerms& second, const PairPoint& a, const PairPoint& b, const PairPoint& c, const PairPoint& d, const TripletMaterial& abc, const TripletMaterial& bcd, const PairCut& cut, TripletFitResult& result, Scalar secondScale = 1.F, Scalar thirdScale = 1.F)
{
  const auto scattering = adjacentScattering(abc, bcd, cut, first.sineTheta, second.sineTheta, secondScale, thirdScale);
  return fitAdjacentTriplets(first, second, a, b, c, d, scattering.second, scattering.third, result, scattering.covariance);
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRIPLETFIT_H_

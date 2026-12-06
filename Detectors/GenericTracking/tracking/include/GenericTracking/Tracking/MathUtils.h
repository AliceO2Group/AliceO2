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

/// \file MathUtils.h
/// \brief The tracking's numeric helpers: stable sinc, versine, asin(x)/x and
///        atan(x)/x and their derivatives (also of dual numbers), the U-D
///        covariance factorisation and a state's covariance in it
///        (CovarianceFactors), the chi2 quantile, the curvature radius.

#ifndef GTRK_TRACKING_MATHUTILS_H_
#define GTRK_TRACKING_MATHUTILS_H_

#include "GenericTracking/Base/Dual.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Definitions.h"

#include "CommonConstants/MathConstants.h"
#include "GPUCommonMath.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <type_traits>

namespace o2::gtrk
{

namespace detail
{

/// dSinc's series: how many of its terms a type takes, and below which
/// argument. The closed form (cos x - sinc x) / x cancels: cos x and sinc x
/// both near 1, their difference near -x^2/3, so its relative error grows as
/// about 3 eps / x^2 towards 0 (the model taken here, eps the type's
/// epsilon). The series -x/3 (1 - x^2/10 (1 - x^2/28 (1 - ...))), the n-th
/// factor x^2 / (2n (2n + 3)), alternates with shrinking terms below x = 1,
/// so its truncation after m terms is bounded by its first omitted term,
/// relative x^{2m} / prod_{n<=m} 2n (2n + 3) over 1 - x^2/10. For each m the
/// two errors meet at one argument; the type takes the fewest terms whose
/// meeting point's error is within kDSincTarget eps, and switches there:
/// below it the series, above it the closed form, neither beyond the target.
/// The model leaves out the evaluation's own rounding, which for float adds
/// about 2 eps on either side of the switch: both stay within the target for
/// |x| up to 2 with correctly rounded sin and cos, while a sin or cos about
/// one ulp off can take the closed form past it. Subnormal x has no relative
/// bound (x / 3 underflows).
inline constexpr double kDSincTarget = 8.;

[[nodiscard]] constexpr double dSincSeriesError(std::int32_t terms, double x)
{
  double error = 1.;
  for (std::int32_t n = 1; n <= terms; ++n) {
    error *= (x * x) / (2. * n * ((2. * n) + 3.));
  }
  return error / (1. - ((x * x) / 10.));
}

/// The argument in (0, 1) where `terms` terms' truncation meets the closed
/// form's cancellation 3 eps / x^2: the series' error grows with x, the closed
/// form's falls, so one bisection finds it.
[[nodiscard]] constexpr double dSincMeeting(std::int32_t terms, double eps)
{
  double low = 0.;
  double high = 1.;
  for (std::int32_t i = 0; i < 200; ++i) {
    const double middle = 0.5 * (low + high);
    (dSincSeriesError(terms, middle) < 3. * eps / (middle * middle) ? low : high) = middle;
  }
  return 0.5 * (low + high);
}

/// The fewest terms whose meeting point is within the target (at most 64).
[[nodiscard]] constexpr std::int32_t dSincTerms(double eps)
{
  std::int32_t terms = 1;
  for (; terms < 64; ++terms) {
    const double x = dSincMeeting(terms, eps);
    if (3. * eps / (x * x) <= kDSincTarget * eps) {
      break;
    }
  }
  return terms;
}

template <typename T>
struct DSincSeries {
  static constexpr double kEpsilon = static_cast<double>(std::numeric_limits<T>::epsilon());
  static constexpr std::int32_t kTerms = dSincTerms(kEpsilon);
  static constexpr T kSwitch = static_cast<T>(dSincMeeting(kTerms, kEpsilon));
};

/// The reach of `sincCosSeries`: a quarter turn, the half angle of every turn
/// a step may take (`follow::beyondHalfTurn`).
inline constexpr float kSincSeriesReach = 0.5F * kPi<float>;

/// sin(x)/x and cos(x) in float for |x| <= `kSincSeriesReach`, from their
/// Taylor series in x^2: there the first terms left out, x^14/15! and
/// x^16/16!, are below 5e-10 and 1e-10, so float's rounding sets the error
/// (sinc within 1.3 ulp, cos within 1e-7). No division and no library call:
/// on the devices the fast-math sine's absolute error would be all of a small
/// x's sin(x)/x, and the precise library sine costs its range reduction at
/// every call -- in the code, too, inlined with its large-argument path.
GPUhdi() GPUAlwaysInline() void sincCosSeries(float x, float& sincX, float& cosX)
{
  const float x2 = x * x;
  sincX = 1.F + x2 * (-1.F / 6.F + x2 * (1.F / 120.F + x2 * (-1.F / 5040.F + x2 * (1.F / 362880.F + x2 * (-1.F / 39916800.F + x2 * (1.F / 6227020800.F))))));
  cosX = 1.F + x2 * (-1.F / 2.F + x2 * (1.F / 24.F + x2 * (-1.F / 720.F + x2 * (1.F / 40320.F + x2 * (-1.F / 3628800.F + x2 * (1.F / 479001600.F + x2 * (-1.F / 87178291200.F)))))));
}

} // namespace detail

/// sin(x)/x, 1 at 0. The quotient does not cancel: accurate to rounding for
/// every x but 0, which it takes exactly. In float within a quarter turn the
/// series (`detail::sincCosSeries`); beyond it `sinOf`, whose device
/// approximation's absolute error over |x| > pi/2 stays below 1.3e-7.
template <typename T>
GPUhdi() GPUAlwaysInline() T sinc(T x)
{
  if constexpr (std::is_same_v<T, float>) {
    if (o2::gpu::GPUCommonMath::Abs(x) <= detail::kSincSeriesReach) {
      float sincX = 1.F;
      float cosX = 1.F;
      detail::sincCosSeries(x, sincX, cosX);
      return sincX;
    }
  }
  return exactlyEqual(x, T(0)) ? T(1) : sinOf(x) / x;
}

/// (1 - cos(x)) / x without forming the cancelling subtraction: x sinc(x/2)^2 / 2.
template <typename T>
GPUhdi() GPUAlwaysInline() T versine(T x)
{
  const T h = sinc<T>(x / T(2));
  return T(0.5) * x * h * h;
}

/// sinc(x) and versine(x) of one angle from one sincos of x / 2, h: sin(x) =
/// 2 sin(h) cos(h) and 1 - cos(x) = 2 sin(h)^2, so sinc(x) = sinc(h) cos(h)
/// and versine(x) = x sinc(h)^2 / 2, neither cancelling. One evaluation
/// instead of the two sines `sinc` and `versine` take apart; in float within
/// a quarter turn of h the series (`detail::sincCosSeries`), beyond it sinc(h)
/// from `sincosOf`'s sine (as `sinc`), 1 where h is 0 (x/2 can underflow where
/// x is not).
template <typename T>
GPUhdi() GPUAlwaysInline() void sincVersine(T x, T& sincX, T& versineX)
{
  const T h = x / T(2);
  if constexpr (std::is_same_v<T, float>) {
    if (o2::gpu::GPUCommonMath::Abs(h) <= detail::kSincSeriesReach) {
      float sincH = 1.F;
      float c = 1.F;
      detail::sincCosSeries(h, sincH, c);
      sincX = sincH * c;
      versineX = 0.5F * x * sincH * sincH;
      return;
    }
  }
  T s = T(0);
  T c = T(1);
  sincosOf(h, s, c);
  const T sincH = exactlyEqual(h, T(0)) ? T(1) : s / h;
  sincX = sincH * c;
  versineX = T(0.5) * x * sincH * sincH;
}

/// d/dx of sinc: its series below the type's switch, the closed form
/// (cos x - sinc x) / x above, each within `detail::kDSincTarget` eps of the
/// truth by the model of `detail::DSincSeries` and its rounding (sin and cos
/// correctly rounded, normal x).
template <typename T>
GPUhdi() GPUAlwaysInline() T dSinc(T x)
{
  using Series = detail::DSincSeries<T>;
  if (o2::gpu::GPUCommonMath::Abs(x) < Series::kSwitch) {
    const T x2 = x * x;
    T nested = T(1);
    for (std::int32_t n = Series::kTerms - 1; n >= 1; --n) {
      nested = T(1) - (x2 * nested * (T(1) / T(2 * n * ((2 * n) + 3))));
    }
    return -(x / T(3)) * nested;
  }
  return (cosOf(x) - sinc<T>(x)) / x;
}

/// d/dx of versine, from the half angle h = x/2 without cancelling:
/// V'(x) = sinc(x) - V(x)/x = H (cos h - H/2), H = sinc(h); 1/2 at 0.
template <typename T>
GPUhdi() GPUAlwaysInline() T dVersine(T x)
{
  const T h = x / T(2);
  const T sincH = sinc<T>(h);
  return sincH * (cosOf(h) - (T(0.5) * sincH));
}

/// sinc of a dual number: the value and its derivative chained.
template <std::int32_t N, typename T, typename G>
[[nodiscard]] GPUhdi() dual::Dual<N, T, G> sinc(const dual::Dual<N, T, G>& a)
{
  return dual::chain(a, sinc<T>(a.v), dSinc<T>(a.v));
}

namespace detail
{

/// Column-major strict-upper index. The caller supplies first < second.
GPUhdi() GPUAlwaysInline() constexpr std::uint32_t strictUpperIndex(std::uint32_t first, std::uint32_t second) { return (second * (second - 1)) / 2 + first; }

/// Factor a packed symmetric positive-definite matrix as U D U^T. U is unit
/// upper triangular, so only its strict upper triangle is stored. Working
/// from the last column towards the first keeps differently scaled state
/// coordinates in D instead of mixing their scales in a square root.
template <typename T>
GPUhdi() GPUAlwaysInline() void factorUD(const T (&matrix)[kBoundCovSize], T (&upper)[kBoundUpperSize], T (&diagonal)[kNBoundParams])
{
  for (std::uint32_t column = kNBoundParams; column-- > 0;) {
    T pivot = matrix[covIndex(column, column)];
    for (std::uint32_t k = column + 1; k < kNBoundParams; ++k) {
      const T value = upper[strictUpperIndex(column, k)];
      pivot -= value * value * diagonal[k];
    }
    diagonal[column] = pivot;

    for (std::uint32_t row = 0; row < column; ++row) {
      T value = matrix[covIndex(row, column)];
      for (std::uint32_t k = column + 1; k < kNBoundParams; ++k) {
        value -= upper[strictUpperIndex(row, k)] * upper[strictUpperIndex(column, k)] * diagonal[k];
      }
      upper[strictUpperIndex(row, column)] = value / pivot;
    }
  }
}

/// Bierman's scalar measurement update of a U D U^T covariance.
///
/// The posterior is formed by updating its factors rather than subtracting
/// K H P from P. This is the important numerical property when a precise
/// cluster follows a diffuse track prior: the small posterior variance is
/// produced by multiplication and division, never as the difference of two
/// nearly equal floats. The gain updates the state mean; the return value
/// is the innovation variance, `H P H^T + variance`, for the chi2.
template <typename T>
GPUhdi() GPUAlwaysInline() T updateUD(T (&upper)[kBoundUpperSize], T (&diagonal)[kNBoundParams], const T (&measurement)[kNBoundParams], T variance, T (&gain)[kNBoundParams])
{
  T projected[kNBoundParams]{};
  T weighted[kNBoundParams]{};
  for (std::uint32_t column = 0; column < kNBoundParams; ++column) {
    projected[column] = measurement[column];
    for (std::uint32_t row = 0; row < column; ++row) {
      projected[column] += upper[strictUpperIndex(row, column)] * measurement[row];
    }
    weighted[column] = diagonal[column] * projected[column];
  }

  T numerator[kNBoundParams]{};
  T innovation = variance;
  for (std::uint32_t column = 0; column < kNBoundParams; ++column) {
    const T previousInnovation = innovation;
    innovation += projected[column] * weighted[column];
    const T factor = projected[column] / previousInnovation;
    diagonal[column] *= previousInnovation / innovation;

    for (std::uint32_t row = 0; row < column; ++row) {
      const std::uint32_t index = strictUpperIndex(row, column);
      const T value = upper[index];
      upper[index] = value - factor * numerator[row];
      numerator[row] += weighted[column] * value;
    }
    numerator[column] += weighted[column];
  }

  for (std::uint32_t row = 0; row < kNBoundParams; ++row) {
    gain[row] = numerator[row] / innovation;
  }
  return innovation;
}

/// The factors of U D U^T + c a a^T, c >= 0, in place (Agee and Turner's
/// rank-one update, as in Bierman's "Factorization Methods for Discrete
/// Sequential Estimation"): from the last column to the first, a's entry in
/// each column is absorbed into that column's pivot, and what is left of a,
/// with the remaining weight, goes on to the columns before. Every pivot
/// grows, so the update never subtracts. A zero pivot that stays zero (a
/// diffuse filter's factors, `DiffuseFactors`) passes the update on
/// unchanged. \a a is overwritten.
template <typename T>
GPUhdi() GPUAlwaysInline() void rankOneUpdateUD(T (&upper)[kBoundUpperSize], T (&diagonal)[kNBoundParams], T c, T (&a)[kNBoundParams])
{
  for (std::uint32_t column = kNBoundParams; column-- > 0;) {
    const T entry = a[column];
    const T pivot = diagonal[column] + (c * entry * entry);
    if (!(pivot > T(0))) {
      continue;
    }
    const T gain = c * entry / pivot;
    c *= diagonal[column] / pivot;
    diagonal[column] = pivot;
    for (std::uint32_t row = 0; row < column; ++row) {
      const std::uint32_t index = strictUpperIndex(row, column);
      a[row] -= entry * upper[index];
      upper[index] += gain * a[row];
    }
  }
}

/// Reconstruct a packed symmetric covariance from its U D U^T factors.
template <typename T>
GPUhdi() GPUAlwaysInline() void covarianceFromUD(const T (&upper)[kBoundUpperSize], const T (&diagonal)[kNBoundParams], T (&matrix)[kBoundCovSize])
{
  for (std::uint32_t row = 0; row < kNBoundParams; ++row) {
    for (std::uint32_t col = 0; col <= row; ++col) {
      T value = diagonal[row];
      if (col < row) {
        value *= upper[strictUpperIndex(col, row)];
      }
      for (std::uint32_t k = row + 1; k < kNBoundParams; ++k) {
        value += upper[strictUpperIndex(row, k)] * diagonal[k] * upper[strictUpperIndex(col, k)];
      }
      matrix[covIndex(row, col)] = value;
    }
  }
}

} // namespace detail

/// A state's covariance as P = U D U^T: U unit upper triangular, of which the
/// strict upper triangle is stored (`detail::strictUpperIndex`), and D
/// diagonal. A filter pass carries its covariance in this form from one
/// update to the next: the step's prediction is formed on the factors
/// (transportFactors) and the update updates them (updateWithMeasurement), so
/// no predicted P is ever rounded to float. Rounding it loses the variance a
/// precise measurement leaves once a diffuse direction is carried over a long
/// lever arm.
struct CovarianceFactors {
  Scalar upper[kBoundUpperSize]{};
  Scalar diagonal[kNBoundParams]{};
};

/// Whether every factor in D is positive; written so that NaN fails, without
/// an algorithm device code lacks.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool positiveDiagonal(const CovarianceFactors& factors)
{
  bool positive = true;
  for (const Scalar d : factors.diagonal) {
    positive = positive && d > 0.F;
  }
  return positive;
}

/// A covariance's factors, and the covariance from them (CovarianceFactors).
[[nodiscard]] GPUhdi() GPUAlwaysInline() CovarianceFactors factorCovariance(const Scalar (&cov)[kBoundCovSize])
{
  CovarianceFactors factors;
  detail::factorUD(cov, factors.upper, factors.diagonal);
  return factors;
}

GPUhdi() GPUAlwaysInline() void covarianceFromFactors(const CovarianceFactors& factors, Scalar (&cov)[kBoundCovSize]) { detail::covarianceFromUD(factors.upper, factors.diagonal, cov); }

namespace detail
{

/// asin(x) / x, 1 at 0: the quotient does not cancel.
template <typename T>
GPUhdi() GPUAlwaysInline() T asinOverArgument(T x)
{
  return exactlyEqual(x, T(0)) ? T(1) : asinOf(x) / x;
}

/// atan(x) / x, 1 at 0: the quotient does not cancel.
template <typename T>
[[nodiscard]] GPUhdi() GPUAlwaysInline() T atanOverArgument(T x)
{
  return exactlyEqual(x, T(0)) ? T(1) : atanOf(x) / x;
}

template <typename T>
struct AsinOverArgument {
  T value;      ///< A = asin(x) / x
  T derivative; ///< dA / dx
  T angle;      ///< asin(x)
};

/// `asinOverArgument(x)` and its derivative with one asin; the value is
/// `asinOverArgument(x)` to the bit. With theta = asin x, A = theta / sin theta
/// = 1 / sinc(theta), so dA/dx = -sinc'(theta) A^2 / cos theta: `dSinc`'s
/// accuracy without the closed form's cancellation, cos theta as
/// sqrt((1 - x)(1 + x)), which keeps its digits as x nears 1 (where the
/// derivative is infinite).
template <typename T>
GPUhdi() GPUAlwaysInline() AsinOverArgument<T> asinOverArgumentWithDerivative(T x)
{
  const T angle = asinOf(x);
  if (exactlyEqual(x, T(0))) {
    return {.value = T(1), .derivative = T(0), .angle = angle};
  }
  const T value = angle / x;
  const T root = sqrtOf((T(1) - x) * (T(1) + x));
  return {.value = value, .derivative = -dSinc<T>(angle) * value * value / root, .angle = angle};
}

/// asin(x) / x of a dual number: the value and its derivative chained.
template <std::int32_t N, typename T, typename G>
[[nodiscard]] GPUhdi() dual::Dual<N, T, G> asinOverArgument(const dual::Dual<N, T, G>& a)
{
  const auto both = asinOverArgumentWithDerivative<T>(a.v);
  return dual::chain(a, both.value, both.derivative);
}

/// Signed-curvature chord length converted to positive transverse arc length.
template <typename T>
GPUhdi() GPUAlwaysInline() T transverseArc(T curvature, T dx, T dy)
{
  const T chord = sqrtOf(dx * dx + dy * dy);
  // A chord of one diameter is half a turn; rounding must not push past it.
  const T halfTurnSine = o2::gpu::GPUCommonMath::Clamp(T(0.5) * curvature * chord, T(-1), T(1));
  return chord * asinOverArgument(halfTurnSine);
}

/// The regularised lower incomplete gamma function P(a, x): its series below
/// x = a + 1, and its continued fraction above (Numerical Recipes, 6.2).
[[nodiscard]] inline double regularizedGammaP(double a, double x)
{
  if (!(x > 0.)) {
    return 0.;
  }
  const double logPrefactor = (a * std::log(x)) - x - std::lgamma(a);
  if (x < a + 1.) {
    double term = 1. / a;
    double sum = term;
    for (std::int32_t n = 1; n < 1000 && std::abs(term) > std::abs(sum) * 1.e-16; ++n) {
      term *= x / (a + n);
      sum += term;
    }
    return sum * std::exp(logPrefactor);
  }
  constexpr double kTiny = 1.e-300;
  double b = x + 1. - a;
  double c = 1. / kTiny;
  double d = 1. / b;
  double h = d;
  for (std::int32_t n = 1; n < 1000; ++n) {
    const double an = -n * (n - a);
    b += 2.;
    d = (an * d) + b;
    d = std::abs(d) < kTiny ? kTiny : d;
    c = b + (an / c);
    c = std::abs(c) < kTiny ? kTiny : c;
    d = 1. / d;
    const double step = d * c;
    h *= step;
    if (std::abs(step - 1.) < 1.e-16) {
      break;
    }
  }
  return 1. - (std::exp(logPrefactor) * h);
}

} // namespace detail

/// The chi2 with ndf degrees of freedom that a fit passes at the confidence
/// of nSigma of a Gaussian, two-sided. The distribution P(ndf/2, x/2) is
/// inverted by bisection. ROOT's `chisquared_quantile` has this contract; not
/// in a header the device units read.
[[nodiscard]] inline double chiSquareQuantile(std::int32_t ndf, double nSigma)
{
  const double confidence = std::erf(nSigma / std::numbers::sqrt2);
  const double half = 0.5 * static_cast<double>(ndf);
  const auto distribution = [half](double x) { return detail::regularizedGammaP(half, 0.5 * x); };
  double low = 0.;
  double high = 1.;
  while (distribution(high) < confidence) {
    low = high;
    high *= 2.;
  }
  for (std::int32_t i = 0; i < 100; ++i) {
    const double middle = 0.5 * (low + high);
    (distribution(middle) < confidence ? low : high) = middle;
  }
  return 0.5 * (low + high);
}

/// Transverse radius of curvature [cm] for a particle with the supplied
/// transverse momentum in a solenoid field.
///
/// B2C is negative by convention, so only the magnitude enters the radius.
template <typename T>
GPUhdi() GPUAlwaysInline() T curvatureRadius(T minPtGeV, T bzKiloGauss)
{
  const T perPt = o2::gpu::GPUCommonMath::Abs(static_cast<T>(o2::constants::math::B2C) * bzKiloGauss);
  return perPt > T(0) ? minPtGeV / perPt : T(0);
}

/// Transverse arc from the origin to a point at the supplied radius.
template <typename T>
GPUhdi() GPUAlwaysInline() T transverseArcAtRadius(T curvature, T radius)
{
  return curvature > T(0) ? detail::transverseArc(curvature, radius, T(0)) : radius;
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_MATHUTILS_H_

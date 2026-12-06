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

/// \file Dual.h
/// \brief Forward differentiation: a value carried with its derivatives by N
///        inputs (a dual number), the arithmetic and the functions on it.

#ifndef GTRK_BASE_DUAL_H_
#define GTRK_BASE_DUAL_H_

#include "GenericTracking/Base/ElementaryMath.h"

#include "GPUCommonDef.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace o2::gtrk::dual
{

/// A value and its derivatives by N inputs: forward differentiation, the
/// value in the arithmetic T (double or float), the derivatives in G (T's
/// by default; float under a double value where the derivatives need no
/// more than float's precision, as in a fit of float measurements).
template <std::int32_t N, typename T = double, typename G = T>
struct Dual {
  static constexpr std::int32_t kInputs = N;
  using Value = T;
  using Derivative = G;
  T v = 0.;
  std::array<G, std::size_t{N}> d{};
};

/// A scalar or a dual number's arithmetic (its value's).
template <typename T>
struct ScalarOf {
  using type = T; // NOLINT(readability-identifier-naming): a type trait's member
};
template <std::int32_t N, typename T, typename G>
struct ScalarOf<Dual<N, T, G>> {
  using type = T; // NOLINT(readability-identifier-naming): a type trait's member
};

template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> operator+(const Dual<N, T, G>& a, const Dual<N, T, G>& b)
{
  Dual<N, T, G> r{a.v + b.v};
  for (std::uint32_t i = 0; i < r.d.size(); ++i) {
    r.d[i] = a.d[i] + b.d[i];
  }
  return r;
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> operator-(const Dual<N, T, G>& a, const Dual<N, T, G>& b)
{
  Dual<N, T, G> r{a.v - b.v};
  for (std::uint32_t i = 0; i < r.d.size(); ++i) {
    r.d[i] = a.d[i] - b.d[i];
  }
  return r;
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> operator-(const Dual<N, T, G>& a)
{
  Dual<N, T, G> r{-a.v};
  for (std::uint32_t i = 0; i < r.d.size(); ++i) {
    r.d[i] = -a.d[i];
  }
  return r;
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> operator*(const Dual<N, T, G>& a, const Dual<N, T, G>& b)
{
  Dual<N, T, G> r{a.v * b.v};
  const auto av = static_cast<G>(a.v);
  const auto bv = static_cast<G>(b.v);
  for (std::uint32_t i = 0; i < r.d.size(); ++i) {
    r.d[i] = a.d[i] * bv + av * b.d[i];
  }
  return r;
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> operator/(const Dual<N, T, G>& a, const Dual<N, T, G>& b)
{
  Dual<N, T, G> r{a.v / b.v};
  // the derivatives by one reciprocal: a division per input is the costliest
  // arithmetic on a device
  const auto inverse = static_cast<G>(T(1.) / b.v);
  const auto rv = static_cast<G>(r.v);
  for (std::uint32_t i = 0; i < r.d.size(); ++i) {
    r.d[i] = (a.d[i] - rv * b.d[i]) * inverse;
  }
  return r;
}
/// A constant times a dual number: the constant taken in the dual's
/// arithmetic.
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> operator*(std::type_identity_t<T> a, const Dual<N, T, G>& b)
{
  Dual<N, T, G> r{a * b.v};
  const auto ag = static_cast<G>(a);
  for (std::uint32_t i = 0; i < r.d.size(); ++i) {
    r.d[i] = ag * b.d[i];
  }
  return r;
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> operator+(const Dual<N, T, G>& a, std::type_identity_t<T> b)
{
  Dual<N, T, G> r = a;
  r.v += b;
  return r;
}
/// f(a) with f'(a) given.
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> chain(const Dual<N, T, G>& a, T value, T derivative)
{
  Dual<N, T, G> r{value};
  const auto slope = static_cast<G>(derivative);
  for (std::uint32_t i = 0; i < r.d.size(); ++i) {
    r.d[i] = slope * a.d[i];
  }
  return r;
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> sinOf(const Dual<N, T, G>& a)
{
  return chain(a, o2::gtrk::sinOf(a.v), o2::gtrk::cosOf(a.v));
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> cosOf(const Dual<N, T, G>& a)
{
  return chain(a, o2::gtrk::cosOf(a.v), -o2::gtrk::sinOf(a.v));
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> sqrtOf(const Dual<N, T, G>& a)
{
  const T root = o2::gtrk::sqrtOf(a.v);
  return chain(a, root, T(0.5) / root);
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> asinOf(const Dual<N, T, G>& a)
{
  return chain(a, o2::gtrk::asinOf(a.v), T(1.) / o2::gtrk::sqrtOf(T(1.) - (a.v * a.v)));
}
template <std::int32_t N, typename T, typename G>
GPUhdi() Dual<N, T, G> atan2Of(const Dual<N, T, G>& y, const Dual<N, T, G>& x)
{
  Dual<N, T, G> r{o2::gtrk::atan2Of(y.v, x.v)};
  const auto inverse = static_cast<G>(T(1.) / ((x.v * x.v) + (y.v * y.v)));
  const auto xv = static_cast<G>(x.v);
  const auto yv = static_cast<G>(y.v);
  for (std::uint32_t i = 0; i < r.d.size(); ++i) {
    r.d[i] = ((xv * y.d[i]) - (yv * x.d[i])) * inverse;
  }
  return r;
}

/// An input: \a value (taken in T), its derivative by itself (input
/// \a index) one.
template <std::int32_t N, typename T = double, typename G = T>
[[nodiscard]] GPUhdi() Dual<N, T, G> variable(std::type_identity_t<T> value, std::uint32_t index)
{
  Dual<N, T, G> r{value};
  r.d[index] = G(1.);
  return r;
}

/// A value, of a dual number or of a scalar.
template <std::int32_t N, typename T, typename G>
[[nodiscard]] GPUhdi() T valueOf(const Dual<N, T, G>& a)
{
  return a.v;
}
[[nodiscard]] GPUhdi() double valueOf(double a) { return a; }
[[nodiscard]] GPUhdi() float valueOf(float a) { return a; }

} // namespace o2::gtrk::dual

#endif // GTRK_BASE_DUAL_H_

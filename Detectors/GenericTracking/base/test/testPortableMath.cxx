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

/// \file testPortableMath.cxx
/// \brief The deterministic build's sin, cos, atan, atan2, asin and log
///        (PortableMath.h) against 64-bit significands: fdlibm's accuracy, and the
///        special values. That they give the device the same bits is
///        testDeviceRuntime.cxx's.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK PortableMath
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/PortableMath.h"

#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/random/mersenne_twister.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace portable = o2::gtrk::portable;
namespace mp = boost::multiprecision;
using o2::gtrk::sameBits;

namespace
{

/// The references: 64-bit significands, 11 bits more than double's, in
/// software, as long double is double on some targets (Apple's arm64).
using Reference = mp::cpp_bin_float_double_extended;
/// exp's: its argument reduction's absolute error becomes the result's
/// relative one, which with 64 bits reaches a sizeable part of a double's
/// ulp towards |x| = 709.
using ExpReference = mp::cpp_bin_float_quad;

/// log(\a x) in ExpReference's precision: from double's, Halley's steps on
/// exp (cubic: two take its error from 1e-16 to below the reference's).
/// boost's own log reaches its epsilon through an expression template that
/// clang-analyzer takes for a dangling stack address.
Reference logReference(double x)
{
  ExpReference y{std::log(x)};
  for (std::int32_t k = 0; k < 2; ++k) {
    const ExpReference e = mp::exp(y);
    y += 2 * (ExpReference{x} - e) / (ExpReference{x} + e);
  }
  return Reference{y};
}

/// |value - exact| in units of the last place of \a value.
double ulpError(double value, const Reference& exact)
{
  const double ulp = std::nextafter(std::abs(value), std::numeric_limits<double>::infinity()) - std::abs(value);
  return static_cast<double>(mp::abs(Reference{value} - exact) / ulp);
}

std::vector<double> uniform(double low, double high, std::size_t count, std::uint64_t seed)
{
  boost::random::mt19937_64 generator{seed};
  const boost::random::uniform_real_distribution<double> distribution{low, high};
  std::vector<double> values(count);
  for (auto& value : values) {
    value = distribution(generator);
  }
  return values;
}

/// Arguments within a few ulp of multiples of pi/2, where the reduction
/// cancels most: the 2nd and 3rd rounds of remPio2.
std::vector<double> nearMultiplesOfHalfPi()
{
  std::vector<double> values;
  for (std::int32_t n = -2000; n <= 2000; ++n) {
    double x = n * (o2::gtrk::kPi<double> / 2.);
    for (std::int32_t step = 0; step < 4; ++step) {
      values.push_back(x);
      x = std::nextafter(x, std::numeric_limits<double>::infinity());
    }
  }
  values.push_back(6381956970095103.0 * 0x1p-50); // 5.67e0, a hard case of Kahan's
  values.push_back(1.e6);
  values.push_back(-1.6e6);
  return values;
}

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

} // namespace

BOOST_AUTO_TEST_CASE(SinAndCosWithinAnUlp)
{
  auto values = uniform(-50., 50., 100'000U, 1U);
  const auto small = uniform(-1.e-3, 1.e-3, 10'000U, 2U);
  const auto hard = nearMultiplesOfHalfPi();
  values.insert(values.end(), small.begin(), small.end());
  values.insert(values.end(), hard.begin(), hard.end());
  double worstSin = 0.;
  double worstCos = 0.;
  for (const double x : values) {
    worstSin = std::max(worstSin, ulpError(portable::sin(x), mp::sin(Reference{x})));
    worstCos = std::max(worstCos, ulpError(portable::cos(x), mp::cos(Reference{x})));
  }
  BOOST_TEST_MESSAGE("sin " << worstSin << " ulp, cos " << worstCos << " ulp");
  BOOST_TEST(worstSin < 1.);
  BOOST_TEST(worstCos < 1.);
}

BOOST_AUTO_TEST_CASE(AtanAndAsinWithinAnUlp)
{
  auto values = uniform(-4., 4., 100'000U, 3U);
  const auto wide = uniform(-1.e8, 1.e8, 10'000U, 4U);
  values.insert(values.end(), wide.begin(), wide.end());
  double worstAtan = 0.;
  for (const double x : values) {
    worstAtan = std::max(worstAtan, ulpError(portable::atan(x), mp::atan(Reference{x})));
  }
  double worstAsin = 0.;
  for (const double x : uniform(-1., 1., 100'000U, 5U)) {
    worstAsin = std::max(worstAsin, ulpError(portable::asin(x), mp::asin(Reference{x})));
  }
  for (const double x : {0.49999999999999994, 0.5, 0.97499999999999998, 0.975, 0.99999999999999989}) {
    worstAsin = std::max(worstAsin, ulpError(portable::asin(x), mp::asin(Reference{x})));
    worstAsin = std::max(worstAsin, ulpError(portable::asin(-x), mp::asin(Reference{-x})));
  }
  BOOST_TEST_MESSAGE("atan " << worstAtan << " ulp, asin " << worstAsin << " ulp");
  BOOST_TEST(worstAtan < 1.);
  BOOST_TEST(worstAsin < 1.);
}

BOOST_AUTO_TEST_CASE(Atan2WithinTwoUlpInEveryQuadrant)
{
  const auto ys = uniform(-3., 3., 100'000U, 6U);
  const auto xs = uniform(-3., 3., 100'000U, 7U);
  double worst = 0.;
  for (std::size_t i = 0; i < ys.size(); ++i) {
    worst = std::max(worst, ulpError(portable::atan2(ys[i], xs[i]), mp::atan2(Reference{ys[i]}, Reference{xs[i]})));
  }
  // The propagator's turn: sine and cosine of up to about 100 degrees.
  const auto sines = uniform(-1., 1., 100'000U, 8U);
  const auto cosines = uniform(-0.2, 1., 100'000U, 9U);
  for (std::size_t i = 0; i < sines.size(); ++i) {
    worst = std::max(worst, ulpError(portable::atan2(sines[i], cosines[i]), mp::atan2(Reference{sines[i]}, Reference{cosines[i]})));
  }
  BOOST_TEST_MESSAGE("atan2 " << worst << " ulp");
  BOOST_TEST(worst < 2.);
}

BOOST_AUTO_TEST_CASE(LogWithinAnUlp)
{
  auto values = uniform(0., 4., 100'000U, 10U);
  const auto nearOne = uniform(1. - 1.e-6, 1. + 1.e-6, 10'000U, 11U);
  values.insert(values.end(), nearOne.begin(), nearOne.end());
  // No subnormals: the test links O2's libO2GPUDataTypes.so, which sets the
  // host's DAZ at load (crtfastmath.o), and under DAZ one reads as zero.
  for (const double x : {1.e-300, std::numeric_limits<double>::min(), 1.e-200, 1.e300, std::numeric_limits<double>::max(), 2., 0.5}) {
    values.push_back(x);
  }
  double worst = 0.;
  for (const double x : values) {
    if (x > 0.) {
      worst = std::max(worst, ulpError(portable::log(x), logReference(x)));
    }
  }
  BOOST_TEST_MESSAGE("log " << worst << " ulp");
  BOOST_TEST(worst < 1.);
}

BOOST_AUTO_TEST_CASE(ExpWithinAnUlp)
{
  // No results below the smallest normal (x < -708.4), for DAZ as in LogWithinAnUlp.
  auto values = uniform(-708., 709.7, 100'000U, 12U);
  const auto small = uniform(-1., 1., 10'000U, 13U);
  values.insert(values.end(), small.begin(), small.end());
  const auto tiny = uniform(-1.e-8, 1.e-8, 1'000U, 14U);
  values.insert(values.end(), tiny.begin(), tiny.end());
  double worst = 0.;
  for (const double x : values) {
    worst = std::max(worst, ulpError(portable::exp(x), Reference{mp::exp(ExpReference{x})}));
  }
  BOOST_TEST_MESSAGE("exp " << worst << " ulp");
  BOOST_TEST(worst < 1.);
}

BOOST_AUTO_TEST_CASE(SpecialValues)
{
  BOOST_TEST(sameBits(portable::sin(0.), 0.));
  BOOST_TEST(sameBits(portable::sin(-0.), -0.));
  BOOST_TEST(sameBits(portable::cos(0.), 1.));
  BOOST_TEST(sameBits(portable::cos(-0.), 1.));
  BOOST_TEST(std::isnan(portable::sin(kInf)));
  BOOST_TEST(std::isnan(portable::cos(-kInf)));
  BOOST_TEST(std::isnan(portable::sin(kNaN)));

  BOOST_TEST(sameBits(portable::atan(-0.), -0.));
  BOOST_TEST(sameBits(portable::atan(kInf), o2::gtrk::kPi<double> / 2.));
  BOOST_TEST(sameBits(portable::atan(-kInf), -o2::gtrk::kPi<double> / 2.));
  BOOST_TEST(std::isnan(portable::atan(kNaN)));

  BOOST_TEST(sameBits(portable::atan2(0., 1.), 0.));
  BOOST_TEST(sameBits(portable::atan2(-0., 1.), -0.));
  BOOST_TEST(sameBits(portable::atan2(0., 0.), 0.));
  BOOST_TEST(sameBits(portable::atan2(-0., 0.), -0.));
  BOOST_TEST(sameBits(portable::atan2(0., -0.), o2::gtrk::kPi<double>));
  BOOST_TEST(sameBits(portable::atan2(-0., -0.), -o2::gtrk::kPi<double>));
  BOOST_TEST(sameBits(portable::atan2(0., -1.), o2::gtrk::kPi<double>));
  BOOST_TEST(sameBits(portable::atan2(-0., -1.), -o2::gtrk::kPi<double>));
  BOOST_TEST(sameBits(portable::atan2(1., 0.), o2::gtrk::kPi<double> / 2.));
  BOOST_TEST(sameBits(portable::atan2(-1., -0.), -o2::gtrk::kPi<double> / 2.));
  BOOST_TEST(sameBits(portable::atan2(kInf, kInf), o2::gtrk::kPi<double> / 4.));
  BOOST_TEST(sameBits(portable::atan2(-kInf, -kInf), -3. * o2::gtrk::kPi<double> / 4.));
  BOOST_TEST(sameBits(portable::atan2(1., kInf), 0.));
  BOOST_TEST(sameBits(portable::atan2(-1., kInf), -0.));
  BOOST_TEST(sameBits(portable::atan2(1., -kInf), o2::gtrk::kPi<double>));
  BOOST_TEST(sameBits(portable::atan2(-kInf, 1.), -o2::gtrk::kPi<double> / 2.));
  BOOST_TEST(sameBits(portable::atan2(1.e300, 1.e-300), o2::gtrk::kPi<double> / 2.));
  BOOST_TEST(sameBits(portable::atan2(1.e-300, -1.e300), o2::gtrk::kPi<double>));
  BOOST_TEST(sameBits(portable::atan2(0.5, 1.), portable::atan(0.5)));
  BOOST_TEST(std::isnan(portable::atan2(kNaN, 1.)));
  BOOST_TEST(std::isnan(portable::atan2(1., kNaN)));

  BOOST_TEST(sameBits(portable::asin(1.), o2::gtrk::kPi<double> / 2.));
  BOOST_TEST(sameBits(portable::asin(-1.), -o2::gtrk::kPi<double> / 2.));
  BOOST_TEST(sameBits(portable::asin(-0.), -0.));
  BOOST_TEST(std::isnan(portable::asin(1.0000000000000002)));
  BOOST_TEST(std::isnan(portable::asin(-2.)));

  BOOST_TEST(sameBits(portable::log(1.), 0.));
  BOOST_TEST(sameBits(portable::log(0.), -kInf));
  BOOST_TEST(sameBits(portable::log(-0.), -kInf));
  BOOST_TEST(sameBits(portable::log(kInf), kInf));
  BOOST_TEST(std::isnan(portable::log(-1.)));
  BOOST_TEST(std::isnan(portable::log(-kInf)));
  BOOST_TEST(std::isnan(portable::log(kNaN)));

  BOOST_TEST(sameBits(portable::exp(0.), 1.));
  BOOST_TEST(sameBits(portable::exp(-0.), 1.));
  BOOST_TEST(sameBits(portable::exp(kInf), kInf));
  BOOST_TEST(sameBits(portable::exp(-kInf), 0.));
  BOOST_TEST(sameBits(portable::exp(710.), kInf));
  BOOST_TEST(sameBits(portable::exp(-746.), 0.));
  BOOST_TEST(std::isnan(portable::exp(kNaN)));
}

/// Invalid arguments give one NaN, the same bits everywhere, not whichever
/// NaN the target's arithmetic makes.
BOOST_AUTO_TEST_CASE(InvalidArgumentsGiveTheQuietNaN)
{
  const auto quiet = std::bit_cast<double>(0x7FF8000000000000ULL);
  BOOST_TEST(sameBits(portable::sin(kInf), quiet));
  BOOST_TEST(sameBits(portable::cos(-kInf), quiet));
  BOOST_TEST(sameBits(portable::asin(2.), quiet));
  BOOST_TEST(sameBits(portable::log(-1.), quiet));
}

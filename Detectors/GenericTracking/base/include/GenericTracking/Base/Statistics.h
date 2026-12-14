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

/// \file Statistics.h
/// \brief The summaries of a sample the studies, tools and tests share: the
///        median, a quantile, robust widths, the mean and rms, tail and other
///        shares. Host only.

#ifndef GTRK_BASE_STATISTICS_H_
#define GTRK_BASE_STATISTICS_H_

#include "GenericTracking/Base/Definitions.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace o2::gtrk
{

/// The median of \a values, the upper of the two middle ones for an even
/// count, 0 for none. Reorders \a values (nth_element); pass a copy to keep
/// their order.
template <std::ranges::random_access_range R>
[[nodiscard]] std::ranges::range_value_t<R> median(R&& values)
{
  using T = std::ranges::range_value_t<R>;
  if (std::ranges::empty(values)) {
    return T{};
  }
  const auto middle = std::ranges::begin(values) + static_cast<std::ptrdiff_t>(std::ranges::size(values) / 2U);
  std::ranges::nth_element(std::forward<R>(values), middle);
  return *middle;
}

/// The element at rank floor(\a q (n - 1)) of \a values (n of them, not
/// empty: the caller says what an empty set gives), \a q in [0, 1]: 0 the
/// smallest, 1 the largest. Reorders \a values (nth_element).
template <std::ranges::random_access_range R>
[[nodiscard]] std::ranges::range_value_t<R> quantile(R&& values, double q)
{
  const auto at = std::ranges::begin(values) + static_cast<std::ptrdiff_t>(q * static_cast<double>(std::ranges::size(values) - 1U));
  std::ranges::nth_element(std::forward<R>(values), at);
  return *at;
}

/// Half the range of the central 68.27 % of \a values (not empty), between
/// the quantiles a Gaussian has at -1 and +1 sigma: its sigma, blind to a
/// tail. Reorders \a values.
template <std::ranges::random_access_range R>
[[nodiscard]] std::ranges::range_value_t<R> halfWidth68(R&& values)
{
  constexpr double kBelowOneSigma = 0.15865525393145707; // Phi(-1)
  const auto low = quantile(values, kBelowOneSigma);
  return static_cast<std::ranges::range_value_t<R>>(0.5 * (quantile(std::forward<R>(values), 1. - kBelowOneSigma) - low));
}

/// 1.4826 times the median absolute deviation, the factor making it a
/// Gaussian's sigma: a width blind to a tail; 0 for no values. Reorders
/// \a values.
template <std::ranges::random_access_range R>
[[nodiscard]] std::ranges::range_value_t<R> robustSigma(R&& values)
{
  using T = std::ranges::range_value_t<R>;
  const T centre = median(values);
  std::vector<T> deviations;
  deviations.reserve(std::ranges::size(values));
  for (const T value : std::forward<R>(values)) {
    deviations.push_back(std::abs(value - centre));
  }
  return static_cast<T>(1.4826 * static_cast<double>(median(deviations)));
}

/// \a part as a fraction of \a whole, and as a percentage; 0 for none.
[[nodiscard]] inline double fraction(double part, double whole) { return exactlyEqual(whole, 0.) ? 0. : part / whole; }
[[nodiscard]] inline double percent(std::uint64_t part, std::uint64_t whole) { return whole == 0U ? 0. : 100. * static_cast<double>(part) / static_cast<double>(whole); }

/// The mean of \a values and their rms about it (the standard deviation, as
/// ROOT's rms); NaN for none.
struct MeanRms {
  double mean;
  double rms;
};

template <std::ranges::input_range R>
[[nodiscard]] MeanRms meanRms(R&& values)
{
  double sum = 0.;
  double sum2 = 0.;
  std::uint64_t count = 0U;
  for (const auto value : std::forward<R>(values)) {
    sum += static_cast<double>(value);
    sum2 += static_cast<double>(value) * static_cast<double>(value);
    ++count;
  }
  if (count == 0U) {
    return {.mean = std::numeric_limits<double>::quiet_NaN(), .rms = std::numeric_limits<double>::quiet_NaN()};
  }
  const double mean = sum / static_cast<double>(count);
  return {.mean = mean, .rms = std::sqrt(std::max(sum2 / static_cast<double>(count) - (mean * mean), 0.))};
}

/// The percentage of \a values farther than \a k times \a width from
/// \a centre; 0 for none.
template <std::ranges::input_range R>
[[nodiscard]] double shareBeyond(R&& values, double centre, double width, double k)
{
  std::uint64_t beyond = 0U;
  std::uint64_t count = 0U;
  for (const auto value : std::forward<R>(values)) {
    beyond += std::abs(static_cast<double>(value) - centre) > k * width ? 1U : 0U;
    ++count;
  }
  return percent(beyond, count);
}

} // namespace o2::gtrk

#endif // GTRK_BASE_STATISTICS_H_

// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file PortableShuffle.h
/// \brief A shuffle that gives one order whatever the standard library.
///
/// `std::shuffle` draws its swaps through the library's own integer
/// distribution, which libc++ and libstdc++ implement differently: the same
/// engine shuffles two ways. Here the Fisher-Yates swaps are drawn through
/// Boost's, which is one implementation everywhere, from the engine, which
/// the standard defines bit for bit.

#ifndef GTRK_TEST_PORTABLESHUFFLE_H_
#define GTRK_TEST_PORTABLESHUFFLE_H_

#include <boost/random/uniform_int_distribution.hpp>

#include <cstddef>
#include <iterator>
#include <ranges>

namespace o2::gtrk::test
{

/// \a range in a uniformly random order drawn from \a engine.
template <std::ranges::random_access_range Range, typename Engine>
void portableShuffle(Range& range, Engine& engine)
{
  const auto first = std::ranges::begin(range);
  const auto n = static_cast<std::size_t>(std::ranges::distance(range));
  for (std::size_t i = n; i > 1U; --i) {
    const boost::random::uniform_int_distribution<std::size_t> pick(0U, i - 1U);
    std::ranges::iter_swap(first + static_cast<std::ptrdiff_t>(i - 1U), first + static_cast<std::ptrdiff_t>(pick(engine)));
  }
}

} // namespace o2::gtrk::test

#endif // GTRK_TEST_PORTABLESHUFFLE_H_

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

/// \file testTrackSelectionModel.cxx
/// \brief The loading of the ONNX models (TrackSelectionModel.h)

#define BOOST_TEST_MODULE Test GenericTracking TrackSelectionModel
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK

#include "GenericTracking/Tracking/TrackSelectionModel.h"

#include <boost/test/unit_test.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#ifdef __SSE2__
#include <xmmintrin.h>
#endif

namespace o2::gtrk
{

namespace
{

/// y = x_0 + 2 x_1, for any number of records.
constexpr std::array<char, 93> kOnnx{8, 7, 18, 0, 58, 81, 10, 17, 10, 1, 120, 10, 1, 119, 18, 1, 121, 34, 6, 77, 97, 116, 77, 117, 108, 18, 1, 103, 42, 19, 8, 2, 8, 1, 16, 1, 66, 1, 119, 74, 8, 0, 0, '\x80', 63, 0, 0, 0, 64, 90, 17, 10, 1, 120, 18, 12, 10, 10, 8, 1, 18, 6, 10, 0, 10, 2, 8, 2, 98, 17, 10, 1, 121, 18, 12, 10, 10, 8, 1, 18, 6, 10, 0, 10, 2, 8, 1, 66, 4, 10, 0, 16, 13};

/// Whether the calling thread makes a result below the normal floats zero.
bool flushes()
{
  const volatile float least = std::numeric_limits<float>::min();
  const volatile float half = least * 0.5F;
  return !(half > 0.F);
}

} // namespace

/// A thread that flushes denormals still does after a model is loaded, and a
/// model that does not fit is refused. One case: only the process's first
/// session could change the mode.
BOOST_AUTO_TEST_CASE(AModelIsLoadedAndScores)
{
#ifdef __SSE2__
  // Flush to zero and denormals are zero.
  constexpr std::uint32_t kFlush = 0x8040U;
  _mm_setcsr(_mm_getcsr() | kFlush);
#endif
  const bool before = flushes();
  const auto model = loadTrackSelectionModel(kOnnx, 2U);
  BOOST_TEST(flushes() == before);
#ifdef __SSE2__
  BOOST_TEST((_mm_getcsr() & kFlush) == kFlush);
#endif
  std::vector<float> inputs{1.F, 2.F, 3.F, 4.F};
  std::array<float, 2> scores{};
  model->score(inputs, scores);
  BOOST_TEST(scores == (std::array<float, 2>{5.F, 11.F}), boost::test_tools::per_element());
  BOOST_CHECK_THROW(static_cast<void>(loadTrackSelectionModel(kOnnx, 3U)), std::runtime_error);
}

} // namespace o2::gtrk

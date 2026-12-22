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

#define BOOST_TEST_MODULE Test TrackLinRef
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <array>
#include <tuple>
#include "ReconstructionDataFormats/Track.h"

namespace o2
{

// Propagation with a linearisation reference: in a field (0, 0, Bz) the overload taking the field vector must agree with the
// Bz-only one, also if q/pt of the track and of its reference have opposite signs.
template <typename value_T>
void compareFieldOverloads(value_T q2ptTrack, value_T q2ptRef, value_T bz, value_T tolerance)
{
  using Track = o2::track::TrackParametrizationWithError<value_T>;
  using TrackPar = o2::track::TrackParametrization<value_T>;
  const std::array<value_T, o2::track::kNParams> par{0.5, 1., 0.1, 0.3, q2ptTrack};
  const std::array<value_T, o2::track::kCovMatSize> cov{1e-2,
                                                        0., 1e-2,
                                                        0., 0., 1e-4,
                                                        0., 0., 0., 1e-4,
                                                        0., 0., 0., 0., 1.};
  const value_T xStart = 4., alpha = 0.3, step = 2.;
  const int nSteps = 10;

  Track trackBz(xStart, alpha, par, cov);
  TrackPar refBz(trackBz);
  refBz.setQ2Pt(q2ptRef);
  Track trackB3(trackBz);
  TrackPar refB3(refBz);
  const std::array<value_T, 3> b{0., 0., bz};

  BOOST_TEST_CONTEXT("q/pt of the track " << q2ptTrack << ", of the reference " << q2ptRef << ", Bz " << bz)
  {
    for (int i = 1; i <= nSteps; i++) {
      const value_T x = xStart + i * step;
      BOOST_REQUIRE(trackBz.propagateTo(x, refBz, bz));
      BOOST_REQUIRE(trackB3.propagateTo(x, refB3, b));
    }
    BOOST_CHECK_EQUAL(trackB3.getX(), trackBz.getX());
    BOOST_CHECK_EQUAL(refB3.getX(), refBz.getX());
    for (int i = 0; i < o2::track::kNParams; i++) {
      BOOST_CHECK_SMALL(trackB3.getParam(i) - trackBz.getParam(i), tolerance);
      BOOST_CHECK_SMALL(refB3.getParam(i) - refBz.getParam(i), tolerance);
    }
    for (int i = 0; i < o2::track::kCovMatSize; i++) {
      BOOST_CHECK_SMALL(trackB3.getCov()[i] - trackBz.getCov()[i], tolerance);
    }
    // q/pt does not change in an axial field without material
    BOOST_CHECK_SMALL(refB3.getQ2Pt() - q2ptRef, tolerance);
    BOOST_CHECK_SMALL(trackB3.getQ2Pt() - q2ptTrack, tolerance);
  }
}

using FloatTypes = std::tuple<float, double>;

BOOST_AUTO_TEST_CASE_TEMPLATE(LinRefFieldOverloads, value_T, FloatTypes)
{
  const value_T tolerance = 2e-5;
  for (value_T bz : {-5., 5.}) {
    for (value_T q2ptRef : {-0.5, 0.5}) {
      compareFieldOverloads<value_T>(q2ptRef, q2ptRef, bz, tolerance);        // same state
      compareFieldOverloads<value_T>(1.2 * q2ptRef, q2ptRef, bz, tolerance);  // same sign
      compareFieldOverloads<value_T>(-0.4 * q2ptRef, q2ptRef, bz, tolerance); // opposite signs
    }
  }
}

} // namespace o2

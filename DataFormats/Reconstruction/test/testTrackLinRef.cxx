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
#include <cmath>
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

// A track with a small offset from its reference must agree with the propagation without a reference up to terms of 2nd order.
BOOST_AUTO_TEST_CASE(LinRefSnpOffset)
{
  const std::array<double, o2::track::kCovMatSize> cov{1e-2, 0., 1e-2, 0., 0., 1e-4, 0., 0., 0., 1e-4, 0., 0., 0., 0., 1.};
  const double bz = 5., x = 14.;
  const std::array<double, 3> b{0., 0., bz};
  for (double dSnp : {-0.002, 0.002}) {
    const o2::track::TrackParametrizationWithError<double> start(4., 0.3, {0.5, 1., 0.1 + dSnp, 0.8, 0.5}, cov);
    o2::track::TrackParametrization<double> refBz(start);
    refBz.setSnp(0.1);
    auto refB3(refBz);
    auto direct(start), trackBz(start), trackB3(start);
    BOOST_REQUIRE(direct.propagateTo(x, bz));
    BOOST_REQUIRE(trackBz.propagateTo(x, refBz, bz));
    BOOST_REQUIRE(trackB3.propagateTo(x, refB3, b));
    BOOST_CHECK_SMALL(trackBz.getY() - direct.getY(), 2e-4);
    BOOST_CHECK_SMALL(trackBz.getZ() - direct.getZ(), 2e-4);
    BOOST_CHECK_SMALL(trackB3.getY() - direct.getY(), 2e-4);
    BOOST_CHECK_SMALL(trackB3.getZ() - direct.getZ(), 2e-4);
  }
}

// The covariance of a neutral track must not depend on the field.
BOOST_AUTO_TEST_CASE(NeutralTrack)
{
  const std::array<double, o2::track::kCovMatSize> cov{1e-2, 0., 1e-2, 0., 0., 1e-4, 0., 0., 0., 1e-4, 0., 0., 0., 0., 1.};
  const double bz = 5., x = 14.;
  const std::array<double, 3> b{0., 0., bz};
  const o2::track::TrackParametrizationWithError<double> start(4., 0.3, {0.5, 1., 0.1, 0.3, 0.2}, cov, 0);
  auto noField(start), trackBz(start), trackB3(start);
  BOOST_REQUIRE(noField.propagateTo(x, 0.));
  BOOST_REQUIRE(trackBz.propagateTo(x, bz));
  BOOST_REQUIRE(trackB3.propagateTo(x, b));
  for (int i = 0; i < o2::track::kCovMatSize; i++) {
    BOOST_CHECK_SMALL(trackBz.getCov()[i] - noField.getCov()[i], 1e-12);
    BOOST_CHECK_SMALL(trackB3.getCov()[i] - noField.getCov()[i], 1e-12);
  }
}

// q/pt = 0 gives a straight line, but the derivatives over q/pt do not vanish in the field.
BOOST_AUTO_TEST_CASE(ZeroCurvature)
{
  const std::array<double, o2::track::kCovMatSize> cov{1e-2, 0., 1e-2, 0., 0., 1e-4, 0., 0., 0., 1e-4, 0., 0., 0., 0., 1.};
  const double bz = 5., x = 14.;
  const std::array<double, 3> b{0., 0., bz};
  o2::track::TrackParametrizationWithError<double> trackB3(4., 0.3, {0.5, 1., 0.1, 0.3, 0.2}, cov);
  auto direct(trackB3);
  o2::track::TrackParametrization<double> ref(trackB3);
  ref.setQ2Pt(0.);
  BOOST_REQUIRE(direct.propagateTo(x, bz));
  BOOST_REQUIRE(trackB3.propagateTo(x, ref, b));
  BOOST_CHECK_SMALL(trackB3.getY() - direct.getY(), 1e-4);
  BOOST_CHECK_SMALL(trackB3.getSnp() - direct.getSnp(), 1e-6);
  BOOST_CHECK_SMALL(trackB3.getSigma1PtSnp() - direct.getSigma1PtSnp(), 1e-4);

  // the same without a reference
  o2::track::TrackParametrizationWithError<double> straightB3(4., 0.3, {0.5, 1., 0.1, 0.3, 0.}, cov);
  auto straightBz(straightB3);
  BOOST_REQUIRE(straightBz.propagateTo(x, bz));
  BOOST_REQUIRE(straightB3.propagateTo(x, b));
  BOOST_CHECK_SMALL(straightB3.getSigma1PtSnp() - straightBz.getSigma1PtSnp(), 1e-6);
}

// Multiple scattering changes the direction but not the momentum: q/pt and tgl must be varied such that q/p stays constant.
BOOST_AUTO_TEST_CASE(ScatteringKeepsMomentum)
{
  const std::array<double, o2::track::kCovMatSize> cov{};
  const double tgl = 0.8;
  for (int charge : {1, 2}) {
    for (double q2pt : {-5., 0.1, 1.}) {
      const o2::track::TrackParametrizationWithError<double> start(4., 0.3, {0.5, 1., 0.1, tgl, q2pt}, cov, charge);
      auto track(start), trackRef(start);
      o2::track::TrackParametrization<double> ref(start);
      BOOST_REQUIRE(track.correctForMaterial(0.01, 0.));
      BOOST_REQUIRE(trackRef.correctForMaterial(ref, 0.01, 0.));
      const double dQ2PtdTgl = q2pt * tgl / (1. + tgl * tgl); // at constant q/p
      BOOST_TEST_CONTEXT("charge " << charge << ", q/pt " << q2pt)
      {
        for (const auto& trc : {track, trackRef}) {
          BOOST_REQUIRE(trc.getSigmaTgl2() > 0.);
          BOOST_CHECK_CLOSE(trc.getSigma1PtTgl(), dQ2PtdTgl * trc.getSigmaTgl2(), 1e-3);
          BOOST_CHECK_CLOSE(trc.getSigma1Pt2(), dQ2PtdTgl * dQ2PtdTgl * trc.getSigmaTgl2(), 1e-3);
        }
      }
    }
  }
}

// The covariance after a rotation with a reference must agree with the numerical derivatives at the fixed new X.
BOOST_AUTO_TEST_CASE(RotateCovariance)
{
  using TrackPar = o2::track::TrackParametrization<double>;
  const std::array<double, o2::track::kCovMatSize> cov{4e-2, 0., 4e-2, 0., 0., 1e-6, 0., 0., 0., 1e-6, 0., 0., 0., 0., 1e-4};
  const double bz = 5., alpha = 0.3, h = 1e-5;
  for (double q2pt : {-5., 1., 5.}) {
    for (double dAlpha : {-0.2, 0.35}) {
      const std::array<double, o2::track::kNParams> par{0.5, 1., 0.1, 0.3, q2pt};
      o2::track::TrackParametrizationWithError<double> track(20., alpha, par, cov);
      const TrackPar start(track);
      TrackPar ref(track);
      BOOST_REQUIRE(track.rotate(alpha + dAlpha, ref, bz));
      double jac[o2::track::kNParams][o2::track::kNParams];
      for (int j = 0; j < o2::track::kNParams; j++) {
        TrackPar up(start), down(start);
        up.setParam(par[j] + h, j);
        down.setParam(par[j] - h, j);
        BOOST_REQUIRE(up.rotateParam(alpha + dAlpha) && up.propagateParamTo(track.getX(), bz));
        BOOST_REQUIRE(down.rotateParam(alpha + dAlpha) && down.propagateParamTo(track.getX(), bz));
        for (int i = 0; i < o2::track::kNParams; i++) {
          jac[i][j] = (up.getParam(i) - down.getParam(i)) / (2. * h);
        }
      }
      auto expected = [&](int i, int k) {
        double sum = 0.;
        for (int j = 0; j < o2::track::kNParams; j++) {
          sum += jac[i][j] * cov[o2::track::DiagMap[j]] * jac[k][j]; // the initial covariance is diagonal
        }
        return sum;
      };
      BOOST_TEST_CONTEXT("q/pt " << q2pt << ", rotation " << dAlpha)
      {
        for (int i = 0; i < o2::track::kNParams; i++) {
          for (int k = 0; k <= i; k++) {
            BOOST_TEST_CONTEXT("element " << i << "," << k)
            BOOST_CHECK_SMALL(track.getCov()[o2::track::CovarMap[i][k]] - expected(i, k), 1e-5 * std::sqrt(expected(i, i) * expected(k, k)));
          }
        }
      }
    }
  }
}

} // namespace o2

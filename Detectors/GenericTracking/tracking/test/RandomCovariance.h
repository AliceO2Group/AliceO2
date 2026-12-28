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

/// \file RandomCovariance.h
/// \brief A random covariance for the tests that need a full one.

#ifndef GTRK_TEST_RANDOMCOVARIANCE_H_
#define GTRK_TEST_RANDOMCOVARIANCE_H_

#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/Definitions.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>

#include <array>
#include <cstdint>

namespace o2::gtrk::test
{

/// A random covariance into \a cov: A A^T plus a diagonal, A's elements
/// Gaussian, at the parameters' scales \a scale.
template <typename Real>
void randomCovariance(boost::random::mt19937& rng, const std::array<double, kNBoundParams>& scale, Real (&cov)[kBoundCovSize])
{
  boost::random::normal_distribution<double> gauss;
  double a[kNBoundParams][kNBoundParams];
  for (auto& row : a) {
    for (double& x : row) {
      x = gauss(rng);
    }
  }
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    for (std::uint32_t j = 0; j <= i; ++j) {
      double sum = i == j ? 0.5 : 0.;
      for (std::uint32_t k = 0; k < kNBoundParams; ++k) {
        sum += a[i][k] * a[j][k];
      }
      cov[covIndex(i, j)] = static_cast<Real>(sum * scale[i] * scale[j]);
    }
  }
}

} // namespace o2::gtrk::test

#endif // GTRK_TEST_RANDOMCOVARIANCE_H_

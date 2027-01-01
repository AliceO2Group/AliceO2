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
#ifndef GTRK_TEST_PROPAGATIONPRECISIONFIXTURE_H_
#define GTRK_TEST_PROPAGATIONPRECISIONFIXTURE_H_
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Propagator.h"

#include "PropagationProbe.h"
#include "TestPlanes.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
namespace o2::gtrk::propagation_precision
{

/// Slide \a surface's origin by \a offset0 and \a offset1 along its own
/// axes: the same plane, its centre elsewhere.
inline void slideOrigin(TrackingSurface& surface, double offset0, double offset1)
{
  for (std::int32_t i = 0; i < 3; ++i) {
    surface.origin[i] += static_cast<Scalar>(offset0 * static_cast<double>(surface.axis0[i]) + offset1 * static_cast<double>(surface.axis1[i]));
  }
}

/// How far the stored answer is from the helix it claims to be on.
struct Closure {
  double position = 0.; ///< stored local position against the helix point [cm]
  double plane = 0.;    ///< that point's distance from the target plane [cm]
  double azimuth = 0.;  ///< stored azimuth against the accumulated turn [rad]
};

/// Re-evaluate the helix in double at the path length the propagation
/// reported; its float rounding is 1e-7 relative, 30 nm over 3 m.
inline Closure closure(const Propagator& prop, const BoundTrackState& before, const BoundTrackState& after, const TrackingSurface& from, const TrackingSurface& to, Scalar reportedPath)
{
  const auto path = static_cast<double>(reportedPath);
  const auto phi = static_cast<double>(before.phi());
  const auto theta = static_cast<double>(before.theta());
  // The turn per unit path carries no theta: q/pT's sin(theta) cancels against
  // the transverse part of the step.
  const double turn = static_cast<double>(before.qOverP()) * static_cast<double>(prop.bzKiloGauss) * static_cast<double>(constants::math::B2C) * path;
  const double transverse = path * std::sin(theta);
  const double along = transverse * sinc(turn);
  const double across = transverse * versine(turn);
  const double step[3] = {along * std::cos(phi) - across * std::sin(phi), along * std::sin(phi) + across * std::cos(phi), path * std::cos(theta)};

  double point[3];
  surfaceToGlobal(from, before.loc0(), before.loc1(), point);
  for (std::int32_t i = 0; i < 3; ++i) {
    point[i] += step[i];
  }
  double local[3];
  surfaceToLocal(to, point, local);

  Closure out;
  out.position = std::hypot(local[0] - static_cast<double>(after.loc0()), local[1] - static_cast<double>(after.loc1()));
  out.plane = std::abs(local[2]);
  out.azimuth = std::abs(toPMPiOf(phi + turn - static_cast<double>(after.phi())));
  return out;
}

struct Worst {
  Closure value;
  std::int32_t checked = 0;

  void add(const Closure& next)
  {
    value.position = std::max(value.position, next.position);
    value.plane = std::max(value.plane, next.plane);
    value.azimuth = std::max(value.azimuth, next.azimuth);
    ++checked;
  }

  void report(const char* label) const { std::cout << label << ": checked=" << checked << " position um=" << value.position / kUm << " plane um=" << value.plane / kUm << " azimuth urad=" << value.azimuth * 1.e6 << '\n'; }
};

inline constexpr std::int32_t kSweepTrials = 1000000;

/// \a use(probe) for a million trials of steps over the accepted geometry,
/// both charges and both fields, less those that turn too far.
template <typename Use>
void sweep(const Use& use)
{
  boost::random::mt19937_64 rng(20260928);
  const boost::random::uniform_real_distribution<double> uniform(0., 1.);
  const auto sample = [&](double low, double high) { return low + (high - low) * uniform(rng); };
  for (std::int32_t trial = 0; trial < kSweepTrials; ++trial) {
    const double phi = sample(-kPi<double>, kPi<double>);
    const double theta = sample(0.01, kPi<double> - 0.01);
    const double pt = std::exp(sample(std::log(0.03), std::log(10000.)));
    const double charge = trial % 2 == 0 ? 1. : -1.;
    const double radius = sample(0., 90.);
    const double azimuth = sample(-kPi<double>, kPi<double>);
    PropagationProbe probe;
    probe.from = planeAt(radius * std::cos(azimuth), radius * std::sin(azimuth), sample(-300., 300.), sample(-kPi<double>, kPi<double>), trial % 3 == 0, 1);
    auto& state = probe.before;
    state.surface = probe.from.id;
    state.par[kLoc0] = static_cast<Scalar>(sample(-1.5, 1.5));
    state.par[kLoc1] = static_cast<Scalar>(sample(-3.5, 3.5));
    state.par[kPhi] = static_cast<Scalar>(phi);
    state.par[kTheta] = static_cast<Scalar>(theta);
    state.par[kQOverP] = static_cast<Scalar>(charge * std::sin(theta) / pt);
    probe.prop.bzKiloGauss = trial % 5 == 0 ? -20.F : 20.F;
    if (trial % 17 == 0) {
      probe.prop.bzKiloGauss = 0.F; // a straight track, and the second root at infinity
    }

    // Put the target on a point of the track, so that the sweep asks for
    // crossings that exist rather than for mostly misses.
    const double path = sample(0.001, 300.) * (trial % 7 == 0 ? -1. : 1.);
    probe.direction = path > 0. ? PropagationDirection::kForward : PropagationDirection::kBackward;
    const double turn = static_cast<double>(state.qOverP()) * static_cast<double>(probe.prop.bzKiloGauss) * static_cast<double>(constants::math::B2C) * path;
    if (std::abs(turn) > 3.1) {
      continue; // beyond a half turn the root policy, not the arithmetic, decides
    }
    ExactScalar origin[3]{};
    surfaceToGlobal(probe.from, static_cast<ExactScalar>(state.loc0()), static_cast<ExactScalar>(state.loc1()), origin);
    const double transverse = path * std::sin(static_cast<double>(state.theta()));
    const double along = transverse * sinc(turn);
    const double across = transverse * versine(turn);
    const double endX = origin[0] + along * std::cos(static_cast<double>(state.phi())) - across * std::sin(static_cast<double>(state.phi()));
    const double endY = origin[1] + along * std::sin(static_cast<double>(state.phi())) + across * std::cos(static_cast<double>(state.phi()));
    const double endZ = origin[2] + path * std::cos(static_cast<double>(state.theta()));
    probe.to = planeAt(endX, endY, endZ, sample(-kPi<double>, kPi<double>), trial % 3 == 1, 2);
    // Slide the target's origin inside its own plane. The plane is unchanged,
    // but the crossing is no longer at its centre -- and the offset along the
    // line is what a grazing crossing amplifies, so a sweep that always lands
    // on the origin never asks the question.
    const double offset[2] = {sample(-5., 5.), sample(-5., 5.)};
    slideOrigin(probe.to, offset[0], offset[1]);
    use(probe);
  }
}

/// A propagation closed on its own helix within 1 um over the sweep, and
/// most of the sweep's trials reached their target.
inline void checkSweep(const Worst& worst, const char* label)
{
  worst.report(label);
  BOOST_TEST(worst.checked > kSweepTrials / 2);
  BOOST_TEST(worst.value.position < kUm);
  BOOST_TEST(worst.value.plane < kUm);
  BOOST_TEST(worst.value.azimuth < 1.e-6);
}

} // namespace o2::gtrk::propagation_precision
#endif

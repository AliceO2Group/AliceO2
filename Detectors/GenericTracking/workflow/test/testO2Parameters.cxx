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

/// \file testO2Parameters.cxx
/// \brief A bound state as O2's parameters: the same point, momentum and
///        charge, and the covariance's Jacobian against finite differences of
///        the propagator onto O2's plane -- on tilted planes, in every azimuth,
///        moving outward and inward, at small sin(theta).

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK O2Parameters
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Workflow/O2Parameters.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace o2::gtrk::workflow
{
namespace
{

constexpr double kBz = 5.; // the ITS's and the MFT's 0.5 T [kG]

/// A plane through \a origin with normal \a n (unit) and loc1 along the
/// component of \a up orthogonal to it.
TrackingSurface plane(const Vec3D& origin, const double n[3], const double up[3])
{
  const Vec3D normal{n[0], n[1], n[2]};
  const double along = dotOf(up, normal);
  Vec3D a1{up[0] - (along * n[0]), up[1] - (along * n[1]), up[2] - (along * n[2])};
  const double norm = std::hypot(a1[0], a1[1], a1[2]);
  for (auto& v : a1) {
    v /= norm;
  }
  const Vec3D a0 = crossOf(a1, normal); // axis0 x axis1 = normal
  TrackingSurface s{};
  for (std::uint32_t i = 0; i < 3; ++i) {
    s.origin[i] = static_cast<Scalar>(origin[i]);
    s.axis0[i] = static_cast<Scalar>(a0[i]);
    s.axis1[i] = static_cast<Scalar>(a1[i]);
    s.normal[i] = static_cast<Scalar>(n[i]);
  }
  s.bounds = SurfaceBounds{.halfX = 1e6F, .halfY = 1e6F};
  s.id = 1;
  return s;
}

/// A barrel sensor at azimuth \a alpha, radius \a r, its normal tilted by
/// \a tiltPhi in azimuth and \a tiltZ towards z: alignment.
TrackingSurface barrelSensor(double alpha, double r, double z, double tiltPhi, double tiltZ)
{
  const double n[3] = {std::cos(alpha + tiltPhi) * std::cos(tiltZ), std::sin(alpha + tiltPhi) * std::cos(tiltZ), std::sin(tiltZ)};
  const double up[3] = {0., 0., 1.};
  return plane({r * std::cos(alpha), r * std::sin(alpha), z}, n, up);
}

/// An MFT-like sensor at \a z, its normal +z or -z, tilted by \a tilt.
TrackingSurface discSensor(double x, double y, double z, double sign, double tilt)
{
  const double n[3] = {std::sin(tilt), 0., sign * std::cos(tilt)};
  const double up[3] = {0., 1., 0.};
  return plane({x, y, z}, n, up);
}

BoundTrackState state(double loc0, double loc1, double phi, double theta, double qOverP)
{
  BoundTrackState s;
  s.par[kLoc0] = static_cast<Scalar>(loc0);
  s.par[kLoc1] = static_cast<Scalar>(loc1);
  s.par[kPhi] = static_cast<Scalar>(phi);
  s.par[kTheta] = static_cast<Scalar>(theta);
  s.par[kQOverP] = static_cast<Scalar>(qOverP);
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    s.variance(i) = 1e-4F;
  }
  s.surface = 1;
  return s;
}

void globalOf(const BoundTrackState& s, const TrackingSurface& p, double r[3], double mom[3])
{
  const double pAbs = 1. / std::abs(static_cast<double>(s.qOverP()));
  surfaceToGlobal(p, s.loc0(), s.loc1(), r);
  mom[0] = pAbs * static_cast<double>(std::cos(s.phi())) * static_cast<double>(std::sin(s.theta()));
  mom[1] = pAbs * static_cast<double>(std::sin(s.phi())) * static_cast<double>(std::sin(s.theta()));
  mom[2] = pAbs * static_cast<double>(std::cos(s.theta()));
}

double cosIncidenceOf(const BoundTrackState& s, const TrackingSurface& p)
{
  const Scalar direction[3]{std::cos(s.phi()) * std::sin(s.theta()), std::sin(s.phi()) * std::sin(s.theta()), std::cos(s.theta())};
  return cosIncidence(p, direction);
}

/// The state propagated onto \a to: forward, else backward (the points are on
/// both sides at a perturbation's distance).
bool onto(BoundTrackState& s, const TrackingSurface& from, const TrackingSurface& to)
{
  Propagator prop;
  prop.bzKiloGauss = static_cast<Scalar>(kBz);
  auto copy = s;
  if (propagate(prop, copy, from, to, PropagationDirection::kForward).status == PropagationStatus::kOk) {
    s = copy;
    return true;
  }
  copy = s;
  if (propagate(prop, copy, from, to, PropagationDirection::kBackward).status == PropagationStatus::kOk) {
    s = copy;
    return true;
  }
  return false;
}

/// The O2 parameters of a state already on O2's plane \a target.
std::array<double, 5> barrelParams(const BoundTrackState& s, const TrackingSurface& target, double alpha)
{
  const auto t = toTrackParCov(s, target, alpha, kBz);
  return {t.getY(), t.getZ(), t.getSnp(), t.getTgl(), t.getQ2Pt()};
}

std::array<double, 5> forwardParams(const BoundTrackState& s, const TrackingSurface& target)
{
  const auto t = toTrackParCovFwd(s, target, kBz, 0.);
  return {t.getX(), t.getY(), t.getPhi(), t.getTanl(), t.getInvQPt()};
}

/// The Jacobian's columns by central differences: each parameter moved by
/// +-h, propagated from \a from onto \a target, written as O2's. O2's
/// parameters are stored with the relative precision \a epsilon: a column
/// resolves its derivatives no finer than their spacing over h, which
/// \a resolution returns.
template <typename Params>
detail::Jacobian finiteDifferences(const BoundTrackState& s, const TrackingSurface& from, const TrackingSurface& target, Params params, double epsilon, detail::Jacobian& resolution, bool& ok)
{
  const std::array<double, kNBoundParams> steps{2e-3, 2e-3, 2e-4, 2e-4, 1e-3 * std::abs(static_cast<double>(s.qOverP()))};
  detail::Jacobian jac{};
  ok = true;
  for (std::uint32_t k = 0; k < kNBoundParams; ++k) {
    auto plus = s;
    auto minus = s;
    plus.par[k] += static_cast<Scalar>(steps[k]);
    minus.par[k] -= static_cast<Scalar>(steps[k]);
    const double h = static_cast<double>(plus.par[k]) - static_cast<double>(minus.par[k]); // as stored
    ok = ok && onto(plus, from, target) && onto(minus, from, target);
    if (!ok) {
      return jac;
    }
    const auto p = params(plus);
    const auto m = params(minus);
    for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
      const double d = i == 2 ? toPMPiOf(p[i] - m[i]) : p[i] - m[i]; // a forward phi across its seam
      jac[i][k] = d / h;
      resolution[i][k] = 2. * epsilon * std::max(std::abs(p[i]), std::abs(m[i])) / h;
    }
  }
  return jac;
}

/// Within 1 % and 2e-4, and twice the numeric derivative's resolution.
void requireClose(const detail::Jacobian& analytic, const detail::Jacobian& numeric, const detail::Jacobian& resolution)
{
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    for (std::uint32_t k = 0; k < kNBoundParams; ++k) {
      BOOST_TEST_CONTEXT("d" << i << "/d" << k << ": analytic " << analytic[i][k] << ", numeric " << numeric[i][k] << " +- " << resolution[i][k]) { BOOST_TEST(std::abs(analytic[i][k] - numeric[i][k]) <= 2e-4 + (1e-2 * std::abs(analytic[i][k])) + (2. * resolution[i][k])); }
    }
  }
}

} // namespace

BOOST_AUTO_TEST_CASE(BarrelParametersAreTheStatesPointMomentumAndCharge)
{
  boost::random::mt19937 random{4711U};
  const boost::random::uniform_real_distribution<double> uniform{0., 1.};
  std::uint32_t inward = 0U;
  std::uint32_t tested = 0U;
  while (tested < 2000U) {
    const double sensorAlpha = (2. * uniform(random) - 1.) * kPi<double>;
    const auto p = barrelSensor(sensorAlpha, 2. + (40. * uniform(random)), 30. * (uniform(random) - 0.5), 0.2 * (uniform(random) - 0.5), 0.05 * (uniform(random) - 0.5));
    const auto s = state(1.5 * (uniform(random) - 0.5), 10. * (uniform(random) - 0.5), (2. * uniform(random) - 1.) * kPi<double>, 0.1 + (2.94 * uniform(random)), (uniform(random) < 0.5 ? -1. : 1.) * (0.1 + (10. * uniform(random))));
    // Off the sensor's plane, and off the frame's y axis, along which O2's
    // snp is +-1: the sensor is turned against its frame here, a fitted
    // state's is not beyond its alignment (Propagator's minAbsCosIncidence).
    if (std::abs(cosIncidenceOf(s, p)) < 0.05 || std::abs(std::cos(static_cast<double>(s.phi()) - sensorAlpha)) < 0.05) {
      continue;
    }
    ++tested;
    const double alpha = frameAlpha(s, sensorAlpha);
    BOOST_TEST(alpha >= -kPi<double>);
    BOOST_TEST(alpha < kPi<double>);
    inward += std::abs(toPMPiOf(alpha - sensorAlpha)) > 1. ? 1U : 0U;
    const auto t = toTrackParCov(s, p, alpha, kBz);
    double r[3];
    double mom[3];
    globalOf(s, p, r, mom);
    const auto xyz = t.getXYZGlo();
    Vec3F pxyz{};
    BOOST_TEST(t.getPxPyPzGlo(pxyz));
    BOOST_TEST(std::abs(static_cast<double>(xyz.X()) - r[0]) < 1e-4);
    BOOST_TEST(std::abs(static_cast<double>(xyz.Y()) - r[1]) < 1e-4);
    BOOST_TEST(std::abs(static_cast<double>(xyz.Z()) - r[2]) < 1e-4);
    for (std::uint32_t i = 0; i < 3; ++i) {
      BOOST_TEST(std::abs(static_cast<double>(pxyz[i]) - mom[i]) <= 1e-5 * (1. + std::hypot(mom[0], mom[1], mom[2])));
    }
    BOOST_TEST(t.getSign() == (s.qOverP() > 0.F ? 1 : -1));
    // The species hypothesis rides along, the parameters untouched.
    const auto electron = toTrackParCov(s, p, alpha, kBz, o2::track::PID{o2::track::PID::Electron});
    BOOST_TEST(t.getPID().getID() == o2::track::PID::Pion);
    BOOST_TEST(electron.getPID().getID() == o2::track::PID::Electron);
    BOOST_TEST(electron.getY() == t.getY());
    BOOST_TEST(electron.getQ2Pt() == t.getQ2Pt());
    BOOST_TEST(electron.getSigma1Pt2() == t.getSigma1Pt2());
    // A 3He: its |q| rides along, O2's momentum is |q| / |q/p|.
    const auto helium = toTrackParCov(s, p, alpha, kBz, o2::track::PID{o2::track::PID::Helium3});
    BOOST_TEST(helium.getAbsCharge() == 2);
    BOOST_TEST(helium.getQ2Pt() == t.getQ2Pt());
    BOOST_TEST(helium.getP() == 2.F / std::abs(s.qOverP()), boost::test_tools::tolerance(1e-5F));
  }
  // Both branches were taken: the frame turns for states moving inward.
  BOOST_TEST(inward > 100U);
}

BOOST_AUTO_TEST_CASE(ForwardParametersAreTheStatesPointMomentumAndCharge)
{
  boost::random::mt19937 random{4712U};
  const boost::random::uniform_real_distribution<double> uniform{0., 1.};
  for (std::int32_t n = 0; n < 2000; ++n) {
    const auto p = discSensor(20. * (uniform(random) - 0.5), 20. * (uniform(random) - 0.5), -45. - (30. * uniform(random)), uniform(random) < 0.5 ? -1. : 1., 0.02 * (uniform(random) - 0.5));
    // Towards the muon arm, sin(theta) down to 0.05; some moving back.
    const double theta = uniform(random) < 0.9 ? kPi<double> - 0.05 - (0.6 * uniform(random)) : 0.05 + (0.6 * uniform(random));
    const auto s = state(1.5 * (uniform(random) - 0.5), 0.7 * (uniform(random) - 0.5), (2. * uniform(random) - 1.) * kPi<double>, theta, (uniform(random) < 0.5 ? -1. : 1.) * (0.1 + (10. * uniform(random))));
    const auto t = toTrackParCovFwd(s, p, kBz, 3.5);
    double r[3];
    double mom[3];
    globalOf(s, p, r, mom);
    BOOST_TEST(std::abs(t.getX() - r[0]) < 1e-9);
    BOOST_TEST(std::abs(t.getY() - r[1]) < 1e-9);
    BOOST_TEST(std::abs(t.getZ() - r[2]) < 1e-9);
    BOOST_TEST(std::abs(t.getPx() - mom[0]) <= 1e-7 * std::hypot(mom[0], mom[1], mom[2]));
    BOOST_TEST(std::abs(t.getPy() - mom[1]) <= 1e-7 * std::hypot(mom[0], mom[1], mom[2]));
    BOOST_TEST(std::abs(t.getPz() - mom[2]) <= 1e-7 * std::hypot(mom[0], mom[1], mom[2]));
    BOOST_TEST(t.getCharge() == (s.qOverP() > 0.F ? 1 : -1));
    BOOST_TEST(t.getTrackChi2() == 3.5);
  }
}

BOOST_AUTO_TEST_CASE(BarrelJacobianIsThePropagatorsOntoTheFrame)
{
  boost::random::mt19937 random{4713U};
  const boost::random::uniform_real_distribution<double> uniform{0., 1.};
  std::uint32_t tested = 0U;
  for (std::int32_t n = 0; n < 4000 && tested < 400U; ++n) {
    const double sensorAlpha = (2. * uniform(random) - 1.) * kPi<double>;
    const auto p = barrelSensor(sensorAlpha, 3. + (40. * uniform(random)), 20. * (uniform(random) - 0.5), 1.2 * (uniform(random) - 0.5), 0.6 * (uniform(random) - 0.5));
    const auto s = state(1.5 * (uniform(random) - 0.5), 10. * (uniform(random) - 0.5), (2. * uniform(random) - 1.) * kPi<double>, 0.3 + (2.54 * uniform(random)), (uniform(random) < 0.5 ? -1. : 1.) * (0.1 + (8. * uniform(random))));
    if (std::abs(cosIncidenceOf(s, p)) < 0.2) {
      continue;
    }
    const double alpha = frameAlpha(s, sensorAlpha);
    if (std::cos(static_cast<double>(s.phi()) - alpha) < 0.2) {
      continue;
    }
    double r[3];
    double mom[3];
    globalOf(s, p, r, mom);
    const double e[3] = {std::cos(alpha), std::sin(alpha), 0.};
    const double up[3] = {0., 0., 1.};
    const auto target = plane({r[0], r[1], r[2]}, e, up);
    bool ok = false;
    detail::Jacobian resolution{};
    const auto numeric = finiteDifferences(s, p, target, [&](const BoundTrackState& at) { return barrelParams(at, target, alpha); }, std::numeric_limits<float>::epsilon(), resolution, ok);
    if (!ok) {
      continue;
    }
    ++tested;
    BOOST_TEST_CONTEXT("sensor alpha " << sensorAlpha << ", frame alpha " << alpha << ", phi " << s.phi() << ", theta " << s.theta() << ", q/p " << s.qOverP()) { requireClose(detail::barrelJacobian(s, detail::shiftOnto(s, p, e, kBz), alpha), numeric, resolution); }
  }
  BOOST_TEST(tested >= 400U);
}

BOOST_AUTO_TEST_CASE(ForwardJacobianIsThePropagatorsOntoFixedZ)
{
  boost::random::mt19937 random{4714U};
  const boost::random::uniform_real_distribution<double> uniform{0., 1.};
  std::uint32_t tested = 0U;
  for (std::int32_t n = 0; n < 4000 && tested < 400U; ++n) {
    const auto p = discSensor(20. * (uniform(random) - 0.5), 20. * (uniform(random) - 0.5), -45. - (30. * uniform(random)), uniform(random) < 0.5 ? -1. : 1., 0.6 * (uniform(random) - 0.5));
    const double theta = kPi<double> - 0.1 - (0.6 * uniform(random));
    const auto s = state(1.5 * (uniform(random) - 0.5), 0.7 * (uniform(random) - 0.5), (2. * uniform(random) - 1.) * kPi<double>, theta, (uniform(random) < 0.5 ? -1. : 1.) * (0.1 + (8. * uniform(random))));
    double r[3];
    double mom[3];
    globalOf(s, p, r, mom);
    const double e[3] = {0., 0., 1.};
    const double up[3] = {0., 1., 0.};
    const auto target = plane({r[0], r[1], r[2]}, e, up);
    bool ok = false;
    detail::Jacobian resolution{};
    const auto numeric = finiteDifferences(s, p, target, [&](const BoundTrackState& at) { return forwardParams(at, target); }, std::numeric_limits<double>::epsilon(), resolution, ok);
    if (!ok) {
      continue;
    }
    ++tested;
    BOOST_TEST_CONTEXT("phi " << s.phi() << ", theta " << s.theta() << ", q/p " << s.qOverP()) { requireClose(detail::forwardJacobian(s, detail::shiftOnto(s, p, e, kBz)), numeric, resolution); }
  }
  BOOST_TEST(tested >= 400U);
}

} // namespace o2::gtrk::workflow

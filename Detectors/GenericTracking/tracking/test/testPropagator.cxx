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

/// \file testPropagator.cxx
/// \brief Closed-form helix propagation between sensor planes.
///
/// The budget under test: 1 um in position and 1 urad in
/// direction, against a 14 um single-pixel cluster RMS, held from 300 MeV to
/// 100 GeV and out to |z| = 152 cm.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK Propagator
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/CovarianceTransport.h"
#include "GenericTracking/Tracking/Propagator.h"

#include "Oracles.h"

#include "CommonConstants/PhysicsConstants.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

namespace o2::gtrk
{

constexpr double kPosTol = 1e-4; // cm -- 1 um
constexpr double kAngTol = 1e-6; // rad

/// A plane, built by hand so a test does not depend on a layout's numbers,
/// through (x, y, z): a disc facing +z where the normal (nxIn, nyIn, nzIn)
/// is mostly along z, else a barrel-like plane facing (nxIn, nyIn, 0) with
/// loc1 along the beam.
static TrackingSurface planeAt(double x, double y, double z, double nxIn, double nyIn, double nzIn, SensorID id = 0)
{
  const Scalar origin[3]{static_cast<Scalar>(x), static_cast<Scalar>(y), static_cast<Scalar>(z)};
  TrackingSurface s = std::abs(nzIn) > 0.5 ? discPlane(origin, 0.F, 1.F) : radialPlane(origin, static_cast<Scalar>(nyIn), static_cast<Scalar>(nxIn));
  s.bounds = SurfaceBounds{.halfX = 1e6F, .halfY = 1e6F};
  s.id = id;
  return s;
}

/// A state sitting at the origin of \a s, heading at (phi, theta) with a given
/// signed q/p.
static BoundTrackState stateOn(const TrackingSurface& s, double phi, double theta, double qOverP)
{
  BoundTrackState st;
  st.par[kPhi] = static_cast<Scalar>(phi);
  st.par[kTheta] = static_cast<Scalar>(theta);
  st.par[kQOverP] = static_cast<Scalar>(qOverP);
  st.surface = s.id;
  return st;
}

/// R = 50 cm, so 0.3 GeV at 2 T: the circle through the origin with centre
/// (0, R), its point at turn \a psi, and the turn 2 asin(r / 2R) at which it
/// reaches radius \a r.
constexpr double kR = 50.;
static std::pair<double, double> circleAt(double psi) { return {kR * std::sin(psi), kR * (1. - std::cos(psi))}; }
static double turnAt(double r) { return 2. * std::asin(r / (2. * kR)); }

/// A backward step at low pT, on a target plane rotated off radial.
///
/// The transverse solve is a quadratic and both roots are crossings of the
/// target's *infinite* plane. The root of smaller magnitude is the stable one
/// and is the sensor's crossing while the turn is small, but a soft track
/// turning tens of degrees between layers swaps them. Taking the small one then
/// would point the step *forward* out of a state asked to go back, and the
/// track would be rejected and lost: a selected track whose refit fails.
///
/// What holds: a backward step is never refused for running forwards. What
/// is not: the small root can also be a backward crossing of the extension
/// rather than the sensor's, which nothing reports -- the orientations near
/// -40 deg below are exactly that, and the assertions do not claim otherwise.
BOOST_AUTO_TEST_CASE(ABackwardStepAtLowMomentumIsNeverRefusedForRunningForwards)
{
  const Propagator prop;
  const double kappa = 1. / kR;
  const auto qOverP = kappa / (static_cast<double>(o2::constants::math::B2C) * static_cast<double>(prop.bzKiloGauss));

  const double psiFrom = turnAt(82.);
  const double psiTo = turnAt(66.);
  const auto from = circleAt(psiFrom);
  const auto to = circleAt(psiTo);
  const double truePath = (psiTo - psiFrom) / kappa; // negative: it is behind

  std::int32_t reachedTheSensor = 0;
  for (std::int32_t degrees = -80; degrees <= 80; degrees += 5) {
    // The plane always passes through the true crossing; only its orientation
    // about that point changes, and with it which root carries the crossing.
    const double radial = std::atan2(to.second, to.first) + (static_cast<double>(degrees) * kPi<double> / 180.);
    const auto source = planeAt(from.first, from.second, 0., std::cos(radial), std::sin(radial), 0., 1);
    const auto target = planeAt(to.first, to.second, 0., std::cos(radial), std::sin(radial), 0., 2);
    auto st = stateOn(source, psiFrom, kPi<double> / 2., qOverP);

    const auto res = propagate(prop, st, source, target, PropagationDirection::kBackward);
    BOOST_TEST_CONTEXT("plane rotated " << degrees << " deg off radial")
    {
      BOOST_REQUIRE(res.status == PropagationStatus::kOk || res.status == PropagationStatus::kOutOfBounds);
      BOOST_TEST(static_cast<double>(res.pathLength) < 0.); // it went back, as asked

      // Whichever root it is, it is a real crossing: on the target's plane by
      // construction of loc0/loc1, and on the circle of the state it started
      // from. loc0 runs around the beam, loc1 along it.
      double crossing[3];
      surfaceToGlobal(target, st.loc0(), st.loc1(), crossing);
      BOOST_TEST(std::abs(std::hypot(crossing[0], crossing[1] - kR) - kR) < 1e-2);

      reachedTheSensor += std::abs(static_cast<double>(res.pathLength) - truePath) < 1e-3 ? 1 : 0;
    }
  }
  // Most orientations put the sensor's own crossing on the chosen root; the
  // handful that do not are the open half described above.
  BOOST_TEST(reachedTheSensor >= 28);
}

BOOST_AUTO_TEST_CASE(SincAndVersineMatchTheirSeriesAndTheirClosedForm)
{
  // sinc never cancels, so the only thing to check is that the guarded branch
  // and the quotient agree across the crossover.
  for (const double x : {1e-6, 1e-5, 1e-4, 1.0001e-4, 1e-3, 0.1, 1.0, 3.0}) {
    const double direct = std::sin(x) / x;
    BOOST_TEST(std::abs(sinc<double>(x) - direct) < 1e-12);
    // versine = (1 - cos x)/x, evaluated without ever forming 1 - cos x.
    const double naive = (1. - std::cos(x)) / x;
    BOOST_TEST(std::abs(versine<double>(x) - naive) < 1e-9 * std::max(1., naive));
  }
  BOOST_TEST(std::abs(static_cast<double>(versine<float>(1e-3F)) - (1. - std::cos(1e-3)) / 1e-3) < 1e-9);
  BOOST_TEST(std::abs(sinc<double>(0.) - 1.) < 1e-15);
  BOOST_TEST(std::abs(versine<double>(0.)) < 1e-15);
}

BOOST_AUTO_TEST_CASE(AStraightTrackCrossesAPlaneWhereGeometrySaysItShould)
{
  // Zero field: the straight line, which the closed form reaches without a
  // separate code path.
  const Propagator prop{.bzKiloGauss = 0.F};

  const TrackingSurface start = planeAt(2., 0., 0., 1., 0., 0., 7);
  const TrackingSurface target = planeAt(10., 0., 0., 1., 0., 0., 9);

  // Heading out at 30 degrees in phi and 60 in theta.
  BoundTrackState st = stateOn(start, 30. * kPi<double> / 180., 60. * kPi<double> / 180., 1.);
  const auto res = propagate(prop, st, start, target, PropagationDirection::kForward);

  BOOST_TEST((res.status == PropagationStatus::kOk));
  BOOST_TEST(st.surface == 9U);

  // Straight line: the transverse step is 8 cm along x, so the path follows.
  const double sT = 8. / std::cos(30. * kPi<double> / 180.);
  const double path = sT / std::sin(60. * kPi<double> / 180.);
  BOOST_TEST(std::abs(static_cast<double>(res.pathLength) - path) < kPosTol);

  // Angles are untouched by a zero field.
  BOOST_TEST(std::abs(static_cast<double>(st.phi()) - 30. * kPi<double> / 180.) < kAngTol);
  BOOST_TEST(std::abs(static_cast<double>(st.theta()) - 60. * kPi<double> / 180.) < kAngTol);
}

BOOST_AUTO_TEST_CASE(ADiscIsReachedByADivision)
{
  const Propagator prop;
  const TrackingSurface start = planeAt(0., 0., 0., 0., 0., 1., 1);
  const TrackingSurface target = planeAt(0., 0., 152., 0., 0., 1., 2); // representative forward plane

  BoundTrackState st = stateOn(start, 0.4, 0.3, 1. / 5.);
  const auto res = propagate(prop, st, start, target, PropagationDirection::kForward);

  BOOST_TEST((res.status == PropagationStatus::kOk));
  BOOST_TEST(std::abs(static_cast<double>(res.pathLength) - 152. / std::cos(0.3)) < kPosTol);

  // The intersection lies on the plane: loc[2] is zero by construction, and
  // this is where that gets checked rather than at run time.
  Scalar g[3] = {};
  surfaceToGlobal(target, st.par[kLoc0], st.par[kLoc1], g);
  Scalar back[3] = {};
  surfaceToLocal(target, g, back);
  BOOST_TEST(std::abs(static_cast<double>(back[2])) < kPosTol);
}

BOOST_AUTO_TEST_CASE(ForwardThenBackwardReturnsTheOriginalState)
{
  // The round trip, over the momentum range the budget has to hold across
  // and for both charges.
  const Propagator prop;

  const TrackingSurface inner = planeAt(3.4, 0., 0., 1., 0., 0., 11);
  for (const double radius : {7., 17.2}) {
    const TrackingSurface outer = planeAt(radius, 0., 0., 1., 0., 0., 12);
    const std::vector<double> momenta = exactlyEqual(radius, 7.) ? std::vector<double>{0.05, 0.1, 0.5} : std::vector<double>{0.3, 0.5, 1., 10., 100.};

    for (const double pT : momenta) {
      for (const double charge : {1., -1.}) {
        for (const double theta : {0.6, 1.2, 1.5708}) {
          const double qOverP = charge / (pT / std::sin(theta));

          BoundTrackState st = stateOn(inner, exactlyEqual(radius, 7.) ? 0. : 0.05, theta, qOverP);
          const BoundTrackState original = st;

          const auto out = propagate(prop, st, inner, outer, PropagationDirection::kForward);
          BOOST_TEST((out.status == PropagationStatus::kOk));
          BOOST_TEST(out.pathLength > 0.F);

          const auto back = propagate(prop, st, outer, inner, PropagationDirection::kBackward);
          BOOST_TEST((back.status == PropagationStatus::kOk));
          BOOST_TEST(back.pathLength < 0.F);

          BOOST_TEST(std::abs(static_cast<double>(st.loc0() - original.loc0())) < kPosTol);
          BOOST_TEST(std::abs(static_cast<double>(st.loc1() - original.loc1())) < kPosTol);
          BOOST_TEST(std::abs(static_cast<double>(st.phi() - original.phi())) < kAngTol);
          BOOST_TEST(std::abs(static_cast<double>(st.theta() - original.theta())) < kAngTol);
          // The two path lengths cancel.
          BOOST_TEST(std::abs(static_cast<double>(out.pathLength + back.pathLength)) < kPosTol);
        }
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(AFiftyMeVTrackReachesLayerOneAndNoFurther)
{
  // Not an arbitrary threshold: at 50 MeV the radius is 8.34 cm, so from
  // r = 3.4 the trajectory turns back at x = 11.74 cm. Layer 1 at 7.0 is
  // inside that, layer 3 at 17.2 is not -- and the status has to say so
  // rather than return a nonsense intersection.
  const Propagator prop;

  const TrackingSurface l0 = planeAt(3.4, 0., 0., 1., 0., 0., 31);
  const TrackingSurface l1 = planeAt(7.0, 0., 0., 1., 0., 0., 32);
  const TrackingSurface l3 = planeAt(17.2, 0., 0., 1., 0., 0., 33);

  BoundTrackState reaches = stateOn(l0, 0., 1.5708, 1. / 0.05);
  BOOST_TEST((propagate(prop, reaches, l0, l1, PropagationDirection::kForward).status == PropagationStatus::kOk));

  BoundTrackState curls = stateOn(l0, 0., 1.5708, 1. / 0.05);
  const auto res = propagate(prop, curls, l0, l3, PropagationDirection::kForward);
  BOOST_TEST((res.status == PropagationStatus::kNoIntersection));
  // The state is untouched when the target is unreachable.
  BOOST_TEST(std::abs(static_cast<double>(curls.loc0())) < 1e-9);
}

BOOST_AUTO_TEST_CASE(ChargeSignsBendOppositeWays)
{
  const Propagator prop;
  const TrackingSurface inner = planeAt(3.4, 0., 0., 1., 0., 0., 1);
  const TrackingSurface outer = planeAt(17.2, 0., 0., 1., 0., 0., 2);

  BoundTrackState pos = stateOn(inner, 0., 1.5708, 1.0);
  BoundTrackState neg = stateOn(inner, 0., 1.5708, -1.0);

  BOOST_TEST((propagate(prop, pos, inner, outer, PropagationDirection::kForward).status == PropagationStatus::kOk));
  BOOST_TEST((propagate(prop, neg, inner, outer, PropagationDirection::kForward).status == PropagationStatus::kOk));

  // Equal and opposite deflection, and the sign comes from B2C rather than
  // from anything written here.
  BOOST_TEST(std::abs(static_cast<double>(pos.phi() + neg.phi())) < kAngTol);
  BOOST_TEST(static_cast<double>(pos.phi()) * static_cast<double>(neg.phi()) < 0.);
}

BOOST_AUTO_TEST_CASE(AskingForTheWrongSideIsRefused)
{
  const Propagator prop;
  const TrackingSurface inner = planeAt(3.4, 0., 0., 1., 0., 0., 1);
  const TrackingSurface outer = planeAt(17.2, 0., 0., 1., 0., 0., 2);

  BoundTrackState st = stateOn(inner, 0., 1.5708, 1.);
  const auto res = propagate(prop, st, inner, outer, PropagationDirection::kBackward);
  BOOST_TEST((res.status == PropagationStatus::kWrongDirection));
  // ...and the state was not touched.
  BOOST_TEST(std::abs(static_cast<double>(st.loc0())) < 1e-9);
}

BOOST_AUTO_TEST_CASE(AGrazingIncidenceIsRejected)
{
  // A track running almost parallel to a disc: the bound representation is
  // singular there, so the covariance would be meaningless.
  const Propagator prop;
  const TrackingSurface start = planeAt(0., 0., 0., 0., 0., 1., 1);
  const TrackingSurface target = planeAt(0., 0., 10., 0., 0., 1., 2);

  BoundTrackState st = stateOn(start, 0., 1.5708 - 0.002, 1. / 10.); // theta ~ 90 deg
  const auto res = propagate(prop, st, start, target, PropagationDirection::kForward);
  BOOST_TEST((res.status == PropagationStatus::kGrazing));
}

BOOST_AUTO_TEST_CASE(LeavingTheActiveAreaIsReportedButStillPropagated)
{
  const Propagator prop;
  const TrackingSurface inner = planeAt(3.4, 0., 0., 1., 0., 0., 1);
  TrackingSurface outer = planeAt(17.2, 0., 0., 1., 0., 0., 2);
  outer.bounds = SurfaceBounds{.halfX = 0.84F, .halfY = 3.6F};

  BoundTrackState st = stateOn(inner, 0.5, 1.5708, 1. / 100.); // steep in phi, so it misses
  const auto res = propagate(prop, st, inner, outer, PropagationDirection::kForward);

  BOOST_TEST((res.status == PropagationStatus::kOutOfBounds));
  // Reported, not enforced: the intersection is there for a caller that wants it.
  BOOST_TEST(res.pathLength > 0.F);
  BOOST_TEST(std::abs(static_cast<double>(st.loc0())) > 0.84);
}

BOOST_AUTO_TEST_CASE(ThetaAndMomentumAreInvariantInAUniformField)
{
  // Not a tautology: it is why neither is recomputed in the propagation, and
  // a future field-map propagator will have to stop relying on it.
  const Propagator prop;
  const TrackingSurface inner = planeAt(3.4, 0., 0., 1., 0., 0., 1);
  const TrackingSurface outer = planeAt(17.2, 0., 0., 1., 0., 0., 2);

  BoundTrackState st = stateOn(inner, 0.2, 0.7, 1. / 3.);
  const BoundTrackState before = st;
  BOOST_TEST((propagate(prop, st, inner, outer, PropagationDirection::kForward).status == PropagationStatus::kOk));

  BOOST_TEST(std::abs(static_cast<double>(st.theta() - before.theta())) < 1e-9);
  BOOST_TEST(std::abs(static_cast<double>(st.qOverP() - before.qOverP())) < 1e-9);
}

BOOST_AUTO_TEST_CASE(AFlippedNormalChangesOnlyTheSignOfLoc0)
{
  // An analytic layout's discs all face +z and its staves away from the beam.
  // The MFT's faces alternate: our normal is -y of ALICE's local frame, which is +z on odd
  // faces and -z on even ones. A
  // plane with its normal and loc0 axis both reversed is the same plane, still
  // right-handed, so a track must cross it at the same point, after the same
  // path and time, with loc0 negated -- and only loc0's covariance terms may
  // change, by their sign. That holds for the target and for the source.
  const Propagator prop{.bzKiloGauss = 5.F};
  const auto flip = [](TrackingSurface s) {
    for (std::int32_t i = 0; i < 3; ++i) {
      s.normal[i] = -s.normal[i];
      s.axis0[i] = -s.axis0[i];
    }
    return s;
  };
  struct Case {
    TrackingSurface from;
    TrackingSurface to;
    double theta;
    PropagationDirection dir;
  };
  const TrackingSurface disc0 = planeAt(0., 0., -45.29, 0., 0., 1., 1);
  const TrackingSurface disc1 = planeAt(0., 0., -53.81, 0., 0., 1., 2);
  const TrackingSurface stave0 = planeAt(2.33, 0., 0., 1., 0., 0., 3);
  const TrackingSurface stave1 = planeAt(19.59, 0., 0., 1., 0., 0., 4);
  const std::array<Case, 4> cases{{
    {.from = disc0, .to = disc1, .theta = 3.0, .dir = PropagationDirection::kForward},
    {.from = disc1, .to = disc0, .theta = 3.0, .dir = PropagationDirection::kBackward},
    {.from = stave0, .to = stave1, .theta = 1.2, .dir = PropagationDirection::kForward},
    {.from = stave1, .to = stave0, .theta = 1.2, .dir = PropagationDirection::kBackward},
  }};

  Scalar start[kBoundCovSize] = {};
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    start[covIndex(i, i)] = 1e-2F * static_cast<Scalar>(i + 1);
  }
  start[covIndex(kLoc0, kPhi)] = 2e-3F;
  start[covIndex(kLoc1, kTheta)] = 1e-3F;

  for (const auto& c : cases) {
    for (const double qOverP : {1. / 0.5, -1. / 0.5, 1. / 5.}) {
      for (const bool flipSource : {false, true}) {
        BoundTrackState st = stateOn(c.from, 0.3, c.theta, qOverP);
        st.par[kLoc0] = 0.1F;
        st.par[kLoc1] = -0.2F;
        const TrackingSurface from = flipSource ? flip(c.from) : c.from;
        BoundTrackState seen = st;
        Scalar seenCov[kBoundCovSize] = {};
        std::ranges::copy(start, std::begin(seenCov));
        if (flipSource) {
          // The same point and covariance, written in the flipped source.
          seen.par[kLoc0] = -seen.par[kLoc0];
          for (std::uint32_t j = 0; j < kNBoundParams; ++j) {
            if (j != kLoc0) {
              seenCov[covIndex(kLoc0, j)] = -seenCov[covIndex(kLoc0, j)];
            }
          }
        }

        BoundTrackState plain = seen;
        BoundTrackState flipped = seen;
        const TrackingSurface to = flip(c.to);
        const auto a = propagate(prop, plain, from, c.to, c.dir);
        const auto b = propagate(prop, flipped, from, to, c.dir);
        BOOST_TEST_REQUIRE((a.status == PropagationStatus::kOk));
        BOOST_TEST_REQUIRE((b.status == PropagationStatus::kOk));
        BOOST_TEST(std::abs(static_cast<double>(a.pathLength - b.pathLength)) < kPosTol);
        BOOST_TEST(std::abs(static_cast<double>(plain.loc0() + flipped.loc0())) < kPosTol);
        BOOST_TEST(std::abs(static_cast<double>(plain.loc1() - flipped.loc1())) < kPosTol);
        BOOST_TEST(std::abs(static_cast<double>(plain.phi() - flipped.phi())) < kAngTol);
        BOOST_TEST(std::abs(static_cast<double>(plain.theta() - flipped.theta())) < kAngTol);
        BOOST_TEST(std::abs(static_cast<double>(plain.qOverP() - flipped.qOverP())) < kAngTol);

        SolenoidJacobian ja{};
        SolenoidJacobian jb{};
        BOOST_TEST_REQUIRE((jacobianAnalytic(prop, seen, from, c.to, c.dir, ja) == PropagationStatus::kOk));
        BOOST_TEST_REQUIRE((jacobianAnalytic(prop, seen, from, to, c.dir, jb) == PropagationStatus::kOk));
        Scalar da[kJacobianSize] = {};
        Scalar db[kJacobianSize] = {};
        expandJacobian(ja, da);
        expandJacobian(jb, db);
        Scalar ca[kBoundCovSize] = {};
        Scalar cb[kBoundCovSize] = {};
        std::ranges::copy(seenCov, std::begin(ca));
        std::ranges::copy(seenCov, std::begin(cb));
        transportCovarianceDense(da, ca);
        transportCovarianceDense(db, cb);
        for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
          for (std::uint32_t j = 0; j <= i; ++j) {
            const double sign = (i == kLoc0) != (j == kLoc0) ? -1. : 1.;
            const double expected = sign * static_cast<double>(ca[covIndex(i, j)]);
            const auto got = static_cast<double>(cb[covIndex(i, j)]);
            BOOST_TEST(std::abs(got - expected) <= 1e-4 * (1. + std::abs(expected)));
          }
        }
      }
    }
  }
}

/// A state with a NaN parameter is reported as kNotFinite and left untouched,
/// in every build: the finiteness test is GTRK's own, where O2's
/// `GPUCommonMath::Finite` is a constant outside the deterministic mode.
BOOST_AUTO_TEST_CASE(ANaNParameterIsReportedNotFinite)
{
  const Propagator prop;
  const auto from = planeAt(3., 0., 0., 1., 0., 0., 1);
  const auto barrel = planeAt(7., 0., 0., 1., 0., 0., 2);
  const auto disc = planeAt(0., 0., 12., 0., 0., 1., 3);
  for (const auto* to : {&barrel, &disc}) {
    for (const std::int32_t index : {kPhi, kTheta, kQOverP}) {
      auto state = stateOn(from, 0.1, 1.0, 0.5);
      state.par[index] = std::numeric_limits<Scalar>::quiet_NaN();
      const auto before = state;
      const auto result = propagate(prop, state, from, *to, PropagationDirection::kForward);
      BOOST_TEST_CONTEXT("target " << to->id << " parameter " << index)
      {
        BOOST_TEST((result.status == PropagationStatus::kNotFinite));
        BOOST_TEST(state.surface == before.surface);
        BOOST_TEST(state.loc0() == before.loc0());
      }
    }
  }
}

/// The reference for a tilted plane, in long double and independent of the
/// propagator's solve: the helix from the start state, every crossing of the
/// target plane's whole normal in the search interval (the whole line where
/// the plane is steep against the track, else the principal turn |kp s| <= pi),
/// by dense sampling and bisection, and the crossing `propagate`'s rule takes.
struct ReferenceCrossing {
  bool found = false;
  long double path = 0.L;
  long double loc[2] = {};
};

static ReferenceCrossing referenceCrossing(const Propagator& prop, const BoundTrackState& st, const TrackingSurface& from, const TrackingSurface& to, PropagationDirection dir)
{
  using L = long double;
  L r0[3];
  for (std::int32_t i = 0; i < 3; ++i) {
    r0[i] = static_cast<L>(from.origin[i]) + static_cast<L>(st.loc0()) * static_cast<L>(from.axis0[i]) + static_cast<L>(st.loc1()) * static_cast<L>(from.axis1[i]);
  }
  const L phi = st.phi();
  const L theta = st.theta();
  const L kp = static_cast<L>(st.qOverP()) * static_cast<L>(prop.bzKiloGauss) * static_cast<L>(o2::constants::math::B2C);
  L n[3];
  L o[3];
  for (std::int32_t i = 0; i < 3; ++i) {
    n[i] = to.normal[i];
    o[i] = to.origin[i];
  }
  const auto point = [&](L s, L p[3]) {
    const L psi = kp * s;
    const L lin = std::abs(psi) < 1e-12L ? s : std::sin(psi) / kp;
    const L ver = std::abs(psi) < 1e-12L ? 0.5L * kp * s * s : (1.L - std::cos(psi)) / kp;
    p[0] = r0[0] + std::sin(theta) * (lin * std::cos(phi) - ver * std::sin(phi));
    p[1] = r0[1] + std::sin(theta) * (lin * std::sin(phi) + ver * std::cos(phi));
    p[2] = r0[2] + s * std::cos(theta);
  };
  const auto gap = [&](L s) {
    L p[3];
    point(s, p);
    return n[0] * (p[0] - o[0]) + n[1] * (p[1] - o[1]) + n[2] * (p[2] - o[2]);
  };
  const L transverse = std::hypot(n[0], n[1]);
  const bool steep = std::abs(n[2] * std::cos(theta)) > std::sin(theta) * transverse;
  const L reach = steep || exactlyEqual(kp, 0.L) ? 2000.L : std::numbers::pi_v<L> / std::abs(kp);
  constexpr std::int32_t kSamples = 20000;
  std::vector<L> roots;
  if (exactlyEqual(kp, 0.L)) {
    // A line crosses once, however far: a plane nearly along it beyond any
    // sampled reach.
    const L along = (n[0] * std::sin(theta) * std::cos(phi)) + (n[1] * std::sin(theta) * std::sin(phi)) + (n[2] * std::cos(theta));
    if (!exactlyEqual(along, 0.L)) {
      roots.push_back(-gap(0.L) / along);
    }
  }
  L previous = gap(-reach);
  for (std::int32_t k = 1; k <= kSamples && !exactlyEqual(kp, 0.L); ++k) {
    const L s = -reach + 2.L * reach * k / kSamples;
    const L g = gap(s);
    if ((previous <= 0.L) != (g <= 0.L) || exactlyEqual(g, 0.L)) {
      L a = s - 2.L * reach / kSamples;
      L b = s;
      for (std::int32_t it = 0; it < 200; ++it) {
        const L m = 0.5L * (a + b);
        ((gap(m) <= 0.L) == (gap(a) <= 0.L) ? a : b) = m;
      }
      roots.push_back(0.5L * (a + b));
    }
    previous = g;
  }
  ReferenceCrossing out;
  if (roots.empty()) {
    return out;
  }
  const auto offCentre = [&](L s) {
    L p[3];
    point(s, p);
    L l0 = 0.L;
    L l1 = 0.L;
    for (std::int32_t i = 0; i < 3; ++i) {
      l0 += (p[i] - o[i]) * static_cast<L>(to.axis0[i]);
      l1 += (p[i] - o[i]) * static_cast<L>(to.axis1[i]);
    }
    return l0 * l0 + l1 * l1;
  };
  const L want = static_cast<L>(static_cast<std::int32_t>(dir));
  std::size_t first = 0;
  for (std::size_t k = 1; k < roots.size(); ++k) {
    if (std::abs(roots[k]) < std::abs(roots[first])) {
      first = k;
    }
  }
  std::size_t taken = first;
  if (roots[first] * want < 0.L) {
    std::size_t best = roots.size();
    for (std::size_t k = 0; k < roots.size(); ++k) {
      if (roots[k] * want >= 0.L && (best == roots.size() || std::abs(roots[k]) < std::abs(roots[best]))) {
        best = k;
      }
    }
    if (best < roots.size() && offCentre(roots[best]) < offCentre(roots[first])) {
      taken = best;
    }
  }
  out.found = true;
  out.path = roots[taken];
  L p[3];
  point(out.path, p);
  for (std::int32_t i = 0; i < 3; ++i) {
    out.loc[0] += (p[i] - o[i]) * static_cast<L>(to.axis0[i]);
    out.loc[1] += (p[i] - o[i]) * static_cast<L>(to.axis1[i]);
  }
  return out;
}

/// The radial plane at 2.3 cm about azimuth \a phi0, and a barrel plane at
/// \a radius and \a z about it, its normal turned by \a rotate in azimuth and
/// tilted by \a tilt out of the transverse plane: where the tilted-plane
/// tests start, and the plane they cross.
static std::pair<TrackingSurface, TrackingSurface> tiltedBarrelPlanes(double phi0, double radius, double z, double tilt, double rotate)
{
  const double n[3] = {std::cos(tilt) * std::cos(phi0 + rotate), std::cos(tilt) * std::sin(phi0 + rotate), std::sin(tilt)};
  const double origin[3] = {radius * std::cos(phi0), radius * std::sin(phi0), z};
  const double startOrigin[3] = {2.3 * std::cos(phi0), 2.3 * std::sin(phi0), 0.};
  const double startNormal[3] = {std::cos(phi0), std::sin(phi0), 0.};
  return {tiltedPlane(startOrigin, startNormal, 1), tiltedPlane(origin, n, 2)};
}

/// On planes of any orientation -- barrel planes tilted out of the transverse
/// plane, discs tilted off the beam, far beyond any alignment -- the propagator
/// lands on the crossing of the whole stored normal that its rule takes, to the
/// budget in path and position, in both directions and at low momentum.
BOOST_AUTO_TEST_CASE(TiltedPlanesAreCrossedWhereTheWholeNormalSays)
{
  boost::random::mt19937 rng(20261128);
  boost::random::uniform_real_distribution<double> unit(0., 1.);
  std::int32_t compared = 0;
  std::int32_t large = 0;
  for (std::int32_t trial = 0; trial < 2000; ++trial) {
    const bool disc = trial % 2 == 1;
    const Propagator prop{.bzKiloGauss = trial % 6 < 2 ? 5.F : (trial % 6 < 4 ? 20.F : (trial % 6 == 4 ? 0.F : 2.F))};
    const double tilt = (unit(rng) - 0.5) * (trial % 8 < 4 ? 0.01 : 0.6);
    const double phi0 = 2. * kPi<double> * unit(rng);
    const auto [from, to] = [&] {
      if (!disc) {
        const double rotate = 0.6 * (unit(rng) - 0.5);
        const double radius = 5. + 40. * unit(rng);
        return tiltedBarrelPlanes(phi0, radius, 30. * (unit(rng) - 0.5), tilt, rotate);
      }
      const double gamma = 2. * kPi<double> * unit(rng);
      const double n[3] = {std::sin(tilt) * std::cos(gamma), std::sin(tilt) * std::sin(gamma), std::cos(tilt)};
      const double origin[3] = {8. * (unit(rng) - 0.5), 8. * (unit(rng) - 0.5), 20. + 60. * unit(rng)};
      constexpr double kStartOrigin[3]{};
      constexpr double kStartNormal[3]{0., 0., 1.};
      return std::pair{tiltedPlane(kStartOrigin, kStartNormal, 1), tiltedPlane(origin, n, 2)};
    }();
    const double theta = disc ? 0.05 + 0.5 * unit(rng) : 0.3 + 2.5 * unit(rng);
    const double phi = disc ? 2. * kPi<double> * unit(rng) : phi0 + 0.6 * (unit(rng) - 0.5);
    const double p = 0.05 + 2. * unit(rng);
    const double charge = unit(rng) < 0.5 ? -1. : 1.;
    const auto dir = trial % 3 == 0 ? PropagationDirection::kBackward : PropagationDirection::kForward;
    BoundTrackState st = stateOn(from, phi, theta, charge / p);
    const ReferenceCrossing ref = referenceCrossing(prop, st, from, to, dir);
    const auto res = propagate(prop, st, from, to, dir);
    const bool landed = res.status == PropagationStatus::kOk || res.status == PropagationStatus::kOutOfBounds;
    BOOST_TEST_CONTEXT("trial " << trial << (disc ? " disc" : " barrel") << ", tilt " << tilt << ", p " << p << ", charge " << charge << ", theta " << theta)
    {
      if (!ref.found) {
        BOOST_TEST(!landed);
        continue;
      }
      if (!landed) {
        // The reference's crossing exists, but the propagator may decline it
        // for its own later tests: grazing or the wrong direction.
        BOOST_TEST((res.status == PropagationStatus::kGrazing || res.status == PropagationStatus::kWrongDirection));
        continue;
      }
      // The direction enters as float sines and cosines (`propagate`), an error
      // across the track that a crossing at incidence c stretches by 1 / c
      // along the plane.
      const auto arrivedTheta = static_cast<double>(st.theta());
      const auto arrivedPhi = static_cast<double>(st.phi());
      const double direction[3]{std::sin(arrivedTheta) * std::cos(arrivedPhi), std::sin(arrivedTheta) * std::sin(arrivedPhi), std::cos(arrivedTheta)};
      const long double along = kPosTol / std::abs(cosIncidence(to, direction));
      BOOST_TEST(std::abs(static_cast<long double>(res.pathLength) - ref.path) < along * (1.L + std::abs(ref.path) / 100.L));
      BOOST_TEST(std::abs(static_cast<long double>(st.loc0()) - ref.loc[0]) < along);
      BOOST_TEST(std::abs(static_cast<long double>(st.loc1()) - ref.loc[1]) < along);
      ++compared;
      large += std::abs(tilt) > 0.1 ? 1 : 0;
    }
  }
  BOOST_TEST_MESSAGE("tilted planes: " << compared << " crossings compared, " << large << " of them on tilts above 0.1 rad");
  BOOST_TEST(compared > 600);
  BOOST_TEST(large > 150);
}

/// The float solve (the follow's and the inactive rows' hole tests) on the same
/// tilted planes, held to what a float resolves at these distances.
BOOST_AUTO_TEST_CASE(TiltedPlanesInTheFloatSolve)
{
  boost::random::mt19937 rng(20261129);
  const boost::random::uniform_real_distribution<double> unit(0., 1.);
  std::int32_t compared = 0;
  for (std::int32_t trial = 0; trial < 1000; ++trial) {
    const Propagator prop{.bzKiloGauss = 5.F};
    const double tilt = 0.05 * (unit(rng) - 0.5);
    const double phi0 = 2. * kPi<double> * unit(rng);
    const auto [from, to] = tiltedBarrelPlanes(phi0, 5. + 40. * unit(rng), 0., tilt, 0.);
    BoundTrackState st = stateOn(from, phi0 + 0.4 * (unit(rng) - 0.5), 0.5 + 2. * unit(rng), (unit(rng) < 0.5 ? -1. : 1.) / (0.2 + 2. * unit(rng)));
    const ReferenceCrossing ref = referenceCrossing(prop, st, from, to, PropagationDirection::kForward);
    const auto res = propagate<Scalar>(prop, st, from, to, PropagationDirection::kForward);
    const bool landed = res.status == PropagationStatus::kOk || res.status == PropagationStatus::kOutOfBounds;
    BOOST_TEST_CONTEXT("trial " << trial << ", tilt " << tilt)
    {
      BOOST_TEST((ref.found || !landed));
      if (ref.found && !landed) {
        BOOST_TEST((res.status == PropagationStatus::kGrazing || res.status == PropagationStatus::kWrongDirection));
      }
      if (!ref.found || !landed) {
        continue;
      }
      BOOST_TEST(std::abs(static_cast<long double>(st.loc0()) - ref.loc[0]) < 2e-4L);
      BOOST_TEST(std::abs(static_cast<long double>(st.loc1()) - ref.loc[1]) < 2e-4L);
    }
    ++compared;
  }
  BOOST_TEST_MESSAGE("float solve: " << compared << " crossings compared");
  BOOST_TEST(compared > 300);
}

/// A tilted plane (normal (0.6, 0, 0.8)) that a nearly transverse track at 2 T
/// crosses twice within its first turn, at 82 and 263 cm, while the disc
/// solve for the normal's z part alone lands a full circle out, near 628 cm,
/// where the dropped transverse part happens to be almost zero: the nearest
/// crossing is taken, not the one the branch starts from.
BOOST_AUTO_TEST_CASE(TheNearestCrossingOfATiltedPlaneIsTaken)
{
  const Propagator prop{.bzKiloGauss = 20.F};
  const double startOrigin[3] = {0., 0., 0.};
  const double startNormal[3] = {0., 0., 1.};
  const double origin[3] = {-0.00028913602, 0., 62.83185196};
  const double normal[3] = {0.6, 0., 0.8};
  const TrackingSurface from = tiltedPlane(startOrigin, startNormal, 1);
  const TrackingSurface to = tiltedPlane(origin, normal, 2);
  BoundTrackState st = stateOn(from, 0., 1.47062886, -1.66782057);
  const ReferenceCrossing ref = referenceCrossing(prop, st, from, to, PropagationDirection::kForward);
  BOOST_TEST_REQUIRE(ref.found);
  BOOST_TEST(std::abs(ref.path - 82.11591L) < 1e-3L);
  const auto res = propagate(prop, st, from, to, PropagationDirection::kForward);
  BOOST_TEST_REQUIRE((res.status == PropagationStatus::kOk || res.status == PropagationStatus::kOutOfBounds));
  BOOST_TEST(std::abs(static_cast<long double>(res.pathLength) - ref.path) < 1e-4L);
  BOOST_TEST(std::abs(static_cast<long double>(st.loc0()) - ref.loc[0]) < kPosTol);
  BOOST_TEST(std::abs(static_cast<long double>(st.loc1()) - ref.loc[1]) < kPosTol);
}

} // namespace o2::gtrk

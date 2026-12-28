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

/// \file testCovarianceTransport.cxx
/// \brief The Jacobian, the covariance transport and the scattering term.
///
/// The Monte Carlo case is the one that matters: a Jacobian can be
/// self-consistently wrong, but a sample covariance built by actually
/// propagating twenty thousand perturbed states cannot agree with it by
/// accident.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK CovarianceTransport
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/CovarianceTransport.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "Oracles.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace o2::gtrk
{

static TrackingSurface barrelPlane(double x, SensorID id)
{
  const Scalar origin[3]{static_cast<Scalar>(x), 0.F, 0.F};
  TrackingSurface s = radialPlane(origin, 0.F, 1.F);
  s.bounds = SurfaceBounds{.halfX = 1e6F, .halfY = 1e6F};
  s.id = id;
  return s;
}

static TrackingSurface discAt(double z, SensorID id)
{
  const Scalar origin[3]{0.F, 0.F, static_cast<Scalar>(z)};
  TrackingSurface s = discPlane(origin, 0.F, 1.F);
  s.bounds = SurfaceBounds{.halfX = 1e6F, .halfY = 1e6F};
  s.id = id;
  return s;
}

static BoundTrackState makeState(SensorID id, double phi, double theta, double qOverP)
{
  BoundTrackState st;
  st.par[kPhi] = static_cast<Scalar>(phi);
  st.par[kTheta] = static_cast<Scalar>(theta);
  st.par[kQOverP] = static_cast<Scalar>(qOverP);
  st.surface = id;
  return st;
}

BOOST_AUTO_TEST_CASE(JacobianPublishesItsCrossingWithoutChangingTheResult)
{
  const Propagator prop;
  const auto from = barrelPlane(3.4, 1);
  boost::random::mt19937 random{4703U};
  const boost::random::uniform_real_distribution<double> phi{-1.2, 1.2};
  const boost::random::uniform_real_distribution<double> theta{0.15, 2.99};
  const boost::random::uniform_real_distribution<double> qOverP{-20., 20.};
  std::uint32_t successful = 0U;
  std::uint32_t failed = 0U;
  for (std::uint32_t trial = 0U; trial < 1000U; ++trial) {
    const auto to = trial % 2U == 0U ? barrelPlane(17.2, 2) : discAt(trial % 4U == 1U ? 29. : -29., 2);
    const auto seed = makeState(1, phi(random), theta(random), qOverP(random));
    SolenoidJacobian expectedJacobian;
    const auto expectedStatus = jacobianAnalytic(prop, seed, from, to, PropagationDirection::kForward, expectedJacobian);
    auto expectedState = seed;
    const auto expectedResult = propagate(prop, expectedState, from, to, PropagationDirection::kForward);
    auto actualState = seed; // In-place aliasing is used by filterStep.
    SolenoidJacobian actualJacobian;
    PropagationResult actualResult;
    const auto actualStatus = jacobianAnalytic(prop, actualState, from, to, PropagationDirection::kForward, actualJacobian, &actualState, &actualResult);
    BOOST_TEST(static_cast<std::uint32_t>(actualStatus) == static_cast<std::uint32_t>(expectedStatus));
    if (actualStatus == PropagationStatus::kOk) {
      // Bit identity is intentional, including floating-point encodings; these records have no padding.
      // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison)
      BOOST_TEST(std::memcmp(&actualState, &expectedState, sizeof(BoundTrackState)) == 0);
      // Bit identity is intentional, including floating-point encodings; these records have no padding.
      // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison)
      BOOST_TEST(std::memcmp(&actualJacobian, &expectedJacobian, sizeof(SolenoidJacobian)) == 0);
      BOOST_TEST(static_cast<std::uint32_t>(actualResult.status) == static_cast<std::uint32_t>(expectedResult.status));
      BOOST_TEST(exactlyEqual(actualResult.pathLength, expectedResult.pathLength));
      ++successful;
    } else {
      // Bit identity is intentional, including floating-point encodings; these records have no padding.
      // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison)
      BOOST_TEST(std::memcmp(&actualState, &seed, sizeof(BoundTrackState)) == 0);
      // The propagation's result whatever the Jacobian does.
      BOOST_TEST(static_cast<std::uint32_t>(actualResult.status) == static_cast<std::uint32_t>(expectedResult.status));
      ++failed;
    }
  }
  BOOST_TEST(successful > 100U);
  BOOST_TEST(failed > 10U);
}

/// Propagate many samples drawn from a diagonal source covariance and compare
/// the sample covariance at the target with F P F^T.
static void checkMonteCarloClosure(const TrackingSurface& from, const TrackingSurface& to, const BoundTrackState& seed, double tolerance, bool analytic = false)
{
  const Propagator prop;
  constexpr std::int32_t kSamples = 20000;

  const Scalar sigma[kNBoundParams] = {5e-3F, 5e-3F, 1e-3F, 1e-3F, 1e-3F};

  BoundTrackState st = seed;
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    st.variance(i) = sigma[i] * sigma[i];
  }

  Scalar step[kNBoundParams] = {};
  defaultDifferenceSteps(step);
  BoundTrackState transported = st;
  if (analytic) {
    SolenoidJacobian jac;
    BOOST_TEST((jacobianAnalytic(prop, st, from, to, PropagationDirection::kForward, jac) == PropagationStatus::kOk));
    auto factors = factorCovariance(st.cov);
    BOOST_REQUIRE(transportFactors(jac, StepNoise{}, factors));
    covarianceFromFactors(factors, transported.cov);
  } else {
    Scalar jac[kJacobianSize] = {};
    BOOST_TEST((jacobianFiniteDifference(prop, st, from, to, PropagationDirection::kForward, step, jac) == PropagationStatus::kOk));
    transportCovarianceDense(jac, transported.cov);
  }
  BOOST_TEST((propagate(prop, transported, from, to, PropagationDirection::kForward).status == PropagationStatus::kOk));

  boost::random::mt19937 rng(20260919);
  boost::random::normal_distribution<double> gauss(0., 1.);

  std::vector<std::array<double, kNBoundParams>> out;
  out.reserve(kSamples);
  for (std::int32_t n = 0; n < kSamples; ++n) {
    BoundTrackState s = seed;
    for (std::int32_t i = 0; i < kNBoundParams; ++i) {
      s.par[i] += static_cast<Scalar>(gauss(rng) * static_cast<double>(sigma[i]));
    }
    if (propagate(prop, s, from, to, PropagationDirection::kForward).status != PropagationStatus::kOk) {
      continue;
    }
    std::array<double, kNBoundParams> row{};
    for (std::int32_t i = 0; i < kNBoundParams; ++i) {
      row[static_cast<std::uint32_t>(i)] = static_cast<double>(s.par[i]);
    }
    out.push_back(row);
  }
  BOOST_TEST(out.size() > kSamples / 2);

  const auto n = static_cast<double>(out.size());
  std::array<double, kNBoundParams> mean{};
  for (const auto& row : out) {
    for (std::int32_t i = 0; i < kNBoundParams; ++i) {
      mean[static_cast<std::uint32_t>(i)] += row[static_cast<std::uint32_t>(i)] / n;
    }
  }

  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    for (std::uint32_t j = 0; j <= i; ++j) {
      double acc = 0.;
      for (const auto& row : out) {
        acc += (row[i] - mean[i]) * (row[j] - mean[j]);
      }
      const double sample = acc / (n - 1.);
      const auto predicted = static_cast<double>(transported.covAt(i, j));
      const double scale = std::sqrt(static_cast<double>(transported.variance(i)) * static_cast<double>(transported.variance(j)));
      // Compared against the geometric mean of the two variances, so an
      // off-diagonal element is judged on the same footing as a diagonal one.
      BOOST_TEST(std::abs(sample - predicted) < tolerance * scale);
      // With a correct Jacobian the residual is a per cent or two: the Monte
      // Carlo's own 1/sqrt(2N), about 0.5 %, and the second-order terms a
      // linearised transport does not carry and the sample covariance does.
      // A 10 % error in a dominant Jacobian entry shows up well above 5 %, so
      // the window is comfortably above the floor and well below a real fault.
      // Do not "fix" a residual of a per cent or two here.
    }
  }
}

/// The finite-difference Jacobian of \a st from \a from to \a to, the exact
/// analytic one, and the floor below which the reference cannot resolve an
/// entry: a central difference of a float output carries about 1e-6 cm / 2h,
/// stretched by 1 / |n . d| on a target the track crosses shallowly.
struct JacobianReference {
  Scalar reference[kJacobianSize] = {};
  Scalar exact[kJacobianSize] = {};
  double floor = 0.;
};

/// \a st's Jacobian against its reference; nothing where the reference
/// cannot reach \a to (a fact about the track).
static std::optional<JacobianReference> jacobianReference(const Propagator& prop, const BoundTrackState& st, const TrackingSurface& from, const TrackingSurface& to)
{
  JacobianReference result;
  Scalar step[kNBoundParams] = {};
  defaultDifferenceSteps(step);
  if (jacobianFiniteDifference(prop, st, from, to, PropagationDirection::kForward, step, result.reference) != PropagationStatus::kOk) {
    return std::nullopt;
  }
  BoundTrackState arrived = st;
  BOOST_REQUIRE(propagate(prop, arrived, from, to, PropagationDirection::kForward).status == PropagationStatus::kOk);
  const auto arrivedTheta = static_cast<double>(arrived.theta());
  const auto arrivedPhi = static_cast<double>(arrived.phi());
  const double direction[3]{std::sin(arrivedTheta) * std::cos(arrivedPhi), std::sin(arrivedTheta) * std::sin(arrivedPhi), std::cos(arrivedTheta)};
  result.floor = 1e-3 / std::abs(cosIncidence(to, direction));
  SolenoidJacobian exactSol;
  BOOST_TEST((jacobianAnalytic<ExactScalar>(prop, st, from, to, PropagationDirection::kForward, exactSol) == PropagationStatus::kOk));
  expandJacobian(exactSol, result.exact);
  return result;
}

BOOST_AUTO_TEST_CASE(TransportedCovarianceMatchesAMonteCarloInTheBarrel) { checkMonteCarloClosure(barrelPlane(3.4, 1), barrelPlane(17.2, 2), makeState(1, 0.1, 1.2, 1. / 2.), 0.05); }

BOOST_AUTO_TEST_CASE(TransportedCovarianceMatchesAMonteCarloAtHighEta)
{
  // sin(theta) = 0.05 puts the track on the outermost disc at r = 7.6 cm, the
  // inner ring. This case matters because the curvature carries a
  // 1/sin(theta), so theta and q/p are amplified twentyfold and strongly
  // correlated exactly here -- and nowhere near mid-rapidity, where a
  // barrel-only test would never see it.
  checkMonteCarloClosure(discAt(0., 1), discAt(152., 2), makeState(1, 0.3, 0.05, 1. / 5.), 0.05);
}

BOOST_AUTO_TEST_CASE(AnalyticJacobianAgreesWithTheReferenceAcrossTheAcceptance)
{
  // 50 MeV to 100 GeV, both charges, theta from 0.05 (the outermost disc's
  // inner ring) to 2.4, barrel-to-barrel and through the endcap.
  //
  // The tolerance is two-sided on purpose. A pure relative test is meaningless
  // on entries near zero, where the reference is noise: a central difference
  // of a float output carries about 1e-6 cm / 2h, which is 5e-4 at the phi
  // step at normal incidence, and 1 / |n . d| times that at the target -- the
  // float rounding of the start moves the intersection that much more along a
  // plane the track crosses shallowly (0.012 at theta = 0.05 on a barrel
  // plane). A pure absolute test is meaningless on the large entries, which
  // reach 150 at high eta. So: an absolute floor for what the reference cannot
  // resolve, and a relative term for what it can.
  const Propagator prop;
  const TrackingSurface pairs[3][2] = {{barrelPlane(3.4, 1), barrelPlane(7.0, 2)}, {barrelPlane(3.4, 1), barrelPlane(17.2, 2)}, {discAt(0., 1), discAt(152., 2)}};

  std::int32_t checked = 0;
  for (const auto& pair : pairs) {
    for (const double pT : {0.05, 0.1, 0.5, 1.0, 10.0, 100.0}) {
      for (const double theta : {0.05, 0.3, 0.9, 1.5708, 2.4}) {
        for (const double charge : {1., -1.}) {
          for (const double phi : {0.0, 0.7, -2.1}) {
            const BoundTrackState st = makeState(1, phi, theta, charge * std::sin(theta) / pT);
            const auto reference = jacobianReference(prop, st, pair[0], pair[1]);
            if (!reference) {
              continue;
            }
            SolenoidJacobian sol;
            Scalar ana[kJacobianSize] = {};
            BOOST_TEST((jacobianAnalytic<Scalar>(prop, st, pair[0], pair[1], PropagationDirection::kForward, sol) == PropagationStatus::kOk));
            expandJacobian(sol, ana);

            for (std::int32_t i = 0; i < kJacobianSize; ++i) {
              const auto ref = static_cast<double>(reference->reference[i]);
              const auto exact = static_cast<double>(reference->exact[i]);
              const double diff = std::abs(static_cast<double>(ana[i]) - ref);
              const double precisionDiff = std::abs(static_cast<double>(ana[i]) - exact);
              BOOST_TEST_CONTEXT("pT " << pT << ", theta " << theta << ", charge " << charge << ", phi " << phi << ", element " << i)
              {
                BOOST_TEST(diff < reference->floor + 5e-3 * std::abs(ref));
                BOOST_TEST(precisionDiff < 2e-5 + 5e-5 * std::abs(exact));
              }
            }
            ++checked;
          }
        }
      }
    }
  }
  // If a change makes most targets unreachable the loop above would pass
  // vacuously, so pin how much of it actually ran.
  BOOST_TEST(checked > 250);
}

/// On tilted planes (a barrel plane tilted out of the transverse plane, a disc
/// tilted off the beam, both by 0.2 rad, far beyond alignment) the analytic
/// Jacobian is the derivative of the propagation: the point lands on the plane
/// of the whole normal the Jacobian is written for.
BOOST_AUTO_TEST_CASE(AnalyticJacobianMatchesFiniteDifferencesOnTiltedPlanes)
{
  const Propagator prop;
  const double barrelOrigin[3] = {17.2, 0., 3.};
  const double barrelNormal[3] = {std::cos(0.2), 0., std::sin(0.2)};
  const double discOrigin[3] = {2., -1., 60.};
  const double discNormal[3] = {std::sin(0.2) * std::cos(0.7), std::sin(0.2) * std::sin(0.7), std::cos(0.2)};
  const TrackingSurface pairs[2][2] = {{barrelPlane(3.4, 1), tiltedPlane(barrelOrigin, barrelNormal, 2)}, {discAt(0., 1), tiltedPlane(discOrigin, discNormal, 2)}};

  std::int32_t checked = 0;
  for (std::int32_t pair = 0; pair < 2; ++pair) {
    for (const double pT : {0.1, 0.5, 2.0, 20.0}) {
      for (const double theta : pair == 0 ? std::array<double, 3>{0.6, 1.2, 2.0} : std::array<double, 3>{0.1, 0.25, 0.4}) {
        for (const double charge : {1., -1.}) {
          for (const double phi : {0.0, 0.3, -0.4}) {
            const BoundTrackState st = makeState(1, phi, theta, charge * std::sin(theta) / pT);
            const auto reference = jacobianReference(prop, st, pairs[pair][0], pairs[pair][1]);
            if (!reference) {
              continue;
            }
            for (std::int32_t i = 0; i < kJacobianSize; ++i) {
              const auto ref = static_cast<double>(reference->reference[i]);
              BOOST_TEST_CONTEXT("pair " << pair << ", pT " << pT << ", theta " << theta << ", charge " << charge << ", phi " << phi << ", element " << i)
              {
                BOOST_TEST(std::abs(static_cast<double>(reference->exact[i]) - ref) < reference->floor + 5e-3 * std::abs(ref));
              }
            }
            ++checked;
          }
        }
      }
    }
  }
  BOOST_TEST(checked > 100);
}

BOOST_AUTO_TEST_CASE(ScalarJacobianMatchesExactNearTheGrazingLimit)
{
  const Propagator prop;
  const auto from = barrelPlane(0., 1);
  const auto to = barrelPlane(1., 2);

  for (const double incidence : {0.0101, 0.011, 0.02, 0.05, 0.06}) {
    const auto phi = std::acos(incidence);
    const BoundTrackState st = makeState(1, phi, 0.5 * kPi<double>, 0.);
    SolenoidJacobian scalarSol;
    SolenoidJacobian exactSol;
    const auto scalarStatus = jacobianAnalytic<Scalar>(prop, st, from, to, PropagationDirection::kForward, scalarSol);
    const auto exactStatus = jacobianAnalytic<ExactScalar>(prop, st, from, to, PropagationDirection::kForward, exactSol);

    BOOST_TEST_CONTEXT("incidence " << incidence)
    {
      BOOST_REQUIRE(scalarStatus == PropagationStatus::kOk);
      BOOST_REQUIRE(exactStatus == scalarStatus);
      Scalar scalar[kJacobianSize] = {};
      Scalar exact[kJacobianSize] = {};
      expandJacobian(scalarSol, scalar);
      expandJacobian(exactSol, exact);
      for (std::int32_t i = 0; i < kJacobianSize; ++i) {
        const auto expected = static_cast<double>(exact[i]);
        const double diff = std::abs(static_cast<double>(scalar[i]) - expected);
        BOOST_TEST(diff < 2e-4 + 1e-4 * std::abs(expected));
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(TheAnalyticJacobianAlsoClosesAgainstTheMonteCarlo)
{
  // The reference and the analytic form can only agree with each other by
  // accident if they share a mistake; agreeing with propagated samples as well
  // rules that out.
  checkMonteCarloClosure(barrelPlane(3.4, 1), barrelPlane(17.2, 2), makeState(1, 0.1, 1.2, 1. / 2.), 0.05, true);
  checkMonteCarloClosure(discAt(0., 1), discAt(152., 2), makeState(1, 0.3, 0.05, 1. / 5.), 0.05, true);
}

BOOST_AUTO_TEST_CASE(HighlandReproducesASensorByHand)
{
  // 125 um of silicon, X0 = 9.37 cm, so x/X0 = 1.334e-3 and Highland gives
  // 0.372 mrad at 1 GeV. The whole material model rests on this number, so it
  // is checked rather than remembered.
  const Scalar x2X0 = 0.0125F / 9.37F;
  BOOST_TEST(std::abs(static_cast<double>(x2X0) - 1.334e-3) < 1e-5);

  // A step alone (its own logarithm) of a massless particle: beta = 1.
  const Scalar t0 = highlandTheta0(x2X0, x2X0, 1.F, 0.F, 1.F);
  BOOST_TEST(std::abs(static_cast<double>(t0) - 3.718e-4) < 1e-6);

  // 1/p scaling, and two sensors -- the overlap case -- 46 % wider.
  BOOST_TEST(std::abs(static_cast<double>(highlandTheta0(x2X0, x2X0, 10.F, 0.F, 1.F)) - 3.718e-5) < 1e-7);
  const auto ratio = static_cast<double>(highlandTheta0(2.F * x2X0, 2.F * x2X0, 1.F, 0.F, 1.F)) / static_cast<double>(t0);
  BOOST_TEST(std::abs(ratio - 1.46) < 0.01);

  BOOST_TEST(std::abs(static_cast<double>(highlandTheta0(0.F, 0.F, 1.F, 0.F, 1.F))) < 1e-12);

  // Charge z (PDG eq. 34.16): z / (beta p) in front, z^2 in the logarithm;
  // a 3He of 2 GeV, by hand.
  constexpr double kHelium3 = 2.80839;
  const double beta2 = 4. / (4. + (kHelium3 * kHelium3));
  const double byHand = 0.0136 * 2. / (2. * std::sqrt(beta2)) * std::sqrt(static_cast<double>(x2X0)) * (1. + (0.038 * std::log(static_cast<double>(x2X0) * 4. / beta2)));
  BOOST_TEST(static_cast<double>(highlandTheta0(x2X0, x2X0, 2.F, static_cast<Scalar>(kHelium3), 2.F)) == byHand, boost::test_tools::tolerance(1e-5));
}

BOOST_AUTO_TEST_CASE(ScatteringProjectsOntoTheTwoAngles)
{
  const auto noise = scatteringNoise(1e-3F, 0.5F);
  const double sine = std::sin(0.5);
  BOOST_TEST(std::abs(static_cast<double>(noise.theta) - 1e-6) < 1e-12);
  BOOST_TEST(std::abs(static_cast<double>(noise.phi) - 1e-6 / (sine * sine)) < 1e-12);
}

/// The factored prediction is the double one, F (P + Q_before) F^T +
/// Q_after, to float precision on every element, over the planes and momenta
/// of the structured transport's test, for full covariances and every kind of
/// noise, straggling included, the nearer one's place and its spread along the
/// step and the loss's change of q/p too.
BOOST_AUTO_TEST_CASE(FactoredPredictionMatchesTheDoubleOne)
{
  const Propagator prop;
  const TrackingSurface pairs[3][2] = {{barrelPlane(3.4, 1), barrelPlane(7.0, 2)}, {barrelPlane(3.4, 1), barrelPlane(17.2, 2)}, {discAt(0., 1), discAt(152., 2)}};
  boost::random::mt19937 rng(11);
  const boost::random::uniform_real_distribution<double> unit(-1., 1.);
  boost::random::uniform_real_distribution<double> positive(0.1, 1.);
  std::int32_t checked = 0;
  double worst = 0.;
  for (const auto& pair : pairs) {
    for (const double pT : {0.1, 1.0, 50.0}) {
      for (const double theta : {0.05, 0.9}) {
        const BoundTrackState seed = makeState(1, 0.4, theta, std::sin(theta) / pT);
        SolenoidJacobian jac;
        BOOST_REQUIRE(jacobianAnalytic(prop, seed, pair[0], pair[1], PropagationDirection::kForward, jac) == PropagationStatus::kOk);
        for (std::int32_t trial = 0; trial < 20; ++trial) {
          // P = L L^T with L lower triangular: positive definite, every
          // element correlated, the scales of a fit's (cm, rad, 1/GeV).
          constexpr std::array<double, kNBoundParams> kScale{1e-2, 1e-2, 1e-3, 1e-3, 1e-2};
          double l[kNBoundParams][kNBoundParams]{};
          for (std::int32_t i = 0; i < kNBoundParams; ++i) {
            for (std::int32_t j = 0; j < i; ++j) {
              l[i][j] = 0.7 * unit(rng) * kScale[static_cast<std::uint32_t>(i)];
            }
            l[i][i] = positive(rng) * kScale[static_cast<std::uint32_t>(i)];
          }
          Scalar cov[kBoundCovSize]{};
          for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
            for (std::uint32_t j = 0; j <= i; ++j) {
              double sum = 0.;
              for (std::uint32_t k = 0; k <= j; ++k) {
                sum += l[i][k] * l[j][k];
              }
              cov[covIndex(i, j)] = static_cast<Scalar>(sum);
            }
          }
          // A third of the trials without noise, the rest with every kind.
          const auto pick = [&](double scale) { return trial % 3 == 0 ? 0.F : static_cast<Scalar>(positive(rng) * scale); };
          const StepNoise noise{
            .phiBefore = pick(1e-6),
            .thetaBefore = pick(1e-6),
            .phiAfter = pick(1e-6),
            .thetaAfter = pick(1e-6),
            .qOverPAfter = pick(1e-5),
            .lever = trial % 3 == 0 ? 1.F : static_cast<Scalar>(positive(rng)),
            .spread = pick(1. / 12.), // at most a uniform place's along the step
          };
          jac.qOverP = trial % 2 == 0 ? 1.F : static_cast<Scalar>(1. + (0.1 * unit(rng)));

          auto factors = factorCovariance(cov);
          BOOST_REQUIRE(transportFactors(jac, noise, factors));
          Scalar fromFactors[kBoundCovSize]{};
          covarianceFromFactors(factors, fromFactors);
          ExactScalar exact[kBoundCovSize]{};
          predictCovarianceExact(jac, noise, cov, exact);
          for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
            for (std::uint32_t j = 0; j <= i; ++j) {
              const double scale = std::sqrt(exact[covIndex(i, i)] * exact[covIndex(j, j)]);
              const double error = std::abs(static_cast<double>(fromFactors[covIndex(i, j)]) - exact[covIndex(i, j)]) / scale;
              worst = std::max(worst, error);
              BOOST_TEST_CONTEXT("pT " << pT << " theta " << theta << " trial " << trial << " element " << i << j) { BOOST_TEST(error < 1e-5); }
            }
          }
          ++checked;
        }
      }
    }
  }
  BOOST_TEST_MESSAGE("factored prediction against double: " << checked << " predictions, worst element " << worst << " of its sigmas' product");
  BOOST_TEST(checked == 360);
}

/// Why the fit carries factors:
/// a state fixed by one measurement to a 2.9 um pixel, its direction still
/// the diffuse 0.1 rad, carried from one VD layer to the next at eta 3, where
/// loc1 (z) moves by r / sin^2(theta) = 71 cm per radian of theta. The
/// predicted loc1 variance is 50 cm^2; what the next update needs is loc1's
/// variance given the direction and q/p -- the pixel's and the scattering's,
/// about 1e-8 of it at 50 GeV. As factors it is D_1, and it comes out to
/// float's precision on itself. A float P of the same step cannot hold it:
/// half a float's step at 50 cm^2 is more than the whole of it, so what its
/// factorization gives for it is rounding noise.
BOOST_AUTO_TEST_CASE(FactoredPredictionKeepsWhatAFloatCovarianceLoses)
{
  SolenoidJacobian jac;
  jac.loc0[kLoc0] = 1.F;
  jac.loc1[kLoc1] = 1.F;
  jac.loc1[kTheta] = -71.F;
  jac.phi[kPhi] = 1.F;
  Scalar cov[kBoundCovSize]{};
  cov[covIndex(kLoc0, kLoc0)] = 8.33e-8F; // (10 um)^2 / 12
  cov[covIndex(kLoc1, kLoc1)] = 8.33e-8F;
  cov[covIndex(kPhi, kPhi)] = 1e-2F;
  cov[covIndex(kTheta, kTheta)] = 1e-2F;
  cov[covIndex(kQOverP, kQOverP)] = 1e-2F;
  // theta0 = 1.2e-5 each half, 50 GeV through 1e-3 X0/cm over 7 cm.
  const Scalar t2 = 1.2e-5F * 1.2e-5F;
  const Scalar s2 = 0.0993F * 0.0993F; // sin^2 theta at eta 3
  const StepNoise noise{.phiBefore = t2 / s2, .thetaBefore = t2, .phiAfter = t2 / s2, .thetaAfter = t2};

  ExactScalar exact[kBoundCovSize]{};
  predictCovarianceExact(jac, noise, cov, exact);
  ExactScalar exactUpper[kBoundUpperSize]{};
  ExactScalar exactDiagonal[kNBoundParams]{};
  detail::factorUD(exact, exactUpper, exactDiagonal);
  const double conditional = exactDiagonal[kLoc1];
  BOOST_TEST(conditional > 0.);

  auto factors = factorCovariance(cov);
  BOOST_REQUIRE(transportFactors(jac, noise, factors));
  BOOST_TEST(std::abs(static_cast<double>(factors.diagonal[kLoc1]) / conditional - 1.) < 1e-5);

  const auto p11 = static_cast<Scalar>(exact[covIndex(kLoc1, kLoc1)]);
  const double halfStep = 0.5 * static_cast<double>(std::nextafter(p11, std::numeric_limits<Scalar>::infinity()) - p11);
  BOOST_TEST(conditional < halfStep);
}

} // namespace o2::gtrk

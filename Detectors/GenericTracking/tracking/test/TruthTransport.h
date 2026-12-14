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

/// \file TruthTransport.h
/// \brief A particle carried through an analytic detector (TruthDetector.h)
///        in small steps, apart from the fit's propagation: the truth the fit
///        tests are held to.
///
/// In a uniform longitudinal field a step is an exact helix; in a volume each
/// step of at most a fraction of the volume's crossing takes its collisions,
/// scattering and radiation at its end (TruthPhysics.h), so the material is
/// spread through the volume as the steps shrink. A sensor's plane crossed
/// within a step ends a shorter step on it: the measurement and the true
/// state there, after the material before the plane. Everything in double.

#ifndef GTRK_TEST_TRUTHTRANSPORT_H_
#define GTRK_TEST_TRUTHTRANSPORT_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "TruthDetector.h"
#include "TruthPhysics.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

namespace o2::gtrk::test::truth
{

/// GeV / (c kG cm): a unit charge's momentum change per path in a field.
inline constexpr double kFieldConstant = 0.299792458e-3;

/// A particle's position [cm] and momentum [GeV].
struct State {
  std::array<double, 3> x{};
  std::array<double, 3> p{};

  [[nodiscard]] double momentum() const { return std::hypot(p[0], p[1], p[2]); }
  [[nodiscard]] std::array<double, 3> direction() const
  {
    const double m = momentum();
    return {p[0] / m, p[1] / m, p[2] / m};
  }
};

/// What the transport takes from its material.
struct Physics {
  bool collisions = true;   ///< the mean energy loss
  bool fluctuations = true; ///< the loss drawn from its spectrum, not its mean
  bool scattering = true;
  bool radiation = true; ///< an electron's or positron's bremsstrahlung
};

struct Settings {
  double bzKiloGauss = 20.;
  /// The steps a volume's crossing is cut into at least.
  double stepsPerCrossing = 20.;
  /// The longest step [cm].
  double maxStep = 0.1;
  /// The soft transfers' cut over the mean excitation energy: the
  /// free-electron spectrum holds well above I.
  double cutOverExcitation = 10.;
  /// The particle stops below this kinetic energy [GeV].
  double stopKinetic = 1e-4;
  /// The longest path [cm] before a chain gives up.
  double maxPath = 300.;
  Physics physics{};
};

/// One exact helix step of length \a h of a particle of \a charge in the
/// field: the momentum turns about z by omega h, omega = c q Bz / p, the
/// sense the Lorentz force gives (dp/ds = c q t x B).
inline void helixStep(State& s, double h, double charge, double bzKiloGauss)
{
  const double p = s.momentum();
  const double omega = kFieldConstant * charge * bzKiloGauss / p;
  const double tx = s.p[0] / p;
  const double ty = s.p[1] / p;
  const double tz = s.p[2] / p;
  const double a = omega * h;
  // sin(a) / omega and (1 - cos(a)) / omega, by their series where a is small.
  const bool small = !(std::abs(a) > 1e-4);
  const double sinOverOmega = small ? h * (1. - (a * a / 6.)) : std::sin(a) / omega;
  const double oneMinusCosOverOmega = small ? h * a * (0.5 - (a * a / 24.)) : (1. - std::cos(a)) / omega;
  s.x[0] += (tx * sinOverOmega) + (ty * oneMinusCosOverOmega);
  s.x[1] += (ty * sinOverOmega) - (tx * oneMinusCosOverOmega);
  s.x[2] += tz * h;
  const double c = std::cos(a);
  const double sn = std::sin(a);
  const double px = s.p[0];
  const double py = s.p[1];
  s.p[0] = (px * c) + (py * sn);
  s.p[1] = (py * c) - (px * sn);
}

/// A crossing of a sensor: the measurement's place and the true state there.
struct Hit {
  SensorID sensor = kInvalidSensorID;
  double loc0 = 0.;
  double loc1 = 0.;
  State state{};
};

/// The transport of one particle.
class Transport
{
 public:
  Transport(const AnalyticDetector& detector, const Particle& particle, const Settings& settings) : mDetector(&detector), mParticle(particle), mSettings(settings) {}

  [[nodiscard]] const Particle& particle() const { return mParticle; }
  [[nodiscard]] const Settings& settings() const { return mSettings; }

  /// The next step's length from \a s: to the next volume boundary, at most
  /// a volume's crossing over `stepsPerCrossing` inside one, at most
  /// `maxStep`.
  [[nodiscard]] double stepLength(const State& s)
  {
    const auto u = s.direction();
    double h = std::min(mSettings.maxStep, mDetector->distanceToBoundary(s.x, u));
    const std::array<double, 3> middle{s.x[0] + (0.5 * h * u[0]), s.x[1] + (0.5 * h * u[1]), s.x[2] + (0.5 * h * u[2])};
    const std::int32_t volume = mDetector->volumeAt(middle);
    if (volume != mVolume) {
      enter(volume, s);
    }
    if (mVolume >= 0) {
      h = std::min(h, mCrossing / mSettings.stepsPerCrossing);
    }
    return h;
  }

  /// One step of \a h: the helix, then the material of the volume it lies in
  /// (`stepLength` found it). False if the particle stopped.
  bool step(State& s, double h, boost::random::mt19937_64& rng)
  {
    helixStep(s, h, mParticle.charge, mSettings.bzKiloGauss);
    if (mVolume < 0 || !(h > 0.)) {
      return true;
    }
    const auto& medium = mDetector->volumes[static_cast<std::uint32_t>(mVolume)].medium;
    const double p = s.momentum();
    double pAfter = p;
    if (mSettings.physics.collisions) {
      const double xRho = medium.density * h;
      double loss = 0.;
      if (mParticle.collisions == Collisions::kHeavy) {
        const auto spectrum = heavySpectrum(medium, mParticle, p, xRho, mSettings.cutOverExcitation * medium.meanExcitation);
        loss = mSettings.physics.fluctuations ? drawLoss(spectrum, rng) : spectrum.mean;
      } else {
        loss = stoppingPower(medium, mParticle, p) * xRho;
      }
      const double kinetic = kinematicsOf(mParticle, p).kinetic - loss;
      if (!(kinetic > mSettings.stopKinetic)) {
        return false;
      }
      pAfter = std::sqrt(kinetic * (kinetic + (2. * mParticle.mass)));
    }
    if (mSettings.physics.radiation && mParticle.collisions != Collisions::kHeavy) {
      const double z = drawRadiationFraction(h / medium.radiationLengthCm(), rng);
      const double energy = std::sqrt((pAfter * pAfter) + (mParticle.mass * mParticle.mass)) * z;
      if (!(energy - mParticle.mass > mSettings.stopKinetic)) {
        return false;
      }
      pAfter = std::sqrt((energy * energy) - (mParticle.mass * mParticle.mass));
    }
    for (auto& c : s.p) {
      c *= pAfter / p;
    }
    const double x2X0 = h / medium.radiationLengthCm();
    mTraversedX2X0 += x2X0;
    if (mSettings.physics.scattering && mSpanX2X0 > 0.) {
      // Highland's theta0 of the track's whole material, its variance shared
      // by the steps in proportion to their x/X0, at this step's momentum.
      const double theta0 = highlandTheta0(mParticle, pAfter, mSpanX2X0);
      kick(s, theta0 * std::sqrt(x2X0 / mSpanX2X0), rng);
    }
    return true;
  }

  /// The particle from \a start until it has crossed one sensor of each of
  /// \a layers' sensor ranges in order: \a hits, one per layer. False if it
  /// stops, loops away or misses one. Highland's formula is for the whole
  /// material a deflection accumulates over, not for each volume's: the
  /// track's x/X0 to its last hit, from a first run of the same chain with
  /// its mean loss alone, is the logarithm's.
  template <DetectorLayout Det>
  bool chain(State start, const TrackingGeometry<Det>& geometry, std::span<const std::pair<SensorID, SensorID>> layers, std::vector<Hit>& hits, boost::random::mt19937_64& rng)
  {
    const Physics physics = mSettings.physics;
    mSettings.physics.fluctuations = false;
    mSettings.physics.scattering = false;
    mSettings.physics.radiation = false;
    mSpanX2X0 = 0.;
    const bool reached = walk(start, geometry, layers, hits, rng);
    mSettings.physics = physics;
    if (!reached) {
      return false;
    }
    mSpanX2X0 = mTraversedX2X0;
    return walk(start, geometry, layers, hits, rng);
  }

  /// The x/X0 the last chain traversed.
  [[nodiscard]] double traversedX2X0() const { return mTraversedX2X0; }

  /// The signed distance of \a x from \a surface's plane along its normal.
  [[nodiscard]] static double height(const TrackingSurface& surface, const std::array<double, 3>& x)
  {
    return localOf(surface, x)[2];
  }

  /// \a x in \a surface's frame: loc0, loc1, height.
  [[nodiscard]] static std::array<double, 3> localOf(const TrackingSurface& surface, const std::array<double, 3>& x)
  {
    const std::array<double, 3> d{x[0] - static_cast<double>(surface.origin[0]), x[1] - static_cast<double>(surface.origin[1]), x[2] - static_cast<double>(surface.origin[2])};
    const auto dot = [&](const Scalar* axis) { return (static_cast<double>(axis[0]) * d[0]) + (static_cast<double>(axis[1]) * d[1]) + (static_cast<double>(axis[2]) * d[2]); };
    return {dot(surface.axis0), dot(surface.axis1), dot(surface.normal)};
  }

 private:
  /// One run of `chain`.
  template <DetectorLayout Det>
  bool walk(State start, const TrackingGeometry<Det>& geometry, std::span<const std::pair<SensorID, SensorID>> layers, std::vector<Hit>& hits, boost::random::mt19937_64& rng)
  {
    hits.clear();
    mVolume = -2;
    mTraversedX2X0 = 0.;
    State s = start;
    double path = 0.;
    for (const auto& [first, last] : layers) {
      bool crossed = false;
      while (!crossed) {
        if (path > mSettings.maxPath) {
          return false;
        }
        const double h = stepLength(s);
        // The first sensor of the layer whose plane the step's helix crosses
        // within its bounds.
        double hit = h;
        SensorID sensor = kInvalidSensorID;
        State end = s;
        helixStep(end, h, mParticle.charge, mSettings.bzKiloGauss);
        for (SensorID id = first; id < last; ++id) {
          const auto& surface = geometry.surface(id);
          const double before = height(surface, s.x);
          const double after = height(surface, end.x);
          if ((before < 0.) == (after < 0.)) {
            continue;
          }
          // Bisection on the helix for where the height changes sign.
          double low = 0.;
          double high = h;
          for (std::int32_t i = 0; i < 60; ++i) {
            const double mid = 0.5 * (low + high);
            State m = s;
            helixStep(m, mid, mParticle.charge, mSettings.bzKiloGauss);
            if ((height(surface, m.x) < 0.) == (before < 0.)) {
              low = mid;
            } else {
              high = mid;
            }
          }
          State at = s;
          helixStep(at, high, mParticle.charge, mSettings.bzKiloGauss);
          const auto local = localOf(surface, at.x);
          if (std::abs(local[0]) <= static_cast<double>(surface.bounds.halfX) && std::abs(local[1]) <= static_cast<double>(surface.bounds.halfY) && high < hit) {
            hit = high;
            sensor = id;
          }
        }
        if (!step(s, hit, rng)) {
          return false;
        }
        path += hit;
        if (sensor != kInvalidSensorID) {
          const auto local = localOf(geometry.surface(sensor), s.x);
          hits.push_back({.sensor = sensor, .loc0 = local[0], .loc1 = local[1], .state = s});
          crossed = true;
        }
      }
    }
    return true;
  }

  /// Entering \a volume (-1: vacuum) at \a s: its straight crossing from
  /// here, which bounds the steps in it.
  void enter(std::int32_t volume, const State& s)
  {
    mVolume = volume;
    mCrossing = 0.;
    if (volume < 0) {
      return;
    }
    const auto& v = mDetector->volumes[static_cast<std::uint32_t>(volume)];
    const auto u = s.direction();
    double length = 0.;
    mDetector->forEachPart(s.x, {s.x[0] + (1e3 * u[0]), s.x[1] + (1e3 * u[1]), s.x[2] + (1e3 * u[2])}, [&](const Volume& part, double from, double to) {
      if (&part == &v && from < 1e-9) {
        length = (to - from) * 1e3;
      }
    });
    if (!(length > 0.)) {
      // Entered at a grazing boundary: the step's own length stands in.
      length = mSettings.maxStep;
    }
    mCrossing = length;
  }

  /// Two independent angles of r.m.s. \a sigma across the direction.
  static void kick(State& s, double sigma, boost::random::mt19937_64& rng)
  {
    boost::random::normal_distribution<double> gauss;
    const double p = s.momentum();
    const auto t = s.direction();
    // Two unit vectors across t.
    std::array<double, 3> e1{};
    if (std::abs(t[2]) < 0.9) {
      const double n = std::hypot(t[0], t[1]);
      e1 = {-t[1] / n, t[0] / n, 0.};
    } else {
      const double n = std::hypot(t[1], t[2]);
      e1 = {0., -t[2] / n, t[1] / n};
    }
    const std::array<double, 3> e2{(t[1] * e1[2]) - (t[2] * e1[1]), (t[2] * e1[0]) - (t[0] * e1[2]), (t[0] * e1[1]) - (t[1] * e1[0])};
    const double a = sigma * gauss(rng);
    const double b = sigma * gauss(rng);
    std::array<double, 3> d{t[0] + (a * e1[0]) + (b * e2[0]), t[1] + (a * e1[1]) + (b * e2[1]), t[2] + (a * e1[2]) + (b * e2[2])};
    const double n = std::hypot(d[0], d[1], d[2]);
    for (std::uint32_t i = 0; i < 3; ++i) {
      s.p[i] = p * d[i] / n;
    }
  }

  const AnalyticDetector* mDetector;
  Particle mParticle;
  Settings mSettings;
  std::int32_t mVolume = -2;
  double mCrossing = 0.;
  double mSpanX2X0 = 0.;
  double mTraversedX2X0 = 0.;
};

/// The fit's parameters of the true state \a hit: loc0, loc1, phi, theta and
/// q/p with the particle's charge.
[[nodiscard]] inline std::array<double, 5> boundOf(const Hit& hit, double charge)
{
  const double p = hit.state.momentum();
  return {hit.loc0, hit.loc1, std::atan2(hit.state.p[1], hit.state.p[0]), std::acos(hit.state.p[2] / p), charge / p};
}

/// The measurement of \a hit, smeared by \a sigma in both coordinates.
[[nodiscard]] inline Measurement measurementOf(const Hit& hit, double sigma, std::uint32_t index, boost::random::mt19937_64& rng)
{
  boost::random::normal_distribution<double> gauss;
  Measurement m{};
  m.surface = hit.sensor;
  m.loc0 = static_cast<Scalar>(hit.loc0 + (sigma * gauss(rng)));
  m.loc1 = static_cast<Scalar>(hit.loc1 + (sigma * gauss(rng)));
  m.varLoc0 = static_cast<Scalar>(sigma * sigma);
  m.varLoc1 = static_cast<Scalar>(sigma * sigma);
  m.clusterIndex = index;
  return m;
}

} // namespace o2::gtrk::test::truth

#endif // GTRK_TEST_TRUTHTRANSPORT_H_

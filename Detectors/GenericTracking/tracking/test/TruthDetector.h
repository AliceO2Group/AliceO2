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

/// \file TruthDetector.h
/// \brief An analytic detector of material: annuli about the beam, each
///        between two radii and two z, of one medium (TruthPhysics.h).
///
/// The truth's material, and what the fit's link material is filled from
/// (`getMatBudget`, as a LUT answers it, integrated exactly along the
/// segment), so that the fit sees this detector through its own table and
/// the table's representation is part of what the tests hold.

#ifndef GTRK_TEST_TRUTHDETECTOR_H_
#define GTRK_TEST_TRUTHDETECTOR_H_

#include "TruthPhysics.h"

#include "DetectorsBase/MatCell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace o2::gtrk::test::truth
{

/// An annulus about the beam axis, rMin <= r <= rMax and zMin <= z <= zMax,
/// of one medium: a barrel shell or a disc alike.
struct Volume {
  double rMin = 0.;
  double rMax = 0.;
  double zMin = 0.;
  double zMax = 0.;
  Medium medium{};
};

/// The parameter interval [low, high] of the line origin + t u inside
/// \a v (empty if low >= high), u not necessarily of unit length.
[[nodiscard]] inline std::pair<double, double> insideOf(const Volume& v, const std::array<double, 3>& origin, const std::array<double, 3>& u)
{
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  double low = -kInfinity;
  double high = kInfinity;
  if (std::abs(u[2]) > 0.) {
    const double t0 = (v.zMin - origin[2]) / u[2];
    const double t1 = (v.zMax - origin[2]) / u[2];
    low = std::max(low, std::min(t0, t1));
    high = std::min(high, std::max(t0, t1));
  } else if (origin[2] < v.zMin || origin[2] > v.zMax) {
    return {1., 0.};
  }
  // r^2(t) = a t^2 + b t + c
  const double a = (u[0] * u[0]) + (u[1] * u[1]);
  const double b = 2. * ((origin[0] * u[0]) + (origin[1] * u[1]));
  const double c = (origin[0] * origin[0]) + (origin[1] * origin[1]);
  const auto within = [&](double radius) -> std::pair<double, double> {
    if (!(a > 0.)) {
      return c <= radius * radius ? std::pair{-kInfinity, kInfinity} : std::pair{1., 0.};
    }
    const double discriminant = (b * b) - (4. * a * (c - (radius * radius)));
    if (discriminant < 0.) {
      return {1., 0.};
    }
    const double root = std::sqrt(discriminant);
    return {(-b - root) / (2. * a), (-b + root) / (2. * a)};
  };
  const auto [outerLow, outerHigh] = within(v.rMax);
  low = std::max(low, outerLow);
  high = std::min(high, outerHigh);
  return {low, high};
}

/// The analytic detector.
struct AnalyticDetector {
  std::vector<Volume> volumes;

  /// The volume at \a point, or -1 in vacuum. Volumes do not overlap.
  [[nodiscard]] std::int32_t volumeAt(const std::array<double, 3>& point) const
  {
    const double r = std::hypot(point[0], point[1]);
    for (std::uint32_t i = 0; i < volumes.size(); ++i) {
      const auto& v = volumes[i];
      if (r >= v.rMin && r <= v.rMax && point[2] >= v.zMin && point[2] <= v.zMax) {
        return static_cast<std::int32_t>(i);
      }
    }
    return -1;
  }

  /// The intervals of the segment from \a a to \a b (parameters in [0, 1])
  /// inside volume \a v.
  template <typename Visit>
  void forEachPart(const std::array<double, 3>& a, const std::array<double, 3>& b, const Visit& visit) const
  {
    const std::array<double, 3> u{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    for (const auto& v : volumes) {
      const auto [low, high] = insideOf(v, a, u);
      const double from = std::max(low, 0.);
      const double to = std::min(high, 1.);
      if (!(to > from)) {
        continue;
      }
      // Less the part inside rMin.
      Volume hole = v;
      hole.rMax = v.rMin;
      const auto [holeLow, holeHigh] = v.rMin > 0. ? insideOf(hole, a, u) : std::pair{1., 0.};
      if (holeHigh > holeLow) {
        if (std::min(to, holeLow) > from) {
          visit(v, from, std::min(to, holeLow));
        }
        if (to > std::max(from, holeHigh)) {
          visit(v, std::max(from, holeHigh), to);
        }
      } else {
        visit(v, from, to);
      }
    }
  }

  /// As a LUT's getMatBudget: on the segment between the two points, its
  /// length, its mean density and its x/X0, integrated exactly.
  [[nodiscard]] o2::base::MatBudget getMatBudget(float x0, float y0, float z0, float x1, float y1, float z1) const
  {
    const std::array<double, 3> a{x0, y0, z0};
    const std::array<double, 3> b{x1, y1, z1};
    const double length = std::hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    double xRho = 0.;
    double x2X0 = 0.;
    forEachPart(a, b, [&](const Volume& v, double from, double to) {
      const double l = (to - from) * length;
      xRho += v.medium.density * l;
      x2X0 += l / v.medium.radiationLengthCm();
    });
    o2::base::MatBudget budget;
    budget.length = static_cast<float>(length);
    budget.meanRho = length > 0. ? static_cast<float>(xRho / length) : 0.F;
    budget.meanX2X0 = static_cast<float>(x2X0);
    return budget;
  }

  /// Below this a boundary counts as the one a step has just reached [cm].
  static constexpr double kMinDistance = 1e-7;

  /// The distance along the unit direction \a u from \a point to the first
  /// boundary of any volume ahead, beyond `kMinDistance` (infinite if none).
  [[nodiscard]] double distanceToBoundary(const std::array<double, 3>& point, const std::array<double, 3>& u) const
  {
    double best = std::numeric_limits<double>::infinity();
    const auto take = [&](double t) {
      if (t > kMinDistance && t < best) {
        best = t;
      }
    };
    const double a = (u[0] * u[0]) + (u[1] * u[1]);
    const double b = 2. * ((point[0] * u[0]) + (point[1] * u[1]));
    const double c = (point[0] * point[0]) + (point[1] * point[1]);
    for (const auto& v : volumes) {
      if (std::abs(u[2]) > 0.) {
        take((v.zMin - point[2]) / u[2]);
        take((v.zMax - point[2]) / u[2]);
      }
      if (a > 0.) {
        for (const double radius : {v.rMin, v.rMax}) {
          const double discriminant = (b * b) - (4. * a * (c - (radius * radius)));
          if (discriminant >= 0.) {
            const double root = std::sqrt(discriminant);
            take((-b - root) / (2. * a));
            take((-b + root) / (2. * a));
          }
        }
      }
    }
    return best;
  }
};

} // namespace o2::gtrk::test::truth

#endif // GTRK_TEST_TRUTHDETECTOR_H_

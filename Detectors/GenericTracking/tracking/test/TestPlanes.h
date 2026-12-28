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

/// \file TestPlanes.h
/// \brief Sensor planes built by hand, so that a propagation test does not
///        depend on a layout's numbers, each too large to miss.

#ifndef GTRK_TEST_TESTPLANES_H_
#define GTRK_TEST_TESTPLANES_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include <cmath>
#include <cstdint>

namespace o2::gtrk
{

inline constexpr SurfaceBounds kUnboundedPlane{.halfX = 1e6F, .halfY = 1e6F};

/// The plane through (\a x, \a y, \a z) in the frame of a barrel layer at
/// azimuth \a phi (radialPlane), or with \a disc of a disc there (discPlane).
inline TrackingSurface planeAt(double x, double y, double z, double phi, bool disc, SensorID id)
{
  const Scalar origin[3]{static_cast<Scalar>(x), static_cast<Scalar>(y), static_cast<Scalar>(z)};
  const auto sinPhi = static_cast<Scalar>(std::sin(phi));
  const auto cosPhi = static_cast<Scalar>(std::cos(phi));
  TrackingSurface s = disc ? discPlane(origin, sinPhi, cosPhi) : radialPlane(origin, sinPhi, cosPhi);
  s.bounds = kUnboundedPlane;
  s.id = id;
  return s;
}

/// The barrel plane that crosses the x axis at \a x, facing along it.
inline TrackingSurface barrelPlane(double x, SensorID id) { return planeAt(x, 0., 0., 0., false, id); }

/// The disc about the beam at \a z.
inline TrackingSurface discAt(double z, SensorID id) { return planeAt(0., 0., z, 0., true, id); }

/// A plane through \a origin with unit normal \a normal (any orientation) and
/// orthonormal in-plane axes, as an aligned sensor's.
inline TrackingSurface tiltedPlane(const double origin[3], const double normal[3], SensorID id)
{
  TrackingSurface s;
  const double norm = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
  const double n[3] = {normal[0] / norm, normal[1] / norm, normal[2] / norm};
  // axis1 along the beam projected into the plane where the plane allows it
  // (a barrel plane), else along x (a disc)
  const double hint[3] = {std::abs(n[2]) > 0.5 ? 1. : 0., 0., std::abs(n[2]) > 0.5 ? 0. : 1.};
  const double along = hint[0] * n[0] + hint[1] * n[1] + hint[2] * n[2];
  double a1[3] = {hint[0] - along * n[0], hint[1] - along * n[1], hint[2] - along * n[2]};
  const double a1n = std::sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]);
  for (double& c : a1) {
    c /= a1n;
  }
  const double a0[3] = {a1[1] * n[2] - a1[2] * n[1], a1[2] * n[0] - a1[0] * n[2], a1[0] * n[1] - a1[1] * n[0]};
  for (std::int32_t i = 0; i < 3; ++i) {
    s.origin[i] = static_cast<Scalar>(origin[i]);
    s.axis0[i] = static_cast<Scalar>(a0[i]);
    s.axis1[i] = static_cast<Scalar>(a1[i]);
    s.normal[i] = static_cast<Scalar>(n[i]);
  }
  s.bounds = kUnboundedPlane;
  s.id = id;
  return s;
}

} // namespace o2::gtrk

#endif // GTRK_TEST_TESTPLANES_H_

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

#include "GenericTracking/Alice/Placement.h"

#include <cmath>
#include <cstdint>

namespace o2::gtrk::alice
{

namespace
{

/// The rotation and translation of one L2G matrix.
struct Matrix {
  double m[3][3];
  double t[3];
};

Matrix componentsOf(const o2::math_utils::Transform3D& l2g)
{
  Matrix matrix{};
  auto& m = matrix.m;
  auto& t = matrix.t;
  l2g.GetComponents(m[0][0], m[0][1], m[0][2], t[0], m[1][0], m[1][1], m[1][2], t[1], m[2][0], m[2][1], m[2][2], t[2]);
  return matrix;
}

} // namespace

Sensor flatSensor(const o2::math_utils::Transform3D& l2g, std::int32_t layer, double activeCentreX)
{
  const auto [m, t] = componentsOf(l2g);
  Sensor sensor{};
  for (std::int32_t i = 0; i < 3; ++i) {
    // Row-major local -> global, so column j is the global direction of our
    // local axis j.
    sensor.rot[(3 * i) + 0] = m[i][0];
    sensor.rot[(3 * i) + 1] = m[i][2];
    sensor.rot[(3 * i) + 2] = -m[i][1];
    sensor.trans[i] = t[i] + (activeCentreX * m[i][0]);
  }
  sensor.layer = static_cast<LayerID>(layer);
  return sensor;
}

Sensor curvedSensor(const o2::math_utils::Transform3D& l2g, std::int32_t layer, double arcMiddleAngle)
{
  const auto [m, t] = componentsOf(l2g);
  double x[3];
  double z[3];
  for (std::int32_t i = 0; i < 3; ++i) {
    x[i] = (std::cos(arcMiddleAngle) * m[i][0]) + (std::sin(arcMiddleAngle) * m[i][1]);
    z[i] = m[i][2];
  }
  const double y[3] = {(z[1] * x[2]) - (z[2] * x[1]), (z[2] * x[0]) - (z[0] * x[2]), (z[0] * x[1]) - (z[1] * x[0])};
  Sensor sensor{};
  for (std::int32_t i = 0; i < 3; ++i) {
    sensor.rot[(3 * i) + 0] = x[i];
    sensor.rot[(3 * i) + 1] = y[i];
    sensor.rot[(3 * i) + 2] = z[i];
    sensor.trans[i] = t[i];
  }
  sensor.layer = static_cast<LayerID>(layer);
  return sensor;
}

} // namespace o2::gtrk::alice

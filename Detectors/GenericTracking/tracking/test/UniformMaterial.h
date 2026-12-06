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

/// \file UniformMaterial.h
/// \brief The same material everywhere: the tests' material model.
///
/// The fixture the Jacobian and the covariance transport are validated
/// against: finite differences and a Monte Carlo perturbation both need a
/// budget that can be computed by hand, which a binary LUT cannot give.

#ifndef GTRK_TEST_UNIFORMMATERIAL_H_
#define GTRK_TEST_UNIFORMMATERIAL_H_

#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/LinkMaterial.h"

#include "DetectorsBase/MatCell.h"
#include "GPUCommonMath.h"

namespace o2::gtrk
{

struct UniformMaterial {
  Scalar x2X0PerCm = 0.F; ///< radiation lengths per cm
  Scalar rho = 0.F;       ///< density [g/cm^3]

  /// GPUdi like MatLayerCylSet::getMatBudget, whose interface this mirrors:
  /// MatBudget's constructor is device-only in a GPU translation unit.
  [[nodiscard]] GPUdi() o2::base::MatBudget getMatBudget(float x0, float y0, float z0, float x1, float y1, float z1) const
  {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float dz = z1 - z0;
    const float len = sqrtOf(dx * dx + dy * dy + dz * dz);
    o2::base::MatBudget budget;
    budget.meanX2X0 = x2X0PerCm * len;
    budget.meanRho = rho;
    budget.length = len;
    return budget;
  }

  /// As MatLayerCylSet::getMatMoment: on uniform material the integral of
  /// t^2 dx/X0 is a third of the x/X0.
  [[nodiscard]] GPUdi() o2::base::MatMoment getMatMoment(float x0, float y0, float z0, float x1, float y1, float z1) const
  {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float dz = z1 - z0;
    const float x = x2X0PerCm * sqrtOf(dx * dx + dy * dy + dz * dz);
    return {.x2X0 = x, .x2X0T2 = x / 3.F};
  }

  /// As LinkMaterial::segment: the segment's material spread evenly along it.
  [[nodiscard]] GPUhdi() LinkStep segment(LayerID /*aLayer*/, const Scalar a[3], LayerID /*bLayer*/, const Scalar b[3]) const
  {
    const Scalar dx = b[0] - a[0];
    const Scalar dy = b[1] - a[1];
    const Scalar dz = b[2] - a[2];
    const Scalar len = hypotOf(dx, dy, dz);
    LinkStep step;
    step.before = x2X0PerCm * len;
    step.lever = 0.5F;
    step.spread = 1.F / 12.F;
    step.xRho = rho * len;
    step.gapFirstHalf = 0.5F * step.before;
    step.found = true;
    return step;
  }
};

} // namespace o2::gtrk

#endif // GTRK_TEST_UNIFORMMATERIAL_H_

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

/// \file BeamLine.h
/// \brief The beam line: where the collisions lie and how they spread, as
///        the conditions give it (the workflow's BeamLine.h reads it from
///        the run's MeanVertex).

#ifndef GTRK_TRACKING_BEAMLINE_H_
#define GTRK_TRACKING_BEAMLINE_H_

#include "CommonConstants/PhysicsConstants.h"

namespace o2::gtrk
{

/// The beam line's position and the luminous region's widths about it [cm];
/// by default the nominal axis, as the MC's Diamond places the beam.
struct BeamLine {
  double x = 0.;         ///< [cm]
  double y = 0.;         ///< [cm]
  double z = 0.;         ///< [cm]
  double sigmaX = 0.002; ///< [cm]
  double sigmaY = 0.002; ///< [cm]
  double sigmaZ = 6.;    ///< [cm]

  bool operator==(const BeamLine&) const = default;
};

/// The spread of the collision times about their nominal bunch crossing
/// [ps]: the luminous length over c, for beams that collide head on.
[[nodiscard]] inline double collisionTimeSigmaPS(const BeamLine& beam)
{
  return beam.sigmaZ / static_cast<double>(o2::constants::physics::LightSpeedCm2PS);
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_BEAMLINE_H_

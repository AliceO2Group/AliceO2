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

/// \file BoundTrackState.h
/// \brief Five parameters and their covariance, bound to one sensor plane.
///
/// This is data and nothing else.  It has no opinion about how it moves; that
/// belongs to the propagator, a separate type.  Free functions propagate and update it; its
/// members are accessors, so the record can be copied into device memory.

#ifndef GTRK_TRACKING_BOUNDTRACKSTATE_H_
#define GTRK_TRACKING_BOUNDTRACKSTATE_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Tracking/Definitions.h"

namespace o2::gtrk
{

/// The five geometric parameters of a track on a sensor plane, without their
/// covariance: what propagation and the parameters' half of an update read
/// and write, and what a search carries where the covariance travels as its
/// factors (CovarianceFactors, MathUtils.h; the follow).
///
/// The plane is the sensor `surface` names; on a curved sensor it is the
/// sensor's tangent plane at the sensor-local angle `surfacePhi`
/// (TrackingGeometry::planeOf). That angle
/// names the frame, it is not a parameter: an update leaves it alone, and it
/// has no covariance. On a flat sensor it is 0.
struct BoundParameters {
  Scalar par[kNBoundParams]{};         ///< loc0, loc1, phi, theta, q/p
  SensorID surface = kInvalidSensorID; ///< the sensor these parameters are bound to
  Scalar surfacePhi = 0.F;             ///< a curved sensor's tangent plane: its angle in the sensor [rad]

  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar loc0() const { return par[kLoc0]; }
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar loc1() const { return par[kLoc1]; }
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar phi() const { return par[kPhi]; }
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar theta() const { return par[kTheta]; }
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar qOverP() const { return par[kQOverP]; }
};

/// A track state on a sensor plane: its parameters (BoundParameters) and
/// their covariance. A track's time is its rows' box, kept beside it.
struct BoundTrackState : BoundParameters {
  Scalar cov[kBoundCovSize]{}; ///< packed lower triangle; see covIndex()

  /// Covariance element (i, j).  Symmetric, so the caller never has to order
  /// the indices.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar covAt(std::uint32_t i, std::uint32_t j) const { return cov[covIndex(i, j)]; }
  GPUhdi() GPUAlwaysInline() Scalar& covAt(std::uint32_t i, std::uint32_t j) { return cov[covIndex(i, j)]; }

  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar variance(std::uint32_t i) const { return cov[varIndex(i)]; }
  GPUhdi() GPUAlwaysInline() Scalar& variance(std::uint32_t i) { return cov[varIndex(i)]; }
};

// Its bytes are its value: a record copies and compares it as bytes
// (Study/StageComparison.h).
static_assert(sizeof(BoundTrackState) == (sizeof(Scalar) * (kNBoundParams + kBoundCovSize + 1)) + sizeof(SensorID), "a state has no padding");

} // namespace o2::gtrk

#endif // GTRK_TRACKING_BOUNDTRACKSTATE_H_

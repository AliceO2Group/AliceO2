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

/// \file BeamConstraint.h
/// \brief The beam line as a measurement of a state inside the tracker.
///
/// A road on the outer layers measures the curvature over a short lever arm;
/// the beam line, for a primary, adds the longest one. The beam point is
/// taken as a measurement of the state on the road's innermost surface, of
/// one coordinate: the transverse distance of closest approach, d0. Its
/// prediction is the state carried to the plane through the beam line normal
/// to the track's direction there (loc0 along the transverse normal: d0;
/// loc1 along the beam: z0), and its variance is the beam's width squared
/// plus the scattering between: a kink theta_k at distance s_k from the beam
/// moves the d0 the state predicts by theta_k s_k, so the sum
/// `sum_k theta_k^2 s_k^2` over the material between the beam and the
/// measurement, from the material LUT (`beamScattering`), at the track's own
/// momentum. The update is the
/// Kalman update of that one coordinate, made on the surface: the scattering
/// between is in the measurement's variance, not in the state's.
///
/// z0 is left out: the beam spot's length, centimetres, constrains nothing
/// the road does not.

#ifndef GTRK_TRACKING_BEAMCONSTRAINT_H_
#define GTRK_TRACKING_BEAMCONSTRAINT_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/CovarianceTransport.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/MeasurementUpdate.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "GPUCommonMath.h"
#include "MathUtils/detail/trigonometric.h"

namespace o2::gtrk
{

/// What the beam-line update gave: whether it could be made, and its chi2,
/// one degree of freedom.
struct BeamLineUpdate {
  bool ok = false;
  Scalar chi2 = 0.F;
  Scalar residual = 0.F;   ///< the beam's d0 less the prediction's [cm]
  Scalar variance = 0.F;   ///< the residual's [cm^2]
  Scalar scattering = 0.F; ///< of which the scattering between [cm^2]
};

/// The direction [rad] at transverse closest approach to a line along the
/// beam of a helix of transverse \a curvature at (\a dx, \a dy) from that
/// line with direction \a phi.
///
/// With r the position from that line, A = r.dot(direction) and
/// B = r.dot(leftNormal), closest approach obeys
///
///   kappa A cos(psi) + (1 + kappa B) sin(psi) = 0,
///
/// solved for the turn psi; at zero curvature it is 0.
/// In the type of its arguments: the tracking's float (`perigeePhi`), the decay
/// fit's double.
template <typename T>
[[nodiscard]] GPUhdi() T perigeeAzimuth(T dx, T dy, T phi, T curvature)
{
  auto sinPhi = T{0};
  auto cosPhi = T{0};
  sincosOf(phi, sinPhi, cosPhi);
  const T along = dx * cosPhi + dy * sinPhi;
  const T across = -dx * sinPhi + dy * cosPhi;
  const T numerator = -curvature * along;
  const T denominator = T{1} + curvature * across;
  const T turn = atan2Of(numerator, denominator);
  T phi0 = phi + turn;
  math_utils::detail::bringToPMPi<T>(phi0);
  return phi0;
}

/// The direction [rad] of a bound state's helix at its transverse closest
/// approach to the line along the beam through (\a x, \a y), by default
/// the z axis, without a virtual beam-line surface (`perigeeAzimuth`).
template <typename Prop>
[[nodiscard]] GPUdi() Scalar perigeePhi(const Prop& prop, const BoundTrackState& state, const TrackingSurface& surface, Scalar x = 0.F, Scalar y = 0.F)
{
  // In float: the azimuth orients the perigee plane only, and the plane's d0
  // moves at second order in its error.
  Scalar position[3]{};
  surfaceToGlobal(surface, state.loc0(), state.loc1(), position);
  position[0] -= x;
  position[1] -= y;
  const Scalar curvature = pointPropagator(prop, surface, state).curvature(state.qOverP(), sinOf(state.theta()));
  return perigeeAzimuth(position[0], position[1], state.phi(), curvature);
}

/// The plane through the beam line at (\a x, \a y) normal to the transverse
/// direction \a phi: loc0 the signed transverse distance along
/// (-sin phi, cos phi), at closest approach the track's d0, loc1 z. It is no
/// sensor: its
/// bounds are empty, and the update takes the propagation's out-of-bounds
/// status as a crossing.
GPUhdi() GPUAlwaysInline() TrackingSurface beamLinePlane(Scalar x, Scalar y, Scalar phi)
{
  Scalar sinPhi = 0.F;
  Scalar cosPhi = 0.F;
  sincosOf(phi, sinPhi, cosPhi);
  const Scalar origin[3] = {x, y, 0.F};
  return radialPlane(origin, sinPhi, cosPhi);
}

/// The perigee plane about (\a x, \a y) of \a state on \a surface: through
/// the point along the beam, normal to the direction at closest approach to
/// it (`beamLinePlane`, `perigeePhi`).
[[nodiscard]] GPUdi() TrackingSurface perigeePlaneOf(const Propagator& prop, const BoundTrackState& state, const TrackingSurface& surface, Scalar x, Scalar y)
{
  return beamLinePlane(x, y, perigeePhi(prop, state, surface, x, y));
}

/// The variance [cm^2] of the d0 a state on \a innermost's measurement
/// predicts, from the scattering on the straight segment from the beam point
/// (\a beamX, \a beamY, \a z0) to \a innermost (as the pair cuts read it,
/// about the corrected beam line, \a beamX and \a beamY added back): Highland's
/// formula for the segment's whole x/X0 at the track's \a momentum, \a mass and \a absCharge,
/// the variance shared by its parts in proportion to their x/X0, each kink at
/// its transverse distance from the beam point, t R at the fraction t of the
/// way (\a material's segment to the innermost layer \a layer,
/// LinkMaterial::segment, and `momentOf`): theta0^2 R^2 (int t^2 dx) / X,
/// over sin^2(theta) for the displacement across the track.
template <DetectorLayout Det>
GPUdi() Scalar beamScattering(const LinkMaterial<Det>& material, LayerID layer, Scalar beamX, Scalar beamY, Scalar z0, const PairPoint& innermost, Scalar momentum, Scalar mass, Scalar absCharge, Scalar sinTheta)
{
  const Scalar beam[3] = {beamX, beamY, z0};
  const Scalar point[3] = {innermost.x + beamX, innermost.y + beamY, innermost.z};
  const auto moment = momentOf(material.segment(kInvalidLayerID, beam, layer, point));
  if (!(moment.x2X0 > 0.F) || !(sinTheta * sinTheta > 0.F)) {
    return 0.F;
  }
  const Scalar theta0 = highlandTheta0(moment.x2X0, moment.x2X0, momentum, mass, absCharge);
  return theta0 * theta0 * innermost.r * innermost.r * moment.x2X0T2 / (moment.x2X0 * sinTheta * sinTheta);
}

/// \a state on \a surface carried onto its perigee plane about the beam line
/// at (\a beamX, \a beamY) (`perigeePlaneOf`), against the momentum: the
/// state there, the Jacobian of the carry, and the scattering between of the
/// measurement \a innermost (`beamScattering`); not ok where the propagation
/// fails. The beam-line update's prediction (`predictBeamLine`) and the
/// looper tag's perigee (`looper::perigeeOf`).
struct BeamLineCarry {
  bool ok = false;
  BoundParameters predicted;
  SolenoidJacobian jacobian;
  Scalar scattering = 0.F; ///< [cm^2]
};

template <DetectorLayout Det>
GPUdi() BeamLineCarry carryToBeamLine(const Propagator& prop, const LinkMaterial<Det>& material, Scalar beamX, Scalar beamY, const TrackingSurface& surface, const PairPoint& innermost, const BoundTrackState& state)
{
  BeamLineCarry carry;
  const auto plane = perigeePlaneOf(prop, state, surface, beamX, beamY);
  // A float solve: the prediction tests a road (`clearsBeamLine`), starts the
  // follow inward (`FollowStage::inwardStart`) and tells loopers from
  // primaries (LooperTag.h); the refit fits the rows again without it. d0
  // and z0 land to microns over the tracker's lengths.
  const auto status = jacobianAnalytic<Scalar, Scalar>(prop, state, surface, plane, PropagationDirection::kBackward, carry.jacobian, &carry.predicted);
  if (status != PropagationStatus::kOk && status != PropagationStatus::kOutOfBounds) {
    return carry;
  }
  carry.ok = true;
  carry.scattering = beamScattering(material, surface.layer, beamX, beamY, carry.predicted.loc1(), innermost, prop.momentum(state.qOverP()), prop.massGeV, prop.absCharge, sinOf(state.theta()));
  return carry;
}

/// What the beam-line update predicts of a state: the d0 at the beam line,
/// its derivatives with respect to the state's parameters, and the scattering
/// between (`beamScattering`), which a kink allowance's second update scales.
struct BeamLinePrediction {
  bool ok = false;
  Scalar d0 = 0.F;
  Scalar derivatives[kNBoundParams]{};
  Scalar scattering = 0.F; ///< [cm^2]
};

/// The prediction for \a state on \a surface, whose measurement is
/// \a innermost (as the pair cut reads it), on the iteration's beam line
/// (`carryToBeamLine`): not ok if the propagation to the beam line's plane
/// fails.
template <DetectorLayout Det>
GPUdi() BeamLinePrediction predictBeamLine(const Propagator& prop, const IterationParameters<Det>& parameters, const TrackingSurface& surface, const PairPoint& innermost, const BoundTrackState& state)
{
  BeamLinePrediction prediction;
  const auto carry = carryToBeamLine(prop, *parameters.material, parameters.beamX, parameters.beamY, surface, innermost, state);
  if (!carry.ok) {
    return prediction;
  }
  prediction.ok = true;
  prediction.d0 = carry.predicted.loc0();
  for (std::int32_t i = 0; i < kNBoundParams; ++i) {
    prediction.derivatives[i] = carry.jacobian.loc0[i];
  }
  prediction.scattering = carry.scattering;
  return prediction;
}

/// \a state updated with the iteration's beam line as \a prediction, made
/// for it, has it; \a scatteringScale multiplies the scattering term: 1 but
/// for the kink allowance. The state is left as it was if the update cannot
/// be made: the prediction failed, or the residual's variance is not
/// positive.
template <DetectorLayout Det>
GPUdi() BeamLineUpdate updateWithBeamLine(const IterationParameters<Det>& parameters, const BeamLinePrediction& prediction, BoundTrackState& state, Scalar scatteringScale = 1.F)
{
  BeamLineUpdate result;
  if (!prediction.ok) {
    return result;
  }
  const Scalar scattering = scatteringScale * prediction.scattering;

  // H is the Jacobian's loc0 row, V the beam's and the scattering's variance.
  // The update is Bierman's on the covariance's factors, as the measurement
  // updates are (`updateWithMeasurement`): the small posterior variances come
  // from multiplication and division, never from subtracting C H^T H C / s
  // from entries that span orders of magnitude, which is what lets it run in
  // float.
  auto factors = factorCovariance(state.cov);
  Scalar gain[kNBoundParams]{};
  const Scalar variance = detail::updateUD(factors.upper, factors.diagonal, prediction.derivatives, parameters.beamVarTransverse + scattering, gain);
  if (!(variance > 0.F)) {
    return result;
  }
  const Scalar residual = -prediction.d0;
  for (std::int32_t i = 0; i < kNBoundParams; ++i) {
    state.par[i] += gain[i] * residual;
  }
  covarianceFromFactors(factors, state.cov);
  result.ok = true;
  result.chi2 = residual * residual / variance;
  result.residual = residual;
  result.variance = variance;
  result.scattering = scattering;
  return result;
}

/// \a state, on \a surface, updated with the iteration's beam line: the
/// prediction (`predictBeamLine`) and the update with it.
template <DetectorLayout Det>
GPUdi() BeamLineUpdate updateWithBeamLine(const Propagator& prop, const IterationParameters<Det>& parameters, const TrackingSurface& surface, const PairPoint& innermost, BoundTrackState& state)
{
  return updateWithBeamLine(parameters, predictBeamLine(prop, parameters, surface, innermost, state), state);
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_BEAMCONSTRAINT_H_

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

/// \file CandidateWindow.h
/// \brief A state's crossing of a layer and the window about it, and a
///        candidate row reached from the state: the crossing prediction
///        (`predictLayerCrossing`), the window (`openWindow`,
///        `predictedWindow`) and the candidate's transport and update
///        (`transportCandidate`, `updateCandidate`). The follow
///        (Follow.h) searches with them, and so do the passes that reach a
///        layer from a track's end (TrackJoin.h, InactiveRows.h,
///        InactiveMatch.h, OverlapPartners.h).

#ifndef GTRK_TRACKING_CANDIDATEWINDOW_H_
#define GTRK_TRACKING_CANDIDATEWINDOW_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/CovarianceTransport.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/MeasurementGrid.h"
#include "GenericTracking/Tracking/MeasurementUpdate.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "CommonConstants/MathConstants.h"
#include "GPUCommonMath.h"

#include <cstdint>

namespace o2::gtrk
{

/// A track's intersection with a layer's nominal cylinder or disc plane, in
/// the two coordinates the measurement grid indexes. The search is wider
/// than the difference between that nominal surface and an individual sensor;
/// the candidate is propagated to its actual sensor before it is chosen.
struct LayerCrossingPrediction {
  Scalar phi = 0.F;
  Scalar second = 0.F;
  PropagationStatus status = PropagationStatus::kNotFinite;
};

namespace follow
{

template <typename T>
GPUhdi() GPUAlwaysInline() T directedTurn(T turn, T curvature, PropagationDirection direction)
{
  const auto wanted = static_cast<T>(static_cast<std::int32_t>(direction));
  if ((turn / curvature) * wanted < T{0}) {
    turn += wanted * (curvature > T{0} ? kTwoPi<T> : -kTwoPi<T>);
  }
  return turn;
}

/// Whether a crossing \a turn radians along the helix is past half a turn.
/// Such a crossing is a looper coming round again -- a track at eta ~ 0 reaches
/// a forward disc after about ten turns -- and not the next layer of the same
/// arc; its transported covariance is also past what float can factorise.
template <typename T>
GPUhdi() GPUAlwaysInline() bool beyondHalfTurn(T turn)
{
  return o2::gpu::CAMath::Abs(turn) > kPi<T>;
}

template <typename T>
GPUhdi() GPUAlwaysInline() bool nearerPath(T candidate, T chosen)
{
  return exactlyEqual(chosen, T{0}) || o2::gpu::CAMath::Abs(candidate) < o2::gpu::CAMath::Abs(chosen);
}

} // namespace follow

/// What every layer crossing of one state needs, taken once for the
/// state, in float: the crossing only names the layer's sensors to search
/// and orders the targets; the window and the candidates' states come from
/// the plane solve (`predictedWindow`, `visitInline`). Per state: its global position, its direction's sines and cosines, its
/// curvature and, on a helix, the circle it turns on. \a status is not kOk
/// where the state runs along the beam axis.
struct LayerCrossingStart {
  Scalar position[3]{};
  Scalar start[3]{};
  Scalar sinPhi = 0.F;
  Scalar cosPhi = 0.F;
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  Scalar curvature = 0.F;
  Scalar minAbsCosIncidence = 0.F;
  // The helix's circle in the transverse plane, where |curvature| >= 1e-12.
  Scalar inverse = 0.F;
  Scalar centreX = 0.F;
  Scalar centreY = 0.F;
  Scalar centreDistance = 0.F;
  Scalar circleRadius = 0.F;
  PropagationStatus status = PropagationStatus::kNotFinite;
};

/// \a state's `LayerCrossingStart`, \a from its surface.
template <typename Prop>
[[nodiscard]] GPUhdi() GPUAlwaysInline() LayerCrossingStart layerCrossingStart(const Prop& prop, const TrackingSurface& from, const BoundParameters& state)
{
  using Math = o2::gpu::CAMath;
  LayerCrossingStart s;
  const auto& propagator = pointPropagator(prop, from, state);
  surfaceToGlobal(from, state.loc0(), state.loc1(), s.position);
  for (std::int32_t i = 0; i < 3; ++i) {
    s.start[i] = s.position[i];
  }
  sincosOf(state.phi(), s.sinPhi, s.cosPhi);
  sincosOf(state.theta(), s.sinTheta, s.cosTheta);
  if (Math::Abs(s.sinTheta) < 1.e-9F) {
    return s;
  }
  s.curvature = propagator.curvature(state.qOverP(), s.sinTheta);
  s.minAbsCosIncidence = static_cast<Scalar>(propagator.minAbsCosIncidence);
  if (!(Math::Abs(s.curvature) < 1.e-12F)) {
    s.inverse = 1.F / s.curvature;
    s.centreX = s.start[0] - (s.sinPhi * s.inverse);
    s.centreY = s.start[1] + (s.cosPhi * s.inverse);
    s.centreDistance = sqrtOf((s.centreX * s.centreX) + (s.centreY * s.centreY));
    s.circleRadius = Math::Abs(s.inverse);
  }
  s.status = PropagationStatus::kOk;
  return s;
}

/// Predict where the state of \a s crosses \a layer, without choosing a
/// sensor. The nominal radius or z is copied into IterationParameters on the
/// host, so the runtime-indexed path reads no detector constexpr table on a
/// device.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() LayerCrossingPrediction predictLayerCrossing(const IterationParameters<Det>& parameters, const LayerCrossingStart& s, LayerID layer, PropagationDirection direction)
{
  using Math = o2::gpu::CAMath;
  LayerCrossingPrediction result;
  if (s.status != PropagationStatus::kOk) {
    result.status = s.status;
    return result;
  }
  const Scalar* start = s.start;
  const Scalar sinPhi = s.sinPhi;
  const Scalar cosPhi = s.cosPhi;
  const Scalar sinTheta = s.sinTheta;
  const Scalar cosTheta = s.cosTheta;
  const Scalar curvature = s.curvature;
  const auto directionValue = static_cast<Scalar>(static_cast<std::int32_t>(direction));
  Scalar path = 0.F;
  Scalar x = start[0];
  Scalar y = start[1];
  Scalar z = start[2];

  if (!Detector<Det>::isBarrelLayer(layer)) {
    if (Math::Abs(cosTheta) < s.minAbsCosIncidence) {
      result.status = PropagationStatus::kGrazing;
      return result;
    }
    path = (static_cast<Scalar>(parameters.layerSpans[layer].position) - start[2]) / cosTheta;
    if (path * directionValue < 0.F) {
      result.status = PropagationStatus::kWrongDirection;
      return result;
    }
    const Scalar turn = curvature * path * sinTheta;
    if (follow::beyondHalfTurn(turn)) {
      result.status = PropagationStatus::kTooManyTurns;
      return result;
    }
    const Scalar transverse = path * sinTheta;
    Scalar sincTurn = 0.F;
    Scalar versineTurn = 0.F;
    sincVersine(turn, sincTurn, versineTurn);
    x += transverse * ((cosPhi * sincTurn) - (sinPhi * versineTurn));
    y += transverse * ((sinPhi * sincTurn) + (cosPhi * versineTurn));
    z = static_cast<Scalar>(parameters.layerSpans[layer].position);
  } else {
    const auto radius = static_cast<Scalar>(parameters.layerSpans[layer].position);
    const Scalar dot = (start[0] * cosPhi) + (start[1] * sinPhi);
    const Scalar radial = (start[0] * start[0]) + (start[1] * start[1]) - (radius * radius);
    if (Math::Abs(curvature) < 1.e-12F) {
      const Scalar discriminant = (dot * dot) - radial;
      if (discriminant < 0.F) {
        result.status = PropagationStatus::kNoIntersection;
        return result;
      }
      const auto root = sqrtOf(discriminant);
      const Scalar first = -dot - root;
      const Scalar second = -dot + root;
      Scalar transverse = 0.F;
      if (first * directionValue >= 0.F) {
        transverse = first;
      }
      if (second * directionValue >= 0.F && follow::nearerPath(second, transverse)) {
        transverse = second;
      }
      if (exactlyEqual(transverse, Scalar{0})) {
        result.status = PropagationStatus::kWrongDirection;
        return result;
      }
      path = transverse / sinTheta;
      x += transverse * cosPhi;
      y += transverse * sinPhi;
      z += path * cosTheta;
    } else {
      const Scalar centreX = s.centreX;
      const Scalar centreY = s.centreY;
      const Scalar centreDistance = s.centreDistance;
      const Scalar circleRadius = s.circleRadius;
      if (centreDistance > radius + circleRadius || centreDistance < Math::Abs(radius - circleRadius) || !(centreDistance > 0.F)) {
        result.status = PropagationStatus::kNoIntersection;
        return result;
      }
      const Scalar along = ((radius * radius) - (circleRadius * circleRadius) + (centreDistance * centreDistance)) / (2.F * centreDistance);
      const Scalar heightSquared = (radius * radius) - (along * along);
      if (heightSquared < 0.F) {
        result.status = PropagationStatus::kNoIntersection;
        return result;
      }
      const auto height = sqrtOf(heightSquared);
      const Scalar unitX = centreX / centreDistance;
      const Scalar unitY = centreY / centreDistance;
      Scalar chosenPath = 0.F;
      Scalar chosenX = 0.F;
      Scalar chosenY = 0.F;
      for (std::int32_t side = -1; side <= 1; side += 2) {
        const auto sideValue = static_cast<Scalar>(side);
        const Scalar candidateX = (along * unitX) - (sideValue * height * unitY);
        const Scalar candidateY = (along * unitY) + (sideValue * height * unitX);
        const Scalar deltaX = candidateX - start[0];
        const Scalar deltaY = candidateY - start[1];
        const Scalar alongDirection = (deltaX * cosPhi) + (deltaY * sinPhi);
        const Scalar alongNormal = (-deltaX * sinPhi) + (deltaY * cosPhi);
        Scalar turn = atan2Of(curvature * alongDirection, 1.F - (curvature * alongNormal));
        turn = follow::directedTurn(turn, curvature, direction);
        const Scalar candidatePath = turn / (curvature * sinTheta);
        if (candidatePath * directionValue >= 0.F && follow::nearerPath(candidatePath, chosenPath)) {
          chosenPath = candidatePath;
          chosenX = candidateX;
          chosenY = candidateY;
        }
      }
      if (exactlyEqual(chosenPath, Scalar{0})) {
        result.status = PropagationStatus::kWrongDirection;
        return result;
      }
      // The nearer of the two circle crossings: if it is past half a turn, so
      // is the other.
      if (follow::beyondHalfTurn(curvature * chosenPath * sinTheta)) {
        result.status = PropagationStatus::kTooManyTurns;
        return result;
      }
      path = chosenPath;
      x = chosenX;
      y = chosenY;
      z += path * cosTheta;
    }
  }

  result.phi = azimuth(x, y);
  result.second = Detector<Det>::isBarrelLayer(layer) ? z : hypotOf(x, y);
  result.status = isFiniteOf(result.phi) && isFiniteOf(result.second) ? PropagationStatus::kOk : PropagationStatus::kNotFinite;
  return result;
}

/// Predict where \a state crosses \a layer, \a from its surface: one
/// crossing from the state's `layerCrossingStart`.
template <typename Prop, DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() LayerCrossingPrediction predictLayerCrossing(const Prop& prop, const IterationParameters<Det>& parameters, const TrackingSurface& from, const BoundParameters& state, LayerID layer, PropagationDirection direction)
{
  return predictLayerCrossing(parameters, layerCrossingStart(prop, from, state), layer, direction);
}

namespace follow
{

/// The follow's window carries the state to a layer's nominal surface with
/// it (`predictedWindow`), and `updateCandidate` is this plus the update.
/// \a traversed, where given, gets the step's material; \a propagated, where
/// given, the propagation's result whatever happens after it (a failure
/// past a crossing tells apart from no crossing). The body, inlined where it
/// is called; the follow calls `transportCandidate`.
/// \a from is the plane \a input lies on: its sensor's, or a plane of no
/// layer (a decay vertex's, whose material is the table's gap share,
/// `stepMaterial`).
template <typename Solve = ExactScalar, typename Prop, DetectorLayout Det, typename Material>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool transportCandidateInline(const Prop& prop, const TrackingGeometry<Det>& geometry, const Material& material, const TrackingSurface& from, const TrackingSurface& to, PropagationDirection direction, const BoundParameters& GPUrestrict() input, const CovarianceFactors& GPUrestrict() inputFactors, BoundParameters& GPUrestrict() output, CovarianceFactors& GPUrestrict() outputFactors, detail::StepMaterial* GPUrestrict() traversed = nullptr, PropagationResult* GPUrestrict() propagated = nullptr)
{
  const auto& propagator = pointPropagator(prop, from, input);
  Scalar start[3]{};
  surfaceToGlobal(from, input.loc0(), input.loc1(), start);
  SolenoidJacobian jacobian;
  PropagationResult own;
  PropagationResult& result = propagated != nullptr ? *propagated : own;
  if (jacobianAnalytic<Scalar, Solve>(propagator, input, from, to, direction, jacobian, &output, &result) != PropagationStatus::kOk) {
    return false;
  }
  // The turn is kappa times the transverse path, (q/p) Bz B2C times the 3D
  // path: the curvature at sin(theta) = 1 against the 3D length.
  if (beyondHalfTurn(propagator.curvature(static_cast<Solve>(input.qOverP()), Solve{1}) * static_cast<Solve>(result.pathLength))) {
    return false;
  }
  Scalar end[3]{};
  surfaceToGlobal(to, output.loc0(), output.loc1(), end);
  const auto step = detail::stepMaterial(geometry, from, to, material, start, end);
  if (!step.found) {
    return false;
  }
  if (traversed != nullptr) {
    *traversed = step;
  }
  const Scalar momentum = propagator.momentum(input.qOverP());
  // As filterStep: the nearer half's noise before the transport, at the
  // direction the step leaves with.
  const auto before = scatteringNoise(highlandTheta0(step.nearerX2X0, step.nearerLogX2X0, momentum, propagator.massGeV, propagator.absCharge), input.theta());
  outputFactors = inputFactors;
  return detail::transportStep<false>(propagator, step, before, direction, jacobian, output, outputFactors, 1.F) == PropagationStatus::kOk;
}

/// `transportCandidateInline`, never inlined on the device: the one copy
/// every search shares. Only
/// `FollowStage::rowEvidence` takes the body inline (`updateCandidate`'s
/// \a Inlined).
template <typename Solve = ExactScalar, typename Prop, DetectorLayout Det, typename Material>
[[nodiscard]] GPUhdnii() bool transportCandidate(const Prop& prop, const TrackingGeometry<Det>& geometry, const Material& material, const TrackingSurface& from, const TrackingSurface& to, PropagationDirection direction, const BoundParameters& GPUrestrict() input, const CovarianceFactors& GPUrestrict() inputFactors, BoundParameters& GPUrestrict() output, CovarianceFactors& GPUrestrict() outputFactors, detail::StepMaterial* GPUrestrict() traversed = nullptr, PropagationResult* GPUrestrict() propagated = nullptr)
{
  return transportCandidateInline<Solve>(prop, geometry, material, from, to, direction, input, inputFactors, output, outputFactors, traversed, propagated);
}

/// `transportCandidate` from \a input's own sensor.
template <typename Solve = ExactScalar, typename Prop, DetectorLayout Det, typename Material>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool transportCandidate(const Prop& prop, const TrackingGeometry<Det>& geometry, const Material& material, const TrackingSurface& to, PropagationDirection direction, const BoundParameters& GPUrestrict() input, const CovarianceFactors& GPUrestrict() inputFactors, BoundParameters& GPUrestrict() output, CovarianceFactors& GPUrestrict() outputFactors, detail::StepMaterial* GPUrestrict() traversed = nullptr)
{
  return transportCandidate<Solve>(prop, geometry, material, geometry.planeOf(input), to, direction, input, inputFactors, output, outputFactors, traversed);
}

/// \a input, its covariance \a inputFactors (CovarianceFactors), carried from
/// the plane \a from to \a measurement (`transportCandidate`) and updated
/// with it: \a output and \a outputFactors, and the update's \a chi2 -- and,
/// with \a Determinant, its innovation covariance's determinant into
/// \a determinant (the follow's end decisions). False if the step or the
/// update is not usable. With \a Inlined the transport is inlined
/// (`transportCandidateInline`), else called.
template <bool Determinant = false, bool Inlined = false, typename Solve = ExactScalar, typename Prop, DetectorLayout Det, typename Material>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool updateCandidate(const Prop& prop, const TrackingGeometry<Det>& geometry, const Material& material, const TrackingSurface& from, const Measurement& measurement, PropagationDirection direction, const BoundParameters& GPUrestrict() input, const CovarianceFactors& GPUrestrict() inputFactors, BoundParameters& GPUrestrict() output, CovarianceFactors& GPUrestrict() outputFactors, Scalar& GPUrestrict() chi2, [[maybe_unused]] Scalar* GPUrestrict() determinant = nullptr)
{
  bool carried = false;
  if constexpr (Inlined) {
    carried = transportCandidateInline<Solve>(prop, geometry, material, from, geometry.planeOf(measurement), direction, input, inputFactors, output, outputFactors);
  } else {
    carried = transportCandidate<Solve>(prop, geometry, material, from, geometry.planeOf(measurement), direction, input, inputFactors, output, outputFactors);
  }
  if (!carried) {
    return false;
  }
  const auto update = updateWithMeasurement<Determinant>(output, outputFactors, measurement, determinant);
  chi2 = update.chi2;
  // A negative chi2 would otherwise win the best-candidate comparison: the
  // same test the fit passes make (`updateUsable`).
  return updateUsable(update, outputFactors);
}

/// `updateCandidate` from \a input's own sensor.
template <bool Determinant = false, bool Inlined = false, typename Solve = ExactScalar, typename Prop, DetectorLayout Det, typename Material>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool updateCandidate(const Prop& prop, const TrackingGeometry<Det>& geometry, const Material& material, const Measurement& measurement, PropagationDirection direction, const BoundParameters& GPUrestrict() input, const CovarianceFactors& GPUrestrict() inputFactors, BoundParameters& GPUrestrict() output, CovarianceFactors& GPUrestrict() outputFactors, Scalar& GPUrestrict() chi2, Scalar* GPUrestrict() determinant = nullptr)
{
  return updateCandidate<Determinant, Inlined, Solve>(prop, geometry, material, geometry.planeOf(input), measurement, direction, input, inputFactors, output, outputFactors, chi2, determinant);
}

/// The half-widths of the planes `predictedWindow` builds: no bound [cm].
inline constexpr Scalar kOpenBound = 1.e4F;

/// The window of one step of a follow, narrowing \a window about the nominal crossing \a nominal. The
/// state is
/// carried to the plane touching the layer there, with the material's noise
/// (`transportCandidate`), and the window's half-widths are:
///  - the gate's sigma of what the update's chi2 weighs: the prediction's
///    covariance plus the layer's sensor resolution (`layerResolution`),
///    along phi and the second coordinate;
///  - plus the layer's envelope about its nominal position, its
///    measurements' radii on a barrel layer or z on a disc, times the track's
///    slope there: a sensor anywhere in it, tilted, overlapping or curved, is
///    crossed within that;
///  - at most \a window's as given.
/// Where the transport fails, \a window stands, and it returns false.
/// Which candidate is taken is still the update's chi2 on its own sensor.
/// \a reach, where given, gets the envelope's term alone, azimuth then the
/// second coordinate: how far from the nominal crossing the track itself
/// may cross a sensor of the layer (the follow's hole test). \a traversed,
/// where given, gets the material the state crossed to the plane: what the
/// window's candidates take (`detail::GivenMaterial`).
/// \a from is the plane \a state lies on (`transportCandidateInline`).
template <typename Prop, DetectorLayout Det, typename Material>
GPUhdi() bool predictedWindow(const Prop& prop, const IterationParameters<Det>& parameters, const TrackingGeometry<Det>& geometry, const Material& material, const TrackingSurface& from, const BoundParameters& state, const CovarianceFactors& factors, LayerID target, PropagationDirection direction, const LayerCrossingPrediction& nominal, CandidateWindow& window, Scalar* reach = nullptr, detail::StepMaterial* traversed = nullptr)
{
  using Math = o2::gpu::CAMath;
  const bool barrel = ((parameters.barrelLayers >> target) & 1U) != 0U;
  // The plane touching the layer at the nominal crossing: on a barrel layer
  // loc0 along r phi and loc1 along z, on a disc loc0 along r and loc1
  // along r phi.
  const Scalar position = parameters.layerSpans[target].position;
  const Scalar radius = barrel ? position : nominal.second;
  if (!(radius > 0.F)) {
    return false;
  }
  Scalar sinPhi = 0.F;
  Scalar cosPhi = 0.F;
  sincosOf(nominal.phi, sinPhi, cosPhi);
  const Scalar origin[3] = {radius * cosPhi, radius * sinPhi, barrel ? nominal.second : position};
  TrackingSurface plane = barrel ? radialPlane(origin, sinPhi, cosPhi) : discPlane(origin, sinPhi, cosPhi);
  plane.bounds = {.halfX = kOpenBound, .halfY = kOpenBound};
  plane.layer = target;
  BoundParameters predicted;
  CovarianceFactors predictedFactors;
  // Navigation: the window's plane, centre and widths need no more than a
  // float solve, as the candidates' updates (`visitInline`): the follow's
  // states steer its own steps, and the refit fits the rows again.
  PropagationResult crossing;
  if (!transportCandidate<Scalar>(prop, geometry, material, from, plane, direction, state, factors, predicted, predictedFactors, traversed, &crossing)) {
    return false;
  }
  Scalar predictedCov[kBoundCovSize]{};
  covarianceFromFactors(predictedFactors, predictedCov);
  const Scalar variance0 = predictedCov[varIndex(kLoc0)];
  const Scalar variance1 = predictedCov[varIndex(kLoc1)];
  if (!(variance0 > 0.F) || !(variance1 > 0.F)) {
    return false;
  }
  // The window spans what the update's gate admits on one axis,
  // sqrt(clusterChi2Max) (not the pair cut's nSigma), of the prediction's
  // variance plus the row's own, which the gate adds: a coarse sensor's rows
  // (a TOF pad) lie up to half a pitch from where the track crossed.
  const Scalar nSigma = sqrtOf(parameters.clusterChi2Max);
  const auto& resolution = parameters.layerResolutions[target];
  const Scalar phiSpread = nSigma * sqrtOf((barrel ? variance0 : variance1) + resolution.varRPhi) / radius;
  const Scalar secondSpread = nSigma * sqrtOf((barrel ? variance1 : variance0) + resolution.varSecond);
  // How far the crossing moves per unit of the layer's position, along the
  // track there: alpha is its transverse direction from the radial one. The
  // transverse path is 1 / cos(alpha) per unit of radius on a barrel layer,
  // tan(theta) per unit of z on a disc. The azimuth is the helix's at the
  // crossing, as the nominal crossing's, whose incidence the propagation
  // bounds: the predicted state's is also shifted, to first order, by the
  // step's energy loss, without a bound where the track grazes the layer.
  Scalar sinAlpha = 0.F;
  Scalar cosAlpha = 0.F;
  const Scalar turn = pointPropagator(prop, from, state).curvature(state.qOverP(), 1.F) * crossing.pathLength;
  sincosOf(state.phi() + turn - nominal.phi, sinAlpha, cosAlpha);
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  sincosOf(predicted.theta(), sinTheta, cosTheta);
  const Scalar transverse = barrel ? 1.F / Math::Abs(cosAlpha) : Math::Abs(sinTheta / cosTheta);
  const Scalar phiSlope = transverse * Math::Abs(sinAlpha) / radius;
  const Scalar secondSlope = transverse * (barrel ? Math::Abs(cosTheta / sinTheta) : Math::Abs(cosAlpha));
  const auto& span = parameters.layerSpans[target];
  const Scalar envelope = Math::Max(span.positionMax - position, position - span.positionMin);
  // The window given first: a NaN or infinite slope leaves it.
  window.phiHalfWidth = Math::Min(window.phiHalfWidth, phiSpread + (envelope * phiSlope));
  window.secondHalfWidth = Math::Min(window.secondHalfWidth, secondSpread + (envelope * secondSlope));
  if (reach != nullptr) {
    reach[0] = envelope * phiSlope;
    reach[1] = envelope * secondSlope;
  }
  return true;
}

/// The same from \a state's own sensor.
template <typename Prop, DetectorLayout Det, typename Material>
GPUhdi() bool predictedWindow(const Prop& prop, const IterationParameters<Det>& parameters, const TrackingGeometry<Det>& geometry, const Material& material, const BoundParameters& state, const CovarianceFactors& factors, LayerID target, PropagationDirection direction, const LayerCrossingPrediction& nominal, CandidateWindow& window, Scalar* reach = nullptr, detail::StepMaterial* traversed = nullptr)
{
  return predictedWindow(prop, parameters, geometry, material, geometry.planeOf(state), state, factors, target, direction, nominal, window, reach, traversed);
}

/// The material a follow step from \a state (its covariance \a factors)
/// to \a layer in \a direction gives every row it updates there: its
/// window's (`predictedWindow`, the nominal step), into \a traversed. False
/// where the step makes no window.
template <typename Prop, DetectorLayout Det, typename Material>
[[nodiscard]] GPUhdi() bool windowMaterial(const Prop& prop, const IterationParameters<Det>& parameters, const TrackingGeometry<Det>& geometry, const Material& material, const BoundParameters& state, const CovarianceFactors& factors, LayerID layer, PropagationDirection direction, detail::StepMaterial& traversed)
{
  const auto nominal = predictLayerCrossing(prop, parameters, geometry.planeOf(state), state, layer, direction);
  if (nominal.status != PropagationStatus::kOk) {
    return false;
  }
  CandidateWindow window{.phiHalfWidth = kPi<Scalar>, .secondHalfWidth = kOpenBound};
  return predictedWindow(prop, parameters, geometry, material, state, factors, layer, direction, nominal, window, nullptr, &traversed);
}

/// The nominal crossing \a prediction of \a layer as a point [cm], into
/// \a point: on a barrel layer its nominal radius at the crossing's azimuth
/// and z, on a disc its radius and azimuth at the disc's z.
template <DetectorLayout Det>
GPUhdi() GPUAlwaysInline() void crossingPoint(const IterationParameters<Det>& parameters, LayerID layer, const LayerCrossingPrediction& prediction, Scalar* point)
{
  const bool barrel = ((parameters.barrelLayers >> layer) & 1U) != 0U;
  const Scalar position = parameters.layerSpans[layer].position;
  const Scalar r = barrel ? position : prediction.second;
  Scalar sinPhi = 0.F;
  Scalar cosPhi = 0.F;
  sincosOf(prediction.phi, sinPhi, cosPhi);
  point[0] = r * cosPhi;
  point[1] = r * sinPhi;
  point[2] = barrel ? prediction.second : position;
}

/// The distance [cm], squared, from \a here to the nominal crossing
/// \a prediction of \a layer (`crossingPoint`).
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar crossingDistance2(const IterationParameters<Det>& parameters, LayerID layer, const LayerCrossingPrediction& prediction, const Scalar* here)
{
  Scalar point[3]{};
  crossingPoint(parameters, layer, prediction, point);
  const Scalar dx = point[0] - here[0];
  const Scalar dy = point[1] - here[1];
  const Scalar dz = point[2] - here[2];
  return (dx * dx) + (dy * dy) + (dz * dz);
}

/// \a point on \a layer in the rows' coordinates, as the measurements have
/// theirs (`gridPoint`): its azimuth \a phi and second coordinate \a second
/// about the beam line. Its distance from the beam line.
template <DetectorLayout Det>
GPUhdi() GPUAlwaysInline() Scalar aboutBeamLine(const IterationParameters<Det>& parameters, LayerID layer, const Scalar* point, Scalar& phi, Scalar& second)
{
  const Scalar x = point[0] - parameters.beamX;
  const Scalar y = point[1] - parameters.beamY;
  const Scalar r = hypotOf(x, y);
  phi = azimuth(x, y);
  second = secondCoordinate<Det>(layer, r, point[2]);
  return r;
}

/// The centre of a step's window on \a layer, in the rows' coordinates: the
/// nominal crossing \a prediction, which is the detector frame's, about the beam line
/// (`aboutBeamLine`).
template <DetectorLayout Det>
GPUhdi() GPUAlwaysInline() void windowCentre(const IterationParameters<Det>& parameters, LayerID layer, const LayerCrossingPrediction& prediction, Scalar& phi, Scalar& second)
{
  Scalar point[3]{};
  crossingPoint(parameters, layer, prediction, point);
  aboutBeamLine(parameters, layer, point, phi, second);
}

/// The window of a step onto \a layer before its prediction narrows it
/// (`predictedWindow`): the rows in time with the track's \a box, theirs at
/// most \a maxWidthPS wide (`timeWindow`), about the nominal crossing
/// \a prediction (`windowCentre`), open in space.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() CandidateWindow openWindow(const IterationParameters<Det>& parameters, LayerID layer, const LayerCrossingPrediction& prediction, const TimeEstPS& box, std::uint32_t maxWidthPS)
{
  CandidateWindow window = timeWindow(box, maxWidthPS);
  windowCentre(parameters, layer, prediction, window.phiCentre, window.secondCentre);
  window.phiHalfWidth = kPi<Scalar>;
  window.secondHalfWidth = kOpenBound;
  return window;
}

/// The window of \a state (its covariance \a factors) on \a layer in
/// \a direction, as the passes that reach a layer from a track's end open
/// it: the crossing predicted from the state's own sensor, the window opened
/// about it with the time box \a box at most \a maxWidthPS wide
/// (`openWindow`), and narrowed by the state carried to the layer
/// (`predictedWindow`), whose material goes to \a traversed where given.
/// False where the state reaches no window there.
template <typename Prop, DetectorLayout Det>
[[nodiscard]] GPUhdi() bool layerWindow(const Prop& prop, const IterationParameters<Det>& parameters, const TrackingGeometry<Det>& geometry, const BoundTrackState& state, const CovarianceFactors& factors, LayerID layer, PropagationDirection direction, const TimeEstPS& box, std::uint32_t maxWidthPS, CandidateWindow& window, detail::StepMaterial* traversed = nullptr)
{
  const auto prediction = predictLayerCrossing(prop, parameters, geometry.planeOf(state), state, layer, direction);
  if (prediction.status != PropagationStatus::kOk) {
    return false;
  }
  window = openWindow(parameters, layer, prediction, box, maxWidthPS);
  return predictedWindow(prop, parameters, geometry, detail::LinkSteps{}, state, factors, layer, direction, prediction, window, nullptr, traversed);
}

} // namespace follow

} // namespace o2::gtrk

#endif // GTRK_TRACKING_CANDIDATEWINDOW_H_

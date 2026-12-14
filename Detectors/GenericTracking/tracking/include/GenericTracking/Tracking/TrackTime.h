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

/// \file TrackTime.h
/// \brief A track's time under a mass hypothesis, from its precisely timed
///        measurements, on its fixed spatial fit.
///
/// The tracking's state has no time (BoundTrackState.h): a readout frame's
/// box says nothing about where in the frame a particle passed, and the
/// tracking fits every track as a pion, under which a kaon's or a proton's
/// time is off by up to many times a TOF hit's resolution. This is the time
/// after the tracking, under a hypothesis supplied from outside: the mass hypotheses
/// share one pion spatial refit.
///
/// The model. A track's time at a reference surface R is t; a timed
/// measurement k reads
///
///     t_k = t + tau_k(x_R) + e_k,      e_k ~ N(0, sigma_k^2)
///
/// with tau_k the flight from R to k under the hypothesis -- the integral of
/// ds / (beta c) along the propagation, the momentum stepping down with the
/// hypothesis's energy loss -- and x_R the fitted parameters at R, of
/// covariance C. Linearised about the fit, tau_k(x_R + dx) = tau_k + G_k dx,
/// with G_k the time row a step's Jacobian carries (`flightTimes`).
/// Marginalising dx, the residuals r_k = t_k - tau_k are t plus a Gaussian of
/// covariance V = diag(sigma_k^2) + G C G^T: the time is their generalised
/// least-squares mean (`estimateTrackTime`). This is exactly the time, its
/// variance and its chi2 that the six-parameter Kalman filter with time as a
/// diffuse sixth parameter would give; what it does not give is that
/// filter's update of x_R, which under the wrong hypothesis would be a
/// momentum bias. Space never depends on time (the step's Jacobian is block
/// triangular), so nothing else of that filter is missing.
///
/// The path change from multiple scattering is second order in its angle.
/// The model omits that contribution to the time variance. The hypothesis
/// enters as `Propagator::massGeV` and `Propagator::absCharge`.

#ifndef GTRK_TRACKING_TRACKTIME_H_
#define GTRK_TRACKING_TRACKTIME_H_

#include "GenericTracking/Base/DenseSolve.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/CovarianceTransport.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackFitterUtils.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "CommonConstants/PhysicsConstants.h"
#include "GPUCommonMath.h"

#include <cstdint>

namespace o2::gtrk
{

/// The most timed measurements one track carries into the time (the iTOF
/// and the oTOF, and room for an overlap or a precise TRK layer).
inline constexpr std::uint32_t kMaxTimedMeasurements = 4;

/// 1 / beta at \a qOverP for a particle of mass \a massGeV and charge
/// \a absCharge: sqrt(1 + (m / p)^2), p = |q| / |q/p|.
GPUhdi() GPUAlwaysInline() Scalar inverseBeta(Scalar qOverP, Scalar massGeV, Scalar absCharge)
{
  const Scalar massOverMomentum = massGeV * qOverP / absCharge;
  return sqrtOf(1.F + (massOverMomentum * massOverMomentum));
}

/// d(1 / beta) / d(q/p).
GPUhdi() GPUAlwaysInline() Scalar inverseBetaDerivative(Scalar qOverP, Scalar massGeV, Scalar absCharge)
{
  const Scalar massOverCharge = massGeV / absCharge;
  return massOverCharge * massOverCharge * qOverP / inverseBeta(qOverP, massGeV, absCharge);
}

/// The path of a step into measurement k held by a state on k's own surface
/// (an anchor): the signed path [cm] from the plane of measurement k - 1 to
/// the anchor, along the anchor's helix, and that crossing's status. An
/// out-of-bounds crossing still has its path.
struct AnchoredPath {
  Scalar pathCM = 0.F;
  PropagationStatus status = PropagationStatus::kOk;
};

/// \a anchor's path from \a previous, the plane of the measurement before
/// its own (`AnchoredPath`).
template <DetectorLayout Det>
GPUdi() AnchoredPath anchoredPath(const Propagator& prop, const TrackingGeometry<Det>& geometry, const BoundParameters& anchor, const TrackingSurface& previous)
{
  BoundParameters back = anchor;
  const auto pathed = propagate(prop, back, TrackingSurface(geometry.planeOf(anchor)), previous, PropagationDirection::kBackward);
  return {.pathCM = -pathed.pathLength, .status = pathed.status == PropagationStatus::kOutOfBounds ? PropagationStatus::kOk : pathed.status};
}

/// The flight under one hypothesis from a reference state to each timed
/// measurement of a chain (`flightTimes`), in chain order.
struct FlightTimes {
  Scalar flightPS[kMaxTimedMeasurements]{};                ///< tau_k [ps]
  Scalar pathCM[kMaxTimedMeasurements]{};                  ///< the signed path from the reference [cm]
  Scalar gradient[kMaxTimedMeasurements][kNBoundParams]{}; ///< G_k = d tau_k / d x_R [ps per parameter unit]
  /// The momentum on arrival at each timed measurement [GeV]: after the
  /// hypothesis's energy loss on the way.
  Scalar momentumGeV[kMaxTimedMeasurements]{};
  std::uint32_t count = 0;
  PropagationStatus status = PropagationStatus::kNotFinite;
  std::int32_t failedMeasurement = -1; ///< the chain index the walk stopped at; -1 when it did not stop
};

/// The flights from \a reference on \a referencePlane, along the momentum,
/// through \a chain's \a n measurements in path order (an array or a
/// `RowChain`) -- every one of them,
/// so that the material and the energy loss are the fit's steps -- to the
/// measurements \a timed names (bit i: chain[i]), under the hypothesis
/// `prop.massGeV`, `prop.absCharge`.
///
/// Every step's material is the fit's (`stepMaterial`, \a material the fit's
/// policy, e.g. `LayerMaterial`) from the geometry's link material: the
/// reference lies before chain[0] (the perigee plane, typically), off the
/// layers, so the first step's is the straight segment's, as
/// `carryToPerigee` carries the state there. The parameters are propagated,
/// never updated: the flight is the fitted trajectory's, and its error
/// through G and C.
///
/// Per step of path s, the flight is s / (beta c) at the momentum the step
/// crosses its gap with: the fit's step loses its nearer part's ionisation at
/// its start and the rest at its end (StepMaterial), the step carried at the
/// q/p after the first (`takeNearerLoss`, its path moved alike); its
/// derivatives with respect to the step's start are (1/beta) / c ds/dx, plus
/// the momentum's through 1/beta. The chain rule over the steps' Jacobians
/// (the theta row the identity, q/p's the energy loss's derivative dq1/dq0)
/// carries them back to the reference. The loss's
/// dependence on the path through the material -- the chord, the incidence
/// on a layer's band -- is left out: a small change of a small correction.
///
/// With \a anchored -- each step's path from an anchor, the fit's filtered
/// state on the measurement's own surface (`anchoredPath`; anchored[0] is not
/// read) -- each step's *path* into measurement k is the anchor's, not the
/// reference's extrapolation: the scattering the extrapolation
/// cannot know moves a crossing across a plane the track meets at an angle,
/// which changes the path to it at first order. The momentum, and so
/// 1/beta, stays the hypothesis's walk. The anchors hold an anchored step's
/// path, so its time row is its momentum's alone: the extrapolation's path
/// derivative is what the anchors take out. Past the first step only the
/// q/p column of the chain survives, d(q/p) / d(q/p at the reference), so an
/// anchored flight carries that one product and propagates without a
/// Jacobian.
template <DetectorLayout Det, typename Material, typename Chain>
GPUdi() FlightTimes flightTimes(const Propagator& prop, const TrackingGeometry<Det>& geometry, const Material& material, const BoundParameters& reference, const TrackingSurface& referencePlane, const Chain& chain, std::int32_t n, std::uint64_t timed, const AnchoredPath* anchored = nullptr)
{
  FlightTimes out;
  out.status = PropagationStatus::kOk;
  const Scalar mass = prop.massGeV;
  const Scalar charge = prop.absCharge;
  const Scalar invC = o2::constants::physics::invLightSpeedCm2PS;

  BoundParameters state = reference;
  // d(state) / d(reference), row-major.
  Scalar jac[kNBoundParams][kNBoundParams]{};
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    jac[i][i] = 1.F;
  }
  // With anchored paths, jac stays the identity of the first step and this carries
  // its q/p row for the anchored ones.
  Scalar qOverPScale = 1.F;
  Scalar flight = 0.F;
  Scalar path = 0.F;
  Scalar gradient[kNBoundParams]{};

  for (std::int32_t i = 0; i < n && i < 64 && (timed >> i) != 0U; ++i) {
    const Measurement measurement = chain[i];
    const TrackingSurface from = i == 0 ? referencePlane : TrackingSurface(geometry.planeOf(state));
    const TrackingSurface to = geometry.planeOf(measurement);

    Scalar start[3]{};
    surfaceToGlobal(from, state.loc0(), state.loc1(), start);
    const Scalar qOverP0 = state.qOverP();
    const bool held = anchored != nullptr && i > 0;
    SolenoidJacobian step;
    PropagationResult result;
    Scalar dsdx[kNBoundParams]{};
    PropagationStatus status;
    if (held) {
      // The crossing jacobianAnalytic takes: an out-of-bounds one, past the
      // same incidence test.
      result = propagate(prop, state, from, to, PropagationDirection::kForward);
      status = result.status == PropagationStatus::kOutOfBounds ? PropagationStatus::kOk : result.status;
    } else {
      status = jacobianAnalytic(prop, state, from, to, PropagationDirection::kForward, step, &state, &result, dsdx);
    }
    if (status != PropagationStatus::kOk) {
      out.status = status;
      out.failedMeasurement = i;
      return out;
    }
    Scalar end[3]{};
    surfaceToGlobal(to, state.loc0(), state.loc1(), end);
    const auto stepped = detail::stepMaterial(geometry, from, to, material, start, end);
    if (!stepped.found) {
      out.status = PropagationStatus::kNoMaterial;
      out.failedMeasurement = i;
      return out;
    }
    // The nearer part's ionisation at the step's start, the rest at its end;
    // dq/dq0 across the gap and at the end their derivatives (the loss's own
    // momentum dependence, dE/dx ~ 1/beta^2 for a slow particle).
    Scalar lossQOverP = state.qOverP();
    Scalar straggling = 0.F;
    if (!detail::takeNearerLoss(prop, stepped, PropagationDirection::kForward, step, state, lossQOverP, straggling)) {
      out.status = PropagationStatus::kStopped;
      out.failedMeasurement = i;
      return out;
    }
    const Scalar qOverPGap = state.qOverP();
    const Scalar gapScale = step.qOverP;
    const auto farther = detail::applyEnergyLoss(prop, stepped.fartherXRho, PropagationDirection::kForward, lossQOverP, state);
    if (!farther.ok) {
      out.status = PropagationStatus::kStopped;
      out.failedMeasurement = i;
      return out;
    }
    const Scalar qOverP1 = state.qOverP();
    const Scalar scale = gapScale * farther.qOverPDerivative;
    // The step carried at the gap's q/p: its path by the start's (the
    // Jacobian's q/p column `takeNearerLoss` took).
    if (!held) {
      result.pathLength += dsdx[kQOverP] * (qOverPGap - qOverP0);
      dsdx[kQOverP] *= gapScale;
    }

    Scalar s = result.pathLength;
    if (held) {
      if (anchored[i].status != PropagationStatus::kOk) {
        out.status = anchored[i].status;
        out.failedMeasurement = i;
        return out;
      }
      s = anchored[i].pathCM;
    }
    const Scalar invBetaGap = inverseBeta(qOverPGap, mass, charge);
    flight += s * invBetaGap * invC;
    path += s;

    // d(flight of this step) / d(the step's start), then to the reference.
    Scalar local[kNBoundParams]{};
    if (!held) {
      for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
        local[x] = invBetaGap * invC * dsdx[x];
      }
    }
    local[kQOverP] += s * invC * inverseBetaDerivative(qOverPGap, mass, charge) * gapScale;
    if (held) {
      gradient[kQOverP] += local[kQOverP] * qOverPScale;
    } else {
      for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
        for (std::uint32_t k = 0; k < kNBoundParams; ++k) {
          gradient[x] += local[k] * jac[k][x];
        }
      }
    }

    // The step's Jacobian times the running one: rows loc0, loc1, phi from
    // the transport, theta conserved, q/p scaled by the energy loss.
    if (anchored != nullptr) {
      qOverPScale *= scale;
    } else {
      Scalar next[kNBoundParams][kNBoundParams]{};
      const Scalar* rows[3] = {step.loc0, step.loc1, step.phi};
      for (std::uint32_t r = 0; r < 3; ++r) {
        for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
          for (std::uint32_t k = 0; k < kNBoundParams; ++k) {
            next[r][x] += rows[r][k] * jac[k][x];
          }
        }
      }
      for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
        next[kTheta][x] = jac[kTheta][x];
        next[kQOverP][x] = scale * jac[kQOverP][x];
      }
      for (std::uint32_t r = 0; r < kNBoundParams; ++r) {
        for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
          jac[r][x] = next[r][x];
        }
      }
    }

    if (((timed >> i) & 1U) != 0U) {
      if (out.count == kMaxTimedMeasurements) {
        out.status = PropagationStatus::kNotFinite;
        out.failedMeasurement = i;
        return out;
      }
      out.flightPS[out.count] = flight;
      out.pathCM[out.count] = path;
      out.momentumGeV[out.count] = prop.momentum(qOverP1);
      for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
        out.gradient[out.count][x] = gradient[x];
      }
      ++out.count;
    }
  }
  return out;
}

/// One timed measurement as the time takes it: its time [ps] from the
/// track's own origin (`timedMeasurementPS`), the layer's offset subtracted,
/// and its variance [ps^2].
struct TimedMeasurement {
  Scalar timePS = 0.F;
  Scalar variancePS2 = 0.F;
};

/// The time [ps] of a measurement timed per hit, from \a originPS: its box's
/// upper edge, where a hit-timed layer's producer puts the hit's time
/// (TRKFT3TOF: the box is the bunch crossing ending at the hit). Formed in
/// 64-bit integers, so that a float never holds a time from the timeframe's
/// start.
template <typename Row>
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar timedMeasurementPS(const Row& row, std::uint32_t originPS)
{
  return static_cast<Scalar>(static_cast<std::int64_t>(row.timePS) + static_cast<std::int64_t>(row.widthPS) - static_cast<std::int64_t>(originPS));
}

/// A track's time at the reference under one hypothesis (`estimateTrackTime`).
struct TrackTime {
  Scalar timePS = 0.F;      ///< t at the reference [ps from the origin]
  Scalar variancePS2 = 0.F; ///< its variance [ps^2]
  /// The residuals' chi2 about it, n - 1 degrees of freedom (n with a prior):
  /// the hypothesis's test. A single measurement is all t and tests nothing.
  Scalar chi2 = 0.F;
  std::int32_t ndf = -1;
  /// ln det of the covariance of the n - 1 intervals between the residuals,
  /// r_k - r_0 [ln ps^(2 (n - 1))]: det V times 1^T V^-1 1, independent of
  /// t; 0 for a single residual. exp(-(chi2 + this) / 2), up to
  /// (2 pi)^((n - 1) / 2), is the intervals' likelihood under the hypothesis:
  /// its time marginalised over a flat prior.
  Scalar intervalLogDeterminant = 0.F;
  /// cov(t, x_R): the time's covariance with the reference parameters it was
  /// formed on, which the time does not update [ps per parameter unit]. A
  /// four-dimensional vertex fit taking (x_R, t) needs it.
  Scalar covState[kNBoundParams]{};
  bool ok = false;
};

/// The time at the reference of a track whose \a flight (`flightTimes`) and
/// fitted covariance \a cov at the reference are given, from its
/// \a flight.count timed \a measurements, and optionally a \a prior time at
/// the reference itself (a vertex's, the flight to it already taken off):
/// the generalised least-squares mean of the residuals t_k - tau_k under
/// V = diag(sigma_k^2) + G C G^T, which correlates the measurements through
/// the shared path and momentum. Not ok if nothing is measured or V is not
/// positive definite.
///
/// In double (`ExactScalar`): where the path's and the momentum's errors
/// outweigh the hits' -- a slow kaon or proton, whose flights to both TOF
/// layers move together -- V is nearly singular along their common mode, and
/// the mean, its variance and the intervals' determinant are differences of
/// sums that the factor's rounding in float would not keep.
GPUhdi() TrackTime estimateTrackTime(const FlightTimes& flight, const TimedMeasurement* measurements, const Scalar (&cov)[kBoundCovSize], const TimedMeasurement* prior = nullptr)
{
  constexpr std::uint32_t kMax = kMaxTimedMeasurements + 1;
  TrackTime out;
  const std::uint32_t n = flight.count + (prior != nullptr ? 1U : 0U);
  if (n == 0) {
    return out;
  }
  ExactScalar residual[kMax]{};
  ExactScalar gradient[kMax][kNBoundParams]{};
  ExactScalar variance[kMax]{};
  for (std::uint32_t k = 0; k < flight.count; ++k) {
    residual[k] = static_cast<ExactScalar>(measurements[k].timePS) - static_cast<ExactScalar>(flight.flightPS[k]);
    variance[k] = measurements[k].variancePS2;
    for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
      gradient[k][x] = flight.gradient[k][x];
    }
  }
  if (prior != nullptr) {
    residual[n - 1] = prior->timePS;
    variance[n - 1] = prior->variancePS2;
  }

  // GC = G C, then V = diag + GC G^T.
  ExactScalar gc[kMax][kNBoundParams]{};
  for (std::uint32_t k = 0; k < n; ++k) {
    for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
      for (std::uint32_t y = 0; y < kNBoundParams; ++y) {
        gc[k][x] += gradient[k][y] * static_cast<ExactScalar>(cov[covIndex(y, x)]);
      }
    }
  }
  ExactScalar v[kMax][kMax]{};
  for (std::uint32_t a = 0; a < n; ++a) {
    for (std::uint32_t b = 0; b <= a; ++b) {
      ExactScalar sum = a == b ? variance[a] : static_cast<ExactScalar>(0);
      for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
        sum += gc[a][x] * gradient[b][x];
      }
      v[a][b] = sum;
      v[b][a] = sum;
    }
  }

  // Cholesky V = L L^T in place, then u = V^-1 1 and w = V^-1 r.
  const dense::MatrixView<ExactScalar> l{.data = &v[0][0], .stride = kMax};
  if (!dense::choleskyFactor(l, n)) {
    return out;
  }
  ExactScalar u[kMax]{};
  ExactScalar w[kMax]{};
  for (std::uint32_t a = 0; a < n; ++a) {
    u[a] = 1.;
    w[a] = residual[a];
  }
  dense::choleskySolve(l, n, u);
  dense::choleskySolve(l, n, w);
  ExactScalar sumU = 0.;
  ExactScalar sumW = 0.;
  ExactScalar rw = 0.;
  for (std::uint32_t a = 0; a < n; ++a) {
    sumU += u[a];
    sumW += w[a];
    rw += residual[a] * w[a];
  }
  if (!(sumU > static_cast<ExactScalar>(0))) {
    return out;
  }
  const ExactScalar time = sumW / sumU;
  out.timePS = static_cast<Scalar>(time);
  out.variancePS2 = static_cast<Scalar>(static_cast<ExactScalar>(1) / sumU);
  const ExactScalar chi2 = rw - (sumW * sumW / sumU);
  out.chi2 = static_cast<Scalar>(chi2 > static_cast<ExactScalar>(0) ? chi2 : static_cast<ExactScalar>(0));
  out.ndf = static_cast<std::int32_t>(n) - 1;
  if (n > 1) {
    out.intervalLogDeterminant = static_cast<Scalar>(dense::choleskyLogDeterminant(l, n) + logOf(sumU));
  }
  // t - t_true = sum_k (u_k / sumU) (e_k - G_k dx): cov with x_R is -(u/sumU)^T G C.
  for (std::uint32_t x = 0; x < kNBoundParams; ++x) {
    ExactScalar sum = 0.;
    for (std::uint32_t a = 0; a < n; ++a) {
      sum -= u[a] * gc[a][x];
    }
    out.covState[x] = static_cast<Scalar>(sum / sumU);
  }
  out.ok = true;
  return out;
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRACKTIME_H_

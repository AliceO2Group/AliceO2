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

/// \file HelixPointing.h
/// \brief Whether a charged particle that decayed came from a point (a
///        primary vertex): its state at its decay vertex carried back along
///        its helix to the point's perigee plane, the crossing against the
///        point in the crossing's, the point's and the scattering's
///        covariance (`helixPointing`).
///
/// A charged mother bends between the point it was made at and its decay: a
/// straight line from its vertex along its momentum misses the point by the
/// sagitta, the more the longer and softer its flight. The fit's production
/// constraint (DecayVertexFit.h's chains) takes the same equations: the
/// state from the vertex with the daughters' summed momentum and charge,
/// crossed to the plane through the point normal to the helix at its
/// closest approach to the beam line there, the crossing's two local
/// coordinates against the point's, the scattering of the material between
/// onto that plane. Here they are evaluated once at the fit's solution for
/// each point, without refitting.

#ifndef GTRK_VERTEXING_HELIXPOINTING_H_
#define GTRK_VERTEXING_HELIXPOINTING_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/LinkMaterial.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Vertexing/DecayFitMath.h"
#include "GenericTracking/Vertexing/DecayObservables.h"
#include "GenericTracking/Vertexing/VertexFit.h"

#include <array>
#include <cstdint>
#include <limits>

namespace o2::gtrk
{

/// A charged particle's helix against a point (`helixPointing`). In double,
/// as the fit's production constraint: the crossing and the point are
/// global coordinates of centimetres whose difference is microns, and the
/// chi2 ranks points whose residuals differ by less than a float's
/// relative digits of the coordinates.
struct HelixPointing {
  bool found = false; ///< the helix reaches the point's plane
  /// The crossing less the point on the plane: across the beam line (loc0)
  /// and along it (loc1) [cm]; its covariance, packed (`covIndex`) [cm^2].
  std::array<double, 2> residual{};
  std::array<double, 3> covariance{};
  double chi2 = std::numeric_limits<double>::infinity(); ///< residual^T covariance^-1 residual
  double length = 0.;                                    ///< the path along the helix from the crossing to the vertex [cm]: negative where the vertex lies behind, against the motion
  double sLength = 0.;                                   ///< with the state's and the point's covariance
  double ct = 0.;                                        ///< the decay time's, length mass / p [cm]
  double sCt = 0.;                                       ///< with the length's and p's covariance and the point's
  /// The cosine between the chord from the point to the vertex and the
  /// helix's from its crossing to the vertex, taken along the motion: 1 where
  /// the helix passes through the point, -1 where it does with the vertex
  /// behind.
  double cosPointing = 0.;
};

/// A charged particle's \a state at its decay vertex -- x, y, z [cm], phi,
/// theta, q/p [1/GeV, q its physical charge \a charge] -- of covariance
/// \a covariance (6 x 6, packed: `covIndex`) and mass \a mass [GeV], against
/// \a point: the state carried back along its helix (field \a fieldScale, as
/// `Propagator::fieldScale`) to the plane through the point along the beam
/// normal to the helix at its closest approach there, the crossing against
/// the point, in the covariance of the state's, the point's and the
/// scattering in \a material on the way (Highland at |q|, spread over the
/// path as the fit's production constraint does), the energy lost on the
/// way regained (the carry at the momentum with the material's second moment
/// from the point of it regained). Not found
/// where the helix does not reach the plane or the material has no segment
/// between.
///
/// The point's covariance enters through the residual's derivatives by the
/// point, the plane's moving with it included: the plane goes through the
/// point's transverse place, normal to the helix at its closest approach
/// (direction t, left normal l). Moving the point by d moves the crossing
/// along the helix by g t.d, g = 1 / (1 - rho (point - crossing).l) (the
/// circle's radius over the point's distance from its centre, rho the
/// transverse curvature): loc0 by -axis0.d (axis0's own turn leaves it, the
/// crossing lies along axis0 from the point), loc1 by g cot(theta) t.d - d_z,
/// the path by -g t.d / sin(theta).
/// The whole of it in double, for the reason `HelixPointing` states; the
/// derivatives too, as the residual's covariance is J C J^T of a C spanning
/// microns to percent.
template <typename Material>
[[nodiscard]] GPUhdi() HelixPointing helixPointing(const std::array<double, 6>& state, const std::array<double, 21>& covariance, double charge, double mass, const MeasuredPoint& point, double fieldScale, const Material& material)
{
  using D = dual::Dual<6, double, double>;
  HelixPointing out;
  decay_fit_detail::FreeState<6, double> from{};
  for (std::uint32_t c = 0; c < 6; ++c) {
    from[c] = dual::variable<6, double, double>(state[c], c);
  }
  // The material between, from the point to the vertex.
  const Scalar a[3] = {static_cast<Scalar>(point.position[0]), static_cast<Scalar>(point.position[1]), static_cast<Scalar>(point.position[2])};
  const Scalar b[3] = {static_cast<Scalar>(state[0]), static_cast<Scalar>(state[1]), static_cast<Scalar>(state[2])};
  const auto segment = material.segment(kInvalidLayerID, a, kInvalidLayerID, b);
  if (!segment.found) {
    return out;
  }
  const auto moment = momentOf(segment);
  // Carried back against the momentum, the particle regains what it lost on
  // the way out: between the point and each piece of material it flew at
  // the momentum before that piece's loss. The crossing moves with the
  // curvature's error times the path from the point, so a piece at the
  // fraction f of the way from the point to the vertex counts as f^2 of its
  // loss spread over the whole flight: the carry takes the momentum with
  // <f^2> of the loss regained (the material's second moment from the point,
  // `momentOf`), first order in the loss, with its derivative.
  if (segment.xRho > 0.F && moment.x2X0 > 0.F) {
    const Scalar weight = moment.x2X0T2 / moment.x2X0;
    const auto regained = energyLoss(static_cast<Scalar>(state[5]), static_cast<Scalar>(mass), static_cast<Scalar>(o2::gpu::CAMath::Abs(charge)), weight * segment.xRho);
    if (!regained.ok) {
      return out;
    }
    from[5].v *= static_cast<double>(regained.momentumScale);
    for (auto& d : from[5].d) {
      d *= static_cast<double>(regained.qOverPDerivative);
    }
  }
  const double sinTheta = sinOf(state[4]);
  const double curvature = fieldScale * from[5].v / sinTheta;
  const auto plane = beamLinePlane(static_cast<Scalar>(point.position[0]), static_cast<Scalar>(point.position[1]), static_cast<Scalar>(perigeeAzimuth(state[0] - point.position[0], state[1] - point.position[1], state[3], curvature)));
  decay_fit_detail::FreeState<6, double> to{};
  std::array<D, 2> local{};
  if (!decay_fit_detail::crossToPlane(from, plane, fieldScale, to, local)) {
    return out;
  }
  out.found = true;
  double target[3]{};
  surfaceToLocal(plane, point.position.data(), target);
  out.residual = {local[0].v - target[0], local[1].v - target[1]};
  // The state's covariance onto the crossing (J C J^T), the point's onto the
  // plane's axes, the scattering across the flight.
  const auto propagated = [&](const D& u, const D& v) {
    double sum = 0.;
    for (std::uint32_t k = 0; k < 6; ++k) {
      for (std::uint32_t l = 0; l < 6; ++l) {
        sum += u.d[k] * covariance[covIndex(k, l)] * v.d[l];
      }
    }
    return sum;
  };
  double sinAt = 0.;
  double cosAt = 1.;
  sincosOf(to[3].v, sinAt, cosAt);
  const double cotTheta = cosOf(state[4]) / sinTheta;
  const double g = 1. / (1. - (curvature * (((point.position[0] - to[0].v) * -sinAt) + ((point.position[1] - to[1].v) * cosAt))));
  const std::array<double, 3> byPoint0{-static_cast<double>(plane.axis0[0]), -static_cast<double>(plane.axis0[1]), 0.};
  const std::array<double, 3> byPoint1{g * cotTheta * cosAt, g * cotTheta * sinAt, -1.};
  const std::array<double, 3> lengthByPoint{-g * cosAt / sinTheta, -g * sinAt / sinTheta, 0.};
  const auto onto = [&](const std::array<double, 3>& u, const std::array<double, 3>& v) { return decay_fit_detail::quadraticForm(u, v, 3, [&](std::uint32_t k, std::uint32_t l) { return point.covariance[covIndex(k, l)]; }); };
  out.covariance = {propagated(local[0], local[0]) + onto(byPoint0, byPoint0), propagated(local[1], local[0]) + onto(byPoint1, byPoint0), propagated(local[1], local[1]) + onto(byPoint1, byPoint1)};
  const double chord = hypotOf(state[0] - point.position[0], state[1] - point.position[1], state[2] - point.position[2]);
  if (moment.x2X0 > 0.F) {
    const double momentum = o2::gpu::CAMath::Abs(charge / state[5]);
    const auto theta0 = static_cast<double>(highlandTheta0(moment.x2X0, moment.x2X0, static_cast<Scalar>(momentum), static_cast<Scalar>(mass), static_cast<Scalar>(o2::gpu::CAMath::Abs(charge))));
    const double across = theta0 * theta0 * chord * chord * static_cast<double>(moment.x2X0T2) / static_cast<double>(moment.x2X0);
    out.covariance[0] += across;
    out.covariance[2] += across / (sinTheta * sinTheta);
  }
  const double determinant = (out.covariance[0] * out.covariance[2]) - (out.covariance[1] * out.covariance[1]);
  if (determinant > 0.) {
    out.chi2 = ((out.residual[0] * out.residual[0] * out.covariance[2]) - (2. * out.residual[0] * out.residual[1] * out.covariance[1]) + (out.residual[1] * out.residual[1] * out.covariance[0])) / determinant;
  }
  // The path, along the motion: the transverse chord from the crossing to the
  // vertex on the helix's direction at the arc's middle, which it is parallel
  // to, over sinc of half the helix's turn between them (the chord of an arc s
  // of turn psi is s sinc(psi / 2), at any curvature, a line's included), over
  // sin(theta).
  const D dx = from[0] - to[0];
  const D dy = from[1] - to[1];
  D turn = from[3] - to[3];
  turn.v = toPMPiOf(turn.v);
  const D half = 0.5 * turn;
  const D middle = to[3] + half;
  const D length = ((dx * cosOf(middle)) + (dy * sinOf(middle))) / (sinc(half) * sinOf(from[4]));
  const double lengthByPointVariance = onto(lengthByPoint, lengthByPoint);
  out.length = length.v;
  out.sLength = sqrtOf(o2::gpu::CAMath::Max(propagated(length, length) + lengthByPointVariance, 0.));
  // The decay time's: length mass / p, p = |q| / |q/p|.
  const D momentum = D{.v = state[5] > 0. ? o2::gpu::CAMath::Abs(charge) : -o2::gpu::CAMath::Abs(charge)} / from[5];
  const D ct = (mass * length) / momentum;
  out.ct = ct.v;
  out.sCt = sqrtOf(o2::gpu::CAMath::Max(propagated(ct, ct) + ((mass / momentum.v) * (mass / momentum.v) * lengthByPointVariance), 0.));
  const double sx = state[0] - to[0].v;
  const double sy = state[1] - to[1].v;
  const double sz = state[2] - to[2].v;
  const double helixChord = hypotOf(sx, sy, sz);
  if (chord > 0. && helixChord > 0.) {
    const double along = ((state[0] - point.position[0]) * sx) + ((state[1] - point.position[1]) * sy) + ((state[2] - point.position[2]) * sz);
    out.cosPointing = (length.v < 0. ? -along : along) / (chord * helixChord);
  }
  return out;
}

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_HELIXPOINTING_H_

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

/// \file Propagator.h
/// \brief Exact helix propagation between sensor planes in a uniform Bz.
///
/// A Propagator is configuration and nothing else: field, tolerances and the
/// species hypothesis (mass and |q|).  It is a plain struct so it copies into device constant memory as
/// one object, and every operation on it is a free function.  There are no
/// virtual calls: a field-map propagator later is a different type with the
/// same operations, chosen at compile time.

#ifndef GTRK_TRACKING_PROPAGATOR_H_
#define GTRK_TRACKING_PROPAGATOR_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Tracking/WorkCounters.h"

#include "CommonConstants/MathConstants.h"
#include "CommonConstants/PhysicsConstants.h"
#include "GPUCommonMath.h"
#include "MathUtils/detail/trigonometric.h"

#include <cstdint>
#include <type_traits>

namespace o2::gtrk
{

/// Field, tolerances and the species hypothesis. Copied by value into kernels.
struct Propagator {
  /// Longitudinal field in kGauss, O2's unit: 20 is 2 T.
  Scalar bzKiloGauss = 20.F;

  /// Smallest |normal . direction| at which the bound representation is still
  /// meaningful: at 0.01, about 89.4 degrees, a track crosses a 125 um barrel
  /// sensor over 1.25 cm, still through it; primaries from the diamond's tail
  /// reach 0.04 at the far end of barrel layer 0.
  Scalar minAbsCosIncidence = 0.01F;

  /// The mass hypothesis [GeV], positive: beta for the scattering, and the
  /// energy loss of the fitting stages.
  Scalar massGeV = static_cast<Scalar>(o2::constants::physics::MassPionCharged);

  /// The hypothesis's |q| [e]. The state's q/p is q over p with this q, so
  /// it sets the curvature whatever the charge (the inverse rigidity, as O2's
  /// q/pt); the momentum, which the scattering and the energy loss take, is
  /// |q| / |q/p| (`momentum`).
  Scalar absCharge = 1.F;

  /// Whether the field measures the momentum: not at exactly zero field, where
  /// every track is straight and q/p is assumed (`makeChainSeed`), not fitted
  /// (`startDiffuse`).
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool measuresMomentum() const { return !exactlyEqual(bzKiloGauss, 0.F); }

  /// The momentum [GeV] at \a qOverP under the hypothesis's |q|.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar momentum(Scalar qOverP) const { return absCharge / o2::gpu::GPUCommonMath::Abs(qOverP); }

  /// Mass and |q| of \a species.
  GPUhdi() void setSpecies(Species species)
  {
    massGeV = massOf(species);
    absCharge = absChargeOf(species);
  }

  /// Transverse curvature in 1/cm, in the type of \a qOverP: ExactScalar for
  /// the double plane solve (`propagate`), Scalar for the float navigation.
  ///
  /// kappa = (q/pT) * Bz * B2C, with q/pT = (q/p) / sin(theta). B2C carries
  /// its own sign, which is how the charge convention arrives without being
  /// restated here. At sin(theta) = 1 it is the turn per 3D path length.
  template <typename T>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() T curvature(T qOverP, std::type_identity_t<T> sinTheta) const
  {
    return (qOverP / sinTheta) * static_cast<T>(bzKiloGauss) * static_cast<T>(constants::math::B2C);
  }

  /// The field's curvature per q/pT, Bz * B2C [GeV/cm], in \a T.
  template <typename T = Scalar>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() T fieldScale() const
  {
    return static_cast<T>(bzKiloGauss) * static_cast<T>(constants::math::B2C);
  }
};

/// The circle a state's helix turns on in the transverse plane. In double:
/// centres and radii of up to metres compared to millimetres.
struct HelixCircle {
  double cx = 0.;
  double cy = 0.;
  double radius = 0.;
  double rho = 0.; ///< the signed transverse curvature [1/cm] (`Propagator::curvature`)
  Vec3D point{};   ///< the state's global position [cm]
};

/// The `HelixCircle` of \a state on \a surface in \a prop's field; its centre
/// and radius are not finite at zero curvature.
[[nodiscard]] GPUhdi() HelixCircle helixCircleOf(const Propagator& prop, const BoundTrackState& state, const TrackingSurface& surface)
{
  HelixCircle c;
  surfaceToGlobal(surface, static_cast<ExactScalar>(state.loc0()), static_cast<ExactScalar>(state.loc1()), c.point.data());
  const auto phi = static_cast<double>(state.phi());
  c.rho = prop.curvature(static_cast<ExactScalar>(state.qOverP()), sinOf(static_cast<double>(state.theta())));
  c.cx = c.point[0] - (sinOf(phi) / c.rho);
  c.cy = c.point[1] + (cosOf(phi) / c.rho);
  c.radius = 1. / o2::gpu::GPUCommonMath::Abs(c.rho);
  return c;
}

/// What a propagation did and how far it went.
struct PropagationResult {
  PropagationStatus status = PropagationStatus::kNotFinite;
  Scalar pathLength = 0.F; ///< signed 3D path length [cm]
};

/// The uniform propagator a step is taken with.
///
/// `propagate`, `jacobianAnalytic` and `curvature` only ever see a uniform
/// field. Code above them asks for each step's propagator through these two
/// and hands on what they return. For a `Propagator` that is the propagator
/// itself: both return their argument by reference and look at nothing else,
/// so the default model pays nothing for them. A
/// field-map propagator is a different type and returns a `Propagator` by
/// value, with the step's own Bz.
///
/// The reference they return is the argument's, so a temporary propagator
/// would leave it dangling; the rvalue overloads are deleted for that.
///
/// The step from the chain's measurement \a from to its measurement \a to.
/// It takes indices rather than measurements so that a chain which reads its
/// rows from columns (`RowChain`) is not read for a field that does not look.
template <typename Geometry, typename Chain>
[[nodiscard]] GPUhdi() GPUAlwaysInline() const Propagator& stepPropagator(const Propagator& prop, const Geometry& /*geometry*/, const Chain& /*measurements*/, std::int32_t /*from*/, std::int32_t /*to*/)
{
  // The deleted rvalue overload below covers it; clang-tidy does not see that
  // for a template.
  return prop; // NOLINT(bugprone-return-const-ref-from-parameter)
}
template <typename Geometry, typename Chain>
const Propagator& stepPropagator(const Propagator&& prop, const Geometry& geometry, const Chain& measurements, std::int32_t from, std::int32_t to) = delete;

/// A step from \a point -- a bound state or a measurement -- on \a surface
/// towards a point not known yet: a layer crossing to predict, a candidate
/// cluster to try, the perigee. The point is passed whole, not its
/// coordinates, so the default model reads nothing for it either.
template <typename Point>
[[nodiscard]] GPUhdi() GPUAlwaysInline() const Propagator& pointPropagator(const Propagator& prop, const TrackingSurface& /*surface*/, const Point& /*point*/)
{
  // As for stepPropagator.
  return prop; // NOLINT(bugprone-return-const-ref-from-parameter)
}
template <typename Point>
const Propagator& pointPropagator(const Propagator&& prop, const TrackingSurface& surface, const Point& point) = delete;

namespace detail
{

/// The reference direction the plane solve evaluated, in Scalar as the stored
/// angles. Shared with the Jacobian to avoid evaluating it a second time.
struct PropagationTrig {
  Scalar sinPhi = 0.F;
  Scalar cosPhi = 0.F;
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  /// The direction rotated to the arrival, as the incidence test had it: the
  /// covariance transport reuses it on every backend alike.
  Scalar sinPhiArrival = 0.F;
  Scalar cosPhiArrival = 0.F;
};

/// Displacement of a bound state from the target surface origin.
///
/// Keeping the origin difference separate avoids forming a large global point
/// only to subtract another large global point in the intersection and final
/// projection. Both origins are floats, so their difference is exact, and what
/// the solve then carries is a distance between two sensors rather than a
/// distance from the interaction point.
template <typename T = ExactScalar>
GPUhdi() GPUAlwaysInline() void boundDisplacement(const TrackingSurface& from, const TrackingSurface& to, T loc0, T loc1, T delta[3])
{
  for (std::int32_t i = 0; i < 3; ++i) {
    delta[i] = (static_cast<T>(from.origin[i]) - static_cast<T>(to.origin[i])) + loc0 * static_cast<T>(from.axis0[i]) + loc1 * static_cast<T>(from.axis1[i]);
  }
}

/// Where a crossing displaced from the target by \a fromTarget + (dxy, dz)
/// lands in the target plane, as local coordinates.
template <typename T = ExactScalar>
GPUhdi() GPUAlwaysInline() void crossingLocal(const TrackingSurface& to, const T fromTarget[3], const T dxy[2], T dz, T loc[2])
{
  const T d[3] = {fromTarget[0] + dxy[0], fromTarget[1] + dxy[1], fromTarget[2] + dz};
  loc[0] = T{0};
  loc[1] = T{0};
  for (std::int32_t i = 0; i < 3; ++i) {
    loc[0] += d[i] * static_cast<T>(to.axis0[i]);
    loc[1] += d[i] * static_cast<T>(to.axis1[i]);
  }
}

template <typename T = ExactScalar>
GPUhdi() GPUAlwaysInline() T offCentreSquared(const TrackingSurface& to, const T fromTarget[3], const T dxy[2], T dz)
{
  T loc[2];
  crossingLocal(to, fromTarget, dxy, dz, loc);
  return (loc[0] * loc[0]) + (loc[1] * loc[1]);
}

/// The quantities the plane solve fixes before it picks a path: the start's
/// offset from the target's origin, its direction, the transverse curvature,
/// and the target's stored normal, all in the solve's type.
template <typename Solve>
struct PlaneSolve {
  Solve fromTarget[3];
  Solve normal[3];
  Solve sinPhi;
  Solve cosPhi;
  Solve sinTheta;
  Solve cosTheta;
  Solve kappa;
};

/// The helix at one path length and its gap: the distance from the target's
/// plane along the stored normal (times |n|), zero at a crossing.
template <typename Solve>
struct PlanePoint {
  Solve path = Solve{0};
  Solve psi = Solve{0};
  Solve dxy[2] = {};
  Solve turnSin = Solve{0};
  Solve turnCos = Solve{1};
  Solve gap = Solve{0};
  /// n . d, the gap's derivative in path length: the incidence.
  Solve slope = Solve{0};
};

/// The gap and its slope at a point whose displacement and turn are filled in.
template <typename Solve>
GPUhdi() GPUAlwaysInline() void fillGap(const PlaneSolve<Solve>& p, PlanePoint<Solve>& q)
{
  const Solve delta[3] = {q.dxy[0], q.dxy[1], q.path * p.cosTheta};
  q.gap = Solve{0};
  for (std::int32_t i = 0; i < 3; ++i) {
    q.gap += p.normal[i] * (p.fromTarget[i] + delta[i]);
  }
  const Solve cosArrival = (p.cosPhi * q.turnCos) - (p.sinPhi * q.turnSin);
  const Solve sinArrival = (p.sinPhi * q.turnCos) + (p.cosPhi * q.turnSin);
  q.slope = (p.sinTheta * ((p.normal[0] * cosArrival) + (p.normal[1] * sinArrival))) + (p.normal[2] * p.cosTheta);
}

/// The helix at path length \a path, written as the disc solve writes it.
template <typename Solve>
GPUhdi() GPUAlwaysInline() PlanePoint<Solve> planePointAt(const PlaneSolve<Solve>& p, Solve path)
{
  PlanePoint<Solve> q;
  q.path = path;
  const Solve ell = path * p.sinTheta;
  q.psi = p.kappa * ell;
  auto sA = Solve{0};
  auto sB = Solve{0};
  sincVersine(q.psi, sA, sB);
  q.dxy[0] = ell * ((p.cosPhi * sA) - (p.sinPhi * sB));
  q.dxy[1] = ell * ((p.sinPhi * sA) + (p.cosPhi * sB));
  q.turnSin = q.psi * sA;
  q.turnCos = Solve{1} - (q.psi * sB);
  fillGap(p, q);
  return q;
}

/// The solve's budget along the path, 1e-6 cm (`propagate`'s headroom). The
/// helix moves at unit speed, so it bounds the error of the point as well.
inline constexpr double kPlaneSolveBudget = 1e-6;

/// Finite once narrowed to the stored float, and in the requested direction:
/// the condition the barrel solve's first root is kept on.
template <typename Solve>
GPUhdi() GPUAlwaysInline() bool usableCrossing(const PlanePoint<Solve>& q, PropagationDirection dir)
{
  return isFiniteOf(static_cast<Scalar>(q.path)) && q.path * static_cast<Solve>(static_cast<std::int32_t>(dir)) >= Solve{0};
}

/// Whether the incidence n . d vanishes anywhere for a turn in [-\a turn,
/// \a turn]. Its transverse part sin(theta) (a cos psi + b sin psi), with a
/// (\a normalAhead) and b (\a normalLeft) the transverse normal along the
/// start's direction and its left normal, is extremal at the interval's ends,
/// or at psi = alpha where a >= |n_t| cos(turn) and at alpha + pi where
/// -a >= |n_t| cos(turn), alpha the angle of (a, b).
template <typename Solve>
GPUhdi() bool incidenceVanishesWithin(const PlaneSolve<Solve>& p, Solve normalAhead, Solve normalLeft, Solve turn)
{
  using Math = o2::gpu::GPUCommonMath;
  const auto reach = Math::Min(turn, kPi<Solve>);
  auto sinReach = Solve{0};
  auto cosReach = Solve{1};
  sincosOf(reach, sinReach, cosReach);
  const Solve transverse = hypotOf(normalAhead, normalLeft);
  const Solve atEnd0 = (normalAhead * cosReach) + (normalLeft * sinReach);
  const Solve atEnd1 = (normalAhead * cosReach) - (normalLeft * sinReach);
  const Solve highest = normalAhead >= transverse * cosReach ? transverse : Math::Max(atEnd0, atEnd1);
  const Solve lowest = -normalAhead >= transverse * cosReach ? -transverse : Math::Min(atEnd0, atEnd1);
  const Solve along = p.normal[2] * p.cosTheta;
  const Solve one = (p.sinTheta * lowest) + along;
  const Solve other = (p.sinTheta * highest) + along;
  return Math::Min(one, other) <= Solve{0} && Math::Max(one, other) >= Solve{0};
}

/// Whether the gap changes sign between two points, or vanishes at one: the
/// comparison of signs, not of the product, which underflows.
template <typename Solve>
GPUhdi() GPUAlwaysInline() bool gapChangesSign(const PlanePoint<Solve>& one, const PlanePoint<Solve>& other)
{
  return (one.gap <= Solve{0}) != (other.gap <= Solve{0}) || exactlyEqual(one.gap, Solve{0}) || exactlyEqual(other.gap, Solve{0});
}

/// The crossing between two points whose gaps have opposite signs (or one is
/// zero): bisection to \a tolerance in path or until no representable
/// midpoint is left, then the secant through the bracket's ends. Over a
/// bracket that short the gap is linear to second order, so the secant's point
/// lies on the plane to rounding (a start already on the plane stays there)
/// instead of anywhere within the tolerance; it lies inside the bracket, which
/// holds the crossing, so it keeps the tolerance.
template <typename Solve>
GPUhdi() PlanePoint<Solve> bisectGap(const PlaneSolve<Solve>& p, PlanePoint<Solve> below, PlanePoint<Solve> above, Solve tolerance)
{
  using Math = o2::gpu::GPUCommonMath;
  if (below.gap > above.gap) {
    const PlanePoint<Solve> swap = below;
    below = above;
    above = swap;
  }
  while (below.gap < Solve{0} && above.gap > Solve{0} && Math::Abs(above.path - below.path) > tolerance) {
    const Solve middle = (Solve{0.5} * below.path) + (Solve{0.5} * above.path);
    if (exactlyEqual(middle, below.path) || exactlyEqual(middle, above.path)) {
      break;
    }
    const PlanePoint<Solve> q = planePointAt(p, middle);
    (q.gap <= Solve{0} ? below : above) = q;
  }
  if (below.gap < Solve{0} && above.gap > Solve{0}) {
    const Solve secant = below.path - (below.gap * (above.path - below.path) / (above.gap - below.gap));
    if (secant > Math::Min(below.path, above.path) && secant < Math::Max(below.path, above.path)) {
      return planePointAt(p, secant);
    }
  }
  return Math::Abs(below.gap) <= Math::Abs(above.gap) ? below : above;
}

/// Every crossing in the search interval, and the one `propagate`'s rule takes:
/// the nearest in |path|; if that one is not usable, the nearest usable one,
/// where it lands strictly nearer the target's centre. The search interval is
/// the whole line where the plane is steep against the track (|n_z cos theta|
/// above |sin theta| |n_t|: one crossing, within |gap| / that margin of any
/// point), the straight line's one crossing at zero curvature, and otherwise
/// the principal turn split at the incidence's zeros, each piece monotone with
/// at most one crossing. False where there is none.
template <typename Solve>
GPUhdi() bool crossingByRule(const PlaneSolve<Solve>& p, const TrackingSurface& to, Solve normalAhead, Solve normalLeft, Solve start, PropagationDirection dir, Solve tolerance, PlanePoint<Solve>& out)
{
  using Math = o2::gpu::GPUCommonMath;
  PlanePoint<Solve> crossings[3];
  std::uint32_t found = 0;
  const Solve transverse = hypotOf(normalAhead, normalLeft);
  const Solve kp = p.kappa * p.sinTheta;
  const Solve margin = Math::Abs(p.normal[2] * p.cosTheta) - (Math::Abs(p.sinTheta) * transverse);
  if (margin > Solve{0}) {
    const PlanePoint<Solve> centre = planePointAt(p, start);
    const Solve half = Math::Abs(centre.gap) / margin;
    const PlanePoint<Solve> one = planePointAt(p, start - half);
    const PlanePoint<Solve> other = planePointAt(p, start + half);
    crossings[found++] = exactlyEqual(centre.gap, Solve{0}) ? centre : bisectGap(p, one, other, tolerance);
  } else if (exactlyEqual(kp, Solve{0})) {
    const PlanePoint<Solve> origin = planePointAt(p, Solve{0});
    if (exactlyEqual(origin.slope, Solve{0})) {
      return false; // parallel to the plane: off it, or along it
    }
    crossings[found++] = planePointAt(p, -origin.gap / origin.slope);
  } else {
    if (exactlyEqual(transverse, Solve{0})) {
      return false; // no transverse normal and no n_z cos theta: the gap is constant
    }
    const Solve w = -(p.normal[2] * p.cosTheta) / (p.sinTheta * transverse);
    const Solve alpha = atan2Of(normalLeft, normalAhead);
    const Solve opening = atan2Of(sqrtOf(Math::Max(Solve{0}, Solve{1} - (w * w))), w);
    Solve lower = alpha - opening;
    Solve upper = alpha + opening;
    math_utils::detail::bringToPMPi<Solve>(lower);
    math_utils::detail::bringToPMPi<Solve>(upper);
    if (lower > upper) {
      const Solve swap = lower;
      lower = upper;
      upper = swap;
    }
    Solve ends[4] = {-kPi<Solve>, Solve{0}, Solve{0}, Solve{0}};
    std::uint32_t nEnds = 1;
    if (lower > ends[nEnds - 1] && lower < kPi<Solve>) {
      ends[nEnds++] = lower;
    }
    if (upper > ends[nEnds - 1] && upper < kPi<Solve>) {
      ends[nEnds++] = upper;
    }
    ends[nEnds++] = kPi<Solve>;
    PlanePoint<Solve> previous = planePointAt(p, ends[0] / kp);
    for (std::uint32_t k = 1; k < nEnds; ++k) {
      const PlanePoint<Solve> next = planePointAt(p, ends[k] / kp);
      if (gapChangesSign(previous, next)) {
        const PlanePoint<Solve> c = bisectGap(p, previous, next, tolerance);
        if (found == 0 || !exactlyEqual(c.path, crossings[found - 1].path)) {
          crossings[found++] = c;
        }
      }
      previous = next;
    }
  }
  if (found == 0) {
    return false;
  }
  // Nearer in |path|; at equal |path|, the one in the requested direction.
  const auto wanted = static_cast<Solve>(static_cast<std::int32_t>(dir));
  const auto nearer = [&](std::uint32_t one, std::uint32_t other) {
    const Solve a = Math::Abs(crossings[one].path);
    const Solve b = Math::Abs(crossings[other].path);
    return a < b || (exactlyEqual(a, b) && crossings[one].path * wanted > crossings[other].path * wanted);
  };
  std::uint32_t first = 0;
  for (std::uint32_t k = 1; k < found; ++k) {
    if (nearer(k, first)) {
      first = k;
    }
  }
  std::uint32_t taken = first;
  if (!usableCrossing(crossings[first], dir)) {
    std::int32_t best = -1;
    for (std::uint32_t k = 0; k < found; ++k) {
      if (usableCrossing(crossings[k], dir) && (best < 0 || nearer(k, static_cast<std::uint32_t>(best)))) {
        best = static_cast<std::int32_t>(k);
      }
    }
    if (best >= 0) {
      const auto& candidate = crossings[static_cast<std::uint32_t>(best)];
      if (offCentreSquared<Solve>(to, p.fromTarget, candidate.dxy, candidate.path * p.cosTheta) < offCentreSquared<Solve>(to, p.fromTarget, crossings[first].dxy, crossings[first].path * p.cosTheta)) {
        taken = static_cast<std::uint32_t>(best);
      }
    }
  }
  out = crossings[taken];
  return true;
}

/// The crossing of the plane of the whole stored normal, from a start (the
/// branch's crossing of the part it solves for, its gap filled: `planePointAt`
/// or `fillGap`), to \a tolerance in path
/// (`propagate`: the budget). Where the start certifies Newton's method (16 K |gap| <=
/// slope^2, K = |kp| |sin theta| |n_t| bounding the slope's derivative) it
/// converges quadratically to the only crossing within 4 |gap| / |slope|, with
/// a step count known from the start; that crossing is the rule's when it is
/// usable and no zero of the incidence lies within its own turn, which makes it
/// the nearest. Everything else goes to `crossingByRule`. False where the plane
/// has no crossing.
template <typename Solve>
GPUhdi() bool solveOntoPlane(const PlaneSolve<Solve>& p, const TrackingSurface& to, PropagationDirection dir, bool haveStart, Solve tolerance, PlanePoint<Solve>& q)
{
  using Math = o2::gpu::GPUCommonMath;
  const Solve normalAhead = (p.normal[0] * p.cosPhi) + (p.normal[1] * p.sinPhi);
  const Solve normalLeft = (p.normal[1] * p.cosPhi) - (p.normal[0] * p.sinPhi);
  if (haveStart) {
    const Solve kp = p.kappa * p.sinTheta;
    const Solve lipschitz = Math::Abs(kp) * Math::Abs(p.sinTheta) * hypotOf(normalAhead, normalLeft);
    const Solve slope0 = Math::Abs(q.slope);
    Solve error = Solve{2} * Math::Abs(q.gap) / slope0;
    // Each step shrinks the bound at least fourfold, so a finite bound reaches
    // any positive tolerance; an infinite or NaN one certifies nothing.
    if (slope0 > Solve{0} && isFiniteOf(error) && Solve{16} * lipschitz * Math::Abs(q.gap) <= q.slope * q.slope) {
      const Solve shrink = Solve{4} * lipschitz / (Solve{3} * slope0);
      while (error > tolerance) {
        q = planePointAt(p, q.path - (q.gap / q.slope));
        error = shrink * error * error;
      }
      if (usableCrossing(q, dir) && !incidenceVanishesWithin(p, normalAhead, normalLeft, Math::Abs(kp) * (Math::Abs(q.path) + error))) {
        return true;
      }
    }
  }
  return crossingByRule(p, to, normalAhead, normalLeft, haveStart ? q.path : Solve{0}, dir, tolerance, q);
}

} // namespace detail

/// Advance \a state from the plane it is bound to onto \a to.
///
/// The intersection and the path-length solve run in ExactScalar and narrow on
/// return. The budget is 1 um across a detector reaching |z| = 300 cm, where a
/// float ulp is already 3.05e-5 cm, and the incidence cut admits crossings at
/// |n . d| = 0.01, which turns an error in the distance to the target plane
/// into a hundred times that along it. Ten nanometres of headroom in the solve,
/// 1e-6 cm, is below a float's resolution at this range, with or without an
/// error-free transform, so the solve is where the FP64 goes.
///
/// Everything outside the solve is Scalar, because it either ends up in a float
/// record or only has to clear a tolerance: the final direction, the incidence
/// test, the bounds test. Inputs are taken as finite -- they come from the fit,
/// not from a file -- so only results that can legitimately run away, the
/// second root of a straight track above all, are tested.
///
/// On kOk and kOutOfBounds the state is updated; on every other status it is
/// left untouched, so a caller that ignores the return value cannot silently
/// continue with a meaningless state. kOutOfBounds updates because the bound
/// is reported rather than enforced: a fit may want the intersection, a
/// search will not.
template <typename Solve = ExactScalar>
GPUdi() GPUAlwaysInline() PropagationResult propagate(const Propagator& prop, BoundParameters& state, const TrackingSurface& from, const TrackingSurface& to, PropagationDirection dir, detail::PropagationTrig* referenceTrig = nullptr)
{
  using Math = o2::gpu::GPUCommonMath;
  PropagationResult res;

  const auto phi0 = static_cast<Solve>(state.phi());

  // The stored direction's sines and cosines in Scalar, the angles' own
  // precision (`preciseSincosOf`: the device approximation would be the
  // solve's largest error), then widened for the solve. The helix-closure
  // sweep of testPropagationPrecision.cxx bounds the direction rounding
  // together with the solve and storage error.
  auto sinPhiStored = 0.F;
  auto cosPhiStored = 0.F;
  auto sinThetaStored = 0.F;
  auto cosThetaStored = 0.F;
  preciseSincosOf(state.phi(), sinPhiStored, cosPhiStored);
  preciseSincosOf(state.theta(), sinThetaStored, cosThetaStored);
  const auto sinPhi = static_cast<Solve>(sinPhiStored);
  const auto cosPhi = static_cast<Solve>(cosPhiStored);
  const auto sinTheta = static_cast<Solve>(sinThetaStored);
  const auto cosTheta = static_cast<Solve>(cosThetaStored);

  // A track exactly along the beam has no transverse motion and no bound
  // representation on any plane here.
  if (Math::Abs(sinTheta) < static_cast<Solve>(1e-9)) {
    res.status = PropagationStatus::kNotFinite;
    return res;
  }

  const Solve kappa = prop.curvature(static_cast<Solve>(state.qOverP()), sinTheta);

  Solve fromTarget[3] = {};
  detail::boundDisplacement<Solve>(from, to, static_cast<Solve>(state.loc0()), static_cast<Solve>(state.loc1()), fromTarget);

  // Transverse direction and its left normal; the pair spans the plane the
  // circle lives in.
  const Solve dT[2] = {cosPhi, sinPhi};
  const Solve perp[2] = {-sinPhi, cosPhi};

  const auto nx = static_cast<Solve>(to.normal[0]);
  const auto ny = static_cast<Solve>(to.normal[1]);
  const auto nz = static_cast<Solve>(to.normal[2]);
  const detail::PlaneSolve<Solve> plane{.fromTarget = {fromTarget[0], fromTarget[1], fromTarget[2]}, .normal = {nx, ny, nz}, .sinPhi = sinPhi, .cosPhi = cosPhi, .sinTheta = sinTheta, .cosTheta = cosTheta, .kappa = kappa};

  // Each branch solves for part of the normal: its z part on a disc, its
  // transverse part on a barrel plane. Its crossing, with its gap, starts the
  // solve onto the plane of the whole normal below
  // (`detail::solveOntoPlane`); a branch without a crossing leaves that solve
  // without a start.
  detail::PlanePoint<Solve> crossing;
  bool haveStart = true;

  if (Math::Abs(nz) > Solve{0.5}) {
    // A disc: for the normal's z part, z is linear in path length and the
    // solve is a division. Nothing about the helix enters it.
    if (Math::Abs(cosTheta) < static_cast<Solve>(prop.minAbsCosIncidence)) {
      haveStart = false;
    } else {
      crossing = detail::planePointAt(plane, -fromTarget[2] / cosTheta);
    }
  } else {
    // A barrel sensor: for the normal's transverse part the plane projects to
    // a *line* in the transverse plane while the trajectory projects to a
    // circle. Circle-line intersection is a quadratic, and the whole solve is
    // closed form.
    //
    // Writing the circle as |delta|^2 = 2 delta . e about the start point --
    // rather than about its centre, which runs away as the curvature vanishes
    // -- gives
    //
    //     A mu^2 - 2 B mu + C = 0,   B = dT . n,  C = a (A a - 2 dT . t)
    //
    // in the offset mu along the line, with a the signed distance to the plane
    // and A = kappa |n|^2. Both coefficients stay finite as kappa -> 0, and
    // taking the root in the form C / (B + sign(B) sqrt(D)) removes the
    // cancellation *and* the straight-line special case: at kappa = 0 it
    // collapses exactly to mu = -a (dT.t) / (dT.n).
    const Solve tx = -ny;
    const Solve ty = nx;

    // The stored normal is a float triplet, so its norm is one only to within
    // a float's last bit. Carrying |n|^2 costs one divide and makes the solve
    // exact for the plane as stored, instead of scaling that last bit by the
    // hundredfold a grazing crossing applies to the distance to the plane.
    const Solve normal2 = nx * nx + ny * ny;
    const Solve a = (nx * fromTarget[0] + ny * fromTarget[1]) / normal2;
    const Solve quadratic = kappa * normal2;

    const Solve bCoef = dT[0] * nx + dT[1] * ny;
    const Solve tangent = dT[0] * tx + dT[1] * ty;
    const Solve cCoef = a * (quadratic * a - Solve{2} * tangent);

    // sqrt(D) is the transverse incidence at the crossing, so D cancels only
    // where the circle is tangent to the line -- and there the crossing does
    // not clear minAbsCosIncidence anyway. Inside the accepted band the
    // cancellation is bounded by that cut, 1e-4 of the terms, which leaves a
    // double twelve digits.
    const Solve disc = bCoef * bCoef - quadratic * cCoef;
    // The circle never reaches the line where D < 0: the track curls before
    // the target radius. A fact about the track, not a failure.
    const Solve den = disc < Solve{0} ? Solve{0} : bCoef + (bCoef >= Solve{0} ? Solve{1} : Solve{-1}) * sqrtOf(disc);
    if (disc < Solve{0} || Math::Abs(den) < static_cast<Solve>(1e-30)) {
      haveStart = false;
    }

    // A line cuts the circle twice, and which crossing is the sensor's is a
    // question about the geometry, not about the arithmetic. C / den is the
    // root of smaller magnitude: the stable form, and the right crossing
    // whenever the turn is small. Once the target's normal is far enough from
    // radial at the crossing -- a tilted stave, a cluster away from the module
    // centre -- the two swap, and at a 30 to 100 degree turn between adjacent
    // layers, which is what a 0.3 GeV track makes, the small root becomes a
    // crossing of the plane's infinite extension tens of cm from the sensor.
    //
    // So the small root is tried first and kept whenever it is usable; the
    // second root, den / A, is reached only where the first is not usable at
    // all. As kappa -> 0 the second runs away and stops being finite, which is how
    // the straight line keeps having one solution without a special case; it
    // is also why it is not divided out before it is needed.
    //
    // The second root is taken only when it lands *nearer the target's centre*
    // than the first, which is the diagnosis stated as a condition: the first
    // root is the extension and the second is the sensor. Without that guard
    // it also answers a question the wrong-direction status was right to
    // decline -- a track pointing away from the target reaches it after
    // sweeping most of a circle, 20 to 60 m of path, and no linearisation of
    // that is worth anything.
    //
    // Not addressed by the default: the small root can also be the wrong
    // crossing while still running the right way, in which case nothing is
    // reported and the update simply sees a large residual. A looper's inward
    // refit from its way back onto an outer barrel layer of its way out does
    // exactly that, and fails a step or two later.
    // So: the first root, unless it is not usable and the second lands nearer
    // the centre.
    if (haveStart) {
      auto firstOffCentre = Solve{0};
      for (std::int32_t root = 0; root < 2; ++root) {
        const Solve mu = root == 0 ? cCoef / den : den / quadratic;
        const Solve tryDxy[2] = {-a * nx + mu * tx, -a * ny + mu * ty};

        // Recover the turn from the chord: sin(psi) = kappa (delta . dT) and
        // cos(psi) = 1 - kappa (delta . perp), both exact and both bounded. It
        // is the principal turn, so this holds for |turn| <= pi over one step,
        // well above a turn between adjacent layers.
        const Solve alongD = (tryDxy[0] * dT[0]) + (tryDxy[1] * dT[1]);
        const Solve alongP = (tryDxy[0] * perp[0]) + (tryDxy[1] * perp[1]);
        const Solve trySin = kappa * alongD;
        const Solve tryCos = Solve{1} - kappa * alongP;
        const auto tryPsi = atan2Of(trySin, tryCos);

        // ell = psi / kappa is 0/0 for a straight track; ell = (delta.dT)/sinc(psi)
        // is the same number and is regular there. The quotient is the one to
        // take near zero only: sinc vanishes at a half turn, where psi / kappa
        // is the well-conditioned form.
        const Solve ell = Math::Abs(tryPsi) < static_cast<Solve>(0.01) ? alongD / sinc<Solve>(tryPsi) : tryPsi / kappa;
        const detail::PlanePoint<Solve> tried{.path = ell / sinTheta, .psi = tryPsi, .dxy = {tryDxy[0], tryDxy[1]}, .turnSin = trySin, .turnCos = tryCos};

        const bool usable = detail::usableCrossing(tried, dir);
        bool take = root == 0;
        if (root != 0) {
          take = usable && detail::offCentreSquared<Solve>(to, fromTarget, tryDxy, tried.path * cosTheta) < firstOffCentre;
        }
        if (take) {
          crossing = tried;
        }
        if (root == 0) {
          if (usable) {
            break; // the overwhelming majority: nothing below is reached or paid for
          }
          firstOffCentre = detail::offCentreSquared<Solve>(to, fromTarget, tryDxy, tried.path * cosTheta);
        }
      }
      detail::fillGap(plane, crossing);
    }
  }

  // Onto the plane of the whole stored normal.
  if (!detail::solveOntoPlane(plane, to, dir, haveStart, static_cast<Solve>(detail::kPlaneSolveBudget), crossing)) {
    // No crossing, or none to find: a NaN direction or curvature has no gap
    // that changes sign.
    const bool finite = isFiniteOf(kappa) && isFiniteOf(sinPhi) && isFiniteOf(cosPhi) && isFiniteOf(sinTheta) && isFiniteOf(cosTheta);
    res.status = finite ? PropagationStatus::kNoIntersection : PropagationStatus::kNotFinite;
    return res;
  }
  const Solve path = crossing.path;
  const Solve psi = crossing.psi;
  const Solve dxy[2] = {crossing.dxy[0], crossing.dxy[1]};
  const Solve turnSin = crossing.turnSin;
  const Solve turnCos = crossing.turnCos;

  // Asked as a float, because a float is what gets stored: a double too large
  // to narrow is exactly the case this has to reject.
  if (!isFiniteOf(static_cast<Scalar>(path))) {
    res.status = PropagationStatus::kNotFinite;
    return res;
  }

  const auto wanted = static_cast<Solve>(static_cast<std::int32_t>(dir));
  if (path * wanted < Solve{0}) {
    res.status = PropagationStatus::kWrongDirection;
    res.pathLength = static_cast<Scalar>(path);
    return res;
  }

  // The direction only rotates in azimuth; theta and |p| are invariant in a
  // uniform longitudinal field, which is why neither is recomputed. The turn's
  // sine and cosine came out of the chord, so this is a rotation rather than a
  // second sincos -- and it is asked in Scalar, because the azimuth is stored
  // as one and the incidence only has to clear a tolerance.
  Solve phi1 = phi0 + psi;
  math_utils::detail::bringToPMPi<Solve>(phi1);

  const auto sinTurn = static_cast<Scalar>(turnSin);
  const auto cosTurn = static_cast<Scalar>(turnCos);
  const Scalar sinPhi1 = static_cast<Scalar>(sinPhi) * cosTurn + static_cast<Scalar>(cosPhi) * sinTurn;
  const Scalar cosPhi1 = static_cast<Scalar>(cosPhi) * cosTurn - static_cast<Scalar>(sinPhi) * sinTurn;
  const auto sinThetaF = static_cast<Scalar>(sinTheta);
  const Scalar dir1[3] = {sinThetaF * cosPhi1, sinThetaF * sinPhi1, static_cast<Scalar>(cosTheta)};

  const Scalar cosInc = cosIncidence(to, dir1);
  countWork(WorkCounter::kPropagations);
  if (Math::Abs(cosInc) <= 0.1F) {
    countWork(WorkCounter::kPropagationsGrazing);
  }
  if (Math::Abs(cosInc) < prop.minAbsCosIncidence) {
    res.status = PropagationStatus::kGrazing;
    res.pathLength = static_cast<Scalar>(path);
    return res;
  }

  // Bind to the target plane.  The out-of-plane component is not computed: it
  // is zero to the solve's budget, and checking it at run time would be
  // checking the algebra rather than the data.  testPropagator.cxx checks it
  // instead.
  const Solve d0 = fromTarget[0] + dxy[0];
  const Solve d1 = fromTarget[1] + dxy[1];
  const Solve d2 = fromTarget[2] + path * cosTheta;
  const Solve loc0 = d0 * static_cast<Solve>(to.axis0[0]) + d1 * static_cast<Solve>(to.axis0[1]) + d2 * static_cast<Solve>(to.axis0[2]);
  const Solve loc1 = d0 * static_cast<Solve>(to.axis1[0]) + d1 * static_cast<Solve>(to.axis1[1]) + d2 * static_cast<Solve>(to.axis1[2]);

  // What is about to be stored, asked as floats like the path. A disc's path
  // is finite whatever the azimuth or the curvature, so a NaN in either shows
  // up here first: in the displacement, and so in the bound coordinates, and
  // the incidence test above does not reject a NaN. Every comparison on the
  // way down evaluates false for one, so without this test a NaN state would
  // come back as kOutOfBounds with the NaNs written.
  if (!isFiniteOf(static_cast<Scalar>(loc0)) || !isFiniteOf(static_cast<Scalar>(loc1)) || !isFiniteOf(static_cast<Scalar>(phi1))) {
    res.status = PropagationStatus::kNotFinite;
    return res;
  }

  state.par[kLoc0] = static_cast<Scalar>(loc0);
  state.par[kLoc1] = static_cast<Scalar>(loc1);
  state.par[kPhi] = static_cast<Scalar>(phi1);
  // theta and q/p are untouched on purpose.
  state.surface = to.id;
  state.surfacePhi = to.surfacePhi;

  res.pathLength = static_cast<Scalar>(path);
  res.status = to.bounds.isInside(state.par[kLoc0], state.par[kLoc1]) ? PropagationStatus::kOk : PropagationStatus::kOutOfBounds;
  if (referenceTrig != nullptr) {
    *referenceTrig = {.sinPhi = sinPhiStored, .cosPhi = cosPhiStored, .sinTheta = sinThetaStored, .cosTheta = cosThetaStored, .sinPhiArrival = sinPhi1, .cosPhiArrival = cosPhi1};
  }
  return res;
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_PROPAGATOR_H_

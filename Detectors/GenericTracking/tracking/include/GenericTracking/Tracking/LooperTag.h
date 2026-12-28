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

/// \file LooperTag.h
/// \brief A looper's later pieces found as tracks of their own -- its way
///        back, its later turns -- told from the piece before them, and
///        absorbed into it.
///
/// A charged particle below a few hundred MeV turns back inside the solenoid
/// and crosses the barrel layers again, inward and out, turn after turn; the
/// tracking finds its later pieces as tracks of their own, a way back fitted
/// outward (the charge and the direction wrong) or a later turn a pitch
/// further in z. Two pieces of one particle lie on one helix: a piece's state
/// carried along its helix through the turning points between them lands on
/// the other's.
///
/// After an iteration's join, each of its new tracks is paired with the
/// earlier tracks, the earlier iterations' absorbed pieces (`Ghost`) and the
/// other new tracks:
///  - candidates (`circleOf`, `mayJoin`): the time boxes overlapping, the
///    circles (centre, radius from the inner state) close enough for one
///    particle's -- the later radius between the earlier one less the
///    momentum two turns of the band tables' material take and the earlier
///    one, the centres no further apart than the radii's difference, the
///    dips (|pi/2 - theta|, which a helix keeps and a way back fitted outward
///    keeps reversed) equal, all beyond the circles' errors and the turns'
///    scattering at the run's nSigma; a pair's pieces ordered by momentum,
///    which energy loss only lowers;
///  - the score (`pairScore`): eight carries, the first piece running out
///    (its outward state) or in (its inner state reversed: a way back fitted
///    outward runs against its motion), to the other arriving at its
///    outermost plane (its outward state reversed) or leaving its innermost
///    (its inner state), each order; the carry along the circle through the
///    first's point, tangent to its direction, through the other's, which
///    must pass a turning point (the circle's largest radius or its closest
///    approach to the beam line), in `kTurnSteps` steps with the band tables'
///    material (`chordMaterial`) and Bohr's straggling (`crossTurn`); the
///    chi2 of the four parameters but q/p (whose errors are too small for a
///    turn's loss) against the other's state there; the least of the eight;
///    a carry whose theta alone is beyond the edge's cut is not taken
///    (`beyondByTheta`): the four parameters' chi2 is at least theta's;
///    none for two pieces that both pass one of the frame's vertices whose
///    time box overlaps theirs (`shareVertex`, each perigee's chi2 to it
///    within the iteration's cut for two degrees of freedom): two primaries of
///    one collision, back to back with opposite charges, lie on one circle
///    through the vertex, but one particle passes its production point once
///    and its later turn crosses the beam line a pitch away;
///  - the edge: a pair at or below the iteration's chi2 cut for four degrees
///    of freedom, from the piece of more momentum to the one of less;
///  - the tree: each piece's best incoming edge (the least score, ties to the
///    earlier piece of the lower index) its previous piece; momentum orders
///    the pieces in time, so the edges kept make a forest.
/// Each tree keeps one track: the slot of its first piece where that is an
/// earlier iteration's track, else of its earliest earlier track, else its
/// first piece's; the slot takes the first piece's fit and rows, the others
/// are absorbed -- the iteration's own tracks removed, their rows the kept
/// track's looper legs (`ReferenceRole::kLooperLeg`, outside its fit), their
/// states ghosts for the iterations after. An earlier track that is not the
/// kept slot stays as it is (the store keeps its tracks). A slot's track and
/// its ghosts are separate pieces, so two trees can be kept in one slot (a
/// new first piece before the slot's track, another before one of its
/// ghosts): the slot takes the new first piece of the least index
/// (`SwapClaim`), the others are absorbed into it like later pieces.

#ifndef GTRK_TRACKING_LOOPERTAG_H_
#define GTRK_TRACKING_LOOPERTAG_H_

#include "GenericTracking/Base/Columns.h"
#include "GenericTracking/Base/DenseSolve.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/CovarianceTransport.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LinkMaterial.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/MeasurementUpdate.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TrackFitterUtils.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "GPUCommonAlgorithmCore.h"
#include "GPUCommonMath.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/CpuBackend.h"

#include <functional>
#include <memory>
#include <vector>
#endif

namespace o2::gtrk
{

namespace looper
{

/// A turn's steps along its arc, half before the first turning point it
/// passes, half after: four a half keep a later turn's two turning points.
inline constexpr std::int32_t kTurnSteps = 8;
/// The chords a turn of a candidate's circle is cut in for its material.
inline constexpr std::int32_t kCircleChords = 32;

/// The material of the chord from \a p0 to \a p1 [cm] in the tracking's own
/// tables: each barrel layer's band at the chord's middle azimuth and z, its
/// x/X0 at normal incidence spread over the band's depth by its profile, and
/// each barrel link's gap, its x at normal incidence (path factor 1,
/// `LinkMaterial::atPath`) even across the span its moments put it at
/// (the bands' middles as the gap chord's ends); the chord's path through
/// each radial piece in proportion to its radial extent there (a chord at one
/// radius: all of it). Nothing beyond the outermost band. Into \a x (x/X0)
/// and \a xRho [g/cm^2].
template <DetectorLayout Det>
GPUhdi() void chordMaterial(const LinkMaterial<Det>& material, const Scalar (&p0)[3], const Scalar (&p1)[3], Scalar& x, Scalar& xRho)
{
  const Scalar r0 = sqrtOf((p0[0] * p0[0]) + (p0[1] * p0[1]));
  const Scalar r1 = sqrtOf((p1[0] * p1[0]) + (p1[1] * p1[1]));
  const Scalar low = r0 < r1 ? r0 : r1;
  const Scalar high = r0 < r1 ? r1 : r0;
  const Scalar dx = p1[0] - p0[0];
  const Scalar dy = p1[1] - p0[1];
  const Scalar dz = p1[2] - p0[2];
  const Scalar length = sqrtOf((dx * dx) + (dy * dy) + (dz * dz));
  const Scalar mx = 0.5F * (p0[0] + p1[0]);
  const Scalar my = 0.5F * (p0[1] + p1[1]);
  const Scalar mz = 0.5F * (p0[2] + p1[2]);
  // A chord at one radius takes its whole length at that radius; another its
  // length per cm of radius, times the radial extent of each piece it crosses.
  const bool flat = high - low < 1e-6F;
  const Scalar perRadius = flat ? 0.F : length / (high - low);
  // The radial extent of [a, b] (a < b) the chord crosses.
  const auto overlap = [&](Scalar a, Scalar b) {
    const Scalar top = b < high ? b : high;
    const Scalar bottom = a > low ? a : low;
    return top > bottom ? top - bottom : 0.F;
  };
  x = 0.F;
  xRho = 0.F;
  for (LayerID k = 0; std::cmp_less(k, Detector<Det>::nBarrelLayers); ++k) {
    const auto& depth = material.layerDepth[k];
    const Scalar inner = depth.low;
    const Scalar outer = inner + (1.F / depth.perUnit);
    if (high >= inner && low < outer) {
      // The band's share of x crossed: its profile even within each of its depths.
      const auto& node = material.node(k, mx, my, mz);
      const auto part = [&](std::int32_t j) { return static_cast<Scalar>(node.depth[j + 1]) - static_cast<Scalar>(node.depth[j]); };
      const Scalar perDepth = depth.perUnit * static_cast<Scalar>(kNodeDepths); // depths per cm
      const auto binOf = [](Scalar a) { return a >= static_cast<Scalar>(kNodeDepths) ? kNodeDepths - 1 : static_cast<std::int32_t>(a); };
      Scalar share = 0.F;
      if (flat) {
        if (low >= inner) {
          share = part(binOf((low - inner) * perDepth)) * (1.F / 255.F) * perDepth * length;
        }
      } else {
        const Scalar bottom = low > inner ? low : inner;
        const Scalar top = high < outer ? high : outer;
        if (top > bottom) {
          // In depths of the band: the crossed piece's ends and, in one depth, its extent.
          const Scalar a0 = (bottom - inner) * perDepth;
          const Scalar a1 = (top - inner) * perDepth;
          const std::int32_t j0 = binOf(a0);
          const std::int32_t j1 = binOf(a1);
          const Scalar crossed = j0 == j1 ? part(j0) * (top - bottom) * perDepth
                                          : (part(j0) * (static_cast<Scalar>(j0 + 1) - a0)) + (static_cast<Scalar>(node.depth[j1]) - static_cast<Scalar>(node.depth[j0 + 1])) + (part(j1) * (a1 - static_cast<Scalar>(j1)));
          share = crossed * (1.F / 255.F) * perRadius;
        }
      }
      x += node.x * share;
      xRho += node.xRho * share;
    }
    const auto next = static_cast<LayerID>(k + 1);
    if (!std::cmp_less(next, Detector<Det>::nBarrelLayers) || material.link(k, next) < 0) {
      continue;
    }
    const Scalar gapLow = outer;
    const Scalar gapHigh = material.layerDepth[next].low;
    if (!(gapHigh > gapLow) || high < gapLow || low >= gapHigh) {
      continue;
    }
    const auto gap = LinkMaterial<Det>::atPath(material.gap(material.gapRow(static_cast<std::uint32_t>(material.link(k, next)), mx, my, mz), next, mz), 1.F);
    const Scalar from = material.bandMiddle(k);
    const Scalar to = material.bandMiddle(next);
    const Scalar mean = gap.m1;
    const Scalar variance = gap.m2 - (mean * mean);
    const Scalar spread = sqrtOf(3.F * (variance > 0.F ? variance : 0.F));
    Scalar lo = from + ((to - from) * (mean - spread));
    Scalar hi = from + ((to - from) * (mean + spread));
    lo = lo > gapLow ? lo : gapLow;
    hi = hi < gapHigh ? hi : gapHigh;
    if (!(hi > lo)) {
      lo = gapLow;
      hi = gapHigh;
    }
    // The gap's x per cm of radius over [lo, hi), times the chord's path there.
    const Scalar path = flat ? (low >= lo && low < hi ? length : 0.F) : overlap(lo, hi) * perRadius;
    const Scalar perCm = 1.F / (hi - lo);
    x += gap.x * perCm * path;
    xRho += gap.xRho * perCm * path;
  }
}

/// A turn: the arc of the circle through a state's point, tangent to its
/// direction, through a target point, in the motion's sense, its step
/// boundaries and material per step.
struct Turn {
  // double: angles over a turn and more on circles of up to metres, landing to microns.
  double toApex = 0.; ///< the angle along the motion to the first turning point
  double arc = 0.;    ///< to the target
  Scalar stepX[kTurnSteps]{};
  Scalar stepXRho[kTurnSteps]{};
  Scalar totalX = 0.F;
  /// Each step boundary's point and the cosine and sine of its polar angle
  /// about the centre (`turnPlane`).
  Scalar boundaryX[kTurnSteps + 1]{};
  Scalar boundaryY[kTurnSteps + 1]{};
  Scalar boundaryZ[kTurnSteps + 1]{};
  Scalar boundaryCos[kTurnSteps + 1]{};
  Scalar boundarySin[kTurnSteps + 1]{};
};

/// The angle along \a turn of its step boundary \a j (0 to kTurnSteps).
GPUhdi() double turnBoundary(const Turn& turn, std::int32_t j)
{
  constexpr std::int32_t kHalf = kTurnSteps / 2;
  return j <= kHalf ? turn.toApex * static_cast<double>(j) / static_cast<double>(kHalf) : turn.toApex + ((turn.arc - turn.toApex) * static_cast<double>(j - kHalf) / static_cast<double>(kHalf));
}

/// The plane across \a turn at its step boundary \a j: through its point
/// there, holding the circle's axis, its normal along the motion.
GPUhdi() TrackingSurface turnPlane(const Turn& turn, std::int32_t j)
{
  const Scalar c = turn.boundaryCos[j];
  const Scalar s = turn.boundarySin[j];
  TrackingSurface plane;
  plane.origin[0] = turn.boundaryX[j];
  plane.origin[1] = turn.boundaryY[j];
  plane.origin[2] = turn.boundaryZ[j];
  plane.axis0[0] = c;
  plane.axis0[1] = s;
  plane.axis1[2] = 1.F;
  plane.normal[0] = s;
  plane.normal[1] = -c;
  plane.bounds = {.halfX = std::numeric_limits<Scalar>::max(), .halfY = std::numeric_limits<Scalar>::max()};
  return plane;
}

/// The turn from \a out on \a outPlane to the point \a target on
/// \a targetPlane; false unless both planes are barrel planes and the arc
/// passes a turning point (the circle's largest radius, or its closest
/// approach to the beam line) before the target. Its pitch is \a out's own.
template <DetectorLayout Det>
GPUhdi() bool turnOf(const LinkMaterial<Det>& material, const BoundTrackState& out, const TrackingSurface& outPlane, const double (&target)[3], const TrackingSurface& targetPlane, Turn& turn)
{
  if (!Detector<Det>::isBarrelLayer(outPlane.layer) || !Detector<Det>::isBarrelLayer(targetPlane.layer)) {
    return false;
  }
  Scalar start[3]{};
  surfaceToGlobal(outPlane, out.loc0(), out.loc1(), start);
  // double: a circle of up to metres, its arc's points landing to microns;
  // its angles from float sines and arctangents, whose 1e-7 rad are below a
  // micron along it.
  const auto ax = static_cast<double>(start[0]);
  const auto ay = static_cast<double>(start[1]);
  Scalar sinPhi = 0.F;
  Scalar cosPhi = 0.F;
  sincosOf(out.phi(), sinPhi, cosPhi);
  const auto tx = static_cast<double>(cosPhi);
  const auto ty = static_cast<double>(sinPhi);
  const double nx = -ty;
  const double ny = tx;
  const double dx = ax - target[0];
  const double dy = ay - target[1];
  const double nd = (nx * dx) + (ny * dy);
  if (!(o2::gpu::CAMath::Abs(nd) > 0.)) {
    return false;
  }
  // The circle through a, tangent to t there, and through the target: its centre on a's normal at the signed distance s.
  const double s = -((dx * dx) + (dy * dy)) / (2. * nd);
  const double cx = ax + (s * nx);
  const double cy = ay + (s * ny);
  const double radius = o2::gpu::CAMath::Abs(s);
  const double centre = sqrtOf((cx * cx) + (cy * cy));
  if (!(centre > 0.)) {
    return false;
  }
  const double sense = (((ax - cx) * ty) - ((ay - cy) * tx)) > 0. ? 1. : -1.;
  const auto angleOf = [&](double px, double py) { return static_cast<double>(atan2Of(static_cast<Scalar>(py - cy), static_cast<Scalar>(px - cx))); };
  const double startAngle = angleOf(ax, ay);
  const auto along = [&](double px, double py) {
    double angle = sense * (angleOf(px, py) - startAngle);
    while (angle < 0.) {
      angle += 2. * kPi<double>;
    }
    return angle;
  };
  const double outer = along(cx * (1. + (radius / centre)), cy * (1. + (radius / centre)));
  const double inner = along(cx * (1. - (radius / centre)), cy * (1. - (radius / centre)));
  turn.toApex = outer < inner ? outer : inner;
  turn.arc = along(target[0], target[1]);
  if (!(turn.toApex < turn.arc)) {
    return false;
  }
  const auto startZ = static_cast<double>(start[2]);
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  sincosOf(out.theta(), sinTheta, cosTheta);
  const auto cotTheta = static_cast<double>(cosTheta / sinTheta);
  turn.totalX = 0.F;
  // The boundaries: the start's radius turned by each half's step angle.
  constexpr std::int32_t kHalf = kTurnSteps / 2;
  const double apexStep = sense * turn.toApex / static_cast<double>(kHalf);
  const double targetStep = sense * (turn.arc - turn.toApex) / static_cast<double>(kHalf);
  Scalar apexSinF = 0.F;
  Scalar apexCosF = 0.F;
  Scalar targetSinF = 0.F;
  Scalar targetCosF = 0.F;
  sincosOf(static_cast<Scalar>(apexStep), apexSinF, apexCosF);
  sincosOf(static_cast<Scalar>(targetStep), targetSinF, targetCosF);
  const auto apexCos = static_cast<double>(apexCosF);
  const auto apexSin = static_cast<double>(apexSinF);
  const auto targetCos = static_cast<double>(targetCosF);
  const auto targetSin = static_cast<double>(targetSinF);
  double c = (ax - cx) / radius;
  double sn = (ay - cy) / radius;
  const auto boundary = [&](std::int32_t j, Scalar(&p)[3]) {
    p[0] = static_cast<Scalar>(cx + (radius * c));
    p[1] = static_cast<Scalar>(cy + (radius * sn));
    p[2] = static_cast<Scalar>(startZ + (radius * turnBoundary(turn, j) * cotTheta));
    turn.boundaryX[j] = p[0];
    turn.boundaryY[j] = p[1];
    turn.boundaryZ[j] = p[2];
    turn.boundaryCos[j] = static_cast<Scalar>(c);
    turn.boundarySin[j] = static_cast<Scalar>(sn);
  };
  Scalar p0[3]{};
  Scalar p1[3]{};
  boundary(0, p0);
  for (std::int32_t j = 0; j < kTurnSteps; ++j) {
    const double stepCos = j < kHalf ? apexCos : targetCos;
    const double stepSin = j < kHalf ? apexSin : targetSin;
    const double turned = (c * stepCos) - (sn * stepSin);
    sn = (sn * stepCos) + (c * stepSin);
    c = turned;
    boundary(j + 1, p1);
    chordMaterial(material, p0, p1, turn.stepX[j], turn.stepXRho[j]);
    turn.totalX += turn.stepX[j];
    p0[0] = p1[0];
    p0[1] = p1[1];
    p0[2] = p1[2];
  }
  return true;
}

/// The material of \a turn's steps \a j0 to \a j1 (exclusive) as one step:
/// each step's material even along it, its mean place and spread over the
/// span, and what lies in the span's first half, in the motion's direction.
GPUhdi() LinkStep spanStep(const Turn& turn, std::int32_t j0, std::int32_t j1)
{
  LinkStep step;
  step.found = true;
  const double a = turnBoundary(turn, j0);
  const double width = turnBoundary(turn, j1) - a;
  double before = 0.;
  double first = 0.;
  double second = 0.;
  double xRho = 0.;
  double firstHalf = 0.;
  double firstHalfRho = 0.;
  for (std::int32_t j = j0; j < j1; ++j) {
    const double f0 = width > 0. ? (turnBoundary(turn, j) - a) / width : 0.;
    const double f1 = width > 0. ? (turnBoundary(turn, j + 1) - a) / width : 1.;
    const auto x = static_cast<double>(turn.stepX[j]);
    const auto rho = static_cast<double>(turn.stepXRho[j]);
    const double share = f1 > f0 ? (0.5 - f0) / (f1 - f0) : (f0 < 0.5 ? 1. : 0.);
    const double below = share < 0. ? 0. : (share > 1. ? 1. : share);
    xRho += rho;
    before += x;
    first += x * 0.5 * (f0 + f1);
    second += x * ((f0 * f0) + (f0 * f1) + (f1 * f1)) / 3.;
    firstHalf += x * below;
    firstHalfRho += rho * below;
  }
  step.before = static_cast<Scalar>(before);
  step.xRho = static_cast<Scalar>(xRho);
  step.gapFirstHalf = static_cast<Scalar>(firstHalf);
  step.gapFirstHalfXRho = static_cast<Scalar>(firstHalfRho);
  if (before > 0.) {
    const double mean = first / before;
    const double variance = (second / before) - (mean * mean);
    step.lever = static_cast<Scalar>(1. - mean);
    step.spread = static_cast<Scalar>(variance > 0. ? variance : 0.);
  }
  return step;
}

/// Bohr's variance of q/p from the energy lost over \a xRho [g/cm^2] at
/// \a qOverP (PDG, thick absorbers: xi T_max (1 - beta^2 / 2), silicon's
/// Z/A as `energyLoss` takes it).
GPUhdi() Scalar bohrVarianceQOverP(Scalar qOverP, Scalar massGeV, Scalar absCharge, Scalar xRho)
{
  constexpr Scalar kElectronMass = 0.51099895e-3F; // [GeV]
  const Scalar momentum = absCharge / o2::gpu::CAMath::Abs(qOverP);
  const Scalar energy = sqrtOf((momentum * momentum) + (massGeV * massGeV));
  const Scalar beta2 = (momentum * momentum) / (energy * energy);
  const Scalar xi = 0.5F * kBetheBlochK * kSiliconZOverA * absCharge * absCharge * o2::gpu::CAMath::Abs(xRho) / beta2;
  const Scalar ratio = kElectronMass / massGeV;
  const Scalar gamma = energy / massGeV;
  const Scalar tMax = massGeV < 2.F * kElectronMass ? 0.5F * (energy - massGeV) : 2.F * kElectronMass * (momentum * momentum) / (massGeV * massGeV) / (1.F + (2.F * gamma * ratio) + (ratio * ratio));
  const Scalar perEnergy = energy / (momentum * momentum) * o2::gpu::CAMath::Abs(qOverP);
  return xi * tMax * (1.F - (0.5F * beta2)) * perEnergy * perEnergy;
}

/// One step of a carry: \a state on \a from onto \a to in \a direction with
/// \a step's material, Bohr's straggling in place of O2's
/// (`bohrVarianceQOverP`), its covariance \a factors carried.
template <typename Prop>
GPUhdi() PropagationStatus carryStep(const Prop& prop, const TrackingSurface& from, const TrackingSurface& to, const LinkStep& link, Scalar logX2X0, PropagationDirection direction, BoundTrackState& state, CovarianceFactors& factors)
{
  auto step = detail::stepMaterialOf(link);
  step.nearerLogX2X0 = logX2X0;
  step.fartherLogX2X0 = logX2X0;
  const Scalar leaving = state.theta();
  Scalar lossQOverP = state.qOverP();
  SolenoidJacobian jacobian;
  // A float solve: the carry's chi2 only picks a looper's edges.
  const auto propagated = jacobianAnalytic<Scalar, Scalar>(prop, state, from, to, direction, jacobian, &state);
  if (propagated != PropagationStatus::kOk && propagated != PropagationStatus::kOutOfBounds) {
    return propagated;
  }
  const Scalar momentum = prop.momentum(lossQOverP);
  const Scalar referenceQOverP = lossQOverP;
  StepNoise noise;
  const auto before = scatteringNoise(highlandTheta0(step.nearerX2X0, step.nearerLogX2X0, momentum, prop.massGeV, prop.absCharge), leaving);
  const auto status = detail::stepNoise<false, false>(prop, step, before, direction, jacobian, state, lossQOverP, noise, 1.F);
  if (status != PropagationStatus::kOk) {
    return status;
  }
  noise.qOverPAfter += bohrVarianceQOverP(referenceQOverP, lossMassGeV(prop), prop.absCharge, step.nearerXRho + step.fartherXRho);
  return transportFactors(jacobian, noise, factors) ? PropagationStatus::kOk : PropagationStatus::kNotFinite;
}

/// \a state on \a from carried along \a turn onto \a to: the planes across
/// the arc from the first ahead of it (the first step takes the material of
/// those it passes), each step its own material, then without material onto
/// \a to, or back onto it where it lies behind; Highland's logarithm at the
/// whole arc's x/X0.
template <typename Prop>
GPUhdi() PropagationStatus crossTurn(const Prop& prop, const TrackingSurface& from, const TrackingSurface& to, const Turn& turn, BoundTrackState& state, CovarianceFactors& factors)
{
  std::int32_t first = kTurnSteps + 1;
  for (std::int32_t j = 1; j <= kTurnSteps; ++j) {
    BoundParameters trial = static_cast<const BoundParameters&>(state); // the parameters alone
    if (propagate<Scalar>(prop, trial, from, turnPlane(turn, j), PropagationDirection::kForward).status != PropagationStatus::kWrongDirection) {
      first = j;
      break;
    }
  }
  LinkStep rest{};
  TrackingSurface at = from;
  if (first > kTurnSteps) {
    rest = spanStep(turn, 0, kTurnSteps);
  } else {
    TrackingSurface next = turnPlane(turn, first);
    if (const auto status = carryStep(prop, at, next, spanStep(turn, 0, first), turn.totalX, PropagationDirection::kForward, state, factors); status != PropagationStatus::kOk) {
      return status;
    }
    at = next;
    for (std::int32_t j = first; j < kTurnSteps; ++j) {
      next = turnPlane(turn, j + 1);
      if (const auto status = carryStep(prop, at, next, spanStep(turn, j, j + 1), turn.totalX, PropagationDirection::kForward, state, factors); status != PropagationStatus::kOk) {
        return status;
      }
      at = next;
    }
  }
  const BoundTrackState arcEnd = state;
  const CovarianceFactors arcFactors = factors;
  auto status = carryStep(prop, at, to, rest, turn.totalX, PropagationDirection::kForward, state, factors);
  if (status == PropagationStatus::kWrongDirection) {
    state = arcEnd;
    factors = arcFactors;
    status = carryStep(prop, at, to, rest, turn.totalX, PropagationDirection::kBackward, state, factors);
  }
  return status;
}

/// \a state reversed on its plane (the surface's axes do not depend on the
/// direction): phi + pi, pi - theta, -q/p, theta's and q/p's rows and
/// columns of the covariance negated.
GPUhdi() BoundTrackState reversed(BoundTrackState state)
{
  Scalar phi = state.phi() + kPi<Scalar>;
  phi -= phi > kPi<Scalar> ? 2.F * kPi<Scalar> : 0.F;
  state.par[kPhi] = phi;
  state.par[kTheta] = kPi<Scalar> - state.theta();
  state.par[kQOverP] = -state.qOverP();
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    for (std::uint32_t j = 0; j <= i; ++j) {
      if ((i >= kTheta) != (j >= kTheta)) {
        state.covAt(i, j) = -state.covAt(i, j);
      }
    }
  }
  return state;
}

/// The chi2 of \a carried against \a target on one plane over loc0, loc1,
/// phi, theta with both covariances; infinite where singular.
GPUhdi() Scalar positionChi2(const BoundTrackState& carried, const BoundTrackState& target)
{
  constexpr std::integral_constant<std::uint32_t, 4> kSize{};
  // double: the 4 x 4 solve of a sum whose position and angle variances span eight decades.
  double m[kSize * kSize]{};
  double r[kSize]{};
  for (std::uint32_t i = 0; i < kSize; ++i) {
    r[i] = static_cast<double>(carried.par[i]) - static_cast<double>(target.par[i]);
    for (std::uint32_t j = 0; j <= i; ++j) {
      m[(i * kSize) + j] = static_cast<double>(carried.covAt(i, j)) + static_cast<double>(target.covAt(i, j));
    }
  }
  r[kPhi] = toPMPiOf(r[kPhi]);
  const dense::MatrixView<double> lower{.data = m, .stride = kSize};
  if (!dense::choleskyFactor(lower, kSize)) {
    return std::numeric_limits<Scalar>::max();
  }
  dense::forwardSolve(lower, kSize, r);
  return static_cast<Scalar>((r[0] * r[0]) + (r[1] * r[1]) + (r[2] * r[2]) + (r[3] * r[3]));
}

/// Whether the carry of \a state along \a turn onto \a target is beyond
/// \a gate by theta alone. The carry keeps theta (a solenoid's helix) and
/// adds to its variance each step's theta0^2 (`carryStep`), Highland's at the
/// arc's whole x/X0 for every step, at the momentum the step starts with:
/// together at most Highland's over the whole arc at the momentum the arc's
/// whole loss leaves. Theta's chi2 with those variances is at most the
/// four parameters' (`positionChi2`), a quadratic form's at least its one
/// variable's own.
template <typename Prop>
GPUhdi() bool beyondByTheta(const Prop& prop, const Turn& turn, const BoundTrackState& state, const BoundTrackState& target, Scalar gate)
{
  const Scalar dTheta = state.theta() - target.theta();
  const Scalar measured = state.covAt(kTheta, kTheta) + target.covAt(kTheta, kTheta);
  if (!((dTheta * dTheta) > gate * measured)) {
    return false;
  }
  Scalar xRho = 0.F;
  for (const Scalar step : turn.stepXRho) {
    xRho += step;
  }
  const auto lost = energyLoss(state.qOverP(), prop.massGeV, prop.absCharge, -xRho);
  if (!lost.ok) {
    return false;
  }
  const Scalar theta0 = highlandTheta0(turn.totalX, turn.totalX, prop.momentum(state.qOverP() * lost.momentumScale), prop.massGeV, prop.absCharge);
  return (dTheta * dTheta) > gate * (measured + (theta0 * theta0));
}

/// A piece's states: inner and outward, both on their planes.
struct PieceStates {
  BoundTrackState inner;
  BoundTrackState outward;
};

/// The chi2 of carry \a k (0-7) between the pieces \a a and \a b (the
/// file's description): even k from \a a to \a b, odd the reverse, variant
/// k / 2; the largest Scalar where the carry does not reach or its theta
/// alone puts it beyond \a gate (`beyondByTheta`).
template <DetectorLayout Det, typename Prop>
GPUhdi() Scalar carryScore(const TrackingGeometry<Det>& geometry, const Prop& prop, const PieceStates& a, const PieceStates& b, std::int32_t k, Scalar gate)
{
  const PieceStates& from = (k & 1) == 0 ? a : b;
  const PieceStates& to = (k & 1) == 0 ? b : a;
  const std::int32_t variant = k / 2;
  const bool fromOut = variant == 0 || variant == 2;
  const bool toOut = variant == 0 || variant == 3;
  BoundTrackState state = fromOut ? from.outward : reversed(from.inner);
  const BoundTrackState target = toOut ? reversed(to.outward) : to.inner;
  const auto outPlane = geometry.planeOf(state);
  const auto targetPlane = geometry.planeOf(target);
  Scalar point[3]{};
  surfaceToGlobal(targetPlane, target.loc0(), target.loc1(), point);
  const double targetPoint[3]{static_cast<double>(point[0]), static_cast<double>(point[1]), static_cast<double>(point[2])};
  Turn turn;
  if (!turnOf(geometry.material(), state, outPlane, targetPoint, targetPlane, turn) || beyondByTheta(prop, turn, state, target, gate)) {
    return std::numeric_limits<Scalar>::max();
  }
  auto factors = factorCovariance(state.cov);
  if (crossTurn(prop, outPlane, targetPlane, turn, state, factors) != PropagationStatus::kOk) {
    return std::numeric_limits<Scalar>::max();
  }
  covarianceFromFactors(factors, state.cov);
  return positionChi2(state, target);
}

/// The least chi2 over the eight carries between the pieces \a a and \a b,
/// those beyond \a gate by theta alone not taken; the largest Scalar where
/// none passes.
template <DetectorLayout Det, typename Prop>
GPUhdi() Scalar pairScore(const TrackingGeometry<Det>& geometry, const Prop& prop, const PieceStates& a, const PieceStates& b, Scalar gate)
{
  Scalar best = std::numeric_limits<Scalar>::max();
  for (std::int32_t k = 0; k < 8; ++k) {
    const Scalar chi2 = carryScore(geometry, prop, a, b, k, gate);
    best = chi2 < best ? chi2 : best;
  }
  return best;
}

/// A piece's impact on the beam line: the transverse distance d0 and z0 at
/// its inner state's helix's closest approach (its perigee plane,
/// `carryToBeamLine`), their covariance from the state's and the scattering
/// between the beam and the state's surface (`beamScattering`); not ok where
/// the propagation fails.
struct Perigee {
  Scalar d0 = 0.F;
  Scalar z0 = 0.F;
  Scalar var00 = 0.F;
  Scalar var01 = 0.F;
  Scalar var11 = 0.F;
  bool ok = false;
};

/// \a s's perigee about the beam line at (\a beamX, \a beamY).
template <DetectorLayout Det>
GPUdi() Perigee perigeeOf(const TrackingGeometry<Det>& geometry, const Propagator& prop, Scalar beamX, Scalar beamY, const BoundTrackState& s)
{
  Perigee p;
  const auto surface = geometry.planeOf(s);
  Scalar point[3]{};
  surfaceToGlobal(surface, s.loc0(), s.loc1(), point);
  const Scalar x = point[0] - beamX;
  const Scalar y = point[1] - beamY;
  const PairPoint innermost{.x = x, .y = y, .z = point[2], .r = sqrtOf((x * x) + (y * y))};
  const auto carry = carryToBeamLine(prop, geometry.material(), beamX, beamY, surface, innermost, s);
  if (!carry.ok) {
    return p;
  }
  const auto& jacobian = carry.jacobian;
  Scalar c0[kNBoundParams]{};
  Scalar c1[kNBoundParams]{};
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    for (std::uint32_t j = 0; j < kNBoundParams; ++j) {
      c0[i] += s.covAt(i, j) * jacobian.loc0[j];
      c1[i] += s.covAt(i, j) * jacobian.loc1[j];
    }
  }
  for (std::int32_t i = 0; i < kNBoundParams; ++i) {
    p.var00 += jacobian.loc0[i] * c0[i];
    p.var01 += jacobian.loc0[i] * c1[i];
    p.var11 += jacobian.loc1[i] * c1[i];
  }
  const Scalar sinTheta = sinOf(s.theta());
  // A kink at transverse distance r from the beam moves d0 by r theta / sin(theta) and z0 by r theta / sin^2(theta).
  p.d0 = carry.predicted.loc0();
  p.z0 = carry.predicted.loc1();
  p.var00 += carry.scattering;
  p.var11 += carry.scattering / (sinTheta * sinTheta);
  p.ok = isFiniteOf(p.d0) && isFiniteOf(p.z0);
  return p;
}

/// Whether \a p is compatible with \a vertex, on the beam line: the chi2 of
/// (d0, z0 - z), the vertex's transverse and longitudinal variances added,
/// within \a gate (two degrees of freedom).
GPUhdi() bool nearVertex(const Perigee& p, const SeedingVertex& vertex, Scalar gate)
{
  const Scalar a = p.var00 + vertex.varTransverse;
  const Scalar b = p.var01;
  const Scalar c = p.var11 + vertex.varZ;
  const Scalar det = (a * c) - (b * b);
  if (!(det > 0.F)) {
    return false;
  }
  const Scalar r0 = p.d0;
  const Scalar r1 = p.z0 - vertex.z;
  return (c * r0 * r0) - (2.F * b * r0 * r1) + (a * r1 * r1) <= gate * det;
}

/// The frame's vertices for the vertex test: sorted by their boxes' starts,
/// the widest box's width.
struct Vertices {
  const SeedingVertex* vertices = nullptr;
  std::uint32_t count = 0U;
  std::uint32_t widestPS = 0U;
  Scalar gate = 0.F; ///< the iteration's chi2 for two degrees of freedom
};

/// Whether one vertex of \a vertices whose time box overlaps both pieces'
/// boxes is compatible with both perigees: two primaries of one collision.
/// One particle cannot be that: it passes its production point once, and a
/// later turn crosses the beam line a turn's pitch away.
GPUhdi() bool shareVertex(const Vertices& vertices, const Perigee& a, const TimeEstPS& aBox, const Perigee& b, const TimeEstPS& bBox)
{
  if (!a.ok || !b.ok || !aBox.isCompatible(bBox)) {
    return false;
  }
  TimeEstPS both = aBox;
  both += bBox;
  const auto lo = both.lower();
  const auto hi = both.upper();
  // The first vertex that can reach lo: its start at lo less the widest box or later.
  const auto from = lo > vertices.widestPS ? lo - vertices.widestPS : 0U;
  const auto first = o2::gpu::CAAlgo::partitionPoint(0U, vertices.count, [&](std::uint32_t k) { return vertices.vertices[k].timePS < from; });
  for (auto k = first; k < vertices.count && vertices.vertices[k].timePS < hi; ++k) {
    const auto& vertex = vertices.vertices[k];
    if (vertex.timePS < lo && lo - vertex.timePS >= vertex.widthPS) {
      continue;
    }
    if (nearVertex(a, vertex, vertices.gate) && nearVertex(b, vertex, vertices.gate)) {
      return true;
    }
  }
  return false;
}

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host's, not in a kernel unit
/// The widest time box [ps] of \a items, each one's width \a width(item):
/// the frame's vertices, the pool's pieces.
template <typename Range, typename Width>
[[nodiscard]] std::uint32_t widestBox(const Range& items, const Width& width)
{
  std::uint32_t widest = 0U;
  for (const auto& item : items) {
    widest = std::max(widest, std::uint32_t{std::invoke(width, item)});
  }
  return widest;
}
#endif

/// A candidate piece's circle from its inner state, its errors, and what two
/// turns of the band tables' material along it do: the radius's fractional
/// loss and R theta0.
struct Circle {
  Scalar cx = 0.F;
  Scalar cy = 0.F;
  Scalar radius = 0.F;
  Scalar sigmaRadius = 0.F;
  Scalar sigmaCentre = 0.F;
  Scalar momentum = 0.F;
  Scalar dip = 0.F;      ///< |pi/2 - theta|
  Scalar sigmaDip = 0.F; ///< theta's error
  Scalar lostFraction = 1.F;
  Scalar scattering = 0.F;
  TimeEstPS box; ///< the piece's time box [ps]
  bool ok = false;
};

template <DetectorLayout Det>
GPUhdi() Circle circleOf(const TrackingGeometry<Det>& geometry, const Propagator& prop, const BoundTrackState& s, std::uint32_t timePS, std::uint32_t widthPS)
{
  Circle c;
  c.box = {.start = timePS, .width = widthPS};
  const auto helix = helixCircleOf(prop, s, geometry.planeOf(s));
  if (!(o2::gpu::CAMath::Abs(helix.rho) > 0.)) {
    return c;
  }
  c.radius = static_cast<Scalar>(helix.radius);
  c.cx = static_cast<Scalar>(helix.cx);
  c.cy = static_cast<Scalar>(helix.cy);
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  sincosOf(s.theta(), sinTheta, cosTheta);
  // rho goes with (q/p) / sin(theta): its relative variance from q/p's and theta's.
  const Scalar qp = s.qOverP();
  const Scalar cot = cosTheta / sinTheta;
  const Scalar relative2 = (s.covAt(kQOverP, kQOverP) / (qp * qp)) + (cot * cot * s.covAt(kTheta, kTheta)) - (2.F * cot * s.covAt(kQOverP, kTheta) / qp);
  const Scalar relative = relative2 > 0.F ? relative2 : 0.F;
  c.sigmaRadius = c.radius * sqrtOf(relative);
  c.sigmaCentre = c.radius * sqrtOf(relative + s.covAt(kPhi, kPhi));
  c.momentum = prop.momentum(s.qOverP());
  c.dip = o2::gpu::CAMath::Abs(s.theta() - (0.5F * kPi<Scalar>));
  c.sigmaDip = sqrtOf(s.covAt(kTheta, kTheta));
  // Two turns' material along the circle at the state's z: one turn's chords,
  // each end the last one's radius turned by a chord's angle.
  Scalar chordSin = 0.F;
  Scalar chordCos = 0.F;
  sincosOf(2.F * kPi<Scalar> / static_cast<Scalar>(kCircleChords), chordSin, chordCos);
  Scalar u = 1.F;
  Scalar v = 0.F;
  const auto z = static_cast<Scalar>(helix.point[2]);
  Scalar p0[3]{c.cx + c.radius, c.cy, z};
  Scalar p1[3]{0.F, 0.F, z};
  Scalar turnX = 0.F;
  Scalar turnXRho = 0.F;
  for (std::int32_t k = 0; k < kCircleChords; ++k) {
    const Scalar turned = (u * chordCos) - (v * chordSin);
    v = (v * chordCos) + (u * chordSin);
    u = turned;
    p1[0] = c.cx + (c.radius * u);
    p1[1] = c.cy + (c.radius * v);
    Scalar x = 0.F;
    Scalar xr = 0.F;
    chordMaterial(geometry.material(), p0, p1, x, xr);
    turnX += x;
    turnXRho += xr;
    p0[0] = p1[0];
    p0[1] = p1[1];
  }
  const Scalar twoTurns = 2.F / sinTheta;
  const Scalar x2X0 = twoTurns * turnX;
  const Scalar xRho = twoTurns * turnXRho;
  const auto lost = energyLoss(s.qOverP(), prop.massGeV, prop.absCharge, -xRho);
  c.lostFraction = lost.ok ? 1.F - (1.F / lost.momentumScale) : 1.F;
  c.scattering = c.radius * highlandTheta0(x2X0, x2X0, c.momentum, prop.massGeV, prop.absCharge);
  c.ok = isFiniteOf(c.cx) && isFiniteOf(c.cy) && isFiniteOf(c.sigmaCentre) && c.momentum > 0.F;
  return c;
}

/// Whether the circles \a a and \a b may be one particle's (the file's
/// description) at \a nSigma; their time boxes overlap.
GPUhdi() bool mayJoin(const Circle& a, const Circle& b, Scalar nSigma)
{
  if (!a.ok || !b.ok || !a.box.isCompatible(b.box)) {
    return false;
  }
  const Circle& early = a.momentum >= b.momentum ? a : b;
  const Circle& later = a.momentum >= b.momentum ? b : a;
  const Scalar sigmaR = sqrtOf((early.sigmaRadius * early.sigmaRadius) + (later.sigmaRadius * later.sigmaRadius));
  if (later.radius > early.radius + (nSigma * sigmaR) || later.radius < (early.radius * (1.F - early.lostFraction)) - (nSigma * sigmaR)) {
    return false;
  }
  // Two turns' theta0: the scattering's R theta0 over R.
  const Scalar theta0 = early.scattering / early.radius;
  const Scalar sigmaDip = sqrtOf((a.sigmaDip * a.sigmaDip) + (b.sigmaDip * b.sigmaDip) + (theta0 * theta0));
  if (o2::gpu::CAMath::Abs(a.dip - b.dip) > nSigma * sigmaDip) {
    return false;
  }
  const Scalar spread = sqrtOf((early.sigmaCentre * early.sigmaCentre) + (later.sigmaCentre * later.sigmaCentre) + (early.scattering * early.scattering));
  const Scalar dx = a.cx - b.cx;
  const Scalar dy = a.cy - b.cy;
  const Scalar shrink = early.radius - later.radius;
  return sqrtOf((dx * dx) + (dy * dy)) <= (shrink > 0.F ? shrink : 0.F) + (nSigma * spread);
}

/// A candidate pair: a new track (its offset from the iteration's first) and
/// another pool entry (a track or, after the tracks, a ghost).
struct PairCandidate {
  template <template <class> class C>
  struct RecordT {
    // NOLINTNEXTLINE(readability-identifier-naming): the columns are named after the fields
    MEMLAYOUT_APPLY(RecordT, track, other)
    C<std::uint32_t> track;
    C<std::uint32_t> other;
  };
};

/// An absorbed piece kept for the iterations after: its states, its time
/// box, and the track that took it.
struct GhostColumns {
  template <template <class> class C>
  struct RecordT {
    // NOLINTNEXTLINE(readability-identifier-naming): the columns are named after the fields
    MEMLAYOUT_APPLY(RecordT, inner, outward, timePS, widthPS, survivor)
    C<BoundTrackState> inner;
    C<BoundTrackState> outward;
    C<std::uint32_t> timePS;
    C<std::uint32_t> widthPS;
    C<std::uint32_t> survivor;
  };
};

/// The rows the kept tracks hold as looper legs (`ReferenceRole::kLooperLeg`)
/// as columns, a `TrackRow` each.
struct LegColumns {
  template <template <class> class C>
  struct RecordT {
    // NOLINTNEXTLINE(readability-identifier-naming): the columns are named after the fields
    MEMLAYOUT_APPLY(RecordT, track, row)
    C<std::uint32_t> track;
    C<std::uint32_t> row;
  };
};

/// The pool: the \a trackCount tracks of \a tracks (TrackOf columns), then
/// the ghosts of \a ghosts.
template <typename Tracks, typename Ghosts>
struct Pool {
  Tracks tracks;
  Ghosts ghosts;
  std::uint32_t trackCount = 0U;
  [[nodiscard]] GPUhdi() BoundTrackState inner(std::uint32_t at) const { return at < trackCount ? BoundTrackState{tracks.state[at]} : BoundTrackState{ghosts.inner[at - trackCount]}; }
  [[nodiscard]] GPUhdi() BoundTrackState outward(std::uint32_t at) const { return at < trackCount ? BoundTrackState{tracks.outwardState[at]} : BoundTrackState{ghosts.outward[at - trackCount]}; }
  [[nodiscard]] GPUhdi() std::uint32_t timePS(std::uint32_t at) const { return at < trackCount ? tracks.timePS[at] : ghosts.timePS[at - trackCount]; }
  [[nodiscard]] GPUhdi() std::uint32_t widthPS(std::uint32_t at) const { return at < trackCount ? tracks.widthPS[at] : ghosts.widthPS[at - trackCount]; }
  /// The track an entry stands for: itself, or a ghost's survivor.
  [[nodiscard]] GPUhdi() std::uint32_t slot(std::uint32_t at) const { return at < trackCount ? at : ghosts.survivor[at - trackCount]; }
  [[nodiscard]] GPUhdi() PieceStates states(std::uint32_t at) const { return PieceStates{.inner = inner(at), .outward = outward(at)}; }
};

/// Every pool entry's circle (`circleOf`), its perigee (`perigeeOf`) and its
/// key for the time order.
template <DetectorLayout Det, typename P>
struct CircleOf {
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  P pool;
  Scalar beamX = 0.F;
  Scalar beamY = 0.F;
  Circle* circles = nullptr;
  Perigee* perigees = nullptr;
  std::uint32_t* starts = nullptr;
  std::uint32_t* indices = nullptr;
  GPUhdi() void operator()(std::uint32_t at) const
  {
    circles[at] = circleOf(*geometry, propagator, pool.inner(at), pool.timePS(at), pool.widthPS(at));
    perigees[at] = perigeeOf(*geometry, propagator, beamX, beamY, pool.inner(at));
    starts[at] = circles[at].box.start;
    indices[at] = at;
  }
};

/// A new track's candidates (the file's description): the pool entries, by
/// their boxes' starts (\a order, \a starts sorted), from its start less the
/// widest box to its end, but itself and the new tracks of a lower index
/// (they found it); each a `PairCandidate`, in the time order.
struct Find {
  using Record = PairCandidate::template RecordT<memlayout::value>;
  const Circle* circles = nullptr;
  const std::uint32_t* order = nullptr;
  const std::uint32_t* starts = nullptr;
  std::uint32_t poolSize = 0U;
  std::uint32_t earlier = 0U;    ///< the iteration's first track
  std::uint32_t trackCount = 0U; ///< the tracks; the ghosts after them
  std::uint32_t widest = 0U;     ///< the widest time box in the pool [ps]
  Scalar nSigma = 0.F;
  template <typename Emitter>
  GPUhdi() void operator()(std::uint32_t at, Emitter& emitter) const
  {
    const auto self = earlier + at;
    const Circle& mine = circles[self];
    if (!mine.ok) {
      return;
    }
    const std::uint32_t lowest = mine.box.start > widest ? mine.box.start - widest : 0U;
    const auto first = o2::gpu::CAAlgo::partitionPoint(0U, poolSize, [&](std::uint32_t k) { return starts[k] < lowest; });
    for (std::uint32_t k = first; k < poolSize && starts[k] < mine.box.upper(); ++k) {
      const auto other = order[k];
      if (other == self || (other >= earlier && other < trackCount && other < self)) {
        continue;
      }
      if (mayJoin(mine, circles[other], nSigma)) {
        emitter.emit(Record{.track = at, .other = other});
      }
    }
  }
};

/// Each candidate pair's score (`pairScore`) at the edge's \a gate; none
/// (the largest Scalar) for two pieces that share a vertex (`shareVertex`).
template <DetectorLayout Det, typename P>
struct Score {
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  P pool;
  std::uint32_t earlier = 0U;
  const std::uint32_t* tracks = nullptr;
  const std::uint32_t* others = nullptr;
  const Circle* circles = nullptr;
  const Perigee* perigees = nullptr;
  Vertices vertices;
  Scalar gate = 0.F; ///< the edge's chi2 for four degrees of freedom
  Scalar* scores = nullptr;
  GPUhdi() void operator()(std::uint32_t i) const
  {
    const auto a = earlier + tracks[i];
    const auto b = others[i];
    scores[i] = shareVertex(vertices, perigees[a], circles[a].box, perigees[b], circles[b].box) ? std::numeric_limits<Scalar>::max() : pairScore(*geometry, propagator, pool.states(a), pool.states(b), gate);
  }
};

/// Whether a pair is an edge: its score at or below the gate.
struct IsEdge {
  const Scalar* scores = nullptr;
  Scalar gate = 0.F;
  [[nodiscard]] GPUhdi() bool operator()(std::uint32_t i) const { return scores[i] <= gate; }
};

/// Each edge (\a edges, pair indices) its key -- the later piece above the
/// score's order (`orderedBits`) -- and its earlier piece: the piece of more
/// momentum, ties to the lower index.
struct EdgeKeys {
  const Circle* circles = nullptr;
  std::uint32_t earlier = 0U;
  const std::uint32_t* tracks = nullptr;
  const std::uint32_t* others = nullptr;
  const Scalar* scores = nullptr;
  const std::uint32_t* edges = nullptr;
  std::uint64_t* keys = nullptr;
  std::uint32_t* early = nullptr;
  GPUhdi() void operator()(std::uint32_t k) const
  {
    const auto i = edges[k];
    const auto a = earlier + tracks[i];
    const auto b = others[i];
    const bool aFirst = circles[a].momentum > circles[b].momentum || (!(circles[b].momentum > circles[a].momentum) && a < b);
    keys[k] = (std::uint64_t{aFirst ? b : a} << 32U) | orderedBits(scores[i]);
    early[k] = aFirst ? a : b;
  }
};

/// Each later piece's previous one: at the first edge of its run in the
/// edges sorted by key, the least score; among the edges of that score (the
/// same key, next to it) the earlier piece of the lowest index.
struct FirstOfLater {
  const std::uint64_t* keys = nullptr;
  const std::uint32_t* early = nullptr;
  std::uint32_t count = 0U; ///< the edges
  std::uint32_t* previous = nullptr;
  std::uint8_t* hasChild = nullptr;
  GPUhdi() void operator()(std::uint32_t k) const
  {
    const auto later = static_cast<std::uint32_t>(keys[k] >> 32U);
    if (k == 0U || static_cast<std::uint32_t>(keys[k - 1U] >> 32U) != later) {
      std::uint32_t best = early[k];
      for (std::uint32_t tied = k + 1U; tied < count && keys[tied] == keys[k]; ++tied) {
        best = early[tied] < best ? early[tied] : best;
      }
      previous[later] = best;
      hasChild[best] = 1U;
    }
  }
};

/// The pointer jumping's start: each entry's previous, or itself.
struct JumpStart {
  const std::uint32_t* previous = nullptr;
  std::uint32_t* root = nullptr;
  GPUhdi() void operator()(std::uint32_t at) const { root[at] = previous[at] == kNoIndex ? at : previous[at]; }
};
/// One round: each entry's root's root.
struct Jump {
  const std::uint32_t* from = nullptr;
  std::uint32_t* to = nullptr;
  GPUhdi() void operator()(std::uint32_t at) const { to[at] = from[from[at]]; }
};

/// Each tree's kept slot, by its root: an earlier track's or a ghost's root
/// its own slot; a new root (`KeptRoot` after `KeptMin`, the minimum over the
/// tree's earlier tracks and ghosts) itself.
template <typename P>
struct KeptStart {
  const std::uint32_t* previous = nullptr;
  const std::uint8_t* hasChild = nullptr;
  P pool;
  std::uint32_t earlier = 0U;
  std::uint32_t* kept = nullptr;
  GPUhdi() void operator()(std::uint32_t at) const
  {
    const bool root = previous[at] == kNoIndex && hasChild[at] != 0U;
    kept[at] = root && (at < earlier || at >= pool.trackCount) ? pool.slot(at) : kNoIndex;
  }
};
/// A new root's tree kept in the least slot of its earlier tracks and ghosts:
/// each member's slot into its root's, an atomic minimum.
template <typename P>
struct KeptMin {
  const std::uint32_t* previous = nullptr;
  const std::uint32_t* root = nullptr;
  P pool;
  std::uint32_t earlier = 0U;
  std::uint32_t* kept = nullptr;
  GPUhdi() void operator()(std::uint32_t at) const
  {
    if (previous[at] == kNoIndex) {
      return;
    }
    const auto top = root[at];
    if (top >= earlier && top < pool.trackCount && (at < earlier || at >= pool.trackCount)) {
      o2::gpu::CAMath::AtomicMin(kept + top, pool.slot(at));
    }
  }
};
struct KeptRoot {
  const std::uint32_t* previous = nullptr;
  const std::uint8_t* hasChild = nullptr;
  std::uint32_t* kept = nullptr;
  GPUhdi() void operator()(std::uint32_t at) const
  {
    if (previous[at] == kNoIndex && hasChild[at] != 0U && kept[at] == kNoIndex) {
      kept[at] = at;
    }
  }
};

/// Each new first piece whose tree is kept in an earlier slot claims the
/// slot: an atomic minimum of its index, so one piece takes the slot
/// whichever order the claims come in.
struct SwapClaim {
  const std::uint32_t* previous = nullptr;
  const std::uint32_t* kept = nullptr;
  std::uint32_t earlier = 0U;
  std::uint32_t* claim = nullptr; ///< by earlier slot, kNoIndex before
  GPUdi() void operator()(std::uint32_t at) const
  {
    const auto self = earlier + at;
    if (previous[self] == kNoIndex && kept[self] != kNoIndex && kept[self] < earlier) {
      o2::gpu::CAMath::AtomicMin(claim + kept[self], self);
    }
  }
};

/// Each new track's decision: removed (a later piece not kept, or a first
/// piece whose tree is kept in an earlier slot: the slot's claimant takes it
/// -- a swap --, another first piece is absorbed into it), and the legs it
/// gives: its own rows, or for a swap the slot's.
template <typename Tracks>
struct Decide {
  const std::uint32_t* previous = nullptr;
  const std::uint32_t* root = nullptr;
  const std::uint32_t* kept = nullptr;
  const std::uint32_t* claim = nullptr;
  Tracks tracks;
  std::uint32_t earlier = 0U;
  std::uint8_t* removed = nullptr;
  std::uint8_t* swap = nullptr;
  std::uint32_t* legCount = nullptr;
  std::uint32_t* target = nullptr; ///< the slot that takes its legs and ghost
  GPUhdi() void operator()(std::uint32_t at) const
  {
    const auto self = earlier + at;
    removed[at] = 0U;
    swap[at] = 0U;
    legCount[at] = 0U;
    target[at] = kNoIndex;
    if (previous[self] != kNoIndex) {
      const auto slot = kept[root[self]];
      if (slot != self) {
        removed[at] = 1U;
        legCount[at] = tracks.count[self];
        target[at] = slot;
      }
    } else if (kept[self] != kNoIndex && kept[self] < earlier) {
      const auto slot = kept[self];
      const bool claimant = claim[slot] == self;
      removed[at] = 1U;
      swap[at] = claimant ? 1U : 0U;
      legCount[at] = tracks.count[claimant ? slot : self];
      target[at] = slot;
    }
  }
};

/// The legs and the ghost of each removed new track (\a listed, ascending),
/// at \a legOffsets: a later piece's own rows and states, a swap's slot's
/// old ones; each to its target.
template <typename Tracks, typename Legs, typename Ghosts>
struct WriteAbsorbed {
  Tracks tracks;
  std::uint32_t earlier = 0U;
  const std::uint32_t* listed = nullptr;
  const std::uint8_t* swap = nullptr;
  const std::uint32_t* target = nullptr;
  const std::uint32_t* legOffsets = nullptr; ///< by new track
  Legs legs;
  Ghosts ghosts;
  GPUhdi() void operator()(std::uint32_t k) const
  {
    const auto at = listed[k];
    const auto slot = target[at];
    const auto from = swap[at] != 0U ? slot : earlier + at;
    for (std::uint32_t j = 0; j < tracks.count[from]; ++j) {
      legs.track[legOffsets[at] + j] = slot;
      legs.row[legOffsets[at] + j] = tracks.clusters[from].index[j];
    }
    ghosts.inner[k] = tracks.state[from];
    ghosts.outward[k] = tracks.outwardState[from];
    ghosts.timePS[k] = tracks.timePS[from];
    ghosts.widthPS[k] = tracks.widthPS[from];
    ghosts.survivor[k] = slot;
  }
};

} // namespace looper

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
/// The looper tag on the host (the file's description), each iteration's
/// decisions from the shared element functors in the order the device takes
/// them: `run` decides, the tracker applies (`removed`, `swaps`), `commit`
/// takes the ghosts and legs on.
template <DetectorLayout Det>
class LooperTag
{
 public:
  using Ghosts = BoundedColumns<looper::GhostColumns::template RecordT>;
  /// An earlier slot \a slot written over by the iteration's track \a from.
  struct Swap {
    std::uint32_t slot = 0U;
    std::uint32_t from = 0U;
  };
  /// An edge a run acted on, recorded for a study (`setRecording`): a later
  /// piece and the piece before it in time, each a track or a ghost, their
  /// states and rows before the run's removals, and the edge's score.
  struct Edge {
    looper::PieceStates earlier;
    looper::PieceStates later;
    std::vector<std::uint32_t> earlierRows;
    std::vector<std::uint32_t> laterRows;
    bool earlierGhost = false;
    bool laterGhost = false;
    Scalar score = 0.F;
  };

  explicit LooperTag(detail::TaskArena& arena) : mStage(arena) {}

  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mMemoryPool = std::move(pool);
    mStage.setMemoryPool(mMemoryPool);
    mPairs.setMemoryPool(mMemoryPool);
    clear();
  }

  /// A run's storage back to the pool, after the tracker applied it.
  void clearStorage() noexcept
  {
    mStage.releaseStorage();
    mPairs.clearStorage();
    mNewGhosts.setMemoryResource(mMemoryPool.get());
    mNewLegs.setMemoryResource(mMemoryPool.get());
    deepVectorClear(mMemoryPool.get(), mCircles, mPerigees, mStarts, mIndices, mSortedStarts, mScores, mEdges, mKeys, mEarly, mEdgeOrder, mSortedKeys, mSortedEarly);
    deepVectorClear(mMemoryPool.get(), mPrevious, mHasChild, mRoot, mJump, mKept, mClaim, mRemovedFlag, mSwapFlag, mLegCount, mTarget, mLegOffsets, mRemoved, mSwaps);
    deepVectorClear(mEdgeRecords);
    deepVectorClear(mNewGhostRows);
  }

  /// Forget the timeframe's ghosts and legs, their storage and a run's back
  /// to the pool.
  void clear() noexcept
  {
    clearStorage();
    mGhosts.setMemoryResource(mMemoryPool.get());
    deepVectorClear(mMemoryPool.get(), mLegs);
    deepVectorClear(mGhostRows);
  }

  /// Whether runs record their edges (`edges`) and the ghosts' rows -- for a
  /// study; the decisions are the same either way.
  void setRecording(bool on) { mRecording = on; }

  /// The iteration's tag over \a tracks (TrackOf columns; the iteration's
  /// from \a trackOffset on), the frame's \a vertices (sorted by time) for
  /// the vertex test.
  template <typename ForEach, typename Tracks>
  [[nodiscard]] StageStatus run(ForEach forEach, std::uint32_t chunk, const IterationParameters<Det>& parameters, const TrackingGeometry<Det>& geometry, const Propagator& propagator, const Tracks& tracks, std::uint32_t trackOffset, std::span<const SeedingVertex> vertices)
  {
    return guardOutOfMemory([&] {
      auto* const resource = mMemoryPool.get();
      const auto view = tracks.view();
      const auto size = tracks.size();
      const auto fresh = size - trackOffset;
      mRemoved.clear();
      mSwaps.clear();
      mNewLegs.resize(0U);
      mNewGhosts.resize(0U);
      mNewGhostRows.clear();
      mEdgeRecords.clear();
      mPairCount = 0U;
      if (fresh == 0U) {
        return StageStatus::kComplete;
      }
      const auto ghostView = std::as_const(mGhosts).view();
      using View = std::remove_const_t<decltype(view)>;
      using LooperPool = looper::Pool<View, std::remove_const_t<decltype(ghostView)>>;
      const LooperPool pool{.tracks = view, .ghosts = ghostView, .trackCount = size};
      const auto poolSize = size + mGhosts.size();
      // The circles; the pool by its boxes' starts (stable from the index).
      resizeBoundedVector(mCircles, poolSize, resource);
      resizeBoundedVector(mPerigees, poolSize, resource);
      resizeBoundedVector(mStarts, poolSize, resource);
      resizeBoundedVector(mIndices, poolSize, resource);
      forEach(poolSize, looper::CircleOf<Det, LooperPool>{.geometry = &geometry, .propagator = propagator, .pool = pool, .beamX = parameters.beamX, .beamY = parameters.beamY, .circles = mCircles.data(), .perigees = mPerigees.data(), .starts = mStarts.data(), .indices = mIndices.data()});
      std::ranges::stable_sort(mIndices, [&](std::uint32_t a, std::uint32_t b) { return mStarts[a] < mStarts[b]; });
      resizeBoundedVector(mSortedStarts, poolSize, resource);
      for (std::uint32_t k = 0; k < poolSize; ++k) {
        mSortedStarts[k] = mStarts[mIndices[k]];
      }
      const auto widest = looper::widestBox(mCircles, [](const looper::Circle& circle) { return circle.box.width; });
      // The candidates, their scores, the edges at the gate.
      mPairs.prepare(fresh);
      const auto status = mStage.run(mPairs, chunk, looper::Find{.circles = mCircles.data(), .order = mIndices.data(), .starts = mSortedStarts.data(), .poolSize = poolSize, .earlier = trackOffset, .trackCount = size, .widest = widest, .nSigma = sqrtOf(parameters.beamChi2Max)});
      if (status != StageStatus::kComplete) {
        return status;
      }
      const auto pairs = std::as_const(mPairs).view();
      mPairCount = mPairs.size();
      resizeBoundedVector(mScores, mPairCount, resource);
      const looper::Vertices frameVertices{.vertices = vertices.data(), .count = static_cast<std::uint32_t>(vertices.size()), .widestPS = looper::widestBox(vertices, &SeedingVertex::widthPS), .gate = parameters.roadChi2MaxByNdf[2]};
      forEach(mPairCount, looper::Score<Det, LooperPool>{.geometry = &geometry, .propagator = propagator, .pool = pool, .earlier = trackOffset, .tracks = pairs.track, .others = pairs.other, .circles = mCircles.data(), .perigees = mPerigees.data(), .vertices = frameVertices, .gate = parameters.roadChi2MaxByNdf[4], .scores = mScores.data()});
      const looper::IsEdge isEdge{.scores = mScores.data(), .gate = parameters.roadChi2MaxByNdf[4]};
      resizeBoundedVector(mEdges, mPairCount, resource);
      std::uint32_t edgeCount = 0U;
      for (std::uint32_t i = 0; i < mPairCount; ++i) {
        if (isEdge(i)) {
          mEdges[edgeCount++] = i;
        }
      }
      resizeBoundedVector(mEdges, edgeCount, resource);
      resizeBoundedVector(mKeys, edgeCount, resource);
      resizeBoundedVector(mEarly, edgeCount, resource);
      forEach(edgeCount, looper::EdgeKeys{.circles = mCircles.data(), .earlier = trackOffset, .tracks = pairs.track, .others = pairs.other, .scores = mScores.data(), .edges = mEdges.data(), .keys = mKeys.data(), .early = mEarly.data()});
      resizeBoundedVector(mEdgeOrder, edgeCount, resource);
      std::iota(mEdgeOrder.begin(), mEdgeOrder.end(), 0U);
      std::ranges::stable_sort(mEdgeOrder, [&](std::uint32_t a, std::uint32_t b) { return mKeys[a] < mKeys[b]; });
      resizeBoundedVector(mSortedKeys, edgeCount, resource);
      resizeBoundedVector(mSortedEarly, edgeCount, resource);
      for (std::uint32_t k = 0; k < edgeCount; ++k) {
        mSortedKeys[k] = mKeys[mEdgeOrder[k]];
        mSortedEarly[k] = mEarly[mEdgeOrder[k]];
      }
      // Each later piece's previous; the roots; the kept slots.
      clearResizeBoundedVector(mPrevious, poolSize, resource, kNoIndex);
      clearResizeBoundedVector(mHasChild, poolSize, resource, std::uint8_t{0U});
      forEach(edgeCount, looper::FirstOfLater{.keys = mSortedKeys.data(), .early = mSortedEarly.data(), .count = edgeCount, .previous = mPrevious.data(), .hasChild = mHasChild.data()});
      if (mRecording) {
        const auto rowsOf = [&](std::uint32_t at) {
          if (at >= size) {
            return mGhostRows[at - size];
          }
          return std::vector<std::uint32_t>(view.clusters[at].index, view.clusters[at].index + view.count[at]);
        };
        for (std::uint32_t k = 0; k < edgeCount; ++k) {
          const auto later = static_cast<std::uint32_t>(mSortedKeys[k] >> 32U);
          if (k != 0U && static_cast<std::uint32_t>(mSortedKeys[k - 1U] >> 32U) == later) {
            continue;
          }
          const auto early = mPrevious[later];
          mEdgeRecords.push_back({.earlier = pool.states(early), .later = pool.states(later), .earlierRows = rowsOf(early), .laterRows = rowsOf(later), .earlierGhost = early >= size, .laterGhost = later >= size, .score = mScores[mEdges[mEdgeOrder[k]]]});
        }
      }
      resizeBoundedVector(mRoot, poolSize, resource);
      resizeBoundedVector(mJump, poolSize, resource);
      forEach(poolSize, looper::JumpStart{.previous = mPrevious.data(), .root = mRoot.data()});
      for (std::uint32_t reach = 1U; reach < poolSize; reach *= 2U) {
        forEach(poolSize, looper::Jump{.from = mRoot.data(), .to = mJump.data()});
        std::swap(mRoot, mJump);
      }
      resizeBoundedVector(mKept, poolSize, resource);
      forEach(poolSize, looper::KeptStart<LooperPool>{.previous = mPrevious.data(), .hasChild = mHasChild.data(), .pool = pool, .earlier = trackOffset, .kept = mKept.data()});
      forEach(poolSize, looper::KeptMin<LooperPool>{.previous = mPrevious.data(), .root = mRoot.data(), .pool = pool, .earlier = trackOffset, .kept = mKept.data()});
      forEach(poolSize, looper::KeptRoot{.previous = mPrevious.data(), .hasChild = mHasChild.data(), .kept = mKept.data()});
      clearResizeBoundedVector(mClaim, trackOffset, resource, kNoIndex);
      forEach(fresh, looper::SwapClaim{.previous = mPrevious.data(), .kept = mKept.data(), .earlier = trackOffset, .claim = mClaim.data()});
      // The new tracks' decisions; the removed ones' legs and ghosts, ascending.
      resizeBoundedVector(mRemovedFlag, fresh, resource);
      resizeBoundedVector(mSwapFlag, fresh, resource);
      resizeBoundedVector(mLegCount, fresh, resource);
      resizeBoundedVector(mTarget, fresh, resource);
      forEach(fresh, looper::Decide<View>{.previous = mPrevious.data(), .root = mRoot.data(), .kept = mKept.data(), .claim = mClaim.data(), .tracks = view, .earlier = trackOffset, .removed = mRemovedFlag.data(), .swap = mSwapFlag.data(), .legCount = mLegCount.data(), .target = mTarget.data()});
      resizeBoundedVector(mLegOffsets, fresh + 1U, resource);
      mLegOffsets[0] = 0U;
      for (std::uint32_t at = 0; at < fresh; ++at) {
        mLegOffsets[at + 1U] = mLegOffsets[at] + mLegCount[at];
        if (mRemovedFlag[at] != 0U) {
          mRemoved.push_back(at);
        }
        if (mSwapFlag[at] != 0U) {
          mSwaps.push_back({.slot = mTarget[at], .from = trackOffset + at});
        }
      }
      const auto removedCount = static_cast<std::uint32_t>(mRemoved.size());
      mNewLegs.resize(mLegOffsets[fresh]);
      mNewGhosts.resize(removedCount);
      forEach(removedCount, looper::WriteAbsorbed<View, decltype(mNewLegs.view()), decltype(mNewGhosts.view())>{.tracks = view, .earlier = trackOffset, .listed = mRemoved.data(), .swap = mSwapFlag.data(), .target = mTarget.data(), .legOffsets = mLegOffsets.data(), .legs = mNewLegs.view(), .ghosts = mNewGhosts.view()});
      if (mRecording) {
        for (const auto at : mRemoved) {
          const auto from = mSwapFlag[at] != 0U ? mTarget[at] : trackOffset + at;
          mNewGhostRows.emplace_back(view.clusters[from].index, view.clusters[from].index + view.count[from]);
        }
      }
      return StageStatus::kComplete;
    });
  }

  /// The last run's removed tracks, offsets from its trackOffset, ascending.
  [[nodiscard]] std::span<const std::uint32_t> removed() const { return mRemoved; }
  /// The last run's earlier slots that take a new first piece.
  [[nodiscard]] std::span<const Swap> swaps() const { return mSwaps; }
  [[nodiscard]] std::uint32_t lastPairs() const { return mPairCount; }
  /// The last run's edges, with recording on (empty without).
  [[nodiscard]] std::span<const Edge> edges() const { return mEdgeRecords; }

  /// After the tracker applied a run (the new tracks kept, \a keptOffsets:
  /// each one's offset before, ascending), its ghosts and legs taken on, a
  /// new slot moved to its kept place.
  void commit(std::uint32_t trackOffset, std::span<const std::uint32_t> keptOffsets)
  {
    const auto remap = [&](std::uint32_t slot) {
      if (slot < trackOffset) {
        return slot;
      }
      const auto found = std::ranges::lower_bound(keptOffsets, slot - trackOffset);
      return trackOffset + static_cast<std::uint32_t>(found - keptOffsets.begin());
    };
    const auto ghosts = std::as_const(mNewGhosts).view();
    const auto first = mGhosts.size();
    mGhosts.resize(first + mNewGhosts.size());
    const auto all = mGhosts.view();
    for (std::uint32_t k = 0; k < mNewGhosts.size(); ++k) {
      all.inner[first + k] = ghosts.inner[k];
      all.outward[first + k] = ghosts.outward[k];
      all.timePS[first + k] = ghosts.timePS[k];
      all.widthPS[first + k] = ghosts.widthPS[k];
      all.survivor[first + k] = remap(ghosts.survivor[k]);
    }
    const auto legs = std::as_const(mNewLegs).view();
    for (std::uint32_t j = 0; j < mNewLegs.size(); ++j) {
      mLegs.push_back({.track = remap(legs.track[j]), .row = legs.row[j]});
    }
    std::ranges::move(mNewGhostRows, std::back_inserter(mGhostRows));
  }

  /// Every looper leg so far, by track then row.
  [[nodiscard]] std::span<const TrackRow> legs()
  {
    std::ranges::sort(mLegs);
    return mLegs;
  }

  /// Every ghost so far.
  [[nodiscard]] const Ghosts& ghosts() const { return mGhosts; }

  /// After `clear`, the \a ghosts and \a legs of a run's first iterations
  /// taken on, as those iterations' `commit`s left them.
  void restore(std::span<const typename Ghosts::Record> ghosts, std::span<const TrackRow> legs)
  {
    mGhosts.resize(static_cast<std::uint32_t>(ghosts.size()));
    for (std::uint32_t ghost = 0; ghost < mGhosts.size(); ++ghost) {
      mGhosts.write(ghost, ghosts[ghost]);
    }
    mLegs.assign(legs.begin(), legs.end());
  }

 private:
  using Legs = BoundedColumns<looper::LegColumns::template RecordT>;

  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  CpuStage<looper::PairCandidate::template RecordT> mStage;
  StageOutput<looper::PairCandidate::template RecordT> mPairs;
  Ghosts mGhosts;                ///< the earlier iterations' absorbed pieces
  Ghosts mNewGhosts;             ///< the last run's
  BoundedVector<TrackRow> mLegs; ///< the earlier iterations' legs
  Legs mNewLegs;                 ///< the last run's
  BoundedVector<looper::Circle> mCircles;
  BoundedVector<looper::Perigee> mPerigees;
  BoundedVector<std::uint32_t> mStarts;
  BoundedVector<std::uint32_t> mIndices;
  BoundedVector<std::uint32_t> mSortedStarts;
  BoundedVector<Scalar> mScores;
  BoundedVector<std::uint32_t> mEdges;
  BoundedVector<std::uint64_t> mKeys;
  BoundedVector<std::uint32_t> mEarly;
  BoundedVector<std::uint32_t> mEdgeOrder;
  BoundedVector<std::uint64_t> mSortedKeys;
  BoundedVector<std::uint32_t> mSortedEarly;
  BoundedVector<std::uint32_t> mPrevious;
  BoundedVector<std::uint8_t> mHasChild;
  BoundedVector<std::uint32_t> mRoot;
  BoundedVector<std::uint32_t> mJump;
  BoundedVector<std::uint32_t> mKept;
  BoundedVector<std::uint32_t> mClaim;
  BoundedVector<std::uint8_t> mRemovedFlag;
  BoundedVector<std::uint8_t> mSwapFlag;
  BoundedVector<std::uint32_t> mLegCount;
  BoundedVector<std::uint32_t> mTarget;
  BoundedVector<std::uint32_t> mLegOffsets;
  BoundedVector<std::uint32_t> mRemoved;
  BoundedVector<Swap> mSwaps;
  std::uint32_t mPairCount = 0U;
  bool mRecording = false;
  /// With recording, for a study only: the last run's edges, each ghost's rows.
  std::vector<Edge> mEdgeRecords;
  std::vector<std::vector<std::uint32_t>> mGhostRows;
  std::vector<std::vector<std::uint32_t>> mNewGhostRows; ///< the last run's
};
#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_LOOPERTAG_H_

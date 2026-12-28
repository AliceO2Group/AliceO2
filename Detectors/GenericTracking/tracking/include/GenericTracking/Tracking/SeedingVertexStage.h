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

/// \file SeedingVertexStage.h
/// \brief The seeding vertexer: the seeding-vertex pass's triplets to the timeframe's
///        vertex list -- the candidate map and the peak, mean and error
///        arithmetic shared with the device (SeedingVertexGlue.cuh), and the host's
///        rounds (`SeedingVertexer`).
///
/// The seeding-vertex pass is an iteration at the beam line whose links stay
/// within the innermost layers (`IterationSettings::layerMask`); it stops at
/// its triplets. Each triplet becomes a candidate: the z at the beam
/// line of the straight line through its points in r-z, if the kink of its
/// dip angle at the middle point -- over the points' z errors and the
/// scattering at the triplet's own momentum -- and the transverse distance of
/// the circle through its points to the beam axis pass their cuts. The
/// candidates are made cluster-disjoint: greedily by their r-z chi2, the lower
/// triplet first on ties, a candidate is kept only if none of its clusters
/// is already kept's -- one measurement counts once, so a particle's second
/// triplet where sensors overlap, and the many triplets one fake tracklet
/// makes, do not pile into a peak or shrink a vertex's error. The kept
/// ones are sorted by (frame, z), a frame being the box start of the
/// middle measurement. Each frame then finds its vertices in rounds: the
/// free window [z_i, z_i + w) of the most candidates over its sidebands, beyond
/// the claim's reach on both sides, wins if it holds `minContributors` and
/// stands out of the sidebands by `significance` of their Poisson spread --
/// the sidebands counting every candidate of the frame, claimed and dropped
/// ones too: beside a vertex they read the density its collision left there,
/// not the hole its claim made, so its tail makes no peak, and the bar rises
/// with that density wherever it is, with no rule per frame;
/// it claims every free candidate within its reach of its centre -- the
/// claim (at least the window, so each round claims its window's candidates:
/// `claimHalfWidth`), or the candidate's own z0 error where that is wider
/// (`claimReach`) -- and its z is their mean. Where those candidates
/// disagree in z (`roundClaim`) the vertex claims within the window only: a
/// neighbouring collision inside the claim stays free for a later round. A found vertex owns the measurements of every
/// triplet of its frame within that triplet's reach of its centre -- those
/// the cuts rejected too --
/// and the frame's later rounds drop the free candidates with an owned
/// measurement before they count anything: a dense
/// collision's measurements, recombined into triplets of several of its
/// particles that point elsewhere, make no second peak. Rounds repeat until
/// no window qualifies.
///
/// Everything after the candidate map is integer arithmetic -- z in
/// micrometres, counts -- or one IEEE operation on integers, so
/// the list does not depend on the order in which the work is done: not on
/// the threads here, nor on a device's schedule (SeedingVertexGlue.cuh). The map
/// itself is GPUhdi and float: the r-z line
/// fitted about its weighted mean radius, the circle's distance to the axis
/// from the axis's power with respect to it, so that neither subtracts two
/// numbers of the circle's size.

#ifndef GTRK_TRACKING_SEEDINGVERTEXSTAGE_H_
#define GTRK_TRACKING_SEEDINGVERTEXSTAGE_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/TripletFit.h"

#ifndef GPUCA_GPUCODE_DEVICE

#include <cmath>
#include <limits>
#endif
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/Parallel.h"

#include <memory_resource>
#include <vector>
#endif

namespace o2::gtrk
{

/// The seeding vertexer's knobs.
struct SeedingVertexerSettings {
  /// The chi2 (1 dof) of a triplet's dip-angle kink at its middle point --
  /// on the points' z errors and the scattering at the triplet's own
  /// momentum (`vertexCandidate`) -- above which it is no candidate; 0 for
  /// no cut.
  Scalar maxChi2RZ = 5.F;
  /// How many of its own errors (`dcaVariance`) the transverse distance of
  /// the circle through a triplet's points to the beam axis may reach before
  /// it is no candidate; 0 for no cut. A soft particle's distance spreads
  /// with its scattering, a stiff one's hardly: one bound in its own error
  /// keeps both, where a distance fixed in centimetres cuts the soft ones.
  Scalar dcaNSigma = 3.F;
  std::int32_t windowUM = 150; ///< w: a peak's window [um]
  /// The half-width around a peak's centre its vertex claims [um], for a
  /// candidate whose own z0 error does not reach farther (`claimReach`); at
  /// least the window (`claimHalfWidth`).
  std::int32_t claimUM = 2000;
  std::uint32_t minContributors = 4; ///< the least candidates a peak's window must hold
  Scalar significance = 5.F;         ///< k: a peak's excess over the sidebands' mean b must reach k sqrt(b)
  /// A found vertex is listed only if its claimed candidates agree in z: their
  /// chi2 about its z in their own z0 errors per n - 1 at most this
  /// (`zChi2Listed`); 0 for no test. A peak of random candidates with wide
  /// errors falls within the window without agreeing within their errors.
  /// The same test decides a round's claim first (`roundClaim`): candidates
  /// within the claim that disagree about the centre -- a second collision
  /// inside it -- leave the vertex the window only. An unlisted vertex keeps
  /// its claims and what it owns: its candidates make no other peak.
  Scalar maxZChi2Ndf = 0.F;
  /// A found vertex is listed only if fewer than half its claimed candidates
  /// pass the beam axis farther than this [um] (`candidateDisplaced`,
  /// `dcaListed`): their median distance within it; 0 for no test. A
  /// collision's prongs pass the axis; a dense collision's secondaries,
  /// displaced and soft, pass it within their own wide errors but not within
  /// a collision's distance, and a few of them agree in z by chance. An
  /// unlisted vertex keeps its claims and what it owns, as with maxZChi2Ndf.
  std::int32_t maxMedianDcaUM = 0;
  /// The peak test on counts weighed by precision: a candidate counts the
  /// share of its own z0 error interval, this many sigma either side, that a
  /// window covers, min(1, w / (2 n sigma)) (`candidateShare`), in the
  /// window, the sidebands and against `minContributors`: candidates whose
  /// errors are wider than the window count less, so a few of them make no
  /// peak. 0: each counts one.
  Scalar weightNSigma = 0.F;
  /// A vertex's z and its error from its claimed candidates within this many
  /// of their own and the mean's errors of their weighted mean, grown from the
  /// core within the window: its own tails
  /// in, a neighbouring collision's candidates in the claim out. Also the
  /// candidates' own errors a vertex's reach takes (`claimReach`). The run's
  /// `windowNSigma`.
  Scalar clipNSigma = 3.F;

  /// Whether a triplet of r-z kink chi2 \a chi2RZ is no candidate (`maxChi2RZ`).
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool cutsChi2RZ(Scalar chi2RZ) const { return maxChi2RZ > 0.F && chi2RZ > maxChi2RZ; }
  /// Whether a triplet whose circle passes the beam axis at \a dca [cm], of
  /// variance \a varDca, is no candidate (`dcaNSigma`).
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool cutsDca(Scalar dca, Scalar varDca) const { return dcaNSigma > 0.F && dca * dca > dcaNSigma * dcaNSigma * varDca; }
};

/// z in micrometres is stored offset by this, so that the key sorts as an
/// unsigned integer.
inline constexpr std::int64_t kVertexZOffsetUM = std::int64_t{1} << 31U;

/// What the map measures of one triplet: its sort key (accepted ones), its
/// r-z kink's chi2 -- the deduplication's order -- and z at the beam line
/// [cm], that z's variance from the points' z errors alone, the weighted
/// least squares' intercept [cm^2], and its circle's radius [cm], infinite
/// (1e30) for a straight line: the error model's momentum.
struct SeedingVertexCandidateFit {
  std::uint64_t key = 0U;
  Scalar chi2RZ = 0.F;
  Scalar z0 = 0.F;
  Scalar varZ0Line = 0.F;
  Scalar radius = 1.e30F;
  Scalar dca = 0.F;    ///< its signed transverse distance to the axis [cm]
  Scalar varDca = 0.F; ///< its transverse distance to the axis's variance [cm^2] (`dcaVariance`)
};

/// The variance [cm^2] of the transverse distance to the beam axis of the
/// circle through \a a, \a b, \a c from their r-phi errors: over the
/// vertexing layers the track is nearly straight, so the distance at r = 0
/// is the points' interpolation there, each point's displacement across the
/// track weighted by its Lagrange polynomial at 0 in r.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar dcaPointsVariance(const PairPoint& a, const PairPoint& b, const PairPoint& c)
{
  const Scalar la = b.r * c.r / ((a.r - b.r) * (a.r - c.r));
  const Scalar lb = a.r * c.r / ((b.r - a.r) * (b.r - c.r));
  const Scalar lc = a.r * b.r / ((c.r - a.r) * (c.r - b.r));
  return (la * la * a.varRPhi) + (lb * lb * b.varRPhi) + (lc * lc * c.varRPhi);
}

/// The circle through three transverse points and the beam axis: its
/// signed distance to the axis `dca` [cm] and the unit direction (`nx`, `ny`)
/// in which it comes closest, and its `radius`; a straight line (`circle`
/// false, `radius` unset) where the points are collinear.
template <typename T>
struct AxisCircle {
  T dca = T(0);
  T nx = T(0);
  T ny = T(0);
  T radius = T(0);
  bool circle = false;
};

/// The circle through (\a ax, \a ay), (\a bx, \a by), (\a cx, \a cy)
/// against the axis (`AxisCircle`), in T: about the middle point, A and C the
/// outer points from it, U the centre from it.
template <typename T>
[[nodiscard]] GPUhdi() GPUAlwaysInline() AxisCircle<T> axisCircle(T ax, T ay, T bx, T by, T cx, T cy)
{
  AxisCircle<T> out;
  const T ux0 = ax - bx;
  const T uy0 = ay - by;
  const T vx0 = cx - bx;
  const T vy0 = cy - by;
  const T twiceArea = T(2) * ((ux0 * vy0) - (uy0 * vx0));
  if (twiceArea > T(1.e-12) || twiceArea < T(-1.e-12)) {
    const T a2 = (ux0 * ux0) + (uy0 * uy0);
    const T c2 = (vx0 * vx0) + (vy0 * vy0);
    const T ux = ((vy0 * a2) - (uy0 * c2)) / twiceArea;
    const T uy = ((ux0 * c2) - (vx0 * a2)) / twiceArea;
    out.radius = hypotOf(ux, uy);
    out.circle = true;
    // The centre from the axis, b + U; the axis's distance to the circle
    // |b + U| - R as its power |b + U|^2 - R^2 = |b|^2 + 2 b . U over
    // |b + U| + R.
    const T centreX = bx + ux;
    const T centreY = by + uy;
    const T centre = hypotOf(centreX, centreY);
    const T power = (bx * bx) + (by * by) + (T(2) * ((bx * ux) + (by * uy)));
    out.dca = power / (centre + out.radius);
    // The circle comes closest to the axis along the centre's direction.
    out.nx = centre > T(0) ? centreX / centre : T(0);
    out.ny = centre > T(0) ? centreY / centre : T(0);
    return out;
  }
  const T dx = cx - ax;
  const T dy = cy - ay;
  const T length = hypotOf(dx, dy);
  out.dca = ((ax * cy) - (ay * cx)) / length;
  // A line's signed distance from a point p is d - (p x t): along (t_y, -t_x).
  out.nx = length > T(0) ? dy / length : T(0);
  out.ny = length > T(0) ? -dx / length : T(0);
  return out;
}

/// One triplet's constraint on the beam point: the circle through its points comes closest to the beam axis at a
/// signed distance \a d along the unit direction (\a nx, \a ny), so a beam
/// point p moves that distance to d - n . p, and the point where every
/// triplet's distance vanishes obeys n . p = d. The linear term is exact for
/// a straight line and good to (|p| / R)^2 for a circle of radius R.
struct BeamTerm {
  Scalar nx = 0.F;
  Scalar ny = 0.F;
  Scalar d = 0.F;
  bool valid = false; ///< the geometry was computed: the triplet passed the r-z cut and is not degenerate
};

/// The candidate of the triplet \a a, \a b, \a c (the middle \a b's box
/// starting at \a middlePS): its sort key, (middlePS << 32) | (z in um +
/// offset), into \a key unless degenerate -- the candidates of one readout frame
/// share the frame's start -- with what else it
/// measures (`SeedingVertexCandidateFit`) into \a fit.
/// The r-z test is the kink of the dip angle at the middle point, each chord
/// with its own derivative, over its variance from the points' z errors and
/// the scattering between the outer points at the triplet's own momentum
/// (\a errors' `kinkScattering`): a soft particle's triplet bends by its
/// scattering, which the points' errors alone do not allow.
/// The transverse test is the circle's distance to the beam axis within
/// `dcaNSigma` of its own error (\a errors' `dcaVariance`, into \a fit).
/// \a term, if given, receives the triplet's BeamTerm whenever it passes the
/// r-z test, before the transverse cut decides: a beam line off by more
/// than the cut still needs every triplet's say.
template <typename Errors>
[[nodiscard]] GPUhdi() GPUAlwaysInline() SeedingVertexCandidateStatus vertexCandidate(const PairPoint& a, const PairPoint& b, const PairPoint& c, std::uint32_t middlePS, const SeedingVertexerSettings& settings, const Errors& errors, SeedingVertexCandidateFit& fit, BeamTerm* term = nullptr)
{
  using o2::gpu::GPUCommonMath;
  const PairPoint points[3] = {a, b, c};
  // The straight line z = z0 + slope r, each point weighted by 1 / its z
  // variance, fitted about the weighted means.
  Scalar weights[3] = {};
  Scalar sw = 0.F;
  Scalar swr = 0.F;
  Scalar swz = 0.F;
  for (std::int32_t i = 0; i < 3; ++i) {
    weights[i] = 1.F / (points[i].varZ > 1.e-12F ? points[i].varZ : 1.e-12F);
    sw += weights[i];
    swr += weights[i] * points[i].r;
    swz += weights[i] * points[i].z;
  }
  const Scalar rMean = swr / sw;
  const Scalar zMean = swz / sw;
  Scalar srr = 0.F;
  Scalar srz = 0.F;
  for (std::int32_t i = 0; i < 3; ++i) {
    const Scalar dr = points[i].r - rMean;
    srr += weights[i] * dr * dr;
    srz += weights[i] * dr * (points[i].z - zMean);
  }
  const Scalar d1 = b.r - a.r;
  const Scalar d2 = c.r - b.r;
  if (!(srr > 0.F) || !(d1 > 0.F) || !(d2 > 0.F)) {
    return SeedingVertexCandidateStatus::kDegenerate;
  }
  fit.varZ0Line = (1.F / sw) + (rMean * rMean / srr);
  const Scalar slope = srz / srr;
  const Scalar z0 = zMean - (slope * rMean);
  // The key, also for a candidate the cuts reject: its z owns measurements.
  // Rounded by adding one half away from zero and
  // truncating, the same on host and device (not `llround`: a value just
  // under a half can round up).
  const Scalar zUM = z0 * 1.e4F;
  const auto zIndex = static_cast<std::int64_t>(zUM < 0.F ? zUM - 0.5F : zUM + 0.5F);
  const std::int64_t zKey = zIndex + kVertexZOffsetUM;
  if (zKey < 0 || zKey >= (std::int64_t{1} << 32U)) {
    return SeedingVertexCandidateStatus::kDegenerate;
  }
  fit.key = (static_cast<std::uint64_t>(middlePS) << 32U) | static_cast<std::uint64_t>(zKey);
  fit.z0 = z0;
  {
    const auto circle = axisCircle(a.x, a.y, b.x, b.y, c.x, c.y);
    if (circle.circle) {
      fit.radius = circle.radius;
    }
    const Scalar dca = circle.dca;
    const Scalar nx = circle.nx;
    const Scalar ny = circle.ny;
    fit.dca = dca;
    // The dip angles' difference atan(t2) - atan(t1) and its derivatives
    // 1 / (1 + t^2) along each chord.
    const Scalar t1 = (b.z - a.z) / d1;
    const Scalar t2 = (c.z - b.z) / d2;
    const Scalar kink = atan2Of(t2 - t1, 1.F + (t1 * t2));
    const Scalar a1 = 1.F / (1.F + (t1 * t1));
    const Scalar a2 = 1.F / (1.F + (t2 * t2));
    const Scalar middle = (a1 / d1) + (a2 / d2);
    const Scalar varPoints = (a1 * a1 * a.varZ / (d1 * d1)) + (middle * middle * b.varZ) + (a2 * a2 * c.varZ / (d2 * d2));
    const Scalar kinkVariance = errors.kinkScattering(a, b, c, fit.radius);
    const Scalar variance = varPoints + kinkVariance;
    fit.chi2RZ = kink * kink / (variance > 1.e-30F ? variance : 1.e-30F);
    if (settings.cutsChi2RZ(fit.chi2RZ)) {
      return SeedingVertexCandidateStatus::kChi2RZ;
    }
    if (term != nullptr) {
      term->nx = nx;
      term->ny = ny;
      term->d = dca;
      term->valid = ((nx * nx) + (ny * ny)) > 0.5F; // a unit direction, or none
    }
    fit.varDca = errors.dcaVariance(a, b, c, fit, kinkVariance);
    if (settings.cutsDca(dca, fit.varDca)) {
      return SeedingVertexCandidateStatus::kDca;
    }
  }
  return SeedingVertexCandidateStatus::kAccepted;
}

/// The peak test's unit of a count (`candidateShare`): one candidate.
inline constexpr std::int64_t kCountUnit = 65536;

/// The excess of a peak starting at the free candidate at \a z [um] -- its
/// window [z, z + \a window), its free candidates counted by
/// \a countIn(low, high), and the two sidebands \a claim beyond it, all of
/// the frame's candidates counted by \a countAll(low, high), claimed and
/// dropped ones too, each count in units of 1 / kCountUnit
/// (`candidateShare`) -- or 0 where it is no peak: fewer than
/// \a minContributors in the window, or the excess 2W - S over the
/// sidebands' mean not positive or short of \a k2 (= 2 k^2) in
/// (2W - S)^2 >= k2 S. The excess is returned in those units. The host's and
/// the device's search (`SeedingVertexer::find`, `seeding_vertex_glue::Score`).
template <typename CountIn, typename CountAll>
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::int64_t peakExcess(std::int64_t z, std::int64_t window, std::int64_t claim, std::uint32_t minContributors, Scalar k2, const CountIn& countIn, const CountAll& countAll)
{
  const std::int64_t inWindow = countIn(z, z + window);
  if (inWindow < static_cast<std::int64_t>(minContributors) * kCountUnit) {
    return 0;
  }
  const std::int64_t sidebands = countAll(z - claim - window, z - claim) + countAll(z + window + claim, z + (2 * window) + claim);
  const std::int64_t excess = (2 * inWindow) - sidebands;
  if (excess <= 0) {
    return 0;
  }
  const auto excessF = static_cast<Scalar>(excess) / static_cast<Scalar>(kCountUnit);
  return excessF * excessF < k2 * (static_cast<Scalar>(sidebands) / static_cast<Scalar>(kCountUnit)) ? 0 : excess;
}

/// A candidate's two z0 variances [cm^2]: the one its weight in its vertex's
/// mean takes, and the one its reach takes (`claimReach`): whether it can
/// belong to a vertex asks for the wider of the two errors the triplet admits.
struct SeedingVertexCandidateVariances {
  Scalar weight = 0.F;
  Scalar reach = 0.F;
};

/// The seeding vertexer's candidate errors with the scattering of the pass's
/// material and the beam's transverse spread.
template <DetectorLayout Det>
struct ScatteringErrors {
  const LinkMaterial<Det>* table = nullptr;
  PairCut cut;
  Scalar varTransverse = 0.F;
  /// A candidate's z0 variance [cm^2] at the momentum its own curvature
  /// reads: its r-z line's (\a fit's
  /// `varZ0Line`), the scattering before and at its first point \a a at its
  /// own momentum -- the pair cut's `sourceScattering` from the fit's z0 at
  /// the pass's pT floor, its logarithm at the candidate's own beta, scaled by
  /// the curvature: the transverse momentum
  /// goes as the circle's radius, so (R_min / R)^2 of the floor's, none for a
  /// straight line; without a field the momentum is unknown and the floor's
  /// is taken -- and the beam's transverse spread: the collision lies off the
  /// axis the line is extrapolated to, which moves z0 by the slope times
  /// that. The scattering's displacement across the track becomes one along
  /// z at the beam line by g = sqrt(1 + slope^2).
  ///
  /// \a a is taken on layer 0: the seeding-vertex pass's links join the three
  /// innermost layers, so every triplet starts there. A pass on other layers
  /// has to take its first layer here, or its own layer's scattering is left
  /// out.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar ownCurvature(const PairPoint& a, const SeedingVertexCandidateFit& fit) const
  {
    const Scalar slope = a.r > 0.F ? (a.z - fit.z0) / a.r : 0.F;
    return fit.varZ0Line + (sourceAcross(a, fit) * (1.F + (slope * slope))) + (slope * slope * varTransverse);
  }

  /// The pass's cut at a candidate's own momentum: transverse momentum
  /// |B2C Bz| \a radius, total p = pT sqrt(1 + \a slope^2), so
  /// 1 / (beta pT)^2 = (p^2 + m^2) / (p^2 pT^2) and ln beta^2 = ln(p^2 /
  /// (p^2 + m^2)), beta that of p. The floor's without a field.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() PairCut momentumCut(Scalar radius, Scalar slope) const
  {
    PairCut own = cut;
    if (cut.momentumCurvature > 0.F && cut.invBetaMomentum2 > 0.F) {
      const Scalar pt = cut.momentumCurvature * radius;
      const Scalar p2 = pt * pt * (1.F + (slope * slope));
      own.invBetaMomentum2 = (p2 + cut.mass2) / (p2 * pt * pt);
      own.logBeta2 = logOf(p2 / (p2 + cut.mass2));
    }
    return own;
  }

  /// The variance [cm^2] of the displacement across the track at the beam
  /// line from the scattering before and at \a a at the candidate's own
  /// momentum (`ownCurvature`'s scattering part before its turn into z),
  /// none for a straight line; Highland's logarithm of its span in
  /// \a logSpan.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar sourceAcross(const PairPoint& a, const SeedingVertexCandidateFit& fit, Scalar& logSpan) const
  {
    const SeedingVertex from{.z = fit.z0};
    const Scalar slope = a.r > 0.F ? (a.z - fit.z0) / a.r : 0.F;
    if (cut.momentumCurvature > 0.F && !(fit.radius < 1.e29F)) {
      return 0.F;
    }
    Scalar spanX = 0.F;
    const auto own = momentumCut(fit.radius, slope);
    return sourceScattering<Det>(*table, own, from, LayerID{0}, a, tablePointOf(own, a), spanX, logSpan);
  }

  /// The same without the logarithm.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar sourceAcross(const PairPoint& a, const SeedingVertexCandidateFit& fit) const
  {
    Scalar logSpan = 0.F;
    return sourceAcross(a, fit, logSpan);
  }

  /// The variance [cm^2] of the triplet \a a, \a b, \a c's transverse
  /// distance to the beam axis at its own momentum: the points' r-phi errors
  /// (`dcaPointsVariance`); the scattering before and at \a a, which moves
  /// the track across by the lever from its place to the axis
  /// (`sourceAcross`); the kick between the outer points, \a kinkVariance
  /// (`kinkScattering`, the dip angle's) as the azimuth's, g^2 times it,
  /// taken at \a b, where it moves \a c alone and the interpolation at 0 by
  /// r_a r_b / (r_c - r_a) per radian -- the material between the outer
  /// points at the middle one, as `kinkScattering` has it; and the beam's
  /// transverse spread: the collision lies off the axis.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar dcaVariance(const PairPoint& a, const PairPoint& b, const PairPoint& c, const SeedingVertexCandidateFit& fit, Scalar kinkVariance) const
  {
    const Scalar slope = (c.z - a.z) / (c.r - a.r);
    const Scalar lever = a.r * b.r / (c.r - a.r);
    return dcaPointsVariance(a, b, c) + sourceAcross(a, fit) + (lever * lever * kinkVariance * (1.F + (slope * slope))) + varTransverse;
  }

  /// The triplet \a a, \a b, \a c's material (`tripletMaterial`), \a b on
  /// layer 1, as `operator()` takes \a a on layer 0.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() TripletMaterial kinkMaterial(const PairPoint& a, const PairPoint& b, const PairPoint& c) const
  {
    return tripletMaterial(*table, static_cast<std::uint32_t>(table->link(LayerID{0}, LayerID{1})), static_cast<std::uint32_t>(table->link(LayerID{1}, LayerID{2})), a, b, c);
  }

  /// The variance of the dip-angle kink at the middle point \a b of the
  /// triplet \a a, \a b, \a c from its scattering (`tripletScattering`: the
  /// middle point's band and the gaps between the outer points,
  /// `kinkMaterial`) at the triplet's own momentum (`momentumCut`: pT =
  /// |B2C Bz| \a radius, the slope its outer points'); none for a straight
  /// line; without a field the floor's.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar kinkScattering(const PairPoint& a, const PairPoint& b, const PairPoint& c, Scalar radius) const
  {
    if (cut.momentumCurvature > 0.F && !(radius < 1.e29F)) {
      return 0.F;
    }
    const Scalar slope = (c.z - a.z) / (c.r - a.r);
    return tripletScattering(kinkMaterial(a, b, c), momentumCut(radius, slope), detail::referenceSinTheta(a, c));
  }

  /// The steps of `operator()`'s trapezoid integral over 1/pT: its error goes
  /// as 1/steps^2, and 64 bring the variance close to the converged integral
  /// over the widths the points' part and the kick's part take on the
  /// vertexing layers.
  static constexpr std::int32_t kPosteriorSteps = 64;

  /// How a scattering variance at the pass floor's momentum scales to the
  /// transverse momentum 1 / \a x [GeV]: 1 / (beta pT)^2 (`momentumCut`, the
  /// total momentum's slope \a slope) times Highland's factor (1 + 0.038
  /// ln(X / beta^2))^2 at the span's logarithm \a logSpan, over the same at
  /// the floor; 0 at x = 0.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar scatterScale(Scalar x, Scalar slope, Scalar logSpan) const
  {
    if (!(x > 0.F)) {
      return 0.F;
    }
    const PairCut at = momentumCut(1.F / (cut.momentumCurvature * x), slope);
    const PairCut floor = momentumCut(0.5F * cut.twoRMin, slope);
    const Scalar h = highlandLogFactor(logSpan - at.logBeta2);
    const Scalar hFloor = highlandLogFactor(logSpan - floor.logBeta2);
    return h > 0.F && hFloor > 0.F ? (at.invBetaMomentum2 * h * h) / (floor.invBetaMomentum2 * hFloor * hFloor) : 0.F;
  }

  /// The expectations of the source's and the kink's scattering, each over
  /// its value at the floor (`scatterScale`), given the triplet \a a, \a b,
  /// \a c's curvature (`operator()`'s posterior: a flat prior on x = 1/pT in
  /// [0, 1/floor], the folded Gaussian likelihood of the points' and the
  /// kick's errors, the kick's at x); \a kinkFloor is `kinkScattering` at the
  /// floor, the slopes and span logarithms each scattering's. Needs a field.
  struct PosteriorScales {
    Scalar source = 1.F;
    Scalar kink = 1.F;
  };
  [[nodiscard]] GPUhdi() GPUAlwaysInline() PosteriorScales posteriorScales(const PairPoint& a, const PairPoint& b, const PairPoint& c, const SeedingVertexCandidateFit& fit, Scalar kinkFloor, Scalar sourceSlope, Scalar sourceLog, Scalar kinkSlope, Scalar kinkLog) const
  {
    const Scalar halfRMin = 0.5F * cut.twoRMin;
    // The curvature as a measurement of x = 1/pT [1/GeV]: m, the points' part
    // of its error from the middle point's sagitta h to the chord AC
    // (curvature 2 h / (|AB| |BC|); h moves with each point's r-phi
    // displacement across the chord, b's whole, a's and c's by their share at
    // b's place along it), and the kick's part at x.
    const Scalar xFloor = 1.F / (cut.momentumCurvature * halfRMin);
    const Scalar m = fit.radius < 1.e29F ? 1.F / (cut.momentumCurvature * fit.radius) : 0.F;
    const Scalar acX = c.x - a.x;
    const Scalar acY = c.y - a.y;
    const Scalar ac = hypotOf(acX, acY);
    const Scalar nX = -acY / ac;
    const Scalar nY = acX / ac;
    const Scalar along = (((b.x - a.x) * acX) + ((b.y - a.y) * acY)) / (ac * ac);
    const auto across = [&](const PairPoint& p) { return ((nX * -p.y) + (nY * p.x)) / p.r; };
    const Scalar acrossA = (1.F - along) * across(a);
    const Scalar acrossB = across(b);
    const Scalar acrossC = along * across(c);
    const Scalar varH = (acrossB * acrossB * b.varRPhi) + (acrossA * acrossA * a.varRPhi) + (acrossC * acrossC * c.varRPhi);
    const Scalar sides = hypotOf(b.x - a.x, b.y - a.y) * hypotOf(c.x - b.x, c.y - b.y);
    const Scalar varPoints = 4.F * varH / (sides * sides * cut.momentumCurvature * cut.momentumCurvature);
    // The kick's curvature variance at the floor in x: the turning angle's
    // 2 / |AC| per radian, the angle the azimuth's -- the space angle's
    // variance over sin^2(theta).
    const Scalar sinTheta = detail::referenceSinTheta(a, c);
    const Scalar kickFloor = 4.F * kinkFloor / (sinTheta * sinTheta * ac * ac * cut.momentumCurvature * cut.momentumCurvature);
    // The expectations by the trapezoid rule on [0, 1/floor].
    Scalar sum = 0.F;
    Scalar sumSource = 0.F;
    Scalar sumKink = 0.F;
    for (std::int32_t step = 0; step <= kPosteriorSteps; ++step) {
      const Scalar x = xFloor * static_cast<Scalar>(step) / static_cast<Scalar>(kPosteriorSteps);
      const Scalar kink = scatterScale(x, kinkSlope, kinkLog);
      const Scalar s2 = varPoints + (kickFloor * kink);
      if (!(s2 > 0.F)) {
        continue;
      }
      const Scalar below = (m - x) * (m - x) / s2;
      const Scalar above = (m + x) * (m + x) / s2;
      const Scalar edge = step == 0 || step == kPosteriorSteps ? 0.5F : 1.F;
      const Scalar like = edge * (expOf(-0.5F * below) + expOf(-0.5F * above)) / sqrtOf(s2);
      sum += like;
      sumSource += like * scatterScale(x, sourceSlope, sourceLog);
      sumKink += like * kink;
    }
    if (!(sum > 0.F)) {
      return {};
    }
    return {.source = sumSource / sum, .kink = sumKink / sum};
  }

  /// The triplet \a a, \a b, \a c's z0 variances (`SeedingVertexCandidateVariances`).
  /// Its curvature reads the momentum only roughly: three points over the
  /// vertexing layers' span, the points' transverse errors and the kick at the
  /// middle one. So the weight's variance is its expectation given the
  /// curvature: the line's and the beam's part, and the scattering before
  /// and at \a a and the kick at \a b on the intercept through \a c (dz0/dz2
  /// of the line, the lever to \a c), each from the pass floor's to its
  /// expectation over x = 1/pT given the curvature's measurement m of x
  /// (`posteriorScales`, `scatterScale`: 1 / (beta pT)^2 and Highland's
  /// factor at x) -- a flat prior on [0, 1/floor], the likelihood a folded
  /// Gaussian (the curvature is unsigned) of the points' part of the middle
  /// point's sagitta and the kick's at x (the turning angle at \a b, 2 / |AC|
  /// per radian, `kinkScattering`). The reach's is the larger of that and `ownCurvature`'s: a
  /// candidate whose curvature reads it soft reaches as far as its own
  /// momentum lets it. Without a field both are `ownCurvature`'s, the floor's.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() SeedingVertexCandidateVariances operator()(const PairPoint& a, const PairPoint& b, const PairPoint& c, const SeedingVertexCandidateFit& fit) const
  {
    const Scalar own = ownCurvature(a, fit);
    const Scalar halfRMin = 0.5F * cut.twoRMin;
    if (!(halfRMin > 0.F) || !(cut.momentumCurvature > 0.F)) {
      return {.weight = own, .reach = own};
    }
    const Scalar slope = a.r > 0.F ? (a.z - fit.z0) / a.r : 0.F;
    const Scalar line = fit.varZ0Line + (slope * slope * varTransverse);
    SeedingVertexCandidateFit atFloor = fit;
    atFloor.radius = halfRMin;
    Scalar sourceLog = 0.F;
    const Scalar scatterFloor = sourceAcross(a, atFloor, sourceLog) * (1.F + (slope * slope));
    // Layer 1's kick on the intercept: the outer point moves by the lever
    // times the dip angle's kink, the weighted line's z0 by dz0/dz2 of that.
    const PairPoint points[3] = {a, b, c};
    Scalar w[3] = {};
    Scalar sw = 0.F;
    Scalar swr = 0.F;
    for (std::int32_t i = 0; i < 3; ++i) {
      w[i] = 1.F / (points[i].varZ > 1.e-12F ? points[i].varZ : 1.e-12F);
      sw += w[i];
      swr += w[i] * points[i].r;
    }
    const Scalar rMean = swr / sw;
    Scalar srr = 0.F;
    for (std::int32_t i = 0; i < 3; ++i) {
      srr += w[i] * (points[i].r - rMean) * (points[i].r - rMean);
    }
    const Scalar dz0dz2 = (w[2] / sw) - (rMean * w[2] * (c.r - rMean) / srr);
    const Scalar t2 = (c.z - b.z) / (c.r - b.r);
    const Scalar lever = (1.F + (t2 * t2)) * (c.r - b.r);
    const auto material = kinkMaterial(a, b, c);
    const Scalar kinkSlope = (c.z - a.z) / (c.r - a.r);
    const Scalar kinkFloor = tripletScattering(material, momentumCut(halfRMin, kinkSlope), detail::referenceSinTheta(a, c));
    const Scalar layer1Floor = dz0dz2 * dz0dz2 * lever * lever * kinkFloor;
    const auto scales = posteriorScales(a, b, c, fit, kinkFloor, slope, sourceLog, kinkSlope, material.spanLog);
    const Scalar posterior = line + (scatterFloor * scales.source) + (layer1Floor * scales.kink);
    return {.weight = posterior, .reach = o2::gpu::GPUCommonMath::Max(posterior, own)};
  }
};

/// A candidate's weight in its vertex's mean: 2^32 / its z0 variance in um^2,
/// truncated to an integer, so that the mean's sums are exact in any order.
inline constexpr Scalar kVertexWeightScale = 4294967296.F;

[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint64_t candidateWeight(Scalar varZ0CM2)
{
  const Scalar varUM2 = varZ0CM2 * 1.e8F;
  const Scalar weight = kVertexWeightScale / (varUM2 > 1.F ? varUM2 : 1.F);
  return static_cast<std::uint64_t>(weight);
}

/// The variance [um^2] of a \a weight (`candidateWeight`), of a weight of 0
/// that of 1.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar weightVariance(std::uint64_t weight)
{
  return kVertexWeightScale / static_cast<Scalar>(weight > 0U ? weight : 1U);
}

/// A candidate's count in the peak test in units of 1 / kCountUnit: one, or
/// with \a weightNSigma the share of its z0 error interval (from its
/// \a weight, `candidateWeight`), that many sigma either side, a \a window
/// [um] covers, min(1, w / (2 n sigma)), truncated: integer sums are exact
/// in any order.
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::int64_t candidateShare(std::uint64_t weight, std::int64_t window, Scalar weightNSigma)
{
  if (!(weightNSigma > 0.F)) {
    return kCountUnit;
  }
  const Scalar sigma = sqrtOf(weightVariance(weight));
  const Scalar share = static_cast<Scalar>(window) / (2.F * weightNSigma * sigma);
  return share >= 1.F ? kCountUnit : static_cast<std::int64_t>(share * static_cast<Scalar>(kCountUnit));
}

/// A candidate's frame and z from its key.
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::int64_t vertexKeyFrame(std::uint64_t key) { return static_cast<std::int64_t>(key >> 32U); }
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::int64_t vertexKeyZUM(std::uint64_t key) { return static_cast<std::int64_t>(key & 0xFFFFFFFFULL) - kVertexZOffsetUM; }

/// The ownership slot's key of measurement \a row of a triplet with
/// candidate key \a key: its frame and the row, so that a measurement in
/// triplets of two frames is owned in each apart.
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint64_t ownedSlotKey(std::uint64_t key, std::uint32_t row) { return (key & ~0xFFFFFFFFULL) | row; }

/// Whether a candidate at \a z [um] lies within \a halfWidth [um] of
/// \a centre: a vertex's claim, or its core.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool withinZ(std::int64_t z, Scalar centre, Scalar halfWidth)
{
  const auto zf = static_cast<Scalar>(z);
  const Scalar distance = zf > centre ? zf - centre : centre - zf;
  return distance <= halfWidth;
}

/// The half-width [um] about a vertex's centre within which it claims a
/// candidate of \a weight (`candidateWeight`), or owns a triplet's
/// measurements: the fixed \a claim, or \a nSigma of the candidate's own z0
/// error where that reaches farther. A claim narrow enough to keep two
/// collisions apart is narrower than a soft particle's candidates spread by
/// their scattering; these still go to their collision's vertex.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar claimReach(std::uint64_t weight, Scalar claim, Scalar nSigma)
{
  const Scalar own = nSigma * sqrtOf(weightVariance(weight));
  return own > claim ? own : claim;
}

/// The weighted mean [um] of a vertex's selected candidates and its variance
/// [um^2], 1 / the sum of their weights, from their integer sums: one float
/// form for the host's rounds and the device's.
struct ZMoments {
  Scalar mean = 0.F;
  Scalar varMean = 0.F;
};

[[nodiscard]] GPUhdi() GPUAlwaysInline() ZMoments zMoments(std::uint64_t weightSum, std::int64_t weightedZSum)
{
  ZMoments moments;
  if (weightSum != 0U) {
    moments.mean = static_cast<Scalar>(weightedZSum) / static_cast<Scalar>(weightSum);
    moments.varMean = kVertexWeightScale / static_cast<Scalar>(weightSum);
  }
  return moments;
}

/// Whether a candidate at \a z [um] with \a weight lies within \a nSigma of
/// its own and the mean's errors of the mean.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool withinError(std::int64_t z, std::uint64_t weight, const ZMoments& moments, Scalar nSigma)
{
  const auto zf = static_cast<Scalar>(z);
  const Scalar distance = zf > moments.mean ? zf - moments.mean : moments.mean - zf;
  const Scalar var = weightVariance(weight) + moments.varMean;
  return distance <= nSigma * sqrtOf(var);
}

/// A selected candidate's share of its vertex's scatter about the weighted
/// \a mean [um]: w^2 (z - mean)^2 / 2^32, its weight times its chi2, as an
/// integer, so that the sum is exact in any order.
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint64_t candidateScatter(std::int64_t z, std::uint64_t weight, Scalar mean)
{
  const Scalar residual = static_cast<Scalar>(z) - mean;
  const auto w = static_cast<Scalar>(weight);
  return static_cast<std::uint64_t>(w * (w / kVertexWeightScale) * residual * residual);
}

/// A claimed candidate's z chi2 about its vertex's weighted \a mean [um],
/// w (z - mean)^2 / 2^32, in units of 1 / kZChi2Scale as an integer, so that
/// the sum is exact in any order.
inline constexpr Scalar kZChi2Scale = 65536.F;
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint64_t candidateZChi2(std::int64_t z, std::uint64_t weight, Scalar mean)
{
  const Scalar residual = static_cast<Scalar>(z) - mean;
  return static_cast<std::uint64_t>((static_cast<Scalar>(weight) / kVertexWeightScale) * residual * residual * kZChi2Scale);
}

/// Whether a vertex of \a claimed candidates whose z chi2 sum is \a zChi2Sum
/// (`candidateZChi2`) is listed: its chi2 per n - 1 at most \a maxZChi2Ndf, or
/// no test (0), or a single candidate.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool zChi2Listed(std::uint64_t zChi2Sum, std::uint32_t claimed, Scalar maxZChi2Ndf)
{
  return !(maxZChi2Ndf > 0.F) || claimed < 2U || static_cast<Scalar>(zChi2Sum) / kZChi2Scale <= maxZChi2Ndf * static_cast<Scalar>(claimed - 1U);
}

/// The claim's half-width [um]: \a settings' claim, at least its window. A
/// round's centre lies in its window, so the vertex then claims every free
/// candidate of the window -- at least `minContributors` -- and the rounds
/// end; a narrower claim can leave a window of two clumps unclaimed, to win
/// every round again.
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::int64_t claimHalfWidth(std::int32_t claimUM, std::int32_t windowUM)
{
  return claimUM > windowUM ? claimUM : windowUM;
}

/// The half-width [um] a round's vertex claims and owns within: \a claim if
/// the \a reached free candidates within it agree in z about the round's
/// centre (their chi2 sum \a zChi2Sum, `candidateZChi2`, passes
/// `zChi2Listed`), else its \a window: a second collision inside the claim
/// keeps its candidates and measurements for a later round.
[[nodiscard]] GPUhdi() GPUAlwaysInline() Scalar roundClaim(std::uint64_t zChi2Sum, std::uint32_t reached, Scalar claim, Scalar window, Scalar maxZChi2Ndf)
{
  return zChi2Listed(zChi2Sum, reached, maxZChi2Ndf) ? claim : window;
}

/// Whether a candidate of transverse distance \a dca [cm] to the axis is
/// displaced for the median test (`dcaListed`): beyond \a maxMedianDcaUM, 0
/// for no test.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool candidateDisplaced(Scalar dca, std::int32_t maxMedianDcaUM)
{
  return maxMedianDcaUM > 0 && o2::gpu::GPUCommonMath::Abs(dca) * 1.e4F > static_cast<Scalar>(maxMedianDcaUM);
}

/// Whether a vertex of \a claimed candidates, \a displaced of them
/// (`candidateDisplaced`), is listed: fewer than half displaced, its
/// candidates' median distance to the axis within the scale -- of an even
/// count the upper of the middle two, so that a pair passes only if both its
/// candidates do (a count, no sort).
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool dcaListed(std::uint32_t displaced, std::uint32_t claimed)
{
  return 2U * displaced < claimed;
}

/// What a candidate's claim holds besides its vertex: free, or dropped -- a
/// measurement of it owned by a vertex of its frame.
inline constexpr std::int32_t kClaimFree = -1;
inline constexpr std::int32_t kClaimDropped = -2;

/// What a vertex's z and error come from: its selected candidates' weights
/// and weighted z [um] as integer sums, their scatter about the weighted mean
/// (`candidateScatter`), their count; and its claimed candidates' boxes'
/// extent.
struct SeedingVertexClaim {
  std::uint64_t weightSum = 0U;
  std::int64_t weightedZSum = 0;
  std::uint64_t scatterSum = 0U;
  std::int64_t count = 0;
  std::uint32_t earliestPS = 0U;
  std::uint32_t latestPS = 0U;
};

/// The seed of a vertex from its \a claim: z the selected candidates'
/// weighted mean, each weight the inverse of the candidate's z0 variance,
/// and its variance the larger of the model's, 1 / sum w, and the sandwich
/// one, sum w^2 (z - mean)^2 / (sum w)^2 times n / (n - 1): the scatter
/// covers what the model leaves out, the model a scatter from a handful of
/// residuals -- its box the claimed
/// ones' extent, its transverse spread \a beamSpot's. The host's rounds and
/// the device's read-back sums both end here.
[[nodiscard]] inline SeedingVertex seedingVertexOf(const SeedingVertexClaim& claim, const VertexConstraint& beamSpot)
{
  const auto moments = zMoments(claim.weightSum, claim.weightedZSum);
  Scalar varMeanUM2 = moments.varMean;
  if (claim.count > 1 && claim.weightSum != 0U) {
    const auto weightSum = static_cast<Scalar>(claim.weightSum);
    const auto n = static_cast<Scalar>(claim.count);
    const Scalar sandwich = (kVertexWeightScale / weightSum) * (static_cast<Scalar>(claim.scatterSum) / weightSum) * (n / (n - 1.F));
    varMeanUM2 = sandwich > varMeanUM2 ? sandwich : varMeanUM2;
  }
  return {
    .timePS = claim.earliestPS,
    .widthPS = claim.latestPS - claim.earliestPS,
    .z = moments.mean * 1.e-4F,
    .varZ = varMeanUM2 * 1.e-8F,
    .varTransverse = static_cast<Scalar>(beamSpot.sigmaTransverse * beamSpot.sigmaTransverse),
  };
}

/// Triplet \a triplet's three rows, innermost first; the column sets are
/// anything with the tracklets' `source`/`target` and the triplets'
/// `first`/`second`, as `SeedingVertexer::find` takes them.
template <typename Tracklets, typename Triplets>
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::array<std::uint32_t, 3> tripletRows(const Tracklets& tracklets, const Triplets& triplets, std::uint32_t triplet)
{
  const auto first = triplets.first[triplet];
  return {tracklets.source[first], tracklets.target[first], tracklets.target[triplets.second[triplet]]};
}

/// One triplet as a vertex candidate: its fit (`vertexCandidate`) into
/// \a fit, its weights from \a errors (`candidateWeight` of
/// `errors(a, b, c, fit)`'s two variances) into \a weight, for its vertex's
/// mean, and \a reachWeight, for its reach, none for a degenerate triplet;
/// its rows' time box into \a box; \a term as `vertexCandidate` takes it.
/// The host's map and a device's are this.
template <typename Measurements, typename Tracklets, typename Triplets, typename Errors>
GPUhdi() GPUAlwaysInline() SeedingVertexCandidateStatus measureCandidate(const Measurements& measurements, const Tracklets& tracklets, const Triplets& triplets, std::uint32_t triplet, const SeedingVertexerSettings& settings, const Errors& errors, SeedingVertexCandidateFit& fit, std::uint64_t& weight, std::uint64_t& reachWeight, TimeEstPS& box, BeamTerm* term)
{
  const auto rows = tripletRows(tracklets, triplets, triplet);
  const auto pa = pairPointAt(measurements, rows[0]);
  const auto pb = pairPointAt(measurements, rows[1]);
  const auto pc = pairPointAt(measurements, rows[2]);
  const auto status = vertexCandidate(pa, pb, pc, measurements.timePS[rows[1]], settings, errors, fit, term);
  weight = 0U;
  reachWeight = 0U;
  if (status != SeedingVertexCandidateStatus::kDegenerate) {
    const auto variances = errors(pa, pb, pc, fit);
    weight = candidateWeight(variances.weight);
    reachWeight = candidateWeight(variances.reach);
  }
  box = timeBoxAt(measurements, rows[0]);
  box += timeBoxAt(measurements, rows[1]);
  box += timeBoxAt(measurements, rows[2]);
  return status;
}

/// The frames a slice's seeding vertexer finds vertices in: those whose start -- a
/// candidate's middle measurement's box start, its key's frame -- lies in
/// `[beginPS, endPS)`, the frames whose block is in the slice's core
/// (`ownedFrames`). Every frame starts in one core, so the slices' lists
/// add up to the timeframe's, each vertex once; the frame's triplets are all
/// in the slice that owns it, its gate reaching along every link the pass
/// takes.
struct OwnedFrames {
  std::int64_t beginPS = 0;
  std::int64_t endPS = std::int64_t{1} << 32U; ///< past every box start

  [[nodiscard]] GPUhdi() GPUAlwaysInline() constexpr bool owns(std::int64_t framePS) const { return framePS >= beginPS && framePS < endPS; }
};

/// The frames whose start's block (`blockOfPS`) lies in \a core of
/// \a geometry: from the first time in its first block to the first in the
/// block after it, to the end with the timeframe's last block.
template <typename Geometry, typename Blocks>
[[nodiscard]] constexpr OwnedFrames ownedFrames(const Geometry& geometry, const Blocks& core)
{
  const auto firstPS = [&](std::int32_t block) -> std::int64_t {
    if (block >= geometry.blockCount()) {
      return OwnedFrames{}.endPS;
    }
    const std::int64_t start = geometry.blockStart(block);
    return block <= 0 || start <= 0 ? 0 : (start + geometry.partsPerPS() - 1) / geometry.partsPerPS();
  };
  return {.beginPS = firstPS(core.begin), .endPS = firstPS(core.end)};
}

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host's results, not in a kernel unit
/// What the seeding vertexer found in one timeframe, or in one slice's frames.
struct SeedingVertexerResult {
  std::vector<SeedingVertex> vertices;     ///< a timeframe's in `orderVertices`'s order
  std::vector<std::uint32_t> contributors; ///< per vertex: the candidates it claimed
  /// `tripletVertex`'s codes other than a vertex's index: a free candidate;
  /// none (cut, degenerate or deduplicated); another slice's (its frame not
  /// owned).
  static constexpr std::int32_t kFree = -1;
  static constexpr std::int32_t kNone = -2;
  static constexpr std::int32_t kNotOwned = -3;
  /// Per triplet: the vertex that claimed it, else kFree, kNone or
  /// kNotOwned. Filled when asked for.
  std::vector<std::int32_t> tripletVertex;
  /// The triplets given and the accepted ones count every triplet of a
  /// slice, its halo's too: over slices they add up the slices' work.
  std::uint32_t triplets = 0U;
  std::uint32_t accepted = 0U;   ///< the candidates past the cuts
  std::uint32_t candidates = 0U; ///< those kept, cluster-disjoint, of the frames owned
  std::uint32_t rounds = 0U;     ///< the most rounds any frame took, the last finding nothing included
};

/// A triplet's rows -- its first, middle and last measurement -- and the
/// vertex that claimed it, else `SeedingVertexerResult::kFree` or `kNone`: the
/// seeding-vertex pass's claims over all its slices.
struct TripletClaim {
  std::array<std::uint32_t, 3> rows{};
  std::int32_t vertex = SeedingVertexerResult::kNone;
};

/// A slice's vertices and counts after \a into's, as the pass gathers the
/// timeframe's slice by slice, frame by frame; `orderVertices` orders the
/// whole list after the last slice. The per-triplet claims are each slice's
/// own and stay out.
inline void appendVertices(SeedingVertexerResult& into, const SeedingVertexerResult& slice)
{
  into.vertices.insert(into.vertices.end(), slice.vertices.begin(), slice.vertices.end());
  into.contributors.insert(into.contributors.end(), slice.contributors.begin(), slice.contributors.end());
  into.triplets += slice.triplets;
  into.accepted += slice.accepted;
  into.candidates += slice.candidates;
  into.rounds = into.rounds > slice.rounds ? into.rounds : slice.rounds;
}

/// \a found's vertices and their contributor counts in the seeding vertices'
/// order: by time (the box's start), then the more contributors first, then
/// the smaller z variance; equal ones in the order found. A vertex's box
/// spans its contributors' boxes, which a frame margin lets start in the
/// frame before the one it was found in, so the frames' order alone is not
/// the time's. Returns each vertex's place in the new order, by its place in
/// the old.
inline std::vector<std::int32_t> orderVertices(SeedingVertexerResult& found)
{
  const auto n = static_cast<std::uint32_t>(found.vertices.size());
  std::vector<std::uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0U);
  std::ranges::stable_sort(order, [&](std::uint32_t a, std::uint32_t b) {
    const auto& first = found.vertices[a];
    const auto& second = found.vertices[b];
    if (first.timePS != second.timePS) {
      return first.timePS < second.timePS;
    }
    if (found.contributors[a] != found.contributors[b]) {
      return found.contributors[a] > found.contributors[b];
    }
    return first.varZ < second.varZ;
  });
  std::vector<std::int32_t> placeOf(n);
  std::vector<SeedingVertex> vertices(n);
  std::vector<std::uint32_t> contributors(n);
  for (std::uint32_t place = 0; place < n; ++place) {
    placeOf[order[place]] = static_cast<std::int32_t>(place);
    vertices[place] = found.vertices[order[place]];
    contributors[place] = found.contributors[order[place]];
  }
  found.vertices.swap(vertices);
  found.contributors.swap(contributors);
  return placeOf;
}
#endif

#ifndef GPUCA_GPUCODE_DEVICE

/// One round's vertex as `SeedingVertexer::findInFrame` claims it, for its observer:
/// the round (from 1), the winning window's first candidate \a peak, the
/// window's free candidates' mean \a centre [um], the half-width it claimed
/// within (`roundClaim`), its index \a id in the claims, its claimed
/// candidates' count, the weight sum and count of those in its fit, and its
/// seed and whether it is listed.
struct SeedingVertexerRound {
  std::uint32_t round = 0U;
  std::uint32_t peak = 0U;
  Scalar centre = 0.F;
  Scalar claim = 0.F;
  std::int32_t id = 0;
  std::uint32_t contributors = 0U;
  std::uint64_t weightSum = 0U;
  std::uint32_t selected = 0U;
  SeedingVertex seed;
  bool listed = true;
};

/// What the observer of a frame's rounds sees (`SeedingVertexer::findInFrame`); the
/// default sees nothing and compiles to nothing:
///  - each round's vertex once it has claimed, with the claims as they then
///    are (its candidates hold its index);
///  - each source whose measurements it owns;
///  - each free candidate dropped as one of its measurements is owned;
///  - the end of the rounds, with the claims before the list renumbers them.
struct NoSeedingVertexerObserver {
  void vertex(const SeedingVertexerRound& /*round*/, std::span<const std::int32_t> /*claims*/) const {}
  void owns(std::uint32_t /*source*/) const {}
  void dropped(std::uint32_t /*candidate*/) const {}
  void end(std::span<const std::int32_t> /*claims*/) const {}
};

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
/// The seeding vertexer on the host. Its whole work is the candidate map, one sort
/// and the rounds of each frame, the frames in parallel in \a arena if given.
class SeedingVertexer
{
 public:
  explicit SeedingVertexer(const SeedingVertexerSettings& settings, const VertexConstraint& beamSpot) : mSettings(settings), mBeamSpot(beamSpot) {}

  [[nodiscard]] const SeedingVertexerSettings& settings() const { return mSettings; }

  /// A frame's candidate, a source of its ownership and a vertex found, as
  /// `findInFrame` takes and gives them.
  struct Candidate {
    std::uint64_t key = 0U;
    std::uint32_t triplet = 0U;
    TimeEstPS box;                        ///< the triplet's, its boxes' intersection
    std::uint64_t weight = 0U;            ///< in its vertex's mean (`candidateWeight`)
    std::uint64_t reachWeight = 0U;       ///< for its reach (`claimReach`)
    std::array<std::uint32_t, 3> slots{}; ///< its measurements' ownership slots
    bool displaced = false;               ///< for the median test (`candidateDisplaced`)
  };

  /// A triplet whose measurements a vertex can own: every one of the owned
  /// frames but the degenerate, the cut ones too.
  struct Source {
    std::uint64_t key = 0U;
    std::uint32_t triplet = 0U;
    std::uint64_t reachWeight = 0U; ///< its z0 error's for its reach (`candidateWeight`)
    std::array<std::uint32_t, 3> slots{};
  };

  struct Found {
    SeedingVertex seed;
    std::uint32_t contributors = 0U;
    bool listed = true; ///< its claimed candidates agree in z and pass the axis (`zChi2Listed`, `dcaListed`)
  };

  /// The vertices of one timeframe from the seeding-vertex pass's triplets:
  /// \a measurements the frame's columns, \a tracklets and \a triplets the
  /// pass's stage outputs (a slice's, or one over the timeframe), each with its
  /// element count. A frame is the middle measurements' box start; a vertex's
  /// box spans its claimed triplets'.
  /// \a errors gives a candidate's z0 variance from its first point and its
  /// fit (`ScatteringErrors`), its weight in its vertex's mean. The work arrays,
  /// as long as the triplets, live on \a pool (the pass's; the default
  /// resource without one), so that its limit and its peak see them;
  /// the result is the
  /// caller's. The vertices are \a owned's frames' only: a slice's, whose
  /// deduplication still sees every candidate it has, so that a frame's
  /// comes out as in one slice over the timeframe.
  template <typename Measurements, typename Tracklets, typename Triplets, typename Errors>
  [[nodiscard]] SeedingVertexerResult find(const Measurements& measurements, const Tracklets& tracklets, const Triplets& triplets, std::uint32_t tripletCount, detail::TaskArena* arena, bool keepTripletVertex, const Errors& errors, std::pmr::memory_resource* pool = nullptr, const OwnedFrames& owned = {}) const
  {
    std::pmr::memory_resource* const resource = pool != nullptr ? pool : std::pmr::get_default_resource();
    SeedingVertexerResult result;
    result.triplets = tripletCount;
    // Candidates: in triplet order; the key 0 marks a degenerate
    // triplet (no frame 0 candidate has z at -2^31 um), a cut one has its
    // key too. A triplet's box is its three boxes' intersection, not empty by
    // the triplet cut.
    BoundedVector<std::uint64_t> keys(tripletCount, 0U, resource);
    BoundedVector<Scalar> chi2(tripletCount, 0.F, resource);
    BoundedVector<std::uint64_t> weights(tripletCount, 0U, resource);
    BoundedVector<std::uint64_t> reachWeights(tripletCount, 0U, resource);
    BoundedVector<TimeEstPS> boxes(tripletCount, resource);
    BoundedVector<std::uint8_t> displaced(tripletCount, 0U, resource);
    BoundedVector<SeedingVertexCandidateStatus> status(tripletCount, SeedingVertexCandidateStatus::kDegenerate, resource);
    // body(begin, end) over [0, n) in \a arena, in pieces of \a grain, or at once.
    const auto parallel = [&](std::uint32_t n, std::uint32_t grain, const auto& body) {
      if (arena != nullptr) {
        detail::parallelFor(*arena, 0U, n, grain, body);
      } else {
        body(0U, n);
      }
    };
    const auto map = [&](std::uint32_t begin, std::uint32_t end) {
      for (auto t = begin; t < end; ++t) {
        SeedingVertexCandidateFit fit;
        status[t] = measureCandidate(measurements, tracklets, triplets, t, mSettings, errors, fit, weights[t], reachWeights[t], boxes[t], nullptr);
        keys[t] = fit.key;
        chi2[t] = fit.chi2RZ;
        displaced[t] = candidateDisplaced(fit.dca, mSettings.maxMedianDcaUM) ? 1U : 0U;
      }
    };
    parallel(tripletCount, 4096U, map);
    BoundedVector<std::uint32_t> accepted(resource);
    accepted.reserve(tripletCount);
    for (std::uint32_t t = 0; t < tripletCount; ++t) {
      if (status[t] == SeedingVertexCandidateStatus::kAccepted) {
        accepted.push_back(t);
      }
    }
    result.accepted = static_cast<std::uint32_t>(accepted.size());
    // The deduplication: in increasing chi2, the lower triplet first on
    // ties, each accepted candidate kept if none of its clusters is a kept
    // one's; kept ones in triplet order.
    BoundedVector<std::uint32_t> byChi2(accepted, resource);
    std::ranges::stable_sort(byChi2, {}, [&](std::uint32_t t) { return chi2[t]; });
    std::uint32_t rowEnd = 0U;
    for (const auto t : accepted) {
      rowEnd = std::max(rowEnd, std::ranges::max(tripletRows(tracklets, triplets, t)) + 1U);
    }
    BoundedVector<std::uint8_t> kept(tripletCount, 0U, resource);
    BoundedVector<std::uint8_t> taken(rowEnd, 0U, resource);
    for (const auto t : byChi2) {
      const auto rows = tripletRows(tracklets, triplets, t);
      if (std::ranges::none_of(rows, [&](std::uint32_t row) { return taken[row] != 0U; })) {
        kept[t] = 1U;
        for (const auto row : rows) {
          taken[row] = 1U;
        }
      }
    }
    // The ownership's sources: every triplet of the owned
    // frames but the degenerate, by key, and each measurement of a frame's
    // triplets one slot, (frame << 32) | row, so that frames own apart.
    BoundedVector<Source> sources(resource);
    for (std::uint32_t t = 0; t < tripletCount; ++t) {
      if (status[t] != SeedingVertexCandidateStatus::kDegenerate && owned.owns(vertexKeyFrame(keys[t]))) {
        sources.push_back({.key = keys[t], .triplet = t, .reachWeight = reachWeights[t]});
      }
    }
    std::ranges::stable_sort(sources, {}, &Source::key);
    BoundedVector<std::uint64_t> slotKeys(resource);
    slotKeys.reserve(3U * sources.size());
    for (const auto& source : sources) {
      for (const auto row : tripletRows(tracklets, triplets, source.triplet)) {
        slotKeys.push_back(ownedSlotKey(source.key, row));
      }
    }
    std::ranges::sort(slotKeys);
    const auto repeated = std::ranges::unique(slotKeys);
    slotKeys.erase(repeated.begin(), repeated.end());
    const auto slotsOf = [&](std::uint64_t key, std::uint32_t triplet) {
      std::array<std::uint32_t, 3> slots{};
      const auto rows = tripletRows(tracklets, triplets, triplet);
      for (std::uint32_t k = 0; k < 3U; ++k) {
        slots[k] = static_cast<std::uint32_t>(std::ranges::lower_bound(slotKeys, ownedSlotKey(key, rows[k])) - slotKeys.begin());
      }
      return slots;
    };
    parallel(static_cast<std::uint32_t>(sources.size()), 4096U, [&](std::uint32_t begin, std::uint32_t end) {
      for (auto i = begin; i < end; ++i) {
        sources[i].slots = slotsOf(sources[i].key, sources[i].triplet);
      }
    });
    BoundedVector<std::uint8_t> ownedSlots(slotKeys.size(), 0U, resource);
    BoundedVector<Candidate> candidates(resource);
    candidates.reserve(accepted.size());
    for (const auto t : accepted) {
      if (kept[t] != 0U && owned.owns(vertexKeyFrame(keys[t]))) {
        candidates.push_back({.key = keys[t], .triplet = t, .box = boxes[t], .weight = weights[t], .reachWeight = reachWeights[t], .slots = slotsOf(keys[t], t), .displaced = displaced[t] != 0U});
      }
    }
    const auto candidateCount = static_cast<std::uint32_t>(candidates.size());
    result.candidates = candidateCount;
    // Order: one stable sort, so that equal keys keep the triplets' order.
    std::ranges::stable_sort(candidates, {}, &Candidate::key);
    // Rounds: the frames' segments, and each frame's rounds.
    BoundedVector<std::uint32_t> frameBegin(resource);
    for (std::uint32_t i = 0; i < candidateCount; ++i) {
      if (i == 0U || vertexKeyFrame(candidates[i].key) != vertexKeyFrame(candidates[i - 1U].key)) {
        frameBegin.push_back(i);
      }
    }
    frameBegin.push_back(candidateCount);
    const auto frames = static_cast<std::uint32_t>(frameBegin.size()) - 1U;
    BoundedVector<BoundedVector<Found>> found(frames, BoundedVector<Found>(resource), resource);
    BoundedVector<std::int32_t> claimedBy(candidates.size(), kClaimFree, resource);
    BoundedVector<std::uint32_t> rounds(frames, 0U, resource);
    const auto rounder = [&](std::uint32_t begin, std::uint32_t end) {
      for (auto f = begin; f < end; ++f) {
        const std::span<const Candidate> segment{candidates.data() + frameBegin[f], frameBegin[f + 1U] - frameBegin[f]};
        const std::span<std::int32_t> claims{claimedBy.data() + frameBegin[f], segment.size()};
        const auto frame = vertexKeyFrame(segment.front().key);
        const auto first = std::ranges::lower_bound(sources, frame, {}, [](const Source& source) { return vertexKeyFrame(source.key); });
        const auto last = std::ranges::upper_bound(sources, frame, {}, [](const Source& source) { return vertexKeyFrame(source.key); });
        rounds[f] = findInFrame(segment, claims, found[f], {first, last}, ownedSlots);
      }
    };
    parallel(frames, 1U, rounder);
    // Seeds: the list, in frame order and each frame's in z; the claims renumbered.
    BoundedVector<std::int32_t> firstOfFrame(frames, 0, resource);
    for (std::uint32_t f = 0; f < frames; ++f) {
      firstOfFrame[f] = static_cast<std::int32_t>(result.vertices.size());
      result.rounds = std::max(result.rounds, rounds[f]);
      for (const auto& vertex : found[f]) {
        result.vertices.push_back(vertex.seed);
        result.contributors.push_back(vertex.contributors);
      }
    }
    // Each candidate's vertex in the list: free, a dropped one too.
    BoundedVector<std::int32_t> vertexOf(candidates.size(), SeedingVertexerResult::kFree, resource);
    for (std::uint32_t f = 0; f < frames; ++f) {
      for (auto i = frameBegin[f]; i < frameBegin[f + 1U]; ++i) {
        if (claimedBy[i] >= 0) {
          vertexOf[i] = firstOfFrame[f] + claimedBy[i];
        }
      }
    }
    if (keepTripletVertex) {
      result.tripletVertex.assign(tripletCount, SeedingVertexerResult::kNone);
      for (std::uint32_t t = 0; t < tripletCount; ++t) {
        if (!owned.owns(measurements.timePS[tracklets.target[triplets.first[t]]])) {
          result.tripletVertex[t] = SeedingVertexerResult::kNotOwned;
        }
      }
      for (std::uint32_t i = 0; i < candidateCount; ++i) {
        result.tripletVertex[candidates[i].triplet] = vertexOf[i];
      }
    }
    return result;
  }

  /// The rounds of one frame's \a segment, sorted by z, claiming into
  /// \a claims (kClaimFree, kClaimDropped, else the vertex's index in \a found);
  /// \a found sorted by z at the end. After each vertex, the measurements of
  /// the frame's \a sources (sorted by z) within their reach become owned in
  /// \a ownedSlots, and the free candidates with an owned one are dropped.
  /// The rounds taken, the last included. \a observe sees each round
  /// (`NoSeedingVertexerObserver`).
  template <typename Observer = NoSeedingVertexerObserver>
  std::uint32_t findInFrame(std::span<const Candidate> segment, std::span<std::int32_t> claims, BoundedVector<Found>& found, std::span<const Source> sources, std::span<std::uint8_t> ownedSlots, const Observer& observe = {}) const
  {
    const auto n = static_cast<std::uint32_t>(segment.size());
    std::pmr::memory_resource* const resource = found.get_allocator().resource();
    BoundedVector<std::int64_t> z(n, resource);
    for (std::uint32_t i = 0; i < n; ++i) {
      z[i] = vertexKeyZUM(segment[i].key);
    }
    const auto at = [&](std::int64_t value) { return static_cast<std::uint32_t>(std::ranges::lower_bound(z, value) - z.begin()); };
    const std::int64_t window = mSettings.windowUM;
    const std::int64_t claim = claimHalfWidth(mSettings.claimUM, mSettings.windowUM);
    // A candidate's and a source's reach (`claimReach`) at the claim \a c,
    // and the farthest of the frame's at the full claim, which bounds the
    // scans for them.
    const auto reachAt = [&](std::uint64_t weight, Scalar c) { return claimReach(weight, c, mSettings.clipNSigma); };
    const auto reachOf = [&](std::uint64_t weight) { return reachAt(weight, static_cast<Scalar>(claim)); };
    auto farthest = static_cast<Scalar>(claim);
    for (const auto& candidate : segment) {
      farthest = std::max(farthest, reachOf(candidate.reachWeight));
    }
    auto farthestSource = static_cast<Scalar>(claim);
    for (const auto& source : sources) {
      farthestSource = std::max(farthestSource, reachOf(source.reachWeight));
    }
    // The test (2W - S)^2 >= 2 k^2 S, with W the window's count and S the
    // two sidebands': the excess over the sidebands' mean against k times its
    // root, squared.
    const Scalar k2 = 2.F * mSettings.significance * mSettings.significance;
    BoundedVector<std::uint32_t> count(n + 1U, 0U, resource);
    // The peak test's counts (`candidateShare`): all the frame's candidates'
    // once, the free ones' each round.
    BoundedVector<std::int64_t> shareAll(n + 1U, 0, resource);
    BoundedVector<std::int64_t> shareFree(n + 1U, 0, resource);
    for (std::uint32_t i = 0; i < n; ++i) {
      shareAll[i + 1U] = shareAll[i] + candidateShare(segment[i].weight, window, mSettings.weightNSigma);
    }
    const auto countAll = [&](std::int64_t low, std::int64_t high) { return shareAll[at(high)] - shareAll[at(low)]; };
    std::uint32_t rounds = 0U;
    while (true) {
      ++rounds;
      for (std::uint32_t i = 0; i < n; ++i) {
        count[i + 1U] = count[i] + (claims[i] == kClaimFree ? 1U : 0U);
        shareFree[i + 1U] = shareFree[i] + (claims[i] == kClaimFree ? shareAll[i + 1U] - shareAll[i] : 0);
      }
      const auto countIn = [&](std::int64_t low, std::int64_t high) { return shareFree[at(high)] - shareFree[at(low)]; };
      std::int64_t bestExcess = 0;
      std::uint32_t best = n;
      for (std::uint32_t i = 0; i < n; ++i) {
        if (claims[i] != kClaimFree) {
          continue;
        }
        const auto excess = peakExcess(z[i], window, claim, mSettings.minContributors, k2, countIn, countAll);
        if (excess <= bestExcess) {
          continue;
        }
        bestExcess = excess;
        best = i;
      }
      if (best == n) {
        observe.end(claims);
        break;
      }
      // The centre: the mean of the window's free candidates.
      const auto windowEnd = at(z[best] + window);
      std::int64_t sum = 0;
      for (auto i = best; i < windowEnd; ++i) {
        sum += claims[i] == kClaimFree ? z[i] : 0;
      }
      const auto members = static_cast<std::int64_t>(count[windowEnd] - count[best]);
      const Scalar centre = static_cast<Scalar>(sum) / static_cast<Scalar>(members);
      // The round's claim (`roundClaim`): the free candidates within their
      // reach of the centre, their z chi2 about it.
      const auto scanBegin = at(static_cast<std::int64_t>(centre - farthest) - 1);
      std::uint64_t reachZChi2 = 0U;
      std::uint32_t reached = 0U;
      for (auto i = scanBegin; i < n && static_cast<Scalar>(z[i]) <= centre + farthest; ++i) {
        if (claims[i] == kClaimFree && withinZ(z[i], centre, reachOf(segment[i].reachWeight))) {
          reachZChi2 += candidateZChi2(z[i], segment[i].weight, centre);
          ++reached;
        }
      }
      const Scalar roundClaimUM = roundClaim(reachZChi2, reached, static_cast<Scalar>(claim), static_cast<Scalar>(window), mSettings.maxZChi2Ndf);
      // Claim each free candidate within its reach.
      const auto id = static_cast<std::int32_t>(found.size());
      Found vertex;
      BoundedVector<std::int64_t> claimed(resource);
      BoundedVector<std::uint64_t> claimedWeight(resource);
      std::uint32_t earliest = std::numeric_limits<std::uint32_t>::max();
      std::uint32_t latest = 0U;
      std::uint32_t displacedCount = 0U;
      for (auto i = scanBegin; i < n && static_cast<Scalar>(z[i]) <= centre + farthest; ++i) {
        if (claims[i] != kClaimFree || !withinZ(z[i], centre, reachAt(segment[i].reachWeight, roundClaimUM))) {
          continue;
        }
        claims[i] = id;
        ++vertex.contributors;
        displacedCount += segment[i].displaced ? 1U : 0U;
        earliest = std::min(earliest, segment[i].box.lower());
        latest = std::max(latest, segment[i].box.upper());
        claimed.push_back(z[i]);
        claimedWeight.push_back(segment[i].weight);
      }
      // The vertex's z and error: the weighted mean of a selection grown from
      // the core within the window, by the claimed candidates within
      // clipNSigma of their own and the mean's errors of it, until none joins.
      BoundedVector<std::uint8_t> selected(claimed.size(), 0U, resource);
      std::uint64_t weightSum = 0U;
      std::int64_t weightedZSum = 0;
      std::int64_t selectedCount = 0;
      const auto select = [&](std::uint32_t k) {
        selected[k] = 1U;
        weightSum += claimedWeight[k];
        weightedZSum += static_cast<std::int64_t>(claimedWeight[k]) * claimed[k];
        ++selectedCount;
      };
      for (std::uint32_t k = 0; k < claimed.size(); ++k) {
        if (withinZ(claimed[k], centre, static_cast<Scalar>(window))) {
          select(k);
        }
      }
      for (bool grew = true; grew;) {
        grew = false;
        const auto moments = zMoments(weightSum, weightedZSum);
        for (std::uint32_t k = 0; k < claimed.size(); ++k) {
          if (selected[k] == 0U && withinError(claimed[k], claimedWeight[k], moments, mSettings.clipNSigma)) {
            select(k);
            grew = true;
          }
        }
      }
      const auto settled = zMoments(weightSum, weightedZSum);
      std::uint64_t scatterSum = 0U;
      std::uint64_t zChi2Sum = 0U;
      for (std::uint32_t k = 0; k < claimed.size(); ++k) {
        if (selected[k] != 0U) {
          scatterSum += candidateScatter(claimed[k], claimedWeight[k], settled.mean);
        }
        zChi2Sum += candidateZChi2(claimed[k], claimedWeight[k], settled.mean);
      }
      vertex.listed = zChi2Listed(zChi2Sum, vertex.contributors, mSettings.maxZChi2Ndf) && dcaListed(displacedCount, vertex.contributors);
      vertex.seed = seedingVertexOf({.weightSum = weightSum, .weightedZSum = weightedZSum, .scatterSum = scatterSum, .count = selectedCount, .earliestPS = earliest, .latestPS = latest}, mBeamSpot);
      found.push_back(vertex);
      observe.vertex(SeedingVertexerRound{.round = rounds, .peak = best, .centre = centre, .claim = roundClaimUM, .id = id, .contributors = vertex.contributors, .weightSum = weightSum, .selected = static_cast<std::uint32_t>(selectedCount), .seed = vertex.seed, .listed = vertex.listed}, claims);
      // The vertex owns the measurements of the frame's triplets within
      // their reach; the free candidates with an owned one are dropped before
      // the next round counts.
      const auto sourceZ = [](const Source& source) { return vertexKeyZUM(source.key); };
      for (auto it = std::ranges::lower_bound(sources, static_cast<std::int64_t>(centre - farthestSource) - 1, {}, sourceZ); it != sources.end() && static_cast<Scalar>(sourceZ(*it)) <= centre + farthestSource; ++it) {
        if (withinZ(sourceZ(*it), centre, reachAt(it->reachWeight, roundClaimUM))) {
          observe.owns(static_cast<std::uint32_t>(it - sources.begin()));
          for (const auto slot : it->slots) {
            ownedSlots[slot] = 1U;
          }
        }
      }
      for (std::uint32_t i = 0; i < n; ++i) {
        if (claims[i] == kClaimFree && std::ranges::any_of(segment[i].slots, [&](std::uint32_t slot) { return ownedSlots[slot] != 0U; })) {
          claims[i] = kClaimDropped;
          observe.dropped(i);
        }
      }
    }
    // The frame's listed vertices by z, ties by the order found, and the
    // claims renumbered to match; an unlisted vertex's candidates free.
    BoundedVector<std::uint32_t> order(resource);
    for (std::uint32_t v = 0; v < found.size(); ++v) {
      if (found[v].listed) {
        order.push_back(v);
      }
    }
    std::ranges::stable_sort(order, {}, [&](std::uint32_t v) { return found[v].seed.z; });
    BoundedVector<std::int32_t> placeOf(found.size(), kClaimFree, resource);
    BoundedVector<Found> sorted(resource);
    sorted.reserve(found.size());
    for (std::uint32_t place = 0; place < order.size(); ++place) {
      placeOf[order[place]] = static_cast<std::int32_t>(place);
      sorted.push_back(found[order[place]]);
    }
    for (auto& owner : claims) {
      owner = owner < 0 ? owner : placeOf[static_cast<std::uint32_t>(owner)];
    }
    found.swap(sorted);
    return rounds;
  }

 private:
  SeedingVertexerSettings mSettings;
  VertexConstraint mBeamSpot;
};
#endif

#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_SEEDINGVERTEXSTAGE_H_

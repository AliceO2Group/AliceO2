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

/// \file DecayVertexFit.h
/// \brief One decay vertex fitted from its charged daughters' fitted tracks:
///        the vertex and every daughter's momentum at it.
///
/// The parameters are the vertex V and, per daughter, its direction and q/p
/// at V (phi, theta, q/p; Billoir's choice). A daughter enters as its fitted
/// state on its innermost measurement, which holds all its rows'
/// information, carried inward with its species' mass and the material
/// between (`carryInward`) to the perigee plane about the current vertex: the
/// plane through the vertex's transverse point along the beam, normal to the
/// daughter's direction at its closest approach (`perigeePlaneOf`). Its five
/// parameters there and their covariance are the measurement. The
/// prediction is the helix from V with the daughter's parameters to that
/// plane, exact in a uniform field: V and the plane are close, so no
/// material lies between. Its derivatives come from forward differentiation
/// of the same formula, exact to rounding.
///
/// Gauss-Newton on all parameters at once (one dense normal matrix, 3 + 3N
/// wide): every iteration carries the daughters anew to the plane about the
/// latest vertex, so the material and the transport follow the vertex. A
/// step that raises the chi2 is halved. The vertices' start is the caller's;
/// `decayFitStart` gives the closest approach of the first two daughters'
/// helices in the transverse plane.
///
/// The fit is in double: the states come in as floats.

#ifndef GTRK_VERTEXING_DECAYVERTEXFIT_H_
#define GTRK_VERTEXING_DECAYVERTEXFIT_H_

#include "GenericTracking/Base/FixedVector.h"
#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/GSFTrackFitter.h"
#include "GenericTracking/Tracking/HypothesisRefit.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackFitterUtils.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Vertexing/DecayFitConstraints.h"
#include "GenericTracking/Vertexing/DecayFitMath.h"
#include "GenericTracking/Vertexing/VertexFit.h"

#include "DetectorsBase/MatCell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <utility>

namespace o2::gtrk
{

/// A daughter as the fit takes it.
struct DecayDaughter {
  BoundTrackState innermost; ///< fitted, on `surface`; an electron's its mixture's collapse
  TrackingSurface surface;   ///< its innermost measurement's plane
  Propagator propagator;     ///< the field, with the daughter's species' mass and |q|
  double mass = 0.;          ///< [GeV]
  /// An electron's Gaussian-sum fit there: carried as a mixture, its
  /// radiation on the way taken (`takeRadiation`), and collapsed on the plane;
  /// no components for any other daughter.
  GSFMixture<BetheHeitlerLoss::kMixture> mixture{};
  /// A neutral daughter: a line, its q/p its 1/p (an unmeasured one, below).
  bool neutral = false;
  /// A particle not seen at all (a neutrino, a photon, a pi0 as a whole),
  /// neutral: no measurement, its momentum fitted through the constraints
  /// (its mother's mass and production point fix three components); its
  /// start the caller's, `innermost`'s phi, theta and 1/p.
  bool unmeasured = false;
  /// The daughter's charge [e], its propagator's |q| with q/p's sign; 0 for a neutral one.
  [[nodiscard]] GPUhdi() double charge() const
  {
    const auto magnitude = static_cast<double>(propagator.absCharge);
    return neutral ? 0. : (innermost.qOverP() > 0.F ? magnitude : -magnitude);
  }
};

/// A charged particle of the decay -- the root, or a composite below it --
/// that left rows of its own before it decayed (a tracked Xi or Omega): its
/// rows, the outermost first, as the fit walks them from its decay vertex
/// against the momentum (`DecayVertexFitter`'s chains), any number of them.
struct DecayMother {
  std::int32_t vertex = 0;                 ///< the vertex it decayed at: the root's, or a charged composite's
  std::span<const TrackingSurface> planes; ///< the caller's storage, as the others
  std::span<const Vec2D> positions;        ///< loc0, loc1 [cm]
  std::span<const Vec3D> covariance;       ///< loc0, loc0 loc1, loc1 [cm^2]
  Propagator propagator;                   ///< the field, with its mass
};

/// A decay vertex fit's result: how it ended, then the decay.
struct DecayVertexFitResult : VertexFitDiagnostics {
  double pointSigma = 0.;               ///< the production point's equations' sigma across the flight [cm], with the scattering onto it and the point's own
  std::uint16_t combinations = 0U;      ///< `kGaussianSum`: the component combinations fitted and taken
  std::uint16_t combinationsTried = 0U; ///< and all combinations tried
  static constexpr std::size_t kVertices = decay_fit_detail::kMaxConstrainedVertices;
  static constexpr std::size_t kDaughters = decay_fit_detail::kMaxConstrainedDaughters;
  Vec3D vertex{};                         ///< the root's, `vertices[0]`
  FixedVector<Vec3D, kVertices> vertices; ///< every vertex of the tree (DecayTopology)
  /// Per daughter: its charge [e] (|p| = |q| / |q/p|; a neutral one's q/p is 1/p).
  FixedVector<double, kDaughters> charges;
  /// Per daughter: phi, theta, q/p at its vertex.
  FixedVector<Vec3D, kDaughters> momenta;
  /// The covariance of (the vertices, the daughters' momenta in order),
  /// 3K + 3N square, packed (`covIndex`; `covarianceAt`).
  FixedVector<double, covSize((3 * kVertices) + (3 * kDaughters))> covariance;
  double chi2 = 0.;
  std::int32_t ndf = 0;
  /// The daughters' last carried states' phi, theta, q/p: their momenta
  /// without the vertex's information.
  FixedVector<Vec3D, kDaughters> carried;
  /// The covariance of each carried state's phi, theta, q/p, packed.
  FixedVector<std::array<double, 6>, kDaughters> carriedCovariance;
  /// The material [x/X0] each daughter's last carry crossed.
  FixedVector<double, kDaughters> carryX2X0;
  /// A tracked root (`DecayMother` at vertex 0): its state after its
  /// innermost row, walking from the vertex against the momentum (x, y, z
  /// [cm], phi, theta, q/p with its charge), and its covariance (packed,
  /// `covIndex`): the fit's posterior there, the kinks on the way (at the
  /// vertex and at every row up to the innermost) given what its rows and
  /// its end measure of them. Where it points back from is this state: what
  /// lies between it and its production is the pointing's.
  bool innermost = false;
  std::array<double, 6> innermostState{};
  std::array<double, covSize(6)> innermostCovariance{};

  /// Element (\a row, \a column) of `covariance`.
  [[nodiscard]] GPUhdi() double covarianceAt(std::uint32_t row, std::uint32_t column) const { return covariance[covIndex(row, column)]; }

  /// Back to a fresh result, in place (no temporary of this size).
  GPUhdi() void reset()
  {
    static_cast<VertexFitDiagnostics&>(*this) = {};
    pointSigma = 0.;
    combinations = combinationsTried = 0U;
    vertex = {};
    vertices.clear();
    charges.clear();
    momenta.clear();
    covariance.clear();
    chi2 = 0.;
    ndf = 0;
    carried.clear();
    carriedCovariance.clear();
    carryX2X0.clear();
    innermost = false;
  }
};

namespace decay_fit_detail
{

/// The minimiser's buffers in a fitter's workspace, for n parameters and m
/// constraint equations: the solve's in S, the trial parameters in double.
template <typename S = double>
struct SolveSpace {
  S* normal = nullptr;       ///< n x n, packed
  S* gradient = nullptr;     ///< n
  S* factor = nullptr;       ///< max(n, m), packed: a Cholesky factor
  S* step = nullptr;         ///< n
  S* damped = nullptr;       ///< n x n, packed: the damped normal matrix
  S* dampedStep = nullptr;   ///< n
  S* curvature = nullptr;    ///< n x n, packed: the estimate S of the second-order terms (`minimiseFrozen`)
  S* kept = nullptr;         ///< n: the gradient before a step, then its change along it
  S* secant = nullptr;       ///< n: S's update's direction
  double* trial = nullptr;   ///< n
  S* multipliers = nullptr;  ///< m
  LagrangeSpace<S> lagrange; ///< the Lagrange system's
};

/// The global position of \a state on \a surface [cm].
[[nodiscard]] GPUhdi() Vec3D positionOf(const BoundTrackState& state, const TrackingSurface& surface)
{
  Vec3D position{};
  surfaceToGlobal(surface, static_cast<ExactScalar>(state.loc0()), static_cast<ExactScalar>(state.loc1()), position.data());
  return position;
}

/// An entry of a vertex's start (`treeStart`): a daughter's state, or one
/// made for a composite; a charged one's propagator.
struct StartEntry {
  const BoundTrackState* state = nullptr;
  const TrackingSurface* surface = nullptr;
  const Propagator* propagator = nullptr;
  bool neutral = false;
};

/// Two helices' closest approach as the start takes it (`approachOf`): the
/// point, and how far apart the helices are there -- transversely, the gap
/// between their circles (0 where they cross), along z, the gap between
/// their z at the point.
struct HelixApproach {
  bool found = false;
  Vec3D start{};
  double gapXY = 0.; ///< [cm]
  double gapZ = 0.;  ///< [cm]
};

/// Where the transverse circles of \a a and \a b come closest -- their
/// crossing with the smaller z gap, or the point between them on the line of
/// their centres --, at the mean of their z there.
[[nodiscard]] GPUhdi() HelixApproach approachOf(const StartEntry& a, const StartEntry& b)
{
  HelixApproach out;
  struct Circle {
    double cx, cy, radius, rho, px, py, pz, cotTheta;
  };
  const auto circleOf = [](const StartEntry& entry) {
    const auto helix = helixCircleOf(*entry.propagator, *entry.state, *entry.surface);
    const auto theta = static_cast<double>(entry.state->theta());
    return Circle{.cx = helix.cx, .cy = helix.cy, .radius = helix.radius, .rho = helix.rho, .px = helix.point[0], .py = helix.point[1], .pz = helix.point[2], .cotTheta = cosOf(theta) / sinOf(theta)};
  };
  const auto one = circleOf(a);
  const auto two = circleOf(b);
  if (!isFiniteOf(one.radius) || !isFiniteOf(two.radius)) {
    return out;
  }
  const double ux = two.cx - one.cx;
  const double uy = two.cy - one.cy;
  const double d = hypotOf(ux, uy);
  if (!(d > 0.)) {
    return out;
  }
  const double ex = ux / d;
  const double ey = uy / d;
  FixedVector<Vec2D, 2> points;
  if (d > one.radius + two.radius) {
    const double along = one.radius + (0.5 * (d - one.radius - two.radius));
    points.push_back({one.cx + (along * ex), one.cy + (along * ey)});
    out.gapXY = d - one.radius - two.radius;
  } else if (d < o2::gpu::CAMath::Abs(one.radius - two.radius)) {
    const double sign = one.radius > two.radius ? 1. : -1.;
    out.gapXY = o2::gpu::CAMath::Abs(one.radius - two.radius) - d;
    const double along = 0.5 * ((sign * one.radius) + d + (sign * two.radius));
    points.push_back({one.cx + (along * ex), one.cy + (along * ey)});
  } else {
    const double along = ((one.radius * one.radius) - (two.radius * two.radius) + (d * d)) / (2. * d);
    const double across = sqrtClampedOf((one.radius * one.radius) - (along * along));
    points.push_back({one.cx + (along * ex) - (across * ey), one.cy + (along * ey) + (across * ex)});
    points.push_back({one.cx + (along * ex) + (across * ey), one.cy + (along * ey) - (across * ex)});
  }
  // z on a circle's helix at a transverse point: the nearer way round from
  // the daughter's innermost position.
  const auto zAt = [](const Circle& circle, const Vec2D& point) {
    const double from = atan2Of(circle.py - circle.cy, circle.px - circle.cx);
    const double to = atan2Of(point[1] - circle.cy, point[0] - circle.cx);
    const double turn = toPMPiOf(to - from);
    return circle.pz + ((turn / circle.rho) * circle.cotTheta);
  };
  double bestGap = std::numeric_limits<double>::infinity();
  for (const auto& point : points) {
    const double z1 = zAt(one, point);
    const double z2 = zAt(two, point);
    if (o2::gpu::CAMath::Abs(z1 - z2) < bestGap) {
      bestGap = o2::gpu::CAMath::Abs(z1 - z2);
      out.start = {point[0], point[1], 0.5 * (z1 + z2)};
      out.gapZ = bestGap;
      out.found = true;
    }
  }
  return out;
}

/// The closest points of two lines (a point and a unit direction each):
/// their middle; none if they are parallel.
[[nodiscard]] GPUhdi() bool closestOfLines(const Vec3D& a, const Vec3D& u, const Vec3D& b, const Vec3D& w, Vec3D& start)
{
  const Vec3D d{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  const double uw = dotOf(u, w);
  const double ud = dotOf(u, d);
  const double wd = dotOf(w, d);
  const double det = 1. - (uw * uw);
  if (!(det > 0.)) {
    return false;
  }
  const double s = ((uw * wd) - ud) / det;
  const double t = (wd - (uw * ud)) / det;
  start = {0.5 * (a[0] + (s * u[0]) + b[0] + (t * w[0])), 0.5 * (a[1] + (s * u[1]) + b[1] + (t * w[1])), 0.5 * (a[2] + (s * u[2]) + b[2] + (t * w[2]))};
  return true;
}

/// A state's direction (unit).
[[nodiscard]] GPUhdi() Vec3D directionOf(const BoundTrackState& state)
{
  Vec3D direction{};
  unitDirectionOf(static_cast<double>(state.phi()), static_cast<double>(state.theta()), direction);
  return direction;
}

/// Each vertex's start, the deepest first, from its entries -- its daughters,
/// and its composites, each from its own start along its daughters' summed
/// momentum with their summed charge --: two charged entries' helices'
/// closest approach (`approachOf`); otherwise the closest points of two
/// lines, an entry's from its point along its direction. Into \a starts
/// (one per vertex); false if a vertex has none.
[[nodiscard]] GPUhdi() bool treeStart(std::span<const DecayDaughter> daughters, const DecayTopology& topology, std::span<Vec3D> starts)
{
  const std::uint32_t k = topology.vertices();
  const auto count = static_cast<std::uint32_t>(daughters.size());
  for (std::uint32_t w = k; w-- > 0;) {
    // The vertex's entries: its daughters, then its composites, each as a
    // daughter from its own start along its daughters' summed momentum with
    // their summed charge (a helix if charged, a line if not).
    FixedVector<StartEntry, kMaxConstrainedDaughters + kMaxConstrainedVertices> entries;
    for (std::uint32_t i = 0; i < count; ++i) {
      if (std::cmp_equal(topology.vertexOfDaughter(i), w) && !daughters[i].unmeasured) {
        entries.push_back({.state = &daughters[i].innermost, .surface = &daughters[i].surface, .propagator = &daughters[i].propagator, .neutral = daughters[i].neutral});
      }
    }
    std::array<BoundTrackState, kMaxConstrainedVertices> compositeStates{};
    std::array<TrackingSurface, kMaxConstrainedVertices> compositeSurfaces{};
    std::uint32_t made = 0;
    for (std::uint32_t child = w + 1; child < k; ++child) {
      if (std::cmp_not_equal(topology.parent[child], w)) {
        continue;
      }
      MomentumSum<double> sum;
      double charge = 0.;
      const DecayDaughter* field = nullptr;
      for (std::uint32_t i = 0; i < count; ++i) {
        if (topology.under(i, child)) {
          const auto& state = daughters[i].innermost;
          sum.add(momentumOf<double>(static_cast<double>(state.phi()), static_cast<double>(state.theta()), static_cast<double>(state.qOverP()), numeratorOf(daughters[i].charge())).vector);
          charge += daughters[i].charge();
          field = daughters[i].neutral ? field : &daughters[i];
        }
      }
      const bool neutral = exactlyEqual(charge, 0.) || field == nullptr;
      const auto direction = directionOfMomentum(sum.vector);
      auto& state = compositeStates[made];
      auto& surface = compositeSurfaces[made];
      ++made;
      surface = beamLinePlane(static_cast<Scalar>(starts[child][0]), static_cast<Scalar>(starts[child][1]), static_cast<Scalar>(direction.phi));
      state.par[kLoc0] = 0.F;
      state.par[kLoc1] = static_cast<Scalar>(starts[child][2]);
      state.par[kPhi] = static_cast<Scalar>(direction.phi);
      state.par[kTheta] = static_cast<Scalar>(direction.theta);
      state.par[kQOverP] = static_cast<Scalar>((neutral ? 1. : charge) / direction.p);
      entries.push_back({.state = &state, .surface = &surface, .propagator = neutral ? nullptr : &field->propagator, .neutral = neutral});
    }
    if (entries.size() < 2) {
      return false;
    }
    // Two charged entries: their helices' closest approach; else two lines.
    FixedVector<std::uint32_t, kMaxConstrainedDaughters + kMaxConstrainedVertices> charged;
    for (std::uint32_t e = 0; e < entries.size(); ++e) {
      if (!entries[e].neutral) {
        charged.push_back(e);
      }
    }
    if (charged.size() >= 2) {
      const auto approach = approachOf(entries[charged[0]], entries[charged[1]]);
      if (!approach.found) {
        return false;
      }
      starts[w] = approach.start;
      continue;
    }
    if (!closestOfLines(positionOf(*entries[0].state, *entries[0].surface), directionOf(*entries[0].state), positionOf(*entries[1].state, *entries[1].surface), directionOf(*entries[1].state), starts[w])) {
      return false;
    }
  }
  return true;
}

} // namespace decay_fit_detail

/// An unseen neutral's starts for the missing-momentum fit, from the fit of
/// the visible daughters (\a visible, its momenta with \a masses): the
/// mother flies along the line from its production point \a point to that
/// vertex, |P_M| = x on it (u its direction), the unseen one x u - P, P and
/// E the visible ones' momentum and energy: M^2 = (E + E_n)^2 - x^2 is
/// 2 E E_n = M^2 - m^2 - E^2 - P^2 + 2 x (u.P), squared a quadratic in x;
/// its roots with x > 0 that solve it unsquared (the smaller first). Smeared past the touching point (no real root), its
/// nearest. Each start the unseen one's momentum vector [GeV].
[[nodiscard]] GPUhdi() FixedVector<Vec3D, 2> missingMomentumStarts(const DecayVertexFitResult& visible, std::span<const double> masses, const Vec3D& point, double motherMass, double unseenMass)
{
  decay_fit_detail::MomentumSum<double> sum;
  for (std::uint32_t i = 0; i < visible.momenta.size(); ++i) {
    const auto& q = visible.momenta[i];
    const auto momentum = decay_fit_detail::momentumOf(q[0], q[1], q[2], decay_fit_detail::numeratorOf(visible.charges[i]));
    sum.add(momentum.vector, decay_fit_detail::energyOf(momentum, masses[i]));
  }
  const auto& total = sum.vector;
  const double energy = sum.energy;
  Vec3D u{visible.vertex[0] - point[0], visible.vertex[1] - point[1], visible.vertex[2] - point[2]};
  const double length = hypotOf(u[0], u[1], u[2]);
  if (!(length > 0.)) {
    return {};
  }
  for (std::uint32_t c = 0; c < 3; ++c) {
    u[c] /= length;
  }
  const double p2 = sum.squared();
  const double b = dotOf(u, total);
  const double kappa = (motherMass * motherMass) - (unseenMass * unseenMass) - (energy * energy) - p2; // 2 E E_n = kappa + 2 x b
  const double qa = 4. * ((b * b) - (energy * energy));
  const double qb = 4. * ((kappa * b) + (2. * energy * energy * b));
  const double qc = (kappa * kappa) - (4. * energy * energy * (p2 + (unseenMass * unseenMass)));
  const double discriminant = (qb * qb) - (4. * qa * qc);
  FixedVector<double, 2> roots;
  if (exactlyEqual(qa, 0.)) {
    return {};
  }
  if (discriminant >= 0.) {
    for (const double sign : {-1., 1.}) {
      const double x = (-qb + (sign * sqrtOf(discriminant))) / (2. * qa);
      if (x > 0. && kappa + (2. * x * b) >= 0.) {
        roots.push_back(x);
      }
    }
    if (roots.size() == 2 && roots[1] < roots[0]) {
      const double smaller = roots[1];
      roots[1] = roots[0];
      roots[0] = smaller;
    }
  } else if (-qb / (2. * qa) > 0.) {
    roots.push_back(-qb / (2. * qa));
  }
  FixedVector<Vec3D, 2> starts;
  for (const double x : roots) {
    const Vec3D q{(x * u[0]) - total[0], (x * u[1]) - total[1], (x * u[2]) - total[2]};
    if (hypotOf(q[0], q[1], q[2]) > 0.) {
      starts.push_back(q);
    }
  }
  return starts;
}

/// An unseen neutral's start from its momentum vector \a start [GeV] (one of
/// `missingMomentumStarts`): \a daughter's phi, theta and 1/p.
GPUhdi() void startUnmeasured(DecayDaughter& daughter, const Vec3D& start)
{
  const auto direction = decay_fit_detail::directionOfMomentum(start);
  daughter.innermost.par[kPhi] = static_cast<Scalar>(direction.phi);
  daughter.innermost.par[kTheta] = static_cast<Scalar>(direction.theta);
  daughter.innermost.par[kQOverP] = static_cast<Scalar>(1. / direction.p);
}

namespace decay_fit_detail
{

/// Whether the inputs fit the fit's capacities (`kTooLarge`: more vertices
/// or daughters than \a Shape, a tracked particle with more rows than a
/// track of Det holds) and refer only inside the decay (`kInvalidInput`);
/// checked before anything walks them.
template <DetectorLayout Det, DecayShape Shape = kLargestDecayShape>
[[nodiscard]] GPUhdi() VertexFitStatus validateInputs(std::span<const DecayDaughter> daughters, const DecayConstraints& constraints, const DecayTopology& topology, std::span<const DecayMother> mothers)
{
  const auto count = static_cast<std::uint32_t>(daughters.size());
  const std::uint32_t k = topology.vertices();
  if (count > Shape.daughters || k > Shape.vertices) {
    return VertexFitStatus::kTooLarge;
  }
  // an input built beyond its fixed capacity kept only what fits
  bool overflowed = topology.vertexOf.overflowed() || topology.parent.overflowed() || topology.massGeV.overflowed() || constraints.compositeMasses.overflowed() || constraints.resonances.overflowed() || constraints.collinearPairs.overflowed();
  for (const auto& resonance : constraints.resonances) {
    overflowed = overflowed || resonance.daughters.overflowed();
  }
  if (overflowed) {
    return VertexFitStatus::kTooLarge;
  }
  for (const auto& daughter : daughters) {
    if (daughter.mixture.size < 0 || daughter.mixture.size > std::remove_cvref_t<decltype(daughter.mixture)>::kCapacity) {
      return VertexFitStatus::kInvalidInput;
    }
  }
  const auto vertexOfCount = topology.vertexOf.size();
  if (vertexOfCount != 0 && vertexOfCount != count) {
    return VertexFitStatus::kInvalidInput;
  }
  for (const std::int32_t v : topology.vertexOf) {
    if (v < 0 || std::cmp_greater_equal(v, k)) {
      return VertexFitStatus::kInvalidInput;
    }
  }
  for (std::uint32_t v = 0; v < topology.parent.size(); ++v) {
    if (v == 0 ? topology.parent[v] != -1 : (topology.parent[v] < 0 || std::cmp_greater_equal(topology.parent[v], v))) {
      return VertexFitStatus::kInvalidInput;
    }
  }
  // composite masses are per vertex below the root: k - 1 of them at most
  if (topology.massGeV.size() > k || constraints.compositeMasses.size() > k - 1) {
    return VertexFitStatus::kInvalidInput;
  }
  for (const auto& resonance : constraints.resonances) {
    for (const std::int32_t i : resonance.daughters) {
      if (i < 0 || std::cmp_greater_equal(i, count)) {
        return VertexFitStatus::kInvalidInput;
      }
    }
  }
  // a collinear pair: two distinct daughters of one vertex, each daughter in
  // one pair at most (a pair twice, or reversed, repeats its equations: the
  // Lagrange system turns singular)
  std::uint32_t paired = 0;
  for (const auto& pair : constraints.collinearPairs) {
    if (pair[0] < 0 || pair[1] < 0 || std::cmp_greater_equal(pair[0], count) || std::cmp_greater_equal(pair[1], count) || pair[0] == pair[1] ||
        topology.vertexOfDaughter(static_cast<std::uint32_t>(pair[0])) != topology.vertexOfDaughter(static_cast<std::uint32_t>(pair[1]))) {
      return VertexFitStatus::kInvalidInput;
    }
    const std::uint32_t both = (1U << static_cast<std::uint32_t>(pair[0])) | (1U << static_cast<std::uint32_t>(pair[1]));
    if ((paired & both) != 0U) {
      return VertexFitStatus::kInvalidInput;
    }
    paired |= both;
  }
  for (std::uint32_t a = 0; a < mothers.size(); ++a) {
    const auto& mother = mothers[a];
    if (mother.vertex < 0 || std::cmp_greater_equal(mother.vertex, k) || mother.positions.size() != mother.planes.size() || mother.covariance.size() != mother.planes.size()) {
      return VertexFitStatus::kInvalidInput;
    }
    for (std::uint32_t b = 0; b < a; ++b) {
      if (mothers[b].vertex == mother.vertex) {
        return VertexFitStatus::kInvalidInput;
      }
    }
    if (mother.planes.size() > maxChainLayers<Det>) {
      return VertexFitStatus::kTooLarge;
    }
  }
  return VertexFitStatus::kOk;
}

} // namespace decay_fit_detail

/// The start of a decay's fit (`DecayVertexFitter::fit`): each vertex's
/// (`treeStart`) into \a starts, one per vertex of \a topology; false for
/// inputs the fit refuses (`validateInputs`), fewer than two daughters, or a
/// vertex without a start -- the fit then says which (kNoStart for the
/// last two, given no start).
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() bool decayFitStart(std::span<const DecayDaughter> daughters, const DecayConstraints& constraints, const DecayTopology& topology, std::span<const DecayMother> mothers, std::span<Vec3D> starts)
{
  return decay_fit_detail::validateInputs<Det>(daughters, constraints, topology, mothers) == VertexFitStatus::kOk && daughters.size() >= 2U && decay_fit_detail::treeStart(daughters, topology, starts);
}

/// The vertex of \a daughters (at least two) under \a Variant, compiled for
/// trees of \a Shape at most (its capacities, its dual numbers' width), with
/// \a material's material between each daughter's innermost measurement and
/// the vertex, and under \a constraints: then every step is the constrained
/// one (DecayFitConstraints.h), taken whole unless a helix misses its plane;
/// a tree (\a topology) has a vertex per composite, each daughter carried to
/// the plane about its own, and the links always constrained. A fitter fits
/// one decay, once (`fit`).
///
/// It allocates nothing, and holds only what is small and fixed: the counts,
/// per vertex and per daughter a few scalars, the chains' descriptions.
/// Everything that grows with the decay -- the parameters (n), the
/// constraint equations (m), the chains' equations (c) and rows, the matrices
/// over them, the carried measurements, the Gaussian sum's components, the
/// chains' model's scratch -- lives in one workspace the caller hands in, of
/// `workspace()`'s bytes, carved by `layout`; the result goes to the caller's
/// `DecayVertexFitResult`. On a device both can be slices of an arena, sized
/// per decay.
///
/// Its arithmetic: ModelScalar evaluates the model from the parameters --
/// the carry's crossings, the predictions, residuals, chain equations,
/// constraint values and all their derivatives (dual numbers), the chains'
/// Jacobians and the scattering they carry --; SolveScalar holds and solves
/// what the model gives -- the measurements' weights, the normal matrix, the
/// gradient, the constraint rows and values, the factors, the step, the
/// multipliers, the covariances, the log-determinants, the Gaussian sum's
/// collapse's scatter --. Always double, O(n) or O(1) on any device: the
/// parameters and their update, the chi2 and merit sums, mu, the stopping
/// test and its bound -- epsilon_ModelScalar (chi2 + ndf) plus the inputs'
/// rounding --, the outer loop's shift. Both double hold the fit's precision
/// for every input; float in either loses it for some (constrained masses of
/// nearly collinear daughters, the covariance), which the decay fit study's
/// reduced-precision records (`DecayPrecisionRecord`) show decay by decay.
template <DetectorLayout Det, DecayFitVariant Variant, typename Material, DecayShape Shape = kLargestDecayShape, typename ModelScalar = double, typename SolveScalar = double>
class DecayVertexFitter
{
  using M = ModelScalar;
  using S = SolveScalar;
  static constexpr std::uint32_t kMaxVertices = Shape.vertices;
  static constexpr std::uint32_t kMaxDaughters = Shape.daughters;
  static constexpr auto kInputs = Shape.parameters();                              ///< the dual numbers' width
  static constexpr auto kMaxRows = static_cast<std::int32_t>(maxChainLayers<Det>); ///< a tracked particle's
  using Mixture = decltype(DecayDaughter::mixture);

  // The chains (below): one per charged particle that decayed here -- the
  // root, every charged composite -- and the root if neutral under a
  // production point; their equations two per row and two at the end, and as
  // many nuisances after the momenta (`ScatteredEquations`).
  struct Chain {
    std::uint32_t vertex = 0;          ///< where it decayed
    const DecayMother* rows = nullptr; ///< its own rows, if it left any
    std::int32_t end = -2;             ///< where it was made: its parent's vertex; -1 the production point; -2 nowhere
    double charge = 0.;                ///< its daughters' sum [e]
    double mass = 0.;                  ///< [GeV], for its flight's material
    std::uint32_t first = 0;           ///< its first equation among the chains'
    std::uint32_t count = 0;           ///< two per row and two at its end
    std::uint32_t rowCount = 0;        ///< its rows
    M* loss = nullptr;                 ///< the model: q/p's factor after each row (in the workspace)
    M* lossBefore = nullptr;           ///< the model: q/p's factor at the start of each row's segment, its nearer part's
    M* lossDerivative = nullptr;       ///< the two losses' d(q/p after) / d(q/p before) (`EnergyLoss`)
    M* lossBeforeDerivative = nullptr;
    TrackingSurface endPlane; ///< the model: the plane about its end point
  };
  using Measurement = vertex_fit_detail::TrackMeasurement<S>;
  // An electron's carried mixture, its components kept apart for the
  // Gaussian sum (`kGaussianSum`): ln of its normalised weight, its
  // measurement, ln det of its covariance.
  struct Component {
    double logWeight = 0.;
    Measurement measurement;
    double logDetCovariance = 0.;
  };
  /// A daughter's kept components, in the workspace (at most its mixture's
  /// capacity).
  struct Components {
    Component* items = nullptr;
    std::uint32_t count = 0;
    [[nodiscard]] GPUhdi() std::uint32_t size() const { return count; }
    [[nodiscard]] GPUhdi() bool empty() const { return count == 0U; }
    GPUhdi() void clear() { count = 0U; }
    GPUhdi() void push_back(const Component& component) { items[count++] = component; } // NOLINT(readability-identifier-naming): the std containers' name
    [[nodiscard]] GPUhdi() const Component& operator[](std::uint32_t i) const { return items[i]; }
  };
  /// The chains' model's scratch, for the longest chain (`refreshChains`).
  struct ChainScratch {
    std::array<M, 36>* step = nullptr;                 ///< each crossing's step Jacobian (rows + 1)
    std::array<M, 12>* local = nullptr;                ///< and its local one (rows + 1)
    o2::gtrk::detail::StepMaterial* segment = nullptr; ///< the segments' material (rows)
    std::array<M, 6>* at = nullptr;                    ///< the states at the scatterers (rows + 1)
    M* straggling = nullptr;                           ///< the loss's straggling (rows)
    M* jac = nullptr;                                  ///< a kink's sensitivity of the equations (3 (2 rows + 2))
    S* innermostCross = nullptr;                       ///< the root's kinks after its innermost row: their covariance with the equations (6 x c)
    S* innermostGain = nullptr;                        ///< and what the nuisances give of them (6 x c, `innermostState`)
  };
  /// Where everything that grows with the decay lives in the workspace.
  struct Space {
    double* parameters = nullptr;          ///< n
    decay_fit_detail::SolveSpace<S> solve; ///< the minimiser's and the solves' buffers
    S* rows = nullptr;                     ///< the constraints' rows of derivatives, m x n
    S* values = nullptr;                   ///< the constraints' values, m
    S* covariance = nullptr;               ///< n x n
    S* chainCovariance = nullptr;          ///< c x c
    S* chainFactor = nullptr;              ///< c x c, the scattered equations' L
    std::uint32_t* factorOrder = nullptr;  ///< c
    M* loss = nullptr;                     ///< the chains' rows' losses
    M* lossBefore = nullptr;               ///< and their segments' nearer parts'
    M* lossDerivative = nullptr;           ///< and the two's derivatives
    M* lossBeforeDerivative = nullptr;
    ChainScratch scratch;
    Measurement* measurements = nullptr; ///< one per daughter
    Component* components = nullptr;     ///< the Gaussian sum's: the electrons' kept components
    Measurement* saved = nullptr;        ///< and the collapsed measurements, while combinations replace them
    double* from = nullptr;              ///< its start (n)
    double* fitParameters = nullptr;     ///< a combination's parameters (n)
    S* fitCovariance = nullptr;          ///< and covariance (n x n)
    S* square = nullptr;                 ///< C C^T (m x m)
    double* collapseMean = nullptr;      ///< the collapse's mean (n)
    S* collapseScatter = nullptr;        ///< and scatter (n x n)
  };

 public:
  /// What a decay's workspace is sized by.
  struct Counts {
    std::uint32_t parameters = 0;     ///< n
    std::uint32_t values = 0;         ///< m, the constraint equations, the chains' among them
    std::uint32_t chainEquations = 0; ///< c
    std::uint32_t daughters = 0;
    std::uint32_t electrons = 0;    ///< the daughters with a mixture
    std::uint32_t chainRows = 0;    ///< all chains' rows
    std::uint32_t longestChain = 0; ///< the most rows of one chain
  };

  GPUd() DecayVertexFitter(std::span<const DecayDaughter> daughters, const Material& material, const DecayConstraints& constraints, const DecayTopology& topology, std::span<const DecayMother> mothers)
    : mDaughters(daughters), mMaterial(material), mConstraints(constraints), mTopology(topology), mMothers(mothers)
  {
  }

  /// The bytes of workspace a decay of \a counts takes (`layout`).
  [[nodiscard]] GPUhdi() static std::size_t workspaceSize(const Counts& counts)
  {
    Space unused;
    return layout(counts, nullptr, unused);
  }

  /// This decay's workspace [bytes]; none for inputs `fit` refuses.
  [[nodiscard]] GPUd() std::size_t workspace()
  {
    if (!prepare()) {
      return 0U;
    }
    return workspaceSize(counts());
  }

  /// The fit into \a result from \a start, one vertex per vertex of the
  /// tree (`decayFitStart`, or the caller's own; fewer: kNoStart), in
  /// \a workspace (at least `workspace()` bytes, aligned to
  /// `kWorkspaceAlignment`; else refused as `kTooLarge`). The momenta start from each daughter's carry to
  /// the plane about its vertex's start.
  GPUd() void fit(std::span<const Vec3D> start, std::span<std::byte> workspace, DecayVertexFitResult& result)
  {
    using namespace decay_fit_detail;
    mResult = &result;
    result.reset();
    if (!prepare()) {
      result.status = mStatus;
      return;
    }
    result.charges.resize(mCount);
    decay_fit_detail::copyN(mCharges.data(), mCount, result.charges.data());
    if (!vertex_fit_detail::holdsWorkspace(workspace, workspaceSize(counts()))) {
      result.status = VertexFitStatus::kTooLarge;
      return;
    }
    bind(workspace.data());
    if (mCount < 2) {
      return;
    }
    if (start.size() < mVertexCount) {
      return; // no start (kNoStart)
    }
    mResult->carried.resize(mCount);
    mResult->carriedCovariance.resize(mCount);
    mResult->carryX2X0.resize(mCount);

    // The field a charged mother flies in: a charged daughter's (a neutral
    // pseudo-track's propagator has none).
    for (const auto& daughter : mDaughters) {
      if (!daughter.neutral) {
        mPhysicalField = daughter.propagator.template fieldScale<double>();
        break;
      }
    }

    // The parameters: the vertices, then each daughter's phi, theta, q/p.
    decay_fit_detail::fillN(mSpace.parameters, mParameterCount, 0.);
    for (std::uint32_t w = 0; w < mVertexCount; ++w) {
      decay_fit_detail::copyN(start[w].data(), 3, mSpace.parameters + (3 * w));
    }
    if (const auto status = carry(parameters()); status != VertexFitStatus::kOk) {
      mResult->status = status;
      return;
    }
    for (std::uint32_t i = 0; i < mCount; ++i) {
      for (std::uint32_t c = 0; c < 3; ++c) {
        mSpace.parameters[(3 * mVertexCount) + (3 * i) + c] = mResult->carried[i][c];
      }
    }
    // The chain's model, along the start (it needs the momenta).
    if (mChainCount > 0) {
      if (const auto status = refreshChains(parameters()); status != VertexFitStatus::kOk) {
        mResult->status = status;
        return;
      }
    }

    mConstrained = mConstraints.count(mTopology) > 0 || mChainCount > 0;
    mMasses.resize(mCount);
    for (std::uint32_t i = 0; i < mCount; ++i) {
      mMasses[i] = mDaughters[i].mass;
    }
    std::int32_t measured = 0;
    for (const auto& daughter : mDaughters) {
      measured += daughter.unmeasured ? -3 : 2; // five measured against three; none against three
    }
    mNdf = measured - static_cast<std::int32_t>(3 * mVertexCount) + static_cast<std::int32_t>(mConstraints.count(mTopology) + (2 * mChainRows));
    if (!modelLoop() || !covariance()) {
      return;
    }
    if constexpr (Variant == DecayFitVariant::kGaussianSum) {
      gaussianSum();
    }
    decay_fit_detail::copyN(mSpace.parameters, 3, mResult->vertex.begin());
    mResult->vertices.resize(mVertexCount);
    for (std::uint32_t w = 0; w < mVertexCount; ++w) {
      decay_fit_detail::copyN(mSpace.parameters + (3 * w), 3, mResult->vertices[w].begin());
    }
    mResult->momenta.resize(mCount);
    for (std::uint32_t i = 0; i < mCount; ++i) {
      for (std::uint32_t c = 0; c < 3; ++c) {
        mResult->momenta[i][c] = mSpace.parameters[(3 * mVertexCount) + (3 * i) + c];
      }
    }
    // The vertices' and momenta's block, the nuisances left out: packed by
    // rows, it is the covariance's first entries.
    mResult->covariance.resize(covSize(mCore));
    decay_fit_detail::copyN(mSpace.covariance, covSize(mCore), mResult->covariance.data());
    mResult->chi2 = mChi2;
    mResult->ndf = mNdf;
    innermostState();
  }

  /// After `fit`: its parameters (n: the vertices, the momenta, the chains'
  /// nuisances), as the solution or the Gaussian sum's collapse left them.
  [[nodiscard]] GPUd() std::span<const double> solution() const { return {mSpace.parameters, mParameterCount}; }

  /// After `fit`: the chi2 at \a p (n parameters, as `solution`) under the
  /// fit's last model -- its last carry's measurements, its chains' last
  /// model --, and the constraints' violation |c|_1 there; false if a helix
  /// misses its plane.
  [[nodiscard]] GPUd() bool frozenMerit(std::span<const double> p, double& chi2, double& violation)
  {
    double rounding = 0.;
    violation = 0.;
    if (!evaluate(p, chi2, rounding, nullptr, nullptr)) {
      return false;
    }
    if (mConstrained) {
      if (!constraintsAt(p)) {
        return false;
      }
      for (const S c : values()) {
        violation += o2::gpu::CAMath::Abs(static_cast<double>(c));
      }
    }
    return true;
  }

 private:
  /// The inputs checked, the counts and the chains set up; false (and
  /// `mResult`'s status) for inputs the fit refuses. Once.
  [[nodiscard]] GPUd() bool prepare()
  {
    using namespace decay_fit_detail;
    if (mPrepared) {
      return mStatus == VertexFitStatus::kOk;
    }
    mPrepared = true;
    mStatus = validateInputs<Det, Shape>(mDaughters, mConstraints, mTopology, mMothers);
    if (mStatus != VertexFitStatus::kOk) {
      return false;
    }
    mCount = static_cast<std::uint32_t>(mDaughters.size());
    mVertexCount = mTopology.vertices();
    mCore = (3 * mVertexCount) + (3 * mCount);
    mCharges.resize(mCount);
    for (std::uint32_t i = 0; i < mCount; ++i) {
      mCharges[i] = mDaughters[i].charge();
    }
    for (std::uint32_t i = 0; i < mCount; ++i) {
      mElectrons += mDaughters[i].mixture.size > 0 && !mDaughters[i].unmeasured ? 1U : 0U;
    }
    setUpChains();
    mParameterCount = mCore + mChainCount;
    mScattered = ScatteredEquations<S>{.at = mCore, .count = mChainCount};
    mValueCount = hardRows() + mChainCount;
    return true;
  }

  /// The equations `evaluateConstraints` gives for these constraints and
  /// this tree: the mother's mass, a neutral composite's link (two), a
  /// composite's mass, a collinear pair's two.
  [[nodiscard]] GPUd() std::uint32_t hardRows() const
  {
    std::uint32_t rows = mConstraints.mass ? 1U : 0U;
    for (std::uint32_t w = 1; w < mVertexCount; ++w) {
      rows += exactlyEqual(mTopology.chargeUnder(mCharges, w), 0.) ? 2U : 0U;
    }
    return rows + mConstraints.heldMasses() + (2U * mConstraints.collinearPairs.size());
  }

  [[nodiscard]] GPUd() Counts counts() const
  {
    return {.parameters = mParameterCount, .values = mValueCount, .chainEquations = mChainCount, .daughters = mCount, .electrons = mElectrons, .chainRows = mChainRows, .longestChain = mLongestChain};
  }

  /// The workspace's layout for \a k: its arrays one after the other in
  /// \a base (none: only its size), into \a space; its size [bytes].
  [[nodiscard]] GPUhdi() static std::size_t layout(const Counts& k, std::byte* base, Space& space)
  {
    const std::size_t n = k.parameters;
    const std::size_t m = k.values;
    const std::size_t c = k.chainEquations;
    const std::size_t system = n + m;
    const std::uint32_t larger = o2::gpu::CAMath::Max(k.parameters, k.values);
    const std::size_t rows = k.longestChain;
    using vertex_fit_detail::place;
    std::size_t at = 0;
    space.parameters = place<double>(base, at, n);
    space.solve.trial = place<double>(base, at, n);
    space.solve.normal = place<S>(base, at, covSize(k.parameters));
    space.solve.gradient = place<S>(base, at, n);
    space.solve.factor = place<S>(base, at, covSize(larger));
    space.solve.step = place<S>(base, at, n);
    space.solve.damped = place<S>(base, at, covSize(k.parameters));
    space.solve.dampedStep = place<S>(base, at, n);
    space.solve.curvature = place<S>(base, at, covSize(k.parameters));
    space.solve.kept = place<S>(base, at, n);
    space.solve.secant = place<S>(base, at, n);
    space.solve.multipliers = place<S>(base, at, m);
    space.rows = place<S>(base, at, m * n);
    space.values = place<S>(base, at, m);
    space.solve.lagrange.system = place<S>(base, at, covSize(k.parameters + k.values));
    space.solve.lagrange.solution = place<S>(base, at, system);
    space.covariance = place<S>(base, at, covSize(k.parameters));
    space.chainCovariance = place<S>(base, at, covSize(k.chainEquations));
    space.chainFactor = place<S>(base, at, c * c);
    space.solve.lagrange.swaps = place<std::uint32_t>(base, at, system);
    space.solve.lagrange.blocks = place<std::uint32_t>(base, at, system);
    space.factorOrder = place<std::uint32_t>(base, at, c);
    space.loss = place<M>(base, at, k.chainRows);
    space.lossBefore = place<M>(base, at, k.chainRows);
    space.lossDerivative = place<M>(base, at, k.chainRows);
    space.lossBeforeDerivative = place<M>(base, at, k.chainRows);
    if (c > 0U) {
      space.scratch.step = place<std::array<M, 36>>(base, at, rows + 1U);
      space.scratch.local = place<std::array<M, 12>>(base, at, rows + 1U);
      space.scratch.segment = place<o2::gtrk::detail::StepMaterial>(base, at, rows);
      space.scratch.at = place<std::array<M, 6>>(base, at, rows + 1U);
      space.scratch.straggling = place<M>(base, at, rows);
      space.scratch.jac = place<M>(base, at, 3U * ((2U * rows) + 2U));
      space.scratch.innermostCross = place<S>(base, at, 6U * c);
      space.scratch.innermostGain = place<S>(base, at, 6U * c);
    }
    space.measurements = place<Measurement>(base, at, k.daughters);
    if constexpr (Variant == DecayFitVariant::kGaussianSum) {
      space.components = place<Component>(base, at, k.electrons * Mixture::kCapacity);
      space.saved = place<Measurement>(base, at, k.daughters);
      space.from = place<double>(base, at, n);
      space.fitParameters = place<double>(base, at, n);
      space.collapseMean = place<double>(base, at, n);
      space.fitCovariance = place<S>(base, at, covSize(k.parameters));
      space.square = place<S>(base, at, covSize(k.values));
      space.collapseScatter = place<S>(base, at, covSize(k.parameters));
    }
    return at;
  }

  /// Carve the workspace at \a base (`layout`), the chains' losses at 1 and
  /// each electron's share of the components.
  GPUd() void bind(std::byte* base)
  {
    static_cast<void>(layout(counts(), base, mSpace));
    std::uint32_t first = 0;
    for (auto& chain : mChains) {
      chain.loss = mSpace.loss + first;
      chain.lossBefore = mSpace.lossBefore + first;
      chain.lossDerivative = mSpace.lossDerivative + first;
      chain.lossBeforeDerivative = mSpace.lossBeforeDerivative + first;
      decay_fit_detail::fillN(chain.loss, chain.rowCount, M(1.));
      decay_fit_detail::fillN(chain.lossBefore, chain.rowCount, M(1.));
      decay_fit_detail::fillN(chain.lossDerivative, chain.rowCount, M(1.));
      decay_fit_detail::fillN(chain.lossBeforeDerivative, chain.rowCount, M(1.));
      first += chain.rowCount;
    }
    std::int32_t electron = 0; // NOLINT(misc-const-correctness): incremented under if constexpr, which the check does not see
    for (std::uint32_t i = 0; i < mCount; ++i) {
      mComponents[i] = {};
      if constexpr (Variant == DecayFitVariant::kGaussianSum) {
        if (mDaughters[i].mixture.size > 0 && !mDaughters[i].unmeasured) {
          mComponents[i].items = mSpace.components + (electron * Mixture::kCapacity);
          ++electron;
        }
      }
    }
  }

  [[nodiscard]] GPUd() std::span<double> parameters() const { return {mSpace.parameters, mParameterCount}; }
  [[nodiscard]] GPUd() std::span<const S> values() const { return {mSpace.values, mValueCount}; }

  [[nodiscard]] GPUd() const DecayMother* rowsAt(std::uint32_t w) const
  {
    using namespace decay_fit_detail;
    for (const auto& mother : mMothers) {
      if (std::cmp_equal(mother.vertex, w)) {
        return &mother;
      }
    }
    return nullptr;
  }

  [[nodiscard]] GPUd() double massAt(std::uint32_t w) const
  {
    using namespace decay_fit_detail;
    if (const auto* own = rowsAt(w); own != nullptr) {
      return static_cast<double>(own->propagator.massGeV);
    }
    return w < mTopology.massGeV.size() ? mTopology.massGeV[w] : (w == 0 ? mConstraints.massGeV : 0.);
  }

  GPUd() void setUpChains()
  {
    if (mConstraints.production || rowsAt(0) != nullptr) {
      mChains.push_back({.vertex = 0, .rows = rowsAt(0), .end = mConstraints.production ? -1 : -2, .charge = mTopology.chargeUnder(mCharges, 0), .mass = massAt(0), .endPlane = {}});
    }
    for (std::uint32_t w = 1; w < mVertexCount; ++w) {
      if (!exactlyEqual(mTopology.chargeUnder(mCharges, w), 0.)) {
        mChains.push_back({.vertex = w, .rows = rowsAt(w), .end = mTopology.parent[w], .charge = mTopology.chargeUnder(mCharges, w), .mass = massAt(w), .endPlane = {}});
      }
    }
    for (auto& chain : mChains) {
      const std::uint32_t rows = chain.rows != nullptr ? static_cast<std::uint32_t>(chain.rows->planes.size()) : 0U;
      chain.first = mChainCount;
      chain.count = (2 * rows) + (chain.end != -2 ? 2U : 0U);
      chain.rowCount = rows;
      mLongestChain = o2::gpu::CAMath::Max(mLongestChain, rows);
      mChainCount += chain.count;
      mChainRows += rows;
    }
  }

  // A tracked root's state after its innermost row (`DecayVertexFitResult::
  // innermost`): the chain walked at the solution, and the kinks on the way
  // as the fit gives them. The kinks' sum w there (covariance W,
  // `mInnermostKinks`) covaries with the noise e the measurements carry in
  // the chains' equations (S = F F^T) as C (`innermostCross`). The equations
  // being predicted - measured - F eta (`ScatteredEquations`), e = -F eta:
  // given e, w is G eta, G = -C (F^T)^+, and W - G G^T is left. The state is
  // the walk's plus G eta at the solution; its covariance the parameters'
  // (the nuisances eta among them) carried by the walk's derivatives and G,
  // plus W - G G^T.
  GPUd() void innermostState()
  {
    using namespace decay_fit_detail;
    const std::uint32_t c = mChainCount;
    const std::uint32_t n = mParameterCount;
    const S* factor = mSpace.chainFactor;
    S* gain = mSpace.scratch.innermostGain;
    for (const auto& chain : mChains) {
      if (chain.vertex != 0 || chain.rowCount == 0U) {
        continue;
      }
      auto state = chainStart(parameters(), chain);
      for (std::uint32_t j = 0; j < chain.rowCount; ++j) {
        FreeState<kInputs, M> to{};
        std::array<Dual<kInputs, M>, 2> local{};
        throughLoss(state[5], chain.lossBefore[j], chain.lossBeforeDerivative[j]);
        if (!crossToPlane(state, chain.rows->planes[j], mPhysicalField, to, local)) {
          return;
        }
        state = to;
        throughLoss(state[5], chain.loss[j], chain.lossDerivative[j]);
      }
      // G's rows: F g = -C's row; F's rows in its order are lower triangular
      // up to its rank, its columns from there on zero (`semidefiniteFactor`).
      for (std::uint32_t a = 0; a < 6; ++a) {
        const S* cross = mSpace.scratch.innermostCross + (a * c);
        S* g = gain + (a * c);
        decay_fit_detail::fillN(g, c, S(0.));
        for (std::uint32_t i = 0; i < c; ++i) {
          const std::uint32_t r = mSpace.factorOrder[i];
          const S pivot = factor[(r * c) + i];
          if (!(pivot > S(0.))) {
            break;
          }
          S value = -cross[r];
          for (std::uint32_t k = 0; k < i; ++k) {
            value -= factor[(r * c) + k] * g[k];
          }
          g[i] = value / pivot;
        }
      }
      // the state's derivative by parameter k
      const auto derivative = [&](std::uint32_t a, std::uint32_t k) {
        return k < mCore ? static_cast<double>(state[a].d[k]) : static_cast<double>(gain[(a * c) + (k - mCore)]);
      };
      for (std::uint32_t a = 0; a < 6; ++a) {
        auto value = static_cast<double>(state[a].v);
        for (std::uint32_t k = 0; k < c; ++k) {
          value += static_cast<double>(gain[(a * c) + k]) * mSpace.parameters[mCore + k];
        }
        mResult->innermostState[a] = value;
        for (std::uint32_t b = 0; b <= a; ++b) {
          double covariance = mInnermostKinks[covIndex(a, b)];
          for (std::uint32_t k = 0; k < c; ++k) {
            covariance -= static_cast<double>(gain[(a * c) + k]) * static_cast<double>(gain[(b * c) + k]);
          }
          for (std::uint32_t k = 0; k < n; ++k) {
            for (std::uint32_t l = 0; l < n; ++l) {
              covariance += derivative(a, k) * static_cast<double>(mSpace.covariance[covIndex(k, l)]) * derivative(b, l);
            }
          }
          mResult->innermostCovariance[covIndex(a, b)] = covariance;
        }
      }
      mResult->innermost = true;
    }
  }

  // q/p through a segment's loss: its value times the loss's factor, its
  // derivatives times the loss's derivative (`EnergyLoss`).
  template <typename D>
  GPUhdi() static void throughLoss(D& qOverP, M factor, M derivative)
  {
    qOverP.v = factor * qOverP.v;
    for (std::size_t c = 0; c < qOverP.d.size(); ++c) {
      qOverP.d[c] *= static_cast<D::Derivative>(derivative);
    }
  }

  // Each chain: from its vertex V with its daughters' summed momentum and
  // charge, against the momentum through its rows (outermost first), then to
  // the plane about its end point -- the production point C for the root, its
  // parent's vertex for a composite: its link -- (through the point along the
  // beam, normal to the direction at the closest approach to it). Its model,
  // evaluated along the current solution with each carry (`refreshChains`):
  // the mean loss regained across each segment, its nearer part's at the
  // segment's start and the rest after the row (StepMaterial), the end's
  // plane, and the
  // equations' covariance S = R + sum_k J_k Q_k J_k^T + S_end: R the rows'
  // own; a scatterer at V and at each row, the Kalman's halves of the
  // segments' material on either side (Highland with the logarithm at the
  // whole path's x/X0; the loss's straggling on q/p), J_k how a kink there
  // moves every later equation; S_end the last segment's scattering onto the
  // end point, exact from the material table's moment (theta0^2 L^2
  // int t^2 dx / X across, over sin^2(theta) along the beam). A neutral
  // particle crosses nothing: S = R. The chains are separate particles: S is
  // block diagonal. Highland and the loss take the chain's |q|.
  [[nodiscard]] GPUd() decay_fit_detail::FreeState<kInputs, M> chainStart(std::span<const double> p, const Chain& chain) const
  {
    using namespace decay_fit_detail;
    using DC = Dual<kInputs, M>;
    FreeState<kInputs, M> state{};
    const std::uint32_t first = 3 * chain.vertex;
    const auto vertex = vertexOfInputs<kInputs, M>({p[first], p[first + 1], p[first + 2]}, chain.vertex);
    for (std::uint32_t c = 0; c < 3; ++c) {
      state[c] = vertex[c];
    }
    MomentumSum<DC> sum;
    for (std::uint32_t i = 0; i < mCount; ++i) {
      if (mTopology.under(i, chain.vertex)) {
        const std::uint32_t q = (3 * mVertexCount) + (3 * i);
        sum.add(momentumOfInputs<kInputs, M>(p[q], p[q + 1], p[q + 2], q, mCharges[i]).vector);
      }
    }
    const auto direction = directionOfMomentum(sum.vector);
    state[3] = direction.phi;
    state[4] = direction.theta;
    state[5] = DC{static_cast<M>(chain.charge)} / direction.p;
    return state;
  }

  // A chain's end point at \a p: C, or its parent's vertex (a parameter).
  [[nodiscard]] GPUd() std::array<decay_fit_detail::Dual<kInputs, M>, 3> endPoint(std::span<const double> p, const Chain& chain) const
  {
    using namespace decay_fit_detail;
    if (chain.end != -1) {
      const auto parent = static_cast<std::uint32_t>(chain.end);
      const std::uint32_t first = 3 * parent;
      return vertexOfInputs<kInputs, M>({p[first], p[first + 1], p[first + 2]}, parent);
    }
    std::array<Dual<kInputs, M>, 3> point{};
    for (std::uint32_t c = 0; c < 3; ++c) {
      point[c].v = static_cast<M>(mConstraints.point[c]);
    }
    return point;
  }

  // The plane about \a point for a state at (x, y) with direction phi.
  [[nodiscard]] GPUd() TrackingSurface endPlaneOf(const Vec3D& point, double x, double y, double phi, double theta, double qOverP) const
  {
    using namespace decay_fit_detail;
    const double curvature = mPhysicalField * qOverP / sinOf(theta);
    return beamLinePlane(static_cast<Scalar>(point[0]), static_cast<Scalar>(point[1]), static_cast<Scalar>(perigeeAzimuth(x - point[0], y - point[1], phi, curvature)));
  }

  // The chains' equations at \a p, predicted less measured, their rows of
  // derivatives by (the vertices, the momenta), under the current model:
  // after \a out's equations.
  [[nodiscard]] GPUd() bool chainEquations(std::span<const double> p, decay_fit_detail::EquationWriter<S>& out)
  {
    using namespace decay_fit_detail;
    for (const auto& chain : mChains) {
      auto state = chainStart(p, chain);
      const std::uint32_t rows = chain.rowCount;
      for (std::uint32_t j = 0; j < rows; ++j) {
        FreeState<kInputs, M> to{};
        std::array<Dual<kInputs, M>, 2> local{};
        throughLoss(state[5], chain.lossBefore[j], chain.lossBeforeDerivative[j]);
        if (!crossToPlane(state, chain.rows->planes[j], mPhysicalField, to, local)) {
          return false;
        }
        out.push(local[0] + static_cast<M>(-chain.rows->positions[j][0]));
        out.push(local[1] + static_cast<M>(-chain.rows->positions[j][1]));
        state = to;
        throughLoss(state[5], chain.loss[j], chain.lossDerivative[j]);
      }
      if (chain.end != -2) {
        FreeState<kInputs, M> to{};
        std::array<Dual<kInputs, M>, 2> local{};
        if (!crossToPlane(state, chain.endPlane, mPhysicalField, to, local)) {
          return false;
        }
        // the end point's own place on the plane
        const auto point = endPoint(p, chain);
        Dual<kInputs, M> target[3];
        surfaceToLocal(chain.endPlane, point.data(), target);
        out.push(local[0] - target[0]);
        out.push(local[1] - target[1]);
      }
    }
    return out.room;
  }

  // The chains' model along \a p's trajectories.
  [[nodiscard]] GPUd() VertexFitStatus refreshChains(std::span<const double> p)
  {
    using namespace decay_fit_detail;
    S* covariance = mSpace.chainCovariance;
    decay_fit_detail::fillN(covariance, covSize(mChainCount), S(0.));
    mInnermostKinks = {};
    decay_fit_detail::fillN(mSpace.scratch.innermostCross, 6U * mChainCount, S(0.));
    for (auto& chain : mChains) {
      const auto begin = chainStart(p, chain);
      std::array<M, 6> state{};
      for (std::uint32_t c = 0; c < 6; ++c) {
        state[c] = begin[c].v;
      }
      const std::uint32_t rows = chain.rowCount;
      const bool scatters = !exactlyEqual(chain.charge, 0.);
      const std::uint32_t planes = rows + (chain.end != -2 ? 1U : 0U);
      Vec3D end{};
      if (chain.end != -2) {
        const auto point = endPoint(p, chain);
        end = {point[0].v, point[1].v, point[2].v};
      }
      // Each crossing's step and local Jacobians by the state before it, the
      // segments' material and the states at the scatterers.
      auto* step = mSpace.scratch.step;
      auto* local = mSpace.scratch.local;
      auto* segment = mSpace.scratch.segment;
      auto* at = mSpace.scratch.at;
      M* straggling = mSpace.scratch.straggling;
      for (std::uint32_t j = 0; j <= rows; ++j) {
        step[j] = {};
        local[j] = {};
        at[j] = {};
      }
      for (std::uint32_t j = 0; j < rows; ++j) {
        segment[j] = {};
        straggling[j] = M(0.);
      }
      at[0] = state;
      double totalX2X0 = 0.;
      StepMoment last{};
      double lastLength = 0.;
      // the layer of the point a segment leaves, none at V
      LayerID previousLayer = kInvalidLayerID;
      for (std::uint32_t j = 0; j < planes; ++j) {
        const bool isRow = j < rows;
        if (!isRow) {
          chain.endPlane = endPlaneOf(end, state[0], state[1], state[3], state[4], state[5]);
        }
        const auto& plane = isRow ? chain.rows->planes[j] : chain.endPlane;
        FreeState<6, M> from{};
        for (std::uint32_t c = 0; c < 6; ++c) {
          from[c].v = state[c];
          from[c].d[c] = static_cast<decay_fit_detail::Derivative>(1.);
        }
        FreeState<6, M> to{};
        std::array<Dual<6, M>, 2> loc{};
        if (!crossToPlane(from, plane, mPhysicalField, to, loc)) {
          return VertexFitStatus::kNoCrossing;
        }
        for (std::uint32_t r = 0; r < 6; ++r) {
          for (std::uint32_t c = 0; c < 6; ++c) {
            step[j][(r * 6) + c] = static_cast<M>(to[r].d[c]);
          }
        }
        for (std::uint32_t r = 0; r < 2; ++r) {
          for (std::uint32_t c = 0; c < 6; ++c) {
            local[j][(r * 6) + c] = static_cast<M>(loc[r].d[c]);
          }
        }
        const Scalar a[3] = {static_cast<Scalar>(state[0]), static_cast<Scalar>(state[1]), static_cast<Scalar>(state[2])};
        const Scalar b[3] = {static_cast<Scalar>(to[0].v), static_cast<Scalar>(to[1].v), static_cast<Scalar>(to[2].v)};
        if (isRow) {
          M scale = 1.;
          M scaleBefore = 1.;
          M derivative = 1.;
          M derivativeBefore = 1.;
          if (scatters) {
            segment[j] = o2::gtrk::detail::stepMaterialOf(mMaterial.segment(previousLayer, a, plane.layer, b));
            if (!segment[j].found) {
              return VertexFitStatus::kNoMaterial;
            }
            totalX2X0 += static_cast<double>(segment[j].nearerX2X0 + segment[j].fartherX2X0);
            const auto charge = static_cast<Scalar>(o2::gpu::CAMath::Abs(chain.charge));
            const auto nearer = energyLoss(static_cast<Scalar>(state[5]), static_cast<Scalar>(chain.mass), charge, segment[j].nearerXRho);
            if (!nearer.ok) {
              return VertexFitStatus::kStopped;
            }
            if (segment[j].nearerXRho > 0.F) {
              // The segment again from its start, at the q/p past its nearer part.
              scaleBefore = static_cast<M>(nearer.momentumScale);
              derivativeBefore = static_cast<M>(nearer.qOverPDerivative);
              from[5].v = scaleBefore * state[5];
              from[5].d[5] = static_cast<decay_fit_detail::Derivative>(derivativeBefore);
              if (!crossToPlane(from, plane, mPhysicalField, to, loc)) {
                return VertexFitStatus::kNoCrossing;
              }
              for (std::uint32_t r = 0; r < 6; ++r) {
                for (std::uint32_t c = 0; c < 6; ++c) {
                  step[j][(r * 6) + c] = static_cast<M>(to[r].d[c]);
                }
              }
              for (std::uint32_t r = 0; r < 2; ++r) {
                for (std::uint32_t c = 0; c < 6; ++c) {
                  local[j][(r * 6) + c] = static_cast<M>(loc[r].d[c]);
                }
              }
            }
            const auto farther = energyLoss(static_cast<Scalar>(to[5].v), static_cast<Scalar>(chain.mass), charge, segment[j].fartherXRho);
            if (!farther.ok) {
              return VertexFitStatus::kStopped;
            }
            scale = static_cast<M>(farther.momentumScale);
            derivative = static_cast<M>(farther.qOverPDerivative);
            straggling[j] = static_cast<M>(nearer.varQOverP + farther.varQOverP);
          }
          chain.lossBefore[j] = scaleBefore;
          chain.loss[j] = scale;
          chain.lossBeforeDerivative[j] = derivativeBefore;
          chain.lossDerivative[j] = derivative;
          previousLayer = plane.layer;
          for (std::uint32_t c = 0; c < 6; ++c) {
            state[c] = to[c].v;
          }
          state[5] *= scale;
          at[j + 1] = state;
        } else if (scatters) {
          // the last segment, from the innermost row (or V) to the end point, t from it
          const Scalar endCoordinates[3] = {static_cast<Scalar>(end[0]), static_cast<Scalar>(end[1]), static_cast<Scalar>(end[2])};
          const auto lastSegment = mMaterial.segment(kInvalidLayerID, endCoordinates, previousLayer, a);
          if (!lastSegment.found) {
            return VertexFitStatus::kNoMaterial;
          }
          last = momentOf(lastSegment);
          lastLength = hypotOf(static_cast<double>(state[0]) - end[0], static_cast<double>(state[1]) - end[1], static_cast<double>(state[2]) - end[2]);
          totalX2X0 += static_cast<double>(last.x2X0);
        }
      }
      // This chain's block (packed, its lower triangle): its rows' own, then
      // each scatterer's kink carried to every later equation, then the last
      // segment's onto the end.
      const auto entry = [&](std::uint32_t a, std::uint32_t b) -> S& { return covariance[covIndex(chain.first + a, chain.first + b)]; };
      for (std::uint32_t j = 0; j < rows; ++j) {
        const std::uint32_t e = 2 * j;
        entry(e, e) = static_cast<S>(chain.rows->covariance[j][0]);
        entry(e + 1, e) = static_cast<S>(chain.rows->covariance[j][1]);
        entry(e + 1, e + 1) = static_cast<S>(chain.rows->covariance[j][2]);
      }
      if (!scatters) {
        continue;
      }
      const auto theta0 = [&](Scalar x2X0, const std::array<M, 6>& where) {
        return static_cast<double>(highlandTheta0(x2X0, static_cast<Scalar>(totalX2X0), static_cast<Scalar>(o2::gpu::CAMath::Abs(chain.charge / static_cast<double>(where[5]))), static_cast<Scalar>(chain.mass), static_cast<Scalar>(o2::gpu::CAMath::Abs(chain.charge))));
      };
      // scatterer k sits at at[k]: V (k = 0) or after row k - 1
      for (std::uint32_t kink = 0; kink <= rows; ++kink) {
        const auto& where = at[kink];
        M angle = 0.;
        if (kink < rows) {
          const auto nearer = static_cast<M>(theta0(segment[kink].nearerX2X0, where));
          angle += nearer * nearer;
        }
        if (kink > 0) {
          const auto farther = static_cast<M>(theta0(segment[kink - 1].fartherX2X0, where));
          angle += farther * farther;
        }
        const M sinTheta = sinOf(where[4]);
        const std::array<M, 3> variance{angle / (sinTheta * sinTheta), angle, kink > 0 ? straggling[kink - 1] : M(0.)};
        // the kink's sensitivity, 6 x 3, carried through the later crossings
        std::array<M, 18> g{};
        for (std::uint32_t c = 0; c < 3; ++c) {
          g[((3 + c) * 3) + c] = M(1.);
        }
        // and of the root's state after its innermost row (`innermostState`):
        // a kink at that row its own
        std::array<M, 18> inner = g;
        M* jac = mSpace.scratch.jac;
        decay_fit_detail::fillN(jac, 3 * chain.count, M(0.));
        for (std::uint32_t j = kink; j < planes; ++j) {
          for (std::uint32_t r = 0; r < 2; ++r) {
            for (std::uint32_t c = 0; c < 3; ++c) {
              M value = 0.;
              for (std::uint32_t q = 0; q < 6; ++q) {
                value += local[j][(r * 6) + q] * g[(q * 3) + c];
              }
              jac[(((2 * j) + r) * 3) + c] = value;
            }
          }
          std::array<M, 18> next{};
          for (std::uint32_t r = 0; r < 6; ++r) {
            for (std::uint32_t c = 0; c < 3; ++c) {
              for (std::uint32_t q = 0; q < 6; ++q) {
                next[(r * 3) + c] += step[j][(r * 6) + q] * g[(q * 3) + c];
              }
            }
          }
          if (j < rows) {
            for (std::uint32_t c = 0; c < 3; ++c) {
              next[(5 * 3) + c] *= chain.lossDerivative[j];
            }
          }
          g = next;
          if (j + 1 == rows) {
            inner = g;
          }
        }
        for (std::uint32_t a = 0; a < chain.count; ++a) {
          for (std::uint32_t b = 0; b <= a; ++b) {
            for (std::uint32_t c = 0; c < 3; ++c) {
              entry(a, b) += static_cast<S>(jac[(a * 3) + c] * variance[c] * jac[(b * 3) + c]);
            }
          }
        }
        if (chain.vertex == 0 && rows > 0U) {
          for (std::uint32_t a = 0; a < 6; ++a) {
            for (std::uint32_t b = 0; b <= a; ++b) {
              for (std::uint32_t c = 0; c < 3; ++c) {
                mInnermostKinks[covIndex(a, b)] += static_cast<double>(inner[(a * 3) + c] * variance[c] * inner[(b * 3) + c]);
              }
            }
            S* cross = mSpace.scratch.innermostCross + (a * mChainCount) + chain.first;
            for (std::uint32_t e = 0; e < chain.count; ++e) {
              for (std::uint32_t c = 0; c < 3; ++c) {
                cross[e] += static_cast<S>(inner[(a * 3) + c] * variance[c] * jac[(e * 3) + c]);
              }
            }
          }
        }
      }
      if (chain.end != -2 && last.x2X0 > 0.F) {
        const auto t0 = static_cast<double>(highlandTheta0(last.x2X0, static_cast<Scalar>(totalX2X0), static_cast<Scalar>(o2::gpu::CAMath::Abs(chain.charge / static_cast<double>(state[5]))), static_cast<Scalar>(chain.mass), static_cast<Scalar>(o2::gpu::CAMath::Abs(chain.charge))));
        const double across = t0 * t0 * lastLength * lastLength * static_cast<double>(last.x2X0T2) / static_cast<double>(last.x2X0);
        const double sinTheta = sinOf(static_cast<double>(state[4]));
        const std::uint32_t e = 2 * rows;
        entry(e, e) += static_cast<S>(across);
        entry(e + 1, e + 1) += static_cast<S>(across / (sinTheta * sinTheta));
      }
    }
    for (const auto& chain : mChains) {
      if (chain.end == -1) {
        // The point's own covariance, onto its plane's axes: the equations
        // are the helix's crossing less the point's place there.
        const std::uint32_t e = chain.first + chain.count - 2;
        const auto& c = mConstraints.pointCovariance;
        const auto onto = [&](const Scalar* u, const Scalar* v) {
          double sum = 0.;
          for (std::uint32_t k = 0; k < 3; ++k) {
            for (std::uint32_t l = 0; l < 3; ++l) {
              sum += static_cast<double>(u[k]) * c[covIndex(k, l)] * static_cast<double>(v[l]);
            }
          }
          return static_cast<S>(sum);
        };
        covariance[covIndex(e, e)] += onto(chain.endPlane.axis0, chain.endPlane.axis0);
        covariance[covIndex(e + 1, e)] += onto(chain.endPlane.axis1, chain.endPlane.axis0);
        covariance[covIndex(e + 1, e + 1)] += onto(chain.endPlane.axis1, chain.endPlane.axis1);
        mResult->pointSigma = sqrtOf(static_cast<double>(covariance[covIndex(e, e)]));
      }
    }
    // the covariance factored in place (not needed after)
    dense::semidefiniteFactor(dense::PackedView<S>{covariance}, mChainCount, mSpace.factorOrder, dense::MatrixView<S>{mSpace.chainFactor, mChainCount});
    mScattered.factor = mSpace.chainFactor;
    return VertexFitStatus::kOk;
  }

  // Each daughter carried to the perigee plane about its vertex in \a at.
  [[nodiscard]] GPUd() VertexFitStatus carry(std::span<const double> at)
  {
    using namespace decay_fit_detail;
    for (std::uint32_t i = 0; i < mCount; ++i) {
      const auto& daughter = mDaughters[i];
      if (daughter.unmeasured) {
        mResult->carried[i] = {static_cast<double>(daughter.innermost.phi()), static_cast<double>(daughter.innermost.theta()), static_cast<double>(daughter.innermost.qOverP())};
        continue;
      }
      const auto first = 3U * static_cast<std::uint32_t>(mTopology.vertexOfDaughter(i)); // its vertex's first coordinate
      const auto plane = perigeePlaneOf(daughter.propagator, daughter.innermost, daughter.surface, static_cast<Scalar>(at[first]), static_cast<Scalar>(at[first + 1]));
      BoundTrackState state = daughter.innermost;
      mResult->carryX2X0[i] = static_cast<double>(detail::hypothesis::segmentRadiation(daughter.propagator, mMaterial, daughter.innermost, daughter.surface, plane));
      if (daughter.mixture.size > 0) {
        // The electron: its mixture branched by the segment's radiation, every
        // component carried, the collapse on the plane.
        auto mixture = daughter.mixture;
        const auto status = detail::hypothesis::carryMixtureInward(daughter.propagator, mMaterial, daughter.surface, plane, static_cast<Scalar>(mResult->carryX2X0[i]), mixture);
        if (status != PropagationStatus::kOk || mixture.size == 0) {
          return VertexFitStatus::kCarryFailed;
        }
        detail::gsf::collapseMixture(mixture, state);
        // its components kept apart for the Gaussian sum
        if constexpr (Variant == DecayFitVariant::kGaussianSum) {
          auto& kept = mComponents[i];
          kept.clear();
          for (std::int32_t j = 0; j < mixture.size; ++j) {
            Component component{.logWeight = static_cast<double>(mixture.components[j].logWeight), .measurement = {}}; // normalised by the collapse
            if (!vertex_fit_detail::measurementOf(mixture.components[j].state, plane, component.measurement, &component.logDetCovariance)) {
              continue; // a component without a covariance is no measurement
            }
            kept.push_back(component);
          }
        }
        if (!vertex_fit_detail::measurementOf(state, plane, mSpace.measurements[i])) {
          return VertexFitStatus::kSingular;
        }
      } else if (const auto status = vertex_fit_detail::carriedMeasurement(daughter.propagator, mMaterial, daughter.surface, plane, state, mSpace.measurements[i]); status != VertexFitStatus::kOk) {
        return status;
      }
      mResult->carried[i] = {static_cast<double>(state.phi()), static_cast<double>(state.theta()), static_cast<double>(state.qOverP())};
      for (std::uint32_t r = 0; r < 3; ++r) {
        for (std::uint32_t c = 0; c <= r; ++c) {
          mResult->carriedCovariance[i][covIndex(r, c)] = static_cast<double>(state.covAt(r + 2, c + 2));
        }
      }
    }
    return VertexFitStatus::kOk;
  }

  // The chi2 at \a p and, with \a normal (n x n) and \a gradient (n), the
  // normal equations' matrix and right-hand side; false if a helix misses
  // its plane. Never inlined on the device: one copy, not one at each of its
  // callers (the trials, the covariance, the Gaussian sum).
  [[nodiscard]] GPUdnii() bool evaluate(std::span<const double> p, double& chi2, double& rounding, S* normal, S* gradient) const
  {
    using namespace decay_fit_detail;
    chi2 = 0.;
    rounding = 0.;
    if (normal != nullptr) {
      decay_fit_detail::fillN(normal, covSize(mParameterCount), S(0.));
      decay_fit_detail::fillN(gradient, mParameterCount, S(0.));
    }
    for (std::uint32_t i = 0; i < mCount; ++i) {
      const auto& daughter = mDaughters[i];
      if (daughter.unmeasured) {
        continue; // no measurement
      }
      const double fieldScale = daughter.neutral ? 0. : daughter.propagator.template fieldScale<double>();
      const std::uint32_t q = (3 * mVertexCount) + (3 * i);
      const std::uint32_t w = 3 * static_cast<std::uint32_t>(mTopology.vertexOfDaughter(i));
      const std::array<std::uint32_t, vertex_fit_detail::kTrackParameters> index{w, w + 1, w + 2, q, q + 1, q + 2};
      std::array<double, vertex_fit_detail::kTrackParameters> at{};
      for (std::uint32_t c = 0; c < vertex_fit_detail::kTrackParameters; ++c) {
        at[c] = p[index[c]];
      }
      vertex_fit_detail::TrackTerm<S> term;
      if (!vertex_fit_detail::trackTerm<M>(mSpace.measurements[i], fieldScale, at, chi2, rounding, normal != nullptr ? &term : nullptr)) {
        return false;
      }
      if (normal == nullptr) {
        continue;
      }
      // Its term over its six parameters into N and g (the lower triangle:
      // the indices rise with a).
      for (std::uint32_t a = 0; a < vertex_fit_detail::kTrackParameters; ++a) {
        gradient[index[a]] += term.gradient[a];
        for (std::uint32_t b = 0; b <= a; ++b) {
          normal[covIndex(index[a], index[b])] += term.normal[covIndex(a, b)];
        }
      }
    }
    // The chains' rows: the inputs' precision (`minimiseFrozen`).
    for (const auto& mother : mMothers) {
      for (std::uint32_t j = 0; j < mother.planes.size(); ++j) {
        rounding += (vertex_fit_detail::roundingOf(mother.positions[j][0]) / mother.covariance[j][0]) + (vertex_fit_detail::roundingOf(mother.positions[j][1]) / mother.covariance[j][2]);
      }
    }
    mScattered.addPrior(p, chi2, normal, gradient);
    // The resonances' masses (`Resonance`): Breit-Wigner terms.
    for (const auto& resonance : mConstraints.resonances) {
      using DR = Dual<kInputs, M>;
      PairwiseMass<DR, kMaxDaughters> sum;
      for (const std::int32_t daughter : resonance.daughters) {
        const auto i = static_cast<std::uint32_t>(daughter);
        const std::uint32_t q = (3 * mVertexCount) + (3 * i);
        const auto momentum = momentumOfInputs<kInputs, M>(p[q], p[q + 1], p[q + 2], q, mCharges[i]);
        sum.add(momentum, energyOf(momentum, mDaughters[i].mass), mDaughters[i].mass);
      }
      const DR mass2 = sum.massSquared();
      if (!(static_cast<double>(mass2.v) > 0.)) {
        return false;
      }
      const double big = resonance.massGeV;
      const DR u = (mass2 + static_cast<M>(-(big * big))) / DR{static_cast<M>(big * resonance.widthGeV)};
      const M u2 = u.v * u.v;
      chi2 += 2. * log1pOf(static_cast<double>(u2));
      const M weight = 0.5;                       // the Fisher information of chi2 / 2 per unit u^2
      const M slope = M(2.) * u.v / (M(1.) + u2); // d(chi2 / 2) / du
      if (normal == nullptr) {
        continue;
      }
      for (std::uint32_t a = 0; a < mCore; ++a) {
        gradient[a] -= static_cast<S>(slope * static_cast<M>(u.d[a]));
        for (std::uint32_t b = 0; b <= a; ++b) {
          normal[covIndex(a, b)] += static_cast<S>(weight * static_cast<M>(u.d[a]) * static_cast<M>(u.d[b]));
        }
      }
    }
    return true;
  }

  // The constraints' values and rows at \a p, into `mSpace.values` and `mSpace.rows`
  // (m x n).
  [[nodiscard]] GPUd() bool constraintsAt(std::span<const double> p)
  {
    using namespace decay_fit_detail;
    std::array<Vec3D, kMaxVertices> vertices{};
    for (std::uint32_t w = 0; w < mVertexCount; ++w) {
      const std::uint32_t first = 3 * w;
      vertices[w] = {p[first], p[first + 1], p[first + 2]};
    }
    std::array<Vec3D, kMaxDaughters> momenta{};
    for (std::uint32_t i = 0; i < mCount; ++i) {
      const std::uint32_t q = (3 * mVertexCount) + (3 * i);
      momenta[i] = {p[q], p[q + 1], p[q + 2]};
    }
    EquationWriter<S> out{.values = mSpace.values, .rows = mSpace.rows, .stride = mParameterCount, .width = mCore, .capacity = mValueCount};
    if (!evaluateConstraints<Shape, M>(mConstraints, mTopology, std::span<const Vec3D>{vertices.data(), mVertexCount}, std::span<const Vec3D>{momenta.data(), mCount}, std::span<const double>{mMasses}, std::span<const double>{mCharges}, out)) {
      return false;
    }
    mScattered.row = out.written;
    if (mChainCount > 0 && !chainEquations(p, out)) {
      return false;
    }
    if (out.written != mValueCount) {
      return false;
    }
    for (std::uint32_t a = 0; a < mValueCount; ++a) {
      decay_fit_detail::fillN(mSpace.rows + (a * mParameterCount) + mCore, mParameterCount - mCore, S(0.));
    }
    if (mChainCount > 0) {
      mScattered.apply(p, mParameterCount, mSpace.values, mSpace.rows);
    }
    return true;
  }

  // The normal equations' linear algebra for `minimiseFrozen`: one dense
  // matrix over all parameters, the constraints by their Lagrange system.
  struct DenseSystem {
    DecayVertexFitter* fitter = nullptr;
    [[nodiscard]] GPUd() bool constrained() const { return fitter->mConstrained; }
    [[nodiscard]] GPUd() bool evaluate(std::span<const double> p, double& chi2, double& rounding, bool normal) const
    {
      const auto& space = fitter->mSpace.solve;
      return fitter->evaluate(p, chi2, rounding, normal ? space.normal : nullptr, normal ? space.gradient : nullptr);
    }
    [[nodiscard]] GPUd() double violation() const
    {
      double sum = 0.;
      for (const S c : fitter->values()) {
        sum += o2::gpu::CAMath::Abs(static_cast<double>(c));
      }
      return sum;
    }
    [[nodiscard]] GPUd() VertexFitStatus newton(std::span<const double> p, S* step, double& mu, double& violationSum, double& lambdaC) const
    {
      using namespace decay_fit_detail;
      const auto& space = fitter->mSpace.solve;
      const std::uint32_t n = fitter->mParameterCount;
      copyN(space.gradient, n, step);
      if (constrained()) {
        if (!fitter->constraintsAt(p)) {
          return VertexFitStatus::kNoCrossing;
        }
        const auto values = fitter->values();
        if (!constrainedStep(space.lagrange, space.normal, n, space.gradient, fitter->mSpace.rows, values, step, nullptr, space.multipliers)) {
          return VertexFitStatus::kSingular;
        }
        for (std::uint32_t j = 0; j < values.size(); ++j) {
          mu = o2::gpu::CAMath::Max(mu, o2::gpu::CAMath::Abs(static_cast<double>(space.multipliers[j])));
          lambdaC += static_cast<double>(space.multipliers[j]) * static_cast<double>(values[j]);
        }
        violationSum = violation();
        return VertexFitStatus::kOk;
      }
      Cholesky<S> llt{.l = space.factor};
      if (!llt.factor(space.normal, n)) {
        return VertexFitStatus::kSingular;
      }
      llt.solve(step);
      return VertexFitStatus::kOk;
    }
    [[nodiscard]] GPUd() bool damped(double tau, bool curved, S* d) const
    {
      using namespace decay_fit_detail;
      const auto& space = fitter->mSpace.solve;
      const std::uint32_t n = fitter->mParameterCount;
      for (std::uint32_t a = 0; a < n; ++a) {
        for (std::uint32_t b = 0; b <= a; ++b) {
          space.damped[covIndex(a, b)] = space.normal[covIndex(a, b)] + (curved ? space.curvature[covIndex(a, b)] : S(0.)) + (a == b ? static_cast<S>(tau) * space.normal[covIndex(a, a)] : S(0.));
        }
      }
      if (constrained()) {
        return constrainedStep(space.lagrange, space.damped, n, space.gradient, fitter->mSpace.rows, fitter->values(), d, nullptr);
      }
      Cholesky<S> llt{.l = space.factor};
      if (!llt.factor(space.damped, n)) {
        return false;
      }
      copyN(space.gradient, n, d);
      llt.solve(d);
      return true;
    }
    [[nodiscard]] GPUd() double quadratic(const S* v, double start) const
    {
      const S* normal = fitter->mSpace.solve.normal;
      const std::uint32_t n = fitter->mParameterCount;
      double sum = start;
      for (std::uint32_t a = 0; a < n; ++a) {
        for (std::uint32_t b = 0; b < n; ++b) {
          sum += static_cast<double>(v[a]) * static_cast<double>(normal[covIndex(a, b)]) * static_cast<double>(v[b]);
        }
      }
      return sum;
    }
    GPUd() void forms(const S* v, double& gd, double& dNd, double& dDd, double& dSd) const
    {
      const auto& space = fitter->mSpace.solve;
      const std::uint32_t n = fitter->mParameterCount;
      gd = dNd = dDd = dSd = 0.;
      for (std::uint32_t a = 0; a < n; ++a) {
        gd += static_cast<double>(space.gradient[a]) * static_cast<double>(v[a]);
        dDd += static_cast<double>(space.normal[covIndex(a, a)]) * static_cast<double>(v[a]) * static_cast<double>(v[a]);
        for (std::uint32_t b = 0; b < n; ++b) {
          dNd += static_cast<double>(v[a]) * static_cast<double>(space.normal[covIndex(a, b)]) * static_cast<double>(v[b]);
          dSd += static_cast<double>(v[a]) * static_cast<double>(space.curvature[covIndex(a, b)]) * static_cast<double>(v[b]);
        }
      }
    }
    GPUd() void restart() const
    {
      decay_fit_detail::fillN(fitter->mSpace.solve.curvature, covSize(fitter->mParameterCount), S(0.));
    }
    GPUd() void keep() const
    {
      const auto& space = fitter->mSpace.solve;
      decay_fit_detail::copyN(space.gradient, fitter->mParameterCount, space.kept);
    }
    // Dennis, Gay and Welsch's update of S along s = scale d, y = g(start) -
    // g(end) (g the chi2's halved descent gradient: y ~ (N + S) s), y# = y -
    // N s at the end: S sized by min(1, |s.y#| / |s.S.s|), then the
    // symmetric rank-two change of least weighted size that gives S s = y#,
    // S += (w y^T + y w^T) / y.s - (w.s) y y^T / (y.s)^2, w = y# - S s. No
    // change where y.s <= 0 (no positive curvature along s to scale by).
    GPUd() void secant(const S* d, double scale) const
    {
      using namespace decay_fit_detail;
      const auto& space = fitter->mSpace.solve;
      const std::uint32_t n = fitter->mParameterCount;
      double ys = 0.;
      for (std::uint32_t a = 0; a < n; ++a) {
        space.kept[a] -= space.gradient[a];
        ys += static_cast<double>(space.kept[a]) * scale * static_cast<double>(d[a]);
      }
      if (!(ys > 0.)) {
        return;
      }
      double sYs = 0.;
      double sSs = 0.;
      for (std::uint32_t a = 0; a < n; ++a) {
        double ns = 0.;
        double ss = 0.;
        for (std::uint32_t b = 0; b < n; ++b) {
          const double sb = scale * static_cast<double>(d[b]);
          ns += static_cast<double>(space.normal[covIndex(a, b)]) * sb;
          ss += static_cast<double>(space.curvature[covIndex(a, b)]) * sb;
        }
        const double ysharp = static_cast<double>(space.kept[a]) - ns;
        space.secant[a] = static_cast<S>(ysharp);
        sYs += scale * static_cast<double>(d[a]) * ysharp;
        sSs += scale * static_cast<double>(d[a]) * ss;
      }
      const double size = o2::gpu::CAMath::Abs(sSs) > o2::gpu::CAMath::Abs(sYs) ? o2::gpu::CAMath::Abs(sYs) / o2::gpu::CAMath::Abs(sSs) : 1.;
      double ws = 0.;
      for (std::uint32_t a = 0; a < n; ++a) {
        double ss = 0.;
        for (std::uint32_t b = 0; b < n; ++b) {
          ss += static_cast<double>(space.curvature[covIndex(a, b)]) * scale * static_cast<double>(d[b]);
        }
        space.secant[a] -= static_cast<S>(size * ss);
        ws += static_cast<double>(space.secant[a]) * scale * static_cast<double>(d[a]);
      }
      for (std::uint32_t a = 0; a < n; ++a) {
        for (std::uint32_t b = 0; b <= a; ++b) {
          const auto ya = static_cast<double>(space.kept[a]);
          const auto yb = static_cast<double>(space.kept[b]);
          const auto wa = static_cast<double>(space.secant[a]);
          const auto wb = static_cast<double>(space.secant[b]);
          const double change = (((wa * yb) + (ya * wb)) / ys) - (ws * ya * yb / (ys * ys));
          space.curvature[covIndex(a, b)] = static_cast<S>((size * static_cast<double>(space.curvature[covIndex(a, b)])) + change);
        }
      }
    }
    // Never inlined on the device: one copy, not one at each step of the
    // line search.
    [[nodiscard]] GPUdnii() bool trial(std::span<const double> p, double& chi2, double& rounding, double& violationSum) const
    {
      const auto& space = fitter->mSpace.solve;
      if (!fitter->evaluate(p, chi2, rounding, space.normal, space.gradient) || (constrained() && !fitter->constraintsAt(p))) {
        return false;
      }
      violationSum = constrained() ? violation() : 0.;
      return true;
    }
  };

  /// `minimiseFrozen` under the current model, from \a parameters. Never
  /// inlined on the device: one copy, not one in the model loop and another in
  /// the Gaussian sum.
  [[nodiscard]] GPUdnii() VertexFitStatus minimise(std::span<double> parameters, double& chi2, vertex_fit_detail::MinimiserState& state)
  {
    DenseSystem system{.fitter = this};
    const auto& space = mSpace.solve;
    return vertex_fit_detail::minimiseFrozen<M>(system, mParameterCount, mNdf, parameters, space.trial, space.step, space.dampedStep, chi2, state);
  }

  // The carried measurements are the model (`modelLoop`): carried anew to
  // the planes about the solution, the chains' model with them.
  /// False if the fit ends here (`mResult` is final).
  [[nodiscard]] GPUd() bool modelLoop()
  {
    const auto refresh = [this] {
      if (const auto status = carry(parameters()); status != VertexFitStatus::kOk) {
        return status;
      }
      return mChainCount > 0 ? refreshChains(parameters()) : VertexFitStatus::kOk;
    };
    const auto minimiseOnce = [this] { return minimise(parameters(), mChi2, mMinimiser); };
    return vertex_fit_detail::modelLoop(refresh, minimiseOnce, mMinimiser, *mResult);
  }

  // The covariance at the solution, with the measurements of the last carry,
  // into `mSpace.covariance` (packed).
  /// False if the fit ends here (`mResult` is final).
  [[nodiscard]] GPUd() bool covariance()
  {
    using namespace decay_fit_detail;
    double rounding = 0.;
    if (!evaluate(parameters(), mChi2, rounding, mSpace.solve.normal, mSpace.solve.gradient)) {
      mResult->status = VertexFitStatus::kNoCrossing;
      return false;
    }
    if (mConstrained) {
      if (!constraintsAt(parameters()) || !constrainedStep(mSpace.solve.lagrange, mSpace.solve.normal, mParameterCount, mSpace.solve.gradient, mSpace.rows, values(), nullptr, mSpace.covariance)) {
        mResult->status = VertexFitStatus::kSingular;
        return false;
      }
    } else {
      Cholesky<S> llt{.l = mSpace.solve.factor};
      if (!llt.factor(mSpace.solve.normal, mParameterCount)) {
        mResult->status = VertexFitStatus::kSingular;
        return false;
      }
      llt.inverse(mSpace.covariance);
    }
    return true;
  }

  // The Gaussian sum: the electrons' carried mixtures kept, a fit per
  // combination of their components (one each) from this solution under this
  // model, weighted by the components' weights times the combination's
  // evidence -- exp(-chi2 / 2) times the posterior's volume over the
  // measurements', sqrt(det C) / prod sqrt(det V), C over the constraints'
  // surface (det(Z^T N Z) = |det KKT| / det(C C^T)) --; the result the
  // posterior mixture's mean and covariance, its chi2 the weighted mean.
  GPUd() void gaussianSum()
  {
    using namespace decay_fit_detail;
    const std::uint32_t n = mParameterCount;
    FixedVector<std::uint32_t, kMaxDaughters> electrons;
    for (std::uint32_t i = 0; i < mCount; ++i) {
      if (!mComponents[i].empty()) {
        electrons.push_back(i);
      }
    }
    if (!electrons.empty()) {
      decay_fit_detail::copyN(mSpace.measurements, mCount, mSpace.saved);
      decay_fit_detail::copyN(mSpace.parameters, n, mSpace.from);
      // Combination k picks, per electron, its component k's digit in the
      // mixed radix of the mixtures' sizes, the first electron's the fastest.
      std::uint32_t tried = 1U;
      for (const std::uint32_t e : electrons) {
        tried *= mComponents[e].size();
      }
      MixtureCollapse<S> collapse(std::span<double>{mSpace.collapseMean, n}, std::span<S>{mSpace.collapseScatter, covSize(n)});
      const std::span<double> fitParameters{mSpace.fitParameters, n};
      for (std::uint32_t combination = 0; combination < tried; ++combination) {
        double logWeight = 0.;
        std::uint32_t digits = combination;
        for (const std::uint32_t e : electrons) {
          const auto& kept = mComponents[e];
          const auto& component = kept[digits % kept.size()];
          digits /= kept.size();
          mSpace.measurements[e] = component.measurement;
          logWeight += component.logWeight - (0.5 * component.logDetCovariance);
        }
        decay_fit_detail::copyN(mSpace.from, n, mSpace.fitParameters);
        double fitChi2 = 0.;
        vertex_fit_detail::MinimiserState combinationState{.mu = mMinimiser.mu};
        if (minimise(fitParameters, fitChi2, combinationState) != VertexFitStatus::kOk) {
          continue;
        }
        double unusedRounding = 0.;
        S* matrix = mSpace.solve.normal;
        S* rhs = mSpace.solve.gradient;
        bool ok = evaluate(fitParameters, fitChi2, unusedRounding, matrix, rhs);
        double logVolume = 0.;
        if (ok && mConstrained) {
          S logKKT = 0.;
          ok = constraintsAt(fitParameters) && constrainedStep(mSpace.solve.lagrange, matrix, mParameterCount, rhs, mSpace.rows, values(), nullptr, mSpace.fitCovariance, nullptr, &logKKT);
          // C C^T, m x m, packed.
          const std::uint32_t m = mValueCount;
          S* square = mSpace.square;
          for (std::uint32_t j = 0; j < m; ++j) {
            for (std::uint32_t c = 0; c <= j; ++c) {
              S sum = 0.;
              for (std::uint32_t b = 0; b < mParameterCount; ++b) {
                sum += mSpace.rows[(j * mParameterCount) + b] * mSpace.rows[(c * mParameterCount) + b];
              }
              square[covIndex(j, c)] = sum;
            }
          }
          Cholesky<S> llt{.l = mSpace.solve.factor};
          ok = ok && llt.factor(square, m);
          logVolume = ok ? static_cast<double>(logKKT) - static_cast<double>(llt.logDeterminant()) : 0.;
        } else if (ok) {
          Cholesky<S> llt{.l = mSpace.solve.factor};
          ok = llt.factor(matrix, mParameterCount);
          if (ok) {
            logVolume = static_cast<double>(llt.logDeterminant());
            llt.inverse(mSpace.fitCovariance);
          }
        }
        if (ok) {
          collapse.add(logWeight - (0.5 * fitChi2) - (0.5 * logVolume), fitParameters, std::span<const S>{mSpace.fitCovariance, covSize(n)}, fitChi2);
        }
      }
      decay_fit_detail::copyN(mSpace.saved, mCount, mSpace.measurements);
      mResult->combinationsTried = static_cast<std::uint16_t>(o2::gpu::CAMath::Min<std::uint32_t>(tried, 65535U));
      if (collapse.count == 0) {
        mResult->status = VertexFitStatus::kNotConverged;
      } else {
        decay_fit_detail::copyN(collapse.mean.data(), collapse.mean.size(), mSpace.parameters);
        mChi2 = collapse.meanChi2();
        collapse.covarianceInto(mSpace.covariance);
        mResult->combinations = static_cast<std::uint16_t>(o2::gpu::CAMath::Min(collapse.count, 65535));
      }
    }
  }

  std::span<const DecayDaughter> mDaughters;
  // The fitter lives for one fit over its caller's inputs.
  const Material& mMaterial;            // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  const DecayConstraints& mConstraints; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  const DecayTopology& mTopology;       // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  std::span<const DecayMother> mMothers;
  DecayVertexFitResult* mResult = nullptr;        ///< the caller's, during `fit`
  VertexFitStatus mStatus = VertexFitStatus::kOk; ///< `prepare`'s verdict
  bool mPrepared = false;
  std::uint32_t mCount = 0;          ///< the daughters
  std::uint32_t mVertexCount = 0;    ///< the tree's vertices
  std::uint32_t mCore = 0;           ///< the vertices' and momenta's parameters, 3K + 3N
  std::uint32_t mParameterCount = 0; ///< with the chains' nuisances after them: n
  std::uint32_t mChainCount = 0;     ///< the chains' equations: c
  std::uint32_t mChainRows = 0;      ///< the chains' rows
  std::uint32_t mLongestChain = 0;   ///< the most rows of one chain
  std::uint32_t mElectrons = 0;      ///< the daughters with a mixture
  std::uint32_t mValueCount = 0;     ///< the constraint equations, the chains' among them: m
  FixedVector<double, kMaxDaughters> mCharges;
  FixedVector<Chain, kMaxVertices> mChains;
  std::array<double, covSize(6)> mInnermostKinks{}; ///< the root's kinks' covariance after its innermost row, the last model's (W, `innermostState`)
  decay_fit_detail::ScatteredEquations<S> mScattered;
  std::array<Components, kMaxDaughters> mComponents{};
  double mPhysicalField = 0.;
  FixedVector<double, kMaxDaughters> mMasses;
  bool mConstrained = false;
  double mChi2 = 0.;
  std::int32_t mNdf = 0;
  vertex_fit_detail::MinimiserState mMinimiser; ///< across the model's evaluations
  Space mSpace;                                 ///< the workspace (`bind`)
};

/// A `DecayVertexFitter`'s fit of one decay from `decayFitStart`'s start, in
/// a workspace of its own.
template <DetectorLayout Det, DecayFitVariant Variant, typename ModelScalar = double, typename SolveScalar = double, typename Material>
[[nodiscard]] DecayVertexFitResult fitDecayVertex(std::span<const DecayDaughter> daughters, const Material& material, const DecayConstraints& constraints = {}, const DecayTopology& topology = {}, std::span<const DecayMother> mothers = {})
{
  std::array<Vec3D, decay_fit_detail::kMaxConstrainedVertices> start{};
  const bool started = decayFitStart<Det>(daughters, constraints, topology, mothers, start);
  DecayVertexFitter<Det, Variant, Material, kLargestDecayShape, ModelScalar, SolveScalar> fitter(daughters, material, constraints, topology, mothers);
  WorkspaceBuffer workspace;
  DecayVertexFitResult result;
  fitter.fit(std::span<const Vec3D>{start.data(), started ? topology.vertices() : 0U}, workspace.take(fitter.workspace()), result);
  return result;
}

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_DECAYVERTEXFIT_H_

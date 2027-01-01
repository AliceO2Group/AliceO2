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

/// \file SecondaryVertexFit.h
/// \brief A secondary vertexing candidate's fit by index (`fitSecondary`):
///        the same code on the host and in a device kernel.
///
/// A candidate is its channel (`SecondaryFitChannel`: its decay's tree, its
/// constraints, its mother's mass, made once per run), its daughter-table
/// entries (one per leaf; `SecondaryFitEntry`: the refit's state on the
/// innermost measurement, that measurement's plane, the species), its
/// vertices' start and the groups of primary vertices it may point at; a
/// charged decay's own rows, if it left any before it decayed (a tracked Xi
/// or Omega: `DecayMother`). The fit builds the daughters from the entries,
/// fits them under the channel,
/// gives the decay's and its composites' kinematics and flights, points the
/// candidate at the group whose primary vertex its flight points at best and
/// counts its leaves whose first measurement lies behind their vertex.
/// Everything it reads is in `SecondaryFitView`: host or device memory.

#ifndef GTRK_VERTEXING_SECONDARYVERTEXFIT_H_
#define GTRK_VERTEXING_SECONDARYVERTEXFIT_H_

#include "GenericTracking/Base/FixedVector.h"
#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/HypothesisRefit.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Vertexing/DecayObservables.h"
#include "GenericTracking/Vertexing/DecayVertexFit.h"
#include "GenericTracking/Vertexing/HelixPointing.h"
#include "GenericTracking/Vertexing/VertexFit.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace o2::gtrk
{

/// A hypothesis as the fit's tree (`expandHypothesis`, DecayCandidateFit.h):
/// its leaves -- each composite's tracks in turn, then its own --, their
/// species and charges, the topology (vertex 0 the hypothesis's, vertex 1 + c
/// composite c's) and each composite's leaves and mass.
struct ExpandedHypothesis {
  VertexFitStatus status = VertexFitStatus::kOk; ///< kInvalidInput or kTooLarge for a hypothesis the fit cannot take
  FixedVector<Species, decay_fit_detail::kMaxConstrainedDaughters> species;
  FixedVector<std::int8_t, decay_fit_detail::kMaxConstrainedDaughters> charges;
  DecayTopology topology;
  std::array<FixedVector<std::int32_t, decay_fit_detail::kMaxConstrainedDaughters>, decay_fit_detail::kMaxConstrainedVertices - 1> compositeLeaves{};
  FixedVector<double, decay_fit_detail::kMaxConstrainedVertices - 1> compositeMasses;
  /// The tree's size, which its fit is compiled for.
  [[nodiscard]] GPUhdi() DecayShape shape() const { return {.vertices = topology.vertices(), .daughters = species.size()}; }
};

/// A candidate's fit and observables.
struct DecayCandidateResult {
  DecayVertexFitResult fit;
  DecayKinematics kinematics; ///< all leaves'
  DecayFlight flight;         ///< from the reference point; zero without one
  bool hasPoint = false;
  /// Per composite: its leaves' kinematics and its flight from its parent's vertex.
  FixedVector<DecayKinematics, decay_fit_detail::kMaxConstrainedVertices - 1> composites;
  FixedVector<DecayFlight, decay_fit_detail::kMaxConstrainedVertices - 1> compositeFlights;
};

/// A fit's daughters' kinematics (`decayKinematics`) with their \a masses;
/// a fit of \a Shape at most.
template <DecayShape Shape = kLargestDecayShape>
[[nodiscard]] GPUhdi() DecayKinematics fitKinematics(const DecayVertexFitResult& fit, std::span<const double> masses)
{
  const auto vertices = fit.vertices.size();
  return decayKinematics<Shape>(std::span<const Vec3D>{fit.momenta.data(), fit.momenta.size()}, masses, std::span<const double>{fit.charges.data(), fit.charges.size()}, [&](std::uint32_t a, std::uint32_t b) { return fit.covarianceAt((3 * vertices) + a, (3 * vertices) + b); });
}

/// The flight of a fit's root, of mass \a mass, from \a point (`decayFlight`);
/// a fit of \a Shape at most.
template <DecayShape Shape = kLargestDecayShape>
[[nodiscard]] GPUhdi() DecayFlight fitFlight(const DecayVertexFitResult& fit, const MeasuredPoint& point, double mass)
{
  return decayFlight<Shape>(fit.vertex, std::span<const Vec3D>{fit.momenta.data(), fit.momenta.size()}, std::span<const double>{fit.charges.data(), fit.charges.size()}, point.position, point.covariance, mass, fit.vertices.size(), [&](std::uint32_t a, std::uint32_t b) { return fit.covarianceAt(a, b); });
}

/// \a result's (converged) kinematics, its composites' and their flights,
/// from its fit of \a daughters under \a tree; a fit of \a Shape at most.
template <DecayShape Shape = kLargestDecayShape>
GPUhdi() void candidateObservables(std::span<const DecayDaughter> daughters, const ExpandedHypothesis& tree, DecayCandidateResult& result)
{
  const auto& fit = result.fit;
  std::array<double, Shape.daughters> masses{};
  for (std::uint32_t i = 0; i < daughters.size(); ++i) {
    masses[i] = daughters[i].mass;
  }
  const std::span<const double> massSpan{masses.data(), daughters.size()};
  const std::span<const Vec3D> vertices{fit.vertices.data(), fit.vertices.size()};
  const std::span<const Vec3D> momenta{fit.momenta.data(), fit.momenta.size()};
  const std::span<const double> charges{fit.charges.data(), fit.charges.size()};
  const auto at = [&](std::uint32_t a, std::uint32_t b) { return fit.covarianceAt(a, b); };
  result.kinematics = fitKinematics<Shape>(fit, massSpan);
  for (std::uint32_t k = 0; k < tree.compositeMasses.size(); ++k) {
    const std::span<const std::int32_t> leaves{tree.compositeLeaves[k].data(), tree.compositeLeaves[k].size()};
    result.composites.push_back(subsetKinematics<Shape>(momenta, massSpan, charges, leaves, fit.vertices.size(), at));
    result.compositeFlights.push_back(compositeFlight<Shape>(vertices, k + 1, static_cast<std::uint32_t>(tree.topology.parent[k + 1]), momenta, charges, leaves, tree.compositeMasses[k], at));
  }
}

/// How many of \a daughters, \a topology's leaves, have their first
/// measurement behind their vertex in \a fit (`planeAhead`: the fit carried
/// them forward to it); a decay's own lie before it.
[[nodiscard]] GPUdi() std::int32_t leavesAhead(std::span<const DecayDaughter> daughters, const DecayTopology& topology, const DecayVertexFitResult& fit)
{
  std::int32_t ahead = 0;
  for (std::uint32_t i = 0; i < daughters.size(); ++i) {
    const auto& vertex = fit.vertices[static_cast<std::uint32_t>(topology.vertexOfDaughter(i))];
    const auto& daughter = daughters[i];
    const auto plane = perigeePlaneOf(daughter.propagator, daughter.innermost, daughter.surface, static_cast<Scalar>(vertex[0]), static_cast<Scalar>(vertex[1]));
    ahead += detail::hypothesis::planeAhead(daughter.innermost, daughter.surface, plane) ? 1 : 0;
  }
  return ahead;
}

/// A channel as its fits take it (see the file's comment).
struct SecondaryFitChannel {
  ExpandedHypothesis tree;
  DecayConstraints constraints;
  double massGeV = 0.; ///< the mother's
};

/// A daughter-table entry as the fits take it (see the file's comment).
struct SecondaryFitEntry {
  BoundTrackState state;
  TrackingSurface plane;
  std::int32_t mixture = -1; ///< an electron's mixture, an index of the view's; -1 for another species
  std::uint8_t species = 0U; ///< an index of the view's species
};

/// The shapes the secondary vertexing's fits are compiled for, each its own
/// fit (its capacities, its dual numbers' width) on the host and a device
/// (a kernel per layout, shape and variant there: gpu/kernels.cmake): a
/// pair (one vertex, two daughters), a cascade (a pair as its composite and
/// one track: two vertices, three daughters), a three-body decay (one
/// vertex, three daughters).
inline constexpr DecayShape kPairShape{.vertices = 1, .daughters = 2};
inline constexpr DecayShape kCascadeShape{.vertices = 2, .daughters = 3};
inline constexpr DecayShape kThreeBodyShape{.vertices = 1, .daughters = 3};
inline constexpr std::array<DecayShape, 3> kSecondaryFitShapes{kPairShape, kCascadeShape, kThreeBodyShape};

/// No group: the candidate points at no primary vertex.
inline constexpr std::uint32_t kNoSecondaryGroup = std::numeric_limits<std::uint32_t>::max();

/// What the fits read (see the file's comment): per channel, per entry, the
/// table's species and mixtures, per group its point (-1 for none), the
/// points, the field; the candidates' own rows, each row's plane, place
/// (loc0, loc1 [cm]) and covariance (loc0, loc0 loc1, loc1 [cm^2]).
struct SecondaryFitView {
  const SecondaryFitChannel* channels = nullptr;
  const SecondaryFitEntry* entries = nullptr;
  const Species* species = nullptr;
  const GSFMixture<BetheHeitlerLoss::kMixture>* mixtures = nullptr;
  const std::int32_t* groupPoints = nullptr;
  const MeasuredPoint* points = nullptr;
  const TrackingSurface* rowPlanes = nullptr;
  const Vec2D* rowPositions = nullptr;
  const Vec3D* rowCovariance = nullptr;
  Propagator propagator;
};

/// One candidate to fit (see the file's comment): the groups [from, to) it
/// may point at; its root's own rows [firstRow, firstRow + rows) of the
/// view's, the outermost first.
struct SecondaryFitInput {
  FixedVector<std::uint32_t, decay_fit_detail::kMaxConstrainedDaughters> entries; ///< per leaf of its channel's tree
  FixedVector<Vec3D, decay_fit_detail::kMaxConstrainedVertices> start;            ///< one per vertex of its tree
  std::uint32_t channel = 0U;
  std::uint32_t from = 0U;
  std::uint32_t to = 0U;
  std::uint32_t firstRow = 0U;
  std::uint32_t rows = 0U;
};

/// The candidates' own rows a fit reads (the view's `rowPlanes`,
/// `rowPositions`, `rowCovariance`), in the caller's memory.
struct SecondaryFitRows {
  std::span<const TrackingSurface> planes;
  std::span<const Vec2D> positions;
  std::span<const Vec3D> covariance;
};

/// \a view reading \a rows' rows.
[[nodiscard]] inline SecondaryFitView withRows(SecondaryFitView view, const SecondaryFitRows& rows)
{
  view.rowPlanes = rows.planes.data();
  view.rowPositions = rows.positions.data();
  view.rowCovariance = rows.covariance.data();
  return view;
}

/// A fitted candidate: its fit and observables, its flight from the chosen
/// group's point; the group (kNoSecondaryGroup without one); its leaves whose
/// first measurement lies behind their vertex; a charged root's helix
/// against the chosen group's point (`helixPointing`; not found for a
/// neutral one).
struct SecondaryFitOutput {
  DecayCandidateResult result;
  std::uint32_t chosen = kNoSecondaryGroup;
  std::int32_t ahead = 0;
  HelixPointing pointing;
};

static_assert(std::is_trivially_copyable_v<SecondaryFitChannel> && std::is_trivially_copyable_v<SecondaryFitEntry> && std::is_trivially_copyable_v<SecondaryFitInput> && std::is_trivially_copyable_v<SecondaryFitOutput>, "a device takes them as bytes");

namespace secondary_fit_detail
{

/// Entry \a e of \a view as the fit's daughter: its state and plane, the
/// field with its species' mass and |q|, an electron's mixture.
[[nodiscard]] GPUhdi() DecayDaughter daughterOf(const SecondaryFitView& view, std::uint32_t e)
{
  const auto& entry = view.entries[e];
  auto propagator = view.propagator;
  propagator.setSpecies(view.species[entry.species]);
  DecayDaughter daughter{.innermost = entry.state, .surface = entry.plane, .propagator = propagator, .mass = static_cast<double>(propagator.massGeV)};
  if (entry.mixture >= 0) {
    daughter.mixture = view.mixtures[entry.mixture];
  }
  return daughter;
}

/// \a input's root's own rows as the fit's tracked mother, flying with its
/// channel's mother's mass; none (an empty span) without rows.
[[nodiscard]] GPUhdi() std::span<const DecayMother> motherOf(const SecondaryFitView& view, const SecondaryFitInput& input, DecayMother& mother)
{
  if (input.rows == 0U) {
    return {};
  }
  mother.vertex = 0;
  mother.planes = {view.rowPlanes + input.firstRow, input.rows};
  mother.positions = {view.rowPositions + input.firstRow, input.rows};
  mother.covariance = {view.rowCovariance + input.firstRow, input.rows};
  mother.propagator = view.propagator;
  mother.propagator.massGeV = static_cast<Scalar>(view.channels[input.channel].massGeV);
  return {&mother, 1U};
}

/// \a input's daughters into \a daughters; how many: at most as many as it
/// holds (`fitSecondary` refuses an input with more).
GPUhdi() std::uint32_t daughtersOf(const SecondaryFitView& view, const SecondaryFitInput& input, std::span<DecayDaughter> daughters)
{
  const auto n = o2::gpu::CAMath::Min(input.entries.size(), static_cast<std::uint32_t>(daughters.size()));
  for (std::uint32_t i = 0; i < n; ++i) {
    daughters[i] = daughterOf(view, input.entries[i]);
  }
  return n;
}

} // namespace secondary_fit_detail

/// A fit's root as a particle at its decay vertex (`rootState`): its charge,
/// its leaves' summed, and its state -- x, y, z, phi, theta, q/p (its
/// momentum the leaves' summed) -- with that state's covariance from the
/// fit's (packed: `covIndex`).
/// In double: the position is a global coordinate of centimetres whose
/// pointing residual is microns, and the covariance spans the vertex's
/// microns to the momentum's percent, beyond a float's digits after the
/// products of the fit's covariance it is made of.
struct RootState {
  double charge = 0.;
  std::array<double, 6> state{};
  std::array<double, 21> covariance{};
};

/// \a fit's (converged, of \a Shape) root state (`RootState`): the root
/// vertex, the leaves' momenta summed at their vertices -- each composite's
/// carried along its line to its parent's -- their charges summed, the
/// covariance through the dual numbers' Jacobian of the fit's parameters.
template <DecayShape Shape>
[[nodiscard]] GPUhdi() RootState rootState(const DecayVertexFitResult& fit)
{
  constexpr auto kInputs = Shape.parameters();
  using DS = dual::Dual<kInputs, double, double>;
  RootState out;
  const auto vertices = fit.vertices.size();
  const auto n = fit.momenta.size();
  const std::uint32_t core = (3 * vertices) + (3 * n);
  const auto vertex = decay_fit_detail::vertexOfInputs<kInputs, double>(fit.vertex, 0);
  decay_fit_detail::MomentumSum<DS> sum;
  for (std::uint32_t i = 0; i < n; ++i) {
    const auto& q = fit.momenta[i];
    sum.add(decay_fit_detail::momentumOfInputs<kInputs, double>(q[0], q[1], q[2], (3 * vertices) + (3 * i), fit.charges[i]).vector);
    out.charge += fit.charges[i];
  }
  const auto direction = decay_fit_detail::directionOfMomentum(sum.vector);
  const std::array<DS, 6> s{vertex[0], vertex[1], vertex[2], direction.phi, direction.theta, DS{out.charge} / direction.p};
  for (std::uint32_t a = 0; a < 6; ++a) {
    out.state[a] = s[a].v;
    for (std::uint32_t b = 0; b <= a; ++b) {
      out.covariance[covIndex(a, b)] = decay_fit_detail::quadraticForm(s[a].d, s[b].d, core, [&](std::uint32_t u, std::uint32_t v) { return fit.covarianceAt(u, v); });
    }
  }
  return out;
}

/// The state a charged mother points back from: \a root, its state at the
/// decay (`rootState`), or for a tracked one its innermost row's
/// (`DecayVertexFitResult::innermost`): its way from its vertex there is in
/// its fit, the way on to the point the pointing's.
[[nodiscard]] GPUhdi() RootState pointingState(const DecayVertexFitResult& fit, const RootState& root)
{
  auto from = root;
  if (fit.innermost) {
    from.state = fit.innermostState;
    from.covariance = fit.innermostCovariance;
  }
  return from;
}

/// A charged mother's flight from \a point, its mass \a mass: along its helix
/// from the decay vertex -- the path, the decay time's from it, the pointing
/// of the helix's chord. \a root is its state there (`rootState`), \a pointed
/// its pointing at \a point (`helixPointing`, from `pointingState`).
template <DecayShape Shape = kLargestDecayShape, typename Material>
[[nodiscard]] GPUhdi() DecayFlight helixFlight(const DecayVertexFitResult& fit, const RootState& root, const HelixPointing& pointed, const MeasuredPoint& point, double mass, double fieldScale, const Material& material)
{
  const auto whole = fit.innermost ? helixPointing(root.state, root.covariance, root.charge, mass, point, fieldScale, material) : pointed;
  auto flight = fitFlight<Shape>(fit, point, mass);
  flight.length = whole.length;
  flight.sLength = whole.sLength;
  flight.ct = whole.ct;
  flight.sCt = whole.sCt;
  flight.cosPointing = whole.cosPointing;
  return flight;
}

/// The workspace [bytes] \a input's fit takes under \a Variant, its
/// channel's tree of \a Shape.
template <DetectorLayout Det, DecayFitVariant Variant, DecayShape Shape, typename Material>
[[nodiscard]] GPUd() std::size_t secondaryFitWorkspace(const SecondaryFitView& view, const SecondaryFitInput& input, const Material& material)
{
  std::array<DecayDaughter, Shape.daughters> daughters{};
  const auto n = secondary_fit_detail::daughtersOf(view, input, daughters);
  const auto& channel = view.channels[input.channel];
  DecayMother mother;
  const auto mothers = secondary_fit_detail::motherOf(view, input, mother);
  DecayVertexFitter<Det, Variant, Material, Shape> fitter({daughters.data(), n}, material, channel.constraints, channel.tree.topology, mothers);
  return fitter.workspace();
}

/// \a input fitted under \a Variant into \a out (see the file's comment), its
/// channel's tree of \a Shape, in \a workspace (`secondaryFitWorkspace`
/// bytes).
template <DetectorLayout Det, DecayFitVariant Variant, DecayShape Shape, typename Material>
GPUd() void fitSecondary(const SecondaryFitView& view, const SecondaryFitInput& input, const Material& material, std::span<std::byte> workspace, SecondaryFitOutput& out)
{
  out = {};
  auto& result = out.result;
  std::array<DecayDaughter, Shape.daughters> daughters{};
  const auto n = secondary_fit_detail::daughtersOf(view, input, daughters);
  const auto& channel = view.channels[input.channel];
  const auto& tree = channel.tree;
  // A leaf whose refit under its species turned its charge against the
  // hypothesis's (the track's charge chose its role): no fit.
  result.fit.status = n == input.entries.size() ? tree.status : VertexFitStatus::kInvalidInput;
  for (std::uint32_t i = 0; i < n && result.fit.status == VertexFitStatus::kOk; ++i) {
    if ((view.entries[input.entries[i]].state.qOverP() > 0.F ? 1 : -1) != tree.charges[i]) {
      result.fit.status = VertexFitStatus::kInvalidInput;
    }
  }
  if (result.fit.status == VertexFitStatus::kOk) {
    DecayMother mother;
    const auto mothers = secondary_fit_detail::motherOf(view, input, mother);
    DecayVertexFitter<Det, Variant, Material, Shape> fitter({daughters.data(), n}, material, channel.constraints, tree.topology, mothers);
    fitter.fit({input.start.data(), input.start.size()}, workspace, result.fit);
  }
  const bool converged = result.fit.status == VertexFitStatus::kOk;
  if (converged) {
    candidateObservables<Shape>({daughters.data(), n}, tree, result);
    out.ahead = leavesAhead({daughters.data(), n}, tree.topology, result.fit);
  }
  // A charged mother (its leaves' charges summed) is pointed along its
  // helix.
  const auto root = converged ? rootState<Shape>(result.fit) : RootState{};
  const bool charged = converged && !exactlyEqual(root.charge, 0.);
  const auto from = charged ? pointingState(result.fit, root) : root;
  // The point: of the groups [from, to), the one the flight points at best
  // -- a neutral mother's line by the cosine of its pointing, a charged
  // one's helix by its crossing's chi2 against the point (`helixPointing`);
  // unfitted, the first with a point.
  DecayFlight flight;
  HelixPointing helix;
  const auto fieldScale = view.propagator.fieldScale<double>(); // double: `helixPointing`'s helix, as the fit's
  for (auto g = input.from; g < input.to; ++g) {
    const auto point = view.groupPoints[g];
    if (point < 0) {
      continue;
    }
    if (!converged) {
      out.chosen = g;
      break;
    }
    if (charged) {
      const auto pointed = helixPointing(from.state, from.covariance, from.charge, channel.massGeV, view.points[point], fieldScale, material);
      if (pointed.found && (out.chosen == kNoSecondaryGroup || pointed.chi2 < helix.chi2)) {
        out.chosen = g;
        helix = pointed;
      }
      continue;
    }
    const auto pointed = fitFlight<Shape>(result.fit, view.points[point], channel.massGeV);
    if (out.chosen == kNoSecondaryGroup || pointed.cosPointing > flight.cosPointing) {
      out.chosen = g;
      flight = pointed;
    }
  }
  if (converged && out.chosen != kNoSecondaryGroup) {
    if (charged) {
      flight = helixFlight<Shape>(result.fit, root, helix, view.points[view.groupPoints[out.chosen]], channel.massGeV, fieldScale, material);
      out.pointing = helix;
    }
    result.flight = flight;
    result.hasPoint = true;
  }
}

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_SECONDARYVERTEXFIT_H_

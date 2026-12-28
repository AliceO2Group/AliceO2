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

/// \file DecayCandidateFit.h
/// \brief Decay hypotheses and the candidates a finder makes of them,
///        fitted by index into the daughter table.
///
/// A *hypothesis* is one decay written once per run: its daughters' species
/// and charge signs (its track slots), its composites (other hypotheses, of
/// tracks only: a cascade's Lambda), the fit variant, the mother's mass and
/// whether the fit holds it and the composites' masses. K0S -> pi+ pi-,
/// Lambda -> p pi-, anti-Lambda -> anti-p pi+ are three hypotheses. A
/// *candidate* is one species assignment of one combination of tracks: a
/// hypothesis, one daughter-table entry per slot (the track under the slot's
/// species), the vertices' start (the finder's: the helices' closest
/// approaches, `startDecayCandidate`, or its own) and, optionally, a
/// reference point (a primary vertex) for the observables. A candidate is
/// one fit: a pair under three hypotheses is three fits, as each species
/// carries its own scattering and loss to the vertex.
///
/// The fit (DecayVertexFit.h) of each candidate gives its result and the
/// observables a finder selects on (DecayObservables.h): the daughters'
/// invariant mass and its sigma, with a point the mother's flight from it in
/// sigma (the point's covariance added) and the cosine of its pointing, a
/// charged mother's along its helix.
/// Candidates are checked before anything is fitted: a slot whose entry is
/// of another species or charge, a track taken twice, or a start of another
/// count is refused with its status.

#ifndef GTRK_VERTEXING_DECAYCANDIDATEFIT_H_
#define GTRK_VERTEXING_DECAYCANDIDATEFIT_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/FixedVector.h"
#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Vertexing/DaughterTable.h"
#include "GenericTracking/Vertexing/DecayObservables.h"
#include "GenericTracking/Vertexing/DecayVertexFit.h"
#include "GenericTracking/Vertexing/SecondaryVertexFit.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace o2::gtrk
{

/// One decay hypothesis (see the file's comment).
struct DecayHypothesis {
  FixedVector<Species, decay_fit_detail::kMaxConstrainedDaughters> species;     ///< per own track slot
  FixedVector<std::int8_t, decay_fit_detail::kMaxConstrainedDaughters> charges; ///< per own track slot, +1 or -1
  /// Its composites' hypotheses, each of tracks only (a cascade's Lambda).
  FixedVector<std::uint16_t, decay_fit_detail::kMaxConstrainedVertices - 1> composites;
  double massGeV = 0.;         ///< the mother's
  bool massConstraint = false; ///< the fit holds it
  bool holdComposites = false; ///< the fit holds the composites' masses
  /// Pairs of its own track slots the fit holds parallel at its vertex
  /// (`DecayConstraints::collinearPairs`).
  FixedVector<std::array<std::int32_t, 2>, decay_fit_detail::kMaxCollinearPairs> collinear;
  DecayFitVariant variant = DecayFitVariant::kFull;
};

/// \a hypotheses' \a index expanded (`ExpandedHypothesis`).
[[nodiscard]] inline ExpandedHypothesis expandHypothesis(std::span<const DecayHypothesis> hypotheses, std::uint32_t index)
{
  ExpandedHypothesis out;
  if (index >= hypotheses.size()) {
    out.status = VertexFitStatus::kInvalidInput;
    return out;
  }
  const auto& hypothesis = hypotheses[index];
  std::uint32_t leaves = hypothesis.species.size();
  for (const auto c : hypothesis.composites) {
    if (c >= hypotheses.size() || !hypotheses[c].composites.empty()) {
      out.status = VertexFitStatus::kInvalidInput;
      return out;
    }
    leaves += hypotheses[c].species.size();
  }
  if (leaves > static_cast<std::uint32_t>(decay_fit_detail::kMaxConstrainedDaughters) || hypothesis.charges.size() != hypothesis.species.size()) {
    out.status = leaves > static_cast<std::uint32_t>(decay_fit_detail::kMaxConstrainedDaughters) ? VertexFitStatus::kTooLarge : VertexFitStatus::kInvalidInput;
    return out;
  }
  out.topology.massGeV.push_back(hypothesis.massGeV);
  if (!hypothesis.composites.empty()) {
    out.topology.parent.push_back(-1);
  }
  for (std::uint32_t c = 0; c < hypothesis.composites.size(); ++c) {
    const auto& composite = hypotheses[hypothesis.composites[c]];
    if (composite.charges.size() != composite.species.size()) {
      out.status = VertexFitStatus::kInvalidInput;
      return out;
    }
    out.topology.parent.push_back(0);
    out.topology.massGeV.push_back(composite.massGeV);
    out.compositeMasses.push_back(composite.massGeV);
    for (std::uint32_t s = 0; s < composite.species.size(); ++s) {
      out.compositeLeaves[c].push_back(static_cast<std::int32_t>(out.species.size()));
      out.species.push_back(composite.species[s]);
      out.charges.push_back(composite.charges[s]);
      out.topology.vertexOf.push_back(static_cast<std::int32_t>(c) + 1);
    }
  }
  for (std::uint32_t s = 0; s < hypothesis.species.size(); ++s) {
    out.species.push_back(hypothesis.species[s]);
    out.charges.push_back(hypothesis.charges[s]);
    if (!hypothesis.composites.empty()) {
      out.topology.vertexOf.push_back(0);
    }
  }
  return out;
}

/// One candidate (see the file's comment).
struct DecayCandidate {
  std::uint16_t hypothesis = 0U;
  std::int32_t point = -1; ///< its reference point, -1 for none
  /// Per leaf of its expanded hypothesis (`expandHypothesis`), into the
  /// daughter table.
  FixedVector<std::uint32_t, decay_fit_detail::kMaxConstrainedDaughters> entries;
  FixedVector<Vec3D, decay_fit_detail::kMaxConstrainedVertices> start; ///< one per vertex of its tree
};

namespace decay_fit_detail
{

/// Whether \a candidate fits its expanded hypothesis \a tree and \a table:
/// one entry per leaf of the leaf's species and charge sign, no track twice,
/// no more starts than vertices (kInvalidInput otherwise), every entry's
/// refit succeeded (kRefitFailed otherwise), a start per vertex (kNoStart
/// otherwise).
template <DetectorLayout Det>
[[nodiscard]] VertexFitStatus checkCandidate(const DecayCandidate& candidate, const ExpandedHypothesis& tree, const DaughterTable<Det>& table, std::uint32_t points)
{
  if (tree.status != VertexFitStatus::kOk) {
    return tree.status;
  }
  const auto vertices = tree.topology.vertices();
  if ((candidate.point >= 0 && std::cmp_greater_equal(candidate.point, points)) || candidate.entries.size() != tree.species.size() || candidate.start.size() > vertices) {
    return VertexFitStatus::kInvalidInput;
  }
  const auto view = table.view();
  for (std::uint32_t i = 0; i < candidate.entries.size(); ++i) {
    const auto e = candidate.entries[i];
    if (e >= table.size() || table.species()[view.species[e]] != tree.species[i]) {
      return VertexFitStatus::kInvalidInput;
    }
    if (view.status[e] != PropagationStatus::kOk) {
      return VertexFitStatus::kRefitFailed;
    }
    if ((view.state[e].qOverP() > 0.F ? 1 : -1) != tree.charges[i]) {
      return VertexFitStatus::kInvalidInput;
    }
    for (std::uint32_t j = 0; j < i; ++j) {
      if (view.track[candidate.entries[j]] == view.track[e]) {
        return VertexFitStatus::kInvalidInput;
      }
    }
  }
  return candidate.start.size() < vertices ? VertexFitStatus::kNoStart : VertexFitStatus::kOk;
}

} // namespace decay_fit_detail

/// Where a candidate's daughters come from: the daughter table's entries of
/// the timeframe's committed tracks, and the run's field.
template <DetectorLayout Det>
struct DaughterSource {
  const DaughterTable<Det>* table = nullptr;
  std::span<const std::uint32_t> trackOffsets;                           ///< track t's references are [trackOffsets[t], trackOffsets[t + 1])
  std::span<const typename TrackStore<Det>::ReferenceRecord> references; ///< the tracks' rows in path order (`TrackStore::flatten`)
  /// Per track its time box: where a decay's own rows are searched (MotherSearch.h)
  std::span<const TimeEstPS> trackTimes{}; // NOLINT(readability-redundant-member-init): GCC's -Wmissing-field-initializers wants it
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;

  /// Track \a track's innermost measurement's plane: where its entries'
  /// states are.
  [[nodiscard]] TrackingSurface innermostPlane(std::uint32_t track) const { return geometry->planeOf(measurementAt(frame->measurements(), references[trackOffsets[track]].row)); }
};

/// Daughter-table entry \a e of \a source as the fit takes it: its state,
/// its plane, the field with its species' mass and |q|, an electron's mixture.
template <DetectorLayout Det>
[[nodiscard]] DecayDaughter daughterOf(const DaughterSource<Det>& source, std::uint32_t e)
{
  const auto view = source.table->view();
  auto propagator = source.propagator;
  propagator.setSpecies(source.table->species()[view.species[e]]);
  DecayDaughter daughter{.innermost = view.state[e], .surface = source.innermostPlane(view.track[e]), .propagator = propagator, .mass = propagator.massGeV};
  if (view.mixture[e] >= 0) {
    daughter.mixture = source.table->mixture(static_cast<std::uint32_t>(view.mixture[e]));
  }
  return daughter;
}

/// The daughters of \a candidate (its leaves, checked: `checkCandidate`) as
/// the fit takes them (`daughterOf`).
template <DetectorLayout Det>
[[nodiscard]] FixedVector<DecayDaughter, decay_fit_detail::kMaxConstrainedDaughters> candidateDaughters(const DecayCandidate& candidate, const DaughterSource<Det>& source)
{
  FixedVector<DecayDaughter, decay_fit_detail::kMaxConstrainedDaughters> daughters;
  for (const auto e : candidate.entries) {
    daughters.push_back(daughterOf(source, e));
  }
  return daughters;
}

/// The constraints \a hypothesis holds, \a tree its expansion: the
/// mother's mass and the composites', as it asks, and its collinear own
/// tracks, their slots as the tree's daughters (after the composites'
/// leaves).
[[nodiscard]] inline DecayConstraints candidateConstraints(const DecayHypothesis& hypothesis, const ExpandedHypothesis& tree)
{
  DecayConstraints constraints;
  if (hypothesis.massConstraint) {
    constraints.mass = true;
    constraints.massGeV = hypothesis.massGeV;
  }
  if (hypothesis.holdComposites) {
    for (const double m : tree.compositeMasses) {
      constraints.compositeMasses.push_back(m);
    }
  }
  const auto own = static_cast<std::int32_t>(tree.species.size()) - static_cast<std::int32_t>(hypothesis.species.size());
  for (const auto& pair : hypothesis.collinear) {
    constraints.collinearPairs.push_back({own + pair[0], own + pair[1]});
  }
  return constraints;
}

/// \a candidate's start where it has none: its daughters'
/// (`candidateDaughters`) start under its hypothesis (`decayFitStart`), one
/// per vertex, if it passes `checkCandidate` with \a points reference
/// points. Its check's status: kOk with a start, kNoStart without one.
template <DetectorLayout Det>
[[nodiscard]] VertexFitStatus startDecayCandidate(DecayCandidate& candidate, std::span<const DecayHypothesis> hypotheses, const DaughterSource<Det>& source, std::uint32_t points)
{
  const auto tree = expandHypothesis(hypotheses, candidate.hypothesis);
  const auto status = decay_fit_detail::checkCandidate(candidate, tree, *source.table, points);
  if (status != VertexFitStatus::kNoStart || !candidate.start.empty()) {
    return status;
  }
  const auto daughters = candidateDaughters(candidate, source);
  std::array<Vec3D, decay_fit_detail::kMaxConstrainedVertices> start{};
  if (!decayFitStart<Det>(std::span<const DecayDaughter>{daughters.data(), daughters.size()}, candidateConstraints(hypotheses[candidate.hypothesis], tree), tree.topology, {}, start)) {
    return VertexFitStatus::kNoStart;
  }
  for (std::uint32_t w = 0; w < tree.topology.vertices(); ++w) {
    candidate.start.push_back(start[w]);
  }
  return VertexFitStatus::kOk;
}

/// \a candidate fitted into \a out with its observables, with
/// \a hypotheses, \a source's entries, \a points its reference points,
/// \a material between each daughter's innermost measurement and its vertex;
/// the fit's workspace from \a workspace; \a mothers its charged particles'
/// own rows, if they left any (`DecayMother`: a tracked Xi); a charged
/// mother's flight is its helix's (`helixFlight`), none where that misses the
/// point's plane; with
/// \a production, the mother made there (`DecayConstraints::production`: a
/// measurement of its helix, with its scattering on the way and the point's
/// own covariance).
template <DetectorLayout Det, typename Material>
void fitDecayCandidate(const DecayCandidate& candidate, std::span<const DecayHypothesis> hypotheses, const DaughterSource<Det>& source, const Material& material, std::span<const MeasuredPoint> points, WorkspaceBuffer& workspace, DecayCandidateResult& out, std::span<const DecayMother> mothers = {}, const MeasuredPoint* production = nullptr)
{
  out = {};
  const auto tree = expandHypothesis(hypotheses, candidate.hypothesis);
  if (const auto status = decay_fit_detail::checkCandidate(candidate, tree, *source.table, static_cast<std::uint32_t>(points.size())); status != VertexFitStatus::kOk) {
    out.fit.status = status;
    return;
  }
  const auto& hypothesis = hypotheses[candidate.hypothesis];
  const auto daughters = candidateDaughters(candidate, source);
  const std::span<const DecayDaughter> span{daughters.data(), daughters.size()};
  auto constraints = candidateConstraints(hypothesis, tree);
  if (production != nullptr) {
    constraints.production = true;
    constraints.point = production->position;
    constraints.pointCovariance = production->covariance;
  }
  withDecayFitVariant(hypothesis.variant, [&](auto variant) {
    DecayVertexFitter<Det, decltype(variant)::value, Material> fitter(span, material, constraints, tree.topology, mothers);
    fitter.fit({candidate.start.data(), candidate.start.size()}, workspace.take(fitter.workspace()), out.fit);
  });
  if (out.fit.status != VertexFitStatus::kOk) {
    return;
  }
  std::array<double, decay_fit_detail::kMaxConstrainedDaughters> masses{};
  for (std::uint32_t i = 0; i < daughters.size(); ++i) {
    masses[i] = daughters[i].mass;
  }
  const std::span<const double> massSpan{masses.data(), daughters.size()};
  const std::span<const Vec3D> momenta{out.fit.momenta.data(), out.fit.momenta.size()};
  const std::span<const double> charges{out.fit.charges.data(), out.fit.charges.size()};
  const auto vertices = out.fit.vertices.size();
  const auto at = [&](std::uint32_t a, std::uint32_t b) { return out.fit.covarianceAt(a, b); };
  out.kinematics = fitKinematics(out.fit, massSpan);
  if (candidate.point >= 0) {
    const auto& point = points[static_cast<std::uint32_t>(candidate.point)];
    const auto root = rootState<kLargestDecayShape>(out.fit);
    if (exactlyEqual(root.charge, 0.)) {
      out.flight = fitFlight(out.fit, point, hypothesis.massGeV);
      out.hasPoint = true;
    } else {
      const auto from = pointingState(out.fit, root);
      const auto fieldScale = source.propagator.template fieldScale<double>(); // double: `helixPointing`'s helix, as the fit's
      const auto pointed = helixPointing(from.state, from.covariance, from.charge, hypothesis.massGeV, point, fieldScale, material);
      if (pointed.found) {
        out.flight = helixFlight(out.fit, root, pointed, point, hypothesis.massGeV, fieldScale, material);
        out.hasPoint = true;
      }
    }
  }
  const std::span<const Vec3D> fitted{out.fit.vertices.data(), out.fit.vertices.size()};
  for (std::uint32_t k = 0; k < tree.compositeMasses.size(); ++k) {
    const std::span<const std::int32_t> leaves{tree.compositeLeaves[k].data(), tree.compositeLeaves[k].size()};
    out.composites.push_back(subsetKinematics(momenta, massSpan, charges, leaves, vertices, at));
    out.compositeFlights.push_back(compositeFlight(fitted, k + 1, static_cast<std::uint32_t>(tree.topology.parent[k + 1]), momenta, charges, leaves, tree.compositeMasses[k], at));
  }
}

/// \a hypotheses' \a index as a secondary vertexing fit takes it
/// (SecondaryVertexFit.h): its tree, its constraints, its mother's mass.
[[nodiscard]] inline SecondaryFitChannel secondaryFitChannel(std::span<const DecayHypothesis> hypotheses, std::uint32_t index)
{
  const auto tree = expandHypothesis(hypotheses, index);
  return {.tree = tree, .constraints = candidateConstraints(hypotheses[index], tree), .massGeV = hypotheses[index].massGeV};
}

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_DECAYCANDIDATEFIT_H_

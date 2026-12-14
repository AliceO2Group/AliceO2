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

/// \file SecondaryVertexing.h
/// \brief The secondary vertexing of a timeframe (`runSecondaryVertexing`):
///        the decays of a table of channels (`SecondaryVertexChannel`) among
///        the tracker's published tracks, on the primary vertexer's
///        association.
///
/// The tracks are the tracking device's products, by their published index
/// throughout. They go in *groups*, one per primary vertex in nominal
/// bunch-crossing order (`secondaryVertexGroups`), each track in the
/// vertices its association box holds (PrimaryVertexing.h's
/// `associatePrimaryVertices`): consecutive groups, so two tracks share a
/// vertex exactly where their ranges overlap, and a candidate is formed once,
/// in the first group its tracks share. A vertex's contributors are in no
/// group: they are its primaries.
///
/// Each grouped track is refitted under every species the channels' tracks
/// take (`fillSecondaryVertexDaughters`, DaughterTable.h). The channels are of
/// two topologies. A *pair* candidate is an opposite-charge pair of a group
/// under a pair channel; a *cascade* candidate a composite -- a fitted pair
/// another channel takes (`compositeCut`) -- with one more track of the
/// charge that channel wants, sharing a group with the composite's legs.
/// Before its fit, from the legs at its start, a candidate must pass its
/// channel's cuts (`pairCut`, `cascadeCut`); a passing one is fitted
/// (DecayCandidateFit.h, a composite's mass held where its channel says so)
/// and pointed at the vertex of the groups its tracks share that its flight
/// points at best. Which decays are looked for is the channel table's alone
/// (`secondaryVertexChannels`).
///
/// A converged cascade's charged mother may have crossed layers before it
/// decayed (a Xi or Omega a few centimetres out): its own rows are searched
/// from its fit (MotherSearch.h, the gate `motherNSigma`), in its three
/// tracks' time boxes, never one of their rows. With rows the cascade is
/// fitted again with them as its mother's measurements; where that fit
/// converges it replaces the one without (*tracked*), and it points back
/// from its innermost row (SecondaryVertexFit.h, `helixPointing`).
///
/// What is made of each candidate is the caller's: `runSecondaryVertexing`
/// hands every one to its sink (`SecondaryVertexSink`) from the thread that
/// made it. The work goes in slices of one track's partners in one group,
/// each cut and fitted on one thread in a fixed order, and the sink hands on
/// what each slice kept in slice order (`kSecondaryVertexSlice`): the result
/// is the same on any number of threads, and what is held at once is
/// bounded by the slices in flight.

#ifndef GTRK_VERTEXING_SECONDARYVERTEXING_H_
#define GTRK_VERTEXING_SECONDARYVERTEXING_H_

#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/HypothesisRefit.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Vertexing/DaughterTable.h"
#include "GenericTracking/Vertexing/DecayCandidateFit.h"
#include "GenericTracking/Vertexing/MotherSearch.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"
#include "GenericTracking/Vertexing/PrimaryVertexing.h"
#include "GenericTracking/Vertexing/SecondaryVertexFit.h"
#include "GenericTracking/Vertexing/SecondaryVertexSettings.h"

#include "CommonConstants/PhysicsConstants.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk
{

/// A decay the secondary vertexing looks for, its channel: the decay
/// (`hypothesis`: its own tracks' species and charge signs, the channels it
/// takes as composites, the mother's mass, whether the fit holds the
/// composites' masses), the mother's PDG code (what a study matches it to)
/// and its cuts before the fit, from the legs at the candidate's start --
/// its mass within `preMassWindowGeV` of the mother's (a composite at its
/// own channel's mass), the Armenteros qT of its own last track at most the
/// decay's momentum in its rest frame plus `preQTMarginGeV`, and for a pair
/// the legs' z gap across them at most `preMaxGapZCM`.
///
/// The passes know three topologies: a pair -- two own tracks of opposite
/// charge, no composite --, a cascade -- one composite and one own track --
/// and a three-body decay -- three own tracks at one vertex, its first two
/// of opposite charge (its seed). A pair's channel is taken as a composite
/// where another channel lists it, if it passes `compositeCut`. A three-body
/// decay's seed is no composite: never fitted, a pair of tracks at their
/// start that its channels' seed cuts take (`seedCut`), and the three are
/// fitted together. Its cuts: the seed's mass at most the mother's less the
/// third's mass plus `preSeedMassMarginGeV`, its qT at most the seed's rest
/// frame momentum at that mass plus `preQTMarginGeV`, its z gap; the third's
/// qT at most its rest frame momentum with the seed at its threshold plus
/// `preQTMarginGeV`; the three's mass at most `preMassWindowGeV` above the
/// mother's.
struct SecondaryVertexChannel {
  DecayHypothesis hypothesis;
  std::int32_t pdg = 0;
  Scalar preMassWindowGeV = 0.F;
  Scalar preQTMarginGeV = 0.F;
  Scalar preMaxGapZCM = std::numeric_limits<Scalar>::infinity();
  Scalar preSeedMassMarginGeV = 0.F; ///< a three-body decay's

  [[nodiscard]] bool pair() const { return hypothesis.composites.empty() && hypothesis.species.size() == 2U; }
  [[nodiscard]] bool cascade() const { return hypothesis.composites.size() == 1U && hypothesis.species.size() == 1U; }
  [[nodiscard]] bool threeBody() const { return hypothesis.composites.empty() && hypothesis.species.size() == 3U && hypothesis.charges[0] > 0 && hypothesis.charges[1] < 0; }
};

/// The channels of the reconstruction under \a settings, their order their
/// index: the V0s -- K0S -> pi+ pi-, Lambda -> p pi-, anti-Lambda ->
/// anti-p pi+ --, the cascades -- Xi- -> Lambda pi-, Xi+ -> anti-Lambda
/// pi+, Omega- -> Lambda K-, Omega+ -> anti-Lambda K+ -- with the Lambda's
/// mass held in their fit, the photon's conversion in the material into
/// e+ e-, a pair of a massless mother whose two tracks the fit holds
/// parallel at their vertex, and the hypernuclei's three-body decays --
/// H3L -> d p pi-, H4L -> t p pi-, He4L -> He3 p pi-, He5L -> He4 p pi-,
/// He5L -> He3 d pi- -- and their antiparticles', and the hypernuclei's
/// two-body decays H3L -> He3 pi-, H4L -> He4 pi- and their antiparticles'.
[[nodiscard]] inline std::vector<SecondaryVertexChannel> secondaryVertexChannels(const SecondaryVertexSettings& settings)
{
  using namespace o2::constants::physics;
  // A pair channel; \a collinear: its two tracks held parallel at their vertex.
  const auto pair = [&](Species positive, Species negative, double massGeV, std::int32_t pdg, Scalar window, bool collinear = false) {
    SecondaryVertexChannel channel{.hypothesis = {}, .pdg = pdg, .preMassWindowGeV = window, .preQTMarginGeV = settings.preQTMarginGeV, .preMaxGapZCM = settings.preMaxGapZCM};
    channel.hypothesis.species.push_back(positive);
    channel.hypothesis.charges.push_back(1);
    channel.hypothesis.species.push_back(negative);
    channel.hypothesis.charges.push_back(-1);
    channel.hypothesis.massGeV = massGeV;
    if (collinear) {
      channel.hypothesis.collinear.push_back({0, 1});
    }
    return channel;
  };
  const auto cascade = [&](std::uint16_t composite, Species bachelor, std::int8_t charge, double massGeV, std::int32_t pdg) {
    SecondaryVertexChannel channel{.hypothesis = {}, .pdg = pdg, .preMassWindowGeV = settings.preCascadeMassWindowGeV, .preQTMarginGeV = settings.preCascadeQTMarginGeV};
    channel.hypothesis.composites.push_back(composite);
    channel.hypothesis.species.push_back(bachelor);
    channel.hypothesis.charges.push_back(charge);
    channel.hypothesis.massGeV = massGeV;
    channel.hypothesis.holdComposites = true;
    return channel;
  };
  // A three-body channel: its seed, a positive and a negative track, then
  // its third track of charge sign \a charge.
  const auto threeBody = [&](Species positive, Species negative, Species third, std::int8_t charge, double massGeV, std::int32_t pdg) {
    SecondaryVertexChannel channel{.hypothesis = {}, .pdg = pdg, .preMassWindowGeV = settings.preThreeBodyMassWindowGeV, .preQTMarginGeV = settings.preQTMarginGeV, .preMaxGapZCM = settings.preMaxGapZCM, .preSeedMassMarginGeV = settings.preSeedMassMarginGeV};
    channel.hypothesis.species.push_back(positive);
    channel.hypothesis.charges.push_back(1);
    channel.hypothesis.species.push_back(negative);
    channel.hypothesis.charges.push_back(-1);
    channel.hypothesis.species.push_back(third);
    channel.hypothesis.charges.push_back(charge);
    channel.hypothesis.massGeV = massGeV;
    return channel;
  };
  return {pair(Species::kPion, Species::kPion, MassK0Short, 310, settings.preMassWindowK0SGeV),
          pair(Species::kProton, Species::kPion, MassLambda, 3122, settings.preMassWindowLambdaGeV),
          pair(Species::kPion, Species::kProton, MassLambda, -3122, settings.preMassWindowLambdaGeV),
          cascade(1U, Species::kPion, -1, MassXiMinus, 3312),
          cascade(2U, Species::kPion, 1, MassXiMinus, -3312),
          cascade(1U, Species::kKaon, -1, MassOmegaMinus, 3334),
          cascade(2U, Species::kKaon, 1, MassOmegaMinus, -3334),
          pair(Species::kElectron, Species::kElectron, 0., 22, settings.preMassWindowPhotonGeV, true),
          threeBody(Species::kProton, Species::kPion, Species::kDeuteron, 1, MassHyperTriton, 1010010030),
          threeBody(Species::kPion, Species::kProton, Species::kDeuteron, -1, MassHyperTriton, -1010010030),
          threeBody(Species::kProton, Species::kPion, Species::kTriton, 1, MassHyperHydrogen4, 1010010040),
          threeBody(Species::kPion, Species::kProton, Species::kTriton, -1, MassHyperHydrogen4, -1010010040),
          threeBody(Species::kProton, Species::kPion, Species::kHelium3, 1, MassHyperHelium4, 1010020040),
          threeBody(Species::kPion, Species::kProton, Species::kHelium3, -1, MassHyperHelium4, -1010020040),
          threeBody(Species::kProton, Species::kPion, Species::kHelium4, 1, MassHyperHelium5, 1010020050),
          threeBody(Species::kPion, Species::kProton, Species::kHelium4, -1, MassHyperHelium5, -1010020050),
          threeBody(Species::kDeuteron, Species::kPion, Species::kHelium3, 1, MassHyperHelium5, 1010020050),
          threeBody(Species::kPion, Species::kDeuteron, Species::kHelium3, -1, MassHyperHelium5, -1010020050),
          pair(Species::kHelium3, Species::kPion, MassHyperTriton, 1010010030, settings.preMassWindowHyperTritonGeV),
          pair(Species::kPion, Species::kHelium3, MassHyperTriton, -1010010030, settings.preMassWindowHyperTritonGeV),
          pair(Species::kHelium4, Species::kPion, MassHyperHydrogen4, 1010010040, settings.preMassWindowHyperHydrogen4GeV),
          pair(Species::kPion, Species::kHelium4, MassHyperHydrogen4, -1010010040, settings.preMassWindowHyperHydrogen4GeV)};
}

/// \a channels' decays, by channel: what the fits take.
[[nodiscard]] inline std::vector<DecayHypothesis> secondaryVertexHypotheses(std::span<const SecondaryVertexChannel> channels)
{
  std::vector<DecayHypothesis> hypotheses;
  for (const auto& channel : channels) {
    hypotheses.push_back(channel.hypothesis);
  }
  return hypotheses;
}

/// The species \a channels' own tracks take, each once, in their first
/// appearance's order: the daughter table's.
[[nodiscard]] inline std::vector<Species> secondaryVertexSpecies(std::span<const SecondaryVertexChannel> channels)
{
  std::vector<Species> species;
  for (const auto& channel : channels) {
    for (const auto s : channel.hypothesis.species) {
      if (std::ranges::find(species, s) == species.end()) {
        species.push_back(s);
      }
    }
  }
  return species;
}

/// The tracks in groups (see the file's comment): per group its point and two
/// lists, its positive (0) and its negative (1) tracks, each in the order of
/// their first group, then track; per track the range of its groups. A
/// track's partners in a group -- those of the other list it forms its pair
/// or cascade with there, the first group they share -- are a list's tail:
/// all of it in the group its partner starts in, otherwise the tracks that
/// start in this group (`formedWith`).
// Its implicit move assignment moves pool vectors, which copy (and can throw)
// when the two pools differ; it is assigned only between instances on the
// same pool, where it moves.
// NOLINTNEXTLINE(bugprone-exception-escape)
struct SecondaryVertexGroups {
  static constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
  BoundedVector<std::int32_t> point;    ///< per group: its reference point, -1 for none
  BoundedVector<std::uint32_t> offsets; ///< list c of group g: members [offsets[2 g + c], offsets[2 g + c + 1])
  BoundedVector<std::uint32_t> fresh;   ///< per list: where its tracks whose first group it is begin
  BoundedVector<std::uint32_t> members; ///< the lists' tracks
  BoundedVector<std::uint32_t> first;   ///< per track: its first group, kNone for none
  BoundedVector<std::uint32_t> end;     ///< per track: one after its last

  [[nodiscard]] std::uint32_t groups() const { return static_cast<std::uint32_t>(point.size()); }
  /// Group \a g's list \a c (0 positive, 1 negative).
  [[nodiscard]] std::span<const std::uint32_t> list(std::uint32_t g, std::uint32_t c) const
  {
    const auto k = (2U * g) + c;
    return std::span<const std::uint32_t>{members}.subspan(offsets[k], offsets[k + 1U] - offsets[k]);
  }
  /// The tracks of group \a g's list \a c that form their pair or cascade in
  /// \a g with a partner whose first group is \a from (at most \a g): those
  /// whose first shared group with it is \a g. Indices into `members`.
  [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> formedWith(std::uint32_t g, std::uint32_t c, std::uint32_t from) const
  {
    const auto k = (2U * g) + c;
    return {from == g ? offsets[k] : fresh[k], offsets[k + 1U]};
  }
};

/// The groups of \a point.size() groups, each track's range [\a first,
/// \a end) (kNone for none), its list by \a positive(t), from \a pool.
template <typename Positive>
[[nodiscard]] SecondaryVertexGroups groupTracks(BoundedVector<std::int32_t> point, BoundedVector<std::uint32_t> first, BoundedVector<std::uint32_t> end, const Positive& positive, std::pmr::memory_resource& pool)
{
  const auto nGroups = static_cast<std::uint32_t>(point.size());
  const auto n = static_cast<std::uint32_t>(first.size());
  const std::uint32_t nLists = 2U * nGroups;
  SecondaryVertexGroups out{.point = std::move(point), .offsets = BoundedVector<std::uint32_t>(std::size_t{nLists} + 1U, 0U, &pool), .fresh = BoundedVector<std::uint32_t>(nLists, 0U, &pool), .members = BoundedVector<std::uint32_t>(&pool), .first = std::move(first), .end = std::move(end)};
  // Each list's size and how many of its tracks start in its group; the
  // tracks by first group (a counting sort), then index.
  BoundedVector<std::uint32_t> starting(nLists, 0U, &pool);
  BoundedVector<std::uint32_t> byFirst(std::size_t{nGroups} + 1U, 0U, &pool);
  for (std::uint32_t t = 0; t < n; ++t) {
    if (out.first[t] == SecondaryVertexGroups::kNone) {
      continue;
    }
    const auto c = positive(t) ? 0U : 1U;
    for (auto g = out.first[t]; g < out.end[t]; ++g) {
      ++out.offsets[(2U * g) + c + 1U];
    }
    ++starting[(2U * out.first[t]) + c];
    ++byFirst[out.first[t] + 1U];
  }
  for (std::uint32_t k = 0; k < nLists; ++k) {
    out.offsets[k + 1U] += out.offsets[k];
    out.fresh[k] = out.offsets[k + 1U] - starting[k];
  }
  for (std::uint32_t g = 0; g < nGroups; ++g) {
    byFirst[g + 1U] += byFirst[g];
  }
  BoundedVector<std::uint32_t> order(byFirst[nGroups], 0U, &pool);
  for (std::uint32_t t = 0; t < n; ++t) {
    if (out.first[t] != SecondaryVertexGroups::kNone) {
      order[byFirst[out.first[t]]++] = t;
    }
  }
  out.members.resize(out.offsets[nLists]);
  BoundedVector<std::uint32_t> cursor(out.offsets.begin(), out.offsets.end() - 1, &pool); // NOLINT(misc-const-correctness): written in a dependent call the check does not see
  for (const auto t : order) {
    const auto c = positive(t) ? 0U : 1U;
    for (auto g = out.first[t]; g < out.end[t]; ++g) {
      out.members[cursor[(2U * g) + c]++] = t;
    }
  }
  return out;
}

/// The groups of \a tracks on the primary vertexer's \a vertices and their
/// association, \a entries in vertex ranges \a ranges
/// (`associatePrimaryVertices`): a group per vertex by nominal
/// bunch crossing, then index, its point the vertex; each associated track
/// in the groups of its vertices; from \a pool. std::logic_error where a
/// track's vertices are not consecutive in bunch crossing.
template <DetectorLayout Det>
[[nodiscard]] SecondaryVertexGroups secondaryVertexGroups(std::span<const TrackRecord<Det>> tracks, std::span<const PrimaryVertex> vertices, std::span<const PrimaryVertexAssociation> entries,
                                                          std::span<const std::uint32_t> ranges, std::pmr::memory_resource& pool)
{
  const auto n = static_cast<std::uint32_t>(tracks.size());
  const auto nVertices = static_cast<std::uint32_t>(vertices.size());
  BoundedVector<std::uint32_t> byBC(nVertices, 0U, &pool);
  std::iota(byBC.begin(), byBC.end(), 0U);
  std::ranges::sort(byBC, [&](std::uint32_t a, std::uint32_t b) { return vertices[a].bcPS != vertices[b].bcPS ? vertices[a].bcPS < vertices[b].bcPS : a < b; });
  BoundedVector<std::uint32_t> rankOf(nVertices, 0U, &pool);
  BoundedVector<std::int32_t> point(nVertices, -1, &pool);
  for (std::uint32_t g = 0; g < nVertices; ++g) {
    rankOf[byBC[g]] = g;
    point[g] = static_cast<std::int32_t>(byBC[g]);
  }
  BoundedVector<std::uint32_t> first(n, SecondaryVertexGroups::kNone, &pool);
  BoundedVector<std::uint32_t> end(n, SecondaryVertexGroups::kNone, &pool);
  BoundedVector<std::uint32_t> held(n, 0U, &pool);
  for (std::uint32_t v = 0; v < nVertices; ++v) {
    for (const auto& entry : entries.subspan(ranges[v], ranges[v + 1U] - ranges[v])) {
      const auto t = entry.track;
      const auto g = rankOf[v];
      first[t] = first[t] == SecondaryVertexGroups::kNone ? g : std::min(first[t], g);
      end[t] = end[t] == SecondaryVertexGroups::kNone ? g + 1U : std::max(end[t], g + 1U);
      ++held[t];
    }
  }
  for (std::uint32_t t = 0; t < n; ++t) {
    if (first[t] != SecondaryVertexGroups::kNone && end[t] - first[t] != held[t]) {
      throw std::logic_error("secondary vertexing: a track's associated vertices are not consecutive in bunch crossing");
    }
  }
  return groupTracks(std::move(point), std::move(first), std::move(end), [&](std::uint32_t t) { return tracks[t].state.qOverP() > 0.F; }, pool);
}

/// \a vertices as the fit's reference points, from \a pool.
[[nodiscard]] inline BoundedVector<MeasuredPoint> secondaryVertexPoints(std::span<const PrimaryVertex> vertices, std::pmr::memory_resource& pool)
{
  BoundedVector<MeasuredPoint> points(&pool);
  points.reserve(vertices.size());
  for (const auto& vertex : vertices) {
    const auto& c = vertex.covariance;
    points.push_back({.position = {vertex.position[0], vertex.position[1], vertex.position[2]}, .covariance = {c[0], c[1], c[2], c[3], c[4], c[5]}});
  }
  return points;
}

/// \a table filled with every grouped track of \a groups under each of the
/// table's species (`secondaryVertexSpecies`), refitted from the rows of the
/// published tracks \a trackOffsets into \a references, on \a arena's
/// threads. Its status: kComplete, or why the table could not be filled.
template <DetectorLayout Det>
[[nodiscard]] StageStatus fillSecondaryVertexDaughters(DaughterTable<Det>& table, const SecondaryVertexGroups& groups, const Propagator& propagator, const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame,
                                                       std::span<const std::uint32_t> trackOffsets, std::span<const TrackReferenceRecord<Det>> references, detail::TaskArena& arena)
{
  const auto n = static_cast<std::uint32_t>(groups.first.size());
  if (const auto status = table.begin(n); status != StageStatus::kComplete) {
    return status;
  }
  for (std::uint32_t t = 0; t < n; ++t) {
    if (groups.first[t] != SecondaryVertexGroups::kNone) {
      for (std::uint32_t s = 0; s < table.species().size(); ++s) {
        table.request(t, static_cast<std::uint8_t>(s));
      }
    }
  }
  const auto forEach = [&arena](std::uint32_t count, const auto& body) {
    o2::gtrk::detail::parallelFor(arena, 0U, count, 16, [&](std::uint32_t begin, std::uint32_t end) {
      for (std::uint32_t i = begin; i < end; ++i) {
        body(i);
      }
    });
  };
  return table.flush(forEach, 4096U, propagator, geometry, frame, trackOffsets, references);
}

/// The work's bounds: a slice is up to `kSecondaryVertexSlice` pair partners
/// (each under every pair channel), cascade tracks (each under every channel
/// taking the composite) or third tracks, the unit a thread takes, cut and
/// fitted in one go; at most `kSecondaryVertexSlicesInFlight` slices are
/// between their start and their hand-off on the host (what the sink holds
/// at once), a batched fitter's cuts go `kSecondaryVertexCutSlices` slices at
/// a time. They bound a unit's work and what is held at once, not the
/// result, which is the same for any of them. The slices in flight are many
/// times a machine's threads: a slow slice holds up the hand-off, not the
/// threads, until the slices after it fill every slot.
inline constexpr std::uint32_t kSecondaryVertexSlice = 64U;
inline constexpr std::uint32_t kSecondaryVertexSlicesInFlight = 65536U;
inline constexpr std::uint32_t kSecondaryVertexCutSlices = 4096U;

/// What `runSecondaryVertexing` did: how it ended, the candidates by the
/// cut that refused them (`SecondaryVertexCut`, the passed ones at kPassed),
/// the converged fits, the converged candidates of the channels taken as
/// composites by `compositeCut`, the converged cascades with own rows found
/// and those whose fit with them converged (tracked), and how long each part
/// took (wall, the sink's calls and the hand-offs within them; on the host
/// the hand-offs run beside the threads' work). `handOnSeconds`: the
/// hand-offs' sum.
struct SecondaryVertexReport {
  StageStatus status = StageStatus::kComplete;
  std::array<std::uint64_t, static_cast<std::size_t>(SecondaryVertexCut::kCount)> pairCuts{};
  std::uint64_t pairsConverged = 0U;
  std::array<std::uint64_t, static_cast<std::size_t>(CompositeCut::kCount)> compositeCuts{};
  std::array<std::uint64_t, static_cast<std::size_t>(SecondaryVertexCut::kCount)> cascadeCuts{};
  std::uint64_t cascadesConverged = 0U;
  std::uint64_t seeds = 0U;     ///< the seeds tried (pairs under each seed kind)
  std::uint64_t seedsKept = 0U; ///< those some channel of their kind took
  std::array<std::uint64_t, static_cast<std::size_t>(SecondaryVertexCut::kCount)> threeBodyCuts{};
  std::uint64_t threeBodiesConverged = 0U;
  std::uint64_t cascadesWithRows = 0U;
  std::uint64_t cascadesTracked = 0U;
  double pairSeconds = 0.;
  double cascadeSeconds = 0.;
  double threeBodySeconds = 0.;
  double handOnSeconds = 0.;
};

/// A pair candidate before its fit (`pairCut`): its group, its tracks and
/// their entries under its channel, the groups its tracks share, and the
/// legs at its start; NaN where it has none.
struct PairCandidate {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t group = 0U; ///< the first group its tracks share
  std::uint32_t positive = 0U;
  std::uint32_t negative = 0U;
  std::uint32_t channel = 0U;  ///< in the channels (`secondaryVertexChannels`)
  std::int32_t ePositive = -1; ///< the daughter table's entries
  std::int32_t eNegative = -1;
  std::uint32_t sharedEnd = 0U;               ///< one after the last group its tracks share
  decay_fit_detail::HelixApproach approach{}; ///< the legs' helices' closest approach, its start; not found without both refits
  Vec3D pPositive{};                          ///< the legs' momenta at the start [GeV]
  Vec3D pNegative{};
  std::array<float, 2> cotTheta{kNaN, kNaN}; ///< the legs', positive then negative
  float gapZ = kNaN;                         ///< the helices' z gap at the start [cm]
  float mass = kNaN;                         ///< the pair's mass at the start under its channel [GeV]
  float qT = kNaN;                           ///< its Armenteros qT there [GeV]
  double spread = kNaN;                      ///< how far its start may lie off along the legs (`startSpread`) [cm]; double as the start
  float flight = kNaN;                       ///< its start's flight along its momentum, in its sigma (`startFlight`)
  SecondaryVertexCut cut = SecondaryVertexCut::kNoStart;
};

/// A pair candidate after its fit: the group pointed at (kNone without one),
/// how many of its legs' first measurements lie behind its vertex, and
/// whether a cascade channel takes it as its composite (`compositeCut`).
struct PairFit {
  std::uint32_t chosen = SecondaryVertexGroups::kNone;
  std::int32_t ahead = 0;
  bool composite = false;
};

/// A fitted pair taken as a composite: its rank among those taken, its
/// channel, tracks and entries, and the groups its tracks share.
struct SecondaryComposite {
  std::uint32_t index = 0U;
  std::uint32_t channel = 0U;
  std::uint32_t positive = 0U;
  std::uint32_t negative = 0U;
  std::int32_t ePositive = -1;
  std::int32_t eNegative = -1;
  std::uint32_t sharedFirst = 0U;
  std::uint32_t sharedEnd = 0U;
};

/// A cascade candidate before its fit (`cascadeCut`): its composite, its own
/// track and that track's entry, its channel, the groups all three share,
/// and the legs at its start; NaN where it has none.
struct CascadeCandidate {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  const SecondaryComposite* composite = nullptr;
  std::uint32_t bachelor = 0U; ///< its own track
  std::uint32_t channel = 0U;
  std::int32_t eBachelor = -1;
  std::uint32_t group = 0U;     ///< the first group all three share
  std::uint32_t sharedEnd = 0U; ///< one after the last
  bool started = false;         ///< whether it has a start: the cascade's vertex, then the composite's
  Vec3D cascadeStart{};
  Vec3D compositeStart{};
  Vec3D pComposite{}; ///< the composite's legs' momenta at its start, summed [GeV]
  Vec3D pBachelor{};
  float mass = kNaN; ///< the cascade's mass at the start, the composite at its channel's mass [GeV]
  float qT = kNaN;   ///< its own track's Armenteros qT there [GeV]
  SecondaryVertexCut cut = SecondaryVertexCut::kNoStart;
};

/// A cascade fit: the group pointed at (kNone without one) and how many
/// leaves' first measurements lie behind their vertex; its own rows (see the
/// file's comment): how many layers were searched, the rows found (of the
/// timeframe's measurements, the outermost first) and each one's gate chi2,
/// the status of the fit with them -- kNoStart where none were found --, and
/// where that fit replaced the one without (tracked: the fit handed on is
/// that one), the one without; a charged root's pointing chi2 at its point (2
/// degrees of freedom, `helixPointing`; NaN for none) and the sigma of its
/// residual across the flight.
struct CascadeFit {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t chosen = SecondaryVertexGroups::kNone;
  std::int32_t ahead = 0;
  std::uint8_t layers = 0U;
  std::span<const std::uint32_t> rows{}; // NOLINT(readability-redundant-member-init): GCC's -Wmissing-field-initializers wants it
  std::span<const float> rowChi2{};      // NOLINT(readability-redundant-member-init): GCC's -Wmissing-field-initializers wants it
  VertexFitStatus trackedStatus = VertexFitStatus::kNoStart;
  const DecayCandidateResult* untracked = nullptr; ///< tracked: the fit without the rows
  float pointChi2 = kNaN;
  float pointSigma = kNaN; ///< [cm]
  [[nodiscard]] bool tracked() const { return untracked != nullptr; }
};

/// A three-body decay's seed (`seedCut`): a positive and a negative track of
/// a group under one seed kind -- the species pair of the three-body
/// channels' first two tracks --, the groups both share, and the legs at
/// their helices' closest approach, the three's start; NaN where it has
/// none. Kept (`SecondarySeed`) where some channel of its kind takes it.
struct SeedCandidate {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t group = 0U; ///< the first group its tracks share
  std::uint32_t positive = 0U;
  std::uint32_t negative = 0U;
  std::uint32_t kind = 0U; ///< its seed kind
  std::int32_t ePositive = -1;
  std::int32_t eNegative = -1;
  std::uint32_t sharedEnd = 0U;
  decay_fit_detail::HelixApproach approach{}; ///< not found without both refits
  Vec3D pPositive{};                          ///< the legs' momenta at the start [GeV]
  Vec3D pNegative{};
  double spread = kNaN; ///< how far its start may lie off along the legs (`startSpread`) [cm]; double as the start
  std::array<float, 2> cotTheta{kNaN, kNaN};
  float gapZ = kNaN;
  float mass = kNaN;           ///< its mass at the start under its kind's species [GeV]
  float qT = kNaN;             ///< its positive track's Armenteros qT there [GeV]
  std::uint32_t channels = 0U; ///< bit k: its kind's channel k took it (`seedCut`)
};

/// A kept seed: its rank among them, and what its three-body candidates
/// take from it.
struct SecondarySeed {
  std::uint32_t index = 0U;
  std::uint32_t kind = 0U;
  std::uint32_t positive = 0U;
  std::uint32_t negative = 0U;
  std::int32_t ePositive = -1;
  std::int32_t eNegative = -1;
  std::uint32_t sharedFirst = 0U;
  std::uint32_t sharedEnd = 0U;
  Vec3D start{};      ///< the three's start: the seed's approach
  double spread = 0.; ///< as `SeedCandidate::spread`; double as the start
  Vec3D pPositive{};
  Vec3D pNegative{};
  std::uint32_t channels = 0U; ///< as `SeedCandidate::channels`
};

/// A three-body candidate before its fit (`threeBodyCut`): its seed, its
/// third track and that track's entry, its channel, the groups all three
/// share, the third's momentum at the seed's start; NaN where it has none.
struct ThreeBodyCandidate {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  const SecondarySeed* seed = nullptr;
  std::uint32_t third = 0U;
  std::uint32_t channel = 0U;
  std::int32_t eThird = -1;
  std::uint32_t group = 0U;     ///< the first group all three share
  std::uint32_t sharedEnd = 0U; ///< one after the last
  Vec3D pThird{};
  float mass = kNaN;   ///< the three's mass at the start under its channel [GeV]
  float qT = kNaN;     ///< the third's Armenteros qT against the three's momentum [GeV]
  float flight = kNaN; ///< its start's flight along the three's momentum, in its sigma (`startFlight`)
  SecondaryVertexCut cut = SecondaryVertexCut::kNoStart;
};

/// A three-body fit: the group pointed at (kNone without one) and how many
/// leaves' first measurements lie behind their vertex.
struct ThreeBodyFit {
  std::uint32_t chosen = SecondaryVertexGroups::kNone;
  std::int32_t ahead = 0;
};

/// What `runSecondaryVertexing` hands its candidates to. From any thread at
/// once: `pairCut(pair)` for every pair candidate, `pairFitted(slice, pair,
/// candidate, result, fit)` for every one passing its cuts,
/// `sampleCascade(composite, track, channel)` before each cascade candidate
/// (false skips it: a study's sampling), `cascadeCut(cascade)` for every one
/// sampled and `cascadeFitted(slice, cascade, candidate, result, fit,
/// workspace)` for every one passing its cuts (\a workspace the fit's, for
/// the sink's own fits), `seedCut(seed)` for every seed (with the pairs:
/// each pair under each seed kind, then its channels), `threeBodyCut(candidate)` for
/// every three-body candidate and `threeBodyFitted(slice, candidate,
/// decayCandidate, result, fit)` for every one passing its cuts. \a slice is
/// the slice's slot; one slice's calls come from one thread in the
/// candidates' order -- pairs by group, positive, negative, channel;
/// cascades by composite, group, track, channel; three-body candidates by
/// seed, group, track, channel. `beginSlices(slots)` before a stage's slices
/// (a batched fitter's: before each batch's fits), from the calling thread:
/// the slots [0, slots) in use; `endSlice(slot)` once per slice, one at a
/// time in slice order, after every call of that slice: the sink hands on
/// what the slice kept, and the slot is free for a later slice.
template <typename Sink>
concept SecondaryVertexSink = requires(Sink& sink, std::uint32_t slice, const PairCandidate& pair, const SecondaryComposite& composite, const CascadeCandidate& cascade, const DecayCandidate& candidate, const DecayCandidateResult& result,
                                       const PairFit& pairFit, const CascadeFit& cascadeFit, const SeedCandidate& seed, const ThreeBodyCandidate& threeBody, const ThreeBodyFit& threeBodyFit, WorkspaceBuffer& workspace) {
  sink.beginSlices(slice);
  sink.pairCut(pair);
  sink.pairFitted(slice, pair, candidate, result, pairFit);
  { sink.sampleCascade(composite, slice, slice) } -> std::convertible_to<bool>;
  sink.cascadeCut(cascade);
  sink.cascadeFitted(slice, cascade, candidate, result, cascadeFit, workspace);
  sink.seedCut(seed);
  sink.threeBodyCut(threeBody);
  sink.threeBodyFitted(slice, threeBody, candidate, result, threeBodyFit);
  sink.endSlice(slice);
};

/// Leg \a leg's momentum where its helix passes \a at [GeV]: its innermost
/// state's transverse momentum (|q| over |q/p|, |q| its species') and dip,
/// its direction the tangent of its transverse circle at \a at, turned the
/// way the leg runs at its innermost measurement; the innermost direction for
/// a straight leg. In double: the cuts take differences of squares of these
/// momenta (`startPair`).
[[nodiscard]] inline Vec3D momentumAt(const DecayDaughter& leg, const Vec3D& at)
{
  const auto& state = leg.innermost;
  const double theta = state.theta();
  const double pt = static_cast<double>(leg.propagator.absCharge) * std::abs(std::sin(theta) / static_cast<double>(state.qOverP()));
  const double pz = pt * std::cos(theta) / std::sin(theta);
  const auto circle = helixCircleOf(leg.propagator, state, leg.surface);
  const double phi = state.phi();
  if (!std::isfinite(circle.radius) || !(circle.radius > 0.)) {
    return {pt * std::cos(phi), pt * std::sin(phi), pz};
  }
  // The tangents (-dy, dx) at the innermost point and at the start; the sign
  // that makes the first one the leg's direction turns the second.
  const double sign = ((-(circle.point[1] - circle.cy) * std::cos(phi)) + ((circle.point[0] - circle.cx) * std::sin(phi))) >= 0. ? 1. : -1.;
  const double tx = -sign * (at[1] - circle.cy) / circle.radius;
  const double ty = sign * (at[0] - circle.cx) / circle.radius;
  const double norm = std::hypot(tx, ty);
  return {pt * tx / norm, pt * ty / norm, pz};
}

/// The momentum in its rest frame of a decay of a mother of mass \a big into
/// two of masses \a m1 and \a m2 [GeV]: the bound of a daughter's
/// Armenteros qT. 0 for a mother below the two's threshold, a pair made in
/// the material (a nucleus takes the recoil): its qT is of the order of the
/// two's masses, far below the legs' resolution. NaN for a mass that is
/// negative or not finite.
[[nodiscard]] inline double restFrameMomentum(double big, double m1, double m2)
{
  const auto valid = [](double m) { return std::isfinite(m) && m >= 0.; };
  if (!valid(big) || !valid(m1) || !valid(m2)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (big <= m1 + m2) {
    return 0.;
  }
  return std::sqrt(((big * big) - ((m1 + m2) * (m1 + m2))) * ((big * big) - ((m1 - m2) * (m1 - m2)))) / (2. * big);
}

/// A channel's cuts as each candidate tests them (`secondaryVertexCuts`):
/// its mass, its mass window, its qT bound with the margin, its z gap.
struct SecondaryChannelCuts {
  Scalar mass = 0.F;
  Scalar massWindow = 0.F;
  Scalar maxQT = 0.F;       ///< a three-body decay's: its third track's
  Scalar maxGapZ = 0.F;     ///< a three-body decay's: its seed's
  Scalar seedMaxMass = 0.F; ///< a three-body decay's seed's mass bound with its margin
  Scalar seedMaxQT = 0.F;   ///< and its qT bound with its margin
};

/// The channels' cuts (`SecondaryChannelCuts`, by channel) and the window of
/// a composite's mass in its own sigma.
struct SecondaryVertexCuts {
  std::vector<SecondaryChannelCuts> channels;
  Scalar compositeNSigma = 0.F;
  Scalar behindNSigma = 0.F; ///< a pair's or three-body start's bound behind the points (`pairCut`, `threeBodyCut`)
};

/// \a channels' cuts, and \a settings' composite window, by topology. A
/// pair's qT bound is from its two tracks' masses, a cascade's from its
/// composite's channel mass and its own track's. A three-body decay of
/// mother mass M into m1, m2 (its seed) and m3: the seed's mass at most
/// M - m3, its qT at most the rest-frame momentum of a decay of M - m3 into
/// m1 and m2, the third's at most that of M into m3 and the seed at its
/// threshold m1 + m2 (where it is largest). std::invalid_argument for a
/// channel of no topology or whose masses give no bound.
[[nodiscard]] inline SecondaryVertexCuts secondaryVertexCuts(std::span<const SecondaryVertexChannel> channels, const SecondaryVertexSettings& settings)
{
  SecondaryVertexCuts cuts{.channels = {}, .compositeNSigma = settings.compositeNSigma, .behindNSigma = settings.preBehindNSigma};
  const auto boundOf = [](double big, double m1, double m2) {
    const double bound = restFrameMomentum(big, m1, m2);
    if (std::isnan(bound)) {
      throw std::invalid_argument("secondary vertexing: a channel's masses give no qT bound");
    }
    return bound;
  };
  for (const auto& channel : channels) {
    const auto& h = channel.hypothesis;
    SecondaryChannelCuts one{.mass = static_cast<Scalar>(h.massGeV), .massWindow = channel.preMassWindowGeV, .maxQT = 0.F, .maxGapZ = channel.preMaxGapZCM};
    if (channel.pair()) {
      one.maxQT = static_cast<Scalar>(boundOf(h.massGeV, massOf(h.species[0]), massOf(h.species[1]))) + channel.preQTMarginGeV;
    } else if (channel.cascade()) {
      one.maxQT = static_cast<Scalar>(boundOf(h.massGeV, channels[h.composites[0]].hypothesis.massGeV, massOf(h.species[0]))) + channel.preQTMarginGeV;
    } else if (channel.threeBody()) {
      const double m1 = massOf(h.species[0]);
      const double m2 = massOf(h.species[1]);
      const double m3 = massOf(h.species[2]);
      one.maxQT = static_cast<Scalar>(boundOf(h.massGeV, m3, m1 + m2)) + channel.preQTMarginGeV;
      one.seedMaxMass = static_cast<Scalar>(h.massGeV - m3) + channel.preSeedMassMarginGeV;
      one.seedMaxQT = static_cast<Scalar>(boundOf(h.massGeV - m3, m1, m2)) + channel.preQTMarginGeV;
    } else {
      throw std::invalid_argument("secondary vertexing: a channel of no topology (a pair, a cascade, a three-body decay)");
    }
    cuts.channels.push_back(one);
  }
  return cuts;
}

/// Whether a cascade takes a pair candidate whose fit \a result converged as
/// its composite, \a ahead of its legs' first measurements behind its vertex,
/// its channel's cuts \a channel, under \a cuts: its mass within
/// `compositeNSigma` of its channel's in its own sigma, its vertex before
/// both legs' first measurements (a decay is no later than its daughters'
/// first hits); the first it fails otherwise.
[[nodiscard]] inline CompositeCut compositeCut(const DecayCandidateResult& result, std::int32_t ahead, const SecondaryChannelCuts& channel, const SecondaryVertexCuts& cuts)
{
  const auto mass = static_cast<Scalar>(result.kinematics.mass);
  const auto sMass = static_cast<Scalar>(result.kinematics.sMass);
  if (!(std::abs(mass - channel.mass) < cuts.compositeNSigma * sMass)) {
    return CompositeCut::kMass;
  }
  return ahead != 0 ? CompositeCut::kAhead : CompositeCut::kTaken;
}

/// How far a start at two legs' transverse circles' crossing may lie off
/// along the legs [cm]: each leg's transverse position error across its
/// direction -- its innermost state's, from the sensor's axes, carried
/// straight to the start --, the two in quadrature over the sine of the
/// angle the circles cross at. Nearly parallel legs cross at a shallow angle
/// and leave the crossing free to slide along them. Infinite where the
/// circles touch, NaN where a leg's circle is not finite. In double as the
/// circles of the start (`approachOf`).
[[nodiscard]] inline double startSpread(const DecayDaughter& a, const DecayDaughter& b, const Vec3D& start)
{
  double variance = 0.;
  std::array<Vec2D, 2> radial{};
  const std::array<const DecayDaughter*, 2> legs{&a, &b};
  for (std::uint32_t k = 0; k < 2U; ++k) {
    const auto& leg = *legs[k];
    const auto circle = helixCircleOf(leg.propagator, leg.innermost, leg.surface);
    radial[k] = {start[0] - circle.cx, start[1] - circle.cy};
    const double from = std::atan2(circle.point[1] - circle.cy, circle.point[0] - circle.cx);
    const double path = toPMPiOf(std::atan2(radial[k][1], radial[k][0]) - from) / circle.rho;
    // The sensor's axes in global coordinates, each projected across the
    // leg's direction in the transverse plane.
    Vec3D origin{};
    Vec3D one{};
    Vec3D two{};
    surfaceToGlobal(leg.surface, ExactScalar{0}, ExactScalar{0}, origin.data());
    surfaceToGlobal(leg.surface, ExactScalar{1}, ExactScalar{0}, one.data());
    surfaceToGlobal(leg.surface, ExactScalar{0}, ExactScalar{1}, two.data());
    const auto phi = static_cast<double>(leg.innermost.phi());
    const double acrossX = -std::sin(phi);
    const double acrossY = std::cos(phi);
    const double u0 = (acrossX * (one[0] - origin[0])) + (acrossY * (one[1] - origin[1]));
    const double u1 = (acrossX * (two[0] - origin[0])) + (acrossY * (two[1] - origin[1]));
    const auto cov = [&](std::uint32_t i, std::uint32_t j) { return static_cast<double>(leg.innermost.covAt(i, j)); };
    variance += (u0 * u0 * cov(kLoc0, kLoc0)) + (2. * u0 * u1 * cov(kLoc0, kLoc1)) + (u1 * u1 * cov(kLoc1, kLoc1)) +
                (path * path * cov(kPhi, kPhi)) + (2. * path * ((u0 * cov(kLoc0, kPhi)) + (u1 * cov(kLoc1, kPhi))));
  }
  const double sinAngle = std::abs((radial[0][0] * radial[1][1]) - (radial[0][1] * radial[1][0])) / (std::hypot(radial[0][0], radial[0][1]) * std::hypot(radial[1][0], radial[1][1]));
  return std::sqrt(std::max(variance, 0.)) / sinAngle;
}

/// A start's signed flight from the points of groups [\a first, \a end) of
/// \a groups along \a momentum, in its sigma: (start - point) . u over
/// sqrt((spread / sin(theta))^2 + u^T C u) -- u the momentum's direction,
/// theta its polar angle (the start slides along the legs, transversely by
/// its \a spread, `startSpread`), C the point's covariance --, the largest
/// over the groups with a point; NaN without one.
[[nodiscard]] inline float startFlight(const Vec3D& start, double spread, const Vec3D& momentum, const SecondaryVertexGroups& groups, std::span<const MeasuredPoint> points, std::uint32_t first, std::uint32_t end)
{
  const double p = std::sqrt(dotOf(momentum, momentum));
  float best = std::numeric_limits<float>::quiet_NaN();
  if (!(p > 0.)) {
    return best;
  }
  const Vec3D u{momentum[0] / p, momentum[1] / p, momentum[2] / p};
  const double along = spread / std::hypot(u[0], u[1]);
  for (auto g = first; g < end; ++g) {
    if (groups.point[g] < 0) {
      continue;
    }
    const auto& point = points[static_cast<std::uint32_t>(groups.point[g])];
    double variance = along * along;
    for (std::uint32_t i = 0; i < 3U; ++i) {
      for (std::uint32_t j = 0; j < 3U; ++j) {
        variance += u[i] * static_cast<double>(point.covariance[covIndex(i, j)]) * u[j];
      }
    }
    const Vec3D flight{start[0] - point.position[0], start[1] - point.position[1], start[2] - point.position[2]};
    const auto significance = static_cast<float>(dotOf(flight, u) / std::sqrt(variance));
    best = std::isnan(best) || significance > best ? significance : best;
  }
  return best;
}

/// Pair candidate \a pair's legs at its start, from its entries in
/// \a daughters into \a candidate (its start for the fit too): a leg whose
/// refit failed leaves it without one. The mass and qT in double: E^2 - p^2
/// and p^2 - pL^2 lose their digits with the momentum, and at 100 GeV float
/// leaves the qT several MeV off, a fair part of its margin.
template <DetectorLayout Det>
void startPair(PairCandidate& pair, DecayCandidate& candidate, std::span<const DecayHypothesis> hypotheses, const DaughterSource<Det>& daughters, std::uint32_t points)
{
  const auto entries = daughters.table->view();
  const auto refitted = [&](std::int32_t e) { return entries.status[static_cast<std::uint32_t>(e)] == PropagationStatus::kOk; };
  if (!refitted(pair.ePositive) || !refitted(pair.eNegative)) {
    return;
  }
  static_cast<void>(startDecayCandidate(candidate, hypotheses, daughters, points));
  const auto legs = candidateDaughters(candidate, daughters);
  const auto entryOf = [](const DecayDaughter& daughter) { return decay_fit_detail::StartEntry{.state = &daughter.innermost, .surface = &daughter.surface, .propagator = &daughter.propagator}; };
  pair.approach = decay_fit_detail::approachOf(entryOf(legs[0]), entryOf(legs[1]));
  if (!pair.approach.found) {
    return;
  }
  pair.gapZ = static_cast<float>(pair.approach.gapZ);
  for (std::uint32_t slot = 0; slot < 2U; ++slot) {
    const Scalar theta = legs[slot].innermost.theta();
    pair.cotTheta[slot] = std::cos(theta) / std::sin(theta);
  }
  const auto& hypothesis = hypotheses[pair.channel];
  const auto& start = pair.approach.start;
  pair.spread = startSpread(legs[0], legs[1], start);
  pair.pPositive = momentumAt(legs[0], start);
  pair.pNegative = momentumAt(legs[1], start);
  const auto& pPositive = pair.pPositive;
  const auto& pNegative = pair.pNegative;
  const Vec3D pPair{pPositive[0] + pNegative[0], pPositive[1] + pNegative[1], pPositive[2] + pNegative[2]};
  const double mPositive = massOf(hypothesis.species[0]);
  const double mNegative = massOf(hypothesis.species[1]);
  const double energy = std::sqrt(dotOf(pPositive, pPositive) + (mPositive * mPositive)) + std::sqrt(dotOf(pNegative, pNegative) + (mNegative * mNegative));
  pair.mass = static_cast<float>(std::sqrt(std::max((energy * energy) - dotOf(pPair, pPair), 0.)));
  const double pairP = std::sqrt(dotOf(pPair, pPair));
  if (pairP > 0.) {
    const double along = dotOf(pPositive, pPair) / pairP;
    pair.qT = static_cast<float>(std::sqrt(std::max(dotOf(pPositive, pPositive) - (along * along), 0.)));
  }
}

/// Two legs' z gap at their start \a gapZ across them: |gap z| sin(theta),
/// theta the legs' mean from their cot(theta) \a cotTheta.
[[nodiscard]] inline float gapAcross(float gapZ, const std::array<float, 2>& cotTheta)
{
  const auto sinOf = [](Scalar cot) { return 1.F / std::sqrt(1.F + (cot * cot)); };
  return std::abs(gapZ) * 0.5F * (sinOf(cotTheta[0]) + sinOf(cotTheta[1]));
}

/// Whether pair candidate \a pair is fitted (`SecondaryVertexCut::kPassed`)
/// or why not, under its channel's cuts \a channel: a start, the legs' z gap
/// across them, the Armenteros qT bound, its start not behind every shared
/// point by more than \a behindNSigma (as `threeBodyCut`'s), the mass window.
[[nodiscard]] inline SecondaryVertexCut pairCut(const PairCandidate& pair, const SecondaryChannelCuts& channel, Scalar behindNSigma)
{
  if (std::isnan(pair.mass)) {
    return SecondaryVertexCut::kNoStart;
  }
  if (!(gapAcross(pair.gapZ, pair.cotTheta) <= channel.maxGapZ)) {
    return SecondaryVertexCut::kGapZ;
  }
  if (!(pair.qT <= channel.maxQT)) {
    return SecondaryVertexCut::kQT;
  }
  if (pair.flight < -behindNSigma) {
    return SecondaryVertexCut::kBehind;
  }
  if (!(std::abs(pair.mass - channel.mass) <= channel.massWindow)) {
    return SecondaryVertexCut::kMass;
  }
  return SecondaryVertexCut::kPassed;
}

/// Cascade candidate \a cascade's legs at its start, from \a daughters into
/// \a candidate (its start for the fit too): the composite's legs and its
/// own track; none where that track's refit failed. The mass and qT in
/// double, as `startPair`'s.
template <DetectorLayout Det>
void startCascade(CascadeCandidate& cascade, DecayCandidate& candidate, std::span<const DecayHypothesis> hypotheses, const DaughterSource<Det>& daughters, std::uint32_t points)
{
  if (daughters.table->view().status[static_cast<std::uint32_t>(cascade.eBachelor)] != PropagationStatus::kOk) {
    return;
  }
  static_cast<void>(startDecayCandidate(candidate, hypotheses, daughters, points));
  if (candidate.start.size() < 2U) {
    return;
  }
  cascade.started = true;
  const auto legs = candidateDaughters(candidate, daughters);
  cascade.cascadeStart = candidate.start[0];
  cascade.compositeStart = candidate.start[1];
  const auto a = momentumAt(legs[0], cascade.compositeStart);
  const auto b = momentumAt(legs[1], cascade.compositeStart);
  cascade.pComposite = {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
  cascade.pBachelor = momentumAt(legs[2], cascade.cascadeStart);
  const auto& pComposite = cascade.pComposite;
  const auto& pBachelor = cascade.pBachelor;
  const Vec3D pCascade{pComposite[0] + pBachelor[0], pComposite[1] + pBachelor[1], pComposite[2] + pBachelor[2]};
  const auto& hypothesis = hypotheses[cascade.channel];
  const double mComposite = hypotheses[hypothesis.composites[0]].massGeV;
  const double mBachelor = massOf(hypothesis.species[0]);
  const double energy = std::sqrt(dotOf(pComposite, pComposite) + (mComposite * mComposite)) + std::sqrt(dotOf(pBachelor, pBachelor) + (mBachelor * mBachelor));
  cascade.mass = static_cast<float>(std::sqrt(std::max((energy * energy) - dotOf(pCascade, pCascade), 0.)));
  const double pc = std::sqrt(dotOf(pCascade, pCascade));
  if (pc > 0.) {
    const double along = dotOf(pBachelor, pCascade) / pc;
    cascade.qT = static_cast<float>(std::sqrt(std::max(dotOf(pBachelor, pBachelor) - (along * along), 0.)));
  }
}

/// Whether cascade candidate \a cascade is fitted (`SecondaryVertexCut::
/// kPassed`) or why not, under its channel's cuts \a channel: a start, its
/// own track's Armenteros qT bound, the mass window.
[[nodiscard]] inline SecondaryVertexCut cascadeCut(const CascadeCandidate& cascade, const SecondaryChannelCuts& channel)
{
  if (std::isnan(cascade.mass)) {
    return SecondaryVertexCut::kNoStart;
  }
  if (!(cascade.qT <= channel.maxQT)) {
    return SecondaryVertexCut::kQT;
  }
  if (!(std::abs(cascade.mass - channel.mass) <= channel.massWindow)) {
    return SecondaryVertexCut::kMass;
  }
  return SecondaryVertexCut::kPassed;
}

/// Seed \a seed's legs at their helices' closest approach, from its entries
/// in \a daughters, under its kind's \a masses (positive, negative) [GeV]:
/// the approach, the legs' momenta there, the mass and Armenteros qT in
/// double, as `startPair`'s; none where a leg's refit failed.
template <DetectorLayout Det>
void startSeed(SeedCandidate& seed, const std::array<double, 2>& masses, const DaughterSource<Det>& daughters)
{
  const auto entries = daughters.table->view();
  if (entries.status[static_cast<std::uint32_t>(seed.ePositive)] != PropagationStatus::kOk || entries.status[static_cast<std::uint32_t>(seed.eNegative)] != PropagationStatus::kOk) {
    return;
  }
  const std::array<DecayDaughter, 2> legs{daughterOf(daughters, static_cast<std::uint32_t>(seed.ePositive)), daughterOf(daughters, static_cast<std::uint32_t>(seed.eNegative))};
  const auto entryOf = [](const DecayDaughter& daughter) { return decay_fit_detail::StartEntry{.state = &daughter.innermost, .surface = &daughter.surface, .propagator = &daughter.propagator}; };
  seed.approach = decay_fit_detail::approachOf(entryOf(legs[0]), entryOf(legs[1]));
  if (!seed.approach.found) {
    return;
  }
  seed.gapZ = static_cast<float>(seed.approach.gapZ);
  for (std::uint32_t slot = 0; slot < 2U; ++slot) {
    const Scalar theta = legs[slot].innermost.theta();
    seed.cotTheta[slot] = std::cos(theta) / std::sin(theta);
  }
  const auto& start = seed.approach.start;
  seed.spread = startSpread(legs[0], legs[1], start);
  seed.pPositive = momentumAt(legs[0], start);
  seed.pNegative = momentumAt(legs[1], start);
  const auto& a = seed.pPositive;
  const auto& b = seed.pNegative;
  const Vec3D total{a[0] + b[0], a[1] + b[1], a[2] + b[2]};
  const double energy = std::sqrt(dotOf(a, a) + (masses[0] * masses[0])) + std::sqrt(dotOf(b, b) + (masses[1] * masses[1]));
  seed.mass = static_cast<float>(std::sqrt(std::max((energy * energy) - dotOf(total, total), 0.)));
  const double p = std::sqrt(dotOf(total, total));
  if (p > 0.) {
    const double along = dotOf(a, total) / p;
    seed.qT = static_cast<float>(std::sqrt(std::max(dotOf(a, a) - (along * along), 0.)));
  }
}

/// Whether three-body channel cuts \a channel take seed \a seed
/// (`SecondaryVertexCut::kPassed`) or the first it fails: a start, its legs'
/// z gap across them, its qT bound, its mass bound (from above alone: its
/// threshold bounds it below).
[[nodiscard]] inline SecondaryVertexCut seedCut(const SeedCandidate& seed, const SecondaryChannelCuts& channel)
{
  if (std::isnan(seed.mass)) {
    return SecondaryVertexCut::kNoStart;
  }
  if (!(gapAcross(seed.gapZ, seed.cotTheta) <= channel.maxGapZ)) {
    return SecondaryVertexCut::kGapZ;
  }
  if (!(seed.qT <= channel.seedMaxQT)) {
    return SecondaryVertexCut::kQT;
  }
  if (!(seed.mass <= channel.seedMaxMass)) {
    return SecondaryVertexCut::kMass;
  }
  return SecondaryVertexCut::kPassed;
}

/// Three-body candidate \a candidate's third track at its seed's start,
/// from its entry in \a daughters, the three of \a masses [GeV]: its
/// momentum there, the three's mass and its Armenteros qT against their
/// momentum, in double as `startPair`'s; none where its refit failed.
template <DetectorLayout Det>
void startThreeBody(ThreeBodyCandidate& candidate, const std::array<double, 3>& masses, const DaughterSource<Det>& daughters)
{
  if (daughters.table->view().status[static_cast<std::uint32_t>(candidate.eThird)] != PropagationStatus::kOk) {
    return;
  }
  const auto& seed = *candidate.seed;
  candidate.pThird = momentumAt(daughterOf(daughters, static_cast<std::uint32_t>(candidate.eThird)), seed.start);
  const std::array<const Vec3D*, 3> p{&seed.pPositive, &seed.pNegative, &candidate.pThird};
  Vec3D total{};
  double energy = 0.;
  for (std::uint32_t k = 0; k < 3U; ++k) {
    for (std::uint32_t c = 0; c < 3U; ++c) {
      total[c] += (*p[k])[c];
    }
    energy += std::sqrt(dotOf(*p[k], *p[k]) + (masses[k] * masses[k]));
  }
  candidate.mass = static_cast<float>(std::sqrt(std::max((energy * energy) - dotOf(total, total), 0.)));
  const double momentum = std::sqrt(dotOf(total, total));
  if (momentum > 0.) {
    const double along = dotOf(candidate.pThird, total) / momentum;
    candidate.qT = static_cast<float>(std::sqrt(std::max(dotOf(candidate.pThird, candidate.pThird) - (along * along), 0.)));
  }
}

/// Whether three-body candidate \a candidate is fitted
/// (`SecondaryVertexCut::kPassed`) or why not, under its channel's cuts
/// \a channel: a start, its third track's qT bound, its start not behind
/// every shared point by more than \a behindNSigma (`startFlight`: a
/// decay's start lies ahead of its own vertex; one without a point or a
/// spread is not refused), its mass at most the window above the mother's
/// (below, the three's masses bound it).
[[nodiscard]] inline SecondaryVertexCut threeBodyCut(const ThreeBodyCandidate& candidate, const SecondaryChannelCuts& channel, Scalar behindNSigma)
{
  if (std::isnan(candidate.mass)) {
    return SecondaryVertexCut::kNoStart;
  }
  if (!(candidate.qT <= channel.maxQT)) {
    return SecondaryVertexCut::kQT;
  }
  if (candidate.flight < -behindNSigma) {
    return SecondaryVertexCut::kBehind;
  }
  if (!(candidate.mass - channel.mass <= channel.massWindow)) {
    return SecondaryVertexCut::kMass;
  }
  return SecondaryVertexCut::kPassed;
}

/// The leaves of \a candidate, fitted into \a result (converged), whose
/// first measurement lies behind their vertex in the fit (`planeAhead`: the
/// fit carried them forward to it); a decay's own lie before it.
template <DetectorLayout Det>
[[nodiscard]] std::int32_t leavesAhead(const DecayCandidate& candidate, std::span<const DecayHypothesis> hypotheses, const DaughterSource<Det>& source, const DecayCandidateResult& result)
{
  const auto tree = expandHypothesis(hypotheses, candidate.hypothesis);
  const auto daughters = candidateDaughters(candidate, source);
  std::int32_t ahead = 0;
  for (std::uint32_t i = 0; i < daughters.size(); ++i) {
    const auto& vertex = result.fit.vertices[static_cast<std::uint32_t>(tree.topology.vertexOfDaughter(i))];
    const auto& daughter = daughters[i];
    const auto plane = perigeePlaneOf(daughter.propagator, daughter.innermost, daughter.surface, static_cast<Scalar>(vertex[0]), static_cast<Scalar>(vertex[1]));
    ahead += detail::hypothesis::planeAhead(daughter.innermost, daughter.surface, plane) ? 1 : 0;
  }
  return ahead;
}

/// The secondary vertexing's fits' arrays on the host (SecondaryVertexFit.h's
/// `SecondaryFitView`): per hypothesis of \a hypotheses its channel for the
/// fit, per entry of \a daughters' table its state, plane and species, the
/// table's species and mixtures, per group of \a groups its point, \a points,
/// the field. What `fitSecondary` reads on the host and a device fitter
/// uploads; from \a pool.
template <DetectorLayout Det>
class SecondaryFitArrays
{
 public:
  SecondaryFitArrays(std::span<const DecayHypothesis> hypotheses, const DaughterSource<Det>& daughters, const SecondaryVertexGroups& groups, std::span<const MeasuredPoint> points, std::pmr::memory_resource& pool)
    : mChannels(&pool), mVariants(&pool), mEntries(&pool), mPoints(points), mGroupPoints(groups.point), mDaughters(&daughters)
  {
    for (std::uint32_t h = 0; h < hypotheses.size(); ++h) {
      mChannels.push_back(secondaryFitChannel(hypotheses, h));
      mVariants.push_back(hypotheses[h].variant);
    }
    const auto& table = *daughters.table;
    const auto view = table.view();
    mEntries.resize(table.size());
    for (std::uint32_t e = 0; e < table.size(); ++e) {
      mEntries[e] = {.state = view.state[e], .plane = daughters.innermostPlane(view.track[e]), .mixture = view.mixture[e], .species = view.species[e]};
    }
  }

  [[nodiscard]] SecondaryFitView view() const
  {
    return {.channels = mChannels.data(), .entries = mEntries.data(), .species = mDaughters->table->species().data(), .mixtures = mDaughters->table->mixtures().data(), .groupPoints = mGroupPoints.data(), .points = mPoints.data(), .propagator = mDaughters->propagator};
  }
  [[nodiscard]] std::span<const SecondaryFitChannel> channels() const { return mChannels; }
  [[nodiscard]] std::span<const SecondaryFitEntry> entries() const { return mEntries; }
  [[nodiscard]] std::span<const MeasuredPoint> points() const { return mPoints; }
  [[nodiscard]] std::span<const std::int32_t> groupPoints() const { return mGroupPoints; }
  [[nodiscard]] DecayFitVariant variant(std::uint32_t hypothesis) const { return mVariants[hypothesis]; }
  [[nodiscard]] const DaughterSource<Det>& daughters() const { return *mDaughters; }

 private:
  BoundedVector<SecondaryFitChannel> mChannels;
  BoundedVector<DecayFitVariant> mVariants;
  BoundedVector<SecondaryFitEntry> mEntries;
  std::span<const MeasuredPoint> mPoints;
  std::span<const std::int32_t> mGroupPoints;
  const DaughterSource<Det>* mDaughters = nullptr;
};

/// \a candidate's fit input: its channel and entries, its start, the groups
/// [\a from, \a to) it may point at.
[[nodiscard]] inline SecondaryFitInput secondaryFitInput(const DecayCandidate& candidate, std::uint32_t from, std::uint32_t to)
{
  SecondaryFitInput input{.entries = candidate.entries, .start = candidate.start, .channel = candidate.hypothesis, .from = from, .to = to};
  return input;
}

/// \a input fitted on the host into \a out (`fitSecondary`) under its
/// hypothesis's variant and its tree's shape, its own rows in \a rows, the
/// workspace from \a workspace.
template <DetectorLayout Det>
void fitSecondaryHost(const SecondaryFitArrays<Det>& arrays, const SecondaryFitInput& input, const SecondaryFitRows& rows, WorkspaceBuffer& workspace, SecondaryFitOutput& out)
{
  const auto view = withRows(arrays.view(), rows);
  const auto& material = arrays.daughters().geometry->material();
  withDecayFitVariant(arrays.variant(input.channel), [&](auto variant) {
    withDecayShape<kSecondaryFitShapes>(arrays.channels()[input.channel].tree.shape(), [&](auto shape) {
      const auto bytes = secondaryFitWorkspace<Det, decltype(variant)::value, decltype(shape)::value>(view, input, material);
      fitSecondary<Det, decltype(variant)::value, decltype(shape)::value>(view, input, material, workspace.take(bytes), out);
    });
  });
}

/// The host's fits: each candidate on its slice's thread as it passes its
/// cuts.
template <DetectorLayout Det>
struct HostSecondaryFitter {
  static constexpr bool kBatched = false;
  const SecondaryFitArrays<Det>* arrays = nullptr;
  void fit(const SecondaryFitInput& input, const SecondaryFitRows& rows, WorkspaceBuffer& workspace, SecondaryFitOutput& out) const { fitSecondaryHost(*arrays, input, rows, workspace, out); }
};

/// A device's fits (DeviceSecondaryVertexFitter.h): a batch's candidates
/// together after its cuts, under the channels' one variant, their trees of
/// one shape (a batch's are pairs, cascades or three-body decays); a batch as
/// many slices as fill one launch (`room`).
template <DetectorLayout Det, typename Device>
struct DeviceSecondaryFitter {
  static constexpr bool kBatched = true;
  using DeviceType = Device;
  Device* device = nullptr;
  const SecondaryFitArrays<Det>* arrays = nullptr;
  DecayFitVariant variant = DecayFitVariant::kFull;
  std::size_t room = 0U;           ///< the device's `launchRoom`
  Device::Timing* total = nullptr; ///< where the fits' times add up, if given
  /// \a input's workspace [bytes], its own rows in \a rows, sized on the
  /// host (`secondaryFitWorkspace`).
  [[nodiscard]] std::uint64_t workspace(const SecondaryFitInput& input, const SecondaryFitRows& rows) const
  {
    return withDecayFitVariant(variant, [&](auto one) {
      return withDecayShape<kSecondaryFitShapes>(shapeOf(input), [&](auto shape) { return static_cast<std::uint64_t>(secondaryFitWorkspace<Det, decltype(one)::value, decltype(shape)::value>(withRows(arrays->view(), rows), input, arrays->daughters().geometry->material())); });
    });
  }
  /// \a inputs, their own rows in \a rows, of \a workspaces bytes each,
  /// into \a outputs; std::runtime_error where the device cannot hold them,
  /// std::invalid_argument for trees of more than one shape.
  void fit(std::span<const SecondaryFitInput> inputs, const SecondaryFitRows& rows, std::span<const std::uint64_t> workspaces, std::span<SecondaryFitOutput> outputs) const
  {
    if (inputs.empty()) {
      return;
    }
    const auto shape = shapeOf(inputs[0]);
    for (const auto& input : inputs) {
      if (shapeOf(input) != shape) {
        throw std::invalid_argument("secondary vertexing on a device: one launch's trees of more than one shape");
      }
    }
    typename Device::Timing timing;
    if (!device->fit(variant, shape, inputs, rows, workspaces, outputs, timing)) {
      throw std::runtime_error("secondary vertexing: the device cannot hold a batch's candidates");
    }
    if (total != nullptr) {
      total->uploadSeconds += timing.uploadSeconds;
      total->fitSeconds += timing.fitSeconds;
      total->downloadSeconds += timing.downloadSeconds;
      total->launches += timing.launches;
      total->peakBytes = std::max(total->peakBytes, timing.peakBytes);
    }
  }
  [[nodiscard]] DecayShape shapeOf(const SecondaryFitInput& input) const { return arrays->channels()[input.channel].tree.shape(); }
};

namespace secondary_vertexing_detail
{

/// `runSecondaryVertexing` with \a fitter's fits (`HostSecondaryFitter`,
/// `DeviceSecondaryFitter`).
template <DetectorLayout Det, SecondaryVertexSink Sink, typename Fitter>
[[nodiscard]] SecondaryVertexReport run(const DaughterSource<Det>& daughters, const SecondaryVertexGroups& groups, std::span<const MeasuredPoint> points, std::span<const SecondaryVertexChannel> channels,
                                        const SecondaryVertexSettings& settings, detail::TaskArena& arena, std::pmr::memory_resource& pool, const Fitter& fitter, Sink& sink)
{
  using Clock = std::chrono::steady_clock;
  const auto secondsSince = [](Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); };
  constexpr auto kCuts = static_cast<std::size_t>(SecondaryVertexCut::kCount);
  const auto hypotheses = secondaryVertexHypotheses(channels);
  const std::span<const DecayHypothesis> all{hypotheses};
  const auto& table = *daughters.table;
  if (daughters.trackTimes.size() + 1U != daughters.trackOffsets.size()) {
    throw std::invalid_argument("secondary vertexing: not one time box per track");
  }
  const auto nPoints = static_cast<std::uint32_t>(points.size());
  const auto nGroups = groups.groups();
  const auto nChannels = static_cast<std::uint32_t>(channels.size());
  const auto cuts = secondaryVertexCuts(channels, settings);
  SecondaryVertexReport report;
  // The pair channels; per channel the cascade channels that take it as
  // their composite, by the charge of their own track (0 positive, 1
  // negative), in channel order.
  std::vector<std::uint32_t> pairChannels;
  std::vector<std::array<std::vector<std::uint32_t>, 2>> takers(nChannels);
  // The seed kinds: the species pairs of the three-body channels' first two
  // tracks, each with its channels (bit k of a seed's `channels` is its k-th)
  // and those of each third-track charge (0 positive, 1 negative) as bits.
  struct SeedKind {
    Species positive = Species::kPion;
    Species negative = Species::kPion;
    std::array<double, 2> masses{}; ///< [GeV]
    std::vector<std::uint32_t> channels;
    std::array<std::uint32_t, 2> byCharge{};
  };
  std::vector<SeedKind> seedKinds;
  for (std::uint32_t c = 0; c < nChannels; ++c) {
    const auto& h = channels[c].hypothesis;
    if (channels[c].pair()) {
      pairChannels.push_back(c);
    } else if (channels[c].cascade()) {
      takers[h.composites[0]][h.charges[0] > 0 ? 0 : 1].push_back(c);
    } else if (channels[c].threeBody()) {
      auto kind = std::ranges::find_if(seedKinds, [&](const SeedKind& k) { return k.positive == h.species[0] && k.negative == h.species[1]; });
      if (kind == seedKinds.end()) {
        seedKinds.push_back({.positive = h.species[0], .negative = h.species[1], .masses = {massOf(h.species[0]), massOf(h.species[1])}, .channels = {}, .byCharge = {}});
        kind = seedKinds.end() - 1;
      }
      if (kind->channels.size() >= 32U) {
        throw std::invalid_argument("secondary vertexing: more than 32 three-body channels of one seed kind");
      }
      kind->byCharge[h.charges[2] > 0 ? 0 : 1] |= 1U << static_cast<std::uint32_t>(kind->channels.size());
      kind->channels.push_back(c);
    } else {
      throw std::invalid_argument("secondary vertexing: a channel of no topology (a pair, a cascade, a three-body decay)");
    }
  }
  const auto entryOf = [&](std::uint32_t track, Species species) { return table.entryOf(track, static_cast<std::uint8_t>(table.speciesIndex(species))); };

  // A slice: up to kSecondaryVertexSlice partners [begin, end) (indices into
  // the groups' members) of one track in one group: of a positive, of a
  // composite and one charge of its takers' own tracks, or of a seed and one
  // charge of its channels' third tracks.
  struct Slice {
    std::uint32_t owner = 0U; ///< the positive's index into the members, or the composite's or the seed's rank
    std::uint32_t group = 0U;
    std::uint32_t begin = 0U;
    std::uint32_t end = 0U;
    std::uint32_t charge = 0U; ///< a composite's or a seed's: the further track's charge (0 positive, 1 negative)
  };
  const auto addSlices = [](BoundedVector<Slice>& slices, std::uint32_t owner, std::uint32_t group, std::pair<std::uint32_t, std::uint32_t> partners, std::uint32_t charge) {
    for (auto at = partners.first; at < partners.second; at += kSecondaryVertexSlice) {
      slices.push_back({.owner = owner, .group = group, .begin = at, .end = std::min(partners.second, at + kSecondaryVertexSlice), .charge = charge});
    }
  };
  // What a slice counted: its candidates by cut, its converged fits, its
  // composites by `compositeCut`.
  struct SliceCounts {
    std::array<std::uint64_t, kCuts> cuts{};
    std::uint64_t converged = 0U;
    std::array<std::uint64_t, static_cast<std::size_t>(CompositeCut::kCount)> compositeCuts{};
    std::uint64_t seeds = 0U;
    std::uint64_t seedsKept = 0U;
    std::uint64_t launchBytes = 0U; ///< a batched fitter's: its survivors' share of a launch
    std::uint64_t withRows = 0U;    ///< converged cascades with own rows found
    std::uint64_t tracked = 0U;     ///< and fitted with them
  };
  // The slices of a stage, each worked on by one thread (`work(slice, slot,
  // counts, workspace)`), the per-slot arrays grown first (`grow(n)`), then
  // each handed on in slice order: the sink's `endSlice(slot)`, its counts
  // added up, `afterSlice(slot)`. On the host a slice is handed on as soon
  // as it and every earlier one are done, while later ones are worked on,
  // kSecondaryVertexSlicesInFlight slots. With a batched fitter the slices
  // are cut kSecondaryVertexCutSlices at a time until their survivors' share
  // of a launch reaches the device's room, fitted together (`fitBatched(n,
  // counts)`) and handed on, a slice's slot its rank in the batch.
  const auto runSlices = [&](std::span<const Slice> slices, const auto& grow, const auto& work, [[maybe_unused]] const auto& fitBatched, const auto& afterSlice, std::array<std::uint64_t, kCuts>& cutCounts, std::uint64_t& converged, double& seconds) {
    const auto start = Clock::now();
    BoundedVector<SliceCounts> counts(&pool);
    const auto total = static_cast<std::uint32_t>(slices.size());
    const auto handOn = [&](std::uint32_t slot) {
      const auto handOnStart = Clock::now();
      sink.endSlice(slot);
      const auto& slice = counts[slot];
      for (std::size_t r = 0; r < kCuts; ++r) {
        cutCounts[r] += slice.cuts[r];
      }
      converged += slice.converged;
      report.cascadesWithRows += slice.withRows;
      report.cascadesTracked += slice.tracked;
      for (std::size_t r = 0; r < report.compositeCuts.size(); ++r) {
        report.compositeCuts[r] += slice.compositeCuts[r];
      }
      report.seeds += slice.seeds;
      report.seedsKept += slice.seedsKept;
      afterSlice(slot);
      report.handOnSeconds += secondsSince(handOnStart);
    };
    if constexpr (Fitter::kBatched) {
      for (std::uint32_t batch = 0; batch < total;) {
        std::uint32_t nSlices = 0U;
        std::uint64_t launchBytes = 0U;
        for (bool more = true; more;) {
          const auto chunkBegin = nSlices;
          const auto chunkEnd = std::min(chunkBegin + kSecondaryVertexCutSlices, total - batch);
          grow(chunkEnd);
          while (counts.size() < chunkEnd) {
            counts.push_back(SliceCounts{});
          }
          o2::gtrk::detail::parallelFor(arena, chunkBegin, chunkEnd, 1U, [&](std::uint32_t begin, std::uint32_t end) {
            WorkspaceBuffer workspace;
            for (auto s = begin; s < end; ++s) {
              counts[s] = SliceCounts{};
              work(slices[batch + s], s, counts[s], workspace);
            }
          });
          for (auto s = chunkBegin; s < chunkEnd; ++s) {
            launchBytes += counts[s].launchBytes;
          }
          nSlices = chunkEnd;
          more = batch + nSlices < total && launchBytes < fitter.room;
        }
        sink.beginSlices(nSlices);
        fitBatched(nSlices, std::span<SliceCounts>{counts});
        for (std::uint32_t s = 0; s < nSlices; ++s) {
          handOn(s);
        }
        batch += nSlices;
      }
    } else if (total > 0U) {
      const auto slots = std::min(total, kSecondaryVertexSlicesInFlight);
      grow(slots);
      counts.resize(slots);
      sink.beginSlices(slots);
      std::vector<WorkspaceBuffer> workspaces(static_cast<std::size_t>(arena.maxConcurrency()));
      o2::gtrk::detail::parallelInOrder(
        arena, total, slots,
        [&](std::uint32_t item, std::uint32_t slot) {
          counts[slot] = SliceCounts{};
          work(slices[item], slot, counts[slot], workspaces[static_cast<std::uint32_t>(o2::gtrk::detail::currentArenaThreadIndex())]);
        },
        [&](std::uint32_t /*item*/, std::uint32_t slot) { handOn(slot); });
    }
    seconds += secondsSince(start);
  };
  // A batched fitter's slices: every slice's survivors (each a candidate kept
  // with its fit's input) fitted together, then each slice's taken on by the
  // threads (`after(rank, counts, survivor, output, workspace)`).
  const auto fitBatch = [&]([[maybe_unused]] auto& survivors, [[maybe_unused]] std::uint32_t nSlices, [[maybe_unused]] std::span<SliceCounts> counts, [[maybe_unused]] const auto& after) {
    if constexpr (Fitter::kBatched) {
      BoundedVector<std::uint32_t> offsets(std::size_t{nSlices} + 1U, 0U, &pool);
      for (std::uint32_t s = 0; s < nSlices; ++s) {
        offsets[s + 1U] = offsets[s] + static_cast<std::uint32_t>(survivors[s].size());
      }
      BoundedVector<SecondaryFitInput> inputs(offsets[nSlices], SecondaryFitInput{}, &pool);
      BoundedVector<std::uint64_t> workspaces(offsets[nSlices], 0U, &pool);
      BoundedVector<SecondaryFitOutput> outputs(offsets[nSlices], SecondaryFitOutput{}, &pool);
      for (std::uint32_t s = 0; s < nSlices; ++s) {
        for (std::uint32_t k = 0; k < survivors[s].size(); ++k) {
          inputs[offsets[s] + k] = survivors[s][k].input;
          workspaces[offsets[s] + k] = survivors[s][k].workspace;
        }
      }
      fitter.fit(std::span<const SecondaryFitInput>{inputs}, {}, std::span<const std::uint64_t>{workspaces}, std::span<SecondaryFitOutput>{outputs});
      o2::gtrk::detail::parallelFor(arena, 0U, nSlices, 1U, [&](std::uint32_t begin, std::uint32_t end) {
        WorkspaceBuffer workspace;
        for (auto s = begin; s < end; ++s) {
          for (std::uint32_t k = 0; k < survivors[s].size(); ++k) {
            after(s, counts[s], survivors[s][k], outputs[offsets[s] + k], workspace);
          }
          survivors[s].clear();
        }
      });
    }
  };

  report.status = guardOutOfMemory([&] {
    // The pairs: per group, each positive with its partners, every pair under
    // each pair channel; the composites taken per slice, ranked in slice
    // order.
    BoundedVector<Slice> slices(&pool);
    for (std::uint32_t g = 0; g < nGroups; ++g) {
      const auto [positiveBegin, positiveEnd] = groups.formedWith(g, 0U, g);
      for (auto at = positiveBegin; at < positiveEnd; ++at) {
        addSlices(slices, at, g, groups.formedWith(g, 1U, groups.first[groups.members[at]]), 0U);
      }
    }
    BoundedVector<SecondaryComposite> composites(&pool);
    BoundedVector<BoundedVector<SecondaryComposite>> compositesInSlice(&pool);
    BoundedVector<SecondarySeed> seeds(&pool);
    BoundedVector<BoundedVector<SecondarySeed>> seedsInSlice(&pool);
    struct PairSurvivor {
      PairCandidate pair;
      DecayCandidate decay;
      SecondaryFitInput input;
      std::uint64_t workspace = 0U; ///< its fit's [bytes]
    };
    BoundedVector<BoundedVector<PairSurvivor>> pairSurvivors(&pool);
    const auto growPairs = [&](std::uint32_t n) {
      while (compositesInSlice.size() < n) {
        compositesInSlice.emplace_back();
        seedsInSlice.emplace_back();
      }
      while (Fitter::kBatched && pairSurvivors.size() < n) {
        pairSurvivors.emplace_back();
      }
    };
    // A fitted pair: its point, whether a cascade takes it, the sink.
    const auto afterPair = [&](std::uint32_t rank, SliceCounts& counts, const PairCandidate& pair, DecayCandidate& decay, const SecondaryFitOutput& output) {
      decay.point = output.chosen == kNoSecondaryGroup ? -1 : groups.point[output.chosen];
      const auto& result = output.result;
      PairFit fit{.chosen = output.chosen, .ahead = output.ahead, .composite = false};
      const bool converged = result.fit.status == VertexFitStatus::kOk;
      if (converged && !(takers[pair.channel][0].empty() && takers[pair.channel][1].empty())) {
        const auto cut = compositeCut(result, fit.ahead, cuts.channels[pair.channel], cuts);
        ++counts.compositeCuts[static_cast<std::size_t>(cut)];
        fit.composite = cut == CompositeCut::kTaken;
      }
      counts.converged += converged ? 1U : 0U;
      sink.pairFitted(rank, pair, decay, result, fit);
      if (fit.composite) {
        compositesInSlice[rank].push_back({.index = 0U, .channel = pair.channel, .positive = pair.positive, .negative = pair.negative, .ePositive = pair.ePositive, .eNegative = pair.eNegative, .sharedFirst = pair.group, .sharedEnd = pair.sharedEnd});
      }
    };
    const auto pairSlice = [&](const Slice& slice, std::uint32_t rank, SliceCounts& counts, WorkspaceBuffer& workspace) {
      const auto positive = groups.members[slice.owner];
      compositesInSlice[rank].clear();
      seedsInSlice[rank].clear();
      for (auto at = slice.begin; at < slice.end; ++at) {
        const auto negative = groups.members[at];
        // The pair under each seed kind: kept where some channel of the kind
        // takes it (`seedCut`).
        for (std::uint32_t k = 0; k < seedKinds.size(); ++k) {
          const auto& kind = seedKinds[k];
          SeedCandidate seed{.group = slice.group, .positive = positive, .negative = negative, .kind = k, .ePositive = entryOf(positive, kind.positive), .eNegative = entryOf(negative, kind.negative), .sharedEnd = std::min(groups.end[positive], groups.end[negative])};
          startSeed(seed, kind.masses, daughters);
          for (std::uint32_t bit = 0; bit < kind.channels.size(); ++bit) {
            seed.channels |= seedCut(seed, cuts.channels[kind.channels[bit]]) == SecondaryVertexCut::kPassed ? 1U << bit : 0U;
          }
          sink.seedCut(seed);
          ++counts.seeds;
          if (seed.channels != 0U) {
            ++counts.seedsKept;
            seedsInSlice[rank].push_back({.index = 0U, .kind = k, .positive = positive, .negative = negative, .ePositive = seed.ePositive, .eNegative = seed.eNegative, .sharedFirst = slice.group, .sharedEnd = seed.sharedEnd, .start = seed.approach.start, .spread = seed.spread, .pPositive = seed.pPositive, .pNegative = seed.pNegative, .channels = seed.channels});
          }
        }
        for (const auto c : pairChannels) {
          const auto& hypothesis = hypotheses[c];
          PairCandidate pair{.group = slice.group, .positive = positive, .negative = negative, .channel = c, .ePositive = entryOf(positive, hypothesis.species[0]), .eNegative = entryOf(negative, hypothesis.species[1]), .sharedEnd = std::min(groups.end[positive], groups.end[negative])};
          DecayCandidate decay{.hypothesis = static_cast<std::uint16_t>(c), .point = -1, .entries = {}, .start = {}};
          decay.entries.push_back(static_cast<std::uint32_t>(pair.ePositive));
          decay.entries.push_back(static_cast<std::uint32_t>(pair.eNegative));
          startPair(pair, decay, all, daughters, nPoints);
          if (!std::isnan(pair.mass)) {
            const auto& a = pair.pPositive;
            const auto& b = pair.pNegative;
            pair.flight = startFlight(pair.approach.start, pair.spread, {a[0] + b[0], a[1] + b[1], a[2] + b[2]}, groups, points, pair.group, pair.sharedEnd);
          }
          pair.cut = pairCut(pair, cuts.channels[c], cuts.behindNSigma);
          sink.pairCut(pair);
          ++counts.cuts[static_cast<std::size_t>(pair.cut)];
          if (pair.cut != SecondaryVertexCut::kPassed) {
            continue;
          }
          const auto input = secondaryFitInput(decay, pair.group, pair.sharedEnd);
          if constexpr (Fitter::kBatched) {
            const auto bytes = fitter.workspace(input, {});
            counts.launchBytes += Fitter::DeviceType::launchBytes(bytes);
            pairSurvivors[rank].push_back({.pair = pair, .decay = decay, .input = input, .workspace = bytes});
          } else {
            SecondaryFitOutput output;
            fitter.fit(input, {}, workspace, output);
            afterPair(rank, counts, pair, decay, output);
          }
        }
      }
    };
    const auto fitPairs = [&](std::uint32_t nSlices, std::span<SliceCounts> counts) {
      fitBatch(pairSurvivors, nSlices, counts, [&](std::uint32_t rank, SliceCounts& sliceCounts, PairSurvivor& survivor, const SecondaryFitOutput& output, WorkspaceBuffer&) { afterPair(rank, sliceCounts, survivor.pair, survivor.decay, output); });
    };
    const auto rankComposites = [&](std::uint32_t rank) {
      for (auto composite : compositesInSlice[rank]) {
        composite.index = static_cast<std::uint32_t>(composites.size());
        composites.push_back(composite);
      }
      for (auto seed : seedsInSlice[rank]) {
        if (seeds.size() == std::numeric_limits<std::uint32_t>::max()) {
          throw std::overflow_error("secondary vertexing: more seeds than an index holds");
        }
        seed.index = static_cast<std::uint32_t>(seeds.size());
        seeds.push_back(seed);
      }
    };
    runSlices(std::span<const Slice>{slices}, growPairs, pairSlice, fitPairs, rankComposites, report.pairCuts, report.pairsConverged, report.pairSeconds);

    // The cascades: each composite with the tracks of its groups of each
    // charge its takers want, each in the first group it shares with the
    // composite's tracks, under each taker of that charge.
    slices.clear();
    for (const auto& composite : composites) {
      for (std::uint32_t charge = 0; charge < 2U; ++charge) {
        if (takers[composite.channel][charge].empty()) {
          continue;
        }
        for (auto common = composite.sharedFirst; common < composite.sharedEnd; ++common) {
          addSlices(slices, composite.index, common, groups.formedWith(common, charge, composite.sharedFirst), charge);
        }
      }
    }
    // A converged cascade's own rows (see the file's comment): searched from
    // its fit in its three tracks' time boxes intersected (none where they do
    // not meet), never one of their rows.
    const MotherSearch<Det> motherSearch(*daughters.frame, *daughters.geometry, static_cast<double>(settings.motherNSigma));
    const auto fieldScale = daughters.propagator.template fieldScale<double>();
    const auto fitChannels = fitter.arrays->channels();
    const auto searchRows = [&](const CascadeCandidate& cascade, const SecondaryFitOutput& output) {
      MotherRows<Det> found;
      const auto& composite = *cascade.composite;
      const std::array<std::uint32_t, 3> own{composite.positive, composite.negative, cascade.bachelor};
      TimeEstPS box = daughters.trackTimes[own[0]];
      for (std::uint32_t k = 1; k < own.size(); ++k) {
        if (!box.isCompatible(daughters.trackTimes[own[k]])) {
          return found;
        }
        box += daughters.trackTimes[own[k]];
      }
      const auto& channel = fitChannels[cascade.channel];
      const auto start = motherStateAt<kCascadeShape>(output.result.fit, channel.tree.topology, 0, fieldScale);
      if (!start.found) {
        return found;
      }
      auto propagator = daughters.propagator;
      propagator.massGeV = static_cast<Scalar>(channel.massGeV);
      const auto ownRow = [&](std::uint32_t row) {
        return std::ranges::any_of(own, [&](std::uint32_t t) {
          const auto references = daughters.references.subspan(daughters.trackOffsets[t], daughters.trackOffsets[t + 1U] - daughters.trackOffsets[t]);
          return std::ranges::any_of(references, [&](const auto& reference) { return reference.row == row; });
        });
      };
      return motherSearch.search(start, propagator, box, ownRow);
    };
    // \a found's rows as the fit takes them, appended to \a planes,
    // \a positions and \a covariance.
    const auto appendRows = [&](const MotherRows<Det>& found, auto& planes, auto& positions, auto& covariance) {
      for (const auto row : found.rows) {
        const auto m = daughters.frame->measurement(row);
        planes.push_back(daughters.geometry->planeOf(m));
        positions.push_back(Vec2D{m.loc0, m.loc1});
        covariance.push_back(Vec3D{m.varLoc0, m.covLoc01, m.varLoc1});
      }
    };
    // The fit with \a rows rows from \a firstRow.
    const auto trackedInput = [&](SecondaryFitInput input, std::uint32_t firstRow, std::uint32_t rows) {
      input.firstRow = firstRow;
      input.rows = rows;
      return input;
    };
    // A fitted cascade: the fit kept -- with its own rows where that fit
    // converged --, its point, the sink (with the slice's workspace for the
    // sink's own fits).
    const auto afterCascade = [&](std::uint32_t rank, SliceCounts& counts, const CascadeCandidate& cascade, DecayCandidate& decay, const SecondaryFitOutput& output, const MotherRows<Det>& found, const SecondaryFitOutput* tracked,
                                  WorkspaceBuffer& workspace) {
      counts.converged += output.result.fit.status == VertexFitStatus::kOk ? 1U : 0U;
      CascadeFit fit{.chosen = output.chosen, .ahead = output.ahead, .layers = found.layers};
      const SecondaryFitOutput* kept = &output;
      if (tracked != nullptr) {
        ++counts.withRows;
        fit.rows = {found.rows.data(), found.rows.size()};
        fit.rowChi2 = {found.chi2.data(), found.chi2.size()};
        fit.trackedStatus = tracked->result.fit.status;
        if (tracked->result.fit.status == VertexFitStatus::kOk) {
          ++counts.tracked;
          kept = tracked;
          fit.chosen = tracked->chosen;
          fit.ahead = tracked->ahead;
          fit.untracked = &output.result;
        }
      }
      if (kept->pointing.found) {
        fit.pointChi2 = static_cast<float>(kept->pointing.chi2);
        fit.pointSigma = static_cast<float>(std::sqrt(kept->pointing.covariance[0]));
      }
      decay.point = kept->chosen == kNoSecondaryGroup ? -1 : groups.point[kept->chosen];
      sink.cascadeFitted(rank, cascade, decay, kept->result, fit, workspace);
    };
    struct CascadeSurvivor {
      CascadeCandidate cascade;
      DecayCandidate decay;
      SecondaryFitInput input;
      std::uint64_t workspace = 0U; ///< its fit's [bytes]
    };
    BoundedVector<BoundedVector<CascadeSurvivor>> cascadeSurvivors(&pool);
    const auto growCascades = [&](std::uint32_t n) {
      while (Fitter::kBatched && cascadeSurvivors.size() < n) {
        cascadeSurvivors.emplace_back();
      }
    };
    const auto cascadeSlice = [&](const Slice& slice, std::uint32_t rank, SliceCounts& counts, WorkspaceBuffer& workspace) {
      const auto& composite = composites[slice.owner];
      for (auto at = slice.begin; at < slice.end; ++at) {
        const auto bachelor = groups.members[at];
        if (bachelor == composite.positive || bachelor == composite.negative) {
          continue;
        }
        for (const auto c : takers[composite.channel][slice.charge]) {
          if (!sink.sampleCascade(composite, bachelor, c)) {
            continue;
          }
          const auto& hypothesis = hypotheses[c];
          CascadeCandidate cascade{.composite = &composite, .bachelor = bachelor, .channel = c, .eBachelor = entryOf(bachelor, hypothesis.species[0]), .group = slice.group, .sharedEnd = std::min(composite.sharedEnd, groups.end[bachelor])};
          DecayCandidate decay{.hypothesis = static_cast<std::uint16_t>(c), .point = -1, .entries = {}, .start = {}};
          decay.entries.push_back(static_cast<std::uint32_t>(composite.ePositive));
          decay.entries.push_back(static_cast<std::uint32_t>(composite.eNegative));
          decay.entries.push_back(static_cast<std::uint32_t>(cascade.eBachelor));
          startCascade(cascade, decay, all, daughters, nPoints);
          cascade.cut = cascadeCut(cascade, cuts.channels[c]);
          sink.cascadeCut(cascade);
          ++counts.cuts[static_cast<std::size_t>(cascade.cut)];
          if (cascade.cut != SecondaryVertexCut::kPassed) {
            continue;
          }
          const auto input = secondaryFitInput(decay, cascade.group, cascade.sharedEnd);
          if constexpr (Fitter::kBatched) {
            const auto bytes = fitter.workspace(input, {});
            counts.launchBytes += Fitter::DeviceType::launchBytes(bytes);
            cascadeSurvivors[rank].push_back({.cascade = cascade, .decay = decay, .input = input, .workspace = bytes});
          } else {
            SecondaryFitOutput output;
            fitter.fit(input, {}, workspace, output);
            MotherRows<Det> found;
            if (output.result.fit.status == VertexFitStatus::kOk) {
              found = searchRows(cascade, output);
            }
            if (found.rows.empty()) {
              afterCascade(rank, counts, cascade, decay, output, found, nullptr, workspace);
              continue;
            }
            FixedVector<TrackingSurface, MotherRows<Det>::kLayers> planes;
            FixedVector<Vec2D, MotherRows<Det>::kLayers> positions;
            FixedVector<Vec3D, MotherRows<Det>::kLayers> covariance;
            appendRows(found, planes, positions, covariance);
            const SecondaryFitRows rows{.planes = {planes.data(), planes.size()}, .positions = {positions.data(), positions.size()}, .covariance = {covariance.data(), covariance.size()}};
            SecondaryFitOutput tracked;
            fitter.fit(trackedInput(input, 0U, found.rows.size()), rows, workspace, tracked);
            afterCascade(rank, counts, cascade, decay, output, found, &tracked, workspace);
          }
        }
      }
    };
    // A batched fitter's slices: every slice's survivors fitted together;
    // each converged one's own rows searched on its slice's thread; those with
    // rows fitted with them together; each slice's taken on by the threads.
    const auto fitCascades = [&](std::uint32_t nSlices, std::span<SliceCounts> counts) {
      if constexpr (Fitter::kBatched) {
        BoundedVector<std::uint32_t> offsets(std::size_t{nSlices} + 1U, 0U, &pool);
        for (std::uint32_t s = 0; s < nSlices; ++s) {
          offsets[s + 1U] = offsets[s] + static_cast<std::uint32_t>(cascadeSurvivors[s].size());
        }
        const auto total = offsets[nSlices];
        BoundedVector<SecondaryFitInput> inputs(total, SecondaryFitInput{}, &pool);
        BoundedVector<std::uint64_t> workspaces(total, 0U, &pool);
        BoundedVector<SecondaryFitOutput> outputs(total, SecondaryFitOutput{}, &pool);
        for (std::uint32_t s = 0; s < nSlices; ++s) {
          for (std::uint32_t k = 0; k < cascadeSurvivors[s].size(); ++k) {
            inputs[offsets[s] + k] = cascadeSurvivors[s][k].input;
            workspaces[offsets[s] + k] = cascadeSurvivors[s][k].workspace;
          }
        }
        fitter.fit(std::span<const SecondaryFitInput>{inputs}, {}, std::span<const std::uint64_t>{workspaces}, std::span<SecondaryFitOutput>{outputs});
        BoundedVector<MotherRows<Det>> found(total, MotherRows<Det>{}, &pool);
        o2::gtrk::detail::parallelFor(arena, 0U, nSlices, 1U, [&](std::uint32_t begin, std::uint32_t end) {
          for (auto s = begin; s < end; ++s) {
            for (std::uint32_t k = 0; k < cascadeSurvivors[s].size(); ++k) {
              const auto i = offsets[s] + k;
              if (outputs[i].result.fit.status == VertexFitStatus::kOk) {
                found[i] = searchRows(cascadeSurvivors[s][k].cascade, outputs[i]);
              }
            }
          }
        });
        // The fits with the rows: per candidate with rows its index among
        // them, kNone for none.
        constexpr auto kNone = std::numeric_limits<std::uint32_t>::max();
        BoundedVector<std::uint32_t> trackedOf(total, kNone, &pool);
        BoundedVector<TrackingSurface> planes(&pool);
        BoundedVector<Vec2D> positions(&pool);
        BoundedVector<Vec3D> covariance(&pool);
        BoundedVector<SecondaryFitInput> trackedInputs(&pool);
        for (std::uint32_t i = 0; i < total; ++i) {
          if (!found[i].rows.empty()) {
            trackedOf[i] = static_cast<std::uint32_t>(trackedInputs.size());
            trackedInputs.push_back(trackedInput(inputs[i], static_cast<std::uint32_t>(planes.size()), found[i].rows.size()));
            appendRows(found[i], planes, positions, covariance);
          }
        }
        const SecondaryFitRows rows{.planes = {planes.data(), planes.size()}, .positions = {positions.data(), positions.size()}, .covariance = {covariance.data(), covariance.size()}};
        const auto nTracked = static_cast<std::uint32_t>(trackedInputs.size());
        BoundedVector<std::uint64_t> trackedWorkspaces(nTracked, 0U, &pool);
        for (std::uint32_t j = 0; j < nTracked; ++j) {
          trackedWorkspaces[j] = fitter.workspace(trackedInputs[j], rows);
        }
        BoundedVector<SecondaryFitOutput> trackedOutputs(nTracked, SecondaryFitOutput{}, &pool);
        fitter.fit(std::span<const SecondaryFitInput>{trackedInputs}, rows, std::span<const std::uint64_t>{trackedWorkspaces}, std::span<SecondaryFitOutput>{trackedOutputs});
        o2::gtrk::detail::parallelFor(arena, 0U, nSlices, 1U, [&](std::uint32_t begin, std::uint32_t end) {
          WorkspaceBuffer workspace;
          for (auto s = begin; s < end; ++s) {
            for (std::uint32_t k = 0; k < cascadeSurvivors[s].size(); ++k) {
              const auto i = offsets[s] + k;
              const auto j = trackedOf[i];
              const auto* tracked = j == kNone ? nullptr : &trackedOutputs[j];
              auto& survivor = cascadeSurvivors[s][k];
              afterCascade(s, counts[s], survivor.cascade, survivor.decay, outputs[i], found[i], tracked, workspace);
            }
            cascadeSurvivors[s].clear();
          }
        });
      }
    };
    runSlices(std::span<const Slice>{slices}, growCascades, cascadeSlice, fitCascades, [](std::uint32_t) {}, report.cascadeCuts, report.cascadesConverged, report.cascadeSeconds);

    // The three-body decays: each seed with the tracks of its groups of each
    // charge its channels want, each in the first group it shares with the
    // seed's tracks, under each of its kind's channels of that charge that
    // took the seed and under whose species the track has a refit.
    const auto entries = table.view();
    slices.clear();
    for (const auto& seed : seeds) {
      for (std::uint32_t charge = 0; charge < 2U; ++charge) {
        if ((seed.channels & seedKinds[seed.kind].byCharge[charge]) == 0U) {
          continue;
        }
        for (auto common = seed.sharedFirst; common < seed.sharedEnd; ++common) {
          addSlices(slices, seed.index, common, groups.formedWith(common, charge, seed.sharedFirst), charge);
        }
      }
    }
    struct ThreeBodySurvivor {
      ThreeBodyCandidate candidate;
      DecayCandidate decay;
      SecondaryFitInput input;
      std::uint64_t workspace = 0U; ///< its fit's [bytes]
    };
    BoundedVector<BoundedVector<ThreeBodySurvivor>> threeBodySurvivors(&pool);
    const auto growThreeBodies = [&](std::uint32_t n) {
      while (Fitter::kBatched && threeBodySurvivors.size() < n) {
        threeBodySurvivors.emplace_back();
      }
    };
    // A fitted three-body candidate: its point, the sink.
    const auto afterThreeBody = [&](std::uint32_t rank, SliceCounts& counts, const ThreeBodyCandidate& candidate, DecayCandidate& decay, const SecondaryFitOutput& output) {
      decay.point = output.chosen == kNoSecondaryGroup ? -1 : groups.point[output.chosen];
      counts.converged += output.result.fit.status == VertexFitStatus::kOk ? 1U : 0U;
      sink.threeBodyFitted(rank, candidate, decay, output.result, ThreeBodyFit{.chosen = output.chosen, .ahead = output.ahead});
    };
    const auto threeBodySlice = [&](const Slice& slice, std::uint32_t rank, SliceCounts& counts, WorkspaceBuffer& workspace) {
      const auto& seed = seeds[slice.owner];
      const auto& kind = seedKinds[seed.kind];
      const auto wanted = seed.channels & kind.byCharge[slice.charge];
      for (auto at = slice.begin; at < slice.end; ++at) {
        const auto third = groups.members[at];
        if (third == seed.positive || third == seed.negative) {
          continue;
        }
        for (std::uint32_t bit = 0; bit < kind.channels.size(); ++bit) {
          if ((wanted & (1U << bit)) == 0U) {
            continue;
          }
          const auto c = kind.channels[bit];
          const auto& hypothesis = hypotheses[c];
          // a third track without a refit under the channel's species gives
          // no candidate: none is formed
          const auto eThird = entryOf(third, hypothesis.species[2]);
          if (eThird < 0 || entries.status[static_cast<std::uint32_t>(eThird)] != PropagationStatus::kOk) {
            continue;
          }
          ThreeBodyCandidate candidate{.seed = &seed, .third = third, .channel = c, .eThird = eThird, .group = slice.group, .sharedEnd = std::min(seed.sharedEnd, groups.end[third])};
          startThreeBody(candidate, {kind.masses[0], kind.masses[1], massOf(hypothesis.species[2])}, daughters);
          if (!std::isnan(candidate.mass)) {
            const Vec3D total{seed.pPositive[0] + seed.pNegative[0] + candidate.pThird[0], seed.pPositive[1] + seed.pNegative[1] + candidate.pThird[1], seed.pPositive[2] + seed.pNegative[2] + candidate.pThird[2]};
            candidate.flight = startFlight(seed.start, seed.spread, total, groups, points, candidate.group, candidate.sharedEnd);
          }
          candidate.cut = threeBodyCut(candidate, cuts.channels[c], cuts.behindNSigma);
          sink.threeBodyCut(candidate);
          ++counts.cuts[static_cast<std::size_t>(candidate.cut)];
          if (candidate.cut != SecondaryVertexCut::kPassed) {
            continue;
          }
          DecayCandidate decay{.hypothesis = static_cast<std::uint16_t>(c), .point = -1, .entries = {}, .start = {}};
          decay.entries.push_back(static_cast<std::uint32_t>(seed.ePositive));
          decay.entries.push_back(static_cast<std::uint32_t>(seed.eNegative));
          decay.entries.push_back(static_cast<std::uint32_t>(candidate.eThird));
          decay.start.push_back(seed.start);
          const auto input = secondaryFitInput(decay, candidate.group, candidate.sharedEnd);
          if constexpr (Fitter::kBatched) {
            const auto bytes = fitter.workspace(input, {});
            counts.launchBytes += Fitter::DeviceType::launchBytes(bytes);
            threeBodySurvivors[rank].push_back({.candidate = candidate, .decay = decay, .input = input, .workspace = bytes});
          } else {
            SecondaryFitOutput output;
            fitter.fit(input, {}, workspace, output);
            afterThreeBody(rank, counts, candidate, decay, output);
          }
        }
      }
    };
    const auto fitThreeBodies = [&](std::uint32_t nSlices, std::span<SliceCounts> counts) {
      fitBatch(threeBodySurvivors, nSlices, counts, [&](std::uint32_t rank, SliceCounts& sliceCounts, ThreeBodySurvivor& survivor, const SecondaryFitOutput& output, WorkspaceBuffer&) { afterThreeBody(rank, sliceCounts, survivor.candidate, survivor.decay, output); });
    };
    runSlices(std::span<const Slice>{slices}, growThreeBodies, threeBodySlice, fitThreeBodies, [](std::uint32_t) {}, report.threeBodyCuts, report.threeBodiesConverged, report.threeBodySeconds);
    return StageStatus::kComplete;
  });
  return report;
}

} // namespace secondary_vertexing_detail

/// The pairs and cascades of \a groups' tracks under \a channels (see the
/// file's comment), their entries in \a daughters (`fillSecondaryVertexDaughters`,
/// the table of `secondaryVertexSpecies(channels)`), \a points the groups'
/// reference points, under \a settings, fitted on the host; every candidate
/// handed to \a sink (`SecondaryVertexSink`). On \a arena's threads in slices
/// (`kSecondaryVertexSlice`), every array from \a pool: the same
/// candidates in the same order on any number of threads. kOutOfMemory in
/// the report where the pool refuses an array.
template <DetectorLayout Det, SecondaryVertexSink Sink>
[[nodiscard]] SecondaryVertexReport runSecondaryVertexing(const DaughterSource<Det>& daughters, const SecondaryVertexGroups& groups, std::span<const MeasuredPoint> points, std::span<const SecondaryVertexChannel> channels,
                                                          const SecondaryVertexSettings& settings, detail::TaskArena& arena, std::pmr::memory_resource& pool, Sink& sink)
{
  const auto hypotheses = secondaryVertexHypotheses(channels);
  const SecondaryFitArrays<Det> arrays(hypotheses, daughters, groups, points, pool);
  return secondary_vertexing_detail::run(daughters, groups, points, channels, settings, arena, pool, HostSecondaryFitter<Det>{.arrays = &arrays}, sink);
}

/// The same with the fits on \a device (DeviceSecondaryVertexFitter.h; its
/// material configured), the fits' arrays uploaded to it here: each batch's
/// candidates fitted together after its cuts. The channels share one fit
/// variant (std::invalid_argument otherwise); std::runtime_error where the
/// device cannot hold the arrays or a batch's candidates. The device's times added to
/// \a timing if given.
template <DetectorLayout Det, SecondaryVertexSink Sink, typename Device>
[[nodiscard]] SecondaryVertexReport runSecondaryVertexing(const DaughterSource<Det>& daughters, const SecondaryVertexGroups& groups, std::span<const MeasuredPoint> points, std::span<const SecondaryVertexChannel> channels,
                                                          const SecondaryVertexSettings& settings, Device& device, detail::TaskArena& arena, std::pmr::memory_resource& pool, Sink& sink, typename Device::Timing* timing = nullptr)
{
  const auto hypotheses = secondaryVertexHypotheses(channels);
  const SecondaryFitArrays<Det> arrays(hypotheses, daughters, groups, points, pool);
  for (const auto& channel : channels) {
    if (channel.hypothesis.variant != channels[0].hypothesis.variant) {
      throw std::invalid_argument("secondary vertexing on a device: the channels' fits of more than one variant");
    }
  }
  const auto& table = *daughters.table;
  if (!device.setTimeframe(arrays.channels(), arrays.entries(), table.species(), table.mixtures(), arrays.groupPoints(), arrays.points(), daughters.propagator)) {
    throw std::runtime_error("secondary vertexing: the device cannot hold the timeframe's arrays");
  }
  const DeviceSecondaryFitter<Det, Device> fitter{.device = &device, .arrays = &arrays, .variant = channels.empty() ? DecayFitVariant::kFull : channels[0].hypothesis.variant, .room = device.launchRoom(), .total = timing};
  return secondary_vertexing_detail::run(daughters, groups, points, channels, settings, arena, pool, fitter, sink);
}

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_SECONDARYVERTEXING_H_

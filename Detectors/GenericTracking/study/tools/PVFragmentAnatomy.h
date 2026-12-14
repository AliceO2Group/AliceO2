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

/// \file PVFragmentAnatomy.h
/// \brief The primary vertex finder's course against the truth
///        (`--pv-anatomy <prefix>`, with `--primary-vertex-study` and the MC
///        truth): what makes its extra and unmatched vertices and loses
///        collisions.
///
/// The study's finder records its course (PrimaryVertex.h's
/// `PrimaryVertexAnatomy`) beside its own vertices. Candidates
/// are numbered as in `.pv-candidates.csv`, vertices as in `.pv.csv` (the
/// published ones, after the final fit), tracks as in `.tracks.csv`; a
/// track's particle is the study's (`writeTrackTruth`: the good particle of
/// its rows off the TOF's layers), a collision the particle's source and
/// event (`collisionOf`). Written with the prefix:
///
/// - `.pva.json`: the cuts its columns are read against: the Tukey cutoff on
///   a track's spatial chi2, the seed bin, the fit window, the duplicate
///   tests' settings, the boxes' early-collision margin;
/// - `.pva-candidates.csv`: each candidate's round, the place of its
///   duplicate decision and the reach of its tests, what it became; its state
///   as formed (after its first fit: seed, point, box, z variance,
///   contributors, weight) and at the finder's end; the truth of its
///   first-fit contributors: the collision with most primaries among them
///   (`top_collision`, its primary tracks and distinct primaries), all
///   primaries, the good non-primaries, the fakes;
/// - `.pva-holdings.csv`: each candidate's first-fit contributors by
///   collision: tracks, primary tracks, distinct primaries;
/// - `.pva-tests.csv`: every duplicate test of a candidate against a kept
///   one at a common bunch crossing, in the order run, with what each test
///   saw. A test without one decided nothing and saw only the two
///   candidates' formed boxes and z: a kept candidate was tested against
///   every candidate kept before its decision within its reach (both in
///   `.pva-candidates.csv`);
/// - `.pva-tracks.csv`: each usable track's course: the round and candidate
///   that took it from the seeding's pool, its owner after the assignment,
///   the time splits and the reassignment, the finder's output vertex
///   (`finder_vertex`, before the final fit) and the published one; the
///   collision of the particle most of its vertexing rows carry
///   (`majorityParticle`, every label of a cluster counting) and on how many
///   of how many rows;
/// - `.pva-pairs.csv`: for each published vertex and each other vertex
///   labelled with the same collision (`primaryVertexLabels`), each track the
///   finder gave the first (the final fit's released included): its spatial
///   chi2 to both candidates as formed and as last fitted (NaN for a time
///   split's second side, never formed); whether its box holds each vertex's
///   BC and the other's seed BC; its z from the other's seed; whether it was
///   in the seeding's pool in the other's round and among the other's first
///   fit's contributors; whether the final fit released it.

#ifndef GTRK_STUDY_PVFRAGMENTANATOMY_H_
#define GTRK_STUDY_PVFRAGMENTANATOMY_H_

#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Tracking/TrackLabel.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Study/MCTruth.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Study/TrackingInput.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"
#include "GenericTracking/Vertexing/PrimaryVertexing.h"

#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCEventLabel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace o2::gtrk::study
{

namespace pv_anatomy
{

inline constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();

/// \a value as an index column: -1 for none.
inline std::int64_t index(std::uint32_t value) { return value == kNone ? std::int64_t{-1} : std::int64_t{value}; }

/// A candidate's first-fit contributors of one collision.
struct Holding {
  std::uint32_t tracks = 0;
  std::uint32_t primaryTracks = 0;
  std::vector<std::uint64_t> primaries; ///< distinct, once sorted and made unique
};

} // namespace pv_anatomy

/// The anatomy (file comment) of the study's vertexing \a vertexed, its
/// finder's course \a anatomy and candidate records \a records, the
/// published vertices' labels \a labels, each track's particle
/// \a trackParticles (kNoTrackParticle for a fake) and its references
/// (\a offsets into \a references), against \a truth; the finder's tracks
/// usable under \a beam and \a settings, their boxes each \a marginPS longer.
template <DetectorLayout Det>
void writePVFragmentAnatomy(const std::string& prefix, const PrimaryVertexAnatomy& anatomy, std::span<const PrimaryVertexCandidateRecord> records,
                            const PrimaryVertexingResult& vertexed, std::span<const o2::MCEventLabel> labels, std::span<const std::uint64_t> trackParticles,
                            std::span<const std::uint32_t> offsets, std::span<const TrackReferenceRecord<Det>> references, const TrackingTruth& truth,
                            const BeamLine& beam, const PrimaryVertexSettings& settings, std::uint32_t marginPS)
{
  using namespace pv_anatomy;
  const auto& perigees = vertexed.perigees;
  const auto& vertices = vertexed.vertices;
  const auto& contributors = vertexed.contributors;
  const auto trackCount = static_cast<std::uint32_t>(perigees.size());
  const auto candidateCount = static_cast<std::uint32_t>(records.size());
  if (anatomy.tracks.size() != trackCount || anatomy.candidates.size() != candidateCount || anatomy.formation.size() != candidateCount || labels.size() != vertices.size()) {
    throw std::logic_error("the primary vertex anatomy disagrees with the study's tracks, candidates or vertices");
  }
  for (std::uint32_t c = 0; c < candidateCount; ++c) {
    const auto& formed = anatomy.candidates[c].formed;
    if (anatomy.candidates[c].decision != kNone && anatomy.formation[c].size() != formed.contributors) {
      throw std::logic_error(std::format("the primary vertex anatomy's candidate {} holds {} first-fit contributors, its fit {}", c, anatomy.formation[c].size(), formed.contributors));
    }
  }

  openOutput(prefix + ".pva.json") << std::format(R"({{"tukey_chi2":{},"seed_bin_cm":{},"fit_window_cm":{},"duplicate_n_sigma":{},"duplicate_shared_fraction":{},"early_collision_margin_ps":{}}})"
                                                  "\n",
                                                  anatomy.tukeyChi2, settings.seedBinCM, settings.fitWindowCM, settings.duplicateNSigma, settings.duplicateSharedFraction, marginPS);

  // The finder's output vertices, the published ones and their candidates.
  std::uint32_t finderVertices = 0;
  for (const auto& record : records) {
    if (record.output != kNone) {
      finderVertices = std::max(finderVertices, record.output + 1U);
    }
  }
  std::vector<std::uint32_t> candidateOf(finderVertices, kNone);
  for (std::uint32_t c = 0; c < candidateCount; ++c) {
    if (records[c].output != kNone) {
      candidateOf[records[c].output] = c;
    }
  }
  std::vector<std::uint32_t> publishedOf(finderVertices, kNone);
  std::vector<std::uint32_t> finderOf(vertices.size(), kNone);
  std::vector<std::uint32_t> vertexOf(trackCount, kNone);
  for (std::uint32_t v = 0; v < vertices.size(); ++v) {
    for (const auto t : std::span{contributors}.subspan(vertices[v].firstContributor, vertices[v].contributors)) {
      vertexOf[t] = v;
      const auto f = anatomy.tracks[t].output;
      if (f >= finderVertices || (finderOf[v] != kNone && finderOf[v] != f)) {
        throw std::logic_error(std::format("published vertex {}'s contributor {} is not of one finder vertex", v, t));
      }
      finderOf[v] = f;
      publishedOf[f] = v;
    }
  }

  // Each track's truth.
  const auto collisionOfTrack = [&](std::uint32_t t) { return trackParticles[t] == kNoTrackParticle ? kNoTrackParticle : collisionOf(trackParticles[t]); };
  const auto primary = [&](std::uint32_t t) { return trackParticles[t] != kNoTrackParticle && truth.particles.at(trackParticles[t]).primary; };
  const auto boxOf = [&](std::uint32_t t) { return primary_vertex::effectiveTimeBox(perigees[t].time, marginPS); };
  const auto bcOf = [](std::uint32_t timePS) { return static_cast<std::uint32_t>(bcOfPS(timePS)); };

  {
    auto out = openOutput(prefix + ".pva-candidates.csv");
    auto holdingsOut = openOutput(prefix + ".pva-holdings.csv");
    out << "candidate,round,decision,reach_cm,suppressed_by,parent,finder_vertex,vertex,"
           "formed_seed_z,formed_seed_bc,formed_x,formed_y,formed_z,formed_var_z,formed_contributors,formed_weight,formed_first_bc,formed_end_bc,"
           "last_seed_bc,last_z,last_contributors,last_weight,last_first_bc,last_end_bc,time_seed_ps,"
           "top_collision,top_primary_tracks,top_primaries,primary_tracks,secondary_tracks,fake_tracks\n";
    holdingsOut << "candidate,collision,tracks,primary_tracks,primaries\n";
    std::map<std::uint64_t, Holding> holdings;
    for (std::uint32_t c = 0; c < candidateCount; ++c) {
      const auto& record = records[c];
      const auto& course = anatomy.candidates[c];
      const bool seeded = record.parent == kNone;
      holdings.clear();
      std::uint32_t primaries = 0;
      std::uint32_t secondaries = 0;
      std::uint32_t fakes = 0;
      for (const auto t : anatomy.formation[c]) {
        const auto collision = collisionOfTrack(t);
        if (collision == kNoTrackParticle) {
          ++fakes;
          continue;
        }
        auto& holding = holdings[collision];
        ++holding.tracks;
        if (primary(t)) {
          ++primaries;
          ++holding.primaryTracks;
          holding.primaries.push_back(trackParticles[t]);
        } else {
          ++secondaries;
        }
      }
      std::uint64_t top = kNoTrackParticle;
      std::uint32_t topTracks = 0;
      std::uint32_t topPrimaries = 0;
      for (auto& [collision, holding] : holdings) {
        std::ranges::sort(holding.primaries);
        holding.primaries.erase(std::ranges::unique(holding.primaries).begin(), holding.primaries.end());
        if (holding.primaryTracks > topTracks) {
          top = collision;
          topTracks = holding.primaryTracks;
          topPrimaries = static_cast<std::uint32_t>(holding.primaries.size());
        }
        holdingsOut << std::format("{},{},{},{},{}\n", c, collision, holding.tracks, holding.primaryTracks, holding.primaries.size());
      }
      const auto output = record.output;
      const auto& formed = course.formed;
      const auto& last = course.last;
      out << std::format("{},{},{},{},{},{},{},{},", c, seeded ? std::int64_t{record.round} : std::int64_t{-1}, index(course.decision), course.reach, index(record.suppressedBy), index(record.parent), index(output),
                         index(output == kNone ? kNone : publishedOf[output]));
      if (seeded) {
        out << std::format("{},{},{},{},{},{},{},{},{},{},", formed.seedZ, bcOf(formed.seedPS), static_cast<Scalar>(beam.x) + formed.point[0], static_cast<Scalar>(beam.y) + formed.point[1], formed.seedZ + formed.point[2], formed.varianceZ,
                           formed.contributors, formed.weight, bcOf(formed.box.lower()), bcOf(formed.box.upper()));
      } else {
        out << ",,,,,,,,,,";
      }
      out << std::format("{},{},{},{},{},{},{},", bcOf(last.seedPS), last.seedZ + last.point[2], last.contributors, last.weight, bcOf(last.box.lower()), bcOf(last.box.upper()), course.timeSeedPS);
      out << std::format("{},{},{},{},{},{}\n", top == kNoTrackParticle ? std::int64_t{-1} : static_cast<std::int64_t>(top), topTracks, topPrimaries, primaries, secondaries, fakes);
    }
  }

  {
    auto out = openOutput(prefix + ".pva-tests.csv");
    out << "round,candidate,kept,first_common_bc,end_common_bc,dz_cm,position_limit_cm,earlier_round,box_holds_seed,shared_tested,shared,required,duplicate\n";
    for (const auto& test : anatomy.tests) {
      out << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{}\n", test.round, test.candidate, test.kept, test.firstCommonBC, test.endCommonBC, test.dz, test.positionLimit,
                         static_cast<std::int32_t>(test.earlierRound), static_cast<std::int32_t>(test.boxHoldsSeed), static_cast<std::int32_t>(test.sharedTested), test.shared, test.required,
                         static_cast<std::int32_t>(test.duplicate));
    }
  }

  {
    auto out = openOutput(prefix + ".pva-tracks.csv");
    out << "track,claim_round,claimed_by,assigned,split,reassigned,finder_vertex,vertex,majority_collision,majority_rows,rows\n";
    std::vector<RowParticles> rows;
    std::vector<std::uint32_t> order;
    for (std::uint32_t t = 0; t < trackCount; ++t) {
      if (!primary_vertex::usable(perigees[t], beam, settings.maxD0NSigma)) {
        continue;
      }
      rows.clear();
      for (const auto& ref : references.subspan(offsets[t], offsets[t + 1U] - offsets[t])) {
        if (refitRow(ref)) {
          rows.push_back(truth.rows[ref.row]);
        }
      }
      order.resize(rows.size());
      std::iota(order.begin(), order.end(), 0U);
      const auto majority = majorityParticle(rows, std::span<const std::uint32_t>{order});
      const auto& course = anatomy.tracks[t];
      out << std::format("{},{},{},{},{},{},{},{},{},{},{}\n", t, index(course.claimRound), index(course.claimedBy), index(course.assigned), index(course.split), index(course.reassigned),
                         index(course.output), index(vertexOf[t]), majority.particle == kNoTrackParticle ? std::int64_t{-1} : static_cast<std::int64_t>(collisionOf(majority.particle)),
                         majority.carried, rows.size());
    }
  }

  {
    // The vertices by their label's collision.
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> byCollision;
    for (std::uint32_t v = 0; v < vertices.size(); ++v) {
      if (labels[v].isSet()) {
        const auto collision = (static_cast<std::uint64_t>(labels[v].getSourceID()) << o2::MCCompLabel::nbitsEvID) | static_cast<std::uint64_t>(labels[v].getEventID());
        byCollision[collision].push_back(v);
      }
    }
    std::vector<std::vector<std::uint32_t>> finderTracks(finderVertices);
    for (std::uint32_t t = 0; t < trackCount; ++t) {
      if (anatomy.tracks[t].output != kNone) {
        finderTracks[anatomy.tracks[t].output].push_back(t);
      }
    }
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> sortedFormation;
    const auto formationOf = [&](std::uint32_t c) -> const std::vector<std::uint32_t>& {
      auto [at, inserted] = sortedFormation.try_emplace(c, anatomy.formation[c]);
      if (inserted) {
        std::ranges::sort(at->second);
      }
      return at->second;
    };
    const auto nan = std::numeric_limits<Scalar>::quiet_NaN();
    const auto chi2 = [&](std::uint32_t t, const PrimaryVertexCandidateState& state, bool valid) { return valid ? primary_vertex::spatialChi2(perigees[t], state.seedZ, state.point) : nan; };
    auto out = openOutput(prefix + ".pva-pairs.csv");
    out << "vertex,sibling,track,chi2_formed,chi2_sibling_formed,chi2_last,chi2_sibling_last,box_holds_bc,box_holds_sibling_bc,box_holds_sibling_seed,sibling_seed_dz_cm,"
           "in_formation,in_sibling_pool,in_sibling_formation,released\n";
    std::vector<std::uint32_t> keys;
    for (const auto& [collision, group] : byCollision) {
      if (group.size() >= 2U) {
        keys.insert(keys.end(), group.begin(), group.end());
      }
    }
    std::ranges::sort(keys);
    for (const auto v : keys) {
      const auto& label = labels[v];
      const auto& group = byCollision.at((static_cast<std::uint64_t>(label.getSourceID()) << o2::MCCompLabel::nbitsEvID) | static_cast<std::uint64_t>(label.getEventID()));
      const auto own = candidateOf[finderOf[v]];
      const bool ownFormed = records[own].parent == kNone;
      const auto& ownCourse = anatomy.candidates[own];
      for (const auto w : group) {
        if (w == v) {
          continue;
        }
        const auto other = candidateOf[finderOf[w]];
        const bool otherFormed = records[other].parent == kNone;
        const auto& otherCourse = anatomy.candidates[other];
        for (const auto t : finderTracks[finderOf[v]]) {
          const auto box = boxOf(t);
          const auto claimRound = anatomy.tracks[t].claimRound;
          const auto inPool = otherFormed ? std::int32_t{claimRound == kNone || claimRound >= records[other].round} : -1;
          const auto inOwn = ownFormed ? std::int32_t{std::ranges::binary_search(formationOf(own), t)} : -1;
          const auto inOther = otherFormed ? std::int32_t{std::ranges::binary_search(formationOf(other), t)} : -1;
          out << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", v, w, t, chi2(t, ownCourse.formed, ownFormed), chi2(t, otherCourse.formed, otherFormed), chi2(t, ownCourse.last, true),
                             chi2(t, otherCourse.last, true), static_cast<std::int32_t>(box.contains(vertices[v].bcPS)),
                             static_cast<std::int32_t>(box.contains(vertices[w].bcPS)),
                             otherFormed ? std::int32_t{box.contains(otherCourse.formed.seedPS)} : -1, otherFormed ? perigees[t].z - otherCourse.formed.seedZ : nan, inOwn, inPool, inOther,
                             static_cast<std::int32_t>(vertexOf[t] != v));
        }
      }
    }
  }
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_PVFRAGMENTANATOMY_H_

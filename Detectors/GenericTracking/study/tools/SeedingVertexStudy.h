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

/// \file SeedingVertexStudy.h
/// \brief The seeding vertexer on one iteration's triplets against the MC
///        collisions, and its replay.
///
/// The study observes one iteration -- the seeding-vertex pass, links within the
/// innermost layers -- and keeps each distinct triplet: its rows, its z0 from
/// a straight line in r-z weighted by the points' z variances, and its frame,
/// the middle measurement's time. It runs the seeding vertexer (`SeedingVertexer`,
/// SeedingVertexStage.h) on every slice's triplets and measures each triplet as the
/// vertexer does, without its cuts; it replays the seeding vertexer's rounds on them
/// (`replayAll`), checked to be the seeding vertexer bit for bit at its settings,
/// with the variants the seeding vertexer does not run (the cuts in sigmas of the
/// triplet's own errors, an earlier pass's vertices first).
/// It prints the triplets' pulls in units of their own errors
/// (`describePulls`) and the beam point the claimed triplets agree on
/// (`estimateBeamPoint`), and writes the seeding vertexer's vertices with their
/// makeup (`writeStageVertices`) and the replay's lists (`writeReplay`).
///
/// A triplet is true when one particle carries all three measurements; it
/// then belongs to that particle's collision when the particle is a primary.
/// A vertex belongs to the collision most of its candidates belong to;
/// background (fake or secondary triplets) as the majority makes it a fake. A
/// collision is found when a vertex belongs to it; a second vertex of the
/// same collision is a split; a collision whose own candidates went mostly to
/// another collision's vertex is merged. What the tracking loses with a
/// missed collision is counted as its findable primaries, the tracking QA's
/// (`isFindable`: physical primaries on a chain of four layers).

#ifndef GTRK_STUDY_SEEDINGVERTEXSTUDY_H_
#define GTRK_STUDY_SEEDINGVERTEXSTUDY_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Statistics.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/SeedingVertexStage.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Study/MCTruth.h"
#include "GenericTracking/Study/SeedingVertexQA.h"
#include "GenericTracking/Study/TrackComparison.h"
#include "GenericTracking/Study/Validation.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace o2::gtrk::study
{

/// The beam point a timeframe's triplets agree on: the least-squares solution of their BeamTerms, in the frame the
/// measurements are in, so that it is the offset of the true beam line from
/// the one the rows were placed about. Online, with no calibrated MeanVertex
/// for the run yet, it is the beam position; offline it is the check on the
/// object, and the watch on a drift.
struct BeamEstimate {
  Scalar x = 0.F;      ///< [cm]
  Scalar y = 0.F;      ///< [cm]
  Scalar sigmaX = 0.F; ///< the solution's error from the residuals' spread [cm]
  Scalar sigmaY = 0.F;
  Scalar rmsCM = 0.F;       ///< the residuals' spread of the terms used [cm]
  std::uint32_t used = 0U;  ///< the terms the last pass kept
  std::uint32_t terms = 0U; ///< the terms offered
  bool valid = false;       ///< enough terms in enough directions
};

/// The beam point from \a terms, each counted once: a 2x2 least squares of
/// n . p = d, made robust by three passes -- every term within
/// \a maxDistanceCM of the axis (the rest debris, `kMaxBeamDistanceCM`), then
/// the residuals within 1 mm of the first solution, then within three times
/// their spread (at least 50 um) of the second -- so that the fake triplets,
/// whose distances are broad, and a beam line off by a real offset of a
/// millimetre both leave the answer alone. Invalid with fewer than 10 terms
/// or directions that do not span the plane.
[[nodiscard]] inline BeamEstimate estimateBeamPoint(std::span<const BeamTerm> terms, Scalar maxDistanceCM)
{
  BeamEstimate estimate;
  estimate.terms = static_cast<std::uint32_t>(terms.size());
  std::vector<std::uint8_t> keep(terms.size(), 0U);
  for (std::size_t i = 0; i < terms.size(); ++i) {
    keep[i] = terms[i].valid && std::abs(terms[i].d) < maxDistanceCM ? 1U : 0U;
  }
  Scalar x = 0.F;
  Scalar y = 0.F;
  Scalar rms = 0.F;
  std::uint32_t used = 0U;
  Scalar sxx = 0.F;
  Scalar sxy = 0.F;
  Scalar syy = 0.F;
  Scalar det = 0.F;
  for (std::int32_t pass = 0; pass < 3; ++pass) {
    sxx = sxy = syy = 0.F;
    Scalar vx = 0.F;
    Scalar vy = 0.F;
    Scalar sw = 0.F;
    used = 0U;
    for (std::size_t i = 0; i < terms.size(); ++i) {
      if (keep[i] == 0U) {
        continue;
      }
      const auto& term = terms[i];
      sxx += term.nx * term.nx;
      sxy += term.nx * term.ny;
      syy += term.ny * term.ny;
      vx += term.nx * term.d;
      vy += term.ny * term.d;
      sw += 1.F;
      ++used;
    }
    det = (sxx * syy) - (sxy * sxy);
    // The directions must span the plane: the normal matrix's determinant at
    // least a tenth of its value for directions spread evenly, (trace/2)^2.
    const Scalar trace = sxx + syy;
    if (used < 10U || !(det > 0.F) || det < 0.1F * trace * trace / 4.F) {
      estimate.used = used;
      return estimate;
    }
    x = ((syy * vx) - (sxy * vy)) / det;
    y = ((sxx * vy) - (sxy * vx)) / det;
    Scalar sumSquares = 0.F;
    for (std::size_t i = 0; i < terms.size(); ++i) {
      if (keep[i] == 0U) {
        continue;
      }
      const Scalar residual = terms[i].d - (terms[i].nx * x) - (terms[i].ny * y);
      sumSquares += residual * residual;
    }
    rms = sw > 0.F ? std::sqrt(sumSquares / sw) : 0.F;
    if (pass == 2) {
      break;
    }
    const Scalar cut = pass == 0 ? 0.1F : std::max(3.F * rms, 0.005F);
    for (std::size_t i = 0; i < terms.size(); ++i) {
      if (keep[i] == 0U) {
        continue;
      }
      const Scalar residual = terms[i].d - (terms[i].nx * x) - (terms[i].ny * y);
      keep[i] = std::abs(residual) < cut ? 1U : 0U;
    }
  }
  estimate.x = x;
  estimate.y = y;
  estimate.rmsCM = rms;
  estimate.used = used;
  // The covariance of the solution: rms^2 times the inverse normal matrix.
  estimate.sigmaX = rms * std::sqrt(syy / det);
  estimate.sigmaY = rms * std::sqrt(sxx / det);
  estimate.valid = true;
  return estimate;
}

/// The beam estimate ignores a triplet whose circle passes farther than
/// this from the axis [cm]: debris, no track from a collision.
inline constexpr Scalar kMaxBeamDistanceCM = 0.5F;

template <DetectorLayout Det, typename Controller>
class SeedingVertexStudy
{
 public:
  /// The seeding vertexer's settings as the study's tables print them, from the
  /// configuration, in double and integer micrometres; the seeding vertexer's
  /// (`SeedingVertexerSettings`) narrow them to `Scalar` and `int32_t`.
  struct Settings {
    std::int64_t windowUM = 1000; ///< w: the window a peak is counted in
    std::int64_t claimUM = 1000;  ///< the half-width around the peak's centre whose free candidates the vertex takes
    std::uint32_t minContributors = 3U;
    double significance = 0.; ///< k: the peak must exceed the sidebands' mean b by k sqrt(b)
    double maxChi2RZ = 0.;    ///< candidates above it do not count; 0 for no cut
    double dcaNSigma = 0.;    ///< candidates whose transverse distance to the axis exceeds this many of its own error do not count; 0 for no cut
  };

  /// The study of \a iteration's triplets, its pass's pT floor \a
  /// passMinPtGeV, against \a rows and \a particles, the collisions' findable
  /// primaries by the tracking QA's \a comparison; the seeding vertexer run on them
  /// with \a stage on \a threads, the tables at \a table (the same settings
  /// from the configuration).
  SeedingVertexStudy(const TimeFrame<Det>& frame, std::span<const study::TruthRow> rows, const study::ParticleTable& particles, std::uint32_t iteration, double passMinPtGeV, study::ComparisonSettings comparison, const SeedingVertexerSettings& stage, const Settings& table, std::int32_t threads)
    : mFrame(&frame),
      mRows(rows),
      mParticles(&particles),
      mIteration(iteration),
      mPassMinPtGeV(passMinPtGeV),
      mComparison(std::move(comparison)),
      mStage(stage, VertexConstraint{}),
      mTable(table),
      mStagePool(std::make_unique<BoundedMemoryResource>()),
      mArena(std::make_unique<o2::gtrk::detail::TaskArena>(threads))
  {
  }

  void observeSlice(const Controller& tracker, const Controller::SliceObservation& slice)
  {
    if (slice.iteration != mIteration) {
      return;
    }
    mPass = tracker.iteration(slice.iteration);
    mBeamVarTransverse = tracker.beamLine().varTransverse;
    const auto& result = *slice.result;
    const auto tracklets = result.tracklets->view();
    const auto triplets = result.triplets->view();
    ++mSlices;
    const auto columns = slice.frame->measurements();
    for (std::uint32_t t = 0; t < result.tracklets->size(); ++t) {
      ++mTrackletsByLink[tracklets.link[t]];
      // The true tracklets of each particle, by their source's layer.
      const auto& from = mRows[tracklets.source[t]];
      const auto& to = mRows[tracklets.target[t]];
      if (from.count > 0U && to.count > 0U && from.particles[0] == to.particles[0] && from.layer < 3U) {
        ++mTrueTracklets[from.particles[0]][from.layer];
      }
      mTrackletsShaped[tracklets.link[t]] += pairShaped(columns, tracklets.source[t], tracklets.target[t]) ? 1U : 0U;
    }
    // The seeding vertexer itself on this slice's triplets.
    const auto start = std::chrono::steady_clock::now();
    const ScatteringErrors<Det> errors{.table = mPass->material, .cut = mPass->pairCut, .varTransverse = mBeamVarTransverse};
    // Its work arrays on a pool of their own, for their peak.
    mStagePool->resetPeakMemory();
    const auto found = mStage.find(slice.frame->measurements(), tracklets, triplets, result.triplets->size(), mArena.get(), true, errors, mStagePool.get(), ownedFrames(slice.frame->grid().geometry(), slice.slice->coreBlocks));
    mStageSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    mStagePoolPeak = std::max(mStagePoolPeak, mStagePool->getPeakMemory());
    // Each triplet as the seeding vertexer measures it, without its cuts, for the
    // replay (`replay`): its status, chi2, z, dca, weight and box.
    SeedingVertexerSettings open = mStage.settings();
    open.maxChi2RZ = 0.F;
    open.dcaNSigma = 0.F;
    const auto measurements = slice.frame->measurements();
    // The slice's triplets in its order and the frames it owns: the
    // seeding vertexer deduplicates per slice, ties in triplet order.
    auto& sliceTriplets = mSliceTriplets.emplace_back(ownedFrames(slice.frame->grid().geometry(), slice.slice->coreBlocks), std::vector<Triple>{});
    sliceTriplets.second.reserve(result.triplets->size());
    // Each triplet's key and beam term, for the beam point of its claimed
    // candidates in the seeding vertexer's order: by key, ties in triplet order.
    std::vector<std::uint64_t> keys(result.triplets->size(), 0U);
    std::vector<BeamTerm> terms(result.triplets->size());
    for (std::uint32_t t = 0; t < result.triplets->size(); ++t) {
      SeedingVertexCandidateFit fit;
      StageFit stageFit;
      BeamTerm term;
      stageFit.status = measureCandidate(measurements, tracklets, triplets, t, open, errors, fit, stageFit.weight, stageFit.reachWeight, stageFit.box, &term);
      stageFit.key = fit.key;
      stageFit.chi2RZ = fit.chi2RZ;
      stageFit.zUM = stageFit.status == SeedingVertexCandidateStatus::kAccepted ? vertexKeyZUM(fit.key) : 0;
      stageFit.dcaCM = term.d;
      stageFit.varDca = fit.varDca;
      keys[t] = fit.key;
      terms[t] = term;
      const auto first = triplets.first[t];
      mStageFits.emplace_back(Triple{tracklets.source[first], tracklets.target[first], tracklets.target[triplets.second[t]]}, stageFit);
      sliceTriplets.second.push_back(mStageFits.back().first);
    }
    mStageCandidates += found.candidates;
    for (std::uint32_t t = 0; t < result.triplets->size(); ++t) {
      const auto first = triplets.first[t];
      const auto second = triplets.second[t];
      const auto vertex = found.tripletVertex[t];
      if (vertex == SeedingVertexerResult::kNotOwned) {
        continue; // another slice's frame
      }
      // A slice can hold one triple twice (two triplets on the same
      // rows); the seeding vertexer keeps one of them, the other deduplicated
      // (-2): the claim is the kept one's.
      const auto claim = vertex < 0 ? std::int64_t{vertex} : vertex + static_cast<std::int64_t>(mStageVertices.size());
      const auto [at, inserted] = mStageClaims.try_emplace({tracklets.source[first], tracklets.target[first], tracklets.target[second]}, claim);
      if (!inserted) {
        ++mStageRepeats;
        at->second = std::max(at->second, claim);
      }
    }
    for (std::uint32_t v = 0; v < found.vertices.size(); ++v) {
      mStageVertices.push_back(found.vertices[v]);
      mStageContributors.push_back(found.contributors[v]);
    }
    mStageRounds = std::max(mStageRounds, found.rounds);
    std::vector<std::uint32_t> claimed;
    for (std::uint32_t t = 0; t < result.triplets->size(); ++t) {
      if (found.tripletVertex[t] >= 0) {
        claimed.push_back(t);
      }
    }
    std::ranges::stable_sort(claimed, {}, [&](std::uint32_t t) { return keys[t]; });
    std::vector<BeamTerm> claimedTerms;
    claimedTerms.reserve(claimed.size());
    for (const auto t : claimed) {
      claimedTerms.push_back(terms[t]);
    }
    const auto beam = estimateBeamPoint(claimedTerms, kMaxBeamDistanceCM);
    if (beam.terms > mStageBeam.terms) {
      mStageBeam = beam; // the slice with the most to say; one slice in the usual run
    }
  }

  /// The beam line the rows are about, for the estimate's absolute position.
  void setBeamLine(double x, double y)
  {
    mBeamX = x;
    mBeamY = y;
  }

  /// An earlier pass's vertices: the `stage` rows of a
  /// replay's <prefix>-vertices.csv, listed ones, by their frame's time.
  /// With them the replay adds the variants `prior-*`, which start each
  /// frame from them: their claims taken, their triplets within the claim
  /// owning their rows, before the first round.
  void setPriorVertices(const std::string& path)
  {
    std::ifstream in(path);
    if (!in) {
      throw std::runtime_error("cannot read " + path);
    }
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
      std::vector<std::string> fields;
      for (const auto part : line | std::views::split(',')) {
        fields.emplace_back(part.begin(), part.end());
      }
      // variant, id, listed, framePS, round, windowStartUM, centreUM, zUM, ...
      if (fields.size() < 8U || fields[0] != "stage" || std::stoll(fields[2]) < 0) {
        continue;
      }
      mPriorVertices[static_cast<std::uint32_t>(std::stoul(fields[3]))].push_back(static_cast<Scalar>(std::stod(fields[7])));
    }
  }

  /// Everything, as lines: the pass's counts, the candidates against the
  /// truth, the triplets' pulls, the seeding vertexer's vertices against the
  /// collisions, the replay, and the seeding vertexer's fakes and missed collisions.
  [[nodiscard]] std::vector<std::string> report()
  {
    std::vector<std::string> lines;
    // Every slice's triplets, then the distinct ones: a triple twice in a
    // slice or in two slices' halos is one candidate.
    const auto observed = mStageFits.size();
    std::ranges::sort(mStageFits, {}, [](const auto& entry) { return entry.first; });
    const auto repeated = std::ranges::unique(mStageFits, {}, [](const auto& entry) { return entry.first; });
    mStageFits.erase(repeated.begin(), repeated.end());
    std::string links;
    for (const auto& [link, count] : mTrackletsByLink) {
      links += std::format(" {}->{} {}", Det::layerLinks[link].from, Det::layerLinks[link].to, count);
      links += std::format(" (shape {})", mTrackletsShaped[link]);
    }
    lines.push_back(std::format("vertex study: iteration {}, {} slices; tracklets by link:{}; triplets {} ({} distinct)", mIteration, mSlices, links, observed, mStageFits.size()));
    buildCollisions();
    buildCandidates();
    describeCandidates(lines);
    describePulls(lines);
    const auto stage = stageScore();
    lines.emplace_back("the seeding vertexer (SeedingVertexStage.h) at the table's settings:");
    lines.push_back(describe(stage, mTable) + std::format(" | rounds {}", mStageRounds));
    lines.push_back(std::format("the seeding vertexer took {:.4f} s for {} candidates, {} threads; its work arrays' peak {:.1f} MB", mStageSeconds, mStageCandidates, mArena->maxConcurrency(), static_cast<double>(mStagePoolPeak) * 1.e-6));
    const auto& beam = mStageBeam;
    lines.push_back(beam.valid ? std::format("the beam point from the triplets' circles: ({:+.1f}, {:+.1f}) um off the rows' beam line, +- ({:.1f}, "
                                             "{:.1f}) um, residuals' rms {:.0f} um, {} of {} terms; the rows about ({:.4f}, {:.4f}) cm, so the beam at ({:.4f}, "
                                             "{:.4f}) cm",
                                             static_cast<double>(beam.x) * 1.e4, static_cast<double>(beam.y) * 1.e4, static_cast<double>(beam.sigmaX) * 1.e4, static_cast<double>(beam.sigmaY) * 1.e4, static_cast<double>(beam.rmsCM) * 1.e4, beam.used, beam.terms, mBeamX, mBeamY, mBeamX + static_cast<double>(beam.x), mBeamY + static_cast<double>(beam.y))
                               : std::format("the beam point from the triplets' circles: no estimate ({} of {} terms usable)", beam.used, beam.terms));
    // The seeding vertexer's list (its debris rule included) by multiplicity; its
    // diagnostics after the replay.
    const auto efficiency = efficiencyByMultiplicity(mTable, stage, "the seeding vertexer's ");
    lines.push_back(efficiency.table);
    replayAll(lines);
    lines.emplace_back("the seeding vertexer's fakes and missed collisions:");
    lines.insert(lines.end(), efficiency.diagnostics.begin(), efficiency.diagnostics.end());
    return lines;
  }

  /// The replay's vertices, collisions and drops, one CSV
  /// each, \a prefix-vertices.csv, -collisions.csv and -dropped.csv, every
  /// variant's rows with its name, for tools/vertexReplay.py, and the first
  /// variant's owned rows as their clusters, \a prefix-owned.txt. The drops
  /// are the true triplets an ownership dropped whose collision is not the
  /// owner's majority: what a real neighbour loses.
  void writeReplay(const std::string& prefix) const
  {
    std::ofstream vertices(prefix + "-vertices.csv");
    std::ofstream collisions(prefix + "-collisions.csv");
    std::ofstream drops(prefix + "-dropped.csv");
    if (!vertices || !collisions || !drops) {
      throw std::runtime_error(std::format("cannot write the replay's lists {}-*.csv", prefix));
    }
    vertices << "variant,id,listed,framePS,round,windowStartUM,centreUM,zUM,window,sidebands,hidden,contributors,selected,dropped,reuse,"
                "collision,trueZUM,findable,reference,startPS,widthPS,denseShare,softShare,noParticleShare,sigmaZUM,sigmaModelUM,splitLambda,splitZ2UM,splitN2,trueTripletShare,primaryShare,windowClaim\n";
    collisions << "variant,collision,trueZUM,framePS,inner,findable,found,vertexZUM,contributors,round,accepted,kept,core,chi2,dca,"
                  "degenerate,deduplicated,free,own,other,fake,dropped,dense,denseFindable,denseDzUM,denseContributors,vetoedWindow,vetoedSidebands\n";
    // The seeding vertexer's owned rows (the first run's) as their clusters, one per
    // line -- rows move with the grid, which a pass's floor rebins -- for a
    // later pass to hold (trackBench --hold-clusters).
    std::ofstream owned(prefix + "-owned.txt");
    if (!owned) {
      throw std::runtime_error(std::format("cannot write {}-owned.txt", prefix));
    }
    const auto columns = mFrame->measurements();
    for (const auto row : mReplays.front().owned) {
      owned << columns.clusterIndex[row] << '\n';
    }
    drops << "variant,collision,findable,zUM,owner,ownerCollision,ownerZUM,source,sourceCollision,sourceState,sourceZUM,row,rowCollision\n";
    constexpr std::array<std::string_view, kReplayStates> kStateNames{"chi2", "dca", "degenerate", "deduplicated", "kept", "own", "other", "fake", "dropped"};
    for (const auto& run : mReplays) {
      for (std::size_t v = 0; v < run.vertices.size(); ++v) {
        const auto& r = run.vertices[v];
        const auto* collision = r.collision < 0 ? nullptr : &mCollisions[static_cast<std::uint32_t>(r.collision)];
        vertices << std::format("{},{},{},{},{},{},{:.1f},{:.1f},{},{},{},{},{},{},{:.4f},{},{:.1f},{},{},{},{},{:.3f},{:.3f},{:.3f},{:.2f},{:.2f},{:.3f},{:.1f},{:.2f},{:.3f},{:.3f},{:d}\n", run.name, v, r.listed, mFrameTimes[static_cast<std::uint32_t>(r.frame)], r.round, r.windowStartUM, r.centreUM, r.zUM, r.window, r.sidebands, r.hidden, r.contributors, r.selected, r.dropped, r.reuse, r.collision, collision == nullptr ? 0. : collision->z * 1.e4, collision == nullptr ? 0U : collision->findable, r.reference, r.startPS, r.widthPS, r.denseShare, r.softShare, r.noParticleShare, std::sqrt(static_cast<double>(r.seed.varZ)) * 1.e4, std::sqrt(r.modelVarUM2), r.splitLambda, r.splitZ2UM, r.splitN2, r.trueTripletShare, r.primaryShare, r.windowClaim);
      }
      for (std::size_t c = 0; c < mCollisions.size(); ++c) {
        const auto& collision = mCollisions[c];
        const auto& s = run.collisions[c];
        const auto best = run.score.best[c];
        const auto* vertex = best < 0 ? nullptr : &run.vertices[static_cast<std::uint32_t>(run.listedToId[static_cast<std::uint32_t>(best)])];
        const auto* dense = s.dense < 0 ? nullptr : &mCollisions[static_cast<std::uint32_t>(s.dense)];
        collisions << std::format("{},{},{:.1f},{},{},{},{:d},{:.1f},{},{},{},{},{}", run.name, c, collision.z * 1.e4, collision.frame < 0 ? 0U : mFrameTimes[static_cast<std::uint32_t>(collision.frame)], collision.inner, collision.findable, vertex != nullptr, vertex == nullptr ? 0. : vertex->zUM, vertex == nullptr ? 0U : vertex->contributors, vertex == nullptr ? 0U : vertex->round, s.accepted, s.kept, s.core);
        for (const auto count : s.states) {
          collisions << ',' << count;
        }
        collisions << std::format(",{},{},{:.1f},{},{},{}\n", s.dense, dense == nullptr ? 0U : dense->findable, dense == nullptr ? 0. : std::abs(collision.z - dense->z) * 1.e4, s.denseContributors, s.vetoedWindow, s.vetoedSidebands);
      }
      for (const auto& drop : run.drops) {
        const auto& candidate = mCandidates[drop.candidate];
        const auto& owner = run.vertices[static_cast<std::uint32_t>(drop.owner)];
        if (owner.collision == candidate.collision) {
          continue;
        }
        const auto& source = mCandidates[drop.source];
        drops << std::format("{},{},{},{},{},{},{:.1f},{},{},{},{},{},{}\n", run.name, candidate.collision, mCollisions[static_cast<std::uint32_t>(candidate.collision)].findable, candidate.fit.zUM, drop.owner, owner.collision, owner.zUM, drop.source, source.collision, kStateNames[static_cast<std::uint32_t>(run.base[drop.source])], source.fit.zUM, drop.row, rowCollision(drop.row));
      }
    }
  }

  /// The seeding-vertex pass on the particles of the small collisions (at most
  /// \a maxParticles particles with measurements) into \a path, one CSV line a
  /// particle: its measurements on layers 0, 1 and 2 (its first label), its
  /// true tracklets the pass made from layer 0 and from layer 1, its true
  /// triplets and what became of them by the seeding vertexer's cuts and
  /// deduplication (the first replay's states).
  void writeTrace(const std::string& path, std::size_t maxParticles = 10U) const
  {
    std::ofstream out(path);
    if (!out) {
      throw std::runtime_error(std::format("cannot write the trace {}", path));
    }
    std::unordered_map<std::uint64_t, std::array<std::uint32_t, 3>> rowsOf;
    for (const auto& row : mRows) {
      if (row.count > 0U && row.layer < 3U) {
        ++rowsOf[row.particles[0]][row.layer];
      }
    }
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> particlesOf;
    for (const auto& [particle, layers] : rowsOf) {
      particlesOf[collisionOf(particle)].push_back(particle);
    }
    std::unordered_map<std::uint64_t, std::array<std::uint32_t, kReplayStates>> states;
    const auto* base = mReplays.empty() ? nullptr : &mReplays.front().base;
    for (std::size_t i = 0; i < mCandidates.size(); ++i) {
      if (mCandidates[i].trueTriplet && base != nullptr) {
        ++states[mCandidates[i].particle][static_cast<std::uint32_t>((*base)[i])];
      }
    }
    out << "collision,particle,pdg,pt,rowsL0,rowsL1,rowsL2,tracklets01,tracklets12,triplets,chi2,dca,degenerate,deduplicated,kept\n";
    for (auto [collision, particles] : particlesOf) {
      if (particles.size() > maxParticles) {
        continue;
      }
      std::ranges::sort(particles);
      for (const auto particle : particles) {
        const auto info = mParticles->find(particle);
        const auto& rows = rowsOf.at(particle);
        const auto found = mTrueTracklets.find(particle);
        const auto tracklets = found == mTrueTracklets.end() ? std::array<std::uint32_t, 3>{} : found->second;
        const auto st = states.contains(particle) ? states.at(particle) : std::array<std::uint32_t, kReplayStates>{};
        std::uint32_t triplets = 0U;
        for (const auto n : st) {
          triplets += n;
        }
        out << std::format("{},{},{},{:.4f},{},{},{},{},{},{},{},{},{},{},{}\n", collision, particle, info == mParticles->end() ? 0 : info->second.pdg, info == mParticles->end() ? 0.F : info->second.pt, rows[0], rows[1], rows[2], tracklets[0], tracklets[1], triplets,
                           st[static_cast<std::uint32_t>(ReplayState::kChi2)], st[static_cast<std::uint32_t>(ReplayState::kDca)], st[static_cast<std::uint32_t>(ReplayState::kDegenerate)], st[static_cast<std::uint32_t>(ReplayState::kDeduplicated)], st[static_cast<std::uint32_t>(ReplayState::kFree)]);
      }
    }
  }

  /// Every true triplet of a collision as a vertex candidate into \a path, one
  /// CSV line each: its particle's truth, its state after the seeding vertexer's cuts
  /// and deduplication (the first replay's), its z at the beam against the
  /// collision's, and its z0 error [um] four ways: the seeding vertexer's weight's and
  /// reach's (`ScatteringErrors`), the one at the triplet's own curvature
  /// (`ownCurvature`) with layer 1's kick there, and at the particle's true
  /// pT with layer 1's kick there (the reference the seeding vertexer cannot have).
  void writeCandidates(const std::string& path) const
  {
    if (!mPass) {
      throw std::logic_error("SeedingVertexStudy: candidates before a pass was observed");
    }
    std::ofstream out(path);
    if (!out) {
      throw std::runtime_error(std::format("cannot write the candidates {}", path));
    }
    constexpr std::array<std::string_view, kReplayStates> kStateNames{"chi2", "dca", "degenerate", "deduplicated", "kept", "own", "other", "fake", "dropped"};
    out << "collision,pdg,origin,ptTrue,eta,prodR,prodDzUM,ptFit,state,chi2RZ,dcaUM,dzUM,sigmaUM,sigmaReachUM,sigmaOwnUM,sigmaL1OwnUM,sigmaTruePtUM,sigmaL1TruePtUM\n";
    const auto errors = scatteringErrors();
    const auto curvature = static_cast<double>(mPass->pairCut.momentumCurvature);
    const auto* base = mReplays.empty() ? nullptr : &mReplays.front().base;
    for (std::size_t i = 0; i < mCandidates.size(); ++i) {
      const auto& c = mCandidates[i];
      if (!c.trueTriplet || c.collision < 0) {
        continue;
      }
      const auto terms = errorTerms(c);
      if (!terms) {
        continue;
      }
      const auto& t = *terms;
      const auto& info = mParticles->at(c.particle);
      const auto& collision = mCollisions[static_cast<std::uint32_t>(c.collision)];
      SeedingVertexCandidateFit truePt = t.fit;
      truePt.radius = curvature > 0. ? static_cast<Scalar>(static_cast<double>(info.pt) / curvature) : t.fit.radius;
      const auto variances = errors(t.a, t.b, t.d, t.fit);
      const double dzUM = (static_cast<double>(t.fit.z0) - collision.z) * 1.e4;
      const auto state = base == nullptr ? std::string_view{"-"} : kStateNames[static_cast<std::uint32_t>((*base)[i])];
      out << std::format("{},{},{},{:.4f},{:.3f},{:.4f},{:.1f},{:.4f},{},{:.3f},{:.1f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f}\n", c.collision, info.pdg, static_cast<std::int32_t>(info.origin), info.pt, info.eta, std::hypot(static_cast<double>(info.vx), static_cast<double>(info.vy)), (static_cast<double>(info.vz) - collision.z) * 1.e4,
                         std::isfinite(t.fit.radius) && t.fit.radius < 1.e29F ? curvature * static_cast<double>(t.fit.radius) : -1., state, t.fit.chi2RZ, c.dcaXY * 1.e4, dzUM,
                         std::sqrt(static_cast<double>(variances.weight)) * 1.e4, std::sqrt(static_cast<double>(variances.reach)) * 1.e4, std::sqrt(static_cast<double>(errors.ownCurvature(t.a, t.fit))) * 1.e4, layer1UM(t, t.fit.radius),
                         std::sqrt(static_cast<double>(errors.ownCurvature(t.a, truePt))) * 1.e4, layer1UM(t, truePt.radius));
    }
  }

  /// The seeding vertexer's vertices into \a path, one CSV line each with its
  /// majority collision (-1 a fake) and that collision's true z and frame,
  /// for the cuts on the list (tools/vertexMakeup.py).
  void writeStageVertices(const std::string& path) const
  {
    std::ofstream out(path);
    if (!out) {
      throw std::runtime_error(std::format("cannot write the seeding vertices {}", path));
    }
    const auto score = stageScore();
    const auto made = makeup(score.vertices, score.claimedBy, replay({.name = "stage"}, replayCandidates({.name = "stage"})));
    out << "frame,timePS,widthPS,zUM,contributors,collision,trueZUM,collisionFrame,findable,inner,strongest,trueShare,pairShare,noParticle,dense,own,"
           "other,dcaUM,chi2RZ,radiusM,shared,reuseClaim,reuseWindow,sigmaZUM,zChi2Ndf,dcaChi2Ndf\n";
    for (std::size_t v = 0; v < score.vertices.size(); ++v) {
      const auto& vertex = score.vertices[v];
      const auto& seed = mStageVertices[v];
      const auto* collision = vertex.collision < 0 ? nullptr : &mCollisions[static_cast<std::uint32_t>(vertex.collision)];
      const auto& m = made[v];
      out << std::format("{},{},{},{:.1f},{},{},{:.1f},{},{},{},{:d},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.2f},{:.3f},{:.3f},{:.1f},{:.4f},{:.4f},{:.2f},{:.3f},{:.3f}\n", vertex.frame, seed.timePS, seed.widthPS, vertex.zUM, vertex.contributors, vertex.collision, collision == nullptr ? 0. : collision->z * 1.e4, collision == nullptr ? -1 : collision->frame, collision == nullptr ? 0U : collision->findable, collision == nullptr ? 0U : collision->inner, m.strongest, m.shares[0], m.shares[1], m.shares[2], m.shares[3], m.shares[4], m.shares[5], m.dcaUM, m.chi2RZ, m.radiusM, m.shared, m.reuseClaim, m.reuseWindow, std::sqrt(static_cast<double>(seed.varZ)) * 1.e4, m.zChi2Ndf, m.dcaChi2Ndf);
    }
  }

 private:
  using Triple = std::array<std::uint32_t, 3>;

  struct Collision {
    double z = 0.;                ///< the median of its measured primaries' production z [cm]
    std::int64_t frame = -1;      ///< the frame most of its layer-1 primary measurements are in
    std::uint32_t inner = 0U;     ///< primaries above the pass's pT floor on layers 0-2, the seeding-vertex pass's
    std::uint32_t primaries = 0U; ///< primaries with any measurement
    /// Physical primaries findable as the tracking QA has them (`isFindable`:
    /// a chain of four layers at its floor).
    std::uint32_t findable = 0U;
  };

  /// A triplet as the seeding vertexer's map measures it (`measureCandidate`)
  /// without its cuts: kAccepted or kDegenerate, the r-z chi2, z at the beam
  /// line [um], the circle's signed distance to the axis [cm], the weight in
  /// a vertex's mean and the time box.
  struct StageFit {
    SeedingVertexCandidateStatus status = SeedingVertexCandidateStatus::kDegenerate;
    std::uint64_t key = 0U; ///< its frame and z (`vertexCandidate`)
    Scalar chi2RZ = 0.F;
    std::int64_t zUM = 0;
    Scalar dcaCM = 0.F;
    Scalar varDca = 0.F; ///< its variance [cm^2] (`dcaVariance`)
    std::uint64_t weight = 0U;
    std::uint64_t reachWeight = 0U;
    TimeEstPS box;
  };

  struct Candidate {
    Triple triple{};
    std::int64_t frame = 0;
    std::int64_t zUM = 0;
    double z0 = 0.;
    double sigmaZ0 = 0.;
    std::int64_t collision = -1;     ///< index into mCollisions, -1 for background
    bool trueTriplet = false;        ///< one particle on all three measurements
    bool straddles = false;          ///< not all three measurements in one frame
    std::uint8_t sector = 0U;        ///< the middle measurement's azimuth in sixteenths
    std::uint32_t sharedFirst = 1U;  ///< triplets with this one's first tracklet, itself included
    std::uint32_t sharedSecond = 1U; ///< the same for its second tracklet
    std::uint64_t particle = 0U;     ///< the particle on all three, 0 for none
    double chi2RZ = 0.;              ///< the seeding vertexer's r-z kink chi2, its scattering at its own momentum (`vertexCandidate`)
    double dcaXY = 0.;               ///< the circle through the three points: its distance of closest approach to the beam axis [cm]
    double radius = 0.;              ///< and its radius [cm], infinite for a straight line: the transverse momentum's order
    StageFit fit{};                  ///< the seeding vertexer's measure of it, for the replay
  };

  /// What the candidates' table adds to the seeding vertexer's errors: the triplet's
  /// points and fit, and layer 1's kick on the intercept at any momentum
  /// (`layer1UM`: dz0/dz2 of the weighted line times the lever to the outer
  /// point and the dip-angle kink's scattering, as `ScatteringErrors` has it).
  struct ErrorTerms {
    SeedingVertexCandidateFit fit{};
    PairPoint a{}, b{}, d{};
    double dz0dz2 = 0.;
    double lever = 0.;
  };

  [[nodiscard]] ScatteringErrors<Det> scatteringErrors() const
  {
    if (!mPass) {
      throw std::logic_error("vertex study: the scattering errors before a pass was observed");
    }
    return {.table = mPass->material, .cut = mPass->pairCut, .varTransverse = mBeamVarTransverse};
  }

  /// Layer 1's kick on the intercept [um] at the circle's \a radius.
  [[nodiscard]] double layer1UM(const ErrorTerms& t, Scalar radius) const { return std::abs(t.dz0dz2) * t.lever * std::sqrt(static_cast<double>(scatteringErrors().kinkScattering(t.a, t.b, t.d, radius))) * 1.e4; }

  /// \a c's error terms, or none for a degenerate triplet.
  [[nodiscard]] std::optional<ErrorTerms> errorTerms(const Candidate& c) const
  {
    const auto columns = mFrame->measurements();
    SeedingVertexerSettings open = mStage.settings();
    open.maxChi2RZ = 0.F;
    open.dcaNSigma = 0.F;
    ErrorTerms t;
    t.a = pairPointAt(columns, c.triple[0]);
    t.b = pairPointAt(columns, c.triple[1]);
    t.d = pairPointAt(columns, c.triple[2]);
    if (vertexCandidate(t.a, t.b, t.d, 0U, open, scatteringErrors(), t.fit) == SeedingVertexCandidateStatus::kDegenerate) {
      return std::nullopt;
    }
    const std::array<PairPoint, 3> points{t.a, t.b, t.d};
    double sw = 0.;
    double swr = 0.;
    std::array<double, 3> w{};
    for (std::uint32_t k = 0; k < 3U; ++k) {
      w[k] = 1. / std::max(static_cast<double>(points[k].varZ), 1.e-12);
      sw += w[k];
      swr += w[k] * static_cast<double>(points[k].r);
    }
    const double rMean = swr / sw;
    double srr = 0.;
    for (std::uint32_t k = 0; k < 3U; ++k) {
      const double dr = static_cast<double>(points[k].r) - rMean;
      srr += w[k] * dr * dr;
    }
    t.dz0dz2 = (w[2] / sw) - (rMean * w[2] * (static_cast<double>(t.d.r) - rMean) / srr);
    const double t2 = static_cast<double>(t.d.z - t.b.z) / static_cast<double>(t.d.r - t.b.r);
    t.lever = (1. + (t2 * t2)) * static_cast<double>(t.d.r - t.b.r);
    return t;
  }

  void buildCollisions()
  {
    // Per particle: the layers its measurements are on, and its layer-1 frames.
    std::unordered_map<std::uint64_t, std::uint64_t> layers;
    std::unordered_map<std::uint64_t, std::map<std::uint32_t, std::uint32_t>> frames; // by box start
    const auto columns = mFrame->measurements();
    for (std::uint32_t row = 0; row < mRows.size(); ++row) {
      const auto& truth = mRows[row];
      for (std::uint32_t i = 0; i < truth.count; ++i) {
        layers[truth.particles[i]] |= std::uint64_t{1} << truth.layer;
        if (truth.layer == 1U) {
          ++frames[truth.particles[i]][columns.timePS[row]];
        }
      }
    }
    std::unordered_map<std::uint64_t, std::map<std::uint32_t, std::uint32_t>> collisionFrames;
    // The collision's z: the median of its measured primaries' production z.
    // The generator's primaries include the daughters of the decays it made,
    // some of them displaced, so no single primary will do.
    std::vector<std::vector<double>> productionZ;
    // Every generator primary's collision, measured or not (`SeedingVertexQA.h`'s
    // index takes those with a measured primary).
    for (const auto& [particle, info] : *mParticles) {
      if (!info.primary) {
        continue;
      }
      const auto key = collisionOf(particle);
      auto [at, inserted] = mCollisionIndex.try_emplace(key, mCollisions.size());
      if (inserted) {
        mCollisions.emplace_back();
        productionZ.emplace_back();
      }
      auto& collision = mCollisions[at->second];
      const auto found = layers.find(particle);
      if (found == layers.end()) {
        continue;
      }
      ++collision.primaries;
      productionZ[at->second].push_back(static_cast<double>(info.vz));
      const auto mask = found->second;
      if (static_cast<double>(info.pt) >= mPassMinPtGeV && (mask & 7U) == 7U) {
        ++collision.inner;
      }
      if (const auto f = frames.find(particle); f != frames.end()) {
        for (const auto& [time, count] : f->second) {
          collisionFrames[key][time] += count;
        }
      }
    }
    for (std::size_t c = 0; c < mCollisions.size(); ++c) {
      auto& zs = productionZ[c];
      if (!zs.empty()) {
        mCollisions[c].z = median(zs);
      }
    }
    for (const auto& [key, histogram] : collisionFrames) {
      const auto best = std::ranges::max_element(histogram, {}, [](const auto& entry) { return entry.second; });
      mCollisions[mCollisionIndex[key]].frame = frameIndex(best->first);
    }
    for (const auto& [particle, chain] : study::particleLayers(mRows, mComparison)) {
      const auto info = mParticles->find(particle);
      if (info == mParticles->end() || info->second.origin != study::ParticleOrigin::kPhysicalPrimary || !study::isFindable(info->second.pt, chain, mComparison)) {
        continue;
      }
      if (const auto at = mCollisionIndex.find(collisionOf(particle)); at != mCollisionIndex.end()) {
        ++mCollisions[at->second].findable;
      }
    }
  }

  std::int64_t frameIndex(std::uint32_t timePS)
  {
    const auto [at, inserted] = mFrameIndex.try_emplace(timePS, static_cast<std::int64_t>(mFrameIndex.size()));
    return at->second;
  }

  void buildCandidates()
  {
    mCandidates.clear();
    const auto columns = mFrame->measurements();
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> firstShared;
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> secondShared;
    for (const auto& [triple, fit] : mStageFits) {
      ++firstShared[{triple[0], triple[1]}];
      ++secondShared[{triple[1], triple[2]}];
    }
    for (const auto& [triple, fit] : mStageFits) {
      // The weighted straight line z = z0 + slope r.
      double sw = 0.;
      double swr = 0.;
      double swr2 = 0.;
      double swz = 0.;
      double swrz = 0.;
      for (const auto row : triple) {
        const double w = 1. / std::max(static_cast<double>(columns.varZ[row]), 1.e-12);
        const double r = columns.r[row];
        const double z = columns.z[row];
        sw += w;
        swr += w * r;
        swr2 += w * r * r;
        swz += w * z;
        swrz += w * r * z;
      }
      const double det = (sw * swr2) - (swr * swr);
      const double z0 = ((swr2 * swz) - (swr * swrz)) / det;
      // The circle through the three points in x-y, and its distance to the axis.
      const double ax = columns.x[triple[0]];
      const double ay = columns.y[triple[0]];
      const double bx = columns.x[triple[1]];
      const double by = columns.y[triple[1]];
      const double cx = columns.x[triple[2]];
      const double cy = columns.y[triple[2]];
      const double d = 2. * ((ax * (by - cy)) + (bx * (cy - ay)) + (cx * (ay - by)));
      double dca = 0.;
      double radius = std::numeric_limits<double>::infinity();
      if (std::abs(d) > 1.e-12) {
        const double a2 = (ax * ax) + (ay * ay);
        const double b2 = (bx * bx) + (by * by);
        const double c2 = (cx * cx) + (cy * cy);
        const double ux = ((a2 * (by - cy)) + (b2 * (cy - ay)) + (c2 * (ay - by))) / d;
        const double uy = ((a2 * (cx - bx)) + (b2 * (ax - cx)) + (c2 * (bx - ax))) / d;
        dca = std::abs(std::hypot(ux, uy) - std::hypot(ax - ux, ay - uy));
        radius = std::hypot(ax - ux, ay - uy);
      } else {
        dca = std::abs((ax * cy) - (ay * cx)) / std::hypot(cx - ax, cy - ay);
      }
      const auto frame = frameIndex(columns.timePS[triple[1]]);
      Candidate candidate{
        .frame = frame,
        .zUM = std::llround(z0 * 1.e4),
        .z0 = z0,
        .sigmaZ0 = std::sqrt(swr2 / det),
        .straddles = frameIndex(columns.timePS[triple[0]]) != frame || frameIndex(columns.timePS[triple[2]]) != frame,
      };
      candidate.chi2RZ = fit.chi2RZ;
      candidate.dcaXY = dca;
      candidate.radius = radius;
      candidate.sharedFirst = firstShared.at({triple[0], triple[1]});
      candidate.sharedSecond = secondShared.at({triple[1], triple[2]});
      candidate.sector = static_cast<std::uint8_t>(std::min(15., std::floor(static_cast<double>(columns.phi[triple[1]]) * 16. / kTwoPi<double>)));
      if (const auto particle = commonParticle(mRows, triple)) {
        candidate.trueTriplet = true;
        candidate.particle = *particle;
        const auto info = mParticles->find(*particle);
        if (info != mParticles->end() && info->second.primary) {
          candidate.collision = static_cast<std::int64_t>(mCollisionIndex.at(collisionOf(*particle)));
        }
      }
      candidate.triple = triple;
      candidate.fit = fit;
      mCandidates.push_back(candidate);
    }
    std::ranges::sort(mCandidates, {}, [](const Candidate& c) { return std::pair{c.frame, c.zUM}; });
    // Every frame is indexed by now: their times by index, and the
    // candidates by their triple, for the replay.
    mFrameTimes.assign(mFrameIndex.size(), 0U);
    for (const auto& [time, frame] : mFrameIndex) {
      mFrameTimes[static_cast<std::uint32_t>(frame)] = time;
    }
    mByTriple.resize(mCandidates.size());
    for (std::size_t i = 0; i < mByTriple.size(); ++i) {
      mByTriple[i] = i;
    }
    std::ranges::sort(mByTriple, {}, [&](std::size_t i) { return mCandidates[i].triple; });
  }

  /// The candidate on \a triple (`mByTriple`).
  [[nodiscard]] std::size_t candidateOf(const Triple& triple) const
  {
    return *std::ranges::lower_bound(mByTriple, triple, {}, [&](std::size_t i) { return mCandidates[i].triple; });
  }

  /// The collision of \a row's first label: -2 for no particle, -1 for one
  /// whose collision is not in the index.
  [[nodiscard]] std::int64_t rowCollision(std::uint32_t row) const
  {
    const auto& truth = mRows[row];
    if (truth.count == 0U) {
      return -2;
    }
    const auto at = mCollisionIndex.find(collisionOf(truth.particles[0]));
    return at == mCollisionIndex.end() ? -1 : static_cast<std::int64_t>(at->second);
  }

  /// 68/95/99 % and the largest of \a values times \a scale, "n/a" for none.
  static std::string quantiles(std::vector<double> values, double scale)
  {
    if (values.empty()) {
      return "n/a";
    }
    return std::format("{:.0f} {:.0f} {:.0f} {:.0f}", quantile(values, 0.68) * scale, quantile(values, 0.95) * scale, quantile(values, 0.99) * scale, quantile(values, 1.) * scale);
  }

  void describeCandidates(std::vector<std::string>& lines) const
  {
    std::uint32_t primary = 0;
    std::uint32_t secondary = 0;
    std::uint32_t straddling = 0;
    std::uint32_t primaryStraddling = 0;
    std::vector<double> residuals;
    std::vector<double> pulls;
    for (const auto& c : mCandidates) {
      straddling += c.straddles ? 1U : 0U;
      if (c.collision >= 0) {
        ++primary;
        primaryStraddling += c.straddles ? 1U : 0U;
        const double dz = c.z0 - mCollisions[static_cast<std::uint32_t>(c.collision)].z;
        residuals.push_back(std::abs(dz));
        pulls.push_back(std::abs(dz) / c.sigmaZ0);
      } else if (c.trueTriplet) {
        ++secondary;
      }
    }
    const auto fake = mCandidates.size() - primary - secondary;
    lines.push_back(std::format("candidates {}: primary {} ({:.1f} %), secondary {} ({:.1f} %), fake {} ({:.1f} %); straddling frames {} ({} primary)", mCandidates.size(), primary, percent(primary, mCandidates.size()), secondary, percent(secondary, mCandidates.size()), fake, percent(fake, mCandidates.size()), straddling, primaryStraddling));
    lines.push_back(std::format("primary candidates' |z0 - z_true| 68/95/99/max [um]: {}; |pull| on the points' errors: {}", quantiles(residuals, 1.e4), quantiles(pulls, 1.)));
    {
      std::vector<double> chi2Primary;
      std::vector<double> chi2Fake;
      std::vector<double> dcaPrimary;
      std::vector<double> dcaFake;
      for (const auto& c : mCandidates) {
        if (c.collision >= 0) {
          chi2Primary.push_back(c.chi2RZ);
          dcaPrimary.push_back(c.dcaXY);
        } else if (!c.trueTriplet) {
          chi2Fake.push_back(c.chi2RZ);
          dcaFake.push_back(c.dcaXY);
        }
      }
      const auto spread = [](std::vector<double> values, double scale) {
        if (values.empty()) {
          return std::string{"n/a"};
        }
        const auto at = [&](double q) { return quantile(values, q) * scale; };
        return std::format("10% {:.3g} 50% {:.3g} 90% {:.3g} 99% {:.3g}", at(0.1), at(0.5), at(0.9), at(0.99));
      };
      lines.push_back(std::format("r-z chi2: primary {} | fake {}", spread(chi2Primary, 1.), spread(chi2Fake, 1.)));
      lines.push_back(std::format("dca xy [um]: primary {} | fake {}", spread(dcaPrimary, 1.e4), spread(dcaFake, 1.e4)));
    }
    std::size_t frames = 0;
    std::size_t busiest = 0;
    for (std::size_t begin = 0; begin < mCandidates.size();) {
      auto end = begin;
      while (end < mCandidates.size() && mCandidates[end].frame == mCandidates[begin].frame) {
        ++end;
      }
      ++frames;
      busiest = std::max(busiest, end - begin);
      begin = end;
    }
    std::uint32_t withInner = 0;
    std::uint32_t findable = 0;
    std::uint32_t findableWithoutInner = 0;
    std::map<std::int64_t, std::uint32_t> perFrame; // NOLINT(misc-const-correctness): written in a dependent call the check does not see
    for (const auto& collision : mCollisions) {
      withInner += collision.inner > 0U ? 1U : 0U;
      findable += collision.findable;
      findableWithoutInner += collision.inner == 0U ? collision.findable : 0U;
      if (collision.primaries > 0U) {
        ++perFrame[collision.frame];
      }
    }
    std::array<std::uint32_t, 5> sharing{};
    for (const auto& [frame, count] : perFrame) {
      ++sharing[std::min<std::size_t>(count, sharing.size() - 1U)];
    }
    lines.push_back(
      std::format("frames with candidates {}, the busiest {} candidates; collisions {} ({} with an inner primary above {:.2f} GeV), "
                  "findable primaries {} ({} in collisions without one); frames by collisions 1/2/3/4+: {} {} {} {}",
                  frames, busiest, mCollisions.size(), withInner, mPassMinPtGeV, findable, findableWithoutInner, sharing[1], sharing[2], sharing[3], sharing[4]));
  }

  /// Each triplet's two tests in units of its own error, at
  /// its own momentum -- pT from the circle's radius (|B2C Bz| R), 1/(beta p)^2
  /// for the pion hypothesis of the pass (the triplet's own beta, not the
  /// floor's), none for a straight line.
  /// The transverse one: the circle's signed distance to the axis over the
  /// variance its own Jacobian gives -- by finite differences, the points'
  /// r-phi errors, and each barrel scatterer inside the third point (the
  /// layers' bands and the gaps the line crosses) as an azimuthal kick that
  /// moves the points beyond it by kick (r_i - r_s) across the track -- and
  /// the beam's transverse spread.
  /// The r-z one: the dip angle's kink at the middle point over the points'
  /// z errors, each chord with its own derivative, and the kink's scattering
  /// (`tripletScattering`: the middle point's band and the gaps
  /// between) rescaled from the floor's 1/(beta p)^2 to the triplet's.
  struct TripletPulls {
    double dca = 0.;
    double rz = 0.;
    double ptGeV = 0.; ///< from the radius, infinite for a straight line
  };

  [[nodiscard]] TripletPulls tripletPulls(const Candidate& c) const
  {
    if (!mPass) {
      throw std::logic_error("SeedingVertexStudy: triplet pulls before a pass was observed");
    }
    const auto columns = mFrame->measurements();
    const auto a = pairPointAt(columns, c.triple[0]);
    const auto b = pairPointAt(columns, c.triple[1]);
    const auto d = pairPointAt(columns, c.triple[2]);
    const auto& table = *mPass->material;
    const auto& cut = mPass->pairCut;
    TripletPulls out;
    const bool curved = std::isfinite(c.radius) && c.radius > 0.;
    out.ptGeV = curved ? static_cast<double>(cut.momentumCurvature) * c.radius : std::numeric_limits<double>::infinity();
    const double slope = static_cast<double>(d.z - a.z) / static_cast<double>(d.r - a.r);
    const double g = std::sqrt(1. + (slope * slope));
    const auto mass2 = static_cast<double>(cut.mass2);
    // 1/(beta p)^2 at the triplet's pT, and the floor's, as the pair cut has it.
    const double ownInvPt2 = curved ? (1. + (mass2 / (out.ptGeV * out.ptGeV))) / (out.ptGeV * out.ptGeV) : 0.;
    const double scale = cut.invBetaMomentum2 > 0.F ? ownInvPt2 / static_cast<double>(cut.invBetaMomentum2) : 0.;
    // Transverse.
    const std::array<Vec2D, 3> points{{{a.x, a.y}, {b.x, b.y}, {d.x, d.y}}};
    const Vec3D radii{a.r, b.r, d.r};
    const auto dcaOf = [&](const std::array<Vec2D, 3>& p) { return axisCircle(p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1]).dca; };
    const double dca0 = dcaOf(points);
    constexpr double kStep = 1.e-5; // [cm]
    double varPoints = 0.;
    const Vec3D varRPhi{a.varRPhi, b.varRPhi, d.varRPhi};
    for (std::uint32_t i = 0; i < 3U; ++i) {
      auto moved = points;
      moved[i][0] += -kStep * points[i][1] / radii[i];
      moved[i][1] += kStep * points[i][0] / radii[i];
      const double derivative = (dcaOf(moved) - dca0) / kStep;
      varPoints += derivative * derivative * varRPhi[i];
    }
    // Across the track: perpendicular to the chord from the first point to the third.
    const double chordX = points[2][0] - points[0][0];
    const double chordY = points[2][1] - points[0][1];
    const double chord = std::hypot(chordX, chordY);
    const double nx = -chordY / chord;
    const double ny = chordX / chord;
    double varScattering = 0.;
    // Highland's factor of material x along the line at the candidate's
    // beta, p = pT g, as `k g` (`kick`'s normal-incidence form).
    const double momentum2 = out.ptGeV * out.ptGeV * g * g;
    const auto factor = [&](double x) { return static_cast<double>(materialKick(static_cast<Scalar>(x), logOf(static_cast<Scalar>(x)), static_cast<Scalar>(std::log(momentum2 / (momentum2 + mass2))))) / g; };
    const auto kick = [&](double rs, double k) {
      if (!(rs < radii[2]) || !(k > 0.)) {
        return;
      }
      auto moved = points;
      for (std::uint32_t i = 0; i < 3U; ++i) {
        if (radii[i] > rs) {
          moved[i][0] += kStep * (radii[i] - rs) * nx;
          moved[i][1] += kStep * (radii[i] - rs) * ny;
        }
      }
      const double derivative = (dcaOf(moved) - dca0) / kStep;
      // theta0^2 = k g / (beta p)^2 at p = pT g; the azimuthal kick theta0 g.
      const double theta2 = k * g * (1. + (mass2 / (out.ptGeV * out.ptGeV * g * g))) / (out.ptGeV * out.ptGeV * g * g);
      varScattering += derivative * derivative * theta2 * g * g;
    };
    // The material as kicks (LinkMaterial.h): each gap at its mean place,
    // each node at its layer's point.
    const std::array<LayerID, 3> layers{mRows[c.triple[0]].layer, mRows[c.triple[1]].layer, mRows[c.triple[2]].layer};
    const std::array<const PairPoint*, 3> at{&a, &b, &d};
    const auto nodeX = [&](std::uint32_t i) {
      const auto& p = *at[i];
      const auto& node = table.node(layers[i], p.x, p.y, secondCoordinate<Det>(layers[i], p.r, p.z));
      return static_cast<double>(node.x) * g;
    };
    if (curved) {
      const auto& vertexGap = table.vertexGap(layers[0], a.x, a.y, static_cast<Scalar>(c.z0), secondCoordinate<Det>(layers[0], a.r, a.z));
      kick(static_cast<double>(vertexGap.m1) * radii[0], factor(static_cast<double>(vertexGap.x) * g));
      for (std::uint32_t i = 0; i < 2U; ++i) {
        kick(radii[i], factor(nodeX(i)));
        const std::int32_t link = table.link(layers[i], layers[i + 1U]);
        if (link >= 0) {
          const auto& p = *at[i];
          const auto& q = *at[i + 1U];
          const auto gap = gapAlong<Det>(table.gap(table.gapRow(static_cast<std::uint32_t>(link), p.x, p.y, secondCoordinate<Det>(layers[i], p.r, p.z)), layers[i + 1U], secondCoordinate<Det>(layers[i + 1U], q.r, q.z)), layers[i], layers[i + 1U], p, q);
          kick(radii[i] + (static_cast<double>(gap.m1) * (radii[i + 1U] - radii[i])), factor(gap.x));
        }
      }
    }
    out.dca = static_cast<double>(c.fit.dcaCM) / std::sqrt(varPoints + varScattering + static_cast<double>(mBeamVarTransverse));
    // r-z: the kink of the dip angle at the middle point, each chord with its own derivative.
    const auto d1 = static_cast<double>(b.r - a.r);
    const auto d2 = static_cast<double>(d.r - b.r);
    const double t1 = static_cast<double>(b.z - a.z) / d1;
    const double t2 = static_cast<double>(d.z - b.z) / d2;
    const double a1 = 1. / (1. + (t1 * t1));
    const double a2 = 1. / (1. + (t2 * t2));
    const double varKink = (a1 * a1 * static_cast<double>(a.varZ) / (d1 * d1)) + ((a1 / d1) + (a2 / d2)) * ((a1 / d1) + (a2 / d2)) * static_cast<double>(b.varZ) + (a2 * a2 * static_cast<double>(d.varZ) / (d2 * d2));
    const std::int32_t ab = table.link(layers[0], layers[1]);
    const std::int32_t bd = table.link(layers[1], layers[2]);
    const double varKinkScattering = ab >= 0 && bd >= 0 ? static_cast<double>(study::tripletScattering<Det>(table, cut, static_cast<std::uint32_t>(ab), static_cast<std::uint32_t>(bd), a, b, d)) * scale : 0.;
    out.rz = (std::atan(t2) - std::atan(t1)) / std::sqrt(varKink + varKinkScattering);
    return out;
  }

  /// The pulls of the true primary triplets by their true pT and |eta|, the
  /// true secondaries' and the combinatorial ones' (|pull| at 50/68/95/99 %,
  /// the transverse one's mean), the radius's pT against the truth, and how
  /// many of each class cuts in sigmas keep against the absolute cuts.
  void describePulls(std::vector<std::string>& lines) const
  {
    if (!mPass) {
      return; // no slice of the iteration
    }
    struct Class {
      std::string name;
      std::vector<double> dca;
      std::vector<double> rz;
      std::vector<double> ptRatio;
      /// |z at the beam - the collision's true z| over the error the
      /// seeding vertexer weighs the candidate by (`candidateWeight`), true primaries.
      std::vector<double> z0;
      double dcaSum = 0.;
      std::array<std::uint64_t, 5> both{}, onlyDca{}, onlyRz{};
      std::uint64_t absolute = 0U;
      std::uint64_t absoluteChi2 = 0U;
      std::uint64_t absoluteDca = 0U;
    };
    constexpr std::array<double, 5> kSigmas{2., 3., 4., 5., 6.};
    constexpr std::array<double, 6> kPtEdges{0., 0.3, 0.5, 1., 2., 1.e30};
    std::vector<Class> classes;
    for (std::size_t bin = 0; bin + 1U < kPtEdges.size(); ++bin) {
      classes.push_back({
        .name = bin + 2U < kPtEdges.size() ? std::format("true primary, pT {}-{} GeV", kPtEdges[bin], kPtEdges[bin + 1U]) : std::format("true primary, pT > {} GeV", kPtEdges[bin]),
        .dca = {},
        .rz = {},
        .ptRatio = {},
        .z0 = {},
      });
    }
    classes.push_back({.name = "true primary, |eta| < 1", .dca = {}, .rz = {}, .ptRatio = {}, .z0 = {}});
    classes.push_back({.name = "true primary, |eta| > 1", .dca = {}, .rz = {}, .ptRatio = {}, .z0 = {}});
    classes.push_back({.name = "true primary, all", .dca = {}, .rz = {}, .ptRatio = {}, .z0 = {}});
    classes.push_back({.name = "true secondary", .dca = {}, .rz = {}, .ptRatio = {}, .z0 = {}});
    classes.push_back({.name = "combinatorial", .dca = {}, .rz = {}, .ptRatio = {}, .z0 = {}});
    const auto& settings = mStage.settings();
    for (const auto& c : mCandidates) {
      if (c.fit.status != SeedingVertexCandidateStatus::kAccepted) {
        continue;
      }
      const auto pulls = tripletPulls(c);
      std::vector<std::size_t> into;
      double ptTrue = 0.;
      if (c.trueTriplet && c.collision >= 0) {
        const auto& info = mParticles->at(c.particle);
        ptTrue = static_cast<double>(info.pt);
        std::size_t bin = 0;
        while (bin + 2U < kPtEdges.size() && ptTrue >= kPtEdges[bin + 1U]) {
          ++bin;
        }
        into = {bin, std::abs(info.eta) < 1.F ? kPtEdges.size() - 1U : kPtEdges.size(), kPtEdges.size() + 1U};
      } else {
        into = {c.trueTriplet ? kPtEdges.size() + 2U : kPtEdges.size() + 3U};
      }
      const bool chi2In = !settings.cutsChi2RZ(c.fit.chi2RZ);
      const bool dcaAbsolute = !settings.cutsDca(c.fit.dcaCM, c.fit.varDca);
      const bool absolute = chi2In && dcaAbsolute;
      for (const auto k : into) {
        auto& out = classes[k];
        out.dca.push_back(std::abs(pulls.dca));
        out.rz.push_back(std::abs(pulls.rz));
        out.dcaSum += pulls.dca;
        if (ptTrue > 0.) {
          out.ptRatio.push_back(pulls.ptGeV / ptTrue);
          const double dzUM = static_cast<double>(c.fit.zUM) - (mCollisions[static_cast<std::uint32_t>(c.collision)].z * 1.e4);
          out.z0.push_back(std::abs(dzUM) / std::sqrt(static_cast<double>(kVertexWeightScale) / static_cast<double>(std::max<std::uint64_t>(c.fit.weight, 1U))));
        }
        out.absolute += absolute ? 1U : 0U;
        out.absoluteChi2 += chi2In ? 1U : 0U;
        out.absoluteDca += dcaAbsolute ? 1U : 0U;
        for (std::size_t s = 0; s < kSigmas.size(); ++s) {
          const bool dcaIn = std::abs(pulls.dca) < kSigmas[s];
          const bool rzIn = std::abs(pulls.rz) < kSigmas[s];
          out.both[s] += dcaIn && rzIn ? 1U : 0U;
          out.onlyDca[s] += dcaIn ? 1U : 0U;
          out.onlyRz[s] += rzIn ? 1U : 0U;
        }
      }
    }
    const auto at = [](std::vector<double>& values, double q) { return values.empty() ? std::numeric_limits<double>::quiet_NaN() : quantile(values, q); };
    lines.push_back(
      std::format("triplet pulls: the triplets past the pass's cuts; |pull| 50/68/95/99 %, transverse and r-z; the transverse "
                  "pull's mean; the radius's pT over the true one 16/50/84 %; the z at the beam against the true collision's over the seeding vertexer's error, |pull| 50/68/95/99 %; kept by both pulls < 2/3/4/5/6 sigma; by the absolute cuts "
                  "(chi2 {}, dca within {} of its own error)",
                  settings.maxChi2RZ, settings.dcaNSigma));
    for (auto& out : classes) {
      const auto n = out.dca.size();
      if (n == 0U) {
        continue;
      }
      const auto share = [&](std::uint64_t kept) { return std::format("{:.3f}", fraction(static_cast<double>(kept), static_cast<double>(n))); };
      std::string kept;
      for (std::size_t s = 0; s < kSigmas.size(); ++s) {
        kept += std::format(" {}", share(out.both[s]));
      }
      std::string dcaOnly;
      std::string rzOnly;
      for (std::size_t s = 0; s < kSigmas.size(); ++s) {
        dcaOnly += std::format(" {}", share(out.onlyDca[s]));
        rzOnly += std::format(" {}", share(out.onlyRz[s]));
      }
      const double mean = out.dcaSum / static_cast<double>(n);
      lines.push_back(
        std::format("  {}: {} | dca {:.2f} {:.2f} {:.2f} {:.2f} mean {:+.2f} | rz {:.2f} {:.2f} {:.2f} {:.2f} | pT ratio {:.2f} {:.2f} {:.2f} | z0 {:.2f} {:.2f} {:.2f} {:.2f} | "
                    "kept both{} | dca only{} | rz only{} | absolute {} (chi2 {}, dca {})",
                    out.name, n, at(out.dca, 0.5), at(out.dca, 0.68), at(out.dca, 0.95), at(out.dca, 0.99), mean, at(out.rz, 0.5), at(out.rz, 0.68), at(out.rz, 0.95), at(out.rz, 0.99), at(out.ptRatio, 0.16), at(out.ptRatio, 0.5), at(out.ptRatio, 0.84), at(out.z0, 0.5), at(out.z0, 0.68), at(out.z0, 0.95), at(out.z0, 0.99), kept, dcaOnly, rzOnly, share(out.absolute), share(out.absoluteChi2), share(out.absoluteDca)));
    }
  }

  struct Vertex {
    std::int64_t frame = 0;
    double zUM = 0.;
    std::uint32_t contributors = 0U;
    std::int64_t collision = -1; ///< the majority; -1 background
  };

  struct Score {
    std::vector<Vertex> vertices;
    std::vector<std::int64_t> claimedBy; ///< per candidate, its vertex, -1 free, -2 cut or not kept
    std::vector<std::int64_t> best;      ///< per collision, its vertex with the most contributors, or -1
    std::uint32_t fakes = 0U;
    std::uint32_t splits = 0U;
    std::uint32_t merged = 0U;
  };

  /// The seeding vertexer's vertices and claims scored: each vertex's frame and
  /// majority from the candidates it claimed.
  [[nodiscard]] Score stageScore() const
  {
    std::vector<std::int64_t> claimedBy;
    auto vertices = stageVertices(claimedBy);
    return scoreClaims(std::move(vertices), std::move(claimedBy));
  }

  /// The seeding vertexer's vertices as `stageScore` scores them, and which vertex
  /// claimed each candidate.
  std::vector<Vertex> stageVertices(std::vector<std::int64_t>& claimedBy) const
  {
    claimedBy.assign(mCandidates.size(), -2);
    std::vector<Vertex> vertices(mStageVertices.size());
    for (std::size_t i = 0; i < mCandidates.size(); ++i) {
      const auto found = mStageClaims.find(mCandidates[i].triple);
      claimedBy[i] = found == mStageClaims.end() ? -2 : found->second;
      if (claimedBy[i] >= 0) {
        auto& vertex = vertices[static_cast<std::uint32_t>(claimedBy[i])];
        vertex.frame = mCandidates[i].frame;
        ++vertex.contributors;
      }
    }
    for (std::size_t v = 0; v < vertices.size(); ++v) {
      vertices[v].zUM = static_cast<double>(mStageVertices[v].z) * 1.e4;
    }
    return vertices;
  }

  [[nodiscard]] Score scoreClaims(std::vector<Vertex> vertices, std::vector<std::int64_t> claimedBy) const
  {
    Score result;
    result.vertices = std::move(vertices);
    result.claimedBy = std::move(claimedBy);
    std::vector<std::map<std::int64_t, std::uint32_t>> labels(result.vertices.size());
    std::vector<std::map<std::int64_t, std::uint32_t>> wentTo(mCollisions.size());
    std::vector<std::uint32_t> contributors;
    contributors.reserve(result.vertices.size());
    for (const auto& vertex : result.vertices) {
      contributors.push_back(vertex.contributors);
    }
    for (std::size_t i = 0; i < mCandidates.size(); ++i) {
      const auto collision = mCandidates[i].collision;
      const auto vertex = result.claimedBy[i];
      if (vertex >= 0) {
        ++labels[static_cast<std::uint32_t>(vertex)][collision];
      }
      if (collision >= 0) {
        ++wentTo[static_cast<std::uint32_t>(collision)][vertex];
      }
    }
    auto assigned = scoreVertexClaims(labels, contributors, wentTo);
    for (std::size_t v = 0; v < result.vertices.size(); ++v) {
      result.vertices[v].collision = assigned.collision[v];
    }
    result.best = std::move(assigned.best);
    result.fakes = assigned.fakes;
    result.splits = assigned.splits;
    result.merged = assigned.merged;
    return result;
  }

  /// \a result as one row at \a settings: the settings; the vertices, the
  /// collisions found, the efficiency for those with an inner primary, the
  /// findable primaries covered; fakes, splits, merged; the most vertices in
  /// one frame, in three consecutive frames with candidates, frames over 8;
  /// the found vertices' |dz| 68/95/99 % and largest [um]; the median
  /// contributors.
  [[nodiscard]] std::string describe(const Score& result, const Settings& settings) const
  {
    std::uint32_t found = 0U;
    std::uint32_t withInner = 0U;
    std::uint32_t foundWithInner = 0U;
    std::uint64_t covered = 0U;
    std::uint64_t findable = 0U;
    std::vector<double> residuals;
    std::vector<double> contributors;
    for (std::size_t c = 0; c < mCollisions.size(); ++c) {
      const auto& collision = mCollisions[c];
      findable += collision.findable;
      withInner += collision.inner > 0U ? 1U : 0U;
      if (result.best[c] < 0) {
        continue;
      }
      const auto& vertex = result.vertices[static_cast<std::uint32_t>(result.best[c])];
      ++found;
      foundWithInner += collision.inner > 0U ? 1U : 0U;
      covered += collision.findable;
      residuals.push_back(std::abs(vertex.zUM - (collision.z * 1.e4)));
      contributors.push_back(vertex.contributors);
    }
    // Vertices per frame, the frames in time order.
    std::map<std::uint32_t, std::uint32_t> perFrame;
    for (const auto& [time, frame] : mFrameIndex) {
      perFrame[time] = 0U;
    }
    for (const auto& vertex : result.vertices) {
      ++perFrame[mFrameTimes[static_cast<std::uint32_t>(vertex.frame)]];
    }
    std::vector<std::uint32_t> counts;
    for (const auto& [time, count] : perFrame) {
      if (count > 0U) {
        counts.push_back(count);
      }
    }
    std::uint32_t most = 0U;
    std::uint32_t mostThree = 0U;
    std::uint32_t over = 0U;
    for (std::size_t f = 0; f < counts.size(); ++f) {
      most = std::max(most, counts[f]);
      over += counts[f] > 8U ? 1U : 0U;
      mostThree = std::max(mostThree, counts[f] + (f > 0U ? counts[f - 1U] : 0U) + (f + 1U < counts.size() ? counts[f + 1U] : 0U));
    }
    return std::format("{:4.0f} {:4.0f} {:5d} {:5d} {:4d} {:2.0f} | {:8d} {:6d}/{:<5d} {:6.1f} % {:8d}/{:<8d} | {:5d} {:6d} {:6d} | {:4d} {:4d} {:4d} | {:>24} | {:.0f}", settings.maxChi2RZ, settings.dcaNSigma, settings.windowUM, settings.claimUM, settings.minContributors, settings.significance, result.vertices.size(), found, mCollisions.size(), percent(foundWithInner, withInner), covered, findable, result.fakes, result.splits, result.merged, most, mostThree, over, quantiles(residuals, 1.), median(contributors));
  }

  /// The efficiency table, its lines, and the diagnostics of the fakes and
  /// the missed collisions.
  struct Efficiency {
    std::string table;
    std::vector<std::string> diagnostics;
  };

  /// Each frame's strongest of \a vertices: the first of the most
  /// contributors.
  [[nodiscard]] static std::map<std::int64_t, std::size_t> strongestByFrame(const std::vector<Vertex>& vertices)
  {
    std::map<std::int64_t, std::size_t> strongest;
    for (std::size_t v = 0; v < vertices.size(); ++v) {
      const auto [at, inserted] = strongest.try_emplace(vertices[v].frame, v);
      if (!inserted && vertices[at->second].contributors < vertices[v].contributors) {
        at->second = v;
      }
    }
    return strongest;
  }

  /// \a result's efficiency by the collisions' inner primaries and by their
  /// findable ones at \a settings, \a who naming whose list it is, and the
  /// diagnostics of its fakes and missed collisions.
  [[nodiscard]] Efficiency efficiencyByMultiplicity(const Settings& settings, const Score& result, std::string_view who) const
  {
    Efficiency out;
    constexpr std::array<std::uint32_t, 8> kEdges{0U, 1U, 3U, 5U, 10U, 20U, 50U, 100U};
    std::array<std::uint32_t, kEdges.size()> all{};
    std::array<std::uint32_t, kEdges.size()> found{};
    std::array<std::uint64_t, kEdges.size()> findable{};
    std::array<std::uint64_t, kEdges.size()> covered{};
    for (std::size_t c = 0; c < mCollisions.size(); ++c) {
      const auto& collision = mCollisions[c];
      std::size_t bin = 0;
      while (bin + 1U < kEdges.size() && collision.inner >= kEdges[bin + 1U]) {
        ++bin;
      }
      ++all[bin];
      findable[bin] += collision.findable;
      if (result.best[c] >= 0) {
        ++found[bin];
        covered[bin] += collision.findable;
      }
    }
    {
      // Where the fakes are: their contributors and their distance to their
      // frame's strongest vertex; the same for the real vertices that are not
      // their frame's strongest (pile-up).
      const auto strongest = strongestByFrame(result.vertices);
      std::vector<double> fakeContributors;
      std::vector<double> fakeDistance;
      std::vector<double> fakeRatio;
      std::vector<double> pileContributors;
      std::vector<double> pileDistance;
      std::vector<double> pileRatio;
      for (std::size_t v = 0; v < result.vertices.size(); ++v) {
        const auto& vertex = result.vertices[v];
        const auto& top = result.vertices[strongest.at(vertex.frame)];
        if (strongest.at(vertex.frame) == v) {
          continue;
        }
        const double distance = std::abs(vertex.zUM - top.zUM);
        const double ratio = static_cast<double>(vertex.contributors) / static_cast<double>(top.contributors);
        if (vertex.collision < 0) {
          fakeContributors.push_back(vertex.contributors);
          fakeDistance.push_back(distance);
          fakeRatio.push_back(ratio);
        } else if (result.best[static_cast<std::uint32_t>(vertex.collision)] == static_cast<std::int64_t>(v)) {
          pileContributors.push_back(vertex.contributors);
          pileDistance.push_back(distance);
          pileRatio.push_back(ratio);
        }
      }
      const auto lowQuantiles = [](std::vector<double> values, double scale) {
        if (values.empty()) {
          return std::string{"n/a"};
        }
        const auto at = [&](double q) { return quantile(values, q) * scale; };
        return std::format("min {:.3g} 5% {:.3g} 50% {:.3g} 95% {:.3g} max {:.3g}", at(0.), at(0.05), at(0.5), at(0.95), at(1.));
      };
      {
        std::vector<std::uint16_t> sectors(result.vertices.size(), 0U);
        std::vector<std::uint32_t> trueCount(result.vertices.size(), 0U);
        std::vector<std::map<std::uint64_t, std::uint32_t>> byParticle(result.vertices.size());
        for (std::size_t i = 0; i < mCandidates.size(); ++i) {
          const auto v = result.claimedBy[i];
          if (v < 0) {
            continue;
          }
          const auto& c = mCandidates[i];
          sectors[static_cast<std::uint32_t>(v)] |= static_cast<std::uint16_t>(1U << c.sector);
          if (c.trueTriplet) {
            ++trueCount[static_cast<std::uint32_t>(v)];
            ++byParticle[static_cast<std::uint32_t>(v)][c.particle];
          }
        }
        std::vector<double> fakeSectors;
        std::vector<double> realSectors;
        std::vector<double> fakeTrue;
        std::vector<double> fakeTop;
        std::vector<double> realTop;
        for (std::size_t v = 0; v < result.vertices.size(); ++v) {
          const auto& vertex = result.vertices[v];
          const double n = vertex.contributors;
          std::uint32_t top = 0U;
          for (const auto& [particle, count] : byParticle[v]) {
            top = std::max(top, count);
          }
          if (vertex.collision < 0) {
            fakeSectors.push_back(std::popcount(sectors[v]));
            fakeTrue.push_back(trueCount[v] / n);
            fakeTop.push_back(top / n);
          } else if (result.best[static_cast<std::uint32_t>(vertex.collision)] == static_cast<std::int64_t>(v)) {
            realSectors.push_back(std::popcount(sectors[v]));
            realTop.push_back(top / n);
          }
        }
        out.diagnostics.push_back(std::format("  fakes: azimuth sectors of 16 hit {}; true-triplet share {}; one particle's share {}", lowQuantiles(fakeSectors, 1.), lowQuantiles(fakeTrue, 1.), lowQuantiles(fakeTop, 1.)));
        out.diagnostics.push_back(std::format("  real: azimuth sectors of 16 hit {}; one particle's share {}", lowQuantiles(realSectors, 1.), lowQuantiles(realTop, 1.)));
      }
      out.diagnostics.push_back(std::format("  fakes not their frame's strongest ({}): contributors {}; |dz| to the strongest [mm] {}; contributors / strongest's {}", fakeContributors.size(), lowQuantiles(fakeContributors, 1.), lowQuantiles(fakeDistance, 1.e-3), lowQuantiles(fakeRatio, 1.)));
      out.diagnostics.push_back(std::format("  real pile-up vertices ({}): contributors {}; |dz| to the strongest [mm] {}; contributors / strongest's {}", pileContributors.size(), lowQuantiles(pileContributors, 1.), lowQuantiles(pileDistance, 1.e-3), lowQuantiles(pileRatio, 1.)));
    }
    // The missed collisions with 20 inner primaries or more, and why.
    for (std::size_t c = 0; c < mCollisions.size(); ++c) {
      const auto& collision = mCollisions[c];
      if (result.best[c] >= 0 || collision.inner < 20U) {
        continue;
      }
      std::map<std::int64_t, std::uint32_t> claims; // NOLINT(misc-const-correctness): written in a dependent call the check does not see
      std::uint32_t own = 0U;
      for (std::size_t i = 0; i < mCandidates.size(); ++i) {
        if (mCandidates[i].collision == static_cast<std::int64_t>(c)) {
          ++own;
          ++claims[result.claimedBy[i]];
        }
      }
      std::string where;
      for (const auto& [claim, count] : claims) {
        where += claim >= 0 ? std::format(" vertex of collision {} at {:.4f} cm: {}", result.vertices[static_cast<std::uint32_t>(claim)].collision, result.vertices[static_cast<std::uint32_t>(claim)].zUM * 1.e-4, count) : std::format(" {}: {}", claim == -1 ? "free" : "cut", count);
      }
      out.diagnostics.push_back(std::format("  missed collision {}: z {:.4f} cm, inner {}, findable {}, candidates {};{}", c, collision.z, collision.inner, collision.findable, own, where));
    }
    std::string& line = out.table;
    line = std::format("{}efficiency by inner primaries (chi2 {}, dca {} sigma, w {} um, claim {} um, minC {}, k {}): bin found/all (findable primaries covered/all):", who, settings.maxChi2RZ, settings.dcaNSigma, settings.windowUM, settings.claimUM, settings.minContributors, settings.significance);
    for (std::size_t bin = 0; bin < kEdges.size(); ++bin) {
      line += std::format(" [{}{}] {}/{} ({}/{})", kEdges[bin], bin + 1U < kEdges.size() ? std::format("-{}", kEdges[bin + 1U] - 1U) : std::string{"+"}, found[bin], all[bin], covered[bin], findable[bin]);
    }
    // The same by the collision's findable primaries, which do not depend on
    // the pass's pT floor: passes at different floors compare bin by bin.
    constexpr std::array<std::uint32_t, 10> kFindableEdges{0U, 10U, 20U, 50U, 100U, 200U, 500U, 1000U, 2500U, 5000U};
    std::array<std::uint32_t, kFindableEdges.size()> allByFindable{};
    std::array<std::uint32_t, kFindableEdges.size()> foundByFindable{};
    for (std::size_t c = 0; c < mCollisions.size(); ++c) {
      std::size_t bin = 0;
      while (bin + 1U < kFindableEdges.size() && mCollisions[c].findable >= kFindableEdges[bin + 1U]) {
        ++bin;
      }
      ++allByFindable[bin];
      foundByFindable[bin] += result.best[c] >= 0 ? 1U : 0U;
    }
    line += std::format("\n{}efficiency by findable primaries: bin found/all:", who);
    for (std::size_t bin = 0; bin < kFindableEdges.size(); ++bin) {
      line += std::format(" [{}{}] {}/{}", kFindableEdges[bin], bin + 1U < kFindableEdges.size() ? std::format("-{}", kFindableEdges[bin + 1U] - 1U) : std::string{"+"}, foundByFindable[bin], allByFindable[bin]);
    }
    return out;
  }

  /// What a vertex is made of, over its claimed candidates:
  /// whether it is its frame's strongest, the share of true triplets, of
  /// triplets with two measurements of one particle, and of the measurements
  /// by origin -- no particle (QED, noise), the frame's strongest vertex's
  /// collision (dense; 0 for the strongest itself), the vertex's own, another
  /// -- and the medians of the candidates' transverse dca [um], r-z chi2,
  /// circle radius [m] and most shared tracklet.
  struct Makeup {
    bool strongest = false;
    /// Of its candidates, the share with a measurement that a candidate past
    /// the table's cuts within its reach (`claimReach`) of the centre of the
    /// frame's strongest vertex's round, at that round's claim (within the
    /// window of that centre), also has: what that vertex would own if it
    /// owned its candidates' measurements; 0 for the strongest itself.
    double reuseClaim = 0.;
    double reuseWindow = 0.;
    std::array<double, 6> shares{}; ///< true, pair, no particle, dense, own, other
    double dcaUM = 0.;
    double chi2RZ = 0.;
    double radiusM = 0.;
    double shared = 0.;
    /// Its claimed candidates' agreement: the z chi2 about the vertex in their
    /// own z0 errors (the weights) per n - 1, and the transverse chi2 of their
    /// distances to the axis in their own errors (`dcaVariance`) per n.
    double zChi2Ndf = 0.;
    double dcaChi2Ndf = 0.;
  };

  struct ReplayRun;

  /// \a run, the replay at the seeding vertexer's settings, has its rounds.
  [[nodiscard]] std::vector<Makeup> makeup(const std::vector<Vertex>& vertices, const std::vector<std::int64_t>& claims, const ReplayRun& run) const
  {
    if (run.listedToId.size() != vertices.size()) {
      throw std::logic_error("SeedingVertexStudy: the replay lists other vertices than the seeding vertexer");
    }
    const auto strongest = strongestByFrame(vertices);
    std::vector<std::vector<std::size_t>> claimed(vertices.size());
    for (std::size_t i = 0; i < mCandidates.size(); ++i) {
      if (claims[i] >= 0) {
        claimed[static_cast<std::uint32_t>(claims[i])].push_back(i);
      }
    }
    // Per frame, the measurements of the candidates past the table's cuts
    // within the strongest vertex's claim, by their reach, and its window.
    const auto& cuts = mStage.settings();
    std::map<std::int64_t, std::pair<std::unordered_set<std::uint32_t>, std::unordered_set<std::uint32_t>>> owned;
    for (const auto& [frame, top] : strongest) {
      owned[frame];
    }
    for (const auto& c : mCandidates) {
      const auto frame = strongest.find(c.frame);
      if (frame == strongest.end() || cuts.cutsChi2RZ(c.fit.chi2RZ) || cuts.cutsDca(c.fit.dcaCM, c.fit.varDca)) {
        continue;
      }
      const auto& round = run.vertices[static_cast<std::uint32_t>(run.listedToId[frame->second])];
      const auto centre = static_cast<Scalar>(round.centreUM);
      auto& [inClaim, inWindow] = owned[c.frame];
      if (withinZ(c.fit.zUM, centre, claimReach(c.fit.reachWeight, round.claimUM, cuts.clipNSigma))) {
        inClaim.insert(c.triple.begin(), c.triple.end());
      }
      if (withinZ(c.fit.zUM, centre, static_cast<Scalar>(cuts.windowUM))) {
        inWindow.insert(c.triple.begin(), c.triple.end());
      }
    }
    std::vector<Makeup> out(vertices.size());
    for (std::size_t v = 0; v < vertices.size(); ++v) {
      const auto& vertex = vertices[v];
      const auto top = strongest.at(vertex.frame);
      const auto dense = top == v ? std::int64_t{-3} : vertices[top].collision;
      auto& m = out[v];
      m.strongest = top == v;
      std::vector<double> dca;
      std::vector<double> chi2;
      std::vector<double> radius;
      std::vector<double> shared;
      double zChi2 = 0.;
      double dcaChi2 = 0.;
      for (const auto i : claimed[v]) {
        const auto& c = mCandidates[i];
        const double dzUM = static_cast<double>(c.fit.zUM) - static_cast<double>(vertex.zUM);
        zChi2 += dzUM * dzUM * static_cast<double>(c.fit.weight) / static_cast<double>(kVertexWeightScale);
        dcaChi2 += c.fit.varDca > 0.F ? static_cast<double>(c.fit.dcaCM) * static_cast<double>(c.fit.dcaCM) / static_cast<double>(c.fit.varDca) : 0.;
        m.shares[0] += c.trueTriplet ? 1. : 0.;
        bool pair = false;
        for (const auto& [first, second] : {std::pair{0U, 1U}, std::pair{1U, 2U}, std::pair{0U, 2U}}) {
          const auto& row = mRows[c.triple[first]];
          for (std::uint32_t k = 0; k < row.count && !pair; ++k) {
            pair = mRows[c.triple[second]].carries(row.particles[k]);
          }
        }
        m.shares[1] += pair ? 1. : 0.;
        if (!m.strongest) {
          const auto& [inClaim, inWindow] = owned.at(vertex.frame);
          m.reuseClaim += std::ranges::any_of(c.triple, [&](std::uint32_t row) { return inClaim.contains(row); }) ? 1. : 0.;
          m.reuseWindow += std::ranges::any_of(c.triple, [&](std::uint32_t row) { return inWindow.contains(row); }) ? 1. : 0.;
        }
        for (const auto row : c.triple) {
          const auto origin = rowCollision(row);
          m.shares[origin == -2 ? 2U : (origin >= 0 && origin == dense)            ? 3U
                                     : (origin >= 0 && origin == vertex.collision) ? 4U
                                                                                   : 5U] += 1. / 3.;
        }
        dca.push_back(c.dcaXY * 1.e4);
        chi2.push_back(c.chi2RZ);
        radius.push_back(std::isfinite(c.radius) ? c.radius * 1.e-2 : 1.e3);
        shared.push_back(std::max(c.sharedFirst, c.sharedSecond));
      }
      const auto n = std::max<double>(1., static_cast<double>(claimed[v].size()));
      for (auto& share : m.shares) {
        share /= n;
      }
      m.reuseClaim /= n;
      m.reuseWindow /= n;
      m.dcaUM = median(dca);
      m.chi2RZ = median(chi2);
      m.radiusM = median(radius);
      m.shared = median(shared);
      m.zChi2Ndf = claimed[v].size() > 1U ? zChi2 / static_cast<double>(claimed[v].size() - 1U) : 0.;
      m.dcaChi2Ndf = claimed[v].empty() ? 0. : dcaChi2 / static_cast<double>(claimed[v].size());
    }
    return out;
  }

  // ---- The replay ----
  //
  // The seeding vertexer's rounds (`SeedingVertexer::findInFrame`, observed) on the
  // timeframe's distinct triplets as it measures them (`StageFit`): its cuts
  // or a variant's, the deduplication per slice, per frame the seeding vertexer's own
  // rounds, and the list in the seeding vertexer's order. At the seeding vertexer's cuts the
  // replay is the seeding vertexer (checked in `replayAll`).

  /// Where a candidate ended, per collision in `ReplayCollision::states`.
  enum class ReplayState : std::uint8_t { kChi2,
                                          kDca,
                                          kDegenerate,
                                          kDeduplicated,
                                          kFree,
                                          kOwn,
                                          kOther,
                                          kFake,
                                          kDropped,
                                          kCount };
  static constexpr auto kReplayStates = static_cast<std::uint32_t>(ReplayState::kCount);

  /// The candidates' cuts: the seeding vertexer's (`cutsChi2RZ`, `cutsDca`), the
  /// study's r-z pull in place of the chi2 (the seeding vertexer's dca cut), both of
  /// the study's pulls, or both pulls with the seeding vertexer's dca cut as a cap
  /// (`tripletPulls`: the study's own error model, not the seeding vertexer's).
  enum class CutMode : std::uint8_t { kStage,
                                      kRzPull,
                                      kPulls,
                                      kPullsCapped };

  struct ReplayVariant {
    std::string name;
    CutMode cuts = CutMode::kStage;
    double sigma = 0.;  ///< the pulls' cut
    bool prior = false; ///< starting from `setPriorVertices`'
  };

  struct ReplayVertex {
    std::int64_t frame = 0;
    std::uint32_t round = 0U;
    std::int64_t windowStartUM = 0; ///< the winning window's first candidate
    double centreUM = 0.;           ///< the window's free candidates' mean, the claim's centre
    Scalar claimUM = 0.F;           ///< the round's claim (`roundClaim`)
    double zUM = 0.;                ///< the fitted z, the selection's weighted mean
    std::uint32_t window = 0U;      ///< W: the window's free candidates
    std::uint32_t sidebands = 0U;   ///< S: the two sidebands' free candidates
    std::uint32_t hidden = 0U;      ///< kept candidates in the sidebands not free: claimed or dropped before
    std::uint32_t contributors = 0U;
    std::uint32_t selected = 0U; ///< of them, in the fit
    std::uint32_t dropped = 0U;  ///< free candidates its ownership dropped
    /// Of its claimed candidates, the share with a measurement of a triplet
    /// past the cuts within an earlier vertex's claim in its frame.
    double reuse = 0.;
    std::int64_t listed = -1;    ///< its index in the list, -1 for none
    bool zChi2Listed = true;     ///< its claimed candidates agree in z (`zChi2Listed`): it is listed
    bool windowClaim = false;    ///< its round claimed within the window only (`roundClaim`)
    std::int64_t collision = -1; ///< its claimed candidates' majority, -1 background
    std::int64_t reference = -1; ///< the list index of its frame's strongest listed vertex, the first of the most contributors
    std::uint32_t startPS = 0U;
    std::uint32_t widthPS = 0U;
    SeedingVertex seed{}; ///< as the seeding vertexer lists it
    /// The variance of z [um^2] from the selected candidates' own errors
    /// alone, 1 / the sum of their weights, beside the seed's from their scatter.
    double modelVarUM2 = 0.;
    /// Of its claimed candidates' measurements, the shares whose first label
    /// is the frame's strongest other vertex's collision, a particle below the
    /// pass's pT floor, and no particle.
    double denseShare = 0.;
    double softShare = 0.;
    double noParticleShare = 0.;
    /// The one-or-two test on its claimed candidates (`splitTest`): twice the
    /// log-likelihood ratio of two components over one, the second's z [um]
    /// and its expected count; 0, 0, 0 where no second component was tried.
    double splitLambda = 0.;
    double splitZ2UM = 0.;
    double splitN2 = 0.;
    /// Of its claimed candidates, the share that are one particle's triplets,
    /// and of all of them those of a physical primary.
    double trueTripletShare = 0.;
    double primaryShare = 0.;
  };

  /// A true triplet of a collision dropped by a vertex's ownership: the row
  /// it shared with an owned triplet, that triplet (the source), the owner.
  struct ReplayDrop {
    std::size_t candidate = 0U;
    std::int64_t owner = 0; ///< the replay vertex
    std::size_t source = 0U;
    std::uint32_t row = 0U;
  };

  /// A window that held the contributor floor when its frame's rounds ended:
  /// the sideband test refused it.
  struct ReplayVeto {
    std::int64_t frame = 0;
    std::int64_t zUM = 0; ///< its start
    std::uint32_t window = 0U;
    std::uint32_t sidebands = 0U; ///< all the frame's candidates there, as the test counts them
  };

  struct ReplayCollision {
    std::uint32_t accepted = 0U; ///< its true triplets past the cuts
    std::uint32_t kept = 0U;     ///< of them, kept by the deduplication
    std::uint32_t core = 0U;     ///< of those, within the window of its true z
    std::array<std::uint32_t, kReplayStates> states{};
    std::int64_t dense = -1; ///< the collision of its frame's strongest listed vertex, -1 a fake or none
    std::uint32_t denseContributors = 0U;
    /// The refused window over its true z in its frame with the most
    /// candidates, its count and its sidebands'; 0 for none.
    std::uint32_t vetoedWindow = 0U;
    std::uint32_t vetoedSidebands = 0U;
  };

  struct ReplayRun {
    std::string name;
    std::vector<ReplayVertex> vertices{}; ///< every vertex found, in the order found
    std::vector<std::int64_t> listedToId;
    Score score{};                   ///< its claims per candidate: the listed vertex that claimed it, -1 free, -2 not kept
    std::vector<ReplayState> base{}; ///< per candidate: its state after the cuts and the deduplication
    std::vector<ReplayCollision> collisions{};
    std::uint64_t dropped = 0U;
    std::vector<ReplayDrop> drops{};
    std::vector<ReplayVeto> vetoes{};
    std::vector<std::uint32_t> owned; ///< every row a vertex owned, in the order owned
  };

  /// The candidates' states after the cuts and the deduplication: kChi2,
  /// kDca, kDegenerate, kDeduplicated, or kFree for the kept. The
  /// deduplication as the seeding vertexer's: per slice, over the slice's accepted
  /// triplets in increasing chi2, ties in the slice's triplet order; a
  /// candidate's state the one of the slice that owns its frame.
  [[nodiscard]] std::vector<ReplayState> replayCandidates(const ReplayVariant& variant) const
  {
    const auto& s = mStage.settings();
    std::vector<ReplayState> state(mCandidates.size(), ReplayState::kFree);
    std::vector<std::uint8_t> passes(mCandidates.size(), 0U);
    for (std::size_t i = 0; i < mCandidates.size(); ++i) {
      const auto& c = mCandidates[i];
      const bool chi2Out = variant.cuts == CutMode::kStage ? s.cutsChi2RZ(c.fit.chi2RZ) : !(std::abs(mPulls[i].rz) < variant.sigma);
      const bool dcaStageOut = s.cutsDca(c.fit.dcaCM, c.fit.varDca);
      const bool dcaPullOut = !(std::abs(mPulls[i].dca) < variant.sigma);
      const bool dcaOut = variant.cuts == CutMode::kPulls ? dcaPullOut : variant.cuts == CutMode::kPullsCapped ? dcaPullOut || dcaStageOut
                                                                                                               : dcaStageOut;
      if (c.fit.status != SeedingVertexCandidateStatus::kAccepted) {
        state[i] = ReplayState::kDegenerate;
      } else if (chi2Out) {
        state[i] = ReplayState::kChi2;
      } else if (dcaOut) {
        state[i] = ReplayState::kDca;
      } else {
        passes[i] = 1U;
      }
    }
    const auto columns = mFrame->measurements();
    std::vector<std::uint8_t> taken(mFrame->size(), 0U);
    std::vector<std::size_t> accepted;
    std::vector<std::uint8_t> inSlice(mCandidates.size(), 0U);
    std::vector<std::uint8_t> inOwner(mCandidates.size(), 0U);
    for (const auto& [owned, triples] : mSliceTriplets) {
      accepted.clear();
      for (const auto& triple : triples) {
        if (owned.owns(columns.timePS[triple[1]])) {
          inOwner[candidateOf(triple)] = 1U; // the ownership's sources are the owning slice's
        }
        // A triple twice in the slice: its second triplet is the
        // deduplication's, the candidate's state the first's.
        if (const auto i = candidateOf(triple); passes[i] != 0U && inSlice[i] == 0U) {
          inSlice[i] = 1U;
          accepted.push_back(i);
        }
      }
      std::ranges::stable_sort(accepted, {}, [&](std::size_t i) { return mCandidates[i].fit.chi2RZ; });
      for (const auto i : accepted) {
        const auto& rows = mCandidates[i].triple;
        const bool kept = std::ranges::none_of(rows, [&](std::uint32_t row) { return taken[row] != 0U; });
        if (kept) {
          for (const auto row : rows) {
            taken[row] = 1U;
          }
        }
        if (owned.owns(columns.timePS[rows[1]])) {
          state[i] = kept ? ReplayState::kFree : ReplayState::kDeduplicated;
          passes[i] = 2U;
        }
      }
      for (const auto i : accepted) {
        inSlice[i] = 0U;
        for (const auto row : mCandidates[i].triple) {
          taken[row] = 0U;
        }
      }
    }
    if (std::ranges::count(passes, std::uint8_t{1U}) != 0) {
      throw std::logic_error("the replay: a candidate past the cuts in no slice's frames");
    }
    if (std::ranges::count(inOwner, std::uint8_t{0U}) != 0) {
      throw std::logic_error("the replay: a triplet not in the slice that owns its frame");
    }
    return state;
  }

  /// What `splitTest` gives a vertex.
  struct SplitTest {
    double lambda = 0.;
    double z2UM = 0.;
    double n2 = 0.;
  };

  /// The one-or-two test on a vertex's claimed candidates \a z [um] with their
  /// weights \a w (variance v = 2^32 / w [um^2]): one collision against two.
  /// One collision is a core, each candidate a Gaussian of its own variance
  /// about z1, and its tail, the same about z1 with the variance scaled by a
  /// fitted t^2 >= 1 (the errors' tails); a second collision adds a core at
  /// z2; both have a debris component uniform over the candidates' span
  /// widened by \a window. EM from \a z1 and, for z2, from the densest window
  /// of the candidates the one-collision fit gives to tail or debris (at least
  /// \a minContributors), until the log-likelihood moves by less than 1e-6 or
  /// 200 steps. A study's diagnostic: nothing acts on it.
  [[nodiscard]] static SplitTest splitTest(std::span<const std::int64_t> z, std::span<const std::uint64_t> w, double z1, double window, std::uint32_t minContributors)
  {
    const std::size_t n = z.size();
    if (n < 2U * static_cast<std::size_t>(minContributors)) {
      return {};
    }
    std::vector<double> zs(n);
    std::vector<double> var(n);
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    for (std::size_t k = 0; k < n; ++k) {
      zs[k] = static_cast<double>(z[k]);
      var[k] = static_cast<double>(kVertexWeightScale) / static_cast<double>(std::max<std::uint64_t>(w[k], 1U));
      lo = std::min(lo, zs[k]);
      hi = std::max(hi, zs[k]);
    }
    const double uniform = 1. / (hi - lo + window);
    const auto gauss = [&](std::size_t k, double mu, double scale2) { return std::exp(-0.5 * (zs[k] - mu) * (zs[k] - mu) / (var[k] * scale2)) / std::sqrt(2. * std::numbers::pi * var[k] * scale2); };
    constexpr std::int32_t kSteps = 200;
    constexpr double kTolerance = 1.e-6;
    // The EM of up to two cores, one tail about the first and the debris;
    // \a second false keeps the second core's share at zero.
    struct Fit {
      double mu1, mu2, t2, f1, f2, ft, fu, logL;
    };
    std::vector<double> away(n); // the one-collision fit's tail and debris share of each candidate
    const auto em = [&](Fit fit, bool second) {
      std::vector<double> r1(n);
      std::vector<double> r2(n);
      std::vector<double> rt(n);
      for (std::int32_t step = 0; step < kSteps; ++step) {
        // E: the shares and the log-likelihood at the current parameters.
        double logL = 0.;
        for (std::size_t k = 0; k < n; ++k) {
          const double g1 = fit.f1 * gauss(k, fit.mu1, 1.);
          const double g2 = second ? fit.f2 * gauss(k, fit.mu2, 1.) : 0.;
          const double gt = fit.ft * gauss(k, fit.mu1, fit.t2);
          const double total = g1 + g2 + gt + (fit.fu * uniform);
          logL += std::log(total);
          r1[k] = g1 / total;
          r2[k] = g2 / total;
          rt[k] = gt / total;
          if (!second) {
            away[k] = 1. - r1[k];
          }
        }
        const bool done = step > 0 && std::abs(logL - fit.logL) < kTolerance;
        fit.logL = logL;
        if (done) {
          break; // the parameters are the ones the log-likelihood and the shares are of
        }
        // M: the means, then the tail's scale about the new first mean, then the fractions.
        double s1 = 0.;
        double s2 = 0.;
        double st = 0.;
        double n1 = 0.;
        double d1 = 0.;
        double n2 = 0.;
        double d2 = 0.;
        for (std::size_t k = 0; k < n; ++k) {
          s1 += r1[k];
          s2 += r2[k];
          st += rt[k];
          n1 += (r1[k] + rt[k] / fit.t2) * zs[k] / var[k];
          d1 += (r1[k] + rt[k] / fit.t2) / var[k];
          n2 += r2[k] * zs[k] / var[k];
          d2 += r2[k] / var[k];
        }
        fit.mu1 = d1 > 0. ? n1 / d1 : fit.mu1;
        fit.mu2 = second && d2 > 0. ? n2 / d2 : fit.mu2;
        double tq = 0.;
        for (std::size_t k = 0; k < n; ++k) {
          tq += rt[k] * (zs[k] - fit.mu1) * (zs[k] - fit.mu1) / var[k];
        }
        fit.t2 = st > 0. ? std::max(1., tq / st) : fit.t2;
        fit.f1 = s1 / static_cast<double>(n);
        fit.f2 = s2 / static_cast<double>(n);
        fit.ft = st / static_cast<double>(n);
        fit.fu = std::max(0., 1. - fit.f1 - fit.f2 - fit.ft);
      }
      return fit;
    };
    const auto one = em({.mu1 = z1, .mu2 = 0., .t2 = 9., .f1 = 0.7, .f2 = 0., .ft = 0.2, .fu = 0.1, .logL = 0.}, false);
    // The second's start: the densest window of the candidates away from the first core.
    std::vector<std::size_t> order;
    for (std::size_t k = 0; k < n; ++k) {
      if (away[k] > 0.5) {
        order.push_back(k);
      }
    }
    std::ranges::sort(order, {}, [&](std::size_t k) { return zs[k]; });
    std::size_t best = 0U;
    std::size_t bestCount = 0U;
    for (std::size_t a = 0, b = 0; a < order.size(); ++a) {
      while (b < order.size() && zs[order[b]] < zs[order[a]] + window) {
        ++b;
      }
      if (b - a > bestCount) {
        bestCount = b - a;
        best = a;
      }
    }
    if (bestCount < minContributors) {
      return {};
    }
    double mu2 = 0.;
    for (std::size_t c = best; c < best + bestCount; ++c) {
      mu2 += zs[order[c]];
    }
    mu2 /= static_cast<double>(bestCount);
    const double share = static_cast<double>(bestCount) / static_cast<double>(n);
    Fit start = one;
    start.mu2 = mu2;
    start.f2 = share;
    start.ft = std::max(0.5 * one.ft, one.ft - share);
    start.fu = std::max(0., 1. - start.f1 - start.f2 - start.ft);
    const double norm = start.f1 + start.f2 + start.ft + start.fu;
    start.f1 /= norm;
    start.f2 /= norm;
    start.ft /= norm;
    start.fu /= norm;
    const auto two = em(start, true);
    return {.lambda = std::max(0., 2. * (two.logL - one.logL)), .z2UM = two.mu2, .n2 = two.f2 * static_cast<double>(n)};
  }

  /// An observer of the seeding vertexer's rounds (`NoSeedingVertexerObserver`) from one
  /// callable per event.
  template <typename OnVertex, typename OnOwns, typename OnDropped, typename OnEnd>
  struct RoundObserver {
    OnVertex vertex;
    OnOwns owns;
    OnDropped dropped;
    OnEnd end;
  };

  [[nodiscard]] ReplayRun replay(const ReplayVariant& variant, const std::vector<ReplayState>& base) const
  {
    const auto& s = mStage.settings();
    const std::int64_t window = s.windowUM;
    const std::int64_t claim = claimHalfWidth(s.claimUM, s.windowUM);
    ReplayRun run{.name = variant.name, .listedToId = {}, .owned = {}};
    const auto n = mCandidates.size();
    std::vector<std::int64_t> claimedBy(n, -1); // the replay vertex
    std::vector<std::uint8_t> dropped(n, 0U);
    std::vector<std::int64_t> rowOwner(mFrame->size(), -1);
    std::vector<std::size_t> rowSource(mFrame->size(), 0U);
    std::vector<std::uint8_t> rowSeen(mFrame->size(), 0U); // for the reuse share
    // The seeding vertexer's ownership slots: within a frame, its rows.
    std::vector<std::uint8_t> ownedRows(mFrame->size(), 0U);
    std::vector<std::uint32_t> touched;
    const auto zOf = [&](std::size_t i) { return mCandidates[i].fit.zUM; };
    for (std::size_t begin = 0; begin < n;) {
      auto end = begin;
      while (end < n && mCandidates[end].frame == mCandidates[begin].frame) {
        ++end;
      }
      const auto frame = mCandidates[begin].frame;
      std::vector<std::size_t> kept;
      std::vector<std::size_t> sources;  // the ownership's triplets, by z
      std::vector<std::size_t> accepted; // the reuse share's, by z
      for (auto i = begin; i < end; ++i) {
        const bool pastCuts = base[i] == ReplayState::kFree || base[i] == ReplayState::kDeduplicated;
        if (base[i] == ReplayState::kFree) {
          kept.push_back(i);
        }
        if (pastCuts) {
          accepted.push_back(i);
        }
        if (base[i] != ReplayState::kDegenerate) {
          sources.push_back(i);
        }
      }
      std::ranges::stable_sort(kept, {}, zOf);
      std::ranges::stable_sort(sources, {}, zOf);
      std::ranges::stable_sort(accepted, {}, zOf);
      const auto m = static_cast<std::uint32_t>(kept.size());
      std::vector<std::int64_t> z(m);
      for (std::uint32_t k = 0; k < m; ++k) {
        z[k] = zOf(kept[k]);
      }
      const auto at = [&](std::int64_t value) { return static_cast<std::uint32_t>(std::ranges::lower_bound(z, value) - z.begin()); };
      // A candidate's reach (`claimReach`), and the farthest of a list's.
      const auto reachAt = [&](std::size_t i, Scalar c) { return claimReach(mCandidates[i].fit.reachWeight, c, s.clipNSigma); };
      const auto reachOf = [&](std::size_t i) { return reachAt(i, static_cast<Scalar>(claim)); };
      const auto farthestOf = [&](const std::vector<std::size_t>& list) {
        auto farthest = static_cast<Scalar>(claim);
        for (const auto i : list) {
          farthest = std::max(farthest, reachOf(i));
        }
        return farthest;
      };
      const Scalar farthestKept = farthestOf(kept);
      // The triplets of \a list (by z, reaching \a farthest at most) within
      // their reach of \a centre at the claim \a c, as the seeding vertexer's
      // ownership.
      const auto within = [&](const std::vector<std::size_t>& list, Scalar centre, Scalar farthest, Scalar c, const auto& body) {
        for (auto it = std::ranges::lower_bound(list, static_cast<std::int64_t>(centre - farthest) - 1, {}, zOf); it != list.end() && static_cast<Scalar>(zOf(*it)) <= centre + farthest; ++it) {
          if (withinZ(zOf(*it), centre, reachAt(*it, c))) {
            body(*it);
          }
        }
      };
      const Scalar farthestSources = farthestOf(sources);
      const Scalar farthestAccepted = farthestOf(accepted);
      // The seeding vertexer's inputs: the frame's kept candidates and its sources by
      // z, a measurement's slot its row.
      std::vector<SeedingVertexer::Candidate> segment(m);
      for (std::uint32_t k = 0; k < m; ++k) {
        const auto& c = mCandidates[kept[k]];
        segment[k] = {.key = c.fit.key, .triplet = static_cast<std::uint32_t>(kept[k]), .box = c.fit.box, .weight = c.fit.weight, .reachWeight = c.fit.reachWeight, .slots = c.triple, .displaced = candidateDisplaced(c.fit.dcaCM, s.maxMedianDcaUM)};
      }
      std::vector<SeedingVertexer::Source> frameSources(sources.size());
      for (std::size_t k = 0; k < sources.size(); ++k) {
        const auto& c = mCandidates[sources[k]];
        frameSources[k] = {.key = c.fit.key, .triplet = static_cast<std::uint32_t>(sources[k]), .reachWeight = c.fit.reachWeight, .slots = c.triple};
      }
      std::vector<std::int32_t> claims(m, kClaimFree);
      // The earlier pass's vertices first -- their claims taken, their
      // sources' rows owned, the free candidates on those rows dropped -- as
      // rounds before the first.
      if (variant.prior) {
        if (const auto prior = mPriorVertices.find(mFrameTimes[static_cast<std::uint32_t>(frame)]); prior != mPriorVertices.end()) {
          for (const auto priorZ : prior->second) {
            for (auto k = at(static_cast<std::int64_t>(priorZ - farthestKept) - 1); k < m && static_cast<Scalar>(z[k]) <= priorZ + farthestKept; ++k) {
              if (claims[k] == kClaimFree && withinZ(z[k], priorZ, reachOf(kept[k]))) {
                claims[k] = kClaimDropped;
                dropped[kept[k]] = 1U;
              }
            }
            within(sources, priorZ, farthestSources, static_cast<Scalar>(claim), [&](std::size_t i) {
              for (const auto row : mCandidates[i].triple) {
                if (ownedRows[row] == 0U) {
                  ownedRows[row] = 1U;
                  touched.push_back(row);
                }
              }
            });
          }
          for (std::uint32_t k = 0; k < m; ++k) {
            if (claims[k] == kClaimFree && std::ranges::any_of(mCandidates[kept[k]].triple, [&](std::uint32_t row) { return ownedRows[row] != 0U; })) {
              claims[k] = kClaimDropped;
              dropped[kept[k]] = 1U;
              ++run.dropped;
            }
          }
        }
      }
      // The free candidates (by \a isFree) up to each, for the counts.
      std::vector<std::uint32_t> freeBefore(m + 1U, 0U);
      const auto countFree = [&](const auto& isFree) {
        for (std::uint32_t k = 0; k < m; ++k) {
          freeBefore[k + 1U] = freeBefore[k] + (isFree(k) ? 1U : 0U);
        }
      };
      const auto freeIn = [&](std::int64_t low, std::int64_t high) { return freeBefore[at(high)] - freeBefore[at(low)]; };
      // The sidebands count all the frame's candidates (`findInFrame`).
      const auto allIn = [&](std::int64_t low, std::int64_t high) { return at(high) - at(low); };
      const RoundObserver observer{
        .vertex =
          [&](const SeedingVertexerRound& round, std::span<const std::int32_t> roundClaims) {
            const auto id = static_cast<std::int64_t>(run.vertices.size());
            const auto best = round.peak;
            ReplayVertex vertex{.frame = frame, .round = round.round, .windowStartUM = z[best], .centreUM = round.centre, .claimUM = round.claim};
            // The counts as the round's test saw them: its candidates free.
            countFree([&](std::uint32_t k) { return roundClaims[k] == kClaimFree || roundClaims[k] == round.id; });
            vertex.window = freeIn(z[best], z[best] + window);
            const std::array<std::pair<std::int64_t, std::int64_t>, 2> sides{{{z[best] - claim - window, z[best] - claim}, {z[best] + window + claim, z[best] + (2 * window) + claim}}};
            for (const auto& [low, high] : sides) {
              vertex.sidebands += freeIn(low, high);
              vertex.hidden += allIn(low, high) - freeIn(low, high);
            }
            vertex.windowClaim = round.claim < static_cast<Scalar>(claim);
            std::vector<std::int64_t> claimedZ;
            std::vector<std::uint64_t> claimedWeight;
            std::vector<std::size_t> claimedIndex;
            for (std::uint32_t k = 0; k < m; ++k) {
              if (roundClaims[k] == round.id) {
                claimedBy[kept[k]] = id;
                claimedZ.push_back(z[k]);
                claimedWeight.push_back(mCandidates[kept[k]].fit.weight);
                claimedIndex.push_back(kept[k]);
              }
            }
            vertex.contributors = round.contributors;
            vertex.seed = round.seed;
            vertex.zUM = static_cast<double>(round.seed.z) * 1.e4;
            vertex.selected = round.selected;
            vertex.startPS = round.seed.timePS;
            vertex.widthPS = round.seed.widthPS;
            vertex.modelVarUM2 = round.weightSum == 0U ? 0. : static_cast<double>(kVertexWeightScale) / static_cast<double>(round.weightSum);
            vertex.zChi2Listed = round.listed;
            const auto test = splitTest(claimedZ, claimedWeight, vertex.zUM, static_cast<double>(window), s.minContributors);
            vertex.splitLambda = test.lambda;
            vertex.splitZ2UM = test.z2UM;
            vertex.splitN2 = test.n2;
            std::uint32_t trueOnes = 0U;
            std::uint32_t primaries = 0U;
            for (const auto i : claimedIndex) {
              const auto& c = mCandidates[i];
              if (c.trueTriplet) {
                ++trueOnes;
                const auto info = mParticles->find(c.particle);
                primaries += info != mParticles->end() && info->second.origin == study::ParticleOrigin::kPhysicalPrimary ? 1U : 0U;
              }
            }
            const auto contributing = static_cast<double>(std::max<std::uint32_t>(vertex.contributors, 1U));
            vertex.trueTripletShare = static_cast<double>(trueOnes) / contributing;
            vertex.primaryShare = static_cast<double>(primaries) / contributing;
            // The reuse share against the earlier vertices of the frame, then
            // this one's triplets past the cuts within its claim.
            std::uint32_t reused = 0U;
            for (const auto i : claimedIndex) {
              reused += std::ranges::any_of(mCandidates[i].triple, [&](std::uint32_t row) { return rowSeen[row] != 0U; }) ? 1U : 0U;
            }
            vertex.reuse = fraction(static_cast<double>(reused), static_cast<double>(vertex.contributors));
            within(accepted, round.centre, farthestAccepted, round.claim, [&](std::size_t i) {
              for (const auto row : mCandidates[i].triple) {
                rowSeen[row] = 1U;
                touched.push_back(row);
              }
            });
            run.vertices.push_back(vertex);
          },
        .owns =
          [&](std::uint32_t source) {
            const auto i = sources[source];
            for (const auto row : mCandidates[i].triple) {
              if (rowOwner[row] < 0) {
                rowOwner[row] = static_cast<std::int64_t>(run.vertices.size()) - 1;
                rowSource[row] = i;
                touched.push_back(row);
                run.owned.push_back(row);
              }
            }
          },
        .dropped =
          [&](std::uint32_t k) {
            dropped[kept[k]] = 1U;
            ++run.vertices.back().dropped;
            ++run.dropped;
            const auto& rows = mCandidates[kept[k]].triple;
            const auto owned = std::ranges::find_if(rows, [&](std::uint32_t row) { return rowOwner[row] >= 0; });
            if (mCandidates[kept[k]].collision >= 0 && owned != rows.end()) {
              run.drops.push_back({.candidate = kept[k], .owner = rowOwner[*owned], .source = rowSource[*owned], .row = *owned});
            }
          },
        .end =
          [&](std::span<const std::int32_t> endClaims) {
            countFree([&](std::uint32_t k) { return endClaims[k] == kClaimFree; });
            for (std::uint32_t k = 0; k < m; ++k) {
              if (endClaims[k] == kClaimFree && freeIn(z[k], z[k] + window) >= s.minContributors) {
                run.vetoes.push_back({
                  .frame = frame,
                  .zUM = z[k],
                  .window = freeIn(z[k], z[k] + window),
                  .sidebands = allIn(z[k] - claim - window, z[k] - claim) + allIn(z[k] + window + claim, z[k] + (2 * window) + claim),
                });
              }
            }
          },
      };
      BoundedVector<SeedingVertexer::Found> found(std::pmr::get_default_resource());
      static_cast<void>(mStage.findInFrame(segment, claims, found, frameSources, ownedRows, observer));
      for (const auto row : touched) {
        rowOwner[row] = -1;
        rowSeen[row] = 0U;
        ownedRows[row] = 0U;
      }
      touched.clear();
      begin = end;
    }
    // Each vertex's majority collision.
    std::vector<std::map<std::int64_t, std::uint32_t>> labels(run.vertices.size());
    for (std::size_t i = 0; i < n; ++i) {
      if (claimedBy[i] >= 0) {
        ++labels[static_cast<std::uint32_t>(claimedBy[i])][mCandidates[i].collision];
      }
    }
    for (std::size_t v = 0; v < run.vertices.size(); ++v) {
      run.vertices[v].collision = std::ranges::max_element(labels[v], {}, [](const auto& entry) { return entry.second; })->first;
    }
    // The list in the seeding vertexer's order -- frames in time, a frame's vertices
    // by z, ties in the order found.
    std::vector<std::size_t> order;
    for (std::size_t v = 0; v < run.vertices.size(); ++v) {
      if (run.vertices[v].zChi2Listed) {
        order.push_back(v);
      }
    }
    std::ranges::stable_sort(order, {}, [&](std::size_t v) { return std::pair{mFrameTimes[static_cast<std::uint32_t>(run.vertices[v].frame)], run.vertices[v].seed.z}; });
    for (std::size_t l = 0; l < order.size(); ++l) {
      run.vertices[order[l]].listed = static_cast<std::int64_t>(l);
    }
    std::vector<Vertex> vertices;
    std::map<std::int64_t, std::int64_t> strongest; // per frame, its first listed vertex of the most contributors
    for (const auto v : order) {
      const auto& vertex = run.vertices[v];
      if (vertex.listed < 0) {
        continue;
      }
      run.listedToId.push_back(static_cast<std::int64_t>(v));
      vertices.push_back({.frame = vertex.frame, .zUM = vertex.zUM, .contributors = vertex.contributors, .collision = vertex.collision});
      const auto [top, inserted] = strongest.try_emplace(vertex.frame, vertex.listed);
      if (!inserted && vertices[static_cast<std::uint32_t>(top->second)].contributors < vertex.contributors) {
        top->second = vertex.listed;
      }
    }
    for (auto& vertex : run.vertices) {
      const auto top = strongest.find(vertex.frame);
      vertex.reference = top == strongest.end() ? -1 : top->second;
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (claimedBy[i] < 0) {
        continue;
      }
      auto& vertex = run.vertices[static_cast<std::uint32_t>(claimedBy[i])];
      const auto dense = vertex.reference < 0 || vertex.reference == vertex.listed ? std::int64_t{-3} : run.vertices[static_cast<std::uint32_t>(run.listedToId[static_cast<std::uint32_t>(vertex.reference)])].collision;
      for (const auto row : mCandidates[i].triple) {
        const auto& truth = mRows[row];
        if (truth.count == 0U) {
          vertex.noParticleShare += 1.;
          continue;
        }
        const auto particle = truth.particles[0];
        const auto at = mCollisionIndex.find(collisionOf(particle));
        vertex.denseShare += at != mCollisionIndex.end() && static_cast<std::int64_t>(at->second) == dense ? 1. : 0.;
        const auto info = mParticles->find(particle);
        vertex.softShare += info != mParticles->end() && static_cast<double>(info->second.pt) < mPassMinPtGeV ? 1. : 0.;
      }
    }
    for (auto& vertex : run.vertices) {
      const double rows = 3. * std::max(1., static_cast<double>(vertex.contributors));
      vertex.denseShare /= rows;
      vertex.softShare /= rows;
      vertex.noParticleShare /= rows;
    }
    std::vector<std::int64_t> claims(n, -2);
    for (std::size_t i = 0; i < n; ++i) {
      if (base[i] == ReplayState::kFree) {
        claims[i] = claimedBy[i] < 0 ? -1 : run.vertices[static_cast<std::uint32_t>(claimedBy[i])].listed;
      }
    }
    run.score = scoreClaims(std::move(vertices), std::move(claims));
    // Per collision: its true triplets' states, and its frame's strongest.
    run.collisions.assign(mCollisions.size(), {});
    for (std::size_t i = 0; i < n; ++i) {
      const auto& c = mCandidates[i];
      if (c.collision < 0) {
        continue;
      }
      auto& out = run.collisions[static_cast<std::uint32_t>(c.collision)];
      auto state = base[i];
      if (state == ReplayState::kFree || state == ReplayState::kDeduplicated) {
        ++out.accepted;
      }
      if (state == ReplayState::kFree) {
        ++out.kept;
        out.core += std::abs(static_cast<double>(c.fit.zUM) - (mCollisions[static_cast<std::uint32_t>(c.collision)].z * 1.e4)) <= static_cast<double>(window) ? 1U : 0U;
        if (dropped[i] != 0U) {
          state = ReplayState::kDropped;
        } else if (claimedBy[i] >= 0) {
          const auto& vertex = run.vertices[static_cast<std::uint32_t>(claimedBy[i])];
          state = vertex.collision == c.collision ? ReplayState::kOwn : vertex.collision >= 0 ? ReplayState::kOther
                                                                                              : ReplayState::kFake;
        }
      }
      ++out.states[static_cast<std::uint32_t>(state)];
    }
    for (std::size_t c = 0; c < mCollisions.size(); ++c) {
      const auto top = strongest.find(mCollisions[c].frame);
      if (top != strongest.end()) {
        const auto& vertex = run.vertices[static_cast<std::uint32_t>(run.listedToId[static_cast<std::uint32_t>(top->second)])];
        run.collisions[c].dense = vertex.collision;
        run.collisions[c].denseContributors = vertex.contributors;
      }
    }
    for (const auto& veto : run.vetoes) {
      for (std::size_t c = 0; c < mCollisions.size(); ++c) {
        const auto trueZ = mCollisions[c].z * 1.e4;
        auto& out = run.collisions[c];
        if (mCollisions[c].frame == veto.frame && static_cast<double>(veto.zUM) <= trueZ && trueZ < static_cast<double>(veto.zUM + window) && veto.window > out.vetoedWindow) {
          out.vetoedWindow = veto.window;
          out.vetoedSidebands = veto.sidebands;
        }
      }
    }
    return run;
  }

  /// Whether the slope intervals of \a from and \a to admit their line: a
  /// tracklet's line, for each observed tracklet in the
  /// per-link shape counts (`observeSlice`).
  template <typename Columns>
  [[nodiscard]] static bool pairShaped(const Columns& columns, std::uint32_t from, std::uint32_t to)
  {
    const auto admits = [&](std::uint32_t at) { return shapeAdmits(columns, at, columns.x[from], columns.y[from], columns.z[from], columns.x[to], columns.y[to], columns.z[to]); };
    return admits(from) && admits(to);
  }

  /// The replay's variants, its check against the seeding vertexer, and a line each.
  void replayAll(std::vector<std::string>& lines)
  {
    mPulls.clear();
    mPulls.reserve(mCandidates.size());
    for (const auto& c : mCandidates) {
      mPulls.push_back(c.fit.status == SeedingVertexCandidateStatus::kAccepted ? tripletPulls(c) : TripletPulls{});
    }
    mReplays.clear();
    // The seeding vertexer (first, the gate's), and its cuts in sigmas of the
    // candidate's own errors.
    std::vector<ReplayVariant> variants{
      {.name = "stage"},
      {.name = "rz3", .cuts = CutMode::kRzPull, .sigma = 3.},
      {.name = "pulls3", .cuts = CutMode::kPulls, .sigma = 3.},
      {.name = "pulls3-cap", .cuts = CutMode::kPullsCapped, .sigma = 3.},
    };
    if (!mPriorVertices.empty()) {
      variants.push_back({.name = "prior-stage", .prior = true});
      variants.push_back({.name = "prior-rz3", .cuts = CutMode::kRzPull, .sigma = 3., .prior = true});
      variants.push_back({.name = "prior-pulls3", .cuts = CutMode::kPulls, .sigma = 3., .prior = true});
    }
    for (const auto& variant : variants) {
      auto base = replayCandidates(variant);
      mReplays.push_back(replay(variant, base));
      mReplays.back().base = std::move(base);
    }
    // The gate: the replay at the seeding vertexer's settings is the seeding vertexer --
    // its list in order (box, z and variance bitwise, contributors) and
    // every candidate's claim, free (-1) and not kept (-2) included.
    std::vector<std::int64_t> stageClaims;
    static_cast<void>(stageVertices(stageClaims));
    const auto& first = mReplays.front();
    const auto& firstClaims = first.score.claimedBy;
    std::uint32_t sameVertices = 0U;
    for (std::size_t l = 0; l < std::min(first.listedToId.size(), mStageVertices.size()); ++l) {
      const auto& replayed = first.vertices[static_cast<std::uint32_t>(first.listedToId[l])];
      const auto& staged = mStageVertices[l];
      sameVertices += replayed.seed.timePS == staged.timePS && replayed.seed.widthPS == staged.widthPS && sameBits<Scalar>(replayed.seed.z, staged.z) && sameBits<Scalar>(replayed.seed.varZ, staged.varZ) && replayed.contributors == mStageContributors[l] ? 1U : 0U;
    }
    std::uint32_t sameClaims = 0U;
    for (std::size_t i = 0; i < mCandidates.size(); ++i) {
      sameClaims += firstClaims[i] == stageClaims[i] ? 1U : 0U;
    }
    const bool identical = sameVertices == first.listedToId.size() && sameVertices == mStageVertices.size() && sameClaims == mCandidates.size();
    const auto check = std::format(
      "replay of the seeding vertexer: {}; vertices identical in order (box, z, variance, contributors) {} of the replay's {} and "
      "the seeding vertexer's {}; candidates with the same claim {} of {}; triples twice in a slice {}",
      identical ? "IDENTICAL" : "DIFFERENT", sameVertices, first.listedToId.size(), mStageVertices.size(), sameClaims, mCandidates.size(), mStageRepeats);
    if (!identical) {
      std::cerr << check << '\n';
      throw std::runtime_error("the replay differs from the seeding vertexer");
    }
    lines.push_back(check);
    constexpr std::array<std::uint32_t, 13> kEdges{0U, 1U, 2U, 3U, 4U, 10U, 20U, 50U, 100U, 200U, 500U, 1000U, 2500U};
    for (const auto& run : mReplays) {
      std::uint32_t found = 0U;
      std::array<std::uint32_t, kEdges.size()> all{};
      std::array<std::uint32_t, kEdges.size()> foundIn{};
      for (std::size_t c = 0; c < mCollisions.size(); ++c) {
        std::size_t bin = 0;
        while (bin + 1U < kEdges.size() && mCollisions[c].findable >= kEdges[bin + 1U]) {
          ++bin;
        }
        ++all[bin];
        const bool hit = run.score.best[c] >= 0;
        found += hit ? 1U : 0U;
        foundIn[bin] += hit ? 1U : 0U;
      }
      // The triplets the pass made (not refused by their shapes), those past
      // the cuts, and of those the share with one collision's particle on
      // all three measurements.
      std::uint32_t made = 0U;
      std::uint32_t pastCuts = 0U;
      std::uint32_t pastCutsTrue = 0U;
      for (std::size_t i = 0; i < mCandidates.size(); ++i) {
        const auto state = run.base[i];
        ++made;
        if (state == ReplayState::kFree || state == ReplayState::kDeduplicated) {
          ++pastCuts;
          pastCutsTrue += mCandidates[i].trueTriplet && mCandidates[i].collision >= 0 ? 1U : 0U;
        }
      }
      std::string line = std::format(
        "replay {}: vertices {} of {} found, collisions {}/{}, fakes {} splits {} merged {}, candidates dropped {}; triplets {}, past the cuts {}, "
        "true {}; by findable (QA):",
        run.name, run.listedToId.size(), run.vertices.size(), found, mCollisions.size(), run.score.fakes, run.score.splits, run.score.merged, run.dropped, made, pastCuts, pastCutsTrue);
      for (std::size_t bin = 0; bin < kEdges.size(); ++bin) {
        line += std::format(" [{}{}] {}/{}", kEdges[bin], bin + 1U < kEdges.size() ? std::format("-{}", kEdges[bin + 1U] - 1U) : std::string{"+"}, foundIn[bin], all[bin]);
      }
      lines.push_back(line);
    }
  }

  const TimeFrame<Det>* mFrame;
  std::span<const study::TruthRow> mRows;
  const study::ParticleTable* mParticles;
  std::uint32_t mIteration;
  double mPassMinPtGeV;
  study::ComparisonSettings mComparison; ///< the tracking QA's findability, the collisions' findable primaries (`isFindable`)
  SeedingVertexer mStage;
  Settings mTable; ///< the seeding vertexer's settings from the configuration, for the tables and the makeup
  std::unique_ptr<BoundedMemoryResource> mStagePool;
  std::unique_ptr<o2::gtrk::detail::TaskArena> mArena;
  std::uint32_t mSlices = 0;
  std::map<std::uint16_t, std::uint32_t> mTrackletsByLink;
  std::map<std::uint16_t, std::uint32_t> mTrackletsShaped; ///< of them, those whose slope intervals admit their line
  std::vector<Collision> mCollisions;
  std::unordered_map<std::uint64_t, std::size_t> mCollisionIndex;
  std::map<std::uint32_t, std::int64_t> mFrameIndex; ///< by box start
  std::vector<Candidate> mCandidates;
  std::vector<std::size_t> mByTriple;            ///< the candidates' indices by their triple
  std::optional<IterationParameters<Det>> mPass; ///< the observed pass's, for the triplets' pulls
  Scalar mBeamVarTransverse = 0.F;               ///< the beam's transverse spread squared, the same
  std::map<Triple, std::int64_t> mStageClaims;
  std::vector<SeedingVertex> mStageVertices;
  std::vector<std::uint32_t> mStageContributors;
  std::uint32_t mStageRepeats = 0U; ///< triplets whose triple the slice already had
  std::size_t mStagePoolPeak = 0U;  ///< the seeding vertexer's work arrays' peak over the slices [bytes]
  std::vector<std::pair<Triple, StageFit>> mStageFits;
  std::vector<std::pair<OwnedFrames, std::vector<Triple>>> mSliceTriplets;        ///< per slice, its triplets and the frames it owns
  std::map<std::uint32_t, std::vector<Scalar>> mPriorVertices;                    ///< an earlier pass's vertices' z [um] by frame time
  std::vector<std::uint32_t> mFrameTimes;                                         ///< by frame index, its box start
  std::unordered_map<std::uint64_t, std::array<std::uint32_t, 3>> mTrueTracklets; ///< per particle: its true tracklets by the source's layer
  std::vector<ReplayRun> mReplays;
  std::vector<TripletPulls> mPulls; ///< per candidate, its pulls (`tripletPulls`)
  std::uint32_t mStageRounds = 0U;
  double mStageSeconds = 0.;
  std::uint32_t mStageCandidates = 0U;
  BeamEstimate mStageBeam;
  double mBeamX = 0.; ///< the rows' beam line, from the dump
  double mBeamY = 0.;
};

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_SEEDINGVERTEXSTUDY_H_

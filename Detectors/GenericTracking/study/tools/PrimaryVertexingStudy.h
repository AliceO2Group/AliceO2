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

/// \file PrimaryVertexingStudy.h
/// \brief The primary vertexer's work on the bench's last run, or on the
///        tracks of a `--tracks-from` dump (`--primary-vertex-study
///        <prefix>`), ALICE 3's TRKFT3 and TRKFT3TOF.
///
/// The tracks flattened as the tracking device publishes them and vertexed
/// as the vertexer does (PrimaryVertexing.h's `runPrimaryVertexing`, the
/// finder's diagnostics on; with the truth, `primaryVertexLabels` over the
/// truth's rows). It prints the products' digests and writes, with the
/// prefix:
///
/// - `.pv.csv`: the vertices, every field of the record, with the truth their
///   MC collision;
/// - `.pv-contributors.csv`: the contributors, vertex after vertex;
/// - `.pv-perigees.csv`: each track's perigee, usable or not, and the time
///   box the finder takes (with the early-collision margin);
/// - `.pv-track-times.csv`: with the TOF's layers, each timed track's times,
///   errors and weights per hypothesis (pion, kaon, proton);
/// - `.pv-candidates.csv`: each candidate's seed, first fit, why it was
///   dropped and the vertex it became;
/// - with `--primary-vertex-density`, `.pv-seed-density.csv` and
///   `.pv-fine-seed-density.csv`: the seeder's weighted z and BC intervals
///   and the fine-time samples;
/// - with the truth, `.pv-truth.csv` (the collisions of the timeframe's
///   particles: position, nominal BC and time from the collision context,
///   from the timeframe's first orbit, `timeframeFirstOrbit`),
///   `.tracks.csv` (each track's time boxes, layers, TOF rows and particle)
///   and `.particles.csv` (each particle's kinematics and origin);
/// - `.json`: the counts, the finder's report, the association's
///   (`associatePrimaryVertices`) counts, the times and the digests;
/// - with `--pv-anatomy` and the truth, the finder's course
///   (PVFragmentAnatomy.h) with that option's prefix;
/// - with `--perigee-pulls` and the truth, the perigees against their
///   particles' true helices (PerigeePulls.h) with that option's prefix.
///
/// The tracks are numbered in the published order, as the vertexer's
/// contributors name them.

#ifndef GTRK_STUDY_PRIMARYVERTEXINGSTUDY_H_
#define GTRK_STUDY_PRIMARYVERTEXINGSTUDY_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Detectors/TRKFT3TOF.h"
#include "GenericTracking/Tracking/Digest.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackLabel.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Workflow/BeamLine.h"
#include "GenericTracking/Workflow/PVertexParam.h"
#include "GenericTracking/Workflow/RecoParam.h"
#include "GenericTracking/WorkflowTRK/ConditionsTRK.h"
#include "GenericTracking/Study/MCTruth.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Study/TrackingInput.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"
#include "GenericTracking/Vertexing/PrimaryVertexing.h"

#include "PVFragmentAnatomy.h"
#include "PerigeePulls.h"
#include "TrackDump.h"

#include "CommonConstants/LHCConstants.h"
#include "CommonDataFormat/InteractionRecord.h"
#include "DetectorsRaw/HBFUtils.h"
#include "SimulationDataFormat/DigitizationContext.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCEventLabel.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <memory_resource>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace o2::gtrk::study
{

/// What `--primary-vertex-study` writes and reads beside the last run.
struct PrimaryVertexStudyOptions {
  std::string prefix;             ///< the outputs' prefix
  bool densities = false;         ///< the seeder's densities too
  std::string collisionContext;   ///< the simulation's collision context: the truth collisions' times
  std::string input;              ///< the tracking input, named in the summary
  std::string anatomy;            ///< the finder's course against the truth (PVFragmentAnatomy.h): its outputs' prefix, empty for none
  std::string perigeePulls;       ///< the perigees against their particles' helices (PerigeePulls.h): its outputs' prefix, empty for none
  const HitIndex* hits = nullptr; ///< the MC hits, for the perigee pulls' crossings; none without --hits
};

namespace primary_vertex_study
{

/// \a value as an index column: -1 for none (the type's largest).
inline std::int64_t index(std::uint32_t value) { return value == std::numeric_limits<std::uint32_t>::max() ? std::int64_t{-1} : std::int64_t{value}; }

/// The collision context at \a path. Throws std::runtime_error when it cannot
/// be read.
inline std::unique_ptr<o2::steer::DigitizationContext> loadCollisionContext(const std::string& path)
{
  std::unique_ptr<o2::steer::DigitizationContext> context(o2::steer::DigitizationContext::loadFromFile(path));
  if (!context || context->getEventRecords().size() != context->getEventParts().size()) {
    throw std::runtime_error("cannot read the collisions' times from the collision context " + path);
  }
  return context;
}

/// The first orbit of the timeframe \a truth is of: the timeframe of the run
/// (HBFUtils' division, the tracking input's parameters) that holds the
/// latest of \a truth's collisions in \a context. A collision's hits come at
/// or after it, so no later timeframe's collision leaves rows in this one,
/// while an earlier one's can. Throws std::runtime_error when the context
/// holds none of them.
inline std::uint32_t timeframeFirstOrbit(const o2::steer::DigitizationContext& context, const TrackingTruth& truth)
{
  const auto& records = context.getEventRecords();
  const auto& parts = context.getEventParts();
  bool found = false;
  o2::InteractionTimeRecord latest;
  for (std::uint32_t i = 0; i < records.size(); ++i) {
    for (const auto& part : parts[i]) {
      if (truth.collisions.contains(collisionOf(o2::MCCompLabel{0, part.entryID, part.sourceID}.getTrackEventSourceID())) && (!found || records[i] > latest)) {
        latest = records[i];
        found = true;
      }
    }
  }
  if (!found) {
    throw std::runtime_error("the collision context holds none of the timeframe's collisions");
  }
  return o2::raw::HBFUtils::Instance().getFirstIRofTF(latest).orbit;
}

/// Each collision of \a truth's particles (`collisionOf`) with its vertex,
/// its nominal BC from the start of the timeframe at \a orbit and its time
/// from it [ps], the BC's and the collision's own, from \a context. Throws
/// std::runtime_error when the context lacks one.
inline void writeTruthCollisions(const std::string& path, const o2::steer::DigitizationContext& context, std::uint32_t orbit, const TrackingTruth& truth)
{
  const auto firstBC = static_cast<std::int64_t>(orbit) * o2::constants::lhc::LHCMaxBunches;
  const double firstNS = o2::InteractionRecord{0, orbit}.bc2ns();
  const auto& records = context.getEventRecords();
  const auto& parts = context.getEventParts();
  auto out = openOutput(path);
  out << "collision,x,y,z,time_ps,fine_time_ps,nominal_bc\n";
  std::uint32_t written = 0;
  for (std::uint32_t i = 0; i < records.size(); ++i) {
    for (const auto& part : parts[i]) {
      const auto collision = collisionOf(o2::MCCompLabel{0, part.entryID, part.sourceID}.getTrackEventSourceID());
      const auto found = truth.collisions.find(collision);
      if (found == truth.collisions.end()) {
        continue;
      }
      const auto bc = records[i].toLong() - firstBC;
      const auto& vertex = found->second;
      out << std::format("{},{},{},{},{},{},{}\n", collision, vertex[0], vertex[1], vertex[2], psOfBC(bc), (records[i].getTimeNS() - firstNS) * 1.e3, bc);
      ++written;
    }
  }
  if (written != truth.collisions.size()) {
    throw std::runtime_error(std::format("the collision context holds {} of the timeframe's {} collisions", written, truth.collisions.size()));
  }
}

/// Each track's time boxes, layers, TOF rows and particle, and each
/// particle's kinematics; each track's particle returned (kNoTrackParticle
/// for a fake). A track's particle is the good one of its rows off the TOF's
/// layers (`goodParticle`), each TOF row correct when its cluster carries it;
/// its silicon box the intersection of those rows' boxes, empty when they
/// disagree. A TOF row's time is its box's end, the hit's.
template <DetectorLayout Det>
std::vector<std::uint64_t> writeTrackTruth(const std::string& prefix, std::span<const TrackRecord<Det>> tracks, std::span<const std::uint32_t> offsets,
                                           std::span<const TrackReferenceRecord<Det>> references, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const TrackingTruth& truth)
{
  constexpr bool kTOF = requires { Det::kInnerTOFLayer; };
  const auto rows = frame.measurements();
  auto out = openOutput(prefix + ".tracks.csv");
  out << "track,status,iteration,time_ps,width_ps,trk_time_ps,trk_width_ps,pt_fit,layers,particle,good,itof_cluster,itof_correct,otof_cluster,otof_correct,itof_t_ns,otof_t_ns\n";
  constexpr auto kNone = std::numeric_limits<std::uint32_t>::max();
  std::vector<std::uint32_t> siliconRows;
  std::vector<std::uint64_t> trackParticles(tracks.size(), kNoTrackParticle);
  for (std::uint32_t t = 0; t < tracks.size(); ++t) {
    const auto& track = tracks[t];
    siliconRows.clear();
    auto inner = kNone;
    auto outer = kNone;
    std::uint64_t layers = 0;
    TimeEstPS silicon{.start = 0U, .width = std::numeric_limits<std::uint32_t>::max()};
    for (const auto& ref : references.subspan(offsets[t], offsets[t + 1U] - offsets[t])) {
      if (ref.source != kOwnRows || (ref.role & static_cast<std::uint8_t>(ReferenceRole::kOutlier)) != 0U) {
        continue;
      }
      const auto layer = geometry.surface(rows.surface[ref.row]).layer;
      layers |= std::uint64_t{1} << layer;
      if constexpr (kTOF) {
        if (layer == Det::kInnerTOFLayer) {
          inner = ref.row;
          continue;
        }
        if (layer == Det::kOuterTOFLayer) {
          outer = ref.row;
          continue;
        }
      }
      siliconRows.push_back(ref.row);
      const TimeEstPS box{.start = rows.timePS[ref.row], .width = rows.widthPS[ref.row]};
      if (silicon.isCompatible(box)) {
        silicon += box;
      } else {
        silicon = {};
      }
    }
    const auto particle = goodParticle(truth.rows, std::span<const std::uint32_t>{siliconRows});
    const bool good = truth.particles.contains(particle);
    if (good) {
      trackParticles[t] = particle;
    }
    const auto cluster = [&](std::uint32_t row) { return row == kNone ? std::int64_t{-1} : std::int64_t{rows.clusterIndex[row]}; };
    const auto correct = [&](std::uint32_t row) { return row == kNone || !good ? -1 : static_cast<std::int32_t>(truth.rows[row].carries(particle)); };
    const auto hitNS = [&](std::uint32_t row) { return row == kNone ? std::numeric_limits<double>::quiet_NaN() : 1.e-3 * static_cast<double>(std::uint64_t{rows.timePS[row]} + rows.widthPS[row]); };
    const bool ok = track.status == PropagationStatus::kOk;
    const Scalar ptFit = ok ? std::abs(std::sin(track.state.theta()) / track.state.qOverP()) : std::numeric_limits<Scalar>::quiet_NaN();
    out << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", t, static_cast<std::int32_t>(track.status), track.iteration, track.timePS, track.widthPS, silicon.start, silicon.width, ptFit, layers,
                       good ? particle : 0U, static_cast<std::int32_t>(good), cluster(inner), correct(inner), cluster(outer), correct(outer), hitNS(inner), hitNS(outer));
  }
  auto particles = openOutput(prefix + ".particles.csv");
  particles << "particle,pt,eta,pdg,origin,primary\n";
  for (const auto& [id, particle] : truth.particles) {
    particles << std::format("{},{},{},{},{},{}\n", id, particle.pt, particle.eta, particle.pdg, static_cast<std::int32_t>(particle.origin), static_cast<std::int32_t>(particle.primary));
  }
  return trackParticles;
}

} // namespace primary_vertex_study

/// The study (file comment) on \a published, the tracks of a run on \a frame
/// through \a geometry with \a prop, about \a beamLine, under
/// GTRKPVertex<DET>; \a truth, when given, labels them. Every array from
/// \a pool, on GTRKReco<DET>.threads. Returns the vertexer's products.
template <DetectorLayout Det>
  requires(std::same_as<Det, detectors::TRKFT3> || std::same_as<Det, detectors::TRKFT3TOF>)
PrimaryVertexingResult primaryVertexStudy(const PrimaryVertexStudyOptions& options, const PublishedTracks<Det>& published, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry,
                                          const Propagator& prop, const BeamLine& beamLine, const TrackingTruth* truth, std::pmr::memory_resource& pool)
{
  using namespace primary_vertex_study;
  constexpr bool kFineTime = kPrimaryVertexFineTime<Det>;
  const std::span<const TrackRecord<Det>> tracks{published.tracks};
  const std::span<const std::uint32_t> offsets{published.offsets};
  const std::span<const TrackReferenceRecord<Det>> references{published.references};
  HitTimeResolution<Det> resolution{};
  if constexpr (kFineTime) {
    resolution = workflow::Conditions<Det, true>::hitTimeResolutionPS();
  }
  detail::TaskArena arena(std::max(recoParam<Det>().threads, 0));
  std::vector<PrimaryVertexCandidateRecord> candidates;
  std::ostringstream seedDensity;
  std::ostringstream fineSeedDensity;
  PrimaryVertexAnatomy anatomy;
  PrimaryVertexDiagnostics diagnostics{.candidateRecords = &candidates};
  if ((!options.anatomy.empty() || !options.perigeePulls.empty()) && truth == nullptr) {
    throw std::runtime_error("--pv-anatomy and --perigee-pulls need the MC truth");
  }
  if (!options.anatomy.empty()) {
    diagnostics.anatomy = &anatomy;
  }
  if (options.densities) {
    diagnostics.seedDensity = &seedDensity;
    diagnostics.fineSeedDensity = &fineSeedDensity;
  }
  const auto& settings = pvertexParam<Det>();
  auto vertexed = runPrimaryVertexing<Det>(prop, geometry, frame, tracks, offsets, references, beamLine, resolution, settings, arena, pool, diagnostics);
  const auto& vertices = vertexed.vertices;
  const auto& contributors = vertexed.contributors;
  BoundedVector<o2::MCEventLabel> labels(&pool);
  if (truth != nullptr) {
    const auto rowParticlesOf = [&](std::uint32_t row) -> const RowParticles& { return truth->rows[row]; };
    labels = primaryVertexLabels<Det>(offsets, references, vertices, contributors, rowParticlesOf, arena, pool);
  }

  // The products' digests, as the bench's own.
  const auto digest = vertexDigest(vertices, contributors);
  const auto& association = vertexed.association;
  const auto associationDigestValue = associationDigest(association.entries, association.offsets);
  const auto associated = association.offsets[vertices.size()];
  const auto unassociated = association.offsets.back() - associated;
  Digest labelDigest;
  labelDigest.add(labels.size());
  for (const auto& label : labels) {
    labelDigest.add(label.getRawValue());
  }
  const auto usable = std::ranges::count_if(vertexed.perigees, [&](const PrimaryVertexTrack& track) { return primary_vertex::usable(track, beamLine, settings.maxD0NSigma); });
  const auto timed = std::ranges::count_if(vertexed.trackTimes, [](const PrimaryVertexTrackTime& time) { return std::ranges::any_of(time.hypotheses, [](const PrimaryVertexTimeHypothesis& hypothesis) { return hypothesis.sigmaPS > 0.F; }); });
  const auto withT0 = std::ranges::count_if(vertices, [](const PrimaryVertex& vertex) { return vertex.t0Contributors != 0U; });
  const auto& statuses = vertexed.fitting.statuses;
  std::string failures;
  for (std::uint32_t status = 1; status < statuses.size(); ++status) {
    if (statuses[status] != 0U) {
      failures += std::format("{}\"{}\":{}", failures.empty() ? "" : ",", status, statuses[status]);
    }
  }
  std::cout << std::format(
                 "primary vertex study: {} primary vertices, {}/{} assigned tracks; {} usable tracks, {} with a time; {} fine-time candidate splits, {} tracks reassigned with time, {}/{} vertices with t0; "
                 "failed final fits {{{}}}, {} tracks released; {} outlying contributors released, {} vertices left with fewer than two; {:.3f} s projection, {:.3f} s timing, {:.3f} s finding (seed {:.3f}, fit {:.3f}, assign {:.3f}, time {:.3f}), {:.3f} s final fit\n",
                 vertices.size(), contributors.size(), tracks.size(), usable, timed, vertexed.finding.timeSplits, vertexed.finding.timeReassignments, withT0, vertices.size(), failures,
                 vertexed.fitting.releasedTracks, vertexed.fitting.outliers, vertexed.fitting.emptied, vertexed.projectionSeconds, vertexed.timingSeconds, vertexed.findingSeconds,
                 vertexed.finding.seedSeconds, vertexed.finding.fitSeconds, vertexed.finding.assignSeconds, vertexed.finding.timeSeconds, vertexed.fitSeconds)
            << std::format("digest, primary vertices: {:016x}\n", digest)
            << std::format("primary vertex association: {} track-vertex entries of {} tracks, {} compatible with no vertex; {:.3f} s\n", associated,
                           tracks.size() - contributors.size() - unassociated, unassociated, vertexed.associationSeconds)
            << std::format("digest, primary vertex association: {:016x}\n", associationDigestValue);
  if (truth != nullptr) {
    std::cout << std::format("digest, primary vertex labels: {:016x}\n", labelDigest.result());
  }

  const auto& prefix = options.prefix;
  {
    auto out = openOutput(prefix + ".pv.csv");
    out << "vertex,x,y,z,cov_xx,cov_yx,cov_yy,cov_zx,cov_zy,cov_zz,chi2,first_contributor,contributors,start_ps,width_ps,bc_ps,t0_ps,t0_sigma_ps,t0_contributors,mc_source,mc_event,mc_weight\n";
    for (std::uint32_t v = 0; v < vertices.size(); ++v) {
      const auto& vertex = vertices[v];
      const auto& c = vertex.covariance;
      out << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}", v, vertex.position[0], vertex.position[1], vertex.position[2], c[0], c[1], c[2], c[3], c[4], c[5], vertex.chi2,
                         vertex.firstContributor, vertex.contributors, vertex.timeBox.start, vertex.timeBox.width, vertex.bcPS, vertex.t0PS, vertex.t0SigmaPS, vertex.t0Contributors);
      if (v < labels.size() && labels[v].isSet()) {
        out << std::format(",{},{},{}\n", labels[v].getSourceID(), labels[v].getEventID(), labels[v].getCorrWeight());
      } else {
        out << ",,,\n";
      }
    }
  }
  {
    auto out = openOutput(prefix + ".pv-contributors.csv");
    out << "vertex,track\n";
    for (std::uint32_t v = 0; v < vertices.size(); ++v) {
      for (const auto t : std::span{contributors}.subspan(vertices[v].firstContributor, vertices[v].contributors)) {
        out << std::format("{},{}\n", v, t);
      }
    }
  }
  {
    auto out = openOutput(prefix + ".pv-perigees.csv");
    out << "track,usable,z,d0,var_z,var_d,cov_dz,cot_theta,effective_start_ps,effective_width_ps\n";
    const auto marginPS = primary_vertex::earlyCollisionMarginPS(beamLine, settings.earlyCollisionNSigma);
    for (std::uint32_t t = 0; t < vertexed.perigees.size(); ++t) {
      const auto& perigee = vertexed.perigees[t];
      const auto box = primary_vertex::effectiveTimeBox(perigee.time, marginPS);
      out << std::format("{},{},{},{},{},{},{},{},{},{}\n", t, static_cast<std::int32_t>(primary_vertex::usable(perigee, beamLine, settings.maxD0NSigma)), perigee.z, perigee.d0, perigee.varianceZ, perigee.varianceD,
                         perigee.covarianceDZ, perigee.cotTheta, box.start, box.width);
    }
  }
  if constexpr (kFineTime) {
    auto out = openOutput(prefix + ".pv-track-times.csv");
    out << "track,pi_ps,pi_sigma_ps,pi_weight,k_ps,k_sigma_ps,k_weight,p_ps,p_sigma_ps,p_weight\n";
    for (std::uint32_t t = 0; t < vertexed.trackTimes.size(); ++t) {
      const auto& hypotheses = vertexed.trackTimes[t].hypotheses;
      if (std::ranges::none_of(hypotheses, [](const PrimaryVertexTimeHypothesis& hypothesis) { return hypothesis.sigmaPS > 0.F; })) {
        continue;
      }
      out << t;
      for (const auto& hypothesis : hypotheses) {
        out << std::format(",{},{},{}", hypothesis.timePS, hypothesis.sigmaPS, hypothesis.weight);
      }
      out << '\n';
    }
  }
  {
    auto out = openOutput(prefix + ".pv-candidates.csv");
    out << "candidate,seed_z,seed_bc,seed_tracks,seed_weight,plateau,round,first_z,first_var_z,first_contributors,first_seed_tracks,first_bc,suppressed_by,parent,final_contributors,output\n";
    for (std::uint32_t i = 0; i < candidates.size(); ++i) {
      const auto& c = candidates[i];
      // A time split's child has no seed of its own; a failed or captured
      // first fit, no first fit.
      const auto seed = c.parent == std::numeric_limits<std::uint32_t>::max() ? std::format("{},{},{},{},{},{}", c.seedZ, c.seedBC, c.seedTracks, c.seedWeight, c.plateau, c.round) : std::string{",,,,,"};
      const auto first = c.firstContributors > 0U ? std::format("{},{},{},{},{}", c.firstZ, c.firstVarianceZ, c.firstContributors, c.firstSeedTracks, c.firstBC) : std::string{",,,,"};
      out << std::format("{},{},{},{},{},{},{}\n", i, seed, first, index(c.suppressedBy), index(c.parent), c.finalContributors, index(c.output));
    }
  }
  if (options.densities) {
    openOutput(prefix + ".pv-seed-density.csv") << seedDensity.str();
    openOutput(prefix + ".pv-fine-seed-density.csv") << fineSeedDensity.str();
  }
  std::int64_t firstOrbit = -1;
  if (truth != nullptr) {
    const auto context = loadCollisionContext(options.collisionContext);
    firstOrbit = timeframeFirstOrbit(*context, *truth);
    writeTruthCollisions(prefix + ".pv-truth.csv", *context, static_cast<std::uint32_t>(firstOrbit), *truth);
    const auto trackParticles = writeTrackTruth<Det>(prefix, tracks, offsets, references, frame, geometry, *truth);
    if (!options.anatomy.empty()) {
      writePVFragmentAnatomy<Det>(options.anatomy, anatomy, candidates, vertexed, labels, trackParticles, offsets, references, *truth, beamLine, settings,
                                  primary_vertex::earlyCollisionMarginPS(beamLine, settings.earlyCollisionNSigma));
      std::cout << std::format("primary vertex anatomy written to {}.*\n", options.anatomy);
    }
    if (!options.perigeePulls.empty()) {
      const auto pulls = writePerigeePulls<Det>(options.perigeePulls, tracks, offsets, references, frame, geometry, prop, beamLine, vertexed.perigees, trackParticles, *truth, settings.maxD0NSigma, options.hits, arena);
      std::cout << std::format("perigee pulls of {} tracks written to {}.perigee-pulls.csv: {:.3f} s carries and refits on {} threads, {:.3f} s CSV\n", pulls.tracks, options.perigeePulls,
                               pulls.loopSeconds, pulls.threads, pulls.writeSeconds);
    }
  }
  const auto& finding = vertexed.finding;
  auto summary = openOutput(prefix + ".json");
  summary << std::format(R"({{"layout":"{}","input":"{}","threads":{},"tracks":{},"usable_tracks":{},"timed_tracks":{},"pv_count":{},"pv_assigned":{},"pv_t0":{},)"
                         R"("pv_time_splits":{},"pv_time_reassignments":{},"pv_seeds":{},"pv_rounds":{},"pv_candidates_kept":{},"pv_failed_fits":{{{}}},"pv_released_tracks":{},"pv_outliers":{},"pv_emptied":{},)"
                         R"("pv_stage_seconds":{{"seed":{},"fit":{},"assign":{},"time":{}}},"pv_seconds":{{"projection":{},"timing":{},"finding":{},"final_fit":{}}},)"
                         R"("tof_sigma_ps":{},"particle_track_bits":{},"first_orbit":{},"orbits":{},"collision_context":"{}","pv_digest":"{:016x}",)"
                         R"("pv_association_entries":{},"pv_unassociated":{},"pv_association_seconds":{},"pv_association_digest":"{:016x}")",
                         Det::name, options.input, arena.maxConcurrency(), tracks.size(), usable, timed, vertices.size(), contributors.size(), withT0, finding.timeSplits, finding.timeReassignments,
                         finding.seeds, finding.rounds, finding.candidates, failures, vertexed.fitting.releasedTracks, vertexed.fitting.outliers, vertexed.fitting.emptied, finding.seedSeconds, finding.fitSeconds, finding.assignSeconds,
                         finding.timeSeconds, vertexed.projectionSeconds, vertexed.timingSeconds, vertexed.findingSeconds, vertexed.fitSeconds, finestHitTimeResolution<Det>(resolution),
                         o2::MCCompLabel::nbitsTrackID, firstOrbit, o2::raw::HBFUtils::Instance().getNOrbitsPerTF(), truth != nullptr ? options.collisionContext : std::string{}, digest,
                         associated, unassociated, vertexed.associationSeconds, associationDigestValue);
  if (truth != nullptr) {
    summary << std::format(R"(,"pv_labels_digest":"{:016x}")", labelDigest.result());
  }
  summary << "}\n";
  std::cout << std::format("primary vertex study written to {}.*\n", prefix);
  return vertexed;
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_PRIMARYVERTEXINGSTUDY_H_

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

/// \file PVAssociationStudy.h
/// \brief Which primary vertices each track could be associated with, on a
///        track dump's tracks and a vertex dump's vertices (`--pv-association-
///        study <prefix>` with `--tracks-from` and `--vertices-from`), held
///        to the MC truth. ALICE 3's TRKFT3 and TRKFT3TOF.
///
/// The vertices are fixed: what is studied is the association, not the
/// vertex finding. Nothing is cut: every track and every vertex is written
/// with what a rule may test, every (track, vertex) pair the loosest window
/// admits, so that the rules are compared offline on the tables. The truth
/// sits beside, never used to pair.
///
/// The window: a track's silicon box -- the intersection of the boxes of
/// its rows the vertexing takes (`refitRow`) off the TOF's layers --
/// widened above by the early-collision margin (`earlyCollisionMarginPS`,
/// `GTRKPVertex<DET>.earlyCollisionNSigma`), as the vertexer widens its
/// boxes. A pair is a vertex whose nominal bunch crossing (`bcPS`) lies in
/// it. Every box a rule may take is a narrowing of this one (the TOF rows'
/// boxes, the track's own): a vertex outside it lies outside every box. A
/// track whose silicon rows disagree in time has no box and no pair.
///
/// Written with the prefix:
///
/// - `.pva-tracks.csv`: each track, in the published order (the contributors'
///   numbering): its status, pass, fitted pT and eta, the vertex it
///   contributes to (-1 for none); its boxes [ps from the timeframe's start]:
///   the silicon rows', each TOF layer's rows' (inner, outer; width 0 for
///   none), the track record's own; its perigee as the vertexer projects it
///   (`projectPrimaryVertexTracks`) and whether the vertexer may use it
///   (`usable`); with the TOF's layers its time at the perigee under each
///   hypothesis (pion, kaon, proton; `primary_vertex_timing::trackTime`) from
///   both TOF layers' rows, from the inner's alone and from the outer's
///   alone, for every track with such a row, usable or not; its MC truth:
///   the majority particle of its vertexing rows (`majorityParticle`, the
///   rule the vertices' labels take), the rows carrying it, its collision,
///   origin, species, kinematics, production point and mother;
/// - `.pva-vertices.csv`: each vertex: position, covariance, time box,
///   nominal bunch crossing, t0, contributors and its MC collision
///   (`primaryVertexLabels`, -1 for none) with the share of contributors
///   carrying it;
/// - `.pva-pairs.csv`: each pair, track and vertex, by track;
/// - `.pva-product.csv`: the vertexer's association product on these
///   vertices (`associatePrimaryVertices`, its times the vertexer's: the
///   usable tracks'), entry after entry: vertex (-1 for the tracks
///   compatible with none), track, its vertex count, the time chi2;
/// - `.pva.json`: the counts, the margin and the collisions' time spread
///   (`collisionTimeSigmaPS`: a vertex without t0 is known no better),
///   `GTRKPVertex<DET>.associationLateHitPS` (the association's box: the
///   vertexer's, the inner TOF row's lower edge that much earlier), the
///   digests read and written, the times.

#ifndef GTRK_STUDY_PVASSOCIATIONSTUDY_H_
#define GTRK_STUDY_PVASSOCIATIONSTUDY_H_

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
#include "GenericTracking/Study/DecayTrees.h"
#include "GenericTracking/Study/MCTruth.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Study/TrackingInput.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"
#include "GenericTracking/Vertexing/PrimaryVertexing.h"

#include "TrackDump.h"
#include "VertexDump.h"

#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCEventLabel.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <format>
#include <iostream>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace o2::gtrk::study
{

/// What `--pv-association-study` writes.
struct PVAssociationStudyOptions {
  std::string prefix; ///< the outputs' prefix
  std::string input;  ///< the tracking input, named in the summary
};

namespace pv_association
{

/// The TOF rows a track's time is formed from: both layers', the inner's
/// alone, the outer's alone.
enum class TimeRows : std::uint8_t {
  kBoth,
  kInner,
  kOuter,
  kCount
};
inline constexpr std::uint32_t kTimeRows = static_cast<std::uint32_t>(TimeRows::kCount);
inline constexpr std::array<std::string_view, kTimeRows> kTimeRowsNames{"both", "inner", "outer"};

/// A track's boxes [ps from the timeframe's start]: of its vertexing rows
/// off the TOF's layers, on the inner TOF layer and on the outer; width 0
/// for none, or for rows that disagree.
struct TrackBoxes {
  TimeEstPS silicon{};
  TimeEstPS innerTOF{};
  TimeEstPS outerTOF{};
};

/// The intersection of \a box and \a row; empty (width 0) when they
/// disagree. \a open: \a box holds no row yet.
inline void narrow(TimeEstPS& box, bool& open, const TimeEstPS& row)
{
  if (open) {
    box = row;
    open = false;
  } else if (box.width != 0U && box.isCompatible(row)) {
    box += row;
  } else {
    box = {};
  }
}

/// The boxes of the track of references \a chain.
template <DetectorLayout Det>
[[nodiscard]] TrackBoxes trackBoxes(const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame, std::span<const TrackReferenceRecord<Det>> chain)
{
  const auto rows = frame.measurements();
  TrackBoxes boxes;
  bool siliconOpen = true;
  bool innerOpen = true;
  bool outerOpen = true;
  for (const auto& ref : chain) {
    if (!refitRow(ref)) {
      continue;
    }
    const TimeEstPS row{.start = rows.timePS[ref.row], .width = rows.widthPS[ref.row]};
    if constexpr (requires { Det::kInnerTOFLayer; }) {
      const auto layer = geometry.surface(rows.surface[ref.row]).layer;
      if (layer == Det::kInnerTOFLayer) {
        narrow(boxes.innerTOF, innerOpen, row);
        continue;
      }
      if (layer == Det::kOuterTOFLayer) {
        narrow(boxes.outerTOF, outerOpen, row);
        continue;
      }
    }
    narrow(boxes.silicon, siliconOpen, row);
  }
  return boxes;
}

/// A track's MC truth: the majority particle of its vertexing rows and how
/// many of them carry it.
struct TrackTruth {
  std::uint64_t particle = kNoTrackParticle;
  std::uint32_t carried = 0U;
  std::uint32_t rows = 0U;
};

/// \a label's collision as `collisionOf` packs it, -1 when unset.
[[nodiscard]] inline std::int64_t collisionOfLabel(const o2::MCEventLabel& label)
{
  if (!label.isSet()) {
    return -1;
  }
  return static_cast<std::int64_t>((static_cast<std::uint64_t>(label.getSourceID()) << o2::MCCompLabel::nbitsEvID) | static_cast<std::uint64_t>(label.getEventID()));
}

} // namespace pv_association

/// The study (file comment) on \a published, the tracks of a run on \a frame
/// through \a geometry with \a prop, about \a beamLine, and \a dumped, their
/// vertices, under GTRKPVertex<DET>; \a truth labels them. Every array from
/// \a pool, on GTRKReco<DET>.threads.
template <DetectorLayout Det>
  requires(std::same_as<Det, detectors::TRKFT3> || std::same_as<Det, detectors::TRKFT3TOF>)
void pvAssociationStudy(const PVAssociationStudyOptions& options, const PublishedTracks<Det>& published, const DumpedVertices& dumped, const TimeFrame<Det>& frame,
                        const TrackingGeometry<Det>& geometry, const Propagator& prop, const BeamLine& beamLine, const TrackingTruth& truth, std::pmr::memory_resource& pool)
{
  using namespace pv_association;
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); };
  constexpr bool kFineTime = kPrimaryVertexFineTime<Det>;
  const std::span<const TrackRecord<Det>> tracks{published.tracks};
  const std::span<const std::uint32_t> offsets{published.offsets};
  const std::span<const TrackReferenceRecord<Det>> references{published.references};
  const std::span<const PrimaryVertex> vertices{dumped.vertices};
  const std::span<const std::uint32_t> contributors{dumped.contributors};
  const auto n = static_cast<std::uint32_t>(tracks.size());
  const auto chainOf = [&](std::uint32_t t) { return references.subspan(offsets[t], offsets[t + 1U] - offsets[t]); };
  const auto& settings = pvertexParam<Det>();
  const auto marginPS = primary_vertex::earlyCollisionMarginPS(beamLine, settings.earlyCollisionNSigma);
  detail::TaskArena arena(std::max(recoParam<Det>().threads, 0));
  auto start = Clock::now();

  // Per track: its boxes, perigee, times and truth.
  std::vector<TrackBoxes> boxes(n);
  std::vector<TrackTruth> particles(n);
  detail::parallelFor(arena, 0U, n, 256, [&](std::uint32_t first, std::uint32_t last) {
    std::vector<std::uint32_t> rows;
    for (auto t = first; t < last; ++t) {
      const auto chain = chainOf(t);
      boxes[t] = trackBoxes<Det>(geometry, frame, chain);
      rows.clear();
      for (const auto& ref : chain) {
        if (refitRow(ref)) {
          rows.push_back(ref.row);
        }
      }
      const auto majority = majorityParticle(truth.rows, std::span<const std::uint32_t>{rows});
      particles[t] = {.particle = majority.particle, .carried = majority.carried, .rows = static_cast<std::uint32_t>(rows.size())};
    }
  });
  const auto perigees = projectPrimaryVertexTracks<Det>(tracks, offsets, references, frame, prop, geometry, beamLine, settings.minVertexDetectorLayers, arena, pool);
  std::array<std::vector<PrimaryVertexTrackTime>, kTimeRows> times;
  std::array<std::uint32_t, kTimeRows> timed{};
  if constexpr (kFineTime) {
    const auto resolution = workflow::Conditions<Det, true>::hitTimeResolutionPS();
    const auto maxChi2 = primary_vertex_timing::hypothesisMaxChi2(settings.timeOutlierNSigma);
    const auto rowsPS = frame.measurements();
    for (auto& perRows : times) {
      perRows.assign(n, PrimaryVertexTrackTime{});
    }
    detail::parallelFor(arena, 0U, n, 32, [&](std::uint32_t first, std::uint32_t last) {
      std::array<std::uint32_t, kMaxRefitRows> path{};
      std::array<std::uint32_t, kMaxRefitRows> kept{};
      for (auto t = first; t < last; ++t) {
        if (tracks[t].status != PropagationStatus::kOk) {
          continue;
        }
        const auto count = refitPathRows<Det>(frame, chainOf(t), std::span{path});
        if (count > path.size()) {
          continue;
        }
        for (std::uint32_t variant = 0; variant < kTimeRows; ++variant) {
          // The other TOF layer's rows left out; a path without a TOF row
          // gives no time (`trackTime`).
          std::uint32_t k = 0;
          for (std::uint32_t i = 0; i < count; ++i) {
            const auto layer = geometry.surface(rowsPS.surface[path[i]]).layer;
            if ((variant == static_cast<std::uint32_t>(TimeRows::kInner) && layer == Det::kOuterTOFLayer) ||
                (variant == static_cast<std::uint32_t>(TimeRows::kOuter) && layer == Det::kInnerTOFLayer)) {
              continue;
            }
            kept[k++] = path[i];
          }
          times[variant][t] = primary_vertex_timing::trackTime(prop, geometry, frame, std::span<const std::uint32_t>{kept}.first(k), beamLine, resolution, maxChi2);
        }
      }
    });
    for (std::uint32_t variant = 0; variant < kTimeRows; ++variant) {
      timed[variant] = static_cast<std::uint32_t>(std::ranges::count_if(times[variant], [](const PrimaryVertexTrackTime& time) {
        return std::ranges::any_of(time.hypotheses, [](const PrimaryVertexTimeHypothesis& hypothesis) { return hypothesis.sigmaPS > 0.F; });
      }));
    }
  }
  const auto trackSeconds = seconds(start);

  // The vertices: each one's contributors and MC collision.
  start = Clock::now();
  std::vector<std::int64_t> contributorOf(n, -1);
  for (std::uint32_t v = 0; v < vertices.size(); ++v) {
    for (const auto t : contributors.subspan(vertices[v].firstContributor, vertices[v].contributors)) {
      contributorOf[t] = v;
    }
  }
  const auto rowParticlesOf = [&](std::uint32_t row) -> const RowParticles& { return truth.rows[row]; };
  const auto labels = primaryVertexLabels<Det>(offsets, references, vertices, contributors, rowParticlesOf, arena, pool);

  // The pairs: the vertices whose nominal bunch crossing lies in the track's
  // window, found among the vertices sorted by it.
  std::vector<std::uint32_t> byBC(vertices.size());
  std::iota(byBC.begin(), byBC.end(), 0U);
  std::ranges::sort(byBC, [&](std::uint32_t a, std::uint32_t b) { return vertices[a].bcPS < vertices[b].bcPS || (vertices[a].bcPS == vertices[b].bcPS && a < b); });
  std::vector<std::uint32_t> firstPair(n + 1U, 0U);
  std::vector<std::uint32_t> pairs;
  std::uint32_t withoutBox = 0U;
  for (std::uint32_t t = 0; t < n; ++t) {
    firstPair[t] = static_cast<std::uint32_t>(pairs.size());
    if (boxes[t].silicon.width == 0U) {
      ++withoutBox;
      continue;
    }
    const auto window = primary_vertex::effectiveTimeBox(boxes[t].silicon, marginPS);
    auto at = std::ranges::lower_bound(byBC, window.lower(), {}, [&](std::uint32_t v) { return vertices[v].bcPS; });
    for (; at != byBC.end() && window.contains(vertices[*at].bcPS); ++at) {
      pairs.push_back(*at);
    }
    std::sort(pairs.begin() + firstPair[t], pairs.end());
  }
  firstPair[n] = static_cast<std::uint32_t>(pairs.size());
  Digest pairDigest;
  pairDigest.column(firstPair.data(), firstPair.size());
  pairDigest.column(pairs.data(), pairs.size());
  const auto pairSeconds = seconds(start);

  // The product, as the vertexer makes it after its final fit.
  BoundedVector<PrimaryVertexTrackTime> vertexerTimes(&pool);
  if constexpr (kFineTime) {
    const auto usable = usablePrimaryVertexTracks(std::span<const PrimaryVertexTrack>{perigees}, beamLine, settings.maxD0NSigma, pool);
    vertexerTimes = primaryVertexTrackTimes<Det>(prop, geometry, frame, tracks, offsets, references, usable, beamLine, workflow::Conditions<Det, true>::hitTimeResolutionPS(),
                                                 primary_vertex_timing::hypothesisMaxChi2(settings.timeOutlierNSigma), arena, pool);
  }
  start = Clock::now();
  const auto product = associatePrimaryVertices<Det>(geometry, frame, offsets, references, vertices, contributors, vertexerTimes, beamLine, settings, arena, pool);
  const auto productSeconds = seconds(start);

  // The tables.
  start = Clock::now();
  const auto& prefix = options.prefix;
  {
    auto out = openOutput(prefix + ".pva-tracks.csv");
    out << "track,status,iteration,pt_fit,eta_fit,contributor_of,si_start_ps,si_width_ps,itof_start_ps,itof_width_ps,otof_start_ps,otof_width_ps,trk_start_ps,trk_width_ps,"
           "has_perigee,usable,z,d0,var_z,var_d,cov_dz,cot_theta";
    if constexpr (kFineTime) {
      for (const auto name : kTimeRowsNames) {
        for (const auto* species : {"pi", "k", "p"}) {
          out << std::format(",{0}_{1}_ps,{0}_{1}_sigma_ps,{0}_{1}_weight", name, species);
        }
      }
    }
    out << ",particle,carried,rows,collision,origin,pdg,pt,eta,vx,vy,vz,mother,mother_pdg\n";
    std::string line;
    for (std::uint32_t t = 0; t < n; ++t) {
      const auto& track = tracks[t];
      const auto& b = boxes[t];
      const auto& perigee = perigees[t];
      const bool ok = track.status == PropagationStatus::kOk;
      const Scalar theta = track.state.theta();
      const Scalar ptFit = ok ? std::abs(std::sin(theta) / track.state.qOverP()) : std::numeric_limits<Scalar>::quiet_NaN();
      const Scalar etaFit = ok ? -std::log(std::tan(0.5F * theta)) : std::numeric_limits<Scalar>::quiet_NaN();
      const bool hasPerigee = perigee.time.width != 0U;
      line = std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}", t, static_cast<std::int32_t>(track.status), track.iteration, ptFit, etaFit, contributorOf[t], b.silicon.start, b.silicon.width,
                         b.innerTOF.start, b.innerTOF.width, b.outerTOF.start, b.outerTOF.width, track.timePS, track.widthPS, static_cast<std::int32_t>(hasPerigee),
                         static_cast<std::int32_t>(primary_vertex::usable(perigee, beamLine, settings.maxD0NSigma)));
      line += hasPerigee ? std::format(",{},{},{},{},{},{}", perigee.z, perigee.d0, perigee.varianceZ, perigee.varianceD, perigee.covarianceDZ, perigee.cotTheta) : std::string{",,,,,,"};
      if constexpr (kFineTime) {
        for (const auto& perRows : times) {
          for (const auto& hypothesis : perRows[t].hypotheses) {
            line += hypothesis.sigmaPS > 0.F ? std::format(",{},{},{}", hypothesis.timePS, hypothesis.sigmaPS, hypothesis.weight) : std::string{",,,"};
          }
        }
      }
      const auto& label = particles[t];
      if (label.particle == kNoTrackParticle) {
        line += std::format(",,0,{},-1,,,,,,,,,\n", label.rows);
      } else {
        line += std::format(",{},{},{},{}", label.particle, label.carried, label.rows, collisionOf(label.particle));
        const auto found = truth.particles.find(label.particle);
        if (found == truth.particles.end()) {
          line += ",,,,,,,";
        } else {
          const auto& p = found->second;
          line += std::format(",{},{},{},{},{},{},{}", static_cast<std::int32_t>(p.origin), p.pdg, p.pt, p.eta, p.vx, p.vy, p.vz);
        }
        const auto* member = truth.trees.find(label.particle);
        if (member == nullptr || member->mother == kNoTreeParticle) {
          line += ",,\n";
        } else {
          const auto* mother = truth.trees.find(member->mother);
          line += std::format(",{},{}\n", member->mother, mother != nullptr ? std::format("{}", mother->pdg) : std::string{});
        }
      }
      out << line;
    }
  }
  {
    auto out = openOutput(prefix + ".pva-vertices.csv");
    out << "vertex,x,y,z,cov_xx,cov_yx,cov_yy,cov_zx,cov_zy,cov_zz,chi2,contributors,start_ps,width_ps,bc_ps,t0_ps,t0_sigma_ps,t0_contributors,collision,collision_share\n";
    for (std::uint32_t v = 0; v < vertices.size(); ++v) {
      const auto& vertex = vertices[v];
      const auto& c = vertex.covariance;
      out << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", v, vertex.position[0], vertex.position[1], vertex.position[2], c[0], c[1], c[2], c[3], c[4], c[5], vertex.chi2,
                         vertex.contributors, vertex.timeBox.start, vertex.timeBox.width, vertex.bcPS, vertex.t0PS, vertex.t0SigmaPS, vertex.t0Contributors, collisionOfLabel(labels[v]),
                         labels[v].isSet() ? labels[v].getCorrWeight() : 0.F);
    }
  }
  {
    auto out = openOutput(prefix + ".pva-pairs.csv");
    out << "track,vertex\n";
    std::string chunk;
    for (std::uint32_t t = 0; t < n; ++t) {
      for (const auto v : std::span{pairs}.subspan(firstPair[t], firstPair[t + 1U] - firstPair[t])) {
        chunk += std::format("{},{}\n", t, v);
      }
      if (chunk.size() > (std::size_t{1} << 20U)) {
        out << chunk;
        chunk.clear();
      }
    }
    out << chunk;
  }
  {
    auto out = openOutput(prefix + ".pva-product.csv");
    out << "vertex,track,vertices,time_chi2\n";
    std::string chunk;
    for (std::uint32_t v = 0; v + 1U < product.offsets.size(); ++v) {
      const auto vertex = v < vertices.size() ? std::int64_t{v} : std::int64_t{-1};
      for (const auto& entry : std::span{product.entries}.subspan(product.offsets[v], product.offsets[v + 1U] - product.offsets[v])) {
        chunk += std::isnan(entry.timeChi2) ? std::format("{},{},{},\n", vertex, entry.track, entry.vertices) : std::format("{},{},{},{}\n", vertex, entry.track, entry.vertices, entry.timeChi2);
      }
      if (chunk.size() > (std::size_t{1} << 20U)) {
        out << chunk;
        chunk.clear();
      }
    }
    out << chunk;
  }
  const auto writeSeconds = seconds(start);

  std::cout << std::format("pv association study: {} tracks, {} vertices, {} pairs; {} tracks without a box; margin {} ps", n, vertices.size(), pairs.size(), withoutBox, marginPS);
  if constexpr (kFineTime) {
    std::cout << std::format("; timed tracks {} both, {} inner, {} outer", timed[0], timed[1], timed[2]);
  }
  std::cout << std::format("; {:.3f} s tracks, {:.3f} s pairs, {:.3f} s tables\n", trackSeconds, pairSeconds, writeSeconds)
            << std::format("digest, pv association pairs: {:016x}\n", pairDigest.result())
            << std::format("primary vertex association: {} entries, {} compatible with no vertex, {:.3f} s\n", product.offsets[vertices.size()],
                           product.offsets.back() - product.offsets[vertices.size()], productSeconds)
            << std::format("digest, primary vertex association: {:016x}\n", associationDigest(product.entries, product.offsets));
  auto summary = openOutput(prefix + ".pva.json");
  summary << std::format(R"({{"layout":"{}","input":"{}","threads":{},"tracks":{},"vertices":{},"contributors":{},"pairs":{},"tracks_without_box":{},"margin_ps":{},"collision_time_sigma_ps":{},"association_late_hit_ps":{},)"
                         R"("timed_tracks":{{"both":{},"inner":{},"outer":{}}},"seconds":{{"tracks":{},"pairs":{},"tables":{}}},"vertices_digest":"{:016x}","pairs_digest":"{:016x}"}})",
                         Det::name, options.input, arena.maxConcurrency(), n, vertices.size(), contributors.size(), pairs.size(), withoutBox, marginPS, collisionTimeSigmaPS(beamLine), settings.associationLateHitPS, timed[0], timed[1], timed[2], trackSeconds, pairSeconds,
                         writeSeconds, vertexDigest(vertices, contributors), pairDigest.result())
          << '\n';
  std::cout << std::format("pv association study written to {}.pva-*\n", prefix);
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_PVASSOCIATIONSTUDY_H_

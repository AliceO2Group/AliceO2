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

/// \file PrimaryVertexing.h
/// \brief The primary vertexing of a timeframe (`runPrimaryVertexing`), the
///        vertexer's (PrimaryVertexerDevice.h) and the bench's study's: the
///        tracker's tracks at their perigee about the beam line, and with the
///        TOF's layers their times per mass hypothesis; the vertices found
///        from them and fitted anew; with MC, their collisions.

#ifndef GTRK_VERTEXING_PRIMARYVERTEXING_H_
#define GTRK_VERTEXING_PRIMARYVERTEXING_H_

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Detectors/TRKFT3TOF.h"
#include "GenericTracking/Tracking/BeamLine.h"
#include "GenericTracking/Tracking/HypothesisRefit.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackLabel.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Tracking/TrackTime.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"
#include "GenericTracking/Vertexing/PrimaryVertexFit.h"
#include "GenericTracking/Vertexing/PrimaryVertexSettings.h"

#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCEventLabel.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>

namespace o2::gtrk
{

/// Whether the track has rows on at least \a minLayers distinct
/// vertex-detector layers (`PrimaryVertexSettings::minVertexDetectorLayers`):
/// tracks that start further out carry millimetre z resolution and most of
/// the material secondaries.
template <DetectorLayout Det>
[[nodiscard]] bool reachesVertexDetector(const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame,
                                         std::span<const TrackReferenceRecord<Det>> chain, std::uint32_t minLayers)
{
  const auto rows = frame.measurements();
  std::uint32_t layers = 0;
  for (const auto& ref : chain) {
    if (refitRow(ref)) {
      const auto layer = geometry.surface(rows.surface[ref.row]).layer;
      if (layer < detectors::trkft3::kVDRadius.size()) {
        layers |= 1U << layer;
      }
    }
  }
  return std::cmp_greater_equal(std::popcount(layers), minLayers);
}

/// The track's time box for the vertexing: the intersection of its rows'
/// boxes (`refitRow`), without the outer TOF's. That row is matched at the
/// end of the track's longest extrapolation, so it is the likeliest to be
/// another particle's hit, which would pin the box to another bunch
/// crossing; the inner TOF's row narrows the box as far, its box reaching
/// \a innerTOFLatePS earlier (0 for the vertexing's own box; the
/// association's allowance for a hit that comes late, `PrimaryVertexSettings::
/// associationLateHitPS`). Without \a withInnerTOF that row is left out too:
/// the silicon rows' box. Empty without such a row, or when the rows
/// disagree.
template <DetectorLayout Det>
[[nodiscard]] TimeEstPS vertexingTimeBox(const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame,
                                         std::span<const TrackReferenceRecord<Det>> chain, [[maybe_unused]] std::uint32_t innerTOFLatePS,
                                         [[maybe_unused]] bool withInnerTOF)
{
  const auto rows = frame.measurements();
  TimeEstPS box{.start = 0U, .width = std::numeric_limits<std::uint32_t>::max()};
  bool any = false;
  for (const auto& ref : chain) {
    if (!refitRow(ref)) {
      continue;
    }
    TimeEstPS row{.start = rows.timePS[ref.row], .width = rows.widthPS[ref.row]}; // NOLINT(misc-const-correctness): widened under if constexpr, which the check does not see
    if constexpr (requires { Det::kOuterTOFLayer; }) {
      const auto layer = geometry.surface(rows.surface[ref.row]).layer;
      if (layer == Det::kOuterTOFLayer) {
        continue;
      }
      if (layer == Det::kInnerTOFLayer) {
        if (!withInnerTOF) {
          continue;
        }
        const auto earlier = std::min(row.start, innerTOFLatePS);
        row.start -= earlier;
        row.width += earlier;
      }
    }
    if (!box.isCompatible(row)) {
      return {};
    }
    box += row;
    any = true;
  }
  return any ? box : TimeEstPS{};
}

/// Each track's perigee about the beam line, in the track order, on
/// \a arena's threads into \a pool: the primary vertexing's input. A failed
/// track, one without an inward state or one with fewer vertex-detector
/// layers than \a minLayers keeps an empty, unusable entry.
template <DetectorLayout Det>
[[nodiscard]] BoundedVector<PrimaryVertexTrack> projectPrimaryVertexTracks(std::span<const TrackRecord<Det>> tracks, std::span<const std::uint32_t> trackOffsets,
                                                                           std::span<const TrackReferenceRecord<Det>> references, const TimeFrame<Det>& frame,
                                                                           const Propagator& prop, const TrackingGeometry<Det>& geometry, const BeamLine& beam,
                                                                           std::uint32_t minLayers, detail::TaskArena& arena, std::pmr::memory_resource& pool)
{
  BoundedVector<PrimaryVertexTrack> perigees(tracks.size(), &pool);
  detail::parallelFor(arena, 0, tracks.size(), 256, [&](auto first, auto last) {
    for (auto i = first; i < last; ++i) {
      const auto& track = tracks[i];
      const auto chain = references.subspan(trackOffsets[i], trackOffsets[i + 1] - trackOffsets[i]);
      if (track.status != PropagationStatus::kOk || track.state.surface >= static_cast<SensorID>(Det::nSensors) ||
          !reachesVertexDetector(geometry, frame, chain, minLayers)) {
        continue;
      }
      perigees[i] = projectPrimaryVertexTrack(prop, geometry, track.state, vertexingTimeBox(geometry, frame, chain, 0U, true), vertexingTimeBox(geometry, frame, chain, 0U, false), beam);
    }
  });
  return perigees;
}

/// The indices of the perigees the vertexing can use (`primary_vertex::
/// usable`, \a maxD0NSigma), in order, into \a pool: the only tracks whose
/// times it reads.
[[nodiscard]] inline BoundedVector<std::uint32_t> usablePrimaryVertexTracks(std::span<const PrimaryVertexTrack> perigees, const BeamLine& beam, Scalar maxD0NSigma,
                                                                            std::pmr::memory_resource& pool)
{
  BoundedVector<std::uint32_t> indices(&pool);
  for (std::uint32_t i = 0; i < perigees.size(); ++i) {
    if (primary_vertex::usable(perigees[i], beam, maxD0NSigma)) {
      indices.push_back(i);
    }
  }
  return indices;
}

/// Each layer's hit time resolution [ps], from the conditions: positive on
/// the layers timed per hit (the TOF's), 0 on those a readout frame times.
template <DetectorLayout Det>
using HitTimeResolution = std::array<Scalar, static_cast<std::size_t>(Detector<Det>::nLayers)>;

/// The finest of \a resolution's positive entries [ps], what the finder
/// takes as a TOF hit's resolution; 0 without one.
template <DetectorLayout Det>
[[nodiscard]] Scalar finestHitTimeResolution(const HitTimeResolution<Det>& resolution)
{
  Scalar finest = 0.F;
  for (const auto sigma : resolution) {
    if (sigma > 0.F && (!(finest > 0.F) || sigma < finest)) {
      finest = sigma;
    }
  }
  return finest;
}

namespace primary_vertex_timing
{

/// The hypotheses a track's time is formed under, in the order of
/// `PrimaryVertexTrackTime::hypotheses`.
inline constexpr std::array kSpecies{Species::kPion, Species::kKaon, Species::kProton};

/// The chi2 a hypothesis's timed measurements may reach about its time, by
/// their degrees of freedom (`TrackTime::ndf`, the index): the quantile of
/// the two-sided Gaussian probability of \a nSigma
/// (`PrimaryVertexSettings::timeOutlierNSigma`). A single measurement (no
/// degree of freedom) tests nothing.
using HypothesisMaxChi2 = std::array<Scalar, kMaxTimedMeasurements>;
[[nodiscard]] inline HypothesisMaxChi2 hypothesisMaxChi2(Scalar nSigma)
{
  HypothesisMaxChi2 cut{};
  for (std::uint32_t ndf = 1; ndf < kMaxTimedMeasurements; ++ndf) {
    cut[ndf] = static_cast<Scalar>(chiSquareQuantile(static_cast<std::int32_t>(ndf), static_cast<double>(nSigma)));
  }
  return cut;
}

/// A refit's anchored paths (`anchoredPath`), taken as its filtered states
/// arrive: on measurement i >= 2 the outward pass's state, else the inward
/// pass's (the outward pass runs first); on measurement 1 always the inward
/// pass's. Paths are taken up to the last timed measurement; every
/// measurement must have such a state.
template <class Det, class Chain>
struct AnchoredPaths {
  const Propagator* prop = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  const Chain* chain = nullptr;
  std::int32_t lastTimed = 0;
  mutable std::array<AnchoredPath, kMaxRefitRows> paths{};
  mutable std::uint64_t outward = 0; ///< bit i: measurement i's path is the outward pass's
  mutable std::uint64_t seen = 0;    ///< bit i: measurement i has a state its path can take

  void operator()(PropagationDirection /*unused*/, std::int32_t /*unused*/, Scalar /*unused*/) const {}
  void state(PropagationDirection direction, std::int32_t index, const BoundParameters& parameters, const CovarianceFactors& /*unused*/, const o2::gtrk::detail::PassReference& /*unused*/) const
  {
    const auto bit = std::uint64_t{1} << index;
    const bool out = direction == PropagationDirection::kForward;
    if (out && index < 2) {
      return;
    }
    seen |= bit;
    if (index == 0 || index > lastTimed || (!out && (outward & bit) != 0U)) {
      return;
    }
    if (out) {
      outward |= bit;
    }
    paths[static_cast<std::uint32_t>(index)] = anchoredPath(*prop, *geometry, parameters, TrackingSurface(geometry->planeOf((*chain)[index - 1])));
  }

  /// Whether each of the \a n measurements after the first has a state.
  [[nodiscard]] bool complete(std::uint32_t n) const
  {
    const auto all = n >= 64U ? ~std::uint64_t{0} : (std::uint64_t{1} << n) - 1U;
    return (seen | 1U) == all;
  }
};

/// The time of the track of rows \a trackRows (`refitPathRows`) at its
/// perigee about (\a beam.x, \a beam.y) under each hypothesis (`kSpecies`):
/// its rows refitted under the species (`refitRowsWithHypothesis`), carried
/// to the perigee (`carryToPerigee`), and the flights from there to its TOF
/// rows (`flightTimes`, on the refit's anchored paths) taken off their times
/// (`estimateTrackTime`), each of its layer's hit variance (\a resolution
/// squared, [ps^2]). A hypothesis whose refit fails or whose intervals it
/// does not fit (chi2 above \a maxChi2 at their degrees of freedom) has none.
template <class Det>
  requires std::same_as<Det, detectors::TRKFT3TOF>
[[nodiscard]] PrimaryVertexTrackTime trackTime(const Propagator& prop, const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame,
                                               std::span<const std::uint32_t> trackRows, const BeamLine& beam, const HitTimeResolution<Det>& resolution, const HypothesisMaxChi2& maxChi2)
{
  const auto n = static_cast<std::uint32_t>(trackRows.size());
  if (n < 2U || n > kMaxRefitRows) {
    return {};
  }

  const auto rows = frame.measurements();
  std::uint64_t timed = 0;
  auto originPS = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t timedRows = 0;
  for (std::uint32_t i = 0; i < n; ++i) {
    const auto row = trackRows[i];
    const auto layer = geometry.surface(rows.surface[row]).layer;
    if (layer == Det::kInnerTOFLayer || layer == Det::kOuterTOFLayer) {
      timed |= std::uint64_t{1} << i;
      originPS = std::min(originPS, rows.timePS[row]);
      ++timedRows;
    }
  }
  if (timedRows == 0U || timedRows > kMaxTimedMeasurements) {
    return {};
  }
  std::array<TimedMeasurement, kMaxTimedMeasurements> measurements{};
  for (std::uint32_t i = 0, k = 0; i < n; ++i) {
    if (((timed >> i) & 1U) != 0U) {
      const auto sigma = resolution[geometry.surface(rows.surface[trackRows[i]]).layer];
      measurements[k++] = {timedMeasurementPS(rows[trackRows[i]], originPS), sigma * sigma};
    }
  }

  const RowChain<Det> chain{.frame = &frame, .rows = trackRows.data()};
  const auto& innermost = geometry.planeOf(chain[0]);
  PrimaryVertexTrackTime result;
  for (std::uint32_t h = 0; h < kSpecies.size(); ++h) {
    Propagator hypothesis = prop;
    hypothesis.setSpecies(kSpecies[h]);
    const AnchoredPaths<Det, RowChain<Det>> anchors{.prop = &hypothesis, .geometry = &geometry, .chain = &chain, .lastTimed = 63 - std::countl_zero(timed)};
    auto fit = refitRowsWithHypothesis(prop, geometry, detail::LayerMaterial{}, chain, static_cast<std::int32_t>(n), kSpecies[h], anchors);
    if (fit.status != PropagationStatus::kOk || !anchors.complete(n) || carryToPerigee(prop, geometry, innermost, fit, static_cast<Scalar>(beam.x), static_cast<Scalar>(beam.y)) != PropagationStatus::kOk) {
      continue;
    }
    const auto flight = flightTimes(hypothesis, geometry, detail::LayerMaterial{}, fit.perigee, fit.perigeePlane, chain, static_cast<std::int32_t>(n), timed, anchors.paths.data());
    if (flight.status != PropagationStatus::kOk) {
      continue;
    }
    const auto estimate = estimateTrackTime(flight, measurements.data(), fit.perigee.cov);
    if (!estimate.ok || (estimate.ndf > 0 && !(estimate.chi2 <= maxChi2[static_cast<std::uint32_t>(estimate.ndf)]))) {
      continue;
    }
    // The measured intervals' likelihood under the hypothesis; one timed
    // measurement measures no interval.
    const float weight = std::exp(-0.5F * (estimate.chi2 + estimate.intervalLogDeterminant));
    // In double: a time in ps from the timeframe's start, beyond a float's 24 bits.
    result.hypotheses[h] = {static_cast<double>(originPS) + static_cast<double>(estimate.timePS), std::sqrt(estimate.variancePS2), weight};
  }
  return result;
}

} // namespace primary_vertex_timing

/// The times of the tracks \a timedTracks (`primary_vertex_timing::trackTime`),
/// in the order of the published tracks, on \a arena's threads into \a pool;
/// every other track's has no hypothesis. \a resolution is each layer's hit
/// time resolution; \a maxChi2 the hypotheses' test (`hypothesisMaxChi2`).
template <class Det>
  requires std::same_as<Det, detectors::TRKFT3TOF>
[[nodiscard]] BoundedVector<PrimaryVertexTrackTime> primaryVertexTrackTimes(const Propagator& prop, const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame,
                                                                            std::span<const TrackRecord<Det>> tracks,
                                                                            std::span<const std::uint32_t> trackOffsets,
                                                                            std::span<const TrackReferenceRecord<Det>> references,
                                                                            std::span<const std::uint32_t> timedTracks, const BeamLine& beam, const HitTimeResolution<Det>& resolution,
                                                                            const primary_vertex_timing::HypothesisMaxChi2& maxChi2, detail::TaskArena& arena,
                                                                            std::pmr::memory_resource& pool)
{
  BoundedVector<PrimaryVertexTrackTime> estimates(tracks.size(), &pool);
  detail::parallelFor(arena, 0, timedTracks.size(), 32, [&](auto first, auto last) {
    for (auto t = first; t < last; ++t) {
      const auto i = timedTracks[t];
      if (tracks[i].status == PropagationStatus::kOk) {
        const auto chain = references.subspan(trackOffsets[i], trackOffsets[i + 1] - trackOffsets[i]);
        std::array<std::uint32_t, kMaxRefitRows> rows;
        const auto n = refitPathRows<Det>(frame, chain, std::span{rows});
        if (n <= rows.size()) {
          estimates[i] = primary_vertex_timing::trackTime(prop, geometry, frame, std::span{rows}.first(n), beam, resolution, maxChi2);
        }
      }
    }
  });
  return estimates;
}

/// The beam line as the final vertex fit's prior: its position and its
/// widths, along z the luminous region's.
[[nodiscard]] inline MeasuredPoint beamLinePrior(const BeamLine& line)
{
  MeasuredPoint prior{.position = {line.x, line.y, line.z}};
  prior.covariance[covIndex(0, 0)] = line.sigmaX * line.sigmaX;
  prior.covariance[covIndex(1, 1)] = line.sigmaY * line.sigmaY;
  prior.covariance[covIndex(2, 2)] = line.sigmaZ * line.sigmaZ;
  return prior;
}

/// How the final fits ended: per status (VertexFitStatus) the vertices, and
/// the tracks of the vertices they dropped; the contributors the outlier
/// test released, and the vertices it left with fewer than two tracks
/// (dropped, their last track among the released).
struct PrimaryVertexRefitReport {
  std::array<std::uint32_t, static_cast<std::uint32_t>(VertexFitStatus::kCount)> statuses{};
  std::uint32_t releasedTracks = 0;
  std::uint32_t outliers = 0;
  std::uint32_t emptied = 0;
};

/// Each of \a vertices fitted anew from its contributors (\a contributors,
/// the finder's ranges) by `PrimaryVertexFitter`: each track's own fit, the
/// tracker's pion state on its innermost measurement, carried with the
/// material to the perigee plane about the vertex and taken there as the
/// helix from it; the beam line \a prior a Gaussian constraint; the finder's
/// position the start. A contributor whose chi2 increment
/// (`PrimaryVertexFitter::chi2Increment`) exceeds \a maxIncrement is
/// released and the vertex fitted again without the released ones, from the
/// last fit's position, until none exceeds it; the vertex's time box is then
/// its remaining tracks' (\a perigees' boxes, each \a marginPS longer, as
/// the finder's), its t0 stays the finder's. The fit's position, covariance
/// and chi2 replace the finder's. A vertex whose fit fails, or that the test
/// leaves with fewer than two tracks, is dropped, its tracks contribute to
/// none, and the ranges close up. On \a arena's threads, every array and the
/// fits' workspaces from \a pool. The start, \a maxIncrement and the
/// increments are double as the fitter's (PrimaryVertexFit.h).
template <DetectorLayout Det>
PrimaryVertexRefitReport fitPrimaryVertices(const Propagator& prop, const TrackingGeometry<Det>& geometry, std::span<const TrackRecord<Det>> tracks,
                                            std::span<const PrimaryVertexTrack> perigees, std::uint32_t marginPS, const MeasuredPoint& prior, double maxIncrement,
                                            BoundedVector<PrimaryVertex>& vertices, BoundedVector<std::uint32_t>& contributors, detail::TaskArena& arena,
                                            std::pmr::memory_resource& pool)
{
  using Material = std::remove_cvref_t<decltype(geometry.material())>;
  BoundedVector<VertexFitStatus> status(vertices.size(), VertexFitStatus::kOk, &pool);
  BoundedVector<std::uint32_t> released(vertices.size(), 0U, &pool);
  detail::parallelFor(arena, 0, vertices.size(), 1, [&](auto first, auto last) {
    BoundedVector<VertexTrack> fitted(&pool);
    BoundedVector<std::max_align_t> workspace(&pool);
    for (auto v = first; v < last; ++v) {
      auto& vertex = vertices[v];
      // The vertex's tracks, compacted in place as the test releases them.
      const auto members = std::span{contributors}.subspan(vertex.firstContributor, vertex.contributors);
      auto count = vertex.contributors;
      Vec3D start{static_cast<double>(vertex.position[0]), static_cast<double>(vertex.position[1]), static_cast<double>(vertex.position[2])};
      while (true) {
        fitted.clear();
        for (const auto t : members.first(count)) {
          const auto& state = tracks[t].state;
          fitted.push_back({.innermost = state, .surface = TrackingSurface(geometry.planeOf(state)), .propagator = prop});
        }
        PrimaryVertexFitter<Material> fitter(std::span<const VertexTrack>{fitted}, geometry.material(), prior);
        const auto bytes = fitter.workspace();
        workspace.resize(std::max(workspace.size(), (bytes + sizeof(std::max_align_t) - 1U) / sizeof(std::max_align_t)));
        PrimaryVertexFitResult result;
        fitter.fit(start, std::as_writable_bytes(std::span{workspace}).first(bytes), result);
        status[v] = result.status;
        if (result.status != VertexFitStatus::kOk) {
          break;
        }
        std::uint32_t kept = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
          double increment = 0.;
          if (!fitter.chi2Increment(i, increment) || !(increment > maxIncrement)) {
            members[kept++] = members[i];
          }
        }
        if (kept < count) {
          released[v] += count - kept;
          count = kept;
          start = result.vertex;
          if (count >= primary_vertex::kMinContributors) {
            continue;
          }
          break;
        }
        for (std::uint32_t k = 0; k < 3U; ++k) {
          vertex.position[k] = static_cast<Scalar>(result.vertex[k]);
        }
        for (std::uint32_t k = 0; k < vertex.covariance.size(); ++k) {
          vertex.covariance[k] = static_cast<Scalar>(result.covariance[k]);
        }
        vertex.chi2 = static_cast<Scalar>(result.chi2);
        break;
      }
      if (released[v] != 0U && count >= primary_vertex::kMinContributors) {
        vertex.timeBox = {.start = 0U, .width = std::numeric_limits<std::uint32_t>::max()};
        for (const auto t : members.first(count)) {
          vertex.timeBox += primary_vertex::effectiveTimeBox(perigees[t].time, marginPS);
        }
      }
      vertex.contributors = count;
    }
  });
  PrimaryVertexRefitReport report;
  std::uint32_t kept = 0;
  std::uint32_t next = 0;
  for (std::uint32_t v = 0; v < vertices.size(); ++v) {
    auto vertex = vertices[v];
    report.outliers += released[v];
    if (status[v] != VertexFitStatus::kOk) {
      ++report.statuses[static_cast<std::uint32_t>(status[v])];
      report.releasedTracks += vertex.contributors;
      continue;
    }
    if (vertex.contributors < primary_vertex::kMinContributors) {
      ++report.emptied;
      report.outliers += vertex.contributors;
      continue;
    }
    ++report.statuses[static_cast<std::uint32_t>(VertexFitStatus::kOk)];
    const auto first = contributors.begin() + vertex.firstContributor;
    std::copy(first, first + vertex.contributors, contributors.begin() + next);
    vertex.firstContributor = next;
    next += vertex.contributors;
    vertices[kept++] = vertex;
  }
  vertices.resize(kept);
  contributors.resize(next);
  return report;
}

/// The association of a timeframe's tracks with its primary vertices
/// (`associatePrimaryVertices`): DataSpecs.h's kPrimaryVertexAssociations and
/// kPrimaryVertexAssociationRanges.
// Its implicit move assignment moves pool vectors, which copy (and can throw)
// when the two pools differ; it is assigned only between instances on the
// same pool, where it moves.
// NOLINTNEXTLINE(bugprone-exception-escape)
struct PrimaryVertexAssociations {
  /// Vertex after vertex, each vertex's tracks in track order; then the
  /// tracks compatible with no vertex.
  BoundedVector<PrimaryVertexAssociation> entries;
  /// Vertex v's entries are [offsets[v], offsets[v + 1]), the tracks
  /// compatible with none [offsets[V], offsets[V + 1]) for V vertices.
  BoundedVector<std::uint32_t> offsets;
};

/// Every track of \a trackOffsets and \a references (rows of \a frame) that
/// is none of \a vertices' \a contributors, associated with each vertex whose
/// nominal bunch crossing (`bcPS`) its association box holds: its vertexing
/// box (`vertexingTimeBox`) with the inner TOF row's box reaching
/// `associationLateHitPS` earlier, and the early-collision margin above
/// (`effectiveTimeBox`), all of \a settings; a track without a box is
/// compatible with no vertex. No spatial test: a decay daughter lies far
/// from its collision's vertex, and every vertex on the beam line is as
/// near transversely. With \a trackTimes (the fine time; empty without),
/// each entry's time compatibility (`PrimaryVertexAssociation::timeChi2`),
/// a vertex without t0 known to its crossing within the collision times'
/// spread about \a beam's. On \a arena's threads into \a pool; the result
/// is the same on any number of threads.
template <DetectorLayout Det>
[[nodiscard]] PrimaryVertexAssociations associatePrimaryVertices(const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame, std::span<const std::uint32_t> trackOffsets,
                                                                 std::span<const TrackReferenceRecord<Det>> references, std::span<const PrimaryVertex> vertices,
                                                                 std::span<const std::uint32_t> contributors, std::span<const PrimaryVertexTrackTime> trackTimes,
                                                                 const BeamLine& beam, const PrimaryVertexSettings& settings, detail::TaskArena& arena, std::pmr::memory_resource& pool)
{
  constexpr std::uint64_t kLow = 0xFFFFFFFFU;
  const auto n = static_cast<std::uint32_t>(trackOffsets.size() - 1U);
  const auto nVertices = static_cast<std::uint32_t>(vertices.size());
  const auto marginPS = primary_vertex::earlyCollisionMarginPS(beam, settings.earlyCollisionNSigma);

  // The vertices by nominal bunch crossing, a key each: crossing, then index.
  BoundedVector<std::uint64_t> byBC(nVertices, &pool);
  for (std::uint32_t v = 0; v < nVertices; ++v) {
    byBC[v] = (std::uint64_t{vertices[v].bcPS} << 32U) | v;
  }
  std::ranges::sort(byBC);
  BoundedVector<std::uint8_t> contributes(n, 0U, &pool);
  detail::parallelFor(arena, 0U, nVertices, 16, [&](std::uint32_t first, std::uint32_t last) {
    for (auto v = first; v < last; ++v) {
      for (const auto t : contributors.subspan(vertices[v].firstContributor, vertices[v].contributors)) {
        contributes[t] = 1U;
      }
    }
  });

  // Each track's vertices: the first of them among the sorted ones and how
  // many; a non-contributor holding none takes one entry in the last range.
  BoundedVector<std::uint32_t> firstHeld(n, 0U, &pool);
  BoundedVector<std::uint32_t> held(n, 0U, &pool);
  BoundedVector<std::uint32_t> firstEntry(std::size_t{n} + 1U, 0U, &pool);
  detail::parallelFor(arena, 0U, n, 256, [&](std::uint32_t first, std::uint32_t last) {
    for (auto t = first; t < last; ++t) {
      if (contributes[t] != 0U) {
        continue;
      }
      const auto chain = references.subspan(trackOffsets[t], trackOffsets[t + 1U] - trackOffsets[t]);
      const auto box = primary_vertex::effectiveTimeBox(vertexingTimeBox<Det>(geometry, frame, chain, settings.associationLateHitPS, true), marginPS);
      std::uint32_t count = 0U;
      if (box.lower() < box.upper()) {
        const auto from = static_cast<std::uint32_t>(std::ranges::lower_bound(byBC, std::uint64_t{box.lower()} << 32U) - byBC.begin());
        while (from + count < nVertices && box.contains(static_cast<std::uint32_t>(byBC[from + count] >> 32U))) {
          ++count;
        }
        firstHeld[t] = from;
      }
      held[t] = count;
      firstEntry[t + 1U] = std::max(count, 1U);
    }
  });
  std::inclusive_scan(firstEntry.begin(), firstEntry.end(), firstEntry.begin());

  // The entries as keys, vertex (V for none) then track, sorted.
  BoundedVector<std::uint64_t> keys(firstEntry[n], &pool);
  detail::parallelFor(arena, 0U, n, 256, [&](std::uint32_t first, std::uint32_t last) {
    for (auto t = first; t < last; ++t) {
      if (contributes[t] != 0U) {
        continue;
      }
      if (held[t] == 0U) {
        keys[firstEntry[t]] = (std::uint64_t{nVertices} << 32U) | t;
        continue;
      }
      for (std::uint32_t i = 0; i < held[t]; ++i) {
        keys[firstEntry[t] + i] = ((byBC[firstHeld[t] + i] & kLow) << 32U) | t;
      }
    }
  });
  detail::parallelSortKeys(arena, std::span<std::uint64_t>{keys});

  PrimaryVertexAssociations out{.entries = BoundedVector<PrimaryVertexAssociation>(keys.size(), &pool), .offsets = BoundedVector<std::uint32_t>(std::size_t{nVertices} + 2U, &pool)};
  for (std::uint32_t v = 0; v <= nVertices + 1U; ++v) {
    out.offsets[v] = static_cast<std::uint32_t>(std::ranges::lower_bound(keys, std::uint64_t{v} << 32U) - keys.begin());
  }
  const auto spreadPS = static_cast<Scalar>(collisionTimeSigmaPS(beam));
  const auto nEntries = static_cast<std::uint32_t>(keys.size());
  detail::parallelFor(arena, 0U, nEntries, 4096, [&](std::uint32_t first, std::uint32_t last) {
    for (auto i = first; i < last; ++i) {
      const auto t = static_cast<std::uint32_t>(keys[i] & kLow);
      const auto v = static_cast<std::uint32_t>(keys[i] >> 32U);
      auto& entry = out.entries[i];
      entry.track = t;
      entry.vertices = held[t];
      if (v == nVertices || trackTimes.empty()) {
        continue;
      }
      const auto& vertex = vertices[v];
      const Scalar sigmaPS = vertex.t0Contributors != 0U ? vertex.t0SigmaPS : spreadPS;
      // In double: a time in ps from the timeframe's start, beyond a float's 24 bits.
      const double vertexPS = static_cast<double>(vertex.bcPS) + static_cast<double>(vertex.t0PS);
      for (const auto& hypothesis : trackTimes[t].hypotheses) {
        if (hypothesis.sigmaPS > 0.F) {
          const auto difference = static_cast<Scalar>(hypothesis.timePS - vertexPS);
          const auto chi2 = difference * difference / ((hypothesis.sigmaPS * hypothesis.sigmaPS) + (sigmaPS * sigmaPS));
          entry.timeChi2 = std::isnan(entry.timeChi2) ? chi2 : std::min(entry.timeChi2, chi2);
        }
      }
    }
  });
  return out;
}

/// Whether the layout's vertices take the tracks' fine times: with the
/// TOF's layers.
template <DetectorLayout Det>
inline constexpr bool kPrimaryVertexFineTime = std::same_as<Det, detectors::TRKFT3TOF>;

/// What the primary vertexing of a timeframe made (`runPrimaryVertexing`):
/// the vertices and their contributors as the vertexer publishes them, what
/// they were made from, and how long each part took.
struct PrimaryVertexingResult {
  BoundedVector<PrimaryVertexTrack> perigees;       ///< each track's, in the track order
  BoundedVector<std::uint32_t> timedTracks;         ///< with fine time: the usable tracks, whose times are formed
  BoundedVector<PrimaryVertexTrackTime> trackTimes; ///< with fine time: each track's, none for the others
  BoundedVector<PrimaryVertex> vertices;
  BoundedVector<std::uint32_t> contributors;
  PrimaryVertexAssociations association; ///< the other tracks' compatible vertices
  PrimaryVertexFitReport finding{};
  PrimaryVertexRefitReport fitting{};
  double projectionSeconds = 0.;
  double timingSeconds = 0.;
  double findingSeconds = 0.;
  double fitSeconds = 0.;
  double associationSeconds = 0.;
};

/// The primary vertices of a timeframe's tracks \a tracks (the tracker's
/// products: \a trackOffsets into \a references, rows of \a frame), as the
/// vertexer publishes them, under \a settings: their perigees about
/// \a beamLine (`projectPrimaryVertexTracks`); with fine time the usable
/// ones' times (`primaryVertexTrackTimes`, each layer's hit time resolution
/// \a resolution); the vertices found from them (`findPrimaryVertices`,
/// with \a diagnostics) and fitted anew (`fitPrimaryVertices`, the beam line
/// its prior, the contributors tested at `contributorNSigma`); the other
/// tracks associated with them (`associatePrimaryVertices`). On \a arena's
/// threads, every array from \a pool.
template <DetectorLayout Det>
[[nodiscard]] PrimaryVertexingResult runPrimaryVertexing(const Propagator& prop, const TrackingGeometry<Det>& geometry, const TimeFrame<Det>& frame,
                                                         std::span<const TrackRecord<Det>> tracks, std::span<const std::uint32_t> trackOffsets,
                                                         std::span<const TrackReferenceRecord<Det>> references, const BeamLine& beamLine, const HitTimeResolution<Det>& resolution,
                                                         const PrimaryVertexSettings& settings, detail::TaskArena& arena, std::pmr::memory_resource& pool,
                                                         const PrimaryVertexDiagnostics& diagnostics = {})
{
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); };
  auto start = Clock::now();
  PrimaryVertexingResult result{
    .perigees = projectPrimaryVertexTracks<Det>(tracks, trackOffsets, references, frame, prop, geometry, beamLine, settings.minVertexDetectorLayers, arena, pool),
    .timedTracks = BoundedVector<std::uint32_t>(&pool),
    .trackTimes = BoundedVector<PrimaryVertexTrackTime>(&pool),
    .vertices = BoundedVector<PrimaryVertex>(&pool),
    .contributors = BoundedVector<std::uint32_t>(&pool),
    .association = {.entries = BoundedVector<PrimaryVertexAssociation>(&pool), .offsets = BoundedVector<std::uint32_t>(&pool)},
  };
  result.projectionSeconds = seconds(start);
  if constexpr (kPrimaryVertexFineTime<Det>) {
    start = Clock::now();
    result.timedTracks = usablePrimaryVertexTracks(result.perigees, beamLine, settings.maxD0NSigma, pool);
    result.trackTimes = primaryVertexTrackTimes<Det>(prop, geometry, frame, tracks, trackOffsets, references, result.timedTracks, beamLine, resolution,
                                                     primary_vertex_timing::hypothesisMaxChi2(settings.timeOutlierNSigma), arena, pool);
    result.timingSeconds = seconds(start);
  }
  const PrimaryVertexFitOptions options{
    .trackTimes = result.trackTimes,
    .timeResolutionPS = kPrimaryVertexFineTime<Det> ? finestHitTimeResolution<Det>(resolution) : 0.F,
    .diagnostics = diagnostics,
  };
  start = Clock::now();
  findPrimaryVertices(result.perigees, beamLine, settings, arena, pool, result.vertices, result.contributors, options, &result.finding);
  result.findingSeconds = seconds(start);
  start = Clock::now();
  const auto maxIncrement = chiSquareQuantile(2, static_cast<double>(settings.contributorNSigma));
  result.fitting = fitPrimaryVertices<Det>(prop, geometry, tracks, result.perigees, primary_vertex::earlyCollisionMarginPS(beamLine, settings.earlyCollisionNSigma),
                                           beamLinePrior(beamLine), maxIncrement, result.vertices, result.contributors, arena, pool);
  result.fitSeconds = seconds(start);
  start = Clock::now();
  result.association = associatePrimaryVertices<Det>(geometry, frame, trackOffsets, references, result.vertices, result.contributors, result.trackTimes, beamLine, settings, arena, pool);
  result.associationSeconds = seconds(start);
  return result;
}

/// Each vertex's MC collision, each frame row's particles \a rowParticlesOf
/// (a row index to its `RowParticles`; a cluster counts for every particle
/// among its labels): each contributor's particle by the one rule
/// (TrackLabel.h's `majorityParticle` over the rows the vertexing takes,
/// `refitRow`); the collision, source and event, of most of the
/// contributors' particles, the lowest on a tie, with the fraction of the
/// contributors it holds as the label's weight; unset when no contributor
/// carries a particle. On \a arena's threads, into \a pool.
template <DetectorLayout Det, class RowParticlesOf>
[[nodiscard]] BoundedVector<o2::MCEventLabel> primaryVertexLabels(std::span<const std::uint32_t> trackOffsets, std::span<const TrackReferenceRecord<Det>> references,
                                                                  std::span<const PrimaryVertex> vertices, std::span<const std::uint32_t> contributors,
                                                                  const RowParticlesOf& rowParticlesOf, detail::TaskArena& arena, std::pmr::memory_resource& pool)
{
  using Label = o2::MCCompLabel;
  BoundedVector<o2::MCEventLabel> out(vertices.size(), &pool);
  detail::parallelFor(arena, 0, vertices.size(), 8, [&](auto first, auto last) {
    BoundedVector<RowParticles> rows(&pool);
    BoundedVector<std::uint32_t> order(&pool);
    BoundedVector<std::uint64_t> collisions(&pool);
    for (auto v = first; v < last; ++v) {
      const auto& vertex = vertices[v];
      collisions.clear();
      for (const auto t : contributors.subspan(vertex.firstContributor, vertex.contributors)) {
        rows.clear();
        for (const auto& ref : references.subspan(trackOffsets[t], trackOffsets[t + 1U] - trackOffsets[t])) {
          if (refitRow(ref)) {
            rows.push_back(rowParticlesOf(ref.row));
          }
        }
        order.resize(rows.size());
        std::iota(order.begin(), order.end(), 0U);
        if (const auto particle = majorityParticle(rows, std::span<const std::uint32_t>{order}).particle; particle != kNoTrackParticle) {
          collisions.push_back(particle >> Label::nbitsTrackID);
        }
      }
      std::ranges::sort(collisions);
      std::uint64_t best = 0;
      std::uint32_t most = 0;
      for (std::uint32_t i = 0; i < collisions.size();) {
        auto end = i;
        while (end < collisions.size() && collisions[end] == collisions[i]) {
          ++end;
        }
        if (end - i > most) {
          most = end - i;
          best = collisions[i];
        }
        i = end;
      }
      if (most > 0U) {
        out[v] = o2::MCEventLabel(static_cast<std::int32_t>(best & Label::maskEvID), static_cast<std::int32_t>((best >> Label::nbitsEvID) & Label::maskSrcID),
                                  static_cast<float>(most) / static_cast<float>(vertex.contributors));
      }
    }
  });
  return out;
}

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_PRIMARYVERTEXING_H_

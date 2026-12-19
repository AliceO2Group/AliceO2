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

/// \file PerigeePulls.h
/// \brief The perigees the primary vertexer is given against their
///        particles' true helices (`--perigee-pulls <prefix>`, with
///        `--primary-vertex-study` and the MC truth).
///
/// For every track with a perigee (`projectPrimaryVertexTracks`) whose
/// particle is a charged particle of the truth -- the study's particle, the
/// good particle of its rows off the TOF's layers (`writeTrackTruth`) --
/// the particle's helix from its MC production point and momentum, carried
/// without material to a fit's perigee plane (`crossToPlane`, the crossing
/// nearer in path), against the fit's loc0 (the d0) and loc1 (the z) there
/// with the covariance the fit states. Three fits, each on its own plane:
///
/// - `trk`: the vertexer's perigee, the tracker's pion state carried
///   (`projectPrimaryVertexTrack`; its q/p from the same carry);
/// - `pi` and `true`: the rows the vertexing takes (`refitPathRows`)
///   refitted with the link material as the vertexer's per-species refits
///   are, as a pion and as the particle's own species (`refitWithHypothesis`;
///   an electron's the Gaussian-sum fit), none for a species the tracking
///   does not list.
///
/// Written to `<prefix>.perigee-pulls.csv`, one line per such track: the
/// track (published order), its particle (word, PDG code, origin as
/// `ParticleOrigin`, charge, true pT, eta, momentum, the production point's
/// transverse distance from the beam line), the iteration that found it,
/// whether the vertexer can use it (`primary_vertex::usable`), its
/// vertexing rows -- all, on the vertex detector's layers, on the other
/// barrel layers, on the discs, on the TOF's layers -- their layer mask and
/// how many of them do not carry the particle, the tracker's kinks, the first
/// row's transverse radius, the first two rows' offsets from the true helix
/// on their sensors (loc0, loc1 [cm]) and the first and last rows' turning
/// angles along it (`turningAngles` [rad]); per fit: whether it exists,
/// the residuals (fitted less true) of d0 and z [cm], their stated sigmas
/// [cm] and correlation, the residual of q/p and its sigma [1/GeV] and the
/// fit's chi2 per degree of freedom.
///
/// With the MC hits (\a hits), the first two rows' layers and the
/// particle's crossings of their sensors: each row less its crossing's
/// middle (global x, y, z [cm]: a cluster displaced from the particle), the
/// crossing's polar angle of the momentum less the production's [rad] and its
/// momentum over the production's (a deflection or a loss before that row),
/// how many of the particle's crossings lie between the two and before the
/// first (sensors crossed without a row), the innermost layer crossed
/// before the first row with the azimuth of that crossing; and the layers on
/// which the frame holds a row carrying the particle.

#ifndef GTRK_STUDY_PERIGEEPULLS_H_
#define GTRK_STUDY_PERIGEEPULLS_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/HypothesisRefit.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Study/Alice/Hits.h"
#include "GenericTracking/Study/StateTruth.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Study/TrackingInput.h"
#include "GenericTracking/Vertexing/DecayFitMath.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"
#include "GenericTracking/Vertexing/PrimaryVertexing.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace o2::gtrk::study
{

namespace perigee_pulls
{

/// One fit's perigee against the true helix on its plane.
struct FitPull {
  bool ok = false;
  double d0 = 0.; ///< fitted less true [cm]
  double z = 0.;  ///< fitted less true [cm]
  double sigmaD0 = 0.;
  double sigmaZ = 0.;
  double rho = 0.;    ///< the stated correlation of d0 and z
  double qOverP = 0.; ///< fitted less true [1/GeV]
  double sigmaQOverP = 0.;
  double chi2PerDof = 0.;
};

/// The particle's crossing of a row's sensor (MC hits).
struct InnerCrossing {
  bool ok = false;
  std::array<double, 3> offset{}; ///< the row less the crossing's middle, global [cm]
  double dTheta = 0.;             ///< the momentum's polar angle less the production's [rad]
  double pRatio = 0.;             ///< the momentum over the production's
};

struct TrackPull {
  bool written = false;
  std::uint64_t particle = 0U;
  std::uint8_t usable = 0U;
  std::uint32_t rows = 0U;
  std::uint32_t vertexDetectorRows = 0U;
  std::uint32_t barrelRows = 0U; ///< the barrel's other layers, the TOF's aside
  std::uint32_t discRows = 0U;
  std::uint32_t tofRows = 0U;
  std::uint64_t layers = 0U;
  std::uint32_t foreignRows = 0U; ///< rows that do not carry the particle
  std::uint8_t kinks = 0U;        ///< the tracker's inward pass's
  /// The first two vertexing rows: the transverse radius [cm] of the first,
  /// and each one's loc0 and loc1 less the true helix's on its plane [cm].
  double innerRadius = 0.;
  std::array<std::array<double, 2>, 2> innerOffsets{};
  /// The first and the last vertexing row's turning angles along the true
  /// helix (`turningAngles`).
  std::array<std::array<double, 2>, 2> turns{};
  std::array<FitPull, 3> fits{}; ///< trk, pi, true
  /// With the MC hits: the first two rows' layers and the particle's
  /// crossings there (file comment).
  std::array<std::uint32_t, 2> innerLayers{};
  std::array<InnerCrossing, 2> innerCrossings{};
  std::uint32_t crossingsBetween = 0U;
  std::uint32_t crossingsBefore = 0U;
  std::int32_t layerBefore = -1; ///< the layer of the earliest crossing before the first row; -1 for none
  double phiBefore = 0.;         ///< that crossing's azimuth [rad]
  std::uint64_t ownLayers = 0U;  ///< the layers with a row of the frame carrying the particle
};

/// The true helix of a particle: its production point, direction and q/p
/// (the state's convention, q in e).
struct TrueHelix {
  std::array<double, 6> free{}; ///< x, y, z [cm], phi, theta, q/p [1/GeV]
};

/// How far along \a helix (curvature per q/pT \a fieldScale) the point
/// (\a x, \a y, \a z) lies: its turning angle from the production point on
/// the helix's transverse circle, in the direction of motion, in [0, 2 pi),
/// and the turning angle its z advance implies (negative behind the
/// production point). The two agree on the turn the point lies on.
[[nodiscard]] inline std::array<double, 2> turningAngles(const TrueHelix& helix, double fieldScale, double x, double y, double z)
{
  const auto& [x0, y0, z0, phi, theta, qOverP] = helix.free;
  const double rho = fieldScale * qOverP / std::sin(theta);
  const double cx = x0 - (std::sin(phi) / rho);
  const double cy = y0 + (std::cos(phi) / rho);
  const double ax = x0 - cx;
  const double ay = y0 - cy;
  const double bx = x - cx;
  const double by = y - cy;
  const double angle = to02PiOf(std::atan2((ax * by) - (ay * bx), (ax * bx) + (ay * by)) * (rho > 0. ? 1. : -1.));
  return {angle, std::abs(rho) * (z - z0) * std::tan(theta)};
}

/// \a helix carried to \a plane (`crossToPlane`, no material): loc0, loc1
/// and q/p there; none if it does not reach the plane.
[[nodiscard]] inline std::optional<std::array<double, 3>> trueOnPlane(const TrueHelix& helix, const TrackingSurface& plane, double fieldScale)
{
  using decay_fit_detail::FreeState;
  FreeState<0, double, double> from{};
  for (std::uint32_t c = 0; c < from.size(); ++c) {
    from[c].v = helix.free[c];
  }
  FreeState<0, double, double> to{};
  std::array<dual::Dual<0, double>, 2> local{};
  if (!decay_fit_detail::crossToPlane(from, plane, fieldScale, to, local)) {
    return std::nullopt;
  }
  return std::array<double, 3>{local[0].v, local[1].v, to[5].v};
}

/// A perigee of d0 \a d0 and z \a z [cm], their covariance \a varianceD0,
/// \a varianceZ, \a covarianceDZ, and q/p \a qOverP of variance
/// \a varianceQOverP on \a plane against \a helix there.
[[nodiscard]] inline FitPull pullOn(const TrackingSurface& plane, const TrueHelix& helix, double fieldScale, const std::array<Scalar, 6>& perigee, double chi2PerDof)
{
  const auto truth = trueOnPlane(helix, plane, fieldScale);
  if (!truth) {
    return {};
  }
  const auto [d0, z, varianceD0, varianceZ, covarianceDZ, qOverP] = perigee;
  FitPull pull{
    .ok = true,
    .d0 = static_cast<double>(d0) - (*truth)[0],
    .z = static_cast<double>(z) - (*truth)[1],
    .sigmaD0 = std::sqrt(static_cast<double>(varianceD0)),
    .sigmaZ = std::sqrt(static_cast<double>(varianceZ)),
    .qOverP = static_cast<double>(qOverP) - (*truth)[2],
    .chi2PerDof = chi2PerDof,
  };
  pull.rho = static_cast<double>(covarianceDZ) / (pull.sigmaD0 * pull.sigmaZ);
  return pull;
}

/// \a state on \a plane against \a helix, with the fit's chi2 per degree of
/// freedom \a chi2PerDof.
[[nodiscard]] inline FitPull pullOf(const BoundTrackState& state, const TrackingSurface& plane, const TrueHelix& helix, double fieldScale, double chi2PerDof)
{
  auto pull = pullOn(plane, helix, fieldScale, {state.loc0(), state.loc1(), state.variance(kLoc0), state.variance(kLoc1), state.covAt(kLoc0, kLoc1), state.qOverP()}, chi2PerDof);
  pull.sigmaQOverP = std::sqrt(static_cast<double>(state.variance(kQOverP)));
  return pull;
}

/// A fit's chi2 per degree of freedom; NaN without one.
[[nodiscard]] inline double reducedChi2(Scalar chi2, std::int32_t ndf) { return ndf > 0 ? static_cast<double>(chi2) / ndf : std::numeric_limits<double>::quiet_NaN(); }

} // namespace perigee_pulls

/// What `writePerigeePulls` did: the tracks written, the seconds of the
/// per-track carries and refits (on the arena's threads) and of the CSV.
struct PerigeePullsReport {
  std::uint32_t tracks = 0U;
  std::int32_t threads = 0;
  double loopSeconds = 0.;
  double writeSeconds = 0.;
};

/// The study (file comment) on \a tracks (published, \a offsets into
/// \a references) on \a frame through \a geometry with \a prop, about
/// \a beam: \a perigees the vertexer's (`PrimaryVertexingResult::perigees`),
/// \a trackParticles each track's particle (`writeTrackTruth`), \a maxD0NSigma
/// the vertexer's usable test's, \a hits the MC hits or none; on \a arena's
/// threads.
template <DetectorLayout Det>
PerigeePullsReport writePerigeePulls(const std::string& prefix, std::span<const TrackRecord<Det>> tracks, std::span<const std::uint32_t> offsets,
                                     std::span<const TrackReferenceRecord<Det>> references, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry,
                                     const Propagator& prop, const BeamLine& beam, std::span<const PrimaryVertexTrack> perigees, std::span<const std::uint64_t> trackParticles,
                                     const TrackingTruth& truth, Scalar maxD0NSigma, const HitIndex* hits, detail::TaskArena& arena)
{
  using namespace perigee_pulls;
  constexpr bool kTOF = requires { Det::kInnerTOFLayer; };
  const auto fieldScale = prop.fieldScale<double>();
  // The beam line as the vertexer carries to it.
  const auto beamX = static_cast<Scalar>(beam.x);
  const auto beamY = static_cast<Scalar>(beam.y);
  const auto rows = frame.measurements();
  std::vector<TrackPull> pulls(tracks.size());
  // The layers each tracked particle has rows on in the frame.
  std::unordered_map<std::uint64_t, std::uint64_t> ownLayers;
  if (hits != nullptr) {
    for (const auto particle : trackParticles) {
      ownLayers.emplace(particle, 0U);
    }
    for (std::uint32_t row = 0; row < truth.rows.size(); ++row) {
      const auto& labels = truth.rows[row];
      for (std::uint32_t k = 0; k < labels.count; ++k) {
        if (const auto found = ownLayers.find(labels.particles[k]); found != ownLayers.end()) {
          found->second |= std::uint64_t{1} << geometry.surface(rows.surface[row]).layer;
        }
      }
    }
  }
  const auto loopStart = std::chrono::steady_clock::now();
  detail::parallelFor(arena, 0, tracks.size(), 64, [&](auto first, auto last) {
    for (auto t = first; t < last; ++t) {
      const auto& perigee = perigees[t];
      const auto found = truth.particles.find(trackParticles[t]);
      if (!(perigee.varianceZ > 0.F) || found == truth.particles.end()) {
        continue;
      }
      const auto& particle = found->second;
      const double charge = particleCharge(particle.pdg);
      if (exactlyEqual(charge, 0.)) {
        continue;
      }
      const double momentum = particle.momentum();
      const TrueHelix helix{.free = {particle.vx, particle.vy, particle.vz, particle.phi, thetaOfEta(particle.eta), charge / momentum}};
      auto& pull = pulls[t];
      pull.written = true;
      pull.particle = trackParticles[t];
      pull.usable = primary_vertex::usable(perigee, beam, maxD0NSigma) ? 1U : 0U;
      pull.kinks = tracks[t].kinks;
      const auto chain = references.subspan(offsets[t], offsets[t + 1U] - offsets[t]);
      for (const auto& ref : chain) {
        if (!refitRow(ref)) {
          continue;
        }
        const auto layer = geometry.surface(rows.surface[ref.row]).layer;
        ++pull.rows;
        pull.layers |= std::uint64_t{1} << layer;
        pull.foreignRows += truth.rows[ref.row].carries(pull.particle) ? 0U : 1U;
        bool tof = false;
        if constexpr (kTOF) {
          tof = layer == Det::kInnerTOFLayer || layer == Det::kOuterTOFLayer;
        }
        if (tof) {
          ++pull.tofRows;
        } else if (layer < detectors::trkft3::kVDRadius.size()) {
          ++pull.vertexDetectorRows;
        } else if (layer < Det::barrelLayers.size()) {
          ++pull.barrelRows;
        } else {
          ++pull.discRows;
        }
      }
      // The vertexer's perigee on its own plane (`projectPrimaryVertexTrack`),
      // its q/p from the same carry.
      const auto& track = tracks[t];
      HypothesisFit<> carried{.species = Species::kPion, .innermost = track.state};
      if (carryToPerigee(prop, geometry, geometry.planeOf(track.state), carried, beamX, beamY) != PropagationStatus::kOk) {
        throw std::logic_error(std::format("track {}: the carry that made its perigee fails again", t));
      }
      const Scalar origin[3] = {beamX, beamY, 0.F};
      pull.fits[0] = pullOn(radialPlane(origin, perigee.sinPhi, perigee.cosPhi), helix, fieldScale,
                            {perigee.d0, perigee.z, perigee.varianceD, perigee.varianceZ, perigee.covarianceDZ, carried.perigee.qOverP()}, reducedChi2(track.chi2, track.ndf));
      pull.fits[0].sigmaQOverP = std::sqrt(static_cast<double>(carried.perigee.variance(kQOverP)));
      std::array<std::uint32_t, kMaxRefitRows> path{};
      const auto n = refitPathRows<Det>(frame, chain, std::span{path});
      if (n < 2U || n > path.size()) {
        continue;
      }
      const RowChain<Det> rowChain{.frame = &frame, .rows = path.data()};
      // On which turn of the production helix the first and last rows lie,
      // and how far the first two lie off it.
      pull.innerRadius = std::hypot(static_cast<double>(rows.x[path[0]]), static_cast<double>(rows.y[path[0]]));
      for (std::uint32_t k = 0; k < 2U; ++k) {
        const auto row = path[k == 0U ? 0U : n - 1U];
        pull.turns[k] = turningAngles(helix, fieldScale, static_cast<double>(rows.x[row]), static_cast<double>(rows.y[row]), static_cast<double>(rows.z[row]));
      }
      if (hits != nullptr) {
        pull.ownLayers = ownLayers.at(pull.particle);
        const double theta = thetaOfEta(particle.eta);
        std::array<const HitSegment*, 2> crossed{};
        for (std::uint32_t k = 0; k < 2U; ++k) {
          const auto row = path[k];
          const Vec3D at{static_cast<double>(rows.x[row]), static_cast<double>(rows.y[row]), static_cast<double>(rows.z[row])};
          pull.innerLayers[k] = geometry.surface(rows.surface[row]).layer;
          crossed[k] = hits->crossing(pull.particle, rows.surface[row], at);
          if (crossed[k] == nullptr) {
            continue;
          }
          const auto middle = crossed[k]->midpoint();
          const auto& [px, py, pz] = crossed[k]->momentum;
          pull.innerCrossings[k] = {.ok = true,
                                    .offset = {at[0] - middle[0], at[1] - middle[1], at[2] - middle[2]},
                                    .dTheta = std::atan2(std::hypot(px, py), pz) - theta,
                                    .pRatio = std::hypot(px, py, pz) / momentum};
        }
        if (crossed[0] != nullptr && crossed[1] != nullptr) {
          const HitSegment* earliest = nullptr;
          for (const auto* segment : hits->segments(pull.particle)) {
            pull.crossingsBetween += segment->time > crossed[0]->time && segment->time < crossed[1]->time ? 1U : 0U;
            if (segment->time < crossed[0]->time) {
              ++pull.crossingsBefore;
              earliest = earliest == nullptr || segment->time < earliest->time ? segment : earliest;
            }
          }
          if (earliest != nullptr) {
            pull.layerBefore = static_cast<std::int32_t>(geometry.surface(earliest->chip).layer);
            const auto middle = earliest->midpoint();
            pull.phiBefore = std::atan2(middle[1], middle[0]);
          }
        }
      }
      for (std::uint32_t k = 0; k < 2U; ++k) {
        const auto measurement = rowChain[static_cast<std::int32_t>(k)];
        const auto at = trueOnPlane(helix, geometry.planeOf(measurement), fieldScale);
        pull.innerOffsets[k] = at ? std::array<double, 2>{static_cast<double>(measurement.loc0) - (*at)[0], static_cast<double>(measurement.loc1) - (*at)[1]}
                                  : std::array<double, 2>{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
      }
      const auto refit = [&](Species species) {
        const auto fit = refitWithHypothesis(prop, geometry, detail::LayerMaterial{}, rowChain, static_cast<std::int32_t>(n), species, beamX, beamY);
        return fit.status == PropagationStatus::kOk ? pullOf(fit.perigee, fit.perigeePlane, helix, fieldScale, reducedChi2(fit.chi2, fit.ndf)) : FitPull{};
      };
      pull.fits[1] = refit(Species::kPion);
      const auto species = speciesOf(particle.pdg);
      if (species) {
        pull.fits[2] = *species == Species::kPion ? pull.fits[1] : refit(*species);
      }
    }
  });

  PerigeePullsReport report{.threads = arena.maxConcurrency()};
  const auto writeStart = std::chrono::steady_clock::now();
  report.loopSeconds = std::chrono::duration<double>(writeStart - loopStart).count();
  auto out = openOutput(prefix + ".perigee-pulls.csv");
  out << "track,particle,pdg,origin,charge,pt,eta,p,production_r,iteration,usable,rows,vd_rows,barrel_rows,disc_rows,tof_rows,layers,foreign_rows,kinks,inner_r,inner1_dloc0,inner1_dloc1,inner2_dloc0,inner2_dloc1,first_turn_xy,first_turn_z,last_turn_xy,last_turn_z";
  for (const char* fit : {"trk", "pi", "true"}) {
    out << std::format(",{0}_ok,{0}_d0,{0}_z,{0}_sigma_d0,{0}_sigma_z,{0}_rho,{0}_qop,{0}_sigma_qop,{0}_chi2_ndf", fit);
  }
  out << ",inner1_layer,inner2_layer";
  for (const char* row : {"hit1", "hit2"}) {
    out << std::format(",{0}_ok,{0}_dx,{0}_dy,{0}_dz,{0}_dtheta,{0}_p_ratio", row);
  }
  out << ",crossings_between,crossings_before,layer_before,phi_before,own_layers\n";
  for (std::uint32_t t = 0; t < pulls.size(); ++t) {
    const auto& pull = pulls[t];
    if (!pull.written) {
      continue;
    }
    ++report.tracks;
    const auto& particle = truth.particles.at(pull.particle);
    out << std::format("{},{},{},{},{},{:.6g},{:.6g},{:.6g},{:.6g},{},{},{},{},{},{},{},{},{},{},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g}", t, pull.particle, particle.pdg, static_cast<std::int32_t>(particle.origin), particleCharge(particle.pdg), particle.pt, particle.eta,
                       particle.momentum(), std::hypot(static_cast<double>(particle.vx - beamX), static_cast<double>(particle.vy - beamY)),
                       tracks[t].iteration, pull.usable, pull.rows, pull.vertexDetectorRows, pull.barrelRows, pull.discRows, pull.tofRows, pull.layers, pull.foreignRows, pull.kinks, pull.innerRadius, pull.innerOffsets[0][0], pull.innerOffsets[0][1], pull.innerOffsets[1][0], pull.innerOffsets[1][1], pull.turns[0][0], pull.turns[0][1], pull.turns[1][0], pull.turns[1][1]);
    for (const auto& fit : pull.fits) {
      if (fit.ok) {
        out << std::format(",1,{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g}", fit.d0, fit.z, fit.sigmaD0, fit.sigmaZ, fit.rho, fit.qOverP, fit.sigmaQOverP, fit.chi2PerDof);
      } else {
        out << ",0,,,,,,,,";
      }
    }
    if (hits != nullptr) {
      out << std::format(",{},{}", pull.innerLayers[0], pull.innerLayers[1]);
      for (const auto& crossing : pull.innerCrossings) {
        if (crossing.ok) {
          out << std::format(",1,{:.6g},{:.6g},{:.6g},{:.6g},{:.6g}", crossing.offset[0], crossing.offset[1], crossing.offset[2], crossing.dTheta, crossing.pRatio);
        } else {
          out << ",0,,,,,";
        }
      }
      out << std::format(",{},{},{},{:.6g},{}\n", pull.crossingsBetween, pull.crossingsBefore, pull.layerBefore, pull.phiBefore, pull.ownLayers);
    } else {
      out << ",,,0,,,,,,0,,,,,,,,,,\n";
    }
  }
  out.close();
  report.writeSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - writeStart).count();
  return report;
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_PERIGEEPULLS_H_

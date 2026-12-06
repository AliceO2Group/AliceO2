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

#ifndef GTRK_VERTEXING_PRIMARYVERTEX_H_
#define GTRK_VERTEXING_PRIMARYVERTEX_H_

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Tracking/BeamLine.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Digest.h"
#include "GenericTracking/Tracking/HypothesisRefit.h"
#include "GenericTracking/Vertexing/PrimaryVertexSettings.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <memory_resource>
#include <span>
#include <vector>

namespace o2::gtrk
{
namespace detail
{
class TaskArena;
} // namespace detail

/// Collision time inferred at a track's perigee for one mass hypothesis.
struct PrimaryVertexTimeHypothesis {
  double timePS = 0.;  ///< [ps from the timeframe's start]; double: beyond a float's 24 bits
  float sigmaPS = 0.F; ///< zero for an unavailable or incompatible time
  float weight = 1.F;  ///< relative likelihood of the measured TOF interval
};

struct PrimaryVertexTrackTime {
  std::array<PrimaryVertexTimeHypothesis, 3> hypotheses{}; ///< pion, kaon, proton
};

/// Track at its beam-line perigee plane. The two residuals are transverse
/// and longitudinal, in the track's plane. x and y in the fit are relative
/// to the beam line; z is global.
struct PrimaryVertexTrack {
  TimeEstPS time;
  /// The box of its silicon rows alone, without a TOF row: at least as wide
  /// as `time`. A TOF row may be another particle's hit, which pins `time`
  /// off the track's collision.
  TimeEstPS siliconTime;
  Scalar d0 = 0.F;
  Scalar z = 0.F;
  Scalar varianceD = 0.F;
  Scalar varianceZ = 0.F;
  Scalar covarianceDZ = 0.F;
  Scalar cosPhi = 0.F;
  Scalar sinPhi = 0.F;
  Scalar cotTheta = 0.F;
};

/// \a state, a pion fit's on its own measurement's plane, carried with the
/// material between to its perigee plane about the beam line
/// (`carryToPerigee`), with \a time the box the vertexing takes and
/// \a siliconTime its silicon rows' alone; empty, and unusable, if the box is
/// empty or the carry fails.
template <DetectorLayout Det>
[[nodiscard]] PrimaryVertexTrack projectPrimaryVertexTrack(const Propagator& prop, const TrackingGeometry<Det>& geometry, const BoundTrackState& state,
                                                           TimeEstPS time, TimeEstPS siliconTime, const BeamLine& beam)
{
  if (time.lower() >= time.upper()) {
    return {};
  }
  HypothesisFit<> fit{.species = Species::kPion, .innermost = state};
  if (carryToPerigee(prop, geometry, geometry.planeOf(state), fit, static_cast<Scalar>(beam.x), static_cast<Scalar>(beam.y)) != PropagationStatus::kOk) {
    return {};
  }
  const auto& perigee = fit.perigee;
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  sincosOf(perigee.theta(), sinTheta, cosTheta);
  return {
    .time = time,
    .siliconTime = siliconTime,
    .d0 = perigee.loc0(),
    .z = perigee.loc1(),
    .varianceD = perigee.variance(kLoc0),
    .varianceZ = perigee.variance(kLoc1),
    .covarianceDZ = perigee.covAt(kLoc0, kLoc1),
    .cosPhi = fit.perigeePlane.normal[0],
    .sinPhi = fit.perigeePlane.normal[1],
    .cotTheta = cosTheta / sinTheta,
  };
}

/// A primary vertex as the vertexer publishes it (DataSpecs.h's
/// kPrimaryVertices): flat, its bytes the message. Its tracks are the
/// association's entries [firstContributor, firstContributor + contributors),
/// each assigned to this vertex alone.
struct PrimaryVertex {
  Vec3F position{};                   ///< [cm]
  std::array<Scalar, 6> covariance{}; ///< xx, yx, yy, zx, zy, zz [cm^2]
  Scalar chi2 = 0.F;                  ///< the fit's, its tracks' and the beam line's
  std::uint32_t firstContributor = 0;
  std::uint32_t contributors = 0;
  /// The intersection of its tracks' boxes, each with room above for an
  /// early collision [ps from the timeframe's start]. It holds the nominal
  /// bunch crossing, `bcPS`, and may hold others.
  TimeEstPS timeBox;
  std::uint32_t bcPS = 0;           ///< the nominal bunch crossing's time [ps from the timeframe's start]
  Scalar t0PS = 0.F;                ///< the collision's time from its tracks' TOF times, from `bcPS` [ps]
  Scalar t0SigmaPS = 0.F;           ///< [ps]
  std::uint32_t t0Contributors = 0; ///< the TOF times the t0 rests on; 0: no t0 (no TOF, or fewer than two times), t0PS and t0SigmaPS 0

  /// Every field, one value at a time (Digest.h's records).
  template <typename Visit>
  void visit(const Visit& visit) const
  {
    for (const auto coordinate : position) {
      visit(coordinate);
    }
    for (const auto term : covariance) {
      visit(term);
    }
    visit(chi2);
    visit(firstContributor);
    visit(contributors);
    visit(timeBox.start);
    visit(timeBox.width);
    visit(bcPS);
    visit(t0PS);
    visit(t0SigmaPS);
    visit(t0Contributors);
  }
};

/// A track that contributes to no vertex, associated with one whose nominal
/// bunch crossing its time box holds (`associatePrimaryVertices`,
/// PrimaryVertexing.h): flat, its bytes the message. A contributor is its
/// vertex's alone and has no entry.
struct PrimaryVertexAssociation {
  std::uint32_t track = 0;
  /// How many vertices the track is associated with: more than one, the
  /// association is ambiguous; 0 for a track compatible with none.
  std::uint32_t vertices = 0;
  /// The track's time at its perigee against the vertex's (its nominal bunch
  /// crossing and t0; without a t0, the collision times' spread about the
  /// crossing), the smallest chi2 of the mass hypotheses: a compatibility
  /// the consumers may weigh, never a cut. Not a number for a track without
  /// a time (no TOF row, or one the vertexing does not time).
  Scalar timeChi2 = std::numeric_limits<Scalar>::quiet_NaN();
};

/// The association's digest (`associatePrimaryVertices`, PrimaryVertexing.h):
/// every entry, every field, and the ranges.
[[nodiscard]] inline std::uint64_t associationDigest(std::span<const PrimaryVertexAssociation> entries, std::span<const std::uint32_t> offsets)
{
  Digest digest;
  digest.add(entries.size());
  for (const auto& entry : entries) {
    digest.add(entry.track);
    digest.add(entry.vertices);
    digest.add(entry.timeChi2);
  }
  digest.column(offsets.data(), offsets.size());
  return digest.result();
}

/// What happened to one candidate, for the diagnostics: its seed, its first
/// fit, why it was dropped, and the output vertex it became. A child with
/// a parent has no independent spatial seed or first fit.
struct PrimaryVertexCandidateRecord {
  Scalar seedZ = 0.F;                                                     ///< [cm]
  std::uint32_t seedBC = 0;                                               ///< nominal BC from the timeframe start
  std::uint32_t seedTracks = 0;                                           ///< tracks voting in the seed's z bin and BC interval
  double seedWeight = 0.;                                                 ///< their summed 1/variance [1/cm^2], the seeder's double sum
  double plateau = 0.;                                                    ///< the larger weight it shares with a time neighbour [1/cm^2], the seeder's double sum
  std::uint32_t round = 0;                                                ///< the peeling round that seeded it
  Scalar firstZ = 0.F;                                                    ///< after the first fit [cm]
  Scalar firstVarianceZ = 0.F;                                            ///< [cm^2]
  std::uint32_t firstContributors = 0;                                    ///< 0 when the fit failed or was captured
  std::uint32_t firstSeedTracks = 0;                                      ///< the seed's tracks among the first fit's contributors
  std::uint32_t firstBC = 0;                                              ///< the BC its first fit's tracks support best
  std::uint32_t suppressedBy = std::numeric_limits<std::uint32_t>::max(); ///< the kept candidate it duplicated
  std::uint32_t parent = std::numeric_limits<std::uint32_t>::max();       ///< the candidate a time split came from
  std::uint32_t finalContributors = 0;
  std::uint32_t output = std::numeric_limits<std::uint32_t>::max(); ///< output vertex, or none
};

/// A candidate as the finder held it at one point of its work: what its
/// spatial chi2 (`primary_vertex::spatialChi2`) and its time tests read.
struct PrimaryVertexCandidateState {
  Scalar seedZ = 0.F;       ///< the z its fits are expressed about [cm]
  std::uint32_t seedPS = 0; ///< the nominal BC its tracks' boxes must hold [ps from the timeframe's start]
  Vec3F point{};            ///< the fit's point: x and y from the beam line, z from `seedZ` [cm]
  TimeEstPS box;            ///< the intersection of its contributors' boxes
  Scalar varianceZ = 0.F;   ///< [cm^2]
  Scalar weight = 0.F;      ///< its contributors' summed Tukey weights
  std::uint32_t contributors = 0;
};

/// A candidate's course through the finder, beside its
/// `PrimaryVertexCandidateRecord`.
struct PrimaryVertexCandidateAnatomy {
  /// After its first fit (and its move to the bunch crossing its tracks
  /// support best), as the duplicate tests, the claims and the assignment
  /// saw it; a time split's second side has none.
  PrimaryVertexCandidateState formed;
  PrimaryVertexCandidateState last; ///< at the finder's end
  /// Its place in the order of the duplicate tests' decisions;
  /// none when it was never tested (no first fit, or a time split's side).
  std::uint32_t decision = std::numeric_limits<std::uint32_t>::max();
  Scalar reach = 0.F; ///< the z distance within which its tests looked for kept candidates [cm]
  /// A time split's side: the time its tracks were split about [ps from the
  /// timeframe's start; double: beyond a float's 24 bits]; NaN otherwise.
  double timeSeedPS = std::numeric_limits<double>::quiet_NaN();
};

/// One duplicate test of a candidate against a kept one, with what each of
/// its tests saw. The candidate is a duplicate at a bunch crossing both boxes
/// hold when its z is compatible, when the kept one is an earlier round's
/// whose BC its box holds within the fit window (debris), or when the kept one
/// also accepts the share `duplicateSharedFraction` of its contributors; the
/// later tests run only when the earlier fail.
struct PrimaryVertexDuplicateTest {
  std::uint32_t round = 0;
  std::uint32_t candidate = 0;
  std::uint32_t kept = 0;
  std::uint32_t firstCommonBC = 0; ///< the first BC both boxes hold
  std::uint32_t endCommonBC = 0;   ///< past the last; at most `firstCommonBC` without a common BC
  Scalar dz = 0.F;                 ///< the candidate's z less the kept one's [cm]
  Scalar positionLimit = 0.F;      ///< `duplicateNSigma` of their combined z error [cm]
  bool earlierRound = false;       ///< the kept one is an earlier round's
  bool boxHoldsSeed = false;       ///< the candidate's box holds the kept one's BC
  bool sharedTested = false;       ///< the shared-support test ran
  std::uint32_t shared = 0;        ///< the contributors both accept, counted up to `required`
  std::uint32_t required = 0;
  bool duplicate = false;
};

/// A track's course through the finder: candidate indices, or none.
struct PrimaryVertexTrackAnatomy {
  std::uint32_t claimRound = std::numeric_limits<std::uint32_t>::max(); ///< the round whose kept candidates took it from the seeding's pool
  std::uint32_t claimedBy = std::numeric_limits<std::uint32_t>::max();  ///< the first of them, in z order, to accept it
  std::uint32_t assigned = std::numeric_limits<std::uint32_t>::max();   ///< its owner after the assignment
  std::uint32_t split = std::numeric_limits<std::uint32_t>::max();      ///< after the fine-time splits
  std::uint32_t reassigned = std::numeric_limits<std::uint32_t>::max(); ///< after the reassignment with time
  std::uint32_t output = std::numeric_limits<std::uint32_t>::max();     ///< the output vertex it contributes to
};

/// The finder's course, for the studies (the bench's `--pv-anatomy`):
/// candidates by index (as `PrimaryVertexCandidateRecord`), every duplicate
/// test against a kept candidate at a common bunch crossing in the order run
/// (one without decides nothing and sees only the two candidates' formed
/// states), each candidate's first-fit contributors (in z order), each input
/// track's course.
struct PrimaryVertexAnatomy {
  Scalar tukeyChi2 = 0.F; ///< the cutoff a track's spatial chi2 must stay below to count for a candidate
  std::vector<PrimaryVertexCandidateAnatomy> candidates;
  std::vector<PrimaryVertexDuplicateTest> tests;
  std::vector<std::vector<std::uint32_t>> formation;
  std::vector<PrimaryVertexTrackAnatomy> tracks;
};

/// What the finder reports of its work beside its vertices, each when set:
/// the studies' (the bench's primary vertex study), none in production.
struct PrimaryVertexDiagnostics {
  std::ostream* seedDensity = nullptr;                                   ///< CSV of the occupied z and BC intervals and selected seeds
  std::ostream* fineSeedDensity = nullptr;                               ///< CSV of the fine-time anchor samples and accepted peaks
  std::vector<PrimaryVertexCandidateRecord>* candidateRecords = nullptr; ///< by candidate index
  PrimaryVertexAnatomy* anatomy = nullptr;                               ///< the finder's course; candidateRecords must be set with it
};

/// The finder's optional inputs and diagnostics.
struct PrimaryVertexFitOptions {
  std::span<const PrimaryVertexTrackTime> trackTimes; ///< when supplied, in the input track order
  Scalar timeResolutionPS = 0.F;                      ///< a TOF hit's time resolution [ps]; positive with trackTimes
  PrimaryVertexDiagnostics diagnostics{};
};

struct PrimaryVertexFitReport {
  double seedSeconds = 0.;   ///< sweep and peaks
  double fitSeconds = 0.;    ///< first fits and duplicate suppression
  double assignSeconds = 0.; ///< ownership and final fits
  double timeSeconds = 0.;   ///< fine-time splits, vertex times and reassignment
  std::uint32_t seeds = 0;
  std::uint32_t rounds = 0; ///< seeding rounds run
  std::uint32_t candidates = 0;
  std::uint32_t timeSplits = 0;
  std::uint32_t timeReassignments = 0;
};

namespace primary_vertex
{

/// Two tracks make a vertex.
inline constexpr std::uint32_t kMinContributors = 2;

/// An early collision can put its hits in a readout frame ending at its
/// nominal BC: how far, \a nSigma of the collision times' spread
/// (`collisionTimeSigmaPS`, `PrimaryVertexSettings::earlyCollisionNSigma`).
[[nodiscard]] inline std::uint32_t earlyCollisionMarginPS(const BeamLine& beam, Scalar nSigma)
{
  return static_cast<std::uint32_t>(std::ceil(nSigma * static_cast<Scalar>(collisionTimeSigmaPS(beam))));
}

[[nodiscard]] inline TimeEstPS effectiveTimeBox(TimeEstPS box, std::uint32_t marginPS)
{
  if (box.lower() < box.upper()) {
    box.width += std::min(marginPS, std::numeric_limits<std::uint32_t>::max() - box.upper());
  }
  return box;
}

/// The finder's spatial chi2 of \a track to a candidate's point \a point (x
/// and y from the beam line, z from \a seedZ), PVertexer's straight-line
/// model with the track's two residuals: what its fits weigh and its
/// acceptance cuts, for the studies.
[[nodiscard]] Scalar spatialChi2(const PrimaryVertexTrack& track, Scalar seedZ, const Vec3F& point);

/// Whether the track can take part: a time box, finite errors, and a
/// perigee within \a maxD0NSigma of the beam line
/// (`PrimaryVertexSettings::maxD0NSigma`).
[[nodiscard]] inline bool usable(const PrimaryVertexTrack& track, const BeamLine& beam, Scalar maxD0NSigma)
{
  if (track.time.lower() >= track.time.upper() || !isFiniteOf(track.z) || !isFiniteOf(track.cotTheta) ||
      !(track.varianceD > 0.F) || !(track.varianceZ > 0.F) || !(track.varianceD * track.varianceZ > track.covarianceDZ * track.covarianceDZ)) {
    return false;
  }
  const auto sx = static_cast<Scalar>(beam.sigmaX) * track.sinPhi;
  const auto sy = static_cast<Scalar>(beam.sigmaY) * track.cosPhi;
  const auto variance = track.varianceD + sx * sx + sy * sy;
  return isFiniteOf(variance) && isFiniteOf(track.varianceZ) && track.d0 * track.d0 < maxD0NSigma * maxD0NSigma * variance;
}

} // namespace primary_vertex

/// Host driver: the primary vertices of \a input under \a settings, on
/// \a arena's threads, every working array from \a pool. \a vertices get them ordered by time
/// box and z, with the position, covariance and chi2 of the finder's own fit
/// (PVertexer's straight-line model, Tukey-weighted, \a beamLine's x and y
/// its prior), and with track times their t0; \a contributors their tracks
/// (indices into \a input), vertex after vertex (`PrimaryVertex::
/// firstContributor`), ascending within each. A track contributes to one
/// vertex at most; a track that contributes to none is in no range.
void findPrimaryVertices(std::span<const PrimaryVertexTrack> input, const BeamLine& beamLine, const PrimaryVertexSettings& settings, detail::TaskArena& arena, std::pmr::memory_resource& pool,
                         BoundedVector<PrimaryVertex>& vertices, BoundedVector<std::uint32_t>& contributors,
                         const PrimaryVertexFitOptions& options = {}, PrimaryVertexFitReport* report = nullptr);

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_PRIMARYVERTEX_H_

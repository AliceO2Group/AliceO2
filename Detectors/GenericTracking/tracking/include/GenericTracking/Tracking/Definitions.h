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

/// \file Definitions.h
/// \brief Scalars, parameter indices and packed-covariance indexing for the
///        track model, the tracking's statuses and kinds, and the dispatch
///        and sort helpers the stages share.
///
/// Nothing here may depend on ROOT or on anything a device compiler cannot
/// see.
///
/// The enums the tracking's algorithms share. A status is compared where it
/// is read, never wrapped in a predicate. Enums of one piece of machinery stay
/// with it.

#ifndef GTRK_TRACKING_DEFINITIONS_H_
#define GTRK_TRACKING_DEFINITIONS_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Base/DenseSolve.h"

#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace o2::gtrk
{

/// The scalar used for the track parameters, covariance and their arithmetic.
/// Time is not a track parameter: a measurement's and a track's time is a
/// box in integer picoseconds (`TimeEstPS`).
using Scalar = float;

/// The scalar used where the geometry's dynamic range must survive: surface
/// intersection and the path-length solve, which run at |z| up to 300 cm and
/// have to land inside a 1 um budget.  Results narrow to Scalar on return, so
/// this type never appears in a stored record.
using ExactScalar = double;

/// An index slot that holds none: no partner, row or piece chosen.
inline constexpr std::uint32_t kNoIndex = 0xFFFFFFFFU;

/// The upper end of a measurement's slope interval without a shape
/// (`MeasurementT::slopeHigh`): the largest float, the sentinel for an
/// interval without an upper limit.
inline constexpr Scalar kSlopeUnbounded = FLT_MAX;

/// Indices into the bound parameter vector.
///
///   loc0, loc1  sensor-local coordinates on the reference plane   [cm]
///   phi, theta  global momentum direction                         [rad]
///   qOverP      signed charge over momentum                       [(GeV/c)^-1]
///
/// The order is part of the record layout and of every Jacobian written
/// against it; changing it is not a refactor.
enum BoundIndex : std::uint8_t { kLoc0 = 0,
                                 kLoc1 = 1,
                                 kPhi = 2,
                                 kTheta = 3,
                                 kQOverP = 4,
                                 kNBoundParams = 5 };

/// A symmetric 5x5 needs 15 numbers, not 25 (packed by `covIndex`).
inline constexpr std::uint32_t kBoundCovSize = covSize(kNBoundParams);

/// The strict upper triangle of a 5x5, the U of a U D U^T factorisation.
inline constexpr std::uint32_t kBoundUpperSize = kBoundCovSize - kNBoundParams;

/// Index of the variance of parameter \a i.
GPUhdi() GPUAlwaysInline() constexpr std::uint32_t varIndex(std::uint32_t i) { return covIndex(i, i); }

// Propagation and fits.

/// What propagation did, in place of an exception, which device code cannot
/// throw.  A caller has to look at this: several of these are ordinary
/// physics, not faults.
enum class PropagationStatus : std::uint8_t {
  kOk = 0,
  /// The trajectory never reaches the target plane.  A track whose transverse
  /// circle closes inside the target radius is the common case, and it is a
  /// fact about the track rather than an error.
  kNoIntersection,
  /// The plane is only reachable against the requested direction of travel.
  kWrongDirection,
  /// The intersection lies outside the sensor's active area.  Reported, not
  /// enforced -- a fit may want the point anyway, a search will not.
  kOutOfBounds,
  /// The track grazes the plane: |normal . direction| is below threshold, so
  /// the bound representation is singular and the covariance would be
  /// meaningless.  Real at large |eta| on the outer barrel.
  kGrazing,
  /// A non-finite parameter arrived or was produced.
  kNotFinite,
  /// The crossing lies more than half a turn of the helix along the track: a
  /// looper coming round again, not the next layer of the same arc.
  kTooManyTurns,
  /// The mass hypothesis's energy loss stopped the particle in the step's
  /// material, or left it below 10 MeV (`energyLoss`).
  kStopped,
  /// The link material holds no step between the two planes' layers
  /// (LinkMaterial::step): no link, nor a run of links over the barrel
  /// layers the step crossed.
  kNoMaterial
};

/// Which way along the trajectory the target is expected to lie.
enum class PropagationDirection : std::int8_t {
  kForward = 1,   ///< along the momentum
  kBackward = -1, ///< against it, as the inward refit needs
  kEither = 0     ///< whichever crossing is nearer, ahead or behind, as the decay fit's
};

/// Where a failed fit stopped: the outward filter or the inward one.
enum class FitPass : std::uint8_t { kNone = 0,
                                    kOutward,
                                    kInward };

/// The road fit's outcome (KFTrackFitter.h, `fitOutward`): accepted, refused by
/// its cuts, or a propagation failed on the way.
enum class RoadFitStatus : std::uint8_t { kAccepted = 0,
                                          kRejected,
                                          kPropagationFailed };

// The stages.

/// Free; shared, taken by tracks only at positions among their `k` innermost;
/// exclusive, taken at any other. Written by the selection alone, between
/// iterations; read by the next iteration's tracklet stage, which skips the
/// exclusive rows.
enum UsedState : std::uint8_t { kFree = 0U,
                                kShared = 1U,
                                kExclusive = 2U };

/// Where an iteration's seeding vertices come from.
enum class VertexSource : std::uint8_t {
  kBeamLine,        ///< one seed, the beam spot, compatible with every time
  kSeedingVertices, ///< the timeframe's seeding vertices, sorted by time
  /// No origin: straight legs from anywhere, a cosmic muon's (barrel links
  /// only). Its pairs keep the no-turn condition alone (`noTurnBetween`), its
  /// windows the reach of any straight leg (`originlessPairWindow`).
  kNone,
};

/// How a pair's second-coordinate window follows from a seed.
enum class PairKind : std::uint8_t {
  kBarrel,       ///< barrel -> barrel: linear in the seed's z
  kDisc,         ///< disc -> disc: linear in the seed's r
  kBarrelToDisc, ///< evaluated per seed, see `crossingPairWindow`
  kDiscToBarrel  ///< evaluated per seed, see `crossingPairWindow`
};

/// What a step did with a row it visited, in the order its tests run: held
/// by a track, outside the step's window, crossing another layer
/// (LinkHoles.h), no usable update, above the chi2 gate, or passing; last, as
/// the value added after the others: in an iteration testing the cluster
/// shapes, its cluster's slope interval refusing the updated direction, a test
/// made after the update and before the gate (`slopeAdmits`, Measurement.h); in an iteration
/// weighing the rows' rate (`rowRate`), a row passing the gate that is less
/// likely the track's than a chance row of its layer (`follow::unlikelyRow`).
enum class StepOutcome : std::uint8_t { kUsed,
                                        kOutsideWindow,
                                        kHole,
                                        kNoUpdate,
                                        kChi2,
                                        kPasses,
                                        kShape,
                                        kRate };

/// Why a direction of a follow ended: no layer to search from where it
/// stands; a sensor crossed without a row past the iteration's holes; every
/// layer searched without a row within the holes (crossed in gaps, or not
/// reached); or the track as long as a chain can be.
enum class FollowEnd : std::uint8_t { kNoTarget,
                                      kHoles,
                                      kNoRow,
                                      kCapacity };

/// What a reference of a committed track (TrackStore.h) is to the track, as
/// bits of a byte: a row it holds as its layer's, a second row on the same
/// layer from an overlapping sensor, a measurement its fit rejected, an
/// inactive layer's row matched to it after the tracking, outside its fit
/// (InactiveMatch.h), a row of a later piece of its looper absorbed into it,
/// outside its fit (LooperTag.h). A reference may be more than one (a partner
/// the fit rejected).
enum class ReferenceRole : std::uint8_t { kLayerRow = 1U << 0U,
                                          kOverlapPartner = 1U << 1U,
                                          kOutlier = 1U << 2U,
                                          kMatch = 1U << 3U,
                                          kLooperLeg = 1U << 4U };

/// What the map makes of one triplet, and why it is not a candidate.
enum class SeedingVertexCandidateStatus : std::uint8_t { kAccepted,
                                                         kChi2RZ,
                                                         kDca,
                                                         kDegenerate };

/// How a decay vertex fit takes its daughters.
enum class DecayFitVariant : std::uint8_t {
  kFull,        ///< carried with their material to the plane about every iteration's vertex
  kGaussianSum, ///< kFull, then its electrons' mixtures kept: a fit per combination of their components, the posterior mixture collapsed
  kCount
};

/// A committed track's flags from the steps after the tracking, a bit each:
/// what a later step reads to take or skip it.
enum class TrackFlag : std::uint8_t {
  kPrimaryVertexContributor = 1U << 0U ///< the track entered its primary vertex's fit: a decay finder skips it
};

/// Why a vertex fit (a decay's, a primary vertex's) stopped.
enum class VertexFitStatus : std::uint8_t {
  kOk,
  kNoStart,     ///< no start given (a decay's: the first two daughters' helices give none)
  kCarryFailed, ///< a track could not be carried to its plane
  kNoCrossing,  ///< the prediction's helix does not reach a plane
  kSingular,    ///< the normal matrix or a measurement's covariance is not positive definite
  kNotConverged,
  kStopped,      ///< a track's trajectory stops in the material (the loss has no solution)
  kTooLarge,     ///< more vertices, tracks or rows of a tracked particle than the fit holds
  kInvalidInput, ///< a topology, resonance or tracked particle that refers outside the decay, or inputs a fit cannot take
  kNoMaterial,   ///< the link material holds no segment of a track's (LinkMaterial::segment)
  kRefitFailed,  ///< a track's refit under its species failed (DaughterTable.h)
  kCount
};

/// Whether the secondary vertexing fits a candidate (SecondaryVertexing.h),
/// or the first of its cuts before the fit it fails.
enum class SecondaryVertexCut : std::uint8_t {
  kPassed = 0,
  kNoStart, ///< the legs give no start (a leg's refit failed, or no closest approach)
  kGapZ,    ///< the legs' z gap across them
  kQT,      ///< Armenteros qT above the decay's bound
  kBehind,  ///< the start lies behind every shared group's point along the momentum (`startFlight`)
  kMass,    ///< the mass at the start outside the hypothesis's window
  kCount
};

/// Whether a cascade takes a converged pair candidate as its composite
/// (SecondaryVertexing.h's `compositeCut`), or the first of its cuts it fails.
enum class CompositeCut : std::uint8_t {
  kTaken = 0,
  kMass,  ///< its mass outside its channel's window
  kAhead, ///< its vertex lies past a leg's first measurement
  kCount
};

/// `body(std::bool_constant<b>{}...)` for the run-time flags: an
/// iteration's choices, each a compile-time variant of a stage, dispatched
/// once per combination; the host's and a device's one switch.
template <typename Body>
decltype(auto) withBools(const Body& body)
{
  return body();
}
template <typename Body, typename... Rest>
decltype(auto) withBools(const Body& body, bool first, Rest... rest)
{
  if (first) {
    return withBools([&](auto... fixed) { return body(std::true_type{}, fixed...); }, rest...);
  }
  return withBools([&](auto... fixed) { return body(std::false_type{}, fixed...); }, rest...);
}

/// `body(std::integral_constant<DecayFitVariant, variant>{})` for the
/// run-time \a variant.
template <typename Body>
decltype(auto) withDecayFitVariant(DecayFitVariant variant, const Body& body)
{
  if (variant == DecayFitVariant::kGaussianSum) {
    return body(std::integral_constant<DecayFitVariant, DecayFitVariant::kGaussianSum>{});
  }
  return body(std::integral_constant<DecayFitVariant, DecayFitVariant::kFull>{});
}

/// \a count values sorted in place by \a less, stable: an insertion sort,
/// for the few entries one thread holds. Stable, and the same order on host
/// and device; O2's `sort` is neither.
template <typename T, typename Less>
GPUhdi() GPUAlwaysInline() void insertionSort(T* values, std::uint32_t count, const Less& less)
{
  for (std::uint32_t i = 1; i < count; ++i) {
    const T value = values[i];
    std::uint32_t slot = i;
    while (slot > 0U && less(value, values[slot - 1U])) {
      values[slot] = values[slot - 1U];
      --slot;
    }
    values[slot] = value;
  }
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_DEFINITIONS_H_

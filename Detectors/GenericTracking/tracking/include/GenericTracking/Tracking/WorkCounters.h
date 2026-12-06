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

/// \file WorkCounters.h
/// \brief Counts of the work inside the stages' per-element loops.
///
/// The candidates a stage looks at, what each cut
/// rejects, the fits it reaches and the time they take.
/// A count touches a hot loop, so only a build with `GTRK_WORK_COUNTERS`
/// counts (O2's CMake option of that name, which defines it for every unit
/// that links the tracking), and only on the host: elsewhere `countWork` and
/// `WorkTimer` are empty. Each thread counts into its own block; `workCounts` sums them, and
/// is read between parallel loops, whose join orders the counts before it.
/// Nothing here reads or writes what the tracking computes.

#ifndef GTRK_TRACKING_WORKCOUNTERS_H_
#define GTRK_TRACKING_WORKCOUNTERS_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Tracking/Definitions.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(GTRK_WORK_COUNTERS) && !defined(__CUDACC__) && !defined(__HIPCC__)
#include <chrono>
#include <cmath>
#endif

namespace o2::gtrk
{

/// Every count, in report order.
enum class WorkCounter : std::uint8_t {
  kTripletFirsts,         ///< first tracklets visited
  kTripletNoMiddle,       ///< of them, whose middle is not a source of the slice
  kTripletWindow,         ///< second tracklets inside the dip-angle window
  kTripletTime,           ///< of them, rejected by the time cut
  kTripletCurvature,      ///< rejected by the curvature cut
  kTripletFits,           ///< reaching the fit
  kTripletFitFailed,      ///< the fit failed
  kTripletChi2,           ///< rejected by the fit's chi2
  kTripletOwnMomentum,    ///< rejected by the fit's chi2 with the scattering at the triplet's own momentum
  kTripletKinked,         ///< kept only with the kink allowance (counted in the rejections above as well, once each)
  kTripletFitNS,          ///< time inside the fit
  kTripletPathRefused,    ///< second tracklets refused by the path's length before any cut
  kTripletRetries,        ///< second tries with the kink allowance (after a nominal refusal)
  kTripletRetryCurvature, ///< of them, refused by the curvature test
  kTripletOwnRefits,      ///< refits at the triplet's own momentum (stiffer than pT_min)
  kNeighbourTriplets,     ///< triplets visited
  kNeighbourCandidates,   ///< triplets ending on their first tracklet
  kNeighbourBothKinked,   ///< of them, both triplets kinked: never neighbours
  kNeighbourCurvature,    ///< rejected by the curvature agreement
  kNeighbourTime,         ///< rejected by the time cut
  kNeighbourFits,         ///< reaching the fit
  kNeighbourFitFailed,    ///< the fit failed
  kNeighbourChi2,         ///< rejected by the fit's chi2
  kNeighbourFitNS,        ///< time inside the fit
  kRoadTime,              ///< rejected before the fit: their boxes share no time
  kRoadFits,              ///< roads fitted
  kRoadStepsPossible,     ///< the filter steps their complete outward passes would take
  kRoadSteps,             ///< the steps taken, the chi2 cut stopping a pass early
  kRoadChi2,              ///< rejected by the chi2 cut, early or at the end
  kRoadPropagation,       ///< the propagation failed
  kRoadFloor,             ///< below the pT floor for their cluster count
  kRoadBeam,              ///< refused by the beam line
  kRoadSize,              ///< refused once the rows' cluster spans join the chi2 (roadSize)
  kRoadAccepted,          ///< selection records emitted
  kRoadTrimFits,          ///< roads fitted again without their innermost clusters (innerTrim)
  kRoadTrimAccepted,      ///< of the roads, the ones a fit without their innermost clusters took
  kTrackletSources,       ///< sources visited that no earlier track holds exclusively
  kTrackletQueries,       ///< their out-links whose window they reach: one grid query each
  kTrackletUsed,          ///< candidates an earlier track holds exclusively
  kTrackletAccepted,      ///< tracklets emitted
  kPairTests,             ///< candidates reaching the pair cut's transverse test
  kPairTransverse,        ///< of them, passing it
  kGridQueries,           ///< the tracklet stage's grid queries (the follow's are kFollowGridQueries)
  kGridBlocks,            ///< time blocks they span
  kGridRanges,            ///< row ranges they read, each a run of consecutive cells
  kGridCells,             ///< cells those runs cover
  kGridSearchedCells,     ///< of them, in runs dense enough for the per-cell binary searches
  kGridRows,              ///< rows in the runs
  kGridInBound,           ///< of them, inside the query's time bound
  kGridVisits,            ///< of those, passing the exact time cut: handed to the caller
  kPropagations,          ///< plane crossings solved (the fits' and the follow's)
  kPropagationsGrazing,   ///< of them, at |n . d| <= 0.1: the ones a float solve would not serve
  kSortSegments,          ///< tracklet sort: sources with two tracklets or more
  kSortSegmentsOver8,     ///< of them, with more than 8
  kSortSegmentsOver32,    ///< with more than 32
  kSortSegmentsOver128,   ///< with more than 128
  kSortSegmentsOver512,   ///< with more than 512
  kSortTracklets,         ///< the tracklets of the sources counted in kSortSegments
  kSortTrackletsOver32,   ///< of them, in sources with more than 32
  kPairLongitudinal,      ///< pair tests passing the longitudinal (second-coordinate) test, after the transverse one
  // The grid's counts of the follow's queries, in kGridQueries..kGridVisits's
  // order: the grid counts there while a FollowGridScope is open.
  kFollowGridQueries,
  kFollowGridBlocks,
  kFollowGridRanges,
  kFollowGridCells,
  kFollowGridSearchedCells,
  kFollowGridRows,
  kFollowGridInBound,
  kFollowGridVisits,
  kTrackletHoles,       ///< candidates whose segment crosses another layer's envelope, in an iteration taking no skips
  kTrackletHoleQueries, ///< queries not made: every pair of the source on the link would cross one
  kPairBetweenBound,    ///< candidates the transverse test refuses at the link's bound on the kink between the layers, before their own
  // The follow: its searches, its passes, and the
  // passes of the earlier iterations' follow apart.
  kFollowUpdates,              ///< its candidates reaching the update's chi2: free and in the step's window
  kFollowProposed,             ///< rows the follow proposes, before the bidding
  kFollowOutbid,               ///< of them, cut by the bidding: on or after a row another track won
  kFollowRefitRejected,        ///< of the rest, dropped with their track's failed refit
  kFollowLookaheads,           ///< steps more than one row passed that ranked them by their confirmation
  kFollowHoleTests,            ///< layers without a passing row tested for the track crossing a sensor
  kFollowHoles,                ///< of them, holes: a sensor crossed within its bounds
  kFollowUnconfirmed,          ///< last rows dropped, no row confirming them where a sensor was crossed
  kFollowDensityKept,          ///< of the unconfirmed last rows, kept on their density (followKeepDensity)
  kFollowEndRefused,           ///< inward last rows refused at the layout's end on sqrt|V| (followEndMaxSqrtDet)
  kFollowTrimFits,             ///< refits of a track without its last outward row (`follow::TrimAmbiguous`), one per row tested
  kFollowTrimmed,              ///< of them, the rows trimmed: ambiguous or unlikely, the track kept the cuts
  kFollowTrimUnlikely,         ///< of the trimmed, less likely the track's than a chance row of its layer
  kFollowTrimOutsideGate,      ///< of the trimmed, outside the gate from the rest of the track
  kFollowTrimUpdates,          ///< the updates of the rows that pass the trimmed row's gate
  kFollowEarlierProposed,      ///< rows the earlier iterations' follow proposes (`followEarlier`)
  kFollowEarlierOutbid,        ///< of them, cut by the bidding
  kFollowEarlierRefitRejected, ///< of the rest, dropped with their track's failed refit
  kTrackletInWindow,           ///< candidates inside their query's own phi and second-coordinate window
  kTrackletAcceptedOutside,    ///< tracklets emitted whose target lies outside that window
  kPairBetweenBoundIn,         ///< of kPairBetweenBound, candidates inside the window
  kPairTestsIn,                ///< of kPairTests, inside the window
  kPairLongitudinalTestsIn,    ///< candidates reaching the longitudinal test (kPairTransverse) that are inside the window
  kTrackletShape,              ///< candidates whose line crosses a measurement outside its slope interval (shapeTest)
  kTripletShape,               ///< thirds whose triplet's line crosses a measurement outside its slope interval
  kFollowInactiveTail,         ///< rows a walk's tail took on inactive layers (`FollowStage::inactiveLayerTail`)
  // The follow's rate test (rowRate).
  kFollowRateRefused, ///< rows passing a search's gate refused as less likely the track's than a chance row (rowRate)
  kFollowRateStops,   ///< steps ended at a search whose rows in the gate were all refused on their rate (rowRate)
  // The displaced pair test (DisplacedPair.h), by the step it decided at.
  kDisplacedNotOutward,       ///< no outward circle within the curvature bound
  kDisplacedDiameter,         ///< the two diameter circles tested one by one
  kDisplacedImpact,           ///< the impact bound missing every outward circle
  kDisplacedCentred,          ///< an end circle centred on the beam line
  kDisplacedEnds,             ///< accepted at the ends of the part within the impact bound
  kDisplacedExtremum,         ///< decided by the golden-section search of the z extremum
  kDisplacedExtremumAccepted, ///< of them, accepted
  kDisplacedCrossings,        ///< the impact bound's crossings solved for
  kDisplacedZBound,           ///< refused by the bound on the closest approach's z, before the search
  kCount
};

inline constexpr auto kWorkCounterCount = static_cast<std::uint32_t>(WorkCounter::kCount);
using WorkCounts = std::array<std::uint64_t, kWorkCounterCount>;

/// The tracklet stage's counts per link, indexed by the layout's link.
enum class LinkCounter : std::uint8_t {
  kQueries,    ///< grid queries, as kTrackletQueries
  kCandidates, ///< candidates reaching the pair cut: not held by an earlier track, not crossing another layer
  kTracklets,  ///< tracklets emitted
  kCount
};
inline constexpr auto kLinkCounterCount = static_cast<std::uint32_t>(LinkCounter::kCount);
using LinkWorkCounts = std::vector<std::array<std::uint64_t, kLinkCounterCount>>;

/// The follow's searches apart (`FollowSearchScope`): which search of a step
/// looks at a window.
enum class FollowSearch : std::uint8_t {
  kNominal, ///< a step's own search
  kWitness, ///< a confirmation's search of the layer after (lookahead, kink retry)
  kTrim,    ///< the trim's search for a track's row
  kCount
};
inline constexpr auto kFollowSearchCount = static_cast<std::uint32_t>(FollowSearch::kCount);

/// The follow's counts per layer, direction and search.
enum class SearchCounter : std::uint8_t {
  kSearches,        ///< windows searched
  kPhiHalfWidth,    ///< their phi half widths, summed [urad]
  kSecondHalfWidth, ///< their second-coordinate half widths, summed [um]
  kWindowArea,      ///< their half widths' products, summed [urad * um / 1000]
  kCells,           ///< grid cells their row ranges cover
  kSearchedCells,   ///< of them, in runs searched cell by cell
  kRows,            ///< rows in the ranges
  kInBound,         ///< of them, inside the time bound
  kUpdates,         ///< rows reaching the update
  kPassing,         ///< of them, passing the gate
  kRateRefused,     ///< of those, refused on their rate (rowRate)
  kMissesBefore,    ///< the step's earlier searches without a row (`noteStepSearches`), summed
  kCount
};
inline constexpr auto kSearchCounterCount = static_cast<std::uint32_t>(SearchCounter::kCount);
/// Indexed by `searchSlot`.
using SearchWorkCounts = std::vector<std::array<std::uint64_t, kSearchCounterCount>>;

/// The index of \a layer's searches of \a kind, outward (along the momentum)
/// or inward, \a afterMiss those after a search of the same step without a
/// row: from the same state, no update between.
[[nodiscard]] constexpr std::uint32_t searchSlot(LayerID layer, bool outward, bool afterMiss, FollowSearch kind)
{
  return (((((2U * layer) + (outward ? 0U : 1U)) * 2U) + (afterMiss ? 1U : 0U)) * kFollowSearchCount) + static_cast<std::uint32_t>(kind);
}

#if defined(GTRK_WORK_COUNTERS) && !defined(__CUDACC__) && !defined(__HIPCC__)

/// Whether this build counts.
inline constexpr bool kWorkCounters = true;

namespace detail
{
/// The calling thread's block, registered on first use.
[[nodiscard]] WorkCounts& threadWorkCounts();
/// The calling thread's per-link counts, in the same block.
[[nodiscard]] LinkWorkCounts& threadLinkWorkCounts();
/// The calling thread's follow counts per search, in the same block.
[[nodiscard]] SearchWorkCounts& threadSearchWorkCounts();
} // namespace detail

/// Every thread's counts since the process began, summed.
[[nodiscard]] WorkCounts workCounts();
/// The same per link.
[[nodiscard]] LinkWorkCounts linkWorkCounts();
/// The same per follow search (`searchSlot`).
[[nodiscard]] SearchWorkCounts searchWorkCounts();

inline void countWork(WorkCounter counter, std::uint64_t amount = 1U) { detail::threadWorkCounts()[static_cast<std::uint32_t>(counter)] += amount; }

inline void countLinkWork(std::uint32_t link, LinkCounter counter, std::uint64_t amount = 1U)
{
  auto& counts = detail::threadLinkWorkCounts();
  if (link >= counts.size()) {
    counts.resize(link + 1U);
  }
  counts[link][static_cast<std::uint32_t>(counter)] += amount;
}

namespace detail
{
/// Whether the calling thread's grid queries are the follow's.
inline thread_local bool tFollowGrid = false;
/// The `searchSlot` of the follow search open on the calling thread, -1 for none.
inline thread_local std::int32_t tFollowSearch = -1;
/// The searches of the calling thread's step before the next, without a row.
inline thread_local std::uint32_t tMissesBefore = 0U;
} // namespace detail

/// The next search follows \a misses of the same step without a row, from the same state.
inline void noteStepSearches(std::uint32_t misses) { detail::tMissesBefore = misses; }

/// A count of the follow search open on the calling thread (`FollowSearchScope`), if one is.
inline void countSearchWork(SearchCounter counter, std::uint64_t amount = 1U)
{
  if (detail::tFollowSearch < 0) {
    return;
  }
  auto& counts = detail::threadSearchWorkCounts();
  const auto slot = static_cast<std::uint32_t>(detail::tFollowSearch);
  if (slot >= counts.size()) {
    counts.resize(slot + 1U);
  }
  counts[slot][static_cast<std::uint32_t>(counter)] += amount;
}

/// A grid counter, kGridQueries to kGridVisits: the follow's own while a
/// FollowGridScope is open on the calling thread, and its search's too.
inline void countGridWork(WorkCounter counter, std::uint64_t amount = 1U)
{
  if (detail::tFollowGrid) {
    if (counter == WorkCounter::kGridCells) {
      countSearchWork(SearchCounter::kCells, amount);
    } else if (counter == WorkCounter::kGridSearchedCells) {
      countSearchWork(SearchCounter::kSearchedCells, amount);
    } else if (counter == WorkCounter::kGridRows) {
      countSearchWork(SearchCounter::kRows, amount);
    } else if (counter == WorkCounter::kGridInBound) {
      countSearchWork(SearchCounter::kInBound, amount);
    }
    counter = static_cast<WorkCounter>(static_cast<std::uint32_t>(WorkCounter::kFollowGridQueries) + static_cast<std::uint32_t>(counter) - static_cast<std::uint32_t>(WorkCounter::kGridQueries));
  }
  countWork(counter, amount);
}

/// The grid's counts on the calling thread go to the follow's counters
/// until destroyed.
class FollowGridScope
{
 public:
  FollowGridScope() : mOuter{detail::tFollowGrid} { detail::tFollowGrid = true; }
  FollowGridScope(const FollowGridScope&) = delete;
  FollowGridScope& operator=(const FollowGridScope&) = delete;
  FollowGridScope(FollowGridScope&&) = delete;
  FollowGridScope& operator=(FollowGridScope&&) = delete;
  ~FollowGridScope() { detail::tFollowGrid = mOuter; }

 private:
  bool mOuter;
};

/// The follow's counts on the calling thread go to the search of \a kind on
/// \a layer until destroyed; the window's half widths [rad] and [cm] are counted
/// when made. Nests: a confirmation's search inside a step's.
class FollowSearchScope
{
 public:
  FollowSearchScope(FollowSearch kind, LayerID layer, PropagationDirection direction, Scalar phiHalfWidth, Scalar secondHalfWidth) : mOuter{detail::tFollowSearch}
  {
    const std::uint32_t misses = detail::tMissesBefore;
    detail::tMissesBefore = 0U;
    detail::tFollowSearch = static_cast<std::int32_t>(searchSlot(layer, direction == PropagationDirection::kForward, misses != 0U, kind));
    countSearchWork(SearchCounter::kMissesBefore, misses);
    const auto phi = static_cast<std::uint64_t>(std::llround(1.e6F * phiHalfWidth));
    const auto second = static_cast<std::uint64_t>(std::llround(1.e4F * secondHalfWidth));
    countSearchWork(SearchCounter::kSearches);
    countSearchWork(SearchCounter::kPhiHalfWidth, phi);
    countSearchWork(SearchCounter::kSecondHalfWidth, second);
    countSearchWork(SearchCounter::kWindowArea, (phi * second) / 1000U);
  }
  FollowSearchScope(const FollowSearchScope&) = delete;
  FollowSearchScope& operator=(const FollowSearchScope&) = delete;
  FollowSearchScope(FollowSearchScope&&) = delete;
  FollowSearchScope& operator=(FollowSearchScope&&) = delete;
  ~FollowSearchScope() { detail::tFollowSearch = mOuter; }

 private:
  std::int32_t mOuter;
};

/// Adds the nanoseconds of its lifetime to a counter.
class WorkTimer
{
 public:
  explicit WorkTimer(WorkCounter counter) : mCounter{counter}, mStart{std::chrono::steady_clock::now()} {}
  WorkTimer(const WorkTimer&) = delete;
  WorkTimer& operator=(const WorkTimer&) = delete;
  WorkTimer(WorkTimer&&) = delete;
  WorkTimer& operator=(WorkTimer&&) = delete;
  ~WorkTimer()
  {
    const auto nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - mStart).count();
    countWork(mCounter, static_cast<std::uint64_t>(nanoseconds));
  }

 private:
  WorkCounter mCounter;
  std::chrono::steady_clock::time_point mStart;
};

#else

inline constexpr bool kWorkCounters = false;

[[nodiscard]] inline WorkCounts workCounts() { return {}; }
[[nodiscard]] inline LinkWorkCounts linkWorkCounts() { return {}; }

GPUhdi() GPUAlwaysInline() void countWork(WorkCounter /*counter*/, std::uint64_t /*amount*/ = 1U) {}
GPUhdi() GPUAlwaysInline() void countLinkWork(std::uint32_t /*link*/, LinkCounter /*counter*/, std::uint64_t /*amount*/ = 1U) {}
GPUhdi() GPUAlwaysInline() void countGridWork(WorkCounter /*counter*/, std::uint64_t /*amount*/ = 1U) {}
GPUhdi() GPUAlwaysInline() void countSearchWork(SearchCounter /*counter*/, std::uint64_t /*amount*/ = 1U) {}
GPUhdi() GPUAlwaysInline() void noteStepSearches(std::uint32_t /*misses*/) {}
[[nodiscard]] inline SearchWorkCounts searchWorkCounts() { return {}; }

class FollowSearchScope
{
 public:
  GPUhdi() GPUAlwaysInline() FollowSearchScope(FollowSearch /*kind*/, LayerID /*layer*/, PropagationDirection /*direction*/, Scalar /*phiHalfWidth*/, Scalar /*secondHalfWidth*/) {}
};

class FollowGridScope
{
 public:
  // User-provided, so that a const scope -- the form its users declare -- is
  // well-formed without members to initialise.
  GPUhdi() GPUAlwaysInline() FollowGridScope() {} // NOLINT(modernize-use-equals-default)
};

class WorkTimer
{
 public:
  GPUhdi() GPUAlwaysInline() explicit WorkTimer(WorkCounter /*counter*/) {}
  WorkTimer(const WorkTimer&) = delete;
  WorkTimer& operator=(const WorkTimer&) = delete;
  WorkTimer(WorkTimer&&) = delete;
  WorkTimer& operator=(WorkTimer&&) = delete;
  // User-provided, as the counting timer's: nvcc reports a scope's timer of a
  // trivially destructible type as a variable never referenced.
  GPUhdi() GPUAlwaysInline() ~WorkTimer() {} // NOLINT(modernize-use-equals-default)
};

#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_WORKCOUNTERS_H_

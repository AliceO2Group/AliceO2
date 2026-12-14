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

/// \file SeedingVertexBodies.cuh
/// \brief The seeding-vertex glue's device functors (SeedingVertexGlue.cuh), apart from their launches, so that a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_SEEDINGVERTEXBODIES_CUH_
#define GTRK_TRACKING_GPU_SEEDINGVERTEXBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/SeedingVertexStage.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/Triplet.h"

#include "GPUCommonAlgorithmCore.h"

#include <array>
#include <cstdint>
#include <limits>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::seeding_vertex_glue
{

using Index = std::uint32_t;

namespace detail
{

constexpr Index kNoIndex = std::numeric_limits<Index>::max();
constexpr std::uint64_t kNoBid = std::numeric_limits<std::uint64_t>::max();

/// Candidates: each triplet's candidate key (0 for none), its key as an ownership
/// source (0 for a degenerate one), its r-z chi2, its weights in its vertex's
/// mean and for its reach from its z0 errors -- the pass's material and the
/// beam's transverse spread, `ScatteringErrors` -- its box, and whether it is
/// displaced for the median test (`candidateDisplaced`).
template <DetectorLayout Det>
struct CandidateMap {
  MeasurementView measurements;
  TrackletConstView tracklets;
  TripletConstView triplets;
  SeedingVertexerSettings settings;
  const IterationParameters<Det>* GPUrestrict() pass = nullptr;
  float varTransverse = 0.F;
  std::uint64_t* keys = nullptr;
  std::uint64_t* sourceKeys = nullptr;
  float* chi2 = nullptr;
  std::uint64_t* weights = nullptr;
  std::uint64_t* reachWeights = nullptr;
  Index* lower = nullptr;
  Index* upper = nullptr;
  std::uint8_t* displaced = nullptr;
  GPUdi() void operator()(Index triplet) const
  {
    const ScatteringErrors<Det> errors{.table = pass->material, .cut = pass->pairCut, .varTransverse = varTransverse};
    SeedingVertexCandidateFit fit;
    TimeEstPS box;
    const auto status = measureCandidate(measurements, tracklets, triplets, triplet, settings, errors, fit, weights[triplet], reachWeights[triplet], box, nullptr);
    keys[triplet] = status == SeedingVertexCandidateStatus::kAccepted ? fit.key : 0U;
    sourceKeys[triplet] = status != SeedingVertexCandidateStatus::kDegenerate ? fit.key : 0U;
    chi2[triplet] = fit.chi2RZ;
    lower[triplet] = box.lower();
    upper[triplet] = box.upper();
    displaced[triplet] = candidateDisplaced(fit.dca, settings.maxMedianDcaUM) ? 1U : 0U;
  }
};

/// The deduplication's state of an accepted candidate.
enum : std::uint8_t { kLive = 0U,
                      kKept = 1U,
                      kDropped = 2U };

/// What the deduplication's rounds read and write: the accepted candidates
/// in triplet order, their rows and bids, and per row its lowest bid and
/// whether a kept candidate holds it.
struct Deduplication {
  const Index* accepted = nullptr;
  TrackletConstView tracklets;
  TripletConstView triplets;
  const float* chi2 = nullptr;
  std::uint8_t* state = nullptr;
  std::uint64_t* slots = nullptr;
  std::uint8_t* taken = nullptr;
  GPUdi() std::array<Index, 3> rows(Index candidate) const { return tripletRows(tracklets, triplets, accepted[candidate]); }
  /// The bid: the chi2's order (`orderedBits`), then the candidate's place,
  /// the lower triplet first on ties.
  GPUdi() std::uint64_t bid(Index candidate) const { return (std::uint64_t{orderedBits(chi2[accepted[candidate]])} << 32U) | candidate; }
};

/// Every live candidate's rows open for this round's bids.
struct Reopen {
  Deduplication d;
  GPUdi() void operator()(Index candidate) const
  {
    if (d.state[candidate] != kLive) {
      return;
    }
    const auto rows = d.rows(candidate);
    for (const Index row : rows) {
      d.slots[row] = kNoBid;
    }
  }
};

/// Every live candidate bids for its rows.
struct Bid {
  Deduplication d;
  GPUdi() void operator()(Index candidate) const
  {
    if (d.state[candidate] != kLive) {
      return;
    }
    const auto rows = d.rows(candidate);
    const auto bid = static_cast<unsigned long long>(d.bid(candidate));
    for (const Index row : rows) {
      atomicMin(reinterpret_cast<unsigned long long*>(d.slots) + row, bid);
    }
  }
};

/// A live candidate holding the lowest bid on all its rows is kept: nothing
/// before it in the order is left on any of them. The round's change flag
/// goes up.
struct Decide {
  Deduplication d;
  Index* changed = nullptr;
  GPUdi() void operator()(Index candidate) const
  {
    if (d.state[candidate] != kLive) {
      return;
    }
    const auto rows = d.rows(candidate);
    const std::uint64_t bid = d.bid(candidate);
    for (const Index row : rows) {
      if (d.slots[row] != bid) {
        return;
      }
    }
    d.state[candidate] = kKept;
    for (const Index row : rows) {
      d.taken[row] = 1U;
    }
    *changed = 1U;
  }
};

/// A live candidate on a row a kept one holds is dropped.
struct Drop {
  Deduplication d;
  GPUdi() void operator()(Index candidate) const
  {
    if (d.state[candidate] != kLive) {
      return;
    }
    const auto rows = d.rows(candidate);
    for (const Index row : rows) {
      if (d.taken[row] != 0U) {
        d.state[candidate] = kDropped;
        return;
      }
    }
  }
};

/// The kept candidates of the owned frames (`OwnedFrames`).
struct KeptOnes {
  const std::uint8_t* state = nullptr;
  const Index* accepted = nullptr;
  const std::uint64_t* keys = nullptr;
  OwnedFrames owned;
  GPUdi() bool operator()(Index candidate) const { return state[candidate] == kKept && owned.owns(vertexKeyFrame(keys[accepted[candidate]])); }
};

/// The kept candidates' keys and triplets, in triplet order, for the sort.
struct GatherKept {
  const Index* kept = nullptr;
  const Index* accepted = nullptr;
  const std::uint64_t* keys = nullptr;
  std::uint64_t* candidateKeys = nullptr;
  Index* candidateTriplets = nullptr;
  GPUdi() void operator()(Index candidate) const
  {
    const Index triplet = accepted[kept[candidate]];
    candidateKeys[candidate] = keys[triplet];
    candidateTriplets[candidate] = triplet;
  }
};

/// The sorted candidates' z [um], weights, box and median-test flag, and whether each begins a frame.
struct SortedColumns {
  const std::uint64_t* sortedKeys = nullptr;
  const Index* sortedTriplets = nullptr;
  const Index* lower = nullptr;
  const Index* upper = nullptr;
  const std::uint64_t* weights = nullptr;
  const std::uint64_t* reachWeights = nullptr;
  const std::uint8_t* displacedIn = nullptr;
  std::int64_t* z = nullptr;
  std::uint64_t* weight = nullptr;
  std::uint64_t* reachWeight = nullptr;
  Index* boxLower = nullptr;
  Index* boxUpper = nullptr;
  std::uint8_t* displaced = nullptr;
  Index* frameStart = nullptr;
  GPUdi() void operator()(Index candidate) const
  {
    const std::uint64_t key = sortedKeys[candidate];
    z[candidate] = vertexKeyZUM(key);
    const Index triplet = sortedTriplets[candidate];
    weight[candidate] = weights[triplet];
    reachWeight[candidate] = reachWeights[triplet];
    boxLower[candidate] = lower[triplet];
    boxUpper[candidate] = upper[triplet];
    displaced[candidate] = displacedIn[triplet];
    frameStart[candidate] = candidate == 0U || vertexKeyFrame(key) != vertexKeyFrame(sortedKeys[candidate - 1U]) ? 1U : 0U;
  }
};

/// Each candidate's frame, from the starts' exclusive scan.
struct FrameOf {
  const Index* frameStart = nullptr;
  const Index* startsBefore = nullptr;
  Index* frame = nullptr;
  GPUdi() void operator()(Index candidate) const { frame[candidate] = startsBefore[candidate] + frameStart[candidate] - 1U; }
};

/// The ownership's sources: every triplet of the owned
/// frames but the degenerate.
struct Sources {
  const std::uint64_t* sourceKeys = nullptr;
  OwnedFrames owned;
  GPUdi() bool operator()(Index triplet) const { return sourceKeys[triplet] != 0U && owned.owns(vertexKeyFrame(sourceKeys[triplet])); }
};

/// Each source's three slot keys, (frame << 32) | row (`ownedSlotKey`).
struct SlotKeys {
  const Index* sources = nullptr;
  const std::uint64_t* sourceKeys = nullptr;
  TrackletConstView tracklets;
  TripletConstView triplets;
  std::uint64_t* slotKeys = nullptr;
  GPUdi() void operator()(Index source) const
  {
    const Index triplet = sources[source];
    const auto rows = tripletRows(tracklets, triplets, triplet);
    for (Index k = 0; k < 3U; ++k) {
      slotKeys[(3U * source) + k] = ownedSlotKey(sourceKeys[triplet], rows[k]);
    }
  }
};

/// The slots of a triplet's measurements: their keys' places among the
/// unique ones.
struct SlotsOf {
  const std::uint64_t* unique = nullptr;
  Index slots = 0U;
  TrackletConstView tracklets;
  TripletConstView triplets;
  GPUdi() void operator()(std::uint64_t key, Index triplet, Index* out) const
  {
    const auto rows = tripletRows(tracklets, triplets, triplet);
    for (Index k = 0; k < 3U; ++k) {
      const std::uint64_t slotKey = ownedSlotKey(key, rows[k]);
      out[k] = o2::gpu::CAAlgo::partitionPoint(Index{0}, slots, [&](Index i) { return unique[i] < slotKey; });
    }
  }
};

/// Each source's slots, z [um] and frame among the candidates' frames
/// (kNoIndex if its frame has no candidate).
struct SourceColumns {
  const Index* sources = nullptr;
  const std::uint64_t* sourceKeys = nullptr;
  SlotsOf slotsOf;
  const std::uint64_t* sortedKeys = nullptr;
  const Index* frameBegin = nullptr;
  Index frames = 0U;
  const std::uint64_t* reachWeights = nullptr;
  Index* sourceSlots = nullptr;
  std::int64_t* sourceZ = nullptr;
  std::uint64_t* sourceWeight = nullptr;
  Index* sourceFrame = nullptr;
  GPUdi() void operator()(Index source) const
  {
    const Index triplet = sources[source];
    const std::uint64_t key = sourceKeys[triplet];
    slotsOf(key, triplet, sourceSlots + (3U * source));
    sourceZ[source] = vertexKeyZUM(key);
    sourceWeight[source] = reachWeights[triplet];
    const std::int64_t frame = vertexKeyFrame(key);
    const Index f = o2::gpu::CAAlgo::partitionPoint(Index{0}, frames, [&](Index g) { return vertexKeyFrame(sortedKeys[frameBegin[g]]) < frame; });
    sourceFrame[source] = f < frames && vertexKeyFrame(sortedKeys[frameBegin[f]]) == frame ? f : kNoIndex;
  }
};

/// Each sorted candidate's slots.
struct CandidateSlots {
  const std::uint64_t* sortedKeys = nullptr;
  const Index* sortedTriplets = nullptr;
  SlotsOf slotsOf;
  Index* candidateSlots = nullptr;
  GPUdi() void operator()(Index candidate) const { slotsOf(sortedKeys[candidate], sortedTriplets[candidate], candidateSlots + (3U * candidate)); }
};

/// What the rounds read of the candidates and their frames.
struct Candidates {
  const std::int64_t* z = nullptr;
  const std::uint64_t* weight = nullptr;      ///< in the vertex's mean
  const std::uint64_t* reachWeight = nullptr; ///< for the reach (`claimReach`)
  const Index* boxLower = nullptr;
  const Index* boxUpper = nullptr;
  const std::uint8_t* displaced = nullptr; ///< for the median test (`candidateDisplaced`)
  const Index* frame = nullptr;
  const Index* frameBegin = nullptr;
  Index frames = 0U;
  Index count = 0U;
  GPUdi() Index frameEnd(Index f) const { return f + 1U < frames ? frameBegin[f + 1U] : count; }
  /// The first candidate of [\a begin, \a end) whose z is at least \a value:
  /// the host's `std::ranges::lower_bound` in the frame.
  GPUdi() Index at(Index begin, Index end, std::int64_t value) const
  {
    return o2::gpu::CAAlgo::partitionPoint(begin, end - begin, [&](Index i) { return z[i] < value; });
  }
};

/// One round's per-frame state: the peak and the vertex it makes.
struct Round {
  Counter* bestExcess = nullptr;
  Index* bestIndex = nullptr;
  float* centre = nullptr;
  Counter* reachZChi2 = nullptr; ///< the z chi2 about the centre of the free candidates within the full claim
  Index* reached = nullptr;      ///< their count
  /// The frame's claim this round (`roundClaim`).
  GPUdi() float claimOf(Index f, float claim, float window, float maxZChi2Ndf) const { return roundClaim(static_cast<std::uint64_t>(reachZChi2[f]), reached[f], claim, window, maxZChi2Ndf); }
  Index* contributors = nullptr;
  Index* displaced = nullptr; ///< the displaced ones among them (`dcaListed`)
  Index* earliest = nullptr;
  Index* latest = nullptr;
};

/// The free candidates' count and z, for the round's scans; the entry past
/// the last is zero, so the scans' last entry is the total.
struct FreeColumns {
  Candidates candidates;
  const std::int32_t* claims = nullptr;
  const std::int64_t* share = nullptr;
  Index* freeCount = nullptr;
  std::int64_t* freeZ = nullptr;
  std::int64_t* freeShare = nullptr;
  GPUdi() void operator()(Index candidate) const
  {
    const bool free = candidate < candidates.count && claims[candidate] == kClaimFree;
    freeCount[candidate] = free ? 1U : 0U;
    freeZ[candidate] = free ? candidates.z[candidate] : 0;
    freeShare[candidate] = free ? share[candidate] : 0;
  }
};

/// Each candidate's count in the peak test (`candidateShare`), 0 past the
/// last for the exclusive scan's total.
struct Shares {
  Candidates candidates;
  std::int64_t window = 0;
  float weightNSigma = 0.F;
  std::int64_t* share = nullptr;
  GPUdi() void operator()(Index candidate) const
  {
    share[candidate] = candidate < candidates.count ? candidateShare(candidates.weight[candidate], window, weightNSigma) : 0;
  }
};

/// Each free candidate's window, its sidebands and its excess 2W - S if it
/// may be a peak (0 otherwise); the frame's largest excess by atomic max.
struct Score {
  Candidates candidates;
  const std::int32_t* claims = nullptr;
  const std::int64_t* freeShareBefore = nullptr;
  const std::int64_t* allShareBefore = nullptr;
  std::int64_t window = 0;
  std::int64_t claim = 0;
  Index minContributors = 0U;
  float k2 = 0.F;
  std::int64_t* excess = nullptr;
  Round round;
  GPUdi() void operator()(Index i) const
  {
    excess[i] = 0;
    if (claims[i] != kClaimFree) {
      return;
    }
    const Index f = candidates.frame[i];
    const Index begin = candidates.frameBegin[f];
    const Index end = candidates.frameEnd(f);
    const std::int64_t z = candidates.z[i];
    const auto countIn = [&](std::int64_t low, std::int64_t high) { return freeShareBefore[candidates.at(begin, end, high)] - freeShareBefore[candidates.at(begin, end, low)]; };
    const auto countAll = [&](std::int64_t low, std::int64_t high) { return allShareBefore[candidates.at(begin, end, high)] - allShareBefore[candidates.at(begin, end, low)]; };
    const std::int64_t score = peakExcess(z, window, claim, minContributors, k2, countIn, countAll);
    if (score <= 0) {
      return;
    }
    excess[i] = score;
    atomicMax(round.bestExcess + f, static_cast<Counter>(score));
  }
};

/// The lowest index among the frame's candidates with its largest excess.
struct Pick {
  Candidates candidates;
  const std::int64_t* excess = nullptr;
  Round round;
  GPUdi() void operator()(Index i) const
  {
    const Index f = candidates.frame[i];
    if (excess[i] > 0 && static_cast<Counter>(excess[i]) == round.bestExcess[f]) {
      atomicMin(round.bestIndex + f, i);
    }
  }
};

/// Each frame with a peak: the centre, the mean of the window's free
/// candidates' z, and the round's change flag raised.
struct Centre {
  Candidates candidates;
  const Index* countBefore = nullptr;
  const std::int64_t* zBefore = nullptr;
  std::int64_t window = 0;
  Round round;
  Index* changed = nullptr;
  GPUdi() void operator()(Index f) const
  {
    const Index best = round.bestIndex[f];
    if (best == kNoIndex) {
      return;
    }
    const Index windowEnd = candidates.at(candidates.frameBegin[f], candidates.frameEnd(f), candidates.z[best] + window);
    const std::int64_t sum = zBefore[windowEnd] - zBefore[best];
    const Index members = countBefore[windowEnd] - countBefore[best];
    round.centre[f] = static_cast<float>(sum) / static_cast<float>(members);
    *changed = 1U;
  }
};

/// Each free candidate of a frame with a peak, within its reach of the
/// centre at the full claim: its z chi2 about the centre summed and counted,
/// for the round's claim (`roundClaim`).
struct Reach {
  Candidates candidates;
  const std::int32_t* claims = nullptr;
  float claim = 0.F;
  float nSigma = 0.F;
  Round round;
  GPUdi() void operator()(Index i) const
  {
    if (claims[i] != kClaimFree) {
      return;
    }
    const Index f = candidates.frame[i];
    if (round.bestIndex[f] == kNoIndex || !withinZ(candidates.z[i], round.centre[f], claimReach(candidates.reachWeight[i], claim, nSigma))) {
      return;
    }
    atomicAdd(round.reachZChi2 + f, static_cast<Counter>(candidateZChi2(candidates.z[i], candidates.weight[i], round.centre[f])));
    atomicAdd(round.reached + f, 1U);
  }
};

/// Each free candidate of a frame with a peak, within its reach of the
/// centre at the round's claim (`claimReach`, `roundClaim`): claimed for the
/// round's vertex, counted, its box taken.
struct Claim {
  Candidates candidates;
  std::int32_t* claims = nullptr;
  float claim = 0.F;
  float window = 0.F;
  float maxZChi2Ndf = 0.F;
  float nSigma = 0.F;
  std::int32_t vertexBase = 0; ///< the round's first vertex number: round * frames
  Round round;
  GPUdi() void operator()(Index i) const
  {
    if (claims[i] != kClaimFree) {
      return;
    }
    const Index f = candidates.frame[i];
    if (round.bestIndex[f] == kNoIndex) {
      return;
    }
    if (!withinZ(candidates.z[i], round.centre[f], claimReach(candidates.reachWeight[i], round.claimOf(f, claim, window, maxZChi2Ndf), nSigma))) {
      return;
    }
    claims[i] = vertexBase + static_cast<std::int32_t>(f);
    atomicAdd(round.contributors + f, 1U);
    if (candidates.displaced[i] != 0U) {
      atomicAdd(round.displaced + f, 1U);
    }
    atomicMin(round.earliest + f, candidates.boxLower[i]);
    atomicMax(round.latest + f, candidates.boxUpper[i]);
  }
};

/// Each source of a frame with a vertex this round, within its reach of the
/// centre at the round's claim: its measurements owned.
struct Own {
  const Index* sourceSlots = nullptr;
  const std::int64_t* sourceZ = nullptr;
  const std::uint64_t* sourceWeight = nullptr;
  const Index* sourceFrame = nullptr;
  std::uint8_t* ownedSlots = nullptr;
  float claim = 0.F;
  float window = 0.F;
  float maxZChi2Ndf = 0.F;
  float nSigma = 0.F;
  Round round;
  GPUdi() void operator()(Index source) const
  {
    const Index f = sourceFrame[source];
    if (f == kNoIndex || round.bestIndex[f] == kNoIndex || !withinZ(sourceZ[source], round.centre[f], claimReach(sourceWeight[source], round.claimOf(f, claim, window, maxZChi2Ndf), nSigma))) {
      return;
    }
    for (Index k = 0; k < 3U; ++k) {
      ownedSlots[sourceSlots[(3U * source) + k]] = 1U;
    }
  }
};

/// Each free candidate with an owned measurement is dropped.
struct DropOwned {
  const Index* candidateSlots = nullptr;
  const std::uint8_t* ownedSlots = nullptr;
  std::int32_t* claims = nullptr;
  GPUdi() void operator()(Index i) const
  {
    if (claims[i] != kClaimFree) {
      return;
    }
    for (Index k = 0; k < 3U; ++k) {
      if (ownedSlots[candidateSlots[(3U * i) + k]] != 0U) {
        claims[i] = kClaimDropped;
        return;
      }
    }
  }
};

/// What a vertex's z and error come from (`SeedingVertexClaim`): its selected
/// candidates, grown from the core, one slot
/// per vertex number -- round * frames + frame, as the claims hold them.
struct Selection {
  Candidates candidates;
  const std::int32_t* claims = nullptr;
  std::uint8_t* selected = nullptr;
  Counter* weightSum = nullptr;
  Counter* weightedZSum = nullptr;
  Counter* scatterSum = nullptr;
  Counter* count = nullptr;
  float* mean = nullptr;
  float* varMean = nullptr;
  GPUdi() void select(Index i, Index v) const
  {
    selected[i] = 1U;
    const std::uint64_t w = candidates.weight[i];
    atomicAdd(weightSum + v, static_cast<Counter>(w));
    atomicAdd(weightedZSum + v, static_cast<Counter>(static_cast<std::int64_t>(w) * candidates.z[i]));
    atomicAdd(count + v, Counter{1U});
  }
};

/// The core: each claimed candidate within the window of its vertex's
/// centre starts the selection.
struct CoreStart {
  Selection selection;
  const float* centre = nullptr;
  float window = 0.F;
  GPUdi() void operator()(Index i) const
  {
    const std::int32_t v = selection.claims[i];
    if (v >= 0 && withinZ(selection.candidates.z[i], centre[v], window)) {
      selection.select(i, static_cast<Index>(v));
    }
  }
};

/// Each vertex's weighted mean and its variance from its selection.
struct Moments {
  Selection selection;
  GPUdi() void operator()(Index v) const
  {
    if (selection.count[v] == 0U) {
      return;
    }
    const auto moments = zMoments(static_cast<std::uint64_t>(selection.weightSum[v]), static_cast<std::int64_t>(selection.weightedZSum[v]));
    selection.mean[v] = moments.mean;
    selection.varMean[v] = moments.varMean;
  }
};

/// Each claimed candidate not yet selected joins if it lies within nSigma of
/// its own and the mean's errors of its vertex's mean; the change flag goes up.
struct Grow {
  Selection selection;
  float nSigma = 0.F;
  Index* changed = nullptr;
  GPUdi() void operator()(Index i) const
  {
    const std::int32_t v = selection.claims[i];
    if (v < 0 || selection.selected[i] != 0U) {
      return;
    }
    const auto at = static_cast<Index>(v);
    if (withinError(selection.candidates.z[i], selection.candidates.weight[i], ZMoments{.mean = selection.mean[at], .varMean = selection.varMean[at]}, nSigma)) {
      selection.select(i, at);
      *changed = 1U;
    }
  }
};

/// Each selected candidate's share of its vertex's scatter about the settled
/// weighted mean (`candidateScatter`), for the sandwich error.
struct Scatter {
  Selection selection;
  GPUdi() void operator()(Index i) const
  {
    const std::int32_t v = selection.claims[i];
    if (v < 0 || selection.selected[i] == 0U) {
      return;
    }
    atomicAdd(selection.scatterSum + v, static_cast<Counter>(candidateScatter(selection.candidates.z[i], selection.candidates.weight[i], selection.mean[v])));
  }
};

/// Each claimed candidate's z chi2 about its vertex's settled weighted mean
/// (`candidateZChi2`), for whether the vertex is listed (`zChi2Listed`).
struct ZChi2 {
  Selection selection;
  Counter* zChi2Sum = nullptr;
  GPUdi() void operator()(Index i) const
  {
    const std::int32_t v = selection.claims[i];
    if (v < 0) {
      return;
    }
    atomicAdd(zChi2Sum + v, static_cast<Counter>(candidateZChi2(selection.candidates.z[i], selection.candidates.weight[i], selection.mean[v])));
  }
};

} // namespace detail

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::seeding_vertex_glue

#endif

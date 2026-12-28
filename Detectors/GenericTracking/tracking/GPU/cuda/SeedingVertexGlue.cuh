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

/// \file SeedingVertexGlue.cuh
/// \brief The seeding vertexer on the device: the
///        seeding-vertex pass's triplets to the timeframe's vertex list, as
///        `SeedingVertexer::find` makes it on the host.
///
///   Candidates: one candidate per triplet: `vertexCandidate`, its r-z chi2,
///       its box; the accepted ones made cluster-disjoint in rounds of bids -- each
///       live one bids (chi2, place) for its rows, the lowest everywhere is
///       kept, those on its rows dropped -- the host's greedy pass in chi2
///       order
///   Order: the kept ones in triplet order, sorted stably by (frame, z)
///   Rounds: under `sweepToFixedPoint`, every frame at once: scans of the
///       free candidates' counts and z; each candidate's window (its free
///       candidates) and sidebands (all the frame's candidates, by their
///       indices) by binary search in its frame; the frame's peak in two
///       stages -- the largest excess, then the lowest index with it -- over
///       the whole 64-bit excess; the centre from the scans; the z chi2 about
///       it of the free candidates within the full claim, which sets the
///       round's claim (`roundClaim`); the claims, their
///       z's sums and the box by integer atomics, one set per frame and round;
///       then the round's vertices own the measurements of their frames'
///       triplets within their reach -- the cut ones too -- and the free
///       candidates with an owned one are dropped, each
///       measurement a slot per frame, (frame << 32) | row, sorted and unique
///   Seeds: the sums read back; the host makes the seeds (`seedingVertexOf`) and
///       orders each frame's vertices by z, ties by round, as the host does
///
/// Everything after the map is integer, or float on integers, so the list
/// does not depend on the schedule; the map itself is float, and a device's
/// candidates can differ from the host's where its contractions round
/// otherwise. Included by DeviceTracker.cuh, in the backend's namespace.

#ifndef GTRK_TRACKING_GPU_SEEDINGVERTEXGLUE_CUH_
#define GTRK_TRACKING_GPU_SEEDINGVERTEXGLUE_CUH_

#include "DeviceAlgorithms.cuh"
#include "Platform.cuh"
#include "SeedingVertexBodies.cuh"

#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/SeedingVertexStage.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/Triplet.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::seeding_vertex_glue
{

using Index = std::uint32_t;

namespace detail
{

/// A round's per-frame arrays on the base end.
struct RoundStorage {
  DeviceSpan<Counter> bestExcess;
  DeviceSpan<Index> bestIndex;
  DeviceSpan<float> centre;
  DeviceSpan<Counter> reachZChi2;
  DeviceSpan<Index> reached;
  DeviceSpan<Index> contributors;
  DeviceSpan<Index> displaced;
  DeviceSpan<Index> earliest;
  DeviceSpan<Index> latest;

  [[nodiscard]] bool allocate(DeviceArena& arena, Index frames) { return bestExcess.allocate(arena, frames) && bestIndex.allocate(arena, frames) && centre.allocate(arena, frames) && reachZChi2.allocate(arena, frames) && reached.allocate(arena, frames) && contributors.allocate(arena, frames) && displaced.allocate(arena, frames) && earliest.allocate(arena, frames) && latest.allocate(arena, frames); }
  void reset(DeviceRuntime& runtime, DeviceStream& stream, Index frames)
  {
    runtime.fill(bestExcess.data(), 0U, frames * sizeof(Counter), stream);
    runtime.fill(bestIndex.data(), 0xFFU, frames * sizeof(Index), stream);
    runtime.fill(reachZChi2.data(), 0U, frames * sizeof(Counter), stream);
    runtime.fill(reached.data(), 0U, frames * sizeof(Index), stream);
    runtime.fill(contributors.data(), 0U, frames * sizeof(Index), stream);
    runtime.fill(displaced.data(), 0U, frames * sizeof(Index), stream);
    runtime.fill(earliest.data(), 0xFFU, frames * sizeof(Index), stream);
    runtime.fill(latest.data(), 0U, frames * sizeof(Index), stream);
  }
  [[nodiscard]] Round view()
  {
    return {
      .bestExcess = bestExcess.data(),
      .bestIndex = bestIndex.data(),
      .centre = centre.data(),
      .reachZChi2 = reachZChi2.data(),
      .reached = reached.data(),
      .contributors = contributors.data(),
      .displaced = displaced.data(),
      .earliest = earliest.data(),
      .latest = latest.data(),
    };
  }
};

} // namespace detail

/// The vertices of the pass's \a tripletCount triplets on \a measurements,
/// \a rows of them, into \a result (`DeviceTracker::findVertices`); \a pass
/// the pass's parameters on the device, for the candidates' errors; the
/// vertices of \a owned's frames, a slice's, as `SeedingVertexer::find` finds them.
/// Its arrays on the base end, in the caller's scope; kOutOfMemory if the
/// arena refuses.
template <DetectorLayout Det>
[[nodiscard]] StageStatus findVertices(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, MeasurementView measurements, Index rows, TrackletConstView tracklets, TripletConstView triplets, Index tripletCount, const IterationParameters<Det>* pass, const SeedingVertexerSettings& settings, const VertexConstraint& beamSpot, const OwnedFrames& owned, SeedingVertexerResult& result)
{
  using namespace detail;
  result = {};
  result.triplets = tripletCount;
  if (tripletCount == 0U) {
    return StageStatus::kComplete;
  }
  // Candidates.
  DeviceSpan<std::uint64_t> keys;
  DeviceSpan<std::uint64_t> sourceKeys;
  DeviceSpan<float> chi2;
  DeviceSpan<std::uint64_t> weights;
  DeviceSpan<std::uint64_t> reachWeights;
  DeviceSpan<Index> lower;
  DeviceSpan<Index> upper;
  DeviceSpan<std::uint8_t> displacedTriplets;
  if (!keys.allocate(arena, tripletCount) || !sourceKeys.allocate(arena, tripletCount) || !chi2.allocate(arena, tripletCount) || !weights.allocate(arena, tripletCount) || !reachWeights.allocate(arena, tripletCount) || !lower.allocate(arena, tripletCount) || !upper.allocate(arena, tripletCount) || !displacedTriplets.allocate(arena, tripletCount)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, tripletCount,
                      CandidateMap<Det>{
                        .measurements = measurements,
                        .tracklets = tracklets,
                        .triplets = triplets,
                        .settings = settings,
                        .pass = pass,
                        .varTransverse = static_cast<float>(beamSpot.sigmaTransverse * beamSpot.sigmaTransverse),
                        .keys = keys.data(),
                        .sourceKeys = sourceKeys.data(),
                        .chi2 = chi2.data(),
                        .weights = weights.data(),
                        .reachWeights = reachWeights.data(),
                        .lower = lower.data(),
                        .upper = upper.data(),
                        .displaced = displacedTriplets.data(),
                      });
  DeviceSpan<Index> accepted;
  Index acceptedCount = 0U;
  StageStatus status = algorithms::selectIndices(runtime, arena, stream, tripletCount, algorithms::NonZero<std::uint64_t>{keys.data()}, accepted, acceptedCount);
  if (status != StageStatus::kComplete) {
    return status;
  }
  result.accepted = acceptedCount;
  if (acceptedCount == 0U) {
    return StageStatus::kComplete;
  }

  // The deduplication: rounds of bids until
  // every accepted candidate is kept or dropped -- the host's greedy pass in
  // chi2 order, since a candidate is kept only when nothing before it is left
  // on any of its rows.
  DeviceSpan<std::uint8_t> state;
  DeviceSpan<std::uint64_t> slots;
  DeviceSpan<std::uint8_t> taken;
  if (!state.allocate(arena, acceptedCount) || !slots.allocate(arena, rows) || !taken.allocate(arena, rows)) {
    return StageStatus::kOutOfMemory;
  }
  runtime.fill(state.data(), kLive, acceptedCount, stream);
  runtime.fill(taken.data(), 0U, rows, stream);
  const Deduplication deduplication{
    .accepted = accepted.data(),
    .tracklets = tracklets,
    .triplets = triplets,
    .chi2 = chi2.data(),
    .state = state.data(),
    .slots = slots.data(),
    .taken = taken.data(),
  };
  const auto deduplicated = algorithms::sweepToFixedPoint<1U>(runtime, arena, stream, acceptedCount + 1U, [&](Index* changed) {
    algorithms::forEach(runtime, stream, acceptedCount, Reopen{deduplication});
    algorithms::forEach(runtime, stream, acceptedCount, Bid{deduplication});
    algorithms::forEach(runtime, stream, acceptedCount, Decide{deduplication, changed});
    algorithms::forEach(runtime, stream, acceptedCount, Drop{deduplication});
  });
  if (deduplicated.status != StageStatus::kComplete) {
    return deduplicated.status;
  }
  DeviceSpan<Index> kept;
  Index count = 0U;
  status = algorithms::selectIndices(runtime, arena, stream, acceptedCount, KeptOnes{state.data(), accepted.data(), keys.data(), owned}, kept, count);
  if (status != StageStatus::kComplete) {
    return status;
  }
  result.candidates = count;
  if (count == 0U) {
    return StageStatus::kComplete;
  }

  // Order: the kept ones in triplet order, then stably by key.
  DeviceSpan<std::uint64_t> candidateKeys;
  DeviceSpan<Index> candidateTriplets;
  DeviceSpan<std::uint64_t> sortedKeys;
  DeviceSpan<Index> sortedTriplets;
  if (!candidateKeys.allocate(arena, count) || !candidateTriplets.allocate(arena, count) || !sortedKeys.allocate(arena, count) || !sortedTriplets.allocate(arena, count)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, count, GatherKept{kept.data(), accepted.data(), keys.data(), candidateKeys.data(), candidateTriplets.data()});
  status = algorithms::sortPairs(runtime, arena, stream, std::as_const(candidateKeys).data(), sortedKeys.data(), std::as_const(candidateTriplets).data(), sortedTriplets.data(), count, 64);
  if (status != StageStatus::kComplete) {
    return status;
  }
  DeviceSpan<std::int64_t> z;
  DeviceSpan<Index> boxLower;
  DeviceSpan<Index> boxUpper;
  DeviceSpan<Index> frameStart;
  DeviceSpan<Index> startsBefore;
  DeviceSpan<Index> frameOf;
  DeviceSpan<std::uint64_t> weight;
  DeviceSpan<std::uint64_t> reachWeight;
  DeviceSpan<std::uint8_t> displaced;
  if (!weight.allocate(arena, count) || !reachWeight.allocate(arena, count) || !displaced.allocate(arena, count) || !z.allocate(arena, count) || !boxLower.allocate(arena, count) || !boxUpper.allocate(arena, count) || !frameStart.allocate(arena, count) || !startsBefore.allocate(arena, count) || !frameOf.allocate(arena, count)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, count,
                      SortedColumns{
                        .sortedKeys = sortedKeys.data(),
                        .sortedTriplets = sortedTriplets.data(),
                        .lower = lower.data(),
                        .upper = upper.data(),
                        .weights = weights.data(),
                        .reachWeights = reachWeights.data(),
                        .displacedIn = std::as_const(displacedTriplets).data(),
                        .z = z.data(),
                        .weight = weight.data(),
                        .reachWeight = reachWeight.data(),
                        .boxLower = boxLower.data(),
                        .boxUpper = boxUpper.data(),
                        .displaced = displaced.data(),
                        .frameStart = frameStart.data(),
                      });
  DeviceSpan<Index> frameBegin;
  Index frames = 0U;
  status = algorithms::selectIndices(runtime, arena, stream, count, algorithms::NonZero<Index>{frameStart.data()}, frameBegin, frames);
  if (status != StageStatus::kComplete) {
    return status;
  }
  status = algorithms::exclusiveScan(runtime, arena, stream, std::as_const(frameStart).data(), startsBefore.data(), count);
  if (status != StageStatus::kComplete) {
    return status;
  }
  algorithms::forEach(runtime, stream, count, FrameOf{frameStart.data(), startsBefore.data(), frameOf.data()});
  const Candidates candidates{
    .z = z.data(),
    .weight = weight.data(),
    .reachWeight = reachWeight.data(),
    .boxLower = boxLower.data(),
    .boxUpper = boxUpper.data(),
    .displaced = std::as_const(displaced).data(),
    .frame = frameOf.data(),
    .frameBegin = frameBegin.data(),
    .frames = frames,
    .count = count,
  };

  // The ownership's sources and slots.
  DeviceSpan<Index> sources;
  Index sourceCount = 0U;
  status = algorithms::selectIndices(runtime, arena, stream, tripletCount, Sources{std::as_const(sourceKeys).data(), owned}, sources, sourceCount);
  if (status != StageStatus::kComplete) {
    return status;
  }
  const Index slotEntries = 3U * sourceCount;
  DeviceSpan<std::uint64_t> slotKeys;
  DeviceSpan<std::uint64_t> sortedSlotKeys;
  if (!slotKeys.allocate(arena, slotEntries) || !sortedSlotKeys.allocate(arena, slotEntries)) {
    return StageStatus::kOutOfMemory;
  }
  algorithms::forEach(runtime, stream, sourceCount,
                      SlotKeys{
                        .sources = std::as_const(sources).data(),
                        .sourceKeys = std::as_const(sourceKeys).data(),
                        .tracklets = tracklets,
                        .triplets = triplets,
                        .slotKeys = slotKeys.data(),
                      });
  status = algorithms::sortKeys(runtime, arena, stream, std::as_const(slotKeys).data(), sortedSlotKeys.data(), slotEntries, 64);
  if (status != StageStatus::kComplete) {
    return status;
  }
  DeviceSpan<std::uint64_t> uniqueSlots;
  Index slotCount = 0U;
  status = algorithms::unique(runtime, arena, stream, std::as_const(sortedSlotKeys).data(), slotEntries, uniqueSlots, slotCount);
  if (status != StageStatus::kComplete) {
    return status;
  }
  DeviceSpan<std::uint8_t> ownedSlots;
  DeviceSpan<Index> sourceSlots;
  DeviceSpan<std::int64_t> sourceZ;
  DeviceSpan<std::uint64_t> sourceWeight;
  DeviceSpan<Index> sourceFrame;
  DeviceSpan<Index> candidateSlots;
  if (!ownedSlots.allocate(arena, slotCount) || !sourceSlots.allocate(arena, slotEntries) || !sourceZ.allocate(arena, sourceCount) || !sourceWeight.allocate(arena, sourceCount) || !sourceFrame.allocate(arena, sourceCount) || !candidateSlots.allocate(arena, 3U * count)) {
    return StageStatus::kOutOfMemory;
  }
  runtime.fill(ownedSlots.data(), 0U, slotCount, stream);
  const SlotsOf slotsOf{.unique = std::as_const(uniqueSlots).data(), .slots = slotCount, .tracklets = tracklets, .triplets = triplets};
  algorithms::forEach(runtime, stream, sourceCount,
                      SourceColumns{
                        .sources = std::as_const(sources).data(),
                        .sourceKeys = std::as_const(sourceKeys).data(),
                        .slotsOf = slotsOf,
                        .sortedKeys = std::as_const(sortedKeys).data(),
                        .frameBegin = std::as_const(frameBegin).data(),
                        .frames = frames,
                        .reachWeights = std::as_const(reachWeights).data(),
                        .sourceSlots = sourceSlots.data(),
                        .sourceZ = sourceZ.data(),
                        .sourceWeight = sourceWeight.data(),
                        .sourceFrame = sourceFrame.data(),
                      });
  algorithms::forEach(runtime, stream, count,
                      CandidateSlots{
                        .sortedKeys = std::as_const(sortedKeys).data(),
                        .sortedTriplets = std::as_const(sortedTriplets).data(),
                        .slotsOf = slotsOf,
                        .candidateSlots = candidateSlots.data(),
                      });

  // Rounds: every frame at once.
  DeviceSpan<std::int32_t> claims;
  DeviceSpan<Index> freeCount;
  DeviceSpan<std::int64_t> freeZ;
  DeviceSpan<Index> countBefore;
  DeviceSpan<std::int64_t> zBefore;
  DeviceSpan<std::int64_t> excess;
  DeviceSpan<std::int64_t> share;
  DeviceSpan<std::int64_t> freeShare;
  DeviceSpan<std::int64_t> allShareBefore;
  DeviceSpan<std::int64_t> freeShareBefore;
  const Index scanned = count + 1U;
  if (!claims.allocate(arena, count) || !freeCount.allocate(arena, scanned) || !freeZ.allocate(arena, scanned) || !countBefore.allocate(arena, scanned) || !zBefore.allocate(arena, scanned) || !excess.allocate(arena, count) || !share.allocate(arena, scanned) || !freeShare.allocate(arena, scanned) || !allShareBefore.allocate(arena, scanned) || !freeShareBefore.allocate(arena, scanned)) {
    return StageStatus::kOutOfMemory;
  }
  runtime.fill(claims.data(), 0xFFU, std::size_t{count} * sizeof(std::int32_t), stream);
  const auto window = static_cast<std::int64_t>(settings.windowUM);
  const auto claim = claimHalfWidth(settings.claimUM, settings.windowUM);
  const Scalar k2 = 2.F * settings.significance * settings.significance;
  // The peak test's counts (`candidateShare`): all the candidates' once, the
  // free ones' each round.
  algorithms::forEach(runtime, stream, scanned, Shares{candidates, window, settings.weightNSigma, share.data()});
  if (algorithms::exclusiveScan(runtime, arena, stream, std::as_const(share).data(), allShareBefore.data(), scanned) != StageStatus::kComplete) {
    return StageStatus::kOutOfMemory;
  }
  std::vector<RoundStorage> rounds;
  bool outOfMemory = false;
  // The rounds to the fixed point.
  const auto swept = algorithms::sweepToFixedPoint<1U>(runtime, arena, stream, count + 1U, [&](Index* changed) {
    if (outOfMemory) {
      return;
    }
    auto& round = rounds.emplace_back();
    if (!round.allocate(arena, frames)) {
      outOfMemory = true;
      return;
    }
    round.reset(runtime, stream, frames);
    const auto roundView = round.view();
    algorithms::forEach(runtime, stream, scanned, FreeColumns{candidates, std::as_const(claims).data(), std::as_const(share).data(), freeCount.data(), freeZ.data(), freeShare.data()});
    if (algorithms::exclusiveScan(runtime, arena, stream, std::as_const(freeCount).data(), countBefore.data(), scanned) != StageStatus::kComplete || algorithms::exclusiveScan(runtime, arena, stream, std::as_const(freeZ).data(), zBefore.data(), scanned) != StageStatus::kComplete || algorithms::exclusiveScan(runtime, arena, stream, std::as_const(freeShare).data(), freeShareBefore.data(), scanned) != StageStatus::kComplete) {
      outOfMemory = true;
      return;
    }
    algorithms::forEach(runtime, stream, count,
                        Score{
                          .candidates = candidates,
                          .claims = std::as_const(claims).data(),
                          .freeShareBefore = std::as_const(freeShareBefore).data(),
                          .allShareBefore = std::as_const(allShareBefore).data(),
                          .window = window,
                          .claim = claim,
                          .minContributors = settings.minContributors,
                          .k2 = k2,
                          .excess = excess.data(),
                          .round = roundView,
                        });
    algorithms::forEach(runtime, stream, count, Pick{candidates, std::as_const(excess).data(), roundView});
    algorithms::forEach(runtime, stream, frames, Centre{candidates, std::as_const(countBefore).data(), std::as_const(zBefore).data(), window, roundView, changed});
    algorithms::forEach(runtime, stream, count,
                        Reach{
                          .candidates = candidates,
                          .claims = std::as_const(claims).data(),
                          .claim = static_cast<float>(claim),
                          .nSigma = settings.clipNSigma,
                          .round = roundView,
                        });
    algorithms::forEach(runtime, stream, count,
                        Claim{
                          .candidates = candidates,
                          .claims = claims.data(),
                          .claim = static_cast<float>(claim),
                          .window = static_cast<float>(window),
                          .maxZChi2Ndf = settings.maxZChi2Ndf,
                          .nSigma = settings.clipNSigma,
                          .vertexBase = static_cast<std::int32_t>((rounds.size() - 1U) * frames),
                          .round = roundView,
                        });
    algorithms::forEach(runtime, stream, sourceCount,
                        Own{
                          .sourceSlots = std::as_const(sourceSlots).data(),
                          .sourceZ = std::as_const(sourceZ).data(),
                          .sourceWeight = std::as_const(sourceWeight).data(),
                          .sourceFrame = std::as_const(sourceFrame).data(),
                          .ownedSlots = ownedSlots.data(),
                          .claim = static_cast<float>(claim),
                          .window = static_cast<float>(window),
                          .maxZChi2Ndf = settings.maxZChi2Ndf,
                          .nSigma = settings.clipNSigma,
                          .round = roundView,
                        });
    algorithms::forEach(runtime, stream, count, DropOwned{std::as_const(candidateSlots).data(), std::as_const(ownedSlots).data(), claims.data()});
  });
  if (swept.status != StageStatus::kComplete) {
    return swept.status;
  }
  if (outOfMemory) {
    return StageStatus::kOutOfMemory;
  }

  // Each vertex's selection, grown from its core: one slot per vertex number,
  // round * frames + frame.
  const auto found = static_cast<Index>(rounds.size() - 1U); // the last round found nothing
  const auto vertexSlots = found * frames;
  DeviceSpan<float> centres;
  DeviceSpan<std::uint8_t> selected;
  DeviceSpan<Counter> selectedWeightSum;
  DeviceSpan<Counter> selectedWeightedZSum;
  DeviceSpan<Counter> selectedScatterSum;
  DeviceSpan<Counter> selectedCount;
  DeviceSpan<Counter> claimedZChi2Sum;
  DeviceSpan<float> mean;
  DeviceSpan<float> varMean;
  if (vertexSlots != 0U) {
    if (!centres.allocate(arena, vertexSlots) || !selected.allocate(arena, count) || !selectedWeightSum.allocate(arena, vertexSlots) || !selectedWeightedZSum.allocate(arena, vertexSlots) || !selectedScatterSum.allocate(arena, vertexSlots) || !selectedCount.allocate(arena, vertexSlots) || !claimedZChi2Sum.allocate(arena, vertexSlots) || !mean.allocate(arena, vertexSlots) || !varMean.allocate(arena, vertexSlots)) {
      return StageStatus::kOutOfMemory;
    }
    for (Index r = 0; r < found; ++r) {
      runtime.copyOnDevice(centres.data() + (r * frames), std::as_const(rounds[r].centre).data(), frames * sizeof(float), stream);
    }
    runtime.fill(selected.data(), 0U, count, stream);
    runtime.fill(selectedWeightSum.data(), 0U, vertexSlots * sizeof(Counter), stream);
    runtime.fill(selectedWeightedZSum.data(), 0U, vertexSlots * sizeof(Counter), stream);
    runtime.fill(selectedScatterSum.data(), 0U, vertexSlots * sizeof(Counter), stream);
    runtime.fill(selectedCount.data(), 0U, vertexSlots * sizeof(Counter), stream);
    runtime.fill(claimedZChi2Sum.data(), 0U, vertexSlots * sizeof(Counter), stream);
    const Selection selection{
      .candidates = candidates,
      .claims = std::as_const(claims).data(),
      .selected = selected.data(),
      .weightSum = selectedWeightSum.data(),
      .weightedZSum = selectedWeightedZSum.data(),
      .scatterSum = selectedScatterSum.data(),
      .count = selectedCount.data(),
      .mean = mean.data(),
      .varMean = varMean.data(),
    };
    algorithms::forEach(runtime, stream, count, CoreStart{selection, std::as_const(centres).data(), static_cast<float>(window)});
    algorithms::forEach(runtime, stream, vertexSlots, Moments{selection});
    const auto grown = algorithms::sweepToFixedPoint<1U>(runtime, arena, stream, count + 1U, [&](Index* changed) {
      algorithms::forEach(runtime, stream, count, Grow{selection, settings.clipNSigma, changed});
      algorithms::forEach(runtime, stream, vertexSlots, Moments{selection});
    });
    if (grown.status != StageStatus::kComplete) {
      return grown.status;
    }
    // The sweep ends on Moments, so the means are the settled selection's.
    algorithms::forEach(runtime, stream, count, Scatter{selection});
    algorithms::forEach(runtime, stream, count, ZChi2{selection, claimedZChi2Sum.data()});
  }

  // Seeds: the sums back, the seeds and each frame's order on the host.
  std::vector<Index> bestIndex(found * frames);
  std::vector<Index> contributors(found * frames);
  std::vector<Index> displacedCount(found * frames);
  std::vector<Counter> weightSum(found * frames);
  std::vector<Counter> weightedZSum(found * frames);
  std::vector<Counter> scatterSum(found * frames);
  std::vector<Counter> members(found * frames);
  std::vector<Counter> zChi2Sum(found * frames);
  std::vector<Index> earliest(found * frames);
  std::vector<Index> latest(found * frames);
  for (Index r = 0; r < found; ++r) {
    const Index at = r * frames;
    download(rounds[r].bestIndex, bestIndex.data() + at, frames, stream);
    download(rounds[r].contributors, contributors.data() + at, frames, stream);
    download(rounds[r].displaced, displacedCount.data() + at, frames, stream);
    download(rounds[r].earliest, earliest.data() + at, frames, stream);
    download(rounds[r].latest, latest.data() + at, frames, stream);
  }
  if (vertexSlots != 0U) {
    download(selectedWeightSum, weightSum.data(), vertexSlots, stream);
    download(selectedWeightedZSum, weightedZSum.data(), vertexSlots, stream);
    download(selectedScatterSum, scatterSum.data(), vertexSlots, stream);
    download(selectedCount, members.data(), vertexSlots, stream);
    download(claimedZChi2Sum, zChi2Sum.data(), vertexSlots, stream);
  }
  stream.synchronize();
  std::uint32_t mostRounds = 0U; // of a frame, listed or not
  for (Index f = 0; f < frames; ++f) {
    struct Found {
      SeedingVertex seed;
      Index contributors = 0U;
    };
    std::vector<Found> inFrame;
    for (Index r = 0; r < found; ++r) {
      const Index at = (r * frames) + f;
      if (bestIndex[at] == kNoIndex) {
        continue;
      }
      mostRounds = std::max(mostRounds, r + 1U);
      if (!zChi2Listed(static_cast<std::uint64_t>(zChi2Sum[at]), contributors[at], settings.maxZChi2Ndf) || !dcaListed(displacedCount[at], contributors[at])) {
        continue;
      }
      const SeedingVertexClaim sums{
        .weightSum = static_cast<std::uint64_t>(weightSum[at]),
        .weightedZSum = static_cast<std::int64_t>(weightedZSum[at]),
        .scatterSum = static_cast<std::uint64_t>(scatterSum[at]),
        .count = static_cast<std::int64_t>(members[at]),
        .earliestPS = earliest[at],
        .latestPS = latest[at],
      };
      inFrame.push_back({.seed = seedingVertexOf(sums, beamSpot), .contributors = contributors[at]});
    }
    std::ranges::stable_sort(inFrame, {}, [](const Found& vertex) { return vertex.seed.z; });
    for (const auto& vertex : inFrame) {
      result.vertices.push_back(vertex.seed);
      result.contributors.push_back(vertex.contributors);
    }
  }
  result.rounds = mostRounds + 1U; // the last round found nothing
  return StageStatus::kComplete;
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::seeding_vertex_glue

#endif // GTRK_TRACKING_GPU_SEEDINGVERTEXGLUE_CUH_

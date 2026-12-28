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

/// \file TrackJoin.h
/// \brief The join of an iteration's tracks to the earlier iterations' ones:
///        two tracks of one particle the follow left apart, where a hard
///        scatter ended the inner one's walk, made one.
///
/// After an iteration's follow and length cut, each of its tracks (a piece)
/// looks for an earlier iteration's track it continues, both ways:
///  - inward, from its inner state, for an earlier track's outermost row;
///  - outward, from its outward state, for an earlier track's innermost row;
/// on every layer one link of the layout reaches from the piece's end layer,
/// or two (a layer between crossed without a row): the window of the
/// iteration's gate there (`follow::predictedWindow`), the grid's rows in
/// it whose time boxes overlap the piece's, cut to the window. The piece's
/// own prediction carries the scattering between the two; a scatter at or
/// near the other track's end leaves that end inside it, where the other
/// track's prediction misses the piece by the deflection times the gap.
///
/// A pair -- the inner and the outer track -- is taken where the two hold no
/// layer in common, their rows fit a chain, their time boxes overlap, their
/// charges agree, and their rows, the inner's then the outer's, refitted
/// (`fitMeasurements`) with a kink budget of the two tracks' own kinks and
/// one more (the inner's iteration's kink gate) pass the road's chi2 cut both ways at their ndf. Its score is
/// the fit's deterioration, chi2(joined) - chi2(inner) - chi2(outer), per
/// degree of freedom the join adds. Each piece keeps its pair of the least
/// score, each earlier track the piece of the least score that chose it
/// (ties by the piece's index): one join per earlier track and per piece.
/// The earlier track takes the joined rows and fit; the piece goes.
///
/// The per-piece work is three steps, each an element functor the host's
/// tracker runs here and the device's in its own stage: `join::Find` lists
/// each piece's pairs past the tests without a fit (a stage's records, in the
/// piece's order of search), `join::Score` fits each pair, `join::Pick` takes
/// each piece's least score in that order; `join::Apply` writes the joins the
/// arbitration keeps. The fits apart from the search run one pair per thread
/// on a device, not the few pieces of a group that found one.

#ifndef GTRK_TRACKING_TRACKJOIN_H_
#define GTRK_TRACKING_TRACKJOIN_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/CandidateWindow.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/ElementFunctors.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/MeasurementGrid.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackRefit.h"

#include "GPUCommonMath.h"

#include <memlayout/wrapper.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Base/HostAlgorithms.h"
#include "GenericTracking/Tracking/CpuBackend.h"

#include <functional>
#include <memory>
#endif

namespace o2::gtrk
{

namespace join
{

/// A piece's pair: its partner (kNoIndex without), which of the two is the
/// inner track, and the score.
struct Choice {
  std::uint32_t partner = kNoIndex;
  bool pieceInner = false;
  Scalar score = std::numeric_limits<Scalar>::infinity();
};

/// A piece's pair past the tests without a fit (`Find`): the piece (from the
/// iteration's first), its partner, and whether the piece is the inner track.
struct PairCandidate {
  template <template <class> class C>
  struct RecordT {
    // NOLINTNEXTLINE(readability-identifier-naming): the columns are named after the fields
    MEMLAYOUT_APPLY(RecordT, piece, partner, pieceInner)
    C<std::uint32_t> piece;
    C<std::uint32_t> partner;
    C<std::uint8_t> pieceInner;
  };
};

/// The layers one link, or two, of the layout reach from \a layer in
/// \a direction, a bit each (`IterationParameters::layerLinksOut`/`In`).
template <DetectorLayout Det>
GPUhdi() std::uint64_t reached(const IterationParameters<Det>& parameters, LayerID layer, PropagationDirection direction)
{
  const auto* links = direction == PropagationDirection::kForward ? parameters.layerLinksOut : parameters.layerLinksIn;
  const std::uint64_t one = links[layer];
  std::uint64_t two = 0U;
  for (std::uint64_t left = one; left != 0U; left &= left - 1U) {
    two |= links[o2::gpu::CAMath::Ctz64(left)];
  }
  return one | two;
}

/// The joined rows of \a inner then \a outer of \a tracks into \a rows
/// (\a count of them), refitted with a kink budget of the two tracks' kinks
/// and one more, in the plane solve \a Solve (`refitRows`).
template <typename Solve, DetectorLayout Det, typename Tracks>
GPUhdi() TrackFitResult joinedFit(const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, const Tracks& tracks, std::uint32_t inner, std::uint32_t outer, ClusterList<maxChainLayers<Det>>& rows, std::uint8_t& count)
{
  count = 0U;
  for (std::uint8_t i = 0; i < tracks.count[inner]; ++i) {
    rows.index[count++] = tracks.clusters[inner].index[i];
  }
  for (std::uint8_t i = 0; i < tracks.count[outer]; ++i) {
    rows.index[count++] = tracks.clusters[outer].index[i];
  }
  return refitRows<Solve>(parameters, frame, geometry, propagator, detail::LinkSteps{}, rows.index, count, std::uint32_t{tracks.kinks[inner]} + tracks.kinks[outer] + 1U);
}

/// Whether the pair \a inner, \a outer of \a tracks passes the tests
/// without a fit: no layer in common, rows to fit one chain, time boxes
/// overlapping, charges agreeing.
template <DetectorLayout Det, typename Tracks>
GPUhdi() bool pairAdmitted(const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Tracks& tracks, std::uint32_t inner, std::uint32_t outer)
{
  const auto& measurements = frame.measurements();
  const auto innerLayers = rowLayers(measurements, geometry, tracks.clusters[inner].index, tracks.count[inner]);
  const auto outerLayers = rowLayers(measurements, geometry, tracks.clusters[outer].index, tracks.count[outer]);
  if ((innerLayers & outerLayers) != 0U || std::uint32_t{tracks.count[inner]} + tracks.count[outer] > maxChainLayers<Det>) {
    return false;
  }
  const TimeEstPS innerBox{.start = tracks.timePS[inner], .width = tracks.widthPS[inner]};
  const TimeEstPS outerBox{.start = tracks.timePS[outer], .width = tracks.widthPS[outer]};
  return innerBox.isCompatible(outerBox) && (tracks.outwardState[inner].qOverP() > 0.F) == (tracks.state[outer].qOverP() > 0.F);
}

/// The admitted pair \a inner, \a outer of \a tracks (`pairAdmitted`): its
/// score, infinity where its fit is refused. \a parameters holds every
/// iteration's, the inner track's taken.
template <DetectorLayout Det, typename Tracks>
GPUhdi() Scalar pairScore(const IterationParameters<Det>* GPUrestrict() parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, const Tracks& tracks, std::uint32_t inner, std::uint32_t outer)
{
  constexpr Scalar kRefused = std::numeric_limits<Scalar>::infinity();
  const auto& own = parameters[tracks.iteration[inner]];
  ClusterList<maxChainLayers<Det>> rows;
  std::uint8_t count = 0U;
  // A float solve: the score only picks the pairs; `Apply` fits the joined
  // rows again.
  const auto fit = joinedFit<Scalar>(own, frame, geometry, propagator, tracks, inner, outer, rows, count);
  if (!passesRoadChi2(own, fit)) {
    return kRefused;
  }
  // The outward pass's: the chain's (`chainNdf`) less its own kinks.
  const std::int32_t outwardNdf = fit.ndf + (2 * (static_cast<std::int32_t>(fit.kinks) - static_cast<std::int32_t>(fit.outwardKinks)));
  if (outwardNdf <= 0 || outwardNdf >= static_cast<std::int32_t>(std::size(own.roadChi2MaxByNdf)) || !(fit.outwardChi2 <= own.roadChi2MaxByNdf[outwardNdf])) {
    return kRefused;
  }
  const std::int32_t added = fit.ndf - tracks.ndf[inner] - tracks.ndf[outer];
  if (added <= 0) {
    return kRefused;
  }
  return (fit.chi2 - tracks.chi2[inner] - tracks.chi2[outer]) / static_cast<Scalar>(added);
}

/// Per piece \a at (the track \a trackOffset + \a at of \a tracks), its
/// admitted pairs (`pairAdmitted`), both ways, emitted in the order of the
/// search: inward, from its inner state, for an earlier track's outermost row
/// (\a endRows, its track \a endTracks); outward, from its outward state,
/// for an earlier track's innermost row (\a startRows, \a startTracks) --
/// each \a endCount long, ordered by row then track. A window's rows are
/// those lists' (`ListedRows`): an earlier track ends on few of a layer's
/// rows. A row where several end gives the lowest of them.
template <DetectorLayout Det, typename Tracks>
struct Find {
  using Record = PairCandidate::template RecordT<memlayout::value>;

  const IterationParameters<Det>* GPUrestrict() parameters = nullptr; ///< every iteration's, by the tracks' iteration
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  Tracks tracks;
  std::uint32_t trackOffset = 0U;
  const std::uint32_t* endRows = nullptr;
  const std::uint32_t* endTracks = nullptr;
  const std::uint32_t* startRows = nullptr;
  const std::uint32_t* startTracks = nullptr;
  std::uint32_t endCount = 0U;
  const std::uint32_t* maxCandidateWidthPS = nullptr; ///< per layer

  template <typename Emitter>
  GPUhdi() void operator()(std::uint32_t at, Emitter& emitter) const
  {
    const auto piece = trackOffset + at;
    if (tracks.status[piece] != PropagationStatus::kOk || tracks.count[piece] == 0U) {
      return;
    }
    const auto& measurements = frame->measurements();
    const auto& own = parameters[tracks.iteration[piece]];
    const TimeEstPS box{.start = tracks.timePS[piece], .width = tracks.widthPS[piece]};
    const auto pieceLayers = rowLayers(measurements, *geometry, tracks.clusters[piece].index, tracks.count[piece]);
    for (std::int32_t side = 0; side < 2; ++side) {
      const bool inward = side == 0;
      const auto direction = inward ? PropagationDirection::kBackward : PropagationDirection::kForward;
      const BoundTrackState& state = inward ? tracks.state[piece] : tracks.outwardState[piece];
      const auto factors = factorCovariance(state.cov);
      const auto endRow = inward ? tracks.clusters[piece].index[0] : tracks.clusters[piece].index[tracks.count[piece] - 1U];
      const ListedRows listed{.rows = inward ? endRows : startRows, .count = endCount};
      const std::uint32_t* partners = inward ? endTracks : startTracks;
      for (std::uint64_t left = reached(own, geometry->surface(measurements.surface[endRow]).layer, direction) & ~pieceLayers; left != 0U; left &= left - 1U) {
        const auto target = static_cast<LayerID>(o2::gpu::CAMath::Ctz64(left));
        CandidateWindow window;
        if (!follow::layerWindow(propagator, own, *geometry, state, factors, target, direction, box, maxCandidateWidthPS[target], window)) {
          continue;
        }
        frame->grid().visitCandidates(
          target, window, frame->grid().geometry().allBlocks(), [&](std::uint32_t row, std::uint32_t entry) {
            const auto measurement = frame->measurement(row);
            if (!spatiallyCompatible(window, measurement.phi, secondCoordinate<Det>(target, measurement.r, measurement.z))) {
              return;
            }
            const auto partner = partners[entry];
            if (pairAdmitted(*frame, *geometry, tracks, inward ? partner : piece, inward ? piece : partner)) {
              emitter.emit(Record{.piece = at, .partner = partner, .pieceInner = static_cast<std::uint8_t>(inward ? 0U : 1U)});
            }
          },
          listed);
      }
    }
  }
};

/// Per pair \a k (`Find`'s records: \a pieces from \a trackOffset,
/// \a partners, \a pieceInner): its score (`pairScore`) into \a scores[k].
template <DetectorLayout Det, typename Tracks>
struct Score {
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr; ///< every iteration's, by the tracks' iteration
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  Tracks tracks;
  std::uint32_t trackOffset = 0U;
  const std::uint32_t* pieces = nullptr;
  const std::uint32_t* partners = nullptr;
  const std::uint8_t* pieceInner = nullptr;
  Scalar* scores = nullptr;

  GPUhdi() void operator()(std::uint32_t k) const
  {
    const auto piece = trackOffset + pieces[k];
    const auto inner = pieceInner[k] != 0U ? piece : partners[k];
    const auto outer = pieceInner[k] != 0U ? partners[k] : piece;
    scores[k] = pairScore(parameters, *frame, *geometry, propagator, tracks, inner, outer);
  }
};

/// Per piece \a at, its pair of the least score among its pairs
/// (\a offsets[at] up to \a offsets[at + 1] of \a partners, \a pieceInner,
/// \a scores), ties by the lower partner, then the first found, into
/// \a choices[at]; none where every score is infinite.
struct Pick {
  const std::uint32_t* offsets = nullptr;
  const std::uint32_t* partners = nullptr;
  const std::uint8_t* pieceInner = nullptr;
  const Scalar* scores = nullptr;
  Choice* choices = nullptr;

  GPUhdi() void operator()(std::uint32_t at) const
  {
    Choice best;
    for (auto k = offsets[at]; k < offsets[at + 1U]; ++k) {
      const auto partner = partners[k];
      const auto score = scores[k];
      if (score < best.score || (exactlyEqual(score, best.score) && best.partner != kNoIndex && partner < best.partner)) {
        best = {.partner = partner, .pieceInner = pieceInner[k] != 0U, .score = score};
      }
    }
    choices[at] = best;
  }
};

/// Per joined piece \a i (\a joined[i], an offset from \a trackOffset, its
/// pair in \a choices at the same offset): the joined rows and fit written
/// over its partner in \a tracks.
template <DetectorLayout Det, typename Tracks>
struct Apply {
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr; ///< every iteration's, by the tracks' iteration
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  Propagator propagator;
  Tracks tracks;
  std::uint32_t trackOffset = 0U;
  const Choice* choices = nullptr;
  const std::uint32_t* joined = nullptr;

  GPUhdi() void operator()(std::uint32_t i) const
  {
    const auto at = joined[i];
    const auto& choice = choices[at];
    const auto piece = trackOffset + at;
    const auto inner = choice.pieceInner ? piece : choice.partner;
    const auto outer = choice.pieceInner ? choice.partner : piece;
    ClusterList<maxChainLayers<Det>> rows;
    std::uint8_t count = 0U;
    // The double solve: the fit is written as the track.
    const auto fit = joinedFit<ExactScalar>(parameters[tracks.iteration[inner]], *frame, *geometry, propagator, tracks, inner, outer, rows, count);
    // Of the two tracks' added rows those at the joined one's ends.
    const auto inward = tracks.addedInward[inner];
    const auto outward = tracks.addedOutward[outer];
    writeFit(tracks, choice.partner, fit, rows, count, trackTimeBox(frame->measurements(), rows.index, count));
    tracks.addedInward[choice.partner] = inward;
    tracks.addedOutward[choice.partner] = outward;
  }
};

} // namespace join

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
template <DetectorLayout Det>
class TrackJoin
{
 public:
  static constexpr auto kLayerCount = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  using Tracks = TrackRefit<Det>::Tracks;
  using Pairs = StageOutput<join::PairCandidate::template RecordT>;

  /// On \a arena, the tracker's.
  explicit TrackJoin(detail::TaskArena& arena) : mStage(arena) {}

  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mMemoryPool = std::move(pool);
    mStage.setMemoryPool(mMemoryPool);
    mPairs.setMemoryPool(mMemoryPool);
    clearStorage();
  }
  void clearStorage() noexcept
  {
    mStage.releaseStorage();
    mPairs.clearStorage();
    deepVectorClear(mMemoryPool.get(), mListed, mKeys, mEndRows, mEndTracks, mStartRows, mStartTracks, mScores, mChoices, mJoined, mChanged);
  }

  /// The join of \a tracks' pieces from \a trackOffset on to the tracks
  /// before it, each with its own iteration's \a parameters (every
  /// iteration's), each layer's candidates bound by \a maxCandidateWidthPS:
  /// the earlier tracks rewritten, the pieces joined listed (`joined`,
  /// offsets from \a trackOffset, ascending) for the caller to drop, the
  /// earlier tracks changed listed (`changed`, ascending). \a forEach(n, body)
  /// runs body(i) for every i below n; \a chunk is the pairs' stage's chunk.
  template <typename ForEach>
  [[nodiscard]] StageStatus run(ForEach forEach, std::uint32_t chunk, const IterationParameters<Det>* parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, Tracks& tracks, std::uint32_t trackOffset, std::span<const std::uint32_t, kLayerCount> maxCandidateWidthPS)
  {
    const auto view = tracks.view();
    using View = std::remove_const_t<decltype(view)>;
    const auto size = static_cast<std::uint32_t>(tracks.size());
    const auto status = choose(forEach, chunk, parameters, frame, geometry, propagator, view, size, trackOffset, maxCandidateWidthPS);
    if (status != StageStatus::kComplete) {
      return status;
    }
    return guardOutOfMemory([&] {
      const auto joined = static_cast<std::uint32_t>(mJoined.size());
      // The joined tracks, written over the earlier ones.
      forEach(joined, join::Apply<Det, View>{.parameters = parameters, .frame = &frame, .geometry = &geometry, .propagator = propagator, .tracks = view, .trackOffset = trackOffset, .choices = mChoices.data(), .joined = mJoined.data()});
      resizeBoundedVector(mChanged, joined, mMemoryPool.get());
      for (std::uint32_t i = 0; i < joined; ++i) {
        mChanged[i] = mChoices[mJoined[i]].partner;
      }
      std::ranges::sort(mChanged);
      return StageStatus::kComplete;
    });
  }

  /// The join's decisions on the tracks of \a view (\a size of them), as
  /// `run` takes them before it applies them: each piece's pairs (`pairs`),
  /// their scores (`scores`), each piece's pair of the least score
  /// (`choices`) and the pieces that won their earlier track (`joined`).
  template <typename ForEach, typename View>
  [[nodiscard]] StageStatus choose(ForEach forEach, std::uint32_t chunk, const IterationParameters<Det>* parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, View view, std::uint32_t size, std::uint32_t trackOffset, std::span<const std::uint32_t, kLayerCount> maxCandidateWidthPS)
  {
    return guardOutOfMemory([&] {
      const auto pieces = size - trackOffset;
      resizeBoundedVector(mJoined, 0U, mMemoryPool.get());
      resizeBoundedVector(mChanged, 0U, mMemoryPool.get());
      if (trackOffset == 0U || pieces == 0U) {
        return StageStatus::kComplete;
      }
      // The earlier tracks' ends and starts, by row, then track: each a key
      // of the row above the track, sorted, then split.
      host_algorithms::compactIndices(forEach, trackOffset, chunk, HasRows{.status = view.status, .count = view.count}, mListed);
      const auto ends = static_cast<std::uint32_t>(mListed.size());
      resizeBoundedVector(mKeys, ends, mMemoryPool.get());
      resizeBoundedVector(mEndRows, ends, mMemoryPool.get());
      resizeBoundedVector(mEndTracks, ends, mMemoryPool.get());
      resizeBoundedVector(mStartRows, ends, mMemoryPool.get());
      resizeBoundedVector(mStartTracks, ends, mMemoryPool.get());
      for (const bool outermost : {true, false}) {
        forEach(ends, [&](std::uint32_t at) {
          const auto track = mListed[at];
          const std::uint64_t row = view.clusters[track].index[outermost ? view.count[track] - 1U : 0U];
          mKeys[at] = (row << 32U) | track;
        });
        mStage.sortKeys(std::span<std::uint64_t>{mKeys});
        auto& rows = outermost ? mEndRows : mStartRows;
        auto& listedTracks = outermost ? mEndTracks : mStartTracks;
        forEach(ends, [&](std::uint32_t at) {
          rows[at] = static_cast<std::uint32_t>(mKeys[at] >> 32U);
          listedTracks[at] = static_cast<std::uint32_t>(mKeys[at]);
        });
      }
      // Each piece's pairs, their scores, its pair of the least score.
      mPairs.prepare(pieces);
      const auto status = mStage.run(mPairs, chunk, join::Find<Det, View>{.parameters = parameters, .frame = &frame, .geometry = &geometry, .propagator = propagator, .tracks = view, .trackOffset = trackOffset, .endRows = mEndRows.data(), .endTracks = mEndTracks.data(), .startRows = mStartRows.data(), .startTracks = mStartTracks.data(), .endCount = ends, .maxCandidateWidthPS = maxCandidateWidthPS.data()});
      if (status != StageStatus::kComplete) {
        return status;
      }
      const auto pairs = std::as_const(mPairs).view();
      const auto total = mPairs.size();
      resizeBoundedVector(mScores, total, mMemoryPool.get());
      forEach(total, join::Score<Det, View>{.parameters = parameters, .frame = &frame, .geometry = &geometry, .propagator = propagator, .tracks = view, .trackOffset = trackOffset, .pieces = pairs.piece, .partners = pairs.partner, .pieceInner = pairs.pieceInner, .scores = mScores.data()});
      resizeBoundedVector(mChoices, pieces, mMemoryPool.get());
      forEach(pieces, join::Pick{.offsets = mPairs.offsets().data(), .partners = pairs.partner, .pieceInner = pairs.pieceInner, .scores = mScores.data(), .choices = mChoices.data()});
      // Each earlier track the piece of the least score that chose it, ties
      // by the piece.
      const Chose<join::Choice, &join::Choice::partner> chose{.choices = mChoices.data()};
      host_algorithms::firstPerKey(pieces, chose, [&](std::uint32_t at) { return choiceKey<false>(mChoices[at].partner, mChoices[at].score); }, mJoined);
      std::ranges::sort(mJoined);
      return StageStatus::kComplete;
    });
  }

  /// The last decisions' pairs, each piece's from its offset in the stage's.
  [[nodiscard]] const Pairs& pairs() const { return mPairs; }
  /// Their scores, one per pair.
  [[nodiscard]] std::span<const Scalar> scores() const { return mScores; }
  /// Each piece's choice.
  [[nodiscard]] std::span<const join::Choice> choices() const { return mChoices; }

  /// The last run's joined pieces, offsets from its trackOffset, ascending.
  [[nodiscard]] std::span<const std::uint32_t> joined() const { return mJoined; }
  /// The last run's earlier tracks that took a piece, ascending.
  [[nodiscard]] std::span<const std::uint32_t> changed() const { return mChanged; }

 private:
  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  CpuStage<join::PairCandidate::template RecordT> mStage;
  Pairs mPairs;                            ///< each piece's pairs past the tests without a fit
  BoundedVector<std::uint32_t> mListed;    ///< the earlier tracks with rows, ascending
  BoundedVector<std::uint64_t> mKeys;      ///< their ends (or starts) above their tracks
  BoundedVector<std::uint32_t> mEndRows;   ///< each earlier track's outermost row, by row then track
  BoundedVector<std::uint32_t> mEndTracks; ///< and its track
  BoundedVector<std::uint32_t> mStartRows; ///< each earlier track's innermost row, by row then track
  BoundedVector<std::uint32_t> mStartTracks;
  BoundedVector<Scalar> mScores;        ///< per pair
  BoundedVector<join::Choice> mChoices; ///< per piece
  BoundedVector<std::uint32_t> mJoined;
  BoundedVector<std::uint32_t> mChanged;
};
#endif

} // namespace o2::gtrk

#endif

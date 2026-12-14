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

/// \file InactiveMatch.h
/// \brief After the last iteration, an inactive layer's row (ALICE 3's TOF)
///        matched to a track that ends before the layer, where the row is
///        more likely the track's than a chance one.
///
/// A track's walk ends at the first layer whose own row it refuses; its
/// inactive layers' rows further out stay free. After the last iteration,
/// each track predicts from its outward state every inactive layer beyond it
/// that it holds no row on; the free rows of that layer in the window of its
/// own iteration's gate, within its time box, are its candidates. A
/// candidate's likelihood ratio compares the density of the track's
/// prediction at the row -- exp(-chi2 / 2) / (2 pi sqrt(det S)), S the
/// update's innovation covariance -- with the density of rows there by
/// chance: the free rows of the layer on the candidate's sensor within the
/// track's time box over the sensor's area. A candidate with a ratio above
/// one is more likely the track's own row than a chance row; the track
/// takes the one of largest ratio per layer, and a row two tracks want goes
/// to the larger ratio (ties by the track's index).
///
/// The match does not enter the track's fit: the store holds it as a
/// reference of its own role (`ReferenceRole::kMatch`) after the track's
/// rows, and the row is marked used.
///
/// The per-track work is the element functor `match::Choose`; the
/// arbitration reads its outputs.

#ifndef GTRK_TRACKING_INACTIVEMATCH_H_
#define GTRK_TRACKING_INACTIVEMATCH_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/ElementFunctors.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackRefit.h"

#include "GPUCommonAlgorithmCore.h"
#include "GPUCommonMath.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Base/HostAlgorithms.h"

#include <memory>
#endif

namespace o2::gtrk
{

namespace match
{

/// How many inactive layers \a Det has: a track's choices per layer.
template <DetectorLayout Det>
inline constexpr auto kInactiveCount = static_cast<std::uint32_t>(std::popcount(Detector<Det>::inactiveLayers));

/// A track's choice on one inactive layer: the row, its likelihood ratio, and
/// the squared distance from the track's outward state to the layer's
/// crossing (the order of the matches along the track).
struct Choice {
  std::uint32_t row = kNoIndex;
  Scalar ratio = 0.F;
  Scalar distance2 = 0.F;
};

/// Whether the match of \a track, \a distance2 from its outward state
/// (`Choice`), comes before that of \a otherTrack at \a otherDistance2 in
/// the store's order: by track, then along it.
[[nodiscard]] inline bool matchBefore(std::uint32_t track, Scalar distance2, std::uint32_t otherTrack, Scalar otherDistance2)
{
  return track != otherTrack ? track < otherTrack : distance2 < otherDistance2;
}

/// Whether a row is free and on an inactive layer: a match's chance rows.
template <DetectorLayout Det>
struct FreeInactive {
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  const std::uint8_t* used = nullptr;
  [[nodiscard]] GPUhdi() bool operator()(std::uint32_t row) const { return used[row] == kFree && Detector<Det>::isInactiveLayer(geometry->surface(frame->measurements().surface[row]).layer); }
};

/// The free rows of the inactive layers per sensor, in box-start order:
/// sensor s's from `begin[s]` to `begin[s + 1]` of `rows`, their box starts
/// in `startPS`.
struct SensorRows {
  const std::uint32_t* begin = nullptr;
  const std::uint32_t* rows = nullptr;
  const std::uint32_t* startPS = nullptr;
  std::uint32_t sensors = 0U;
};

/// How many of \a sensor's free rows in \a table have a box compatible with
/// \a box, theirs at most \a maxWidthPS wide.
template <typename Columns>
[[nodiscard]] GPUhdi() std::uint32_t inTime(const SensorRows& table, const Columns& measurements, std::uint32_t sensor, const TimeEstPS& box, std::uint32_t maxWidthPS)
{
  if (sensor >= table.sensors) {
    return 0U;
  }
  // The first start that can reach the box: after box.lower() - maxWidthPS.
  const auto earliest = static_cast<std::int64_t>(box.lower()) - static_cast<std::int64_t>(maxWidthPS);
  const auto first = o2::gpu::CAAlgo::partitionPoint(table.begin[sensor], table.begin[sensor + 1U] - table.begin[sensor], [&](std::uint32_t at) { return std::int64_t{table.startPS[at]} <= earliest; });
  std::uint32_t count = 0U;
  for (std::uint32_t at = first; at < table.begin[sensor + 1U] && table.startPS[at] < box.upper(); ++at) {
    count += box.isCompatible(timeBoxAt(measurements, table.rows[at])) ? 1U : 0U;
  }
  return count;
}

/// Per track: on every inactive layer beyond it that it holds no row on, the
/// candidate of largest likelihood ratio above one, into \a choices
/// (`kInactiveCount` per track, in the layers' order).
template <DetectorLayout Det, typename Tracks>
struct Choose {
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  const IterationParameters<Det>* iterations = nullptr; ///< every iteration's, the track's own read
  const TimeFrame<Det>* timeFrame = nullptr;
  const TrackingGeometry<Det>* trackingGeometry = nullptr;
  Propagator propagator;
  Tracks tracks;
  const std::uint8_t* used = nullptr;
  const std::uint32_t* maxCandidateWidthPS = nullptr;
  SensorRows freeRows;
  Choice* choices = nullptr;

  GPUhdi() void operator()(std::uint32_t track) const
  {
    Choice* mine = choices + (track * kInactiveCount<Det>);
    for (std::uint32_t k = 0; k < kInactiveCount<Det>; ++k) {
      mine[k] = Choice{};
    }
    const auto n = static_cast<std::uint32_t>(tracks.count[track]);
    if (tracks.status[track] != PropagationStatus::kOk || n == 0U) {
      return;
    }
    const auto& parameters = iterations[tracks.iteration[track]];
    const auto& frame = *timeFrame;
    const auto& geometry = *trackingGeometry;
    const auto& measurements = frame.measurements();
    const auto held = rowLayers(measurements, geometry, tracks.clusters[track].index, n);
    const follow::StepContext<Det> context{.parameters = &parameters, .frame = timeFrame, .geometry = trackingGeometry, .propagator = &propagator, .used = used};
    const BoundTrackState& state = tracks.outwardState[track];
    const auto& from = geometry.planeOf(state);
    Scalar here[3]{};
    surfaceToGlobal(from, state.loc0(), state.loc1(), here);
    const TimeEstPS box{.start = tracks.timePS[track], .width = tracks.widthPS[track]};
    const auto factors = factorCovariance(state.cov);
    std::uint32_t slot = 0U;
    for (std::uint64_t left = Detector<Det>::inactiveLayers; left != 0U; left &= left - 1U, ++slot) {
      const auto layer = static_cast<LayerID>(o2::gpu::CAMath::Ctz64(left));
      if (((held >> layer) & 1U) != 0U) {
        continue;
      }
      const auto prediction = predictLayerCrossing(propagator, parameters, from, state, layer, PropagationDirection::kForward);
      if (prediction.status != PropagationStatus::kOk) {
        continue;
      }
      CandidateWindow window = follow::openWindow(parameters, layer, prediction, box, maxCandidateWidthPS[layer]);
      detail::StepMaterial traversed;
      if (!follow::predictedWindow(propagator, parameters, geometry, detail::LinkSteps{}, state, factors, layer, PropagationDirection::kForward, prediction, window, nullptr, &traversed)) {
        continue;
      }
      Choice best;
      follow::visitInline<true, false, false>(
        context, state, factors, 0.F, 0.F, layer, PropagationDirection::kForward, window, traversed, 0U, WorkCounter::kFollowUpdates, SoloGroup{}, [](std::uint32_t /*row*/, StepOutcome /*outcome*/, Scalar /*chi2*/) {},
        [&](const follow::DensityChild& candidate) {
          if (candidate.row == ClusterList<kMaxClusters>::kNoCluster || !(candidate.determinant > 0.F)) {
            return;
          }
          const auto sensor = measurements.surface[candidate.row];
          const auto& bounds = geometry.surface(sensor).bounds;
          // Itself among them: at least one.
          const auto chance = o2::gpu::CAMath::Max(inTime(freeRows, measurements, sensor, box, maxCandidateWidthPS[layer]), 1U);
          const Scalar density = static_cast<Scalar>(chance) / (4.F * bounds.halfX * bounds.halfY);
          if (follow::gaussianBelow(candidate.chi2, candidate.determinant, 0.F, density)) {
            return;
          }
          const Scalar ratio = expOf(-0.5F * candidate.chi2) / (2.F * kPi<Scalar> * sqrtOf(candidate.determinant) * density);
          if (best.row == kNoIndex || ratio > best.ratio) {
            best = {.row = candidate.row, .ratio = ratio};
          }
        });
      if (best.row == kNoIndex) {
        continue;
      }
      Scalar point[3]{};
      follow::crossingPoint(parameters, layer, prediction, point);
      best.distance2 = ((point[0] - here[0]) * (point[0] - here[0])) + ((point[1] - here[1]) * (point[1] - here[1])) + ((point[2] - here[2]) * (point[2] - here[2]));
      mine[slot] = best;
    }
  }
};

} // namespace match

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
/// The match of the inactive layers' rows to the tracks after the last
/// iteration (see the file's comment).
template <DetectorLayout Det>
class InactiveMatch
{
 public:
  static constexpr auto kLayerCount = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  static constexpr std::uint32_t kSlots = match::kInactiveCount<Det>;
  using Tracks = TrackRefit<Det>::Tracks;

  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mMemoryPool = std::move(pool);
    clearStorage();
  }
  void clearStorage() noexcept { deepVectorClear(mMemoryPool.get(), mBegin, mRows, mStarts, mChoices, mOrder, mMatched); }

  /// The match for every track of \a tracks, each with its own iteration's
  /// parameters (\a iterations), the \a used mask, each layer's candidates
  /// bound by \a maxCandidateWidthPS: the matches (`matched`), their rows
  /// marked used.
  template <typename ForEach>
  [[nodiscard]] StageStatus run(ForEach forEach, const IterationParameters<Det>* iterations, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, const Tracks& tracks, std::span<std::uint8_t> used, std::span<const std::uint32_t, kLayerCount> maxCandidateWidthPS)
  {
    if constexpr (Detector<Det>::inactiveLayers == 0U) {
      resizeBoundedVector(mMatched, 0U, mMemoryPool.get());
      return StageStatus::kComplete;
    } else {
      return guardOutOfMemory([&] {
        const auto& measurements = frame.measurements();
        const auto rowCount = static_cast<std::uint32_t>(used.size());
        // The free rows of the inactive layers per sensor, by box start.
        constexpr auto sensors = static_cast<std::uint32_t>(Det::nSensors);
        const match::FreeInactive<Det> isFree{.frame = &frame, .geometry = &geometry, .used = used.data()};
        std::uint32_t freeRows = 0U;
        for (std::uint32_t row = 0; row < rowCount; ++row) {
          freeRows += isFree(row) ? 1U : 0U;
        }
        resizeBoundedVector(mBegin, std::size_t{sensors} + 1U, mMemoryPool.get());
        std::ranges::fill(mBegin, 0U);
        resizeBoundedVector(mRows, freeRows, mMemoryPool.get());
        resizeBoundedVector(mStarts, freeRows, mMemoryPool.get());
        for (std::uint32_t row = 0, at = 0; row < rowCount; ++row) {
          if (isFree(row)) {
            ++mBegin[measurements.surface[row] + 1U];
            mRows[at++] = row;
          }
        }
        for (std::uint32_t s = 0; s < sensors; ++s) {
          mBegin[s + 1U] += mBegin[s];
        }
        std::stable_sort(mRows.begin(), mRows.end(), [&](std::uint32_t a, std::uint32_t b) {
          const auto sa = measurements.surface[a];
          const auto sb = measurements.surface[b];
          return sa != sb ? sa < sb : measurements.timePS[a] < measurements.timePS[b];
        });
        for (std::uint32_t at = 0; at < freeRows; ++at) {
          mStarts[at] = measurements.timePS[mRows[at]];
        }
        const match::SensorRows table{.begin = mBegin.data(), .rows = mRows.data(), .startPS = mStarts.data(), .sensors = sensors};
        // Each track's choices.
        const auto count = tracks.size();
        resizeBoundedVector(mChoices, std::size_t{count} * kSlots, mMemoryPool.get());
        const auto view = tracks.view();
        forEach(count, match::Choose<Det, std::remove_const_t<decltype(view)>>{.iterations = iterations, .timeFrame = &frame, .trackingGeometry = &geometry, .propagator = propagator, .tracks = view, .used = used.data(), .maxCandidateWidthPS = maxCandidateWidthPS.data(), .freeRows = table, .choices = mChoices.data()});
        // A row two tracks want to the larger ratio, ties by the track.
        const Chose<match::Choice, &match::Choice::row> chose{.choices = mChoices.data()};
        host_algorithms::firstPerKey(static_cast<std::uint32_t>(mChoices.size()), chose, [&](std::uint32_t at) { return choiceKey<true>(mChoices[at].row, mChoices[at].ratio); }, mOrder);
        const auto kept = static_cast<std::uint32_t>(mOrder.size());
        std::ranges::sort(mOrder, [&](std::uint32_t a, std::uint32_t b) { return match::matchBefore(a / kSlots, mChoices[a].distance2, b / kSlots, mChoices[b].distance2); });
        resizeBoundedVector(mMatched, kept, mMemoryPool.get());
        for (std::uint32_t i = 0; i < kept; ++i) {
          const auto& choice = mChoices[mOrder[i]];
          mMatched[i] = {.track = mOrder[i] / kSlots, .row = choice.row};
          used[choice.row] = kExclusive;
        }
        return StageStatus::kComplete;
      });
    }
  }

  /// The last run's matches, by track, then along the track.
  [[nodiscard]] std::span<const TrackRow> matched() const { return mMatched; }

 private:
  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  BoundedVector<std::uint32_t> mBegin;  ///< per sensor, its first free row in `mRows`
  BoundedVector<std::uint32_t> mRows;   ///< the inactive layers' free rows, by sensor and box start
  BoundedVector<std::uint32_t> mStarts; ///< their box starts
  BoundedVector<match::Choice> mChoices;
  BoundedVector<std::uint32_t> mOrder;
  BoundedVector<TrackRow> mMatched;
};
#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_INACTIVEMATCH_H_

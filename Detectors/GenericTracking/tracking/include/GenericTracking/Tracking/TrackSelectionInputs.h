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

/// \file TrackSelectionInputs.h
/// \brief What the selection's trained score (`TrackSelectionModel`) reads of a
///        record: its fit, its place in the quality order, its competition for
///        its rows, and on each layer its cluster's size beside the direction
///        it is crossed in.
///
/// The competition is taken row by row: how many other records hold the row,
/// how many of them are longer, how many come earlier in the quality order.
/// Every row's holders are walked once, in that order, so the cost is that of
/// sorting the records' rows, whatever the number of records on one row.

#ifndef GTRK_TRACKING_TRACKSELECTIONINPUTS_H_
#define GTRK_TRACKING_TRACKSELECTIONINPUTS_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "GPUCommonMath.h"

#include <cstddef>
#include <cstdint>
#include <span>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/Profile.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"

#include <algorithm>
#include <memory>
#include <vector>
#endif

namespace o2::gtrk
{

/// A record's inputs in the model's order. The model centres and scales them
/// and takes the long-tailed ones by their logarithm itself.
enum TrackSelectionInput : std::uint8_t {
  kInputChi2PerDof,
  kInputPt, ///< [GeV]
  kInputRelErrQOverP,
  kInputRowHolders, ///< the other records holding its rows, summed over them
  kInputRowLonger,  ///< the longer ones of them
  kInputRowBetter,  ///< those earlier in the quality order
  kInputCount,
  kInputKinks, ///< with the kink allowance taken
  kInputAbsEta,
  kInputRankFraction,  ///< its place in the quality order, 0 the best
  kInputLongestOther,  ///< the clusters of the longest other record on a row
  kInputContestedRows, ///< its rows held by an earlier record too
  kInputFirstLayer     ///< from here `TrackSelectionLayerInput`'s, each one for every layer
};

/// What the model reads of each layer; all 0 on a layer without a row.
enum TrackSelectionLayerInput : std::uint8_t {
  kLayerHasRow,     ///< 1 with a row there
  kLayerRowSpan,    ///< the row's cluster's span in pixel rows
  kLayerColumnSpan, ///< and in columns
  kLayerAlongLoc0,  ///< `track_selection::Crossing`'s
  kLayerAlongLoc1,
  kNLayerInputs
};

template <DetectorLayout Det>
inline constexpr std::uint32_t kNTrackSelectionInputs = kInputFirstLayer + (kNLayerInputs * static_cast<std::uint32_t>(Detector<Det>::nLayers));

namespace track_selection
{

/// One row of a record among the row's holders in the quality order.
struct RowPlace {
  std::uint32_t others = 0U;
  std::uint32_t longer = 0U;
  std::uint32_t better = 0U;
  std::uint32_t longestOther = 0U; ///< its clusters, 0 without another holder
};

/// The record at \a rank holding \a row at its \a position, as a key: sorted,
/// the keys have every row's holders together, in the quality order.
template <std::size_t K>
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint64_t holderKey(std::uint32_t row, std::uint32_t rank, std::uint32_t position)
{
  return (std::uint64_t{row} << 32U) | std::uint64_t{(rank * static_cast<std::uint32_t>(K)) + position};
}
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint32_t holderRow(std::uint64_t key) { return static_cast<std::uint32_t>(key >> 32U); }
/// The holder's rank and position, as rank * K + position.
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint32_t holderEntry(std::uint64_t key) { return static_cast<std::uint32_t>(key); }
template <std::size_t K>
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint32_t holderRank(std::uint64_t key)
{
  return holderEntry(key) / static_cast<std::uint32_t>(K);
}

/// The place of the holder \a at of the row whose holders are \a keys
/// [\a begin, \a end), those with its clusters from \a sameLength on, into
/// \a places at its rank and position. \a count gives a rank's clusters, which
/// the quality order has descending.
template <std::size_t K, typename Count>
GPUhdi() GPUAlwaysInline() void placeHolder(const std::uint64_t* keys, std::uint32_t at, std::uint32_t begin, std::uint32_t sameLength, std::uint32_t end, const Count& count, RowPlace* places)
{
  const std::uint32_t firstOther = at == begin ? begin + 1U : begin;
  places[holderEntry(keys[at])] = {.others = end - begin - 1U, .longer = sameLength - begin, .better = at - begin, .longestOther = firstOther < end ? count(holderRank<K>(keys[firstOther])) : 0U};
}

/// Every holder of the row whose holders are \a keys [\a begin, \a end)
/// (`placeHolder`).
template <std::size_t K, typename Count>
void placeHolders(const std::uint64_t* keys, std::uint32_t begin, std::uint32_t end, const Count& count, RowPlace* places)
{
  std::uint32_t sameLength = begin;
  for (std::uint32_t at = begin; at < end; ++at) {
    if (count(holderRank<K>(keys[at])) != count(holderRank<K>(keys[sameLength]))) {
      sameLength = at;
    }
    placeHolder<K>(keys, at, begin, sameLength, end, count, places);
  }
}

/// How a track crosses a row's sensor: its direction's parts along the sensor's
/// local axes, over its length.
struct Crossing {
  /// Across the pixel rows, positive where the track goes that way towards the
  /// side the normal points to: the charge drifts sideways in the field, so a
  /// cluster's width depends on the sign.
  Scalar loc0 = 0.F;
  Scalar loc1 = 0.F; ///< along the columns, without its sign
};

/// The crossing at \a position of the track of \a count rows \a rows, innermost
/// first, along the chord between the rows on either side of it (at an end,
/// from the row to its one neighbour): the selection has no fitted state there.
template <DetectorLayout Det, typename Columns>
[[nodiscard]] GPUhdi() Crossing crossingAt(const std::uint32_t* rows, std::uint32_t count, std::uint32_t position, const Columns& columns, const TrackingGeometry<Det>& geometry)
{
  using o2::gpu::CAMath;
  const std::uint32_t from = rows[position == 0U ? 0U : position - 1U];
  const std::uint32_t to = rows[CAMath::Min(position + 1U, count - 1U)];
  const std::uint32_t row = rows[position];
  const Scalar chord[3] = {columns.x[to] - columns.x[from], columns.y[to] - columns.y[from], columns.z[to] - columns.z[from]};
  const Scalar point[3] = {columns.x[row], columns.y[row], columns.z[row]};
  const auto& plane = geometry.planeAt(columns.surface[row], point);
  const Scalar length = CAMath::Sqrt(dotOf(chord, chord));
  const Scalar loc0 = dotOf(chord, plane.axis0) / length;
  return {.loc0 = dotOf(chord, plane.normal) < 0.F ? -loc0 : loc0, .loc1 = CAMath::Abs(dotOf(chord, plane.axis1)) / length};
}

/// What the networks read of a track's state.
struct StateInputs {
  Scalar pt = 0.F; ///< [GeV]
  Scalar relErrQOverP = 0.F;
  Scalar absEta = 0.F;
  Scalar sinTheta = 0.F;
};

[[nodiscard]] GPUhdi() StateInputs stateInputs(const BoundTrackState& state)
{
  using o2::gpu::CAMath;
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  sincosOf(state.theta(), sinTheta, cosTheta);
  const Scalar absQOverP = CAMath::Abs(state.qOverP());
  return {.pt = absQOverP > 0.F ? CAMath::Abs(sinTheta) / absQOverP : 0.F,
          .relErrQOverP = absQOverP > 0.F ? CAMath::Sqrt(CAMath::Max(state.variance(kQOverP), 0.F)) / absQOverP : 0.F,
          .absEta = logOf((1.F + CAMath::Abs(cosTheta)) / CAMath::Abs(sinTheta)),
          .sinTheta = sinTheta};
}

/// The inputs of record \a record of \a records, at \a rank of \a nRanked in
/// the quality order, into \a inputs; \a places its rows' places.
template <DetectorLayout Det, typename Records>
GPUhdi() void fillInputs(const Records& records, std::uint32_t record, std::uint32_t rank, std::uint32_t nRanked, const RowPlace* places, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, float* inputs)
{
  using o2::gpu::CAMath;
  const std::uint32_t count = records.count[record];
  const auto state = stateInputs(records.outwardState[record]);
  // The state's five parameters less than the clusters' two coordinates each.
  const std::int32_t dof = CAMath::Max((2 * static_cast<std::int32_t>(count)) - 5, 1);
  inputs[kInputChi2PerDof] = records.chi2[record] / static_cast<Scalar>(dof);
  inputs[kInputPt] = state.pt;
  inputs[kInputRelErrQOverP] = state.relErrQOverP;
  inputs[kInputCount] = static_cast<float>(count);
  inputs[kInputKinks] = static_cast<float>(records.kinks[record] + records.allowance[record]);
  inputs[kInputAbsEta] = state.absEta;
  inputs[kInputRankFraction] = static_cast<float>(rank) / static_cast<float>(nRanked);
  for (std::uint32_t input = kInputFirstLayer; input < kNTrackSelectionInputs<Det>; ++input) {
    inputs[input] = 0.F;
  }
  const auto& measurements = frame.measurements();
  const auto* rows = records.clusters[record].index;
  RowPlace sum;
  std::uint32_t contested = 0U;
  for (std::uint32_t position = 0; position < count; ++position) {
    const RowPlace& place = places[position];
    sum.others += place.others;
    sum.longer += place.longer;
    sum.better += place.better;
    sum.longestOther = CAMath::Max(sum.longestOther, place.longestOther);
    contested += place.better != 0U ? 1U : 0U;
    const std::uint32_t row = rows[position];
    const auto crossing = crossingAt<Det>(rows, count, position, measurements, geometry);
    const auto layer = static_cast<std::uint32_t>(geometry.surface(measurements.surface[row]).layer);
    constexpr auto kLayers = static_cast<std::uint32_t>(Detector<Det>::nLayers);
    const auto at = [layer](std::uint32_t input) { return kInputFirstLayer + (input * kLayers) + layer; };
    inputs[at(kLayerHasRow)] = 1.F;
    inputs[at(kLayerRowSpan)] = static_cast<float>(measurementRowSpan(measurements.spans[row]));
    inputs[at(kLayerColumnSpan)] = static_cast<float>(measurementColumnSpan(measurements.spans[row]));
    inputs[at(kLayerAlongLoc0)] = crossing.loc0;
    inputs[at(kLayerAlongLoc1)] = crossing.loc1;
  }
  inputs[kInputRowHolders] = static_cast<float>(sum.others);
  inputs[kInputRowLonger] = static_cast<float>(sum.longer);
  inputs[kInputRowBetter] = static_cast<float>(sum.better);
  inputs[kInputLongestOther] = static_cast<float>(sum.longestOther);
  inputs[kInputContestedRows] = static_cast<float>(contested);
}

} // namespace track_selection

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
/// The records a scoring task gives the model at once: enough that a call's
/// overhead is small beside its work. Independent of the thread count, so
/// that the scores are.
inline constexpr std::uint32_t kScoreBatch = 1024U;

/// The \a scores of \a ranked, records of \a records in the quality order, by
/// \a model. \a forEachTask(count, body) runs body(i) for i in [0, count), each
/// a task of its own, \a sortKeys sorts a span of integers; the working memory
/// from \a pool.
template <DetectorLayout Det, std::size_t K, typename Records, typename ForEachTask, typename SortKeys>
void scoreRecords(const TrackSelectionModel& model, const Records& records, std::span<const std::uint32_t> ranked, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const ForEachTask& forEachTask, const SortKeys& sortKeys, std::pmr::memory_resource* pool, std::span<float> scores)
{
  using Index = std::uint32_t;
  const auto nRanked = static_cast<Index>(ranked.size());
  const auto tasks = [](Index elements) { return (elements + kScoreBatch - 1U) / kScoreBatch; };
  BoundedVector<track_selection::RowPlace> places(std::pmr::polymorphic_allocator<track_selection::RowPlace>{pool});
  {
    const profile::Zone zone{profile::Phase::kTrackSelectionCompetition};
    BoundedVector<Index> offsets(std::pmr::polymorphic_allocator<Index>{pool});
    offsets.resize(std::size_t{nRanked} + 1U);
    for (Index rank = 0; rank < nRanked; ++rank) {
      offsets[rank + 1U] = offsets[rank] + records.count[ranked[rank]];
    }
    BoundedVector<std::uint64_t> keys(std::pmr::polymorphic_allocator<std::uint64_t>{pool});
    resizeBoundedVector(keys, offsets[nRanked]);
    resizeBoundedVector(places, std::size_t{nRanked} * K);
    forEachTask(tasks(nRanked), [&](Index task) {
      for (Index rank = task * kScoreBatch; rank < std::min((task + 1U) * kScoreBatch, nRanked); ++rank) {
        const Index record = ranked[rank];
        for (Index position = 0; position < records.count[record]; ++position) {
          keys[offsets[rank] + position] = track_selection::holderKey<K>(records.clusters[record].index[position], rank, position);
        }
      }
    });
    sortKeys(std::span<std::uint64_t>{keys});
    // A task walks the rows whose first holder is among its keys.
    const auto nKeys = static_cast<Index>(keys.size());
    const auto row = [&](Index at) { return track_selection::holderRow(keys[at]); };
    forEachTask(tasks(nKeys), [&](Index task) {
      const Index last = std::min((task + 1U) * kScoreBatch, nKeys);
      Index at = task * kScoreBatch;
      while (at != 0U && at < last && row(at) == row(at - 1U)) {
        ++at;
      }
      while (at < last) {
        Index end = at + 1U;
        while (end < nKeys && row(end) == row(at)) {
          ++end;
        }
        track_selection::placeHolders<K>(keys.data(), at, end, [&](Index rank) { return std::uint32_t{records.count[ranked[rank]]}; }, places.data());
        at = end;
      }
    });
  }
  const profile::Zone zone{profile::Phase::kTrackSelectionScore};
  forEachTask(tasks(nRanked), [&](Index task) {
    const Index first = task * kScoreBatch;
    const Index n = std::min(kScoreBatch, nRanked - first);
    std::vector<float> inputs(std::size_t{n} * kNTrackSelectionInputs<Det>);
    for (Index i = 0; i < n; ++i) {
      const Index rank = first + i;
      track_selection::fillInputs<Det>(records, ranked[rank], rank, nRanked, &places[rank * K], frame, geometry, &inputs[i * kNTrackSelectionInputs<Det>]);
    }
    model.score(inputs, scores.subspan(first, n));
  });
}
#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRACKSELECTIONINPUTS_H_

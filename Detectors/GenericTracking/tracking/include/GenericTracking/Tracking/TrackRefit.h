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

/// \file TrackRefit.h
/// \brief The refit of the selected tracks into the output record.
///
/// The candidate fit kept a road's chi2 and its outward pass's end state; a
/// selected track gets the fit's inward pass (`fitInward`) on its rows, and with it
/// its state and covariance on its innermost surface, the outward state taken
/// from the record. One element per
/// selected track, the output one record per element: nothing to scan.

#ifndef GTRK_TRACKING_TRACKREFIT_H_
#define GTRK_TRACKING_TRACKREFIT_H_

#include "GenericTracking/Base/Columns.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackSelection.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include <memlayout/wrapper.h>

#include <compare>
#include <cstddef>
#include <cstdint>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"

#include <memory>
#endif

namespace o2::gtrk
{

/// A track as the iteration outputs it: the inward pass's state on its
/// innermost surface, the outward pass's state on its outermost surface, its
/// time box `[timePS, timePS + widthPS)`, its
/// fit quality, and its measurement rows, innermost first. \a K is the
/// detector's longest chain.
template <std::size_t K>
struct TrackOf {
  template <template <class> class C>
  struct RecordT {
    // NOLINTNEXTLINE(readability-identifier-naming): the columns are named after the fields
    MEMLAYOUT_APPLY(RecordT, state, outwardState, timePS, widthPS, chi2, outwardChi2, ndf, status, clusters, count, iteration, addedOutward, addedInward, kinks, kinkCluster)
    C<BoundTrackState> state;
    C<BoundTrackState> outwardState;
    C<std::uint32_t> timePS;
    C<std::uint32_t> widthPS;
    C<Scalar> chi2;        ///< the inward pass's
    C<Scalar> outwardChi2; ///< the outward pass's, which `outwardState` ends
    C<std::int16_t> ndf;
    C<PropagationStatus> status; ///< the refit's: kOk, or why it failed
    C<ClusterList<K>> clusters;
    C<std::uint8_t> count;
    C<std::uint8_t> iteration; ///< the iteration that found it
    C<std::uint8_t> addedOutward;
    C<std::uint8_t> addedInward;
    C<std::uint8_t> kinks;       ///< the inward pass's
    C<std::uint8_t> kinkCluster; ///< its last kink's position in `clusters`; kNoKink without
  };
  static constexpr std::uint8_t kNoKink = 0xFFU;
};

/// Write \a fit of the rows \a clusters, \a count of them, as track \a track
/// of \a tracks with the time box \a box (`trackTimeBox`): every column but
/// the iteration and the clusters an extension added, which the caller knows
/// (and the outward chi2 after `fitInward`, which has none).
template <typename Tracks, std::size_t K>
GPUhdi() GPUAlwaysInline() void writeFit(const Tracks& tracks, std::uint32_t track, const TrackFitResult& fit, const ClusterList<K>& clusters, std::uint8_t count, const TimeEstPS& box)
{
  tracks.state[track] = fit.state;
  tracks.outwardState[track] = fit.outwardState;
  tracks.timePS[track] = box.start;
  tracks.widthPS[track] = box.width;
  tracks.chi2[track] = fit.chi2;
  tracks.outwardChi2[track] = fit.outwardChi2;
  tracks.ndf[track] = fit.ndf;
  tracks.status[track] = fit.status;
  tracks.clusters[track] = clusters;
  tracks.count[track] = count;
  tracks.kinks[track] = fit.kinks;
  tracks.kinkCluster[track] = fit.kinkMeasurement < 0 ? TrackOf<K>::kNoKink : static_cast<std::uint8_t>(fit.kinkMeasurement);
}

/// The \a count rows \a rows of \a frame, a track's, refitted on \a material
/// (`fitMeasurements`) in the plane solve \a Solve with a budget of \a kinks
/// kinks at \a parameters' kink gate: a rewrite of a track that keeps its own
/// kinks (and the join's one more).
template <typename Solve, DetectorLayout Det, typename Material>
[[nodiscard]] GPUhdi() TrackFitResult refitRows(const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, const Material& material, const std::uint32_t* rows, std::uint32_t count, std::uint32_t kinks)
{
  const KinkBudget budget{.max = static_cast<std::int32_t>(kinks), .gate = parameters.kinkChi2Min};
  return fitMeasurements<Solve>(propagator, geometry, material, RowChain<Det>{.frame = &frame, .rows = rows}, static_cast<std::int32_t>(count), budget);
}

/// The \a count rows of \a rows with \a row inserted at the place \a at.
template <std::size_t K>
[[nodiscard]] GPUhdi() ClusterList<K> withRowAt(const ClusterList<K>& rows, std::uint32_t count, std::uint32_t at, std::uint32_t row)
{
  ClusterList<K> with;
  for (std::uint32_t k = 0, j = 0; k <= count; ++k) {
    with.index[k] = k == at ? row : rows.index[j++];
  }
  return with;
}

/// The \a count rows of \a rows without the one at the place \a at.
template <std::size_t K>
[[nodiscard]] GPUhdi() ClusterList<K> withoutRowAt(const ClusterList<K>& rows, std::uint32_t count, std::uint32_t at)
{
  ClusterList<K> without;
  for (std::uint32_t k = 0; k < K; ++k) {
    without.index[k] = k + 1U < count ? rows.index[k < at ? k : k + 1U] : ClusterList<K>::kNoCluster;
  }
  return without;
}

/// The row just put at the place \a at of track \a track of \a tracks, whose
/// count holds it, counted among those added to the track: next to or among the
/// outward ones to them, among the inward ones to them, else to neither.
template <typename Tracks>
GPUhdi() void countAddedRow(const Tracks& tracks, std::uint32_t track, std::uint32_t at)
{
  if (at + tracks.addedOutward[track] + 1U >= tracks.count[track]) {
    tracks.addedOutward[track] = static_cast<std::uint8_t>(tracks.addedOutward[track] + 1U);
  } else if (at < tracks.addedInward[track]) {
    tracks.addedInward[track] = static_cast<std::uint8_t>(tracks.addedInward[track] + 1U);
  }
}

/// The layers of the \a count rows \a rows of \a measurements, a bit each.
template <typename Columns, DetectorLayout Det>
[[nodiscard]] GPUhdi() std::uint64_t rowLayers(const Columns& measurements, const TrackingGeometry<Det>& geometry, const std::uint32_t* rows, std::uint32_t count)
{
  std::uint64_t layers = 0U;
  for (std::uint32_t i = 0; i < count; ++i) {
    layers |= std::uint64_t{1} << geometry.surface(measurements.surface[rows[i]]).layer;
  }
  return layers;
}

/// A row a track holds outside its fit, as the store takes them, grouped by
/// track: an inactive layer's match (InactiveMatch.h), a looper leg
/// (LooperTag.h). Ordered by track, then row.
struct TrackRow {
  std::uint32_t track = 0U;
  std::uint32_t row = 0U;
  [[nodiscard]] auto operator<=>(const TrackRow&) const = default;
};

/// One element per selected record: the inward pass on its rows from the road
/// fit's outward state (`fitInward`), and the track's time from their boxes;
/// the pass may take the iteration's kinks. Its frame and geometry are
/// pointers, which may be a device's.
template <DetectorLayout Det>
class TrackRefitElement
{
 public:
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using View = ColumnsView<TrackOf<kMaxClusters>::template RecordT>;

  TrackRefitElement(const TimeFrame<Det>* frame, const TrackingGeometry<Det>* geometry, const Propagator& propagator, const ClusterList<kMaxClusters>* clusters, const std::uint8_t* count, const BoundTrackState* outward, const Scalar* outwardChi2, const std::uint32_t* selected, View tracks, std::uint32_t offset, std::uint8_t iteration, KinkBudget kinks)
    : mFrame(frame),
      mGeometry(geometry),
      mPropagator(propagator),
      mClusters(clusters),
      mCount(count),
      mOutward(outward),
      mOutwardChi2(outwardChi2),
      mSelected(selected),
      mTracks(tracks),
      mOffset(offset),
      mIteration(iteration),
      mKinks(kinks)
  {
  }

  GPUhdi() void operator()(std::uint32_t element) const
  {
    const std::uint32_t record = mSelected[element];
    const std::uint32_t track = mOffset + element;
    const auto& rows = mClusters[record];
    const std::uint8_t count = mCount[record];
    // The road fit ran the outward pass already and kept its end state. The
    // inward pass, on the link material as every fit: its state is the output,
    // hence the double solve.
    const auto fit = fitInward(mPropagator, *mGeometry, detail::LinkSteps{}, RowChain<Det>{.frame = mFrame, .rows = rows.index}, static_cast<std::int32_t>(count), mOutward[record], mKinks);
    writeFit(mTracks, track, fit, rows, count, trackTimeBox(mFrame->measurements(), rows.index, count));
    mTracks.outwardChi2[track] = mOutwardChi2[record];
    mTracks.iteration[track] = mIteration;
    mTracks.addedOutward[track] = 0U;
    mTracks.addedInward[track] = 0U;
  }

 private:
  const TimeFrame<Det>* mFrame = nullptr;
  const TrackingGeometry<Det>* mGeometry = nullptr;
  Propagator mPropagator;
  const ClusterList<kMaxClusters>* mClusters = nullptr;
  const std::uint8_t* mCount = nullptr;
  const BoundTrackState* mOutward = nullptr;
  const Scalar* mOutwardChi2 = nullptr; ///< the road fit's, whose end state `mOutward` is
  const std::uint32_t* mSelected = nullptr;
  View mTracks;
  std::uint32_t mOffset = 0U;
  std::uint8_t mIteration = 0U;
  KinkBudget mKinks;
};

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
/// Where the rows of each track begin in \a rows, which are ordered by track,
/// and after the last one their number, into \a begins.
template <typename Rows, typename Begins>
void trackBegins(const Rows& rows, Begins& begins)
{
  begins.clear();
  const auto count = static_cast<std::uint32_t>(rows.size());
  for (std::uint32_t i = 0; i < count; ++i) {
    if (i == 0U || rows[i].track != rows[i - 1U].track) {
      begins.push_back(i);
    }
  }
  begins.push_back(count);
}

/// The timeframe's tracks: each iteration's appended after the ones before,
/// one per selected record, in the selection's order, best first.
template <DetectorLayout Det>
class TrackRefit
{
 public:
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using Tracks = BoundedColumns<TrackOf<kMaxClusters>::template RecordT>;

  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mMemoryPool.swap(pool);
    clearStorage();
  }

  /// Start a timeframe: no tracks.
  void clear() { mTracks.resize(0U); }

  /// The tracks' storage back to the pool.
  void clearStorage() noexcept { mTracks.setMemoryResource(mMemoryPool.get()); }

  /// Refit \a selection's selected records, iteration \a iteration's, after
  /// the tracks already held. \a forEach(elements, body) runs body(element)
  /// for every element, serially or in parallel.
  template <typename ForEach>
  [[nodiscard]] StageStatus run(ForEach forEach, const GlobalTrackSelection<kMaxClusters>& selection, const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, std::uint8_t iteration)
  {
    return guardOutOfMemory([&] {
      const auto selected = selection.selected();
      const auto offset = mTracks.size();
      const auto count = static_cast<std::uint32_t>(selected.size());
      mTracks.resize(offset + count);
      const auto records = selection.records();
      const TrackRefitElement<Det> element{&frame, &geometry, propagator, records.clusters, records.count, records.outwardState, records.chi2, selected.data(), mTracks.view(), offset, iteration, kinkBudget(parameters)};
      forEach(count, element);
      return StageStatus::kComplete;
    });
  }

  [[nodiscard]] const Tracks& tracks() const { return mTracks; }
  [[nodiscard]] Tracks& tracks() { return mTracks; }
  [[nodiscard]] std::uint32_t size() const { return mTracks.size(); }

 private:
  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  Tracks mTracks;
};
#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRACKREFIT_H_

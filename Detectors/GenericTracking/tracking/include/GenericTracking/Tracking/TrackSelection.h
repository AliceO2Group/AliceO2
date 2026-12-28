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

/// \file TrackSelection.h
/// \brief An iteration's global greedy selection, in a form the host and a
///        device run alike.
///
/// The records of every slice are concatenated, deduplicated by their
/// cluster set and ranked by the quality order -- sorts of fixed-width keys,
/// radix sorts on a device -- and selected by rounds of bidding, which end
/// with exactly the result of the sequential greedy walk. The records and the
/// used mask stay where they are; only the flag "is any record still live"
/// crosses to the controller per round.
///
/// The used mask holds, per measurement row, free, shared (taken only at
/// positions among a track's `k` innermost) or exclusive. Two records
/// conflict when they have a common row at a position beyond the first `k` in
/// either of them.

#ifndef GTRK_TRACKING_TRACKSELECTION_H_
#define GTRK_TRACKING_TRACKSELECTION_H_

#include "GenericTracking/Base/Columns.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/StageOutput.h"

#include "GPUCommonMath.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#ifndef GPUCA_GPUCODE_COMPILEKERNELS
#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Base/HostAlgorithms.h"
#include "GenericTracking/Tracking/Profile.h"

#include <memory>
#include <optional>
#include <type_traits>
#endif

namespace o2::gtrk
{

namespace track_selection
{

/// Whether a record's cluster at \a position is shareable.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool shareable(std::uint32_t position, std::uint32_t sharedInnermost) { return position < sharedInnermost; }

/// Whether a record conflicts with the tracks already in \a mask.
template <std::size_t K>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool conflicts(const ClusterList<K>& clusters, std::uint32_t count, const std::uint8_t* mask, std::uint32_t sharedInnermost)
{
  for (std::uint32_t position = 0; position < count; ++position) {
    const std::uint8_t state = mask[clusters.index[position]];
    if (state == kExclusive || (state == kShared && !shareable(position, sharedInnermost))) {
      return true;
    }
  }
  return false;
}

/// The cluster set, sorted: the deduplication key.
template <std::size_t K>
[[nodiscard]] GPUhdi() GPUAlwaysInline() ClusterList<K> sortedKey(const ClusterList<K>& clusters, std::uint32_t count)
{
  ClusterList<K> key = clusters;
  insertionSort(key.index, count, [](std::uint32_t a, std::uint32_t b) { return a < b; });
  return key;
}

template <std::size_t K>
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::int32_t compareKeys(const ClusterList<K>& lhs, const ClusterList<K>& rhs)
{
  for (std::uint32_t i = 0; i < K; ++i) {
    if (lhs.index[i] != rhs.index[i]) {
      return lhs.index[i] < rhs.index[i] ? -1 : 1;
    }
  }
  return 0;
}

/// The width of `qualityKey` in bits.
inline constexpr std::int32_t kQualityKeyBits = 48;

/// The quality order's key: clusters descending, then the kinks -- freed
/// directions and the kink allowance taken alike -- ascending, then the
/// ranking score ascending in its own order, a negative one before zero
/// (`orderedBits`), over `kQualityKeyBits` bits; the cluster set breaks ties.
/// The road fit emits finite scores only (`passesSizes`).
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint64_t qualityKey(std::uint8_t count, std::uint8_t kinks, Scalar score)
{
  return (std::uint64_t{255U - count} << 40U) | (std::uint64_t{kinks} << 32U) | std::uint64_t{orderedBits(score)};
}

/// The quality key of record \a record of \a records (`qualityKey`).
template <typename Records, typename Index>
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint64_t qualityKeyOf(const Records& records, Index record)
{
  return qualityKey(records.count[record], static_cast<std::uint8_t>(records.kinks[record] + records.allowance[record]), records.score[record]);
}

/// Whether record \a record of \a records, a duplicate, is the record
/// \a other it duplicates -- the same count, kinks, allowance, chi2 and
/// score bits and clusters in their order: a record found by more than one
/// slice is the same record in each.
template <typename Records, typename Index>
[[nodiscard]] GPUhdi() bool sameRecord(const Records& records, Index record, Index other)
{
  return records.count[record] == records.count[other] && records.kinks[record] == records.kinks[other] && records.allowance[record] == records.allowance[other] && std::bit_cast<std::uint32_t>(records.chi2[record]) == std::bit_cast<std::uint32_t>(records.chi2[other]) && std::bit_cast<std::uint32_t>(records.score[record]) == std::bit_cast<std::uint32_t>(records.score[other]) && compareKeys(records.clusters[record], records.clusters[other]) == 0;
}

/// One element per rank: the rank arrays the rounds read -- the ranked
/// record's clusters and count, its priority (the best the highest), live and
/// not accepted.
template <std::size_t K>
struct RankFill {
  const ClusterList<K>* clusters = nullptr;
  const std::uint8_t* count = nullptr;
  const std::uint32_t* ranked = nullptr;
  std::uint32_t unique = 0U;
  ClusterList<K>* rankClusters = nullptr;
  std::uint8_t* rankCount = nullptr;
  std::uint32_t* priority = nullptr;
  std::uint8_t* live = nullptr;
  std::uint8_t* accepted = nullptr;

  GPUhdi() void operator()(std::uint32_t rank) const
  {
    const std::uint32_t record = ranked[rank];
    rankClusters[rank] = clusters[record];
    rankCount[rank] = count[record];
    priority[rank] = unique - rank;
    live[rank] = 1U;
    accepted[rank] = 0U;
  }
};

/// One element per live record: clear its clusters' bid slots.
template <std::size_t K>
struct BidReset {
  const ClusterList<K>* clusters = nullptr;
  const std::uint8_t* count = nullptr;
  const std::uint8_t* live = nullptr;
  std::uint32_t* slotAll = nullptr;
  std::uint32_t* slotExclusive = nullptr;

  GPUhdi() void operator()(std::uint32_t record) const
  {
    if (live[record] == 0U) {
      return;
    }
    for (std::uint32_t position = 0; position < count[record]; ++position) {
      slotAll[clusters[record].index[position]] = 0U;
      slotExclusive[clusters[record].index[position]] = 0U;
    }
  }
};

/// One element per live record: bid its priority on every cluster, and at an
/// exclusive position also on the exclusive users' slot.
template <std::size_t K>
struct Bid {
  const ClusterList<K>* clusters = nullptr;
  const std::uint8_t* count = nullptr;
  const std::uint8_t* live = nullptr;
  const std::uint32_t* priority = nullptr;
  std::uint32_t* slotAll = nullptr;
  std::uint32_t* slotExclusive = nullptr;
  std::uint32_t sharedInnermost = 0U;

  GPUdi() void operator()(std::uint32_t record) const
  {
    if (live[record] == 0U) {
      return;
    }
    for (std::uint32_t position = 0; position < count[record]; ++position) {
      const std::uint32_t row = clusters[record].index[position];
      o2::gpu::CAMath::AtomicMax(slotAll + row, priority[record]);
      if (!shareable(position, sharedInnermost)) {
        o2::gpu::CAMath::AtomicMax(slotExclusive + row, priority[record]);
      }
    }
  }
};

/// One element per live record: accepted if it wins every cluster -- holds
/// the maximum at an exclusive position, outbids every exclusive user at a
/// shareable one -- and then writes the mask. Two records accepted in one
/// round never conflict, so their writes never disagree.
template <std::size_t K>
struct Decide {
  const ClusterList<K>* clusters = nullptr;
  const std::uint8_t* count = nullptr;
  std::uint8_t* live = nullptr;
  std::uint8_t* accepted = nullptr;
  const std::uint32_t* priority = nullptr;
  const std::uint32_t* slotAll = nullptr;
  const std::uint32_t* slotExclusive = nullptr;
  std::uint8_t* mask = nullptr;
  std::uint32_t sharedInnermost = 0U;

  GPUhdi() void operator()(std::uint32_t record) const
  {
    if (live[record] == 0U) {
      return;
    }
    const std::uint32_t own = priority[record];
    for (std::uint32_t position = 0; position < count[record]; ++position) {
      const std::uint32_t row = clusters[record].index[position];
      const bool wins = shareable(position, sharedInnermost) ? slotExclusive[row] < own : slotAll[row] == own;
      if (!wins) {
        return;
      }
    }
    accepted[record] = 1U;
    live[record] = 0U;
    // Two accepted records sharing an innermost row store the same byte.
    for (std::uint32_t position = 0; position < count[record]; ++position) {
      o2::gpu::CAMath::AtomicStore(mask + clusters[record].index[position], static_cast<std::uint8_t>(shareable(position, sharedInnermost) ? kShared : kExclusive));
    }
  }
};

/// One element per live record: out if it conflicts with the mask; \a stillLive
/// raised otherwise.
template <std::size_t K>
struct Prune {
  const ClusterList<K>* clusters = nullptr;
  const std::uint8_t* count = nullptr;
  std::uint8_t* live = nullptr;
  const std::uint8_t* mask = nullptr;
  std::uint32_t sharedInnermost = 0U;
  std::uint32_t* stillLive = nullptr;

  GPUdi() void operator()(std::uint32_t record) const
  {
    if (live[record] == 0U) {
      return;
    }
    if (conflicts(clusters[record], count[record], mask, sharedInnermost)) {
      live[record] = 0U;
      return;
    }
    o2::gpu::CAMath::AtomicMax(stillLive, std::uint32_t{1U});
  }
};

} // namespace track_selection

/// The score below which the selection refuses a record. The model puts its own
/// cut there: what it keeps scores one half or more, and orders by the score.
inline constexpr float kMinTrackSelectionScore = 0.5F;

/// The scorer of a selection in the quality order: none.
struct NoScorer {};

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
/// One iteration's global selection over the records of every slice.
template <std::size_t K>
class GlobalTrackSelection
{
 public:
  using Records = StageOutput<TrackSelectionRecordOf<K>::template RecordT>;
  using Index = std::uint32_t;

  GlobalTrackSelection() = default;
  ~GlobalTrackSelection() = default;
  GlobalTrackSelection(const GlobalTrackSelection&) = delete;
  GlobalTrackSelection& operator=(const GlobalTrackSelection&) = delete;
  GlobalTrackSelection(GlobalTrackSelection&&) = delete;
  GlobalTrackSelection& operator=(GlobalTrackSelection&&) = delete;

  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mMemoryPool.swap(pool);
    clearStorage();
  }

  /// Start an iteration: no records.
  void clear() { mRecords.resize(0U); }

  /// Append one slice's records; \a forEach(count, body) runs body(i) for i
  /// in [0, count), serially or in parallel (the copy).
  template <typename ForEach>
  [[nodiscard]] StageStatus append(const Records& records, const ForEach& forEach)
  {
    return guardOutOfMemory([&] {
      const Index begin = mRecords.size();
      const Index count = records.size();
      mRecords.resize(begin + count);
      copyRows(records.view(), begin, count, forEach);
      return StageStatus::kComplete;
    });
  }

  /// Append every record of \a other: an iteration's records made by the
  /// previous iteration's slices (one graph for both rounds). Records whose rows an earlier track holds are out before the
  /// selection's first round, as any.
  template <typename ForEach>
  [[nodiscard]] StageStatus append(const GlobalTrackSelection& other, const ForEach& forEach)
  {
    return guardOutOfMemory([&] {
      const Index begin = mRecords.size();
      const Index count = other.mRecords.size();
      mRecords.resize(begin + count);
      copyRows(other.mRecords.view(), begin, count, forEach);
      return StageStatus::kComplete;
    });
  }

  /// Select into \a mask, one entry per measurement row, which holds the
  /// earlier iterations' tracks. A record's `k` innermost clusters are
  /// shareable, \a sharedInnermost. \a forEach(elements, body) runs
  /// body(element) for every element, serially or in parallel, and
  /// \a sort(indices, less) sorts a span of indices by a strict total order,
  /// on the same threads (`CpuStage::sortIndices`). With a \a scorer,
  /// scorer(ranked, scores) scores the deduplicated records \a ranked, given in
  /// the quality order (`scoreRecords`): they are taken by the score, the
  /// highest first, and those below `kMinTrackSelectionScore` refused. With
  /// `NoScorer`, in the quality order.
  template <typename ForEach, typename Sort, typename Scorer = NoScorer>
  [[nodiscard]] StageStatus select(ForEach forEach, Sort sort, std::uint32_t sharedInnermost, std::span<std::uint8_t> mask, [[maybe_unused]] const Scorer& scorer = {})
  {
    using profile::Phase;
    return guardOutOfMemory([&] {
      const auto records = mRecords.view();
      const auto total = mRecords.size();
      mDuplicates = 0U;
      mMismatches = 0U;

      // Deduplication: the records sorted by their cluster set, the first of
      // each run kept; a record found by more than one slice is the same
      // record in each.
      {
        const profile::Zone zone{Phase::kTrackSelectionKeys};
        // The arrays are kept from iteration to iteration and filled in
        // parallel, not reallocated.
        resizeBoundedVector(mKeys, total, mMemoryPool.get());
        forEach(total, [&](Index record) { mKeys[record] = track_selection::sortedKey(records.clusters[record], records.count[record]); });
      }
      {
        const profile::Zone zone{Phase::kTrackSelectionOrder};
        resizeBoundedVector(mOrder, total, mMemoryPool.get());
        forEach(total, [&](Index record) { mOrder[record] = record; });
        // A total order -- the tie-break is the record index -- so the sorted
        // result is unique and a parallel unstable sort gives the serial one's.
        sort(std::span<Index>{mOrder}, [&](Index lhs, Index rhs) {
          const std::int32_t order = track_selection::compareKeys(mKeys[lhs], mKeys[rhs]);
          if (order != 0) {
            return order < 0;
          }
          return lhs < rhs;
        });
      }
      std::optional<profile::Zone> zone{std::in_place, Phase::kTrackSelectionDeduplicate};
      mUnique.resize(0U);
      for (Index i = 0; i < total; ++i) {
        const Index record = mOrder[i];
        if (i != 0U && track_selection::compareKeys(mKeys[record], mKeys[mOrder[i - 1U]]) == 0) {
          const Index kept = mUnique.back();
          ++mDuplicates;
          const bool same = track_selection::sameRecord(records, record, kept);
          mMismatches += same ? 0U : 1U;
          continue;
        }
        mUnique.push_back(record);
      }

      // The quality order: clusters descending, kinks ascending, the score
      // ascending (`track_selection::qualityKey`, the device's sort key), the
      // cluster set ascending; the rank gives each record its unique priority.
      // Also a total order: the deduplication above left one record per
      // cluster set, so the final key comparison never returns 0.
      zone.reset();
      zone.emplace(Phase::kTrackSelectionRank);
      sort(std::span<Index>{mUnique}, [&](Index lhs, Index rhs) {
        const auto lhsKey = track_selection::qualityKeyOf(records, lhs);
        const auto rhsKey = track_selection::qualityKeyOf(records, rhs);
        if (lhsKey != rhsKey) {
          return lhsKey < rhsKey;
        }
        return track_selection::compareKeys(mKeys[lhs], mKeys[rhs]) < 0;
      });
      zone.reset();
      mQuality.resize(0U);
      if constexpr (!std::is_same_v<Scorer, NoScorer>) {
        mQuality.assign(mUnique.begin(), mUnique.end());
        resizeBoundedVector(mScores, mQuality.size(), mMemoryPool.get());
        scorer(std::span<const Index>{mQuality}, std::span<float>{mScores});
        zone.emplace(Phase::kTrackSelectionRank);
        // The highest score first, the quality order breaking ties.
        mUnique.resize(0U);
        for (Index at = 0; at < mQuality.size(); ++at) {
          if (mScores[at] >= kMinTrackSelectionScore) {
            mUnique.push_back(at);
          }
        }
        sort(std::span<Index>{mUnique}, [&](Index lhs, Index rhs) { return mScores[lhs] > mScores[rhs] || (!(mScores[rhs] > mScores[lhs]) && lhs < rhs); });
        forEach(static_cast<Index>(mUnique.size()), [&](Index at) { mUnique[at] = mQuality[mUnique[at]]; });
      }
      const auto unique = static_cast<Index>(mUnique.size());
      zone.reset();
      zone.emplace(Phase::kTrackSelectionFill);
      resizeBoundedVector(mClusters, unique, mMemoryPool.get());
      resizeBoundedVector(mCount, unique, mMemoryPool.get());
      resizeBoundedVector(mPriority, unique, mMemoryPool.get());
      resizeBoundedVector(mLive, unique, mMemoryPool.get());
      resizeBoundedVector(mAccepted, unique, mMemoryPool.get());
      forEach(unique, track_selection::RankFill<K>{
                        .clusters = records.clusters,
                        .count = records.count,
                        .ranked = mUnique.data(),
                        .unique = unique,
                        .rankClusters = mClusters.data(),
                        .rankCount = mCount.data(),
                        .priority = mPriority.data(),
                        .live = mLive.data(),
                        .accepted = mAccepted.data(),
                      });

      // The rounds; a record conflicting with an earlier iteration's track is
      // out before the first.
      zone.reset();
      zone.emplace(Phase::kTrackSelectionSlots);
      // Kept from call to call and zeroed in parallel, not reallocated.
      mSlotAll.resize(mask.size());
      mSlotExclusive.resize(mask.size());
      forEach(static_cast<Index>(mask.size()), [&](Index row) {
        mSlotAll[row] = 0U;
        mSlotExclusive[row] = 0U;
      });
      zone.reset();
      zone.emplace(Phase::kTrackSelectionRounds);
      Index stillLive = 0U;
      const track_selection::Prune<K> prune{mClusters.data(), mCount.data(), mLive.data(), mask.data(), sharedInnermost, &stillLive};
      const track_selection::BidReset<K> reset{mClusters.data(), mCount.data(), mLive.data(), mSlotAll.data(), mSlotExclusive.data()};
      const track_selection::Bid<K> bid{mClusters.data(), mCount.data(), mLive.data(), mPriority.data(), mSlotAll.data(), mSlotExclusive.data(), sharedInnermost};
      const track_selection::Decide<K> decide{mClusters.data(), mCount.data(), mLive.data(), mAccepted.data(), mPriority.data(), mSlotAll.data(), mSlotExclusive.data(), mask.data(), sharedInnermost};
      forEach(unique, prune);
      mRounds = 0U;
      while (stillLive != 0U) {
        forEach(unique, reset);
        forEach(unique, bid);
        forEach(unique, decide);
        stillLive = 0U;
        forEach(unique, prune);
        ++mRounds;
      }

      zone.reset();
      zone.emplace(Phase::kTrackSelectionCompact);
      mSelected.resize(0U);
      for (Index rank = 0; rank < unique; ++rank) {
        if (mAccepted[rank] != 0U) {
          mSelected.push_back(mUnique[rank]);
        }
      }
      return StageStatus::kComplete;
    });
  }

  void clearStorage() noexcept
  {
    clearRecordStorage();
    deepVectorClear(mMemoryPool.get(), mSlotAll, mSlotExclusive);
  }

  /// What grows with an iteration's records back to the pool; the slots, one
  /// per row of the timeframe whatever the iteration, stay.
  void clearRecordStorage() noexcept
  {
    mRecords.setMemoryResource(mMemoryPool.get());
    deepVectorClear(mMemoryPool.get(), mKeys, mOrder, mUnique, mQuality, mScores, mClusters, mCount, mPriority, mLive, mAccepted, mSelected);
  }

  /// The records appended this iteration.
  [[nodiscard]] ColumnsConstView<TrackSelectionRecordOf<K>::template RecordT> records() const { return mRecords.view(); }
  [[nodiscard]] Index recordCount() const { return mRecords.size(); }
  /// The accepted records, as indices into records(), best first.
  [[nodiscard]] std::span<const Index> selected() const { return mSelected; }
  /// The deduplicated records in the quality order, whatever order the
  /// selection takes them in.
  [[nodiscard]] std::span<const Index> qualityOrder() const { return mQuality.empty() ? mUnique : mQuality; }
  /// The records the selection takes, best first: the order it follows.
  [[nodiscard]] std::span<const Index> ranked() const { return mUnique; }
  [[nodiscard]] Index duplicates() const { return mDuplicates; }
  /// Duplicates that differ from the record they duplicate: a record found by
  /// more than one slice is the same record in each, so this is zero, or the
  /// output is wrong.
  [[nodiscard]] Index mismatches() const { return mMismatches; }
  [[nodiscard]] Index rounds() const { return mRounds; }

 private:
  /// The \a count rows of \a from to rows \a begin on, every column of the
  /// record, whatever it holds, the rows in \a forEach's chunks.
  template <typename View, typename ForEach>
  void copyRows(const View& from, Index begin, Index count, const ForEach& forEach)
  {
    const auto to = mRecords.view();
    forEach(count, [&](Index row) { from.apply([&](const auto*... source) { to.apply([&](auto*... target) { ((target[begin + row] = source[row]), ...); }); }); });
  }

  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  BoundedColumns<TrackSelectionRecordOf<K>::template RecordT> mRecords;
  BoundedVector<ClusterList<K>> mKeys;
  BoundedVector<Index> mOrder;
  BoundedVector<Index> mUnique;
  BoundedVector<Index> mQuality; ///< the quality order where a scorer's replaced it in mUnique, else empty
  BoundedVector<float> mScores;
  BoundedVector<ClusterList<K>> mClusters;
  BoundedVector<std::uint8_t> mCount;
  BoundedVector<Index> mPriority;
  BoundedVector<std::uint8_t> mLive;
  BoundedVector<std::uint8_t> mAccepted;
  BoundedVector<Index> mSlotAll;
  BoundedVector<Index> mSlotExclusive;
  BoundedVector<Index> mSelected;
  Index mDuplicates = 0U;
  Index mMismatches = 0U;
  Index mRounds = 0U;
};
#endif

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRACKSELECTION_H_

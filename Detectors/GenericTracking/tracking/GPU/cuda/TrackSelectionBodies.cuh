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

/// \file TrackSelectionBodies.cuh
/// \brief The selection glue's device functors (TrackSelectionGlue.cuh), apart from their launches, so that a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_TRACKSELECTIONBODIES_CUH_
#define GTRK_TRACKING_GPU_TRACKSELECTIONBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackSelection.h"
#include "GenericTracking/Tracking/TrackSelectionInputs.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include <cstddef>
#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::track_selection_glue
{

using Index = std::uint32_t;

namespace detail
{

/// Word j of record r's sorted cluster set at keys[j * records + r].
template <std::size_t K>
struct WriteKeys {
  const ClusterList<K>* clusters = nullptr;
  const std::uint8_t* count = nullptr;
  Index records = 0U;
  Index noCluster = 0U; ///< the row count: above every row
  Index* keys = nullptr;

  GPUdi() void operator()(Index record) const
  {
    const auto key = track_selection::sortedKey(clusters[record], count[record]);
    for (std::uint32_t word = 0; word < K; ++word) {
      const Index value = key.index[word];
      keys[(word * records) + record] = value == ClusterList<K>::kNoCluster ? noCluster : value;
    }
  }
};

/// A run's head where the key differs from the previous position's; the
/// position itself there, 0 elsewhere, for the max-scan.
template <std::size_t K>
struct MarkHeads {
  const Index* keys = nullptr; ///< word-major
  const Index* permutation = nullptr;
  Index records = 0U;
  std::uint8_t* head = nullptr;
  Index* headPosition = nullptr;

  GPUdi() void operator()(Index position) const
  {
    bool differs = position == 0U;
    if (!differs) {
      const Index record = permutation[position];
      const Index previous = permutation[position - 1U];
      for (std::uint32_t word = 0; word < K && !differs; ++word) {
        differs = keys[(word * records) + record] != keys[(word * records) + previous];
      }
    }
    head[position] = differs ? 1U : 0U;
    headPosition[position] = differs ? position : 0U;
  }
};

/// counts[0] += 1 for every duplicate, counts[1] += 1 for every one that is
/// not the record it duplicates: GlobalTrackSelection::select's counts.
template <typename RecordView>
struct CountDuplicates {
  RecordView records;
  const Index* permutation = nullptr;
  const std::uint8_t* head = nullptr;
  const Index* runHead = nullptr;
  Index* counts = nullptr;

  GPUdi() void operator()(Index position) const
  {
    if (head[position] != 0U) {
      return;
    }
    const Index record = permutation[position];
    const Index kept = permutation[runHead[position]];
    o2::gpu::CAMath::AtomicAdd(counts, Index{1U});
    if (!track_selection::sameRecord(records, record, kept)) {
      o2::gpu::CAMath::AtomicAdd(counts + 1, Index{1U});
    }
  }
};

/// The quality order's keys (`track_selection::qualityKey`); the order among
/// equal keys, the cluster set's, comes from the sort's stability.
template <typename RecordView>
struct QualityKeys {
  RecordView records;
  const Index* unique = nullptr;
  std::uint64_t* keys = nullptr;

  GPUdi() void operator()(Index i) const
  {
    keys[i] = track_selection::qualityKeyOf(records, unique[i]);
  }
};

/// counts[rank] = the clusters of the record ranked there.
struct RankCounts {
  const std::uint8_t* count = nullptr; ///< by record
  const Index* ranked = nullptr;
  Index* counts = nullptr;

  GPUdi() void operator()(Index rank) const { counts[rank] = count[ranked[rank]]; }
};

/// The clusters of a rank's record.
struct ClustersOfRank {
  const std::uint8_t* count = nullptr; ///< by record
  const Index* ranked = nullptr;

  GPUdi() Index operator()(Index rank) const { return count[ranked[rank]]; }
};

/// One element per rank: its record's rows as holders (`track_selection::holderKey`)
/// from offsets[rank] on.
template <std::size_t K>
struct WriteHolders {
  const ClusterList<K>* clusters = nullptr; ///< by record
  const Index* ranked = nullptr;
  const Index* offsets = nullptr;
  std::uint64_t* keys = nullptr;

  GPUdi() void operator()(Index rank) const
  {
    const auto& rows = clusters[ranked[rank]];
    for (Index at = offsets[rank]; at < offsets[rank + 1U]; ++at) {
      const Index position = at - offsets[rank];
      keys[at] = track_selection::holderKey<K>(rows.index[position], rank, position);
    }
  }
};

/// One element per sorted holder: its own position where it is its row's
/// first (\a rowFirst), and where it is the first of its clusters there
/// (\a lengthFirst); 0 elsewhere, for the max-scans.
template <std::size_t K>
struct MarkHolders {
  const std::uint64_t* keys = nullptr;
  ClustersOfRank clusters;
  Index* rowFirst = nullptr;
  Index* lengthFirst = nullptr;

  GPUdi() void operator()(Index at) const
  {
    const bool row = at == 0U || track_selection::holderRow(keys[at]) != track_selection::holderRow(keys[at - 1U]);
    const bool length = row || clusters(track_selection::holderRank<K>(keys[at])) != clusters(track_selection::holderRank<K>(keys[at - 1U]));
    rowFirst[at] = row ? at : 0U;
    lengthFirst[at] = length ? at : 0U;
  }
};

/// One element per sorted holder: a row's last one writes where the row's
/// holders end, at the position where they begin.
struct WriteRowEnds {
  const Index* begin = nullptr;
  Index holders = 0U;
  Index* end = nullptr;

  GPUdi() void operator()(Index at) const
  {
    if (at + 1U == holders || begin[at + 1U] != begin[at]) {
      end[begin[at]] = at + 1U;
    }
  }
};

/// One element per sorted holder: `track_selection::placeHolder`.
template <std::size_t K>
struct PlaceHolders {
  const std::uint64_t* keys = nullptr;
  ClustersOfRank clusters;
  const Index* begin = nullptr;
  const Index* sameLength = nullptr;
  const Index* end = nullptr; ///< by the row's begin
  track_selection::RowPlace* places = nullptr;

  GPUdi() void operator()(Index at) const { track_selection::placeHolder<K>(keys, at, begin[at], sameLength[at], end[begin[at]], clusters, places); }
};

/// One element per rank: its record's inputs (`track_selection::fillInputs`).
template <DetectorLayout Det, typename RecordView>
struct FillInputs {
  RecordView records;
  const Index* ranked = nullptr;
  Index nRanked = 0U;
  const track_selection::RowPlace* places = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const TrackingGeometry<Det>* geometry = nullptr;
  float* inputs = nullptr;

  GPUdi() void operator()(Index rank) const
  {
    track_selection::fillInputs<Det>(records, ranked[rank], rank, nRanked, places + (rank * static_cast<Index>(maxChainLayers<Det>)), *frame, *geometry, inputs + (rank * kNTrackSelectionInputs<Det>));
  }
};

/// Whether the record scored \a i is kept.
struct ScoredToKeep {
  const float* scores = nullptr;
  GPUdi() bool operator()(Index i) const { return scores[i] >= kMinTrackSelectionScore; }
};

/// The keys that sort the ranks \a kept by their score, the highest first; the
/// order among equal ones, the quality order, comes from the sort's stability.
struct ScoreKeys {
  const float* scores = nullptr; ///< by rank
  const Index* kept = nullptr;
  Index* keys = nullptr;

  GPUdi() void operator()(Index i) const { keys[i] = ~orderedBits(scores[kept[i]]); }
};

} // namespace detail

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::track_selection_glue

#endif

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

/// \file SelectionBodies.cuh
/// \brief The selection glue's device functors (SelectionGlue.cuh), apart from their launches, so that a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_SELECTIONBODIES_CUH_
#define GTRK_TRACKING_GPU_SELECTIONBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/Selection.h"

#include <cstddef>
#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::selection_glue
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
    const auto key = selection::sortedKey(clusters[record], count[record]);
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
/// not the record it duplicates: GlobalSelection::select's counts.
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
    if (!selection::sameRecord(records, record, kept)) {
      o2::gpu::CAMath::AtomicAdd(counts + 1, Index{1U});
    }
  }
};

/// The quality order's keys (`selection::qualityKey`); the order among
/// equal keys, the cluster set's, comes from the sort's stability.
template <typename RecordView>
struct QualityKeys {
  RecordView records;
  const Index* unique = nullptr;
  std::uint64_t* keys = nullptr;

  GPUdi() void operator()(Index i) const
  {
    keys[i] = selection::qualityKeyOf(records, unique[i]);
  }
};

} // namespace detail

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::selection_glue

#endif

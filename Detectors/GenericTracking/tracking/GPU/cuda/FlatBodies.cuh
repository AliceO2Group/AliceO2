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

/// \file FlatBodies.cuh
/// \brief The flat run's device functors (FlatStage.cuh), apart from its
///        launches, so that a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_FLATBODIES_CUH_
#define GTRK_TRACKING_GPU_FLATBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Base/Columns.h"
#include "GenericTracking/Tracking/StageOutput.h"

#include "GPUCommonAlgorithmCore.h"

#include <cstdint>
#include <limits>

namespace o2::gtrk
{
/// Where an adapter's `beginChunk` takes its chunk's storage from, on the host side of the launching units:
/// declared here so that the adapter's class reads the same in a kernel unit.
class DeviceArena;
} // namespace o2::gtrk

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::flat
{

/// One candidate: its row and the adapter's key (the listed position of its
/// element, with whatever the adapter packs beside it).
struct CandidatePair {
  std::uint32_t row = 0U;
  std::uint32_t key = 0U;
};

/// A slot of the list the fill did not reach. The count's walk and the fill's
/// must meet the same candidates (an adapter decides them in out-of-line
/// functions both walks call, e.g. `TripletStage::window`); where they do not,
/// the run ends with `kFillMismatch`, and until it does the test refuses such
/// a slot before the adapter reads it.
inline constexpr std::uint32_t kNoCandidate = std::numeric_limits<std::uint32_t>::max();

/// What the fill hands an element's walk: `put` every candidate in the walk's
/// order; those in the chunk and within the element's counted slots are
/// written, the others only counted past.
struct Sink {
  CandidatePair* pairs = nullptr;
  std::uint32_t next = 0U;       ///< the candidate's position in the list
  std::uint32_t end = 0U;        ///< past the element's counted slots
  std::uint32_t chunkBegin = 0U; ///< the chunk [chunkBegin, chunkEnd)
  std::uint32_t chunkEnd = 0U;
  GPUdi() void put(std::uint32_t row, std::uint32_t key)
  {
    const std::uint32_t at = next++;
    if (at < end && at >= chunkBegin && at < chunkEnd) {
      pairs[at - chunkBegin] = CandidatePair{.row = row, .key = key};
    }
  }
  /// A group's step: \a mask the lanes with a candidate;
  /// this lane's, if \a has, after those of the lanes before it, and `next`
  /// past them all.
  GPUdi() void putStep(std::uint64_t mask, std::uint32_t lane, bool has, std::uint32_t row, std::uint32_t key)
  {
    if (has) {
      const std::uint32_t at = next + static_cast<std::uint32_t>(__popcll(mask & ((std::uint64_t{1} << lane) - 1U)));
      if (at < end && at >= chunkBegin && at < chunkEnd) {
        pairs[at - chunkBegin] = CandidatePair{.row = row, .key = key};
      }
    }
    next += static_cast<std::uint32_t>(__popcll(mask));
  }
};

namespace detail
{

/// The element at a listed position: the list's, or the position itself.
GPUdi() std::uint32_t elementAt(const std::uint32_t* listed, std::uint32_t position) { return listed != nullptr ? listed[position] : position; }

/// The lanes an adapter's fill walks an element with: its `kFillLanes`, or one.
template <typename Adapter>
constexpr std::uint32_t fillLanes()
{
  if constexpr (requires { Adapter::kFillLanes; }) {
    return Adapter::kFillLanes;
  } else {
    return 1U;
  }
}

/// The candidates of each listed element, and the 0 after the last that
/// makes the scan's last offset the total.
template <typename Adapter>
struct CountElements {
  Adapter adapter;
  const std::uint32_t* listed;
  std::uint32_t listedCount;
  std::uint32_t* counts;
  GPUdi() void operator()(std::uint32_t i) const { counts[i] = i < listedCount ? adapter.count(elementAt(listed, i)) : 0U; }
};

/// A run's words on the device, one block: zeroed by one fill, the sum and
/// the largest read back by one copy.
struct FlatWords {
  Counter sum;                  ///< the list's length in 64 bits (ReduceCounts)
  std::uint32_t largest;        ///< its longest element (ReduceCounts)
  std::uint32_t range[2];       ///< a chunk's elements (ChunkRange)
  std::uint32_t overflow;       ///< an element past the output's limit (AddCounts)
  std::uint32_t fillMismatches; ///< elements whose fill met another number of candidates than their count (FillElements): kFillMismatch
};

/// The chunk's elements among its part's, the listed positions [\a first,
/// \a last): [0] the first whose candidates reach past \a a or start at it,
/// [1] the first whose candidates start at or past \a b, every remaining one
/// for the part's last chunk (\a b its candidates' \a end). So an element
/// without candidates is in exactly one chunk, whose fill walks it too. One
/// element (`forEach` over 1).
struct ChunkRange {
  const std::uint32_t* offsets;
  std::uint32_t first;
  std::uint32_t last;
  std::uint32_t a;
  std::uint32_t b;
  std::uint32_t end;
  std::uint32_t* range;
  GPUdi() void operator()(std::uint32_t /*element*/) const
  {
    range[0] = o2::gpu::CAAlgo::partitionPoint(first, last - first, [&](std::uint32_t i) { return offsets[i] < a && offsets[i + 1U] <= a; });
    range[1] = b == end ? last : o2::gpu::CAAlgo::partitionPoint(first, last - first, [&](std::uint32_t i) { return offsets[i] < b; });
  }
};

template <typename Adapter>
struct FillElements {
  Adapter adapter;
  const std::uint32_t* listed;
  const std::uint32_t* offsets;
  std::uint32_t sourceBegin;
  CandidatePair* pairs;
  std::uint32_t chunkBegin;
  std::uint32_t chunkEnd;
  std::uint32_t* fillMismatches;
  /// The element's counted slots in the chunk its walk left (from `sink.next`) as `kNoCandidate`, every \a stride-th
  /// from \a lane; where the walk met another number of candidates than the element's count, the element noted, by
  /// lane 0 (a mismatch ends the run, a count of them says how many).
  GPUdi() void close(const Sink& sink, std::uint32_t lane, std::uint32_t stride) const
  {
    const std::uint32_t last = sink.end < chunkEnd ? sink.end : chunkEnd;
    for (std::uint32_t at = (sink.next > chunkBegin ? sink.next : chunkBegin) + lane; at < last; at += stride) {
      pairs[at - chunkBegin] = CandidatePair{.row = kNoCandidate, .key = kNoCandidate};
    }
    if (lane == 0U && sink.next != sink.end) {
      atomicAdd(fillMismatches, 1U);
    }
  }
  /// Every element of the chunk, those without candidates too: their walk must meet none.
  GPUdi() void operator()(std::uint32_t j) const
  {
    const std::uint32_t position = sourceBegin + j;
    Sink sink{.pairs = pairs, .next = offsets[position], .end = offsets[position + 1U], .chunkBegin = chunkBegin, .chunkEnd = chunkEnd};
    adapter.fill(elementAt(listed, position), position, sink);
    close(sink, 0U, 1U);
  }
  /// The same by a group of the adapter's `kFillLanes` lanes.
  template <typename Group>
  GPUdi() void together(std::uint32_t j, const Group& group) const
  {
    const std::uint32_t position = sourceBegin + j;
    Sink sink{.pairs = pairs, .next = offsets[position], .end = offsets[position + 1U], .chunkBegin = chunkBegin, .chunkEnd = chunkEnd};
    adapter.fill(elementAt(listed, position), position, sink, group);
    close(sink, group.lane(), fillLanes<Adapter>());
  }
};

template <typename Adapter>
struct TestPairs {
  Adapter adapter;
  const CandidatePair* pairs;
  GPUdi() bool operator()(std::uint32_t k) const { return pairs[k].row != kNoCandidate && adapter.test(k, pairs[k]); }
};

/// One accepted pair's record into the chunk's columns, and the runs of equal
/// sources: where a source's run starts and ends in the selected list.
template <template <template <class> class> class S, typename Adapter>
struct EmitPairs {
  Adapter adapter;
  const std::uint32_t* listed;
  const CandidatePair* pairs;
  const std::uint32_t* selected;
  std::uint32_t selectedCount;
  std::uint32_t sourceBegin;
  ColumnsView<S> accepted;
  std::uint32_t* runStart; ///< per chunk element, the first selected index of its run
  std::uint32_t* runEnd;   ///< one past the last
  GPUdi() void operator()(std::uint32_t k) const
  {
    const CandidatePair pair = pairs[selected[k]];
    const std::uint32_t source = adapter.sourceOf(pair);
    const auto record = adapter.emit(selected[k], pair, elementAt(listed, source));
    accepted.apply([&](auto*... column) { record.apply([&](const auto&... value) { ((column[k] = value), ...); }); });
    if (k == 0U || adapter.sourceOf(pairs[selected[k - 1U]]) != source) {
      runStart[source - sourceBegin] = k;
    }
    if (k + 1U == selectedCount || adapter.sourceOf(pairs[selected[k + 1U]]) != source) {
      runEnd[source - sourceBegin] = k + 1U;
    }
  }
};

/// The counts summed in 64 bits and their largest, into \a sum and
/// \a largest: whether the 32-bit offsets hold, and the list's longest element.
struct ReduceCounts {
  const std::uint32_t* counts;
  std::uint32_t count;
  Counter* sum;
  std::uint32_t* largest;
  GPUdi() void operator()(std::uint32_t i) const
  {
    // One thread of the grid-stride loop adds every `stride`-th count.
    const std::uint32_t stride = blockDim.x * gridDim.x;
    Counter mine = 0U;
    std::uint32_t top = 0U;
    for (std::uint32_t k = i; k < count; k += stride) {
      mine += counts[k];
      top = top > counts[k] ? top : counts[k];
    }
    if (mine != 0U) {
      atomicAdd(sum, mine);
    }
    if (top != 0U) {
      atomicMax(largest, top);
    }
  }
};

/// The chunk's elements' accepted counts added to the output's, and the
/// largest seen (a flag past the output's limit per element).
struct AddCounts {
  const std::uint32_t* listed;
  std::uint32_t sourceBegin;
  const std::uint32_t* runStart;
  const std::uint32_t* runEnd;
  std::uint32_t* counts;
  std::uint32_t* overflow;
  std::uint32_t limit;
  GPUdi() void operator()(std::uint32_t j) const
  {
    const std::uint32_t added = runEnd[j] - runStart[j];
    const std::uint32_t element = elementAt(listed, sourceBegin + j);
    const std::uint32_t total = counts[element] + added;
    counts[element] = total;
    if (total > limit) {
      *overflow = 1U;
    }
  }
};

} // namespace detail

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::flat

#endif

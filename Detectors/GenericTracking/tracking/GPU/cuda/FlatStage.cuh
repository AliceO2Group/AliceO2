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

/// \file FlatStage.cuh
/// \brief A stage run over a flat candidate list: the walk per element, the
///        test per candidate.
///
/// An element's candidates are what its walk admits, in the walk's order; a
/// stage's records are the candidates its test accepts, in that order, with
/// the element's count. `runFlat` runs them apart:
///
/// count     one thread an element: the walk, counting; the exclusive scan
///           of the counts is each element's pair offset in the list.
/// part      where the test of some elements needs the records of others
///           (`FlatPart`), the list in parts in the caller's order, each made
///           ready for from the records accepted before it; else all of it.
/// chunk     a range [a, b) of the part's pairs sized to the arena's free
///           bytes; the elements whose candidates lie in it are [sourceBegin,
///           sourceEnd) of the listed elements (one may straddle both ends).
/// fill      one thread an element of the chunk (a group of the walk's
///           `kFillLanes` where it has more than one), those without
///           candidates too: the walk again, writing the candidates in
///           [a, b) as pairs at their offsets, and the element's context the
///           test reads; a walk that meets another number of candidates
///           than its count ends the run (`kFillMismatch`).
/// test      `selectIndices` over the pairs with the adapter's test: the
///           accepted pairs' indices, stable, so in list order.
/// emit      one thread an accepted pair: its record into the chunk's
///           accepted columns; the elements' counts from the runs of equal
///           sources in the selected list.
/// assemble  the counts' scan is the offsets; one chunk's columns are the
///           output, several are gathered, each part's from its first
///           element's offset on.
///
/// The records and their order are the serial stage's: the walk is the
/// stage's own traversal, the test its own test, the stable select keeps the
/// walk's order, and a part's chunks are consecutive ranges of it. No ordinal limit
/// on the candidates: a source may hold more than the output admits of
/// records (the output's limit per element, `kMaxPerElement`, is checked on
/// the accepted counts as the staging checks it).
///
/// The adapter, one per stage, copied to the test's kernel by value:
///   Walk walk() const                                        -- host: what the other kernels take, by value as well: the
///                                                               walk and the record, in a type that the stages which
///                                                               differ in their tests alone share, so that those kernels
///                                                               are built once; an adapter whose type depends on no such
///                                                               choice may return itself
///   bool test(k, const CandidatePair&) const                 -- k the pair's index in the chunk, for what the test keeps for emit
///   bool beginChunk(DeviceArena&, sourceBegin, sourceCount, pairs) -- host: the chunk's contexts and per-pair storage, in the
///                                                               current scratch scope
///   std::size_t contextBytes(sources) const                  -- host: what beginChunk takes for that many sources
///   std::size_t pairBytes() const                            -- host: and per pair
/// and its walk:
///   std::uint32_t count(element) const                       -- the walk, counting
///   void fill(element, position, Sink& sink) const           -- the walk, `sink.put(row, key)` per candidate; the
///                                                               element's context at `position - sourceBegin`
///   and, with `kFillLanes` above 1, fill(element, position, Sink&, group) -- the walk by the group's lanes in step,
///                                                               a step's candidates by `sink.putStep` in lane order
///   std::uint32_t sourceOf(const CandidatePair&) const       -- the listed position the pair's key holds
///   Record emit(k, const CandidatePair&, element) const
///
/// \a listed may be nullptr: the elements are then 0 to listedCount - 1.
///
/// Included only by the .cu sources of a backend library or its test library,
/// as GpuStage.cuh.

#ifndef GTRK_TRACKING_GPU_FLATSTAGE_CUH_
#define GTRK_TRACKING_GPU_FLATSTAGE_CUH_

#include "DeviceAlgorithms.cuh"
#include "FlatBodies.cuh"
#include "Platform.cuh"

#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceStageOutput.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#include "GenericTracking/Tracking/StageOutput.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::flat
{

/// A test hook: chunks of at most this many pairs (0: the arena's free bytes
/// decide); set only by the tests, directly or through
/// `DeviceTracker::setFlatChunkPairs`.
struct FlatOptions {
  std::uint32_t maxChunkPairs = 0U;
};

/// A part of a run's list: the listed positions [begin, end), which name
/// every listed element between two elements of the output, and the first of
/// those elements.
struct FlatPart {
  std::uint32_t begin = 0U;
  std::uint32_t end = 0U;
  std::uint32_t firstElement = 0U;
};

/// A run whose elements need nothing of each other: nothing to make ready.
struct NothingBeforePart {
  template <typename Adapter, typename Columns>
  StageStatus operator()(Adapter& /*adapter*/, std::uint32_t /*part*/, std::span<const Columns> /*accepted*/, std::span<const std::uint32_t> /*acceptedParts*/) const
  {
    return StageStatus::kComplete;
  }
};

/// The stage \a adapter describes over the \a listedCount listed elements,
/// into \a output (prepared for its element count by the caller; the others'
/// counts 0): the records of the serial stage in its order. The list and
/// the chunks' working storage on the scratch end within this call; the
/// output and the chunks' accepted records on the base end, in the caller's
/// scope: a run of several chunks holds its records twice until that scope
/// closes. Statuses as a `GpuStage` run's.
///
/// \a parts, disjoint and together the whole list, are run in their order,
/// the list in one where there are none; before part `p`
/// \a beforePart(adapter, p, accepted, acceptedParts) readies the adapter for
/// its tests from the accepted records so far, `accepted[k]` those of a chunk
/// of part `acceptedParts[k]`, with storage on the scratch end until the part
/// is done.
template <template <template <class> class> class S, typename Adapter, typename BeforePart = NothingBeforePart>
[[nodiscard]] StageStatus runFlat(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream, const std::uint32_t* listed, std::uint32_t listedCount, Adapter adapter, DeviceStageOutput<S>& output, FlatRunReport& report, const FlatOptions& options = {}, std::span<const FlatPart> parts = {}, const BeforePart& beforePart = {})
{
  const FlatPart whole{.begin = 0U, .end = listedCount, .firstElement = 0U};
  if (parts.empty()) {
    parts = {&whole, 1U};
  }
  using Walk = decltype(adapter.walk());
  using Index = typename DeviceStageOutput<S>::Index;
  using Record = typename DeviceStageOutput<S>::Record;
  report = {.freeBytes = arena.capacity() - arena.used()};
  const Index elements = output.elementCount();
  // CUB's item counts are ints: past them the run ends with kIndexOverflow,
  // as a `GpuStage` run's.
  if (std::size_t{elements} + 1U > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) || std::size_t{listedCount} + 1U > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return StageStatus::kIndexOverflow;
  }
  auto* counts = output.counts().data();
  runtime.fill(counts, 0U, (std::size_t{elements} + 1U) * sizeof(Index), stream);

  auto scratch = arena.scope(ArenaEnd::kScratch);
  // The list's offsets: the candidates of each listed element, counted and scanned.
  DeviceSpan<std::uint32_t> candidateCounts;
  DeviceSpan<std::uint32_t> offsets;
  DeviceSpan<detail::FlatWords> words;
  if (!candidateCounts.allocate(arena, std::size_t{listedCount} + 1U, ArenaEnd::kScratch) || !offsets.allocate(arena, std::size_t{listedCount} + 1U, ArenaEnd::kScratch) || !words.allocate(arena, 1U, ArenaEnd::kScratch)) {
    return StageStatus::kOutOfMemory;
  }
  detail::FlatWords* const device = words.data();
  runtime.fill(device, 0U, sizeof(detail::FlatWords), stream);
  algorithms::forEach(runtime, stream, listedCount + 1U, detail::CountElements<Walk>{adapter.walk(), listed, listedCount, candidateCounts.data()});
  StageStatus status = algorithms::exclusiveScan(runtime, arena, stream, candidateCounts.data(), offsets.data(), listedCount + 1U);
  if (status != StageStatus::kComplete) {
    return status;
  }
  // The list's length in 64 bits -- the 32-bit offsets must hold it -- and
  // its longest element; one readback.
  // A few thousand threads, each over its stride of the counts: two atomics each.
  algorithms::forEach(runtime, stream, std::min<std::uint32_t>(listedCount, 2048U), detail::ReduceCounts{candidateCounts.data(), listedCount, &device->sum, &device->largest});
  // Where each part's candidates begin and end in the list, two entries a
  // part; a single part's are the list's.
  const auto partCount = static_cast<std::uint32_t>(parts.size());
  std::vector<std::uint32_t> partBounds;
  std::vector<std::uint32_t> partPairs(2U * std::size_t{partCount});
  if (partCount > 1U) {
    for (const auto& part : parts) {
      partBounds.insert(partBounds.end(), {part.begin, part.end});
    }
    if (!algorithms::downloadEntries(runtime, arena, stream, std::as_const(offsets).data(), partBounds, partPairs.data())) {
      return StageStatus::kOutOfMemory;
    }
  }
  detail::FlatWords host{};
  download(words, &host, 1U, stream);
  stream.synchronize();
  ++report.readbacks;
  report.largest = host.largest;
  // The fill's lanes step at most one stride past the list's end.
  if (host.sum > std::numeric_limits<std::uint32_t>::max() - detail::fillLanes<Walk>()) {
    return StageStatus::kIndexOverflow;
  }
  const auto total = static_cast<std::uint32_t>(host.sum);
  if (partCount == 1U) {
    partPairs[1] = total;
  }
  report.candidates = total;

  // The chunks: a pair, the select's index, flag and output for it (9 bytes),
  // the library's temporary storage (~8), the adapter's per-pair storage, and
  // at most one accepted record a pair on the base end; the contexts of the
  // chunk's elements and their run bounds beside.
  const std::size_t perPair = sizeof(CandidatePair) + 4U + 1U + 4U + 8U + adapter.pairBytes() + sizeof(Record);
  DeviceColumnChunks<S> chunks;
  DeviceColumns<S> accepted;
  std::vector<std::uint32_t> chunkParts; ///< each chunk's part
  for (std::uint32_t p = 0U; p < partCount; ++p) {
    const FlatPart& part = parts[p];
    if (part.begin == part.end && partCount > 1U) {
      continue; // no listed element: nothing to walk
    }
    auto partScope = arena.scope(ArenaEnd::kScratch);
    status = beforePart(adapter, p, chunks.chunks(), std::span<const std::uint32_t>{chunkParts});
    if (status != StageStatus::kComplete) {
      return status;
    }
    // At least one chunk: elements without candidates are walked too.
    const std::uint32_t partBegin = partPairs[2U * p];
    const std::uint32_t partEnd = partPairs[(2U * p) + 1U];
    std::uint32_t a = partBegin;
    do {
      auto chunkScope = arena.scope(ArenaEnd::kScratch);
      ++report.chunks;
      // The chunk: the rest of the part, halved until what it needs -- with the
      // contexts of the elements it reaches -- fits the arena's free bytes;
      // one pair at least, so the run progresses or fails for memory.
      const std::size_t free = arena.capacity() - arena.used();
      std::uint32_t chunkPairs = partEnd - a;
      if (options.maxChunkPairs > 0U) {
        chunkPairs = std::min(chunkPairs, options.maxChunkPairs);
      }
      chunkPairs = std::min(chunkPairs, static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) - 1U);
      std::uint32_t b = a;
      std::uint32_t range[2]{part.begin, part.end};
      for (;;) {
        b = a + chunkPairs;
        // The chunk's elements: all of the part's when the chunk is the part.
        range[0] = part.begin;
        range[1] = part.end;
        if (!(a == partBegin && b == partEnd)) {
          algorithms::forEach(runtime, stream, 1U, detail::ChunkRange{offsets.data(), part.begin, part.end, a, b, partEnd, device->range});
          runtime.copyToHost(range, device->range, sizeof(range), stream);
          stream.synchronize();
          ++report.readbacks;
        }
        const std::uint32_t reached = range[1] > range[0] ? range[1] - range[0] : 0U;
        const std::size_t need = (perPair * std::max(chunkPairs, 1U)) + adapter.contextBytes(reached) + (2U * sizeof(std::uint32_t) * reached);
        if (need <= free || partEnd == a) {
          break;
        }
        if (chunkPairs <= 1U) {
          return StageStatus::kOutOfMemory;
        }
        chunkPairs /= 2U;
      }
      const std::uint32_t sourceBegin = range[0];
      const std::uint32_t sourceCount = range[1] > range[0] ? range[1] - range[0] : 0U;

      // The run bounds of the chunk's elements, starts then ends, in one block.
      DeviceSpan<CandidatePair> pairs;
      DeviceSpan<std::uint32_t> runBounds;
      const std::size_t boundCount = std::max<std::size_t>(sourceCount, 1U);
      if (!pairs.allocate(arena, std::max<std::size_t>(b - a, 1U), ArenaEnd::kScratch) || !runBounds.allocate(arena, 2U * boundCount, ArenaEnd::kScratch) || !adapter.beginChunk(arena, sourceBegin, sourceCount, b - a)) {
        return StageStatus::kOutOfMemory;
      }
      std::uint32_t* const runStart = runBounds.data();
      std::uint32_t* const runEnd = runBounds.data() + boundCount;
      runtime.fill(runBounds.data(), 0U, 2U * boundCount * sizeof(std::uint32_t), stream);
      const detail::FillElements<Walk> fill{adapter.walk(), listed, offsets.data(), sourceBegin, pairs.data(), a, b, &device->fillMismatches};
      algorithms::forEach<detail::fillLanes<Walk>()>(runtime, stream, sourceCount, fill);

      DeviceSpan<std::uint32_t> selected;
      std::uint32_t selectedCount = 0U;
      if (b > a) {
        status = algorithms::selectIndices(runtime, arena, stream, b - a, detail::TestPairs<Adapter>{adapter, pairs.data()}, selected, selectedCount, ArenaEnd::kScratch);
        if (status != StageStatus::kComplete) {
          return status;
        }
        ++report.readbacks;
      }

      if (!accepted.allocate(arena, selectedCount, ArenaEnd::kBase)) {
        return StageStatus::kOutOfMemory;
      }
      algorithms::forEach(runtime, stream, selectedCount, detail::EmitPairs<S, Walk>{adapter.walk(), listed, pairs.data(), selectedCount > 0U ? selected.data() : nullptr, selectedCount, sourceBegin, accepted.view(), runStart, runEnd});
      algorithms::forEach(runtime, stream, sourceCount, detail::AddCounts{listed, sourceBegin, runStart, runEnd, counts, &device->overflow, DeviceStageOutput<S>::kMaxPerElement});
      chunks.adopt(accepted);
      chunkParts.push_back(p);
      a = b;
    } while (a < partEnd);
  }

  // The offsets; the limit flag; the records from the chunks' rows.
  status = algorithms::exclusiveScan(runtime, arena, stream, counts, output.offsets().data(), elements + 1U);
  if (status != StageStatus::kComplete) {
    return status;
  }
  static_assert(offsetof(detail::FlatWords, fillMismatches) == offsetof(detail::FlatWords, overflow) + sizeof(std::uint32_t));
  std::vector<Index> partElements;
  std::vector<Index> partRows(partCount); // each part's first record in the output
  if (partCount > 1U) {
    for (const auto& part : parts) {
      partElements.push_back(part.firstElement);
    }
    if (!algorithms::downloadEntries(runtime, arena, stream, std::as_const(output).offsets().data(), partElements, partRows.data())) {
      return StageStatus::kOutOfMemory;
    }
  }
  std::uint32_t closing[2]{}; // the overflow flag and the fill mismatches, adjacent in FlatWords
  runtime.copyToHost(closing, &device->overflow, sizeof(closing), stream);
  stream.synchronize();
  ++report.readbacks;
  if (closing[1] != 0U) {
    return StageStatus::kFillMismatch;
  }
  if (closing[0] != 0U) {
    return StageStatus::kOrdinalOverflow;
  }
  const auto records = chunks.rows();
  if (report.chunks == 1U) {
    output.adoptOutput(accepted, records);
    return StageStatus::kComplete;
  }
  if (!output.allocateOutput(arena, std::max<Index>(records, 1U))) {
    return StageStatus::kOutOfMemory;
  }
  output.setSize(records);
  std::vector<Index> chunkRows;
  for (std::uint32_t k = 0U; k < chunkParts.size(); ++k) {
    chunkRows.push_back(partRows[chunkParts[k]]);
    partRows[chunkParts[k]] += chunks.chunks()[k].size();
  }
  chunks.gather(output.output(), chunkRows, stream);
  return StageStatus::kComplete;
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::flat

#endif // GTRK_TRACKING_GPU_FLATSTAGE_CUH_

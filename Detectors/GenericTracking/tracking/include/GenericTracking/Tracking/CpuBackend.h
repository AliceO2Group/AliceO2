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

/// \file CpuBackend.h
/// \brief Running one stage's generate, scan and place on the host threads.
///
/// Elements are cut into chunks of contiguous ordinals. Chunks run in
/// parallel; inside a chunk the elements run in order, appending their records
/// to the running arena slot's buffer, so a chunk's records sit contiguous in
/// whichever buffer took them. After a two-level scan --
/// chunk totals, then elements inside each chunk -- each chunk is one
/// contiguous copy to `offset[first element]`. The output is the serial
/// reference's, whatever the thread count, chunk size or scheduling.
///
/// A slot's buffer is a list of blocks, filled one after another: a full block
/// stays where it is, so staging more records neither copies the ones before
/// nor holds them twice. The one hard limit is the bounded pool: kOutOfMemory,
/// which ends the run.

#ifndef GTRK_TRACKING_CPUBACKEND_H_
#define GTRK_TRACKING_CPUBACKEND_H_

#ifdef GPUCA_GPUCODE_COMPILEKERNELS
#error "host-only header included in a kernel unit"
#endif

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Base/Columns.h"
#include "GenericTracking/Base/HostAlgorithms.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/Profile.h"
#include "GenericTracking/Tracking/StageOutput.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <memory_resource>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk
{

template <template <template <class> class> class S>
class CpuStage
{
 public:
  using Output = StageOutput<S>;
  using Index = Output::Index;
  using Record = Output::Record;
  using Columns = BoundedColumns<S>;

  /// One task-arena slot's staging: blocks of columns, filled one after
  /// another and kept from run to run. A chunk's records are contiguous in one
  /// block: where the block it began in is full, those it has so far move to
  /// the next one.
  class ThreadBuffer
  {
   public:
    /// Every block back to its pool, the next ones from \a resource.
    void release(std::pmr::memory_resource* resource) noexcept
    {
      mBlocks.clear();
      mResource = resource;
      restart();
    }

    /// No records, the blocks kept: a run fills them again from the first.
    void restart() noexcept
    {
      mBlock = nullptr;
      mNext = 0U;
      mUsed = 0U;
      mChunkBegin = 0U;
    }

    /// The records appended from here on are one chunk's.
    void beginChunk()
    {
      if (mBlock == nullptr) {
        nextBlock();
      }
      mChunkBegin = mUsed;
    }

    void append(const Record& record)
    {
      if (mUsed == mBlock->size()) {
        nextBlock();
      }
      mBlock->write(mUsed++, record);
    }

    /// The running chunk's records: rows [chunkBegin, chunkBegin + chunkSize) of `block`.
    [[nodiscard]] Columns& block() const { return *mBlock; }
    [[nodiscard]] std::uint32_t chunkBegin() const { return mChunkBegin; }
    [[nodiscard]] std::uint32_t chunkSize() const { return mUsed - mChunkBegin; }

    /// Rows allocated, over the blocks.
    [[nodiscard]] std::uint32_t capacity() const
    {
      std::uint32_t rows = 0U;
      for (const auto& block : mBlocks) {
        rows += block.size();
      }
      return rows;
    }

   private:
    /// The first block's rows: a slot that stages little holds little.
    static constexpr std::uint32_t kFirstBlockRows = 1024U;
    /// The blocks double up to this size: what a slot allocates and leaves
    /// empty is at most about one block, and allocating one costs little next
    /// to filling it.
    static constexpr std::size_t kLargestBlockBytes = std::size_t{2} * 1024U * 1024U;
    static constexpr auto kLargestBlockRows = std::max(kFirstBlockRows, static_cast<std::uint32_t>(kLargestBlockBytes / sizeof(Record)));

    /// Go on in the next block, the running chunk's records moved to its
    /// start. It has room for as many again, whatever a chunk's size.
    void nextBlock()
    {
      const std::uint32_t held = mUsed - mChunkBegin;
      if (mNext == mBlocks.size()) {
        mBlocks.emplace_back().setMemoryResource(mResource);
      }
      Columns& next = mBlocks[mNext];
      if (next.size() <= held) {
        const std::uint32_t doubled = mBlock == nullptr ? kFirstBlockRows : std::min(2U * mBlock->size(), kLargestBlockRows);
        next.resizeRewritten(std::max(doubled, 2U * held));
      }
      if (held != 0U) {
        mBlock->copyTo(mChunkBegin, next, 0U, held);
      }
      ++mNext;
      mBlock = &next;
      mChunkBegin = 0U;
      mUsed = held;
    }

    std::pmr::memory_resource* mResource = nullptr;
    std::deque<Columns> mBlocks; ///< a block keeps its address as more are added
    Columns* mBlock = nullptr;   ///< the one being filled; none before a run's first chunk
    std::uint32_t mNext = 0U;    ///< the block after it
    std::uint32_t mUsed = 0U;    ///< its rows in use
    std::uint32_t mChunkBegin = 0U;
  };

  /// What an element's generator emits into: the running arena slot's buffer.
  class Emitter
  {
   public:
    void emit(const Record& record)
    {
      mBuffer->append(record);
      ++mCount;
    }
    [[nodiscard]] Index count() const { return mCount; }

   private:
    friend class CpuStage;
    explicit Emitter(ThreadBuffer& buffer) : mBuffer(&buffer) {}

    ThreadBuffer* mBuffer = nullptr;
    Index mCount = 0;
  };

  /// On \a arena, which outlives the stage: the tracker's one arena, shared
  /// by its stages and loops so that TBB's workers stay with it from one loop
  /// to the next.
  explicit CpuStage(detail::TaskArena& arena) : mArena{arena}, mSlots{arena.maxConcurrency()} {}
  ~CpuStage() = default;
  CpuStage(const CpuStage&) = delete;
  CpuStage& operator=(const CpuStage&) = delete;
  CpuStage(CpuStage&&) = delete;
  CpuStage& operator=(CpuStage&&) = delete;

  /// Bind one buffer per task-arena slot and the chunk records to \a pool.
  void setMemoryPool(std::shared_ptr<BoundedMemoryResource> pool)
  {
    mMemoryPool = std::move(pool);
    mBuffers.clear();
    mBuffers.reserve(static_cast<std::size_t>(mArena.maxConcurrency()));
    for (std::int32_t slot = 0; slot < mArena.maxConcurrency(); ++slot) {
      mBuffers.push_back(std::make_unique<ThreadBuffer>());
    }
    releaseStorage();
  }

  /// The staging and the chunk lists back to the pool; the buffer objects stay.
  void releaseStorage() noexcept
  {
    for (const auto& value : mBuffers) {
      value->release(mMemoryPool.get());
    }
    deepVectorClear(mMemoryPool.get(), mChunks, mLayerChunks, mGroupChunks);
  }

  [[nodiscard]] std::int32_t maxConcurrency() const noexcept { return mArena.maxConcurrency(); }

  /// The profile phases `run` reports its reset, generate, scan and place
  /// as; none by default.
  void setPhases(const profile::StagePhases& phases) { mPhases = phases; }

  /// Allocated records across the reusable task-arena staging buffers.
  [[nodiscard]] std::uint32_t stagingCapacity() const
  {
    std::uint32_t result = 0U;
    for (const auto& buffer : mBuffers) {
      result += buffer->capacity();
    }
    return result;
  }

  class Generated;
  class Staged;

  /// Run \a generate(element, emitter) for every element of \a output, in
  /// chunks of \a elementsPerChunk, and place the result canonically. A
  /// generator with `filterStaged(staged)` sees every record staged before
  /// the place and drops some (`Staged`):
  /// the output holds the kept ones in canonical order, each element's count
  /// the kept count; the overflow checks are on the generator's raw records.
  template <typename Generate>
  StageStatus run(Output& output, Index elementsPerChunk, Generate generate)
  {
    {
      // Generate writes every element's count and the scan every offset:
      // only the logical state needs clearing.
      const profile::Zone zone{mPhases.reset};
      output.clearResult();
    }
    const Index elements = output.elementCount();
    const host_algorithms::Chunking chunking{elements, elementsPerChunk};
    const Index chunkSize = chunking.size;
    Index chunkCount = chunking.count();
    // A layered generator (`Tracker::LayeredNeighbours`,
    // `Tracker::ContinuingTracklets`): its elements by layer, each layer's own
    // chunks, generated depth by depth.
    constexpr bool layered = requires {
      generate.layerBoundaries;
      generate.layerGroups;
    };
    return guardOutOfMemory([&] {
      auto counts = output.counts();
      if constexpr (layered) {
        mLayerChunks.resize(generate.layerBoundaries.size());
        chunkCount = 0U;
        for (std::uint32_t layer = 0U; layer < generate.layerGroups.order.size(); ++layer) {
          mLayerChunks[layer] = chunkCount;
          const Index count = generate.layerBoundaries[layer + 1U] - generate.layerBoundaries[layer];
          chunkCount += count == 0U ? 0U : 1U + ((count - 1U) / chunkSize);
        }
        mLayerChunks.back() = chunkCount;
      }

      // generate
      {
        const profile::Zone zone{mPhases.generate};
        mChunks.resize(chunkCount);
        if constexpr (layered) {
          for (std::uint32_t layer = 0U; layer < generate.layerGroups.order.size(); ++layer) {
            for (auto chunk = mLayerChunks[layer]; chunk < mLayerChunks[layer + 1U]; ++chunk) {
              const auto first = generate.layerBoundaries[layer] + (chunk - mLayerChunks[layer]) * chunkSize;
              mChunks[chunk].firstElement = first;
              mChunks[chunk].endElement = static_cast<Index>(std::min<std::uint64_t>(generate.layerBoundaries[layer + 1U], std::uint64_t{first} + chunkSize));
            }
          }
        }
        for (const auto& buffer : mBuffers) {
          buffer->restart();
        }
        const auto generateChunk = [&](Index chunk, const profile::Region& region) {
          const auto chunkBegin = region.begin();
          const std::int32_t slot = detail::currentArenaThreadIndex();
          assert(slot >= 0 && slot < mArena.maxConcurrency());
          auto& buffer = *mBuffers[static_cast<std::uint32_t>(slot)];
          auto& record = mChunks[chunk];
          if constexpr (!layered) {
            record.firstElement = chunking.begin(chunk);
            record.endElement = chunking.end(chunk);
          }
          buffer.beginChunk();
          for (Index element = record.firstElement; element < record.endElement; ++element) {
            Emitter emitter{buffer};
            generate(element, emitter);
            counts[element] = emitter.count();
          }
          record = {.firstElement = record.firstElement, .endElement = record.endElement, .columns = &buffer.block(), .begin = buffer.chunkBegin(), .count = buffer.chunkSize()};
          region.end(slot, chunkBegin);
        };
        if constexpr (layered) {
          // The layers of one depth of the link DAG have no link between them
          // and every predecessor at a smaller depth (LayerLinks.h): one pass
          // per depth over its layers' chunks, listed depth by depth, with
          // every predecessor level final before the pass that reads it. The
          // chunk records keep arena order for the one scan/place below.
          const auto& groups = generate.layerGroups;
          mGroupChunks.resize(chunkCount);
          Index listed = 0U;
          Index previous = 0U;
          for (std::uint32_t group = 0U; group < groups.count; ++group) {
            // A generator that reads what the groups before emitted readies
            // it here, given the previous group's records
            // (`Tracker::ContinuingTracklets`).
            if constexpr (requires(const Generated& generated) { generate.beforeGroup(group, generated); }) {
              generate.beforeGroup(group, Generated{*this, counts, std::span<const Index>{mGroupChunks.data() + previous, listed - previous}});
            }
            previous = listed;
            const auto begin = listed;
            Index groupElements = 0U;
            for (auto at = groups.groups[group]; at < groups.groups[group + 1U]; ++at) {
              const auto layer = groups.order[at];
              groupElements += generate.layerBoundaries[layer + 1U] - generate.layerBoundaries[layer];
              for (auto chunk = mLayerChunks[layer]; chunk < mLayerChunks[layer + 1U]; ++chunk) {
                mGroupChunks[listed++] = chunk;
              }
            }
            if (listed != begin) {
              const profile::Region region{mSlots, mArena.maxConcurrency(), groupElements};
              detail::parallelFor(mArena, begin, listed, 1U, [&](Index first, Index last) {
                for (Index at = first; at < last; ++at) {
                  generateChunk(mGroupChunks[at], region);
                }
              });
            }
          }
        } else {
          const profile::Region region{mSlots, mArena.maxConcurrency(), elements};
          detail::parallelFor(mArena, 0, chunkCount, 1, [&](Index first, Index last) {
            for (Index chunk = first; chunk < last; ++chunk) {
              generateChunk(chunk, region);
            }
          });
        }
      }

      // scan: chunk totals serially, then the elements inside each chunk, the
      // chunks in parallel
      std::uint64_t total = 0;
      bool ordinalOverflow = false;
      const auto scan = [&] {
        const profile::Zone zone{mPhases.scan};
        total = 0;
        for (auto& record : mChunks) {
          record.offset = total;
          total += record.count;
        }
        if (total > std::numeric_limits<Index>::max()) {
          return StageStatus::kIndexOverflow;
        }
        auto offsets = output.offsets();
        // A region, so the tree reads the loop as the parallel work it is.
        const profile::Region region{mSlots, mArena.maxConcurrency(), elements};
        detail::parallelFor(mArena, 0, chunkCount, 1, [&](Index first, Index last) {
          for (Index chunk = first; chunk < last; ++chunk) {
            const auto chunkBegin = region.begin();
            auto& record = mChunks[chunk];
            auto running = static_cast<Index>(record.offset);
            bool overflow = false;
            for (Index element = record.firstElement; element < record.endElement; ++element) {
              offsets[element] = running;
              running += counts[element];
              overflow = overflow || counts[element] > Output::kMaxPerElement;
            }
            record.ordinalOverflow = overflow;
            region.end(detail::currentArenaThreadIndex(), chunkBegin);
          }
        });
        ordinalOverflow = std::ranges::any_of(mChunks, [](const Chunk& record) { return record.ordinalOverflow; });
        offsets[elements] = static_cast<Index>(total);
        return StageStatus::kComplete;
      };
      if (const auto scanned = scan(); scanned != StageStatus::kComplete) {
        return scanned;
      }
      profile::count(mPhases.generate, 0U, total);
      if (ordinalOverflow) {
        return StageStatus::kOrdinalOverflow;
      }
      if constexpr (requires(const Staged& staged) { generate.filterStaged(staged); }) {
        generate.filterStaged(Staged{*this, counts, output.offsets()});
        static_cast<void>(scan());
      }

      // place: one contiguous copy per chunk
      {
        const profile::Zone zone{mPhases.place};
        output.resizeOutput(static_cast<Index>(total));
        const profile::Region region{mSlots, mArena.maxConcurrency(), total};
        detail::parallelFor(mArena, 0, chunkCount, 1, [&](Index first, Index last) {
          for (Index chunk = first; chunk < last; ++chunk) {
            const auto chunkBegin = region.begin();
            const auto& record = mChunks[chunk];
            record.columns->copyTo(record.begin, output.output(), static_cast<Index>(record.offset), record.count);
            region.end(detail::currentArenaThreadIndex(), chunkBegin);
          }
        });
      }
      return StageStatus::kComplete;
    });
  }

  /// Run \a body(element) for every element in [0, \a elements), in chunks of
  /// \a elementsPerChunk. For work on disjoint parts of an output, such as
  /// sorting each element's range, which a device runs one thread per element.
  template <typename Body>
  void forEachElement(Index elements, Index elementsPerChunk, Body body)
  {
    const host_algorithms::Chunking chunking{elements, elementsPerChunk};
    const profile::Region region{mSlots, mArena.maxConcurrency(), elements};
    detail::parallelFor(mArena, 0, chunking.count(), 1, [&](Index first, Index last) {
      for (Index chunk = first; chunk < last; ++chunk) {
        const auto chunkBegin = region.begin();
        const auto end = chunking.end(chunk);
        for (auto element = chunking.begin(chunk); element < end; ++element) {
          body(element);
        }
        region.end(detail::currentArenaThreadIndex(), chunkBegin);
      }
    });
  }

  /// Sort \a indices by \a less, a strict total order on them, on this
  /// stage's task arena (`detail::parallelSort`): the serial sort's result,
  /// on the threads the arena allows and no others.
  template <typename Less>
  void sortIndices(std::span<std::uint32_t> indices, Less less)
  {
    detail::parallelSort(mArena, indices, less);
  }

  /// Sort \a keys ascending on this stage's task arena
  /// (`detail::parallelSortKeys`).
  void sortKeys(std::span<std::uint64_t> keys) { detail::parallelSortKeys(mArena, keys); }

  /// A layered generator's view of the records one depth group made, before
  /// the scan: their chunks and each element's count.
  class Generated
  {
   public:
    /// body(element, columns, at) for each record of the group: row \a at of
    /// the staging's \a columns (a const view). The chunks in parallel, each
    /// element's records in order on one thread.
    template <typename Body>
    void forEach(const Body& body) const
    {
      auto& stage = *mStage;
      const profile::Region region{stage.mSlots, stage.mArena.maxConcurrency(), static_cast<Index>(mChunks.size())};
      detail::parallelFor(stage.mArena, 0, static_cast<Index>(mChunks.size()), 1, [&](Index from, Index to) {
        for (Index at = from; at < to; ++at) {
          const auto chunkBegin = region.begin();
          const auto& chunk = stage.mChunks[mChunks[at]];
          const auto columns = std::as_const(*chunk.columns).view();
          Index record = chunk.begin;
          for (Index element = chunk.firstElement; element < chunk.endElement; ++element) {
            for (const Index next = record + mCounts[element]; record < next; ++record) {
              body(element, columns, record);
            }
          }
          region.end(detail::currentArenaThreadIndex(), chunkBegin);
        }
      });
    }

   private:
    friend class CpuStage;
    Generated(CpuStage& stage, std::span<const Index> counts, std::span<const Index> chunks) : mStage(&stage), mCounts(counts), mChunks(chunks) {}

    CpuStage* mStage = nullptr;
    std::span<const Index> mCounts;
    std::span<const Index> mChunks; ///< the group's, as `mGroupChunks` lists them
  };

  /// A filtering generator's view of the records staged by its run
  /// (`run`, `filterStaged`), after the raw scan: each element's records, and
  /// their compaction.
  class Staged
  {
   public:
    /// body(element, columns, at) for each record the elements in
    /// [\a begin, \a end) staged: row \a at of the staging's \a columns (a
    /// const view), so that a body reads only the columns it needs. The
    /// chunks in parallel, each element's records in order on one thread.
    template <typename Body>
    void forEach(Index begin, Index end, const Body& body) const
    {
      if (begin >= end) {
        return;
      }
      auto& stage = *mStage;
      const auto& chunks = stage.mChunks;
      // The chunks holding the elements: from the last that starts at or before begin.
      const auto first = static_cast<Index>((std::ranges::upper_bound(chunks, begin, {}, &Chunk::firstElement) - chunks.begin()) - 1);
      const auto last = static_cast<Index>(std::ranges::lower_bound(chunks, end, {}, &Chunk::firstElement) - chunks.begin());
      // A region, so the tree reads the loop as the parallel work it is.
      const profile::Region region{stage.mSlots, stage.mArena.maxConcurrency(), end - begin};
      detail::parallelFor(stage.mArena, first, last, 1, [&](Index from, Index to) {
        for (Index at = from; at < to; ++at) {
          const auto chunkBegin = region.begin();
          const auto& chunk = chunks[at];
          const auto columns = std::as_const(*chunk.columns).view();
          Index record = chunk.begin;
          for (Index element = chunk.firstElement; element < chunk.endElement; ++element) {
            const Index next = record + mCounts[element];
            if (element >= begin && element < end) {
              for (; record < next; ++record) {
                body(element, columns, record);
              }
            }
            record = next;
          }
          region.end(detail::currentArenaThreadIndex(), chunkBegin);
        }
      });
    }

    /// The staged records of the generator's run: their number, each
    /// record's number being its place in the raw canonical order.
    [[nodiscard]] Index size() const { return mOffsets[mCounts.size()]; }

    /// \a element's records: rows [first, first + count) of the staging's
    /// \a columns, the first of them record number \a raw.
    template <typename Columns>
    struct Segment {
      Columns columns;
      Index first = 0;
      Index count = 0;
      Index raw = 0;
    };

    /// \a element's records, for reading, from any thread.
    [[nodiscard]] auto segment(Index element) const
    {
      const auto& chunk = chunkOf(element);
      const auto columns = std::as_const(*chunk.columns).view();
      return Segment<std::remove_cvref_t<decltype(columns)>>{.columns = columns, .first = static_cast<Index>(chunk.begin + (mOffsets[element] - chunk.offset)), .count = mCounts[element], .raw = mOffsets[element]};
    }

    /// body(element, segment) for each element in [\a begin, \a end), its
    /// records writable in place (`Segment`). The chunks in parallel, each
    /// element on one thread.
    template <typename Body>
    void forEachSegment(Index begin, Index end, const Body& body) const
    {
      if (begin >= end) {
        return;
      }
      auto& stage = *mStage;
      const auto& chunks = stage.mChunks;
      const auto first = static_cast<Index>((std::ranges::upper_bound(chunks, begin, {}, &Chunk::firstElement) - chunks.begin()) - 1);
      const auto last = static_cast<Index>(std::ranges::lower_bound(chunks, end, {}, &Chunk::firstElement) - chunks.begin());
      const profile::Region region{stage.mSlots, stage.mArena.maxConcurrency(), end - begin};
      detail::parallelFor(stage.mArena, first, last, 1, [&](Index from, Index to) {
        for (Index at = from; at < to; ++at) {
          const auto chunkBegin = region.begin();
          const auto& chunk = chunks[at];
          const auto columns = chunk.columns->view();
          for (Index element = std::max(chunk.firstElement, begin); element < std::min(chunk.endElement, end); ++element) {
            body(element, Segment<std::remove_cvref_t<decltype(columns)>>{.columns = columns, .first = static_cast<Index>(chunk.begin + (mOffsets[element] - chunk.offset)), .count = mCounts[element], .raw = mOffsets[element]});
          }
          region.end(detail::currentArenaThreadIndex(), chunkBegin);
        }
      });
    }

    /// The staged records kept where \a keep(element, columns, at, raw) holds
    /// (as `forEach`, \a raw the record's number), in order, every chunk
    /// compacted in place in parallel, the elements' counts lowered to their
    /// kept records'.
    template <typename Keep>
    void compact(const Keep& keep) const
    {
      auto& stage = *mStage;
      const profile::Region region{stage.mSlots, stage.mArena.maxConcurrency(), mCounts.size()};
      detail::parallelFor(stage.mArena, 0, static_cast<Index>(stage.mChunks.size()), 1, [&](Index first, Index last) {
        for (Index at = first; at < last; ++at) {
          const auto chunkBegin = region.begin();
          auto& chunk = stage.mChunks[at];
          auto& columns = *chunk.columns;
          const auto view = std::as_const(columns).view();
          Index read = chunk.begin;
          Index write = chunk.begin;
          for (Index element = chunk.firstElement; element < chunk.endElement; ++element) {
            Index kept = 0U;
            for (Index i = 0U; i < mCounts[element]; ++i, ++read) {
              if (keep(element, view, read, static_cast<Index>(chunk.offset + (read - chunk.begin)))) {
                if (write != read) {
                  columns.write(write, columns.read(read));
                }
                ++write;
                ++kept;
              }
            }
            mCounts[element] = kept;
          }
          chunk.count = write - chunk.begin;
          region.end(detail::currentArenaThreadIndex(), chunkBegin);
        }
      });
    }

   private:
    friend class CpuStage;
    Staged(CpuStage& stage, std::span<Index> counts, std::span<const Index> offsets) : mStage(&stage), mCounts(counts), mOffsets(offsets) {}

    /// The chunk holding \a element's records.
    [[nodiscard]] const auto& chunkOf(Index element) const
    {
      const auto& chunks = mStage->mChunks;
      return *(std::ranges::upper_bound(chunks, element, {}, &Chunk::firstElement) - 1);
    }

    CpuStage* mStage = nullptr;
    std::span<Index> mCounts;
    std::span<const Index> mOffsets; ///< the raw scan's: each element's first record's number
  };

 private:
  /// Where one chunk's records sit before placement.
  struct Chunk {
    Index firstElement = 0;
    Index endElement = 0;
    Columns* columns = nullptr; ///< the staging block that holds them, from row `begin`
    Index begin = 0;
    Index count = 0;
    std::uint64_t offset = 0;
    bool ordinalOverflow = false; ///< an element of the chunk emitted more than an ordinal numbers
  };

  // Pool must outlive allocator-backed members, the thread buffers included.
  detail::TaskArena& mArena;
  profile::RegionSlots mSlots; ///< one per arena slot, for the chunk timings
  profile::StagePhases mPhases;
  std::shared_ptr<BoundedMemoryResource> mMemoryPool;
  std::vector<std::unique_ptr<ThreadBuffer>> mBuffers;
  BoundedVector<Chunk> mChunks;
  BoundedVector<Index> mLayerChunks;
  BoundedVector<Index> mGroupChunks; ///< the layered generation's chunks, depth by depth
};

} // namespace o2::gtrk

#endif // GTRK_TRACKING_CPUBACKEND_H_

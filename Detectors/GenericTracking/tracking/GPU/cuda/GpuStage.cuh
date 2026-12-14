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

/// \file GpuStage.cuh
/// \brief One stage's generate, scan and place on a device.
///
/// generate  one thread per element runs the stage's per-element function
///           with a DeviceEmitter: every emission takes a staging slot from a
///           64-bit atomic counter and records its element and its ordinal
///           within the element; the element's count goes to count[e].
/// scan      an exclusive scan of count over n + 1 entries, count[n] = 0, so
///           that offset[n] is the total.
/// place     one thread per staged record: record k of element e goes to
///           offset[e] + k.
///
/// The atomic decides where a record waits, never where it is placed, so the
/// output is the serial reference's (the tests' test/SerialReferences.h) whatever the
/// device's schedule.
///
/// Included only by the .cu sources of a backend library or its test library,
/// in the backend's namespace, so its instantiations stay private to that
/// library.

#ifndef GTRK_TRACKING_GPU_GPUSTAGE_CUH_
#define GTRK_TRACKING_GPU_GPUSTAGE_CUH_

#include "DeviceAlgorithms.cuh"
#include "Platform.cuh"
#include "StageBodies.cuh"

#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceStageOutput.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#include "GenericTracking/Tracking/StageOutput.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE
{

namespace stage_detail
{
/// A generator run layer by layer: its `body` over the elements between each
/// of `layerOrder`'s `layerBoundaries` (`Tracker::LayeredNeighbours`).
template <typename Generate>
concept LayeredGenerate = requires(const Generate& generate) {
  generate.layerBoundaries;
  generate.layerOrder;
  generate.body;
};
} // namespace stage_detail

/// The device backend's counterpart of CpuStage<S>: the same run and
/// statuses, on one stream and one arena.
template <template <template <class> class> class S>
class GpuStage
{
 public:
  using Output = DeviceStageOutput<S>;
  using Index = typename Output::Index;
  using Ordinal = typename Output::Ordinal;

  GpuStage(DeviceRuntime& runtime, DeviceArena& arena, DeviceStream& stream) : mRuntime(&runtime), mArena(&arena), mStream(&stream) {}

  /// The staging the next run starts with: the estimator's prediction.
  void prepareStaging(std::uint32_t records) { mCapacity = records; }
  [[nodiscard]] std::uint32_t stagingCapacity() const noexcept { return mCapacity; }
  /// Whether the last run's staging overflowed and was retried at the exact size.
  [[nodiscard]] bool stagingPredictionMissed() const noexcept { return mMissed; }

  /// Run \a generate(element, emitter) for every element of \a output and place
  /// the result canonically.
  template <typename Generate>
  StageStatus run(Output& output, const Generate& generate)
  {
    return runOver<false>(output, generate, nullptr, 0U);
  }

  /// `run` with only the \a listedCount elements \a listed names generated,
  /// every other element's count 0: the
  /// same records, placed the same, where the others emit nothing. \a listed
  /// is device memory that outlives the call.
  template <typename Generate>
  StageStatus run(Output& output, const Generate& generate, const Index* listed, Index listedCount)
  {
    return runOver<true>(output, generate, listed, listedCount);
  }

 private:
  /// `run` over every element, or over the \a Listed ones: chosen at compile
  /// time, so that a stage never run over a list has no listed kernel and one
  /// run over a list no unlisted one.
  template <bool Listed, typename Generate>
  StageStatus runOver(Output& output, const Generate& generate, const Index* listed, Index listedCount)
  {
    mMissed = false;
    mStaged = 0U;
    const Index elements = output.elementCount();
    if (elements >= static_cast<Index>(std::numeric_limits<std::int32_t>::max())) {
      return StageStatus::kIndexOverflow; // the scan's item count is an int on CUB and hipCUB
    }
    if (elements == 0U) {
      if (!output.allocateOutput(*mArena, 0U)) {
        return StageStatus::kOutOfMemory;
      }
      mRuntime->fill(output.offsets().data(), 0U, sizeof(Index), *mStream);
      output.setSize(0U);
      return StageStatus::kComplete;
    }
    for (std::int32_t attempt = 0; attempt < 2; ++attempt) {
      const StageStatus status = attemptRun<Listed>(output, generate, listed, listedCount);
      if (status != StageStatus::kStagingOverflow) {
        return status;
      }
      // Rung 2 of the overflow ladder: grow once to the exact size and keep it.
      mMissed = true;
      mCapacity = static_cast<std::uint32_t>(mStaged);
    }
    return StageStatus::kStagingOverflow;
  }

  /// One generate, and on success the scan and the placement. Staging and scan
  /// storage are on the scratch end and released on return; the work already
  /// queued on the stream keeps using them, and the next allocation there is
  /// only used by work queued after it on the same stream.
  template <bool Listed, typename Generate>
  StageStatus attemptRun(Output& output, const Generate& generate, const Index* listed, Index listedCount)
  {
    const Index elements = output.elementCount();
    auto scratch = mArena->scope(ArenaEnd::kScratch);
    DeviceSpan<stage_detail::StageWords> words;
    DeviceColumns<S> staged;
    DeviceSpan<Index> element;
    DeviceSpan<Ordinal> ordinal;
    if (!words.allocate(*mArena, 1U, ArenaEnd::kScratch) || !staged.allocate(*mArena, mCapacity, ArenaEnd::kScratch) || !element.allocate(*mArena, mCapacity, ArenaEnd::kScratch) || !ordinal.allocate(*mArena, mCapacity, ArenaEnd::kScratch)) {
      return StageStatus::kOutOfMemory;
    }
    auto* counts = output.counts().data();
    stage_detail::StageWords* const device = words.data();
    mRuntime->fill(device, 0U, sizeof(stage_detail::StageWords), *mStream);
    // The count after the last element, 0: the scan's last offset is the total.
    if constexpr (!Listed) {
      mRuntime->fill(counts + elements, 0U, sizeof(Index), *mStream);
    }

    const stage_detail::StagingState<S> state{
      .records = staged.view(),
      .element = element.data(),
      .ordinal = ordinal.data(),
      .counter = &device->counter,
      .ordinalOverflow = &device->ordinalOverflow,
      .capacity = static_cast<Counter>(mCapacity),
    };
    constexpr bool kLayered = stage_detail::LayeredGenerate<Generate>;
    if constexpr (Listed) {
      static_assert(!kLayered, "a layered generate runs over every element");
      mRuntime->fill(counts, 0U, (std::size_t{elements} + 1U) * sizeof(Index), *mStream);
      algorithms::forEach(*mRuntime, *mStream, listedCount, stage_detail::GenerateListed<S, Generate>{generate, state, listed, counts});
    } else if constexpr (kLayered) {
      // One thread per possible element: capped grids make lanes process
      // later elements alone after divergence.
      for (const auto layer : generate.layerOrder) {
        algorithms::forEach(*mRuntime, *mStream, elements, stage_detail::GenerateLayer<S, std::remove_cvref_t<decltype(generate.body)>>{generate.body, state, generate.layerBoundaries, static_cast<std::uint32_t>(layer), counts});
      }
    } else {
      algorithms::forEach(*mRuntime, *mStream, elements, stage_detail::GenerateElements<S, Generate>{generate, state, counts});
    }

    // The one read-back of a stage: the counter is the total, since every
    // emission counted in both its element and here.
    stage_detail::StageWords host{};
    download(words, &host, 1U, *mStream);
    mStream->synchronize();
    const Counter emitted = host.counter;
    const std::uint32_t overflowed = host.ordinalOverflow;
    mStaged = emitted;

    // Failures in the serial reference's order.
    if (overflowed != 0U) {
      return StageStatus::kOrdinalOverflow;
    }
    if (emitted > std::numeric_limits<Index>::max()) {
      return StageStatus::kIndexOverflow;
    }
    if (emitted > mCapacity) {
      return StageStatus::kStagingOverflow;
    }
    // The scan before the output: a refusal of either leaves the base end as
    // the run found it, counts and offsets only. run() keeps elements below
    // INT_MAX, the scan's item count.
    const auto total = static_cast<Index>(emitted);
    const StageStatus scanned = algorithms::exclusiveScan(*mRuntime, *mArena, *mStream, std::as_const(output.counts()).data(), output.offsets().data(), elements + 1U);
    if (scanned != StageStatus::kComplete || !output.allocateOutput(*mArena, total)) {
      return StageStatus::kOutOfMemory;
    }

    algorithms::forEach(*mRuntime, *mStream, total, stage_detail::PlaceRecords<S>{std::as_const(staged).view(), element.data(), ordinal.data(), output.offsets().data(), output.view()});
    output.setSize(total);
    return StageStatus::kComplete;
  }

  DeviceRuntime* mRuntime = nullptr;
  DeviceArena* mArena = nullptr;
  DeviceStream* mStream = nullptr;
  std::uint32_t mCapacity = 1024U;
  std::uint64_t mStaged = 0U;
  bool mMissed = false;
};

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE

#endif // GTRK_TRACKING_GPU_GPUSTAGE_CUH_

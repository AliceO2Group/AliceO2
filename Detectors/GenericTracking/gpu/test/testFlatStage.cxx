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

/// \file testFlatStage.cxx
/// \brief The flat candidate list against the serial reference:
///        `flat::runFlat` over the
///        synthetic candidates, its output downloaded and compared byte for
///        byte with `StageOutput::runSerial` of the same walk and test --
///        counts, offsets and every column -- over whole runs, listed runs,
///        forced chunks, a source past the ordinal's reach and empty runs.
///        Built once per backend; needs the device.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK FlatStage
#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/StageOutput.h"

#include "DeviceTestFixture.h"
#include "DeviceTestKernels.h"
#include "SerialReferences.h"
#include "StageOutputComparison.h"
#include "SyntheticStage.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>

namespace o2::gtrk
{
namespace
{

using namespace device_test;
using Output = StageOutput<TrackletT>;
using synthetic::Kind;

/// The host's serial reference: the same candidates, the same test.
std::unique_ptr<Output> serial(Kind kind, std::uint32_t divisor, std::uint32_t elements, StageStatus expected = StageStatus::kComplete) { return serialOutput<TrackletT>(synthetic::FlatGenerator{.count = {.kind = kind}, .accept = {.divisor = divisor}}, elements, expected); }

std::unique_ptr<DeviceRun<FlatRunInfo>> onDevice(DeviceRuntime& device, DeviceArena& arena, Kind kind, std::uint32_t divisor, std::uint32_t elements, bool listed = false, std::uint32_t maxChunkPairs = 0U, std::uint32_t skewElement = ~0U, std::int32_t skew = 0, std::uint32_t parts = 1U)
{
  return runOnDevice<FlatRunInfo>(device, [&](DeviceStream& stream, Output& output, FlatRunInfo& info) { return kernels().runFlatSynthetic(device, stream, arena, kind, divisor, elements, listed, maxChunkPairs, skewElement, skew, parts, output, info); });
}

} // namespace

/// With every candidate accepted the flat run is the staged run: the
/// canonical sample output, record for record.
BOOST_AUTO_TEST_CASE(TheSampleGivesTheCanonicalOutput)
{
  auto* device = runtime();
  DeviceArena arena{*device, block(kArenaBytes)};
  const auto run = onDevice(*device, arena, Kind::kSample, 0U, 5U);
  BOOST_REQUIRE((run->status == StageStatus::kComplete));
  const std::array<std::uint32_t, 6> offsets{0, 1, 3, 3, 5, 5};
  BOOST_TEST(std::ranges::equal(run->output.offsets(), offsets));
  BOOST_TEST(run->output.size() == 5U);
  BOOST_TEST(run->info.report.candidates == 5U);
  BOOST_TEST(run->info.report.chunks == 1U);
  BOOST_TEST(run->info.report.largest == 2U);
  BOOST_TEST(sameStageOutput(run->output, *serial(Kind::kSample, 0U, 5U)));
}

/// The test refuses a third of the candidates: the records, their order and
/// the counts are the serial loop's, for each kind of element count.
BOOST_AUTO_TEST_CASE(TheDeviceMatchesTheSerialReference)
{
  auto* device = runtime();
  DeviceArena arena{*device, block(kArenaBytes)};
  for (const Kind kind : {Kind::kSample, Kind::kUneven, Kind::kIrregular}) {
    for (const std::uint32_t divisor : {0U, 2U, 3U}) {
      const auto reference = serial(kind, divisor, 97U);
      const auto run = onDevice(*device, arena, kind, divisor, 97U);
      BOOST_REQUIRE((run->status == StageStatus::kComplete));
      BOOST_TEST_INFO("kind " << static_cast<std::int32_t>(kind) << " divisor " << divisor);
      BOOST_TEST(sameStageOutput(run->output, *reference));
    }
  }
  constexpr std::uint32_t kLarge = 200000U;
  const auto reference = serial(Kind::kIrregular, 3U, kLarge);
  const auto run = onDevice(*device, arena, Kind::kIrregular, 3U, kLarge);
  BOOST_REQUIRE((run->status == StageStatus::kComplete));
  BOOST_TEST(run->output.size() == reference->size());
  BOOST_TEST(sameStageOutput(run->output, *reference));
  BOOST_TEST_MESSAGE(device->backend() << ": " << kLarge << " elements, " << run->info.report.candidates << " candidates, " << run->output.size() << " records, " << run->info.report.chunks << " chunk(s), " << run->info.report.readbacks << " readbacks");
}

/// Chunks of one, seven and a thousand pairs cut the list inside elements;
/// the chunks' outputs concatenate into the one-chunk run's.
BOOST_AUTO_TEST_CASE(ChunksConcatenate)
{
  auto* device = runtime();
  DeviceArena arena{*device, block(kArenaBytes)};
  constexpr std::uint32_t kElements = 2000U;
  const auto reference = serial(Kind::kIrregular, 3U, kElements);
  const auto whole = onDevice(*device, arena, Kind::kIrregular, 3U, kElements);
  BOOST_REQUIRE((whole->status == StageStatus::kComplete));
  BOOST_TEST(whole->info.report.chunks == 1U);
  for (const std::uint32_t chunk : {1U, 7U, 1000U}) {
    const auto run = onDevice(*device, arena, Kind::kIrregular, 3U, kElements, false, chunk);
    BOOST_REQUIRE((run->status == StageStatus::kComplete));
    BOOST_TEST(run->info.report.chunks > 1U);
    BOOST_TEST(run->info.report.candidates == whole->info.report.candidates);
    BOOST_TEST_INFO("chunks of " << chunk);
    BOOST_TEST(sameStageOutput(run->output, *reference));
    BOOST_TEST_INFO("chunks of " << chunk);
    BOOST_TEST(sameStageOutput(run->output, whole->output));
  }
}

/// A fill that meets another number of candidates than its element's count
/// -- one fewer, one more, or some where the count met none -- ends the run
/// with kFillMismatch, in one chunk and in chunks that cut the list.
/// kIrregular: element 3 has (7 * 3) mod 11 = 10 candidates, element 11 none.
BOOST_AUTO_TEST_CASE(AFillAgainstItsCountEndsTheRun)
{
  auto* device = runtime();
  DeviceArena arena{*device, block(kArenaBytes)};
  constexpr std::uint32_t kElements = 200U;
  for (const std::uint32_t chunk : {0U, 1U, 7U}) {
    for (const auto& [element, skew] : {std::pair{3U, -1}, std::pair{3U, 1}, std::pair{11U, 1}}) {
      const auto run = onDevice(*device, arena, Kind::kIrregular, 3U, kElements, false, chunk, element, skew);
      BOOST_TEST_INFO("element " << element << ", skew " << skew << ", chunks of " << chunk);
      BOOST_TEST((run->status == StageStatus::kFillMismatch));
    }
  }
}

/// Over a list -- every element that emits and every third of the rest --
/// the output is the full run's: the rest's counts are 0.
BOOST_AUTO_TEST_CASE(AListedRunGivesTheFullOutput)
{
  auto* device = runtime();
  DeviceArena arena{*device, block(kArenaBytes)};
  constexpr std::uint32_t kElements = 2000U;
  for (const Kind kind : {Kind::kUneven, Kind::kIrregular}) {
    const auto reference = serial(kind, 3U, kElements);
    const auto run = onDevice(*device, arena, kind, 3U, kElements, true);
    BOOST_REQUIRE((run->status == StageStatus::kComplete));
    BOOST_TEST(run->info.listed < kElements);
    BOOST_TEST_INFO("kind " << static_cast<std::int32_t>(kind));
    BOOST_TEST(sameStageOutput(run->output, *reference));
    const auto chunked = onDevice(*device, arena, kind, 3U, kElements, true, 5U);
    BOOST_REQUIRE((chunked->status == StageStatus::kComplete));
    BOOST_TEST_INFO("kind " << static_cast<std::int32_t>(kind) << " in chunks");
    BOOST_TEST(sameStageOutput(chunked->output, *reference));
  }
}

/// The list in parts run from the last to the first, some without an element
/// or without a candidate, whole and in chunks that cut their elements: the
/// output is the one-part run's, and before each part every record of the
/// parts already run is there.
BOOST_AUTO_TEST_CASE(PartsGiveTheOnePartOutput)
{
  auto* device = runtime();
  DeviceArena arena{*device, block(kArenaBytes)};
  for (const std::uint32_t elements : {5U, 2000U}) {
    const auto reference = serial(Kind::kIrregular, 3U, elements);
    for (const bool listed : {false, true}) {
      for (const std::uint32_t parts : {2U, 7U}) {
        for (const std::uint32_t chunk : {0U, 1U, 7U, 1000U}) {
          if (chunk == 1U && elements > 5U) {
            continue; // thousands of launches for what 5 elements show
          }
          const auto run = onDevice(*device, arena, Kind::kIrregular, 3U, elements, listed, chunk, ~0U, 0, parts);
          BOOST_TEST_CONTEXT(elements << " elements, listed " << listed << ", " << parts << " parts, chunks of " << chunk)
          {
            BOOST_REQUIRE((run->status == StageStatus::kComplete));
            BOOST_TEST(sameStageOutput(run->output, *reference));
            if (!listed && elements > parts) {
              for (std::uint32_t part = 0U; part < parts; ++part) {
                BOOST_TEST(run->info.acceptedBefore[part] == reference->size() - reference->offsets()[elements * (part + 1U) / parts]);
              }
            }
          }
        }
      }
    }
  }
}

/// An element with more candidates than an ordinal numbers is no concern of
/// the list; its accepted records are, as the staging's limit: past it the
/// run reports the overflow the serial reference reports.
BOOST_AUTO_TEST_CASE(AnOversizedElementIsCountedNotNumbered)
{
  auto* device = runtime();
  DeviceArena arena{*device, block(kArenaBytes)};
  constexpr std::uint32_t kElements = 4U;
  const auto reference = serial(Kind::kOverflow, 3U, kElements);
  const auto run = onDevice(*device, arena, Kind::kOverflow, 3U, kElements);
  BOOST_REQUIRE((run->status == StageStatus::kComplete));
  BOOST_TEST(run->info.report.largest == Output::kMaxPerElement + 1U);
  BOOST_TEST(sameStageOutput(run->output, *reference));
  const auto chunked = onDevice(*device, arena, Kind::kOverflow, 3U, kElements, false, 4096U);
  BOOST_REQUIRE((chunked->status == StageStatus::kComplete));
  BOOST_TEST(chunked->info.report.chunks > 1U);
  BOOST_TEST(sameStageOutput(chunked->output, *reference));

  serial(Kind::kOverflow, 0U, kElements, StageStatus::kOrdinalOverflow);
  const auto overflow = onDevice(*device, arena, Kind::kOverflow, 0U, kElements);
  BOOST_TEST((overflow->status == StageStatus::kOrdinalOverflow));
}

/// No elements, and elements with no candidates: a complete, empty output.
BOOST_AUTO_TEST_CASE(EmptyRunsComplete)
{
  auto* device = runtime();
  DeviceArena arena{*device, block(kArenaBytes)};
  const auto none = onDevice(*device, arena, Kind::kIrregular, 3U, 0U);
  BOOST_REQUIRE((none->status == StageStatus::kComplete));
  BOOST_TEST(none->output.size() == 0U);
  BOOST_TEST(none->info.report.candidates == 0U);
  // Elements without candidates first (kIrregular's element 0), last
  // (kUneven's past the 40th) and alone.
  for (const auto& [kind, elements, empty] : {std::tuple{Kind::kIrregular, 11U, 0U}, std::tuple{Kind::kUneven, 60U, 59U}, std::tuple{Kind::kEmpty, 60U, 0U}}) {
    const auto reference = serial(kind, 3U, elements);
    const auto run = onDevice(*device, arena, kind, 3U, elements);
    BOOST_REQUIRE((run->status == StageStatus::kComplete));
    BOOST_TEST_INFO("kind " << static_cast<std::int32_t>(kind));
    BOOST_TEST(sameStageOutput(run->output, *reference));
    BOOST_TEST(run->output.counts()[empty] == 0U);
    BOOST_TEST((run->output.size() == 0U) == (kind == Kind::kEmpty));
  }
}

} // namespace o2::gtrk

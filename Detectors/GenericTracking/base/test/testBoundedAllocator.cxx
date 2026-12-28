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

#define BOOST_TEST_MODULE GenericTrackingBoundedAllocator
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include "GenericTracking/Base/BoundedAllocator.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>

using namespace o2::gtrk;

namespace
{
class ThrowingResource final : public std::pmr::memory_resource
{
  void* do_allocate(size_t /*bytes*/, size_t /*alignment*/) final { throw std::bad_alloc{}; }
  void do_deallocate(void* /*p*/, size_t /*bytes*/, size_t /*alignment*/) final {}
  [[nodiscard]] bool do_is_equal(const std::pmr::memory_resource& other) const noexcept final { return this == &other; }
};

// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions): the throwing copy is the point; moves fall back to it
struct ThrowingCopy {
  static inline std::int32_t copiesBeforeFailure = -1;
  ThrowingCopy() = default;
  ThrowingCopy(const ThrowingCopy& /*unused*/)
  {
    if (copiesBeforeFailure == 0) {
      throw std::runtime_error{"copy"};
    }
    if (copiesBeforeFailure > 0) {
      --copiesBeforeFailure;
    }
  }
  ThrowingCopy& operator=(const ThrowingCopy&) = default;
};
} // namespace

BOOST_AUTO_TEST_CASE(HugeRequestCannotWrapPastBudget)
{
  BoundedMemoryResource pool;
  void* held = pool.allocate(8);
  BOOST_CHECK_THROW(static_cast<void>(pool.allocate(std::numeric_limits<size_t>::max())), BoundedMemoryResource::MemoryLimitExceeded); // NOLINT(clang-analyzer-cplusplus.NewDeleteLeaks): the allocation throws, which the check asserts
  BOOST_CHECK_EQUAL(pool.getUsedMemory(), 8U);
  BOOST_CHECK_EQUAL(pool.getThrowCount(), 1U);
  pool.deallocate(held, 8);
  BOOST_CHECK_EQUAL(pool.getUsedMemory(), 0U);
}

BOOST_AUTO_TEST_CASE(UpstreamFailureRollsBackReservedBytes)
{
  ThrowingResource upstream;
  BoundedMemoryResource pool{1024, &upstream};
  BOOST_CHECK_THROW(static_cast<void>(pool.allocate(16)), std::bad_alloc); // NOLINT(clang-analyzer-cplusplus.NewDeleteLeaks): the allocation throws, which the check asserts
  BOOST_CHECK_EQUAL(pool.getUsedMemory(), 0U);
  BOOST_CHECK_EQUAL(pool.getAllocationCount(), 0U);
  BOOST_CHECK_EQUAL(pool.getAllocatedBytes(), 0U);
}

BOOST_AUTO_TEST_CASE(LegacyMutableBudgetAndStagePeakArePreserved)
{
  BoundedMemoryResource pool{64};
  void* first = pool.allocate(16);
  BOOST_CHECK_THROW(pool.setMaxMemory(8), BoundedMemoryResource::MemoryLimitExceeded);
  BOOST_CHECK_EQUAL(pool.getMaxMemory(), 64U);
  const size_t previousPeak = pool.resetPeakMemory();
  BOOST_CHECK_EQUAL(previousPeak, 16U);
  BOOST_CHECK_EQUAL(pool.getPeakMemoryDelta(), 0U);
  pool.setMaxMemory(24);
  void* second = pool.allocate(8);
  BOOST_CHECK_EQUAL(pool.getPeakMemoryDelta(), 8U);
  BOOST_CHECK_THROW(static_cast<void>(pool.allocate(1)), BoundedMemoryResource::MemoryLimitExceeded); // NOLINT(clang-analyzer-cplusplus.NewDeleteLeaks): the allocation throws, which the check asserts
  pool.deallocate(second, 8);
  pool.deallocate(first, 16);
  BOOST_CHECK_EQUAL(pool.getAllocationCount(), 2U);
  BOOST_CHECK_EQUAL(pool.getAllocatedBytes(), 24U);
  BOOST_CHECK_EQUAL(pool.resetPeakMemory(), 24U);
  pool.raisePeakMemory(24);
  BOOST_CHECK_EQUAL(pool.getPeakMemory(), 24U);
}

BOOST_AUTO_TEST_CASE(FailedRebuildLeavesValidVectorOnRequestedResource)
{
  BoundedMemoryResource pool{64};
  BoundedVector<std::int32_t> values{&pool};
  values.assign(8, 7);
  BOOST_CHECK_THROW(clearResizeBoundedVector(values, 32, &pool, 3), BoundedMemoryResource::MemoryLimitExceeded);
  BOOST_CHECK(values.empty());
  BOOST_CHECK_EQUAL(pool.getUsedMemory(), 0U);
  BOOST_CHECK(values.get_allocator().resource() == &pool);
  values.push_back(9);
  BOOST_CHECK_EQUAL(values.front(), 9);
}

BOOST_AUTO_TEST_CASE(ElementConstructorFailureLeavesVectorDestructible)
{
  BoundedMemoryResource pool;
  BoundedVector<ThrowingCopy> values{&pool};
  values.resize(2);
  const ThrowingCopy sample;
  ThrowingCopy::copiesBeforeFailure = 1;
  // The by-value default argument succeeds; assign throws after rebuilding.
  // assign gives the basic guarantee only: what the vector holds after the
  // throw is the library's (libstdc++ leaves it empty, libc++ does not), so
  // the checks are that it is destructible and that its storage returns.
  BOOST_CHECK_THROW(clearResizeBoundedVector(values, 4, &pool, sample), std::runtime_error);
  ThrowingCopy::copiesBeforeFailure = -1;
  deepVectorClear(values);
  BOOST_CHECK_EQUAL(pool.getUsedMemory(), 0U);
  values.resize(1);
}

BOOST_AUTO_TEST_CASE(ResizeReusesCapacityAndHonorsResourceChanges)
{
  BoundedMemoryResource first;
  BoundedMemoryResource second;
  BoundedVector<std::int32_t> values{&first};
  values.reserve(16);
  const auto allocations = first.getAllocationCount();
  auto* storage = values.data();
  resizeBoundedVector(values, 8);
  BOOST_CHECK(values.data() == storage);
  BOOST_CHECK_EQUAL(first.getAllocationCount(), allocations);
  resizeBoundedVector(values, 4, &second);
  BOOST_CHECK(values.get_allocator().resource() == &second);
  BOOST_CHECK_EQUAL(first.getUsedMemory(), 0U);
}

/// Memory that holds `kHeld` in every byte.
class HeldMemory final : public std::pmr::memory_resource
{
 public:
  static constexpr std::uint8_t kHeld = 0x5AU;

 private:
  void* do_allocate(std::size_t bytes, std::size_t alignment) final
  {
    return std::memset(std::pmr::new_delete_resource()->allocate(bytes, alignment), kHeld, bytes);
  }
  void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) final { std::pmr::new_delete_resource()->deallocate(p, bytes, alignment); }
  [[nodiscard]] bool do_is_equal(const std::pmr::memory_resource& other) const noexcept final { return this == &other; }
};

/// An element with a default member initialiser, which must not run either.
struct Initialised {
  std::uint32_t value = 7U;
};

BOOST_AUTO_TEST_CASE(ElementsToRewriteAreLeftAsTheMemoryHoldsThem)
{
  constexpr std::uint32_t kHeld = 0x5A5A5A5AU;
  BoundedMemoryResource pool{std::make_unique<HeldMemory>()};
  BoundedVector<Initialised> values{&pool};
  resizeBoundedVector(values, 4);
  BOOST_CHECK(std::ranges::all_of(values, [](const Initialised& element) { return element.value == kHeld; }));
  BOOST_CHECK_EQUAL(pool.getUsedMemory(), 4U * sizeof(Initialised));
  // Grown past the capacity: the old elements move, the added ones stay unwritten.
  for (auto& element : values) {
    element.value = 1U;
  }
  resizeUnwritten(values, 9);
  BOOST_REQUIRE_EQUAL(values.size(), 9U);
  for (std::uint32_t i = 0; i < values.size(); ++i) {
    BOOST_CHECK_EQUAL(values[i].value, i < 4U ? 1U : kHeld);
  }
  // A plain resize writes what it adds.
  values.resize(20);
  BOOST_CHECK_EQUAL(values.back().value, 7U);
}

BOOST_AUTO_TEST_CASE(NestedVectorsAndArraysRetainLegacyClearSemantics)
{
  BoundedMemoryResource first;
  BoundedMemoryResource second;
  std::vector<BoundedVector<std::int32_t>> nested;
  clearResizeBoundedVector(nested, 3, &first);
  for (auto& values : nested) {
    values.assign(4, 5);
  }
  deepVectorClear(nested, &second);
  BOOST_CHECK_EQUAL(nested.size(), 3U);
  BOOST_CHECK_EQUAL(first.getUsedMemory(), 0U);
  for (const auto& values : nested) {
    BOOST_CHECK(values.empty());
    BOOST_CHECK(values.get_allocator().resource() == &second);
  }
  std::array<BoundedVector<std::int32_t>, 2> array;
  for (auto& values : array) {
    clearResizeBoundedVector(values, 4, &second, 7);
  }
  BOOST_CHECK_EQUAL(array[0][0], 7);
  deepVectorClear(array, &first);
  BOOST_CHECK_EQUAL(second.getUsedMemory(), 0U);
  BOOST_CHECK(array[0].get_allocator().resource() == &first);
}

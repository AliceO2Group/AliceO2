// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

#include "Framework/SlotPool.h"
#include <catch_amalgamated.hpp>

#include <atomic>
#include <set>
#include <thread>
#include <vector>

using namespace o2::framework;

TEST_CASE("SlotPool hands out every slot exactly once")
{
  SlotPool pool(4);
  REQUIRE(pool.capacity() == 4);
  REQUIRE(pool.available() == 4);

  std::set<uint32_t> seen;
  for (int i = 0; i < 4; ++i) {
    uint32_t index = 99;
    REQUIRE(pool.take(index));
    CHECK(index < 4);
    CHECK(seen.insert(index).second);
  }
  CHECK(pool.available() == 0);

  uint32_t none = 99;
  CHECK_FALSE(pool.take(none));

  for (uint32_t index : seen) {
    pool.give(index);
  }
  CHECK(pool.available() == 4);
  uint32_t again = 99;
  CHECK(pool.take(again));
}

TEST_CASE("SlotPool rounds the capacity up to something x9 accepts")
{
  CHECK(SlotPool(3).capacity() == 4);
  CHECK(SlotPool(0).capacity() == 2);
}

TEST_CASE("SlotPool never hands the same slot to two threads")
{
  // The whole point of the pool. A std::vector used as a stack passes the
  // single-threaded cases above and fails this one.
  constexpr size_t CAPACITY = 16;
  constexpr int THREADS = 8;
  constexpr int ROUNDS = 2000;
  SlotPool pool(CAPACITY);

  // One counter per slot, incremented while the slot is held. Anything other
  // than 1 seen by its holder means two threads were given it at once.
  std::vector<std::atomic<int>> occupancy(CAPACITY);
  std::atomic<int> collisions = 0;
  std::atomic<int> taken = 0;

  std::vector<std::thread> threads;
  for (int t = 0; t < THREADS; ++t) {
    threads.emplace_back([&]() {
      for (int i = 0; i < ROUNDS; ++i) {
        uint32_t index = 0;
        if (!pool.take(index)) {
          continue;
        }
        taken++;
        if (occupancy[index].fetch_add(1) != 0) {
          collisions++;
        }
        occupancy[index].fetch_sub(1);
        pool.give(index);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

  CHECK(collisions == 0);
  // Fewer threads than slots, so a slot was always free: a refusal could only
  // have been contention mistaken for an empty pool.
  CHECK(taken == THREADS * ROUNDS);
  CHECK(pool.available() == CAPACITY);
}

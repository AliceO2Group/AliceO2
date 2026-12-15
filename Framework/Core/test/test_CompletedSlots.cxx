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

#include "Framework/CompletedSlots.h"
#include "Framework/DataModelViews.h"
#include "Framework/DataProcessingHeader.h"
#include "Headers/DataHeader.h"
#include "Headers/Stack.h"
#include <fairmq/Message.h>
#include <fairmq/TransportFactory.h>
#include <catch_amalgamated.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>

using namespace o2::framework;
using DataHeader = o2::header::DataHeader;
using Stack = o2::header::Stack;

namespace
{
fair::mq::MessagePtr makeHeader(fair::mq::TransportFactory* transport)
{
  DataHeader dh{};
  dh.dataOrigin = "TPC";
  dh.dataDescription = "CLUSTERS";
  dh.subSpecification = 0;
  dh.splitPayloadParts = 1;
  dh.splitPayloadIndex = 0;
  dh.payloadSize = sizeof(uint32_t);
  DataProcessingHeader dph{0, 1};
  Stack stack{dh, dph};
  auto msg = transport->CreateMessage(stack.size());
  memcpy(msg->GetData(), stack.data(), stack.size());
  return msg;
}

/// One input holding one stamped part, so a popped arena can be identified.
SlotArena makeArena(fair::mq::TransportFactory* transport, uint32_t stamp)
{
  SlotArena arena(1);
  std::vector<fair::mq::MessagePtr> msgs;
  msgs.emplace_back(makeHeader(transport));
  msgs.emplace_back(transport->CreateMessage(sizeof(uint32_t)));
  memcpy(msgs[1]->GetData(), &stamp, sizeof(stamp));
  arena.appendToInput(0, msgs);
  return arena;
}

uint32_t stampOf(SlotArena& arena)
{
  auto cell = arena.cell(0);
  auto& payload = cell | get_payload{0, 0};
  uint32_t seen = 0;
  memcpy(&seen, payload->GetData(), sizeof(seen));
  return seen;
}
} // namespace

// The description travels through an x9 inbox, which memcpys fixed-size
// messages. If it ever stops being trivially copyable it will be copied
// bytewise anyway, silently.
static_assert(std::is_trivially_copyable_v<CompletedSlot>,
              "CompletedSlot goes through an x9 inbox and must stay a POD");

TEST_CASE("CompletedSlots hands an arena from one side to the other")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  CompletedSlots completed(4);
  REQUIRE(completed.capacity() == 4);
  REQUIRE(completed.available() == 4);

  auto arena = makeArena(transport.get(), 1234);
  CompletedSlot what{.slot = TimesliceSlot{2},
                     .op = CompletionPolicy::CompletionOp::Consume,
                     .timeslice = 7,
                     .oldestPossibleOutput = 3};
  REQUIRE(completed.push(arena, what));
  // The arena was taken, not copied.
  REQUIRE(arena.numInputs() == 0);
  REQUIRE(completed.available() == 3);

  CompletedSlot got{};
  REQUIRE(completed.pop(got));
  CHECK(got.slot.index == 2);
  CHECK(got.op == CompletionPolicy::CompletionOp::Consume);
  CHECK(got.timeslice == 7);
  CHECK(got.oldestPossibleOutput == 3);
  CHECK(stampOf(completed.arena(got.arena)) == 1234);

  completed.release(got.arena);
  CHECK(completed.available() == 4);
  CHECK(completed.arena(got.arena).totalMessages() == 0);
}

TEST_CASE("CompletedSlots keeps each arena with its own description")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  CompletedSlots completed(4);

  for (uint32_t i = 0; i < 4; ++i) {
    auto arena = makeArena(transport.get(), 100 + i);
    CompletedSlot what{.slot = TimesliceSlot{i}, .timeslice = i};
    REQUIRE(completed.push(arena, what));
  }
  REQUIRE(completed.available() == 0);

  // Order is preserved, and every description still points at its own arena.
  for (uint32_t i = 0; i < 4; ++i) {
    CompletedSlot got{};
    REQUIRE(completed.pop(got));
    CHECK(got.slot.index == i);
    CHECK(got.timeslice == i);
    CHECK(stampOf(completed.arena(got.arena)) == 100 + i);
    completed.release(got.arena);
  }
  CHECK(completed.available() == 4);
}

TEST_CASE("CompletedSlots leaves the arena alone when it is full")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  CompletedSlots completed(2);

  auto first = makeArena(transport.get(), 1);
  auto second = makeArena(transport.get(), 2);
  REQUIRE(completed.push(first, {}));
  REQUIRE(completed.push(second, {}));
  REQUIRE(completed.available() == 0);

  // Full is an ordinary answer, not an error: the caller keeps the arena and
  // can offer it again, which is what leaves a slot ready to be retried.
  auto rejected = makeArena(transport.get(), 3);
  REQUIRE_FALSE(completed.push(rejected, {}));
  REQUIRE(rejected.numInputs() == 1);
  CHECK(stampOf(rejected) == 3);

  CompletedSlot got{};
  REQUIRE(completed.pop(got));
  completed.release(got.arena);
  // Space came back, so the same arena goes through unchanged.
  REQUIRE(completed.push(rejected, {}));
  CHECK(rejected.numInputs() == 0);
}

TEST_CASE("CompletedSlots pops nothing when empty")
{
  CompletedSlots completed(2);
  CompletedSlot got{};
  CHECK_FALSE(completed.pop(got));
}

TEST_CASE("CompletedSlots rounds the capacity up to something x9 accepts")
{
  // x9_create_inbox only takes an even, non-zero size and returns null
  // otherwise, so an odd request has to be rounded rather than passed through.
  CompletedSlots odd(3);
  CHECK(odd.capacity() == 4);
  CHECK(odd.available() == 4);

  CompletedSlots zero(0);
  CHECK(zero.capacity() == 2);

  // And the rounded-up one is actually usable, not merely constructed.
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  auto arena = makeArena(transport.get(), 42);
  REQUIRE(odd.push(arena, {}));
  CompletedSlot got{};
  REQUIRE(odd.pop(got));
  CHECK(stampOf(odd.arena(got.arena)) == 42);
}

TEST_CASE("CompletedSlots capacity is configurable")
{
  CHECK(completedSlotsCapacity() == DEFAULT_COMPLETED_SLOTS_CAPACITY);

  setenv("DPL_COMPLETED_SLOTS_CAPACITY", "8", 1);
  CHECK(completedSlotsCapacity() == 8);

  // A value which makes no sense falls back rather than producing an unusable
  // queue.
  setenv("DPL_COMPLETED_SLOTS_CAPACITY", "not-a-number", 1);
  CHECK(completedSlotsCapacity() == DEFAULT_COMPLETED_SLOTS_CAPACITY);
  setenv("DPL_COMPLETED_SLOTS_CAPACITY", "0", 1);
  CHECK(completedSlotsCapacity() == DEFAULT_COMPLETED_SLOTS_CAPACITY);

  unsetenv("DPL_COMPLETED_SLOTS_CAPACITY");
  CHECK(completedSlotsCapacity() == DEFAULT_COMPLETED_SLOTS_CAPACITY);
}

TEST_CASE("CompletedSlots loses nothing with several threads pushing and popping")
{
  // With the non-spinning x9 write, two pushers or two poppers are enough for
  // the inbox to wedge: everything pushed after that point is never popped.
  constexpr int THREADS = 4;
  constexpr uint64_t ROUNDS = 20000;
  CompletedSlots completed(8);
  std::vector<std::atomic<int>> seen(THREADS * ROUNDS);
  std::atomic<uint64_t> popped = 0;
  std::atomic<bool> stop = false;

  std::vector<std::thread> threads;
  for (int t = 0; t < THREADS; ++t) {
    threads.emplace_back([&, t]() {
      for (uint64_t i = 0; i < ROUNDS && !stop; ++i) {
        SlotArena arena;
        while (!completed.push(arena, {.timeslice = t * ROUNDS + i}) && !stop) {
        }
      }
    });
    threads.emplace_back([&]() {
      while (!stop) {
        CompletedSlot got{};
        if (completed.pop(got)) {
          seen[got.timeslice]++;
          completed.release(got.arena);
          popped++;
        }
      }
    });
  }

  uint64_t last = 0;
  auto lastProgress = std::chrono::steady_clock::now();
  while (popped < THREADS * ROUNDS && std::chrono::steady_clock::now() - lastProgress < std::chrono::seconds(5)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (popped != last) {
      last = popped;
      lastProgress = std::chrono::steady_clock::now();
    }
  }
  stop = true;
  for (auto& thread : threads) {
    thread.join();
  }
  REQUIRE(popped == THREADS * ROUNDS);
  int wrong = 0;
  for (auto& count : seen) {
    wrong += count != 1;
  }
  CHECK(wrong == 0);
  CHECK(completed.available() == completed.capacity());
}

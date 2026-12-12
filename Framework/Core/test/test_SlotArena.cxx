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

#include "Framework/SlotArena.h"
#include "Framework/DataModelViews.h"
#include "Framework/DataProcessingHeader.h"
#include "Headers/DataHeader.h"
#include "Headers/Stack.h"
#include <fairmq/Message.h>
#include <fairmq/TransportFactory.h>
#include <catch_amalgamated.hpp>

using namespace o2::framework;
using DataHeader = o2::header::DataHeader;
using Stack = o2::header::Stack;

namespace
{
// Helper: create a header message with the given splitPayload settings
fair::mq::MessagePtr makeHeader(fair::mq::TransportFactory* transport,
                                uint32_t splitParts, uint32_t splitIndex)
{
  DataHeader dh{};
  dh.dataOrigin = "TPC";
  dh.dataDescription = "CLUSTERS";
  dh.subSpecification = 0;
  dh.splitPayloadParts = splitParts;
  dh.splitPayloadIndex = splitIndex;
  dh.payloadSize = 100;
  DataProcessingHeader dph{0, 1};
  Stack stack{dh, dph};
  auto msg = transport->CreateMessage(stack.size());
  memcpy(msg->GetData(), stack.data(), stack.size());
  return msg;
}

fair::mq::MessagePtr makePayload(fair::mq::TransportFactory* transport, size_t size = 100)
{
  return transport->CreateMessage(size);
}
} // namespace

TEST_CASE("SlotArena basic construction")
{
  SlotArena arena(3);
  CHECK(arena.numInputs() == 3);
  CHECK(arena.totalMessages() == 0);
  CHECK(arena.empty(0));
  CHECK(arena.empty(1));
  CHECK(arena.empty(2));
}

TEST_CASE("SlotArena single input append")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(2);

  // Append a header-payload pair to input 0
  std::vector<fair::mq::MessagePtr> msgs;
  msgs.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs.emplace_back(makePayload(transport.get()));
  arena.appendToInput(0, msgs);

  CHECK_FALSE(arena.empty(0));
  CHECK(arena.empty(1));
  CHECK(arena.totalMessages() == 2);

  auto span = arena.cell(0);
  CHECK(span.size() == 2);
  CHECK(span[0] != nullptr);
  CHECK(span[1] != nullptr);
}

TEST_CASE("SlotArena multiple inputs")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(3);

  // Fill input 0: 1 header + 1 payload
  std::vector<fair::mq::MessagePtr> msgs0;
  msgs0.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs0.emplace_back(makePayload(transport.get()));
  arena.appendToInput(0, msgs0);

  // Fill input 2: 1 header + 1 payload (skip input 1)
  std::vector<fair::mq::MessagePtr> msgs2;
  msgs2.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs2.emplace_back(makePayload(transport.get()));
  arena.appendToInput(2, msgs2);

  CHECK(arena.cell(0).size() == 2);
  CHECK(arena.cell(1).size() == 0);
  CHECK(arena.cell(2).size() == 2);
  CHECK(arena.totalMessages() == 4);
}

TEST_CASE("SlotArena second arrival grows cell")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(2);

  // First arrival to input 0: header + payload (payload size 100)
  std::vector<fair::mq::MessagePtr> msgs0;
  msgs0.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs0.emplace_back(makePayload(transport.get(), 100));
  arena.appendToInput(0, msgs0);

  // First arrival to input 1: header + payload
  std::vector<fair::mq::MessagePtr> msgs1;
  msgs1.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs1.emplace_back(makePayload(transport.get()));
  arena.appendToInput(1, msgs1);

  CHECK(arena.totalMessages() == 4);

  // Second arrival to input 0 (split part arriving late, payload size 200)
  std::vector<fair::mq::MessagePtr> msgs0b;
  msgs0b.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs0b.emplace_back(makePayload(transport.get(), 200));
  arena.appendToInput(0, msgs0b);

  CHECK(arena.cell(0).size() == 4);
  CHECK(arena.cell(1).size() == 2);

  // Verify old messages come first, new messages are appended after
  auto span0 = arena.cell(0);
  for (size_t i = 0; i < span0.size(); ++i) {
    CHECK(span0[i] != nullptr);
  }
  CHECK(span0[1]->GetSize() == 100); // first arrival payload
  CHECK(span0[3]->GetSize() == 200); // second arrival payload

  // Verify input 1's messages are still valid
  auto span1 = arena.cell(1);
  for (size_t i = 0; i < span1.size(); ++i) {
    CHECK(span1[i] != nullptr);
  }
}

TEST_CASE("SlotArena dropInput leaves the other cells put")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(3);

  for (size_t i = 0; i < 3; ++i) {
    std::vector<fair::mq::MessagePtr> msgs;
    msgs.emplace_back(makeHeader(transport.get(), 0, 0));
    msgs.emplace_back(makePayload(transport.get()));
    arena.appendToInput(i, msgs);
  }
  // Remember where the last cell lives: unlike clearInput(), dropping the one
  // before it must not move it.
  auto before = arena.cell(2);
  auto* data = before.data();

  arena.dropInput(1);
  CHECK(arena.empty(1));
  CHECK(arena.cell(1).empty());
  // The hole stays, so the buffer does not shrink and nothing is relocated.
  CHECK(arena.arenaSize() == 6);
  CHECK(arena.cell(2).data() == data);
  CHECK(arena.cell(2).size() == 2);
  CHECK((arena.cell(0) | count_parts{}) == 1);
  CHECK((arena.cell(2) | count_parts{}) == 1);
  // The dropped messages are released, not merely forgotten.
  CHECK(arena.totalMessages() == 4);
}

TEST_CASE("SlotArena clearInput")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(3);

  // Fill all three inputs
  for (size_t i = 0; i < 3; ++i) {
    std::vector<fair::mq::MessagePtr> msgs;
    msgs.emplace_back(makeHeader(transport.get(), 0, 0));
    msgs.emplace_back(makePayload(transport.get()));
    arena.appendToInput(i, msgs);
  }
  CHECK(arena.totalMessages() == 6);

  // Clear the middle input
  arena.clearInput(1);
  CHECK(arena.empty(1));
  CHECK(arena.totalMessages() == 4);

  // Other inputs still valid
  CHECK(arena.cell(0).size() == 2);
  CHECK(arena.cell(0)[0] != nullptr);
  CHECK(arena.cell(2).size() == 2);
  CHECK(arena.cell(2)[0] != nullptr);
}

TEST_CASE("SlotArena clear")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(2);

  for (size_t i = 0; i < 2; ++i) {
    std::vector<fair::mq::MessagePtr> msgs;
    msgs.emplace_back(makeHeader(transport.get(), 0, 0));
    msgs.emplace_back(makePayload(transport.get()));
    arena.appendToInput(i, msgs);
  }
  CHECK(arena.totalMessages() == 4);

  arena.clear();
  CHECK(arena.totalMessages() == 0);
  CHECK(arena.numInputs() == 2);
  CHECK(arena.empty(0));
  CHECK(arena.empty(1));
}

TEST_CASE("SlotArena resize")
{
  SlotArena arena(2);
  arena.resize(5);
  CHECK(arena.numInputs() == 5);
  CHECK(arena.totalMessages() == 0);
}

TEST_CASE("SlotArena operator[]")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(2);

  std::vector<fair::mq::MessagePtr> msgs;
  msgs.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs.emplace_back(makePayload(transport.get()));
  arena.appendToInput(0, msgs);

  CHECK(arena[0].size() == 2);
  CHECK(arena[0][0] != nullptr);
  CHECK(arena[1].size() == 0);

  const SlotArena& constArena = arena;
  CHECK(constArena[0].size() == 2);
}

TEST_CASE("SlotArena pipe operator compatibility")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(2);

  // Input 0: single header-payload pair (splitPayloadParts=0)
  std::vector<fair::mq::MessagePtr> msgs0;
  msgs0.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs0.emplace_back(makePayload(transport.get()));
  arena.appendToInput(0, msgs0);

  // Input 1: multi-payload message (1 header + 3 payloads, splitPayloadParts=3, splitPayloadIndex=3)
  std::vector<fair::mq::MessagePtr> msgs1;
  msgs1.emplace_back(makeHeader(transport.get(), 3, 3));
  msgs1.emplace_back(makePayload(transport.get()));
  msgs1.emplace_back(makePayload(transport.get()));
  msgs1.emplace_back(makePayload(transport.get()));
  arena.appendToInput(1, msgs1);

  // Pipe operators on cell spans
  auto span0 = arena.cell(0);
  CHECK((span0 | count_parts{}) == 1);
  CHECK((span0 | count_payloads{}) == 1);
  CHECK((span0 | get_num_payloads{0}) == 1);

  auto span1 = arena.cell(1);
  CHECK((span1 | count_parts{}) == 1);
  CHECK((span1 | count_payloads{}) == 3);
  CHECK((span1 | get_num_payloads{0}) == 3);

  // get_header / get_payload work on spans
  auto& hdr0 = span0 | get_header{0};
  CHECK(hdr0 != nullptr);
  auto& pl0 = span0 | get_payload{0, 0};
  CHECK(pl0 != nullptr);

  auto& hdr1 = span1 | get_header{0};
  CHECK(hdr1 != nullptr);
  auto& pl1_0 = span1 | get_payload{0, 0};
  CHECK(pl1_0 != nullptr);
  auto& pl1_2 = span1 | get_payload{0, 2};
  CHECK(pl1_2 != nullptr);
}

TEST_CASE("SlotArena interleaved appends")
{
  // Many parts per input, the inputs taking turns. A cell which another one
  // follows is moved with room to spare, so the buffer stays linear in the
  // number of messages and every part is found where it was put.
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  constexpr size_t K = 3;
  constexpr size_t P = 50;
  SlotArena arena(K);
  auto sizeOf = [](size_t i, size_t p) { return 1 + i * 1000 + p; };
  auto appendPart = [&](size_t i, size_t p) {
    // Input 2 sends every tenth part as one header with three payloads.
    bool const multi = i == 2 && p % 10 == 9;
    std::vector<fair::mq::MessagePtr> msgs;
    msgs.emplace_back(makeHeader(transport.get(), multi ? 3 : 0, multi ? 3 : 0));
    for (size_t k = 0; k < (multi ? 3 : 1); ++k) {
      msgs.emplace_back(makePayload(transport.get(), sizeOf(i, p)));
    }
    arena.appendToInput(i, msgs);
  };
  auto checkCell = [&](size_t i, size_t first, size_t parts) {
    auto span = arena.cell(i);
    REQUIRE((span | count_parts{}) == parts);
    for (size_t p = 0; p < parts; ++p) {
      CHECK((span | get_header{p}) != nullptr);
      size_t const n = span | get_num_payloads{p};
      CHECK(n == ((i == 2 && (first + p) % 10 == 9) ? 3 : 1));
      for (size_t k = 0; k < n; ++k) {
        auto& payload = span | get_payload{p, k};
        REQUIRE(payload != nullptr);
        CHECK(payload->GetSize() == sizeOf(i, first + p));
      }
    }
  };

  for (size_t p = 0; p < P; ++p) {
    for (size_t i = 0; i < K; ++i) {
      appendPart(i, p);
    }
  }
  CHECK(arena.totalMessages() == 2 * K * P + 2 * (P / 10));
  CHECK(arena.arenaSize() <= 4 * arena.totalMessages());
  for (size_t i = 0; i < K; ++i) {
    checkCell(i, 0, P);
  }

  // Emptying cells and appending again leaves the others as they were.
  arena.clearInput(1);
  arena.dropInput(0);
  CHECK(arena.empty(0));
  CHECK(arena.empty(1));
  for (size_t p = P; p < P + 5; ++p) {
    appendPart(0, p);
    appendPart(2, p);
  }
  checkCell(0, P, 5);
  checkCell(2, 0, P + 5);
  CHECK(arena.arenaSize() <= 4 * (2 * K * P + 2 * (P / 10)));
}

TEST_CASE("SlotArena move semantics")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(2);

  std::vector<fair::mq::MessagePtr> msgs;
  msgs.emplace_back(makeHeader(transport.get(), 0, 0));
  msgs.emplace_back(makePayload(transport.get()));
  arena.appendToInput(0, msgs);

  // Move construct
  SlotArena arena2(std::move(arena));
  CHECK(arena2.cell(0).size() == 2);
  CHECK(arena2.cell(0)[0] != nullptr);

  // Move assign
  SlotArena arena3(1);
  arena3 = std::move(arena2);
  CHECK(arena3.cell(0).size() == 2);
  CHECK(arena3.numInputs() == 2);
}

TEST_CASE("SlotArena consume pattern")
{
  // Simulate the consumeAllInputsForTimeslice pattern:
  // move messages out of arena cells into a vector<vector<MessagePtr>>
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  SlotArena arena(2);

  for (size_t i = 0; i < 2; ++i) {
    std::vector<fair::mq::MessagePtr> msgs;
    msgs.emplace_back(makeHeader(transport.get(), 0, 0));
    msgs.emplace_back(makePayload(transport.get()));
    arena.appendToInput(i, msgs);
  }

  // Consume into output format
  size_t numInputs = arena.numInputs();
  std::vector<std::vector<fair::mq::MessagePtr>> output(numInputs);
  for (size_t i = 0; i < numInputs; ++i) {
    auto span = arena.cell(i);
    output[i].reserve(span.size());
    for (auto& msg : span) {
      output[i].emplace_back(std::move(msg));
    }
  }
  arena.clear();

  CHECK(output.size() == 2);
  CHECK(output[0].size() == 2);
  CHECK(output[1].size() == 2);
  CHECK(output[0][0] != nullptr);
  CHECK(output[1][0] != nullptr);
  CHECK(arena.totalMessages() == 0);
}

TEST_CASE("SlotArena first arrivals grow the buffer geometrically")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  constexpr size_t K = 256;
  SlotArena arena(K);
  size_t reallocations = 0;
  for (size_t i = 0; i < K; ++i) {
    std::vector<fair::mq::MessagePtr> msgs;
    msgs.emplace_back(makeHeader(transport.get(), 0, 0));
    msgs.emplace_back(makePayload(transport.get()));
    auto capacity = arena.messages.capacity();
    arena.appendToInput(i, msgs);
    reallocations += arena.messages.capacity() != capacity;
  }
  CHECK(arena.totalMessages() == 2 * K);
  CHECK(reallocations <= 10); // one per doubling, not one per input
}

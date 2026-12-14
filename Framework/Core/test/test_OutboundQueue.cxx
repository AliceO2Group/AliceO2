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

#include "Framework/OutboundQueue.h"
#include <fairmq/TransportFactory.h>
#include <catch_amalgamated.hpp>

#include <cstring>
#include <type_traits>

using namespace o2::framework;

namespace
{
fair::mq::Parts makeParts(fair::mq::TransportFactory* transport, uint32_t stamp)
{
  fair::mq::Parts parts;
  auto msg = transport->CreateMessage(sizeof(uint32_t));
  memcpy(msg->GetData(), &stamp, sizeof(stamp));
  parts.AddPart(std::move(msg));
  return parts;
}

uint32_t stampOf(fair::mq::Parts& parts)
{
  uint32_t seen = 0;
  memcpy(&seen, parts[0].GetData(), sizeof(seen));
  return seen;
}
} // namespace

static_assert(std::is_trivially_copyable_v<OutboundItem>,
              "OutboundItem goes through an x9 inbox and must stay a POD");

TEST_CASE("OutboundQueue carries parts across")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  OutboundQueue queue(4);
  REQUIRE(queue.capacity() == 4);
  REQUIRE(queue.available() == 4);

  auto parts = makeParts(transport.get(), 1234);
  REQUIRE(queue.push(parts, {.kind = OutboundItem::Kind::Forward,
                             .channel = ChannelIndex{2}}));
  // The parts were taken, not copied.
  CHECK(parts.Size() == 0);
  CHECK(queue.available() == 3);

  OutboundItem got{};
  REQUIRE(queue.pop(got));
  CHECK(got.kind == OutboundItem::Kind::Forward);
  CHECK(got.channel.value == 2);
  CHECK(stampOf(queue.parts(got.parts)) == 1234);

  queue.release(got.parts);
  CHECK(queue.available() == 4);
  CHECK(queue.parts(got.parts).Size() == 0);
}

TEST_CASE("OutboundQueue keeps an OldestPossible behind the sends it describes")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  OutboundQueue queue(8);

  // The order a single producer writes in is the order the drain sees, which is
  // the whole reason these share one queue rather than two.
  auto first = makeParts(transport.get(), 1);
  auto second = makeParts(transport.get(), 2);
  REQUIRE(queue.push(first, {.kind = OutboundItem::Kind::Send}));
  REQUIRE(queue.push(second, {.kind = OutboundItem::Kind::Forward}));
  REQUIRE(queue.push({.kind = OutboundItem::Kind::OldestPossible,
                      .oldestPossibleTimeslice = 42}));

  OutboundItem got{};
  REQUIRE(queue.pop(got));
  CHECK(got.kind == OutboundItem::Kind::Send);
  CHECK(stampOf(queue.parts(got.parts)) == 1);
  queue.release(got.parts);

  REQUIRE(queue.pop(got));
  CHECK(got.kind == OutboundItem::Kind::Forward);
  CHECK(stampOf(queue.parts(got.parts)) == 2);
  queue.release(got.parts);

  REQUIRE(queue.pop(got));
  CHECK(got.kind == OutboundItem::Kind::OldestPossible);
  CHECK(got.oldestPossibleTimeslice == 42);
  // It carried nothing, but it still took a slot so that available() means
  // what it says.
  CHECK(queue.parts(got.parts).Size() == 0);
  queue.release(got.parts);

  CHECK(queue.available() == 8);
  CHECK_FALSE(queue.pop(got));
}

TEST_CASE("OutboundQueue leaves the parts alone when it is full")
{
  auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  OutboundQueue queue(2);

  auto first = makeParts(transport.get(), 1);
  auto second = makeParts(transport.get(), 2);
  REQUIRE(queue.push(first, {}));
  REQUIRE(queue.push(second, {}));
  REQUIRE(queue.available() == 0);

  auto rejected = makeParts(transport.get(), 3);
  REQUIRE_FALSE(queue.push(rejected, {}));
  CHECK(rejected.Size() == 1);
  CHECK(stampOf(rejected) == 3);
  // An item with nothing to carry is refused on the same terms.
  CHECK_FALSE(queue.push({.kind = OutboundItem::Kind::OldestPossible}));

  OutboundItem got{};
  REQUIRE(queue.pop(got));
  queue.release(got.parts);
  REQUIRE(queue.push(rejected, {}));
  CHECK(rejected.Size() == 0);
}

TEST_CASE("OutboundQueue rounds the capacity up to something x9 accepts")
{
  OutboundQueue odd(3);
  CHECK(odd.capacity() == 4);
  OutboundQueue zero(0);
  CHECK(zero.capacity() == 2);
}

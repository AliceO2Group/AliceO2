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

#include <catch_amalgamated.hpp>
#include "Framework/CompletionPolicy.h"
#include "Framework/CompletionPolicyHelpers.h"
#include "Framework/ServiceRegistry.h"
#include "Headers/DataHeader.h"
#include "Headers/NameHeader.h"
#include "Framework/CompletionPolicy.h"
#include "Framework/InputSpan.h"
#include "Framework/DataProcessingHeader.h"
#include "Framework/ServiceRegistryHelpers.h"
#include "../src/DecongestionService.h"
#include "Headers/Stack.h"
#include <array>

using namespace o2::framework;

TEST_CASE("TestCompletionPolicy")
{
  std::ostringstream oss;
  oss << CompletionPolicy::CompletionOp::Consume
      << CompletionPolicy::CompletionOp::Process
      << CompletionPolicy::CompletionOp::Wait
      << CompletionPolicy::CompletionOp::Discard;

  REQUIRE(oss.str() == "consumeprocesswaitdiscard");
}

TEST_CASE("TestCompletionPolicy_callback")
{
  o2::header::Stack stack{o2::header::DataHeader{"SOMEDATA", "TST", 0, 0}, o2::header::NameHeader<9>{"somename"}};

  auto matcher = [](auto const&) {
    return true;
  };

  ServiceRegistry services;

  auto callback = [&stack](InputSpan const& inputRefs, std::vector<InputSpec> const&, ServiceRegistryRef&) {
    for (auto const& ref : inputRefs) {
      auto const* header = CompletionPolicyHelpers::getHeader<o2::header::DataHeader>(ref);
      REQUIRE(header == reinterpret_cast<o2::header::DataHeader*>(stack.data()));
      REQUIRE(CompletionPolicyHelpers::getHeader<o2::header::NameHeader<9>>(ref) != nullptr);
      REQUIRE(CompletionPolicyHelpers::getHeader<o2::header::NameHeader<9>*>(ref) != nullptr);
    }
    return CompletionPolicy::CompletionOp::Consume;
  };

  std::vector<CompletionPolicy> policies{
    {"test", matcher, callback}};
  CompletionPolicy::InputSetElement ref{nullptr, reinterpret_cast<const char*>(stack.data()), nullptr};
  InputSpan const inputs{
    [](size_t) -> size_t { return 1; },
    nullptr,
    [&ref](size_t, DataRefIndices) -> DataRef { return ref; },
    [](size_t, DataRefIndices) -> DataRefIndices { return {size_t(-1), size_t(-1)}; },
    nullptr,
    1};
  std::vector<InputSpec> specs;
  ServiceRegistryRef servicesRef{services};
  for (auto& policy : policies) {
    policy.callbackFull(inputs, specs, servicesRef);
  }
}

TEST_CASE("TestConsumeWhenAllOrdered")
{
  ServiceRegistry services;
  ServiceRegistryRef ref{services};
  DecongestionService decongestion;
  ref.registerService(ServiceRegistryHelpers::handleForService<DecongestionService>(&decongestion));
  auto policy = CompletionPolicyHelpers::consumeWhenAllOrdered();
  std::vector<InputSpec> specs;
  // Two inputs for timeslice ts, each present or not.
  auto op = [&](uint64_t ts, bool first, bool second) {
    o2::header::Stack stack{o2::header::DataHeader{"SOMEDATA", "TST", 0, 0}, DataProcessingHeader{ts}};
    std::array<bool, 2> present{first, second};
    InputSpan const inputs{
      [&present](size_t i) -> size_t { return present[i] ? 1 : 0; },
      nullptr,
      [&](size_t i, DataRefIndices) -> DataRef { return present[i] ? DataRef{nullptr, reinterpret_cast<const char*>(stack.data()), nullptr} : DataRef{}; },
      [](size_t, DataRefIndices) -> DataRefIndices { return {size_t(-1), size_t(-1)}; },
      nullptr,
      2};
    return policy.callbackFull(inputs, specs, ref);
  };
  using Op = CompletionPolicy::CompletionOp;
  REQUIRE(op(0, true, true) == Op::ConsumeAndRescan);
  REQUIRE(decongestion.nextTimeslice == 1);
  // Ahead of the next one: a complete slot is retried, an incomplete one waits, so that it can be dropped.
  REQUIRE(op(2, true, true) == Op::Retry);
  REQUIRE(op(2, true, false) == Op::Wait);
  REQUIRE(op(2, false, true) == Op::Wait);
  REQUIRE(decongestion.nextTimeslice == 1);
  REQUIRE(op(1, true, true) == Op::ConsumeAndRescan);
  REQUIRE(decongestion.nextTimeslice == 2);
  // The oldest possible timeslice moved the next one past 3: never consumed, released.
  decongestion.nextTimeslice = 5;
  REQUIRE(op(3, true, true) == Op::Discard);
  REQUIRE(op(3, true, false) == Op::Discard);
  // Incomplete, unless seen first: Wait leaves it to the oldest possible input to drop.
  REQUIRE(op(4, false, true) == Op::Wait);
  REQUIRE(decongestion.nextTimeslice == 5);
  REQUIRE(op(5, true, true) == Op::ConsumeAndRescan);
  REQUIRE(decongestion.nextTimeslice == 6);
}

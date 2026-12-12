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
#include "Framework/LifetimeHelpers.h"
#include "Framework/ServiceRegistryHelpers.h"
#include "Framework/TimesliceIndex.h"
#include "Framework/VariableContextHelpers.h"
#include "../src/DecongestionService.h"

using namespace o2::framework;

TEST_CASE("EnumerationRepetitionsUseOneSlotAtATime")
{
  std::vector<InputChannelInfo> infos{1};
  TimesliceIndex index{1, infos};
  index.resize(4);
  DecongestionService decongestion;
  ServiceRegistry registry;
  ServiceRegistryRef ref{registry};
  ref.registerService(ServiceRegistryHelpers::handleForService<TimesliceIndex>(&index));
  ref.registerService(ServiceRegistryHelpers::handleForService<DecongestionService>(&decongestion));

  auto timesliceOf = [&index](TimesliceSlot slot) { return VariableContextHelpers::getTimeslice(index.getVariablesForSlot(slot)).value; };
  // start 5, step 1, two repetitions of each value
  auto creator = LifetimeHelpers::enumDrivenCreation(5, 100, 1, 0, 1, 2);
  auto slot = creator(ref, ChannelIndex{0});
  REQUIRE(slot.index == 0);
  REQUIRE(timesliceOf(slot) == 5);
  // The first repetition of 5 is still in flight: the second one waits for it.
  REQUIRE(creator(ref, ChannelIndex{0}).index == TimesliceSlot::INVALID);
  index.markAsInvalid(slot);
  slot = creator(ref, ChannelIndex{0});
  REQUIRE(slot.index == 0);
  REQUIRE(timesliceOf(slot) == 5);
  slot = creator(ref, ChannelIndex{0});
  REQUIRE(slot.index == 1);
  REQUIRE(timesliceOf(slot) == 6);
  REQUIRE(index.getChannelInfo(ChannelIndex{0}).oldestForChannel.value == 6);
}

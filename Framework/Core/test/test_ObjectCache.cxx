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

#include "Framework/ObjectCache.h"
#include <catch_amalgamated.hpp>

using namespace o2::framework;

namespace
{
int destroyed = 0;
void destroy(void*) { ++destroyed; }
} // namespace

TEST_CASE("ObjectCacheKeepsReplacedObjectsForDispatchesInFlight")
{
  ObjectCache cache;
  int a, b;
  destroyed = 0;
  // Outside any dispatch, a replaced object goes at once, as it always did.
  cache.retire("A", {1}, &a, destroy);
  REQUIRE(destroyed == 1);

  auto first = cache.use();
  // The first dispatch replaces it while it may still use it itself.
  cache.retire("A", {1}, &a, destroy);
  REQUIRE(destroyed == 1);
  auto second = cache.use();
  // A dispatch of an older timeslice gets the previous one back, not a new copy.
  REQUIRE(cache.reuse("A", {1}) == &a);
  REQUIRE(cache.reuse("A", {2}) == nullptr);
  // The payload of another path can have got the address of the released one.
  REQUIRE(cache.reuse("B", {1}) == nullptr);
  first.reset();
  // The second got it too.
  REQUIRE(destroyed == 1);
  auto third = cache.use();
  cache.retire("A", {2}, &b, destroy);
  second.reset();
  REQUIRE(destroyed == 2);
  REQUIRE(cache.retired.size() == 1);
  third.reset();
  REQUIRE(destroyed == 3);
  REQUIRE(cache.retired.empty());
}

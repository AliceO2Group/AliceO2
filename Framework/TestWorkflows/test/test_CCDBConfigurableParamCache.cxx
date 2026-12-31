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
#include "CommonUtils/ConfigurableParamTest.h"
#include "Framework/CallbackService.h"
#include "Framework/DataProcessingHeader.h"
#include "Framework/InputRecord.h"
#include "Framework/InputSpan.h"
#include "Framework/ObjectCache.h"
#include "Framework/ServiceRegistryHelpers.h"
#include "Headers/DataHeader.h"
#include "Headers/Stack.h"
#include <TClass.h>
#include <TMemFile.h>

using namespace o2::framework;
using DataHeader = o2::header::DataHeader;

// As for the ConfigurableParams retrieved from CCDB in the detector code.
template <>
struct o2::framework::is_messageable<o2::conf::test::TestParam> : std::true_type {
};

TEST_CASE("TestCCDBConfigurableParamCache")
{
  using o2::conf::test::TestParam;
  auto& param = const_cast<TestParam&>(TestParam::Instance());
  // CCDB image of the parameter with the given value, in distinct buffers, hence distinct cache ids.
  auto makeBlob = [&](int value) {
    param.iValue = value;
    TMemFile file("ccdb", "RECREATE");
    file.WriteObjectAny(&param, TClass::GetClass(typeid(TestParam)), "ccdb_object");
    file.Close();
    std::vector<char> blob(file.GetSize());
    file.CopyTo(blob.data(), blob.size());
    return blob;
  };
  std::vector<std::vector<char>> blobs{makeBlob(1), makeBlob(2), makeBlob(3)};
  param.iValue = 0;

  InputSpec spec{"p", "TST", "PARAM", 0, Lifetime::Condition};
  std::vector<InputRoute> schema{InputRoute{spec, 0, "p_source", 0, std::nullopt}};
  DataHeader dh;
  dh.dataOrigin = "TST";
  dh.dataDescription = "PARAM";
  dh.subSpecification = 0;
  dh.payloadSerializationMethod = o2::header::gSerializationMethodCCDB;
  std::vector<char> header;
  size_t current = 0;
  InputSpan span{
    [](size_t) -> size_t { return 1; },
    nullptr,
    [&](size_t, DataRefIndices) { return DataRef{nullptr, header.data(), blobs[current].data()}; },
    [](size_t, DataRefIndices) -> DataRefIndices { return {size_t(-1), size_t(-1)}; },
    nullptr,
    1};
  ObjectCache cache;
  CallbackService callbacks;
  ServiceRegistry registry;
  ServiceRegistryRef ref{registry};
  ref.registerService(ServiceRegistryHelpers::handleForService<ObjectCache>(&cache));
  ref.registerService(ServiceRegistryHelpers::handleForService<CallbackService>(&callbacks));
  bool throwInCallback = false;
  int deserialised = 0;
  callbacks.set<CallbackService::Id::CCDBDeserialised>([&](ConcreteDataMatcher&, void*) {
    ++deserialised;
    if (throwInCallback) {
      throw std::runtime_error("finaliseCCDB failed");
    }
  });
  InputRecord record{schema, span, ref};
  auto select = [&](size_t i) {
    current = i;
    dh.payloadSize = blobs[i].size();
    o2::header::Stack stack{dh, DataProcessingHeader{0, 1}};
    header.assign((char*)stack.data(), (char*)stack.data() + stack.size());
  };

  // The parameter is deserialised into its singleton, which is what the cache holds.
  select(0);
  throwInCallback = true;
  REQUIRE_THROWS(record.get<TestParam*>("p"));
  CHECK(TestParam::sInstanceDeleted == false);
  throwInCallback = false;
  REQUIRE(record.get<TestParam*>("p").get() == &param);
  REQUIRE(param.iValue == 1);
  REQUIRE(cache.matcherToEntry.begin()->second.obj == &param);
  REQUIRE(record.get<TestParam*>("p").get() == &param);
  REQUIRE(deserialised == 2);

  // A new version updates the singleton in place: it must never be deleted.
  select(1);
  throwInCallback = true;
  REQUIRE_THROWS(record.get<TestParam*>("p"));
  CHECK(TestParam::sInstanceDeleted == false);
  throwInCallback = false;
  select(2);
  REQUIRE(record.get<TestParam*>("p").get() == &param);
  CHECK(TestParam::sInstanceDeleted == false);
  REQUIRE(param.iValue == 3);
  REQUIRE(cache.matcherToEntry.begin()->second.obj == &param);

  // Another cache of the device, still at the previous version, puts that one in
  // the singleton: each gets its own version back, without being told again.
  ObjectCache otherCache{cache.shared};
  auto other = ref.forDataProcessor(1);
  registry.registerService(ServiceRegistryHelpers::handleForService<ObjectCache>(&otherCache), other.salt());
  InputRecord otherRecord{schema, span, other};
  select(1);
  otherRecord.get<TestParam*>("p");
  REQUIRE(param.iValue == 2);
  REQUIRE(deserialised == 5);
  for (int i = 0; i < 2; ++i) {
    select(2);
    record.get<TestParam*>("p");
    CHECK(param.iValue == 3);
    select(1);
    otherRecord.get<TestParam*>("p");
    CHECK(param.iValue == 2);
  }
  CHECK(deserialised == 5);
}

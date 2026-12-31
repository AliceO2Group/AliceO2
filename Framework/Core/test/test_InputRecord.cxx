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
#include "Framework/InputRecord.h"
#include "Framework/InputSpan.h"
#include "Framework/DataProcessingHeader.h"
#include "Framework/CallbackService.h"
#include "Framework/CommonServices.h"
#include "Framework/DataProcessingDevice.h"
#include "Framework/DeviceState.h"
#include "Framework/ObjectCache.h"
#include "Framework/ServiceRegistryHelpers.h"
#include "Headers/DataHeader.h"
#include "Headers/Stack.h"
#include <fairmq/ProgOptions.h>
#include <TMemFile.h>
#include <TNamed.h>
#include <TObjectTable.h>

using namespace o2::framework;
using DataHeader = o2::header::DataHeader;
using Stack = o2::header::Stack;

bool any_exception(RuntimeErrorRef const&) { return true; }

TEST_CASE("TestInputRecord")
{
  // Create the routes we want for the InputRecord
  InputSpec spec1{"x", "TPC", "CLUSTERS", 0, Lifetime::Timeframe};
  InputSpec spec2{"y", "ITS", "CLUSTERS", 0, Lifetime::Timeframe};
  InputSpec spec3{"z", "TST", "EMPTY", 0, Lifetime::Timeframe};

  size_t i = 0;
  auto createRoute = [&i](const char* source, InputSpec& spec) {
    return InputRoute{
      spec,
      i++,
      source,
      0,
      std::nullopt};
  };

  /// FIXME: keep it simple and simply use the constructor...
  std::vector<InputRoute> schema = {
    createRoute("x_source", spec1),
    createRoute("y_source", spec2),
    createRoute("z_source", spec3)};
  // First of all we test if an empty registry behaves as expected, raising a
  // bunch of exceptions.
  InputSpan span{
    [](size_t) -> size_t { return 0; },
    nullptr,
    [](size_t, DataRefIndices) { return DataRef{nullptr, nullptr, nullptr}; },
    [](size_t, DataRefIndices) -> DataRefIndices { return {size_t(-1), size_t(-1)}; },
    nullptr,
    0};
  ServiceRegistry registry;
  InputRecord emptyRecord(schema, span, ServiceRegistryRef{registry});

  REQUIRE_THROWS_AS(emptyRecord.get("x"), RuntimeErrorRef);
  REQUIRE_THROWS_AS(emptyRecord.get("y"), RuntimeErrorRef);
  REQUIRE_THROWS_AS(emptyRecord.get("z"), RuntimeErrorRef);
  REQUIRE_THROWS_AS((void)emptyRecord.getByPos(0), RuntimeErrorRef);
  REQUIRE_THROWS_AS((void)emptyRecord.getByPos(1), RuntimeErrorRef);
  REQUIRE_THROWS_AS((void)emptyRecord.getByPos(2), RuntimeErrorRef);
  // Then we actually check with a real set of inputs.

  std::vector<void*> inputs;

  auto createMessage = [&inputs](DataHeader& dh, int value) {
    DataProcessingHeader dph{0, 1};
    Stack stack{dh, dph};
    void* header = malloc(stack.size());
    void* payload = malloc(sizeof(int));
    memcpy(header, stack.data(), stack.size());
    memcpy(payload, &value, sizeof(int));
    inputs.emplace_back(header);
    inputs.emplace_back(payload);
  };

  auto createEmpty = [&inputs]() {
    inputs.emplace_back(nullptr);
    inputs.emplace_back(nullptr);
  };

  DataHeader dh1;
  dh1.dataDescription = "CLUSTERS";
  dh1.dataOrigin = "TPC";
  dh1.subSpecification = 0;
  dh1.payloadSerializationMethod = o2::header::gSerializationMethodNone;
  DataHeader dh2;
  dh2.dataDescription = "CLUSTERS";
  dh2.dataOrigin = "ITS";
  dh2.subSpecification = 0;
  dh2.payloadSerializationMethod = o2::header::gSerializationMethodNone;
  createMessage(dh1, 1);
  createMessage(dh2, 2);
  createEmpty();
  InputSpan span2{
    [](size_t) -> size_t { return 1; },
    nullptr,
    [&inputs](size_t i, DataRefIndices idx) { return DataRef{nullptr, static_cast<char const*>(inputs[2 * i + idx.headerIdx]), static_cast<char const*>(inputs[2 * i + idx.payloadIdx])}; },
    [](size_t, DataRefIndices) -> DataRefIndices { return {size_t(-1), size_t(-1)}; },
    nullptr,
    inputs.size() / 2};
  InputRecord record{schema, span2, ServiceRegistryRef{registry}};

  // Checking we can get the whole ref by name
  REQUIRE_NOTHROW(record.get("x"));
  REQUIRE_NOTHROW(record.get("y"));
  REQUIRE_NOTHROW(record.get("z"));
  auto ref00 = record.get("x");
  auto ref10 = record.get("y");
  REQUIRE_THROWS_AS(record.get("err"), RuntimeErrorRef);

  // Or we can get it positionally
  REQUIRE_NOTHROW(record.get("x"));
  auto ref01 = record.getByPos(0);
  auto ref11 = record.getByPos(1);
  REQUIRE_THROWS_AS((void)record.getByPos(10), RuntimeErrorRef);

  // This should be exactly the same pointers
  REQUIRE(ref00.header == ref01.header);
  REQUIRE(ref00.payload == ref01.payload);
  REQUIRE(ref10.header == ref11.header);
  REQUIRE(ref10.payload == ref11.payload);

  REQUIRE(record.isValid("x") == true);
  REQUIRE(record.isValid("y") == true);
  REQUIRE(record.isValid("z") == false);
  REQUIRE(record.size() == 3);
  REQUIRE(record.countValidInputs() == 2);

  REQUIRE(record.isValid(0) == true);
  REQUIRE(record.isValid(1) == true);
  REQUIRE(record.isValid(2) == false);
  // This by default is a shortcut for
  //
  // *static_cast<int const *>(record.get("x").payload);
  //
  REQUIRE(record.get<int>("x") == 1);
  REQUIRE(record.get<int>("y") == 2);
  // A few more time just to make sure we are not stateful..
  REQUIRE(record.get<int>("x") == 1);
  REQUIRE(record.get<int>("x") == 1);

  // test the iterator
  int position = 0;
  for (auto input = record.begin(), end = record.end(); input != end; input++, position++) {
    if (position == 0) {
      REQUIRE(input.matches("TPC") == true);
      REQUIRE(input.matches("TPC", "CLUSTERS") == true);
      REQUIRE(input.matches("ITS", "CLUSTERS") == false);
    }
    if (position == 1) {
      REQUIRE(input.matches("ITS") == true);
      REQUIRE(input.matches("ITS", "CLUSTERS") == true);
      REQUIRE(input.matches("TPC", "CLUSTERS") == false);
    }
    // check if invalid slots are filtered out by the iterator
    REQUIRE(position != 2);
  }

  // the 2-level iterator to access inputs and their parts
  // all inputs have 1 part, we check the first input
  REQUIRE(record.begin().parts().size() == 1);
  // the end-instance of the inputs has no parts
  REQUIRE(record.end().parts().size() == 0);
  // thus there is no element and begin == end
  REQUIRE(record.end().parts().begin() == record.end().parts().end());
}

TEST_CASE("TestCCDBObjectCacheExceptionSafety")
{
  // Track TObjects, so that we can tell whether a pointer refers to a live object.
  TObject::SetObjectStat(true);
  auto isAlive = [](void* p) { return gObjectTable && gObjectTable->PtrIsValid((TObject*)p); };

  // CCDB image of a TNamed, stored under key (the deserialisation fails for any other key).
  auto makeBlob = [](char const* title, char const* key) {
    TMemFile file("ccdb", "RECREATE");
    TNamed obj("obj", title);
    file.WriteObjectAny(&obj, TNamed::Class(), key);
    file.Close();
    std::vector<char> blob(file.GetSize());
    file.CopyTo(blob.data(), blob.size());
    return blob;
  };
  // Distinct buffers, hence distinct cache ids.
  std::vector<std::vector<char>> blobs{makeBlob("v0", "ccdb_object"), makeBlob("v1", "ccdb_object"),
                                       makeBlob("v2", "wrong_key"), makeBlob("v3", "ccdb_object")};

  InputSpec spec{"c", "TST", "COND", 0, Lifetime::Condition};
  std::vector<InputRoute> schema{InputRoute{spec, 0, "c_source", 0, std::nullopt}};
  DataHeader dh;
  dh.dataOrigin = "TST";
  dh.dataDescription = "COND";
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
  void* lastDeserialised = nullptr;
  callbacks.set<CallbackService::Id::CCDBDeserialised>([&](ConcreteDataMatcher&, void* obj) {
    lastDeserialised = obj;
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
  auto cached = [&]() { return cache.matcherToEntry.begin()->second.obj; };

  // A callback throwing on first insertion must neither leak the object nor create an entry.
  select(0);
  throwInCallback = true;
  REQUIRE_THROWS(record.get<TNamed*>("c"));
  REQUIRE(cache.matcherToEntry.empty());
  CHECK(isAlive(lastDeserialised) == false);
  throwInCallback = false;
  REQUIRE(std::string(record.get<TNamed*>("c")->GetTitle()) == "v0");
  void* v0 = cached();

  // A callback throwing on replacement keeps the previous object cached and alive.
  select(1);
  throwInCallback = true;
  REQUIRE_THROWS(record.get<TNamed*>("c"));
  REQUIRE(cached() == v0);
  REQUIRE(isAlive(v0));
  REQUIRE(isAlive(lastDeserialised) == false);
  throwInCallback = false;

  // Same for a deserialisation failure.
  select(2);
  REQUIRE_THROWS(record.get<TNamed*>("c"));
  REQUIRE(cached() == v0);
  REQUIRE(isAlive(v0));

  // A following replacement destroys the previous object exactly once.
  select(3);
  REQUIRE(std::string(record.get<TNamed*>("c")->GetTitle()) == "v3");
  REQUIRE(isAlive(v0) == false);
  REQUIRE(isAlive(cached()));

  // Another data processor of the same device is told of its own object, and
  // keeps it when the first one replaces its.
  auto other = ref.forDataProcessor(1);
  CallbackService otherCallbacks;
  registry.registerService(ServiceRegistryHelpers::handleForService<CallbackService>(&otherCallbacks), other.salt());
  auto cacheSpec = CommonServices::objectCache();
  DeviceState state;
  fair::mq::ProgOptions options;
  if (DataProcessingDevice::isDataProcessorService(cacheSpec)) {
    registry.registerService(cacheSpec.init(other, state, options), other.salt());
  }
  int told = 0;
  otherCallbacks.set<CallbackService::Id::CCDBDeserialised>([&told](ConcreteDataMatcher&, void*) { ++told; });
  InputRecord otherRecord{schema, span, other};
  auto mine = otherRecord.get<TNamed*>("c");
  CHECK(told == 1);
  select(1);
  REQUIRE(std::string(record.get<TNamed*>("c")->GetTitle()) == "v1");
  CHECK(isAlive((void*)mine.get()));
}

// TODO:
// - test all `get` implementations
// - create a list of supported types and check that the API compiles
// - test return value optimization for vectors, unique_ptr
// - check objects which work directly on the payload for zero-copy

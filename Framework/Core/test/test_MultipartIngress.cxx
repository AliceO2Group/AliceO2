// Copyright 2019-2025 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

// Malformed multiparts (corrupted or foreign headers) fed to the places where
// a multipart enters a device: they must be rejected, never hang the device
// nor make it read past the end of the message list.

#include <catch_amalgamated.hpp>
#include "Framework/CompletionPolicyHelpers.h"
#include "Framework/DataProcessingContext.h"
#include "Framework/DataProcessingDevice.h"
#include "Framework/DataProcessingHeader.h"
#include "Framework/DataProcessingHelpers.h"
#include "Framework/DataProcessingStates.h"
#include "Framework/DataProcessingStats.h"
#include "Framework/DataRelayer.h"
#include "Framework/DeviceSpec.h"
#include "Framework/DeviceState.h"
#include "Framework/DriverConfig.h"
#include "Framework/ExternalFairMQDeviceProxy.h"
#include "Framework/FairMQDeviceProxy.h"
#include "Framework/OutputRoute.h"
#include "Framework/RawDeviceService.h"
#include "Framework/RuntimeError.h"
#include "Framework/ServiceRegistryHelpers.h"
#include "Framework/SimpleRawDeviceService.h"
#include "Framework/TimesliceIndex.h"
#include "Framework/TimingHelpers.h"
#include "Framework/TimingInfo.h"
#include "Headers/DataHeader.h"
#include "Headers/Stack.h"
#include "MemoryResources/MemoryResources.h"
#include <Monitoring/Monitoring.h>
#include <fairmq/Device.h>
#include <fairmq/TransportFactory.h>
#include <uv.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <thread>
#include <vector>

using namespace o2::framework;
using DataHeader = o2::header::DataHeader;
using Stack = o2::header::Stack;

namespace o2::framework
{
// Not in a header: the proxy's own helpers.
size_t getFinalIndex(DataHeader const& dh, size_t msgidx);
void injectMissingData(fair::mq::Device& device, fair::mq::Parts& parts, std::vector<OutputRoute> const& routes, bool doInjectMissingData, unsigned int doPrintSizes);
} // namespace o2::framework

namespace
{
constexpr uint32_t k2p31 = 1u << 31;
constexpr uint32_t kMax = 0xFFFFFFFF;

// A hang cannot be a test failure, so end the process if the call does not return.
struct Watchdog {
  std::atomic<bool> done{false};
  std::thread thread;
  explicit Watchdog(char const* what)
    : thread([this, what]() {
        for (int i = 0; i < 100 && !done; ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!done) {
          fprintf(stderr, "HANG: %s did not return within 5 s\n", what);
          std::_Exit(2);
        }
      })
  {
  }
  ~Watchdog()
  {
    done = true;
    thread.join();
  }
};

auto transport = fair::mq::TransportFactory::CreateTransportFactory("zeromq");

fair::mq::MessagePtr header(uint32_t parts, uint32_t index, bool withDph = true)
{
  DataHeader dh{"CLUSTERS", "TPC", 0};
  dh.splitPayloadParts = parts;
  dh.splitPayloadIndex = index;
  dh.runNumber = 1;
  dh.tfCounter = 1;
  auto alloc = o2::pmr::getTransportAllocator(transport.get());
  if (withDph) {
    return o2::pmr::getMessage(Stack{alloc, dh, DataProcessingHeader{0, 1}});
  }
  return o2::pmr::getMessage(Stack{alloc, dh});
}

fair::mq::MessagePtr payload() { return transport->CreateMessage(8); }

// The services DataProcessingDevice::handleData needs to relay one input route.
struct Device {
  ServiceRegistry registry;
  ServiceRegistryRef ref{registry};
  o2::monitoring::Monitoring monitoring;
  DriverConfig const driverConfig{.batch = false};
  DataProcessingStates states{TimingHelpers::defaultRealtimeBaseConfigurator(0, uv_default_loop()),
                              TimingHelpers::defaultCPUTimeConfigurator(uv_default_loop())};
  DataProcessingStats stats{TimingHelpers::defaultRealtimeBaseConfigurator(0, uv_default_loop()),
                            TimingHelpers::defaultCPUTimeConfigurator(uv_default_loop()),
                            {}};
  DeviceState state;
  DataProcessorContext context;
  std::vector<InputChannelInfo> infos{1};
  TimesliceIndex index{1, infos};
  std::vector<InputRoute> inputs{InputRoute{InputSpec{"clusters", "TPC", "CLUSTERS"}, 0, "Fake", 0}};
  // Built once the services it reads are registered.
  std::optional<DataRelayer> relayer;
  InputChannelInfo info;

  Device()
  try {
    using MetricSpec = DataProcessingStats::MetricSpec;
    for (auto [name, id] : {std::pair{"malformed_inputs", ProcessingStatsId::MALFORMED_INPUTS},
                            std::pair{"dropped_computations", ProcessingStatsId::DROPPED_COMPUTATIONS},
                            std::pair{"dropped_incoming_messages", ProcessingStatsId::DROPPED_INCOMING_MESSAGES},
                            std::pair{"relayed_messages", ProcessingStatsId::RELAYED_MESSAGES},
                            std::pair{"errors", ProcessingStatsId::ERROR_COUNT},
                            std::pair{"total_inputs", ProcessingStatsId::TOTAL_INPUTS}}) {
      stats.registerMetric(MetricSpec{.name = name, .metricId = static_cast<short>(id), .minPublishInterval = 1});
    }
    ref.registerService(ServiceRegistryHelpers::handleForService<o2::monitoring::Monitoring>(&monitoring));
    ref.registerService(ServiceRegistryHelpers::handleForService<DataProcessingStats>(&stats));
    ref.registerService(ServiceRegistryHelpers::handleForService<DataProcessingStates>(&states));
    ref.registerService(ServiceRegistryHelpers::handleForService<DriverConfig const>(&driverConfig));
    ref.registerService(ServiceRegistryHelpers::handleForService<DeviceState>(&state));
    ref.registerService(ServiceRegistryHelpers::handleForService<TimesliceIndex>(&index));
    ref.registerService(ServiceRegistryHelpers::handleForService<DataProcessorContext>(&context));
    context.registry = &registry;
    context.forwardPolicy = ForwardPolicy::AfterProcessing;
    relayer.emplace(CompletionPolicyHelpers::consumeWhenAny(), inputs, index, ref, -1);
    relayer->setPipelineLength(4);
    ref.registerService(ServiceRegistryHelpers::handleForService<DataRelayer>(&*relayer));
  } catch (RuntimeErrorRef e) {
    throw std::runtime_error(error_from_ref(e).what);
  }

  // Feed one multipart, as received on the channel, and return how many records became ready.
  size_t receive(std::vector<fair::mq::MessagePtr>&& messages, char const* what)
  {
    for (auto& m : messages) {
      info.parts.AddPart(std::move(m));
    }
    try {
      Watchdog watchdog{what};
      DataProcessingDevice::handleData(ref, info);
    } catch (RuntimeErrorRef e) {
      throw std::runtime_error(error_from_ref(e).what);
    }
    std::vector<DataRelayer::RecordAction> ready;
    relayer->getReadyToProcess(ready);
    return ready.size();
  }
};

template <typename... M>
std::vector<fair::mq::MessagePtr> list(M&&... m)
{
  std::vector<fair::mq::MessagePtr> v;
  (v.emplace_back(std::forward<M>(m)), ...);
  return v;
}
} // namespace

TEST_CASE("MultipartIngressWellFormed")
{
  {
    Device d;
    REQUIRE(d.receive(list(header(0, 0), payload()), "single pair") == 1);
    REQUIRE(d.info.parts.Size() == 0);
  }
  {
    Device d;
    REQUIRE(d.receive(list(header(3, 0), payload(), header(3, 1), payload(), header(3, 2), payload()), "old style") == 1);
    REQUIRE(d.info.parts.Size() == 0);
  }
  {
    Device d;
    REQUIRE(d.receive(list(header(3, 3), payload(), payload(), payload()), "new style") == 1);
    REQUIRE(d.info.parts.Size() == 0);
  }
}

// Every malformed multipart is dropped as a whole, nothing reaches the relayer.
// One SECTION per list, so that each can be run alone (-c "<list>").
TEST_CASE("MultipartIngressRejects")
{
  auto rejects = [](std::vector<fair::mq::MessagePtr>&& messages, char const* what) {
    Device d;
    size_t ready = 0;
    REQUIRE_NOTHROW(ready = d.receive(std::move(messages), what));
    CHECK(ready == 0);
    CHECK(d.info.parts.Size() == 0);
  };
  // M1: 2 * splitPayloadParts wraps to 0 in uint32, handleValidMessages loops forever.
  SECTION("M1 [H(2^31,0), P]") { rejects(list(header(k2p31, 0), payload()), "M1"); }
  // M1, new style: splitPayloadParts + 1 wraps to 0.
  SECTION("M1 [H(2^32-1,2^32-1), P]") { rejects(list(header(kMax, kMax), payload()), "M1 new style"); }
  // M2: the Invalid first pair undercounts by one, the short new-style block overcounts by one.
  SECTION("M2 [HnoDph, P, H(2,2), P]") { rejects(list(header(1, 0, false), payload(), header(2, 2), payload()), "M2"); }
  SECTION("short new style [H(2,2), P]") { rejects(list(header(2, 2), payload()), "short new style"); }
  SECTION("odd count [H(0,0)]") { rejects(list(header(0, 0)), "odd count"); }
  SECTION("null header [empty, P]") { rejects(list(transport->CreateMessage(), payload()), "null header"); }
  SECTION("missing DPH [HnoDph, P]") { rejects(list(header(0, 0, false), payload()), "missing DPH"); }
  SECTION("old style, new-style second header") { rejects(list(header(2, 0), payload(), header(2, 2), payload()), "second header new style"); }
  SECTION("old style, second header not a DataHeader") { rejects(list(header(2, 0), payload(), payload(), payload()), "second header payload"); }
  SECTION("old style, second header without DPH") { rejects(list(header(2, 0), payload(), header(2, 1, false), payload()), "second header without DPH"); }
}

namespace
{
struct Forwarder {
  std::vector<fair::mq::Channel> channels{fair::mq::Channel("from_A_to_B")};
  FairMQDeviceProxy proxy;
  Forwarder()
  {
    std::vector<ForwardRoute> routes{ForwardRoute{.timeslice = 0, .maxTimeslices = 1, .matcher = {"binding", ConcreteDataTypeMatcher{"TPC", "CLUSTERS"}}, .channel = "from_A_to_B", .policy = nullptr}};
    proxy.bind({}, {}, routes, [this](std::string const&) -> fair::mq::Channel& { return channels[0]; }, nullptr);
  }
};
} // namespace

// Forwarding walks message sets from the cache; it must not trust their headers either.
TEST_CASE("MultipartForwardingBounded")
{
  Forwarder f;
  auto wrapped = [&f](uint32_t sp, uint32_t si) {
    std::vector<fair::mq::MessagePtr> set = list(header(sp, si), payload());
    std::span<fair::mq::MessagePtr> span{set};
    std::vector<fair::mq::Parts> forwarded(f.proxy.getNumForwardChannels());
    {
      Watchdog watchdog{"routeForwardedMessages"};
      DataProcessingHelpers::routeForwardedMessages(f.proxy, span, forwarded, false, true);
    }
    {
      Watchdog watchdog{"cleanForwardedMessages"};
      DataProcessingHelpers::cleanForwardedMessages(span, true);
    }
  };
  SECTION("M1 [H(2^31,0), P]") { wrapped(k2p31, 0); }
  SECTION("M1 [H(2^32-1,2^32-1), P]") { wrapped(kMax, kMax); }
  // A truncated set: the message after the span must not be read. It is a
  // null payload, which would make a consuming walk reset the header.
  auto truncated = [&f](std::vector<fair::mq::MessagePtr>&& set, size_t size) {
    std::span<fair::mq::MessagePtr> span{set.data(), size};
    std::vector<fair::mq::Parts> forwarded(f.proxy.getNumForwardChannels());
    DataProcessingHelpers::routeForwardedMessages(f.proxy, span, forwarded, false, true);
    DataProcessingHelpers::cleanForwardedMessages(span, true);
    CHECK(set[0].get() != nullptr);
    for (auto& parts : forwarded) {
      CHECK(parts.Size() == 0);
    }
  };
  SECTION("truncated [H(0,0)]") { truncated(list(header(0, 0), fair::mq::MessagePtr{}), 1); }
  SECTION("truncated [H(2,2), P]") { truncated(list(header(2, 2), payload(), fair::mq::MessagePtr{}), 2); }
}

TEST_CASE("MultipartProxyFinalIndex")
{
  DataHeader dh;
  SECTION("old style 2^31")
  {
    dh.splitPayloadParts = k2p31;
    dh.splitPayloadIndex = 0;
    CHECK(getFinalIndex(dh, 0) == 2 * size_t{k2p31});
  }
  SECTION("new style 2^32-1")
  {
    dh.splitPayloadParts = kMax;
    dh.splitPayloadIndex = kMax;
    CHECK(getFinalIndex(dh, 0) == size_t{kMax} + 1);
  }
}

TEST_CASE("MultipartProxyInjectMissingData")
{
  fair::mq::Device device;
  std::vector<OutputRoute> routes{OutputRoute{.timeslice = 0, .maxTimeslices = 1, .matcher = OutputSpec{"TPC", "CLUSTERS", 0}, .channel = "out", .policy = nullptr}};
  auto check = [&](std::vector<fair::mq::MessagePtr>&& messages, char const* what) {
    INFO(what);
    fair::mq::Parts parts;
    for (auto& m : messages) {
      parts.AddPart(std::move(m));
    }
    Watchdog watchdog{what};
    REQUIRE_NOTHROW(injectMissingData(device, parts, routes, false, 0));
  };
  SECTION("block past the end [H(2,0), P]") { check(list(header(2, 0), payload()), "block past the end"); }
  SECTION("M1 [H(2^31,0), P]") { check(list(header(k2p31, 0), payload()), "M1"); }
  SECTION("odd count [H(0,0)]") { check(list(header(0, 0)), "odd count"); }
  SECTION("missing DPH [HnoDph, P]") { check(list(header(0, 0, false), payload()), "missing DPH"); }
  SECTION("null message [null, P, H, P]") { check(list(fair::mq::MessagePtr{}, payload(), header(0, 0), payload()), "null message"); }
}

TEST_CASE("MultipartProxyAdaptors")
{
  setenv("DPL_RAWPROXY_OVERRIDE_ORBITRESET", "0", 1);
  fair::mq::Device device;
  DeviceSpec spec{};
  SimpleRawDeviceService raw{&device, spec};
  ServiceRegistry registry;
  ServiceRegistryRef ref{registry};
  ref.registerService(ServiceRegistryHelpers::handleForService<RawDeviceService>(&raw));
  static std::string const none;
  ChannelRetriever noChannel = [](OutputSpec const&, DataProcessingHeader::StartTime) -> std::string const& { return none; };

  auto run = [&](InjectorFunction const& f, std::vector<fair::mq::MessagePtr>&& messages, char const* what) {
    INFO(what);
    fair::mq::Parts parts;
    for (auto& m : messages) {
      parts.AddPart(std::move(m));
    }
    TimingInfo timingInfo;
    bool stop = false;
    Watchdog watchdog{what};
    REQUIRE_NOTHROW(f(timingInfo, ref, parts, noChannel, 1, stop));
  };
  auto dpl = dplModelAdaptor({{o2::header::gDataOriginAny, o2::header::gDataDescriptionAny}}, DPLModelAdapterConfig{.throwOnUnmatchedInputs = false});
  SECTION("dplModelAdaptor M1 [H(2^31,0), P]") { run(dpl, list(header(k2p31, 0), payload()), "dplModelAdaptor M1"); }
  SECTION("dplModelAdaptor M1 [H(2^32-1,2^32-1), P]") { run(dpl, list(header(kMax, kMax), payload()), "dplModelAdaptor M1 new style"); }
  SECTION("dplModelAdaptor odd count [H(0,0)]")
  {
    // runNumber 0 makes the adaptor log the size of the payload after the header.
    auto noRun = header(0, 0);
    const_cast<DataHeader*>(o2::header::get<DataHeader*>(noRun->GetData()))->runNumber = 0;
    run(dpl, list(std::move(noRun)), "dplModelAdaptor odd count");
  }
  SECTION("o2DataModelAdaptor new style [H(2,2), P, P, H(0,0), P]")
  {
    auto o2 = o2DataModelAdaptor(OutputSpec{"TPC", "CLUSTERS", 0}, 0, 1);
    run(o2, list(header(2, 2), payload(), payload(), header(0, 0), payload()), "o2DataModelAdaptor new style");
  }
}

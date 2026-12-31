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

// producer -> processor -> consumer, the same whether processor and consumer
// have a device each or share one (DPL_MUX_PROCESSORS=processor,consumer).
// With --chain: producer -> processor -> relay -> consumer -> sink, to share
// one device between the three in the middle.
// With --slow NAME[,NAME], each takes a millisecond per message, so that what
// is sent to it piles up: more than an edge inside a device holds. With
// $DPL_MUX_TEST_TRACE set, each appends when it ran each message there.
// With --chain --burst N, processor sends N more messages to relay for each one,
// as soon as each is made, so that one callback sends more than the edge holds.
// With --stop-after N, processor (relay with --chain) calls endOfStream() at its
// Nth message: only it ends early, those which send to it do not.
// With --quit-at-eos each calls readyToQuit(Me) at its end of stream, and the slow
// ones take 5 ms, so that they still have messages when the others end.
// With --condition both processor and consumer get a condition object, in two
// versions, and each must be told of both.
// With --check-callbacks each must have been told of the device's state changes
// and of its shared memory regions.
// With --expect-options LINES each must see the values of its options which are
// in LINES, e.g. "processor: a 1 0,consumer: b 2 1 c,"
// With --extra-service consumer, and relay with --chain, need a service of the
// device which processor does not know about. There must be one for all of them.
// With --slicing-cache consumer has the services of an analysis task.
// With --tables processor also sends a table to consumer, which sends another.
// Each of the two checks what it got at its own end of stream, and appends
// it to $DPL_MUX_TEST_OUTPUT if set, so that two runs can be compared.
#include "Framework/CallbackService.h"
#include "Framework/ControlService.h"
#include "Framework/DataAllocator.h"
#include "Framework/EndOfStreamContext.h"
#include "Framework/InitContext.h"
#include "Framework/ProcessingContext.h"
#include "Framework/Logger.h"

#include <TMemFile.h>
#include <TNamed.h>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <tuple>

#include "Framework/ConfigParamSpec.h"
#include "Framework/DeviceSpec.h"
#include "Framework/DispatchPolicy.h"

namespace
{
int burst = 0;
}

void customize(std::vector<o2::framework::DispatchPolicy>& policies)
{
  policies.push_back({"burst", [](o2::framework::DeviceSpec const& spec) { return burst > 0 && spec.name == "processor"; },
                      o2::framework::DispatchPolicy::DispatchOp::WhenReady});
}

void customize(std::vector<o2::framework::ConfigParamSpec>& options)
{
  options.push_back({"chain", o2::framework::VariantType::Bool, false, {"three processors between producer and sink"}});
  options.push_back({"not-shareable", o2::framework::VariantType::Bool, false, {"consumer cannot share a device"}});
  options.push_back({"not-thread-safe", o2::framework::VariantType::Bool, false, {"consumer is not thread-safe"}});
  options.push_back({"burst", o2::framework::VariantType::Int, 0, {"more messages from processor to relay for each one"}});
  options.push_back({"slow", o2::framework::VariantType::String, "", {"processors which take 1 ms per message"}});
  options.push_back({"stop-after", o2::framework::VariantType::Int, 0, {"messages after which processor, or relay, asks for its end of stream"}});
  options.push_back({"quit-at-eos", o2::framework::VariantType::Bool, false, {"each is ready to quit at its end of stream"}});
  options.push_back({"condition", o2::framework::VariantType::Bool, false, {"processor and consumer get a condition object"}});
  options.push_back({"expect-options", o2::framework::VariantType::String, "", {"the options processor and consumer must see"}});
  options.push_back({"extra-service", o2::framework::VariantType::Bool, false, {"those after processor need a service of their device"}});
  options.push_back({"slicing-cache", o2::framework::VariantType::Bool, false, {"consumer has the services of an analysis task"}});
  options.push_back({"tables", o2::framework::VariantType::Bool, false, {"processor and consumer send tables"}});
  options.push_back({"check-callbacks", o2::framework::VariantType::Bool, false, {"each must get the callbacks about the device"}});
}

#include "Framework/runDataProcessing.h"
#include "Framework/ArrowTableSlicingCache.h"
#include "Framework/DataProcessingStats.h"
#include "Framework/TableBuilder.h"
#include "Framework/TableConsumer.h"

using namespace o2::framework;

namespace
{
constexpr int nMessages = 200;
std::string slow;
std::string stopping;
int stopAfter = 0;
bool quitAtEos = false;
bool condition = false;
bool checkCallbacks = false;
bool extraService = false;
bool slicingCache = false;
bool tables = false;
std::string expectOptions;

struct ExtraService {
  static inline int created = 0;
  std::string caller; // the data processor its callbacks are for
};

ServiceSpec extraServiceSpec()
{
  return {.name = "mux-test-extra",
          .init = [](ServiceRegistryRef, DeviceState&, fair::mq::ProgOptions&) {
            ExtraService::created++;
            return ServiceHandle{TypeIdHelpers::uniqueId<ExtraService>(), new ExtraService, ServiceKind::Serial}; },
          .preProcessing = [](ProcessingContext& pc, void* service) { ((ExtraService*)service)->caller = pc.services().get<DeviceSpec const>().name; },
          .postForkChild = [](ServiceRegistryRef) {
            auto* before = getenv("DPL_MUX_TEST_FORKED");
            setenv("DPL_MUX_TEST_FORKED", (std::string{before ? before : ""} + "x").c_str(), 1); },
          .kind = ServiceKind::Serial};
}

void sendTable(ProcessingContext& pc, Output const& output, int value)
{
  auto builder = pc.outputs().make<TableBuilder>(output);
  builder->persist<int>({"value"})(0, value);
}

struct Tally {
  int count = 0;
  long sum = 0;
  int previous = -1;
  bool ordered = true;
  int expected = nMessages;
  int conditions = 0;
  int stateChanges = 0;
  int regions = 0;
  std::vector<std::tuple<int64_t, int64_t, int>> ran;

  void add(int value)
  {
    ordered &= value > previous;
    previous = value;
    sum += value;
    count++;
  }

  void report(char const* who, ControlService& control, DataProcessingStats& stats) const
  {
    auto line = fmt::format("{} count={} sum={} ordered={}", who, count, sum, ordered);
    LOGP(info, "MUXTEST {}", line);
    if (auto* path = getenv("DPL_MUX_TEST_OUTPUT")) {
      std::ofstream(path, std::ios::app) << line << "\n";
    }
    if (auto* path = getenv("DPL_MUX_TEST_TRACE")) {
      std::ofstream trace(path, std::ios::app);
      for (auto [start, end, value] : ran) {
        trace << who << " " << start << " " << end << " " << value << "\n";
      }
    }
    if (count != expected || !ordered) {
      LOGP(error, "MUXTEST {} expected {} ordered messages", who, expected);
      control.readyToQuit(QuitRequest::All);
    }
    if (condition && conditions != 2) {
      LOGP(error, "MUXTEST {} expected 2 versions of the condition, was told of {}", who, conditions);
    }
    if (checkCallbacks && (stateChanges == 0 || regions == 0)) {
      LOGP(error, "MUXTEST {} expected the device's callbacks, got {} state changes and {} regions", who, stateChanges, regions);
    }
    if (tables && std::string_view{who} == "consumer" && getenv("DPL_MUX_PROCESSORS")) {
      // The totals are the device's: what both of them sent, and what consumer got.
      auto created = stats.metrics[(short)ProcessingStatsId::ARROW_MESSAGES_CREATED];
      auto destroyed = stats.metrics[(short)ProcessingStatsId::ARROW_MESSAGES_DESTROYED];
      if (created != 2 * expected || destroyed != expected) {
        LOGP(error, "MUXTEST {} expected {} tables created and {} destroyed, got {} and {}", who, 2 * expected, expected, created, destroyed);
      }
    }
    if (quitAtEos) {
      control.readyToQuit(QuitRequest::Me);
    }
  }
};

AlgorithmSpec tallying(char const* who, o2::header::DataDescription forward = {})
{
  return AlgorithmSpec{[who, forward](InitContext& ic) {
    if (!expectOptions.empty()) {
      auto seen = fmt::format("{}: {} {} {}", who, ic.options().get<std::string>("shared"), ic.options().get<int>("number"), ic.options().get<bool>("flag"));
      seen += ic.options().isSet("extra") ? " " + ic.options().get<std::string>("extra") + "," : ",";
      LOGP(info, "MUXTEST options {}", seen);
      if (expectOptions.find(seen) == std::string::npos) {
        LOGP(error, "MUXTEST {} expected other options", who);
      }
    }
    auto tally = std::make_shared<Tally>();
    // Those after the one which stops get as many as it does.
    if (stopAfter > 0 && (stopping == "processor" || std::string_view{who} != "processor")) {
      tally->expected = stopAfter;
    }
    ic.services().get<CallbackService>().set<CallbackService::Id::CCDBDeserialised>([tally](ConcreteDataMatcher&, void*) { tally->conditions++; });
    ic.services().get<CallbackService>().set<CallbackService::Id::DeviceStateChanged>([tally](ServiceRegistryRef, int) { tally->stateChanges++; });
    ic.services().get<CallbackService>().set<CallbackService::Id::RegionInfoCallback>([tally](fair::mq::RegionInfo const&) { tally->regions++; });
    ic.services().get<CallbackService>().set<CallbackService::Id::EndOfStream>([who, tally](EndOfStreamContext& ec) {
      tally->report(who, ec.services().get<ControlService>(), ec.services().get<DataProcessingStats>());
    });
    return [tally, forward, who, slow = slow.find(who) != std::string::npos](ProcessingContext& pc) {
      auto now = [] { return std::chrono::steady_clock::now().time_since_epoch().count(); };
      auto start = now();
      // What was ready together with the message it stopped at.
      if (stopping == who && tally->count == stopAfter) {
        return;
      }
      if (slow) {
        std::this_thread::sleep_for(std::chrono::milliseconds(quitAtEos ? 5 : 1));
      }
      auto value = pc.inputs().get<int>("in");
      tally->ran.emplace_back(start, now(), value);
      tally->add(value);
      if (int message = std::string_view{who} == "consumer" ? value / 3 : value; condition && std::string_view{pc.inputs().get<TNamed*>("cond")->GetTitle()} != (message < nMessages / 2 ? "v1" : "v2")) {
        LOGP(error, "MUXTEST {} expected the other version of the condition for message {}", who, message);
      }
      if (stopping == who && tally->count == stopAfter) {
        pc.services().get<ControlService>().endOfStream();
      }
      if (burst > 0 && std::string_view{who} == "processor") {
        // Each is sent as soon as it is made: one message each.
        for (int i = 0; i < burst; ++i) {
          pc.outputs().snapshot(Output{"TST", "BURST", (o2::header::DataHeader::SubSpecificationType)i}, std::vector<int>{value});
        }
      } else if (burst > 0 && std::string_view{who} == "relay" && pc.inputs().getNofParts(pc.inputs().getPos("burst")) != (size_t)burst) {
        tally->ordered = false;
      }
      if (extraService && (std::string_view{who} == "relay" || std::string_view{who} == "consumer")) {
        auto& caller = pc.services().get<ExtraService>().caller;
        std::string forked = getenv("DPL_MUX_TEST_FORKED") ? getenv("DPL_MUX_TEST_FORKED") : "";
        if (ExtraService::created != 1 || caller.empty() || caller == "processor" || forked != "x") {
          LOGP(error, "MUXTEST {} expected one service, got {} for {}, forked {}", who, ExtraService::created, caller, forked);
        }
      }
      if (slicingCache && std::string_view{who} == "consumer") {
        pc.services().get<ArrowTableSlicingCache>();
      }
      if (tables) {
        if (std::string_view{who} == "consumer" && pc.inputs().get<TableConsumer>("table")->asArrowTable()->num_rows() != 1) {
          LOGP(error, "MUXTEST {} expected a table of one row", who);
        }
        sendTable(pc, std::string_view{who} == "consumer" ? Output{"TST", "TABOUT", 0} : Output{"TST", "TAB", 0}, value);
      }
      if (forward != o2::header::DataDescription{}) {
        pc.outputs().make<int>(Output{"TST", forward, 0}) = 3 * value + 1;
      }
    };
  }};
}

// The same two payloads for all the messages, as the CCDB backend does.
void sendCondition(ProcessingContext& pc, int message)
{
  static DataAllocator::CacheId cached;
  Output output{"TST", "COND", 0};
  if (message != 0 && message != nMessages / 2) {
    pc.outputs().adoptFromCache(output, cached, o2::header::gSerializationMethodCCDB);
    return;
  }
  TMemFile file("ccdb", "RECREATE");
  TNamed object("condition", message == 0 ? "v1" : "v2");
  file.WriteObjectAny(&object, TNamed::Class(), "ccdb_object");
  file.Close();
  auto payload = pc.outputs().makeVector<char>(output);
  payload.resize(file.GetSize());
  file.CopyTo(payload.data(), payload.size());
  cached = pc.outputs().adoptContainer(output, std::move(payload), DataAllocator::CacheStrategy::Always, o2::header::gSerializationMethodCCDB);
}
} // namespace

WorkflowSpec defineDataProcessing(ConfigContext const& config)
{
  bool chain = config.options().get<bool>("chain");
  slow = config.options().get<std::string>("slow");
  burst = config.options().get<int>("burst");
  stopAfter = config.options().get<int>("stop-after");
  if (stopAfter > 0) {
    stopping = chain ? "relay" : "processor";
  }
  quitAtEos = config.options().get<bool>("quit-at-eos");
  condition = config.options().get<bool>("condition");
  checkCallbacks = config.options().get<bool>("check-callbacks");
  extraService = config.options().get<bool>("extra-service");
  slicingCache = config.options().get<bool>("slicing-cache");
  tables = config.options().get<bool>("tables");
  expectOptions = config.options().get<std::string>("expect-options");
  std::vector<DataProcessorLabel> consumerLabels;
  if (!config.options().get<bool>("not-thread-safe")) {
    consumerLabels.push_back({"thread-safe"});
  }
  if (!config.options().get<bool>("not-shareable")) {
    consumerLabels.push_back({"shareable"});
  }
  WorkflowSpec workflow{
    {"producer",
     {},
     {OutputSpec{"TST", "IN", 0}},
     AlgorithmSpec{[](ProcessingContext& pc) {
       static int sent = 0;
       if (condition) {
         sendCondition(pc, sent);
       }
       pc.outputs().make<int>(Output{"TST", "IN", 0}) = sent++;
       if (sent == nMessages) {
         pc.services().get<ControlService>().endOfStream();
         pc.services().get<ControlService>().readyToQuit(QuitRequest::Me);
       }
     }}},
    {.name = "processor",
     .inputs = {InputSpec{"in", "TST", "IN", 0}},
     .outputs = {OutputSpec{"TST", "OUT", 0}},
     .algorithm = tallying("processor", "OUT"),
     .labels = {{"thread-safe"}, {"shareable"}}},
    {.name = "consumer",
     .inputs = {InputSpec{"in", "TST", "OUT", 0}},
     .algorithm = tallying("consumer"),
     .labels = consumerLabels}};
  // The same names with other defaults, and one which only consumer has.
  workflow[1].options = {{"shared", VariantType::String, "one", {"a string"}}, {"number", VariantType::Int, 1, {"a number"}}, {"flag", VariantType::Bool, false, {"a flag"}}};
  workflow[2].options = {{"shared", VariantType::String, "two", {"a string"}}, {"number", VariantType::Int, 2, {"a number"}}, {"flag", VariantType::Bool, false, {"a flag"}}, {"extra", VariantType::String, "none", {"only here"}}};
  if (condition) {
    workflow[0].outputs.push_back(OutputSpec{"TST", "COND", 0});
    workflow[1].inputs.push_back(InputSpec{"cond", "TST", "COND", 0});
    workflow[2].inputs.push_back(InputSpec{"cond", "TST", "COND", 0});
  }
  if (tables) {
    workflow[1].outputs.push_back(OutputSpec{"TST", "TAB", 0});
    workflow[2].inputs.push_back(InputSpec{"table", "TST", "TAB", 0});
    workflow[2].outputs.push_back(OutputSpec{"TST", "TABOUT", 0});
  }
  if (slicingCache) {
    auto services = CommonServices::arrowServices();
    workflow[2].requiredServices.insert(workflow[2].requiredServices.end(), services.begin(), services.end());
  }
  if (chain) {
    workflow[2].inputs = {InputSpec{"in", "TST", "MID", 0}};
    workflow[2].outputs = {OutputSpec{"TST", "END", 0}};
    workflow[2].algorithm = tallying("consumer", "END");
    workflow.push_back({.name = "relay",
                        .inputs = {InputSpec{"in", "TST", "OUT", 0}},
                        .outputs = {OutputSpec{"TST", "MID", 0}},
                        .algorithm = tallying("relay", "MID"),
                        .labels = {{"thread-safe"}, {"shareable"}}});
    for (int i = 0; i < burst; ++i) {
      workflow[1].outputs.push_back(OutputSpec{"TST", "BURST", (o2::header::DataHeader::SubSpecificationType)i});
    }
    if (burst > 0) {
      workflow.back().inputs.push_back(InputSpec{"burst", ConcreteDataTypeMatcher{"TST", "BURST"}});
    }
    workflow.push_back({.name = "sink",
                        .inputs = {InputSpec{"in", "TST", "END", 0}},
                        .algorithm = tallying("sink"),
                        .labels = {{"thread-safe"}, {"shareable"}}});
  }
  if (extraService) {
    workflow[2].requiredServices.push_back(extraServiceSpec());
    if (chain) {
      workflow[3].requiredServices.push_back(extraServiceSpec());
    }
  }
  return workflow;
}

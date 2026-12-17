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

// A consumer with consumeWhenAllOrdered, slower than the producer, which never
// gets one of its inputs for one timeslice early in the run. Every later
// timeslice must still be consumed, in order, before the end of stream, also
// when the dispatch runs on a thread pool. With --producer-sleep-ms 0 all of
// it, and the end of stream, arrive before the consumer gets to the gap. With
// --gap 19 the gap is in the last data from upstream, which then announces past
// it with a timeslice without data, together with the end of stream. With
// --leading-gap N the first N timeslices get no data at all, so the consumer
// starts behind a gap, and with a producer sleep it must consume before the end
// of stream; DPL_DEFAULT_PIPELINE_LENGTH below nTimeslices fills its slots.
#include "Framework/CompletionPolicyHelpers.h"
#include "Framework/ConfigParamSpec.h"
#include <vector>

void customize(std::vector<o2::framework::ConfigParamSpec>& options)
{
  options.push_back({"producer-sleep-ms", o2::framework::VariantType::Int, 50, {"how long the producer takes per timeslice"}});
  options.push_back({"gap", o2::framework::VariantType::Int, 3, {"the timeslice which never gets all its inputs"}});
  options.push_back({"leading-gap", o2::framework::VariantType::Int, 0, {"how many timeslices at the start get no data at all"}});
  options.push_back({"relay-ms", o2::framework::VariantType::Int, -1, {"if >= 0, a relay between producer and consumer taking this long per timeslice"}});
}

void customize(std::vector<o2::framework::CompletionPolicy>& policies)
{
  policies.push_back(o2::framework::CompletionPolicyHelpers::consumeWhenAllOrdered("consumer"));
}

#include "Framework/runDataProcessing.h"
#include "Framework/CallbackService.h"
#include "Framework/ControlService.h"
#include "Framework/DeviceState.h"
#include "Framework/EndOfStreamContext.h"
#include "Framework/TimingInfo.h"

#include <fmt/ranges.h>
#include <chrono>
#include <memory>
#include <thread>

using namespace o2::framework;

namespace
{
constexpr size_t nTimeslices = 20;
} // namespace

WorkflowSpec defineDataProcessing(ConfigContext const& config)
{
  int sleepMs = config.options().get<int>("producer-sleep-ms");
  size_t gap = config.options().get<int>("gap");
  size_t leading = config.options().get<int>("leading-gap");
  DataProcessorSpec producer{
    .name = "producer",
    .outputs = {OutputSpec{{"a"}, "TST", "A"}, OutputSpec{{"b"}, "TST", "B"}},
    .algorithm = AlgorithmSpec{[sleepMs, gap, leading](ProcessingContext& pc) {
      auto timeslice = pc.services().get<TimingInfo>().timeslice;
      if (timeslice >= leading && timeslice < nTimeslices) {
        pc.outputs().make<size_t>(OutputRef{"a"}) = timeslice;
      }
      if (timeslice >= leading && timeslice != gap && timeslice < nTimeslices) {
        pc.outputs().make<size_t>(OutputRef{"b"}) = timeslice;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
      if (timeslice == nTimeslices) {
        pc.services().get<ControlService>().endOfStream();
        pc.services().get<ControlService>().readyToQuit(QuitRequest::Me);
      }
    }},
  };

  DataProcessorSpec consumer{
    .name = "consumer",
    .inputs = {InputSpec{"b", "TST", "B"}, InputSpec{"a", "TST", "A"}},
    .algorithm = AlgorithmSpec{[gap, leading, sleepMs](InitContext& ic) {
      auto seen = std::make_shared<std::vector<size_t>>();
      auto streaming = std::make_shared<size_t>(0);
      ic.services().get<CallbackService>().set<CallbackService::Id::EndOfStream>([seen, streaming, gap, leading, sleepMs](EndOfStreamContext&) {
        if (sleepMs > 0 && *streaming == 0) {
          LOGP(fatal, "ORDEREDGAPTEST consumed nothing before the end of stream: {}", fmt::join(*seen, ","));
        }
        std::vector<size_t> expected;
        for (size_t ts = leading; ts < nTimeslices; ++ts) {
          if (ts != gap) {
            expected.push_back(ts);
          }
        }
        if (*seen != expected) {
          LOGP(fatal, "ORDEREDGAPTEST consumed {} timeslices before the end of stream, {} expected: {}", seen->size(), expected.size(), fmt::join(*seen, ","));
        }
        LOGP(info, "ORDEREDGAPTEST consumed {}, {} before the end of stream", fmt::join(*seen, ","), *streaming);
      });
      return [seen, streaming](ProcessingContext& pc) {
        seen->push_back(pc.services().get<TimingInfo>().timeslice);
        *streaming += pc.services().get<DeviceState>().streaming == StreamingState::Streaming;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      };
    }},
  };

  int relayMs = config.options().get<int>("relay-ms");
  if (relayMs < 0) {
    return WorkflowSpec{producer, consumer};
  }
  DataProcessorSpec relay{
    .name = "relay",
    .inputs = {InputSpec{"a", "TST", "A"}, InputSpec{"b", "TST", "B"}},
    .outputs = {OutputSpec{{"c"}, "TST", "C"}, OutputSpec{{"d"}, "TST", "D"}},
    .algorithm = AlgorithmSpec{[relayMs](ProcessingContext& pc) {
      std::this_thread::sleep_for(std::chrono::milliseconds(relayMs));
      pc.outputs().make<size_t>(OutputRef{"c"}) = pc.inputs().get<size_t>("a");
      pc.outputs().make<size_t>(OutputRef{"d"}) = pc.inputs().get<size_t>("b");
    }},
  };
  consumer.inputs = {InputSpec{"b", "TST", "D"}, InputSpec{"a", "TST", "C"}};
  return WorkflowSpec{producer, relay, consumer};
}

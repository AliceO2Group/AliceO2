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
// it with a timeslice without data, together with the end of stream.
#include "Framework/CompletionPolicyHelpers.h"
#include "Framework/ConfigParamSpec.h"
#include <vector>

void customize(std::vector<o2::framework::ConfigParamSpec>& options)
{
  options.push_back({"producer-sleep-ms", o2::framework::VariantType::Int, 50, {"how long the producer takes per timeslice"}});
  options.push_back({"gap", o2::framework::VariantType::Int, 3, {"the timeslice which never gets all its inputs"}});
}

void customize(std::vector<o2::framework::CompletionPolicy>& policies)
{
  policies.push_back(o2::framework::CompletionPolicyHelpers::consumeWhenAllOrdered("consumer"));
}

#include "Framework/runDataProcessing.h"
#include "Framework/CallbackService.h"
#include "Framework/ControlService.h"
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
  DataProcessorSpec producer{
    .name = "producer",
    .outputs = {OutputSpec{{"a"}, "TST", "A"}, OutputSpec{{"b"}, "TST", "B"}},
    .algorithm = AlgorithmSpec{[sleepMs, gap](ProcessingContext& pc) {
      auto timeslice = pc.services().get<TimingInfo>().timeslice;
      if (timeslice < nTimeslices) {
        pc.outputs().make<size_t>(OutputRef{"a"}) = timeslice;
      }
      if (timeslice != gap && timeslice < nTimeslices) {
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
    .algorithm = AlgorithmSpec{[gap](InitContext& ic) {
      auto seen = std::make_shared<std::vector<size_t>>();
      ic.services().get<CallbackService>().set<CallbackService::Id::EndOfStream>([seen, gap](EndOfStreamContext&) {
        std::vector<size_t> expected;
        for (size_t ts = 0; ts < nTimeslices; ++ts) {
          if (ts != gap) {
            expected.push_back(ts);
          }
        }
        if (*seen != expected) {
          LOGP(fatal, "ORDEREDGAPTEST consumed {} timeslices before the end of stream, {} expected: {}", seen->size(), expected.size(), fmt::join(*seen, ","));
        }
        LOGP(info, "ORDEREDGAPTEST consumed {}", fmt::join(*seen, ","));
      });
      return [seen](ProcessingContext& pc) {
        seen->push_back(pc.services().get<TimingInfo>().timeslice);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      };
    }},
  };

  return WorkflowSpec{producer, consumer};
}

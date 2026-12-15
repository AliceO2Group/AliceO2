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
#include "Framework/CompletionPolicyHelpers.h"
#include "Framework/ConfigParamSpec.h"

void customize(std::vector<o2::framework::CompletionPolicy>& policies)
{
  policies.push_back(o2::framework::CompletionPolicyHelpers::consumeWhenAllOrdered("ordered-.*"));
}

void customize(std::vector<o2::framework::ConfigParamSpec>& options)
{
  options.push_back(o2::framework::ConfigParamSpec{"missing", o2::framework::VariantType::String, "", {"timeframe missing: direct or relayed"}});
}

#include "Framework/CallbackService.h"
#include "Framework/ControlService.h"
#include "Framework/DeviceSpec.h"
#include "Framework/EndOfStreamContext.h"
#include "Framework/Logger.h"
#include "Framework/runDataProcessing.h"

using namespace o2::framework;

// A source with two time-pipelined lanes, like the AOD reader with --readers 2,
// where one lane has nothing to read and ends immediately. The other lane must
// still deliver all its data: the completed channel must hold back neither the
// polling of the other channel nor the oldest possible timeslice.
// ordered-consumer sends what it gets on to after-ordered, which must get all of
// it before the end of stream of ordered-consumer.
// No ordered consumer, whether it reads the lanes directly (ordered-direct) or
// behind another device (ordered-consumer, ordered-relayed), must report the
// timeslices of the ended lane as dropped. A timeframe really missing must be:
// with --missing direct, the live lane does not send it to ordered-direct; with
// --missing relayed, relay drops it on its way to ordered-relayed.
constexpr int nTimeframes = 100;
constexpr int missingTimeframe = 10;

DataProcessorSpec consumer(std::string name, InputSpec input, std::vector<OutputSpec> outputs = {}, int expected = nTimeframes, int drop = -1)
{
  return DataProcessorSpec{
    .name = name,
    .inputs = {input},
    .outputs = outputs,
    .algorithm = adaptStateful([relay = !outputs.empty(), expected, drop](CallbackService& callbacks) {
      static int received = 0;
      callbacks.set<CallbackService::Id::EndOfStream>([expected](EndOfStreamContext&) {
        if (received != expected) {
          LOGP(fatal, "Received {} timeframes, expected {}", received, expected);
        }
      });
      return adaptStateless([relay, drop](InputRecord& inputs, DataAllocator& allocator) {
        received++;
        if (relay && inputs.get<int>("data") != drop) {
          allocator.make<int>(OutputRef{"out"}) = inputs.get<int>("data");
        }
      });
    })};
}

WorkflowSpec defineDataProcessing(ConfigContext const& config)
{
  auto missing = config.options().get<std::string>("missing");
  return WorkflowSpec{
    timePipeline(DataProcessorSpec{
                   .name = "producer",
                   .outputs = {OutputSpec{{"data"}, "TST", "PIPELINED", 0}, OutputSpec{{"direct"}, "TST", "PIPELINED", 1}},
                   .algorithm = adaptStateless([missing](DataAllocator& outputs, ControlService& control, DeviceSpec const& spec) {
                     static int sent = 0;
                     if (spec.inputTimesliceId == 1 || sent == nTimeframes) {
                       control.endOfStream();
                       control.readyToQuit(QuitRequest::Me);
                       return;
                     }
                     if (missing != "direct" || sent != missingTimeframe) {
                       outputs.make<int>(Output{"TST", "PIPELINED", 1}) = sent;
                     }
                     outputs.make<int>(Output{"TST", "PIPELINED", 0}) = sent++;
                   })},
                 2),
    consumer("consumer", {"data", "TST", "PIPELINED", 0}), consumer("ordered-consumer", {"data", "TST", "PIPELINED", 0}, {OutputSpec{{"out"}, "TST", "ORDERED"}}), consumer("after-ordered", {"data", "TST", "ORDERED"}), consumer("ordered-direct", {"data", "TST", "PIPELINED", 1}, {}, nTimeframes - (missing == "direct")), consumer("relay", {"data", "TST", "PIPELINED", 0}, {OutputSpec{{"out"}, "TST", "RELAYED"}}, nTimeframes, missing == "relayed" ? missingTimeframe : -1), consumer("ordered-relayed", {"data", "TST", "RELAYED"}, {}, nTimeframes - (missing == "relayed"))};
}

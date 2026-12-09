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

void customize(std::vector<o2::framework::CompletionPolicy>& policies)
{
  policies.push_back(o2::framework::CompletionPolicyHelpers::consumeWhenAllOrdered("ordered-consumer"));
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
constexpr int nTimeframes = 100;

DataProcessorSpec consumer(std::string name, InputSpec input = {"data", "TST", "PIPELINED"}, std::vector<OutputSpec> outputs = {})
{
  return DataProcessorSpec{
    .name = name,
    .inputs = {input},
    .outputs = outputs,
    .algorithm = adaptStateful([relay = !outputs.empty()](CallbackService& callbacks) {
      static int received = 0;
      callbacks.set<CallbackService::Id::EndOfStream>([](EndOfStreamContext&) {
        if (received != nTimeframes) {
          LOGP(fatal, "Received {} timeframes, expected {}", received, nTimeframes);
        }
      });
      return adaptStateless([relay](InputRecord& inputs, DataAllocator& allocator) {
        received++;
        if (relay) {
          allocator.make<int>(OutputRef{"out"}) = inputs.get<int>("data");
        }
      });
    })};
}

WorkflowSpec defineDataProcessing(ConfigContext const&)
{
  return WorkflowSpec{
    timePipeline(DataProcessorSpec{
                   .name = "producer",
                   .outputs = {OutputSpec{{"data"}, "TST", "PIPELINED"}},
                   .algorithm = adaptStateless([](DataAllocator& outputs, ControlService& control, DeviceSpec const& spec) {
                     static int sent = 0;
                     if (spec.inputTimesliceId == 1 || sent == nTimeframes) {
                       control.endOfStream();
                       control.readyToQuit(QuitRequest::Me);
                       return;
                     }
                     outputs.make<int>(Output{"TST", "PIPELINED", 0}) = sent++;
                   })},
                 2),
    consumer("consumer"), consumer("ordered-consumer", {"data", "TST", "PIPELINED"}, {OutputSpec{{"out"}, "TST", "ORDERED"}}), consumer("after-ordered", {"data", "TST", "ORDERED"})};
}

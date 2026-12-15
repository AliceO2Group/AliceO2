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
  policies.push_back(o2::framework::CompletionPolicyHelpers::consumeWhenAny("timer-task"));
  policies.push_back(o2::framework::CompletionPolicyHelpers::consumeWhenAllOrdered("ordered"));
}

#include "Framework/CallbackService.h"
#include "Framework/ControlService.h"
#include "Framework/EndOfStreamContext.h"
#include "Framework/Logger.h"
#include "Framework/runDataProcessing.h"

using namespace o2::framework;

// A device with a timer input, like a QC task, inside a chain of devices
// relaying timeframes to an ordered consumer. When its timeframe input ends,
// only its timer channel, counting in wall-clock microseconds, is left open:
// neither its oldest possible timeslice nor that of relay, which gets it
// through timer-task's output, may move there, or ordered skips to it and
// reports dropped timeframes which never existed.
constexpr int nTimeframes = 10;

WorkflowSpec defineDataProcessing(ConfigContext const&)
{
  return WorkflowSpec{
    DataProcessorSpec{
      .name = "producer",
      .outputs = {OutputSpec{{"a"}, "TST", "A"}, OutputSpec{{"b"}, "TST", "B"}},
      .algorithm = adaptStateless([](DataAllocator& outputs, ControlService& control) {
        static int sent = 0;
        outputs.make<int>(OutputRef{"b"}) = sent;
        outputs.make<int>(OutputRef{"a"}) = sent++;
        // End with the last timeframe: a call without output would be a timeslice dropped downstream.
        if (sent == nTimeframes) {
          control.endOfStream();
          control.readyToQuit(QuitRequest::Me);
        }
      })},
    DataProcessorSpec{
      .name = "timer-task",
      .inputs = {InputSpec{"b", "TST", "B"}, InputSpec{"timer", "TST", "TIMER", 0, Lifetime::Timer}},
      .outputs = {OutputSpec{{"out"}, "TST", "C"}},
      .algorithm = adaptStateless([](InputRecord& inputs, DataAllocator& outputs) {
        if (inputs.isValid("b")) {
          outputs.make<int>(OutputRef{"out"}) = inputs.get<int>("b");
        }
      })},
    DataProcessorSpec{
      .name = "relay",
      .inputs = {InputSpec{"a", "TST", "A"}, InputSpec{"c", "TST", "C"}},
      .outputs = {OutputSpec{{"out"}, "TST", "D"}},
      .algorithm = adaptStateless([](InputRecord& inputs, DataAllocator& outputs) {
        outputs.make<int>(OutputRef{"out"}) = inputs.get<int>("a");
      })},
    DataProcessorSpec{
      .name = "ordered",
      .inputs = {InputSpec{"d", "TST", "D"}},
      .algorithm = adaptStateful([](CallbackService& callbacks) {
        static int received = 0;
        callbacks.set<CallbackService::Id::EndOfStream>([](EndOfStreamContext&) {
          if (received != nTimeframes) {
            LOGP(fatal, "Received {} timeframes, expected {}", received, nTimeframes);
          }
        });
        return adaptStateless([]() { received++; });
      })}};
}

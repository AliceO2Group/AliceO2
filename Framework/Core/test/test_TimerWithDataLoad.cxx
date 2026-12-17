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
}

#include "Framework/ControlService.h"
#include "Framework/Logger.h"
#include "Framework/runDataProcessing.h"

#include <chrono>
#include <thread>

using namespace o2::framework;

// A device with a data input and a timer input, like a QC task, under a steady
// flow of data. Its timer must keep ticking while it is busy with the data,
// also when the computation runs on a thread pool (DPL_THREADPOOL_SIZE > 0).
constexpr int nTicks = 5;

WorkflowSpec defineDataProcessing(ConfigContext const&)
{
  return WorkflowSpec{
    DataProcessorSpec{
      .name = "producer",
      .outputs = {OutputSpec{{"data"}, "TST", "DATA"}},
      .algorithm = adaptStateless([](DataAllocator& outputs) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        outputs.make<int>(OutputRef{"data"}) = 0;
      })},
    DataProcessorSpec{
      .name = "timer-task",
      .inputs = {InputSpec{"data", "TST", "DATA"}, InputSpec{"timer", "TST", "TIMER", 0, Lifetime::Timer}},
      .algorithm = adaptStateless([](InputRecord& inputs, ControlService& control) {
        static int ticks = 0;
        static auto start = std::chrono::steady_clock::now();
        if (inputs.isValid("timer") && ++ticks == nTicks) {
          control.readyToQuit(QuitRequest::All);
        }
        if (ticks < nTicks && std::chrono::steady_clock::now() - start > std::chrono::seconds(10)) {
          LOGP(fatal, "Only {} timer ticks out of {} in 10 s of data, with a period of 100 ms", ticks, nTicks);
        }
      }),
      .options = {ConfigParamSpec{"period-timer", VariantType::Int, 100000, {"period of timer"}}}}};
}

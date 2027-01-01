// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

// A source waits at its limit of timeframes in flight for a report which never comes:
// it must nevertheless stop when the workflow quits.
#include "Framework/ChannelSpecHelpers.h"
#include "Framework/ControlService.h"
#include "Framework/RateLimiter.h"
#include "Framework/runDataProcessing.h"

#include <chrono>
#include <thread>

using namespace o2::framework;

WorkflowSpec defineDataProcessing(ConfigContext const&)
{
  // Nobody binds this address
  const auto channel = fmt::format("name=metric-feedback,type=pull,method=connect,address=ipc://{}metric-feedback-nobody,transport=shmem,rateLogging=0",
                                   ChannelSpecHelpers::defaultIPCFolder());
  return {
    {.name = "source",
     .outputs = {OutputSpec{{"data"}, "TST", "DATA"}},
     .algorithm = adaptStateless([](ProcessingContext& ctx) {
       static RateLimiter limiter;
       limiter.check(ctx, 1, 0);
       ctx.outputs().make<int>(OutputRef{"data"}) = 0;
     }),
     .options = {ConfigParamSpec{"channel-config", VariantType::String, channel, {"channel on which nothing is reported"}}}},
    {.name = "consumer",
     .inputs = {InputSpec{"data", "TST", "DATA"}},
     .algorithm = adaptStateless([](ControlService& control) {
       // Leave the source the time to reach its limit
       std::this_thread::sleep_for(std::chrono::seconds(1));
       control.readyToQuit(QuitRequest::All);
     })}};
}

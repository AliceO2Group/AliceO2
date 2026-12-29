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
#include "Framework/ConfigParamSpec.h"

void customize(std::vector<o2::framework::ConfigParamSpec>& options)
{
  options.push_back(o2::framework::ConfigParamSpec{"second-source", o2::framework::VariantType::Bool, false, {"replace the consumer with a second source which ends first"}});
}

#include "Framework/CallbackService.h"
#include "Framework/ChannelSpecHelpers.h"
#include "Framework/ControlService.h"
#include "Framework/EndOfStreamContext.h"
#include "Framework/Logger.h"
#include "Framework/RateLimiter.h"
#include "Framework/RawDeviceService.h"
#include "Framework/runDataProcessing.h"
#include <fairmq/Device.h>
#include <fairmq/ProgOptions.h>
#include <chrono>
#include <thread>

using namespace o2::framework;

// A source which waits for the timeframes in flight, like the CTF reader with
// --timeframes-rate-limit. The dummy sink reports a timeframe as consumed when the
// oldest possible timeslice moves past it, so the source must announce this for the
// timeframe it just sent, before it waits to send the next one. Otherwise the
// workflow stops after as many timeframes as are allowed in flight.
// With --second-source the source sends directly to the dummy sink, and so does a relay
// behind a second source, which ends after one timeframe. The relay delays its end of
// stream until the first source waits at its limit: only this end of stream then tells
// the sink that more was consumed.
constexpr int nTimeframes = 10;

WorkflowSpec defineDataProcessing(ConfigContext const& config)
{
  const auto channel = fmt::format("name=metric-feedback,type=pull,method=connect,address=ipc://{}metric-feedback-{},transport=shmem,rateLogging=0",
                                   ChannelSpecHelpers::defaultIPCFolder(), config.options().get<std::string>("timeframes-rate-limit-ipcid"));
  WorkflowSpec workflow{
    {.name = "source",
     .outputs = {OutputSpec{{"data"}, "TST", "DATA"}},
     .algorithm = adaptStateless([](ProcessingContext& ctx) {
       static RateLimiter limiter;
       static int sent = 0;
       static const int limit = std::stoi(ctx.services().get<RawDeviceService>().device()->fConfig->GetValue<std::string>("timeframes-rate-limit"));
       limiter.check(ctx, limit, 0);
       ctx.outputs().make<int>(OutputRef{"data"}) = sent;
       if (++sent == nTimeframes) {
         ctx.services().get<ControlService>().endOfStream();
         ctx.services().get<ControlService>().readyToQuit(QuitRequest::Me);
       }
     }),
     .options = {ConfigParamSpec{"channel-config", VariantType::String, channel, {"channel on which the dummy sink reports the consumed timeframes"}}}},
    {.name = "consumer",
     .inputs = {InputSpec{"data", "TST", "DATA"}},
     .algorithm = adaptStateful([](CallbackService& callbacks) {
       static int received = 0;
       callbacks.set<CallbackService::Id::EndOfStream>([](EndOfStreamContext&) {
         if (received != nTimeframes) {
           LOGP(fatal, "Received {} timeframes, expected {}", received, nTimeframes);
         }
       });
       return adaptStateless([](InputRecord& inputs) {
         if (inputs.get<int>("data") != received) {
           LOGP(fatal, "Received timeframe {}, expected {}", inputs.get<int>("data"), received);
         }
         received++;
       });
     })}};
  if (config.options().get<bool>("second-source")) {
    workflow[1] = {.name = "ends-first",
                   .outputs = {OutputSpec{{"other"}, "TST", "OTHER"}},
                   .algorithm = adaptStateless([](DataAllocator& outputs, ControlService& control) {
                     outputs.make<int>(OutputRef{"other"}) = 0;
                     control.endOfStream();
                     control.readyToQuit(QuitRequest::Me);
                   })};
    workflow.push_back({.name = "relay",
                        .inputs = {InputSpec{"other", "TST", "OTHER"}},
                        .outputs = {OutputSpec{{"relayed"}, "TST", "RELAYED"}},
                        .algorithm = adaptStateful([](CallbackService& callbacks) {
                          callbacks.set<CallbackService::Id::EndOfStream>([](EndOfStreamContext&) { std::this_thread::sleep_for(std::chrono::seconds(2)); });
                          return adaptStateless([](DataAllocator& outputs) { outputs.make<int>(OutputRef{"relayed"}) = 0; });
                        })});
  }
  return workflow;
}

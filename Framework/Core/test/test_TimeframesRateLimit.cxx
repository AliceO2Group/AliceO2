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

using namespace o2::framework;

// A source which waits for the timeframes in flight, like the CTF reader with
// --timeframes-rate-limit. The dummy sink reports a timeframe as consumed when the
// oldest possible timeslice moves past it, so the source must announce this for the
// timeframe it just sent, before it waits to send the next one. Otherwise the
// workflow stops after as many timeframes as are allowed in flight.
constexpr int nTimeframes = 10;

WorkflowSpec defineDataProcessing(ConfigContext const& config)
{
  const auto channel = fmt::format("name=metric-feedback,type=pull,method=connect,address=ipc://{}metric-feedback-{},transport=shmem,rateLogging=0",
                                   ChannelSpecHelpers::defaultIPCFolder(), config.options().get<std::string>("timeframes-rate-limit-ipcid"));
  return WorkflowSpec{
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
}

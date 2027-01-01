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
  options.push_back(o2::framework::ConfigParamSpec{"sink-ipcid", o2::framework::VariantType::String, "", {"like timeframes-rate-limit-ipcid, for a dummy sink which can share its device"}});
  options.push_back(o2::framework::ConfigParamSpec{"incomplete", o2::framework::VariantType::Bool, false, {"every other timeframe is incomplete for a relay which cannot run when it arrives"}});
}

#include "Framework/DeviceSpec.h"
#include "Framework/DispatchPolicy.h"

void customize(std::vector<o2::framework::DispatchPolicy>& policies)
{
  policies.push_back({"burst", [](o2::framework::DeviceSpec const& spec) { return spec.name == "busy-relay"; }, o2::framework::DispatchPolicy::DispatchOp::WhenReady});
}

#include "Framework/CallbackService.h"
#include "Framework/ChannelSpecHelpers.h"
#include "Framework/CommonDataProcessors.h"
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
// With --sink-ipcid the timeframes are reported by a dummy sink called "sink", as those
// which are injected cannot share a device. It is meant to share the one of the consumer,
// or of the relay (DPL_MUX_PROCESSORS=consumer,sink).
// With --incomplete every other timeframe misses a part for a relay which shares the device
// of the slow consumer (DPL_MUX_PROCESSORS=busy-relay,consumer) and still waits for it to
// take what was sent for the previous one, while the sink, in a device of its own, does not.
// The relay must drop it afterwards, although nothing else arrives.
constexpr int nTimeframes = 10;

WorkflowSpec defineDataProcessing(ConfigContext const& config)
{
  const auto sinkId = config.options().get<std::string>("sink-ipcid");
  const auto address = fmt::format("address=ipc://{}metric-feedback-{},transport=shmem,rateLogging=0",
                                   ChannelSpecHelpers::defaultIPCFolder(), sinkId.empty() ? config.options().get<std::string>("timeframes-rate-limit-ipcid") : sinkId);
  const auto channel = "name=metric-feedback,type=pull,method=connect," + address;
  WorkflowSpec workflow{
    {.name = "source",
     .outputs = {OutputSpec{{"data"}, "TST", "DATA"}},
     .algorithm = adaptStateless([](ProcessingContext& ctx) {
       static RateLimiter limiter;
       static int sent = 0;
       static const int limit = std::stoi(ctx.services().get<RawDeviceService>().device()->fConfig->GetValue<std::string>("timeframes-rate-limit"));
       limiter.check(ctx, limit, 0);
       ctx.outputs().make<int>(OutputRef{"data"}) = sent;
       if (ctx.outputs().isAllowed(Output{"TST", "PART", 0}) && sent % 2 == 0) {
         ctx.outputs().make<int>(Output{"TST", "PART", 0}) = sent;
       }
       if (++sent == nTimeframes) {
         LOGP(info, "Sent all {} timeframes", sent);
         ctx.services().get<ControlService>().endOfStream();
         ctx.services().get<ControlService>().readyToQuit(QuitRequest::Me);
       }
     }),
     .options = {ConfigParamSpec{"channel-config", VariantType::String, channel, {"channel on which the dummy sink reports the consumed timeframes"}}}},
    {.name = "consumer",
     .inputs = {InputSpec{"data", "TST", "DATA"}},
     .algorithm = adaptStateful([](CallbackService& callbacks) {
       static int received = 0;
       callbacks.set<CallbackService::Id::DomainInfoUpdated>([](ServiceRegistryRef services, size_t, ChannelIndex) {
         if (services.get<DeviceSpec const>().name != "consumer") {
           LOGP(fatal, "The consumer was called with the services of {}", services.get<DeviceSpec const>().name);
         }
       });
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
     }),
     .labels = {{"shareable"}}}};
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
                        }),
                        .labels = {{"shareable"}}});
  }
  if (config.options().get<bool>("incomplete")) {
    constexpr int nMessages = 20; // more than the device holds between the two
    workflow[0].outputs.push_back(OutputSpec{"TST", "PART", 0});
    workflow[1].inputs.clear();
    workflow[1].algorithm = adaptStateful([](CallbackService& callbacks) {
      callbacks.set<CallbackService::Id::ClockTick>([]() { std::this_thread::sleep_for(std::chrono::milliseconds(20)); });
      return adaptStateless([]() {});
    });
    std::vector<OutputSpec> outputs{OutputSpec{"TST", "DONE", 0}};
    for (int i = 0; i < nMessages; ++i) {
      outputs.push_back(OutputSpec{"TST", "BURST", (o2::header::DataHeader::SubSpecificationType)i});
      workflow[1].inputs.push_back(InputSpec{fmt::format("burst{}", i), "TST", "BURST", (o2::header::DataHeader::SubSpecificationType)i});
    }
    workflow.push_back({.name = "busy-relay",
                        .inputs = {InputSpec{"data", "TST", "DATA"}, InputSpec{"part", "TST", "PART"}},
                        .outputs = outputs,
                        .algorithm = adaptStateless([](DataAllocator& outputs) {
                          outputs.make<int>(Output{"TST", "DONE", 0}) = 0;
                          for (int i = 0; i < nMessages; ++i) {
                            outputs.snapshot(Output{"TST", "BURST", (o2::header::DataHeader::SubSpecificationType)i}, i);
                          }
                        }),
                        .labels = {{"shareable"}}});
  }
  if (!sinkId.empty()) {
    std::vector<InputSpec> inputs{InputSpec{"data", "TST", "DATA", 0, Lifetime::Sporadic}};
    if (config.options().get<bool>("incomplete")) {
      inputs = {InputSpec{"done", "TST", "DONE", 0, Lifetime::Sporadic}};
    }
    if (config.options().get<bool>("second-source")) {
      inputs.push_back(InputSpec{"relayed", "TST", "RELAYED", 0, Lifetime::Sporadic});
    }
    workflow.push_back(CommonDataProcessors::getDummySink(inputs, "name=metric-feedback,type=push,method=bind," + address));
    workflow.back().name = "sink";
    workflow.back().labels.push_back({"shareable"});
  }
  return workflow;
}

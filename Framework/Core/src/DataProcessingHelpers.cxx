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
#include "Framework/DataProcessingHelpers.h"
#include <cassert>
#include <mutex>
#include "Framework/DataSender.h"
#include "Framework/SourceInfoHeader.h"
#include "Framework/DomainInfoHeader.h"
#include "Framework/ChannelSpec.h"
#include "Framework/ChannelInfo.h"
#include "MemoryResources/MemoryResources.h"
#include "Framework/FairMQDeviceProxy.h"
#include "Headers/DataHeader.h"
#include "Headers/DataHeaderHelpers.h"
#include "Headers/Stack.h"
#include "Framework/Logger.h"
#include "Framework/SendingPolicy.h"
#include "Framework/RawDeviceService.h"
#include "Framework/DeviceState.h"
#include "Framework/DeviceContext.h"
#include "Framework/ProcessingPolicies.h"
#include "Framework/Signpost.h"
#include "Framework/CallbackService.h"
#include "Framework/DefaultsHelpers.h"
#include "Framework/ServiceRegistryRef.h"
#include "Framework/DeviceSpec.h"
#include "Framework/ControlService.h"
#include "Framework/DataProcessingContext.h"
#include "Framework/DeviceStateEnums.h"
#include "Headers/DataHeader.h"
#include "Framework/DataProcessingHeader.h"
#include "Framework/DataProcessingStats.h"
#include "DecongestionService.h"
#include "x9.h"

#include <fairmq/Device.h>
#include <fairmq/Channel.h>

#include <uv.h>
#include <algorithm>
#include <bit>

// A log to use for general device logging
O2_DECLARE_DYNAMIC_LOG(device);
// Stream which keeps track of the calibration lifetime logic
O2_DECLARE_DYNAMIC_LOG(calibration);
O2_DECLARE_DYNAMIC_LOG(forwarding);

namespace o2::framework
{
void DataProcessingHelpers::sendEndOfStream(ServiceRegistryRef const& ref, OutputChannelSpec const& channel)
{
  fair::mq::Device* device = ref.get<RawDeviceService>().device();
  fair::mq::Parts parts;
  fair::mq::MessagePtr payload(device->NewMessage());
  SourceInfoHeader sih;
  sih.state = InputChannelState::Completed;
  fair::mq::ChannelResource resource{device->GetChannel(channel.name, 0).Transport()};
  auto header = o2::pmr::getMessage(o2::header::Stack{&resource, sih});
  // sigh... See if we can avoid having it const by not
  // exposing it to the user in the first place.
  parts.AddPart(std::move(header));
  parts.AddPart(std::move(payload));
  // Through the queue like everything else: sent directly, from a pool thread,
  // it went out alongside the loop's sends on the same channel.
  auto& channels = ref.get<DeviceSpec const>().outputChannels;
  queueOutbound(ref, parts, {.kind = OutboundItem::Kind::EndOfStream, .channel = {(int)(&channel - channels.data())}});
  drainOutbound(ref);
  LOGP(info, "Sending end-of-stream message to channel {}", channel.name);
}

namespace
{
/// The device's outbound queue, looked up with the device salt rather than
/// whichever salt the caller happens to hold.
///
/// A plain ref.get<DeviceContext>() from a stream works, but on the way it
/// caches the service into that stream's slice of the registry, and the
/// registry only probes MAX_DISTANCE entries from a bucket before giving up.
/// One more per-stream entry is enough to push a neighbour over: with a thread
/// pool enabled it was data-allocator which then failed to register at all.
OutboundQueue& outboundFor(ServiceRegistryRef ref)
{
  auto* deviceRef = ServiceRegistryRef::globalDeviceRef();
  if (deviceRef != nullptr) {
    return *deviceRef->get<DeviceContext>().outbound;
  }
  // Not set outside a real device, e.g. in tests which drive the helpers
  // directly. Then the caller's own salt is all there is.
  return *ref.get<DeviceContext>().outbound;
}

// Held to push to the outbound queue and to drain it. With a thread pool several
// streams forward and send at once: only one of them may drain at a time, or two
// would pop consecutive items and the later could go out first. Recursive because
// a push which finds the queue full drains it.
std::recursive_mutex outboundMutex;
} // namespace

void DataProcessingHelpers::queueOutbound(ServiceRegistryRef ref, fair::mq::Parts& parts, OutboundItem what)
{
  auto& outbound = outboundFor(ref);
  what.dataProcessorId = ref.salt().dataProcessorId;
  std::scoped_lock lock(outboundMutex);
  if (!outbound.push(parts, what)) {
    // Draining is what makes room, and we are the thread which drains, so there
    // is nothing to wait for.
    drainOutbound(ref);
    bool queued = outbound.push(parts, what);
    assert(queued);
  }
}

// Hand whatever is queued to the channels, in the order it was queued. Sends
// block only once FairMQ's own outgoing buffer is full, which is genuine
// backpressure and is what happens today with the sends written inline.
void DataProcessingHelpers::drainOutbound(ServiceRegistryRef drainer)
{
  std::scoped_lock lock(outboundMutex);
  auto& outbound = outboundFor(drainer);
  O2_SIGNPOST_ID_GENERATE(sid, forwarding);
  OutboundItem item{};
  while (outbound.pop(item)) {
    // Channel indices are those of the data processor which queued the item.
    auto ref = drainer.forDataProcessor(item.dataProcessorId);
    auto& proxy = ref.get<FairMQDeviceProxy>();
    switch (item.kind) {
      case OutboundItem::Kind::Forward: {
        ForwardChannelInfo info = proxy.getForwardChannelInfo(item.channel);
        if (info.policy == nullptr) {
          O2_SIGNPOST_EVENT_EMIT_ERROR(forwarding, sid, "drainOutbound", "Forwarding to %{public}s %d has no policy.", info.name.c_str(), item.channel.value);
          break;
        }
        O2_SIGNPOST_EVENT_EMIT(forwarding, sid, "drainOutbound", "Forwarding to %{public}s %d", info.name.c_str(), item.channel.value);
        info.policy->forward(outbound.parts(item.parts), item.channel, ref);
      } break;
      case OutboundItem::Kind::Send:
        ref.get<DataSender>().send(outbound.parts(item.parts), item.channel);
        break;
      case OutboundItem::Kind::OldestPossibleOutput: {
        auto& info = proxy.getOutputChannelInfo(item.channel);
        info.policy->send(outbound.parts(item.parts), item.channel, ref);
      } break;
      case OutboundItem::Kind::OldestPossibleForward: {
        auto& info = proxy.getForwardChannelInfo(item.channel);
        info.policy->forward(outbound.parts(item.parts), item.channel, ref);
      } break;
      case OutboundItem::Kind::EndOfStream: {
        // Not through a policy, so it needs to be told about in-process edges itself.
        auto& name = ref.get<DeviceSpec const>().outputChannels[item.channel.value].name;
        if (!sendInProcess(ref, name, outbound.parts(item.parts))) {
          ref.get<RawDeviceService>().device()->Send(outbound.parts(item.parts), name, 0);
        }
      } break;
    }
    outbound.release(item.parts);
  }
}

namespace
{
/// The device's own services, whichever data processor or stream the caller is.
ServiceRegistryRef deviceOf(ServiceRegistryRef ref)
{
  auto* deviceRef = ServiceRegistryRef::globalDeviceRef();
  return deviceRef != nullptr ? *deviceRef : ref;
}
} // namespace

InProcessEdge::~InProcessEdge()
{
  for (auto* parts : parked) {
    delete parts;
  }
  fair::mq::Parts* handed = nullptr;
  while (inbox != nullptr && x9_read_from_inbox(inbox, sizeof(handed), &handed)) {
    delete handed;
  }
  if (inbox != nullptr) {
    x9_free_inbox(inbox);
  }
}

void DataProcessingHelpers::initInProcessEdges(ServiceRegistryRef ref)
{
  auto& edges = ref.get<DeviceContext>().inProcessEdges;
  auto& state = ref.get<DeviceState>();
  auto& spec = ref.get<DeviceSpec const>();
  edges.clear();
  // DeviceSpecHelpers::muxDevices renames the receiving end of such an edge.
  for (auto& output : spec.outputChannels) {
    auto input = std::ranges::find_if(spec.inputChannels, [name = output.name + "_in"](InputChannelSpec const& c) { return c.name == name; });
    if (input == spec.inputChannels.end()) {
      continue;
    }
    auto edge = std::make_unique<InProcessEdge>();
    edge->channel = output.name;
    edge->input = input - spec.inputChannels.begin();
    for (short dp = 0; dp <= (short)spec.processors.size(); ++dp) {
      auto& sender = ref.forDataProcessor(dp).get<DeviceSpec const>();
      bool sends = std::ranges::any_of(sender.outputs, [&output](OutputRoute const& r) { return r.channel == output.name; }) ||
                   std::ranges::any_of(sender.forwards, [&output](ForwardRoute const& r) { return r.channel == output.name; });
      edge->senders |= (uint64_t)sends << dp;
    }
    // As much as the two ends of the channel would buffer, rounded up to the
    // power of two x9 wants. Beyond that the sender parks and stops being run.
    auto size = std::bit_ceil(std::max<size_t>(output.sendBufferSize + input->recvBufferSize, 2));
    edge->inbox = x9_create_inbox(size, output.name.c_str(), sizeof(fair::mq::Parts*));
    if (edge->inbox == nullptr || !x9_inbox_is_valid(edge->inbox)) {
      throw runtime_error_f("Cannot create an inbox of %zu for %s.", size, output.name.c_str());
    }
    state.inputChannelInfos[edge->input].inProcessEdge = edges.size();
    edges.push_back(std::move(edge));
  }
}

void DataProcessingHelpers::clearInProcessEdges(ServiceRegistryRef ref)
{
  for (auto& edge : ref.get<DeviceContext>().inProcessEdges) {
    std::scoped_lock lock(edge->mutex);
    for (auto* parts : edge->parked) {
      delete parts;
    }
    edge->parked.clear();
    fair::mq::Parts* handed = nullptr;
    while (x9_read_from_inbox(edge->inbox, sizeof(handed), &handed)) {
      delete handed;
    }
  }
}

bool DataProcessingHelpers::sendInProcess(ServiceRegistryRef ref, std::string_view channel, fair::mq::Parts& parts)
{
  auto device = deviceOf(ref);
  auto& edges = device.get<DeviceContext>().inProcessEdges;
  auto it = std::ranges::find_if(edges, [channel](auto const& edge) { return edge->channel == channel; });
  if (it == edges.end()) {
    return false;
  }
  auto& edge = **it;
  // The messages stay where they are, only who owns them changes.
  auto* handed = new fair::mq::Parts(std::move(parts));
  {
    std::scoped_lock lock(edge.mutex);
    // Never past what is parked, which would overtake it.
    if (!edge.parked.empty() || !x9_write_to_inbox(edge.inbox, sizeof(handed), &handed)) {
      if (edge.parked.empty()) {
        O2_SIGNPOST_ID_FROM_POINTER(eid, forwarding, &edge);
        O2_SIGNPOST_EVENT_EMIT(forwarding, eid, "sendInProcess", "Inbox of %{public}s full: parking.", edge.channel.c_str());
      }
      edge.parked.push_back(handed);
      return true;
    }
  }
  if (auto* awake = device.get<DeviceState>().awakeMainThread) {
    uv_async_send(awake);
  }
  return true;
}

bool DataProcessingHelpers::receiveInProcess(ServiceRegistryRef ref, InputChannelInfo& info)
{
  auto& edge = *ref.get<DeviceContext>().inProcessEdges[info.inProcessEdge];
  // One message per pass and capped, like a receive from a channel, so that a
  // receiver which does not keep up leaves the rest in the inbox and its
  // senders park, and that its relayer gets timeslices one at a time as it
  // would from a socket.
  if (info.parts.Size() >= 64) {
    return false;
  }
  {
    std::scoped_lock lock(edge.mutex);
    while (!edge.parked.empty() && x9_write_to_inbox(edge.inbox, sizeof(fair::mq::Parts*), &edge.parked.front())) {
      edge.parked.pop_front();
    }
  }
  fair::mq::Parts* handed = nullptr;
  if (!x9_read_from_inbox(edge.inbox, sizeof(handed), &handed)) {
    return false;
  }
  for (auto& part : *handed) {
    info.parts.fParts.emplace_back(std::move(part));
  }
  delete handed;
  ref.get<DataProcessingStats>().updateStats({static_cast<short>(ProcessingStatsId::INPROCESS_MESSAGES), DataProcessingStats::Op::Add, 1});
  return true;
}

bool DataProcessingHelpers::inProcessBlocked(ServiceRegistryRef ref, short dataProcessorId)
{
  for (auto& edge : ref.get<DeviceContext>().inProcessEdges) {
    if ((edge->senders >> dataProcessorId) & 1) {
      std::scoped_lock lock(edge->mutex);
      if (!edge->parked.empty()) {
        return true;
      }
    }
  }
  return false;
}

void doSendOldestPossibleTimeframe(ServiceRegistryRef ref, fair::mq::TransportFactory* transport, ChannelIndex index, OutboundItem::Kind kind, size_t timeslice)
{
  fair::mq::Parts parts;
  fair::mq::MessagePtr payload(transport->CreateMessage());
  o2::framework::DomainInfoHeader dih;
  dih.oldestPossibleTimeslice = timeslice;
  fair::mq::ChannelResource resource{transport};
  auto header = o2::pmr::getMessage(o2::header::Stack{&resource, dih});
  // sigh... See if we can avoid having it const by not
  // exposing it to the user in the first place.
  parts.AddPart(std::move(header));
  parts.AddPart(std::move(payload));

  // Queued rather than sent, so it cannot overtake the data it describes: what
  // went out before it stays before it.
  DataProcessingHelpers::queueOutbound(ref, parts, {.kind = kind, .channel = index, .oldestPossibleTimeslice = timeslice});
  // Drained here rather than left for the loop: this is called from a dozen
  // places, several of them on paths which end the run, and one which forgot to
  // drain would hold back a timeslice announcement with nothing to force it out.
  DataProcessingHelpers::drainOutbound(ref);
}

bool DataProcessingHelpers::sendOldestPossibleTimeframe(ServiceRegistryRef const& ref, ForwardChannelInfo const& info, ForwardChannelState& state, size_t timeslice)
{
  if (ref.get<DecongestionService>().suppressDomainInfo) {
    return false;
  }
  // Checked and set under the lock which orders the queue: the loop and a pool
  // thread can both get here, and must neither both send nor send out of order.
  std::scoped_lock lock(outboundMutex);
  if (state.oldestForChannel.value >= timeslice) {
    return false;
  }
  doSendOldestPossibleTimeframe(ref, info.channel.Transport(), info.index, OutboundItem::Kind::OldestPossibleForward, timeslice);
  state.oldestForChannel = {timeslice};
  return true;
}

bool DataProcessingHelpers::sendOldestPossibleTimeframe(ServiceRegistryRef const& ref, OutputChannelInfo const& info, OutputChannelState& state, size_t timeslice)
{
  if (ref.get<DecongestionService>().suppressDomainInfo) {
    return false;
  }
  std::scoped_lock lock(outboundMutex);
  if (state.oldestForChannel.value >= timeslice) {
    return false;
  }
  doSendOldestPossibleTimeframe(ref, info.channel.Transport(), info.index, OutboundItem::Kind::OldestPossibleOutput, timeslice);
  state.oldestForChannel = {timeslice};
  return true;
}

void DataProcessingHelpers::broadcastOldestPossibleTimeslice(ServiceRegistryRef const& ref, size_t timeslice)
{
  auto& proxy = ref.get<FairMQDeviceProxy>();
  for (int ci = 0; ci < proxy.getNumOutputChannels(); ++ci) {
    auto& info = proxy.getOutputChannelInfo({ci});
    auto& state = proxy.getOutputChannelState({ci});
    sendOldestPossibleTimeframe(ref, info, state, timeslice);
  }
}

namespace
{
void reportDroppedTimeslices(ServiceRegistryRef const& ref, int64_t timeslice)
{
  O2_SIGNPOST_ID_GENERATE(sid, device);
  if (ref.get<DeviceState>().transitionHandling != TransitionHandlingState::NoTransition && DefaultsHelpers::onlineDeploymentMode()) {
    O2_SIGNPOST_EVENT_EMIT_WARN(device, sid, "oldest_possible_timeslice", "Stop transition requested. Some Lifetime::Timeframe data got dropped starting at %" PRIi64, timeslice);
  } else {
    O2_SIGNPOST_EVENT_EMIT_CRITICAL(device, sid, "oldest_possible_timeslice", "Some Lifetime::Timeframe data got dropped starting at %" PRIi64, timeslice);
  }
}
} // namespace

void DataProcessingHelpers::skipTimeslices(ServiceRegistryRef const& ref, int64_t from, int64_t to)
{
  // Behind time pipelined sources (DeviceSpec::upstreamSourceLanes) the timeslices of a lane which ended are
  // skipped too, without any loss: report a gap only once a later timeslice of the same lane is consumed.
  auto& gaps = ref.get<DecongestionService>().pendingGaps;
  auto lanes = (int64_t)gaps.size();
  if (lanes <= 1) {
    reportDroppedTimeslices(ref, from);
    return;
  }
  O2_SIGNPOST_ID_GENERATE(sid, device);
  O2_SIGNPOST_EVENT_EMIT(device, sid, "oldest_possible_timeslice", "Skipping timeslices from %" PRIi64 " to %" PRIi64 ", dropped if their lane goes on", from, to);
  for (auto t = from; t < std::min(to, from + lanes); t++) {
    gaps[t % lanes] = gaps[t % lanes] < 0 ? t : gaps[t % lanes];
  }
}

void DataProcessingHelpers::consumeTimeslice(ServiceRegistryRef const& ref, int64_t timeslice)
{
  auto& gaps = ref.get<DecongestionService>().pendingGaps;
  if (gaps.size() > 1 && gaps[timeslice % gaps.size()] >= 0) {
    reportDroppedTimeslices(ref, std::exchange(gaps[timeslice % gaps.size()], -1));
  }
}

void DataProcessingHelpers::switchState(ServiceRegistryRef const& ref, StreamingState newState)
{
  auto& state = ref.get<DeviceState>();
  auto& context = ref.get<DataProcessorContext>();
  O2_SIGNPOST_ID_FROM_POINTER(dpid, device, &context);
  O2_SIGNPOST_END(device, dpid, "state", "End of processing state %d", (int)state.streaming);
  O2_SIGNPOST_START(device, dpid, "state", "Starting processing state %d", (int)newState);
  state.streaming = newState;
  ref.get<ControlService>().notifyStreamingState(state.streaming);
};

bool hasOnlyTimers(DeviceSpec const& spec)
{
  return std::all_of(spec.inputs.cbegin(), spec.inputs.cend(), [](InputRoute const& route) -> bool { return route.matcher.lifetime == Lifetime::Timer; });
}

bool DataProcessingHelpers::hasOnlyGenerated(DeviceSpec const& spec)
{
  return (spec.inputChannels.size() == 1) && (spec.inputs[0].matcher.lifetime == Lifetime::Timer || spec.inputs[0].matcher.lifetime == Lifetime::Enumeration);
}

void on_data_processing_expired(uv_timer_t* handle)
{
  auto* ref = (ServiceRegistryRef*)handle->data;
  auto& state = ref->get<DeviceState>();
  auto& spec = ref->get<DeviceSpec const>();
  state.loopReason |= DeviceState::TIMER_EXPIRED;

  // Check if this is a source device
  O2_SIGNPOST_ID_FROM_POINTER(cid, calibration, handle);

  if (DataProcessingHelpers::hasOnlyGenerated(spec)) {
    O2_SIGNPOST_EVENT_EMIT_INFO(calibration, cid, "callback", "Grace period for data processing expired. Switching to EndOfStreaming.");
    DataProcessingHelpers::switchState(*ref, StreamingState::EndOfStreaming);
  } else {
    O2_SIGNPOST_EVENT_EMIT_INFO(calibration, cid, "callback", "Grace period for data processing expired. Only calibrations from this point onwards.");
    state.allowedProcessing = DeviceState::CalibrationOnly;
  }
}

void on_transition_requested_expired(uv_timer_t* handle)
{
  auto* ref = (ServiceRegistryRef*)handle->data;
  auto& state = ref->get<DeviceState>();
  state.loopReason |= DeviceState::TIMER_EXPIRED;
  // Check if this is a source device
  O2_SIGNPOST_ID_FROM_POINTER(cid, calibration, handle);
  auto& spec = ref->get<DeviceSpec const>();
  std::string messageOnExpire = DataProcessingHelpers::hasOnlyGenerated(spec) ? "DPL exit transition grace period for source expired. Exiting." : fmt::format("DPL exit transition grace period for {} expired. Exiting.", state.allowedProcessing == DeviceState::CalibrationOnly ? "calibration" : "data & calibration").c_str();
  if (!ref->get<RawDeviceService>().device()->GetConfig()->GetValue<bool>("error-on-exit-transition-timeout")) {
    O2_SIGNPOST_EVENT_EMIT_WARN(calibration, cid, "callback", "%{public}s", messageOnExpire.c_str());
  } else {
    O2_SIGNPOST_EVENT_EMIT_ERROR(calibration, cid, "callback", "%{public}s", messageOnExpire.c_str());
  }
  state.transitionHandling = TransitionHandlingState::Expired;
}

TransitionHandlingState DataProcessingHelpers::updateStateTransition(ServiceRegistryRef const& ref, ProcessingPolicies const& policies)
{
  auto& state = ref.get<DeviceState>();
  auto& deviceProxy = ref.get<FairMQDeviceProxy>();
  if (state.transitionHandling != TransitionHandlingState::NoTransition || deviceProxy.newStateRequested() == false) {
    return state.transitionHandling;
  }
  O2_SIGNPOST_ID_FROM_POINTER(lid, device, state.loop);
  O2_SIGNPOST_ID_FROM_POINTER(cid, calibration, state.loop);
  auto& deviceContext = ref.get<DeviceContext>();
  // Check if we only have timers
  auto& spec = ref.get<DeviceSpec const>();
  if (hasOnlyTimers(spec)) {
    DataProcessingHelpers::switchState(ref, StreamingState::EndOfStreaming);
  }

  // We do not do anything in particular if the data processing timeout would go past the exitTransitionTimeout
  if (deviceContext.dataProcessingTimeout > 0 && deviceContext.dataProcessingTimeout < deviceContext.exitTransitionTimeout) {
    uv_update_time(state.loop);
    O2_SIGNPOST_EVENT_EMIT(calibration, cid, "timer_setup", "Starting %d s timer for dataProcessingTimeout.", deviceContext.dataProcessingTimeout);
    uv_timer_start(deviceContext.dataProcessingGracePeriodTimer, on_data_processing_expired, deviceContext.dataProcessingTimeout * 1000, 0);
  }
  if (deviceContext.exitTransitionTimeout != 0 && state.streaming != StreamingState::Idle) {
    for (size_t dp = 0; dp <= ref.forDataProcessor(0).get<DeviceSpec const>().processors.size(); ++dp) {
      auto dpRef = ref.forDataProcessor(dp);
      dpRef.get<CallbackService>().call<CallbackService::Id::ExitRequested>(ServiceRegistryRef{dpRef});
    }
    uv_update_time(state.loop);
    O2_SIGNPOST_EVENT_EMIT(calibration, cid, "timer_setup", "Starting %d s timer for exitTransitionTimeout.",
                           deviceContext.exitTransitionTimeout);
    uv_timer_start(deviceContext.gracePeriodTimer, on_transition_requested_expired, deviceContext.exitTransitionTimeout * 1000, 0);
    bool onlyGenerated = DataProcessingHelpers::hasOnlyGenerated(spec);
    int timeout = onlyGenerated ? deviceContext.dataProcessingTimeout : deviceContext.exitTransitionTimeout;
    if (policies.termination == TerminationPolicy::QUIT && DefaultsHelpers::onlineDeploymentMode() == false) {
      O2_SIGNPOST_EVENT_EMIT_INFO(device, lid, "run_loop", "New state requested. Waiting for %d seconds before quitting.", timeout);
    } else {
      O2_SIGNPOST_EVENT_EMIT_INFO(device, lid, "run_loop",
                                  "New state requested. Waiting for %d seconds before %{public}s",
                                  timeout,
                                  onlyGenerated ? "dropping remaining input and switching to READY state." : "switching to READY state.");
    }
    return TransitionHandlingState::Requested;
  } else {
    if (deviceContext.exitTransitionTimeout == 0 && policies.termination == TerminationPolicy::QUIT) {
      O2_SIGNPOST_EVENT_EMIT_INFO(device, lid, "run_loop", "New state requested. No timeout set, quitting immediately as per --completion-policy");
    } else if (deviceContext.exitTransitionTimeout == 0 && policies.termination != TerminationPolicy::QUIT) {
      O2_SIGNPOST_EVENT_EMIT_INFO(device, lid, "run_loop", "New state requested. No timeout set, switching to READY state immediately");
    } else if (policies.termination == TerminationPolicy::QUIT) {
      O2_SIGNPOST_EVENT_EMIT_INFO(device, lid, "run_loop", "New state pending and we are already idle, quitting immediately as per --completion-policy");
    } else {
      O2_SIGNPOST_EVENT_EMIT_INFO(device, lid, "run_loop", "New state pending and we are already idle, switching to READY immediately.");
    }
    return TransitionHandlingState::Expired;
  }
}

void DataProcessingHelpers::routeForwardedMessages(FairMQDeviceProxy& proxy, std::span<fair::mq::MessagePtr> messages, std::vector<fair::mq::Parts>& forwardedParts,
                                                   const bool copyByDefault, bool consume)
{
  O2_SIGNPOST_ID_GENERATE(sid, forwarding);
  std::vector<ChannelIndex> forwardingChoices{};
  size_t pi = 0;
  while (pi < messages.size()) {
    auto& header = messages[pi];

    // If is now possible that the record is not complete when
    // we forward it, because of a custom completion policy.
    // this means that we need to skip the empty entries in the
    // record for being forwarded.
    if (header->GetData() == nullptr) {
      pi += 2;
      continue;
    }
    auto dih = o2::header::get<DomainInfoHeader*>(header->GetData());
    if (dih) {
      pi += 2;
      continue;
    }
    auto sih = o2::header::get<SourceInfoHeader*>(header->GetData());
    if (sih) {
      pi += 2;
      continue;
    }

    auto dph = o2::header::get<DataProcessingHeader*>(header->GetData());
    auto dh = o2::header::get<o2::header::DataHeader*>(header->GetData());

    if (dph == nullptr || dh == nullptr) {
      // Complain only if this is not an out-of-band message
      LOGP(error, "Data is missing {}{}{}",
           dph ? "DataProcessingHeader" : "", dph || dh ? "and" : "", dh ? "DataHeader" : "");
      pi += 2;
      continue;
    }

    // Calculate the number of messages which should be handled together
    // all in one go.
    size_t numberOfMessages = 0;
    if (dh->splitPayloadParts > 0 && dh->splitPayloadParts == dh->splitPayloadIndex) {
      // Sequence of (header, payload[0], ... , payload[splitPayloadParts - 1]) pairs belonging together.
      numberOfMessages = size_t{dh->splitPayloadParts} + 1; // one is for the header
    } else {
      // Sequence of splitPayloadParts (header, payload) pairs belonging together.
      // In case splitPayloadParts = 0, we consider this as a single message pair
      numberOfMessages = (dh->splitPayloadParts > 0 ? dh->splitPayloadParts : 1) * size_t{2};
    }
    if (numberOfMessages > messages.size() - pi) {
      LOGP(error, "DataHeader::splitPayloadParts {} does not fit in the {} messages left", dh->splitPayloadParts, messages.size() - pi);
      break;
    }
    // At least one payload.
    auto& payload = messages[pi + 1];

    if (payload.get() == nullptr && consume == true) {
      // If the payload is not there, it means we already
      // processed it with ConsumeExisiting. Therefore we
      // need to do something only if this is the last consume.
      header.reset(nullptr);
      pi += numberOfMessages;
      continue;
    }

    // We need to find the forward route only for the first
    // part of a split payload. All the others will use the same.
    // Therefore, we reset and recompute the forwarding choice:
    //
    // - If this is the first payload of a [header0][payload0][header0][payload1]... sequence,
    //   which is actually always created and handled together. Notice that in this
    //   case we have splitPayloadParts == splitPayloadIndex
    // - If this is the first payload of a [header0][payload0][header1][payload1]... sequence
    //   belonging to the same multipart message (and therefore we are guaranteed that they
    //   need to be routed together).
    // - If the message is not a multipart (splitPayloadParts 0) or has only one part
    // - If it's a message of the kind [header0][payload1][payload2][payload3]... and therefore
    //   we will already use the same choice in the for loop below.
    //

    forwardingChoices.clear();
    proxy.getMatchingForwardChannelIndexes(forwardingChoices, *dh, dph->startTime);

    if (forwardingChoices.empty()) {
      // Nothing to forward go to the next messageset
      pi += numberOfMessages;
      continue;
    }

    // In case of more than one forward route, we need to copy the message.
    // This will eventually use the same memory if running with the same backend.
    if (copyByDefault || forwardingChoices.size() > 1) {
      for (auto& choice : forwardingChoices) {
        O2_SIGNPOST_EVENT_EMIT(forwarding, sid, "forwardInputs", "Forwarding a copy of %{public}s to route %d.",
                               fmt::format("{}/{}/{}@timeslice:{} tfCounter:{}", dh->dataOrigin, dh->dataDescription, dh->subSpecification, dph->startTime, dh->tfCounter).c_str(), choice.value);

        for (size_t ppi = pi; ppi < pi + numberOfMessages; ++ppi) {
          auto&& newMsg = header->GetTransport()->CreateMessage();
          newMsg->Copy(*messages[ppi]);
          forwardedParts[choice.value].AddPart(std::move(newMsg));
        }
      }
    } else {
      O2_SIGNPOST_EVENT_EMIT(forwarding, sid, "forwardInputs", "Forwarding %{public}s to route %d.",
                             fmt::format("{}/{}/{}@timeslice:{} tfCounter:{}", dh->dataOrigin, dh->dataDescription, dh->subSpecification, dph->startTime, dh->tfCounter).c_str(), forwardingChoices.back().value);
      for (size_t ppi = pi; ppi < pi + numberOfMessages; ++ppi) {
        forwardedParts[forwardingChoices.back().value].AddPart(std::move(messages[ppi]));
      }
    }
    pi += numberOfMessages;
  }
}

void DataProcessingHelpers::cleanForwardedMessages(std::span<fair::mq::MessagePtr> messages, bool consume)
{
  size_t pi = 0;
  while (pi < messages.size()) {
    auto& header = messages[pi];

    // If is now possible that the record is not complete when
    // we forward it, because of a custom completion policy.
    // this means that we need to skip the empty entries in the
    // record for being forwarded.
    if (header->GetData() == nullptr ||
        o2::header::get<DomainInfoHeader*>(header->GetData()) ||
        o2::header::get<SourceInfoHeader*>(header->GetData())) {
      pi += 2;
      continue;
    }

    auto dph = o2::header::get<DataProcessingHeader*>(header->GetData());
    auto dh = o2::header::get<o2::header::DataHeader*>(header->GetData());

    if (dph == nullptr || dh == nullptr) {
      // Complain only if this is not an out-of-band message
      LOGP(error, "Data is missing {}{}{}",
           dph ? "DataProcessingHeader" : "", dph || dh ? "and" : "", dh ? "DataHeader" : "");
      pi += 2;
      continue;
    }

    // Calculate the number of messages which should be handled together
    // all in one go.
    size_t numberOfMessages = 0;
    if (dh->splitPayloadParts > 0 && dh->splitPayloadParts == dh->splitPayloadIndex) {
      // Sequence of (header, payload[0], ... , payload[splitPayloadParts - 1]) pairs belonging together.
      numberOfMessages = size_t{dh->splitPayloadParts} + 1; // one is for the header
    } else {
      // Sequence of splitPayloadParts (header, payload) pairs belonging together.
      // In case splitPayloadParts = 0, we consider this as a single message pair
      numberOfMessages = (dh->splitPayloadParts > 0 ? dh->splitPayloadParts : 1) * size_t{2};
    }
    if (numberOfMessages > messages.size() - pi) {
      LOGP(error, "DataHeader::splitPayloadParts {} does not fit in the {} messages left", dh->splitPayloadParts, messages.size() - pi);
      break;
    }
    // At least one payload.
    auto& payload = messages[pi + 1];

    if (payload.get() == nullptr && consume == true) {
      // If the payload is not there, it means we already
      // processed it with ConsumeExisiting. Therefore we
      // need to do something only if this is the last consume.
      header.reset(nullptr);
    }

    // Nothing to forward go to the next messageset
    pi += numberOfMessages;
  }
}

auto DataProcessingHelpers::routeForwardedMessageSet(FairMQDeviceProxy& proxy,
                                                     SlotArena& currentSetOfInputs,
                                                     const bool copyByDefault, bool consume) -> std::vector<fair::mq::Parts>
{
  // we collect all messages per forward in a map and send them together
  std::vector<fair::mq::Parts> forwardedParts(proxy.getNumForwardChannels());

  for (size_t ii = 0, ie = currentSetOfInputs.numInputs(); ii < ie; ++ii) {
    routeForwardedMessages(proxy, currentSetOfInputs.cell(ii), forwardedParts, copyByDefault, consume);
  }
  return forwardedParts;
};

} // namespace o2::framework

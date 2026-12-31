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
#include "DeviceSpecHelpers.h"
#include "Framework/ChannelSpecHelpers.h"
#include <wordexp.h>
#include <algorithm>
#include <boost/program_options.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <ranges>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "Framework/ChannelConfigurationPolicy.h"
#include "Framework/ChannelMatching.h"
#include "Framework/ConfigParamsHelper.h"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/DeviceControl.h"
#include "Framework/DeviceSpec.h"
#include "Framework/DeviceState.h"
#include "Framework/DriverConfig.h"
#include "Framework/Lifetime.h"
#include "Framework/LifetimeHelpers.h"
#include "Framework/ProcessingPolicies.h"
#include "Framework/OutputRoute.h"
#include "Framework/WorkflowSpec.h"
#include "Framework/ComputingResource.h"
#include "Framework/Signpost.h"
#include "Framework/RuntimeError.h"
#include "Framework/RawDeviceService.h"
#include "ProcessingPoliciesHelpers.h"

#include "WorkflowHelpers.h"

#include <uv.h>
#include <iostream>
#include <fmt/format.h>

#include <sys/time.h>
#include <sys/resource.h>
#include <csignal>
#include <fairmq/Device.h>

#include <regex>

O2_DECLARE_DYNAMIC_LOG(device_spec_helpers);

namespace bpo = boost::program_options;

using namespace o2::framework;

namespace o2::framework
{

namespace detail
{
void timer_callback(uv_timer_t* handle)
{
  // We simply wake up the event loop. Nothing to be done here.
  auto* state = (DeviceState*)handle->data;
  state->loopReason |= DeviceState::TIMER_EXPIRED;
  state->loopReason |= DeviceState::DATA_INCOMING;
  if (std::find(state->firedTimers.begin(), state->firedTimers.end(), handle) == state->firedTimers.end()) {
    state->firedTimers.push_back(handle);
  }
}

// Consumes the fire: it stays recorded until the expiration handler of this
// timer sees it, whichever iteration of the loop runs the housekeeping.
auto timer_fired(uv_timer_t* timer)
{
  return [timer]() -> bool {
    auto* state = (DeviceState*)timer->data;
    return std::erase(state->firedTimers, timer) != 0;
  };
}

auto timer_set_period(uv_timer_t* timer)
{
  return [timer](uint64_t timeout_ms, uint64_t repeat_ms) -> void {
    uv_timer_start(timer, detail::timer_callback, timeout_ms, repeat_ms);
  };
}

void signal_callback(uv_signal_t* handle, int)
{
  // We simply wake up the event loop. Nothing to be done here.
  auto* state = (DeviceState*)handle->data;
  if (!state) {
    return;
  }
  state->loopReason |= DeviceState::SIGNAL_ARRIVED;
  state->loopReason |= DeviceState::DATA_INCOMING;
}
} // namespace detail

struct ExpirationHandlerHelpers {
  static RouteConfigurator::CreationConfigurator dataDrivenConfigurator()
  {
    return [](DeviceState&, ServiceRegistryRef, ConfigParamRegistry const&) { return LifetimeHelpers::dataDrivenCreation(); };
  }

  static RouteConfigurator::CreationConfigurator timeDrivenConfigurator(InputSpec const& matcher)
  {
    return [matcher](DeviceState& state, ServiceRegistryRef, ConfigParamRegistry const& options) {
      // A vector of all the available timer periods
      std::vector<std::chrono::microseconds> periods;
      // How long a ginven period should be active
      std::vector<std::chrono::seconds> durations;
      auto prefix = std::string{"period-"};
      for (auto& meta : matcher.metadata) {
        if (strncmp(meta.name.c_str(), prefix.c_str(), prefix.size()) == 0) {
          // Parse the number after the prefix and consider it the duration
          std::string_view duration(meta.name.c_str() + prefix.size(), meta.name.size() - prefix.size());
          durations.emplace_back(std::chrono::seconds(std::stoi(std::string(duration))));
          periods.emplace_back(std::chrono::microseconds(meta.defaultValue.get<uint64_t>() / 1000));
        }
      }
      if (periods.empty()) {
        std::string defaultRateName = std::string{"period-"} + matcher.binding;
        auto defaultRate = std::chrono::milliseconds(options.get<int>(defaultRateName.c_str()));
        O2_SIGNPOST_ID_GENERATE(tid, device_spec_helpers);
        O2_SIGNPOST_EVENT_EMIT(device_spec_helpers, tid, "timeDrivenCreation", "Using default rate of %" PRIi64 " ms as specified by option period-%{public}s", defaultRate.count(),
                               matcher.binding.c_str());
        periods.emplace_back(defaultRate.count());
        durations.emplace_back(std::chrono::seconds((std::size_t)-1));
      } else {
        // If we have multiple periods, the last one gets the remaining interval
        durations.back() = std::chrono::seconds((std::size_t)-1);
      }
      // We create a timer to wake us up. Notice the actual
      // timeslot creation and record expiration still happens
      // in a synchronous way.
      auto* timer = (uv_timer_t*)(malloc(sizeof(uv_timer_t)));
      timer->data = &state;
      uv_timer_init(state.loop, timer);
      uv_timer_start(timer, detail::timer_callback, periods.front().count(), periods.front().count());
      state.activeTimers.push_back(timer);

      return LifetimeHelpers::timeDrivenCreation(periods, durations, detail::timer_fired(timer), detail::timer_set_period(timer));
    };
  }

  static RouteConfigurator::CreationConfigurator loopEventDrivenConfigurator(InputSpec const& matcher)
  {
    return [matcher](DeviceState& state, ServiceRegistryRef, ConfigParamRegistry const&) {
      return LifetimeHelpers::uvDrivenCreation(DeviceState::LoopReason::OOB_ACTIVITY, state);
    };
  }

  static RouteConfigurator::CreationConfigurator signalDrivenConfigurator(InputSpec const& matcher, size_t inputTimeslice, size_t maxInputTimeslices)
  {
    return [matcher, inputTimeslice, maxInputTimeslices](DeviceState& state, ServiceRegistryRef, ConfigParamRegistry const& options) {
      std::string startName = std::string{"start-value-"} + matcher.binding;
      std::string endName = std::string{"end-value-"} + matcher.binding;
      std::string stepName = std::string{"step-value-"} + matcher.binding;
      auto start = options.get<int64_t>(startName.c_str());
      auto stop = options.get<int64_t>(endName.c_str());
      auto step = options.get<int64_t>(stepName.c_str());
      // We create a timer to wake us up. Notice the actual
      // timeslot creation and record expiration still happens
      // in a synchronous way.
      auto* sh = (uv_signal_t*)(malloc(sizeof(uv_signal_t)));
      uv_signal_init(state.loop, sh);
      sh->data = &state;
      uv_signal_start(sh, detail::signal_callback, SIGUSR1);
      state.activeSignals.push_back(sh);

      return LifetimeHelpers::enumDrivenCreation(start, stop, step, inputTimeslice, maxInputTimeslices, 1);
    };
  }

  static RouteConfigurator::CreationConfigurator oobDrivenConfigurator()
  {
    return [](DeviceState& state, ServiceRegistryRef, ConfigParamRegistry const&) {
      return LifetimeHelpers::uvDrivenCreation(DeviceState::LoopReason::OOB_ACTIVITY, state);
    };
  }

  static RouteConfigurator::CreationConfigurator enumDrivenConfigurator(InputSpec const& matcher, size_t inputTimeslice, size_t maxInputTimeslices)
  {
    return [matcher, inputTimeslice, maxInputTimeslices](DeviceState&, ServiceRegistryRef, ConfigParamRegistry const& options) {
      std::string startName = std::string{"start-value-"} + matcher.binding;
      std::string endName = std::string{"end-value-"} + matcher.binding;
      std::string stepName = std::string{"step-value-"} + matcher.binding;
      int64_t defaultStart = 0;
      int64_t defaultStop = std::numeric_limits<int64_t>::max();
      int64_t defaultStep = 1;
      int defaultRepetitions = 1;
      for (auto& meta : matcher.metadata) {
        if (meta.name == "repetitions") {
          defaultRepetitions = meta.defaultValue.get<int64_t>();
        } else if (meta.name == "start-value") {
          defaultStart = meta.defaultValue.get<int64_t>();
        } else if (meta.name == "end-value") {
          defaultStop = meta.defaultValue.get<int64_t>();
        } else if (meta.name == "step-value") {
          defaultStep = meta.defaultValue.get<int64_t>();
        }
      }
      auto start = options.hasOption(startName.c_str()) ? options.get<int64_t>(startName.c_str()) : defaultStart;
      auto stop = options.hasOption(endName.c_str()) ? options.get<int64_t>(endName.c_str()) : defaultStop;
      auto step = options.hasOption(stepName.c_str()) ? options.get<int64_t>(stepName.c_str()) : defaultStep;
      auto repetitions = defaultRepetitions;
      return LifetimeHelpers::enumDrivenCreation(start, stop, step, inputTimeslice, maxInputTimeslices, repetitions);
    };
  }

  static RouteConfigurator::DanglingConfigurator danglingTimeframeConfigurator()
  {
    return [](DeviceState&, ConfigParamRegistry const&) { return LifetimeHelpers::expireNever(); };
  }

  static RouteConfigurator::ExpirationConfigurator expiringTimeframeConfigurator()
  {
    return [](DeviceState&, ConfigParamRegistry const&) { return LifetimeHelpers::doNothing(); };
  }

  static RouteConfigurator::DanglingConfigurator danglingConditionConfigurator()
  {
    return [](DeviceState&, ConfigParamRegistry const& options) {
      auto serverUrl = options.get<std::string>("condition-backend");
      return LifetimeHelpers::expectCTP(serverUrl, true);
    };
  }

  static RouteConfigurator::ExpirationConfigurator expiringConditionConfigurator(InputSpec const& spec, std::string const& sourceChannel)
  {
    return [spec, sourceChannel](DeviceState&, ConfigParamRegistry const& options) {
      auto serverUrl = options.get<std::string>("condition-backend");
      auto forceTimestamp = options.get<std::string>("condition-timestamp");
      return LifetimeHelpers::fetchFromCCDBCache(spec, serverUrl, forceTimestamp, sourceChannel);
    };
  }

  static RouteConfigurator::CreationConfigurator fairmqDrivenConfiguration(InputSpec const& spec, int inputTimeslice, int maxInputTimeslices)
  {
    return [spec, inputTimeslice, maxInputTimeslices](DeviceState& state, ServiceRegistryRef services, ConfigParamRegistry const&) {
      // std::string channelNameOption = std::string{"out-of-band-channel-name-"} + spec.binding;
      // auto channelName = options.get<std::string>(channelNameOption.c_str());
      std::string channelName = "upstream";
      for (auto& meta : spec.metadata) {
        if (meta.name != "channel-name") {
          continue;
        }
        channelName = meta.defaultValue.get<std::string>();
      }

      auto device = services.get<RawDeviceService>().device();
      auto& channel = device->GetChannels()[channelName];

      // We assume there is always a ZeroMQ socket behind.
      int zmq_fd = 0;
      size_t zmq_fd_len = sizeof(zmq_fd);
      auto* poller = (uv_poll_t*)malloc(sizeof(uv_poll_t));
      channel[0].GetSocket().GetOption("fd", &zmq_fd, &zmq_fd_len);
      if (zmq_fd == 0) {
        throw runtime_error_f("Cannot get file descriptor for channel %s", channelName.c_str());
      }
      LOG(debug) << "Polling socket for " << channel[0].GetName();

      state.activeOutOfBandPollers.push_back(poller);

      // We always create entries whenever we get invoked.
      // Notice this works only if we are the only input.
      // Otherwise we should check the channel for new data,
      // before we create an entry.
      return LifetimeHelpers::enumDrivenCreation(0, -1, 1, inputTimeslice, maxInputTimeslices, 1);
    };
  }

  static RouteConfigurator::DanglingConfigurator danglingOutOfBandConfigurator()
  {
    return [](DeviceState&, ConfigParamRegistry const&) {
      return LifetimeHelpers::expireAlways();
    };
  }

  static RouteConfigurator::ExpirationConfigurator expiringOutOfBandConfigurator(InputSpec const& spec)
  {
    return [spec](DeviceState&, ConfigParamRegistry const& options) {
      std::string channelNameOption = std::string{"out-of-band-channel-name-"} + spec.binding;
      auto channelName = options.get<std::string>(channelNameOption.c_str());
      return LifetimeHelpers::fetchFromFairMQ(spec, channelName);
    };
  }

  static RouteConfigurator::DanglingConfigurator danglingQAConfigurator()
  {
    // FIXME: this should really be expireAlways. However, since we do not have
    //        a proper backend for conditions yet, I keep it behaving like it was
    //        before.
    return [](DeviceState&, ConfigParamRegistry const&) { return LifetimeHelpers::expireNever(); };
  }

  static RouteConfigurator::ExpirationConfigurator expiringQAConfigurator()
  {
    return [](DeviceState&, ConfigParamRegistry const&) { return LifetimeHelpers::fetchFromQARegistry(); };
  }

  static RouteConfigurator::DanglingConfigurator danglingTimerConfigurator(InputSpec const& matcher)
  {
    return [matcher](DeviceState&, ConfigParamRegistry const&) {
      return LifetimeHelpers::expireAlways();
    };
  }

  static RouteConfigurator::DanglingConfigurator danglingEnumerationConfigurator(InputSpec const& matcher)
  {
    return [matcher](DeviceState&, ConfigParamRegistry const&) {
      return LifetimeHelpers::expireAlways();
    };
  }

  static RouteConfigurator::ExpirationConfigurator expiringTimerConfigurator(InputSpec const& spec, std::string const& sourceChannel)
  {
    auto m = std::get_if<ConcreteDataMatcher>(&spec.matcher);
    if (m == nullptr) {
      throw runtime_error("InputSpec for Timers must be fully qualified");
    }
    // We copy the matcher to avoid lifetime issues.
    return [matcher = *m, sourceChannel](DeviceState&, ConfigParamRegistry const&) {
      // Timers do not have any orbit associated to them
      return LifetimeHelpers::enumerate(matcher, sourceChannel, 0, 0);
    };
  }

  static RouteConfigurator::ExpirationConfigurator expiringOOBConfigurator(InputSpec const& spec, std::string const& sourceChannel)
  {
    auto m = std::get_if<ConcreteDataMatcher>(&spec.matcher);
    if (m == nullptr) {
      throw runtime_error("InputSpec for OOB must be fully qualified");
    }
    // We copy the matcher to avoid lifetime issues.
    return [matcher = *m, sourceChannel](DeviceState&, ConfigParamRegistry const&) {
      // Timers do not have any orbit associated to them
      return LifetimeHelpers::enumerate(matcher, sourceChannel, 0, 0);
    };
  }

  static RouteConfigurator::ExpirationConfigurator expiringEnumerationConfigurator(InputSpec const& spec, std::string const& sourceChannel)
  {
    auto m = std::get_if<ConcreteDataMatcher>(&spec.matcher);
    if (m == nullptr) {
      throw runtime_error("InputSpec for Enumeration must be fully qualified");
    }
    // We copy the matcher to avoid lifetime issues.
    return [matcher = *m, &spec, sourceChannel](DeviceState&, ConfigParamRegistry const& config) {
      int defaultOrbitOffset = 0;
      int defaultOrbitMultiplier = 1;
      for (auto& meta : spec.metadata) {
        if (meta.name == "orbit-offset") {
          defaultOrbitOffset = meta.defaultValue.get<int64_t>();
        } else if (meta.name == "orbit-multiplier") {
          defaultOrbitMultiplier = meta.defaultValue.get<int64_t>();
        }
      }
      size_t orbitOffset = config.hasOption("orbit-offset-enumeration") ? config.get<int64_t>("orbit-offset-enumeration") : defaultOrbitOffset;
      size_t orbitMultiplier = config.hasOption("orbit-multiplier-enumeration") ? config.get<int64_t>("orbit-multiplier-enumeration") : defaultOrbitMultiplier;
      return LifetimeHelpers::enumerate(matcher, sourceChannel, orbitOffset, orbitMultiplier);
    };
  }

  static RouteConfigurator::DanglingConfigurator danglingTransientConfigurator()
  {
    // FIXME: this should really be expireAlways. However, since we do not have
    //        a proper backend for conditions yet, I keep it behaving like it was
    //        before.
    return [](DeviceState&, ConfigParamRegistry const&) { return LifetimeHelpers::expireNever(); };
  }

  static RouteConfigurator::ExpirationConfigurator expiringTransientConfigurator(InputSpec const&)
  {
    return [](DeviceState&, ConfigParamRegistry const&) { return LifetimeHelpers::fetchFromObjectRegistry(); };
  }

  /// This behaves as data. I.e. we never create it unless data arrives.
  static RouteConfigurator::CreationConfigurator createOptionalConfigurator()
  {
    return [](DeviceState&, ServiceRegistryRef, ConfigParamRegistry const&) { return LifetimeHelpers::dataDrivenCreation(); };
  }

  /// This will always exipire an optional record when no data is received.
  static RouteConfigurator::DanglingConfigurator danglingOptionalConfigurator(std::vector<InputRoute> const& routes)
  {
    return [&routes](DeviceState&, ConfigParamRegistry const&) { return LifetimeHelpers::expireIfPresent(routes, ConcreteDataMatcher{"FLP", "DISTSUBTIMEFRAME", 0}); };
  }

  /// When the record expires, simply create a dummy entry.
  static RouteConfigurator::ExpirationConfigurator expiringOptionalConfigurator(InputSpec const& spec, std::string const& sourceChannel)
  {
    try {
      ConcreteDataMatcher concrete = DataSpecUtils::asConcreteDataMatcher(spec);
      return [concrete, sourceChannel](DeviceState&, ConfigParamRegistry const&) {
        return LifetimeHelpers::dummy(concrete, sourceChannel);
      };
    } catch (...) {
      ConcreteDataTypeMatcher dataType = DataSpecUtils::asConcreteDataTypeMatcher(spec);
      ConcreteDataMatcher concrete{dataType.origin, dataType.description, 0xdeadbeef};
      return [concrete, sourceChannel](DeviceState&, ConfigParamRegistry const&) {
        return LifetimeHelpers::dummy(concrete, sourceChannel);
      };
      // We copy the matcher to avoid lifetime issues.
    }
  }
};

/// This creates a string to configure channels of a fair::mq::Device
/// FIXME: support shared memory
std::string DeviceSpecHelpers::inputChannel2String(const InputChannelSpec& channel)
{
  return fmt::format("{}type={},method={},address={},rateLogging={},rcvBufSize={},sndBufSize={}",
                     channel.name.empty() ? "" : "name=" + channel.name + ",",
                     ChannelSpecHelpers::typeAsString(channel.type),
                     ChannelSpecHelpers::methodAsString(channel.method),
                     ChannelSpecHelpers::channelUrl(channel),
                     channel.rateLogging,
                     channel.recvBufferSize,
                     channel.sendBufferSize);
}

std::string DeviceSpecHelpers::outputChannel2String(const OutputChannelSpec& channel)
{
  return fmt::format("{}type={},method={},address={},rateLogging={},rcvBufSize={},sndBufSize={}",
                     channel.name.empty() ? "" : "name=" + channel.name + ",",
                     ChannelSpecHelpers::typeAsString(channel.type),
                     ChannelSpecHelpers::methodAsString(channel.method),
                     ChannelSpecHelpers::channelUrl(channel),
                     channel.rateLogging,
                     channel.recvBufferSize,
                     channel.sendBufferSize);
}

void DeviceSpecHelpers::validate(std::vector<DataProcessorSpec> const& workflow)
{
  // Iterate on all the DataProcessorSpecs in the altered_workflow
  // and check for duplicates outputs among those who have lifetime == Timeframe
  // Do so by:
  //
  // * Get the list of all Lifetime::Timeframe outputs for the workflow.
  //   Only those who are concrete matchers are considered for now, because
  //   it becomes to complicate to check for the wildcard case.
  // * Sort the associated matchers by origin, description, subSpec
  // * Check that the next element is not the same
  std::vector<std::pair<int, std::string>> timeframeOutputs;
  for (size_t i = 0; i < workflow.size(); ++i) {
    auto& spec = workflow[i];
    // We do not want to check for pipelining
    if (spec.inputTimeSliceId != 0) {
      continue;
    }
    for (auto& output : spec.outputs) {
      if (output.lifetime != Lifetime::Timeframe) {
        continue;
      }
      std::optional<ConcreteDataMatcher> matcher = DataSpecUtils::asOptionalConcreteDataMatcher(output);
      if (!matcher) {
        continue;
      }
      timeframeOutputs.emplace_back(i, DataSpecUtils::describe(*matcher));
    }
  }
  std::stable_sort(timeframeOutputs.begin(), timeframeOutputs.end(), [](auto const& a, auto const& b) {
    return a.second < b.second;
  });

  auto it = std::adjacent_find(timeframeOutputs.begin(), timeframeOutputs.end(), [](auto const& a, auto const& b) {
    return a.second == b.second;
  });
  if (it != timeframeOutputs.end()) {
    // Tell which are the two duplicates
    auto device1 = workflow[it->first].name;
    auto device2 = workflow[(it + 1)->first].name;
    auto output1 = it->second;
    auto output2 = (it + 1)->second;
    throw std::runtime_error(fmt::format("Found duplicate outputs {} in device {} ({}) and {} in {} ({})",
                                         output1, device1, it->first, output2, device2, (it + 1)->first));
  }
}

namespace
{
/// The data type and, for a concrete matcher, the subspec an input accepts, for
/// matchers which check nothing else but the start time (concrete and data type
/// ones), so that what they accept does not depend on the slot.
using AcceptedData = std::pair<ConcreteDataTypeMatcher, std::optional<header::DataHeader::SubSpecificationType>>;
std::optional<AcceptedData> acceptedData(InputSpec const& input)
{
  if (auto concrete = std::get_if<ConcreteDataMatcher>(&input.matcher)) {
    return AcceptedData{{concrete->origin, concrete->description}, concrete->subSpec};
  }
  auto const& matcher = std::get<data_matcher::DataDescriptorMatcher>(input.matcher);
  if (auto concrete = DataSpecUtils::optionalConcreteDataMatcherFrom(matcher); concrete && matcher == DataSpecUtils::dataDescriptorMatcherFrom(*concrete)) {
    return AcceptedData{{concrete->origin, concrete->description}, concrete->subSpec};
  }
  try {
    auto dataType = DataSpecUtils::asConcreteDataTypeMatcher(input);
    if (matcher == DataSpecUtils::dataDescriptorMatcherFrom(dataType)) {
      return AcceptedData{dataType, std::nullopt};
    }
  } catch (...) {
  }
  return std::nullopt;
}
} // namespace

std::vector<std::pair<size_t, size_t>> DeviceSpecHelpers::shadowedInputRoutes(DeviceSpec const& device)
{
  std::vector<std::optional<AcceptedData>> accepted;
  for (auto& route : device.inputs) {
    accepted.push_back(route.timeslice == 0 ? acceptedData(route.matcher) : std::nullopt);
  }
  std::vector<std::pair<size_t, size_t>> shadowed;
  for (size_t ri = 0; ri < accepted.size(); ++ri) {
    for (size_t pi = 0; accepted[ri] && pi < ri; ++pi) {
      if (accepted[pi] && accepted[pi]->first == accepted[ri]->first && (!accepted[pi]->second || accepted[pi]->second == accepted[ri]->second)) {
        shadowed.emplace_back(pi, ri);
        break;
      }
    }
  }
  return shadowed;
}

void DeviceSpecHelpers::processOutEdgeActions(ConfigContext const& configContext,
                                              std::vector<DeviceSpec>& devices,
                                              std::vector<DeviceId>& deviceIndex,
                                              std::vector<DeviceConnectionId>& connections,
                                              ResourceManager& resourceManager,
                                              const std::vector<size_t>& outEdgeIndex,
                                              const std::vector<DeviceConnectionEdge>& logicalEdges,
                                              const std::vector<EdgeAction>& actions, const WorkflowSpec& workflow,
                                              const std::vector<OutputSpec>& outputsMatchers,
                                              const std::vector<ChannelConfigurationPolicy>& channelPolicies,
                                              const std::vector<SendingPolicy>& sendingPolicies,
                                              const std::vector<ForwardingPolicy>& forwardingPolicies,
                                              std::string const& channelPrefix,
                                              ComputingOffer const& defaultOffer,
                                              OverrideServiceSpecs const& overrideServices)
{
  // The topology cannot be empty or not connected. If that is the case, than
  // something before this went wrong.
  // FIXME: is that really true???
  assert(!workflow.empty());

  // Edges are navigated in order for each device, so the device associaited to
  // an edge is always the last one created.
  auto deviceForEdge = [&actions, &workflow, &devices,
                        &logicalEdges, &resourceManager,
                        &defaultOffer, &channelPrefix, overrideServices](size_t ei, ComputingOffer& acceptedOffer) {
    auto& edge = logicalEdges[ei];
    auto& action = actions[ei];

    if (action.requiresNewDevice == false) {
      assert(devices.empty() == false);
      return devices.size() - 1;
    }
    if (acceptedOffer.hostname != "") {
      resourceManager.notifyAcceptedOffer(acceptedOffer);
    }

    auto& processor = workflow[edge.producer];

    acceptedOffer.cpu = defaultOffer.cpu;
    acceptedOffer.memory = defaultOffer.memory;
    for (auto offer : resourceManager.getAvailableOffers()) {
      if (offer.cpu < acceptedOffer.cpu) {
        continue;
      }
      if (offer.memory < acceptedOffer.memory) {
        continue;
      }
      acceptedOffer.hostname = offer.hostname;
      acceptedOffer.startPort = offer.startPort;
      acceptedOffer.rangeSize = 0;
      break;
    }

    devices.emplace_back(DeviceSpec{
      .name = processor.name,
      .id = processor.maxInputTimeslices == 1 ? processor.name : processor.name + "_t" + std::to_string(edge.producerTimeIndex),
      .channelPrefix = channelPrefix,
      .inputChannels = {},
      .options = processor.options,
      .services = ServiceSpecHelpers::filterDisabled(processor.requiredServices, overrideServices),
      .algorithm = processor.algorithm,
      .rank = processor.rank,
      .nSlots = processor.nSlots,
      .inputTimesliceId = edge.producerTimeIndex,
      .maxInputTimeslices = processor.maxInputTimeslices,
      .resource = {acceptedOffer},
      .labels = processor.labels,
      .metadata = processor.metadata});
    /// If any of the inputs or outputs are "Lifetime::OutOfBand"
    /// create the associated channels.
    //
    // for (auto& input : processor.inputs) {
    //  if (input.lifetime != Lifetime::OutOfBand) {
    //    continue;
    //  }
    //  InputChannelSpec extraInputChannelSpec{
    //    .name = "upstream",
    //    .type = ChannelType::Pair,
    //    .method = ChannelMethod::Bind,
    //    .hostname = "localhost",
    //    .port = 33000,
    //    .protocol = ChannelProtocol::IPC,
    //  };
    //  for (auto& meta : input.metadata) {
    //    if (meta.name == "name") {
    //      extraInputChannelSpec.name = meta.defaultValue.get<std::string>();
    //    }
    //    if (meta.name == "port") {
    //      extraInputChannelSpec.port = meta.defaultValue.get<int32_t>();
    //    }
    //    if (meta.name == "address") {
    //      extraInputChannelSpec.hostname = meta.defaultValue.get<std::string>();
    //    }
    //  }
    //  device.inputChannels.push_back(extraInputChannelSpec);
    //}
    for (auto& output : processor.outputs) {
      if (output.lifetime != Lifetime::OutOfBand) {
        continue;
      }
      OutputChannelSpec extraOutputChannelSpec{
        .name = "downstream",
        .type = ChannelType::Pair,
        .method = ChannelMethod::Connect,
        .hostname = "localhost",
        .port = 33000,
        .protocol = ChannelProtocol::IPC};
      for (auto& meta : output.metadata) {
        if (meta.name == "channel-name") {
          extraOutputChannelSpec.name = meta.defaultValue.get<std::string>();
        }
        if (meta.name == "port") {
          extraOutputChannelSpec.port = meta.defaultValue.get<int32_t>();
        }
        if (meta.name == "address") {
          extraOutputChannelSpec.hostname = meta.defaultValue.get<std::string>();
        }
      }
      devices.back().outputChannels.push_back(extraOutputChannelSpec);
    }
    return devices.size() - 1;
  };

  auto channelFromDeviceEdgeAndPort = [&connections, &workflow, &channelPolicies](const DeviceSpec& device,
                                                                                  ComputingResource& deviceResource,
                                                                                  ComputingOffer& acceptedOffer,
                                                                                  const DeviceConnectionEdge& edge) {
    OutputChannelSpec channel;
    auto& consumer = workflow[edge.consumer];
    std::string consumerDeviceId = consumer.name;
    if (consumer.maxInputTimeslices != 1) {
      consumerDeviceId += "_t" + std::to_string(edge.timeIndex);
    }
    channel.name = device.channelPrefix + "from_" + device.id + "_to_" + consumerDeviceId;
    channel.port = acceptedOffer.startPort + acceptedOffer.rangeSize;
    channel.hostname = acceptedOffer.hostname;
    deviceResource.usedPorts += 1;
    acceptedOffer.rangeSize += 1;

    for (auto& policy : channelPolicies) {
      if (policy.match(device.id, consumerDeviceId)) {
        policy.modifyOutput(channel);
        break;
      }
    }
    DeviceConnectionId id{edge.producer, edge.consumer, edge.timeIndex, edge.producerTimeIndex, channel.port};
    connections.push_back(id);

    auto& source = workflow[edge.producer];

    O2_SIGNPOST_ID_GENERATE(sid, device_spec_helpers);
    O2_SIGNPOST_START(device_spec_helpers, sid, "new channels", "Channel %{public}s has been created.", channel.name.c_str());
    O2_SIGNPOST_ID_GENERATE(iid, device_spec_helpers);
    O2_SIGNPOST_START(device_spec_helpers, iid, "producer outputs", "Producer %{public}s has the following outputs:", source.name.c_str());
    for (auto& output : source.outputs) {
      O2_SIGNPOST_EVENT_EMIT(device_spec_helpers, iid, "producer outputs", "%{public}s", DataSpecUtils::describe(output).c_str());
    }
    O2_SIGNPOST_END(device_spec_helpers, iid, "producer outputs", "");
    O2_SIGNPOST_START(device_spec_helpers, iid, "producer forwards", "Producer %{public}s has the following forwards:", source.name.c_str());
    for (auto& forwards : device.forwards) {
      O2_SIGNPOST_EVENT_EMIT(device_spec_helpers, iid, "producer forwards", "%{public}s", DataSpecUtils::describe(forwards.matcher).c_str());
    }
    O2_SIGNPOST_END(device_spec_helpers, iid, "producer forwards", "");
    O2_SIGNPOST_START(device_spec_helpers, iid, "consumer inputs", "Consumer %{public}s has the following inputs:", consumer.name.c_str());
    for (auto& input : consumer.inputs) {
      O2_SIGNPOST_EVENT_EMIT(device_spec_helpers, iid, "consumer inputs", "%{public}s", DataSpecUtils::describe(input).c_str());
    }
    O2_SIGNPOST_END(device_spec_helpers, iid, "consumer inputs", "");
    O2_SIGNPOST_END(device_spec_helpers, sid, "new channels", "");
    return channel;
  };

  auto isDifferentDestinationDeviceReferredBy = [&actions](size_t ei) { return actions[ei].requiresNewChannel; };

  // This creates a new channel for a given edge, if needed. Notice that we
  // navigate edges in a per device fashion (creating those if they are not
  // alredy there) and create a new channel only if it connects two new
  // devices. Whether or not this is the case was previously computed
  // in the action.requiresNewChannel field.
  auto createChannelForDeviceEdge = [&devices, &logicalEdges, &channelFromDeviceEdgeAndPort,
                                     &deviceIndex](size_t di, size_t ei, ComputingOffer& offer) {
    auto& device = devices[di];
    auto& edge = logicalEdges[ei];

    deviceIndex.emplace_back(DeviceId{edge.producer, edge.producerTimeIndex, di});

    OutputChannelSpec channel = channelFromDeviceEdgeAndPort(device, device.resource, offer, edge);

    device.outputChannels.push_back(channel);
    return device.outputChannels.size() - 1;
  };

  // Notice how we need to behave in two different ways depending
  // whether this is a real OutputRoute or if it's a forward from
  // a previous consumer device.
  // FIXME: where do I find the InputSpec for the forward?
  auto appendOutputRouteToSourceDeviceChannel = [&outputsMatchers, &workflow, &devices, &logicalEdges, &sendingPolicies, &forwardingPolicies, &configContext](
                                                  size_t ei, size_t di, size_t ci) {
    assert(ei < logicalEdges.size());
    assert(di < devices.size());
    assert(ci < devices[di].outputChannels.size());
    auto& edge = logicalEdges[ei];
    auto& device = devices[di];
    assert(edge.consumer < workflow.size());
    auto& consumer = workflow[edge.consumer];
    auto& producer = workflow[edge.producer];
    auto& channel = devices[di].outputChannels[ci];
    assert(edge.outputGlobalIndex < outputsMatchers.size());
    // Iterate over all the policies and apply the first one that matches.
    SendingPolicy const* policyPtr = nullptr;
    ForwardingPolicy const* forwardPolicyPtr = nullptr;
    for (auto& policy : sendingPolicies) {
      if (policy.matcher(producer, consumer, configContext)) {
        policyPtr = &policy;
        break;
      }
    }
    assert(forwardingPolicies.empty() == false);
    for (auto& policy : forwardingPolicies) {
      if (policy.matcher(producer, consumer, configContext)) {
        forwardPolicyPtr = &policy;
        break;
      }
    }
    assert(policyPtr != nullptr);
    assert(forwardPolicyPtr != nullptr);

    if (edge.isForward == false) {
      OutputRoute route{
        .timeslice = edge.timeIndex,
        .maxTimeslices = consumer.maxInputTimeslices,
        .matcher = outputsMatchers[edge.outputGlobalIndex],
        .channel = channel.name,
        .policy = policyPtr,
      };
      device.outputs.emplace_back(route);
    } else {
      ForwardRoute route{
        .timeslice = edge.timeIndex,
        .maxTimeslices = consumer.maxInputTimeslices,
        .matcher = workflow[edge.consumer].inputs[edge.consumerInputIndex],
        .channel = channel.name,
        .policy = forwardPolicyPtr,
      };
      // In case we have a timer, the data it creates should be
      // forwarded as a timeframe to the next device, so that
      // we have synchronization.
      if (route.matcher.lifetime == Lifetime::Timer) {
        route.matcher.lifetime = Lifetime::Timeframe;
      }
      device.forwards.emplace_back(route);
    }
  };

  auto sortDeviceIndex = [&deviceIndex]() { std::sort(deviceIndex.begin(), deviceIndex.end()); };

  auto lastChannelFor = [&devices](size_t di) {
    assert(di < devices.size());
    assert(devices[di].outputChannels.empty() == false);
    return devices[di].outputChannels.size() - 1;
  };

  //
  // OUTER LOOP
  //
  // We need to create all the channels going out of a device, and associate
  // routes to them for this reason
  // we iterate over all the edges (which are per-datatype exchanged) and
  // whenever we need to connect to a new device we create the channel. `device`
  // here refers to the source device. This loop will therefore not create the
  // devices which acts as sink, which are done in the preocessInEdgeActions
  // function.
  ComputingOffer acceptedOffer;
  for (auto edge : outEdgeIndex) {
    auto device = deviceForEdge(edge, acceptedOffer);
    size_t channel = -1;
    if (isDifferentDestinationDeviceReferredBy(edge)) {
      channel = createChannelForDeviceEdge(device, edge, acceptedOffer);
    } else {
      channel = lastChannelFor(device);
    }
    appendOutputRouteToSourceDeviceChannel(edge, device, channel);
  }
  if (std::string(acceptedOffer.hostname) != "") {
    resourceManager.notifyAcceptedOffer(acceptedOffer);
  }
  sortDeviceIndex();
}

void DeviceSpecHelpers::processInEdgeActions(std::vector<DeviceSpec>& devices,
                                             std::vector<DeviceId>& deviceIndex,
                                             const std::vector<DeviceConnectionId>& connections,
                                             ResourceManager& resourceManager,
                                             const std::vector<size_t>& inEdgeIndex,
                                             const std::vector<DeviceConnectionEdge>& logicalEdges,
                                             const std::vector<EdgeAction>& actions, const WorkflowSpec& workflow,
                                             std::vector<LogicalForwardInfo> const& availableForwardsInfo,
                                             std::vector<ChannelConfigurationPolicy> const& channelPolicies,
                                             std::string const& channelPrefix,
                                             ComputingOffer const& defaultOffer,
                                             OverrideServiceSpecs const& overrideServices)
{
  auto const& constDeviceIndex = deviceIndex;
  if (!std::is_sorted(constDeviceIndex.cbegin(), constDeviceIndex.cend())) {
    throw o2::framework::runtime_error("Needs a sorted vector to be correct");
  }

  auto findProducerForEdge = [&logicalEdges, &constDeviceIndex](size_t ei) {
    auto& edge = logicalEdges[ei];

    DeviceId pid{edge.producer, edge.producerTimeIndex, 0};
    auto deviceIt = std::lower_bound(constDeviceIndex.cbegin(), constDeviceIndex.cend(), pid);
    // By construction producer should always be there
    assert(deviceIt != constDeviceIndex.end());
    assert(deviceIt->processorIndex == pid.processorIndex && deviceIt->timeslice == pid.timeslice);
    return deviceIt->deviceIndex;
  };

  auto findConsumerForEdge = [&logicalEdges, &constDeviceIndex](size_t ei) {
    auto& edge = logicalEdges[ei];

    DeviceId pid{edge.consumer, edge.timeIndex, 0};
    auto deviceIt = std::lower_bound(constDeviceIndex.cbegin(), constDeviceIndex.cend(), pid);
    // We search for a consumer only if we know it's is already there.
    assert(deviceIt != constDeviceIndex.end());
    assert(deviceIt->processorIndex == pid.processorIndex && deviceIt->timeslice == pid.timeslice);
    return deviceIt->deviceIndex;
  };

  // Notice that to start with, consumer exists only if they also are
  // producers, so we need to create one if it does not exist.  Given this is
  // stateful, we keep an eye on what edge was last searched to make sure we
  // are not screwing up.
  //
  // Notice this is not thread safe.
  decltype(deviceIndex.begin()) lastConsumerSearch;
  size_t lastConsumerSearchEdge;
  auto hasConsumerForEdge = [&lastConsumerSearch, &lastConsumerSearchEdge, &deviceIndex,
                             &logicalEdges](size_t ei) -> int {
    auto& edge = logicalEdges[ei];
    DeviceId cid{edge.consumer, edge.timeIndex, 0};
    lastConsumerSearchEdge = ei; // This will invalidate the cache
    lastConsumerSearch = std::lower_bound(deviceIndex.begin(), deviceIndex.end(), cid);
    return lastConsumerSearch != deviceIndex.end() && cid.processorIndex == lastConsumerSearch->processorIndex &&
           cid.timeslice == lastConsumerSearch->timeslice;
  };

  // The passed argument is there just to check. We do know that the last searched
  // is the one we want.
  auto getConsumerForEdge = [&lastConsumerSearch, &lastConsumerSearchEdge](size_t ei) {
    assert(ei == lastConsumerSearchEdge);
    return lastConsumerSearch->deviceIndex;
  };

  auto createNewDeviceForEdge = [&workflow, &logicalEdges, &devices,
                                 &deviceIndex, &resourceManager, &defaultOffer,
                                 &channelPrefix, &overrideServices](size_t ei, ComputingOffer& acceptedOffer) {
    auto& edge = logicalEdges[ei];

    if (acceptedOffer.hostname != "") {
      resourceManager.notifyAcceptedOffer(acceptedOffer);
    }

    auto& processor = workflow[edge.consumer];

    acceptedOffer.cpu = defaultOffer.cpu;
    acceptedOffer.memory = defaultOffer.memory;
    for (auto offer : resourceManager.getAvailableOffers()) {
      if (offer.cpu < acceptedOffer.cpu) {
        continue;
      }
      if (offer.memory < acceptedOffer.memory) {
        continue;
      }
      acceptedOffer.hostname = offer.hostname;
      acceptedOffer.startPort = offer.startPort;
      acceptedOffer.rangeSize = 0;
      break;
    }

    DeviceSpec device{
      .name = processor.name,
      .id = processor.name,
      .channelPrefix = channelPrefix,
      .options = processor.options,
      .services = ServiceSpecHelpers::filterDisabled(processor.requiredServices, overrideServices),
      .algorithm = processor.algorithm,
      .rank = processor.rank,
      .nSlots = processor.nSlots,
      .inputTimesliceId = edge.timeIndex,
      .maxInputTimeslices = processor.maxInputTimeslices,
      .resource = {acceptedOffer},
      .labels = processor.labels,
      .metadata = processor.metadata};

    if (processor.maxInputTimeslices != 1) {
      device.id += "_t" + std::to_string(edge.timeIndex);
    }

    // FIXME: maybe I should use an std::map in the end
    //        but this is really not performance critical
    auto id = DeviceId{edge.consumer, edge.timeIndex, devices.size()};
    devices.emplace_back(std::move(device));
    deviceIndex.push_back(id);
    std::sort(deviceIndex.begin(), deviceIndex.end());
    return devices.size() - 1;
  };

  // We search for a preexisting outgoing connection associated to this edge.
  // This is to retrieve the port of the source.
  // This has to exists, because we already created all the outgoing connections
  // so it's just a matter of looking it up.
  auto findMatchingOutgoingPortForEdge = [&logicalEdges, &connections](size_t ei) {
    auto const& edge = logicalEdges[ei];
    DeviceConnectionId connectionId{edge.producer, edge.consumer, edge.timeIndex, edge.producerTimeIndex, 0};

    auto it = std::lower_bound(connections.begin(), connections.end(), connectionId);

    assert(it != connections.end());
    assert(it->producer == connectionId.producer);
    assert(it->consumer == connectionId.consumer);
    assert(it->timeIndex == connectionId.timeIndex);
    assert(it->producerTimeIndex == connectionId.producerTimeIndex);
    return it->port;
  };

  auto checkNoDuplicatesFor = [](std::vector<InputChannelSpec> const& channels, const std::string& name) {
    for (auto const& channel : channels) {
      if (channel.name == name) {
        return false;
      }
    }
    return true;
  };
  auto appendInputChannelForConsumerDevice = [&devices, &checkNoDuplicatesFor, &channelPolicies](
                                               size_t pi, size_t ci, unsigned short port) {
    auto const& producerDevice = devices[pi];
    auto& consumerDevice = devices[ci];
    InputChannelSpec channel;
    channel.name = producerDevice.channelPrefix + "from_" + producerDevice.id + "_to_" + consumerDevice.id;
    channel.hostname = producerDevice.resource.hostname;
    channel.port = port;
    for (auto& policy : channelPolicies) {
      if (policy.match(producerDevice.id, consumerDevice.id)) {
        policy.modifyInput(channel);
        break;
      }
    }
    assert(checkNoDuplicatesFor(consumerDevice.inputChannels, channel.name));
    consumerDevice.inputChannels.push_back(channel);
    return consumerDevice.inputChannels.size() - 1;
  };

  // I think this is trivial, since I think it should always be the last one,
  // in case it's not actually the case, I should probably do an actual lookup
  // here.
  auto getChannelForEdge = [&devices](size_t pi, size_t ci) {
    auto& consumerDevice = devices[ci];
    return consumerDevice.inputChannels.size() - 1;
  };

  // This is always called when adding a new channel, so we can simply refer
  // to back. Notice also that this is the place where it makes sense to
  // assign the forwarding, given that the forwarded stuff comes from some
  // input.
  auto appendInputRouteToDestDeviceChannel = [&devices, &logicalEdges, &workflow](size_t ei, size_t di, size_t ci) {
    auto const& edge = logicalEdges[ei];
    auto const& consumer = workflow[edge.consumer];
    auto const& producer = workflow[edge.producer];
    auto& consumerDevice = devices[di];

    auto const& inputSpec = consumer.inputs[edge.consumerInputIndex];
    auto const& sourceChannel = consumerDevice.inputChannels[ci].name;

    InputRoute route{
      inputSpec,
      edge.consumerInputIndex,
      sourceChannel,
      edge.producerTimeIndex,
      std::nullopt};

    // In case we have wildcards, we must make sure that some other edge
    // produced the same route, i.e. has the same matcher.  Without this,
    // otherwise, we would end up with as many input routes as the outputs that
    // can be matched by the wildcard.
    for (size_t iri = 0; iri < consumerDevice.inputs.size(); ++iri) {
      auto& existingRoute = consumerDevice.inputs[iri];
      if (existingRoute.timeslice != edge.producerTimeIndex) {
        continue;
      }
      if (existingRoute.inputSpecIndex == edge.consumerInputIndex) {
        return;
      }
    }

    // In case we add a new route to the device, we remap any
    // Lifetime::Timer to Lifetime::Timeframe, so that we can
    // synchronize the devices without creating a new timer.
    if (edge.isForward && route.matcher.lifetime == Lifetime::Timer) {
      LOGP(warn,
           "Warning: Forwarding timer {} from {} to a {} as both requested it."
           " If this is undesired, please make sure to use two different data matchers for their InputSpec.",
           DataSpecUtils::describe(route.matcher).c_str(),
           producer.name.c_str(),
           consumer.name.c_str());
      route.matcher.lifetime = Lifetime::Timeframe;
    }

    consumerDevice.inputs.push_back(route);
  };

  // Outer loop. A new device is needed for each
  // of the sink data processors.
  // New InputChannels need to refer to preexisting OutputChannels we create
  // previously.
  ComputingOffer acceptedOffer;
  for (size_t edge : inEdgeIndex) {
    auto& action = actions[edge];

    size_t consumerDevice = -1;

    if (action.requiresNewDevice) {
      if (hasConsumerForEdge(edge)) {
        consumerDevice = getConsumerForEdge(edge);
      } else {
        consumerDevice = createNewDeviceForEdge(edge, acceptedOffer);
      }
    } else {
      consumerDevice = findConsumerForEdge(edge);
    }
    size_t producerDevice = findProducerForEdge(edge);

    size_t channel = -1;
    if (action.requiresNewChannel) {
      int16_t port = findMatchingOutgoingPortForEdge(edge);
      channel = appendInputChannelForConsumerDevice(producerDevice, consumerDevice, port);
    } else {
      channel = getChannelForEdge(producerDevice, consumerDevice);
    }
    appendInputRouteToDestDeviceChannel(edge, consumerDevice, channel);
  }

  // Bind the expiration mechanism to the input routes
  for (auto& device : devices) {
    for (auto& route : device.inputs) {
      switch (route.matcher.lifetime) {
        case Lifetime::OutOfBand:
          route.configurator = {
            .name = "oob",
            .creatorConfigurator = ExpirationHandlerHelpers::loopEventDrivenConfigurator(route.matcher),
            .danglingConfigurator = ExpirationHandlerHelpers::danglingOutOfBandConfigurator(),
            .expirationConfigurator = ExpirationHandlerHelpers::expiringOOBConfigurator(route.matcher, route.sourceChannel)};
          break;
          //      case Lifetime::Condition:
          //        route.configurator = {
          //          ExpirationHandlerHelpers::dataDrivenConfigurator(),
          //          ExpirationHandlerHelpers::danglingConditionConfigurator(),
          //          ExpirationHandlerHelpers::expiringConditionConfigurator(inputSpec, sourceChannel)};
          //        break;
        case Lifetime::QA:
          route.configurator = {
            .name = "qa",
            .creatorConfigurator = ExpirationHandlerHelpers::dataDrivenConfigurator(),
            .danglingConfigurator = ExpirationHandlerHelpers::danglingQAConfigurator(),
            .expirationConfigurator = ExpirationHandlerHelpers::expiringQAConfigurator()};
          break;
        case Lifetime::Timer:
          route.configurator = {
            .name = "timer",
            .creatorConfigurator = ExpirationHandlerHelpers::timeDrivenConfigurator(route.matcher),
            .danglingConfigurator = ExpirationHandlerHelpers::danglingTimerConfigurator(route.matcher),
            .expirationConfigurator = ExpirationHandlerHelpers::expiringTimerConfigurator(route.matcher, route.sourceChannel)};
          break;
        case Lifetime::Enumeration:
          route.configurator = {
            .name = "enumeration",
            .creatorConfigurator = ExpirationHandlerHelpers::enumDrivenConfigurator(route.matcher, device.inputTimesliceId, device.maxInputTimeslices),
            .danglingConfigurator = ExpirationHandlerHelpers::danglingEnumerationConfigurator(route.matcher),
            .expirationConfigurator = ExpirationHandlerHelpers::expiringEnumerationConfigurator(route.matcher, route.sourceChannel)};
          break;
        case Lifetime::Signal:
          route.configurator = {
            .name = "signal",
            .creatorConfigurator = ExpirationHandlerHelpers::signalDrivenConfigurator(route.matcher, device.inputTimesliceId, device.maxInputTimeslices),
            .danglingConfigurator = ExpirationHandlerHelpers::danglingEnumerationConfigurator(route.matcher),
            .expirationConfigurator = ExpirationHandlerHelpers::expiringEnumerationConfigurator(route.matcher, route.sourceChannel)};
          break;
        case Lifetime::Transient:
          route.configurator = {
            .name = "transient",
            .creatorConfigurator = ExpirationHandlerHelpers::dataDrivenConfigurator(),
            .danglingConfigurator = ExpirationHandlerHelpers::danglingTransientConfigurator(),
            .expirationConfigurator = ExpirationHandlerHelpers::expiringTransientConfigurator(route.matcher)};
          break;
        case Lifetime::Optional:
          route.configurator = {
            .name = "optional",
            .creatorConfigurator = ExpirationHandlerHelpers::createOptionalConfigurator(),
            .danglingConfigurator = ExpirationHandlerHelpers::danglingOptionalConfigurator(device.inputs),
            .expirationConfigurator = ExpirationHandlerHelpers::expiringOptionalConfigurator(route.matcher, route.sourceChannel)};
          break;
        default:
          break;
      }
    }
  }

  if (acceptedOffer.hostname != "") {
    resourceManager.notifyAcceptedOffer(acceptedOffer);
  }
}

// Construct the list of actual devices we want, given a workflow.
//
// FIXME: make start port configurable?
void DeviceSpecHelpers::dataProcessorSpecs2DeviceSpecs(const WorkflowSpec& workflow,
                                                       std::vector<ChannelConfigurationPolicy> const& channelPolicies,
                                                       std::vector<CompletionPolicy> const& completionPolicies,
                                                       std::vector<DispatchPolicy> const& dispatchPolicies,
                                                       std::vector<ResourcePolicy> const& resourcePolicies,
                                                       std::vector<CallbacksPolicy> const& callbacksPolicies,
                                                       std::vector<SendingPolicy> const& sendingPolicies,
                                                       std::vector<ForwardingPolicy> const& forwardingPolicies,
                                                       std::vector<DeviceSpec>& devices,
                                                       ResourceManager& resourceManager,
                                                       std::string const& uniqueWorkflowId,
                                                       ConfigContext const& configContext,
                                                       bool optimizeTopology,
                                                       unsigned short resourcesMonitoringInterval,
                                                       std::string const& channelPrefix,
                                                       OverrideServiceSpecs const& overrideServices)
{
  // Always check for validity of the workflow before instanciating it
  DeviceSpecHelpers::validate(workflow);
  // In case the workflow is empty, we simply do not need to instanciate any device.
  if (workflow.empty()) {
    return;
  }
  std::vector<LogicalForwardInfo> availableForwardsInfo;
  std::vector<DeviceConnectionEdge> logicalEdges;
  std::vector<DeviceConnectionId> connections;
  std::vector<DeviceId> deviceIndex;

  // This is a temporary store for inputs and outputs,
  // including forwarded channels, so that we can construct
  // them before assigning to a device.
  std::vector<OutputSpec> outputs;

  WorkflowHelpers::constructGraph(workflow, logicalEdges, outputs, availableForwardsInfo);

  // We need to instanciate one device per (me, timeIndex) in the
  // DeviceConnectionEdge. For each device we need one new binding
  // server per (me, other) -> port Moreover for each (me, other,
  // outputGlobalIndex) we need to insert either an output or a
  // forward.
  //
  // We then sort by other. For each (other, me) we need to connect to
  // port (me, other) and add an input.

  // Fill an index to do the sorting
  std::vector<size_t> inEdgeIndex;
  std::vector<size_t> outEdgeIndex;
  WorkflowHelpers::sortEdges(inEdgeIndex, outEdgeIndex, logicalEdges);

  std::vector<EdgeAction> outActions = WorkflowHelpers::computeOutEdgeActions(logicalEdges, outEdgeIndex);
  // Crete the connections on the inverse map for all of them
  // lookup for port and add as input of the current device.
  std::vector<EdgeAction> inActions = WorkflowHelpers::computeInEdgeActions(logicalEdges, inEdgeIndex);
  size_t deviceCount = 0;
  for (auto& action : outActions) {
    deviceCount += action.requiresNewDevice ? 1 : 0;
  }
  for (auto& action : inActions) {
    deviceCount += action.requiresNewDevice ? 1 : 0;
  }

  ComputingOffer defaultOffer;
  for (auto& offer : resourceManager.getAvailableOffers()) {
    defaultOffer.cpu += offer.cpu;
    defaultOffer.memory += offer.memory;
  }

  /// For the moment lets play it safe and underestimate default needed resources.
  defaultOffer.cpu /= deviceCount + 1;
  defaultOffer.memory /= deviceCount + 1;

  processOutEdgeActions(configContext, devices, deviceIndex, connections, resourceManager, outEdgeIndex, logicalEdges,
                        outActions, workflow, outputs, channelPolicies, sendingPolicies, forwardingPolicies, channelPrefix, defaultOffer, overrideServices);

  // FIXME: is this not the case???
  std::sort(connections.begin(), connections.end());

  processInEdgeActions(devices, deviceIndex, connections, resourceManager, inEdgeIndex, logicalEdges,
                       inActions, workflow, availableForwardsInfo, channelPolicies, channelPrefix, defaultOffer, overrideServices);
  // The relayer gives a message to the first route which matches it (dpl-lean Routing.shadowed_never).
  for (auto& device : devices) {
    for (auto [earlier, later] : shadowedInputRoutes(device)) {
      throw runtime_error_f("Input %s of %s never receives data: everything it matches goes to the earlier input %s.",
                            DataSpecUtils::describe(device.inputs[later].matcher).c_str(), device.name.c_str(),
                            DataSpecUtils::describe(device.inputs[earlier].matcher).c_str());
    }
  }
  // We apply the completion policies here since this is where we have all the
  // devices resolved.
  std::map<std::string, DataProcessorPoliciesInfo> policies;
  for (DeviceSpec& device : devices) {
    bool hasPolicy = false;
    policies[device.name].completionPolicyName = "unknown";
    for (auto& policy : completionPolicies) {
      if (policy.matcher(device) == true) {
        policies[policy.name].completionPolicyName = policy.name;
        device.completionPolicy = policy;
        hasPolicy = true;
        break;
      }
    }
    if (hasPolicy == false) {
      throw runtime_error_f("Unable to find a completion policy for %s", device.id.c_str());
    }
    for (auto& policy : dispatchPolicies) {
      if (policy.deviceMatcher(device) == true) {
        device.dispatchPolicy = policy;
        break;
      }
    }
    for (auto& policy : callbacksPolicies) {
      if (policy.matcher(device, configContext) == true) {
        device.callbacksPolicy = policy;
        break;
      }
    }
    hasPolicy = false;
    for (auto& policy : resourcePolicies) {
      if (policy.matcher(device) == true) {
        device.resourcePolicy = policy;
        hasPolicy = true;
        break;
      }
    }
    if (hasPolicy == false) {
      throw runtime_error_f("Unable to find a resource policy for %s", device.id.c_str());
    }
  }
  // Iterate of the workflow and create a consistent vector of DataProcessorPoliciesInfo
  std::vector<DataProcessorPoliciesInfo> policiesVector;
  for (size_t wi = 0; wi < workflow.size(); ++wi) {
    auto& processor = workflow[wi];
    auto& info = policies[processor.name];
    policiesVector.push_back(info);
  }

  WorkflowHelpers::validateEdges(workflow, policiesVector, logicalEdges, outputs);

  std::vector<size_t> upstreamSourceLanes(workflow.size(), 1);
  for (bool changed = true; changed;) {
    changed = false;
    for (auto& edge : logicalEdges) {
      auto& producer = workflow[edge.producer];
      bool enumeratedSource = std::ranges::all_of(producer.inputs, [](InputSpec const& input) { return input.lifetime == Lifetime::Enumeration; });
      auto lanes = std::lcm(upstreamSourceLanes[edge.consumer], std::lcm(upstreamSourceLanes[edge.producer], enumeratedSource ? producer.maxInputTimeslices : 1));
      changed |= std::exchange(upstreamSourceLanes[edge.consumer], lanes) != lanes;
    }
  }
  for (auto& device : devices) {
    device.resourceMonitoringInterval = resourcesMonitoringInterval;
    device.upstreamSourceLanes = upstreamSourceLanes[std::ranges::find(workflow, device.name, &DataProcessorSpec::name) - workflow.begin()];
  }

  auto findDeviceIndex = [&deviceIndex](size_t processorIndex, size_t timeslice) {
    for (auto& deviceEdge : deviceIndex) {
      if (deviceEdge.processorIndex != processorIndex) {
        continue;
      }
      if (deviceEdge.timeslice != timeslice) {
        continue;
      }
      return deviceEdge.deviceIndex;
    }
    throw runtime_error("Unable to find device.");
  };

  // Optimize the topology when two devices are
  // running on the same node.
  if (optimizeTopology) {
    for (auto& connection : connections) {
      auto& device1 = devices[findDeviceIndex(connection.consumer, connection.timeIndex)];
      auto& device2 = devices[findDeviceIndex(connection.producer, connection.producerTimeIndex)];
      // No need to do anything if they are not on the same host
      if (device1.resource.hostname != device2.resource.hostname) {
        continue;
      }
      for (auto& input : device1.inputChannels) {
        for (auto& output : device2.outputChannels) {
          if (input.hostname == output.hostname && input.port == output.port) {
            input.protocol = ChannelProtocol::IPC;
            output.protocol = ChannelProtocol::IPC;
            input.hostname += uniqueWorkflowId;
            output.hostname += uniqueWorkflowId;
          }
        }
      }
    }
  }
}

void DeviceSpecHelpers::reworkHomogeneousOption(std::vector<DataProcessorInfo>& infos, char const* name, char const* defaultValue)
{
  std::string finalValue;
  for (auto& info : infos) {
    auto it = std::find(info.cmdLineArgs.begin(), info.cmdLineArgs.end(), name);
    if (it == info.cmdLineArgs.end()) {
      continue;
    }
    auto value = it + 1;
    if (value == info.cmdLineArgs.end()) {
      throw runtime_error_f("%s requires an argument", name);
    }
    if (!finalValue.empty() && finalValue != *value) {
      throw runtime_error_f("Found incompatible %s values: %s amd %s", name, finalValue.c_str(), value->c_str());
    }
    finalValue = *value;
    info.cmdLineArgs.erase(it, it + 2);
  }
  if (finalValue.empty() && defaultValue == nullptr) {
    return;
  }
  if (finalValue.empty()) {
    finalValue = defaultValue;
  }
  for (auto& info : infos) {
    info.cmdLineArgs.emplace_back(name);
    info.cmdLineArgs.push_back(finalValue);
  }
}

void DeviceSpecHelpers::reworkIntegerOption(std::vector<DataProcessorInfo>& infos, char const* name, std::function<long long()> defaultValueCallback, long long startValue, std::function<long long(long long, long long)> bestValue)
{
  int64_t finalValue = startValue;
  bool wasModified = false;
  for (auto& info : infos) {
    auto it = std::find(info.cmdLineArgs.begin(), info.cmdLineArgs.end(), name);
    if (it == info.cmdLineArgs.end()) {
      continue;
    }
    auto valueS = it + 1;
    if (valueS == info.cmdLineArgs.end()) {
      throw runtime_error_f("%s requires an integer argument", name);
    }
    char* err = nullptr;
    long long value = strtoll(valueS->c_str(), &err, 10);
    finalValue = bestValue(value, finalValue);
    wasModified = true;
    info.cmdLineArgs.erase(it, it + 2);
  }
  if (!wasModified && defaultValueCallback == nullptr) {
    return;
  }
  if (!wasModified) {
    finalValue = defaultValueCallback();
  }
  for (auto& info : infos) {
    info.cmdLineArgs.emplace_back(name);
    info.cmdLineArgs.push_back(std::to_string(finalValue));
  }
}

void DeviceSpecHelpers::reworkShmSegmentSize(std::vector<DataProcessorInfo>& infos)
{
  int64_t segmentSize = 0;
  for (auto& info : infos) {
    auto it = std::find(info.cmdLineArgs.begin(), info.cmdLineArgs.end(), "--shm-segment-size");
    if (it == info.cmdLineArgs.end()) {
      continue;
    }
    auto value = it + 1;
    if (value == info.cmdLineArgs.end()) {
      throw runtime_error("--shm-segment-size requires an argument");
    }
    char* err = nullptr;
    int64_t size = strtoll(value->c_str(), &err, 10);
    if (size > segmentSize) {
      segmentSize = size;
    }
    info.cmdLineArgs.erase(it, it + 2);
  }
  /// If no segment size is set, make it max VSIZE - 1GB or 90% max VSIZE.
  if (segmentSize == 0) {
    struct rlimit limits;
    getrlimit(RLIMIT_AS, &limits);
    if (limits.rlim_cur != RLIM_INFINITY) {
      segmentSize = std::min(limits.rlim_cur - 1000000000LL, (limits.rlim_cur * 90LL) / 100LL);
    }
  }
  if (segmentSize == 0) {
    segmentSize = 2000000000LL;
  }
  for (auto& info : infos) {
    info.cmdLineArgs.emplace_back("--shm-segment-size");
    info.cmdLineArgs.push_back(std::to_string(segmentSize));
  }
}

namespace
{
template <class Container>
void split(const std::string& str, Container& cont)
{
  std::istringstream iss(str);
  std::copy(std::istream_iterator<std::string>(iss),
            std::istream_iterator<std::string>(),
            std::back_inserter(cont));
}
} // namespace

void DeviceSpecHelpers::prepareArguments(bool defaultQuiet, bool defaultStopped, bool interactive,
                                         unsigned short driverPort,
                                         o2::framework::DriverConfig const& driverConfig,
                                         std::vector<DataProcessorInfo> const& processorInfos,
                                         std::vector<DeviceSpec> const& deviceSpecs,
                                         std::vector<DeviceExecution>& deviceExecutions,
                                         std::vector<DeviceControl>& deviceControls,
                                         std::vector<ConfigParamSpec> const& detectedOptions,
                                         std::string const& uniqueWorkflowId)
{
  assert(deviceSpecs.size() == deviceExecutions.size());
  assert(deviceControls.size() == deviceExecutions.size());
  for (size_t si = 0; si < deviceSpecs.size(); ++si) {
    auto& spec = deviceSpecs[si];
    O2_SIGNPOST_ID_GENERATE(poid, device_spec_helpers);
    O2_SIGNPOST_START(device_spec_helpers, poid, "prepareArguments", "Preparing options for %{public}s", spec.id.c_str());
    auto& control = deviceControls[si];
    auto& execution = deviceExecutions[si];

    control.quiet = defaultQuiet;
    control.stopped = defaultStopped;

    int argc;
    char** argv;
    // We need to start with the detected options, so that they are not lost.
    // Notice how detected options can be detected at any moment in the chain,
    // so it's important that if you rely on them, they get passed on
    // always.
    std::vector<ConfigParamSpec> workflowOptions = detectedOptions;
    for (auto& opt : detectedOptions) {
      O2_SIGNPOST_EVENT_EMIT(device_spec_helpers, poid, "prepareArguments", "Processor option %{public}s passed as previously detected", opt.name.c_str());
    }
    /// Lookup the executable name in the metadata associated with the workflow.
    /// If we find it, we rewrite the command line arguments to be processed
    /// so that they look like the ones passed to the merged workflow.
    auto pi = std::find_if(processorInfos.begin(), processorInfos.end(), [&](auto const& x) { return x.name == spec.id; });
    argc = pi->cmdLineArgs.size() + 1;
    argv = (char**)malloc(sizeof(char**) * (argc + 1));
    argv[0] = strdup(pi->executable.data());
    for (size_t ai = 0; ai < pi->cmdLineArgs.size(); ++ai) {
      auto const& arg = pi->cmdLineArgs[ai];
      argv[ai + 1] = strdup(arg.data());
    }
    argv[argc] = nullptr;
    for (auto& opt : pi->workflowOptions) {
      O2_SIGNPOST_EVENT_EMIT(device_spec_helpers, poid, "prepareArguments", "Processor option %{public}s found in process description", opt.name.c_str());
      workflowOptions.push_back(opt);
    }
    std::sort(workflowOptions.begin(), workflowOptions.end(), [](ConfigParamSpec const& a, ConfigParamSpec const& b) { return a.name < b.name; });
    auto last = std::unique(workflowOptions.begin(), workflowOptions.end());
    workflowOptions.erase(last, workflowOptions.end());

    for (auto& opt : workflowOptions) {
      O2_SIGNPOST_EVENT_EMIT(device_spec_helpers, poid, "prepareArguments", "Final unique option %{public}s added to list of workflowOptions", opt.name.c_str());
    }
    // We duplicate the list of options, filtering only those
    // which are actually relevant for the given device. The additional
    // four are to add
    // * name of the executable
    // * --framework-id <id> so that we can use the workflow
    //   executable also in other context where we do not fork, e.g. DDS.
    // * final NULL required by execvp
    //
    // We do it here because we are still in the parent and we can therefore
    // capture them to be displayed in the GUI or to populate the DDS configuration
    // to dump

    // Set up options for the device running underneath
    // FIXME: add some checksum in framework id. We could use this
    //        to avoid redeploys when only a portion of the workflow is changed.
    // FIXME: this should probably be done in one go with char *, but I am lazy.
    std::vector<std::string> tmpArgs = {argv[0],
                                        "--id", spec.id.c_str(),
                                        "--control", interactive ? "gui" : "static",
                                        "--shm-monitor", "false",
                                        "--log-color", "false",
                                        driverConfig.batch ? "--batch" : "--no-batch",
                                        "--color", "false"};

    // we maintain options in a map so that later occurrences of the same
    // option will overwrite the value. To make unit tests work on all platforms,
    // we need to make the sequence deterministic and store it in a separate vector
    std::vector<std::string> deviceOptionsSequence;
    std::unordered_map<std::string, std::string> uniqueDeviceArgs;
    auto updateDeviceArguments = [&deviceOptionsSequence, &uniqueDeviceArgs](auto key, auto value) {
      if (uniqueDeviceArgs.find(key) == uniqueDeviceArgs.end()) {
        // not yet existing, we add the key to the sequence
        deviceOptionsSequence.emplace_back(key);
      }
      uniqueDeviceArgs[key] = value;
    };
    std::vector<std::string> tmpEnv;
    if (defaultStopped) {
      tmpArgs.emplace_back("-s");
    }

    // do the filtering of options:
    // 1) forward options belonging to this specific DeviceSpec
    // 2) global options defined in getForwardedDeviceOptions and workflow option are
    //    always forwarded and need to be handled separately
    const char* name = spec.name.c_str();
    bpo::options_description od;     // option descriptions per process
    bpo::options_description foDesc; // forwarded options for all processes
    ConfigParamsHelper::dpl2BoostOptions(spec.options, od);
    od.add_options()(name, bpo::value<std::string>());
    ConfigParamsHelper::dpl2BoostOptions(workflowOptions, foDesc);
    auto forwardedOptions = getForwardedDeviceOptions();
    /// Add to foDesc the options which are not already there
    foDesc.add(forwardedOptions);

    // has option --session been specified on the command line?
    bool haveSessionArg = false;
    using FilterFunctionT = std::function<void(decltype(argc), decltype(argv), decltype(od))>;
    bool useDefaultWS = true;

    // the filter function will forward command line arguments based on the option
    // definition passed to it. All options of the program option definition will be forwarded
    // if found in the argument list. If not found they will be added with the default value
    FilterFunctionT filterArgsFct = [&](int largc, char** largv, const bpo::options_description& odesc) {
      // spec contains options
      using namespace bpo::command_line_style;
      auto style = (allow_short | short_allow_adjacent | short_allow_next | allow_long | long_allow_adjacent | long_allow_next | allow_sticky | allow_dash_for_short);

      bpo::command_line_parser parser{largc, largv};
      parser.options(odesc).allow_unregistered();
      parser.style(style);
      bpo::parsed_options parsed_options = parser.run();

      bpo::variables_map varmap;
      bpo::store(parsed_options, varmap);
      if (varmap.count("environment")) {
        auto environment = varmap["environment"].as<std::string>();
        split(environment, tmpEnv);
      }

      /// Add libSegFault to the stack if provided.
      if (varmap.count("stacktrace-on-signal") && varmap["stacktrace-on-signal"].as<std::string>() != "none" && varmap["stacktrace-on-signal"].as<std::string>() != "simple") {
        char const* preload = getenv("LD_PRELOAD");
        if (preload == nullptr || strcmp(preload, "libSegFault.so") == 0) {
          tmpEnv.emplace_back("LD_PRELOAD=libSegFault.so");
        } else {
          tmpEnv.push_back(fmt::format("LD_PRELOAD={}:libSegFault.so", preload));
        }
        tmpEnv.push_back(fmt::format("SEGFAULT_SIGNALS={}", varmap["stacktrace-on-signal"].as<std::string>()));
      }

      // options can be grouped per processor spec, the group is entered by
      // the option created from the actual processor spec name
      // if specified, the following string is interpreted as a sequence
      // of arguments
      if (varmap.count(name) > 0) {
        // strangely enough, the first argument of the group argument string
        // is marked as defaulted by the parser and is thus ignored. not fully
        // understood but adding a dummy argument in front cures this
        auto arguments = "--unused " + varmap[name].as<std::string>();
        wordexp_t expansions;
        wordexp(arguments.c_str(), &expansions, 0);
        bpo::options_description realOdesc = odesc;
        realOdesc.add_options()("severity", bpo::value<std::string>());
        realOdesc.add_options()("child-driver", bpo::value<std::string>());
        realOdesc.add_options()("rate", bpo::value<std::string>());
        realOdesc.add_options()("exit-transition-timeout", bpo::value<std::string>());
        realOdesc.add_options()("error-on-exit-transition-timeout", bpo::value<bool>()->zero_tokens());
        realOdesc.add_options()("data-processing-timeout", bpo::value<std::string>());
        realOdesc.add_options()("expected-region-callbacks", bpo::value<std::string>());
        realOdesc.add_options()("timeframes-rate-limit", bpo::value<std::string>());
        realOdesc.add_options()("environment", bpo::value<std::string>());
        realOdesc.add_options()("stacktrace-on-signal", bpo::value<std::string>());
        realOdesc.add_options()("post-fork-command", bpo::value<std::string>());
        realOdesc.add_options()("bad-alloc-max-attempts", bpo::value<std::string>());
        realOdesc.add_options()("bad-alloc-attempt-interval", bpo::value<std::string>());
        realOdesc.add_options()("io-threads", bpo::value<std::string>());
        realOdesc.add_options()("shm-segment-size", bpo::value<std::string>());
        realOdesc.add_options()("shm-mlock-segment", bpo::value<std::string>());
        realOdesc.add_options()("shm-mlock-segment-on-creation", bpo::value<std::string>());
        realOdesc.add_options()("shm-zero-segment", bpo::value<std::string>());
        realOdesc.add_options()("shm-throw-bad-alloc", bpo::value<std::string>());
        realOdesc.add_options()("shm-segment-id", bpo::value<std::string>());
        realOdesc.add_options()("shm-allocation", bpo::value<std::string>());
        realOdesc.add_options()("shm-no-cleanup", bpo::value<std::string>());
        realOdesc.add_options()("shmid", bpo::value<std::string>());
        realOdesc.add_options()("shm-metadata-msg-size", bpo::value<std::string>()->default_value("0"));
        realOdesc.add_options()("shm-monitor", bpo::value<std::string>());
        realOdesc.add_options()("channel-prefix", bpo::value<std::string>());
        realOdesc.add_options()("network-interface", bpo::value<std::string>());
        realOdesc.add_options()("early-forward-policy", bpo::value<std::string>());
        realOdesc.add_options()("session", bpo::value<std::string>());
        realOdesc.add_options()("signposts", bpo::value<std::string>());
        filterArgsFct(expansions.we_wordc, expansions.we_wordv, realOdesc);
        wordfree(&expansions);
        return;
      }

      const char* child_driver_key = "child-driver";
      if (varmap.count(child_driver_key) > 0) {
        auto arguments = varmap[child_driver_key].as<std::string>();
        wordexp_t expansions;
        wordexp(arguments.c_str(), &expansions, 0);
        tmpArgs.insert(tmpArgs.begin(), expansions.we_wordv, expansions.we_wordv + expansions.we_wordc);
      }

      haveSessionArg = haveSessionArg || varmap.count("session") != 0;
      useDefaultWS = useDefaultWS && ((varmap.count("driver-client-backend") == 0) || varmap["driver-client-backend"].as<std::string>() == "ws://");

      auto processRawChannelConfig = [&tmpArgs, &spec](const std::string& conf) {
        std::stringstream ss(reworkTimeslicePlaceholder(conf, spec));
        std::string token;
        while (std::getline(ss, token, ';')) { // split to tokens, trim spaces and add each non-empty one with channel-config options
          token.erase(token.begin(), std::find_if(token.begin(), token.end(), [](int ch) { return !std::isspace(ch); }));
          token.erase(std::find_if(token.rbegin(), token.rend(), [](int ch) { return !std::isspace(ch); }).base(), token.end());
          if (!token.empty()) {
            tmpArgs.emplace_back("--channel-config");
            tmpArgs.emplace_back(token);
          }
        }
      };

      // Fast path for an exact, unambiguously declared long name. An option can
      // carry more than one long name, so index all of them. A name declared twice
      // is mapped to nullptr, so that it falls back to find_nothrow() below and is
      // reported as ambiguous, as it would be without this lookup table. Wildcard
      // and short-only names simply miss and fall back as well.
      std::unordered_map<std::string_view, const bpo::option_description*> odescByName;
      odescByName.reserve(odesc.options().size());
      for (auto const& optDesc : odesc.options()) {
        auto [names, count] = optDesc->long_names();
        for (size_t ni = 0; ni < count; ++ni) {
          auto [it, inserted] = odescByName.try_emplace(names[ni], optDesc.get());
          if (!inserted) {
            it->second = nullptr;
          }
        }
      }
      for (const auto& varit : varmap) {
        // find the option belonging to key, add if the option has been parsed
        // and is not defaulted
        auto descIt = odescByName.find(varit.first);
        const auto* description = (descIt != odescByName.end() && descIt->second != nullptr)
                                    ? descIt->second
                                    : odesc.find_nothrow(varit.first, false);
        if (description == nullptr) {
          continue;
        }

        // check the semantics of the value
        auto semantic = description->semantic();
        const char* optarg = "";
        if (!semantic) {
          control.options.insert(std::make_pair(varit.first, optarg));
          continue;
        }

        if (semantic->min_tokens() == 0 && varit.second.as<bool>()) {
          updateDeviceArguments(fmt::format("--{}", varit.first), "");
          control.options.insert(std::make_pair(varit.first, optarg));
          continue;
        }

        // the value semantics allows different properties like
        // multitoken, zero_token and composing
        // currently only the simple case is supported
        assert(semantic->min_tokens() <= 1);
        // assert(semantic->max_tokens() && semantic->min_tokens());
        if (semantic->min_tokens() == 0) {
          control.options.insert(std::make_pair(varit.first, optarg));
          continue;
        }

        if (semantic->min_tokens() > 0) {
          std::string stringRep;
          if (auto v = boost::any_cast<std::string>(&varit.second.value())) {
            stringRep = *v;
          } else if (auto v = boost::any_cast<EarlyForwardPolicy>(&varit.second.value())) {
            std::stringstream tmp;
            tmp << *v;
            stringRep = fmt::format("{}", tmp.str());
          }
          if (varit.first == "channel-config") {
            // FIXME: the parameter to channel-config can be a list of configurations separated
            // by semicolon. The individual configurations will be separated and added individually.
            // The device arguments can then contaoin multiple channel-config entries, but only
            // one for the last configuration is added to control.options
            processRawChannelConfig(stringRep);
            optarg = tmpArgs.back().c_str();
          } else {
            std::string key(fmt::format("--{}", varit.first));
            if (stringRep.length() == 0) {
              // in order to identify options without parameter we add a string
              // with one blank for the 'blank' parameter, it is filtered out
              // further down and a zero-length string is added to argument list
              stringRep = " ";
            }
            updateDeviceArguments(key, stringRep);
            optarg = uniqueDeviceArgs[key].c_str();
          }
        }
        control.options.insert(std::make_pair(varit.first, optarg));
      }
    };

    // filter global options and workflow options independent of option groups
    filterArgsFct(argc, argv, foDesc);
    // filter device options, and handle option groups
    filterArgsFct(argc, argv, od);

    // Add the channel configuration
    for (auto& channel : spec.outputChannels) {
      tmpArgs.emplace_back("--channel-config");
      tmpArgs.emplace_back(outputChannel2String(channel));
    }
    for (auto& channel : spec.inputChannels) {
      tmpArgs.emplace_back("--channel-config");
      tmpArgs.emplace_back(inputChannel2String(channel));
    }

    // add the session id if not already specified on command line
    if (!haveSessionArg) {
      updateDeviceArguments(std::string("--session"), "dpl_" + uniqueWorkflowId);
    }
    // In case we use only ws://, we need to expand the address
    // with the correct port.
    if (useDefaultWS) {
      updateDeviceArguments(std::string("--driver-client-backend"), "ws://0.0.0.0:" + std::to_string(driverPort));
    }

    if (spec.resourceMonitoringInterval > 0) {
      updateDeviceArguments(std::string("--resources-monitoring"), std::to_string(spec.resourceMonitoringInterval));
    }

    // We create the final option list, depending on the channels
    // which are present in a device.
    for (auto& arg : tmpArgs) {
      execution.args.emplace_back(strdup(arg.c_str()));
    }
    for (auto& key : deviceOptionsSequence) {
      execution.args.emplace_back(strdup(key.c_str()));
      std::string const& value = uniqueDeviceArgs[key];
      if (value.empty()) {
        // this option does not have a parameter
        continue;
      } else if (value == " ") {
        // this was a placeholder for zero-length parameter string in order
        // to separate this from options without parameter
        execution.args.emplace_back(strdup(""));
      } else {
        execution.args.emplace_back(strdup(value.c_str()));
      }
    }
    // Each other data processor gets its options as it would in a device of its own, as --<name>.<option>.
    for (auto& member : spec.processors) {
      std::vector<DeviceSpec> alone{member};
      alone[0].inputChannels.clear();
      alone[0].outputChannels.clear();
      std::vector<DeviceExecution> itsExecution(1);
      std::vector<DeviceControl> itsControl(1);
      prepareArguments(defaultQuiet, defaultStopped, interactive, driverPort, driverConfig, processorInfos,
                       alone, itsExecution, itsControl, detectedOptions, uniqueWorkflowId);
      auto& args = itsExecution[0].args;
      auto sameArg = [](std::string wanted) { return [wanted](char const* arg) { return arg != nullptr && wanted == arg; }; };
      for (auto& option : member.options) {
        std::string const name = option.name.substr(0, option.name.find(','));
        std::string const key = "--" + name;
        if (name == "channel-config") {
          // These channels are the device's.
          for (auto arg = args.begin(); (arg = std::find_if(arg, args.end(), sameArg(key))) != args.end(); arg += 2) {
            if (std::ranges::none_of(execution.args, sameArg(arg[1]))) {
              execution.args.insert(execution.args.end(), {arg[0], arg[1]});
            }
          }
          continue;
        }
        auto arg = std::ranges::find_if(args, sameArg(key));
        if (arg != args.end()) {
          execution.args.push_back(strdup(fmt::format("--{}.{}", member.name, name).c_str()));
          if (option.type != VariantType::Bool) {
            execution.args.push_back(arg[1]);
          }
        }
      }
    }
    // execvp wants a NULL terminated list.
    execution.args.push_back(nullptr);

    for (auto& env : tmpEnv) {
      execution.environ.emplace_back(strdup(env.c_str()));
    }

    // FIXME: this should probably be reflected in the GUI
    std::ostringstream str;
    for (size_t ai = 0; ai < execution.args.size() - 1; ai++) {
      if (execution.args[ai] == nullptr) {
        LOG(error) << "Bad argument for " << execution.args[ai - 1];
      }
      assert(execution.args[ai]);
      str << " " << execution.args[ai];
    }
    O2_SIGNPOST_END(device_spec_helpers, poid, "prepareArguments", "The following options are being forwarded to %{public}s: %{public}s",
                    spec.id.c_str(), str.str().c_str());
  }
}

/// define the options which are forwarded to every child
boost::program_options::options_description DeviceSpecHelpers::getForwardedDeviceOptions()
{
  // - rate is an option of FairMQ device for ConditionalRun
  // - child-driver is not a FairMQ device option but used per device to start to process
  bpo::options_description forwardedDeviceOptions;
  char const* defaultSignposts = getenv("DPL_SIGNPOSTS") ? getenv("DPL_SIGNPOSTS") : "";
  forwardedDeviceOptions.add_options()                                                                                                                               //
    ("severity", bpo::value<std::string>()->default_value("info"), "severity level of the log")                                                                      //
    ("plugin,P", bpo::value<std::string>(), "FairMQ plugin list")                                                                                                    //
    ("plugin-search-path,S", bpo::value<std::string>(), "FairMQ plugins search path")                                                                                //
    ("control-port", bpo::value<std::string>(), "Utility port to be used by O2 Control")                                                                             //
    ("rate", bpo::value<std::string>(), "rate for a data source device (Hz)")                                                                                        //
    ("exit-transition-timeout", bpo::value<std::string>(), "timeout before switching to READY state")                                                                //
    ("error-on-exit-transition-timeout", bpo::value<bool>()->zero_tokens(), "print error instead of warning when exit transition timer expires")                     //
    ("data-processing-timeout", bpo::value<std::string>(), "timeout after which only calibration can happen")                                                        //
    ("expected-region-callbacks", bpo::value<std::string>(), "region callbacks to expect before starting")                                                           //
    ("timeframes-rate-limit", bpo::value<std::string>()->default_value("0"), "how many timeframes can be in flight")                                                 //
    ("shm-monitor", bpo::value<std::string>(), "whether to use the shared memory monitor")                                                                           //
    ("channel-prefix", bpo::value<std::string>()->default_value(""), "prefix to use for multiplexing multiple workflows in the same session")                        //
    ("bad-alloc-max-attempts", bpo::value<std::string>()->default_value("1"), "throw after n attempts to alloc shm")                                                 //
    ("bad-alloc-attempt-interval", bpo::value<std::string>()->default_value("50"), "interval between shm alloc attempts in ms")                                      //
    ("io-threads", bpo::value<std::string>()->default_value("1"), "number of FMQ io threads")                                                                        //
    ("shm-segment-size", bpo::value<std::string>(), "size of the shared memory segment in bytes")                                                                    //
    ("shm-mlock-segment", bpo::value<std::string>()->default_value("false"), "mlock shared memory segment")                                                          //
    ("shm-mlock-segment-on-creation", bpo::value<std::string>()->default_value("false"), "mlock shared memory segment once on creation")                             //
    ("shm-zero-segment", bpo::value<std::string>()->default_value("false"), "zero shared memory segment")                                                            //
    ("shm-throw-bad-alloc", bpo::value<std::string>()->default_value("true"), "throw if insufficient shm memory")                                                    //
    ("shm-segment-id", bpo::value<std::string>()->default_value("0"), "shm segment id")                                                                              //
    ("shm-allocation", bpo::value<std::string>()->default_value("rbtree_best_fit"), "shm allocation method")                                                         //
    ("shm-no-cleanup", bpo::value<std::string>()->default_value("false"), "no shm cleanup")                                                                          //
    ("shmid", bpo::value<std::string>(), "shmid")                                                                                                                    //
    ("shm-metadata-msg-size", bpo::value<std::string>()->default_value("0"), "numeric value in B used for padding FairMQ header, see FairMQ v.1.6.0")                //
    ("environment", bpo::value<std::string>(), "comma separated list of environment variables to set for the device")                                                //
    ("stacktrace-on-signal", bpo::value<std::string>()->default_value("simple"),                                                                                     //
     "dump stacktrace on specified signal(s) (any of `all`, `segv`, `bus`, `ill`, `abrt`, `fpe`, `sys`.)"                                                            //
     "Use `simple` to dump only the main thread in a reliable way")                                                                                                  //
    ("post-fork-command", bpo::value<std::string>(), "post fork command to execute (e.g. numactl {pid}")                                                             //
    ("session", bpo::value<std::string>(), "unique label for the shared memory session")                                                                             //
    ("network-interface", bpo::value<std::string>(), "network interface to which to bind tpc fmq ports without specified address")                                   //
    ("early-forward-policy", bpo::value<EarlyForwardPolicy>()->default_value(EarlyForwardPolicy::NEVER), "when to forward early the messages: never, noraw, always") //
    ("configuration,cfg", bpo::value<std::string>(), "configuration connection string")                                                                              //
    ("driver-client-backend", bpo::value<std::string>(), "driver connection string")                                                                                 //
    ("monitoring-backend", bpo::value<std::string>(), "monitoring connection string")                                                                                //
    ("dpl-stats-min-online-publishing-interval", bpo::value<std::string>(), "minimum flushing interval for online metrics (in s)")                                   //
    ("infologger-mode", bpo::value<std::string>(), "O2_INFOLOGGER_MODE override")                                                                                    //
    ("infologger-severity", bpo::value<std::string>(), "minimun FairLogger severity which goes to info logger")                                                      //
    ("dpl-tracing-flags", bpo::value<std::string>(), "pipe separated list of events to trace")                                                                       //
    ("signposts", bpo::value<std::string>()->default_value(defaultSignposts),                                                                                        //
     "comma separated list of signposts to enable (any of `completion`, `data_processor_context`, `stream_context`, `device`, `monitoring_service`)")                //
    ("log-timestamp-us", bpo::value<bool>()->zero_tokens()->default_value(false), "enable microsecond timestamps in log messages")                                   //
    ("child-driver", bpo::value<std::string>(), "external driver to start childs with (e.g. valgrind)");                                                             //

  return forwardedDeviceOptions;
}

bool DeviceSpecHelpers::hasLabel(DeviceSpec const& spec, char const* label)
{
  auto sameLabel = [other = DataProcessorLabel{{label}}](DataProcessorLabel const& label) { return label == other; };
  return std::find_if(spec.labels.begin(), spec.labels.end(), sameLabel) != spec.labels.end();
}

std::string DeviceSpecHelpers::reworkTimeslicePlaceholder(std::string const& str, DeviceSpec const& spec)
{
  // find all the possible timeslice variables, extract N and replace
  // the variable with the value of spec.inputTimesliceId + N.
  std::regex re("\\{timeslice([0-9]+)\\}");
  std::smatch match;
  std::string fmt = str;
  while (std::regex_search(fmt, match, re)) {
    auto timeslice = std::stoi(match[1]);
    auto replacement = std::to_string(spec.inputTimesliceId + timeslice);
    fmt = match.prefix().str() + replacement + match.suffix().str();
  }
  return fmt;
}

// Data processors which share a device and get back, through another device, what
// they send: each of the two devices would block sending to the other. Looks at
// all of them at once, as groups which are fine alone can make a cycle together.
static void refuseCycles(std::vector<DeviceSpec> const& devices)
{
  struct Edge {
    size_t from;
    size_t to;
    std::string_view channel;
  };
  std::unordered_map<std::string_view, size_t> receivers;
  for (size_t di = 0; di < devices.size(); ++di) {
    for (auto& channel : devices[di].inputChannels) {
      receivers[channel.name] = di;
    }
  }
  // Not those inside a device, whose receiving end was renamed.
  std::vector<Edge> edges;
  for (size_t di = 0; di < devices.size(); ++di) {
    for (auto& channel : devices[di].outputChannels) {
      if (auto receiver = receivers.find(channel.name); receiver != receivers.end()) {
        edges.push_back({di, receiver->second, channel.name});
      }
    }
  }
  // Remove whatever is not after a cycle.
  for (bool removed = true; removed;) {
    std::vector<bool> receives(devices.size());
    for (auto& edge : edges) {
      receives[edge.to] = true;
    }
    removed = std::erase_if(edges, [&receives](Edge const& edge) { return !receives[edge.from]; }) != 0;
  }
  if (edges.empty()) {
    return;
  }
  // Going back from any of those left ends up in a cycle.
  std::vector<Edge> cycle{edges.front()};
  auto closing = cycle.end();
  while ((closing = std::ranges::find(cycle, cycle.back().from, &Edge::to)) == cycle.end()) {
    cycle.push_back(*std::ranges::find(edges, cycle.back().from, &Edge::to));
  }
  cycle.erase(cycle.begin(), closing);
  std::ranges::reverse(cycle);
  std::ranges::rotate(cycle, std::ranges::find_if(cycle, [&devices](Edge const& edge) { return !devices[edge.from].processors.empty(); }));
  auto describe = [](DeviceSpec const& device) {
    auto names = device.id;
    for (auto& member : device.processors) {
      names += "," + member.id;
    }
    return names;
  };
  auto path = describe(devices[cycle.front().from]);
  std::string channels;
  for (auto& edge : cycle) {
    path += " -> " + describe(devices[edge.to]);
    channels += fmt::format("{}{}", channels.empty() ? "" : ", ", edge.channel);
  }
  throw runtime_error_f("Cannot share devices: %s (%s). Add what is in between to the group or split it.", path.c_str(), channels.c_str());
}

void DeviceSpecHelpers::muxDevices(std::vector<DeviceSpec>& devices, std::string_view groups, std::vector<DataProcessorInfo> const& infos, bool o2control)
{
  // The profiling policies measure what goes through the channels, and what
  // goes between data processors of one device does not: run unshared instead.
  if (!groups.empty() && getenv("DPL_DEBUG_MESSAGE_SIZE")) {
    LOGP(warning, "DPL_DEBUG_MESSAGE_SIZE is set: not sharing devices ({}).", groups);
    return;
  }
  auto split = [](std::string_view what, char sep) {
    std::vector<std::string> result;
    for (auto part : std::views::split(what, sep)) {
      if (!part.empty()) {
        result.emplace_back(part.begin(), part.end());
      }
    }
    return result;
  };
  for (auto& group : split(groups, ';')) {
    auto names = split(group, ',');
    if (names.size() < 2) {
      throw runtime_error_f("Cannot run %s alone in a device: a group needs at least two data processors.", group.c_str());
    }
    std::vector<DeviceSpec> members;
    std::vector<size_t> positions;
    for (auto& name : names) {
      auto it = std::ranges::find_if(devices, [&name](DeviceSpec const& d) { return d.id == name; });
      if (it == devices.end()) {
        throw runtime_error_f("Cannot run %s in a shared device: no such device.", name.c_str());
      }
      if (std::ranges::find(positions, it - devices.begin()) != positions.end()) {
        throw runtime_error_f("Cannot run %s twice in the same device.", name.c_str());
      }
      if (it->maxInputTimeslices != 1 || it->name.starts_with("internal-dpl-") || !it->processors.empty()) {
        throw runtime_error_f("Cannot run %s in a shared device: time pipelined, internal or already shared.", name.c_str());
      }
      // The device runs the executable of its first member, with its arguments.
      auto first = std::ranges::find(infos, names.front(), &DataProcessorInfo::name);
      auto own = std::ranges::find(infos, name, &DataProcessorInfo::name);
      if (first != infos.end() && own != infos.end() && (own->executable != first->executable || own->cmdLineArgs != first->cmdLineArgs)) {
        throw runtime_error_f("Cannot run %s in the same device as %s: it comes from another executable or command line, %s instead of %s.",
                              name.c_str(), names.front().c_str(), own->executable.c_str(), first->executable.c_str());
      }
      // Being thread-safe is not enough: process-wide state (gROOT, singletons,
      // the ConfigurableParam registry) is shared as well.
      if (!hasLabel(*it, "shareable")) {
        throw runtime_error_f("Cannot run %s in a shared device: it is not labelled shareable.", name.c_str());
      }
      // Ending a source ends the whole device, so only data processors which
      // are told when their inputs end can share one, for now.
      if (std::ranges::none_of(it->inputChannels, [](InputChannelSpec const& c) { return c.name.find("internal-dpl-clock") == std::string::npos; })) {
        throw runtime_error_f("Cannot run %s in a shared device: it has no input channel which can end it.", name.c_str());
      }
      if (!members.empty()) {
        auto refuse = [&name, &names](std::string const& reason) {
          throw runtime_error_f("Cannot run %s in the same device as %s: %s.", name.c_str(), names.front().c_str(), reason.c_str());
        };
        // The offers of the driver go to the first one: the others only have the
        // initial one of the ComputingQuotaEvaluator, which is empty.
        if (it->resourcePolicy.request && it->resourcePolicy.request({.runtime = -1, .valid = true}, {}) != OfferScore::Enough) {
          refuse("its resource policy " + it->resourcePolicy.name + " needs offers, which only the first one gets");
        }
        // DDS and ECS let a device die, or not, as a whole.
        if (hasLabel(*it, "expendable") != hasLabel(members.front(), "expendable")) {
          refuse("only one of them is expendable");
        }
        // The options of all but the first are passed as --<name>.<option>.
        for (auto& option : members.front().options) {
          auto optionName = option.name.substr(0, option.name.find(','));
          if ((optionName + ".").starts_with(it->name + ".")) {
            refuse("--" + optionName + " would be ambiguous");
          }
        }
        for (auto& member : members) {
          if (member.name.starts_with(it->name + ".") || it->name.starts_with(member.name + ".")) {
            refuse("--" + std::max(member.name, it->name) + ".<option> would be ambiguous");
          }
        }
      }
      positions.push_back(it - devices.begin());
      members.push_back(*it);
    }
    // A channel between two members has the same name at both ends, which a
    // FairMQ device cannot have: the receiving end is renamed.
    std::vector<std::string> sent;
    for (auto& member : members) {
      for (auto& channel : member.outputChannels) {
        sent.push_back(channel.name);
      }
    }
    std::vector<std::string> internal;
    for (auto& member : members) {
      for (auto& channel : member.inputChannels) {
        if (std::ranges::find(sent, channel.name) == sent.end()) {
          continue;
        }
        if (o2control) {
          throw runtime_error_f("Cannot run %s in a shared device with --o2-control: %s is inside the device, which cannot be exported.", member.id.c_str(), channel.name.c_str());
        }
        internal.push_back(channel.name);
        for (auto& route : member.inputs) {
          if (route.sourceChannel == channel.name) {
            route.sourceChannel += "_in";
          }
        }
        channel.name += "_in";
      }
    }
    // What goes between two members is handed over in process, so a policy
    // picked for a channel on such an edge would be silently ignored: refuse.
    // This includes expendable edges, for now.
    auto inProcess = [&internal](auto& routes, auto const& policy, std::string const& name) {
      for (auto& route : routes) {
        if (std::ranges::find(internal, route.channel) == internal.end()) {
          continue;
        }
        if (route.policy != nullptr && route.policy->name != "default") {
          throw runtime_error_f("Cannot run %s in a shared device: it sends to %s with policy %s.", name.c_str(), route.channel.c_str(), route.policy->name.c_str());
        }
        route.policy = &policy;
      }
    };
    for (auto& member : members) {
      inProcess(member.outputs, SendingPolicy::inProcessPolicy(), member.id);
      inProcess(member.forwards, ForwardingPolicy::inProcessPolicy(), member.id);
    }
    std::vector<InputChannelSpec> inputChannels;
    std::vector<OutputChannelSpec> outputChannels;
    for (auto& member : members) {
      inputChannels.insert(inputChannels.end(), member.inputChannels.begin(), member.inputChannels.end());
      outputChannels.insert(outputChannels.end(), member.outputChannels.begin(), member.outputChannels.end());
    }
    for (auto& member : members) {
      member.inputChannels = inputChannels;
      member.outputChannels = outputChannels;
    }
    // The device takes the place, and the name, of its first member.
    auto& device = devices[positions.front()];
    device = std::move(members.front());
    device.processors.assign(std::make_move_iterator(members.begin() + 1), std::make_move_iterator(members.end()));
    std::vector<size_t> others(positions.begin() + 1, positions.end());
    std::ranges::sort(others, std::greater{});
    for (auto position : others) {
      devices.erase(devices.begin() + position);
    }
  }
  if (!groups.empty()) {
    refuseCycles(devices);
  }
}

} // namespace o2::framework

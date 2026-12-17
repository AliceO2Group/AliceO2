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
#include "Framework/DeviceState.h"
#include "Framework/RootSerializationSupport.h"
#include "Framework/DataRelayer.h"
#include "Framework/DataProcessingStats.h"
#include "Framework/DriverConfig.h"

#include "Framework/CompilerBuiltins.h"
#include "Framework/DataDescriptorMatcher.h"
#include "Framework/DataSpecUtils.h"
#include "Framework/DataProcessingHeader.h"
#include "Framework/DataProcessingContext.h"
#include "Framework/DataRef.h"
#include "Framework/InputRecord.h"
#include "Framework/InputSpan.h"
#include "Framework/CompletionPolicy.h"
#include "Framework/Logger.h"
#include "Framework/PartRef.h"
#include "Framework/TimesliceIndex.h"
#include "Framework/RoutingIndices.h"
#include "Framework/VariableContextHelpers.h"
#include "Framework/FairMQDeviceProxy.h"
#include "DataProcessingStatus.h"
#include "DataRelayerHelpers.h"
#include "InputRouteHelpers.h"
#include "Framework/LifetimeHelpers.h"
#include "Framework/CommonServices.h"
#include "Framework/DataProcessingStates.h"
#include "Framework/DataTakingContext.h"
#include "Framework/DefaultsHelpers.h"
#include "Framework/RawDeviceService.h"
#include "Framework/DataModelViews.h"

#include "Headers/DataHeaderHelpers.h"
#include "Framework/Formatters.h"

#include <Monitoring/Metric.h>
#include <Monitoring/Monitoring.h>

#include <fairlogger/Logger.h>
#include <fairmq/Channel.h>
#include <functional>
#include <fairmq/shmem/Message.h>
#include <fairmq/Device.h>
#include <fmt/format.h>
#include <fmt/ostream.h>
#include <fmt/ranges.h>
#include <span>
#include <string>

using namespace o2::framework::data_matcher;
using DataHeader = o2::header::DataHeader;
using DataProcessingHeader = o2::framework::DataProcessingHeader;
using Verbosity = o2::monitoring::Verbosity;

O2_DECLARE_DYNAMIC_LOG(data_relayer);
// Stream which keeps track of the calibration lifetime logic
O2_DECLARE_DYNAMIC_LOG(calibration);

namespace o2::framework
{

constexpr int INVALID_INPUT = -1;

DataRelayer::DataRelayer(const CompletionPolicy& policy,
                         std::vector<InputRoute> const& routes,
                         TimesliceIndex& index,
                         ServiceRegistryRef services,
                         int pipelineLength)
  : mContext{services},
    mTimesliceIndex{index},
    mCompletionPolicy{policy},
    mDistinctRoutesIndex{DataRelayerHelpers::createDistinctRouteIndex(routes)},
    mInputMatchers{DataRelayerHelpers::createInputMatchers(routes)},
    mInputRouteIndex{DataRelayerHelpers::createInputRouteIndex(routes, mDistinctRoutesIndex)},
    mMaxLanes{InputRouteHelpers::maxLanes(routes)}
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);

  if (policy.configureRelayer == nullptr) {
    if (pipelineLength == -1) {
      auto getPipelineLengthHelper = [&services]() {
        try {
          return DefaultsHelpers::pipelineLength(*services.get<RawDeviceService>().device()->fConfig);
        } catch (...) {
          return DefaultsHelpers::pipelineLength(0);
        }
      };
      static int detectedPipelineLength = getPipelineLengthHelper();
      pipelineLength = detectedPipelineLength;
    }
    setPipelineLength(pipelineLength);
  } else {
    policy.configureRelayer(*this);
  }

  // The queries are all the same, so we only have width 1
  auto numInputTypes = mDistinctRoutesIndex.size();
  auto& states = services.get<DataProcessingStates>();
  std::string queries = "";
  for (short i = 0; i < numInputTypes; ++i) {
    char buffer[128];
    assert(mDistinctRoutesIndex[i] < routes.size());
    mInputs.push_back(routes[mDistinctRoutesIndex[i]].matcher);
    auto& matcher = routes[mDistinctRoutesIndex[i]].matcher;
    DataSpecUtils::describe(buffer, 127, matcher);
    queries += std::string_view(buffer, strlen(buffer));
    queries += ";";
  }
  auto stateId = (short)ProcessingStateId::DATA_QUERIES;
  states.registerState({.name = "data_queries", .stateId = stateId, .sendInitialValue = true, .defaultEnabled = true});
  states.updateState(DataProcessingStates::CommandSpec{.id = stateId, .size = (int)queries.size(), .data = queries.data()});
  states.processCommandQueue();
}

TimesliceId DataRelayer::getTimesliceForSlot(TimesliceSlot slot)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  auto& variables = mTimesliceIndex.getVariablesForSlot(slot);
  return VariableContextHelpers::getTimeslice(variables);
}

DataRelayer::ActivityStats DataRelayer::processDanglingInputs(std::vector<ExpirationHandler> const& expirationHandlers,
                                                              ServiceRegistryRef services, bool createNew)
{
  LOGP(debug, "DataRelayer::processDanglingInputs");
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  auto& deviceProxy = services.get<FairMQDeviceProxy>();

  ActivityStats activity;
  /// Nothing to do if nothing can expire.
  if (expirationHandlers.empty()) {
    LOGP(debug, "DataRelayer::processDanglingInputs: No expiration handlers");
    return activity;
  }
  // Create any slot for the time based fields
  std::vector<TimesliceSlot> slotsCreatedByHandlers;
  if (createNew) {
    LOGP(debug, "Creating new slot");
    for (auto& handler : expirationHandlers) {
      LOGP(debug, "handler.creator for {}", handler.name);
      auto channelIndex = deviceProxy.getInputChannelIndex(handler.routeIndex);
      slotsCreatedByHandlers.push_back(handler.creator(services, channelIndex));
    }
  }
  // Count how many slots are not invalid
  auto validSlots = 0;
  for (auto slot : slotsCreatedByHandlers) {
    if (slot.index == TimesliceSlot::INVALID) {
      continue;
    }
    validSlots++;
  }
  if (validSlots > 0) {
    activity.newSlots++;
    LOGP(debug, "DataRelayer::processDanglingInputs: {} slots created by handler", validSlots);
  } else {
    LOGP(debug, "DataRelayer::processDanglingInputs: no slots created by handler");
  }
  // Outer loop, we process all the records because the fact that the record
  // expires is independent from having received data for it.
  int headerPresent = 0;
  int payloadPresent = 0;
  int noCheckers = 0;
  int badSlot = 0;
  int checkerDenied = 0;
  for (size_t ti = 0; ti < mTimesliceIndex.size(); ++ti) {
    TimesliceSlot slot{ti};
    if (mTimesliceIndex.isValid(slot) == false) {
      continue;
    }
    assert(mDistinctRoutesIndex.empty() == false);
    auto& variables = mTimesliceIndex.getVariablesForSlot(slot);
    auto timestamp = VariableContextHelpers::getTimeslice(variables);
    // We iterate on all the hanlders checking if they need to be expired.
    for (size_t ei = 0; ei < expirationHandlers.size(); ++ei) {
      auto& expirator = expirationHandlers[ei];
      // We check that no data is already there for the given cell
      // it is enough to check the first element
      auto const routeIdx = expirator.routeIndex.value;
      auto part = mArenas[ti].cell(routeIdx);
      if (!part.empty() && (part | get_header{0}) != nullptr) {
        headerPresent++;
        continue;
      }
      if (!part.empty() && (part | get_payload{0, 0}) != nullptr) {
        payloadPresent++;
        continue;
      }
      // We check that the cell can actually be expired.
      if (!expirator.checker) {
        noCheckers++;
        continue;
      }
      if (slotsCreatedByHandlers[ei] != slot) {
        badSlot++;
        continue;
      }

      auto& partial = mArenas[ti];
      auto nPartsGetter = [&partial](size_t idx) {
        return partial[idx] | count_parts{};
      };
      auto refCountGetter = [&partial](size_t idx) -> int {
        auto& header = static_cast<const fair::mq::shmem::Message&>(*(partial[idx] | get_header{0}));
        return header.GetRefCount();
      };
      auto indicesGetter = [&partial](size_t idx, DataRefIndices indices) -> DataRef {
        if (!partial[idx].empty()) {
          auto const& headerMsg = partial[idx][indices.headerIdx];
          auto const& payloadMsg = partial[idx][indices.payloadIdx];
          if (headerMsg) {
            return DataRef{nullptr,
                           reinterpret_cast<const char*>(headerMsg->GetData()),
                           payloadMsg ? reinterpret_cast<char const*>(payloadMsg->GetData()) : nullptr,
                           payloadMsg ? payloadMsg->GetSize() : 0};
          }
        }
        return DataRef{};
      };
      auto nextIndicesGetter = [&partial](size_t idx, DataRefIndices current) -> DataRefIndices {
        auto next = partial[idx] | get_next_pair{current};
        return next.headerIdx < partial[idx].size() ? next : DataRefIndices{size_t(-1), size_t(-1)};
      };
      auto payloadGetter = [&partial](size_t idx, DataRefIndices current) -> fair::mq::Message* {
        auto const& msgs = partial[idx];
        if (msgs.size() <= current.payloadIdx || !msgs[current.payloadIdx]) {
          return nullptr;
        }
        return msgs[current.payloadIdx].get();
      };
      InputSpan span{nPartsGetter, refCountGetter, indicesGetter, nextIndicesGetter, payloadGetter, partial.numInputs()};
      // Setup the input span

      if (expirator.checker(services, timestamp.value, span) == false) {
        checkerDenied++;
        continue;
      }

      assert(expirator.handler);
      PartRef newRef;
      expirator.handler(services, newRef, variables);
      mArenas[ti].clearInput(routeIdx);
      auto appender = mArenas[ti].prepareAppend(routeIdx);
      appender.push_back(std::move(newRef.header));
      appender.push_back(std::move(newRef.payload));
      appender.finish();
      activity.expiredSlots++;

      mTimesliceIndex.markAsDirty(slot, true);
      // `part` was taken before the append and still has the old count.
      auto freshPart = mArenas[ti].cell(routeIdx);
      assert((freshPart | get_header{0}) != nullptr);
      assert((freshPart | get_payload{0, 0}) != nullptr);
    }
  }
  LOGP(debug, "DataRelayer::processDanglingInputs headerPresent:{}, payloadPresent:{}, noCheckers:{}, badSlot:{}, checkerDenied:{}",
       headerPresent, payloadPresent, noCheckers, badSlot, checkerDenied);
  return activity;
}

/// This does the mapping between a route and a InputSpec. The
/// reason why these might diffent is that when you have timepipelining
/// you have one route per timeslice, even if the type is the same.
///
/// Same result as trying every route in order, but the concrete routes are
/// looked up in a map (dpl-lean RoutingCost.fast_eq): a concrete route only
/// checks the header fields and the start time, so if the first one for the
/// header fields does not match, no concrete route does.
size_t matchToContext(void const* data,
                      std::vector<DataDescriptorMatcher> const& matchers,
                      std::vector<size_t> const& index,
                      InputRouteIndex const& routes,
                      VariableContext& context)
{
  auto tryRoute = [&](size_t ri) {
    if (matchers[index[ri]].match(reinterpret_cast<char const*>(data), context)) {
      context.commit();
      return true;
    }
    context.discard();
    return false;
  };
  // The matchers compare descriptors up to the first NUL.
  auto canonical = [](auto descriptor) {
    auto size = strnlen(descriptor.str, descriptor.size);
    memset(descriptor.str + size, 0, descriptor.size - size);
    return descriptor;
  };
  auto const* dh = o2::header::get<DataHeader*>(data);
  auto concrete = dh ? routes.concrete.find({canonical(dh->dataOrigin), canonical(dh->dataDescription), dh->subSpecification}) : routes.concrete.end();
  size_t first = concrete == routes.concrete.end() ? index.size() : concrete->second;
  auto other = routes.others.begin();
  for (; other != routes.others.end() && *other < first; ++other) {
    if (tryRoute(*other)) {
      return *other;
    }
  }
  if (first != index.size() && tryRoute(first)) {
    return first;
  }
  for (; other != routes.others.end(); ++other) {
    if (tryRoute(*other)) {
      return *other;
    }
  }
  return INVALID_INPUT;
}

/// Send the contents of a context as metrics, so that we can examine them in
/// the GUI.
void sendVariableContextMetrics(VariableContext& context, TimesliceSlot slot, DataProcessingStates& states)
{
  static const std::string nullstring{"null"};

  context.publish([](VariableContext const& variables, TimesliceSlot slot, void* context) {
    auto& states = *static_cast<DataProcessingStates*>(context);
    static std::string state = "";
    state.clear();
    for (size_t i = 0; i < MAX_MATCHING_VARIABLE; ++i) {
      auto var = variables.get(i);
      if (auto pval = std::get_if<uint64_t>(&var)) {
        state += std::to_string(*pval);
      } else if (auto pval = std::get_if<uint32_t>(&var)) {
        state += std::to_string(*pval);
      } else if (auto pval2 = std::get_if<std::string>(&var)) {
        state += *pval2;
      } else {
      }
      state += ";";
    }
    states.updateState({.id = short((int)ProcessingStateId::CONTEXT_VARIABLES_BASE + slot.index),
                        .size = (int)state.size(),
                        .data = state.data()});
  },
                  &states, slot);
}

void DataRelayer::setOldestPossibleInput(TimesliceId proposed, ChannelIndex channel)
{
  // Called from the loop while a pool thread may be completing a slot.
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  auto newOldest = mTimesliceIndex.setOldestPossibleInput(proposed, channel);
  LOGP(debug, "DataRelayer::setOldestPossibleInput {} from channel {}", newOldest.timeslice.value, newOldest.channel.value);
  static bool dontDrop = getenv("DPL_DONT_DROP_OLD_TIMESLICE") && atoi(getenv("DPL_DONT_DROP_OLD_TIMESLICE"));
  if (dontDrop) {
    return;
  }
  for (size_t si = 0; si < mArenas.size(); ++si) {
    auto& variables = mTimesliceIndex.getVariablesForSlot({si});
    auto timestamp = VariableContextHelpers::getTimeslice(variables);
    auto valid = mTimesliceIndex.validateSlot({si}, newOldest.timeslice);
    if (valid) {
      if (mTimesliceIndex.isValid({si})) {
        LOGP(debug, "Keeping slot {} because data has timestamp {} while oldest possible timestamp is {}", si, timestamp.value, newOldest.timeslice.value);
      }
      continue;
    }
    mPruneOps.push_back(PruneOp{si});
    bool didDrop = false;
    for (size_t mi = 0; mi < mInputs.size(); ++mi) {
      auto& input = mInputs[mi];
      if (!mArenas[si].empty(mi)) {
        if (input.lifetime != Lifetime::Condition && mCompletionPolicy.name != "internal-dpl-injected-dummy-sink") {
          didDrop = true;
          auto& state = mContext.get<DeviceState>();
          if (state.transitionHandling != TransitionHandlingState::NoTransition && DefaultsHelpers::onlineDeploymentMode()) {
            LOGP(warning, "Stop transition requested. Dropping incomplete {} Lifetime::{} data in slot {} with timestamp {} < {} as it will never be completed.", DataSpecUtils::describe(input), input.lifetime, si, timestamp.value, newOldest.timeslice.value);
          } else {
            LOGP(error, "Dropping incomplete {} Lifetime::{} data in slot {} with timestamp {} < {} as it can never be completed.", DataSpecUtils::describe(input), input.lifetime, si, timestamp.value, newOldest.timeslice.value);
          }
        } else {
          LOGP(debug,
               "Silently dropping data {} in pipeline slot {} because it has timeslice {} < {} after receiving data from channel {}."
               "Because Lifetime::Timeframe data not there and not expected (e.g. due to sampling) we drop non sampled, non timeframe data (e.g. Conditions).",
               DataSpecUtils::describe(input), si, timestamp.value, newOldest.timeslice.value,
               mTimesliceIndex.getChannelInfo(channel).channel->GetName());
        }
      }
    }
    // We did drop some data. Let's print what was missing.
    if (didDrop) {
      for (size_t mi = 0; mi < mInputs.size(); ++mi) {
        auto& input = mInputs[mi];
        if (input.lifetime == Lifetime::Timer) {
          continue;
        }
        if (mArenas[si].empty(mi)) {
          auto& state = mContext.get<DeviceState>();
          if (state.transitionHandling != TransitionHandlingState::NoTransition && DefaultsHelpers::onlineDeploymentMode()) {
            if (state.allowedProcessing == DeviceState::CalibrationOnly) {
              O2_SIGNPOST_ID_GENERATE(cid, calibration);
              O2_SIGNPOST_EVENT_EMIT(calibration, cid, "expected_missing_data", "Expected missing %{public}s (lifetime:%d) while dropping non-calibration data in slot %zu with timestamp %zu < %zu.",
                                     DataSpecUtils::describe(input).c_str(), (int)input.lifetime, si, timestamp.value, newOldest.timeslice.value);
            } else {
              LOGP(info, "Missing {} (lifetime:{}) while dropping incomplete data in slot {} with timestamp {} < {}.", DataSpecUtils::describe(input), input.lifetime, si, timestamp.value, newOldest.timeslice.value);
            }
          } else {
            if (state.allowedProcessing == DeviceState::CalibrationOnly) {
              O2_SIGNPOST_ID_GENERATE(cid, calibration);
              O2_SIGNPOST_EVENT_EMIT_INFO(calibration, cid, "expected_missing_data", "Not processing in calibration mode: missing %s (lifetime:%d) while dropping incomplete data in slot %zu with timestamp %zu < %zu.",
                                          DataSpecUtils::describe(input).c_str(), (int)input.lifetime, si, timestamp.value, newOldest.timeslice.value);
            } else {
              LOGP(error, "Missing {} (lifetime:{}) while dropping incomplete data in slot {} with timestamp {} < {}.", DataSpecUtils::describe(input), input.lifetime, si, timestamp.value, newOldest.timeslice.value);
            }
          }
        }
      }
    }
  }
}

TimesliceIndex::OldestOutputInfo DataRelayer::getOldestPossibleOutput() const
{
  return mTimesliceIndex.getOldestPossibleOutput();
}

void DataRelayer::prunePending(OnDropCallback onDrop)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  for (auto& op : mPruneOps) {
    this->pruneCache(op.slot, onDrop);
  }
  mPruneOps.clear();
}

void DataRelayer::pruneCache(TimesliceSlot slot, OnDropCallback onDrop)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  // We need to prune the cache from the old stuff, if any. Otherwise we
  // simply store the payload in the cache and we mark relevant bit in the
  // hence the first if.
  auto pruneCache = [&onDrop,
                     &arenas = mArenas,
                     &cachedStateMetrics = mCachedStateMetrics,
                     numInputTypes = mDistinctRoutesIndex.size(),
                     &index = mTimesliceIndex,
                     ref = mContext](TimesliceSlot slot) {
    if (onDrop) {
      auto oldestPossibleTimeslice = index.getOldestPossibleOutput();
      // The arena goes to onDrop as it is: the callback only reads and consumes
      // in place, and it is cleared below once the callback returns.
      auto& dropped = arenas[slot.index];
      bool anyDropped = false;
      for (size_t ai = 0, ae = numInputTypes; ai != ae; ++ai) {
        cachedStateMetrics[slot.index * numInputTypes + ai] = CacheEntryStatus::RUNNING;
        anyDropped = anyDropped || !dropped.empty(ai);
      }
      if (anyDropped) {
        O2_SIGNPOST_ID_GENERATE(aid, data_relayer);
        O2_SIGNPOST_EVENT_EMIT(data_relayer, aid, "pruneCache", "Dropping stuff from slot %zu with timeslice %zu", slot.index, oldestPossibleTimeslice.timeslice.value);
        onDrop(slot, dropped, oldestPossibleTimeslice);
      }
    }
    assert(arenas.empty() == false);
    assert(index.size() == arenas.size());
    // Prune old stuff from the cache, hopefully deleting it...
    // We set the current slot to the timeslice value, so that old stuff
    // will be ignored.
    assert(slot.index < arenas.size());
    arenas[slot.index].clear();
    for (size_t ai = slot.index * numInputTypes, ae = ai + numInputTypes; ai != ae; ++ai) {
      cachedStateMetrics[ai] = CacheEntryStatus::EMPTY;
    }
  };

  pruneCache(slot);
}

bool isCalibrationData(std::unique_ptr<fair::mq::Message>& first)
{
  auto* dph = o2::header::get<DataProcessingHeader*>(first->GetData());
  return static_cast<o2::header::BaseHeader const&>(*dph).flagsDerivedHeader & DataProcessingHeader::KEEP_AT_EOS_FLAG;
}

DataRelayer::RelayChoice
  DataRelayer::relay(void const* rawHeader,
                     std::unique_ptr<fair::mq::Message>* messages,
                     InputInfo const& info,
                     size_t nMessages,
                     size_t nPayloads,
                     OnInsertionCallback onInsertion,
                     OnDropCallback onDrop)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  DataProcessingHeader const* dph = o2::header::get<DataProcessingHeader*>(rawHeader);
  // IMPLEMENTATION DETAILS
  //
  // This returns true if a given slot is available for the current number of lanes
  auto isSlotInLane = [currentLane = dph->startTime, maxLanes = mMaxLanes](TimesliceSlot slot) {
    return (slot.index % maxLanes) == (currentLane % maxLanes);
  };
  // This returns the identifier for the given input. We use a separate
  // function because while it's trivial now, the actual matchmaking will
  // become more complicated when we will start supporting ranges.
  auto getInputTimeslice = [&matchers = mInputMatchers,
                            &distinctRoutes = mDistinctRoutesIndex,
                            &routeIndex = mInputRouteIndex,
                            &rawHeader,
                            &index = mTimesliceIndex](VariableContext& context)
    -> std::tuple<int, TimesliceId> {
    /// FIXME: for the moment we only use the first context and reset
    /// between one invokation and the other.
    auto input = matchToContext(rawHeader, matchers, distinctRoutes, routeIndex, context);

    if (input == INVALID_INPUT) {
      return {
        INVALID_INPUT,
        TimesliceId{TimesliceId::INVALID},
      };
    }
    /// The first argument is always matched against the data start time, so
    /// we can assert it's the same as the dph->startTime
    if (auto pval = std::get_if<uint64_t>(&context.get(0))) {
      TimesliceId timeslice{*pval};
      return {input, timeslice};
    }
    // If we get here it means we need to push something out of the cache.
    return {
      INVALID_INPUT,
      TimesliceId{TimesliceId::INVALID},
    };
  };

  // Actually save the header / payload in the slot
  auto saveInSlot = [&cachedStateMetrics = mCachedStateMetrics,
                     &messages,
                     &nMessages,
                     &nPayloads,
                     &onInsertion,
                     &arenas = mArenas,
                     &services = mContext,
                     numInputTypes = mDistinctRoutesIndex.size()](TimesliceId timeslice, int input, TimesliceSlot slot, InputInfo const& info) -> size_t {
    O2_SIGNPOST_ID_GENERATE(aid, data_relayer);
    O2_SIGNPOST_EVENT_EMIT(data_relayer, aid, "saveInSlot", "saving %{public}s@%zu in slot %zu from %{public}s",
                           fmt::format("{:x}", *o2::header::get<DataHeader*>(messages[0]->GetData())).c_str(),
                           timeslice.value, slot.index,
                           info.index.value == ChannelIndex::INVALID ? "invalid" : services.get<FairMQDeviceProxy>().getInputChannel(info.index)->GetName().c_str());
    auto cacheIdx = numInputTypes * slot.index + input;
    auto& arena = arenas[slot.index];
    cachedStateMetrics[cacheIdx] = CacheEntryStatus::PENDING;
    // TODO: make sure that multiple parts can only be added within the same call of
    // DataRelayer::relay
    assert(nPayloads > 0);
    size_t saved = 0;
    // It's guaranteed we will see all these messages only once, so we can
    // do the forwarding here.
    auto allMessages = std::span<fair::mq::MessagePtr>(messages, messages + nMessages);
    if (onInsertion) {
      onInsertion(services, allMessages);
    }
    for (size_t mi = 0; mi < nMessages; ++mi) {
      assert(mi + nPayloads < nMessages);
      // We are in calibration mode and the data does not have the calibration bit set.
      // We do not store it.
      if (services.get<DeviceState>().allowedProcessing == DeviceState::ProcessingType::CalibrationOnly && !isCalibrationData(messages[mi])) {
        O2_SIGNPOST_ID_FROM_POINTER(cid, calibration, &services.get<DataProcessorContext>());
        O2_SIGNPOST_EVENT_EMIT(calibration, cid, "calibration",
                               "Dropping incoming %zu messages because they are data processing.", nPayloads);
        // Actually dropping messages.
        for (size_t i = mi; i < mi + nPayloads + 1; i++) {
          auto discard = std::move(messages[i]);
        }
        mi += nPayloads;
        continue;
      }
      auto span = std::span<fair::mq::MessagePtr>(messages + mi, messages + mi + nPayloads + 1);
      // Notice this will split [(header, payload), (header, payload)] multiparts
      // in N different subParts for the message spec.
      arena.appendToInput(input, span);
      mi += nPayloads;
      saved += nPayloads;
    }
    return saved;
  };

  auto updateStatistics = [ref = mContext](TimesliceIndex::ActionTaken action) {
    auto& stats = ref.get<DataProcessingStats>();

    // Update statistics for what happened
    switch (action) {
      case TimesliceIndex::ActionTaken::DropObsolete:
        stats.updateStats({static_cast<short>(ProcessingStatsId::DROPPED_INCOMING_MESSAGES), DataProcessingStats::Op::Add, (int)1});
        break;
      case TimesliceIndex::ActionTaken::DropInvalid:
        stats.updateStats({static_cast<short>(ProcessingStatsId::MALFORMED_INPUTS), DataProcessingStats::Op::Add, (int)1});
        stats.updateStats({static_cast<short>(ProcessingStatsId::DROPPED_COMPUTATIONS), DataProcessingStats::Op::Add, (int)1});
        break;
      case TimesliceIndex::ActionTaken::ReplaceUnused:
        stats.updateStats({static_cast<short>(ProcessingStatsId::RELAYED_MESSAGES), DataProcessingStats::Op::Add, (int)1});
        break;
      case TimesliceIndex::ActionTaken::ReplaceObsolete:
        stats.updateStats({static_cast<short>(ProcessingStatsId::MALFORMED_INPUTS), DataProcessingStats::Op::Add, (int)1});
        stats.updateStats({static_cast<short>(ProcessingStatsId::DROPPED_COMPUTATIONS), DataProcessingStats::Op::Add, (int)1});
        break;
      case TimesliceIndex::ActionTaken::Wait:
        break;
    }
  };

  // OUTER LOOP
  //
  // This is the actual outer loop processing input as part of a given
  // timeslice. All the other implementation details are hidden by the lambdas
  auto input = INVALID_INPUT;
  auto timeslice = TimesliceId{TimesliceId::INVALID};
  auto slot = TimesliceSlot{TimesliceSlot::INVALID};
  auto& index = mTimesliceIndex;

  bool needsCleaning = false;
  // First look for matching slots which already have some
  // partial match.
  for (size_t ci = 0; ci < index.size(); ++ci) {
    slot = TimesliceSlot{ci};
    if (!isSlotInLane(slot)) {
      continue;
    }
    if (index.isValid(slot) == false) {
      continue;
    }
    std::tie(input, timeslice) = getInputTimeslice(index.getVariablesForSlot(slot));
    if (input != INVALID_INPUT) {
      break;
    }
  }

  // If we did not find anything, look for slots which
  // are invalid.
  if (input == INVALID_INPUT) {
    for (size_t ci = 0; ci < index.size(); ++ci) {
      slot = TimesliceSlot{ci};
      if (index.isValid(slot) == true) {
        continue;
      }
      if (!isSlotInLane(slot)) {
        continue;
      }
      std::tie(input, timeslice) = getInputTimeslice(index.getVariablesForSlot(slot));
      if (input != INVALID_INPUT) {
        needsCleaning = true;
        break;
      }
    }
  }

  auto& stats = mContext.get<DataProcessingStats>();
  /// If we get a valid result, we can store the message in cache.
  if (input != INVALID_INPUT && TimesliceId::isValid(timeslice) && TimesliceSlot::isValid(slot)) {
    if (needsCleaning) {
      this->pruneCache(slot, onDrop);
      mPruneOps.erase(std::remove_if(mPruneOps.begin(), mPruneOps.end(), [slot](const auto& x) { return x.slot == slot; }), mPruneOps.end());
    }
    size_t saved = saveInSlot(timeslice, input, slot, info);
    if (saved == 0) {
      return RelayChoice{.type = RelayChoice::Type::Dropped, .timeslice = timeslice};
    }
    index.publishSlot(slot);
    index.markAsDirty(slot, true);
    stats.updateStats({static_cast<short>(ProcessingStatsId::RELAYED_MESSAGES), DataProcessingStats::Op::Add, (int)1});
    return RelayChoice{.type = RelayChoice::Type::WillRelay, .timeslice = timeslice};
  }

  /// If not, we find which timeslice we really were looking at
  /// and see if we can prune something from the cache.
  VariableContext pristineContext;
  std::tie(input, timeslice) = getInputTimeslice(pristineContext);

  auto DataHeaderInfo = [&rawHeader]() {
    std::string error;
    // extract header from message model
    const auto* dh = o2::header::get<o2::header::DataHeader*>(rawHeader);
    if (dh) {
      error += fmt::format("{}/{}/{}", dh->dataOrigin, dh->dataDescription, dh->subSpecification);
    } else {
      error += "invalid header";
    }
    return error;
  };

  if (input == INVALID_INPUT) {
    LOG(error) << "Could not match incoming data to any input route: " << DataHeaderInfo();
    stats.updateStats({static_cast<short>(ProcessingStatsId::MALFORMED_INPUTS), DataProcessingStats::Op::Add, (int)1});
    stats.updateStats({static_cast<short>(ProcessingStatsId::DROPPED_INCOMING_MESSAGES), DataProcessingStats::Op::Add, (int)1});
    for (size_t pi = 0; pi < nMessages; ++pi) {
      messages[pi].reset(nullptr);
    }
    return RelayChoice{.type = RelayChoice::Type::Invalid, .timeslice = timeslice};
  }

  if (TimesliceId::isValid(timeslice) == false) {
    LOG(error) << "Could not determine the timeslice for input: " << DataHeaderInfo();
    stats.updateStats({static_cast<short>(ProcessingStatsId::MALFORMED_INPUTS), DataProcessingStats::Op::Add, (int)1});
    stats.updateStats({static_cast<short>(ProcessingStatsId::DROPPED_INCOMING_MESSAGES), DataProcessingStats::Op::Add, (int)1});
    for (size_t pi = 0; pi < nMessages; ++pi) {
      messages[pi].reset(nullptr);
    }
    return RelayChoice{.type = RelayChoice::Type::Invalid, .timeslice = timeslice};
  }

  O2_SIGNPOST_ID_GENERATE(aid, data_relayer);
  TimesliceIndex::ActionTaken action;
  std::tie(action, slot) = index.replaceLRUWith(pristineContext, timeslice);
  uint64_t const* debugTimestamp = std::get_if<uint64_t>(&pristineContext.get(0));
  if (action != TimesliceIndex::ActionTaken::Wait) {
    O2_SIGNPOST_EVENT_EMIT(data_relayer, aid, "saveInSlot",
                           "Slot %zu updated with %zu using action %d, %" PRIu64, slot.index, timeslice.value, (int)action, *debugTimestamp);
  }

  updateStatistics(action);

  switch (action) {
    case TimesliceIndex::ActionTaken::Wait:
      return RelayChoice{.type = RelayChoice::Type::Backpressured, .timeslice = timeslice};
    case TimesliceIndex::ActionTaken::DropObsolete:
      static std::atomic<size_t> obsoleteCount = 0;
      static std::atomic<size_t> mult = 1;
      if ((obsoleteCount++ % (1 * mult)) == 0) {
        LOGP(warning, "Over {} incoming messages are already obsolete, not relaying.", obsoleteCount.load());
        if (obsoleteCount > mult * 10) {
          mult = mult * 10;
        }
      }
      return RelayChoice{.type = RelayChoice::Type::Dropped, .timeslice = timeslice};
    case TimesliceIndex::ActionTaken::DropInvalid:
      LOG(warning) << "Incoming data is invalid, not relaying.";
      stats.updateStats({static_cast<short>(ProcessingStatsId::MALFORMED_INPUTS), DataProcessingStats::Op::Add, (int)1});
      stats.updateStats({static_cast<short>(ProcessingStatsId::DROPPED_INCOMING_MESSAGES), DataProcessingStats::Op::Add, (int)1});
      for (size_t pi = 0; pi < nMessages; ++pi) {
        messages[pi].reset(nullptr);
      }
      return RelayChoice{.type = RelayChoice::Type::Invalid, .timeslice = timeslice};
    case TimesliceIndex::ActionTaken::ReplaceUnused:
    case TimesliceIndex::ActionTaken::ReplaceObsolete:
      // At this point the variables match the new input but the
      // cache still holds the old data, so we prune it.
      this->pruneCache(slot, onDrop);
      mPruneOps.erase(std::remove_if(mPruneOps.begin(), mPruneOps.end(), [slot](const auto& x) { return x.slot == slot; }), mPruneOps.end());
      size_t saved = saveInSlot(timeslice, input, slot, info);
      if (saved == 0) {
        return RelayChoice{.type = RelayChoice::Type::Dropped, .timeslice = timeslice};
      }
      index.publishSlot(slot);
      index.markAsDirty(slot, true);
      return RelayChoice{.type = RelayChoice::Type::WillRelay, .timeslice = timeslice};
  }
  O2_BUILTIN_UNREACHABLE();
}

bool DataRelayer::hasDirtySlots()
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  for (size_t si = 0; si < mTimesliceIndex.size(); ++si) {
    if (mTimesliceIndex.isDirty(TimesliceSlot{si})) {
      return true;
    }
  }
  return false;
}

void DataRelayer::getReadyToProcess(std::vector<DataRelayer::RecordAction>& completed)
{
  LOGP(debug, "DataRelayer::getReadyToProcess");
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);

  // THE STATE
  auto& arenas = mArenas;
  const auto numInputTypes = mDistinctRoutesIndex.size();
  //
  // THE IMPLEMENTATION DETAILS
  //
  // These two are trivial, but in principle the whole loop could be parallelised
  // or vectorised so "completed" could be a thread local variable which needs
  // merging at the end.
  auto updateCompletionResults = [&completed, this](TimesliceSlot li, uint64_t const* timeslice, CompletionPolicy::CompletionOp op) {
    if (timeslice) {
      LOGP(debug, "Doing action {} for slot {} (timeslice: {})", (int)op, li.index, *timeslice);
      completed.emplace_back(RecordAction{li, {*timeslice}, op});
      mTimesliceIndex.markAsPicked(li, true);
    } else {
      LOGP(debug, "No timeslice associated with slot ", li.index);
    }
  };

  // THE OUTER LOOP
  //
  // To determine if a line is complete, we iterate on all the arguments
  // and check if they are ready. We do it this way, because in the end
  // the number of inputs is going to be small and having a more complex
  // structure will probably result in a larger footprint in any case.
  // Also notice that ai == inputsNumber only when we reach the end of the
  // iteration, that means we have found all the required bits.
  //
  // Notice that the only time numInputTypes is 0 is when we are a dummy
  // device created as a source for timers / conditions.
  if (numInputTypes == 0) {
    LOGP(debug, "numInputTypes == 0, returning.");
    return;
  }
  size_t cacheLines = arenas.size();
  int countConsume = 0;
  int countConsumeExisting = 0;
  int countProcess = 0;
  int countDiscard = 0;
  int countWait = 0;
  int notDirty = 0;

  for (int li = cacheLines - 1; li >= 0; --li) {
    TimesliceSlot slot{(size_t)li};
    // We only check the cachelines which have been updated by an incoming
    // message.
    if (mTimesliceIndex.isDirty(slot) == false) {
      notDirty++;
      continue;
    }
    if (!mCompletionPolicy.callbackFull) {
      throw runtime_error_f("Completion police %s has no callback set", mCompletionPolicy.name.c_str());
    }
    auto& partial = arenas[li];
    auto nPartsGetter = [&partial](size_t idx) {
      return partial[idx] | count_parts{};
    };
    auto refCountGetter = [&partial](size_t idx) -> int {
      auto& header = static_cast<const fair::mq::shmem::Message&>(*(partial[idx] | get_header{0}));
      return header.GetRefCount();
    };
    auto indicesGetter = [&partial](size_t idx, DataRefIndices indices) -> DataRef {
      if (!partial[idx].empty()) {
        auto const& headerMsg = partial[idx][indices.headerIdx];
        auto const& payloadMsg = partial[idx][indices.payloadIdx];
        if (headerMsg) {
          return DataRef{nullptr,
                         reinterpret_cast<const char*>(headerMsg->GetData()),
                         payloadMsg ? reinterpret_cast<char const*>(payloadMsg->GetData()) : nullptr,
                         payloadMsg ? payloadMsg->GetSize() : 0};
        }
      }
      return DataRef{};
    };
    auto nextIndicesGetter = [&partial](size_t idx, DataRefIndices current) -> DataRefIndices {
      auto next = partial[idx] | get_next_pair{current};
      return next.headerIdx < partial[idx].size() ? next : DataRefIndices{size_t(-1), size_t(-1)};
    };
    auto payloadGetter = [&partial](size_t idx, DataRefIndices current) -> fair::mq::Message* {
      auto const& msgs = partial[idx];
      if (msgs.size() <= current.payloadIdx || !msgs[current.payloadIdx]) {
        return nullptr;
      }
      return msgs[current.payloadIdx].get();
    };
    InputSpan span{nPartsGetter, refCountGetter, indicesGetter, nextIndicesGetter, payloadGetter, partial.numInputs()};
    CompletionPolicy::CompletionOp action = mCompletionPolicy.callbackFull(span, mInputs, mContext);

    auto& variables = mTimesliceIndex.getVariablesForSlot(slot);
    auto timeslice = std::get_if<uint64_t>(&variables.get(0));
    switch (action) {
      case CompletionPolicy::CompletionOp::Consume:
        countConsume++;
        updateCompletionResults(slot, timeslice, action);
        mTimesliceIndex.markAsDirty(slot, false);
        break;
      case CompletionPolicy::CompletionOp::ConsumeAndRescan:
        // This is just like Consume, but we also mark all slots as dirty
        countConsume++;
        action = CompletionPolicy::CompletionOp::Consume;
        updateCompletionResults(slot, timeslice, action);
        mTimesliceIndex.rescan();
        break;
      case CompletionPolicy::CompletionOp::ConsumeExisting:
        countConsumeExisting++;
        updateCompletionResults(slot, timeslice, action);
        mTimesliceIndex.markAsDirty(slot, false);
        break;
      case CompletionPolicy::CompletionOp::Process:
        countProcess++;
        updateCompletionResults(slot, timeslice, action);
        mTimesliceIndex.markAsDirty(slot, false);
        break;
      case CompletionPolicy::CompletionOp::Discard:
        countDiscard++;
        updateCompletionResults(slot, timeslice, action);
        mTimesliceIndex.markAsDirty(slot, false);
        break;
      case CompletionPolicy::CompletionOp::Retry:
        countWait++;
        mTimesliceIndex.markAsDirty(slot, true);
        action = CompletionPolicy::CompletionOp::Wait;
        break;
      case CompletionPolicy::CompletionOp::Wait:
        countWait++;
        mTimesliceIndex.markAsDirty(slot, false);
        break;
    }
  }
  // The slots were visited in index order, which says nothing about time. When
  // more than one is ready at once -- with a thread pool, whatever arrived while
  // a task ran -- hand them out oldest first, as they would have come one by one.
  std::stable_sort(completed.begin(), completed.end(), [](RecordAction const& a, RecordAction const& b) {
    return a.timeslice.value < b.timeslice.value;
  });
  mTimesliceIndex.updateOldestPossibleOutput(false);
  LOGP(debug, "DataRelayer::getReadyToProcess results notDirty:{}, consume:{}, consumeExisting:{}, process:{}, discard:{}, wait:{}",
       notDirty, countConsume, countConsumeExisting, countProcess,
       countDiscard, countWait);
}

void DataRelayer::updateCacheStatus(TimesliceSlot slot, CacheEntryStatus oldStatus, CacheEntryStatus newStatus)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  const auto numInputTypes = mDistinctRoutesIndex.size();

  auto markInputDone = [&cachedStateMetrics = mCachedStateMetrics,
                        &numInputTypes](TimesliceSlot s, size_t arg, CacheEntryStatus oldStatus, CacheEntryStatus newStatus) {
    auto cacheId = s.index * numInputTypes + arg;
    if (cachedStateMetrics[cacheId] == oldStatus) {
      cachedStateMetrics[cacheId] = newStatus;
    }
  };

  for (size_t ai = 0, ae = numInputTypes; ai != ae; ++ai) {
    markInputDone(slot, ai, oldStatus, newStatus);
  }
}

SlotArena DataRelayer::completeSlot(TimesliceSlot slot, CompletionPolicy::CompletionOp op)
{
  switch (op) {
    case CompletionPolicy::CompletionOp::Consume:
    case CompletionPolicy::CompletionOp::Discard:
      // Nothing more is expected for this timeslice, so the slot goes back to
      // the pool empty.
      return consumeAllInputsForTimeslice(slot);
    default:
      // Process and friends look again as more data arrives, so the slot keeps
      // its headers and stays valid.
      return consumeExistingInputsForTimeslice(slot);
  }
}

SlotArena DataRelayer::consumeAllInputsForTimeslice(TimesliceSlot slot)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  const auto numInputTypes = mDistinctRoutesIndex.size();
  for (size_t ai = 0; ai < numInputTypes; ++ai) {
    mCachedStateMetrics[slot.index * numInputTypes + ai] = CacheEntryStatus::RUNNING;
  }
  // Hand the whole arena to the caller and leave a fresh one behind. The slot
  // is invalidated so relay() can refill it straight away, and because the
  // caller owns the storage outright nothing here can invalidate it.
  SlotArena consumed = std::move(mArenas[slot.index]);
  mArenas[slot.index].resize(numInputTypes);
  // The slot's next timeslice most likely brings as many messages: one allocation now, none while relaying.
  mArenas[slot.index].messages.reserve(consumed.arenaSize());
  mTimesliceIndex.markAsInvalid(slot);
  mTimesliceIndex.markAsPicked(slot, false);
  return consumed;
}

SlotArena DataRelayer::consumeExistingInputsForTimeslice(TimesliceSlot slot)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  mTimesliceIndex.markAsPicked(slot, false);

  const auto numInputTypes = mDistinctRoutesIndex.size();
  // The slot keeps its data, so the headers are copied and only the payloads
  // are moved out, exactly as before. The caller owns the returned arena.
  SlotArena copied(numInputTypes);
  auto& arena = mArenas[slot.index];
  for (size_t arg = 0; arg < numInputTypes; ++arg) {
    mCachedStateMetrics[slot.index * numInputTypes + arg] = CacheEntryStatus::RUNNING;
    auto cell = arena.cell(arg);
    auto appender = copied.prepareAppend(arg);
    for (size_t pi = 0; pi < (cell | count_parts{}); pi++) {
      auto& header = cell | get_header{pi};
      auto&& newHeader = header->GetTransport()->CreateMessage();
      newHeader->Copy(*header);
      appender.push_back(std::move(newHeader));
      for (size_t ppi = 0; ppi < (cell | get_num_payloads{pi}); ++ppi) {
        appender.push_back(std::move(cell | get_payload{pi, ppi}));
      }
    }
    appender.finish();
  }
  return copied;
}

void DataRelayer::clear()
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);

  // What is still here was never processed: say so rather than lose it silently,
  // once per slot. Payloads a Process already handed out do not count. Online a
  // run only ends with a stop, which may cut data in flight.
  auto oldest = mTimesliceIndex.getOldestPossibleInput();
  auto* oldestChannel = oldest.channel.value != ChannelIndex::INVALID ? mTimesliceIndex.getChannelInfo(oldest.channel).channel : nullptr;
  for (size_t si = 0; mCompletionPolicy.name != "internal-dpl-injected-dummy-sink" && si < mArenas.size(); ++si) {
    std::vector<std::string> present, missing;
    bool unprocessed = false;
    for (size_t mi = 0; mTimesliceIndex.isValid({si}) && mi < mInputs.size(); ++mi) {
      auto cell = mArenas[si].cell(mi);
      if (mInputs[mi].lifetime == Lifetime::Timer || (mInputs[mi].lifetime == Lifetime::Condition && !cell.empty())) {
        continue;
      } else if (cell.empty()) {
        missing.push_back(fmt::format("{} ({})", DataSpecUtils::describe(mInputs[mi]), mInputs[mi].lifetime));
        continue;
      }
      present.push_back(DataSpecUtils::describe(mInputs[mi]));
      for (size_t pi = 0; pi < (cell | count_parts{}); ++pi) {
        unprocessed |= (cell | get_payload{pi, 0}) != nullptr;
      }
    }
    if (unprocessed) {
      auto msg = fmt::format("Dropping timeslice {} in slot {}: it was never processed. Missing: {}. Present: {}. Oldest possible input: {} (channel {}).",
                             VariableContextHelpers::getTimeslice(mTimesliceIndex.getVariablesForSlot({si})).value, si, fmt::join(missing, ", "), fmt::join(present, ", "),
                             oldest.timeslice.value, oldestChannel ? oldestChannel->GetName() : "none");
      if (DefaultsHelpers::onlineDeploymentMode()) {
        LOGP(info, "Stop transition requested. {}", msg);
      } else {
        LOGP(warning, "{}", msg);
      }
    }
  }
  mPruneOps.clear();
  for (auto& arena : mArenas) {
    arena.clear();
  }
  for (size_t s = 0; s < mTimesliceIndex.size(); ++s) {
    mTimesliceIndex.markAsInvalid(TimesliceSlot{s});
    mTimesliceIndex.markAsPicked(TimesliceSlot{s}, false);
  }
}

size_t
  DataRelayer::getParallelTimeslices() const
{
  return mArenas.size();
}

/// Tune the maximum number of in flight timeslices this can handle.
/// Notice that in case we have time pipelining we need to count
/// the actual number of different types, without taking into account
/// the time pipelining.
void DataRelayer::setPipelineLength(size_t s)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);

  mTimesliceIndex.resize(s);
  mVariableContextes.resize(s);
  publishMetrics();
}

void DataRelayer::publishMetrics()
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);

  auto numInputTypes = mDistinctRoutesIndex.size();
  // FIXME: many of the DataRelayer function rely on allocated cache, so its
  // maybe misleading to have the allocation in a function primarily for
  // metrics publishing, do better in setPipelineLength?
  mArenas.resize(mTimesliceIndex.size());
  for (auto& arena : mArenas) {
    arena.resize(numInputTypes);
  }
  auto& states = mContext.get<DataProcessingStates>();

  mCachedStateMetrics.resize(numInputTypes * mTimesliceIndex.size());

  // There is maximum 16 variables available. We keep them row-wise so that
  // that we can take mod 16 of the index to understand which variable we
  // are talking about.
  for (size_t i = 0; i < mVariableContextes.size(); ++i) {
    states.registerState(DataProcessingStates::StateSpec{
      .name = fmt::format("matcher_variables/{}", i),
      .stateId = static_cast<short>((short)(ProcessingStateId::CONTEXT_VARIABLES_BASE) + i),
      .minPublishInterval = 500, // if we publish too often we flood the GUI and we are not able to read it in any case
      .sendInitialValue = true,
      .defaultEnabled = mContext.get<DriverConfig const>().driverHasGUI,
    });
  }

  for (int ci = 0; ci < mTimesliceIndex.size(); ci++) {
    states.registerState(DataProcessingStates::StateSpec{
      .name = fmt::format("data_relayer/{}", ci),
      .stateId = static_cast<short>((short)(ProcessingStateId::DATA_RELAYER_BASE) + (short)ci),
      .minPublishInterval = 800, // if we publish too often we flood the GUI and we are not able to read it in any case
      .sendInitialValue = true,
      .defaultEnabled = mContext.get<DriverConfig const>().driverHasGUI,
    });
  }
}

uint32_t DataRelayer::getFirstTFOrbitForSlot(TimesliceSlot slot)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  return VariableContextHelpers::getFirstTFOrbit(mTimesliceIndex.getVariablesForSlot(slot));
}

uint32_t DataRelayer::getFirstTFCounterForSlot(TimesliceSlot slot)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  return VariableContextHelpers::getFirstTFCounter(mTimesliceIndex.getVariablesForSlot(slot));
}

uint32_t DataRelayer::getRunNumberForSlot(TimesliceSlot slot)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  return VariableContextHelpers::getRunNumber(mTimesliceIndex.getVariablesForSlot(slot));
}

uint64_t DataRelayer::getCreationTimeForSlot(TimesliceSlot slot)
{
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  return VariableContextHelpers::getCreationTime(mTimesliceIndex.getVariablesForSlot(slot));
}

void DataRelayer::sendContextState()
{
  if (!mContext.get<DriverConfig const>().driverHasGUI) {
    return;
  }
  std::scoped_lock<O2_LOCKABLE(std::recursive_mutex)> lock(mMutex);
  auto& states = mContext.get<DataProcessingStates>();
  for (size_t ci = 0; ci < mTimesliceIndex.size(); ++ci) {
    auto slot = TimesliceSlot{ci};
    sendVariableContextMetrics(mTimesliceIndex.getPublishedVariablesForSlot(slot), slot,
                               states);
  }
  char relayerSlotState[1024];
  // The number of timeslices is encoded in each state
  // We serialise the state of a Timeslot in a given state.
  int written = snprintf(relayerSlotState, 1024, "%d ", (int)mTimesliceIndex.size());
  char* buffer = relayerSlotState + written;
  for (size_t ci = 0; ci < mTimesliceIndex.size(); ++ci) {
    for (size_t si = 0; si < mDistinctRoutesIndex.size(); ++si) {
      int index = ci * mDistinctRoutesIndex.size() + si;
      int value = static_cast<int>(mCachedStateMetrics[index]);
      buffer[si] = value + '0';
      // Anything which is done is actually already empty,
      // so after we report it we mark it as such.
      if (mCachedStateMetrics[index] == CacheEntryStatus::DONE) {
        mCachedStateMetrics[index] = CacheEntryStatus::EMPTY;
      }
    }
    buffer[mDistinctRoutesIndex.size()] = '\0';
    auto size = (int)(buffer - relayerSlotState + mDistinctRoutesIndex.size());
    states.updateState({.id = short((int)ProcessingStateId::DATA_RELAYER_BASE + ci), .size = size, .data = relayerSlotState});
  }
}

} // namespace o2::framework

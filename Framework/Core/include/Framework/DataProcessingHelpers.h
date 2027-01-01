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
#ifndef O2_FRAMEWORK_DATAPROCESSINGHELPERS_H_
#define O2_FRAMEWORK_DATAPROCESSINGHELPERS_H_

#include <cstddef>
#include "Framework/TimesliceSlot.h"
#include "Framework/TimesliceIndex.h"
#include "Framework/OutboundQueue.h"
#include "Framework/SlotArena.h"
#include <fairmq/FwdDecls.h>
#include <fairmq/Message.h>
#include <vector>
#include <span>
#include <string_view>

namespace o2::framework
{
struct ServiceRegistryRef;
struct ForwardChannelInfo;
struct ForwardChannelState;
struct OutputChannelInfo;
struct OutputChannelSpec;
struct OutputChannelState;
struct ProcessingPolicies;
struct DeviceSpec;
struct FairMQDeviceProxy;
struct ChannelIndex;
struct InputChannelInfo;
enum struct StreamingState;
enum struct TransitionHandlingState;

/// Generic helpers for DataProcessing releated functions.
struct DataProcessingHelpers {
  /// Send EndOfStream message to a given channel
  /// @param device the fair::mq::Device which needs to send the EndOfStream message
  /// @param channel the OutputChannelSpec of the channel which needs to be signaled
  ///        for EndOfStream
  static void sendEndOfStream(ServiceRegistryRef const& ref, OutputChannelSpec const& channel);
  /// @returns true if we did send the oldest possible timeslice message, false otherwise.
  static bool sendOldestPossibleTimeframe(ServiceRegistryRef const& ref, ForwardChannelInfo const& info, ForwardChannelState& state, size_t timeslice);
  /// @returns true if we did send the oldest possible timeslice message, false otherwise.
  static bool sendOldestPossibleTimeframe(ServiceRegistryRef const& ref, OutputChannelInfo const& info, OutputChannelState& state, size_t timeslice);
  /// Broadcast the oldest possible timeslice to all channels in output
  static void broadcastOldestPossibleTimeslice(ServiceRegistryRef const& ref, size_t timeslice);
  /// An ordered consumer skips the timeslices from @a from to @a to, excluded: report them as dropped.
  static void skipTimeslices(ServiceRegistryRef const& ref, int64_t from, int64_t to);
  /// An ordered consumer consumes @a timeslice: report what was skipped before in the same source lane.
  static void consumeTimeslice(ServiceRegistryRef const& ref, int64_t timeslice);
  /// change the device StreamingState to newState
  static void switchState(ServiceRegistryRef const& ref, StreamingState newState);
  /// check if spec is a source devide
  static bool hasOnlyGenerated(DeviceSpec const& spec);
  /// starts the EoS timers and returns the new TransitionHandlingState in case as new state is requested
  static TransitionHandlingState updateStateTransition(ServiceRegistryRef const& ref, ProcessingPolicies const& policies);
  /// Helper to route messages for forwarding
  static std::vector<fair::mq::Parts> routeForwardedMessageSet(FairMQDeviceProxy& proxy, SlotArena& currentSetOfInputs,
                                                               bool copy, bool consume);
  /// Helper to route messages for forwarding
  static void routeForwardedMessages(FairMQDeviceProxy& proxy, std::span<fair::mq::MessagePtr> currentSetOfInputs, std::vector<fair::mq::Parts>& forwardedParts,
                                     bool copy, bool consume);

  /// Queue parts to go out through a channel. Drains first if the queue is
  /// full, which is safe as long as the caller is the thread which drains.
  static void queueOutbound(ServiceRegistryRef ref, fair::mq::Parts& parts, OutboundItem what);
  /// Hand everything queued to its channel, in the order it was queued.
  static void drainOutbound(ServiceRegistryRef ref);

  /// Find the edges between the data processors of a device which runs several.
  static void initInProcessEdges(ServiceRegistryRef ref);
  /// Drop whatever is still on its way through them.
  static void clearInProcessEdges(ServiceRegistryRef ref);
  /// Hand @a parts over to the data processor of the device which receives on
  /// @a channel. Never waits: what its inbox cannot take is parked, in order.
  /// @returns false, leaving @a parts alone, if @a channel is not such an edge.
  static bool sendInProcess(ServiceRegistryRef ref, std::string_view channel, fair::mq::Parts& parts);
  /// On the loop: move what was handed over to @a info into its parts, as a
  /// receive from its channel would. @returns whether anything moved.
  static bool receiveInProcess(ServiceRegistryRef ref, InputChannelInfo& info);
  /// Whether something @a dataProcessorId sent in process is still parked, so
  /// that it should not run until its receiver catches up.
  static bool inProcessBlocked(ServiceRegistryRef ref, short dataProcessorId);

  static void cleanForwardedMessages(std::span<fair::mq::MessagePtr> currentSetOfInputs, bool consume);
};
} // namespace o2::framework
#endif // O2_FRAMEWORK_DATAPROCESSINGHELPERS_H_

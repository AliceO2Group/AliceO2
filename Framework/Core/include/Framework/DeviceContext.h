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

/// Context associated to a device. In principle
/// multiple DataProcessors can run on a Device (even if we
/// do not do it for now).
#ifndef O2_FRAMEWORK_DEVICECONTEXT_H_
#define O2_FRAMEWORK_DEVICECONTEXT_H_

#include "Framework/OutboundQueue.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

typedef struct uv_timer_s uv_timer_t;
typedef struct uv_signal_s uv_signal_t;
typedef struct x9_inbox_internal x9_inbox;

namespace o2::framework
{
struct ComputingQuotaStats;
struct ProcessingPolicies;

/// An edge between two data processors of the device. What is sent on it is
/// handed over in process (DataProcessingHelpers::sendInProcess) rather than
/// through its channel, whose only reader would be this device's own loop.
struct InProcessEdge {
  ~InProcessEdge();
  /// The output channel, as the sending data processor names it.
  std::string channel;
  /// Its receiving end, in DeviceState::inputChannelInfos.
  int input = -1;
  /// Bit k set: data processor k sends on it.
  uint64_t senders = 0;
  /// Handed over (one fair::mq::Parts* each), not yet received by the loop.
  x9_inbox* inbox = nullptr;
  /// What did not fit in the inbox, in the order it was sent. It goes into
  /// the inbox before anything sent later. Under mutex.
  std::deque<fair::mq::Parts*> parked;
  std::mutex mutex;
};

/// Stucture which holds the whole runtime context
/// of a running device which is not stored as
/// a standalone object in the service registry.
struct DeviceContext {
  ComputingQuotaStats* quotaStats = nullptr;
  uv_timer_t* gracePeriodTimer = nullptr;
  uv_timer_t* dataProcessingGracePeriodTimer = nullptr;
  uv_signal_t* sigusr1Handle = nullptr;
  int expectedRegionCallbacks = 0;
  int exitTransitionTimeout = 0;
  int dataProcessingTimeout = 0;
  ProcessingPolicies& processingPolicies;
  /// Everything on its way to a channel. Per device, because the channels are:
  /// data processors sharing a device share their outbound ordering. Held by
  /// pointer so DeviceContext stays movable, which its construction relies on.
  std::unique_ptr<OutboundQueue> outbound;
  /// The edges between data processors of the device, when it runs several.
  std::vector<std::unique_ptr<InProcessEdge>> inProcessEdges;
};

} // namespace o2::framework
#endif // O2_FRAMEWORK_DEVICECONTEXT_H_

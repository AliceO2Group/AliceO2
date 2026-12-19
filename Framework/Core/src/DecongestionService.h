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

#ifndef O2_FRAMEWORK_DECONGESTIONSERVICE_H_
#define O2_FRAMEWORK_DECONGESTIONSERVICE_H_
#include "Framework/AsyncQueue.h"
#include <mutex>
#include <vector>

namespace o2::framework
{
class ServiceRegistryRef;

struct DecongestionService {
  /// Wether we are a source in the processing chain
  bool isFirstInTopology = true;
  /// do not advertise/forward DomainInfoHeader from this device
  bool suppressDomainInfo = false;
  /// The last timeslice which the ExpirationHandler::Creator callback
  /// created. This can be used to skip dummy iterations.
  size_t nextEnumerationTimeslice = 0;
  /// Flag to indicate that we rewinded the nextExnumerationTimeslice.
  /// The rewinded value must be checked when sending the oldestPossible.
  bool nextEnumerationTimesliceRewinded = false;
  /// Last timeslice we communicated. Notice this should never go backwards.
  int64_t lastTimeslice = 0;
  /// The next timeslice we should consume, when running in order,
  /// using an ordered completion policy.
  int64_t nextTimeslice = 0;
  /// Held to read or move nextTimeslice and pendingGaps, which the ordered completion
  /// policy moves on a pool thread while the loop moves them past what upstream made old.
  std::mutex nextTimesliceMutex;
  /// The oldest timeslice skipped by an ordered consumer and not reported yet, per source lane, -1 if none
  /// (see DataProcessingHelpers::skipTimeslices).
  std::vector<int64_t> pendingGaps;
  /// Ordered completion policy is active.
  bool orderedCompletionPolicyActive = false;
  /// consumeWhenPastOldestPossibleTimeframe completion policy is active.
  bool consumeWhenPastOldestPossibleTimeframeActive = false;
  // Task to enqueue the oldest possible timeslice propagation
  // at the end of any processing chain.
  o2::framework::AsyncTaskId oldestPossibleTimesliceTask = {0};

  /// With an ordered completion policy, consume from @a timeslice on, as nothing older can come any more.
  /// @return whether the next timeslice moved.
  static bool advanceNextTimeslice(ServiceRegistryRef ref, int64_t timeslice);
};
} // namespace o2::framework
#endif

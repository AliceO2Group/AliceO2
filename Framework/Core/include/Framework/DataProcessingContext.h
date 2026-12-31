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
#ifndef O2_FRAMEWORK_DATAPROCESSORCONTEXT_H_
#define O2_FRAMEWORK_DATAPROCESSORCONTEXT_H_

#include "Framework/CompletedSlots.h"
#include "Framework/DataRelayer.h"
#include "Framework/AlgorithmSpec.h"
#include <atomic>
#include <functional>
#include <mutex>

namespace o2::framework
{

struct DeviceContext;
struct ServiceRegistry;
struct DataAllocator;
struct DataProcessorSpec;

enum struct ForwardPolicy {
  AtInjection,
  AtCompletionPolicySatisified,
  AfterProcessing
};

struct DataProcessorContext {
  DataProcessorContext(DataProcessorContext const&) = delete;
  DataProcessorContext() = default;

  std::atomic<bool> allDone = false;
  /// Whether its end of stream was handled, when the device runs several
  /// data processors and they end one after the other.
  bool endOfStreamDone = false;
  /// Set by ControlService when the device runs several data processors and this
  /// one asked for its end of stream, which is not about the others.
  std::atomic<bool> endOfStreamRequested = false;
  /// Same, when it is ready to quit: what it still receives is not processed.
  std::atomic<bool> quitRequested = false;
  /// Latest run number we processed globally for this DataProcessor.
  int64_t lastRunNumberProcessed = -1;

  // These are pointers to the one owned by the DataProcessingDevice
  // but they are fully reentrant / thread safe and therefore can
  // be accessed without a lock.

  // FIXME: move stuff here from the list below... ;-)
  ServiceRegistry* registry = nullptr;
  /// Slots which passed the completion policy, on their way to whoever runs the
  /// task. One per data processor rather than one per device: a slow processor
  /// then fills its own queue and stops completing its own slots, instead of
  /// taking room from the others sharing the device.
  CompletedSlots completedSlots{completedSlotsCapacity()};
  /// Held while a slot goes through completedSlots and straight back out. Every
  /// stream of this processor dispatches into the same queue, so without it one
  /// stream could pop the arena another has just pushed and run it as its own.
  std::mutex completedSlotsMutex;
  /// Held by tryDispatchComputation from picking what is ready to the end of the
  /// callbacks, so that a processor never runs its callbacks on two threads at
  /// once, and runs them in the order they were picked.
  std::mutex dispatchMutex;
  /// Held as well when the device runs other data processors and they are not
  /// all labelled thread-safe, so that only one of them runs its callbacks at a
  /// time. Null otherwise.
  std::mutex* sharedDispatchMutex = nullptr;
  std::vector<ExpirationHandler> expirationHandlers;
  AlgorithmSpec::InitCallback init;
  AlgorithmSpec::ProcessCallback statefulProcess;
  AlgorithmSpec::ProcessCallback statelessProcess;
  AlgorithmSpec::ErrorCallback error = nullptr;
  AlgorithmSpec::InitErrorCallback initError = nullptr;

  DataProcessorSpec* spec = nullptr; /// Invoke callbacks to be executed in PreRun(), before the User Start callbacks

  /// Invoke callbacks to be executed before starting the processing loop
  void preStartCallbacks(ServiceRegistryRef);
  /// Invoke callbacks to be executed before every process method invokation
  void preProcessingCallbacks(ProcessingContext&);
  /// Invoke callbacks to be executed after the outputs have been created
  /// by the processing, but before the post processing callbacks.
  void finaliseOutputsCallbacks(ProcessingContext&);
  /// Invoke callbacks to be executed after every process method invokation
  void postProcessingCallbacks(ProcessingContext&);
  /// Invoke callbacks to be executed before every dangling check
  void preDanglingCallbacks(DanglingContext&);
  /// Invoke callbacks to be executed after every dangling check
  void postDanglingCallbacks(DanglingContext&);
  /// Invoke callbacks to be executed before every EOS user callback invokation
  void preEOSCallbacks(EndOfStreamContext&);
  /// Invoke callbacks to be executed after every EOS user callback invokation
  void postEOSCallbacks(EndOfStreamContext&);
  /// Invoke callbacks to monitor inputs after dispatching, regardless of them
  /// being discarded, consumed or processed.
  void postDispatchingCallbacks(ProcessingContext&);
  /// Callback invoked after the late forwarding has been done
  void postForwardingCallbacks(ProcessingContext&);

  /// Invoke callbacks on stop.
  void postStopCallbacks(ServiceRegistryRef);

  /// Invoke callbacks before we enter the event loop
  void preLoopCallbacks(ServiceRegistryRef);

  /// Invoke callbacks on exit.
  /// Note how this is a static helper because otherwise we would need to
  /// handle differently the deletion of the DataProcessingContext itself.
  static void preExitCallbacks(std::vector<ServiceExitHandle>, ServiceRegistryRef);

  /// Invoke whenever we get a new DomainInfo message
  void domainInfoUpdatedCallback(ServiceRegistryRef, size_t oldestPossibleTimeslice, ChannelIndex channelIndex);

  /// Invoke before sending messages @a parts on a channel @a channelindex
  void preSendingMessagesCallbacks(ServiceRegistryRef, fair::mq::Parts& parts, ChannelIndex channelindex);

  /// Callback for services to be executed before every processing.
  /// The callback MUST BE REENTRANT and threadsafe.
  mutable std::vector<ServiceProcessingHandle> preProcessingHandlers;
  /// Callback for services to be executed after every processing.
  /// The callback MUST BE REENTRANT and threadsafe.
  mutable std::vector<ServiceProcessingHandle> finaliseOutputsHandles;
  /// Callback for services to be executed after every processing.
  /// The callback MUST BE REENTRANT and threadsafe.
  mutable std::vector<ServiceProcessingHandle> postProcessingHandlers;
  /// Callbacks for services to be executed before every dangling check
  mutable std::vector<ServiceDanglingHandle> preDanglingHandles;
  /// Callbacks for services to be executed after every dangling check
  mutable std::vector<ServiceDanglingHandle> postDanglingHandles;
  /// Callbacks for services to be executed before every EOS user callback invokation
  mutable std::vector<ServiceEOSHandle> preEOSHandles;
  /// Callbacks for services to be executed after every EOS user callback invokation
  mutable std::vector<ServiceEOSHandle> postEOSHandles;
  /// Callbacks for services to be executed after every dispatching
  mutable std::vector<ServiceDispatchingHandle> postDispatchingHandles;
  /// Callbacks for services to be executed after every dispatching
  mutable std::vector<ServiceForwardingHandle> postForwardingHandles;
  /// Callbacks for services to be executed before Start
  mutable std::vector<ServiceStartHandle> preStartHandles;
  /// Callbacks for services to be executed on the Stop transition
  mutable std::vector<ServiceStopHandle> postStopHandles;
  /// Callbacks for services to be executed on exit
  mutable std::vector<ServiceExitHandle> preExitHandles;
  /// Callbacks for services to be executed on exit
  mutable std::vector<ServiceDomainInfoHandle> domainInfoHandles;
  /// Callbacks for services to be executed before sending messages
  mutable std::vector<ServicePreSendingMessagesHandle> preSendingMessagesHandles;
  /// Callbacks for services to be executed before we enter the event loop
  mutable std::vector<ServicePreLoopHandle> preLoopHandles;

  /// Wether or not the associated DataProcessor can forward things early
  ForwardPolicy forwardPolicy = ForwardPolicy::AtInjection;
  bool isSink = false;
  bool balancingInputs = true;

  std::function<void(o2::framework::RuntimeErrorRef e, InputRecord& record)> errorHandling;
  std::function<void(o2::framework::RuntimeErrorRef e)> initErrorHandling;
};

} // namespace o2::framework
#endif // O2_FRAMEWORK_DATAPROCESSINGCONTEXT_H_

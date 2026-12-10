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

/// @file   GPUWorkflowPipeline.cxx
/// @author David Rohr

#include "GPUWorkflow/GPUWorkflowSpec.h"
#include "GPUO2InterfaceConfiguration.h"
#include "GPUO2Interface.h"
#include "GPUDataTypesIO.h"
#include "GPUSettings.h"
#include "GPUWorkflowInternal.h"

#include "Framework/Logger.h"
#include "Framework/RawDeviceService.h"
#include "Framework/CallbackService.h"
#include "Framework/DeviceState.h"

#include <fairmq/Device.h>
#include <fairmq/Channel.h>
#include <fairmq/States.h>
#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

using namespace o2::framework;
using namespace o2::header;
using namespace o2::gpu;
using namespace o2::base;
using namespace o2::dataformats;
using namespace o2::gpu::gpurecoworkflow_internals;

namespace o2::gpu
{

static const std::string GPURecoWorkflowSpec_FMQCallbackKey = "GPURecoWorkflowSpec_FMQCallbackKey";

struct pipelinePrepareMessage {
  static constexpr size_t MAGIC_WORD = 0X8473957353424134;
  size_t magicWord = MAGIC_WORD;
  DataProcessingHeader::StartTime timeSliceId;
  GPUSettingsTF tfSettings;
  size_t pointerCounts[GPUTrackingInOutZS::NSECTORS][GPUTrackingInOutZS::NENDPOINTS];
  size_t pointersTotal;
  bool flagEndOfStream;
};

void GPURecoWorkflowSpec::initPipeline(o2::framework::InitContext& ic)
{
  if (mSpecConfig.enableDoublePipeline == 1) {
    mPipeline->fmqDevice = ic.services().get<RawDeviceService>().device();
    mPipeline->fmqDevice->SubscribeToStateChange(GPURecoWorkflowSpec_FMQCallbackKey, [this](fair::mq::State s) { receiveFMQStateCallback(s); });
    mPolicyOrder = [this](o2::framework::DataProcessingHeader::StartTime timeslice) {
      std::unique_lock lk(mPipeline->completionPolicyMutex);
      mPipeline->completionPolicyNotify.wait(lk, [pipeline = mPipeline.get()] { return pipeline->pipelineSenderTerminating || !pipeline->completionPolicyQueue.empty(); });
      return !mPipeline->completionPolicyQueue.empty() && mPipeline->completionPolicyQueue.front() == timeslice;
    };
    auto* deviceState = &ic.services().get<DeviceState>();
    ic.services().get<CallbackService>().set<CallbackService::Id::ClockTick>([this, deviceState]() {
      const bool expired = deviceState->allowedProcessing == DeviceState::CalibrationOnly;
      if (expired != mPipeline->dataProcessingExpired) {
        {
          std::lock_guard lk(mPipeline->mayInjectMutex);
          mPipeline->dataProcessingExpired = expired;
        }
        mPipeline->mayInjectCondition.notify_all();
      }
    });
    mPipeline->receiveThread = std::thread([this]() { RunReceiveThread(); });
    for (uint32_t i = 0; i < mPipeline->workers.size(); i++) {
      mPipeline->workers[i].thread = std::thread([this, i]() { RunWorkerThread(i); });
    }
  }
}

void GPURecoWorkflowSpec::RunWorkerThread(int32_t id)
{
  LOG(debug) << "Running pipeline worker " << id;
  auto& workerContext = mPipeline->workers[id];
  while (!mPipeline->shouldTerminate) {
    GPURecoWorkflow_QueueObject* context;
    {
      std::unique_lock lk(workerContext.inputQueueMutex);
      workerContext.inputQueueNotify.wait(lk, [this, &workerContext]() { return mPipeline->shouldTerminate || !workerContext.inputQueue.empty(); });
      if (workerContext.inputQueue.empty()) {
        break;
      }
      context = workerContext.inputQueue.front();
      workerContext.inputQueue.pop();
    }
    context->jobThreadIndex = id;
    try {
      context->jobReturnValue = runMain(nullptr, context->jobPtrs, context->jobOutputRegions, id, context->jobInputUpdateCallback.get());
    } catch (...) {
      context->jobException = std::current_exception();
      context->jobReturnValue = 1;
    }
    {
      std::lock_guard lk(context->jobFinishedMutex);
      context->jobFinished = true;
    }
    context->jobFinishedNotify.notify_one();
  }
}

void GPURecoWorkflowSpec::enqueuePipelinedJob(GPUTrackingInOutPointers* ptrs, GPUInterfaceOutputs* outputRegions, GPURecoWorkflow_QueueObject* context, bool inputFinal)
{
  {
    std::unique_lock lk(mPipeline->mayInjectMutex);
    mPipeline->mayInjectCondition.wait(lk, [this, context, inputFinal]() { return mPipeline->shouldTerminate || (!inputFinal && mPipeline->dataProcessingExpired) || (mPipeline->mayInject && mPipeline->mayInjectTFId == context->mTFId); });
    if (mPipeline->shouldTerminate || (!inputFinal && mPipeline->dataProcessingExpired)) {
      return;
    }
    mPipeline->mayInjectTFId = mPipeline->mayInjectTFId + 1;
    mPipeline->mayInject = false;
  }
  context->jobSubmitted = true;
  context->jobInputFinal = inputFinal;
  context->jobPtrs = ptrs;
  context->jobOutputRegions = outputRegions;

  context->jobInputUpdateCallback = std::make_unique<GPUInterfaceInputUpdate>();

  if (!inputFinal) {
    context->jobInputUpdateCallback->callback = [context, this](GPUTrackingInOutPointers*& data, GPUInterfaceOutputs*& outputs) -> int32_t {
      std::unique_lock lk(context->jobInputFinalMutex);
      context->jobInputFinalNotify.wait(lk, [context, this]() { return context->jobInputFinal || mPipeline->pipelineAbort; });
      if (mPipeline->pipelineAbort) {
        return 1;
      }
      data = context->jobPtrs;
      outputs = context->jobOutputRegions;
      return 0;
    };
  }
  context->jobInputUpdateCallback->notifyCallback = [this]() {
    {
      std::lock_guard lk(mPipeline->mayInjectMutex);
      mPipeline->mayInject = true;
    }
    mPipeline->mayInjectCondition.notify_one();
  };

  mNextThreadIndex = (mNextThreadIndex + 1) % mPipeline->workers.size();

  {
    std::lock_guard lk(mPipeline->workers[mNextThreadIndex].inputQueueMutex);
    mPipeline->workers[mNextThreadIndex].inputQueue.emplace(context);
  }
  mPipeline->workers[mNextThreadIndex].inputQueueNotify.notify_one();
}

void GPURecoWorkflowSpec::finalizeInputPipelinedJob(GPUTrackingInOutPointers* ptrs, GPUInterfaceOutputs* outputRegions, GPURecoWorkflow_QueueObject* context)
{
  {
    std::lock_guard lk(context->jobInputFinalMutex);
    context->jobPtrs = ptrs;
    context->jobOutputRegions = outputRegions;
    context->jobInputFinal = true;
  }
  context->jobInputFinalNotify.notify_one();
}

int32_t GPURecoWorkflowSpec::handlePipeline(ProcessingContext& pc, GPUTrackingInOutPointers& ptrs, GPURecoWorkflowSpec_TPCZSBuffers& tpcZSmeta, o2::gpu::GPUTrackingInOutZS& tpcZS, std::unique_ptr<GPURecoWorkflow_QueueObject>& context)
{
  {
    std::lock_guard lk(mPipeline->stateMutex);
    mPipeline->runStarted = true;
  }
  mPipeline->stateNotify.notify_all();

  auto* device = pc.services().get<RawDeviceService>().device();
  const auto& tinfo = pc.services().get<o2::framework::TimingInfo>();
  if (mSpecConfig.enableDoublePipeline == 1) {
    std::unique_lock lk(mPipeline->queueMutex);
    mPipeline->queueNotify.wait(lk, [this] { return !mPipeline->pipelineQueue.empty(); });
    context = std::move(mPipeline->pipelineQueue.front());
    mPipeline->pipelineQueue.pop();
    lk.unlock();

    if (context->timeSliceId != tinfo.timeslice) {
      LOG(fatal) << "Prepare message for incorrect time frame received, time frames seem out of sync";
    }

    tpcZSmeta = std::move(context->tpcZSmeta);
    tpcZS = context->tpcZS;
    ptrs.tpcZS = &tpcZS;

    {
      std::lock_guard lk(mPipeline->completionPolicyMutex);
      if (mPipeline->completionPolicyQueue.empty() || mPipeline->completionPolicyQueue.front() != tinfo.timeslice) {
        LOG(fatal) << "Time frame processed does not equal the timeframe at the top of the queue, time frames seem out of sync";
      }
      mPipeline->completionPolicyQueue.pop();
    }
  } else if (mSpecConfig.enableDoublePipeline == 2) {
    auto prepareDummyMessage = pc.outputs().make<DataAllocator::UninitializedVector<char>>(Output{gDataOriginGPU, "PIPELINEPREPARE", 0}, 0u);

    size_t ptrsTotal = 0;
    for (uint32_t i = 0; i < GPUTrackingInOutZS::NSECTORS; i++) {
      for (uint32_t j = 0; j < GPUTrackingInOutZS::NENDPOINTS; j++) {
        ptrsTotal += ptrs.tpcZS->sector[i].count[j];
      }
    }

    size_t prepareBufferSize = sizeof(pipelinePrepareMessage) + ptrsTotal * sizeof(size_t) * 4;
    fair::mq::MessagePtr payload(device->NewMessage());
    payload->Rebuild(prepareBufferSize, fair::mq::Alignment(sizeof(size_t)));
    auto* messageBuffer = (size_t*)payload->GetData();
    pipelinePrepareMessage& preMessage = *(pipelinePrepareMessage*)messageBuffer;
    preMessage.magicWord = preMessage.MAGIC_WORD;
    preMessage.timeSliceId = tinfo.timeslice;
    preMessage.pointersTotal = ptrsTotal;
    preMessage.flagEndOfStream = false;
    memcpy((void*)&preMessage.tfSettings, (const void*)ptrs.settingsTF, sizeof(preMessage.tfSettings));

    size_t* ptrBuffer = messageBuffer + sizeof(preMessage) / sizeof(size_t);
    size_t ptrsCopied = 0;
    int32_t lastRegion = -1;
    std::unique_lock lkRegions(mPipeline->regionInfoMutex);
    for (uint32_t i = 0; i < GPUTrackingInOutZS::NSECTORS; i++) {
      for (uint32_t j = 0; j < GPUTrackingInOutZS::NENDPOINTS; j++) {
        preMessage.pointerCounts[i][j] = ptrs.tpcZS->sector[i].count[j];
        for (uint32_t k = 0; k < ptrs.tpcZS->sector[i].count[j]; k++) {
          const void* curPtr = ptrs.tpcZS->sector[i].zsPtr[j][k];
          bool regionFound = lastRegion != -1 && (size_t)curPtr >= (size_t)mRegionInfos[lastRegion].ptr && (size_t)curPtr < (size_t)mRegionInfos[lastRegion].ptr + mRegionInfos[lastRegion].size;
          if (!regionFound) {
            const auto it = std::ranges::find_if(mRegionInfos, [&](const auto& r) { return (size_t)curPtr >= (size_t)r.ptr && (size_t)curPtr < (size_t)r.ptr + r.size; });
            regionFound = it != mRegionInfos.end();
            lastRegion = it - mRegionInfos.begin();
          }
          if (!regionFound) {
            LOG(fatal) << "Found a TPC ZS pointer outside of shared memory";
          }
          ptrBuffer[ptrsCopied + k] = (size_t)curPtr - (size_t)mRegionInfos[lastRegion].ptr;
          ptrBuffer[ptrsTotal + ptrsCopied + k] = ptrs.tpcZS->sector[i].nZSPtr[j][k];
          ptrBuffer[2 * ptrsTotal + ptrsCopied + k] = mRegionInfos[lastRegion].managed;
          ptrBuffer[3 * ptrsTotal + ptrsCopied + k] = mRegionInfos[lastRegion].id;
        }
        ptrsCopied += ptrs.tpcZS->sector[i].count[j];
      }
    }

    lkRegions.unlock();

    auto channel = device->GetChannels().find("gpu-prepare-channel");
    LOG(info) << "Sending gpu-reco-workflow prepare message of size " << prepareBufferSize;
    channel->second[0].Send(payload);
    return 2;
  }
  return 0;
}

void GPURecoWorkflowSpec::handlePipelineEndOfStream(EndOfStreamContext& ec)
{
  if (mSpecConfig.enableDoublePipeline == 1) {
    {
      std::lock_guard lk(mPipeline->stateMutex);
      mPipeline->endOfStreamDplReceived = true;
    }
    mPipeline->stateNotify.notify_all();
  }
  if (mSpecConfig.enableDoublePipeline == 2) {
    auto* device = ec.services().get<RawDeviceService>().device();
    fair::mq::MessagePtr payload(device->NewMessage());
    payload->Rebuild(sizeof(pipelinePrepareMessage), fair::mq::Alignment(alignof(pipelinePrepareMessage)));
    auto* preMessage = (pipelinePrepareMessage*)payload->GetData();
    new (preMessage) pipelinePrepareMessage;
    preMessage->flagEndOfStream = true;
    auto channel = device->GetChannels().find("gpu-prepare-channel");
    LOG(info) << "Sending end-of-stream message over out-of-bands channel";
    channel->second[0].Send(payload);
  }
}

void GPURecoWorkflowSpec::handlePipelineStop()
{
  if (mSpecConfig.enableDoublePipeline == 1) {
    GPURecoWorkflow_QueueObject* pipelineAbort = nullptr;
    {
      std::unique_lock lk(mPipeline->queueMutex);
      if (mPipeline->pipelineQueue.size()) {
        pipelineAbort = mPipeline->pipelineQueue.front().get(); // Stays valid, only this thread removes jobs from the queue
      }
    }
    if (pipelineAbort) {
      {
        std::lock_guard lk(pipelineAbort->jobInputFinalMutex); // The waiter checks pipelineAbort under this mutex
        mPipeline->pipelineAbort = true;
      }
      pipelineAbort->jobInputFinalNotify.notify_one();
      mGPUReco->DrainPipeline();
      {
        std::unique_lock lk(mPipeline->queueMutex);
        mPipeline->pipelineQueue = {};
      }
      {
        std::lock_guard lk(mPipeline->completionPolicyMutex);
        mPipeline->completionPolicyQueue = {};
      }
      mPipeline->pipelineAbort = false;
      {
        std::lock_guard lk(mPipeline->stateMutex);
        mPipeline->endOfStreamAsyncWaiting = false;
        mPipeline->mNTFReceived = 0;
        mPipeline->runStarted = false;
      }
    }
    {
      std::unique_lock lk(mPipeline->mayInjectMutex);
      mPipeline->mayInjectTFId = 0;
    }
  }
}

void GPURecoWorkflowSpec::receiveFMQStateCallback(fair::mq::State newState)
{
  {
    std::lock_guard lk(mPipeline->stateMutex);
    if (mPipeline->fmqState != fair::mq::State::Running && newState == fair::mq::State::Running) {
      mPipeline->endOfStreamAsyncWaiting = true;
      mPipeline->endOfStreamDplReceived = false;
    }
    mPipeline->fmqPreviousState = mPipeline->fmqState.load();
    mPipeline->fmqState = newState;
  }
  mPipeline->stateNotify.notify_all();
  {
    std::lock_guard lk(mPipeline->receiveMutex);
    if (newState == fair::mq::State::Exiting) {
      mPipeline->fmqDevice->UnsubscribeFromStateChange(GPURecoWorkflowSpec_FMQCallbackKey);
    }
  }
}

void GPURecoWorkflowSpec::RunReceiveThread()
{
  auto* device = mPipeline->fmqDevice;
  while (!mPipeline->shouldTerminate) {
    bool received = false;
    int32_t recvTimeot = 1000;
    fair::mq::MessagePtr msg;
    LOG(debug) << "Waiting for out of band message";
    auto shouldReceive = [this]() { return ((mPipeline->fmqState == fair::mq::State::Running || (mPipeline->fmqState == fair::mq::State::Ready && mPipeline->fmqPreviousState == fair::mq::State::Running)) && mPipeline->endOfStreamAsyncWaiting); };
    do {
      {
        std::unique_lock lk(mPipeline->stateMutex);
        mPipeline->stateNotify.wait(lk, [this, shouldReceive]() { return shouldReceive() || mPipeline->shouldTerminate; }); // Do not check mPipeline->fmqDevice->NewStatePending() since we wait for EndOfStream!
      }
      if (mPipeline->shouldTerminate) {
        break;
      }
      try {
        do {
          std::unique_lock lk(mPipeline->receiveMutex);
          if (!shouldReceive()) {
            break;
          }
          msg = device->NewMessageFor("gpu-prepare-channel", 0, 0);
          received = device->Receive(msg, "gpu-prepare-channel", 0, recvTimeot) > 0;
        } while (!received && !mPipeline->shouldTerminate);
      } catch (const std::exception& e) {
        LOG(debug) << "Exception while receiving out of band message: " << e.what();
        usleep(1000000);
      } catch (...) {
        usleep(1000000);
      }
    } while (!received && !mPipeline->shouldTerminate);
    if (mPipeline->shouldTerminate) {
      break;
    }
    if (msg->GetSize() < sizeof(pipelinePrepareMessage)) {
      LOG(fatal) << "Received prepare message of invalid size " << msg->GetSize() << " < " << sizeof(pipelinePrepareMessage);
    }
    const pipelinePrepareMessage* m = (const pipelinePrepareMessage*)msg->GetData();
    if (m->magicWord != m->MAGIC_WORD) {
      LOG(fatal) << "Prepare message corrupted, invalid magic word";
    }
    if (m->flagEndOfStream) {
      LOG(info) << "Received end-of-stream from out-of-band channel";
      {
        std::lock_guard lk(mPipeline->stateMutex);
        mPipeline->endOfStreamAsyncWaiting = false;
        mPipeline->mNTFReceived = 0;
        mPipeline->runStarted = false;
      }
      mPipeline->stateNotify.notify_all();
      continue;
    }

    if (msg->GetSize() < sizeof(pipelinePrepareMessage) + m->pointersTotal * 4 * sizeof(size_t)) {
      LOG(fatal) << "Received prepare message of invalid size " << msg->GetSize() << " < " << sizeof(pipelinePrepareMessage) + m->pointersTotal * 4 * sizeof(size_t);
    }

    {
      std::lock_guard lk(mPipeline->completionPolicyMutex);
      mPipeline->completionPolicyQueue.emplace(m->timeSliceId);
    }
    mPipeline->completionPolicyNotify.notify_one();

    {
      std::unique_lock lk(mPipeline->stateMutex);
      mPipeline->stateNotify.wait(lk, [this]() { return (mPipeline->runStarted && mPipeline->endOfStreamAsyncWaiting) || mPipeline->shouldTerminate; });
      if (!mPipeline->runStarted) {
        continue;
      }
    }

    auto context = std::make_unique<GPURecoWorkflow_QueueObject>();
    context->timeSliceId = m->timeSliceId;
    context->tfSettings = m->tfSettings;

    size_t ptrsCopied = 0;
    size_t* ptrBuffer = (size_t*)msg->GetData() + sizeof(pipelinePrepareMessage) / sizeof(size_t);
    context->tpcZSmeta.Pointers[0][0].resize(m->pointersTotal);
    context->tpcZSmeta.Sizes[0][0].resize(m->pointersTotal);
    int32_t lastRegion = -1;
    std::unique_lock lkRegions(mPipeline->regionInfoMutex);
    for (uint32_t i = 0; i < GPUTrackingInOutZS::NSECTORS; i++) {
      for (uint32_t j = 0; j < GPUTrackingInOutZS::NENDPOINTS; j++) {
        context->tpcZS.sector[i].count[j] = m->pointerCounts[i][j];
        if (ptrsCopied + m->pointerCounts[i][j] > m->pointersTotal) {
          LOG(fatal) << "Prepare message corrupted, pointer counts exceed the total number of pointers";
        }
        for (uint32_t k = 0; k < context->tpcZS.sector[i].count[j]; k++) {
          bool regionManaged = ptrBuffer[2 * m->pointersTotal + ptrsCopied + k];
          size_t regionId = ptrBuffer[3 * m->pointersTotal + ptrsCopied + k];
          bool regionFound = lastRegion != -1 && mRegionInfos[lastRegion].managed == regionManaged && mRegionInfos[lastRegion].id == regionId;
          if (!regionFound) {
            const auto it = std::ranges::find_if(mRegionInfos, [&](const auto& r) { return r.managed == regionManaged && r.id == regionId; });
            regionFound = it != mRegionInfos.end();
            lastRegion = it - mRegionInfos.begin();
          }
          if (!regionFound) {
            LOG(fatal) << "Received ZS Ptr for SHM region (managed " << (int32_t)regionManaged << ", id " << regionId << "), which was not registered for us";
          }
          context->tpcZSmeta.Pointers[0][0][ptrsCopied + k] = (void*)(ptrBuffer[ptrsCopied + k] + (size_t)mRegionInfos[lastRegion].ptr);
          context->tpcZSmeta.Sizes[0][0][ptrsCopied + k] = ptrBuffer[m->pointersTotal + ptrsCopied + k];
        }
        context->tpcZS.sector[i].zsPtr[j] = context->tpcZSmeta.Pointers[0][0].data() + ptrsCopied;
        context->tpcZS.sector[i].nZSPtr[j] = context->tpcZSmeta.Sizes[0][0].data() + ptrsCopied;
        ptrsCopied += context->tpcZS.sector[i].count[j];
      }
    }
    lkRegions.unlock();
    context->ptrs.tpcZS = &context->tpcZS;
    context->ptrs.settingsTF = &context->tfSettings;
    context->mTFId = mPipeline->mNTFReceived;
    if (mPipeline->mNTFReceived++ >= mPipeline->workers.size()) { // Do not inject the first workers.size() TFs, since we need a first round of calib updates from DPL before starting
      enqueuePipelinedJob(&context->ptrs, nullptr, context.get(), false);
    }
    {
      std::lock_guard lk(mPipeline->queueMutex);
      mPipeline->pipelineQueue.emplace(std::move(context));
    }
    mPipeline->queueNotify.notify_one();
  }
  {
    std::lock_guard lk(mPipeline->completionPolicyMutex);
    mPipeline->pipelineSenderTerminating = true;
  }
  mPipeline->completionPolicyNotify.notify_one();
}

void GPURecoWorkflowSpec::ExitPipeline()
{
  if (mSpecConfig.enableDoublePipeline == 1 && mPipeline->fmqDevice) {
    mPipeline->fmqDevice = nullptr;
    mPipeline->shouldTerminate = true;
    { // Take each mutex once before notifying, so that a waiter that has just checked its predicate does not miss the wake-up
      std::lock_guard lk(mPipeline->stateMutex);
    }
    mPipeline->stateNotify.notify_all();
    {
      std::lock_guard lk(mPipeline->mayInjectMutex);
    }
    mPipeline->mayInjectCondition.notify_all();
    for (uint32_t i = 0; i < mPipeline->workers.size(); i++) {
      {
        std::lock_guard lk(mPipeline->workers[i].inputQueueMutex);
      }
      mPipeline->workers[i].inputQueueNotify.notify_one();
    }
    if (mPipeline->receiveThread.joinable()) {
      mPipeline->receiveThread.join();
    }
    for (uint32_t i = 0; i < mPipeline->workers.size(); i++) {
      if (mPipeline->workers[i].thread.joinable()) {
        mPipeline->workers[i].thread.join();
      }
    }
  }
}

} // namespace o2::gpu

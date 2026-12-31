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
#ifndef O2_FRAMEWORK_OUTBOUNDQUEUE_H_
#define O2_FRAMEWORK_OUTBOUNDQUEUE_H_

#include "Framework/RoutingIndices.h"
#include "Framework/SlotPool.h"
#include "Framework/TimesliceSlot.h"

#include <fairmq/Parts.h>

#include <cstdint>
#include <vector>

typedef struct x9_inbox_internal x9_inbox;

namespace o2::framework
{

/// Something which has to happen on whichever thread owns the channels.
///
/// A POD, because it travels through an x9 inbox: fair::mq::Parts is move-only,
/// so like a SlotArena it stays behind and an index travels.
struct OutboundItem {
  enum struct Kind : uint8_t {
    /// Output produced by a task, to go out through the DataSender.
    Send,
    /// Input being forwarded, to go out through the channel's ForwardingPolicy.
    Forward,
    /// The oldest possible timeslice moved on, out through an output channel.
    /// Ordered against the two above: it tells whoever is downstream that
    /// nothing older is still coming, so if it overtakes the data it describes,
    /// that data is dropped on arrival. Unlike Send it does not go through the
    /// DataSender: it is not payload, and none of the accounting applies.
    OldestPossibleOutput,
    /// The same, out through a forward channel.
    OldestPossibleForward,
    /// End of stream, straight to the channel: `channel` indexes the
    /// DeviceSpec's outputChannels. Behind everything sent before it.
    EndOfStream,
  };

  Kind kind = Kind::Send;
  ChannelIndex channel = {ChannelIndex::INVALID};
  TimesliceSlot slot = {TimesliceSlot::INVALID};
  uint64_t oldestPossibleTimeslice = -1;
  uint32_t parts = 0;
  /// The data processor which queued it: `channel` is an index of its proxy.
  short dataProcessorId = 0;
};

/// How much outbound work may be waiting before a push starts refusing. FairMQ
/// already buffers on its side (channels are configured with sndBufSize), so
/// this only has to cover what one pass of the loop produces.
constexpr size_t DEFAULT_OUTBOUND_QUEUE_CAPACITY = 64;

/// The above, unless DPL_OUTBOUND_QUEUE_CAPACITY says otherwise.
size_t outboundQueueCapacity();

/// Ordered hand-off of work to the thread which owns the channels.
///
/// Everything which reaches a channel goes through here, in one stream, so that
/// an OldestPossible cannot pass the sends it refers to. Splitting them over two
/// queues, or leaving one of them to go out directly, reintroduces exactly the
/// race this exists to prevent.
///
/// The inbox and the parts slots are the same size and every item uses one of
/// each, so available() alone says whether a push will succeed -- which callers
/// who cannot retry depend on.
///
/// Threading: writes may come from several producers; x9 makes each producer's
/// own items keep their order relative to each other, which is what the
/// OldestPossible rule needs. push() and release() may run concurrently -- the
/// slot pool behind them is built for it. That order only reaches the channels
/// if one thread at a time pops and sends: two popping at once get consecutive
/// items, and nothing decides which of them sends first.
class OutboundQueue
{
 public:
  explicit OutboundQueue(size_t capacity);
  ~OutboundQueue();
  OutboundQueue(OutboundQueue const&) = delete;
  OutboundQueue& operator=(OutboundQueue const&) = delete;

  /// Hand over parts to be sent. On success they are moved in and `what.parts`
  /// is filled; on failure nothing is taken and the parts are left untouched.
  bool push(fair::mq::Parts& parts, OutboundItem what);
  /// Take the next item, false if there is none.
  bool pop(OutboundItem& what);

  /// The parts belonging to a popped item.
  fair::mq::Parts& parts(uint32_t index) { return mParts[index]; }

  /// Give an index back once the item has been dealt with.
  void release(uint32_t index);

  [[nodiscard]] size_t capacity() const { return mParts.size(); }
  [[nodiscard]] size_t available() const { return mSlots.available(); }

 private:
  std::vector<fair::mq::Parts> mParts;
  SlotPool mSlots;
  x9_inbox* mInbox = nullptr;
};

} // namespace o2::framework

#endif // O2_FRAMEWORK_OUTBOUNDQUEUE_H_

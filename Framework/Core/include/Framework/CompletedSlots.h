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
#ifndef O2_FRAMEWORK_COMPLETEDSLOTS_H_
#define O2_FRAMEWORK_COMPLETEDSLOTS_H_

#include "Framework/CompletionPolicy.h"
#include "Framework/SlotArena.h"
#include "Framework/SlotPool.h"
#include "Framework/TimesliceSlot.h"

#include <atomic>
#include <cstdint>
#include <vector>

typedef struct x9_inbox_internal x9_inbox;

namespace o2::framework
{

/// A completion on its way from whoever relays data to whoever runs the task.
///
/// Deliberately a trivially copyable POD, because it travels through an x9
/// inbox, which copies fixed-size messages: a SlotArena cannot ride along, so it
/// stays put in CompletedSlots and this carries its index instead.
///
/// The timeslice and oldest-possible-output are snapshot here rather than looked
/// up later. Everything the task needs to know about relayer state has to be
/// captured at completion time, since by the time it runs, that state has moved
/// on.
struct CompletedSlot {
  TimesliceSlot slot = {TimesliceSlot::INVALID};
  CompletionPolicy::CompletionOp op = CompletionPolicy::CompletionOp::Wait;
  uint64_t timeslice = -1;
  uint64_t oldestPossibleOutput = -1;
  uint32_t arena = 0;
};

/// How many completions may be in flight per data processor before push() starts
/// refusing. Deliberately not derived from the pipeline length: a slot which
/// keeps being Processed completes repeatedly, so completions in flight are not
/// bounded by the number of slots.
constexpr size_t DEFAULT_COMPLETED_SLOTS_CAPACITY = 64;

/// The above, unless DPL_COMPLETED_SLOTS_CAPACITY says otherwise. Read on every
/// call rather than cached: this runs once per data processor at construction.
size_t completedSlotsCapacity();

/// Bounded hand-off of completed slots: one producer offers arenas, one or more
/// consumers take them.
///
/// Capacity is independent of the relayer's pipeline length. A slot which keeps
/// being Processed completes repeatedly, so the number of completions in flight
/// is not bounded by the number of slots.
///
/// Full is a normal condition, not an error: push() returns false and leaves the
/// arena with the caller, who can leave the slot ready and offer it again later.
/// Nothing here blocks the producer.
///
/// Threading: safe for several threads to push and pop at once. Both the inbox
/// and the slot pool behind it are, and an index is held by one thread at a
/// time, so the arena it names is too. What is not protected is the arena's
/// contents after release() -- the index is free from that moment.
class CompletedSlots
{
 public:
  /// Capacity is rounded up to an even number, which is all x9 accepts.
  explicit CompletedSlots(size_t capacity);
  ~CompletedSlots();
  CompletedSlots(CompletedSlots const&) = delete;
  CompletedSlots& operator=(CompletedSlots const&) = delete;

  /// Offer a completed arena. On success the arena is moved in and `what.arena`
  /// is filled with its index; on failure nothing is taken and the arena is
  /// left untouched.
  bool push(SlotArena& arena, CompletedSlot what);

  /// Take the next completion, false if there is none.
  bool pop(CompletedSlot& what);

  /// The arena belonging to a popped completion. Valid until release().
  SlotArena& arena(uint32_t index) { return mArenas[index]; }

  /// Give an index back once the task is done with it. Frees the messages.
  void release(uint32_t index);

  [[nodiscard]] size_t capacity() const { return mArenas.size(); }
  /// How many more completions can be offered before push() starts failing.
  [[nodiscard]] size_t available() const { return mSlots.available(); }

 private:
  /// Home of every in-flight arena; indices into this are what travel.
  std::vector<SlotArena> mArenas;
  /// Which of them are not currently in flight.
  SlotPool mSlots;
  x9_inbox* mInbox = nullptr;
  /// Completions written to the inbox and not yet claimed by a pop().
  std::atomic<size_t> mQueued = 0;
};

} // namespace o2::framework

#endif // O2_FRAMEWORK_COMPLETEDSLOTS_H_

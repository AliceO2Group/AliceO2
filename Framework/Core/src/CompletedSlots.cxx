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

#include "Framework/CompletedSlots.h"
#include "Framework/Logger.h"
#include "Framework/RuntimeError.h"
#include "x9.h"

#include <cassert>
#include <cstdlib>

namespace o2::framework
{

size_t completedSlotsCapacity()
{
  char const* env = getenv("DPL_COMPLETED_SLOTS_CAPACITY");
  if (env == nullptr) {
    return DEFAULT_COMPLETED_SLOTS_CAPACITY;
  }
  int const requested = atoi(env);
  if (requested <= 0) {
    LOGP(error, "DPL_COMPLETED_SLOTS_CAPACITY={} is not a positive number, using {}",
         env, DEFAULT_COMPLETED_SLOTS_CAPACITY);
    return DEFAULT_COMPLETED_SLOTS_CAPACITY;
  }
  return static_cast<size_t>(requested);
}

CompletedSlots::CompletedSlots(size_t capacity)
  : mSlots(capacity)
{
  // The pool did the rounding x9 requires; everything else follows its size.
  mArenas.resize(mSlots.capacity());
  // The inbox holds the descriptions; the arenas they point at are ours. Both
  // are sized the same, so a push can only fail for one reason at a time.
  mInbox = x9_create_inbox(mArenas.size(), "completed_slots", sizeof(CompletedSlot));
  if (mInbox == nullptr || !x9_inbox_is_valid(mInbox)) {
    throw runtime_error_f("Unable to create an inbox for %zu completed slots", mArenas.size());
  }
}

CompletedSlots::~CompletedSlots()
{
  if (mInbox != nullptr) {
    x9_free_inbox(mInbox);
  }
}

bool CompletedSlots::push(SlotArena& arena, CompletedSlot what)
{
  uint32_t index = 0;
  if (!mSlots.take(index)) {
    return false;
  }
  what.arena = index;
  // Move first, publish second: the moment the description is in the inbox a
  // consumer may act on it, and it must find the arena already there.
  mArenas[index] = std::move(arena);
  // Holding a slot means the inbox, which is the same size, has room, so this
  // cannot spin. The non-spinning write is not an option: it publishes at a write
  // index read before claiming the cell, and with several threads pushing or
  // popping it can land behind the reader, after which nothing is ever popped.
  x9_write_to_inbox_spin(mInbox, sizeof(CompletedSlot), &what);
  mQueued.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool CompletedSlots::pop(CompletedSlot& what)
{
  // As in SlotPool::take, claim a completion before looking for it. The
  // non-spinning shared read can be overtaken by a consumer holding a stale read
  // index, and what it skips is not popped until the ring comes round again --
  // never, if nothing more is pushed. Spinning finds whatever is there, in any
  // order, which is fine: completions are independent.
  size_t queued = mQueued.load(std::memory_order_relaxed);
  do {
    if (queued == 0) {
      return false;
    }
  } while (!mQueued.compare_exchange_weak(queued, queued - 1, std::memory_order_relaxed));
  x9_read_from_shared_inbox_spin(mInbox, sizeof(CompletedSlot), &what);
  return true;
}

void CompletedSlots::release(uint32_t index)
{
  assert(index < mArenas.size());
  // clear() rather than assigning a fresh arena: the messages go now, and the
  // buffer stays for whoever takes this index next.
  mArenas[index].clear();
  mSlots.give(index);
}

} // namespace o2::framework

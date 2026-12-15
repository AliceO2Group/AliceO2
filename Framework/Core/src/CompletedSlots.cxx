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

namespace
{
/// x9_create_inbox only accepts an even, non-zero size.
size_t evenCapacity(size_t capacity)
{
  return capacity < 2 ? 2 : capacity + (capacity % 2);
}
} // namespace

CompletedSlots::CompletedSlots(size_t capacity)
  : mArenas(evenCapacity(capacity))
{
  mFree.reserve(mArenas.size());
  // Handed out from the back, so indices are reused most-recent-first.
  for (size_t i = mArenas.size(); i > 0; --i) {
    mFree.push_back(static_cast<uint32_t>(i - 1));
  }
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
  if (mFree.empty()) {
    return false;
  }
  uint32_t const index = mFree.back();
  what.arena = index;
  // Move first, publish second: the moment the description is in the inbox a
  // consumer may act on it, and it must find the arena already there.
  mArenas[index] = std::move(arena);
  if (!x9_write_to_inbox(mInbox, sizeof(CompletedSlot), &what)) {
    // Nothing was published, so give the arena back and leave the index free.
    arena = std::move(mArenas[index]);
    return false;
  }
  mFree.pop_back();
  return true;
}

bool CompletedSlots::pop(CompletedSlot& what)
{
  // The shared variant, so more than one consumer is safe from the outset.
  return x9_read_from_shared_inbox(mInbox, sizeof(CompletedSlot), &what);
}

void CompletedSlots::release(uint32_t index)
{
  assert(index < mArenas.size());
  // clear() rather than assigning a fresh arena: the messages go now, and the
  // buffer stays for whoever takes this index next.
  mArenas[index].clear();
  mFree.push_back(index);
}

} // namespace o2::framework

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

#include "Framework/OutboundQueue.h"
#include "Framework/Logger.h"
#include "Framework/RuntimeError.h"
#include "x9.h"

#include <cassert>
#include <cstdlib>

namespace o2::framework
{

size_t outboundQueueCapacity()
{
  char const* env = getenv("DPL_OUTBOUND_QUEUE_CAPACITY");
  if (env == nullptr) {
    return DEFAULT_OUTBOUND_QUEUE_CAPACITY;
  }
  int const requested = atoi(env);
  if (requested <= 0) {
    LOGP(error, "DPL_OUTBOUND_QUEUE_CAPACITY={} is not a positive number, using {}",
         env, DEFAULT_OUTBOUND_QUEUE_CAPACITY);
    return DEFAULT_OUTBOUND_QUEUE_CAPACITY;
  }
  return static_cast<size_t>(requested);
}

OutboundQueue::OutboundQueue(size_t capacity)
  : mSlots(capacity)
{
  // The pool did the rounding x9 requires; everything else follows its size.
  mParts.resize(mSlots.capacity());
  mInbox = x9_create_inbox(mParts.size(), "outbound", sizeof(OutboundItem));
  if (mInbox == nullptr || !x9_inbox_is_valid(mInbox)) {
    throw runtime_error_f("Unable to create an inbox for %zu outbound items", mParts.size());
  }
}

OutboundQueue::~OutboundQueue()
{
  if (mInbox != nullptr) {
    x9_free_inbox(mInbox);
  }
}

bool OutboundQueue::push(fair::mq::Parts& parts, OutboundItem what)
{
  uint32_t index = 0;
  if (!mSlots.take(index)) {
    return false;
  }
  what.parts = index;
  // Move first, publish second: the moment the item is in the inbox whoever
  // drains may act on it, and it must find the parts already there.
  mParts[index] = std::move(parts);
  // Holding a slot means the inbox, which is the same size, has room, so this
  // cannot spin. The non-spinning write is not an option: it publishes at a write
  // index read before claiming the cell, and with several threads pushing or
  // popping it can land behind the reader, after which nothing is ever popped.
  x9_write_to_inbox_spin(mInbox, sizeof(OutboundItem), &what);
  return true;
}

bool OutboundQueue::pop(OutboundItem& what)
{
  return x9_read_from_shared_inbox(mInbox, sizeof(OutboundItem), &what);
}

void OutboundQueue::release(uint32_t index)
{
  assert(index < mParts.size());
  mParts[index] = fair::mq::Parts{};
  mSlots.give(index);
}

} // namespace o2::framework

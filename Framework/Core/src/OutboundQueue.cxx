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

namespace
{
/// x9_create_inbox only accepts an even, non-zero size. Same rounding as
/// CompletedSlots; the two are close enough that they should probably share a
/// base once both have settled.
size_t evenCapacity(size_t capacity)
{
  return capacity < 2 ? 2 : capacity + (capacity % 2);
}
} // namespace

OutboundQueue::OutboundQueue(size_t capacity)
  : mParts(evenCapacity(capacity))
{
  mFree.reserve(mParts.size());
  for (size_t i = mParts.size(); i > 0; --i) {
    mFree.push_back(static_cast<uint32_t>(i - 1));
  }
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

bool OutboundQueue::publish(OutboundItem& what, uint32_t index)
{
  what.parts = index;
  if (!x9_write_to_inbox(mInbox, sizeof(OutboundItem), &what)) {
    return false;
  }
  mFree.pop_back();
  return true;
}

bool OutboundQueue::push(fair::mq::Parts& parts, OutboundItem what)
{
  if (mFree.empty()) {
    return false;
  }
  uint32_t const index = mFree.back();
  // Move first, publish second: the moment the item is in the inbox whoever
  // drains may act on it, and it must find the parts already there.
  mParts[index] = std::move(parts);
  if (!publish(what, index)) {
    // Nothing was published, so give the parts back and leave the index free.
    parts = std::move(mParts[index]);
    return false;
  }
  return true;
}

bool OutboundQueue::push(OutboundItem what)
{
  if (mFree.empty()) {
    return false;
  }
  // Takes a slot like everything else even though it carries nothing, so that
  // available() keeps meaning "a push will succeed".
  return publish(what, mFree.back());
}

bool OutboundQueue::pop(OutboundItem& what)
{
  return x9_read_from_shared_inbox(mInbox, sizeof(OutboundItem), &what);
}

void OutboundQueue::release(uint32_t index)
{
  assert(index < mParts.size());
  mParts[index] = fair::mq::Parts{};
  mFree.push_back(index);
}

} // namespace o2::framework

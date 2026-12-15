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

#include "Framework/SlotPool.h"
#include "Framework/RuntimeError.h"
#include "x9.h"

namespace o2::framework
{

SlotPool::SlotPool(size_t capacity)
  : mCapacity(capacity < 2 ? 2 : capacity + (capacity % 2))
{
  mFree = x9_create_inbox(mCapacity, "slot_pool", sizeof(uint32_t));
  if (mFree == nullptr || !x9_inbox_is_valid(mFree)) {
    throw runtime_error_f("Unable to create a pool of %zu slots", mCapacity);
  }
  // Every slot starts free. The ring has room for exactly this many, which is
  // what lets give() spin without ever having to fail.
  for (uint32_t i = 0; i < mCapacity; ++i) {
    x9_write_to_inbox_spin(mFree, sizeof(uint32_t), &i);
  }
  mAvailable.store(mCapacity, std::memory_order_relaxed);
}

SlotPool::~SlotPool()
{
  if (mFree != nullptr) {
    x9_free_inbox(mFree);
  }
}

bool SlotPool::take(uint32_t& index)
{
  // Claim one of the free slots before looking for it. The non-spinning shared
  // read refuses whenever another thread is on the same cell, which with several
  // takers is most of the time, so it cannot tell contention from an empty pool.
  // Once a slot is ours, spinning until we find it is safe: give() counts a
  // slot only after it has been written.
  size_t available = mAvailable.load(std::memory_order_relaxed);
  do {
    if (available == 0) {
      return false;
    }
  } while (!mAvailable.compare_exchange_weak(available, available - 1, std::memory_order_relaxed));
  x9_read_from_shared_inbox_spin(mFree, sizeof(uint32_t), &index);
  return true;
}

void SlotPool::give(uint32_t index)
{
  x9_write_to_inbox_spin(mFree, sizeof(uint32_t), &index);
  mAvailable.fetch_add(1, std::memory_order_relaxed);
}

} // namespace o2::framework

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
#ifndef O2_FRAMEWORK_SLOTPOOL_H_
#define O2_FRAMEWORK_SLOTPOOL_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

typedef struct x9_inbox_internal x9_inbox;

namespace o2::framework
{

/// Which slots of a side array are free, for any number of threads at once.
///
/// The hand-off queues all have the same shape: a fixed side array of things
/// too big or too move-only to travel through an inbox, and an index into it
/// that does travel. Whoever pushes has to pick a free slot and whoever
/// finishes has to give it back, and with several threads doing either, a
/// std::vector used as a stack silently hands the same slot to two of them.
///
/// So the free list is itself a ring: taking is a multi-consumer read, giving
/// back a write which spins. The write cannot spin for long, because only a
/// slot which was taken is ever given back and the ring has room for every
/// slot at once.
class SlotPool
{
 public:
  /// Capacity is rounded up to an even number, which is all x9 accepts.
  explicit SlotPool(size_t capacity);
  ~SlotPool();
  SlotPool(SlotPool const&) = delete;
  SlotPool& operator=(SlotPool const&) = delete;

  /// Claim a slot. False only if none is free.
  bool take(uint32_t& index);

  /// Hand a slot back. Only ever call this with an index take() returned.
  void give(uint32_t index);

  [[nodiscard]] size_t capacity() const { return mCapacity; }
  /// How many slots are free. A snapshot, and out of date the moment another
  /// thread takes or gives one -- for deciding anything, use what take()
  /// returned.
  [[nodiscard]] size_t available() const { return mAvailable.load(std::memory_order_relaxed); }

 private:
  x9_inbox* mFree = nullptr;
  size_t mCapacity = 0;
  std::atomic<size_t> mAvailable = 0;
};

} // namespace o2::framework

#endif // O2_FRAMEWORK_SLOTPOOL_H_

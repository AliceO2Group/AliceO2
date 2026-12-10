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
#ifndef O2_FRAMEWORK_SLOTARENA_H_
#define O2_FRAMEWORK_SLOTARENA_H_

#include <fairmq/Message.h>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace o2::framework
{

/// A per-timeslice-slot arena that stores all messages for all inputs
/// in a single contiguous vector. Each input's messages are contiguous
/// within the arena, enabling O(1) span access for pipe operators.
struct SlotArena {
  struct InputCell {
    uint32_t offset = 0;
    uint32_t count = 0;
  };

  std::vector<fair::mq::MessagePtr> messages;
  std::vector<InputCell> inputs;

  SlotArena() = default;
  explicit SlotArena(size_t numInputs);
  SlotArena(SlotArena&&) = default;
  SlotArena& operator=(SlotArena&&) = default;

  void resize(size_t numInputs);
  std::span<fair::mq::MessagePtr> cell(size_t i);
  std::span<fair::mq::MessagePtr const> cell(size_t i) const;
  std::span<fair::mq::MessagePtr> operator[](size_t i) { return cell(i); }
  std::span<fair::mq::MessagePtr const> operator[](size_t i) const { return cell(i); }
  /// Move `src`'s messages into cell `i`. Defined out of line: the body is the
  /// same relocate-to-tail logic as prepareAppend(), so it is expressed in terms
  /// of it rather than duplicated.
  void appendToInput(size_t i, std::span<fair::mq::MessagePtr> src);

  /// Lightweight reference returned by prepareAppend(). Lets the caller
  /// push messages directly into the arena's backing buffer without paying
  /// the setup-check cost on every push.
  struct AppendRef {
    std::vector<fair::mq::MessagePtr>& messages;
    uint32_t& count;
    size_t initialSize; ///< messages.size() when prepareAppend() returned
    void push_back(fair::mq::MessagePtr&& msg) { messages.push_back(std::move(msg)); }
    void reserve(size_t n) { messages.reserve(messages.size() + n); }
    /// Update the cell's message count. Must be called exactly once after all push_backs.
    void finish() { count += messages.size() - initialSize; }
  };

  /// Ensure cell i is at the tail of the arena (relocating if necessary) and
  /// return a direct reference for zero-overhead appending. The caller must
  /// not call any other arena mutating method until done appending.
  AppendRef prepareAppend(size_t i);

  /// Release cell i's messages and mark it empty, leaving the buffer alone.
  /// Unlike clearInput() this does not compact, so offsets and every other
  /// cell's view stay valid; the hole is reclaimed by the next clear().
  void dropInput(size_t i);
  void clearInput(size_t i);
  [[nodiscard]] bool empty(size_t i) const;
  [[nodiscard]] size_t totalMessages() const;
  [[nodiscard]] size_t arenaSize() const;
  [[nodiscard]] size_t numInputs() const;
  void clear();
};

} // namespace o2::framework

#endif // O2_FRAMEWORK_SLOTARENA_H_

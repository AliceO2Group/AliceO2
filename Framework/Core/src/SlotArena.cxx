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

#include "Framework/SlotArena.h"
#include <algorithm>
#include <cassert>
#include <iterator>

namespace o2::framework
{

SlotArena::SlotArena(size_t numInputs)
  : inputs(numInputs)
{
}

void SlotArena::resize(size_t numInputs)
{
  clear();
  inputs.resize(numInputs);
}

std::span<fair::mq::MessagePtr> SlotArena::cell(size_t i)
{
  assert(i < inputs.size());
  auto& c = inputs[i];
  return {messages.data() + c.offset, c.count};
}

std::span<fair::mq::MessagePtr const> SlotArena::cell(size_t i) const
{
  assert(i < inputs.size());
  auto& c = inputs[i];
  return {messages.data() + c.offset, c.count};
}

void SlotArena::appendToInput(size_t i, std::span<fair::mq::MessagePtr> src)
{
  assert(i < inputs.size());
  if (src.empty()) [[unlikely]] {
    return;
  }
  auto& c = inputs[i];
  if (c.count == 0) [[unlikely]] {
    c.offset = messages.size();
    c.capacity = 0;
  }
  size_t const count = c.count + src.size();
  if (count > c.capacity) {
    if (c.offset + c.capacity == messages.size()) {
      // The cell ends the buffer: drop its slack and append there.
      messages.resize(c.offset + c.count);
      messages.insert(messages.end(), std::make_move_iterator(src.begin()), std::make_move_iterator(src.end()));
      c.count = c.capacity = count;
      return;
    }
    // Another cell follows: move this one to the tail with as much room again,
    // leaving its old range as a hole until clear(). Relocations double the
    // cell, so they cost O(1) per message in total.
    size_t const offset = messages.size();
    messages.resize(offset + 2 * count);
    std::move(messages.begin() + c.offset, messages.begin() + c.offset + c.count, messages.begin() + offset);
    c.offset = offset;
    c.capacity = 2 * count;
  }
  std::move(src.begin(), src.end(), messages.begin() + c.offset + c.count);
  c.count = count;
}

SlotArena::AppendRef SlotArena::prepareAppend(size_t i)
{
  assert(i < inputs.size());
  auto& c = inputs[i];
  if (c.count == 0) [[unlikely]] {
    c.offset = messages.size();
  } else if (c.offset + c.capacity == messages.size()) {
    messages.resize(c.offset + c.count); // drop the slack, so push_back extends the cell
  } else if (c.offset + c.count != messages.size()) [[unlikely]] {
    size_t newOffset = messages.size();
    grow(messages, c.count);
    for (size_t j = 0; j < c.count; ++j) {
      messages.emplace_back(std::move(messages[c.offset + j]));
    }
    c.offset = newOffset;
  }
  return {messages, c, messages.size()};
}

void SlotArena::grow(std::vector<fair::mq::MessagePtr>& messages, size_t n)
{
  if (messages.size() + n > messages.capacity()) {
    messages.reserve(std::max(messages.size() + n, 2 * messages.capacity()));
  }
}

void SlotArena::dropInput(size_t i)
{
  assert(i < inputs.size());
  auto& c = inputs[i];
  for (size_t j = 0; j < c.count; ++j) {
    messages[c.offset + j].reset();
  }
  c.count = 0;
}

void SlotArena::clearInput(size_t i)
{
  assert(i < inputs.size());
  auto& c = inputs[i];
  if (c.count == 0) {
    return;
  }
  messages.erase(messages.begin() + c.offset,
                 messages.begin() + c.offset + c.count);
  // Update offsets of cells that were after this one
  for (size_t k = 0; k < inputs.size(); ++k) {
    if (k != i && inputs[k].count > 0 && inputs[k].offset > c.offset) {
      inputs[k].offset -= c.count;
    }
  }
  c.offset = 0;
  c.count = 0;
}

bool SlotArena::empty(size_t i) const
{
  assert(i < inputs.size());
  return inputs[i].count == 0;
}

size_t SlotArena::totalMessages() const
{
  size_t total = 0;
  for (auto const& c : inputs) {
    total += c.count;
  }
  return total;
}

size_t SlotArena::arenaSize() const
{
  return messages.size();
}

size_t SlotArena::numInputs() const
{
  return inputs.size();
}

void SlotArena::clear()
{
  messages.clear();
  for (auto& c : inputs) {
    c.offset = 0;
    c.count = 0;
  }
}

} // namespace o2::framework

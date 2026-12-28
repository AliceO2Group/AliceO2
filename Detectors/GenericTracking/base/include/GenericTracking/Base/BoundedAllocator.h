// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.
///
/// \file BoundedAllocator.h
/// \brief A std::pmr::memory_resource that throws instead of exceeding a
///        budget, and the helpers that release and rebuild vectors on it.
///

#ifndef GTRK_BASE_BOUNDEDALLOCATOR_H_
#define GTRK_BASE_BOUNDEDALLOCATOR_H_

#ifdef GPUCA_GPUCODE_COMPILEKERNELS
#error "host-only header included in a kernel unit"
#endif

#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk
{

class BoundedMemoryResource final : public std::pmr::memory_resource
{
 public:
  class MemoryLimitExceeded final : public std::bad_alloc
  {
   public:
    MemoryLimitExceeded(size_t attempted, size_t used, size_t max);
    [[nodiscard]] const char* what() const noexcept final;

   private:
    std::string mMsg;
  };

  /// At most \a maxBytes in use at once: an allocation past it throws
  /// MemoryLimitExceeded. Without \a upstream the shared caching pool serves.
  explicit BoundedMemoryResource(size_t maxBytes = std::numeric_limits<size_t>::max(), std::pmr::memory_resource* upstream = nullptr);

  /// As above, owning its \a upstream.
  explicit BoundedMemoryResource(std::unique_ptr<std::pmr::memory_resource> upstream, size_t maxBytes = std::numeric_limits<size_t>::max());

  [[nodiscard]] size_t getUsedMemory() const noexcept;
  [[nodiscard]] size_t getMaxMemory() const noexcept;
  [[nodiscard]] std::uint64_t getThrowCount() const noexcept;
  [[nodiscard]] size_t getPeakMemory() const noexcept;
  [[nodiscard]] size_t getPeakMemoryDelta() const noexcept;

  /// Open a window on the peak: peak and baseline become what is in use now,
  /// and the peak before is returned, for raisePeakMemory to restore when the
  /// window closes (nested stages).
  size_t resetPeakMemory() noexcept;
  /// The peak becomes at least \a peak.
  void raisePeakMemory(size_t peak) noexcept;
  /// Allocations served, and their bytes, since construction.
  [[nodiscard]] std::uint64_t getAllocationCount() const noexcept { return mAllocations.load(std::memory_order_relaxed); }
  [[nodiscard]] size_t getAllocatedBytes() const noexcept { return mAllocatedBytes.load(std::memory_order_relaxed); }
  void setMaxMemory(size_t max);

#if !defined(__HIPCC__) && !defined(__CUDACC__)
  [[nodiscard]] std::string asString() const;
  void print() const;
#endif

 private:
  static std::pmr::memory_resource* cachingUpstream();

  void* do_allocate(size_t bytes, size_t alignment) final;
  void do_deallocate(void* p, size_t bytes, size_t alignment) final;
  [[nodiscard]] bool do_is_equal(const std::pmr::memory_resource& other) const noexcept final;

  std::atomic<size_t> mMaxMemory{std::numeric_limits<size_t>::max()};
  std::atomic<std::uint64_t> mCountThrow{0};
  std::atomic<size_t> mUsedMemory{0};
  std::atomic<std::uint64_t> mAllocations{0};
  std::atomic<size_t> mAllocatedBytes{0};
  std::atomic<size_t> mPeakUsedMemory{0};
  std::atomic<size_t> mPeakBaselineMemory{0};
  std::unique_ptr<std::pmr::memory_resource> mOwnedUpstream;
  std::pmr::memory_resource* mUpstream{nullptr};
};

/// The value `resizeUnwritten` gives the elements it adds: none, they stay as
/// the memory holds them (`BoundedAllocator::construct`).
struct Unwritten {
  /// For `std::vector::insert` to compile: it assigns values where it inserts
  /// before old elements, never at the end.
  template <typename T>
  operator T() const // NOLINT(cppcoreguidelines-explicit-constructor,misc-explicit-constructor): insert assigns them so
  {
    return T{};
  }
};

/// The polymorphic allocator, but that an element made from `Unwritten` is not
/// written.
template <typename T>
class BoundedAllocator : public std::pmr::polymorphic_allocator<T>
{
  using Base = std::pmr::polymorphic_allocator<T>;

 public:
  using Base::Base;
  BoundedAllocator() noexcept = default;
  template <typename U>
  BoundedAllocator(const std::pmr::polymorphic_allocator<U>& other) noexcept : Base{other.resource()} // NOLINT(cppcoreguidelines-explicit-constructor,misc-explicit-constructor): converts as its base does
  {
  }

  [[nodiscard]] BoundedAllocator select_on_container_copy_construction() const { return {}; } // NOLINT(readability-identifier-naming): std::allocator_traits' name

  /// The base's is deprecated.
  template <typename U>
  void destroy(U* element)
  {
    std::destroy_at(element);
  }

  using Base::construct;
  template <typename U>
  void construct(U* /*element*/, Unwritten /*value*/)
  {
    static_assert(std::is_trivially_copyable_v<U>, "only an element whose bytes are its value can stay unwritten");
  }
};

template <typename T>
using BoundedVector = std::vector<T, BoundedAllocator<T>>;

/// The vector of O2's ITS and MFT tracking (ITSMFTTracking/BoundedAllocator.h).
template <typename T>
using bounded_vector = std::pmr::vector<T>; // NOLINT(readability-identifier-naming): their name

/// The allocator of either.
template <typename A, typename T>
concept PoolAllocator = std::derived_from<A, std::pmr::polymorphic_allocator<T>>;

template <typename T>
inline void deepVectorClear(std::vector<T>& vec)
{
  std::vector<T>().swap(vec);
}

template <typename T, PoolAllocator<T> A>
inline void deepVectorClear(std::vector<T, A>& vec, std::pmr::memory_resource* mr = nullptr)
{
  std::pmr::memory_resource* tmr = (mr != nullptr) ? mr : vec.get_allocator().resource();
  std::destroy_at(&vec);
  new (&vec) std::vector<T, A>(A{tmr});
}

template <typename T, PoolAllocator<T> A>
inline void deepVectorClear(std::vector<std::vector<T, A>>& vec, std::pmr::memory_resource* mr = nullptr)
{
  for (auto& v : vec) {
    deepVectorClear(v, mr);
  }
}

template <typename T, PoolAllocator<T> A, size_t S>
inline void deepVectorClear(std::array<std::vector<T, A>, S>& arr, std::pmr::memory_resource* mr = nullptr)
{
  for (size_t i{0}; i < S; ++i) {
    deepVectorClear(arr[i], mr);
  }
}

template <typename T, PoolAllocator<T> A>
inline void clearResizeBoundedVector(std::vector<T, A>& vec, size_t sz, std::pmr::memory_resource* mr = nullptr, const T& def = T())
{
  // Rebuild a valid empty vector before allocation or element construction can
  // throw. The old allocation is released first, as required by bounded pools.
  deepVectorClear(vec, mr);
  vec.assign(sz, def);
}

namespace detail
{
/// An iterator over `Unwritten` values, which a vector inserts a run of.
struct UnwrittenIterator {
  using iterator_category = std::forward_iterator_tag; // NOLINT(readability-identifier-naming): std::iterator_traits' names
  using value_type = Unwritten;                        // NOLINT(readability-identifier-naming)
  using difference_type = std::ptrdiff_t;              // NOLINT(readability-identifier-naming)
  using pointer = const Unwritten*;                    // NOLINT(readability-identifier-naming)
  using reference = Unwritten;                         // NOLINT(readability-identifier-naming)
  size_t at = 0U;

  [[nodiscard]] Unwritten operator*() const { return {}; }
  UnwrittenIterator& operator++()
  {
    ++at;
    return *this;
  }
  UnwrittenIterator operator++(int) { return {at++}; }
  [[nodiscard]] bool operator==(const UnwrittenIterator&) const = default;
};
} // namespace detail

/// \a vec at \a size elements, the old ones kept and the added ones left as the
/// memory holds them, whatever their type's initialisers: the caller writes
/// them before it reads one. `resize` would write them all on the calling
/// thread first, a serial step before the threads that fill the array.
template <typename T>
inline void resizeUnwritten(BoundedVector<T>& vec, size_t size)
{
  if (size <= vec.size()) {
    vec.resize(size);
  } else {
    vec.insert(vec.end(), detail::UnwrittenIterator{vec.size()}, detail::UnwrittenIterator{size});
  }
}

// \a vec at \a sz elements for a caller that rewrites the array whole before
// reading it: in its storage where that holds them, otherwise the old storage
// released first and new storage of exactly \a sz elements taken. None is
// written (`resizeUnwritten`). A non-null different resource requires a rebuild.
template <typename T>
inline void resizeBoundedVector(BoundedVector<T>& vec, size_t sz, std::pmr::memory_resource* mr = nullptr)
{
  if (sz > vec.capacity() || (mr != nullptr && mr != vec.get_allocator().resource())) {
    deepVectorClear(vec, mr);
  }
  resizeUnwritten(vec, sz);
}

// Release several bounded vectors onto one resource.
template <typename... T>
inline void deepVectorClear(std::pmr::memory_resource* mr, BoundedVector<T>&... vecs)
{
  (deepVectorClear(vecs, mr), ...);
}

template <typename T, PoolAllocator<T> A>
inline void clearResizeBoundedVector(std::vector<std::vector<T, A>>& vec, size_t size, std::pmr::memory_resource* mr)
{
  vec.clear();
  vec.reserve(size);
  for (size_t i = 0; i < size; ++i) {
    vec.emplace_back(A{mr});
  }
}

} // namespace o2::gtrk

#endif /* GTRK_BASE_BOUNDEDALLOCATOR_H_ */

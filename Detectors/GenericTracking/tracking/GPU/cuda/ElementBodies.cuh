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

/// \file ElementBodies.cuh
/// \brief The element functors the passes share (`forEach` bodies and
///        predicates), apart from the launches and the library calls, so that
///        a kernel unit includes them alone.

#ifndef GTRK_TRACKING_GPU_ELEMENTBODIES_CUH_
#define GTRK_TRACKING_GPU_ELEMENTBODIES_CUH_

#include "Platform.cuh"

#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::algorithms
{

/// out[i] = first + i.
struct Iota {
  std::uint32_t* out = nullptr;
  std::uint32_t first = 0U;
  GPUdi() void operator()(std::uint32_t i) const { out[i] = first + i; }
};

/// Whether entry i of \a values is not 0: a flag raised, a key present.
template <typename T>
struct NonZero {
  const T* values = nullptr;
  GPUdi() bool operator()(std::uint32_t i) const { return values[i] != T{0}; }
};

/// Whether entry i of \a values is 0.
template <typename T>
struct IsZero {
  const T* values = nullptr;
  GPUdi() bool operator()(std::uint32_t i) const { return values[i] == T{0}; }
};

/// The larger of two values: a scan's operator.
struct MaxOf {
  template <typename T>
  GPUdi() T operator()(T a, T b) const
  {
    return a < b ? b : a;
  }
};

/// indices[i] = i and flags[i] = \a predicate(i): the input of a select by
/// flags (`selectIndices`).
template <typename Predicate>
struct FlagIndices {
  Predicate predicate;
  std::uint32_t* indices = nullptr;
  std::uint8_t* flags = nullptr;
  GPUdi() void operator()(std::uint32_t i) const
  {
    indices[i] = i;
    flags[i] = predicate(i) ? 1U : 0U;
  }
};

/// Of the entries `offsets[e]` to `offsets[e + 1]` of each element e below
/// \a elements, how many \a predicate holds for; 0 after the last element, for
/// the scan.
template <typename Predicate>
struct CountSelected {
  Predicate predicate;
  const std::uint32_t* offsets = nullptr;
  std::uint32_t elements = 0U;
  std::uint32_t* counts = nullptr;
  GPUdi() void operator()(std::uint32_t element) const
  {
    std::uint32_t selected = 0U;
    if (element < elements) {
      for (std::uint32_t at = offsets[element]; at < offsets[element + 1U]; ++at) {
        selected += predicate(at) ? 1U : 0U;
      }
    }
    counts[element] = selected;
  }
};

/// to[i] = from[indices[i]]: one array gathered through an index array.
template <typename T>
struct Gather {
  const T* from = nullptr;
  const std::uint32_t* indices = nullptr;
  T* to = nullptr;
  GPUdi() void operator()(std::uint32_t i) const { to[i] = from[indices[i]]; }
};

namespace detail
{
/// Row \a target of every column of \a to = row \a source of the same column
/// of \a from: two column views of one record type.
template <typename From, typename To>
GPUdi() void copyRow(const From& from, std::uint32_t source, const To& to, std::uint32_t target)
{
  from.apply([&](const auto*... columns) { to.apply([&](auto*... out) { ((out[target] = columns[source]), ...); }); });
}
} // namespace detail

/// `Gather` over every column of a column set: row i of \a to is row
/// `indices[i]` of \a from (`ColumnsConstView<S>` and `ColumnsView<S>`), one
/// launch for all columns.
template <typename From, typename To>
struct GatherColumns {
  From from;
  const std::uint32_t* indices = nullptr;
  To to;
  GPUdi() void operator()(std::uint32_t i) const { detail::copyRow(from, indices[i], to, i); }
};

/// Its scatter form: row `targets[i]` of \a to is row `sources[i]` of
/// \a from, no target among the sources.
template <typename From, typename To>
struct MoveColumns {
  From from;
  const std::uint32_t* sources = nullptr;
  const std::uint32_t* targets = nullptr;
  To to;
  GPUdi() void operator()(std::uint32_t i) const { detail::copyRow(from, sources[i], to, targets[i]); }
};

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::algorithms

#endif

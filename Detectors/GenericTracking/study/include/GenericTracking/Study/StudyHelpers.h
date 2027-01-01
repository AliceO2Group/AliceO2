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

/// \file StudyHelpers.h
/// \brief What the studies and their tools repeat: an output file opened or
///        refused, a CSV file appended to, raw blocks of plain records
///        written and read, numbers as a JSON array, a track's layers as a
///        bit mask, a value's bin in an edge table, the filled bins as text.

#ifndef GTRK_STUDY_STUDYHELPERS_H_
#define GTRK_STUDY_STUDYHELPERS_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

namespace o2::gtrk::study
{

/// The file \a path opened for writing in \a mode; std::runtime_error where
/// it cannot be.
[[nodiscard]] inline std::ofstream openOutput(const std::string& path, std::ios::openmode mode = std::ios::out)
{
  std::ofstream out(path, mode);
  if (!out) {
    throw std::runtime_error("cannot write " + path);
  }
  return out;
}

/// The CSV file \a path opened for appending, with \a header (a line without
/// its newline) written first where the file is new or empty.
[[nodiscard]] inline std::ofstream appendCsv(const std::string& path, std::string_view header)
{
  std::error_code missing;
  const bool fresh = std::filesystem::file_size(path, missing) == 0U || missing;
  auto out = openOutput(path, std::ios::app);
  if (fresh) {
    out << header << '\n';
  }
  return out;
}

/// Writes the \a count trivially copyable elements at \a data to \a out as
/// their bytes.
template <typename T>
void writeRaw(std::ostream& out, const T* data, std::size_t count)
{
  static_assert(std::is_trivially_copyable_v<T>);
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T))); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a stream writes characters, here a trivially copyable T's bytes
}

/// Reads \a count trivially copyable elements from \a in into \a data; false
/// where the stream ends first.
template <typename T>
[[nodiscard]] bool readRaw(std::istream& in, T* data, std::size_t count)
{
  static_assert(std::is_trivially_copyable_v<T>);
  in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(count * sizeof(T))); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): a stream reads characters, here a trivially copyable T's bytes
  return static_cast<bool>(in);
}

/// \a values (numbers) as a JSON array; floating-point values to six
/// significant digits.
template <typename Values>
[[nodiscard]] std::string jsonArray(const Values& values)
{
  std::string out = "[";
  for (const auto& value : values) {
    if (out.size() > 1U) {
      out += ',';
    }
    if constexpr (std::is_floating_point_v<std::remove_cvref_t<decltype(value)>>) {
      out += std::format("{:.6g}", value);
    } else {
      out += std::format("{}", value);
    }
  }
  return out + "]";
}

/// The layers of the rows \a indices of \a rows (anything with a `layer`), a
/// bit per layer.
template <typename Rows, typename Indices>
[[nodiscard]] std::uint64_t layerMaskOf(const Rows& rows, const Indices& indices)
{
  std::uint64_t mask = 0U;
  for (const auto index : indices) {
    mask |= std::uint64_t{1} << rows[index].layer;
  }
  return mask;
}

/// The bin of \a value in the sorted \a edges: the number of edges at or
/// below it, 0 below the first and `edges.size()` at or past the last.
template <typename Edges, typename T>
[[nodiscard]] std::uint32_t binIndex(const Edges& edges, const T& value)
{
  return static_cast<std::uint32_t>(std::ranges::upper_bound(edges, value) - std::ranges::begin(edges));
}

/// The bin of \a value among \a bins, each starting at its own of the sorted
/// \a edges: the first for a value below them all, the last for one beyond.
template <typename Edges, typename T>
[[nodiscard]] std::uint32_t clampedBin(const Edges& edges, const T& value, std::uint32_t bins)
{
  return std::clamp(binIndex(edges, value), 1U, bins) - 1U;
}

/// The nonzero \a counts, each with its index: " 3:12 5:1".
template <typename Counts>
[[nodiscard]] std::string filledBins(const Counts& counts)
{
  std::string text;
  for (std::uint32_t bin = 0; bin < counts.size(); ++bin) {
    if (counts[bin] != 0U) {
      text += std::format(" {}:{}", bin, counts[bin]);
    }
  }
  return text;
}

/// The nonzero \a counts, each with \a nameOf(index): " held 12; free 1;".
template <typename Counts, typename NameOf>
[[nodiscard]] std::string filledBins(const Counts& counts, const NameOf& nameOf)
{
  std::string text;
  for (std::uint32_t bin = 0; bin < counts.size(); ++bin) {
    if (counts[bin] != 0U) {
      text += std::format(" {} {};", nameOf(bin), counts[bin]);
    }
  }
  return text;
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_STUDYHELPERS_H_

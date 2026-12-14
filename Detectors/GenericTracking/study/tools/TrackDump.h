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

/// \file TrackDump.h
/// \brief The bench's tracks as the primary vertexer reads them, written
///        once (`--dump-tracks <file>`) and read back instead of tracking
///        (`--tracks-from <file>`).
///
/// The tracks are the tracking device's published ones (`TrackStore::
/// flatten`): the track records, each track's range of references, the
/// references. The file is a header, four strings and the three arrays,
/// raw. The header holds what the tracks belong to and what they are:
///
/// - the tracking input: its file's size, the fingerprint of every
///   measurement column of the frame tracked (the rows as binned), the
///   fingerprint of its parameter file's bytes (`<input>.ini` or
///   `--config`), the beam line the rows are about;
/// - the tracking's configuration: every GTRKReco<DET> parameter but the
///   thread count, which moves no track, as `key=value` lines;
/// - the run: its `digest, tracks` and `digest, tracks in clusters`, its
///   `--configKeyValues` and its backend, printed when read.
///
/// A reader refuses a file of another version or record layout, of another
/// input or beam line, and of another configuration: dump it again.

#ifndef GTRK_STUDY_TRACKDUMP_H_
#define GTRK_STUDY_TRACKDUMP_H_

#include "GenericTracking/Tracking/Digest.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Workflow/BeamLine.h"
#include "GenericTracking/Workflow/RecoParam.h"
#include "GenericTracking/Study/StudyHelpers.h"

#include "CommonUtils/ConfigurableParam.h"

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk::study
{

/// The tracks as the tracking device publishes them, in its order.
template <DetectorLayout Det>
struct PublishedTracks {
  std::vector<TrackRecord<Det>> tracks;
  std::vector<std::uint32_t> offsets; ///< track t's references are [offsets[t], offsets[t + 1])
  std::vector<TrackReferenceRecord<Det>> references;
};

/// \a store's tracks published (`TrackStore::flatten`).
template <DetectorLayout Det>
[[nodiscard]] PublishedTracks<Det> publishedTracks(const TrackStore<Det>& store)
{
  PublishedTracks<Det> published;
  store.flatten(published.tracks, published.offsets, published.references);
  return published;
}

/// What a dump's tracks belong to: the tracking input and the configuration
/// that tracked it (file comment).
struct TrackDumpIdentity {
  std::uint64_t inputBytes = 0U;
  std::uint64_t frame = 0U;
  std::uint64_t parameterFile = 0U;
  std::array<double, 6> beamLine{}; ///< x, y, z, sigma x, y, z [cm]
  std::string tracking;             ///< `trackingParameters`
};

/// The run that made a dump's tracks.
struct TrackDumpRun {
  std::uint64_t tracksDigest = 0U;        ///< its `digest, tracks`
  std::uint64_t tracksClusterDigest = 0U; ///< its `digest, tracks in clusters`
  std::string keyValues;                  ///< its --configKeyValues
  std::string backend;                    ///< cpu, cuda or hip
};

namespace track_dump
{

/// The format's version: a change of what is written, or of its meaning,
/// takes the next.
inline constexpr std::uint32_t kVersion = 1U;
inline constexpr std::array<char, 8> kMagic{'G', 'T', 'R', 'K', 'T', 'R', 'K', 'S'};
/// The parameter that changes no track, left out of the configuration.
inline constexpr std::string_view kThreadsKey = "threads";

struct Header {
  std::array<char, 8> magic = kMagic;
  std::uint32_t version = kVersion;
  std::uint32_t trackBytes = 0U;
  std::uint32_t referenceBytes = 0U;
  std::uint32_t tracks = 0U;
  std::uint64_t references = 0U;
  std::uint64_t inputBytes = 0U;
  std::uint64_t frame = 0U;
  std::uint64_t parameterFile = 0U;
  std::array<double, 6> beamLine{};
  std::uint64_t tracksDigest = 0U;
  std::uint64_t tracksClusterDigest = 0U;
  std::array<std::uint64_t, 3> stringBytes{}; ///< tracking, keyValues, backend
};

/// The lines `key=value` of \a tree's leaves, in its order, the keys joined by
/// dots from \a tree down.
[[nodiscard]] inline std::string flattenParameters(const boost::property_tree::ptree& tree)
{
  std::string lines;
  // Depth first: each node's children pushed, then reversed, so popped in order.
  std::vector<std::pair<const boost::property_tree::ptree*, std::string>> pending{{&tree, std::string{}}};
  while (!pending.empty()) {
    auto [node, path] = std::move(pending.back());
    pending.pop_back();
    if (node->empty()) {
      lines += std::format("{}={}\n", path, node->data());
      continue;
    }
    const auto first = pending.size();
    for (const auto& [key, child] : *node) {
      pending.emplace_back(&child, path.empty() ? key : std::format("{}.{}", path, key));
    }
    std::ranges::reverse(pending.begin() + static_cast<std::ptrdiff_t>(first), pending.end());
  }
  return lines;
}

/// The `key=value` lines of \a lines by key.
inline std::vector<std::pair<std::string, std::string>> parameterLines(const std::string& lines)
{
  std::vector<std::pair<std::string, std::string>> parsed;
  std::istringstream in(lines);
  for (std::string line; std::getline(in, line);) {
    const auto at = line.find('=');
    parsed.emplace_back(line.substr(0, at), at == std::string::npos ? std::string{} : line.substr(at + 1U));
  }
  return parsed;
}

/// How the `key=value` lines \a dumped differ from \a now: the number of
/// differing lines and the first five, each "; key: dumped -> now".
[[nodiscard]] inline std::pair<std::uint32_t, std::string> differingParameters(const std::string& dumped, const std::string& now)
{
  const auto a = parameterLines(dumped);
  const auto b = parameterLines(now);
  std::string differing;
  std::uint32_t count = 0U;
  for (std::size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
    const auto* before = i < a.size() ? &a[i] : nullptr;
    const auto* after = i < b.size() ? &b[i] : nullptr;
    if (before != nullptr && after != nullptr && *before == *after) {
      continue;
    }
    if (++count <= 5U) {
      differing += std::format("; {}: {} -> {}", before != nullptr ? before->first : after->first, before != nullptr ? before->second : "(none)",
                               after != nullptr && (before == nullptr || before->first == after->first) ? after->second : "(another key)");
    }
  }
  return {count, differing};
}

} // namespace track_dump

/// Every parameter of the ConfigurableParam \a name as it stands, but the
/// key \a without (none when empty), as `key=value` lines in the
/// parameter's order.
[[nodiscard]] inline std::string parameterValues(const std::string& name, std::string_view without = {})
{
  boost::property_tree::ptree tree;
  std::istringstream json(o2::conf::ConfigurableParam::asJSON(name));
  boost::property_tree::read_json(json, tree);
  auto& section = tree.get_child(name);
  if (!without.empty()) {
    section.erase(std::string{without});
  }
  return track_dump::flattenParameters(section);
}

/// Every GTRKReco<DET> parameter as it stands, but `threads`, as `key=value`
/// lines in the parameter's order.
template <DetectorLayout Det>
[[nodiscard]] std::string trackingParameters()
{
  return parameterValues(std::string{RecoParam<Det>::Instance().getName()}, track_dump::kThreadsKey);
}

/// The fingerprint of the bytes of the file at \a path.
[[nodiscard]] inline std::uint64_t fileDigest(const std::string& path)
{
  std::string bytes(std::filesystem::file_size(path), '\0');
  std::ifstream in(path, std::ios::binary);
  if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
    throw std::runtime_error("cannot read " + path);
  }
  Digest digest;
  digest.column(bytes.data(), bytes.size());
  return digest.result();
}

/// The identity of \a frame, tracked from the input at \a inputPath with the
/// parameter file \a parameterPath, about \a beamLine, under the
/// configuration as it stands.
template <DetectorLayout Det>
[[nodiscard]] TrackDumpIdentity trackDumpIdentity(const std::string& inputPath, const std::string& parameterPath, const TimeFrame<Det>& frame, const BeamLine& beamLine)
{
  Digest rows;
  rows.columns(frame.measurements(), frame.size());
  return {
    .inputBytes = std::filesystem::file_size(inputPath),
    .frame = rows.result(),
    .parameterFile = fileDigest(parameterPath),
    .beamLine = {beamLine.x, beamLine.y, beamLine.z, beamLine.sigmaX, beamLine.sigmaY, beamLine.sigmaZ},
    .tracking = trackingParameters<Det>(),
  };
}

/// \a tracks of \a run, which belong to \a identity, to \a path.
template <DetectorLayout Det>
void writeTrackDump(const std::string& path, const PublishedTracks<Det>& tracks, const TrackDumpIdentity& identity, const TrackDumpRun& run)
{
  using Track = TrackRecord<Det>;
  using Reference = TrackReferenceRecord<Det>;
  if (tracks.offsets.size() != tracks.tracks.size() + 1U || tracks.offsets.back() != tracks.references.size()) {
    throw std::logic_error("published tracks whose offsets do not span their references");
  }
  const track_dump::Header header{
    .trackBytes = sizeof(Track),
    .referenceBytes = sizeof(Reference),
    .tracks = static_cast<std::uint32_t>(tracks.tracks.size()),
    .references = tracks.references.size(),
    .inputBytes = identity.inputBytes,
    .frame = identity.frame,
    .parameterFile = identity.parameterFile,
    .beamLine = identity.beamLine,
    .tracksDigest = run.tracksDigest,
    .tracksClusterDigest = run.tracksClusterDigest,
    .stringBytes = {identity.tracking.size(), run.keyValues.size(), run.backend.size()},
  };
  auto out = openOutput(path, std::ios::binary);
  writeRaw(out, &header, 1U);
  for (const auto* text : {&identity.tracking, &run.keyValues, &run.backend}) {
    writeRaw(out, text->data(), text->size());
  }
  writeRaw(out, tracks.tracks.data(), tracks.tracks.size());
  writeRaw(out, tracks.offsets.data(), tracks.offsets.size());
  writeRaw(out, tracks.references.data(), tracks.references.size());
  if (!out) {
    throw std::runtime_error("cannot write " + path);
  }
}

/// The tracks in \a path with the run that made them; std::runtime_error if
/// the file is not a track dump of this version and record layout, or does
/// not belong to \a identity: another input, beam line or configuration.
template <DetectorLayout Det>
[[nodiscard]] std::pair<PublishedTracks<Det>, TrackDumpRun> readTrackDump(const std::string& path, const TrackDumpIdentity& identity)
{
  using Track = TrackRecord<Det>;
  using Reference = TrackReferenceRecord<Det>;
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot read " + path);
  }
  const auto read = [&](auto* data, std::size_t count) {
    if (!readRaw(in, data, count)) {
      throw std::runtime_error(path + " is cut short");
    }
  };
  track_dump::Header header;
  read(&header, 1U);
  if (header.magic != track_dump::kMagic) {
    throw std::runtime_error(path + " is not a track dump (--dump-tracks)");
  }
  if (header.version != track_dump::kVersion) {
    throw std::runtime_error(std::format("{} is a track dump of version {}, this build reads version {}: dump it again", path, header.version, track_dump::kVersion));
  }
  if (header.trackBytes != sizeof(Track) || header.referenceBytes != sizeof(Reference)) {
    throw std::runtime_error(std::format("{} holds track records of {} bytes and references of {}, this build's are {} and {}: dump it again", path, header.trackBytes, header.referenceBytes, sizeof(Track), sizeof(Reference)));
  }
  const auto& strings = header.stringBytes;
  const auto bytes = sizeof(header) + strings[0] + strings[1] + strings[2] + (std::size_t{header.tracks} * sizeof(Track)) + ((std::size_t{header.tracks} + 1U) * sizeof(std::uint32_t)) + (header.references * sizeof(Reference));
  if (std::filesystem::file_size(path) != bytes) {
    throw std::runtime_error(std::format("{} has {} bytes, its header promises {}", path, std::filesystem::file_size(path), bytes));
  }
  if (header.inputBytes != identity.inputBytes || header.frame != identity.frame || header.parameterFile != identity.parameterFile) {
    throw std::runtime_error(std::format("{} belongs to another tracking input: its input had {} bytes, rows {:016x} and parameter file {:016x}; this one {} bytes, rows {:016x}, parameter file {:016x}: dump it again", path,
                                         header.inputBytes, header.frame, header.parameterFile, identity.inputBytes, identity.frame, identity.parameterFile));
  }
  if (header.beamLine != identity.beamLine) {
    throw std::runtime_error(std::format("{} was tracked about another beam line (--beam-width?): dump it again", path));
  }
  std::string tracking(strings[0], '\0');
  std::string keyValues(strings[1], '\0');
  std::string backend(strings[2], '\0');
  for (auto* text : {&tracking, &keyValues, &backend}) {
    read(text->data(), text->size());
  }
  if (tracking != identity.tracking) {
    const auto [count, differing] = track_dump::differingParameters(tracking, identity.tracking);
    throw std::runtime_error(std::format("{} was tracked with another configuration ({} parameters differ{}): dump it again", path, count, differing));
  }
  PublishedTracks<Det> tracks;
  tracks.tracks.resize(header.tracks);
  tracks.offsets.resize(std::size_t{header.tracks} + 1U);
  tracks.references.resize(header.references);
  read(tracks.tracks.data(), tracks.tracks.size());
  read(tracks.offsets.data(), tracks.offsets.size());
  read(tracks.references.data(), tracks.references.size());
  if (tracks.offsets.front() != 0U || tracks.offsets.back() != tracks.references.size()) {
    throw std::runtime_error(path + ": the track offsets do not span the references");
  }
  return {std::move(tracks), TrackDumpRun{.tracksDigest = header.tracksDigest, .tracksClusterDigest = header.tracksClusterDigest, .keyValues = std::move(keyValues), .backend = std::move(backend)}};
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_TRACKDUMP_H_

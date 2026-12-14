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

/// \file VertexDump.h
/// \brief The primary vertexer's vertices of a run, written once
///        (`--dump-vertices <file>`) and read back beside the tracks of a
///        track dump instead of vertexing them again (`--vertices-from
///        <file>`), so that what is studied on them stands on fixed vertices.
///
/// The vertices are the vertexer's products as it publishes them
/// (`runPrimaryVertexing`): the vertex records and their contributors, track
/// indices in the published order. The file is a header, one string and the
/// two arrays, raw. The header holds what the vertices belong to:
///
/// - the tracks vertexed: their count and the run's `digest, tracks` and
///   `digest, tracks in clusters` (a track dump's, TrackDump.h);
/// - the beam line they were vertexed about;
/// - the vertexer's configuration: every GTRKPVertex<DET> parameter but the
///   association's, which moves no vertex, as `key=value` lines.
///
/// A reader refuses a file of another version or record layout, of other
/// tracks or beam line, and of another vertexer configuration: dump it
/// again. The MC labels are not written: a reader with the truth labels the
/// vertices anew (`primaryVertexLabels`).

#ifndef GTRK_STUDY_VERTEXDUMP_H_
#define GTRK_STUDY_VERTEXDUMP_H_

#include "GenericTracking/Tracking/Digest.h"
#include "GenericTracking/Workflow/BeamLine.h"
#include "GenericTracking/Workflow/PVertexParam.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Vertexing/PrimaryVertex.h"

#include "TrackDump.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace o2::gtrk::study
{

/// What a dump's vertices belong to: the tracks vertexed, the beam line and
/// the vertexer's configuration (file comment).
struct VertexDumpIdentity {
  std::uint32_t tracks = 0U;
  std::uint64_t tracksDigest = 0U;        ///< the tracks' `digest, tracks`
  std::uint64_t tracksClusterDigest = 0U; ///< the tracks' `digest, tracks in clusters`
  std::array<double, 6> beamLine{};       ///< x, y, z, sigma x, y, z [cm]
  std::string vertexing;                  ///< `vertexingParameters`
};

/// A dump's vertices and their contributors.
struct DumpedVertices {
  std::vector<PrimaryVertex> vertices;
  std::vector<std::uint32_t> contributors; ///< vertex v's are [firstContributor, firstContributor + contributors)
};

namespace vertex_dump
{

/// The format's version: a change of what is written, or of its meaning,
/// takes the next.
inline constexpr std::uint32_t kVersion = 1U;
inline constexpr std::array<char, 8> kMagic{'G', 'T', 'R', 'K', 'P', 'V', 'T', 'X'};
/// The parameter that moves no vertex, left out of the configuration.
inline constexpr std::string_view kAssociationKey = "associationLateHitPS";

struct Header {
  std::array<char, 8> magic = kMagic;
  std::uint32_t version = kVersion;
  std::uint32_t vertexBytes = 0U;
  std::uint32_t vertices = 0U;
  std::uint32_t contributors = 0U;
  std::uint32_t tracks = 0U;
  std::uint32_t vertexingBytes = 0U; // before the 8-byte fields: a header without padding
  std::uint64_t tracksDigest = 0U;
  std::uint64_t tracksClusterDigest = 0U;
  std::array<double, 6> beamLine{};
};

} // namespace vertex_dump

/// Every GTRKPVertex<DET> parameter as it stands but the association's, as
/// `key=value` lines in the parameter's order.
template <DetectorLayout Det>
[[nodiscard]] std::string vertexingParameters()
{
  return parameterValues(std::string{PVertexParam<Det>::Instance().getName()}, vertex_dump::kAssociationKey);
}

/// The identity of the vertices of \a tracks tracks, digested as
/// \a tracksDigest and \a tracksClusterDigest, about \a beamLine, under the
/// vertexer's configuration as it stands.
template <DetectorLayout Det>
[[nodiscard]] VertexDumpIdentity vertexDumpIdentity(std::uint32_t tracks, std::uint64_t tracksDigest, std::uint64_t tracksClusterDigest, const BeamLine& beamLine)
{
  return {
    .tracks = tracks,
    .tracksDigest = tracksDigest,
    .tracksClusterDigest = tracksClusterDigest,
    .beamLine = {beamLine.x, beamLine.y, beamLine.z, beamLine.sigmaX, beamLine.sigmaY, beamLine.sigmaZ},
    .vertexing = vertexingParameters<Det>(),
  };
}

/// \a vertices and their \a contributors, which belong to \a identity, to
/// \a path.
inline void writeVertexDump(const std::string& path, std::span<const PrimaryVertex> vertices, std::span<const std::uint32_t> contributors, const VertexDumpIdentity& identity)
{
  const vertex_dump::Header header{
    .vertexBytes = sizeof(PrimaryVertex),
    .vertices = static_cast<std::uint32_t>(vertices.size()),
    .contributors = static_cast<std::uint32_t>(contributors.size()),
    .tracks = identity.tracks,
    .vertexingBytes = static_cast<std::uint32_t>(identity.vertexing.size()),
    .tracksDigest = identity.tracksDigest,
    .tracksClusterDigest = identity.tracksClusterDigest,
    .beamLine = identity.beamLine,
  };
  auto out = openOutput(path, std::ios::binary);
  writeRaw(out, &header, 1U);
  writeRaw(out, identity.vertexing.data(), identity.vertexing.size());
  writeRaw(out, vertices.data(), vertices.size());
  writeRaw(out, contributors.data(), contributors.size());
  if (!out) {
    throw std::runtime_error("cannot write " + path);
  }
}

/// The vertices in \a path; std::runtime_error if the file is not a vertex
/// dump of this version and record layout, does not belong to \a identity
/// (other tracks, beam line or vertexer configuration), or its contributor
/// ranges do not lie in its contributors and its tracks.
[[nodiscard]] inline DumpedVertices readVertexDump(const std::string& path, const VertexDumpIdentity& identity)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot read " + path);
  }
  const auto read = [&](auto* data, std::size_t count) {
    if (!readRaw(in, data, count)) {
      throw std::runtime_error(path + " is cut short");
    }
  };
  vertex_dump::Header header;
  read(&header, 1U);
  if (header.magic != vertex_dump::kMagic) {
    throw std::runtime_error(path + " is not a vertex dump (--dump-vertices)");
  }
  if (header.version != vertex_dump::kVersion) {
    throw std::runtime_error(std::format("{} is a vertex dump of version {}, this build reads version {}: dump it again", path, header.version, vertex_dump::kVersion));
  }
  if (header.vertexBytes != sizeof(PrimaryVertex)) {
    throw std::runtime_error(std::format("{} holds vertex records of {} bytes, this build's are {}: dump it again", path, header.vertexBytes, sizeof(PrimaryVertex)));
  }
  const auto bytes = sizeof(header) + header.vertexingBytes + (std::size_t{header.vertices} * sizeof(PrimaryVertex)) + (std::size_t{header.contributors} * sizeof(std::uint32_t));
  if (std::filesystem::file_size(path) != bytes) {
    throw std::runtime_error(std::format("{} has {} bytes, its header promises {}", path, std::filesystem::file_size(path), bytes));
  }
  if (header.tracks != identity.tracks || header.tracksDigest != identity.tracksDigest || header.tracksClusterDigest != identity.tracksClusterDigest) {
    throw std::runtime_error(std::format("{} vertexed other tracks: {} tracks, digests {:016x} and {:016x} in clusters; these are {} tracks, {:016x} and {:016x}: dump it again", path, header.tracks,
                                         header.tracksDigest, header.tracksClusterDigest, identity.tracks, identity.tracksDigest, identity.tracksClusterDigest));
  }
  if (header.beamLine != identity.beamLine) {
    throw std::runtime_error(std::format("{} was vertexed about another beam line (--beam-width?): dump it again", path));
  }
  std::string vertexing(header.vertexingBytes, '\0');
  read(vertexing.data(), vertexing.size());
  if (vertexing != identity.vertexing) {
    const auto [count, differing] = track_dump::differingParameters(vertexing, identity.vertexing);
    throw std::runtime_error(std::format("{} was vertexed with another configuration ({} parameters differ{}): dump it again", path, count, differing));
  }
  DumpedVertices dumped;
  dumped.vertices.resize(header.vertices);
  dumped.contributors.resize(header.contributors);
  read(dumped.vertices.data(), dumped.vertices.size());
  read(dumped.contributors.data(), dumped.contributors.size());
  for (const auto& vertex : dumped.vertices) {
    if (std::uint64_t{vertex.firstContributor} + vertex.contributors > dumped.contributors.size()) {
      throw std::runtime_error(path + ": a vertex's contributors lie outside the contributor list");
    }
  }
  for (const auto t : dumped.contributors) {
    if (t >= header.tracks) {
      throw std::runtime_error(std::format("{}: contributor {} beyond the {} tracks", path, t, header.tracks));
    }
  }
  return dumped;
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_VERTEXDUMP_H_

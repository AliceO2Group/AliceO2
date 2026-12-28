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

/// \file Clusters.h
/// \brief O2's compact clusters as our clusters: the steps every format takes
///        (the ITS's and MFT's format is WorkflowITSMFT/Clusters.h's, ALICE
///        3's WorkflowTRK/TRK.h's).
///
/// Two steps, so that the second can be tested without a dictionary:
///
/// - `localClusters` gives each compact cluster the local position, errors
///   and pixel count of O2's ITS/MFT decode, `itsmft::ioutils::extractClusterData`:
///   the dictionary's position and `Err2X`/`Err2Z` for a common topology, the
///   pattern's centre of gravity with the dictionary's errors for a group, and
///   the pattern's centre of gravity with half-pitch errors for an invalid
///   pattern ID; and the pattern's row and column spans, the dictionary's or
///   the stream's. The closure in `o2-gtrk-cluster-closure` holds them to
///   O2's result.
/// - `toClusters` maps them into our sensor frame (Placement.h) and gives each
///   its readout frame as its time box (TimeEstPS.h), in O2's cluster order, so
///   that a cluster's index here is its index in O2's cluster arrays and the
///   MC labels carry over by index.
///
/// Every format takes the same two steps.

#ifndef GTRK_ALICE_CLUSTERS_H_
#define GTRK_ALICE_CLUSTERS_H_

#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Clustering/Cluster.h"

#include "CommonConstants/LHCConstants.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace o2::gtrk::alice
{

/// A compact cluster's position and errors in its sensor's local frame:
/// ALICE's, whose x `toClusters` moves by its origin into our sensor's frame.
/// ITS3's are in our sensor's frame already, origin 0 (WorkflowITS3/Clusters.h).
struct LocalCluster {
  std::uint32_t chip = 0;
  float x = 0.F;       ///< local x, across the rows [cm]
  float z = 0.F;       ///< local z, along the columns [cm]
  float sigma2X = 0.F; ///< [cm^2]
  float sigma2Z = 0.F;
  std::uint32_t nPixels = 0;
  std::uint8_t rowSpan = 0; ///< the pattern's rows
  std::uint8_t colSpan = 0; ///< the pattern's columns
};

/// How long a detector's readout frames are.
struct ReadoutFrames {
  std::int32_t lengthBC = 0;
};

/// The pattern of a cluster whose decode moved the pattern stream from
/// \a read to \a pattern: a group's or an invalid ID's, which the decode read
/// from the stream, read there again; else a common topology's, \a common(),
/// called only then.
template <typename Pattern, typename Iterator, typename Common>
[[nodiscard]] Pattern clusterPattern(Iterator read, Iterator pattern, const Common& common)
{
  if (pattern != read) {
    return Pattern{read};
  }
  return common();
}

/// Our clusters from the local ones, in the same order, our sensor's origin
/// at \a xOrigin in their local x: each with its readout frame of \a rofs,
/// O2's records of any format, as its time box, measured from the
/// timeframe's first orbit \a tfFirstOrbit. Throws std::runtime_error if a
/// record does not cover its clusters exactly and in order, or starts before
/// the timeframe.
template <std::ranges::random_access_range ROFRecords>
[[nodiscard]] std::vector<Cluster> toClusters(std::span<const LocalCluster> local, const ROFRecords& rofs, ReadoutFrames frames, std::uint32_t tfFirstOrbit, double xOrigin)
{
  if (frames.lengthBC <= 0) {
    throw std::runtime_error("readout frame length not set");
  }
  std::vector<Cluster> result(local.size());
  std::uint32_t next = 0;
  for (const auto& rof : rofs) {
    const auto& ir = rof.getBCData();
    if (ir.orbit < tfFirstOrbit) {
      throw std::runtime_error(std::format("a readout frame starts in orbit {}, before the timeframe's {}", ir.orbit, tfFirstOrbit));
    }
    if (std::cmp_not_equal(rof.getFirstEntry(), next) || rof.getNEntries() < 0 || next + static_cast<std::uint32_t>(rof.getNEntries()) > local.size()) {
      throw std::runtime_error(std::format("readout frame at orbit {} bc {} does not continue the clusters at {}", ir.orbit, ir.bc, next));
    }
    const auto startBC = (static_cast<std::int64_t>(ir.orbit - tfFirstOrbit) * o2::constants::lhc::LHCMaxBunches) + ir.bc;
    const auto box = frameBox(startBC, startBC + frames.lengthBC, 0);
    for (std::int32_t i = 0; i < rof.getNEntries(); ++i, ++next) {
      const auto& in = local[next];
      auto& out = result[next];
      out.chipID = in.chip;
      out.xLocal = static_cast<float>(static_cast<double>(in.x) - xOrigin);
      out.yLocal = in.z;
      out.sigmaXLocal = std::sqrt(in.sigma2X);
      out.sigmaYLocal = std::sqrt(in.sigma2Z);
      out.timePS = box.start;
      out.widthPS = box.width;
      out.rowSpan = in.rowSpan;
      out.colSpan = in.colSpan;
    }
  }
  if (next != local.size()) {
    throw std::runtime_error(std::format("the readout frames cover {} of {} clusters", next, local.size()));
  }
  return result;
}

/// The readout frames as \a rofs, O2's records of any format, lay them out:
/// O2 writes one record per frame of the timeframe, empty or not, so their
/// spacing is the frame length. That is the length the data were taken with,
/// whatever a configuration dump says: in the MC the ITS's comes from CCDB
/// (ITS/Config/AlpideParam, 198 BC) while the workflows' .ini files print the
/// parameter's default, 891. Throws std::runtime_error unless there are two
/// frames or more, evenly spaced.
template <std::ranges::random_access_range ROFRecords>
[[nodiscard]] ReadoutFrames readoutFrames(const ROFRecords& rofs)
{
  const auto count = static_cast<std::uint32_t>(std::ranges::size(rofs));
  if (count < 2U) {
    throw std::runtime_error("fewer than two readout frames: their length cannot be read off");
  }
  const auto spacing = [&rofs](std::uint32_t i) { return rofs[i + 1].getBCData().differenceInBC(rofs[i].getBCData()); };
  const auto length = spacing(0);
  for (std::uint32_t i = 1; i + 1 < count; ++i) {
    if (spacing(i) != length) {
      throw std::runtime_error(std::format("readout frames {} and {} are {} BC apart, frames 0 and 1 {}", i, i + 1, spacing(i), length));
    }
  }
  if (length <= 0) {
    throw std::runtime_error("readout frames out of order");
  }
  return {.lengthBC = static_cast<std::int32_t>(length)};
}

/// Throws std::runtime_error unless the records \a rofs of \a what are the
/// run's frame length \a lengthBC apart (`readoutFrames`). One record alone
/// has no spacing to check.
template <std::ranges::random_access_range ROFRecords>
void checkFrameLength(const ROFRecords& rofs, std::int32_t lengthBC, std::string_view what)
{
  if (std::ranges::size(rofs) < 2U) {
    return;
  }
  if (const auto spacing = readoutFrames(rofs).lengthBC; spacing != lengthBC) {
    throw std::runtime_error(std::format("{}: the readout frames are {} BC apart, the run's frame length is {} BC", what, spacing, lengthBC));
  }
}

} // namespace o2::gtrk::alice

#endif // GTRK_ALICE_CLUSTERS_H_

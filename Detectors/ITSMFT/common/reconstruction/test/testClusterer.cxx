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

/// \file testClusterer.cxx
/// \brief Check that the ITS/MFT clusterer groups exactly the connected pixels
///
/// The clusterer merges the pixels via the union-find links of ClustererThread::groups, while the column
/// cache stores group indices which may become obsolete once the referred group is merged to another one.
/// Resolving those links incorrectly splits a connected cluster in two (such patterns need >= 6 pixels
/// spanning >= 5 rows, so they are rare in ITS/MFT but common in FOCAL showers), while merging two groups
/// of the same circular pixel list, or a stale cache entry (e.g. left over by the previous chip), would
/// corrupt the clusters. Here the clusterer output is compared with a plain flood fill for every pattern
/// of a small grid and for random patterns of a larger one, also placed at the chip edges. The same
/// ClustererThread is reused for all patterns, as for the consecutive chips in the real processing.

#define BOOST_TEST_MODULE Test ITSMFT Clusterer
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "DataFormatsITSMFT/CompCluster.h"
#include "DataFormatsITSMFT/ClusterPattern.h"
#include "ITSMFTBase/SegmentationAlpide.h"
#include "ITSMFTReconstruction/Clusterer.h"
#include "ITSMFTReconstruction/PixelData.h"

using o2::itsmft::ChipPixelData;
using o2::itsmft::Clusterer;
using o2::itsmft::CompCluster;
using o2::itsmft::PixelData;

using Pixel = std::pair<int, int>; ///< row, column
using PixelSet = std::set<Pixel>;

namespace
{

/// pixels of every cluster found by the clusterer in the provided (unmasked) pixel pattern
std::vector<PixelSet> clusterize(const std::vector<Pixel>& pattern)
{
  static Clusterer clusterer; // no dictionary loaded -> all patterns are streamed explicitly
  static Clusterer::ClustererThread thread(&clusterer, 0);
  ChipPixelData chipData;
  chipData.setChipID(0);
  auto& pixels = chipData.getData();
  for (const auto& p : pattern) {
    pixels.emplace_back(uint16_t(p.first), uint16_t(p.second));
  }
  std::sort(pixels.begin(), pixels.end()); // the clusterer expects the pixels ordered by column, then by row
  o2::itsmft::CompClusCont compClusters;
  o2::itsmft::PatternCont patterns;
  if (pixels.size() == 1) {
    thread.finishChipSingleHitFast(0, &chipData, &compClusters, &patterns, nullptr, nullptr);
  } else {
    thread.initChip(&chipData, 0);
    for (uint32_t ip = 1; ip < pixels.size(); ip++) {
      thread.updateChip(&chipData, ip);
    }
    thread.finishChip(&chipData, &compClusters, &patterns, nullptr, nullptr);
  }
  // decode the explicitly streamed patterns back to pixel sets
  std::vector<PixelSet> clusters;
  size_t pattPos = 0;
  for (const auto& compClus : compClusters) {
    BOOST_REQUIRE_EQUAL(compClus.getPatternID(), CompCluster::InvalidPatternID);
    BOOST_REQUIRE(pattPos + 2 <= patterns.size());
    int rowSpan = patterns[pattPos++], colSpan = patterns[pattPos++];
    int nBytes = (rowSpan * colSpan + 7) / 8;
    BOOST_REQUIRE(pattPos + nBytes <= patterns.size());
    PixelSet clus;
    for (int ir = 0; ir < rowSpan; ir++) {
      for (int ic = 0; ic < colSpan; ic++) {
        int nbits = ir * colSpan + ic;
        if (patterns[pattPos + (nbits >> 3)] & (0x1 << (7 - (nbits % 8)))) {
          clus.emplace(compClus.getRow() + ir, compClus.getCol() + ic);
        }
      }
    }
    pattPos += nBytes;
    clusters.push_back(std::move(clus));
  }
  BOOST_REQUIRE_EQUAL(pattPos, patterns.size());
  // the clusters must be streamed in the order of their 1st pixel in the column-major order of the chip data
  auto firstPixel = [](const PixelSet& clus) {
    return *std::min_element(clus.begin(), clus.end(), [](const Pixel& a, const Pixel& b) { return std::make_pair(a.second, a.first) < std::make_pair(b.second, b.first); });
  };
  for (size_t i = 1; i < clusters.size(); i++) {
    auto prev = firstPixel(clusters[i - 1]), curr = firstPixel(clusters[i]);
    BOOST_REQUIRE(std::make_pair(prev.second, prev.first) < std::make_pair(curr.second, curr.first));
  }
  std::sort(clusters.begin(), clusters.end());
  return clusters;
}

/// reference clustering: flood fill over the 8 (or 4, if diagonal clusters are disabled) neighbours
std::vector<PixelSet> floodFill(const std::vector<Pixel>& pattern)
{
  PixelSet left(pattern.begin(), pattern.end());
  std::vector<PixelSet> clusters;
  while (!left.empty()) {
    PixelSet clus;
    std::vector<Pixel> stack{*left.begin()};
    left.erase(left.begin());
    while (!stack.empty()) {
      auto pix = stack.back();
      stack.pop_back();
      clus.insert(pix);
      for (int dr = -1; dr <= 1; dr++) {
        for (int dc = -1; dc <= 1; dc++) {
#ifndef _ALLOW_DIAGONAL_ALPIDE_CLUSTERS_
          if (dr != 0 && dc != 0) {
            continue;
          }
#endif
          auto neighbour = left.find({pix.first + dr, pix.second + dc});
          if (neighbour != left.end()) {
            stack.push_back(*neighbour);
            left.erase(neighbour);
          }
        }
      }
    }
    clusters.push_back(std::move(clus));
  }
  std::sort(clusters.begin(), clusters.end());
  return clusters;
}

std::string toString(const std::vector<Pixel>& pattern)
{
  std::string s;
  for (const auto& p : pattern) {
    s += "(" + std::to_string(p.first) + "," + std::to_string(p.second) + ")";
  }
  return s;
}

} // namespace

/// smallest pattern (6 pixels, 6 rows) which the clusterer used to split in two
BOOST_AUTO_TEST_CASE(ClustererSplitPattern)
{
  const std::vector<Pixel> pattern{{10, 20}, {12, 20}, {13, 20}, {15, 20}, {11, 21}, {14, 21}};
  auto clusters = clusterize(pattern);
  BOOST_REQUIRE_EQUAL(clusters.size(), 1);
  BOOST_CHECK_EQUAL(clusters[0].size(), pattern.size());
  BOOST_CHECK(clusters == floodFill(pattern));
}

/// every pattern of a 3 columns x 6 rows grid
BOOST_AUTO_TEST_CASE(ClustererExhaustiveSmallGrid)
{
  constexpr int NCols = 3, NRows = 6, Row0 = 7, Col0 = 5;
  int nFailed = 0;
  for (uint32_t mask = 1; mask < (0x1u << (NCols * NRows)); mask++) {
    std::vector<Pixel> pattern;
    for (int ic = 0; ic < NCols; ic++) {
      for (int ir = 0; ir < NRows; ir++) {
        if (mask & (0x1u << (ic * NRows + ir))) {
          pattern.emplace_back(Row0 + ir, Col0 + ic);
        }
      }
    }
    if (clusterize(pattern) != floodFill(pattern) && ++nFailed < 10) {
      BOOST_ERROR("clusterer disagrees with flood fill for " + toString(pattern));
    }
  }
  BOOST_CHECK_EQUAL(nFailed, 0);
}

/// random patterns on a grid of NRows x NCols placed at (Row0, Col0), including large connected blobs
static int checkRandomGrid(int NRows, int NCols, int Row0, int Col0, int nPatterns, uint32_t seed)
{
  std::mt19937 rnd(seed);
  std::uniform_real_distribution<float> uni(0.f, 1.f);
  int nFailed = 0;
  for (int it = 0; it < nPatterns; it++) {
    float occupancy = 0.15f + 0.7f * uni(rnd);
    std::vector<Pixel> pattern;
    for (int ic = 0; ic < NCols; ic++) {
      for (int ir = 0; ir < NRows; ir++) {
        if (uni(rnd) < occupancy) {
          pattern.emplace_back(Row0 + ir, Col0 + ic);
        }
      }
    }
    if (pattern.empty()) {
      continue;
    }
    if (clusterize(pattern) != floodFill(pattern) && ++nFailed < 10) {
      BOOST_ERROR("clusterer disagrees with flood fill for " + toString(pattern));
    }
  }
  return nFailed;
}

/// random patterns on a larger grid, including large connected blobs
BOOST_AUTO_TEST_CASE(ClustererRandomLargeGrid)
{
  BOOST_CHECK_EQUAL(checkRandomGrid(40, 12, 3, 11, 2000, 0xc1057e8), 0);
}

/// random patterns touching the chip edges: 1st/last row and column
BOOST_AUTO_TEST_CASE(ClustererRandomChipEdges)
{
  constexpr int NRows = 40, NCols = 12;
  constexpr int LastRow0 = o2::itsmft::SegmentationAlpide::NRows - NRows, LastCol0 = o2::itsmft::SegmentationAlpide::NCols - NCols;
  for (auto [row0, col0] : {std::pair{0, 0}, std::pair{0, LastCol0}, std::pair{LastRow0, 0}, std::pair{LastRow0, LastCol0}}) {
    BOOST_CHECK_EQUAL(checkRandomGrid(NRows, NCols, row0, col0, 500, 0xed9e + row0 + col0), 0);
  }
}

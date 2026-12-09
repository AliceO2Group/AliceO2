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
/// The clusterer merges preclusters via the index links of ClustererThread::preClusters, while the
/// column buffers cache precluster indices which may become obsolete once the referred precluster is
/// merged to another one. Resolving those links incorrectly splits a connected cluster in two (such
/// patterns need >= 6 pixels spanning >= 5 rows, so they are rare in ITS/MFT but common in FOCAL
/// showers). Here the clusterer output is compared with a plain flood fill for every pattern of a
/// small grid and for random patterns of a larger one.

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

/// random patterns on a larger grid, including large connected blobs
BOOST_AUTO_TEST_CASE(ClustererRandomLargeGrid)
{
  constexpr int NCols = 12, NRows = 40, Row0 = 3, Col0 = 11;
  std::mt19937 rnd(0xc1057e8);
  std::uniform_real_distribution<float> uni(0.f, 1.f);
  int nFailed = 0;
  for (int it = 0; it < 2000; it++) {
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
  BOOST_CHECK_EQUAL(nFailed, 0);
}

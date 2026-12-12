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

#ifndef O2_RICH_CLUSTERER_H
#define O2_RICH_CLUSTERER_H
#include "DataFormatsRICH/Cluster.h"
#include <limits>
#include <stdexcept>
#include <vector>
namespace o2::rich
{
// Identity clustering for the first reconstruction version. No new response
// effects; the digit index remains the original per-event index.
inline std::vector<Cluster> clusterize(const std::vector<Digit>& digits)
{
  if (digits.size() > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error("Too many digits in one event");
  }
  std::vector<Cluster> clusters;
  clusters.reserve(digits.size());
  for (uint32_t i = 0; i < digits.size(); ++i) {
    clusters.emplace_back(digits[i], i);
  }
  return clusters;
}
} // namespace o2::rich
#endif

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

#ifndef O2_RICH_GAS_RECONSTRUCTION_H
#define O2_RICH_GAS_RECONSTRUCTION_H
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace o2::rich::reco
{
// All radial distances in cm. Disjoint [lower, upper) annuli.
using GasEdges = std::array<double, 6>;
inline constexpr GasEdges defaultGasEdges{0., .32, .70, 1.05, 1.40, 2.00};
inline void validateGasEdges(const GasEdges& e)
{
  if (e.front() != 0.)
    throw std::invalid_argument("Gas edges must start at zero");
  for (size_t i = 1; i < e.size(); ++i)
    if (!std::isfinite(e[i]) || e[i] <= e[i - 1])
      throw std::invalid_argument("Gas edges must be finite and strictly increasing");
}
inline int gasAnnulus(double distance, const GasEdges& e = defaultGasEdges)
{
  if (!std::isfinite(distance) || distance < e.front() || distance >= e.back())
    return -1;
  return int(std::upper_bound(e.begin(), e.end(), distance) - e.begin()) - 1;
}
struct GasCounts {
  std::array<uint64_t, 5> cells{}, charge{}, gasLabels{}, matchedGasLabels{};
  std::array<uint64_t, 5> aboveCharge{}; // >=2,3,4,5,6 inside legacy 1.41 cm radius
  uint64_t cell = 0, totalCharge = 0, cellFar = 0, totalChargeFar = 0, cellClose1 = 0, totalChargeClose1 = 0, cellClose2 = 0, totalChargeClose2 = 0, maxCharge = 0;
  void add(double distance, uint32_t q, unsigned gas, unsigned matched, const GasEdges& edges = defaultGasEdges)
  {
    if (!std::isfinite(distance) || distance < 0.)
      return;
    const int i = gasAnnulus(distance, edges);
    if (i >= 0) {
      ++cells[i];
      charge[i] += q;
      gasLabels[i] += gas;
      matchedGasLabels[i] += matched;
    }
    if (distance < 1.41) {
      ++cell;
      totalCharge += q;
      maxCharge = std::max(maxCharge, uint64_t(q));
      for (unsigned k = 0; k < aboveCharge.size(); ++k)
        if (q >= k + 2)
          ++aboveCharge[k];
    }
    if (distance >= 1.41 && distance < 2.) {
      ++cellFar;
      totalChargeFar += q;
    }
    if (distance < .70) {
      ++cellClose1;
      totalChargeClose1 += q;
    }
    if (distance >= 1.0 && distance <= 1.41) {
      ++cellClose2;
      totalChargeClose2 += q;
    }
  }
};
} // namespace o2::rich::reco
#endif

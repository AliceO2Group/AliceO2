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

#include "RICHReconstruction/GasReconstruction.h"
#include <cassert>
#include <iostream>
#include <limits>
using namespace o2::rich::reco;
int main()
{
  validateGasEdges(defaultGasEdges);
  assert(gasAnnulus(0) == 0 && gasAnnulus(.32) == 1 && gasAnnulus(.70) == 2 && gasAnnulus(1.05) == 3 && gasAnnulus(1.40) == 4 && gasAnnulus(2.) == -1);
  assert(gasAnnulus(-1) == -1 && gasAnnulus(std::numeric_limits<double>::quiet_NaN()) == -1);
  GasCounts c;
  c.add(.1, 1, 1, 1);
  c.add(.7, 3, 2, 1);
  c.add(1.2, 6, 1, 0);
  c.add(1.41, 2, 1, 1);
  c.add(1.9, 1, 0, 0);
  c.add(2., 5, 0, 0);
  assert((c.cells == std::array<uint64_t, 5>{1, 0, 1, 1, 2}));
  assert((c.charge == std::array<uint64_t, 5>{1, 0, 3, 6, 3}));
  assert(c.cell == 3 && c.totalCharge == 10 && c.cellFar == 2 && c.totalChargeFar == 3 && c.cellClose1 == 1 && c.cellClose2 == 2 && c.maxCharge == 6);
  assert((c.aboveCharge == std::array<uint64_t, 5>{2, 2, 1, 1, 1}));
  assert(c.matchedGasLabels[2] == 1 && c.gasLabels[2] == 2);
  bool rejected = false;
  try {
    validateGasEdges({0, 1, 1, 2, 3, 4});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  std::cout << "PASS: gas annulus boundaries, legacy regions, charge thresholds, mixed-label accounting and invalid edges\n";
}

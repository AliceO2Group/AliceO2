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

/// \file GPUTPCGMPolynomialField.cxx
/// \author Sergey Gorbunov, David Rohr

#include "GPUTPCGMPolynomialField.h"
using namespace o2::gpu;

#include "GPUCommonConstants.h"
#include <iostream>
#include <iomanip>
#include <limits>

using namespace std;

void GPUTPCGMPolynomialField::Print() const
{
  const double kCLight = gpu_common_constants::kCLight;
  typedef std::numeric_limits<float> flt;
  cout << std::scientific;
  cout << std::setprecision(flt::max_digits10 + 2);
  cout << " nominal field " << mNominalBz << " [kG * (2.99792458E-4 GeV/c/kG/cm)]"
       << " == " << mNominalBz / kCLight << " [kG]" << endl;

  auto printArray = [](const char* name, const float* v, int32_t n) {
    cout << " " << name << " = { ";
    for (int32_t i = 0; i < n; i++) {
      cout << v[i] << (i < n - 1 ? ", " : " };");
    }
    cout << endl;
  };
  printArray("TpcBx[NTPCM]", mTpcBx, NTPCM);
  printArray("TpcBy[NTPCM]", mTpcBy, NTPCM);
  printArray("TpcBz[NTPCM]", mTpcBz, NTPCM);
  cout << "TRD field: \n"
       << endl;
  printArray("TrdBx[NTRDM]", mTrdBx, NTRDM);
  printArray("TrdBy[NTRDM]", mTrdBy, NTRDM);
  printArray("TrdBz[NTRDM]", mTrdBz, NTRDM);
  cout << "ITS field: \n"
       << endl;
  printArray("ItsBx[NITSM]", mItsBx, NITSM);
  printArray("ItsBy[NITSM]", mItsBy, NITSM);
  printArray("ItsBz[NITSM]", mItsBz, NITSM);
}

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

/// \file GPUTRDRecoParam.cxx
/// \brief Error parameterizations and helper functions for TRD reconstruction
/// \author Ole Schmidt

#include "GPUO2InterfaceConfiguration.inc"
#include "GPUSettings.h"
#include "GPUTRDRecoParam.h"
#include "GPUCommonLogger.h"
#include "GPUCommonMath.h"

using namespace o2::gpu;

// error parameterizations taken from http://cds.cern.ch/record/2724259 Appendix A
void GPUTRDRecoParam::init(float bz, const GPUSettingsRec* rec)
{
  float resRPhiIdeal = 0.04f;
  float resVsTanPhiMisalign = 0.f;
  if (rec) {
    resRPhiIdeal = rec->trd.trkltResRPhiIdeal;
    resVsTanPhiMisalign = rec->trd.trkltResVsTanPhiMisalign;
    mPileUpRangeBefore = -rec->trd.pileupBwdNBC;
    mPileUpRangeAfter = rec->trd.pileupFwdNBC;
  }
#ifndef GPUCA_STANDALONE
  else {
    const auto& rtrd = GPU_GET_CONFIG(GPUSettingsRecTRD);
    resRPhiIdeal = rtrd.trkltResRPhiIdeal;
    resVsTanPhiMisalign = rtrd.trkltResVsTanPhiMisalign;
    mPileUpRangeBefore = -rtrd.pileupBwdNBC;
    mPileUpRangeAfter = rtrd.pileupFwdNBC;
  }
#endif

  if (CAMath::Abs(CAMath::Abs(bz) - 2) < 0.1) {
    if (bz > 0) {
      // magnetic field +0.2 T
      mRPhiC2 = 0.098f;
    } else {
      // magnetic field -0.2 T
      mRPhiC2 = 0.098f;
    }
  } else if (CAMath::Abs(CAMath::Abs(bz) - 5) < 0.1) {
    if (bz > 0) {
      // magnetic field +0.5 T
      mRPhiC2 = 0.058f;
    } else {
      // magnetic field -0.5 T
      mRPhiC2 = 0.072f;
    }
  } else {
    LOGP(warning, "No error parameterization available for Bz= {}. Keeping default value (sigma_y = const. = 1cm)", bz);
  }

  mRPhiA = resRPhiIdeal;
  mRPhiATgp = resVsTanPhiMisalign;
  mLorentzAngle = -0.02f + 0.13f * bz / 5.f;

  mDyA2 = 6e-3f;
  mDyC2 = 0.3f;

  LOGP(info, "Loaded parameterizations for Bz={}: PhiRes:[{},{},{},{}] DyRes:[{},{},{}]",
       bz, mRPhiA, mRPhiATgp, mLorentzAngle, mRPhiC2, mDyA2, mLorentzAngle, mDyC2);
       
       
  const float overlapScoreParam[3][2][9] = 
  {
    { {0.195856f, 1.05121f, 0.203108f, 0.513477f, 1.26856f, 0.282112f, 1.79412f, -0.439373f, 0.408867f},
    {-0.000589068f, -0.00164446f, 0.00100598f, -0.00205871f, -0.0045136f, 0.000519476f, -0.00778128f, 0.f, 0.000257849f}
    }, {
    {0.0764422f, 0.846378f, 0.261164f, 0.511735f, 0.699029f, 0.120995f, 0.765208f, 0.412874f, 0.204629f},
    {0.f, 0.f, 0.f, -0.00205027f, -0.00169903f, 0.000698104f, -0.00270737f, 0.f, 0.000408463f}
    }, {
    {0.175416f, 0.914752f, 0.197475f, 0.529866f, 0.464709f, 0.0564778f, 0.336013f, 0.805357f, 0.0788104f},
    {0.000503446f, -0.00184449f, 0.000721763f, -0.00227203f, -0.00067864f, 0.000457029f, -0.000983685f, 0.f, -1.06797e-06f}
    }
  };
  
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 9; k++) {
        mOverlapScoreParam[i][j][k] = overlapScoreParam[i][j][k];
      }
    }
  }
}

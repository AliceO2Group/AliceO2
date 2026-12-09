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
    { {0.235202f, 1.11702f, 0.192681f, 0.522925f, 1.39245f, 0.303442f, 1.96966f, -0.347881f, 0.44002f},
    {-0.0011056f, -0.000532017f, 0.00166802f, -0.00215155f, -0.00435911f, 0.000870383f, -0.00830074f, 0.f, 0.000229988f}
    }, {
    {0.041471f, 0.950007f, 0.282576f, 0.538339f, 0.756147f, 0.124732f, 0.892118f, 0.442689f, 0.21743f},
    {0.f, 0.f, 0.f, -0.00258582f, -0.00108264f, 0.00104297f, -0.00291544f, 0.f, 0.000766657f}
    }, {
    {0.160181f, 0.928207f, 0.15889f, 0.548941f, 0.509354f, 0.0597503f, 0.386907f, 0.790513f, 0.089888f},
    {0.000558787f, -0.00126302f, 0.00168555f, -0.00270191f, -0.000373911f, 0.000582282f, -0.000791506f, 0.f, 0.000150781f}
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

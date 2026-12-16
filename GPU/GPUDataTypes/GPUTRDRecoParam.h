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

/// \file RecoParam.h
/// \brief Error parameterizations and helper functions for TRD reconstruction
/// \author Ole Schmidt

#ifndef O2_GPU_TRD_RECOPARAM_H
#define O2_GPU_TRD_RECOPARAM_H

#include "GPUCommonDef.h"
#include "GPUCommonRtypes.h"
#include "GPUCommonArray.h"
#include "GPUCommonMath.h"
#ifndef GPUCA_GPUCODE_DEVICE
#include <array>
#endif

namespace o2
{
namespace gpu
{
struct GPUSettingsRec;

class GPUTRDRecoParam
{
 public:
  GPUTRDRecoParam() = default;
  GPUTRDRecoParam(const GPUTRDRecoParam&) = default;
  ~GPUTRDRecoParam() = default;

  /// Load parameterization for given magnetic field
  void init(float bz, const GPUSettingsRec* rec = nullptr);

#if !defined(GPUCA_GPUCODE_DEVICE)
  /// Recalculate tracklet covariance based on phi angle of related track
  GPUd() void recalcTrkltCov(const float tilt, const float snp, const float rowSize, std::array<float, 3>& cov, const float pull = 0., const int occupancy = 0, const float overlapScore = 1.) const
  {
    recalcTrkltCov(tilt, snp, rowSize, cov.data(), pull, occupancy, overlapScore);
  }
#endif
  enum EGPUTRDRecoParam { kNMCMRowsPerChamber = 16,
                          kNMCMRows = 8640 };

  GPUd() void recalcTrkltCov(const float tilt, const float snp, const float rowSize, float* cov, const float pull = 0., const int occupancy = 0, const float overlapScore = 1.) const;
  GPUd() float getRPhiRes(float snp, float pull = 0.f, int occupancy = 0, float overlapScore = 1.) const;
  GPUd() float getDyRes(float snp, int occupancy = 0) const { return mDyA2 + mDyC2 * (snp - mLorentzAngle) * (snp - mLorentzAngle) + mOccDyA * occupancy; } // a^2 + c^2 * (snp - b)^2
  GPUd() float convertAngleToDy(float snp) const { return 3.f * snp / CAMath::Sqrt(1 - snp * snp); }                                                        // when calibrated, sin(phi) = (dy / xDrift) / sqrt(1+(dy/xDrift)^2) works well
  GPUd() double getDyLikelihood(float snp, float slope, int occupancy = 0) const;
  GPUd() double getZLikelihood(float deltaZ, float padLength, float sigmaZtrk) const;
  GPUd() float getCorrYDy(float snp) const { return ((snp < mLorentzAngle) ? CAMath::Sqrt(mCorrYDyA + mCorrYDyCM * (snp - mLorentzAngle) * (snp - mLorentzAngle)) : CAMath::Sqrt(mCorrYDyA + mCorrYDyCP * (snp - mLorentzAngle) * (snp - mLorentzAngle))); }
  GPUd() float getPileUpProbTracklet(int nBC, bool withChargeInfo, bool Q0 = true, bool Q1 = true) const;
  GPUd() float getPileUpProbTrack(int nBC, std::array<int, 6> Q0, std::array<int, 6> Q1) const;
  GPUd() float getOverlapScore(int Q0, int Q1, int Q2, float corr, float TPCdEdxTot, int occupancy) const;
  GPUd() float getOverlapScore2D(int type, float x, float y, int occupancy) const;
  GPUd() float getOverlapMainParam(int type, float x, float y, int occupancy) const;
  GPUd() float getOverlapLowQParam(int type, float x, int occupancy) const;

  /// Get tracklet z correction coefficient for track-eta based corraction
  GPUd() float getZCorrCoeffNRC() const { return mZCorrCoefNRC; }

  /// Get BC intervals for pile-up
  GPUd() int getPileUpRangeBefore() const { return mPileUpRangeBefore; }
  GPUd() int getPileUpRangeAfter() const { return mPileUpRangeAfter; }
  
  // MCM status object
  GPUd() void SetMCMStatus(int iMCMRow, uint8_t status) { mMCMStatus[iMCMRow] = status; }
  GPUd() bool GetIsMCMMasked(int chamber, int row, int col) const { return (mMCMStatus[kNMCMRowsPerChamber * chamber + row] & (uint8_t(1) << col)); }

 private:
  // tracklet error parameterization depends on the magnetic field
  float mLorentzAngle{0.f};
  // rphi
  float mRPhiA{1.f};    ///< parameterization for tracklet position resolution
  float mRPhiATgp{1.f}; ///< parameterization for tracklet position resolution
  float mRPhiC2{0.f};   ///< parameterization for tracklet position resolution
  // angle
  float mDyA2{6e-3f}; ///< parameterization for tracklet angular resolution
  float mDyC2{0.3f};  ///< parameterization for tracklet angular resolution
  // variation in y when dy variates by one sigma (= cov / sigma_dy = corr * sigma_y) for tracklet (valid within ~[-0.6,0.6] of dy_trklt-dy_trk)
  float mCorrYDyA{9e-4f};
  float mCorrYDyCM{1.1e-2f}; ///< parametrization for negative snp
  float mCorrYDyCP{2.8e-2f}; ///< parametrization for positive snp
  // error parametrization vs angular pull (pol2)
  float mPullA{2.3e-3f};
  float mPullB{0.033f};
  // error parametrization of y position vs occupancy defined as ntracklets within chamber (prop to sqrt(occupancy))
  float mOccA{3.3e-4f};
  // error parametrization for dy vs occupancy defined as ntracklets within chamber (prop to sqrt(occupancy))
  float mOccDyA{2.5e-4f};
  // error parametrization vs overlap score
  float mOverlapA{1.21f};
  float mOverlapB{3.47f};
  // slope likelihood parametrization with Gaussian core and left and right exponential tails
  float mDyExpA{1.78f};
  float mDyExpC{-1.65f};
  float mDyExpNormA{1.96e-3f};
  float mDyExpNormC{0.21f};

  // array with values of overlap score depending on charge correlations
  // function with 9 parameters, for 3 charge correlations, and 2 parameters for occupancy dependence
  float mOverlapScoreParam[3][2][9]{};

  float mZCorrCoefNRC{1.4f}; ///< tracklet z-position depends linearly on track dip angle

  // pile-up prob parametrization, depending on charges
  // default parametrization, all tracklets
  int mPileUpRangeBefore{-130}; ///< maximal number of BC for which pile-up from previous collision has an influence
  int mPileUpMaxProb{0};        ///< number of BC with respect to triggered BC for the event with maximal probability
  int mPileUpRangeAfter{70};    ///< maximal number of BC for which pile-up from next collision has an influence
  // tracklets with Q0!=0 and Q1!=0
  int mPileUpRangeBefore11{-130}; ///< maximal number of BC for which pile-up from previous collision has an influence
  int mPileUpMaxProb11{0};        ///< number of BC with respect to triggered BC for the event with maximal probability
  int mPileUpRangeAfter11{30};    ///< maximal number of BC for which pile-up from next collision has an influence
  // tracklets with Q0=0 and Q1!=0
  int mPileUpRangeBefore01{-80}; ///< maximal number of BC for which pile-up from previous collision has an influence
  int mPileUpMaxProb01{30};      ///< number of BC with respect to triggered BC for the event with maximal probability
  int mPileUpRangeAfter01{70};   ///< maximal number of BC for which pile-up from next collision has an influence
  // tracklets with Q0!=0 and Q1=0
  int mPileUpRangeBefore10{-130}; ///< maximal number of BC for which pile-up from previous collision has an influence
  int mPileUpMaxProb10{-60};      ///< number of BC with respect to triggered BC for the event with maximal probability
  int mPileUpRangeAfter10{30};    ///< maximal number of BC for which pile-up from next collision has an influence
  // tracklets with Q0=0 and Q1=0
  int mPileUpRangeBefore00{-10}; ///< maximal number of BC for which pile-up from previous collision has an influence
  int mPileUpMaxProb00{22};      ///< number of BC with respect to triggered BC for the event with maximal probability
  int mPileUpRangeAfter00{40};   ///< maximal number of BC for which pile-up from next collision has an influence
  
  // MCM status (whether they are masked in hardware). It is constant within one run, so needs to be initialized only once
  uint8_t mMCMStatus[kNMCMRows]{};

  ClassDefNV(GPUTRDRecoParam, 5);
};

/// Get tracklet r-phi resolution for given phi angle
/// Resolution depends on the track angle sin(phi) = snp and is approximated by the formula
/// sigma_y(snp) = sqrt(a^2 + c^2 * (snp - b)^2)
/// more details are given in http://cds.cern.ch/record/2724259 in section 5.3.3
/// \param phi angle of related track
/// \return sigma_y^2 of tracklet
/// also depend on absolute pull and on chamber occupancy
GPUdi() float GPUTRDRecoParam::getRPhiRes(float snp, float pull, int occupancy, float overlapScore) const
{
  // flat uncertainty + radial-alignment uncertainty depending on tan(phi)
  float tgp = (CAMath::Abs(snp) < 0.99999f) ? CAMath::Abs(snp) / CAMath::Sqrt(1 - snp * snp) : 1e6;
  float resIdeal = mRPhiA + mRPhiATgp * tgp;
  if (pull > 10) {
    // parametrization does not really work well for such large pull values
    pull = 10.f;
  }
  float resPull = mPullA * pull * pull + mPullB * pull; // parametrization as pol2 summed in quadrature
  float resOccupancy = mOccA * occupancy;               // parametrization as sqrt() summed in quadrature
  float resOverlap = overlapScore >= 1.f ? 0.f : mOverlapA * (CAMath::Exp(-mOverlapB * overlapScore) - CAMath::Exp(-mOverlapB * 1.f)); // ensures 0 error for overlapScore = 1
  return (resIdeal * resIdeal + mRPhiC2 * (snp - mLorentzAngle) * (snp - mLorentzAngle) + resPull * resPull + resOccupancy + resOverlap * resOverlap);
}

GPUdi() void GPUTRDRecoParam::recalcTrkltCov(const float tilt, const float snp, const float rowSize, float* cov, const float pull, const int occupancy, const float overlapScore) const
{
  float t2 = tilt * tilt;      // tan^2 (tilt)
  float c2 = 1.f / (1.f + t2); // cos^2 (tilt)
  float sy2 = getRPhiRes(snp, CAMath::Abs(pull), occupancy, overlapScore);
  float sz2 = rowSize * rowSize / 12.f;
  cov[0] = c2 * (sy2 + t2 * sz2);
  cov[1] = c2 * tilt * (sz2 - sy2);
  cov[2] = c2 * (t2 * sy2 + sz2);
}

GPUdi() double GPUTRDRecoParam::getDyLikelihood(float snp, float slope, int occupancy) const
{
  // Gaussian + left exponential + right exponential
  double likelihood = CAMath::Exp(-0.5f * (slope - GPUTRDRecoParam::convertAngleToDy(snp)) * (slope - GPUTRDRecoParam::convertAngleToDy(snp)) / GPUTRDRecoParam::getDyRes(snp, occupancy));

  // Normalization for the exponential is parametrized with respect to the Gaussian, it is smaller at lorentz angle
  double expNorm = CAMath::Sqrt(mDyExpNormA + mDyExpNormC * (snp - mLorentzAngle) * (snp - mLorentzAngle));
  if (slope < convertAngleToDy(snp)) {
    // left tail in this case, larger tail for large positive snp
    likelihood += expNorm * CAMath::Exp((mDyExpA + mDyExpC * (snp - mLorentzAngle)) * (slope - GPUTRDRecoParam::convertAngleToDy(snp)));
  } else {
    // right tail, larger tail for large negative snp
    likelihood += expNorm * CAMath::Exp(-(mDyExpA - mDyExpC * (snp - mLorentzAngle)) * (slope - GPUTRDRecoParam::convertAngleToDy(snp)));
  }

  // Normalized such that likelihood is 1 when track angle and tracklet slope agree, and always lower than 1 otherwise (such that -log(likelihood) is always positive)
  likelihood /= (1.f + expNorm);
  return likelihood;
}

GPUdi() double GPUTRDRecoParam::getZLikelihood(float deltaZ, float padLength, float sigmaZtrk) const
{
  // logistic function as approximation of convolution between uniform tracklet Z and gaussian track, depends on sqrt(3)/pi times the track resolution
  // normalized so that maximum is 1
  double lmax = 1.f / (1.f + CAMath::Exp(-0.5f * padLength / 0.5513f / sigmaZtrk)) - 1.f / (1.f + CAMath::Exp(0.5f * padLength / 0.5513f / sigmaZtrk));
  return 1.f / lmax / (1.f + CAMath::Exp((deltaZ - 0.5f * padLength) / 0.5513f / sigmaZtrk)) - 1.f / lmax / (1.f + CAMath::Exp((deltaZ + 0.5f * padLength) / 0.5513f / sigmaZtrk));
}

GPUdi() float GPUTRDRecoParam::getPileUpProbTracklet(int nBC, bool withChargeInfo, bool Q0, bool Q1) const
{
  // get the probability that the tracklet with charges Q0 and Q1 belongs to a given BC, with a (signed) distance nBC from the TRD-triggered BC
  // parametrization depends on whether charges are 0 (bool is false) or not (bool is true)

  float prob = 0.;

  int maxBC = mPileUpRangeAfter;
  int minBC = mPileUpRangeBefore;
  int maxProbBC = mPileUpMaxProb;
  if (nBC <= mPileUpRangeBefore || nBC >= mPileUpRangeAfter) {
    return prob;
  }

  if (withChargeInfo) {
    if (Q0 && Q1) {
      maxBC = mPileUpRangeAfter11;
      minBC = mPileUpRangeBefore11;
      maxProbBC = mPileUpMaxProb11;
    }
    if (!Q0 && Q1) {
      maxBC = mPileUpRangeAfter01;
      minBC = mPileUpRangeBefore01;
      maxProbBC = mPileUpMaxProb01;
    }
    if (Q0 && !Q1) {
      maxBC = mPileUpRangeAfter10;
      minBC = mPileUpRangeBefore10;
      maxProbBC = mPileUpMaxProb10;

      // if Q1 = 0, there is a second maximum at nBC=0, probably due to tracklets with low energy loss in the drift/TR regions
      // so we enlarge the probability around there
      if (nBC > maxProbBC && nBC <= 0) {
        prob += 2. / (maxBC - minBC) / (0 - maxProbBC) * (nBC - maxProbBC);
      }
      if (nBC > 0 && nBC < maxBC) {
        prob += 2. / (maxBC - minBC) / (0 - maxBC) * (nBC - maxBC);
      }
    }
    if (!Q0 && !Q1) {
      maxBC = mPileUpRangeAfter00;
      minBC = mPileUpRangeBefore00;
      maxProbBC = mPileUpMaxProb00;
    }
  }

  // prob is 0 if the BC is too far, maximal for a given nBC, and with two linear functions in between. The maximum is chosen so that the integral is 1.
  if (nBC <= minBC || nBC >= maxBC) {
    return 0.;
  }
  float maxProb = 2. / (maxBC - minBC);
  if (nBC > minBC && nBC <= maxProbBC) {
    prob += maxProb / (maxProbBC - minBC) * (nBC - minBC);
  } else {
    prob += maxProb / (maxProbBC - maxBC) * (nBC - maxBC);
  }
  return prob;
}

GPUdi() float GPUTRDRecoParam::getPileUpProbTrack(int nBC, std::array<int, 6> Q0, std::array<int, 6> Q1) const
{
  // get the probability that the track belongs to a given BC, with a (signed) distance nBC from the TRD-triggered BC
  // it depends on the individual probabilities for every of its tracklets.
  //
  // If P(BC|L0,L1,...) is the probability that the track belongs to a given BC, given the information on the tracklet charges in L0,L1, ...
  // P(BC|L0,L1,...) proportional to P(BC)*P(L0,L1,...|BC), prop to P(BC)*P(L0|BC)*P(L1|BC)*... since for a given track and BC, charge in different layers are independent
  // prop to P(BC) * P(BC|L0)/P(BC) * P(BC|L1)/P(BC) * ...
  //
  // P(BC) is the probability with no charge information: we start from this probability, and each tracklet adds new information on pileup probability

  // basic probability, if we had no info on the charges
  float probNoInfo = GPUTRDRecoParam::getPileUpProbTracklet(nBC, false);

  float probTrack = probNoInfo;
  if (probNoInfo < 1e-6f) {
    return 0.;
  }

  // For each tracklet, we add the info on its charge
  for (int i = 0; i < 6; i++) {
    // negative charge values if the tracklet is not present
    if (Q0[i] < 0 || Q1[i] < 0) {
      continue;
    }
    float probTracklet = GPUTRDRecoParam::getPileUpProbTracklet(nBC, true, (Q0[i] != 0), (Q1[i] != 0));
    probTrack *= probTracklet / probNoInfo;
  }

  return probTrack;
}

GPUdi() float GPUTRDRecoParam::getOverlapMainParam(int type, float x, float y, int occupancy) const
{
  // main parametrization is a sigmoid for which the inflection point varies linearly
  // all parameters vary linearly with occupancy
  float par0 = 0.5 * (mOverlapScoreParam[type][0][0] + occupancy * mOverlapScoreParam[type][1][0] + mOverlapScoreParam[type][0][3] + occupancy * mOverlapScoreParam[type][1][3]);
  float par1 = 0.125 * (-mOverlapScoreParam[type][0][0] - occupancy * mOverlapScoreParam[type][1][0] + mOverlapScoreParam[type][0][3] + occupancy * mOverlapScoreParam[type][1][3]);
  float c = par0 + par1 * ((type == 0 ? 1 : 2) * x - y);
  float par2 = mOverlapScoreParam[type][0][6] + occupancy * mOverlapScoreParam[type][1][6];
  float par3 = mOverlapScoreParam[type][0][7] + occupancy * mOverlapScoreParam[type][1][7];
  float par4 = mOverlapScoreParam[type][0][8] + occupancy * mOverlapScoreParam[type][1][8];

  return c + (1 - c) / (1 + CAMath::Exp((CAMath::Sqrt(x * x + y * y) - (par2 + par3 * y)) / par4));
}

GPUdi() float GPUTRDRecoParam::getOverlapLowQParam(int type, float x, int occupancy) const
{
  // sigmoid param
  // all parameters vary linearly with occupancy
  int parNo = (type >= 3) ? 3 : 0;
  float par0 = mOverlapScoreParam[type % 3][0][parNo] + occupancy * mOverlapScoreParam[type % 3][1][parNo];
  float par1 = mOverlapScoreParam[type % 3][0][parNo + 1] + occupancy * mOverlapScoreParam[type % 3][1][parNo + 1];
  float par2 = mOverlapScoreParam[type % 3][0][parNo + 2] + occupancy * mOverlapScoreParam[type % 3][1][parNo + 2];

  return par0 + (1 - par0) / (1 + CAMath::Exp((x - par1) / par2));
}

GPUdi() float GPUTRDRecoParam::getOverlapScore2D(int type, float x, float y, int occupancy) const
{
  // overlap probability obtained from 2D correlation
  // main parametrization does not work for low x and low y, so we have independent parametrization in these cases

  float xMin = 0.4; // min value for which we shift to low Q parametrization
  float yMin = 0.4;
  if (type == 0) {
    yMin = 0.2;
  }
  if (type == 2) {
    xMin = 0.2;
  }

  float xc = CAMath::Max(x, xMin);
  float yc = CAMath::Max(y, yMin);
  float value = GPUTRDRecoParam::getOverlapMainParam(type, xc, yc, occupancy);

  if (x < xMin) {
    float valueLowX = GPUTRDRecoParam::getOverlapLowQParam(type, y, occupancy);
    // linear interpolation between lowQ parametrization (valid in the center point of the lowQ interval) and main parametrization
    value = value + 2.0 * (value - valueLowX) * (x - xMin) / xMin;
  }

  if (y < yMin) {
    float valueLowY = GPUTRDRecoParam::getOverlapLowQParam(type + 3, x, occupancy);
    // linear interpolation between lowQ parametrization (valid in the center point of the lowQ interval)  and main parametrization
    value = value + 2.0 * (value - valueLowY) * (y - yMin) / yMin;
  }

  return value;
}

GPUdi() float GPUTRDRecoParam::getOverlapScore(int Q0, int Q1, int Q2, float corr, float TPCdEdxTot, int occupancy) const
{
  // tag bad tracklet candidate (overlap, fakes, ...) depending on correlations between Q0,Q1,Q2 and TPC dEdxTot
  // corr is common correction factor for tracklet length

  if (TPCdEdxTot < 1.e-5f) {
    return 1.;
  }

  float Q0ratio = corr * Q0 / TPCdEdxTot;
  float Q1ratio = corr * Q1 / TPCdEdxTot;
  float Q2ratio = corr * Q2 / TPCdEdxTot;

  float avgScore = 0.;
  int nGood = 0;
  if (Q0 > 0 && Q1 > 0) {
    // Q0 vs Q1 correlation
    nGood++;
    avgScore += GPUTRDRecoParam::getOverlapScore2D(0, Q1ratio, Q0ratio, occupancy);
  }
  if (Q0 > 0 && Q2 > 0) {
    // Q0 vs Q2 correlation
    nGood++;
    avgScore += GPUTRDRecoParam::getOverlapScore2D(1, Q2ratio, Q0ratio, occupancy);
  }
  if (Q1 > 0 && Q2 > 0) {
    // Q1 vs Q2 correlation
    nGood++;
    avgScore += GPUTRDRecoParam::getOverlapScore2D(2, Q2ratio, Q1ratio, occupancy);
  }
  if (nGood == 0) {
    return 1.;
  }
  return avgScore / nGood;
}

} // namespace gpu
} // namespace o2

#endif // O2_GPU_TRD_RECOPARAM_H

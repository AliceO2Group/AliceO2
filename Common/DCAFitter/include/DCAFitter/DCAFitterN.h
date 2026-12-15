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

/// \file DCAFitterN.h
/// \brief Defintions for N-prongs secondary vertex fit
/// \author ruben.shahoyan@cern.ch
/// For the original derivation see /afs/cern.ch/user/s/shahoian/public/O2/DCAFitter/DCAFitterN.pdf
/// The AI-assisted readme is in DCAFitterN_derivation.md

#ifndef _ALICEO2_DCA_FITTERN_
#define _ALICEO2_DCA_FITTERN_

#include "ReconstructionDataFormats/HelixHelper.h"
#include "DetectorsBase/Propagator.h"
#include "MathUtils/Cartesian.h"
#include "MathUtils/Utils.h"
#include "ReconstructionDataFormats/Track.h"

namespace o2
{
namespace vertexing
{

///__________________________________________________________________________________
///< Inverse covariance matrix of the point defined by the track
struct TrackCovI {
  // Independent elements of the symmetric 3D information matrix
  // H^T Cyz^{-1} H. A track constrains Y and Z at a given X through
  // H = {{-dY/dX, 1, 0}, {-dZ/dX, 0, 1}}.
  float sxx, sxy, sxz, syy, syz, szz;

  // H^T Cyz^{-1} H is singular by construction (rank 2): the chi2 is invariant
  // under sliding the reference point along the trajectory. A weak dummy X error
  // sigma_x^2 = XRegErrFactor * Cyy is added to the sxx element to regularize it.
  // This is needed ONLY to keep the Newton Hessian of the chi2 minimization
  // invertible for (nearly) collinear prongs.
  // It must NOT be used when the single track information matrices are summed to
  // obtain the PCA covariance (see calcPCACovMatrix): there the regularization
  // would define the longitudinal vertex error by this dummy term instead of by
  // the track slopes, i.e. reintroduce the very artifact it replaces. Pass
  // XRegNone in that case.
  static constexpr float XRegErrFactor = 10.f;
  static constexpr float XRegNone = -1.f;

  // Legacy (mOldMode) factor for the conversion of the track covYY to a dummy covXX: instead of
  // deriving the X information from the track slopes, the old code assigned sigma_x^2 = 5*Cyy and
  // left the XY,XZ information terms at 0, see DCAFitterN::mOldMode.
  static constexpr float XerrFactorOld = 5.f;

  GPUdDefault() TrackCovI() = default;

  GPUd() bool set(const o2::track::TrackParCov& trc, float xRegErrFactor = XRegErrFactor, bool oldMode = true)
  {
    // Invert the 2D covariance of the measured track position (Y,Z).
    float cyy = trc.getSigmaY2(), czz = trc.getSigmaZ2(), cyz = trc.getSigmaZY();
    float detYZ = cyy * czz - cyz * cyz;
    bool res = true;
    if (detYZ <= 0.) {
      cyz = o2::gpu::GPUCommonMath::Sqrt(cyy * czz) * (cyz > 0 ? 0.98f : -0.98f);
      detYZ = cyy * czz - cyz * cyz;
      res = false;
    }
    auto detYZI = 1. / detYZ;
    syy = czz * detYZI;
    syz = -cyz * detYZI;
    szz = cyy * detYZI;
    if (oldMode) { // dummy X error, no slope-driven X information (xRegErrFactor is ignored)
      sxy = sxz = 0.f;
      sxx = 1.f / (cyy * XerrFactorOld);
      return res;
    }
    const float cspI = 1.f / trc.getCsp();
    const float dydx = trc.getSnp() * cspI;
    const float dzdx = trc.getTgl() * cspI;
    sxy = -(syy * dydx + syz * dzdx);
    sxz = -(syz * dydx + szz * dzdx);
    sxx = dydx * dydx * syy + 2.f * dydx * dzdx * syz + dzdx * dzdx * szz;
    if (xRegErrFactor > 0.f) { // regularize the sxx term only, this preserves the YZ block exactly
      sxx += 1.f / (cyy * xRegErrFactor);
    }
    return res;
  }
};

///__________________________________________________________________________
///< Derivative (up to 2) of the TrackParam position over its running param X
struct TrackDeriv {
  float dydx, dzdx, d2ydx2, d2zdx2;
  GPUdDefault() TrackDeriv() = default;
  GPUd() TrackDeriv(const o2::track::TrackPar& trc, float bz) { set(trc, bz); }
  GPUd() void set(const o2::track::TrackPar& trc, float bz)
  {
    float snp = trc.getSnp(), csp = o2::gpu::GPUCommonMath::Sqrt((1. - snp) * (1. + snp)), cspI = 1. / csp, crv2c = trc.getCurvature(bz) * cspI;
    dydx = snp * cspI;            // = snp/csp
    dzdx = trc.getTgl() * cspI;   // = tgl/csp
    d2ydx2 = crv2c * cspI * cspI; // = crv/csp^3
    d2zdx2 = crv2c * dzdx * dydx; // = crv*tgl*snp/csp^3
  }
};

///__________________________________________________________________________
///< Log log-throttling helper
struct LogLogThrottler {
  size_t evCount{0};
  size_t nextLog{1};
  GPUdi() bool needToLog()
  {
    if (++evCount > nextLog) {
      nextLog *= 2;
      return true;
    }
    return false;
  }
  GPUdi() void clear()
  {
    evCount = 0;
    nextLog = 1;
  }
};

template <int N, typename... Args>
class DCAFitterN
{
  static constexpr double NMin = 2;
  static constexpr double NMax = 4;
  static constexpr double NInv = 1. / N;
  static constexpr int MAXHYP = 2;
  static constexpr int CollOptMaxHalfSteps = 62; // max half-window of the CollinearConstrainedOpt line search, in steps
  using Track = o2::track::TrackParCov;
  using TrackAuxPar = o2::track::TrackAuxPar;
  using CrossInfo = o2::track::CrossInfo;

  using Vec3D = o2::math_utils::SVector<double, 3>;
  using VecND = o2::math_utils::SVector<double, N>;
  using MatSym3D = o2::math_utils::SMatrix<double, 3, 3, o2::math_utils::MatRepSym<double, 3>>;
  using MatStd3D = o2::math_utils::SMatrix<double, 3, 3, o2::math_utils::MatRepStd<double, 3>>;
  using MatSymND = o2::math_utils::SMatrix<double, N, N, o2::math_utils::MatRepSym<double, N>>;
  using MatStdND = o2::math_utils::SMatrix<double, N, N, o2::math_utils::MatRepStd<double, N>>;
  using TrackCoefVtx = MatStd3D;
  using ArrTrack = std::array<Track, N>;         // container for prongs (tracks) at single vertex cand.
  using ArrTrackCovI = std::array<TrackCovI, N>; // container for inv.cov.matrices at single vertex cand.
  using ArrTrCoef = std::array<TrackCoefVtx, N>; // container of TrackCoefVtx coefficients at single vertex cand.
  using ArrTrDer = std::array<TrackDeriv, N>;    // container of Track 1st and 2nd derivative over their X param
  using ArrTrPos = std::array<Vec3D, N>;         // container of Track positions

 public:
  enum BadCovPolicy : uint8_t { // if encountering non-positive defined cov. matrix, the choice is:
    Discard = 0,                // stop evaluation
    Override = 1,               // override correlation coef. to have cov.matrix pos.def and continue
    OverrideAndFlag = 2         // override correlation coef. to have cov.matrix pos.def, set mPropFailed flag of corresponding candidate to true and continue (up to the user to check the flag)
  };

  enum FitStatus : uint8_t { // fit status of crossing hypothesis
    None,                    // no status set (should not be possible!)

    /* Good Conditions */
    Converged, // fit converged
    MaxIter,   // max iterations reached before fit convergence

    /* Error Conditions */
    NoCrossing,      // no reasaonable crossing was found
    RejRadius,       // radius of crossing was not acceptable
    RejTrackX,       // one candidate track x was below the mimimum required radius
    RejTrackRoughZ,  // rejected by rough cut on tracks Z difference
    RejChi2Max,      // rejected by maximum chi2 cut
    FailProp,        // propagation of at least prong to PCA failed
    FailInvCov,      // inversion of cov.-matrix failed
    FailInvWeight,   // inversion of Ti weight matrix failed
    FailInv2ndDeriv, // inversion of 2nd derivatives failed
    FailCorrTracks,  // correction of tracks to updated x failed
    FailCloserAlt,   // alternative PCA is closer
    FailCollinear,   // collinear-constrained fit is not applicable (e.g. same-sign prongs or no field) or failed
    //
    NStatusesDefined
  };

  ///< Treatment of 2-prong decays of a massless parent (e.g. photon conversion), whose prongs are collinear at the decay point.
  ///< The Penalty and Constrained modes are defined for N=2 only, for N>2 they act as Seed.
  enum CollinearMode : uint8_t {
    CollinearOff = 0,           // standard fit
    CollinearSeed = 1,          // standard fit, seeded at the tangency point of the prong circles (same as setCollinear(true))
    CollinearPenalty = 2,       // Seed + soft chi2 penalty on the difference of the prong directions (phi, tgLambda) at their PCA
    CollinearConstrained = 3,   // fit of the vertex with prongs constrained to have the same position and direction (ndf=3)
    CollinearConstrainedOpt = 4 // Constrained + final line search of the vertex X maximizing the likelihood (chi2 + ln det C)
  }; // the modes >= CollinearConstrained produce the constrained neutral parent

  static constexpr int getNProngs() { return N; }

  DCAFitterN() = default;
  DCAFitterN(float bz, bool useAbsDCA, bool prop2DCA) : mBz(bz), mUseAbsDCA(useAbsDCA), mPropagateToPCA(prop2DCA)
  {
    static_assert(N >= NMin && N <= NMax, "N prongs outside of allowed range");
  }

  // Setters and getters for the temporary mOldMode flag, which controls the behavior of the covariance matrix calculation.
  bool isOldMode() const { return mOldMode; }
  void setOldMode(bool v) { mOldMode = v; }

  //=========================================================================
  ///< return PCA candidate, by default best on is provided (no check for the index validity)
  GPUd() const Vec3D& getPCACandidate(int cand = 0) const { return mPCA[mOrder[cand]]; }
  GPUd() const auto getPCACandidatePos(int cand = 0) const
  {
    const auto& vd = mPCA[mOrder[cand]];
    return std::array<float, 3>{static_cast<float>(vd[0]), static_cast<float>(vd[1]), static_cast<float>(vd[2])};
  }

  ///< return position of quality-ordered candidate in the internal structures
  int getCandidatePosition(int cand = 0) const { return mOrder[cand]; }

  ///< return Chi2 at PCA candidate (no check for its validity)
  float getChi2AtPCACandidate(int cand = 0) const { return mChi2[mOrder[cand]]; }

  ///< prepare copies of tracks at the V0 candidate (no check for the candidate validity)
  ///  must be called before getTrack(i,cand) query
  GPUd() bool propagateTracksToVertex(int cand = 0);

  ///< check if propagation of tracks to candidate vertex was done
  GPUd() bool isPropagateTracksToVertexDone(int cand = 0) const { return mTrPropDone[mOrder[cand]]; }

  ///< check if propagation of tracks to candidate vertex failed
  bool isPropagationFailure(int cand = 0) const { return mPropFailed[mOrder[cand]]; }

  ///< track param propagated to V0 candidate (no check for the candidate validity)
  ///  propagateTracksToVertex must be called in advance
  Track& getTrack(int i, int cand = 0)
  {
    if (!mTrPropDone[mOrder[cand]]) {
#ifndef GPUCA_GPUCODE_DEVICE
      throw std::runtime_error("propagateTracksToVertex was not called yet");
#endif
    }
    return mCandTr[mOrder[cand]][i];
  }

  const Track& getTrack(int i, int cand = 0) const
  {
    if (!mTrPropDone[mOrder[cand]]) {
#ifndef GPUCA_GPUCODE_DEVICE
      throw std::runtime_error("propagateTracksToVertex was not called yet");
#endif
    }
    return mCandTr[mOrder[cand]][i];
  }

  ///< create parent track param with errors for decay vertex
  GPUd() o2::track::TrackParCov createParentTrackParCov(int cand = 0, bool sectorAlpha = true) const;

  ///< create parent track param w/o errors for decay vertex
  GPUd() o2::track::TrackPar createParentTrackPar(int cand = 0, bool sectorAlpha = true) const;

  ///< calculate on the fly track param (no cov mat) at candidate, check isValid to make sure propagation was successful
  GPUd() o2::track::TrackPar getTrackParamAtPCA(int i, int cand = 0);

  ///< recalculate PCA as a cov-matrix weighted mean, even if absDCA method was used
  GPUd() bool recalculatePCAWithErrors(int cand = 0);

  GPUd() double calcCollinearInflation(int cand) const;
  GPUd() MatSym3D calcPCACovMatrix(int cand = 0) const;

  std::array<float, 6> calcPCACovMatrixFlat(int cand = 0) const
  {
    auto m = calcPCACovMatrix(cand);
    return {static_cast<float>(m(0, 0)), static_cast<float>(m(1, 0)), static_cast<float>(m(1, 1)), static_cast<float>(m(2, 0)), static_cast<float>(m(2, 1)), static_cast<float>(m(2, 2))};
  }

  const Track* getOrigTrackPtr(int i) const { return mOrigTrPtr[i]; }

  GPUdi() FitStatus getFitStatus(int cand = 0) const noexcept { return mFitStatus[mOrder[cand]]; }

  ///< return number of iterations during minimization (no check for its validity)
  GPUdi() int getNIterations(int cand = 0) const { return mNIters[mOrder[cand]]; }
  GPUdi() void setPropagateToPCA(bool v = true) { mPropagateToPCA = v; }
  GPUdi() void setMaxIter(int n = 20) { mMaxIter = n > 2 ? n : 2; }
  GPUdi() void setMaxR(float r = 200.) { mMaxR2 = r * r; }
  GPUdi() void setMaxDZIni(float d = 4.) { mMaxDZIni = d; }
  GPUdi() void setMaxDXYIni(float d = 4.) { mMaxDXYIni = d > 0 ? d : 1e9; }
  GPUdi() void setMaxChi2(float chi2 = 999.) { mMaxChi2 = chi2; }
  GPUdi() void setBz(float bz) { mBz = o2::gpu::GPUCommonMath::Abs(bz) > o2::constants::math::Almost0 ? bz : 0.f; }
  GPUdi() void setMinParamChange(float x = 1e-3) { mMinParamChange = x > 1e-4 ? x : 1.e-4; }
  GPUdi() void setMinRelChi2Change(float r = 0.9) { mMinRelChi2Change = r > 0.1 ? r : 999.; }
  GPUdi() void setUseAbsDCA(bool v) { mUseAbsDCA = v; }
  GPUdi() void setWeightedFinalPCA(bool v) { mWeightedFinalPCA = v; }
  GPUdi() void setMaxDistance2ToMerge(float v) { mMaxDist2ToMergeSeeds = v; }
  GPUdi() void setMatCorrType(o2::base::Propagator::MatCorrType m = o2::base::Propagator::MatCorrType::USEMatCorrLUT) { mMatCorr = m; }
  GPUdi() void setUsePropagator(bool v) { mUsePropagator = v; }
  GPUdi() void setRefitWithMatCorr(bool v) { mRefitWithMatCorr = v; }
  GPUdi() void setMaxSnp(float s) { mMaxSnp = s; }
  GPUdi() void setMaxStep(float s) { mMaxStep = s; }
  GPUdi() void setMinXSeed(float x) { mMinXSeed = x; }
  GPUdi() void setCollinear(bool isCollinear) { mCollinearMode = isCollinear ? CollinearSeed : CollinearOff; }
  GPUdi() void setCollinearMode(CollinearMode m) { mCollinearMode = m; }
  ///< int version (e.g. from configurable params): values outside [CollinearOff, CollinearConstrainedOpt] fall back to CollinearSeed
  GPUdi() void setCollinearMode(int m) { mCollinearMode = (m >= int(CollinearOff) && m <= int(CollinearConstrainedOpt)) ? static_cast<CollinearMode>(m) : CollinearSeed; }
  ///< CollinearConstrainedOpt line search: half-window and step (cm) of the scan around the Gauss-Newton vertex X, max number of
  ///< re-centrings of the window when the minimum is found at its edge
  ///< (the half-window is limited to CollOptMaxHalfSteps steps)
  GPUdi() void setCollinearOptParams(float halfWin = 3.f, float step = 0.25f, int maxRecentre = 3)
  {
    mCollOptStep = step > 0.f ? step : 0.25f;
    mCollOptHalfWin = o2::gpu::GPUCommonMath::Min(halfWin > 0.f ? halfWin : 3.f, CollOptMaxHalfSteps * mCollOptStep);
    mCollOptMaxRecentre = maxRecentre > 0 ? maxRecentre : 0;
  }
  GPUdi() float getCollinearOptHalfWin() const { return mCollOptHalfWin; }
  GPUdi() float getCollinearOptStep() const { return mCollOptStep; }
  GPUdi() int getCollinearOptMaxRecentre() const { return mCollOptMaxRecentre; }

  GPUdi() int getNCandidates() const { return mCurHyp; }
  GPUdi() int getMaxIter() const { return mMaxIter; }
  GPUdi() float getMaxR() const { return o2::gpu::GPUCommonMath::Sqrt(mMaxR2); }
  GPUdi() float getMaxDZIni() const { return mMaxDZIni; }
  GPUdi() float getMaxDXYIni() const { return mMaxDXYIni; }
  GPUdi() float getMaxChi2() const { return mMaxChi2; }
  GPUdi() float getMinParamChange() const { return mMinParamChange; }
  GPUdi() float getBz() const { return mBz; }
  GPUdi() float getMaxDistance2ToMerge() const { return mMaxDist2ToMergeSeeds; }
  GPUdi() bool getUseAbsDCA() const { return mUseAbsDCA; }
  GPUdi() bool getWeightedFinalPCA() const { return mWeightedFinalPCA; }
  GPUdi() bool getPropagateToPCA() const { return mPropagateToPCA; }
  GPUdi() o2::base::Propagator::MatCorrType getMatCorrType() const { return mMatCorr; }
  GPUdi() bool getUsePropagator() const { return mUsePropagator; }
  GPUdi() bool getRefitWithMatCorr() const { return mRefitWithMatCorr; }
  GPUdi() float getMaxSnp() const { return mMaxSnp; }
  GPUdi() float getMasStep() const { return mMaxStep; }
  GPUdi() float getMinXSeed() const { return mMinXSeed; }
  GPUdi() CollinearMode getCollinearMode() const { return mCollinearMode; }
  GPUdi() bool isCollinear() const { return mCollinearMode != CollinearOff; }
  ///< collinear mode with which the candidates of the last process call were fitted, independent of the later setCollinearMode
  ///< calls (for N>2 CollinearPenalty and CollinearConstrained act as CollinearSeed, hence the latter is returned); all candidates
  ///< of a process call are fitted with the same settings
  GPUdi() CollinearMode getCollinearModeUsed() const { return mCollModeUsed; }

  template <class... Tr>
  GPUd() int process(const Tr&... args);
  GPUd() void print() const;

  GPUdi() int getFitterID() const { return mFitterID; }
  GPUdi() void setFitterID(int i) { mFitterID = i; }
  GPUdi() size_t getCallID() const { return mCallID; }

 protected:
  GPUd() bool calcPCACoefs();
  GPUd() bool calcInverseWeight();
  GPUd() void calcResidDerivatives();
  GPUd() void calcResidDerivativesNoErr();
  GPUd() void calcRMatrices();
  GPUd() void calcChi2Derivatives();
  GPUd() void calcChi2DerivativesNoErr();
  GPUd() void calcPCA();
  GPUd() void calcPCANoErr();
  GPUd() void calcTrackResiduals();
  GPUd() void calcTrackDerivatives();
  GPUd() double calcChi2() const;
  GPUd() double calcChi2NoErr() const;
  GPUd() bool correctTracks(const VecND& corrX);
  GPUd() bool minimizeChi2();
  GPUd() bool minimizeChi2NoErr();
  GPUd() bool minimizeChi2Collinear();
  GPUd() bool roughDZCut() const;

  ///< Collinear-penalty (CollinearPenalty mode) helpers
  GPUdi() bool usePenalty() const { return N == 2 && mCollinearMode == CollinearPenalty; }
  GPUdi() bool useConstraint() const { return N == 2 && (mCollinearMode == CollinearConstrained || mCollinearMode == CollinearConstrainedOpt); }
  GPUd() bool collinearLineSearch(const std::array<Track, 2>& trc, float alpha, double x0, double& xOpt) const;
  GPUd() bool collinearNLL(const Track& t0, const Track& t1, double& nll) const;
  GPUdi() CollinearMode getCollinearModeEff() const { return (N == 2 || mCollinearMode == CollinearOff) ? mCollinearMode : CollinearSeed; }
  GPUd() bool setCollinearPenaltyWeights();
  GPUd() void getPenaltyKinematics(int i, float& phi, float& dphi, float& d2phi) const;
  GPUd() double calcCollinearPenalty(float& dPhi) const;
  GPUd() void addCollinearPenaltyDerivatives();
  GPUd() void addCollinearPenaltyInfo(MatSym3D& info, int ord) const;
  GPUd() bool getCollinearPenaltyGeometry(int ord, double u[3], double& dPhiDs) const;
  GPUd() void addCollinearPenaltyToPCA(int ord);
  GPUd() float getCollinearParentAlpha(int ord, bool sectorAlpha) const;
  GPUd() bool closerToAlternative() const;
  GPUd() bool propagateToX(o2::track::TrackParCov& t, float x);
  GPUd() bool propagateParamToX(o2::track::TrackPar& t, float x);

  GPUd() static double getAbsMax(const VecND& v);
  ///< track param positions at V0 candidate (no check for the candidate validity)
  GPUdi() const Vec3D& getTrackPos(int i, int cand = 0) const { return mTrPos[mOrder[cand]][i]; }

  ///< track X-param at V0 candidate (no check for the candidate validity)
  GPUd() float getTrackX(int i, int cand = 0) const { return getTrackPos(i, cand)[0]; }

  ///< Accumulate the track information matrix rotated to the global frame, M*E*M^T, into the
  ///< flat MatRepSym-ordered {XX,XY,YY,XZ,YZ,ZZ} accumulator. Shared by calcInverseWeight()
  ///< (sum over prongs of a candidate) and calcPCACovMatrix() (same sum, unregularized).
  GPUd() static void addRotatedTrackInfo(double* arrmat, const TrackAuxPar& taux, const TrackCovI& tcov)
  {
    enum { XX,
           XY,
           YY,
           XZ,
           YZ,
           ZZ };
    arrmat[XX] += taux.cc * tcov.sxx - 2. * taux.cs * tcov.sxy + taux.ss * tcov.syy;
    arrmat[XY] += taux.cs * (tcov.sxx - tcov.syy) + (taux.cc - taux.ss) * tcov.sxy;
    arrmat[XZ] += taux.c * tcov.sxz - taux.s * tcov.syz;
    arrmat[YY] += taux.ss * tcov.sxx + 2. * taux.cs * tcov.sxy + taux.cc * tcov.syy;
    arrmat[YZ] += taux.s * tcov.sxz + taux.c * tcov.syz;
    arrmat[ZZ] += tcov.szz;
  }

  ///< generate 3D matrix for track rotation to global frame (mOldMode calcPCACovMatrix only)
  GPUd() MatStd3D getTrackRotMatrix(int i) const
  {
    MatStd3D mat;
    mat(2, 2) = 1;
    mat(0, 0) = mat(1, 1) = mTrAux[i].c;
    mat(0, 1) = -mTrAux[i].s;
    mat(1, 0) = mTrAux[i].s;
    return mat;
  }

  ///< generate covariance matrix of track position, adding fake X error (mOldMode calcPCACovMatrix only)
  GPUd() MatSym3D getTrackCovMatrix(int i, int cand = 0) const
  {
    const auto& trc = mCandTr[mOrder[cand]][i];
    MatSym3D mat;
    mat(0, 0) = trc.getSigmaY2() * TrackCovI::XerrFactorOld;
    mat(1, 1) = trc.getSigmaY2();
    mat(2, 2) = trc.getSigmaZ2();
    mat(2, 1) = trc.getSigmaZY();
    return mat;
  }

  GPUd() void assign(int) {}
  template <class T, class... Tr>
  GPUd() void assign(int i, const T& t, const Tr&... args)
  {
#ifndef GPUCA_GPUCODE_DEVICE
    static_assert(std::is_convertible<T, Track>(), "Wrong track type");
#endif
    mOrigTrPtr[i] = &t;
    assign(i + 1, args...);
  }

  GPUdi() void clear()
  {
    mCurHyp = 0;
    mAllowAltPreference = true;
    mOrder.fill(0);
    mPropFailed.fill(false);
    mTrPropDone.fill(false);
    mNIters.fill(0);
    mChi2.fill(-1);
    mFitStatus.fill(FitStatus::None);
    mCollDone.fill(false);
    mPenWPhi.fill(0.f);
    mPenWTgl.fill(0.f);
    mPenScale.fill(1.f);
  }

  GPUdi() static void setTrackPos(Vec3D& pnt, const Track& tr)
  {
    pnt[0] = tr.getX();
    pnt[1] = tr.getY();
    pnt[2] = tr.getZ();
  }

  GPUdi() void clearLogThrottlers()
  {
    mLoggerBadCov.clear();
    mLoggerBadInv.clear();
    mLoggerBadProp.clear();
  }

  void setBadCovPolicy(BadCovPolicy v) { mBadCovPolicy = v; }
  BadCovPolicy getBadCovPolicy() const { return mBadCovPolicy; }

 private:
  // vectors of 1st derivatives of track local residuals over X parameters
  std::array<std::array<Vec3D, N>, N> mDResidDx;
  // vectors of 1nd derivatives of track local residuals over X parameters
  // (cross-derivatives DR/(dx_j*dx_k) = 0 for j!=k, therefore the hessian is diagonal)
  std::array<std::array<Vec3D, N>, N> mD2ResidDx2;
  VecND mDChi2Dx;      // 1st derivatives of chi2 over tracks X params
  MatSymND mD2Chi2Dx2; // 2nd derivatives of chi2 over tracks X params (symmetric matrix)
  MatSymND mCosDif;    // matrix with cos(alp_j-alp_i) for j<i
  MatSymND mSinDif;    // matrix with sin(alp_j-alp_i) for j<i
  std::array<const Track*, N> mOrigTrPtr;
  std::array<TrackAuxPar, N> mTrAux; // Aux track info for each track at each cand. vertex
  CrossInfo mCrossings;              // info on track crossing

  std::array<ArrTrackCovI, MAXHYP> mTrcEInv; // errors for each track at each cand. vertex
  std::array<ArrTrack, MAXHYP> mCandTr;      // tracks at each cond. vertex (Note: Errors are at seed XY point)
  std::array<ArrTrCoef, MAXHYP> mTrCFVT;     // TrackCoefVtx for each track at each cand. vertex
  std::array<ArrTrDer, MAXHYP> mTrDer;       // Track derivativse
  std::array<ArrTrPos, MAXHYP> mTrPos;       // Track positions
  std::array<ArrTrPos, MAXHYP> mTrRes;       // Track residuals
  std::array<Vec3D, MAXHYP> mPCA;            // PCA for each vertex candidate
  std::array<float, MAXHYP> mChi2 = {0};     // Chi2 at PCA candidate
  std::array<int, MAXHYP> mNIters;           // number of iterations for each seed
  std::array<bool, MAXHYP> mTrPropDone{};    // Flag that the tracks are fully propagated to PCA
  std::array<bool, MAXHYP> mPropFailed{};    // Flag that some propagation failed for this PCA candidate
  // CollinearPenalty mode: weights of the direction difference penalty, per candidate
  // settings of the last process call, reused by the refit in propagateTracksToVertex even if changed after process
  CollinearMode mCollModeUsed = CollinearOff; // collinear mode
  float mMaxChi2Used = 100;                   // chi2 cut
  std::array<float, MAXHYP> mPenWPhi{};       // 1/(sig2_phi0 + sig2_phi1), 0 if no penalty
  std::array<float, MAXHYP> mPenWTgl{};       // 1/(sig2_tgl0 + sig2_tgl1)
  std::array<float, MAXHYP> mPenScale{};      // conversion of the penalty to the chi2 units: 1 for weighted, ~position variance for abs. DCA
  // CollinearConstrained mode: results of the constrained fit, per candidate
  std::array<bool, MAXHYP> mCollDone{};                    // candidate comes from the collinear-constrained fit
  std::array<float, MAXHYP> mCollX{};                      // X of the vertex in the fit frame
  std::array<float, MAXHYP> mCollAlpha{};                  // alpha of the fit frame (azimuth of the parent at the seed)
  std::array<std::array<float, 5>, MAXHYP> mCollPar{};     // parent (neutral) track parameters y,z,snp,tgl,1/pT at mCollX
  std::array<std::array<float, 15>, MAXHYP> mCollParCov{}; // their covariance
  std::array<MatSym3D, MAXHYP> mCollVtxCov;                // vertex covariance in the lab frame
  mutable LogLogThrottler mLoggerBadCov{};
  mutable LogLogThrottler mLoggerBadInv{};
  mutable LogLogThrottler mLoggerBadProp{};
  mutable LogLogThrottler mLoggerBadPCACov{};
  MatSym3D mWeightInv; // inverse weight of single track, [sum{M^T E M}]^-1 in EQ.T
  std::array<int, MAXHYP> mOrder{0};
  int mCurHyp = 0;
  int mCrossIDCur = 0;
  int mCrossIDAlt = -1;
  BadCovPolicy mBadCovPolicy{BadCovPolicy::Discard};                                              // what to do in case of non-pos-def. cov. matrix, see BadCovPolicy enum
  std::array<FitStatus, MAXHYP> mFitStatus{};                                                     // fit status of each hypothesis fit
  bool mAllowAltPreference = true;                                                                // if the fit converges to alternative PCA seed, abandon the current one
  bool mUseAbsDCA = false;                                                                        // use abs. distance minimization rather than chi2
  bool mWeightedFinalPCA = false;                                                                 // recalculate PCA as a cov-matrix weighted mean, even if absDCA method was used
  bool mPropagateToPCA = true;                                                                    // create tracks version propagated to PCA
  bool mUsePropagator = false;                                                                    // use propagator with 3D B-field, set automatically if material correction is requested
  bool mRefitWithMatCorr = false;                                                                 // when doing propagateTracksToVertex, propagate tracks to V0 with material corrections and rerun minimization again
  CollinearMode mCollinearMode = CollinearOff;                                                    // treatment of collinear prongs of massless parent decay, see CollinearMode
  o2::base::Propagator::MatCorrType mMatCorr = o2::base::Propagator::MatCorrType::USEMatCorrNONE; // material corrections type
  int mMaxIter = 20;                                                                              // max number of iterations
  float mBz = 0;                                                                                  // bz field, to be set by user
  float mMaxR2 = 200. * 200.;                                                                     // reject PCA's above this radius
  float mMinXSeed = -50.;                                                                         // reject seed if it corresponds to X-param < mMinXSeed for one of candidates (e.g. X becomes strongly negative)
  float mMaxDZIni = 4.;                                                                           // reject (if>0) PCA candidate if tracks DZ exceeds threshold
  float mMaxDXYIni = 4.;                                                                          // reject (if>0) PCA candidate if tracks dXY exceeds threshold
  float mMinParamChange = 1e-3;                                                                   // stop iterations if largest change of any X is smaller than this
  float mCollOptHalfWin = 3.f;                                                                    // CollinearConstrainedOpt: half-window of the line search in X
  float mCollOptStep = 0.25f;                                                                     // CollinearConstrainedOpt: step of the line search in X
  int mCollOptMaxRecentre = 3;                                                                    // CollinearConstrainedOpt: max re-centrings of the window
  float mMinRelChi2Change = 0.9;                                                                  // stop iterations is chi2/chi2old > this
  float mMaxChi2 = 100;                                                                           // abs cut on chi2 or abs distance
  float mMaxDist2ToMergeSeeds = 1.;                                                               // merge 2 seeds to their average if their distance^2 is below the threshold
  float mMaxSnp = 0.95;                                                                           // Max snp for propagation with Propagator
  float mMaxStep = 2.0;                                                                           // Max step for propagation with Propagator
  int mFitterID = 0;                                                                              // locat fitter ID (mostly for debugging)
  size_t mCallID = 0;

  ///< Temporary:
  ///< Reproduce exactly the behaviour preceding the x-axis error treatment fix (PR15610, commit
  ///< 775528b421ce6b9ec381a759c664cd5a2ab76fe6): the track information matrix gets a dummy X
  ///< variance TrackCovI::XerrFactorOld*Cyy with no XY/XZ terms (hence the fitted PCA and chi2 use
  ///< the old, artificial longitudinal error), the PCA covariance is obtained by inverting the sum
  ///< of the inverses of the rotated dummy track covariances, the chi2 Hessian curvature term is
  ///< accumulated as before and the Newton step updates only mTrPos by a Taylor expansion, leaving
  ///< the candidate tracks (and thus the derivatives) at the seed X. For validation/comparison only.
  ///< Activate it by default until the reason for D0 loss will be clarified.
  bool mOldMode = true;

  ClassDefNV(DCAFitterN, 5);
};

///_________________________________________________________________________
template <int N, typename... Args>
template <class... Tr>
GPUd() int DCAFitterN<N, Args...>::process(const Tr&... args)
{
  // This is a main entry point: fit PCA of N tracks
  mCallID++;
  static_assert(sizeof...(args) == N, "incorrect number of input tracks");
  assign(0, args...);
  clear();
  mCollModeUsed = getCollinearModeEff();
  mMaxChi2Used = mMaxChi2;
  for (int i = 0; i < N; i++) {
    mTrAux[i].set(*mOrigTrPtr[i], mBz);
  }
  if (!mCrossings.set(mTrAux[0], *mOrigTrPtr[0], mTrAux[1], *mOrigTrPtr[1], mMaxDXYIni, isCollinear())) { // even for N>2 it should be enough to test just 1 loop
    mFitStatus[mCurHyp] = FitStatus::NoCrossing;
    return 0;
  }
  if (mUseAbsDCA) {
    calcRMatrices(); // needed for fast residuals derivatives calculation in case of abs. distance minimization
  }
  if (mCrossings.nDCA == MAXHYP) { // if there are 2 candidates and they are too close, chose their mean as a starting point
    auto dst2 = (mCrossings.xDCA[0] - mCrossings.xDCA[1]) * (mCrossings.xDCA[0] - mCrossings.xDCA[1]) +
                (mCrossings.yDCA[0] - mCrossings.yDCA[1]) * (mCrossings.yDCA[0] - mCrossings.yDCA[1]);
    if (dst2 < mMaxDist2ToMergeSeeds) {
      mCrossings.nDCA = 1;
      mCrossings.xDCA[0] = 0.5 * (mCrossings.xDCA[0] + mCrossings.xDCA[1]);
      mCrossings.yDCA[0] = 0.5 * (mCrossings.yDCA[0] + mCrossings.yDCA[1]);
    }
  }
  // check all crossings
  for (int ic = 0; ic < mCrossings.nDCA; ic++) {
    // check if radius is acceptable
    if (mCrossings.xDCA[ic] * mCrossings.xDCA[ic] + mCrossings.yDCA[ic] * mCrossings.yDCA[ic] > mMaxR2) {
      mFitStatus[mCurHyp] = FitStatus::RejRadius;
      continue;
    }
    mCrossIDCur = ic;
    mCrossIDAlt = (mCrossings.nDCA == 2 && mAllowAltPreference) ? 1 - ic : -1; // works for max 2 crossings
    mPCA[mCurHyp][0] = mCrossings.xDCA[ic];
    mPCA[mCurHyp][1] = mCrossings.yDCA[ic];

    if (useConstraint() ? minimizeChi2Collinear() : (mUseAbsDCA ? minimizeChi2NoErr() : minimizeChi2())) {
      mOrder[mCurHyp] = mCurHyp;
      if (mPropagateToPCA && !propagateTracksToVertex(mCurHyp)) {
        continue; // discard candidate if failed to propagate to it
      }
      mCurHyp++;
    }
  }

  for (int i = mCurHyp; i--;) { // order in quality
    for (int j = i; j--;) {
      if (mChi2[mOrder[i]] < mChi2[mOrder[j]]) {
        o2::gpu::GPUCommonMath::Swap(mOrder[i], mOrder[j]);
      }
    }
  }
  if (mUseAbsDCA && mWeightedFinalPCA) {
    for (int i = mCurHyp; i--;) {
      recalculatePCAWithErrors(i);
    }
  }
  return mCurHyp;
}

//__________________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::calcPCACoefs()
{
  //< calculate Ti matrices for global vertex decomposition to V = sum_{0<i<N} Ti pi, see EQ.T in the ref
  if (!calcInverseWeight()) {
    mFitStatus[mCurHyp] = FitStatus::FailInvWeight;
    return false;
  }
  for (int i = N; i--;) { // build Mi*Ei matrix
    const auto& taux = mTrAux[i];
    const auto& tcov = mTrcEInv[mCurHyp][i];
    MatStd3D miei;
    miei[0][0] = taux.c * tcov.sxx - taux.s * tcov.sxy;
    miei[0][1] = taux.c * tcov.sxy - taux.s * tcov.syy;
    miei[0][2] = taux.c * tcov.sxz - taux.s * tcov.syz;
    miei[1][0] = taux.s * tcov.sxx + taux.c * tcov.sxy;
    miei[1][1] = taux.s * tcov.sxy + taux.c * tcov.syy;
    miei[1][2] = taux.s * tcov.sxz + taux.c * tcov.syz;
    miei[2][0] = tcov.sxz;
    miei[2][1] = tcov.syz;
    miei[2][2] = tcov.szz;
    mTrCFVT[mCurHyp][i] = mWeightInv * miei;
  }
  return true;
}

//__________________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::calcInverseWeight()
{
  //< calculate [sum_{0<j<N} M_j*E_j*M_j^T]^-1 used for Ti matrices, see EQ.T
  auto* arrmat = mWeightInv.Array();
  memset(arrmat, 0, sizeof(mWeightInv));
  for (int i = N; i--;) { // the mTrcEInv used here are regularized, see TrackCovI::XRegErrFactor
    addRotatedTrackInfo(arrmat, mTrAux[i], mTrcEInv[mCurHyp][i]);
  }
  // invert 3x3 symmetrix matrix
  return mWeightInv.Invert();
}

//__________________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::calcResidDerivatives()
{
  //< calculate matrix of derivatives for weighted chi2: residual i vs parameter X of track j
  MatStd3D matMT;
  for (int i = N; i--;) { // residual being differentiated
    const auto& taux = mTrAux[i];
    for (int j = N; j--;) {                   // track over which we differentiate
      const auto& matT = mTrCFVT[mCurHyp][j]; // coefficient matrix for track J
      const auto& trDx = mTrDer[mCurHyp][j];  // track point derivs over track X param
      auto& dr1 = mDResidDx[i][j];
      auto& dr2 = mD2ResidDx2[i][j];
      // calculate M_i^tr * T_j
      matMT[0][0] = taux.c * matT[0][0] + taux.s * matT[1][0];
      matMT[0][1] = taux.c * matT[0][1] + taux.s * matT[1][1];
      matMT[0][2] = taux.c * matT[0][2] + taux.s * matT[1][2];
      matMT[1][0] = -taux.s * matT[0][0] + taux.c * matT[1][0];
      matMT[1][1] = -taux.s * matT[0][1] + taux.c * matT[1][1];
      matMT[1][2] = -taux.s * matT[0][2] + taux.c * matT[1][2];
      matMT[2][0] = matT[2][0];
      matMT[2][1] = matT[2][1];
      matMT[2][2] = matT[2][2];

      // calculate DResid_i/Dx_j = (delta_ij - M_i^tr * T_j) * DTrack_k/Dx_k
      dr1[0] = -(matMT[0][0] + matMT[0][1] * trDx.dydx + matMT[0][2] * trDx.dzdx);
      dr1[1] = -(matMT[1][0] + matMT[1][1] * trDx.dydx + matMT[1][2] * trDx.dzdx);
      dr1[2] = -(matMT[2][0] + matMT[2][1] * trDx.dydx + matMT[2][2] * trDx.dzdx);

      // calculate D2Resid_I/(Dx_J Dx_K) = (delta_ijk - M_i^tr * T_j * delta_jk) * D2Track_k/dx_k^2
      dr2[0] = -(matMT[0][1] * trDx.d2ydx2 + matMT[0][2] * trDx.d2zdx2);
      dr2[1] = -(matMT[1][1] * trDx.d2ydx2 + matMT[1][2] * trDx.d2zdx2);
      dr2[2] = -(matMT[2][1] * trDx.d2ydx2 + matMT[2][2] * trDx.d2zdx2);

      if (i == j) {
        dr1[0] += 1.;
        dr1[1] += trDx.dydx;
        dr1[2] += trDx.dzdx;

        dr2[1] += trDx.d2ydx2;
        dr2[2] += trDx.d2zdx2;
      }
    } // track over which we differentiate
  } // residual being differentiated
}

//__________________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::calcResidDerivativesNoErr()
{
  //< calculate matrix of derivatives for absolute distance chi2: residual i vs parameter X of track j
  constexpr double NInv1 = 1. - NInv;       // profit from Rii = I/Ninv
  for (int i = N; i--;) {                   // residual being differentiated
    const auto& trDxi = mTrDer[mCurHyp][i]; // track point derivs over track X param
    auto& dr1ii = mDResidDx[i][i];
    auto& dr2ii = mD2ResidDx2[i][i];
    dr1ii[0] = NInv1;
    dr1ii[1] = NInv1 * trDxi.dydx;
    dr1ii[2] = NInv1 * trDxi.dzdx;

    dr2ii[0] = 0;
    dr2ii[1] = NInv1 * trDxi.d2ydx2;
    dr2ii[2] = NInv1 * trDxi.d2zdx2;

    for (int j = i; j--;) { // track over which we differentiate
      auto& dr1ij = mDResidDx[i][j];
      auto& dr1ji = mDResidDx[j][i];
      const auto& trDxj = mTrDer[mCurHyp][j];        // track point derivs over track X param
      auto cij = mCosDif[i][j], sij = mSinDif[i][j]; // M_i^T*M_j / N matrices non-trivial elements = {ci*cj+si*sj , si*cj-ci*sj }, see 5 in ref.

      // calculate DResid_i/Dx_j = (delta_ij - R_ij) * DTrack_j/Dx_j  for j<i
      dr1ij[0] = -(cij + sij * trDxj.dydx);
      dr1ij[1] = -(-sij + cij * trDxj.dydx);
      dr1ij[2] = -trDxj.dzdx * NInv;

      // calculate DResid_j/Dx_i = (delta_ij - R_ji) * DTrack_i/Dx_i  for j<i
      dr1ji[0] = -(cij - sij * trDxi.dydx);
      dr1ji[1] = -(sij + cij * trDxi.dydx);
      dr1ji[2] = -trDxi.dzdx * NInv;

      auto& dr2ij = mD2ResidDx2[i][j];
      auto& dr2ji = mD2ResidDx2[j][i];
      // calculate D2Resid_I/(Dx_J Dx_K) = (delta_ij - Rij) * D2Track_j/dx_j^2 * delta_jk for j<i
      dr2ij[0] = -sij * trDxj.d2ydx2;
      dr2ij[1] = -cij * trDxj.d2ydx2;
      dr2ij[2] = -trDxj.d2zdx2 * NInv;

      // calculate D2Resid_j/(Dx_i Dx_k) = (delta_ij - Rji) * D2Track_i/dx_i^2 * delta_ik for j<i
      dr2ji[0] = sij * trDxi.d2ydx2;
      dr2ji[1] = -cij * trDxi.d2ydx2;
      dr2ji[2] = -trDxi.d2zdx2 * NInv;

    } // track over which we differentiate
  } // residual being differentiated
}

//__________________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::calcRMatrices()
{
  //< calculate Rij = 1/N M_i^T * M_j matrices (rotation from j-th track to i-th track frame)
  for (int i = N; i--;) {
    const auto& mi = mTrAux[i];
    for (int j = i; j--;) {
      const auto& mj = mTrAux[j];
      mCosDif[i][j] = (mi.c * mj.c + mi.s * mj.s) * NInv; // cos(alp_i-alp_j) / N
      mSinDif[i][j] = (mi.s * mj.c - mi.c * mj.s) * NInv; // sin(alp_i-alp_j) / N
    }
  }
}

//__________________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::calcChi2Derivatives()
{
  //< calculate 1st and 2nd derivatives of wighted DCA (chi2) over track parameters X, see EQ.Chi2 in the ref
  std::array<std::array<Vec3D, N>, N> covIDrDx; // tempory vectors of covI_j * dres_j/dx_i

  // chi2 1st derivative
  for (int i = N; i--;) {
    auto& dchi1 = mDChi2Dx[i]; // DChi2/Dx_i = sum_j { res_j * covI_j * Dres_j/Dx_i }
    dchi1 = 0;
    for (int j = N; j--;) {
      const auto& res = mTrRes[mCurHyp][j];    // vector of residuals of track j
      const auto& covI = mTrcEInv[mCurHyp][j]; // inverse cov matrix of track j
      const auto& dr1 = mDResidDx[j][i];       // vector of j-th residuals 1st derivative over X param of track i
      auto& cidr = covIDrDx[i][j];             // vector covI_j * dres_j/dx_i, save for 2nd derivative calculation
      cidr[0] = covI.sxx * dr1[0] + covI.sxy * dr1[1] + covI.sxz * dr1[2];
      cidr[1] = covI.sxy * dr1[0] + covI.syy * dr1[1] + covI.syz * dr1[2];
      cidr[2] = covI.sxz * dr1[0] + covI.syz * dr1[1] + covI.szz * dr1[2];
      // calculate res_i * covI_j * dres_j/dx_i
      dchi1 += o2::math_utils::Dot(res, cidr);
    }
  }
  // chi2 2nd derivative
  for (int i = N; i--;) {
    for (int j = i + 1; j--;) {       // symmetric matrix
      auto& dchi2 = mD2Chi2Dx2[i][j]; // D2Chi2/Dx_i/Dx_j = sum_k { Dres_k/Dx_j * covI_k * Dres_k/Dx_i + res_k * covI_k * D2res_k/Dx_i/Dx_j }
      dchi2 = 0;
      for (int k = N; k--;) {
        const auto& dr1j = mDResidDx[k][j];  // vector of k-th residuals 1st derivative over X param of track j
        const auto& cidrkj = covIDrDx[i][k]; // vector covI_k * dres_k/dx_i
        dchi2 += o2::math_utils::Dot(dr1j, cidrkj);
        // A trajectory has a second derivative only with respect to its own X parameter, hence the
        // curvature term contributes only to the diagonal H_ii. The mOldMode variant instead added
        // it wherever k == j, i.e. also to the off-diagonal elements of the column j.
        if (mOldMode ? (k == j) : (i == j)) {
          const auto& res = mTrRes[mCurHyp][k];                 // vector of residuals of track k
          const auto& covI = mTrcEInv[mCurHyp][k];              // inverse cov matrix of track k
          const auto& dr2ij = mD2ResidDx2[k][mOldMode ? j : i]; // vector of k-th residuals 2nd derivative over X param
          dchi2 += res[0] * (covI.sxx * dr2ij[0] + covI.sxy * dr2ij[1] + covI.sxz * dr2ij[2]) +
                   res[1] * (covI.sxy * dr2ij[0] + covI.syy * dr2ij[1] + covI.syz * dr2ij[2]) +
                   res[2] * (covI.sxz * dr2ij[0] + covI.syz * dr2ij[1] + covI.szz * dr2ij[2]);
        }
      }
    }
  }
  if (usePenalty()) {
    addCollinearPenaltyDerivatives();
  }
}

//__________________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::calcChi2DerivativesNoErr()
{
  //< calculate 1st and 2nd derivatives of abs DCA (chi2) over track parameters X, see (6) in the ref
  for (int i = N; i--;) {
    auto& dchi1 = mDChi2Dx[i]; // DChi2/Dx_i = sum_j { res_j * Dres_j/Dx_i }
    dchi1 = 0;                 // chi2 1st derivative
    for (int k = N; k--;) {
      const auto& res = mTrRes[mCurHyp][k]; // vector of residuals of track k
      const auto& dr1 = mDResidDx[k][i];    // vector of k-th residuals 1st derivative over X param of track i
      dchi1 += o2::math_utils::Dot(res, dr1);
    }
  }
  for (int i = N; i--;) {
    for (int j = i + 1; j--;) {
      auto& dchi2 = mD2Chi2Dx2[i][j];
      // A trajectory has a second derivative only with respect to its own X parameter, hence the
      // curvature term contributes only to H_ii. The mOldMode variant instead added the single
      // res_i * D2res_i/Dx_i/Dx_j term to every element with i >= j.
      dchi2 = mOldMode ? o2::math_utils::Dot(mTrRes[mCurHyp][i], mD2ResidDx2[i][j]) : 0.;
      for (int k = N; k--;) {
        // Gauss-Newton term, present for diagonal and mixed elements.
        dchi2 += o2::math_utils::Dot(mDResidDx[k][i], mDResidDx[k][j]);
        if (!mOldMode && i == j) {
          dchi2 += o2::math_utils::Dot(mTrRes[mCurHyp][k], mD2ResidDx2[k][i]);
        }
      }
    }
  }
  if (usePenalty()) {
    addCollinearPenaltyDerivatives();
  }
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::calcPCA()
{
  // calculate point of closest approach for N prongs
  mPCA[mCurHyp] = mTrCFVT[mCurHyp][N - 1] * mTrPos[mCurHyp][N - 1];
  for (int i = N - 1; i--;) {
    mPCA[mCurHyp] += mTrCFVT[mCurHyp][i] * mTrPos[mCurHyp][i];
  }
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::recalculatePCAWithErrors(int cand)
{
  // recalculate PCA as a cov-matrix weighted mean, even if absDCA method was used
  const int ord = mOrder[cand];
  if (mCollDone[ord]) { // the collinear-constrained fit is already weighted, nothing to recalculate
    return true;
  }
  int saveCurHyp = mCurHyp;
  mCurHyp = ord;
  const bool propDone = mTrPropDone[ord];
  if (mUseAbsDCA) {
    for (int i = N; i--;) {
      // covariances at the PCA: from the prongs if already propagated to it, otherwise from temporary copies propagated with
      // errors (w/o the refit), leaving the prongs and their propagation status untouched
      Track tmp;
      if (!propDone) {
        tmp = *mOrigTrPtr[i];
        if (!propagateToX(tmp, mTrAux[i].c * mPCA[ord][0] + mTrAux[i].s * mPCA[ord][1])) {
          mCurHyp = saveCurHyp;
          return false;
        }
      }
      const auto& trc = propDone ? mCandTr[ord][i] : tmp;
      if (!mTrcEInv[mCurHyp][i].set(trc, TrackCovI::XRegErrFactor, mOldMode)) { // prepare inverse cov.matrices at starting point
        if (mLoggerBadCov.needToLog()) {
#ifndef GPUCA_GPUCODE
          printf("fitter %d: error (%ld muted): overrode invalid track covariance from %s\n",
                 mFitterID, mLoggerBadCov.evCount, trc.asString().c_str());
#else
          printf("fitter %d: error (%ld muted): overrode invalid track covariance cyy:%e czz:%e cyz:%e\n",
                 mFitterID, mLoggerBadCov.evCount, trc.getSigmaY2(), trc.getSigmaZ2(), trc.getSigmaZY());
#endif
        }
        mFitStatus[mCurHyp] = FitStatus::FailInvCov;
        if (mBadCovPolicy == Discard) {
          mCurHyp = saveCurHyp;
          return false;
        } else if (mBadCovPolicy == OverrideAndFlag) {
          mPropFailed[mCurHyp] = true;
        } // otherwise, just use overridden errors w/o flagging
      }
    }
    if (!calcPCACoefs()) {
      mCurHyp = saveCurHyp;
      return false;
    }
  }
  const auto oldPCA = mPCA[ord];
  calcPCA();
  addCollinearPenaltyToPCA(ord); // no-op w/o CollinearPenalty
  if (propDone) {                // the prongs are at the previous PCA: move them to the new one (w/o the refit, which would redo the abs.DCA fit)
    Track trc[N];
    const auto fitStatusSav = mFitStatus[ord];
    const bool propFailedSav = mPropFailed[ord];
    for (int i = N; i--;) {
      trc[i] = *mOrigTrPtr[i];
      if (!propagateToX(trc[i], mTrAux[i].c * mPCA[ord][0] + mTrAux[i].s * mPCA[ord][1])) {
        // keep the candidate at the previous PCA, where its prongs are still valid
        mPCA[ord] = oldPCA;
        mFitStatus[ord] = fitStatusSav;
        mPropFailed[ord] = propFailedSav;
        mCurHyp = saveCurHyp;
        return false;
      }
    }
    for (int i = N; i--;) {
      mCandTr[ord][i] = trc[i];
    }
  }
  mCurHyp = saveCurHyp;
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::calcPCANoErr()
{
  // calculate point of closest approach for N prongs w/o errors
  auto& pca = mPCA[mCurHyp];
  o2::math_utils::rotateZd(mTrPos[mCurHyp][N - 1][0], mTrPos[mCurHyp][N - 1][1], pca[0], pca[1], mTrAux[N - 1].s, mTrAux[N - 1].c);
  // RRRR    mTrAux[N-1].loc2glo(mTrPos[mCurHyp][N-1][0], mTrPos[mCurHyp][N-1][1], pca[0], pca[1] );
  pca[2] = mTrPos[mCurHyp][N - 1][2];
  for (int i = N - 1; i--;) {
    double x, y;
    o2::math_utils::rotateZd(mTrPos[mCurHyp][i][0], mTrPos[mCurHyp][i][1], x, y, mTrAux[i].s, mTrAux[i].c);
    // RRRR mTrAux[i].loc2glo(mTrPos[mCurHyp][i][0], mTrPos[mCurHyp][i][1], x, y );
    pca[0] += x;
    pca[1] += y;
    pca[2] += mTrPos[mCurHyp][i][2];
  }
  pca[0] *= NInv;
  pca[1] *= NInv;
  pca[2] *= NInv;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() double DCAFitterN<N, Args...>::calcCollinearInflation(int cand) const
{
  // Note: only std::array and o2::gpu::GPUCommonMath are used here, no host-only <algorithm>/<cmath>,
  // so that the method stays compilable for the device even though it is currently not called.
  std::array<std::array<double, 3>, N> u{};
  int nu = 0;

  for (int i = 0; i < N; ++i) {
    std::array<float, 3> p{};
    if (!getTrack(i, cand).getPxPyPzGlo(p)) {
      continue;
    }
    const float p2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2]; // float: GPUCommonMath::Sqrt is float-only and p is float anyway
    if (p2 <= 0.f) {
      continue;
    }
    const double pI = 1. / o2::gpu::GPUCommonMath::Sqrt(p2);
    u[nu++] = {p[0] * pI, p[1] * pI, p[2] * pI};
  }

  if (nu < 2) {
    return 1.;
  }

  double sin2Mean = 0.;
  int npairs = 0;
  for (int i = 0; i < nu; ++i) {
    for (int j = i + 1; j < nu; ++j) {
      double cij = u[i][0] * u[j][0] + u[i][1] * u[j][1] + u[i][2] * u[j][2];
      cij = o2::gpu::GPUCommonMath::Clamp(cij, -1., 1.);
      sin2Mean += o2::gpu::GPUCommonMath::Max(0., 1. - cij * cij);
      ++npairs;
    }
  }
  sin2Mean /= npairs;

  constexpr double Sin2Ref = 1.e-5;
  constexpr double MaxInflation = 1.e4;
  if (sin2Mean <= 0.) {
    return MaxInflation;
  }
  return sin2Mean < Sin2Ref ? o2::gpu::GPUCommonMath::Min(MaxInflation, Sin2Ref / sin2Mean) : 1.;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() o2::math_utils::SMatrix<double, 3, 3, o2::math_utils::MatRepSym<double, 3>> DCAFitterN<N, Args...>::calcPCACovMatrix(int cand) const
{
  // Each track measures Y and Z at the vertex X. With the local slopes
  // sy = dY/dX and sz = dZ/dX, its vertex measurement matrix is
  // H = {{-sy, 1, 0}, {-sz, 0, 1}}. The longitudinal information must come
  // from the track geometry, not from a dummy X variance: hence the per-track
  // information matrices are built here WITHOUT the sxx regularization used by
  // the minimization (TrackCovI::XRegNone), otherwise the vertex error along the
  // weakly constrained direction would be defined by that dummy term.
  // A singular/ill-conditioned sum is caught below and replaced by a loose dummy.
  // In the CollinearPenalty mode the penalty adds information along the common prong direction, see addCollinearPenaltyInfo.
  // This information is meaningful only with the slope-driven longitudinal information of the tracks: the dummy X error of
  // the mOldMode would define a (much too small) error along the flight direction of collinear prongs. Since the
  // CollinearPenalty mode has no legacy to reproduce, it always uses the slope-driven information.
  const int ord = mOrder[cand];
  if (mCollDone[ord]) { // CollinearConstrained: the covariance comes from the constrained fit
    return mCollVtxCov[ord];
  }
  const bool oldCov = mOldMode && mPenWPhi[ord] <= 0.f;
  if (oldCov) { // sum the inverses of the rotated dummy-X track covariances and invert the sum
    MatSym3D covm;
    int nAdded = 0;
    for (int i = N; i--;) { // calculate sum of inverses
      // RS by using Similarity(mTrCFVT[mOrder[cand]][i], getTrackCovMatrix(i, cand)) we underestimate the error, use simple rotation
      MatSym3D covTr = o2::math_utils::Similarity(getTrackRotMatrix(i), getTrackCovMatrix(i, cand));
      if (covTr.Invert()) {
        covm += covTr;
        nAdded++;
      }
    }
    if (nAdded && covm.Invert()) {
      return covm;
    }
    // correct way has failed, use simple sum
    MatSym3D covmSum;
    for (int i = N; i--;) {
      covmSum += o2::math_utils::Similarity(getTrackRotMatrix(i), getTrackCovMatrix(i, cand));
    }
    return covmSum;
  }
  MatSym3D info;
  auto* arrmat = info.Array();
  memset(arrmat, 0, sizeof(info));
  for (int i = N; i--;) {
    TrackCovI tcov;
    tcov.set(mCandTr[ord][i], TrackCovI::XRegNone, oldCov);
    addRotatedTrackInfo(arrmat, mTrAux[i], tcov);
  }
  addCollinearPenaltyInfo(info, ord);
  const double maxDiag = o2::gpu::GPUCommonMath::Max(o2::gpu::GPUCommonMath::Max(info(0, 0), info(1, 1)), info(2, 2));
  const double det2 = info(0, 0) * info(1, 1) - info(1, 0) * info(1, 0);
  const double det3 = info(0, 0) * (info(1, 1) * info(2, 2) - info(2, 1) * info(2, 1)) -
                      info(1, 0) * (info(1, 0) * info(2, 2) - info(2, 1) * info(2, 0)) +
                      info(2, 0) * (info(1, 0) * info(2, 1) - info(1, 1) * info(2, 0));
  constexpr double MinRelDet = 1.e-12;
  const bool isWellConditionedInfo = maxDiag > 0. && info(0, 0) > 0. && det2 > 0. && det3 > MinRelDet * maxDiag * maxDiag * maxDiag;
  if (isWellConditionedInfo) {
    auto cov = info;
    if (cov.Invert() && cov(0, 0) > 0. && cov(1, 1) > 0. && cov(2, 2) > 0.) {
      // TODO: for the collinear mode the covariance along the (badly defined) common direction
      // may need an extra inflation, calcCollinearInflation() provides a candidate scaling.
      // Kept disabled until validated on data.
      // if (isCollinear()) {
      //   cov *= calcCollinearInflation(cand);
      // }
      return cov;
    }
  }
  if (mLoggerBadPCACov.needToLog()) {
    printf("fitter %d: error (%ld muted): override ill-conditioned PCACovMatrix by dummy matrix\n", mFitterID, mLoggerBadPCACov.evCount);
  }
  // Fall back on a deliberately loose vertex covariance. Returning a tight
  // identity covariance for a singular or ill-conditioned information matrix
  // would shrink the uncertainty in the weakly constrained direction.
  memset(arrmat, 0, sizeof(info));
  info(0, 0) = 4.;
  info(1, 1) = 4.;
  info(2, 2) = 4.;
  return info;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::calcTrackResiduals()
{
  // calculate residuals
  Vec3D vtxLoc;
  for (int i = N; i--;) {
    mTrRes[mCurHyp][i] = mTrPos[mCurHyp][i];
    vtxLoc = mPCA[mCurHyp];
    o2::math_utils::rotateZInvd(vtxLoc[0], vtxLoc[1], vtxLoc[0], vtxLoc[1], mTrAux[i].s, mTrAux[i].c); // glo->loc
    mTrRes[mCurHyp][i] -= vtxLoc;
  }
}

//___________________________________________________________________
template <int N, typename... Args>
GPUdi() void DCAFitterN<N, Args...>::calcTrackDerivatives()
{
  // calculate track derivatives over X param
  for (int i = N; i--;) {
    mTrDer[mCurHyp][i].set(mCandTr[mCurHyp][i], mBz);
  }
}

//___________________________________________________________________
template <int N, typename... Args>
GPUdi() double DCAFitterN<N, Args...>::calcChi2() const
{
  // calculate current chi2
  double chi2 = 0;
  for (int i = N; i--;) {
    const auto& res = mTrRes[mCurHyp][i];
    const auto& covI = mTrcEInv[mCurHyp][i];
    chi2 += res[0] * res[0] * covI.sxx + res[1] * res[1] * covI.syy + res[2] * res[2] * covI.szz +
            2. * (res[0] * res[1] * covI.sxy + res[0] * res[2] * covI.sxz + res[1] * res[2] * covI.syz);
  }
  if (usePenalty()) {
    float dPhi;
    chi2 += calcCollinearPenalty(dPhi);
  }
  return chi2;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUdi() double DCAFitterN<N, Args...>::calcChi2NoErr() const
{
  // calculate current chi2 of abs. distance minimization
  double chi2 = 0;
  for (int i = N; i--;) {
    const auto& res = mTrRes[mCurHyp][i];
    chi2 += res[0] * res[0] + res[1] * res[1] + res[2] * res[2];
  }
  if (usePenalty()) {
    float dPhi;
    chi2 += calcCollinearPenalty(dPhi);
  }
  return chi2;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::correctTracks(const VecND& corrX)
{
  // Propagate the actual candidate tracks to the updated X. Updating only mTrPos by a Taylor
  // expansion (as was done before) leaves mCandTr at the previous X, hence calcTrackDerivatives()
  // (which reads mCandTr) stays insensitive to the update and the slopes/curvatures remain frozen
  // at the seed for all Newton iterations.
  // The analytic constant-Bz transport is used on purpose (rather than propagate{Param}ToX with the
  // Propagator and material corrections): the Newton corrections are small, but the track state must
  // stay synchronized with mTrPos for the next derivative update. The final propagation to the PCA
  // (propagateTracksToVertex) refetches the original tracks and does use the full transport.
  if (mOldMode) { // update mTrPos only, by the Taylor expansion, leaving mCandTr at the previous X
    for (int i = N; i--;) {
      const auto& trDer = mTrDer[mCurHyp][i];
      auto dx2h = 0.5 * corrX[i] * corrX[i];
      mTrPos[mCurHyp][i][0] -= corrX[i];
      mTrPos[mCurHyp][i][1] -= trDer.dydx * corrX[i] - dx2h * trDer.d2ydx2;
      mTrPos[mCurHyp][i][2] -= trDer.dzdx * corrX[i] - dx2h * trDer.d2zdx2;
    }
    return true;
  }
  for (int i = N; i--;) {
    auto& trc = mCandTr[mCurHyp][i];
    const float x = static_cast<float>(mTrPos[mCurHyp][i][0] - corrX[i]);
    const bool propagated = mUseAbsDCA ? trc.propagateParamTo(x, mBz) : trc.propagateTo(x, mBz);
    if (!propagated) { // flag and log as done by propagate{Param}ToX
      mPropFailed[mCurHyp] = true;
      if (mLoggerBadProp.needToLog()) {
#ifndef GPUCA_GPUCODE
        printf("fitter %d: error (%ld muted): Newton step propagation to %.4f failed for %s\n", mFitterID, mLoggerBadProp.evCount, x, trc.asString().c_str());
#else
        printf("fitter %d: error (%ld muted): Newton step propagation to %.4f failed\n", mFitterID, mLoggerBadProp.evCount, x);
#endif
      }
      return false;
    }
    setTrackPos(mTrPos[mCurHyp][i], trc);
  }
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::propagateTracksToVertex(int icand)
{
  // propagate tracks to current vertex
  int ord = mOrder[icand];
  if (mTrPropDone[ord]) {
    return true;
  }

  // need to refit taking as a seed already found vertex
  if (mRefitWithMatCorr) {
    int curHypSav = mCurHyp, curCrosIDAlt = mCrossIDAlt; // save
    const auto collModeSav = mCollinearMode;
    const float maxChi2Sav = mMaxChi2, maxDZIniSav = mMaxDZIni;
    mCurHyp = ord;
    mCrossIDAlt = -1; // disable alternative check
    // refit with the collinear mode and chi2 cut of the process call which found the candidate, even if they were changed after
    // it (the users may apply special settings to the process call only); the seeding cut on the prongs DZ is not applied
    mCollinearMode = mCollModeUsed;
    mMaxChi2 = mMaxChi2Used;
    mMaxDZIni = -1.f;
    auto restore = [this, curHypSav, curCrosIDAlt, collModeSav, maxChi2Sav, maxDZIniSav]() {
      this->mCurHyp = curHypSav;
      this->mCrossIDAlt = curCrosIDAlt;
      this->mCollinearMode = collModeSav;
      this->mMaxChi2 = maxChi2Sav;
      this->mMaxDZIni = maxDZIniSav;
    };
    if (!(useConstraint() ? minimizeChi2Collinear() : (mUseAbsDCA ? minimizeChi2NoErr() : minimizeChi2()))) { // do final propagation
      restore();
      return false;
    }
    restore();
  }

  for (int i = N; i--;) {
    if (mUseAbsDCA || mUsePropagator || mMatCorr != o2::base::Propagator::MatCorrType::USEMatCorrNONE) {
      mCandTr[ord][i] = *mOrigTrPtr[i]; // fetch the track again, as mCandTr might have been propagated w/o errors or material corrections might be wrong
    }
    auto x = mTrAux[i].c * mPCA[ord][0] + mTrAux[i].s * mPCA[ord][1]; // X of PCA in the track frame
    if (!propagateToX(mCandTr[ord][i], x)) {
      return false;
    }
  }

  mTrPropDone[ord] = true;
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUdi() o2::track::TrackPar DCAFitterN<N, Args...>::getTrackParamAtPCA(int i, int icand)
{
  // propagate tracks param only to current vertex (if not already done)
  int ord = mOrder[icand];
  o2::track::TrackPar trc(mCandTr[ord][i]);
  if (!mTrPropDone[ord]) {
    auto x = mTrAux[i].c * mPCA[ord][0] + mTrAux[i].s * mPCA[ord][1]; // X of PCA in the track frame
    if (!propagateParamToX(trc, x)) {
      trc.invalidate();
    }
  }
  return trc;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUdi() double DCAFitterN<N, Args...>::getAbsMax(const VecND& v)
{
  double mx = -1;
  for (int i = N; i--;) {
    auto vai = o2::gpu::GPUCommonMath::Abs(v[i]);
    if (mx < vai) {
      mx = vai;
    }
  }
  return mx;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::minimizeChi2()
{
  // find best chi2 (weighted DCA) of N tracks in the vicinity of the seed PCA
  for (int i = N; i--;) {
    mCandTr[mCurHyp][i] = *mOrigTrPtr[i];
    auto x = mTrAux[i].c * mPCA[mCurHyp][0] + mTrAux[i].s * mPCA[mCurHyp][1]; // X of PCA in the track frame
    if (x < mMinXSeed) {
      mFitStatus[mCurHyp] = FitStatus::RejTrackX;
      return false;
    }
    if (!propagateToX(mCandTr[mCurHyp][i], x)) {
      return false;
    }
    setTrackPos(mTrPos[mCurHyp][i], mCandTr[mCurHyp][i]);                                     // prepare positions
    if (!mTrcEInv[mCurHyp][i].set(mCandTr[mCurHyp][i], TrackCovI::XRegErrFactor, mOldMode)) { // prepare inverse cov.matrices at starting point
      if (mLoggerBadCov.needToLog()) {
#ifndef GPUCA_GPUCODE
        printf("fitter %d: error (%ld muted): overrode invalid track covariance from %s\n",
               mFitterID, mLoggerBadCov.evCount, mCandTr[mCurHyp][i].asString().c_str());
#else
        printf("fitter %d: error (%ld muted): overrode invalid track covariance cyy:%e czz:%e cyz:%e\n",
               mFitterID, mLoggerBadCov.evCount, mCandTr[mCurHyp][i].getSigmaY2(), mCandTr[mCurHyp][i].getSigmaZ2(), mCandTr[mCurHyp][i].getSigmaZY());
#endif
      }
      mFitStatus[mCurHyp] = FitStatus::FailInvCov;
      if (mBadCovPolicy == Discard) {
        return false;
      } else if (mBadCovPolicy == OverrideAndFlag) {
        mPropFailed[mCurHyp] = true;
      } // otherwise, just use overridden errors w/o flagging
    }
  }

  if (mMaxDZIni > 0 && !roughDZCut()) { // apply rough cut on tracks Z difference
    mFitStatus[mCurHyp] = FitStatus::RejTrackRoughZ;
    return false;
  }
  if (usePenalty() && !setCollinearPenaltyWeights()) {
    return false;
  }

  if (!calcPCACoefs()) { // prepare tracks contribution matrices to the global PCA
    return false;
  }
  calcPCA();            // current PCA
  calcTrackResiduals(); // current track residuals
  float chi2Upd, chi2 = calcChi2();
  do {
    calcTrackDerivatives(); // current track derivatives (1st and 2nd)
    calcResidDerivatives(); // current residals derivatives (1st and 2nd)
    calcChi2Derivatives();  // current chi2 derivatives (1st and 2nd)

    // do Newton-Rapson iteration with corrections = - dchi2/d{x0..xN} * [ d^2chi2/d{x0..xN}^2 ]^-1
    if (!mD2Chi2Dx2.Invert()) {
      if (mLoggerBadInv.needToLog()) {
        printf("fitter %d: error (%ld muted): Inversion failed\n", mFitterID, mLoggerBadCov.evCount);
      }
      mFitStatus[mCurHyp] = FitStatus::FailInv2ndDeriv;
      return false;
    }
    VecND dx = mD2Chi2Dx2 * mDChi2Dx;
    if (!correctTracks(dx)) {
      mFitStatus[mCurHyp] = FitStatus::FailCorrTracks;
      return false;
    }
    calcPCA(); // updated PCA
    if (mCrossIDAlt >= 0 && closerToAlternative()) {
      mFitStatus[mCurHyp] = FitStatus::FailCloserAlt;
      mAllowAltPreference = false;
      return false;
    }
    calcTrackResiduals(); // updated residuals
    chi2Upd = calcChi2(); // updated chi2
    if (getAbsMax(dx) < mMinParamChange || chi2Upd > chi2 * mMinRelChi2Change) {
      chi2 = chi2Upd;
      mFitStatus[mCurHyp] = FitStatus::Converged;
      break; // converged
    }
    chi2 = chi2Upd;
  } while (++mNIters[mCurHyp] < mMaxIter);
  if (mNIters[mCurHyp] == mMaxIter) {
    mFitStatus[mCurHyp] = FitStatus::MaxIter;
  }
  //
  mChi2[mCurHyp] = chi2 * NInv;
  if (mChi2[mCurHyp] >= mMaxChi2) {
    mFitStatus[mCurHyp] = FitStatus::RejChi2Max;
    return false;
  }
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::minimizeChi2NoErr()
{
  // find best chi2 (absolute DCA) of N tracks in the vicinity of the PCA seed

  for (int i = N; i--;) {
    mCandTr[mCurHyp][i] = *mOrigTrPtr[i];
    auto x = mTrAux[i].c * mPCA[mCurHyp][0] + mTrAux[i].s * mPCA[mCurHyp][1]; // X of PCA in the track frame
    if (x < mMinXSeed) {
      mFitStatus[mCurHyp] = FitStatus::RejTrackX;
      return false;
    }
    if (!propagateParamToX(mCandTr[mCurHyp][i], x)) {
      return false;
    }
    setTrackPos(mTrPos[mCurHyp][i], mCandTr[mCurHyp][i]); // prepare positions
  }
  if (mMaxDZIni > 0 && !roughDZCut()) { // apply rough cut on tracks Z difference
    mFitStatus[mCurHyp] = FitStatus::RejTrackRoughZ;
    return false;
  }
  if (usePenalty() && !setCollinearPenaltyWeights()) {
    return false;
  }

  calcPCANoErr();       // current PCA
  calcTrackResiduals(); // current track residuals
  float chi2Upd, chi2 = calcChi2NoErr();
  do {
    calcTrackDerivatives();      // current track derivatives (1st and 2nd)
    calcResidDerivativesNoErr(); // current residals derivatives (1st and 2nd)
    calcChi2DerivativesNoErr();  // current chi2 derivatives (1st and 2nd)

    // do Newton-Rapson iteration with corrections = - dchi2/d{x0..xN} * [ d^2chi2/d{x0..xN}^2 ]^-1
    if (!mD2Chi2Dx2.Invert()) {
      if (mLoggerBadInv.needToLog()) {
        printf("fitter %d: error (%ld muted): Inversion failed\n", mFitterID, mLoggerBadCov.evCount);
      }
      mFitStatus[mCurHyp] = FitStatus::FailInv2ndDeriv;
      return false;
    }
    VecND dx = mD2Chi2Dx2 * mDChi2Dx;
    if (!correctTracks(dx)) {
      mFitStatus[mCurHyp] = FitStatus::FailCorrTracks;
      return false;
    }
    calcPCANoErr(); // updated PCA
    if (mCrossIDAlt >= 0 && closerToAlternative()) {
      mFitStatus[mCurHyp] = FitStatus::FailCloserAlt;
      mAllowAltPreference = false;
      return false;
    }
    calcTrackResiduals();      // updated residuals
    chi2Upd = calcChi2NoErr(); // updated chi2
    if (getAbsMax(dx) < mMinParamChange || chi2Upd > chi2 * mMinRelChi2Change) {
      chi2 = chi2Upd;
      mFitStatus[mCurHyp] = FitStatus::Converged;
      break; // converged
    }
    chi2 = chi2Upd;
  } while (++mNIters[mCurHyp] < mMaxIter);
  if (mNIters[mCurHyp] == mMaxIter) {
    mFitStatus[mCurHyp] = FitStatus::MaxIter;
  }
  //
  mChi2[mCurHyp] = chi2 * NInv;
  if (mChi2[mCurHyp] >= mMaxChi2) {
    mFitStatus[mCurHyp] = FitStatus::RejChi2Max;
    return false;
  }
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::roughDZCut() const
{
  // apply rough cut on DZ between the tracks in the seed point
  bool accept = true;
  for (int i = N; accept && i--;) {
    for (int j = i; j--;) {
      if (o2::gpu::GPUCommonMath::Abs(mCandTr[mCurHyp][i].getZ() - mCandTr[mCurHyp][j].getZ()) > mMaxDZIni) {
        accept = false;
        break;
      }
    }
  }
  return accept;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::minimizeChi2Collinear()
{
  // Fit of the 2 prongs of a massless parent decay (e.g. photon conversion) imposing collinearity at the decay point.
  // In a common frame (alpha = azimuth of the parent at the seed) and at the vertex X_V both prongs share the
  // parameters u = (y, z, snp, tgl), while their q/pT stay individual. The fit parameters are
  //   theta = (dX, y, z, snp, tgl, q/pT_0, q/pT_1),  dX = X_V - X,
  // with X the common X to which both prongs are propagated: 10 measurements, 7 parameters, ndf = 3.
  // Linearizing the transport of the shared state from X_V to X:
  //   s_i(X) = (u, q/pT_i) - dX * ds_i/dX,   ds_i/dX = (snp_i/csp_i, tgl_i/csp_i, crv_i, 0, 0),
  // the weighted LSQ solution is obtained in one step, then the prongs are moved to X_V and the procedure is iterated
  // (Gauss-Newton) until |dX| < mMinParamChange.
  // Since dsnp/dX = crv has opposite signs for opposite charges, the equality of the prong directions constrains the vertex
  // position along the flight direction, which is only weakly constrained by the DCA of (nearly) collinear prongs.
  using Vec7D = o2::math_utils::SVector<double, 7>;
  using Vec5D = o2::math_utils::SVector<double, 5>;
  using MatSym7D = o2::math_utils::SMatrix<double, 7, 7, o2::math_utils::MatRepSym<double, 7>>;
  using MatSym5D = o2::math_utils::SMatrix<double, 5, 5, o2::math_utils::MatRepSym<double, 5>>;
  using Mat57D = o2::math_utils::SMatrix<double, 5, 7, o2::math_utils::MatRepStd<double, 5, 7>>;
  constexpr int NPar = 7, NMeas = 5;
  mCollDone[mCurHyp] = false;

  for (int i = N; i--;) { // bring the prongs to the seed, in their own frames
    mCandTr[mCurHyp][i] = *mOrigTrPtr[i];
    auto x = mTrAux[i].c * mPCA[mCurHyp][0] + mTrAux[i].s * mPCA[mCurHyp][1]; // X of PCA in the track frame
    if (x < mMinXSeed) {
      mFitStatus[mCurHyp] = FitStatus::RejTrackX;
      return false;
    }
    if (!propagateToX(mCandTr[mCurHyp][i], x)) {
      return false;
    }
    setTrackPos(mTrPos[mCurHyp][i], mCandTr[mCurHyp][i]);
  }
  if (mMaxDZIni > 0 && !roughDZCut()) { // apply rough cut on tracks Z difference
    mFitStatus[mCurHyp] = FitStatus::RejTrackRoughZ;
    return false;
  }
  // the constraint along the flight direction requires a neutral parent of 2 charged prongs and a field
  const auto& trc0 = mCandTr[mCurHyp][0];
  const auto& trc1 = mCandTr[mCurHyp][1];
  std::array<float, 3> p0{}, p1{};
  if (trc0.getCharge() == 0 || trc0.getCharge() + trc1.getCharge() != 0 ||
      o2::gpu::GPUCommonMath::Abs(trc0.getCurvature(mBz) - trc1.getCurvature(mBz)) < o2::constants::math::Almost0 ||
      !trc0.getPxPyPzGlo(p0) || !trc1.getPxPyPzGlo(p1)) {
    mFitStatus[mCurHyp] = FitStatus::FailCollinear;
    return false;
  }
  // common frame
  const float alpha = o2::gpu::GPUCommonMath::ATan2(p0[1] + p1[1], p0[0] + p1[0]);
  float sna, csa;
  o2::gpu::GPUCommonMath::SinCos(alpha, sna, csa);
  double x = csa * mPCA[mCurHyp][0] + sna * mPCA[mCurHyp][1], xFit = x;
  std::array<Track, 2> trc = {trc0, trc1};
  const bool fullTransport = mUsePropagator || mMatCorr != o2::base::Propagator::MatCorrType::USEMatCorrNONE;
  for (int i = 0; i < 2; i++) {
    if (!trc[i].rotate(alpha) || !trc[i].propagateTo(static_cast<float>(x), mBz)) {
      mFitStatus[mCurHyp] = FitStatus::FailProp;
      mPropFailed[mCurHyp] = true;
      return false;
    }
  }

  MatSym7D cov{};
  Vec7D theta{};
  double chi2 = 0.;
  bool converged = false;
  bool optFinal = false; // CollinearConstrainedOpt: final solution at the X of the line search, with dX fixed to 0
  mNIters[mCurHyp] = 0;
  while (true) {
    do {
      xFit = x;
      MatSym7D nrm{};
      Vec7D rhs{};
      std::array<MatSym5D, 2> wgh{};
      std::array<Mat57D, 2> fm{};
      std::array<Vec5D, 2> meas{};
      for (int i = 0; i < 2; i++) {
        const auto& t = trc[i];
        auto& g = wgh[i];
        for (int a = 0; a < NMeas; a++) {
          meas[i][a] = t.getParam(a);
          for (int b = 0; b <= a; b++) {
            g(a, b) = t.getCovarElem(a, b);
          }
        }
        if (!g.Invert()) {
          mFitStatus[mCurHyp] = FitStatus::FailInvCov;
          return false;
        }
        const double cspI = 1. / t.getCsp();
        auto& f = fm[i]; // d s_i / d theta
        f(0, 0) = -t.getSnp() * cspI;
        f(1, 0) = -t.getTgl() * cspI;
        f(2, 0) = -t.getCurvature(mBz);
        f(0, 1) = f(1, 2) = f(2, 3) = f(3, 4) = 1.;
        f(4, 5 + i) = 1.;
        double gf[NMeas][NPar] = {}; // G_i * F_i
        for (int k = 0; k < NMeas; k++) {
          for (int a = 0; a < NPar; a++) {
            for (int l = 0; l < NMeas; l++) {
              gf[k][a] += g(k, l) * f(l, a);
            }
          }
        }
        for (int a = 0; a < NPar; a++) { // accumulate F^T G F and F^T G s
          for (int k = 0; k < NMeas; k++) {
            rhs[a] += gf[k][a] * meas[i][k];
          }
          for (int b = 0; b <= a; b++) {
            double s = 0.;
            for (int k = 0; k < NMeas; k++) {
              s += f(k, a) * gf[k][b];
            }
            nrm(a, b) += s;
          }
        }
      }
      cov = nrm;
      if (!cov.Invert() || cov(0, 0) <= 0.) {
        if (mLoggerBadInv.needToLog()) {
          printf("fitter %d: error (%ld muted): collinear fit inversion failed\n", mFitterID, mLoggerBadInv.evCount);
        }
        mFitStatus[mCurHyp] = FitStatus::FailInvWeight;
        return false;
      }
      theta = cov * rhs;
      if (optFinal) { // solution conditional on dX = 0 (Gaussian conditioning), the full covariance keeps the uncertainty of X
        for (int a = 1; a < NPar; a++) {
          theta[a] -= cov(a, 0) / cov(0, 0) * theta[0];
        }
        theta[0] = 0.;
      }
      chi2 = 0.;
      for (int i = 0; i < 2; i++) { // explicit loops: the GPU SMatrix lacks some of the needed expressions
        double res[NMeas];
        for (int k = 0; k < NMeas; k++) {
          res[k] = meas[i][k];
          for (int a = 0; a < NPar; a++) {
            res[k] -= fm[i](k, a) * theta[a];
          }
        }
        for (int k = 0; k < NMeas; k++) {
          for (int l = 0; l < NMeas; l++) {
            chi2 += res[k] * wgh[i](k, l) * res[l];
          }
        }
      }
      if (optFinal) {
        break;
      }
      if (o2::gpu::GPUCommonMath::Abs(theta[0]) < mMinParamChange) {
        converged = true;
        break;
      }
      x += theta[0]; // move the prongs to the new vertex estimate
      for (int i = 0; i < 2; i++) {
        if (fullTransport) {
          // propagate the original prong in its own frame to the new vertex estimate (x, y) of the common frame with the material
          // corrections and/or the 3D field, then only the short step to the common X is done analytically. Restarting from the
          // original track avoids accumulating the material effects when the vertex estimate moves back and forth
          trc[i] = *mOrigTrPtr[i];
          const double xLab = csa * x - sna * theta[1], yLab = sna * x + csa * theta[1];
          float sna0, csa0;
          o2::gpu::GPUCommonMath::SinCos(trc[i].getAlpha(), sna0, csa0);
          if (!propagateToX(trc[i], static_cast<float>(csa0 * xLab + sna0 * yLab)) || !trc[i].rotate(alpha)) {
            mFitStatus[mCurHyp] = FitStatus::FailCorrTracks;
            return false;
          }
        }
        if (!trc[i].propagateTo(static_cast<float>(x), mBz)) {
          mPropFailed[mCurHyp] = true;
          mFitStatus[mCurHyp] = FitStatus::FailCorrTracks;
          return false;
        }
      }
    } while (++mNIters[mCurHyp] < mMaxIter);
    if (mCollinearMode != CollinearConstrainedOpt || optFinal) {
      break;
    }
    // CollinearConstrainedOpt: the Gauss-Newton solution is the stationary point of the chi2 with the prong covariances frozen,
    // the maximum likelihood one accounts also for their dependence on the vertex X, see collinearLineSearch
    double xOpt = x;
    if (!collinearLineSearch(trc, alpha, x, xOpt)) {
      break; // keep the Gauss-Newton solution
    }
    std::array<Track, 2> trcOpt = trc;
    if (!trcOpt[0].propagateTo(static_cast<float>(xOpt), mBz) || !trcOpt[1].propagateTo(static_cast<float>(xOpt), mBz)) {
      break;
    }
    trc = trcOpt;
    x = xOpt;
    optFinal = true;
  }
  mFitStatus[mCurHyp] = converged ? FitStatus::Converged : FitStatus::MaxIter;

  // vertex in the lab frame
  const double xV = xFit + theta[0];
  mPCA[mCurHyp][0] = csa * xV - sna * theta[1];
  mPCA[mCurHyp][1] = sna * xV + csa * theta[1];
  mPCA[mCurHyp][2] = theta[2];
  if (mPCA[mCurHyp][0] * mPCA[mCurHyp][0] + mPCA[mCurHyp][1] * mPCA[mCurHyp][1] > mMaxR2) {
    mFitStatus[mCurHyp] = FitStatus::RejRadius;
    return false;
  }
  const double rot[3][3] = {{csa, -sna, 0.}, {sna, csa, 0.}, {0., 0., 1.}}; // vertex covariance R * C_loc * R^T, explicit loops for the GPU
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b <= a; b++) {
      double s = 0.;
      for (int k = 0; k < 3; k++) {
        for (int l = 0; l < 3; l++) {
          s += rot[a][k] * cov(k, l) * rot[b][l];
        }
      }
      mCollVtxCov[mCurHyp](a, b) = s;
    }
  }

  // neutral parent at xV: y,z,snp,tgl and 1/pT = 1/(pT0 + pT1) of the collinear prongs. Since the parent parameters are
  // defined at the fixed X = xV, the uncertainty of the vertex X is transferred to y and z along the parent direction.
  const double q0 = theta[5], q1 = theta[6], aq0 = o2::gpu::GPUCommonMath::Abs(q0), aq1 = o2::gpu::GPUCommonMath::Abs(q1);
  const double snp = theta[3], tgl = theta[4];
  if (aq0 < o2::constants::math::Almost0 || aq1 < o2::constants::math::Almost0 || o2::gpu::GPUCommonMath::Abs(snp) >= o2::constants::math::Almost1) {
    mFitStatus[mCurHyp] = FitStatus::FailCollinear;
    return false;
  }
  const double ptI = aq0 * aq1 / (aq0 + aq1), cspI = 1. / o2::gpu::GPUCommonMath::Sqrt(static_cast<float>((1. - snp) * (1. + snp)));
  Mat57D jac{};
  jac(0, 0) = -snp * cspI;
  jac(1, 0) = -tgl * cspI;
  jac(0, 1) = jac(1, 2) = jac(2, 3) = jac(3, 4) = 1.;
  jac(4, 5) = (q0 > 0. ? 1. : -1.) * ptI * ptI / (q0 * q0); // d(1/pT)/d(q/pT_0)
  jac(4, 6) = (q1 > 0. ? 1. : -1.) * ptI * ptI / (q1 * q1); // d(1/pT)/d(q/pT_1)
  mCollX[mCurHyp] = static_cast<float>(xV);
  mCollAlpha[mCurHyp] = alpha;
  mCollPar[mCurHyp] = {static_cast<float>(theta[1]), static_cast<float>(theta[2]), static_cast<float>(snp), static_cast<float>(tgl), static_cast<float>(ptI)};
  for (int a = 0; a < NMeas; a++) { // parent covariance J * cov * J^T
    for (int b = 0; b <= a; b++) {
      double s = 0.;
      for (int k = 0; k < NPar; k++) {
        for (int l = 0; l < NPar; l++) {
          s += jac(a, k) * cov(k, l) * jac(b, l);
        }
      }
      mCollParCov[mCurHyp][a * (a + 1) / 2 + b] = static_cast<float>(s);
    }
  }
  mChi2[mCurHyp] = chi2 * NInv;
  if (mChi2[mCurHyp] >= mMaxChi2) {
    mFitStatus[mCurHyp] = FitStatus::RejChi2Max;
    return false;
  }
  mCollDone[mCurHyp] = true;
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::collinearNLL(const Track& t0, const Track& t1, double& nll) const
{
  // -2 ln L (up to a constant) of the collinear hypothesis with the vertex at the common X of the prongs t0, t1 (same frame):
  // minimizing over the common (y, z, snp, tgl) and the individual q/pT leaves the 4D difference d of the prongs (y, z, snp, tgl)
  // with S = C0 + C1 the sum of their 4x4 covariances (q/pT marginalized): nll = d^T S^-1 d + ln det S.
  // Explicit Cholesky decomposition, GPU-compatible.
  constexpr int NM = 4;
  double s[NM][NM], d[NM];
  for (int a = 0; a < NM; a++) {
    d[a] = t0.getParam(a) - t1.getParam(a);
    for (int b = 0; b <= a; b++) {
      s[a][b] = t0.getCovarElem(a, b) + t1.getCovarElem(a, b);
    }
  }
  double lnDet = 0.;
  for (int a = 0; a < NM; a++) { // S = L L^T, L stored in the lower triangle of s
    for (int b = 0; b <= a; b++) {
      double v = s[a][b];
      for (int k = 0; k < b; k++) {
        v -= s[a][k] * s[b][k];
      }
      if (a == b) {
        if (v <= 0.) {
          return false;
        }
        s[a][a] = o2::gpu::GPUCommonMath::Sqrt(static_cast<float>(v));
        lnDet += 2. * o2::gpu::GPUCommonMath::Log(static_cast<float>(s[a][a]));
      } else {
        s[a][b] = v / s[b][b];
      }
    }
  }
  double chi2 = 0.;
  for (int a = 0; a < NM; a++) { // solve L u = d, chi2 = u^T u
    double v = d[a];
    for (int k = 0; k < a; k++) {
      v -= s[a][k] * d[k];
    }
    d[a] = v / s[a][a];
    chi2 += d[a] * d[a];
  }
  nll = chi2 + lnDet;
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::collinearLineSearch(const std::array<Track, 2>& trc, float alpha, double x0, double& xOpt) const
{
  // CollinearConstrainedOpt: minimum of collinearNLL over the vertex X (in the common frame alpha of the prongs trc, given at x0)
  // on a grid of step mCollOptStep within +-mCollOptHalfWin around x0; the window is re-centred at its edge (max mCollOptMaxRecentre
  // times) if the minimum is found there, and the minimum is refined by the parabola through it and its neighbours.
  // The dependence of the prong covariances on X comes from the extrapolation and from the multiple scattering of the material
  // between X and the measurements. Hence, with material corrections (CPU only) the original prongs are stepped inward over the
  // window in their own frames with the material corrections (const. Bz, w/o 3D field query) and only rotated and moved
  // analytically to each X of the common frame. Otherwise, or if the window goes beyond the original prongs, the prongs trc are
  // moved analytically (const. Bz).
  constexpr int NGMax = 2 * CollOptMaxHalfSteps + 3;
  const float h = mCollOptStep;
  const int nh = o2::gpu::GPUCommonMath::Min(static_cast<int>(mCollOptHalfWin / h + 0.5f), static_cast<int>(CollOptMaxHalfSteps)), np = 2 * nh + 1;
  double nll[NGMax]; // grid points j = 0..np-1 at xc + (j - nh) h, plus the outer neighbours at j = -1, np (index j + 1)
  bool ok[NGMax];
  float csOrig[2] = {1.f, 1.f}, xOrig[2] = {0.f, 0.f};
  bool useMat = false;
#ifndef GPUCA_GPUCODE
  useMat = mMatCorr != o2::base::Propagator::MatCorrType::USEMatCorrNONE;
  for (int i = 0; i < 2; i++) {
    xOrig[i] = mOrigTrPtr[i]->getX();
    csOrig[i] = o2::gpu::GPUCommonMath::Cos(mOrigTrPtr[i]->getAlpha() - alpha);
  }
#endif
  double xc = x0;
  for (int ir = 0; ir <= mCollOptMaxRecentre; ir++) {
    const double xHigh = xc + (nh + 1) * h;
    bool matHere = useMat;
    for (int i = 0; i < 2 && matHere; i++) {
      matHere = xHigh * csOrig[i] < xOrig[i]; // the original prong must be outside the window
    }
    Track run[2];
    if (matHere) {
      run[0] = *mOrigTrPtr[0];
      run[1] = *mOrigTrPtr[1];
    }
    for (int j = 0; j < np + 2; j++) {
      ok[j] = false;
    }
    for (int j = np; j >= -1; j--) { // from outside inward
      const double xj = xc + (j - nh) * h;
      if (xj <= 0.) {
        continue;
      }
      Track t[2];
      bool good = true;
      for (int i = 0; i < 2 && good; i++) {
        if (matHere) {
#ifndef GPUCA_GPUCODE
          good = o2::base::Propagator::Instance()->propagateToX(run[i], static_cast<float>(xj * csOrig[i]), mBz, mMaxSnp, mMaxStep, mMatCorr);
#endif
          t[i] = run[i];
          good = good && t[i].rotate(alpha);
        } else {
          t[i] = trc[i];
        }
        good = good && t[i].propagateTo(static_cast<float>(xj), mBz);
      }
      if (!good) {
        if (matHere) {
          break; // the running prongs are lost
        }
        continue;
      }
      ok[j + 1] = collinearNLL(t[0], t[1], nll[j + 1]);
    }
    int jBest = -1;
    for (int j = 0; j < np; j++) {
      if (ok[j + 1] && (jBest < 0 || nll[j + 1] < nll[jBest + 1])) {
        jBest = j;
      }
    }
    if (jBest < 0) {
      return false;
    }
    const double xb = xc + (jBest - nh) * h, nllBest = nll[jBest + 1];
    const bool okL = ok[jBest], okR = ok[jBest + 2];
    const bool beyondL = jBest == 0 && okL && nll[jBest] < nllBest;          // the minimum is beyond the left edge
    const bool beyondR = jBest == np - 1 && okR && nll[jBest + 2] < nllBest; // the minimum is beyond the right edge
    if ((beyondL || beyondR) && ir < mCollOptMaxRecentre) {
      xc = xb; // re-centre at the edge and repeat
      continue;
    }
    xOpt = xb;
    if (okL && okR) {
      const double den = nll[jBest] - 2. * nllBest + nll[jBest + 2];
      if (den > 0.) {
        const double dx = 0.5 * h * (nll[jBest] - nll[jBest + 2]) / den;
        xOpt += o2::gpu::GPUCommonMath::Abs(dx) < h ? dx : 0.;
      }
    }
    return true;
  }
  return false; // not reached
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::setCollinearPenaltyWeights()
{
  // weights of the CollinearPenalty term, from the prong covariances at the seed. In the abs.DCA minimization the prongs are
  // brought to the seed w/o errors, hence copies of the original prongs are propagated with errors
  float sig2Phi = 0.f, sig2Tgl = 0.f, sig2Pos = 0.f;
  for (int i = 0; i < 2; i++) {
    Track tmp;
    if (mUseAbsDCA) {
      tmp = *mOrigTrPtr[i];
      if (!propagateToX(tmp, mCandTr[mCurHyp][i].getX())) {
        return false;
      }
    }
    const auto& trc = mUseAbsDCA ? tmp : mCandTr[mCurHyp][i];
    sig2Phi += trc.getSigmaSnp2() / trc.getCsp2(); // dphi = dsnp/csp
    sig2Tgl += trc.getSigmaTgl2();
    sig2Pos += trc.getSigmaY2() + trc.getSigmaZ2();
  }
  mPenWPhi[mCurHyp] = sig2Phi > 0.f ? 1.f / sig2Phi : 0.f;
  mPenWTgl[mCurHyp] = sig2Tgl > 0.f ? 1.f / sig2Tgl : 0.f;
  // the abs.DCA chi2 of 2 prongs is ~ d^2/2, while the weighted one is ~ d^2/(sig0^2 + sig1^2) with sig^2 the per-coordinate
  // position variance, hence for the abs.DCA minimization the penalty is scaled by (sig0^2 + sig1^2)/2
  mPenScale[mCurHyp] = mUseAbsDCA ? 0.25f * sig2Pos : 1.f;
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::getPenaltyKinematics(int i, float& phi, float& dphi, float& d2phi) const
{
  // lab azimuth of the direction of prong i at its current X (mTrPos) and its 1st and 2nd derivatives over this X.
  // In the mOldMode mCandTr stays at the seed X while only mTrPos is moved, hence snp is extrapolated (exact for const. Bz)
  const auto& trc = mCandTr[mCurHyp][i];
  const float crv = trc.getCurvature(mBz);
  float snp = trc.getSnp() + crv * static_cast<float>(mTrPos[mCurHyp][i][0] - trc.getX());
  snp = o2::gpu::GPUCommonMath::Clamp(snp, -o2::constants::math::Almost1, o2::constants::math::Almost1);
  const float cspI = 1.f / o2::gpu::GPUCommonMath::Sqrt((1.f - snp) * (1.f + snp));
  phi = trc.getAlpha() + o2::gpu::GPUCommonMath::ASin(snp);
  dphi = crv * cspI;                // dphi/dx = crv/csp
  d2phi = dphi * dphi * snp * cspI; // d2phi/dx2 = crv^2 snp/csp^3
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() double DCAFitterN<N, Args...>::calcCollinearPenalty(float& dPhi) const
{
  // penalty on the difference of the prong directions: w_phi*dPhi^2 + w_tgl*dTgl^2 (dTgl does not depend on X for const. Bz)
  float phi0, phi1, d1, d2, sn, cs;
  getPenaltyKinematics(0, phi0, d1, d2);
  getPenaltyKinematics(1, phi1, d1, d2);
  o2::gpu::GPUCommonMath::SinCos(phi0 - phi1, sn, cs);
  dPhi = o2::gpu::GPUCommonMath::ATan2(sn, cs);
  const float dTgl = mCandTr[mCurHyp][0].getTgl() - mCandTr[mCurHyp][1].getTgl();
  return mPenScale[mCurHyp] * (mPenWPhi[mCurHyp] * dPhi * dPhi + mPenWTgl[mCurHyp] * dTgl * dTgl);
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::addCollinearPenaltyDerivatives()
{
  // add the derivatives of the penalty over the prongs X, with the factor 1/2 used for the chi2 derivatives
  float phi0, phi1, d10, d20, d11, d21, dPhi;
  getPenaltyKinematics(0, phi0, d10, d20);
  getPenaltyKinematics(1, phi1, d11, d21);
  calcCollinearPenalty(dPhi);
  const double w = mPenScale[mCurHyp] * mPenWPhi[mCurHyp];
  mDChi2Dx[0] += w * dPhi * d10;
  mDChi2Dx[1] -= w * dPhi * d11;
  mD2Chi2Dx2[0][0] += w * (d10 * d10 + dPhi * d20);
  mD2Chi2Dx2[1][1] += w * (d11 * d11 - dPhi * d21);
  mD2Chi2Dx2[1][0] -= w * d10 * d11;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::addCollinearPenaltyInfo(MatSym3D& info, int ord) const
{
  // Information on the vertex position along the common prong direction u brought by the CollinearPenalty:
  // moving the vertex by ds along u changes dPhi by (crv0*cosLam0 - crv1*cosLam1)*ds.
  double u[3], dPhiDs;
  if (N != 2 || mPenWPhi[ord] <= 0.f || !getCollinearPenaltyGeometry(ord, u, dPhiDs)) {
    return;
  }
  const double infoU = mPenWPhi[ord] * dPhiDs * dPhiDs;
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b <= a; b++) {
      info(a, b) += infoU * u[a] * u[b];
    }
  }
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::getCollinearPenaltyGeometry(int ord, double u[3], double& dPhiDs) const
{
  // unit vector u along the sum of the prong momenta and the derivative of dPhi = phi0 - phi1 over the vertex displacement along u
  dPhiDs = 0.;
  u[0] = u[1] = u[2] = 0.;
  for (int i = 0; i < 2; i++) {
    const auto& trc = mCandTr[ord][i];
    std::array<float, 3> p{};
    if (!trc.getPxPyPzGlo(p)) {
      return false;
    }
    for (int a = 0; a < 3; a++) {
      u[a] += p[a];
    }
    const float cosLam = 1.f / o2::gpu::GPUCommonMath::Sqrt(1.f + trc.getTgl() * trc.getTgl());
    dPhiDs += (i == 0 ? 1. : -1.) * trc.getCurvature(mBz) * cosLam;
  }
  const double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  if (u2 <= 0.) {
    return false;
  }
  const double uI = 1. / o2::gpu::GPUCommonMath::Sqrt(static_cast<float>(u2));
  for (int a = 0; a < 3; a++) {
    u[a] *= uI;
  }
  return true;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::addCollinearPenaltyToPCA(int ord)
{
  // CollinearPenalty with the weighted final PCA: combine the covariance-weighted mean Vw of the prongs (just set to mPCA[ord] by
  // calcPCA, with information W = mWeightInv^-1) with the penalty linearized at the penalized abs.DCA PCA Vc (from the prong
  // positions mTrPos): dPhi(V) = dPhi(Vc) + dPhiDs * u.(V - Vc). The minimum of (V-Vw)^T W (V-Vw) + wPhi dPhi(V)^2 is
  // (W + wPhi dPhiDs^2 u u^T) V = W Vw + wPhi dPhiDs (dPhiDs u.Vc - dPhi(Vc)) u, consistent with calcPCACovMatrix.
  // To be called with mCurHyp = ord.
  double u[3], dPhiDs;
  float dPhi = 0.f;
  if (N != 2 || mPenWPhi[ord] <= 0.f || !getCollinearPenaltyGeometry(ord, u, dPhiDs)) {
    return;
  }
  calcCollinearPenalty(dPhi); // at the current prong positions, i.e. at Vc
  double vc[3] = {0., 0., 0.};
  for (int i = 0; i < 2; i++) { // Vc as the mean of the prong positions
    double x, y;
    o2::math_utils::rotateZd(mTrPos[ord][i][0], mTrPos[ord][i][1], x, y, mTrAux[i].s, mTrAux[i].c);
    vc[0] += 0.5 * x;
    vc[1] += 0.5 * y;
    vc[2] += 0.5 * mTrPos[ord][i][2];
  }
  MatSym3D w = mWeightInv;
  if (!w.Invert()) {
    return;
  }
  const double wp = mPenWPhi[ord], uvc = u[0] * vc[0] + u[1] * vc[1] + u[2] * vc[2], ur = wp * dPhiDs * (dPhiDs * uvc - dPhi);
  double rhs[3];
  for (int a = 0; a < 3; a++) {
    rhs[a] = ur * u[a];
    for (int b = 0; b < 3; b++) {
      rhs[a] += w(a, b) * mPCA[ord][b];
    }
  }
  MatSym3D wt = w;
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b <= a; b++) {
      wt(a, b) += wp * dPhiDs * dPhiDs * u[a] * u[b];
    }
  }
  if (!wt.Invert()) {
    return;
  }
  for (int a = 0; a < 3; a++) {
    double s = 0.;
    for (int b = 0; b < 3; b++) {
      s += wt(a, b) * rhs[b];
    }
    mPCA[ord][a] = s;
  }
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() float DCAFitterN<N, Args...>::getCollinearParentAlpha(int ord, bool sectorAlpha) const
{
  // alpha of the frame for the parent from the collinear-constrained fit, following the TrackParCov(xyz, pxpypz,...) convention
  const float snp = o2::gpu::GPUCommonMath::Clamp(mCollPar[ord][2], -o2::constants::math::Almost1, o2::constants::math::Almost1);
  const float phiDir = mCollAlpha[ord] + o2::gpu::GPUCommonMath::ASin(snp);
  const auto& v = mPCA[ord];
  float alp = phiDir;
  if (!sectorAlpha && v[0] * v[0] + v[1] * v[1] >= 1.) {
    alp = o2::gpu::GPUCommonMath::ATan2(static_cast<float>(v[1]), static_cast<float>(v[0]));
  }
  if (sectorAlpha) {
    alp = o2::math_utils::detail::angle2Alpha<float>(alp);
  }
  float sn, cs, snd, csd;
  o2::gpu::GPUCommonMath::SinCos(alp, sn, cs);
  o2::gpu::GPUCommonMath::SinCos(phiDir, snd, csd);
  if (cs * csd + sn * snd < 0.f) { // protection against the frame where the parent would have cos(phi)<0
    alp = sectorAlpha ? o2::math_utils::detail::angle2Alpha<float>(phiDir) : phiDir;
  }
  return alp;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() bool DCAFitterN<N, Args...>::closerToAlternative() const
{
  // check if the point current PCA point is closer to the seeding XY point being tested or to alternative see (if any)
  auto dxCur = mPCA[mCurHyp][0] - mCrossings.xDCA[mCrossIDCur], dyCur = mPCA[mCurHyp][1] - mCrossings.yDCA[mCrossIDCur];
  auto dxAlt = mPCA[mCurHyp][0] - mCrossings.xDCA[mCrossIDAlt], dyAlt = mPCA[mCurHyp][1] - mCrossings.yDCA[mCrossIDAlt];
  return dxCur * dxCur + dyCur * dyCur > dxAlt * dxAlt + dyAlt * dyAlt;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() void DCAFitterN<N, Args...>::print() const
{
#ifndef GPUCA_GPUCODE_DEVICE
  LOG(info) << N << "-prong vertex fitter in " << (mUseAbsDCA ? "abs." : "weighted") << " distance minimization mode, collinear tracks mode: " << int(mCollinearMode) << " (0:off 1:seed 2:penalty 3:constrained 4:constrainedOpt)";
  if (mCollinearMode == CollinearConstrainedOpt) {
    LOG(info) << "ConstrainedOpt line search: half-window " << mCollOptHalfWin << " step " << mCollOptStep << " max re-centrings " << mCollOptMaxRecentre;
  }
  LOG(info) << "Bz: " << mBz << " MaxIter: " << mMaxIter << " MaxChi2: " << mMaxChi2 << " MatCorrType: " << int(mMatCorr);
  LOG(info) << "Stopping condition: Max.param change < " << mMinParamChange << " Rel.Chi2 change > " << mMinRelChi2Change;
  LOG(info) << "Discard candidates for : Rvtx > " << getMaxR() << " DZ between tracks > " << mMaxDZIni;
  LOG(info) << "PropagateToPCA:" << mPropagateToPCA << " WeightedFinalPCA:" << mWeightedFinalPCA << " UsePropagator:" << mUsePropagator << " RefitWithMatCorr:" << mRefitWithMatCorr;
  std::string rep{};
  for (int i = 0; i < mCrossings.nDCA; i++) {
    rep += fmt::format("seed{}:{}/{} ", i, mTrPropDone[i], mPropFailed[i]);
  }
  LOG(info) << "Last call: NCand:" << mCurHyp << " from " << mCrossings.nDCA << " seeds, prop.done/failed: " << rep;
#else
  if (mUseAbsDCA) {
    printf("%d-prong vertex fitter in abs. distance minimization mode\n", N);
  } else {
    printf("%d-prong vertex fitter in weighted distance minimization mode\n", N);
  }
  printf("Bz: %1.f MaxIter: %3.d  MaxChi2: %2.3f\n", mBz, mMaxIter, mMaxChi2);
  printf("Stopping condition: Max.param change < %2.3f Rel.Chi2 change > %2.3f\n", mMinParamChange, mMinRelChi2Change);
  printf("Discard candidates for : Rvtx > %2.3f DZ between tracks > %2.3f\n", getMaxR(), mMaxDZIni);
#endif
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() o2::track::TrackParCov DCAFitterN<N, Args...>::createParentTrackParCov(int cand, bool sectorAlpha) const
{
  const int ord = mOrder[cand];
  if (mCollDone[ord]) { // neutral parent from the collinear-constrained fit, including the position-momentum correlations
    o2::track::TrackParCov parent(mCollX[ord], mCollAlpha[ord], mCollPar[ord], mCollParCov[ord], 0);
    parent.rotate(getCollinearParentAlpha(ord, sectorAlpha)); // on failure stays in the fit frame
    return parent;
  }
  std::array<float, o2::track::kLabCovMatSize> covV = {0.};
  std::array<float, 3> pvecV = {0.};
  int q = 0;
  for (int it = 0; it < N; it++) {
    const auto& trc = getTrack(it, cand);
    std::array<float, 3> pvecT = {0.};
    std::array<float, o2::track::kLabCovMatSize> covT = {0.};
    trc.getPxPyPzGlo(pvecT);
    // The momentum block of getCovXYZPxPyPzGlo is already J*C*J^T for the native O2 momentum
    // parameters (snp,tgl,q/pt), with the track-frame alpha rotation folded into J, so there is
    // no need to re-derive it here (and both methods share the same |q/pt|/|snp| validity guard,
    // zeroing the covariance if it fails). The daughter momentum covariances are summed in the
    // lab px,py,pz frame; the TrackParCov constructor below rotates the sum to the parent frame.
    trc.getCovXYZPxPyPzGlo(covT);
    constexpr int MomInd[6] = {9, 13, 14, 18, 19, 20}; // cov matrix elements for momentum component
    for (int i = 0; i < 6; i++) {
      covV[MomInd[i]] += covT[MomInd[i]];
    }
    for (int i = 0; i < 3; i++) {
      pvecV[i] += pvecT[i];
    }
    q += trc.getCharge();
  }
  auto covVtxV = calcPCACovMatrix(cand);
  covV[0] = covVtxV(0, 0);
  covV[1] = covVtxV(1, 0);
  covV[2] = covVtxV(1, 1);
  covV[3] = covVtxV(2, 0);
  covV[4] = covVtxV(2, 1);
  covV[5] = covVtxV(2, 2);
  return o2::track::TrackParCov(getPCACandidatePos(cand), pvecV, covV, q, sectorAlpha);
}

//___________________________________________________________________
template <int N, typename... Args>
GPUd() o2::track::TrackPar DCAFitterN<N, Args...>::createParentTrackPar(int cand, bool sectorAlpha) const
{
  const int ord = mOrder[cand];
  if (mCollDone[ord]) { // neutral parent from the collinear-constrained fit
    o2::track::TrackPar parent(mCollX[ord], mCollAlpha[ord], mCollPar[ord], 0);
    parent.rotate(getCollinearParentAlpha(ord, sectorAlpha)); // on failure stays in the fit frame
    return parent;
  }
  const auto& trP = getTrack(0, cand);
  const auto& trN = getTrack(1, cand);
  const auto& wvtx = getPCACandidate(cand);
  std::array<float, 3> pvecV = {0.};
  int q = 0;
  for (int it = 0; it < N; it++) {
    const auto& trc = getTrack(it, cand);
    std::array<float, 3> pvecT = {0.};
    trc.getPxPyPzGlo(pvecT);
    for (int i = 0; i < 3; i++) {
      pvecV[i] += pvecT[i];
    }
    q += trc.getCharge();
  }
  const std::array<float, 3> vertex = {(float)wvtx[0], (float)wvtx[1], (float)wvtx[2]};
  return o2::track::TrackPar(vertex, pvecV, q, sectorAlpha);
}

//___________________________________________________________________
template <int N, typename... Args>
GPUdi() bool DCAFitterN<N, Args...>::propagateParamToX(o2::track::TrackPar& t, float x)
{
  bool res = true;
  if (mUsePropagator || mMatCorr != o2::base::Propagator::MatCorrType::USEMatCorrNONE) {
#ifndef GPUCA_GPUCODE
    res = o2::base::Propagator::Instance()->PropagateToXBxByBz(t, x, mMaxSnp, mMaxStep, mMatCorr);
#endif
  } else {
    res = t.propagateParamTo(x, mBz);
  }
  if (!res) {
    mFitStatus[mCurHyp] = FitStatus::FailProp;
    mPropFailed[mCurHyp] = true;
    if (mLoggerBadProp.needToLog()) {
#ifndef GPUCA_GPUCODE
      printf("fitter %d: error (%ld muted): propagation to %.4f failed for %s\n", mFitterID, mLoggerBadProp.evCount, x, t.asString().c_str());
#else
      printf("fitter %d: error (%ld muted): propagation to %.4f failed\n", mFitterID, mLoggerBadProp.evCount, x);
#endif
    }
  }
  return res;
}

//___________________________________________________________________
template <int N, typename... Args>
GPUdi() bool DCAFitterN<N, Args...>::propagateToX(o2::track::TrackParCov& t, float x)
{
  bool res = true;
  if (mUsePropagator || mMatCorr != o2::base::Propagator::MatCorrType::USEMatCorrNONE) {
#ifndef GPUCA_GPUCODE
    res = o2::base::Propagator::Instance()->PropagateToXBxByBz(t, x, mMaxSnp, mMaxStep, mMatCorr);
#endif
  } else {
    res = t.propagateTo(x, mBz);
  }
  if (!res) {
    mFitStatus[mCurHyp] = FitStatus::FailProp;
    mPropFailed[mCurHyp] = true;
    if (mLoggerBadProp.needToLog()) {
#ifndef GPUCA_GPUCODE
      printf("fitter %d: error (%ld muted): propagation to %.4f failed for %s\n", mFitterID, mLoggerBadProp.evCount, x, t.asString().c_str());
#else
      printf("fitter %d: error (%ld muted): propagation to %.4f failed\n", mFitterID, mLoggerBadProp.evCount, x);
#endif
    }
  }
  return res;
}

using DCAFitter2 = DCAFitterN<2, o2::track::TrackParCov>;
using DCAFitter3 = DCAFitterN<3, o2::track::TrackParCov>;

namespace device
{
template <typename Fitter>
void print(const int nBlocks, const int nThreads, Fitter& ft);

template <typename Fitter, class... Tr>
int process(const int nBlocks, const int nThreads, Fitter&, Tr&... args);

template <class Fitter, class... Tr>
void processBulk(const int nBlocks, const int nThreads, const int nBatches, std::vector<Fitter>& fitters, std::vector<int>& results, std::vector<Tr>&... args);
} // namespace device

} // namespace vertexing
} // namespace o2
#endif // _ALICEO2_DCA_FITTERN_

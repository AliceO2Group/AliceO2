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

#include "GPUO2ExternalUser.h" // Needed for propper settings in GPUParam.h
#include "GPUParam.h"
#include "GPUParam.inc"
#ifdef WITH_OPENMP
#include <omp.h>
#endif
#include <numeric>

#include <TTree.h>
#include <cassert>
#include <algorithm>

#include <fairlogger/Logger.h>
#include "Field/MagneticField.h"
#include "Field/MagFieldFast.h"
#include "ITSBase/GeometryTGeo.h"
#include "CommonUtils/TreeStream.h"

#include "DataFormatsTPC/Defs.h"
#include "TPCBase/ParameterElectronics.h"
#include "TPCBase/ParameterDetector.h"
#include "MathUtils/Cartesian.h"
#include "MathUtils/Utils.h"
#include "CommonConstants/MathConstants.h"
#include "CommonConstants/PhysicsConstants.h"
#include "CommonConstants/GeomConstants.h"
#include "DetectorsBase/GeometryManager.h"
#include "DetectorsBase/GlobalParams.h"

#include <Math/SMatrix.h>
#include <Math/SVector.h>
#include <TFile.h>
#include <TGeoGlobalMagField.h>
#include "SimulationDataFormat/MCTruthContainer.h"
#include "TPCReconstruction/TPCFastTransformHelperO2.h"
#include "CommonUtils/NameConf.h"
#include "ReconstructionDataFormats/Vertex.h"
#include "GlobalTracking/MatchTPCITS.h"
#include "DataFormatsGlobalTracking/RecoContainer.h"
#include "DataFormatsGlobalTracking/RecoContainerCreateTracksVariadic.h"
#include "DataFormatsGlobalTracking/TrackTuneParams.h"
#include "DataFormatsTPC/WorkflowHelper.h"
#include "DetectorsBase/GRPGeomHelper.h"
#include "ITStracking/IOUtils.h"

#ifdef ENABLE_UPGRADES
#include "ITS3Reconstruction/IOUtils.h"
#endif

using namespace o2::globaltracking;

using MatrixDSym4 = ROOT::Math::SMatrix<double, 4, 4, ROOT::Math::MatRepSym<double, 4>>;
using MatrixD4 = ROOT::Math::SMatrix<double, 4, 4, ROOT::Math::MatRepStd<double, 4>>;
using NAMES = o2::base::NameConf;
using GTrackID = o2::dataformats::GlobalTrackID;
using TrackTunePar = o2::globaltracking::TrackTuneParams;
constexpr float MatchTPCITS::Tan70, MatchTPCITS::Cos70I2, MatchTPCITS::MaxSnp, MatchTPCITS::MaxTgp;

const o2::gpu::GPUTPCGeometry MatchTPCITS::TPCGeometry{};

//______________________________________________
MatchTPCITS::MatchTPCITS() = default;

//______________________________________________
MatchTPCITS::~MatchTPCITS() = default;

//______________________________________________
void MatchTPCITS::run(const o2::globaltracking::RecoContainer& inp,
                      pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks,
                      pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs,
                      pmr::vector<int>& ABTrackletClusterIDs,
                      pmr::vector<o2::MCCompLabel>& matchLabels,
                      pmr::vector<o2::MCCompLabel>& ABTrackletLabels,
                      pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib)
{
  ///< perform matching for provided input
  if (!mInitDone) {
    LOG(fatal) << "init() was not done yet";
  }
  clear();
  mRecoCont = &inp;
  mStartIR = inp.startIR;
  updateTimeDependentParams();

  mTimer[SWTot].Start(false);

  while (1) {
    if (!prepareITSData() || !prepareTPCData() || !prepareFITData()) {
      break;
    }
    if (mVDriftCalibOn) { // in the beginning of the output vector we send the full and reference VDrift used for this TF
      calib.emplace_back(mTPCVDrift, mTPCDrift.refVDrift, mTPCDrift.refTP);
      calib.emplace_back(mTPCDriftTimeOffset, mTPCDrift.refTimeOffset, -999.);
    }

    mTimer[SWDoMatching].Start(false);
    size_t nMatchesControl = 0;
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads) reduction(+ : nMatchesControl)
#endif
    for (int sec = 0; sec < o2::constants::math::NSectors; sec++) {
      nMatchesControl += doMatching(sec);
    }
    mNMatchesControl = nMatchesControl;
    mTimer[SWDoMatching].Stop();
#ifdef _ALLOW_DEBUG_TREES_
    if (mDBGOut && isDebugFlag(MatchTreeAll | MatchTreeAccOnly)) {
      for (int sec = 0; sec < o2::constants::math::NSectors; sec++) {
        for (const auto& inf : mMatchCheckInfoSec[sec]) {
          fillTPCITSmatchTree(inf.itsID, inf.tpcID, inf.rejFlag, inf.chi2, inf.tCorr);
        }
      }
    }
#endif

    selectBestMatches();
    if constexpr (false) { // enabling this creates very verbose output
      mTimer[SWTot].Stop();
      printCandidates();
      mTimer[SWTot].Start(false);
    }

    bool fullMatchRefitDone = false;
    if (mUseFT0 && mParams->runAfterBurner) {
      fullMatchRefitDone = runAfterBurner(matchedTracks, matchLabels, ABTrackletLabels, ABTrackletClusterIDs, ABTrackletRefs, calib);
    }
    if (!fullMatchRefitDone) {
      refitWinners(matchedTracks, matchLabels, calib); // it afterburner is active, full matches refit will be done by it
    }
    if (mParams->verbosity > 0) {
      reportSizes(matchedTracks, ABTrackletRefs, ABTrackletClusterIDs, matchLabels, ABTrackletLabels, calib);
    }
#ifdef _ALLOW_DEBUG_TREES_
    if (mDBGOut && isDebugFlag(WinnerMatchesTree)) {
      dumpWinnerMatches();
    }
#endif
    break;
  }
  mTimer[SWTot].Stop();

  if (mParams->verbosity > 0) {
    reportTiming();
  }
  mTFCount++;
}

//______________________________________________
void MatchTPCITS::reportTiming()
{
  for (int i = 0; i < NStopWatches; i++) {
    LOGF(info, "Timing for %15s: Cpu: %.3e Real: %.3e s in %d slots of TF#%d", TimerName[i], mTimer[i].CpuTime(), mTimer[i].RealTime(), mTimer[i].Counter() - 1, mTFCount);
  }
}

//______________________________________________
void MatchTPCITS::end()
{
#ifdef _ALLOW_DEBUG_TREES_
  mDBGOut.reset();
#endif
}

//______________________________________________
void MatchTPCITS::clear()
{
  ///< clear results of previous TF reconstruction
  for (auto& recs : mMatchRecordsSec) {
    recs.clear();
  }
  mMatchRecords.clear();
  mMatchRecordsAll.clear();
  mTPCRefits.clear();
  mTPCRefitFirst.clear();
#ifdef _ALLOW_DEBUG_TREES_
  for (auto& inf : mMatchCheckInfoSec) {
    inf.clear();
  }
#endif
  mWinnerChi2Refit.clear();
  mITSWork.clear();
  mTPCWork.clear();
  mInteractions.clear();
  mITSROFTimes.clear();
  mITSTrackROFContMapping.clear();
  for (int lr = 0; lr < NITSLayers; lr++) {
    mITSClustersArray[lr].clear();
    mITSClusterSizes[lr].clear();
  }
  mABSeeds.clear();
  mABSeedBases.clear();
  mABCandKeys.clear();
  mABWinners.clear();
  mTPCABIndexCache.clear();
  for (auto& thr : mABThreads) {
    thr.cands.clear();
  }
  for (auto& clStatus : mABClusterStatus) {
    clStatus.clear();
  }
  for (auto& abClus : mABLayerClusters) {
    abClus.clear();
  }
  mNMatchesControl = 0;

  for (int sec = o2::constants::math::NSectors; sec--;) {
    mITSSectIndexCache[sec].clear();
    mITSTimeStart[sec].clear();
    mTPCSectIndexCache[sec].clear();
    mTPCTimeStart[sec].clear();
  }

  if (mMCTruthON) {
    mTPCLblWork.clear();
    mITSLblWork.clear();
  }
}

//______________________________________________
void MatchTPCITS::setTPCVDrift(const o2::tpc::VDriftCorrFact& v)
{
  mTPCDrift = v;
  mTPCVDrift = v.getVDrift();
  mTPCDriftTimeOffset = v.getTimeOffset();
}

//______________________________________________
void MatchTPCITS::setTPCCorrMaps(const o2::gpu::TPCFastTransformPOD* maph, float lumi)
{
  mTPCCorrMaps = maph;
  mLumiCTP = lumi;
}

//______________________________________________
void MatchTPCITS::init()
{
  ///< perform initizalizations, precalculate what is needed
  if (mInitDone) {
    LOG(error) << "Initialization was already done";
    return;
  }
  for (int i = NStopWatches; i--;) {
    mTimer[i].Stop();
    mTimer[i].Reset();
  }
  mParams = &Params::Instance();
  YMaxAtXMatchingRef = mParams->XMatchingRef * 0.17632698; ///< max Y in the sector at reference X
  mParams->printKeyValues();
  mFT0Params = &o2::ft0::InteractionTag::Instance();
  setUseMatCorrFlag(mParams->matCorr);
  auto* prop = o2::base::Propagator::Instance();
  if (!prop->getMatLUT() && mParams->matCorr == o2::base::Propagator::MatCorrType::USEMatCorrLUT) {
    LOG(warning) << "Requested material LUT is not loaded, switching to TGeo usage";
    setUseMatCorrFlag(o2::base::Propagator::MatCorrType::USEMatCorrTGeo);
  }

  // make sure T2GRot matrices are loaded into ITS geometry helper
  o2::its::GeometryTGeo::Instance()->fillMatrixCache(o2::math_utils::bit2Mask(o2::math_utils::TransformType::T2GRot) | o2::math_utils::bit2Mask(o2::math_utils::TransformType::T2L));

  mSectEdgeMargin = mParams->crudeAbsDiffCut[o2::track::kY] / std::sqrt(Cos70I2);

#ifdef _ALLOW_DEBUG_TREES_
  // debug streamer
  if (mDBGFlags) {
    mDBGOut = std::make_unique<o2::utils::TreeStreamRedirector>(mDebugTreeFileName.data(), "recreate");
  }
#endif

  if (mParams->runAfterBurner) {            // only used in AfterBurner
    mRGHelper.init(mParams->lowestLayerAB); // prepare helper for TPC track / ITS clusters matching
  }
  {
    const auto* geomITS = o2::its::GeometryTGeo::Instance();
    for (int lr = 0; lr < NITSLayers; lr++) {
      mABChipsBounds[lr] = geomITS->getFirstChipIndex(lr);
    }
    mABChipsBounds[NITSLayers] = geomITS->getLastChipIndex(NITSLayers - 1) + 1;
  }

  clear();

  mInitDone = true;

  if (fair::Logger::Logging(fair::Severity::info)) {
    print();
  }
}

//______________________________________________
void MatchTPCITS::updateTimeDependentParams()
{
  ///< update parameters depending on time (once per TF or beginning of run)
  mBz = o2::base::Propagator::Instance()->getNominalBz();
  mFieldON = std::abs(mBz) > 0.01;

  auto& initOnceDone = mInitOnceDone;
  if (!initOnceDone) {
    initOnceDone = true;
    if (mParams->runAfterBurner) {
      // margin for matching interaction candidate times to per-layer ITS ROFs in the AfterBurner: must stay
      // below half of the shortest AB layer ROF length to guarantee at most 2 compatible ROFs per layer
      float margin = std::max(0.f, mParams->abROFMarginMUS), marginMax = mITSROFrameLengthMUS[mParams->lowestLayerAB];
      for (int lr = mParams->lowestLayerAB + 1; lr < NITSLayers; lr++) {
        if (mITSROFrameLengthMUS[lr] < marginMax) {
          marginMax = mITSROFrameLengthMUS[lr];
        }
      }
      marginMax *= 0.45f;
      if (margin > marginMax) {
        if (mABROFMarginMUS != marginMax) {
          LOGP(warn, "abROFMarginMUS={} exceeds 45% of the shortest AfterBurner layer ROF length, clamping to {}", margin, marginMax);
        }
        margin = marginMax;
      }
      mABROFMarginMUS = margin;
    }
    auto& elParam = o2::tpc::ParameterElectronics::Instance();
    auto& detParam = o2::tpc::ParameterDetector::Instance();
    mTPCTBinMUS = elParam.ZbinWidth;
    mTPCTBinNS = mTPCTBinMUS * 1e3;
    mTPCZMax = detParam.TPClength;
    mTPCTBinMUSInv = 1. / mTPCTBinMUS;
    assert(mITSROFrameLengthMUS[mITSClockLayer] > 0.0f);

    o2::math_utils::Point3D<float> p0(90., 1., 1), p1(90., 100., 100.);
    auto matbd = o2::base::Propagator::Instance()->getMatBudget(mParams->matCorr, p0, p1);
    mTPCmeanX0Inv = matbd.meanX2X0 / matbd.length;
  }
  mTPCBin2Z = mTPCTBinMUS * mTPCVDrift;
  mZ2TPCBin = 1. / mTPCBin2Z;
  mTPCVDriftInv = 1. / mTPCVDrift;
  mNTPCBinsFullDrift = mTPCZMax * mZ2TPCBin;
  mTPCTimeEdgeTSafeMargin = z2TPCBin(mParams->safeMarginTPCTimeEdge);
  mTPCExtConstrainedNSigmaInv = 1.f / mParams->tpcExtConstrainedNSigma;

  mMinTPCTrackPtInv = (mFieldON && mParams->minTPCTrackR > 0) ? 1. / std::abs(mParams->minTPCTrackR * mBz * o2::constants::math::B2C) : 999.;
  mMinITSTrackPtInv = (mFieldON && mParams->minITSTrackR > 0) ? 1. / std::abs(mParams->minITSTrackR * mBz * o2::constants::math::B2C) : 999.;

  const auto& trackTune = TrackTuneParams::Instance();
  float scale = mLumiCTP;
  if (scale < 0.f) {
    LOGP(warning, "Negative scale factor for TPC covariance correction, setting it to zero");
    scale = 0.f;
  }
  mCovDiagInner = trackTune.getCovInnerTotal(scale);
  mCovDiagOuter = trackTune.getCovOuterTotal(scale);
}

//______________________________________________
void MatchTPCITS::mergeSectorMatchRecords()
{
  ///< merge the per-sector candidates (each sorted in quality) into mMatchRecordsAll, sorted in quality:
  ///< concatenate them and merge the neighbouring blocks pairwise, the merges of every level in parallel
  size_t nTot = 0;
  for (const auto& recs : mMatchRecordsSec) {
    nTot += recs.size();
  }
  mMatchRecordsAll.clear();
  mMatchRecordsAll.reserve(nTot);
  std::vector<size_t> bounds{0};
  for (auto& recs : mMatchRecordsSec) {
    if (recs.empty()) {
      continue;
    }
    mMatchRecordsAll.insert(mMatchRecordsAll.end(), recs.begin(), recs.end());
    bounds.push_back(mMatchRecordsAll.size());
    recs.clear(); // keep the capacity for the next TF
  }
  while (bounds.size() > 2) {
    int nPairs = (bounds.size() - 1) / 2;
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
    for (int ip = 0; ip < nPairs; ip++) {
      auto beg = mMatchRecordsAll.begin();
      std::inplace_merge(beg + bounds[2 * ip], beg + bounds[2 * ip + 1], beg + bounds[2 * ip + 2]);
    }
    std::vector<size_t> nextBounds{0};
    for (size_t i = 2; i < bounds.size(); i += 2) {
      nextBounds.push_back(bounds[i]);
    }
    if ((bounds.size() - 1) % 2) {
      nextBounds.push_back(bounds.back());
    }
    bounds.swap(nextBounds);
  }
}

//______________________________________________
int MatchTPCITS::findTPCRefit(int tpcWID, float t, float maxDZ) const
{
  ///< find the refit of the TPC track for the time within maxDZ (in terms of the drift) from t: the closest valid one, or,
  ///< if none, the closest pending one (booked but not yet attempted). The failed refits are ignored, so that they do not
  ///< prevent the refit for a nearby time.
  if (tpcWID >= (int)mTPCRefitFirst.size()) {
    return MinusOne;
  }
  const auto& tTPC = mTPCWork[tpcWID];
  int best = MinusOne;
  bool bestValid = false;
  float bestDZ = maxDZ;
  for (int ir = mTPCRefitFirst[tpcWID]; ir > MinusOne; ir = mTPCRefits[ir].next) {
    const auto& refit = mTPCRefits[ir];
    if (refit.done && !refit.valid) {
      continue;
    }
    float dz = std::abs(tTPC.getSignedDT(t - refit.tRef) * mTPCVDrift);
    if (dz > maxDZ) {
      continue;
    }
    if ((refit.valid && !bestValid) || (refit.valid == bestValid && (best == MinusOne || dz < bestDZ))) {
      best = ir;
      bestValid = refit.valid;
      bestDZ = dz;
    }
  }
  return best;
}

//______________________________________________
void MatchTPCITS::selectBestMatches()
{
  ///< Select the winner ITS-TPC matches among the candidates built by doMatching.
  ///<
  ///< Greedy selection: the candidates are scanned in quality order (MatchRecord::operator<: with FT0 interaction candidate
  ///< first, then lower chi2). A candidate is accepted unless its TPC track, its ITS track or the clone of the latter in the
  ///< neighbouring sector is already used by an accepted one. Since the order is strict, the accepted candidate is the
  ///< mutually best one for its TPC and ITS tracks among the not yet used candidates.
  ///<
  ///< Refits: the chi2 of a "provisional" candidate is calculated wrt the TPC track only shifted in Z to the pair time, while
  ///< the cluster corrections depend on this time, so the TPC track must be refitted with it (see doMatching, getPairTime).
  ///< The selection with such chi2 may be wrong, therefore it is iterated:
  ///<  1) greedy pass with the current chi2; collect the provisional candidates whose order matters for this pass result:
  ///<     the provisional winners and the provisional competitors (candidates sharing the TPC or ITS track or its clone
  ///<     with the winner) whose other track is still free at the moment the winner is accepted;
  ///<  2) if there are none, all winners were selected wrt refitted (or not needing the refit) chi2: done;
  ///<  3) refit the TPC tracks of the collected candidates with their pair times (the refits are cached in mTPCRefits and
  ///<     shared by the candidates of the same TPC track whose times differ by less than minDZForTPCRefit in terms of drift),
  ///<     recalculate their chi2 wrt refitted tracks (those failing the refit or the cuts are dropped), reinsert them to the
  ///<     quality order and repeat from 1).
  ///< Every iteration refits at least the candidates collected in it, which become final, so the procedure converges;
  ///< it is anyway stopped after maxTPCRefitIterations, in which case the remaining provisional winners are refitted
  ///< in refitTrackTPCITS.
  ///< Only the winners and their direct competitors are refitted, rather than all candidates.
  mTimer[SWSelectBest].Start(false);
  mNMatches = 0;
  mNCalibPrelim = 0;
  mMatchRecords.clear();
  mergeSectorMatchRecords();
  auto& recs = mMatchRecordsAll;
  int nRecs = recs.size(), nTPC = mTPCWork.size(), nITS = mITSWork.size();
  // Index of the candidates of every track, to find the competitors of a winner. Compressed (CSR) format: the candidates
  // (record IDs, i.e. entries in mMatchRecordsAll) of TPC track t are tpcCand[tpcRef[t] ... tpcRef[t+1]-1], same for ITS.
  // The records never move in mMatchRecordsAll (only the "order" array is re-sorted), so the index is built once.
  std::vector<int> tpcRef(nTPC + 1, 0), itsRef(nITS + 1, 0), tpcCand(nRecs), itsCand(nRecs);
  for (const auto& rec : recs) {
    tpcRef[rec.tpcID + 1]++;
    itsRef[rec.itsID + 1]++;
  }
  for (int i = 0; i < nTPC; i++) {
    tpcRef[i + 1] += tpcRef[i];
  }
  for (int i = 0; i < nITS; i++) {
    itsRef[i + 1] += itsRef[i];
  }
  { // fill the IDs using the running copies of the offsets
    std::vector<int> tpcFill(tpcRef.begin(), tpcRef.end() - 1), itsFill(itsRef.begin(), itsRef.end() - 1);
    for (int id = 0; id < nRecs; id++) {
      tpcCand[tpcFill[recs[id].tpcID]++] = id;
      itsCand[itsFill[recs[id].itsID]++] = id;
    }
  }
  // order: IDs of the not dropped candidates in quality order (initially the identity, since mMatchRecordsAll is sorted)
  // winTPC/winITS: per track, the ID of the candidate accepting it in the current pass, MinusOne if free
  // winners: IDs of the accepted candidates of the current pass, in the acceptance (i.e. quality) order
  // toRefit: IDs of the candidates to refit collected in the current pass (flagged in inRefit), toRefitEntry: their refits
  std::vector<int> order(nRecs), winTPC(nTPC), winITS(nITS), winners, toRefit, toRefitEntry;
  std::iota(order.begin(), order.end(), 0);
  std::vector<uint8_t> inRefit(nRecs, 0);
  mTPCRefitFirst.assign(nTPC, MinusOne);
  auto recLess = [&recs](int a, int b) { return recs[a] < recs[b]; };

  // Greedy pass over the current order: fills winners and collects in toRefit the provisional candidates whose chi2 matters
  auto greedyPass = [&]() {
    std::fill(winTPC.begin(), winTPC.end(), MinusOne);
    std::fill(winITS.begin(), winITS.end(), MinusOne);
    winners.clear();
    toRefit.clear();
    auto addToRefit = [&](int id) {
      if (!inRefit[id]) {
        inRefit[id] = 1;
        toRefit.push_back(id);
      }
    };
    // The competitor cid (sharing a track with the just accepted winner winID) could have won instead of it if its chi2
    // was better, provided its other track is not used yet: if provisional, its chi2 must be validated by the refit.
    // A competitor whose other track is already used could not win anyway, its chi2 does not matter.
    auto checkCompetitor = [&](int cid, int winID) {
      const auto &c = recs[cid], &win = recs[winID];
      if (cid == winID || !c.provisional || inRefit[cid]) {
        return;
      }
      if (c.tpcID == win.tpcID) { // competitor via TPC track: is its ITS track free?
        int cs = mITSWork[c.itsID].getCloneShift();
        if (winITS[c.itsID] > MinusOne || (cs && winITS[c.itsID + cs] > MinusOne)) {
          return;
        }
      } else if (winTPC[c.tpcID] > MinusOne) { // competitor via ITS track (or its clone): is its TPC track free?
        return;
      }
      addToRefit(cid);
    };
    for (int id : order) {
      const auto& rec = recs[id];
      if (winTPC[rec.tpcID] > MinusOne || winITS[rec.itsID] > MinusOne) { // one of the tracks is already matched
        continue;
      }
      int cloneShift = mITSWork[rec.itsID].getCloneShift();
      if (cloneShift && winITS[rec.itsID + cloneShift] > MinusOne) { // clone of ITS track is already matched
        continue;
      }
      // accept the candidate; if its chi2 is provisional, it and its free provisional competitors must be refitted
      winTPC[rec.tpcID] = winITS[rec.itsID] = id;
      winners.push_back(id);
      if (rec.provisional) {
        addToRefit(id);
      }
      // the competitors are checked also for non-provisional winner: a provisional competitor might be better after refit
      for (int i = tpcRef[rec.tpcID]; i < tpcRef[rec.tpcID + 1]; i++) {
        checkCompetitor(tpcCand[i], id);
      }
      for (int i = itsRef[rec.itsID]; i < itsRef[rec.itsID + 1]; i++) {
        checkCompetitor(itsCand[i], id);
      }
      if (cloneShift) {
        int itsClone = rec.itsID + cloneShift;
        for (int i = itsRef[itsClone]; i < itsRef[itsClone + 1]; i++) {
          checkCompetitor(itsCand[i], id);
        }
      }
    }
  };

  int nIter = 0, nRescored = 0, nDropped = 0, nFailedRefits = 0;
  while (true) {
    greedyPass();
    // done if all decisions were taken with final chi2; the last pass defines the winners also when the cap is reached
    if (toRefit.empty() || nIter >= mParams->maxTPCRefitIterations) {
      break;
    }
    nIter++;
    // Assign the refits to the candidates, creating new ones for the times not covered by the existing refits of the TPC
    // track. Processing them in (TPC track, time) order makes the sharing of the refits by close times deterministic.
    std::sort(toRefit.begin(), toRefit.end(), [&recs](int a, int b) {
      const auto &ra = recs[a], &rb = recs[b];
      return ra.tpcID != rb.tpcID ? ra.tpcID < rb.tpcID : (ra.tRef != rb.tRef ? ra.tRef < rb.tRef : a < b);
    });
    int firstNewRefit = mTPCRefits.size();
    toRefitEntry.resize(toRefit.size());
    for (size_t i = 0; i < toRefit.size(); i++) {
      const auto& rec = recs[toRefit[i]];
      int ir = findTPCRefit(rec.tpcID, rec.tRef, mParams->minDZForTPCRefit);
      if (ir == MinusOne) {
        ir = mTPCRefits.size();
        mTPCRefits.emplace_back(TPCRefit{{}, rec.tRef, rec.tpcID, mTPCRefitFirst[rec.tpcID], false});
        mTPCRefitFirst[rec.tpcID] = ir;
      }
      toRefitEntry[i] = ir;
    }
    int nNewRefits = mTPCRefits.size(), nRefit = toRefit.size(), nFailed = 0, nDrop = 0;
    // refit the newly booked TPC tracks inward with imposed time, bringing them to the frame and X of their mTPCWork entry
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads) reduction(+ : nFailed)
#endif
    for (int ir = firstNewRefit; ir < nNewRefits; ir++) {
      auto& refit = mTPCRefits[ir];
      refit.valid = refitTPCSeedInward(refit.trc, mTPCWork[refit.tpcWID], refit.tRef);
      refit.done = true;
      if (!refit.valid) {
        nFailed++;
      }
    }
    // Recalculate the chi2 wrt refitted TPC track (shifted in Z for the residual difference between the candidate time and
    // the one of the shared refit). The candidate becomes final: refitted, or dropped if its refit failed or the cuts are not passed.
    // If the failed refit was booked for another (close) time, the candidate stays provisional and gets its own refit in the next iteration.
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads) reduction(+ : nDrop)
#endif
    for (int i = 0; i < nRefit; i++) {
      auto& rec = recs[toRefit[i]];
      const auto& refit = mTPCRefits[toRefitEntry[i]];
      if (!refit.valid) {
        if (refit.tRef != rec.tRef) { // the failed refit was booked for another time: retry in the next iteration with own time
          continue;
        }
        rec.provisional = false;
        rec.dropped = true;
        nDrop++;
        continue;
      }
      rec.provisional = false;
      auto tTPC = mTPCWork[rec.tpcID];
      auto userField = tTPC.getUserField();
      ((o2::track::TrackParCov&)tTPC) = refit.trc;
      tTPC.setZ(refit.trc.getZ() + tTPC.getSignedDT(rec.tRef - refit.tRef) * mTPCVDrift);
      tTPC.setUserField(userField);
      float chi2 = -1.f;
      if (compareTPCITSTracks(mITSWork[rec.itsID], tTPC, chi2) != Accept) {
        rec.dropped = true;
        nDrop++;
        continue;
      }
      rec.chi2 = chi2;
      rec.refitted = true;
      rec.refitID = toRefitEntry[i];
    }
    nFailedRefits += nFailed;
    nDropped += nDrop;
    nRescored += nRefit;
    // The rescored candidates are taken out of the order (the rest stays sorted), sorted with the new chi2 and merged back;
    // the dropped ones are discarded for good (but stay in mMatchRecordsAll and in the competitors index, as non-provisional).
    order.erase(std::remove_if(order.begin(), order.end(), [&inRefit](int id) { return inRefit[id] != 0; }), order.end());
    toRefit.erase(std::remove_if(toRefit.begin(), toRefit.end(), [&recs](int id) { return recs[id].dropped; }), toRefit.end());
    std::sort(toRefit.begin(), toRefit.end(), recLess);
    size_t nKept = order.size();
    order.insert(order.end(), toRefit.begin(), toRefit.end());
    std::inplace_merge(order.begin(), order.begin() + nKept, order.end(), recLess);
    std::fill(inRefit.begin(), inRefit.end(), 0);
  }
  if (!toRefit.empty()) {
    LOGP(warn, "Winners selection stopped after {} iterations with {} candidates still to be refitted", nIter, toRefit.size());
  }
  // register the winners of the last pass
  for (int id : winners) {
    const auto& rec = recs[id];
    auto& tTPC = mTPCWork[rec.tpcID];
    auto& tITS = mITSWork[rec.itsID];
    tTPC.matchID = tITS.matchID = mMatchRecords.size();
    mMatchRecords.push_back(rec);
    tTPC.gid.setBit(0); // Flag full match
    mNMatches++;
    if (mVDriftCalibOn && (!mFieldON || std::abs(tTPC.getQ2Pt()) < mParams->maxVDriftTrackQ2Pt)) {
      mNCalibPrelim++;
    }
  }
  mTimer[SWSelectBest].Stop();
  LOGP(info, "Validated {} matches out of {} for {} TPC and {} ITS tracks", mNMatches, mNMatchesControl, mTPCWork.size(), mITSWork.size());
  LOGP(info, "Selection iterations: {}, TPC refits: {} (failed: {}) for {} rescored candidates, {} dropped", nIter, mTPCRefits.size(), nFailedRefits, nRescored, nDropped);
}

//______________________________________________
int MatchTPCITS::addTPCSeed(const o2::track::TrackParCov& _tr, float t0, float terr, GTrackID srcGID, int tpcID)
{
  // account single TPC seed, can be from standalone TPC track or constrained track from match to TRD and/or TOF
  const float SQRT12DInv = 2. / sqrt(12.);
  if (_tr.getX() > o2::constants::geom::XTPCInnerRef + 0.1 || std::abs(_tr.getQ2Pt()) > mMinTPCTrackPtInv) {
    return -99;
  }
  const auto& tpcOrig = mTPCTracksArray[tpcID];
  // discard tracks w/o certain number of total or innermost pads (last cluster is innermost one)
  if (tpcOrig.getNClusterReferences() < mParams->minTPCClusters) {
    return -89;
  }
  uint8_t clSect = 0, clRow = 0;
  uint32_t clIdx = 0;
  tpcOrig.getClusterReference(mTPCTrackClusIdx, tpcOrig.getNClusterReferences() - 1, clSect, clRow, clIdx);
  if (clRow > mParams->askMinTPCRow[clSect]) {
    return -9;
  }
  const auto& clus = mTPCClusterIdxStruct->clusters[clSect][clRow][clIdx];
  uint8_t padFromEdge = uint8_t(clus.getPad());
  if (padFromEdge > TPCGeometry.NPads(clRow) / 2) {
    padFromEdge = TPCGeometry.NPads(clRow) - 1 - padFromEdge;
  }

  // create working copy of track param
  bool extConstrained = srcGID.getSource() != GTrackID::TPC;
  if (extConstrained) {
    terr *= mParams->tpcExtConstrainedNSigma;
  } else {
    terr += tpcTimeBin2MUS(tpcOrig.hasBothSidesClusters() ? mParams->safeMarginTPCITSTimeBin : mTPCTimeEdgeTSafeMargin);
  }
  auto& trc = mTPCWork.emplace_back(
    TrackLocTPC{_tr, {t0 - terr, t0 + terr}, extConstrained ? t0 : tpcTimeBin2MUS(tpcOrig.getTime0()),
                // for A/C constrained tracks the terr is half-interval, for externally constrained tracks it is sigma*Nsigma
                terr * (extConstrained ? mTPCExtConstrainedNSigmaInv : SQRT12DInv),
                tpcID,
                srcGID,
                MinusOne,
                clRow,
                padFromEdge,
                (extConstrained || tpcOrig.hasBothSidesClusters()) ? TrackLocTPC::Constrained : (tpcOrig.hasASideClustersOnly() ? TrackLocTPC::ASide : TrackLocTPC::CSide)});
  // propagate to matching Xref
  const auto& trackTune = TrackTuneParams::Instance();
  // only TPC standalone need to be corrected on the input, provided they were not corrected at the source level,
  // other inputs are corrected in respective upstream matching processes
  if (srcGID.getSource() == GTrackID::TPC && !trackTune.sourceLevelTPC) {
    if (trackTune.useTPCInnerCorr) {
      trc.updateParams(trackTune.tpcParInner);
    }
    if (trackTune.tpcCovInnerType != TrackTuneParams::AddCovType::Disable) {
      trc.updateCov(mCovDiagInner, trackTune.tpcCovInnerType == TrackTuneParams::AddCovType::WithCorrelations);
    }
  }
  if (!propagateToRefX(trc)) {
    mTPCWork.pop_back(); // discard track whose propagation to XMatchingRef failed
    return -1;
  }
  if (mMCTruthON) {
    mTPCLblWork.emplace_back(mTPCTrkLabels[tpcID]);
  }
  // cache work track index
  mTPCSectIndexCache[o2::math_utils::angle2Sector(trc.getAlpha())].push_back(mTPCWork.size() - 1);
  return 0;
}

//______________________________________________
bool MatchTPCITS::prepareTPCData()
{
  ///< load TPC data and prepare for matching
  mTimer[SWPrepTPC].Start(false);
  const auto& inp = *mRecoCont;

  mTPCTracksArray = inp.getTPCTracks();
  mTPCTrackClusIdx = inp.getTPCTracksClusterRefs();
  mTPCClusterIdxStruct = &inp.inputsTPCclusters->clusterIndex;
  mTPCRefitterShMap = inp.clusterShMapTPC;
  mTPCRefitterOccMap = inp.occupancyMapTPC;

  if (mMCTruthON) {
    mTPCTrkLabels = inp.getTPCTracksMCLabels();
  }

  int ntr = mTPCTracksArray.size(), ntrW = 0.7 * ntr;
  mTPCWork.reserve(ntrW);
  if (mMCTruthON) {
    mTPCLblWork.reserve(ntrW);
  }
  for (int sec = o2::constants::math::NSectors; sec--;) {
    mTPCSectIndexCache[sec].reserve(100 + 1.2 * ntrW / o2::constants::math::NSectors);
  }

  mTPCRefitter = std::make_unique<o2::gpu::GPUO2InterfaceRefit>(mTPCClusterIdxStruct, mTPCCorrMaps, mBz, mTPCTrackClusIdx.data(), 0, mTPCRefitterShMap.data(), mTPCRefitterOccMap.data(), mTPCRefitterOccMap.size(), nullptr, o2::base::Propagator::Instance());
  mNTPCOccBinLength = mTPCRefitter->getParam()->rec.tpc.occupancyMapTimeBins;
  mTBinClOcc.clear();
  if (mNTPCOccBinLength > 1 && mTPCRefitterOccMap.size()) {
    mNTPCOccBinLengthInv = 1. / mNTPCOccBinLength;
    int nTPCBins = mNHBPerTF * o2::constants::lhc::LHCMaxBunches / 8, ninteg = 0;
    int nTPCOccBins = nTPCBins * mNTPCOccBinLengthInv, sumBins = std::max(1, int(o2::constants::lhc::LHCMaxBunches / 8 * mNTPCOccBinLengthInv));
    mTBinClOcc.resize(nTPCOccBins);
    std::vector<float> mltHistTB(nTPCOccBins);
    float sm = 0., tb = 0.5 * mNTPCOccBinLength;
    for (int i = 0; i < nTPCOccBins; i++) {
      mltHistTB[i] = mTPCRefitter->getParam()->GetUnscaledMult(tb);
      tb += mNTPCOccBinLength;
    }
    for (int i = nTPCOccBins; i--;) {
      sm += mltHistTB[i];
      if (i + sumBins < nTPCOccBins) {
        sm -= mltHistTB[i + sumBins];
      }
      mTBinClOcc[i] = sm;
    }
  } else {
    mTBinClOcc.resize(1);
  }

  auto creator = [this](auto& trk, GTrackID gid, float time0, float terr) {
    if constexpr (isITSTrack<decltype(trk)>()) {
      // do nothing, ITS tracks will be processed in a direct loop over ROFs
    }
    if constexpr (!std::is_base_of_v<o2::track::TrackParCov, std::decay_t<decltype(trk)>>) {
      return true;
    } else if (std::abs(trk.getQ2Pt()) > mMinTPCTrackPtInv) {
      return true;
    }
    int resAdd = -100;
    int tpcIndex = -1;
    if constexpr (isTPCTrack<decltype(trk)>()) {
      // unconstrained TPC track, with t0 = TrackTPC.getTime0+0.5*(DeltaFwd-DeltaBwd) and terr = 0.5*(DeltaFwd+DeltaBwd) in TimeBins
      if (!this->mSkipTPCOnly && trk.getNClusters() > 0) {
        resAdd = this->addTPCSeed(trk, this->tpcTimeBin2MUS(time0), this->tpcTimeBin2MUS(terr), gid, (tpcIndex = gid.getIndex()));
      }
    }
    if constexpr (isTPCTOFTrack<decltype(trk)>()) {
      // TPC track constrained by TOF time, time and its error in \mus
      resAdd = this->addTPCSeed(trk, time0, terr, gid, (tpcIndex = this->mRecoCont->getTPCContributorGID(gid)));
    }
    if constexpr (isTRDTrack<decltype(trk)>()) {
      // TPC track constrained by TRD trigger time, time and its error in \mus
      resAdd = this->addTPCSeed(trk, time0, terr, gid, (tpcIndex = this->mRecoCont->getTPCContributorGID(gid)));
    }
#ifdef _ALLOW_DEBUG_TREES_
    if (resAdd > -10 && mDBGOut && isDebugFlag(TPCOrigTree)) {
      dumpTPCOrig(resAdd == 0, tpcIndex);
    }
#endif
    // note: TPCTRDTPF tracks are actually TRD track with extra TOF cluster
    return true;
  };
  mRecoCont->createTracksVariadic(creator);

  float maxTime = 0;
  int nITSROFs = mITSROFTimes.size();
  // sort tracks in each sector according to their timeMax
  for (int sec = o2::constants::math::NSectors; sec--;) {
    auto& indexCache = mTPCSectIndexCache[sec];
    if (mParams->verbosity > 0) {
      LOG(info) << "Sorting sector" << sec << " | " << indexCache.size() << " TPC tracks";
    }
    if (!indexCache.size()) {
      continue;
    }
    std::sort(indexCache.begin(), indexCache.end(), [this](int a, int b) {
      auto& trcA = mTPCWork[a];
      auto& trcB = mTPCWork[b];
      return (trcA.tBracket.getMax() - trcB.tBracket.getMax()) < 0.;
    });

    // build array of 1st entries with tmax corresponding to each ITS ROF,
    // TPC tracks below this entry cannot match to ITS tracks of this and higher ROFs

    float tmax = mTPCWork[indexCache.back()].tBracket.getMax();
    if (maxTime < tmax) {
      maxTime = tmax;
    }
    int nbins = 1 + time2ITSROFrameCont(tmax);
    auto& timeStart = mTPCTimeStart[sec];
    timeStart.resize(nbins, -1);
    int itsROF = 0;

    timeStart[0] = 0;
    for (int itr = 0; itr < (int)indexCache.size(); itr++) {
      auto& trc = mTPCWork[indexCache[itr]];
      while (itsROF < nITSROFs && !(trc.tBracket < mITSROFTimes[itsROF])) { // 1st ITS frame after max allowed time for this TPC track
        itsROF++;
      }
      int itsROFMatch = itsROF;
      if (itsROFMatch && timeStart[--itsROFMatch] == -1) { // register ITSrof preceding the one which exceeds the TPC track tmax
        timeStart[itsROFMatch] = itr;
      }
    }
    for (int i = 1; i < nbins; i++) {
      if (timeStart[i] == -1) { // fill gaps with preceding indices
        timeStart[i] = timeStart[i - 1];
      }
    }
  } // loop over tracks of single sector

  // FIXME We probably don't need this
  /*
  // create mapping from TPC time to ITS ROFs
  if (mITSROFTimes.back() < maxTime) {
    maxTime = mITSROFTimes.back().getMax();
  }
  int nb = int(maxTime) + 1;
  mITSROFofTPCBin.resize(nb, -1);
  int itsROF = 0;
  for (int ib = 0; ib < nb; ib++) {
    while (itsROF < nITSROFs && ib < mITSROFTimes[itsROF].getMin()) {
      itsROF++;
    }
    mITSROFofTPCBin[ib] = itsROF;
  }
*/
  mInteractionMUSLUT.clear();
  mInteractionMUSLUT.resize(maxTime + 3 * o2::constants::lhc::LHCOrbitMUS, -1);
  mTimer[SWPrepTPC].Stop();
  return mTPCWork.size() > 0;
}

//_____________________________________________________
bool MatchTPCITS::prepareITSData()
{
  static size_t errCount = 0;
  constexpr size_t MaxErrors2Report = 10;
  // Do preparatory work for matching
  mTimer[SWPrepITS].Start(false);
  const auto& inp = *mRecoCont;

  // ITS clusters
  int nClLr = inp.getITSPerLayer() ? NITSLayers : 1;
  mNITSClusters = 0;
  for (int lr = 0; lr < nClLr; lr++) {
    mITSClusterROFRec[lr] = inp.getITSClustersROFRecords(lr);
    const auto clusITS = inp.getITSClusters(lr);
    mNITSClusters += clusITS.size();
    const auto patterns = inp.getITSClustersPatterns(lr);
    auto pattIt = patterns.begin();
    mITSClustersArray[lr].reserve(clusITS.size());
#ifdef ENABLE_UPGRADES
    bool withITS3 = o2::GlobalParams::Instance().withITS3;
    if (withITS3) {
      o2::its3::ioutils::convertCompactClusters(clusITS, pattIt, mITSClustersArray[lr], mIT3Dict);
    } else {
      o2::its::ioutils::convertCompactClusters(clusITS, pattIt, mITSClustersArray[lr], mITSDict);
    }
#else
    o2::its::ioutils::convertCompactClusters(clusITS, pattIt, mITSClustersArray[lr], mITSDict);
#endif
    // ITS clusters sizes
    mITSClusterSizes[lr].reserve(clusITS.size());
    auto pattIt2 = patterns.begin();
    for (auto& clus : clusITS) {
      auto pattID = clus.getPatternID();
      unsigned int npix;
#ifdef ENABLE_UPGRADES
      auto ib = o2::its3::constants::detID::isDetITS3(clus.getChipID());
      if ((pattID == o2::itsmft::CompCluster::InvalidPatternID) || ((withITS3) ? mIT3Dict->isGroup(pattID, ib) : mITSDict->isGroup(pattID))) { // braces guarantee evaluation order
#else
      if (pattID == o2::itsmft::CompCluster::InvalidPatternID || mITSDict->isGroup(pattID)) {
#endif
        o2::itsmft::ClusterPattern patt;
        patt.acquirePattern(pattIt2);
        npix = patt.getNPixels();
      } else {
#ifdef ENABLE_UPGRADES
        if (withITS3) {
          npix = mIT3Dict->getNpixels(pattID, ib);
        } else {
          npix = mITSDict->getNpixels(pattID);
        }
#else
        npix = mITSDict->getNpixels(pattID);
#endif
      }
      mITSClusterSizes[lr].push_back(std::clamp(npix, 0u, 255u));
    }
    if (mMCTruthON) {
      mITSClsLabels[lr] = inp.getITSClustersMCLabels(lr);
    }
  }
  if (!mNITSClusters) {
    LOGP(warn, "No ITS clusters");
    return false;
  }
  // time brackets of the cluster ROFs: the clock-layer ones relate interaction candidates to ITS ROFs,
  // the AfterBurner layers ones select the clusters compatible with the candidate time
  for (int lr = 0; lr < NITSLayers; lr++) {
    auto& abClus = mABLayerClusters[lr];
    abClus.clear();
    if (lr != mITSClockLayer && !(mParams->runAfterBurner && lr >= mParams->lowestLayerAB)) {
      continue;
    }
    const auto& rofs = mITSClusterROFRec[inp.getITSPerLayer() ? lr : 0];
    abClus.rofTimes.reserve(rofs.size());
    for (const auto& rofRec : rofs) {
      abClus.rofTimes.push_back(getITSROFTimeBracket(rofRec.getBCData().differenceInBC(mStartIR), lr));
    }
  }

  // the AfterBurner uses only layers from mParams->lowestLayerAB, with single ITS clusters input all of them are in the slot 0
  if (inp.getITSPerLayer()) {
    for (int lr = mParams->lowestLayerAB; lr < NITSLayers; lr++) {
      mABClusterStatus[lr].resize(mITSClustersArray[lr].size(), MinusOne);
    }
  } else {
    mABClusterStatus[0].resize(mITSClustersArray[0].size(), MinusOne);
  }

  // ITS tracks
  mITSTracksArray = inp.getITSTracks();
  mITSTrackClusIdx = inp.getITSTracksClusterRefs();
  mITSTrackROFRec = inp.getITSTracksROFRecords();
  if (mMCTruthON) {
    mITSTrkLabels = inp.getITSTracksMCLabels();
  }
  int nROFs = mITSTrackROFRec.size();
  mITSWork.reserve(mITSTracksArray.size());

  for (int sec = o2::constants::math::NSectors; sec--;) {
    mITSTimeStart[sec].resize(nROFs, -1); // start of ITS work tracks in every sector
  }
  long nHBF = o2::base::GRPGeomHelper::getNHBFPerTF();
  long maxBCs = nHBF * long(o2::constants::lhc::LHCMaxBunches);
  o2::track::TrackLTIntegral trackLTInt;
  trackLTInt.setTimeNotNeeded();
  mITSMaxROFOverhangMUS = 0.f;
  const float trackTimeMarginBC = std::max(0.f, mParams->itsTimeStampMarginBC);

  for (int irof = 0; irof < nROFs; irof++) {
    const auto& rofRec = mITSTrackROFRec[irof];
    long nBC = rofRec.getBCData().differenceInBC(mStartIR);
    if (nBC > maxBCs || nBC < 0) {
      if (++errCount < MaxErrors2Report) {
        LOGP(alarm, "ITS ROF#{} start {} is not compatible with TF 1st orbit {} or TF length of {} HBFs",
             irof, rofRec.getBCData().asString(), mStartIR.asString(), nHBF);
      }
      break;
    }
    auto tBracket = getITSROFTimeBracket(nBC, mITSClockLayer);
    float tMin = tBracket.getMin(), tMax = tBracket.getMax();
    size_t irofCont = nBC / mITSROFrameLengthInBC[mITSClockLayer];
    if (mITSTrackROFContMapping.size() <= irofCont) { // there might be gaps in the non-empty rofs, this will map continuous ROFs index to non empty ones
      mITSTrackROFContMapping.resize((1 + irofCont / 128) * 128, 0);
    }
    mITSTrackROFContMapping[irofCont] = irof;

    mITSROFTimes.emplace_back(tMin, tMax); // nominal ITS ROF min/max time, to be extended to the envelope of the per-track time brackets

    for (int sec = o2::constants::math::NSectors; sec--;) {      // start of sector's tracks for this ROF
      mITSTimeStart[sec][irof] = mITSSectIndexCache[sec].size(); // The sorting does not affect this
    }

    int trlim = rofRec.getFirstEntry() + rofRec.getNEntries();
    for (int it = rofRec.getFirstEntry(); it < trlim; it++) {
      const auto& trcOrig = mITSTracksArray[it];
      if (mParams->runAfterBurner) {
        flagUsedITSClusters(trcOrig);
      }
      if (trcOrig.getParamOut().getX() < 1.) {
        continue; // backward refit failed
      }
      if (std::abs(trcOrig.getQ2Pt()) > mMinITSTrackPtInv) {
        continue;
      }
      // per-track time bracket from the tracker time stamp (bias-corrected BC since the TF start),
      // widened by the itsTimeStampMarginBC safety margin; the nominal ROF bracket is used as a
      // fallback when the time stamp is invalid (legacy input)
      float tMinTrc = tMin, tMaxTrc = tMax;
      const auto& tstamp = trcOrig.getTimeStamp();
      if (tstamp.getTimeStampError() > 0.f) {
        // the tracker guarantees the raw lower edge of the time stamp to be within the assigned clock-layer ROF
        assert(tstamp.getTimeStamp() - tstamp.getTimeStampError() >= nBC + mITSTimeBiasInBC[mITSClockLayer] - 0.5f);
        float errBC = tstamp.getTimeStampError() + trackTimeMarginBC;
        tMinTrc = (tstamp.getTimeStamp() - errBC) * o2::constants::lhc::LHCBunchSpacingMUS;
        tMaxTrc = (tstamp.getTimeStamp() + errBC) * o2::constants::lhc::LHCBunchSpacingMUS;
        auto& rofEnv = mITSROFTimes.back(); // extend the ROF envelope used by the TPC-side entry cache
        if (tMinTrc < rofEnv.getMin()) {
          rofEnv.setMin(tMinTrc);
        }
        if (tMaxTrc > rofEnv.getMax()) {
          rofEnv.setMax(tMaxTrc);
          if (tMaxTrc - tMax > mITSMaxROFOverhangMUS) {
            mITSMaxROFOverhangMUS = tMaxTrc - tMax; // max excess of the track brackets over their ROF end
          }
        }
      }
      int nWorkTracks = mITSWork.size();
      // working copy of outer track param
      auto& trc = mITSWork.emplace_back(TrackLocITS{trcOrig.getParamOut(), {tMinTrc, tMaxTrc}, it, irof, MinusOne});
      if (!trc.rotate(o2::math_utils::angle2Alpha(trc.getPhiPos()))) {
        mITSWork.pop_back(); // discard failed track
        continue;
      }
      // make sure the track is at the ref. radius
      trackLTInt.clearFast();
      if (!propagateToRefX(trc, &trackLTInt)) {
        mITSWork.pop_back(); // discard failed track
        continue;            // add to cache only those ITS tracks which reached ref.X and have reasonable snp
      }
      trc.xrho = trackLTInt.getXRho(); // we collect seen x*rho and distance to the reference X for further PID correcrions
      trc.dL = trackLTInt.getL();

      if (mMCTruthON) {
        mITSLblWork.emplace_back(mITSTrkLabels[it]);
      }
      trc.setUserField(0);
      // cache work track index
      int sector = o2::math_utils::angle2Sector(trc.getAlpha());
      mITSSectIndexCache[sector].push_back(nWorkTracks);

      // If the ITS track is very close to the sector edge, it may match also to a TPC track in the neighb. sector.
      // For a track with Yr and Phir at Xr the distance^2 between the poisition of this track in the neighb. sector
      // when propagated to Xr (in this neighbouring sector) and the edge will be (neglecting the curvature)
      // [(Xr*tg(10)-Yr)/(tgPhir+tg70)]^2  / cos(70)^2  // for the next sector
      // [(Xr*tg(10)+Yr)/(tgPhir-tg70)]^2  / cos(70)^2  // for the prev sector
      // Distances to the sector edges in neighbourings sectors (at Xref in their proper frames)
      float trcY = trc.getY(), tgp = trc.getSnp();
      tgp /= std::sqrt((1.f - tgp) * (1.f + tgp)); // tan of track direction XY

      float dyUpDn[2] = {std::abs((YMaxAtXMatchingRef - trcY) / (tgp + Tan70)), std::abs((YMaxAtXMatchingRef + trcY) / (tgp - Tan70))}; // sector up, down edge distances
      // we do the cloning for closest edge only
      int sel = dyUpDn[0] < dyUpDn[1] ? 0 : 1;
      if (dyUpDn[sel] < mSectEdgeMargin) { // need to check this track for matching in sector up or down
        int sectNeib = sel == 0 ? (sector < (o2::constants::math::NSectors - 1) ? sector + 1 : 0) : (sector > 1 ? sector - 1 : o2::constants::math::NSectors - 1);
        addLastTrackCloneForNeighbourSector(sectNeib, &trackLTInt);
      }
    }
  }

  { // fill the gaps;
    int nr = mITSTrackROFContMapping.size();
    for (int i = 1; i < nr; i++) {
      if (mITSTrackROFContMapping[i] < mITSTrackROFContMapping[i - 1]) {
        mITSTrackROFContMapping[i] = mITSTrackROFContMapping[i - 1];
      }
    }
  }

  // Sort tracks in each sector according to their bracket min time (tgl serves only as a deterministic tie-break).
  // Since the raw lower edge of every track time stamp is guaranteed to be within its clock-layer ROF and the
  // safety margin shifts all tracks alike, the sorting cannot mix tracks of different ROFs, hence the
  // mITSTimeStart entries assigned at the filling stage above remain valid.
  for (int sec = o2::constants::math::NSectors; sec--;) {
    auto& indexCache = mITSSectIndexCache[sec];
    if (mParams->verbosity > 0) {
      LOG(info) << "Sorting sector" << sec << " | " << indexCache.size() << " ITS tracks";
    }
    if (!indexCache.size()) {
      continue;
    }
    std::sort(indexCache.begin(), indexCache.end(), [this](int a, int b) {
      auto& trackA = mITSWork[a];
      auto& trackB = mITSWork[b];
      if (trackA.tBracket.getMin() < trackB.tBracket.getMin()) {
        return true;
      } else if (trackA.tBracket.getMin() > trackB.tBracket.getMin()) {
        return false;
      }
      return trackA.getTgl() < trackB.getTgl();
    });
  } // loop over tracks of single sector
  mTimer[SWPrepITS].Stop();

  return mNITSClusters > 0;
}

//_____________________________________________________
bool MatchTPCITS::prepareFITData()
{
  // If available, read FIT Info
  if (mUseFT0) {
    mFITInfo = mRecoCont->getFT0RecPoints();
    prepareInteractionTimes();
  }
  return true;
}

//_____________________________________________________
int MatchTPCITS::doMatching(int sec)
{
  ///< run matching for currently cached ITS data for given TPC sector, storing at most maxMatchCandidates best
  ///< candidates per TPC track in the mMatchRecordsSec[sec], sorted in quality in the end.
  ///< Return the number of accepted candidates (before the truncation per TPC track).
  ///< Must not modify any data shared between sectors, since the sectors may be processed in parallel.
  auto& cacheITS = mITSSectIndexCache[sec]; // array of cached ITS track indices for this sector
  auto& cacheTPC = mTPCSectIndexCache[sec]; // array of cached ITS track indices for this sector
  auto& timeStartTPC = mTPCTimeStart[sec];  // array of 1st TPC track with timeMax in ITS ROFrame
  auto& timeStartITS = mITSTimeStart[sec];
  int nTracksTPC = cacheTPC.size(), nTracksITS = cacheITS.size();
  if (!nTracksTPC || !nTracksITS) {
    if (mParams->verbosity > 0) {
      LOG(info) << "Matchng sector " << sec << " : N tracks TPC:" << nTracksTPC << " ITS:" << nTracksITS << " in sector " << sec;
    }
    return 0;
  }

  /// full drift time + safety margin
  float maxTDriftSafe = tpcTimeBin2MUS(mNTPCBinsFullDrift + mParams->safeMarginTPCITSTimeBin + mTPCTimeEdgeTSafeMargin);
  float vdErrT = tpcTimeBin2MUS(mZ2TPCBin * mParams->maxVDriftUncertainty);

  // get min ROFrame of ITS tracks currently in cache
  auto minROFITS = mITSWork[cacheITS.front()].roFrame;

  if (minROFITS >= int(timeStartTPC.size())) {
    LOG(info) << "ITS min ROFrame " << minROFITS << " exceeds all cached TPC track ROF eqiuvalent " << cacheTPC.size() - 1;
    return 0;
  }

  int nCheckTPCControl = 0, nCheckITSControl = 0, nMatchesControl = 0; // temporary
  int idxMinTPC = timeStartTPC[minROFITS];                             // index of 1st cached TPC track within cached ITS ROFrames
  auto t2nbs = tpcTimeBin2MUS(mZ2TPCBin * mParams->tpcTimeICMatchingNSigma);
  bool checkInteractionCandidates = mUseFT0 && mParams->validateMatchByFIT != MatchTPCITSParams::Disable;
  auto& records = mMatchRecordsSec[sec];
  const int maxCand = std::max(1, mParams->maxMatchCandidates);
#ifdef _ALLOW_DEBUG_TREES_
  auto& checkInfo = mMatchCheckInfoSec[sec];
  bool fillCheckInfo = mDBGOut && isDebugFlag(MatchTreeAll | MatchTreeAccOnly), fillCheckInfoAll = isDebugFlag(MatchTreeAll);
#endif

  int itsROBin = 0;
  for (int itpc = idxMinTPC; itpc < nTracksTPC; itpc++) {
    auto& trefTPC = mTPCWork[cacheTPC[itpc]];
    // estimate ITS 1st ROframe bin this track may match to: TPC track are sorted according to their
    // timeMax, hence the timeMax - MaxmNTPCBinsFullDrift are non-decreasing
    auto tmn = trefTPC.tBracket.getMax() - maxTDriftSafe;
    // the lookup time is decreased by the max excess of the ITS track brackets over their ROF end,
    // since the mITSTimeStart binning is in ROF units while the brackets may extend beyond the ROF
    itsROBin = time2ITSROFrameCont(tmn - mITSMaxROFOverhangMUS);

    if (itsROBin >= int(timeStartITS.size())) { // time of TPC track exceeds the max time of ITS in the cache
      break;
    }
    int iits0 = timeStartITS[itsROBin];
    nCheckTPCControl++;
    int nCandTPC = 0;                     // number of candidates for this TPC track
    size_t firstCandTPC = records.size(); // its candidates are stored contiguously starting from this entry
    for (auto iits = iits0; iits < nTracksITS; iits++) {
      auto& trefITS = mITSWork[cacheITS[iits]];
      // compare if the ITS and TPC tracks may overlap in time
      LOG(debug) << "TPC bracket: " << trefTPC.tBracket.asString() << " ITS bracket: " << trefITS.tBracket.asString() << " TPCtgl: " << trefTPC.getTgl() << " ITStgl: " << trefITS.getTgl();
      if (trefTPC.tBracket < trefITS.tBracket) { // since TPC tracks are sorted in timeMax and ITS tracks are sorted in timeMin all following ITS tracks also will not match
        break;
      }
      if (trefTPC.tBracket > trefITS.tBracket) { // its bracket precedes TPC bracket
        continue;
      }

      // is corrected TPC track time compatible with ITS ROF expressed
      auto deltaT = (trefITS.getZ() - trefTPC.getZ()) * mTPCVDriftInv;                                                    // drift time difference corresponding to Z differences
      auto timeCorr = trefTPC.getCorrectedTime(deltaT);                                                                   // TPC time required to match to Z of ITS track
      auto timeCorrErr = std::sqrt(trefITS.getSigmaZ2() + trefTPC.getSigmaZ2()) * t2nbs + mParams->safeMarginTimeCorrErr; // nsigma*error
      if (mVDriftCalibOn) {
        timeCorrErr += vdErrT * (250. - abs(trefITS.getZ())); // account for the extra error from TPC VDrift uncertainty
      }
      o2::math_utils::Bracketf_t trange(timeCorr - timeCorrErr, timeCorr + timeCorrErr);
      LOG(debug) << "TPC range: " << trange.asString() << " ITS bracket: " << trefITS.tBracket.asString() << " DZ: " << (trefITS.getZ() - trefTPC.getZ()) << " DT: " << timeCorr;
      // check if the assigned time is strictly within the ITS bracket
      auto cmpITSBracket = trefITS.tBracket.isOutside(timeCorr);
      if (cmpITSBracket) { // no, check if brackets are overlapping at all
        if (trefITS.tBracket.isOutside(trange)) {
          continue;
        }
        if (mParams->ITSTimeOutliersPolicy == MatchTPCITSParams::TimeOutliersPolicy::Adjust) {
          if (cmpITSBracket == o2::math_utils::Bracketf_t::Below) {
            timeCorr = trefITS.tBracket.getMin();
            trange.setMin(timeCorr);
          } else {
            timeCorr = trefITS.tBracket.getMax();
            trange.setMax(timeCorr);
          }
        } else if (mParams->ITSTimeOutliersPolicy == MatchTPCITSParams::TimeOutliersPolicy::Reject) {
          continue;
        }
      }

      nCheckITSControl++;
      float chi2 = -1;
      int rejFlag = compareTPCITSTracks(trefITS, trefTPC, chi2);

#ifdef _ALLOW_DEBUG_TREES_
      if (fillCheckInfo && (rejFlag == Accept || fillCheckInfoAll)) {
        checkInfo.emplace_back(MatchCheckInfo{cacheTPC[itpc], cacheITS[iits], rejFlag, chi2, timeCorr});
      }
#endif
      if (rejFlag != Accept) {
        continue;
      }
      int matchedIC = MinusOne;
      if (!isCosmics()) {
        // validate by bunch filling scheme
        if (mUseBCFilling) {
          auto irBracket = tBracket2IRBracket(trange);
          if (irBracket.isInvalid()) {
            continue;
          }
        }
        if (checkInteractionCandidates && mInteractions.size()) {
          // check if corrected TPC track time is compatible with any of interaction times
          int tmus = trange.getMin();
          if (tmus < 0) {
            tmus = 0;
          }
          auto entStart = tmus < int(mInteractionMUSLUT.size()) ? mInteractionMUSLUT[tmus] : (mInteractionMUSLUT.size() ? mInteractionMUSLUT.back() : 0);
          for (int ent = entStart; ent < (int)mInteractions.size(); ent++) {
            auto cmp = mInteractions[ent].tBracket.isOutside(trange);
            if (cmp == o2::math_utils::Bracketf_t::Above) { // trange is above this interaction candidate, the following ones may match
              continue;
            }
            if (cmp == o2::math_utils::Bracketf_t::Inside) {
              matchedIC = ent;
            }
            break; // we loop till 1st matching IC or the one above the trange (since IC are ordered, all others will be above too)
          }
        }
        if (mParams->validateMatchByFIT == MatchTPCITSParams::Require && matchedIC == MinusOne) {
          continue;
        }
      }
      float tPair = 0.f, tPairErr = 0.f;
      if (!getPairTime(trefITS, trefTPC, tPair, tPairErr)) { // the pair would be rejected in the refit
        continue;
      }
      records.emplace_back(chi2, cacheTPC[itpc], cacheITS[iits], matchedIC, tPair, needsTPCRefit(trefTPC, tPair, mParams->minDZForTPCRefit)); // register matching candidate
      nCandTPC++;
      nMatchesControl++;
    }
    if (nCandTPC > maxCand) { // keep only maxCand best candidates of this TPC track
      auto firstIt = records.begin() + firstCandTPC;
      std::nth_element(firstIt, firstIt + maxCand, records.end());
      records.resize(firstCandTPC + maxCand);
    }
  }
  std::sort(records.begin(), records.end());
  if (mParams->verbosity > 0) {
    LOG(info) << "Match sector " << sec << " N tracks TPC:" << nTracksTPC << " ITS:" << nTracksITS
              << " N TPC tracks checked: " << nCheckTPCControl << " (starting from " << idxMinTPC
              << "), checks: " << nCheckITSControl << ", matches:" << nMatchesControl << ", kept:" << records.size();
  }
  return nMatchesControl;
}

//______________________________________________
int MatchTPCITS::compareTPCITSTracks(const TrackLocITS& tITS, const TrackLocTPC& tTPC, float& chi2) const
{
  ///< compare pair of ITS and TPC tracks
  chi2 = -1.f;
  int rejFlag = Accept;
  float diff; // make rough check differences and their nsigmas

  // start with check on Tgl, since rjection on it will allow to profit from sorting
  diff = tITS.getParam(o2::track::kTgl) - tTPC.getParam(o2::track::kTgl);
  if ((rejFlag = roughCheckDif(diff, mParams->crudeAbsDiffCut[o2::track::kTgl], RejectOnTgl))) {
    return rejFlag;
  }
  auto err2Tgl = tITS.getDiagError2(o2::track::kTgl) + tTPC.getDiagError2(o2::track::kTgl);
  if (mVDriftCalibOn) {
    auto addErr = tITS.getParam(o2::track::kTgl) * mParams->maxVDriftUncertainty;
    err2Tgl += addErr * addErr; // account for VDrift uncertainty
  }
  diff *= diff / err2Tgl;
  if ((rejFlag = roughCheckDif(diff, mParams->crudeNSigma2Cut[o2::track::kTgl], RejectOnTgl + NSigmaShift))) {
    return rejFlag;
  }
  // do we need to account for different PID hypotheses used for ITS and TPC tracks propagation to ref. X?
  bool testOtherPID = false;
  float itsParam[5] = {tITS.getY(), tITS.getZ(), tITS.getSnp(), tITS.getTgl(), tITS.getQ2Pt()};
  if (tTPC.getPID() > tITS.getPID() && tITS.dL > 0.f && tTPC.getP2() / tTPC.getPID().getMass2() < mParams->minBetaGammaForPIDDiff) {
    o2::track::TrackPar tPID(mITSTracksArray[tITS.sourceID].getParamOut()); // clone original ITS track at highest update point
    tPID.setPID(tTPC.getPID(), true);
    if (!tPID.correctForELoss(tITS.xrho)) {
      return RejectoOnPIDCorr;
    }
    float dCurv = (tPID.getQ2Pt() - tITS.getQ2Pt()) * mBz * o2::constants::math::B2C, dLEff = tITS.dL * mParams->ITSStepEffFraction, dCurvL = dCurv * dLEff;
    itsParam[o2::track::kQ2Pt] = tPID.getQ2Pt();
    itsParam[o2::track::kSnp] += dCurvL;
    if (std::abs(itsParam[o2::track::kSnp]) >= 1.) {
      itsParam[o2::track::kSnp] = std::copysign(0.99, itsParam[o2::track::kSnp]);
    }
    itsParam[o2::track::kY] += dCurvL * dLEff * 0.5;
    testOtherPID = true;
  }

  diff = itsParam[o2::track::kY] - tTPC.getParam(o2::track::kY);
  if ((rejFlag = roughCheckDif(diff, mParams->crudeAbsDiffCut[o2::track::kY], RejectOnY))) {
    return rejFlag;
  }
  diff *= diff / (tITS.getDiagError2(o2::track::kY) + tTPC.getDiagError2(o2::track::kY));
  if ((rejFlag = roughCheckDif(diff, mParams->crudeNSigma2Cut[o2::track::kY], RejectOnY + NSigmaShift))) {
    return rejFlag;
  }

  if (tTPC.constraint == TrackLocTPC::Constrained) { // in continuous only constrained tracks can be compared in Z
    diff = itsParam[o2::track::kZ] - tTPC.getParam(o2::track::kZ);
    if ((rejFlag = roughCheckDif(diff, mParams->crudeAbsDiffCut[o2::track::kZ], RejectOnZ))) {
      return rejFlag;
    }
    diff *= diff / (tITS.getDiagError2(o2::track::kZ) + tTPC.getDiagError2(o2::track::kZ));
    if ((rejFlag = roughCheckDif(diff, mParams->crudeNSigma2Cut[o2::track::kZ], RejectOnZ + NSigmaShift))) {
      return rejFlag;
    }
  }

  diff = itsParam[o2::track::kSnp] - tTPC.getParam(o2::track::kSnp);
  if ((rejFlag = roughCheckDif(diff, mParams->crudeAbsDiffCut[o2::track::kSnp], RejectOnSnp))) {
    return rejFlag;
  }
  diff *= diff / (tITS.getDiagError2(o2::track::kSnp) + tTPC.getDiagError2(o2::track::kSnp));
  if ((rejFlag = roughCheckDif(diff, mParams->crudeNSigma2Cut[o2::track::kSnp], RejectOnSnp + NSigmaShift))) {
    return rejFlag;
  }

  diff = itsParam[o2::track::kQ2Pt] - tTPC.getParam(o2::track::kQ2Pt);
  if ((rejFlag = roughCheckDif(diff, mParams->crudeAbsDiffCut[o2::track::kQ2Pt], RejectOnQ2Pt))) {
    return rejFlag;
  }
  diff *= diff / (tITS.getDiagError2(o2::track::kQ2Pt) + tTPC.getDiagError2(o2::track::kQ2Pt));
  if ((rejFlag = roughCheckDif(diff, mParams->crudeNSigma2Cut[o2::track::kQ2Pt], RejectOnQ2Pt + NSigmaShift))) {
    return rejFlag;
  }
  // calculate mutual chi2 excluding Z in continuous mode
  if (testOtherPID) { // temporarily substitute pion params by alternative ones
    auto tITSAlt = tITS;
    tITSAlt.setPID(tTPC.getPID());
    tITSAlt.setParam(itsParam[o2::track::kY], o2::track::kY);
    tITSAlt.setParam(itsParam[o2::track::kSnp], o2::track::kSnp);
    tITSAlt.setParam(itsParam[o2::track::kQ2Pt], o2::track::kQ2Pt);
    chi2 = getPredictedChi2NoZ(tITSAlt, tTPC);
  } else {
    chi2 = getPredictedChi2NoZ(tITS, tTPC);
  }
  if (chi2 > mParams->cutMatchingChi2 || chi2 < 0.) { // sometimes due to the numerical stability the chi2 is negative, reject it.
    return RejectOnChi2;
  }

  return Accept;
}

//______________________________________________
void MatchTPCITS::printCandidates() const
{
  ///< print all matching candidates (in the quality order before the refits), flagging the winners
  printf("\n\n%d matching candidates\n", int(mMatchRecordsAll.size()));
  for (const auto& rec : mMatchRecordsAll) {
    const auto& tTPC = mTPCWork[rec.tpcID];
    const auto& tITS = mITSWork[rec.itsID];
    bool win = tTPC.matchID > MinusOne && mMatchRecords[tTPC.matchID].itsID == rec.itsID;
    printf("  %c TPC %6d(src:%6d) ITS %6d(src:%6d) Chi2: %.2f IC: %d tRef: %.3f %s\n", win ? '*' : ' ', rec.tpcID, tTPC.sourceID, rec.itsID, tITS.sourceID, rec.chi2, rec.matchedIC, rec.tRef,
           rec.dropped ? "dropped" : (rec.refitted ? "refitted" : (rec.provisional ? "provisional" : "")));
  }
}

//______________________________________________
float MatchTPCITS::getPredictedChi2NoZ(const o2::track::TrackParCov& trITS, const o2::track::TrackParCov& trTPC) const
{
  /// get chi2 between 2 tracks, neglecting Z parameter.
  /// 2 tracks must be defined at the same parameters X,alpha (check is currently commented)

  //  if (std::abs(trITS.getAlpha() - trTPC.getAlpha()) > FLT_EPSILON) {
  //    LOG(error) << "The reference Alpha of the tracks differ: "
  //        << trITS.getAlpha() << " : " << trTPC.getAlpha();
  //    return 2. * o2::track::HugeF;
  //  }
  //  if (std::abs(trITS.getX() - trTPC.getX()) > FLT_EPSILON) {
  //    LOG(error) << "The reference X of the tracks differ: "
  //        << trITS.getX() << " : " << trTPC.getX();
  //    return 2. * o2::track::HugeF;
  //  }
  MatrixDSym4 covMat;
  covMat(0, 0) = static_cast<double>(trITS.getSigmaY2()) + static_cast<double>(trTPC.getSigmaY2());
  covMat(1, 0) = static_cast<double>(trITS.getSigmaSnpY()) + static_cast<double>(trTPC.getSigmaSnpY());
  covMat(1, 1) = static_cast<double>(trITS.getSigmaSnp2()) + static_cast<double>(trTPC.getSigmaSnp2());
  covMat(2, 0) = static_cast<double>(trITS.getSigmaTglY()) + static_cast<double>(trTPC.getSigmaTglY());
  covMat(2, 1) = static_cast<double>(trITS.getSigmaTglSnp()) + static_cast<double>(trTPC.getSigmaTglSnp());
  covMat(2, 2) = static_cast<double>(trITS.getSigmaTgl2()) + static_cast<double>(trTPC.getSigmaTgl2());
  if (mVDriftCalibOn) {
    auto addErr = trITS.getParam(o2::track::kTgl) * mParams->maxVDriftUncertainty;
    covMat(2, 2) += addErr * addErr;
  }
  covMat(3, 0) = static_cast<double>(trITS.getSigma1PtY()) + static_cast<double>(trTPC.getSigma1PtY());
  covMat(3, 1) = static_cast<double>(trITS.getSigma1PtSnp()) + static_cast<double>(trTPC.getSigma1PtSnp());
  covMat(3, 2) = static_cast<double>(trITS.getSigma1PtTgl()) + static_cast<double>(trTPC.getSigma1PtTgl());
  covMat(3, 3) = static_cast<double>(trITS.getSigma1Pt2()) + static_cast<double>(trTPC.getSigma1Pt2());
  if (!covMat.Invert()) {
    LOG(error) << "Cov.matrix inversion failed: " << covMat;
    return 2. * o2::track::HugeF;
  }
  double chi2diag = 0., chi2ndiag = 0.,
         diff[o2::track::kNParams - 1] = {trITS.getParam(o2::track::kY) - trTPC.getParam(o2::track::kY),
                                          trITS.getParam(o2::track::kSnp) - trTPC.getParam(o2::track::kSnp),
                                          trITS.getParam(o2::track::kTgl) - trTPC.getParam(o2::track::kTgl),
                                          trITS.getParam(o2::track::kQ2Pt) - trTPC.getParam(o2::track::kQ2Pt)};
  for (int i = o2::track::kNParams - 1; i--;) {
    chi2diag += diff[i] * diff[i] * covMat(i, i);
    for (int j = i; j--;) {
      chi2ndiag += diff[i] * diff[j] * covMat(i, j);
    }
  }
  return chi2diag + 2. * chi2ndiag;
}

//______________________________________________
void MatchTPCITS::addLastTrackCloneForNeighbourSector(int sector, o2::track::TrackLTIntegral* trackLTInt)
{
  // add clone of the src ITS track cache, propagate it to ref.X in requested sector
  // and register its index in the sector cache. Used for ITS tracks which are so close
  // to their setctor edge that their matching should be checked also in the neighbouring sector
  mITSWork.push_back(mITSWork.back()); // clone the last track defined in given sector
  auto& trc = mITSWork.back();
  if (trc.rotate(o2::math_utils::sector2Angle(sector)) &&
      o2::base::Propagator::Instance()->PropagateToXBxByBz(trc, mParams->XMatchingRef, MaxSnp, 2., mUseMatCorrFlag, trackLTInt)) {
    // TODO: use faster prop here, no 3d field, materials
    mITSSectIndexCache[sector].push_back(mITSWork.size() - 1); // register track CLONE
    // flag clone
    mITSWork.back().setCloneBefore();
    if (trackLTInt) {
      mITSWork.back().xrho = trackLTInt->getXRho(); // we collect seen x*rho and distance to the reference X for further PID correcrions
      mITSWork.back().dL = trackLTInt->getL();
    }
    mITSWork[mITSWork.size() - 2].setCloneAfter();
    if (mMCTruthON) {
      mITSLblWork.emplace_back(mITSTrkLabels[trc.sourceID]);
    }
  } else {
    mITSWork.pop_back(); // rotation / propagation failed
  }
}

//______________________________________________
bool MatchTPCITS::propagateToRefX(o2::track::TrackParCov& trc, o2::track::TrackLTIntegral* lti)
{
  // propagate track to matching reference X, making sure its assigned alpha
  // is consistent with TPC sector
  constexpr float TgHalfSector = 0.17632698f;
  bool refReached = false;
  refReached = mParams->XMatchingRef < 10.; // RS: tmp, to cover XMatchingRef~0
  int trialsLeft = 2;
  while (o2::base::Propagator::Instance()->PropagateToXBxByBz(trc, mParams->XMatchingRef, MaxSnp, 2., mUseMatCorrFlag, lti)) {
    if (refReached) {
      break;
    }
    // make sure the track is indeed within the sector defined by alpha
    if (fabs(trc.getY()) < mParams->XMatchingRef * TgHalfSector) {
      refReached = true;
      break; // ok, within
    }
    if (!trialsLeft--) {
      break;
    }
    auto alphaNew = o2::math_utils::angle2Alpha(trc.getPhiPos());
    if (!trc.rotate(alphaNew) != 0) {
      break; // failed (RS: check effect on matching tracks to neighbouring sector)
    }
  }
  return refReached && std::abs(trc.getSnp()) < MaxSnp;
}

//______________________________________________
void MatchTPCITS::print() const
{
  ///< print all settings
  printf("\n******************** TPC-ITS matching component ********************\n");
  if (!mInitDone) {
    printf("init is not done yet\n");
    return;
  }

  printf("MC truth: %s\n", mMCTruthON ? "on" : "off");
  printf("Matching reference X: %.3f\n", mParams->XMatchingRef);
  printf("Account Z dimension: %s\n", mCompareTracksDZ ? "on" : "off");
  printf("Cut on matching chi2: %.3f\n", mParams->cutMatchingChi2);
  printf("Max number ITS candidates per TPC track: %d\n", mParams->maxMatchCandidates);
  printf("Crude cut on track params: ");
  for (int i = 0; i < o2::track::kNParams; i++) {
    printf(" %.3e", mParams->crudeAbsDiffCut[i]);
  }
  printf("\n");

  printf("NSigma^2 cut on track params: ");
  for (int i = 0; i < o2::track::kNParams; i++) {
    printf(" %6.2f", mParams->crudeNSigma2Cut[i]);
  }
  printf("\n");

  printf("TPC Z->time(bins) bracketing safety margin: %6.2f\n", mParams->safeMarginTPCTimeEdge);

#ifdef _ALLOW_DEBUG_TREES_

  printf("Output debug tree (%s) file: %s\n", mDBGFlags ? "on" : "off", mDebugTreeFileName.data());
  if (getDebugFlags()) {
    printf("Debug stream flags:\n");
    if (isDebugFlag(MatchTreeAll | MatchTreeAccOnly)) {
      printf("* matching canditate pairs: %s\n", isDebugFlag(MatchTreeAccOnly) ? "accepted" : "all");
    }
    if (isDebugFlag(WinnerMatchesTree)) {
      printf("* winner matches\n");
    }
  }
#endif

  printf("**********************************************************************\n");
}

//______________________________________________
void MatchTPCITS::refitWinners(pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<o2::MCCompLabel>& matchLabels, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib)
{
  ///< refit winning tracks
  mTimer[SWRefit].Start(false);
  matchedTracks.reserve(mNMatches + mABWinners.size());
  matchedTracks.resize(mNMatches);
  if (mMCTruthON) {
    matchLabels.reserve(mNMatches + mABWinners.size());
    matchLabels.resize(mNMatches);
  }
  if (mVDriftCalibOn) {
    calib.reserve(mNCalibPrelim * 1.2 + 1);
  }
  mNWinnerTPCRefitsLocal = 0;
  mNWinnerTPCRefitsFailed = 0;
  std::vector<int> tpcToFit;
  tpcToFit.reserve(mNMatches);
  for (int iTPC = 0; iTPC < (int)mTPCWork.size(); iTPC++) {
    const auto& tTPC = mTPCWork[iTPC];
    if (!isDisabledTPC(tTPC) && tTPC.gid.testBit(0)) {
      tpcToFit.push_back(iTPC);
    }
  }
  LOG(debug) << "Refitting winner matches";
  mWinnerChi2Refit.resize(mITSWork.size(), -1.f);
  int nToFit = (int)tpcToFit.size();
  unsigned int nFailedRefit{0};

#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads) \
  reduction(+ : nFailedRefit)
#endif
  for (int ifit = 0; ifit < nToFit; ifit++) {
    int iTPC = tpcToFit[ifit], iITS;
    const auto& tTPC = mTPCWork[iTPC];
    if (refitTrackTPCITS(ifit, iTPC, iITS, matchedTracks, matchLabels, calib)) {
      mWinnerChi2Refit[iITS] = matchedTracks.back().getChi2Refit();
    } else {
      ++nFailedRefit;
    }
  }
  LOGP(info, "Failed {} TPC-ITS refits out of {}", nFailedRefit, nToFit);
  if (mNWinnerTPCRefitsLocal) {
    LOGP(info, "{} winners had TPC track refitted in the final refit, {} of them failed", mNWinnerTPCRefitsLocal.load(), mNWinnerTPCRefitsFailed.load());
  }

  // suppress tracks failed on refit and fill calib/debug data (if needed)
  int last = nToFit;
  mNMatches = 0;
  for (int ifit = 0; ifit < nToFit; ifit++) {
    int itpc = tpcToFit[ifit];
    if (!matchedTracks[ifit].isValid()) { // move the last good track from the back to the slot to delete
      while (--last > ifit && !matchedTracks[last].isValid()) {
      } // find the highest valid track
      if (last > ifit) {
        matchedTracks[ifit] = matchedTracks[last];
        matchedTracks[last].invalidate();
        itpc = tpcToFit[last];
        if (mMCTruthON) {
          matchLabels[ifit] = matchLabels[last];
        }
      } else {
        break;
      }
    }
    if (mDBGOut || mVDriftCalibOn) {
      fillCalibDebug(ifit, itpc, matchedTracks[ifit], calib);
    }
    mNMatches++;
  }
  // adjust sizes
  matchedTracks.resize(mNMatches);
  if (mMCTruthON) {
    matchLabels.resize(mNMatches);
  }
  mTimer[SWRefit].Stop();
}

//______________________________________________
void MatchTPCITS::fillCalibDebug(int ifit, int iTPC, const o2::dataformats::TrackTPCITS& match, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib)
{
  const auto& tTPC = mTPCWork[iTPC];
  int iITS = mMatchRecords[tTPC.matchID].itsID;
  const auto& tITS = mITSWork[iITS];
  float minDiffFT0 = -999., timeC = 0.f;
  std::vector<float> dtimes;
  bool fillVDCalib = mVDriftCalibOn && (!mFieldON || std::abs(match.getQ2Pt()) < mParams->maxVDriftTrackQ2Pt);
  if (fillVDCalib || mDBGOut) {
    timeC = match.getTimeMUS().getTimeStamp(); // find closest FIT record
    float minDiffA = mParams->maxVDritTimeOffset;
    if (mInteractions.size()) {
      int timeC0 = timeC - minDiffA;
      if (timeC0 < 0) {
        timeC0 = 0;
      }
      auto entStart = timeC0 < int(mInteractionMUSLUT.size()) ? mInteractionMUSLUT[timeC0] : (mInteractionMUSLUT.size() ? mInteractionMUSLUT.back() : 0);
      for (int ent = entStart; ent < (int)mInteractions.size(); ent++) {
        float diff = mInteractions[ent].tBracket.mean() - timeC;
        if (diff > minDiffA) {
          break; // all following will be the same
        }
        if (diff < -minDiffA) {
          continue;
        }
        dtimes.push_back(diff);
        minDiffFT0 = diff;
        minDiffA = std::abs(minDiffFT0);
      }
    }
  }
  if (fillVDCalib) {
    calib.emplace_back(tITS.getTgl(), tTPC.getTgl(), minDiffFT0);
  }
#ifdef _ALLOW_DEBUG_TREES_
  if (mDBGOut) {
    o2::track::TrackPar itsRefPIDCorr(tITS);   // version ad hoc corrected for TPC PID being different from the pion, as it is done in the matching
    o2::track::TrackParCov itsRefAltPID(tITS); // version with full propagation to account for TPC PID being different from the pion
    itsRefPIDCorr.setX(0);
    if (tTPC.getPID() > tITS.getPID() && tITS.dL > 0.f && tTPC.getP2() / tTPC.getPID().getMass2() < mParams->minBetaGammaForPIDDiff) {
      itsRefAltPID = mITSTracksArray[tITS.sourceID].getParamOut(); // clone original ITS track at highest update point
      itsRefPIDCorr.setPID(tTPC.getPID(), true);
      itsRefPIDCorr = itsRefAltPID;
      // fast correction
      if (!itsRefPIDCorr.correctForELoss(tITS.xrho)) {
        itsRefPIDCorr.setX(-10);
      } else {
        float q2ptPID = itsRefPIDCorr.getQ2Pt();
        float dCurv = (q2ptPID - tITS.getQ2Pt()) * mBz * o2::constants::math::B2C, dLEff = tITS.dL * mParams->ITSStepEffFraction, dCurvL = dCurv * dLEff;
        itsRefPIDCorr = tITS;
        itsRefPIDCorr.setPID(tTPC.getPID(), true);
        itsRefPIDCorr.setQ2Pt(q2ptPID);
        auto snp = tITS.getSnp() + dCurvL;
        if (std::abs(snp) >= 1.) {
          snp = std::copysign(0.99, snp);
        }
        itsRefPIDCorr.setSnp(snp);
        itsRefPIDCorr.setY(tITS.getY() + dCurvL * dLEff * 0.5);
      }
      // full propagation
      if (!itsRefAltPID.rotate(tTPC.getAlpha()) || !o2::base::Propagator::Instance()->PropagateToXBxByBz(itsRefAltPID, mParams->XMatchingRef, MaxSnp, 2., mUseMatCorrFlag)) {
        itsRefAltPID.setX(-10);
      }
    }
    int tb = mTPCTracksArray[tTPC.sourceID].getTime0() * mNTPCOccBinLengthInv;
    float mltTPC = tb < 0 ? mTBinClOcc[0] : (tb >= mTBinClOcc.size() ? mTBinClOcc.back() : mTBinClOcc[tb]);
    (*mDBGOut) << "refit"
               << "tpcOrig=" << mTPCTracksArray[tTPC.sourceID] << "itsOrig=" << mITSTracksArray[tITS.sourceID] << "itsRef=" << tITS << "tpcRef=" << tTPC << "matchRefit=" << match
               << "timeCorr=" << timeC << "dTimeFT0=" << minDiffFT0 << "dTimes=" << dtimes
               << "itsRefAltPID=" << itsRefAltPID << "itsRefPIDCorr=" << itsRefPIDCorr
               << "chi2Shift=" << mMatchRecords[tTPC.matchID].chi2Shift << "refitted=" << mMatchRecords[tTPC.matchID].refitted;
    if (mMCTruthON) {
      (*mDBGOut) << "refit"
                 << "itsLbl=" << mITSLblWork[iITS] << "tpcLbl=" << mTPCLblWork[iTPC];
    }
    (*mDBGOut) << "refit"
               << "multTPC=" << mltTPC
               << "multITSTr=" << mITSTrackROFRec[tITS.roFrame].getNEntries()
               << "multITSCl=" << mNITSClusters
               << "tf=" << mTFCount << "\n";
  }
#endif
}

//______________________________________________
bool MatchTPCITS::getPairTime(const TrackLocITS& tITS, const TrackLocTPC& tTPC, float& timeC, float& timeErr) const
{
  ///< time (\mus) and its error to assign to the matched pair of ITS and TPC tracks, false if the pair must be rejected
  float zSeed = mCompareTracksDZ ? tTPC.getZ() : tITS.getZ();                                                                              // in continuos mode the Z of TPC track is meaningless, the Z of the seed is the ITS one
  float deltaT = (zSeed - tTPC.getZ()) * mTPCVDriftInv;                                                                                    // time correction in \mus
  timeErr = tTPC.constraint == TrackLocTPC::Constrained ? tTPC.timeErr : std::sqrt(tITS.getSigmaZ2() + tTPC.getSigmaZ2()) * mTPCVDriftInv; // estimate the error on time
  float itsTimeRes = tITS.tBracket.delta() / std::sqrt(12.f);                                                                              // ITS time resolution from the track time-stamp bracket (uniform distribution)
  if (timeErr > itsTimeRes && tTPC.constraint != TrackLocTPC::Constrained) {
    timeErr = itsTimeRes; // chose smallest error
    deltaT = tTPC.constraint == TrackLocTPC::ASide ? tITS.tBracket.mean() - tTPC.time0 : tTPC.time0 - tITS.tBracket.mean();
  }
  timeErr += mParams->globalTimeExtraErrorMUS;
  timeC = tTPC.getCorrectedTime(deltaT); /// precise time estimate
  o2::math_utils::Bracketf_t::Relation relITS;
  if (mParams->ITSTimeOutliersPolicy != MatchTPCITSParams::TimeOutliersPolicy::Tolerate && (relITS = tITS.tBracket.isOutside(timeC))) { /// track time is outside of the nominal ITS time
    if (mParams->ITSTimeOutliersPolicy == MatchTPCITSParams::TimeOutliersPolicy::Adjust) {
      timeC = relITS == o2::math_utils::Bracketf_t::Below ? tITS.tBracket.getMin() : tITS.tBracket.getMax(); /// assign ITS boundary
    } else {                                                                                                 // == MatchTPCITSParams::TimeOutliersPolicy::Reject
      return false;
    }
  }
  if (timeC < 0) { // RS TODO similar check is needed for other edge of TF
    if (timeC + std::min(timeErr, mParams->tfEdgeTimeToleranceMUS) < 0) {
      return false;
    }
    timeC = 0.;
  }
  return true;
}

//______________________________________________
bool MatchTPCITS::refitTrackTPCITS(int slot, int iTPC, int& iITS, pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<o2::MCCompLabel>& matchLabels, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib)
{
  ///< refit in inward direction the pair of TPC and ITS tracks

  const float maxStep = 2.f; // max propagation step (TODO: tune)
  const auto& tTPC = mTPCWork[iTPC];
  const auto& tpcMatchRec = mMatchRecords[tTPC.matchID];
  iITS = tpcMatchRec.itsID;
  const auto& tITS = mITSWork[iITS];
  const auto& itsTrOrig = mITSTracksArray[tITS.sourceID];
  auto& trfit = matchedTracks[slot];
  float timeC = 0.f, timeErr = 0.f;
  if (!getPairTime(tITS, tTPC, timeC, timeErr)) {
    trfit.invalidate(); // destroy failed track
    return false;
  }
  ((o2::track::TrackParCov&)trfit) = (const o2::track::TrackParCov&)tTPC;
  if (needsTPCRefit(tTPC, timeC, mParams->minDZForTPCRefit)) { // use TPC track refitted with the pair time
    o2::track::TrackParCov trcRefit;
    float tRef = timeC;
    if (tpcMatchRec.refitted) { // the chi2 of the winner was calculated with this refit
      const auto& refit = mTPCRefits[tpcMatchRec.refitID];
      trcRefit = refit.trc;
      tRef = refit.tRef;
    } else { // not refitted in the selection (max iterations reached)
      mNWinnerTPCRefitsLocal++;
      if (!refitTPCSeedInward(trcRefit, tTPC, timeC)) {
        mNWinnerTPCRefitsFailed++;
        trfit.invalidate(); // destroy failed track
        return false;
      }
    }
    trcRefit.setZ(trcRefit.getZ() + tTPC.getSignedDT(timeC - tRef) * mTPCVDrift);
    trcRefit.setUserField(tTPC.getUserField());
    ((o2::track::TrackParCov&)trfit) = trcRefit;
  }
  trfit.getParamOut() = (const o2::track::TrackParCov&)tITS; // create a copy of TPC track at xRef
  trfit.getParamOut().setUserField(0);                       // reset eventual clones flag
  trfit.setPID(tTPC.getPID(), true);
  trfit.getParamOut().setPID(tTPC.getPID(), true);
  // in continuos mode the Z of TPC track is meaningless, unless it is CE crossing
  // track (currently absent, TODO)
  if (!mCompareTracksDZ) {
    trfit.setZ(tITS.getZ()); // fix the seed Z
  }

  // refit TPC track inward into the ITS
  int nclRefit = 0, ncl = itsTrOrig.getNumberOfClusters();
  float chi2 = 0.f;
  auto geom = o2::its::GeometryTGeo::Instance();
  auto propagator = o2::base::Propagator::Instance();
  int clEntry = itsTrOrig.getFirstClusterEntry();

  float addErr2 = 0;
  // extra error on tgl due to the assumed vdrift uncertainty
  if (mVDriftCalibOn) {
    addErr2 = tITS.getParam(o2::track::kTgl) * mParams->maxVDriftUncertainty;
    addErr2 *= addErr2;
    trfit.updateCov(addErr2, o2::track::kSigTgl2);
  }

  for (int icl = 0; icl < ncl; icl++) {
    const auto& clus = getITSCluster(mITSTrackClusIdx[clEntry++]);
    float alpha = geom->getSensorRefAlpha(clus.getSensorID()), x = clus.getX();
    if (!trfit.rotate(alpha) ||
        // note: here we also calculate the L,T integral (in the inward direction, but this is irrelevant)
        // note: we should eventually use TPC pid in the refit (TODO)
        // note: since we are at small R, we can use field BZ component at origin rather than 3D field
        !propagator->propagateToX(trfit, x, propagator->getNominalBz(),
                                  MaxSnp, maxStep, mUseMatCorrFlag, &trfit.getLTIntegralOut())) {
      break;
    }
    chi2 += trfit.getPredictedChi2(clus);
    if (!trfit.update(clus)) {
      break;
    }
    nclRefit++;
  }
  if (nclRefit != ncl) {
    LOGP(debug, "Refit in ITS failed after ncl={}, match between TPC track #{} and ITS track #{}", nclRefit, tTPC.sourceID, tITS.sourceID);
    LOGP(debug, "{:s}", trfit.asString());
    trfit.invalidate(); // destroy failed track
    return false;
  }

  // We need to update the LTOF integral by the distance to the "primary vertex"
  // We want to leave the track at the the position of its last update, so we do a fast propagation on the TrackPar copy of trfit,
  // and since for the LTOF calculation the material effects are irrelevant, we skip material corrections
  const o2::dataformats::VertexBase vtxDummy; // at the moment using dummy vertex: TODO use MeanVertex constraint instead
  o2::track::TrackPar trpar(trfit);
  if (!propagator->propagateToDCA(vtxDummy.getXYZ(), trpar, propagator->getNominalBz(),
                                  maxStep, MatCorrType::USEMatCorrNONE, nullptr, &trfit.getLTIntegralOut())) {
    LOG(error) << "LTOF integral might be incorrect";
  }
  auto& tofL = trfit.getLTIntegralOut(); // this is TL integral calculated from the RefX to the DCA to the beamline, invert material integrals for outward propagation
  tofL.setX2X0(-tofL.getX2X0());
  tofL.setXRho(-tofL.getXRho());

  // outward refit
  auto& tracOut = trfit.getParamOut(); // this is a clone of ITS outward track already at the matching reference X
  if (tTPC.getPID() > tITS.getPID() && tTPC.getP2() / tTPC.getPID().getMass2() < mParams->minBetaGammaForPIDDiff) {
    // in case the TPC track hypothesis is not pion, we redo the outward propagation to ref.x with TPC PID
    tracOut = mITSTracksArray[tITS.sourceID].getParamOut();
    tracOut.setPID(tTPC.getPID(), true);
    if (!tracOut.rotate(tTPC.getAlpha()) || !o2::base::Propagator::Instance()->PropagateToXBxByBz(tracOut, mParams->XMatchingRef, MaxSnp, 2., mUseMatCorrFlag)) {
      LOGP(debug, "Failed to rotate ITSouter with imposed PID to TPC alpha {} or propagate to X={}: {:s}", tTPC.getAlpha(), mParams->XMatchingRef, tracOut.asString());
      trfit.invalidate(); // destroy failed track
      return false;
    }
  }
  {
    float xtogo = 0;
    if (!tracOut.getXatLabR(o2::constants::geom::XTPCInnerRef, xtogo, mBz, o2::track::DirOutward) ||
        !propagator->PropagateToXBxByBz(tracOut, xtogo, MaxSnp, 10., mUseMatCorrFlag, &tofL)) {
      LOG(debug) << "Propagation to inner TPC boundary X=" << xtogo << " failed, Xtr=" << tracOut.getX() << " snp=" << tracOut.getSnp();
      trfit.invalidate(); // destroy failed track
      return false;
    }
    if (mVDriftCalibOn) {
      tracOut.updateCov(addErr2, o2::track::kSigTgl2);
    }
    float chi2Out = 0;
    auto posStart = tracOut.getXYZGlo();
    auto tImposed = timeC * mTPCTBinMUSInv;
    if (std::abs(tImposed - mTPCTracksArray[tTPC.sourceID].getTime0()) > 550) {
      LOGP(alarm, "Impossible imposed timebin {} for TPC track time0:{}, dBwd:{} dFwd:{} TB | ZShift:{}, TShift:{}", tImposed, mTPCTracksArray[tTPC.sourceID].getTime0(),
           mTPCTracksArray[tTPC.sourceID].getDeltaTBwd(), mTPCTracksArray[tTPC.sourceID].getDeltaTFwd(), trfit.getZ() - tTPC.getZ(), timeC - tTPC.time0);
      LOGP(info, "Trc: {}", mTPCTracksArray[tTPC.sourceID].asString());
      trfit.invalidate(); // destroy failed track
      return false;
    }
    int retVal = mTPCRefitter->RefitTrackAsTrackParCov(tracOut, mTPCTracksArray[tTPC.sourceID].getClusterRef(), tImposed, &chi2Out, true, false); // outward refit
    if (retVal < 0) {
      LOG(debug) << "Refit failed";
      trfit.invalidate(); // destroy failed track
      return false;
    }
    auto posEnd = tracOut.getXYZGlo();
    auto lInt = propagator->estimateLTIncrement(tracOut, posStart, posEnd);
    tofL.addStep(lInt, tracOut.getQ2P2());
    tofL.addX2X0(lInt * mTPCmeanX0Inv);
    propagator->PropagateToXBxByBz(tracOut, o2::constants::geom::XTPCOuterRef, MaxSnp, 10., mUseMatCorrFlag, &tofL);

    const auto& trackTune = TrackTuneParams::Instance();
    if (trackTune.useTPCOuterCorr) {
      tracOut.updateParams(trackTune.tpcParOuter);
    }
    if (trackTune.tpcCovOuterType != TrackTuneParams::AddCovType::Disable) {
      tracOut.updateCov(mCovDiagOuter, trackTune.tpcCovOuterType == TrackTuneParams::AddCovType::WithCorrelations);
    }
  }
  trfit.setChi2Match(tpcMatchRec.chi2);
  trfit.setChi2Refit(chi2);
  trfit.setTimeMUS(timeC, timeErr);
  trfit.setRefTPC({unsigned(tTPC.sourceID), o2::dataformats::GlobalTrackID::TPC});
  trfit.setRefITS({unsigned(tITS.sourceID), o2::dataformats::GlobalTrackID::ITS});

  if (mMCTruthON) { // store MC info: we assign TPC track label and declare the match fake if the ITS and TPC labels are different (their fake flag is ignored)
    matchLabels[slot] = mTPCLblWork[iTPC];
    matchLabels[slot].setFakeFlag(mITSLblWork[iITS] != mTPCLblWork[iTPC]);
  }

  return true;
}

//______________________________________________
bool MatchTPCITS::refitABTrack(int iITSAB, const ABCandidate& cand, pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<int>& ABTrackletClusterIDs, pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs)
{
  ///< refit AfterBurner track

  const float maxStep = 2.f; // max propagation step (TODO: tune)
  const auto& seed = mABSeeds[cand.seedID];
  const auto& tTPC = mTPCWork[seed.tpcWID];
  auto& newtr = matchedTracks.emplace_back(cand.trc, cand.trc); // create a copy of winner param at innermost ITS cluster
  auto& tracOut = newtr.getParamOut();
  auto& tofL = newtr.getLTIntegralOut();
  auto geom = o2::its::GeometryTGeo::Instance();
  auto propagator = o2::base::Propagator::Instance();
  tracOut.resetCovariance();
  o2::track::TrackPar refLin(tracOut);
  propagator->estimateLTFast(tofL, cand.trc); // guess about initial value for the track integral from the origin
  // refit track outward in the ITS
  const auto& itsClRefs = ABTrackletRefs[iITSAB];
  int nclRefit = 0, ncl = itsClRefs.getNClusters();
  float chi2 = 0.f;
  // NOTE: the ITS cluster absolute indices are stored from inner to outer layers
  for (int icl = itsClRefs.getFirstEntry(); icl < itsClRefs.getEntriesBound(); icl++) {
    const auto& clus = getITSCluster(ABTrackletClusterIDs[icl]);
    float alpha = geom->getSensorRefAlpha(clus.getSensorID()), x = clus.getX();
    if (!tracOut.rotate(alpha, refLin, propagator->getNominalBz()) ||
        // note: here we also calculate the L,T integral
        // note: we should eventually use TPC pid in the refit (TODO)
        // note: since we are at small R, we can use field BZ component at origin rather than 3D field
        !propagator->propagateToX(tracOut, refLin, x, propagator->getNominalBz(), MaxSnp, maxStep, mUseMatCorrFlag, &tofL)) {
      break;
    }
    chi2 += tracOut.getPredictedChi2(clus);
    if (!tracOut.update(clus)) {
      break;
    }
    nclRefit++;
  }
  if (nclRefit != ncl) {
    LOGP(debug, "AfterBurner refit in ITS failed after ncl={}, match between TPC track #{} and ITS tracklet #{}", nclRefit, tTPC.sourceID, iITSAB);
    LOGP(debug, "{:s}", tracOut.asString());
    matchedTracks.pop_back(); // destroy failed track
    return false;
  }
  // perform TPC refit with interaction time constraint
  float timeC = mInteractions[seed.icID].tBracket.mean();
  float timeErr = mInteractions[seed.icID].tBracket.delta(); // RS FIXME shall we use gaussian error?
  {
    float xtogo = 0;
    if (!tracOut.getXatLabR(o2::constants::geom::XTPCInnerRef, xtogo, mBz, o2::track::DirOutward) ||
        !propagator->PropagateToXBxByBz(tracOut, refLin, xtogo, MaxSnp, 10., mUseMatCorrFlag, &tofL)) {
      LOG(debug) << "Propagation to inner TPC boundary X=" << xtogo << " failed, Xtr=" << tracOut.getX() << " snp=" << tracOut.getSnp();
      matchedTracks.pop_back(); // destroy failed track
      return false;
    }
    float chi2Out = 0;
    auto posStart = tracOut.getXYZGlo();
    int retVal = mTPCRefitter->RefitTrackAsTrackParCov(tracOut, mTPCTracksArray[tTPC.sourceID].getClusterRef(), timeC * mTPCTBinMUSInv, &chi2Out, true, false); // outward refit
    if (retVal < 0) {
      LOG(debug) << "Refit failed";
      matchedTracks.pop_back(); // destroy failed track
      return false;
    }
    auto posEnd = tracOut.getXYZGlo();
    auto lInt = propagator->estimateLTIncrement(tracOut, posStart, posEnd);
    tofL.addStep(lInt, tracOut.getQ2P2());
    tofL.addX2X0(lInt * mTPCmeanX0Inv);
    propagator->PropagateToXBxByBz(tracOut, o2::constants::geom::XTPCOuterRef, MaxSnp, 10., mUseMatCorrFlag, &tofL);
    const auto& trackTune = TrackTuneParams::Instance();
    if (trackTune.useTPCOuterCorr) {
      tracOut.updateParams(trackTune.tpcParOuter);
    }
    if (trackTune.tpcCovOuterType != TrackTuneParams::AddCovType::Disable) {
      tracOut.updateCov(mCovDiagOuter, trackTune.tpcCovOuterType == TrackTuneParams::AddCovType::WithCorrelations);
    }
  }

  newtr.setChi2Match(cand.chi2Norm());
  newtr.setChi2Refit(chi2);
  newtr.setTimeMUS(timeC, timeErr);
  newtr.setRefTPC({unsigned(tTPC.sourceID), o2::dataformats::GlobalTrackID::TPC});
  newtr.setRefITS({unsigned(iITSAB), o2::dataformats::GlobalTrackID::ITSAB});

  return true;
}

//______________________________________________
bool MatchTPCITS::refitTPCInward(o2::track::TrackParCov& trcIn, float& chi2, float xTgt, int trcID, float timeTB) const
{
  // inward refit
  const auto& tpcTrOrig = mTPCTracksArray[trcID];

  trcIn = tpcTrOrig.getOuterParam();
  chi2 = 0;

  auto propagator = o2::base::Propagator::Instance();
  // inward refit with matrix reset, using the GPU track model: it reproduces the original TPC fit much better than the TrackParCov one,
  // which fails for ~1% of tracks (Kalman update after the reset) and deviates by O(1 sigma) for a few % of short/low-pT ones
  int retVal = mTPCRefitter->RefitTrackAsGPU(trcIn, tpcTrOrig.getClusterRef(), timeTB, &chi2, false, true);
  if (retVal < 0) {
    LOG(debug) << "Refit failed";
    LOG(debug) << trcIn.asString();
    return false;
  }
  //
  // propagate to the inner edge of the TPC
  // Note: it is allowed to not reach the requested radius
  if (!propagator->PropagateToXBxByBz(trcIn, xTgt, MaxSnp, 2., mUseMatCorrFlag)) {
    LOG(debug) << "Propagation to target X=" << xTgt << " failed, Xtr=" << trcIn.getX() << " snp=" << trcIn.getSnp() << " pT=" << trcIn.getPt();
    LOG(debug) << trcIn.asString();
    return false;
  }
  return true;
}

//>>============================= AfterBurner for TPC-track / ITS cluster matching ===================>>
//______________________________________________
int MatchTPCITS::prepareABSeeds()
{
  ///< select TPC tracks to be considered in afterburner, clone them as seeds for every matching interaction candidate
  const auto& outerLr = mRGHelper.layers.back();
  // to avoid difference between 3D field propagation and Bz-bazed getXatLabR we propagate RMax+margin
  const float ROuter = outerLr.rRange.getMax() + 0.5f;
  auto propagator = o2::base::Propagator::Instance();

  for (int iTPC = 0; iTPC < (int)mTPCWork.size(); iTPC++) {
    auto& tTPC = mTPCWork[iTPC];
    if (isDisabledTPC(tTPC)) {
      // Popagate to the vicinity of the out layer. Note: the Z of the track might be uncertain,
      // in this case the material corrections will be correct only in the limit of their uniformity in Z,
      // which should be good assumption....
      float xTgt;
      if (!tTPC.getXatLabR(ROuter, xTgt, propagator->getNominalBz(), o2::track::DirInward) ||
          !propagator->PropagateToXBxByBz(tTPC, xTgt, MaxSnp, 2., mUseMatCorrFlag)) {
        continue;
      }
      mTPCABIndexCache.push_back(iTPC);
    }
  }
  // sort tracks according to their timeMin
  std::sort(mTPCABIndexCache.begin(), mTPCABIndexCache.end(), [this](int a, int b) {
    auto& trcA = mTPCWork[a];
    auto& trcB = mTPCWork[b];
    return (trcA.tBracket.getMin() - trcB.tBracket.getMin()) < 0.;
  });

  float maxTDriftSafe = tpcTimeBin2MUS(mNTPCBinsFullDrift + mParams->safeMarginTPCITSTimeBin + mTPCTimeEdgeTSafeMargin);
  int nIntCand = mInteractions.size(), nTPCCand = mTPCABIndexCache.size();
  int tpcStart = 0;
  for (int ic = 0; ic < nIntCand; ic++) {
    int icFirstSeed = mABSeeds.size();
    auto& intCand = mInteractions[ic];
    if (intCand.rofLr[NITSLayers - 1] < 0) { // the seeds are followed from the outermost layer: w/o clusters there they cannot be matched
      intCand.seedsRef.set(icFirstSeed, 0);
      continue;
    }
    auto tic = intCand.tBracket.mean();
    for (int it = tpcStart; it < nTPCCand; it++) {
      auto& trc = mTPCWork[mTPCABIndexCache[it]];
      auto cmp = trc.tBracket.isOutside(intCand.tBracket);
      if (cmp < 0) {
        break; // all other TPC tracks will be also in future wrt the interaction
      }
      if (cmp > 0) {
        if (trc.tBracket.getMin() + maxTDriftSafe < intCand.tBracket.getMin()) {
          tpcStart++; // all following int.candidates would be in future wrt this track
        }
        continue;
      }
      // we beed to create seed from this TPC track and interaction candidate
      float dt = trc.getSignedDT(tic - trc.time0);
      float dz = dt * mTPCVDrift, z = trc.getZ() + dz;
      if (outerLr.zRange.isOutside(z, std::sqrt(trc.getSigmaZ2()) + 2.)) { // RS FIXME introduce margin as parameter?
        continue;
      }
      // make sure seed crosses the outer ITS layer (with some margin)
      // seeds with large dz get the TPC track refitted with the IC time as a base, see below
      mABSeeds.emplace_back(ABSeed{mTPCABIndexCache[it], ic, MinusOne, z});
    }
    intCand.seedsRef.set(icFirstSeed, mABSeeds.size() - icFirstSeed);
  }

  // The TPC track was fitted for the time at which it points to z=0, so the distortions of its clusters were corrected at a wrong Z.
  // The seeds shifted in Z by more than minDZForTPCRefitAB get as a base the TPC track refitted inward with the IC time imposed.
  // The base is shared by the following (in IC time) seeds of the same TPC track, whose residual Z shift wrt the base is below the threshold.
  std::vector<int> seedsToRefit;
  for (int is = 0; is < (int)mABSeeds.size(); is++) {
    const auto& seed = mABSeeds[is];
    if (std::abs(seed.z - mTPCWork[seed.tpcWID].getZ()) > mParams->minDZForTPCRefitAB) {
      seedsToRefit.push_back(is);
    }
  }
  if (seedsToRefit.empty()) {
    return mTPCABIndexCache.size();
  }
  // the seeds of every IC are added in the TPC tracks tMin order: sort in TPC track then in IC (i.e. time) order
  std::sort(seedsToRefit.begin(), seedsToRefit.end(), [this](int a, int b) {
    const auto &sa = mABSeeds[a], &sb = mABSeeds[b];
    return sa.tpcWID != sb.tpcWID ? sa.tpcWID < sb.tpcWID : sa.icID < sb.icID;
  });
  int curTPC = MinusOne, curBase = MinusOne;
  for (int is : seedsToRefit) {
    auto& seed = mABSeeds[is];
    float tIC = mInteractions[seed.icID].tBracket.mean();
    if (seed.tpcWID != curTPC || std::abs(mTPCWork[seed.tpcWID].getSignedDT(tIC - mABSeedBases[curBase].tRef) * mTPCVDrift) > mParams->minDZForTPCRefitAB) {
      curBase = mABSeedBases.size();
      curTPC = seed.tpcWID;
      // a refit of this TPC track done in the winners selection of the main matching with close time can be reused
      int src = findTPCRefit(seed.tpcWID, tIC, mParams->minDZForTPCRefitAB);
      if (src > MinusOne && !mTPCRefits[src].valid) {
        src = MinusOne;
      }
      mABSeedBases.emplace_back(ABSeedBase{{}, src > MinusOne ? mTPCRefits[src].tRef : tIC, seed.tpcWID, false, src});
    }
    seed.baseID = curBase;
  }
  // the bases are refitted only for the seeds having prolongations on the outermost layer, see refitABSeedBases
  return mTPCABIndexCache.size();
}

//______________________________________________
void MatchTPCITS::refitABSeedBases(const std::vector<uint8_t>& outerOK)
{
  ///< Refit the bases (TPC tracks with imposed IC time) needed by the seeds which have prolongations on the outermost layer
  ///< (checked with the Z-shifted track, outerOK), the seeds w/o them are discarded.
  int nBases = mABSeedBases.size(), nSeeds = mABSeeds.size(), nDiscarded = 0, nFailed = 0, nReused = 0;
  std::vector<uint8_t> usedBase(nBases, 0);
  for (int is = 0; is < nSeeds; is++) {
    auto& seed = mABSeeds[is];
    if (seed.baseID > MinusOne) {
      if (outerOK[is]) {
        usedBase[seed.baseID] = 1;
      } else {
        seed.baseID = MinusTen;
        nDiscarded++;
      }
    }
  }
  std::vector<int> basesToRefit;
  for (int ib = 0; ib < nBases; ib++) {
    if (usedBase[ib]) {
      basesToRefit.push_back(ib);
    }
  }
  int nRefit = basesToRefit.size();
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads) reduction(+ : nFailed, nReused)
#endif
  for (int i = 0; i < nRefit; i++) {
    auto& base = mABSeedBases[basesToRefit[i]];
    const auto& tTPC = mTPCWork[base.tpcWID];
    if (base.srcRefit > MinusOne) { // the refit from the main matching is at the matching reference X, propagate it to the AB X
      base.trc = mTPCRefits[base.srcRefit].trc;
      base.valid = base.trc.rotate(tTPC.getAlpha()) && o2::base::Propagator::Instance()->PropagateToXBxByBz(base.trc, tTPC.getX(), MaxSnp, 2., mUseMatCorrFlag);
      nReused++;
    } else {
      base.valid = refitTPCSeedInward(base.trc, tTPC, base.tRef);
    }
    if (!base.valid) {
      nFailed++;
    }
  }
  for (auto& seed : mABSeeds) { // Z of the seed: the one of the base shifted for the residual time difference
    if (seed.baseID > MinusOne && mABSeedBases[seed.baseID].valid) {
      const auto& base = mABSeedBases[seed.baseID];
      seed.z = base.trc.getZ() + mTPCWork[seed.tpcWID].getSignedDT(mInteractions[seed.icID].tBracket.mean() - base.tRef) * mTPCVDrift;
    }
  }
  LOGP(info, "AfterBurner refitted {} of {} TPC track bases ({} reused from main matching, {} failed) with imposed IC time, {} seeds w/o outer layer prolongation discarded",
       nRefit, nBases, nReused, nFailed, nDiscarded);
}

//______________________________________________
bool MatchTPCITS::refitTPCSeedInward(o2::track::TrackParCov& trc, const TrackLocTPC& tTPC, float timeMUS) const
{
  // refit the clusters of the TPC track inward with the given time (in \mus from the TF start) and bring the result to the frame of the seed tTPC
  float chi2 = 0.f;
  if (!refitTPCInward(trc, chi2, o2::constants::geom::XTPCInnerRef, tTPC.sourceID, timeMUS * mTPCTBinMUSInv)) {
    return false;
  }
  // the same corrections as for the TPC tracks in addTPCSeed
  const auto& trackTune = TrackTuneParams::Instance();
  if (trackTune.useTPCInnerCorr) {
    trc.updateParams(trackTune.tpcParInner);
  }
  if (trackTune.tpcCovInnerType != TrackTuneParams::AddCovType::Disable) {
    trc.updateCov(mCovDiagInner, trackTune.tpcCovInnerType == TrackTuneParams::AddCovType::WithCorrelations);
  }
  return trc.rotate(tTPC.getAlpha()) && o2::base::Propagator::Instance()->PropagateToXBxByBz(trc, tTPC.getX(), MaxSnp, 2., mUseMatCorrFlag);
}

//______________________________________________
int MatchTPCITS::prepareInteractionTimes()
{
  // Guess interaction times from various sources and relate them to the ITS cluster ROFs of the clock layer.
  // For every candidate define also the per-layer cluster ROFs compatible with its time within the
  // mABROFMarginMUS margin: they define the clusters the AfterBurner will check for this candidate.
  const float ft0Uncertainty = 0.5e-3;
  const auto& clockROFTimes = mABLayerClusters[mITSClockLayer].rofTimes;
  int nClockROFs = clockROFTimes.size();
  int lowestAB = mParams->runAfterBurner ? mParams->lowestLayerAB : NITSLayers;
  std::array<int, NITSLayers> ptrLr{}; // monotonic pointers on the per-layer ROFs (candidates are time-ordered)
  if (mFITInfo.size() && nClockROFs) {
    int rof = 0;
    for (const auto& ft : mFITInfo) {
      if (!mFT0Params->isSelected(ft)) {
        continue;
      }
      auto fitTime = ft.getInteractionRecord().differenceInBCMUS(mStartIR);
      if (fitTime < 0) { // should not happen
        continue;
      }
      while (rof < nClockROFs && clockROFTimes[rof].getMax() + mABROFMarginMUS < fitTime) {
        rof++;
      }
      if (rof >= nClockROFs) { // no candidates beyond the last cluster ROF of the clock layer
        break;
      }
      if (size_t(fitTime) >= mInteractionMUSLUT.size()) {
        mInteractionMUSLUT.resize(size_t(fitTime) + 1, -1);
      }
      if (mInteractionMUSLUT[fitTime] < 0) {
        mInteractionMUSLUT[fitTime] = mInteractions.size();
      }
      auto& intCand = mInteractions.emplace_back(ft.getInteractionRecord(), fitTime, ft0Uncertainty, rof, o2::detectors::DetID::FT0);
      for (int lr = lowestAB; lr < NITSLayers; lr++) { // relate the candidate time to compatible ROFs of the AB layers
        const auto& rofTimes = mABLayerClusters[lr].rofTimes;
        int nROFsLr = (int)rofTimes.size();
        int& ptr = ptrLr[lr];
        while (ptr < nROFsLr && rofTimes[ptr].getMax() + mABROFMarginMUS < fitTime) {
          ptr++;
        }
        if (ptr < nROFsLr && fitTime >= rofTimes[ptr].getMin() - mABROFMarginMUS) {
          intCand.rofLr[lr] = ptr;
          if (ptr + 1 < nROFsLr && fitTime >= rofTimes[ptr + 1].getMin() - mABROFMarginMUS) {
            intCand.rofNextLr |= 0x1 << lr; // compatible also with the next ROF of the layer
          }
        }
      }
    }
  }
  int ent = 0;
  for (auto& val : mInteractionMUSLUT) {
    if (val < 0) { // was not assigned == no interactions in this mus, assign previous one
      val = ent;
    } else {
      ent = val > 0 ? val - 1 : val;
    }
  }
  return mInteractions.size();
}

//______________________________________________
void MatchTPCITS::prepareABClusters()
{
  // Build per (layer, ROF) blocks of the clusters usable by the AfterBurner (i.e. not attached to ITS
  // tracks), sorted in (chip, Z). Only the blocks referenced by interaction candidates with seeds are built.
  const bool perLayer = mRecoCont->getITSPerLayer();
  const int lowestAB = mParams->lowestLayerAB;
  for (int lr = lowestAB; lr < NITSLayers; lr++) {
    auto& abClus = mABLayerClusters[lr];
    abClus.needROF.assign(abClus.rofTimes.size(), 0);
    abClus.rofRefs.assign(abClus.rofTimes.size(), ClusRange(-1, 0));
  }
  for (const auto& intCand : mInteractions) { // mark the blocks to build
    if (!intCand.seedsRef.getEntries()) {
      continue;
    }
    for (int lr = lowestAB; lr < NITSLayers; lr++) {
      int rof = intCand.rofLr[lr];
      if (rof < 0) {
        continue;
      }
      auto& need = mABLayerClusters[lr].needROF;
      need[rof] = 1;
      if ((intCand.rofNextLr >> lr) & 0x1) {
        need[rof + 1] = 1;
      }
    }
  }
  struct ABBlock {
    int lr = 0, rof = 0, nCl = 0, offs = 0;
  };
  std::vector<ABBlock> blocks;
  for (int lr = lowestAB; lr < NITSLayers; lr++) {
    const auto& need = mABLayerClusters[lr].needROF;
    for (int rof = 0; rof < (int)need.size(); rof++) {
      if (need[rof]) {
        blocks.push_back({lr, rof});
      }
    }
  }
  if (blocks.empty()) {
    return;
  }
  int nBlocks = blocks.size();
  // count AB-usable clusters of every block
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
  for (int ib = 0; ib < nBlocks; ib++) {
    auto& blk = blocks[ib];
    int slot = perLayer ? blk.lr : 0;
    const auto& rofRec = mITSClusterROFRec[slot][blk.rof];
    const auto& status = mABClusterStatus[slot];
    int last = rofRec.getFirstEntry() + rofRec.getNEntries(), nCl = 0;
    if (perLayer) {
      for (int icl = rofRec.getFirstEntry(); icl < last; icl++) {
        if (status[icl] != MinusTen) {
          nCl++;
        }
      }
    } else { // select only the clusters of the block layer
      const auto& clusArr = mITSClustersArray[0];
      int chipMin = mABChipsBounds[blk.lr], chipMax = mABChipsBounds[blk.lr + 1];
      for (int icl = rofRec.getFirstEntry(); icl < last; icl++) {
        int chip = clusArr[icl].getSensorID();
        if (chip >= chipMin && chip < chipMax && status[icl] != MinusTen) {
          nCl++;
        }
      }
    }
    blk.nCl = nCl;
  }
  // assign per-layer storage offsets
  std::array<int, NITSLayers> layerSizes{};
  for (auto& blk : blocks) {
    blk.offs = layerSizes[blk.lr];
    layerSizes[blk.lr] += blk.nCl;
  }
  for (int lr = lowestAB; lr < NITSLayers; lr++) {
    mABLayerClusters[lr].clus.resize(layerSizes[lr]);
  }
  // fill and sort the blocks
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
  for (int ib = 0; ib < nBlocks; ib++) {
    const auto& blk = blocks[ib];
    auto& abClus = mABLayerClusters[blk.lr];
    int slot = perLayer ? blk.lr : 0;
    const auto& rofRec = mITSClusterROFRec[slot][blk.rof];
    const auto& status = mABClusterStatus[slot];
    const auto& clusArr = mITSClustersArray[slot];
    int last = rofRec.getFirstEntry() + rofRec.getNEntries();
    int chipMin = mABChipsBounds[blk.lr], chipMax = mABChipsBounds[blk.lr + 1];
    ABClusterInfo* dst = abClus.clus.data() + blk.offs;
    int nCl = 0;
    for (int icl = rofRec.getFirstEntry(); icl < last; icl++) {
      const auto& cls = clusArr[icl];
      int chip = cls.getSensorID();
      if ((perLayer || (chip >= chipMin && chip < chipMax)) && status[icl] != MinusTen) {
        assert(chip >= chipMin && chip < chipMax); // clusters of a per-layer slot must belong to its layer
        dst[nCl++] = {cls.getY(), cls.getZ(), o2::itsmft::composeClusID(slot, icl), chip};
      }
    }
    assert(nCl == blk.nCl);
    std::sort(dst, dst + nCl, [](const ABClusterInfo& a, const ABClusterInfo& b) { return a.chip < b.chip || (a.chip == b.chip && a.z < b.z); });
    abClus.rofRefs[blk.rof].set(blk.offs, nCl);
  }
}

//______________________________________________
void MatchTPCITS::updateABLayerView(ABLayerView& view, int lr, int rof, int nROFs) const
{
  // Point the thread-local view to the AB clusters block(s) of the layer covering the requested ROF(s),
  // refreshing the chip->clusters references. Does nothing if the requested block(s) are already loaded.
  if (view.rofKey == rof && view.nROFsKey == nROFs) {
    return;
  }
  for (int chip : view.touchedChips) { // reset previously registered references
    view.chipRefs[chip].setEntries(0);
  }
  view.touchedChips.clear();
  view.rofKey = rof;
  view.nROFsKey = nROFs;
  view.data = nullptr;
  view.nData = 0;
  if (rof < 0) { // no ROF of this layer is compatible with the candidate time
    return;
  }
  const auto& abClus = mABLayerClusters[lr];
  const auto& ref0 = abClus.rofRefs[rof];
  assert(ref0.getFirstEntry() >= 0); // the block must have been built in prepareABClusters
  if (nROFs == 1) {
    view.data = abClus.clus.data() + ref0.getFirstEntry();
    view.nData = ref0.getEntries();
  } else { // merge the 2 blocks, each sorted in (chip, Z)
    const auto& ref1 = abClus.rofRefs[rof + 1];
    assert(ref1.getFirstEntry() >= 0);
    view.merged.resize(ref0.getEntries() + ref1.getEntries());
    std::merge(abClus.clus.begin() + ref0.getFirstEntry(), abClus.clus.begin() + ref0.getEntriesBound(),
               abClus.clus.begin() + ref1.getFirstEntry(), abClus.clus.begin() + ref1.getEntriesBound(),
               view.merged.begin(), [](const ABClusterInfo& a, const ABClusterInfo& b) { return a.chip < b.chip || (a.chip == b.chip && a.z < b.z); });
    view.data = view.merged.data();
    view.nData = (int)view.merged.size();
  }
  int icl = 0;
  while (icl < view.nData) { // register the cluster ranges of the chips
    int chip = view.data[icl].chip, jcl = icl + 1;
    while (jcl < view.nData && view.data[jcl].chip == chip) {
      jcl++;
    }
    int chipLoc = chip - view.chipOffs;
    view.chipRefs[chipLoc].set(icl, jcl - icl);
    view.touchedChips.push_back(chipLoc);
    icl = jcl;
  }
}

//______________________________________________
bool MatchTPCITS::runAfterBurner(pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<o2::MCCompLabel>& matchLabels, pmr::vector<o2::MCCompLabel>& ABTrackletLabels,
                                 pmr::vector<int>& ABTrackletClusterIDs, pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib)
{
  mTimer[SWABSeeds].Start(false);
  mNABRefsClus = 0;
  prepareABSeeds();
  int nIntCand = mInteractions.size(), nABSeeds = mABSeeds.size();
  LOGP(info, "AfterBurner will check {} seeds from {} TPC tracks and {} interaction candidates with {} threads", nABSeeds, mTPCABIndexCache.size(), nIntCand, mNThreads); // TMP
  mTimer[SWABSeeds].Stop();
  if (!nIntCand || !nABSeeds) {
    return false;
  }
  mTimer[SWABMatch].Start(false);
  prepareABClusters(); // build the blocks of AB-usable clusters for the (layer, ROF)s referenced by the candidates

  // Group together consecutive candidates with seeds sharing the same per-layer ROFs: within a group the
  // thread-local cluster views stay valid, so they are (re)loaded at most once per group and layer
  int lowestAB = mParams->lowestLayerAB;
  std::vector<int> seededIC;
  std::vector<std::pair<int, int>> icGroups; // ranges (1st, last entry) in seededIC
  seededIC.reserve(nIntCand);
  for (int ic = 0; ic < nIntCand; ic++) {
    const auto& intCand = mInteractions[ic];
    if (!intCand.seedsRef.getEntries()) {
      continue;
    }
    bool anyROF = false;
    for (int lr = lowestAB; lr < NITSLayers; lr++) {
      if (intCand.rofLr[lr] >= 0) {
        anyROF = true;
        break;
      }
    }
    if (!anyROF) { // no AB layer has clusters at the candidate time: the seeds of this candidate are not processed
      continue;
    }
    bool sameROFs = false;
    if (!seededIC.empty()) {
      const auto& prevCand = mInteractions[seededIC.back()];
      sameROFs = prevCand.rofNextLr == intCand.rofNextLr;
      for (int lr = lowestAB; sameROFs && lr < NITSLayers; lr++) {
        sameROFs = prevCand.rofLr[lr] == intCand.rofLr[lr];
      }
    }
    if (sameROFs) {
      icGroups.back().second = (int)seededIC.size();
    } else {
      icGroups.emplace_back((int)seededIC.size(), (int)seededIC.size());
    }
    seededIC.push_back(ic);
  }

  if ((int)mABThreads.size() < mNThreads) {
    mABThreads.resize(mNThreads);
  }
  for (auto& thr : mABThreads) { // reset the views and book the chip->clusters references of the AB layers
    thr.cands.clear();
    for (int lr = lowestAB; lr < NITSLayers; lr++) {
      auto& view = thr.views.layers[lr];
      view = ABLayerView{};
      view.chipOffs = mABChipsBounds[lr];
      view.chipRefs.resize(mABChipsBounds[lr + 1] - mABChipsBounds[lr], ClusRange(0, 0));
    }
  }

  if (!mABSeedBases.empty()) {
    // The seeds needing the refit of the TPC track with IC time are first checked for prolongations on the outermost layer
    // with the Z-shifted track: most of them have none, and only the bases of those which have are refitted.
    std::vector<uint8_t> outerOK(nABSeeds, 0);
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
    for (int ig = 0; ig < (int)icGroups.size(); ig++) {
#ifdef WITH_OPENMP
      uint8_t tid = (uint8_t)omp_get_thread_num();
#else
      uint8_t tid = 0;
#endif
      auto& scratch = mABThreads[tid];
      auto& outerView = scratch.views.layers[NITSLayers - 1];
      const auto& groupCand = mInteractions[seededIC[icGroups[ig].first]];
      updateABLayerView(outerView, NITSLayers - 1, groupCand.rofLr[NITSLayers - 1], (groupCand.rofNextLr >> (NITSLayers - 1)) & 0x1 ? 2 : 1);
      ABThreadScratch::Hyp hyp;
      for (int j = icGroups[ig].first; j <= icGroups[ig].second; j++) {
        const auto& intCand = mInteractions[seededIC[j]];
        for (int is = intCand.seedsRef.getFirstEntry(); is < intCand.seedsRef.getEntriesBound(); is++) {
          const auto& seed = mABSeeds[is];
          if (seed.baseID == MinusOne) {
            continue;
          }
          hyp.trc = mTPCWork[seed.tpcWID];
          hyp.trc.setZ(seed.z);
          scratch.next.clear();
          scratch.nodes.clear();
          followABSeed(hyp, outerView, NITSLayers - 1, scratch);
          outerOK[is] = !scratch.next.empty();
        }
      }
    }
    refitABSeedBases(outerOK);
  }

#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
  for (int ig = 0; ig < (int)icGroups.size(); ig++) {
#ifdef WITH_OPENMP
    uint8_t tid = (uint8_t)omp_get_thread_num();
#else
    uint8_t tid = 0;
#endif
    auto& scratch = mABThreads[tid];
    auto& views = scratch.views;
    const auto& groupCand = mInteractions[seededIC[icGroups[ig].first]]; // all candidates of the group share the same ROFs
    for (int lr = lowestAB; lr < NITSLayers; lr++) {
      updateABLayerView(views.layers[lr], lr, groupCand.rofLr[lr], (groupCand.rofNextLr >> lr) & 0x1 ? 2 : 1);
    }
    for (int j = icGroups[ig].first; j <= icGroups[ig].second; j++) {
      const auto& intCand = mInteractions[seededIC[j]];
      LOGP(debug, "cand T {} Entries: {} : {} : {} | ITS clock ROF: {}", intCand.tBracket.mean(), intCand.seedsRef.getEntries(), intCand.seedsRef.getFirstEntry(), intCand.seedsRef.getEntriesBound(), intCand.rofITS);
      for (int is = intCand.seedsRef.getFirstEntry(); is < intCand.seedsRef.getEntriesBound(); is++) { // loop over all seeds of this interaction candidate
        processABSeed(is, scratch);
      }
    }
  }
  mTimer[SWABMatch].Stop();
  mTimer[SWABWinners].Start(false);
  // sort the compact keys of the final hypotheses of all seeds in quality, the candidates stay in the thread buffers
  size_t nCand = 0;
  for (const auto& thr : mABThreads) {
    nCand += thr.cands.size();
  }
  mABCandKeys.reserve(nCand);
  for (int it = 0; it < (int)mABThreads.size(); it++) {
    const auto& cands = mABThreads[it].cands;
    for (int i = 0; i < (int)cands.size(); i++) {
      mABCandKeys.emplace_back(ABCandKey{cands[i].chi2Norm(), cands[i].seedID, cands[i].rank, uint8_t(it), i});
    }
  }
  std::sort(mABCandKeys.begin(), mABCandKeys.end());
  // select winners: the best candidate whose TPC track and clusters are not used yet by a better one
  mABWinners.reserve(mTPCABIndexCache.size());
  for (const auto& key : mABCandKeys) {
    const auto& cand = getABCandidate(key);
    auto& tTPC = mTPCWork[mABSeeds[cand.seedID].tpcWID];
    if (tTPC.matchID > MinusOne) { // this track was already validated with other IC or hypothesis
      continue;
    }
    bool usedCl = false;
    for (int i = 0; i < cand.nCl && !usedCl; i++) {
      usedCl = mABClusterStatus[o2::itsmft::clusID2Layer(cand.clID[i])][o2::itsmft::clusID2Index(cand.clID[i])] != MinusOne;
    }
    if (usedCl) {
      continue;
    }
    for (int i = 0; i < cand.nCl; i++) {
      mABClusterStatus[o2::itsmft::clusID2Layer(cand.clID[i])][o2::itsmft::clusID2Index(cand.clID[i])] = MinusTen;
    }
    tTPC.matchID = mABWinners.size();
    mABWinners.push_back(key);
    mNABRefsClus += cand.nCl;
  }
  LOGP(info, "AfterBurner selected {} winners out of {} candidates", mABWinners.size(), mABCandKeys.size());
  mTimer[SWABWinners].Stop();
  mTimer[SWABRefit].Start(false);
  refitABWinners(matchedTracks, matchLabels, ABTrackletLabels, ABTrackletClusterIDs, ABTrackletRefs, calib);
  mTimer[SWABRefit].Stop();
  return true;
}

//______________________________________________
void MatchTPCITS::refitABWinners(pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<o2::MCCompLabel>& matchLabels, pmr::vector<o2::MCCompLabel>& ABTrackletLabels,
                                 pmr::vector<int>& ABTrackletClusterIDs, pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib)
{
  // refit normal matches
  refitWinners(matchedTracks, matchLabels, calib);

  ABTrackletClusterIDs.reserve(mNABRefsClus);
  ABTrackletRefs.reserve(mABWinners.size());
  if (mMCTruthON) {
    ABTrackletLabels.reserve(mABWinners.size());
  }
  if (matchedTracks.capacity() < mABWinners.size() + matchedTracks.size()) {
    LOGP(warn, "need to expand matched tracks container from {} to {}", matchedTracks.capacity(), mABWinners.size() + matchedTracks.size());
    matchedTracks.reserve(mABWinners.size() + matchedTracks.size());
    if (mMCTruthON) {
      matchLabels.reserve(mABWinners.size() + matchedTracks.size());
    }
  }

  std::map<o2::MCCompLabel, int> labelOccurence;
  auto accountClusterLabel = [&labelOccurence, this](int clID) {
    auto labels = mITSClsLabels[o2::itsmft::clusID2Layer(clID)]->getLabels(o2::itsmft::clusID2Index(clID));
    for (auto lab : labels) { // check all labels of the cluster
      if (lab.isSet()) {
        labelOccurence[lab]++;
      }
    }
  };

  for (const auto& wkey : mABWinners) {
    const auto& cand = getABCandidate(wkey);
    int start = ABTrackletClusterIDs.size(), ncl = cand.nCl;
    auto& clref = ABTrackletRefs.emplace_back(start, ncl);
    for (int i = 0; i < ncl; i++) { // clusters are stored from inner to outer layers
      int clID = cand.clID[i], lr = cand.lowestLayer() + i;
      ABTrackletClusterIDs.push_back(clID);
      clref.pattern |= 0x1 << lr;
      clref.setClusterSize(lr, mITSClusterSizes[o2::itsmft::clusID2Layer(clID)][o2::itsmft::clusID2Index(clID)]);
      if (mMCTruthON) {
        accountClusterLabel(clID);
      }
    }
    if (!refitABTrack(ABTrackletRefs.size() - 1, cand, matchedTracks, ABTrackletClusterIDs, ABTrackletRefs)) { // on failure, destroy added tracklet reference
      ABTrackletRefs.pop_back();
      ABTrackletClusterIDs.resize(start); // RSS
      if (mMCTruthON) {
        labelOccurence.clear();
      }
      continue;
    }
    if (mMCTruthON) {
      o2::MCCompLabel lab;
      int maxL = 0; // find most encountered label
      for (auto [label, count] : labelOccurence) {
        if (count > maxL) {
          maxL = count;
          lab = label;
        }
      }
      if (maxL < ncl) {
        lab.setFakeFlag();
      }
      labelOccurence.clear();
      ABTrackletLabels.push_back(lab); // ITSAB tracklet label
      auto& lblGlo = matchLabels.emplace_back(mTPCLblWork[mABSeeds[cand.seedID].tpcWID]);
      lblGlo.setFakeFlag(lab != lblGlo);
      LOG(debug) << "ABWinner ncl=" << ncl << " mcLBAB " << lab << " mcLBGlo " << lblGlo << " chi2=" << cand.chi2Norm() << " pT = " << cand.trc.getPt();
    }
    // build MC label
  }
  LOG(info) << "AfterBurner validated " << ABTrackletRefs.size() << " tracks";
}

//______________________________________________
bool MatchTPCITS::buildABSeedTrack(const ABSeed& seed, o2::track::TrackParCov& trc) const
{
  ///< build the track of the AB seed at the outer ITS layer from its base track, false if the base (refit) is not valid
  if (seed.baseID == MinusTen) { // discarded
    return false;
  }
  if (seed.baseID > MinusOne) {
    const auto& base = mABSeedBases[seed.baseID];
    if (!base.valid) {
      return false;
    }
    trc = base.trc;
  } else {
    trc = mTPCWork[seed.tpcWID];
  }
  trc.setZ(seed.z);
  return true;
}

//______________________________________________
void MatchTPCITS::processABSeed(int sid, ABThreadScratch& scratch) const
{
  ///< follow the seed from the outer layer inward, keeping on every layer at most maxABLinksOnLayer best hypotheses
  ///< and store its best final hypotheses as candidates for the winner selection
  auto& cur = scratch.cur;
  auto& next = scratch.next;
  cur.clear();
  scratch.nodes.clear();
  auto& seedHyp = cur.emplace_back();
  if (!buildABSeedTrack(mABSeeds[sid], seedHyp.trc)) {
    return;
  }
  const size_t maxHyp = std::max(1, mParams->maxABLinksOnLayer);
  int lowestLayer = NITSLayers;
  for (int ilr = NITSLayers - 1; ilr >= mParams->lowestLayerAB; ilr--) {
    next.clear();
    for (const auto& hyp : cur) {
      followABSeed(hyp, scratch.views.layers[ilr], ilr, scratch);
    }
    if (next.empty()) {
      break;
    }
    // all hypotheses on the layer have the same number of clusters: keep the maxHyp best in total chi2, the creation order
    // breaking the ties. Only the light (chi2, index) keys are sorted, the best hypotheses are copied to the current list
    auto& keys = scratch.keys;
    keys.clear();
    for (int i = 0; i < (int)next.size(); i++) {
      keys.emplace_back(next[i].chi2, i);
    }
    size_t nKeep = std::min(maxHyp, keys.size());
    if (keys.size() > nKeep) {
      std::nth_element(keys.begin(), keys.begin() + nKeep, keys.end());
    }
    std::sort(keys.begin(), keys.begin() + nKeep);
    cur.clear();
    for (size_t k = 0; k < nKeep; k++) {
      cur.push_back(next[keys[k].second]);
    }
    lowestLayer = ilr;
  }
  int nCl = NITSLayers - lowestLayer;
  if (lowestLayer > mParams->requireToReachLayerAB || nCl < std::max(1, mParams->minContributingLayersAB)) {
    return;
  }
  // the final hypotheses are sorted in chi2 and have the same nCl: stop at the 1st one failing the cut on the chi2 per cluster,
  // penalized for short tracklets (which constrain the track less, so that random clusters give easily a small chi2)
  int nFinal = std::min((int)cur.size(), std::max(1, mParams->maxABFinalHyp));
  float penalty = mParams->penaltyABnCl[nCl], nClInv = 1.f / nCl;
  for (int ih = 0; ih < nFinal; ih++) {
    const auto& hyp = cur[ih];
    float chi2N = (hyp.chi2 + penalty) * nClInv;
    if (chi2N > mParams->cutMatchingChi2AB) {
      break;
    }
    auto& cand = scratch.cands.emplace_back();
    cand.trc = hyp.trc;
    cand.chi2 = hyp.chi2;
    cand.chi2N = chi2N;
    cand.seedID = sid;
    cand.nCl = nCl;
    cand.rank = ih;
    int node = hyp.node;
    for (int i = 0; i < nCl; i++) { // the history goes from the innermost cluster up
      const auto& nd = scratch.nodes[node];
      cand.clID[i] = nd.clID;
      node = nd.parent;
    }
  }
}

//______________________________________________
void MatchTPCITS::followABSeed(const ABThreadScratch::Hyp& parent, const ABLayerView& clView, int lrID, ABThreadScratch& scratch) const
{
  ///< add to scratch.next the prolongations of the parent hypothesis to the compatible clusters of the layer lrID
  if (!clView.nData) { // no AB-usable clusters on this layer at the interaction candidate time
    return;
  }
  auto propagator = o2::base::Propagator::Instance();
  float xTgt;
  const auto& lr = mRGHelper.layers[lrID];
  auto seedC = parent.trc;
  if (!seedC.getXatLabR(lr.rRange.getMax(), xTgt, propagator->getNominalBz(), o2::track::DirInward) ||
      !propagator->propagateToX(seedC, xTgt, propagator->getNominalBz(), MaxSnp, 2., mUseMatCorrFlag)) { // Bz-propagation only in ITS
    return;
  }

  float zDRStep = -seedC.getTgl() * lr.rRange.delta(); // approximate Z span when going from layer rMin to rMax
  float errZ = std::sqrt(seedC.getSigmaZ2() + mParams->err2ABExtraZ);
  if (lr.zRange.isOutside(seedC.getZ(), mParams->nABSigmaZ * errZ + std::abs(zDRStep))) {
    return;
  }
  auto& chipSelClusters = scratch.chipSelClusters; // preliminary cluster candidates
  o2::math_utils::CircleXYf_t trcCircle;   // circle parameters for B ON data
  o2::math_utils::IntervalXYf_t trcLinPar; // line parameters for B OFF data
  float sna, csa;
  // approximate errors
  float errY = std::sqrt(seedC.getSigmaY2() + mParams->err2ABExtraY), errYFrac = errY * mRGHelper.ladderWidthInv();
  if (mFieldON) {
    seedC.getCircleParams(propagator->getNominalBz(), trcCircle, sna, csa);
  } else {
    seedC.getLineParams(trcLinPar, sna, csa);
  }
  float xCurr, yCurr;
  o2::math_utils::rotateZ(seedC.getX(), seedC.getY(), xCurr, yCurr, sna, csa); // lab X,Y
  float phi = std::atan2(yCurr, xCurr);                                        // RS: TODO : can we use fast atan2 here?
  // find approximate ladder and chip_in_ladder corresponding to this track extrapolation
  int nLad2Check = 0, ladIDguess = lr.getLadderID(phi), chipIDguess = lr.getChipID(seedC.getZ() + 0.5 * zDRStep);
  std::array<int, MaxLadderCand> lad2Check;
  nLad2Check = mFieldON ? findLaddersToCheckBOn(lrID, ladIDguess, trcCircle, errYFrac, lad2Check) : findLaddersToCheckBOff(lrID, ladIDguess, trcLinPar, errYFrac, lad2Check);

  for (int ilad = nLad2Check; ilad--;) {
    int ladID = lad2Check[ilad];
    const auto& lad = lr.ladders[ladID];

    // we assume that close chips on the same ladder will have close xyEdges, so it is enough to calculate track-chip crossing
    // coordinates xCross,yCross,zCross for this central chipIDguess, although we are going to check also neighbours
    float t = 1e9, xCross, yCross;
    const auto& chipC = lad.chips[chipIDguess];
    if (mFieldON) {
      chipC.xyEdges.circleCrossParam(trcCircle, t);
    } else {
      chipC.xyEdges.lineCrossParam(trcLinPar, t);
    }
    chipC.xyEdges.eval(t, xCross, yCross);
    float dx = xCross - xCurr, dy = yCross - yCurr, dst2 = dx * dx + dy * dy, dst = sqrtf(dst2);
    // Z-step sign depends on radius decreasing or increasing during the propagation
    float zCross = seedC.getZ() + seedC.getTgl() * (dst2 < 2 * (dx * xCurr + dy * yCurr) ? dst : -dst);

    for (int ich = -1; ich < 2; ich++) {
      int chipID = chipIDguess + ich;

      if (chipID < 0 || chipID >= static_cast<int>(lad.chips.size())) {
        continue;
      }
      if (lad.chips[chipID].zRange.isOutside(zCross, mParams->nABSigmaZ * errZ)) {
        continue;
      }
      const auto& clRange = clView.chipRefs[lad.chips[chipID].id - clView.chipOffs];
      if (!clRange.getEntries()) {
        LOG(debug) << "No clusters in chip range";
        continue;
      }
      // track Y error in chip frame
      float errYcalp = errY * (csa * chipC.csAlp + sna * chipC.snAlp); // sigY_rotate(from alpha0 to alpha1) = sigY * cos(alpha1 - alpha0);
      float tolerZ = errZ * mParams->nABSigmaZ, tolerY = errYcalp * mParams->nABSigmaY;
      float yTrack = -xCross * chipC.snAlp + yCross * chipC.csAlp;                                           // track-chip crossing Y in chip frame
      if (!preselectChipClusters(chipSelClusters, clRange, clView, yTrack, zCross, tolerY, tolerZ)) {        // select candidate clusters for this chip
        LOG(debug) << "No compatible clusters found";
        continue;
      }
      o2::track::TrackParCov trcLC = seedC;

      if (!trcLC.rotate(chipC.alp) || !trcLC.propagateTo(chipC.xRef, propagator->getNominalBz())) {
        LOG(debug) << " failed to rotate to alpha=" << chipC.alp << " or prop to X=" << chipC.xRef;
        // trcLC.print();
        break; // the chips of the ladder are practically on the same X and alpha
      }

      for (auto clID : chipSelClusters) {
        const auto& cls = getITSCluster(clID);
        auto chi2 = trcLC.getPredictedChi2(cls);
        if (chi2 > mParams->cutABTrack2ClChi2) {
          continue;
        }
        auto& hyp = scratch.next.emplace_back(ABThreadScratch::Hyp{trcLC, parent.chi2 + chi2, (int)scratch.nodes.size()});
        hyp.trc.update(cls);
        scratch.nodes.emplace_back(ABThreadScratch::Node{clID, parent.node});
      }
    }
  }
}

//______________________________________________
int MatchTPCITS::findLaddersToCheckBOn(int ilr, int lad0, const o2::math_utils::CircleXYf_t& circle, float errYFrac,
                                       std::array<int, MatchTPCITS::MaxLadderCand>& lad2Check) const
{
  // check if ladder lad0 and at most +-MaxUpDnLadders around it are compatible with circular track of
  // r^2 = r2 and centered at xC,yC
  const auto& lr = mRGHelper.layers[ilr];
  int nacc = 0, jmp = 0;
  if (lr.ladders[lad0].xyEdges.seenByCircle(circle, errYFrac)) {
    lad2Check[nacc++] = lad0;
  }
  bool doUp = true, doDn = true;
  while ((doUp || doDn) && jmp++ < MaxUpDnLadders) {
    if (doUp) {
      int ldID = (lad0 + jmp) % lr.nLadders;
      if (lr.ladders[ldID].xyEdges.seenByCircle(circle, errYFrac)) {
        lad2Check[nacc++] = ldID;
      } else {
        doUp = false;
      }
    }
    if (doDn) {
      int ldID = lad0 - jmp;
      if (ldID < 0) {
        ldID += lr.nLadders;
      }
      if (lr.ladders[ldID].xyEdges.seenByCircle(circle, errYFrac)) {
        lad2Check[nacc++] = ldID;
      } else {
        doDn = false;
      }
    }
  }
  return nacc;
}

//______________________________________________
int MatchTPCITS::findLaddersToCheckBOff(int ilr, int lad0, const o2::math_utils::IntervalXYf_t& trcLinPar, float errYFrac,
                                        std::array<int, MatchTPCITS::MaxLadderCand>& lad2Check) const
{
  // check if ladder lad0 and at most +-MaxUpDnLadders around it are compatible with linear track

  const auto& lr = mRGHelper.layers[ilr];
  int nacc = 0, jmp = 0;
  if (lr.ladders[lad0].xyEdges.seenByLine(trcLinPar, errYFrac)) {
    lad2Check[nacc++] = lad0;
  }
  bool doUp = true, doDn = true;
  while ((doUp || doDn) && jmp++ < MaxUpDnLadders) {
    if (doUp) {
      int ldID = (lad0 + jmp) % lr.nLadders;
      if (lr.ladders[ldID].xyEdges.seenByLine(trcLinPar, errYFrac)) {
        lad2Check[nacc++] = ldID;
      } else {
        doUp = false;
      }
    }
    if (doDn) {
      int ldID = lad0 - jmp;
      if (ldID < 0) {
        ldID += lr.nLadders;
      }
      if (lr.ladders[ldID].xyEdges.seenByLine(trcLinPar, errYFrac)) {
        lad2Check[nacc++] = ldID;
      } else {
        doDn = false;
      }
    }
  }
  return nacc;
}

//______________________________________________
float MatchTPCITS::correctTPCTrack(o2::track::TrackParCov& trc, const TrackLocTPC& tTPC, const InteractionCandidate& cand) const
{
  // Correct the track copy trc of the working TPC track tTPC in continuous RO mode for the assumed interaction time
  // return extra uncertainty in Z due to the interaction time incertainty
  // TODO: at the moment, apply simple shift, but with Z-dependent calibration we may
  // need to do corrections on TPC cluster level and refit
  if (tTPC.constraint == TrackLocTPC::Constrained) {
    return 0.f;
  }
  float timeIC = cand.tBracket.mean();                                   // \mus
  float driftErr = cand.tBracket.delta() / std::sqrt(12.f) * mTPCVDrift; // sigma of uniform IC time distribution, in cm

  // we use this for refit, at the moment it is not done ...
  /*
  {
    float r = std::sqrt(trc.getX()*trc.getX() + trc.getY()*trc.getY());
    float chi2 = 0;
    bool res = refitTPCInward(trc, chi2, r, tTPC.sourceID(), timeIC );
    if (!res) {
      return -1;
    }
    float xTgt;
    auto propagator = o2::base::Propagator::Instance();
    if (!trc.getXatLabR(r, xTgt, propagator->getNominalBz(), o2::track::DirInward) ||
 !propagator->PropagateToXBxByBz(trc, xTgt, MaxSnp, 2., mUseMatCorrFlag)) {
      return -1;
    }
  }
  */
  // if interaction time precedes the initial assumption on t0 (i.e. timeIC < timeTrc),
  // the track actually was drifting longer, i.e. tracks should be shifted closer to the CE
  float dDrift = tTPC.getSignedDT(timeIC - tTPC.time0) * mTPCVDrift; // signed Z shift, as in prepareABSeeds

  // float zz = tTPC.getZ() + (tpcTrOrig.hasASideClustersOnly() ? dDrift : -dDrift);                                 // tmp
  // LOG(info) << "CorrTrack Z=" << trc.getZ() << " (zold= " << zz << ") at TIC= " << timeIC << " Ttr= " << tTPC.time0; // tmp

  // we use this w/o refit
  //
  {
    trc.setZ(tTPC.getZ() + dDrift);
  }
  //
  trc.setCov(trc.getSigmaZ2() + driftErr * driftErr, o2::track::kSigZ2);

  return driftErr;
}

//______________________________________________
void MatchTPCITS::setAlpideParam(const AlpParamITS* p)
{
  ///< derive all ITS ROF timings from the Alpide parameters. The per-layer arrays are always
  ///< filled for all NITSLayers, also when every layer shares the same ROF length and bias.
  if (!p) {
    LOG(fatal) << "ITS Alpide parameters pointer is null";
  }
  mAlpParams = p;
  constexpr float BCLenMUS = o2::constants::lhc::LHCBunchSpacingMUS;
  unsigned int maxNROFsPerOrbit = 0;
  mITSClockLayer = 0;
  for (int lr = 0; lr < NITSLayers; lr++) {
    mITSROFrameLengthInBC[lr] = p->getROFLengthInBC(lr);
    mITSROFrameLengthMUS[lr] = mITSROFrameLengthInBC[lr] * BCLenMUS;
    mITSROFrameLengthMUSInv[lr] = 1.f / mITSROFrameLengthMUS[lr];
    mITSTimeResMUS[lr] = mITSROFrameLengthMUS[lr] / std::sqrt(12.f);
    mITSTimeBiasInBC[lr] = p->getROFBiasInBC(lr);
    mITSTimeBiasMUS[lr] = mITSTimeBiasInBC[lr] * BCLenMUS;
    // the ITS tracks ROFRecords are defined by the layer with the largest number of ROFs per orbit,
    // see o2::its::ITSTrackingInterface (o2::its::ROFOverlapView::getClock()). If all layers have the
    // same timing, this is the layer 0.
    unsigned int nROFsPerOrbit = o2::constants::lhc::LHCMaxBunches / mITSROFrameLengthInBC[lr];
    if (nROFsPerOrbit > maxNROFsPerOrbit) {
      maxNROFsPerOrbit = nROFsPerOrbit;
      mITSClockLayer = lr;
    }
  }
  std::string rep;
  for (int lr = 0; lr < NITSLayers; lr++) {
    rep += fmt::format(" L{}:{}/{}", lr, mITSROFrameLengthInBC[lr], mITSTimeBiasInBC[lr]);
  }
  LOGP(info, "ITS continuous readout, per-layer ROFLength/Bias in BC:{} | clock layer {}", rep, mITSClockLayer);
}

//___________________________________________________________________
void MatchTPCITS::setBunchFilling(const o2::BunchFilling& bf)
{
  mBunchFilling = bf;
  // find closest (from above) filled bunch
  int minBC = bf.getFirstFilledBC(), maxBC = bf.getLastFilledBC();
  if (minBC < 0 && mUseBCFilling) {
    if (mUseBCFilling) {
      mUseBCFilling = false;
      LOG(warning) << "Disabling match validation by BunchFilling as no interacting bunches found";
    }
    return;
  }
  int bcAbove = minBC;
  for (int i = o2::constants::lhc::LHCMaxBunches; i--;) {
    if (bf.testBC(i)) {
      bcAbove = i;
    }
    mClosestBunchAbove[i] = bcAbove;
  }
  int bcBelow = maxBC;
  for (int i = 0; i < o2::constants::lhc::LHCMaxBunches; i++) {
    if (bf.testBC(i)) {
      bcBelow = i;
    }
    mClosestBunchBelow[i] = bcBelow;
  }
}

//___________________________________________________________________
MatchTPCITS::BracketIR MatchTPCITS::tBracket2IRBracket(const BracketF tbrange) const
{
  // convert time bracket to IR bracket
  o2::InteractionRecord irMin(mStartIR), irMax(mStartIR);
  if (tbrange.getMin() > 0) {
    irMin += o2::InteractionRecord(tbrange.getMin() * 1000.f); // time in ns is needed
  }
  irMax += o2::InteractionRecord(tbrange.getMax() * 1000.f);
  irMax++; // to account for rounding
  int bc = mClosestBunchAbove[irMin.bc];
  if (bc < irMin.bc) {
    irMin.orbit++;
  }
  irMin.bc = bc;
  bc = mClosestBunchBelow[irMax.bc];
  if (bc > irMax.bc) {
    if (irMax.orbit == 0) {
      bc = 0;
    } else {
      irMax.orbit--;
    }
  }
  irMax.bc = bc;
  return {irMin, irMax};
}

//______________________________________________
void MatchTPCITS::flagUsedITSClusters(const o2::its::TrackITS& track)
{
  // flag clusters used by this track
  int clEntry = track.getFirstClusterEntry();
  for (int icl = track.getNumberOfClusters(); icl--;) {
    const int clID = mITSTrackClusIdx[clEntry++]; // composed ID: (layer << o2::itsmft::ClusLayerShift) + index_in_layer
    auto& clStatus = mABClusterStatus[o2::itsmft::clusID2Layer(clID)];
    if (!clStatus.empty()) { // layers not used by the AfterBurner are not booked
      clStatus[o2::itsmft::clusID2Index(clID)] = MinusTen;
    }
  }
}

//__________________________________________________________
int MatchTPCITS::preselectChipClusters(std::vector<int>& clVecOut, const ClusRange& clRange, const ABLayerView& clView,
                                       float trackY, float trackZ, float tolerY, float tolerZ) const
{
  clVecOut.clear();
  int icID = clRange.getFirstEntry();
  for (int icl = clRange.getEntries(); icl--;) { // note: clusters within a chip are sorted in Z
    const auto& cls = clView.data[icID++];
    float dz = cls.z - trackZ;
    LOG(debug) << "cl" << icl << '/' << cls.id << " "
               << " dZ: " << dz << " [" << tolerZ << "| dY: " << trackY - cls.y << " [" << tolerY << "]";
    if (dz > tolerZ) {
      LOG(debug) << "Skip the rest since " << trackZ << " < " << cls.z << "\n";
      break;
    } else if (dz < -tolerZ) {
      LOG(debug) << "Skip cluster dz=" << dz << " Ztr=" << trackZ << " zCl=" << cls.z;
      continue;
    }
    if (fabs(trackY - cls.y) > tolerY) {
      LOG(debug) << "Skip cluster dy= " << trackY - cls.y << " Ytr=" << trackY << " yCl=" << cls.y;
      continue;
    }
    clVecOut.push_back(cls.id);
  }
  return clVecOut.size();
}

//__________________________________________________________
void MatchTPCITS::reportSizes(pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks,
                              pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs,
                              pmr::vector<int>& ABTrackletClusterIDs,
                              pmr::vector<o2::MCCompLabel>& matchLabels,
                              pmr::vector<o2::MCCompLabel>& ABTrackletLabels,
                              pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib)
{
  size_t sizTotShm = 0, capTotShm = 0, sizTot = 0, capTot = 0, siz = 0, cap = 0;
  {
    siz = matchedTracks.size() * sizeof(o2::dataformats::TrackTPCITS);
    cap = matchedTracks.capacity() * sizeof(o2::dataformats::TrackTPCITS);
    sizTotShm += siz;
    capTotShm += cap;
    LOGP(info, "Size SHM, matchedTracks         : size {:9} cap {:9}", siz, cap);
    //
    siz = ABTrackletRefs.size() * sizeof(o2::itsmft::TrkClusRef);
    cap = ABTrackletRefs.capacity() * sizeof(o2::itsmft::TrkClusRef);
    sizTotShm += siz;
    capTotShm += cap;
    LOGP(info, "Size SHM, ABTrackletRefs        : size {:9} cap {:9}", siz, cap);
    //
    siz = ABTrackletClusterIDs.size() * sizeof(int);
    cap = ABTrackletClusterIDs.capacity() * sizeof(int);
    sizTotShm += siz;
    capTotShm += cap;
    LOGP(info, "Size SHM, ABTrackletClusterIDs  : size {:9} cap {:9}", siz, cap);
    //
    siz = matchLabels.size() * sizeof(o2::MCCompLabel);
    cap = matchLabels.capacity() * sizeof(o2::MCCompLabel);
    sizTotShm += siz;
    capTotShm += cap;
    LOGP(info, "Size SHM, matchLabels           : size {:9} cap {:9}", siz, cap);
    //
    siz = ABTrackletLabels.size() * sizeof(o2::MCCompLabel);
    cap = ABTrackletLabels.capacity() * sizeof(o2::MCCompLabel);
    sizTotShm += siz;
    capTotShm += cap;
    LOGP(info, "Size SHM, ABTrackletLabels      : size {:9} cap {:9}", siz, cap);
    //
    siz = calib.size() * sizeof(o2::dataformats::Triplet<float, float, float>);
    cap = calib.capacity() * sizeof(o2::dataformats::Triplet<float, float, float>);
    sizTotShm += siz;
    capTotShm += cap;
    LOGP(info, "Size SHM, calib                 : size {:9} cap {:9}", siz, cap);
  }
  {
    siz = cap = 0;
    for (const auto& clusV : mITSClustersArray) {
      siz += clusV.size() * sizeof(ITSCluster);
      cap += clusV.capacity() * sizeof(ITSCluster);
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mITSClustersArray     : size {:9} cap {:9}", siz, cap);
    //
    siz = cap = 0;
    for (const auto& abClus : mABLayerClusters) {
      siz += abClus.sizeInternal();
      cap += abClus.capInternal();
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mABLayerClusters      : size {:9} cap {:9}", siz, cap);
    //
    siz = cap = 0;
    for (const auto& recs : mMatchRecordsSec) {
      siz += recs.size() * sizeof(MatchRecord);
      cap += recs.capacity() * sizeof(MatchRecord);
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mMatchRecordsSec      : size {:9} cap {:9}", siz, cap);
    //
    siz = mMatchRecords.size() * sizeof(MatchRecord);
    cap = mMatchRecords.capacity() * sizeof(MatchRecord);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mMatchRecords         : size {:9} cap {:9}", siz, cap);
    //
    siz = mMatchRecordsAll.size() * sizeof(MatchRecord);
    cap = mMatchRecordsAll.capacity() * sizeof(MatchRecord);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mMatchRecordsAll      : size {:9} cap {:9}", siz, cap);
    //
    siz = mTPCRefits.size() * sizeof(TPCRefit) + mTPCRefitFirst.size() * sizeof(int);
    cap = mTPCRefits.capacity() * sizeof(TPCRefit) + mTPCRefitFirst.capacity() * sizeof(int);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mTPCRefits            : size {:9} cap {:9}", siz, cap);
    //
    siz = mITSROFTimes.size() * sizeof(BracketF);
    cap = mITSROFTimes.capacity() * sizeof(BracketF);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mITSROFTimes          : size {:9} cap {:9}", siz, cap);
    //
    siz = mTPCWork.size() * sizeof(TrackLocTPC);
    cap = mTPCWork.capacity() * sizeof(TrackLocTPC);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mTPCWork              : size {:9} cap {:9}", siz, cap);
    //
    siz = mITSWork.size() * sizeof(TrackLocITS);
    cap = mITSWork.capacity() * sizeof(TrackLocITS);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mITSWork              : size {:9} cap {:9}", siz, cap);
    //
    siz = mWinnerChi2Refit.size() * sizeof(float);
    cap = mWinnerChi2Refit.capacity() * sizeof(float);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mWinnerChi2Refit      : size {:9} cap {:9}", siz, cap);
    //
    siz = mABSeeds.size() * sizeof(ABSeed);
    cap = mABSeeds.capacity() * sizeof(ABSeed);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mABSeeds              : size {:9} cap {:9}", siz, cap);
    //
    siz = mABSeedBases.size() * sizeof(ABSeedBase);
    cap = mABSeedBases.capacity() * sizeof(ABSeedBase);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mABSeedBases          : size {:9} cap {:9}", siz, cap);
    //
    siz = mABCandKeys.size() * sizeof(ABCandKey);
    cap = mABCandKeys.capacity() * sizeof(ABCandKey);
    for (const auto& thr : mABThreads) {
      siz += thr.cands.size() * sizeof(ABCandidate);
      cap += thr.cur.capacity() * sizeof(ABThreadScratch::Hyp) + thr.next.capacity() * sizeof(ABThreadScratch::Hyp) +
             thr.nodes.capacity() * sizeof(ABThreadScratch::Node) + thr.cands.capacity() * sizeof(ABCandidate) + thr.keys.capacity() * sizeof(std::pair<float, int>);
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mABCandKeys+threads   : size {:9} cap {:9}", siz, cap);
    //
    siz = mTPCABIndexCache.size() * sizeof(int);
    cap = mTPCABIndexCache.capacity() * sizeof(int);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mTPCABIndexCache      : size {:9} cap {:9}", siz, cap);
    //
    siz = mABWinners.size() * sizeof(ABCandKey);
    cap = mABWinners.capacity() * sizeof(ABCandKey);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mABWinners            : size {:9} cap {:9}", siz, cap);
    //
    siz = cap = 0;
    for (const auto& clStatus : mABClusterStatus) {
      siz += clStatus.size() * sizeof(int);
      cap += clStatus.capacity() * sizeof(int);
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mABClusterStatus   : size {:9} cap {:9}", siz, cap);
    //
    for (int is = 0; is < o2::constants::math::NSectors; is++) {
      siz += mTPCSectIndexCache[is].size() * sizeof(int);
      cap += mTPCSectIndexCache[is].capacity() * sizeof(int);
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mTPCSectIndexCache    : size {:9} cap {:9}", siz, cap);
    //
    for (int is = 0; is < o2::constants::math::NSectors; is++) {
      siz += mITSSectIndexCache[is].size() * sizeof(int);
      cap += mITSSectIndexCache[is].capacity() * sizeof(int);
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mITSSectIndexCache    : size {:9} cap {:9}", siz, cap);
    //
    for (int is = 0; is < o2::constants::math::NSectors; is++) {
      siz += mTPCTimeStart[is].size() * sizeof(int);
      cap += mTPCTimeStart[is].capacity() * sizeof(int);
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mTPCTimeStart         : size {:9} cap {:9}", siz, cap);
    //
    for (int is = 0; is < o2::constants::math::NSectors; is++) {
      siz += mITSTimeStart[is].size() * sizeof(int);
      cap += mITSTimeStart[is].capacity() * sizeof(int);
    }
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, mITSTimeStart         : size {:9} cap {:9}", siz, cap);
    //
    siz = mITSTrackROFContMapping.size() * sizeof(int);
    cap = mITSTrackROFContMapping.capacity() * sizeof(int);
    sizTot += siz;
    capTot += cap;
    LOGP(info, "Size RSS, ITSTrackROFContMapping: size {:9} cap {:9}", siz, cap);
  }
  LOGP(info, "TotalSizes/Capacities: SHM: {}/{}  Heap: {}/{}", sizTotShm, capTotShm, sizTot, capTot);
}

//__________________________________________________________
void MatchTPCITS::setNThreads(int n)
{
#ifdef WITH_OPENMP
  mNThreads = n > 0 ? n : 1;
#else
  LOG(warning) << "Multithreading is not supported, imposing single thread";
  mNThreads = 1;
#endif
}

//<<============================= AfterBurner for TPC-track / ITS cluster matching ===================<<

#ifdef _ALLOW_DEBUG_TREES_
//______________________________________________
void MatchTPCITS::setDebugFlag(UInt_t flag, bool on)
{
  ///< set debug stream flag
  if (on) {
    mDBGFlags |= flag;
  } else {
    mDBGFlags &= ~flag;
  }
}

//_________________________________________________________
void MatchTPCITS::dumpTPCOrig(bool acc, int tpcIndex)
{
  ///< fill debug tree for TPC original tracks (passing pT cut)
  mTimer[SWDBG].Start(false);
  const auto& tpcOrig = mTPCTracksArray[tpcIndex];
  uint8_t clSect = 0, clRow = 0, prevRow = 0xff, padFromEdge = -1;
  uint32_t clIdx = 0;
  int nshared = 0;
  std::array<bool, 152> shMap{};
  bool prevRawShared = false;
  for (int i = 0; i < tpcOrig.getNClusterReferences(); i++) {
    tpcOrig.getClusterReference(mTPCTrackClusIdx, i, clSect, clRow, clIdx);
    unsigned int absoluteIndex = mTPCClusterIdxStruct->clusterOffset[clSect][clRow] + clIdx;
    if (mTPCRefitterShMap[absoluteIndex] & o2::gpu::GPUTPCGMMergedTrackHit::flagShared) {
      if (!(prevRow == clRow && prevRawShared)) {
        nshared++;
      }
      prevRow = clRow;
      prevRawShared = true;
    }
  }
  const auto& clus = mTPCClusterIdxStruct->clusters[clSect][clRow][clIdx];
  padFromEdge = uint8_t(clus.getPad());
  if (padFromEdge > TPCGeometry.NPads(clRow) / 2) {
    padFromEdge = TPCGeometry.NPads(clRow) - 1 - padFromEdge;
  }
  int tb = tpcOrig.getTime0() * mNTPCOccBinLengthInv;
  float mltTPC = tb < 0 ? mTBinClOcc[0] : (tb >= mTBinClOcc.size() ? mTBinClOcc.back() : mTBinClOcc[tb]);
  (*mDBGOut) << "tpcOrig"
             << "tf=" << mTFCount
             << "index=" << tpcIndex
             << "acc=" << acc
             << "chi2TPC=" << tpcOrig.getChi2()
             << "nClus=" << tpcOrig.getNClusters()
             << "nShared=" << nshared
             << "time0=" << tpcOrig.getTime0()
             << "trc=" << ((o2::track::TrackParCov&)tpcOrig)
             << "minRow=" << clRow
             << "padFromEdge=" << padFromEdge
             << "multTPC=" << mltTPC;
  if (mMCTruthON) {
    (*mDBGOut) << "tpcOrig"
               << "tpcLbl=" << mTPCTrkLabels[tpcIndex];
  }
  (*mDBGOut) << "tpcOrig"
             << "\n";
  mTimer[SWDBG].Stop();
}

//_________________________________________________________
void MatchTPCITS::fillTPCITSmatchTree(int itsID, int tpcID, int rejFlag, float chi2, float tCorr)
{
  ///< fill debug tree for ITS TPC tracks matching check

  mTimer[SWDBG].Start(false);

  auto& trackITS = mITSWork[itsID];
  auto& trackTPC = mTPCWork[tpcID];
  if (chi2 < 0.) { // need to recalculate
    chi2 = getPredictedChi2NoZ(trackITS, trackTPC);
  }
  (*mDBGOut) << "match"
             << "tf=" << mTFCount << "chi2Match=" << chi2 << "its=" << trackITS << "tpc=" << trackTPC << "tcorr=" << tCorr;
  if (mMCTruthON) {
    (*mDBGOut) << "match"
               << "itsLbl=" << mITSLblWork[itsID] << "tpcLbl=" << mTPCLblWork[tpcID];
  }
  int tb = mTPCTracksArray[trackTPC.sourceID].getTime0() * mNTPCOccBinLengthInv;
  float mltTPC = tb < 0 ? mTBinClOcc[0] : (tb >= mTBinClOcc.size() ? mTBinClOcc.back() : mTBinClOcc[tb]);
  (*mDBGOut) << "match"
             << "rejFlag=" << rejFlag
             << "multTPC=" << mltTPC
             << "multITSTr=" << mITSTrackROFRec[trackITS.roFrame].getNEntries()
             << "multITSCl=" << mITSClusterROFRec[mRecoCont->getITSPerLayer() ? mITSClockLayer : 0][trackITS.roFrame].getNEntries()
             << "\n";

  mTimer[SWDBG].Stop();
}

//______________________________________________
void MatchTPCITS::dumpWinnerMatches()
{
  ///< write winner matches into debug tree

  mTimer[SWDBG].Start(false);

  LOG(info) << "Dumping debug tree for winner matches";
  for (int iits = 0; iits < int(mITSWork.size()); iits++) {
    auto& tITS = mITSWork[iits];
    if (isDisabledITS(tITS)) {
      continue;
    }
    auto& itsMatchRec = mMatchRecords[tITS.matchID];
    int itpc = itsMatchRec.tpcID;
    auto& tTPC = mTPCWork[itpc];

    (*mDBGOut) << "matchWin"
               << "tf=" << mTFCount << "chi2Match=" << itsMatchRec.chi2 << "chi2Refit=" << mWinnerChi2Refit[iits] << "its=" << tITS << "tpc=" << tTPC;

    if (mMCTruthON) {
      (*mDBGOut) << "matchWin"
                 << "itsLbl=" << mITSLblWork[iits] << "tpcLbl=" << mTPCLblWork[itpc];
    }
    int tb = mTPCTracksArray[tTPC.sourceID].getTime0() * mNTPCOccBinLengthInv;
    float mltTPC = tb < 0 ? mTBinClOcc[0] : (tb >= mTBinClOcc.size() ? mTBinClOcc.back() : mTBinClOcc[tb]);
    (*mDBGOut) << "matchWin"
               << "multTPC=" << mltTPC
               << "multITSTr=" << mITSTrackROFRec[tITS.roFrame].getNEntries()
               << "multITSCl=" << mITSClusterROFRec[mRecoCont->getITSPerLayer() ? mITSClockLayer : 0][tITS.roFrame].getNEntries()
               << "\n";
  }
  mTimer[SWDBG].Stop();
}

#endif

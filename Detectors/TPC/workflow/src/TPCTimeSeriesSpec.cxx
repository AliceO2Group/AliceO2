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

/// \file TPCTimeSeriesSpec.cxx
/// \brief device for time series
/// \author Matthias Kleiner <mkleiner@ikf.uni-frankfurt.de>
/// \date Aug 20, 2023

#include "Framework/Task.h"
#include "Framework/Logger.h"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/DataProcessorSpec.h"
#include "Framework/ControlService.h"
#include "Framework/CCDBParamSpec.h"
#include "TPCWorkflow/ProcessingHelpers.h"
#include "TPCBase/Mapper.h"
#include "DetectorsBase/GRPGeomHelper.h"
#include "TPCWorkflow/TPCTimeSeriesSpec.h"
#include "DetectorsBase/TFIDInfoHelper.h"
#include "DetectorsBase/Propagator.h"
#include "TPCCalibration/RobustAverage.h"
#include "DetectorsCalibration/IntegratedClusterCalibrator.h"
#include "CommonUtils/TreeStreamRedirector.h"
#include "MathUtils/Tsallis.h"
#include "MathUtils/Utils.h"
#include "ReconstructionDataFormats/TrackTPCITS.h"
#include "ReconstructionDataFormats/PrimaryVertex.h"
#include "ReconstructionDataFormats/VtxTrackIndex.h"
#include "ReconstructionDataFormats/VtxTrackRef.h"
#include "TPCBase/ParameterElectronics.h"
#include "TPCCalibration/VDriftHelper.h"
#include "DataFormatsGlobalTracking/RecoContainer.h"
#include <random>
#include <chrono>
#include "DataFormatsTPC/PIDResponse.h"
#include "DataFormatsITS/TrackITS.h"
#include "DataFormatsTRD/TrackTRD.h"
#include "DataFormatsTRD/Tracklet64.h"
#include "DataFormatsTRD/CalibratedTracklet.h"
#include "DataFormatsTRD/TriggerRecord.h"
#include "CommonConstants/LHCConstants.h"
#include "TROOT.h"
#include "ReconstructionDataFormats/MatchInfoTOF.h"
#include "DataFormatsTOF/Cluster.h"
#include "DataFormatsFT0/RecPoints.h"
#include "TPCCalibration/PressureTemperatureHelper.h"
#include "TPCBaseRecSim/CDBTypes.h"
#include "TPCCalibration/SectorEdgeFluctuations.h"

using namespace o2::globaltracking;
using GTrackID = o2::dataformats::GlobalTrackID;
using TrkSrc = o2::dataformats::VtxTrackIndex::Source;
using DetID = o2::detectors::DetID;
using namespace o2::framework;

namespace o2
{
namespace tpc
{

class TPCTimeSeries : public Task
{
 public:
  /// D2: per-track TRD tracklet lookup data
  struct TRDTrackletData {
    uint8_t trdPattern = 0;
    uint8_t nTRDTracklets = 0;
    int trackletIndices[6] = {-1, -1, -1, -1, -1, -1};
    o2::track::TrackParCov trdTrackParCov; // TRD track state for propagation to the common local X = 275 cm plane
    bool hasTRDTrackPar = false;
  };

  /// Chi2 match in bending plane (Y, Snp, Q2Pt) — 3 DOF
  /// Both tracks must be at the same X and alpha.
  /// Returns -1 if covariance matrix is singular.
  static float chi2Match_Phi(const o2::track::TrackParCov& trk1, const o2::track::TrackParCov& trk2)
  {
    float d0 = trk1.getY() - trk2.getY();
    float d1 = trk1.getSnp() - trk2.getSnp();
    float d2 = trk1.getQ2Pt() - trk2.getQ2Pt();
    // Combined covariance C = C1 + C2
    float c00 = trk1.getSigmaY2() + trk2.getSigmaY2();
    float c01 = trk1.getSigmaSnpY() + trk2.getSigmaSnpY();
    float c02 = trk1.getSigma1PtY() + trk2.getSigma1PtY();
    float c11 = trk1.getSigmaSnp2() + trk2.getSigmaSnp2();
    float c12 = trk1.getSigma1PtSnp() + trk2.getSigma1PtSnp();
    float c22 = trk1.getSigma1Pt2() + trk2.getSigma1Pt2();
    float det = c00 * (c11 * c22 - c12 * c12) - c01 * (c01 * c22 - c12 * c02) + c02 * (c01 * c12 - c11 * c02);
    if (std::abs(det) < 1e-30f) {
      return -1.f;
    }
    float detInv = 1.f / det;
    float i00 = (c11 * c22 - c12 * c12) * detInv;
    float i01 = (c02 * c12 - c01 * c22) * detInv;
    float i02 = (c01 * c12 - c02 * c11) * detInv;
    float i11 = (c00 * c22 - c02 * c02) * detInv;
    float i12 = (c01 * c02 - c00 * c12) * detInv;
    float i22 = (c00 * c11 - c01 * c01) * detInv;
    return d0 * (i00 * d0 + i01 * d1 + i02 * d2) + d1 * (i01 * d0 + i11 * d1 + i12 * d2) + d2 * (i02 * d0 + i12 * d1 + i22 * d2);
  }

  /// Chi2 match in non-bending plane (Z, Tgl) — 2 DOF
  /// Both tracks must be at the same X and alpha.
  /// Returns -1 if covariance matrix is singular.
  static float chi2Match_Z(const o2::track::TrackParCov& trk1, const o2::track::TrackParCov& trk2)
  {
    float d0 = trk1.getZ() - trk2.getZ();
    float d1 = trk1.getTgl() - trk2.getTgl();
    float c00 = trk1.getSigmaZ2() + trk2.getSigmaZ2();
    float c01 = trk1.getSigmaTglZ() + trk2.getSigmaTglZ();
    float c11 = trk1.getSigmaTgl2() + trk2.getSigmaTgl2();
    float det = c00 * c11 - c01 * c01;
    if (std::abs(det) < 1e-30f) {
      return -1.f;
    }
    float detInv = 1.f / det;
    return (d0 * d0 * c11 - 2.f * d0 * d1 * c01 + d1 * d1 * c00) * detInv;
  }

  /// \constructor
  TPCTimeSeries(std::shared_ptr<o2::base::GRPGeomRequest> req, const bool disableWriter, const o2::base::Propagator::MatCorrType matType, const bool enableUnbinnedWriter, const bool tpcOnly, std::shared_ptr<o2::globaltracking::DataRequest> dr) : mCCDBRequest(req), mDisableWriter(disableWriter), mMatType(matType), mUnbinnedWriter(enableUnbinnedWriter), mTPCOnly(tpcOnly), mDataRequest(dr) {};

  void init(framework::InitContext& ic) final
  {
    o2::base::GRPGeomHelper::instance().setRequest(mCCDBRequest);
    mNMaxTracks = ic.options().get<int>("max-tracks");
    mMinMom = ic.options().get<float>("min-momentum");
    mMinNCl = ic.options().get<int>("min-cluster");
    mMaxTgl = ic.options().get<float>("max-tgl");
    mMaxQPt = ic.options().get<float>("max-qPt");
    mCoarseStep = ic.options().get<float>("coarse-step");
    mFineStep = ic.options().get<float>("fine-step");
    mCutDCA = ic.options().get<float>("cut-DCA-median");
    mCutRMS = ic.options().get<float>("cut-DCA-RMS");
    mRefXSec = ic.options().get<float>("refX-for-sector");
    mTglBins = ic.options().get<int>("tgl-bins");
    mPhiBins = ic.options().get<int>("phi-bins");
    mQPtBins = ic.options().get<int>("qPt-bins");
    mNThreads = ic.options().get<int>("threads");
    maxITSTPCDCAr = ic.options().get<float>("max-ITS-TPC-DCAr");
    maxITSTPCDCAz = ic.options().get<float>("max-ITS-TPC-DCAz");
    maxITSTPCDCAr_comb = ic.options().get<float>("max-ITS-TPC-DCAr_comb");
    maxITSTPCDCAz_comb = ic.options().get<float>("max-ITS-TPC-DCAz_comb");
    mTimeWindowMUS = ic.options().get<float>("time-window-mult-mus");
    mMIPdEdx = ic.options().get<float>("MIP-dedx");
    mMaxSnp = ic.options().get<float>("max-snp");
    mXCoarse = ic.options().get<float>("mX-coarse");
    mSqrt = ic.options().get<float>("sqrts");
    mMultBins = ic.options().get<int>("mult-bins");
    mMultMax = ic.options().get<int>("mult-max");
    mMinTracksPerVertex = ic.options().get<int>("min-tracks-per-vertex");
    mMaxdEdxRatio = ic.options().get<float>("max-dedx-ratio");
    mMaxdEdxRegionRatio = ic.options().get<float>("max-dedx-region-ratio");
    mSamplingFactor = ic.options().get<float>("sampling-factor");
    mSampleTsallis = ic.options().get<bool>("sample-unbinned-tsallis");
    mXOuterMatching = ic.options().get<float>("refX-for-outer-ITS");
    mUseMinBiasTrigger = !ic.options().get<bool>("disable-min-bias-trigger");
    mMaxOccupancyHistBins = ic.options().get<int>("max-occupancy-bins");
    mStoreFullTrackPar = ic.options().get<bool>("store-full-trackpar");

    if (mUnbinnedWriter) {
      for (int iThread = 0; iThread < mNThreads; ++iThread) {
        mGenerator.emplace_back(std::mt19937(std::random_device{}()));
      }
    }
    mBufferVals.resize(mNThreads);
    mBufferDCA.setBinning(mPhiBins, mTglBins, mQPtBins, mMultBins, mMaxTgl, mMaxQPt, mMultMax);
    if (mUnbinnedWriter) {
      std::string outfile = ic.options().get<std::string>("out-file-unbinned");
      if (mNThreads > 1) {
        ROOT::EnableThreadSafety();
      }
      mStreamer.resize(mNThreads);
      for (int iThread = 0; iThread < mNThreads; ++iThread) {
        std::string outfileThr = outfile;
        outfileThr.replace(outfileThr.length() - 5, outfileThr.length(), fmt::format("_{}.root", iThread));
        LOGP(info, "Writing unbinned data to: {}", outfileThr);
        mStreamer[iThread] = std::make_unique<o2::utils::TreeStreamRedirector>(outfileThr.data(), "recreate");
      }
    }
  }

  void run(ProcessingContext& pc) final
  {
    o2::base::GRPGeomHelper::instance().checkUpdates(pc);
    // run-level TRD readout flag from GRPECS (unbinned output only): 1 = TRD in readout, 0 = not in readout,
    // 255 = unknown (defensive: GRPECS is requested only with the unbinned writer)
    mTRDInReadout = 255;
    if (mUnbinnedWriter) {
      const auto* grpecs = o2::base::GRPGeomHelper::instance().getGRPECS();
      mTRDInReadout = grpecs ? static_cast<uint8_t>(grpecs->isDetReadOut(DetID::TRD) ? 1 : 0) : static_cast<uint8_t>(255);
    }
    mTPCVDriftHelper.extractCCDBInputs(pc);
    mPTHelper.extractCCDBInputs(pc);
    if (mTPCVDriftHelper.isUpdated()) {
      mTPCVDriftHelper.acknowledgeUpdate();
      mVDrift = mTPCVDriftHelper.getVDriftObject().getVDrift();
      LOGP(info, "Updated reference drift velocity to: {}", mVDrift);
    }
    pc.inputs().get<TTree*>("tpcSecFlucInfo");
    mBufferDCA.mVDrift = mVDrift;

    const int nBins = getNBins();

    mTimeMS = o2::base::GRPGeomHelper::instance().getOrbitResetTimeMS() + processing_helpers::getFirstTForbit(pc) * o2::constants::lhc::LHCOrbitMUS / 1000;
    mRun = processing_helpers::getRunNumber(pc);
    mBufferDCA.mSecEdgeFlucCorr = mSecEdgeFlucInfo.getSectorsAtTime(mRun, static_cast<long>(mTimeMS));
    mBufferDCA.mSecEdgeFlucCorrLower = mSecEdgeFlucInfo.getSectorsAtTime(mRun, static_cast<long>(mTimeMS), true);
    mBufferDCA.mTemperature = mPTHelper.getMeanTemperature(mTimeMS);
    mBufferDCA.mPressure = mPTHelper.getPressure(mTimeMS);

    // init only once
    if (mAvgADCAr.size() != nBins) {
      mBufferDCA.resize(nBins);
      mAvgADCAr.resize(nBins);
      mAvgCDCAr.resize(nBins);
      mAvgADCAz.resize(nBins);
      mAvgCDCAz.resize(nBins);
      mAvgMeffA.resize(nBins);
      mAvgMeffC.resize(nBins);
      mAvgChi2MatchA.resize(nBins);
      mAvgChi2MatchC.resize(nBins);
      mMIPdEdxRatioQMaxA.resize(nBins);
      mMIPdEdxRatioQMaxC.resize(nBins);
      mMIPdEdxRatioQTotA.resize(nBins);
      mMIPdEdxRatioQTotC.resize(nBins);
      mTPCChi2A.resize(nBins);
      mTPCChi2C.resize(nBins);
      mTPCNClA.resize(nBins);
      mTPCNClC.resize(nBins);
      mLogdEdxQTotA.resize(nBins);
      mLogdEdxQTotC.resize(nBins);
      mLogdEdxQMaxA.resize(nBins);
      mLogdEdxQMaxC.resize(nBins);
      mITSPropertiesA.resize(nBins);
      mITSPropertiesC.resize(nBins);
      mITSTPCDeltaPA.resize(nBins);
      mITSTPCDeltaPC.resize(nBins);
      mSigmaYZA.resize(nBins);
      mSigmaYZC.resize(nBins);
    }

    RecoContainer recoData;
    recoData.collectData(pc, *mDataRequest.get());

    // getting tracks
    auto tracksTPC = recoData.getTPCTracks();
    auto tracksITSTPC = mTPCOnly ? gsl::span<o2::dataformats::TrackTPCITS>() : recoData.getTPCITSTracks();
    auto tracksITS = mTPCOnly ? gsl::span<o2::its::TrackITS>() : recoData.getITSTracks();

    // getting the vertices
    auto vertices = mTPCOnly ? gsl::span<o2::dataformats::PrimaryVertex>() : recoData.getPrimaryVertices();
    auto primMatchedTracks = mTPCOnly ? gsl::span<o2::dataformats::VtxTrackIndex>() : recoData.getPrimaryVertexMatchedTracks();     // Global ID's for associated tracks
    auto primMatchedTracksRef = mTPCOnly ? gsl::span<o2::dataformats::VtxTrackRef>() : recoData.getPrimaryVertexMatchedTrackRefs(); // references from vertex to these track IDs

    // get occupancy map
    mBufferDCA.mOccupancyMapTPC = std::vector<unsigned int>(recoData.occupancyMapTPC.begin(), recoData.occupancyMapTPC.end());
    if (mBufferDCA.mOccupancyMapTPC.size() > mMaxOccupancyHistBins) {
      mBufferDCA.mOccupancyMapTPC.resize(mMaxOccupancyHistBins);
    }

    // TOF clusters
    const auto& tofClusters = mTPCOnly ? gsl::span<o2::tof::Cluster>() : recoData.getTOFClusters();

    LOGP(info, "Processing {} vertices, {} primary matched vertices, {} TPC tracks, {} ITS tracks, {} ITS-TPC tracks, {} TOF clusters", vertices.size(), primMatchedTracks.size(), tracksTPC.size(), tracksITS.size(), tracksITSTPC.size(), tofClusters.size());

    // calculate mean vertex, RMS and count vertices
    auto indicesITSTPC_vtx = processVertices(vertices, primMatchedTracks, primMatchedTracksRef, recoData);

    // storing indices to ITS-TPC tracks and vertex ID for tpc track
    std::unordered_map<unsigned int, std::array<int, 2>> indicesITSTPC; // TPC track index -> ITS-TPC track index, vertex ID
    // loop over all ITS-TPC tracks
    for (int i = 0; i < tracksITSTPC.size(); ++i) {
      auto it = indicesITSTPC_vtx.find(i);
      // check if ITS-TPC track has attached vertex
      const auto idxVtx = (it != indicesITSTPC_vtx.end()) ? (it->second) : -1;
      // store TPC index and ITS-TPC+vertex index
      indicesITSTPC[tracksITSTPC[i].getRefTPC().getIndex()] = {i, idxVtx};
    }

    std::vector<std::tuple<int, float, float, o2::track::TrackLTIntegral, double, float, unsigned int, unsigned short>> idxTPCTrackToTOFCluster; // store for each tpc track index the index to the TOF cluster

    // get matches to TOF in case skimmed data is produced
    if (mUnbinnedWriter) {
      //   getLTIntegralOut(), ///< L,TOF integral calculated during the propagation
      //  getSignal()  mSignal = 0.0;              ///< TOF time in ps
      o2::track::TrackLTIntegral defLT;
      idxTPCTrackToTOFCluster = std::vector<std::tuple<int, float, float, o2::track::TrackLTIntegral, double, float, unsigned int, unsigned short>>(tracksTPC.size(), {-1, -999, -999, defLT, 0, 0, 0, 0});
      const std::vector<gsl::span<const o2::dataformats::MatchInfoTOF>> tofMatches{recoData.getTPCTOFMatches(), recoData.getTPCTRDTOFMatches(), recoData.getITSTPCTOFMatches(), recoData.getITSTPCTRDTOFMatches()};

      const auto& ft0rec = recoData.getFT0RecPoints();
      // fill available FT0-AC event times vs BClong
      std::map<ULong64_t, short> t0array;
      for (const auto& t0 : ft0rec) {
        if (!(t0.isValidTime(1) && t0.isValidTime(2))) { // skip if !(A & C)
          continue;
        }

        auto bclong = t0.mIntRecord.differenceInBC(recoData.startIR);
        if (t0array.find(bclong) == t0array.end()) { // add if it doesn't exist
          t0array.emplace(std::make_pair(bclong, t0.getCollisionTime(0)));
        }
      }

      static const double BC_TIME_INPS_INV = 1E-3 / o2::constants::lhc::LHCBunchSpacingNS;

      // loop over ITS-TPC-TRD-TOF and ITS-TPC-TOF tracks an store for each ITS-TPC track the TOF track index
      for (const auto& tofMatch : tofMatches) {
        for (const auto& tpctofmatch : tofMatch) {
          auto refTPC = recoData.getTPCContributorGID(tpctofmatch.getTrackRef());
          if (refTPC.isIndexSet()) {
            o2::track::TrackLTIntegral ltIntegral = tpctofmatch.getLTIntegralOut();
            ULong64_t bclongtof = (tpctofmatch.getSignal() - 10000) * BC_TIME_INPS_INV;
            double t0 = 0; // bclongtof * o2::constants::lhc::LHCBunchSpacingNS * 1E3; // if you want to subtract also the BC uncomment this part (-> tofsignal can be a float)
            unsigned int mask = 0;
            if (!(t0array.find(bclongtof) == t0array.end())) { // subtract FT0-AC if it exists in the same BC
              t0 += t0array.find(bclongtof)->second;
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::hasT0sameBC; // 8th bit if FT0-AC in same BC
            }

            double signal = tpctofmatch.getSignal() - t0;
            float deltaT = tpctofmatch.getDeltaT();

            float dy = tpctofmatch.getDYatTOF(); // residual orthogonal to the strip (it should be close to zero)
            bool isMultiHitZ = tpctofmatch.getHitPatternUpDown();
            bool isMultiHitX = tpctofmatch.getHitPatternLeftRight();
            bool isMultiStripMatch = tpctofmatch.getChi2() < 1E-9;
            float chi2 = tpctofmatch.getChi2();
            bool hasT0_1BCbefore = (t0array.find(bclongtof - 1) != t0array.end());
            bool hasT0_2BCbefore = (t0array.find(bclongtof - 2) != t0array.end());

            if (isMultiHitX) { // 1nd bit on if multiple hits along X
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::isMultiHitX;
            }
            if (isMultiHitZ) { // 2nd bit on if multiple hits along Z
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::isMultiHitZ;
            }
            if (fabs(dy) > 0.5) { // 3rd bit on if Y-residual too large
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::badDy;
            }
            if (isMultiStripMatch) { // 4th bit on if two strips fired
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::isMultiStrip;
            }
            if (chi2 > 1E-4) { // 5th bit on if chi2 > 1E-4 -> not inside the pad
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::isNotInPad;
            }
            if (chi2 > 3) { // 6th bit on if chi2 > 3
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::chiGT3;
            }
            if (chi2 > 5) { // 7th bit on if chi2 > 5
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::chiGT5;
            }
            if (hasT0_1BCbefore) { // 9th bit if FT0-AC also BC before
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::hasT0_1BCbefore;
            }
            if (hasT0_2BCbefore) { // 10th bit if FT0-AC also 2BCs before
              mask |= o2::dataformats::MatchInfoTOF::QualityFlags::hasT0_1BCbefore;
            }

            idxTPCTrackToTOFCluster[refTPC] = {tpctofmatch.getIdxTOFCl(), tpctofmatch.getDXatTOF(), tpctofmatch.getDZatTOF(), ltIntegral, signal, deltaT, mask, tpctofmatch.getChannel() % 8736};
          }
        }
      }
    }

    // find nearest vertex of tracks which have no vertex assigned
    findNearesVertex(tracksTPC, vertices);

    // D2: build TPC track index → TRD tracklet data map (for unbinned output)
    // For each TPC track that has a TRD match, store the TrackTRD tracklet indices
    std::unordered_map<unsigned int, TRDTrackletData> tpcToTRDMap;
    auto trdTracklets = (mTPCOnly || !recoData.inputsTRD) ? gsl::span<const o2::trd::Tracklet64>() : recoData.getTRDTracklets();
    auto trdCalibTracklets = (mTPCOnly || !recoData.inputsTRD) ? gsl::span<const o2::trd::CalibratedTracklet>() : recoData.getTRDCalibratedTracklets();

    // TRD-triggered BCs of this TF: TRD is read out only at these BCs. Built once per TF; per entry only the triggers closest
    // to the collision are stored (trdTrigDBCBefore/After). Records with bc >= LHCMaxBunches are dropped, as in the AOD producer.
    mTRDTrigBCs.clear();
    mTRDTrigBCsInTF.clear();
    if (mUnbinnedWriter && !mTPCOnly && recoData.inputsTRD) {
      const auto trdTrig = recoData.getTRDTriggerRecords();
      mTRDTrigBCs.reserve(trdTrig.size());
      for (const auto& trg : trdTrig) {
        if (trg.getBCData().bc < o2::constants::lhc::LHCMaxBunches) {
          mTRDTrigBCs.push_back(trg.getBCData());
        }
      }
      std::sort(mTRDTrigBCs.begin(), mTRDTrigBCs.end());
    }
    if (mUnbinnedWriter && !mTPCOnly) {
      // scan ITS-TPC-TRD tracks
      auto itstpctrdTracks = recoData.getITSTPCTRDTracks<o2::trd::TrackTRD>();
      for (unsigned int ig = 0; ig < itstpctrdTracks.size(); ++ig) {
        auto gid = GTrackID(ig, GTrackID::ITSTPCTRD);
        auto refTPC = recoData.getTPCContributorGID(gid);
        if (!refTPC.isIndexSet()) {
          continue;
        }
        auto refTRD = recoData.getSingleDetectorRefs(gid)[GTrackID::TRD];
        if (!refTRD.isIndexSet()) {
          continue;
        }
        const auto& trdTrack = recoData.getTrack<o2::trd::TrackTRD>(refTRD);
        TRDTrackletData trdData;
        for (int iLay = 0; iLay < 6; ++iLay) {
          auto trkltId = trdTrack.getTrackletIndex(iLay);
          if (trkltId >= 0) {
            trdData.trdPattern |= (1 << iLay);
            trdData.nTRDTracklets++;
            trdData.trackletIndices[iLay] = trkltId;
          }
        }
        // TRD-out: outer state of the ITS-TPC-TRD track (outward refit through ITS, TPC and TRD, at the outermost TRD layer).
        // The base state of TrackTRD is the inward refit, which ends at the innermost ITS cluster.
        trdData.trdTrackParCov = recoData.getTrackParamOut(gid);
        trdData.hasTRDTrackPar = true;
        tpcToTRDMap[refTPC] = trdData;
      }
    }

    // getting cluster references for cluster bitmask
    if (mUnbinnedWriter) {
      mTPCTrackClIdx = pc.inputs().get<gsl::span<o2::tpc::TPCClRefElem>>("trackTPCClRefs");
      mFirstTFOrbit = processing_helpers::getFirstTForbit(pc);
      // TRD-triggered BCs as BC numbers from the TF start (orbit mFirstTFOrbit, bc 0), in the order of mTRDTrigBCs (sorted)
      const o2::InteractionRecord irTFStart(0, mFirstTFOrbit);
      mTRDTrigBCsInTF.reserve(mTRDTrigBCs.size());
      for (const auto& ir : mTRDTrigBCs) {
        mTRDTrigBCsInTF.push_back(static_cast<int>(ir.differenceInBC(irTFStart)));
      }
    }

    // get local multiplicity - count neighbouring tracks
    findNNeighbourTracks(tracksTPC);

    // reset buffers
    for (int i = 0; i < nBins; ++i) {
      for (int type = 0; type < mAvgADCAr[i].size(); ++type) {
        mAvgADCAr[i][type].clear();
        mAvgCDCAr[i][type].clear();
        mAvgADCAz[i][type].clear();
        mAvgCDCAz[i][type].clear();
      }
      for (int type = 0; type < mMIPdEdxRatioQMaxA[i].size(); ++type) {
        mMIPdEdxRatioQMaxA[i][type].clear();
        mMIPdEdxRatioQMaxC[i][type].clear();
        mMIPdEdxRatioQTotA[i][type].clear();
        mMIPdEdxRatioQTotC[i][type].clear();
        mTPCChi2A[i][type].clear();
        mTPCChi2C[i][type].clear();
        mTPCNClA[i][type].clear();
        mTPCNClC[i][type].clear();
        mMIPdEdxRatioQMaxA[i][type].setUseWeights(false);
        mMIPdEdxRatioQMaxC[i][type].setUseWeights(false);
        mMIPdEdxRatioQTotA[i][type].setUseWeights(false);
        mMIPdEdxRatioQTotC[i][type].setUseWeights(false);
        mTPCChi2A[i][type].setUseWeights(false);
        mTPCChi2C[i][type].setUseWeights(false);
        mTPCNClA[i][type].setUseWeights(false);
        mTPCNClC[i][type].setUseWeights(false);
      }
      for (int type = 0; type < mLogdEdxQTotA[i].size(); ++type) {
        mLogdEdxQTotA[i][type].clear();
        mLogdEdxQTotC[i][type].clear();
        mLogdEdxQMaxA[i][type].clear();
        mLogdEdxQMaxC[i][type].clear();
        mLogdEdxQTotA[i][type].setUseWeights(false);
        mLogdEdxQTotC[i][type].setUseWeights(false);
        mLogdEdxQMaxA[i][type].setUseWeights(false);
        mLogdEdxQMaxC[i][type].setUseWeights(false);
      }
      for (int j = 0; j < mITSPropertiesA[i].size(); ++j) {
        mITSPropertiesA[i][j].clear();
        mITSPropertiesC[i][j].clear();
        mITSPropertiesA[i][j].setUseWeights(false);
        mITSPropertiesC[i][j].setUseWeights(false);
      }

      for (int j = 0; j < mITSTPCDeltaPA[i].size(); ++j) {
        mITSTPCDeltaPA[i][j].clear();
        mITSTPCDeltaPC[i][j].clear();
        mITSTPCDeltaPA[i][j].setUseWeights(false);
        mITSTPCDeltaPC[i][j].setUseWeights(false);
      }

      for (int j = 0; j < mSigmaYZA[i].size(); ++j) {
        mSigmaYZA[i][j].clear();
        mSigmaYZC[i][j].clear();
        mSigmaYZA[i][j].setUseWeights(false);
        mSigmaYZC[i][j].setUseWeights(false);
      }

      for (int j = 0; j < mAvgMeffA[i].size(); ++j) {
        mAvgMeffA[i][j].clear();
        mAvgMeffC[i][j].clear();
        mAvgChi2MatchA[i][j].clear();
        mAvgChi2MatchC[i][j].clear();
        mAvgMeffA[i][j].setUseWeights(false);
        mAvgMeffC[i][j].setUseWeights(false);
        mAvgChi2MatchA[i][j].setUseWeights(false);
        mAvgChi2MatchC[i][j].setUseWeights(false);
      }
    }

    for (int i = 0; i < mNThreads; ++i) {
      mBufferVals[i].front().clear();
      mBufferVals[i].back().clear();
    }

    // define number of tracks which are used
    const auto nTracks = tracksTPC.size();
    const size_t loopEnd = (mNMaxTracks < 0) ? nTracks : ((mNMaxTracks > nTracks) ? nTracks : size_t(mNMaxTracks));

    // reserve memory
    for (int i = 0; i < nBins; ++i) {
      const int lastIdxPhi = mBufferDCA.mTSTPC.getIndexPhi(mPhiBins);
      const int lastIdxTgl = mBufferDCA.mTSTPC.getIndexTgl(mTglBins);
      const int lastIdxQPt = mBufferDCA.mTSTPC.getIndexqPt(mQPtBins);
      const int lastIdxMult = mBufferDCA.mTSTPC.getIndexMult(mMultBins);
      const int firstIdx = mBufferDCA.mTSTPC.getIndexInt();
      int resMem = 0;
      if (i < lastIdxPhi) {
        resMem = loopEnd / mPhiBins;
      } else if (i < lastIdxTgl) {
        resMem = loopEnd / mTglBins;
      } else if (i < lastIdxQPt) {
        resMem = loopEnd / mQPtBins;
      } else if (i < lastIdxMult) {
        resMem = loopEnd / mMultBins;
      } else {
        resMem = loopEnd;
      }
      // Divide by 2 for A-C-side
      resMem /= 2;
      for (int type = 0; type < mAvgADCAr[i].size(); ++type) {
        mAvgADCAr[i][type].reserve(resMem);
        mAvgCDCAr[i][type].reserve(resMem);
        mAvgADCAz[i][type].reserve(resMem);
        mAvgCDCAz[i][type].reserve(resMem);
      }
      for (int type = 0; type < mMIPdEdxRatioQMaxA[i].size(); ++type) {
        mMIPdEdxRatioQMaxA[i][type].reserve(resMem);
        mMIPdEdxRatioQMaxC[i][type].reserve(resMem);
        mMIPdEdxRatioQTotA[i][type].reserve(resMem);
        mMIPdEdxRatioQTotC[i][type].reserve(resMem);
        mTPCChi2A[i][type].reserve(resMem);
        mTPCChi2C[i][type].reserve(resMem);
        mTPCNClA[i][type].reserve(resMem);
        mTPCNClC[i][type].reserve(resMem);
      }
      for (int j = 0; j < mAvgMeffA[i].size(); ++j) {
        mAvgMeffA[i][j].reserve(resMem);
        mAvgMeffC[i][j].reserve(resMem);
        mAvgChi2MatchA[i][j].reserve(resMem);
        mAvgChi2MatchC[i][j].reserve(resMem);
      }
      for (int j = 0; j < mITSPropertiesA[i].size(); ++j) {
        mITSPropertiesA[i][j].reserve(resMem);
        mITSPropertiesC[i][j].reserve(resMem);
      }
      for (int j = 0; j < mITSTPCDeltaPA[i].size(); ++j) {
        mITSTPCDeltaPA[i][j].reserve(resMem);
        mITSTPCDeltaPC[i][j].reserve(resMem);
      }
      for (int j = 0; j < mSigmaYZA[i].size(); ++j) {
        mSigmaYZA[i][j].reserve(resMem);
        mSigmaYZC[i][j].reserve(resMem);
      }
      for (int j = 0; j < mAvgMeffA[i].size(); ++j) {
        mLogdEdxQTotA[i][j].reserve(resMem);
        mLogdEdxQTotC[i][j].reserve(resMem);
        mLogdEdxQMaxA[i][j].reserve(resMem);
        mLogdEdxQMaxC[i][j].reserve(resMem);
      }
    }
    for (int iThread = 0; iThread < mNThreads; ++iThread) {
      const int resMem = (mNThreads > 0) ? loopEnd / mNThreads : loopEnd;
      mBufferVals[iThread].front().reserve(loopEnd, 1);
      mBufferVals[iThread].back().reserve(loopEnd, 0);
    }

    using timer = std::chrono::high_resolution_clock;
    auto startTotal = timer::now();

    // loop over tracks and calculate DCAs
    if (loopEnd < nTracks) {
      // draw random tracks
      std::vector<size_t> ind(nTracks);
      std::iota(ind.begin(), ind.end(), 0);
      std::minstd_rand rng(std::time(nullptr));
      std::shuffle(ind.begin(), ind.end(), rng);

      auto myThread = [&](int iThread) {
        for (size_t i = iThread; i < loopEnd; i += mNThreads) {
          if (acceptTrack(tracksTPC[i])) {
            fillDCA(tracksTPC, tracksITSTPC, vertices, i, iThread, indicesITSTPC, tracksITS, idxTPCTrackToTOFCluster, tofClusters, tpcToTRDMap, trdTracklets, trdCalibTracklets);
          }
        }
      };

      std::vector<std::thread> threads(mNThreads);
      for (int i = 0; i < mNThreads; i++) {
        threads[i] = std::thread(myThread, i);
      }

      for (auto& th : threads) {
        th.join();
      }
    } else {
      auto myThread = [&](int iThread) {
        for (size_t i = iThread; i < loopEnd; i += mNThreads) {
          if (acceptTrack(tracksTPC[i])) {
            fillDCA(tracksTPC, tracksITSTPC, vertices, i, iThread, indicesITSTPC, tracksITS, idxTPCTrackToTOFCluster, tofClusters, tpcToTRDMap, trdTracklets, trdCalibTracklets);
          }
        }
      };

      std::vector<std::thread> threads(mNThreads);
      for (int i = 0; i < mNThreads; i++) {
        threads[i] = std::thread(myThread, i);
      }

      for (auto& th : threads) {
        th.join();
      }
    }

    // fill DCA values from buffer
    for (const auto& vals : mBufferVals) {
      for (int type = 0; type < vals.size(); ++type) {
        const auto& val = vals[type];
        const auto nPoints = val.side.size();
        for (int i = 0; i < nPoints; ++i) {
          const auto tglBin = val.tglBin[i];
          const auto phiBin = val.phiBin[i];
          const auto qPtBin = val.qPtBin[i];
          const auto multBin = val.multBin[i];
          const auto dcar = val.dcar[i];
          const auto dcaz = val.dcaz[i];
          const auto dcarW = val.dcarW[i];
          const int binInt = nBins - 1;
          const bool fillCombDCA = ((type == 1) && (val.dcarcomb[i] != -1) && (val.dcazcomb[i] != -1));
          const bool fillDCAR = (type == 1) ? (dcar != -999) : true;
          const std::array<int, 5> bins{tglBin, phiBin, qPtBin, multBin, binInt};
          // fill bins
          for (auto bin : bins) {
            if (val.side[i] == Side::C) {
              if (fillDCAR) {
                mAvgCDCAr[bin][type].addValue(dcar, dcarW);
              }
              if (fillCombDCA) {
                mAvgCDCAr[bin][2].addValue(val.dcarcomb[i], dcarW);
                mAvgCDCAz[bin][2].addValue(val.dcazcomb[i], dcarW);
              }
              // fill only in case of valid value
              if (dcaz != 0) {
                mAvgCDCAz[bin][type].addValue(dcaz, dcarW);
              }
            } else {
              if (fillDCAR) {
                mAvgADCAr[bin][type].addValue(dcar, dcarW);
              }
              if (fillCombDCA) {
                mAvgADCAr[bin][2].addValue(val.dcarcomb[i], dcarW);
                mAvgADCAz[bin][2].addValue(val.dcazcomb[i], dcarW);
              }
              // fill only in case of valid value
              if (dcaz != 0) {
                mAvgADCAz[bin][type].addValue(dcaz, dcarW);
              }
            }
          }
        }
      }
    }

    // calculate statistics and store values
    // loop over TPC sides
    for (int type = 0; type < 2; ++type) {
      // loop over phi and tgl bins
      for (int slice = 0; slice < nBins; ++slice) {
        auto& bufferDCA = (type == 0) ? mBufferDCA.mTSTPC : mBufferDCA.mTSITSTPC;

        const auto dcaAr = mAvgADCAr[slice][type].filterPointsMedian(mCutDCA, mCutRMS);
        bufferDCA.mDCAr_A_Median[slice] = std::get<0>(dcaAr);
        bufferDCA.mDCAr_A_WeightedMean[slice] = std::get<1>(dcaAr);
        bufferDCA.mDCAr_A_RMS[slice] = std::get<2>(dcaAr);
        bufferDCA.mDCAr_A_NTracks[slice] = std::get<3>(dcaAr);

        const auto dcaAz = mAvgADCAz[slice][type].filterPointsMedian(mCutDCA, mCutRMS);
        bufferDCA.mDCAz_A_Median[slice] = std::get<0>(dcaAz);
        bufferDCA.mDCAz_A_WeightedMean[slice] = std::get<1>(dcaAz);
        bufferDCA.mDCAz_A_RMS[slice] = std::get<2>(dcaAz);
        bufferDCA.mDCAz_A_NTracks[slice] = std::get<3>(dcaAz);

        const auto dcaCr = mAvgCDCAr[slice][type].filterPointsMedian(mCutDCA, mCutRMS);
        bufferDCA.mDCAr_C_Median[slice] = std::get<0>(dcaCr);
        bufferDCA.mDCAr_C_WeightedMean[slice] = std::get<1>(dcaCr);
        bufferDCA.mDCAr_C_RMS[slice] = std::get<2>(dcaCr);
        bufferDCA.mDCAr_C_NTracks[slice] = std::get<3>(dcaCr);

        const auto dcaCz = mAvgCDCAz[slice][type].filterPointsMedian(mCutDCA, mCutRMS);
        bufferDCA.mDCAz_C_Median[slice] = std::get<0>(dcaCz);
        bufferDCA.mDCAz_C_WeightedMean[slice] = std::get<1>(dcaCz);
        bufferDCA.mDCAz_C_RMS[slice] = std::get<2>(dcaCz);
        bufferDCA.mDCAz_C_NTracks[slice] = std::get<3>(dcaCz);
        // store combined ITS-TPC DCAs
        if (type == 1) {
          const auto dcaArComb = mAvgADCAr[slice][2].filterPointsMedian(mCutDCA, mCutRMS);
          mBufferDCA.mDCAr_comb_A_Median[slice] = std::get<0>(dcaArComb);
          mBufferDCA.mDCAr_comb_A_RMS[slice] = std::get<2>(dcaArComb);

          const auto dcaAzCom = mAvgADCAz[slice][2].filterPointsMedian(mCutDCA, mCutRMS);
          mBufferDCA.mDCAz_comb_A_Median[slice] = std::get<0>(dcaAzCom);
          mBufferDCA.mDCAz_comb_A_RMS[slice] = std::get<2>(dcaAzCom);

          const auto dcaCrComb = mAvgCDCAr[slice][2].filterPointsMedian(mCutDCA, mCutRMS);
          mBufferDCA.mDCAr_comb_C_Median[slice] = std::get<0>(dcaCrComb);
          mBufferDCA.mDCAr_comb_C_RMS[slice] = std::get<2>(dcaCrComb);

          const auto dcaCzComb = mAvgCDCAz[slice][2].filterPointsMedian(mCutDCA, mCutRMS);
          mBufferDCA.mDCAz_comb_C_Median[slice] = std::get<0>(dcaCzComb);
          mBufferDCA.mDCAz_comb_C_RMS[slice] = std::get<2>(dcaCzComb);
        }
      }
    }

    // calculate matching eff
    for (const auto& vals : mBufferVals) {
      const auto& val = vals.front();
      const auto nPoints = val.side.size();
      for (int i = 0; i < nPoints; ++i) {
        const auto tglBin = val.tglBin[i];
        const auto phiBin = val.phiBin[i];
        const auto qPtBin = val.qPtBin[i];
        const auto multBin = val.multBin[i];
        const auto dcar = val.dcar[i];
        const auto dcaz = val.dcaz[i];
        const auto hasITS = val.hasITS[i];
        const auto chi2Match = val.chi2Match[i];
        const auto dedxRatioqMax = val.dedxRatioqMax[i];
        const auto dedxRatioqTot = val.dedxRatioqTot[i];
        const auto sqrtChi2TPC = val.sqrtChi2TPC[i];
        const auto nClTPC = val.nClTPC[i];
        const int binInt = nBins - 1;
        const Side side = val.side[i];
        const bool isCSide = (side == Side::C);
        const auto& bufferDCARMSR = isCSide ? mBufferDCA.mTSTPC.mDCAr_C_RMS : mBufferDCA.mTSTPC.mDCAr_A_RMS;
        const auto& bufferDCARMSZ = isCSide ? mBufferDCA.mTSTPC.mDCAz_C_RMS : mBufferDCA.mTSTPC.mDCAz_A_RMS;
        const auto& bufferDCAMedR = isCSide ? mBufferDCA.mTSTPC.mDCAr_C_Median : mBufferDCA.mTSTPC.mDCAr_A_Median;
        const auto& bufferDCAMedZ = isCSide ? mBufferDCA.mTSTPC.mDCAz_C_Median : mBufferDCA.mTSTPC.mDCAz_A_Median;
        auto& mAvgEff = isCSide ? mAvgMeffC : mAvgMeffA;
        auto& mAvgChi2Match = isCSide ? mAvgChi2MatchC : mAvgChi2MatchA;
        auto& mAvgmMIPdEdxRatioqMax = isCSide ? mMIPdEdxRatioQMaxC : mMIPdEdxRatioQMaxA;
        auto& mAvgmMIPdEdxRatioqTot = isCSide ? mMIPdEdxRatioQTotC : mMIPdEdxRatioQTotA;
        auto& mAvgmTPCChi2 = isCSide ? mTPCChi2C : mTPCChi2A;
        auto& mAvgmTPCNCl = isCSide ? mTPCNClC : mTPCNClA;
        auto& mAvgmdEdxRatioQMax = isCSide ? mLogdEdxQMaxC : mLogdEdxQMaxA;
        auto& mAvgmdEdxRatioQTot = isCSide ? mLogdEdxQTotC : mLogdEdxQTotA;
        auto& mITSProperties = isCSide ? mITSPropertiesC : mITSPropertiesA;
        auto& mSigmaYZ = isCSide ? mSigmaYZC : mSigmaYZA;
        auto& mITSTPCDeltaP = isCSide ? mITSTPCDeltaPC : mITSTPCDeltaPA;

        const std::array<int, 5> bins{tglBin, phiBin, qPtBin, multBin, binInt};
        // fill bins
        for (auto bin : bins) {
          // make DCA cut - select only good tracks
          if ((std::abs(dcar - bufferDCAMedR[bin]) < (bufferDCARMSR[bin] * mCutRMS)) && (std::abs(dcaz - bufferDCAMedZ[bin]) < (bufferDCARMSZ[bin] * mCutRMS))) {
            const auto gID = val.gID[i];
            mAvgEff[bin][0].addValue(hasITS);
            // count tpc only tracks not matched
            if (!hasITS) {
              mAvgEff[bin][1].addValue(hasITS);
              mAvgEff[bin][2].addValue(hasITS);
            }
            // count tracks from ITS standalone and afterburner
            if (gID == o2::dataformats::GlobalTrackID::Source::ITS) {
              mAvgEff[bin][1].addValue(hasITS);
            } else if (gID == o2::dataformats::GlobalTrackID::Source::ITSAB) {
              mAvgEff[bin][2].addValue(hasITS);
            }
            if (chi2Match > 0) {
              mAvgChi2Match[bin][0].addValue(chi2Match);
              if (gID == o2::dataformats::GlobalTrackID::Source::ITS) {
                mAvgChi2Match[bin][1].addValue(chi2Match);
              } else if (gID == o2::dataformats::GlobalTrackID::Source::ITSAB) {
                mAvgChi2Match[bin][2].addValue(chi2Match);
              }
            }
            if (dedxRatioqMax > 0) {
              mAvgmMIPdEdxRatioqMax[bin][0].addValue(dedxRatioqMax);
            }
            if (dedxRatioqTot > 0) {
              mAvgmMIPdEdxRatioqTot[bin][0].addValue(dedxRatioqTot);
            }
            mAvgmTPCChi2[bin][0].addValue(sqrtChi2TPC);
            mAvgmTPCNCl[bin][0].addValue(nClTPC);
            if (hasITS) {
              if (dedxRatioqMax > 0) {
                mAvgmMIPdEdxRatioqMax[bin][1].addValue(dedxRatioqMax);
              }
              if (dedxRatioqTot > 0) {
                mAvgmMIPdEdxRatioqTot[bin][1].addValue(dedxRatioqTot);
              }
              mAvgmTPCChi2[bin][1].addValue(sqrtChi2TPC);
              mAvgmTPCNCl[bin][1].addValue(nClTPC);
            }

            float dedxNormQMax = val.dedxValsqMax[i].dedxNorm;
            if (dedxNormQMax > 0) {
              mAvgmdEdxRatioQMax[bin][0].addValue(dedxNormQMax);
            }

            float dedxNormQTot = val.dedxValsqTot[i].dedxNorm;
            if (dedxNormQTot > 0) {
              mAvgmdEdxRatioQTot[bin][0].addValue(dedxNormQTot);
            }

            float dedxIROCQMax = val.dedxValsqMax[i].dedxIROC;
            if (dedxIROCQMax > 0) {
              mAvgmdEdxRatioQMax[bin][1].addValue(dedxIROCQMax);
            }

            float dedxIROCQTot = val.dedxValsqTot[i].dedxIROC;
            if (dedxIROCQTot > 0) {
              mAvgmdEdxRatioQTot[bin][1].addValue(dedxIROCQTot);
            }

            float dedxOROC1QMax = val.dedxValsqMax[i].dedxOROC1;
            if (dedxOROC1QMax > 0) {
              mAvgmdEdxRatioQMax[bin][2].addValue(dedxOROC1QMax);
            }

            float dedxOROC1QTot = val.dedxValsqTot[i].dedxOROC1;
            if (dedxOROC1QTot > 0) {
              mAvgmdEdxRatioQTot[bin][2].addValue(dedxOROC1QTot);
            }

            float dedxOROC2QMax = val.dedxValsqMax[i].dedxOROC2;
            if (dedxOROC2QMax > 0) {
              mAvgmdEdxRatioQMax[bin][3].addValue(dedxOROC2QMax);
            }

            float dedxOROC2QTot = val.dedxValsqTot[i].dedxOROC2;
            if (dedxOROC2QTot > 0) {
              mAvgmdEdxRatioQTot[bin][3].addValue(dedxOROC2QTot);
            }

            float dedxOROC3QMax = val.dedxValsqMax[i].dedxOROC3;
            if (dedxOROC3QMax > 0) {
              mAvgmdEdxRatioQMax[bin][4].addValue(dedxOROC3QMax);
            }

            float dedxOROC3QTot = val.dedxValsqTot[i].dedxOROC3;
            if (dedxOROC3QTot > 0) {
              mAvgmdEdxRatioQTot[bin][4].addValue(dedxOROC3QTot);
            }

            float nClITS = val.nClITS[i];
            if (nClITS > 0) {
              mITSProperties[bin][0].addValue(nClITS);
            }
            float chi2ITS = val.chi2ITS[i];
            if (chi2ITS > 0) {
              mITSProperties[bin][1].addValue(chi2ITS);
            }

            float sigmay2 = val.sigmaY2[i];
            if (sigmay2 > 0) {
              mSigmaYZ[bin][0].addValue(sigmay2);
            }
            float sigmaz2 = val.sigmaZ2[i];
            if (sigmaz2 > 0) {
              mSigmaYZ[bin][1].addValue(sigmaz2);
            }

            float deltaP2 = val.deltaP2[i];
            if (deltaP2 != -999) {
              mITSTPCDeltaP[bin][0].addValue(deltaP2);
            }

            float deltaP3 = val.deltaP3[i];
            if (deltaP3 != -999) {
              mITSTPCDeltaP[bin][1].addValue(deltaP3);
            }

            float deltaP4 = val.deltaP4[i];
            if (deltaP4 != -999) {
              mITSTPCDeltaP[bin][2].addValue(deltaP4);
            }
          }
        }
      }
    }

    // store matching eff
    for (int slice = 0; slice < nBins; ++slice) {
      for (int i = 0; i < mAvgMeffA[slice].size(); ++i) {
        auto& itsBuf = (i == 0) ? mBufferDCA.mITSTPCAll : ((i == 1) ? mBufferDCA.mITSTPCStandalone : mBufferDCA.mITSTPCAfterburner);
        itsBuf.mITSTPC_A_MatchEff[slice] = mAvgMeffA[slice][i].getMean();
        itsBuf.mITSTPC_C_MatchEff[slice] = mAvgMeffC[slice][i].getMean();
        itsBuf.mITSTPC_A_Chi2Match[slice] = mAvgChi2MatchA[slice][i].getMean();
        itsBuf.mITSTPC_C_Chi2Match[slice] = mAvgChi2MatchC[slice][i].getMean();
      }

      // loop over TPC and ITS-TPC tracks
      for (int i = 0; i < mMIPdEdxRatioQMaxC[slice].size(); ++i) {
        auto& buff = (i == 0) ? mBufferDCA.mTSTPC : mBufferDCA.mTSITSTPC;
        buff.mMIPdEdxRatioQMaxA[slice] = mMIPdEdxRatioQMaxA[slice][i].getMean();
        buff.mMIPdEdxRatioQMaxC[slice] = mMIPdEdxRatioQMaxC[slice][i].getMean();
        buff.mMIPdEdxRatioQTotA[slice] = mMIPdEdxRatioQTotA[slice][i].getMean();
        buff.mMIPdEdxRatioQTotC[slice] = mMIPdEdxRatioQTotC[slice][i].getMean();
        buff.mTPCChi2C[slice] = mTPCChi2C[slice][i].getMean();
        buff.mTPCChi2A[slice] = mTPCChi2A[slice][i].getMean();
        buff.mTPCNClC[slice] = mTPCNClC[slice][i].getMean();
        buff.mTPCNClA[slice] = mTPCNClA[slice][i].getMean();
      }

      // loop over qMax and qTot
      for (int type = 0; type < 2; ++type) {
        auto& logdEdxA = (type == 0) ? mLogdEdxQMaxA : mLogdEdxQTotA;
        auto& buffer = (type == 0) ? mBufferDCA.mdEdxQMax : mBufferDCA.mdEdxQTot;
        // fill A-side
        buffer.mLogdEdx_A_Median[slice] = logdEdxA[slice][0].getMedian();
        buffer.mLogdEdx_A_RMS[slice] = logdEdxA[slice][0].getStdDev();
        buffer.mLogdEdx_A_IROC_Median[slice] = logdEdxA[slice][1].getMedian();
        buffer.mLogdEdx_A_IROC_RMS[slice] = logdEdxA[slice][1].getStdDev();
        buffer.mLogdEdx_A_OROC1_Median[slice] = logdEdxA[slice][2].getMedian();
        buffer.mLogdEdx_A_OROC1_RMS[slice] = logdEdxA[slice][2].getStdDev();
        buffer.mLogdEdx_A_OROC2_Median[slice] = logdEdxA[slice][3].getMedian();
        buffer.mLogdEdx_A_OROC2_RMS[slice] = logdEdxA[slice][3].getStdDev();
        buffer.mLogdEdx_A_OROC3_Median[slice] = logdEdxA[slice][4].getMedian();
        buffer.mLogdEdx_A_OROC3_RMS[slice] = logdEdxA[slice][4].getStdDev();
        // fill C-side
        auto& logdEdxC = (type == 0) ? mLogdEdxQMaxC : mLogdEdxQTotC;
        buffer.mLogdEdx_C_Median[slice] = logdEdxC[slice][0].getMedian();
        buffer.mLogdEdx_C_RMS[slice] = logdEdxC[slice][0].getStdDev();
        buffer.mLogdEdx_C_IROC_Median[slice] = logdEdxC[slice][1].getMedian();
        buffer.mLogdEdx_C_IROC_RMS[slice] = logdEdxC[slice][1].getStdDev();
        buffer.mLogdEdx_C_OROC1_Median[slice] = logdEdxC[slice][2].getMedian();
        buffer.mLogdEdx_C_OROC1_RMS[slice] = logdEdxC[slice][2].getStdDev();
        buffer.mLogdEdx_C_OROC2_Median[slice] = logdEdxC[slice][3].getMedian();
        buffer.mLogdEdx_C_OROC2_RMS[slice] = logdEdxC[slice][3].getStdDev();
        buffer.mLogdEdx_C_OROC3_Median[slice] = logdEdxC[slice][4].getMedian();
        buffer.mLogdEdx_C_OROC3_RMS[slice] = logdEdxC[slice][4].getStdDev();
      }

      // ITS properties
      // A-side
      mBufferDCA.mITS_A_NCl_Median[slice] = mITSPropertiesA[slice][0].getMedian();
      mBufferDCA.mITS_A_NCl_RMS[slice] = mITSPropertiesA[slice][0].getStdDev();
      mBufferDCA.mSqrtITSChi2_Ncl_A_Median[slice] = mITSPropertiesA[slice][1].getMedian();
      mBufferDCA.mSqrtITSChi2_Ncl_A_RMS[slice] = mITSPropertiesA[slice][1].getStdDev();
      // C-side
      mBufferDCA.mITS_C_NCl_Median[slice] = mITSPropertiesC[slice][0].getMedian();
      mBufferDCA.mITS_C_NCl_RMS[slice] = mITSPropertiesC[slice][0].getStdDev();
      mBufferDCA.mSqrtITSChi2_Ncl_C_Median[slice] = mITSPropertiesC[slice][1].getMedian();
      mBufferDCA.mSqrtITSChi2_Ncl_C_RMS[slice] = mITSPropertiesC[slice][1].getStdDev();

      //...
      mBufferDCA.mITSTPCDeltaP2_A_Median[slice] = mITSTPCDeltaPA[slice][0].getMedian();
      mBufferDCA.mITSTPCDeltaP3_A_Median[slice] = mITSTPCDeltaPA[slice][1].getMedian();
      mBufferDCA.mITSTPCDeltaP4_A_Median[slice] = mITSTPCDeltaPA[slice][2].getMedian();
      mBufferDCA.mITSTPCDeltaP2_C_Median[slice] = mITSTPCDeltaPC[slice][0].getMedian();
      mBufferDCA.mITSTPCDeltaP3_C_Median[slice] = mITSTPCDeltaPC[slice][1].getMedian();
      mBufferDCA.mITSTPCDeltaP4_C_Median[slice] = mITSTPCDeltaPC[slice][2].getMedian();
      mBufferDCA.mITSTPCDeltaP2_A_RMS[slice] = mITSTPCDeltaPA[slice][0].getStdDev();
      mBufferDCA.mITSTPCDeltaP3_A_RMS[slice] = mITSTPCDeltaPA[slice][1].getStdDev();
      mBufferDCA.mITSTPCDeltaP4_A_RMS[slice] = mITSTPCDeltaPA[slice][2].getStdDev();
      mBufferDCA.mITSTPCDeltaP2_C_RMS[slice] = mITSTPCDeltaPC[slice][0].getStdDev();
      mBufferDCA.mITSTPCDeltaP3_C_RMS[slice] = mITSTPCDeltaPC[slice][1].getStdDev();
      mBufferDCA.mITSTPCDeltaP4_C_RMS[slice] = mITSTPCDeltaPC[slice][2].getStdDev();
      mBufferDCA.mTPCSigmaY2A_Median[slice] = mSigmaYZA[slice][0].getMedian();
      mBufferDCA.mTPCSigmaZ2A_Median[slice] = mSigmaYZA[slice][1].getMedian();
      mBufferDCA.mTPCSigmaY2C_Median[slice] = mSigmaYZC[slice][0].getMedian();
      mBufferDCA.mTPCSigmaZ2C_Median[slice] = mSigmaYZC[slice][1].getMedian();
      mBufferDCA.mTPCSigmaY2A_RMS[slice] = mSigmaYZA[slice][0].getStdDev();
      mBufferDCA.mTPCSigmaZ2A_RMS[slice] = mSigmaYZA[slice][1].getStdDev();
      mBufferDCA.mTPCSigmaY2C_RMS[slice] = mSigmaYZC[slice][0].getStdDev();
      mBufferDCA.mTPCSigmaZ2C_RMS[slice] = mSigmaYZC[slice][1].getStdDev();
    }

    auto stop = timer::now();
    std::chrono::duration<float> time = stop - startTotal;
    LOGP(info, "Time series creation took {}", time.count());

    // send data
    sendOutput(pc);
  }

  void endOfStream(EndOfStreamContext& eos) final
  {
    for (auto& streamer : mStreamer) {
      streamer->Close();
    }
    eos.services().get<ControlService>().readyToQuit(QuitRequest::Me);
  }

  void finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj) final
  {
    mTPCVDriftHelper.accountCCDBInputs(matcher, obj);
    mPTHelper.accountCCDBInputs(matcher, obj);
    o2::base::GRPGeomHelper::instance().finaliseCCDB(matcher, obj);
    if (matcher == ConcreteDataMatcher(o2::header::gDataOriginTPC, "InfoMapSecFluc", 0)) {
      LOGP(info, "Updating TPC sector edge fluctuation info");
      mSecEdgeFlucInfo.setFromTree(*((TTree*)obj));
      LOGP(info, "Loaded sector edge fluctuation information with {} intervals for {} runs", mSecEdgeFlucInfo.size(), mSecEdgeFlucInfo.getNRuns());
    }
  }

 private:
  /// buffer struct for multithreading
  struct ValsdEdx {
    float dedxNorm = 0;
    float dedxIROC = 0;
    float dedxOROC1 = 0;
    float dedxOROC2 = 0;
    float dedxOROC3 = 0;
  };

  struct FillVals {
    void reserve(int n, int type)
    {
      side.reserve(n);
      tglBin.reserve(n);
      phiBin.reserve(n);
      qPtBin.reserve(n);
      multBin.reserve(n);
      dcar.reserve(n);
      dcaz.reserve(n);
      dcarW.reserve(n);
      dedxRatioqTot.reserve(n);
      dedxRatioqMax.reserve(n);
      sqrtChi2TPC.reserve(n);
      nClTPC.reserve(n);
      if (type == 1) {
        hasITS.reserve(n);
        chi2Match.reserve(n);
        gID.reserve(n);
        dedxValsqTot.reserve(n);
        dedxValsqMax.reserve(n);
        nClITS.reserve(n);
        chi2ITS.reserve(n);
        deltaP2.reserve(n);
        deltaP3.reserve(n);
        deltaP4.reserve(n);
        sigmaY2.reserve(n);
        sigmaZ2.reserve(n);
      } else if (type == 0) {
        dcarcomb.reserve(n);
        dcazcomb.reserve(n);
      }
    }

    void clear()
    {
      side.clear();
      tglBin.clear();
      phiBin.clear();
      qPtBin.clear();
      multBin.clear();
      dcar.clear();
      dcaz.clear();
      dcarW.clear();
      hasITS.clear();
      chi2Match.clear();
      dedxRatioqTot.clear();
      dedxRatioqMax.clear();
      sqrtChi2TPC.clear();
      nClTPC.clear();
      gID.clear();
      dcarcomb.clear();
      dcazcomb.clear();
      nClITS.clear();
      chi2ITS.clear();
      dedxValsqTot.clear();
      dedxValsqMax.clear();
      deltaP2.clear();
      deltaP3.clear();
      deltaP4.clear();
      sigmaY2.clear();
      sigmaZ2.clear();
    }

    void emplace_back(Side sideTmp, int tglBinTmp, int phiBinTmp, int qPtBinTmp, int multBinTmp, float dcarTmp, float dcazTmp, float dcarWTmp, float dedxRatioqTotTmp, float dedxRatioqMaxTmp, float sqrtChi2TPCTmp, float nClTPCTmp, o2::dataformats::GlobalTrackID::Source gIDTmp, float chi2MatchTmp, int hasITSTmp, int nClITSTmp, float chi2ITSTmp, const ValsdEdx& dedxValsqTotTmp, const ValsdEdx& dedxValsqMaxTmp, float sigmaY2Tmp, float sigmaZ2Tmp)
    {
      side.emplace_back(sideTmp);
      tglBin.emplace_back(tglBinTmp);
      phiBin.emplace_back(phiBinTmp);
      qPtBin.emplace_back(qPtBinTmp);
      multBin.emplace_back(multBinTmp);
      dcar.emplace_back(dcarTmp);
      dcaz.emplace_back(dcazTmp);
      dcarW.emplace_back(dcarWTmp);
      dedxRatioqTot.emplace_back(dedxRatioqTotTmp);
      dedxRatioqMax.emplace_back(dedxRatioqMaxTmp);
      sqrtChi2TPC.emplace_back(sqrtChi2TPCTmp);
      nClTPC.emplace_back(nClTPCTmp);
      chi2Match.emplace_back(chi2MatchTmp);
      hasITS.emplace_back(hasITSTmp);
      gID.emplace_back(gIDTmp);
      dedxValsqMax.emplace_back(dedxValsqMaxTmp);
      dedxValsqTot.emplace_back(dedxValsqTotTmp);
      nClITS.emplace_back(nClITSTmp);
      chi2ITS.emplace_back(chi2ITSTmp);
      sigmaY2.emplace_back(sigmaY2Tmp);
      sigmaZ2.emplace_back(sigmaZ2Tmp);
      deltaP2.emplace_back(-999);
      deltaP3.emplace_back(-999);
      deltaP4.emplace_back(-999);
    }

    void setDeltaParam(float deltaP2Tmp, float deltaP3Tmp, float deltaP4Tmp)
    {
      if (!deltaP2.empty()) {
        deltaP2.back() = deltaP2Tmp;
        deltaP3.back() = deltaP3Tmp;
        deltaP4.back() = deltaP4Tmp;
      }
    }

    void emplace_back_ITSTPC(Side sideTmp, int tglBinTmp, int phiBinTmp, int qPtBinTmp, int multBinTmp, float dcarTmp, float dcazTmp, float dcarWTmp, float dedxRatioqTotTmp, float dedxRatioqMaxTmp, float sqrtChi2TPCTmp, float nClTPCTmp, float dcarCombTmp, float dcazCombTmp)
    {
      side.emplace_back(sideTmp);
      tglBin.emplace_back(tglBinTmp);
      phiBin.emplace_back(phiBinTmp);
      qPtBin.emplace_back(qPtBinTmp);
      multBin.emplace_back(multBinTmp);
      dcar.emplace_back(dcarTmp);
      dcaz.emplace_back(dcazTmp);
      dcarW.emplace_back(dcarWTmp);
      dedxRatioqTot.emplace_back(dedxRatioqTotTmp);
      dedxRatioqMax.emplace_back(dedxRatioqMaxTmp);
      sqrtChi2TPC.emplace_back(sqrtChi2TPCTmp);
      nClTPC.emplace_back(nClTPCTmp);
      dcarcomb.emplace_back(dcarCombTmp);
      dcazcomb.emplace_back(dcazCombTmp);
    }

    std::vector<Side> side;
    std::vector<int> tglBin;
    std::vector<int> phiBin;
    std::vector<int> qPtBin;
    std::vector<int> multBin;
    std::vector<float> dcar;
    std::vector<float> dcaz;
    std::vector<float> dcarW;
    std::vector<bool> hasITS;
    std::vector<float> chi2Match;
    std::vector<float> dedxRatioqTot;
    std::vector<float> dedxRatioqMax;
    std::vector<float> sqrtChi2TPC;
    std::vector<float> nClTPC;
    std::vector<float> dcarcomb;
    std::vector<float> dcazcomb;
    std::vector<ValsdEdx> dedxValsqTot;
    std::vector<ValsdEdx> dedxValsqMax;
    std::vector<int> nClITS;
    std::vector<float> chi2ITS;
    std::vector<o2::dataformats::GlobalTrackID::Source> gID;
    std::vector<float> deltaP2;
    std::vector<float> deltaP3;
    std::vector<float> deltaP4;
    std::vector<float> sigmaY2;
    std::vector<float> sigmaZ2;
  };
  std::shared_ptr<o2::base::GRPGeomRequest> mCCDBRequest;                  ///< info for CCDB request
  const bool mDisableWriter{false};                                        ///< flag if no ROOT output will be written
  o2::base::Propagator::MatCorrType mMatType;                              ///< material for propagation
  const bool mUnbinnedWriter{false};                                       /// write out additional unbinned data
  const bool mTPCOnly{false};                                              ///< produce only TPC variables
  std::shared_ptr<o2::globaltracking::DataRequest> mDataRequest;           ///< steers the input
  int mPhiBins = SECTORSPERSIDE;                                           ///< number of phi bins
  int mTglBins{3};                                                         ///< number of tgl bins
  int mQPtBins{20};                                                        ///< number of qPt bins
  TimeSeriesITSTPC mBufferDCA;                                             ///< buffer for integrate DCAs
  std::vector<std::array<RobustAverage, 3>> mAvgADCAr;                     ///< for averaging the DCAr for TPC and ITS-TPC tracks for A-side
  std::vector<std::array<RobustAverage, 3>> mAvgCDCAr;                     ///< for averaging the DCAr for TPC and ITS-TPC tracks for C-side
  std::vector<std::array<RobustAverage, 3>> mAvgADCAz;                     ///< for averaging the DCAz for TPC and ITS-TPC tracks for A-side
  std::vector<std::array<RobustAverage, 3>> mAvgCDCAz;                     ///< for averaging the DCAz for TPC and ITS-TPC tracks for C-side
  std::vector<std::array<RobustAverage, 2>> mMIPdEdxRatioQMaxA;            ///< for averaging MIP/dEdx - qMax -
  std::vector<std::array<RobustAverage, 2>> mMIPdEdxRatioQMaxC;            ///< for averaging MIP/dEdx - qMax -
  std::vector<std::array<RobustAverage, 2>> mMIPdEdxRatioQTotA;            ///< for averaging MIP/dEdx - qTot -
  std::vector<std::array<RobustAverage, 2>> mMIPdEdxRatioQTotC;            ///< for averaging MIP/dEdx - qTot -
  std::vector<std::array<RobustAverage, 2>> mTPCChi2A;                     ///< for averaging chi2 TPC A
  std::vector<std::array<RobustAverage, 2>> mTPCChi2C;                     ///< for averaging chi2 TPC C
  std::vector<std::array<RobustAverage, 2>> mTPCNClA;                      ///< for averaging number of cluster A
  std::vector<std::array<RobustAverage, 2>> mTPCNClC;                      ///< for averaging number of cluster C
  std::vector<std::array<RobustAverage, 3>> mAvgMeffA;                     ///< for matching efficiency ITS-TPC standalone + afterburner, standalone, afterburner
  std::vector<std::array<RobustAverage, 3>> mAvgMeffC;                     ///< for matching efficiency ITS-TPC standalone + afterburner, standalone, afterburner
  std::vector<std::array<RobustAverage, 3>> mAvgChi2MatchA;                ///< for matching efficiency ITS-TPC standalone + afterburner, standalone, afterburner
  std::vector<std::array<RobustAverage, 3>> mAvgChi2MatchC;                ///< for matching efficiency ITS-TPC standalone + afterburner, standalone, afterburner
  std::vector<std::array<RobustAverage, 10>> mLogdEdxQTotA;                ///< for log dedx A side - qTot
  std::vector<std::array<RobustAverage, 10>> mLogdEdxQTotC;                ///< for log dedx C side - qTot
  std::vector<std::array<RobustAverage, 10>> mLogdEdxQMaxA;                ///< for log dedx A side - qMax
  std::vector<std::array<RobustAverage, 10>> mLogdEdxQMaxC;                ///< for log dedx C side - qMax
  std::vector<std::array<RobustAverage, 2>> mITSPropertiesA;               ///< mITS_NCl, mSqrtITSChi2_Ncl, mSqrtMatchChi2
  std::vector<std::array<RobustAverage, 2>> mITSPropertiesC;               ///< mITS_NCl, mSqrtITSChi2_Ncl, mSqrtMatchChi2
  std::vector<std::array<RobustAverage, 3>> mITSTPCDeltaPA;                ///< delta parameters 2,3,4
  std::vector<std::array<RobustAverage, 3>> mITSTPCDeltaPC;                ///< delta parameters 2,3,4
  std::vector<std::array<RobustAverage, 2>> mSigmaYZA;                     ///< sigmaY2 and sigmaZ2 A-side
  std::vector<std::array<RobustAverage, 2>> mSigmaYZC;                     ///< sigmaY2 and sigmaZ2 C-side
  int mNMaxTracks{-1};                                                     ///< maximum number of tracks to process
  float mMinMom{1};                                                        ///< minimum accepted momentum
  int mMinNCl{80};                                                         ///< minimum accepted number of clusters per track
  float mMaxTgl{1};                                                        ///< maximum eta
  float mMaxQPt{5};                                                        ///< max qPt bin
  float mCoarseStep{1};                                                    ///< coarse step during track propagation
  float mFineStep{0.005};                                                  ///< fine step during track propagation
  float mCutDCA{5};                                                        ///< cut on the abs(DCA-median)
  float mCutRMS{5};                                                        ///< sigma cut for mean,median calculation
  float mRefXSec{108.475};                                                 ///< reference lx position for sector information (default centre of IROC)
  int mNThreads{1};                                                        ///< number of parallel threads
  float maxITSTPCDCAr{0.2};                                                ///< maximum abs DCAr value for ITS-TPC tracks
  float maxITSTPCDCAz{10};                                                 ///< maximum abs DCAz value for ITS-TPC tracks
  float maxITSTPCDCAr_comb{0.2};                                           ///< max abs DCA for ITS-TPC DCA to vertex
  float maxITSTPCDCAz_comb{0.2};                                           ///< max abs DCA for ITS-TPC DCA to vertex
  gsl::span<const TPCClRefElem> mTPCTrackClIdx{};                          ///< cluster refs for debugging
  std::vector<std::array<FillVals, 2>> mBufferVals;                        ///< buffer for multithreading
  uint32_t mFirstTFOrbit{0};                                               ///< first TF orbit
  float mTimeWindowMUS{50};                                                ///< time window in mus for local mult estimate
  float mMIPdEdx{50};                                                      ///< MIP dEdx position for MIP/dEdx monitoring
  std::vector<int> mNTracksWindow;                                         ///< number of tracks in time window
  std::vector<int> mNearestVtxTPC;                                         ///< nearest vertex for tpc tracks
  o2::tpc::VDriftHelper mTPCVDriftHelper{};                                ///< helper for v-drift
  float mVDrift{2.64};                                                     ///< v drift in mus
  float mMaxSnp{0.85};                                                     ///< max sinus phi for propagation
  float mXCoarse{40};                                                      ///< perform propagation with coarse steps up to this mx
  float mSqrt{13600};                                                      ///< centre of mass energy
  int mMultBins{20};                                                       ///< multiplicity bins
  int mMultMax{80000};                                                     ///< maximum multiplicity
  PIDResponse mPID;                                                        ///< PID response
  int mMinTracksPerVertex{5};                                              ///< minimum number of tracks per vertex
  float mMaxdEdxRatio{0.3};                                                ///< maximum abs dedx ratio: log(dedx_exp(pion)/dedx)
  float mMaxdEdxRegionRatio{0.5};                                          ///< maximum abs dedx region ratio: log(dedx_region/dedx)
  float mSamplingFactor{0.1};                                              ///< sampling factor in case sampling is used for unbinned data
  bool mSampleTsallis{false};                                              ///< perform sampling of unbinned data
  bool mStoreFullTrackPar{false};                                          ///< experimental: store tpcOut/trdIn/tpcAtVtx as TrackPar (constant per job)
  uint8_t mTRDInReadout{255};                                              ///< TRD in detector readout (GRPECS): 1 yes, 0 no, 255 unknown
  std::vector<o2::InteractionRecord> mTRDTrigBCs;                          ///< TRD-triggered BCs of the current TF, sorted
  std::vector<int> mTRDTrigBCsInTF;                                        ///< the same BCs as BC numbers from the TF start (orbit mFirstTFOrbit)
  std::vector<int> mNContributorsITS;                                      ///< per vertex ID: ITS-only PV contributors (current TF)
  std::vector<int> mNContributorsITSTPC;                                   ///< per vertex ID: ITS-TPC PV contributors, TRD/TOF-matched included (current TF)
  std::vector<int> mNContributorsTRD;                                      ///< per vertex ID: ITS-TPC-TRD (and -TOF) PV contributors (current TF)
  std::vector<std::mt19937> mGenerator;                                    ///< random generator for debug tree sampling
  std::vector<std::unique_ptr<o2::utils::TreeStreamRedirector>> mStreamer; ///< streamer for unbinned data
  float mXOuterMatching{60};                                               ///< reference x where delta track parameters for TPC with ITS-TPC track are stored in skimmed data
  bool mUseMinBiasTrigger{false};                                          ///< use minimum bias trigger for skimmed data (accept fraction of tracks with nCl < 80)
  long mTimeMS{};                                                          ///< time in MS of current TF
  int mRun{};                                                              ///< run number
  int mMaxOccupancyHistBins{912};                                          ///< maximum number of occupancy bins
  PressureTemperatureHelper mPTHelper;                                     ///< helper to extract pressure and temperature from CCDB
  o2::tpc::SectorEdgeFluctuations mSecEdgeFlucInfo;                        ///< definition of sector edge fluctuation distortion map scaling

  /// check if track passes coarse cuts
  bool acceptTrack(const TrackTPC& track) const { return std::abs(track.getTgl()) < mMaxTgl; }

  bool checkTrack(const TrackTPC& track) const
  {
    const bool isGoodTrack = ((track.getNClusters() < mMinNCl) || (track.getP() < mMinMom)) ? false : true;
    return isGoodTrack;
  }

  void fillDCA(const gsl::span<const TrackTPC> tracksTPC, const gsl::span<const o2::dataformats::TrackTPCITS> tracksITSTPC, const gsl::span<const o2::dataformats::PrimaryVertex> vertices, const int iTrk, const int iThread, const std::unordered_map<unsigned int, std::array<int, 2>>& indicesITSTPC, const gsl::span<const o2::its::TrackITS> tracksITS, const std::vector<std::tuple<int, float, float, o2::track::TrackLTIntegral, double, float, unsigned int, unsigned short>>& idxTPCTrackToTOFCluster, const gsl::span<const o2::tof::Cluster> tofClusters, const std::unordered_map<unsigned int, TRDTrackletData>& tpcToTRDMap, const gsl::span<const o2::trd::Tracklet64> trdTracklets, const gsl::span<const o2::trd::CalibratedTracklet> trdCalibTracklets)
  {
    const auto& trackFull = tracksTPC[iTrk];
    const bool isGoodTrack = checkTrack(trackFull);

    // check for min bias trigger - sample flat -
    bool minBiasOk = false;
    const float factorMinBias = 0.1 * mSamplingFactor;
    if (mUnbinnedWriter && mUseMinBiasTrigger) {
      std::uniform_real_distribution<> distr(0., 1.);
      if (distr(mGenerator[iThread]) < factorMinBias) {
        minBiasOk = true;
      }
    }

    // check if at least one check passed
    if (!isGoodTrack && !minBiasOk) {
      return;
    }

    o2::track::TrackParCov track = tracksTPC[iTrk];

    // propagate track to the DCA and fill in slice
    auto propagator = o2::base::Propagator::Instance();

    // propagate track to DCA
    std::array<float, 2> dca;
    const o2::math_utils::Point3D<float> refPoint{0, 0, 0};

    // coarse propagation
    if (!propagator->PropagateToXBxByBz(track, mXCoarse, mMaxSnp, mCoarseStep, mMatType)) {
      return;
    }

    // fine propagation with Bz only
    if (!propagator->propagateToDCA(refPoint, track, propagator->getNominalBz(), mFineStep, mMatType, &dca)) {
      return;
    }

    o2::track::TrackPar trackTmp(tracksTPC[iTrk]);

    // coarse propagation to centre of IROC for phi bin
    if (!propagator->propagateTo(trackTmp, mRefXSec, false, mMaxSnp, mCoarseStep, mMatType)) {
      return;
    }

    // Saturate bin indices — edge bins act as overflow (Phase 0.2 fix)
    const int tglBin = std::clamp(static_cast<int>(mTglBins * std::abs(trackTmp.getTgl()) / mMaxTgl) + mPhiBins,
                                  mPhiBins, mPhiBins + mTglBins - 1);
    const int phiBin = std::clamp(static_cast<int>(mPhiBins * trackTmp.getPhi() / o2::constants::math::TwoPI),
                                  0, mPhiBins - 1);

    const int offsQPtBin = mPhiBins + mTglBins;
    const int qPtBin = std::clamp(offsQPtBin + static_cast<int>(mQPtBins * (trackTmp.getQ2Pt() + mMaxQPt) / (2 * mMaxQPt)),
                                  offsQPtBin, offsQPtBin + mQPtBins - 1);
    const int localMult = mNTracksWindow[iTrk];

    const int offsMult = offsQPtBin + mQPtBins;
    const int multBin = std::clamp(offsMult + static_cast<int>(mMultBins * localMult / mMultMax),
                                   offsMult, offsMult + mMultBins - 1);
    const int nBins = getNBins();

    float sigmaY2 = 0;
    float sigmaZ2 = 0;
    const int sector = o2::math_utils::angle2Sector(trackTmp.getPhiPos());
    // find possible ITS-TPC track and vertex index
    auto it = indicesITSTPC.find(iTrk);
    const auto idxITSTPC = (it != indicesITSTPC.end()) ? (it->second) : std::array<int, 2>{-1, -1};

    // get vertex (check if vertex ID is valid). In case no vertex is assigned return nearest vertex or else default vertex
    const auto vertex = (idxITSTPC.back() != -1) ? vertices[idxITSTPC.back()] : ((mNearestVtxTPC[iTrk] != -1) ? vertices[mNearestVtxTPC[iTrk]] : o2::dataformats::PrimaryVertex{});
    // index of that vertex (-1: none) and its contributor counts, -1 without vertex
    const int vtxID = (idxITSTPC.back() != -1) ? idxITSTPC.back() : mNearestVtxTPC[iTrk];
    const int nContribITS = (vtxID >= 0 && vtxID < static_cast<int>(mNContributorsITS.size())) ? mNContributorsITS[vtxID] : -1;
    const int nContribITSTPC = (vtxID >= 0 && vtxID < static_cast<int>(mNContributorsITSTPC.size())) ? mNContributorsITSTPC[vtxID] : -1;
    const int nContribTRD = (vtxID >= 0 && vtxID < static_cast<int>(mNContributorsTRD.size())) ? mNContributorsTRD[vtxID] : -1;

    // calculate DCAz: (time TPC track - time vertex) * vDrift + sign_side * vertexZ
    const float signSide = trackFull.hasCSideClustersOnly() ? -1 : 1; // invert sign for C-side
    const float dcaZFromDeltaTime = (vertex.getTimeStamp().getTimeStamp() == 0) ? 0 : (o2::tpc::ParameterElectronics::Instance().ZbinWidth * trackFull.getTime0() - vertex.getTimeStamp().getTimeStamp()) * mVDrift + signSide * vertex.getZ();

    // for weight of DCA
    const float resCl = std::min(trackFull.getNClusters(), static_cast<int>(Mapper::PADROWS)) / static_cast<float>(Mapper::PADROWS);

    const float div = (resCl * track.getPt());
    if (div == 0) {
      return;
    }

    const float fB = 0.2 / div;
    const float fA = 0.15 + 0.15;                          //  = 0.15 with additional misalignment error
    const float dcarW = 1. / std::sqrt(fA * fA + fB * fB); // Weight of DCA: Rms2 ~ 0.15^2 +  k/(L^2*pt) →    0.15**2 +  (0.2/((NCl/152)*pt)^2);

    // store values for TPC DCA only for A- or C-side only tracks
    const bool hasITSTPC = idxITSTPC.front() != -1;

    // get ratio of chi2 in case ITS-TPC track has been found
    const float chi2 = hasITSTPC ? tracksITSTPC[idxITSTPC.front()].getChi2Match() : -1;
    auto gID = o2::dataformats::GlobalTrackID::Source::TPC; // source
    // check for source in case of ITS-TPC
    if (hasITSTPC) {
      const auto src = tracksITSTPC[idxITSTPC.front()].getRefITS().getSource();
      if (src == o2::dataformats::GlobalTrackID::ITS) {
        gID = o2::dataformats::GlobalTrackID::Source::ITS;
      } else if (src == o2::dataformats::GlobalTrackID::ITSAB) {
        gID = o2::dataformats::GlobalTrackID::Source::ITSAB;
      }
    }

    const float chi2Match = (chi2 > 0) ? std::sqrt(chi2) : -1;
    const float sqrtChi2TPC = (trackFull.getChi2() > 0) ? std::sqrt(trackFull.getChi2()) : 0;
    const float nClTPC = trackFull.getNClusters();

    // const float dedx = mUseQMax ? track.getdEdx().dEdxMaxTPC : track.getdEdx().dEdxTotTPC;
    const float dedxRatioqTot = (trackFull.getdEdx().dEdxTotTPC > 0) ? (mMIPdEdx / trackFull.getdEdx().dEdxTotTPC) : -1;
    const float dedxRatioqMax = (trackFull.getdEdx().dEdxMaxTPC > 0) ? (mMIPdEdx / trackFull.getdEdx().dEdxMaxTPC) : -1;

    const auto dedxQTotVars = getdEdxVars(0, trackFull);
    const auto dedxQMaxVars = getdEdxVars(1, trackFull);

    // make check to avoid crash in case no or less ITS tracks have been found!
    const int idxITSTrack = (hasITSTPC && (gID == o2::dataformats::GlobalTrackID::Source::ITS)) ? tracksITSTPC[idxITSTPC.front()].getRefITS().getIndex() : -1;
    const bool idxITSCheck = (idxITSTrack != -1);

    const int nClITS = idxITSCheck ? tracksITS[idxITSTrack].getNClusters() : -1;
    float chi2ITS = idxITSCheck ? tracksITS[idxITSTrack].getChi2() : -1;
    if ((chi2ITS > 0) && (nClITS > 0)) {
      chi2ITS = std::sqrt(chi2ITS / nClITS);
    }
    sigmaY2 = track.getSigmaY2();
    sigmaZ2 = track.getSigmaZ2();
    if (isGoodTrack) {
      if (trackFull.hasCSideClustersOnly()) {
        mBufferVals[iThread].front().emplace_back(Side::C, tglBin, phiBin, qPtBin, multBin, dca[0], dcaZFromDeltaTime, dcarW, dedxRatioqTot, dedxRatioqMax, sqrtChi2TPC, nClTPC, gID, chi2Match, hasITSTPC, nClITS, chi2ITS, dedxQTotVars, dedxQMaxVars, sigmaY2, sigmaZ2);
      } else if (trackFull.hasASideClustersOnly()) {
        mBufferVals[iThread].front().emplace_back(Side::A, tglBin, phiBin, qPtBin, multBin, dca[0], dcaZFromDeltaTime, dcarW, dedxRatioqTot, dedxRatioqMax, sqrtChi2TPC, nClTPC, gID, chi2Match, hasITSTPC, nClITS, chi2ITS, dedxQTotVars, dedxQMaxVars, sigmaY2, sigmaZ2);
      }
    }

    // make propagation for ITS-TPC Track
    // check if the track was assigned to ITS track
    std::array<float, 2> dcaITSTPC{0, 0};
    float deltaP0 = -999;
    float deltaP1 = -999;
    float deltaP2 = -999;
    float deltaP3 = -999;
    float deltaP4 = -999;
    float phiITSTPCAtVertex = -999; // phi of ITS-TPC track at vertex
    float dcaTPCAtVertex = -999;
    if (hasITSTPC) {
      // propagate ITS-TPC track to (0,0)
      auto trackITSTPCTmp = tracksITSTPC[idxITSTPC.front()];
      // fine propagation with Bz only
      if (propagator->propagateToDCA(refPoint, trackITSTPCTmp, propagator->getNominalBz(), mFineStep, mMatType, &dcaITSTPC)) {
        // make cut on abs(DCA)
        if ((std::abs(dcaITSTPC[0]) < maxITSTPCDCAr) && (std::abs(dcaITSTPC[1]) < maxITSTPCDCAz)) {
          // store TPC only DCAs
          // propagate to vertex in case the track belongs to vertex
          const bool contributeToVertex = (idxITSTPC.back() != -1);
          std::array<float, 2> dcaITSTPCTmp{-1, -1};

          if (contributeToVertex) {
            if (propagator->propagateToDCA(vertex.getXYZ(), trackITSTPCTmp, propagator->getNominalBz(), mFineStep, mMatType, &dcaITSTPCTmp)) {
              phiITSTPCAtVertex = trackITSTPCTmp.getPhi();
              dcaITSTPC = dcaITSTPCTmp;
            }

            // propagate TPC track to vertex
            std::array<float, 2> dcaTPCTmp{-1, -1};
            if (propagator->propagateToDCA(vertex.getXYZ(), track, propagator->getNominalBz(), mFineStep, mMatType, &dcaTPCTmp)) {
              dcaTPCAtVertex = dcaTPCTmp[0];
            }
          }

          // make cut around DCA to vertex due to gammas
          if ((std::abs(dcaITSTPCTmp[0]) < maxITSTPCDCAr_comb) && (std::abs(dcaITSTPCTmp[1]) < maxITSTPCDCAz_comb)) {
            // propagate TPC track to ITS track and store delta track parameters
            if (idxITSTrack >= 0 && track.rotate(tracksITS[idxITSTrack].getAlpha()) && propagator->propagateTo(track, trackITSTPCTmp.getX(), false, mMaxSnp, mFineStep, mMatType)) {
              o2::track::TrackPar trackITS(tracksITS[idxITSTrack]);
              const bool propITSOk = propagator->propagateTo(trackITS, trackITSTPCTmp.getX(), false, mMaxSnp, mFineStep, mMatType);
              if (propITSOk) {
                deltaP0 = track.getParam(0) - trackITS.getParam(0);
                deltaP1 = track.getParam(1) - trackITS.getParam(1);
                deltaP2 = track.getParam(2) - trackITS.getParam(2);
                deltaP3 = track.getParam(3) - trackITS.getParam(3);
                deltaP4 = track.getParam(4) - trackITS.getParam(4);
                mBufferVals[iThread].front().setDeltaParam(deltaP2, deltaP3, deltaP4);
              }
            }
          } else {
            dcaITSTPCTmp[0] = -1;
            dcaITSTPCTmp[1] = -1;
          }

          if (isGoodTrack) {
            if (trackFull.hasCSideClustersOnly()) {
              mBufferVals[iThread].back().emplace_back_ITSTPC(Side::C, tglBin, phiBin, qPtBin, multBin, dcaTPCAtVertex, dcaZFromDeltaTime, dcarW, dedxRatioqTot, dedxRatioqMax, sqrtChi2TPC, nClTPC, dcaITSTPCTmp[0], dcaITSTPCTmp[1]);
            } else if (trackFull.hasASideClustersOnly()) {
              mBufferVals[iThread].back().emplace_back_ITSTPC(Side::A, tglBin, phiBin, qPtBin, multBin, dcaTPCAtVertex, dcaZFromDeltaTime, dcarW, dedxRatioqTot, dedxRatioqMax, sqrtChi2TPC, nClTPC, dcaITSTPCTmp[0], dcaITSTPCTmp[1]);
            }
          }
        }
      }
    }

    if (mUnbinnedWriter && mStreamer[iThread]) {
      const float factorPt = mSamplingFactor;
      bool writeData = true;
      bool writeDataITSTPC = false;
      float weight = 0;
      float weightITSTPC = 0;
      if (mSampleTsallis) {
        std::uniform_real_distribution<> distr(0., 1.);
        writeData = o2::math_utils::Tsallis::downsampleTsallisCharged(tracksTPC[iTrk].getPt(), factorPt, mSqrt, weight, distr(mGenerator[iThread]));
        if (hasITSTPC) {
          writeDataITSTPC = o2::math_utils::Tsallis::downsampleTsallisCharged(tracksITSTPC[idxITSTPC.front()].getPt(), factorPt, mSqrt, weightITSTPC, distr(mGenerator[iThread]));
        }
      }
      if (writeData || writeDataITSTPC || minBiasOk) {
        auto clusterMask = makeClusterBitMask(trackFull);
        const auto& trkOrig = tracksTPC[iTrk];
        const bool isNearestVtx = (idxITSTPC.back() == -1); // is nearest vertex in case no vertex was found
        const float mx_ITS = hasITSTPC ? tracksITSTPC[idxITSTPC.front()].getX() : -1;
        const float pt_ITS = hasITSTPC ? tracksITSTPC[idxITSTPC.front()].getQ2Pt() : -1;
        const float chi2match_ITSTPC = hasITSTPC ? tracksITSTPC[idxITSTPC.front()].getChi2Match() : -1;
        const int nClITS = idxITSCheck ? tracksITS[idxITSTrack].getNClusters() : -1;
        const int chi2ITS = idxITSCheck ? tracksITS[idxITSTrack].getChi2() : -1;
        // D1: ITS cluster sizes (4-bit per layer, mask bit 28 = kSharedClusters)
        const uint32_t itsClusterSizes = idxITSCheck ? (static_cast<uint32_t>(tracksITS[idxITSTrack].getClusterSizes()) & 0x0FFFFFFFu) : 0u;
        const bool itsHasSharedClusters = idxITSCheck ? tracksITS[idxITSTrack].hasSharedClusters() : false;
        const uint32_t itsPattern = idxITSCheck ? (tracksITS[idxITSTrack].getPattern() & 0x7Fu) : 0u;

        // D2: TRD tracklet data — native objects per layer
        uint8_t trdPattern = 0;
        uint8_t nTRDTracklets = 0;
        std::vector<o2::trd::Tracklet64> trdTrackletVec(6);
        std::vector<o2::trd::CalibratedTracklet> trdCalibVec(6);
        auto itTRD = tpcToTRDMap.find(iTrk);
        if (itTRD != tpcToTRDMap.end()) {
          const auto& trdData = itTRD->second;
          trdPattern = trdData.trdPattern;
          nTRDTracklets = trdData.nTRDTracklets;
          for (int iLay = 0; iLay < 6; ++iLay) {
            if (trdData.trackletIndices[iLay] >= 0) {
              trdTrackletVec[iLay] = trdTracklets[trdData.trackletIndices[iLay]];
              if (trdData.trackletIndices[iLay] < static_cast<int>(trdCalibTracklets.size())) {
                trdCalibVec[iLay] = trdCalibTracklets[trdData.trackletIndices[iLay]];
              }
            }
          }
        }

        // TPC-out / TRD-in states on a common local X plane, computed for every written entry (Architect decision 2026-10-28:
        // residuals always stored; only the full TrackPar objects depend on --store-full-trackpar).
        // Open Phase 0.4 finding, deferred: the target is local X = kTPCTRDMiddle in the frame rotated to the track position
        // angle (lab radius = sqrt(X^2 + Y^2), not exactly 275 cm). The TRD side is the outer state of the ITS-TPC-TRD track,
        // propagated inward to the plane; its outward refit includes the TPC clusters, so TRD - TPC is not independent.
        static constexpr float kTPCTRDMiddle = 275.f;            // cm, common local X plane between TPC outer wall and TRD layer 0
        static constexpr uint32_t kDeltaTRDTPCMask = 0xFFFFE000; // keep 10 mantissa bits: float16-like relative precision ~1e-3
        o2::track::TrackParCov tpcOutCov;                        // local temporary with covariance (needed for chi2); persisted as TrackPar
        o2::track::TrackParCov trdInCov;
        uint8_t tpcOutOK = 2;       // 0 propagated, 2 propagation failed
        uint8_t trdInOK = 1;        // 0 propagated, 1 not attempted (no TRD match or tpcOutOK != 0), 2 propagation failed; count TRD matches with trdPattern > 0
        float chi2PhiTPCTRD = -1.f; // -1: not computed (trdInOK != 0) or singular covariance
        float chi2ZTPCTRD = -1.f;
        // deltaTRDTPC: TrackPar used as a residual container. mX and mAlpha = the common plane and frame (full precision,
        // copied from the propagated TPC state); mP[0..4] = TRD - TPC of Y, Z, Snp, Tgl, Q2Pt, truncated to 10 mantissa bits.
        // Meaningful: getX(), getAlpha(), getParam(i), getY(), getZ(), getSnp(), getTgl(), getQ2Pt(); not meaningful: derived
        // getters (getPt(), getP(), getPhi(), getEta(), getCurvature(), ...). Charge, PID and user field are those of the TPC
        // track. Default object (X = 0, parameters 0) if trdInOK != 0: select with trdInOK == 0.
        o2::track::TrackPar deltaTRDTPC;
        // D1: TPC outer → kTPCTRDMiddle
        tpcOutCov = o2::track::TrackParCov(tracksTPC[iTrk].getParamOut());
        {
          // rotate to sector angle at current position
          float sn = std::sin(tpcOutCov.getAlpha());
          float cs = std::cos(tpcOutCov.getAlpha());
          float gy = tpcOutCov.getX() * sn + tpcOutCov.getY() * cs;
          float gx = tpcOutCov.getX() * cs - tpcOutCov.getY() * sn;
          if (tpcOutCov.rotate(std::atan2(gy, gx)) &&
              propagator->propagateTo(tpcOutCov, kTPCTRDMiddle, false, mMaxSnp, mCoarseStep, mMatType)) {
            tpcOutOK = 0;
          }
        }

        // D2: TRD matched → kTPCTRDMiddle, rotated to SAME alpha as TPC out
        if (itTRD != tpcToTRDMap.end() && itTRD->second.hasTRDTrackPar && tpcOutOK == 0) {
          trdInCov = o2::track::TrackParCov(itTRD->second.trdTrackParCov);
          // rotate to TPC alpha FIRST, then propagate — guarantees same frame + same X
          if (trdInCov.rotate(tpcOutCov.getAlpha()) &&
              propagator->propagateTo(trdInCov, kTPCTRDMiddle, false, mMaxSnp, mCoarseStep, mMatType)) {
            trdInOK = 0;
            chi2PhiTPCTRD = chi2Match_Phi(tpcOutCov, trdInCov);
            chi2ZTPCTRD = chi2Match_Z(tpcOutCov, trdInCov);
            deltaTRDTPC = tpcOutCov; // mX, mAlpha (and charge, PID) of the common plane
            for (int iPar = 0; iPar < 5; ++iPar) {
              deltaTRDTPC.setParam(o2::math_utils::truncateFloatFraction(trdInCov.getParam(iPar) - tpcOutCov.getParam(iPar), kDeltaTRDTPCMask), iPar);
            }
          } else {
            trdInOK = 2; // propagation failed
          }
        }

        // TRD read out in the collision of this entry: TRD-triggered BCs closest to the BC range [IRMin, IRMax] of the entry's
        // vertex. Both 0: a TRD trigger inside the range. Otherwise trdTrigDBCBefore < 0 = BCs from the range start back to the
        // closest earlier trigger, trdTrigDBCAfter > 0 = BCs from the range end to the closest later trigger. Sentinels -999999 /
        // 999999: no vertex with a BC range, or no such trigger in this TF.
        int trdTrigDBCBefore = -999999;
        int trdTrigDBCAfter = 999999;
        if (vtxID >= 0 && !vertex.getIRMin().isDummy() && !vertex.getIRMax().isDummy()) {
          const auto& irMin = vertex.getIRMin();
          const auto& irMax = vertex.getIRMax();
          const auto itTrig = std::lower_bound(mTRDTrigBCs.begin(), mTRDTrigBCs.end(), irMin); // first trigger at or after irMin
          if (itTrig != mTRDTrigBCs.end() && *itTrig <= irMax) {
            trdTrigDBCBefore = 0;
            trdTrigDBCAfter = 0;
          } else {
            if (itTrig != mTRDTrigBCs.end()) {
              trdTrigDBCAfter = static_cast<int>(itTrig->differenceInBC(irMax));
            }
            if (itTrig != mTRDTrigBCs.begin()) {
              trdTrigDBCBefore = static_cast<int>((itTrig - 1)->differenceInBC(irMin));
            }
          }
        }

        // For calibrating the two estimators: BC of the vertex time as a BC number from the TF start (orbit firstTFOrbit, bc 0;
        // same reference as vertex_time), and the closest TRD-triggered BCs at or before / at or after it, as BC differences to
        // vertex_bc: trdTrigDBCVtxBefore <= 0, trdTrigDBCVtxAfter >= 0 (both 0 if a trigger is at vertex_bc).
        // Sentinels: vertex_bc -999999 without vertex; -999999 / 999999 without vertex or without such a trigger in this TF.
        int vertexBC = -999999;
        int trdTrigDBCVtxBefore = -999999;
        int trdTrigDBCVtxAfter = 999999;
        if (vtxID >= 0) {
          vertexBC = static_cast<int>(std::lround(vertex.getTimeStamp().getTimeStamp() / o2::constants::lhc::LHCBunchSpacingMUS));
          const auto itBC = std::lower_bound(mTRDTrigBCsInTF.begin(), mTRDTrigBCsInTF.end(), vertexBC); // first trigger at or after vertexBC
          if (itBC != mTRDTrigBCsInTF.end()) {
            trdTrigDBCVtxAfter = *itBC - vertexBC;
          }
          if (itBC != mTRDTrigBCsInTF.end() && *itBC == vertexBC) {
            trdTrigDBCVtxBefore = 0;
          } else if (itBC != mTRDTrigBCsInTF.begin()) {
            trdTrigDBCVtxBefore = *(itBC - 1) - vertexBC;
          }
        }

        int typeSide = 2; // A- and C-Side cluster
        if (trackFull.hasASideClustersOnly()) {
          typeSide = 0;
        } else if (trackFull.hasCSideClustersOnly()) {
          typeSide = 1;
        }

        // check for TOF and propagate TPC track to TOF cluster
        bool hasTOFCluster = (std::get<0>(idxTPCTrackToTOFCluster[iTrk]) != -1);
        auto tofCl = hasTOFCluster ? tofClusters[std::get<0>(idxTPCTrackToTOFCluster[iTrk])] : o2::tof::Cluster();

        float tpcYDeltaAtTOF = -999;
        float tpcZDeltaAtTOF = -999;
        if (hasTOFCluster) {
          o2::track::TrackPar trackTmpOut(tracksTPC[iTrk].getParamOut());
          if (trackTmpOut.rotate(o2::math_utils::sector2Angle(tofCl.getSector())) && propagator->propagateTo(trackTmpOut, tofCl.getX(), false, mMaxSnp, mFineStep, mMatType)) {
            tpcYDeltaAtTOF = trackTmpOut.getY() - tofCl.getY();
            tpcZDeltaAtTOF = signSide * (o2::tpc::ParameterElectronics::Instance().ZbinWidth * trackFull.getTime0() - vertex.getTimeStamp().getTimeStamp()) * mVDrift - trackTmpOut.getZ() + tofCl.getZ();
          }
        }

        // get delta parameter between inner and outer
        float deltaTPCParamInOutTgl = trackFull.getTgl() - trackFull.getParamOut().getTgl();
        float deltaTPCParamInOutQPt = trackFull.getQ2Pt() - trackFull.getParamOut().getQ2Pt();

        // propagate TPC track and ITS-TPC track to outer matching at 60cm
        float deltaP0OuterITS = -999;
        float deltaP1OuterITS = -999;
        float deltaP2OuterITS = -999;
        float deltaP3OuterITS = -999;
        float deltaP4OuterITS = -999;
        if (idxITSCheck) {
          o2::track::TrackPar trackTmpOut(tracksITS[idxITSTrack].getParamOut());
          const bool propITSOk = propagator->propagateTo(trackTmpOut, mXOuterMatching, false, mMaxSnp, mCoarseStep, mMatType);
          if (propITSOk && trackTmp.rotate(trackTmpOut.getAlpha())) {
            const bool propTPCOk = propagator->propagateTo(trackTmp, mXOuterMatching, false, mMaxSnp, mCoarseStep, mMatType);
            if (propTPCOk) {
              // store delta parameters
              deltaP0OuterITS = trackTmp.getParam(0) - trackTmpOut.getParam(0);
              deltaP1OuterITS = trackTmp.getParam(1) - trackTmpOut.getParam(1);
              deltaP2OuterITS = trackTmp.getParam(2) - trackTmpOut.getParam(2);
              deltaP3OuterITS = trackTmp.getParam(3) - trackTmpOut.getParam(3);
              deltaP4OuterITS = trackTmp.getParam(4) - trackTmpOut.getParam(4);
            }
          }
        }
        // triggerMask bits:
        // 0x1: flat minimum-bias stream
        // 0x2: Tsallis stream sampled with TPC-only pT
        // 0x4: Tsallis stream sampled with ITS-TPC combined pT
        const int triggerMask = 0x1 * minBiasOk + 0x2 * writeData + 0x4 * writeDataITSTPC;

        float deltaP2ConstrVtx = -999;
        float deltaP3ConstrVtx = -999;
        float deltaP4ConstrVtx = -999;

        // cov of TPC track constrained at vertex
        float covTPCConstrVtxP2 = -999;
        float covTPCConstrVtxP3 = -999;
        float covTPCConstrVtxP4 = -999;

        // cov of ITS-TPC track at vertex
        float covITSTPCConstrVtxP2 = -999;
        float covITSTPCConstrVtxP3 = -999;
        float covITSTPCConstrVtxP4 = -999;

        float covTPCAtVertex0 = -999;
        float covTPCAtVertex1 = -999;

        const bool contributeToVertex = (idxITSTPC.back() != -1);
        if (hasITSTPC && contributeToVertex) {
          o2::track::TrackParCov trackITSTPCTmp = tracksITSTPC[idxITSTPC.front()];
          std::array<float, 2> dcaITSTPCTmp{-1, -1};
          if (propagator->propagateToDCA(vertex.getXYZ(), trackITSTPCTmp, propagator->getNominalBz(), mFineStep, mMatType, &dcaITSTPCTmp)) {
            o2::track::TrackParCov trackTPC = tracksTPC[iTrk];
            if (trackTPC.rotate(trackITSTPCTmp.getAlpha()) && propagator->propagateTo(trackTPC, trackITSTPCTmp.getX(), false, mMaxSnp, mFineStep, mMatType)) {
              // store covariance of TPC track at vertex
              covTPCAtVertex0 = trackTPC.getCovarElem(0, 0);
              covTPCAtVertex1 = trackTPC.getCovarElem(1, 1);

              trackTPC.update(vertex);
              deltaP2ConstrVtx = trackTPC.getParam(2) - trackITSTPCTmp.getParam(2);
              deltaP3ConstrVtx = trackTPC.getParam(3) - trackITSTPCTmp.getParam(3);
              deltaP4ConstrVtx = trackTPC.getParam(4) - trackITSTPCTmp.getParam(4);
              covTPCConstrVtxP2 = trackTPC.getCovarElem(2, 2);
              covTPCConstrVtxP3 = trackTPC.getCovarElem(3, 3);
              covTPCConstrVtxP4 = trackTPC.getCovarElem(4, 4);
              covITSTPCConstrVtxP2 = trackITSTPCTmp.getCovarElem(2, 2);
              covITSTPCConstrVtxP3 = trackITSTPCTmp.getCovarElem(3, 3);
              covITSTPCConstrVtxP4 = trackITSTPCTmp.getCovarElem(4, 4);
            }
          }
        }
        double vertexTime = vertex.getTimeStamp().getTimeStamp();
        double trackTime0 = trackFull.getTime0();
        // Optional payload (--store-full-trackpar, default off), persisted without covariance as TrackPar.
        // This statement and the main chain below fill ONE entry: TreeStream keeps its element index until "\n",
        // and the flag is constant for the job, so every entry has the same branch set (a varying set silently
        // drops entries). Keep both statements adjacent, with no return/continue in between, and keep the objects in
        // scope until the "\n" below (TreeStream stores pointers and reads them when the entry is filled).
        // tpcAtVtx = TPC track after the DCA step; its reference depends on the path:
        //   all tracks: DCA to (0,0,0);
        //   then, for ITS-TPC vertex contributors passing the ITS-TPC DCA cuts: DCA to the primary vertex;
        //   then, if also passing the combined DCA cut and having an ITS track: rotated to the ITS track frame and
        //   propagated to the X of the ITS-TPC track.
        // With the switch on, these three branches come first in the tree (compare by branch name, not position).
        o2::track::TrackPar tpcOutPar;
        o2::track::TrackPar trdInPar;
        o2::track::TrackPar tpcAtVtxPar;
        if (mStoreFullTrackPar) {
          tpcOutPar = tpcOutCov;
          trdInPar = trdInCov;
          tpcAtVtxPar = track;
          *mStreamer[iThread] << "treeTimeSeries"
                              << "tpcOut=" << tpcOutPar
                              << "trdIn=" << trdInPar
                              << "tpcAtVtx=" << tpcAtVtxPar;
        }
        *mStreamer[iThread] << "treeTimeSeries"
                            // DCAs
                            << "triggerMask=" << triggerMask
                            << "factorMinBias=" << factorMinBias
                            << "factorPt=" << factorPt
                            << "weight=" << weight
                            << "weight_ITSTPC=" << weightITSTPC
                            << "dcar_tpc_vertex=" << dcaTPCAtVertex
                            << "dcar_tpc=" << dca[0]
                            << "dcaz_tpc=" << dca[1]
                            << "dcar_itstpc=" << dcaITSTPC[0]
                            << "dcaz_itstpc=" << dcaITSTPC[1]
                            << "dcarW=" << dcarW
                            << "dcaZFromDeltaTime=" << dcaZFromDeltaTime
                            << "hasITSTPC=" << hasITSTPC
                            // vertex
                            << "vertex_x=" << vertex.getX()
                            << "vertex_y=" << vertex.getY()
                            << "vertex_z=" << vertex.getZ()
                            << "vertex_time=" << vertex.getTimeStamp().getTimeStamp()
                            << "vertex_nContributors=" << vertex.getNContributors()
                            // contributor counts of the same vertex (-1 without vertex) and TRD triggers closest to its BC range
                            << "vertex_nContributorsITS=" << nContribITS
                            << "vertex_nContributorsITSTPC=" << nContribITSTPC
                            << "vertex_nContributorsTRD=" << nContribTRD
                            << "trdTrigDBCBefore=" << trdTrigDBCBefore
                            << "trdTrigDBCAfter=" << trdTrigDBCAfter
                            // vertex BC (from its time, BC number from the TF start) and closest TRD triggers as BC differences to it
                            << "vertex_bc=" << vertexBC
                            << "trdTrigDBCVtxBefore=" << trdTrigDBCVtxBefore
                            << "trdTrigDBCVtxAfter=" << trdTrigDBCVtxAfter
                            << "isNearestVertex=" << isNearestVtx
                            // tpc track properties
                            << "pt=" << trkOrig.getPt()
                            << "qpt_ITSTPC=" << pt_ITS
                            << "tpc_timebin=" << trkOrig.getTime0()
                            << "qpt=" << trkOrig.getParam(4)
                            << "ncl=" << trkOrig.getNClusters()
                            << "ncl_shared=" << trkOrig.getNClusters()
                            << "tgl=" << trkOrig.getTgl()
                            << "side_type=" << typeSide
                            << "phi=" << trkOrig.getPhi()
                            << "clusterMask=" << clusterMask
                            << "dedxTPC=" << trkOrig.getdEdx()
                            << "chi2=" << trkOrig.getChi2()
                            << "mX=" << trkOrig.getX()
                            << "mX_ITS=" << mx_ITS
                            << "nClITS=" << nClITS
                            << "chi2ITS=" << chi2ITS
                            << "itsClusterSizes=" << itsClusterSizes
                            << "itsHasSharedClusters=" << itsHasSharedClusters
                            << "itsPattern=" << itsPattern
                            // D2: TRD tracklet data
                            << "trdPattern=" << trdPattern
                            << "nTRDTracklets=" << nTRDTracklets
                            << "trdTracklets=" << trdTrackletVec
                            << "trdCalibTracklets=" << trdCalibVec
                            // TPC out / TRD in on the common local X = 275 cm plane: status, matching chi2 and TRD - TPC residuals
                            // (the full TrackPar objects are written above, only with --store-full-trackpar)
                            << "tpcOutOK=" << tpcOutOK
                            << "trdInOK=" << trdInOK
                            << "chi2PhiTPCTRD=" << chi2PhiTPCTRD
                            << "chi2ZTPCTRD=" << chi2ZTPCTRD
                            << "deltaTRDTPC=" << deltaTRDTPC
                            // TRD in detector readout for this run (GRPECS): 1 yes, 0 no, 255 unknown
                            << "trdInReadout=" << mTRDInReadout
                            << "chi2match_ITSTPC=" << chi2match_ITSTPC
                            << "PID=" << trkOrig.getPID().getID()
                            // TPC cov at vertex (without vertex constrained)
                            << "covTPCAtVertex0=" << covTPCAtVertex0
                            << "covTPCAtVertex1=" << covTPCAtVertex1
                            // TPC cov at vertex (with vertex constrained)
                            << "covTPCConstrVtxP2=" << covTPCConstrVtxP2
                            << "covTPCConstrVtxP3=" << covTPCConstrVtxP3
                            << "covTPCConstrVtxP4=" << covTPCConstrVtxP4
                            // ITS-TPC cov at vertex (with vertex constrained)
                            << "covITSTPCConstrVtxP2=" << covITSTPCConstrVtxP2
                            << "covITSTPCConstrVtxP3=" << covITSTPCConstrVtxP3
                            << "covITSTPCConstrVtxP4=" << covITSTPCConstrVtxP4
                            // delta Parameter at vertex with TPC track constrained at vertex
                            << "deltaP2ConstrVtx=" << deltaP2ConstrVtx
                            << "deltaP3ConstrVtx=" << deltaP3ConstrVtx
                            << "deltaP4ConstrVtx=" << deltaP4ConstrVtx
                            //
                            << "deltaPar0=" << deltaP0
                            << "deltaPar1=" << deltaP1
                            << "deltaPar2=" << deltaP2
                            << "deltaPar3=" << deltaP3
                            << "deltaPar4=" << deltaP4
                            << "sigmaY2=" << sigmaY2
                            << "sigmaZ2=" << sigmaZ2
                            // meta
                            << "mult=" << mNTracksWindow[iTrk]
                            << "time_window_mult=" << mTimeWindowMUS
                            << "firstTFOrbit=" << mFirstTFOrbit
                            << "timeMS=" << mTimeMS
                            << "run=" << mRun
                            << "mVDrift=" << mVDrift
                            << "its_flag=" << int(gID)
                            << "sqrtChi2Match=" << chi2Match
                            // TOF cluster
                            << "tpcYDeltaAtTOF=" << tpcYDeltaAtTOF
                            << "tpcZDeltaAtTOF=" << tpcZDeltaAtTOF
                            << "mDXatTOF=" << std::get<1>(idxTPCTrackToTOFCluster[iTrk])
                            << "mDZatTOF=" << std::get<2>(idxTPCTrackToTOFCluster[iTrk])
                            << "mTOFLength=" << std::get<3>(idxTPCTrackToTOFCluster[iTrk])
                            << "mTOFSignal=" << std::get<4>(idxTPCTrackToTOFCluster[iTrk])
                            << "mDeltaTTOFTPC=" << std::get<5>(idxTPCTrackToTOFCluster[iTrk]) /// delta T- TPC TOF
                            << "vertexTime=" << vertexTime                                    /// time stamp assigned to the vertex
                            << "trackTime0=" << trackTime0                                    /// time stamp assigned to the track
                            << "TOFmask=" << std::get<6>(idxTPCTrackToTOFCluster[iTrk])       /// delta T- TPC TOF
                            << "TOFchannel=" << std::get<7>(idxTPCTrackToTOFCluster[iTrk])    /// TOF channel inside a sector
                            // TPC delta param
                            << "deltaTPCParamInOutTgl=" << deltaTPCParamInOutTgl
                            << "deltaTPCParamInOutQPt=" << deltaTPCParamInOutQPt
                            // delta parameter between ITS-TPC - TPC at 60 cm
                            << "deltaP0OuterITS=" << deltaP0OuterITS
                            << "deltaP1OuterITS=" << deltaP1OuterITS
                            << "deltaP2OuterITS=" << deltaP2OuterITS
                            << "deltaP3OuterITS=" << deltaP3OuterITS
                            << "deltaP4OuterITS=" << deltaP4OuterITS
                            << "mXOuterMatching=" << mXOuterMatching
                            // phi of ITS-TPC track at vertex
                            << "phiITSTPCAtVertex=" << phiITSTPCAtVertex
                            << "\n";
      }
    }
  }

  void sendOutput(ProcessingContext& pc)
  {
    mBufferDCA.mTSTPC.setStartTime(mTimeMS);
    mBufferDCA.mTSITSTPC.setStartTime(mTimeMS);
    pc.outputs().snapshot(Output{header::gDataOriginTPC, getDataDescriptionTimeSeries()}, mBufferDCA);
    // in case of ROOT output also store the TFinfo in the TTree
    if (!mDisableWriter) {
      o2::dataformats::TFIDInfo tfinfo;
      o2::base::TFIDInfoHelper::fillTFIDInfo(pc, tfinfo);
      pc.outputs().snapshot(Output{header::gDataOriginTPC, getDataDescriptionTPCTimeSeriesTFId()}, tfinfo);
    }
  }

  /// find for tpc tracks the nearest vertex
  void findNearesVertex(const gsl::span<const TrackTPC> tracksTPC, const gsl::span<const o2::dataformats::PrimaryVertex> vertices)
  {
    // create list of time bins of tracks
    const int nVertices = vertices.size();

    const int nTracks = tracksTPC.size();
    mNearestVtxTPC.clear();
    mNearestVtxTPC.resize(nTracks);

    // in case no vertices are found
    if (!nVertices) {
      std::fill(mNearestVtxTPC.begin(), mNearestVtxTPC.end(), -1);
      return;
    }

    // store timestamps of vertices. Assume vertices are already sorted in time!
    std::vector<float> times_vtx;
    times_vtx.reserve(nVertices);
    for (const auto& vtx : vertices) {
      times_vtx.emplace_back(vtx.getTimeStamp().getTimeStamp());
    }

    // loop over tpc tracks and find nearest vertex
    auto myThread = [&](int iThread) {
      for (int i = iThread; i < nTracks; i += mNThreads) {
        const float timeTrack = o2::tpc::ParameterElectronics::Instance().ZbinWidth * tracksTPC[i].getTime0();
        const auto lower = std::lower_bound(times_vtx.begin(), times_vtx.end(), timeTrack);
        int closestVtx = std::distance(times_vtx.begin(), lower);
        // if value is out of bounds use last value
        if (closestVtx == nVertices) {
          closestVtx -= 1;
        } else if (closestVtx > 0) {
          // if idx > 0 check preceeding value
          double diff1 = std::abs(timeTrack - *lower);
          double diff2 = std::abs(timeTrack - *(lower - 1));
          if (diff2 < diff1) {
            closestVtx -= 1;
          }
        }
        mNearestVtxTPC[i] = closestVtx;
      }
    };

    std::vector<std::thread> threads(mNThreads);
    for (int i = 0; i < mNThreads; i++) {
      threads[i] = std::thread(myThread, i);
    }

    // wait for the threads to finish
    for (auto& th : threads) {
      th.join();
    }
  }

  /// make bit mask of clusters
  std::vector<bool> makeClusterBitMask(const TrackTPC& track) const
  {
    std::vector<bool> tpcClusterMask(Mapper::PADROWS, false);
    const int nCl = track.getNClusterReferences();
    for (int j = 0; j < nCl; ++j) {
      uint8_t sector, padrow;
      uint32_t clusterIndexInRow;
      track.getClusterReference(mTPCTrackClIdx, j, sector, padrow, clusterIndexInRow);
      tpcClusterMask[padrow] = true;
    }
    return tpcClusterMask;
  }

  /// find number of neighbouring tracks for mult estimate
  void findNNeighbourTracks(const gsl::span<const TrackTPC> tracksTPC)
  {
    const float tpcTBinMUS = o2::tpc::ParameterElectronics::Instance().ZbinWidth; // 0.199606f; time bin in MUS
    const float windowTimeBins = mTimeWindowMUS / tpcTBinMUS;                     // number of neighbouring time bins to check

    // create list of time bins of tracks
    std::vector<float> times;
    const int nTracks = tracksTPC.size();
    times.reserve(nTracks);
    for (const auto& trk : tracksTPC) {
      times.emplace_back(trk.getTime0());
    }
    std::sort(times.begin(), times.end());

    mNTracksWindow.clear();
    mNTracksWindow.resize(nTracks);

    // loop over tpc tracks and count number of neighouring tracks
    auto myThread = [&](int iThread) {
      for (int i = iThread; i < nTracks; i += mNThreads) {
        const float t0 = tracksTPC[i].getTime0();
        const auto upperV0 = std::upper_bound(times.begin(), times.end(), t0 + windowTimeBins);
        const auto lowerV0 = std::lower_bound(times.begin(), times.end(), t0 - windowTimeBins);
        const int nMult = std::distance(times.begin(), upperV0) - std::distance(times.begin(), lowerV0);
        mNTracksWindow[i] = nMult;
      }
    };

    std::vector<std::thread> threads(mNThreads);
    for (int i = 0; i < mNThreads; i++) {
      threads[i] = std::thread(myThread, i);
    }

    // wait for the threads to finish
    for (auto& th : threads) {
      th.join();
    }
  }

  std::unordered_map<unsigned int, int> processVertices(const gsl::span<const o2::dataformats::PrimaryVertex> vertices, const gsl::span<const o2::dataformats::VtxTrackIndex> primMatchedTracks, const gsl::span<const o2::dataformats::VtxTrackRef> primMatchedTracksRef, const RecoContainer& recoData)
  {
    // storing collision vertex to ITS-TPC track index
    std::unordered_map<unsigned int, int> indicesITSTPC_vtx; // ITS-TPC track index -> collision vertex ID

    std::unordered_map<int, int> nContributors_ITS;    // ITS: vertex ID -> n contributors
    std::unordered_map<int, int> nContributors_ITSTPC; // ITS-TPC (and ITS-TPC-TRD, ITS-TPC-TOF, ITS-TPC-TRD-TOF): vertex ID -> n contributors
    std::unordered_map<int, int> nContributors_TRD;    // ITS-TPC-TRD (and ITS-TPC-TRD-TOF): vertex ID -> n TRD-matched PV contributors

    // loop over collisions
    if (!vertices.empty()) {
      for (const auto& ref : primMatchedTracksRef) {
        // loop over ITS and ITS-TPC sources
        const std::array<TrkSrc, 5> sources = {TrkSrc::ITSTPC, TrkSrc::ITSTPCTRD, TrkSrc::ITSTPCTOF, TrkSrc::ITSTPCTRDTOF, TrkSrc::ITS};
        for (auto source : sources) {
          const int vID = ref.getVtxID(); // vertex ID
          const int firstEntry = ref.getFirstEntryOfSource(source);
          const int nEntries = ref.getEntriesOfSource(source);
          // loop over all tracks belonging to the vertex
          for (int i = 0; i < nEntries; ++i) {
            const auto& matchedTrk = primMatchedTracks[i + firstEntry];
            bool pvCont = matchedTrk.isPVContributor();
            if (pvCont) {
              // store index of ITS-TPC track container and vertex ID
              auto refITSTPC = recoData.getSingleDetectorRefs(matchedTrk)[TrkSrc::ITSTPC];
              if (refITSTPC.isIndexSet()) {
                indicesITSTPC_vtx[refITSTPC] = vID;
                ++nContributors_ITSTPC[vID];
                // count TRD-matched PV contributors
                if (source == TrkSrc::ITSTPCTRD || source == TrkSrc::ITSTPCTRDTOF) {
                  ++nContributors_TRD[vID];
                }
              } else {
                ++nContributors_ITS[vID];
              }
            }
          }
        }
      }
    }

    // per-vertex contributor counts, also written per entry of the unbinned tree (vertex_nContributorsITS/ITSTPC/TRD)
    mNContributorsITS.assign(vertices.size(), 0);
    mNContributorsITSTPC.assign(vertices.size(), 0);
    mNContributorsTRD.assign(vertices.size(), 0);
    const int nVertices = vertices.size();
    for (const auto& [vID, n] : nContributors_ITS) {
      if (vID >= 0 && vID < nVertices) {
        mNContributorsITS[vID] = n;
      }
    }
    for (const auto& [vID, n] : nContributors_ITSTPC) {
      if (vID >= 0 && vID < nVertices) {
        mNContributorsITSTPC[vID] = n;
      }
    }
    for (const auto& [vID, n] : nContributors_TRD) {
      if (vID >= 0 && vID < nVertices) {
        mNContributorsTRD[vID] = n;
      }
    }

    // calculate statistics
    std::array<RobustAverage, 4> avgVtxITS;
    std::array<RobustAverage, 4> avgVtxITSTPC;
    for (int i = 0; i < avgVtxITS.size(); ++i) {
      avgVtxITS[i].reserve(vertices.size());
      avgVtxITSTPC[i].reserve(vertices.size());
    }
    for (int ivtx = 0; ivtx < vertices.size(); ++ivtx) {
      const auto& vtx = vertices[ivtx];
      const float itsFrac = nContributors_ITS[ivtx] / static_cast<float>(vtx.getNContributors());
      const float itstpcFrac = (nContributors_ITS[ivtx] + nContributors_ITSTPC[ivtx]) / static_cast<float>(vtx.getNContributors());

      const float itsMin = 0.2;
      const float itsMax = 0.8;
      if ((itsFrac > itsMin) && (itsFrac < itsMax)) {
        avgVtxITS[0].addValue(vtx.getX());
        avgVtxITS[1].addValue(vtx.getY());
        avgVtxITS[2].addValue(vtx.getZ());
        avgVtxITS[3].addValue(vtx.getNContributors());
      }

      const float itstpcMax = 0.95;
      if (itstpcFrac < itstpcMax) {
        avgVtxITSTPC[0].addValue(vtx.getX());
        avgVtxITSTPC[1].addValue(vtx.getY());
        avgVtxITSTPC[2].addValue(vtx.getZ());
        avgVtxITSTPC[3].addValue(vtx.getNContributors());
      }
    }

    // ITS
    mBufferDCA.nPrimVertices_ITS.front() = avgVtxITS[3].getValues().size();
    mBufferDCA.nVertexContributors_ITS_Median.front() = avgVtxITS[3].getMedian();
    mBufferDCA.nVertexContributors_ITS_RMS.front() = avgVtxITS[3].getStdDev();
    mBufferDCA.vertexX_ITS_Median.front() = avgVtxITS[0].getMedian();
    mBufferDCA.vertexY_ITS_Median.front() = avgVtxITS[1].getMedian();
    mBufferDCA.vertexZ_ITS_Median.front() = avgVtxITS[2].getMedian();
    mBufferDCA.vertexX_ITS_RMS.front() = avgVtxITS[0].getStdDev();
    mBufferDCA.vertexY_ITS_RMS.front() = avgVtxITS[1].getStdDev();
    mBufferDCA.vertexZ_ITS_RMS.front() = avgVtxITS[2].getStdDev();

    // ITS-TPC
    mBufferDCA.nPrimVertices_ITSTPC.front() = avgVtxITSTPC[3].getValues().size();
    mBufferDCA.nVertexContributors_ITSTPC_Median.front() = avgVtxITSTPC[3].getMedian();
    mBufferDCA.nVertexContributors_ITSTPC_RMS.front() = avgVtxITSTPC[3].getStdDev();
    mBufferDCA.vertexX_ITSTPC_Median.front() = avgVtxITSTPC[0].getMedian();
    mBufferDCA.vertexY_ITSTPC_Median.front() = avgVtxITSTPC[1].getMedian();
    mBufferDCA.vertexZ_ITSTPC_Median.front() = avgVtxITSTPC[2].getMedian();
    mBufferDCA.vertexX_ITSTPC_RMS.front() = avgVtxITSTPC[0].getStdDev();
    mBufferDCA.vertexY_ITSTPC_RMS.front() = avgVtxITSTPC[1].getStdDev();
    mBufferDCA.vertexZ_ITSTPC_RMS.front() = avgVtxITSTPC[2].getStdDev();

    // TRD matching fraction (summed over all vertices in this TF)
    int sumITSTPCBased = 0;
    int sumWithTRD = 0;
    for (int ivtx = 0; ivtx < vertices.size(); ++ivtx) {
      sumITSTPCBased += nContributors_ITSTPC[ivtx];
      sumWithTRD += nContributors_TRD[ivtx];
    }
    mBufferDCA.nITSTPCBasedPVContributors.front() = sumITSTPCBased;
    mBufferDCA.nITSTPCWithTRDPVContributors.front() = sumWithTRD;
    mBufferDCA.fracTRD.front() = (sumITSTPCBased > 0) ? static_cast<float>(sumWithTRD) / sumITSTPCBased : std::nanf("");

    // quantiles and truncated mean
    RobustAverage avg(vertices.size(), false);
    for (const auto& vtx : vertices) {
      if (vtx.getNContributors() > mMinTracksPerVertex) {
        // transform by n^0.5 to get more flat distribution
        avg.addValue(std::sqrt(vtx.getNContributors()));
      }
    }

    // nPrimVertices_Quantiles
    int sizeQ = mBufferDCA.nVertexContributors_Quantiles.size();
    const int nBinsQ = 20;
    if (sizeQ >= (nBinsQ + 3)) {
      for (int iq = 0; iq < nBinsQ; ++iq) {
        const float quantile = (iq + 1) / static_cast<float>(nBinsQ);
        const float val = avg.getQuantile(quantile, 1);
        mBufferDCA.nVertexContributors_Quantiles[iq] = val * val;
      }
      const float tr0 = avg.getTrunctedMean(0.05, 0.95);
      const float tr1 = avg.getTrunctedMean(0.1, 0.9);
      const float tr2 = avg.getTrunctedMean(0.2, 0.8);
      mBufferDCA.nVertexContributors_Quantiles[sizeQ - 3] = tr0 * tr0;
      mBufferDCA.nVertexContributors_Quantiles[sizeQ - 2] = tr1 * tr1;
      mBufferDCA.nVertexContributors_Quantiles[sizeQ - 1] = tr2 * tr2;
    }
    mBufferDCA.nPrimVertices.front() = vertices.size();

    return indicesITSTPC_vtx;
  }

  /// \return returns total number of stored values per TF
  int getNBins() const { return mBufferDCA.mTSTPC.getNBins(); }

  ValsdEdx getdEdxVars(bool useQMax, const TrackTPC& track) const
  {
    const float dedx = useQMax ? track.getdEdx().dEdxMaxTPC : track.getdEdx().dEdxTotTPC;
    const float dedxRatioNorm = mPID.getExpectedSignal(track, o2::track::PID::ID(o2::track::PID::Pion)) / dedx;
    float dedxNorm = (dedxRatioNorm > 0) ? std::log(mPID.getExpectedSignal(track, o2::track::PID::ID(o2::track::PID::Pion)) / dedx) : -1;
    // restrict to specified range
    if (std::abs(dedxNorm) > mMaxdEdxRatio) {
      dedxNorm = -1;
    }

    // get log(dedxRegion / dedx)
    float dedxIROC = -1;
    float dedxOROC1 = -1;
    float dedxOROC2 = -1;
    float dedxOROC3 = -1;
    if (dedx > 0) {
      dedxIROC = useQMax ? track.getdEdx().dEdxMaxIROC : track.getdEdx().dEdxTotIROC;
      dedxOROC1 = useQMax ? track.getdEdx().dEdxMaxOROC1 : track.getdEdx().dEdxTotOROC1;
      dedxOROC2 = useQMax ? track.getdEdx().dEdxMaxOROC2 : track.getdEdx().dEdxTotOROC2;
      dedxOROC3 = useQMax ? track.getdEdx().dEdxMaxOROC3 : track.getdEdx().dEdxTotOROC3;
      dedxIROC /= dedx;
      dedxOROC1 /= dedx;
      dedxOROC2 /= dedx;
      dedxOROC3 /= dedx;
      dedxIROC = (dedxIROC > 0) ? std::log(dedxIROC) : -1;
      dedxOROC1 = (dedxOROC1 > 0) ? std::log(dedxOROC1) : -1;
      dedxOROC2 = (dedxOROC2 > 0) ? std::log(dedxOROC2) : -1;
      dedxOROC3 = (dedxOROC3 > 0) ? std::log(dedxOROC3) : -1;

      // restrict to specified range
      if (std::abs(dedxIROC) > mMaxdEdxRegionRatio) {
        dedxIROC = -1;
      }
      if (std::abs(dedxOROC1) > mMaxdEdxRegionRatio) {
        dedxOROC1 = -1;
      }
      if (std::abs(dedxOROC2) > mMaxdEdxRegionRatio) {
        dedxOROC2 = -1;
      }
      if (std::abs(dedxOROC3) > mMaxdEdxRegionRatio) {
        dedxOROC3 = -1;
      }
    }
    return ValsdEdx{dedxNorm, dedxIROC, dedxOROC1, dedxOROC2, dedxOROC3};
  }
};

o2::framework::DataProcessorSpec getTPCTimeSeriesSpec(const bool disableWriter, const o2::base::Propagator::MatCorrType matType, const bool enableUnbinnedWriter, GTrackID::mask_t src)
{
  auto dataRequest = std::make_shared<DataRequest>();
  bool useMC = false;
  GTrackID::mask_t srcTracks = GTrackID::getSourcesMask("TPC,ITS,ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF") & src;
  dataRequest->requestTracks(srcTracks, useMC);
  if (src[GTrackID::TPC]) {
    dataRequest->requestClusters(GTrackID::getSourcesMask("TPC"), useMC);
  }
  // D2: request TRD tracklets for tracks with TRD contribution
  if (srcTracks[GTrackID::ITSTPCTRD] || srcTracks[GTrackID::ITSTPCTRDTOF]) {
    dataRequest->requestTRDTracklets(useMC);
  }

  bool tpcOnly = srcTracks == GTrackID::getSourcesMask("TPC");
  if (srcTracks.any() && !tpcOnly) {
    dataRequest->requestFT0RecPoints(useMC);
    dataRequest->requestPrimaryVertices(useMC);
  }

  const bool enableAskMatLUT = matType == o2::base::Propagator::MatCorrType::USEMatCorrLUT;
  auto ccdbRequest = std::make_shared<o2::base::GRPGeomRequest>(!disableWriter,                 // orbitResetTime
                                                                enableUnbinnedWriter,           // GRPECS only when the unbinned trdInReadout can be written
                                                                false,                          // GRPLHCIF
                                                                true,                           // GRPMagField
                                                                enableAskMatLUT,                // askMatLUT
                                                                o2::base::GRPGeomRequest::None, // geometry
                                                                dataRequest->inputs,
                                                                true,
                                                                true);

  o2::tpc::VDriftHelper::requestCCDBInputs(dataRequest->inputs);
  PressureTemperatureHelper::requestCCDBInputs(dataRequest->inputs);
  dataRequest->inputs.emplace_back("tpcSecFlucInfo", o2::header::gDataOriginTPC, "InfoMapSecFluc", 0, Lifetime::Condition, ccdbParamSpec(CDBTypeMap.at(CDBType::CalSecEdgeInfo), {}, 1));

  std::vector<OutputSpec> outputs;
  outputs.emplace_back(o2::header::gDataOriginTPC, getDataDescriptionTimeSeries(), 0, Lifetime::Sporadic);
  if (!disableWriter) {
    outputs.emplace_back(o2::header::gDataOriginTPC, getDataDescriptionTPCTimeSeriesTFId(), 0, Lifetime::Sporadic);
  }

  return DataProcessorSpec{
    "tpc-time-series",
    dataRequest->inputs,
    outputs,
    AlgorithmSpec{adaptFromTask<TPCTimeSeries>(ccdbRequest, disableWriter, matType, enableUnbinnedWriter, tpcOnly, dataRequest)},
    Options{
      {"min-momentum", VariantType::Float, 0.2f, {"Minimum momentum of the tracks"}},
      {"min-cluster", VariantType::Int, 80, {"Minimum number of clusters of the tracks"}},
      {"max-tgl", VariantType::Float, 1.4f, {"Maximum accepted tgl of the tracks"}},
      {"max-qPt", VariantType::Float, 5.f, {"Maximum abs(qPt) bin"}},
      {"max-snp", VariantType::Float, 0.85f, {"Maximum sinus(phi) for propagation"}},
      {"coarse-step", VariantType::Float, 5.f, {"Coarse step during track propagation"}},
      {"fine-step", VariantType::Float, 2.f, {"Fine step during track propagation"}},
      {"mX-coarse", VariantType::Float, 40.f, {"Perform coarse propagation up to this mx"}},
      {"max-tracks", VariantType::Int, -1, {"Number of maximum tracks to process"}},
      {"cut-DCA-median", VariantType::Float, 3.f, {"Cut on the DCA: abs(DCA-medianDCA)<cut-DCA-median"}},
      {"cut-DCA-RMS", VariantType::Float, 3.f, {"Sigma cut on the DCA"}},
      {"refX-for-sector", VariantType::Float, 108.475f, {"Reference local x position for the sector information (default centre of IROC)"}},
      {"refX-for-outer-ITS", VariantType::Float, 60.f, {"Reference local x position for matching at outer ITS"}},
      {"tgl-bins", VariantType::Int, 30, {"Number of tgl bins for time series variables"}},
      {"phi-bins", VariantType::Int, 54, {"Number of phi bins for time series variables"}},
      {"qPt-bins", VariantType::Int, 18, {"Number of qPt bins for time series variables"}},
      {"mult-bins", VariantType::Int, 25, {"Number of multiplicity bins for time series variables"}},
      {"mult-max", VariantType::Int, 50000, {"MAximum multiplicity bin"}},
      {"threads", VariantType::Int, 4, {"Number of parallel threads"}},
      {"max-ITS-TPC-DCAr", VariantType::Float, 0.2f, {"Maximum absolut DCAr value for ITS-TPC tracks"}},
      {"max-ITS-TPC-DCAz", VariantType::Float, 10.f, {"Maximum absolut DCAz value for ITS-TPC tracks - larger due to vertex spread"}},
      {"max-ITS-TPC-DCAr_comb", VariantType::Float, 0.2f, {"Maximum absolut DCAr value for ITS-TPC tracks to vertex for combined DCA"}},
      {"max-ITS-TPC-DCAz_comb", VariantType::Float, 0.2f, {"Maximum absolut DCAr value for ITS-TPC tracks to vertex for combined DCA"}},
      {"MIP-dedx", VariantType::Float, 50.f, {"MIP dEdx for MIP/dEdx monitoring"}},
      {"time-window-mult-mus", VariantType::Float, 50.f, {"Time window in micro s for multiplicity estimate"}},
      {"sqrts", VariantType::Float, 13600.f, {"Centre of mass energy used for downsampling"}},
      {"min-tracks-per-vertex", VariantType::Int, 6, {"Minimum number of tracks per vertex required"}},
      {"max-dedx-ratio", VariantType::Float, 0.3f, {"Maximum absolute log(dedx(pion)/dedx) ratio"}},
      {"max-dedx-region-ratio", VariantType::Float, 0.5f, {"Maximum absolute log(dedx(region)/dedx) ratio"}},
      {"sample-unbinned-tsallis", VariantType::Bool, false, {"Perform sampling of unbinned data based on Tsallis function"}},
      {"sampling-factor", VariantType::Float, 0.001f, {"Sampling factor in case sample-unbinned-tsallis is used"}},
      {"disable-min-bias-trigger", VariantType::Bool, false, {"Disable the minimum bias trigger for skimmed data"}},
      {"store-full-trackpar", VariantType::Bool, false, {"Experimental: store tpcOut, trdIn (common local X = 275 cm plane) and tpcAtVtx as TrackPar in the unbinned tree"}},
      {"out-file-unbinned", VariantType::String, "time_series_tracks.root", {"name of the output file for the unbinned data"}},
      {"max-occupancy-bins", VariantType::Int, 912, {"Maximum number of occupancy bins"}}}};
}

} // namespace tpc
} // end namespace o2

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

#include <vector>
#include <TStopwatch.h>
#include <TSystem.h>
#include <TFile.h>
#include <TTree.h>
#include <TMCProcess.h>
#include "DataFormatsGlobalTracking/RecoContainer.h"
#include "DataFormatsGlobalTracking/RecoContainerCreateTracksVariadic.h"
#include "DetectorsVertexing/SVertexerParams.h"
#include "ReconstructionDataFormats/TrackTPCITS.h"
#include "ReconstructionDataFormats/V0.h"
#include "ReconstructionDataFormats/GlobalTrackID.h"
#include "DataFormatsCalibration/MeanVertexObject.h"
#include "DetectorsBase/Propagator.h"
#include "DetectorsBase/GeometryManager.h"
#include "SimulationDataFormat/MCEventLabel.h"
#include "SimulationDataFormat/MCUtils.h"
#include "SimulationDataFormat/MCTrack.h"
#include "CommonDataFormat/BunchFilling.h"
#include "CommonUtils/NameConf.h"
#include "DataFormatsFT0/RecPoints.h"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/CCDBParamSpec.h"
#include "FT0Reconstruction/InteractionTag.h"
#include "DataFormatsITSMFT/DPLAlpideParam.h"
#include "DetectorsCommonDataFormats/DetID.h"
#include "DetectorsBase/GRPGeomHelper.h"
#include "GlobalTrackingStudy/TrackingStudy.h"
#include "TPCBase/ParameterElectronics.h"
#include "ReconstructionDataFormats/PrimaryVertex.h"
#include "DataFormatsFT0/RecPoints.h"
#include "DataFormatsITSMFT/TrkClusRef.h"
#include "CommonUtils/TreeStreamRedirector.h"
#include "ReconstructionDataFormats/VtxTrackRef.h"
#include "ReconstructionDataFormats/DCA.h"
#include "Steer/MCKinematicsReader.h"
#include "SimulationDataFormat/MCGenProperties.h"
#include "DCAFitter/DCAFitterN.h"
#include "MathUtils/fit.h"
#include "GlobalTrackingStudy/V0Ext.h"
#include "GlobalTrackingStudy/V0FullOutputParams.h"
#include "DataFormatsGlobalTracking/TrackV0Extended.h"
#include "DataFormatsITS/TrackITS.h"
#include "DataFormatsITSMFT/CompCluster.h"
#include "DataFormatsITSMFT/ROFRecord.h"
#include "DataFormatsITSMFT/TopologyDictionary.h"
#include "DataFormatsITSMFT/ClusterPattern.h"
#include "DataFormatsTOF/Cluster.h"
#include "DataFormatsTRD/TrackTRD.h"
#include "DataFormatsTRD/Tracklet64.h"
#include "DataFormatsTRD/TriggerRecord.h"
#include "CommonDataFormat/TFIDInfo.h"
#include "CommonConstants/PhysicsConstants.h"
#include "DetectorsBase/TFIDInfoHelper.h"
#include "TPCFastTransformPOD.h"
#include "TPCCalibration/VDriftHelper.h"
#include "CommonConstants/LHCConstants.h"
#include "MathUtils/Utils.h"
#include "CommonDataFormat/InteractionRecord.h"
#include <array>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include "GPUO2InterfaceConfiguration.h"
// #include "GPUSettingsO2.h"
#include "GPUParam.h"
#include "GPUParam.inc"
#include "GPUTPCGeometry.h"
#include "GPUO2InterfaceRefit.h"
#include "GPUO2InterfaceUtils.h"

namespace o2::svstudy
{

using namespace o2::framework;
using DetID = o2::detectors::DetID;
using DataRequest = o2::globaltracking::DataRequest;

using PVertex = o2::dataformats::PrimaryVertex;
using V2TRef = o2::dataformats::VtxTrackRef;
using VTIndex = o2::dataformats::VtxTrackIndex;
using GTrackID = o2::dataformats::GlobalTrackID;
using TBracket = o2::math_utils::Bracketf_t;
using V0ID = o2::dataformats::V0Index;

using timeEst = o2::dataformats::TimeStampWithError<float, float>;

class SVStudySpec final : public Task
{
 public:
  SVStudySpec(std::shared_ptr<DataRequest> dr, std::shared_ptr<o2::base::GRPGeomRequest> gr, GTrackID::mask_t src, bool useTPCCl, bool useMC, bool fullOutput)
    : mDataRequest(dr), mGGCCDBRequest(gr), mTracksSrc(src), mUseTPCCl(useTPCCl), mUseMC(useMC), mFullOutput(fullOutput) {}
  ~SVStudySpec() final = default;
  void init(InitContext& ic) final;
  void run(ProcessingContext& pc) final;
  void endOfStream(EndOfStreamContext& ec) final;
  void finaliseCCDB(ConcreteDataMatcher& matcher, void* obj) final;
  void process(o2::globaltracking::RecoContainer& recoData);
  o2::dataformats::V0Ext processV0(int iv, o2::globaltracking::RecoContainer& recoData);

 private:
  /// ITS cluster of the full output whose pattern bytes are in the TF's pattern stream
  struct ITSPattRequest {
    int prong;   ///< entry of the prong in FullOutput::prongs
    int cluster; ///< entry of the cluster in its clITS
    int index;   ///< index of the cluster in the TF
  };
  /// output of --full-output for one TF
  struct FullOutput {
    std::vector<o2::dataformats::TrackV0Extended> v0s;
    std::vector<std::array<int, 2>> v0Prongs;     ///< entries of the positive / negative prong of each V0 in prongs
    std::vector<o2::dataformats::V0Prong> prongs; ///< each track once (with its clusters), copied into its V0s at the end of the TF
    std::unordered_map<uint32_t, int> prongEntry; ///< prong entry of a global track ID (GTrackID::getRawWOFlags)
    std::vector<ITSPattRequest> pattRequests;
  };

  void updateTimeDependentParams(ProcessingContext& pc);
  bool refitV0(const V0ID& id, o2::dataformats::V0& v0, o2::globaltracking::RecoContainer& recoData);
  o2::track::TrackParCov getProngSeed(GTrackID gid, int vtxID, const o2::globaltracking::RecoContainer& recoData) const;
  const o2::dataformats::V0* getV0(int iv, o2::globaltracking::RecoContainer& recoData);
  void getTPCOccupancy(const PVertex& pv, float& occBef, float& occAft) const;
  void processFull(o2::globaltracking::RecoContainer& recoData, ProcessingContext& pc);
  bool passProngCuts(const V0ID& id, const o2::globaltracking::RecoContainer& recoData) const;
  bool passFarLegCuts(const V0ID& id, const o2::globaltracking::RecoContainer& recoData) const;
  int countCompatiblePVs(const V0ID& id, const o2::globaltracking::RecoContainer& recoData) const;
  int addProng(GTrackID gid, const o2::globaltracking::RecoContainer& recoData, FullOutput& out);
  const o2::MCTrack* getMCTrack(int source, int event, int track) const;
  void setV0Truth(o2::dataformats::TrackV0Extended& v0, const o2::dataformats::V0Prong& pos, const o2::dataformats::V0Prong& neg) const;
  void fillITSPatterns(const o2::globaltracking::RecoContainer& recoData, FullOutput& out) const;
  std::shared_ptr<DataRequest> mDataRequest;
  std::shared_ptr<o2::base::GRPGeomRequest> mGGCCDBRequest;
  bool mUseMC{false}; ///< MC flag
  std::unique_ptr<o2::utils::TreeStreamRedirector> mDBGOut;
  float mSelK0 = -1;
  bool mRefit = false;
  bool mUseTPCCl = false;
  bool mStudyTree = true;                                   ///< write svStudy.root
  bool mFullOutput = false;                                 ///< send the selected V0s with the raw clusters of their prongs
  std::vector<o2::dataformats::V0> mRefitV0s;               ///< refitted V0s of the TF (index = V0 finder entry), shared by svStudy.root and the full output
  std::vector<int8_t> mRefitStatus;                         ///< per V0 finder entry: -1 not refitted yet, 0 refit failed, 1 refitted
  const o2::gpu::TPCFastTransformPOD* mCorrMap = nullptr;   ///< TPC transformation of the TF (full output)
  const o2::itsmft::TopologyDictionary* mITSDict = nullptr; ///< ITS cluster dictionary (full output: which patterns to store)
  o2::InteractionRecord mTFStart{};                         ///< first BC of the TF
  mutable bool mNoDictWarned = false;
  size_t mNV0sFull = 0;    ///< V0s written with clusters
  size_t mNProngsFull = 0; ///< distinct prong tracks written
  size_t mNClTPCFull = 0;  ///< TPC clusters written (a track shared by several V0s once per V0)
  float mMaxEta = 0.8;
  float mBz = 0;
  int mNHBPerTF = 0;
  int mNTPCOccBinLength = 0; ///< TPC occ. histo bin length in TBs
  float mNTPCOccBinLengthInv = 0.f;
  float mTPCTBinMUSInv = 0.f;
  float mTPCTBinMUS = 0.f;
  float mTPCBin2Z = 0.f;                    ///< drift [cm] per TPC time bin of 8 BCs, as in the V0 finder (TPC-only prongs of a refit)
  o2::tpc::VDriftHelper mTPCVDriftHelper{}; ///< TPC drift velocity as in the V0 finder
  GTrackID::mask_t mTracksSrc{};
  o2::vertexing::DCAFitterN<2> mFitterV0;
  std::vector<float> mTBinClOccAft, mTBinClOccBef;
  std::unique_ptr<o2::steer::MCKinematicsReader> mcReader; // reader of MC information
  mutable bool mMCWarned = false;                          ///< a failed MC lookup was reported
  std::set<std::pair<int, int>> mMCEventsTF;               ///< MC (source, event) looked up in the TF, released at its end
  std::shared_ptr<o2::gpu::GPUParam> mParam = nullptr;
};

void SVStudySpec::init(InitContext& ic)
{
  o2::base::GRPGeomHelper::instance().setRequest(mGGCCDBRequest);
  mStudyTree = !ic.options().get<bool>("disable-study-tree");
  if (mStudyTree) {
    mDBGOut = std::make_unique<o2::utils::TreeStreamRedirector>("svStudy.root", "recreate");
  }
  mRefit = ic.options().get<bool>("refit");
  mSelK0 = ic.options().get<float>("sel-k0");
  mMaxEta = ic.options().get<float>("max-eta");
  if (mUseMC) {
    // MC truth needs the collision context and the kinematics of every source in the working directory; without them only the labels
    mcReader = std::make_unique<o2::steer::MCKinematicsReader>("collisioncontext.root");
    bool mcOK = mcReader->isInitialized() && mcReader->getDigitizationContext();
    if (mcOK) {
      for (const auto& prefix : mcReader->getDigitizationContext()->getSimPrefixes()) {
        const auto kineName = o2::base::NameConf::getMCKinematicsFileName(prefix);
        std::unique_ptr<TFile> kine(gSystem->AccessPathName(kineName.c_str()) ? nullptr : TFile::Open(kineName.c_str()));
        auto kineTree = (kine && !kine->IsZombie()) ? dynamic_cast<TTree*>(kine->Get("o2sim")) : nullptr;
        if (!kineTree || !kineTree->GetBranch("MCTrack")) {
          mcOK = false;
        }
      }
    }
    if (!mcOK) {
      LOGP(warning, "MC: no collisioncontext.root or kinematics files in the working directory, MC labels without the MC truth");
      mcReader.reset();
    }
  }
}

void SVStudySpec::run(ProcessingContext& pc)
{
  o2::globaltracking::RecoContainer recoData;
  recoData.collectData(pc, *mDataRequest.get()); // select tracks of needed type, with minimal cuts, the real selected will be done in the vertexer
  updateTimeDependentParams(pc);                 // Make sure this is called after recoData.collectData, which may load some conditions

  size_t occupancyMapSizeBytes = o2::gpu::GPUO2InterfaceRefit::fillOccupancyMapGetSize(mNHBPerTF, mParam.get());
  gsl::span<const unsigned int> TPCRefitterOccMap = recoData.occupancyMapTPC;
  o2::gpu::GPUO2InterfaceUtils::paramUseExternalOccupancyMap(mParam.get(), mNHBPerTF, TPCRefitterOccMap.data(), occupancyMapSizeBytes);

  mTBinClOccBef.resize(1);
  mTBinClOccAft.resize(1);
  if (recoData.inputsTPCclusters && mUseTPCCl) {
    mNTPCOccBinLength = mParam->rec.tpc.occupancyMapTimeBins;
    mTBinClOccBef.clear();
    mTBinClOccAft.clear();
    // prepare TPC occupancy data
    if (mNTPCOccBinLength > 1 && recoData.occupancyMapTPC.size()) {
      mNTPCOccBinLengthInv = 1. / mNTPCOccBinLength;
      int nTPCBins = mNHBPerTF * o2::constants::lhc::LHCMaxBunches / 8, ninteg = 0;
      int nTPCOccBins = nTPCBins * mNTPCOccBinLengthInv, sumBins = std::max(1, int(o2::constants::lhc::LHCMaxBunches / 8 * mNTPCOccBinLengthInv));
      mTBinClOccAft.resize(nTPCOccBins);
      mTBinClOccBef.resize(nTPCOccBins);
      float sm = 0., tb = 0.5 * mNTPCOccBinLength;
      std::vector<float> mltHistTB(nTPCOccBins);
      for (int i = 0; i < nTPCOccBins; i++) {
        mltHistTB[i] = mParam->GetUnscaledMult(tb);
        tb += mNTPCOccBinLength;
      }
      for (int i = nTPCOccBins; i--;) {
        sm += mltHistTB[i];
        if (i + sumBins < nTPCOccBins) {
          sm -= mltHistTB[i + sumBins];
        }
        mTBinClOccAft[i] = sm;
      }
      sm = 0;
      for (int i = 0; i < nTPCOccBins; i++) {
        sm += mltHistTB[i];
        if (i - sumBins > 0) {
          sm -= mltHistTB[i - sumBins];
        }
        mTBinClOccBef[i] = sm;
      }
    }
  }

  // the V0 finder sends only the V0 indices unless svertexer.createFullV0s: then every V0 is refitted, once per TF for both outputs
  const auto nv0 = recoData.getV0sIdx().size();
  if (nv0 > recoData.getV0s().size()) {
    mRefit = true;
  }
  if (mRefit) {
    mRefitStatus.assign(nv0, -1);
    mRefitV0s.resize(nv0);
  }

  if (mStudyTree) {
    process(recoData);
  }
  if (mFullOutput) {
    processFull(recoData, pc);
  }
  // the MC reader keeps every event it loaded: release those of this TF (both outputs; a later TF reloads them if needed)
  for (const auto& [src, ev] : mMCEventsTF) {
    mcReader->releaseTracksForSourceAndEvent(src, ev);
  }
  mMCEventsTF.clear();
}

void SVStudySpec::updateTimeDependentParams(ProcessingContext& pc)
{
  o2::base::GRPGeomHelper::instance().checkUpdates(pc);
  static bool initOnceDone = false;
  if (!initOnceDone) { // this params need to be queried only once
    initOnceDone = true;
    const auto& svparam = o2::vertexing::SVertexerParams::Instance();
    svparam.checkCollinearType();
    // Note: reading of the ITS AlpideParam needed for ITS timing is done by the RecoContainer
    mFitterV0.setBz(mBz);
    mFitterV0.setOldMode(svparam.oldDCAFitterMode);
    mFitterV0.setUseAbsDCA(svparam.useAbsDCA);
    mFitterV0.setPropagateToPCA(false);
    mFitterV0.setMaxR(svparam.maxRIni);
    mFitterV0.setMinParamChange(svparam.minParamChange);
    mFitterV0.setMinRelChi2Change(svparam.minRelChi2Change);
    mFitterV0.setMaxDZIni(svparam.maxDZIni);
    mFitterV0.setMaxDXYIni(svparam.maxDXYIni);
    mFitterV0.setMaxChi2(svparam.maxChi2);
    mFitterV0.setMatCorrType(o2::base::Propagator::MatCorrType(svparam.matCorr));
    mFitterV0.setUsePropagator(svparam.usePropagator);
    mFitterV0.setRefitWithMatCorr(svparam.refitWithMatCorr);
    mFitterV0.setMaxStep(svparam.maxStep);
    mFitterV0.setMaxSnp(svparam.maxSnp);
    mFitterV0.setMinXSeed(svparam.minXSeed);

    mNHBPerTF = o2::base::GRPGeomHelper::instance().getGRPECS()->getNHBFPerTF();
    if (!mParam) {
      // for occupancy estimator
      mParam = o2::gpu::GPUO2InterfaceUtils::getFullParamShared(0.f, mNHBPerTF);
    }
    auto& elParam = o2::tpc::ParameterElectronics::Instance();
    mTPCTBinMUS = elParam.ZbinWidth;
    mTPCTBinMUSInv = 1. / elParam.ZbinWidth; // 1./TPC bin in microseconds
  }
  if (mTracksSrc[GTrackID::TPC]) { // drift velocity for the TPC-only prongs of a refit, requested only with TPC tracks (as in the V0 finder)
    mTPCVDriftHelper.extractCCDBInputs(pc);
    if (mTPCVDriftHelper.isUpdated()) {
      // same float arithmetic as SVertexer::setTPCVDrift / setTPCTBin
      const float mus2TB = 1.f / (8 * o2::constants::lhc::LHCBunchSpacingMUS);
      mTPCBin2Z = mTPCVDriftHelper.getVDriftObject().getVDrift() / mus2TB;
      mTPCVDriftHelper.acknowledgeUpdate();
    }
  }
  mBz = o2::base::Propagator::Instance()->getNominalBz();
  mFitterV0.setBz(mBz);
  if (mFullOutput) {
    mCorrMap = &o2::gpu::TPCFastTransformPOD::get(pc.inputs().get<const char*>("corrMap"));
  }
}

o2::dataformats::V0Ext SVStudySpec::processV0(int iv, o2::globaltracking::RecoContainer& recoData)
{
  o2::dataformats::V0Ext v0ext;
  auto invalidate = [&v0ext]() { v0ext.v0ID.setVertexID(-1); };

  auto v0s = recoData.getV0s();
  auto v0IDs = recoData.getV0sIdx();
  static int tfID = 0;

  const auto& v0id = v0IDs[iv];
  if (mRefit) {
    const auto* v0refit = getV0(iv, recoData);
    if (!v0refit) {
      invalidate();
      return v0ext;
    }
    v0ext.v0 = *v0refit;
  }
  const auto& v0sel = mRefit ? v0ext.v0 : v0s[iv];
  if (mMaxEta < std::abs(v0sel.getEta())) {
    invalidate();
    return v0ext;
  }
  if (mSelK0 > 0 && std::abs(std::sqrt(v0sel.calcMass2AsK0()) - 0.497) > mSelK0) {
    invalidate();
    return v0ext;
  }
  if (!mRefit) {
    v0ext.v0 = v0sel;
  }
  v0ext.v0ID = v0id;
  const auto clRefs = recoData.getTPCTracksClusterRefs();
  o2::MCCompLabel lb[2];
  const o2::MCTrack* mcTrks[2] = {nullptr, nullptr};
  for (int ip = 0; ip < 2; ip++) {
    auto& prInfo = v0ext.prInfo[ip];
    auto gid = v0ext.v0ID.getProngID(ip);
    auto gidset = recoData.getSingleDetectorRefs(gid);
    lb[ip] = recoData.getTrackMCLabel(gid);
    if (lb[ip].isValid()) {
      prInfo.corrGlo = !lb[ip].isFake();
    }
    // get TPC tracks, if any
    if (gidset[GTrackID::TPC].isSourceSet()) {
      const auto& tpcTr = recoData.getTPCTrack(gidset[GTrackID::TPC]);
      prInfo.trackTPC = tpcTr;
      prInfo.nClTPC = tpcTr.getNClusters();
      lb[ip] = recoData.getTrackMCLabel(gidset[GTrackID::TPC]);
      if (lb[ip].isValid()) {
        prInfo.corrTPC = !lb[ip].isFake();
      }
      if (mParam && mUseTPCCl) {
        uint8_t clSect = 0, clRow = 0;
        uint32_t clIdx = 0;
        tpcTr.getClusterReference(clRefs, tpcTr.getNClusterReferences() - 1, clSect, clRow, clIdx);
        const auto& clus = recoData.getTPCClusters().clusters[clSect][clRow][clIdx];
        prInfo.lowestRow = clRow;
        int npads = o2::gpu::GPUTPCGeometry::NPads(clRow);
        prInfo.padFromEdge = uint8_t(clus.getPad());
        if (prInfo.padFromEdge > npads / 2) {
          prInfo.padFromEdge = npads - 1 - prInfo.padFromEdge;
        }
      }
    }
    // get ITS tracks, if any
    if (gid.includesDet(DetID::ITS)) {
      auto gidITS = recoData.getITSContributorGID(gid);
      if (gidset[GTrackID::ITS].isSourceSet()) {
        const auto& itsTr = recoData.getITSTrack(gidset[GTrackID::ITS]);
        prInfo.nClITS = itsTr.getNClusters();
        lb[ip] = recoData.getTrackMCLabel(gidset[GTrackID::ITS]);
        if (lb[ip].isValid()) {
          prInfo.corrITS = !lb[ip].isFake();
        }
        for (int il = 0; il < 7; il++) {
          if (itsTr.hasHitOnLayer(il)) {
            prInfo.pattITS |= 0x1 << il;
          }
        }
      } else {
        const auto& itsTrf = recoData.getITSABRefs()[gidset[GTrackID::ITSAB]];
        prInfo.nClITS = itsTrf.getNClusters();
        lb[ip] = recoData.getTrackMCLabel(gidset[GTrackID::ITSAB]);
        if (lb[ip].isValid()) {
          prInfo.corrITS = !lb[ip].isFake();
        }
        for (int il = 0; il < 7; il++) {
          if (itsTrf.hasHitOnLayer(il)) {
            prInfo.pattITS |= 0x1 << il;
          }
        }
        prInfo.pattITS |= 0x1 << 31; // flag AB
      }
      if (gidset[GTrackID::ITSTPC].isSourceSet()) {
        auto mtc = recoData.getTPCITSTrack(gidset[GTrackID::ITSTPC]);
        lb[ip] = recoData.getTrackMCLabel(gidset[GTrackID::ITSTPC]);
        prInfo.chi2ITSTPC = mtc.getChi2Match();
        if (lb[ip].isValid()) {
          prInfo.corrITSTPC = !lb[ip].isFake();
        }
      }
    }
    if (mcReader && lb[ip].isValid()) { // temp store of mctrks
      mMCEventsTF.emplace(lb[ip].getSourceID(), lb[ip].getEventID());
      mcTrks[ip] = getMCTrack(lb[ip].getSourceID(), lb[ip].getEventID(), lb[ip].getTrackID());
    }
  }
  if (mcReader && (mcTrks[0] != nullptr) && (mcTrks[1] != nullptr)) {
    // check majority vote on mother particle otherwise leave pdg -1
    if (lb[0].getSourceID() == lb[1].getSourceID() && lb[0].getEventID() == lb[1].getEventID() &&
        mcTrks[0]->getMotherTrackId() == mcTrks[1]->getMotherTrackId() && mcTrks[0]->getMotherTrackId() >= 0) {
      const auto mother = getMCTrack(lb[0].getSourceID(), lb[0].getEventID(), mcTrks[0]->getMotherTrackId());
      v0ext.mcPID = mother->GetPdgCode();
    }
  }
  return v0ext;
}

void SVStudySpec::process(o2::globaltracking::RecoContainer& recoData)
{
  auto v0IDs = recoData.getV0sIdx();
  auto nv0 = v0IDs.size();
  std::map<int, std::vector<int>> pv2sv;
  static int tfID = 0;
  for (int iv = 0; iv < nv0; iv++) {
    const auto v0id = v0IDs[iv];
    pv2sv[v0id.getVertexID()].push_back(iv);
  }
  std::vector<o2::dataformats::V0Ext> v0extVec;
  for (auto it : pv2sv) {
    int pvID = it.first;
    auto& vv = it.second;
    if (pvID < 0 || vv.size() == 0) {
      continue;
    }
    v0extVec.clear();
    for (int iv0 : vv) {
      auto v0ext = processV0(iv0, recoData);
      if (v0ext.v0ID.getVertexID() < 0) {
        continue;
      }
      v0extVec.push_back(v0ext);
    }
    if (v0extVec.size()) {
      const auto& pv = recoData.getPrimaryVertex(pvID);
      float tpcOccBef = 0., tpcOccAft = 0.;
      getTPCOccupancy(pv, tpcOccBef, tpcOccAft);

      (*mDBGOut) << "v0"
                 << "orbit=" << recoData.startIR.orbit << "tfID=" << tfID << "tpcOccBef=" << tpcOccBef << "tpcOccAft=" << tpcOccAft
                 << "v0Ext=" << v0extVec
                 << "pv=" << pv
                 << "\n";
    }
  }
  tfID++;
}

bool SVStudySpec::refitV0(const V0ID& id, o2::dataformats::V0& v0, o2::globaltracking::RecoContainer& recoData)
{
  auto seedP = getProngSeed(id.getProngID(0), id.getVertexID(), recoData);
  auto seedN = getProngSeed(id.getProngID(1), id.getVertexID(), recoData);
  bool isTPConly = (id.getProngID(0).getSource() == GTrackID::TPC) || (id.getProngID(1).getSource() == GTrackID::TPC);
  const auto& svparam = o2::vertexing::SVertexerParams::Instance();
  if (svparam.mTPCTrackPhotonTune && isTPConly) {
    mFitterV0.setMaxDZIni(svparam.mTPCTrackMaxDZIni);
    mFitterV0.setMaxDXYIni(svparam.mTPCTrackMaxDXYIni);
    mFitterV0.setMaxChi2(svparam.getTPCPhotonMaxChi2());
    mFitterV0.setCollinearMode(svparam.mCollinearType);
  }
  int nCand = mFitterV0.process(seedP, seedN);
  if (svparam.mTPCTrackPhotonTune && isTPConly) { // restore
    // Reset immediately to the defaults
    mFitterV0.setMaxDZIni(svparam.maxDZIni);
    mFitterV0.setMaxDXYIni(svparam.maxDXYIni);
    mFitterV0.setMaxChi2(svparam.maxChi2);
    mFitterV0.setCollinearMode(o2::vertexing::DCAFitterN<2>::CollinearOff);
  }
  if (nCand == 0) { // discard this pair
    return false;
  }
  const int cand = 0;
  if (!mFitterV0.isPropagateTracksToVertexDone(cand) && !mFitterV0.propagateTracksToVertex(cand)) {
    return false;
  }
  const auto& trPProp = mFitterV0.getTrack(0, cand);
  const auto& trNProp = mFitterV0.getTrack(1, cand);
  std::array<float, 3> pP{}, pN{};
  trPProp.getPxPyPzGlo(pP);
  trNProp.getPxPyPzGlo(pN);
  std::array<float, 3> pV0 = {pP[0] + pN[0], pP[1] + pN[1], pP[2] + pN[2]};
  if (mFitterV0.getCollinearModeUsed() >= o2::vertexing::DCAFitterN<2>::CollinearConstrained) { // as in the SVertexer
    mFitterV0.createParentTrackPar(cand).getPxPyPzGlo(pV0);
  }
  auto p2V0 = pV0[0] * pV0[0] + pV0[1] * pV0[1] + pV0[2] * pV0[2];
  const auto& pv = recoData.getPrimaryVertex(id.getVertexID());
  const auto v0XYZ = mFitterV0.getPCACandidatePos(cand);
  float dx = v0XYZ[0] - pv.getX(), dy = v0XYZ[1] - pv.getY(), dz = v0XYZ[2] - pv.getZ(), prodXYZv0 = dx * pV0[0] + dy * pV0[1] + dz * pV0[2];
  float cosPA = prodXYZv0 / std::sqrt((dx * dx + dy * dy + dz * dz) * p2V0);
  new (&v0) o2::dataformats::V0(v0XYZ, pV0, mFitterV0.calcPCACovMatrixFlat(cand), trPProp, trNProp);
  v0.setDCA(mFitterV0.getChi2AtPCACandidate(cand));
  v0.setCosPA(cosPA);
  return true;
}

o2::track::TrackParCov SVStudySpec::getProngSeed(GTrackID gid, int vtxID, const o2::globaltracking::RecoContainer& recoData) const
{
  // prong track as the V0 finder fits it (SVertexer::processTPCTrack, correctTPCTrack): a TPC-only track with clusters on one side
  // only is shifted in z from its time0 to the time of the vertex of the V0, its z error enlarged by the vertex time error; one with
  // clusters on both sides keeps its z, the error enlarged by half its time window. Equal to the finder's V0s for its default settings
  // and the same svertexer.* parameters: the V0 copies the finder adds for cascades at another vertex keep the fit of the original V0,
  // here they are refitted at their own vertex (differs only with svertexer.mSkipTPCOnlyCascade=false and a TPC-only prong)
  auto seed = recoData.getTrackParam(gid);
  if (gid.getSource() != GTrackID::TPC) {
    return seed;
  }
  const auto& trTPC = recoData.getTPCTrack(gid);
  const float mus2TB = 1.f / (8 * o2::constants::lhc::LHCBunchSpacingMUS);
  float tTB = trTPC.getTime0();
  float tTBErr = 0.5f * (trTPC.getDeltaTBwd() + trTPC.getDeltaTFwd());
  if (!trTPC.hasBothSidesClusters()) {
    const auto& ts = recoData.getPrimaryVertex(vtxID).getTimeStamp();
    tTB = ts.getTimeStamp() * mus2TB;
    tTBErr = ts.getTimeStampError() * mus2TB;
  }
  const float dDrift = (tTB - trTPC.getTime0()) * mTPCBin2Z;
  const float driftErr = tTBErr * mTPCBin2Z;
  seed.setZ(trTPC.getZ() + (trTPC.hasASideClustersOnly() ? dDrift : -dDrift));
  seed.setCov(seed.getSigmaZ2() + driftErr * driftErr, o2::track::kSigZ2);
  return seed;
}

const o2::dataformats::V0* SVStudySpec::getV0(int iv, o2::globaltracking::RecoContainer& recoData)
{
  // the V0 of the finder if it sent them (svertexer.createFullV0s), else the refit of this device, done once per TF
  if (!mRefit) {
    return &recoData.getV0s()[iv];
  }
  if (mRefitStatus[iv] < 0) {
    mRefitStatus[iv] = refitV0(recoData.getV0sIdx()[iv], mRefitV0s[iv], recoData) ? 1 : 0;
  }
  return mRefitStatus[iv] ? &mRefitV0s[iv] : nullptr;
}

void SVStudySpec::getTPCOccupancy(const PVertex& pv, float& occBef, float& occAft) const
{
  // TPC clusters before / after the time of the primary vertex (0 without the TPC occupancy map)
  occBef = occAft = 0.f;
  if (mTBinClOccBef.empty() || mTBinClOccAft.empty()) {
    return;
  }
  int tb = pv.getTimeStamp().getTimeStamp() * mTPCTBinMUSInv * mNTPCOccBinLengthInv;
  occBef = tb < 0 ? mTBinClOccBef[0] : (tb >= mTBinClOccBef.size() ? mTBinClOccBef.back() : mTBinClOccBef[tb]);
  occAft = tb < 0 ? mTBinClOccAft[0] : (tb >= mTBinClOccAft.size() ? mTBinClOccAft.back() : mTBinClOccAft[tb]);
}

bool SVStudySpec::passProngCuts(const V0ID& id, const o2::globaltracking::RecoContainer& recoData) const
{
  // cuts that need only the prong tracks: applied before the refit
  const auto& par = V0FullOutputParams::Instance();
  int charge[2] = {0, 0};
  for (int ip = 0; ip < 2; ip++) {
    const auto gid = id.getProngID(ip);
    charge[ip] = recoData.getTrackParam(gid).getCharge();
    const auto refs = recoData.getSingleDetectorRefs(gid);
    const bool hasTPC = refs[GTrackID::TPC].isIndexSet();
    if (par.requireTPCBoth && !hasTPC) {
      return false;
    }
    if (hasTPC && recoData.getTPCTrack(refs[GTrackID::TPC]).getNClusters() < par.minTPCClusters) {
      return false;
    }
  }
  return !par.requireOppositeCharges || charge[0] * charge[1] < 0;
}

bool SVStudySpec::passFarLegCuts(const V0ID& id, const o2::globaltracking::RecoContainer& recoData) const
{
  // far V0s: both legs with at least minTPCClustersFar TPC clusters
  const auto& par = V0FullOutputParams::Instance();
  for (int ip = 0; ip < 2; ip++) {
    const auto refs = recoData.getSingleDetectorRefs(id.getProngID(ip));
    if (!refs[GTrackID::TPC].isIndexSet() || recoData.getTPCTrack(refs[GTrackID::TPC]).getNClusters() < par.minTPCClustersFar) {
      return false;
    }
  }
  return true;
}

namespace
{
/// MC truth of a particle: PDG code, momentum and point at its production
void fillMCTruth(const o2::MCTrack& trk, int& pdg, float (&p)[3], float (&vtx)[3])
{
  pdg = trk.GetPdgCode();
  p[0] = trk.Px();
  p[1] = trk.Py();
  p[2] = trk.Pz();
  vtx[0] = trk.Vx();
  vtx[1] = trk.Vy();
  vtx[2] = trk.Vz();
}

} // namespace

int SVStudySpec::addProng(GTrackID gid, const o2::globaltracking::RecoContainer& recoData, FullOutput& out)
{
  // each track is built once per TF (the V0s sharing it get copies of the same entry at the end of the TF)
  const auto found = out.prongEntry.find(gid.getRawWOFlags());
  if (found != out.prongEntry.end()) {
    return found->second;
  }
  const int entry = out.prongs.size();
  out.prongEntry[gid.getRawWOFlags()] = entry;
  auto& prong = out.prongs.emplace_back();
  prong.gid = gid;
  prong.track = recoData.getTrackParam(gid);
  float t = 0.f;
  float tErr = 0.f;
  recoData.getTrackTime(gid, t, tErr);
  if (gid.getSource() == GTrackID::TPC) { // TPC-only tracks give their time in time bins
    t *= mTPCTBinMUS;
    tErr *= mTPCTBinMUS;
  }
  prong.timeMUS = t;
  prong.timeErrMUS = tErr;
  if (mUseMC) {
    prong.mcLabel = recoData.getTrackMCLabel(gid);
    if (mcReader && prong.mcLabel.isValid()) {
      mMCEventsTF.emplace(prong.mcLabel.getSourceID(), prong.mcLabel.getEventID());
      if (const auto* mcTrk = getMCTrack(prong.mcLabel.getSourceID(), prong.mcLabel.getEventID(), prong.mcLabel.getTrackID())) {
        fillMCTruth(*mcTrk, prong.mcPDG, prong.mcP, prong.mcVtx);
      }
    }
  }
  const auto refs = recoData.getSingleDetectorRefs(gid);
  if (refs[GTrackID::ITSTPC].isIndexSet()) {
    prong.chi2ITSTPC = recoData.getTPCITSTrack(refs[GTrackID::ITSTPC]).getChi2Match();
  }
  // TPC: the attached clusters, in the order of the track's cluster references
  if (refs[GTrackID::TPC].isIndexSet()) {
    const auto& trk = recoData.getTPCTrack(refs[GTrackID::TPC]);
    prong.tpc = trk;
    prong.flags |= o2::dataformats::V0Prong::HasTPC;
    const auto& clusters = recoData.getTPCClusters();
    const auto clRefs = recoData.getTPCTracksClusterRefs();
    prong.clTPC.reserve(trk.getNClusterReferences());
    for (int j = 0; j < trk.getNClusterReferences(); j++) {
      uint8_t sector = 0;
      uint8_t row = 0;
      uint32_t clIdx = 0;
      trk.getClusterReference(clRefs, j, sector, row, clIdx);
      auto& cl = prong.clTPC.emplace_back();
      cl.cl = clusters.clusters[sector][row][clIdx];
      cl.sector = sector;
      cl.row = row;
      if (!recoData.clusterShMapTPC.empty()) {
        cl.shMap = recoData.clusterShMapTPC[clusters.clusterOffset[sector][row] + clIdx];
      }
    }
  }
  // ITS: clusters of the ITS track, or of the afterburner tracklet attached in the ITS-TPC matching
  std::vector<int> itsIndices;
  if (refs[GTrackID::ITS].isIndexSet()) {
    const auto& trk = recoData.getITSTrack(refs[GTrackID::ITS]);
    const auto clRefs = recoData.getITSTracksClusterRefs();
    for (int i = 0; i < trk.getNumberOfClusters(); i++) {
      itsIndices.push_back(clRefs[trk.getFirstClusterEntry() + i]);
    }
    prong.flags |= o2::dataformats::V0Prong::HasITS;
  } else if (refs[GTrackID::ITSAB].isIndexSet()) {
    const auto& ab = recoData.getITSABRef(refs[GTrackID::ITSAB]);
    const auto clRefs = recoData.getITSABClusterRefs();
    for (int i = 0; i < ab.getEntries(); i++) {
      itsIndices.push_back(clRefs[ab.getFirstEntry() + i]);
    }
    prong.flags |= o2::dataformats::V0Prong::HasITS | o2::dataformats::V0Prong::ITSAB;
  }
  const auto itsClusters = recoData.getITSClusters();
  const auto rofs = recoData.getITSClustersROFRecords();
  for (const int idx : itsIndices) {
    if (idx < 0 || idx >= (int)itsClusters.size()) {
      continue;
    }
    const auto& c = itsClusters[idx];
    auto& cl = prong.clITS.emplace_back();
    cl.chipID = c.getSensorID();
    cl.row = c.getRow();
    cl.col = c.getCol();
    cl.pattID = c.getPatternID();
    if (c.getPatternID() == o2::itsmft::CompCluster::InvalidPatternID || (mITSDict && mITSDict->isGroup(c.getPatternID()))) {
      out.pattRequests.push_back({entry, int(prong.clITS.size()) - 1, idx}); // pattern bytes in the TF's pattern stream, copied by fillITSPatterns
    }
    auto rof = std::upper_bound(rofs.begin(), rofs.end(), idx, [](int v, const o2::itsmft::ROFRecord& r) { return v < r.getFirstEntry(); });
    if (rof != rofs.begin()) {
      cl.rofBC = std::prev(rof)->getBCData().differenceInBC(mTFStart);
    }
  }
  // TOF: the matched cluster
  if (refs[GTrackID::TOF].isIndexSet()) {
    const auto tofClusters = recoData.getTOFClusters();
    const int idx = refs[GTrackID::TOF].getIndex();
    if (idx < (int)tofClusters.size()) {
      const auto& c = tofClusters[idx];
      auto& cl = prong.clTOF.emplace_back();
      cl.timeRaw = c.getTimeRaw();
      cl.tot = c.getTot();
      cl.channel = c.getMainContributingChannel();
      prong.flags |= o2::dataformats::V0Prong::HasTOF;
      const auto& match = recoData.getTOFMatch(gid);
      prong.tofSignal = match.getSignal();
      prong.tofLength = match.getLTIntegralOut().getL();
      for (int ipid = 0; ipid < 5; ipid++) {
        prong.tofExpTime[ipid] = match.getLTIntegralOut().getTOF(ipid);
      }
    }
  }
  // TRD: the tracklets of the TPC-TRD or ITS-TPC-TRD track
  if (refs[GTrackID::TRD].isIndexSet()) {
    const auto& trk = recoData.getTrack<o2::trd::TrackTRD>(refs[GTrackID::TRD]);
    const auto tracklets = recoData.getTRDTracklets();
    const auto trigs = recoData.getTRDTriggerRecords();
    for (int layer = 0; layer < 6; layer++) {
      const int it = trk.getTrackletIndex(layer);
      if (it < 0 || it >= (int)tracklets.size()) {
        continue;
      }
      auto& tr = prong.trdTracklets.emplace_back();
      tr.word = tracklets[it].getTrackletWord();
      tr.layer = layer;
      auto trig = std::upper_bound(trigs.begin(), trigs.end(), it, [](int v, const o2::trd::TriggerRecord& t) { return v < t.getFirstTracklet(); });
      if (trig != trigs.begin()) {
        tr.trigBC = std::prev(trig)->getBCData().differenceInBC(mTFStart);
      }
    }
    prong.flags |= o2::dataformats::V0Prong::HasTRD;
  }
  return entry;
}

const o2::MCTrack* SVStudySpec::getMCTrack(int source, int event, int track) const
{
  // MC particle, or nullptr: the reader throws for a source / event beyond its kinematics (e.g. a collision context of another TF)
  if (!mcReader) {
    return nullptr;
  }
  try {
    return mcReader->getTrack(source, event, track);
  } catch (const std::exception& e) {
    if (!mMCWarned) {
      LOGP(warning, "MC: no MC particle for label (source {}, event {}, track {}): {}; MC truth of such labels not stored (warned once)", source, event, track, e.what());
      mMCWarned = true;
    }
    return nullptr;
  }
}

void SVStudySpec::setV0Truth(o2::dataformats::TrackV0Extended& v0, const o2::dataformats::V0Prong& pos, const o2::dataformats::V0Prong& neg) const
{
  // MC truth of the V0: the common mother of its prongs, if they are two different MC particles of the same source and event with the same
  // mother, each from a decay or pair production (in the transport or a decay of the generator; not e.g. a hadronic interaction in
  // material), both produced at one point >= 1 um away from the production point of the mother (a displaced decay / conversion), and the
  // mother is not a beam particle (HepMC status 4: generator primaries are attached to the beams). Short-lived particles decayed by the
  // generator can pass the displacement (e.g. pi0 Dalitz pairs at high pT): use mcPDG
  const auto& lbP = pos.mcLabel;
  const auto& lbN = neg.mcLabel;
  if (!mcReader || !lbP.isValid() || !lbN.isValid() || lbP.getSourceID() != lbN.getSourceID() || lbP.getEventID() != lbN.getEventID() ||
      lbP.getTrackID() == lbN.getTrackID()) {
    return;
  }
  const int src = lbP.getSourceID();
  const int ev = lbP.getEventID();
  const auto* trkP = getMCTrack(src, ev, lbP.getTrackID());
  const auto* trkN = getMCTrack(src, ev, lbN.getTrackID());
  if (!trkP || !trkN || trkP->getMotherTrackId() < 0 || trkP->getMotherTrackId() != trkN->getMotherTrackId()) {
    return;
  }
  auto fromDecay = [](const o2::MCTrack& trk) {
    return trk.isPrimary() || trk.getProcess() == TMCProcess::kPDecay || trk.getProcess() == TMCProcess::kPPair;
  };
  if (!fromDecay(*trkP) || !fromDecay(*trkN)) {
    return;
  }
  const int motherID = trkP->getMotherTrackId();
  const auto* mother = getMCTrack(src, ev, motherID);
  if (!mother || (mother->isPrimary() && o2::mcgenstatus::getHepMCStatusCode(mother->getStatusCode()) == 4)) { // none, or a beam particle
    return;
  }
  const float minDist2 = 1e-4f * 1e-4f; // (1 um)^2 [cm^2]
  auto dist2 = [](const o2::MCTrack& a, const o2::MCTrack& b) {
    return float((a.Vx() - b.Vx()) * (a.Vx() - b.Vx()) + (a.Vy() - b.Vy()) * (a.Vy() - b.Vy()) + (a.Vz() - b.Vz()) * (a.Vz() - b.Vz()));
  };
  if (dist2(*trkP, *trkN) > minDist2 || dist2(*trkP, *mother) < minDist2) { // not one displaced decay point
    return;
  }
  v0.mcLabel = o2::MCCompLabel(motherID, ev, src);
  fillMCTruth(*mother, v0.mcPDG, v0.mcP, v0.mcVtx);
  v0.mcPrimary = mother->isPrimary();
  if (mother->getMotherTrackId() >= 0) {
    if (const auto* grandMother = getMCTrack(src, ev, mother->getMotherTrackId())) {
      v0.mcMotherPDG = grandMother->GetPdgCode();
    }
  }
}

void SVStudySpec::fillITSPatterns(const o2::globaltracking::RecoContainer& recoData, FullOutput& out) const
{
  // the TF's pattern stream holds, in cluster order, the patterns of the clusters with an invalid or a group pattern ID
  if (!mITSDict) {
    if (!mNoDictWarned) {
      LOGP(warning, "No ITS cluster dictionary: patterns of ITS clusters of V0 prongs are not stored");
      mNoDictWarned = true;
    }
    return;
  }
  auto& requests = out.pattRequests;
  std::sort(requests.begin(), requests.end(), [](const ITSPattRequest& a, const ITSPattRequest& b) { return a.index < b.index; });
  const auto clusters = recoData.getITSClusters();
  auto pattIt = recoData.getITSClustersPatterns().begin();
  size_t ir = 0;
  for (int k = 0; k < (int)clusters.size() && ir < requests.size(); k++) {
    const auto pattID = clusters[k].getPatternID();
    if (pattID != o2::itsmft::CompCluster::InvalidPatternID && !mITSDict->isGroup(pattID)) {
      continue;
    }
    const auto start = pattIt;
    o2::itsmft::ClusterPattern::skipPattern(pattIt);
    for (; ir < requests.size() && requests[ir].index == k; ir++) {
      auto& prong = out.prongs[requests[ir].prong];
      prong.clITS[requests[ir].cluster].pattEntry = prong.itsPatterns.size();
      prong.itsPatterns.insert(prong.itsPatterns.end(), start, pattIt);
    }
  }
}

namespace
{
/// reproducible pseudo-random number in [0, 1) of a V0 of a TF: splitmix64 of the TF counter and the V0's prong pair (the global track IDs of
/// its two prongs), independent of the order of the V0 finder's output (which depends on its threads)
double v0Random(uint32_t tfCounter, uint64_t prongPair)
{
  uint64_t z = (prongPair ^ (uint64_t(tfCounter) * 0xd1b54a32d192ed03ULL)) + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return (z >> 11) * (1. / 9007199254740992.);
}
} // namespace

int SVStudySpec::countCompatiblePVs(const V0ID& id, const o2::globaltracking::RecoContainer& recoData) const
{
  // primary vertices whose time is compatible with both prongs: a TPC-only prong (on one side) by its TPC time window, else by its time
  const auto& par = V0FullOutputParams::Instance();
  float tMin = -1e9f;
  float tMax = 1e9f;
  for (int ip = 0; ip < 2; ip++) {
    const auto gid = id.getProngID(ip);
    float lo = 0.f;
    float hi = 0.f;
    if (gid.getSource() == GTrackID::TPC) {
      const auto& trk = recoData.getTPCTrack(gid);
      lo = (trk.getTime0() - trk.getDeltaTBwd()) * mTPCTBinMUS;
      hi = (trk.getTime0() + trk.getDeltaTFwd()) * mTPCTBinMUS;
    } else {
      float t = 0.f;
      float tErr = 0.f;
      recoData.getTrackTime(gid, t, tErr);
      lo = t - par.pvTimeNSigma * tErr;
      hi = t + par.pvTimeNSigma * tErr;
    }
    tMin = std::max(tMin, lo);
    tMax = std::min(tMax, hi);
  }
  int n = 0;
  for (const auto& pv : recoData.getPrimaryVertices()) {
    const float t = pv.getTimeStamp().getTimeStamp();
    const float err = par.pvTimeNSigma * pv.getTimeStamp().getTimeStampError();
    n += (t + err >= tMin && t - err <= tMax);
  }
  return n;
}

void SVStudySpec::processFull(o2::globaltracking::RecoContainer& recoData, ProcessingContext& pc)
{
  const auto& par = V0FullOutputParams::Instance();
  o2::dataformats::TFIDInfo tfID;
  o2::base::TFIDInfoHelper::fillTFIDInfo(pc, tfID);
  mTFStart = {0, tfID.firstTForbit};
  o2::dataformats::V0sTFInfo tfInfo;
  tfInfo.vDrift = mCorrMap->getVDrift();
  tfInfo.t0 = mCorrMap->getT0();
  tfInfo.lumi = mCorrMap->getLumi();
  tfInfo.idc = mCorrMap->getIDC();

  using V0C = o2::dataformats::TrackV0Extended;
  FullOutput out;
  const auto v0IDs = recoData.getV0sIdx();
  const float massK0 = o2::constants::physics::MassK0Short;
  const float massLambda = o2::constants::physics::MassLambda;
  // 1) selected candidates (no clusters yet), with their sampling class and pT bin
  struct Sel {
    int iv;
    int bin;
    double rnd;
    V0C cand;
  };
  std::vector<Sel> sel;
  const double logPtMin = std::log10(par.ptMin);
  const double logPtMax = std::log10(par.ptMax);
  // 0) the V0 finder builds a pair with TPC-only prongs once per compatible primary vertex (track shifted in z to the vertex time):
  //    per prong pair only the copy with the largest cosPA is kept; the number of copies and the second-best one are stored
  struct PairCopies {
    int best = -1;
    int second = -1;
    int n = 0;
  };
  std::unordered_map<uint64_t, PairCopies> pairs;
  std::vector<uint64_t> pairKey(v0IDs.size(), 0);
  size_t nCopies = 0;
  for (int iv = 0; iv < (int)v0IDs.size(); iv++) {
    const auto& id = v0IDs[iv];
    if (id.getVertexID() < 0 || !passProngCuts(id, recoData)) {
      continue;
    }
    const auto* v0 = getV0(iv, recoData);
    if (!v0) {
      continue;
    }
    pairKey[iv] = (uint64_t(id.getProngID(0).getRawWOFlags()) << 32) | id.getProngID(1).getRawWOFlags();
    auto& cp = pairs[pairKey[iv]]; // key != 0: the two prongs are different tracks
    cp.n++;
    nCopies++;
    const float cosPA = v0->getCosPA();
    if (cp.best < 0 || cosPA > getV0(cp.best, recoData)->getCosPA()) {
      cp.second = cp.best;
      cp.best = iv;
    } else if (cp.second < 0 || cosPA > getV0(cp.second, recoData)->getCosPA()) {
      cp.second = iv;
    }
  }
  // DCA of each leg to the primary vertex: the V0's prong (at the decay vertex, in the frame of this vertex copy) propagated back to it;
  // a failed propagation (low-pT leg whose helix cannot reach the vertex) leaves -999
  auto fillLegDCA = [](const o2::dataformats::V0& v0, const PVertex& pv, V0C& cand) {
    for (int ip = 0; ip < 2; ip++) {
      auto leg = v0.getProng(ip);
      o2::dataformats::DCA dcaLeg;
      if (o2::base::Propagator::Instance()->propagateToDCABxByBz(pv, leg, 2.f, o2::base::Propagator::MatCorrType::USEMatCorrLUT, &dcaLeg)) {
        cand.legDCAxy[ip] = dcaLeg.getY();
        cand.legDCAz[ip] = dcaLeg.getZ();
      }
    }
  };
  for (int iv = 0; iv < (int)v0IDs.size(); iv++) {
    const auto& id = v0IDs[iv];
    if (!pairKey[iv]) { // no vertex, failed the prong cuts or the refit
      continue;
    }
    const auto& copies = pairs[pairKey[iv]];
    if (copies.best != iv) {
      continue;
    }
    const auto* v0 = getV0(iv, recoData);
    V0C cand;
    cand.nPairPV = copies.n;
    if (copies.second >= 0) {
      cand.cosPA2 = getV0(copies.second, recoData)->getCosPA();
    }
    cand.dca = v0->getDCA();
    cand.cosPA = v0->getCosPA();
    cand.qT = v0->calcAPQt();
    cand.alpha = v0->calcAPAlpha();
    cand.r = std::sqrt(v0->calcR2());
    cand.massK0 = std::sqrt(std::max(0.f, v0->calcMass2AsK0()));
    cand.massLambda = std::sqrt(std::max(0.f, v0->calcMass2AsLambda()));
    cand.massAntiLambda = std::sqrt(std::max(0.f, v0->calcMass2AsAntiLambda()));
    cand.massGamma = std::sqrt(std::max(0.f, v0->calcMass2AsPhoton()));
    // far V0s (beyond maxR, both legs without ITS) get their own cuts
    const bool far = par.selFar && cand.r > par.maxR && !id.getProngID(0).includesDet(DetID::ITS) && !id.getProngID(1).includesDet(DetID::ITS);
    const float maxDCA = far ? par.maxDCAFar : par.maxDCA;
    const float minCosPA = far ? par.minCosPAFar : par.minCosPA;
    const float maxR = far ? par.maxRFar : par.maxR;
    const float dmK0 = far ? par.maxDMassK0Far : par.maxDMassK0;
    const float dmL = far ? par.maxDMassLambdaFar : par.maxDMassLambda;
    const float minQt = far ? par.minQtFar : par.minQt;
    if (!(cand.dca > maxDCA || cand.cosPA < minCosPA || cand.qT < minQt || cand.qT > par.maxQt || cand.r < par.minR || cand.r > maxR || (far && !passFarLegCuts(id, recoData)))) {
      // far V0s: proper decay length from the assigned primary vertex (no cut on the others)
      float ctOverM = 0.f;
      if (far) {
        const auto& pv = recoData.getPrimaryVertex(id.getVertexID());
        std::array<float, 3> xyz;
        v0->getXYZGlo(xyz);
        const float dx = xyz[0] - pv.getX();
        const float dy = xyz[1] - pv.getY();
        const float dz = xyz[2] - pv.getZ();
        ctOverM = std::sqrt(dx * dx + dy * dy + dz * dz) / std::max(1e-6f, v0->getP());
      }
      const bool lambdaLike = std::min(std::abs(cand.massLambda - massLambda), std::abs(cand.massAntiLambda - massLambda)) < par.vetoDMassLambdaK0;
      const bool k0FarOK = cand.qT > par.minQtK0Far && ctOverM * massK0 < par.maxCtK0Far;
      if (par.selK0 && std::abs(cand.massK0 - massK0) < dmK0 && (far ? k0FarOK : !lambdaLike)) {
        cand.selection |= V0C::K0;
      }
      // Lambdas within maxR: K0s reflection vetoed (far ones: their alpha window stays below the crossing of the two ellipses)
      const bool lambdaOK = far ? ctOverM * massLambda < par.maxCtLambdaFar : std::abs(cand.massK0 - massK0) >= par.vetoDMassK0Lambda;
      const float maxAlphaL = far ? par.maxAlphaLambdaFar : par.maxAlphaLambda;
      if (par.selLambda && lambdaOK && cand.alpha > par.minAlphaLambda && cand.alpha < maxAlphaL && std::abs(cand.massLambda - massLambda) < dmL) {
        cand.selection |= V0C::Lambda;
      }
      if (par.selLambda && lambdaOK && cand.alpha < -par.minAlphaLambda && cand.alpha > -maxAlphaL && std::abs(cand.massAntiLambda - massLambda) < dmL) {
        cand.selection |= V0C::AntiLambda;
      }
      if (far && cand.selection) {
        cand.selection |= V0C::Far;
      }
    }
    const float apGamma = (cand.alpha / par.maxAlphaGamma) * (cand.alpha / par.maxAlphaGamma) + (cand.qT / par.maxQtGamma) * (cand.qT / par.maxQtGamma);
    // photon legs displaced from the vertex (computed only for candidates passing the other photon cuts; the result is kept for the output)
    auto legsDisplaced = [&]() {
      if (par.minLegDCAXYGamma < 0.f) {
        return true;
      }
      fillLegDCA(*v0, recoData.getPrimaryVertex(id.getVertexID()), cand);
      for (int ip = 0; ip < 2; ip++) {
        if (cand.legDCAxy[ip] > -998.f && std::abs(cand.legDCAxy[ip]) < par.minLegDCAXYGamma) {
          return false;
        }
      }
      return true;
    };
    if (par.selGamma && (id.isPhotonOnly() || cand.massGamma < par.maxMassGamma) && apGamma < 1.f && cand.r > par.minRGamma && cand.r < par.maxRGamma &&
        cand.cosPA > par.minCosPAGamma && (par.maxDCAGamma < 0.f || cand.dca < par.maxDCAGamma) && legsDisplaced()) {
      cand.selection |= V0C::Gamma;
    }
    if (!cand.selection) {
      continue;
    }
    cand.sampleClass = (cand.selection & V0C::K0) ? V0C::ClassK0 : ((cand.selection & V0C::Lambda) ? V0C::ClassLambda : ((cand.selection & V0C::AntiLambda) ? V0C::ClassAntiLambda : V0C::ClassGamma));
    if (id.isPhotonOnly()) {
      cand.selection |= V0C::PhotonOnly;
    }
    cand.v0 = *v0;
    const double logPt = std::log10(std::max(1e-6f, v0->getPt()));
    const int bin = logPt < logPtMin ? 0 : (logPt >= logPtMax ? par.nPtBins + 1 : 1 + int((logPt - logPtMin) / (logPtMax - logPtMin) * par.nPtBins));
    sel.push_back({iv, bin, v0Random(tfID.tfCounter, pairKey[iv]), cand});
  }
  // 1b) V0s sharing a track (before the downsampling, which may drop the competitors): count and greedy matching by legScore
  {
    // legScore = w * 60 * acos(cosPA) + (1 - w) * sqrt(dca) / 3 cm, w = legScoreWeight (lower: better), as the photon-conversion-builder
    // deduplication in O2Physics
    std::unordered_map<uint32_t, std::vector<int>> byLeg;
    std::vector<float> legScore(sel.size());
    for (int k = 0; k < (int)sel.size(); k++) {
      const auto& c = sel[k].cand;
      legScore[k] = par.legScoreWeight * 60.f * std::acos(std::clamp(c.cosPA, -1.f, 1.f)) + (1.f - par.legScoreWeight) * std::sqrt(std::max(0.f, c.dca)) / 3.f;
      for (int ip = 0; ip < 2; ip++) {
        byLeg[v0IDs[sel[k].iv].getProngID(ip).getRawWOFlags()].push_back(k);
      }
    }
    std::vector<int> order(sel.size());
    for (int k = 0; k < (int)sel.size(); k++) {
      order[k] = k;
      std::unordered_set<int> others;
      for (int ip = 0; ip < 2; ip++) {
        for (int o : byLeg[v0IDs[sel[k].iv].getProngID(ip).getRawWOFlags()]) {
          if (o != k) {
            others.insert(o);
          }
        }
      }
      sel[k].cand.nSharedLeg = others.size();
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return legScore[a] < legScore[b]; });
    std::unordered_set<uint32_t> usedLegs;
    for (int k : order) {
      const uint32_t l0 = v0IDs[sel[k].iv].getProngID(0).getRawWOFlags();
      const uint32_t l1 = v0IDs[sel[k].iv].getProngID(1).getRawWOFlags();
      if (!usedLegs.count(l0) && !usedLegs.count(l1)) {
        sel[k].cand.selection |= V0C::BestForLegs;
        usedLegs.insert(l0);
        usedLegs.insert(l1);
      }
    }
  }
  // 2) flat in V0 pT, per class and bin with the cap maxPerBin* (V0s kept per TF and bin): cap >= 1: the int(cap) V0s with the lowest
  // random numbers, weight = candidates / kept; 0 <= cap < 1: each V0 with probability cap / candidates, weight = candidates / cap.
  // Far V0s (bit Far) are sampled separately from the other V0s of their class (group = class + 4), with maxPerBinFar: rare, they
  // would otherwise be lost among the many V0s of the same class and pT bin
  const float maxPerBin[4] = {par.maxPerBinK0, par.maxPerBinLambda, par.maxPerBinLambda, par.maxPerBinGamma};
  std::map<std::pair<int, int>, std::vector<int>> groups;
  for (int k = 0; k < (int)sel.size(); k++) {
    groups[{sel[k].cand.sampleClass + ((sel[k].cand.selection & V0C::Far) ? 4 : 0), sel[k].bin}].push_back(k);
  }
  std::vector<int> kept;
  for (auto& [key, idx] : groups) {
    const float cap = key.first >= 4 ? par.maxPerBinFar : maxPerBin[key.first];
    const int nCand = idx.size();
    if (cap >= 0.f && cap < 1.f) {
      const float prob = cap / nCand;
      for (int k : idx) {
        if (sel[k].rnd < prob) {
          sel[k].cand.weight = nCand / cap;
          kept.push_back(k);
        }
      }
      continue;
    }
    const int nKeep = cap < 0.f ? nCand : std::min(int(cap), nCand);
    if (nKeep < nCand) {
      std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sel[a].rnd < sel[b].rnd; });
    }
    for (int j = 0; j < nKeep; j++) {
      sel[idx[j]].cand.weight = float(nCand) / nKeep;
      kept.push_back(idx[j]);
    }
  }
  std::sort(kept.begin(), kept.end()); // V0 finder order
  // event time of a primary vertex from its TOF-matched tracks, for the TOF PID of the legs: per vertex (track, TOF signal - expected pion
  // time) of its unambiguously associated tracks (filled when first needed); per V0 a robust mean without the V0's own legs
  std::unordered_map<int, std::vector<std::pair<uint32_t, double>>> pvTOFTimes;
  const auto pvTracks = recoData.getPrimaryVertexMatchedTracks();
  const auto pvRefs = recoData.getPrimaryVertexMatchedTrackRefs();
  auto setEvTimeTOF = [&](V0C& cand, const V0ID& id) {
    const int ipv = id.getVertexID();
    auto it = pvTOFTimes.find(ipv);
    if (it == pvTOFTimes.end()) {
      it = pvTOFTimes.emplace(ipv, std::vector<std::pair<uint32_t, double>>{}).first;
      if (ipv >= 0 && ipv < (int)pvRefs.size()) {
        const auto& ref = pvRefs[ipv];
        for (int src = 0; src < GTrackID::NSources; src++) {
          if (!(GTrackID::getSourceDetectorsMask(src) & DetID::getMask(DetID::TOF)).any() || !recoData.isTrackSourceLoaded(src)) {
            continue; // no TOF, or a source not in --track-sources (its matches are not loaded)
          }
          const int first = ref.getFirstEntryOfSource(src);
          const int last = first + ref.getEntriesOfSource(src);
          for (int i = first; i < last; i++) {
            const auto& vid = pvTracks[i];
            if (vid.isAmbiguous()) {
              continue;
            }
            const auto& match = recoData.getTOFMatch(vid);
            it->second.emplace_back(vid.getRawWOFlags(), match.getSignal() - match.getLTIntegralOut().getTOF(o2::track::PID::Pion));
          }
        }
      }
    }
    const uint32_t leg0 = id.getProngID(0).getRawWOFlags();
    const uint32_t leg1 = id.getProngID(1).getRawWOFlags();
    std::vector<double> t0s;
    t0s.reserve(it->second.size());
    for (const auto& [raw, t0] : it->second) {
      if (raw != leg0 && raw != leg1) {
        t0s.push_back(t0);
      }
    }
    if (t0s.empty()) {
      return;
    }
    // start from the median (kaons and protons arrive late under the pion hypothesis), then twice the mean within +-300 ps (~3 sigma)
    std::nth_element(t0s.begin(), t0s.begin() + t0s.size() / 2, t0s.end());
    double center = t0s[t0s.size() / 2];
    double sum = 0.;
    double sum2 = 0.;
    int n = 0;
    for (int iter = 0; iter < 2; iter++) {
      sum = 0.;
      sum2 = 0.;
      n = 0;
      for (double t0 : t0s) {
        if (std::abs(t0 - center) < 300.) {
          sum += t0 - center;
          sum2 += (t0 - center) * (t0 - center);
          n++;
        }
      }
      if (!n) {
        return;
      }
      const double mean = sum / n;
      sum2 = sum2 / n - mean * mean;
      center += mean;
    }
    cand.evTimeTOF = center;
    cand.evTimeTOFErr = std::sqrt(std::max(0., sum2) / n);
    cand.evTimeTOFN = n;
  };
  // 4) the kept V0s with their primary vertex, prongs and clusters
  for (int k : kept) {
    auto& cand = sel[k].cand;
    const auto& id = v0IDs[sel[k].iv];
    const auto& pv = recoData.getPrimaryVertex(id.getVertexID());
    setEvTimeTOF(cand, id);
    getTPCOccupancy(pv, cand.tpcOccBef, cand.tpcOccAft);
    cand.pvX = pv.getX();
    cand.pvY = pv.getY();
    cand.pvZ = pv.getZ();
    cand.pvTimeMUS = pv.getTimeStamp().getTimeStamp();
    cand.pvTimeErrMUS = pv.getTimeStamp().getTimeStampError();
    cand.pvNContrib = pv.getNContributors();
    const auto& pvCov = pv.getCov();
    std::copy(pvCov.begin(), pvCov.end(), cand.pvCov);
    if (cand.legDCAxy[0] < -998.f && cand.legDCAxy[1] < -998.f) { // not yet computed by the photon selection
      fillLegDCA(cand.v0, pv, cand);
    }
    cand.nCompatPV = countCompatiblePVs(id, recoData);
    out.v0Prongs.push_back({addProng(id.getProngID(0), recoData, out), addProng(id.getProngID(1), recoData, out)});
    if (mUseMC) {
      setV0Truth(cand, out.prongs[out.v0Prongs.back()[0]], out.prongs[out.v0Prongs.back()[1]]);
    }
    out.v0s.push_back(cand);
  }
  if (!out.pattRequests.empty()) {
    fillITSPatterns(recoData, out);
  }
  // 5) each V0 gets its own copy of its prongs with their clusters
  size_t nClTPC = 0;
  size_t nClITS = 0;
  size_t nClTOF = 0;
  size_t nTrkltTRD = 0;
  for (size_t iv = 0; iv < out.v0s.size(); iv++) {
    auto& v0 = out.v0s[iv];
    for (int ip = 0; ip < 2; ip++) {
      auto& prong = v0.prong(ip);
      prong = out.prongs[out.v0Prongs[iv][ip]];
      nClTPC += prong.clTPC.size();
      nClITS += prong.clITS.size();
      nClTOF += prong.clTOF.size();
      nTrkltTRD += prong.trdTracklets.size();
    }
  }
  mNV0sFull += out.v0s.size();
  mNProngsFull += out.prongs.size();
  mNClTPCFull += nClTPC;
  int nPerClass[4] = {0, 0, 0, 0};
  for (const auto& v : out.v0s) {
    nPerClass[v.sampleClass]++;
  }
  LOGP(info, "Full output of TF {}: {} V0s (K0s {}, Lambda {}, anti-Lambda {}, photons {}) of {} selected, {} candidates ({} after the prong cuts, {} prong pairs); {} distinct prong tracks; stored {} TPC, {} ITS, {} TOF clusters, {} TRD tracklets",
       tfID.tfCounter, out.v0s.size(), nPerClass[0], nPerClass[1], nPerClass[2], nPerClass[3], sel.size(), v0IDs.size(), nCopies, pairs.size(), out.prongs.size(), nClTPC, nClITS, nClTOF, nTrkltTRD);
  pc.outputs().snapshot(Output{"GLO", "V0FULL", 0}, out.v0s);
  pc.outputs().snapshot(Output{"GLO", "V0FULLTF", 0}, tfInfo);
  pc.outputs().snapshot(Output{"GLO", "V0FULLOCCMAP", 0}, std::vector<unsigned int>(recoData.occupancyMapTPC.begin(), recoData.occupancyMapTPC.end()));
  pc.outputs().snapshot(Output{"GLO", "V0FULLTFID", 0}, tfID);
}

void SVStudySpec::endOfStream(EndOfStreamContext& ec)
{
  mDBGOut.reset();
  if (mFullOutput) {
    LOGP(info, "SV study full output: {} V0s, {} distinct prong tracks, {} TPC clusters stored", mNV0sFull, mNProngsFull, mNClTPCFull);
  }
}

void SVStudySpec::finaliseCCDB(ConcreteDataMatcher& matcher, void* obj)
{
  if (o2::base::GRPGeomHelper::instance().finaliseCCDB(matcher, obj)) {
    return;
  }
  if (mTracksSrc[GTrackID::TPC] && mTPCVDriftHelper.accountCCDBInputs(matcher, obj)) {
    return;
  }
  if (matcher == ConcreteDataMatcher("ITS", "CLUSDICT", 0)) {
    mITSDict = (const o2::itsmft::TopologyDictionary*)obj;
    return;
  }
}

DataProcessorSpec getSVStudySpec(GTrackID::mask_t srcTracks, GTrackID::mask_t srcCls, bool useMC, bool fullOutput)
{
  std::vector<OutputSpec> outputs;
  auto dataRequest = std::make_shared<DataRequest>();

  dataRequest->requestTracks(srcTracks, useMC);
  dataRequest->requestClusters(srcCls, false);
  dataRequest->requestPrimaryVertices(useMC);
  dataRequest->requestSecondaryVertices(useMC);
  dataRequest->inputs.emplace_back("meanvtx", "GLO", "MEANVERTEX", 0, Lifetime::Condition, ccdbParamSpec("GLO/Calib/MeanVertex", {}, 1));
  if (srcTracks[GTrackID::TPC]) {
    o2::tpc::VDriftHelper::requestCCDBInputs(dataRequest->inputs);
  }
  if (fullOutput) {
    dataRequest->inputs.emplace_back("corrMap", o2::header::gDataOriginTPC, "TPCCORRMAP", 0, Lifetime::Timeframe);
    outputs.emplace_back("GLO", "V0FULL", 0, Lifetime::Timeframe);
    outputs.emplace_back("GLO", "V0FULLTF", 0, Lifetime::Timeframe);
    outputs.emplace_back("GLO", "V0FULLOCCMAP", 0, Lifetime::Timeframe);
    outputs.emplace_back("GLO", "V0FULLTFID", 0, Lifetime::Timeframe);
  }
  auto ggRequest = std::make_shared<o2::base::GRPGeomRequest>(true,                           // orbitResetTime
                                                              true,                           // GRPECS=true
                                                              false,                          // GRPLHCIF
                                                              true,                           // GRPMagField
                                                              true,                           // askMatLUT
                                                              o2::base::GRPGeomRequest::None, // geometry
                                                              dataRequest->inputs,
                                                              true);
  bool useTPCcl = srcCls[GTrackID::TPC];
  return DataProcessorSpec{
    "sv-study",
    dataRequest->inputs,
    outputs,
    AlgorithmSpec{adaptFromTask<SVStudySpec>(dataRequest, ggRequest, srcTracks, useTPCcl, useMC, fullOutput)},
    Options{
      {"refit", VariantType::Bool, false, {"refit SVertices"}},
      {"sel-k0", VariantType::Float, -1.f, {"If positive, select K0s with this mass margin"}},
      {"max-eta", VariantType::Float, 1.2f, {"Cut on track eta"}},
      {"disable-study-tree", VariantType::Bool, false, {"do not write svStudy.root (e.g. with --full-output only)"}},
    }};
}

} // namespace o2::svstudy

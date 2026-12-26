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

/// \file MatchTPCITS.h
/// \brief Class to perform TPC ITS matching
/// \author ruben.shahoyan@cern.ch

#ifndef ALICEO2_GLOBTRACKING_MATCHTPCITS_
#define ALICEO2_GLOBTRACKING_MATCHTPCITS_

#define _ALLOW_DEBUG_TREES_ // to allow debug and control tree output

#include <Rtypes.h>
#include <array>
#include <bit>
#include <atomic>
#include <deque>
#include <vector>
#include <string>
#include <gsl/span>
#include <TStopwatch.h>
#include "DataFormatsTPC/TrackTPC.h"
#include "DetectorsBase/Propagator.h"
#include "ReconstructionDataFormats/Track.h"
#include "ReconstructionDataFormats/TrackTPCITS.h"
#include "ReconstructionDataFormats/GlobalTrackID.h"
#include "MathUtils/Primitive2D.h"
#include "CommonDataFormat/EvIndex.h"
#include <DetectorsCommonDataFormats/DetID.h>
#include "CommonDataFormat/InteractionRecord.h"
#include "CommonDataFormat/RangeReference.h"
#include "CommonDataFormat/BunchFilling.h"
#include "CommonDataFormat/Triplet.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "CommonUtils/TreeStreamRedirector.h"
#include "DataFormatsITSMFT/Cluster.h"
#include "DataFormatsITSMFT/ROFRecord.h"
#include "DataFormatsITSMFT/DPLAlpideParam.h"
#include "DataFormatsITS/TrackITS.h"
#include "DataFormatsFT0/RecPoints.h"
#include "FT0Reconstruction/InteractionTag.h"
#include "DataFormatsTPC/ClusterNativeHelper.h"
#include "DataFormatsTPC/VDriftCorrFact.h"
#include "ITSReconstruction/RecoGeomHelper.h"
#include "GPUO2InterfaceRefit.h"
#include "GPUTPCGeometry.h"
#include "GlobalTracking/MatchTPCITSParams.h"
#include "DataFormatsITSMFT/TopologyDictionary.h"
#include "DataFormatsITSMFT/TrkClusRef.h"
#include "DataFormatsITSMFT/ClusterID.h"
#include "ITSMFTReconstruction/ChipMappingITS.h"
#include "TPCFastTransformPOD.h"
#if !defined(__CINT__) && !defined(__MAKECINT__) && !defined(__ROOTCLING__) && !defined(__CLING__)
#include "MemoryResources/MemoryResources.h"
#endif
#ifdef ENABLE_UPGRADES
#include "ITS3Reconstruction/TopologyDictionary.h"
#endif

class TTree;

namespace o2
{

namespace globaltracking
{
class RecoContainer;
}

namespace dataformats
{
template <typename TruthElement>
class MCTruthContainer;
}

namespace its
{
class TrackITS;
}

namespace itsmft
{
class Cluster;
}

namespace tpc
{
class TrackTPC;
class VDriftCorrFact;
} // namespace tpc

namespace gpu
{
struct GPUParam;
}

namespace globaltracking
{

constexpr int Zero = 0;
constexpr int MinusOne = -1;
constexpr int MinusTen = -10;
constexpr int Validated = -2;

///< per-layer status of ITS clusters (e.g. for the AfterBurner)
using ITSClusStatus = std::array<std::vector<int>, o2::its::RecoGeomHelper::getNLayers()>;

///< flags to tell the status of TPC-ITS tracks comparison
enum TrackRejFlag : int {
  Accept = 0,
  RejectOnY, // rejected comparing DY difference of tracks
  RejectOnZ,
  RejectOnSnp,
  RejectOnTgl,
  RejectOnQ2Pt,
  RejectOnChi2,
  NSigmaShift = 10,
  RejectoOnPIDCorr = 20
};

///< TPC track parameters propagated to reference X, with time bracket and index of
///< original track in the currently loaded TPC reco output
struct TrackLocTPC : public o2::track::TrackParCov {
  enum Constraint_t : uint8_t { Constrained,
                                ASide,
                                CSide };
  o2::math_utils::Bracketf_t tBracket;  ///< bracketing time in \mus
  float time0 = 0.f;                    ///< nominal time in \mus since start of TF (time0 for bare TPC tracks, constrained time for TRD/TOF constrained ones)
  float timeErr = 0.f;                  ///< time sigma (makes sense for constrained tracks only)
  int sourceID = 0;                     ///< TPC track origin in
  o2::dataformats::GlobalTrackID gid{}; // global track source ID (TPC track may be part of it)
  int matchID = MinusOne;               ///< entry of the winner match in mMatchRecords (or of the AB seed for AB winners), MinusOne if none
  uint8_t lowestRow = -1;
  uint8_t padFromEdge = -1;
  Constraint_t constraint{Constrained};

  float getCorrectedTime(float dt) const // return time0 corrected for extra drift (to match certain Z)
  {
    return constraint == Constrained ? time0 : (constraint == ASide ? time0 + dt : time0 - dt);
  }
  float getSignedDT(float dt) const // account for TPC side in time difference for dt=external_time - tpc.time0
  {
    return constraint == Constrained ? 0.f : (constraint == ASide ? dt : -dt);
  }

  ClassDefNV(TrackLocTPC, 3);
};

///< ITS track outward parameters propagated to reference X, with time bracket and index of
///< original track in the currently loaded ITS reco output
struct TrackLocITS : public o2::track::TrackParCov {
  enum : uint16_t { CloneBefore = 0x1,
                    CloneAfter = 0x2 };
  o2::math_utils::Bracketf_t tBracket; ///< bracketing time in \mus
  int sourceID = 0;                    ///< track origin id
  int roFrame = MinusOne;              ///< ITS readout frame assigned to this track
  int matchID = MinusOne;              ///< entry of the winner match in mMatchRecords, MinusOne if none
  float xrho = 0;                      ///< x*rho seen during propagation to reference X (as pion)
  float dL = 0;                        ///< distance integrated during propagation to reference X (as pion)
  bool hasCloneBefore() const { return getUserField() & CloneBefore; }
  bool hasCloneAfter() const { return getUserField() & CloneAfter; }
  int getCloneShift() const { return hasCloneBefore() ? -1 : (hasCloneAfter() ? 1 : 0); }
  void setCloneBefore() { setUserField(getUserField() | CloneBefore); }
  void setCloneAfter() { setUserField(getUserField() | CloneAfter); }

  ClassDefNV(TrackLocITS, 1);
};

///< matching candidate: pair of TPC and ITS tracks (entries in mTPCWork and mITSWork) with its quality
struct MatchRecord {
  float chi2 = -1.f;        ///< matching chi2 (>=0), wrt the refitted TPC track once the refit was done
  int tpcID = MinusOne;     ///< entry of the TPC track in mTPCWork
  int itsID = MinusOne;     ///< entry of the ITS track in mITSWork
  int matchedIC = MinusOne; ///< index of eventually matched InteractionCandidate
  float tRef = 0.f;         ///< time (\mus) assigned to the pair (MatchTPCITS::getPairTime), imposed in the TPC refit
  bool provisional = false; ///< chi2 is wrt the Z-shifted TPC track, while the latter must be refitted with tRef
  bool refitted = false;    ///< chi2 is wrt the TPC track refitted with tRef
  bool dropped = false;     ///< failed the TPC refit or the matching cuts after it
  int refitID = MinusOne;   ///< entry of the refitted TPC track in mTPCRefits used for the chi2
#ifdef _ALLOW_DEBUG_TREES_
  float chi2Shift = -1.f; ///< chi2 wrt the Z-shifted TPC track
#endif
  MatchRecord(float chi2match, int tpc, int its, int candIC = MinusOne, float t = 0.f, bool prov = false) : chi2(chi2match), tpcID(tpc), itsID(its), matchedIC(candIC), tRef(t), provisional(prov)
  {
#ifdef _ALLOW_DEBUG_TREES_
    chi2Shift = chi2match;
#endif
  }
  MatchRecord() = default;

  ///< quality key, smaller is better: a record with matched IC candidate beats any record w/o one, then the chi2 decides.
  ///< The bit pattern of a non-negative float is monotonic in its value, the sign bit is used for the IC flag
  uint32_t qualityKey() const { return (matchedIC == MinusOne ? 0x80000000u : 0u) | std::bit_cast<uint32_t>(chi2); }

  ///< strict total order (ties in quality are resolved by track IDs) to have reproducible selection
  bool operator<(const MatchRecord& other) const
  {
    auto k = qualityKey(), ko = other.qualityKey();
    return k != ko ? k < ko : (tpcID != other.tpcID ? tpcID < other.tpcID : itsID < other.itsID);
  }
};

///< TPC track refitted inward with imposed time, in the frame and at the X of its mTPCWork entry
struct TPCRefit {
  o2::track::TrackParCov trc; ///< refitted track
  float tRef = 0.f;           ///< imposed time in \mus
  int tpcWID = MinusOne;      ///< entry of the TPC track in mTPCWork
  int next = MinusOne;        ///< next refit of the same TPC track in mTPCRefits
  bool valid = false;         ///< refit and propagation succeeded
  bool done = false;          ///< refit was attempted (pending if false)
};

///< debug info on the checked TPC-ITS pair, buffered per sector to be streamed after the (multithreaded) matching
struct MatchCheckInfo {
  int tpcID = MinusOne; ///< entry of the TPC track in mTPCWork
  int itsID = MinusOne; ///< entry of the ITS track in mITSWork
  int rejFlag = 0;      ///< TrackRejFlag of the comparison
  float chi2 = -1.f;    ///< matching chi2 (if computed)
  float tCorr = 0.f;    ///< TPC time corrected for the ITS track Z
};

///< AB seed: TPC track (propagated to the outermost ITS layer) under the time hypothesis of a given InteractionCandidate.
///< The seed track itself is built on the fly from its base track (see MatchTPCITS::buildABSeedTrack)
struct ABSeed {
  int tpcWID = MinusOne; ///< entry of the TPC track in mTPCWork
  int icID = MinusOne;   ///< entry of the interaction candidate in mInteractions
  int baseID = MinusOne; ///< base track: MinusOne for mTPCWork[tpcWID], otherwise entry in mABSeedBases (refit with IC time), MinusTen: seed discarded
  float z = 0.f;         ///< seed Z at the outer layer: base Z shifted for the (IC time - base reference time)
};

///< TPC track refitted inward with imposed IC time, shared by the AB seeds of this track with close IC times
struct ABSeedBase {
  o2::track::TrackParCov trc; ///< refitted track propagated to the outermost ITS layer, in the frame of the mTPCWork track
  float tRef = 0.f;           ///< imposed time in \mus
  int tpcWID = MinusOne;      ///< entry of the TPC track in mTPCWork
  bool valid = false;         ///< refit and propagation succeeded
  int srcRefit = MinusOne;    ///< entry in mTPCRefits (main matching refit) the base was propagated from, MinusOne if refitted for the AB
};

///< final hypothesis of the AB seed, candidate for the AB winner selection
struct ABCandidate {
  o2::track::TrackParCov trc;                                    ///< track at the innermost attached cluster
  float chi2 = 0.f;                                              ///< total track-to-clusters chi2
  float chi2N = 0.f;                                             ///< (chi2 + penaltyABnCl[nCl]) / nCl: the quality used for the cut, the selection and stored as matching chi2
  int seedID = MinusOne;                                         ///< entry of the seed in mABSeeds
  uint8_t nCl = 0;                                               ///< number of attached clusters (on consecutive layers down from the outermost)
  uint8_t rank = 0;                                              ///< rank of the hypothesis within its seed (0 = best)
  std::array<int, o2::its::RecoGeomHelper::getNLayers()> clID{}; ///< composed cluster IDs from inner to outer layers, 1st nCl are valid
  float chi2Norm() const { return chi2N; }
  int lowestLayer() const { return o2::its::RecoGeomHelper::getNLayers() - nCl; }
};

///< compact sorting key of the ABCandidate, which stays in the per-thread buffer it was created in
struct ABCandKey {
  float chi2Norm = 0.f;  ///< chi2 per cluster
  int seedID = MinusOne; ///< entry of the seed in mABSeeds
  uint8_t rank = 0;      ///< rank of the hypothesis within its seed
  uint8_t thread = 0;    ///< thread (ABThreadScratch) holding the candidate
  int index = MinusOne;  ///< entry of the candidate in ABThreadScratch::cands
  ///< strict total order, independent of the threads
  bool operator<(const ABCandKey& other) const
  {
    return chi2Norm != other.chi2Norm ? chi2Norm < other.chi2Norm : (seedID != other.seedID ? seedID < other.seedID : rank < other.rank);
  }
};

struct InteractionCandidate : public o2::InteractionRecord {
  o2::math_utils::Bracketf_t tBracket;                // interaction time
  int rofITS;                                         // corresponding ITS clock-layer cluster ROF entry (in the ROFRecord vectors)
  uint32_t flag;                                      // origin, etc.
  o2::dataformats::RangeReference<int, int> seedsRef; // references to AB seeds
  std::array<int, o2::its::RecoGeomHelper::getNLayers()> rofLr; // per ITS layer: cluster ROF entry compatible with the candidate time, -1: none
  uint8_t rofNextLr = 0;                                        // bit lr set: the candidate time is compatible also with the ROF rofLr[lr]+1 of the layer
  InteractionCandidate(const o2::InteractionRecord& ir, float t, float dt, int rof, uint32_t f = 0) : o2::InteractionRecord(ir), tBracket(t - dt, t + dt), rofITS(rof), flag(f)
  {
    rofLr.fill(MinusOne);
  }
};

struct ABClusterInfo {
  ///< compact info on an ITS cluster usable by the AfterBurner
  float y = 0.f, z = 0.f; ///< Y, Z of the cluster in the tracking frame of its sensor
  int id = MinusOne;      ///< composed cluster ID, see o2::itsmft::composeClusID
  int chip = -1;          ///< global chip (sensor) ID
};

struct ABLayerClusters {
  ///< clusters of one ITS layer usable by the AfterBurner (not attached to ITS tracks), stored in per-ROF
  ///< blocks sorted in (chip, Z). Only the blocks (ROFs) referenced by some interaction candidate are built.
  using ClusRange = o2::dataformats::RangeReference<int, int>;
  std::vector<o2::math_utils::Bracketf_t> rofTimes; ///< time brackets of all cluster ROFs of the layer
  std::vector<ClusRange> rofRefs;                   ///< block of every ROF in the clus vector, firstEntry < 0 if the block was not built
  std::vector<ABClusterInfo> clus;                  ///< clusters of the built blocks
  std::vector<uint8_t> needROF;                     ///< scratch buffer: blocks to build for the current TF
  void clear()
  {
    rofTimes.clear();
    rofRefs.clear();
    clus.clear();
    needROF.clear();
  }
  size_t sizeInternal() const { return sizeof(ABClusterInfo) * clus.size() + sizeof(o2::math_utils::Bracketf_t) * rofTimes.size() + sizeof(ClusRange) * rofRefs.size() + needROF.size(); }
  size_t capInternal() const { return sizeof(ABClusterInfo) * clus.capacity() + sizeof(o2::math_utils::Bracketf_t) * rofTimes.capacity() + sizeof(ClusRange) * rofRefs.capacity() + needROF.capacity(); }
};

struct ABLayerView {
  ///< thread-local view of the ABLayerClusters block(s) covering the time of the interaction candidate being processed
  using ClusRange = o2::dataformats::RangeReference<int, int>;
  int rofKey = -2;                     ///< 1st ROF of the loaded block(s): -1: no compatible ROF, -2: nothing loaded yet
  int nROFsKey = 0;                    ///< number of consecutive ROFs loaded (1 or 2)
  int chipOffs = 0;                    ///< global ID of the 1st chip of the layer
  int nData = 0;                       ///< number of clusters in the view
  const ABClusterInfo* data = nullptr; ///< clusters of the loaded block(s), sorted in (chip, Z)
  std::vector<ClusRange> chipRefs;     ///< cluster range in data for every chip of the layer
  std::vector<int> touchedChips;       ///< chips with non-empty chipRefs, for fast reset
  std::vector<ABClusterInfo> merged;   ///< buffer to merge 2 blocks when the candidate time is compatible with 2 ROFs
};

struct ABThreadClusterViews {
  ///< per-thread views of the AB clusters of all layers
  std::array<ABLayerView, o2::its::RecoGeomHelper::getNLayers()> layers;
};

struct ABThreadScratch {
  ///< per-thread working space of the AfterBurner, reused for every seed
  struct Hyp {
    o2::track::TrackParCov trc; ///< track updated with the last attached cluster
    float chi2 = 0.f;           ///< total chi2
    int node = MinusOne;        ///< entry of the last attached cluster in nodes
  };
  struct Node {
    int clID = MinusOne;   ///< composed cluster ID
    int parent = MinusOne; ///< node of the cluster on the upper layer, MinusOne for the outermost one
  };
  std::vector<Hyp> cur, next;              ///< hypotheses on the current and next layer
  std::vector<Node> nodes;                 ///< clusters history of the hypotheses of the current seed
  std::vector<int> chipSelClusters;        ///< preselected clusters of the chip being checked
  std::vector<std::pair<float, int>> keys; ///< (chi2, entry in next) of the hypotheses, to select the best ones
  std::vector<ABCandidate> cands;          ///< final hypotheses of the seeds processed by this thread
  ABThreadClusterViews views;              ///< cluster views of the AB layers
};

class MatchTPCITS
{
 public:
  using ITSCluster = o2::BaseCluster<float>;
  using ClusRange = o2::dataformats::RangeReference<int, int>;
  using TPCTransform = o2::gpu::TPCFastTransform;
  using BracketF = o2::math_utils::Bracket<float>;
  using BracketIR = o2::math_utils::Bracket<o2::InteractionRecord>;
  using Params = o2::globaltracking::MatchTPCITSParams;
  using MatCorrType = o2::base::Propagator::MatCorrType;
  using VDTriplet = o2::dataformats::Triplet<float, float, float>;
  using AlpParamITS = o2::itsmft::DPLAlpideParam<o2::detectors::DetID::ITS>;

  MatchTPCITS(); // std::unique_ptr to forward declared type needs constructor / destructor in .cxx
  ~MatchTPCITS();

  static constexpr int MaxUpDnLadders = 3;                     // max N ladders to check up and down from selected one
  static constexpr int MaxLadderCand = 2 * MaxUpDnLadders + 1; // max ladders to check for matching clusters
  static constexpr int MaxSeedsPerLayer = 50;                  // TODO
  static constexpr int NITSLayers = o2::its::RecoGeomHelper::getNLayers();
  static_assert(NITSLayers == AlpParamITS::getNLayers(), "ITS layers count mismatch between geometry helper and DPLAlpideParam");
  static_assert(std::size(decltype(MatchTPCITSParams::penaltyABnCl){}) > NITSLayers, "penaltyABnCl must cover nCl up to the number of ITS layers");
  static_assert(NITSLayers == o2::itsmft::MaxITSClusLayers, "ITS layers count mismatch between geometry helper and the composed cluster ID encoding");
  ///< perform matching for provided input
#if !defined(__CINT__) && !defined(__MAKECINT__) && !defined(__ROOTCLING__) && !defined(__CLING__)
  void run(const o2::globaltracking::RecoContainer& inp,
           pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks,
           pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs,
           pmr::vector<int>& ABTrackletClusterIDs,
           pmr::vector<o2::MCCompLabel>& matchLabels,
           pmr::vector<o2::MCCompLabel>& ABTrackletLabels,
           pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib);
  void refitWinners(pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<o2::MCCompLabel>& matchLabels, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib);
  bool refitTrackTPCITS(int slot, int iTPC, int& iITS, pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<o2::MCCompLabel>& matchLabels, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib);
  void fillCalibDebug(int ifit, int iTPC, const o2::dataformats::TrackTPCITS& match, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib);
  void reportSizes(pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks,
                   pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs,
                   pmr::vector<int>& ABTrackletClusterIDs,
                   pmr::vector<o2::MCCompLabel>& matchLabels,
                   pmr::vector<o2::MCCompLabel>& ABTrackletLabels,
                   pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib);
  bool runAfterBurner(pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<o2::MCCompLabel>& matchLabels, pmr::vector<o2::MCCompLabel>& ABTrackletLabels, pmr::vector<int>& ABTrackletClusterIDs,
                      pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib);
  void refitABWinners(pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<o2::MCCompLabel>& matchLabels, pmr::vector<o2::MCCompLabel>& ABTrackletLabels, pmr::vector<int>& ABTrackletClusterIDs,
                      pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs, pmr::vector<o2::dataformats::Triplet<float, float, float>>& calib);
  bool refitABTrack(int iITSAB, const ABCandidate& cand, pmr::vector<o2::dataformats::TrackTPCITS>& matchedTracks, pmr::vector<int>& ABTrackletClusterIDs, pmr::vector<o2::itsmft::TrkClusRef>& ABTrackletRefs);
#endif // CLING
  void setSkipTPCOnly(bool v)
  {
    mSkipTPCOnly = v;
  }
  void setCosmics(bool v) { mCosmics = v; }
  bool isCosmics() const { return mCosmics; }
  void setNThreads(int n);

  ///< perform all initializations
  void init();
  void end();
  void reportTiming();

  ///< clear results of previous event reco
  void clear();

  ///< set Bunch filling and init helpers for validation by BCs
  void setBunchFilling(const o2::BunchFilling& bf);

  void setNHBPerTF(int n) { mNHBPerTF = n; }

  void setUseFT0(bool v) { mUseFT0 = v; }
  bool getUseFT0() const { return mUseFT0; }

  void setUseBCFilling(bool v) { mUseBCFilling = v; }
  bool getUseBCFilling() const { return mUseBCFilling; }

  ///< set ITS Alpide parameters: all per-layer ITS ROF lengths, biases and the clock layer
  ///< are derived from them, no other ITS timing setter is needed. Only continuous ITS readout is supported.
  void setAlpideParam(const AlpParamITS* p);
  const AlpParamITS* getAlpideParam() const { return mAlpParams; }

  ///< layer whose ROF defines the granularity of the ITS tracks ROFRecords (0 if all layers share the same ROF)
  int getITSClockLayer() const { return mITSClockLayer; }

  ///< per-layer ITS ROF length and bias, always defined for all NITSLayers
  int getITSROFrameLengthInBC(int lr) const { return mITSROFrameLengthInBC[lr]; }
  float getITSROFrameLengthMUS(int lr) const { return mITSROFrameLengthMUS[lr]; }
  float getITSROFrameLengthMUSInv(int lr) const { return mITSROFrameLengthMUSInv[lr]; }
  float getITSTimeResMUS(int lr) const { return mITSTimeResMUS[lr]; }
  int getITSTimeBiasInBC(int lr) const { return mITSTimeBiasInBC[lr]; }
  float getITSTimeBiasMUS(int lr) const { return mITSTimeBiasMUS[lr]; }

  ///< time bracket (wrt TF start) of the ROF starting at nBC of the given layer
  BracketF getITSROFTimeBracket(long nBC, int lr) const
  {
    float tMin = (nBC + mITSTimeBiasInBC[lr]) * o2::constants::lhc::LHCBunchSpacingMUS;
    return {tMin, tMin + mITSROFrameLengthMUS[lr]};
  }

  // ==================== >> DPL-driven input >> =======================
  void setITSDictionary(const o2::itsmft::TopologyDictionary* d) { mITSDict = d; }
#ifdef ENABLE_UPGRADES
  void setIT3Dictionary(const o2::its3::TopologyDictionary* d)
  {
    mIT3Dict = d;
  }
#endif

  ///< set flag to use MC truth
  void setMCTruthOn(bool v)
  {
    mMCTruthON = v;
  }

  ///< request VDrift calibration
  void setVDriftCalib(bool v)
  {
    mVDriftCalibOn = v;
  }
  void setTPCVDrift(const o2::tpc::VDriftCorrFact& v);
  void setTPCCorrMaps(const o2::gpu::TPCFastTransformPOD* maph, float lumi);

  ///< print settings
  void print() const;
  void printCandidates() const;

  //>>> ====================== options =============================>>>
  void setUseMatCorrFlag(MatCorrType f) { mUseMatCorrFlag = f; }
  auto getUseMatCorrFlag() const { return mUseMatCorrFlag; }

  //<<< ====================== options =============================<<<

#ifdef _ALLOW_DEBUG_TREES_
  enum DebugFlagTypes : UInt_t {
    MatchTreeAll = 0x1 << 1,      ///< produce matching candidates tree for all candidates
    MatchTreeAccOnly = 0x1 << 2,  ///< fill the matching candidates tree only once the cut is passed
    WinnerMatchesTree = 0x1 << 3, ///< separate debug tree for winner matches
    TPCOrigTree = 0x1 << 4        ///< original TPC tracks with some aux info
  };
  ///< check if partucular flags are set
  bool isDebugFlag(UInt_t flags) const { return mDBGFlags & flags; }

  ///< get debug trees flags
  UInt_t getDebugFlags() const { return mDBGFlags; }

  ///< set or unset debug stream flag
  void setDebugFlag(UInt_t flag, bool on = true);

  ///< set the name of output debug file
  void setDebugTreeFileName(std::string name)
  {
    if (!name.empty()) {
      mDebugTreeFileName = name;
    }
  }

  ///< get the name of output debug file
  const std::string& getDebugTreeFileName() const { return mDebugTreeFileName; }

  ///< fill matching debug tree
  void fillTPCITSmatchTree(int itsID, int tpcID, int rejFlag, float chi2 = -1., float tCorr = 0.);
  void dumpWinnerMatches();
  void dumpTPCOrig(bool acc, int tpcIndex);
#endif

 private:
  void updateTimeDependentParams();

  int findLaddersToCheckBOn(int ilr, int lad0, const o2::math_utils::CircleXYf_t& circle, float errYFrac,
                            std::array<int, MaxLadderCand>& lad2Check) const;
  int findLaddersToCheckBOff(int ilr, int lad0, const o2::math_utils::IntervalXYf_t& trcLinPar, float errYFrac,
                             std::array<int, MatchTPCITS::MaxLadderCand>& lad2Check) const;
  bool prepareTPCData();
  bool prepareITSData();
  bool prepareFITData();
  int prepareInteractionTimes();
  int prepareTPCTracksAfterBurner();
  int addTPCSeed(const o2::track::TrackParCov& _tr, float t0, float terr, o2::dataformats::GlobalTrackID srcGID, int tpcID);

  int preselectChipClusters(std::vector<int>& clVecOut, const ClusRange& clRange, const ABLayerView& clView,
                            float trackY, float trackZ, float tolerY, float tolerZ) const;
  void flagUsedITSClusters(const o2::its::TrackITS& track);

  int doMatching(int sec);

  bool refitTPCInward(o2::track::TrackParCov& trcIn, float& chi2, float xTgt, int trcID, float timeTB) const;
  bool refitTPCSeedInward(o2::track::TrackParCov& trc, const TrackLocTPC& tTPC, float timeMUS) const;
  bool getPairTime(const TrackLocITS& tITS, const TrackLocTPC& tTPC, float& timeC, float& timeErr) const;
  bool needsTPCRefit(const TrackLocTPC& tTPC, float t, float minDZ) const
  {
    return tTPC.constraint != TrackLocTPC::Constrained && std::abs(tTPC.getSignedDT(t - tTPC.time0) * mTPCVDrift) > minDZ;
  }
  int findTPCRefit(int tpcWID, float t, float maxDZ) const;
  void mergeSectorMatchRecords();

  void selectBestMatches();
  bool isDisabledTPC(const TrackLocTPC& t) const;
  bool isDisabledITS(const TrackLocITS& t) const;

  int compareTPCITSTracks(const TrackLocITS& tITS, const TrackLocTPC& tTPC, float& chi2) const;
  float getPredictedChi2NoZ(const o2::track::TrackParCov& trITS, const o2::track::TrackParCov& trTPC) const;
  bool propagateToRefX(o2::track::TrackParCov& trc, o2::track::TrackLTIntegral* lti = nullptr);
  void addLastTrackCloneForNeighbourSector(int sector, o2::track::TrackLTIntegral* trackLTInt = nullptr);

  ///< convert time bracket to IR bracket
  BracketIR tBracket2IRBracket(const BracketF tbrange) const;

  ///< convert time to ITS ROFrame units in case of continuous ITS readout
  int time2ITSROFrameCont(float t) const
  {
    int rof = (t - mITSTimeBiasMUS[mITSClockLayer]) * mITSROFrameLengthMUSInv[mITSClockLayer];
    if (rof < 0) {
      rof = 0;
    }
    // the rof is estimated continuous counter but the actual bins might have gaps (e.g. HB rejects etc)-> use mapping
    return rof < int(mITSTrackROFContMapping.size()) ? mITSTrackROFContMapping[rof] : mITSTrackROFContMapping.back();
  }

  ///< convert TPC time bin to microseconds
  float tpcTimeBin2Z(float tbn) const { return tbn * mTPCBin2Z; }

  ///< convert TPC time bin to microseconds
  float tpcTimeBin2MUS(float tbn) const { return tbn * mTPCTBinMUS; }

  ///< convert TPC time bin to nanoseconds
  float tpcTimeBin2NS(float tbn) const { return tbn * mTPCTBinNS; }

  ///< convert Z interval to TPC time-bins
  float z2TPCBin(float z) const { return z * mZ2TPCBin; }

  ///< convert TPC time-bins to Z interval
  float tpcBin2Z(float t) const { return t * mTPCBin2Z; }

  ///< rought check of 2 track params difference, return -1,0,1 if it is <,within or > than tolerance
  int roughCheckDif(float delta, float toler, int rejFlag) const
  {
    return delta > toler ? rejFlag : (delta < -toler ? -rejFlag : Accept);
  }

  const ITSCluster& getITSCluster(int composedID) const
  {
    return mITSClustersArray[o2::itsmft::clusID2Layer(composedID)][o2::itsmft::clusID2Index(composedID)];
  }

  // ========================= AFTERBURNER =========================
  int prepareABSeeds();
  void prepareABClusters();
  void updateABLayerView(ABLayerView& view, int lr, int rof, int nROFs) const;
  bool buildABSeedTrack(const ABSeed& seed, o2::track::TrackParCov& trc) const;
  void refitABSeedBases(const std::vector<uint8_t>& outerOK);
  const ABCandidate& getABCandidate(const ABCandKey& key) const { return mABThreads[key.thread].cands[key.index]; }
  void processABSeed(int sid, ABThreadScratch& scratch) const;
  void followABSeed(const ABThreadScratch::Hyp& parent, const ABLayerView& clView, int lrID, ABThreadScratch& scratch) const;
  float correctTPCTrack(o2::track::TrackParCov& trc, const TrackLocTPC& tTPC, const InteractionCandidate& cand) const; // RS FIXME will be needed for refit
  //================================================================

  bool mInitDone = false;  ///< flag init already done
  bool mFieldON = true;    ///< flag for field ON/OFF
  bool mCosmics = false;   ///< flag cosmics mode
  bool mMCTruthON = false; ///< flag availability of MC truth
  float mBz = 0;           ///< nominal Bz
  int mTFCount = 0;        ///< internal TF counter for debugger
  int mNThreads = 1;       ///< number of OMP threads
  int mNHBPerTF = 0;
  int mNTPCOccBinLength = 0; ///< TPC occ. histo bin length in TBs
  float mNTPCOccBinLengthInv;
  o2::InteractionRecord mStartIR{0, 0}; ///< IR corresponding to the start of the TF

  ///========== Parameters to be set externally, e.g. from CCDB ====================
  const Params* mParams = nullptr;
  const o2::ft0::InteractionTag* mFT0Params = nullptr;
  const AlpParamITS* mAlpParams = nullptr; ///< ITS Alpide parameters, set externally

  MatCorrType mUseMatCorrFlag = MatCorrType::USEMatCorrTGeo;
  bool mUseBCFilling = false; ///< use BC filling for candidates validation
  bool mSkipTPCOnly = false;  ///< for test only: don't use TPC only tracks, use only external ones
  bool mUseFT0 = false;       ///< FT0 information is available

  ///< do we use track Z difference to reject fake matches? makes sense for triggered mode only
  bool mCompareTracksDZ = false;
  bool mInitOnceDone = false;

  float YMaxAtXMatchingRef = 999.; ///< max Y in the sector at reference X

  float mSectEdgeMargin = 0.; ///< crude check if ITS track should be matched also in neighbouring sector

  ///< safety margin in TPC time bins when estimating TPC track tMin and tMax from
  ///< assigned time0 and its track Z position (converted from mTPCTimeEdgeZSafeMargin)
  float mTPCTimeEdgeTSafeMargin = 0.f;
  float mTPCExtConstrainedNSigmaInv = 0.f; // inverse for NSigmas for TPC time-interval from external constraint time sigma
  ///< ITS ROF timings, always filled for all NITSLayers, also when all layers share the same ROF.
  ///< t_i(lr) = (I_ROF*mITSROFrameLengthInBC[lr] + mITSTimeBiasInBC[lr])*BCLength_MUS
  int mITSClockLayer = 0;                                  ///< layer defining the ITS tracks ROFRecords granularity
  std::array<int, NITSLayers> mITSROFrameLengthInBC{};     ///< ITS RO frame in BC per layer (cont. mode only)
  std::array<float, NITSLayers> mITSROFrameLengthMUS{};    ///< ITS RO frame in \mus per layer
  std::array<float, NITSLayers> mITSROFrameLengthMUSInv{}; ///< inverse ITS RO frame in \mus per layer
  std::array<float, NITSLayers> mITSTimeResMUS{};          ///< nominal ITS time resolution derived from per-layer ROF
  std::array<int, NITSLayers> mITSTimeBiasInBC{};          ///< ITS RO frame shift in BC per layer
  std::array<float, NITSLayers> mITSTimeBiasMUS{};         ///< ITS RO frame shift in \mus per layer
  float mTPCVDrift = -1.;                  ///< TPC drift speed in cm/microseconds
  float mTPCVDriftInv = -1.;               ///< inverse TPC nominal drift speed in cm/microseconds
  float mTPCDriftTimeOffset = 0;           ///< drift time offset in mus
  float mTPCTBinMUS = 0.;                  ///< TPC time bin duration in microseconds
  float mTPCTBinNS = 0.;                   ///< TPC time bin duration in ns
  float mTPCTBinMUSInv = 0.;               ///< inverse TPC time bin duration in microseconds
  float mZ2TPCBin = 0.;                    ///< conversion coeff from Z to TPC time-bin
  float mTPCBin2Z = 0.;                    ///< conversion coeff from TPC time-bin to Z
  float mNTPCBinsFullDrift = 0.;           ///< max time bin for full drift
  float mTPCZMax = 0.;                     ///< max drift length
  float mTPCmeanX0Inv = 1. / 31850.;       ///< TPC gas 1/X0

  float mMinTPCTrackPtInv = 999.; ///< cutoff on TPC track inverse pT
  float mMinITSTrackPtInv = 999.; ///< cutoff on ITS track inverse pT
  bool mVDriftCalibOn = false;    ///< flag to produce VDrift calibration data
  o2::tpc::VDriftCorrFact mTPCDrift{};
  const o2::gpu::TPCFastTransformPOD* mTPCCorrMaps = nullptr;
  float mLumiCTP{-1};

  std::unique_ptr<o2::gpu::GPUO2InterfaceRefit> mTPCRefitter; ///< TPC refitter used for TPC tracks refit during the reconstruction

  o2::BunchFilling mBunchFilling;
  std::array<int16_t, o2::constants::lhc::LHCMaxBunches> mClosestBunchAbove; // closest filled bunch from above
  std::array<int16_t, o2::constants::lhc::LHCMaxBunches> mClosestBunchBelow; // closest filled bunch from below

  std::array<float, 5> mCovDiagInner{}; ///< total cov.matrix extra diagonal error from TrackTuneParams
  std::array<float, 5> mCovDiagOuter{}; ///< total cov.matrix extra diagonal error from TrackTuneParams

  const o2::itsmft::ChipMappingITS ITSChMap{};

  const o2::globaltracking::RecoContainer* mRecoCont = nullptr;
  ///>>>------ these are input arrays which should not be modified by the matching code
  //           since this info is provided by external device
  gsl::span<const o2::tpc::TrackTPC> mTPCTracksArray;      ///< input TPC tracks span
  gsl::span<const o2::tpc::TPCClRefElem> mTPCTrackClusIdx; ///< input TPC track cluster indices span
  gsl::span<const o2::itsmft::ROFRecord> mITSTrackROFRec;  ///< input ITS tracks ROFRecord span
  gsl::span<const o2::its::TrackITS> mITSTracksArray;      ///< input ITS tracks span
  gsl::span<const int> mITSTrackClusIdx;                   ///< input ITS track cluster indices span
  std::array<std::vector<ITSCluster>, NITSLayers> mITSClustersArray{};              ///< ITS clusters created in loadInput
  std::array<std::vector<uint8_t>, NITSLayers> mITSClusterSizes{};                  ///< ITS cluster sizes created in loadInput
  std::array<gsl::span<const o2::itsmft::ROFRecord>, NITSLayers> mITSClusterROFRec; ///< input ITS clusters ROFRecord span
  int mNITSClusters = 0;
  gsl::span<const o2::ft0::RecPoints> mFITInfo;             ///< optional input FIT info span

  gsl::span<const unsigned char> mTPCRefitterShMap; ///< externally set TPC clusters sharing map
  gsl::span<const unsigned int> mTPCRefitterOccMap; ///< externally set TPC clusters occupancy map
  const o2::itsmft::TopologyDictionary* mITSDict{nullptr}; // cluster patterns dictionary
#ifdef ENABLE_UPGRADES
  const o2::its3::TopologyDictionary* mIT3Dict{nullptr}; // cluster patterns dictionary
#endif

  const o2::tpc::ClusterNativeAccess* mTPCClusterIdxStruct = nullptr; ///< struct holding the TPC cluster indices

  std::array<const o2::dataformats::MCTruthContainer<o2::MCCompLabel>*, NITSLayers> mITSClsLabels{}; ///< input ITS Cluster MC labels
  gsl::span<const o2::MCCompLabel> mITSTrkLabels;                                    ///< input ITS Track MC labels
  gsl::span<const o2::MCCompLabel> mTPCTrkLabels;                                    ///< input TPC Track MC labels
  /// <<<-----

  size_t mNMatches = 0;
  size_t mNCalibPrelim = 0;
  size_t mNMatchesControl = 0;

  size_t mNABRefsClus = 0;
  std::vector<InteractionCandidate> mInteractions; ///< possible interaction times
  std::vector<int> mInteractionMUSLUT;             ///< LUT for interactions in 1MUS bins

  ///< per-sector matching candidates, at most maxMatchCandidates per TPC track, sorted in quality at the end of doMatching
  std::array<std::vector<MatchRecord>, o2::constants::math::NSectors> mMatchRecordsSec;
  std::vector<MatchRecord> mMatchRecordsAll;   ///< all candidates, merged from mMatchRecordsSec in quality order
  std::vector<MatchRecord> mMatchRecords;      ///< winner matches, referred by the matchID of their TPC and ITS tracks
  std::vector<TPCRefit> mTPCRefits;            ///< TPC tracks refitted with imposed time in the winners selection
  std::vector<int> mTPCRefitFirst;             ///< per mTPCWork entry: 1st refit in mTPCRefits, MinusOne if none
  std::atomic<int> mNWinnerTPCRefitsLocal{0};  ///< winners refitted in refitTrackTPCITS since their TPC refit was not done in the selection
  std::atomic<int> mNWinnerTPCRefitsFailed{0}; ///< of them failed

  ////  std::vector<int> mITSROFofTPCBin;    ///< aux structure for mapping of TPC time-bins on ITS ROFs
  std::vector<BracketF> mITSROFTimes;       ///< min/max times of ITS ROFs in \mus
  std::vector<TrackLocTPC> mTPCWork;        ///< TPC track params prepared for matching
  std::vector<TrackLocITS> mITSWork;        ///< ITS track params prepared for matching
  std::vector<o2::MCCompLabel> mTPCLblWork; ///< TPC track labels
  std::vector<o2::MCCompLabel> mITSLblWork; ///< ITS track labels
  std::vector<float> mWinnerChi2Refit;      ///< vector of refitChi2 for winners
  std::vector<float> mTBinClOcc;            ///< TPC occupancy histo: i-th entry is the integrated occupancy for ~1 orbit starting from the TB = i*mNTPCOccBinLength

  // ------------------------------
  std::vector<ABSeed> mABSeeds;            ///< AB seeds, for every interaction candidate in the range InteractionCandidate::seedsRef
  std::vector<ABSeedBase> mABSeedBases;    ///< TPC tracks refitted with imposed IC time, shared by AB seeds
  std::vector<ABThreadScratch> mABThreads; ///< per-thread AB working space
  std::vector<ABCandKey> mABCandKeys;      ///< keys of the final hypotheses of all seeds (held in ABThreadScratch::cands), sorted in quality
  std::vector<ABCandKey> mABWinners;       ///< keys of the AB winners
  ///< indices of selected track entries in mTPCWork (for tracks selected by AfterBurner)
  std::vector<int> mTPCABIndexCache;
  ///< per storage-slot status of ITS clusters wrt AfterBurner: -1: free, -10: used by an external ITS track or a validated AB track.
  ///< The slot is the layer for per-layer clusters input, 0 for the monolithic one; only the slots used by the AfterBurner are booked
  ITSClusStatus mABClusterStatus;
  std::array<ABLayerClusters, NITSLayers> mABLayerClusters; ///< per (layer, ROF) blocks of AB-usable clusters; filled for the AB layers and the ROF times also for the clock layer
  std::array<int, NITSLayers + 1> mABChipsBounds{};         ///< the layer lr owns the global chip IDs [mABChipsBounds[lr], mABChipsBounds[lr+1])
  float mABROFMarginMUS = 0.f;                              ///< effective margin for candidate time to ITS ROF matching: abROFMarginMUS clamped to below half of the shortest AB layer ROF
  float mITSMaxROFOverhangMUS = 0.f;                        ///< max excess of ITS track time brackets over the end of their clock-layer ROF in the current TF

  ///< per sector indices of TPC track entry in mTPCWork
  std::array<std::vector<int>, o2::constants::math::NSectors> mTPCSectIndexCache;
  ///< per sector indices of ITS track entry in mITSWork
  std::array<std::vector<int>, o2::constants::math::NSectors> mITSSectIndexCache;

  ///< indices of 1st TPC tracks with time above the ITS ROF time
  std::array<std::vector<int>, o2::constants::math::NSectors> mTPCTimeStart;
  ///< indices of 1st entries of ITS tracks starting at given ROframe
  std::array<std::vector<int>, o2::constants::math::NSectors> mITSTimeStart;

  /// mapping for tracks' continuos ROF cycle to actual continuous readout ROFs with eventual gaps
  std::vector<int> mITSTrackROFContMapping;

  o2::its::RecoGeomHelper mRGHelper; ///< helper for cluster and geometry access

#ifdef _ALLOW_DEBUG_TREES_
  std::unique_ptr<o2::utils::TreeStreamRedirector> mDBGOut;
  std::array<std::vector<MatchCheckInfo>, o2::constants::math::NSectors> mMatchCheckInfoSec; ///< per-sector checked pairs for MatchTree* debug flags
  UInt_t mDBGFlags = 0;
  std::string mDebugTreeFileName = "dbg_TPCITSmatch.root"; ///< name for the debug tree file
#endif

  ///----------- aux stuff --------------///
  static constexpr float Tan70 = 2.74747771e+00;       // tg(70 degree): std::tan(70.*o2::constants::math::PI/180.);
  static constexpr float Cos70I2 = 1. + Tan70 * Tan70; // 1/cos^2(70) = 1 + tan^2(70)
  static constexpr float MaxSnp = 0.9;                 // max snp of ITS or TPC track at xRef to be matched
  static constexpr float MaxTgp = 2.064;               // max tg corresponting to MaxSnp = MaxSnp/std::sqrt(1.-MaxSnp^2)
  static constexpr float MinTBToCleanCache = 600.;     // keep in AB ITS cluster refs cache at most this number of TPC bins
  static const o2::gpu::GPUTPCGeometry TPCGeometry;

  enum TimerIDs { SWTot,
                  SWPrepITS,
                  SWPrepTPC,
                  SWDoMatching,
                  SWSelectBest,
                  SWRefit,
                  SWABSeeds,
                  SWABMatch,
                  SWABWinners,
                  SWABRefit,
                  SWIO,
                  SWDBG,
                  NStopWatches };
  static constexpr std::string_view TimerName[] = {"Total", "PrepareITS", "PrepareTPC", "DoMatching", "SelectBest", "Refit",
                                                   "ABSeeds", "ABMatching", "ABWinners", "ABRefit", "IO", "Debug"};
  TStopwatch mTimer[NStopWatches];
};

//______________________________________________
inline bool MatchTPCITS::isDisabledITS(const TrackLocITS& t) const { return t.matchID < 0; }

//______________________________________________
inline bool MatchTPCITS::isDisabledTPC(const TrackLocTPC& t) const { return t.matchID < 0; }

} // namespace globaltracking
} // namespace o2

#endif

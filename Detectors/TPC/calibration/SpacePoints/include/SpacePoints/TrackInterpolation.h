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

/// \file TrackInterpolation.h
/// \brief Definition of the TrackInterpolation class
///
/// \author Ole Schmidt, ole.schmidt@cern.ch

#ifndef ALICEO2_TPC_TRACKINTERPOLATION_H_
#define ALICEO2_TPC_TRACKINTERPOLATION_H_

#include <gsl/span>
#include <algorithm>
#include <cmath>
#include "CommonDataFormat/EvIndex.h"
#include "CommonDataFormat/RangeReference.h"
#include "ReconstructionDataFormats/Track.h"
#include "ReconstructionDataFormats/TrackTPCITS.h"
#include "ReconstructionDataFormats/MatchInfoTOF.h"
#include "ReconstructionDataFormats/GlobalTrackID.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "DataFormatsITSMFT/Cluster.h"
#include "DataFormatsITSMFT/TrkClusRef.h"
#include "DataFormatsITSMFT/TopologyDictionary.h"
#include "DataFormatsITS/TrackITS.h"
#include "DataFormatsTPC/TrackTPC.h"
#include "DataFormatsTPC/Constants.h"
#include "DataFormatsTOF/Cluster.h"
#include "DataFormatsTRD/TrackTRD.h"
#include "DataFormatsTRD/Tracklet64.h"
#include "DataFormatsTRD/CalibratedTracklet.h"
#include "SpacePoints/SpacePointsCalibParam.h"
#include "SpacePoints/SpacePointsCalibConfParam.h"
#include "TPCReconstruction/TPCFastTransformHelperO2.h"
#include "DetectorsBase/Propagator.h"
#include "DataFormatsGlobalTracking/RecoContainer.h"
#include "DataFormatsITSMFT/ClustersPerLayer.h"
#include "GPUTRDRecoParam.h"
#include "TRDBase/Geometry.h"
#include "CommonUtils/TreeStreamRedirector.h"

class TTree;

namespace o2
{

namespace gpu
{
class GPUParam;
}

namespace tpc
{
class VDriftCorrFact;

/// Internal struct used to store the unbinned TPC cluster residuals with float values
struct TPCClusterResiduals {
  float dy{};           ///< residual in Y
  float dz{};           ///< residual in Z
  float y{};            ///< Y position of track
  float z{};            ///< Z position of track
  float snp{};          ///< sin of the phi angle between padrow and track
  unsigned char sec{};  ///< sector number 0..35
  unsigned char dRow{}; ///< distance to previous row in units of pad rows
  unsigned char flags{}; ///< cluster flags
  ClassDefNV(TPCClusterResiduals, 6);
};

/// This struct is used to store the unbinned TPC cluster residuals in a compact way
/// (this is the data type which will be sent from the EPNs to the aggregator)
struct UnbinnedResid {
  UnbinnedResid() = default;
  UnbinnedResid(float dyIn, float dzIn, float tgSlpIn, float yIn, float zIn,
                unsigned char rowIn, unsigned char secIn, short chanIn = -1, bool rejFlag = false) : dy(packToShort(dyIn, param::MaxResid)),
                                                                                                     dz(packToShort(dzIn, param::MaxResid)),
                                                                                                     tgSlp(packToShort(tgSlpIn, param::MaxTgSlp, std::abs(tgSlpIn) < param::MaxTgSlp ? 0x7fff - 1 : 0x7fff)),
                                                                                                     y(packToShort(yIn, param::MaxY)),
                                                                                                     z(packToShort(zIn, param::MaxZ)),
                                                                                                     row(rowIn),
                                                                                                     sec(secIn),
                                                                                                     channel(chanIn),
                                                                                                     rejected(rejFlag) {}
  short dy{0};          ///< residual in y
  short dz{0};          ///< residual in z
  short tgSlp{0};       ///< tan of the phi angle between padrow and track
  short y{0};           ///< y position of the track, needed for binning
  short z{0};           ///< z position of the track, needed for binning
  unsigned char row{0}; ///< TPC pad row
  unsigned char sec{0}; ///< TPC sector (0..35)
  short channel{-1};    ///< extra channel info (ITS chip ID, TRD chamber, TOF main pad within the sector)
  bool rejected{false}; ///< residual is flagged as rejected in the validateTrack

  /// value (|value| <= maximum) packed into a signed short, rounded to the nearest step. The scale is fixed at 0x7fff steps per maximum
  /// (decoded everywhere as short * maximum / 0x7fff); limit only clips the result to +-limit (e.g. 0x7fff - 1 for an unclamped tgSlp, to
  /// keep 0x7fff as the clamp marker), it does not change the scale. A plain cast would truncate towards zero, i.e. move every value
  /// towards zero by up to one step: the decoded cluster position y + dy then depends on the sign of dy below the step size, which
  /// biases residuals binned by the cluster position on sub-pad scales
  static short packToShort(float value, float maximum, int limit = 0x7fff)
  {
    return static_cast<short>(std::clamp<long>(std::lround(value * 0x7fff / maximum), -limit, limit));
  }

  /// true if tgSlp was saturated at +-param::MaxTgSlp (scdcalib.clampTgSlp): unclamped values have |tgSlp| <= 0x7fff - 1
  bool isTgSlpClamped() const { return tgSlp == 0x7fff || tgSlp == -0x7fff; }
  /// tgSlp marker of a position-only TPC cluster (scdcalib.keepClustersOnPropFail): no reference track at this cluster, or a residual
  /// beyond param::MaxResid; y and z are the cluster position, dy = dz = 0. Not reachable by the tgSlp packing (|tgSlp| <= 0x7fff)
  static constexpr short TgSlpPositionOnly = -0x8000;
  bool isPositionOnly() const { return tgSlp == TgSlpPositionOnly; }
  bool isTPC() const { return row < constants::MAXGLOBALPADROW; }
  bool isTRD() const { return row >= 160 && row < 166; }
  bool isTOF() const { return row == 170; }
  bool isITS() const { return row >= 180; }
  int getDetID() const { return isTPC() ? 1 : (isITS() ? 0 : (isTRD() ? 2 : (isTOF() ? 3 : -1))); }
  int getITSLayer() const { return row - 180; }
  int getTRDLayer() const { return row - 160; }
  float getAlpha() const;
  float getX() const;

  static void init(long timestamp = -1);
  static void checkInitDone();
  static bool gInitDone;

  ClassDefNV(UnbinnedResid, 3);
};

struct DetInfoResid { // detector info associated with residual
  uint32_t word = 0;  // container interpreted in a different way depending on the detector type
  //
  // TPC view: qTot and qMax of the cluster
  uint16_t qTotTPC() const { return static_cast<uint16_t>(word & 0xFFFFu); }
  uint16_t qMaxTPC() const { return static_cast<uint16_t>((word >> 16) & 0xFFFFu); }
  void setTPC(uint16_t qTot, uint16_t qMax) { word = (static_cast<uint32_t>(qMax) << 16) | static_cast<uint32_t>(qTot); }
  //
  // TRD view: q0, q1, q2 + calibrated slope (truncated to in +-3.5 range)
  static constexpr uint32_t TRDQ0NB = 7, TRDQ1NB = 7, TRDQ2NB = 6, TRDSlpNB = 12;
  static constexpr uint32_t TRDQ0Msk = (1 << TRDQ0NB) - 1, TRDQ1Msk = (1 << TRDQ1NB) - 1, TRDQ2Msk = ((1 << TRDQ2NB) - 1), TRDSlpMsk = (1 << TRDSlpNB) - 1;
  static constexpr float TRDMaxSlope = 3.5, TRDSlope2Int = ((1 << TRDSlpNB) - 1) / (2 * TRDMaxSlope), TRDInt2Slope = 1.f / TRDSlope2Int;
  uint16_t q0TRD() const { return static_cast<uint16_t>(word & TRDQ0Msk); }
  uint16_t q1TRD() const { return static_cast<uint16_t>((word >> TRDQ0NB) & TRDQ1Msk); }
  uint16_t q2TRD() const { return static_cast<uint16_t>((word >> (TRDQ0NB + TRDQ1NB)) & TRDQ2Msk); }
  float slopeTRD() const { return ((word >> (TRDQ0NB + TRDQ1NB + TRDQ2NB)) & TRDSlpMsk) * TRDInt2Slope - TRDMaxSlope; }
  void setTRD(uint8_t q0, uint8_t q1, uint8_t q2, float slope)
  {
    float rslope = (slope + TRDMaxSlope) * TRDSlope2Int;
    if (rslope < 0.f) {
      rslope = 0;
    } else if (rslope > TRDSlpMsk) {
      rslope = TRDSlpMsk;
    }
    uint32_t slpI = std::round(rslope);
    word = (static_cast<uint32_t>(slpI << (TRDQ0NB + TRDQ1NB + TRDQ2NB)) |
            static_cast<uint32_t>((q2 & TRDQ2Msk) << (TRDQ0NB + TRDQ1NB)) |
            static_cast<uint32_t>((q1 & TRDQ1Msk) << TRDQ0NB) |
            static_cast<uint32_t>(q0 & TRDQ0Msk));
  }
  //
  // TOF view (time difference in \mus wrt seeding ITS-TPC track)
  float timeTOF() const { return std::bit_cast<float>(word); }
  void setTOF(float t) { word = std::bit_cast<uint32_t>(t); }
  //
  // No info for ITS is stored
  //
  // PV view (time difference in \mus wrt contributing ITS-TPC track)
  float timePV() const { return std::bit_cast<float>(word); }
  void setPV(float t) { word = std::bit_cast<uint32_t>(t); }

  ClassDefNV(DetInfoResid, 1);
};

/// Structure for the information required to associate each residual with a given track type (ITS-TPC-TRD-TOF, etc)
struct TrackDataCompact {
  TrackDataCompact() = default;
  TrackDataCompact(uint32_t idx, std::array<uint8_t, 4> mlt, uint8_t nRes, uint8_t source, uint8_t nextraRes = 0, int8_t filt = -1) : idxFirstResidual(idx), multStack{mlt}, nResiduals(nRes), sourceId(source), filterFlag(filt), nExtDetResid(nextraRes) {}
  uint32_t idxFirstResidual; ///< the index of the first residual from this track
  std::array<uint8_t, 4> multStack{}; // multiplicity in the stack packed as asinh(x*0.05)/0.05
  uint8_t nResiduals;        ///< total number of TPC residuals associated to this track
  uint8_t nExtDetResid = 0;  ///< number of external detectors (wrt TPC) residuals stored, on top of clIdx.getEntries
  uint8_t sourceId;          ///< source ID obtained from the global track ID
  int8_t filterFlag = -1;    ///< -1: validation was not done, 0: validated, >0 : reason not passing validation, see validateTrack method

  void setMultStack(float v, int stack)
  {
    uint32_t mltPacked = std::round(std::asinh(v * 0.05) / 0.05);
    multStack[stack] = mltPacked < 0xff ? mltPacked : 0xff;
  }
  float getMultStack(int stack) const
  {
    return std::sinh(multStack[stack] * 0.05) / 0.05;
  }
  float getMultStackPacked(int stack) const { return multStack[stack]; }

  ClassDefNV(TrackDataCompact, 4);
};

// TODO add to UnbinnedResid::sec flag if cluster was used or not
// TODO add to TrackDataCompact::sourceId flag if track was used or not (if possible)

/// Heavy structure with track parameterizations + track points for debugging
struct TrackDataExtended {
  o2::dataformats::GlobalTrackID gid{};              ///< GID of the most global barrel track
  o2::its::TrackITS trkITS{};                        ///< ITS seeding track
  o2::tpc::TrackTPC trkTPC{};                        ///< TPC track (including dEdx information)
  o2::trd::TrackTRD trkTRD{};                        ///< TRD seeding track
  o2::track::TrackPar trkOuter{};                    ///< refit of TRD and/or TOF points
  o2::dataformats::MatchInfoTOF matchTOF{};          ///< TOF matching information
  std::vector<o2::BaseCluster<float>> clsITS{};      ///< attached ITS clusters
  std::vector<o2::trd::Tracklet64> trkltTRD{};       ///< attached TRD tracklets (if available)
  std::vector<o2::trd::CalibratedTracklet> clsTRD{}; ///< the TRD space points (if available)
  o2::tof::Cluster clsTOF{};                         ///< the TOF cluster (if available)
  o2::dataformats::RangeReference<> clIdx{};         ///< index of first cluster residual and total number of cluster residuals of this track
  uint8_t nExtDetResid = 0;                          ///< number of external detectors (to TPC) residuals stored, on top of clIdx.getEntries
  int8_t filterFlag = -1;                            ///< -1: validation was not done, 0: validated, >0 : reason not passing validation, see validateTrack method
  ClassDefNV(TrackDataExtended, 4);
};

/// Structure filled for each track with track quality information and a vector with TPCClusterResiduals
struct TrackData {
  o2::dataformats::GlobalTrackID gid{};      ///< global track ID for seeding track
  o2::track::TrackParCov par{};              ///< ITS track at inner TPC radius
  float dEdxTPC{};                           ///< TPC dEdx information
  float chi2TPC{};                           ///< chi2 of TPC track
  float chi2ITS{};                           ///< chi2 of ITS track
  float chi2TRD{};                           ///< chi2 of TRD track
  float deltaTOF{};                          ///< TOFsignal - T0 - texp(PID), if T0 is available

  unsigned short nClsTPC{};                  ///< number of attached TPC clusters
  unsigned short nClsITS{};                  ///< number of attached ITS clusters
  unsigned short nTrkltsTRD{};               ///< number of attached TRD tracklets
  unsigned short clAvailTOF{};               ///< whether or not track seed has a matched TOF cluster, if so, gives the resolution of the T0 in ps
  short TRDTrkltSlope[6] = {};               ///< TRD tracklet slope 0x7fff / param::MaxTRDSlope
  uint8_t nExtDetResid = 0;                  ///< number of external detectors (to TPC) residuals stored, on top of clIdx.getEntries
  int8_t filterFlag = -1;                    ///< -1: validation was not done, 0: validated, >0 : reason not passing validation, see validateTrack method
  o2::dataformats::RangeReference<> clIdx{}; ///< index of first cluster residual and total number of TPC cluster residuals of this track
  std::array<uint8_t, 4> multStack{};        // multiplicity in the stack packed as asinh(x*0.05)/0.05
  float getT0Error() const { return float(clAvailTOF); }
  bool isTOFAvail() const { return clAvailTOF != 0; }

  void setMultStack(float v, int stack)
  {
    uint32_t mltPacked = std::round(std::asinh(v * 0.05) / 0.05);
    multStack[stack] = mltPacked < 0xff ? mltPacked : 0xff;
  }
  float getMultStack(int stack) const
  {
    return std::sinh(multStack[stack] * 0.05) / 0.05;
  }
  float getMultStackPacked(int stack) const { return multStack[stack]; }

  ClassDefNV(TrackData, 12);
};

/// MC truth for a TrackData entry (stored only for MC, aligned 1:1 with the TrackData vector)
struct TrackDataMC {
  enum Flags : uint8_t { HasITSOut = 0x1,    ///< parITSOut is filled
                         HasTPCIn = 0x2,     ///< parTPCIn is filled
                         FakeITSTPC = 0x4,   ///< ITS and TPC parts of the track have different MC labels
                         HasTRDIn = 0x8,     ///< parTRDIn is filled
                         IsPrimary = 0x10 }; ///< the particle of the ITS-TPC part is a primary (MCTrack::isPrimary)
  o2::MCCompLabel label{};                   ///< MC label of the ITS-TPC part of the seeding track
  o2::MCCompLabel labelITS{};                ///< MC label of its ITS part
  o2::MCCompLabel labelTPC{};                ///< MC label of its TPC part
  o2::track::TrackPar parITSOut{};           ///< truth at x and alpha of TrackData::par, from the nearest ITS track reference (propagated with the material correction, true mass)
  o2::track::TrackPar parTPCIn{};            ///< truth at the first TPC track reference (sector frame)
  float distITSRef{-1.f};                    ///< 3D distance between the ITS track reference used and TrackData::par in cm
  float distTPCRef{-1.f};                    ///< distance (y,z) between parTPCIn propagated to the innermost TPC cluster of the track and that cluster in cm (large: wrong leg, looper, fake)
  o2::track::TrackPar parTRDIn{};            ///< truth at the first TRD track reference (sector frame), TRD-matched seeds only
  float yTRD[6] = {};                        ///< truth y at the x of the TRD tracklet of each layer (tracklet sector frame), see trdLayerMask
  float zTRD[6] = {};                        ///< truth z at the x of the TRD tracklet of each layer (tracklet sector frame), see trdLayerMask
  uint8_t trdLayerMask{0};                   ///< bit i set: yTRD[i], zTRD[i] filled
  int pdg{0};                                ///< PDG code of the particle of the ITS-TPC part (as for the origin and TRD fields)
  o2::MCCompLabel motherLabel{};             ///< MC label of the mother of the particle of the ITS-TPC part (for primaries the generator-level parent)
  int motherPdg{0};                          ///< PDG code of that mother (0: none)
  float prodX{0.f};                          ///< production vertex x of the particle of the ITS-TPC part (global, cm)
  float prodY{0.f};                          ///< production vertex y (global, cm)
  float prodZ{0.f};                          ///< production vertex z (global, cm)
  float prodPx{0.f};                         ///< momentum at production x (global, GeV/c), e.g. to compare a track propagated to the vertex
  float prodPy{0.f};                         ///< momentum at production y (global, GeV/c)
  float prodPz{0.f};                         ///< momentum at production z (global, GeV/c)
  int sisterIdx{-1};                         ///< index in the TrackData vector of another stored track with the same mother (cycling through all of them if more than two), -1: none
  uint8_t process{0};                        ///< production process of the particle of the ITS-TPC part (TMCProcess)
  uint8_t flags{0};
  bool hasITSOut() const { return flags & HasITSOut; }
  bool hasTPCIn() const { return flags & HasTPCIn; }
  bool isFakeITSTPC() const { return flags & FakeITSTPC; }
  bool hasTRDIn() const { return flags & HasTRDIn; }
  bool isPrimary() const { return flags & IsPrimary; }
  ClassDefNV(TrackDataMC, 3);
};

/// \class TrackInterpolation
/// This class is retrieving the TPC space point residuals by interpolating ITS/TRD/TOF tracks.
/// The residuals are stored in the specified vectors of TPCClusterResiduals
/// It has been ported from the AliTPCcalibAlignInterpolation class from AliRoot.
class TrackInterpolation
{
 public:
  using MatCorrType = o2::base::Propagator::MatCorrType;
  using ITSClusters = o2::itsmft::ClustersPerLayer<o2::BaseCluster<float>>;

  /// Default constructor
  TrackInterpolation() = default;

  // since this class has pointer members, we should explicitly delete copy and assignment operators
  TrackInterpolation(const TrackInterpolation&) = delete;
  TrackInterpolation& operator=(const TrackInterpolation&) = delete;

  ~TrackInterpolation();

  /// Enumeration for indexing the arrays of the CacheStruct
  enum {
    ExtOut = 0, ///< extrapolation outwards of ITS track
    ExtIn,      ///< extrapolation inwards of TRD/TOF track
    Int,        ///< interpolation (mean positions of both extrapolations)
    NIndices    ///< total number of indices (3)
  };

  /// Structure for caching positions, covariances and angles for extrapolations from ITS and TRD/TOF and for interpolation
  struct CacheStruct {
    std::array<float, NIndices> y{};
    std::array<float, NIndices> z{};
    std::array<float, NIndices> sy2{};
    std::array<float, NIndices> szy{};
    std::array<float, NIndices> sz2{};
    std::array<float, NIndices> snp{};
    float clY{0.f};
    float clZ{0.f};
    float clAngle{0.f};
    unsigned short clAvailable{0};
    unsigned char clSec{0};
    unsigned char clFlags{0};
  };

  /// Structure for on-the-fly re-calculated track parameters at the validation stage
  struct ValidationPoint {
    float xTrk{0.f};
    float yTrk{0.f};
    float zTrk{0.f};
    float xLab{0.f};
    float yLab{0.f};
    float sPath{0.f};
    float dy{0.f};
    float dz{0.f};
    float tglArr{0.f};
    float residHelixY{0.f};
    float residHelixZ{0.f};
    float diffYSmooth{0.f};
    float diffZSmooth{0.f};
    int8_t sec{0};
    bool flagRej{false};
    ClassDefNV(ValidationPoint, 1);
  };

  struct TrackValidationData {
    float qpt{0.f};
    float tgl{0.f};
    float xcLab{0.f};
    float ycLab{0.f};
    float r{0.f};
    float zOffs{0.f};
    uint8_t nRej = 0;
    std::vector<ValidationPoint> points;
    void clear()
    {
      points.clear();
      nRej = 0;
    }
    ClassDefNV(TrackValidationData, 1);
  };

  // -------------------------------------- processing functions --------------------------------------------------

  /// Initialize everything, set the requested track sources
  void init(o2::dataformats::GlobalTrackID::mask_t src, o2::dataformats::GlobalTrackID::mask_t srcMap);

  /// Check if input track passes configured cuts
  bool isInputTrackAccepted(const o2::dataformats::GlobalTrackID& gid, const o2::globaltracking::RecoContainer::GlobalIDSet& gidTable, const o2::dataformats::PrimaryVertex& pv) const;

  /// For given vertex track source which is not in mSourcesConfigured find the seeding source which is enabled
  o2::dataformats::GlobalTrackID::Source findValidSource(const o2::dataformats::GlobalTrackID::mask_t mask, const o2::dataformats::GlobalTrackID::Source src) const;

  /// Prepare input track sample (not relying on CreateTracksVariadic functionality)
  void prepareInputTrackSample(const o2::globaltracking::RecoContainer& inp);

  /// Given the defined downsampling factor tsalisThreshold check if track is selected
  bool isTrackSelected(const o2::track::TrackParCov& trk) const;

  /// Main processing function
  void process();

  /// Extrapolate ITS-only track through TPC and store residuals to TPC clusters along the way
  /// \param seed index
  void extrapolateTrack(int iSeed);

  /// Interpolate ITS-TRD-TOF track inside TPC and store residuals to TPC clusters along the way
  /// \param seed index
  void interpolateTrack(int iSeed);

  /// Reset cache and output vectors
  void reset();

  // refit ITS track taking PID (unless already refitted) from the seed and reassign to the seed
  bool refITSTrack(o2::dataformats::GlobalTrackID, int iSeed);
  // -------------------------------------- outlier rejection --------------------------------------------------

  /// Validates the given input track and its residuals
  /// \param trk The track parameters, e.g. q/pT, eta, ...
  /// \param params Structure with per pad information recalculated on the fly
  /// \return 0 if the track could be validated, otherwise returns rejection code
  int8_t validateTrack(const TrackData& trk, TrackValidationData& params, const std::vector<TPCClusterResiduals>& clsRes, bool interpol);

  /// Filter out individual outliers from all cluster residuals of given track
  /// \return true for tracks which pass the cuts on e.g. max. masked clusters and false for rejected tracks
  bool outlierFiltering(const TrackData& trk, TrackValidationData& params, const std::vector<TPCClusterResiduals>& clsRes);

  /// Is called from outlierFiltering() and does the actual calculations (moving average filter etc.)
  /// \return The RMS of the long range moving average
  float checkResiduals(const TrackData& trk, TrackValidationData& params, const std::vector<TPCClusterResiduals>& clsRes);

  /// Calculates the differences in Y and Z for a given set of clusters to a fitted helix.
  /// First a circular fit in the azimuthal plane is performed and subsequently a linear fit in the transversal plane
  bool compareToHelix(const TrackData& trk, TrackValidationData& params, const std::vector<TPCClusterResiduals>& clsRes);

  /// For a given set of points, calculate the differences from each point to the fitted lines from all other points in their neighbourhoods (+- nMAShort points)
  void diffToLocLine(TrackValidationData& params, int start, int np);

  /// For a given set of points, calculate their deviation from the moving average (build from the neighbourhood +- nMALong points)
  void diffToMA(const int np, const std::array<float, param::NPadRows>& y, std::array<float, param::NPadRows>& diffMA);

  // -------------------------------------- settings --------------------------------------------------
  void setNHBPerTF(int n) { mNHBPerTF = n; }

  void setTPCVDrift(const o2::tpc::VDriftCorrFact& v);

  /// Sets the flag if material correction should be applied when extrapolating the tracks
  void setMatCorr(MatCorrType matCorr) { mMatCorr = matCorr; }

  /// Sets the maximum number of tracks to be processed (successfully) per TF
  void setMaxTracksPerTF(int n) { mMaxTracksPerTF = n; }

  /// In addition to mMaxTracksPerTF up to the set number of additional tracks can be processed
  void setAddTracksForMapPerTF(int n) { mAddTracksForMapPerTF = n; }

  /// Enable full output
  void setDumpTrackPoints() { mDumpTrackPoints = true; }

  /// Allow setting the ITS cluster dictionary from outside
  void setITSClusterDictionary(const o2::itsmft::TopologyDictionary* dict) { mITSDict = dict; }

  /// Enable processing of seeds
  void setProcessSeeds() { mProcessSeeds = true; }

  /// Enable ITS-TPC only processing
  void setProcessITSTPConly() { mProcessITSTPConly = true; }

  /// Set the centre of mass energy required for pT downsampling Tsalis function
  void setSqrtS(float s) { mSqrtS = s; }

  void setExtDetResid(bool v) { mExtDetResid = v; }

  int processTRDLayer(const o2::trd::TrackTRD& trkTRD, int iLayer, o2::track::TrackParCov& trkWork, std::array<float, 2>* trkltTRDYZ = nullptr,
                      std::array<float, 3>* trkltTRDCov = nullptr, TrackData* trkData = nullptr,
                      o2::trd::Tracklet64* trk64 = nullptr, o2::trd::CalibratedTracklet* trkCalib = nullptr);

  // --------------------------------- output ---------------------------------------------
  std::vector<UnbinnedResid>& getClusterResiduals() { return mClRes; }
  std::vector<DetInfoResid>& getClusterResidualsDetInfo() { return mDetInfoRes; }
  std::vector<TrackDataCompact>& getTrackDataCompact() { return mTrackDataCompact; }
  std::vector<TrackDataExtended>& getTrackDataExtended() { return mTrackDataExtended; }
  std::vector<TrackData>& getReferenceTracks() { return mTrackData; }
  /// ITS-TPC-TRD track whose tracklets gave the TRD residuals of each stored track (not set if none), aligned with getReferenceTracks()
  const std::vector<o2::dataformats::GlobalTrackID>& getTRDGIDsSuccess() const { return mTRDGIDsSuccess; }

  void setLane(int lID, int nL)
  {
    mLaneID = lID;
    mNLanes = nL;
  }

  void finalize();

 private:
  static constexpr float sFloatEps{1.e-7f}; ///< float epsilon for robust linear fitting
  static constexpr int NSTACKS = 4;
  static constexpr std::array<int, NSTACKS + 1> STACKROWS{0, 63, 97, 127, 152};
  // parameters + settings
  const SpacePointsCalibConfParam* mParams = nullptr;
  std::shared_ptr<o2::gpu::GPUParam> mTPCParam = nullptr;
  int mLaneID = 0;
  int mNLanes = 1;
  int mNHBPerTF = 32;
  int mNTPCOccBinLength = 16;                                   ///< TPC occupancy bin length in TB
  float mNTPCOccBinLengthInv = 1.f / 16;                        ///< its inverse
  float mTPCTimeBinMUS{.2f};                                    ///< TPC time bin duration in us
  float mTPCVDriftRef = -1.;                                    ///< TPC nominal drift speed in cm/microseconds
  float mTPCDriftTimeOffsetRef = 0.;                            ///< TPC nominal (e.g. at the start of run) drift time bias in cm/mus
  float mSqrtS{13600.f};                                        ///< centre of mass energy set from LHC IF
  MatCorrType mMatCorr{MatCorrType::USEMatCorrNONE};            ///< if material correction should be done
  int mMaxTracksPerTF{-1};                                      ///< max number of tracks to be processed per TF (-1 means there is no limit)
  int mAddTracksForMapPerTF{0};                                 ///< in case residuals from different track types are used for vDrift calibration and map creation this defines the statistics for the latter
  bool mDumpTrackPoints{false};                                 ///< dump also track points in ITS, TRD and TOF
  bool mExtDetResid{true};                                      ///< produce unbinned residuals for external detectors
  bool mProcessSeeds{false};                                    ///< in case for global tracks also their shorter parts are processed separately
  bool mProcessITSTPConly{false};                               ///< flag, whether or not to extrapolate ITS-only through TPC
  o2::dataformats::GlobalTrackID::mask_t mSourcesConfigured;    ///< the track sources taken into account for extra-/interpolation
  o2::dataformats::GlobalTrackID::mask_t mSourcesConfiguredMap; ///< possible subset of mSourcesConfigured
  bool mSingleSourcesConfigured{true};                          ///< whether mSourcesConfigured == mSourcesConfiguredMap

  // input
  const o2::globaltracking::RecoContainer* mRecoCont = nullptr;             ///< input reco container
  std::vector<o2::dataformats::GlobalTrackID> mGIDs{};                      ///< GIDs of input tracks
  std::vector<o2::globaltracking::RecoContainer::GlobalIDSet> mGIDtables{}; ///< GIDs of contributors from single detectors for each seed
  std::vector<float> mTrackTimes{};                                         ///< time estimates for all input tracks in micro seconds
  std::vector<int> mTrackPVID{};                                            ///< track vertex index (if any)
  std::vector<o2::track::TrackParCov> mSeeds{};                             ///< seeding track parameters (ITS tracks)
  std::vector<int> mParentID{};                                             ///< entry of more global parent track for skimmed seeds (-1: no parent)
  std::map<int, int> mTrackTypes;                                           ///< mapping of track source to array index in mTrackIndices
  std::array<std::vector<uint32_t>, 4> mTrackIndices;                       ///< keep GIDs of input tracks separately for each track type
  gsl::span<const TPCClRefElem> mTPCTrackClusIdx;                           ///< input TPC cluster indices from span
  gsl::span<const unsigned char> mTPCShClassMap;                            ///< TPC cluster sharing map
  const ClusterNativeAccess* mTPCClusterIdxStruct = nullptr;                ///< struct holding the TPC cluster indices

  // ITS specific input only needed for debugging
  gsl::span<const int> mITSTrackClusIdx;                    ///< input ITS track cluster indices span
  ITSClusters mITSClustersArray;                            ///< ITS clusters created in run() from compact clusters, by composed ID
  std::vector<int> mITSRefitSeedID;                         ///< seed ID first using refitted ITS track
  const o2::itsmft::TopologyDictionary* mITSDict = nullptr; ///< cluster patterns dictionary

  // output
  std::vector<TrackData> mTrackData{};                 ///< this vector is used to store the track quality information on a per track basis
  std::vector<TrackDataCompact> mTrackDataCompact{};   ///< required to connect each residual to a global track
  std::vector<TrackDataExtended> mTrackDataExtended{}; ///< full tracking information for debugging
  std::vector<UnbinnedResid> mClRes{};                 ///< residuals for each available TPC cluster of all tracks
  std::vector<DetInfoResid> mDetInfoRes{};             ///< packed detector info associated with each residual
  std::unique_ptr<o2::utils::TreeStreamRedirector> mDBGOut;

  // cache
  std::array<CacheStruct, constants::MAXGLOBALPADROW> mCache{{}}; ///< caching positions, covariances and angles for track extrapolations and interpolation
  std::vector<o2::dataformats::GlobalTrackID> mGIDsSuccess;       ///< keep track of the GIDs which could be processed successfully
  std::vector<o2::dataformats::GlobalTrackID> mTRDGIDsSuccess;    ///< ITS-TPC-TRD track used for the TRD residuals of each stored track (not set if none)

  TrackValidationData mTrackValidation;

  // helpers
  o2::gpu::GPUTRDRecoParam mRecoParam;                ///< parameters required for TRD refit
  o2::trd::Geometry* mGeoTRD;                         ///< TRD geometry instance (needed for tilted pad correction)
  std::unique_ptr<TPCFastTransform> mFastTransform{}; ///< TPC cluster transformation
  float mBz;                                          ///< required for helix approximation
  bool mInitDone{false};                              ///< initialization done flag
  size_t mRejectedResiduals{};                        ///< number of rejected residuals
  size_t mNRejRefit = 0;
  size_t mNRejProp = 0;
  size_t mNRejLoop = 0;
  size_t mNPosOnlyTracks = 0;   ///< tracks kept with position-only clusters after a propagation failure (keepClustersOnPropFail)
  size_t mNPosOnlyClusters = 0; ///< position-only TPC clusters stored (keepClustersOnPropFail)
  size_t mNPosOnlyOutOfRange = 0; ///< TPC clusters whose residual or reference is outside the packing range (keepClustersOnPropFail: stored position-only)

  ClassDefNV(TrackInterpolation, 1);
};

} // namespace tpc

} // namespace o2

#endif

// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file AlignmentSpecImpl.h
/// \brief internal: the AlignmentSpec task, shared by the barrel (AlignmentSpec.cxx) and forward (AlignmentSpecFwd.cxx) parts

#ifndef O2_ALIGN_ALIGNMENTSPECIMPL_H
#define O2_ALIGN_ALIGNMENTSPECIMPL_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <chrono>
#include <optional>
#include <functional>
#include <memory>
#include <random>

#include <Eigen/Dense>
#include <GblTrajectory.h>
#include <GblData.h>
#include <GblPoint.h>
#include <GblMeasurement.h>

#include "Framework/DataProcessorSpec.h"
#include "Framework/Task.h"
#include "Framework/TimingInfo.h"
#include "DataFormatsGlobalTracking/RecoContainer.h"
#include "DataFormatsGlobalTracking/TrackCosmicsExtended.h"
#include "DetectorsCommonDataFormats/DetID.h"
#include "DetectorsBase/Propagator.h"
#include "DetectorsBase/GRPGeomHelper.h"
#include "DetectorsVertexing/PVertexer.h"
#include "ReconstructionDataFormats/PrimaryVertex.h"
#include "ReconstructionDataFormats/VtxTrackIndex.h"
#include "Steer/MCKinematicsReader.h"
#include "CommonUtils/TreeStreamRedirector.h"
#include "ReconstructionDataFormats/VtxTrackRef.h"
#include "GPUO2ExternalUser.h" // must precede the GPU headers
#include "TPCCalibration/VDriftHelper.h"
#include "TPCFastTransformPOD.h"
#include "GPUParam.h"
#include "O2Align/AlignmentSpec.h"
#include "O2Align/Params.h"
#include "O2Align/AlignmentTypes.h"
#include "O2Align/ProcessingStats.h"
#include "O2Align/Volume.h"
#include "O2Align/MisalignmentUtils.h"
#include "O2Align/AlignmentDbg.h"
#include "O2Align/DetectorITS.h"
#include "O2Align/DetectorPVT.h"
#include "O2Align/DetectorTPC.h"
#include "O2Align/DetectorTRD.h"
#include "O2Align/DetectorTOF.h"
#include "O2Align/DetectorMFT.h"
#include "DataFormatsMFT/TrackMFT.h"
#include "O2Align/FwdTrackFit.h"

namespace o2::align
{
using namespace o2::framework;
using DetID = o2::detectors::DetID;
using DataRequest = o2::globaltracking::DataRequest;
using PVertex = o2::dataformats::PrimaryVertex;
using V2TRef = o2::dataformats::VtxTrackRef;
using VTIndex = o2::dataformats::VtxTrackIndex;
using GTrackID = o2::dataformats::GlobalTrackID;
using GlobalIDSet = std::array<GTrackID, GTrackID::NSources>;
using TrackD = o2::track::TrackParCovD;
using ClusterD = o2::BaseCluster<double>;
using ClusterF = o2::BaseCluster<float>;

namespace detail
{
/// precision matrix of a 2D measurement in the tracking frame, accounting for the Y-Z correlation
/// (e.g. the pad tilt of the TRD). Returns false if the covariance is not positive definite.
bool getMeasurementPrecision(const o2::BaseCluster<float>& cluster, Eigen::Matrix2d& prec);
/// reorder the ALICE (Y,Z,Snp,Tgl,Q/Pt) transport jacobian to the GBL (Q/Pt,Snp,Tgl,Y,Z) convention, the same for the
/// forward (X,Y,Phi,Tanl,Q/Pt) one
gbl::Matrix5d toGBLOrder(const gbl::Matrix5d& jacALICE);
/// column iPar of the numerical jacobian d(propagated parameters)/d(initial parameters x0) by Ridder's method (Romberg tableau with
/// Richardson extrapolation, steps from Params::ridder*), propagate(p) replacing p by its propagated value. The error estimate goes
/// to the column of err. A template on the callable: no std::function in the per-step jacobian.
template <typename Propagate>
bool ridderColumn(const Params& params, const gbl::Vector5d& x0, int iPar, const Propagate& propagate, gbl::Matrix5d& jac, gbl::Matrix5d& err)
{
  const auto minStep = std::sqrt(std::numeric_limits<double>::epsilon());
  // step size
  double h = std::min(params.ridderMaxIniStep[iPar], std::max(minStep, std::abs(x0(iPar)) * params.ridderRelIniStep[iPar]) * std::pow(params.ridderShrinkFac, params.ridderMaxExtrap / 2));
  // Romberg tableau
  Eigen::MatrixXd cur(track::kNParams, params.ridderMaxExtrap);
  Eigen::MatrixXd pre(track::kNParams, params.ridderMaxExtrap);
  double normErr = std::numeric_limits<double>::max();
  gbl::Vector5d bestDeriv = gbl::Vector5d::Constant(std::numeric_limits<double>::max());
  for (int iExt{0}; iExt < params.ridderMaxExtrap; ++iExt) {
    gbl::Vector5d xPlus = x0, xMinus = x0;
    xPlus(iPar) += h;
    xMinus(iPar) -= h;
    if (!propagate(xPlus) || !propagate(xMinus)) {
      // a perturbed track may leave the propagation limits (maxSnp): at the 1st extrapolation the step is shrunk (down to minStep)
      // and retried; at a later one the best estimate so far is kept
      bool ok = false;
      if (iExt == 0) {
        for (int iShrink = 0; iShrink < 12 && !ok && h / params.ridderShrinkFac >= minStep; ++iShrink) {
          h /= params.ridderShrinkFac;
          xPlus = x0;
          xMinus = x0;
          xPlus(iPar) += h;
          xMinus(iPar) -= h;
          ok = propagate(xPlus) && propagate(xMinus);
        }
      }
      if (!ok) {
        if (iExt > 0) {
          break; // bestDeriv holds the estimate of the previous extrapolations
        }
        return false;
      }
    }
    cur.col(0) = (xPlus - xMinus) / (2.0 * h);
    if (!iExt) {
      bestDeriv = cur.col(0);
    }
    // shrink step in next iteration
    h /= params.ridderShrinkFac;
    // richardson extrapolation
    double fac = params.ridderShrinkFac * params.ridderShrinkFac;
    for (int k{1}; k <= iExt; ++k) {
      cur.col(k) = (fac * cur.col(k - 1) - pre.col(k - 1)) / (fac - 1.0);
      fac *= params.ridderShrinkFac * params.ridderShrinkFac;
      double e = std::max((cur.col(k) - cur.col(k - 1)).norm(), (cur.col(k) - pre.col(k - 1)).norm());
      if (e <= normErr) {
        normErr = e;
        bestDeriv = cur.col(k);
        if (normErr < params.ridderEps) {
          break;
        }
      }
    }
    if (normErr < params.ridderEps) {
      break;
    }
    // check stability
    if (iExt > 0) {
      double tableauErr = (cur.col(iExt) - pre.col(iExt - 1)).norm();
      if (tableauErr >= 2.0 * normErr) {
        break;
      }
    }
    std::swap(cur, pre);
  }
  if (bestDeriv.isApproxToConstant(std::numeric_limits<double>::max())) {
    return false;
  }
  jac.col(iPar) = bestDeriv;
  err.col(iPar) = gbl::Vector5d::Constant(normErr);
  return true;
}
} // namespace detail

/// the DCA of an MFT track to one candidate vertex (pass or fail), for the "mftdca" debug tree only, see writeMFTDcaDbg
struct MFTDcaCandidate {
  int ivref;
  float dca, dcaX, dcaY, chi2;
  bool pass;
};

class AlignmentSpec final : public Task
{
 public:
  /// statistics of the GBL trajectories construction and fit
  struct GBLStat {
    int failedProp{0};       // tracks lost on the propagation between the points
    int construct{0};        // trajectories which could not be constructed
    int fit{0};              // successfully fitted trajectories
    int fitFail{0};          // failed fits
    int chi2Rej{0};          // fits rejected by the chi2/ndf cut
    double chi2Sum{0};       // sum of the chi2 of the accepted fits
    double lostWeightSum{0}; // sum of the lost weights of the accepted fits
    int ndfSum{0};           // sum of the ndf of the accepted fits
    int lastMSLost{0};       // trajectories whose step to the last point could not be split: its material is not accounted
    void print(const std::string& prefix) const
    {
      LOGP(info, "\t{} GBL SUMMARY: fitted {}, constr.failed {}, fit failed {}, chi2Ndf rej {}, prop.failed {} GBL Chi2/Ndf = {:.3f}, LostWeight = {:.3f}, last-step MS lost {}",
           prefix, fit, construct, fitFail, chi2Rej, failedProp, ndfSum ? chi2Sum / ndfSum : -1., lostWeightSum, lastMSLost);
    }
  };

  ~AlignmentSpec() final = default;
  AlignmentSpec(const AlignmentSpec&) = delete;
  AlignmentSpec(AlignmentSpec&&) = delete;
  AlignmentSpec& operator=(const AlignmentSpec&) = delete;
  AlignmentSpec& operator=(AlignmentSpec&&) = delete;
  AlignmentSpec(std::shared_ptr<DataRequest> dr, std::shared_ptr<o2::base::GRPGeomRequest> gr, GTrackID::mask_t src, DetID::mask_t dmask, std::vector<DetID::mask_t> detCombinations, bool cosmicsExt, bool useMC, bool withITS3, o2::align::OutputEnum out)
    : mDataRequest(dr), mGGCCDBRequest(gr), mTracksSrcMask(src), mDetCombinations(std::move(detCombinations)), mObligatoryDets(dmask), mCosmicsExt(cosmicsExt), mUseMC(useMC), mIsITS3(withITS3), mOutOpt(out)
  {
    for (const auto& combination : mDetCombinations) { // the detectors present in every accepted combination
      mObligatoryDets &= combination;
    }
    if (dmask[DetID::ITS]) {
      mITS = std::make_unique<DetectorITS>(withITS3);
      mDetectors.push_back(mITS.get());
    }
    if (dmask[DetID::TPC]) {
      mTPC = std::make_unique<DetectorTPC>();
      mDetectors.push_back(mTPC.get());
    }
    if (dmask[DetID::TRD]) {
      mTRD = std::make_unique<DetectorTRD>();
      mDetectors.push_back(mTRD.get());
    }
    if (dmask[DetID::TOF]) {
      mTOF = std::make_unique<DetectorTOF>();
      mDetectors.push_back(mTOF.get());
    }
    if (dmask[DetID::MFT]) { // no barrel track contains it, its tracks are processed by processMFT
      if (cosmicsExt) {
        LOGP(fatal, "MFT is not supported for cosmics");
      }
      if (!mITS) {
        LOGP(fatal, "MFT requires ITS: the vertex constraining the MFT tracks is refitted with ITS");
      }
      mMFT = std::make_unique<DetectorMFT>();
      mDetectors.push_back(mMFT.get());
    }
    mPVT = std::make_unique<DetectorPVT>(); // virtual, always created: it has no data of its own
    mDetectors.push_back(mPVT.get());
  }

  void init(InitContext& ic) final;
  void run(ProcessingContext& pc) final;
  void endOfStream(EndOfStreamContext& ec) final;
  void finaliseCCDB(ConcreteDataMatcher& matcher, void* obj) final;
  void process();
  void processCosmicExt(); // cosmic TrackCosmicsExtended input

 private:
  void updateTimeDependentParams(ProcessingContext& pc);
  void buildHierarchy();

  // fill resTrack with the points of the cosmic and the KF fit of them, the reference state is at the highest point
  bool prepareCosmicTrack(const o2::dataformats::TrackCosmicsExtended& cosm, Track& resTrack);
  bool collectCosmicFrames(const o2::dataformats::TrackCosmicsExtended& cosm, const std::array<const TrackD*, 2>& refLeg, std::array<std::vector<FrameInfoExt>, 2>& frames, DetID::mask_t& contributed, std::string& why);
  bool getCosmicHitAvailability(const o2::dataformats::TrackCosmicsExtended& cosm, DetID::mask_t& available) const;
  bool canFormDetCombination(DetID::mask_t available) const;
  void fixImplicitITS();         // fix the DOFs of the ITS branch loaded only for the vertex of the MFT tracks
  bool withBarrelTracks() const; // false if every --detectors combination is the MFT
  bool fitCosmicLegs(Track& resTrack, const TrackD& refDown, int nTop, int nTot, std::string& why);
  void setCosmicTPCTransformation(const o2::dataformats::CosmicsTFInfo& tfInfo);

  // write mp2tree.txt/mp2con.txt/mp2param.txt. statWeighted is forwarded to
  // Volume::writeRigidBodyConstraints: false for the immediate, data-independent write done from
  // init() when stat-weighting was not requested (or could not be, for lack of usable statistics);
  // true for the deferred write done from endOfStream() once this lane's per-volume track counts are
  // accumulated, or for the standalone case once they are loaded back from Params::statInFile.
  void writeMilleSteerFiles(bool statWeighted);

  // load each volume's getDataCounter() from a ProcessingStats ROOT file written by a previous
  // ProcessData run (Params::statFile) -- see Params::statInFile. Returns
  // false (nothing is set) if the file or the object inside it can't be read.
  bool loadVolumeStatistics(const std::string& fname);

  // ProcessData: keep in the ProcessingStats the mean-vertex prior of the active calibration slot
  void recordMeanVertexPrior();
  // MilleRes: give the mean-vertex volume the priors of its slots recorded in Params::mvPriorStatFile
  // and report prior, fitted correction and absolute value of every slot
  void loadMeanVertexPriors(const std::map<uint32_t, double>& fitted);

  // calculate the transport jacobian for points FROM and TO numerically via ridder's method
  // this assumes the track is already at point FROM and will be extrapolated to TO's x (xTo)
  // method does not modify the original track
  // invertFirst: the track is inverted (TrackParCov::invert, the direction of the motion is reversed) before the propagation,
  // the jacobian then links the parameters in the original and in the inverted parametrisation
  bool getTransportJacobian(const TrackD& track, double xTo, double alphaTo, gbl::Matrix5d& jac, gbl::Matrix5d& err, bool invertFirst = false, int eLossSign = 0);

  // decide whether the step from the current state of `track` to `frame` should get an extra,
  // scatterer-only point inserted at its radius midpoint instead of lumping all crossed material
  // into a single thin scatterer at `frame` (see Params::splitMSThreshold/splitMSStepMinDX).
  // Runs only a cheap, jacobian-free trial propagation; on true, xMid/alphaMid locate the split
  // point in the track's current (pre-step) tracking frame, radius being frame-independent.
  // lastPoint: the step to the last point of the trajectory, which cannot carry a scatterer: split whenever it crosses material, the mid
  // point in the pre-step frame or, if not reachable there, in the frame of `frame`; msFull (if not null) gets the scattering angle of
  // the whole step whenever it is computed. eLossSign: as Propagator signCorr.
  bool needsSplitScatterer(const TrackD& track, const FrameInfoExt& frame, double& xMid, double& alphaMid, bool lastPoint = false, float* msFull = nullptr, int eLossSign = 0) const;

  // refit the primary vertex vtxOrig (reference ivref) with its contributors, each refitted with its
  // own ITS clusters independently of the tracks prepared for the alignment, the result is put to
  // vtxRefit. Only the tracks passing Params::minPtPV and Params::minITSClsPV are used.
  // Returns false if the vertex has too few usable contributors or the refit failed.
  bool refitPV(const PVertex& vtxOrig, int ivref, PVertex& vtxRefit);

  // fill the GBL points of the track frames from the ipStart slot outward
  // mvPriorCovScale > 0: impose on the vertex point, besides the refitted vertex, the mean vertex prior
  // with the luminous region covariance scaled by this factor (per-track PV constraint mode)
  // dbgPoints (if not null): the debug record of every GBL point, in the order of `points`
  bool fillGBLPoints(Track& resTrack, int ipStart, bool skipFirstMeas, std::vector<gbl::GblPoint>& points, std::vector<Volume*>& contributingVolumes, GBLStat& gblStat, double mvPriorCovScale = 0., std::vector<DbgPoint>* dbgPoints = nullptr);

  // fit the constructed trajectory and store it to gblTraj if the Mille data is requested
  // fitDone (if not null) is set if the fit itself succeeded, fitOut is then filled also for the tracks rejected by the chi2 cut
  bool fitGBLTrajectory(gbl::GblTrajectory& traj, float kfChi2Ndf, std::vector<gbl::GblTrajectory>& gblTraj, FitInfo& fitOut, GBLStat& gblStat, bool* fitDone = nullptr);
  // with field the GBL curvature parameter is q/p (toCurvQP); without field there is no curvature parameter
  bool useCurvQP() const { return !mFieldOFF; }
  // debug output of the randomly selected tracks (Params::debugTracksFraction)
  bool selectForDebug();
  // complete the debug points with the GBL fit results, the labels of the 1st point being firstLabel (1-based)
  void fillDbgFitResults(gbl::GblTrajectory& traj, unsigned int firstLabel, std::vector<gbl::GblPoint>& points, std::vector<DbgPoint>& dbgPoints, std::array<float, 5>& refCorr) const;
  void writeDbgTrack(const Track& resTrack, bool composed, bool accepted, const FitInfo& fit, std::vector<DbgPoint>&& dbgPoints, const std::array<float, 5>& refCorr);

  // build and fit the GBL trajectory of a single track, accounting its frames from the ipStart slot outward
  bool buildGBLTrack(Track& resTrack, int ipStart, std::vector<gbl::GblTrajectory>& gblTraj, double mvPriorCovScale = 0.);

  // d(local offsets at the vertex point) / d(vertex position) of the track, which is at the same
  // time the derivative of the local position of the mean vertex wrt its global position
  static Eigen::MatrixXd computeVertexTransformation(const Track& resTrack);
  static Eigen::MatrixXd makeZeroFieldInnerTransformation(const Eigen::MatrixXd& vtxTrans, int iTrk, int nTrk);

  // the last measurement added to vtxPoint moves with the mean vertex position and slope (for
  // whichever of the 5 DOFs are free)
  void addMeanVertexDerivatives(const Track& resTrack, gbl::GblPoint& vtxPoint, const Eigen::MatrixXd& trans);
  // impose the prior of the mean interaction point on the vertex point of one track of a collision
  void addMeanVertexPrior(const Track& resTrack, const Eigen::MatrixXd& trans, gbl::GblPoint& vtxPoint, double covScale = 1.);

  // build and fit a single composed GBL trajectory for the selected tracks of one collision,
  // with their common vertex position as parameters shared by all of them
  size_t buildGBLVertex(const std::vector<Track*>& contributors, std::vector<gbl::GblTrajectory>& gblTraj, double mvPriorCovScale = 1.);

  void collectVertexTracks(const V2TRef& trackRef, bool useVertexConstraint, std::unordered_map<GTrackID, bool>& ambigTable, std::vector<Track>& resTracks);
  void refitTracks(std::vector<Track>& resTracks, bool useVertexConstraint);
  bool isAcceptedDetCombination(DetID::mask_t contributing) const;
  bool constrainWithVertex(const PVertex& vtx, int ivref, std::vector<Track>& resTracks, std::vector<std::vector<Track*>>& commonVertexGroups);
  void splitCommonVertexTracks(const std::vector<Track*>& tracks, std::vector<std::vector<Track*>>& commonVertexGroups) const;
  void buildVertexTrajectories(std::vector<Track>& resTracks, bool hasPVConstraint, const std::vector<std::vector<Track*>>& commonVertexGroups, std::vector<gbl::GblTrajectory>& gblTraj);
  void writeMilleRecords(std::vector<gbl::GblTrajectory>& gblTraj);

  /// global (alignment + calibration) derivatives of one measured point, with their labels
  struct PointGlobals {
    std::vector<int> labels;
    Eigen::MatrixXd der;
  };

  // inject the misalignment of mMisalignment into the residual of a measured point: the linear part
  // through the derivatives of the point (globals), the exact ITS3 model, if requested, by its own
  // evaluators. The exact Legendre shift can push a measurement outside of the ITS3 acceptance:
  // false is to discard the track.
  bool applyMisalignment(Eigen::Vector2d& res, const FrameInfoExt& frame, const TrackD& wTrk, GTrackID itsGID, const PointGlobals& globals);
  bool applyExactMisalignment(Eigen::Vector2d& res, const FrameInfoExt& frame, const TrackD& wTrk, GTrackID itsGID, const Volume& halfBarrel, const SensorMisalignment& model);
  // fit result minus the reference run and the injected misalignment, label by label
  std::map<uint32_t, double> subtractInjected(const std::map<uint32_t, double>& fitted) const;
  // sensor-level closure summary of the subtracted result, logged and written to Params::closureOutJson
  void writeClosureReport(const std::map<uint32_t, double>& relative) const;

  // combine the fitted rigid-body corrections with the initial alignment and write them as AlignParam
  // vector, regularized if OutputOpt::Regularize is requested
  void writeAlignParams(const std::map<uint32_t, double>& labelToValue) const;

  // derCtx: the derivative context of the point, see makeDerivativeContext (barrel) / makeDerivativeContextFwd (MFT)
  PointGlobals buildPointGlobals(const FrameInfoExt& frame, const DerivativeContext& derCtx, std::vector<Volume*>& contributingVolumes);
  // the linear part of applyMisalignment and the "mis" debug record of the shift of the residual
  void applyLinearMisalignment(Eigen::Vector2d& res, const PointGlobals& globals) const;
  void writeMisalignmentDbg(const Eigen::Vector2d& res, const Eigen::Vector2d& resOrig, const FrameInfoExt& frame);

  // ---- MFT (forward tracks), AlignmentSpecFwd.cxx, see doc/MFT.md
  // process the MFT tracks of the TF, refitPVs[ivref] being the vertex refitted with ITS of the vertex reference ivref (if usable)
  void processMFT(const std::vector<std::optional<PVertex>>& refitPVs, std::vector<gbl::GblTrajectory>& gblTraj);
  // the selected MFT tracks of all vertex references, each once; candidates[i]: the usable refitted vertices track i is attached to
  void collectMFTTracks(const std::vector<std::optional<PVertex>>& refitPVs, std::vector<FwdTrack>& tracks, std::vector<std::vector<int>>& candidates);
  // KF refit: outward from the innermost cluster, then inward with the reset covariance, giving kfInnerPar
  void refitMFTTracks(std::vector<FwdTrack>& tracks);
  // attach every track to the candidate vertex with the smallest DCA chi2 among those passing the DCA cuts (contributor), else
  // vtxRef = -1 (not constrained; invalidated with PVContributorsOnly)
  void assignMFTTracksToVertices(const std::vector<std::optional<PVertex>>& refitPVs, std::vector<FwdTrack>& tracks, const std::vector<std::vector<int>>& candidates);
  // the "mftdca" debug tree: the DCA of one track to every candidate vertex it was tested against (pass or fail)
  void writeMFTDcaDbg(const FwdTrack& track, const std::vector<std::optional<PVertex>>& refitPVs, const std::vector<MFTDcaCandidate>& cands);
  // the GBL trajectories of the MFT tracks attached to one vertex (vtx: the refitted vertex, null if none), following useMultiTrackPVConstraintMFT
  void buildMFTVertexTrajectories(const PVertex* vtx, std::vector<FwdTrack*>& tracks, std::vector<gbl::GblTrajectory>& gblTraj);
  // forward counterparts of fillGBLPoints/buildGBLTrack/buildGBLVertex/getTransportJacobian. vtxCovScale: scale of the covariance of
  // the vertex measurement (the vertex point of a single track, the external measurement of a composed trajectory)
  bool fillGBLPointsFwd(FwdTrack& resTrack, int ipStart, bool skipFirstMeas, std::vector<gbl::GblPoint>& points, std::vector<Volume*>& contributingVolumes, GBLStat& gblStat, double vtxCovScale, std::vector<DbgPoint>* dbgPoints);
  bool buildGBLTrackFwd(FwdTrack& resTrack, int ipStart, double vtxCovScale, std::vector<gbl::GblTrajectory>& gblTraj);
  size_t buildGBLVertexFwd(const std::vector<FwdTrack*>& contributors, const PVertex& vtx, double vtxCovScale, std::vector<gbl::GblTrajectory>& gblTraj);
  bool getTransportJacobianFwd(const TrackParCovFwd& track, double zTo, gbl::Matrix5d& jac, gbl::Matrix5d& err) const;
  // the z of the equivalent thin scatterer (the X/X0-weighted mean z) of the step from the track to zTo and its scattering angle
  bool getScattererFwd(const TrackParCovFwd& track, double zTo, double& zScat, double& msAngle) const;
  void writeDbgTrackFwd(const FwdTrack& resTrack, bool composed, bool accepted, const FitInfo& fit, std::vector<DbgPoint>&& dbgPoints, const std::array<float, 5>& refCorr);
  void countMFTPoints(const FwdTrack& track);

  // steps of updateTimeDependentParams
  void initOnFirstTF();
  void initVertexer();
  void updateTPCCalibration(ProcessingContext& pc);

  long mTimeStamp{0}; // current TF time stamp in ms
  o2::framework::TimingInfo mTimeInfo;
  o2::align::OutputEnum mOutOpt;
  std::unique_ptr<o2::utils::TreeStreamRedirector> mDBGOut;
  std::mt19937 mDbgRng;                       // selection of the tracks for the debug output
  std::unique_ptr<Mille::MilleRecord> mMille; // Millepede binary, open for the whole run
  bool mIsITS3{true};
  o2::globaltracking::RecoContainer* mRecoData = nullptr;
  std::unique_ptr<steer::MCKinematicsReader> mcReader;
  o2::vertexing::PVertexer mVertexer; // used to refit the PV with the tracks refitted in the current alignment

  std::unique_ptr<DetectorPVT> mPVT; // virtual detector of the mean vertex, owner of its calibration state
  std::unique_ptr<DetectorITS> mITS;
  std::unique_ptr<DetectorTPC> mTPC;
  std::unique_ptr<DetectorTRD> mTRD;
  std::unique_ptr<DetectorTOF> mTOF;
  std::unique_ptr<DetectorMFT> mMFT; // forward: its tracks are processed by processMFT only
  std::vector<Detector*> mDetectors; // all created detectors, in the order of the detector index

  o2::gpu::aligned_unique_buffer_ptr<o2::gpu::TPCFastTransformPOD> mCosmicTPCMap; // ideal TPC transformation for cosmics
  std::unique_ptr<o2::gpu::GPUParam> mTPCParam;                                   // TPC cluster error parametrization, field-dependent
  o2::tpc::VDriftHelper mTPCVDriftHelper{};                                       // drift calibration accounted by the correction maps
  std::shared_ptr<DataRequest> mDataRequest;
  std::shared_ptr<o2::base::GRPGeomRequest> mGGCCDBRequest;
  std::unique_ptr<Volume> mHierarchy;   // single tree-hierarchy of all detectors, rooted in a virtual volume
  Volume::SensorMapping mChip2Hiearchy; // global label mapping to leaves in the tree
  ProcessingStats mProcessingStats;
  GBLStat mGBLStatSingle{};    // GBL construction and fit statistics for single tracks
  GBLStat mGBLStatVertex{};    // GBL construction and fit statistics for the vertex trajectories
  GBLStat mGBLStatMFTSingle{}; // same for the MFT tracks
  GBLStat mGBLStatMFTVertex{};
  bool mFieldOFF{false}; // set per TF
  bool mUseMC{false};
  bool mUsePVConstraint{false}; // use PV as additional constraint in a given track refit  //RSTODO: this should be a per-track decision, not global, should not be datamember
  GTrackID::mask_t mTracksSrcMask;
  std::vector<DetID::mask_t> mDetCombinations; // accepted sets of the detectors contributing to a track (empty: any)
  DetID::mask_t mObligatoryDets;               // detectors entering all mDetCombinations: a track is lost if any of them fails (all detectors if no combinations)
  bool mCosmicsExt{false};                     // read TrackCosmicsExtended instead of the collision data
  std::vector<int> mTrackSources;
  int mNThreads{1};
  const Params* mParams{nullptr};
  int mLane = 0;
  int mNLanes = 1;
  std::string mMilleOutName{};
  std::optional<MisalignmentConfig> mMisalignment; // injected misalignment, if AlignParams.misAlgJson is given
};

} // namespace o2::align

#endif

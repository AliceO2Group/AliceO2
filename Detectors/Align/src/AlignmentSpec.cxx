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

#include <cmath>
#include <chrono>
#include <format>
#include <set>
#include <fstream>
#include <optional>
#include <random>
#include <functional>
#include <memory>
// #undef WITH_OPENMP // for testing without OpenMP
#ifdef WITH_OPENMP
#include <omp.h>
#endif

#include <Eigen/Dense>
#include <GblTrajectory.h>
#include <GblData.h>
#include <GblPoint.h>
#include <GblMeasurement.h>
#include <Mille/MilleFactory.h>
#include <nlohmann/json.hpp>
#include <TFile.h>

#include "Headers/DataHeader.h"
#include "Framework/CCDBParamSpec.h"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/DataProcessorSpec.h"
#include "Framework/Task.h"
#include "Framework/TimingInfo.h"
#include "Framework/DeviceSpec.h"
#include "ITSBase/GeometryTGeo.h"
#include "DataFormatsGlobalTracking/RecoContainer.h"
#include "DataFormatsGlobalTracking/TrackCosmicsExtended.h"
#include "CommonDataFormat/TFIDInfo.h"
#include "DetectorsCommonDataFormats/DetID.h"
#include "DetectorsBase/Propagator.h"
#include "DetectorsBase/GRPGeomHelper.h"
#include "DetectorsBase/GeometryManager.h"
#include "DataFormatsCalibration/MeanVertexObject.h"
#include "DetectorsVertexing/PVertexer.h"
#include "ReconstructionDataFormats/PrimaryVertex.h"
#include "CommonConstants/MathConstants.h"
#include "ReconstructionDataFormats/VtxTrackIndex.h"
#include "Steer/MCKinematicsReader.h"
#include "CommonUtils/TreeStreamRedirector.h"
#include "CommonUtils/StringUtils.h"
#include "ReconstructionDataFormats/VtxTrackRef.h"
#ifdef ENABLE_UPGRADES
#include "ITS3Reconstruction/TopologyDictionary.h"
#endif
#include "DataFormatsITSMFT/TopologyDictionary.h"
#include "MathUtils/Utils.h"
#include "ITStracking/IOUtils.h"
#include "ITSMFTTracking/MathUtils.h"
#ifdef ENABLE_UPGRADES
#include "ITS3Reconstruction/IOUtils.h"
#endif
#include "ITSMFTReconstruction/ChipMappingITS.h"
#include "TPCCalibration/VDriftHelper.h"
#include "TPCFastTransformPOD.h"
#include "TPCReconstruction/TPCFastTransformHelperO2.h"
#include "GPUO2ExternalUser.h"
#include "GPUParam.h"
#include "O2Align/TrackFit.h"
#include "O2Align/AlignmentSpec.h"
#include "O2Align/Params.h"
#include "O2Align/AlignmentTypes.h"
#include "O2Align/ProcessingStats.h"
#include "O2Align/Volume.h"
#include "O2Align/WeakModes.h"
#include "O2Align/MisalignmentUtils.h"
#include "O2Align/AlignmentDbg.h"
#include "O2Align/SensorITS.h"
#include "O2Align/DetectorITS.h"
#include "O2Align/DetectorPVT.h"
#include "O2Align/DetectorTPC.h"
#include "O2Align/DetectorTRD.h"
#include "O2Align/DetectorTOF.h"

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

namespace
{
DerivativeContext makeDerivativeContext(const FrameInfoExt& frame, const TrackD& trk)
{
  const auto slopes = TrackSlopes::computeTrackSlopes(trk.getSnp(), trk.getTgl());
#ifdef ENABLE_UPGRADES
  const bool isITS3 = o2::its3::constants::detID::isDetITS3(frame.cluster.getSensorID());
#endif
  return {.detID = static_cast<int>(frame.label.det()),
          .volID = static_cast<int>(frame.label.id()),
#ifdef ENABLE_UPGRADES
          .sensorID = isITS3 ? o2::its3::constants::detID::getSensorID(frame.cluster.getSensorID()) : -1,
          .layerID = isITS3 ? o2::its3::constants::detID::getDetID2Layer(frame.cluster.getSensorID()) : -1,
#endif
          .measX = frame.x,
          .measAlpha = frame.alpha,
          .measZ = frame.cluster.getZ(),
          .trkY = trk.getY(),
          .trkZ = trk.getZ(),
          .snp = trk.getSnp(),
          .tgl = trk.getTgl(),
          .dydx = slopes.dydx,
          .dzdx = slopes.dzdx};
}

Matrix26 getRigidBodyBaseDerivatives(const DerivativeContext& ctx)
{
  static const RigidBodyDOFSet sRigidBodyBasis;
  Eigen::MatrixXd dyn(2, sRigidBodyBasis.nDOFs());
  sRigidBodyBasis.fillDerivatives(ctx, dyn);
  return dyn;
}

/// d(prediction)/d(rigid-body DOFs of the measurement leaf, in its local frame), thesis A.57-A.58:
/// the base derivative (A.57) is evaluated in the tracking frame wrt rotations about the point
/// (x,0,0) of the measurement plane, then transformed to the local frame of the leaf with the
/// jacobian J_L2T for that pivot.
Matrix26 getLeafRigidBodyDerivatives(const Volume& leaf, const FrameInfoExt& frame, const DerivativeContext& ctx)
{
  // the tracking frame of an ITS3 tile depends on the point, the other sensors have a fixed one
  TGeoHMatrix t2lPoint;
  const TGeoHMatrix* t2l = &leaf.getT2L();
  if (!leaf.hasFixedTrackingFrame()) {
    t2lPoint = leaf.computeT2L(frame.alpha);
    t2l = &t2lPoint;
  }
  const double posTrk[3] = {frame.x, 0., 0.};
  double posLoc[3];
  t2l->LocalToMaster(posTrk, posLoc);
  Matrix66 jacL2T;
  Volume::computeJacobianL2T(*t2l, posLoc, jacL2T);
  return getRigidBodyBaseDerivatives(ctx) * jacL2T;
}

void countDetectorPoints(ProcessingStats& stats, const Track& track)
{
  for (const auto& frame : track.info) {
    if (!frame.isValid() || frame.isVertex()) {
      continue;
    }
    switch (frame.detIdx) {
      case Detector::DetITS:
        if (frame.lr >= 0) {
          ++stats.nITSLrPoints[frame.lr];
          if (frame.isITSOverlap()) {
            ++stats.nITSLrPointsOvl[frame.lr];
          }
        }
        break;
      case Detector::DetTPC:
        ++stats.nTPCPoints;
        break;
      case Detector::DetTRD:
        if (frame.lr >= 0) {
          ++stats.nTRDLrPoints[frame.lr];
        }
        break;
      case Detector::DetTOF:
        ++stats.nTOFPoints;
        break;
      default:
        break;
    }
  }
}

/// precision matrix of a 2D measurement in the tracking frame, accounting for the Y-Z correlation
/// (e.g. the pad tilt of the TRD). Returns false if the covariance is not positive definite.
bool getMeasurementPrecision(const o2::BaseCluster<float>& cluster, Eigen::Matrix2d& prec)
{
  Eigen::Matrix2d cov;
  cov << cluster.getSigmaY2(), cluster.getSigmaYZ(), cluster.getSigmaYZ(), cluster.getSigmaZ2();
  if (cov(0, 0) <= 0. || cov.determinant() <= 0.) {
    return false;
  }
  prec = cov.inverse();
  return true;
}

/// two frames at the same position (same alpha and X, e.g. with the ideal TPC map the clusters of one pad row on both sides of
/// the central electrode, in the mirror sectors s and s+18): the 2nd is a further measurement on the GBL point of the 1st
bool isSamePosition(double x1, double alpha1, double x2, double alpha2)
{
  constexpr double SamePointDX = 1e-5;
  constexpr double SamePointDAlpha = 1e-6;
  return std::abs(x1 - x2) < SamePointDX && std::abs(std::remainder(alpha1 - alpha2, o2::constants::math::TwoPI)) < SamePointDAlpha;
}

/// precision of the multiple-scattering kinks of the GBL local slopes, which are the ALICE (snp, tgl):
/// a scattering angle theta0 in each of the two orthogonal directions transverse to the track gives
/// var(snp) = theta0^2 (1-snp^2)(1+tgl^2) and var(tgl) = theta0^2 (1+tgl^2)^2, as in the material
/// correction of the KF (TrackParCov::correctForMaterial)
Eigen::Vector2d getScatteringPrecision(const TrackD& trk, double theta0)
{
  const double theta2 = theta0 * theta0, snp = trk.getSnp(), tgl2 = trk.getTgl() * trk.getTgl();
  return {1. / (theta2 * (1. - snp * snp) * (1. + tgl2)), 1. / (theta2 * (1. + tgl2) * (1. + tgl2))};
}

/// multiple scattering angle of a step with the thickness x2x0, the logarithmic term with logX2X0 (see Params::msLogX2X0, msLogWholePath)
float getMSAngle(const TrackD& trk, double x2x0, double logX2X0)
{
  const double mass = trk.getPID().getMass();
  const double p = trk.getP();
  if (logX2X0 == 0. || x2x0 <= 0.) {
    return its::math_utils::MSangle(mass, p, x2x0);
  }
  const double logTerm = logX2X0 > 0. ? 1. + 0.038 * std::log(std::max(logX2X0, 1e-6)) : 1.;
  return static_cast<float>(0.0136 * std::sqrt(x2x0) * logTerm * std::hypot(mass, p) / (p * p));
}

/// reorder the ALICE (Y,Z,Snp,Tgl,Q/Pt) transport jacobian to the GBL (Q/Pt,Snp,Tgl,Y,Z) convention (with field toCurvQP then changes Q/Pt to Q/P)
gbl::Matrix5d toGBLOrder(const gbl::Matrix5d& jacALICE)
{
  constexpr int perm[5] = {4, 2, 3, 0, 1};
  gbl::Matrix5d jacGBL;
  for (int i = 0; i < 5; i++) {
    for (int j = 0; j < 5; j++) {
      jacGBL(i, j) = jacALICE(perm[i], perm[j]);
    }
  }
  return jacGBL;
}

/// d(q/p)/d(q/pt) and d(q/p)/d(tgl) at the state (q2pt, tgl), q/p = q/pt / sqrt(1 + tgl^2)
std::pair<double, double> getQPDerivatives(double q2pt, double tgl)
{
  const double s = 1. + tgl * tgl;
  const double a = 1. / std::sqrt(s);
  return {a, -q2pt * tgl * a / s};
}

/// GBL jacobian (GBL order) with q/p instead of q/pt as the curvature parameter: D(to) J D(from)^-1,
/// D = d(q/p, snp, tgl, Y, Z) / d(q/pt, snp, tgl, Y, Z) evaluated at the reference states at both ends of the step
gbl::Matrix5d toCurvQP(const gbl::Matrix5d& jacGBL, const TrackD& from, const TrackD& to)
{
  gbl::Matrix5d dTo = gbl::Matrix5d::Identity();
  gbl::Matrix5d dFromInv = gbl::Matrix5d::Identity();
  const auto [aTo, bTo] = getQPDerivatives(to.getQ2Pt(), to.getTgl());
  dTo(0, 0) = aTo;
  dTo(0, 2) = bTo;
  const auto [aFrom, bFrom] = getQPDerivatives(from.getQ2Pt(), from.getTgl());
  dFromInv(0, 0) = 1. / aFrom;
  dFromInv(0, 2) = -bFrom / aFrom;
  return dTo * jacGBL * dFromInv;
}

/// the fitted correction of q/pt from those of the GBL curvature parameter q/p and of tgl, at the reference state (q2pt, tgl)
double toQ2PtCorrection(double dqp, double dtgl, double q2pt, double tgl)
{
  const auto [a, b] = getQPDerivatives(q2pt, tgl);
  return (dqp - b * dtgl) / a;
}
} // namespace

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
    int nPathX2X0{0};        // Params::msLogWholePath: trajectories filled with it and the sum of their x/X0
    double pathX2X0Sum{0};
    int pathX2X0Failed{0}; // Params::msLogWholePath: trajectories whose path propagation failed, filled with msLogX2X0
    void print(const std::string& prefix) const
    {
      LOGP(info, "\t{} GBL SUMMARY: fitted {}, constr.failed {}, fit failed {}, chi2Ndf rej {}, prop.failed {} GBL Chi2/Ndf = {:.3f}, LostWeight = {:.3f}, last-step MS lost {}",
           prefix, fit, construct, fitFail, chi2Rej, failedProp, ndfSum ? chi2Sum / ndfSum : -1., lostWeightSum, lastMSLost);
      if (nPathX2X0 || pathX2X0Failed) {
        LOGP(info, "\t{} scattering with the logarithmic term of the whole path: mean x/X0 {:.4f} ({} trajectories), path propagation failed {}",
             prefix, nPathX2X0 ? pathX2X0Sum / nPathX2X0 : 0., nPathX2X0, pathX2X0Failed);
      }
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
  // x/X0 crossed by the track from the ipStart slot (its state must be the one at this slot) to its last valid point (Params::msLogWholePath),
  // -1 if the propagation fails
  double getPathX2X0(const Track& resTrack, int ipStart, int eLossSign) const;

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

  PointGlobals buildPointGlobals(const FrameInfoExt& frame, const TrackD& wTrk, std::vector<Volume*>& contributingVolumes);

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
  std::vector<Detector*> mDetectors; // all created detectors, in the order of the detector index

  o2::gpu::aligned_unique_buffer_ptr<o2::gpu::TPCFastTransformPOD> mCosmicTPCMap; // ideal TPC transformation for cosmics
  std::unique_ptr<o2::gpu::GPUParam> mTPCParam;                                   // TPC cluster error parametrization, field-dependent
  o2::tpc::VDriftHelper mTPCVDriftHelper{};                                       // drift calibration accounted by the correction maps
  std::shared_ptr<DataRequest> mDataRequest;
  std::shared_ptr<o2::base::GRPGeomRequest> mGGCCDBRequest;
  std::unique_ptr<Volume> mHierarchy;   // single tree-hierarchy of all detectors, rooted in a virtual volume
  Volume::SensorMapping mChip2Hiearchy; // global label mapping to leaves in the tree
  ProcessingStats mProcessingStats;
  GBLStat mGBLStatSingle{}; // GBL construction and fit statistics for single tracks
  GBLStat mGBLStatVertex{}; // GBL construction and fit statistics for the vertex trajectories
  double mMSLogX2X0{0.};    // x/X0 in the logarithmic term of the scattering angle of the trajectory being filled (getMSAngle)
  bool mFieldOFF{false};    // set per TF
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

void AlignmentSpec::init(InitContext& ic)
{
  mLane = ic.services().get<const o2::framework::DeviceSpec>().inputTimesliceId;
  mNLanes = ic.services().get<const o2::framework::DeviceSpec>().maxInputTimeslices;
  o2::base::GRPGeomHelper::instance().setRequest(mGGCCDBRequest);
#ifdef WITH_OPENMP
  mNThreads = std::max(1, ic.options().get<int>("nthreads"));
#else
  mNThreads = 1;
  LOGP(warn, "OpenMP is not enabled, the number of threads is forced to 1");
#endif
  if (mOutOpt) {
    LOG(info) << mOutOpt.pstring();
  }
  // the debug trees are created only if there is something to write into them: the tracks selected by
  // debugTracksFraction (gbltrack) or the injected misalignment (mis), see doc/DebugInfo.md
  mParams = &Params::Instance(); // also needed by endOfStream of a lane which gets no TF at all
  const auto& par = *mParams;
  const bool wantDebugOut = par.debugTracksFraction > 0.f || (mOutOpt[o2::align::OutputOpt::MisRes] && !par.misAlgJson.empty());
  if (!mOutOpt[o2::align::OutputOpt::MilleRes] && wantDebugOut) {
    const auto dbgOutName = mNLanes > 1 ? fmt::format("debug_alg_{}.root", mLane) : std::string("debug_alg.root");
    mDBGOut = std::make_unique<o2::utils::TreeStreamRedirector>(dbgOutName.c_str(), "recreate");
    mDbgRng.seed(12345 + mLane);
  }
  if (mUseMC) {
    mcReader = std::make_unique<steer::MCKinematicsReader>("collisioncontext.root");
  }
  for (int src = GTrackID::NSources; src--;) { // do this in reverse order to have the most global tracks 1st
    if (mTracksSrcMask[src]) {
      mTrackSources.push_back(src);
    }
  }
}

void AlignmentSpec::run(ProcessingContext& pc)
{
  if (mOutOpt[o2::align::OutputOpt::ProcessData]) { // produce mille data for pede input
    o2::globaltracking::RecoContainer recoData;
    mRecoData = &recoData;
    mRecoData->collectData(pc, *mDataRequest); // call this before updateTimeDependentParams() as some calib CCDB objects are fetched there
    updateTimeDependentParams(pc);
    if (mCosmicsExt) {
      processCosmicExt();
    } else {
      process();
    }
    mRecoData = nullptr;
  } else {
    updateTimeDependentParams(pc); // still needed: triggers buildHierarchy() on the first call, sets mFieldOFF/detector timestamps
  }
}

void AlignmentSpec::processCosmicExt()
{
  ++mProcessingStats.nTF;
  const auto cosmTracks = mRecoData->getCosmicExtTracks();
  LOGP(info, "Received {} cosmic tracks", cosmTracks.size());
  if (mTPC) {
    setCosmicTPCTransformation(mRecoData->getCosmicExtTFInfo());
  }
  std::vector<gbl::GblTrajectory> gblTraj;
  Track resTrack;
  for (const auto& cosm : cosmTracks) {
    ++mProcessingStats.nTrc;
    if (!prepareCosmicTrack(cosm, resTrack)) {
      continue;
    }
    if (buildGBLTrack(resTrack, 0, gblTraj)) { // no vertex: the reference is the highest point of the track
      ++mProcessingStats.nTrcNoPVAcc;
    }
  }
  LOGP(info, "Processing stats: {}", mProcessingStats.asString());
  mGBLStatSingle.print("Single-track");
  writeMilleRecords(gblTraj);
}

// Y of the point in the lab frame
static float yLab(const FrameInfoExt& frame)
{
  return frame.x * std::sin(frame.alpha) + frame.cluster.getY() * std::cos(frame.alpha);
}

// Raw hit counts bound the measurements a detector can provide, before decoding or propagation.
// Both legs must have at least one hit from the enabled detectors.
bool AlignmentSpec::getCosmicHitAvailability(const o2::dataformats::TrackCosmicsExtended& cosm, DetID::mask_t& available) const
{
  available.reset();
  const auto enough = [](size_t n, const Detector* det) {
    return n >= static_cast<size_t>(std::max(1, det->getMinCosmicMeasurements()));
  };
  if (mITS && enough(cosm.clITS.size(), mITS.get())) {
    available.set(DetID::ITS);
  }
  if (mTPC && enough(cosm.clTPCBottom.size() + cosm.clTPCTop.size(), mTPC.get())) {
    available.set(DetID::TPC);
  }
  if (mTRD && enough(cosm.trdTracklets.size(), mTRD.get())) {
    available.set(DetID::TRD);
  }
  if (mTOF && enough(cosm.clTOF.size(), mTOF.get())) {
    available.set(DetID::TOF);
  }
  unsigned legs = 0;
  const auto addLegs = [&](const auto& hits) {
    for (const auto& hit : hits) {
      if (hit.leg < 2) {
        legs |= 1u << hit.leg;
      }
    }
  };
  if (mITS) {
    addLegs(cosm.clITS);
  }
  if (mTRD) {
    addLegs(cosm.trdTracklets);
  }
  if (mTOF) {
    addLegs(cosm.clTOF);
  }
  if (mTPC) {
    if (!cosm.clTPCBottom.empty()) {
      legs |= 1u;
    }
    if (!cosm.clTPCTop.empty()) {
      legs |= 2u;
    }
  }
  return legs == 3 && canFormDetCombination(available);
}

// An upper bound can include detectors that will later be dropped, so test for an allowed subset.
// The final contribution still has to pass isAcceptedDetCombination's exact-mask check.
bool AlignmentSpec::canFormDetCombination(DetID::mask_t available) const
{
  return mDetCombinations.empty() || std::any_of(mDetCombinations.begin(), mDetCombinations.end(), [&](auto required) {
           return (available & required) == required;
         });
}

// Collect both legs with track-dependent quantities evaluated from their references. Drop only the points
// appended by an optional detector that falls below its minimum, and stop once no allowed combination is possible.
bool AlignmentSpec::collectCosmicFrames(const o2::dataformats::TrackCosmicsExtended& cosm, const std::array<const TrackD*, 2>& refLeg, std::array<std::vector<FrameInfoExt>, 2>& frames, DetID::mask_t& contributed, std::string& why)
{
  frames[0].clear();
  frames[1].clear();
  contributed.reset();
  DetID::mask_t remaining;
  if (!getCosmicHitAvailability(cosm, remaining)) {
    why = "raw hits cannot provide both legs and an accepted detector combination";
    return false;
  }
  for (auto* det : mDetectors) {
    if (det->getO2DetID() >= 0) {
      det->prepareCosmic(cosm);
    }
  }
  for (auto* det : mDetectors) {
    const int detID = det->getO2DetID();
    if (detID < 0) {
      continue;
    }
    const std::array<size_t, 2> sizes{frames[0].size(), frames[1].size()};
    int nMeas = 0;
    for (int leg = 0; leg < 2; ++leg) {
      nMeas += det->prepareCosmicLeg(cosm, leg, *refLeg[leg], frames[leg]);
    }
    if (nMeas > 0 && nMeas < det->getMinCosmicMeasurements()) {
      if (mObligatoryDets[detID]) {
        why = fmt::format("obligatory {} has {} < {} measurements", det->getDetName(), nMeas, det->getMinCosmicMeasurements());
        return false;
      }
      frames[0].resize(sizes[0]);
      frames[1].resize(sizes[1]);
    } else if (nMeas > 0) {
      contributed.set(detID);
    }
    remaining.reset(detID);
    if (!canFormDetCombination(contributed | remaining)) {
      why = "remaining detectors cannot provide an accepted combination";
      return false;
    }
  }
  return true;
}

// KF fit of the ordered points of the cosmic (top leg first, then the bottom one starting at resTrack.invertAt = nTop), the result
// is the state at info[0]. refDown is the reference in the downward parametrisation, used as the seed.
bool AlignmentSpec::fitCosmicLegs(Track& resTrack, const TrackD& refDown, int nTop, int nTot, std::string& why)
{
  // the bottom leg: outward in the downward parametrisation, then back inward, to its innermost point. The energy loss follows the time
  // order of the muon (it comes from the top): lost along the bottom leg outward, regained going back inward and along the top leg
  // upward (eLossSign of fitTrack; the Propagator's default takes the sign from the direction of x)
  resTrack.track = refDown;
  resTrack.inputPar = refDown;
  if (!resTrack.fitTrack(nTop, nTot - 1, false, true, -1) || !resTrack.fitTrack(nTot - 1, nTop, false, true, +1)) {
    why = "KF fit of the bottom leg failed";
    return false;
  }
  // the top leg: upward, i.e. outward, to the highest point
  resTrack.track.invert();
  if (!resTrack.fitTrack(nTop - 1, 0, false, false, +1)) {
    why = "KF fit of the top leg failed";
    return false;
  }
  resTrack.kfInnerPar = resTrack.track;
  return true;
}

// Let the detectors provide the points of the 2 legs of the cosmic and fit them with KF, as MatchCosmics::refitWinners does: a track
// parametrisation cannot describe the motion in the direction opposite to that of the X axis of the tracking frame, which is the case
// for the points of the top leg if the muon moves downward and vice versa. The reference track (upward, close to the beam line) is
// fitted through the bottom leg inverted (downward, outward through its points and back inward), then it is inverted again and the fit
// is continued upward through the points of the top leg. The result is the state at the highest point of the top leg (info[0]) of
// the upward parametrisation; the points are ordered in Y of the lab frame, top leg first, Track::invertAt is the 1st point of the
// bottom leg. A detector contributes if it gets enough measurements from both legs together; if it is obligatory and has fewer,
// the cosmic is lost, otherwise the detector is dropped. Single-leg cosmics are lost.
bool AlignmentSpec::prepareCosmicTrack(const o2::dataformats::TrackCosmicsExtended& cosm, Track& resTrack)
{
  resTrack = Track{};
  auto reject = [this](const char* why) {
    if (mParams->verbose > 0) {
      LOGP(info, "Cosmic rejected: {}", why);
    }
    return false;
  };
  if (cosm.duplicateOf >= 0) {
    return reject("duplicate");
  }
  // the refit at the TOF time, if any, otherwise the matcher's track, both are upward
  const auto& srcTrack = cosm.chi2MatchPolished >= 0.f ? cosm.polished : static_cast<const o2::track::TrackParCov&>(cosm.cosmic);
  TrackD refUp = convertTrack<double>(srcTrack);
  refUp.setPID(o2::track::PID::Muon, true);
  if (mFieldOFF && mParams->meanPtB0Cosm > 0.) {
    refUp.setQ2Pt(1. / mParams->meanPtB0Cosm);
  }
  TrackD refDown = refUp;
  refDown.invert();
  const std::array<const TrackD*, 2> refLeg{&refDown, &refUp}; // bottom, top leg: the references in the direction of the legs' points

  std::array<std::vector<FrameInfoExt>, 2> frames;
  DetID::mask_t contributed;
  std::string why;
  if (!collectCosmicFrames(cosm, refLeg, frames, contributed, why)) {
    return reject(why.c_str());
  }
  if (frames[0].empty() || frames[1].empty()) {
    return reject(fmt::format("single leg: {} bottom, {} top points", frames[0].size(), frames[1].size()).c_str());
  }
  if (!isAcceptedDetCombination(contributed)) {
    return reject(fmt::format("detector combination {} ({} combinations)", contributed.to_string(), mDetCombinations.size()).c_str());
  }
  for (auto& legFrames : frames) { // along the Y of the lab frame, downward
    std::stable_sort(legFrames.begin(), legFrames.end(), [](const auto& a, const auto& b) { return yLab(a) > yLab(b); });
  }
  const int nTop = static_cast<int>(frames[1].size()), nTot = nTop + static_cast<int>(frames[0].size());
  resTrack.info = std::move(frames[1]);
  resTrack.info.insert(resTrack.info.end(), frames[0].begin(), frames[0].end());
  resTrack.invertAt = nTop;
  resTrack.kfFit.chi2 = 0.f;
  if (!fitCosmicLegs(resTrack, refDown, nTop, nTot, why)) {
    return reject(why.c_str());
  }
  return true;
}

// The TPC clusters of cosmics are transformed with the ideal map and the drift parameters of the TPC transformation used in the reconstruction
void AlignmentSpec::setCosmicTPCTransformation(const o2::dataformats::CosmicsTFInfo& tfInfo)
{
  if (!mCosmicTPCMap) {
    std::unique_ptr<o2::gpu::TPCFastTransform> ideal(o2::tpc::TPCFastTransformHelperO2::instance()->create(0));
    o2::gpu::TPCFastTransformPOD::create(mCosmicTPCMap, *ideal);
    mTPC->setCorrMaps(mCosmicTPCMap.get());
  }
  mCosmicTPCMap->setVDrift(tfInfo.vDrift);
  mCosmicTPCMap->setT0(tfInfo.t0);
}

void AlignmentSpec::process() // collisions
{
  ++mProcessingStats.nTF;
  for (auto* det : mDetectors) {
    det->prepareData(mRecoData);
  }
  LOGP(info, "Starting fits with {} threads", mNThreads);
  std::vector<gbl::GblTrajectory> gblTraj;
  std::vector<Track> resTracks;
  const auto primVertices = mRecoData->getPrimaryVertices();
  const auto primVer2TRefs = mRecoData->getPrimaryVertexMatchedTrackRefs();
  std::unordered_map<GTrackID, bool> ambigTable;
  const int nvRefs = primVer2TRefs.size();
  mProcessingStats.nPV += nvRefs - 1;
  for (int ivref = 0; ivref < nvRefs; ivref++) {
    // the last reference holds the tracks not attached to any vertex
    const PVertex* vtx = (ivref < nvRefs - 1) ? &primVertices[ivref] : nullptr;
    if (vtx) {
      auto zvAbs = std::abs(vtx->getZ());
      if ((mParams->PVZCut > 0.f && zvAbs > mParams->PVZCut) || (mParams->PVZCut < 0.f && zvAbs < -mParams->PVZCut)) {
        continue;
      }
    } else if (mParams->PVContributorsOnly) {
      continue;
    }
    if (mParams->verbose > 0) {
      LOGP(info, "processing vtref {} of {} with {} tracks, {}", ivref, nvRefs, primVer2TRefs[ivref].getEntries(), vtx ? vtx->asString() : std::string{});
    }
    bool useVertexConstraint = false;
    PVertex vtxRefit{};
    if (vtx && mParams->usePVConstraintMinTracks > 0 && vtx->getNContributors() >= mParams->usePVConstraintMinTracks && refitPV(*vtx, ivref, vtxRefit)) {
      mProcessingStats.nPVRefitAcc++;
      useVertexConstraint = true; // the tracks of this vertex are fitted with the vertex point
    }
    collectVertexTracks(primVer2TRefs[ivref], useVertexConstraint, ambigTable, resTracks);
    refitTracks(resTracks, useVertexConstraint);
    std::vector<std::vector<Track*>> commonVertexGroups;
    if (useVertexConstraint && !constrainWithVertex(vtxRefit, ivref, resTracks, commonVertexGroups)) {
      useVertexConstraint = false; // the tracks of this vertex are fitted w/o the vertex point
    }
    buildVertexTrajectories(resTracks, useVertexConstraint, commonVertexGroups, gblTraj);
  }
  LOGP(info, "Processing stats: {}", mProcessingStats.asString());
  mGBLStatSingle.print("Single-track");
  mGBLStatVertex.print("Multi-track ");
  writeMilleRecords(gblTraj);
}

// Book the tracks of one vertex reference for the refit, with an extra frame prebooked for the
// vertex point if the vertex constraint is requested.
void AlignmentSpec::collectVertexTracks(const V2TRef& trackRef, bool useVertexConstraint, std::unordered_map<GTrackID, bool>& ambigTable, std::vector<Track>& resTracks)
{
  const auto primVerGIs = mRecoData->getPrimaryVertexMatchedTracks();
  resTracks.clear();
  for (int src : mTrackSources) {
    const int start = trackRef.getFirstEntryOfSource(src), end = start + trackRef.getEntriesOfSource(src);
    for (int ti = start; ti < end; ti++) {
      const auto trackIndex = primVerGIs[ti];
      if (trackIndex.isAmbiguous()) {
        auto& ambSeen = ambigTable[trackIndex]; // an ambiguous track is accounted only with the 1st vertex it is attached to
        if (ambSeen) {
          continue;
        }
        ambSeen = true;
      }
      const auto& trPar = mRecoData->getTrackParam(trackIndex);
      if (!mFieldOFF && trPar.getPt() < mParams->minPt) {
        continue;
      }
      auto tgLA = std::abs(trPar.getTgl());
      if ((mParams->tgLCut > 0.f && tgLA > mParams->tgLCut) || (mParams->tgLCut < 0.f && tgLA < -mParams->tgLCut)) {
        continue;
      }
      ++mProcessingStats.nTrc;
      auto& tr = resTracks.emplace_back();
      tr.gid = trackIndex;
      tr.track = convertTrack<double>(trPar);
      tr.inputPar = tr.track;
      if (mFieldOFF && mParams->meanPtB0 > 0.) { // impose user pT for tracks at B0
        tr.track.setQ2Pt(1. / mParams->meanPtB0);
      }
      resetTrackCovariance(tr.track);
      tr.kfFit.chi2 = 0.f;       // the detectors accumulate the chi2 of their own points into it
      if (useVertexConstraint) { // reserve a frame for the eventual vertex point
        tr.info.emplace_back();
      }
    }
  }
}

// The tracks are accepted if the set of detectors which provided their points coincides with one of
// the requested combinations (any set if none was requested)
bool AlignmentSpec::isAcceptedDetCombination(DetID::mask_t contributing) const
{
  return mDetCombinations.empty() || std::find(mDetCombinations.begin(), mDetCombinations.end(), contributing) != mDetCombinations.end();
}

// Let every contributing detector add its points to the tracks (outward KF fit) and refit them inward, to the
// innermost point (or the slot of the vertex point). With CollGBLSeedITSOnly the inward refit starts from the outward state at the
// outermost ITS point and uses the ITS points only. A failed track has its gid cleared.
void AlignmentSpec::refitTracks(std::vector<Track>& resTracks, bool useVertexConstraint)
{
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
  for (int itr = 0; itr < (int)resTracks.size(); itr++) {
    auto& track = resTracks[itr];
    const auto contributorsGID = mRecoData->getSingleDetectorRefs(track.gid);
    int nOK = 0;
    DetID::mask_t contributed;
    for (auto* det : mDetectors) { // in the order of the radial position
      const int detID = det->getO2DetID();
      if (detID >= 0 && track.gid.includesDet(detID)) {
        if (det->prepareTrack(mRecoData, contributorsGID, track)) {
          contributed.set(detID);
          nOK++;
          if (detID == DetID::ITS && mParams->CollGBLSeedITSOnly) { // the outward refit has just passed the outermost ITS point
            track.itsOutPar = track.track;
            track.itsOutFrame = (int)track.info.size() - 1;
          }
        } else if (mObligatoryDets[detID]) {
          nOK = 0; // the track is lost if an obligatory detector fails
          break;
        }
      }
    }
    if (!nOK || !isAcceptedDetCombination(contributed)) {
      track.gid.clear(); // mark as failed
      continue;
    }
    // the inward refit defines the GBL seed: over all the points, or over the ITS ones only, from the ITS outward state, so that the
    // seed is not biased by the (possibly misaligned) outer detectors
    int firstFrame = (int)track.info.size() - 1;
    if (track.itsOutFrame >= 0) {
      track.track = track.itsOutPar;
      firstFrame = track.itsOutFrame;
      track.kfLastFrame = firstFrame;
    }
    if (!track.fitTrack(firstFrame, useVertexConstraint ? 1 : 0, false, true)) {
      track.gid.clear(); // mark as failed
    } else {
      track.kfInnerPar = track.track;
    }
  }
}

// Refit the vertex with the refitted tracks and add the refitted vertex as the point prebooked in
// the info[0] slot of its contributors. Returns false if the vertex refit failed.
// Tracks selected for the composed trajectory use vtxMultiTrackRefCovScale so their reference
// states pass through the common vertex. Mode 1 also updates the remaining contributors with the
// unscaled vertex covariance for their individual trajectories. Mode 4 selects all contributors
// and splits them into groups of at most maxTracksPerMultiTrackPV, one composed trajectory each.
bool AlignmentSpec::constrainWithVertex(const PVertex& vtx, int ivref, std::vector<Track>& resTracks, std::vector<std::vector<Track*>>& commonVertexGroups)
{
  commonVertexGroups.clear();
  std::vector<uint8_t> useForCommonVertex(resTracks.size(), 0);
  int nCommonTracks{0};
  const int maxCommonTracks = mParams->useMultiTrackPVConstraint == 4 ? (int)resTracks.size() : mParams->maxTracksPerMultiTrackPV;
  if (mParams->useMultiTrackPVConstraint > 0) {
    for (size_t itr = 0; itr < resTracks.size() && nCommonTracks < maxCommonTracks; ++itr) {
      if (resTracks[itr].gid.isPVContributor()) {
        useForCommonVertex[itr] = 1;
        ++nCommonTracks;
      }
    }
  }
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
  for (int itr = 0; itr < (int)resTracks.size(); itr++) {
    auto& track = resTracks[itr];
    if (!track.gid.isPVContributor()) {
      continue;
    }
    const bool useTrackForCommonVertex = useForCommonVertex[itr];
    const bool updateSingleTrack = mParams->useMultiTrackPVConstraint == 0 || (mParams->useMultiTrackPVConstraint == 1 && !useTrackForCommonVertex);
    if (!useTrackForCommonVertex && !updateSingleTrack) {
      continue;
    }
    const double covScale = useTrackForCommonVertex ? mParams->vtxMultiTrackRefCovScale : 1.;
    if (!track.updateWithVertex(vtx, covScale)) {
      LOGP(debug, "Failed to update track {} with {}", track.gid.asString(), vtx.asString());
      continue;
    }
  }
  std::vector<Track*> commonVertexTracks;
  for (size_t itr = 0; itr < resTracks.size(); ++itr) {
    if (useForCommonVertex[itr] && resTracks[itr].gid.isIndexSet() && !resTracks[itr].info.empty() && resTracks[itr].info.front().isVertex()) {
      commonVertexTracks.push_back(&resTracks[itr]);
    }
  }
  splitCommonVertexTracks(commonVertexTracks, commonVertexGroups);
  return true;
}

// Distribute the tracks selected for the common vertex over the composed trajectories: a single
// one, except in mode 4, where ceil(N / maxTracksPerMultiTrackPV) groups are filled round-robin, so
// that they have balanced sizes and no group collects e.g. only the tracks of one source. Each group
// gets its own free vertex: the groups are independent measurements of the same collision.
void AlignmentSpec::splitCommonVertexTracks(const std::vector<Track*>& tracks, std::vector<std::vector<Track*>>& commonVertexGroups) const
{
  commonVertexGroups.clear();
  if (tracks.empty()) {
    return;
  }
  const size_t maxPerGroup = std::max(2, mParams->maxTracksPerMultiTrackPV);
  const size_t nGroups = mParams->useMultiTrackPVConstraint == 4 ? (tracks.size() + maxPerGroup - 1) / maxPerGroup : 1;
  commonVertexGroups.resize(nGroups);
  for (size_t itr = 0; itr < tracks.size(); ++itr) {
    commonVertexGroups[itr % nGroups].push_back(tracks[itr]);
  }
}

// Create the GBL input of the tracks of one vertex: 1st, if the common vertex constraint is
// requested, a composed trajectory per group of the tracks whose prebooked info[0] slot holds the
// vertex point (a single group except in mode 4). Then the remaining tracks, each separately: those carrying the vertex point are
// fitted from it on, treating it as an ordinary measured point of this track only, the others from
// their 1st measured point.
void AlignmentSpec::buildVertexTrajectories(std::vector<Track>& resTracks, bool hasPVConstraint, const std::vector<std::vector<Track*>>& commonVertexGroups, std::vector<gbl::GblTrajectory>& gblTraj)
{
  // with several groups the mean vertex prior, added once per composed trajectory, is deweighted by
  // their number for it to count once per collision
  const double groupMVPriorCovScale = mParams->scaleMVPriorWithNTracks ? std::max<double>(1., commonVertexGroups.size()) : 1.;
  bool pvAccepted = false;
  for (const auto& group : commonVertexGroups) {
    if (const auto nAccepted = buildGBLVertex(group, gblTraj, groupMVPriorCovScale); nAccepted > 0) {
      pvAccepted = true;
      mProcessingStats.nTrcMultiPVAcc += nAccepted;
    }
  }
  if (pvAccepted) {
    mProcessingStats.nPVGBLAcc++;
  }
  auto inCommonVertex = [&commonVertexGroups](const Track* t) {
    return std::any_of(commonVertexGroups.begin(), commonVertexGroups.end(), [t](const auto& group) {
      return std::find(group.begin(), group.end(), t) != group.end();
    });
  };
  if (hasPVConstraint && mParams->useMultiTrackPVConstraint == 3) {
    return; // only multi-track trajectories are requested, no single-track ones
  }
  // per-track PV constraint: every track carrying the vertex point gets the mean vertex prior,
  // optionally deweighted by their number for the prior to count once per collision
  double mvPriorCovScale = 0.;
  const auto nWithVertex = std::count_if(resTracks.begin(), resTracks.end(), [&inCommonVertex](const Track& t) {
    return t.gid.isIndexSet() && !t.info.empty() && t.info.front().isVertex() && !inCommonVertex(&t);
  });
  if (nWithVertex > 0) {
    mvPriorCovScale = mParams->scaleMVPriorWithNTracks ? static_cast<double>(nWithVertex) : 1.;
  }
  for (auto& resTrack : resTracks) {
    if (!resTrack.gid.isIndexSet() || resTrack.info.empty()) {
      continue; // failed track
    }
    if (inCommonVertex(&resTrack)) {
      continue; // already accounted with the common vertex constraint
    }
    const bool hasVertex = resTrack.info.front().isVertex();
    if (buildGBLTrack(resTrack, resTrack.info.front().isValid() ? 0 : 1, gblTraj, hasVertex ? mvPriorCovScale : 0.)) {
      if (hasVertex) {
        ++mProcessingStats.nTrcSinglePVAcc;
      } else {
        ++mProcessingStats.nTrcNoPVAcc;
      }
    }
  }
}

// Append the trajectories of this TF to the Millepede binary, which is kept open for the whole run
void AlignmentSpec::writeMilleRecords(std::vector<gbl::GblTrajectory>& gblTraj)
{
  if (!mOutOpt[o2::align::OutputOpt::MilleData]) {
    return;
  }
  if (!mMille) {
    mMilleOutName = mNLanes > 1 ? fmt::format("{}_{}.bin", mParams->milleBinFile, mLane) : fmt::format("{}.bin", mParams->milleBinFile);
    mMille = Mille::spawnMilleRecord(mMilleOutName, true);
  }
  for (auto& traj : gblTraj) {
    traj.milleOut(mMille);
  }
  LOGP(info, "Wrote {} trajectories to {}", gblTraj.size(), mMilleOutName);
}

void AlignmentSpec::updateTimeDependentParams(ProcessingContext& pc)
{
  mTimeInfo = pc.services().get<o2::framework::TimingInfo>();
  o2::base::GRPGeomHelper::instance().checkUpdates(pc);
  mTimeStamp = (o2::base::GRPGeomHelper::instance().getOrbitResetTimeMUS() + static_cast<long>(mTimeInfo.firstTForbit * o2::constants::lhc::LHCOrbitMUS)) * 1e-3;

  mFieldOFF = std::abs(o2::base::PropagatorD::Instance()->getNominalBz()) < 0.1;
  if (static bool initOnce{false}; !initOnce) {
    initOnce = true;
    initOnFirstTF();
  }
  if (mOutOpt[o2::align::OutputOpt::ProcessData]) {
    if (Params::Instance().usePVConstraintMinTracks > 0 && !mCosmicsExt) { // cosmics do not come from the vertex
      pc.inputs().get<o2::dataformats::MeanVertexObject*>("meanvtx");      // triggers finaliseCCDB
    }
    if (mTRD) {
      pc.inputs().get<o2::trd::CalVdriftExB*>("calvdexb"); // triggers finaliseCCDB
    }
    if (mTPC && !mCosmicsExt) { // cosmics: the ideal map, set per TF
      updateTPCCalibration(pc); // must precede initOnFirstTF: the drift calibration DOFs need the maps
    }
    if (mITS && mCosmicsExt) {
      pc.inputs().get<o2::itsmft::TopologyDictionary*>("cldictITS"); // triggers finaliseCCDB (ITS3 is not supported for cosmics)
    }
  }
  for (auto* det : mDetectors) {
    det->setTimeStamp(mTimeStamp, !mOutOpt[o2::align::OutputOpt::MilleData]);
  }
  if (mOutOpt[o2::align::OutputOpt::ProcessData]) {
    recordMeanVertexPrior();
  }
}

void AlignmentSpec::recordMeanVertexPrior()
{
  if (!mPVT->getTopVolume()) {
    return;
  }
  // the prior is frozen for the whole slot (DetectorPVT::onSlotChange), the 1st TF of the slot records it
  const auto& mv = mPVT->getMeanVertexPrior();
  mProcessingStats.mvPriorBySlot.try_emplace(mPVT->getSlotID(), std::vector<double>{mv.getX(), mv.getY(), mv.getZ(), mv.getSlopeX(), mv.getSlopeY()});
}

void AlignmentSpec::loadMeanVertexPriors(const std::map<uint32_t, double>& fitted)
{
  auto* vtx = mPVT->getTopVolume();
  if (!vtx || !vtx->getCalib() || mParams->mvPriorStatFile.empty()) {
    return;
  }
  TFile statIn(mParams->mvPriorStatFile.c_str());
  const auto* stats = statIn.IsZombie() ? nullptr : statIn.Get<o2::align::ProcessingStats>("ProcessingStats");
  if (!stats) {
    LOGP(error, "No ProcessingStats in mvPriorStatFile '{}', the absolute mean vertex is not reported", mParams->mvPriorStatFile);
    return;
  }
  if (stats->mvPriorBySlot.empty()) {
    LOGP(warn, "mvPriorStatFile '{}' has no mean-vertex priors (written before they were recorded?)", mParams->mvPriorStatFile);
    return;
  }
  const auto* dofs = vtx->getCalib();
  for (const auto& lbl : vtx->getCalibLabels()) {
    const int slotID = static_cast<int>(lbl.id());
    const auto it = stats->mvPriorBySlot.find(slotID);
    if (it == stats->mvPriorBySlot.end()) {
      LOGP(warn, "mvPriorStatFile '{}' has no mean-vertex prior for slot {}", mParams->mvPriorStatFile, slotID);
      continue;
    }
    vtx->setCalibReference(slotID, it->second);
    std::string rep;
    for (int i = 0; i < dofs->nDOFs(); ++i) {
      const double corr = Volume::getFittedValue(fitted, lbl.raw(i));
      rep += fmt::format(" {}: {:+.6g} {:+.6g} = {:+.6g}", dofs->dofName(i), it->second[i], corr, it->second[i] + corr);
    }
    LOGP(info, "Mean vertex slot {} prior + correction = absolute:{}", slotID, rep);
  }
}

void AlignmentSpec::updateTPCCalibration(ProcessingContext& pc)
{
  mTPCVDriftHelper.extractCCDBInputs(pc);
  const auto* raw = pc.inputs().get<const char*>("corrMap");
  mTPC->setCorrMaps(&o2::gpu::TPCFastTransformPOD::get(raw));
  if (mTPCVDriftHelper.isUpdated()) {
    const auto& vd = mTPCVDriftHelper.getVDriftObject();
    LOGP(info, "TPC VDrift factor {} wrt reference {} and time offset correction {} wrt {} from source {}",
         vd.corrFact, vd.refVDrift, vd.timeOffsetCorr, vd.refTimeOffset, mTPCVDriftHelper.getSourceName());
    mTPC->setVDrift(vd);
    mTPCVDriftHelper.acknowledgeUpdate();
  }
}

// One-time initialisation, deferred to the 1st TF since it needs the geometry
void AlignmentSpec::initOnFirstTF()
{
  mParams = &Params::Instance();
  mParams->printKeyValues(true, true);
  if (mITS) {
    o2::its::GeometryTGeo::Instance()->fillMatrixCache(o2::math_utils::bit2Mask(o2::math_utils::TransformType::T2L, o2::math_utils::TransformType::L2G, o2::math_utils::TransformType::T2G));
  }
  buildHierarchy();
  if (mITS) {
    if (!mParams->ITSSensRequest.empty()) {
      mITS->setRequestedChips(mParams->ITSSensRequest);
    }
  }
  if (mTPC) {
    mTPCParam = std::make_unique<o2::gpu::GPUParam>();
    mTPCParam->SetDefaults(o2::base::PropagatorD::Instance()->getNominalBz(), false);
    mTPC->setTPCParam(mTPCParam.get());
    mTPC->initCalib();
  }
  if (mTRD) {
    mTRD->initCalib();
  }
  if (!mOutOpt[o2::align::OutputOpt::MilleRes] && !mCosmicsExt) { // the vertexer is not used for cosmics
    initVertexer();
  }
  if (mParams->corrType == static_cast<int>(o2::base::PropagatorD::MatCorrType::USEMatCorrTGeo) && mNThreads > 1) {
    // per-thread TGeo navigators: mutex-free material queries from the OpenMP regions. Serial call, done last,
    // after every initialisation which touches the geometry (TGeo creates the per-thread data only once)
    o2::base::GeometryManager::setMaxThreads(mNThreads);
  }
}

void AlignmentSpec::initVertexer()
{
  if (mParams->usePVConstraintMinTracks <= 0) {
    return;
  }
  mVertexer.init();
}

// Derivatives of the prediction of one measured point (i.e. minus those of the residual, as Millepede
// expects) wrt all the global parameters it depends on:
// the rigid-body DOFs of the measurement leaf and of all its ancestors up to (excluding) the common
// root, followed by the calibration DOFs of the direct parent of the leaf.
// The base derivative is computed in the tracking frame while the alignment is done in the local
// one, dr/da_(LOC) = dr/da_(TRK) * da_(TRK)/da_(LOC), and is then transported level by level with
// the local-to-parent jacobian of each child.
AlignmentSpec::PointGlobals AlignmentSpec::buildPointGlobals(const FrameInfoExt& frame, const TrackD& wTrk, std::vector<Volume*>& contributingVolumes)
{
  const auto volIt = mChip2Hiearchy.find(frame.label); // as assigned by the detector owning the frame
  if (volIt == mChip2Hiearchy.end()) {
    LOGP(fatal, "Cannot find global label: {}", frame.label.asString());
  }
  auto* tileVol = volIt->second;
  const auto derCtx = makeDerivativeContext(frame, wTrk);

  // count rigid body columns: only volumes with real DOFs (not DOFPseudo).
  // The chain walks up to the common root of all detectors, which owns no DOFs: the top
  // volume of the detector is therefore included, its DOFs being free or fixed as configured.
  int nColRB{0};
  for (const auto* v = tileVol; v && !v->isRoot(); v = v->getParent()) {
    if (v->getRigidBody()) {
      nColRB += v->getRigidBody()->nDOFs();
    }
  }

  // count calibration columns
  const auto* sensorVol = tileVol->getParent();
  const auto* calibSet = sensorVol ? sensorVol->getCalib() : nullptr;
  const int nCalib = calibSet ? calibSet->nDOFs() : 0;

  PointGlobals globals{{}, Eigen::MatrixXd::Zero(2, nColRB + nCalib)};
  globals.labels.reserve(nColRB + nCalib);
  Eigen::Index curCol{0};

  // 1) tile: TRK -> LOC via precomputed T2L and J_L2T
  Matrix26 der = getLeafRigidBodyDerivatives(*tileVol, frame, derCtx);
  if (tileVol->getRigidBody()) {
    const int nd = tileVol->getRigidBody()->nDOFs();
    for (int iDOF = 0; iDOF < nd; ++iDOF) {
      globals.labels.push_back(tileVol->getLabel().rawGBL(iDOF));
    }
    globals.der.middleCols(curCol, nd) = der;
    curCol += nd;
  }

  // 2) chain through parents: child's J_L2P
  for (const auto* child = tileVol; child->getParent() && !child->getParent()->isRoot(); child = child->getParent()) {
    der *= child->getJL2P();
    const auto* parent = child->getParent();
    if (parent->getRigidBody()) {
      const int nd = parent->getRigidBody()->nDOFs();
      for (int iDOF = 0; iDOF < nd; ++iDOF) {
        globals.labels.push_back(parent->getLabel().rawGBL(iDOF));
      }
      globals.der.middleCols(curCol, nd) = der;
      curCol += nd;
    }
  }

  // 3) calibration derivatives (apply directly on the whole sensor, not on individual tiles).
  // The label is that of the calibration time slot of the processed TF, the DOFs of every slot
  // being independent parameters of the fit.
  if (calibSet) {
    const int nd = calibSet->nDOFs();
    Eigen::MatrixXd calDer(2, nd);
    calibSet->fillDerivatives(derCtx, calDer);
    const auto& calibLbl = sensorVol->getActiveCalibLabel();
    for (int iDOF = 0; iDOF < nd; ++iDOF) {
      globals.labels.push_back(calibLbl.rawGBL(iDOF));
    }
    globals.der.middleCols(curCol, nd) = calDer;
    curCol += nd;
  }
  if (frame.tiltDz != 0.f) {
    // TRD: the z of the tracklet is the pad-row centre, it moves with the chamber (row 1). The tilt-corrected y depends on it too:
    // y_meas = y_trklt - tilt * (z_row - z_trk), so a displacement that changes the z residual by dz changes the y residual by -tilt * dz.
    // Without the correction (track more than a pad length off) y does not depend on the row z: tiltDz = 0.
    globals.der.row(0) -= frame.tiltDz * globals.der.row(1);
  }
  if (!globals.labels.empty()) {
    for (auto* volume = tileVol; volume && !volume->isRoot(); volume = volume->getParent()) {
      if (std::find(contributingVolumes.begin(), contributingVolumes.end(), volume) == contributingVolumes.end()) {
        contributingVolumes.push_back(volume);
      }
    }
  }
  return globals;
}

void AlignmentSpec::buildHierarchy()
{
  // all detectors share a single hierarchy: the top volume of every detector is a branch of a
  // fictitious root. The root owns no rigid-body DOFs, hence the branches, which may belong to
  // detectors as unrelated as the mean vertex and the TPC, are not mutually constrained.
  mHierarchy = Volume::makeRoot();
  for (auto* det : mDetectors) {
    if (det->getDetIdx() == Detector::DetPVT && (mParams->usePVConstraintMinTracks <= 0 || mCosmicsExt)) {
      continue; // w/o the PV constraint (and for cosmics) the mean vertex is neither used nor aligned
    }
    // the calibration slots must be known before the hierarchy is built: a detector calibrated per
    // time slot prepares the labels of all its slots on the volume owning the DOFs
    det->loadTimeSlots();
    det->attachTo(mHierarchy.get(), mChip2Hiearchy);
  }
  const bool withPVT = mPVT->getTopVolume() != nullptr;
  if (withPVT) {
    LOGP(info, "Mean vertex prior: {}", mPVT->getMeanVertexCCDB().asString());
  }

  if (!mParams->dofConfigJson.empty()) {
    // a rule may e.g. fix the mean vertex position (calib type meanvertex), as well as fix or free the
    // top volume of any detector: no DOF is fixed or freed by the hierarchy construction itself
    Volume::applyDOFConfig(mHierarchy.get(), mParams->dofConfigJson);
  }

  mHierarchy->finalise();
  for (auto* det : mDetectors) {
    if (det->getTopVolume() != nullptr) {
      LOGP(info, "DOF summary of {} (NFreeRB/NFreeCalib/Nvolumes):\n{}", det->getDetName(), det->reportDOFSummary());
    }
  }
  if (withPVT) {
    mPVT->updateFreeDOFs();
    if (mPVT->getFreeDOFLabels().empty()) {
      LOGP(info, "Mean vertex position and slope are fixed, they are imposed as a prior w/o being aligned");
    }
  }
  if (!mParams->misAlgJson.empty()) { // validated against the final DOF configuration, and needed at every stage
    mMisalignment = MisalignmentConfig::load(mHierarchy.get(), mParams->misAlgJson, !mOutOpt[o2::align::OutputOpt::ProcessData] || mUseMC);
  }
  // the steering files (mp2tree.txt/mp2con.txt/mp2param.txt) are written from endOfStream(), not here:
  // with ProcessData, Volume::getDataCounter() is only final once every TF of this lane is processed;
  // without it (standalone MilleSteer), endOfStream() is reached after the single, guaranteed run()
  // call of the NoInpDummyOutSpec companion, so there is no need to write them already at this point.
}

void AlignmentSpec::writeMilleSteerFiles(bool statWeighted)
{
  std::ofstream tree(mParams->milleTreeFile);
  mHierarchy->writeTree(tree);
  std::ofstream cons(mParams->milleConFile);
  ModeEquationOptions modeOpt;
  modeOpt.sensorProjection = mParams->modeSensorProjection;
  modeOpt.relativeToGroupRoots = mParams->groupModesRelToRoots;
  mHierarchy->writeRigidBodyConstraints(cons, statWeighted, modeOpt);
  std::ofstream par(mParams->milleParamFile);
  if (!mParams->startFromMilleRes.empty()) {
    std::map<uint32_t, std::string> comments; // trailing '!' comments of the input millepede.res, if any
    const auto start = Volume::readMillepedeResults(mParams->startFromMilleRes, &comments);
    std::set<uint32_t> written;
    mHierarchy->writeParameters(par, &start, &written);
    // DOFs of the starting solution not parametrised by the current config: kept as fixed parameters at their
    // starting values, so that the following pede run reports them in millepede.res (needed by MilleRes)
    size_t nExtra = 0;
    for (const auto& [label, value] : start) {
      if (!written.count(label)) {
        const auto cit = comments.find(label);
        par << std::format("{:<10} {:>+15g} {:>+15g} ! F startFromMilleRes{}{}\n", label, value, -1.0,
                           cit != comments.end() ? " " : "", cit != comments.end() ? cit->second : "");
        ++nExtra;
      }
    }
    LOGP(info, "{} parameters of {} not in the current DOF configuration are written as fixed", nExtra, mParams->startFromMilleRes);
  } else {
    mHierarchy->writeParameters(par);
  }
}

bool AlignmentSpec::loadVolumeStatistics(const std::string& fname)
{
  TFile statIn(fname.c_str());
  if (statIn.IsZombie()) {
    LOGP(warn, "useStatWeightedMeanConstraints: cannot open statInFile '{}'", fname);
    return false;
  }
  auto* stats = statIn.Get<o2::align::ProcessingStats>("ProcessingStats");
  if (!stats) {
    LOGP(warn, "useStatWeightedMeanConstraints: no ProcessingStats object in statInFile '{}'", fname);
    return false;
  }
  int nSet = 0, nTot = 0;
  mHierarchy->traverse([&](Volume* volume) {
    ++nTot;
    const auto it = stats->nTrcByLabel.find(static_cast<int>(volume->getLabel().raw(0)));
    if (it != stats->nTrcByLabel.end()) {
      volume->setDataCounter(it->second);
      ++nSet;
    }
  });
  if (nSet != nTot) {
    // a mean-of-children equation normalises by the sum of its contributors' counts: a volume missing
    // from statInFile is indistinguishable from one that genuinely saw zero tracks, so it would be
    // given zero weight instead of being excluded from the weighting altogether, silently skewing the
    // equation towards whichever contributors happened to be covered. Treat any gap as unusable.
    LOGP(warn, "useStatWeightedMeanConstraints: statInFile '{}' covers only {} of this hierarchy's {} volumes; treating its counts as unusable and falling back to an equal split", fname, nSet, nTot);
    return false;
  }
  LOGP(info, "useStatWeightedMeanConstraints: loaded per-volume track counts for all {} volumes from '{}'", nSet, fname);
  return true;
}

bool AlignmentSpec::getTransportJacobian(const TrackD& track, double xTo, double alphaTo, gbl::Matrix5d& jac, gbl::Matrix5d& err, bool invertFirst, int eLossSign)
{
  auto prop = o2::base::PropagatorD::Instance();
  const auto minStep = std::sqrt(std::numeric_limits<double>::epsilon());
  const gbl::Vector5d x0(track.getParams());

  auto propagate = [&](gbl::Vector5d& p) -> bool {
    TrackD tmp(track);
    for (int i{0}; i < track::kNParams; ++i) {
      tmp.setParam(p[i], i);
    }
    // the reference is propagated together with the track, hence it must restart from the
    // unperturbed state at every call
    o2::track::TrackParD ref(track), *refLin = mParams->useStableRef ? &ref : nullptr;
    if (invertFirst) {
      tmp.invert();
      ref.invert();
    }
    if (!prop->propagateToAlphaX(tmp, refLin, alphaTo, xTo, false, mParams->maxSnp, mParams->maxStep, 1, static_cast<o2::base::PropagatorD::MatCorrType>(mParams->corrType), nullptr, eLossSign)) {
      return false;
    }
    p = gbl::Vector5d(tmp.getParams());
    return true;
  };

  const auto calculateColumn = [&](int iPar) -> bool {
    // step size
    double h = std::min(mParams->ridderMaxIniStep[iPar], std::max(minStep, std::abs(track.getParam(iPar)) * mParams->ridderRelIniStep[iPar]) * std::pow(mParams->ridderShrinkFac, mParams->ridderMaxExtrap / 2));
    // Romberg tableau
    Eigen::MatrixXd cur(track::kNParams, mParams->ridderMaxExtrap);
    Eigen::MatrixXd pre(track::kNParams, mParams->ridderMaxExtrap);
    double normErr = std::numeric_limits<double>::max();
    gbl::Vector5d bestDeriv = gbl::Vector5d::Constant(std::numeric_limits<double>::max());
    for (int iExt{0}; iExt < mParams->ridderMaxExtrap; ++iExt) {
      gbl::Vector5d xPlus = x0, xMinus = x0;
      xPlus(iPar) += h;
      xMinus(iPar) -= h;
      if (!propagate(xPlus) || !propagate(xMinus)) {
        // a perturbed track may leave the propagation limits (maxSnp): at the 1st extrapolation the step is shrunk (down to minStep)
        // and retried; at a later one the best estimate so far is kept
        bool ok = false;
        if (iExt == 0) {
          for (int iShrink = 0; iShrink < 12 && !ok && h / mParams->ridderShrinkFac >= minStep; ++iShrink) {
            h /= mParams->ridderShrinkFac;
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
      h /= mParams->ridderShrinkFac;
      // richardson extrapolation
      double fac = mParams->ridderShrinkFac * mParams->ridderShrinkFac;
      for (int k{1}; k <= iExt; ++k) {
        cur.col(k) = (fac * cur.col(k - 1) - pre.col(k - 1)) / (fac - 1.0);
        fac *= mParams->ridderShrinkFac * mParams->ridderShrinkFac;
        double e = std::max((cur.col(k) - cur.col(k - 1)).norm(), (cur.col(k) - pre.col(k - 1)).norm());
        if (e <= normErr) {
          normErr = e;
          bestDeriv = cur.col(k);
          if (normErr < mParams->ridderEps) {
            break;
          }
        }
      }
      if (normErr < mParams->ridderEps) {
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
  };

  bool parallel = false;
#ifdef WITH_OPENMP
  parallel = invertFirst && mNThreads > 1 && !omp_in_parallel();
#endif
  if (parallel) {
    // Each column owns its Ridder workspace and track copies; its arithmetic stays sequential.
    std::array<bool, track::kNParams> ok{};
#ifdef WITH_OPENMP
#pragma omp parallel for num_threads(mNThreads) schedule(static)
#endif
    for (int iPar = 0; iPar < track::kNParams; ++iPar) {
      ok[iPar] = calculateColumn(iPar);
    }
    if (std::find(ok.begin(), ok.end(), false) != ok.end()) {
      return false;
    }
  } else {
    for (int iPar = 0; iPar < track::kNParams; ++iPar) {
      if (!calculateColumn(iPar)) {
        return false;
      }
    }
  }

  if (jac.isIdentity(1e-8)) {
    LOGP(error, "Near jacobian idendity for taking track from {} to {}", track.getX(), xTo);
    return false;
  }

  return true;
}

double AlignmentSpec::getPathX2X0(const Track& resTrack, int ipStart, int eLossSign) const
{
  auto prop = o2::base::PropagatorD::Instance();
  o2::track::TrackParD trk(resTrack.track); // no covariance needed
  track::TrackLTIntegral lt;
  lt.setTimeNotNeeded();
  bool first = true;
  bool inverted = false;
  for (int ip = ipStart; ip < static_cast<int>(resTrack.info.size()); ++ip) {
    const auto& frame = resTrack.info[ip];
    if (!frame.isValid()) {
      continue;
    }
    if (first) { // the track is at this point
      first = false;
      continue;
    }
    if (resTrack.invertAt >= 0 && !inverted && ip >= resTrack.invertAt) {
      trk.invert();
      inverted = true;
    }
    if (!prop->propagateToAlphaX(trk, frame.alpha, frame.x, false, mParams->maxSnp, mParams->maxStep, 1, static_cast<o2::base::PropagatorD::MatCorrType>(mParams->corrType), &lt, eLossSign)) {
      return -1.; // not available
    }
  }
  return lt.getX2X0();
}

bool AlignmentSpec::needsSplitScatterer(const TrackD& track, const FrameInfoExt& frame, double& xMid, double& alphaMid, bool lastPoint, float* msFull, int eLossSign) const
{
  // the last point: split whenever the step has a radial extent, a smaller gap than this is treated as no material
  constexpr double MinDRLastPoint = 0.1;
  auto prop = o2::base::PropagatorD::Instance();
  TrackD trial = track;
  track::TrackLTIntegral ltTrial;
  ltTrial.setTimeNotNeeded();
  if (!prop->propagateToAlphaX(trial, nullptr, frame.alpha, frame.x, false, mParams->maxSnp, mParams->maxStep, 1, static_cast<o2::base::PropagatorD::MatCorrType>(mParams->corrType), &ltTrial, eLossSign)) {
    return false; // let the real propagation below fail and report it
  }
  const double rPrev = track.getR();
  const double rNext = trial.getR();
  const double minDR = lastPoint ? MinDRLastPoint : mParams->splitMSStepMinDX;
  if (std::abs(rNext - rPrev) <= minDR) {
    return false;
  }
  const float msErrTrial = getMSAngle(trial, ltTrial.getX2X0(), mMSLogX2X0);
  if (msFull) {
    *msFull = msErrTrial;
  }
  const float minMSErr = lastPoint ? mParams->minMS : mParams->splitMSThreshold;
  if (msErrTrial <= minMSErr) {
    return false;
  }
  const double rMid = 0.5 * (rPrev + rNext);
  alphaMid = track.getAlpha(); // the split point stays in the pre-step tracking frame
  if (!lastPoint) {
    return track.getXatLabR(rMid, xMid, prop->getNominalBz());
  }
  // the last point: the mid point must be reachable, in the pre-step frame or else in the frame of `frame`
  const auto reachable = [&](const TrackD& from, double alpha) {
    TrackD probe = from;
    return probe.getXatLabR(rMid, xMid, prop->getNominalBz()) &&
           prop->propagateToAlphaX(probe, nullptr, alpha, xMid, false, mParams->maxSnp, mParams->maxStep, 1, o2::base::PropagatorD::MatCorrType::USEMatCorrNONE);
  };
  if (reachable(track, alphaMid)) {
    return true;
  }
  TrackD rotated = track;
  if (!rotated.rotateParam(frame.alpha)) {
    return false;
  }
  alphaMid = frame.alpha;
  return reachable(rotated, alphaMid);
}

bool AlignmentSpec::refitPV(const PVertex& vtxOrig, int ivref, PVertex& vtxRefit)
{
  // Refit the vertex independently of the tracks prepared for the alignment: every PV contributor is
  // refitted with its own ITS clusters only (DetectorITS::refitITSTrack). The contributors failing the
  // refit or the Params::minPtPV / Params::minITSClsPV cuts stay in the pool of prepareVertexRefit
  // (with their original parameters) but are masked out of the vertex fit.
  if (!mITS) {
    return false;
  }
  const auto& vtref = mRecoData->getPrimaryVertexMatchedTrackRefs()[ivref];
  const auto trackIndex = mRecoData->getPrimaryVertexMatchedTracks();
  std::vector<o2::track::TrackParCov> tracks, tracksPVRefit;
  std::vector<GTrackID> gidsITS;
  tracks.reserve(vtxOrig.getNContributors());
  gidsITS.reserve(vtxOrig.getNContributors());
  for (int itr = vtref.getFirstEntry(), itLim = itr + vtref.getEntries(); itr < itLim; itr++) {
    const auto tid = trackIndex[itr];
    if (tid.isPVContributor() && mRecoData->isTrackSourceLoaded(tid.getSource())) {
      tracks.emplace_back().setPID(mRecoData->getTrackParam(tid).getPID());
      gidsITS.push_back(mRecoData->getITSContributorGID(tid));
    }
  }
  int nUsed = 0, ntr = (int)tracks.size();
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads) reduction(+ : nUsed)
#endif
  for (int itr = 0; itr < ntr; itr++) {
    const auto& gid = gidsITS[itr];
    bool ok = gid.isIndexSet() && mRecoData->getITSTrack(gid).getNClusters() >= mParams->minITSClsPV &&
              (mFieldOFF || mRecoData->getITSTrack(gid).getPt() >= mParams->minPtPV);
    if (!ok || !mITS->refitITSTrack(mRecoData, gid, tracks[itr])) {
      tracks[itr].invalidate(); // mark as failed
      continue;
    }
    nUsed++;
  }
  if (nUsed < mParams->usePVConstraintMinTracks) {
    LOGP(debug, "Abandon the refit of {} #{}: only {} contributors are usable", vtxOrig.asString(), ivref, nUsed);
    return false;
  }
  // copy validated tracks to the vector used for the vertex refit
  tracksPVRefit.reserve(nUsed);
  for (const auto& tr : tracks) {
    if (tr.isValid()) {
      tracksPVRefit.push_back(tr);
    }
  }
  ++mProcessingStats.nPVRefitTried;
  if (!mVertexer.prepareVertexRefit(tracksPVRefit, vtxOrig)) {
    ++mProcessingStats.nPVRefitFailed;
    LOGP(debug, "Failed to prepare the refit of {} #{} with {} selected tracks", vtxOrig.asString(), ivref, nUsed);
    return false;
  }
  // refitVertexFull (rather than refitVertex) is used since the alignment may shift the vertex
  vtxRefit = mVertexer.refitVertexFull({}, vtxOrig);
  if (vtxRefit.getChi2() < 0.f) {
    ++mProcessingStats.nPVRefitFailed;
    LOGP(debug, "Failed to refit {} #{} with {} selected tracks", vtxOrig.asString(), ivref, nUsed);
    return false;
  }
  if (mParams->verbose > 0) {
    LOGP(info, "refitted vtref {}: {} (original: {})", ivref, vtxRefit.asString(), vtxOrig.asString());
  }
  return true;
}

// Fill the GBL points of the track frames from the ipStart slot outward (resTrack.track must be the
// state at the ipStart frame). The measurement residuals are stored in resTrack.points.
// skipFirstMeas: add no measurement on the 1st accounted point, used for the common vertex point of
// a composed trajectory, whose position enters via the inner transformation instead.
bool AlignmentSpec::fillGBLPoints(Track& resTrack, int ipStart, bool skipFirstMeas, std::vector<gbl::GblPoint>& points, std::vector<Volume*>& contributingVolumes, GBLStat& gblStat, double mvPriorCovScale, std::vector<DbgPoint>* dbgPoints)
{
  const int np = (int)resTrack.info.size();
  if (np - ipStart < mParams->minGBLPoints) {
    return false;
  }
  auto prop = o2::base::PropagatorD::Instance();
  // sign of the energy-loss correction of the steps (Propagator signCorr): 0 = from the direction of x (outward = loss), for a track
  // from the vertex; a cosmic is followed in the time order of the muon (top leg first) through both parametrisations, every step a loss
  const int eLossSign = resTrack.invertAt >= 0 ? -1 : 0;
  mMSLogX2X0 = mParams->msLogX2X0;
  double pathX2X0 = -1.;
  if (mParams->msLogWholePath) {
    pathX2X0 = getPathX2X0(resTrack, ipStart, eLossSign);
    if (pathX2X0 >= 0.) {
      mMSLogX2X0 = std::max(1e-6, pathX2X0);
    } else {
      ++gblStat.pathX2X0Failed;
    }
  }
  // the slot of the last GBL point: the step to it is split (its material on the mid point), the point itself carries no scatterer.
  // It is the last valid slot, or the 1st of the trailing valid slots at its position (further measurements on the same point),
  // except across the inversion of a cosmic, where the frames are never merged
  int ipLast = np - 1;
  while (ipLast > ipStart && !resTrack.info[ipLast].isValid()) {
    --ipLast;
  }
  for (int ip = ipLast - 1; ip >= ipStart; --ip) {
    const auto& prev = resTrack.info[ip];
    if (!prev.isValid()) {
      continue;
    }
    if ((resTrack.invertAt >= 0 && ip < resTrack.invertAt && ipLast >= resTrack.invertAt) ||
        !isSamePosition(prev.x, prev.alpha, resTrack.info[ipLast].x, resTrack.info[ipLast].alpha)) {
      break;
    }
    ipLast = ip;
  }
  auto wTrk = resTrack.track; // working copy, the seed must be preserved
  o2::track::TrackParD trkRef, *refLin = nullptr;
  if (mParams->useStableRef) {
    refLin = &(trkRef = wTrk);
  }
  // Preserve the contributor source as well as its index for the MC-based exact ITS3 misalignment simulation
  const auto itsGID = resTrack.gid.isIndexSet() ? mRecoData->getITSContributorGID(resTrack.gid) : GTrackID{};
  points.clear();
  points.reserve(np - ipStart);
  resTrack.points.clear();
  resTrack.points.reserve(np - ipStart);
  if (dbgPoints) {
    dbgPoints->clear();
    dbgPoints->reserve(np - ipStart);
  }
  track::TrackLTIntegral lt;
  lt.setTimeNotNeeded();
  bool inverted = false; // cosmics: the parametrisation was inverted at resTrack.invertAt
  float prevMsErr = 0.f; // scattering angle on the previous GBL point (0: none)
  TrackD prevTrk;        // track at the previous GBL point
  for (int ip = ipStart; ip < np; ++ip) {
    const auto& frame = resTrack.info[ip];
    if (!frame.isValid()) {
      continue;
    }
    gbl::Matrix5d err = gbl::Matrix5d::Identity(), jacALICE = gbl::Matrix5d::Identity(), jacGBL = gbl::Matrix5d::Identity();
    float msErr = 0.f;
    // a cosmic changes the direction of the parametrisation at the step from its top to its bottom leg
    const bool invertHere = !points.empty() && resTrack.invertAt >= 0 && !inverted && ip >= resTrack.invertAt;
    // A frame at the position of the previous point is a further measurement on that point: a zero step has no transport jacobian
    // GBL could interpolate with.
    const bool samePoint = !points.empty() && !invertHere && isSamePosition(frame.x, frame.alpha, wTrk.getX(), wTrk.getAlpha());
    if (!points.empty() && !samePoint) { // not the 1st accounted point: step to it
      // numerically calculates the transport jacobian from prev. point to this point
      // then we actually do the step to the point and accumulate the material
      auto stepTo = [&](double xTo, double alphaTo, float& msErrOut, bool invertFirst) -> bool {
        const TrackD trkFrom = wTrk; // the jacobian is wrt the parameters before the eventual inversion
        if (!getTransportJacobian(wTrk, xTo, alphaTo, jacALICE, err, invertFirst, eLossSign)) {
          ++gblStat.failedProp;
          return false;
        }
        if (invertFirst) {
          wTrk.invert();
          if (refLin) {
            refLin->invert();
          }
        }
        if (!prop->propagateToAlphaX(wTrk, refLin, alphaTo, xTo, false, mParams->maxSnp, mParams->maxStep, 1, static_cast<o2::base::PropagatorD::MatCorrType>(mParams->corrType), &lt, eLossSign)) {
          ++gblStat.failedProp;
          return false;
        }
        msErrOut = getMSAngle(wTrk, lt.getX2X0(), mMSLogX2X0);
        jacGBL = toGBLOrder(jacALICE);
        if (useCurvQP()) {
          jacGBL = toCurvQP(jacGBL, trkFrom, wTrk);
        }
        return true;
      };
      // a step spanning a wide radial gap with significant crossed material (e.g. the ITS-TPC
      // transition) gets its scatterer split in two instead of lumping it all at `frame`: a single
      // scatterer there would have zero lever arm to `frame` but the full gap as lever arm to the
      // previous point, biasing the correlation GBL builds between the kink and the two offsets.
      // The step to the last point is split whenever it crosses material, with the scattering of the whole step on the mid point:
      // none can be put at the last point itself (see hasScatterer below). If that is not possible the step is made unsplit and
      // counted in GBLStat::lastMSLost.
      double xMid = 0.;
      double alphaMid = 0.;
      const bool lastPoint = ip == ipLast;
      float msFull = 0.f;
      bool split = !invertHere && needsSplitScatterer(wTrk, frame, xMid, alphaMid, lastPoint, &msFull, eLossSign); // not at the inversion: the gap there is the whole interior of the detector
      float msErr1 = 0.f;
      if (split && lastPoint) { // the mid step was checked to be reachable; should it still fail, the step is made unsplit
        const auto wTrkSave = wTrk;
        const auto refSave = trkRef;
        const auto ltSave = lt;
        const int failedPropSave = gblStat.failedProp;
        if (!stepTo(xMid, alphaMid, msErr1, false)) {
          wTrk = wTrkSave;
          trkRef = refSave;
          lt = ltSave;
          gblStat.failedProp = failedPropSave;
          split = false;
        }
      } else if (split && !stepTo(xMid, alphaMid, msErr1, false)) {
        return false;
      }
      if (lastPoint && !split && msFull > mParams->minMS) {
        ++gblStat.lastMSLost;
      }
      if (split) {
        if (lastPoint) {
          msErr1 = msFull;
        }
        // the mid point is pushed unconditionally so that the frame's point below always gets its
        // jacobian from the immediately preceding list point (this leg's, not the full prev->frame
        // transport): a bare point with no scatterer is a legitimate no-op transport node for GBL.
        gbl::GblPoint midPoint(jacGBL);
        if (msErr1 > mParams->minMS) {
          midPoint.addScatterer(Eigen::Vector2d::Zero(), getScatteringPrecision(wTrk, msErr1));
          lt.clearFast(); // clear only if accounted; otherwise let it roll into the 2nd leg, as elsewhere
        }
        if (dbgPoints) {
          auto& dp = dbgPoints->emplace_back();
          dp.x = wTrk.getX();
          dp.alpha = wTrk.getAlpha();
          dp.snp = wTrk.getSnp();
          dp.flags = msErr1 > mParams->minMS ? DbgPoint::HasKink : 0;
        }
        points.push_back(midPoint);
      }
      if (!stepTo(frame.x, frame.alpha, msErr, invertHere)) {
        return false;
      }
      inverted |= invertHere;
      // A cosmic whose bottom leg has a single point: the junction step is also the last step. It is not split (the gap is the
      // interior of the detector) and the last point carries no scatterer, so its material goes on the last top-leg point,
      // combined with the scatterer already there; with only the first point before it, it is lost and counted.
      if (lastPoint && invertHere && msErr > mParams->minMS) {
        if (points.size() > 1) {
          const double msTot = std::sqrt(double(prevMsErr) * prevMsErr + double(msErr) * msErr);
          points.back().addScatterer(Eigen::Vector2d::Zero(), getScatteringPrecision(prevTrk, msTot));
          lt.clearFast();
          if (dbgPoints) {
            auto dpIt = std::find_if(dbgPoints->rbegin(), dbgPoints->rend(), [](const DbgPoint& dp) { return !dp.isSamePoint(); });
            dpIt->flags |= DbgPoint::HasKink;
          }
        } else {
          ++gblStat.lastMSLost;
        }
      }
    }

    // wTrk is now in the measurment frame
    gbl::GblPoint newPoint(jacGBL);
    gbl::GblPoint& point = samePoint ? points.back() : newPoint;
    // global derivatives of the point (the vertex point has no alignable volume behind it), they also
    // serve to inject the misalignment
    PointGlobals globals;
    if (!frame.isVertex()) {
      globals = buildPointGlobals(frame, wTrk, contributingVolumes);
    }
    // measurement
    const auto& cluster = frame.cluster;
    Eigen::Vector2d res = Eigen::Vector2d::Zero();
    Eigen::Matrix2d prec = Eigen::Matrix2d::Zero();
    const bool addMeas = !(skipFirstMeas && points.empty());
    if (addMeas) {
      res << cluster.getY() - wTrk.getY(), cluster.getZ() - wTrk.getZ();

      // here we can apply some misalignment on the measurment
      if (mMisalignment && !frame.isVertex() && !applyMisalignment(res, frame, wTrk, itsGID, globals)) {
        return false;
      }
      if (!getMeasurementPrecision(cluster, prec)) {
        LOGP(warn, "Abandon track {}: non-positive covariance of the point {}", resTrack.gid.asString(), frame.asString());
        return false;
      }
      // measured directly in the tracking frame (identity projection); GBL diagonalizes the precision
      // matrix and transforms the residuals and the global derivatives accordingly
      point.addMeasurement(res, prec);
      auto& meas = resTrack.points.emplace_back();
      meas.dy = res[0];
      meas.dz = res[1];
      meas.sig2y = cluster.getSigmaY2();
      meas.sig2z = cluster.getSigmaZ2();
      meas.z = wTrk.getZ();
      meas.phi = wTrk.getPhi();
      o2::math_utils::bringTo02Pid(meas.phi);
    }
    const bool hasScatterer = !samePoint && msErr > mParams->minMS && ip < ipLast;
    if (hasScatterer) {
      // the material crossed since the previous point is lumped into a thin scatterer at this one
      point.addScatterer(Eigen::Vector2d::Zero(), getScatteringPrecision(wTrk, msErr));
      lt.clearFast(); // clear if accounted
    }

    if (!frame.isVertex()) {
      point.addGlobals(globals.labels, globals.der);
    } else if (addMeas) {
      // Per-track PV constraint: the track passes through the true vertex V, measured (i) by the
      // refitted vertex with its fit covariance, added above, and (ii) by the mean vertex mu with the
      // luminous region covariance, V ~ N(mu, Sigma_lumi). Integrating V out, the information on mu
      // comes from (V_refit - mu) ~ N(0, Sigma_fit + Sigma_lumi). A correction of mu is applied to
      // the refitted vertex too (refitVtxFollowsMV), otherwise it anchors the frame of the starting
      // geometry. Its globals must be added before the prior: they go to the last measurement.
      const auto trans = computeVertexTransformation(resTrack);
      if (mParams->refitVtxFollowsMV) {
        addMeanVertexDerivatives(resTrack, point, trans);
      }
      if (mvPriorCovScale > 0.) {
        addMeanVertexPrior(resTrack, trans, point, mvPriorCovScale);
      }
    }

    if (mOutOpt[o2::align::OutputOpt::VerboseGBL]) {
      static Eigen::IOFormat fmt(4, 0, ", ", "\n", "[", "]");
      LOGP(info, "WORKING-POINT {}", ip);
      LOGP(info, "Track: {}", wTrk.asString());
      LOGP(info, "FrameInfo: {}", frame.asString());
      std::cout << "jacALICE:\n"
                << jacALICE.format(fmt) << '\n';
      std::cout << "jacGBL:\n"
                << jacGBL.format(fmt) << '\n';
      LOGP(info, "residual: dy={} dz={}", res[0], res[1]);
      LOGP(info, "precision: precYY={} precYZ={} precZZ={}", prec(0, 0), prec(0, 1), prec(1, 1));
      point.printPoint(5);
    }
    if (dbgPoints) {
      auto& dp = dbgPoints->emplace_back();
      dp.det = frame.detIdx;
      dp.sens = frame.isVertex() ? -1 : frame.label.id();
      dp.lr = frame.lr;
      dp.x = frame.x;
      dp.alpha = frame.alpha;
      dp.snp = wTrk.getSnp();
      dp.flags = (addMeas ? DbgPoint::HasMeas : 0) | (hasScatterer ? DbgPoint::HasKink : 0) | (frame.isVertex() ? DbgPoint::IsVertex : 0) | (frame.isITSOverlap() ? DbgPoint::ITSOverlap : 0) | (samePoint ? DbgPoint::SamePoint : 0);
      if (addMeas) {
        dp.y = cluster.getY();
        dp.z = cluster.getZ();
        dp.sigY = std::sqrt(cluster.getSigmaY2());
        dp.sigZ = std::sqrt(cluster.getSigmaZ2());
        dp.sigYZ = cluster.getSigmaYZ();
        dp.dyPre = res[0];
        dp.dzPre = res[1];
      }
    }
    if (!samePoint) {
      points.push_back(point);
      prevMsErr = hasScatterer ? msErr : 0.f;
      prevTrk = wTrk;
    }
    if (refLin) { // displace the reference to the measurement, as done in the KF refit
      refLin->setY(cluster.getY());
      refLin->setZ(cluster.getZ());
    }
  }
  if (pathX2X0 >= 0.) {
    ++gblStat.nPathX2X0;
    gblStat.pathX2X0Sum += mMSLogX2X0;
  }
  return true;
}

// Fit the constructed trajectory, account the statistics and store it for the Mille output.
// kfChi2Ndf (if >0) is the chi2/ndf of the KF refit of the same data, used for diagnostics only.
// On success the fit result is put to fitOut.
bool AlignmentSpec::fitGBLTrajectory(gbl::GblTrajectory& traj, float kfChi2Ndf, std::vector<gbl::GblTrajectory>& gblTraj, FitInfo& fitOut, GBLStat& gblStat, bool* fitDone)
{
  if (fitDone) {
    *fitDone = false;
  }
  const bool multiTrack = &gblStat == &mGBLStatVertex;
  auto& nTried = multiTrack ? mProcessingStats.nGBLFitMulti : mProcessingStats.nGBLFitSingle;
  auto& nFailed = multiTrack ? mProcessingStats.nGBLFitMultiFail : mProcessingStats.nGBLFitSingleFail;
  ++nTried;
  if (!traj.isValid()) {
    ++gblStat.construct;
    ++nFailed;
    return false;
  }
  double chi2 = NAN, lostWeight = NAN;
  int ndf = 0;
  if (auto ierr = traj.fit(chi2, ndf, lostWeight); ierr) {
    ++gblStat.fitFail;
    ++nFailed;
    if (mOutOpt[o2::align::OutputOpt::VerboseGBL]) {
      LOGP(error, "GBL fit failed with ierr={}", ierr);
      traj.printTrajectory(5);
    }
    return false;
  }
  if (mOutOpt[o2::align::OutputOpt::VerboseGBL]) {
    LOGP(info, "GBL FIT chi2 {} ndf {}", chi2, ndf);
    traj.printTrajectory(5);
  }
  if (fitDone && ndf) {
    *fitDone = true;
    fitOut = {.chi2Ndf = (float)(chi2 / ndf), .chi2 = (float)chi2, .ndf = ndf};
  }
  if (!ndf || chi2 / ndf > mParams->maxChi2Ndf) {
    ++nFailed;
    if (gblStat.chi2Rej++ < 10) {
      LOGP(debug, "GBL fit exceeded red chi2 {} (ndf {})", ndf ? chi2 / ndf : -1., ndf);
      if (kfChi2Ndf > 0 && std::abs(kfChi2Ndf - 1) < 0.02) {
        LOGP(debug, "\tGBL is far away from good KF fit!!!!");
      }
    }
    return false;
  }
  ++gblStat.fit;
  gblStat.chi2Sum += chi2;
  gblStat.lostWeightSum += lostWeight;
  gblStat.ndfSum += ndf;
  if (mOutOpt[o2::align::OutputOpt::MilleData]) {
    gblTraj.push_back(traj);
  }
  fitOut = {.chi2Ndf = (float)(chi2 / ndf), .chi2 = (float)chi2, .ndf = ndf};
  return true;
}

// Build and fit the GBL trajectory of a single refitted track, accounting its frames from the
// ipStart slot outward. The GBL fit result is stored in resTrack.gblFit.
bool AlignmentSpec::buildGBLTrack(Track& resTrack, int ipStart, std::vector<gbl::GblTrajectory>& gblTraj, double mvPriorCovScale)
{
  std::vector<gbl::GblPoint> points;
  std::vector<Volume*> contributingVolumes;
  std::vector<DbgPoint> dbgPoints;
  const bool debug = selectForDebug();
  if (!fillGBLPoints(resTrack, ipStart, false, points, contributingVolumes, mGBLStatSingle, mvPriorCovScale, debug ? &dbgPoints : nullptr)) {
    return false;
  }
  if (points.size() < mParams->minGBLPoints) {
    ++mGBLStatSingle.construct;
    return false;
  }
  gbl::GblTrajectory traj(points, !mFieldOFF); // no curvature w/o field
  bool fitDone = false;
  FitInfo fit{};
  const bool accepted = fitGBLTrajectory(traj, resTrack.kfFit.chi2Ndf, gblTraj, fit, mGBLStatSingle, &fitDone);
  if (debug && fitDone) {
    std::array<float, 5> refCorr{};
    fillDbgFitResults(traj, 1, points, dbgPoints, refCorr);
    writeDbgTrack(resTrack, false, accepted, fit, std::move(dbgPoints), refCorr);
  }
  if (!accepted) {
    return false;
  }
  resTrack.gblFit = fit;
  for (auto* volume : contributingVolumes) {
    volume->incDataCounter();
  }
  countDetectorPoints(mProcessingStats, resTrack);
  return true;
}

// d(offsets at the vertex point) / d(vertex position): the vertex is displaced in the global frame
// at fixed track direction and momentum, hence the offsets of the track in the tracking frame of
// the vertex point change by the displacement rotated to this frame, corrected for the shift of the
// reference X along the track. The track state must be the one at the vertex point.
Eigen::MatrixXd AlignmentSpec::computeVertexTransformation(const Track& resTrack)
{
  double ca{0}, sa{0};
  o2::math_utils::sincosd(resTrack.info.front().alpha, sa, ca);
  const auto slopes = TrackSlopes::computeTrackSlopes(resTrack.track.getSnp(), resTrack.track.getTgl());
  Eigen::MatrixXd trans(2, 3);
  trans(0, 0) = -sa - slopes.dydx * ca; // dY / dVx
  trans(0, 1) = ca - slopes.dydx * sa;  // dY / dVy
  trans(0, 2) = 0.;                     // dY / dVz
  trans(1, 0) = -slopes.dzdx * ca;      // dZ / dVx
  trans(1, 1) = -slopes.dzdx * sa;      // dZ / dVy
  trans(1, 2) = 1.;                     // dZ / dVz
  return trans;
}

// Inner transformation of the iTrk-th of nTrk tracks of a composed trajectory w/o magnetic field. The
// geometric constraint (2 rows) would add a curvature per track, which is not defined at B=0, hence
// the kinematic constraint (5 rows, the full local parameters q/pt, snp, tgl, Y, Z at the vertex point)
// is used instead, with the external parameters being the vertex position followed by the (snp, tgl)
// of every track. The q/pt row is null, i.e. the curvature is fixed. vtxTrans is the
// d(Y,Z)/d(vertex) transformation from computeVertexTransformation.
Eigen::MatrixXd AlignmentSpec::makeZeroFieldInnerTransformation(const Eigen::MatrixXd& vtxTrans, int iTrk, int nTrk)
{
  Eigen::MatrixXd trans = Eigen::MatrixXd::Zero(5, 3 + 2 * nTrk);
  trans(1, 3 + 2 * iTrk) = 1.;     // snp of this track
  trans(2, 3 + 2 * iTrk + 1) = 1.; // tgl of this track
  trans.block(3, 0, 2, 3) = vtxTrans;
  return trans;
}

// Impose the prior on the vertex of the collision: it must agree with the mean interaction point
// within the sigmas of the luminous region. Being a property of the collision, the prior is
// accounted only once, as a measurement on the vertex point of a single track of the composed
// trajectory (adding it per track would multiply its weight by their number). In the per-track PV
// constraint mode it is added to every track, with the covariance scaled by covScale to compensate.
// The measurement carries the derivatives wrt the position of the mean vertex, which is a global
// alignment parameter (the dummy volume of the virtual PVT detector), unless it is kept fixed.
// trans is the d(local offsets)/d(vertex position) transformation of the hosting track, which is at
// the same time the derivative of the local position of the mean vertex wrt its global position.
void AlignmentSpec::addMeanVertexPrior(const Track& resTrack, const Eigen::MatrixXd& trans, gbl::GblPoint& vtxPoint, double covScale)
{
  const auto& frame = resTrack.info.front();
  double ca{0}, sa{0};
  o2::math_utils::sincosd(frame.alpha, sa, ca);
  const auto slopes = TrackSlopes::computeTrackSlopes(resTrack.track.getSnp(), resTrack.track.getTgl());
  const auto& mvPrior = mPVT->getMeanVertexPrior(); // frozen for the whole calibration slot
  // the true z of the collision is not known a priori; the track's own Z estimate at the vertex
  // point is used as a stand-in to evaluate the beam-line slope at the right place. The slopes are
  // tiny (mrad scale), so this is a negligible, 2nd-order approximation, the same way GBL always
  // linearizes around the seed trajectory rather than the (unknown) true state.
  const double zEst = resTrack.track.getZ();
  const double mvX = mvPrior.getXAtZ(zEst);
  const double mvY = mvPrior.getYAtZ(zEst);
  // the mean vertex in the tracking frame of the vertex point, brought to the plane of this point
  const double muX = mvX * ca + mvY * sa; // along the local X
  const double dX = muX - frame.x;
  const double muY = -mvX * sa + mvY * ca - slopes.dydx * dX;
  const double muZ = mvPrior.getZ() - slopes.dzdx * dX;
  Eigen::Vector2d res;
  res << muY - resTrack.track.getY(), muZ - resTrack.track.getZ();
  // covariance of the luminous region rotated to this frame: the transformation of the vertex
  // position to the local offsets is the same as for the common parameters of the trajectory. The
  // luminous-region spread is a property of a single collision's position only, not of the beam-line
  // slope (a property of the whole calibration slot), hence the position-only 3x3 covariance.
  Eigen::Matrix3d covGlo;
  covGlo << mvPrior.getSigmaX2(), mvPrior.getSigmaXY(), mvPrior.getSigmaXZ(),
    mvPrior.getSigmaXY(), mvPrior.getSigmaY2(), mvPrior.getSigmaYZ(),
    mvPrior.getSigmaXZ(), mvPrior.getSigmaYZ(), mvPrior.getSigmaZ2();
  const Eigen::Matrix2d cov = covScale * trans * covGlo * trans.transpose();
  if (cov.determinant() < 1e-16) {
    LOGP(warn, "Skipping the mean vertex prior: singular projected covariance of {}", mvPrior.asString());
    return;
  }
  vtxPoint.addMeasurement(res, Eigen::Matrix2d(cov.inverse()));
  addMeanVertexDerivatives(resTrack, vtxPoint, trans);
}

// Millepede expects the derivatives of the prediction, i.e. minus those of the residual. For a
// measurement which moves with the mean vertex position (the prior itself, or the refitted vertex
// of a single-track record following the correction of the mean vertex) it is the measurement which
// depends on the parameter: d(res)/d(MV) = +trans. GBL attaches the globals to the last measurement
// of the point, so this must be called right after the measurement they belong to. trans is the 2x3
// d(local offsets)/d(X,Y,Z of the vertex) transformation of the hosting track; the 2 extra columns
// for the beam-line slope SlopeX/SlopeY are trans's X/Y columns scaled by the z lever arm, since
// shifting the vertex position by slope*(z-Zref) has the same local effect as shifting X/Y directly
// by that same amount (see addMeanVertexPrior). Only the free DOFs (any subset of the 5, each
// independent) get a label and a column; a no-op if none of them is free.
void AlignmentSpec::addMeanVertexDerivatives(const Track& resTrack, gbl::GblPoint& vtxPoint, const Eigen::MatrixXd& trans)
{
  const auto& freeIdx = mPVT->getFreeDOFIndices();
  if (freeIdx.empty()) {
    return;
  }
  const double dz = resTrack.track.getZ() - mPVT->getMeanVertexPrior().getZ();
  Eigen::MatrixXd calibTrans(2, MeanVertexDOFSet::NDOF);
  calibTrans.block(0, MeanVertexDOFSet::X, 2, 3) = trans;
  calibTrans.col(MeanVertexDOFSet::SlopeX) = dz * trans.col(MeanVertexDOFSet::X);
  calibTrans.col(MeanVertexDOFSet::SlopeY) = dz * trans.col(MeanVertexDOFSet::Y);
  Eigen::MatrixXd sub(2, freeIdx.size());
  for (size_t k = 0; k < freeIdx.size(); ++k) {
    sub.col(k) = calibTrans.col(freeIdx[k]);
  }
  vtxPoint.addGlobals(mPVT->getFreeDOFLabels(), Eigen::MatrixXd(-sub));
}

// Build and fit a single composed GBL trajectory for all tracks of one collision, with the 3
// coordinates of their common vertex as parameters shared by all of them: the vertex constraint is
// then exact by parameterization, while every track keeps its own curvature and scattering
// parameters. Follows the GBL composed trajectory with geometric constraint (GBL exampleComposedGeo).
// W/o magnetic field the kinematic constraint w/o curvature is used, see makeZeroFieldInnerTransformation.
// Every contributor must carry the vertex point in its info[0] slot, with its track state there,
// as left by Track::updateWithVertex.
size_t AlignmentSpec::buildGBLVertex(const std::vector<Track*>& contributors, std::vector<gbl::GblTrajectory>& gblTraj, double mvPriorCovScale)
{
  std::vector<std::pair<std::vector<gbl::GblPoint>, Eigen::MatrixXd>> pointsAndTrans;
  std::vector<Track*> used;
  std::vector<std::vector<Volume*>> volumesByTrack;
  std::vector<std::vector<DbgPoint>> dbgByTrack; // debug records, empty for the tracks not selected for it
  pointsAndTrans.reserve(contributors.size());
  used.reserve(contributors.size());
  volumesByTrack.reserve(contributors.size());
  for (auto* trc : contributors) {
    std::vector<gbl::GblPoint> points;
    std::vector<Volume*> contributingVolumes;
    std::vector<DbgPoint> dbgPoints;
    const bool debug = selectForDebug();
    // the vertex point is the 1st point of every sub-trajectory and carries no measurement of its
    // own: the common vertex position enters via the inner transformation below
    if (!fillGBLPoints(*trc, 0, true, points, contributingVolumes, mGBLStatVertex, 0., debug ? &dbgPoints : nullptr) || points.size() < 3) {
      continue;
    }
    Eigen::MatrixXd innerTrans = computeVertexTransformation(*trc);
    if (used.empty()) { // impose the prior on the vertex of this collision
      addMeanVertexPrior(*trc, innerTrans, points.front(), mvPriorCovScale);
    }
    pointsAndTrans.emplace_back(std::move(points), std::move(innerTrans));
    used.push_back(trc);
    volumesByTrack.push_back(std::move(contributingVolumes));
    dbgByTrack.push_back(std::move(dbgPoints));
  }
  if (used.size() < 2) { // a single track does not define the common vertex
    return 0;
  }
  if (mFieldOFF) { // the number of the external parameters depends on the number of tracks
    for (size_t i = 0; i < pointsAndTrans.size(); i++) {
      pointsAndTrans[i].second = makeZeroFieldInnerTransformation(pointsAndTrans[i].second, (int)i, (int)pointsAndTrans.size());
    }
  }
  gbl::GblTrajectory traj(pointsAndTrans);
  FitInfo fit{};
  bool fitDone = false;
  bool res = fitGBLTrajectory(traj, -1.f, gblTraj, fit, mGBLStatVertex, &fitDone);
  if (fitDone) {
    unsigned int firstLabel = 1; // the labels of the points continue through the components of the composed trajectory
    for (size_t i = 0; i < used.size(); ++i) {
      if (!dbgByTrack[i].empty()) {
        std::array<float, 5> refCorr{};
        fillDbgFitResults(traj, firstLabel, pointsAndTrans[i].first, dbgByTrack[i], refCorr);
        writeDbgTrack(*used[i], true, res, fit, std::move(dbgByTrack[i]), refCorr);
      }
      firstLabel += pointsAndTrans[i].first.size();
    }
  }
  if (mParams->verbose > 0) {
    LOGP(info, "GBL vertex fit of {} tracks (out of {}): chi2Ndf={} chi2={} ndf={} -> {}",
         used.size(), contributors.size(), fit.chi2Ndf, fit.chi2, fit.ndf, res ? "success" : "failure");
  }
  if (!res) {
    return 0;
  }
  for (size_t iTrack = 0; iTrack < used.size(); ++iTrack) {
    used[iTrack]->gblFit = fit;
    countDetectorPoints(mProcessingStats, *used[iTrack]);
    for (auto* volume : volumesByTrack[iTrack]) {
      volume->incDataCounter();
    }
  }
  return used.size();
}

// Random selection of the track for the debug output, see Params::debugTracksFraction
bool AlignmentSpec::selectForDebug()
{
  const float frac = mParams->debugTracksFraction;
  if (!mDBGOut || frac <= 0.f) {
    return false;
  }
  return frac >= 1.f || std::uniform_real_distribution<float>(0.f, 1.f)(mDbgRng) < frac;
}

// Add to the debug points the results of the GBL fit: the residuals wrt the fitted track (measurement
// minus track: the prefit residual minus the fitted correction of the offsets of the local parameters,
// which are (q/p, 2 slopes, 2 offsets), the unbiased residuals, and the kinks.
// The unbiased (leave-one-out) residual follows from the biased one exactly, the fit being linear:
// with V the measurement covariance and C the fitted covariance of the offsets at the point,
// r_unb = V (V - C)^-1 r_fit, with covariance V (V - C)^-1 V (= V + covariance of the fit without the point).
// The kinks are read with getScatResults, which GBL gives in the diagonalised basis of the scatterer,
// rotated back with the transformation stored in the point.
// GBL labels the points of the trajectory consecutively from 1, firstLabel is the label of points[0].
// refCorr: the fitted correction of the local parameters at points[0], the reference point, in the GBL order
// (q/p with field (useCurvQP; writeDbgTrack converts it to q/pt), snp, tgl, Y, Z); zero if not available.
void AlignmentSpec::fillDbgFitResults(gbl::GblTrajectory& traj, unsigned int firstLabel, std::vector<gbl::GblPoint>& points, std::vector<DbgPoint>& dbgPoints, std::array<float, 5>& refCorr) const
{
  const auto nGBLPoints = std::count_if(dbgPoints.begin(), dbgPoints.end(), [](const DbgPoint& dp) { return !dp.isSamePoint(); });
  if (points.size() != static_cast<size_t>(nGBLPoints)) {
    LOGP(error, "Debug points ({}) and GBL points ({}) are out of sync", nGBLPoints, points.size());
    return;
  }
  Eigen::VectorXd par, res(2), measErr(2), resErr(2), downW(2);
  Eigen::MatrixXd cov, trans;
  refCorr.fill(0.f);
  if (!traj.getResults(firstLabel, par, cov) && par.size() >= 5) {
    for (int i = 0; i < 5; ++i) {
      refCorr[i] = static_cast<float>(par[i]);
    }
  }
  size_t iGBL = 0; // a debug point with SamePoint is a further measurement on the GBL point of the previous one
  for (size_t i = 0; i < dbgPoints.size(); ++i) {
    auto& dp = dbgPoints[i];
    if (i > 0 && !dp.isSamePoint()) {
      ++iGBL;
    }
    const unsigned int label = firstLabel + iGBL;
    if (dp.hasMeas() && !traj.getResults(label, par, cov)) {
      dp.dyFit = dp.dyPre - par[3];
      dp.dzFit = dp.dzPre - par[4];
      Eigen::Matrix2d measCov;
      measCov << dp.sigY * dp.sigY, dp.sigYZ, dp.sigYZ, dp.sigZ * dp.sigZ;
      const Eigen::Matrix2d resCov = measCov - cov.block<2, 2>(3, 3); // covariance of the biased residual
      if (measCov.determinant() > 0. && resCov.determinant() > 0.) {
        const Eigen::Matrix2d toUnb = measCov * resCov.inverse();
        const Eigen::Vector2d unb = toUnb * Eigen::Vector2d(dp.dyFit, dp.dzFit);
        const Eigen::Matrix2d unbCov = toUnb * measCov;
        dp.dyUnb = unb[0];
        dp.dzUnb = unb[1];
        dp.sigYUnb = std::sqrt(unbCov(0, 0));
        dp.sigZUnb = std::sqrt(unbCov(1, 1));
      }
    }
    unsigned int nData = 0;
    if (dp.hasKink() && !traj.getScatResults(label, nData, res, measErr, resErr, downW) && nData == 2) {
      points[iGBL].getScatTransformation(trans);
      const Eigen::Vector2d kink = -(trans.transpose() * res.head<2>()); // GBL gives measured (0) minus fitted kink
      dp.kinkY = kink[0];
      dp.kinkZ = kink[1];
      dp.pullKinkY = resErr[0] > 0. ? -res[0] / resErr[0] : 0.f; // in the diagonal basis
      dp.pullKinkZ = resErr[1] > 0. ? -res[1] / resErr[1] : 0.f;
    }
  }
}

void AlignmentSpec::writeDbgTrack(const Track& resTrack, bool composed, bool accepted, const FitInfo& fit, std::vector<DbgPoint>&& dbgPoints, const std::array<float, 5>& refCorr)
{
  DbgTrack dt;
  // the reference point: the state at the innermost point
  const auto& trk = resTrack.track;
  dt.setX(trk.getX());
  dt.setAlpha(trk.getAlpha());
  for (int i = 0; i < o2::track::kNParams; ++i) {
    dt.setParam(trk.getParam(i), i);
  }
  dt.setAbsCharge(trk.getAbsCharge());
  dt.setPID(trk.getPID());
  dt.gid = resTrack.gid;
  dt.kfFit = resTrack.kfFit; // the KF refit sets only the chi2: ndf = number of measured coordinates (the vertex point included) - 5 parameters
  int nMeasured = 0;
  for (int i = 0; i < (int)resTrack.info.size(); ++i) {
    if (resTrack.info[i].isValid() && (resTrack.kfLastFrame < 0 || i <= resTrack.kfLastFrame)) {
      nMeasured += 2;
    }
  }
  dt.kfFit.ndf = std::max(nMeasured - 5, 0);
  dt.kfFit.chi2Ndf = dt.kfFit.ndf > 0 ? dt.kfFit.chi2 / dt.kfFit.ndf : -1.f;
  dt.gblFit = fit;
  dt.accepted = accepted;
  dt.composed = composed;
  dt.bz = o2::base::PropagatorD::Instance()->getNominalBz();
  dt.tfCounter = mTimeInfo.tfCounter;
  dt.firstTForbit = mTimeInfo.firstTForbit;
  dt.runNumber = mTimeInfo.runNumber;
  auto toFloat = [](const o2::track::TrackParD& src, o2::track::TrackPar& dst) {
    dst.setX(src.getX());
    dst.setAlpha(src.getAlpha());
    for (int i = 0; i < o2::track::kNParams; ++i) {
      dst.setParam(src.getParam(i), i);
    }
    dst.setAbsCharge(src.getAbsCharge());
    dst.setPID(src.getPID());
  };
  toFloat(resTrack.inputPar, dt.inputPar);
  toFloat(resTrack.kfInnerPar, dt.kfInnerPar);
  std::copy(refCorr.begin(), refCorr.end(), dt.gblRefCorr);
  if (useCurvQP()) { // GBL's curvature parameter is q/p: the q/pt correction from those of q/p and tgl at the reference state
    dt.gblRefCorr[0] = static_cast<float>(toQ2PtCorrection(refCorr[0], refCorr[2], trk.getQ2Pt(), trk.getTgl()));
  }
  dt.points = std::move(dbgPoints);
  (*mDBGOut) << "gbltrack"
             << "t=" << dt
             << "\n";
}

// The misalignment is injected as a shift of the measured residual, with the sign of the derivatives
// of the prediction: res += d(pred)/d(DOF) * value, so that a consistent fit returns the injected values.
// The derivatives are those of the fit itself (PointGlobals): the rigid-body DOFs of the leaf and all
// its ancestors and the calibration DOFs of the parent of the leaf, no Z shift where Z is not measured.
bool AlignmentSpec::applyMisalignment(Eigen::Vector2d& res, const FrameInfoExt& frame, const TrackD& wTrk, GTrackID itsGID, const PointGlobals& globals)
{
  const Eigen::Vector2d resOrig = res;
  for (size_t k = 0; k < globals.labels.size(); ++k) {
    if (const double val = mMisalignment->getLinearValue(static_cast<uint32_t>(globals.labels[k])); val != 0.) {
      res += globals.der.col(k) * val;
    }
  }
  const auto* leaf = mChip2Hiearchy.at(frame.label); // the same volume as in buildPointGlobals
  if (const auto* exact = mMisalignment->getExact(leaf->getParent())) {
    if (!applyExactMisalignment(res, frame, wTrk, itsGID, *leaf->getParent(), *exact)) {
      return false;
    }
  }

  if (mOutOpt[o2::align::OutputOpt::MisRes] && mDBGOut && res != resOrig) {
    (*mDBGOut) << "mis"
               << "dy=" << res[0]
               << "dz=" << res[1]
               << "ddy=" << (res[0] - resOrig[0])
               << "ddz=" << (res[1] - resOrig[1])
               << "det=" << static_cast<int>(leaf->getLabel().det())
               << "sens=" << leaf->getSensorId()
               << "z=" << frame.cluster.getZ()
               << "phi=" << frame.alpha
               << "\n";
  }
  return true;
}

// Non-linear deformation of an ITS3 half barrel (see MisalignmentConfig, "model": "exact"):
//  - Legendre: the radial deformation seen along the true (MC) trajectory, its shift can push the
//    measurement outside of the ITS3 acceptance
//  - in-extensional: the displacement field u(phi,z) = (u_phi, u_z, u_r),
//    dy = -u_phi + y' * u_r,  dz = -u_z + z' * u_r
bool AlignmentSpec::applyExactMisalignment(Eigen::Vector2d& res, const FrameInfoExt& frame, const TrackD& wTrk, GTrackID itsGID, const Volume& halfBarrel, const SensorMisalignment& model)
{
  const int sensorID = halfBarrel.getSensorId();
  const MisalignmentFrame misFrame{
    .sensorID = sensorID,
    .layerID = sensorID / 2,
    .x = frame.x,
    .alpha = frame.alpha,
    .z = frame.cluster.getZ()};

  if (model.hasLegendre) { // the load has checked that the MC is available
    const auto prop = o2::base::PropagatorD::Instance();

    // ITSAB indices refer to a different label array; this model needs a standalone ITS track.
    if (!itsGID.isIndexSet() || itsGID.getSource() != GTrackID::ITS) {
      return false;
    }
    const auto labels = mRecoData->getITSTracksMCLabels();
    const auto index = static_cast<size_t>(itsGID.getIndex());
    if (index >= labels.size()) {
      return false;
    }
    const auto& lbl = labels[index];
    if (!lbl.isValid() || !lbl.isCorrect()) {
      return false;
    }
    if (!mcReader || !mcReader->isInitialized()) {
      return false;
    }
    const auto source = static_cast<size_t>(lbl.getSourceID());
    const auto event = static_cast<size_t>(lbl.getEventID());
    if (source >= mcReader->getNSources() || event >= mcReader->getNEvents(source)) {
      return false;
    }
    const auto mcTrk = mcReader->getTrack(lbl);
    if (!mcTrk) {
      return false;
    }
    std::array<double, 3> xyz{mcTrk->GetStartVertexCoordinatesX(), mcTrk->GetStartVertexCoordinatesY(), mcTrk->GetStartVertexCoordinatesZ()};
    std::array<double, 3> pxyz{mcTrk->GetStartVertexMomentumX(), mcTrk->GetStartVertexMomentumY(), mcTrk->GetStartVertexMomentumZ()};
    TParticlePDG* pPDG = TDatabasePDG::Instance()->GetParticle(mcTrk->GetPdgCode());
    if (!pPDG) {
      return false;
    }
    o2::track::TrackParD mcPar(xyz, pxyz, TMath::Nint(pPDG->Charge() / 3), false);

    auto mcAtCl = mcPar;
    if (!mcAtCl.rotate(frame.alpha) || !prop->PropagateToXBxByBz(mcAtCl, frame.x)) {
      return false;
    }

    const auto shift = evaluateLegendreShift(model, misFrame, TrackSlopes::computeTrackSlopes(mcAtCl.getSnp(), mcAtCl.getTgl()));
    if (!shift.accepted) {
      return false;
    }
    res[0] += shift.dy;
    res[1] += shift.dz;
  }
  if (model.hasInextensional) {
    const auto shift = evaluateInextensionalShift(model, misFrame, TrackSlopes::computeTrackSlopes(wTrk.getSnp(), wTrk.getTgl()));
    res[0] += shift.dy;
    res[1] += shift.dz;
  }
  return true;
}

// Result of a closure test: the fit minus the control run (misAlgRefMilleRes: on real data the fit
// returns the true misalignment as well) minus the injected values. Labels absent from the fit count as 0.
std::map<uint32_t, double> AlignmentSpec::subtractInjected(const std::map<uint32_t, double>& fitted) const
{
  auto relative = fitted;
  if (!mParams->misAlgRefMilleRes.empty()) {
    for (const auto& [label, val] : Volume::readMillepedeResults(mParams->misAlgRefMilleRes)) {
      relative[label] -= val;
    }
  }
  for (const auto& [label, val] : mMisalignment->getInjectedLabels()) {
    relative[label] -= val;
  }
  return relative;
}

namespace
{
// displacement statistics of a group of sensors (a detector branch, a layer)
struct ClosureGroup {
  std::string branch;
  int layer{-1};
  int n{0};
  double sumRes2{0.}, maxRes{0.}, sumInj2{0.}, sumResRot2{0.}, sumInjRot2{0.}; // |d|^2 in um^2, rotations in urad^2
};
} // namespace

// Sensor-level closure: per detector branch and layer, the displacement of the sensors produced by the
// subtracted result (what the fit got wrong) against the one of the injection. At the level of the
// volumes the result is ambiguous when a DOF is free at several nested levels (the automatic
// mean-of-children constraint moves a part of the injection to the parent), at the level of the
// sensors it is not. See doc/MisalignmentTest.md.
void AlignmentSpec::writeClosureReport(const std::map<uint32_t, double>& relative) const
{
  constexpr double CmToUm = 1e4, RadToUrad = 1e6;
  const auto norm = [](const std::array<double, 3>& v) { return std::sqrt((v[0] * v[0]) + (v[1] * v[1]) + (v[2] * v[2])); };
  const auto resid = computeSensorDisplacements(mHierarchy.get(), relative);
  const auto inj = computeSensorDisplacements(mHierarchy.get(), mMisalignment->getInjectedLabels());

  std::map<std::pair<std::string, int>, ClosureGroup> groups;
  for (size_t i = 0; i < resid.size(); ++i) {
    auto& g = groups[{resid[i].top->getSymName(), resid[i].layer}];
    g.branch = resid[i].top->getSymName();
    g.layer = resid[i].layer;
    ++g.n;
    const double dRes = norm(resid[i].d) * CmToUm, dInj = norm(inj[i].d) * CmToUm;
    g.sumRes2 += dRes * dRes;
    g.maxRes = std::max(g.maxRes, dRes);
    g.sumInj2 += dInj * dInj;
    g.sumResRot2 += std::pow(norm(resid[i].w) * RadToUrad, 2);
    g.sumInjRot2 += std::pow(norm(inj[i].w) * RadToUrad, 2);
  }
  auto jsonOut = nlohmann::json::array();
  LOGP(info, "Closure at the sensor level (displacement of the sensor centres, residual = fit - reference - injected):");
  LOGP(info, "  {:<12s} {:>5s} {:>7s} {:>12s} {:>12s} {:>12s} {:>14s} {:>14s}", "branch", "layer", "Nsens", "res.rms[um]", "res.max[um]", "inj.rms[um]", "res.rot[urad]", "inj.rot[urad]");
  for (const auto& [key, g] : groups) {
    const double rms = std::sqrt(g.sumRes2 / g.n), injRms = std::sqrt(g.sumInj2 / g.n), rotRms = std::sqrt(g.sumResRot2 / g.n), injRot = std::sqrt(g.sumInjRot2 / g.n);
    if (rms == 0. && injRms == 0. && rotRms == 0. && injRot == 0.) {
      continue; // nothing fitted nor injected there
    }
    LOGP(info, "  {:<12s} {:>5d} {:>7d} {:>12.3f} {:>12.3f} {:>12.3f} {:>14.3f} {:>14.3f}", g.branch, g.layer, g.n, rms, g.maxRes, injRms, rotRms, injRot);
    jsonOut.push_back({{"branch", g.branch}, {"layer", g.layer}, {"nSensors", g.n}, {"residualRmsUm", rms}, {"residualMaxUm", g.maxRes}, {"injectedRmsUm", injRms}, {"residualRotRmsUrad", rotRms}, {"injectedRotRmsUrad", injRot}});
  }
  std::ofstream fout(mParams->closureOutJson);
  if (!fout.is_open()) {
    LOGP(fatal, "Cannot open output file: {}", mParams->closureOutJson);
  }
  fout << jsonOut.dump(2) << '\n';
  LOGP(info, "Wrote the closure summary to {}", mParams->closureOutJson);
}

// For every attached detector with a geometry counterpart: read its initial alignment (the CCDB
// object the fit started from, given as DET:file in algParamsInitial), combine it with the fitted
// rigid-body corrections of its branch (Detector::MP2AlignParams) and write the result, in the CCDB
// format, to <DET>_<algParamsOutFile>. A detector without initial file is assumed to have been ideal.
// With OutputOpt::Regularize the common motion of the children is transferred to their parents
// before writing, see geomutils::transferChildrenCommonMotion.
void AlignmentSpec::writeAlignParams(const std::map<uint32_t, double>& labelToValue) const
{
  using AlgParVec = std::vector<o2::detectors::AlignParam>;

  std::optional<geomutils::ChildrenTransferConfig> regularize;
  if (mOutOpt[o2::align::OutputOpt::Regularize]) {
    regularize.emplace();
    if (!mParams->regularizeParents.empty()) {
      regularize->parents.emplace_back(mParams->regularizeParents);
    }
    regularize->minChildren = mParams->regularizeMinChildren;
  }
  for (const auto* det : mDetectors) {
    if (!det->getTopVolume() || det->getO2DetID() < 0) {
      continue; // branch discarded
    }
    auto result = det->MP2AlignParams(labelToValue, mParams->writeLocalAlignParams, regularize ? &*regularize : nullptr);
    if (result.empty()) {
      continue; // nothing to align, e.g. a detector made only of virtual volumes and never aligned
    }
    const auto outName = std::format("{}_{}", det->getDetName(), mParams->algParamsOutFile);
    TFile fout(outName.c_str(), "RECREATE");
    fout.WriteObjectAny(&result, "std::vector<o2::detectors::AlignParam>", "ccdb_object");
    LOGP(info, "Wrote {} AlignParam objects of {} to {}", result.size(), det->getDetName(), outName);
  }
}

void AlignmentSpec::endOfStream(EndOfStreamContext& /*ec*/)
{
  if (mDBGOut) {
    mDBGOut->Close();
    mDBGOut.reset();
  }
  if (!mOutOpt[o2::align::OutputOpt::ProcessData]) {
    // standalone MilleSteer/MilleRes/WeakModesDiag/WeakModesDiagIni/Regularize (run() only called
    // updateTimeDependentParams, which already triggered buildHierarchy() on its first, guaranteed
    // call): no track data is read, only millepede.res and the geometry/hierarchy already built are
    // needed, so this can wait until here, after any run() invocation (there is at most one, from the
    // NoInpDummyOutSpec companion).
    if (mOutOpt[o2::align::OutputOpt::MilleSteer] && mLane == 0) {
      // the typical use of a standalone MilleSteer is to try a more restricted dofConfigJson against
      // mille data already recorded with a wider-open one: there is no data pass of its own, so
      // stat-weighting can only come from a previous ProcessData run's saved counts (statInFile).
      // Needed not only when the global switch is on, but also when the dofConfigJson itself requests
      // stat weighting for some volume via an explicit "weightedMean" rule: that per-DOF override takes
      // effect regardless of the global switch, so without loading statInFile it would silently fall
      // back to an equal split (Volume::writeChildrenMeanConstraints has no counts to work with).
      const bool needStats = mParams->useStatWeightedMeanConstraints || mHierarchy->hasAnyWeightedMean();
      if (needStats && !mParams->statInFile.empty() && loadVolumeStatistics(mParams->statInFile)) {
        writeMilleSteerFiles(mParams->useStatWeightedMeanConstraints);
      } else {
        if (needStats) {
          LOGP(warn, "stat-weighted mean constraints requested (globally or via a 'weightedMean' rule) without ProcessData and without a usable statInFile: no data to weight by, writing the steering files with an equal-split fallback now");
        }
        writeMilleSteerFiles(mParams->useStatWeightedMeanConstraints);
      }
    }
    if (mOutOpt[o2::align::OutputOpt::MilleRes] || mOutOpt[o2::align::OutputOpt::WeakModesDiag]) {
      const auto fitted = Volume::readMillepedeResults(mParams->milleResFile);
      if (mOutOpt[o2::align::OutputOpt::MilleRes]) { // conversion of pede results to alignment and calibration objects
        if (!mParams->misAlgRefMilleRes.empty() && !mMisalignment) {
          LOGP(warn, "AlignParams.misAlgRefMilleRes is ignored without AlignParams.misAlgJson");
        }
        loadMeanVertexPriors(fitted);
        if (mMisalignment) { // closure test: the result is the one relative to the injection
          const auto relative = subtractInjected(fitted);
          Volume::writeMillepedeResults(mHierarchy.get(), relative, mParams->milleResOutJson);
          writeClosureReport(relative);
        } else {
          Volume::writeMillepedeResults(mHierarchy.get(), fitted, mParams->milleResOutJson);
        }
        if (!mParams->algParamsOutFile.empty()) { // the alignment is the absolute one
          writeAlignParams(fitted);
        }
      }
      if (mOutOpt[o2::align::OutputOpt::WeakModesDiag]) {
        diagnoseWeakModes(mHierarchy.get(), fitted, mParams->weakModesOutBase);
      }
    }
    if (mOutOpt[o2::align::OutputOpt::Regularize] && !mOutOpt[o2::align::OutputOpt::MilleRes]) { // standalone: regularize the initial (CCDB) alignment
      if (mParams->algParamsOutFile.empty()) {
        LOGP(error, "Regularize requested with empty AlignParams.algParamsOutFile, nothing is written");
      } else {
        writeAlignParams({});
      }
    }
    if (mOutOpt[o2::align::OutputOpt::WeakModesDiagIni]) { // standalone: weak modes of the initial (CCDB) alignment, no millepede.res needed
      diagnoseInitialAlignment(mHierarchy.get(), mDetectors, mParams->weakModesOutBase + "_initial");
    }
    return;
  }
  mMille.reset(); // flushes and closes the binary

  if (mOutOpt[o2::align::OutputOpt::MilleSteer] && mLane == 0) {
    // all per-volume track counts for this lane (Volume::getDataCounter) are now final. With several
    // DPL lanes, only lane 0's own counts are used (not summed with the other lanes'): since every DOF
    // weight is normalised within its own equation, a common scale across all contributors to that
    // equation cancels out, so lane 0 alone is already equivalent to the full dataset for this purpose.
    writeMilleSteerFiles(mParams->useStatWeightedMeanConstraints);
  }

  if (mHierarchy) {
    mHierarchy->traverse([this](Volume* volume) {
      const int label = static_cast<int>(volume->getLabel().raw(0));
      const std::string& name = volume->getSymName();
      mProcessingStats.nTrcByLabel[label] = volume->getDataCounter();
      mProcessingStats.labelToSymName[label] = name;
      mProcessingStats.symNameToLabel[name] = label;
    });
  }

  const auto statOutName = mNLanes > 1 ? fmt::format("{}_{}.root", mParams->statFile, mLane) : fmt::format("{}.root", mParams->statFile);
  TFile statOut(statOutName.c_str(), "RECREATE");
  if (statOut.IsZombie()) {
    LOGP(fatal, "Failed to create processing statistics file {}", statOutName);
  }
  statOut.WriteObject(&mProcessingStats, "ProcessingStats");
  LOGP(info, "Wrote processing statistics to {}", statOutName);
}

void AlignmentSpec::finaliseCCDB(ConcreteDataMatcher& matcher, void* obj)
{
  if (o2::base::GRPGeomHelper::instance().finaliseCCDB(matcher, obj)) {
    return;
  }
  if (matcher == ConcreteDataMatcher("ITS", "CLUSDICT", 0)) {
    LOG(info) << "its cluster dictionary updated";
    if (mITS) { // after the 1st TF the detector holds its own pointers
      mITS->setTopologyDictionaries((const o2::itsmft::TopologyDictionary*)obj, nullptr);
    }
    return;
  }
#ifdef ENABLE_UPGRADES
  if (matcher == ConcreteDataMatcher("IT3", "CLUSDICT", 0)) {
    LOG(info) << "it3 cluster dictionary updated";
    if (mITS) {
      mITS->setTopologyDictionaries(nullptr, (const o2::its3::TopologyDictionary*)obj);
    }
    return;
  }
#endif
  if (matcher == ConcreteDataMatcher("TRD", "CALVDRIFTEXB", 0)) {
    LOG(info) << "TRD CalVdriftExB updated";
    mTRD->setCalVdriftExB((const o2::trd::CalVdriftExB*)obj);
    return;
  }
  if (matcher == ConcreteDataMatcher("GLO", "MEANVERTEX", 0)) {
    mPVT->setMeanVertexCCDB(*(const o2::dataformats::MeanVertexObject*)obj);
    return;
  }
  if (mTPCVDriftHelper.accountCCDBInputs(matcher, obj)) {
    return;
  }
}

DataProcessorSpec getAlignmentSpec(GTrackID::mask_t srcTracks, GTrackID::mask_t detectors, const std::vector<DetID::mask_t>& detCombinations, bool cosmicsExt, bool useMC, bool withITS3, bool requestCTPLumi, o2::align::OutputEnum out, bool itsStag)
{
#ifndef ENABLE_UPGRADES
  if (withITS3) {
    LOGP(fatal, "ITS3 alignment requires ENABLE_UPGRADES");
  }
#endif
  auto dataRequest = std::make_shared<DataRequest>();
  dataRequest->setITSPerLayer(itsStag);
  std::shared_ptr<o2::base::GRPGeomRequest> ggRequest{nullptr};
  auto detMask = GTrackID::getSourcesDetectorsMask(detectors);

  if (out[o2::align::OutputOpt::ProcessData]) {
    if (cosmicsExt) {
      dataRequest->requestCosmicExtTracks(useMC);
    } else {
      dataRequest->requestTracks(srcTracks, useMC);
#ifdef ENABLE_UPGRADES
      if (withITS3) {
        dataRequest->requestIT3Clusters(useMC);
      } else
#endif
      {
        dataRequest->requestClusters(detectors, useMC);
      }
      if (requestCTPLumi) {
        dataRequest->inputs.emplace_back("lumiCTP", o2::header::gDataOriginCTP, "LUMICTP", 0, Lifetime::Timeframe);
      }
      dataRequest->requestPrimaryVertices(useMC);
      // the mean vertex is the prior of the primary vertex of every collision and the starting point
      // of the alignment of the virtual PVT detector
      dataRequest->inputs.emplace_back("meanvtx", "GLO", "MEANVERTEX", 0, Lifetime::Condition, ccdbParamSpec("GLO/Calib/MeanVertex", {}, 1));
    }
    if (detMask[DetID::TRD]) { // the tracklet transformation needs the drift velocity and ExB
      dataRequest->inputs.emplace_back("calvdexb", "TRD", "CALVDRIFTEXB", 0, Lifetime::Condition, ccdbParamSpec("TRD/Calib/CalVdriftExB"));
    }
    if (cosmicsExt && detMask[DetID::ITS]) {
      dataRequest->inputs.emplace_back("cldictITS", "ITS", "CLUSDICT", 0, Lifetime::Condition, ccdbParamSpec("ITS/Calib/ClusterDictionary"));
    }
    if (detMask[DetID::TPC] && !cosmicsExt) {
      // the cluster transformation: the maps are delivered per TF, the drift calibration they
      // account for is read from the CCDB just to be able to interpret the fitted drift correction
      o2::tpc::VDriftHelper::requestCCDBInputs(dataRequest->inputs);
      dataRequest->inputs.emplace_back("corrMap", o2::header::gDataOriginTPC, "TPCCORRMAP", 0, Lifetime::Timeframe);
    }
    ggRequest = std::make_shared<o2::base::GRPGeomRequest>(true,                              // orbitResetTime
                                                           false,                             // GRPECS=true
                                                           true,                              // GRPLHCIF
                                                           true,                              // GRPMagField
                                                           true,                              // askMatLUT
                                                           o2::base::GRPGeomRequest::Aligned, // geometry
                                                           dataRequest->inputs,               // inputs
                                                           true,                              // askOnce
                                                           true);                             // propagatorD
  } else {
    dataRequest->inputs.emplace_back("dummy", "GLO", "DUMMY_OUT", 0);
    ggRequest = std::make_shared<o2::base::GRPGeomRequest>(true,                                           // orbitResetTime
                                                           false,                                          // GRPECS=true
                                                           false,                                          // GRPLHCIF
                                                           true,                                           // GRPMagField
                                                           false,                                          // askMatLUT
                                                           o2::base::GRPGeomRequest::AlignmentsAndAligned, // aligned geometry + alignments
                                                           dataRequest->inputs,
                                                           true,                    // askOnce
                                                           false,                   // propagatorD
                                                           DetID::getNames(detMask) // alignmenst to load
    );
  }

  Options opts{
    {"nthreads", VariantType::Int, 1, {"number of threads"}},
  };

  return DataProcessorSpec{
    .name = "barrel-alignment",
    .inputs = dataRequest->inputs,
    .outputs = {},
    .algorithm = AlgorithmSpec{adaptFromTask<AlignmentSpec>(dataRequest, ggRequest, srcTracks, detMask, detCombinations, cosmicsExt, useMC, withITS3, out)},
    .options = opts};
}
} // namespace o2::align

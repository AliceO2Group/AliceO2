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

#include "DetectorsBase/Propagator.h"
#include "ITSMFTTracking/MathUtils.h"
#include "MathUtils/Cartesian.h"
#include "ReconstructionDataFormats/TrackUtils.h"
#include "O2Align/FwdTrackFit.h"
#include "O2Align/Detector.h"
#include "O2Align/Params.h"

namespace o2::align
{
namespace fwd
{
namespace
{
constexpr double MinTanl = 1e-2;   // the forward model is singular for the tracks parallel to the plane z = const
constexpr double MinBz = 1e-4;     // kG, below this the step is a straight line (the helix model divides by Bz)
constexpr double MinStepDZ = 1e-6; // cm, a shorter step is not done

/// multiple scattering in the covariance, theta0 in each of the 2 planes transverse to the track, see getKinkVariances.
/// The q/pt part follows from the change of tanl at fixed momentum (q/pt = q sqrt(1+tanl^2)/p), as in addMCSEffect, which
/// misses the q/pt-tanl correlation
void addMultipleScattering(TrackParCovFwd& trk, double theta0)
{
  auto cov = trk.getCovariances();
  const double t = trk.getTanl(), a = 1. + (t * t), th2 = theta0 * theta0, q = trk.getInvQPt();
  cov(2, 2) += th2 * a;
  cov(3, 3) += th2 * a * a;
  cov(4, 4) += th2 * t * t * q * q;
  cov(3, 4) += th2 * a * t * q;
  trk.setCovariances(cov);
}

/// mean energy loss in xrho (g/cm^2) of the crossed material, the direction of the motion is kept. The q/pt row of the
/// covariance is scaled with q/pt, the fluctuations are neglected.
bool correctForELoss(TrackParCovFwd& trk, double xrho, bool loss)
{
  if (xrho <= 0.) {
    return true;
  }
  const double p = trk.getP(), m = PionMass;
  const double e = std::sqrt((p * p) + (m * m));
  const double dE = o2::track::BetheBlochSolidOpt<double>(p / m) * xrho;
  const double eNew = loss ? e - dE : e + dE;
  if (eNew <= m * 1.0001) {
    return false; // stopped
  }
  const double scale = p / std::sqrt((eNew * eNew) - (m * m)); // q/pt ~ 1/p at fixed direction
  trk.setInvQPt(trk.getInvQPt() * scale);
  auto cov = trk.getCovariances();
  for (int i = 0; i < 4; ++i) {
    cov(i, 4) *= scale;
  }
  cov(4, 4) *= scale * scale;
  trk.setCovariances(cov);
  return true;
}

bool isUsable(const TrackParFwd& trk)
{
  const auto& par = trk.getParameters();
  for (int i = 0; i < 5; ++i) {
    if (!std::isfinite(par[i])) {
      return false;
    }
  }
  return std::abs(trk.getTanl()) > MinTanl;
}
} // namespace

double getBz(double x, double y, double z)
{
  return o2::base::PropagatorD::Instance()->getBz(o2::math_utils::Point3D<double>(x, y, z));
}

double getMSAngle(const TrackParFwd& trk, double x2x0)
{
  return x2x0 > 0. ? o2::its::math_utils::MSangle(PionMass, trk.getP(), x2x0) : 0.;
}

Eigen::Vector2d getKinkVariances(const TrackParFwd& trk, double theta0)
{
  const double a = 1. + (trk.getTanl() * trk.getTanl()), th2 = theta0 * theta0;
  return {th2 * a, th2 * a * a};
}

bool propagateToZ(TrackParCovFwd& trk, double zTo, bool withCov, bool withMaterial, int eLossSign, double* x2x0)
{
  if (x2x0) {
    *x2x0 = 0.;
  }
  const double dzTot = zTo - trk.getZ();
  if (std::abs(dzTot) < MinStepDZ) {
    trk.setZ(zTo);
    return true;
  }
  if (!isUsable(trk)) {
    return false;
  }
  const auto& params = Params::Instance();
  const int nSteps = std::max(1, static_cast<int>(std::ceil(std::abs(dzTot) / std::max(0.1f, params.maxStepMFT))));
  const double dzStep = dzTot / nSteps;
  const bool loss = eLossSign < 0 || (eLossSign == 0 && std::abs(zTo) > std::abs(trk.getZ()));
  auto prop = o2::base::PropagatorD::Instance();
  for (int iStep = 0; iStep < nSteps; ++iStep) {
    const double z0 = trk.getZ(), x0 = trk.getX(), y0 = trk.getY();
    const double zEnd = iStep == nSteps - 1 ? zTo : z0 + dzStep;
    const double dz = zEnd - z0;
    const auto slopes = getSlopes(trk);
    // the field at the middle of the step, on the straight line
    const double bz = getBz(x0 + (0.5 * dz * slopes.dydx), y0 + (0.5 * dz * slopes.dzdx), z0 + (0.5 * dz));
    const bool helix = std::abs(bz) > MinBz;
    if (withCov) {
      helix ? trk.propagateToZhelix(zEnd, bz) : trk.propagateToZlinear(zEnd);
    } else {
      helix ? trk.propagateParamToZhelix(zEnd, bz) : trk.propagateParamToZlinear(zEnd);
    }
    if (!isUsable(trk)) {
      return false;
    }
    if (withMaterial) {
      const o2::math_utils::Point3D<double> p0(x0, y0, z0), p1(trk.getX(), trk.getY(), zEnd);
      const auto mb = prop->getMatBudget(o2::base::PropagatorD::MatCorrType::USEMatCorrTGeo, p0, p1);
      if (mb.meanX2X0 > 0.f) {
        if (x2x0) {
          *x2x0 += mb.meanX2X0;
        }
        if (withCov) {
          addMultipleScattering(trk, getMSAngle(trk, mb.meanX2X0));
        }
        if (!correctForELoss(trk, mb.getXRho(), loss)) {
          return false;
        }
      }
    }
  }
  return true;
}

double getPredictedChi2(const TrackParCovFwd& trk, const o2::BaseCluster<float>& cl)
{
  const auto& c = trk.getCovariances();
  Eigen::Matrix2d cov;
  cov << cl.getSigmaY2() + c(0, 0), cl.getSigmaYZ() + c(0, 1), cl.getSigmaYZ() + c(0, 1), cl.getSigmaZ2() + c(1, 1);
  const Eigen::Vector2d res(cl.getY() - trk.getX(), cl.getZ() - trk.getY());
  const double det = cov.determinant();
  return det > 0. ? res.dot(cov.inverse() * res) : 1e9;
}

bool update(TrackParCovFwd& trk, const o2::BaseCluster<float>& cl, double* chi2)
{
  using SMatrix22Sym = ROOT::Math::SMatrix<double, 2, 2, ROOT::Math::MatRepSym<double, 2>>;
  using SMatrix52 = ROOT::Math::SMatrix<double, 5, 2>;
  using SMatrix55Sym = o2::track::SMatrix55Sym;
  using SVector2 = ROOT::Math::SVector<double, 2>;
  const auto& c = trk.getCovariances();
  SMatrix22Sym resCovInv; // covariance of the residual, inverted below
  resCovInv(0, 0) = cl.getSigmaY2() + c(0, 0);
  resCovInv(0, 1) = cl.getSigmaYZ() + c(0, 1);
  resCovInv(1, 1) = cl.getSigmaZ2() + c(1, 1);
  if (!resCovInv.Invert()) {
    return false;
  }
  SMatrix52 cHt; // C * H^T, H being the projection to the offsets x, y
  for (int i = 0; i < 5; ++i) {
    cHt(i, 0) = c(i, 0);
    cHt(i, 1) = c(i, 1);
  }
  const SVector2 res(cl.getY() - trk.getX(), cl.getZ() - trk.getY());
  const auto gain = cHt * resCovInv;
  auto par = trk.getParameters();
  par += gain * res;
  const SMatrix55Sym covNew = c - ROOT::Math::Similarity(cHt, resCovInv);
  const double chi2Upd = ROOT::Math::Similarity(res, resCovInv);
  trk.setParameters(par);
  trk.setCovariances(covNew);
  trk.setTrackChi2(trk.getTrackChi2() + chi2Upd);
  if (chi2) {
    *chi2 = chi2Upd;
  }
  return isUsable(trk);
}

void resetCovariance(TrackParCovFwd& trk)
{
  o2::track::SMatrix55Sym cov;
  const double tanl = trk.getTanl(), q2pt = trk.getInvQPt();
  cov(0, 0) = 1.;
  cov(1, 1) = 1.;
  cov(2, 2) = 1e-2;
  cov(3, 3) = std::max(1e-2, 1e-2 * tanl * tanl);
  cov(4, 4) = q2pt * q2pt;
  trk.setCovariances(cov);
}

void imposeMomentumB0(TrackParCovFwd& trk, double pt)
{
  const double eta = trk.getEta(); // y = eta for the pion
  const double mt = std::sqrt((pt * pt) + (PionMass * PionMass));
  const double pz = mt * std::sinh(eta);
  const double p = std::sqrt((pt * pt) + (pz * pz));
  trk.setInvQPt(std::sqrt(1. + (trk.getTanl() * trk.getTanl())) / p); // the measured direction is kept
}

Eigen::Matrix<double, 2, 3> getVertexTransformation(const TrackParFwd& trk)
{
  const auto slopes = getSlopes(trk);
  Eigen::Matrix<double, 2, 3> trans;
  trans << 1., 0., -slopes.dydx,
    0., 1., -slopes.dzdx;
  return trans;
}
} // namespace fwd

bool FwdTrack::fitTrack(int frameStart, int frameStop, bool reset, int eLossSign)
{
  const int nFrames = static_cast<int>(info.size());
  if (frameStart < 0 || frameStart >= nFrames || frameStop < 0 || frameStop >= nFrames) {
    return false;
  }
  auto trFit = track; // fit a copy: the seed must be preserved if the fit fails
  if (reset) {
    fwd::resetCovariance(trFit);
  }
  const int step = frameStart > frameStop ? -1 : 1;
  double chi2 = 0.;
  for (int i = frameStart; i != frameStop + step; i += step) {
    const auto& frame = info[i];
    if (!frame.isValid()) {
      continue;
    }
    double chi2Cl = 0.;
    if (!fwd::propagateToZ(trFit, frame.x, true, true, eLossSign) || !fwd::update(trFit, frame.cluster, &chi2Cl)) {
      return false;
    }
    chi2 += chi2Cl;
  }
  track = trFit;
  kfFit.chi2 = static_cast<float>(reset ? chi2 : kfFit.chi2 + chi2);
  return true;
}

namespace
{
Eigen::Matrix3d getVertexCovariance(const o2::dataformats::VertexBase& vtx)
{
  Eigen::Matrix3d cov;
  cov << vtx.getSigmaX2(), vtx.getSigmaXY(), vtx.getSigmaXZ(),
    vtx.getSigmaXY(), vtx.getSigmaY2(), vtx.getSigmaYZ(),
    vtx.getSigmaXZ(), vtx.getSigmaYZ(), vtx.getSigmaZ2();
  return cov;
}
} // namespace

bool FwdTrack::getVertexDCA(const o2::dataformats::VertexBase& vtx, float& dca, float& chi2, float* dcaX, float* dcaY) const
{
  auto trDCA = kfInnerPar;
  if (!fwd::propagateToZ(trDCA, vtx.getZ(), true, true)) {
    return false;
  }
  const auto trans = fwd::getVertexTransformation(trDCA);
  const auto& c = trDCA.getCovariances();
  Eigen::Matrix2d cov = trans * getVertexCovariance(vtx) * trans.transpose();
  cov(0, 0) += c(0, 0);
  cov(0, 1) += c(0, 1);
  cov(1, 0) += c(0, 1);
  cov(1, 1) += c(1, 1);
  const Eigen::Vector2d d(trDCA.getX() - vtx.getX(), trDCA.getY() - vtx.getY()); // global X, Y offset of the track at z_v wrt the vertex
  dca = static_cast<float>(d.norm());
  chi2 = cov.determinant() > 0. ? static_cast<float>(d.dot(cov.inverse() * d)) : 1e9f;
  if (dcaX) {
    *dcaX = static_cast<float>(d(0));
  }
  if (dcaY) {
    *dcaY = static_cast<float>(d(1));
  }
  return true;
}

bool FwdTrack::updateWithVertex(const o2::dataformats::VertexBase& vtx, double covScale)
{
  if (info.empty()) {
    return false;
  }
  auto& frame = info.front();       // the slot prebooked for the vertex point
  frame.lr = FrameInfoExt::Invalid; // flagged as valid only by a successful update
  track = kfInnerPar;
  auto trAtVtx = kfInnerPar; // the slopes at the vertex plane define the projection of the vertex covariance
  if (!fwd::propagateToZ(trAtVtx, vtx.getZ(), false, true)) {
    return false;
  }
  const auto trans = fwd::getVertexTransformation(trAtVtx);
  const Eigen::Matrix2d cov = trans * getVertexCovariance(vtx) * trans.transpose();
  frame.x = static_cast<float>(vtx.getZ());
  frame.alpha = 0.f;
  frame.detIdx = Detector::DetPVT;
  frame.label = {};
  const o2::BaseCluster<float> vtxPoint(-1, vtx.getZ(), vtx.getX(), vtx.getY(), static_cast<float>(cov(0, 0)), static_cast<float>(cov(1, 1)), static_cast<float>(cov(0, 1)));
  frame.cluster = o2::BaseCluster<float>(-1, vtx.getZ(), vtx.getX(), vtx.getY(), static_cast<float>(covScale * cov(0, 0)), static_cast<float>(covScale * cov(1, 1)), static_cast<float>(covScale * cov(0, 1)));
  frame.lr = FrameInfoExt::Vertex;
  const auto kfFitNoVtx = kfFit;
  const bool ok = fitTrack(0, 0);
  kfFit = kfFitNoVtx;       // the KF fit info stays that of the refit w/o vertex
  frame.cluster = vtxPoint; // the stored point keeps the true covariance
  if (!ok) {
    frame.lr = FrameInfoExt::Invalid;
    track = kfInnerPar;
    return false;
  }
  return true;
}

} // namespace o2::align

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

/// \file AlignmentSpecFwd.cxx
/// \brief the processing of the MFT (forward) tracks by AlignmentSpec, see doc/MFT.md

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#ifdef WITH_OPENMP
#include <omp.h>
#endif

#include "AlignmentSpecImpl.h"

namespace o2::align
{
namespace
{
/// derivative context of an MFT point in the forward tracking frame (X, Y, Z)_TRK = (z, x, y)_GLO of SensorMFT: the track offsets
/// are the global x, y at the z of the point, the slopes are dx/dz, dy/dz. snp and tgl have no meaning there and are not used by
/// the rigid-body DOFs.
DerivativeContext makeDerivativeContextFwd(const FrameInfoExt& frame, const TrackParFwd& trk)
{
  const auto slopes = fwd::getSlopes(trk);
  return {.detID = static_cast<int>(frame.label.det()),
          .volID = static_cast<int>(frame.label.id()),
          .measX = frame.x,
          .measAlpha = 0.,
          .measZ = frame.cluster.getZ(),
          .trkY = trk.getX(),
          .trkZ = trk.getY(),
          .snp = 0.,
          .tgl = 0.,
          .dydx = slopes.dydx,
          .dzdx = slopes.dzdx};
}

/// precision of the (phi, tanl) kinks of a scattering angle theta0
Eigen::Vector2d getScatteringPrecisionFwd(const TrackParFwd& trk, double theta0)
{
  const auto var = fwd::getKinkVariances(trk, theta0);
  return {1. / var[0], 1. / var[1]};
}

gbl::Vector5d getParamsFwd(const TrackParFwd& trk)
{
  const auto& par = trk.getParameters();
  return {par[0], par[1], par[2], par[3], par[4]};
}

void setParamsFwd(TrackParFwd& trk, const gbl::Vector5d& p)
{
  o2::track::SMatrix5 par;
  for (int i = 0; i < 5; ++i) {
    par[i] = p[i];
  }
  trk.setParameters(par);
}

/// a frame at the z of the previous point (the same plane): a further measurement of that point
bool isSameZ(double z1, double z2)
{
  constexpr double SamePointDZ = 1e-5;
  return std::abs(z1 - z2) < SamePointDZ;
}
} // namespace

void AlignmentSpec::processMFT(const std::vector<std::optional<PVertex>>& refitPVs, std::vector<gbl::GblTrajectory>& gblTraj)
{
  std::vector<FwdTrack> tracks;
  std::vector<std::vector<int>> candidates;
  collectMFTTracks(refitPVs, tracks, candidates);
  refitMFTTracks(tracks);
  assignMFTTracksToVertices(refitPVs, tracks, candidates);
  std::map<int, std::vector<FwdTrack*>> byVertex; // -1: no usable vertex
  for (auto& track : tracks) {
    if (track.isValid()) {
      byVertex[track.vtxRef].push_back(&track);
    }
  }
  for (auto& [ivref, vtxTracks] : byVertex) {
    buildMFTVertexTrajectories(ivref >= 0 ? &*refitPVs[ivref] : nullptr, vtxTracks, gblTraj);
  }
}

// The MFT tracks are attached to the vertices by time only, an ambiguous track to several of them: each track is booked once, with
// the list of the usable refitted vertices it is attached to. The vertices failing Params::PVZCut are ignored, as for the barrel
// tracks, the tracks attached to no vertex are discarded with Params::PVContributorsOnly.
void AlignmentSpec::collectMFTTracks(const std::vector<std::optional<PVertex>>& refitPVs, std::vector<FwdTrack>& tracks, std::vector<std::vector<int>>& candidates)
{
  tracks.clear();
  candidates.clear();
  const auto primVertices = mRecoData->getPrimaryVertices();
  const auto primVer2TRefs = mRecoData->getPrimaryVertexMatchedTrackRefs();
  const auto primVerGIs = mRecoData->getPrimaryVertexMatchedTracks();
  const int nvRefs = primVer2TRefs.size();
  std::unordered_map<int, int> slotOf; // MFT track index -> its slot in tracks, -1 if rejected
  for (int ivref = 0; ivref < nvRefs; ++ivref) {
    const bool isVertex = ivref < nvRefs - 1; // the last reference holds the tracks not attached to any vertex
    if (isVertex) {
      const auto zvAbs = std::abs(primVertices[ivref].getZ());
      if ((mParams->PVZCut > 0.f && zvAbs > mParams->PVZCut) || (mParams->PVZCut < 0.f && zvAbs < -mParams->PVZCut)) {
        continue;
      }
    } else if (mParams->PVContributorsOnly) {
      continue;
    }
    const auto& trackRef = primVer2TRefs[ivref];
    const int start = trackRef.getFirstEntryOfSource(GTrackID::MFT), end = start + trackRef.getEntriesOfSource(GTrackID::MFT);
    for (int ti = start; ti < end; ++ti) {
      const auto gid = primVerGIs[ti];
      const auto [it, isNew] = slotOf.try_emplace(static_cast<int>(gid.getIndex()), static_cast<int>(tracks.size()));
      if (isNew) {
        if (!mFieldOFF && mRecoData->getMFTTrack(gid).getP() < mParams->minPMFT) {
          it->second = -1;
          continue;
        }
        ++mProcessingStats.nMFTTrc;
        tracks.emplace_back().gid = gid;
        candidates.emplace_back();
      }
      if (it->second >= 0 && isVertex && refitPVs[ivref]) {
        candidates[it->second].push_back(ivref);
      }
    }
  }
}

// The KF refit of every track with the points prepared by DetectorMFT: an outward fit seeded by the reconstructed track at the
// innermost cluster, then an inward fit from the outward state at the outermost cluster with the reset covariance, giving the state
// at the innermost cluster (kfInnerPar). At B=0 the momentum of the seed is imposed (Params::meanPtB0MFT).
void AlignmentSpec::refitMFTTracks(std::vector<FwdTrack>& tracks)
{
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
  for (int itr = 0; itr < static_cast<int>(tracks.size()); ++itr) {
    auto& track = tracks[itr];
    const GTrackID gid = track.gid;
    if (!mMFT->prepareFwdTrack(mRecoData, gid, track)) {
      track.invalidate();
      continue;
    }
    if (mFieldOFF && mParams->meanPtB0MFT > 0.f) {
      fwd::imposeMomentumB0(track.track, mParams->meanPtB0MFT);
    }
    const int lastFrame = static_cast<int>(track.info.size()) - 1;
    if (!track.fitTrack(1, lastFrame, true) || !track.fitTrack(lastFrame, 1, true)) {
      track.invalidate();
      continue;
    }
    track.kfInnerPar = track.track;
    const auto nCls = std::count_if(track.info.begin() + 1, track.info.end(), [](const auto& frame) { return frame.isValid(); });
    track.kfFit.ndf = static_cast<int>(2 * nCls) - (mFieldOFF ? 4 : 5); // q/pt is not constrained at B=0
    track.kfFit.chi2Ndf = track.kfFit.ndf > 0 ? track.kfFit.chi2 / track.kfFit.ndf : -1.f;
  }
}

// The vertex of an MFT track is the one refitted with ITS which it is closest to in the DCA chi2 among those passing the cuts
// Params::MFTMaxDCAPV and Params::MFTMaxDCAChi2PV: the track is then treated as its contributor. A track compatible with none is not
// constrained (discarded with Params::PVContributorsOnly).
void AlignmentSpec::assignMFTTracksToVertices(const std::vector<std::optional<PVertex>>& refitPVs, std::vector<FwdTrack>& tracks, const std::vector<std::vector<int>>& candidates)
{
  int nSel = 0;
  // per track, the DCA of every candidate vertex (not only the retained one): used only to fill the "mftdca" debug tree below,
  // e.g. to check a systematic mismatch between the ITS (vertex) and MFT frames. Filled in the parallel loop (each track owns
  // its own slot, no race), written to mDBGOut (not thread safe) only afterwards, serially.
  std::vector<std::vector<MFTDcaCandidate>> dcaDbg(mDBGOut ? tracks.size() : 0);
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads) reduction(+ : nSel)
#endif
  for (int itr = 0; itr < static_cast<int>(tracks.size()); ++itr) {
    auto& track = tracks[itr];
    if (!track.isValid()) {
      continue;
    }
    track.vtxRef = -1;
    track.pvContributor = false;
    float bestChi2 = std::numeric_limits<float>::max();
    float bestDCA = std::numeric_limits<float>::max();
    for (const int ivref : candidates[itr]) {
      float dca = 0.f, chi2 = 0.f, dcaX = 0.f, dcaY = 0.f;
      if (!track.getVertexDCA(*refitPVs[ivref], dca, chi2, &dcaX, &dcaY)) {
        continue;
      }
      const bool pass = dca <= mParams->MFTMaxDCAPV && (mParams->MFTMaxDCAChi2PV <= 0.f || chi2 <= mParams->MFTMaxDCAChi2PV);
      if (!dcaDbg.empty()) {
        dcaDbg[itr].push_back({ivref, dca, dcaX, dcaY, chi2, pass});
      }
      if (pass && chi2 < bestChi2) {
        bestChi2 = chi2;
        track.vtxRef = ivref;
        track.dcaPV = dca;
        track.dcaChi2PV = chi2;
      } else if (track.vtxRef < 0 && dca < bestDCA) { // informative only
        bestDCA = dca;
        track.dcaPV = dca;
        track.dcaChi2PV = chi2;
      }
    }
    if (track.vtxRef >= 0) {
      track.pvContributor = true;
      ++nSel;
    } else if (mParams->PVContributorsOnly) {
      track.invalidate();
    }
  }
  mProcessingStats.nMFTTrcPVSel += nSel;
  for (size_t itr = 0; itr < dcaDbg.size(); ++itr) {
    if (!dcaDbg[itr].empty() && selectForDebug()) {
      writeMFTDcaDbg(tracks[itr], refitPVs, dcaDbg[itr]);
    }
  }
}

// the "mftdca" tree: the DCA (and its (X,Y) components) of an MFT track to every candidate vertex it was tested against, pass
// or fail, e.g. to check a systematic offset between the ITS (vertex) and MFT frames
void AlignmentSpec::writeMFTDcaDbg(const FwdTrack& track, const std::vector<std::optional<PVertex>>& refitPVs, const std::vector<MFTDcaCandidate>& cands)
{
  for (const auto& c : cands) {
    const auto& vtx = *refitPVs[c.ivref];
    (*mDBGOut) << "mftdca"
               << "gid=" << track.gid
               << "ivref=" << c.ivref
               << "pass=" << c.pass
               << "retained=" << (c.ivref == track.vtxRef)
               << "dca=" << c.dca
               << "dcaX=" << c.dcaX
               << "dcaY=" << c.dcaY
               << "chi2=" << c.chi2
               << "phi=" << track.kfInnerPar.getPhi()
               << "tanl=" << track.kfInnerPar.getTanl()
               << "pt=" << track.kfInnerPar.getPt()
               << "vtxX=" << vtx.getX()
               << "vtxY=" << vtx.getY()
               << "vtxZ=" << vtx.getZ()
               << "tfCounter=" << mTimeInfo.tfCounter
               << "runNumber=" << mTimeInfo.runNumber
               << "\n";
  }
}

// The PV constraint of the MFT tracks of one vertex, as useMultiTrackPVConstraint for the barrel (see AlignmentSpec::constrainWithVertex
// and buildVertexTrajectories), with useMultiTrackPVConstraintMFT and maxTracksPerMultiTrackPVMFT. The vertex refitted with ITS is a
// measurement imposed on the MFT tracks, not a common fit: with scalePVCovMFTWithNUses its covariance is scaled by the number of
// records using it (single tracks with the vertex point and composed trajectories).
void AlignmentSpec::buildMFTVertexTrajectories(const PVertex* vtx, std::vector<FwdTrack*>& tracks, std::vector<gbl::GblTrajectory>& gblTraj)
{
  const int mode = mParams->useMultiTrackPVConstraintMFT;
  std::vector<FwdTrack*> common, singleWithVtx, others;
  size_t nContrib = 0;
  for (auto* track : tracks) {
    if (!vtx || !track->pvContributor) {
      others.push_back(track);
      continue;
    }
    const size_t maxCommon = mode == 4 ? tracks.size() : static_cast<size_t>(std::max(0, mParams->maxTracksPerMultiTrackPVMFT));
    if (mode == 0) {
      singleWithVtx.push_back(track);
    } else if (nContrib < maxCommon) {
      common.push_back(track);
    } else {
      (mode == 1 ? singleWithVtx : others).push_back(track);
    }
    ++nContrib;
  }
  // the reference states: through the vertex for the composed trajectories, updated with it for the single tracks
  auto updateWithVertex = [&](std::vector<FwdTrack*>& sel, double covScale) {
    std::vector<uint8_t> ok(sel.size(), 0);
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(mNThreads)
#endif
    for (int i = 0; i < static_cast<int>(sel.size()); ++i) {
      ok[i] = sel[i]->updateWithVertex(*vtx, covScale);
    }
    std::vector<FwdTrack*> kept;
    for (size_t i = 0; i < sel.size(); ++i) {
      (ok[i] ? kept : others).push_back(sel[i]); // a failed update leaves the track w/o vertex point, at kfInnerPar
    }
    sel = std::move(kept);
  };
  if (vtx) {
    updateWithVertex(common, mParams->vtxMultiTrackRefCovScale);
    updateWithVertex(singleWithVtx, 1.);
  }
  std::vector<std::vector<FwdTrack*>> groups;
  if (!common.empty()) {
    const size_t maxPerGroup = std::max(2, mParams->maxTracksPerMultiTrackPVMFT);
    const size_t nGroups = mode == 4 ? (common.size() + maxPerGroup - 1) / maxPerGroup : 1;
    groups.resize(nGroups);
    for (size_t i = 0; i < common.size(); ++i) {
      groups[i % nGroups].push_back(common[i]);
    }
  }
  // a group of a single track defines no composed trajectory: its track goes to the single-track path with the vertex point,
  // also in mode 3, the vertex refitted with ITS being imposed on it, not defined by it
  std::vector<FwdTrack*> lone;
  for (auto& group : groups) {
    if (group.size() < 2) {
      lone.insert(lone.end(), group.begin(), group.end());
      group.clear();
    }
  }
  if (!lone.empty()) {
    updateWithVertex(lone, 1.);
    singleWithVtx.insert(singleWithVtx.end(), lone.begin(), lone.end());
  }
  const auto nGroupsUsable = std::count_if(groups.begin(), groups.end(), [](const auto& g) { return !g.empty(); });
  const bool singlesUsed = !(vtx && mode == 3);
  const double nUses = static_cast<double>(nGroupsUsable) + static_cast<double>(singlesUsed ? singleWithVtx.size() : lone.size());
  const double vtxCovScale = mParams->scalePVCovMFTWithNUses ? std::max(1., nUses) : 1.;
  bool pvAccepted = false;
  for (const auto& group : groups) {
    if (!group.empty()) {
      if (const auto nAccepted = buildGBLVertexFwd(group, *vtx, vtxCovScale, gblTraj); nAccepted > 0) {
        pvAccepted = true;
        mProcessingStats.nMFTTrcMultiPVAcc += nAccepted;
      }
    }
  }
  if (pvAccepted) {
    ++mProcessingStats.nMFTPVGBLAcc;
  }
  for (auto* track : (singlesUsed ? singleWithVtx : lone)) {
    if (buildGBLTrackFwd(*track, 0, vtxCovScale, gblTraj)) {
      ++mProcessingStats.nMFTTrcSinglePVAcc;
    }
  }
  if (!singlesUsed) {
    return; // mode 3: only the composed trajectories (and the lone contributors) are requested
  }
  for (auto* track : others) {
    track->info.front().lr = FrameInfoExt::Invalid; // no vertex point
    track->track = track->kfInnerPar;
    if (buildGBLTrackFwd(*track, 1, 1., gblTraj)) {
      ++mProcessingStats.nMFTTrcNoPVAcc;
    }
  }
}

bool AlignmentSpec::getTransportJacobianFwd(const TrackParCovFwd& track, double zTo, gbl::Matrix5d& jac, gbl::Matrix5d& err) const
{
  // the material is not accounted in the jacobian: the energy loss changes it negligibly and the TGeo queries would be costly
  const gbl::Vector5d x0 = getParamsFwd(track);
  auto propagate = [&](gbl::Vector5d& p) -> bool {
    TrackParCovFwd tmp(track);
    setParamsFwd(tmp, p);
    if (!fwd::propagateToZ(tmp, zTo, false, false)) {
      return false;
    }
    p = getParamsFwd(tmp);
    return true;
  };
  for (int iPar = 0; iPar < 5; ++iPar) {
    if (!detail::ridderColumn(*mParams, x0, iPar, propagate, jac, err)) {
      return false;
    }
  }
  if (jac.isIdentity(1e-8)) {
    LOGP(error, "Near jacobian identity for taking the MFT track from z={} to {}", track.getZ(), zTo);
    return false;
  }
  return true;
}

bool AlignmentSpec::getScattererFwd(const TrackParCovFwd& track, double zTo, double& zScat, double& msAngle) const
{
  auto trk = track;
  const double z0 = trk.getZ(), dzTot = zTo - z0;
  const int nSteps = std::max(1, static_cast<int>(std::ceil(std::abs(dzTot) / std::max(0.1f, mParams->maxStepMFT))));
  double sumX2X0 = 0., sumZX2X0 = 0.;
  for (int iStep = 0; iStep < nSteps; ++iStep) {
    const double zBeg = trk.getZ(), zEnd = iStep == nSteps - 1 ? zTo : z0 + (dzTot * (iStep + 1) / nSteps);
    double x2x0 = 0.;
    if (!fwd::propagateToZ(trk, zEnd, false, true, 0, &x2x0)) {
      return false;
    }
    sumX2X0 += x2x0;
    sumZX2X0 += x2x0 * 0.5 * (zBeg + zEnd);
  }
  zScat = sumX2X0 > 0. ? sumZX2X0 / sumX2X0 : 0.5 * (z0 + zTo);
  msAngle = fwd::getMSAngle(trk, sumX2X0);
  return true;
}

// Fill the GBL points of the MFT track frames from the ipStart slot outward (resTrack.track must be the state at the ipStart frame).
// The local parameters of the points are (q/pt, phi, tanl, x, y), the measurement is the (x, y) offset at the z of the point. The
// material of a step goes to a thin scatterer on the next point, or, for a step longer than splitMSStepMinDX (along z) with a
// scattering angle above splitMSThreshold and for the step to the last point (which cannot carry a scatterer), on an extra point at
// the X/X0-weighted mean z of the step (e.g. the beam pipe for the step from the vertex).
bool AlignmentSpec::fillGBLPointsFwd(FwdTrack& resTrack, int ipStart, bool skipFirstMeas, std::vector<gbl::GblPoint>& points, std::vector<Volume*>& contributingVolumes, GBLStat& gblStat, double vtxCovScale, std::vector<DbgPoint>* dbgPoints)
{
  constexpr double MinScatDZ = 1e-3; // the extra scatterer must be inside the step
  const int np = static_cast<int>(resTrack.info.size());
  int ipLast = np - 1;
  while (ipLast >= ipStart && !resTrack.info[ipLast].isValid()) {
    --ipLast;
  }
  if (ipLast - ipStart + 1 < mParams->minGBLPoints) {
    return false;
  }
  for (int ip = ipLast - 1; ip >= ipStart && resTrack.info[ip].isValid() && isSameZ(resTrack.info[ip].x, resTrack.info[ipLast].x); --ip) {
    ipLast = ip; // the last GBL point is the 1st of the trailing measurements at its z
  }
  auto wTrk = resTrack.track; // working copy, the seed must be preserved
  points.clear();
  points.reserve(np - ipStart);
  resTrack.points.clear();
  if (dbgPoints) {
    dbgPoints->clear();
  }
  gbl::Matrix5d jacFwd, err;
  for (int ip = ipStart; ip < np; ++ip) {
    const auto& frame = resTrack.info[ip];
    if (!frame.isValid()) {
      continue;
    }
    gbl::Matrix5d jacGBL = gbl::Matrix5d::Identity();
    double msErr = 0.;
    const bool samePoint = !points.empty() && isSameZ(frame.x, wTrk.getZ());
    if (!points.empty() && !samePoint) {
      auto stepTo = [&](double zTo, double* x2x0) -> bool {
        if (!getTransportJacobianFwd(wTrk, zTo, jacFwd, err) || !fwd::propagateToZ(wTrk, zTo, false, true, 0, x2x0)) {
          ++gblStat.failedProp;
          return false;
        }
        jacGBL = detail::toGBLOrder(jacFwd);
        return true;
      };
      const bool lastPoint = ip == ipLast;
      double zScat = 0., msStep = 0.;
      if (!getScattererFwd(wTrk, frame.x, zScat, msStep)) {
        ++gblStat.failedProp;
        return false;
      }
      const double dz = frame.x - wTrk.getZ();
      const bool inside = std::abs(zScat - wTrk.getZ()) > MinScatDZ && std::abs(frame.x - zScat) > MinScatDZ;
      const bool split = msStep > mParams->minMS && inside && (lastPoint || (std::abs(dz) > mParams->splitMSStepMinDX && msStep > mParams->splitMSThreshold));
      if (lastPoint && !split && msStep > mParams->minMS) {
        ++gblStat.lastMSLost;
      }
      if (split) { // the scattering of the whole step on the extra point, none on the point of the frame
        if (!stepTo(zScat, nullptr)) {
          return false;
        }
        gbl::GblPoint midPoint(jacGBL);
        midPoint.addScatterer(Eigen::Vector2d::Zero(), getScatteringPrecisionFwd(wTrk, msStep));
        if (dbgPoints) {
          auto& dp = dbgPoints->emplace_back(); // det = -1: a scatterer-only point
          dp.x = wTrk.getZ();
          dp.alpha = 0.f;
          dp.snp = wTrk.getPhi();
          dp.flags = DbgPoint::HasKink;
        }
        points.push_back(midPoint);
        if (!stepTo(frame.x, nullptr)) {
          return false;
        }
      } else {
        double x2x0 = 0.;
        if (!stepTo(frame.x, &x2x0)) {
          return false;
        }
        msErr = fwd::getMSAngle(wTrk, x2x0);
      }
    }
    // wTrk is now at the z of the frame
    gbl::GblPoint newPoint(jacGBL);
    gbl::GblPoint& point = samePoint ? points.back() : newPoint;
    PointGlobals globals;
    if (!frame.isVertex()) {
      globals = buildPointGlobals(frame, makeDerivativeContextFwd(frame, wTrk), contributingVolumes);
    }
    auto cluster = frame.cluster;
    if (frame.isVertex() && vtxCovScale != 1.) {
      cluster.setErrors(static_cast<float>(vtxCovScale * cluster.getSigmaY2()), static_cast<float>(vtxCovScale * cluster.getSigmaZ2()), static_cast<float>(vtxCovScale * cluster.getSigmaYZ()));
    }
    Eigen::Vector2d res = Eigen::Vector2d::Zero();
    Eigen::Matrix2d prec = Eigen::Matrix2d::Zero();
    const bool addMeas = !(skipFirstMeas && points.empty());
    if (addMeas) {
      res << cluster.getY() - wTrk.getX(), cluster.getZ() - wTrk.getY();
      if (mMisalignment && !frame.isVertex()) {
        const Eigen::Vector2d resOrig = res;
        applyLinearMisalignment(res, globals);
        writeMisalignmentDbg(res, resOrig, frame);
      }
      if (!detail::getMeasurementPrecision(cluster, prec)) {
        LOGP(warn, "Abandon MFT track {}: non-positive covariance of the point {}", resTrack.gid.asString(), frame.asString());
        return false;
      }
      point.addMeasurement(res, prec);
      auto& meas = resTrack.points.emplace_back();
      meas.dy = res[0];
      meas.dz = res[1];
      meas.sig2y = cluster.getSigmaY2();
      meas.sig2z = cluster.getSigmaZ2();
      meas.z = wTrk.getZ();
      meas.phi = wTrk.getPhi();
    }
    const bool hasScatterer = !samePoint && msErr > mParams->minMS && ip < ipLast;
    if (hasScatterer) {
      point.addScatterer(Eigen::Vector2d::Zero(), getScatteringPrecisionFwd(wTrk, msErr));
    }
    if (!frame.isVertex()) {
      point.addGlobals(globals.labels, globals.der);
    }
    if (mOutOpt[o2::align::OutputOpt::VerboseGBL]) {
      LOGP(info, "MFT WORKING-POINT {} z={} x={} y={} phi={} tanl={} q/pt={}", ip, wTrk.getZ(), wTrk.getX(), wTrk.getY(), wTrk.getPhi(), wTrk.getTanl(), wTrk.getInvQPt());
      LOGP(info, "FrameInfo: {}", frame.asString());
      LOGP(info, "residual: dx={} dy={}", res[0], res[1]);
      point.printPoint(5);
    }
    if (dbgPoints) {
      auto& dp = dbgPoints->emplace_back();
      dp.det = frame.detIdx;
      dp.sens = frame.isVertex() ? -1 : frame.label.id();
      dp.lr = frame.lr;
      dp.x = frame.x;
      dp.alpha = 0.f;
      dp.snp = wTrk.getPhi();
      dp.flags = (addMeas ? DbgPoint::HasMeas : 0) | (hasScatterer ? DbgPoint::HasKink : 0) | (frame.isVertex() ? DbgPoint::IsVertex : 0) | (samePoint ? DbgPoint::SamePoint : 0);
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
    }
  }
  return true;
}

bool AlignmentSpec::buildGBLTrackFwd(FwdTrack& resTrack, int ipStart, double vtxCovScale, std::vector<gbl::GblTrajectory>& gblTraj)
{
  std::vector<gbl::GblPoint> points;
  std::vector<Volume*> contributingVolumes;
  std::vector<DbgPoint> dbgPoints;
  const bool debug = selectForDebug();
  if (!fillGBLPointsFwd(resTrack, ipStart, false, points, contributingVolumes, mGBLStatMFTSingle, vtxCovScale, debug ? &dbgPoints : nullptr)) {
    return false;
  }
  if (points.size() < mParams->minGBLPoints) {
    ++mGBLStatMFTSingle.construct;
    return false;
  }
  gbl::GblTrajectory traj(points, !mFieldOFF); // no curvature w/o field
  bool fitDone = false;
  FitInfo fit{};
  const bool accepted = fitGBLTrajectory(traj, resTrack.kfFit.chi2Ndf, gblTraj, fit, mGBLStatMFTSingle, &fitDone);
  if (debug && fitDone) {
    std::array<float, 5> refCorr{};
    fillDbgFitResults(traj, 1, points, dbgPoints, refCorr);
    writeDbgTrackFwd(resTrack, false, accepted, fit, std::move(dbgPoints), refCorr);
  }
  if (!accepted) {
    return false;
  }
  resTrack.gblFit = fit;
  for (auto* volume : contributingVolumes) {
    volume->incDataCounter();
  }
  countMFTPoints(resTrack);
  return true;
}

// Composed GBL trajectory of the MFT tracks of one vertex with the common vertex position as external parameters, as buildGBLVertex
// (geometric constraint, kinematic w/o field), every track carrying the vertex point in info[0] with its state there. The MFT tracks do
// not define the vertex: the vertex refitted with ITS is imposed on these parameters as an external measurement with the covariance
// scaled by vtxCovScale, and there is no mean-vertex prior.
size_t AlignmentSpec::buildGBLVertexFwd(const std::vector<FwdTrack*>& contributors, const PVertex& vtx, double vtxCovScale, std::vector<gbl::GblTrajectory>& gblTraj)
{
  std::vector<std::pair<std::vector<gbl::GblPoint>, Eigen::MatrixXd>> pointsAndTrans;
  std::vector<FwdTrack*> used;
  std::vector<std::vector<Volume*>> volumesByTrack;
  std::vector<std::vector<DbgPoint>> dbgByTrack;
  Eigen::Vector2d refSum = Eigen::Vector2d::Zero(); // the references pass (almost) through the vertex, their mean is the seed of the common vertex
  for (auto* trc : contributors) {
    std::vector<gbl::GblPoint> points;
    std::vector<Volume*> contributingVolumes;
    std::vector<DbgPoint> dbgPoints;
    const bool debug = selectForDebug();
    if (!fillGBLPointsFwd(*trc, 0, true, points, contributingVolumes, mGBLStatMFTVertex, 1., debug ? &dbgPoints : nullptr) || points.size() < 3) {
      continue;
    }
    pointsAndTrans.emplace_back(std::move(points), Eigen::MatrixXd(fwd::getVertexTransformation(trc->track)));
    refSum += Eigen::Vector2d(trc->track.getX(), trc->track.getY());
    used.push_back(trc);
    volumesByTrack.push_back(std::move(contributingVolumes));
    dbgByTrack.push_back(std::move(dbgPoints));
  }
  if (used.size() < 2) {
    return 0;
  }
  if (mFieldOFF) {
    for (size_t i = 0; i < pointsAndTrans.size(); i++) {
      pointsAndTrans[i].second = makeZeroFieldInnerTransformation(pointsAndTrans[i].second, static_cast<int>(i), static_cast<int>(pointsAndTrans.size()));
    }
  }
  // the external measurement of the 3 vertex parameters (the 1st external parameters): the vertex refitted with ITS minus the seed
  const Eigen::Vector2d refMean = refSum / static_cast<double>(used.size());
  const Eigen::Vector3d extRes(vtx.getX() - refMean[0], vtx.getY() - refMean[1], 0.);
  Eigen::Matrix3d extCov;
  extCov << vtx.getSigmaX2(), vtx.getSigmaXY(), vtx.getSigmaXZ(),
    vtx.getSigmaXY(), vtx.getSigmaY2(), vtx.getSigmaYZ(),
    vtx.getSigmaXZ(), vtx.getSigmaYZ(), vtx.getSigmaZ2();
  extCov *= vtxCovScale;
  if (extCov.determinant() <= 0.) {
    LOGP(warn, "Skipping the MFT composed trajectory: non-positive covariance of {}", vtx.asString());
    return 0;
  }
  const Eigen::Matrix3d extPrec = extCov.inverse();
  const Eigen::Matrix3d extDer = Eigen::Matrix3d::Identity();
  gbl::GblTrajectory traj(pointsAndTrans, extDer, extRes, extPrec);
  FitInfo fit{};
  bool fitDone = false;
  const bool res = fitGBLTrajectory(traj, -1.f, gblTraj, fit, mGBLStatMFTVertex, &fitDone);
  if (fitDone) {
    unsigned int firstLabel = 1;
    for (size_t i = 0; i < used.size(); ++i) {
      if (!dbgByTrack[i].empty()) {
        std::array<float, 5> refCorr{};
        fillDbgFitResults(traj, firstLabel, pointsAndTrans[i].first, dbgByTrack[i], refCorr);
        writeDbgTrackFwd(*used[i], true, res, fit, std::move(dbgByTrack[i]), refCorr);
      }
      firstLabel += pointsAndTrans[i].first.size();
    }
  }
  if (mParams->verbose > 0) {
    LOGP(info, "GBL vertex fit of {} MFT tracks (out of {}): chi2Ndf={} chi2={} ndf={} -> {}",
         used.size(), contributors.size(), fit.chi2Ndf, fit.chi2, fit.ndf, res ? "success" : "failure");
  }
  if (!res) {
    return 0;
  }
  for (size_t iTrack = 0; iTrack < used.size(); ++iTrack) {
    used[iTrack]->gblFit = fit;
    countMFTPoints(*used[iTrack]);
    for (auto* volume : volumesByTrack[iTrack]) {
      volume->incDataCounter();
    }
  }
  return used.size();
}

// The forward parameters in the DbgTrack (TrackPar) layout: X = z, alpha = 0, the parameters (x, y, phi, tanl, q/pt) in place of
// (Y, Z, snp, tgl, q/pt). Such a track is recognised by its gid source MFT, see doc/DebugInfo.md.
void AlignmentSpec::writeDbgTrackFwd(const FwdTrack& resTrack, bool composed, bool accepted, const FitInfo& fit, std::vector<DbgPoint>&& dbgPoints, const std::array<float, 5>& refCorr)
{
  auto toTrackPar = [](const TrackParFwd& src, o2::track::TrackPar& dst) {
    dst.setX(src.getZ());
    dst.setAlpha(0.f);
    const auto& par = src.getParameters();
    for (int i = 0; i < o2::track::kNParams; ++i) {
      dst.setParam(par[i], i);
    }
    dst.setAbsCharge(1);
    dst.setPID(o2::track::PID::Pion);
  };
  DbgTrack dt;
  toTrackPar(resTrack.track, dt);
  dt.gid = resTrack.gid;
  dt.kfFit = resTrack.kfFit;
  dt.gblFit = fit;
  dt.accepted = accepted;
  dt.composed = composed;
  dt.bz = o2::base::PropagatorD::Instance()->getNominalBz();
  dt.tfCounter = mTimeInfo.tfCounter;
  dt.firstTForbit = mTimeInfo.firstTForbit;
  dt.runNumber = mTimeInfo.runNumber;
  toTrackPar(resTrack.inputPar, dt.inputPar);
  toTrackPar(resTrack.kfInnerPar, dt.kfInnerPar);
  std::copy(refCorr.begin(), refCorr.end(), dt.gblRefCorr);
  dt.points = std::move(dbgPoints);
  (*mDBGOut) << "gbltrack"
             << "t=" << dt
             << "\n";
}

void AlignmentSpec::countMFTPoints(const FwdTrack& track)
{
  for (const auto& frame : track.info) {
    if (frame.isValid() && !frame.isVertex() && frame.lr >= 0 && frame.lr < static_cast<int>(mProcessingStats.nMFTLrPoints.size())) {
      ++mProcessingStats.nMFTLrPoints[frame.lr];
    }
  }
}

} // namespace o2::align

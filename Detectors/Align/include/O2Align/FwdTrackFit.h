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

#ifndef O2_ALIGN_FWDTRACKFIT_H
#define O2_ALIGN_FWDTRACKFIT_H

#include <cmath>
#include <vector>
#include <Eigen/Dense>

#include "ReconstructionDataFormats/TrackFwd.h"
#include "ReconstructionDataFormats/Vertex.h"
#include "ReconstructionDataFormats/VtxTrackIndex.h"
#include "O2Align/AlignmentTypes.h"

namespace o2::align
{
using TrackParFwd = o2::track::TrackParFwd;
using TrackParCovFwd = o2::track::TrackParCovFwd;

/// Tools of the forward (MFT) track model: the parameters (x, y, phi, tanl, q/pt) at a plane z = const, see
/// o2::track::TrackParFwd. The measurements of a forward track are given in the forward tracking frame of SensorMFT,
/// (X, Y, Z)_TRK = (z, x, y)_GLO: FrameInfoExt::x is the z of the measurement plane, the cluster Y and Z are the global
/// x and y. The propagation uses the helix model in steps of Params::maxStepMFT, with Bz of the field map at every step
/// and the material from TGeo (the material LUT does not cover the MFT). The particle is assumed to be a pion.
namespace fwd
{
constexpr double PionMass = 0.13957039;

/// slopes dx/dz, dy/dz of the track, i.e. the dY/dX, dZ/dX of the forward tracking frame
inline TrackSlopes getSlopes(const TrackParFwd& trk)
{
  const double tinv = 1. / trk.getTanl();
  return {.dydx = std::cos(trk.getPhi()) * tinv, .dzdx = std::sin(trk.getPhi()) * tinv};
}

/// Bz (kG) at the point
double getBz(double x, double y, double z);

/// Propagate to the plane z = zTo, with the covariance if withCov. With material the multiple scattering is added to the
/// covariance (withCov only) and the energy loss to q/pt; x2x0 (if not null) gets the crossed X/X0.
/// eLossSign: 0 = from the direction of the step (away from the IP = loss), -1 = loss, +1 = gain.
bool propagateToZ(TrackParCovFwd& trk, double zTo, bool withCov, bool withMaterial, int eLossSign = 0, double* x2x0 = nullptr);

/// scattering angle in a single plane, for the crossed X/X0
double getMSAngle(const TrackParFwd& trk, double x2x0);

/// covariance of the (phi, tanl) kinks for the scattering angle theta0 in each of the 2 planes transverse to the track,
/// as in TrackParCovFwd::addMCSEffect: var(phi) = theta0^2 (1+tanl^2), var(tanl) = theta0^2 (1+tanl^2)^2
Eigen::Vector2d getKinkVariances(const TrackParFwd& trk, double theta0);

/// predicted chi2 and Kalman update with a measurement of the forward tracking frame (cluster Y, Z = global x, y), with the
/// full 2x2 covariance of the cluster
double getPredictedChi2(const TrackParCovFwd& trk, const o2::BaseCluster<float>& cl);
bool update(TrackParCovFwd& trk, const o2::BaseCluster<float>& cl, double* chi2 = nullptr);

/// covariance of a seed before a refit: large diagonal errors, 100% on q/pt
void resetCovariance(TrackParCovFwd& trk);

/// at B=0: the momentum of a pion with the given pT and the rapidity equal to the pseudorapidity of the track direction
void imposeMomentumB0(TrackParCovFwd& trk, double pt);

/// d(x, y at the plane z_v)/d(vertex position): the vertex point of a forward track is the crossing of the plane z_v, which
/// moves with the vertex along the track
Eigen::Matrix<double, 2, 3> getVertexTransformation(const TrackParFwd& trk);
} // namespace fwd

/// MFT track prepared for the alignment, the counterpart of Track for the forward model. The info[0] slot is always
/// prebooked for the vertex point (invalid unless the track is constrained to a vertex), the clusters follow, from the
/// one closest to the IP outward (decreasing z).
struct FwdTrack {
  o2::dataformats::VtxTrackIndex gid;
  TrackParCovFwd track;      // current state
  TrackParCovFwd inputPar;   // the input track (reconstruction), at its innermost cluster
  TrackParCovFwd kfInnerPar; // state after the inward KF refit at the innermost cluster, before the eventual vertex update
  FitInfo kfFit;             // KF fit information
  FitInfo gblFit;            // GBL fit information
  std::vector<Measurement> points;
  std::vector<FrameInfoExt> info;
  int vtxRef{-1};            // vertex reference the track is attached to, -1 if none
  bool pvContributor{false}; // compatible with the vertex refitted with ITS: constrained to it
  float dcaPV{-1.f};         // transverse distance at z_v to the vertex vtxRef, <0 if not computed
  float dcaChi2PV{-1.f};     // its chi2 with the track and vertex covariances

  bool isValid() const { return gid.isIndexSet(); }
  void invalidate() { gid.clear(); }

  /// KF fit over the [frameStart, frameStop] slots of info (inward if frameStart > frameStop), starting from `track`,
  /// which must be at frameStart (or before it). On success `track` is the state at frameStop and the chi2 is added to
  /// kfFit.chi2 (reset: the seed covariance and the chi2 are reset before the fit). The fit is done on a copy.
  bool fitTrack(int frameStart, int frameStop, bool reset = false, int eLossSign = 0);

  /// distance at the vertex z of the inner KF state to the vertex, and its chi2 with the track and vertex covariances;
  /// dcaX, dcaY (optional): the global X, Y components of the offset (track minus vertex) at z_v
  bool getVertexDCA(const o2::dataformats::VertexBase& vtx, float& dca, float& chi2, float* dcaX = nullptr, float* dcaY = nullptr) const;

  /// update with the vertex point, stored in info[0], starting from kfInnerPar; on failure info[0] is invalid and the
  /// state is kfInnerPar. kfFit is not changed. covScale: scale of the vertex covariance in the KF update only, see Track::updateWithVertex
  bool updateWithVertex(const o2::dataformats::VertexBase& vtx, double covScale = 1.);
};

} // namespace o2::align

#endif

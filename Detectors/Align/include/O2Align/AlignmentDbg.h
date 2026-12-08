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

#ifndef O2_ALIGN_DBG_H
#define O2_ALIGN_DBG_H

#include <vector>
#include <cmath>
#include "ReconstructionDataFormats/Track.h"
#include "ReconstructionDataFormats/GlobalTrackID.h"
#include "O2Align/AlignmentTypes.h"

namespace o2::align
{

/// Compact debug record of a GBL point, written for the tracks selected by Params::debugTracksFraction.
/// Residuals are measurement - track in the tracking frame (cm), the kinks are in the tracking basis (rad).
/// For MFT tracks (gid.getSource()==MFT) the same fields are reused with different content, see below:
/// the forward tracking frame is the fixed, global-like permutation (X,Y,Z)_TRK = (z,x,y)_GLO (SensorMFT::getT2G()),
/// not a per-sensor alpha-rotated one, and the track model is TrackParFwd (x, y, phi, tanl, q/pt at a given z)
/// instead of the barrel (Y, Z, snp, tgl, q/pt at a given X, alpha); see doc/MFT.md and doc/DebugInfo.md.
struct DbgPoint {
  enum : uint16_t {
    HasMeas = 0x1 << 0,    // the point carries a measurement
    HasKink = 0x1 << 1,    // the point carries a scatterer (the kinks are defined)
    IsVertex = 0x1 << 2,   // the point is the primary vertex
    ITSOverlap = 0x1 << 3, // the point is on an ITS overlap
    SamePoint = 0x1 << 4   // a further measurement on the GBL point of the previous debug point (same alpha and X)
  };
  int8_t det = -1;   // detector index (Detector::DetIdx, 0=PVT), -1 for the scatterer-only points; 5=MFT
  int16_t sens = -1; // sensor ID within the detector
  int8_t lr = -1;    // detector-specific layer-like index
  uint16_t flags = 0;
  float x = 0.f;     // X of the point in the tracking frame; for MFT, the global Z of the point (frame.x)
  float alpha = 0.f; // rotation angle of the tracking frame; always 0 for MFT (forward frame is fixed)
  float y = 0.f;     // measured Y in the tracking frame; for MFT, the global X of the cluster
  float z = 0.f;     // measured Z; for MFT, the global Y of the cluster
  float sigY = 0.f;  // cluster errors
  float sigZ = 0.f;
  float sigYZ = 0.f; // cluster Y-Z covariance (cm^2)
  float snp = 0.f;   // track snp at the point; for MFT, the track's phi (azimuthal angle, not sin(phi))
  float dyPre = 0.f; // residuals wrt the KF seed state at the reference point extrapolated to the point, as fed to GBL (include the injected misalignment, if any); for MFT these are residuals in global (X, Y)
  float dzPre = 0.f;
  float dyFit = 0.f; // residuals wrt the GBL fit
  float dzFit = 0.f;
  float dyUnb = 0.f; // unbiased (leave-one-out) residuals: wrt the GBL fit without this measurement
  float dzUnb = 0.f;
  float sigYUnb = 0.f; // errors of the unbiased residuals (cluster and track errors), 0 if not computed
  float sigZUnb = 0.f;
  float kinkY = 0.f; // GBL kinks at the scatterer (snp-like, tgl-like); for MFT, along phi and tanl respectively
  float kinkZ = 0.f;
  float pullKinkY = 0.f; // kink / its fitted error
  float pullKinkZ = 0.f;
  // lab-frame coordinates of the measured point (x, y) of the tracking frame rotated by alpha, Z is the same in both frames
  float getLabX() const { return x * std::cos(alpha) - y * std::sin(alpha); }
  float getLabY() const { return x * std::sin(alpha) + y * std::cos(alpha); }
  float getLabR() const { return std::sqrt(x * x + y * y); }
  bool hasMeas() const { return flags & HasMeas; }
  bool hasKink() const { return flags & HasKink; }
  bool isSamePoint() const { return flags & SamePoint; }
  ClassDefNV(DbgPoint, 2)
};

/// Debug record of a track: its parameters at the reference point (the innermost one) and all its GBL points.
/// For MFT tracks (gid.getSource()==MFT, see AlignmentSpecFwd.cxx::writeDbgTrackFwd) the TrackParFwd state is packed
/// into this same o2::track::TrackPar layout: X holds the global Z of the reference point, alpha is 0, and the 5
/// parameters are (x, y, phi, tanl, q/pt) in place of the barrel's (Y, Z, snp, tgl, q/pt); likewise for inputPar
/// and kfInnerPar. kfFit is then the KF refit over the MFT clusters only, without a vertex point.
struct DbgTrack : public o2::track::TrackPar {
  o2::dataformats::GlobalTrackID gid{};
  FitInfo kfFit{};       // KF refit
  FitInfo gblFit{};      // GBL fit (of the whole composed trajectory for the multi-track PV constraint)
  bool accepted = false; // the GBL fit passed the chi2 cut and the track went to the output
  bool composed = false; // the track was fitted in a composed trajectory with the common vertex
  float bz = 0.f;        // nominal field, kG
  uint32_t tfCounter = 0;
  uint32_t firstTForbit = 0;
  int runNumber = 0;
  o2::track::TrackPar inputPar;   // the input track (reconstruction) before any refit; for cosmics the downward seed
  o2::track::TrackPar kfInnerPar; // state after the inward KF refit, before the eventual vertex update (= the reference w/o vertex)
  float gblRefCorr[5] = {};       // GBL correction to the reference state at the reference point, (q/pt, snp, tgl, Y, Z); for MFT, (q/pt, phi, tanl, x, y)
  std::vector<DbgPoint> points;
  ClassDefNV(DbgTrack, 2)
};

} // namespace o2::align
#endif

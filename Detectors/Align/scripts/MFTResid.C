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

// MFT residuals of the `gbltrack` tree of debug_alg.root (see doc/DebugInfo.md and doc/MFT.md), in an o2::HistoManager.
// The barrel counterpart is TRDTOFResid.C; the detector-agnostic fitting and drawing helpers are shared with it through
// ResidHistoUtils.h.
//
// An MFT point of the debug tree carries the cluster position in the global frame (`x` = z, `y` = global x, `z` = global y) and the
// residuals (`dyPre/dyUnb/dyFit`, `dzPre/dzUnb/dzFit`) in the global (X, Y); only points with hasMeas() are used. Every histogram
// is booked and filled for up to 4 components, in the two frames (resFrame = 2, the default; 0: only the first two, 1: only the
// last two):
//    icomp 0: dr   =  dX cos(phi) + dY sin(phi)   radial,    phi = azimuth of the cluster
//    icomp 1: rdphi= -dX sin(phi) + dY cos(phi)   azimuthal,
//    icomp 2: dX, icomp 3: dY                     the global residuals as they are in the tree.
// All the residuals are in cm. The global components are the measured, nearly uncorrelated and equally resolved coordinates (the
// chip axes of the MFT are collinear with the lab ones up to the mounting of the half-disk), the rotated ones are those the
// alignment modes act along: for a track from the beamline the transverse direction of propagation is radial, so a Delta_z of a
// ladder gives dr = Delta_z/|tg(lambda)| with no azimuthal component, and the RZ of a half-disk a constant rdphi with no radial
// one. Hence both are kept: the global pair for the residual itself (widths, pulls, comparison with the dca page), the rotated one
// for the modes.
//
// MFTResid() fills, per (half, disk, ladder), every component vs 1/|tg(lambda)| of the track: for a track from the vertex this is
// r/|z - z_vtx| at the cluster, i.e. the lever arm that distinguishes a radial displacement of a half-disk from a longitudinal one;
// within a ladder it spans a narrow interval, set from a pre-scan of the tree (mean +- nSigT RMS per ladder) rather than from the
// geometry, since it depends on the vertex-z distribution of the sample. Per (half, disk), the components are also filled vs the azimuth of the cluster over all its ladders: the
// transverse shifts (TX, TY) of a half-disk appear there as a cos/sin modulation and its rotation RZ as a constant r*dphi.
// The TH2F are fitted with FitSlicesY (gaus in [-resRange, resRange]), the mean and sigma TH1 are kept in the manager. A slice whose
// fit has its mean outside the fit window, or a sigma not within (0, resRange], takes the profile mean and spread instead.
// Per (half, disk), the mean and sigma vs ladder of the whole residual distribution of each ladder (gaussian fit with the same
// validity check, otherwise the mean and the standard deviation) are added as well.
//
// Also stored: 1D distributions of the mean residual over the chips and over the ladders (each entry: the mean residual of one
// chip / ladder, range +-meanRange), IDs 300000 + level*100 + icomp*10 (level 0: chips, 1: ladders); drawMFTResid puts them on the
// first page (one column per component, one row per level).
//
// From the `mftdca` tree of the same file, the macro also fills the distributions of the dcaX, dcaY of the MFT tracks to the
// candidate vertices and their profiles vs the z of that vertex over +-zPVRange: their mean is the ITS (vertex) to MFT frame offset
// and the slope vs Z_PV the apparent longitudinal mismatch. Every row of that tree is free of any vertex bias, being written before
// the vertex is imposed on the tracks of a composed trajectory (see fillDcaHistos), so by default (dcaSel = 0) all the pairs are
// kept: selecting on `pass`/`retained` would be selecting on the dca itself. IDs 400000 + icomp*10 (distribution) and
// 400100 + icomp*10 (profile), icomp 0: X, 1: Y; drawMFTResid puts the four on one page.
//
// o2::HistoManager IDs (icomp 0: dr, 1: rdphi, 2: dX, 3: dY; +1: mean, +2: sigma of the fitted slices):
//   per ladder, vs 1/|tg(lambda)|:  1000 + ((half*5 + disk)*34 + ladder)*100 + icomp*10
//   per half-disk, vs phi:        100000 + (half*5 + disk)*100 + icomp*10
//   per half-disk, vs ladder:     200000 + (half*5 + disk)*100 + icomp*10  (+1 / +2 only, 34 bins in ladder)
//
// drawMFTResid(): superimposes several such managers, the same way as `o2-check-resid-workfow --draw-external-only` does it with the
// ext_hm_list, ext_leg_list, ext_color_list, ext_marker_list keys of CheckResidConfig (see varia/redrawCheckResid.sh). The pages are:
// the distributions of the per-chip / per-ladder mean residuals; the dcaX, dcaY at the PV and their profiles vs Z_PV;
// one page per (half, frame) of the per-ladder summaries (5 columns, one per
// disk, with abutting pads sharing the ladder axis); one page per (half, frame) of the residuals vs phi; then, unless
// drawLadderPages is false, the per-ladder residuals vs 1/|tg(lambda)|, one page per (half, disk, frame) and group of nLadPerPage
// ladders. Every page but the first two has 4 rows (mean and sigma of the two components of that frame) and is drawn only for a
// frame some manager has; the two last kinds are a plain grid of framed pads, their columns not
// sharing an X axis.
//
// Usage (O2 environment, libO2Align and the O2Align headers findable, ROOT_INCLUDE_PATH):
//   root -b -q 'MFTResid.C+("debug_alg.root", "resMFT_Unb_hman.root", "o2sim_geometry-aligned.root", 1)'
//   root -b -q 'MFTResid.C+("files.txt", "resMFT_Pre_hman.root", "", 0)'    // text file: one root file per line
//   root -l 'MFTResid.C+' -e 'drawMFTResid("checkresid.ext_hm_list=a_hman.root,b_hman.root;checkresid.ext_leg_list=A,B;checkresid.ext_color_list=kBlack,kRed;checkresid.ext_marker_list=20,24;", "cmp.pdf")'

#include <TCanvas.h>
#include <TChain.h>
#include <TFile.h>
#include <TGeoManager.h>
#include <TH1.h>
#include <TH2F.h>
#include <TMath.h>
#include <TProfile.h>
#include <TStyle.h>
#include <TSystem.h>
#include <fmt/format.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include "MFTBase/Constants.h"
#include "ResidHistoUtils.h"
#include "DetectorsBase/GeometryManager.h"
#include "MathUtils/Utils.h"
#include "MFTBase/GeometryTGeo.h"
#include "O2Align/AlignmentDbg.h"
#include "ReconstructionDataFormats/VtxTrackIndex.h"

namespace mftresid
{
using namespace o2::align::residutils;

constexpr int NHalves = o2::mft::constants::HalvesNumber; // 2
constexpr int NDisks = o2::mft::constants::DisksNumber;   // 5
constexpr int MaxLadders = 34;                            // ladder IDs of a half-disk, 0:33 for the outermost disks
constexpr int DetMFT = 5;                                 // o2::align::Detector::DetMFT
constexpr int LadderBase = 1000, DiskPhiBase = 100000, SummaryBase = 200000, DistBase = 300000, DcaBase = 400000;

inline int halfDisk(int half, int disk) { return half * NDisks + disk; }
inline int ladderID(int half, int disk, int lad, int icomp) { return LadderBase + (halfDisk(half, disk) * MaxLadders + lad) * 100 + icomp * 10; }
inline int diskPhiID(int half, int disk, int icomp) { return DiskPhiBase + halfDisk(half, disk) * 100 + icomp * 10; }
inline int summaryID(int half, int disk, int icomp) { return SummaryBase + halfDisk(half, disk) * 100 + icomp * 10; }
/// ID of the distribution of the mean residual over the chips (level 0) / the ladders (level 1)
inline int meanDistID(int level, int icomp) { return DistBase + level * 100 + icomp * 10; }
/// IDs of the dcaX (icomp 0) / dcaY (icomp 1) of the MFT tracks attached to no vertex: the distribution and its profile vs Z_PV
inline int dcaDistID(int icomp) { return DcaBase + icomp * 10; }
inline int dcaProfID(int icomp) { return DcaBase + 100 + icomp * 10; }
inline int ladderIdx(int half, int disk, int lad) { return halfDisk(half, disk) * MaxLadders + lad; }

constexpr int NComp = 4; // dr, rdphi, dX, dY: the two frames, 2 components each

/// short names, axis titles and frame names of the residual components
constexpr std::array<const char*, NComp> CompName{"dr", "rdphi", "dX", "dY"};
constexpr std::array<const char*, NComp> CompTitle{"#Deltar", "r#Delta#varphi", "#DeltaX", "#DeltaY"};
inline const char* compName(int icomp) { return CompName[icomp]; }
inline const char* compTitle(int icomp) { return CompTitle[icomp]; }
inline const char* frameName(int frame) { return frame ? "global X, Y" : "radial, azimuthal"; }
/// the components [first, last) filled / drawn for resFrame: 0 the rotated pair, 1 the global pair, 2 (default) both
inline std::array<int, 2> compRange(int resFrame)
{
  return resFrame == 0 ? std::array<int, 2>{0, 2} : (resFrame == 1 ? std::array<int, 2>{2, NComp} : std::array<int, 2>{0, NComp});
}

/// what the macro needs of the MFT geometry: where every chip is, and the radial/longitudinal extent of every ladder
struct MFTGeo {
  struct ChipGeo {
    int half{-1}, disk{-1}, ladder{-1}, chipInLadder{-1}, layer{-1};
  };
  struct LadderGeo {
    int nChips{0}, layer{-1};
    float rMin{1e9f}, rMax{-1e9f}, zAbs{0.f};
  };
  std::vector<ChipGeo> chip;                     // by sensor ID
  std::vector<LadderGeo> ladder;                 // by ladderIdx
  std::vector<std::array<float, 2>> diskPhiSpan; // by halfDisk: azimuthal span of the half-disk (deg), padded
  int nChips() const { return (int)chip.size(); }
};

MFTGeo makeMFTGeo()
{
  MFTGeo mg;
  auto* geom = o2::mft::GeometryTGeo::Instance();
  geom->fillMatrixCache(o2::math_utils::bit2Mask(o2::math_utils::TransformType::L2G));
  const int nChips = geom->getNumberOfChips();
  mg.chip.resize(nChips);
  mg.ladder.resize(NHalves * NDisks * MaxLadders);
  mg.diskPhiSpan.assign(NHalves * NDisks, {1e9f, -1e9f});
  for (int ich = 0; ich < nChips; ++ich) {
    int half = 0, disk = 0, lad = 0, chip = 0;
    if (!geom->getSensorID(ich, half, disk, lad, chip)) {
      printf("Cannot decode MFT chip %d\n", ich);
      continue;
    }
    const int lid = geom->getLadderID(disk, lad);
    if (lid < 0 || lid >= MaxLadders) {
      printf("MFT chip %d: ladder ID %d out of the 0:%d range\n", ich, lid, MaxLadders - 1);
      continue;
    }
    auto& ci = mg.chip[ich];
    ci = {half, disk, lid, chip, geom->getLayer(ich)};
    const auto glo = geom->getMatrixL2G(ich)(o2::math_utils::Point3D<float>(0.f, 0.f, 0.f));
    auto& li = mg.ladder[ladderIdx(half, disk, lid)];
    const float r = std::hypot(glo.X(), glo.Y());
    li.rMin = std::min(li.rMin, r);
    li.rMax = std::max(li.rMax, r);
    li.zAbs += std::abs(glo.Z());
    li.layer = ci.layer;
    li.nChips++;
    auto& ph = mg.diskPhiSpan[halfDisk(half, disk)];
    const float phi = std::atan2(glo.Y(), glo.X()) * TMath::RadToDeg();
    ph[0] = std::min(ph[0], phi);
    ph[1] = std::max(ph[1], phi);
  }
  for (auto& li : mg.ladder) {
    if (li.nChips) {
      li.zAbs /= li.nChips;
    }
  }
  for (auto& ph : mg.diskPhiSpan) { // pad by one bin width; a span crossing +-180 deg is not resolved, take the full circle
    ph = (ph[1] > ph[0] && ph[1] - ph[0] < 190.f) ? std::array<float, 2>{std::max(-180.f, ph[0] - 10.f), std::min(180.f, ph[1] + 10.f)}
                                                  : std::array<float, 2>{-180.f, 180.f};
  }
  return mg;
}

/// books every component of `resFrame` vs `xTitle` for one ladder / half-disk, x in [xMin, xMax]
void bookPair(o2::HistoManager& hm, int id, const std::string& name, const std::string& title, int resType, int resFrame,
              int nX, float xMin, float xMax, const char* xTitle, int nBinRes, float resRange)
{
  const auto cr = compRange(resFrame);
  for (int icomp = cr[0]; icomp < cr[1]; ++icomp) {
    const std::string rname = fmt::format("{}{}", compName(icomp), ResTypeName[resType]);
    const std::string nm = fmt::format("{}_{}", name, rname);
    const std::string ytit = fmt::format("{}{} (cm)", compTitle(icomp), ResTypeName[resType]);
    // the residual is named only by the histogram name and the Y axis: the title ends up as the pad header, which must stay short
    auto* h2 = new TH2F(nm.c_str(), fmt::format("{};{};{}", title, xTitle, ytit).c_str(),
                        nX, xMin, xMax, nBinRes, -resRange, resRange);
    hm.addHisto(h2, id + icomp * 10);
  }
}

/// per ladder: the number of points and the sum and sum of squares of 1/|tg(lambda)|, from a pre-scan of the tree
using TStat = std::vector<std::array<double, 3>>;

/// true for an MFT point to be used: a measurement of a known chip, with the residuals of `resType` available
bool usePoint(const o2::align::DbgPoint& p, const MFTGeo& mg, int resType)
{
  return p.det == DetMFT && p.hasMeas() && p.sens >= 0 && p.sens < mg.nChips() && mg.chip[p.sens].half >= 0 &&
         (resType != 1 || p.sigYUnb > 0.f); // the unbiased residuals are not always computed
}

/// true if the track has a vertex point, i.e. its GBL seed is the KF state updated with the ITS vertex (the single tracks) or
/// made to pass through it (the composed trajectories): its dPre residuals are then taken wrt a line anchored on the vertex
bool hasVertexPoint(const o2::align::DbgTrack& t)
{
  for (const auto& p : t.points) {
    if (p.det == 0) { // PVT
      return true;
    }
  }
  return false;
}

/// the track selection common to scanTRange and fillHistos. trkSel 0: every MFT track, 1: only those with a vertex point,
/// 2: only those without
bool useTrack(const o2::align::DbgTrack& t, bool onlyAccepted, int trkSel)
{
  if (t.gid.getSource() != o2::dataformats::GlobalTrackID::MFT || (onlyAccepted && !t.accepted)) {
    return false;
  }
  return trkSel == 0 || (trkSel == 1) == hasVertexPoint(t);
}

/// pre-scan of the chain giving, per ladder, the number of points and the sum and sum of squares of 1/|tg(lambda)|, from which
/// bookHistos takes the binning limits of the per-ladder histograms. The selection is that of fillHistos.
TStat scanTRange(TChain* chain, const MFTGeo& mg, int resType, bool onlyAccepted, long maxTracks, int trkSel)
{
  TStat ts(mg.ladder.size(), {0., 0., 0.});
  auto* dt = new o2::align::DbgTrack;
  chain->SetBranchAddress("t", &dt);
  const long nEnt = maxTracks > 0 ? std::min<long>(maxTracks, chain->GetEntries()) : chain->GetEntries();
  for (long i = 0; i < nEnt; ++i) {
    chain->GetEntry(i);
    if (!useTrack(*dt, onlyAccepted, trkSel) || dt->getTgl() == 0.f) {
      continue;
    }
    const double invT = 1. / std::abs(dt->getTgl());
    for (const auto& p : dt->points) {
      if (!usePoint(p, mg, resType)) {
        continue;
      }
      const auto& ci = mg.chip[p.sens];
      auto& t = ts[ladderIdx(ci.half, ci.disk, ci.ladder)];
      t[0] += 1.;
      t[1] += invT;
      t[2] += invT * invT;
    }
  }
  delete dt;
  chain->ResetBranchAddresses();
  return ts;
}

/// per-ladder 1/|tg(lambda)| limits: mean +- nSigT RMS of the pre-scan (so that the bins are populated whatever the vertex-z
/// distribution and the ladder's radial extent), or, for a ladder with fewer than minStat points, the geometric estimate of a
/// track from a vertex within +-ZVtxFallback crossing it between rMin and rMax
std::array<float, 2> ladderTRange(const MFTGeo::LadderGeo& li, const std::array<double, 3>& ts, float nSigT, int minStat)
{
  constexpr float ZVtxFallback = 15.f; // the AlignParams.PVZCut of the data taking
  std::array<float, 2> rng{0.f, 0.f};
  if (ts[0] >= minStat) {
    const double mean = ts[1] / ts[0], rms = std::sqrt(std::max(0., ts[2] / ts[0] - mean * mean));
    rng = {(float)std::max(0., mean - nSigT * rms), (float)(mean + nSigT * rms)};
  } else {
    rng = {li.rMin / (li.zAbs + ZVtxFallback), li.rMax / std::max(1.f, li.zAbs - ZVtxFallback)};
  }
  return rng[1] > rng[0] ? rng : std::array<float, 2>{0.f, 0.5f};
}

void bookHistos(o2::HistoManager& hm, const MFTGeo& mg, const TStat& tstat, int resType, int resFrame, int nTBins, int nPhiBins,
                int nBinRes, float resRange, float nSigT, int minStatT)
{
  for (int half = 0; half < NHalves; ++half) {
    for (int disk = 0; disk < NDisks; ++disk) {
      const auto& ph = mg.diskPhiSpan[halfDisk(half, disk)];
      bookPair(hm, diskPhiID(half, disk, 0), fmt::format("mft_h{}_d{}", half, disk), fmt::format("half {} disk {}", half, disk),
               resType, resFrame, nPhiBins, ph[0], ph[1], "#varphi_{cluster} (deg)", nBinRes, resRange);
      for (int lad = 0; lad < MaxLadders; ++lad) {
        const int lidx = ladderIdx(half, disk, lad);
        const auto& li = mg.ladder[lidx];
        if (!li.nChips) { // the inner disks have fewer ladders
          continue;
        }
        const auto trng = ladderTRange(li, tstat[lidx], nSigT, minStatT);
        bookPair(hm, ladderID(half, disk, lad, 0), fmt::format("mft_h{}_d{}_l{:02d}", half, disk, lad),
                 fmt::format("h{} d{} lad{} lr{}", half, disk, lad, li.layer),
                 resType, resFrame, nTBins, trng[0], trng[1], "1/|tg#lambda|", nBinRes, resRange);
      }
    }
  }
}

/// books the 1D distributions of the per-chip (level 0) and per-ladder (level 1) mean residuals, range +-meanRange
void bookMeanDists(o2::HistoManager& hm, int resType, int resFrame, int nBins, float meanRange)
{
  const auto cr = compRange(resFrame);
  for (int level = 0; level < 2; ++level) {
    for (int icomp = cr[0]; icomp < cr[1]; ++icomp) {
      const std::string rname = fmt::format("{}{}", compName(icomp), ResTypeName[resType]);
      const std::string nm = fmt::format("{}_mean_{}", level ? "mftLadders" : "mftChips", rname);
      hm.addHisto(new TH1F(nm.c_str(), fmt::format("MFT {} mean {};<{}> (cm);{}", level ? "ladders" : "chips", rname, compTitle(icomp), level ? "ladders" : "chips").c_str(),
                           nBins, -meanRange, meanRange),
                  meanDistID(level, icomp));
    }
  }
}

/// per chip / ladder: number of points and the sum of every residual component
struct MeanAcc {
  std::vector<std::array<double, 1 + NComp>> chip, ladder;
};

/// fills the distributions of the mean residuals of the chips / ladders with at least minPts points
void fillMeanDists(o2::HistoManager& hm, const MeanAcc& acc, int minPts)
{
  for (int level = 0; level < 2; ++level) {
    for (const auto& a : (level ? acc.ladder : acc.chip)) {
      if (a[0] < std::max(1, minPts)) {
        continue;
      }
      for (int icomp = 0; icomp < NComp; ++icomp) {
        if (auto* h = hm.getHisto(meanDistID(level, icomp))) { // only the components booked for the resFrame of the filling
          h->Fill(a[1 + icomp] / a[0]);
        }
      }
    }
  }
}

/// fills the components of every histogram booked by bookHistos / bookMeanDists: all 4 are computed, those not booked (see
/// compRange) are simply not there
void fillHistos(TChain* chain, o2::HistoManager& hm, const MFTGeo& mg, int resType, bool onlyAccepted,
                long maxTracks, int minPtsChip, int trkSel)
{
  MeanAcc acc;
  acc.chip.assign(mg.nChips(), {});
  acc.ladder.assign(mg.ladder.size(), {});
  auto* dt = new o2::align::DbgTrack;
  chain->SetBranchAddress("t", &dt);
  const long nEnt = maxTracks > 0 ? std::min<long>(maxTracks, chain->GetEntries()) : chain->GetEntries();
  long nMFT = 0;
  for (long i = 0; i < nEnt; ++i) {
    chain->GetEntry(i);
    if (!useTrack(*dt, onlyAccepted, trkSel)) {
      continue;
    }
    nMFT++;
    const float tanl = dt->getTgl(); // for MFT the 4th parameter is tg(lambda), negative (the MFT is at z<0)
    if (tanl == 0.f) {
      continue;
    }
    const float invT = 1.f / std::abs(tanl);
    for (const auto& p : dt->points) {
      if (!usePoint(p, mg, resType)) {
        continue;
      }
      const auto& ci = mg.chip[p.sens];
      float dx = p.dyPre, dy = p.dzPre; // the MFT residuals are in the global (X, Y)
      if (resType == 1) {
        dx = p.dyUnb;
        dy = p.dzUnb;
      } else if (resType == 2) {
        dx = p.dyFit;
        dy = p.dzFit;
      }
      const float gx = p.y, gy = p.z; // global X, Y of the cluster
      const float phi = std::atan2(gy, gx);
      const float cs = std::cos(phi), sn = std::sin(phi);
      const float res[NComp] = {dx * cs + dy * sn, -dx * sn + dy * cs, dx, dy}; // radial, azimuthal, then the global pair
      const int lidx = ladderIdx(ci.half, ci.disk, ci.ladder);
      for (int icomp = 0; icomp < NComp; ++icomp) {
        if (auto* h = hm.getHisto2F(ladderID(ci.half, ci.disk, ci.ladder, icomp))) {
          h->Fill(invT, res[icomp]);
        }
        if (auto* h = hm.getHisto2F(diskPhiID(ci.half, ci.disk, icomp))) {
          h->Fill(phi * TMath::RadToDeg(), res[icomp]);
        }
      }
      for (auto* a : {&acc.chip[p.sens], &acc.ladder[lidx]}) {
        (*a)[0] += 1.;
        for (int icomp = 0; icomp < NComp; ++icomp) {
          (*a)[1 + icomp] += res[icomp];
        }
      }
    }
  }
  delete dt;
  chain->ResetBranchAddresses();
  printf("Used %ld MFT tracks of %ld entries\n", nMFT, nEnt);
  fillMeanDists(hm, acc, minPtsChip);
}

/// what fillDcaHistos keeps of the (track, candidate vertex) pairs of the `mftdca` tree
inline const char* dcaSelName(int dcaSel)
{
  return dcaSel == 1 ? "MFT trk, no vtx accepted" : (dcaSel == 2 ? "MFT trk, accepted vtx" : "MFT trk, all cand. vtx");
}

/// books, per component (0: X, 1: Y), the distribution of the dca at the PV of the selected (track, vertex) pairs and its profile
/// vs the z of that vertex
void bookDcaHistos(o2::HistoManager& hm, int dcaSel, int nBinsDca, float dcaRange, int nZBins, float zPVRange)
{
  const char* cnm[2] = {"X", "Y"};
  const char* sfx[3] = {"All", "NoPV", "PV"};
  const char* sel = dcaSelName(dcaSel);
  for (int icomp = 0; icomp < 2; ++icomp) {
    hm.addHisto(new TH1F(Form("mftDca%s_%s", cnm[icomp], sfx[dcaSel]), Form("%s;dca%s (cm);pairs", sel, cnm[icomp]),
                         nBinsDca, -dcaRange, dcaRange),
                dcaDistID(icomp));
    hm.addHisto(new TProfile(Form("mftDca%sVsZPV_%s", cnm[icomp], sfx[dcaSel]), Form("%s;Z_{PV} (cm);<dca%s> (cm)", sel, cnm[icomp]),
                             nZBins, -zPVRange, zPVRange),
                dcaProfID(icomp));
  }
}

/// Fills the histograms of bookDcaHistos from the `mftdca` tree: one row per (MFT track, candidate vertex) pair, pass or fail, the
/// rows of a track being consecutive. Every row is unbiased by the vertex: `mftdca` is written in assignMFTTracksToVertices, i.e.
/// from the KF refit over the MFT clusters alone, before buildMFTVertexTrajectories updates the reference state of the tracks it
/// puts in a composed trajectory with the vertex. The selection is therefore only about which pairs to keep:
///   dcaSel = 0 : all the pairs tested. The only choice that does not select on the dca itself, hence the default.
///            1 : the closest candidate (smallest `dca`, what the workflow reports as `dcaPV`) of the tracks compatible with none
///                of them, i.e. having no `retained` row -- those are kept out of every trajectory, but only |dca| > MFTMaxDCAPV
///                survives the selection, which digs a hole at 0 in each component;
///            2 : the `retained` pair, the vertex the track was attached to -- biased the opposite way, |dca| < MFTMaxDCAPV.
void fillDcaHistos(TChain* chain, o2::HistoManager& hm, int dcaSel, long maxTracks)
{
  o2::dataformats::VtxTrackIndex* gid = nullptr;
  Char_t retained = 0;
  Float_t dca = 0.f, dcaX = 0.f, dcaY = 0.f, vtxZ = 0.f;
  UInt_t tfCounter = 0, runNumber = 0;
  chain->SetBranchAddress("gid", &gid);
  chain->SetBranchAddress("retained", &retained);
  chain->SetBranchAddress("dca", &dca);
  chain->SetBranchAddress("dcaX", &dcaX);
  chain->SetBranchAddress("dcaY", &dcaY);
  chain->SetBranchAddress("vtxZ", &vtxZ);
  chain->SetBranchAddress("tfCounter", &tfCounter);
  chain->SetBranchAddress("runNumber", &runNumber);
  long nTrc = 0, nNoPV = 0, nFill = 0;
  auto fill = [&](float dx, float dy, float zv) {
    nFill++;
    const float d[2] = {dx, dy};
    for (int icomp = 0; icomp < 2; ++icomp) {
      if (auto* h = hm.getHisto(dcaDistID(icomp))) {
        h->Fill(d[icomp]);
      }
      if (auto* p = hm.getHistoP(dcaProfID(icomp))) {
        p->Fill(zv, d[icomp]); // out of the +-zPVRange range: counted in the under/overflow, not in the profile
      }
    }
  };
  struct Row {
    float dca, dcaX, dcaY, vtxZ;
    bool retained;
  };
  std::vector<Row> rows; // the rows of the track being read
  uint32_t raw0 = 0;     // and its identification
  UInt_t tf0 = 0, run0 = 0;
  auto flush = [&]() {
    if (rows.empty()) {
      return;
    }
    nTrc++;
    const auto ret = std::find_if(rows.begin(), rows.end(), [](const Row& r) { return r.retained; });
    const bool noPV = ret == rows.end(); // no candidate passed: the track is in no trajectory at all
    nNoPV += noPV;
    if (dcaSel == 0) {
      for (const auto& r : rows) {
        fill(r.dcaX, r.dcaY, r.vtxZ);
      }
    } else if (dcaSel == 1 && noPV) {
      const auto& r = *std::min_element(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.dca < b.dca; });
      fill(r.dcaX, r.dcaY, r.vtxZ);
    } else if (dcaSel == 2 && !noPV) {
      fill(ret->dcaX, ret->dcaY, ret->vtxZ);
    }
    rows.clear();
  };
  const long nEnt = chain->GetEntries();
  for (long i = 0; i < nEnt; ++i) {
    chain->GetEntry(i);
    const auto raw = gid->getRaw();
    if (i == 0 || raw != raw0 || tfCounter != tf0 || runNumber != run0) { // a new track
      flush();
      if (maxTracks > 0 && nTrc >= maxTracks) {
        break;
      }
      raw0 = raw;
      tf0 = tfCounter;
      run0 = runNumber;
    }
    rows.push_back({dca, dcaX, dcaY, vtxZ, (bool)retained});
  }
  flush();
  chain->ResetBranchAddresses();
  printf("mftdca: %ld tracks of %ld entries, %ld (%.1f%%) attached to no vertex; filled %ld pairs (dcaSel=%d: %s)\n", nTrc, nEnt,
         nNoPV, nTrc ? 100. * nNoPV / nTrc : 0., nFill, dcaSel, dcaSelName(dcaSel));
}

/// per (half, disk) and component: the mean and sigma vs ladder of the whole residual distribution of each ladder (fitWholeY),
/// IDs summaryID(half, disk, icomp) + 1 (mean) / + 2 (sigma). Booked also if all the ladders are empty.
void makeLadderSummaries(o2::HistoManager& hm, int minEntriesFit)
{
  for (int half = 0; half < NHalves; ++half) {
    for (int disk = 0; disk < NDisks; ++disk) {
      for (int icomp = 0; icomp < NComp; ++icomp) {
        // the residual name and its axis title are those of the per-ladder histograms, so that the macro needs no resType/resFrame here
        TH2F* h2ref = nullptr;
        for (int lad = 0; lad < MaxLadders && !h2ref; ++lad) {
          h2ref = hm.getHisto2F(ladderID(half, disk, lad, icomp));
        }
        if (!h2ref) { // a component not booked for the resFrame of the filling
          continue;
        }
        const std::string res = std::string(h2ref->GetName()).substr(std::string(h2ref->GetName()).rfind('_') + 1);
        const std::string where = fmt::format("half {} disk {}", half, disk);
        const std::string base = fmt::format("sumLad_mft_h{}_d{}_{}", half, disk, res);
        auto* hmean = new TH1D(Form("%s_1", base.c_str()), Form("%s;ladder;<%s> (cm)", where.c_str(), res.c_str()), MaxLadders, -0.5, MaxLadders - 0.5);
        auto* hsig = new TH1D(Form("%s_2", base.c_str()), Form("%s;ladder;#sigma(%s) (cm)", where.c_str(), res.c_str()), MaxLadders, -0.5, MaxLadders - 0.5);
        for (int lad = 0; lad < MaxLadders; ++lad) {
          auto* h2 = hm.getHisto2F(ladderID(half, disk, lad, icomp));
          std::array<double, 4> r{};
          if (!h2 || !fitWholeY(h2, minEntriesFit, r)) {
            continue;
          }
          hmean->SetBinContent(lad + 1, r[0]);
          hmean->SetBinError(lad + 1, r[1]);
          hsig->SetBinContent(lad + 1, r[2]);
          hsig->SetBinError(lad + 1, r[3]);
        }
        const int id = summaryID(half, disk, icomp);
        hm.addHisto(hmean, id + 1);
        hm.addHisto(hsig, id + 2);
      }
    }
  }
}

/// mean/sigma of all the base 2D histograms of the manager, added with the IDs +1/+2 (postProcessHisto), then the per-ladder
/// summaries (makeLadderSummaries)
void postProcessHistos(o2::HistoManager& hm, int minSliceStat, int minEntriesFit)
{
  printf("Fitting histos\n");
  for (int half = 0; half < NHalves; ++half) {
    for (int disk = 0; disk < NDisks; ++disk) {
      for (int icomp = 0; icomp < NComp; ++icomp) { // a component not booked for the resFrame of the filling is a no-op
        postProcessHisto(hm, diskPhiID(half, disk, icomp), minSliceStat, minEntriesFit);
        for (int lad = 0; lad < MaxLadders; ++lad) {
          postProcessHisto(hm, ladderID(half, disk, lad, icomp), minSliceStat, minEntriesFit);
        }
      }
    }
  }
  makeLadderSummaries(hm, minEntriesFit);
}

} // namespace mftresid

/// Fill and fit the MFT residual histograms.
/// inpName   : debug_alg.root, or a text file with one root file per line
/// outName   : output file of the o2::HistoManager
/// geomName  : geometry file (the chip positions and the ladder composition are taken from it), "" = default
/// resType   : 0: dPre, 1: dUnb, 2: dFit
/// resFrame  : which components to book and fill: 0: the radial and azimuthal ones only, 1: the global dX, dY as they are in the
///             tree only, 2 (default): all 4, the two frames in parallel (twice the histograms, one pass over the tree)
/// nTBins    : number of 1/|tg(lambda)| bins of the per-ladder histograms (limits from the ladder's radial extent, see zVtxSpan)
/// nPhiBins  : number of azimuthal bins of the per-half-disk histograms, over the full -180:180 (only one half is filled)
/// nBinRes, resRange : bins and half-range (cm) of the residual axis, also the range of the gaussian fits
/// nSigT, minStatT   : the per-ladder 1/|tg(lambda)| limits are the mean +- nSigT RMS of a pre-scan of the tree; a ladder with
///                     fewer than minStatT points falls back to a geometric estimate (see ladderTRange)
/// minEntriesFit : histograms with fewer entries use the profile (mean and spread) instead of FitSlicesY
/// minSliceStat  : minimal number of non-empty bins in the slice to be fitted
/// meanRange     : half-range (cm) of the distributions of the per-chip / per-ladder mean residuals (100 bins)
/// minPtsChip    : minimal number of points of a chip / ladder to enter the distribution of the mean residuals
/// onlyAccepted  : skip the tracks rejected by the chi2 cut of the GBL fit
/// maxTracks     : process at most that many entries of the tree (<=0: all)
/// dcaRange, zPVRange : half-ranges (cm) of the dca axis (200 bins) and of the Z_PV axis of the profiles (2 bins/cm) of the
///                     `mftdca` pairs; zPVRange <= 0 skips the `mftdca` tree altogether
/// dcaSel        : which (track, candidate vertex) pairs of `mftdca` to keep, see fillDcaHistos: 0 (default) all of them, the only
///                 selection not cutting on the dca itself, 1 the closest candidate of the tracks compatible with none,
///                 2 the retained pair
/// trkSel        : which tracks of `gbltrack` to use: 0 (default) all, 1 only those with a vertex point (their GBL seed is anchored
///                 on the ITS vertex, so their dPre residuals carry the vertex-to-MFT mismatch), 2 only those without (dPre is
///                 then MFT-internal). The histogram names and IDs do not depend on it, so the managers can be superimposed
void MFTResid(const char* inpName, const char* outName = "MFTResid_hman.root", const char* geomName = "", int resType = 0,
              int resFrame = 2, int nTBins = 5, int nPhiBins = 36, int nBinRes = 100, float resRange = 0.015,
              float nSigT = 2., int minStatT = 100, float meanRange = 0.006, int minSliceStat = 3, int minEntriesFit = 100,
              bool onlyAccepted = true, long maxTracks = -1, int minPtsChip = 10, float dcaRange = 1.f, float zPVRange = 15.f,
              int dcaSel = 0, int trkSel = 0)
{
  using namespace mftresid;
  if (resType < 0 || resType > 2) {
    printf("resType must be 0 (dPre), 1 (dUnb) or 2 (dFit)\n");
    return;
  }
  if (trkSel < 0 || trkSel > 2) {
    printf("trkSel must be 0 (all tracks), 1 (with a vertex point) or 2 (without)\n");
    return;
  }
  if (resFrame < 0 || resFrame > 2) {
    printf("resFrame must be 0 (radial, azimuthal), 1 (global X, Y) or 2 (both)\n");
    return;
  }
  if (resType == 0) {
    resRange *= 5.;
  }
  o2::base::GeometryManager::loadGeometry(geomName);
  const auto mg = makeMFTGeo();
  auto* chain = loadDbgChain(inpName, "gbltrack");
  if (!chain) {
    return;
  }
  const auto tstat = scanTRange(chain, mg, resType, onlyAccepted, maxTracks, trkSel); // the 1/|tg(lambda)| binning of the ladders
  o2::HistoManager hm("", outName);
  hm.SetName(gSystem->BaseName(outName));
  bookHistos(hm, mg, tstat, resType, resFrame, nTBins, nPhiBins, nBinRes, resRange, nSigT, minStatT);
  bookMeanDists(hm, resType, resFrame, 100, meanRange);
  fillHistos(chain, hm, mg, resType, onlyAccepted, maxTracks, minPtsChip, trkSel);
  delete chain;
  if (zPVRange > 0.f) { // the dca at the PV of the MFT tracks, from the separate `mftdca` tree
    if (dcaSel < 0 || dcaSel > 2) {
      printf("dcaSel must be 0 (all pairs), 1 (tracks w/o accepted vertex) or 2 (the accepted pairs)\n");
      return;
    }
    if (auto* dcaChain = loadDbgChain(inpName, "mftdca")) {
      bookDcaHistos(hm, dcaSel, 200, dcaRange, std::lround(1. * zPVRange), zPVRange);
      fillDcaHistos(dcaChain, hm, dcaSel, maxTracks);
      delete dcaChain;
    }
  }
  postProcessHistos(hm, minSliceStat, minEntriesFit);
  hm.write(outName);
  printf("Saved %d histograms to %s\n", hm.getNHistos(), outName);
}

//____________________________________________________________________________________________
// Drawing

namespace mftresid
{

/// the IDs of one row (mean / sigma of one component) of a page over the columns [col0, col0 + nCol)
std::vector<int> rowIDs(const std::function<int(int, int)>& idOf, int ir, int nCol)
{
  std::vector<int> ids;
  for (int ic = 0; ic < nCol; ++ic) {
    ids.push_back(idOf(ir, ic));
  }
  return ids;
}

/// vertical range of each of the 4 rows, from the IDs of the row over all the given pages; rowMax overrides it where it is > 0
std::vector<std::array<float, 2>> pageRanges(const std::vector<std::unique_ptr<o2::HistoManager>>& hmv,
                                             const std::vector<std::function<int(int, int)>>& idOfPages, int nCol,
                                             const std::array<float, 4>& rowMax, float NMads)
{
  std::vector<std::array<float, 2>> ranges(4);
  for (int ir = 0; ir < 4; ++ir) {
    const bool isSigma = ir % 2;
    std::vector<int> ids;
    for (const auto& idOf : idOfPages) {
      const auto rids = rowIDs(idOf, ir, nCol);
      ids.insert(ids.end(), rids.begin(), rids.end());
    }
    ranges[ir] = rangeFromIDs(hmv, ids, isSigma, NMads);
    if (rowMax[ir] > 0.f) { // explicit fixed range overrides the median/MAD one
      ranges[ir] = {isSigma ? 0.f : -rowMax[ir], rowMax[ir]};
    } else if (ranges[ir][1] <= ranges[ir][0]) { // no fitted bin at all
      ranges[ir] = {isSigma ? 0.f : -1.f, 1.f};
    }
  }
  return ranges;
}

/// Superimposes the histogram `id` of all the managers on the current pad; returns true if at least one was there.
/// drawOpt    : the draw option of the 1st one, the others are drawn with " SAME" appended
/// zeroMin    : the vertical range is [0, 1.15 max] (a distribution); otherwise it is the range of the filled bins (their content
///              +- error) padded by 10% and extended to include 0 (a profile around zero)
bool overlayPad(const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, int id, const std::vector<int>& colors,
                const std::vector<int>& markers, const char* drawOpt, bool zeroMin, bool logY = false)
{
  gPad->SetLeftMargin(0.15);
  gPad->SetBottomMargin(0.14);
  gPad->SetGrid();
  if (logY) {
    gPad->SetLogy();
  }
  std::vector<TH1*> clones;
  double vmin = 0., vmax = 0.;
  for (size_t i = 0; i < hmv.size(); ++i) {
    auto* h = hmv[i] ? hmv[i]->getHisto(id) : nullptr;
    if (!h) {
      continue;
    }
    auto* hc = (TH1*)h->Clone(Form("%s_cl%zu", h->GetName(), i));
    hc->SetDirectory(nullptr);
    hc->SetStats(false);
    hc->SetLineColor(colors[i]);
    hc->SetLineWidth(2);
    hc->SetMarkerColor(colors[i]);
    hc->SetMarkerStyle(markers[i]);
    if (zeroMin) {
      vmax = std::max(vmax, hc->GetMaximum());
    } else {
      for (int ib = 1; ib <= hc->GetNbinsX(); ++ib) {
        if (hc->GetBinContent(ib) == 0. && hc->GetBinError(ib) == 0.) { // empty bin of a profile
          continue;
        }
        vmin = std::min(vmin, hc->GetBinContent(ib) - hc->GetBinError(ib));
        vmax = std::max(vmax, hc->GetBinContent(ib) + hc->GetBinError(ib));
      }
    }
    clones.push_back(hc);
  }
  const double pad = zeroMin ? 0.15 * vmax : 0.1 * std::max(vmax - vmin, 1e-9);
  for (size_t k = 0; k < clones.size(); ++k) {
    clones[k]->SetMinimum(zeroMin ? (logY ? 0.5 : 0.) : vmin - pad);
    clones[k]->SetMaximum(vmax > vmin || vmax > 0. ? vmax + pad : 1.);
    clones[k]->GetXaxis()->SetTitleSize(0.05);
    clones[k]->GetYaxis()->SetTitleSize(0.05);
    clones[k]->Draw(k ? Form("%s SAME", drawOpt) : drawOpt);
  }
  return !clones.empty();
}

/// one page: the distributions over the chips (1st row) and over the ladders (2nd) of the mean of each residual component
/// `comps` (one per column), superimposed for all the managers, the vertical maximum being that of the highest one
void drawMeanDistPage(TCanvas& canv, const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, const std::vector<int>& comps,
                      const std::vector<int>& colors, const std::vector<int>& markers)
{
  const int nCol = (int)comps.size();
  canv.Clear();
  canv.Divide(nCol, 2, 0.001, 0.001);
  for (int level = 0; level < 2; ++level) {
    for (int ic = 0; ic < nCol; ++ic) {
      canv.cd(level * nCol + ic + 1);
      if (overlayPad(hmv, meanDistID(level, comps[ic]), colors, markers, "HIST", true) && level == 0 && ic == 0) {
        makeLegend(hmv, colors, markers, 0.6, 0.7, 0.95, 0.9, 1)->Draw();
      }
    }
  }
  canv.cd(0);
}

/// one page, 4 pads: for the MFT tracks attached to no vertex, the dcaX, dcaY distributions at the PV (top) and their profiles vs
/// the z of that vertex (bottom), superimposed for all the managers
void drawDcaPage(TCanvas& canv, const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, const std::vector<int>& colors, const std::vector<int>& markers)
{
  canv.Clear();
  canv.Divide(2, 2, 0.001, 0.001);
  for (int icomp = 0; icomp < 2; ++icomp) {
    canv.cd(icomp + 1);
    if (overlayPad(hmv, dcaDistID(icomp), colors, markers, "HIST", true, true) && icomp == 0) { // log Y: a narrow core on wide tails
      makeLegend(hmv, colors, markers, 0.6, 0.7, 0.95, 0.9, 1)->Draw();
    }
    canv.cd(2 + icomp + 1);
    overlayPad(hmv, dcaProfID(icomp), colors, markers, "E1", false);
  }
  canv.cd(0);
}

} // namespace mftresid

/// Superimpose the HistoManagers listed in the CheckResidConfig keys ext_hm_list, ext_leg_list, ext_color_list, ext_marker_list
/// (same format as in the --configKeyValues of o2-check-resid-workfow --draw-external-only, e.g. in varia/redrawCheckResid.sh),
/// written by MFTResid, into pdfName. See the header of MFTResid.C for the pages. Managers written without the per-ladder
/// summaries get them computed here.
/// cfgKeyValues : "checkresid.ext_hm_list=a.root,b.root;checkresid.ext_leg_list=...;..." (empty: the keys are taken as they are)
/// rerunPostProcess : refit/reconvert the 2D histograms of the loaded managers (minSliceStat, minEntriesFit as in MFTResid)
/// maxMean, maxSig  : fixed vertical ranges (cm) of the mean and sigma rows, 0 = automatic: from the median and MAD of the bins
///   plotted on the pages of that kind (the summary and the phi pages of both halves together, a ladder page by itself),
///   mean: +-(|median| + NMads MAD), sigma: [max(0, median - NMads MAD), median + NMads MAD]
/// drawLadderPages  : add the per-ladder residuals vs 1/|tg(lambda)|, nLadPerPage ladders per page
void drawMFTResid(const char* cfgKeyValues = "", const char* pdfName = "MFTResid.pdf", bool rerunPostProcess = false,
                  float maxMean = 0.f, float maxSig = 0.f, bool drawLadderPages = true, int nLadPerPage = 6,
                  int minSliceStat = 3, int minEntriesFit = 100, float NMads = 6.)
{
  using namespace mftresid;
  if (nLadPerPage < 1 || nLadPerPage > MaxLadders) {
    printf("nLadPerPage must be within 1:%d\n", MaxLadders);
    return;
  }
  auto lm = loadManagers(cfgKeyValues, [rerunPostProcess, minSliceStat, minEntriesFit](o2::HistoManager& hm) {
    bool haveSummaries = false;
    for (int icomp = 0; icomp < NComp && !haveSummaries; ++icomp) {
      haveSummaries = hm.getHisto(summaryID(0, 0, icomp) + 1) != nullptr;
    }
    if (rerunPostProcess) {
      postProcessHistos(hm, minSliceStat, minEntriesFit);
    } else if (!haveSummaries) { // written before the summaries existed
      makeLadderSummaries(hm, minEntriesFit);
    }
  });
  if (lm.empty()) {
    return;
  }
  const auto& hmv = lm.hm;
  const int nhm = lm.size();
  gStyle->SetOptStat(0);
  gStyle->SetTitleFontSize(0.06);
  gStyle->SetTitleW(0.95);
  gStyle->SetTitleX(0.5);
  gStyle->SetTitleAlign(23);

  // the pages: a lambda giving the histogram ID of (row, column), plus the header and the fallback frame of the page
  struct Page {
    std::function<int(int, int)> idOf;
    int nCol{NDisks};
    AbuttingPageConf conf;
    std::vector<std::array<float, 2>> ranges;
  };
  const std::array<float, 4> rowMax{maxMean, maxSig, maxMean, maxSig};
  auto idFn = [](const std::function<int(int, int)>& base, int comp0) { // row -> component comp0 + ir/2, mean (+1) / sigma (+2)
    return [base, comp0](int ir, int ic) { return base(comp0 + ir / 2, ic) + 1 + ir % 2; };
  };
  // the frames (0: dr, rdphi, 1: dX, dY) some manager has: the others get no page at all
  std::vector<int> frames;
  for (int frame = 0; frame < 2; ++frame) {
    bool any = false;
    for (int j = 0; j < 2 && !any; ++j) {
      for (int half = 0; half < NHalves && !any; ++half) {
        for (int disk = 0; disk < NDisks && !any; ++disk) {
          for (const auto& hm : hmv) {
            any |= hm && (hm->getHisto(diskPhiID(half, disk, frame * 2 + j) + 1) || hm->getHisto(summaryID(half, disk, frame * 2 + j) + 1));
          }
        }
      }
    }
    if (any) {
      frames.push_back(frame);
    }
  }
  std::vector<Page> pages;
  // per (half, frame) pages of the per-ladder summaries: all the columns share the ladder axis, so their pads abut; the vertical
  // range is common to both halves of the frame
  for (int frame : frames) {
    std::vector<std::function<int(int, int)>> idOfHalves;
    for (int half = 0; half < NHalves; ++half) {
      idOfHalves.push_back(idFn([half](int icomp, int ic) { return summaryID(half, ic, icomp); }, frame * 2));
    }
    const auto ranges = pageRanges(hmv, idOfHalves, NDisks, rowMax, NMads);
    for (int half = 0; half < NHalves; ++half) {
      AbuttingPageConf conf;
      conf.header = fmt::format("MFT half {}, per ladder ({})", half, frameName(frame));
      conf.namePrefix = fmt::format("psumh{}f{}", half, frame);
      conf.nBinsX = MaxLadders;
      conf.xMin = -0.5;
      conf.xMax = MaxLadders - 0.5;
      conf.xTitle = "ladder";
      conf.labelEvery = 3;
      conf.titleOf = [half](int, int ic) { return fmt::format("half {} disk {}", half, ic); };
      conf.yTitleOf = [](int ir, int) { return std::string(ir % 2 ? "#sigma(res) (cm)" : "<res> (cm)"); };
      pages.push_back({idOfHalves[half], NDisks, conf, ranges});
    }
  }
  // the pages whose columns do not share an axis, drawn as a plain grid of framed pads: the residuals vs phi (one per (half,
  // frame), the azimuthal span being that of the half) and the per-ladder residuals vs 1/|tg(lambda)| (one per (half, disk, frame)
  // and group of nLadPerPage ladders, kept only if a manager has one of their histograms, every ladder having its own range)
  struct GridPage {
    std::function<int(int, int)> idOf;
    int nCol;
    std::vector<std::array<float, 2>> ranges;
  };
  std::vector<GridPage> gridPages;
  for (int frame : frames) {
    for (int half = 0; half < NHalves; ++half) {
      auto idOf = idFn([half](int icomp, int ic) { return diskPhiID(half, ic, icomp); }, frame * 2);
      gridPages.push_back({idOf, NDisks, pageRanges(hmv, {idOf}, NDisks, rowMax, NMads)});
    }
  }
  if (drawLadderPages) {
    for (int frame : frames) {
      for (int half = 0; half < NHalves; ++half) {
        for (int disk = 0; disk < NDisks; ++disk) {
          for (int lad0 = 0; lad0 < MaxLadders; lad0 += nLadPerPage) {
            const int nCol = std::min(nLadPerPage, MaxLadders - lad0);
            auto idOf = idFn([half, disk, lad0](int icomp, int ic) { return ladderID(half, disk, lad0 + ic, icomp); }, frame * 2);
            bool any = false;
            for (int ir = 0; ir < 4 && !any; ++ir) {
              for (int ic = 0; ic < nCol && !any; ++ic) {
                for (const auto& hm : hmv) {
                  any |= hm && hm->getHisto(idOf(ir, ic)) != nullptr;
                }
              }
            }
            if (any) {
              gridPages.push_back({idOf, nCol, pageRanges(hmv, {idOf}, nCol, rowMax, NMads)});
            }
          }
        }
      }
    }
  }
  std::vector<int> distComps; // the components of the mean-residual distributions present, one column of their page each
  for (int icomp = 0; icomp < NComp; ++icomp) {
    for (const auto& hm : hmv) {
      if (hm && (hm->getHisto(meanDistID(0, icomp)) || hm->getHisto(meanDistID(1, icomp)))) {
        distComps.push_back(icomp);
        break;
      }
    }
  }
  bool haveDca = false;
  for (const auto& hm : hmv) {
    haveDca |= hm && hm->getHisto(dcaDistID(0)) != nullptr;
  }
  const bool haveMeanDist = !distComps.empty();
  const int nPages = haveMeanDist + haveDca + pages.size() + gridPages.size();
  if (!nPages) {
    printf("No histograms to draw\n");
    return;
  }
  TCanvas canv("cmftres", "", 2000, 2600); // same aspect ratio as the ROOT pdf page (20x26), else the content is misplaced
  canv.SetCanvasSize(2000, 2600);          // the exact size, w/o it the pdf content is shifted
  int iPage = 0;
  auto printPage = [&]() {
    const char* flag = iPage == 0 ? "(" : (iPage + 1 == nPages ? ")" : "");
    canv.Print(nPages == 1 ? pdfName : Form("%s%s", pdfName, flag));
    iPage++;
  };
  if (haveMeanDist) {
    drawMeanDistPage(canv, hmv, distComps, lm.color, lm.marker);
    printPage();
  }
  if (haveDca) {
    drawDcaPage(canv, hmv, lm.color, lm.marker);
    printPage();
  }
  for (const auto& pg : pages) {
    drawAbuttingPage(canv, hmv, 4, pg.nCol, pg.idOf, pg.ranges, lm.color, lm.marker, pg.conf);
    printPage();
  }
  for (const auto& pg : gridPages) {
    canv.Clear();
    canv.Divide(pg.nCol, 4, 0.001, 0.001);
    bool legDrawn = false;
    for (int ir = 0; ir < 4; ++ir) {
      const int isSigma = ir % 2;
      for (int ic = 0; ic < pg.nCol; ++ic) {
        canv.cd(ir * pg.nCol + ic + 1);
        std::vector<TGraphErrors*> drawn;
        drawOnPad(hmv, pg.idOf(ir, ic), isSigma, pg.ranges[ir], lm.color, lm.marker, drawn);
        if (legDrawn || std::none_of(drawn.begin(), drawn.end(), [](const TGraphErrors* g) { return g != nullptr; })) {
          continue;
        }
        makeLegend(hmv, lm.color, lm.marker, 0.12, 0.13, 0.9, 0.13 + std::min(0.5f, nhm * 0.2f / 3.f), std::round(nhm / 2))->Draw();
        legDrawn = true;
      }
    }
    canv.cd(0);
    printPage();
  }
  printf("Wrote %d pages of %d HistoManager(s) to %s\n", nPages, nhm, pdfName);
}

/// Called by ROOT when the macro is given as `root MFTResid.C+ -e '...'` (the function named as the file is executed): only loads the macro.
void MFTResid()
{
  printf("MFTResid(inp, out, geom, resType, ...) fills and fits, drawMFTResid(cfgKeyValues, pdf, ...) draws, see the header of MFTResid.C\n");
}

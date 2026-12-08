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

// TRD / TOF residuals of the `gbltrack` tree of debug_alg.root (see doc/DebugInfo.md), in an o2::HistoManager.
// The forward counterpart is MFTResid.C; the detector-agnostic fitting and drawing helpers are shared with it through
// ResidHistoUtils.h.
//
// TRDTOFResid(): per TRD chamber (sector, layer, stack) dY vs snp (nSnp bins in |snp| < maxSnp) and dZ vs tgl of the track
// (nTglBins bins between Zmin/X and Zmax/X of the chamber, X = nominal tracking X of the layer), per TOF sector and
// Z slice (nTOFSlices equal slices of the strip centre Z, i.e. groups of whole strips) the same, the tgl range being
// the Z limits of the slice divided by the strip radius. All the residuals are in cm. Only points with hasMeas() are used.
// The TH2F are fitted with FitSlicesY (gaus in [-resRange, resRange]), the mean and sigma TH1 are kept in the manager. A slice
// whose fit has its mean outside the fit window, or a sigma not within (0, resRange], takes the profile mean and spread instead.
// Per TRD layer and stack / TOF Z slice, the mean and sigma vs sector of the whole residual distribution of each chamber / sector
// slice (gaussian fit with the same validity check, otherwise the mean and the standard deviation) are added as well.
//
// Also stored: 1D distributions over the TRD chambers (each entry: the mean residual of one chamber) and over the TOF strips of
// the mean dY, dZ, IDs 300000 + iDet*100 + iyz*10 (iDet 0: TRD, 1: TOF); drawTRDTOFResid puts them on the first page (4 pads).
//
// o2::HistoManager IDs:   Sect*10000 + Lr*1000 + St*100 + iYZ*10  (+1: mean, +2: sigma of the fitted slices)
//   Sect 0:17, Lr 0:5 = TRD layer, 6 = TOF, St = TRD stack or TOF Z slice, iYZ 0 (Y) or 1 (Z).
//   per-sector summaries: 200000 + Lr*1000 + St*100 + iYZ*10 (+1: mean, +2: sigma), 18 bins in sector.
//
// drawTRDTOFResid(): superimposes several such managers, the same way as `o2-check-resid-workfow --draw-external-only`
// does it with the ext_hm_list, ext_leg_list, ext_color_list, ext_marker_list keys of CheckResidConfig (see
// varia/redrawCheckResid.sh). First one page of per-sector summaries per TRD layer and one for TOF, then one page per sector and layer;
// each page has 4 rows (mean dY, sigma dY, mean dZ, sigma dZ) and one column per TRD stack or TOF Z slice.
//
// Usage (O2 environment, libO2Align and the O2Align headers findable, ROOT_INCLUDE_PATH):
//   root -b -q 'TRDTOFResid.C+("debug_alg.root", "resTRDTOF_Unb_hman.root", "o2sim_geometry-aligned.root", 1)'
//   root -b -q 'TRDTOFResid.C+("files.txt", "resTRDTOF_Pre_hman.root", "", 0)'    // text file: one root file per line
//   root -l 'TRDTOFResid.C+' -e 'drawTRDTOFResid("checkresid.ext_hm_list=a_hman.root,b_hman.root;checkresid.ext_leg_list=A,B;checkresid.ext_color_list=kBlack,kRed;checkresid.ext_marker_list=20,24;", "cmp.pdf")'

#include <TCanvas.h>
#include <TChain.h>
#include <TFile.h>
#include <TGeoManager.h>
#include <TGeoMatrix.h>
#include <TGeoPhysicalNode.h>
#include <TH1.h>
#include <TH2F.h>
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
#include "ResidHistoUtils.h"
#include "DetectorsBase/GeometryManager.h"
#include "TOFBase/Geo.h"
#include "TRDBase/Geometry.h"
#include "O2Align/AlignmentDbg.h"

namespace trdtof
{
using namespace o2::align::residutils;

constexpr int NSect = 18, NTRDLr = 6, NTRDSt = 5, LrTOF = 6, DetTRD = 3, DetTOF = 4;
constexpr int NStripSM = o2::tof::Geo::NSTRIPXSECTOR;
constexpr int MaxTOFSlices = 10;
constexpr int SummaryBase = 200000;     // IDs of the per-sector summaries, above those of the per-chamber histograms
constexpr int ChamberDistBase = 300000; // IDs of the distributions of the mean residuals over TRD chambers / TOF strips

inline int histoID(int sect, int lr, int st, int iyz) { return sect * 10000 + lr * 1000 + st * 100 + iyz * 10; }
inline int summaryID(int lr, int col, int iyz) { return SummaryBase + lr * 1000 + col * 100 + iyz * 10; }

/// strips grouped in Z slices of the TOF sector, from the ideal geometry
struct TOFSlices {
  int nSlices = 0;
  std::vector<int> sliceOfStrip;              // by continuous strip number, -1 for missing strips
  std::vector<std::array<float, 3>> zLoHiR;   // per slice: Z min, Z max of the slice, mean radius of its strips
  std::vector<std::array<int, 2>> stripRange; // per slice and sector (index slice*NSect + sect): first, last strip number in the sector
};

TOFSlices makeTOFSlices(int nSlices)
{
  TOFSlices ts;
  ts.nSlices = nSlices;
  ts.sliceOfStrip.assign(NSect * NStripSM, -1);
  std::vector<float> zc(NSect * NStripSM, 0.f), rc(NSect * NStripSM, 0.f);
  float zMin = 1e9, zMax = -1e9;
  for (int isect = 0; isect < NSect; ++isect) {
    for (int istr = 0; istr < NStripSM; ++istr) {
      auto* pne = gGeoManager->GetAlignableEntry(Form("TOF/sm%02d/strip%02d", isect, istr + 1));
      if (!pne) {
        continue;
      }
      auto* pn = pne->GetPhysicalNode();
      if (!pn) {
        pn = gGeoManager->MakeAlignablePN(pne);
      }
      const double loc[3] = {0, 0, 0};
      double glo[3];
      pn->GetMatrix()->LocalToMaster(loc, glo);
      const int sid = isect * NStripSM + istr;
      zc[sid] = glo[2];
      rc[sid] = std::hypot(glo[0], glo[1]);
      zMin = std::min(zMin, zc[sid]);
      zMax = std::max(zMax, zc[sid]);
    }
  }
  const float halfPitch = 0.5f * (zMax - zMin) / (NStripSM - 1);
  zMin -= halfPitch;
  zMax += halfPitch;
  const float dz = (zMax - zMin) / nSlices;
  ts.zLoHiR.assign(nSlices, {0.f, 0.f, 0.f});
  std::vector<int> nStr(nSlices, 0);
  ts.stripRange.assign(nSlices * NSect, {NStripSM, -1});
  for (int is = 0; is < nSlices; ++is) {
    ts.zLoHiR[is][0] = zMin + is * dz;
    ts.zLoHiR[is][1] = zMin + (is + 1) * dz;
  }
  for (int sid = 0; sid < NSect * NStripSM; ++sid) {
    if (ts.sliceOfStrip[sid] < 0 && rc[sid] > 0.f) {
      const int is = std::min(nSlices - 1, std::max(0, int((zc[sid] - zMin) / dz)));
      ts.sliceOfStrip[sid] = is;
      ts.zLoHiR[is][2] += rc[sid];
      nStr[is]++;
      auto& rng = ts.stripRange[is * NSect + sid / NStripSM];
      rng[0] = std::min(rng[0], sid % NStripSM);
      rng[1] = std::max(rng[1], sid % NStripSM);
    }
  }
  for (int is = 0; is < nSlices; ++is) {
    ts.zLoHiR[is][2] = nStr[is] ? ts.zLoHiR[is][2] / nStr[is] : 380.f;
  }
  return ts;
}

/// books dY vs snp and dZ vs tgl for one chamber / slice, tgl in [tglMin, tglMax]
void bookPair(o2::HistoManager& hm, int id, const std::string& name, const std::string& title, int resType, int nSnp, float maxSnp,
              int nTgl, float tglMin, float tglMax, int nBinRes, float resRangeY, float resRangeZ)
{
  for (int iyz = 0; iyz < 2; ++iyz) {
    const std::string rname = fmt::format("d{}{}", iyz ? 'Z' : 'Y', ResTypeName[resType]);
    const std::string nm = fmt::format("{}_{}", name, rname);
    const std::string tit = fmt::format("{} {}", title, rname);
    const std::string ytit = fmt::format("{} (cm)", iyz ? "#DeltaZ" : "#DeltaY");
    TH2F* h2 = iyz == 0 ? new TH2F(nm.c_str(), fmt::format("{};snp;{}", tit, ytit).c_str(), nSnp, -maxSnp, maxSnp, nBinRes, -resRangeY, resRangeY)
                        : new TH2F(nm.c_str(), fmt::format("{};tg#lambda;{}", tit, ytit).c_str(), nTgl, tglMin, tglMax, nBinRes, -resRangeZ, resRangeZ);
    hm.addHisto(h2, id + iyz * 10);
  }
}

void bookHistos(o2::HistoManager& hm, const TOFSlices& ts, int resType, int nSnp, float maxSnp, int nTglBins, int nBinRes, float resRangeY, float resRangeZ)
{
  auto* trdGeo = o2::trd::Geometry::instance();
  for (int isect = 0; isect < NSect; ++isect) {
    for (int ilr = 0; ilr < NTRDLr; ++ilr) {
      for (int ist = 0; ist < NTRDSt; ++ist) {
        const auto symChamber = fmt::format("TRD/sm{:02d}/st{}/pl{}", isect, ist, ilr);
        if (!gGeoManager->GetAlignableEntry(symChamber.c_str())) { // missing chamber
          continue;
        }
        const int det = o2::trd::Geometry::getDetector(ilr, ist, isect);
        const float x = o2::trd::Geometry::getTime0(ilr);
        const float z0 = trdGeo->getRowEnd(ilr, ist), z1 = trdGeo->getRow0(ilr, ist);
        bookPair(hm, histoID(isect, ilr, ist, 0), fmt::format("trd_s{:02d}_l{}_st{}", isect, ilr, ist), fmt::format("{} ch{}", symChamber, det),
                 resType, nSnp, maxSnp, nTglBins, std::min(z0, z1) / x, std::max(z0, z1) / x, nBinRes, resRangeY, resRangeZ);
      }
    }
    for (int is = 0; is < ts.nSlices; ++is) {
      const auto& rng = ts.stripRange[is * NSect + isect];
      if (rng[1] < 0) {
        continue;
      }
      const auto& lim = ts.zLoHiR[is];
      bookPair(hm, histoID(isect, LrTOF, is, 0), fmt::format("tof_s{:02d}_z{}", isect, is), fmt::format("TOF/sm{:02d}/strip{}:{}", isect, rng[0], rng[1]),
               resType, nSnp, maxSnp, nTglBins, lim[0] / lim[2], lim[1] / lim[2], nBinRes, resRangeY, resRangeZ);
    }
  }
}

/// the ID of the TH2F receiving the point, -1 if the point is not TRD/TOF or has no booked histogram
int pointToHistoID(const o2::align::DbgPoint& p, const TOFSlices& ts)
{
  if (p.det == DetTRD && p.sens >= 0) {
    return histoID(p.sens / (NTRDLr * NTRDSt), p.sens % NTRDLr, (p.sens % (NTRDLr * NTRDSt)) / NTRDLr, 0);
  }
  if (p.det == DetTOF && p.sens >= 0 && p.sens < (int)ts.sliceOfStrip.size() && ts.sliceOfStrip[p.sens] >= 0) {
    return histoID(p.sens / NStripSM, LrTOF, ts.sliceOfStrip[p.sens], 0);
  }
  return -1;
}

/// ID of the distribution over chambers (iDet 0) / strips (iDet 1) of the mean residual: iyz 0 (Y) or 1 (Z)
inline int chamberDistID(int iDet, int iyz) { return ChamberDistBase + iDet * 100 + iyz * 10; }

/// per chamber / strip: number of points, sum of dY, sum of dZ
struct ChamberAcc {
  std::vector<std::array<double, 3>> trd = std::vector<std::array<double, 3>>(NSect * NTRDLr * NTRDSt, {0., 0., 0.});
  std::vector<std::array<double, 3>> tof = std::vector<std::array<double, 3>>(NSect * NStripSM, {0., 0., 0.});
};

/// books the 1D distributions of the per-chamber (TRD) and per-strip (TOF) mean dY, dZ, range +-meanRangeY/Z
void bookChamberDists(o2::HistoManager& hm, int resType, int nBins, float meanRangeY, float meanRangeZ)
{
  for (int idet = 0; idet < 2; ++idet) {
    for (int iyz = 0; iyz < 2; ++iyz) {
      const float rng = iyz ? meanRangeZ : meanRangeY;
      const std::string rname = fmt::format("d{}{}", iyz ? 'Z' : 'Y', ResTypeName[resType]);
      const std::string nm = fmt::format("{}_mean_{}", idet ? "tofStrips" : "trdChambers", rname);
      hm.addHisto(new TH1F(nm.c_str(), fmt::format("{} mean {};<{}> (cm);{}", idet ? "TOF strips" : "TRD chambers", rname, iyz ? "#DeltaZ" : "#DeltaY", idet ? "strips" : "chambers").c_str(), nBins, -rng, rng),
                  chamberDistID(idet, iyz));
    }
  }
}

/// fills the distributions of the mean residuals of the chambers / strips with at least minPts points
void fillChamberDists(o2::HistoManager& hm, const ChamberAcc& acc, int minPts)
{
  for (int idet = 0; idet < 2; ++idet) {
    for (const auto& a : (idet ? acc.tof : acc.trd)) {
      if (a[0] < std::max(1, minPts)) {
        continue;
      }
      for (int iyz = 0; iyz < 2; ++iyz) {
        if (auto* h = hm.getHisto(chamberDistID(idet, iyz))) {
          h->Fill(a[1 + iyz] / a[0]);
        }
      }
    }
  }
}

void fillHistos(TChain* chain, o2::HistoManager& hm, const TOFSlices& ts, int resType, bool onlyAccepted, long maxTracks, int minPtsChamber)
{
  ChamberAcc acc;
  auto* dt = new o2::align::DbgTrack;
  chain->SetBranchAddress("t", &dt);
  const long nEnt = maxTracks > 0 ? std::min<long>(maxTracks, chain->GetEntries()) : chain->GetEntries();
  for (long i = 0; i < nEnt; ++i) {
    chain->GetEntry(i);
    if (onlyAccepted && !dt->accepted) {
      continue;
    }
    const float tgl = dt->getTgl();
    for (const auto& p : dt->points) {
      if (!p.hasMeas()) {
        continue;
      }
      const int id = pointToHistoID(p, ts);
      if (id < 0) {
        continue;
      }
      float dy = p.dyPre, dz = p.dzPre;
      if (resType == 1) {
        if (p.sigYUnb <= 0.f) { // the unbiased residuals were not computed
          continue;
        }
        dy = p.dyUnb;
        dz = p.dzUnb;
      } else if (resType == 2) {
        dy = p.dyFit;
        dz = p.dzFit;
      }
      if (auto* hy = hm.getHisto2F(id)) {
        hy->Fill(p.snp, dy);
      }
      if (auto* hz = hm.getHisto2F(id + 10)) {
        hz->Fill(tgl, dz);
      }
      auto& vacc = p.det == DetTRD ? acc.trd : acc.tof;
      if (p.sens < (int)vacc.size()) {
        vacc[p.sens][0] += 1.;
        vacc[p.sens][1] += dy;
        vacc[p.sens][2] += dz;
      }
    }
  }
  delete dt;
  chain->ResetBranchAddresses();
  fillChamberDists(hm, acc, minPtsChamber);
}

/// per TRD layer and stack / TOF Z slice and per Y/Z: mean and sigma vs sector of the whole residual distribution of each chamber /
/// sector slice (fitWholeY), IDs summaryID(lr, col, iyz) + 1 (mean) / + 2 (sigma). Booked also if all sectors are empty.
void makeSectorSummaries(o2::HistoManager& hm, int minEntriesFit)
{
  for (int ilr = 0; ilr <= LrTOF; ++ilr) {
    const int nCol = ilr == LrTOF ? MaxTOFSlices : NTRDSt;
    for (int ic = 0; ic < nCol; ++ic) {
      // the TOF slices exist up to nTOFSlices of the filling; the tgl range of the slice is that of its dZ histograms
      TH2F* h2ref[2] = {nullptr, nullptr};
      for (int isect = 0; isect < NSect && !(h2ref[0] && h2ref[1]); ++isect) {
        for (int iyz = 0; iyz < 2; ++iyz) {
          if (!h2ref[iyz]) {
            h2ref[iyz] = hm.getHisto2F(histoID(isect, ilr, ic, iyz));
          }
        }
      }
      if (ilr == LrTOF && !h2ref[0] && !h2ref[1]) {
        continue;
      }
      for (int iyz = 0; iyz < 2; ++iyz) {
        const std::string res = h2ref[iyz] ? std::string(h2ref[iyz]->GetName()).substr(std::string(h2ref[iyz]->GetName()).rfind('_') + 1) : (iyz ? "dZ" : "dY");
        const std::string where = ilr == LrTOF ? (h2ref[1] ? fmt::format("TOF tg#lambda {:.2f}:{:.2f}", h2ref[1]->GetXaxis()->GetXmin(), h2ref[1]->GetXaxis()->GetXmax()) : fmt::format("TOF z{}", ic))
                                               : fmt::format("TRD L{} st{}", ilr, ic);
        const std::string base = ilr == LrTOF ? fmt::format("sumSect_tof_z{}_{}", ic, res) : fmt::format("sumSect_trd_l{}_st{}_{}", ilr, ic, res);
        auto* hmean = new TH1D(Form("%s_1", base.c_str()), Form("%s;sector;<%s> (cm)", where.c_str(), res.c_str()), NSect, -0.5, NSect - 0.5);
        auto* hsig = new TH1D(Form("%s_2", base.c_str()), Form("%s;sector;#sigma(%s) (cm)", where.c_str(), res.c_str()), NSect, -0.5, NSect - 0.5);
        for (int isect = 0; isect < NSect; ++isect) {
          auto* h2 = hm.getHisto2F(histoID(isect, ilr, ic, iyz));
          std::array<double, 4> r{};
          if (!h2 || !fitWholeY(h2, minEntriesFit, r)) {
            continue;
          }
          hmean->SetBinContent(isect + 1, r[0]);
          hmean->SetBinError(isect + 1, r[1]);
          hsig->SetBinContent(isect + 1, r[2]);
          hsig->SetBinError(isect + 1, r[3]);
        }
        const int id = summaryID(ilr, ic, iyz);
        hm.addHisto(hmean, id + 1);
        hm.addHisto(hsig, id + 2);
      }
    }
  }
}

/// mean/sigma of all the base 2D histograms of the manager, added with IDs +1/+2 (postProcessHisto), then the per-sector summaries
/// (makeSectorSummaries)
void postProcessHistos(o2::HistoManager& hm, int minSliceStat, int minEntriesFit)
{
  printf("Fitting histos\n");
  for (int isect = 0; isect < NSect; ++isect) {
    for (int ilr = 0; ilr <= LrTOF; ++ilr) {
      for (int ist = 0; ist < (ilr == LrTOF ? MaxTOFSlices : NTRDSt); ++ist) {
        for (int iyz = 0; iyz < 2; ++iyz) {
          postProcessHisto(hm, histoID(isect, ilr, ist, iyz), minSliceStat, minEntriesFit);
        }
      }
    }
  }
  makeSectorSummaries(hm, minEntriesFit);
}

} // namespace trdtof

/// Fill and fit the TRD/TOF residual histograms.
/// inpName   : debug_alg.root, or a text file with one root file per line
/// outName   : output file of the o2::HistoManager
/// geomName  : geometry file (alignable entries select the existing chambers/strips and give the TOF strip positions), "" = default
/// resType   : 0: dPre, 1: dUnb, 2: dFit
/// maxSnp, nSnp          : |snp| range and number of snp bins
/// nTglBins              : number of tgl bins (limits from the Z extent of the chamber / TOF slice divided by X)
/// nTOFSlices            : number of TOF Z slices
/// nBinRes, resRangeY/Z   : bins and half-ranges (cm) of the residual axes of dY and dZ, also the ranges of the gaussian fits
/// minEntriesFit         : histograms with fewer entries use the profile (mean and spread) instead of FitSlicesY
/// minSliceStat          : minimal number of non-empty bins in the slice to be fitted
/// minPtsChamber         : minimal number of points of a TRD chamber / TOF strip to enter the distribution of the mean residuals
///                         (range +-resRange/3, 100 bins)
/// onlyAccepted          : skip the tracks rejected by the chi2 cut of the GBL fit
/// maxTracks             : process at most that many tracks (<=0: all)
void TRDTOFResid(const char* inpName, const char* outName = "TRDTOFResid_hman.root", const char* geomName = "", int resType = 0,
                 float maxSnp = 0.4, int nSnp = 7, int nTglBins = 5, int nTOFSlices = 5, int nBinRes = 100, float resRangeY = 3,
                 float resRangeZ = 5, int minSliceStat = 3, int minEntriesFit = 100, bool onlyAccepted = true, long maxTracks = -1,
                 int minPtsChamber = 10)
{
  using namespace trdtof;
  if (nTOFSlices < 1 || nTOFSlices > MaxTOFSlices) {
    printf("nTOFSlices must be within 1:10\n");
    return;
  }
  if (resType < 0 || resType > 2) {
    printf("resType must be 0 (dPre), 1 (dUnb) or 2 (dFit)\n");
    return;
  }
  o2::base::GeometryManager::loadGeometry(geomName);
  auto* chain = loadDbgChain(inpName, "gbltrack");
  if (!chain) {
    return;
  }
  const auto ts = makeTOFSlices(nTOFSlices);
  o2::HistoManager hm("", outName);
  hm.SetName(gSystem->BaseName(outName));
  bookHistos(hm, ts, resType, nSnp, maxSnp, nTglBins, nBinRes, resRangeY, resRangeZ);
  bookChamberDists(hm, resType, 100, resRangeY / 3.f, resRangeZ / 3.f);
  fillHistos(chain, hm, ts, resType, onlyAccepted, maxTracks, minPtsChamber);
  delete chain;
  postProcessHistos(hm, minSliceStat, minEntriesFit);
  hm.write(outName);
  printf("Saved %d histograms to %s\n", hm.getNHistos(), outName);
}

//____________________________________________________________________________________________
// Drawing

namespace trdtof
{
/// range of a row of pads (one sector and layer, all stacks/slices and managers) from the bins with a successful fit:
/// mean: +-(|median| + NMads* MAD); sigma: [max(0, median - NMads* MAD), median + Mads* MAD]. Returns {0, 0} if there are no bins.
std::array<float, 2> rowRange(const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, int isect, int ilr, int nCol, int iyz, bool isSigma, float NMads = 6.f)
{
  std::vector<int> ids;
  for (int ic = 0; ic < nCol; ++ic) {
    ids.push_back(histoID(isect, ilr, ic, iyz) + 1 + isSigma);
  }
  return rangeFromIDs(hmv, ids, isSigma, NMads);
}

/// common range of one type (iyz, isSigma) of the per-sector summaries of the layers [lrMin, lrMax], all columns and managers:
/// mean: +-(|median| + Nmad MAD), sigma: [0, |median| + Nmad MAD]. Returns {0, 0} if there are no bins.
std::array<float, 2> summaryRange(const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, int lrMin, int lrMax, int iyz, bool isSigma, float NMads = 6.f)
{
  std::vector<int> ids;
  for (int ilr = lrMin; ilr <= lrMax; ++ilr) {
    for (int ic = 0; ic < MaxTOFSlices; ++ic) {
      ids.push_back(summaryID(ilr, ic, iyz) + 1 + isSigma);
    }
  }
  auto rng = rangeFromIDs(hmv, ids, isSigma, NMads);
  if (isSigma && rng[1] > rng[0]) { // the summaries of a whole detector start their sigma axis at 0
    rng[0] = 0.f;
  }
  return rng;
}

/// one page of per-sector summaries of layer ilr (TRD layer or TOF): 4 rows (mean dY, sigma dY, mean dZ, sigma dZ), one column per
/// TRD stack / TOF Z slice, all drawn even if empty. The frames of a row abut and have the same width: only the leftmost pad has a
/// left margin and the Y axis labels and title. ranges: vertical range of each row.
void drawSummaryPage(TCanvas& canv, const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, int ilr, int nCol, const std::array<std::array<float, 2>, 4>& ranges,
                     const std::vector<int>& colors, const std::vector<int>& markers)
{
  AbuttingPageConf conf;
  conf.header = ilr == LrTOF ? "TOF, per sector" : fmt::format("TRD layer {}, per sector", ilr);
  conf.namePrefix = fmt::format("sum{}", ilr);
  conf.nBinsX = NSect;
  conf.xMin = -0.5;
  conf.xMax = NSect - 0.5;
  conf.xTitle = "sector";
  conf.labelEvery = 3;
  conf.titleOf = [ilr](int, int ic) { return ilr == LrTOF ? fmt::format("TOF z{}", ic) : fmt::format("TRD L{} st{}", ilr, ic); };
  conf.yTitleOf = [](int ir, int) {
    const int iyz = ir / 2, isSigma = ir % 2;
    return std::string(isSigma ? (iyz ? "#sigma(dZ) (cm)" : "#sigma(dY) (cm)") : (iyz ? "<dZ> (cm)" : "<dY> (cm)"));
  };
  auto idOf = [ilr](int ir, int ic) { return summaryID(ilr, ic, ir / 2) + 1 + ir % 2; };
  drawAbuttingPage(canv, hmv, 4, nCol, idOf, {ranges.begin(), ranges.end()}, colors, markers, conf);
}

/// one page, 4 pads (TRD dY, TRD dZ, TOF dY, TOF dZ): distributions over chambers / strips of the mean residual, superimposed for
/// all the managers, the vertical maximum being that of the highest one. Pads without such histograms stay empty.
void drawChamberDistPage(TCanvas& canv, const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, const std::vector<int>& colors, const std::vector<int>& markers)
{
  canv.Clear();
  canv.Divide(2, 2, 0.001, 0.001);
  for (int idet = 0; idet < 2; ++idet) {
    for (int iyz = 0; iyz < 2; ++iyz) {
      canv.cd(idet * 2 + iyz + 1);
      gPad->SetLeftMargin(0.15);
      gPad->SetBottomMargin(0.14);
      gPad->SetGrid();
      const int id = chamberDistID(idet, iyz);
      std::vector<TH1*> clones;
      double hmax = 0.;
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
        hmax = std::max(hmax, hc->GetMaximum());
        clones.push_back(hc);
      }
      for (size_t k = 0; k < clones.size(); ++k) {
        clones[k]->SetMinimum(0.);
        clones[k]->SetMaximum(hmax > 0. ? 1.15 * hmax : 1.);
        clones[k]->GetXaxis()->SetTitleSize(0.05);
        clones[k]->GetYaxis()->SetTitleSize(0.05);
        clones[k]->Draw(k ? "HIST SAME" : "HIST");
      }
      if (idet == 0 && iyz == 0 && !clones.empty()) {
        makeLegend(hmv, colors, markers, 0.6, 0.7, 0.95, 0.9, 1)->Draw();
      }
    }
  }
  canv.cd(0);
}

} // namespace trdtof

/// Superimpose the HistoManagers listed in the CheckResidConfig keys ext_hm_list, ext_leg_list, ext_color_list, ext_marker_list
/// (same format as in the --configKeyValues of o2-check-resid-workfow --draw-external-only, e.g. in varia/redrawCheckResid.sh), written
/// by TRDTOFResid, into pdfName: one page per sector and TRD layer / TOF, 4 rows (mean dY, sigma dY, mean dZ, sigma dZ) and
/// one column per TRD stack / TOF Z slice, preceded by one page of per-sector summaries per TRD layer and one for TOF, in the same
/// layout, with abutting pads and all the pads drawn even if empty. Managers written without the summaries get them computed here.
/// cfgKeyValues : "checkresid.ext_hm_list=a.root,b.root;checkresid.ext_leg_list=...;..." (empty: the keys are taken as they are)
/// rerunPostProcess : refit/reconvert the 2D histograms of the loaded managers (minSliceStat, minEntriesFit as in TRDTOFResid)
/// maxMeanY, maxSigY, maxMeanZ, maxSigZ : fixed vertical ranges (cm), 0 = automatic: per row of a page (all stacks and managers)
///   median and MAD of the plotted bins, mean: +-(|median| + 4 MAD), sigma: [max(0, median - 4 MAD), median + 4 MAD];
///   for the summary pages the range is common to all the summaries of one type of TRD (resp. TOF), from all its layers, columns
///   and managers: mean: +-(|median| + 6 MAD), sigma: [0, |median| + 6 MAD]
void drawTRDTOFResid(const char* cfgKeyValues = "", const char* pdfName = "TRDTOFResid.pdf", bool rerunPostProcess = false, float maxMeanY = 0.f,
                     float maxSigY = 0.f, float maxMeanZ = 0.f, float maxSigZ = 0.f, int sectMin = 0, int sectMax = 17, int minSliceStat = 3,
                     int minEntriesFit = 100, float NMads = 6.)
{
  using namespace trdtof;
  auto lm = loadManagers(cfgKeyValues, [rerunPostProcess, minSliceStat, minEntriesFit](o2::HistoManager& hm) {
    if (rerunPostProcess) {
      postProcessHistos(hm, minSliceStat, minEntriesFit);
    } else if (!hm.getHisto(summaryID(0, 0, 0) + 1)) { // written before the per-sector summaries existed
      makeSectorSummaries(hm, minEntriesFit);
    }
  });
  if (lm.empty()) {
    return;
  }
  const auto& hmv = lm.hm;
  const auto& hmColor = lm.color;
  const auto& hmMarker = lm.marker;
  const int nhm = lm.size();

  gStyle->SetOptStat(0);
  gStyle->SetTitleFontSize(0.06);
  gStyle->SetTitleW(0.95);
  gStyle->SetTitleX(0.5);
  gStyle->SetTitleAlign(23);
  // pages: sector and layer with at least one histogram, nCol = number of columns (TRD stacks or TOF Z slices) to draw
  struct Page {
    int sect, lr, nCol;
  };
  std::vector<Page> pages;
  for (int isect = sectMin; isect <= sectMax; ++isect) {
    for (int ilr = 0; ilr <= LrTOF; ++ilr) {
      int nCol = 0;
      for (int ist = 0; ist < (ilr == LrTOF ? MaxTOFSlices : NTRDSt); ++ist) {
        for (const auto& hm : hmv) {
          if (hm && hm->getHisto(histoID(isect, ilr, ist, 0) + 1)) {
            nCol = ist + 1;
          }
        }
      }
      if (nCol) {
        nCol = ilr == LrTOF ? nCol : NTRDSt; // all the stacks of a TRD layer
        pages.push_back({isect, ilr, nCol});
      }
    }
  }
  // per-sector summary pages: every TRD layer, TOF if any manager has its summaries; nCol as above
  std::vector<std::array<int, 2>> sumPages;
  for (int ilr = 0; ilr <= LrTOF; ++ilr) {
    int nCol = 0;
    for (int ic = 0; ic < (ilr == LrTOF ? MaxTOFSlices : NTRDSt); ++ic) {
      for (const auto& hm : hmv) {
        if (hm && hm->getHisto(summaryID(ilr, ic, 0) + 1)) {
          nCol = ic + 1;
        }
      }
    }
    if (nCol) {
      sumPages.push_back({ilr, ilr == LrTOF ? nCol : NTRDSt});
    }
  }
  bool haveChDist = false;
  for (const auto& hm : hmv) {
    haveChDist |= hm && hm->getHisto(chamberDistID(0, 0)) != nullptr;
  }
  const int nPages = haveChDist + sumPages.size() + pages.size();
  if (!nPages) {
    printf("No histograms to draw\n");
    return;
  }
  TCanvas canv("ctrdtof", "", 2000, 2600); // same aspect ratio as the ROOT pdf page (20x26), else the content is misplaced
  canv.SetCanvasSize(2000, 2600);          // the exact size, w/o it the pdf content is shifted
  int iPage = 0;
  auto printPage = [&]() {
    const char* flag = iPage == 0 ? "(" : (iPage + 1 == nPages ? ")" : "");
    canv.Print(nPages == 1 ? pdfName : Form("%s%s", pdfName, flag));
    iPage++;
  };
  const float rowMax[4] = {maxMeanY, maxSigY, maxMeanZ, maxSigZ};
  // the same vertical range for all the summaries of one type of a detector (TRD layers / TOF)
  std::array<std::array<float, 2>, 4> sumRangeTRD{}, sumRangeTOF{};
  for (int ir = 0; ir < 4; ++ir) {
    const int iyz = ir / 2, isSigma = ir % 2;
    sumRangeTRD[ir] = summaryRange(hmv, 0, NTRDLr - 1, iyz, isSigma, NMads);
    sumRangeTOF[ir] = summaryRange(hmv, LrTOF, LrTOF, iyz, isSigma, NMads);
    for (auto* rng : {&sumRangeTRD[ir], &sumRangeTOF[ir]}) {
      if (rowMax[ir] > 0.f) { // explicit fixed range overrides the median/MAD one
        *rng = {isSigma ? 0.f : -rowMax[ir], rowMax[ir]};
      } else if ((*rng)[1] <= (*rng)[0]) { // no fitted bin at all
        *rng = {isSigma ? 0.f : -1.f, 1.f};
      }
    }
  }
  if (haveChDist) {
    drawChamberDistPage(canv, hmv, hmColor, hmMarker);
    printPage();
  }
  for (const auto& [ilr, nCol] : sumPages) {
    drawSummaryPage(canv, hmv, ilr, nCol, ilr == LrTOF ? sumRangeTOF : sumRangeTRD, hmColor, hmMarker);
    printPage();
  }
  for (size_t ip = 0; ip < pages.size(); ++ip) {
    const auto [isect, ilr, nCol] = pages[ip];
    canv.Clear();
    canv.Divide(nCol, 4, 0.001, 0.001);
    bool legDrawn = false;
    for (int ir = 0; ir < 4; ++ir) {
      const int iyz = ir / 2, isSigma = ir % 2;
      std::array<float, 2> yRange = rowRange(hmv, isect, ilr, nCol, iyz, isSigma, NMads);
      if (rowMax[ir] > 0.f) { // explicit fixed range overrides the median/MAD one
        yRange = {isSigma ? 0.f : -rowMax[ir], rowMax[ir]};
      }
      for (int ic = 0; ic < nCol; ++ic) {
        canv.cd(ir * nCol + ic + 1);
        std::vector<TGraphErrors*> drawn;
        drawOnPad(hmv, histoID(isect, ilr, ic, iyz) + 1 + isSigma, isSigma, yRange, hmColor, hmMarker, drawn);
        if (legDrawn || std::none_of(drawn.begin(), drawn.end(), [](const TGraphErrors* g) { return g != nullptr; })) {
          continue;
        }
        auto* lg = makeLegend(hmv, hmColor, hmMarker, 0.12, 0.13, 0.9, 0.13 + std::min(0.5f, nhm * 0.2f / 3.f), std::round(nhm / 2));
        lg->Draw();
        legDrawn = true;
      }
    }
    canv.cd(0);
    printPage();
  }
  printf("Wrote %d pages to %s\n", nPages, pdfName);
}

/// Called by ROOT when the macro is given as `root TRDTOFResid.C+ -e '...'` (the function named as the file is executed): only loads the macro.
void TRDTOFResid()
{
  printf("TRDTOFResid(inp, out, geom, resType, ...) fills and fits, drawTRDTOFResid(cfgKeyValues, pdf, ...) draws, see the header of TRDTOFResid.C\n");
}

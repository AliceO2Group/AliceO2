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

// Detector-agnostic helpers of the residual macros built on the `gbltrack` tree of debug_alg.root (see doc/DebugInfo.md) and on
// o2::HistoManager: TRDTOFResid.C (barrel TRD/TOF) and MFTResid.C (forward MFT). Nothing here knows about a detector: the
// binning, the residual definition and the histogram IDs belong to the macros.
//
// - input:       loadDbgChain, loadManagers (the CheckResidConfig ext_* keys, as `o2-check-resid-workfow --draw-external-only`)
// - fitting:     isGoodGausFit, profileToTH1, fitSlicesWithFallback, fitWholeY
// - ranges:      collectFitted, median, medianMAD, rangeFromIDs
// - drawing:     parseColor, fittedBinsGraph, makeFrame, makeLegend, drawOnPad, drawAbuttingPage
//
// Everything is inline, so several macros including this header may be loaded in the same ROOT session.

#ifndef O2_ALIGN_RESIDHISTOUTILS_H
#define O2_ALIGN_RESIDHISTOUTILS_H

#include <TCanvas.h>
#include <TChain.h>
#include <TF1.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TH1.h>
#include <TH2F.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLegendEntry.h>
#include <TObjArray.h>
#include <TPad.h>
#include <TProfile.h>
#include <TString.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include "CommonUtils/StringUtils.h"
#include "GlobalTrackingStudy/CheckResidConfig.h"
#include "GlobalTrackingStudy/HistoManager.h"

namespace o2::align::residutils
{

/// names of the residual types of DbgPoint: dyPre/dzPre, dyUnb/dzUnb, dyFit/dzFit
inline constexpr std::array<const char*, 3> ResTypeName{"Pre", "Unb", "Fit"};

//____________________________________________________________________________________________
// Input

/// chain of the `chName` trees from a root file or from a text file with one root file per line (not recursive)
inline TChain* loadDbgChain(const char* inpData, const char* chName)
{
  auto* chain = new TChain(chName);
  TString inp = inpData;
  if (inp.EndsWith(".root")) {
    chain->AddFile(inpData);
  } else {
    std::ifstream inpf(inpData);
    if (!inpf.good()) {
      printf("Failed on input filename %s\n", inpData);
      delete chain;
      return nullptr;
    }
    TString flName;
    while (flName.ReadLine(inpf)) {
      flName = flName.Strip(TString::kBoth, ' ');
      if (flName.IsNull() || flName.BeginsWith("//") || flName.BeginsWith("#")) {
        continue;
      }
      flName = flName.Strip(TString::kBoth, ',');
      flName = flName.Strip(TString::kBoth, '"');
      printf("Adding %s\n", flName.Data());
      chain->AddFile(flName.Data());
    }
  }
  if (chain->GetEntries() < 1) {
    printf("Obtained chain is empty\n");
    delete chain;
    return nullptr;
  }
  printf("Opened %s chain with %lld entries\n", chName, chain->GetEntries());
  return chain;
}

//____________________________________________________________________________________________
// Fitting

/// a gaussian fit result is accepted if its mean is within the fit window [-rng, rng] and its sigma within (0, rng]
inline bool isGoodGausFit(double mean, double meanErr, double sigma, double rng)
{
  return std::isfinite(mean) && std::isfinite(meanErr) && std::isfinite(sigma) && meanErr > 0. && std::abs(mean) <= rng && sigma > 0. && sigma <= rng;
}

/// profile of the 2D histogram converted to TH1D: mean (error of the mean) or sigma (spread, error sigma/sqrt(2n)) per bin; empty bins have zero error
inline TH1* profileToTH1(TH2F* h2, bool sigma, const char* name)
{
  auto* prf = h2->ProfileX(Form("%s_pfx%d", h2->GetName(), (int)sigma), 1, -1, sigma ? "s" : "");
  auto* h1 = new TH1D(name, h2->GetTitle(), h2->GetNbinsX(), h2->GetXaxis()->GetXmin(), h2->GetXaxis()->GetXmax());
  h1->SetDirectory(nullptr);
  for (int i = 1; i <= h1->GetNbinsX(); ++i) {
    const double n = prf->GetBinEntries(i);
    if (n < 2) { // the spread of a single entry is undefined
      continue;
    }
    h1->SetBinContent(i, sigma ? prf->GetBinError(i) : prf->GetBinContent(i));
    h1->SetBinError(i, sigma ? prf->GetBinError(i) / std::sqrt(2. * n) : prf->GetBinError(i));
  }
  delete prf;
  return h1;
}

/// FitSlicesY of h2 (gaus within the Y range of the histogram) into hmean / hsig; a fitted slice failing isGoodGausFit is replaced
/// by its profile mean and spread (or cleared if the slice has fewer than 2 entries)
inline void fitSlicesWithFallback(TH2F* h2, int minSliceStat, TH1*& hmean, TH1*& hsig)
{
  TObjArray arr;
  arr.SetOwner(true);
  const double rng = h2->GetYaxis()->GetXmax();
  TF1 gs("gs", "gaus", -rng, rng);
  h2->FitSlicesY(&gs, 0, -1, minSliceStat, "QNR", &arr);
  hmean = (TH1*)arr.RemoveAt(1);
  hsig = (TH1*)arr.RemoveAt(2);
  arr.Delete();
  if (!hmean || !hsig) {
    return;
  }
  std::unique_ptr<TH1> pmean(profileToTH1(h2, false, Form("%s_pm", h2->GetName()))), psig(profileToTH1(h2, true, Form("%s_ps", h2->GetName())));
  int nRepl = 0;
  for (int ib = 1; ib <= hmean->GetNbinsX(); ++ib) {
    const bool fitted = hmean->GetBinContent(ib) != 0. || hmean->GetBinError(ib) != 0.;
    const double sig = std::abs(hsig->GetBinContent(ib));
    if (!fitted || isGoodGausFit(hmean->GetBinContent(ib), hmean->GetBinError(ib), sig, rng)) {
      hsig->SetBinContent(ib, sig);
      continue;
    }
    hmean->SetBinContent(ib, pmean->GetBinContent(ib));
    hmean->SetBinError(ib, pmean->GetBinError(ib));
    hsig->SetBinContent(ib, psig->GetBinContent(ib));
    hsig->SetBinError(ib, psig->GetBinError(ib));
    nRepl++;
  }
  if (nRepl) {
    printf("%s: %d failed slice fit(s) replaced by the profile\n", h2->GetName(), nRepl);
  }
}

/// mean, sigma and their errors of the whole Y distribution of h2: gaussian fit within the Y range if it has at least minEntriesFit
/// entries and the fit is good (isGoodGausFit), otherwise the mean and the standard deviation. False if fewer than 2 entries.
inline bool fitWholeY(TH2F* h2, int minEntriesFit, std::array<double, 4>& res)
{
  std::unique_ptr<TH1D> proj(h2->ProjectionY(Form("%s_py", h2->GetName()), 1, h2->GetNbinsX()));
  proj->SetDirectory(nullptr);
  const double n = proj->GetEntries();
  if (n < 2) {
    return false;
  }
  const double rng = h2->GetYaxis()->GetXmax();
  if (n >= minEntriesFit) {
    TF1 gs("gsw", "gaus", -rng, rng);
    gs.SetParameters(proj->GetMaximum(), proj->GetMean(), proj->GetStdDev());
    if (proj->Fit(&gs, "QNR0") == 0) {
      const double sig = std::abs(gs.GetParameter(2));
      if (isGoodGausFit(gs.GetParameter(1), gs.GetParError(1), sig, rng)) {
        res = {gs.GetParameter(1), gs.GetParError(1), sig, gs.GetParError(2)};
        return true;
      }
    }
  }
  const double sd = proj->GetStdDev();
  res = {proj->GetMean(), sd / std::sqrt(n), sd, sd / std::sqrt(2. * n)};
  return true;
}

/// mean and sigma of the 2D histogram `id` of the manager, added with the IDs id+1 / id+2: FitSlicesY with the profile fallback for
/// the failed slices (fitSlicesWithFallback) if it has at least minEntriesFit entries, otherwise the profile converted to TH1D
/// (mean and spread). Does nothing if the histogram does not exist or is empty.
inline void postProcessHisto(o2::HistoManager& hm, int id, int minSliceStat, int minEntriesFit)
{
  auto* h2 = hm.getHisto2F(id);
  if (!h2 || h2->GetEntries() < 1) {
    return;
  }
  TH1 *hmean = nullptr, *hsig = nullptr;
  if (h2->GetEntries() < minEntriesFit) {
    hmean = profileToTH1(h2, false, Form("%s_1", h2->GetName()));
    hsig = profileToTH1(h2, true, Form("%s_2", h2->GetName()));
  } else {
    fitSlicesWithFallback(h2, minSliceStat, hmean, hsig);
  }
  if (hmean) {
    hmean->SetTitle(Form("<%s>", h2->GetTitle()));
    hmean->SetXTitle(h2->GetXaxis()->GetTitle());
    hmean->SetYTitle(Form("<%s>", h2->GetYaxis()->GetTitle()));
    hm.addHisto(hmean, id + 1);
  }
  if (hsig) {
    hsig->SetTitle(Form("#sigma(%s)", h2->GetTitle()));
    hsig->SetXTitle(h2->GetXaxis()->GetTitle());
    hsig->SetYTitle(Form("#sigma(%s)", h2->GetYaxis()->GetTitle()));
    hm.addHisto(hsig, id + 2);
  }
}

//____________________________________________________________________________________________
// Ranges

/// appends the contents of the bins with an error (i.e. a successful fit) of the histograms with the given ID of all the managers
inline void collectFitted(const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, int id, std::vector<double>& vals)
{
  for (const auto& hm : hmv) {
    auto* h = hm ? hm->getHisto(id) : nullptr;
    if (!h) {
      continue;
    }
    for (int ib = 1; ib <= h->GetNbinsX(); ++ib) {
      if (h->GetBinError(ib) > 0.) {
        vals.push_back(h->GetBinContent(ib));
      }
    }
  }
}

/// median of v (reordered)
inline double median(std::vector<double>& v)
{
  const size_t n = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + n, v.end());
  double m = v[n];
  if (v.size() % 2 == 0) {
    m = 0.5 * (m + *std::max_element(v.begin(), v.begin() + n));
  }
  return m;
}

/// median and MAD of vals (reordered and overwritten), {0, 0} if empty
inline std::array<double, 2> medianMAD(std::vector<double>& vals)
{
  if (vals.empty()) {
    return {0., 0.};
  }
  const double med = median(vals);
  for (auto& v : vals) {
    v = std::abs(v - med);
  }
  return {med, median(vals)};
}

/// vertical range covering the bins with a successful fit of the histograms `ids` of all the managers, from their median and MAD:
/// mean: +-(|median| + NMads* MAD); sigma: [max(0, median - NMads* MAD), median + NMads* MAD]. Returns {0, 0} if there are no bins.
inline std::array<float, 2> rangeFromIDs(const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, const std::vector<int>& ids, bool isSigma, float NMads = 6.f)
{
  std::vector<double> vals;
  for (int id : ids) {
    collectFitted(hmv, id, vals);
  }
  if (vals.empty()) {
    return {0.f, 0.f};
  }
  const auto [med, mad] = medianMAD(vals);
  if (isSigma) {
    return {(float)std::max(0., med - NMads * mad), (float)(med + NMads * mad)};
  }
  const float lim = std::abs(med) + NMads * mad;
  return {-lim, lim};
}

//____________________________________________________________________________________________
// Drawing

/// the same EColor name parsing as CheckResidSpec::drawHistos
inline std::optional<int> parseColor(const std::string& token)
{
  static constexpr std::array<std::pair<std::string_view, int>, 15> rootColors{{{"kWhite", kWhite}, {"kBlack", kBlack}, {"kGray", kGray}, {"kRed", kRed}, {"kGreen", kGreen}, {"kBlue", kBlue}, {"kYellow", kYellow}, {"kMagenta", kMagenta}, {"kCyan", kCyan}, {"kOrange", kOrange}, {"kSpring", kSpring}, {"kTeal", kTeal}, {"kAzure", kAzure}, {"kViolet", kViolet}, {"kPink", kPink}}};
  std::string normalized;
  for (unsigned char ch : token) {
    if (!std::isspace(ch)) {
      normalized.push_back(ch);
    }
  }
  for (const auto& [name, value] : rootColors) {
    if (normalized.compare(0, name.size(), name) != 0) {
      continue;
    }
    const auto increment = std::string_view(normalized).substr(name.size());
    if (increment.empty()) {
      return value;
    }
    if (increment.size() < 2 || (increment.front() != '+' && increment.front() != '-')) {
      return std::nullopt;
    }
    int offset = 0;
    const auto* begin = increment.data() + 1;
    const auto* end = increment.data() + increment.size();
    auto [parsedEnd, error] = std::from_chars(begin, end, offset);
    if (error != std::errc{} || parsedEnd != end) {
      return std::nullopt;
    }
    return increment.front() == '-' ? value - offset : value + offset;
  }
  return std::nullopt;
}

/// graph of the bins of h with an error (i.e. a successful fit), shifted by dx
inline TGraphErrors* fittedBinsGraph(const TH1* h, int color, int marker, double dx = 0.)
{
  auto* gr = new TGraphErrors();
  for (int ib = 1; ib <= h->GetNbinsX(); ++ib) {
    if (h->GetBinError(ib) > 0.) {
      const int n = gr->GetN();
      gr->SetPoint(n, h->GetBinCenter(ib) + dx, h->GetBinContent(ib));
      gr->SetPointError(n, 0., h->GetBinError(ib));
    }
  }
  gr->SetMarkerStyle(marker);
  gr->SetMarkerSize(1.2);
  gr->SetLineWidth(2);
  gr->SetMarkerColor(color);
  gr->SetLineColor(color);
  return gr;
}

/// frame histogram (drawn empty, its line clipped away) with the binning, the titles and the vertical range [lo, hi]
inline TH1F* makeFrame(const char* name, const char* title, int nb, double xmin, double xmax, const char* xtit, const char* ytit, float lo, float hi)
{
  auto* frame = new TH1F(name, title, nb, xmin, xmax);
  frame->SetDirectory(nullptr);
  frame->SetStats(false);
  frame->SetXTitle(xtit);
  frame->SetYTitle(ytit);
  frame->SetMinimum(lo);
  frame->SetMaximum(hi);
  for (int ib = 1; ib <= nb; ++ib) {
    frame->SetBinContent(ib, lo - 10. * (hi - lo));
  }
  frame->SetLineColorAlpha(kWhite, 0.);
  return frame;
}

/// legend with one entry per loaded manager (owned by the current pad)
inline TLegend* makeLegend(const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, const std::vector<int>& colors, const std::vector<int>& markers,
                           double x1, double y1, double x2, double y2, int nColumns)
{
  auto* lg = new TLegend(x1, y1, x2, y2);
  lg->SetNColumns(std::max(1, nColumns));
  lg->SetFillStyle(0);
  lg->SetBorderSize(0);
  for (size_t i = 0; i < hmv.size(); ++i) {
    if (hmv[i]) {
      auto* mk = new TGraph(); // legend marker
      mk->SetMarkerStyle(markers[i]);
      mk->SetMarkerColor(colors[i]);
      mk->SetLineColor(colors[i]);
      lg->AddEntry(mk, hmv[i]->GetName(), "lp")->SetTextColor(colors[i]);
    }
  }
  return lg;
}

/// draws, superimposed, the histograms with the given ID of all the managers on the current pad, skipping the bins w/o a successful
/// fit; yRange (lo < hi) is the vertical range, otherwise it is set from the content.
/// Returns in `drawn` the graph of each manager actually drawn (the pad owns them).
inline void drawOnPad(const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, int id, bool isSigma, std::array<float, 2> yRange,
                      const std::vector<int>& colors, const std::vector<int>& markers, std::vector<TGraphErrors*>& drawn)
{
  drawn.assign(hmv.size(), nullptr);
  float vmin = 1e9, vmax = -1e9;
  const TH1* href = nullptr;
  for (size_t i = 0; i < hmv.size(); ++i) {
    auto* h = hmv[i] ? hmv[i]->getHisto(id) : nullptr;
    if (!h) {
      continue;
    }
    drawn[i] = fittedBinsGraph(h, colors[i], markers[i]);
    for (int ib = 1; ib <= h->GetNbinsX(); ++ib) {
      if (h->GetBinError(ib) > 0.) {
        vmin = std::min(vmin, (float)(h->GetBinContent(ib) - h->GetBinError(ib)));
        vmax = std::max(vmax, (float)(h->GetBinContent(ib) + h->GetBinError(ib)));
      }
    }
    if (!href) {
      href = h;
    }
  }
  if (!href) {
    return;
  }
  float lo = vmin, hi = vmax;
  if (yRange[1] > yRange[0]) {
    lo = yRange[0];
    hi = yRange[1];
  } else if (vmax > vmin) {
    const float mrg = 0.15f * (vmax - vmin);
    lo = isSigma ? 0.f : vmin - mrg;
    hi = vmax + mrg;
  } else {
    lo = isSigma ? 0.f : -1.f;
    hi = 1.f;
  }
  auto* frame = makeFrame(Form("%s_frame", href->GetName()), href->GetTitle(), href->GetNbinsX(), href->GetXaxis()->GetXmin(), href->GetXaxis()->GetXmax(),
                          href->GetXaxis()->GetTitle(), href->GetYaxis()->GetTitle(), lo, hi);
  gPad->SetLeftMargin(0.2);
  gPad->SetBottomMargin(0.17);
  gPad->SetTopMargin(0.1);
  gPad->SetRightMargin(0.03);
  for (auto* ax : {frame->GetXaxis(), frame->GetYaxis()}) {
    ax->SetTitleSize(0.065);
    ax->SetLabelSize(0.055);
  }
  frame->GetXaxis()->SetTitleOffset(1.1);
  frame->GetYaxis()->SetTitleOffset(1.5);
  frame->Draw();
  for (auto* gr : drawn) {
    if (gr && gr->GetN()) {
      gr->Draw("P");
    }
  }
  gPad->SetGrid();
}

/// Layout of one page of `nRow` x `nCol` abutting pads, all drawn even if empty, the histograms of all the managers superimposed.
/// The frames of a row abut and have the same width: only the leftmost pad has a left margin and the Y axis labels and title.
/// idOf(ir, ic) gives the histogram ID of the pad; titleOf / yTitleOf are used only where no manager has that histogram, as are the
/// fallback binning (nBinsX, xMin, xMax) and xTitle; `ranges` is the vertical range of each row. If labelEvery > 0 the X axis is
/// labelled with the integer bin index (0-based), every labelEvery-th bin, instead of the axis values.
struct AbuttingPageConf {
  std::string header;                            // page header
  std::string namePrefix{"pab"};                 // prefix making the pad and frame names of the page unique
  int nBinsX{1};                                 // fallback binning, used for a pad no manager has a histogram for
  double xMin{0.}, xMax{1.};                     //
  std::string xTitle;                            // fallback X title
  int labelEvery{0};                             // >0: integer bin labels (0-based) every that many bins
  std::function<std::string(int, int)> titleOf;  // fallback pad title
  std::function<std::string(int, int)> yTitleOf; // fallback Y title
};

inline void drawAbuttingPage(TCanvas& canv, const std::vector<std::unique_ptr<o2::HistoManager>>& hmv, int nRow, int nCol,
                             const std::function<int(int, int)>& idOf, const std::vector<std::array<float, 2>>& ranges,
                             const std::vector<int>& colors, const std::vector<int>& markers, const AbuttingPageConf& conf)
{
  constexpr double XL = 0.08, XR = 0.01, YT = 0.04, YB = 0.005; // canvas fractions: left (Y axis), right, top (header), bottom
  constexpr double PadTop = 0.09, PadBot = 0.18;                // pad margins (fractions of the pad height)
  constexpr int LabSize = 26, TitSize = 30;                     // pixels, font precision 3: the same on pads of different widths
  canv.Clear();
  canv.cd();
  const double w = (1. - XL - XR) / nCol, h = (1. - YT - YB) / nRow;
  auto* hdr = new TLatex(0.5, 1. - 0.45 * YT, conf.header.c_str());
  hdr->SetNDC();
  hdr->SetTextFont(63);
  hdr->SetTextSize(40);
  hdr->SetTextAlign(22);
  hdr->Draw();
  canv.cd();
  makeLegend(hmv, colors, markers, 0.70, 1. - 0.9 * YT, 1. - XR, 1. - 0.1 * YT, hmv.size())->Draw();
  for (int ir = 0; ir < nRow; ++ir) {
    const auto [lo, hi] = ranges[ir];
    for (int ic = 0; ic < nCol; ++ic) {
      const double x1 = ic == 0 ? 0. : XL + ic * w, x2 = XL + (ic + 1) * w + (ic == nCol - 1 ? XR : 0.);
      const double y2 = 1. - YT - ir * h, y1 = y2 - h;
      canv.cd();
      auto* pad = new TPad(Form("%s_%d_%d", conf.namePrefix.c_str(), ir, ic), "", x1, y1, x2, y2);
      pad->SetLeftMargin(ic == 0 ? XL / (x2 - x1) : 0.);
      pad->SetRightMargin(ic == nCol - 1 ? XR / (x2 - x1) : 0.);
      pad->SetTopMargin(PadTop);
      pad->SetBottomMargin(PadBot);
      pad->SetFillStyle(4000);
      pad->Draw();
      pad->cd();
      const int id = idOf(ir, ic);
      const TH1* href = nullptr;
      for (const auto& hm : hmv) {
        if (!href && hm) {
          href = hm->getHisto(id);
        }
      }
      const std::string title = href ? href->GetTitle() : (conf.titleOf ? conf.titleOf(ir, ic) : std::string());
      const std::string ytit = href ? href->GetYaxis()->GetTitle() : (conf.yTitleOf ? conf.yTitleOf(ir, ic) : std::string());
      const std::string xtit = href ? href->GetXaxis()->GetTitle() : conf.xTitle;
      const int nb = href ? href->GetNbinsX() : conf.nBinsX;
      const double xmn = href ? href->GetXaxis()->GetXmin() : conf.xMin, xmx = href ? href->GetXaxis()->GetXmax() : conf.xMax;
      auto* frame = makeFrame(Form("f%s_%d_%d", conf.namePrefix.c_str(), ir, ic), "", nb, xmn, xmx, xtit.c_str(), ytit.c_str(), lo, hi);
      for (auto* ax : {frame->GetXaxis(), frame->GetYaxis()}) {
        ax->SetLabelFont(43);
        ax->SetLabelSize(LabSize);
        ax->SetTitleFont(43);
        ax->SetTitleSize(TitSize);
        ax->CenterTitle();
      }
      frame->GetXaxis()->SetTitleOffset(1.8);
      frame->GetYaxis()->SetTitleOffset(2.8);
      if (conf.labelEvery > 0) { // integer bin labels at the bin centres, every labelEvery-th one
        for (int ib = 0; ib < nb; ++ib) {
          frame->GetXaxis()->SetBinLabel(ib + 1, ib % conf.labelEvery ? "" : Form("%d", ib));
        }
        frame->GetXaxis()->LabelsOption("h");
      }
      if (ic) { // the Y axis is labelled only on the leftmost pad
        frame->GetYaxis()->SetLabelSize(0);
        frame->GetYaxis()->SetTitleSize(0);
      }
      frame->Draw();
      for (size_t i = 0; i < hmv.size(); ++i) {
        auto* hs = hmv[i] ? hmv[i]->getHisto(id) : nullptr;
        if (hs) { // managers side by side
          auto* gr = fittedBinsGraph(hs, colors[i], markers[i], 0.25 * (i - 0.5 * (hmv.size() - 1)) / std::max<size_t>(1, hmv.size() - 1));
          if (gr->GetN()) {
            gr->Draw("P");
          }
        }
      }
      pad->SetGrid();
      const double lm = pad->GetLeftMargin(), rm = pad->GetRightMargin();
      auto* tl = new TLatex(0.5 * (lm + 1. - rm), 1. - 0.5 * PadTop, title.c_str());
      tl->SetNDC();
      tl->SetTextFont(43);
      tl->SetTextSize(TitSize);
      tl->SetTextAlign(22);
      tl->Draw();
    }
  }
  canv.cd();
}

//____________________________________________________________________________________________
// The managers to superimpose

/// the HistoManagers to superimpose, with the color and marker of each
struct LoadedManagers {
  std::vector<std::unique_ptr<o2::HistoManager>> hm; // a failed load leaves a null entry
  std::vector<int> color, marker;
  size_t size() const { return hm.size(); }
  bool empty() const { return hm.empty(); }
};

/// Loads the HistoManagers listed in the CheckResidConfig keys ext_hm_list, ext_leg_list, ext_color_list, ext_marker_list (the same
/// format as in the --configKeyValues of `o2-check-resid-workfow --draw-external-only`, e.g. in varia/redrawCheckResid.sh).
/// `postProcess`, if given, is called on each loaded manager before it is renamed to its legend.
/// cfgKeyValues : "checkresid.ext_hm_list=a.root,b.root;checkresid.ext_leg_list=...;..." (empty: the keys are taken as they are)
inline LoadedManagers loadManagers(const char* cfgKeyValues, const std::function<void(o2::HistoManager&)>& postProcess = {})
{
  LoadedManagers res;
  if (cfgKeyValues && cfgKeyValues[0]) {
    o2::conf::ConfigurableParam::updateFromString(cfgKeyValues);
  }
  const auto& params = o2::checkresid::CheckResidConfig::Instance();
  const auto hmNames = o2::utils::Str::tokenize(params.ext_hm_list, ",;");
  const auto vecLegends = o2::utils::Str::tokenize(params.ext_leg_list, ',');
  const auto colorNames = o2::utils::Str::tokenize(params.ext_color_list, ",;");
  const auto markerIDs = o2::utils::Str::tokenize(params.ext_marker_list, ",;");
  if (hmNames.empty()) {
    printf("checkresid.ext_hm_list is empty, nothing to draw\n");
    return res;
  }
  const int nhm = hmNames.size();
  const bool useLeg = vecLegends.size() == hmNames.size();
  bool useColors = colorNames.size() == hmNames.size() && !colorNames.empty();
  bool useMarkers = markerIDs.size() == hmNames.size() && !markerIDs.empty();
  if (!useLeg) {
    printf("Warning: %zu legend names provided for %d external histomanagers, will use file names as legends\n", vecLegends.size(), nhm);
  }
  if (!useColors) {
    printf("Warning: %zu color names provided for %d external histomanagers, will use automatic colors\n", colorNames.size(), nhm);
  }
  if (!useMarkers) {
    printf("Warning: %zu marker IDs provided for %d external histomanagers, will use automatic markers\n", markerIDs.size(), nhm);
  }
  std::vector<int> colors, markers;
  if (useColors) { // an unrecognized name falls back to the automatic color of that entry only
    for (size_t i = 0; i < colorNames.size(); ++i) {
      auto c = parseColor(colorNames[i]);
      if (!c) {
        printf("Warning: unrecognized EColor name '%s', will use the automatic color for entry %zu\n", colorNames[i].c_str(), i);
      }
      colors.push_back(c ? *c : -1);
    }
  }
  if (useMarkers) {
    for (const auto& mk : markerIDs) {
      int marker = 0;
      auto [parsedEnd, error] = std::from_chars(mk.data(), mk.data() + mk.size(), marker);
      if (error != std::errc{} || parsedEnd != mk.data() + mk.size()) {
        printf("Warning: unrecognized marker ID '%s', will use automatic markers\n", mk.c_str());
        useMarkers = false;
        break;
      }
      markers.push_back(marker);
    }
  }
  constexpr std::array<unsigned int, 3> hcol{kRed, kBlue, kGreen + 2};
  res.color.resize(nhm);
  res.marker.resize(nhm);
  for (int i = 0; i < nhm; ++i) {
    printf("Loading external HistoManager %s\n", hmNames[i].c_str());
    auto& hm = res.hm.emplace_back(std::make_unique<o2::HistoManager>("", hmNames[i], true));
    res.color[i] = useColors && colors[i] >= 0 ? colors[i] : hcol[i % hcol.size()];
    res.marker[i] = useMarkers ? markers[i] : 20 + i + (i % 2) * 4;
    if (hm->GetLast() < 1) {
      printf("Failed to load histograms from %s\n", hmNames[i].c_str());
      hm.reset();
      continue;
    }
    if (postProcess) {
      postProcess(*hm);
    }
    hm->SetName(useLeg ? vecLegends[i].c_str() : hmNames[i].c_str());
    hm->setMarkerStyle(res.marker[i], 0.6);
    hm->setColor(res.color[i]);
  }
  return res;
}

} // namespace o2::align::residutils

#endif

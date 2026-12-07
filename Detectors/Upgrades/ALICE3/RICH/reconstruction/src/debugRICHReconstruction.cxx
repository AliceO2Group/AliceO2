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

#include "RICHReconstruction/RootIO.h"
#include "RICHReconstruction/CherenkovReconstruction.h"
#include <TCanvas.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TH1.h>
#include <TH2.h>
#include <TKey.h>
#include <TList.h>
#include <TNamed.h>
#include <TROOT.h>
#include <TStyle.h>
#include <TLatex.h>
#include <iostream>
#include <cmath>
using namespace o2::rich::reco;
namespace
{
void style()
{
  gROOT->SetBatch(kTRUE);
  TH1::AddDirectory(kFALSE);
  gStyle->SetOptStat(0);
  gStyle->SetOptTitle(0);
  gStyle->SetPadTickX(1);
  gStyle->SetPadTickY(1);
  gStyle->SetTitleSize(.055, "XYZ");
  gStyle->SetLabelSize(.043, "XYZ");
  gStyle->SetTitleOffset(1.2, "Y");
  gStyle->SetPalette(kViridis);
}
void margins(TCanvas& c, bool map)
{
  c.SetLeftMargin(.14);
  c.SetRightMargin(map ? .16 : .045);
  c.SetBottomMargin(.14);
  c.SetTopMargin(.07);
}
void save(TCanvas& c, const fs::path& p)
{
  c.Modified();
  c.Update();
  c.SaveAs(p.c_str());
  require(fs::is_regular_file(p) && fs::file_size(p) > 0, "Failed to save " + p.string());
}
void sliceRMS(TH2& h, const fs::path& dir)
{
  TGraphErrors g;
  g.SetMarkerStyle(20);
  g.SetMarkerColor(kBlue + 1);
  g.SetLineColor(kBlue + 1);
  for (int i = 1; i <= h.GetNbinsX(); ++i) {
    std::unique_ptr<TH1D> p(h.ProjectionY((std::string(h.GetName()) + "_slice_" + std::to_string(i)).c_str(), i, i));
    p->SetDirectory(nullptr);
    double n = p->Integral(1, p->GetNbinsX());
    if (n < 30) {
      continue;
    }
    double rms = p->GetStdDev(), err = p->GetStdDevError();
    if (!std::isfinite(rms) || !std::isfinite(err)) {
      continue;
    }
    int j = g.GetN();
    g.SetPoint(j, h.GetXaxis()->GetBinCenter(i), rms);
    g.SetPointError(j, h.GetXaxis()->GetBinWidth(i) / 2., err);
  }
  if (!g.GetN()) {
    std::cout << "[RICH reco debug] " << h.GetName() << ": insufficient statistics for RMS slices (need >=30 entries/bin)\n";
    return;
  }
  TCanvas c("c_rms", "", 850, 700);
  margins(c, false);
  std::string title = ";" + std::string(h.GetXaxis()->GetTitle()) + ";Residual RMS [mrad]";
  g.SetTitle(title.c_str());
  g.SetMinimum(0);
  g.Draw("AP");
  c.Modified();
  c.Update();
  TLatex note;
  note.SetNDC();
  note.SetTextSize(.032);
  note.DrawLatex(.17, .89, "RMS of in-range residuals; N #geq 30 per bin");
  save(c, dir / (std::string(h.GetName()) + "_RMS.pdf"));
}
} // namespace
int main(int argc, char** argv)
{
  try {
    // fs::path input="o2sim_recoRCH.root",dir="reconstruction_debug";
    fs::path input = "o2sim_recoRCH_aerogel.root", dir = "";
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--help" || a == "-h") {
        std::cout << "Usage: o2-rich-reco-debug [--input FILE] [--output-dir DIR]\nDraw stored reconstruction histograms and residual RMS slices as PDFs. Output directory must not exist.\n";
        return 0;
      }
      require(i + 1 < argc, "Missing value for " + a);
      if (a == "--input") {
        input = argv[++i];
      } else if (a == "--output-dir") {
        dir = argv[++i];
      } else {
        throw std::runtime_error("Unknown option: " + a);
      }
    }
    // auto f=open(input);if (dir.empty()) {dir = f->Get("RCHGasReconstructionConfig") ? "reconstruction_debug_gas" : "reconstruction_debug_aerogel";}
    // const bool isGas = f->Get("RCHGasReconstructionConfig") != nullptr;
    // auto* cfg=object<TNamed>(*f,isGas ? "RCHGasReconstructionConfig": "RCHAerogelReconstructionConfig");
    auto f = open(input);
    const bool isGas = f->Get("RCHGasReconstructionConfig") != nullptr;
    if (dir.empty()) {
      dir = isGas ? "reconstruction_debug_gas" : "reconstruction_debug_aerogel";
    }
    auto* cfg = object<TNamed>(*f, isGas ? "RCHGasReconstructionConfig" : "RCHAerogelReconstructionConfig");
    std::cout << cfg->GetTitle() << '\n';
    require(!fs::exists(dir) && !fs::is_symlink(dir), "Output directory already exists: " + dir.string());
    require(fs::create_directories(dir), "Cannot create output directory");
    style();
    int plots = 0;
    TIter next(f->GetListOfKeys());
    while (auto* key = dynamic_cast<TKey*>(next())) {
      std::unique_ptr<TObject> obj(key->ReadObj());
      auto* h = dynamic_cast<TH1*>(obj.get());
      if (!h) {
        continue;
      }
      h->SetDirectory(nullptr);
      auto* map = dynamic_cast<TH2*>(h);
      TCanvas c("c_reco_debug", "", 850, 700);
      margins(c, map != nullptr);
      if (map) {
        map->Draw("COLZ");
      } else {
        h->SetLineColor(kBlue + 1);
        h->SetLineWidth(2);
        h->SetMinimum(0);
        h->Draw("HIST");
      }
      save(c, dir / (std::string(h->GetName()) + ".pdf"));
      ++plots;
      if (map && std::string(h->GetName()).find("ResidualVs") != std::string::npos) {
        sliceRMS(*map, dir);
      }
    }
    std::cout << "[RICH reco debug] " << plots << " common histogram PDFs plus available RMS slices in " << dir << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[RICH reco debug ERROR] " << e.what() << '\n';
    return 1;
  }
}

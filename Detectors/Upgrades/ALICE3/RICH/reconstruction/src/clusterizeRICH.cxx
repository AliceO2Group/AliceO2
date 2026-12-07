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
#include "RICHReconstruction/Clusterer.h"
#include <bit>
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"
#include <TNamed.h>
#include <iostream>
#include <limits>
#include <vector>
using namespace o2::rich;
using namespace o2::rich::reco;
using Truth = o2::dataformats::MCTruthContainer<o2::MCCompLabel>;
int main(int argc, char** argv)
{
  try {
    fs::path dir = ".", input, output;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--help" || a == "-h") {
        std::cout << "Usage: o2-rich-clusterize [--input-dir DIR] [--input FILE] [--output FILE]\nDefault: o2sim_digitsRCH.root -> o2sim_clustersRCH.root (one digit per cluster).\n";
        return 0;
      }
      require(i + 1 < argc, "Missing value for " + a);
      if (a == "--input-dir") {
        dir = argv[++i];
      } else if (a == "--input") {
        input = argv[++i];
      } else if (a == "--output") {
        output = argv[++i];
      } else {
        throw std::runtime_error("Unknown option: " + a);
      }
    }
    if (input.empty()) {
      input = dir / "o2sim_digitsRCH.root";
    }
    if (output.empty()) {
      output = dir / "o2sim_clustersRCH.root";
    }
    auto in = open(input);
    auto* t = object<TTree>(*in, "o2sim");
    auto* modules = object<TTree>(*in, "RCHModules");
    require(Cluster::Class() && Digit::Class() && Truth::Class(), "Missing ROOT dictionary");
    std::vector<Digit> dv;
    auto* d = &dv;
    Truth pv, hv;
    auto* p = &pv;
    auto* h = &hv;
    bind(t, "RCHDigit", &d);
    bind(t, "RCHDigitMCTruth", &p);
    bind(t, "RCHDigitHitTruth", &h);
    std::vector<ULong64_t> ids, *idsPtr = &ids;
    std::vector<unsigned> dark, *darkPtr = &dark;
    const bool readout = t->GetBranch("RCHPulseID") != nullptr;
    if (readout) {
      bind(t, "RCHPulseID", &idsPtr);
      bind(t, "RCHDarkCount", &darkPtr);
    }
    Output out(output);
    out.file().cd();
    Long64_t total = 0;
    {
      std::vector<Cluster> clusters;
      Truth parents, direct;
      TTree ct("o2sim", "Lossless one-digit-per-cluster RICH data");
      require(ct.Branch("RCHCluster", &clusters) && ct.Branch("RCHClusterMCTruth", &parents, 32000, 0) && ct.Branch("RCHClusterHitTruth", &direct, 32000, 0), "Cannot create cluster branches");
      if (readout) {
        ct.Branch("RCHPulseID", &ids);
        ct.Branch("RCHDarkCount", &dark);
      }
      Long64_t event = 0;
      ULong64_t n = 0;
      TTree stats("RCHClusterizationStats", "One entry per event");
      stats.Branch("event", &event, "event/L");
      stats.Branch("digits", &n, "digits/l");
      stats.Branch("clusters", &n, "clusters/l");
      for (event = 0; event < t->GetEntries(); ++event) {
        require(t->GetEntry(event) > 0 && d && p && h, "Cannot read digit event");
        n = d->size();
        require(n <= std::numeric_limits<uint32_t>::max() && p->getIndexedSize() == n && h->getIndexedSize() == n, "Invalid digit truth sizes");
        clusters = clusterize(*d);
        parents = *p;
        direct = *h;
        if (readout) {
          require(idsPtr && darkPtr && idsPtr->size() == n && darkPtr->size() == n, "Invalid readout metadata");
          if (idsPtr != &ids) {
            ids = *idsPtr;
          }
          if (darkPtr != &dark) {
            dark = *darkPtr;
          }
        }
        require(ct.Fill() >= 0 && stats.Fill() >= 0, "Cannot write event");
        total += n;
      }
      out.file().cd();
      require(ct.Write() > 0 && stats.Write() > 0, "Cannot write cluster trees");
      auto* copy = modules->CloneTree(-1, "fast");
      require(copy && copy->Write() > 0, "Cannot copy module geometry");
      delete copy;
      for (auto name : {"RCHReadoutModules", "RCHCollisionTimes", "RCHReadoutSummary", "RCHElectronicsLosses"}) {
        if (auto* metadata = in->Get<TTree>(name)) {
          out.file().cd();
          auto* cloned = metadata->CloneTree(-1, "fast");
          require(cloned && cloned->Write() > 0, "Cannot copy readout metadata");
          delete cloned;
        }
      }
      TNamed("RCHClusterizerConfig", "mode=one-digit-per-cluster;truth=unchanged;units=cm,ns").Write();
      if (auto* cfg = in->Get<TNamed>("RCHDigitizerConfig")) {
        cfg->Write();
      }
    }
    // Read back the actual serialized output before publishing it. Compare all
    // stored digit fields and the complete ordered truth label bit patterns.
    out.close();
    {
      auto check = open(out.partialPath());
      auto* rt = object<TTree>(*check, "o2sim");
      require(rt->GetEntries() == t->GetEntries(), "Cluster event count mismatch");
      std::vector<Cluster> cv;
      auto* c = &cv;
      Truth ph, dh;
      auto* pp = &ph;
      auto* dd = &dh;
      std::vector<ULong64_t> rid, *rids = &rid;
      std::vector<unsigned> rd, *rdark = &rd;
      if (readout) {
        bind(rt, "RCHPulseID", &rids);
        bind(rt, "RCHDarkCount", &rdark);
      }
      bind(rt, "RCHCluster", &c);
      bind(rt, "RCHClusterMCTruth", &pp);
      bind(rt, "RCHClusterHitTruth", &dd);
      auto sameTruth = [](const Truth& a, const Truth& b, unsigned j) {
        auto aa = a.getLabels(j), bb = b.getLabels(j);
        if (aa.size() != bb.size()) {
          return false;
        }
        for (size_t k = 0; k < aa.size(); ++k) {
          if (aa[k].getRawValue() != bb[k].getRawValue()) {
            return false;
          }
        }
        return true;
      };
      for (Long64_t ev = 0; ev < t->GetEntries(); ++ev) {
        require(t->GetEntry(ev) > 0 && rt->GetEntry(ev) > 0 && c && pp && dd, "Cannot read back clusters");
        require(c->size() == d->size() && pp->getIndexedSize() == p->getIndexedSize() && dd->getIndexedSize() == h->getIndexedSize(), "Cluster readback counts differ");
        if (readout) {
          require(*rids == *idsPtr && *rdark == *darkPtr, "Readout metadata readback mismatch");
        }
        for (unsigned j = 0; j < c->size(); ++j) {
          const auto& x = c->at(j);
          const auto& y = d->at(j);
          require(x.getDigitIndex() == j && x.getNDigits() == 1 && x.getModule() == y.getModule() && x.getRow() == y.getRow() && x.getColumn() == y.getColumn() && x.getCharge() == y.getCharge() && std::bit_cast<uint64_t>(x.getTime()) == std::bit_cast<uint64_t>(y.getTime()) && std::bit_cast<uint32_t>(x.getX()) == std::bit_cast<uint32_t>(y.getX()) && std::bit_cast<uint32_t>(x.getY()) == std::bit_cast<uint32_t>(y.getY()) && std::bit_cast<uint32_t>(x.getZ()) == std::bit_cast<uint32_t>(y.getZ()) && sameTruth(*p, *pp, j) && sameTruth(*h, *dd, j), "Cluster readback mismatch at event " + std::to_string(ev) + ", index " + std::to_string(j));
        }
      }
      rt->ResetBranchAddresses();
    }
    std::cout << "[RICH clusters] PASS: serialized digit fields and both truth collections are identical.\n";
    t->ResetBranchAddresses();
    out.finish();
    std::cout << "[RICH clusters] " << total << " digits -> " << total << " clusters in " << t->GetEntries() << " events. Output: " << output << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[RICH clusters ERROR] " << e.what() << '\n';
    return 1;
  }
}

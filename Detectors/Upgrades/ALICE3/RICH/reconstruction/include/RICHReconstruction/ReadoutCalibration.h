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

#ifndef O2_RICH_READOUT_CALIBRATION_H
#define O2_RICH_READOUT_CALIBRATION_H
#include "RICHReconstruction/RootIO.h"
#include "RICHBase/DigitizationGeometry.h"
#include "RICHBase/ResolutionTable.h"
#include <TNamed.h>
#include <TParameter.h>
#include "RICHReconstruction/CandidateSelection.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>
namespace o2::rich::reco
{
inline std::string readConfigValue(const std::string& cfg, const std::string& name)
{
  std::string token = name + "=";
  auto pos = cfg.find(token);
  if (pos == std::string::npos)
    return {};
  pos += token.size();
  return cfg.substr(pos, cfg.find(';', pos) - pos);
}
struct ModuleReadout {
  double centre = 0, width = 0, sptr = .1;
};
inline std::vector<ModuleReadout> readCalibration(TFile& f, const std::vector<DigitizationGeometry::Module>& modules)
{
  double fallback = .1;
  if (auto* cfg = f.Get<TNamed>("RCHDigitizerConfig")) {
    auto x = readConfigValue(cfg->GetTitle(), "sptrNs");
    if (!x.empty())
      fallback = std::stod(x);
  }
  std::vector<ModuleReadout> result(modules.size());
  for (size_t m = 0; m < modules.size(); ++m) {
    const auto* t = modules[m].l2g.GetTranslation();
    result[m] = {std::hypot(std::hypot(t[0], t[1]), t[2]) / 29.9792458, 0., fallback};
  }
  if (auto* t = f.Get<TTree>("RCHReadoutModules")) {
    int module;
    double centre, width, sigma;
    require(t->GetEntries() == Long64_t(modules.size()), "Invalid readout calibration count");
    bind(t, "module", &module);
    bind(t, "centreNs", &centre);
    bind(t, "gateWidthNs", &width);
    bind(t, "sptrNs", &sigma);
    std::vector<bool> seen(modules.size());
    for (Long64_t j = 0; j < t->GetEntries(); ++j) {
      require(t->GetEntry(j) > 0 && module >= 0 && size_t(module) < result.size() && !seen[module] && std::isfinite(centre) && std::isfinite(width) && width >= 0 && std::isfinite(sigma) && sigma >= 0, "Invalid readout calibration");
      seen[module] = true;
      result[module] = {centre, width, sigma};
    }
    t->ResetBranchAddresses();
  }
  return result;
}
// Read the actual independent smearing of the reference timestamp, in ns.
inline double readTrackTimeSigma(TFile& f)
{
  const double ps = object<TParameter<double>>(f, "trackTimeResolutionPs")->GetVal();
  require(std::isfinite(ps) && ps >= 0., "Invalid trackTimeResolutionPs in " + std::string(f.GetName()));
  return ps / 1000.;
}
inline bool photonTimeSmearing(TFile& f)
{
  if (auto* cfg = f.Get<TNamed>("RCHDigitizerConfig"))
    return readConfigValue(cfg->GetTitle(), "smearing") != "0";
  return true;
}
// Availability from simulated discriminator-high / all-TDC-busy intervals.
// Includes unrecorded edges and is a simulation diagnostic, not necessarily
// observable by hardware. Older files use their saved pulse busy intervals.
class Availability
{
  using Key = std::tuple<int, int, int, int>; // frame event (-1 continuous), module,row,column
  std::map<Key, std::vector<std::pair<double, double>>> busy;
  std::vector<double> collisions;
  bool continuous = false;

 public:
  std::vector<ModuleReadout> cal;
  Availability(const fs::path& path, const std::vector<DigitizationGeometry::Module>& modules, const TNamed* expectedConfig)
  {
    auto f = open(path);
    cal = readCalibration(*f, modules);
    auto* cfg = object<TNamed>(*f, "RCHDigitizerConfig");
    require(expectedConfig && std::string(cfg->GetTitle()) == expectedConfig->GetTitle(), "Availability digit file configuration differs from cluster input");
    continuous = readConfigValue(cfg->GetTitle(), "continuous") == "1";
    require(readConfigValue(cfg->GetTitle(), "legacyProbabilityFile").empty(), "Availability requires the chronological response, not the probability graph approximation");
    auto* c = object<TTree>(*f, "RCHCollisionTimes");
    Long64_t event;
    double t0;
    bind(c, "event", &event);
    bind(c, "timeNs", &t0);
    for (Long64_t i = 0; i < c->GetEntries(); ++i) {
      require(c->GetEntry(i) > 0 && event == i && std::isfinite(t0), "Invalid collision timeline");
      collisions.push_back(t0);
    }
    c->ResetBranchAddresses();
    if (auto* t = f->Get<TTree>("RCHReadoutBusyIntervals")) {
      int frame, m, row, col;
      double start, end;
      bind(t, "frameEvent", &frame);
      bind(t, "module", &m);
      bind(t, "row", &row);
      bind(t, "column", &col);
      bind(t, "startNs", &start);
      bind(t, "endNs", &end);
      for (Long64_t i = 0; i < t->GetEntries(); ++i) {
        require(t->GetEntry(i) > 0 && m >= 0 && size_t(m) < cal.size() && row >= 0 && col >= 0 && std::isfinite(start) && std::isfinite(end) && end > start, "Invalid busy interval");
        busy[{frame, m, row, col}].emplace_back(start, end);
      }
      t->ResetBranchAddresses();
    } else {
      auto* old = object<TTree>(*f, "RCHReadoutPulses");
      int frame, m, row, col;
      double tm, truth, end;
      bind(old, "frameEvent", &frame);
      bind(old, "module", &m);
      bind(old, "row", &row);
      bind(old, "column", &col);
      bind(old, "timeNs", &tm);
      bind(old, "trueTimeNs", &truth);
      bind(old, "busyUntilNs", &end);
      for (Long64_t i = 0; i < old->GetEntries(); ++i) {
        require(old->GetEntry(i) > 0 && m >= 0 && size_t(m) < cal.size() && row >= 0 && col >= 0 && std::isfinite(tm) && std::isfinite(truth) && std::isfinite(end) && end >= truth, "Invalid pulse stream");
        if (end > truth)
          busy[{frame, m, row, col}].emplace_back(tm, tm + end - truth);
      }
      old->ResetBranchAddresses();
    }
    for (auto& [key, v] : busy) {
      std::sort(v.begin(), v.end());
      double maxEnd = -1e300;
      for (auto& [start, endTime] : v) {
        maxEnd = std::max(maxEnd, endTime);
        endTime = maxEnd;
      }
    }
  }
  bool live(Long64_t ev, int m, int row, int col, double tRelative) const
  {
    require(ev >= 0 && size_t(ev) < collisions.size(), "Missing availability collision time");
    double t = tRelative + collisions[ev];
    auto it = busy.find({continuous ? -1 : int(ev), m, row, col});
    if (it == busy.end())
      return true;
    const auto& v = it->second;
    auto hit = std::lower_bound(v.begin(), v.end(), t, [](const auto& a, double x) {
      return a.first < x;
    });
    return hit == v.begin() || std::prev(hit)->second <= t;
  }
};
} // namespace o2::rich::reco
#endif

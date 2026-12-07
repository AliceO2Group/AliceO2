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

#include "RICHSimulation/Digitizer.h"
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace o2::rich;
void check(bool ok, const char* msg)
{
  if (!ok)
    throw std::runtime_error(msg);
}
int main()
{
  Segmentation seg;
  check(Segmentation::NChannels == 5400, "channel count");
  for (int r = 0; r < Segmentation::NRows; ++r)
    for (int c = 0; c < Segmentation::NColumns; ++c) {
      auto p = seg.locate(seg.columnCenter(c), seg.rowCenter(r));
      check(p.active && p.row == r && p.column == c, "centre roundtrip");
    }
  check(!seg.locate(9., 0.).active && !seg.locate(10., 0.).active, "edge/outside");
  check(!seg.locate((seg.columnCenter(0) + seg.columnCenter(1)) * .5, seg.rowCenter(0)).active, "interpixel gap");
  check(std::abs(seg.columnCenter(5) - seg.columnCenter(4) - .32) < 1e-12, "tile gap X");
  check(std::abs(seg.rowCenter(3) - seg.rowCenter(2) - (.22 + .58 / 12.)) < 1e-12, "tile gap Y");
  std::mt19937_64 rng(987);
  std::uniform_real_distribution<double> x(-9., 9.), y(-8.5, 8.5);
  int active = 0;
  constexpr int N = 500000;
  for (int i = 0; i < N; ++i)
    active += seg.locate(x(rng), y(rng)).active;
  double acceptance = double(active) / N;
  check(std::abs(acceptance - 216. / 306.) < .003, "uniform geometrical efficiency");
  DigitizerConfig cfg;
  cfg.usePDE = false;
  cfg.useTimeSmearing = false;
  Digitizer d(cfg);
  const double a = seg.columnCenter(0), b = seg.rowCenter(0), energy = 1239.841984 / 400.e9;
  std::vector<ResponseHit> hits{{0, 1, 10, true, a, b, 7., energy}, {0, 1, 10, true, a, b, 5., energy}, {0, 2, 10, true, a, b, 6., energy}, {0, 3, 3, false, a, b, 4., 1.}, {0, 4, 11, true, -9., b, 3., energy}};
  auto res = d.process(hits);
  check(res.stats.input == 5 && res.stats.dead == 1 && res.stats.reentries == 1 && res.stats.accepted == 3 && res.stats.acceptedOptical == 2, "response counters");
  check(res.channels.size() == 1 && res.channels[0].charge == 3 && res.channels[0].timeNs == 4. && !res.channels[0].earliestOptical, "merge and earliest timestamp");
  check(res.channels[0].hitTracks == std::vector<int>({1, 2, 3}) && res.channels[0].parentTracks == std::vector<int>({3, 10}), "direct and parent truth");
  cfg.rejectPhotonReentries = false;
  Digitizer repeat(cfg);
  check(repeat.process(hits).channels[0].charge == 4, "keep reentries switch");
  cfg.photonsOnly = true;
  cfg.useDeadRegions = false;
  Digitizer ideal(cfg);
  auto idealRes = ideal.process(hits);
  check(idealRes.stats.accepted == 4 && idealRes.stats.skippedNonOptical == 1, "ideal switches");
  DigitizerConfig spectral;
  spectral.useTimeSmearing = false;
  Digitizer p(spectral);
  check(p.pde(200) == 0 && p.pde(1000) == 0 && std::abs(p.pde(461.667) - .400628) < 1e-12, "PDE table and bounds");
  std::vector<ResponseHit> samples;
  for (int i = 0; i < 100000; ++i)
    samples.push_back({0, i, -1, true, a, b, 5., energy});
  auto pdeRes = p.process(samples);
  double measured = double(pdeRes.stats.accepted) / samples.size();
  check(std::abs(measured - p.pde(400.)) < .005, "PDE Monte Carlo");
  DigitizerConfig timing;
  timing.usePDE = false;
  Digitizer t(timing);
  samples.clear();
  for (int i = 0; i < 5400; ++i)
    samples.push_back({0, i, -1, true, seg.columnCenter(i % 75), seg.rowCenter(i / 75), 5., energy});
  double sum = 0., sum2 = 0.;
  int count = 0;
  for (int ev = 0; ev < 20; ++ev)
    for (const auto& c : t.process(samples).channels) {
      double dt = c.timeNs - c.trueTimeNs;
      sum += dt;
      sum2 += dt * dt;
      ++count;
    }
  double mean = sum / count, sigma = std::sqrt(sum2 / count - mean * mean);
  check(std::abs(mean) < .002 && std::abs(sigma - .1) < .002, "Gaussian timing");
  std::cout << "PASS: 5400 centres, edges/gaps, merge, duplicate switch, truth, flags\nUniform acceptance: " << acceptance << " (expected " << 216. / 306. << ")\nPDE 400 nm: " << measured << " (expected " << p.pde(400.) << ")\nTiming: mean=" << mean << " ns, sigma=" << sigma << " ns, N=" << count << "\n";
}

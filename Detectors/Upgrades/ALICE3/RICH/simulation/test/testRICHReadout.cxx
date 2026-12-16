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

#include "RICHSimulation/Readout.h"
#include "RICHSimulation/ContinuousPulseSpool.h"
#include "RICHBase/ResolutionTable.h"
#include <cassert>
#include <iostream>
#include <fstream>
#include <filesystem>
using namespace o2::rich;
Pulse signal(double t, int ev, int track, int module = 0, int col = 0)
{
  Pulse q;
  q.event = ev;
  q.channel.module = module;
  q.channel.row = 0;
  q.channel.column = col;
  q.channel.charge = 1;
  q.channel.timeNs = q.channel.trueTimeNs = t;
  q.channel.hitTracks = {track};
  q.channel.parentTracks = {track};
  return q;
}
Pulse dark(double t, int col = 0)
{
  auto q = signal(t, -1, -1, 0, col);
  q.dark = 1;
  q.channel.hitTracks.clear();
  q.channel.parentTracks.clear();
  return q;
}
void check(bool x, const char* msg)
{
  if (!x)
    throw std::runtime_error(msg);
}
// Compare all fields against the former in-memory continuous event builder.
bool equalPulse(const Pulse& a, const Pulse& b)
{
  const auto& x = a.channel;
  const auto& y = b.channel;
  return a.id == b.id && a.event == b.event && a.dark == b.dark && a.leadingPrimary == b.leadingPrimary && a.highUntilNs == b.highUntilNs && a.directExtra == b.directExtra && a.parentExtra == b.parentExtra && x.module == y.module && x.row == y.row && x.column == y.column && x.charge == y.charge && x.earliestOptical == y.earliestOptical && x.trueTimeNs == y.trueTimeNs && x.timeNs == y.timeNs && x.hitTracks == y.hitTracks && x.parentTracks == y.parentTracks;
}
void testContinuousSpool()
{
  const auto scratch = std::filesystem::temp_directory_path();
  const std::vector<double> collisions{0., 2., 25., 25.5, 50., 100.};
  const std::vector<double> centres{5., 8., 3., 1.}, widths{4., 0., 12., 2.}, offsets{-.5, 0., -5., .25};
  double minGate = 0., maxGate = 0.;
  for (size_t m = 0; m < widths.size(); ++m)
    if (widths[m] > 0) {
      minGate = std::min(minGate, centres[m] + offsets[m] - widths[m] / 2);
      maxGate = std::max(maxGate, centres[m] + offsets[m] + widths[m] / 2);
    }
  for (bool overlap : {false, true}) {
    ContinuousPulseSpool spool(scratch, collisions.size(), 100000);
    std::vector<Pulse> reference;
    uint64_t id = 0;
    std::mt19937_64 rng(42);
    for (size_t m = 0; m < centres.size(); ++m) {
      std::vector<Pulse> module;
      for (int i = 0; i < 2000; ++i) {
        double t = double(int(rng() % 1400) - 200) / 10.;
        Pulse q = signal(t, i % 6, i, int(m), i % 72);
        q.id = id++;
        q.channel.row = i % 75;
        q.channel.charge = 1 + i % 3;
        q.channel.earliestOptical = i % 2;
        q.leadingPrimary = i % 3 == 0;
        q.dark = i % 4;
        q.highUntilNs = t + double(i % 40) / 2.;
        q.channel.trueTimeNs = t - double(i % 3) / 10.;
        if (i % 4 == 0) {
          q.event = -1;
          q.channel.hitTracks.clear();
          q.channel.parentTracks.clear();
        } else {
          q.directExtra = {{(i + 1) % 6, i + 5}, {(i + 2) % 6, i + 7}};
          q.parentExtra = {{(i + 3) % 6, i + 11}};
        }
        if (anyCollisionGate(q.channel.timeNs, q.highUntilNs - q.channel.trueTimeNs, collisions, centres[m], widths[m], offsets[m], overlap)) {
          reference.push_back(q);
          module.push_back(std::move(q));
        }
      }
      spool.appendModule(module, collisions, centres[m], widths[m], offsets[m], overlap, minGate, maxGate);
    }
    spool.finish();
    check(spool.retained() == reference.size() && spool.bytes() > 0, "spool counters");
    std::stable_sort(reference.begin(), reference.end(), [](const Pulse& a, const Pulse& b) {
      return a.channel.timeNs < b.channel.timeNs;
    });
    double maxOverlap = 0.;
    if (overlap)
      for (const auto& q : reference)
        maxOverlap = std::max(maxOverlap, q.highUntilNs - q.channel.trueTimeNs);
    uint64_t copies = 0;
    for (size_t ev = 0; ev < collisions.size(); ++ev) {
      double t0 = collisions[ev], next = ev + 1 < collisions.size() ? collisions[ev + 1] : std::numeric_limits<double>::infinity();
      auto it = std::lower_bound(reference.begin(), reference.end(), t0 + minGate - maxOverlap, [](const Pulse& q, double t) {
        return q.channel.timeNs < t;
      });
      std::vector<Pulse> expected;
      for (; it != reference.end() && it->channel.timeNs < std::max(next, t0 + maxGate); ++it) {
        int m = it->channel.module;
        double t = it->channel.timeNs;
        if (widths[m] > 0 ? acquired(t, t0, centres[m], widths[m], offsets[m], it->highUntilNs - it->channel.trueTimeNs, overlap) : (t >= t0 && t < next))
          expected.push_back(*it);
      }
      auto got = spool.readEvent(ev);
      check(got.size() == expected.size(), "spool event count vs original");
      for (size_t i = 0; i < got.size(); ++i)
        check(equalPulse(got[i], expected[i]), "spool fields, truth and stable time order vs original");
      copies += got.size();
    }
    check(copies == spool.copies(), "spool copies vs original");
  }
  // Total output can exceed the old global cap while every event is small.
  std::vector<double> times;
  for (int e = 0; e < 1000; ++e)
    times.push_back(25. * e);
  ContinuousPulseSpool spool(scratch, times.size(), 20);
  for (int m = 0; m < 4; ++m) {
    std::vector<Pulse> v;
    for (int e = 0; e < 1000; ++e) {
      auto q = signal(times[e] + 5., e, e, m);
      q.id = 1000 * m + e;
      v.push_back(q);
    }
    spool.appendModule(v, times, 5., 2., 0., false, 0., 6.);
  }
  spool.finish();
  check(spool.retained() == 4000 && spool.copies() == 4000, "global output no longer limited");
  for (size_t e = 0; e < times.size(); ++e) {
    auto v = spool.readEvent(e);
    check(v.size() == 4, "bounded per-event storage");
    for (int m = 0; m < 4; ++m)
      check(v[m].id == 1000 * m + e, "equal-time ordering");
  }
  bool rejected = false;
  try {
    ContinuousPulseSpool limited(scratch, 1, 1);
    std::vector<Pulse> v{signal(5, 0, 1), signal(5, 0, 2)};
    limited.appendModule(v, {0.}, 5., 2., 0., false, 0., 6.);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  check(rejected, "per-event safety limit");
  ContinuousPulseSpool empty(scratch, 2, 20);
  empty.finish();
  check(empty.readEvent(0).empty() && empty.readEvent(1).empty() && empty.copies() == 0, "empty output events");
  std::cout << "PASS: disk-backed continuous events, exact pulse fields/truth/order, overlap and ungated assignment, per-event cap, empty events\n";
}
int main()
{
  testContinuousSpool();
  // Gate is half-open and centred at c-flight time; overlap mode includes a
  // prior pulse only when the high interval extends beyond the opening edge.
  check(inGate(4, 0, 5, 2) && !inGate(6, 0, 5, 2), "gate boundary");
  check(inGate(29, 25, 5, 2) && !inGate(31, 25, 5, 2), "absolute collision time");
  check(acquired(3, 0, 5, 2, 0, 2, true) && !acquired(2, 0, 5, 2, 0, 2, true), "overlap edge");
  check(!acquired(3, 0, 5, 2, 0, 2, false), "leading edge only");
  std::vector<Pulse> v = {signal(5, 0, 1), signal(5, 1, 1)};
  sortPulses(v);
  check(v.size() == 2, "independent pulses without response");
  // Poisson count over all channels in a small test detector. The selected
  // ring/module table can have zero rate.
  ReadoutConfig cfg;
  cfg.dcr = 1;
  cfg.maxPulses = 1000000;
  DigitizerConfig dc;
  dc.useTimeSmearing = false;
  std::mt19937_64 rng(123);
  v.clear();
  addDark(v, 1, 0, 1000, cfg, dc, rng);
  double expected = 5400 * .001 * 1000;
  check(std::abs(double(v.size()) - expected) < 6 * std::sqrt(expected), "Poisson DCR count");
  for (auto& q : v)
    check(q.event == -1 && q.dark == 1 && q.channel.hitTracks.empty() && q.channel.timeNs >= 0 && q.channel.timeNs < 1000, "noise identity and time");
  v.clear();
  cfg.moduleDCR = {0., 1.};
  addDark(v, 2, 0, 100, cfg, dc, rng);
  check(!v.empty(), "nonzero module DCR");
  for (auto& q : v)
    check(q.channel.module == 1, "zero DCR module");
  v.clear();
  cfg.moduleDCR = {0., 4.};
  addDarkModule(v, 1, 0, 1000, cfg, dc, rng);
  expected = 5400 * .004 * 1000;
  check(std::abs(double(v.size()) - expected) < 6 * std::sqrt(expected), "4 MHz per SiPM in module mode");
  for (auto& q : v)
    check(q.channel.module == 1, "module-wise noise index");
  std::vector<double> collisions{0, 2, 25};
  for (bool overlap : {false, true})
    for (double t = -5; t < 40; t += .125)
      for (double duration : {0., .5, 2., 5., 20.}) {
        bool brute = false;
        for (double c : collisions)
          brute |= acquired(t, c, 5, 4, 0, duration, overlap);
        check(brute == anyCollisionGate(t, duration, collisions, 5, 4, 0, overlap), "module pruning vs brute-force overlapping gates");
      }
  // Independent per-module SPTRs: no additional angular smearing.
  dc.useTimeSmearing = true;
  dc.usePDE = false;
  dc.separatePulses = true;
  dc.moduleSPTR = {0., .2};
  Digitizer digitizer(dc);
  Segmentation seg;
  std::vector<ResponseHit> hits;
  for (int i = 0; i < 20000; ++i)
    hits.push_back({i % 2, i, i, true, seg.columnCenter(0), seg.rowCenter(0), 5., 1239.841984 / 400.e9});
  auto r = digitizer.process(hits);
  double sum = 0, sq = 0;
  int n = 0;
  for (auto& c : r.channels) {
    double dt = c.timeNs - c.trueTimeNs;
    if (c.module == 0)
      check(dt == 0, "zero module SPTR");
    else {
      sum += dt;
      sq += dt * dt;
      ++n;
    }
  }
  check(std::abs(std::sqrt(sq / n - (sum / n) * (sum / n)) - .2) < .01, "per-module SPTR");
  auto table = std::filesystem::temp_directory_path() / "rich_test_resolution_table.txt";
  {
    std::ofstream f(table);
    f << "0 0.1\n1 0.2\n1 3 0.4\n";
  }
  ResolutionTable res(table.string());
  check(res.get(1, 3, 0) == .4 && res.get(1, 4, 0) == .2, "table override");
  bool rejected = false;
  try {
    res.get(2, 1, 0);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  check(rejected, "missing table entry");
  std::filesystem::remove(table);
  std::cout << "PASS: acquisition boundaries, overlapping gates, independent pulses, Poisson DCR, per-module DCR/SPTR, calibration table\n";
}

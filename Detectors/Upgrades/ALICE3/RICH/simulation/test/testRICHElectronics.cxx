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

#include "RICHSimulation/ElectronicsResponse.h"
#include <iostream>
#include <cmath>
using namespace o2::rich;
void check(bool x, const char* s)
{
  if (!x)
    throw std::runtime_error(s);
}
Pulse make(double t, int event, int label, bool dark = false, int module = 0)
{
  Pulse q;
  q.event = event;
  q.dark = dark;
  q.channel.module = module;
  q.channel.row = q.channel.column = 0;
  q.channel.charge = 1;
  q.channel.timeNs = q.channel.trueTimeNs = t;
  if (!dark) {
    q.channel.hitTracks = {label};
    q.channel.parentTracks = {label};
  }
  return q;
}
int main()
{
  ElectronicsConfig c;
  c.model = "sipm_plus_alcor";
  c.responseSigmaNs = 0;
  c.promptXT = c.delayedXT = c.afterpulse = c.gainSigma = 0;
  c.slowNs = 15;
  std::mt19937_64 rng(712);
  std::vector<TriggerGate> g;
  auto gates = [&](int) -> const std::vector<TriggerGate>& {
    return g;
  };
  std::vector<Pulse> p;
  ElectronicsStats s;
  std::vector<BusyInterval> b;
  auto run = [&]() {
    s = {};
    b.clear();
    simulateElectronics(p, c, rng, 1000000, gates, s, nullptr, [&](auto x) {
      b.push_back(x);
    });
    check(s.signal == s.signalRecorded + s.signalMerged + s.signalNoEdge + s.signalTdcLost + s.signalVeto, "signal classification conservation");
    check(s.dark == s.darkRecorded + s.darkMerged + s.darkNoEdge + s.darkTdcLost + s.darkVeto, "dark classification conservation");
  };
  // Mode naming regression: closely spaced avalanches merge only in waveform modes,
  // and a later independent leading edge is rejected only when a TDC is occupied.
  c.tdcCount = 1;
  for (const auto& model : {"off", "sipm", "alcor", "sipm_plus_alcor"}) {
    c.model = model;
    p = {make(0, 0, 1), make(1, 0, 2), make(50, 0, 3)};
    run();
    const bool waveform = c.model == "sipm" || c.model == "sipm_plus_alcor";
    const bool tdc = c.model == "alcor" || c.model == "sipm_plus_alcor";
    check(p.size() == (tdc ? 1u : waveform ? 2u
                                           : 3u),
          "response model stage selection");
    check(s.signalMerged == (waveform ? 1u : 0u), "response model waveform selection");
    check(s.signalTdcLost == (tdc ? (waveform ? 1u : 2u) : 0u), "response model TDC selection");
  }
  c.tdcCount = 4;
  c.model = "tdc";
  bool rejected = false;
  try {
    validateElectronics(c);
  } catch (const std::exception&) {
    rejected = true;
  }
  check(rejected, "obsolete ambiguous response model name rejected");
  // The actual waveform, not a fixed busy duration, is responsible for a falling edge.
  c.model = "sipm";
  p = {make(0, 0, 1)};
  run();
  check(p.size() == 1 && std::abs(p[0].highUntilNs - 15 * std::log(2.)) < 1e-6, "single exponential half-height crossing");
  p = {make(0, -1, -1, true), make(9, 1, 9), make(15, 2, 10)};
  run();
  check(p.size() == 1 && p[0].channel.charge == 3 && p[0].dark == 1 && s.signalMerged == 2, "waveform retrigger extension and mixed truth");
  check(p[0].highUntilNs > 25, "overlap length depends on superposition");
  check(p[0].directExtra == std::vector<std::pair<int, int>>{{1, 9}, {2, 10}}, "cross-collision provenance");
  p = {make(0, 0, 1), make(12, 1, 2)};
  run();
  check(p.size() == 2 && s.signalRecorded == 2, "new rising edge after falling below threshold");
  // 320 MHz, M=64: conversions span roughly 131 to 328 ns. Multiple TDCs
  // can be busy simultaneously; one busy converter must not block the channel.
  check(std::abs(conversionTime(0, c) - 231.25) < 1e-9, "conversion formula");
  check(std::abs(conversionTime(-3.125, c) - 231.25) < 1e-9, "negative timestamp phase");
  c.model = "alcor";
  c.tdcCount = 4;
  p = {make(0, 0, 1), make(1, 0, 2), make(2, 0, 3), make(3, 0, 4), make(4, 0, 5), make(1000, 1, 6)};
  run();
  check(p.size() == 5 && s.signalTdcLost == 1 && s.signalRecorded == 5, "four independent TDC slots");
  check(std::any_of(b.begin(), b.end(), [](auto x) {
          return x.reason == 2;
        }),
        "all-TDC busy interval");
  c.tdcCount = 2;
  p = {make(0, 0, 1), make(1, 0, 2), make(2, 0, 3)};
  run();
  check(p.size() == 2 && s.signalTdcLost == 1, "two TDC slots");
  c.trigger = "veto";
  c.tdcCount = 1;
  g = {{10, 20}};
  p = {make(0, -1, -1, true), make(10, 0, 2), make(20, 0, 3)};
  run();
  check(p.size() == 1 && s.darkVeto == 1 && s.signalVeto == 1 && p[0].channel.trueTimeNs == 10, "veto before conversion and half-open gate");
  c.trigger = "reset";
  g = {{0, 5}, {25, 30}};
  p = {make(1, -1, -1, true), make(26, 0, 2)};
  run();
  check(p.size() == 2, "reset at gate opening");
  c.trigger = "veto";
  c.model = "sipm_plus_alcor";
  g = {{10, 20}};
  p = {make(9, -1, -1, true), make(11, 0, 2)};
  run();
  check(p.empty() && s.darkVeto == 1 && s.signalMerged == 1, "veto does not reset analog waveform");
  // Default finite shaping, calibrated half-height and configurable correlated avalanches.
  c = ElectronicsConfig{};
  c.model = "sipm";
  c.promptXT = c.delayedXT = c.afterpulse = c.gainSigma = 0;
  g.clear();
  p = {make(0, 0, 1)};
  run();
  check(p.size() == 1 && p[0].highUntilNs > 10 && p[0].highUntilNs < 12, "finite response shape");
  c.promptXT = .25;
  p.clear();
  for (int i = 0; i < 10000; ++i)
    p.push_back(make(i * 1000., 0, i));
  run();
  check(s.secondary > 2800 && s.secondary < 3900, "Borel mean correlated multiplicity");
  check(s.signalRecorded == 10000, "isolated signals");
  // Same model on pure DCR in delta mode: Erlang B loss for a finite independent TDC bank.
  c = ElectronicsConfig{};
  c.model = "alcor";
  c.tdcCount = 2;
  p.clear();
  double t = 0;
  while ((t += std::exponential_distribution<double>(.004)(rng)) < 1e7)
    p.push_back(make(t, -1, -1, true));
  run();
  double mean = 0;
  for (int i = 0; i < 100000; ++i)
    mean += conversionTime((i + .5) * c.clockNs / 100000, c);
  mean /= 100000;
  double A = .004 * mean;
  double erlang = A * A / 2 / (1 + A + A * A / 2);
  double actual = double(s.darkTdcLost) / s.dark;
  check(std::abs(actual - erlang) < .012, "multi-server loss vs Erlang B");
  // Cached dark histories: verify exact finite-frame prefix against a fresh
  // reference waveform evaluation of the same (uncorrelated) primaries.
  c = ElectronicsConfig{};
  c.model = "sipm";
  c.promptXT = c.delayedXT = c.afterpulse = c.gainSigma = 0;
  auto library = generateDarkLibrary(4., 500., 512, c, 1003, 1000000);
  for (const auto& h : library.histories)
    for (double duration : {50., 173., 499., 500.}) {
      auto prefix = prefixDarkHistory(h, duration, c);
      p.clear();
      for (auto& a : h.avalanches)
        if (a.primary && a.time < duration)
          p.push_back(make(a.time, -1, -1, true));
      run();
      check(prefix.primaries == s.dark && prefix.noEdge == s.darkNoEdge && prefix.edges.size() == p.size(), "prefix waveform accounting");
      for (size_t j = 0; j < p.size(); ++j) {
        check(std::abs(prefix.edges[j].rise - p[j].channel.trueTimeNs) < 1e-6 && std::abs(prefix.edges[j].fall - p[j].highUntilNs) < 1e-6, "prefix threshold crossing");
        check(prefix.edges[j].charge == p[j].channel.charge, "prefix charge");
      }
    }
  DarkLibraryFrame frame(library, 173., c);
  for (size_t i = 0; i < library.histories.size(); ++i) {
    auto& h = frame.history(i);
    double offset = frame.timeShift(h, rng);
    for (auto& a : h.avalanches)
      if (a.primary)
        check(a.time + offset >= -1e-9 && a.time + offset < 173. + 1e-9, "translated primary stays in frame");
  }
  // Reproduce the sampled dark history for the signal-bearing channel and
  // compare the hybrid output directly with full analogue superposition.
  DigitizerConfig dc;
  dc.useTimeSmearing = false;
  c.model = "sipm_plus_alcor";
  c.tdcCount = 1;
  for (const auto& trigger : {"continuous", "veto", "reset"}) {
    c.trigger = trigger;
    g = {{10, 40}, {60, 90}};
    std::mt19937_64 dr(129), sr(109), referenceDark(129);
    std::vector<Pulse> sig = {make(15, 0, 1), make(16, 0, 2), make(75, 1, 3)};
    p = sig;
    double probability = frame.nonemptyProbability();
    if (std::generate_canonical<double, 53>(referenceDark) < probability) {
      auto& h = frame.history(std::uniform_int_distribution<size_t>(0, frame.size() - 1)(referenceDark));
      double offset = frame.timeShift(h, referenceDark);
      for (auto& a : h.avalanches)
        if (a.primary)
          p.push_back(make(-50. + offset + a.time, -1, -1, true));
    }
    run();
    ElectronicsStats hs;
    simulateLibraryModule(sig, 0, -50., frame, c, dc, dr, sr, 1000000, gates, hs);
    sig.erase(std::remove_if(sig.begin(), sig.end(), [](auto& q) {
                return q.channel.row || q.channel.column;
              }),
              sig.end());
    check(sig.size() == p.size(), "hybrid and full signal-channel record count");
    for (size_t i = 0; i < p.size(); ++i) {
      check(std::abs(sig[i].channel.trueTimeNs - p[i].channel.trueTimeNs) < 1e-6 && std::abs(sig[i].highUntilNs - p[i].highUntilNs) < 1e-6, "hybrid signal crossing");
      check(sig[i].channel.charge == p[i].channel.charge && sig[i].dark == p[i].dark && sig[i].directExtra == p[i].directExtra, "hybrid signal truth/charge");
    }
    check(hs.signal == s.signal && hs.signalRecorded == s.signalRecorded && hs.signalMerged == s.signalMerged && hs.signalVeto == s.signalVeto && hs.signalTdcLost == s.signalTdcLost && hs.signalNoEdge == s.signalNoEdge, "hybrid signal classification");
    check(hs.dark == hs.darkRecorded + hs.darkMerged + hs.darkNoEdge + hs.darkTdcLost + hs.darkVeto, "hybrid dark classification conservation");
  }
  // ALCOR/gate changes do not invalidate the analogue file; physical parameters do.
  auto analog = analogDescription(c);
  c.tdcCount = 4;
  c.interpolation = 128;
  c.trigger = "continuous";
  check(analog == analogDescription(c), "digital changes do not invalidate dark library");
  c.thresholdPE = .6;
  check(analog != analogDescription(c), "analogue changes invalidate dark library");
  c.thresholdPE = .5;
  // The conservative dark-only output prefilter must not change accepted digits
  // or pre-acquisition counters, even with timing smearing and quantization.
  dc.useTimeSmearing = true;
  c.quantize = true;
  g.clear();
  std::mt19937_64 dr1(55), dr2(55), sr1(18), sr2(18);
  std::vector<Pulse> a1, a2;
  ElectronicsStats l1, l2;
  auto keep = [](const Pulse& q) {
    return q.channel.timeNs >= 20 && q.channel.timeNs < 22;
  };
  auto candidate = [](double rise, double, double bound) {
    return rise >= 20 - bound && rise < 22 + bound;
  };
  simulateLibraryModule(a1, 0, -50., frame, c, dc, dr1, sr1, 1000000, gates, l1, {}, keep);
  simulateLibraryModule(a2, 0, -50., frame, c, dc, dr2, sr2, 1000000, gates, l2, {}, keep, candidate);
  check(a1.size() == a2.size() && l1.recorded == l2.recorded && l1.dark == l2.dark && l1.darkTdcLost == l2.darkTdcLost, "prefilter preserves counts");
  for (size_t j = 0; j < a1.size(); ++j)
    check(a1[j].channel.timeNs == a2[j].channel.timeNs && a1[j].channel.row == a2[j].channel.row && a1[j].channel.column == a2[j].channel.column, "prefilter preserves digit timestamps and channels");
  // Low-rate library is conditioned on a nonempty frame; the separate exact
  // Bernoulli empty probability avoids undersampling rare noise channels.
  c = ElectronicsConfig{};
  c.model = "sipm";
  dc.useTimeSmearing = false;
  auto low = generateDarkLibrary(.1, 150., 4096, c, 28, 1000000);
  DarkLibraryFrame lowFrame(low, 150., c);
  ElectronicsStats lowStats;
  std::mt19937_64 lowDark(40), lowSignal(41);
  for (int m = 0; m < 64; ++m) {
    std::vector<Pulse> empty;
    simulateLibraryModule(empty, m, -50., lowFrame, c, dc, lowDark, lowSignal, 1000000, gates, lowStats, {}, [](const Pulse&) {
      return false;
    });
  }
  double expected = 64. * Segmentation::NChannels * .1 * .001 * 150.;
  check(std::abs(double(lowStats.dark) - expected) < .08 * expected, "low DCR Poisson rate");
  check(lowStats.dark == lowStats.darkRecorded + lowStats.darkMerged + lowStats.darkNoEdge + lowStats.darkTdcLost + lowStats.darkVeto, "correlated-library dark conservation");
  std::cout << "PASS library: exact finite prefixes, shifted histories, mixed signal truth, trigger modes, prefilter and low-DCR normalization (" << lowStats.dark << " primaries, expected " << expected << ")\n";
  std::cout << "PASS electronics: waveform, superposition, provenance, independent TDCs, clock conversion, veto/reset, correlated avalanches; measured TDC loss=" << actual << ", Erlang B=" << erlang << "\n";
}

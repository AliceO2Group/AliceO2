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

// ROOT-independent calibration driver: same response implementation as digitizeRICH.
#include "RICHSimulation/ElectronicsResponse.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace o2::rich;
namespace
{
struct Options {
  ElectronicsConfig electronics;
  std::vector<double> rates{0, 1, 2, 4, 8, 12, 20, 40}, widths{1, 2, 4, 10, 30};
  double warmup = 2000., tail = 100., offset = 0., triggerWidth = -1., triggerOffset = 0., sptr = 0.;
  bool overlap = false;
  unsigned trials = 3000;
  uint64_t seed = 12345;
  std::string output = "electronics_scan.csv";
};
void check(bool x, const std::string& msg)
{
  if (!x)
    throw std::runtime_error(msg);
}
double number(const std::string& s)
{
  size_t n = 0;
  double x = std::stod(s, &n);
  check(n == s.size() && std::isfinite(x), "Invalid number: " + s);
  return x;
}
std::vector<double> list(const std::string& s)
{
  std::istringstream f(s);
  std::string item;
  std::vector<double> out;
  while (std::getline(f, item, ','))
    out.push_back(number(item));
  check(!out.empty(), "Empty scan list");
  return out;
}
Pulse make(double t, bool dark, double sigma, std::mt19937_64& rng)
{
  Pulse q;
  q.event = dark ? -1 : 0;
  q.dark = dark;
  q.channel.module = q.channel.row = q.channel.column = 0;
  q.channel.charge = 1;
  q.channel.trueTimeNs = t;
  q.channel.timeNs = t + (sigma > 0 ? std::normal_distribution<double>(0, sigma)(rng) : 0.);
  if (!dark) {
    q.channel.hitTracks = {0};
    q.channel.parentTracks = {0};
  }
  return q;
}
struct Result {
  ElectronicsStats s;
  uint64_t acquired = 0, noise = 0, noiseOnly = 0, noiseEvents = 0, high = 0, full = 0;
};
Result trial(const Options& o, double rate, double width, std::mt19937_64& rng)
{
  Result r;
  auto c = o.electronics;
  const double tw = o.triggerWidth < 0 ? width : o.triggerWidth, to = o.triggerWidth < 0 ? o.offset : o.triggerOffset;
  std::vector<TriggerGate> gs;
  if (tw > 0)
    gs.push_back({to - tw / 2, to + tw / 2});
  auto gates = [&](int) -> const std::vector<TriggerGate>& {
    return gs;
  };
  const double start = std::min({0., o.offset - width / 2, to - tw / 2}) - o.warmup, end = std::max({o.tail, o.offset + width / 2, to + tw / 2});
  std::vector<Pulse> dark;
  double lambda = rate / 1000.;
  if (lambda > 0) {
    auto n = std::poisson_distribution<uint64_t>(lambda * (end - start))(rng);
    check(n < 1000000, "Too many dark avalanches in one scan trial");
    std::uniform_real_distribution<double> time(start, end);
    for (uint64_t j = 0; j < n; ++j)
      dark.push_back(make(time(rng), true, o.sptr, rng));
  }
  // Use the same primary dark history in the signal and noise-only trials. Secondary
  // generation is independent; this does not bias the marginal efficiencies.
  auto signal = dark;
  signal.push_back(make(0, false, o.sptr, rng));
  c.clockPhaseNs += std::uniform_real_distribution<double>(0., c.clockNs)(rng);
  bool high = false, full = false;
  simulateElectronics(signal, c, rng, 1000000, gates, r.s, nullptr, [&](const BusyInterval& x) {if(x.start<0&&x.end>0){if(x.reason==1)high=true;
      else full=true;
    } });
  r.high = high;
  r.full = full;
  auto in = [&](const Pulse& q) {
    return width <= 0 ? (q.channel.timeNs >= o.offset && q.channel.timeNs < o.offset + o.tail) : acquired(q.channel.timeNs, 0, 0, width, o.offset, q.highUntilNs - q.channel.trueTimeNs, o.overlap);
  };
  for (const auto& q : signal) {
    if (q.event == 0 && q.leadingPrimary && (width <= 0 || in(q)))
      r.acquired = 1;
    else if (q.event < 0 && in(q))
      ++r.noise;
  }
  ElectronicsStats unused;
  simulateElectronics(dark, c, rng, 1000000, gates, unused);
  for (const auto& q : dark)
    if (in(q))
      ++r.noiseOnly;
  r.noiseEvents = r.noiseOnly > 0;
  return r;
}
} // namespace
int main(int argc, char** argv)
{
  try {
    Options o;
    o.electronics.model = "sipm_plus_alcor";
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto v = [&]() {
        check(++i < argc, "Missing value for " + a);
        return std::string(argv[i]);
      };
      auto n = [&]() {
        return number(v());
      };
      if (a == "--help" || a == "-h") {
        std::cout << "scanRICHElectronics [--dcr-list 0,1,2,4,8] [--gate-widths 1,2,4,10] [--trials 3000]\n  --response-model off|sipm|alcor|sipm_plus_alcor --electronics-config FILE --electronics-param key=value\n  --trigger-mode continuous|veto|reset --trigger-width-ns N --trigger-offset-ns N\n  --prehistory-ns 2000 --tail-ns 100 --gate-offset-ns 0 --gate-mode leading-edge|overlap --sptr-ns 0 --seed 12345 --output FILE\nDCR in total MHz per SiPM; all gate widths in ns. Gate width 0: no signal gate, count background from offset to offset+tail.\n";
        return 0;
      } else if (a == "--dcr-list")
        o.rates = list(v());
      else if (a == "--dcr-mhz")
        o.rates = {n()};
      else if (a == "--gate-widths")
        o.widths = list(v());
      else if (a == "--gate-width-ns")
        o.widths = {n()};
      else if (a == "--trials") {
        auto x = n();
        check(x >= 1 && x <= 10000000 && x == std::floor(x), "Invalid trials");
        o.trials = unsigned(x);
      } else if (a == "--prehistory-ns")
        o.warmup = n();
      else if (a == "--tail-ns")
        o.tail = n();
      else if (a == "--gate-offset-ns")
        o.offset = n();
      else if (a == "--gate-mode") {
        auto m = v();
        check(m == "leading-edge" || m == "overlap", "Invalid gate mode");
        o.overlap = m == "overlap";
      } else if (a == "--sptr-ns")
        o.sptr = n();
      else if (a == "--trigger-width-ns")
        o.triggerWidth = n();
      else if (a == "--trigger-offset-ns")
        o.triggerOffset = n();
      else if (a == "--seed") {
        auto x = n();
        check(x >= 0 && x <= 9007199254740991. && x == std::floor(x), "Invalid seed");
        o.seed = uint64_t(x);
      } else if (a == "--output")
        o.output = v();
      else if (a == "--electronics-config")
        loadElectronicsConfig(o.electronics, v());
      else if (a == "--response-model")
        o.electronics.model = v();
      else if (a == "--trigger-mode")
        o.electronics.trigger = v();
      else if (a == "--electronics-param") {
        auto x = v();
        auto j = x.find('=');
        check(j != std::string::npos, "Expected key=value");
        setElectronicsParameter(o.electronics, x.substr(0, j), x.substr(j + 1));
      } else
        throw std::runtime_error("Unknown option " + a);
    }
    validateElectronics(o.electronics);
    check(o.tail > 0 && o.warmup >= 0 && o.sptr >= 0 && o.triggerWidth >= -1, "Invalid scan intervals");
    for (auto x : o.rates)
      check(x >= 0, "Negative DCR");
    for (auto x : o.widths)
      check(x >= 0, "Negative gate width");
    if (o.overlap)
      check((o.electronics.model == "sipm" || o.electronics.model == "sipm_plus_alcor") && o.electronics.trigger == "continuous", "Overlap requires waveform and continuous triggering");
    if (o.electronics.trigger != "continuous")
      check(o.electronics.model != "off" && (o.triggerWidth > 0 || (o.triggerWidth < 0 && std::all_of(o.widths.begin(), o.widths.end(), [](double x) { return x > 0; }))), "Trigger mode requires a positive gate");
    check(!std::filesystem::exists(o.output) && !std::filesystem::exists(o.output + ".config.txt"), "Output already exists");
    std::ofstream f(o.output);
    check(bool(f), "Cannot create scan file");
    f << std::setprecision(12) << "dcrMHzPerSiPM,gateWidthNs,trials,signalEfficiency,signalEfficiencyError,discriminatorLoss,tdcLoss,vetoLoss,gateLoss,meanNoisePulses,noiseProbability,meanNoiseWithSignal,discriminatorHighAtSignal,allTdcBusyAtSignal\n";
    std::ofstream meta(o.output + ".config.txt");
    meta << electronicsDescription(o.electronics) << "; seed=" << o.seed << "; prehistoryNs=" << o.warmup << "; tailNs=" << o.tail << "; gateOffsetNs=" << o.offset << "; triggerWidthNs=" << o.triggerWidth << "; triggerOffsetNs=" << o.triggerOffset << "; sptrNs=" << o.sptr << "; gateMode=" << (o.overlap ? "overlap" : "leading-edge") << '\n';
    check(bool(meta), "Cannot save configuration");
    std::mt19937_64 rng(o.seed);
    for (double rate : o.rates)
      for (double width : o.widths) {
        Result r;
        for (unsigned i = 0; i < o.trials; ++i) {
          auto q = trial(o, rate, width, rng);
          r.s.add(q.s);
          r.acquired += q.acquired;
          r.noiseOnly += q.noiseOnly;
          r.noise += q.noise;
          r.noiseEvents += q.noiseEvents;
          r.high += q.high;
          r.full += q.full;
        }
        double n = o.trials, eff = r.acquired / n, disc = (r.s.signalMerged + r.s.signalNoEdge) / n, tdc = r.s.signalTdcLost / n, veto = r.s.signalVeto / n, gate = (o.electronics.model == "off" ? 1. : r.s.signalRecorded / n) - eff;
        if (gate < -1e-10 || std::abs(eff + disc + tdc + veto + gate - 1) > 1e-9)
          throw std::runtime_error("Signal outcome accounting failed");
        f << rate << ',' << width << ',' << o.trials << ',' << eff << ',' << std::sqrt(eff * (1 - eff) / n) << ',' << disc << ',' << tdc << ',' << veto << ',' << gate << ',' << r.noiseOnly / n << ',' << r.noiseEvents / n << ',' << r.noise / n << ',' << r.high / n << ',' << r.full / n << '\n';
        f.flush();
        check(bool(f), "Cannot write scan output");
        std::cout << "DCR " << rate << " MHz, gate " << width << " ns: efficiency " << eff << "\n";
      }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[RICH electronics scan] " << e.what() << '\n';
    return 1;
  }
}

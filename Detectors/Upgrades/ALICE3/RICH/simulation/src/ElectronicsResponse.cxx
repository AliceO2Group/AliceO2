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
#include <array>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <numeric>
namespace o2::rich
{
namespace
{
#define REAL_PARAMS(X) X(slowNs) X(fastNs) X(fastFraction) X(responseSigmaNs) X(gain) X(gainSigma) X(promptXT) X(delayedXT) X(delayedNs) X(afterpulse) X(afterpulseNs) X(recoveryNs) X(thresholdPE) X(stepNs) X(tailConstants) X(clockNs) X(clockPhaseNs) X(conversionOverhead)
#define INT_PARAMS(X) X(tdcCount) X(interpolation)
#define BOOL_PARAMS(X) X(quantize) X(causal)
std::string trim(std::string x)
{
  auto a = x.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) {
    return {};
  }
  return x.substr(a, x.find_last_not_of(" \t\r\n") - a + 1);
}
void check(bool b, const std::string& m)
{
  if (!b) {
    throw std::invalid_argument(m);
  }
}
double number(const std::string& s)
{
  size_t n = 0;
  double x = std::stod(s, &n);
  check(n == s.size() && std::isfinite(x), "Invalid electronics number: " + s);
  return x;
}
} // namespace
void setElectronicsParameter(ElectronicsConfig& c, const std::string& k, const std::string& v)
{
  if (k == "libraryHistories") {
    double n = number(v);
    check(n >= 1 && n <= 100000 && n == std::floor(n), "Invalid libraryHistories");
    c.libraryHistories = unsigned(n);
    return;
  }
  if (k == "waveformMethod") {
    c.waveformMethod = v;
    return;
  }
  if (k == "model") {
    c.model = v;
    return;
  }
  if (k == "trigger") {
    c.trigger = v;
    return;
  }
#define SET_R(x)     \
  if (k == #x) {     \
    c.x = number(v); \
    return;          \
  }
  REAL_PARAMS(SET_R)
#undef SET_R
#define SET_I(x)                                                                \
  if (k == #x) {                                                                \
    double n = number(v);                                                       \
    check(n >= 1 && n <= 100000 && n == std::floor(n), "Invalid integer " + k); \
    c.x = unsigned(n);                                                          \
    return;                                                                     \
  }
  INT_PARAMS(SET_I)
#undef SET_I
#define SET_B(x)                                                                     \
  if (k == #x) {                                                                     \
    check(v == "true" || v == "false" || v == "0" || v == "1", "Invalid bool " + k); \
    c.x = v == "true" || v == "1";                                                   \
    return;                                                                          \
  }
  BOOL_PARAMS(SET_B)
#undef SET_B
  throw std::invalid_argument("Unknown electronics parameter: " + k);
}
void loadElectronicsConfig(ElectronicsConfig& c, const std::string& filename)
{
  std::ifstream f(filename);
  check(bool(f), "Cannot open electronics config " + filename);
  std::string line;
  int n = 0;
  while (std::getline(f, line)) {
    ++n;
    line = trim(line.substr(0, line.find('#')));
    if (line.empty()) {
      continue;
    }
    auto eq = line.find('=');
    check(eq != std::string::npos, "Expected key=value in " + filename + ":" + std::to_string(n));
    setElectronicsParameter(c, trim(line.substr(0, eq)), trim(line.substr(eq + 1)));
  }
}
void validateElectronics(const ElectronicsConfig& c)
{
  check(c.waveformMethod == "library_hybrid" || c.waveformMethod == "full", "Invalid waveformMethod: use library_hybrid or full");
  check(c.libraryHistories > 0 && c.libraryHistories <= 100000, "Invalid libraryHistories (1..100000)");
  check(c.model == "off" || c.model == "sipm" || c.model == "alcor" || c.model == "sipm_plus_alcor", "Invalid response model: use off, sipm, alcor or sipm_plus_alcor");
  check(c.trigger == "continuous" || c.trigger == "veto" || c.trigger == "reset", "Invalid trigger mode");
#define FIN(x) check(std::isfinite(c.x), "Invalid " #x);
  REAL_PARAMS(FIN)
#undef FIN
  for (double x : {c.slowNs, c.fastNs, c.gain, c.delayedNs, c.afterpulseNs, c.recoveryNs, c.stepNs, c.clockNs}) {
    check(x > 0, "Electronics time constants/gain must be positive");
  }
  for (double x : {c.fastFraction, c.afterpulse}) {
    check(x >= 0 && x <= 1, "Invalid electronics fraction");
  }
  for (double x : {c.promptXT, c.delayedXT}) {
    check(x >= 0 && x < 1, "Borel branching mean must be in [0,1)");
  }
  check(c.responseSigmaNs >= 0 && c.gainSigma >= 0 && c.thresholdPE > 0 && c.tailConstants >= 10 && c.tailConstants <= 100 && c.tdcCount > 0 && c.tdcCount <= 64 && c.interpolation > 0 && c.interpolation <= 4096 && c.conversionOverhead >= 0, "Invalid electronics configuration");
  check(c.causal || c.responseSigmaNs == 0, "Only the causal efficient-macro convention is supported (causal=true)");
  check(c.responseSigmaNs / std::min(c.slowNs, c.fastFraction > 0 ? c.fastNs : c.slowNs) < 10, "Response sigma too large for supported pulse-shape calculation");
  check(c.responseSigmaNs == 0 || c.stepNs <= c.responseSigmaNs, "stepNs must not exceed responseSigmaNs");
}
std::string electronicsDescription(const ElectronicsConfig& c)
{
  std::ostringstream s;
  s << std::setprecision(17) << "responseModel=" << c.model << "; triggerMode=" << c.trigger;
#define WRITE(x) s << "; " #x "=" << c.x;
  REAL_PARAMS(WRITE)
  INT_PARAMS(WRITE)
  BOOL_PARAMS(WRITE)
#undef WRITE
  return s.str();
}
#undef REAL_PARAMS
#undef INT_PARAMS
#undef BOOL_PARAMS
// TDC_ALCOR_testing.C: use floor rather than truncation for negative prehistory.
double conversionTime(double t, const ElectronicsConfig& c)
{
  double phase = (t + c.clockPhaseNs) / c.clockNs;
  double delta = (std::floor(phase) + 1. - phase) * c.clockNs;
  if (delta < c.clockNs / 2) {
    delta += c.clockNs;
  }
  double fine = std::floor(delta / c.clockNs * c.interpolation);
  return (fine + c.conversionOverhead) * c.clockNs;
}
// Same causal Gaussian-convolved two-exponential shape as the efficient ROOT macro.
double singleAvalancheShape(double t, const ElectronicsConfig& c)
{
  if (t < 0) {
    return 0;
  }
  auto term = [&](double tau) {
    double r = c.responseSigmaNs / tau;
    double smooth = r > 0 ? .5 * std::exp(.5 * r * r) * std::erfc((r - t / c.responseSigmaNs) / std::sqrt(2.)) : 1.;
    return std::exp(-t / tau) * smooth / tau;
  };
  return (1. - c.fastFraction) * term(c.slowNs) + (c.fastFraction > 0 ? c.fastFraction * term(c.fastNs) : 0.);
}
void ElectronicsStats::add(const ElectronicsStats& a)
{
#define ADD(x) x += a.x;
  ADD(signal)
  ADD(dark)
  ADD(secondary)
  ADD(signalEdges)
  ADD(darkEdges)
  ADD(signalRecorded)
  ADD(darkRecorded)
  ADD(signalMerged)
  ADD(darkMerged)
  ADD(signalNoEdge)
  ADD(darkNoEdge)
  ADD(signalTdcLost)
  ADD(darkTdcLost)
  ADD(signalVeto)
  ADD(darkVeto)
  ADD(edges)
  ADD(recorded)
#undef ADD
}
namespace
{
struct Avalanche {
  Pulse q;
  double gain = 1;
  bool primary = true;
};
double waveformThreshold(const ElectronicsConfig& c)
{
  double peak = 0;
  double stop = 10 * c.responseSigmaNs;
  size_t samples = size_t(std::ceil(stop / c.stepNs));
  check(samples < 100000, "Too many pulse-shape samples");
  for (size_t j = 0; j <= samples; ++j) {
    peak = std::max(peak, singleAvalancheShape(std::min(stop, j * c.stepNs), c));
  }
  double threshold = c.thresholdPE * c.gain * peak;
  check(threshold > 0, "Zero threshold");
  return threshold;
}

struct Excursion {
  double rise, fall;
  std::vector<size_t> members;
};
// Evaluate only around arrivals; between the end of the Gaussian rise and the
// next arrival all components decay. Exponentials are truncated after tailConstants
// time constants; the discriminator is evaluated with a configurable step in rises.
// This avoids waveform sampling over long empty gaps.
std::vector<Excursion> excursions(const std::vector<Avalanche>& a, const ElectronicsConfig& c, double threshold)
{
  std::vector<Excursion> out;
  double horizon = c.tailConstants * std::max(c.slowNs, c.fastFraction > 0 ? c.fastNs : c.slowNs) + 10 * c.responseSigmaNs;
  double riseLength = 10 * c.responseSigmaNs;
  bool high = false;
  double rise = 0.;
  auto eval = [&](size_t end, double t) {
    double sum = 0;
    for (size_t j = end; j > 0;) {
      --j;
      double dt = t - a[j].q.channel.trueTimeNs;
      if (dt > horizon) {
        break;
      }
      sum += a[j].gain * singleAvalancheShape(dt, c);
    }
    return sum;
  };
  auto crossing = [&](size_t n, double l, double r, bool up) {
    for (int j = 0; j < 35; ++j) {
      double m = (l + r) / 2;
      if ((eval(n, m) >= threshold) == up) {
        r = m;
      } else {
        l = m;
      }
    }
    return (l + r) / 2;
  };
  auto transition = [&](bool now, double t) {
    if (now == high) {
      return;
    }
    if (now) {
      rise = t;
    } else {
      out.push_back({rise, t, {}});
    }
    high = now;
  };
  for (size_t i = 0; i < a.size();) {
    double t = a[i].q.channel.trueTimeNs;
    size_t n = i + 1;
    while (n < a.size() && a[n].q.channel.trueTimeNs == t) {
      ++n;
    }
    double next = n < a.size() ? a[n].q.channel.trueTimeNs : t + horizon + 1.;
    transition(eval(n, t) >= threshold, t);
    double r = std::min(next, t + riseLength), l = t;
    while (l < r) {
      double z = std::min(r, l + c.stepNs);
      if (z <= l) {
        throw std::runtime_error("Electronics time precision exhausted");
      }
      bool now = eval(n, z) >= threshold;
      if (now != high) {
        transition(now, crossing(n, l, z, now));
      }
      l = z;
    }
    if (next > r) {
      bool now = eval(n, next) >= threshold;
      if (now != high) {
        transition(now, crossing(n, r, next, now));
      }
    }
    i = n;
  }
  if (high) {
    throw std::runtime_error("Waveform did not fall within configured tail");
  }
  // Assign to the first excursion whose falling edge is after the avalanche.
  // Subthreshold precursors within the rise interval can contribute; older tails
  // influence the threshold but are not given a new truth label or charge.
  size_t e = 0;
  for (size_t j = 0; j < a.size(); ++j) {
    double t = a[j].q.channel.trueTimeNs;
    while (e < out.size() && out[e].fall <= t) {
      ++e;
    }
    if (e < out.size() && t >= out[e].rise - riseLength - 1e-8) {
      out[e].members.push_back(j);
    }
  }
  return out;
}
size_t borel(std::mt19937_64& rng, double p, size_t cap)
{
  size_t total = 1;
  std::poisson_distribution<unsigned> offspring(p);
  for (size_t j = 0; j < total; ++j) {
    auto n = offspring(rng);
    if (n > cap - total) {
      throw std::runtime_error("Correlated avalanche limit exceeded");
    }
    total += n;
  }
  return total - 1;
}
// State is kept for the entire channel history, not reset at collision boundaries.
struct DigitalState {
  const ElectronicsConfig& c;
  const std::vector<TriggerGate>& g;
  bool tdc;
  std::array<double, 64> free;
  size_t resetIndex = 0;
  DigitalState(const ElectronicsConfig& config, const std::vector<TriggerGate>& gates, bool useTdc) : c(config), g(gates), tdc(useTdc)
  {
    if (tdc) {
      std::fill_n(free.begin(), c.tdcCount, -std::numeric_limits<double>::infinity());
    }
  }
  std::pair<bool, bool> edge(double rise, double fall, const ChannelResponse& first, const std::function<void(const BusyInterval&)>& busy)
  {
    if (busy && fall > rise) {
      busy({first.module, first.row, first.column, rise, fall, 1});
    }
    if (tdc && c.trigger == "reset") {
      while (resetIndex < g.size() && g[resetIndex].start <= rise) {
        std::fill_n(free.begin(), c.tdcCount, g[resetIndex].start);
        ++resetIndex;
      }
    }
    bool permitted = true;
    if (c.trigger != "continuous" && !g.empty()) {
      auto i = std::upper_bound(g.begin(), g.end(), rise, [](double x, const TriggerGate& y) {
        return x < y.start;
      });
      permitted = i != g.begin() && rise < std::prev(i)->end;
    }
    bool accepted = permitted;
    if (tdc && accepted) {
      auto slot = std::min_element(free.begin(), free.begin() + c.tdcCount);
      accepted = *slot <= rise;
      if (accepted) {
        *slot = rise + conversionTime(rise, c);
        double until = *std::min_element(free.begin(), free.begin() + c.tdcCount);
        if (c.trigger == "reset" && resetIndex < g.size()) {
          until = std::min(until, g[resetIndex].start);
        }
        if (busy && until > rise) {
          busy({first.module, first.row, first.column, rise, until, 2});
        }
      }
    }
    return {permitted, accepted};
  }
};
void recordExcursions(const std::vector<Avalanche>& a, const std::vector<Excursion>& ex, const ChannelResponse& first, const ElectronicsConfig& c, bool tdc, const GateLookup& gates, ElectronicsStats& st, std::vector<Pulse>& output, const std::function<void(const BusyInterval&)>& busy, const std::function<bool(const Pulse&)>& keep = {})
{
  std::vector<bool> classified(a.size(), false);
  DigitalState digital(c, gates(first.module), tdc);
  for (auto& e : ex) {
    ++st.edges;
    auto [permitted, accepted] = digital.edge(e.rise, e.fall, first, busy);
    size_t lead = a.size();
    for (size_t j : e.members) {
      if (a[j].q.channel.trueTimeNs <= e.rise + 1e-8) {
        if (lead == a.size() || (!a[lead].primary && a[j].primary)) {
          lead = j;
        }
      }
    }
    if (lead == a.size() && !e.members.empty()) {
      lead = e.members.front();
    }
    for (size_t j : e.members) {
      if (!a[j].primary) {
        continue;
      }
      classified[j] = true;
      bool d = a[j].q.dark != 0;
      if (j != lead) {
        ++(d ? st.darkMerged : st.signalMerged);
        continue;
      }
      ++(d ? st.darkEdges : st.signalEdges);
      if (!permitted) {
        ++(d ? st.darkVeto : st.signalVeto);
      } else if (!accepted) {
        ++(d ? st.darkTdcLost : st.signalTdcLost);
      } else {
        ++(d ? st.darkRecorded : st.signalRecorded);
      }
    }
    if (!accepted || lead == a.size()) {
      continue; // a threshold crossing without a recent attributed avalanche is not emitted
    }
    Pulse q = a[lead].q;
    q.leadingPrimary = a[lead].primary;
    auto& ch = q.channel;
    double physical = e.rise, jitter = ch.timeNs - ch.trueTimeNs;
    ch.trueTimeNs = physical;
    ch.timeNs = physical + jitter;
    if (tdc && c.quantize) {
      double lsb = c.clockNs / c.interpolation;
      ch.timeNs = (std::floor((ch.timeNs + c.clockPhaseNs) / lsb) + .5) * lsb - c.clockPhaseNs;
    }
    q.highUntilNs = e.fall;
    ch.charge = 0;
    q.dark = 0;
    ch.hitTracks.clear();
    ch.parentTracks.clear();
    q.directExtra.clear();
    q.parentExtra.clear();
    // Charge proxy includes all avalanches attributed to this recorded excursion.
    for (size_t j : e.members) {
      const auto& x = a[j].q;
      ++ch.charge;
      q.dark += x.dark;
      for (int id : x.channel.hitTracks) {
        q.directExtra.emplace_back(x.event, id);
      }
      for (int id : x.channel.parentTracks) {
        q.parentExtra.emplace_back(x.event, id);
      }
    }
    ++st.recorded;
    if (!keep || keep(q)) {
      output.push_back(std::move(q));
    }
  }
  for (size_t j = 0; j < a.size(); ++j) {
    if (a[j].primary && !classified[j]) {
      ++(a[j].q.dark ? st.darkNoEdge : st.signalNoEdge);
    }
  }
}
} // namespace
void simulateElectronics(std::vector<Pulse>& p, const ElectronicsConfig& c, std::mt19937_64& rng, size_t cap, const GateLookup& gates, ElectronicsStats& total, std::vector<ElectronicsStats>* byModule, const std::function<void(const BusyInterval&)>& busy)
{
  validateElectronics(c);
  if (c.model == "off") {
    sortPulses(p);
    return;
  }
  check(p.size() <= cap, "Avalanche limit exceeded");
  bool waveform = c.model == "sipm" || c.model == "sipm_plus_alcor", tdc = c.model == "alcor" || c.model == "sipm_plus_alcor";
  auto key = [](const Pulse& q) {
    return std::tuple(q.channel.module, q.channel.row, q.channel.column, q.channel.trueTimeNs);
  };
  std::stable_sort(p.begin(), p.end(), [&](const Pulse& a, const Pulse& b) {
    return key(a) < key(b);
  });
  double threshold = waveform ? waveformThreshold(c) : 0.;
  std::vector<Pulse> output;
  output.reserve(p.size());
  size_t generated = p.size();
  for (size_t begin = 0; begin < p.size();) {
    size_t end = begin + 1;
    auto& first = p[begin].channel;
    while (end < p.size() && p[end].channel.module == first.module && p[end].channel.row == first.row && p[end].channel.column == first.column) {
      ++end;
    }
    ElectronicsStats st;
    std::vector<Avalanche> a;
    a.reserve(end - begin);
    auto drawGain = [&]() {
      return c.gainSigma > 0 ? std::max(0., std::normal_distribution<double>(c.gain, c.gainSigma)(rng)) : c.gain;
    };
    for (size_t j = begin; j < end; ++j) {
      auto& q = p[j];
      check(q.channel.charge == 1, "Electronics requires unmerged primary avalanches");
      if (q.dark) {
        ++st.dark;
      } else {
        ++st.signal;
      }
      a.push_back({q, waveform ? drawGain() : 1., true});
      if (!waveform) {
        continue;
      }
      auto extra = [&](double dt, double scale) {
        if (generated >= cap) {
          throw std::runtime_error("Correlated avalanche limit exceeded");
        }
        ++generated;
        ++st.secondary;
        auto copy = q;
        copy.channel.trueTimeNs += dt;
        copy.channel.timeNs += dt;
        a.push_back({std::move(copy), scale * drawGain(), false});
      };
      for (size_t n = borel(rng, c.promptXT, cap); n > 0; --n) {
        extra(0, 1);
      }
      for (size_t n = borel(rng, c.delayedXT, cap); n > 0; --n) {
        extra(std::exponential_distribution<double>(1 / c.delayedNs)(rng), 1);
      }
      if (c.afterpulse > 0) {
        double dt = std::exponential_distribution<double>(1 / c.afterpulseNs)(rng), rec = -std::expm1(-dt / c.recoveryNs);
        if (std::bernoulli_distribution(c.afterpulse * rec)(rng)) {
          extra(dt, rec);
        }
      }
    }
    std::stable_sort(a.begin(), a.end(), [](auto& x, auto& y) {
      return x.q.channel.trueTimeNs < y.q.channel.trueTimeNs;
    });
    std::vector<Excursion> ex;
    if (waveform) {
      ex = excursions(a, c, threshold);
    } else {
      for (size_t j = 0; j < a.size(); ++j) {
        double t = a[j].q.channel.trueTimeNs;
        ex.push_back({t, t, {j}});
      }
    }
    recordExcursions(a, ex, first, c, tdc, gates, st, output, busy);
    total.add(st);
    if (byModule) {
      byModule->at(first.module).add(st);
    }
    begin = end;
  }
  p = std::move(output);
  std::stable_sort(p.begin(), p.end(), [](auto& a, auto& b) {
    return a.channel.timeNs < b.channel.timeNs;
  });
}

std::string analogDescription(const ElectronicsConfig& c)
{
  std::ostringstream s;
  s << std::setprecision(17) << "dark-library-v1";
#define PARAM(x) s << ";" #x "=" << c.x;
  PARAM(slowNs)
  PARAM(fastNs)
  PARAM(fastFraction)
  PARAM(responseSigmaNs)
  PARAM(gain)
  PARAM(gainSigma)
  PARAM(promptXT)
  PARAM(delayedXT)
  PARAM(delayedNs)
  PARAM(afterpulse)
  PARAM(afterpulseNs)
  PARAM(recoveryNs)
  PARAM(thresholdPE)
  PARAM(stepNs)
  PARAM(tailConstants)
  PARAM(causal)
#undef PARAM
  return s.str();
}
namespace
{
// Same primary/secondary generation law as the reference implementation.
void appendLibraryAvalanches(DarkHistory& h, double t, unsigned parent, const ElectronicsConfig& c, std::mt19937_64& rng, size_t cap)
{
  auto gain = [&]() {
    return c.gainSigma > 0 ? std::max(0., std::normal_distribution<double>(c.gain, c.gainSigma)(rng)) : c.gain;
  };
  auto append = [&](double dt, double scale, bool primary) {
    check(h.avalanches.size() < cap, "Library avalanche limit exceeded");
    h.avalanches.push_back({t + dt, scale * gain(), t, parent, primary});
  };
  append(0, 1, true);
  ++h.primaries;
  for (size_t n = borel(rng, c.promptXT, cap); n > 0; --n) {
    append(0, 1, false);
  }
  for (size_t n = borel(rng, c.delayedXT, cap); n > 0; --n) {
    append(std::exponential_distribution<double>(1 / c.delayedNs)(rng), 1, false);
  }
  if (c.afterpulse > 0) {
    double dt = std::exponential_distribution<double>(1 / c.afterpulseNs)(rng), rec = -std::expm1(-dt / c.recoveryNs);
    if (std::bernoulli_distribution(c.afterpulse * rec)(rng)) {
      append(dt, rec, false);
    }
  }
}
void calculateLibraryEdges(DarkHistory& h, const ElectronicsConfig& c, double threshold)
{
  h.edges.clear();
  h.noEdge = h.primaries;
  std::vector<Avalanche> a;
  a.reserve(h.avalanches.size());
  for (const auto& x : h.avalanches) {
    Pulse q;
    q.dark = 1;
    q.channel.trueTimeNs = q.channel.timeNs = x.time;
    q.channel.charge = 1;
    a.push_back({std::move(q), x.gain, x.primary});
  }
  for (const auto& e : excursions(a, c, threshold)) {
    // Same lead and attribution convention as recordExcursions.
    size_t lead = a.size();
    unsigned primaries = 0;
    for (auto j : e.members) {
      if (a[j].primary) {
        ++primaries;
      }
      if (a[j].q.channel.trueTimeNs <= e.rise + 1e-8 && (lead == a.size() || (!a[lead].primary && a[j].primary))) {
        lead = j;
      }
    }
    if (lead == a.size() && !e.members.empty()) {
      lead = e.members.front();
    }
    if (lead == a.size()) {
      h.edges.push_back({e.rise, e.fall, 0, 0, 0, false});
      continue;
    }
    h.edges.push_back({e.rise, e.fall, unsigned(e.members.size()), primaries, h.avalanches[lead].parent, a[lead].primary});
    h.noEdge -= primaries;
  }
}
uint64_t mix(uint64_t x)
{
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
// Parent-specific jitter, reproducible even when the edge is vetoed or merged.
// Box-Muller avoids constructing a random engine for every channel.
double darkJitter(uint64_t seed, unsigned parent, double sigma)
{
  if (sigma == 0) {
    return 0;
  }
  auto unit = [](uint64_t x) {
    return (double(x >> 12) + .5) * 0x1p-52;
  };
  uint64_t k = mix(seed ^ uint64_t(parent));
  return sigma * std::sqrt(-2 * std::log(unit(k))) * std::cos(6.283185307179586 * unit(mix(k)));
}
uint64_t nonzeroPoisson(double mean, std::mt19937_64& rng)
{
  if (mean >= 1) {
    std::poisson_distribution<uint64_t> p(mean);
    uint64_t n;
    do {
      n = p(rng);
    } while (!n);
    return n;
  }
  double u = std::generate_canonical<double, 53>(rng), p = mean / std::expm1(mean), sum = p;
  uint64_t n = 1;
  while (u >= sum) {
    p *= mean / double(++n);
    double next = sum + p;
    if (next == sum) {
      break;
    }
    sum = next;
  }
  return n;
}
} // namespace
DarkResponseLibrary generateDarkLibrary(double rate, double duration, size_t histories, const ElectronicsConfig& c, uint64_t seed, size_t cap, const std::function<void(size_t, size_t)>& progress)
{
  validateElectronics(c);
  double mean = rate * .001 * duration;
  check(std::isfinite(mean) && mean > 0 && mean <= double(cap) && histories > 0 && histories <= 1000000, "Invalid dark response library size/rate/duration");
  DarkResponseLibrary out;
  out.rateMHz = rate;
  out.durationNs = duration;
  out.histories.reserve(histories);
  std::mt19937_64 rng(seed);
  double threshold = waveformThreshold(c);
  std::uniform_real_distribution<double> time(0, duration);
  size_t totalAvalanches = 0;
  for (size_t i = 0; i < histories; ++i) {
    DarkHistory h;
    auto n = nonzeroPoisson(mean, rng);
    check(n <= cap, "Library primary avalanche limit exceeded");
    std::vector<double> t(n);
    for (auto& x : t) {
      x = time(rng);
    }
    std::sort(t.begin(), t.end());
    for (size_t j = 0; j < t.size(); ++j) {
      appendLibraryAvalanches(h, t[j], unsigned(j), c, rng, cap);
    }
    std::stable_sort(h.avalanches.begin(), h.avalanches.end(), [](auto& a, auto& b) {
      return a.time < b.time;
    });
    check(h.avalanches.size() <= 5000000 - totalAvalanches, "Library exceeds 5 million stored avalanches; reduce libraryHistories or shorten frame");
    totalAvalanches += h.avalanches.size();
    calculateLibraryEdges(h, c, threshold);
    out.histories.push_back(std::move(h));
    if (progress) {
      progress(i + 1, histories);
    }
  }
  return out;
}
DarkHistory prefixDarkHistory(const DarkHistory& h, double duration, const ElectronicsConfig& c)
{
  // The omitted first primary cannot affect the causal waveform before its time.
  double cut = std::numeric_limits<double>::infinity();
  for (const auto& x : h.avalanches) {
    if (x.primary && x.time >= duration) {
      cut = x.time;
      break;
    }
  }
  if (!std::isfinite(cut)) {
    return h;
  }
  DarkHistory p;
  double last = -std::numeric_limits<double>::infinity();
  for (const auto& x : h.avalanches) {
    if (x.parentTime < duration) {
      p.avalanches.push_back(x);
      p.primaries += x.primary;
      last = x.time;
    }
  }
  if (p.avalanches.empty()) {
    return p;
  }
  // If all retained arrivals have finished their rising region and the previous
  // excursion has fallen before the first removed primary, the prefix is exact.
  auto edge = std::lower_bound(h.edges.begin(), h.edges.end(), cut, [](const LibraryEdge& e, double t) {
    return e.fall < t;
  });
  if (last + 10 * c.responseSigmaNs < cut && (edge == h.edges.end() || edge->rise >= cut)) {
    p.edges.assign(h.edges.begin(), edge);
    p.noEdge = p.primaries;
    for (const auto& e : p.edges) {
      p.noEdge -= e.primaries;
    }
  } else {
    calculateLibraryEdges(p, c, waveformThreshold(c));
  }
  return p;
}
DarkLibraryFrame::DarkLibraryFrame(const DarkResponseLibrary& library, double duration, const ElectronicsConfig& c) : mLibrary(library), mDuration(duration), mConfig(c), mPrefixes(library.histories.size())
{
  check(duration > 0 && duration <= library.durationNs && !library.histories.empty(), "Dark response library does not cover requested frame");
}
double DarkLibraryFrame::nonemptyProbability() const { return -std::expm1(-mLibrary.rateMHz * .001 * mLibrary.durationNs); }
const DarkHistory& DarkLibraryFrame::history(size_t index)
{
  const auto& h = mLibrary.histories.at(index);
  if (mDuration == mLibrary.durationNs) {
    return h;
  }
  // Most short/low-DCR traces have no omitted primary; do not copy them.
  bool omitted = false;
  for (auto it = h.avalanches.rbegin(); it != h.avalanches.rend(); ++it) {
    if (it->time < mDuration) {
      break;
    }
    if (it->primary) {
      omitted = true;
      break;
    }
  }
  if (!omitted) {
    return h;
  }
  auto& p = mPrefixes.at(index);
  if (!p) {
    p = std::make_unique<DarkHistory>(prefixDarkHistory(h, mDuration, mConfig));
  }
  return *p;
}
double DarkLibraryFrame::timeShift(const DarkHistory& h, std::mt19937_64& rng) const
{
  if (h.avalanches.empty()) {
    return 0.;
  }
  // Earliest avalanche is necessarily a primary (all children are causal).
  double first = h.avalanches.front().time, last = first;
  for (auto it = h.avalanches.rbegin(); it != h.avalanches.rend(); ++it) {
    if (it->primary) {
      last = it->time;
      break;
    }
  }
  double slack = std::max(0., mDuration - (last - first));
  return std::generate_canonical<double, 53>(rng) * slack - first;
}
void simulateLibraryModule(std::vector<Pulse>& signals, int module, double start, DarkLibraryFrame& frame, const ElectronicsConfig& c, const DigitizerConfig& dc, std::mt19937_64& darkRng, std::mt19937_64& signalRng, size_t cap, const GateLookup& gates, ElectronicsStats& total, const std::function<void(const BusyInterval&)>& busy, const std::function<bool(const Pulse&)>& keep, const std::function<bool(double, double, double)>& candidate)
{
  check(c.model == "sipm" || c.model == "sipm_plus_alcor", "Library requires SiPM waveform response");
  bool tdc = c.model == "sipm_plus_alcor";
  double threshold = waveformThreshold(c), prob = frame.nonemptyProbability();
  const double sigma = dc.useTimeSmearing ? (dc.moduleSPTR.empty() ? dc.sptrNs : dc.moduleSPTR.at(module)) : 0.;
  std::vector<Pulse> output;
  size_t generated = signals.size();
  check(generated <= cap, "Signal avalanche limit exceeded");
  std::uniform_int_distribution<size_t> choose(0, frame.size() - 1);
  auto channel = [](const Pulse& q) {
    return Segmentation::channel(q.channel.row, q.channel.column);
  };
  std::stable_sort(signals.begin(), signals.end(), [&](const Pulse& a, const Pulse& b) {
    return std::tuple(channel(a), a.channel.trueTimeNs) < std::tuple(channel(b), b.channel.trueTimeNs);
  });
  std::vector<int> occupied;
  occupied.reserve(signals.size());
  auto account = [&](const DarkHistory& h) {
    check(h.avalanches.size() <= cap - generated, "Module library avalanche limit exceeded");
    generated += h.avalanches.size();
  };
  // Signal-bearing channels: use the same dark realization for analogue and TDC.
  // All real signals (also merged/rejected ones) and their correlated avalanches
  // contribute to the waveform. The full solver runs only for these channels.
  for (size_t i = 0; i < signals.size();) {
    size_t end = i + 1;
    int k = channel(signals[i]);
    while (end < signals.size() && channel(signals[end]) == k) {
      ++end;
    }
    occupied.push_back(k);
    const DarkHistory* h = nullptr;
    if (std::generate_canonical<double, 53>(darkRng) < prob) {
      h = &frame.history(choose(darkRng));
    }
    double shift = h ? frame.timeShift(*h, darkRng) : 0.;
    uint64_t jitterSeed = darkRng();
    auto first = signals[i].channel;
    ElectronicsStats st;
    std::vector<Avalanche> a;
    if (h) {
      account(*h);
      st.dark = h->primaries;
      st.secondary = h->avalanches.size() - h->primaries;
      a.reserve(h->avalanches.size() + end - i);
      for (const auto& x : h->avalanches) {
        Pulse q;
        q.dark = 1;
        q.channel.module = module;
        q.channel.row = first.row;
        q.channel.column = first.column;
        q.channel.charge = 1;
        q.channel.trueTimeNs = start + shift + x.time;
        q.channel.timeNs = q.channel.trueTimeNs + darkJitter(jitterSeed, x.parent, sigma);
        a.push_back({std::move(q), x.gain, x.primary});
      }
    }
    // Signal gain and correlated noise drawn exactly as for full waveform mode.
    auto gain = [&]() {
      return c.gainSigma > 0 ? std::max(0., std::normal_distribution<double>(c.gain, c.gainSigma)(signalRng)) : c.gain;
    };
    for (size_t j = i; j < end; ++j) {
      const auto& q = signals[j];
      check(q.dark == 0 && q.channel.charge == 1, "Library expects unmerged signal primaries");
      ++st.signal;
      a.push_back({q, gain(), true});
      auto extra = [&](double dt, double scale) {
        check(generated < cap, "Correlated avalanche limit exceeded");
        ++generated;
        ++st.secondary;
        auto copy = q;
        copy.channel.trueTimeNs += dt;
        copy.channel.timeNs += dt;
        a.push_back({std::move(copy), scale * gain(), false});
      };
      for (size_t n = borel(signalRng, c.promptXT, cap); n > 0; --n) {
        extra(0, 1);
      }
      for (size_t n = borel(signalRng, c.delayedXT, cap); n > 0; --n) {
        extra(std::exponential_distribution<double>(1 / c.delayedNs)(signalRng), 1);
      }
      if (c.afterpulse > 0) {
        double dt = std::exponential_distribution<double>(1 / c.afterpulseNs)(signalRng), rec = -std::expm1(-dt / c.recoveryNs);
        if (std::bernoulli_distribution(c.afterpulse * rec)(signalRng)) {
          extra(dt, rec);
        }
      }
    }
    std::stable_sort(a.begin(), a.end(), [](auto& x, auto& y) {
      return x.q.channel.trueTimeNs < y.q.channel.trueTimeNs;
    });
    recordExcursions(a, excursions(a, c, threshold), first, c, tdc, gates, st, output, busy, keep);
    total.add(st);
    i = end;
  }
  // The Box-Muller implementation above uses U >= 2^-53, so |jitter| < 9 sigma
  // for every representable draw. Half an LSB also bounds quantization error.
  // This is a conservative prefilter, not a cut on Gaussian tails.
  const double jitterBound = 9 * sigma + (tdc && c.quantize ? 0.5 * c.clockNs / c.interpolation : 0.) + 1e-8;
  // Exact Bernoulli skipping over channels that would have no primaries in the
  // library's full interval. Prefixing supplies the correct shorter-frame law.
  // No dense waveform or channel-by-channel scan is performed at low DCR.
  if (prob > 0) {
    double logEmpty = std::log1p(-prob);
    for (int k = 0; k < Segmentation::NChannels;) {
      double skip = prob == 1 ? 0 : std::floor(std::log1p(-std::generate_canonical<double, 53>(darkRng)) / logEmpty);
      if (skip >= Segmentation::NChannels - k) {
        break;
      }
      k += int(skip);
      int index = k++;
      if (std::binary_search(occupied.begin(), occupied.end(), index)) {
        continue;
      }
      const auto& h = frame.history(choose(darkRng));
      double shift = frame.timeShift(h, darkRng);
      uint64_t jitterSeed = darkRng();
      if (h.avalanches.empty()) {
        continue;
      }
      account(h);
      ElectronicsStats st;
      st.dark = h.primaries;
      st.secondary = h.avalanches.size() - h.primaries;
      st.darkNoEdge = h.noEdge;
      ChannelResponse first;
      first.module = module;
      first.row = index / Segmentation::NColumns;
      first.column = index % Segmentation::NColumns;
      DigitalState digital(c, gates(module), tdc);
      for (const auto& e : h.edges) {
        ++st.edges;
        double rise = start + shift + e.rise, fall = start + shift + e.fall;
        auto [permitted, accepted] = digital.edge(rise, fall, first, busy);
        st.darkMerged += e.primaries - unsigned(e.leadingPrimary);
        if (e.leadingPrimary) {
          ++st.darkEdges;
          if (!permitted) {
            ++st.darkVeto;
          } else if (!accepted) {
            ++st.darkTdcLost;
          } else {
            ++st.darkRecorded;
          }
        }
        if (!accepted || !e.charge) {
          continue;
        }
        ++st.recorded;
        if (candidate && !candidate(rise, fall, jitterBound)) {
          continue;
        }
        Pulse q;
        q.channel = first;
        q.channel.trueTimeNs = rise;
        q.channel.timeNs = rise + darkJitter(jitterSeed, e.parent, sigma);
        q.channel.charge = e.charge;
        q.dark = e.charge;
        q.leadingPrimary = e.leadingPrimary;
        q.highUntilNs = fall;
        if (tdc && c.quantize) {
          double lsb = c.clockNs / c.interpolation;
          q.channel.timeNs = (std::floor((q.channel.timeNs + c.clockPhaseNs) / lsb) + .5) * lsb - c.clockPhaseNs;
        }
        if (!keep || keep(q)) {
          output.push_back(std::move(q));
        }
      }
      total.add(st);
    }
  }
  signals = std::move(output);
  std::stable_sort(signals.begin(), signals.end(), [](auto& a, auto& b) {
    return a.channel.timeNs < b.channel.timeNs;
  });
}
} // namespace o2::rich

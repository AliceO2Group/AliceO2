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

#ifndef O2_RICH_READOUT_H
#define O2_RICH_READOUT_H
#include "RICHSimulation/Digitizer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace o2::rich
{
// Time coordinates are ns; DCR is primary avalanches in MHz per SiPM (not density).
struct Pulse {
  ChannelResponse channel;
  int event = -1; // -1: dark noise; labels are local to this source event
  uint64_t id = 0;
  unsigned dark = 0;
  bool leadingPrimary = true;
  double highUntilNs = 0.; // physical falling edge (or leading edge in delta mode)
  std::vector<std::pair<int, int>> directExtra, parentExtra;
};
struct ReadoutConfig {
  bool continuous = false, overlap = false;
  std::vector<double> moduleDCR;
  double dcr = 0., gate = 0., offset = 0., spacing = 25., prehistory = 0., tail = 100.;
  size_t maxPulses = 5000000;
};
inline bool inGate(double t, double collision, double centre, double width, double offset = 0.)
{
  return t >= collision + centre + offset - width / 2 && t < collision + centre + offset + width / 2;
}
inline bool acquired(double t, double collision, double centre, double width, double offset, double on, bool overlap)
{
  if (width <= 0)
    return true;
  if (!overlap)
    return inGate(t, collision, centre, width, offset);
  const double start = collision + centre + offset - width / 2, end = start + width;
  return inGate(t, collision, centre, width, offset) || (on > 0 && t < end && t + on > start);
}
inline void validateReadout(const ReadoutConfig& c)
{
  for (double x : {c.dcr, c.gate, c.spacing, c.prehistory, c.tail})
    if (!std::isfinite(x) || x < 0)
      throw std::invalid_argument("Invalid readout parameter");
  if (!std::isfinite(c.offset) || c.spacing <= 0 || c.tail <= 0 || !c.maxPulses)
    throw std::invalid_argument("Invalid readout interval or limit");
}
// Uniform spatial/time Poisson process over all active channels; no scan of empty channels.
inline void addDark(std::vector<Pulse>& p, int modules, double start, double end, const ReadoutConfig& cfg, const DigitizerConfig& dc, std::mt19937_64& rng)
{
  if (end <= start)
    return;
  if (!cfg.moduleDCR.empty() && cfg.moduleDCR.size() != size_t(modules))
    throw std::runtime_error("Invalid DCR module table");
  double total = cfg.dcr * modules;
  if (!cfg.moduleDCR.empty()) {
    total = 0.;
    for (double r : cfg.moduleDCR) {
      if (!std::isfinite(r) || r < 0.)
        throw std::runtime_error("Invalid DCR rate");
      total += r;
    }
  }
  if (total == 0)
    return;
  const double mean = total * .001 * Segmentation::NChannels * (end - start); // total MHz per SiPM -> ns^-1
  if (!std::isfinite(mean) || mean > double(cfg.maxPulses))
    throw std::runtime_error("DCR interval exceeds --max-pulses; reduce event batch or rate");
  auto n = std::poisson_distribution<uint64_t>(mean)(rng);
  if (n > cfg.maxPulses - p.size())
    throw std::runtime_error("Pulse limit exceeded");
  std::uniform_int_distribution<int> channel(0, modules * Segmentation::NChannels - 1), local(0, Segmentation::NChannels - 1);
  std::discrete_distribution<int> weighted(cfg.moduleDCR.begin(), cfg.moduleDCR.end());
  std::uniform_real_distribution<double> time(start, end);
  for (uint64_t i = 0; i < n; ++i) {
    int k = cfg.moduleDCR.empty() ? channel(rng) : weighted(rng) * Segmentation::NChannels + local(rng);
    Pulse q;
    q.dark = 1;
    auto& c = q.channel;
    c.module = k / Segmentation::NChannels;
    k %= Segmentation::NChannels;
    c.row = k / Segmentation::NColumns;
    c.column = k % Segmentation::NColumns;
    c.charge = 1;
    c.trueTimeNs = c.timeNs = time(rng);
    double sigma = dc.moduleSPTR.empty() ? dc.sptrNs : dc.moduleSPTR.at(c.module);
    if (dc.useTimeSmearing && sigma > 0)
      c.timeNs += std::normal_distribution<double>(0, sigma)(rng);
    q.highUntilNs = c.trueTimeNs;
    p.push_back(std::move(q));
  }
}
// Module-wise version, identical independent Poisson law without allocating the
// full detector's warm-up avalanches at once. RNG ordering differs from v1.
inline void addDarkModule(std::vector<Pulse>& p, int module, double start, double end, const ReadoutConfig& cfg, const DigitizerConfig& dc, std::mt19937_64& rng)
{
  const double rate = cfg.moduleDCR.empty() ? cfg.dcr : cfg.moduleDCR.at(module);
  if (!std::isfinite(rate) || rate < 0)
    throw std::runtime_error("Invalid total DCR rate");
  if (rate == 0 || end <= start)
    return;
  const double mean = rate * .001 * Segmentation::NChannels * (end - start);
  if (p.size() > cfg.maxPulses || !std::isfinite(mean) || mean > double(cfg.maxPulses))
    throw std::runtime_error("Module DCR interval exceeds --max-pulses; reduce event batch or rate");
  auto n = std::poisson_distribution<uint64_t>(mean)(rng);
  if (n > cfg.maxPulses - p.size())
    throw std::runtime_error("Module pulse limit exceeded");
  std::uniform_int_distribution<int> channel(0, Segmentation::NChannels - 1);
  std::uniform_real_distribution<double> time(start, end);
  double sigma = dc.moduleSPTR.empty() ? dc.sptrNs : dc.moduleSPTR.at(module);
  p.reserve(p.size() + n);
  for (uint64_t j = 0; j < n; ++j) {
    int k = channel(rng);
    Pulse q;
    q.dark = 1;
    auto& c = q.channel;
    c.module = module;
    c.row = k / Segmentation::NColumns;
    c.column = k % Segmentation::NColumns;
    c.charge = 1;
    c.trueTimeNs = c.timeNs = time(rng);
    if (dc.useTimeSmearing && sigma > 0)
      c.timeNs += std::normal_distribution<double>(0, sigma)(rng);
    q.highUntilNs = c.trueTimeNs;
    p.push_back(std::move(q));
  }
}
// Check whether at least one of the equally wide, ordered collision gates can
// acquire a pulse. Retain its identity once, then emit copies in the event loop.
inline bool anyCollisionGate(double t, double duration, const std::vector<double>& collisions, double centre, double width, double offset, bool overlap)
{
  if (collisions.empty())
    return false;
  if (width <= 0)
    return t >= collisions.front();
  const double shift = centre + offset - width / 2;
  auto it = overlap && duration > 0 ? std::lower_bound(collisions.begin(), collisions.end(), t + duration - shift) : std::upper_bound(collisions.begin(), collisions.end(), t - shift);
  if (it == collisions.begin())
    return false;
  return acquired(t, *std::prev(it), centre, width, offset, duration, overlap);
}
// Ideal delta pulses: no imposed channel dead time.
inline void sortPulses(std::vector<Pulse>& p)
{
  for (auto& q : p)
    q.highUntilNs = q.channel.trueTimeNs;
  std::stable_sort(p.begin(), p.end(), [](const auto& a, const auto& b) {
    return a.channel.timeNs < b.channel.timeNs;
  });
}
} // namespace o2::rich
#endif

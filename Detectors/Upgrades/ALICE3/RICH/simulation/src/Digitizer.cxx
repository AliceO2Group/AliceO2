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
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
namespace o2::rich
{
Digitizer::Digitizer(DigitizerConfig config) : mConfig(std::move(config)), mRng(mConfig.seed)
{
  if (!std::isfinite(mConfig.sptrNs) || !std::isfinite(mConfig.mipNs) || !std::isfinite(mConfig.minWavelengthNm) || mConfig.sptrNs < 0 || mConfig.mipNs < 0 || mConfig.minWavelengthNm < 0) {
    throw std::invalid_argument("Invalid digitizer resolution or wavelength cut");
  }
  if (mConfig.pdeFile.empty()) {
    mPDE = {
#include "DefaultPDE.inc"
    };
  } else {
    std::ifstream in(mConfig.pdeFile);
    if (!in) {
      throw std::runtime_error("Cannot open PDE table: " + mConfig.pdeFile);
    }
    std::string line;
    while (std::getline(in, line)) {
      auto first = line.find_first_not_of(" \t\r");
      if (first == std::string::npos || line[first] == '#') {
        continue;
      }
      std::istringstream row(line);
      double x, y;
      if (!(row >> x >> y)) {
        throw std::runtime_error("Invalid PDE row: " + line);
      }
      mPDE.emplace_back(x, y / 100.);
    }
  }
  std::sort(mPDE.begin(), mPDE.end());
  if (mPDE.size() < 2) {
    throw std::runtime_error("PDE needs at least two points");
  }
  for (size_t i = 0; i < mPDE.size(); ++i) {
    auto [x, y] = mPDE[i];
    if (!std::isfinite(x) || !std::isfinite(y) || x <= 0 || y < 0 || y > 1 || (i && x <= mPDE[i - 1].first)) {
      throw std::runtime_error("Invalid or repeated PDE point");
    }
  }
}
double Digitizer::pde(double wavelengthNm) const
{
  if (!std::isfinite(wavelengthNm) || wavelengthNm < mPDE.front().first || wavelengthNm > mPDE.back().first) {
    return 0.;
  }
  auto hi = std::lower_bound(mPDE.begin(), mPDE.end(), wavelengthNm, [](const auto& a, double x) {
    return a.first < x;
  });
  if (hi == mPDE.begin() || hi->first == wavelengthNm) {
    return hi->second;
  }
  auto lo = hi - 1;
  return lo->second + (hi->second - lo->second) * (wavelengthNm - lo->first) / (hi->first - lo->first);
}
DigitizationResult Digitizer::process(const std::vector<ResponseHit>& hits)
{
  DigitizationResult result;
  auto& s = result.stats;
  s.input = hits.size();
  std::vector<size_t> order(hits.size());
  std::iota(order.begin(), order.end(), 0);
  for (const auto& h : hits) {
    if (h.module < 0 || h.track < 0 || !std::isfinite(h.timeNs)) {
      throw std::runtime_error("Invalid mapped hit");
    }
  }
  // Earliest silicon entrance for a photon is the one detection opportunity.
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return hits[a].timeNs < hits[b].timeNs;
  });
  std::unordered_set<int> seenPhotons;
  std::map<std::tuple<int, int, int>, ChannelResponse> channels;
  std::uniform_real_distribution<double> uniform(0., 1.);
  for (auto i : order) {
    const auto& h = hits[i];
    if (h.optical) {
      ++s.optical;
      if (mConfig.rejectPhotonReentries && !seenPhotons.insert(h.track).second) {
        ++s.reentries;
        continue;
      }
    } else {
      ++s.nonOptical;
      if (mConfig.photonsOnly) {
        ++s.skippedNonOptical;
        continue;
      }
    }
    auto pixel = mSegmentation.locate(h.x, h.y);
    if (pixel.row < 0 || (mConfig.useDeadRegions && !pixel.active)) {
      ++s.dead;
      continue;
    }
    if (h.optical) {
      if (!std::isfinite(h.energyGeV) || h.energyGeV <= 0.) {
        ++s.invalidEnergy;
        continue;
      }
      double wavelength = 1239.841984 / (h.energyGeV * 1.e9);
      result.activeWavelengths.push_back(wavelength);
      if (wavelength < mConfig.minWavelengthNm) {
        ++s.wavelengthCut;
        continue;
      }
      if (mConfig.usePDE && uniform(mRng) >= pde(wavelength)) {
        ++s.pdeRejected;
        continue;
      }
      result.acceptedWavelengths.push_back(wavelength);
      ++s.acceptedOptical;
    }
    ++s.accepted;
    if (mConfig.separatePulses) {
      ChannelResponse c;
      c.module = h.module;
      c.row = pixel.row;
      c.column = pixel.column;
      c.trueTimeNs = h.timeNs;
      c.earliestOptical = h.optical;
      c.charge = 1;
      c.hitTracks.push_back(h.track);
      c.parentTracks.push_back(h.optical && h.parent >= 0 ? h.parent : h.track);
      result.channels.push_back(std::move(c));
      continue;
    }
    auto [it, inserted] = channels.try_emplace({h.module, pixel.row, pixel.column});
    auto& c = it->second;
    if (inserted) {
      c.module = h.module;
      c.row = pixel.row;
      c.column = pixel.column;
      c.trueTimeNs = h.timeNs;
      c.earliestOptical = h.optical;
    }
    ++c.charge;
    c.hitTracks.push_back(h.track);
    c.parentTracks.push_back(h.optical && h.parent >= 0 ? h.parent : h.track);
  }
  for (auto& [key, c] : channels) {
    result.channels.push_back(std::move(c));
  }
  for (auto& c : result.channels) {
    c.timeNs = c.trueTimeNs;
    double sigma = c.earliestOptical ? (mConfig.moduleSPTR.empty() ? mConfig.sptrNs : mConfig.moduleSPTR.at(c.module)) : mConfig.mipNs;
    if (mConfig.useTimeSmearing && sigma > 0.) {
      c.timeNs += std::normal_distribution<double>(0., sigma)(mRng);
    }
    auto unique = [](auto& v) {
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    unique(c.hitTracks);
    unique(c.parentTracks);
  }
  s.digits = result.channels.size();
  return result;
}
} // namespace o2::rich

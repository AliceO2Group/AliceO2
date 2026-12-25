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

// Rules that complement the track-pruning score: protection of tracks that fly towards chosen detector planes and a
// rejection threshold that depends on the particle type and momentum. Header-only, no ROOT/FairRoot dependency.
#ifndef ALICEO2_BASE_TRACKTRANSPORTRULES_H_
#define ALICEO2_BASE_TRACKTRANSPORTRULES_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace o2::data::detail
{

// Particle types of the threshold table: 0 gamma, 1 e+-, 2 mu+-, 3 mesons/baryons, 4 everything else.
constexpr int TrackTransportClasses = 5;

inline int trackTransportClass(int pdg)
{
  const auto a = std::abs(static_cast<int64_t>(pdg));
  return a == 22 ? 0 : a == 11                ? 1
                     : a == 13                ? 2
                     : (a > 100 && a < 10000) ? 3
                                              : 4;
}

// Tracks whose straight-line extrapolation reaches a plane z = z0 within R <= rmax are never rejected. The light of the
// FIT detectors is produced by the showers of such tracks; a rejected gamma flying towards them removes their signal.
// Text form: "z0:rmax;z0:rmax;..." (cm), e.g. "335:40;-84.5:40".
class ConeProtection
{
 public:
  ConeProtection() = default;
  explicit ConeProtection(const std::string& text)
  {
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ';')) {
      if (item.empty()) {
        continue;
      }
      const auto colon = item.find(':');
      if (colon == std::string::npos) {
        throw std::runtime_error("ProtectCones: expected z:rmax, got '" + item + "'");
      }
      double z = 0., r = 0.;
      try {
        z = std::stod(item.substr(0, colon));
        r = std::stod(item.substr(colon + 1));
      } catch (const std::exception&) {
        throw std::runtime_error("ProtectCones: cannot read numbers in '" + item + "'");
      }
      if (!std::isfinite(z) || !std::isfinite(r) || z == 0. || r <= 0.) {
        throw std::runtime_error("ProtectCones: need a plane z != 0 and rmax > 0, got '" + item + "'");
      }
      mPlanes.emplace_back(z, r);
    }
  }
  bool empty() const { return mPlanes.empty(); }
  size_t size() const { return mPlanes.size(); }
  bool protects(double vx, double vy, double vz, double px, double py, double pz) const
  {
    if (pz == 0.) {
      return false;
    }
    for (const auto& [z, rmax] : mPlanes) {
      if ((z - vz) * pz <= 0.) { // plane is behind the particle
        continue;
      }
      const double t = (z - vz) / pz;
      if (std::hypot(vx + px * t, vy + py * t) <= rmax) {
        return true;
      }
    }
    return false;
  }

 private:
  std::vector<std::pair<double, double>> mPlanes;
};

// Rejection threshold per particle type and momentum bin. File format (whitespace separated):
//   simnet-thresholds-v1 <classes = 5> <bins>
//   <bins + 1 momentum edges in GeV, ascending, the first one 0>
//   <classes * bins thresholds, class-major>
// A threshold of nextafter(1, 2) rejects nothing in that bin. Momentum is the one of the track at birth.
class ThresholdTable
{
 public:
  ThresholdTable() = default;
  explicit ThresholdTable(const std::string& path)
  {
    std::ifstream file(path);
    if (!file) {
      throw std::runtime_error("Cannot open threshold table " + path);
    }
    std::string magic;
    int classes = 0, bins = 0;
    file >> magic >> classes >> bins;
    if (!file || magic != "simnet-thresholds-v1" || classes != TrackTransportClasses || bins < 1 || bins > 1024) {
      throw std::runtime_error("Unsupported threshold table header in " + path);
    }
    mEdges.resize(bins + 1);
    for (auto& e : mEdges) {
      file >> e;
    }
    mValues.resize(static_cast<size_t>(classes) * bins);
    for (auto& v : mValues) {
      file >> v;
    }
    if (!file) {
      throw std::runtime_error("Truncated threshold table " + path);
    }
    const double maxValue = std::nextafter(1., std::numeric_limits<double>::infinity());
    if (mEdges.front() != 0. || !std::is_sorted(mEdges.begin(), mEdges.end()) ||
        std::adjacent_find(mEdges.begin(), mEdges.end()) != mEdges.end()) {
      throw std::runtime_error("Threshold table " + path + ": momentum edges must start at 0 and increase strictly");
    }
    for (const auto v : mValues) {
      if (!std::isfinite(v) || v < 0. || v > maxValue) {
        throw std::runtime_error("Threshold table " + path + ": thresholds must lie in [0, nextafter(1, 2)]");
      }
    }
  }
  bool empty() const { return mValues.empty(); }
  size_t bins() const { return mEdges.empty() ? 0 : mEdges.size() - 1; }
  double value(int cls, size_t bin) const { return mValues[static_cast<size_t>(cls) * bins() + bin]; }
  double lookup(int pdg, double px, double py, double pz, double fallback) const
  {
    const double p = std::sqrt(px * px + py * py + pz * pz);
    if (mValues.empty() || !std::isfinite(p)) {
      return fallback;
    }
    const auto upper = std::upper_bound(mEdges.begin(), mEdges.end(), p);
    const size_t bin = std::min<size_t>(upper == mEdges.begin() ? 0 : static_cast<size_t>(upper - mEdges.begin()) - 1, bins() - 1);
    return value(trackTransportClass(pdg), bin);
  }

 private:
  std::vector<double> mEdges;
  std::vector<double> mValues;
};

} // namespace o2::data::detail

#endif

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

#ifndef O2_RICH_CHERENKOV_RECONSTRUCTION_H
#define O2_RICH_CHERENKOV_RECONSTRUCTION_H
#include <array>
#include <vector>
#include <limits>
namespace o2::rich::reco
{
using Vec = std::array<double, 3>;
constexpr double invalidValue = std::numeric_limits<double>::quiet_NaN();
struct Plane {
  Vec origin, u, v, normal;
}; // orthonormal TGeo local X,Y,Z, outward normal
struct OpticalConfig {
  double aerogel = 1.03, gas = 1.0006, resin = 1.41;
};
struct Ray {
  bool valid = false;
  Vec exit{}, resinEntry{}, direction{};
  double opticalLength = invalidValue; // cm, phase-index approximation
};
Vec add(const Vec&, const Vec&);
Vec sub(const Vec&, const Vec&);
Vec scale(const Vec&, double);
double dot(const Vec&, const Vec&);
double norm(const Vec&);
Vec unit(const Vec&);
double angle(const Vec&, const Vec&);
// Stationary optical path through two arbitrary oriented planar interfaces.
Ray trace(const Vec& emission, const Vec& sensor, const Plane& aeroExit,
          const Plane& resinFront, const OpticalConfig&);
constexpr std::array<double, 5> masses{0.00051099895, 0.1056583755, 0.13957039, 0.493677, 0.938272088};
constexpr std::array<int, 5> species{11, 13, 211, 321, 2212};
double expectedAngle(double p, double mass, double n);
struct HoughConfig {
  double sigma = .005; // rad: association/weighting only, never additional smearing
  double widthSigma = 4.;
  double step = .001;
  double minEdge = .040;
  double maxEdge = .240; // exclusive, legacy lower-edge scan
};
// Fixed fallback; the executable can override it with a ring/tile TXT table.
inline double getSinglePhotonAngularResolution(const HoughConfig& c, int /*ring*/, double /*eta*/, double /*momentum*/) { return c.sigma; }
struct HoughResult {
  double theta = invalidValue, rms = invalidValue, lowerEdge = invalidValue;
  std::vector<int> votes;
  std::vector<unsigned> selected;
};
HoughResult hough(const std::vector<double>& angles, const HoughConfig&);
} // namespace o2::rich::reco
#endif

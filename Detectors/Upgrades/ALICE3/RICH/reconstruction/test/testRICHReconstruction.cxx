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

#include "RICHReconstruction/CherenkovReconstruction.h"
#include "RICHReconstruction/CandidateSelection.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
using namespace o2::rich::reco;
namespace
{
Vec refract(Vec in, Vec normal, double n1, double n2)
{
  auto tang = scale(sub(in, scale(normal, dot(in, normal))), n1 / n2);
  return add(tang, scale(normal, std::sqrt(1 - dot(tang, tang))));
}
Vec intersect(Vec e, Vec d, const Plane& p) { return add(e, scale(d, dot(sub(p.origin, e), p.normal) / dot(d, p.normal))); }
void checkRay(const Plane& a, const Plane& b, const Plane& s, Vec e, Vec d, const OpticalConfig& c)
{
  auto exit = intersect(e, d, a);
  auto gas = refract(d, a.normal, c.aerogel, c.gas);
  auto resin = intersect(exit, gas, b);
  auto r = refract(gas, b.normal, c.gas, c.resin);
  auto sensor = intersect(resin, r, s);
  auto result = trace(e, sensor, a, b, c);
  assert(result.valid);
  assert(norm(sub(result.direction, d)) < 1e-7);
  assert(norm(sub(result.exit, exit)) < 1e-6);
  assert(norm(sub(result.resinEntry, resin)) < 1e-6);
  assert(std::abs(result.opticalLength - (c.aerogel * norm(sub(exit, e)) + c.gas * norm(sub(resin, exit)) + c.resin * norm(sub(sensor, resin)))) < 1e-7);
}
} // namespace
int main()
{
  CoarseCuts loose, ml{100., 30., 3.};
  assert(loose.accepts({0, 0, 55}, 1., {0, 0, 100}, 0.));
  assert(!ml.accepts({0, 0, 55}, 1., {0, 0, 100}, 0.));
  assert(!loose.accepts({0, 0, 49}, 1., {0, 0, 100}, 0.));
  assert(loose.accepts({0, 0, -55}, 1., {0, 0, -100}, 0.));
  assert(!loose.accepts({0, 0, -49}, 1., {0, 0, -100}, 0.));
  assert(loose.accepts({0, 0, 300}, 1., {0, 0, 100}, 0.));
  assert(loose.accepts({100, 100, 0}, 3., {0, 0, 0}, 0.));
  assert(!loose.accepts({101, 0, 0}, 0., {0, 0, 0}, 0.));
  assert(!loose.accepts({0, 0, 0}, 3.01, {0, 0, 0}, 0.));
  assert(enclosingCuts({10., 10., 1.}, ml).accepts({90, 0, 75}, 2., {0, 0, 100}, 0.));
  assert(enclosingCuts({0., 0., 0.}, ml).accepts({1000, 0, -1000}, 100., {0, 0, 100}, 0.));
  double sigma = deltaTimeSigma(.1, .05);
  assert(std::abs(sigma - .11180339887498949) < 1e-14);
  assert(timingCompatible(.32, sigma, 3.) && !timingCompatible(.34, sigma, 3.));
  assert(timingCompatible(0., 0., 3.) && !timingCompatible(.001, 0., 3.) && timingCompatible(5., sigma, 0.));
  std::cout << "PASS: directional coarse cuts, ML envelope, combined timing sigma and zero-width/off gates.\n";
  OpticalConfig c;
  Plane a{{0, 0, 1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, b{{0, 0, 25}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, s = b;
  s.origin[2] += .015;
  checkRay(a, b, s, {0, 0, 0}, {0, 0, 1}, c);
  checkRay(a, b, s, {1, -2, 0}, unit({.24, .12, 1}), c);
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> uniform(-1, 1);
  int count = 0;
  for (double tilt : {-.7, -.35, 0., .35, .7}) {
    b = {{0, 0, 25}, {std::cos(tilt), 0, -std::sin(tilt)}, {0, 1, 0}, {std::sin(tilt), 0, std::cos(tilt)}};
    s = b;
    s.origin = add(s.origin, scale(s.normal, .015));
    for (int i = 0; i < 200; ++i) {
      Vec e{3 * uniform(rng), 3 * uniform(rng), .8 * uniform(rng)}, d = unit({.5 * uniform(rng), .5 * uniform(rng), 1});
      checkRay(a, b, s, e, d, c);
      ++count;
    }
  }
  assert(!trace({0, 0, 0}, {0, 0, -1}, a, b, c).valid);
  HoughConfig h;
  auto empty = hough({}, h);
  assert(empty.selected.empty() && std::isnan(empty.theta) && empty.votes.size() == 200);
  auto v = hough({.240, .241, .242, .243, .090, .15}, h);
  assert(v.selected.size() == 4 && std::abs(v.theta - .2415) < 1e-12 && std::abs(v.rms - std::sqrt(1.25) * .001) < 1e-12);
  // Compare with legacy HTM on randomized angle sets (first maximum, strict boundaries).
  std::uniform_real_distribution<double> angles(.001, .28);
  for (int t = 0; t < 500; ++t) {
    std::vector<double> x;
    for (int i = 0; i < 40; ++i)
      x.push_back(angles(rng));
    auto y = hough(x, h);
    int best = 0, bin = -1;
    for (int k = 40; k < 240; ++k) {
      int n = 0;
      for (double a : x)
        if (a > .001 * k && a < .001 * k + 4 * h.sigma)
          ++n;
      if (n > best) {
        best = n;
        bin = k;
      }
    }
    assert(y.selected.size() == size_t(best));
    if (best)
      assert(std::abs(y.lowerEdge - .001 * bin) < 1e-12);
  }
  assert(std::isnan(expectedAngle(.01, masses[4], 1.03)));
  assert(std::abs(expectedAngle(1e6, masses[0], 1.03) - std::acos(1 / 1.03)) < 1e-12);
  std::cout << "PASS: normal and oblique parallel rays, " << count << " tilted/parallel random forward/inverse rays, invalid ray, empty Hough, peak/RMS, 500 legacy Hough comparisons, thresholds.\n";
}

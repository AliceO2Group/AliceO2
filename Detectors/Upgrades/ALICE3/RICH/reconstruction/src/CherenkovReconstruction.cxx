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
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace o2::rich::reco
{
Vec add(const Vec& a, const Vec& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec sub(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec scale(const Vec& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(const Vec& a) { return std::sqrt(dot(a, a)); }
Vec unit(const Vec& a)
{
  double n = norm(a);
  return n > 0 ? scale(a, 1 / n) : Vec{invalidValue, invalidValue, invalidValue};
}
double angle(const Vec& a, const Vec& b) { return std::acos(std::clamp(dot(unit(a), unit(b)), -1., 1.)); }
namespace
{
using V4 = std::array<double, 4>;
using M4 = std::array<V4, 4>;
Vec point(const Plane& p, double x, double y) { return add(p.origin, add(scale(p.u, x), scale(p.v, y))); }
bool solve(M4 a, V4 b, V4& x)
{
  for (int i = 0; i < 4; ++i) {
    int j = i;
    for (int k = i + 1; k < 4; ++k) {
      if (std::abs(a[k][i]) > std::abs(a[j][i])) {
        j = k;
      }
    }
    if (std::abs(a[j][i]) < 1e-14) {
      return false;
    }
    std::swap(a[i], a[j]);
    std::swap(b[i], b[j]);
    for (int k = i + 1; k < 4; ++k) {
      double f = a[k][i] / a[i][i];
      for (int l = i; l < 4; ++l) {
        a[k][l] -= f * a[i][l];
      }
      b[k] -= f * b[i];
    }
  }
  for (int i = 3; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < 4; ++j) {
      s -= a[i][j] * x[j];
    }
    x[i] = s / a[i][i];
  }
  return true;
}
} // namespace
Ray trace(const Vec& e, const Vec& s, const Plane& a, const Plane& b, const OpticalConfig& c)
{
  Ray r;
  // The model considers direct, outward rays through the broad aerogel face,
  // followed by the gas and resin/active-Si stack. No reflected or side-exit paths.
  Vec line = sub(s, e);
  if (!std::isfinite(norm(line)) || dot(sub(a.origin, e), a.normal) <= 0 || dot(sub(s, b.origin), b.normal) <= 0) {
    return r;
  }
  V4 x{};
  int k = 0;
  for (const auto* p : {&a, &b}) {
    double den = dot(line, p->normal);
    if (den <= 1e-10) {
      return r;
    }
    double f = dot(sub(p->origin, e), p->normal) / den;
    if (f <= 0 || f >= 1) {
      return r;
    }
    auto v = sub(add(e, scale(line, f)), p->origin);
    x[k++] = dot(v, p->u);
    x[k++] = dot(v, p->v);
  }
  const std::array<double, 3> n{c.aerogel, c.gas, c.resin};
  const Vec zero{};
  const std::array<std::array<Vec, 4>, 3> jac{{{{a.u, a.v, zero, zero}}, {{scale(a.u, -1), scale(a.v, -1), b.u, b.v}}, {{zero, zero, scale(b.u, -1), scale(b.v, -1)}}}};
  auto eval = [&](const V4& q, V4* g, M4* h) {
    Vec A = point(a, q[0], q[1]), B = point(b, q[2], q[3]);
    std::array<Vec, 3> d{sub(A, e), sub(B, A), sub(s, B)};
    double cost = 0.;
    if (g) {
      *g = {};
    }
    if (h) {
      *h = {};
    }
    for (int j = 0; j < 3; ++j) {
      double l = norm(d[j]);
      if (!(l > 1e-12)) {
        return std::numeric_limits<double>::infinity();
      }
      auto u = scale(d[j], 1 / l);
      cost += n[j] * l;
      if (g) {
        for (int i = 0; i < 4; ++i) {
          (*g)[i] += n[j] * dot(u, jac[j][i]);
        }
      }
      if (h) {
        for (int i = 0; i < 4; ++i) {
          for (int m = 0; m < 4; ++m) {
            (*h)[i][m] += n[j] / l * (dot(jac[j][i], jac[j][m]) - dot(u, jac[j][i]) * dot(u, jac[j][m]));
          }
        }
      }
    }
    return cost;
  };
  bool converged = false;
  for (int it = 0; it < 60; ++it) {
    V4 g{}, dx{};
    M4 h{};
    double f = eval(x, &g, &h);
    double err = 0.;
    for (double v : g) {
      err = std::max(err, std::abs(v));
    }
    if (err < 1e-10) {
      converged = true;
      break;
    }
    if (!std::isfinite(f) || !solve(h, g, dx)) {
      return r;
    }
    bool accepted = false;
    for (double step = 1; step > 1e-8; step *= .5) {
      V4 y = x;
      for (int i = 0; i < 4; ++i) {
        y[i] -= step * dx[i];
      }
      if (eval(y, nullptr, nullptr) <= f + 1e-13) {
        x = y;
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      return r;
    }
  }
  if (!converged) {
    V4 g{};
    eval(x, &g, nullptr);
    converged = std::all_of(g.begin(), g.end(), [](double q) {
      return std::abs(q) < 1e-8;
    });
  }
  if (!converged) {
    return r;
  }
  r.exit = point(a, x[0], x[1]);
  r.resinEntry = point(b, x[2], x[3]);
  r.direction = unit(sub(r.exit, e));
  Vec gas = unit(sub(r.resinEntry, r.exit)), res = unit(sub(s, r.resinEntry));
  if (!(dot(r.direction, a.normal) > 0 && dot(gas, a.normal) > 0 && dot(gas, b.normal) > 0 && dot(res, b.normal) > 0)) {
    return r;
  }
  r.opticalLength = eval(x, nullptr, nullptr);
  r.valid = std::isfinite(r.opticalLength);
  return r;
}
double expectedAngle(double p, double mass, double n)
{
  if (!(p > 0 && mass >= 0 && n > 0)) {
    return invalidValue;
  }
  double cosTheta = std::hypot(p, mass) / (n * p);
  return cosTheta < 1 ? std::acos(std::clamp(cosTheta, -1., 1.)) : invalidValue;
}
HoughResult hough(const std::vector<double>& angles, const HoughConfig& c)
{
  HoughResult r;
  if (!(std::isfinite(c.sigma) && std::isfinite(c.widthSigma) && std::isfinite(c.step) && std::isfinite(c.minEdge) && std::isfinite(c.maxEdge) && c.sigma > 0 && c.widthSigma > 0 && c.step > 0 && c.minEdge >= 0 && c.maxEdge > c.minEdge && (c.maxEdge - c.minEdge) / c.step <= 100000)) {
    throw std::invalid_argument("Invalid Hough configuration");
  }
  const double width = c.sigma * c.widthSigma;
  // Legacy HTM: count candidates in a sliding 4-sigma window; first max wins.
  int best = 0;
  double edge = invalidValue;
  for (int i = 0;; ++i) {
    double lo = c.minEdge + i * c.step;
    if (lo >= c.maxEdge - 1e-12) {
      break;
    }
    int votes = 0;
    for (double a : angles) {
      if (a >= .00001 && a > lo && a < lo + width) {
        ++votes;
      }
    }
    r.votes.push_back(votes);
    if (votes > best) {
      best = votes;
      edge = lo;
    }
  }
  if (!best) {
    return r;
  }
  r.lowerEdge = edge;
  double sum = 0.;
  for (unsigned i = 0; i < angles.size(); ++i) {
    if (angles[i] >= .00001 && angles[i] > edge && angles[i] < edge + width) {
      r.selected.push_back(i);
      sum += angles[i];
    }
  }
  r.theta = sum / r.selected.size();
  double ss = 0.;
  for (auto i : r.selected) {
    ss += (angles[i] - r.theta) * (angles[i] - r.theta);
  }
  r.rms = std::sqrt(ss / r.selected.size());
  return r;
}
} // namespace o2::rich::reco

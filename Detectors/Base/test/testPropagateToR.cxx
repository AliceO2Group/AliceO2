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

/// \file testPropagateToR.cxx
/// \brief Checks Propagator::propagateToR against the analytic helix (uniform field of both polarities, no material):
///        the final step with the field, the choice between the two crossings of the track circle with the target
///        cylinder (steep tracks, steps outward and inward, starts at the vertex and at a DCA, two crossings in the same
///        direction, the tie tolerance), nearly straight tracks and unreachable radii.

#define BOOST_TEST_MODULE Test PropagateToR
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

#include "DetectorsBase/Propagator.h"
#include "ReconstructionDataFormats/Track.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

namespace
{
using Prop = o2::base::Propagator;
using TP = o2::track::TrackPar;
constexpr double kB2C = -0.299792458e-3; // curvature [1/cm] = q/pT [c/GeV] * Bz [kG] * kB2C
constexpr double kPi = 3.14159265358979323846;
constexpr int Polarities[2] = {1, -1};
constexpr int Charges[2] = {1, -1};

struct HelixPoint {
  double x, y, z, phiMom;
};

// analytic helix from (x0, y0, z0) with momentum azimuth phi0 and signed curvature c, after transverse path s
HelixPoint helixAtS(double x0, double y0, double z0, double phi0, double tgl, double c, double s)
{
  const double phi = phi0 + c * s;
  return {x0 + (std::sin(phi) - std::sin(phi0)) / c, y0 + (std::cos(phi0) - std::cos(phi)) / c, z0 + tgl * s, phi};
}

// first crossing of radius r along the helix, ahead (dir = +1) or behind (dir = -1) of the start, within half a turn
// (the radius changes monotonically for at most half a turn); false if the circle does not reach r in that direction
bool helixCrossing(double x0, double y0, double z0, double phi0, double tgl, double c, double r, int dir, HelixPoint& out)
{
  auto f = [&](double s) {
    const HelixPoint h = helixAtS(x0, y0, z0, phi0, tgl, c, s);
    return h.x * h.x + h.y * h.y - r * r;
  };
  const double sMax = std::min(kPi / std::abs(c) + 1., 5000.), step = 0.05;
  double s0 = 0., f0 = f(0.);
  for (double a = step; a <= sMax; a += step) {
    const double s1 = dir * a, f1 = f(s1);
    if ((f0 < 0.) != (f1 < 0.)) {
      double lo = s0, hi = s1;
      for (int it = 0; it < 60; it++) {
        const double m = 0.5 * (lo + hi);
        if ((f(lo) < 0.) != (f(m) < 0.)) {
          hi = m;
        } else {
          lo = m;
        }
      }
      out = helixAtS(x0, y0, z0, phi0, tgl, c, 0.5 * (lo + hi));
      return true;
    }
    s0 = s1;
    f0 = f1;
  }
  return false;
}

double setField(int polarity)
{
  Prop::initFieldFromGRP(polarity * 30000.f, polarity * 6000.f, true); // uniform field, about +-5 kG
  return Prop::Instance()->getNominalBz();
}

struct Start {
  double x, y, phi, pt, tgl;
  int q;
};

// start at the point of closest approach to the beam axis at distance perp, then moved by along along the momentum
Start startNearDCA(double perp, double along, double phi, double pt, double tgl, int q)
{
  return {-perp * std::sin(phi) + along * std::cos(phi), perp * std::cos(phi) + along * std::sin(phi), phi, pt, tgl, q};
}

TP makeTrack(const Start& st)
{
  std::array<float, 3> xyz{float(st.x), float(st.y), 0.f};
  std::array<float, 3> pxyz{float(st.pt * std::cos(st.phi)), float(st.pt * std::sin(st.phi)), float(st.pt * st.tgl)};
  return TP(xyz, pxyz, st.q, true);
}

// the reference uses exactly the float start values of the track
void referenceStart(const Start& st, double bz, double& x0, double& y0, double& phi0, double& c)
{
  const float px = float(st.pt * std::cos(st.phi)), py = float(st.pt * std::sin(st.phi));
  x0 = float(st.x);
  y0 = float(st.y);
  phi0 = std::atan2(py, px);
  c = st.q / std::hypot(double(px), double(py)) * bz * kB2C;
}

struct Deviation {
  double dXY, dZ, dPhiMom;
};

Deviation deviation(const TP& trk, const HelixPoint& ref)
{
  const auto g = trk.getXYZGlo();
  std::array<float, 3> p{};
  trk.getPxPyPzGlo(p);
  const double dPhi = std::atan2(p[1], p[0]) - ref.phiMom;
  return {std::hypot(g.X() - ref.x, g.Y() - ref.y), g.Z() - ref.z, std::abs(std::atan2(std::sin(dPhi), std::cos(dPhi)))};
}

bool propagate(TP& trk, double r, bool bzOnly = false)
{
  return Prop::Instance()->propagateToR(trk, float(r), bzOnly, Prop::MAX_SIN_PHI, Prop::MAX_STEP, Prop::MatCorrType::USEMatCorrNONE);
}

// collects failures of one test case and reports the count and the first one
struct Tally {
  int n = 0, nFail = 0;
  std::string first;
  __attribute__((format(printf, 3, 4))) void add(bool pass, const char* fmt, ...)
  {
    n++;
    if (!pass && nFail++ == 0) {
      char buf[300];
      va_list args;
      va_start(args, fmt);
      vsnprintf(buf, sizeof(buf), fmt, args);
      va_end(args);
      first = buf;
    }
  }
  // required = false: a known limitation, reported as a warning (BOOST_WARN) and not required
  void report(const char* name, bool required = true) const
  {
    BOOST_TEST_MESSAGE(name << ": " << n << " checks, " << nFail << " failed" << (nFail ? "; first: " + first : std::string()));
    if (required) {
      BOOST_CHECK_MESSAGE(nFail == 0, name << ": " << nFail << " of " << n << " checks failed; first: " << first);
    } else {
      BOOST_WARN_MESSAGE(nFail == 0, name << ": " << nFail << " of " << n << " checks failed; first: " << first);
    }
  }
};
} // namespace

// The final step of propagateToR (from about 0.5 cm short of r to r) must be done in the field.
// Before the fix it was done in 0 kG (bzOnly = false) or 1 kG (bzOnly = true).
BOOST_AUTO_TEST_CASE(PropagateToR_FinalStepInField)
{
  Tally t;
  for (int pol : Polarities) {
    const double bz = setField(pol);
    for (int q : Charges) {
      for (double tgl : {0.0, 0.9588}) {
        for (bool bzOnly : {false, true}) {
          for (int nCalls : {1, 12, 120}) {
            const Start st{0., 0., 1.0, 0.2154, tgl, q};
            TP trk = makeTrack(st);
            std::vector<double> radii;
            if (nCalls == 1) {
              radii.push_back(198.4);
            } else {
              for (int k = 0; k <= nCalls; k++) {
                radii.push_back(85. + (198.4 - 85.) * k / nCalls);
              }
            }
            bool ok = true;
            for (double r : radii) {
              ok = ok && propagate(trk, r, bzOnly);
            }
            double x0, y0, phi0, c;
            referenceStart(st, bz, x0, y0, phi0, c);
            HelixPoint ref{};
            const bool reach = helixCrossing(x0, y0, 0., phi0, tgl, c, 198.4, 1, ref);
            const Deviation d = ok && reach ? deviation(trk, ref) : Deviation{1e9, 1e9, 1e9};
            t.add(d.dXY < 0.02 && std::abs(d.dZ) < 0.05 && d.dPhiMom < 1e-4,
                  "Bz %+.0f q %+d tgl %.2f bzOnly %d calls %d: dXY %.3g cm dZ %.3g cm dPhiMom %.3g mrad",
                  pol * 5., q, tgl, int(bzOnly), nCalls, d.dXY, d.dZ, d.dPhiMom * 1e3);
          }
        }
      }
    }
  }
  t.report("final step in the field");
}

// Steep tracks (q/pT = +-5): from the vertex to 150 cm, then 1 cm steps outward to 238 cm (the radial angle crosses
// 45 degrees at about 189 cm) and back inward to 150 cm. Each step must stay on the outgoing branch.
BOOST_AUTO_TEST_CASE(PropagateToR_SteepTracksOutwardAndInward)
{
  Tally t;
  for (int pol : Polarities) {
    const double bz = setField(pol);
    for (int q : Charges) {
      for (double tgl : {0.0, 0.5}) {
        const Start st{0., 0., 0.3, 0.2, tgl, q};
        TP trk = makeTrack(st);
        double x0, y0, phi0, c;
        referenceStart(st, bz, x0, y0, phi0, c);
        bool ok = propagate(trk, 150.);
        std::vector<double> radii;
        for (int k = 1; k <= 88; k++) {
          radii.push_back(150. + k);
        }
        for (int k = 1; k <= 88; k++) {
          radii.push_back(238. - k);
        }
        for (double r : radii) {
          ok = ok && propagate(trk, r);
          HelixPoint ref{};
          const bool reach = helixCrossing(x0, y0, 0., phi0, tgl, c, r, 1, ref);
          const Deviation d = ok && reach ? deviation(trk, ref) : Deviation{1e9, 1e9, 1e9};
          t.add(d.dXY < 0.1 && std::abs(d.dZ) < 0.1 && d.dPhiMom < 1e-3, "Bz %+.0f q %+d tgl %.1f r %.0f: dXY %.3g cm dPhiMom %.3g mrad",
                pol * 5., q, tgl, r, d.dXY, d.dPhiMom * 1e3);
        }
      }
    }
  }
  t.report("steep tracks, steps outward and inward");
}

// Starts at the vertex and at (or near) a DCA: the two crossings lie one ahead and one behind, about equally far.
// The crossing ahead must be taken.
BOOST_AUTO_TEST_CASE(PropagateToR_StartAtVertexAndDCA)
{
  Tally t;
  for (int pol : Polarities) {
    const double bz = setField(pol);
    for (int q : Charges) {
      for (double perp : {0.0, 0.01, -0.01, 0.1, 2.0}) {
        for (double along : {0.0, 0.05, -0.05}) {
          for (double pt : {0.2154, 1.0, 10.0}) {
            for (double phi : {0.3, 2.5, -1.2}) {
              for (double tgl : {0.0, 0.5}) {
                for (double r : {5.0, 85.0, 198.4}) {
                  const Start st = startNearDCA(perp, along, phi, pt, tgl, q);
                  double x0, y0, phi0, c;
                  referenceStart(st, bz, x0, y0, phi0, c);
                  HelixPoint ref{};
                  if (std::hypot(x0, y0) >= r - 0.5 || !helixCrossing(x0, y0, 0., phi0, tgl, c, r, 1, ref)) {
                    continue;
                  }
                  TP trk = makeTrack(st);
                  const bool ok = propagate(trk, r);
                  const Deviation d = ok ? deviation(trk, ref) : Deviation{1e9, 1e9, 1e9};
                  t.add(d.dXY < 0.1 && std::abs(d.dZ) < 0.1 && d.dPhiMom < 1e-3,
                        "Bz %+.0f q %+d perp %g along %g pT %g phi %g tgl %g r %g: dXY %.3g cm", pol * 5., q, perp, along, pt, phi, tgl, r, d.dXY);
                }
              }
            }
          }
        }
      }
    }
  }
  t.report("start at the vertex and near a DCA");
}

// Both crossings in the same direction and less than 1 cm of path apart: the nearer one must be taken.
// The start is 0.3 cm before its DCA (radius 2 cm), moving inward; the target r = 2.01 cm lies between the smallest
// radius and the start radius, so the intermediate circle (radius 2.016 cm) is crossed 0.045 cm ahead and again 0.555 cm
// ahead, after the DCA. pT <= 1 GeV/c: for larger circles the float crossing points of o2::track::CrossInfo are not
// precise enough to separate two crossings 0.5 cm apart (0.29 cm error at 2 GeV/c), whatever crossing is chosen.
BOOST_AUTO_TEST_CASE(PropagateToR_SameDirectionCrossings)
{
  Tally t;
  for (int pol : Polarities) {
    const double bz = setField(pol);
    for (int q : Charges) {
      for (double pt : {0.2154, 0.5, 1.0}) {
        for (double phi : {0.3, 2.5, -1.2}) {
          for (double tgl : {0.0, 0.5}) {
            const Start st = startNearDCA(2.0, -0.3, phi, pt, tgl, q);
            double x0, y0, phi0, c;
            referenceStart(st, bz, x0, y0, phi0, c);
            HelixPoint ref{};
            const double r = 2.01;
            const bool reach = helixCrossing(x0, y0, 0., phi0, tgl, c, r, 1, ref);
            TP trk = makeTrack(st);
            const bool ok = propagate(trk, r);
            const Deviation d = ok && reach ? deviation(trk, ref) : Deviation{1e9, 1e9, 1e9};
            t.add(d.dXY < 0.05 && std::abs(d.dZ) < 0.05 && d.dPhiMom < 1e-3, "Bz %+.0f q %+d pT %g phi %g tgl %g: dXY %.3g cm",
                  pol * 5., q, pt, phi, tgl, d.dXY);
          }
        }
      }
    }
  }
  t.report("two crossings in the same direction");
}

// Tie tolerance (1 cm of path): a start a cm before its DCA (radius 0.5 cm), moving inward, has its crossing of
// r = 85 cm behind it 2a cm nearer than the one ahead. a = 0.45 cm (0.9 cm apart): ambiguous direction, the one ahead
// is taken; a = 0.55 cm (1.1 cm apart): the nearer one, behind, is taken.
BOOST_AUTO_TEST_CASE(PropagateToR_TieToleranceBoundary)
{
  Tally t;
  for (int pol : Polarities) {
    const double bz = setField(pol);
    for (int q : Charges) {
      for (double a : {0.45, 0.55}) {
        for (double pt : {1.0, 10.0}) {
          for (double phi : {0.3, 2.5, -1.2}) {
            for (double tgl : {0.0, 0.5}) {
              const Start st = startNearDCA(0.5, -a, phi, pt, tgl, q);
              double x0, y0, phi0, c;
              referenceStart(st, bz, x0, y0, phi0, c);
              HelixPoint ref{};
              const int expectDir = a < 0.5 ? 1 : -1;
              const bool reach = helixCrossing(x0, y0, 0., phi0, tgl, c, 85., expectDir, ref);
              TP trk = makeTrack(st);
              const bool ok = propagate(trk, 85.);
              const Deviation d = ok && reach ? deviation(trk, ref) : Deviation{1e9, 1e9, 1e9};
              t.add(d.dXY < 0.1 && std::abs(d.dZ) < 0.1 && d.dPhiMom < 1e-3,
                    "Bz %+.0f q %+d a %g expected direction %+d pT %g phi %g tgl %g: dXY %.3g cm", pol * 5., q, a, expectDir, pt, phi, tgl, d.dXY);
            }
          }
        }
      }
    }
  }
  t.report("tie tolerance boundary");
}

// Nearly straight tracks still treated as helices (|q/pT| >= 3e-3 at 5 kG): from the vertex to 85 cm, then 1 cm
// steps to 245 cm. A wrong crossing would be more than 100 cm off.
// Tracks with |curvature| < 3.1e-6 /cm (|q/pT| < 2.1e-3 at 5 kG) are treated as straight lines by
// TrackParametrization::getCircleParamsLoc, for which propagateToR finds no crossing and returns false; that
// limitation predates this test and is only reported here (BOOST_WARN), not required.
// Just above it (|q/pT| = 3e-3 here, about 2.1e-3 to 4e-3 at 5 kG) the two circles are intersected in float
// (CrossInfo), and a step can end on the other crossing; that also predates this test and is only reported.
BOOST_AUTO_TEST_CASE(PropagateToR_NearlyStraightTracks)
{
  Tally t, tKnown;
  int nStraightFalse = 0, nStraight = 0;
  for (int pol : Polarities) {
    const double bz = setField(pol);
    for (int q : Charges) {
      for (double aqpt : {1e-2, 5e-3, 3e-3, 1e-3}) {
        for (double phi : {0.3, 2.5}) {
          for (double tgl : {0.0, 0.5}) {
            const Start st{0., 0., phi, 1. / aqpt, tgl, q};
            double x0, y0, phi0, c;
            referenceStart(st, bz, x0, y0, phi0, c);
            TP trk = makeTrack(st);
            bool ok = true;
            for (int k = 0; k <= 160; k++) {
              const double r = 85. + k;
              ok = ok && propagate(trk, r);
              if (aqpt < 2.1e-3) {
                continue;
              }
              HelixPoint ref{};
              const bool reach = helixCrossing(x0, y0, 0., phi0, tgl, c, r, 1, ref);
              const Deviation d = ok && reach ? deviation(trk, ref) : Deviation{1e9, 1e9, 1e9};
              Tally& tally = aqpt < 4e-3 ? tKnown : t;
              tally.add(d.dXY < 0.1 && std::abs(d.dZ) < 0.1 && d.dPhiMom < 1e-3, "Bz %+.0f q %+d |q/pT| %g phi %g tgl %g r %g: dXY %.3g cm",
                        pol * 5., q, aqpt, phi, tgl, r, d.dXY);
            }
            if (aqpt < 2.1e-3) {
              nStraight++;
              nStraightFalse += !ok;
            }
          }
        }
      }
    }
  }
  t.report("nearly straight tracks");
  tKnown.report("nearly straight tracks, |q/pT| = 3e-3 (known limitation, not required here)", false);
  BOOST_TEST_MESSAGE("straight-line tracks (|q/pT| = 1e-3): " << nStraightFalse << " of " << nStraight
                                                              << " returned false (known limitation, not required here)");
  BOOST_WARN_MESSAGE(nStraightFalse == 0, "straight-line tracks: propagateToR returned false for " << nStraightFalse << " of " << nStraight);
}

// Radii the track circle never reaches must give false: above the largest radius of a low-pT track from the vertex,
// and below the smallest radius of a track at a DCA of 2 cm.
BOOST_AUTO_TEST_CASE(PropagateToR_UnreachableRadius)
{
  Tally t;
  for (int pol : Polarities) {
    setField(pol);
    for (int q : Charges) {
      for (double phi : {0.3, 2.5, -1.2}) {
        TP low = makeTrack(Start{0., 0., phi, 0.05, 0.2, q}); // largest radius about 67 cm
        t.add(!propagate(low, 85.), "Bz %+.0f q %+d phi %g: pT 0.05 GeV/c reached r = 85 cm", pol * 5., q, phi);
        TP dca = makeTrack(startNearDCA(2.0, 0., phi, 1.0, 0.2, q)); // smallest radius 2 cm
        t.add(!propagate(dca, 1.), "Bz %+.0f q %+d phi %g: a DCA of 2 cm reached r = 1 cm", pol * 5., q, phi);
      }
    }
  }
  t.report("unreachable radii");
}

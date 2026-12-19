// Copyright 2026-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// @file testTrackGeometry.C
/// @brief ROOT test macro of TrackGeometry.h (formerly testBoundaryCross.C). It tests the header next to it: in dEdxAI
/// `o2reco/cpp/TrackGeometry.h` (macro in `o2reco/cpp/test/`), in the O2 source tree
/// `Common/TrackTools/include/TrackTools/TrackGeometry.h` (macro in `Common/TrackTools/test/`), else the installed
/// `TrackTools/TrackGeometry.h`.
///
/// Run all self-tests; the process exits with status 1 if any check fails (as run by run_tests.sh):
/// @code
/// root -l -b -q testTrackGeometry.C
/// @endcode
/// Interactively (after gSystem->Load("libO2TPCBase"); gSystem->Load("libO2DetectorsBase");):
/// @code
/// .L testTrackGeometry.C+O
/// testTrackGeometry(false);                         // all self-tests below, returns the number of failed checks
/// testBoundaryCrossExample();                       // one track, printed
/// testBoundaryCrossFile("in.txt", "out.txt");       // tracks of a file -> results, for the oracle comparison
/// testBoundaryCrossSpeed(200000);                   // time per track: boundaryCross, H and L
/// testBoundaryCrossShortFunctions(20000);           // short crossing functions and Batch against the crossing list
/// testTpcRowsBelowRadius();                         // rows below a radius against a direct count
/// testTpcCrossingsPrimaryBatch(20000);              // the combined batch against the short functions and the list
/// testTpcCrossingsLocal(20000);                     // full track states against the primary track
/// testRowMaskGetters(20000);                       // compressed row masks: layout, test vectors, random masks
/// @endcode
/// The input and output formats are those of tests/o2reco/test_boundary_cross_oracle.py (its "input" and "check"
/// commands). Each output file starts with two "#" lines that name the columns of the T (track) and S (stretch) lines.

#ifdef __CLING__
R__LOAD_LIBRARY(libO2TPCBase)
R__LOAD_LIBRARY(libO2DetectorsBase)
#endif

#if __has_include("../TrackGeometry.h") // dEdxAI: o2reco/cpp/test/
#include "../TrackGeometry.h"
#elif __has_include("../include/TrackTools/TrackGeometry.h") // O2 source tree: Common/TrackTools/test/
#include "../include/TrackTools/TrackGeometry.h"
#else
#include "TrackTools/TrackGeometry.h" // installed O2
#endif

#if defined(__CLING__) || defined(__ACLIC__)
#include "TSystem.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

/// Run boundaryCross on the tracks of a text file. One track per line:
///   label x y z px py pz qpt bz k0 k1 k2 y00 y01 y02 rmin rmax margin zmax maxsnp nmax planes
/// (global position [cm], momentum direction, signed q/pT, Bz [kG], then the BoundaryCrossConfig).
/// Returns the number of tracks processed.
int testBoundaryCrossFile(const char* inFile, const char* outFile)
{
  namespace tpc = o2::tpc::recohelpers;
  FILE* fin = std::fopen(inFile, "r");
  FILE* fout = std::fopen(outFile, "w");
  if (!fin || !fout) {
    std::printf("OUTPUT testBoundaryCrossFile: cannot open %s or %s\n", inFile, outFile);
    if (fin) {
      std::fclose(fin);
    }
    if (fout) {
      std::fclose(fout);
    }
    return -1;
  }
  std::fprintf(fout,
               "# T label n ok x0 y0 z0 ux uy tgl curv status nTotal nStored overflow nRowsLostExact "
               "nRowsLostParabolic nRowsLostLinear\n");
  std::fprintf(fout,
               "# S label n i boundary nCrossings direction side status rEntryCm rExitCm rCrossCm zCrossCm "
               "rNearestCm zNearestCm tanAlpha dMinCm kDeadCm dRExactCm dRParabolicCm dRLinearCm nRowsExact "
               "nRowsParabolic nRowsLinear\n");
  std::fprintf(fout, "# X label n status nCrossings\n");
  std::fprintf(fout, "# C label n i boundary direction rCm zCm alphaRad tanAlpha rPassInCm rPassOutCm\n");
  char label[64];
  double v[21];
  int n = 0;
  while (std::fscanf(fin, "%63s", label) == 1) {
    int got = 0;
    for (int i = 0; i < 21; ++i) {
      got += std::fscanf(fin, "%lf", &v[i]) == 1;
    }
    if (got != 21) {
      break;
    }
    tpc::BoundaryCrossConfig c;
    c.kDeadCm = {float(v[8]), float(v[9]), float(v[10])};
    c.y0Cm = {float(v[11]), float(v[12]), float(v[13])};
    c.rMinCm = float(v[14]);
    c.rMaxCm = float(v[15]);
    c.marginCm = float(v[16]);
    c.zMaxCm = float(v[17]);
    c.maxSnp = float(v[18]);
    c.nMax = int(v[19]);
    c.rowsAsPlanes = v[20] != 0.;
    const float qpt = float(v[6]), bz = float(v[7]);
    const double pn = std::sqrt(v[3] * v[3] + v[4] * v[4]);
    const float pt = 1.f / std::abs(qpt);
    o2::track::TrackPar::dim3_t xyz{{float(v[0]), float(v[1]), float(v[2])}};
    o2::track::TrackPar::dim3_t pxyz{{float(pt * v[3] / pn), float(pt * v[4] / pn), float(pt * v[5] / pn)}};
    o2::track::TrackPar tr(xyz, pxyz, qpt >= 0.f ? 1 : -1, false);
    // one extraction of the global state: printed for the oracle and used by boundaryCross (two extractions can
    // differ in the last float bit on ARM, and grazing tracks are sensitive to it)
    const auto st = tpc::boundaryCrossState(tr, bz);
    const auto r = tpc::boundaryCross(st, c);
    std::fprintf(fout, "T %s %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %d %d %d %d %d %d %d\n", label, n,
                 st.valid ? 1 : 0, st.x, st.y, st.z, st.ux, st.uy, st.tgl, st.curv, r.status, r.nTotal, r.nStored,
                 int(r.overflow), r.nRowsLostExact, r.nRowsLostParabolic, r.nRowsLostLinear);
    for (int i = 0; i < r.nStored; ++i) {
      const auto& s = r.stretch[i];
      std::fprintf(fout, "S %s %d %d %d %d %d %d %d %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %d %d %d\n",
                   label, n, i, s.boundary, s.nCrossings, s.direction, s.side, s.status, s.rEntryCm, s.rExitCm,
                   s.rCrossCm, s.zCrossCm, s.rNearestCm, s.zNearestCm, s.tanAlpha, s.dMinCm, s.kDeadCm, s.dRExactCm,
                   s.dRParabolicCm, s.dRLinearCm, s.nRowsExact, s.nRowsParabolic, s.nRowsLinear);
    }
    // crossings of the nominal boundaries on the same arc (search radius and +-1 cm passage of the short functions),
    // from the same state
    const auto cl =
      tpc::boundaryCrossings(st, c.zMaxCm, c.maxSnp, tpc::kTPCCrossingSearchRadiusCm, tpc::kTPCCrossingHalfWidthCm);
    std::fprintf(fout, "X %s %d %d %d\n", label, n, cl.status, cl.n);
    for (int i = 0; i < std::min<int>(cl.n, tpc::kBoundaryCrossCapacity); ++i) {
      const auto& x = cl.crossing[i];
      std::fprintf(fout, "C %s %d %d %d %d %.9g %.9g %.9g %.9g %.9g %.9g\n", label, n, i, x.boundary, x.direction, x.rCm,
                   x.zCm, x.alphaRad, x.tanAlpha, x.rPassInCm, x.rPassOutCm);
    }
    ++n;
  }
  std::fclose(fin);
  std::fclose(fout);
  std::printf("OUTPUT testBoundaryCrossFile: %d tracks -> %s\n", n, outFile);
  return n;
}

/// Print boundaryCross for one primary track (vertex at the origin); default: the TrackGeometry demo track.
void testBoundaryCrossExample(float phi = 0.44f, float tgl = 0.2f, float qpt = 1.f, float bzKG = 5.0067f,
                              float kDeadCm = 2.f)
{
  namespace tpc = o2::tpc::recohelpers;
  tpc::BoundaryCrossConfig c;
  c.kDeadCm = {kDeadCm, 0.f, 0.f};
  c.y0Cm = {0.f, 0.f, 0.f};
  tpc::TPCPrimaryTrackSeed seed;
  seed.phi = phi;
  seed.tgl = tgl;
  seed.qpt = qpt;
  seed.vz = 0.f;
  seed.bzKG = bzKG;
  const auto r = tpc::boundaryCross(seed, c);
  std::printf(
    "OUTPUT example phi %.4f tgl %.3f q/pT %.3f Bz %.4f kDead %.2f: status %d, stretches %d (stored %d), "
    "rows lost exact/parabolic/linear %d/%d/%d\n",
    phi, tgl, qpt, bzKG, kDeadCm, r.status, r.nTotal, r.nStored, r.nRowsLostExact, r.nRowsLostParabolic,
    r.nRowsLostLinear);
  for (int i = 0; i < r.nStored; ++i) {
    const auto& s = r.stretch[i];
    std::printf(
      "OUTPUT   boundary %d (sectors %d|%d) crossings %d direction %+d side %+d status %d: R %.3f-%.3f cm, "
      "R_c %.3f z_c %.3f, tan(alpha) %+.5f, d_min %.4f, dR exact/parabolic/linear %.3f/%.3f/%.3f cm, "
      "rows %d/%d/%d\n",
      s.boundary, (s.boundary + 17) % 18, s.boundary, s.nCrossings, s.direction, s.side, s.status,
      s.rEntryCm, s.rExitCm, s.rCrossCm, s.zCrossCm, s.tanAlpha, s.dMinCm, s.dRExactCm, s.dRParabolicCm,
      s.dRLinearCm, s.nRowsExact, s.nRowsParabolic, s.nRowsLinear);
  }
  const auto cl = tpc::tpcCrossingsPrimary(phi, tgl, qpt, bzKG, 0.f, 250.f, 0.9f);
  std::printf("OUTPUT   crossings up to 300 cm: %d\n", cl.n);
  for (int i = 0; i < std::min<int>(cl.n, tpc::kBoundaryCrossCapacity); ++i) {
    const auto& x = cl.crossing[i];
    std::printf(
      "OUTPUT   crossing %d: boundary %d direction %+d R %.3f cm z %.3f cm alpha %+.5f rad (tan %+.5f), "
      "passage +-1 cm R %.3f-%.3f cm, reaches 80-250 cm: %s\n",
      i, x.boundary, x.direction, x.rCm, x.zCm, x.alphaRad, x.tanAlpha, x.rPassInCm, x.rPassOutCm,
      tpc::crossingReachesRange(x, 80.f, 250.f) ? "yes" : "no");
  }
  std::printf(
    "OUTPUT   short functions: tpcCrossingN %g, tpcCrossingRadius(0) %.3f, tpcCrossingAngle(0) %+.5f, "
    "tpcCrossingRadiusInRange(80,250) %.3f, tpcCrossingAngleInRange(80,250) %+.5f\n",
    tpc::tpcCrossingN(phi, tgl, qpt, bzKG, 0.f, 250.f, 0.9f),
    tpc::tpcCrossingRadius(0, phi, tgl, qpt, bzKG, 0.f, 250.f, 0.9f),
    tpc::tpcCrossingAngle(0, phi, tgl, qpt, bzKG, 0.f, 250.f, 0.9f),
    tpc::tpcCrossingRadiusInRange(80, 250, phi, tgl, qpt, bzKG, 0.f, 250.f, 0.9f),
    tpc::tpcCrossingAngleInRange(80, 250, phi, tgl, qpt, bzKG, 0.f, 250.f, 0.9f));
}

/// Self-test of the short crossing functions and their Batch versions against the crossing list, on random primary
/// tracks (|q/pT| 0.1-10, |tgl| < 1, vertex z +-10 cm). The reference is computed here from the passages of the list:
/// a crossing counts for [rMin, rMax] if rPassIn <= rMax and rPassOut >= rMin. Checked: N, Radius/Angle by index
/// (including index = N: NaN) for the TPC range 80-250 cm, and the InRange functions for four radial ranges. Values
/// must be identical (same computation). Reported: tracks with 0/1/2/3/4+ counted crossings in 80-250 cm; counted
/// crossings with R outside 80-250 cm; and how often the linear form of the rule
/// (80 - 1/|tan alpha| <= R <= 250 + 1/|tan alpha|, 1 cm half-width) decides differently from the passage.
long testBoundaryCrossShortFunctions(int n = 20000, float bzKG = 5.f)
{
  namespace tpc = o2::tpc::recohelpers;
  std::mt19937 g(11);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<float> phi(n), tgl(n), qpt(n), vz(n);
  for (int i = 0; i < n; ++i) {
    phi[i] = -3.14159f + 6.28318f * u(g);
    tgl[i] = -1.f + 2.f * u(g);
    qpt[i] = (u(g) < 0.5f ? -1.f : 1.f) * std::pow(10.f, -1.f + 2.f * u(g));
    vz[i] = -10.f + 20.f * u(g);
  }
  auto same = [](float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; };
  auto reaches = [](const tpc::BoundaryCrossing& c, float lo, float hi) {
    return c.rPassInCm <= hi && c.rPassOutCm >= lo;
  };
  const float ranges[4][2] = {{80.f, 250.f}, {0.f, 85.f}, {85.f, 135.f}, {135.f, 251.f}};
  long bad = 0, checks = 0, nAll = 0, nCounted = 0, nOutside = 0, nOnlyLinear = 0, nOnlyExact = 0, nOverflow = 0;
  std::array<long, 5> hist{};
  for (int t = 0; t < n; ++t) {
    const auto l = tpc::tpcCrossingsPrimary(phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f);
    const int nStored = std::min<int>(l.n, tpc::kBoundaryCrossCapacity);
    nOverflow += l.n > tpc::kBoundaryCrossCapacity;
    // reference for the TPC range from the passages
    std::vector<int> idx;
    for (int i = 0; i < nStored; ++i) {
      const auto& c = l.crossing[i];
      const bool exact = reaches(c, 80.f, 250.f);
      const float ext = 1.f / std::abs(c.tanAlpha);
      const bool linear = c.rCm >= 80.f - ext && c.rCm <= 250.f + ext;
      nOnlyLinear += linear && !exact;
      nOnlyExact += exact && !linear;
      ++nAll;
      if (exact) {
        idx.push_back(i);
        nOutside += c.rCm < 80.f || c.rCm > 250.f;
      }
    }
    nCounted += idx.size();
    ++hist[std::min<int>(idx.size(), 4)];
    bad += tpc::tpcCrossingN(phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f) != float(idx.size());
    ++checks;
    for (int i = 0; i <= int(idx.size()); ++i) {
      const bool has = i < int(idx.size());
      bad += !same(tpc::tpcCrossingRadius(float(i), phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f),
                   has ? l.crossing[idx[i]].rCm : NAN);
      bad += !same(tpc::tpcCrossingAngle(float(i), phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f),
                   has ? l.crossing[idx[i]].alphaRad : NAN);
      checks += 2;
    }
    for (const auto& rr : ranges) {
      int cnt = 0;
      float r0 = NAN, a0 = NAN;
      for (int i = 0; i < nStored; ++i) {
        if (reaches(l.crossing[i], rr[0], rr[1])) {
          if (cnt++ == 0) {
            r0 = l.crossing[i].rCm;
            a0 = l.crossing[i].alphaRad;
          }
        }
      }
      bad += tpc::tpcCrossingNInRange(rr[0], rr[1], phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f) != float(cnt);
      bad += !same(tpc::tpcCrossingRadiusInRange(rr[0], rr[1], phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f), r0);
      bad += !same(tpc::tpcCrossingAngleInRange(rr[0], rr[1], phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f), a0);
      checks += 3;
    }
  }
  // Batch versions against the scalar functions
  long badBatch = 0;
  const auto bN = tpc::tpcCrossingNBatch(phi.data(), tgl.data(), qpt.data(), vz.data(), n, bzKG, 250.f, 0.9f);
  const auto bR = tpc::tpcCrossingRadiusBatch(0, phi.data(), tgl.data(), qpt.data(), vz.data(), n, bzKG, 250.f, 0.9f);
  const auto bA = tpc::tpcCrossingAngleBatch(0, phi.data(), tgl.data(), qpt.data(), vz.data(), n, bzKG, 250.f, 0.9f);
  const auto bNr =
    tpc::tpcCrossingNInRangeBatch(80, 250, phi.data(), tgl.data(), qpt.data(), vz.data(), n, bzKG, 250.f, 0.9f);
  const auto bRr =
    tpc::tpcCrossingRadiusInRangeBatch(80, 250, phi.data(), tgl.data(), qpt.data(), vz.data(), n, bzKG, 250.f, 0.9f);
  const auto bAr =
    tpc::tpcCrossingAngleInRangeBatch(80, 250, phi.data(), tgl.data(), qpt.data(), vz.data(), n, bzKG, 250.f, 0.9f);
  for (int t = 0; t < n; ++t) {
    badBatch += !same(bN[t], tpc::tpcCrossingN(phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f));
    badBatch += !same(bR[t], tpc::tpcCrossingRadius(0, phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f));
    badBatch += !same(bA[t], tpc::tpcCrossingAngle(0, phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f));
    badBatch += !same(bNr[t], tpc::tpcCrossingNInRange(80, 250, phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f));
    badBatch +=
      !same(bRr[t], tpc::tpcCrossingRadiusInRange(80, 250, phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f));
    badBatch +=
      !same(bAr[t], tpc::tpcCrossingAngleInRange(80, 250, phi[t], tgl[t], qpt[t], bzKG, vz[t], 250.f, 0.9f));
  }
  std::printf(
    "OUTPUT short crossing functions: %d tracks, %ld checks, %ld mismatches; Batch: %ld mismatches; tracks with "
    "0/1/2/3/4+ counted crossings (passage reaches 80-250 cm): %ld/%ld/%ld/%ld/%ld; lists over capacity %ld -> %s\n",
    n, checks, bad, badBatch, hist[0], hist[1], hist[2], hist[3], hist[4], nOverflow,
    bad == 0 && badBatch == 0 && nOverflow == 0 ? "PASS" : "FAIL");
  std::printf(
    "OUTPUT crossing rule (report): %ld crossings up to 300 cm, %ld counted for 80-250 cm, of which %ld with R outside "
    "80-250 cm; linear rule against the passage: %ld kept only by the linear rule, %ld kept only by the passage\n",
    nAll, nCounted, nOutside, nOnlyLinear, nOnlyExact);
  return bad + badBatch + nOverflow;
}

/// Self-test of tpcRowsBelowRadius against a direct count over the row table: radii 0-300 cm in 0.01 cm steps, every
/// row radius itself and just above it, NaN input. Prints the values at a few radii.
long testTpcRowsBelowRadius()
{
  namespace tpc = o2::tpc::recohelpers;
  const auto& rows = tpc::tpcRowGeometryTable();
  auto count = [&rows](float r) {
    int n = 0;
    for (const auto& g : rows) {
      n += g.radiusCm < r;
    }
    return float(n);
  };
  long checks = 0, bad = 0;
  for (int i = 0; i <= 30000; ++i) {
    const float r = 0.01f * i;
    bad += tpc::tpcRowsBelowRadius(r) != count(r);
    ++checks;
  }
  for (const auto& g : rows) {
    for (float r : {g.radiusCm, std::nextafter(g.radiusCm, 1.e9f)}) {
      bad += tpc::tpcRowsBelowRadius(r) != count(r);
      ++checks;
    }
  }
  bad += !std::isnan(tpc::tpcRowsBelowRadius(NAN));
  ++checks;
  std::printf(
    "OUTPUT tpcRowsBelowRadius: rows %zu, first row %.3f cm, last row %.3f cm; at 80/100/150/200/250 cm: "
    "%g/%g/%g/%g/%g; %ld checks, %ld mismatches -> %s\n",
    rows.size(), rows.front().radiusCm, rows.back().radiusCm, tpc::tpcRowsBelowRadius(80.f),
    tpc::tpcRowsBelowRadius(100.f), tpc::tpcRowsBelowRadius(150.f), tpc::tpcRowsBelowRadius(200.f),
    tpc::tpcRowsBelowRadius(250.f), checks, bad, bad == 0 ? "PASS" : "FAIL");
  return bad;
}

/// Time per track [us] of boundaryCross (constant band; parabolic band with offset), H and L on the same random
/// primary tracks (|q/pT| 0.1-3.2, |tgl| < 1, vertex z +-10 cm). H and L with a 1 cm guard.
void testBoundaryCrossSpeed(int n = 200000, float bzKG = 5.f)
{
  namespace tpc = o2::tpc::recohelpers;
  std::mt19937 g(7);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<tpc::TPCPrimaryTrackSeed> seeds(n);
  for (auto& s : seeds) {
    s.phi = -3.14159f + 6.28318f * u(g);
    s.tgl = -1.f + 2.f * u(g);
    s.qpt = (u(g) < 0.5f ? -1.f : 1.f) * std::pow(10.f, -1.f + 1.5f * u(g));
    s.vz = -10.f + 20.f * u(g);
    s.bzKG = bzKG;
  }
  tpc::BoundaryCrossConfig c;
  c.kDeadCm = {2.f, 0.f, 0.f};
  c.y0Cm = {0.f, 0.f, 0.f};
  tpc::BoundaryCrossConfig cp = c;
  cp.kDeadCm = {1.5f, -0.004f, 2.e-5f};
  cp.y0Cm = {-0.3f, 0.004f, -1.e-5f};
  tpc::TPCSectorEdgeConfig ec;
  ec.guardLowerCm = ec.guardUpperCm = 1.f;
  long sum = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (const auto& s : seeds) {
    sum += tpc::boundaryCross(s, c).nTotal;
  }
  auto t1 = std::chrono::steady_clock::now();
  for (const auto& s : seeds) {
    sum += tpc::boundaryCross(s, cp).nTotal;
  }
  auto t2 = std::chrono::steady_clock::now();
  for (const auto& s : seeds) {
    sum += tpc::sectorEdgeHelixRows(s, ec).nRowsDead;
  }
  auto t3 = std::chrono::steady_clock::now();
  for (const auto& s : seeds) {
    sum += tpc::sectorEdgeStackLinear(s, ec).nRowsDead;
  }
  auto t4 = std::chrono::steady_clock::now();
  auto us = [n](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count() / n; };
  std::printf(
    "OUTPUT speed (%d tracks, Bz %.2f kG), time per track [us]: boundaryCross %.2f, boundaryCross with "
    "parabolic band and offset %.2f, H %.2f, L %.2f (checksum %ld)\n",
    n, bzKG, us(t0, t1), us(t1, t2), us(t2, t3), us(t3, t4), sum);
}

/// Self-test of tpcCrossingsPrimaryBatch, the combined batch for Python/ADF.
/// 1. Default configuration (80-250 cm, search radius 300 cm, half-width 1 cm, 3 slots): nCrossings, the radius and
///    the angle of slots 0-2 equal tpcCrossingN, tpcCrossingRadius(j) and tpcCrossingAngle(j) of the same track.
/// 2. Other ranges, half-widths, search radii and slot counts: every output equals the value taken directly from the
///    crossing list of tpcCrossingsPrimary with the same parameters; the row counts equal a direct count over the row
///    table (local x = R cos(10 deg)).
/// 3. Invalid configuration (status 2 for all tracks), missing arrays (status 1), invalid track (status 1, no crossing).
long testTpcCrossingsPrimaryBatch(int n = 20000)
{
  namespace tpc = o2::tpc::recohelpers;
  std::mt19937 g(17);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<float> phi(n), tgl(n), qpt(n), vz(n);
  for (int i = 0; i < n; ++i) {
    phi[i] = -3.14159f + 6.28318f * u(g);
    tgl[i] = -1.f + 2.f * u(g);
    qpt[i] = (u(g) < 0.5f ? -1.f : 1.f) * std::pow(10.f, -1.f + 2.f * u(g));
    vz[i] = -10.f + 20.f * u(g);
  }
  auto same = [](float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; };
  const auto& rows = tpc::tpcRowGeometryTable();
  const float cosHalf = std::cos(0.5f * o2::constants::math::SectorSpanRad);
  auto rowsBelow = [&rows](float x) {
    int m = 0;
    for (const auto& r : rows) {
      m += r.radiusCm < x;
    }
    return m;
  };
  auto rowsIn = [&rows](float a, float b) {
    int m = 0;
    for (const auto& r : rows) {
      m += r.radiusCm >= a && r.radiusCm <= b;
    }
    return m;
  };
  auto rowsAbove = [&rows](float a, float b) { // rows with a < x <= b
    int m = 0;
    for (const auto& r : rows) {
      m += r.radiusCm > a && r.radiusCm <= b;
    }
    return m;
  };
  long checks = 0, bad = 0;
  // 1. default configuration against the short functions
  for (float bz : {5.f, -5.f}) {
    const auto b = tpc::tpcCrossingsPrimaryBatch(phi.data(), tgl.data(), qpt.data(), vz.data(), n, bz, 250.f, 0.9f,
                                                 80.f, 250.f, 300.f, 1.f, 3);
    bad += b.nSlots != 3 || b.n != std::size_t(n);
    for (int t = 0; t < n; ++t) {
      bad += b.nCrossings[t] != tpc::tpcCrossingN(phi[t], tgl[t], qpt[t], bz, vz[t], 250.f, 0.9f);
      ++checks;
      for (int j = 0; j < 3; ++j) {
        bad += !same(b.radiusCm[j * n + t], tpc::tpcCrossingRadius(j, phi[t], tgl[t], qpt[t], bz, vz[t], 250.f, 0.9f));
        bad += !same(b.alphaRad[j * n + t], tpc::tpcCrossingAngle(j, phi[t], tgl[t], qpt[t], bz, vz[t], 250.f, 0.9f));
        checks += 2;
      }
    }
  }
  // 2. other configurations against the crossing list
  struct Cfg {
    float rMin, rMax, rStop, h;
    int slots;
  };
  const Cfg cfgs[] = {
    {80.f, 250.f, 300.f, 1.f, 8},  // all slots
    {0.f, 85.f, 300.f, 1.f, 2},    // near the inner radius
    {85.f, 135.f, 300.f, 0.5f, 3}, // inner part, narrower passage
    {135.f, 251.f, 400.f, 2.f, 1}, // outer part, wider passage, longer search
    {80.f, 250.f, 250.f, 1.f, 3},  // search radius = rMax
    {80.f, 250.f, 300.f, 3.f, 4},  // wide passage
  };
  long nSlotFilled = 0, nRowsPassage = 0;
  for (const auto& c : cfgs) {
    const auto b = tpc::tpcCrossingsPrimaryBatch(phi.data(), tgl.data(), qpt.data(), vz.data(), n, 5.f, 250.f, 0.9f,
                                                 c.rMin, c.rMax, c.rStop, c.h, c.slots);
    for (int t = 0; t < n; ++t) {
      const auto l = tpc::tpcCrossingsPrimary(phi[t], tgl[t], qpt[t], 5.f, vz[t], 250.f, 0.9f, c.rStop, c.h);
      bad += b.status[t] != (l.status | (l.n > tpc::kBoundaryCrossCapacity ? 4 : 0)) || b.nAll[t] != l.n;
      int m = 0;
      for (int k = 0; k < std::min<int>(l.n, tpc::kBoundaryCrossCapacity); ++k) {
        const auto& x = l.crossing[k];
        if (!(x.rPassInCm <= c.rMax && x.rPassOutCm >= c.rMin)) {
          continue;
        }
        if (m < c.slots) {
          const std::size_t j = std::size_t(m) * n + t;
          bad += !same(b.radiusCm[j], x.rCm) || !same(b.zCm[j], x.zCm) || !same(b.alphaRad[j], x.alphaRad) ||
                 !same(b.tanAlpha[j], x.tanAlpha) || !same(b.passInCm[j], x.rPassInCm) ||
                 !same(b.passOutCm[j], x.rPassOutCm) || b.boundary[j] != x.boundary || b.direction[j] != x.direction;
          bad += b.rowsBefore[j] != rowsBelow(x.rCm * cosHalf);
          bad += b.rowsInPassage[j] !=
                 rowsIn(std::max(x.rPassInCm, c.rMin) * cosHalf, std::min(x.rPassOutCm, c.rMax) * cosHalf);
          const float xOut = std::min(x.rPassOutCm, c.rMax) * cosHalf, xEnd = std::min(l.xEndLocalCm, c.rMax);
          bad += b.rowsAfter[j] != (xEnd > xOut ? rowsAbove(xOut, xEnd) : 0);
          checks += 4;
          ++nSlotFilled;
          nRowsPassage += b.rowsInPassage[j];
        }
        ++m;
      }
      bad += b.nCrossings[t] != m;
      ++checks;
      for (int s = m; s < c.slots; ++s) { // empty slots
        const std::size_t j = std::size_t(s) * n + t;
        bad += !std::isnan(b.radiusCm[j]) || !std::isnan(b.passInCm[j]) || b.boundary[j] != -1 || b.direction[j] != 0 ||
               b.rowsBefore[j] != 0 || b.rowsInPassage[j] != 0;
        ++checks;
      }
    }
  }
  // 3. invalid configuration, missing arrays, invalid track
  for (const Cfg& c : {Cfg{80.f, 250.f, 300.f, 1.f, 0}, Cfg{80.f, 250.f, 300.f, 0.f, 3}, Cfg{250.f, 80.f, 300.f, 1.f, 3},
                       Cfg{80.f, 250.f, 0.f, 1.f, 3}, Cfg{80.f, 250.f, 300.f, 1.f, 9}}) {
    const auto b = tpc::tpcCrossingsPrimaryBatch(phi.data(), tgl.data(), qpt.data(), vz.data(), 10, 5.f, 250.f, 0.9f,
                                                 c.rMin, c.rMax, c.rStop, c.h, c.slots);
    for (int t = 0; t < 10; ++t) {
      bad += b.status[t] != 2 || b.nCrossings[t] != 0;
      ++checks;
    }
  }
  {
    const auto b = tpc::tpcCrossingsPrimaryBatch(nullptr, tgl.data(), qpt.data(), vz.data(), 10, 5.f, 250.f, 0.9f, 80.f,
                                                 250.f, 300.f, 1.f, 3);
    for (int t = 0; t < 10; ++t) {
      bad += b.status[t] != 1 || b.nCrossings[t] != 0;
      ++checks;
    }
    const float p = 0.1f, tl = 0.f, q = NAN, z = 0.f;
    const auto bi = tpc::tpcCrossingsPrimaryBatch(&p, &tl, &q, &z, 1, 5.f, 250.f, 0.9f, 80.f, 250.f, 300.f, 1.f, 3);
    bad += bi.status[0] != 1 || bi.nCrossings[0] != 0 || !std::isnan(bi.radiusCm[0]);
    ++checks;
    const auto bv = tpc::tpcCrossingsPrimaryBatch(phi.data(), tgl.data(), qpt.data(), nullptr, 1, 5.f, 250.f, 0.9f, 80.f,
                                                  250.f, 300.f, 1.f, 3);
    bad += bv.nCrossings[0] != tpc::tpcCrossingN(phi[0], tgl[0], qpt[0], 5.f, 0.f, 250.f, 0.9f);
    ++checks;
  }
  std::printf(
    "OUTPUT tpcCrossingsPrimaryBatch: %d tracks, %ld checks, %ld mismatches; %ld crossings stored in the "
    "other configurations, %ld rows in their passages -> %s\n",
    n, checks, bad, nSlotFilled, nRowsPassage, bad == 0 ? "PASS" : "FAIL");
  return bad;
}

/// Self-test of the full-state crossing functions (suffix Local) and of the end of the searched arc.
/// 1. The helix point closest to the beam axis: a primary track's state at the vertex stays there; its state moved to
///    85 cm or 120 cm goes back to the vertex (radius and z), with radial direction 0.
/// 2. tpcCrossingsLocal of the state at 85 cm and at 120 cm gives the crossings of tpcCrossingsPrimary: same count,
///    boundary and direction; radius, z, passage and angle equal within the float precision of the local parameters.
///    A different count is accepted only where a passage ends within 0.01 cm of 80 or 250 cm (threshold cases).
/// 3. tpcCrossingsLocalBatch against the scalar Local short functions: identical values.
/// 4. The local x of the arc end (xEndLocalCm) against the existing helix (helixAtRadius) at the end radius.
/// 5. Invalid full states: status 1.
/// Returns the number of mismatches.
long testTpcCrossingsLocal(int n = 20000)
{
  namespace tpc = o2::tpc::recohelpers;
  std::mt19937 g(23);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  const double span = o2::constants::math::SectorSpanRad;
  long checks = 0, bad = 0, nState = 0, nThreshold = 0;
  double maxDR = 0., maxDZ = 0., maxDA = 0., maxVertexR = 0., maxVertexDZ = 0., maxEndDX = 0.;
  struct Local {
    float x, alpha, y, z, snp, tgl, qpt;
    bool ok;
  };
  // the local parameters of a track at radius r (existing helix), in the frame of the sector the point lies in
  auto localAt = [&](const o2::track::TrackPar& tr, float r, float bz, float tgl, float qpt) {
    Local s{0, 0, 0, 0, 0, tgl, qpt, false};
    const auto p = tpc::helixAtRadius(tr, r, bz);
    if (!p.valid) {
      return s;
    }
    double phi = std::atan2(p.y, p.x);
    if (phi < 0.) {
      phi += 2. * M_PI;
    }
    const double a = (std::floor(phi / span) + 0.5) * span;
    s.alpha = static_cast<float>(a > M_PI ? a - 2. * M_PI : a);
    s.x = static_cast<float>(p.x * std::cos(a) + p.y * std::sin(a));
    s.y = static_cast<float>(-p.x * std::sin(a) + p.y * std::cos(a));
    s.z = p.z;
    s.snp = static_cast<float>(std::sin(p.phiMom - a));
    s.ok = std::abs(s.snp) < 0.99f;
    return s;
  };
  for (float bz : {5.f, -5.f}) {
    for (int i = 0; i < n; ++i) {
      const float phi = -3.14159f + 6.28318f * u(g), tgl = -1.f + 2.f * u(g), vz = -10.f + 20.f * u(g);
      const float qpt = (u(g) < 0.5f ? -1.f : 1.f) * std::pow(10.f, -1.f + 1.5f * u(g));
      const auto lp = tpc::tpcCrossingsPrimary(phi, tgl, qpt, bz, vz, 250.f, 0.9f);
      const auto tr = o2::recohelpers::makeTrackParFromPrimaryApproximation(phi, tgl, qpt, 0.f, 0.f, vz);
      // 1. the vertex state is its own closest point
      {
        const auto s0 = tpc::boundaryCrossState(tr, bz);
        const auto s1 = tpc::boundaryCrossStateAtBeamAxis(s0);
        const double d = std::hypot(s1.x - s0.x, s1.y - s0.y) + std::abs(s1.z - s0.z);
        bad += !(d < 1.e-9);
        ++checks;
      }
      for (float rs : {85.f, 120.f}) {
        const Local s = localAt(tr, rs, bz, tgl, qpt);
        if (!s.ok) {
          continue;
        }
        ++nState;
        const auto trs = o2::recohelpers::makeTrackParFromLocalParameters(s.x, s.alpha, s.y, s.z, s.snp, s.tgl, s.qpt);
        const auto pca = tpc::boundaryCrossStateAtBeamAxis(tpc::boundaryCrossState(trs, bz));
        maxVertexR = std::max(maxVertexR, std::hypot(pca.x, pca.y));
        maxVertexDZ = std::max(maxVertexDZ, std::abs(pca.z - vz));
        bad += !(std::hypot(pca.x, pca.y) < 2.e-3) || !(std::abs(pca.z - vz) < 2.e-3) ||
               !(std::abs(pca.x * pca.ux + pca.y * pca.uy) < 1.e-6);
        ++checks;
        // 2. the crossings of the state equal those of the primary track
        const auto ll = tpc::tpcCrossingsLocal(s.x, s.alpha, s.y, s.z, s.snp, s.tgl, s.qpt, bz, 250.f, 0.9f);
        const int np = tpc::boundary_cross_detail::crossingCountInRange(lp, 80.f, 250.f);
        const int nl = tpc::boundary_cross_detail::crossingCountInRange(ll, 80.f, 250.f);
        if (np != nl || lp.n != ll.n) {
          bool threshold = false;
          for (const auto* l : {&lp, &ll}) {
            for (int k = 0; k < std::min<int>(l->n, tpc::kBoundaryCrossCapacity); ++k) {
              const auto& c = l->crossing[k];
              threshold |= std::abs(c.rPassOutCm - 80.f) < 1.e-2f || std::abs(c.rPassInCm - 250.f) < 1.e-2f ||
                           std::abs(c.rCm - 300.f) < 1.e-2f || std::abs(c.rPassOutCm - 300.f) < 1.e-2f;
            }
          }
          nThreshold += threshold;
          bad += !threshold;
          ++checks;
          continue;
        }
        for (int k = 0; k < std::min<int>(lp.n, tpc::kBoundaryCrossCapacity); ++k) {
          const auto &a = lp.crossing[k], &b = ll.crossing[k];
          // radius tolerance grows with 1/|tan alpha|: a grazing crossing moves far for a small transverse shift
          const double tol = 2.e-3 * (1. + 1. / std::max(std::abs(a.tanAlpha), 1.e-3f));
          const double dr = std::max({std::abs(a.rCm - b.rCm), std::abs(a.rPassInCm - b.rPassInCm),
                                      std::abs(a.rPassOutCm - b.rPassOutCm)});
          maxDR = std::max(maxDR, dr / (1. + 1. / std::max(std::abs(a.tanAlpha), 1.e-3f)));
          maxDZ = std::max(maxDZ, static_cast<double>(std::abs(a.zCm - b.zCm)));
          maxDA = std::max(maxDA, static_cast<double>(std::abs(a.alphaRad - b.alphaRad)));
          bad += a.boundary != b.boundary || a.direction != b.direction || !(dr < tol) ||
                 !(std::abs(a.zCm - b.zCm) < 1.e-2f + tol * std::abs(tgl)) || !(std::abs(a.alphaRad - b.alphaRad) < 1.e-4f);
          ++checks;
        }
        // 3. batch against the scalar Local short functions
        {
          const auto bb = tpc::tpcCrossingsLocalBatch(&s.x, &s.alpha, &s.y, &s.z, &s.snp, &s.tgl, &s.qpt, 1, bz, 250.f,
                                                      0.9f, 80.f, 250.f, 300.f, 1.f, 3);
          bad += bb.nCrossings[0] != tpc::tpcCrossingNLocal(s.x, s.alpha, s.y, s.z, s.snp, s.tgl, s.qpt, bz, 250.f, 0.9f);
          for (int j = 0; j < 3; ++j) {
            const float r = tpc::tpcCrossingRadiusLocal(j, s.x, s.alpha, s.y, s.z, s.snp, s.tgl, s.qpt, bz, 250.f, 0.9f);
            const float a = tpc::tpcCrossingAngleLocal(j, s.x, s.alpha, s.y, s.z, s.snp, s.tgl, s.qpt, bz, 250.f, 0.9f);
            bad += !((std::isnan(r) && std::isnan(bb.radiusCm[j])) || r == bb.radiusCm[j]);
            bad += !((std::isnan(a) && std::isnan(bb.alphaRad[j])) || a == bb.alphaRad[j]);
          }
          const float r0 =
            tpc::tpcCrossingRadiusInRangeLocal(80.f, 250.f, s.x, s.alpha, s.y, s.z, s.snp, s.tgl, s.qpt, bz, 250.f, 0.9f);
          bad += !((std::isnan(r0) && std::isnan(bb.radiusCm[0])) || r0 == bb.radiusCm[0]);
          checks += 8;
        }
      }
      // 4. the local x of the arc end against the existing helix
      if (lp.status == 0 && std::isfinite(lp.xEndLocalCm) && lp.endReason != 1) { // turning point: helix ends there
        const auto p = tpc::helixAtRadius(tr, lp.rEndCm, bz);
        if (p.valid) {
          double ph = std::atan2(p.y, p.x);
          if (ph < 0.) {
            ph += 2. * M_PI;
          }
          const double a = (std::floor(ph / span) + 0.5) * span;
          const double xl = p.x * std::cos(a) + p.y * std::sin(a);
          maxEndDX = std::max(maxEndDX, std::abs(xl - lp.xEndLocalCm));
          bad += !(std::abs(xl - lp.xEndLocalCm) < 1.e-2);
          ++checks;
        }
      }
    }
  }
  // 5. invalid full states
  for (float snp : {1.f, NAN}) {
    const auto l = tpc::tpcCrossingsLocal(85.f, 0.1f, 0.f, 0.f, snp, 0.f, 1.f, 5.f, 250.f, 0.9f);
    bad += l.status != 1 || l.n != 0;
    ++checks;
  }
  {
    const auto l = tpc::tpcCrossingsLocal(85.f, 0.1f, 0.f, 0.f, 0.1f, 0.f, 0.f, 5.f, 250.f, 0.9f); // q/pT = 0
    bad += l.status != 1;
    ++checks;
  }
  std::printf(
    "OUTPUT tpcCrossingsLocal: %ld full states at 85 and 120 cm from %d primary tracks x 2 fields, %ld checks, "
    "%ld mismatches; closest point to the beam axis: max radius %.2g cm, max |z - vz| %.2g cm; crossings "
    "against the primary track: max |dR|/(1+1/|tan alpha|) %.2g cm, max |dz| %.2g cm, max |d alpha| %.2g "
    "rad, %ld threshold cases; arc end local x against the helix: max %.2g cm -> %s\n",
    nState, n, checks, bad, maxVertexR, maxVertexDZ, maxDR, maxDZ, maxDA, nThreshold, maxEndDX,
    bad == 0 ? "PASS" : "FAIL");
  return bad;
}

/// The compressed row masks (16, 32, 64 bits) and their getters nrowsCrossed16/32/64 and nrowsCrossedR16/32/64:
/// 1. the layout: every row lies in the window of its own bit, the centre rows follow floor((b + 0.5) 152 / N + 0.5);
/// 2. the test vectors of the row-mask layout document (T1-T6) and its getter examples;
/// 3. random masks and row intervals against a row-by-row count;
/// 4. random radius intervals against a row-by-row count with the row radii of tpcRowGeometryTable();
/// 5. a full 16-bit mask over the passage of each crossing equals rowsInPassage of tpcCrossingsPrimaryBatch.
long testRowMaskGetters(int n = 20000)
{
  namespace tpc = o2::tpc::recohelpers;
  long checks = 0, bad = 0;
  const auto& rows = tpc::tpcRowGeometryTable();
  bad += rows.size() != std::size_t(tpc::kTPCRowMaskRows);
  ++checks;
  // 1. layout
  for (int nb : {16, 32, 64}) {
    const int k = tpc::rowMaskHalfWindow(nb);
    for (int r = 0; r < tpc::kTPCRowMaskRows; ++r) {
      const int b = tpc::rowMaskBit(r, nb);
      bad += b < 0 || b >= nb || r < tpc::rowMaskFirstRow(b, nb) || r >= tpc::rowMaskFirstRow(b + 1, nb);
      bad += std::abs(r - tpc::rowMaskCentre(b, nb)) > k;
      checks += 2;
    }
    for (int b = 0; b < nb; ++b) {
      bad += tpc::rowMaskCentre(b, nb) != int(std::floor((b + 0.5) * tpc::kTPCRowMaskRows / nb + 0.5));
      ++checks;
    }
  }
  // 2. test vectors (masks of the layout document, computed there with its reference code)
  struct Vec {
    uint16_t m16;
    uint32_t m32;
    uint64_t m64;
    int all16, all32, all64;
  };
  const Vec vecs[] = {{0xFFFF, 0xFFFFFFFFu, 0xFFFFFFFFFFFFFFFFull, 152, 152, 152}, // T1 all rows
                      {0x0000, 0x00000000u, 0x0000000000000000ull, 0, 0, 0},       // T2 no row
                      {0x00FF, 0x0000FFFFu, 0x00000000FFFFFFFFull, 76, 76, 76},    // T3 rows 0-75
                      {0x0000, 0x25A5A5A5u, 0x0E718E718E718E71ull, 0, 72, 74},     // T4 every second row
                      {0xFF3F, 0xFFFE1FFFu, 0xFFFFFFFE01FFFFFFull, 133, 133, 133}, // T5 gap 60-79
                      {0x0000, 0x00200000u, 0x0000040000000000ull, 0, 5, 3}};      // T6 rows 100-102
  for (const auto& v : vecs) {
    bad += tpc::nrowsCrossed16(v.m16, 0, 151) != v.all16;
    bad += tpc::nrowsCrossed32(v.m32, 0, 151) != v.all32;
    bad += tpc::nrowsCrossed64(v.m64, 0, 151) != v.all64;
    checks += 3;
  }
  bad += tpc::nrowsCrossed16(0xFF3F, 50, 89) != 21 || tpc::nrowsCrossed32(0xFFFE1FFFu, 50, 89) != 21 ||
         tpc::nrowsCrossed64(0xFFFFFFFE01FFFFFFull, 50, 89) != 21;
  bad += tpc::nrowsCrossed16(0xFFFF, 89, 50) != 0 || tpc::nrowsCrossed16(0xFFFF, -10, 200) != 152;
  bad += !std::isnan(tpc::nrowsCrossedR16(0xFFFF, std::numeric_limits<float>::quiet_NaN(), 250.f));
  checks += 3;
  // 3. random masks and row intervals against a row-by-row count
  std::mt19937_64 g(23);
  std::uniform_int_distribution<int> ur(-5, 160);
  std::uniform_real_distribution<float> uf(60.f, 270.f);
  auto byRow = [](uint64_t m, int nb, int lo, int hi) {
    int c = 0;
    for (int r = std::max(lo, 0); r <= std::min(hi, 151); ++r) {
      c += int((m >> tpc::rowMaskBit(r, nb)) & 1u);
    }
    return c;
  };
  const float cosHalf = std::cos(0.5f * o2::constants::math::SectorSpanRad);
  auto byRadius = [&](uint64_t m, int nb, float a, float b) {
    int c = 0;
    for (int r = 0; r < 152; ++r) {
      const bool inside = rows[r].radiusCm >= a * cosHalf && rows[r].radiusCm <= b * cosHalf;
      c += int(inside && ((m >> tpc::rowMaskBit(r, nb)) & 1u));
    }
    return c;
  };
  for (int i = 0; i < n; ++i) {
    const uint64_t m = g();
    const int lo = ur(g), hi = ur(g);
    bad += tpc::nrowsCrossed16(uint16_t(m), lo, hi) != byRow(uint16_t(m), 16, lo, hi);
    bad += tpc::nrowsCrossed32(uint32_t(m), lo, hi) != byRow(uint32_t(m), 32, lo, hi);
    bad += tpc::nrowsCrossed64(m, lo, hi) != byRow(m, 64, lo, hi);
    // 4. random radius intervals
    const float a = uf(g), b = uf(g);
    bad += tpc::nrowsCrossedR16(uint16_t(m), a, b) != float(byRadius(uint16_t(m), 16, a, b));
    bad += tpc::nrowsCrossedR32(uint32_t(m), a, b) != float(byRadius(uint32_t(m), 32, a, b));
    bad += tpc::nrowsCrossedR64(m, a, b) != float(byRadius(m, 64, a, b));
    checks += 6;
  }
  // 4b. the array version against the scalar ones
  {
    std::vector<uint64_t> m(n);
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; ++i) {
      m[i] = g();
      a[i] = i % 97 == 0 ? std::numeric_limits<float>::quiet_NaN() : uf(g);
      b[i] = uf(g);
    }
    for (int nb : {16, 32, 64}) {
      const auto r = tpc::nrowsCrossedRBatch(m.data(), a.data(), b.data(), n, nb);
      for (int i = 0; i < n; ++i) {
        const float s = nb == 16   ? tpc::nrowsCrossedR16(uint16_t(m[i]), a[i], b[i])
                        : nb == 32 ? tpc::nrowsCrossedR32(uint32_t(m[i]), a[i], b[i])
                                   : tpc::nrowsCrossedR64(m[i], a[i], b[i]);
        bad += !((std::isnan(s) && std::isnan(r[i])) || s == r[i]);
        ++checks;
      }
    }
    bad += !std::isnan(tpc::nrowsCrossedRBatch(m.data(), a.data(), b.data(), 1, 8)[0]);
    ++checks;
  }
  // 5. full mask over the passage of each crossing = rowsInPassage of the batch
  std::mt19937 g2(29);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<float> phi(n), tgl(n), qpt(n), vz(n);
  for (int i = 0; i < n; ++i) {
    phi[i] = -3.14159f + 6.28318f * u(g2);
    tgl[i] = -1.f + 2.f * u(g2);
    qpt[i] = (u(g2) < 0.5f ? -1.f : 1.f) * std::pow(10.f, -1.f + 2.f * u(g2));
    vz[i] = -10.f + 20.f * u(g2);
  }
  long nPass = 0;
  for (float bz : {5.f, -5.f}) {
    const auto bt = tpc::tpcCrossingsPrimaryBatch(phi.data(), tgl.data(), qpt.data(), vz.data(), n, bz, 250.f, 0.9f,
                                                  80.f, 250.f, 300.f, 1.f, 3);
    for (int t = 0; t < n; ++t) {
      for (int j = 0; j < std::min<int>(bt.nCrossings[t], 3); ++j) {
        const std::size_t s = std::size_t(j) * n + t;
        const float in = std::max(bt.passInCm[s], 80.f), out = std::min(bt.passOutCm[s], 250.f);
        bad += tpc::nrowsCrossedR16(0xFFFF, in, out) != float(bt.rowsInPassage[s]);
        bad += tpc::nrowsCrossedR16(0xFFFF, bt.passInCm[s], bt.passOutCm[s]) != float(bt.rowsInPassage[s]);
        checks += 2;
        ++nPass;
      }
    }
  }
  std::printf(
    "OUTPUT row masks: layout of 16/32/64 bits, 6 test vectors, %d random masks and intervals, %ld passages "
    "with a full mask against rowsInPassage; %ld checks, %ld mismatches -> %s\n",
    n, nPass, checks, bad, bad == 0 ? "PASS" : "FAIL");
  std::fflush(stdout);
  return bad;
}

/// All self-tests of this macro (the ones that need no input file and no O2 field): rows below a radius, the short
/// crossing functions, the combined batch, the full-state functions, the compressed row masks. Returns the number of
/// failed checks; with exitOnFailure (the default, used by `root -l -b -q testTrackGeometry.C`) a failure ends the
/// process with status 1.
int testTrackGeometry(bool exitOnFailure = true)
{
  long bad = 0;
  bad += testTpcRowsBelowRadius();
  bad += testBoundaryCrossShortFunctions(20000);
  bad += testTpcCrossingsPrimaryBatch(20000);
  bad += testTpcCrossingsLocal(20000);
  bad += testRowMaskGetters(20000);
  std::printf("OUTPUT testTrackGeometry: %ld failed checks -> %s\n", bad, bad == 0 ? "PASS" : "FAIL");
  std::fflush(stdout);
  if (bad != 0 && exitOnFailure) {
#if defined(__CLING__) || defined(__ACLIC__)
    gSystem->Exit(1);
#else
    std::exit(1);
#endif
  }
  return bad == 0 ? 0 : 1;
}

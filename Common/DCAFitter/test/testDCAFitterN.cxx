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

#define BOOST_TEST_MODULE Test DCAFitterN class
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

#include "DCAFitter/DCAFitterN.h"
#include "CommonUtils/TreeStreamRedirector.h"
#include <TRandom.h>
#include <TGenPhaseSpace.h>
#include <TLorentzVector.h>
#include <TStopwatch.h>
#include <Math/SVector.h>
#include <array>

namespace o2
{
namespace vertexing
{

using Vec3D = ROOT::Math::SVector<double, 3>;

template <class FITTER>
float checkResults(o2::utils::TreeStreamRedirector& outs, std::string& treeName, FITTER& fitter,
                   Vec3D& vgen, TLorentzVector& genPar, const std::vector<double>& dtMass)
{
  int nCand = fitter.getNCandidates();
  std::array<float, 3> p;
  float distMin = 1e9;
  bool absDCA = fitter.getUseAbsDCA();
  bool useWghDCA = fitter.getWeightedFinalPCA();
  for (int ic = 0; ic < nCand; ic++) {
    const auto& vtx = fitter.getPCACandidate(ic);
    auto df = vgen;
    df -= vtx;

    TLorentzVector moth, prong;
    for (int i = 0; i < fitter.getNProngs(); i++) {
      const auto& trc = fitter.getTrack(i, ic);
      trc.getPxPyPzGlo(p);
      prong.SetVectM({p[0], p[1], p[2]}, dtMass[i]);
      moth += prong;
    }
    auto nIter = fitter.getNIterations(ic);
    auto chi2 = fitter.getChi2AtPCACandidate(ic);
    double dst = TMath::Sqrt(df[0] * df[0] + df[1] * df[1] + df[2] * df[2]);
    distMin = dst < distMin ? dst : distMin;
    auto parentTrack = fitter.createParentTrackParCov(ic);
    const std::array<float, 3> genPos{static_cast<float>(vgen[0]), static_cast<float>(vgen[1]), static_cast<float>(vgen[2])};
    const std::array<float, 3> genMom{static_cast<float>(genPar.Px()), static_cast<float>(genPar.Py()), static_cast<float>(genPar.Pz())};
    o2::track::TrackPar genParentTrack(genPos, genMom, parentTrack.getCharge(), false);
    genParentTrack.rotateParam(parentTrack.getAlpha());
    std::array<float, o2::track::kLabCovMatSize> parentCovGlo{};
    const bool hasParentCovGlo = parentTrack.getCovXYZPxPyPzGlo(parentCovGlo);
    const double pullX = hasParentCovGlo && parentCovGlo[0] > 0.f ? df[0] / TMath::Sqrt(parentCovGlo[0]) : 0.;
    const double pullY = hasParentCovGlo && parentCovGlo[2] > 0.f ? df[1] / TMath::Sqrt(parentCovGlo[2]) : 0.;
    const double pullZ = hasParentCovGlo && parentCovGlo[5] > 0.f ? df[2] / TMath::Sqrt(parentCovGlo[5]) : 0.;
    outs << treeName.c_str() << "cand=" << ic << "ncand=" << nCand << "nIter=" << nIter << "chi2=" << chi2
         << "genPart=" << genPar << "recPart=" << moth
         << "genX=" << vgen[0] << "genY=" << vgen[1] << "genZ=" << vgen[2]
         << "dx=" << df[0] << "dy=" << df[1] << "dz=" << df[2] << "dst=" << dst
         << "pullX=" << pullX << "pullY=" << pullY << "pullZ=" << pullZ
         << "genParentTrack=" << genParentTrack
         << "useAbsDCA=" << absDCA << "useWghDCA=" << useWghDCA << "parent=" << parentTrack;
    for (int i = 0; i < fitter.getNProngs(); i++) {
      outs << treeName.c_str() << fmt::format("prong{}=", i).c_str() << fitter.getTrack(i, ic);
    }
    outs << treeName.c_str() << "\n";
  }
  return distMin;
}

TLorentzVector generate(Vec3D& vtx, std::vector<o2::track::TrackParCov>& vctr, float bz,
                        TGenPhaseSpace& genPHS, double parMass, const std::vector<double>& dtMass, std::vector<int> forceQ)
{
  const float errYZ = 1e-2, errSlp = 1e-3, errQPT = 2e-2;
  std::array<float, 15> covm = {
    errYZ * errYZ,
    0., errYZ * errYZ,
    0, 0., errSlp * errSlp,
    0., 0., 0., errSlp * errSlp,
    0., 0., 0., 0., errQPT * errQPT};
  bool accept = true;
  TLorentzVector parent, d0, d1, d2;
  do {
    accept = true;
    double y = gRandom->Rndm() - 0.5;
    double pt = 0.1 + gRandom->Rndm() * 3;
    double mt = TMath::Sqrt(parMass * parMass + pt * pt);
    double pz = mt * TMath::SinH(y);
    double phi = gRandom->Rndm() * TMath::Pi() * 2;
    double en = mt * TMath::CosH(y);
    double rdec = 10.; // radius of the decay
    vtx[0] = rdec * TMath::Cos(phi);
    vtx[1] = rdec * TMath::Sin(phi);
    vtx[2] = rdec * pz / pt;
    parent.SetPxPyPzE(pt * TMath::Cos(phi), pt * TMath::Sin(phi), pz, en);
    int nd = dtMass.size();
    genPHS.SetDecay(parent, nd, dtMass.data());
    genPHS.Generate();
    vctr.clear();
    float p[4];
    for (int i = 0; i < nd; i++) {
      auto* dt = genPHS.GetDecay(i);
      if (dt->Pt() < 0.05) {
        accept = false;
        break;
      }
      dt->GetXYZT(p);
      float s, c, x;
      std::array<float, 5> params;
      o2::math_utils::sincos(dt->Phi(), s, c);
      o2::math_utils::rotateZInv(vtx[0], vtx[1], x, params[0], s, c);

      params[1] = vtx[2];
      params[2] = 0.; // since alpha = phi
      params[3] = 1. / TMath::Tan(dt->Theta());
      params[4] = (i % 2 ? -1. : 1.) / dt->Pt();
      covm[14] = errQPT * errQPT * params[4] * params[4];
      //
      // randomize
      float r1, r2;
      gRandom->Rannor(r1, r2);
      params[0] += r1 * errYZ;
      params[1] += r2 * errYZ;
      gRandom->Rannor(r1, r2);
      params[2] += r1 * errSlp;
      params[3] += r2 * errSlp;
      params[4] *= gRandom->Gaus(1., errQPT);
      if (forceQ[i] == 0) {
        params[4] = 0.; // impose straight track
      }
      auto& trc = vctr.emplace_back(x, dt->Phi(), params, covm);
      float rad = forceQ[i] == 0 ? 600. : TMath::Abs(1. / trc.getCurvature(bz));
      if (!trc.propagateTo(trc.getX() + (gRandom->Rndm() - 0.5) * rad * 0.05, bz) ||
          !trc.rotate(trc.getAlpha() + (gRandom->Rndm() - 0.5) * 0.2)) {
        LOGP(error, "Failed to randomize ");
        trc.print();
      }
    }
  } while (!accept);

  return parent;
}

static constexpr int NFitStatus{15};
static_assert(NFitStatus == o2::vertexing::DCAFitter2::NStatusesDefined, "update the FitStatusNames");
using FitStatusArray = std::array<std::array<int, 3>, NFitStatus>;
static constexpr const char* FitStatusNames[NFitStatus] = {
  "None", "Converged", "MaxIter", "NoCrossing", "RejRadius", "RejTrackX", "RejTrackRoughZ", "RejChi2Max",
  "FailProp", "FailInvConv", "FailInvWeight", "FailInv2ndDeriv", "FailCorrTracks", "FailCloserAlt", "FailCollinear"};
inline void printStat(const FitStatusArray& a)
{
  LOGP(info, "FitStatus summary      : ....A / ..AWD / ...WD (A=abs.dist;AWD=abs.wghPCA.dist;WD=wgh.dist)");
  for (int i{0}; i < NFitStatus; ++i) {
    LOGP(info, "{:2d}={:20s}: {:5d} / {:5d} / {:5d}", i, FitStatusNames[i], a[i][0], a[i][1], a[i][2]);
  }
  BOOST_CHECK(a[0][0] == 0); // ensure coverage of all possible states
  BOOST_CHECK(a[0][1] == 0);
  BOOST_CHECK(a[0][2] == 0);
}

BOOST_AUTO_TEST_CASE(DCAFitterNProngs)
{
  constexpr bool oldMode = false; // if true, use the old mode of DCAFitterN, which is less correct but faster
  constexpr int NTest = 10000;
  o2::utils::TreeStreamRedirector outStream("dcafitterNTest.root");

  TGenPhaseSpace genPHS;
  constexpr double ele = 0.00051;
  constexpr double gamma = 2 * ele + 1e-6;
  constexpr double pion = 0.13957;
  constexpr double k0 = 0.49761;
  constexpr double kch = 0.49368;
  constexpr double dch = 1.86965;
  std::vector<double> gammadec = {ele, ele};
  std::vector<double> k0dec = {pion, pion};
  std::vector<double> dchdec = {pion, kch, pion};
  std::vector<o2::track::TrackParCov> vctracks;
  FitStatusArray fitstat;
  Vec3D vtxGen;

  double bz = 5.0;
  // 2 prongs vertices
  {
    LOG(info) << "\n\nProcessing 2-prong Helix - Helix case";
    std::vector<int> forceQ{1, 1};
    std::memset(fitstat.data(), 0, sizeof(fitstat));

    o2::vertexing::DCAFitterN<2> ft; // 2 prong fitter
    ft.setOldMode(oldMode);          // use the old mode of DCAFitterN
    ft.setBz(bz);
    ft.setPropagateToPCA(true);  // After finding the vertex, propagate tracks to the DCA. This is default anyway
    ft.setMaxR(200);             // do not consider V0 seeds with 2D circles crossing above this R. This is default anyway
    ft.setMaxDZIni(4);           // do not consider V0 seeds with tracks Z-distance exceeding this. This is default anyway
    ft.setMaxDXYIni(4);          // do not consider V0 seeds with tracks XY-distance exceeding this. This is default anyway
    ft.setMinParamChange(1e-3);  // stop iterations if max correction is below this value. This is default anyway
    ft.setMinRelChi2Change(0.9); // stop iterations if chi2 improves by less that this factor

    std::string treeName2A = "pr2a", treeName2AW = "pr2aw", treeName2W = "pr2w";
    TStopwatch swA, swAW, swW;
    int nfoundA = 0, nfoundAW = 0, nfoundW = 0;
    double meanDA = 0, meanDAW = 0, meanDW = 0;
    swA.Stop();
    swAW.Stop();
    swW.Stop();
    for (int iev = 0; iev < NTest; iev++) {
      auto genParent = generate(vtxGen, vctracks, bz, genPHS, k0, k0dec, forceQ);

      ft.setUseAbsDCA(true);
      swA.Start(false);
      int ncA = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swA.Stop();
      LOG(debug) << "fit abs.dist " << iev << " NC: " << ncA << " Chi2: " << (ncA ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncA) {
        auto minD = checkResults(outStream, treeName2A, ft, vtxGen, genParent, k0dec);
        meanDA += minD;
        nfoundA++;
      }
      ++fitstat[ft.getFitStatus()][0];

      ft.setUseAbsDCA(true);
      ft.setWeightedFinalPCA(true);
      swAW.Start(false);
      int ncAW = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swAW.Stop();
      LOG(debug) << "fit abs.dist with final weighted DCA " << iev << " NC: " << ncAW << " Chi2: " << (ncAW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncAW) {
        auto minD = checkResults(outStream, treeName2AW, ft, vtxGen, genParent, k0dec);
        meanDAW += minD;
        nfoundAW++;
      }
      ++fitstat[ft.getFitStatus()][1];

      ft.setUseAbsDCA(false);
      ft.setWeightedFinalPCA(false);
      swW.Start(false);
      int ncW = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swW.Stop();
      LOG(debug) << "fit wgh.dist " << iev << " NC: " << ncW << " Chi2: " << (ncW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncW) {
        auto minD = checkResults(outStream, treeName2W, ft, vtxGen, genParent, k0dec);
        meanDW += minD;
        nfoundW++;
      }
      ++fitstat[ft.getFitStatus()][2];
    }
    // ft.print();
    meanDA /= nfoundA ? nfoundA : 1;
    meanDAW /= nfoundAW ? nfoundAW : 1;
    meanDW /= nfoundW ? nfoundW : 1;
    LOG(info) << "Processed " << NTest << " 2-prong vertices Helix : Helix";
    LOG(info) << "2-prongs with abs.dist minization: eff= " << float(nfoundA) / NTest
              << " mean.dist to truth: " << meanDA << " CPU time: " << swA.CpuTime() * 1000 << " ms";
    LOG(info) << "2-prongs with abs.dist but wghPCA: eff= " << float(nfoundAW) / NTest
              << " mean.dist to truth: " << meanDAW << " CPU time: " << swAW.CpuTime() * 1000 << " ms";
    LOG(info) << "2-prongs with wgh.dist minization: eff= " << float(nfoundW) / NTest
              << " mean.dist to truth: " << meanDW << " CPU time: " << swW.CpuTime() * 1000 << " ms";
    printStat(fitstat);
    BOOST_CHECK(nfoundA > 0.99 * NTest);
    BOOST_CHECK(nfoundAW > 0.99 * NTest);
    BOOST_CHECK(nfoundW > 0.99 * NTest);
    BOOST_CHECK(meanDA < 0.1);
    BOOST_CHECK(meanDAW < 0.1);
    BOOST_CHECK(meanDW < 0.1);
    ft.print();
  }

  // 2 prongs vertices with collinear tracks (gamma conversion)
  {
    LOG(info) << "\n\nProcessing 2-prong Helix - Helix case gamma conversion";
    std::vector<int> forceQ{1, 1};
    std::memset(fitstat.data(), 0, sizeof(fitstat));

    o2::vertexing::DCAFitterN<2> ft; // 2 prong fitter
    ft.setOldMode(oldMode);          // use the old mode of DCAFitterN
    ft.setBz(bz);
    ft.setPropagateToPCA(true);  // After finding the vertex, propagate tracks to the DCA. This is default anyway
    ft.setMaxR(200);             // do not consider V0 seeds with 2D circles crossing above this R. This is default anyway
    ft.setMaxDZIni(4);           // do not consider V0 seeds with tracks Z-distance exceeding this. This is default anyway
    ft.setMaxDXYIni(4);          // do not consider V0 seeds with tracks XY-distance exceeding this. This is default anyway
    ft.setMinParamChange(1e-3);  // stop iterations if max correction is below this value. This is default anyway
    ft.setMinRelChi2Change(0.9); // stop iterations if chi2 improves by less that this factor
    ft.setMaxChi2();
    ft.setCollinearMode(99); // invalid int value must fall back to CollinearSeed
    BOOST_CHECK(ft.getCollinearMode() == o2::vertexing::DCAFitterN<2>::CollinearSeed);
    ft.setCollinearMode(int(o2::vertexing::DCAFitterN<2>::CollinearPenalty));
    BOOST_CHECK(ft.getCollinearMode() == o2::vertexing::DCAFitterN<2>::CollinearPenalty);
    ft.setCollinearMode(o2::vertexing::DCAFitterN<2>::CollinearSeed);

    std::string treeName2A = "gpr2a", treeName2AW = "gpr2aw", treeName2W = "gpr2w";
    TStopwatch swA, swAW, swW;
    int nfoundA = 0, nfoundAW = 0, nfoundW = 0;
    double meanDA = 0, meanDAW = 0, meanDW = 0;
    swA.Stop();
    swAW.Stop();
    swW.Stop();
    for (int iev = 0; iev < NTest; iev++) {
      auto genParent = generate(vtxGen, vctracks, bz, genPHS, gamma, gammadec, forceQ);

      ft.setUseAbsDCA(true);
      swA.Start(false);
      int ncA = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swA.Stop();
      LOG(debug) << "fit abs.dist " << iev << " NC: " << ncA << " Chi2: " << (ncA ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncA) {
        auto minD = checkResults(outStream, treeName2A, ft, vtxGen, genParent, gammadec);
        meanDA += minD;
        nfoundA++;
      }
      ++fitstat[ft.getFitStatus()][0];

      ft.setUseAbsDCA(true);
      ft.setWeightedFinalPCA(true);
      swAW.Start(false);
      int ncAW = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swAW.Stop();
      LOG(debug) << "fit abs.dist with final weighted DCA " << iev << " NC: " << ncAW << " Chi2: " << (ncAW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncAW) {
        auto minD = checkResults(outStream, treeName2AW, ft, vtxGen, genParent, gammadec);
        meanDAW += minD;
        nfoundAW++;
      }
      ++fitstat[ft.getFitStatus()][1];

      ft.setUseAbsDCA(false);
      ft.setWeightedFinalPCA(false);
      swW.Start(false);
      int ncW = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swW.Stop();
      LOG(debug) << "fit wgh.dist " << iev << " NC: " << ncW << " Chi2: " << (ncW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncW) {
        auto minD = checkResults(outStream, treeName2W, ft, vtxGen, genParent, gammadec);
        meanDW += minD;
        nfoundW++;
      }
      ++fitstat[ft.getFitStatus()][2];
    }
    // ft.print();
    meanDA /= nfoundA ? nfoundA : 1;
    meanDAW /= nfoundAW ? nfoundAW : 1;
    meanDW /= nfoundW ? nfoundW : 1;
    LOG(info) << "Processed " << NTest << " 2-prong vertices Helix : Helix from gamma conversion";
    LOG(info) << "2-prongs with abs.dist minization: eff= " << float(nfoundA) / NTest
              << " mean.dist to truth: " << meanDA << " CPU time: " << swA.CpuTime() * 1000 << " ms";
    LOG(info) << "2-prongs with abs.dist but wghPCA: eff= " << float(nfoundAW) / NTest
              << " mean.dist to truth: " << meanDAW << " CPU time: " << swAW.CpuTime() * 1000 << " ms";
    LOG(info) << "2-prongs with wgh.dist minization: eff= " << float(nfoundW) / NTest
              << " mean.dist to truth: " << meanDW << " CPU time: " << swW.CpuTime() * 1000 << " ms";
    printStat(fitstat);
    BOOST_CHECK(nfoundA > 0.99 * NTest);
    BOOST_CHECK(nfoundAW > 0.99 * NTest);
    BOOST_CHECK(nfoundW > 0.99 * NTest);
    BOOST_CHECK(meanDA < 2.1);
    BOOST_CHECK(meanDAW < 2.1);
    BOOST_CHECK(meanDW < 2.1);
    ft.print();
  }

  // 2 prongs vertices with collinear tracks (gamma conversion): comparison of the collinear modes
  {
    LOG(info) << "\n\nProcessing 2-prong Helix - Helix case gamma conversion: collinear modes Seed / Penalty / Constrained";
    using FT = o2::vertexing::DCAFitterN<2>;
    std::vector<int> forceQ{1, 1};
    o2::vertexing::DCAFitterN<2> ft; // 2 prong fitter
    ft.setOldMode(oldMode);
    ft.setBz(bz);
    ft.setPropagateToPCA(true);
    ft.setMaxR(200);
    ft.setMaxDZIni(4);
    ft.setMaxDXYIni(4);
    ft.setMinParamChange(1e-3);
    ft.setMinRelChi2Change(0.9);
    ft.setMaxChi2();

    struct Conf {
      const char* name;
      FT::CollinearMode mode;
      bool absDCA;
    };
    constexpr int NConf = 5;
    const Conf confs[NConf] = {{"gcSeedW", FT::CollinearSeed, false},
                               {"gcPenA", FT::CollinearPenalty, true},
                               {"gcPenW", FT::CollinearPenalty, false},
                               {"gcCons", FT::CollinearConstrained, false},
                               {"gcConsOpt", FT::CollinearConstrainedOpt, false}};
    std::array<std::array<int, NConf>, NFitStatus> stat{};
    std::array<int, NConf> nfound{};
    std::array<double, NConf> meanD{}, pullU2{}, chi2Sum{};
    std::array<TStopwatch, NConf> sw;
    for (auto& s : sw) {
      s.Stop();
    }
    int nBadModeUsed = 0;
    // refit (setRefitWithMatCorr) delayed to an explicit propagateTracksToVertex call after resetting the settings, as in the
    // SVertexer: it must be done with the mode and chi2 cut of the process call and w/o the seeding DZ cut, hence reproduce the
    // vertex of the Constrained fit although the reset settings would reject all candidates
    auto ftR = ft;
    ftR.setPropagateToPCA(false);
    ftR.setRefitWithMatCorr(true);
    int nRefit = 0, nBadRefit = 0;
    for (int iev = 0; iev < NTest; iev++) {
      auto genParent = generate(vtxGen, vctracks, bz, genPHS, gamma, gammadec, forceQ);
      ftR.setCollinearMode(FT::CollinearConstrained);
      ftR.setUseAbsDCA(false);
      if (ftR.process(vctracks[0], vctracks[1])) {
        const auto pcaFit = ftR.getPCACandidate();
        ftR.setCollinearMode(FT::CollinearOff);
        ftR.setMaxChi2(1e-6);
        ftR.setMaxDZIni(1e-6);
        nRefit++;
        if (!ftR.propagateTracksToVertex() || ftR.getCollinearModeUsed() != FT::CollinearConstrained ||
            std::sqrt(ROOT::Math::Mag2(ftR.getPCACandidate() - pcaFit)) > 0.01) {
          nBadRefit++;
        }
        ftR.setMaxChi2();
        ftR.setMaxDZIni(4);
      }
      Vec3D u{genParent.Px(), genParent.Py(), genParent.Pz()}; // flight direction
      u /= std::sqrt(ROOT::Math::Dot(u, u));
      for (int ic = 0; ic < NConf; ic++) {
        ft.setCollinearMode(confs[ic].mode);
        ft.setUseAbsDCA(confs[ic].absDCA);
        ft.setWeightedFinalPCA(confs[ic].absDCA);
        sw[ic].Start(false);
        int nc = ft.process(vctracks[0], vctracks[1]);
        sw[ic].Stop();
        ++stat[ft.getFitStatus()][ic];
        // reset the mode right after the fit, as done in the SVertexer: the candidate must keep the mode it was fitted with
        ft.setCollinearMode(o2::vertexing::DCAFitterN<2>::CollinearOff);
        if (!nc) {
          continue;
        }
        if (ft.getCollinearModeUsed() != confs[ic].mode) {
          nBadModeUsed++;
        }
        std::string tname = confs[ic].name;
        meanD[ic] += checkResults(outStream, tname, ft, vtxGen, genParent, gammadec);
        nfound[ic]++;
        chi2Sum[ic] += ft.getChi2AtPCACandidate();
        auto df = vtxGen - ft.getPCACandidate();
        auto cov = ft.calcPCACovMatrix();
        const double sig2U = ROOT::Math::Similarity(u, cov);
        const double pull = sig2U > 0. ? ROOT::Math::Dot(df, u) / std::sqrt(sig2U) : 0.;
        pullU2[ic] += pull * pull;
      }
    }
    LOGP(info, "Processed {} 2-prong vertices from gamma conversion", NTest);
    for (int ic = 0; ic < NConf; ic++) {
      const int nf = nfound[ic] ? nfound[ic] : 1;
      meanD[ic] /= nf;
      LOGP(info, "{:8s}: eff= {:.4f} mean.dist to truth: {:.4f} RMS of pull along flight: {:.3f} <chi2/NProngs>: {:.3f} CPU time: {:.1f} ms",
           confs[ic].name, float(nfound[ic]) / NTest, meanD[ic], std::sqrt(pullU2[ic] / nf), chi2Sum[ic] / nf, sw[ic].CpuTime() * 1000);
    }
    LOGP(info, "FitStatus summary      : {:>9s} / {:>9s} / {:>9s} / {:>9s} / {:>9s}", confs[0].name, confs[1].name, confs[2].name, confs[3].name, confs[4].name);
    for (int i{0}; i < NFitStatus; ++i) {
      LOGP(info, "{:2d}={:20s}: {:9d} / {:9d} / {:9d} / {:9d} / {:9d}", i, FitStatusNames[i], stat[i][0], stat[i][1], stat[i][2], stat[i][3], stat[i][4]);
    }
    LOGP(info, "Delayed refit of Constrained candidates after the mode reset: {} of {} differ from the original fit", nBadRefit, nRefit);
    BOOST_CHECK(nBadModeUsed == 0);
    BOOST_CHECK(nBadRefit < 0.01 * nRefit);
    for (int ic = 0; ic < NConf; ic++) {
      BOOST_CHECK(stat[0][ic] == 0);
      BOOST_CHECK(nfound[ic] > 0.99 * NTest);
      BOOST_CHECK(meanD[ic] < 2.1);
    }
    ft.print();
  }

  // 2 prongs vertices with one of charges set to 0: Helix : Line
  {
    std::vector<int> forceQ{1, 1};
    LOG(info) << "\n\nProcessing 2-prong Helix - Line case";
    std::memset(fitstat.data(), 0, sizeof(fitstat));

    o2::vertexing::DCAFitterN<2> ft; // 2 prong fitter
    ft.setOldMode(oldMode);          // use the old mode of DCAFitterN
    ft.setBz(bz);
    ft.setPropagateToPCA(true);  // After finding the vertex, propagate tracks to the DCA. This is default anyway
    ft.setMaxR(200);             // do not consider V0 seeds with 2D circles crossing above this R. This is default anyway
    ft.setMaxDZIni(4);           // do not consider V0 seeds with tracks Z-distance exceeding this. This is default anyway
    ft.setMinParamChange(1e-3);  // stop iterations if max correction is below this value. This is default anyway
    ft.setMinRelChi2Change(0.9); // stop iterations if chi2 improves by less that this factor

    std::string treeName2A = "pr2aHL", treeName2AW = "pr2awHL", treeName2W = "pr2wHL";
    TStopwatch swA, swAW, swW;
    int nfoundA = 0, nfoundAW = 0, nfoundW = 0;
    double meanDA = 0, meanDAW = 0, meanDW = 0;
    swA.Stop();
    swAW.Stop();
    swW.Stop();
    for (int iev = 0; iev < NTest; iev++) {
      forceQ[iev % 2] = 1;
      forceQ[1 - iev % 2] = 0;
      auto genParent = generate(vtxGen, vctracks, bz, genPHS, k0, k0dec, forceQ);

      ft.setUseAbsDCA(true);
      swA.Start(false);
      int ncA = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swA.Stop();
      LOG(debug) << "fit abs.dist with final weighted DCA " << iev << " NC: " << ncA << " Chi2: " << (ncA ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncA) {
        auto minD = checkResults(outStream, treeName2A, ft, vtxGen, genParent, k0dec);
        meanDA += minD;
        nfoundA++;
      }
      ++fitstat[ft.getFitStatus()][0];

      ft.setUseAbsDCA(true);
      ft.setWeightedFinalPCA(true);
      swAW.Start(false);
      int ncAW = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swAW.Stop();
      LOG(debug) << "fit abs.dist  " << iev << " NC: " << ncAW << " Chi2: " << (ncAW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncAW) {
        auto minD = checkResults(outStream, treeName2AW, ft, vtxGen, genParent, k0dec);
        meanDAW += minD;
        nfoundAW++;
      }
      ++fitstat[ft.getFitStatus()][1];

      ft.setUseAbsDCA(false);
      ft.setWeightedFinalPCA(false);
      swW.Start(false);
      int ncW = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swW.Stop();
      LOG(debug) << "fit wgh.dist " << iev << " NC: " << ncW << " Chi2: " << (ncW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncW) {
        auto minD = checkResults(outStream, treeName2W, ft, vtxGen, genParent, k0dec);
        meanDW += minD;
        nfoundW++;
      }
      ++fitstat[ft.getFitStatus()][2];
    }
    // ft.print();
    meanDA /= nfoundA ? nfoundA : 1;
    meanDAW /= nfoundAW ? nfoundAW : 1;
    meanDW /= nfoundW ? nfoundW : 1;
    LOG(info) << "Processed " << NTest << " 2-prong vertices: Helix : Line";
    LOG(info) << "2-prongs with abs.dist minization: eff= " << float(nfoundA) / NTest
              << " mean.dist to truth: " << meanDA << " CPU time: " << swA.CpuTime() * 1000 << " ms";
    LOG(info) << "2-prongs with abs.dist but wghPCA: eff= " << float(nfoundAW) / NTest
              << " mean.dist to truth: " << meanDAW << " CPU time: " << swAW.CpuTime() * 1000 << " ms";
    LOG(info) << "2-prongs with wgh.dist minization: eff= " << float(nfoundW) / NTest
              << " mean.dist to truth: " << meanDW << " CPU time: " << swW.CpuTime() * 1000 << " ms";
    printStat(fitstat);
    BOOST_CHECK(nfoundA > 0.99 * NTest);
    BOOST_CHECK(nfoundAW > 0.99 * NTest);
    BOOST_CHECK(nfoundW > 0.99 * NTest);
    BOOST_CHECK(meanDA < 0.1);
    BOOST_CHECK(meanDAW < 0.1);
    BOOST_CHECK(meanDW < 0.1);
    ft.print();
  }

  // 2 prongs vertices with both of charges set to 0: Line : Line
  {
    std::vector<int> forceQ{0, 0};
    LOG(info) << "\n\nProcessing 2-prong Line - Line case";
    std::memset(fitstat.data(), 0, sizeof(fitstat));

    o2::vertexing::DCAFitterN<2> ft; // 2 prong fitter
    ft.setOldMode(oldMode);          // use the old mode of DCAFitterN
    ft.setBz(bz);
    ft.setPropagateToPCA(true);  // After finding the vertex, propagate tracks to the DCA. This is default anyway
    ft.setMaxR(200);             // do not consider V0 seeds with 2D circles crossing above this R. This is default anyway
    ft.setMaxDZIni(4);           // do not consider V0 seeds with tracks Z-distance exceeding this. This is default anyway
    ft.setMinParamChange(1e-3);  // stop iterations if max correction is below this value. This is default anyway
    ft.setMinRelChi2Change(0.9); // stop iterations if chi2 improves by less that this factor

    std::string treeName2A = "pr2aLL", treeName2AW = "pr2awLL", treeName2W = "pr2wLL";
    TStopwatch swA, swAW, swW;
    int nfoundA = 0, nfoundAW = 0, nfoundW = 0;
    double meanDA = 0, meanDAW = 0, meanDW = 0;
    swA.Stop();
    swAW.Stop();
    swW.Stop();
    for (int iev = 0; iev < NTest; iev++) {
      forceQ[0] = forceQ[1] = 0;
      auto genParent = generate(vtxGen, vctracks, bz, genPHS, k0, k0dec, forceQ);

      ft.setUseAbsDCA(true);
      swA.Start(false);
      int ncA = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swA.Stop();
      LOG(debug) << "fit abs.dist " << iev << " NC: " << ncA << " Chi2: " << (ncA ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncA) {
        auto minD = checkResults(outStream, treeName2A, ft, vtxGen, genParent, k0dec);
        meanDA += minD;
        nfoundA++;
      }
      ++fitstat[ft.getFitStatus()][0];

      ft.setUseAbsDCA(true);
      ft.setWeightedFinalPCA(true);
      swAW.Start(false);
      int ncAW = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swAW.Stop();
      LOG(debug) << "fit abs.dist " << iev << " NC: " << ncAW << " Chi2: " << (ncAW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncAW) {
        auto minD = checkResults(outStream, treeName2AW, ft, vtxGen, genParent, k0dec);
        meanDAW += minD;
        nfoundAW++;
      }
      ++fitstat[ft.getFitStatus()][1];

      ft.setUseAbsDCA(false);
      ft.setWeightedFinalPCA(false);
      swW.Start(false);
      int ncW = ft.process(vctracks[0], vctracks[1]); // HERE WE FIT THE VERTICES
      swW.Stop();
      LOG(debug) << "fit wgh.dist " << iev << " NC: " << ncW << " Chi2: " << (ncW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncW) {
        auto minD = checkResults(outStream, treeName2W, ft, vtxGen, genParent, k0dec);
        meanDW += minD;
        nfoundW++;
      }
      ++fitstat[ft.getFitStatus()][2];
    }
    // ft.print();
    meanDA /= nfoundA ? nfoundA : 1;
    meanDAW /= nfoundAW ? nfoundAW : 1;
    meanDW /= nfoundW ? nfoundW : 1;
    LOG(info) << "Processed " << NTest << " 2-prong vertices: Line : Line";
    LOG(info) << "2-prongs with abs.dist minization: eff= " << float(nfoundA) / NTest
              << " mean.dist to truth: " << meanDA << " CPU time: " << swA.CpuTime() * 1000 << " ms";
    LOG(info) << "2-prongs with abs.dist but wghPCA: eff= " << float(nfoundAW) / NTest
              << " mean.dist to truth: " << meanDAW << " CPU time: " << swAW.CpuTime() * 1000 << " ms";
    LOG(info) << "2-prongs with wgh.dist minization: eff= " << float(nfoundW) / NTest
              << " mean.dist to truth: " << meanDW << " CPU time: " << swW.CpuTime() * 1000 << " ms";
    printStat(fitstat);
    BOOST_CHECK(nfoundA > 0.99 * NTest);
    BOOST_CHECK(nfoundAW > 0.99 * NTest);
    BOOST_CHECK(nfoundW > 0.99 * NTest);
    BOOST_CHECK(meanDA < 0.1);
    BOOST_CHECK(meanDAW < 0.1);
    BOOST_CHECK(meanDW < 0.1);
    ft.print();
  }

  // 3 prongs vertices
  {
    LOG(info) << "\n\nProcessing 3-prong vertices";
    std::vector<int> forceQ{1, 1, 1};
    std::memset(fitstat.data(), 0, sizeof(fitstat));

    o2::vertexing::DCAFitterN<3> ft; // 3 prong fitter
    ft.setOldMode(oldMode);          // use the old mode of DCAFitterN
    ft.setBz(bz);
    ft.setPropagateToPCA(true);  // After finding the vertex, propagate tracks to the DCA. This is default anyway
    ft.setMaxR(200);             // do not consider V0 seeds with 2D circles crossing above this R. This is default anyway
    ft.setMaxDZIni(4);           // do not consider V0 seeds with tracks Z-distance exceeding this. This is default anyway
    ft.setMinParamChange(1e-3);  // stop iterations if max correction is below this value. This is default anyway
    ft.setMinRelChi2Change(0.9); // stop iterations if chi2 improves by less that this factor

    std::string treeName3A = "pr3a", treeName3AW = "pr3aw", treeName3W = "pr3w";
    TStopwatch swA, swAW, swW;
    int nfoundA = 0, nfoundAW = 0, nfoundW = 0;
    double meanDA = 0, meanDAW = 0, meanDW = 0;
    swA.Stop();
    swAW.Stop();
    swW.Stop();
    for (int iev = 0; iev < NTest; iev++) {
      auto genParent = generate(vtxGen, vctracks, bz, genPHS, dch, dchdec, forceQ);

      ft.setUseAbsDCA(true);
      swA.Start(false);
      int ncA = ft.process(vctracks[0], vctracks[1], vctracks[2]); // HERE WE FIT THE VERTICES
      swA.Stop();
      LOG(debug) << "fit abs.dist " << iev << " NC: " << ncA << " Chi2: " << (ncA ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncA) {
        auto minD = checkResults(outStream, treeName3A, ft, vtxGen, genParent, dchdec);
        meanDA += minD;
        nfoundA++;
      }
      ++fitstat[ft.getFitStatus()][0];

      ft.setUseAbsDCA(true);
      ft.setWeightedFinalPCA(true);
      swAW.Start(false);
      int ncAW = ft.process(vctracks[0], vctracks[1], vctracks[2]); // HERE WE FIT THE VERTICES
      swAW.Stop();
      LOG(debug) << "fit abs.dist " << iev << " NC: " << ncAW << " Chi2: " << (ncAW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncAW) {
        auto minD = checkResults(outStream, treeName3AW, ft, vtxGen, genParent, dchdec);
        meanDAW += minD;
        nfoundAW++;
      }
      ++fitstat[ft.getFitStatus()][1];

      ft.setUseAbsDCA(false);
      ft.setWeightedFinalPCA(false);
      swW.Start(false);
      int ncW = ft.process(vctracks[0], vctracks[1], vctracks[2]); // HERE WE FIT THE VERTICES
      swW.Stop();
      LOG(debug) << "fit wgh.dist " << iev << " NC: " << ncW << " Chi2: " << (ncW ? ft.getChi2AtPCACandidate(0) : -1);
      if (ncW) {
        auto minD = checkResults(outStream, treeName3W, ft, vtxGen, genParent, dchdec);
        meanDW += minD;
        nfoundW++;
      }
      ++fitstat[ft.getFitStatus()][2];
    }
    // ft.print();
    meanDA /= nfoundA ? nfoundA : 1;
    meanDAW /= nfoundAW ? nfoundAW : 1;
    meanDW /= nfoundW ? nfoundW : 1;
    LOG(info) << "Processed " << NTest << " 3-prong vertices";
    LOG(info) << "3-prongs with abs.dist minization: eff= " << float(nfoundA) / NTest
              << " mean.dist to truth: " << meanDA << " CPU time: " << swA.CpuTime() * 1000 << " ms";
    LOG(info) << "3-prongs with abs.dist but wghPCA: eff= " << float(nfoundAW) / NTest
              << " mean.dist to truth: " << meanDAW << " CPU time: " << swAW.CpuTime() * 1000 << " ms";
    LOG(info) << "3-prongs with wgh.dist minization: eff= " << float(nfoundW) / NTest
              << " mean.dist to truth: " << meanDW << " CPU time: " << swW.CpuTime() * 1000 << " ms";
    printStat(fitstat);
    BOOST_CHECK(nfoundA > 0.99 * NTest);
    BOOST_CHECK(nfoundAW > 0.99 * NTest);
    BOOST_CHECK(nfoundW > 0.99 * NTest);
    BOOST_CHECK(meanDA < 0.1);
    BOOST_CHECK(meanDAW < 0.1);
    BOOST_CHECK(meanDW < 0.1);
    ft.print();
  }
  outStream.Close();
}

} // namespace vertexing
} // namespace o2

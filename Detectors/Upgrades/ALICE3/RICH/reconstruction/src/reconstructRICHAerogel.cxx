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
#include "RICHReconstruction/RootIO.h"
#include "RICHReconstruction/ForeignTruth.h"
#include "RICHReconstruction/ReadoutCalibration.h"
#include "RICHBase/ResolutionTable.h"
#include "DataFormatsRICH/Cluster.h"
#include "RICHBase/DigitizationGeometry.h"
#include "RICHBase/Segmentation.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"
#include "SimulationDataFormat/MCTrack.h"
#include <TGeoManager.h>
#include <TGeoArb8.h>
#include <TGeoVolume.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TNamed.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <tuple>
#include <set>
#include <sstream>
#include <iomanip>
#include <vector>
using namespace o2::rich;
using namespace o2::rich::reco;
using Truth = o2::dataformats::MCTruthContainer<o2::MCCompLabel>;
namespace
{
constexpr double speedOfLight = 29.9792458; // cm/ns
struct Options {
  fs::path dir = ".", clusters, aerogel, photo, geometry, kine, output;
  OpticalConfig optics;
  HoughConfig hough;
  bool truth = true, trueVertex = false, keepDCRInTruth = false, uniqueChannels = false;
  bool requireBothReferences = true;
  double associationSigma = 0.;
  bool houghPreselection = true;
  CoarseCuts houghCoarse, mlEnvelope{100., 30., 3.};
  double houghMaxAngle = .280, houghTimeNSigma = 3.;
  std::string angularFile;
  Long64_t maxEvents = 0;
};
void help() { std::cout << R"(Usage: o2-rich-reconstruct-aerogel [options]
  --input-dir DIR             Input directory (default .)
  --clusters FILE             Default DIR/o2sim_clustersRCH.root
  --aerogel-tracks FILE       Default DIR/o2sim_RCHTracksAerogel.root
  --photoplane-tracks FILE    Default DIR/o2sim_RCHTracksPhotoPlane.root
  --require-both-references   true|false  Default true
  --geometry FILE             Default DIR/o2sim_geometry.root
  --kine FILE                 Default DIR/o2sim_Kine.root
  --output FILE               Default DIR/o2sim_recoRCH_aerogel.root (no overwrite)
  --association truth|geometric   Default truth (direct Cherenkov ancestry in same aerogel tile)
  --keep-dcr-in-truth          Include pure dark pulses in truth mode (midplane only)
  --hough-unique-channels      Use at most one compatible pulse per SiPM in Hough
  --emission midpoint|true    Default midpoint (true requires truth association and one matching photon)
  --single-photon-resolution-mrad N  Default 5 (not additional smearing)
  --single-photon-resolution-file FILE (ring [tile] sigma_rad)
  --association-nsigma N      Geometric mode only; 0 disables mass-hypothesis angular gate (default 0)
  --hough-preselection true|false  Default true; false restores original candidate selection
  --hough-coarse-xy-cm N      Default 100 (each transverse coordinate; 0 off)
  --hough-coarse-z-cm N       Default 50 (directional toward centre; 0 off)
  --hough-coarse-time-ns N    Default 3 (raw hit minus track time; 0 off)
  --hough-max-angle-mrad N    Default 280 (0 off)
  --hough-time-nsigma N       Default 3 (SPTR and track sigma in quadrature; 0 off)
  --ml-envelope-xy-cm N       Default 100 (0 unlimited)
  --ml-envelope-z-cm N        Default 30 (0 unlimited)
  --ml-envelope-time-ns N     Default 3 (0 unlimited)
  --hough-width-sigma N       Default 4 (full window width)
  --hough-step-mrad N         Default 1
  --hough-min-mrad N          Default 40 (lower-edge scan)
  --hough-max-mrad N          Default 240 (exclusive upper bound on lower edge)
  --n-aerogel N               Default 1.03; must match simulation effective index
  --n-gas N                   Default 1.0006; must match simulation effective index
  --n-resin N                 Default 1.41 (resin and active Si in current simulation)
  --max-events N              Default 0 (all), first N events otherwise
DCR and pile-up are supplied by digitization; PID features are extracted separately.
)"; }
Options parse(int argc, char** argv)
{
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() {
      require(i + 1 < argc, "Missing value for " + a);
      return std::string(argv[++i]);
    };
    auto num = [&]() {
      auto s = val();
      size_t used = 0;
      double x = std::stod(s, &used);
      require(used == s.size() && std::isfinite(x), "Invalid number: " + s);
      return x;
    };
    if (a == "--input-dir") {
      o.dir = val();
    } else if (a == "--clusters") {
      o.clusters = val();
    } else if (a == "--geometry") {
      o.geometry = val();
    } else if (a == "--kine") {
      o.kine = val();
    } else if (a == "--output") {
      o.output = val();
    } else if (a == "--aerogel-tracks") {
      o.aerogel = val();
    } else if (a == "--photoplane-tracks") {
      o.photo = val();
    } else if (a == "--association") {
      auto s = val();
      require(s == "truth" || s == "geometric", "Unknown association: " + s);
      o.truth = s == "truth";
    } else if (a == "--require-both-references") {
      auto s = val();
      require(s == "true" || s == "false", "Expected true or false for both references");
      o.requireBothReferences = (s == "true");
    } else if (a == "--keep-dcr-in-truth") {
      o.keepDCRInTruth = true;
    } else if (a == "--hough-unique-channels") {
      o.uniqueChannels = true;
    } else if (a == "--emission") {
      auto s = val();
      require(s == "midpoint" || s == "true", "Unknown emission option: " + s);
      o.trueVertex = s == "true";
    } else if (a == "--hough-preselection") {
      auto s = val();
      require(s == "true" || s == "false", "Expected true or false for Hough preselection");
      o.houghPreselection = s == "true";
    } else if (a == "--hough-coarse-xy-cm") {
      o.houghCoarse.xy = num();
    } else if (a == "--hough-coarse-z-cm") {
      o.houghCoarse.z = num();
    } else if (a == "--hough-coarse-time-ns") {
      o.houghCoarse.time = num();
    } else if (a == "--hough-max-angle-mrad") {
      o.houghMaxAngle = num() / 1000.;
    } else if (a == "--hough-time-nsigma") {
      o.houghTimeNSigma = num();
    } else if (a == "--ml-envelope-xy-cm") {
      o.mlEnvelope.xy = num();
    } else if (a == "--ml-envelope-z-cm") {
      o.mlEnvelope.z = num();
    } else if (a == "--ml-envelope-time-ns") {
      o.mlEnvelope.time = num();
    } else if (a == "--single-photon-resolution-mrad") {
      o.hough.sigma = num() / 1000;
    } else if (a == "--single-photon-resolution-file") {
      o.angularFile = val();
    } else if (a == "--association-nsigma") {
      o.associationSigma = num();
    } else if (a == "--hough-width-sigma") {
      o.hough.widthSigma = num();
    } else if (a == "--hough-step-mrad") {
      o.hough.step = num() / 1000;
    } else if (a == "--hough-min-mrad") {
      o.hough.minEdge = num() / 1000;
    } else if (a == "--hough-max-mrad") {
      o.hough.maxEdge = num() / 1000;
    } else if (a == "--n-aerogel") {
      o.optics.aerogel = num();
    } else if (a == "--n-gas") {
      o.optics.gas = num();
    } else if (a == "--n-resin") {
      o.optics.resin = num();
    } else if (a == "--max-events") {
      auto s = val();
      require(!s.empty() && s.find_first_not_of("0123456789") == std::string::npos, "Invalid event limit");
      o.maxEvents = std::stoll(s);
    } else {
      throw std::runtime_error("Unknown option: " + a);
    }
  }
  require(o.houghCoarse.xy >= 0 && o.houghCoarse.z >= 0 && o.houghCoarse.time >= 0 && o.mlEnvelope.xy >= 0 && o.mlEnvelope.z >= 0 && o.mlEnvelope.time >= 0 && o.houghMaxAngle >= 0 && o.houghTimeNSigma >= 0, "Invalid Hough/ML preselection parameter");
  require(!o.trueVertex || (o.truth && !o.keepDCRInTruth), "True emission vertex requires truth association without DCR candidates");
  require(o.associationSigma >= 0 && o.optics.aerogel > 1 && o.optics.gas >= 1 && o.optics.resin >= 1, "Invalid optical or association parameters");
  (void)hough({}, o.hough);
  if (o.clusters.empty()) {
    o.clusters = o.dir / "o2sim_clustersRCH.root";
  }
  if (o.aerogel.empty()) {
    o.aerogel = o.dir / "o2sim_RCHTracksAerogel.root";
  }
  if (o.photo.empty()) {
    o.photo = o.dir / "o2sim_RCHTracksPhotoPlane.root";
  }
  if (o.geometry.empty()) {
    o.geometry = o.dir / "o2sim_geometry.root";
  }
  if (o.kine.empty()) {
    o.kine = o.dir / "o2sim_Kine.root";
  }
  if (o.output.empty()) {
    o.output = o.dir / "o2sim_recoRCH_aerogel.root";
  }
  return o;
}
struct Tile {
  TGeoHMatrix matrix;
  TGeoArb8* shape = nullptr;
  double half = 0;
  Plane face(double z) const
  {
    Vec local{0, 0, z}, origin{}, u{}, v{}, n{};
    const Vec x{1, 0, 0}, y{0, 1, 0}, zz{0, 0, 1};
    matrix.LocalToMaster(local.data(), origin.data());
    matrix.LocalToMasterVect(x.data(), u.data());
    matrix.LocalToMasterVect(y.data(), v.data());
    matrix.LocalToMasterVect(zz.data(), n.data());
    return {origin, u, v, n};
  }
  Vec local(const Vec& xyz) const
  {
    Vec out{};
    matrix.MasterToLocal(xyz.data(), out.data());
    return out;
  }
  bool contains(const Vec& xyz) const
  {
    auto l = local(xyz);
    return shape->Contains(l.data());
  }
  bool onFace(const Vec& xyz, double z) const
  {
    auto l = local(xyz);
    if (std::abs(l[2] - z) > 1e-5) {
      return false;
    }
    l[2] = std::clamp(l[2], -half + 1e-8, half - 1e-8);
    return shape->Contains(l.data());
  }
};
Tile tileAt(TGeoManager& gm, const std::string& path)
{
  require(gm.cd(path.c_str()), "Geometry path not found: " + path);
  auto* shape = dynamic_cast<TGeoArb8*>(gm.GetCurrentVolume()->GetShape());
  require(shape && shape->GetDz() > 0, "Unexpected shape: " + path);
  return {TGeoHMatrix(*gm.GetCurrentMatrix()), shape, shape->GetDz()};
}
std::string parentPath(const std::string& s)
{
  auto i = s.rfind('/');
  require(i != std::string::npos, "Invalid path: " + s);
  return s.substr(0, i);
}
void verifyMatrix(const Tile& t, const double* tr, const double* rot)
{
  for (int i = 0; i < 3; ++i) {
    require(std::abs(t.matrix.GetTranslation()[i] - tr[i]) < 1e-7, "Geometry translation differs from input metadata");
  }
  for (int i = 0; i < 9; ++i) {
    require(std::abs(t.matrix.GetRotationMatrix()[i] - rot[i]) < 1e-9, "Geometry rotation differs from input metadata");
  }
}
using TileMap = std::map<std::pair<int, int>, Tile>;
TileMap radiatorTiles(TGeoManager& gm, TFile& trackFile)
{
  auto* tree = object<TTree>(trackFile, "RCHReferenceGeometry");
  int ring = 0, tile = 0;
  double tr[3]{}, rot[9]{};
  std::string path;
  auto* ptr = &path;
  bind(tree, "ring", &ring);
  bind(tree, "tile", &tile);
  bind(tree, "translation", tr);
  bind(tree, "rotation", rot);
  bind(tree, "path", &ptr);
  TileMap result;
  for (Long64_t i = 0; i < tree->GetEntries(); ++i) {
    require(tree->GetEntry(i) > 0 && ptr, "Cannot read aerogel reference geometry");
    auto ref = tileAt(gm, *ptr);
    verifyMatrix(ref, tr, rot);
    auto rad = tileAt(gm, parentPath(*ptr));
    require(result.emplace(std::make_pair(ring, tile), rad).second, "Duplicate radiator tile");
  }
  tree->ResetBranchAddresses();
  require(!result.empty(), "No aerogel reference geometry; enable the auxiliary aerogel layer in simulation");
  return result;
}
struct Sensor {
  Tile silicon, resin;
};
std::vector<Sensor> sensorTiles(TGeoManager& gm, const DigitizationGeometry& geo, TFile& clusterFile)
{
  auto* t = object<TTree>(clusterFile, "RCHModules");
  int module = 0, ring = 0, tile = 0;
  double tr[3]{}, rot[9]{}, half = 0;
  std::string path;
  auto* ptr = &path;
  bind(t, "module", &module);
  bind(t, "ring", &ring);
  bind(t, "tile", &tile);
  bind(t, "translation", tr);
  bind(t, "rotation", rot);
  bind(t, "halfThickness", &half);
  bind(t, "path", &ptr);
  std::vector<Sensor> result;
  require(t->GetEntries() == Long64_t(geo.modules().size()), "Cluster module count differs from geometry");
  for (Long64_t i = 0; i < t->GetEntries(); ++i) {
    require(t->GetEntry(i) > 0 && ptr, "Cannot read cluster geometry");
    auto& m = geo.modules().at(i);
    require(module == i && ring == m.ring && tile == m.tile && *ptr == m.path, "Cluster module mapping differs from geometry");
    auto si = tileAt(gm, *ptr);
    verifyMatrix(si, tr, rot);
    require(std::abs(half - si.half) < 1e-8, "Silicon thickness differs");
    auto resin = tileAt(gm, parentPath(*ptr) + "/siliconeLayer_" + std::to_string(ring) + "_" + std::to_string(tile) + "_1");
    require(norm(sub(si.face(-si.half).origin, resin.face(resin.half).origin)) < 1e-6 && dot(si.face(0).normal, resin.face(0).normal) > 1 - 1e-10, "Resin and silicon are not contiguous and parallel");
    result.push_back({si, resin});
  }
  t->ResetBranchAddresses();
  return result;
}
struct TrackColumns {
  Long64_t event = 0;
  int n = 0;
  std::vector<int>*label = nullptr, *pdg = nullptr, *ring = nullptr, *tile = nullptr, *sector = nullptr, *isPrimary = nullptr;
  std::vector<double>*x = nullptr, *y = nullptr, *z = nullptr, *px = nullptr, *py = nullptr, *pz = nullptr, *p = nullptr, *eta = nullptr, *phi = nullptr, *t = nullptr, *t_true = nullptr;
  void attach(TTree* tree)
  {
    bind(tree, "event", &event);
    bind(tree, "n", &n);
#define B(name) bind(tree, #name, &name)
    B(label);
    B(pdg);
    B(ring);
    B(tile);
    B(sector);
    B(isPrimary);
    B(x);
    B(y);
    B(z);
    B(px);
    B(py);
    B(pz);
    B(p);
    B(eta);
    B(phi);
    B(t);
    B(t_true);
#undef B
  }
  void validate(Long64_t ev) const
  {
    require(event == ev && n >= 0, "Track event mismatch");
#define V(name) require(name && name->size() == size_t(n), "Invalid track vector " #name)
    V(label);
    V(pdg);
    V(ring);
    V(tile);
    V(sector);
    V(isPrimary);
    V(x);
    V(y);
    V(z);
    V(px);
    V(py);
    V(pz);
    V(p);
    V(eta);
    V(phi);
    V(t);
    V(t_true);
#undef V
  }
};
struct TrackRow {
  Long64_t event = 0;
  int label = -1, pdg = 0, isPrimary = 0, sector = -1, ring = -1, tile = -1, nCandidates = 0, nPhotons = 0, nTruthSelected = 0, nTruthAvailable = 0, nRayFailures = 0, nCoarseRejected = 0, nTruthCoarseRejected = 0, nTruthHoughCompatible = 0;
  double x = 0, y = 0, z = 0, px = 0, py = 0, pz = 0, p = 0, eta = 0, phi = 0, t = 0, t_true = 0, theta = invalidValue, rms = invalidValue, expected = invalidValue, residual = invalidValue, houghLowerEdge = invalidValue, singlePhotonSigma = 0, ringTime = invalidValue;
  std::vector<double> expectedHypotheses;
  std::vector<int> houghVotes;
  std::vector<unsigned> selectedClusters;
  void branches(TTree& tree)
  {
#define S(name, type) tree.Branch(#name, &name, #name "/" type)
    S(event, "L");
    S(label, "I");
    S(pdg, "I");
    S(isPrimary, "I");
    S(sector, "I");
    S(ring, "I");
    S(tile, "I");
    S(nCandidates, "I");
    S(nPhotons, "I");
    S(nTruthSelected, "I");
    S(nTruthAvailable, "I");
    S(nRayFailures, "I");
    S(nCoarseRejected, "I");
    S(nTruthCoarseRejected, "I");
    S(nTruthHoughCompatible, "I");
    S(x, "D");
    S(y, "D");
    S(z, "D");
    S(px, "D");
    S(py, "D");
    S(pz, "D");
    S(p, "D");
    S(eta, "D");
    S(phi, "D");
    S(t, "D");
    S(t_true, "D");
    S(theta, "D");
    S(rms, "D");
    S(expected, "D");
    S(residual, "D");
    S(houghLowerEdge, "D");
    S(singlePhotonSigma, "D");
    S(ringTime, "D");
#undef S
    tree.Branch("expectedHypotheses", &expectedHypotheses);
    tree.Branch("houghVotes", &houghVotes);
    tree.Branch("selectedClusters", &selectedClusters);
  }
};
struct PhotonRow {
  Long64_t event = 0;
  int label = -1, module = -1, truthMatches = 0, directLabels = 0, photonTrack = -1, selected = 0, angleCompatible = 0, houghCompatible = 0;
  unsigned cluster = 0, digit = 0, charge = 0;
  double x = 0, y = 0, z = 0, emX = 0, emY = 0, emZ = 0, theta = invalidValue, residual = invalidValue, time = 0, photonTime = invalidValue, timeResidual = invalidValue, emissionTime = invalidValue, photonSigmaNs = 0., timeSigmaNs = 0.;
  void branches(TTree& tree)
  {
#define S(name, type) tree.Branch(#name, &name, #name "/" type)
    S(event, "L");
    S(label, "I");
    S(module, "I");
    S(truthMatches, "I");
    S(directLabels, "I");
    S(photonTrack, "I");
    S(selected, "I");
    S(angleCompatible, "I");
    S(houghCompatible, "I");
    S(photonSigmaNs, "D");
    S(timeSigmaNs, "D");
    S(cluster, "i");
    S(digit, "i");
    S(charge, "i");
    S(x, "D");
    S(y, "D");
    S(z, "D");
    S(emX, "D");
    S(emY, "D");
    S(emZ, "D");
    S(theta, "D");
    S(residual, "D");
    S(time, "D");
    S(photonTime, "D");
    S(timeResidual, "D");
    S(emissionTime, "D");
#undef S
  }
};
int speciesIndex(int pdg)
{
  auto i = std::find(species.begin(), species.end(), std::abs(pdg));
  return i == species.end() ? -1 : int(i - species.begin());
}
struct Hist {
  TH1D candidates{"hCandidates", ";Candidates per track;Tracks", 201, -.5, 200.5};
  TH1D selected{"hSelected", ";Hough-selected clusters per track;Tracks", 201, -.5, 200.5};
  TH1D theta{"hSinglePhotonTheta", ";Reconstructed single-cluster angle [mrad];Candidates", 400, 0, 400};
  TH1D truthResidual{"hSinglePhotonTruthResidual", ";Single-cluster angle - expected [mrad];Truth-associated candidates", 400, -100, 100};
  TH1D cleanTruthResidual{"hSinglePhotonCleanTruthResidual", ";Single-cluster angle - expected [mrad];Single-label truth candidates", 400, -100, 100};
  TH1D trackResidual{"hTrackResidual", ";Hough angle - expected [mrad];Tracks", 400, -100, 100};
  TH1D trackRMS{"hTrackRMS", ";Within-ring RMS [mrad];Tracks", 200, 0, 50};
  TH1D timing{"hTimeResidual", ";Approximate photon emission time - track time [ps];Truth-associated candidates", 400, -2000, 2000};
  TH2D inclusiveTruth{"hSinglePhotonAngleVsP_All", ";Momentum [GeV/c];Truth-associated single-cluster angle [mrad]", 100, 0, 20, 300, 0, 300};
  TH2D inclusiveTrack{"hTrackAngleVsP_All", ";Momentum [GeV/c];Hough angle [mrad]", 100, 0, 20, 300, 0, 300};
  TH1D timingBackground{"hTimeResidualBackground", ";Photon emission time - track time [ps];Background candidates", 400, -2000, 2000};
  TH1D timingHTMTruth{"hTimeResidualHTMTruth", ";Photon emission time - track time [ps];HTM-compatible truth candidates", 400, -2000, 2000};
  TH1D timingHTMBackground{"hTimeResidualHTMBackground", ";Photon emission time - track time [ps];HTM-compatible background candidates", 400, -2000, 2000};
  TH1D purity{"hHoughPurity", ";Truth-associated fraction of Hough peak;Tracks", 101, -.005, 1.005};
  TH2D purityP{"hHoughPurityVsP", ";Momentum [GeV/c];Truth-associated fraction of Hough peak", 100, 0, 20, 101, -.005, 1.005};
  TH2D purityEta{"hHoughPurityVsEta", ";Track #eta;Truth-associated fraction of Hough peak", 80, -2, 2, 101, -.005, 1.005};
  std::map<std::string, std::unique_ptr<TH2D>> candidateMaps;
  void candidateMap(const std::string& base, int sp, double p, double a)
  {
    candidateMaps.at(base + "All")->Fill(p, a);
    if (sp >= 0) {
      candidateMaps.at(base + std::to_string(species[sp]))->Fill(p, a);
    }
  }
  TH1D status{"hTrackStatus", ";Reconstruction status;Tracks", 3, -.5, 2.5};
  TH2D truthVsP{"hSinglePhotonTruthResidualVsP", ";Momentum [GeV/c];Single-cluster residual [mrad]", 100, 0, 20, 200, -50, 50};
  TH2D truthVsEta{"hSinglePhotonTruthResidualVsEta", ";Track #eta;Single-cluster residual [mrad]", 80, -2, 2, 200, -50, 50};
  TH2D cleanVsP{"hSinglePhotonCleanTruthResidualVsP", ";Momentum [GeV/c];Single-label truth residual [mrad]", 100, 0, 20, 200, -50, 50};
  TH2D cleanVsEta{"hSinglePhotonCleanTruthResidualVsEta", ";Track #eta;Single-label truth residual [mrad]", 80, -2, 2, 200, -50, 50};
  TH2D trackVsP{"hTrackResidualVsP", ";Momentum [GeV/c];Track residual [mrad]", 100, 0, 20, 200, -50, 50};
  TH2D trackVsEta{"hTrackResidualVsEta", ";Track #eta;Track residual [mrad]", 80, -2, 2, 200, -50, 50};
  TH2D nVsP{"hSelectedVsP", ";Momentum [GeV/c];Hough-selected clusters", 100, 0, 20, 101, -.5, 100.5};
  std::array<std::unique_ptr<TH2D>, 5> angleVsP, singleVsP, ringResVsP;
  Hist()
  {
    for (const auto& [base, title] : std::vector<std::pair<std::string, std::string>>{{"hSinglePhotonAngleVsP_AllCandidates_", "All candidate angles"}, {"hSinglePhotonAngleVsP_Background_", "Background candidate angles"}, {"hSinglePhotonAngleVsP_HTMCompatible_", "HTM-compatible candidate angles"}, {"hSinglePhotonAngleVsP_HTMSelected_", "HTM-selected candidate angles"}, {"hSinglePhotonAngleVsP_HTMSelectedTruth_", "Truth-associated HTM-selected angles"}}) {
      for (int k = -1; k < 5; ++k) {
        auto name = base + (k < 0 ? std::string("All") : std::to_string(species[k]));
        candidateMaps.emplace(name, std::make_unique<TH2D>(name.c_str(), (";Momentum [GeV/c];" + title + " [mrad]").c_str(), 100, 0, 20, 300, 0, 300));
      }
    }
    for (int k = 0; k < 5; ++k) {
      auto name = "hHoughPurityVsP_" + std::to_string(species[k]);
      candidateMaps.emplace(name, std::make_unique<TH2D>(name.c_str(), ";Momentum [GeV/c];Truth-associated fraction of Hough peak", 100, 0, 20, 101, -.005, 1.005));
    }
    status.GetXaxis()->SetBinLabel(1, "No candidates");
    status.GetXaxis()->SetBinLabel(2, "No Hough peak");
    status.GetXaxis()->SetBinLabel(3, "Hough peak");
    for (int k = 0; k < 5; ++k) {
      auto tag = std::to_string(species[k]);
      angleVsP[k] = std::make_unique<TH2D>(("hTrackAngleVsP_" + tag).c_str(), ";Momentum [GeV/c];Hough angle [mrad]", 100, 0, 20, 300, 0, 300);
      singleVsP[k] = std::make_unique<TH2D>(("hSinglePhotonAngleVsP_" + tag).c_str(), ";Momentum [GeV/c];Truth-associated single-cluster angle [mrad]", 100, 0, 20, 300, 0, 300);
      ringResVsP[k] = std::make_unique<TH2D>(("hTrackResidualVsP_" + tag).c_str(), ";Momentum [GeV/c];Hough angle - expected [mrad]", 100, 0, 20, 200, -50, 50);
    }
  }
  void write()
  {
    for (TH1* h : std::vector<TH1*>{&candidates, &selected, &theta, &truthResidual, &cleanTruthResidual, &trackResidual, &trackRMS, &inclusiveTruth, &inclusiveTrack, &timing, &timingBackground, &timingHTMTruth, &timingHTMBackground, &purity, &purityP, &purityEta, &status, &truthVsP, &truthVsEta, &cleanVsP, &cleanVsEta, &trackVsP, &trackVsEta, &nVsP}) {
      h->Write();
    }
    for (int k = 0; k < 5; ++k) {
      angleVsP[k]->Write();
      singleVsP[k]->Write();
      ringResVsP[k]->Write();
    }
    for (auto& [name, h] : candidateMaps) {
      h->Write();
    }
  }
};
} // namespace
int main(int argc, char** argv)
{
  try {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
      help();
      return 0;
    }
    const auto o = parse(argc, argv);
    ResolutionTable angular(o.angularFile);
    ForeignTruth foreign(o.kine);
    auto cf = open(o.clusters), af = open(o.aerogel), kf = open(o.kine);
    auto* ct = object<TTree>(*cf, "o2sim");
    auto* at = object<TTree>(*af, "tracks");
    auto* kt = object<TTree>(*kf, "o2sim");
    const auto total = ct->GetEntries();
    require(at->GetEntries() == total && kt->GetEntries() == total, "Input event counts differ");
    const auto ne = o.maxEvents ? std::min(total, o.maxEvents) : total;
    require(std::string(object<TNamed>(*af, "RCHTrackReferenceSource")->GetTitle()) == "RCHAerogelTrackHit", "Wrong track reference input");
    std::unique_ptr<TFile> pf;
    TTree* pt = nullptr;
    TrackColumns pc;
    if (o.requireBothReferences) {
      pf = open(o.photo);
      pt = object<TTree>(*pf, "tracks");
      require(pt->GetEntries() == total, "Photo-plane input event count differs");
      require(std::string(object<TNamed>(*pf, "RCHTrackReferenceSource")->GetTitle()) == "RCHPhotoPlaneTrackHit", "Wrong photo-plane reference input");
      pc.attach(pt);
    }
    auto* gm = TGeoManager::Import(o.geometry.c_str());
    require(gm, "Cannot import geometry");
    DigitizationGeometry geo(*gm);
    auto radiators = radiatorTiles(*gm, *af);
    auto sensors = sensorTiles(*gm, geo, *cf);
    const double trackSigma = readTrackTimeSigma(*af);
    auto timing = readCalibration(*cf, geo.modules());
    if (!photonTimeSmearing(*cf)) {
      for (auto& m : timing) {
        m.sptr = 0.;
      }
    }
    for (const auto& m : timing) {
      require(std::isfinite(m.sptr) && m.sptr >= 0, "Invalid photon timing resolution");
    }
    const auto common = o.houghPreselection ? enclosingCuts(o.houghCoarse, o.mlEnvelope) : CoarseCuts{0., 0., 0.};
    std::cout << "[RICH reco] Hough preselection=" << o.houghPreselection << ", max angle=" << o.houghMaxAngle * 1000 << " mrad, timing=" << o.houghTimeNSigma << " sigma, track sigma=" << trackSigma * 1000 << " ps; common coarse xy/z/time=" << common.xy << "/" << common.z << "/" << common.time << " (cm/cm/ns)\n";
    std::vector<Cluster> cv;
    auto* clusters = &cv;
    Truth hv;
    auto* direct = &hv;
    std::vector<o2::MCTrack> kv;
    auto* mc = &kv;
    TrackColumns tc;
    bind(ct, "RCHCluster", &clusters);
    bind(ct, "RCHClusterHitTruth", &direct);
    bind(kt, "MCTrack", &mc);
    tc.attach(at);
    Output out(o.output);
    out.file().cd();
    TH1::AddDirectory(kFALSE);
    Long64_t totalTracks = 0, totalRings = 0, totalCandidates = 0, totalSelected = 0;
    {
      TrackRow tr;
      PhotonRow ph;
      Hist hist;
      TTree tracks("tracks", "One entry per aerogel reference track, including unsuccessful reconstruction");
      tr.branches(tracks);
      TTree photons("photons", "One entry per valid inverse-optics track-cluster pair considered");
      ph.branches(photons);
      Long64_t event = 0;
      int nTracks = 0, nInputTracks = 0, nRejectedMissingReference = 0, nClusters = 0, nRings = 0, nCandidates = 0;
      TTree events("events", "One entry per processed event");
      events.Branch("event", &event, "event/L");
      events.Branch("nTracks", &nTracks, "nTracks/I");
      events.Branch("nInputTracks", &nInputTracks, "nInputTracks/I");
      events.Branch("nRejectedMissingReference", &nRejectedMissingReference, "nRejectedMissingReference/I");
      events.Branch("nClusters", &nClusters, "nClusters/I");
      events.Branch("nRings", &nRings, "nRings/I");
      events.Branch("nCandidates", &nCandidates, "nCandidates/I");
      for (event = 0; event < ne; ++event) {
        require(ct->GetEntry(event) > 0 && at->GetEntry(event) > 0 && kt->GetEntry(event) > 0 && clusters && direct && mc, "Cannot read event " + std::to_string(event));
        tc.validate(event);
        require(direct->getIndexedSize() == clusters->size(), "Cluster truth size mismatch");
        nTracks = 0;
        nInputTracks = tc.n;
        nRejectedMissingReference = 0;
        nClusters = clusters->size();
        nRings = nCandidates = 0;
        std::set<int> photoLabels;
        if (pt) {
          require(pt->GetEntry(event) > 0, "Cannot read photo-plane reference event");
          pc.validate(event);
          for (int j = 0; j < pc.n; ++j) {
            int id = pc.label->at(j);
            require(id >= 0 && size_t(id) < mc->size() && mc->at(id).GetPdgCode() == pc.pdg->at(j) && photoLabels.insert(id).second, "Invalid or duplicate photo-plane track label");
          }
        }
        // Cache every direct label once per event. Do not infer Cherenkov origin from parent labels alone.
        foreign.clear();
        std::vector<std::vector<int>> labels(clusters->size());
        std::vector<int> nLabels(clusters->size(), 0);
        std::map<int, std::vector<unsigned>> parentIndex;
        const Segmentation seg;
        for (unsigned j = 0; j < clusters->size(); ++j) {
          const auto& c = clusters->at(j);
          require(c.getDigitIndex() == j && c.getModule() >= 0 && size_t(c.getModule()) < sensors.size(), "Invalid cluster index or module");
          Vec s{c.getX(), c.getY(), c.getZ()};
          require(c.getRow() >= 0 && c.getRow() < Segmentation::NRows && c.getColumn() >= 0 && c.getColumn() < Segmentation::NColumns && c.getCharge() > 0 && std::isfinite(c.getTime()), "Invalid cluster channel or time");
          auto expectedCentre = geo.global(c.getModule(), seg.columnCenter(c.getColumn()), seg.rowCenter(c.getRow()));
          require(norm(sub(s, expectedCentre)) < .001, "Cluster centre differs from geometry");
          std::set<int> parents;
          for (const auto& l : direct->getLabels(j)) {
            int id = l.getTrackID();
            const auto& m = foreign.get(l, event, *mc);
            ++nLabels[j];
            if (l.getEventID() != event) {
              continue;
            }
            labels[j].push_back(id);
            if (m.GetPdgCode() == 50000050 && int(m.getProcess()) == 37 && m.getMotherTrackId() >= 0) {
              parents.insert(m.getMotherTrackId());
            }
          }
          for (int p : parents) {
            parentIndex[p].push_back(j);
          }
        }
        std::set<int> seen;
        for (int i = 0; i < tc.n; ++i) {
          tr = TrackRow{};
          tr.event = event;
          tr.label = tc.label->at(i);
          tr.pdg = tc.pdg->at(i);
          tr.isPrimary = tc.isPrimary->at(i);
          tr.sector = tc.sector->at(i);
          tr.ring = tc.ring->at(i);
          tr.tile = tc.tile->at(i);
          require(tr.label >= 0 && size_t(tr.label) < mc->size() && seen.insert(tr.label).second && mc->at(tr.label).GetPdgCode() == tr.pdg, "Invalid or duplicate track label");
          if (o.requireBothReferences && photoLabels.count(tr.label) == 0) {
            ++nRejectedMissingReference;
            continue;
          };
          ++nTracks;
          tr.x = tc.x->at(i);
          tr.y = tc.y->at(i);
          tr.z = tc.z->at(i);
          tr.px = tc.px->at(i);
          tr.py = tc.py->at(i);
          tr.pz = tc.pz->at(i);
          tr.p = tc.p->at(i);
          tr.eta = tc.eta->at(i);
          tr.phi = tc.phi->at(i);
          tr.t = tc.t->at(i);
          tr.t_true = tc.t_true->at(i);
          tr.singlePhotonSigma = angular.get(tr.ring, tr.tile, getSinglePhotonAngularResolution(o.hough, tr.ring, tr.eta, tr.p));
          require(tr.singlePhotonSigma > 0, "Angular resolution must be positive");
          auto trackHough = o.hough;
          trackHough.sigma = tr.singlePhotonSigma;
          Vec position{tr.x, tr.y, tr.z}, momentum{tr.px, tr.py, tr.pz};
          require(std::isfinite(tr.p) && tr.p > 0 && std::abs(norm(momentum) - tr.p) < 1e-8 * std::max(1., tr.p) && std::isfinite(tr.t) && std::isfinite(tr.t_true), "Invalid track kinematics");
          auto radIt = radiators.find({tr.ring, tr.tile});
          require(radIt != radiators.end(), "Track radiator tile not found");
          const auto& rad = radIt->second;
          auto loc = rad.local(position);
          require(std::abs(loc[2]) < rad.half && std::isfinite(norm(position)), "Reference position outside radiator depth");
          // Project the recorded entrance state onto the nominal central plane using the local track direction.
          auto centre = rad.face(0);
          double den = dot(unit(momentum), centre.normal);
          Vec midpoint = position;
          if (std::abs(den) > 1e-8) {
            midpoint = add(position, scale(unit(momentum), -loc[2] / den));
          }
          bool validMid = rad.contains(midpoint);
          int sp = speciesIndex(tr.pdg);
          for (double m : masses) {
            tr.expectedHypotheses.push_back(expectedAngle(tr.p, m, o.optics.aerogel));
          }
          if (sp >= 0) {
            tr.expected = tr.expectedHypotheses[sp];
          }
          std::vector<PhotonRow> rows;
          std::vector<double> angles;
          std::vector<unsigned> candidateRows;
          auto process = [&](unsigned j) {
            const auto& c = clusters->at(j);
            const auto& sensor = sensors.at(c.getModule());
            Vec s{c.getX(), c.getY(), c.getZ()};
            std::vector<int> match;
            for (int id : labels[j]) {
              const auto& m = mc->at(id);
              if (m.GetPdgCode() == 50000050 && int(m.getProcess()) == 37 && m.getMotherTrackId() == tr.label && rad.contains({m.Vx(), m.Vy(), m.Vz()})) {
                match.push_back(id);
              }
            }
            if (!match.empty()) {
              ++tr.nTruthAvailable;
            }
            if (o.truth && match.empty() && !(o.keepDCRInTruth && nLabels[j] == 0)) {
              return;
            }
            if (o.trueVertex && match.size() != 1) {
              return;
            }
            if (!common.accepts(s, c.getTime(), position, tr.t)) {
              ++tr.nCoarseRejected;
              if (!match.empty()) {
                ++tr.nTruthCoarseRejected;
              }
              return;
            }
            const bool houghCoarseOK = !o.houghPreselection || o.houghCoarse.accepts(s, c.getTime(), position, tr.t);
            if (!o.trueVertex && !validMid) {
              ++tr.nRayFailures;
              return;
            }
            Vec e = midpoint;
            if (o.trueVertex) {
              const auto& m = mc->at(match.front());
              e = {m.Vx(), m.Vy(), m.Vz()};
            }
            auto ray = trace(e, s, rad.face(rad.half), sensor.resin.face(-sensor.resin.half), o.optics);
            if (!ray.valid || !rad.onFace(ray.exit, rad.half) || !sensor.resin.onFace(ray.resinEntry, -sensor.resin.half)) {
              ++tr.nRayFailures;
              return;
            }
            double a = angle(momentum, ray.direction);
            if (!std::isfinite(a)) {
              ++tr.nRayFailures;
              return;
            }
            PhotonRow q;
            q.event = event;
            q.label = tr.label;
            q.module = c.getModule();
            q.cluster = j;
            q.digit = c.getDigitIndex();
            q.charge = c.getCharge();
            q.directLabels = nLabels[j];
            q.truthMatches = match.size();
            q.photonTrack = match.size() == 1 ? match.front() : -1;
            q.x = s[0];
            q.y = s[1];
            q.z = s[2];
            q.emX = e[0];
            q.emY = e[1];
            q.emZ = e[2];
            q.theta = a;
            q.residual = a - tr.expected;
            q.time = c.getTime();
            q.photonTime = ray.opticalLength / speedOfLight;
            q.emissionTime = q.time - q.photonTime;
            q.timeResidual = q.emissionTime - tr.t;
            bool compatible = o.truth || o.associationSigma == 0;
            for (double exp : tr.expectedHypotheses) {
              if (std::isfinite(exp) && std::abs(a - exp) < o.associationSigma * trackHough.sigma) {
                compatible = true;
              }
            }
            q.angleCompatible = compatible;
            q.photonSigmaNs = timing[c.getModule()].sptr;
            q.timeSigmaNs = deltaTimeSigma(q.photonSigmaNs, trackSigma);
            q.houghCompatible = compatible && (!o.houghPreselection || (houghCoarseOK && (o.houghMaxAngle == 0 || a <= o.houghMaxAngle) && timingCompatible(q.timeResidual, q.timeSigmaNs, o.houghTimeNSigma)));
            hist.candidateMap("hSinglePhotonAngleVsP_AllCandidates_", sp, tr.p, a * 1000);
            if (match.empty()) {
              hist.candidateMap("hSinglePhotonAngleVsP_Background_", sp, tr.p, a * 1000);
              hist.timingBackground.Fill(q.timeResidual * 1000);
            }
            if (q.houghCompatible) {
              hist.candidateMap("hSinglePhotonAngleVsP_HTMCompatible_", sp, tr.p, a * 1000);
              if (match.empty()) {
                hist.timingHTMBackground.Fill(q.timeResidual * 1000);
              } else {
                ++tr.nTruthHoughCompatible;
                hist.timingHTMTruth.Fill(q.timeResidual * 1000);
              }
            }
            hist.theta.Fill(a * 1000);
            if (!match.empty()) {
              hist.inclusiveTruth.Fill(tr.p, a * 1000);
              if (sp >= 0) {
                hist.singleVsP[sp]->Fill(tr.p, a * 1000);
              }
              if (std::isfinite(q.residual)) {
                hist.truthResidual.Fill(q.residual * 1000);
                if (match.size() == 1 && nLabels[j] == 1) {
                  hist.cleanTruthResidual.Fill(q.residual * 1000);
                  hist.cleanVsP.Fill(tr.p, q.residual * 1000);
                  hist.cleanVsEta.Fill(tr.eta, q.residual * 1000);
                }
                hist.truthVsP.Fill(tr.p, q.residual * 1000);
                hist.truthVsEta.Fill(tr.eta, q.residual * 1000);
              }
              hist.timing.Fill(q.timeResidual * 1000);
            }
            if (q.houghCompatible) {
              candidateRows.push_back(rows.size());
              angles.push_back(a);
            }
            rows.push_back(q);
          };
          if (o.truth && !o.keepDCRInTruth) {
            auto it = parentIndex.find(tr.label);
            if (it != parentIndex.end()) {
              for (unsigned j : it->second) {
                process(j);
              }
            }
          } else {
            for (unsigned j = 0; j < clusters->size(); ++j) {
              process(j);
            }
          }
          if (o.uniqueChannels) {
            std::map<std::tuple<int, int, int>, unsigned> best;
            for (auto k : candidateRows) {
              const auto& q = rows[k];
              const auto& c = clusters->at(q.cluster);
              auto key = std::make_tuple(c.getModule(), c.getRow(), c.getColumn());
              auto [it, inserted] = best.emplace(key, k);
              if (!inserted && std::abs(q.timeResidual) < std::abs(rows[it->second].timeResidual)) {
                it->second = k;
              }
            }
            candidateRows.clear();
            angles.clear();
            for (const auto& [key, k] : best) {
              candidateRows.push_back(k);
            }
            std::sort(candidateRows.begin(), candidateRows.end());
            for (auto k : candidateRows) {
              angles.push_back(rows[k].theta);
            }
          }
          auto h = hough(angles, trackHough);
          tr.nCandidates = angles.size();
          tr.nPhotons = h.selected.size();
          tr.theta = h.theta;
          tr.rms = h.rms;
          tr.houghLowerEdge = h.lowerEdge;
          tr.houghVotes = std::move(h.votes);
          tr.residual = tr.theta - tr.expected;
          double sumTime = 0;
          for (unsigned k : h.selected) {
            auto& q = rows.at(candidateRows.at(k));
            q.selected = 1;
            tr.selectedClusters.push_back(q.cluster);
            hist.candidateMap("hSinglePhotonAngleVsP_HTMSelected_", sp, tr.p, q.theta * 1000);
            if (q.truthMatches > 0) {
              ++tr.nTruthSelected;
              hist.candidateMap("hSinglePhotonAngleVsP_HTMSelectedTruth_", sp, tr.p, q.theta * 1000);
            }
            sumTime += q.emissionTime;
          }
          if (tr.nPhotons) {
            double purity = double(tr.nTruthSelected) / tr.nPhotons;
            hist.purity.Fill(purity);
            hist.purityP.Fill(tr.p, purity);
            hist.purityEta.Fill(tr.eta, purity);
            if (sp >= 0) {
              hist.candidateMaps.at("hHoughPurityVsP_" + std::to_string(species[sp]))->Fill(tr.p, purity);
            }
            tr.ringTime = sumTime / tr.nPhotons;
            ++nRings;
            hist.inclusiveTrack.Fill(tr.p, tr.theta * 1000);
            hist.trackRMS.Fill(tr.rms * 1000);
            if (sp >= 0) {
              hist.angleVsP[sp]->Fill(tr.p, tr.theta * 1000);
            }
            if (std::isfinite(tr.residual)) {
              hist.trackResidual.Fill(tr.residual * 1000);
              hist.trackVsP.Fill(tr.p, tr.residual * 1000);
              hist.trackVsEta.Fill(tr.eta, tr.residual * 1000);
              if (sp >= 0) {
                hist.ringResVsP[sp]->Fill(tr.p, tr.residual * 1000);
              }
            }
          }
          hist.candidates.Fill(tr.nCandidates);
          hist.selected.Fill(tr.nPhotons);
          hist.nVsP.Fill(tr.p, tr.nPhotons);
          hist.status.Fill(tr.nPhotons ? 2 : tr.nCandidates ? 1
                                                            : 0);
          for (const auto& q : rows) {
            ph = q;
            require(photons.Fill() >= 0, "Cannot write candidate");
          }
          require(tracks.Fill() >= 0, "Cannot write track");
          nCandidates += tr.nCandidates;
          totalSelected += tr.nPhotons;
        }
        require(nInputTracks == nTracks + nRejectedMissingReference, "Inconsistent track selection counters");
        require(events.Fill() >= 0, "Cannot write event");
        totalTracks += nTracks;
        totalRings += nRings;
        totalCandidates += nCandidates;
        if (event < 5 || event % 100 == 0 || event + 1 == ne) {
          std::cout << "[RICH reco] event " << event << ": " << nTracks << " tracks, " << nClusters << " clusters, " << nRings << " Hough peaks\n";
        }
      }
      out.file().cd();
      require(tracks.Write() > 0 && photons.Write() > 0 && events.Write() > 0, "Cannot write reconstruction trees");
      hist.write();
      std::ostringstream cfg;
      cfg << std::setprecision(16) << "association=" << (o.truth ? "truth" : "geometric") << "; emission=" << (o.trueVertex ? "true" : "midpoint") << "; nAerogel=" << o.optics.aerogel << "; nGas=" << o.optics.gas << "; nResin=" << o.optics.resin << "; sigmaRad=" << o.hough.sigma << "; associationNSigma=" << o.associationSigma << "; HoughWidthSigma=" << o.hough.widthSigma << "; HoughStepRad=" << o.hough.step << "; HoughMinEdgeRad=" << o.hough.minEdge << "; HoughMaxEdgeRad=" << o.hough.maxEdge << "; processedEvents=" << ne;
      if (o.uniqueChannels || o.keepDCRInTruth) {
        cfg << "; uniqueHoughChannels=" << o.uniqueChannels << "; keepDCRInTruth=" << o.keepDCRInTruth;
      }
      if (!o.angularFile.empty()) {
        cfg << "; angularResolutionFile=" << o.angularFile;
      }
      cfg << "; trackTimeResolutionPs=" << trackSigma * 1000 << "; timeSigmaModel=combined; houghPreselection=" << o.houghPreselection << "; houghCoarseXYCm=" << o.houghCoarse.xy << "; houghCoarseZCm=" << o.houghCoarse.z << "; houghCoarseTimeNs=" << o.houghCoarse.time << "; houghMaxAngleRad=" << o.houghMaxAngle << "; houghTimeNSigma=" << o.houghTimeNSigma << "; candidateCoarseXYCm=" << common.xy << "; candidateCoarseZCm=" << common.z << "; candidateCoarseTimeNs=" << common.time;
      cfg << "; requireBothReferences=" << o.requireBothReferences;
      TNamed("RCHAerogelReconstructionConfig", cfg.str().c_str()).Write();
      TNamed("RCHAerogelReconstructionUnits", "angles=rad;position=cm;momentum=GeV/c;time=ns;expectedHypotheses=e,mu,pi,K,p;NaN=no estimate/below threshold;timing=phase index approximation").Write();
      std::cout << "[RICH reco] single-candidate truth residual RMS (histogram range) = " << hist.truthResidual.GetStdDev() << " mrad; Hough residual RMS (histogram range) = " << hist.trackResidual.GetStdDev() << " mrad\n";
    }
    ct->ResetBranchAddresses();
    at->ResetBranchAddresses();
    kt->ResetBranchAddresses();
    if (pt) {
      pt->ResetBranchAddresses();
    }
    out.finish();
    std::cout << "[RICH reco] " << ne << " events, " << totalTracks << " tracks, " << totalCandidates << " candidates, " << totalRings << " Hough peaks, " << totalSelected << " selected clusters. Output: " << o.output << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[RICH reco ERROR] " << e.what() << '\n';
    return 1;
  }
}

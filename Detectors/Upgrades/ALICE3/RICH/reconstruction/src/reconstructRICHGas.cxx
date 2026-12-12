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

// Gas topology reconstruction with optional chronological readout and availability.
#include "RICHReconstruction/GasReconstruction.h"
#include "RICHReconstruction/CherenkovReconstruction.h"
#include "RICHReconstruction/RootIO.h"
#include "RICHReconstruction/ForeignTruth.h"
#include "RICHReconstruction/ReadoutCalibration.h"
#include "DataFormatsRICH/Cluster.h"
#include "RICHBase/DigitizationGeometry.h"
#include "RICHBase/Segmentation.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"
#include "SimulationDataFormat/MCTrack.h"
#include <TGeoManager.h>
#include <TGeoNode.h>
#include <TGeoMedium.h>
#include <TGeoVolume.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TNamed.h>
#include <iomanip>
#include <tuple>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <vector>
using namespace o2::rich;
using namespace o2::rich::reco;
using Truth = o2::dataformats::MCTruthContainer<o2::MCCompLabel>;
namespace
{
constexpr double pi = 3.14159265358979323846;
struct Options {
  fs::path dir = ".", clusters, photo, aero, geometry, kine, output;
  bool truth = true, sameRing = true, keepDCRInTruth = false;
  double minEmissionRadius = 0., timeNSigma = 3., sptrOverride = -1.;
  bool combinedTiming = true;
  std::string sptrFile, availabilityFile;
  bool availabilityAtGate = false;
  bool requireBothReferences = true;
  double timeWindow = 0.; // ns, disabled by default
  GasEdges edges = defaultGasEdges;
  Long64_t maxEvents = 0;
  int coverageSamples = 16; // radial strata; 4*N azimuth strata per annulus
};
void help() { std::cout << R"(Usage: o2-rich-reconstruct-gas [options]
  --input-dir DIR                Default .
  --clusters FILE                Default DIR/o2sim_clustersRCH.root
  --photoplane-tracks FILE       Default DIR/o2sim_RCHTracksPhotoPlane.root
  --aerogel-tracks FILE          Default DIR/o2sim_RCHTracksAerogel.root
  --require-both-references true|false  Default true
  --geometry FILE                Default DIR/o2sim_geometry.root
  --kine FILE                    Default DIR/o2sim_Kine.root
  --output FILE                  Default DIR/o2sim_recoRCH_gas.root (no overwrite)
  --association truth|geometric  Default truth: gas Cherenkov photon from same track
  --gas-origin-mode real|ideal   Real=off; ideal=107 cm production radius cut
  --gas-origin-cut-cm N          Truth-based minimum production radius; 0=off, legacy 107
  --keep-dcr-in-truth             Also accept pure dark pulses in truth mode
  --all-rings                    Disable legacy same-ring restriction
  --annulus-edges-cm CSV          Default 0,0.32,0.70,1.05,1.40,2.00
  --time-window-ns N             |cluster time - reference time|; default 0 = off
  --time-nsigma N                Time gate in combined photon/track sigma units; default 3; 0=off
  --time-sigma-model combined|sptr  Default combined (sptr reproduces legacy gate)
  --sptr-ns N                    Override timing gate sigma, otherwise digit metadata
  --sptr-file FILE               Override timing gate sigma (ring [tile] ns)
  --availability-digits FILE      Estimate dynamic area from saved chronological pulses
  --availability-reference track-time|gate-start   Default track-time
  --coverage-samples N           Radial strata for static projected area, default 16; 0 = off
  --max-events N                 Default 0 = all events
Legacy charge/count features retain fixed radii 0.70, 1.00, 1.41, 2.00 cm.
Time selection, radius cut and dynamic availability are optional; PID is separate.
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
      size_t n = 0;
      double x = std::stod(s, &n);
      require(n == s.size() && std::isfinite(x) && x >= 0, "Invalid number: " + s);
      return x;
    };
    auto integer = [&]() {
      auto s = val();
      require(!s.empty() && s.find_first_not_of("0123456789") == std::string::npos, "Invalid integer: " + s);
      return std::stoll(s);
    };
    if (a == "--input-dir") {
      o.dir = val();
    } else if (a == "--clusters") {
      o.clusters = val();
    } else if (a == "--photoplane-tracks") {
      o.photo = val();
    } else if (a == "--aerogel-tracks") {
      o.aero = val();
    } else if (a == "--geometry") {
      o.geometry = val();
    } else if (a == "--kine") {
      o.kine = val();
    } else if (a == "--output") {
      o.output = val();
    } else if (a == "--association") {
      auto s = val();
      require(s == "truth" || s == "geometric", "Unknown association: " + s);
      o.truth = s == "truth";
    } else if (a == "--require-both-references") {
      auto s = val();
      require(s == "true" || s == "false", "Expected true or false for both references");
      o.requireBothReferences = (s == "true");
    } else if (a == "--gas-origin-mode") {
      auto v = val();
      require(v == "real" || v == "ideal", "Invalid gas origin mode");
      o.minEmissionRadius = v == "ideal" ? 107. : 0.;
    } else if (a == "--time-sigma-model") {
      auto s = val();
      require(s == "combined" || s == "sptr", "Invalid time sigma model");
      o.combinedTiming = s == "combined";
    } else if (a == "--time-nsigma") {
      o.timeNSigma = num();
    } else if (a == "--sptr-ns") {
      o.sptrOverride = num();
    } else if (a == "--sptr-file") {
      o.sptrFile = val();
    } else if (a == "--availability-digits") {
      o.availabilityFile = val();
    } else if (a == "--availability-reference") {
      auto v = val();
      require(v == "track-time" || v == "gate-start", "Invalid availability reference");
      o.availabilityAtGate = v == "gate-start";
    } else if (a == "--gas-origin-cut-cm") {
      o.minEmissionRadius = num();
    } else if (a == "--keep-dcr-in-truth") {
      o.keepDCRInTruth = true;
    } else if (a == "--all-rings") {
      o.sameRing = false;
    } else if (a == "--time-window-ns") {
      o.timeWindow = num();
    } else if (a == "--max-events") {
      o.maxEvents = integer();
    } else if (a == "--coverage-samples") {
      auto n = integer();
      require(n <= 128, "Coverage samples must be <=128");
      o.coverageSamples = int(n);
    } else if (a == "--annulus-edges-cm") {
      std::istringstream s(val());
      std::string field;
      for (auto& x : o.edges) {
        require(bool(std::getline(s, field, ',')), "Expected six annulus edges");
        size_t n = 0;
        x = std::stod(field, &n);
        require(n == field.size(), "Invalid annulus edge");
      }
      require(!std::getline(s, field, ','), "Expected six annulus edges");
    } else {
      throw std::runtime_error("Unknown option: " + a);
    }
  }
  require(o.timeWindow == 0 || o.timeNSigma == 0, "Choose a fixed or sigma-scaled gas timing cut, not both");
  validateGasEdges(o.edges);
  if (o.clusters.empty()) {
    o.clusters = o.dir / "o2sim_clustersRCH.root";
  }
  if (o.photo.empty()) {
    o.photo = o.dir / "o2sim_RCHTracksPhotoPlane.root";
  }
  if (o.aero.empty()) {
    o.aero = o.dir / "o2sim_RCHTracksAerogel.root";
  }
  if (o.geometry.empty()) {
    o.geometry = o.dir / "o2sim_geometry.root";
  }
  if (o.kine.empty()) {
    o.kine = o.dir / "o2sim_Kine.root";
  }
  if (o.output.empty()) {
    o.output = o.dir / "o2sim_recoRCH_gas.root";
  }
  return o;
}
struct TrackColumns {
  Long64_t event = 0;
  int n = 0;
  std::vector<int>*label = nullptr, *pdg = nullptr, *sector = nullptr, *ring = nullptr, *tile = nullptr, *isPrimary = nullptr;
  std::vector<double>*x = nullptr, *y = nullptr, *z = nullptr, *px = nullptr, *py = nullptr, *pz = nullptr, *p = nullptr, *eta = nullptr, *phi = nullptr, *t = nullptr, *t_true = nullptr;
  void attach(TTree* tree)
  {
    bind(tree, "event", &event);
    bind(tree, "n", &n);
#define B(name) bind(tree, #name, &name)
    B(label);
    B(pdg);
    B(sector);
    B(ring);
    B(tile);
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
    V(sector);
    V(ring);
    V(tile);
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
using Module = DigitizationGeometry::Module;
Vec position(const Module& m)
{
  auto* x = m.l2g.GetTranslation();
  return {x[0], x[1], x[2]};
}
Vec normal(const Module& m)
{
  const Vec z{0, 0, 1};
  Vec n{};
  m.l2g.LocalToMasterVect(z.data(), n.data());
  return n;
}
Vec local(const Module& m, const Vec& p)
{
  Vec l{};
  m.l2g.MasterToLocal(p.data(), l.data());
  return l;
}
// Compare reference metadata to actual geometry, including the independent module mapping.
void validateGeometry(TGeoManager& gm, TFile& f, const DigitizationGeometry& geo, bool reference)
{
  auto* t = object<TTree>(f, reference ? "RCHReferenceGeometry" : "RCHModules");
  int id = 0, ring = 0, tile = 0;
  double tr[3]{}, rot[9]{};
  std::string path;
  auto* ptr = &path;
  bind(t, reference ? "sector" : "module", &id);
  bind(t, "ring", &ring);
  bind(t, "tile", &tile);
  bind(t, "translation", tr);
  bind(t, "rotation", rot);
  bind(t, "path", &ptr);
  require(t->GetEntries() == Long64_t(geo.modules().size()), "Geometry metadata count mismatch (enable photoplane reference)");
  std::set<std::pair<int, int>> seen;
  for (Long64_t j = 0; j < t->GetEntries(); ++j) {
    require(t->GetEntry(j) > 0 && ptr && gm.cd(ptr->c_str()), "Cannot read geometry metadata");
    auto* m = gm.GetCurrentMatrix();
    require(m, "Missing geometry matrix");
    require(seen.emplace(ring, tile).second, "Duplicate ring/tile");
    for (int i = 0; i < 3; ++i) {
      require(std::abs(m->GetTranslation()[i] - tr[i]) < 1e-7, "Geometry translation mismatch");
    }
    for (int i = 0; i < 9; ++i) {
      require(std::abs(m->GetRotationMatrix()[i] - rot[i]) < 1e-9, "Geometry rotation mismatch");
    }
    if (!reference) {
      const auto& mod = geo.modules().at(j);
      require(id == j && ring == mod.ring && tile == mod.tile && *ptr == mod.path, "Cluster module mapping mismatch");
    } else {
      require(std::string(gm.GetCurrentVolume()->GetName()) == "RCHPhotoPlaneTrackRef_" + std::to_string(ring) + "_" + std::to_string(tile), "Unexpected photo-plane reference volume");
    }
  }
  t->ResetBranchAddresses();
}
enum Origin { Gas,
              Aerogel,
              Readout,
              Other,
              NonOptical,
              NonCherenkov };
struct Label {
  int id, parent;
  Origin origin;
  bool current;
  double radius;
};
Origin classify(TGeoManager& gm, const o2::MCTrack& m)
{
  if (m.GetPdgCode() != 50000050) {
    return NonOptical;
  }
  if (int(m.getProcess()) != 37) {
    return NonCherenkov;
  }
  auto* node = gm.FindNode(m.Vx(), m.Vy(), m.Vz());
  if (!node) {
    return Other;
  }
  auto* volume = node->GetVolume();
  if (!volume) {
    return Other;
  }
  const std::string name = volume->GetName();
  auto starts = [&](const char* s) {
    return name.rfind(s, 0) == 0;
  };
  if (name == "RICH_GAS_MOTHER" || starts("RCHPhotoPlaneTrackRef_")) {
    return Gas;
  }
  if (starts("RCHAerogelTrackRef_") || starts("radTile_") || (volume->GetMedium() && std::string(volume->GetMedium()->GetName()) == "RCH_AEROGEL$")) {
    return Aerogel;
  }
  if (starts("RICHPhotoTile_") || starts("siliconeLayer_") || starts("siliconAbsorber_") || starts("photoFrame_") || starts("pcb1_") || starts("pcb2_") || starts("pcb3_") || starts("coolingPlate_")) {
    return Readout;
  }
  return Other;
}
// Static area estimate on the reference module's silicon mid-plane. Project
// equal-area samples along its normal to nearby module planes and take union.
// This is a planar projection estimate; optional availability uses the recorded pulse history.
void coverage(const Options& o, const Module& ref, const Vec& impact, const std::vector<Module>& modules, const Segmentation& seg, double* footprint, double* active, const Availability* availability, Long64_t event, double t, double* available, double* gated)
{
  std::fill_n(footprint, 5, invalidValue);
  std::fill_n(active, 5, invalidValue);
  std::fill_n(available, 5, invalidValue);
  std::fill_n(gated, 5, invalidValue);
  if (!o.coverageSamples) {
    return;
  }
  const auto n = normal(ref);
  const Vec X{1, 0, 0}, Y{0, 1, 0};
  Vec u{}, v{};
  ref.l2g.LocalToMasterVect(X.data(), u.data());
  ref.l2g.LocalToMasterVect(Y.data(), v.data());
  std::vector<const Module*> nearby;
  for (const auto& m : modules) {
    if ((!o.sameRing || m.ring == ref.ring) && norm(sub(position(m), impact)) < std::max(2., o.edges.back()) + 16.) {
      nearby.push_back(&m);
    }
  }
  int nr = o.coverageSamples, na = 4 * nr;
  for (int b = 0; b < 5; ++b) {
    int nf = 0, naActive = 0, naAvailable = 0, naGated = 0;
    double a = o.edges[b], z = o.edges[b + 1];
    for (int ir = 0; ir < nr; ++ir) {
      for (int ip = 0; ip < na; ++ip) {
        double r = std::sqrt(a * a + (z * z - a * a) * (ir + .5) / nr), phi = 2 * pi * (ip + .5) / na;
        Vec q = add(impact, add(scale(u, r * std::cos(phi)), scale(v, r * std::sin(phi))));
        bool f = false, h = false, avail = false, insideGate = false;
        for (const auto* m : nearby) {
          auto nn = normal(*m);
          double den = dot(n, nn);
          if (std::abs(den) < 1e-8) {
            continue;
          }
          double d = dot(sub(position(*m), q), nn) / den;
          auto l = local(*m, add(q, scale(n, d)));
          if (std::abs(l[0]) <= Segmentation::Width / 2 && std::abs(l[1]) <= Segmentation::Height / 2) {
            f = true;
            auto pixel = seg.locate(l[0], l[1]);
            h = h || pixel.active;
            if (availability && pixel.active) {
              int index = int(m - modules.data());
              const auto& cal = availability->cal.at(index);
              double sampleTime = (o.availabilityAtGate && cal.width > 0) ? cal.centre - cal.width / 2 : t;
              avail = avail || availability->live(event, index, pixel.row, pixel.column, sampleTime);
              insideGate = insideGate || (cal.width <= 0 || (t >= cal.centre - cal.width / 2 && t < cal.centre + cal.width / 2));
            }
          }
        }
        nf += f;
        naActive += h;
        naAvailable += avail;
        naGated += insideGate;
      }
    }
    footprint[b] = double(nf) / (nr * na);
    active[b] = double(naActive) / (nr * na);
    if (availability) {
      available[b] = double(naAvailable) / (nr * na);
      gated[b] = double(naGated) / (nr * na);
    }
  }
}
struct Row {
  Long64_t event = 0;
  int label = -1, pdg = 0, isPrimary = 0, sector = -1, ring = -1, tile = -1, module = -1, hasAerogel = 0, projectionValid = 0;
  double x = 0, y = 0, z = 0, px = 0, py = 0, pz = 0, p = 0, eta = 0, phi = 0, t = 0, t_true = 0, pAerogel = invalidValue, etaAerogel = invalidValue, phiAerogel = invalidValue, impactX = invalidValue, impactY = invalidValue, impactZ = invalidValue, localX = invalidValue, localY = invalidValue, thetaDet = invalidValue, phiDet = invalidValue, etaDet = invalidValue;
  double footprintFraction[5]{}, activeFraction[5]{}, meanTimeResidual[5]{}, rmsTimeResidual[5]{};
  double availableFraction[5]{}, busyFraction[5]{}, acquisitionFraction[5]{};
  ULong64_t nCells[5]{}, charge[5]{}, gasLabels[5]{}, matchedGasLabels[5]{}, aerogelLabels[5]{}, readoutLabels[5]{}, otherLabels[5]{}, nonOpticalLabels[5]{}, nonCherenkovLabels[5]{};
  ULong64_t cell = 0, total_charge = 0, cell_far = 0, total_charge_far = 0, cell_close1 = 0, total_charge_close1 = 0, cell_close2 = 0, total_charge_close2 = 0, max_charge = 0, cell_with_more_than_2_pe = 0, cell_with_more_than_3_pe = 0, cell_with_more_than_4_pe = 0, cell_with_more_than_5_pe = 0, cell_with_more_than_6_pe = 0;
  void attach(TTree& tree, bool availability)
  {
#define S(name, type) tree.Branch(#name, &name, #name "/" type)
#define A(name, type) tree.Branch(#name, name, #name "[5]/" type)
    S(event, "L");
    S(label, "I");
    S(pdg, "I");
    S(isPrimary, "I");
    S(sector, "I");
    S(ring, "I");
    S(tile, "I");
    S(module, "I");
    S(hasAerogel, "I");
    S(projectionValid, "I");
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
    S(pAerogel, "D");
    S(etaAerogel, "D");
    S(phiAerogel, "D");
    S(impactX, "D");
    S(impactY, "D");
    S(impactZ, "D");
    S(localX, "D");
    S(localY, "D");
    S(thetaDet, "D");
    S(phiDet, "D");
    S(etaDet, "D");
    A(footprintFraction, "D");
    A(activeFraction, "D");
    if (availability) {
      A(availableFraction, "D");
      A(busyFraction, "D");
      A(acquisitionFraction, "D");
    }
    A(meanTimeResidual, "D");
    A(rmsTimeResidual, "D");
    A(nCells, "l");
    A(charge, "l");
    A(gasLabels, "l");
    A(matchedGasLabels, "l");
    A(aerogelLabels, "l");
    A(readoutLabels, "l");
    A(otherLabels, "l");
    A(nonOpticalLabels, "l");
    A(nonCherenkovLabels, "l");
    S(cell, "l");
    S(total_charge, "l");
    S(cell_far, "l");
    S(total_charge_far, "l");
    S(cell_close1, "l");
    S(total_charge_close1, "l");
    S(cell_close2, "l");
    S(total_charge_close2, "l");
    S(max_charge, "l");
    S(cell_with_more_than_2_pe, "l");
    S(cell_with_more_than_3_pe, "l");
    S(cell_with_more_than_4_pe, "l");
    S(cell_with_more_than_5_pe, "l");
    S(cell_with_more_than_6_pe, "l");
#undef A
#undef S
  }
};
struct Pair {
  Long64_t event = 0;
  int label = -1, module = -1, annulus = -1, selected = 0, gas = 0, matchedGas = 0, aerogel = 0, readout = 0, other = 0, nonOptical = 0, nonCherenkov = 0;
  unsigned cluster = 0, charge = 0;
  double distance = 0, timeResidual = 0, deltaLocalX = 0, deltaLocalY = 0, deltaLocalZ = 0;
  void attach(TTree& tree)
  {
#define S(name, type) tree.Branch(#name, &name, #name "/" type)
    S(event, "L");
    S(label, "I");
    S(module, "I");
    S(annulus, "I");
    S(selected, "I");
    S(gas, "I");
    S(matchedGas, "I");
    S(aerogel, "I");
    S(readout, "I");
    S(other, "I");
    S(nonOptical, "I");
    S(nonCherenkov, "I");
    S(cluster, "i");
    S(charge, "i");
    S(distance, "D");
    S(timeResidual, "D");
    S(deltaLocalX, "D");
    S(deltaLocalY, "D");
    S(deltaLocalZ, "D");
#undef S
  }
};
struct Hist {
  TH1D distance{"hGasDistance", ";Track-cluster distance [cm];Selected pairs", 200, 0, 2.}, truthDistance{"hGasTruthDistance", ";Track-cluster distance [cm];Same-track gas candidates", 200, 0, 2.}, time{"hGasTimeResidual", ";Cluster time - photo-plane track time [ps];Selected pairs", 400, -2000, 2000}, multiplicity{"hGasMultiplicity", ";Fired SiPMs within 1.41 cm;Tracks", 101, -.5, 100.5}, charge{"hGasCharge", ";Charge within 1.41 cm [contributions];Tracks", 201, -.5, 200.5}, status{"hGasProjectionStatus", ";Projection valid;Tracks", 2, -.5, 1.5};
  TH2D topology{"hGasTopologyLocalXY", ";Cluster - track local X [cm];Cluster - track local Y [cm];Selected pairs", 160, -2, 2, 160, -2, 2}, truthTopology{"hGasTruthTopologyLocalXY", ";Cluster - track local X [cm];Cluster - track local Y [cm];Same-track gas candidates", 160, -2, 2, 160, -2, 2}, impact{"hGasImpactLocalXY", ";Local longitudinal X [cm];Local transverse Y [cm];Tracks", 220, -11, 11, 220, -11, 11}, timeDistance{"hGasTimeVsDistance", ";Distance [cm];Time residual [ps];Pairs", 100, 0, 2., 200, -2000, 2000}, countsP{"hGasMultiplicityVsP", ";Momentum at aerogel (or photo-plane if unmatched) [GeV/c];Fired SiPMs;Tracks", 100, 0, 20, 101, -.5, 100.5}, origin{"hGasTruthComposition", ";Annulus index;MC label origin;Labels", 5, -.5, 4.5, 6, -.5, 5.5};
  std::array<std::unique_ptr<TH1D>, 5> cells, charges, footprint, active;
  std::array<std::unique_ptr<TH2D>, 5> speciesP;
  explicit Hist(const GasEdges& e)
  {
    const double extent = std::max(2., e.back());
    topology.SetBins(160, -extent, extent, 160, -extent, extent);
    truthTopology.SetBins(160, -extent, extent, 160, -extent, extent);
    distance.SetBins(200, 0, std::max(2., e.back()));
    truthDistance.SetBins(200, 0, std::max(2., e.back()));
    timeDistance.SetBins(100, 0, std::max(2., e.back()), 200, -2000, 2000);
    const char* names[] = {"Gas", "Aerogel", "Readout", "Other", "Non-optical", "Non-Cherenkov"};
    for (int i = 0; i < 6; ++i) {
      origin.GetYaxis()->SetBinLabel(i + 1, names[i]);
    }
    for (int i = 0; i < 5; ++i) {
      auto n = std::to_string(i);
      std::ostringstream s;
      s << "Annulus " << e[i] << "-" << e[i + 1] << " cm";
      cells[i] = std::make_unique<TH1D>(("hGasCellsAnnulus" + n).c_str(), (";Fired SiPMs (" + s.str() + ");Tracks").c_str(), 101, -.5, 100.5);
      charges[i] = std::make_unique<TH1D>(("hGasChargeAnnulus" + n).c_str(), (";Charge (" + s.str() + ");Tracks").c_str(), 201, -.5, 200.5);
      footprint[i] = std::make_unique<TH1D>(("hGasFootprintFraction" + n).c_str(), ";Projected rectangular footprint fraction;Tracks", 101, 0, 1.01);
      active[i] = std::make_unique<TH1D>(("hGasActiveFraction" + n).c_str(), ";Projected static active-area fraction;Tracks", 101, 0, 1.01);
      speciesP[i] = std::make_unique<TH2D>(("hGasMultiplicityVsP_PDG" + std::to_string(species[i])).c_str(), ";Momentum [GeV/c];Fired SiPMs within 1.41 cm;Tracks", 100, 0, 20, 101, -.5, 100.5);
    }
  }
  void write()
  {
    for (TH1* h : std::vector<TH1*>{&distance, &truthDistance, &time, &multiplicity, &charge, &status, &topology, &truthTopology, &impact, &timeDistance, &countsP, &origin}) {
      h->Write();
    }
    for (int i = 0; i < 5; ++i) {
      cells[i]->Write();
      charges[i]->Write();
      footprint[i]->Write();
      active[i]->Write();
      speciesP[i]->Write();
    }
  }
};
} // namespace
int main(int argc, char** argv)
{
  try {
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
        help();
        return 0;
      }
    }
    const auto o = parse(argc, argv);
    ForeignTruth foreign(o.kine);
    auto cf = open(o.clusters), pf = open(o.photo), af = open(o.aero), kf = open(o.kine);
    auto *ct = object<TTree>(*cf, "o2sim"), *pt = object<TTree>(*pf, "tracks"), *at = object<TTree>(*af, "tracks"), *kt = object<TTree>(*kf, "o2sim");
    require(std::string(object<TNamed>(*pf, "RCHTrackReferenceSource")->GetTitle()) == "RCHPhotoPlaneTrackHit" && std::string(object<TNamed>(*af, "RCHTrackReferenceSource")->GetTitle()) == "RCHAerogelTrackHit", "Incorrect reference files");
    Long64_t total = ct->GetEntries();
    require(pt->GetEntries() == total && at->GetEntries() == total && kt->GetEntries() == total, "Input event counts differ");
    Long64_t ne = o.maxEvents > 0 ? std::min(total, o.maxEvents) : total;
    auto* gm = TGeoManager::Import(o.geometry.c_str());
    require(gm, "Cannot import geometry");
    DigitizationGeometry geo(*gm);
    const auto& modules = geo.modules();
    const Segmentation seg;
    validateGeometry(*gm, *cf, geo, false);
    validateGeometry(*gm, *pf, geo, true);
    std::map<std::pair<int, int>, int> moduleIndex;
    for (unsigned i = 0; i < modules.size(); ++i) {
      require(moduleIndex.emplace(std::make_pair(modules[i].ring, modules[i].tile), i).second, "Duplicate sensor module");
    }
    TrackColumns pc, ac;
    pc.attach(pt);
    ac.attach(at);
    std::vector<Cluster> cv;
    auto* clusters = &cv;
    Truth truth;
    auto* direct = &truth;
    std::vector<o2::MCTrack> kv;
    auto* mc = &kv;
    bind(ct, "RCHCluster", &clusters);
    bind(ct, "RCHClusterHitTruth", &direct);
    bind(kt, "MCTrack", &mc);
    const bool pulseMode = ct->GetBranch("RCHPulseID") != nullptr;
    std::vector<unsigned> darkStorage, *dark = &darkStorage;
    if (pulseMode) {
      bind(ct, "RCHDarkCount", &dark);
    }
    const double trackSigma = readTrackTimeSigma(*pf);
    std::vector<ModuleReadout> timing;
    if (o.timeNSigma > 0) {
      timing = readCalibration(*cf, modules);
      ResolutionTable table(o.sptrFile);
      for (size_t i = 0; i < modules.size(); ++i) {
        auto& m = modules[i];
        double nominal = timing[i].sptr;
        if (o.combinedTiming && !photonTimeSmearing(*cf)) {
          nominal = 0.;
        }
        timing[i].sptr = table.get(m.ring, m.tile, o.sptrOverride >= 0 ? o.sptrOverride : nominal);
        require(std::isfinite(timing[i].sptr) && timing[i].sptr >= 0, "Invalid photon timing resolution");
      }
    }
    std::unique_ptr<Availability> availability;
    if (!o.availabilityFile.empty()) {
      availability = std::make_unique<Availability>(o.availabilityFile, modules, cf->Get<TNamed>("RCHDigitizerConfig"));
    }
    Output out(o.output);
    out.file().cd();
    TH1::AddDirectory(kFALSE);
    Long64_t totalTracks = 0, totalSelected = 0, totalInvalid = 0;
    {
      Row row;
      Pair pair;
      Hist hist(o.edges);
      TTree tracks("tracks", "Gas topology, one row per photo-plane reference including zero-hit tracks");
      row.attach(tracks, bool(availability));
      TTree pairs("candidates", "Nearby cluster pairs before association or time selection");
      pair.attach(pairs);
      TTree events("events", "Gas event statistics");
      Long64_t event = 0;
      int nTracks = 0, nInputTracks = 0, nRejectedMissingReference = 0, nClusters = 0, nInvalid = 0;
      Long64_t nSelected = 0;
      events.Branch("event", &event, "event/L");
      events.Branch("nTracks", &nTracks, "nTracks/I");
      events.Branch("nInputTracks", &nInputTracks, "nInputTracks/I");
      events.Branch("nRejectedMissingReference", &nRejectedMissingReference, "nRejectedMissingReference/I");
      events.Branch("nClusters", &nClusters, "nClusters/I");
      events.Branch("nInvalid", &nInvalid, "nInvalid/I");
      events.Branch("nSelected", &nSelected, "nSelected/L");
      for (event = 0; event < ne; ++event) {
        require(ct->GetEntry(event) > 0 && pt->GetEntry(event) > 0 && at->GetEntry(event) > 0 && kt->GetEntry(event) > 0 && clusters && direct && mc, "Cannot read event " + std::to_string(event));
        pc.validate(event);
        ac.validate(event);
        require(direct->getIndexedSize() == clusters->size(), "Invalid cluster truth size");
        if (pulseMode) {
          require(dark && dark->size() == clusters->size(), "Invalid dark count metadata");
        }
        nTracks = 0;
        nInputTracks = pc.n;
        nRejectedMissingReference = 0;
        nClusters = clusters->size();
        nInvalid = 0;
        nSelected = 0;
        std::map<int, int> aero;
        for (int i = 0; i < ac.n; ++i) {
          int id = ac.label->at(i);
          require(id >= 0 && size_t(id) < mc->size() && mc->at(id).GetPdgCode() == ac.pdg->at(i) && aero.emplace(id, i).second, "Invalid aerogel association");
        }
        foreign.clear();
        std::vector<std::vector<Label>> labels(clusters->size());
        std::map<std::pair<int, int>, Origin> origins;
        std::map<int, std::vector<unsigned>> ringIndex;
        for (unsigned j = 0; j < clusters->size(); ++j) {
          const auto& c = clusters->at(j);
          require(c.getDigitIndex() == j && c.getModule() >= 0 && size_t(c.getModule()) < modules.size() && c.getRow() >= 0 && c.getRow() < Segmentation::NRows && c.getColumn() >= 0 && c.getColumn() < Segmentation::NColumns && c.getCharge() > 0 && std::isfinite(c.getTime()), "Invalid cluster");
          require(norm(sub({c.getX(), c.getY(), c.getZ()}, geo.global(c.getModule(), seg.columnCenter(c.getColumn()), seg.rowCenter(c.getRow())))) < .001, "Cluster centre mismatch");
          ringIndex[modules[c.getModule()].ring].push_back(j);
          std::set<std::pair<int, int>> seen;
          for (const auto& l : direct->getLabels(j)) {
            int id = l.getTrackID();
            const auto& m = foreign.get(l, event, *mc);
            auto key = std::make_pair(l.getEventID(), id);
            if (!seen.insert(key).second) {
              continue;
            }
            auto [it, inserted] = origins.emplace(key, Other);
            if (inserted) {
              it->second = classify(*gm, m);
            }
            labels[j].push_back({id, m.getMotherTrackId(), it->second, l.getEventID() == event, std::hypot(m.Vx(), m.Vy())});
          }
        }
        std::set<int> seen;
        for (int i = 0; i < pc.n; ++i) {
          row = Row{};
          row.event = event;
          row.label = pc.label->at(i);
          row.pdg = pc.pdg->at(i);
          row.isPrimary = pc.isPrimary->at(i);
          row.sector = pc.sector->at(i);
          row.ring = pc.ring->at(i);
          row.tile = pc.tile->at(i);
          require(row.label >= 0 && size_t(row.label) < mc->size() && mc->at(row.label).GetPdgCode() == row.pdg && seen.insert(row.label).second, "Invalid or duplicate photo-plane track");
          if (o.requireBothReferences && aero.count(row.label) == 0) {
            ++nRejectedMissingReference;
            continue;
          }
          ++nTracks;
          row.x = pc.x->at(i);
          row.y = pc.y->at(i);
          row.z = pc.z->at(i);
          row.px = pc.px->at(i);
          row.py = pc.py->at(i);
          row.pz = pc.pz->at(i);
          row.p = pc.p->at(i);
          row.eta = pc.eta->at(i);
          row.phi = pc.phi->at(i);
          row.t = pc.t->at(i);
          row.t_true = pc.t_true->at(i);
          if (auto a = aero.find(row.label); a != aero.end()) {
            row.hasAerogel = 1;
            row.pAerogel = ac.p->at(a->second);
            row.etaAerogel = ac.eta->at(a->second);
            row.phiAerogel = ac.phi->at(a->second);
          }
          auto mit = moduleIndex.find({row.ring, row.tile});
          require(mit != moduleIndex.end(), "Missing photo-plane sensor module");
          row.module = mit->second;
          const auto& ref = modules[row.module];
          Vec x{row.x, row.y, row.z}, p{row.px, row.py, row.pz};
          require(std::isfinite(norm(x)) && std::isfinite(row.p) && row.p > 0 && std::abs(norm(p) - row.p) < 1e-8 * std::max(1., row.p) && std::isfinite(row.t) && std::isfinite(row.t_true), "Invalid reference state");
          // Project the actual entry state along the local momentum onto the
          // silicon centre plane. The reference layer is just upstream of resin.
          auto n = normal(ref), u = unit(p);
          double den = dot(n, u);
          double length = std::abs(den) > 1e-8 ? dot(sub(position(ref), x), n) / den : invalidValue;
          row.projectionValid = std::isfinite(length) && std::abs(length) < 1.; // reject grazing extrapolations > 1 cm
          std::fill_n(row.availableFraction, 5, invalidValue);
          std::fill_n(row.busyFraction, 5, invalidValue);
          std::fill_n(row.acquisitionFraction, 5, invalidValue);
          std::fill_n(row.footprintFraction, 5, invalidValue);
          std::fill_n(row.activeFraction, 5, invalidValue);
          std::fill_n(row.meanTimeResidual, 5, invalidValue);
          std::fill_n(row.rmsTimeResidual, 5, invalidValue);
          hist.status.Fill(row.projectionValid);
          if (!row.projectionValid) {
            ++nInvalid;
            require(tracks.Fill() >= 0, "Cannot write invalid projection row");
            continue;
          }
          auto impact = add(x, scale(u, length));
          auto l = local(ref, impact);
          row.impactX = impact[0];
          row.impactY = impact[1];
          row.impactZ = impact[2];
          row.localX = l[0];
          row.localY = l[1];
          double transverse = std::hypot(impact[0], impact[1]);
          row.thetaDet = std::atan2(transverse, impact[2]);
          row.phiDet = std::atan2(impact[1], impact[0]);
          row.etaDet = transverse > 0 ? std::asinh(impact[2] / transverse) : invalidValue;
          hist.impact.Fill(l[0], l[1]);
          coverage(o, ref, impact, modules, seg, row.footprintFraction, row.activeFraction, availability.get(), event, row.t, row.availableFraction, row.acquisitionFraction);
          if (availability) {
            for (int b = 0; b < 5; ++b) {
              row.busyFraction[b] = row.activeFraction[b] - row.availableFraction[b];
            }
          }
          GasCounts counts;
          std::array<double, 5> sum{}, sum2{};
          std::array<unsigned, 5> timeN{};
          struct CellSum {
            double d = 0.;
            uint64_t q = 0;
            unsigned gas = 0, matched = 0;
          };
          std::map<std::tuple<int, int, int>, CellSum> fired;
          auto process = [&](unsigned j) {
            const auto& c = clusters->at(j);
            double d = norm(sub({c.getX(), c.getY(), c.getZ()}, impact));
            if (d >= std::max(2., o.edges.back())) {
              return;
            }
            pair = Pair{};
            pair.event = event;
            pair.label = row.label;
            pair.cluster = j;
            pair.module = c.getModule();
            pair.charge = c.getCharge();
            pair.distance = d;
            pair.annulus = gasAnnulus(d, o.edges);
            pair.timeResidual = c.getTime() - row.t;
            auto delta = sub(local(ref, {c.getX(), c.getY(), c.getZ()}), l);
            pair.deltaLocalX = delta[0];
            pair.deltaLocalY = delta[1];
            pair.deltaLocalZ = delta[2];
            for (const auto& m : labels[j]) {
              switch (m.origin) {
                case Gas:
                  ++pair.gas;
                  if (m.current && m.parent == row.label) {
                    ++pair.matchedGas;
                  }
                  break;
                case Aerogel:
                  ++pair.aerogel;
                  break;
                case Readout:
                  ++pair.readout;
                  break;
                case Other:
                  ++pair.other;
                  break;
                case NonOptical:
                  ++pair.nonOptical;
                  break;
                case NonCherenkov:
                  ++pair.nonCherenkov;
                  break;
              }
            }
            if (pair.matchedGas) {
              hist.truthDistance.Fill(d);
              hist.truthTopology.Fill(delta[0], delta[1]);
            }
            bool radiusOK = o.minEmissionRadius == 0 || labels[j].empty() || (pulseMode && dark->at(j) > 0) || std::any_of(labels[j].begin(), labels[j].end(), [&](const Label& m) {
                              return m.radius >= o.minEmissionRadius;
                            });
            pair.selected = radiusOK && (!o.truth || pair.matchedGas > 0 || (o.keepDCRInTruth && labels[j].empty())) && (o.timeWindow == 0 || std::abs(pair.timeResidual) <= o.timeWindow) && (o.timeNSigma == 0 || (o.combinedTiming ? timingCompatible(pair.timeResidual, deltaTimeSigma(timing[c.getModule()].sptr, trackSigma), o.timeNSigma) : std::abs(pair.timeResidual) <= o.timeNSigma * timing[c.getModule()].sptr));
            if (pair.selected) {
              ++nSelected;
              if (pulseMode) {
                auto& a = fired[{c.getModule(), c.getRow(), c.getColumn()}];
                a.d = d;
                a.q += pair.charge;
                a.gas += pair.gas;
                a.matched += pair.matchedGas;
              } else {
                counts.add(d, pair.charge, pair.gas, pair.matchedGas, o.edges);
              }
              hist.distance.Fill(d);
              hist.topology.Fill(delta[0], delta[1]);
              hist.time.Fill(pair.timeResidual * 1000);
              hist.timeDistance.Fill(d, pair.timeResidual * 1000);
              int b = pair.annulus;
              if (b >= 0) {
                ++timeN[b];
                sum[b] += pair.timeResidual;
                sum2[b] += pair.timeResidual * pair.timeResidual;
                row.aerogelLabels[b] += pair.aerogel;
                row.readoutLabels[b] += pair.readout;
                row.otherLabels[b] += pair.other;
                row.nonOpticalLabels[b] += pair.nonOptical;
                row.nonCherenkovLabels[b] += pair.nonCherenkov;
                int n[6] = {pair.gas, pair.aerogel, pair.readout, pair.other, pair.nonOptical, pair.nonCherenkov};
                for (int k = 0; k < 6; ++k) {
                  if (n[k]) {
                    hist.origin.Fill(b, k, n[k]);
                  }
                }
              }
            }
            require(pairs.Fill() >= 0, "Cannot write gas candidate");
          };
          if (o.sameRing) {
            auto it = ringIndex.find(row.ring);
            if (it != ringIndex.end()) {
              for (auto j : it->second) {
                process(j);
              }
            }
          } else {
            for (unsigned j = 0; j < clusters->size(); ++j) {
              process(j);
            }
          }
          for (const auto& [key, a] : fired) {
            require(a.q <= std::numeric_limits<uint32_t>::max(), "Gas channel charge overflow");
            counts.add(a.d, uint32_t(a.q), a.gas, a.matched, o.edges);
          }
          for (int b = 0; b < 5; ++b) {
            row.nCells[b] = counts.cells[b];
            row.charge[b] = counts.charge[b];
            row.gasLabels[b] = counts.gasLabels[b];
            row.matchedGasLabels[b] = counts.matchedGasLabels[b];
            if (timeN[b]) {
              double mean = sum[b] / timeN[b];
              row.meanTimeResidual[b] = mean;
              row.rmsTimeResidual[b] = std::sqrt(std::max(0., sum2[b] / timeN[b] - mean * mean));
            }
            hist.cells[b]->Fill(row.nCells[b]);
            hist.charges[b]->Fill(row.charge[b]);
            if (std::isfinite(row.footprintFraction[b])) {
              hist.footprint[b]->Fill(row.footprintFraction[b]);
            }
            if (std::isfinite(row.activeFraction[b])) {
              hist.active[b]->Fill(row.activeFraction[b]);
            }
          }
          row.cell = counts.cell;
          row.total_charge = counts.totalCharge;
          row.cell_far = counts.cellFar;
          row.total_charge_far = counts.totalChargeFar;
          row.cell_close1 = counts.cellClose1;
          row.total_charge_close1 = counts.totalChargeClose1;
          row.cell_close2 = counts.cellClose2;
          row.total_charge_close2 = counts.totalChargeClose2;
          row.max_charge = counts.maxCharge;
          row.cell_with_more_than_2_pe = counts.aboveCharge[0];
          row.cell_with_more_than_3_pe = counts.aboveCharge[1];
          row.cell_with_more_than_4_pe = counts.aboveCharge[2];
          row.cell_with_more_than_5_pe = counts.aboveCharge[3];
          row.cell_with_more_than_6_pe = counts.aboveCharge[4];
          hist.multiplicity.Fill(row.cell);
          hist.charge.Fill(row.total_charge);
          double mom = row.hasAerogel ? row.pAerogel : row.p;
          hist.countsP.Fill(mom, row.cell);
          for (int k = 0; k < 5; ++k) {
            if (std::abs(row.pdg) == species[k]) {
              hist.speciesP[k]->Fill(mom, row.cell);
            }
          }
          require(tracks.Fill() >= 0, "Cannot write gas track");
        }
        require(events.Fill() >= 0, "Cannot write gas event");
        totalTracks += nTracks;
        totalSelected += nSelected;
        totalInvalid += nInvalid;
        if (event < 5 || event % 100 == 0 || event + 1 == ne) {
          std::cout << "[RICH gas] event " << event << ": " << nTracks << " photo-plane tracks, " << nSelected << " selected pairs, " << nInvalid << " invalid projections\n";
        }
      }
      out.file().cd();
      require(tracks.Write() > 0 && pairs.Write() > 0 && events.Write() > 0, "Cannot write gas trees");
      hist.write();
      std::ostringstream cfg;
      cfg << std::setprecision(16) << "association=" << (o.truth ? "truth" : "geometric") << "; sameRing=" << o.sameRing << "; timeWindowNs=" << o.timeWindow << "; coverageSamples=" << o.coverageSamples << "; annulusEdgesCm=";
      for (double d : o.edges) {
        cfg << d << ',';
      }
      cfg << "; processedEvents=" << ne;
      cfg << "; trackTimeResolutionPs=" << trackSigma * 1000 << "; timeSigmaModel=" << (o.combinedTiming ? "combined" : "sptr");
      if (o.timeNSigma > 0) {
        cfg << "; timeNSigma=" << o.timeNSigma << "; sptrOverride=" << o.sptrOverride << "; sptrFile=" << o.sptrFile;
      }
      if (availability) {
        cfg << "; availabilityFile=" << o.availabilityFile << "; availabilityReference=" << (o.availabilityAtGate ? "gate-start" : "track-time");
      }
      if (o.minEmissionRadius > 0 || o.keepDCRInTruth) {
        cfg << "; gasOriginCutCm=" << o.minEmissionRadius << "; keepDCRInTruth=" << o.keepDCRInTruth;
      }
      cfg << "; requireBothReferences=" << o.requireBothReferences;
      TNamed("RCHGasReconstructionConfig", cfg.str().c_str()).Write(); // reuse generic reco-debug histogram renderer
      TNamed("RCHGasReconstructionUnits", "position=cm; momentum=GeV/c; time=ns; angles=rad; charge=all accepted digit contributions, not gas-only PE; truth counts=unique direct labels per cluster; coverage=static projected estimate; legacy radii=0.70,1.00,1.41,2.00 cm; invalid projection=exclude from analysis; missing values=NaN").Write();
    }
    ct->ResetBranchAddresses();
    pt->ResetBranchAddresses();
    at->ResetBranchAddresses();
    kt->ResetBranchAddresses();
    out.finish();
    std::cout << "[RICH gas] " << ne << " events, " << totalTracks << " photo-plane tracks, " << totalSelected << " selected pairs, " << totalInvalid << " invalid projections. Output: " << o.output << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[RICH gas ERROR] " << e.what() << '\n';
    return 1;
  }
}

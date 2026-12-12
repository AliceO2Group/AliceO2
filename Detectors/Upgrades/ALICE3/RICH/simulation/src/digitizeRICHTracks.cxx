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

// Auxiliary MC tracking references, NOT realistic reconstructed tracks.
#include "ITSMFTSimulation/Hit.h"
#include "SimulationDataFormat/MCTrack.h"
#include "SimulationDataFormat/O2DatabasePDG.h"
#include <TFile.h>
#include <TTree.h>
#include <TGeoManager.h>
#include <TGeoNode.h>
#include <TGeoVolume.h>
#include <TGeoMatrix.h>
#include <TGeoArb8.h>
#include <TH1D.h>
#include <TNamed.h>
#include <TParameter.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using Hit = o2::itsmft::Hit;
namespace
{
void require(bool ok, const std::string& error)
{
  if (!ok) {
    throw std::runtime_error(error);
  }
}
constexpr std::array<const char*, 2> branches = {"RCHAerogelTrackHit", "RCHPhotoPlaneTrackHit"};
constexpr std::array<const char*, 2> volumePrefixes = {"RCHAerogelTrackRef", "RCHPhotoPlaneTrackRef"};
constexpr std::array<const char*, 2> outputSuffixes = {"_RCHTracksAerogel.root", "_RCHTracksPhotoPlane.root"};
struct Options {
  fs::path dir = ".", geometry;
  std::array<fs::path, 2> outputs;
  std::string prefix = "o2sim";
  std::array<double, 2> sigmaPs = {50., 50.};
  uint64_t seed = 12345;
  bool smear = true;
};
void help()
{
  std::cout << "o2-rich-track-digitize [--input-dir DIR] [--prefix o2sim] [--geometry FILE]\n"
               "  --track-time-resolution-ps 50 (both surfaces)\n"
               "  --aerogel-time-resolution-ps 50 --photoplane-time-resolution-ps 50\n"
               "  --seed 12345 --no-smearing\n"
               "  --output-aerogel FILE --output-photoplane FILE\n"
               "  Defaults: DIR/o2sim_RCHTracksAerogel.root and DIR/o2sim_RCHTracksPhotoPlane.root\n"
               "  Input must contain both auxiliary branches. Existing outputs are never overwritten.\n";
}
Options parse(int argc, char** argv)
{
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() {
      require(i + 1 < argc, "Missing value for " + a);
      return std::string(argv[++i]);
    };
    auto number = [&]() {
      auto s = value();
      size_t n = 0;
      double x = std::stod(s, &n);
      require(n == s.size() && std::isfinite(x) && x >= 0., "Invalid resolution: " + s);
      return x;
    };
    if (a == "--input-dir") {
      o.dir = value();
    } else if (a == "--prefix") {
      o.prefix = value();
    } else if (a == "--geometry") {
      o.geometry = value();
    } else if (a == "--output-aerogel") {
      o.outputs[0] = value();
    } else if (a == "--output-photoplane") {
      o.outputs[1] = value();
    } else if (a == "--track-time-resolution-ps") {
      double s = number();
      o.sigmaPs = {s, s};
    } else if (a == "--aerogel-time-resolution-ps") {
      o.sigmaPs[0] = number();
    } else if (a == "--photoplane-time-resolution-ps") {
      o.sigmaPs[1] = number();
    } else if (a == "--no-smearing") {
      o.smear = false;
    } else if (a == "--seed") {
      auto s = value();
      size_t n = 0;
      require(!s.empty() && s.find_first_not_of("0123456789") == std::string::npos, "Invalid seed");
      o.seed = std::stoull(s, &n);
      require(n == s.size(), "Invalid seed");
    } else {
      throw std::runtime_error("Unknown option: " + a);
    }
  }
  require(fs::is_directory(o.dir), "Missing input directory: " + o.dir.string());
  if (o.geometry.empty()) {
    o.geometry = o.dir / (o.prefix + "_geometry.root");
  }
  for (int k = 0; k < 2; ++k) {
    if (o.outputs[k].empty()) {
      o.outputs[k] = o.dir / (o.prefix + outputSuffixes[k]);
    }
    o.outputs[k] = fs::weakly_canonical(fs::absolute(o.outputs[k]));
    require(fs::is_directory(o.outputs[k].parent_path()), "Missing output directory: " + o.outputs[k].parent_path().string());
  }
  require(o.outputs[0] != o.outputs[1], "Output paths must be distinct");
  return o;
}
std::unique_ptr<TFile> openInput(const fs::path& path)
{
  std::unique_ptr<TFile> f(TFile::Open(path.c_str(), "READ"));
  require(f && !f->IsZombie(), "Cannot read " + path.string());
  return f;
}
TTree* tree(TFile& f)
{
  auto* t = f.Get<TTree>("o2sim");
  require(t, std::string("Missing o2sim in ") + f.GetName());
  return t;
}
struct Reference {
  int ring, tile;
  double halfThickness;
  TGeoHMatrix matrix;
  std::string path;
};
using RefMap = std::map<int, Reference>;
std::array<RefMap, 2> referenceGeometry(TGeoManager& gm)
{
  std::array<std::vector<Reference>, 2> refs;
  int nTiles = 0;
  std::unordered_map<const TGeoVolume*, bool> memo;
  std::function<bool(TGeoVolume*)> containsRICH = [&](TGeoVolume* v) {
    if (auto i = memo.find(v); i != memo.end()) {
      return i->second;
    }
    bool found = std::string(v->GetName()) == "RICHV";
    for (int i = 0; !found && i < v->GetNdaughters(); ++i) {
      found = containsRICH(v->GetNode(i)->GetVolume());
    }
    memo[v] = found;
    return found;
  };
  std::function<void(TGeoNode*, const TGeoHMatrix&, const std::string&, bool)> walk;
  walk = [&](TGeoNode* node, const TGeoHMatrix& parent, const std::string& prefix, bool inRICH) {
    auto* v = node->GetVolume();
    const std::string name = v->GetName();
    inRICH = inRICH || name == "RICHV";
    if (!inRICH && !containsRICH(v)) {
      return;
    }
    TGeoHMatrix matrix(parent);
    matrix.Multiply(node->GetMatrix());
    std::string path = prefix + "/" + node->GetName();
    int ring = -1, tile = -1, used = 0;
    if (inRICH && std::sscanf(name.c_str(), "RICHPhotoTile_%d_%d%n", &ring, &tile, &used) == 2 && used == int(name.size())) {
      nTiles = std::max(nTiles, tile + 1);
    }
    for (int k = 0; k < 2; ++k) {
      ring = tile = -1;
      used = 0;
      const std::string format = std::string(volumePrefixes[k]) + "_%d_%d%n";
      if (inRICH && std::sscanf(name.c_str(), format.c_str(), &ring, &tile, &used) == 2 && used == int(name.size())) {
        auto* shape = dynamic_cast<TGeoArb8*>(v->GetShape());
        require(shape && shape->GetDz() > 0., "Invalid reference shape: " + name);
        refs[k].push_back({ring, tile, shape->GetDz(), matrix, path});
      }
    }
    for (int i = 0; i < v->GetNdaughters(); ++i) {
      walk(v->GetNode(i), matrix, path, inRICH);
    }
  };
  require(gm.GetTopNode(), "Missing geometry top node");
  walk(gm.GetTopNode(), TGeoHMatrix{}, "", false);
  require(nTiles > 0, "No barrel RICH sensor tiles in geometry");
  std::array<RefMap, 2> result;
  for (int k = 0; k < 2; ++k) {
    for (const auto& r : refs[k]) {
      require(r.ring >= 0 && r.tile >= 0 && r.tile < nTiles, "Invalid reference ring/tile");
      const long long sector = static_cast<long long>(r.ring) * nTiles + r.tile;
      require(sector <= 65535, "Reference sector exceeds Hit detector-ID range");
      require(result[k].emplace(int(sector), r).second, "Duplicate reference sector");
    }
  }
  return result;
}
// PDG database charges use units of e/3. Fall back to the nuclear PDG Z
// encoding for ions missing from the database. Unknown charges remain NaN;
// selection itself is always the actual transport charge, in ProcessHits.
double chargeInE(int pdg)
{
  if (auto* particle = o2::O2DatabasePDG::Instance()->GetParticle(pdg)) {
    return particle->Charge() / 3.;
  }
  const auto code = std::abs(static_cast<long long>(pdg));
  if (code >= 1000000000LL && code <= 1099999999LL) {
    return (pdg < 0 ? -1. : 1.) * ((code / 10000) % 1000);
  }
  return std::numeric_limits<double>::quiet_NaN();
}
struct TrackColumns {
  int n = 0;
  Long64_t event = 0;
  std::vector<int> label, pdg, mother, sector, ring, tile, isPrimary;
  std::vector<double> charge, x, y, z, localX, localY, localZ, px, py, pz, p, eta, phi, t_true, t, vx, vy, vz, pvx, pvy, pvz;
  void bind(TTree& tr)
  {
    tr.Branch("n", &n, "n/I");
    tr.Branch("event", &event, "event/L");
#define B(name) require(tr.Branch(#name, &name), "Cannot create branch " #name)
    B(label);
    B(pdg);
    B(mother);
    B(sector);
    B(ring);
    B(tile);
    B(isPrimary);
    B(charge);
    B(x);
    B(y);
    B(z);
    B(localX);
    B(localY);
    B(localZ);
    B(px);
    B(py);
    B(pz);
    B(p);
    B(eta);
    B(phi);
    B(t_true);
    B(t);
    B(vx);
    B(vy);
    B(vz);
    B(pvx);
    B(pvy);
    B(pvz);
#undef B
  }
  void clear()
  {
    n = 0;
#define C(name) name.clear()
    C(label);
    C(pdg);
    C(mother);
    C(sector);
    C(ring);
    C(tile);
    C(isPrimary);
    C(charge);
    C(x);
    C(y);
    C(z);
    C(localX);
    C(localY);
    C(localZ);
    C(px);
    C(py);
    C(pz);
    C(p);
    C(eta);
    C(phi);
    C(t_true);
    C(t);
    C(vx);
    C(vy);
    C(vz);
    C(pvx);
    C(pvy);
    C(pvz);
#undef C
  }
};
void writeGeometry(TFile& out, const RefMap& refs)
{
  out.cd();
  int sector = 0, ring = 0, tile = 0;
  double halfThickness = 0., translation[3]{}, rotation[9]{};
  std::string path;
  TTree t("RCHReferenceGeometry", "Reference sectors and actual geometry transformations");
  t.Branch("sector", &sector, "sector/I");
  t.Branch("ring", &ring, "ring/I");
  t.Branch("tile", &tile, "tile/I");
  t.Branch("halfThickness", &halfThickness, "halfThickness/D");
  t.Branch("translation", translation, "translation[3]/D");
  t.Branch("rotation", rotation, "rotation[9]/D");
  t.Branch("path", &path);
  for (const auto& [id, r] : refs) {
    sector = id;
    ring = r.ring;
    tile = r.tile;
    halfThickness = r.halfThickness;
    path = r.path;
    std::copy_n(r.matrix.GetTranslation(), 3, translation);
    std::copy_n(r.matrix.GetRotationMatrix(), 9, rotation);
    require(t.Fill() >= 0, "Cannot fill reference geometry");
  }
  require(t.Write() > 0, "Cannot write reference geometry");
}
void processSurface(const Options& o, int k, const RefMap& refs, TTree& ht, TTree& kt, const fs::path& temp)
{
  std::vector<Hit> hv;
  auto* hits = &hv;
  std::vector<o2::MCTrack> tv;
  auto* tracks = &tv;
  ht.SetBranchStatus("*", 0);
  ht.SetBranchStatus((std::string(branches[k]) + "*").c_str(), 1);
  kt.SetBranchStatus("*", 0);
  kt.SetBranchStatus("MCTrack*", 1);
  require(ht.SetBranchAddress(branches[k], &hits) >= 0, "Cannot bind " + std::string(branches[k]));
  require(kt.SetBranchAddress("MCTrack", &tracks) >= 0, "Cannot bind MCTrack");
  TFile out(temp.c_str(), "CREATE");
  require(!out.IsZombie() && out.IsWritable(), "Cannot create " + temp.string());
  TH1D::AddDirectory(kFALSE);
  out.cd();
  // independent streams, so changing one surface resolution does not change the other.
  std::seed_seq seq{uint32_t(o.seed), uint32_t(o.seed >> 32), uint32_t(k)};
  std::mt19937_64 rng(seq);
  std::normal_distribution<double> standardNormal(0., 1.);
  const double sigmaPs = o.smear ? o.sigmaPs[k] : 0.;
  uint64_t total = 0, duplicates = 0, unknownCharges = 0;
  double minMomentum = std::numeric_limits<double>::infinity();
  {
    TrackColumns c;
    TTree tr("tracks", "Auxiliary MC track references, one entry per simulated event");
    c.bind(tr);
    TH1D trueTime("hTrueTime", "True arrival time;Time [ns];Tracks", 1000, -5, 95);
    TH1D smearedTime("hSmearedTime", "Smeared arrival time;Time [ns];Tracks", 1000, -5, 95);
    TH1D residual("hTimeResidual", "Smeared - true time;Residual [ps];Tracks", 200, -std::max(500., 8 * sigmaPs), std::max(500., 8 * sigmaPs));
    TH1D momentum("hMomentum", "Crossing momentum;Momentum [GeV/c];Tracks", 200, 0, 20);
    for (c.event = 0; c.event < ht.GetEntries(); ++c.event) {
      require(ht.GetEntry(c.event) > 0 && kt.GetEntry(c.event) > 0 && hits && tracks, "Cannot read event " + std::to_string(c.event));
      c.clear();
      // Defensive event-wide first-occurrence selection after subevent merging.
      std::map<int, const Hit*> first;
      for (const auto& h : *hits) {
        require(std::isfinite(h.GetTime()), "Invalid reference time");
        auto [it, inserted] = first.emplace(h.GetTrackID(), &h);
        if (!inserted) {
          ++duplicates;
          if (h.GetTime() < it->second->GetTime()) {
            it->second = &h;
          }
        }
      }
      for (const auto& [id, ptr] : first) {
        const auto& h = *ptr;
        require(id >= 0 && size_t(id) < tracks->size(), "Invalid reference MC track ID");
        const auto& mc = tracks->at(id);
        require(mc.GetPdgCode() != 50000050, "Optical photon found in reference branch");
        auto ref = refs.find(h.GetDetectorID());
        require(ref != refs.end(), "Reference sector missing from geometry: " + std::to_string(h.GetDetectorID()));
        const auto& r = ref->second;
        double xyz[3] = {h.GetX(), h.GetY(), h.GetZ()}, local[3]{};
        r.matrix.MasterToLocal(xyz, local);
        // Float hit positions have finite precision. The 20 um tolerance matches the existing geometry mapper.
        require(std::isfinite(local[0]) && std::isfinite(local[1]) && std::isfinite(local[2]) && std::abs(local[2]) <= r.halfThickness + .002, "Hit is inconsistent with reference plane: " + r.path);
        const double px = h.GetPx(), py = h.GetPy(), pz = h.GetPz(), pt = std::hypot(px, py), p = std::hypot(pt, pz);
        require(std::isfinite(p) && p > 0., "Invalid crossing momentum");
        minMomentum = std::min(minMomentum, p);
        const double t = double(h.GetTime()) * 1.e9; // VMC seconds -> ns, as in o2-rich-digitize.
        const double dt = sigmaPs > 0. ? standardNormal(rng) * sigmaPs : 0.;
        const double q = chargeInE(mc.GetPdgCode());
        if (!std::isfinite(q)) {
          ++unknownCharges;
        }
        c.label.push_back(id);
        c.pdg.push_back(mc.GetPdgCode());
        c.mother.push_back(mc.getMotherTrackId());
        c.sector.push_back(ref->first);
        c.ring.push_back(r.ring);
        c.tile.push_back(r.tile);
        c.isPrimary.push_back(mc.isPrimary());
        c.charge.push_back(q);
        c.x.push_back(xyz[0]);
        c.y.push_back(xyz[1]);
        c.z.push_back(xyz[2]);
        c.localX.push_back(local[0]);
        c.localY.push_back(local[1]);
        c.localZ.push_back(local[2]);
        c.px.push_back(px);
        c.py.push_back(py);
        c.pz.push_back(pz);
        c.p.push_back(p);
        c.eta.push_back(pt > 0. ? std::asinh(pz / pt) : std::copysign(std::numeric_limits<double>::infinity(), pz));
        c.phi.push_back(std::atan2(py, px));
        c.t_true.push_back(t);
        c.t.push_back(t + dt / 1000.);
        c.vx.push_back(mc.Vx());
        c.vy.push_back(mc.Vy());
        c.vz.push_back(mc.Vz());
        c.pvx.push_back(mc.Px());
        c.pvy.push_back(mc.Py());
        c.pvz.push_back(mc.Pz());
        trueTime.Fill(t);
        smearedTime.Fill(c.t.back());
        residual.Fill((c.t.back() - t) * 1000.);
        momentum.Fill(p);
        ++c.n;
      }
      total += c.n;
      require(tr.Fill() >= 0, "Cannot write track event");
      if (c.event < 5 || c.event % 100 == 0 || c.event + 1 == ht.GetEntries()) {
        std::cout << "[RICH tracks] " << branches[k] << " event " << c.event << ": " << hits->size() << " input, " << c.n << " tracks\n";
      }
    }
    out.cd();
    require(tr.Write() > 0, "Cannot write tracks tree");
    trueTime.Write();
    smearedTime.Write();
    residual.Write();
    momentum.Write();
    TNamed("RCHTrackReferenceSource", branches[k]).Write();
    TNamed("RCHTrackUnits", "position=cm;momentum=GeV/c;time=ns;charge=e (PDG charge, not ion charge state);sector=ring*nTiles+tile;position=entrance state").Write();
    TParameter<double>("trackTimeResolutionPs", sigmaPs).Write();
    if (total) {
      TParameter<double>("minimumObservedMomentumGeV", minMomentum).Write();
    }
    TNamed("RCHTrackSeed", std::to_string(o.seed).c_str()).Write();
    std::cout << "[RICH tracks] " << branches[k] << ": " << total << " tracks, " << duplicates << " duplicate entries removed, " << unknownCharges << " unknown PDG charges; time residual RMS = " << residual.GetStdDev() << " ps\n";
    if (total) {
      std::cout << "[RICH tracks] Minimum observed crossing momentum: " << minMomentum << " GeV/c\n";
    }
  }
  writeGeometry(out, refs);
  out.Close();
  ht.ResetBranchAddresses();
  kt.ResetBranchAddresses();
}
} // namespace
int main(int argc, char** argv)
{
  if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
    help();
    return 0;
  }
  std::array<fs::path, 2> temporary, outputs;
  std::array<bool, 2> ownTemp{}, published{};
  try {
    const auto o = parse(argc, argv);
    outputs = o.outputs;
    for (int k = 0; k < 2; ++k) {
      require(!fs::exists(outputs[k]) && !fs::is_symlink(outputs[k]), "Output already exists: " + outputs[k].string());
      temporary[k] = outputs[k];
      temporary[k] += ".partial";
      require(!fs::exists(temporary[k]) && !fs::is_symlink(temporary[k]), "Partial output already exists: " + temporary[k].string());
    }
    require(temporary[0] != outputs[1] && temporary[1] != outputs[0], "Output and partial paths collide");
    require(Hit::Class() && o2::MCTrack::Class(), "Missing native O2 ROOT dictionaries");
    auto hf = openInput(o.dir / (o.prefix + "_HitsRCH.root"));
    auto kf = openInput(o.dir / (o.prefix + "_Kine.root"));
    auto* ht = tree(*hf);
    auto* kt = tree(*kf);
    require(ht->GetEntries() == kt->GetEntries(), "Hits and kinematics event counts differ");
    for (auto* b : branches) {
      require(ht->GetBranch(b), std::string("Missing branch ") + b + "; rerun simulation with updated RICH");
    }
    require(fs::is_regular_file(o.geometry), "Missing simulation geometry: " + o.geometry.string());
    auto* gm = TGeoManager::Import(o.geometry.c_str());
    require(gm, "Cannot import geometry");
    auto refs = referenceGeometry(*gm);
    for (int k = 0; k < 2; ++k) {
      std::cout << "[RICH tracks] " << branches[k] << ": " << refs[k].size() << " reference tiles\n";
      ownTemp[k] = true;
      processSurface(o, k, refs[k], *ht, *kt, temporary[k]);
    }
    for (int k = 0; k < 2; ++k) {
      require(!fs::exists(outputs[k]) && !fs::is_symlink(outputs[k]), "Output appeared during processing");
      fs::rename(temporary[k], outputs[k]);
      ownTemp[k] = false;
      published[k] = true;
    }
    for (const auto& p : outputs) {
      std::cout << "[RICH tracks] Output: " << p << '\n';
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[RICH tracks ERROR] " << e.what() << '\n';
    for (int k = 0; k < 2; ++k) {
      std::error_code ec;
      if (ownTemp[k]) {
        fs::remove(temporary[k], ec);
      }
      if (published[k]) {
        fs::remove(outputs[k], ec);
      }
    }
    return 1;
  }
}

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

// Event-by-event RICH digitization of existing O2 simulation files; no Cling macro.
#include "RICHBase/DigitizationGeometry.h"
#include "RICHSimulation/Digitizer.h"
#include "RICHSimulation/Readout.h"
#include "RICHSimulation/ContinuousPulseSpool.h"
#include "RICHSimulation/ElectronicsResponse.h"
#include "RICHBase/ResolutionTable.h"
#include <set>
#include <fstream>
#include "DataFormatsRICH/Digit.h"
#include "ITSMFTSimulation/Hit.h"
#include "SimulationDataFormat/MCTrack.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"
#include <TFile.h>
#include <TTree.h>
#include <TGeoManager.h>
#include <TH1D.h>
#include <TGraph.h>
#include <TNamed.h>
#include <TParameter.h>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sstream>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <unistd.h>
#include <TDirectory.h>
namespace fs = std::filesystem;
using namespace o2::rich;
using Truth = o2::dataformats::MCTruthContainer<o2::MCCompLabel>;
namespace
{
struct Options {
  fs::path dir = ".", geometry, output;
  std::string prefix = "o2sim";
  DigitizerConfig config;
  ReadoutConfig readout;
  ElectronicsConfig electronics;
  bool advanced = false;
  fs::path libraryDir;
  std::string sptrFile, gateFile, offsetFile, collisionFile, probabilityFile, dcrFile;
  int legacyRecovery = 15, legacyResponse = 50;
  bool saveStream = false;
  double rateMHz = 0.;
  double triggerWidth = -1., triggerOffset = std::numeric_limits<double>::quiet_NaN();
  double gatePreFraction = 0.25;
  std::string triggerWidthFile, triggerOffsetFile;
  bool densityFile = false;
};
void help()
{
  std::cout << "o2-rich-digitize [--input-dir DIR] [--prefix o2sim] [--geometry FILE] [--output FILE]\n"
               "  --no-pde --no-dead-regions --no-smearing --keep-reentries --photons-only\n"
               "  --sptr-ns 0.100 --mip-ns 0.100 --min-wavelength-nm 0 --seed 12345\n"
               "  --pde-file FILE  (wavelength nm, PDE percent; optional extra columns)\n"
               "  --sptr-file FILE (ring [tile] sigma_ns)\n"
               "  --pulse-mode --continuous --dcr-mhz N (MHz per SiPM)\n"
               "  --response-model off|sipm|alcor|sipm_plus_alcor --electronics-config FILE\n"
               "  --waveform-method library_hybrid|full (default library_hybrid for nonzero DCR)\n"
               "  --response-library-dir DIR (or RICH_RESPONSE_LIBRARY_DIR; default beside source geometry)\n"
               "  --electronics-param libraryHistories=10000 (nonempty histories per pool)\n"
               "  --electronics-param key=value (repeatable); --trigger-mode continuous|veto|reset\n"
               "  --trigger-width-ns N --trigger-offset-ns N (inherit acquisition gate if omitted)\n"
               "  --trigger-width-file FILE --trigger-offset-file FILE (ring [tile] value)\n"
               "  --gate-width-ns N --gate-offset-ns N --gate-width-file FILE (ring [tile] width_ns)\n"
               "  --gate-pre-fraction N (default 0.25, range 0..1; applies to acquisition and trigger windows)\n"
               "  Gate/trigger offsets (including tables) are additional shifts of the asymmetric windows.\n"
               "  --collision-spacing-ns N --collision-rate-mhz N --collision-times-file FILE\n"
               "  --prehistory-ns N --event-tail-ns N --max-pulses N --save-pulse-stream\n"
               "  Continuous output is disk-buffered; max-pulses guards working buffers, not total retained pulses.\n"
               "  RICH_PULSE_SPOOL_DIR: optional scratch directory (default output directory).\n"
               "  --gate-offset-file FILE (ring [tile] offset_ns); --gate-mode leading-edge|overlap\n"
               "  --dcr-file FILE (ring [tile] total_MHz_per_SiPM)\n"
               "  --legacy-probability-file FILE --legacy-recovery-ns 15 --legacy-response-ps 50\n"
               "  Default output: DIR/o2sim_digitsRCH.root. Existing output is never overwritten.\n";
}
Options parse(int argc, char** argv)
{
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (++i >= argc) {
        throw std::runtime_error("Missing value for " + a);
      }
      return argv[i];
    };
    auto number = [&]() {
      auto v = value();
      size_t n = 0;
      double x = std::stod(v, &n);
      if (n != v.size() || !std::isfinite(x)) {
        throw std::runtime_error("Invalid number: " + v);
      }
      return x;
    };
    if (a == "--input-dir") {
      o.dir = value();
    } else if (a == "--prefix") {
      o.prefix = value();
    } else if (a == "--geometry") {
      o.geometry = value();
    } else if (a == "--output") {
      o.output = value();
    } else if (a == "--pde-file") {
      o.config.pdeFile = value();
    } else if (a == "--no-pde") {
      o.config.usePDE = false;
    } else if (a == "--no-dead-regions") {
      o.config.useDeadRegions = false;
    } else if (a == "--no-smearing") {
      o.config.useTimeSmearing = false;
    } else if (a == "--keep-reentries") {
      o.config.rejectPhotonReentries = false;
    } else if (a == "--photons-only") {
      o.config.photonsOnly = true;
    } else if (a == "--sptr-ns") {
      o.config.sptrNs = number();
    } else if (a == "--mip-ns") {
      o.config.mipNs = number();
    } else if (a == "--min-wavelength-nm") {
      o.config.minWavelengthNm = number();
    } else if (a == "--sptr-file" || a == "--single-photon-time-resolution-file") {
      o.sptrFile = value();
    } else if (a == "--pulse-mode") {
      o.advanced = true;
    } else if (a == "--continuous") {
      o.readout.continuous = true;
    } else if (a == "--dcr-mhz") {
      o.readout.dcr = number();
    } else if (a == "--dcr-mhz-mm2") {
      o.readout.dcr = number() * 100 * Segmentation::Active * Segmentation::Active;
      std::cerr << "[RICH] Legacy density input converted to total MHz per SiPM\n";
    } else if (a == "--response-model") {
      o.electronics.model = value();
    } else if (a == "--waveform-method") {
      o.electronics.waveformMethod = value();
    } else if (a == "--response-library-dir") {
      o.libraryDir = value();
    } else if (a == "--trigger-mode") {
      o.electronics.trigger = value();
    } else if (a == "--electronics-config") {
      loadElectronicsConfig(o.electronics, value());
    } else if (a == "--electronics-param") {
      auto v = value();
      auto eq = v.find('=');
      if (eq == std::string::npos) {
        throw std::runtime_error("Expected electronics key=value");
      }
      setElectronicsParameter(o.electronics, v.substr(0, eq), v.substr(eq + 1));
    } else if (a == "--sipm-on-ns" || a == "--integration-ns") {
      throw std::runtime_error("Fixed channel busy/integration model removed; use --response-model and electronics configuration");
    } else if (a == "--gate-width-ns") {
      o.readout.gate = number();
    } else if (a == "--gate-offset-ns") {
      o.readout.offset = number();
    } else if (a == "--gate-pre-fraction") {
      o.gatePreFraction = number();
      if (o.gatePreFraction < 0. || o.gatePreFraction > 1.) {
        throw std::runtime_error("Invalid gate pre-fraction (expected 0..1)");
      }
    } else if (a == "--no-continuous") {
      o.readout.continuous = false;
    } else if (a == "--no-dcr") {
      o.readout.dcr = 0.;
      o.dcrFile.clear();
      o.densityFile = false;
    } else if (a == "--dcr-file" || a == "--dcr-density-file") {
      o.dcrFile = value();
      o.densityFile = a == "--dcr-density-file";
    } else if (a == "--trigger-width-ns") {
      o.triggerWidth = number();
      if (o.triggerWidth < 0) {
        throw std::runtime_error("Invalid trigger width");
      }
    } else if (a == "--trigger-offset-ns") {
      o.triggerOffset = number();
    } else if (a == "--trigger-width-file") {
      o.triggerWidthFile = value();
    } else if (a == "--trigger-offset-file") {
      o.triggerOffsetFile = value();
    } else if (a == "--gate-mode") {
      auto m = value();
      if (m != "leading-edge" && m != "overlap") {
        throw std::runtime_error("Invalid gate mode");
      }
      o.readout.overlap = m == "overlap";
    } else if (a == "--no-sipm-response") {
      o.electronics.model = "off";
      o.electronics.trigger = "continuous";
      o.probabilityFile.clear();
    } else if (a == "--no-gate") {
      o.readout.gate = 0.;
      o.gateFile.clear();
      o.readout.overlap = false;
      o.electronics.trigger = "continuous";
    } else if (a == "--save-pulse-stream") {
      o.saveStream = true;
    } else if (a == "--gate-offset-file") {
      o.offsetFile = value();
    } else if (a == "--legacy-probability-file") {
      o.probabilityFile = value();
    } else if (a == "--legacy-recovery-ns") {
      auto n = number();
      if (n < 1 || n > 1000 || n != int(n)) {
        throw std::runtime_error("Invalid legacy recovery");
      }
      o.legacyRecovery = int(n);
    } else if (a == "--legacy-response-ps") {
      auto n = number();
      if (n < 1 || n > 1000 || n != int(n)) {
        throw std::runtime_error("Invalid legacy response");
      }
      o.legacyResponse = int(n);
    } else if (a == "--gate-width-file") {
      o.gateFile = value();
    } else if (a == "--collision-spacing-ns") {
      o.readout.spacing = number();
    } else if (a == "--collision-rate-mhz") {
      o.rateMHz = number();
    } else if (a == "--collision-times-file") {
      o.collisionFile = value();
    } else if (a == "--prehistory-ns") {
      o.readout.prehistory = number();
    } else if (a == "--event-tail-ns") {
      o.readout.tail = number();
    } else if (a == "--max-pulses") {
      auto n = number();
      if (n < 1 || n > 100000000 || std::floor(n) != n) {
        throw std::runtime_error("Invalid max-pulses");
      }
      o.readout.maxPulses = size_t(n);
    } else if (a == "--seed") {
      auto v = value();
      size_t n = 0;
      if (v.empty() || v.front() == '-') {
        throw std::runtime_error("Invalid seed");
      }
      o.config.seed = std::stoull(v, &n);
      if (n != v.size()) {
        throw std::runtime_error("Invalid seed");
      }
    } else {
      throw std::runtime_error("Unknown option: " + a);
    }
  }
  validateReadout(o.readout);
  validateElectronics(o.electronics);
  if (o.readout.overlap && o.electronics.model != "sipm" && o.electronics.model != "sipm_plus_alcor") {
    throw std::runtime_error("Overlap gate requires a waveform model");
  }
  if (o.electronics.trigger != "continuous" && o.electronics.model == "off") {
    throw std::runtime_error("Trigger veto/reset requires electronics response");
  }
  if (o.electronics.trigger != "continuous" && o.readout.overlap) {
    throw std::runtime_error("Overlap readout cannot be combined with trigger veto/reset");
  }
  if (o.rateMHz < 0 || (!o.collisionFile.empty() && o.rateMHz > 0) || (!o.readout.continuous && (o.rateMHz > 0 || !o.collisionFile.empty()))) {
    throw std::runtime_error("Collision rate/file requires continuous mode; choose only one");
  }
  o.advanced = o.advanced || o.readout.continuous || o.readout.dcr > 0 || o.electronics.model != "off" || o.readout.gate > 0 || !o.gateFile.empty() || !o.dcrFile.empty();
  if (!o.probabilityFile.empty() && (o.readout.continuous || o.electronics.model != "off" || !o.dcrFile.empty())) {
    throw std::runtime_error("Legacy probability model requires isolated events, no waveform/TDC response");
  }
  o.advanced = o.advanced || !o.probabilityFile.empty() || o.saveStream;
  o.config.separatePulses = o.advanced && o.probabilityFile.empty();
  if (o.geometry.empty()) {
    o.geometry = o.dir / (o.prefix + "_geometry.root");
  }
  if (o.output.empty()) {
    o.output = o.dir / (o.prefix + "_digitsRCH.root");
  }
  if (o.libraryDir.empty()) {
    if (const char* dir = std::getenv("RICH_RESPONSE_LIBRARY_DIR")) {
      o.libraryDir = dir;
    }
  }
  return o;
}
std::unique_ptr<TFile> openInput(const fs::path& p)
{
  std::unique_ptr<TFile> f(TFile::Open(p.c_str(), "READ"));
  if (!f || f->IsZombie()) {
    throw std::runtime_error("Cannot read " + p.string());
  }
  return f;
}
TTree* tree(TFile& f)
{
  auto* t = f.Get<TTree>("o2sim");
  if (!t) {
    throw std::runtime_error(std::string("Missing o2sim tree in ") + f.GetName());
  }
  return t;
}
// ROOT is used only for persistence; replay never reads a tree per channel.
// This schema contains primitive vectors, so it needs no new ROOT dictionary.
std::string libraryKey(double rate, double duration, const ElectronicsConfig& c, uint64_t seed, size_t histories)
{
  std::ostringstream s;
  s << std::setprecision(17) << analogDescription(c) << "; rateMHz=" << rate << "; durationNs=" << duration << "; histories=" << histories << "; seed=" << seed;
  return s.str();
}
std::string keyHash(const std::string& s)
{
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char x : s) {
    h ^= x;
    h *= 1099511628211ULL;
  }
  std::ostringstream o;
  o << std::hex << std::setw(16) << std::setfill('0') << h;
  return o.str();
}
DarkResponseLibrary loadLibrary(const fs::path& path, const std::string& key, double rate, double duration, size_t n)
{
  TDirectory::TContext context;
  auto f = openInput(path);
  auto* meta = f->Get<TNamed>("RCHDarkLibraryConfig");
  auto* t = f->Get<TTree>("RCHDarkHistories");
  if (!meta || key != meta->GetTitle() || !t || t->GetEntries() != Long64_t(n)) {
    throw std::runtime_error("Incompatible response library: " + path.string());
  }
  ULong64_t primaries = 0, noEdge = 0;
  std::vector<double> time, gain, parentTime, rise, fall;
  std::vector<unsigned> parent, primary, charge, edgePrimaries, edgeParent, edgeLeading;
  auto *pt = &time, *pg = &gain, *ppt = &parentTime, *pr = &rise, *pf = &fall;
  auto *pp = &parent, *pprimary = &primary, *pc = &charge, *pep = &edgePrimaries, *pepar = &edgeParent, *pel = &edgeLeading;
#define BIND(name, ptr)                   \
  if (t->SetBranchAddress(name, ptr) < 0) \
    throw std::runtime_error("Missing/invalid library branch " name);
  BIND("primaries", &primaries)
  BIND("noEdge", &noEdge)
  BIND("avalancheTime", &pt)
  BIND("avalancheGain", &pg)
  BIND("parentTime", &ppt)
  BIND("parent", &pp)
  BIND("primary", &pprimary)
  BIND("rise", &pr)
  BIND("fall", &pf)
  BIND("charge", &pc)
  BIND("edgePrimaries", &pep)
  BIND("edgeParent", &pepar)
  BIND("edgeLeadingPrimary", &pel)
#undef BIND
  DarkResponseLibrary lib;
  lib.rateMHz = rate;
  lib.durationNs = duration;
  lib.histories.reserve(n);
  size_t total = 0;
  for (Long64_t i = 0; i < t->GetEntries(); ++i) {
    if (t->GetEntry(i) <= 0 || !pt || !pg || !ppt || !pp || !pprimary || !pr || !pf || !pc || !pep || !pepar || !pel) {
      throw std::runtime_error("Unreadable response history");
    }
    size_t na = pt->size(), ne = pr->size();
    if (na > 5000000 - total || !primaries || primaries > na || noEdge > primaries || pg->size() != na || ppt->size() != na || pp->size() != na || pprimary->size() != na || pf->size() != ne || pc->size() != ne || pep->size() != ne || pepar->size() != ne || pel->size() != ne) {
      throw std::runtime_error("Invalid response history vector sizes");
    }
    total += na;
    DarkHistory h;
    h.primaries = primaries;
    h.noEdge = noEdge;
    h.avalanches.reserve(na);
    h.edges.reserve(ne);
    size_t counted = 0, classified = noEdge;
    std::vector<bool> seen(primaries, false);
    for (size_t j = 0; j < na; ++j) {
      double a = pt->at(j), g = pg->at(j), p = ppt->at(j);
      unsigned id = pp->at(j), isPrimary = pprimary->at(j);
      if (!std::isfinite(a) || !std::isfinite(g) || !std::isfinite(p) || p < 0 || p >= duration || a < p || g < 0 || id >= primaries || isPrimary > 1 || (j && a < pt->at(j - 1)) || (isPrimary && (a != p || seen[id]))) {
        throw std::runtime_error("Invalid library avalanche");
      }
      if (isPrimary) {
        ++counted;
        seen[id] = true;
      }
      h.avalanches.push_back({a, g, p, id, bool(isPrimary)});
    }
    for (size_t j = 0; j < ne; ++j) {
      double a = pr->at(j), b = pf->at(j);
      unsigned q = pc->at(j), p = pep->at(j), id = pepar->at(j), lead = pel->at(j);
      if (!std::isfinite(a) || !std::isfinite(b) || a < 0 || b < a || (j && a < pf->at(j - 1)) || p > q || q > na || lead > 1 || lead > p || (q && id >= primaries)) {
        throw std::runtime_error("Invalid library excursion");
      }
      classified += p;
      h.edges.push_back({a, b, q, p, id, bool(lead)});
    }
    if (counted != primaries || classified != primaries) {
      throw std::runtime_error("Invalid library primary accounting");
    }
    lib.histories.push_back(std::move(h));
  }
  t->ResetBranchAddresses();
  return lib;
}
void writeLibrary(const fs::path& path, const std::string& key, const DarkResponseLibrary& lib)
{
  // Unique temporary file. Simultaneous jobs may generate the same deterministic
  // cache; the final rename is atomic on the same filesystem.
  auto tmp = path;
  tmp += ".partial." + std::to_string(getpid());
  TDirectory::TContext context;
  try {
    {
      TFile f(tmp.c_str(), "CREATE");
      if (f.IsZombie() || !f.IsWritable()) {
        throw std::runtime_error("Cannot create response library " + tmp.string());
      }
      TNamed config("RCHDarkLibraryConfig", key.c_str());
      if (config.Write() <= 0) {
        throw std::runtime_error("Cannot write library configuration");
      }
      TTree t("RCHDarkHistories", "Precomputed finite nonempty single-SiPM dark histories");
      ULong64_t primaries = 0, noEdge = 0;
      std::vector<double> time, gain, parentTime, rise, fall;
      std::vector<unsigned> parent, primary, charge, edgePrimaries, edgeParent, edgeLeading;
      t.Branch("primaries", &primaries, "primaries/l");
      t.Branch("noEdge", &noEdge, "noEdge/l");
      t.Branch("avalancheTime", &time);
      t.Branch("avalancheGain", &gain);
      t.Branch("parentTime", &parentTime);
      t.Branch("parent", &parent);
      t.Branch("primary", &primary);
      t.Branch("rise", &rise);
      t.Branch("fall", &fall);
      t.Branch("charge", &charge);
      t.Branch("edgePrimaries", &edgePrimaries);
      t.Branch("edgeParent", &edgeParent);
      t.Branch("edgeLeadingPrimary", &edgeLeading);
      for (const auto& h : lib.histories) {
        primaries = h.primaries;
        noEdge = h.noEdge;
        time.clear();
        gain.clear();
        parentTime.clear();
        parent.clear();
        primary.clear();
        rise.clear();
        fall.clear();
        charge.clear();
        edgePrimaries.clear();
        edgeParent.clear();
        edgeLeading.clear();
        for (const auto& x : h.avalanches) {
          time.push_back(x.time);
          gain.push_back(x.gain);
          parentTime.push_back(x.parentTime);
          parent.push_back(x.parent);
          primary.push_back(x.primary);
        }
        for (const auto& e : h.edges) {
          rise.push_back(e.rise);
          fall.push_back(e.fall);
          charge.push_back(e.charge);
          edgePrimaries.push_back(e.primaries);
          edgeParent.push_back(e.parent);
          edgeLeading.push_back(e.leadingPrimary);
        }
        if (t.Fill() < 0) {
          throw std::runtime_error("Cannot write response history");
        }
      }
      if (t.Write() <= 0) {
        throw std::runtime_error("Cannot write response library tree");
      }
      f.Flush();
      if (f.TestBit(TFile::kWriteError)) {
        throw std::runtime_error("Response library write error");
      }
    }
    fs::rename(tmp, path);
  } catch (...) {
    std::error_code ec;
    fs::remove(tmp, ec);
    throw;
  }
}
// All bank entries start at zero (finite prehistory, just like the full mode).
// A longer bank is prefix-trimmed to the exact frame length, not padded with
// extra dark counts. Use a handful of duration classes rather than one per hit.
class LibraryCache
{
 public:
  LibraryCache(fs::path dir, const ElectronicsConfig& c, uint64_t seed, size_t cap, double nominal) : mDir(std::move(dir)), mConfig(c), mSeed(seed ^ 0x5d1b3c58a11a6e31ULL), mCap(cap), mNominal(std::max(25., std::ceil(nominal / 25.) * 25.)) {}
  DarkResponseLibrary& bank(double rate, double duration)
  {
    double length = mNominal;
    while (length < duration) {
      length *= 2.;
      if (!std::isfinite(length)) {
        throw std::runtime_error("Invalid library duration");
      }
    }
    auto id = std::make_pair(rate, length);
    auto it = mBanks.find(id);
    if (it != mBanks.end()) {
      return *it->second;
    }
    // Bound the in-memory bank and prefix caches. Persisted files remain reusable.
    if (mBanks.size() >= 8) {
      mFrames.clear();
      mBanks.clear();
      mStored = 0;
    }
    // Long late-hit windows may need a larger bank. Bound the total number
    // of stored avalanches without changing the requested physical frame.
    double mean = rate * .001 * length;
    if (!std::isfinite(mean) || mean <= 0) {
      throw std::runtime_error("Invalid library DCR/length");
    }
    double expectedPerHistory = mean / (-std::expm1(-mean)) * (1. + mConfig.promptXT / (1. - mConfig.promptXT) + mConfig.delayedXT / (1. - mConfig.delayedXT) + mConfig.afterpulse);
    if (expectedPerHistory > 3000000.) {
      throw std::runtime_error("Single response history exceeds library memory budget");
    }
    size_t histories = std::min<size_t>(mConfig.libraryHistories, std::max<size_t>(1, size_t(3000000. / expectedPerHistory)));
    if (histories < mConfig.libraryHistories) {
      std::cout << "[RICH library] Long frame: using " << histories << " of " << mConfig.libraryHistories << " requested histories to bound memory; test convergence" << std::endl;
    }
    fs::create_directories(mDir);
    auto key = libraryKey(rate, length, mConfig, mSeed, histories);
    std::ostringstream name;
    name << "SiPM_response_DCR" << std::setprecision(8) << rate << "MHz_" << length << "ns_" << keyHash(key) << ".root";
    auto path = mDir / name.str();
    mFiles.insert(path.filename().string());
    DarkResponseLibrary lib;
    if (fs::exists(path)) {
      std::cout << "[RICH library] Loading " << path << " (DCR=" << rate << " MHz, " << length << " ns)" << std::endl;
      lib = loadLibrary(path, key, rate, length, histories);
    } else {
      std::cout << "[RICH library] Generating " << histories << " nonempty histories at " << rate << " MHz, " << length << " ns: " << path << std::endl;
      // Independent, deterministic RNG per configuration; no change to the
      // signal or dark selection RNG streams during cache generation/loading.
      lib = generateDarkLibrary(rate, length, histories, mConfig, mSeed ^ std::stoull(keyHash(key), nullptr, 16), mCap, [](size_t i, size_t n) {
        if (i == n || i % 1000 == 0) {
          std::cout << "[RICH library] Histories " << i << "/" << n << std::endl;
        }
      });
      writeLibrary(path, key, lib);
      std::cout << "[RICH library] Saved " << path << std::endl;
    }
    size_t stored = 0;
    for (const auto& h : lib.histories) {
      stored += h.avalanches.size();
    }
    if (mStored + stored > 5000000) {
      mFrames.clear();
      mBanks.clear();
      mStored = 0;
    }
    mStored += stored;
    auto inserted = mBanks.emplace(id, std::make_unique<DarkResponseLibrary>(std::move(lib)));
    return *inserted.first->second;
  }
  DarkLibraryFrame& frame(double rate, double duration)
  {
    auto& b = bank(rate, duration);
    auto id = std::make_tuple(rate, b.durationNs, duration);
    auto it = mFrames.find(id);
    if (it != mFrames.end()) {
      return *it->second;
    }
    if (mFrames.size() >= 8) {
      mFrames.clear();
    }
    auto inserted = mFrames.emplace(id, std::make_unique<DarkLibraryFrame>(b, duration, mConfig));
    return *inserted.first->second;
  }
  const fs::path& directory() const { return mDir; }
  const std::set<std::string>& files() const { return mFiles; }

 private:
  fs::path mDir;
  const ElectronicsConfig& mConfig;
  uint64_t mSeed;
  size_t mCap;
  double mNominal;
  size_t mStored = 0;
  std::set<std::string> mFiles;
  std::map<std::pair<double, double>, std::unique_ptr<DarkResponseLibrary>> mBanks;
  std::map<std::tuple<double, double, double>, std::unique_ptr<DarkLibraryFrame>> mFrames;
};
void run(const Options& o, const fs::path& temporary)
{
  // Force the native dictionaries to be linked, rather than asking Cling to parse O2 headers.
  if (!o2::itsmft::Hit::Class() || !o2::MCTrack::Class() || !Digit::Class() || !Truth::Class()) {
    throw std::runtime_error("Missing native ROOT dictionary");
  }
  if (!fs::is_regular_file(o.geometry)) {
    throw std::runtime_error("Missing simulation geometry: " + o.geometry.string());
  }
  auto* gm = TGeoManager::Import(o.geometry.c_str());
  if (!gm) {
    throw std::runtime_error("Could not import geometry");
  }
  DigitizationGeometry geometry(*gm);
  auto dc = o.config;
  auto rc = o.readout;
  ResolutionTable sptr(o.sptrFile), gateWidths(o.gateFile), gateOffsets(o.offsetFile, true), dcrRates(o.dcrFile), triggerWidthTable(o.triggerWidthFile), triggerOffsetTable(o.triggerOffsetFile, true);
  std::vector<double> centres, widths, offsets, triggerWidths, triggerOffsets;
  for (const auto& m : geometry.modules()) {
    const auto* t = m.l2g.GetTranslation();
    centres.push_back(std::hypot(std::hypot(t[0], t[1]), t[2]) / 29.9792458);
    widths.push_back(gateWidths.get(m.ring, m.tile, o.readout.gate));
    // Convert the before-arrival fraction into a centre shift for this module width.
    const double gateBaseOffset = gateOffsets.get(m.ring, m.tile, o.readout.offset);
    offsets.push_back(gateBaseOffset + (0.5 - o.gatePreFraction) * widths.back());
    if (!o.dcrFile.empty()) {
      rc.moduleDCR.push_back(dcrRates.get(m.ring, m.tile, rc.dcr) * (o.densityFile ? 100 * Segmentation::Active * Segmentation::Active : 1.));
    }
    triggerWidths.push_back(triggerWidthTable.get(m.ring, m.tile, o.triggerWidth < 0 ? widths.back() : o.triggerWidth));
    // Inherit only the base offset, not the already shifted acquisition centre.
    const double triggerBaseOffset = triggerOffsetTable.get(m.ring, m.tile, std::isfinite(o.triggerOffset) ? o.triggerOffset : gateBaseOffset);
    triggerOffsets.push_back(triggerBaseOffset + (0.5 - o.gatePreFraction) * triggerWidths.back());
    if (!o.sptrFile.empty()) {
      dc.moduleSPTR.push_back(sptr.get(m.ring, m.tile, dc.sptrNs));
    }
  }
  if (o.electronics.trigger != "continuous" && std::none_of(triggerWidths.begin(), triggerWidths.end(), [](double w) { return w > 0; })) {
    throw std::runtime_error("Trigger veto/reset requires a positive trigger gate width");
  }
  if (o.readout.overlap && std::none_of(widths.begin(), widths.end(), [](double w) { return w > 0; })) {
    throw std::runtime_error("Overlap gate requires an enabled acquisition gate");
  }
  if (!o.probabilityFile.empty() && std::any_of(widths.begin(), widths.end(), [](double w) { return w <= 0; })) {
    throw std::runtime_error("Legacy probability model requires positive gate widths in all modules");
  }
  if (o.electronics.model != "off" && (rc.dcr > 0 || !rc.moduleDCR.empty()) && o.readout.prehistory < 10 * o.electronics.slowNs + o.electronics.clockNs * (1.5 * o.electronics.interpolation + o.electronics.conversionOverhead)) {
    std::cerr << "[RICH WARNING] Short DCR prehistory: discriminator/TDC initial state may not be stationary; test prehistory convergence.\n";
  }
  Digitizer digitizer(dc);
  std::mt19937_64 electronicsRng(dc.seed ^ 0x94d049bb133111ebULL), darkRng(dc.seed ^ 0x9e3779b97f4a7c15ULL), collisionRng(dc.seed ^ 0xd1b54a32d192ed03ULL);
  std::cout << "[RICH] Modules: " << geometry.modules().size() << "; channels: " << geometry.modules().size() * Segmentation::NChannels << std::endl;
  auto fh = openInput(o.dir / (o.prefix + "_HitsRCH.root"));
  auto fk = openInput(o.dir / (o.prefix + "_Kine.root"));
  auto* th = tree(*fh);
  auto* tk = tree(*fk);
  if (th->GetEntries() != tk->GetEntries()) {
    throw std::runtime_error("Hits and kinematics event counts differ");
  }
  const auto nEvents = th->GetEntries();
  std::vector<double> times(nEvents, 0.);
  if (o.readout.continuous) {
    if (!o.collisionFile.empty()) {
      std::ifstream in(o.collisionFile);
      for (auto& t : times) {
        if (!(in >> t) || !std::isfinite(t)) {
          throw std::runtime_error("Invalid collision time file (one absolute ns time per event)");
        }
      }
      std::string extra;
      if (in >> extra) {
        throw std::runtime_error("Extra collision time rows");
      }
    } else {
      for (size_t i = 1; i < times.size(); ++i) {
        times[i] = times[i - 1] + (o.rateMHz > 0 ? std::exponential_distribution<double>(o.rateMHz / 1000.)(collisionRng) : o.readout.spacing);
      }
    }
    for (size_t i = 1; i < times.size(); ++i) {
      if (!(times[i] > times[i - 1])) {
        throw std::runtime_error("Collision times must increase strictly");
      }
    }
  }
  const bool useLibrary = o.electronics.waveformMethod == "library_hybrid" && (o.electronics.model == "sipm" || o.electronics.model == "sipm_plus_alcor");
  std::unique_ptr<LibraryCache> library;
  if (useLibrary && !times.empty()) {
    std::set<double> rates;
    for (size_t m = 0; m < centres.size(); ++m) {
      double rate = rc.moduleDCR.empty() ? rc.dcr : rc.moduleDCR[m];
      if (rate > 0) {
        rates.insert(rate);
      }
    }
    if (!rates.empty()) {
      double lo = times.front() - o.readout.prehistory, hi = times.back() + o.readout.tail;
      for (size_t m = 0; m < centres.size(); ++m) {
        if (widths[m] > 0) {
          lo = std::min(lo, times.front() + centres[m] + offsets[m] - widths[m] / 2 - o.readout.prehistory);
          hi = std::max(hi, times.back() + centres[m] + offsets[m] + widths[m] / 2);
        }
        if (o.electronics.trigger != "continuous" && triggerWidths[m] > 0) {
          lo = std::min(lo, times.front() + centres[m] + triggerOffsets[m] - triggerWidths[m] / 2 - o.readout.prehistory);
          hi = std::max(hi, times.back() + centres[m] + triggerOffsets[m] + triggerWidths[m] / 2);
        }
      }
      fs::path dir = o.libraryDir.empty() ? fs::canonical(o.geometry).parent_path() / "RICH_response_libraries" : fs::absolute(o.libraryDir);
      library = std::make_unique<LibraryCache>(dir, o.electronics, dc.seed, o.readout.maxPulses, hi - lo);
      std::cout << "[RICH] Waveform method: library_hybrid; cache " << dir << std::endl;
      for (double rate : rates) {
        if (rate * .001 * Segmentation::NChannels * (hi - lo) > double(o.readout.maxPulses)) {
          throw std::runtime_error("Nominal module DCR interval exceeds --max-pulses; reduce event batch or rate");
        }
        library->bank(rate, hi - lo);
      }
    }
  }
  if (!library && (o.electronics.model == "sipm" || o.electronics.model == "sipm_plus_alcor")) {
    std::cout << "[RICH] Waveform method: full (explicit full mode or no dark noise)" << std::endl;
  }
  // Use user-owned vectors, as in normal O2 ROOT readers.
  std::vector<o2::itsmft::Hit> hv;
  auto* hits = &hv;
  std::vector<o2::MCTrack> tv;
  auto* tracks = &tv;
  th->SetBranchStatus("*", 0);
  th->SetBranchStatus("RCHHit*", 1);
  tk->SetBranchStatus("*", 0);
  tk->SetBranchStatus("MCTrack*", 1);
  if (th->SetBranchAddress("RCHHit", &hits) < 0 || tk->SetBranchAddress("MCTrack", &tracks) < 0) {
    throw std::runtime_error("Cannot bind RCHHit or MCTrack");
  }
  TFile out(temporary.c_str(), "CREATE");
  if (out.IsZombie() || !out.IsWritable()) {
    throw std::runtime_error("Cannot create output");
  }
  out.cd();
  std::vector<Digit> digits;
  Truth parents, direct;
  TTree digitsTree("o2sim", "RICH digits, one entry per simulated event");
  if (!digitsTree.Branch("RCHDigit", &digits) || !digitsTree.Branch("RCHDigitMCTruth", &parents, 32000, 0) || !digitsTree.Branch("RCHDigitHitTruth", &direct, 32000, 0)) {
    throw std::runtime_error("Cannot create output branches");
  }
  std::vector<ULong64_t> pulseIDs;
  std::vector<unsigned> darkCounts;
  if (o.advanced) {
    digitsTree.Branch("RCHPulseID", &pulseIDs);
    digitsTree.Branch("RCHDarkCount", &darkCounts);
  }
  int module = 0, ring = 0, tile = 0, volumeNumber = 0;
  double translation[3]{}, rotation[9]{}, halfThickness = 0.;
  std::string path;
  TTree modules("RCHModules", "Module index and actual TGeo transformation");
  modules.Branch("module", &module, "module/I");
  modules.Branch("ring", &ring, "ring/I");
  modules.Branch("tile", &tile, "tile/I");
  modules.Branch("volumeNumber", &volumeNumber, "volumeNumber/I");
  modules.Branch("path", &path);
  modules.Branch("translation", translation, "translation[3]/D");
  modules.Branch("rotation", rotation, "rotation[9]/D");
  modules.Branch("halfThickness", &halfThickness, "halfThickness/D");
  for (const auto& m : geometry.modules()) {
    ring = m.ring;
    tile = m.tile;
    path = m.path;
    volumeNumber = m.volumeNumber;
    halfThickness = m.halfThickness;
    for (int j = 0; j < 3; ++j) {
      translation[j] = m.l2g.GetTranslation()[j];
    }
    for (int j = 0; j < 9; ++j) {
      rotation[j] = m.l2g.GetRotationMatrix()[j];
    }
    modules.Fill();
    ++module;
  }
  Long64_t event = 0;
  DigitizationStats s;
  TTree statsTree("RCHDigitizationStats", "Event counts at each response stage");
  statsTree.Branch("event", &event, "event/L");
  // ROOT's /l leaf type is unsigned 64 bit.
#define STAT(name) statsTree.Branch(#name, &s.name, #name "/l")
  STAT(input);
  STAT(optical);
  STAT(nonOptical);
  STAT(skippedNonOptical);
  STAT(reentries);
  STAT(dead);
  STAT(invalidEnergy);
  STAT(wavelengthCut);
  STAT(pdeRejected);
  STAT(accepted);
  STAT(acceptedOptical);
  STAT(digits);
#undef STAT
  TH1D before("hWavelengthActive", "Photons on active area;Wavelength [nm];Entries", 1300, 0, 1300);
  TH1D after("hWavelengthAccepted", "Detected photons;Wavelength [nm];Entries", 1300, 0, 1300);
  TH1D residual("hTimeResidual", "Digit time - earliest true time;Time residual [ns];Digits", 400, -2., 2.);
  TH1D time("hDigitTime", "Digit timestamp;Time [ns];Digits", 1000, -5., 95.);
  TH1D charge("hDigitCharge", "Accepted contributions;Charge [contributions];Digits", 101, -.5, 100.5);
  TH1D rawTime("hRawHitTime", "Raw RICH hit time converted to ns;Time [ns];Hits", 1000, -5., 95.);
  double collisionTime = 0.;
  ULong64_t lostBusy = 0, generatedDark = 0;
  uint64_t pulseID = 0;
  ElectronicsStats breakdown;
  std::vector<ElectronicsStats> moduleStats(centres.size());
  ULong64_t acquiredCopies = 0, discardedLibraryPulses = 0;
  TTree timeline("RCHCollisionTimes", "Absolute collision time in ns");
  timeline.Branch("event", &event, "event/L");
  timeline.Branch("timeNs", &collisionTime, "timeNs/D");
  std::vector<DigitizationStats> storedStats;
  std::vector<Pulse> stream;
  // Optional pre-acquisition pulse diagnostic; ordered within each module/frame.
  TTree pulseTree("RCHReadoutPulses", "Physical output pulses before acquisition");
  ULong64_t pid = 0;
  int originEvent = -1, frameEvent = -1, pm = 0, pr = 0, pc = 0;
  unsigned pq = 0, pdark = 0;
  bool leadingPrimary = true;
  double ptrue = 0, ptime = 0, pbusy = 0;
  std::vector<int> originEvents, originTracks;
  if (o.saveStream) {
    pulseTree.Branch("id", &pid, "id/l");
    pulseTree.Branch("event", &originEvent, "event/I");
    pulseTree.Branch("frameEvent", &frameEvent, "frameEvent/I");
    pulseTree.Branch("module", &pm, "module/I");
    pulseTree.Branch("row", &pr, "row/I");
    pulseTree.Branch("column", &pc, "column/I");
    pulseTree.Branch("charge", &pq, "charge/i");
    pulseTree.Branch("dark", &pdark, "dark/i");
    pulseTree.Branch("trueTimeNs", &ptrue, "trueTimeNs/D");
    pulseTree.Branch("timeNs", &ptime, "timeNs/D");
    pulseTree.Branch("busyUntilNs", &pbusy, "busyUntilNs/D");
    pulseTree.Branch("fallTimeNs", &pbusy, "fallTimeNs/D");
    pulseTree.Branch("leadingPrimary", &leadingPrimary, "leadingPrimary/O");
    pulseTree.Branch("sourceEvents", &originEvents);
    pulseTree.Branch("sourceTracks", &originTracks);
  }
  double lostProbability = 0, noiseProbability = 0;
  if (!o.probabilityFile.empty() && o.readout.dcr > 0) {
    auto graphFile = openInput(o.probabilityFile);
    auto suffix = "Nphotons0Recovery" + std::to_string(o.legacyRecovery) + "nsSigmaResponse" + std::to_string(o.legacyResponse) + "ps";
    auto evaluate = [&](const std::string& name) {
      auto* g = graphFile->Get<TGraph>(name.c_str());
      if (!g || g->GetN() < 2) {
        throw std::runtime_error("Missing probability graph " + name);
      }
      double x = o.readout.dcr * 1000. / (100 * Segmentation::Active * Segmentation::Active);
      auto range = std::minmax_element(g->GetX(), g->GetX() + g->GetN());
      if (x < *range.first || x > *range.second) {
        throw std::runtime_error("DCR outside supplied graph range (kHz/mm2)");
      }
      double v = g->Eval(x);
      if (!std::isfinite(v) || v < 0 || v > 1) {
        throw std::runtime_error("Invalid probability graph value");
      }
      return v;
    };
    lostProbability = evaluate("gAlreadyFiredSignals" + suffix);
    noiseProbability = evaluate("gOnSignals" + suffix);
    out.cd();
  }
  auto savePulses = [&](const std::vector<Pulse>& pulses) {for(const auto& q:pulses){if (!o.saveStream) { break; }
      const auto& c=q.channel;
      pid=q.id;
      originEvent=q.event;
      frameEvent=o.readout.continuous?-1:int(event);
      pm=c.module;
      pr=c.row;
      pc=c.column;
      pq=c.charge;
      pdark=q.dark;
      ptrue=c.trueTimeNs;
      ptime=c.timeNs;
      pbusy=q.highUntilNs;
      leadingPrimary=q.leadingPrimary;
      originEvents.clear();
      originTracks.clear();
      for(int id:c.hitTracks){originEvents.push_back(q.event);
        originTracks.push_back(id);
      }for(auto [ev,id]:q.directExtra){originEvents.push_back(ev);
        originTracks.push_back(id);
      }if (pulseTree.Fill() < 0) { throw std::runtime_error("Cannot write pre-gate pulse"); }
    } };
  auto emit = [&](const Pulse& q, double t0) {
    const auto& c = q.channel;
    auto xyz = geometry.global(c.module, digitizer.segmentation().columnCenter(c.column), digitizer.segmentation().rowCenter(c.row));
    unsigned idx = digits.size();
    digits.emplace_back(c.module, c.row, c.column, c.charge, c.timeNs - t0, xyz[0], xyz[1], xyz[2]);
    std::set<std::pair<int, int>> pp(q.parentExtra.begin(), q.parentExtra.end()), hh(q.directExtra.begin(), q.directExtra.end());
    for (int id : c.parentTracks) {
      pp.emplace(q.event, id);
    }
    for (int id : c.hitTracks) {
      hh.emplace(q.event, id);
    }
    parents.addNoLabelIndex(idx);
    direct.addNoLabelIndex(idx);
    for (auto [ev, id] : pp) {
      parents.addElement(idx, o2::MCCompLabel(id, ev, 0));
    }
    for (auto [ev, id] : hh) {
      direct.addElement(idx, o2::MCCompLabel(id, ev, 0));
    }
    ++acquiredCopies;
    pulseIDs.push_back(q.id);
    darkCounts.push_back(q.dark);
    residual.Fill(c.timeNs - c.trueTimeNs);
    time.Fill(c.timeNs - t0);
    charge.Fill(c.charge);
  };
  TTree busyTree("RCHReadoutBusyIntervals", "Simulated discriminator-high and all-TDC-busy intervals");
  int bm = 0, br = 0, bc = 0, bf = -1, reason = 0;
  double bs = 0, be = 0;
  if (o.saveStream && o.electronics.model != "off") {
    busyTree.Branch("module", &bm, "module/I");
    busyTree.Branch("row", &br, "row/I");
    busyTree.Branch("column", &bc, "column/I");
    busyTree.Branch("frameEvent", &bf, "frameEvent/I");
    busyTree.Branch("reason", &reason, "reason/I");
    busyTree.Branch("startNs", &bs, "startNs/D");
    busyTree.Branch("endNs", &be, "endNs/D");
  }
  std::function<void(const BusyInterval&)> saveBusy;
  if (o.saveStream && o.electronics.model != "off") {
    saveBusy = [&](const BusyInterval& b) {
      bm = b.module;
      br = b.row;
      bc = b.column;
      bf = o.readout.continuous ? -1 : int(event);
      reason = b.reason;
      bs = b.start;
      be = b.end;
      if (busyTree.Fill() < 0) {
        throw std::runtime_error("Cannot write busy interval");
      }
    };
  }
  std::vector<std::vector<TriggerGate>> triggerGates(centres.size());
  if (o.electronics.trigger != "continuous") {
    for (size_t m = 0; m < centres.size(); ++m) {
      if (triggerWidths[m] > 0) {
        auto& g = triggerGates[m];
        if (o.readout.continuous) {
          for (double t : times) {
            g.push_back({t + centres[m] + triggerOffsets[m] - triggerWidths[m] / 2, t + centres[m] + triggerOffsets[m] + triggerWidths[m] / 2});
          }
        } else {
          g.push_back({centres[m] + triggerOffsets[m] - triggerWidths[m] / 2, centres[m] + triggerOffsets[m] + triggerWidths[m] / 2});
        }
      }
    }
  }
  auto gate = [&](const Pulse& q, double t0) {
    int m = q.channel.module;
    return acquired(q.channel.timeNs, t0, centres[m], widths[m], offsets[m], q.highUntilNs - q.channel.trueTimeNs, o.readout.overlap);
  };
  auto keepPulse = [&](const Pulse& q) {
    int m = q.channel.module;
    return o.readout.continuous ? anyCollisionGate(q.channel.timeNs, q.highUntilNs - q.channel.trueTimeNs, times, centres[m], widths[m], offsets[m], o.readout.overlap) : (gate(q, 0.) && (widths[m] > 0 || q.event >= 0 || q.channel.timeNs >= 0.));
  };
  auto progressStart = std::chrono::steady_clock::now(), lastProgress = progressStart;
  auto elapsedSeconds = [&]() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - progressStart).count();
  };
  auto darkAndResponse = [&](std::vector<Pulse>& pulses, double begin, double end, ContinuousPulseSpool* spool = nullptr, double minGate = 0., double maxGate = 0.) {
    // Process a whole time history for each independent module. This is NOT a
    // reset at collisions or time blocks; TDC/SiPM state survives every collision.
    std::vector<std::vector<Pulse>> perModule(centres.size());
    for (auto& q : pulses) {
      perModule.at(q.channel.module).push_back(std::move(q));
    }
    pulses.clear();
    if (spool) {
      std::vector<Pulse>().swap(pulses);
    }
    for (size_t m = 0; m < perModule.size(); ++m) {
      auto& v = perModule[m];
      double lo = begin, hi = end;
      const auto& g = triggerGates[m];
      if (!g.empty()) {
        lo = std::min(lo, g.front().start - o.readout.prehistory);
        hi = std::max(hi, g.back().end);
      }
      auto lookup = [&](int moduleIndex) -> const std::vector<TriggerGate>& {
        return triggerGates.at(moduleIndex);
      };
      double rate = rc.moduleDCR.empty() ? rc.dcr : rc.moduleDCR[m];
      if (library && rate > 0 && hi > lo) {
        if (rate * .001 * Segmentation::NChannels * (hi - lo) > double(o.readout.maxPulses)) {
          throw std::runtime_error("Module DCR interval exceeds --max-pulses; reduce event batch or rate");
        }
        auto& frame = library->frame(rate, hi - lo);
        ElectronicsStats local;
        std::function<bool(const Pulse&)> keep;
        std::function<bool(double, double, double)> candidate;
        if (!o.saveStream) {
          keep = keepPulse;
          // Only dark-only output allocation/jitter is skipped here. Every rising
          // edge has already updated the discriminator/TDC state and counters.
          if (widths[m] > 0) {
            candidate = [&, m](double rise, double fall, double bound) {
              double width = widths[m] + 2 * bound, duration = fall - rise;
              return o.readout.continuous ? anyCollisionGate(rise, duration, times, centres[m], width, offsets[m], o.readout.overlap) : acquired(rise, 0., centres[m], width, offsets[m], duration, o.readout.overlap);
            };
          }
        }
        simulateLibraryModule(v, int(m), lo, frame, o.electronics, dc, darkRng, electronicsRng, o.readout.maxPulses, lookup, local, saveBusy, keep, candidate);
        generatedDark += local.dark;
        breakdown.add(local);
        moduleStats[m].add(local);
        discardedLibraryPulses += local.recorded - v.size();
      } else {
        size_t before = v.size();
        addDarkModule(v, int(m), lo, hi, rc, dc, darkRng);
        generatedDark += v.size() - before;
        simulateElectronics(v, o.electronics, electronicsRng, o.readout.maxPulses, lookup, breakdown, &moduleStats, saveBusy);
      }
      // Save pre-gate output if requested, but retain in RAM only pulses that
      // can be acquired by at least one event. Secondary tails may extend beyond hi.
      for (auto& q : v) {
        q.id = pulseID++;
      }
      savePulses(v);
      if (spool) {
        v.erase(std::remove_if(v.begin(), v.end(), [&](const Pulse& q) {
                  return !keepPulse(q);
                }),
                v.end());
        spool->appendModule(v, times, centres[m], widths[m], offsets[m], o.readout.overlap, minGate, maxGate);
      } else {
        for (auto& q : v) {
          if (keepPulse(q)) {
            if (pulses.size() >= o.readout.maxPulses) {
              throw std::runtime_error("Retained pulse limit exceeded; shorten collision batch or use a gate");
            }
            pulses.push_back(std::move(q));
          }
        }
      }
      std::vector<Pulse>().swap(v);
      auto now = std::chrono::steady_clock::now();
      if (now - lastProgress >= std::chrono::seconds(5) || (o.readout.continuous && m + 1 == perModule.size())) {
        std::cout << "[RICH progress] " << (o.readout.continuous ? "continuous timeline" : "event " + std::to_string(event + 1) + "/" + std::to_string(nEvents)) << ": modules " << m + 1 << "/" << perModule.size() << ", cumulative dark primaries=" << generatedDark << ", retained=" << (spool ? spool->retained() : pulses.size()) << (spool ? " (disk-buffered)" : "") << ", elapsed=" << elapsedSeconds() << " s" << std::endl;
        lastProgress = now;
      }
    }
    if (!spool) {
      std::stable_sort(pulses.begin(), pulses.end(), [](auto& a, auto& b) {
        return a.channel.timeNs < b.channel.timeNs;
      });
    }
    lostBusy = breakdown.signalNoEdge + breakdown.darkNoEdge + breakdown.signalTdcLost + breakdown.darkTdcLost;
  };
  auto fillAdvanced = [&]() {
    s.digits = digits.size();
    if (digitsTree.Fill() < 0 || statsTree.Fill() < 0) {
      throw std::runtime_error("Failed writing advanced event");
    }
  };
  uint64_t totalInput = 0, totalAccepted = 0, totalDigits = 0, totalOptical = 0, totalAcceptedOptical = 0;
  for (event = 0; event < th->GetEntries(); ++event) {
    if (event > o2::MCCompLabel::maxEventID()) {
      throw std::runtime_error("Event ID exceeds MCCompLabel capacity");
    }
    if (th->GetEntry(event) <= 0 || tk->GetEntry(event) <= 0 || !hits || !tracks) {
      throw std::runtime_error("Cannot read event " + std::to_string(event));
    }
    std::vector<ResponseHit> response;
    response.reserve(hits->size());
    for (size_t i = 0; i < hits->size(); ++i) {
      const auto& h = hits->at(i);
      int tid = h.GetTrackID();
      if (tid < 0 || size_t(tid) >= tracks->size() || tid > o2::MCCompLabel::maxTrackID()) {
        throw std::runtime_error("Invalid hit track ID at event " + std::to_string(event));
      }
      const auto& tr = tracks->at(tid);
      bool optical = tr.GetPdgCode() == 50000050;
      int parent = optical ? tr.getMotherTrackId() : tid;
      if (parent >= 0 && (size_t(parent) >= tracks->size() || parent > o2::MCCompLabel::maxTrackID())) {
        throw std::runtime_error("Invalid optical parent track ID");
      }
      const std::array<double, 3> xyz{h.GetX(), h.GetY(), h.GetZ()};
      auto m = geometry.locate(h.GetDetectorID(), xyz);
      if (m.module < 0) {
        std::ostringstream err;
        err << "Unmapped hit event=" << event << " index=" << i << " rawID=" << h.GetDetectorID() << " xyz=" << xyz[0] << "," << xyz[1] << "," << xyz[2] << ". Check geometry file matches simulation.";
        throw std::runtime_error(err.str());
      }
      // Detector::ProcessHits stores VMC TrackPosition.T() in seconds; IOTOF uses the same conversion.
      double ns = double(h.GetTime()) * 1.e9;
      rawTime.Fill(ns);
      // Surface tolerance in geometry mapping is not an active-area extension.
      response.push_back({m.module, tid, parent, optical, m.local[0], m.local[1], ns, h.GetE()});
    }
    auto result = digitizer.process(response);
    s = result.stats;
    digits.clear();
    parents.clear();
    direct.clear();
    for (double l : result.activeWavelengths) {
      before.Fill(l);
    }
    for (double l : result.acceptedWavelengths) {
      after.Fill(l);
    }
    if (o.advanced) {
      double t0 = times.at(event);
      collisionTime = t0;
      timeline.Fill();
      std::vector<Pulse> pulses;
      pulses.reserve(result.channels.size());
      for (auto& c : result.channels) {
        c.trueTimeNs += t0;
        c.timeNs += t0;
        Pulse q;
        q.channel = std::move(c);
        q.event = int(event);
        pulses.push_back(std::move(q));
      }
      if (pulses.size() > o.readout.maxPulses) {
        throw std::runtime_error("Signal pulse limit exceeded");
      }
      totalInput += s.input;
      totalOptical += s.optical;
      totalAccepted += s.accepted;
      totalAcceptedOptical += s.acceptedOptical;
      if (o.readout.continuous) {
        if (pulses.size() > o.readout.maxPulses - stream.size()) {
          throw std::runtime_error("Continuous pulse limit exceeded");
        }
        for (auto& q : pulses) {
          stream.push_back(std::move(q));
        }
        storedStats.push_back(s);
      } else {
        double begin = -o.readout.prehistory, end = o.readout.tail;
        for (size_t m = 0; m < widths.size(); ++m) {
          if (widths[m] > 0) {
            begin = std::min(begin, centres[m] + offsets[m] - widths[m] / 2 - o.readout.prehistory);
            end = std::max(end, centres[m] + offsets[m] + widths[m] / 2);
          }
        }
        for (auto& q : pulses) {
          begin = std::min(begin, q.channel.trueTimeNs - o.readout.prehistory);
          end = std::max(end, q.channel.trueTimeNs);
        }
        if (o.probabilityFile.empty()) {
          darkAndResponse(pulses, begin, end);
        } else {
          // Legacy independent probabilities: signal channels are reserved even when lost;
          // at most one noise pulse per remaining channel. No time-domain recovery claim.
          std::vector<std::set<int>> occupied(centres.size());
          for (auto& q : pulses) {
            occupied[q.channel.module].insert(Segmentation::channel(q.channel.row, q.channel.column));
          }
          std::uniform_real_distribution<double> uniform(0., 1.);
          pulses.erase(std::remove_if(pulses.begin(), pulses.end(), [&](const Pulse& q) {
                         if (uniform(darkRng) >= lostProbability) {
                           return false;
                         }
                         lostBusy += q.channel.charge;
                         breakdown.signalNoEdge += q.channel.charge;
                         return true;
                       }),
                       pulses.end());
          for (size_t m = 0; m < centres.size(); ++m) {
            double prob = std::min(1., widths[m] * noiseProbability);
            if (prob == 0) {
              continue;
            }
            int free = Segmentation::NChannels - int(occupied[m].size());
            int n = std::binomial_distribution<int>(free, prob)(darkRng);
            if (size_t(n) > o.readout.maxPulses - pulses.size()) {
              throw std::runtime_error("Legacy noise pulse limit exceeded");
            }
            // uniform subset without replacement of non-reserved channels
            for (int k = 0; k < Segmentation::NChannels && n > 0; ++k) {
              if (occupied[m].count(k)) {
                continue;
              }
              if (uniform(darkRng) < double(n) / free) {
                Pulse q;
                q.dark = 1;
                q.channel.module = int(m);
                q.channel.row = k / Segmentation::NColumns;
                q.channel.column = k % Segmentation::NColumns;
                q.channel.charge = 1;
                q.channel.trueTimeNs = q.channel.timeNs = centres[m] + offsets[m] + (uniform(darkRng) - .5) * widths[m];
                pulses.push_back(std::move(q));
                --n;
                ++generatedDark;
              }
              --free;
            }
          }
          sortPulses(pulses);
          for (auto& q : pulses) {
            q.id = pulseID++;
          }
          savePulses(pulses);
        }
        pulseIDs.clear();
        darkCounts.clear();
        for (const auto& q : pulses) {
          if (gate(q, 0.) && (widths[q.channel.module] > 0 || q.event >= 0 || q.channel.timeNs >= 0.)) {
            emit(q, 0.);
          }
        }
        fillAdvanced();
        totalDigits += s.digits;
      }
      std::cout << "[RICH progress] Event " << event + 1 << "/" << nEvents << (o.readout.continuous ? " collected" : " digitized") << ": hits=" << s.input << ", accepted=" << s.accepted;
      if (!o.readout.continuous) {
        std::cout << ", digits=" << s.digits << ", cumulative dark primaries=" << generatedDark;
      }
      std::cout << ", elapsed=" << elapsedSeconds() << " s" << std::endl;
      continue;
    }
    for (const auto& c : result.channels) {
      auto xyz = geometry.global(c.module, digitizer.segmentation().columnCenter(c.column), digitizer.segmentation().rowCenter(c.row));
      unsigned idx = digits.size();
      digits.emplace_back(c.module, c.row, c.column, c.charge, c.timeNs, xyz[0], xyz[1], xyz[2]);
      for (int tid : c.parentTracks) {
        parents.addElement(idx, o2::MCCompLabel(tid, int(event), 0));
      }
      for (int tid : c.hitTracks) {
        direct.addElement(idx, o2::MCCompLabel(tid, int(event), 0));
      }
      residual.Fill(c.timeNs - c.trueTimeNs);
      time.Fill(c.timeNs);
      charge.Fill(c.charge);
    }
    if (digitsTree.Fill() < 0 || statsTree.Fill() < 0) {
      throw std::runtime_error("Failed writing event");
    }
    totalInput += s.input;
    totalOptical += s.optical;
    totalAccepted += s.accepted;
    totalAcceptedOptical += s.acceptedOptical;
    totalDigits += s.digits;
    std::cout << "Event " << event << ": hits=" << s.input << " optical=" << s.optical << " reentries=" << s.reentries << " dead=" << s.dead << " PDE rejected=" << s.pdeRejected << " accepted optical=" << s.acceptedOptical << " accepted=" << s.accepted << " digits=" << s.digits << '\n';
  }
  if (o.advanced && o.readout.continuous && !times.empty()) {
    std::cout << "[RICH progress] Processing continuous timeline for " << nEvents << " events" << std::endl;
    double begin = times.front() - o.readout.prehistory, end = times.back() + o.readout.tail;
    double minGate = 0., maxGate = 0.;
    for (size_t m = 0; m < widths.size(); ++m) {
      if (widths[m] > 0) {
        minGate = std::min(minGate, centres[m] + offsets[m] - widths[m] / 2);
        maxGate = std::max(maxGate, centres[m] + offsets[m] + widths[m] / 2);
      }
    }
    begin = std::min(begin, times.front() + minGate - o.readout.prehistory);
    end = std::max(end, times.back() + maxGate);
    for (const auto& q : stream) {
      begin = std::min(begin, q.channel.trueTimeNs - o.readout.prehistory);
      end = std::max(end, q.channel.trueTimeNs);
    }
    // Module electronics still run over the full timeline, without resetting
    // at collisions. Buffer only acquired digital pulses on disk, by event.
    fs::path scratch = fs::absolute(temporary).parent_path();
    if (const char* dir = std::getenv("RICH_PULSE_SPOOL_DIR"); dir && *dir) {
      scratch = fs::absolute(dir);
    }
    std::cout << "[RICH] Continuous pulse scratch directory: " << scratch << std::endl;
    ContinuousPulseSpool spool(scratch, times.size(), o.readout.maxPulses);
    darkAndResponse(stream, begin, end, &spool, minGate, maxGate);
    spool.finish();
    std::cout << "[RICH] Continuous pulse buffer: " << spool.retained() << " retained physical pulses, " << spool.copies() << " event copies, " << spool.bytes() << " scratch bytes" << std::endl;
    // Restore the original event-wise output, stable timestamp order and
    // truth labels. The per-event vector is released on each iteration.
    for (event = 0; event < nEvents; ++event) {
      double t0 = times[event];
      s = storedStats[event];
      digits.clear();
      parents.clear();
      direct.clear();
      pulseIDs.clear();
      darkCounts.clear();
      auto recorded = spool.readEvent(size_t(event));
      for (const auto& q : recorded) {
        emit(q, t0);
      }
      fillAdvanced();
      totalDigits += s.digits;
      std::cout << "[RICH progress] Continuous event " << event + 1 << "/" << nEvents << " written: digits=" << s.digits << std::endl;
    }
    if (acquiredCopies != spool.copies()) {
      throw std::runtime_error("Continuous pulse spool output count mismatch");
    }
  }
  out.cd();
  if (o.advanced) {
    timeline.Write();
    if (o.saveStream) {
      pulseTree.Write();
      if (o.electronics.model != "off") {
        busyTree.Write();
      }
    }
    TTree summary("RCHReadoutSummary", "Job-level response statistics");
    ULong64_t np = pulseID + discardedLibraryPulses, signalLost = breakdown.signalNoEdge + breakdown.signalTdcLost, darkLost = breakdown.darkNoEdge + breakdown.darkTdcLost, integrated = breakdown.signalMerged + breakdown.darkMerged;
    summary.Branch("darkGenerated", &generatedDark, "darkGenerated/l");
    summary.Branch("busyLost", &lostBusy, "busyLost/l");
    summary.Branch("physicalPulses", &np, "physicalPulses/l");
    summary.Branch("acquiredCopies", &acquiredCopies, "acquiredCopies/l");
    summary.Branch("signalLostBusy", &signalLost, "signalLostBusy/l");
    summary.Branch("darkLostBusy", &darkLost, "darkLostBusy/l");
    summary.Branch("integratedContributions", &integrated, "integratedContributions/l");
    summary.Fill();
    summary.Write();
    if (o.electronics.model != "off") {
      TTree losses("RCHElectronicsLosses", "Primary avalanche outcomes by module, before acquisition; secondary counts separate");
      ElectronicsStats es;
      losses.Branch("module", &module, "module/I");
#define E_STAT(x) losses.Branch(#x, &es.x, #x "/l")
      E_STAT(signal);
      E_STAT(dark);
      E_STAT(secondary);
      E_STAT(signalEdges);
      E_STAT(darkEdges);
      E_STAT(signalRecorded);
      E_STAT(darkRecorded);
      E_STAT(signalMerged);
      E_STAT(darkMerged);
      E_STAT(signalNoEdge);
      E_STAT(darkNoEdge);
      E_STAT(signalTdcLost);
      E_STAT(darkTdcLost);
      E_STAT(signalVeto);
      E_STAT(darkVeto);
      E_STAT(edges);
      E_STAT(recorded);
#undef E_STAT
      for (module = 0; module < int(moduleStats.size()); ++module) {
        es = moduleStats[module];
        losses.Fill();
      }
      losses.Write();
    }
  }

  if (o.advanced || !o.sptrFile.empty()) {
    TTree settings("RCHReadoutModules", "Readout calibration, actual module centres");
    double centre = 0, width = 0, sigma = 0, dcr = 0, triggerCentre = 0, triggerWidth = 0;
    settings.Branch("module", &module, "module/I");
    settings.Branch("centreNs", &centre, "centreNs/D");
    settings.Branch("gateWidthNs", &width, "gateWidthNs/D");
    settings.Branch("sptrNs", &sigma, "sptrNs/D");
    settings.Branch("dcrMHzPerSiPM", &dcr, "dcrMHzPerSiPM/D");
    settings.Branch("triggerCentreNs", &triggerCentre, "triggerCentreNs/D");
    settings.Branch("triggerWidthNs", &triggerWidth, "triggerWidthNs/D");
    for (module = 0; module < int(centres.size()); ++module) {
      centre = centres[module] + offsets[module];
      width = widths[module];
      triggerCentre = centres[module] + triggerOffsets[module];
      triggerWidth = o.electronics.trigger == "continuous" ? 0. : triggerWidths[module];
      sigma = dc.moduleSPTR.empty() ? dc.sptrNs : dc.moduleSPTR[module];
      dcr = rc.moduleDCR.empty() ? rc.dcr : rc.moduleDCR[module];
      settings.Fill();
    }
    settings.Write();
  }
  TGraph pde;
  pde.SetName("gPDE");
  pde.SetTitle("Input PDE;Wavelength [nm];PDE");
  for (auto [x, y] : digitizer.pdeTable()) {
    pde.SetPoint(pde.GetN(), x, y);
  }
  std::ostringstream cfg;
  cfg << "geometry=" << o.geometry << "; seed=" << o.config.seed << "; PDE=" << o.config.usePDE << "; dead=" << o.config.useDeadRegions << "; smearing=" << o.config.useTimeSmearing << "; rejectReentries=" << o.config.rejectPhotonReentries << "; photonsOnly=" << o.config.photonsOnly << "; sptrNs=" << o.config.sptrNs << "; mipNs=" << o.config.mipNs << "; minWavelengthNm=" << o.config.minWavelengthNm << "; PDE file=" << o.config.pdeFile;
  if (o.advanced || !o.sptrFile.empty()) {
    cfg << "; pulseMode=" << o.advanced << "; continuous=" << o.readout.continuous << "; dcrMHzPerSiPM=" << o.readout.dcr << "; " << electronicsDescription(o.electronics) << "; gateWidthNs=" << o.readout.gate << "; gateOffsetNs=" << o.readout.offset << "; gatePreFraction=" << o.gatePreFraction << "; gateFile=" << o.gateFile << "; sptrFile=" << o.sptrFile << "; spacingNs=" << o.readout.spacing << "; rateMHz=" << o.rateMHz << "; collisionFile=" << o.collisionFile << "; prehistoryNs=" << o.readout.prehistory << "; tailNs=" << o.readout.tail << "; offsetFile=" << o.offsetFile << "; legacyProbabilityFile=" << o.probabilityFile << "; legacyRecoveryNs=" << o.legacyRecovery << "; legacyResponsePs=" << o.legacyResponse << "; savePulseStream=" << o.saveStream << "; dcrFile=" << o.dcrFile << "; dcrDensityFile=" << o.densityFile << "; triggerWidthNs=" << o.triggerWidth << "; triggerOffsetNs=" << o.triggerOffset << "; triggerWidthFile=" << o.triggerWidthFile << "; triggerOffsetFile=" << o.triggerOffsetFile << "; gateMode=" << (o.readout.overlap ? "overlap" : "leading-edge");
  }
  if (o.electronics.model == "sipm" || o.electronics.model == "sipm_plus_alcor") {
    cfg << "; waveformMethod=" << (library ? "library_hybrid" : "full");
  }
  if (library) {
    cfg << "; libraryHistories=" << o.electronics.libraryHistories << "; responseLibraryDir=" << library->directory() << "; responseLibraryFiles=";
    for (const auto& file : library->files()) {
      cfg << file << ",";
    }
  }
  TNamed settings("RCHDigitizerConfig", cfg.str().c_str());
  if (digitsTree.Write() <= 0 || modules.Write() <= 0 || statsTree.Write() <= 0 || before.Write() <= 0 || after.Write() <= 0 || residual.Write() <= 0 || time.Write() <= 0 || charge.Write() <= 0 || rawTime.Write() <= 0 || pde.Write() <= 0 || settings.Write() <= 0) {
    throw std::runtime_error("Failed writing output objects");
  }
  out.Flush();
  if (out.TestBit(TFile::kWriteError)) {
    throw std::runtime_error("ROOT output write error");
  }
  th->ResetBranchAddresses();
  tk->ResetBranchAddresses();
  std::cout << "[RICH] Total: hits=" << totalInput << " optical=" << totalOptical << " accepted optical=" << totalAcceptedOptical << " accepted=" << totalAccepted << " digits=" << totalDigits << "\n";
}
} // namespace
int main(int argc, char** argv)
{
  if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
    help();
    return 0;
  }
  fs::path temp;
  bool ownTemp = false;
  try {
    auto o = parse(argc, argv);
    if (fs::exists(o.output)) {
      throw std::runtime_error("Output already exists: " + o.output.string());
    }
    temp = o.output;
    temp += ".partial";
    if (fs::exists(temp)) {
      throw std::runtime_error("Partial file already exists: " + temp.string());
    }
    ownTemp = true;
    run(o, temp);
    if (fs::exists(o.output)) {
      throw std::runtime_error("Output appeared during processing; refusing overwrite");
    }
    fs::rename(temp, o.output);
    ownTemp = false;
    std::cout << "[RICH] Output: " << o.output << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[RICH ERROR] " << e.what() << '\n';
    if (ownTemp) {
      std::error_code ec;
      fs::remove(temp, ec);
    }
    return 1;
  }
}

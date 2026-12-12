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

#ifndef O2_RICH_ELECTRONICS_RESPONSE_H
#define O2_RICH_ELECTRONICS_RESPONSE_H
#include "RICHSimulation/Readout.h"
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
namespace o2::rich
{
// Model parameters are independent of geometry and DCR. All time units are ns.
// Defaults are based on the supplied 2024 ALCOR studies and the DISCR_GATING macro.
struct ElectronicsConfig {
  std::string model = "off";                     // off, sipm, alcor, sipm_plus_alcor
  std::string waveformMethod = "library_hybrid"; // digitizer only: library_hybrid or full
  unsigned libraryHistories = 10000;             // nonempty histories per DCR/duration pool
  std::string trigger = "continuous";            // continuous, veto, reset (at every gate opening)
  double slowNs = 15., fastNs = .1, fastFraction = 0., responseSigmaNs = .050;
  double gain = 1., gainSigma = 0.00076696498884737; // sqrt(1.7e6)/1.7e6
  double promptXT = .07, delayedXT = .03, delayedNs = 20., afterpulse = .03, afterpulseNs = 20., recoveryNs = 15.;
  double thresholdPE = .5, stepNs = .01, tailConstants = 20.;
  double clockNs = 3.125, clockPhaseNs = 0., conversionOverhead = 10.;
  unsigned tdcCount = 4, interpolation = 64;
  bool quantize = false, causal = true; // supplied efficient macro has x > t_avalanche
};
void setElectronicsParameter(ElectronicsConfig&, const std::string& key, const std::string& value);
void loadElectronicsConfig(ElectronicsConfig&, const std::string& filename);
void validateElectronics(const ElectronicsConfig&);
std::string electronicsDescription(const ElectronicsConfig&);
double conversionTime(double t, const ElectronicsConfig&);
double singleAvalancheShape(double dt, const ElectronicsConfig&);
struct TriggerGate {
  double start, end;
};
using GateLookup = std::function<const std::vector<TriggerGate>&(int)>;
struct BusyInterval {
  int module, row, column;
  double start, end;
  int reason;
}; // 1 discriminator, 2 all TDCs occupied
struct ElectronicsStats {
  uint64_t signal = 0, dark = 0, secondary = 0, signalEdges = 0, darkEdges = 0, signalRecorded = 0, darkRecorded = 0,
           signalMerged = 0, darkMerged = 0, signalNoEdge = 0, darkNoEdge = 0, signalTdcLost = 0, darkTdcLost = 0, signalVeto = 0, darkVeto = 0, edges = 0, recorded = 0;
  void add(const ElectronicsStats&);
};
// Finite, independent dark-only histories, conditioned on at least one primary.
// A channel first samples the exact Poisson empty probability, then a history.
// Times are relative to the frame start; secondaries retain their primary ID.
struct LibraryAvalanche {
  double time = 0., gain = 0., parentTime = 0.;
  unsigned parent = 0;
  bool primary = false;
};
struct LibraryEdge {
  double rise = 0., fall = 0.;
  unsigned charge = 0, primaries = 0, parent = 0;
  bool leadingPrimary = false;
};
struct DarkHistory {
  std::vector<LibraryAvalanche> avalanches;
  std::vector<LibraryEdge> edges;
  uint64_t primaries = 0, noEdge = 0;
};
struct DarkResponseLibrary {
  double rateMHz = 0., durationNs = 0.;
  std::vector<DarkHistory> histories;
};
std::string analogDescription(const ElectronicsConfig&);
DarkResponseLibrary generateDarkLibrary(double rateMHz, double durationNs, size_t histories,
                                        const ElectronicsConfig&, uint64_t seed, size_t cap,
                                        const std::function<void(size_t, size_t)>& progress = {});
// Exact finite-frame prefix (apart from the original waveform numerical precision).
// Excluded primaries and all their secondaries are removed, not simply gated out.
DarkHistory prefixDarkHistory(const DarkHistory&, double durationNs, const ElectronicsConfig&);
// Cache prefixes for all modules sharing a frame duration. No ROOT access here.
class DarkLibraryFrame
{
 public:
  DarkLibraryFrame(const DarkResponseLibrary&, double durationNs, const ElectronicsConfig&);
  double nonemptyProbability() const;
  const DarkHistory& history(size_t index);
  // Conditional on the primary time spacings, the first primary is uniform
  // over the available slack in the frame. Resample this translation independently.
  double timeShift(const DarkHistory&, std::mt19937_64&) const;
  size_t size() const { return mLibrary.histories.size(); }

 private:
  const DarkResponseLibrary& mLibrary;
  double mDuration;
  const ElectronicsConfig& mConfig;
  std::vector<std::unique_ptr<DarkHistory>> mPrefixes;
};
// Dark-only channels replay cached edges. Signal channels superpose their real
// avalanches on the sampled dark history using the reference waveform solver.
// The keep callback is applied only AFTER analogue and digital response; stats
// always include every processed pulse, including out-of-gate pulses.
void simulateLibraryModule(std::vector<Pulse>& signals, int module, double start, DarkLibraryFrame&,
                           const ElectronicsConfig&, const DigitizerConfig&, std::mt19937_64& darkRng,
                           std::mt19937_64& signalRng, size_t cap, const GateLookup&, ElectronicsStats&,
                           const std::function<void(const BusyInterval&)>& busy = {},
                           const std::function<bool(const Pulse&)>& keep = {},
                           const std::function<bool(double, double, double)>& candidate = {});
// Converts physical avalanches into discriminator excursions and then TDC records.
// Charge is an integer avalanche-count proxy, not a calibrated ToT measurement.
// Busy intervals include excursions rejected by veto/TDC, and full TDC-bank occupancy.
void simulateElectronics(std::vector<Pulse>& pulses, const ElectronicsConfig&, std::mt19937_64&,
                         size_t maxAvalanches, const GateLookup&, ElectronicsStats&,
                         std::vector<ElectronicsStats>* moduleStats = nullptr,
                         const std::function<void(const BusyInterval&)>& busy = {});
} // namespace o2::rich
#endif

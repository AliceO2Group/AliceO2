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

#ifndef O2_RICH_DIGITIZER_H
#define O2_RICH_DIGITIZER_H
#include "RICHBase/Segmentation.h"
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>
namespace o2::rich
{
struct DigitizerConfig {
  bool useDeadRegions = true, usePDE = true, useTimeSmearing = true;
  bool rejectPhotonReentries = true, photonsOnly = false;
  double sptrNs = .100, mipNs = .100, minWavelengthNm = 0.;
  uint64_t seed = 12345;
  bool separatePulses = false;
  std::vector<double> moduleSPTR; // optional per-module ns
  std::string pdeFile;            // empty: embedded, supplied Hamamatsu curve
};
struct ResponseHit {
  int module = -1, track = -1, parent = -1;
  bool optical = false;
  double x = 0., y = 0., timeNs = 0., energyGeV = 0.;
};
struct ChannelResponse {
  int module = -1, row = -1, column = -1;
  uint32_t charge = 0;
  bool earliestOptical = false;
  double trueTimeNs = 0., timeNs = 0.;
  std::vector<int> hitTracks, parentTracks;
};
struct DigitizationStats {
  uint64_t input = 0, optical = 0, nonOptical = 0, skippedNonOptical = 0;
  uint64_t reentries = 0, dead = 0, invalidEnergy = 0, wavelengthCut = 0, pdeRejected = 0;
  uint64_t accepted = 0, acceptedOptical = 0, digits = 0;
};
struct DigitizationResult {
  DigitizationStats stats;
  std::vector<ChannelResponse> channels;
  std::vector<double> activeWavelengths, acceptedWavelengths;
};
class Digitizer
{
 public:
  explicit Digitizer(DigitizerConfig config = {});
  double pde(double wavelengthNm) const;
  DigitizationResult process(const std::vector<ResponseHit>& hits);
  const Segmentation& segmentation() const { return mSegmentation; }
  const std::vector<std::pair<double, double>>& pdeTable() const { return mPDE; }

 private:
  DigitizerConfig mConfig;
  Segmentation mSegmentation;
  std::mt19937_64 mRng;
  std::vector<std::pair<double, double>> mPDE;
};
} // namespace o2::rich
#endif

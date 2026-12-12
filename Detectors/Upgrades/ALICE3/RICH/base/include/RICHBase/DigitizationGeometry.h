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

#ifndef O2_RICH_DIGITIZATIONGEOMETRY_H
#define O2_RICH_DIGITIZATIONGEOMETRY_H
#include <TGeoMatrix.h>
#include <array>
#include <string>
#include <unordered_map>
#include <vector>
class TGeoManager;
namespace o2::rich
{
// Independent read-only cache for the event-by-event digitizer. Does not modify
// GeometryTGeo or the simulation's geometry initialization.
class DigitizationGeometry
{
 public:
  struct Module {
    int ring = -1, tile = -1, volumeNumber = -1;
    double halfThickness = 0.;
    std::string path;
    TGeoHMatrix l2g;
  };
  struct Match {
    int module = -1;
    std::array<double, 3> local{};
  };
  explicit DigitizationGeometry(TGeoManager& geometry);
  const std::vector<Module>& modules() const { return mModules; }
  Match locate(int rawID, const std::array<double, 3>& global);
  std::array<double, 3> global(int module, double x, double y, double z = 0.) const;

 private:
  std::vector<Module> mModules;
  std::unordered_map<int, int> mHints; // speed only; always validate position
};
} // namespace o2::rich
#endif

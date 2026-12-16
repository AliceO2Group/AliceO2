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

#ifndef O2_RICH_SEGMENTATION_H
#define O2_RICH_SEGMENTATION_H
#include <array>
namespace o2::rich
{
// Coordinates in cm: local X = longitudinal (sign determined by TGeo), Y = rphi.
class Segmentation
{
 public:
  static constexpr int NColumns = 75, NRows = 72, NChannels = NColumns * NRows;
  static constexpr double Width = 18., Height = 17., Pitch = .22, Active = .20;
  struct Pixel {
    int row = -1, column = -1;
    double x = 0., y = 0.;
    bool active = false;
  };
  Segmentation();
  Pixel locate(double x, double y) const;
  double columnCenter(int i) const { return mX.at(i); }
  double rowCenter(int i) const { return mY.at(i); }
  static int channel(int row, int column) { return row * NColumns + column; }

 private:
  std::array<double, NColumns> mX{};
  std::array<double, NRows> mY{};
};
} // namespace o2::rich
#endif

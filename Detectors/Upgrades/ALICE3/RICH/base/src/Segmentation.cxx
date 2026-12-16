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

#include "RICHBase/Segmentation.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <cstddef>
namespace o2::rich
{
namespace
{
template <size_t N>
void makeAxis(std::array<double, N>& a, int regions, double regionSize, int tiles, int pixels)
{
  const double gap = (regionSize - tiles * pixels * Segmentation::Pitch) / tiles;
  int i = 0;
  for (int r = 0; r < regions; ++r) {
    for (int t = 0; t < tiles; ++t) {
      for (int p = 0; p < pixels; ++p) {
        a.at(i++) = r * regionSize + (t + .5) * gap + (t * pixels + p + .5) * Segmentation::Pitch - regions * regionSize / 2.;
      }
    }
  }
}
template <size_t N>
int nearest(const std::array<double, N>& a, double v)
{
  auto it = std::lower_bound(a.begin(), a.end(), v);
  if (it == a.begin()) {
    return 0;
  }
  if (it == a.end()) {
    return N - 1;
  }
  return int(std::distance(a.begin(), (v - *(it - 1) <= *it - v) ? it - 1 : it));
}
} // namespace
Segmentation::Segmentation()
{
  makeAxis(mX, 3, 6., 5, 5);
  makeAxis(mY, 2, 8.5, 12, 3);
}
Segmentation::Pixel Segmentation::locate(double x, double y) const
{
  if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x) > Width / 2. || std::abs(y) > Height / 2.) {
    return {};
  }
  const int col = nearest(mX, x), row = nearest(mY, y);
  return {row, col, mX[col], mY[row], std::abs(x - mX[col]) <= Active / 2. && std::abs(y - mY[row]) <= Active / 2.};
}
} // namespace o2::rich

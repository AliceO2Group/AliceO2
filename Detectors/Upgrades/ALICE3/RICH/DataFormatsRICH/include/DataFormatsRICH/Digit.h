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

#ifndef O2_DATAFORMATS_RICH_DIGIT_H
#define O2_DATAFORMATS_RICH_DIGIT_H
#include <Rtypes.h>
#include <cstdint>
#include <vector>
namespace o2::rich
{
// One fired SiPM per event in legacy mode, or one acquired pulse in time-resolved mode.
// The optional readout trees carry the global pulse identity and collision time.
class Digit
{
 public:
  Digit() = default;
  Digit(int module, int row, int column, uint32_t charge, double time, float x, float y, float z)
    : mModule(module), mRow(row), mColumn(column), mCharge(charge), mTime(time), mX(x), mY(y), mZ(z) {}
  int getModule() const { return mModule; }
  int getRow() const { return mRow; }
  int getColumn() const { return mColumn; }
  uint32_t getCharge() const { return mCharge; } // accepted contributions, not calibrated charge
  double getTime() const { return mTime; }       // ns relative to event
  float getX() const { return mX; }              // global SiPM centre, cm
  float getY() const { return mY; }
  float getZ() const { return mZ; }

 private:
  int mModule = -1, mRow = -1, mColumn = -1;
  uint32_t mCharge = 0;
  double mTime = 0.;
  float mX = 0., mY = 0., mZ = 0.;
  ClassDefNV(Digit, 1);
};
} // namespace o2::rich
#endif

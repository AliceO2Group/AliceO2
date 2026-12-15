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

/// \file GPUTPCGrid.cxx
/// \author Sergey Gorbunov, Ivan Kisel, David Rohr

#include "GPUTPCGrid.h"
#include "GPUCommonMath.h"
using namespace o2::gpu;

#if !defined(assert) && !defined(GPUCA_GPUCODE)
#include <cassert>
#endif

GPUd() void GPUTPCGrid::CreateEmpty()
{
  // Create an empty grid
  mYMin = 0.f;
  mYMax = 1.f;
  mZMin = 0.f;
  mZMax = 1.f;

  mNy = 1;
  mNz = 1;
  mN = 1;

  mStepYInv = 1.f;
  mStepZInv = 1.f;
}

GPUd() void GPUTPCGrid::Create(float yMin, float yMax, float zMin, float zMax, int32_t ny, int32_t nz)
{
  //* Create the grid
  mYMin = yMin;
  mZMin = zMin;

  float sy = CAMath::Max((yMax + 0.1f - yMin) / ny, constants::GRID_MIN_BIN_SIZE);
  float sz = CAMath::Max((zMax + 0.1f - zMin) / nz, constants::GRID_MIN_BIN_SIZE);

  mStepYInv = 1.f / sy;
  mStepZInv = 1.f / sz;

  mNy = ny;
  mNz = nz;

  mN = mNy * mNz;

  mYMax = mYMin + mNy * sy;
  mZMax = mZMin + mNz * sz;
}

GPUd() int32_t GPUTPCGrid::GetBin(float Y, float Z) const
{
  //* get the bin pointer
  const int32_t yBin = static_cast<int32_t>((Y - mYMin) * mStepYInv);
  const int32_t zBin = static_cast<int32_t>((Z - mZMin) * mStepZInv);
  const int32_t bin = zBin * mNy + yBin;
#ifndef GPUCA_GPUCODE
  assert(bin >= 0);
  assert(bin < static_cast<int32_t>(mN));
#endif
  return bin;
}

GPUd() int32_t GPUTPCGrid::GetBinBounded(float Y, float Z) const
{
  //* get the bin pointer
  const int32_t yBin = static_cast<int32_t>((Y - mYMin) * mStepYInv);
  const int32_t zBin = static_cast<int32_t>((Z - mZMin) * mStepZInv);
  return CAMath::Clamp<int32_t>(zBin * mNy + yBin, 0, mN - 1);
}

GPUd() void GPUTPCGrid::GetBin(float Y, float Z, int32_t* const bY, int32_t* const bZ) const
{
  //* get the bin pointer

  *bY = CAMath::Clamp<int32_t>((Y - mYMin) * mStepYInv, 0, mNy - 1);
  *bZ = CAMath::Clamp<int32_t>((Z - mZMin) * mStepZInv, 0, mNz - 1);
}

GPUd() void GPUTPCGrid::GetBinArea(float Y, float Z, float dy, float dz, int32_t& bin, int32_t& ny, int32_t& nz) const
{
  Y -= mYMin;
  int32_t by = (int32_t)((Y - dy) * mStepYInv);
  ny = (int32_t)((Y + dy) * mStepYInv) - by;
  Z -= mZMin;
  int32_t bz = (int32_t)((Z - dz) * mStepZInv);
  nz = (int32_t)((Z + dz) * mStepZInv) - bz;
  by = CAMath::Clamp<int32_t>(by, 0, mNy - 1);
  bz = CAMath::Clamp<int32_t>(bz, 0, mNz - 1);
  ny = CAMath::Min<int32_t>(ny, mNy - 1 - by);
  nz = CAMath::Min<int32_t>(nz, mNz - 1 - bz);
  bin = bz * mNy + by;
}

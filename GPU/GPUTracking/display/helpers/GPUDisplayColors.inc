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

/// \file GPUDisplayColors.cxx
/// \author David Rohr

#include "GPUDisplay.h"

inline void o2::gpu::GPUDisplay::ActivateColor()
{
  mBackend->ActivateColor(mDrawColor);
}

inline void o2::gpu::GPUDisplay::SetColorClusters()
{
  if (mCfgL.colorCollisions) {
    return;
  }
  if (mCfgL.invertColors) {
    mDrawColor = {0, 0.3, 0.7, 1.f};
  } else {
    mDrawColor = {0, 0.7, 1.0, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorTRD()
{
  if (mCfgL.colorCollisions) {
    return;
  }
  if (mCfgL.invertColors) {
    mDrawColor = {0.7, 0.3, 0, 1.f};
  } else {
    mDrawColor = {1.0, 0.7, 0, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorITS()
{
  if (mCfgL.colorCollisions) {
    return;
  }
  if (mCfgL.invertColors) {
    mDrawColor = {1.00, 0.1, 0.1, 1.f};
  } else {
    mDrawColor = {1.00, 0.3, 0.3, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorTOF()
{
  if (mCfgL.colorCollisions) {
    return;
  }
  if (mCfgL.invertColors) {
    mDrawColor = {0.1, 1.0, 0.1, 1.f};
  } else {
    mDrawColor = {0.5, 1.0, 0.5, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorInitLinks()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0.42, 0.4, 0.1, 1.f};
  } else {
    mDrawColor = {0.42, 0.4, 0.1, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorLinks()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0.6, 0.1, 0.1, 1.f};
  } else {
    mDrawColor = {0.8, 0.2, 0.2, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorSeeds()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0.6, 0.0, 0.65, 1.f};
  } else {
    mDrawColor = {0.8, 0.1, 0.85, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorTracklets()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0, 0, 0, 1.f};
  } else {
    mDrawColor = {1, 1, 1, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorTracks()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0.6, 0, 0.1, 1.f};
  } else {
    mDrawColor = {0.8, 1., 0.15, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorExtrapolatedTracks()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0.8, 0.2, 0, 1.f};
  } else {
    mDrawColor = {1.0, 0.4, 0, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorFinal()
{
  if (mCfgL.colorCollisions) {
    return;
  }
  if (mCfgL.invertColors) {
    mDrawColor = {0, 0.6, 0.1, 1.f};
  } else {
    mDrawColor = {0, 0.7, 0.2, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorGrid()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0.5, 0.5, 0.0, 1.f};
  } else {
    mDrawColor = {0.7, 0.7, 0.0, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorGridTRD()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0.5, 0.5, 0.5, 1.f};
  } else {
    mDrawColor = {0.7, 0.7, 0.5, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetColorMarked()
{
  if (mCfgL.invertColors) {
    mDrawColor = {0.8, 0, 0, 1.f};
  } else {
    mDrawColor = {1.0, 0.0, 0.0, 1.f};
  }
  ActivateColor();
}
inline void o2::gpu::GPUDisplay::SetCollisionColor(int32_t col)
{
  int32_t red = (col * 2) % 5;
  int32_t blue = (2 + col * 3) % 7;
  int32_t green = (4 + col * 5) % 6;
  if (mCfgL.invertColors && red == 4 && blue == 6 && green == 5) {
    red = 0;
  }
  if (!mCfgL.invertColors && red == 0 && blue == 0 && green == 0) {
    red = 4;
  }
  mDrawColor = {red / 4.f, green / 5.f, blue / 6.f, 1.f};
  ActivateColor();
}

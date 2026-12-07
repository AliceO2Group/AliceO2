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

/// \file GPUTPCExtrapolationCandidate.h
/// \author Oliver Rietmann

#ifndef GPUTPCEXTRAPOLATIONCANDIDATE_H
#define GPUTPCEXTRAPOLATIONCANDIDATE_H

#include "GPUCommonDef.h"

namespace o2::gpu
{
class GPUTPCExtrapolationCandidate
{
 public:
  GPUhd() static int32_t Pack(int32_t localTrackId, int32_t direction)
  {
    return (direction == -1) ? (int32_t)((uint32_t)localTrackId | 0x80000000u) : localTrackId;
  }
  GPUhd() static int32_t GetLocalTrackId(int32_t packed)
  {
    return (int32_t)((uint32_t)packed & 0x7FFFFFFFu);
  }
  GPUhd() static int32_t GetDirection(int32_t packed)
  {
    return ((uint32_t)packed & 0x80000000u) ? -1 : 1;
  }
};
} // namespace o2::gpu

#endif

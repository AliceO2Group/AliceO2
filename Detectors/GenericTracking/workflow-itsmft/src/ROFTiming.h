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

/// \file ROFTiming.h
/// \brief A layer's readout frames as O2's ITS and MFT tracking take them
///        (`ROFTimingLayer`, ITSMFTTracking/ROFViews.h): the adaptor's and
///        the ITS's frame selection's.

#ifndef GTRK_WORKFLOWITSMFT_ROFTIMING_H_
#define GTRK_WORKFLOWITSMFT_ROFTIMING_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/WorkflowITSMFT/ConditionsITSMFT.h"

#include "ITSMFTTracking/ROFViews.h"

#include <cstdint>

namespace o2::gtrk::workflow
{

/// Layer \a layer's frames of \a Det: AlpideParam's length, delay and bias,
/// \a count frames, each widened by \a marginBC at both ends.
template <DetectorLayout Det>
[[nodiscard]] o2::itsmft::tracking::ROFTimingLayer rofTiming(std::int32_t layer, std::uint32_t count, std::int32_t marginBC)
{
  using BC = o2::itsmft::tracking::ROFTimingLayer::BCType;
  const auto& param = AlpideParamOf<Det>::Instance();
  return {
    .mNROFsTF = count,
    .mROFLength = static_cast<BC>(param.getROFLengthInBC(layer)),
    .mROFDelay = static_cast<BC>(param.getROFDelayInBC(layer)),
    .mROFBias = static_cast<BC>(param.getROFBiasInBC(layer)),
    .mROFAddTimeErr = static_cast<BC>(marginBC),
  };
}

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOWITSMFT_ROFTIMING_H_

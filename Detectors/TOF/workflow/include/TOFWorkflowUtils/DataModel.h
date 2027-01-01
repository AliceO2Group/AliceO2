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

/// @file   DataModel.h
/// @brief  DAta Model for TOF cluster infos in AO2D

#ifndef TOF_MULT_TABLES_H
#define TOF_MULT_TABLES_H

#include <cstdint>
#include <vector>

#include "Framework/ASoA.h"
#include "Framework/AnalysisDataModel.h"

namespace o2::aod
{
namespace tofmult
{
// Multiplicity per BC, uint16_t
DECLARE_SOA_COLUMN(TofMultPerBC, tofMultPerBC, std::vector<uint16_t>);
// TOF acceptance/efficiency in uint16_t (range [0,1] → [0,65535])
DECLARE_SOA_COLUMN(TofAcceptPerROW, tofAcceptPerROW, std::vector<uint16_t>);
// Starting Orbit of TF in uint32_t
DECLARE_SOA_COLUMN(StartingOrbitTOF, startingOrbitTOF, uint32_t);
} // namespace tofmult

// Tab 1: multiplicity per BC and acceptance per readout window
DECLARE_SOA_TABLE(TOFMultAndAccept, "AOD", "TOFMULTACC",
                  tofmult::TofMultPerBC,
                  tofmult::TofAcceptPerROW,
                  tofmult::StartingOrbitTOF);

} // namespace o2::aod
#endif

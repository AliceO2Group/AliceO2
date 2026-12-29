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

#ifndef O2_TRACK_TRANSPORT_PROTECTION_H
#define O2_TRACK_TRANSPORT_PROTECTION_H
#include <cstdint>
namespace o2::data::detail
{
// Bit 0: optical photon; bit 1: transport secondary. Neither needs future information.
inline uint8_t trackTransportProtection(int pdg, bool isInputRoot, bool protectOptical, bool protectSecondaries)
{
  const bool optical = pdg == 50000050 || pdg == -50000050 || pdg == 50000051 || pdg == -50000051;
  return (protectOptical && optical ? 1 : 0) | (protectSecondaries && !isInputRoot ? 2 : 0);
}

} // namespace o2::data::detail
#endif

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

#include "ReconstructionDataFormats/DecayNBodyIndex.h"

namespace o2::dataformats
{
template class DecayNBodyIndex<2>;
template class DecayNBodyIndex<3>;

std::unordered_map<uint64_t, uint16_t> PoolRejRecord::vector2map(const std::vector<o2::dataformats::PoolRejRecord>& v)
{
  std::unordered_map<uint64_t, uint16_t> mp;
  mp.reserve(v.size());
  for (const auto& r : v) {
    mp[getPoolRejectionKey(r.gid, r.vtID)] |= r.rej;
  }
  return mp;
}

std::unordered_map<uint64_t, uint32_t> V0RejRecord::vector2map(const std::vector<o2::dataformats::V0RejRecord>& v)
{
  std::unordered_map<uint64_t, uint32_t> mp;
  mp.reserve(v.size());
  for (const auto& r : v) {
    mp[getV0RejectionKey(r.gidP, r.gidN)] |= r.rej;
  }
  return mp;
}

} // namespace o2::dataformats

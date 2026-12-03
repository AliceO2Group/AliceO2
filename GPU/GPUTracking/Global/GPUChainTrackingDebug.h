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

/// \file GPUChainTrackingDEBUG.h
/// \author David Rohr

#ifndef GPUCHAINTRACKINGDEBUG_H
#define GPUCHAINTRACKINGDEBUG_H

#include <cstdint>
#include <functional>
#include <fstream>

namespace o2::gpu
{
// NOTE: The flags of the sectionDefault range are activated by default with --debug 6 (GPUSettingsList.template::debugMask), optional flags start at bit 48
enum GPUChainTrackingDebugFlags : uint64_t {
  TPCSectorTrackingData = 1ull << 0,
  TPCPreLinks = 1ull << 1,
  TPCLinks = 1ull << 2,
  TPCStartHits = 1ull << 3,
  TPCTracklets = 1ull << 4,
  TPCHitWeights = 1ull << 5,
  TPCSectorTracks = 1ull << 6,
  TPCMergingRanges = 1ull << 7,
  TPCMergingSectorTracks = 1ull << 8,
  TPCMergingMatching = 1ull << 9,
  TPCMergingCollectedTracks = 1ull << 10,
  TPCMergingCE = 1ull << 11,
  TPCMergingPrepareFit = 1ull << 12,
  TPCMergingRefit = 1ull << 13,
  TPCMergingLoopers = 1ull << 14,
  TPCCompressedClusters = 1ull << 15,
  TPCDecompressedClusters = 1ull << 16,
  TPCClustererClusters = 1ull << 17,
  TPCOccupancyMap = 1ull << 18,
  TrackingRefit = 1ull << 19,
  sectionDefault = (1ull << 20) - 1, // All flags above, default of debugMask
  TPCClustererDigits = 1ull << 48,   // Optional flags from here, not in the default
  TPCClustererPeaks = 1ull << 49,
  TPCClustererSuppressedPeaks = 1ull << 50,
  TPCClustererChargeMap = 1ull << 51,
  TPCClustererChargeMapSplit = 1ull << 52,
  TPCClustererZeroedCharges = 1ull << 53,
  sectionSectorTracking = TPCSectorTrackingData | TPCPreLinks | TPCLinks | TPCStartHits | TPCTracklets | TPCHitWeights | TPCSectorTracks
};

template <class T, class S, typename... Args>
inline bool GPUChain::DoDebugAndDump(GPUChain::RecoStep step, uint64_t mask, bool transfer, T& processor, S T::* func, Args&&... args)
{
  if (GetProcessingSettings().keepAllMemory) {
    if (transfer) {
      TransferMemoryResourcesToHost(step, &processor, -1, true);
    }
    std::function<void(Args && ...)> lambda = [&processor, &func](Args&... args_tmp) {
      if (func) {
        (processor.*func)(args_tmp...);
      }
    };
    return DoDebugDump(mask, lambda, args...);
  }
  return false;
}

template <typename... Args>
inline bool GPUChain::DoDebugDump(uint64_t mask, const std::function<void(Args&...)>& func, Args&... args)
{
  if (GetProcessingSettings().debugLevel >= 6 && (mask == 0 || (GetProcessingSettings().debugMask & mask))) {
    func(args...);
    return true;
  }
  return false;
}

} // namespace o2::gpu

#endif

// Copyright 2024-2025 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file TPCClusterDecompressionFilter.inc
/// \author David Rohr

#ifndef TPCCLUSTERDECOMPRESSION_FILTER_INC
#define TPCCLUSTERDECOMPRESSION_FILTER_INC

#include "TPCClusterDecompressionCore.inc"
#include "GPUTPCCompressionKernels.inc"
#include "CommonDataFormat/InteractionRecord.h"
#include "GPUCommonLogger.h"
#include <vector>
#include <utility>
#include <functional>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#ifdef WITH_OPENMP
#include <omp.h>
#endif

namespace o2::gpu
{

struct GPUTPCClusterInputFilter {                                       // Filter for the TPC compressed clusters input, forwarded via GPUSettingsProcessing::tpcInputFilter
  std::function<bool(const o2::InteractionRecord&, float)> chkFunction; // Returns true if the object at the given time with the given extent (in BC) is to be rejected
  float etaFactor = 0.f, maxZ = 0.f;                                    // Cut for unattached clusters
};

struct TPCClusterDecompressionFilter {
  template <class F, class T>
  static inline void runFilter(const GPUParam& param, const T& fastTransform, const o2::tpc::CompressedClusters& clusters, o2::tpc::CompressedClusters& clustersFiltered, std::vector<bool>& rejectHits, std::vector<bool>& rejectTracks, std::vector<bool>& rejectTrackHits, std::vector<bool>& rejectTrackHitsReduced,
                               std::vector<std::pair<std::vector<uint32_t>, std::vector<uint16_t>>>& tmpBuffer, int32_t nThreads, uint32_t firstTForbit, F&& chkFunc, float etaFactor, float maxZ)
  {
    tmpBuffer.resize(std::max<int32_t>(nThreads, 1));
    if (clusters.nTracks && clusters.solenoidBz != -1e6f && clusters.solenoidBz != param.bzkG) {
      throw std::runtime_error("Configured solenoid Bz does not match value used for track model encoding");
    }
    if (clusters.nTracks && clusters.maxTimeBin != -1e6 && clusters.maxTimeBin != param.continuousMaxTimeBin) {
      throw std::runtime_error("Configured max time bin does not match value used for track model encoding");
    }
    rejectHits.resize(clusters.nUnattachedClusters);
    rejectTracks.resize(clusters.nTracks);
    rejectTrackHits.resize(clusters.nAttachedClusters);
    rejectTrackHitsReduced.resize(clusters.nAttachedClustersReduced);

    const auto firstIR = o2::InteractionRecord(0, firstTForbit);
    const float totalT = std::max(fastTransform.getMaxDriftTime(0), fastTransform.getMaxDriftTime(GPUTPCGeometry::NSECTORS / 2));

    uint32_t offset = 0, lasti = 0;
    const uint32_t maxTime = (param.continuousMaxTimeBin + 1) * o2::tpc::ClusterNative::scaleTimePacked - 1;
#ifdef WITH_OPENMP
#pragma omp parallel for firstprivate(offset, lasti) num_threads(nThreads)
#endif
    for (uint32_t i = 0; i < clusters.nTracks; i++) {
      uint32_t tMinP = maxTime, tMaxP = 0;
      auto checker = [&tMinP, &tMaxP](const o2::tpc::ClusterNative& cl, uint32_t off) {
        if (cl.getTimePacked() > tMaxP) {
          tMaxP = cl.getTimePacked();
        }
        if (cl.getTimePacked() < tMinP) {
          tMinP = cl.getTimePacked();
        }
      };
      if (i < lasti) {
        offset = lasti = 0; // dynamic OMP scheduling, need to reinitialize offset
      }
      while (lasti < i) {
        offset += clusters.nTrackClusters[lasti++];
      }
      lasti++;
      o2::gpu::TPCClusterDecompressionCore::decompressTrack(clusters, param, maxTime, i, offset, checker);
      const float tMin = o2::tpc::ClusterNative::unpackTime(tMinP), tMax = o2::tpc::ClusterNative::unpackTime(tMaxP);
      const auto chkVal = firstIR + (tMin * o2::tpc::constants::LHCBCPERTIMEBIN);
      const auto chkExt = totalT > tMax - tMin ? ((totalT - (tMax - tMin)) * o2::tpc::constants::LHCBCPERTIMEBIN + 1) : 0;
      const bool reject = chkFunc(chkVal, chkExt);
      if (reject) {
        for (uint32_t k = offset - clusters.nTrackClusters[i]; k < offset; k++) {
          rejectTrackHits[k] = true;
        }
        for (uint32_t k = offset - clusters.nTrackClusters[i] - i; k < offset - i - 1; k++) {
          rejectTrackHitsReduced[k] = true;
        }
        rejectTracks[i] = true;
        static std::atomic_flag lock;
        while (lock.test_and_set(std::memory_order_acquire)) {
        }
        clustersFiltered.nTracks--;
        clustersFiltered.nAttachedClusters -= clusters.nTrackClusters[i];
        clustersFiltered.nAttachedClustersReduced -= clusters.nTrackClusters[i] - 1;
        lock.clear(std::memory_order_release);
      }
    }
    offset = 0;
    uint32_t offsets[GPUTPCGeometry::NSECTORS][GPUTPCGeometry::NROWS];
    for (uint32_t i = 0; i < GPUTPCGeometry::NSECTORS; i++) {
      for (uint32_t j = 0; j < GPUTPCGeometry::NROWS; j++) {
        if (i * GPUTPCGeometry::NROWS + j >= clusters.nSliceRows) {
          break;
        }
        offsets[i][j] = offset;
        offset += (i * GPUTPCGeometry::NROWS + j >= clusters.nSliceRows) ? 0 : clusters.nSliceRowClusters[i * GPUTPCGeometry::NROWS + j];
      }
    }

#ifdef WITH_OPENMP
#pragma omp parallel for num_threads(nThreads) schedule(static, (GPUTPCGeometry::NSECTORS + nThreads - 1) / nThreads) // Static round-robin scheduling with one chunk per thread to ensure correct order of the final vector
#endif
    for (uint32_t ii = 0; ii < clusters.nSliceRows; ii++) {
      uint32_t i = ii / GPUTPCGeometry::NROWS;
      uint32_t j = ii % GPUTPCGeometry::NROWS;
      o2::tpc::ClusterNative preCl;
#ifdef WITH_OPENMP
      int32_t myThread = omp_get_thread_num();
#else
      int32_t myThread = 0;
#endif
      uint32_t count = 0;
      const float x = GPUTPCGeometry::Row2X(j);
      auto checker = [i, j, firstIR, totalT, x, etaFactor, maxZ, &fastTransform, &preCl, &count, &outBuffer = tmpBuffer[myThread], &rejectHits, &clustersFiltered, &chkFunc](const o2::tpc::ClusterNative& cl, uint32_t k) {
        const float y = GPUTPCGeometry::LinearPad2Y(i, j, cl.getPad());
        const float r = sqrtf(x * x + y * y);
        const float maxz = r * etaFactor + maxZ;
        const uint32_t deltaBC = std::max<float>(0.f, totalT - fastTransform.convDeltaZtoDeltaTimeInTimeFrameAbs(maxz)) * o2::tpc::constants::LHCBCPERTIMEBIN;
        const auto chkVal = firstIR + (cl.getTime() * o2::tpc::constants::LHCBCPERTIMEBIN) - deltaBC;
        const auto chkExt = totalT * o2::tpc::constants::LHCBCPERTIMEBIN - deltaBC;
        const bool reject = chkFunc(chkVal, chkExt);
        if (reject) {
          rejectHits[k] = true;
          clustersFiltered.nSliceRowClusters[i * GPUTPCGeometry::NROWS + j]--;
          static std::atomic_flag lock;
          while (lock.test_and_set(std::memory_order_acquire)) {
          }
          clustersFiltered.nUnattachedClusters--;
          lock.clear(std::memory_order_release);
        } else {
          outBuffer.first.emplace_back(0);
          outBuffer.second.emplace_back(0);
          GPUTPCCompression_EncodeUnattached(clustersFiltered.nComppressionModes, cl, outBuffer.first.back(), outBuffer.second.back(), count++ ? &preCl : nullptr);
          preCl = cl;
        }
      };
      uint32_t end = offsets[i][j] + clusters.nSliceRowClusters[i * GPUTPCGeometry::NROWS + j];
      o2::gpu::TPCClusterDecompressionCore::decompressHits(clusters, offsets[i][j], end, checker);
    }
    tmpBuffer[0].first.reserve(clustersFiltered.nUnattachedClusters);
    tmpBuffer[0].second.reserve(clustersFiltered.nUnattachedClusters);
    for (int32_t i = 1; i < nThreads; i++) {
      tmpBuffer[0].first.insert(tmpBuffer[0].first.end(), tmpBuffer[i].first.begin(), tmpBuffer[i].first.end());
      tmpBuffer[i].first.clear();
      tmpBuffer[0].second.insert(tmpBuffer[0].second.end(), tmpBuffer[i].second.begin(), tmpBuffer[i].second.end());
      tmpBuffer[i].second.clear();
    }
    clustersFiltered.timeDiffU = tmpBuffer[0].first.data();
    clustersFiltered.padDiffU = tmpBuffer[0].second.data();

    LOG(info) << "TPC Skimming: Reduced " << (clusters.nAttachedClusters + clusters.nUnattachedClusters) << " clusters to " << (clustersFiltered.nAttachedClusters + clustersFiltered.nUnattachedClusters);
  }
};
} // namespace o2::gpu

#endif

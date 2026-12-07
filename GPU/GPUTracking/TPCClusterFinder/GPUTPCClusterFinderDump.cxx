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

/// \file GPUTPCClusterFinderDump.cxx
/// \author David Rohr

#include "GPUTPCClusterFinder.h"
#include "GPUReconstruction.h"
#include "CfArray2D.h"
#include "DataFormatsTPC/ClusterNative.h"
#include "GPUSettings.h"
#include <format>
#include <algorithm>
#include <ios>
#include <ostream>
#include <string_view>
#include <vector>

using namespace o2::gpu;
using namespace o2::gpu::tpccf;

void GPUTPCClusterFinder::DumpDigits(std::ostream& out)
{
  const auto nPositions = mPmemory->counters.nPositions;

  out << "\nClusterer - Digits - Sector " << mISector << " - Fragment " << mPmemory->frag.index << ": " << nPositions << "\n";

  out << std::hex;
  for (size_t i = 0; i < mPmemory->counters.nPositions; i++) {
    const auto& pos = mPpositions[i];
    out << pos.time() << " " << pos.gpad << '\n';
  }
  out << std::dec;
}

template <class T>
static void DumpMap(std::ostream& out, const CfArray2D<T>& map, TPCFragmentTime end, char prefix, bool printTime) // Non-zero entries of each time bin, zeros as run lengths
{
  out << std::hex;
  for (TPCFragmentTime i = 0; i < end; i++) {
    if (printTime) {
      out << i << ":";
    }
    int32_t zeros = 0;
    for (GlobalPad j = 0; j < (int32_t)TPC_CLUSTERER_STRIDED_PAD_COUNT; j++) {
      const T q = map[{j, i}];
      if (q == 0) {
        zeros++;
        continue;
      }
      if (zeros > 0) {
        out << " z" << zeros;
        zeros = 0;
      }
      out << " " << prefix << int32_t{q};
    }
    if (zeros > 0) {
      out << " z" << zeros;
    }
    out << '\n';
  }
  out << std::dec;
}

static void DumpPeakFlags(std::ostream& out, const uint8_t* isPeak, uint32_t n)
{
  for (uint32_t i = 0; i < n; i++) {
    out << int32_t{isPeak[i]};
    if ((i + 1) % 100 == 0) {
      out << "\n";
    }
  }
}

static void DumpPositions(std::ostream& out, const CfChargePos* pos, size_t n)
{
  for (size_t i = 0; i < n; i++) {
    out << pos[i].time() << " " << int32_t{pos[i].pad()} << " " << int32_t{pos[i].row()} << "\n";
  }
}
void GPUTPCClusterFinder::DumpChargeMap(std::ostream& out, std::string_view title)
{
  out << "\nClusterer - " << title << " - Sector " << mISector << " - Fragment " << mPmemory->frag.index << "\n";
  DumpMap(out, CfArray2D<uint16_t>(mPchargeMap), TPC_MAX_FRAGMENT_LEN_PADDED(mRec->GetProcessingSettings().overrideClusterizerFragmentLen), 'q', false);
}

void GPUTPCClusterFinder::DumpPeakMap(std::ostream& out, std::string_view title)
{
  out << "\nClusterer - " << title << " - Sector " << mISector << " - Fragment " << mPmemory->frag.index << "\n";
  DumpMap(out, CfArray2D<uint8_t>(mPpeakMap), TPC_MAX_FRAGMENT_LEN_PADDED(mRec->GetProcessingSettings().overrideClusterizerFragmentLen), 'p', true);
}

void GPUTPCClusterFinder::DumpPeaks(std::ostream& out)
{
  out << "\nClusterer - Peaks - Sector " << mISector << " - Fragment " << mPmemory->frag.index << "\n";
  DumpPeakFlags(out, mPisPeak, mPmemory->counters.nPositions);
}

void GPUTPCClusterFinder::DumpPeaksCompacted(std::ostream& out)
{
  out << "\nClusterer - Compacted Peaks - Sector " << mISector << " - Fragment " << mPmemory->frag.index << ": " << mPmemory->counters.nPeaks << "\n";
  DumpPositions(out, mPpeakPositions, mPmemory->counters.nPeaks);
}

void GPUTPCClusterFinder::DumpSuppressedPeaks(std::ostream& out)
{
  out << "\nClusterer - NoiseSuppression - Sector " << mISector << " - Fragment " << mPmemory->frag.index << "\n";
  DumpPeakFlags(out, mPisPeak, mPmemory->counters.nPeaks);
}

void GPUTPCClusterFinder::DumpSuppressedPeaksCompacted(std::ostream& out)
{
  out << "\nClusterer - Noise Suppression Peaks Compacted - Sector " << mISector << " - Fragment " << mPmemory->frag.index << ": " << mPmemory->counters.nClusters << "\n";
  DumpPositions(out, mPfilteredPeakPositions, mPmemory->counters.nClusters);
}

void GPUTPCClusterFinder::DumpClusters(std::ostream& out)
{
  out << "\nClusterer - Clusters - Sector " << mISector << " - All Fragments\n";

  for (uint32_t i = 0; i < GPUTPCGeometry::NROWS; i++) {
    size_t N = mPclusterInRow[i];
    const tpc::ClusterNative* row = &mPclusterByRow[i * mNMaxClusterPerRow];

    std::vector<tpc::ClusterNative> sortedCluster;
    sortedCluster.insert(sortedCluster.end(), row, row + N);
    std::sort(sortedCluster.begin(), sortedCluster.end());

    out << "Row: " << i << ": " << N << "\n";
    for (const auto& cl : sortedCluster) {
      uint32_t qTot = cl.qTotPacked;
      uint32_t sigmaTime = cl.sigmaTimePacked;
      if (cl.isSaturated()) {
        sigmaTime = cl.getSaturatedTailLength();
      }
      out << std::format("{:x} {} {} {} {} {}\n", cl.timeFlagsPacked, cl.padPacked, sigmaTime, cl.sigmaPadPacked, cl.qMax, qTot);
    }
  }
}

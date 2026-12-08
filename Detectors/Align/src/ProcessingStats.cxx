// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

#include <iostream>

#include <TCollection.h>
#include <Framework/Logger.h>
#include "O2Align/ProcessingStats.h"
#include "O2Align/AlignGeomUtils.h"

namespace o2::align
{
namespace
{
bool matchesVolumePattern(const geomutils::VolumePattern& pattern, const std::string& symName)
{
  return pattern.matches(symName);
}
} // namespace

Long64_t ProcessingStats::Merge(TCollection* collection)
{
  if (collection == nullptr) {
    return 0;
  }

  Long64_t nMerged{0};
  TIter next(collection);
  while (auto* object = next()) {
    auto* other = dynamic_cast<ProcessingStats*>(object);
    if (other == nullptr || other == this) {
      continue;
    }
    nTF += other->nTF;
    nPV += other->nPV;
    nPVRefitAcc += other->nPVRefitAcc;
    nPVGBLAcc += other->nPVGBLAcc;
    nTrc += other->nTrc;
    nTrcMultiPVAcc += other->nTrcMultiPVAcc;
    nTrcSinglePVAcc += other->nTrcSinglePVAcc;
    nTrcNoPVAcc += other->nTrcNoPVAcc;
    nPVRefitTried += other->nPVRefitTried;
    nPVRefitFailed += other->nPVRefitFailed;
    nGBLFitSingle += other->nGBLFitSingle;
    nGBLFitSingleFail += other->nGBLFitSingleFail;
    nGBLFitMulti += other->nGBLFitMulti;
    nGBLFitMultiFail += other->nGBLFitMultiFail;
    for (size_t iLayer = 0; iLayer < nITSLrPoints.size(); ++iLayer) {
      nITSLrPoints[iLayer] += other->nITSLrPoints[iLayer];
      nITSLrPointsOvl[iLayer] += other->nITSLrPointsOvl[iLayer];
    }
    for (size_t iLayer = 0; iLayer < nTRDLrPoints.size(); ++iLayer) {
      nTRDLrPoints[iLayer] += other->nTRDLrPoints[iLayer];
    }
    nTPCPoints += other->nTPCPoints;
    nTOFPoints += other->nTOFPoints;
    for (size_t iLayer = 0; iLayer < nMFTLrPoints.size(); ++iLayer) {
      nMFTLrPoints[iLayer] += other->nMFTLrPoints[iLayer];
    }
    nMFTTrc += other->nMFTTrc;
    nMFTTrcPVSel += other->nMFTTrcPVSel;
    nMFTPVGBLAcc += other->nMFTPVGBLAcc;
    nMFTTrcMultiPVAcc += other->nMFTTrcMultiPVAcc;
    nMFTTrcSinglePVAcc += other->nMFTTrcSinglePVAcc;
    nMFTTrcNoPVAcc += other->nMFTTrcNoPVAcc;
    for (const auto& [label, count] : other->nTrcByLabel) {
      nTrcByLabel[label] += count;
    }
    labelToSymName.insert(other->labelToSymName.begin(), other->labelToSymName.end());
    symNameToLabel.insert(other->symNameToLabel.begin(), other->symNameToLabel.end());
    for (const auto& [slotID, prior] : other->mvPriorBySlot) {
      const auto [it, inserted] = mvPriorBySlot.try_emplace(slotID, prior);
      if (!inserted && it->second != prior) {
        LOGP(warn, "Merging ProcessingStats: the lanes used different mean-vertex priors for slot {}, keeping the first one", slotID);
      }
    }
    ++nMerged;
  }
  return nMerged;
}

std::string ProcessingStats::asString() const
{
  // trc/trcMultiPVAcc/trcSinglePVAcc/trcNoPVAcc/PVGBLAcc are the barrel (non-MFT) counters, 0 with no barrel --detectors
  // combination (e.g. MFT-only runs); the MFT path has its own track and PV counters, nMFT*
  auto str = fmt::format("TF={}, PV={} PVRefitAcc={}\n\tBarrel: trc={} trcMultiPVAcc={} trcSinglePVAcc={} trcNoPVAcc={} PVGBLAcc={}",
                         nTF, nPV, nPVRefitAcc, nTrc, nTrcMultiPVAcc, nTrcSinglePVAcc, nTrcNoPVAcc, nPVGBLAcc);
  if (nMFTTrc) {
    str += fmt::format("\n\tMFT: trc={} trcPVSel={} trcMultiPVAcc={} trcSinglePVAcc={} trcNoPVAcc={} PVGBLAcc={}",
                       nMFTTrc, nMFTTrcPVSel, nMFTTrcMultiPVAcc, nMFTTrcSinglePVAcc, nMFTTrcNoPVAcc, nMFTPVGBLAcc);
  }
  return str;
}

TH1F ProcessingStats::createStatHisto(const std::string& pattern) const
{
  const geomutils::VolumePattern volumePattern(pattern);
  constexpr int nBaseCounters = 14;
  constexpr int nDetectorCounters = 7 + 7 + 6 + 2 + 10;
  int nVolumeCounters{0};
  for (const auto& [label, count] : nTrcByLabel) {
    const auto nameIt = labelToSymName.find(label);
    if (nameIt != labelToSymName.end() && matchesVolumePattern(volumePattern, nameIt->second)) {
      ++nVolumeCounters;
    }
  }

  constexpr int nCounters = nBaseCounters + nDetectorCounters;
  TH1F histogram("Stats", fmt::format("statistics: {}", pattern).c_str(), nCounters + nVolumeCounters, 0., nCounters + nVolumeCounters);
  histogram.SetDirectory(nullptr);
  const uint32_t counterValues[] = {nTF, nPV, nPVRefitAcc, nPVGBLAcc, nTrc, nTrcMultiPVAcc, nTrcSinglePVAcc, nTrcNoPVAcc,
                                    nMFTTrc, nMFTTrcPVSel, nMFTPVGBLAcc, nMFTTrcMultiPVAcc, nMFTTrcSinglePVAcc, nMFTTrcNoPVAcc};
  const char* counterNames[] = {"nTF", "nPV", "nPVRefitAcc", "nPVGBLAcc", "nTrc", "nTrcMultiPVAcc", "nTrcSinglePVAcc", "nTrcNoPVAcc",
                                "nMFTTrc", "nMFTTrcPVSel", "nMFTPVGBLAcc", "nMFTTrcMultiPVAcc", "nMFTTrcSinglePVAcc", "nMFTTrcNoPVAcc"};
  int bin{1};
  for (size_t iCounter = 0; iCounter < nBaseCounters; ++iCounter) {
    histogram.SetBinContent(bin, counterValues[iCounter]);
    histogram.GetXaxis()->SetBinLabel(bin, counterNames[iCounter]);
    ++bin;
  }
  auto addArrayCounters = [&histogram, &bin](const char* name, const auto& counters) {
    for (size_t iElement = 0; iElement < counters.size(); ++iElement) {
      histogram.SetBinContent(bin, counters[iElement]);
      histogram.GetXaxis()->SetBinLabel(bin, fmt::format("{}[{}]", name, iElement).c_str());
      ++bin;
    }
  };
  addArrayCounters("nITSLrPoints", nITSLrPoints);
  addArrayCounters("nITSLrPointsOvl", nITSLrPointsOvl);
  addArrayCounters("nTRDLrPoints", nTRDLrPoints);
  histogram.SetBinContent(bin, nTPCPoints);
  histogram.GetXaxis()->SetBinLabel(bin++, "nTPCPoints");
  histogram.SetBinContent(bin, nTOFPoints);
  histogram.GetXaxis()->SetBinLabel(bin++, "nTOFPoints");
  addArrayCounters("nMFTLrPoints", nMFTLrPoints);
  for (const auto& [label, count] : nTrcByLabel) {
    const auto nameIt = labelToSymName.find(label);
    if (nameIt == labelToSymName.end() || !matchesVolumePattern(volumePattern, nameIt->second)) {
      continue;
    }
    histogram.SetBinContent(bin, count);
    histogram.GetXaxis()->SetBinLabel(bin, nameIt->second.c_str());
    ++bin;
  }
  return histogram;
}

void ProcessingStats::Print(Option_t* option) const
{
  LOGP(info, "Stats: {}", asString());
  LOGP(info, "PV refits: tried={} failed={}", nPVRefitTried, nPVRefitFailed);
  LOGP(info, "GBL fits: single-track tried={} failed={}, multi-track tried={} failed={}", nGBLFitSingle, nGBLFitSingleFail, nGBLFitMulti, nGBLFitMultiFail);
  LOGP(info, "Detector points: TPC={} TOF={}", nTPCPoints, nTOFPoints);
  for (size_t iLayer = 0; iLayer < nITSLrPoints.size(); ++iLayer) {
    LOGP(info, "\tITS layer {}: points={} overlap={}", iLayer, nITSLrPoints[iLayer], nITSLrPointsOvl[iLayer]);
  }
  for (size_t iLayer = 0; iLayer < nTRDLrPoints.size(); ++iLayer) {
    LOGP(info, "\tTRD layer {}: points={}", iLayer, nTRDLrPoints[iLayer]);
  }
  for (size_t iLayer = 0; iLayer < nMFTLrPoints.size(); ++iLayer) {
    LOGP(info, "\tMFT layer {}: points={}", iLayer, nMFTLrPoints[iLayer]);
  }
  const std::string pattern = option == nullptr ? std::string{} : std::string{option};
  if (!pattern.empty()) {
    const geomutils::VolumePattern volumePattern(pattern);
    LOGP(info, "Volume statistics for pattern '{}':", pattern);
    for (const auto& [label, count] : nTrcByLabel) {
      const auto nameIt = labelToSymName.find(label);
      if (nameIt != labelToSymName.end() && matchesVolumePattern(volumePattern, nameIt->second)) {
        LOGP(info, "\t{}: {}", nameIt->second, count);
      }
    }
  }
}

} // namespace o2::align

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

#ifndef O2_ALIGN_PROCESSING_STATS_H
#define O2_ALIGN_PROCESSING_STATS_H

#include <TObject.h>
#include <TH1F.h>
#include <array>
#include <map>
#include <string>
#include <vector>

#include "O2Align/Label.h"

class TCollection;

namespace o2::align
{
struct ProcessingStats : public TObject {
  uint32_t nTF{0};               // processed TFs
  uint32_t nPV{0};               // processed PVs, excluding the unassociated-track bucket
  uint32_t nPVRefitAcc{0};       // PVs accepted by the vertex-constraint refit
  uint32_t nPVGBLAcc{0};         // PVs with a successful composed (multi-track) barrel GBL fit, see nMFTPVGBLAcc for MFT
  uint32_t nTrc{0};              // selected tracks submitted for refit and GBL processing
  uint32_t nTrcMultiPVAcc{0};    // tracks accepted by a composed multi-track PV GBL fit
  uint32_t nTrcSinglePVAcc{0};   // tracks accepted by a single-track GBL fit with PV constraint
  uint32_t nTrcNoPVAcc{0};       // tracks accepted by a single-track GBL fit without PV constraint
  uint32_t nPVRefitTried{0};     // PV refits attempted (enough usable contributors)
  uint32_t nPVRefitFailed{0};    // PV refits which failed
  uint32_t nGBLFitSingle{0};     // single-track GBL trajectories submitted to the fit
  uint32_t nGBLFitSingleFail{0}; // single-track GBL trajectories not accepted (construction, fit or chi2 failure)
  uint32_t nGBLFitMulti{0};      // multi-track (composed) GBL trajectories submitted to the fit
  uint32_t nGBLFitMultiFail{0};  // multi-track GBL trajectories not accepted (construction, fit or chi2 failure)

  std::array<uint32_t, 7> nITSLrPoints{0};    // number of ITS points per layer contribuing
  std::array<uint32_t, 7> nITSLrPointsOvl{0}; // number of ITS overlap points per layer contribuing
  std::array<uint32_t, 6> nTRDLrPoints{0};    // number of TRD points per layer contribuing
  uint32_t nTPCPoints{0};                     // number of TPC points contribuing
  uint32_t nTOFPoints{0};                     // number of TOF points contribuing
  std::array<uint32_t, 10> nMFTLrPoints{0};   // number of MFT points per layer (half-disk plane) contribuing

  // MFT (forward) tracks, see doc/MFT.md
  uint32_t nMFTTrc{0};            // selected MFT tracks submitted for refit and GBL processing
  uint32_t nMFTTrcPVSel{0};       // MFT tracks passing the DCA selection to the refitted PV (treated as its contributors)
  uint32_t nMFTPVGBLAcc{0};       // PVs with at least one successful composed (multi-track) MFT GBL fit, see nPVGBLAcc for the barrel
  uint32_t nMFTTrcMultiPVAcc{0};  // MFT tracks accepted by a composed multi-track PV GBL fit
  uint32_t nMFTTrcSinglePVAcc{0}; // MFT tracks accepted by a single-track GBL fit with PV constraint
  uint32_t nMFTTrcNoPVAcc{0};     // MFT tracks accepted by a single-track GBL fit without PV constraint

  std::map<int, uint32_t> nTrcByLabel;              // number of tracks accepted by GBL fit, indexed by the int label of the volume they belong to
  std::map<int, std::string> labelToSymName;        // optional symbolic name of the volume corresponding to the int label
  std::map<std::string, int> symNameToLabel;        // optional int label of the volume corresponding to the symbolic name
  std::map<int, std::vector<double>> mvPriorBySlot; // calibration slot ID -> mean-vertex prior (X,Y,Z,SlopeX,SlopeY, mvbias included) the fitted corrections of that slot are relative to

  Long64_t Merge(TCollection* collection);

  std::string asString() const;
  TH1F createStatHisto(const std::string& pattern) const;
  void Print(Option_t* option = "") const override;

  ClassDefOverride(ProcessingStats, 7);
};
} // namespace o2::align

#endif

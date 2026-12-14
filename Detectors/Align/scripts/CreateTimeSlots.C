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

/*
   Read a list of TFIDInfo objects from a root file or a text file with 1 root file per line and create a JSON file
   with time slots of fixed duration (intervalSec) for the mean vertex priors (MV) calibration.
 */

#include "Framework/Logger.h"
#if !defined(__CLING__) || defined(__ROOTCLING__)
#include <TChain.h>
#include <TTree.h>
#include <TFile.h>
#include <TKey.h>
#include <TString.h>
#include <TROOT.h>
#include <TGrid.h>
#include <fstream>
#include <vector>
#include <algorithm>
#include "CommonDataFormat/TFIDInfo.h"
#include "CCDB/BasicCCDBManager.h"
#include "DataFormatsParameters/AggregatedRunInfo.h"
#include "CommonConstants/LHCConstants.h"
#endif

using TFIDInfo = o2::dataformats::TFIDInfo;

//_________________________________________________________________
// make sure the grid connection exists before an alien:// file is accessed
void checkGridConnection(const char* flName)
{
  if (!TString(flName).BeginsWith("alien://")) {
    return;
  }
  if (!(gGrid && gGrid->IsConnected()) && !TGrid::Connect("alien://")) {
    LOGP(fatal, "Failed to create a grid connection");
  }
}

//_________________________________________________________________
// load a chain of "tfidTree" trees from a single .root file or from a text file with 1 root file per line
TChain* loadTFIDChain(const char* inpData, const char* chName = "tfidTree")
{
  TChain* chain = new TChain(chName);
  if (!inpData) {
    return chain;
  }
  TString inpDtStr = inpData;
  if (inpDtStr.EndsWith(".root")) {
    checkGridConnection(inpData);
    LOGP(info, "Adding {}", inpData);
    chain->AddFile(inpData);
  } else {
    std::ifstream inpf(inpData);
    if (!inpf.good()) {
      LOGP(error, "Failed on input filename {}", inpData);
      delete chain;
      return nullptr;
    }
    TString flName;
    flName.ReadLine(inpf);
    while (!flName.IsNull()) {
      flName = flName.Strip(TString::kBoth, ' ');
      if (flName.BeginsWith("//") || flName.BeginsWith("#")) {
        flName.ReadLine(inpf);
        continue;
      }
      flName = flName.Strip(TString::kBoth, ',');
      flName = flName.Strip(TString::kBoth, '"');
      checkGridConnection(flName.Data());
      LOGP(info, "Adding {}", flName.Data());
      chain->AddFile(flName.Data());
      flName.ReadLine(inpf);
    }
  }
  int n = chain->GetEntries();
  if (n < 1) {
    LOGP(warn, "Obtained chain is empty");
    delete chain;
    return nullptr;
  }
  LOGP(info, "Opened {} chain with {} entries", chName, n);
  return chain;
}

//_________________________________________________________________
void CreateTimeSlots(const char* o2tfinfolist = "o2_tfidinfo.root", const char* outName = "MVSlots.json", int intervalSec = 900, int maxIntervalID = -1)
{
  const int startID = 0;
  if (intervalSec <= 0) {
    LOGP(error, "intervalSec must be positive, got {}", intervalSec);
    return;
  }
  TChain* chain = loadTFIDChain(o2tfinfolist);
  if (!chain) {
    LOGP(error, "Failed to load tfidTree chain from {}", o2tfinfolist);
    return;
  }
  TFIDInfo* tfid = nullptr;
  chain->SetBranchAddress("tfidinfo", &tfid);
  o2::parameters::AggregatedRunInfo curRunInfo;
  auto& ccdb = o2::ccdb::BasicCCDBManager::instance();

  auto setTimeStamp = [&](TFIDInfo& tfid) {
    if (int(tfid.runNumber) != curRunInfo.runNumber) {
      LOGP(info, "Processing run {} (run number changed from {})", tfid.runNumber, curRunInfo.runNumber);
      curRunInfo = curRunInfo.buildAggregatedRunInfo(ccdb, tfid.runNumber);
    }
    tfid.creation = (curRunInfo.orbitReset + static_cast<int64_t>(tfid.firstTForbit * o2::constants::lhc::LHCOrbitMUS)) * 1e-3;
  };

  std::vector<TFIDInfo> tfids;
  long nent = chain->GetEntries();
  tfids.reserve(nent);
  for (long ient = 0; ient < nent; ient++) {
    chain->GetEntry(ient);
    if (!tfid || tfid->creation == -1UL || tfid->runNumber == -1U) { // ignore dummy/incomplete records
      continue;
    }
    tfids.push_back(*tfid);
    setTimeStamp(tfids.back());
  }
  delete chain;
  if (tfids.empty()) {
    LOGP(error, "No valid TFIDInfo records found in {}", o2tfinfolist);
    return;
  }
  // input timestamps come in random order
  std::sort(tfids.begin(), tfids.end(), [](const TFIDInfo& a, const TFIDInfo& b) {
    return a.creation == b.creation ? a.firstTForbit < b.firstTForbit : a.creation < b.creation;
  });

  const uint64_t intervalMS = uint64_t(intervalSec) * 1000;
  std::vector<std::pair<size_t, size_t>> intervals; // 1st / last index in tfids of each interval
  size_t iStart = 0;
  for (size_t i = 1; i < tfids.size(); i++) {

    // close the current interval if its duration would exceed intervalSec or if the run number changes
    if (tfids[i].creation - tfids[iStart].creation > intervalMS || tfids[i].runNumber != tfids[iStart].runNumber) {
      intervals.emplace_back(iStart, i - 1);
      iStart = i;
    }
  }
  intervals.emplace_back(iStart, tfids.size() - 1);

  int lastID = startID + int(intervals.size()) - 1;
  if (maxIntervalID >= 0 && lastID > maxIntervalID) {
    LOGP(fatal, "Reached interval ID {} exceeding maxIntervalID={}", lastID, maxIntervalID);
  }

  std::ofstream outf(outName);
  if (!outf.good()) {
    LOGP(fatal, "Failed to open output file {}", outName);
  }
  outf << "[\n";
  for (size_t iint = 0; iint < intervals.size(); iint++) {
    const auto& tfS = tfids[intervals[iint].first];
    const auto& tfE = tfids[intervals[iint].second];
    outf << R"(  {)" << "\n"
         << R"(    "run":)" << tfS.runNumber << ",\n"
         << R"(    "ID":)" << startID + int(iint) << ",\n"
         << R"(    "tsS":)" << tfS.creation << ",\n"
         << R"(    "tsE":)" << tfE.creation + static_cast<int64_t>(curRunInfo.orbitsPerTF * o2::constants::lhc::LHCOrbitMUS * 1e-3) << "\n"
         << R"(  })" << (iint + 1 < intervals.size() ? "," : "") << "\n";
  }
  outf << "]\n";
  outf.close();
  LOGP(info, "Wrote {} intervals (IDs {} ... {}) of max {} s duration to {}", intervals.size(), startID, lastID, intervalSec, outName);
}

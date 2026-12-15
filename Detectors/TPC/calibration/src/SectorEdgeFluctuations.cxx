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

/// \file SectorEdgeFluctuations.cxx
/// \brief Class to parse and query time-dependent TPC sector edge fluctuation intervals

#include "TPCCalibration/SectorEdgeFluctuations.h"
#include "DataFormatsTPC/Defs.h"
#include "TTree.h"
#include "TFile.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>

#include "Framework/Logger.h"

namespace o2::tpc
{

namespace
{
std::string trim(const std::string& str)
{
  const auto s = str.find_first_not_of(" \t\r\n");
  const auto e = str.find_last_not_of(" \t\r\n");
  return (s == std::string::npos) ? "" : str.substr(s, e - s + 1);
}

/// true if the string is a non-empty sequence of digits
bool isNumber(const std::string& str)
{
  return !str.empty() && std::all_of(str.begin(), str.end(), [](unsigned char c) { return std::isdigit(c); });
}
} // namespace

int SectorEdgeFluctuations::parseSectorId(const std::string& sectorStr)
{
  if (sectorStr.size() < 2 || sectorStr.size() > 3) {
    return -1;
  }

  const char side = std::toupper(static_cast<unsigned char>(sectorStr[0]));
  if (side != 'A' && side != 'C') {
    return -1;
  }

  // the sector number: digits only, nothing after it
  const std::string numStr = sectorStr.substr(1);
  if (!isNumber(numStr)) {
    return -1;
  }
  const int num = std::stoi(numStr);

  if (num < 0 || num > 17) {
    return -1;
  }

  return (side == 'A') ? num : (num + SECTORSPERSIDE);
}

std::pair<int, int> SectorEdgeFluctuations::parseBoundaryId(const std::string& boundaryStr)
{
  const auto barPos = boundaryStr.find('|');
  if (barPos == std::string::npos || boundaryStr.find('|', barPos + 1) != std::string::npos) {
    return {-1, -1};
  }
  const int sec0 = parseSectorId(trim(boundaryStr.substr(0, barPos)));
  const int sec1 = parseSectorId(trim(boundaryStr.substr(barPos + 1)));
  if (sec0 < 0 || sec1 < 0 || (sec0 / SECTORSPERSIDE) != (sec1 / SECTORSPERSIDE)) {
    return {-1, -1};
  }
  const int sideOffset = (sec0 / SECTORSPERSIDE) * SECTORSPERSIDE;
  const auto next = [sideOffset](int sec) { return sideOffset + (sec - sideOffset + 1) % SECTORSPERSIDE; };
  if (next(sec0) == sec1) {
    return {sec0, sec1};
  }
  if (next(sec1) == sec0) {
    return {sec1, sec0};
  }
  return {-1, -1};
}

bool SectorEdgeFluctuations::loadFromCSVFile(const std::string& filename)
{
  mIntervals.clear();

  std::ifstream file(filename);
  if (!file.is_open()) {
    LOGP(error, "SectorEdgeFluctuations: cannot open file: {}", filename);
    return false;
  }

  std::string line;
  int lineNum = 0;
  int nSkipped = 0;
  int nLoaded = 0;

  while (std::getline(file, line)) {
    ++lineNum;

    // skip empty lines and comments
    const auto firstNonSpace = line.find_first_not_of(" \t\r\n");
    if (firstNonSpace == std::string::npos || line[firstNonSpace] == '#') {
      continue;
    }

    // tokenise on comma
    std::vector<std::string> tokens;
    {
      std::stringstream ss(line);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        tokens.push_back(trim(tok));
      }
    }

    // minimum: runNum(0), startMS(1), endMS(2), duration(3), label(4); sectors are optional
    if (tokens.size() < 5) {
      LOGP(warning, "SectorEdgeFluctuations: skipping malformed line {}", lineNum);
      ++nSkipped;
      continue;
    }

    int run = -1;
    try {
      if (!isNumber(tokens[0])) {
        throw std::invalid_argument(tokens[0]);
      }
      run = std::stoi(tokens[0]);
    } catch (...) {
      LOGP(warning, "SectorEdgeFluctuations: cannot parse run number on line {}", lineNum);
      ++nSkipped;
      continue;
    }

    SectorEdgeInterval interval;
    try {
      if (!isNumber(tokens[1]) || !isNumber(tokens[2])) {
        throw std::invalid_argument(tokens[1] + ", " + tokens[2]);
      }
      interval.startTimeMS = std::stoll(tokens[1]);
      interval.endTimeMS = std::stoll(tokens[2]);
    } catch (...) {
      LOGP(warning, "SectorEdgeFluctuations: cannot parse timestamps on line {}", lineNum);
      ++nSkipped;
      continue;
    }

    if (interval.endTimeMS < interval.startTimeMS) {
      LOGP(warning, "SectorEdgeFluctuations: end < start on line {}, skipping", lineNum);
      ++nSkipped;
      continue;
    }

    // deduplicate: last occurrence of a sector edge in the line wins
    const auto setScale = [](std::vector<std::pair<int, float>>& sectors, int sectorId, float scale) {
      auto dup = std::find_if(sectors.begin(), sectors.end(), [sectorId](const std::pair<int, float>& p) { return p.first == sectorId; });
      if (dup != sectors.end()) {
        dup->second = scale;
      } else {
        sectors.emplace_back(sectorId, scale);
      }
    };

    // tokens[4] is the human-readable label; sectors and boundaries start at index 5
    int nTokens = 0;
    for (size_t i = 5; i < tokens.size(); ++i) {
      if (tokens[i].empty()) {
        continue;
      }
      ++nTokens;
      std::string sectorStr = tokens[i];
      float scale = 1.0f;

      // parse optional "SectorID=scale" / "BoundaryID=scale" suffix
      const auto eqPos = sectorStr.find('=');
      if (eqPos != std::string::npos) {
        const std::string scaleStr = trim(sectorStr.substr(eqPos + 1));
        size_t nUsed = 0;
        try {
          scale = std::stof(scaleStr, &nUsed);
        } catch (...) {
          nUsed = 0;
        }
        if (scaleStr.empty() || nUsed != scaleStr.size() || !std::isfinite(scale)) {
          LOGP(warning, "SectorEdgeFluctuations: cannot parse scale in '{}' on line {}, skipping token", tokens[i], lineNum);
          continue;
        }
        sectorStr = trim(sectorStr.substr(0, eqPos));
      }

      // boundary "A3|A4": scale of the upper edge of A3 (CalSecEdgeCorrection) and of the lower edge of A4 (CalSecEdgeCorrLower)
      if (sectorStr.find('|') != std::string::npos) {
        const auto [secLow, secUp] = parseBoundaryId(sectorStr);
        if (secLow < 0) {
          LOGP(warning, "SectorEdgeFluctuations: unknown boundary '{}' on line {}, skipping token", sectorStr, lineNum);
          continue;
        }
        setScale(interval.sectors, secLow, scale);
        setScale(interval.sectorsLower, secUp, scale);
        continue;
      }

      // sector "A3": both edges of A3
      const int sectorId = parseSectorId(sectorStr);
      if (sectorId < 0) {
        LOGP(warning, "SectorEdgeFluctuations: unknown sector '{}' on line {}, skipping token", sectorStr, lineNum);
        continue;
      }
      setScale(interval.sectors, sectorId, scale);
      setScale(interval.sectorsLower, sectorId, scale);
    }

    if (nTokens == 0) {
      // no sector or boundary tokens: both edges of all 36 sectors
      const int nSec = SECTORSPERSIDE * SIDES;
      for (int s = 0; s < nSec; ++s) {
        interval.sectors.emplace_back(s, 1.0f);
        interval.sectorsLower.emplace_back(s, 1.0f);
      }
    } else if (interval.sectors.empty() && interval.sectorsLower.empty()) {
      LOGP(warning, "SectorEdgeFluctuations: no valid sector or boundary on line {}, skipping line", lineNum);
      ++nSkipped;
      continue;
    }
    mIntervals[run].push_back(std::move(interval));
    ++nLoaded;
  }

  // sort each run's intervals by start time so getSectorsAtTime can break early
  for (auto& [run, intervals] : mIntervals) {
    std::sort(intervals.begin(), intervals.end(), [](const SectorEdgeInterval& a, const SectorEdgeInterval& b) {
      return a.startTimeMS < b.startTimeMS;
    });
  }

  LOGP(info, "SectorEdgeFluctuations: loaded {} intervals for {} run(s) from '{}' ({} lines skipped)", nLoaded, mIntervals.size(), filename, nSkipped);
  return true;
}

std::vector<std::pair<int, float>> SectorEdgeFluctuations::getSectorsAtTime(int run, Long64_t timestampMS, bool lowerMap) const
{
  const auto runIt = mIntervals.find(run);
  if (runIt == mIntervals.end()) {
    return {};
  }

  // Collect all sectors whose interval is active at timestampMS.
  // When the same sector appears in multiple overlapping intervals, keep the
  // scale from the interval with the latest endTimeMS (most specific).
  //   sectorBestScale: sectorId -> {scale, endTimeMS}
  std::map<int, std::pair<float, Long64_t>> sectorBestScale;

  const auto& intervals = runIt->second;
  const auto endIt = std::upper_bound(intervals.begin(), intervals.end(), timestampMS, [](Long64_t ts, const SectorEdgeInterval& iv) { return ts < iv.startTimeMS; });

  for (auto it = intervals.begin(); it != endIt; ++it) {
    if (it->endTimeMS < timestampMS) {
      continue;
    }
    for (const auto& [sector, scale] : (lowerMap ? it->sectorsLower : it->sectors)) {
      auto sit = sectorBestScale.find(sector);
      if (sit == sectorBestScale.end() || it->endTimeMS > sit->second.second) {
        sectorBestScale[sector] = {scale, it->endTimeMS};
      }
    }
  }

  std::vector<std::pair<int, float>> result;
  result.reserve(sectorBestScale.size());
  for (const auto& [sector, scaleAndEnd] : sectorBestScale) {
    result.emplace_back(sector, scaleAndEnd.first);
  }
  return result;
}

void SectorEdgeFluctuations::dumpToFile(const char* file, const char* name, const char* brName)
{
  TFile out(file, "RECREATE");
  TTree tree(name, name);
  tree.SetAutoSave(0);
  tree.Branch(brName, this);
  tree.Fill();
  tree.Write();
  out.Close();
}

void SectorEdgeFluctuations::loadFromFile(const char* inpf, const char* name, const int iEntry, const char* brName)
{
  TFile inp(inpf, "READ");
  if (inp.IsZombie() || !inp.IsOpen()) {
    LOGP(error, "SectorEdgeFluctuations: cannot open file '{}'", inpf);
    return;
  }
  TTree* tree = dynamic_cast<TTree*>(inp.Get(name));
  if (!tree) {
    LOGP(error, "SectorEdgeFluctuations: object '{}' not found or not a TTree in '{}'", name, inpf);
    return;
  }
  setFromTree(*tree, iEntry, brName);
}

void SectorEdgeFluctuations::setFromTree(TTree& tree, const int iEntry, const char* brName)
{
  SectorEdgeFluctuations* msecFlucTmp = this;
  tree.SetBranchAddress(brName, &msecFlucTmp);
  const int entries = tree.GetEntries();
  if (entries > iEntry) {
    tree.GetEntry(iEntry);
  } else {
    LOGP(error, "SectorEdgeFluctuation not found in input file");
  }
  tree.SetBranchAddress(brName, nullptr);
}

} // namespace o2::tpc

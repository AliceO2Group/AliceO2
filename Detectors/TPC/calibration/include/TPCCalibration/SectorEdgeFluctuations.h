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

/// \file SectorEdgeFluctuations.h
/// \brief Class to parse and query time-dependent TPC sector edge fluctuation intervals
/// \author Matthias Kleiner <matthias.kleiner@cern.ch>

#ifndef ALICEO2_TPC_SECTOREDGEFLUCTUATIONS_H
#define ALICEO2_TPC_SECTOREDGEFLUCTUATIONS_H

#include <map>
#include <vector>
#include <string>
#include <utility>
#include "Rtypes.h"

class TTree;

namespace o2::tpc
{

/// One time interval during which a set of TPC sectors has edge fluctuations.
/// The sector edge fluctuation correction has two maps: CalSecEdgeCorrection holds, per sector s, the deltas at its upper
/// edge (the boundary with s+1, local y > 0), CalSecEdgeCorrLower the deltas at its lower edge (the boundary with s-1,
/// local y < 0). Each sector carries one scaling factor per map; a sector missing from a list is not corrected by that map.
struct SectorEdgeInterval {
  Long64_t startTimeMS{0};                         ///< interval start, Unix time in ms
  Long64_t endTimeMS{0};                           ///< interval end,   Unix time in ms
  std::vector<std::pair<int, float>> sectors;      ///< {o2SectorId, scalingFactor} for CalSecEdgeCorrection (upper edges)
  std::vector<std::pair<int, float>> sectorsLower; ///< {o2SectorId, scalingFactor} for CalSecEdgeCorrLower (lower edges)
  ClassDefNV(SectorEdgeInterval, 2);
};

/// Parses and queries TPC sector edge fluctuation intervals from a CSV text file.
///
/// Expected line format (comma-separated, whitespace around tokens is ignored):
///   runNumber, startMS, endMS, durationMS, label[, BoundaryID[=scale] | SectorID[=scale], ...]
///
/// BoundaryID = two neighbouring sectors of the same side, e.g. A3|A4 or A17|A0 (either order), is the boundary
/// between them: A3|A4=f scales the upper edge of A3 (CalSecEdgeCorrection) and the lower edge of A4
/// (CalSecEdgeCorrLower) by f, so a sector between two fluctuating boundaries gets one scale per edge.
/// SectorID (e.g. A3, C14): A3=f scales both edges of A3 by f.
/// The default scale is 1.0. If a sector edge is set more than once on a line, the last value is used.
///
/// Without any sector or boundary token, the interval is applied to both edges of all 36 sectors (A0-A17 and C0-C17)
/// with scale 1.0. A line whose tokens all fail to parse is skipped.
///
/// Examples:
///   560352,1732244770094,1732244771094,1000,edge distortions,A3
///   560352,1732244771344,1732244776344,5000,edge distortions,A3=1.2,C0,C1=0.6,C2,C3
///   560352,1732244771344,1732244772344,1000,edge distortions,A1|A2=0.4,A2|A3=-1.1,C1|C2=2.3
///
/// If the same sector appears in multiple overlapping intervals at a queried
/// timestamp, the scale from the interval with the latest end-time is used.
class SectorEdgeFluctuations
{
 public:
  /// Load intervals from file. Clears any previously loaded data.
  /// Throws std::runtime_error if the file cannot be opened.
  bool loadFromCSVFile(const std::string& filename);

  /// dump this object to a file
  /// \param file output file
  /// \param name name of the output object
  void dumpToFile(const char* file, const char* name = "ccdb_object", const char* brName = "SectorEdgeFluctuation");

  /// load from input file (which were written using the dumpToFile method)
  /// \param inpf input file
  /// \param name name of the object in the file
  void loadFromFile(const char* inpf, const char* name = "ccdb_object", const int iEntry = 0, const char* brName = "SectorEdgeFluctuation");

  /// set this object from input tree
  void setFromTree(TTree& tree, const int iEntry = 0, const char* brName = "SectorEdgeFluctuation");

  /// Returns all {o2SectorId, scalingFactor} pairs active for the given run
  /// at the given Unix timestamp (milliseconds). Returns empty if none are active
  /// or if the run is not known.
  /// \param lowerMap false: scales for CalSecEdgeCorrection, true: scales for CalSecEdgeCorrLower
  std::vector<std::pair<int, float>> getSectorsAtTime(int run, Long64_t timestampMS, bool lowerMap = false) const;

  /// Convert a sector string such as "A3" or "C14" to the O2 integer sector
  /// index (0-35). Returns -1 on parse error (also for anything after the number).
  static int parseSectorId(const std::string& sectorStr);

  /// Convert a boundary string such as "A3|A4" or "A17|A0" (neighbouring sectors of one side, either order) to
  /// {lower sector, upper sector} = {s, s+1}. Returns {-1, -1} on parse error (also for more than one '|').
  static std::pair<int, int> parseBoundaryId(const std::string& boundaryStr);

  /// Total number of intervals across all runs.
  size_t size() const
  {
    size_t n = 0;
    for (const auto& [run, v] : mIntervals) {
      n += v.size();
    }
    return n;
  }

  /// number of total runs stored
  size_t getNRuns() const { return mIntervals.size(); }
  bool empty() const { return mIntervals.empty(); }

  /// get stored data
  const auto& getIntervals() const { return mIntervals; }

 private:
  /// Per-run intervals, each sorted by startTimeMS.
  std::map<int, std::vector<SectorEdgeInterval>> mIntervals;

  ClassDefNV(SectorEdgeFluctuations, 1);
};

} // namespace o2::tpc

#endif // ALICEO2_TPC_SECTOREDGEFLUCTUATIONS_H

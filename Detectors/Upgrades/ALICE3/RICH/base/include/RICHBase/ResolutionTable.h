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

#ifndef O2_RICH_RESOLUTION_TABLE_H
#define O2_RICH_RESOLUTION_TABLE_H
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
namespace o2::rich
{
// Two columns ring value, or three columns ring tile value. Explicit tile wins.
// Units are determined by the calling option (rad or ns).
class ResolutionTable
{
  std::map<std::pair<int, int>, double> values;

 public:
  explicit ResolutionTable(const std::string& path, bool allowNegative = false)
  {
    if (path.empty())
      return;
    std::ifstream in(path);
    if (!in)
      throw std::runtime_error("Cannot open table " + path);
    std::string line;
    while (std::getline(in, line)) {
      line = line.substr(0, line.find('#'));
      std::istringstream s(line);
      int ring, tile = -1;
      double v;
      std::string a, b, extra;
      if (!(s >> ring)) {
        if (line.find_first_not_of(" \t\r") != std::string::npos)
          throw std::runtime_error("Invalid table line " + line);
        continue;
      }
      if (!(s >> a))
        throw std::runtime_error("Missing table value");
      size_t n = 0;
      if (s >> b) {
        tile = std::stoi(a, &n);
        if (n != a.size() || tile < 0)
          throw std::runtime_error("Invalid tile");
        v = std::stod(b, &n);
        if (n != b.size() || s >> extra)
          throw std::runtime_error("Invalid table row");
      } else {
        v = std::stod(a, &n);
        if (n != a.size())
          throw std::runtime_error("Invalid table value");
      }
      if (ring < 0 || !std::isfinite(v) || (!allowNegative && v < 0) || !values.emplace(std::make_pair(ring, tile), v).second)
        throw std::runtime_error("Invalid or repeated table row");
    }
    if (values.empty())
      throw std::runtime_error("Empty table " + path);
  }
  double get(int ring, int tile, double fallback) const
  {
    if (values.empty())
      return fallback;
    auto i = values.find({ring, tile});
    if (i == values.end())
      i = values.find({ring, -1});
    if (i == values.end())
      throw std::runtime_error("Missing table value for ring/tile " + std::to_string(ring) + "/" + std::to_string(tile));
    return i->second;
  }
};
} // namespace o2::rich
#endif

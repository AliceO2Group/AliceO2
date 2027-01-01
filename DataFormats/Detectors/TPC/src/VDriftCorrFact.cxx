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

/// \file VDriftCorrFact.cxx
/// \author Matthias Kleiner <matthias.kleiner@cern.ch>

#include "DataFormatsTPC/VDriftCorrFact.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <fmt/format.h>

using namespace o2::tpc;

namespace
{
/// first node after the given time
auto findNodeAfter(const std::vector<VDriftNode>& nodes, long timeMS)
{
  return std::upper_bound(nodes.begin(), nodes.end(), timeMS, [](long time, const VDriftNode& node) { return time < node.time; });
}
} // namespace

void VDriftCorrFact::addNode(long timeMS, float vDrift, float timeOffset)
{
  if (!(refVDrift > 0.f) || !std::isfinite(refVDrift) || !std::isfinite(refTimeOffset)) {
    throw std::invalid_argument(fmt::format("VDriftCorrFact: invalid references of the nodes: refVDrift={} refTimeOffset={}", refVDrift, refTimeOffset));
  }
  if (timeMS <= 0 || !(vDrift > 0.f) || !std::isfinite(vDrift) || !std::isfinite(timeOffset)) {
    throw std::invalid_argument(fmt::format("VDriftCorrFact: invalid node with time={} vDrift={} timeOffset={}", timeMS, vDrift, timeOffset));
  }
  nodes.insert(findNodeAfter(nodes, timeMS), VDriftNode{timeMS, vDrift / refVDrift, timeOffset - refTimeOffset});
}

VDriftCorrFact VDriftCorrFact::getAtTime(long timeMS) const
{
  auto vd = *this;
  if (nodes.empty()) {
    return vd;
  }
  const auto right = findNodeAfter(nodes, timeMS);
  const auto& left = (right == nodes.begin()) ? *right : *(right - 1);
  vd.corrFact = left.corrFact;
  vd.timeOffsetCorr = left.timeOffsetCorr;
  if (right != nodes.begin() && right != nodes.end()) {
    const double weight = static_cast<double>(timeMS - left.time) / (right->time - left.time);
    const auto interpolate = [weight](float a, float b) { return static_cast<float>(a + weight * (static_cast<double>(b) - a)); };
    vd.corrFact = interpolate(left.corrFact, right->corrFact);
    vd.timeOffsetCorr = interpolate(left.timeOffsetCorr, right->timeOffsetCorr);
  }
  vd.refTP = 0.f;
  vd.nodes.clear();
  return vd;
}

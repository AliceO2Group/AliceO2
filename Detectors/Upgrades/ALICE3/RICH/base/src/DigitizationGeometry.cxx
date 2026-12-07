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

#include "RICHBase/DigitizationGeometry.h"
#include "RICHBase/Segmentation.h"
#include <TGeoManager.h>
#include <TGeoNode.h>
#include <TGeoVolume.h>
#include <TGeoArb8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
namespace o2::rich
{
DigitizationGeometry::DigitizationGeometry(TGeoManager& geometry)
{
  auto* top = geometry.GetTopNode();
  if (!top) {
    throw std::runtime_error("Missing top geometry node");
  }
  std::unordered_map<const TGeoVolume*, bool> memo;
  std::function<bool(TGeoVolume*)> containsRICH = [&](TGeoVolume* v) {
    if (auto it = memo.find(v); it != memo.end()) {
      return it->second;
    }
    bool found = std::string(v->GetName()) == "RICHV";
    for (int i = 0; !found && i < v->GetNdaughters(); ++i) {
      found = containsRICH(v->GetNode(i)->GetVolume());
    }
    memo[v] = found;
    return found;
  };
  std::function<void(TGeoNode*, const TGeoHMatrix&, const std::string&, bool)> walk;
  walk = [&](TGeoNode* node, const TGeoHMatrix& parent, const std::string& prefix, bool inRICH) {
    auto* v = node->GetVolume();
    inRICH = inRICH || std::string(v->GetName()) == "RICHV";
    if (!inRICH && !containsRICH(v)) {
      return;
    }
    TGeoHMatrix matrix(parent);
    matrix.Multiply(node->GetMatrix());
    const std::string path = prefix + "/" + node->GetName();
    int ring = -1, tile = -1, consumed = 0;
    const std::string name = v->GetName();
    if (inRICH && std::sscanf(name.c_str(), "RICHPhotoTile_%d_%d%n", &ring, &tile, &consumed) == 2 && consumed == int(name.size())) {
      auto* shape = dynamic_cast<TGeoArb8*>(v->GetShape());
      if (!shape || shape->GetDz() <= 0.) {
        throw std::runtime_error("Unsupported sensitive volume shape: " + name);
      }
      const auto* vertices = shape->GetVertices();
      for (int i = 0; i < 8; ++i) {
        if (std::abs(std::abs(vertices[2 * i]) - Segmentation::Width / 2.) > 1.e-5 ||
            std::abs(std::abs(vertices[2 * i + 1]) - Segmentation::Height / 2.) > 1.e-5) {
          throw std::runtime_error("Sensitive footprint is not the supported 18 x 17 cm rectangle: " + name);
        }
      }
      mModules.push_back({ring, tile, v->GetNumber(), shape->GetDz(), path, matrix});
      return;
    }
    for (int i = 0; i < v->GetNdaughters(); ++i) {
      walk(v->GetNode(i), matrix, path, inRICH);
    }
  };
  walk(top, TGeoHMatrix{}, "", false);
  if (mModules.empty()) {
    throw std::runtime_error("No barrel RICHPhotoTile modules found");
  }
  std::sort(mModules.begin(), mModules.end(), [](const Module& a, const Module& b) {
    return std::tie(a.ring, a.tile) < std::tie(b.ring, b.tile);
  });
  for (size_t i = 1; i < mModules.size(); ++i) {
    if (mModules[i].ring == mModules[i - 1].ring && mModules[i].tile == mModules[i - 1].tile) {
      throw std::runtime_error("Duplicate ring/tile geometry placement");
    }
  }
}
DigitizationGeometry::Match DigitizationGeometry::locate(int rawID, const std::array<double, 3>& global)
{
  // Float hit coordinates can be slightly outside a TGeo surface. 20 um tolerance.
  constexpr double tol = .002;
  auto match = [&](int i) -> Match {
    std::array<double, 3> local{};
    mModules[i].l2g.MasterToLocal(global.data(), local.data());
    if (std::abs(local[0]) <= Segmentation::Width / 2. + tol && std::abs(local[1]) <= Segmentation::Height / 2. + tol && std::abs(local[2]) <= mModules[i].halfThickness + tol) {
      return {i, local};
    }
    return {};
  };
  if (auto it = mHints.find(rawID); it != mHints.end()) {
    auto m = match(it->second);
    if (m.module >= 0) {
      return m;
    }
  }
  Match best;
  for (int i = 0; i < int(mModules.size()); ++i) {
    auto m = match(i);
    if (m.module < 0) {
      continue;
    }
    if (best.module >= 0) {
      throw std::runtime_error("Ambiguous sensitive module for hit position");
    }
    best = m;
  }
  if (best.module >= 0) {
    mHints[rawID] = best.module;
  }
  return best;
}
std::array<double, 3> DigitizationGeometry::global(int module, double x, double y, double z) const
{
  const double local[3] = {x, y, z};
  std::array<double, 3> result{};
  mModules.at(module).l2g.LocalToMaster(local, result.data());
  return result;
}
} // namespace o2::rich

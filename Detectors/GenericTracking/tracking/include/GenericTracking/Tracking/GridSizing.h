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

/// \file GridSizing.h
/// \brief The grid's cells sized by the queries the configured iterations make.
///
/// A layer's cells follow from
/// the windows of the queries that search it, and only those. Two kinds of
/// query search a layer: the tracklet stage's, along a link the iteration
/// takes and with that link's pair window at the iteration's minimum pT,
/// into the link's target layer; and in an iteration that follows its tracks,
/// the follow's, along every link of the layout, outward into the target
/// layer and inward into the source layer.
/// A layer's windows are the widest and the narrowest of them per axis;
/// a layer no query enters is not searched and
/// has one cell per axis.
///
/// The follow's own windows are its predictions', known only per track. The
/// link's pair window at the iteration's minimum pT stands for them on the
/// narrow side alone: on a link across other layers it spans a large part of
/// the circle, wider than the predictions it stands for, and as a layer's
/// widest window it would coarsen the cells of every query into the layer. A layer that
/// only the follow searches has the narrowest of those windows at both ends.

#ifndef GTRK_TRACKING_GRIDSIZING_H_
#define GTRK_TRACKING_GRIDSIZING_H_

#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LinkHoles.h"
#include "GenericTracking/Tracking/MeasurementGrid.h"
#include "GenericTracking/Tracking/SearchWindow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace o2::gtrk
{

/// What a link's pair window and bounds follow from beside the beam spot and
/// the material (`iterationPairWindow`, `iterationParameters`): an
/// iteration's windows, and whether it has no origin
/// (`originlessPairWindow`). Iterations of one key share them.
struct WindowKey {
  SearchWindowParams params;
  bool anywhere = false;
  [[nodiscard]] bool operator==(const WindowKey&) const = default;
};

/// The `WindowKey` of the windows \a params of an iteration from \a source.
[[nodiscard]] inline WindowKey windowKeyOf(const SearchWindowParams& params, VertexSource source) { return {.params = params, .anywhere = source == VertexSource::kNone}; }

/// Per layer, the widest and the narrowest window of the queries \a iterations
/// make into it.
///
/// The window is the pair window the iteration queries with, its scattering
/// \a material's (`layerPairWindow` in PairCut.h); only the cells' sizes
/// follow from it, never which rows a query accepts. Barrel <-> disc links do not size a layer: their window is per
/// seed, from a few percent of the target to
/// all of it, so no cell width follows from it.
template <DetectorLayout Det>
[[nodiscard]] std::array<GridLayerWindow, static_cast<std::size_t>(Detector<Det>::nLayers)> gridLayerWindows(std::span<const IterationSettings> iterations, const VertexConstraint& beamSpot, const LinkMaterial<Det>& material)
{
  std::array<GridLayerWindow, static_cast<std::size_t>(Detector<Det>::nLayers)> result{};
  const auto widen = [&](LayerID layer, const LayerPairWindow& window) {
    auto& entry = result[layer];
    const auto phi = static_cast<double>(window.phiHalfWidth);
    const auto second = static_cast<double>(window.secondHalfWidth);
    entry.narrowPhiHalfWidth = entry.queried ? std::min(entry.narrowPhiHalfWidth, phi) : phi;
    entry.narrowSecondHalfWidth = entry.queried ? std::min(entry.narrowSecondHalfWidth, second) : second;
    entry.phiHalfWidth = std::max(entry.phiHalfWidth, phi);
    entry.secondHalfWidth = std::max(entry.secondHalfWidth, second);
    entry.queried = true;
  };
  constexpr auto kLayers = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  // The follow's narrowest window per layer, apart from the tracklet queries'.
  std::array<GridLayerWindow, kLayers> followed{};
  const auto narrowFollow = [&](LayerID layer, const LayerPairWindow& window) {
    auto& entry = followed[layer];
    const auto phi = static_cast<double>(window.phiHalfWidth);
    const auto second = static_cast<double>(window.secondHalfWidth);
    entry.narrowPhiHalfWidth = entry.queried ? std::min(entry.narrowPhiHalfWidth, phi) : phi;
    entry.narrowSecondHalfWidth = entry.queried ? std::min(entry.narrowSecondHalfWidth, second) : second;
    entry.queried = true;
  };
  // A link's window once per distinct window setting, with or without an
  // origin: the iterations with equal settings share it, as do an
  // iteration's tracklet and follow sizing.
  std::vector<std::pair<WindowKey, std::array<std::optional<LayerPairWindow>, nLinks<Det>>>> derived;
  const auto windowOf = [&](const SearchWindowParams& params, VertexSource source, std::uint32_t link) {
    const auto key = windowKeyOf(params, source);
    auto entry = std::ranges::find_if(derived, [&](const auto& candidate) { return candidate.first == key; });
    if (entry == derived.end()) {
      derived.emplace_back(key, std::array<std::optional<LayerPairWindow>, nLinks<Det>>{});
      entry = std::prev(derived.end());
    }
    auto& window = entry->second[link];
    if (!window.has_value()) {
      const auto& pair = Det::layerLinks[link];
      window = iterationPairWindow<Det>(pair.from, pair.to, params, source, beamSpot, material);
    }
    return *window;
  };
  for (const auto& settings : iterations) {
    // A displaced iteration's windows hold what its pair test admits, up to
    // half a turn and a target's whole length: sized by them the cells would
    // be the prompt iterations' loss. Its queries visit more cells instead;
    // the cells never decide a pair.
    if (settings.windows.impactMax > 0.) {
      continue;
    }
    const auto taken = takenLinks<Det>(settings);
    const auto sizing = [&](std::uint32_t link) {
      const auto& pair = Det::layerLinks[link];
      return taken[link] && Detector<Det>::isBarrelLayer(pair.from) == Detector<Det>::isBarrelLayer(pair.to);
    };
    // Without skips, a link whose pairs can cross another layer is queried
    // only from the sources whose pairs can avoid it, at that layer's ends
    // (LinkHoles.h): it sizes a layer only where no link without holes
    // queries it into the target.
    std::array<bool, nLinks<Det>> edgeOnly{};
    std::array<bool, kLayers> holeFreeInto{};
    for (std::uint32_t link = 0; link < nLinks<Det>; ++link) {
      const auto& pair = Det::layerLinks[link];
      edgeOnly[link] = !settings.skipLinks && (linkHoleLayers<Det>(pair.from, pair.to) & holeLayersOf<Det>(settings.layerMask)) != 0U;
      if (sizing(link) && !edgeOnly[link]) {
        holeFreeInto[pair.to] = true;
      }
    }
    for (std::uint32_t link = 0; link < nLinks<Det>; ++link) {
      if (!sizing(link)) {
        continue;
      }
      const auto& pair = Det::layerLinks[link];
      const auto window = windowOf(settings.windows, settings.vertexSource, link);
      if (!(edgeOnly[link] && holeFreeInto[pair.to])) {
        widen(pair.to, window);
      }
    }
    // The follow searches both layers of every link of the layout, from
    // either end.
    if (settings.follow) {
      for (std::uint32_t link = 0; link < nLinks<Det>; ++link) {
        const auto& pair = Det::layerLinks[link];
        if (Detector<Det>::isBarrelLayer(pair.from) != Detector<Det>::isBarrelLayer(pair.to)) {
          continue;
        }
        const auto window = windowOf(settings.windows, VertexSource::kBeamLine, link);
        narrowFollow(pair.from, window);
        narrowFollow(pair.to, window);
      }
    }
  }
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    const auto& follow = followed[layer];
    if (!follow.queried) {
      continue;
    }
    auto& entry = result[layer];
    if (!entry.queried) {
      entry = {.phiHalfWidth = follow.narrowPhiHalfWidth, .secondHalfWidth = follow.narrowSecondHalfWidth, .queried = true, .narrowPhiHalfWidth = follow.narrowPhiHalfWidth, .narrowSecondHalfWidth = follow.narrowSecondHalfWidth};
      continue;
    }
    entry.narrowPhiHalfWidth = std::min(entry.narrowPhiHalfWidth, follow.narrowPhiHalfWidth);
    entry.narrowSecondHalfWidth = std::min(entry.narrowSecondHalfWidth, follow.narrowSecondHalfWidth);
  }
  return result;
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_GRIDSIZING_H_

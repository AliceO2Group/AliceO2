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

/// \file TRKFT3TOF.h
/// \brief TRKFT3 with ALICE 3's inner and outer TOF as two inactive barrel
///        layers: the TOF clusters found, owned and fitted by the tracking.
///
/// TRKFT3's layers in their original order, the iTOF (r 21.4 cm)
/// inserted as barrel layer 7 between ML layers 6 and 7, and the oTOF (r 92 cm)
/// as barrel layer 12 after the last OT layer: TRKFT3's layers 7-10 are 8-11
/// here, its discs 11-22 are 13-24. Both TOF layers are inactive (LayerSpec.h).
/// A crossing without a hit on them costs no hole (`inactiveLayers`); the
/// schedule's layer masks choose the passes that seed on the iTOF.
/// Sensor IDs are TRKFT3's, then the IOTOF chips at `kFirstTOFSensor` plus
/// O2's IOTOF chip ID (iTOF chips first).
///
/// The TRK links are TRKFT3's renumbered: ML 6 -> ML 7 stays a direct link,
/// beside ML 6 -> iTOF -> ML 7. The links into and out of the TOF layers are
/// traced by `o2-gtrk-layer-links -d TRKFT3TOF`.
///
/// A TOF cluster's time box is the bunch crossing that ends at its time,
/// [t - 1 BC, t] (WorkflowTRK/TRKTOF.h, `tofClusters`): two TOF rows of a track
/// lie within 1 BC of each other, and the box never narrows a TRK readout
/// frame by more than the flight time to the TOF.

#ifndef GTRK_DETECTORS_TRKFT3TOF_H_
#define GTRK_DETECTORS_TRKFT3TOF_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Detectors/TRKFT3.h"

#include <array>
#include <cstdint>

namespace o2::gtrk::detectors
{

namespace trkft3tof
{

/// An IOTOF chip: a rectangle, its frame centred on O2's active matrix, the
/// plane at the sensor's mid-plane (measurement depth 0). Its size, pitch and
/// thickness are O2's runtime IOTOF parameters, taken when the geometry is
/// placed (`alice::placeSpecs`).
inline constexpr SensorSpec kTOFChip{.shape = ShapeType::kRectangle, .halfX = 0., .halfY = 0., .halfThickness = 0., .pitchX = 0., .pitchY = 0.};

/// TRKFT3's layer \a layer in TRKFT3TOF: 0-6 stay, 7-10 move past the iTOF,
/// the discs past the oTOF too.
[[nodiscard]] constexpr LayerID fromTRKFT3(LayerID layer) { return layer <= 6 ? layer : static_cast<LayerID>(layer <= 10 ? layer + 1 : layer + 2); }

/// TRKFT3TOF's layer \a layer in TRKFT3 (`fromTRKFT3` inverted): the iTOF
/// (7) and the oTOF (12) are none of TRKFT3's, kInvalidLayerID.
[[nodiscard]] constexpr LayerID toTRKFT3(LayerID layer)
{
  if (layer == 7 || layer == 12) {
    return kInvalidLayerID;
  }
  return layer <= 6 ? layer : static_cast<LayerID>(layer <= 11 ? layer - 1 : layer - 2);
}

/// TRKFT3's overlap layers (LayerLinks.h `overlapLayers`) renumbered; none on
/// the TOF.
inline constexpr std::uint64_t kOverlapLayers = [] {
  std::uint64_t layers = 0U;
  for (std::int32_t layer = 0; layer < 64; ++layer) {
    if (((TRKFT3::overlapLayers >> layer) & 1U) != 0U) {
      layers |= std::uint64_t{1} << fromTRKFT3(static_cast<LayerID>(layer));
    }
  }
  return layers;
}();

} // namespace trkft3tof

struct TRKFT3TOF {
  static constexpr const char* name = "TRKFT3TOF";
  static constexpr LayerID kInnerTOFLayer = 7;
  static constexpr LayerID kOuterTOFLayer = 12;
  static constexpr std::uint64_t inactiveLayers = (std::uint64_t{1} << kInnerTOFLayer) | (std::uint64_t{1} << kOuterTOFLayer);
  /// The TOF's clusters carry their own time box, [t - 1 BC, t]
  /// (WorkflowTRK/TRKTOF.h), not a readout frame's record.
  static constexpr std::uint64_t hitTimedLayers = inactiveLayers;
  /// The layers with overlapping sensors: TRKFT3's (`trkft3tof::kOverlapLayers`).
  static constexpr std::uint64_t overlapLayers = trkft3tof::kOverlapLayers;
  /// TRKFT3's barrel layers renumbered (`trkft3tof::fromTRKFT3`), with the
  /// iTOF's and the oTOF's chips.
  static constexpr std::array<PlacedLayerSpec, 13> barrelLayers = [] {
    std::array<PlacedLayerSpec, 13> layers{};
    for (std::uint32_t layer = 0; layer < TRKFT3::barrelLayers.size(); ++layer) {
      layers[trkft3tof::fromTRKFT3(static_cast<LayerID>(layer))] = TRKFT3::barrelLayers[layer];
    }
    layers[kInnerTOFLayer] = {.sensorCount = 2352, .sensor = trkft3tof::kTOFChip};
    layers[kOuterTOFLayer] = {.sensorCount = 56544, .sensor = trkft3tof::kTOFChip};
    return layers;
  }();
  static constexpr auto discLayers = TRKFT3::discLayers;
  // clang-format off
  static constexpr std::array<LayerLink, 173> layerLinks{{
    {.from = 0, .to = 1, .sourceMin = -21.42, .sourceMax = 21.42}, // 0.9590
    {.from = 0, .to = 3, .sourceMin = -21.75, .sourceMax = 21.75}, // 0.0040
    {.from = 0, .to = 14, .sourceMin = -22.62, .sourceMax = -18.67}, // 0.0021
    {.from = 0, .to = 15, .sourceMin = -23.72, .sourceMax = -16.92}, // 0.0064
    {.from = 0, .to = 16, .sourceMin = -22.81, .sourceMax = -18.67}, // 0.0000
    {.from = 0, .to = 17, .sourceMin = -23.83, .sourceMax = -16.92}, // 0.0019
    {.from = 0, .to = 18, .sourceMin = -25.14, .sourceMax = -15.17}, // 0.0080
    {.from = 0, .to = 20, .sourceMin = 18.67, .sourceMax = 22.62}, // 0.0021
    {.from = 0, .to = 21, .sourceMin = 16.92, .sourceMax = 23.72}, // 0.0064
    {.from = 0, .to = 22, .sourceMin = 18.67, .sourceMax = 22.81}, // 0.0000
    {.from = 0, .to = 23, .sourceMin = 16.92, .sourceMax = 23.83}, // 0.0019
    {.from = 0, .to = 24, .sourceMin = 15.17, .sourceMax = 25.14}, // 0.0080
    {.from = 1, .to = 2, .sourceMin = -21.86, .sourceMax = 21.86}, // 0.8328
    {.from = 1, .to = 3, .sourceMin = -25.50, .sourceMax = 25.50}, // 0.0782
    {.from = 1, .to = 14, .sourceMin = -25.50, .sourceMax = -11.50}, // 0.0062
    {.from = 1, .to = 15, .sourceMin = -25.50, .sourceMax = -8.38}, // 0.0176
    {.from = 1, .to = 16, .sourceMin = -25.50, .sourceMax = -13.05}, // 0.0000
    {.from = 1, .to = 17, .sourceMin = -25.50, .sourceMax = -9.93}, // 0.0042
    {.from = 1, .to = 18, .sourceMin = -25.50, .sourceMax = -5.26}, // 0.0165
    {.from = 1, .to = 20, .sourceMin = 11.50, .sourceMax = 25.50}, // 0.0062
    {.from = 1, .to = 21, .sourceMin = 8.38, .sourceMax = 25.50}, // 0.0176
    {.from = 1, .to = 22, .sourceMin = 13.05, .sourceMax = 25.50}, // 0.0000
    {.from = 1, .to = 23, .sourceMin = 9.93, .sourceMax = 25.50}, // 0.0042
    {.from = 1, .to = 24, .sourceMin = 5.26, .sourceMax = 25.50}, // 0.0165
    {.from = 2, .to = 3, .sourceMin = -25.50, .sourceMax = 25.50}, // 0.9318
    {.from = 2, .to = 14, .sourceMin = -25.50, .sourceMax = -10.19}, // 0.0026
    {.from = 2, .to = 15, .sourceMin = -25.50, .sourceMax = -10.19}, // 0.0159
    {.from = 2, .to = 16, .sourceMin = -25.50, .sourceMax = -18.56}, // 0.0000
    {.from = 2, .to = 17, .sourceMin = -25.50, .sourceMax = -10.19}, // 0.0021
    {.from = 2, .to = 18, .sourceMin = -25.50, .sourceMax = -10.19}, // 0.0136
    {.from = 2, .to = 20, .sourceMin = 10.19, .sourceMax = 25.50}, // 0.0026
    {.from = 2, .to = 21, .sourceMin = 10.19, .sourceMax = 25.50}, // 0.0159
    {.from = 2, .to = 22, .sourceMin = 18.56, .sourceMax = 25.50}, // 0.0000
    {.from = 2, .to = 23, .sourceMin = 10.19, .sourceMax = 25.50}, // 0.0021
    {.from = 2, .to = 24, .sourceMin = 10.19, .sourceMax = 25.50}, // 0.0136
    {.from = 3, .to = 4, .sourceMin = -54.45, .sourceMax = 54.45}, // 0.8384
    {.from = 3, .to = 13, .sourceMin = -60.54, .sourceMax = -45.34}, // 0.0086
    {.from = 3, .to = 14, .sourceMin = -64.49, .sourceMax = -45.34}, // 0.0482
    {.from = 3, .to = 15, .sourceMin = -64.49, .sourceMax = -45.34}, // 0.0201
    {.from = 3, .to = 16, .sourceMin = -64.49, .sourceMax = -45.40}, // 0.0001
    {.from = 3, .to = 17, .sourceMin = -64.49, .sourceMax = -45.34}, // 0.0022
    {.from = 3, .to = 18, .sourceMin = -64.49, .sourceMax = -45.38}, // 0.0015
    {.from = 3, .to = 19, .sourceMin = 45.34, .sourceMax = 60.54}, // 0.0086
    {.from = 3, .to = 20, .sourceMin = 45.34, .sourceMax = 64.49}, // 0.0482
    {.from = 3, .to = 21, .sourceMin = 45.34, .sourceMax = 64.49}, // 0.0201
    {.from = 3, .to = 22, .sourceMin = 45.40, .sourceMax = 64.49}, // 0.0001
    {.from = 3, .to = 23, .sourceMin = 45.34, .sourceMax = 64.49}, // 0.0022
    {.from = 3, .to = 24, .sourceMin = 45.38, .sourceMax = 64.49}, // 0.0015
    {.from = 4, .to = 5, .sourceMin = -53.12, .sourceMax = 53.12}, // 0.7775
    {.from = 4, .to = 13, .sourceMin = -64.49, .sourceMax = -42.63}, // 0.0793
    {.from = 4, .to = 14, .sourceMin = -64.49, .sourceMax = -42.63}, // 0.0304
    {.from = 4, .to = 15, .sourceMin = -64.49, .sourceMax = -42.65}, // 0.0015
    {.from = 4, .to = 16, .sourceMin = -64.49, .sourceMax = -43.12}, // 0.0000
    {.from = 4, .to = 17, .sourceMin = -64.48, .sourceMax = -46.24}, // 0.0000
    {.from = 4, .to = 18, .sourceMin = -64.44, .sourceMax = -43.27}, // 0.0000
    {.from = 4, .to = 19, .sourceMin = 42.63, .sourceMax = 64.49}, // 0.0793
    {.from = 4, .to = 20, .sourceMin = 42.63, .sourceMax = 64.49}, // 0.0304
    {.from = 4, .to = 21, .sourceMin = 42.65, .sourceMax = 64.49}, // 0.0015
    {.from = 4, .to = 22, .sourceMin = 43.12, .sourceMax = 64.49}, // 0.0000
    {.from = 4, .to = 23, .sourceMin = 46.24, .sourceMax = 64.48}, // 0.0000
    {.from = 4, .to = 24, .sourceMin = 43.27, .sourceMax = 64.44}, // 0.0000
    {.from = 5, .to = 6, .sourceMin = -46.99, .sourceMax = 46.99}, // 0.5199
    {.from = 5, .to = 9, .sourceMin = -48.04, .sourceMax = 48.04}, // 0.0000
    {.from = 5, .to = 12, .sourceMin = -57.59, .sourceMax = 57.59}, // 0.0000
    {.from = 5, .to = 13, .sourceMin = -64.49, .sourceMax = -30.29}, // 0.2373
    {.from = 5, .to = 14, .sourceMin = -64.49, .sourceMax = -30.29}, // 0.0027
    {.from = 5, .to = 15, .sourceMin = -64.48, .sourceMax = -31.40}, // 0.0000
    {.from = 5, .to = 16, .sourceMin = -64.48, .sourceMax = -32.36}, // 0.0000
    {.from = 5, .to = 17, .sourceMin = -64.45, .sourceMax = -34.10}, // 0.0000
    {.from = 5, .to = 18, .sourceMin = -64.48, .sourceMax = -52.00}, // 0.0000
    {.from = 5, .to = 19, .sourceMin = 30.29, .sourceMax = 64.49}, // 0.2373
    {.from = 5, .to = 20, .sourceMin = 30.29, .sourceMax = 64.49}, // 0.0027
    {.from = 5, .to = 21, .sourceMin = 31.40, .sourceMax = 64.48}, // 0.0000
    {.from = 5, .to = 22, .sourceMin = 32.36, .sourceMax = 64.48}, // 0.0000
    {.from = 5, .to = 23, .sourceMin = 34.10, .sourceMax = 64.45}, // 0.0000
    {.from = 5, .to = 24, .sourceMin = 52.00, .sourceMax = 64.48}, // 0.0000
    {.from = 6, .to = 7, .sourceMin = -59.76, .sourceMax = 59.76}, // 0.7980
    {.from = 6, .to = 8, .sourceMin = -47.81, .sourceMax = 47.81}, // 0.1621
    {.from = 6, .to = 9, .sourceMin = -64.49, .sourceMax = 64.49}, // 0.1298
    {.from = 6, .to = 12, .sourceMin = -64.46, .sourceMax = 64.46}, // 0.0000
    {.from = 6, .to = 13, .sourceMin = -64.49, .sourceMax = -25.80}, // 0.3492
    {.from = 6, .to = 14, .sourceMin = -64.49, .sourceMax = -26.88}, // 0.0013
    {.from = 6, .to = 15, .sourceMin = -64.36, .sourceMax = -37.84}, // 0.0000
    {.from = 6, .to = 16, .sourceMin = -64.49, .sourceMax = -30.59}, // 0.0036
    {.from = 6, .to = 17, .sourceMin = -64.49, .sourceMax = -32.94}, // 0.0000
    {.from = 6, .to = 18, .sourceMin = -58.12, .sourceMax = -41.57}, // 0.0000
    {.from = 6, .to = 19, .sourceMin = 25.80, .sourceMax = 64.49}, // 0.3492
    {.from = 6, .to = 20, .sourceMin = 26.88, .sourceMax = 64.49}, // 0.0013
    {.from = 6, .to = 21, .sourceMin = 37.84, .sourceMax = 64.36}, // 0.0000
    {.from = 6, .to = 22, .sourceMin = 30.59, .sourceMax = 64.49}, // 0.0036
    {.from = 6, .to = 23, .sourceMin = 32.94, .sourceMax = 64.49}, // 0.0000
    {.from = 6, .to = 24, .sourceMin = 41.57, .sourceMax = 58.12}, // 0.0000
    {.from = 7, .to = 8, .sourceMin = -50.76, .sourceMax = 50.76}, // 0.2050
    {.from = 7, .to = 9, .sourceMin = -63.91, .sourceMax = 63.92}, // 0.1638
    {.from = 7, .to = 12, .sourceMin = -63.91, .sourceMax = 63.91}, // 0.0000
    {.from = 7, .to = 13, .sourceMin = -63.91, .sourceMax = -31.08}, // 0.3107
    {.from = 7, .to = 14, .sourceMin = -63.91, .sourceMax = -32.22}, // 0.0006
    {.from = 7, .to = 15, .sourceMin = -63.86, .sourceMax = -44.56}, // 0.0000
    {.from = 7, .to = 16, .sourceMin = -63.91, .sourceMax = -35.96}, // 0.0043
    {.from = 7, .to = 17, .sourceMin = -63.91, .sourceMax = -38.47}, // 0.0000
    {.from = 7, .to = 18, .sourceMin = -63.84, .sourceMax = -47.86}, // 0.0000
    {.from = 7, .to = 19, .sourceMin = 31.08, .sourceMax = 63.92}, // 0.3107
    {.from = 7, .to = 20, .sourceMin = 32.22, .sourceMax = 63.91}, // 0.0006
    {.from = 7, .to = 21, .sourceMin = 44.56, .sourceMax = 63.86}, // 0.0000
    {.from = 7, .to = 22, .sourceMin = 35.96, .sourceMax = 63.91}, // 0.0043
    {.from = 7, .to = 23, .sourceMin = 38.47, .sourceMax = 63.91}, // 0.0000
    {.from = 7, .to = 24, .sourceMin = 47.86, .sourceMax = 63.84}, // 0.0000
    {.from = 8, .to = 9, .sourceMin = -64.49, .sourceMax = 64.49}, // 0.9806
    {.from = 8, .to = 13, .sourceMin = -64.49, .sourceMax = -47.39}, // 0.0086
    {.from = 8, .to = 14, .sourceMin = -64.42, .sourceMax = -63.23}, // 0.0000
    {.from = 8, .to = 16, .sourceMin = -64.48, .sourceMax = -59.59}, // 0.0011
    {.from = 8, .to = 19, .sourceMin = 47.39, .sourceMax = 64.49}, // 0.0086
    {.from = 8, .to = 20, .sourceMin = 63.23, .sourceMax = 64.42}, // 0.0000
    {.from = 8, .to = 22, .sourceMin = 59.59, .sourceMax = 64.48}, // 0.0011
    {.from = 9, .to = 10, .sourceMin = -101.31, .sourceMax = 101.31}, // 0.1164
    {.from = 9, .to = 12, .sourceMin = -128.88, .sourceMax = 128.88}, // 0.0328
    {.from = 9, .to = 16, .sourceMin = -128.88, .sourceMax = -69.94}, // 0.4395
    {.from = 9, .to = 17, .sourceMin = -128.88, .sourceMax = -77.47}, // 0.0023
    {.from = 9, .to = 18, .sourceMin = -128.86, .sourceMax = -90.85}, // 0.0000
    {.from = 9, .to = 22, .sourceMin = 69.94, .sourceMax = 128.88}, // 0.4395
    {.from = 9, .to = 23, .sourceMin = 77.47, .sourceMax = 128.88}, // 0.0023
    {.from = 9, .to = 24, .sourceMin = 90.85, .sourceMax = 128.86}, // 0.0000
    {.from = 10, .to = 11, .sourceMin = -101.25, .sourceMax = 101.25}, // 0.1068
    {.from = 10, .to = 12, .sourceMin = -128.88, .sourceMax = 128.88}, // 0.3315
    {.from = 10, .to = 16, .sourceMin = -128.88, .sourceMax = -93.07}, // 0.4463
    {.from = 10, .to = 17, .sourceMin = -128.88, .sourceMax = -113.14}, // 0.0004
    {.from = 10, .to = 22, .sourceMin = 93.07, .sourceMax = 128.88}, // 0.4463
    {.from = 10, .to = 23, .sourceMin = 113.14, .sourceMax = 128.88}, // 0.0004
    {.from = 11, .to = 12, .sourceMin = -128.88, .sourceMax = 128.88}, // 1.0000
    {.from = 13, .to = 9, .sourceMin = 23.67, .sourceMax = 35.16}, // 0.1003
    {.from = 13, .to = 12, .sourceMin = 21.93, .sourceMax = 29.91}, // 0.0000
    {.from = 13, .to = 14, .sourceMin = 9.50, .sourceMax = 33.30}, // 0.7949
    {.from = 13, .to = 15, .sourceMin = 9.50, .sourceMax = 30.65}, // 0.0068
    {.from = 13, .to = 16, .sourceMin = 9.53, .sourceMax = 35.15}, // 0.0972
    {.from = 13, .to = 17, .sourceMin = 9.52, .sourceMax = 33.93}, // 0.0008
    {.from = 13, .to = 18, .sourceMin = 9.93, .sourceMax = 32.06}, // 0.0000
    {.from = 14, .to = 9, .sourceMin = 33.04, .sourceMax = 35.15}, // 0.0000
    {.from = 14, .to = 12, .sourceMin = 26.23, .sourceMax = 34.98}, // 0.0000
    {.from = 14, .to = 15, .sourceMin = 9.50, .sourceMax = 33.81}, // 0.8237
    {.from = 14, .to = 16, .sourceMin = 9.70, .sourceMax = 35.16}, // 0.1736
    {.from = 14, .to = 17, .sourceMin = 9.56, .sourceMax = 35.12}, // 0.0024
    {.from = 14, .to = 18, .sourceMin = 9.60, .sourceMax = 34.96}, // 0.0002
    {.from = 15, .to = 16, .sourceMin = 11.54, .sourceMax = 35.16}, // 0.7945
    {.from = 15, .to = 17, .sourceMin = 9.65, .sourceMax = 35.16}, // 0.1447
    {.from = 15, .to = 18, .sourceMin = 9.50, .sourceMax = 34.84}, // 0.0608
    {.from = 16, .to = 12, .sourceMin = 37.47, .sourceMax = 70.62}, // 0.0496
    {.from = 16, .to = 17, .sourceMin = 14.76, .sourceMax = 67.99}, // 0.9907
    {.from = 16, .to = 18, .sourceMin = 14.77, .sourceMax = 62.66}, // 0.0093
    {.from = 17, .to = 12, .sourceMin = 45.25, .sourceMax = 70.62}, // 0.0550
    {.from = 17, .to = 18, .sourceMin = 14.76, .sourceMax = 67.55}, // 1.0000
    {.from = 18, .to = 12, .sourceMin = 56.53, .sourceMax = 70.62}, // 1.0000
    {.from = 19, .to = 9, .sourceMin = 23.67, .sourceMax = 35.16}, // 0.1003
    {.from = 19, .to = 12, .sourceMin = 21.93, .sourceMax = 29.91}, // 0.0000
    {.from = 19, .to = 20, .sourceMin = 9.50, .sourceMax = 33.30}, // 0.7949
    {.from = 19, .to = 21, .sourceMin = 9.50, .sourceMax = 30.65}, // 0.0068
    {.from = 19, .to = 22, .sourceMin = 9.53, .sourceMax = 35.15}, // 0.0972
    {.from = 19, .to = 23, .sourceMin = 9.52, .sourceMax = 33.93}, // 0.0008
    {.from = 19, .to = 24, .sourceMin = 9.93, .sourceMax = 32.06}, // 0.0000
    {.from = 20, .to = 9, .sourceMin = 33.04, .sourceMax = 35.15}, // 0.0000
    {.from = 20, .to = 12, .sourceMin = 26.23, .sourceMax = 34.98}, // 0.0000
    {.from = 20, .to = 21, .sourceMin = 9.50, .sourceMax = 33.81}, // 0.8237
    {.from = 20, .to = 22, .sourceMin = 9.70, .sourceMax = 35.16}, // 0.1736
    {.from = 20, .to = 23, .sourceMin = 9.56, .sourceMax = 35.12}, // 0.0024
    {.from = 20, .to = 24, .sourceMin = 9.60, .sourceMax = 34.96}, // 0.0002
    {.from = 21, .to = 22, .sourceMin = 11.54, .sourceMax = 35.16}, // 0.7945
    {.from = 21, .to = 23, .sourceMin = 9.65, .sourceMax = 35.16}, // 0.1447
    {.from = 21, .to = 24, .sourceMin = 9.50, .sourceMax = 34.84}, // 0.0608
    {.from = 22, .to = 12, .sourceMin = 37.47, .sourceMax = 70.62}, // 0.0496
    {.from = 22, .to = 23, .sourceMin = 14.76, .sourceMax = 67.99}, // 0.9907
    {.from = 22, .to = 24, .sourceMin = 14.77, .sourceMax = 62.66}, // 0.0093
    {.from = 23, .to = 12, .sourceMin = 45.25, .sourceMax = 70.62}, // 0.0550
    {.from = 23, .to = 24, .sourceMin = 14.76, .sourceMax = 67.55}, // 1.0000
    {.from = 24, .to = 12, .sourceMin = 56.53, .sourceMax = 70.62}, // 1.0000
  }};
  // clang-format on
  static constexpr std::int32_t nSensors = countSensors(barrelLayers, discLayers);
  static constexpr std::int32_t kFirstDiscSensor = TRKFT3::kFirstDiscSensor;
  /// The first TOF sensor's ID: O2's IOTOF chip 0, after every TRKFT3 chip.
  static constexpr std::int32_t kFirstTOFSensor = TRKFT3::nSensors;
};

} // namespace o2::gtrk::detectors

#endif // GTRK_DETECTORS_TRKFT3TOF_H_

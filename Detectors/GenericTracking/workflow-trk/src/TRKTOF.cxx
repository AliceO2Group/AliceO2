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

/// \file TRKTOF.cxx
/// \brief ALICE 3's tracker with its TOF layers (TRKTOF.h): TRKFT3TOF's chips,
///        the IOTOF clusters as ours, frames and depths, its cluster
///        converter and its measurement producer.

#include "GenericTracking/WorkflowTRK/TRKTOF.h"

#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Detectors/TRKFT3TOF.h"
#include "GenericTracking/Alice/Placement.h"
#include "GenericTracking/Workflow/ClusterConverterSpec.h"
#include "GenericTracking/Workflow/GridConfig.h"
#include "GenericTracking/Workflow/MeasurementProducer.h"
#include "GenericTracking/Workflow/MeasurementProducerSpec.h"
#include "GenericTracking/WorkflowTRK/ConditionsTRK.h"

#include "TrkClusterConverter.h"

#include "CommonConstants/LHCConstants.h"
#include "DataFormatsIOTOF/Cluster.h"
#include "IOTOFBase/GeometryTGeo.h"
#include "IOTOFBase/IOTOFBaseParam.h"
#include "IOTOFReconstruction/TopologyClassifier.h"
#include "MathUtils/Cartesian.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace o2::gtrk::alice
{

namespace
{

/// O2's IOTOF chip (`ChipSpecificsParam`). Throws std::runtime_error for a
/// chip without pixels.
const o2::iotof::ChipSpecificsParam& tofChip()
{
  const auto& chip = o2::iotof::ChipSpecificsParam::Instance();
  if (chip.NRows <= 0 || chip.NCols <= 0 || !(chip.PitchRow > 0.F) || !(chip.PitchCol > 0.F)) {
    throw std::runtime_error(std::format("IOTOF chip of {} x {} pixels of {} x {} cm", chip.NRows, chip.NCols, chip.PitchRow, chip.PitchCol));
  }
  return chip;
}

/// The IOTOF active matrix's centre along x, the rows, in O2's chip frame
/// [cm]: off the sensor volume's by the passive edges
/// (GeometryTGeo::detectorToLocal); our chips' origin there.
double tofActiveCentreX(const o2::iotof::GeometryTGeo& geometry)
{
  const auto& chip = tofChip();
  return 0.5 * static_cast<double>(geometry.detectorToLocal(0, 0, 0).X() + geometry.detectorToLocal(chip.NRows - 1, 0, 0).X());
}

/// TRKFT3TOF's \a what per layer: TRKFT3's \a trk on its layers,
/// \a tofValue on the TOF's.
template <typename T>
std::vector<T> onTRKTOFLayers(std::span<const T> trk, const T& tofValue, const char* what)
{
  if (trk.size() != static_cast<std::size_t>(Detector<detectors::TRKFT3>::nLayers)) {
    throw std::invalid_argument(std::format("TRKFT3TOF: {} TRKFT3 layers' {}, the layout has {}", trk.size(), what, Detector<detectors::TRKFT3>::nLayers));
  }
  std::vector<T> result(static_cast<std::size_t>(Detector<detectors::TRKFT3TOF>::nLayers), tofValue);
  for (std::uint32_t layer = 0; layer < trk.size(); ++layer) {
    result[detectors::trkft3tof::fromTRKFT3(static_cast<LayerID>(layer))] = trk[layer];
  }
  return result;
}

} // namespace

template <>
std::vector<Sensor> placeChips<detectors::TRKFT3TOF>()
{
  using Layout = detectors::TRKFT3TOF;
  auto sensors = placeChips<detectors::TRKFT3>();
  for (auto& sensor : sensors) {
    sensor.layer = detectors::trkft3tof::fromTRKFT3(sensor.layer);
  }
  // The IOTOF chips as flat sensors (`flatSensor`'s axes: loc0 along O2's x,
  // the rows, loc1 along its z, the columns), the origin on the active
  // matrix's centre: off the sensor volume's along x by the passive edges,
  // on it along z (GeometryTGeo::detectorToLocal). `tofClusters`' frame
  // (TOFPixelFrame).
  const auto& tof = *o2::iotof::GeometryTGeo::Instance();
  const double cx = tofActiveCentreX(tof);
  const std::int32_t chips = tof.getITOFNumberOfChips() + tof.getOTOFNumberOfChips();
  for (std::int32_t chip = 0; chip < chips; ++chip) {
    const auto* placement = tof.extractMatrixSensor(chip);
    if (placement == nullptr) {
      throw std::runtime_error("TRKFT3TOF: IOTOF chip " + std::to_string(chip) + " has no sensor matrix");
    }
    sensors.push_back(flatSensor(o2::math_utils::Transform3D(*placement), tof.getIOTOFLayer(chip) == 0 ? Layout::kInnerTOFLayer : Layout::kOuterTOFLayer, cx));
  }
  return sensors;
}

template <>
std::array<SensorSpec, Detector<detectors::TRKFT3TOF>::nLayers> placeSpecs<detectors::TRKFT3TOF>()
{
  // TRKFT3's layers as compiled (held to O2's constants in TRK.cxx); the TOF
  // layers' chip from O2's IOTOF parameters: its active matrix, rows along x
  // (`placeChips`), and its sensor's thickness.
  using Layout = detectors::TRKFT3TOF;
  auto specs = Geometry<Layout>::layoutSpecs();
  const auto& chip = tofChip();
  const double thickness = o2::iotof::IOTOFBaseParam::Instance().sensorThickness;
  if (!(thickness > 0.)) {
    throw std::runtime_error(std::format("IOTOF sensor {} cm thick", thickness));
  }
  for (const auto layer : {Layout::kInnerTOFLayer, Layout::kOuterTOFLayer}) {
    specs[layer] = {
      .shape = ShapeType::kRectangle,
      .halfX = 0.5 * static_cast<double>(chip.ActiveMatrixSizeRows()),
      .halfY = 0.5 * static_cast<double>(chip.ActiveMatrixSizeCols()),
      .halfThickness = 0.5 * thickness,
      .pitchX = chip.PitchRow,
      .pitchY = chip.PitchCol,
    };
  }
  return specs;
}

TOFPixelFrame TOFPixelFrame::build(const o2::iotof::GeometryTGeo& geometry)
{
  const auto& specs = tofChip();
  TOFPixelFrame frame;
  while (geometry.isValidIOTOFChipIndex(static_cast<std::int32_t>(frame.chips))) {
    ++frame.chips;
  }
  if (frame.chips == 0) {
    throw std::runtime_error("IOTOF: no chips in the geometry");
  }
  // The pixel centres in the chip frame: x depends on the row alone, z on
  // the column alone (GeometryTGeo::detectorToLocal), about the active
  // matrix's centre (`placeChips<TRKFT3TOF>`), along z O2's own.
  const double cx = tofActiveCentreX(geometry);
  frame.rowX.resize(static_cast<std::size_t>(specs.NRows));
  frame.columnZ.resize(static_cast<std::size_t>(specs.NCols));
  for (std::int32_t row = 0; row < specs.NRows; ++row) {
    frame.rowX[static_cast<std::uint32_t>(row)] = static_cast<float>(static_cast<double>(geometry.detectorToLocal(row, 0, 0).X()) - cx);
  }
  for (std::int32_t column = 0; column < specs.NCols; ++column) {
    frame.columnZ[static_cast<std::uint32_t>(column)] = geometry.detectorToLocal(0, column, 0).Z();
  }
  frame.sigmaX = static_cast<float>(static_cast<double>(specs.PitchRow) / std::sqrt(12.));
  frame.sigmaZ = static_cast<float>(static_cast<double>(specs.PitchCol) / std::sqrt(12.));
  return frame;
}

std::vector<Cluster> tofClusters(std::span<const o2::iotof::Cluster> clusters, const TOFPixelFrame& frame, std::uint32_t tfFirstOrbit, std::int32_t orbitsPerTimeframe, std::vector<std::uint32_t>& kept, TOFSkipped& skipped)
{
  constexpr double kBunchNS = o2::constants::lhc::LHCBunchSpacingNS;
  const auto firstBC = static_cast<std::int64_t>(tfFirstOrbit) * o2::constants::lhc::LHCMaxBunches;
  const std::int64_t durationPS = workflow::timeframeDurationPS(orbitsPerTimeframe);
  const std::int64_t widthPS = psOfBC(1);
  std::vector<Cluster> result;
  result.reserve(clusters.size());
  kept.clear();
  kept.reserve(clusters.size());
  for (std::uint32_t index = 0; index < clusters.size(); ++index) {
    const auto& cluster = clusters[index];
    const auto chip = cluster.getChipID();
    if (chip >= frame.chips) {
      ++skipped.chip;
      continue;
    }
    const float fineNS = cluster.getTimeWrtBc();
    if (std::isnan(fineNS) || fineNS < 0.F || static_cast<double>(fineNS) >= kBunchNS) {
      ++skipped.time;
      continue;
    }
    // The fired pixels' mean centre: the pattern is the cluster's
    // rows x columns, row-major, from its first row and column.
    const std::uint32_t rows = cluster.getRowSpan();
    const std::uint32_t columns = cluster.getColSpan();
    const std::uint32_t mask = cluster.getPattern();
    if (cluster.getTopology() == o2::iotof::Topologies::kHuge || rows == 0 || columns == 0 || rows * columns > o2::iotof::ClusterInfo::NBitsPattern || cluster.getRow() + rows > frame.rowX.size() || cluster.getCol() + columns > frame.columnZ.size()) {
      ++skipped.pattern;
      continue;
    }
    double x = 0.;
    double z = 0.;
    std::int32_t pixels = 0;
    for (std::uint32_t bit = 0; bit < rows * columns; ++bit) {
      if ((mask & (1U << bit)) != 0U) {
        x += static_cast<double>(frame.rowX[cluster.getRow() + (bit / columns)]);
        z += static_cast<double>(frame.columnZ[cluster.getCol() + (bit % columns)]);
        ++pixels;
      }
    }
    if (pixels == 0) {
      ++skipped.pattern;
      continue;
    }
    // Its time from the timeframe's start, the bunch crossings' difference
    // taken first; the box the crossing that ends there, from the
    // timeframe's start at the earliest. A time outside the timeframe is
    // another timeframe's.
    const std::int64_t timePS = psOfBC(static_cast<std::int64_t>(cluster.getBc()) - firstBC) + std::llround(static_cast<double>(fineNS) * 1000.);
    if (timePS < 0 || timePS > durationPS) {
      ++skipped.outside;
      continue;
    }
    std::int64_t start = timePS - widthPS;
    if (start < 0) {
      ++skipped.clamped;
      start = 0;
    }
    result.push_back({
      .chipID = static_cast<SensorID>(detectors::TRKFT3TOF::kFirstTOFSensor + static_cast<std::int32_t>(chip)),
      .xLocal = static_cast<float>(x / pixels),
      .yLocal = static_cast<float>(z / pixels),
      .sigmaXLocal = frame.sigmaX,
      .sigmaYLocal = frame.sigmaZ,
      .timePS = static_cast<std::uint32_t>(start),
      .widthPS = static_cast<std::uint32_t>(widthPS),
      .rowSpan = static_cast<std::uint8_t>(rows),
      .colSpan = static_cast<std::uint8_t>(columns),
    });
    kept.push_back(index);
  }
  // In box-start order, as the measurement producer takes a layer timed per
  // hit (MeasurementProducer.h): its stable counting sort keeps every
  // bucket's rows in it. The clusters come in the clusterer's order.
  std::vector<std::uint32_t> order(result.size());
  std::iota(order.begin(), order.end(), 0U);
  std::ranges::stable_sort(order, {}, [&](std::uint32_t i) { return result[i].timePS; });
  std::vector<Cluster> sorted(result.size());
  std::vector<std::uint32_t> sortedKept(kept.size());
  for (std::uint32_t i = 0; i < order.size(); ++i) {
    sorted[i] = result[order[i]];
    sortedKept[i] = kept[order[i]];
  }
  kept = std::move(sortedKept);
  return sorted;
}

std::vector<FrameTiming> trktofFrameTiming(std::span<const FrameTiming> trk) { return onTRKTOFLayers(trk, FrameTiming{.lengthBC = 1, .firstStartBC = 0}, "frames"); }

std::vector<double> trktofMeasurementDepthsCM(std::span<const double> trk) { return onTRKTOFLayers(trk, 0., "measurement depths"); }

} // namespace o2::gtrk::alice

namespace o2::gtrk::workflow
{

template <>
o2::framework::DataProcessorSpec getClusterConverterSpec<detectors::TRKFT3TOF>(const o2::framework::ConfigContext& /*context*/, bool useMC)
{
  return TrkClusterConverterTask<detectors::TRKFT3TOF>::spec(useMC);
}

template o2::framework::DataProcessorSpec getMeasurementProducerSpec<detectors::TRKFT3TOF>();

} // namespace o2::gtrk::workflow

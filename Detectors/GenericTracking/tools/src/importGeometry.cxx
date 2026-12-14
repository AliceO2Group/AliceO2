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

/// \file importGeometry.cxx
/// \brief Measure the ITS, ITS3, MFT or ALICE 3 TRK layer table from an o2sim
///        geometry, check the compiled one against it, and check our sensors
///        against O2's.
///
/// Loads the geometry, places every chip as GenericTracking/Alice/Placement.h does and
/// prints each layer's chip count as the layout's `barrelLayers` and
/// `discLayers` members, then the layer envelopes the tracking would
/// measure from these placements (Base/LayerEnvelopes.h), for information:
/// where the chips sit is run-time data and nothing compiled holds it.
/// Then it checks the compiled counts against the
/// placements, which is what fails after an O2 geometry change until the table
/// is pasted again.
///
/// For the TRK and ITS3's tiles it also holds our sensors to O2's: every
/// chip's four corner pixels and its middle one, placed by O2's
/// segmentation and L2G matrix and by our sensor, must coincide. (The MC hits
/// on their chips: o2-gtrk-check-hits.)

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Base/LayerEnvelopes.h"
#include "GenericTracking/Base/ProgramOptions.h"
#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/ITS3.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Alice/Placement.h"
#include "GenericTracking/WorkflowITS3/Clusters.h"

#include "DetectorsBase/GeometryManager.h"
#include "FT3Base/GeometryTGeo.h"
#include "ITS3Base/SegmentationMosaix.h"
#include "ITSBase/GeometryTGeo.h"
#include "MathUtils/Cartesian.h"
#include "TRKBase/GeometryTGeo.h"
#include "TRKBase/SegmentationChip.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace bpo = boost::program_options;

namespace o2::gtrk::tools
{

namespace
{

/// How a layer's sensor is named in the layout header.
template <DetectorLayout Det>
std::string sensorName(std::uint32_t layer)
{
  if constexpr (std::same_as<Det, detectors::TRKFT3>) {
    return layer < detectors::trkft3::kVDRadius.size() ? std::format("trkft3::vdSensor({})", layer) : std::string{"trkft3::kChip"};
  } else if constexpr (std::same_as<Det, detectors::ITS3>) {
    return layer < detectors::mosaix::kNominalRadius.size() ? std::format("mosaix::tile({})", layer) : std::string{"alpide::kSensor"};
  } else {
    return "alpide::kSensor";
  }
}

/// The largest distance [cm] over a chip's four corner pixels and its middle
/// one, of \a nRows rows and \a nCols columns, between O2's placement of a
/// pixel and ours: \a distance(row, column).
template <typename Distance>
double worstPixel(std::int32_t nRows, std::int32_t nCols, const Distance& distance)
{
  double worst = 0.;
  for (const auto [row, col] : std::array<std::array<std::int32_t, 2>, 5>{{{0, 0}, {nRows - 1, 0}, {0, nCols - 1}, {nRows - 1, nCols - 1}, {nRows / 2, nCols / 2}}}) {
    worst = std::max(worst, distance(row, col));
  }
  return worst;
}

/// How far our \a sensor places the point \a frame of its frame from O2's
/// \a expected [cm].
double distanceFrom(const Sensor& sensor, const double frame[3], const o2::math_utils::Point3D<double>& expected)
{
  double ours[3];
  sensor.toGlobal(frame, ours);
  return std::hypot(ours[0] - expected.X(), ours[1] - expected.Y(), ours[2] - expected.Z());
}

/// Our sensors against O2's TRK and FT3: pixel centres placed by O2's
/// segmentation and L2G matrix -- through `flatToCurved` on the VD -- and by
/// our sensor. Returns the largest distance [cm].
double checkTRKPixels(std::span<const Sensor> sensors)
{
  using Segmentation = o2::trk::SegmentationChip;
  auto& geometry = *o2::trk::GeometryTGeo::Instance();
  auto& ft3 = *o2::ft3::GeometryTGeo::Instance();
  constexpr auto kFirstDisc = static_cast<std::uint32_t>(detectors::TRKFT3::kFirstDiscSensor);
  double worst = 0.;
  for (std::uint32_t chip = 0; chip < sensors.size(); ++chip) {
    const bool disc = chip >= kFirstDisc;
    const auto id = static_cast<std::int32_t>(disc ? chip - kFirstDisc : chip); // O2's chip ID
    const std::int32_t subDet = disc ? ft3.getSubDetID(id) : geometry.getSubDetID(id);
    const std::int32_t layer = disc ? ft3.getLayer(id) : geometry.getLayer(id); // within the sub-detector
    const auto& spec = Detector<detectors::TRKFT3>::sensor(sensors[chip].layer);
    const std::int32_t nRows = subDet == 0 ? Segmentation::getNRowsVD(layer) : o2::trk::constants::moduleMLOT::chip::nRows;
    const std::int32_t nCols = subDet == 0 ? o2::trk::constants::VD::petal::layer::nCols : o2::trk::constants::moduleMLOT::chip::nCols;
    worst = std::max(worst, worstPixel(nRows, nCols, [&](std::int32_t row, std::int32_t col) {
                       float xRow = 0.F;
                       float zCol = 0.F;
                       Segmentation::detectorToLocalUnchecked(row, col, xRow, zCol, subDet, layer, -1);
                       o2::math_utils::Point3D<double> o2Local{static_cast<double>(xRow), 0., static_cast<double>(zCol)};
                       if (subDet == 0) {
                         const auto curved = Segmentation::flatToCurved(layer, xRow, 0.F);
                         o2Local.SetCoordinates(static_cast<double>(curved.X()), static_cast<double>(curved.Y()), static_cast<double>(zCol));
                       }
                       double frame[3];
                       spec.unrolledToFrame(static_cast<double>(xRow), static_cast<double>(zCol), 0., frame);
                       return distanceFrom(sensors[chip], frame, disc ? ft3.getMatrixL2G(id)(o2Local) : geometry.getMatrixL2G(id)(o2Local));
                     }));
  }
  return worst;
}

/// Our tiles against O2's ITS3 tiles, as checkTRKPixels: pixel centres placed
/// by O2's segmentation, `flatToCurved` and L2G matrix, and by our sensor,
/// whose angle runs against O2's flat coordinate (against O2's angle on a
/// mirrored tile, alice::ITS3Tiles) and whose arc is measured at the inner
/// radius, O2's at the middle one. Returns the largest distance [cm].
double checkITS3Pixels(std::span<const Sensor> sensors)
{
  using o2::its3::SegmentationMosaix;
  auto& geometry = *o2::its::GeometryTGeo::Instance();
  const alice::ITS3Tiles tiles(geometry);
  double worst = 0.;
  for (std::int32_t chip = 0; chip < detectors::ITS3::kFirstOuterSensor; ++chip) {
    const std::int32_t layer = geometry.getLayer(chip);
    const SegmentationMosaix segmentation{layer};
    const auto& sensor = sensors[static_cast<std::uint32_t>(chip)];
    const auto& spec = Detector<detectors::ITS3>::sensor(sensor.layer);
    const auto& l2g = geometry.getMatrixL2G(chip);
    const double sign = tiles.rightHanded(static_cast<std::uint32_t>(chip)) ? -1. : 1.;
    const double middle = detectors::mosaix::middleRadius(layer);
    worst = std::max(worst, worstPixel(SegmentationMosaix::NRows, SegmentationMosaix::NCols, [&](std::int32_t row, std::int32_t col) {
                       float xRow = 0.F;
                       float zCol = 0.F;
                       segmentation.detectorToLocalUnchecked(static_cast<float>(row), static_cast<float>(col), xRow, zCol);
                       float xCurved = 0.F;
                       float yCurved = 0.F;
                       segmentation.flatToCurved(xRow, 0.F, xCurved, yCurved);
                       double frame[3];
                       spec.unrolledToFrame(sign * static_cast<double>(xRow) * spec.radius / middle, static_cast<double>(zCol), middle - spec.radius, frame);
                       return distanceFrom(sensor, frame, l2g(o2::math_utils::Point3D<double>{static_cast<double>(xCurved), static_cast<double>(yCurved), static_cast<double>(zCol)}));
                     }));
  }
  return worst;
}

/// The azimuth a sensor covers at one value of its layer's second
/// coordinate, an arc: from `start` [0, 2 pi) counter-clockwise over `length`.
struct Arc {
  double start = 0.;
  double length = 0.;
};

/// The shorter arc between the azimuths of two points.
Arc arcBetween(const Vec2D& a, const Vec2D& b)
{
  const double from = std::atan2(a[1], a[0]);
  double delta = std::atan2(b[1], b[0]) - from;
  delta = toPMPiOf(delta);
  return delta >= 0. ? Arc{.start = to02PiOf(from), .length = delta} : Arc{.start = to02PiOf(from + delta), .length = -delta};
}

/// A flat sensor's active area in its mid-plane, its corners in order around it, global.
std::array<Vec3D, 4> midPlane(const Sensor& sensor, const SensorSpec& spec)
{
  const std::array<Vec2D, 4> local{{{-spec.halfX, -spec.halfY}, {spec.halfX, -spec.halfY}, {spec.halfX, spec.halfY}, {-spec.halfX, spec.halfY}}};
  std::array<Vec3D, 4> result{};
  for (std::size_t i = 0; i < local.size(); ++i) {
    const double point[3] = {local[i][0], local[i][1], 0.};
    sensor.toGlobal(point, result[i].data());
  }
  return result;
}

/// The angular gap a union of arcs may leave and still count as closed: the
/// rounding of the azimuths of abutting sensors.
constexpr double kAzimuthRounding = 1e-9;

/// Whether \a arcs cover every azimuth.
bool coversCircle(const std::vector<Arc>& arcs)
{
  std::vector<Vec2D> pieces;
  for (const auto& arc : arcs) {
    if (arc.length >= kTwoPi<double>) {
      return true;
    }
    const double end = arc.start + arc.length;
    if (end > kTwoPi<double>) {
      pieces.push_back({arc.start, kTwoPi<double>});
      pieces.push_back({0., end - kTwoPi<double>});
    } else {
      pieces.push_back({arc.start, end});
    }
  }
  std::ranges::sort(pieces);
  double reach = 0.;
  for (const auto& [low, high] : pieces) {
    if (low > reach + kAzimuthRounding) {
      return false;
    }
    reach = std::max(reach, high);
  }
  return reach >= kTwoPi<double> - kAzimuthRounding;
}

/// A disc sensor's arcs on the circle of radius \a r about the beam line,
/// from its mid-plane projected along the beam: a convex quadrilateral.
void discArcs(const std::array<Vec3D, 4>& quad, double r, std::vector<Arc>& arcs)
{
  const auto inside = [&](double x, double y) {
    bool positive = false;
    bool negative = false;
    for (std::size_t i = 0; i < quad.size(); ++i) {
      const auto& a = quad[i];
      const auto& b = quad[(i + 1) % quad.size()];
      const double cross = ((b[0] - a[0]) * (y - a[1])) - ((b[1] - a[1]) * (x - a[0]));
      positive = positive || cross > 0.;
      negative = negative || cross < 0.;
    }
    return !(positive && negative);
  };
  std::vector<double> angles;
  for (std::size_t i = 0; i < quad.size(); ++i) {
    const auto& p = quad[i];
    const auto& q = quad[(i + 1) % quad.size()];
    const double dx = q[0] - p[0];
    const double dy = q[1] - p[1];
    const double a = (dx * dx) + (dy * dy);
    const double b = 2. * ((p[0] * dx) + (p[1] * dy));
    const double c = (p[0] * p[0]) + (p[1] * p[1]) - (r * r);
    const double discriminant = (b * b) - (4. * a * c);
    if (a <= 0. || discriminant < 0.) {
      continue;
    }
    for (const double sign : {-1., 1.}) {
      const double t = (-b + (sign * std::sqrt(discriminant))) / (2. * a);
      if (t >= 0. && t <= 1.) {
        angles.push_back(to02PiOf(std::atan2(p[1] + (t * dy), p[0] + (t * dx))));
      }
    }
  }
  if (angles.empty()) {
    if (inside(r, 0.)) {
      arcs.push_back({.start = 0., .length = kTwoPi<double>});
    }
    return;
  }
  std::ranges::sort(angles);
  for (std::size_t i = 0; i < angles.size(); ++i) {
    const double from = angles[i];
    const double length = i + 1 < angles.size() ? angles[i + 1] - from : angles[0] + kTwoPi<double> - from;
    const double middle = from + (0.5 * length);
    if (length > 0. && inside(r * std::cos(middle), r * std::sin(middle))) {
      arcs.push_back({.start = from, .length = length});
    }
  }
}

/// Where segments p0-p1 and q0-q1 of the transverse plane cross, if they do.
std::optional<Vec2D> crossing(const Vec3D& p0, const Vec3D& p1, const Vec3D& q0, const Vec3D& q1)
{
  const double rx = p1[0] - p0[0];
  const double ry = p1[1] - p0[1];
  const double sx = q1[0] - q0[0];
  const double sy = q1[1] - q0[1];
  const double denominator = (rx * sy) - (ry * sx);
  if (exactlyEqual(denominator, 0.)) {
    return std::nullopt;
  }
  const double t = (((q0[0] - p0[0]) * sy) - ((q0[1] - p0[1]) * sx)) / denominator;
  const double u = (((q0[0] - p0[0]) * ry) - ((q0[1] - p0[1]) * rx)) / denominator;
  if (t < 0. || t > 1. || u < 0. || u > 1.) {
    return std::nullopt;
  }
  return Vec2D{p0[0] + (t * rx), p0[1] + (t * ry)};
}

/// A barrel sensor's arc at \a z: a flat one's cut with the plane at z, seen
/// from the beam line; a curved one's whole arc when z is on it.
void barrelArcs(const Sensor& sensor, const SensorSpec& spec, double z, std::vector<Arc>& arcs)
{
  if (spec.curved()) {
    std::array<Vec2D, 2> ends{};
    for (std::size_t i = 0; i < 2; ++i) {
      double frame[3];
      spec.unrolledToFrame(i == 0 ? -spec.halfX : spec.halfX, 0., spec.halfThickness, frame);
      double global[3];
      sensor.toGlobal(frame, global);
      ends[i] = {global[0], global[1]};
    }
    arcs.push_back(arcBetween(ends[0], ends[1]));
    return;
  }
  const auto quad = midPlane(sensor, spec);
  std::vector<Vec2D> cut;
  for (std::size_t i = 0; i < quad.size(); ++i) {
    const auto& p = quad[i];
    const auto& q = quad[(i + 1) % quad.size()];
    if ((p[2] - z) * (q[2] - z) > 0. || exactlyEqual(p[2], q[2])) {
      continue;
    }
    const double t = (z - p[2]) / (q[2] - p[2]);
    cut.push_back({p[0] + (t * (q[0] - p[0])), p[1] + (t * (q[1] - p[1]))});
  }
  if (cut.size() >= 2U) {
    arcs.push_back(arcBetween(cut.front(), cut.back()));
  }
}

/// Where each layer covers every azimuth: the intervals of its
/// second coordinate -- z on a barrel layer, r on a disc -- at which some
/// sensor's active silicon lies at every azimuth, in increasing order. A
/// barrel sensor counts with its cut by the plane at that z, seen from the
/// beam line; a disc sensor with its mid-plane projected along the beam.
/// Layers numbered barrel first, as for `measureEnvelopes`.
std::vector<std::vector<Vec2D>> measureCoverage(std::span<const Sensor> sensors, std::span<const SensorSpec> specs, std::int32_t nBarrelLayers)
{
  const auto nLayers = static_cast<std::uint32_t>(specs.size());
  std::vector<std::vector<std::uint32_t>> byLayer(nLayers);
  for (std::uint32_t i = 0; i < sensors.size(); ++i) {
    byLayer[sensors[i].layer].push_back(i);
  }
  std::vector<std::vector<Vec2D>> result(nLayers);
  for (std::uint32_t layer = 0; layer < nLayers; ++layer) {
    const bool barrel = std::cmp_less(layer, nBarrelLayers);
    const auto& spec = specs[layer];
    // Each sensor's range of the second coordinate, and the values where the
    // coverage can change: a barrel sensor's ends in z; a disc sensor's
    // corners, its edges' nearest points and the crossings of its edges with
    // its neighbours'.
    struct Span {
      double low;
      double high;
      std::size_t sensor;
    };
    std::vector<Span> spans;
    std::vector<double> critical;
    std::vector<std::array<Vec3D, 4>> quads;
    for (const auto index : byLayer[layer]) {
      const auto extent = extentOf(sensors[index], spec);
      spans.push_back({.low = barrel ? extent.zMin : extent.rMin, .high = barrel ? extent.zMax : extent.rMax, .sensor = quads.size()});
      if (barrel) {
        critical.push_back(extent.zMin);
        critical.push_back(extent.zMax);
        if (!spec.curved()) {
          for (const auto& corner : midPlane(sensors[index], spec)) {
            critical.push_back(corner[2]);
          }
        }
        quads.push_back({});
        continue;
      }
      const auto quad = midPlane(sensors[index], spec);
      quads.push_back(quad);
      for (std::size_t i = 0; i < quad.size(); ++i) {
        const auto& p = quad[i];
        const auto& q = quad[(i + 1) % quad.size()];
        critical.push_back(std::hypot(p[0], p[1]));
        const double dx = q[0] - p[0];
        const double dy = q[1] - p[1];
        const double length2 = (dx * dx) + (dy * dy);
        const double t = length2 > 0. ? -((p[0] * dx) + (p[1] * dy)) / length2 : 0.;
        if (t > 0. && t < 1.) {
          critical.push_back(std::hypot(p[0] + (t * dx), p[1] + (t * dy)));
        }
      }
    }
    if (!barrel) {
      const auto box = [&](std::size_t i) {
        std::array<double, 4> b{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
        for (const auto& corner : quads[i]) {
          b[0] = std::min(b[0], corner[0]);
          b[1] = std::max(b[1], corner[0]);
          b[2] = std::min(b[2], corner[1]);
          b[3] = std::max(b[3], corner[1]);
        }
        return b;
      };
      std::vector<std::array<double, 4>> boxes(quads.size());
      for (std::size_t i = 0; i < quads.size(); ++i) {
        boxes[i] = box(i);
      }
      for (std::size_t i = 0; i < quads.size(); ++i) {
        for (std::size_t j = i + 1; j < quads.size(); ++j) {
          if (boxes[i][0] > boxes[j][1] || boxes[j][0] > boxes[i][1] || boxes[i][2] > boxes[j][3] || boxes[j][2] > boxes[i][3]) {
            continue;
          }
          for (std::size_t a = 0; a < 4; ++a) {
            for (std::size_t b = 0; b < 4; ++b) {
              if (const auto point = crossing(quads[i][a], quads[i][(a + 1) % 4], quads[j][b], quads[j][(b + 1) % 4])) {
                critical.push_back(std::hypot((*point)[0], (*point)[1]));
              }
            }
          }
        }
      }
    }
    std::ranges::sort(critical);
    const auto duplicates = std::ranges::unique(critical);
    critical.erase(duplicates.begin(), duplicates.end());
    std::ranges::sort(spans, {}, &Span::low);
    // Between two neighbouring critical values the coverage is the same:
    // tested at the middle, swept in order with the sensors whose range
    // holds it.
    std::vector<Span> active;
    std::size_t next = 0;
    std::vector<Arc> arcs;
    auto& covered = result[layer];
    for (std::size_t i = 0; i + 1 < critical.size(); ++i) {
      const double value = 0.5 * (critical[i] + critical[i + 1]);
      while (next < spans.size() && spans[next].low <= value) {
        active.push_back(spans[next++]);
      }
      std::erase_if(active, [&](const Span& span) { return span.high < value; });
      arcs.clear();
      for (const auto& span : active) {
        if (barrel) {
          barrelArcs(sensors[byLayer[layer][span.sensor]], spec, value, arcs);
        } else {
          discArcs(quads[span.sensor], value, arcs);
        }
      }
      if (!coversCircle(arcs)) {
        continue;
      }
      if (!covered.empty() && exactlyEqual(covered.back()[1], critical[i])) {
        covered.back()[1] = critical[i + 1];
      } else {
        covered.push_back({critical[i], critical[i + 1]});
      }
    }
  }
  return result;
}

template <DetectorLayout Det>
std::int32_t runFor(const std::string& file)
{
  const auto sensors = alice::placeChips<Det>();
  constexpr auto specs = Geometry<Det>::layoutSpecs();
  const auto measured = measureEnvelopes(sensors, specs, Detector<Det>::nBarrelLayers, kEnvelopeResolution);
  std::vector<std::int32_t> counts(measured.size(), 0);
  for (const auto& sensor : sensors) {
    ++counts[sensor.layer];
  }
  std::cout << std::format("  // Chip counts measured by o2-gtrk-import-geometry from {}: {} chips.\n", file, sensors.size());
  const auto printLayers = [&](const char* member, std::uint32_t first, std::uint32_t end) {
    if (first == end) {
      return;
    }
    std::cout << std::format("  static constexpr std::array<PlacedLayerSpec, {}> {}{{{{\n", end - first, member);
    for (std::uint32_t layer = first; layer < end; ++layer) {
      std::cout << std::format("    {{.sensorCount = {}, .sensor = {}}},\n", counts[layer], sensorName<Det>(layer));
    }
    std::cout << "  }};\n";
  };
  constexpr auto kBarrel = static_cast<std::uint32_t>(Detector<Det>::nBarrelLayers);
  printLayers("barrelLayers", 0, kBarrel);
  printLayers("discLayers", kBarrel, static_cast<std::uint32_t>(measured.size()));
  std::cout << "\n"
            << std::format("Envelopes of the active silicon, rounded outwards to {} um, which the tracking measures at load and nothing compiled holds:\n", kEnvelopeResolution * 1e4) << describeEnvelopes(measured, Detector<Det>::nBarrelLayers);
  // Where each layer covers every azimuth: z on a barrel layer, r on a disc.
  const auto start = std::chrono::steady_clock::now();
  const auto coverage = measureCoverage(sensors, specs, Detector<Det>::nBarrelLayers);
  std::cout << std::format("\nevery azimuth covered, measured in {:.3f} s:\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  for (std::uint32_t layer = 0; layer < coverage.size(); ++layer) {
    std::string line = std::format("layer {}:", layer);
    for (const auto& [low, high] : coverage[layer]) {
      line += std::format(" [{:.4f}, {:.4f}]", low, high);
    }
    std::cout << line << '\n';
  }
  std::int32_t status = 0;
  for (std::uint32_t layer = 0; layer < measured.size(); ++layer) {
    const std::int32_t stated = Detector<Det>::sensorCount(static_cast<LayerID>(layer));
    if (stated != counts[layer]) {
      std::cout << std::format("\ncompiled {} layer {}: {} chips, the geometry has {}", Det::name, layer, stated, counts[layer]);
      status = 1;
    }
  }
  std::cout << std::format("\ncompiled {} table {}\n", Det::name, status == 0 ? "has every chip" : "is stale: paste the table above");
  if (status != 0) {
    return status;
  }
  if constexpr (std::same_as<Det, detectors::TRKFT3> || std::same_as<Det, detectors::ITS3>) {
    const double worst = std::same_as<Det, detectors::TRKFT3> ? checkTRKPixels(sensors) : checkITS3Pixels(sensors);
    std::cout << std::format("\npixel centres, ours against O2's segmentation and L2G: at most {:.3e} um apart\n", worst * 1e4);
    // O2's segmentation works in float: a few nm at these radii.
    status = worst < 1e-5 ? 0 : 1;
  }
  return status;
}

std::int32_t run(std::int32_t argc, char** argv)
{
  std::string file;
  std::string detector;
  bpo::options_description description("Measure the ITS, ITS3, MFT or ALICE 3 TRK layer table from an o2sim geometry");
  description.add_options()                                                                                //
    ("help,h", "this message")                                                                             //
    ("geometry,g", bpo::value(&file)->default_value("o2sim_geometry-aligned.root"), "o2sim geometry file") //
    ("detector,d", bpo::value(&detector)->default_value("ITS"), "ITS, ITS3, MFT or TRKFT3");
  bpo::variables_map vm;
  if (const auto exit = parseCommandLine(argc, argv, description, vm)) {
    return *exit;
  }
  o2::base::GeometryManager::loadGeometry(file);
  return forLayout<detectors::ITS, detectors::ITS3, detectors::MFT, detectors::TRKFT3>(detector, [&]<DetectorLayout Det> { return runFor<Det>(file); });
}

} // namespace

} // namespace o2::gtrk::tools

int main(int argc, char** argv)
{
  return o2::gtrk::runTool(argc, argv, o2::gtrk::tools::run);
}

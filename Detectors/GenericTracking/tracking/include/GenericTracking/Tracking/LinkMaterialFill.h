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

/// \file LinkMaterialFill.h
/// \brief The seeding's material tables (LinkMaterial.h) filled from the
/// material LUT and the placed layers, on the host once per run and beam
/// line.

#ifndef GTRK_TRACKING_LINKMATERIALFILL_H_
#define GTRK_TRACKING_LINKMATERIALFILL_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/LinkMaterial.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/SearchWindow.h"

#include "DetectorsBase/MatLayerCylSet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk
{

namespace detail
{

/// A layer's band's faces in \a bands: a barrel layer's least and largest
/// radius, a disc's faces toward and away from the vertex (signed z).
template <DetectorLayout Det>
[[nodiscard]] inline double innerFace(std::span<const LayerBand> bands, LayerID layer)
{
  return Detector<Det>::isBarrelLayer(layer) || PlacedEnvelopes<Det>::get(layer).position > 0. ? bands[layer].low : bands[layer].high;
}
template <DetectorLayout Det>
[[nodiscard]] inline double outerFace(std::span<const LayerBand> bands, LayerID layer)
{
  return Detector<Det>::isBarrelLayer(layer) || PlacedEnvelopes<Det>::get(layer).position > 0. ? bands[layer].high : bands[layer].low;
}

/// The envelopes' bands: each layer's sensors' extent along its depth.
template <DetectorLayout Det>
[[nodiscard]] inline LayerBand envelopeBand(LayerID layer)
{
  const auto& e = PlacedEnvelopes<Det>::get(layer);
  return Detector<Det>::isBarrelLayer(layer) ? LayerBand{.low = e.rMin, .high = e.rMax} : LayerBand{.low = e.zMin, .high = e.zMax};
}
template <DetectorLayout Det>
[[nodiscard]] inline std::array<LayerBand, Detector<Det>::nLayers> envelopeBands()
{
  std::array<LayerBand, Detector<Det>::nLayers> bands{};
  for (std::uint32_t layer = 0; layer < bands.size(); ++layer) {
    bands[layer] = envelopeBand<Det>(static_cast<LayerID>(layer));
  }
  return bands;
}

/// Layer \a layer's material band as \a lut holds it: on a barrel layer the
/// run of the LUT's shells, each starting where the one before ends, that
/// holds its sensors' middle radius -- the LUT's builder makes a layer's band
/// (LayerBand) such a run of its own, apart from the next shell by a hole --;
/// on a disc its sensors' envelope (the LUT's shells are radial). Throws
/// std::runtime_error where a run holds another barrel layer's sensors over a
/// common z: a LUT not built so (o2-gtrk-build-matlut); and where the LUT
/// does not reach the layer's sensors, in r or in z: a LUT of another layout
/// or geometry.
template <DetectorLayout Det>
[[nodiscard]] inline LayerBand lutBand(const o2::base::MatLayerCylSet& lut, LayerID layer)
{
  const auto& e = PlacedEnvelopes<Det>::get(layer);
  const bool barrel = Detector<Det>::isBarrelLayer(layer);
  const std::int32_t shells = lut.getNLayers();
  std::int32_t at = -1;
  for (std::int32_t i = 0; barrel && i < shells; ++i) {
    if (e.position >= static_cast<double>(lut.getLayer(i).getRMin()) && e.position < static_cast<double>(lut.getLayer(i).getRMax())) {
      at = i;
    }
  }
  // The reach along z of the shell that holds the sensors, as the shells need
  // not be of one length; at the LUT's precision, its edges are floats.
  const float rMax = lut.getRMax();
  const float zMax = at < 0 ? lut.getZMax() : lut.getLayer(at).getZMax();
  if (static_cast<float>(e.rMax) > rMax || static_cast<float>(std::max(std::abs(e.zMin), std::abs(e.zMax))) > zMax) {
    throw std::runtime_error(std::string{Det::name} + ": the material LUT (r < " + std::to_string(rMax) + " cm, |z| < " + std::to_string(zMax) + " cm) does not reach layer " + std::to_string(layer) + "'s sensors (r " + std::to_string(e.rMin) + " .. " + std::to_string(e.rMax) + " cm, z " + std::to_string(e.zMin) + " .. " + std::to_string(e.zMax) + " cm): build it for this layout and geometry (o2-gtrk-build-matlut)");
  }
  if (!barrel) {
    return envelopeBand<Det>(layer);
  }
  if (at < 0) {
    throw std::runtime_error(std::string{Det::name} + ": no shell of the material LUT holds layer " + std::to_string(layer) + "'s sensors (r " + std::to_string(e.position) + " cm)");
  }
  std::int32_t first = at;
  while (first > 0 && exactlyEqual(lut.getLayer(first - 1).getRMax(), lut.getLayer(first).getRMin())) {
    --first;
  }
  std::int32_t last = at;
  while (last + 1 < shells && exactlyEqual(lut.getLayer(last).getRMax(), lut.getLayer(last + 1).getRMin())) {
    ++last;
  }
  const LayerBand band{.low = std::min<double>(e.rMin, lut.getLayer(first).getRMin()), .high = std::max<double>(e.rMax, lut.getLayer(last).getRMax())};
  for (std::int32_t other = 0; other < Detector<Det>::nBarrelLayers; ++other) {
    const auto& o = PlacedEnvelopes<Det>::get(static_cast<LayerID>(other));
    if (std::cmp_not_equal(other, layer) && o.position > band.low && o.position < band.high && o.zMin < e.zMax && e.zMin < o.zMax) {
      throw std::runtime_error(std::string{Det::name} + ": the material LUT's shells around layer " + std::to_string(layer) + " (r " + std::to_string(band.low) + " .. " + std::to_string(band.high) + " cm) hold layer " + std::to_string(other) + " too: not a LUT of o2-gtrk-build-matlut, whose bands are runs of their own");
    }
  }
  return band;
}

/// Every layer's material band in \a lut (`lutBand`); the envelopes' for a
/// material without shells (a test's medium).
template <DetectorLayout Det, typename Lut>
[[nodiscard]] inline std::array<LayerBand, Detector<Det>::nLayers> lutBands([[maybe_unused]] const Lut& lut)
{
  if constexpr (std::is_same_v<Lut, o2::base::MatLayerCylSet>) {
    std::array<LayerBand, Detector<Det>::nLayers> bands{};
    for (std::uint32_t layer = 0; layer < bands.size(); ++layer) {
      bands[layer] = lutBand<Det>(lut, static_cast<LayerID>(layer));
    }
    return bands;
  } else {
    return envelopeBands<Det>();
  }
}

/// Where origin + l u crosses a face of \a layer at \a face (a radius or a
/// signed z): the farther crossing of a cylinder; NaN for none.
template <DetectorLayout Det>
[[nodiscard]] inline double faceCrossing(LayerID layer, double face, const Vec3D& origin, const Vec3D& u)
{
  if (Detector<Det>::isBarrelLayer(layer)) {
    const double a = (u[0] * u[0]) + (u[1] * u[1]);
    const double b = 2. * ((origin[0] * u[0]) + (origin[1] * u[1]));
    const double c = (origin[0] * origin[0]) + (origin[1] * origin[1]) - (face * face);
    const double discriminant = (b * b) - (4. * a * c);
    if (!(a > 0.) || discriminant < 0.) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return (-b + std::sqrt(discriminant)) / (2. * a);
  }
  return !exactlyEqual(u[2], 0.) ? (face - origin[2]) / u[2] : std::numeric_limits<double>::quiet_NaN();
}

/// A layer's point at its nominal position, azimuth \a phi, second coordinate \a second.
template <DetectorLayout Det>
[[nodiscard]] inline Vec3D nominalPoint(LayerID layer, double second, double phi)
{
  const double position = PlacedEnvelopes<Det>::get(layer).position;
  if (Detector<Det>::isBarrelLayer(layer)) {
    return {position * std::cos(phi), position * std::sin(phi), second};
  }
  return {second * std::cos(phi), second * std::sin(phi), position};
}

/// The LUT's x/X0 along origin + l u for l in [l0, l1] in \a pieces, with
/// its x-weighted sums of the fraction l / \a length and its square.
struct RaySums {
  double x = 0.;
  double xf = 0.;
  double xf2 = 0.;
  double xRho = 0.;
  std::array<double, kGapProfile> byFraction{}; ///< x by fraction of \a length, in kGapProfile equal parts
  /// These times \a factor.
  [[nodiscard]] RaySums scaled(double factor) const
  {
    RaySums out = *this;
    out.x *= factor;
    out.xf *= factor;
    out.xf2 *= factor;
    out.xRho *= factor;
    for (auto& part : out.byFraction) {
      part *= factor;
    }
    return out;
  }
  /// These and \a other's.
  void add(const RaySums& other)
  {
    x += other.x;
    xf += other.xf;
    xf2 += other.xf2;
    xRho += other.xRho;
    for (std::int32_t k = 0; k < kGapProfile; ++k) {
      byFraction[static_cast<std::uint32_t>(k)] += other.byFraction[static_cast<std::uint32_t>(k)];
    }
  }
};

template <typename Lut>
[[nodiscard]] inline RaySums raySums(const Lut& lut, const Vec3D& origin, const Vec3D& u, double l0, double l1, double length, std::int32_t pieces)
{
  RaySums sums;
  if (!std::isfinite(l0) || !std::isfinite(l1) || !(l1 > l0)) {
    return sums;
  }
  for (std::int32_t i = 0; i < pieces; ++i) {
    const double a = l0 + ((l1 - l0) * i / pieces);
    const double b = l0 + ((l1 - l0) * (i + 1) / pieces);
    const auto budget = lut.getMatBudget(static_cast<float>(origin[0] + (a * u[0])), static_cast<float>(origin[1] + (a * u[1])), static_cast<float>(origin[2] + (a * u[2])), static_cast<float>(origin[0] + (b * u[0])), static_cast<float>(origin[1] + (b * u[1])), static_cast<float>(origin[2] + (b * u[2])));
    const auto x = static_cast<double>(budget.meanX2X0);
    const double f = 0.5 * (a + b) / length;
    sums.xRho += static_cast<double>(budget.meanRho) * static_cast<double>(budget.length);
    sums.x += x;
    sums.xf += x * f;
    sums.xf2 += x * f * f;
    const auto part = std::clamp(static_cast<std::int32_t>(f * kGapProfile), 0, kGapProfile - 1);
    sums.byFraction[static_cast<std::uint32_t>(part)] += x;
  }
  return sums;
}

/// The path factor (`LinkMaterial::pathOf`) of a gap's rays between layer
/// \a from at second coordinate \a fromSecond and layer \a to at
/// \a toSecond, at one azimuth.
template <DetectorLayout Det>
[[nodiscard]] inline float rayPath(LayerID from, LayerID to, double fromSecond, double toSecond)
{
  const Vec3D a = nominalPoint<Det>(from, fromSecond, 0.);
  const Vec3D b = nominalPoint<Det>(to, toSecond, 0.);
  const Scalar fa[3] = {static_cast<Scalar>(a[0]), static_cast<Scalar>(a[1]), static_cast<Scalar>(a[2])};
  const Scalar fb[3] = {static_cast<Scalar>(b[0]), static_cast<Scalar>(b[1]), static_cast<Scalar>(b[2])};
  return LinkMaterial<Det>::pathOf(from, to, fa, fb);
}

[[nodiscard]] inline Vec3D unitFrom(const Vec3D& from, const Vec3D& to, double& length)
{
  const Vec3D d{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
  length = std::sqrt((d[0] * d[0]) + (d[1] * d[1]) + (d[2] * d[2]));
  return {d[0] / length, d[1] / length, d[2] / length};
}

/// The gap of the rays' sums \a total over \a rays rays (those through no
/// material included).
[[nodiscard]] inline MaterialGap gapOf(const RaySums& total, std::int32_t rays)
{
  if (!(total.x > 0.) || rays == 0) {
    return {};
  }
  const double x = total.x / rays;
  double firstHalf = 0.;
  for (std::int32_t k = 0; k < kGapProfile / 2; ++k) {
    firstHalf += total.byFraction[static_cast<std::uint32_t>(k)];
  }
  return {.x = static_cast<float>(x), .m1 = static_cast<float>(total.xf / total.x), .m2 = static_cast<float>(total.xf2 / total.x), .half = static_cast<float>(firstHalf / total.x), .xRho = static_cast<float>(total.xRho / rays)};
}

/// The profile of the rays' sums \a total along their fraction.
[[nodiscard]] inline GapProfile profileOf(const RaySums& total)
{
  GapProfile profile;
  double cumulative = 0.;
  for (std::int32_t k = 0; k < kGapProfile; ++k) {
    cumulative += total.byFraction[static_cast<std::uint32_t>(k)];
    profile.share[k + 1] = static_cast<std::uint8_t>(total.x > 0. ? std::lround(255. * cumulative / total.x) : 0);
  }
  return profile;
}

} // namespace detail

/// \a table from \a lut and the placed layers (PlacedEnvelopes), the
/// vertices' z over \a vertexZ: every bin's material averaged over rays
/// spread across its azimuth, in parallel on \a arena.
///
/// A node's rays come from the nominal vertex through the layer's nominal
/// surface, across its band in `kNodeDepths` equal pieces, scaled to normal
/// incidence. A gap's rays run between the two layers' nominal surfaces at
/// one azimuth, from where they leave the source's band to where they enter
/// the target's, and the gap keeps their path factor (`LinkMaterial::pathOf`);
/// a source and target whose bands overlap on the ray leave an empty gap. A
/// vertex gap's run from the vertex to the layer's band.
/// \a lut is O2's material LUT, or anything with its `getMatBudget`.
template <DetectorLayout Det, typename Lut>
inline void fillLinkMaterial(LinkMaterial<Det>& table, const Lut& lut, Interval vertexZ, detail::TaskArena& arena)
{
  using Table = LinkMaterial<Det>;
  constexpr std::int32_t kL = Table::kLayers;
  constexpr std::int32_t kRays = 4;    // per azimuth bin
  constexpr std::int32_t kPieces = 32; // per gap ray
  table.linkOf = Table::noLinks();
  const auto bands = detail::lutBands<Det>(lut);
  for (std::uint32_t link = 0; link < static_cast<std::uint32_t>(Table::kLinks); ++link) {
    const auto& l = Det::layerLinks[link];
    table.linkOf[(std::uint32_t{l.from} * kL) + l.to] = static_cast<std::int16_t>(link);
    table.linkFrom[link] = l.from;
    table.linkTo[link] = l.to;
    // the source layer's whole second coordinate: a displaced vertex puts a
    // link's sources beyond its traced interval
    table.linkSource[link] = {.low = static_cast<float>(secondMin<Det>(l.from)), .perUnit = static_cast<float>(Table::kSourceSecond / (secondMax<Det>(l.from) - secondMin<Det>(l.from)))};
  }
  for (std::uint32_t layer = 0; std::cmp_less(layer, kL); ++layer) {
    const auto id = static_cast<LayerID>(layer);
    table.layerSecond[layer] = {.low = static_cast<float>(secondMin<Det>(id)), .perUnit = static_cast<float>(Table::kSecond / (secondMax<Det>(id) - secondMin<Det>(id)))};
    const double inner = std::abs(detail::innerFace<Det>(bands, id));
    const double outer = std::abs(detail::outerFace<Det>(bands, id));
    table.layerDepth[layer] = {.low = static_cast<float>(inner), .perUnit = static_cast<float>(1. / (outer - inner))};
    table.layerSide[layer] = Detector<Det>::isBarrelLayer(id) ? std::int8_t{0} : (PlacedEnvelopes<Det>::get(id).position > 0. ? std::int8_t{1} : std::int8_t{-1});
  }
  const double zLow = vertexZ.low;
  const double zHigh = vertexZ.high > vertexZ.low ? vertexZ.high : vertexZ.low + 1.;
  table.vertexZ = {.low = static_cast<float>(zLow), .perUnit = static_cast<float>(Table::kVertexZ / (zHigh - zLow))};

  const auto centre = [](const MaterialAxis& axis, std::int32_t bin) { return static_cast<double>(axis.low) + ((bin + 0.5) / static_cast<double>(axis.perUnit)); };
  const auto phiOfRay = [](std::int32_t bin, std::int32_t bins, std::int32_t ray) { return kTwoPi<double> * (bin + ((ray + 0.5) / kRays)) / bins; };

  // Jobs: a layer's nodes and vertex gaps, a link's gaps.
  const auto jobs = static_cast<std::uint32_t>(kL + Table::kLinks);
  detail::parallelFor(arena, 0U, jobs, 1U, [&](std::uint32_t first, std::uint32_t last) {
    for (auto job = first; job < last; ++job) {
      if (std::cmp_less(job, kL)) {
        const auto id = static_cast<LayerID>(job);
        const bool barrel = Detector<Det>::isBarrelLayer(id);
        for (std::int32_t phi = 0; phi < Table::kNodePhi; ++phi) {
          for (std::int32_t s = 0; s < Table::kSecond; ++s) {
            const double second = centre(table.layerSecond[job], s);
            std::array<double, kNodeDepths> depths{};
            double xRho = 0.;
            for (std::int32_t ray = 0; ray < kRays; ++ray) {
              const double angle = phiOfRay(phi, Table::kNodePhi, ray);
              const Vec3D origin{0., 0., 0.};
              double length = 0.;
              const Vec3D u = detail::unitFrom(origin, detail::nominalPoint<Det>(id, second, angle), length);
              const double l0 = detail::faceCrossing<Det>(id, detail::innerFace<Det>(bands, id), origin, u);
              const double l1 = detail::faceCrossing<Det>(id, detail::outerFace<Det>(bands, id), origin, u);
              // To normal incidence: the ray's path factor through the band.
              const double incidence = barrel ? std::hypot(u[0], u[1]) : std::abs(u[2]);
              for (std::int32_t k = 0; k < kNodeDepths; ++k) {
                const auto piece = detail::raySums(lut, origin, u, l0 + ((l1 - l0) * k / kNodeDepths), l0 + ((l1 - l0) * (k + 1) / kNodeDepths), 1., 1);
                depths[static_cast<std::uint32_t>(k)] += piece.x * incidence;
                xRho += piece.xRho * incidence;
              }
            }
            MaterialNode node;
            double total = 0.;
            for (const double x : depths) {
              total += x;
            }
            node.x = static_cast<float>(total / kRays);
            node.xRho = static_cast<float>(xRho / kRays);
            double cumulative = 0.;
            node.depth[0] = 0U;
            for (std::int32_t k = 0; k < kNodeDepths; ++k) {
              cumulative += depths[static_cast<std::uint32_t>(k)];
              node.depth[k + 1] = static_cast<std::uint8_t>(total > 0. ? std::lround(255. * cumulative / total) : 255);
            }
            table.nodes[Table::nodeIndex(job, static_cast<std::uint32_t>(phi), static_cast<std::uint32_t>(s))] = node;
          }
        }
        for (std::int32_t phi = 0; phi < Table::kGapPhi; ++phi) {
          for (std::int32_t v = 0; v < Table::kVertexZ; ++v) {
            const double z = centre(table.vertexZ, v);
            for (std::int32_t s = 0; s < Table::kSecond; ++s) {
              const double second = centre(table.layerSecond[job], s);
              detail::RaySums total;
              for (std::int32_t ray = 0; ray < kRays; ++ray) {
                const Vec3D origin{0., 0., z};
                double length = 0.;
                const Vec3D u = detail::unitFrom(origin, detail::nominalPoint<Det>(id, second, phiOfRay(phi, Table::kGapPhi, ray)), length);
                // at normal incidence: the ray's x times its depth over its length
                const double cosine = Detector<Det>::isBarrelLayer(id) ? std::hypot(u[0], u[1]) : std::abs(u[2]);
                total.add(detail::raySums(lut, origin, u, 0., detail::faceCrossing<Det>(id, detail::innerFace<Det>(bands, id), origin, u), length, kPieces).scaled(cosine));
              }
              const auto index = Table::vertexGapIndex(job, static_cast<std::uint32_t>(phi), static_cast<std::uint32_t>(v), static_cast<std::uint32_t>(s));
              table.vertexGaps[index] = detail::gapOf(total, kRays);
              table.vertexProfiles[index] = detail::profileOf(total);
            }
          }
        }
        continue;
      }
      const std::uint32_t link = job - static_cast<std::uint32_t>(kL);
      const auto& l = Det::layerLinks[link];
      for (std::int32_t phi = 0; phi < Table::kGapPhi; ++phi) {
        for (std::int32_t s = 0; s < Table::kSourceSecond; ++s) {
          const double sourceSecond = centre(table.linkSource[link], s);
          float rowMax = 0.F;
          float gapX = 0.F;
          for (std::int32_t t = 0; t < Table::kSecond; ++t) {
            const double targetSecond = centre(table.layerSecond[l.to], t);
            detail::RaySums total;
            for (std::int32_t ray = 0; ray < kRays; ++ray) {
              const double angle = phiOfRay(phi, Table::kGapPhi, ray);
              const Vec3D source = detail::nominalPoint<Det>(l.from, sourceSecond, angle);
              double length = 0.;
              const Vec3D u = detail::unitFrom(source, detail::nominalPoint<Det>(l.to, targetSecond, angle), length);
              const double l0 = detail::faceCrossing<Det>(l.from, detail::outerFace<Det>(bands, l.from), source, u);
              const double l1 = detail::faceCrossing<Det>(l.to, detail::innerFace<Det>(bands, l.to), source, u);
              total.add(detail::raySums(lut, source, u, l0, l1, length, kPieces));
            }
            auto gap = detail::gapOf(total, kRays);
            // the rays differ in azimuth alone: one path factor
            gap.path = detail::rayPath<Det>(l.from, l.to, sourceSecond, targetSecond);
            table.gaps[Table::gapCellIndex(link, static_cast<std::uint32_t>(phi), static_cast<std::uint32_t>(s), static_cast<std::uint32_t>(t))] = gap;
            // the bounds: the cell's gap along its steepest chord
            const auto steepest = Table::atPath(gap, table.largestPath(link, static_cast<std::uint32_t>(s), static_cast<std::uint32_t>(t)));
            if (!std::isfinite(steepest.x)) {
              throw std::runtime_error(std::string{Det::name} + ": link " + std::to_string(link) + "'s layers' envelopes leave no depth between them");
            }
            gapX = std::max(gapX, steepest.x);
            rowMax = std::max(rowMax, steepest.x * (1.F - (2.F * steepest.m1) + steepest.m2));
          }
          table.gapRowMax[Table::gapRowIndex(link, static_cast<std::uint32_t>(phi), static_cast<std::uint32_t>(s))] = rowMax;
          table.gapMax[link] = std::max(table.gapMax[link], gapX);
        }
      }
    }
  });
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_LINKMATERIALFILL_H_

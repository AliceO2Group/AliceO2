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

/// \file buildMatLUT.cxx
/// \brief Build the tracking material LUT from an o2sim geometry for the ITS,
///        the MFT or the ALICE 3 barrel tracker; for the ITS also the part of
///        it that its track adaptor reads.

#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Base/ProgramOptions.h"
#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/ITS3.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Detectors/TRKFT3TOF.h"
#include "GenericTracking/Alice/Placement.h"
#include "GenericTracking/Tracking/LinkMaterialFill.h"
#include "GenericTracking/Workflow/GeometryProvider.h"
#include "GenericTracking/Workflow/MaterialLUT.h"
#include "GenericTracking/Tools/Material.h"

#include "DetectorsBase/GeometryManager.h"
#include "DetectorsBase/MatLayerCylSet.h"

#include <TGeoNavigator.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace bpo = boost::program_options;

namespace
{

struct LUTLayer {
  float rMin;
  float rMax;
  float zMax;
  float dz;
  float drPhi;
};

/// The MFT's region, which O2's MatLUT leaves out: its layers below r = 5 cm
/// end at |z| = 20 cm, the beam pipe's at 50 cm,
/// and the MFT's faces lie at z -45 to -78 cm, r 2.3 to 17.3 cm. An O2 layer
/// spans z symmetrically, so these also cover the ITS and whatever a track
/// crosses from the vertex. The pipe's wall gets its own band; from 2.2 cm
/// out, bands of 1 cm with 0.25 cm along z keep each disc's material between
/// its two faces (1.42 cm apart) and out of the gaps between discs, and
/// 0.5 cm in r-phi resolves the half-discs' ladders, which cover each face
/// only in part.
inline constexpr float kMftZMax = 82.F;
inline constexpr auto kMftLayers = [] {
  std::array<LUTLayer, 20> layers{};
  layers[0] = {.rMin = 0.F, .rMax = 1.8F, .zMax = kMftZMax, .dz = 2.F, .drPhi = 2.F};
  layers[1] = {.rMin = 1.8F, .rMax = 1.95F, .zMax = kMftZMax, .dz = 0.5F, .drPhi = 0.5F};
  layers[2] = {.rMin = 1.95F, .rMax = 2.2F, .zMax = kMftZMax, .dz = 0.5F, .drPhi = 1.F};
  for (std::size_t i = 0; i < 16; ++i) {
    const float r = i == 0 ? 2.2F : 2.F + static_cast<float>(i);
    layers[3 + i] = {.rMin = r, .rMax = 3.F + static_cast<float>(i), .zMax = kMftZMax, .dz = 0.25F, .drPhi = 0.5F};
  }
  layers[19] = {.rMin = 18.F, .rMax = 20.F, .zMax = kMftZMax, .dz = 0.5F, .drPhi = 1.F};
  return layers;
}();

/// The ALICE 3 barrel tracker's region.
///
/// Its radial bands are the layout's own: one run over each layer's material
/// band (tools::materialBands: its staves with their supports and services,
/// about its silicon envelope and the metal stack on one face of its sensors,
/// `tools::withStacks`), a hole of kBandHole apart from the shells about it,
/// and one over each gap between layers, as measured from the loaded
/// geometry. A LUT layer holds its material evenly across its radial span, so
/// only bands that end where the layers' material ends keep it apart from the
/// gap's, and the link material reads each layer's run back as its band
/// (LinkMaterialFill.h, `lutBands`): a stave's support outside its band would
/// be a gap's, which the link material resolves in azimuth far coarser than a
/// layer's band. A band over the silicon alone would spread a VD layer's
/// stack, most of its x/X0, across the gap to the next layer.
/// A band over a layer of flat staves is as deep as their hull (0.5-1.4 cm: a
/// flat stave's edges lie further out than its middle), so it is cut into
/// equal parts no thinner than a chip (its silicon and stack,
/// \a chipThickness): at one azimuth a stave is a chip's thickness deep (and
/// the parts' cells narrow enough in r-phi that a tilted stave stays within
/// two parts), and a track at a small angle to it (|eta| 2.6, 8 deg) turns a
/// radial spread into ten times that along z. Along z, 1 cm, to |z| = 225 cm,
/// which holds the barrel (OT to 128.4 cm) and FT3's discs (to 220.6 cm): a
/// disc lies across the radial bands its radii span, its silicon and supports
/// in the 1 cm cells of its z. In r-phi, 0.05 cm for the VD's layers and the
/// gaps between them, 0.2 cm in the gap from the VD to the ML, 0.3 cm for a
/// stave layer, which resolves the staves' overlaps, and 0.5 cm in the other
/// gaps; but every band the petals' radial side walls cross (\a walls,
/// measured from the geometry) has cells half as wide as a wall is thick. A
/// wider cell spreads the wall over every track through it, and the tracks
/// through the petal gaps read a multiple of the geometry's x/X0. A wall lies
/// across two or three cells whatever their phase (bins start at phi 0); at
/// half its thickness the spread beyond its faces is at most half of it.
///
/// A gap is first cut at the faces of the cylinders around the beam line in it
/// (\a faces, measured from the geometry: the iris, the cold plates, the VD's
/// outer wall, the beam pipe, the service and support shells), so that each
/// keeps its material at its own radius: a band from the beam line would put
/// half of the iris wall at the vertex end of the step to VD L0, a band across
/// the middle of the step from L2 to the ML half of the VD's outer wall at L2.
/// Each part is then cut into equal bands of at most 1 cm in r. Beyond the
/// barrel's length the gaps hold FT3's supports, thin cylinders along z at
/// r 39.4, 71, 74.5 and 78-80 cm; a band as wide as its gap would spread each
/// over the gap in r, onto forward tracks that never reach it. A track
/// crossing the whole gap, as a barrel track does, reads the same either way.
inline constexpr float kTrkGapDr = 1.F; ///< the widest band in a gap
inline constexpr float kTrkDz = 1.F;    ///< a cell's length in z
/// The space between a layer's band and the shells about it: a band is a run
/// of shells each starting where the one before ends (LinkMaterialFill.h,
/// `lutBands`), a hole of the envelopes' resolution apart from the rest.
inline constexpr auto kBandHole = static_cast<float>(o2::gtrk::kEnvelopeResolution);

/// The bands of the barrel's layers: each layer's material band \a bands
/// (tools::materialBands) about its silicon \a envelopes with their stacks;
/// the discs' follow none.
std::vector<LUTLayer> trkLayers(std::span<const o2::gtrk::LayerEnvelope> envelopes, std::span<const o2::gtrk::LayerBand> bands, const o2::gtrk::tools::SideWalls& walls, std::span<const double> faces, std::span<const double> chipThickness, float rMaxCM, float zMaxCM)
{
  std::vector<LUTLayer> layers;
  const auto cell = [&](float inner, float outer, float drPhi) {
    const auto low = static_cast<double>(inner);
    const auto high = static_cast<double>(outer);
    const bool crossed = walls.thickness > 0. && low < walls.rMax && high > walls.rMin;
    return crossed ? std::min(drPhi, static_cast<float>(0.5 * walls.thickness)) : drPhi;
  };
  const auto addPart = [&](float inner, float outer, float drPhi) {
    if (!(outer > inner)) {
      return;
    }
    const auto count = static_cast<std::int32_t>(std::ceil((outer - inner) / kTrkGapDr));
    for (std::int32_t band = 0; band < count; ++band) {
      const float low = band == 0 ? inner : inner + ((outer - inner) * static_cast<float>(band) / static_cast<float>(count));
      const float high = band + 1 == count ? outer : inner + ((outer - inner) * static_cast<float>(band + 1) / static_cast<float>(count));
      layers.push_back({.rMin = low, .rMax = high, .zMax = zMaxCM, .dz = kTrkDz, .drPhi = cell(low, high, drPhi)});
    }
  };
  // a face closer than this to a band's edge makes no band of its own
  constexpr float kFaceResolution = 1e-4F;
  const auto addGap = [&](float inner, float outer, float drPhi) {
    float low = inner;
    for (const double face : faces) {
      const auto f = static_cast<float>(face);
      if (f > low + kFaceResolution && f < outer - kFaceResolution) {
        addPart(low, f, drPhi);
        low = f;
      }
    }
    addPart(low, outer, drPhi);
  };
  // the VD's layers, the layout's first barrel layers
  constexpr std::size_t kVDLayers = o2::gtrk::detectors::trkft3::kVDRadius.size();
  float previous = 0.F;
  for (std::uint32_t layer = 0; layer < envelopes.size(); ++layer) {
    const bool vd = layer < kVDLayers;
    const auto rMin = static_cast<float>(envelopes[layer].rMin);
    const auto rMax = static_cast<float>(envelopes[layer].rMax);
    float gapPhi = 0.5F; // the gaps between the ML's and the OT's layers
    if (vd) {
      gapPhi = 0.05F; // to and between the VD's layers
    } else if (layer == kVDLayers) {
      gapPhi = 0.2F; // from the VD to the ML
    }
    // The layer's band, a run of shells of its own (kBandHole about it): its
    // silicon in parts, its other material beyond in parts as a gap's.
    const auto bandLow = std::max(previous, std::min(rMin, static_cast<float>(bands[layer].low)));
    const auto bandHigh = std::max(rMax, static_cast<float>(bands[layer].high));
    if (bandLow - kBandHole > previous) {
      addGap(previous, bandLow - kBandHole, gapPhi);
    }
    // A flat stave meets the radial direction at up to alpha (cos alpha =
    // rMin / rMax), so over a cell of width w its radius changes by
    // w tan(alpha): cells no wider than half a chip's thickness over
    // tan(alpha), as the side walls' cells are half a wall. The band in equal
    // parts as deep as that change: a part holds a stave's material at the
    // depth it has in the cell, so the sensor's place splits the band as the
    // stave does -- a deeper part spreads the material behind a sensor
    // (a stave's services, the TOF's module) in front of it.
    const auto thickness = static_cast<float>(chipThickness[layer]);
    float drPhi = vd ? 0.05F : 0.3F;
    const float tanAlpha = std::sqrt((rMax * rMax) - (rMin * rMin)) / rMin;
    std::int32_t parts = 1;
    if (tanAlpha > 0.F && std::floor((rMax - rMin) / thickness) > 1.F) {
      drPhi = std::min(drPhi, 0.5F * thickness / tanAlpha);
      parts = std::max(1, static_cast<std::int32_t>(std::floor((rMax - rMin) / (drPhi * tanAlpha))));
    }
    addPart(bandLow, rMin, drPhi);
    for (std::int32_t part = 0; part < parts; ++part) {
      const float low = part == 0 ? rMin : rMin + ((rMax - rMin) * static_cast<float>(part) / static_cast<float>(parts));
      const float high = part + 1 == parts ? rMax : rMin + ((rMax - rMin) * static_cast<float>(part + 1) / static_cast<float>(parts));
      layers.push_back({.rMin = low, .rMax = high, .zMax = zMaxCM, .dz = kTrkDz, .drPhi = cell(low, high, drPhi)});
    }
    addPart(rMax, bandHigh, drPhi);
    previous = bandHigh + kBandHole;
  }
  addGap(previous, rMaxCM, 0.5F);
  return layers;
}

/// One cell's material from the loaded geometry: \a trials x \a trials lines
/// across it, \a trials azimuths times \a trials offsets along z. Each line
/// runs along the cell's r-z diagonal, from (rMin, zLow + s) to
/// (rMax, zHigh + s), and wraps at the cell's upper z face back to its lower
/// one, so it stays inside the cell. A plane at one z and a cylinder at one r
/// inside the cell are each crossed exactly once by every line, at the share
/// of its length their thickness takes of the cell's dz or dr: the cell gets
/// their volume average whatever the plane's z. O2's fill
/// (MatLayerCyl::populateFromTGeo) samples along nearly radial lines at
/// \a trials fixed z, which a thin plane such as a disc either lies along or
/// misses. The offsets s are the
/// centres of \a trials equal parts of dz; the cell keeps O2's mean density
/// and mean 1/X0 along the lines.
void populateCell(o2::base::MatLayerCyl& layer, std::int32_t ip, std::int32_t iz, std::int32_t trials, TGeoNavigator* nav)
{
  const double rMin = layer.getRMin();
  const double rMax = layer.getRMax();
  const double dr = rMax - rMin;
  const double zLow = layer.getZBinMin(iz);
  const double dz = layer.getDZ();
  const double phiLow = layer.getPhiBinMin(ip);
  const double dPhi = layer.getDPhi();
  double rhoLength = 0.;
  double x2X0 = 0.;
  double length = 0.;
  const auto add = [&](double cs, double sn, double r0, double z0, double r1, double z1) {
    const auto bud = o2::base::GeometryManager::meanMaterialBudget(static_cast<float>(r0 * cs), static_cast<float>(r0 * sn), static_cast<float>(z0), static_cast<float>(r1 * cs), static_cast<float>(r1 * sn), static_cast<float>(z1), nav);
    const double segment = bud.length;
    if (segment > 0.) {
      rhoLength += segment * static_cast<double>(bud.meanRho);
      x2X0 += static_cast<double>(bud.meanX2X0); // the segment's x/X0
      length += segment;
    }
  };
  for (std::int32_t iPhi = 0; iPhi < trials; ++iPhi) {
    const double phi = phiLow + ((iPhi + 0.5) * dPhi / trials);
    const double cs = std::cos(phi);
    const double sn = std::sin(phi);
    for (std::int32_t iShift = 0; iShift < trials; ++iShift) {
      const double shift = (iShift + 0.5) / trials;
      // The line reaches the upper z face at this radius, and goes on from the lower one.
      const double rWrap = rMin + ((1. - shift) * dr);
      add(cs, sn, rMin, zLow + (shift * dz), rWrap, zLow + dz);
      add(cs, sn, rWrap, zLow, rMax, zLow + (shift * dz));
    }
  }
  if (length > 0.) {
    auto& cell = layer.getCellPhiBin(ip, iz);
    cell.meanRho = static_cast<float>(rhoLength / length);
    cell.meanX2X0 = static_cast<float>(x2X0 / length); // the mean 1/X0, as O2 stores it
  }
}

/// Every cell of \a lut by populateCell, on \a threads threads, each with its
/// own TGeo navigator (`tools::forEachOnNavigators`).
void populate(o2::base::MatLayerCylSet& lut, std::int32_t trials, std::int32_t threads)
{
  struct Cell {
    std::int32_t layer;
    std::int32_t ip;
    std::int32_t iz;
  };
  std::vector<Cell> cells;
  for (std::int32_t layer = 0; layer < lut.getNLayers(); ++layer) {
    const auto& cyl = lut.getLayer(layer);
    for (std::int32_t iz = 0; iz < cyl.getNZBins(); ++iz) {
      for (std::int32_t ip = 0; ip < cyl.getNPhiBins(); ++ip) {
        cells.push_back({.layer = layer, .ip = ip, .iz = iz});
      }
    }
  }
  o2::gtrk::tools::forEachOnNavigators(cells.size(), threads, [&](std::size_t i, TGeoNavigator* nav) { populateCell(lut.getLayer(cells[i].layer), cells[i].ip, cells[i].iz, trials, nav); });
  lut.finalizeStructures();
}

/// The LUT's extent: as far out and as long as any layer's material -- in r
/// the barrel's material bands (and their sensors) and the discs' sensors, in
/// |z| the barrel's sensors and the discs' material bands, whole cells (kTrkDz)
/// in z. Every link starts and ends on a layer, so nothing past them is read.
template <o2::gtrk::DetectorLayout Det>
std::pair<float, float> trkExtent(std::span<const o2::gtrk::LayerEnvelope> envelopes, std::span<const o2::gtrk::LayerBand> bands)
{
  double r = 0.;
  double z = 0.;
  for (std::int32_t layer = 0; layer < o2::gtrk::Detector<Det>::nLayers; ++layer) {
    const auto l = static_cast<std::uint32_t>(layer);
    const auto& e = envelopes[l];
    if (o2::gtrk::Detector<Det>::isBarrelLayer(static_cast<o2::gtrk::LayerID>(layer))) {
      r = std::max({r, e.rMax, bands[l].high});
      z = std::max({z, std::abs(e.zMin), std::abs(e.zMax)});
    } else {
      r = std::max(r, e.rMax);
      z = std::max({z, std::abs(bands[l].low), std::abs(bands[l].high), std::abs(e.zMin), std::abs(e.zMax)});
    }
  }
  return {static_cast<float>(r), std::ceil(static_cast<float>(z) / kTrkDz) * kTrkDz};
}

/// The TRK's bands from the loaded geometry, its stacks, side walls and
/// cylinder faces printed (the LUT's provenance in its log), out to the
/// layers' extent (`trkExtent`), which goes to \a rMaxCM and \a zMaxCM. With
/// TRKFT3TOF's layers the TOF's are bands of their own too: their chips with
/// the staves' services (`tofSolidThickness`), as a TRK layer's silicon with
/// its stack.
template <o2::gtrk::DetectorLayout Det>
std::vector<LUTLayer> trkBands(std::int32_t threads, float& rMaxCM, float& zMaxCM)
{
  // On the heap: the geometry holds every sensor of the layout.
  const auto geometry = o2::gtrk::workflow::makeGeometry<Det>();
  constexpr std::int32_t kBarrel = o2::gtrk::Detector<Det>::nBarrelLayers;
  const auto& specs = geometry->layerSpecs();
  const std::span<const o2::gtrk::Sensor> sensors{geometry->sensors()};
  // TRKFT3TOF's sensors are TRKFT3's, then the TOF's.
  const std::size_t trkSensors = [&] {
    if constexpr (std::same_as<Det, o2::gtrk::detectors::TRKFT3TOF>) {
      return static_cast<std::size_t>(Det::kFirstTOFSensor);
    } else {
      return sensors.size();
    }
  }();
  auto stack = o2::gtrk::tools::trkStackThickness(sensors.first(trkSensors), specs, kBarrel);
  if constexpr (std::same_as<Det, o2::gtrk::detectors::TRKFT3TOF>) {
    const auto tof = o2::gtrk::tools::tofSolidThickness(sensors.subspan(trkSensors), specs, kBarrel);
    for (std::uint32_t layer = 0; layer < stack.size(); ++layer) {
      if (o2::gtrk::Detector<Det>::isInactiveLayer(static_cast<o2::gtrk::LayerID>(layer))) {
        stack[layer] = tof[layer];
      }
    }
  }
  const auto chips = o2::gtrk::tools::withStacks(o2::gtrk::PlacedEnvelopes<Det>::all(), sensors, specs, stack);
  std::cout << "metal stacks on the silicon (the TOF's: chip and services), inner/outer face [um]:";
  for (const auto& t : stack) {
    std::cout << ' ' << t.inner * 1e4 << '/' << t.outer * 1e4;
  }
  std::cout << '\n';
  const auto walls = o2::gtrk::tools::trkSideWalls();
  std::cout << "VD side walls: " << walls.thickness * 1e4 << " um thick, r " << walls.rMin << " .. " << walls.rMax << " cm\n";
  const auto bands = o2::gtrk::tools::materialBands(sensors, specs, o2::gtrk::PlacedEnvelopes<Det>::all(), kBarrel);
  std::cout << "the layers' material bands:\n"
            << o2::gtrk::describeBands(bands, kBarrel);
  std::tie(rMaxCM, zMaxCM) = trkExtent<Det>(o2::gtrk::PlacedEnvelopes<Det>::all(), bands);
  std::cout << "the layers' extent: r < " << rMaxCM << " cm, |z| < " << zMaxCM << " cm\n";
  const auto faces = o2::gtrk::tools::beamLineCylinderFaces(rMaxCM, zMaxCM, 1., threads);
  std::cout << "cylinder faces around the beam line [cm]:";
  for (const double face : faces) {
    std::cout << ' ' << face;
  }
  std::cout << '\n';
  std::vector<double> chipThickness;
  for (std::int32_t layer = 0; layer < kBarrel; ++layer) {
    const auto l = static_cast<std::uint32_t>(layer);
    chipThickness.push_back((2. * specs[l].halfThickness) + stack[l].inner + stack[l].outer);
  }
  return trkLayers(std::span{chips}.first(static_cast<std::size_t>(kBarrel)), std::span{bands}.first(static_cast<std::size_t>(kBarrel)), walls, faces, chipThickness, rMaxCM, zMaxCM);
}

/// The ITS's region, from the loaded geometry: each layer's material band
/// (tools::materialBands: its staves with the outer barrel's space frames)
/// a run of shells of its own, a hole of kBandHole apart from the shells
/// about it, as for the TRK (`trkLayers`); the gaps in equal bands no wider
/// than kItsGapDr, as a band spreads what it holds over its radii, which an
/// inclined track turns into a spread along z. (The cylinders' faces, which
/// cut the TRK's gaps, are not measured: TGeo's navigation recurses without
/// end in one of the ITS's polycones.)
///
/// Over a layer's hull the material lies on both sides of the sensors: the
/// flex cable on a sensor's inner face (and an outer barrel stave's power bus
/// under it), the cold plate on its outer face. A hull is cut into equal parts
/// no thicker than kItsHullPart, about the layers of a module on one side of
/// its sensor, so that a segment ending on a sensor reads mostly the material
/// on its own side; and the band's cells in r-phi are narrow enough that a
/// stave, flat and so at an angle alpha to the radial direction (cos alpha =
/// rMin / rMax), changes its radius by at most half a part across one. The
/// band beyond the hull is cut as a gap, in the hull's cells. Along z, every
/// band to where a line from the beam line at z = 0 through the end of the
/// outermost layer, the longest, reaches at \a rMax: a step between two
/// sensors stays within the larger of their layers' |z|, and a prediction
/// onto the outermost layer's nominal radius from the end of one of its
/// sensors goes on along such a line.
inline constexpr float kItsHullPart = 0.025F; ///< a hull's parts at most [cm]
inline constexpr float kItsGapDr = 0.5F;      ///< a gap's bands at most [cm]
inline constexpr float kItsGapDrPhi = 0.5F;   ///< a gap's cells in r-phi [cm]
inline constexpr float kItsDz = 1.F;          ///< every band's cells along z [cm]

std::vector<LUTLayer> itsLayers(std::span<const o2::gtrk::LayerEnvelope> envelopes, std::span<const o2::gtrk::LayerBand> bands, float rMax)
{
  std::vector<LUTLayer> layers;
  const auto& outermost = envelopes[envelopes.size() - 1];
  const auto zMax = static_cast<float>(std::max(-outermost.zMin, outermost.zMax) * static_cast<double>(rMax) / outermost.rMin);
  // [inner, outer] in equal bands no wider than maxDr, their cells in r-phi drPhi
  const auto addEqual = [&](float inner, float outer, float maxDr, float drPhi) {
    if (!(outer > inner)) {
      return;
    }
    const auto count = std::max(1, static_cast<std::int32_t>(std::ceil((outer - inner) / maxDr)));
    for (std::int32_t band = 0; band < count; ++band) {
      const float low = band == 0 ? inner : inner + ((outer - inner) * static_cast<float>(band) / static_cast<float>(count));
      const float high = band + 1 == count ? outer : inner + ((outer - inner) * static_cast<float>(band + 1) / static_cast<float>(count));
      layers.push_back({.rMin = low, .rMax = high, .zMax = zMax, .dz = kItsDz, .drPhi = drPhi});
    }
  };
  const auto addGap = [&](float inner, float outer) { addEqual(inner, outer, kItsGapDr, kItsGapDrPhi); };
  float previous = 0.F;
  for (std::uint32_t layer = 0; layer < envelopes.size(); ++layer) {
    const auto rMin = static_cast<float>(envelopes[layer].rMin);
    const auto rMaxHull = static_cast<float>(envelopes[layer].rMax);
    // The layer's band, a run of shells of its own (kBandHole about it): the
    // hull in parts of kItsHullPart, the band's other material beyond in parts
    // as a gap's, in the hull's cells.
    const auto bandLow = std::max(previous, std::min(rMin, static_cast<float>(bands[layer].low)));
    const auto bandHigh = std::max(rMaxHull, static_cast<float>(bands[layer].high));
    if (bandLow - kBandHole > previous) {
      addGap(previous, bandLow - kBandHole);
    }
    const float tanAlpha = std::sqrt((rMaxHull * rMaxHull) - (rMin * rMin)) / rMin;
    const auto parts = std::max(1, static_cast<std::int32_t>(std::ceil((rMaxHull - rMin) / kItsHullPart)));
    const float drPhi = 0.5F * ((rMaxHull - rMin) / static_cast<float>(parts)) / tanAlpha;
    addEqual(bandLow, rMin, kItsGapDr, drPhi);
    addEqual(rMin, rMaxHull, kItsHullPart, drPhi);
    addEqual(rMaxHull, bandHigh, kItsGapDr, drPhi);
    previous = bandHigh + kBandHole;
  }
  addGap(previous, rMax);
  return layers;
}

/// The ITS's (or ITS3's, its region laid out alike) bands from the loaded
/// geometry, its envelopes and material bands printed (the LUT's provenance
/// in its log). They end beyond the last layer: its band's outer face and
/// half the gap below.
template <o2::gtrk::DetectorLayout Layout>
std::vector<LUTLayer> itsBands()
{
  const auto sensors = o2::gtrk::alice::placeChecked<Layout>();
  const o2::gtrk::Geometry<Layout> geometry(sensors);
  const auto envelopes = o2::gtrk::PlacedEnvelopes<Layout>::all();
  constexpr std::int32_t kBarrel = o2::gtrk::Detector<Layout>::nBarrelLayers;
  std::cout << o2::gtrk::describeEnvelopes(envelopes, kBarrel);
  const auto bands = o2::gtrk::tools::materialBands(sensors, geometry.layerSpecs(), envelopes, kBarrel);
  std::cout << "the layers' material bands:\n"
            << o2::gtrk::describeBands(bands, kBarrel);
  const auto& last = envelopes[envelopes.size() - 1];
  const auto& below = envelopes[envelopes.size() - 2];
  const auto rMax = static_cast<float>(std::max(bands.back().high, last.position + (0.5 * (last.position - below.position)))) + 1.F;
  return itsLayers(envelopes, bands, rMax);
}

/// Writes to \a output the ITS's adaptor's LUT (`innerMaterialLutPath`), cut
/// from the ITS's own, \a lut: each layer a track can start on, its whole
/// material band (`lutBand`) along its sensors' z. The band goes on beyond the
/// sensors, the last one's to where the next layer's begins, so that the
/// sensors of a run aligned otherwise than the geometry here stay inside.
void writeInnerLut(const o2::base::MatLayerCylSet& lut, const std::string& output)
{
  using o2::gtrk::detectors::ITS;
  o2::base::MatLayerCylSet inner;
  for (std::uint32_t layer = 0; layer < o2::gtrk::workflow::kInnermostLayers; ++layer) {
    const auto id = static_cast<o2::gtrk::LayerID>(layer);
    const auto& e = o2::gtrk::PlacedEnvelopes<ITS>::get(id);
    const auto band = o2::gtrk::detail::lutBand<ITS>(lut, id);
    o2::gtrk::tools::appendShells(lut, band.low, band.high, std::max(std::abs(e.zMin), std::abs(e.zMax)), inner);
  }
  inner.finalizeStructures();
  inner.flatten();
  inner.writeToFile(output);
  std::cout << "\nwrote " << output << ", for the CCDB's " << o2::gtrk::workflow::innerMaterialLutPath() << " beside " << o2::gtrk::workflow::materialLutPath<ITS>() << '\n'
            << "  flattened size  " << static_cast<double>(inner.getFlatBufferSize()) / (1024. * 1024.) << " MiB, " << inner.getNLayers() << " shells\n";
}

std::int32_t run(std::int32_t argc, char** argv)
{
  std::string output;
  std::string geometryFile;
  std::string detector;
  std::int32_t trials = 10;
  std::int32_t threads = -1;
  float maxRelativeDifference = 0.05F;

  bpo::options_description opts("Build the GTRK material-budget LUT");
  opts.add_options()                                                                                                                          //
    ("help,h", "print this help")                                                                                                             //
    ("output,o", bpo::value(&output)->default_value("gtrk_matlut.root"), "output LUT file; the ITS's adaptor's goes beside it, <name>_inner") //
    ("trials,n", bpo::value(&trials)->default_value(10), "lines per cell axis")                                                               //
    ("detector,d", bpo::value(&detector)->required(),                                                                                         //
     "ITS, ITS3, MFT, TRKFT3 or TRKFT3TOF: the detector's region, from --geometry")                                                           //
    ("geometry,g", bpo::value(&geometryFile)->required(),                                                                                     //
     "an o2sim geometry file (o2sim_geometry-aligned.root)")                                                                                  //
    ("threads,j", bpo::value(&threads)->default_value(-1),                                                                                    //
     "fill threads; negative uses NTHREADS_MATBUD")                                                                                           //
    ("max-relative-difference", bpo::value(&maxRelativeDifference)->default_value(0.05F),                                                     //
     "maximum relative difference when merging adjacent phi slices");

  bpo::variables_map vm;
  if (const auto exit = o2::gtrk::parseCommandLine(argc, argv, opts, vm)) {
    return *exit;
  }
  threads = o2::gtrk::tools::fillThreads(threads);

  o2::base::GeometryManager::loadGeometry(geometryFile);
  // The detector's LUT layers, and the radius of the radial check through them.
  using namespace o2::gtrk::detectors;
  const auto [layers, radialCheck] = o2::gtrk::forLayout<ITS, ITS3, MFT, TRKFT3, TRKFT3TOF>(detector, [&]<o2::gtrk::DetectorLayout Det> {
    if constexpr (std::same_as<Det, ITS> || std::same_as<Det, ITS3>) {
      auto bands = itsBands<Det>();
      const float rMaxCM = bands.back().rMax;
      return std::pair{std::move(bands), rMaxCM};
    } else if constexpr (std::same_as<Det, MFT>) {
      return std::pair{std::vector<LUTLayer>(kMftLayers.begin(), kMftLayers.end()), 20.F};
    } else {
      float rMaxCM = 0.F;
      float zMaxCM = 0.F;
      auto bands = trkBands<Det>(threads, rMaxCM, zMaxCM);
      return std::pair{std::move(bands), rMaxCM};
    }
  });

  o2::base::MatLayerCylSet lut;
  std::cout << "material LUT layers:\n";
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const auto& layer = layers[i];
    std::cout << "  " << std::setw(2) << i << ": r " << std::setw(4) << layer.rMin << " .. " << std::setw(4) << layer.rMax << " cm, |z| < " << layer.zMax << " cm, dz " << layer.dz << " cm, drphi " << layer.drPhi << " cm\n";
    lut.addLayer(layer.rMin, layer.rMax, layer.zMax, layer.dz, layer.drPhi);
  }

  std::cout << "\npopulating from TGeo with " << trials << " x " << trials << " diagonals per cell\n";
  populate(lut, trials, threads);
  lut.optimizePhiSlices(maxRelativeDifference);
  lut.flatten();
  lut.writeToFile(output);

  const std::unique_ptr<o2::base::MatLayerCylSet> loaded{o2::base::MatLayerCylSet::loadFromFile(output)};
  if (!loaded) {
    std::cerr << "failed to load the written LUT " << output << '\n';
    return 1;
  }
  const auto radial = loaded->getMatBudget(0.F, 0.F, 0.F, radialCheck, 0.F, 0.F);

  std::cout << "\nwrote " << output << '\n'
            << "  flattened size  " << static_cast<double>(lut.getFlatBufferSize()) / (1024. * 1024.) << " MiB\n"
            << "  radial check    x/X0 = " << radial.meanX2X0 << ", rho*L = " << radial.getXRho() << " g/cm^2 over " << radial.length << " cm\n";
  if (detector == ITS::name) {
    const std::filesystem::path path{output};
    writeInnerLut(*loaded, (path.parent_path() / (path.stem().string() + "_inner" + path.extension().string())).string());
  }
  return 0;
}

} // namespace

int main(int argc, char** argv)
{
  return o2::gtrk::runTool(argc, argv, run);
}

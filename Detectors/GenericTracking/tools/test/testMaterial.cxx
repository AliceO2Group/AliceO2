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

/// \file testMaterial.cxx
/// \brief A part cut from a material LUT holds the LUT's own cells.

#define BOOST_TEST_MODULE Test GTRK tools material
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK

#include "GenericTracking/Tools/Material.h"

#include "DetectorsBase/MatLayerCylSet.h"

#include <boost/test/unit_test.hpp>

#include <array>
#include <cstdint>

BOOST_AUTO_TEST_CASE(PartOfALut)
{
  constexpr float kZHalf = 4.3F;
  // Two shells that touch, one apart from them and one outside the part; an
  // even and an odd number of cells along z; every cell its own material, but
  // each azimuth bin in two that of its neighbour, which the LUT merges.
  o2::base::MatLayerCylSet lut;
  std::int32_t n = 0;
  for (const auto& [rMin, rMax, zMax] : {std::array{2.F, 2.1F, 10.F}, std::array{2.1F, 2.2F, 10.F}, std::array{3.F, 3.2F, 10.5F}, std::array{4.F, 4.1F, 10.F}}) {
    lut.addLayer(rMin, rMax, zMax, 0.9999F, 0.1F);
    auto& shell = lut.getLayer(n++);
    for (std::int32_t phi = 0; phi < shell.getNPhiBins(); ++phi) {
      for (std::int32_t z = 0; z < shell.getNZBins(); ++z) {
        const auto value = 0.01F * static_cast<float>(1 + (((phi / 2 * 37) + (z * 11) + (n * 5)) % 23));
        auto& cell = shell.getCellPhiBin(phi, z);
        cell.meanRho = value;
        cell.meanX2X0 = 0.1F * value;
      }
    }
  }
  lut.finalizeStructures();
  lut.optimizePhiSlices(1.e-6F);
  lut.flatten();
  BOOST_REQUIRE_LT(lut.getLayer(0).getNPhiSlices(), lut.getLayer(0).getNPhiBins());

  o2::base::MatLayerCylSet part;
  o2::gtrk::tools::appendShells(lut, 2.05, 2.15, kZHalf, part);
  o2::gtrk::tools::appendShells(lut, 3., 3.05, kZHalf, part);
  part.finalizeStructures();
  part.flatten();
  BOOST_REQUIRE_EQUAL(part.getNLayers(), 3);
  BOOST_CHECK_LT(part.getZMax(), 6.F);

  // The cell of the part at each of its places is the LUT's there.
  for (std::int32_t i = 0; i < part.getNLayers(); ++i) {
    const auto& cut = part.getLayer(i);
    const auto& whole = lut.getLayer(i);
    BOOST_CHECK_EQUAL(cut.getRMin(), whole.getRMin());
    BOOST_CHECK_EQUAL(cut.getRMax(), whole.getRMax());
    BOOST_REQUIRE_EQUAL(cut.getNPhiBins(), whole.getNPhiBins());
    BOOST_CHECK_GE(cut.getZMax(), kZHalf);
    BOOST_CHECK_LT(cut.getZMax(), kZHalf + whole.getDZ());
    for (std::int32_t iz = 0; iz < cut.getNZBins(); ++iz) {
      const std::int32_t wholeZ = whole.getZBinID(cut.getZBinMin(iz) + (0.5F * cut.getDZ()));
      BOOST_CHECK_SMALL(cut.getZBinMin(iz) - whole.getZBinMin(wholeZ), 1.e-5F);
      for (std::int32_t phi = 0; phi < cut.getNPhiBins(); ++phi) {
        BOOST_REQUIRE_EQUAL(cut.getCellPhiBin(phi, iz).meanRho, whole.getCellPhiBin(phi, wholeZ).meanRho);
        BOOST_REQUIRE_EQUAL(cut.getCellPhiBin(phi, iz).meanX2X0, whole.getCellPhiBin(phi, wholeZ).meanX2X0);
      }
    }
  }
}

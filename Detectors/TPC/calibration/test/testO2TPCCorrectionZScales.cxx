// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.
/// \file testO2TPCCorrectionZScales.cxx
/// \brief test adding space-charge correction maps with scaling factors which depend on |z|

#define BOOST_TEST_MODULE Test TPC CorrectionZScales
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include "CorrectionMapsHelper.h"
#include "TPCCalibration/TPCFastSpaceChargeCorrectionHelper.h"

namespace o2::tpc
{

using Correction = o2::gpu::TPCFastSpaceChargeCorrection;
using Helper = TPCFastSpaceChargeCorrectionHelper;
using Values = std::array<float, 6>; ///< direct correction dx, dy, dz and inverse correction dx, dy, dz

/// smooth correction of up to a few cm, linear in |z|: times a factor linear in |z| the splines describe it exactly
std::unique_ptr<Correction> makeCorrection(double size, int nKnotsY, int nKnotsZ)
{
  auto function = [size](int sector, int, double y, double z, double& dx, double& dy, double& dz) {
    const double v = std::abs(z) / 250.;
    const double u = y / 50.;
    dx = size * (1. + u + v + 0.01 * sector);
    dy = size * (0.5 * u * v - 0.2);
    dz = size * (0.3 * v + 0.1 * u * u);
  };
  Helper::instance()->setNthreads(4);
  return Helper::instance()->createFromLocalCorrection(function, nKnotsY, nKnotsZ);
}

std::unique_ptr<Correction> clone(const Correction& correction)
{
  auto copy = std::make_unique<Correction>();
  copy->cloneFromObject(correction, nullptr);
  return copy;
}

Values getValues(const Correction& correction, int sector, int row, float y, float z)
{
  Values v{};
  correction.getCorrectionLocal(sector, row, y, z, v[0], v[1], v[2]);
  v[3] = correction.getCorrectionXatRealYZ(sector, row, y, z);
  correction.getCorrectionYZatRealYZ(sector, row, y, z, v[4], v[5]);
  return v;
}

Helper::SectorScales uniformScale(double scale)
{
  Helper::SectorScales scales;
  scales.fill(scale);
  return scales;
}

bool isIdentical(const Correction& map1, const Correction& map2)
{
  const auto& geo = map1.getGeometry();
  for (int sector = 0; sector < geo.getNumberOfSectors(); ++sector) {
    for (int row = 0; row < geo.getNumberOfRows(); ++row) {
      if (std::memcmp(map1.getCorrectionData(sector, row), map2.getCorrectionData(sector, row), map1.getSplineForRow(row).getNumberOfParameters() * sizeof(float)) ||
          std::memcmp(map1.getCorrectionDataInvX(sector, row), map2.getCorrectionDataInvX(sector, row), map1.getSplineInvXforRow(row).getNumberOfParameters() * sizeof(float)) ||
          std::memcmp(map1.getCorrectionDataInvYZ(sector, row), map2.getCorrectionDataInvYZ(sector, row), map1.getSplineInvYZforRow(row).getNumberOfParameters() * sizeof(float))) {
        return false;
      }
    }
  }
  return true;
}

BOOST_AUTO_TEST_CASE(ZScale_test)
{
  const Helper::ZScales empty;
  BOOST_CHECK(empty.getScale(100.) == std::make_pair(1., 0.));
  const Helper::ZScales scales{{50.f, 100.f, 200.f}, {1., 2., 0.}};
  BOOST_CHECK(scales.getScale(20.) == std::make_pair(1., 0.));
  BOOST_CHECK(scales.getScale(230.) == std::make_pair(0., 0.));
  BOOST_CHECK_CLOSE(scales.getScale(75.).first, 1.5, 1.e-6);
  BOOST_CHECK_CLOSE(scales.getScale(75.).second, 0.02, 1.e-6);
  BOOST_CHECK_CLOSE(scales.getScale(150.).first, 1., 1.e-6);
  BOOST_CHECK_CLOSE(scales.getScale(150.).second, -0.02, 1.e-6);
  // at the nodes: slope towards larger |z|, at the last one the slope before it
  BOOST_CHECK_CLOSE(scales.getScale(100.).first, 2., 1.e-6);
  BOOST_CHECK_CLOSE(scales.getScale(100.).second, -0.02, 1.e-6);
  BOOST_CHECK_SMALL(scales.getScale(200.).first, 1.e-9);
  BOOST_CHECK_CLOSE(scales.getScale(200.).second, -0.02, 1.e-6);
  BOOST_CHECK((Helper::ZScales{{100.f}, {0.7}}.getScale(100.) == std::make_pair(0.7, 0.)));
}

BOOST_AUTO_TEST_CASE(LumiScale_test)
{
  // the scaling factor for a given value is the one used for the same instantaneous value
  o2::gpu::CorrectionMapsHelper maps;
  maps.setLumiScaleMode(LumiScaleMode::DerivativeMap);
  maps.setMeanLumi(4.f);
  maps.setMeanLumiRef(2.f);
  maps.setInstLumi(5.f);
  BOOST_CHECK_CLOSE(maps.getLumiScale(), 0.5f, 1.e-4f);
  BOOST_CHECK_CLOSE(maps.getLumiScale(3.f), -0.5f, 1.e-4f);
  maps.setMeanLumiRef(0.f);
  BOOST_CHECK_EQUAL(maps.getLumiScale(), 0.f);
  maps.setLumiScaleMode(LumiScaleMode::Linear);
  BOOST_CHECK_CLOSE(maps.getLumiScale(), 1.25f, 1.e-4f);
  BOOST_CHECK_CLOSE(maps.getLumiScale(8.f), 2.f, 1.e-4f);
  maps.setMeanLumi(0.f);
  BOOST_CHECK_EQUAL(maps.getLumiScale(), 0.f);
  maps.setMeanLumi(-1.f);
  BOOST_CHECK_EQUAL(maps.getLumiScale(), -1.f);
  BOOST_CHECK(maps.getLumiScaleMode() == LumiScaleMode::NoCorrection);
}

BOOST_AUTO_TEST_CASE(ConstantScale_test)
{
  // constant factors give the same map as the factor of the sector
  const auto main = makeCorrection(1., 4, 6);
  const auto added = makeCorrection(0.5, 5, 8);
  auto expected = clone(*main);
  Helper::instance()->addCorrections(*expected, uniformScale(1.), std::vector<Helper::AdditionalCorrection>{{added.get(), uniformScale(0.25)}});

  Helper::AdditionalCorrection correction(added.get(), uniformScale(1.));
  const Helper::ZScales scales{{50.f, 200.f}, {0.25, 0.25}};
  correction.zScalesXY = {scales, scales};
  correction.zScalesZ = {scales, scales};
  auto sum = clone(*main);
  Helper::instance()->addCorrections(*sum, uniformScale(1.), {correction});
  BOOST_CHECK(isIdentical(*sum, *expected));
  BOOST_CHECK(!isIdentical(*sum, *main));
}

BOOST_AUTO_TEST_CASE(LinearScale_test)
{
  // factors linear in |z|, different for each side and for (dx, dy) and dz; the maps have different knots
  const auto main = makeCorrection(1., 4, 6);
  const auto added = makeCorrection(0.5, 5, 8);
  const std::vector<float> nodes{0.f, 250.f};
  Helper::AdditionalCorrection correction(added.get(), uniformScale(0.5));
  correction.zScalesXY = {Helper::ZScales{nodes, {0.2, 1.4}}, Helper::ZScales{nodes, {-0.3, 0.6}}};
  correction.zScalesZ = {Helper::ZScales{nodes, {1.1, -0.7}}, Helper::ZScales{nodes, {0.9, 0.1}}};
  auto sum = clone(*main);
  Helper::instance()->addCorrections(*sum, uniformScale(1.), {correction});

  std::mt19937 gen(1);
  std::uniform_real_distribution<float> uniform(0.f, 1.f);
  const auto& geo = main->getGeometry();
  std::array<float, 6> maxDifference{};
  for (int i = 0; i < 20000; ++i) {
    const int sector = i % geo.getNumberOfSectors();
    const int side = sector < geo.getNumberOfSectorsA() ? 0 : 1;
    const int row = std::min(int(uniform(gen) * geo.getNumberOfRows()), geo.getNumberOfRows() - 1);
    const auto& info = geo.getRowInfo(row);
    const float y = info.getYmin() + uniform(gen) * info.getYwidth();
    const float absZ = 5.f + 235.f * uniform(gen);
    const float z = side == 0 ? absZ : -absZ;
    const auto valuesMain = getValues(*main, sector, row, y, z);
    const auto valuesAdded = getValues(*added, sector, row, y, z);
    const auto values = getValues(*sum, sector, row, y, z);
    for (int k = 0; k < int(values.size()); ++k) {
      const auto& scales = (k % 3 == 2) ? correction.zScalesZ[side] : correction.zScalesXY[side];
      const double scale = 0.5 * (scales.scale[0] + (scales.scale[1] - scales.scale[0]) * absZ / 250.);
      const float difference = std::abs(values[k] - valuesMain[k] - scale * valuesAdded[k]);
      BOOST_REQUIRE(std::isfinite(difference));
      maxDifference[k] = std::max(maxDifference[k], difference);
    }
  }
  for (int k = 0; k < int(maxDifference.size()); ++k) {
    BOOST_TEST_MESSAGE("component " << k << ": largest difference " << maxDifference[k] << " cm");
    // the inverse maps are not described exactly by the splines: up to 2.e-4 cm between the knots also with a constant factor
    BOOST_CHECK_SMALL(maxDifference[k], k < 3 ? 1.e-5f : 3.e-4f);
  }
}

} // namespace o2::tpc

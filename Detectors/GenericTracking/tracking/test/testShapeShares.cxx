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

/// \file testShapeShares.cxx
/// \brief The cluster spans' shares (ShapeShares.h) in the follow's
///        last-row trim (`follow::unlikelyRow`): a row whose spans are more
///        frequent for the track's own crossing than for any row of its layer
///        is kept where its position alone would trim it, and one whose spans
///        are rarer is trimmed where its position alone would keep it.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK shape shares
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/ShapeShares.h"
#include "GenericTracking/Tracking/TimeFrame.h"

#include "ToyBarrel8.h"
#include "ToyBarrel8Fixture.h"

#include <boost/test/unit_test.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <span>

namespace o2::gtrk
{

namespace
{
using Det = detectors::ToyBarrel8;
using Shares = ShapeShares<Det>;
constexpr LayerID kLayer = 2;
/// The row's spans: two columns, two rows.
constexpr std::uint32_t kSpan = 2U;

/// An update with chi2 1 and an innovation covariance of determinant 1e-10
/// cm^4, and a density of chance rows exp(\a logOffset) times its Gaussian
/// density exp(-chi2 / 2) / (2 pi sqrt(det)).
constexpr Scalar kChi2 = 1.F;
constexpr Scalar kDeterminant = 1.e-10F;
Scalar chanceDensity(double logOffset) { return static_cast<Scalar>(std::exp((-0.5 * static_cast<double>(kChi2)) + logOffset) / (kTwoPi<double> * std::sqrt(static_cast<double>(kDeterminant)))); }

/// Whether the trim refuses layer 2's row of a helix, of spans `kSpan` by
/// `kSpan`, at the density of chance rows \a rho: in a frame without shares
/// and in one whose shares give its spans the own-crossing share \a own
/// against the layer's share \a chance, at every slope.
struct Trimmed {
  bool plain = false;
  bool shaped = false;
};

Trimmed trimmed(float own, float chance, Scalar rho)
{
  toybarrel8::Fixture fixture{toybarrel8::sensorHelixHits(0.42, 0.025, 1.8)};
  BOOST_REQUIRE(fixture.frame->size() == toybarrel8::kLayers);
  const std::uint32_t row = fixture.row(kLayer);
  fixture.columns.spans[row] = (kSpan << 8U) | kSpan;
  const auto shares = std::make_unique<Shares>();
  shares->bins = 1U;
  shares->edges[0] = 0.F;
  shares->edges[1] = 10.F;
  shares->ownColumn[kLayer][0][kSpan] = std::log(own);
  shares->ownRow[kLayer][0][kSpan] = std::log(own);
  shares->chanceColumn[kLayer][kSpan] = std::log(chance);
  shares->chanceRow[kLayer][kSpan] = std::log(chance);
  const TimeFrame<Det> shaped(fixture.frame->measurements(), fixture.geometry, std::span<const std::uint32_t>{fixture.offsets}, shares.get());
  // The track's direction at the row: from the origin through it.
  const Scalar phi = fixture.columns.phi[row];
  const Scalar theta = std::atan2(fixture.columns.r[row], fixture.columns.z[row]);
  const auto& geometry = toybarrel8::trackingGeometry();
  return {.plain = follow::unlikelyRow(*fixture.frame, geometry, row, kLayer, kChi2, kDeterminant, phi, theta, rho),
          .shaped = follow::unlikelyRow(shaped, geometry, row, kLayer, kChi2, kDeterminant, phi, theta, rho)};
}

} // namespace

/// Chance rows e^2 denser than the row's Gaussian density: trimmed on its
/// position. Its spans ten times more frequent for the own crossing than for
/// a row of the layer, in columns and in rows, raise its density a hundred
/// times: kept.
BOOST_AUTO_TEST_CASE(SpansOfTheOwnCrossingKeepARowItsPositionWouldTrim)
{
  const auto result = trimmed(0.5F, 0.05F, chanceDensity(2.));
  BOOST_TEST(result.plain);
  BOOST_TEST(!result.shaped);
}

/// Chance rows e^2 sparser than the row's Gaussian density: kept on its
/// position. Its spans ten times rarer for the own crossing than for a row
/// of the layer lower its density a hundred times: trimmed.
BOOST_AUTO_TEST_CASE(SpansRareForTheOwnCrossingTrimARowItsPositionWouldKeep)
{
  const auto result = trimmed(0.005F, 0.05F, chanceDensity(-2.));
  BOOST_TEST(!result.plain);
  BOOST_TEST(result.shaped);
}

} // namespace o2::gtrk

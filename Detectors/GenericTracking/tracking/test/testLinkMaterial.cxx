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

/// \file testLinkMaterial.cxx
/// \brief The link material's answers (LinkMaterial.h) against material
///        placed by hand: a curved step's bands, free segments.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK Link Material
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/LinkMaterial.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "BandMaterial.h"
#include "ToyBarrel4Disc8.h"
#include "ToyBarrel8.h"

#include <boost/test/unit_test.hpp>
#include <fmt/format.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>

namespace o2::gtrk
{

/// A curved step's bands at the track's own incidence: a 0.1 GeV pion from
/// the origin between ToyBarrel8's layers 6 and 7 (14 and 16 cm, near its
/// turn at 16.7 cm), each band of 1 % X0 at normal incidence; the band left
/// (`left`) and the band reached (`after`) against the band's share behind
/// and in front of the crossing over the cosine of the helix's tangent with
/// the radial direction there, within 0.5 %. Fails while a band's path factor
/// is the step chord's, whose incidence at one end is the tangent's at the
/// other: 2 checks.
BOOST_AUTO_TEST_CASE(ACurvedStepsBandsTakeTheTracksIncidence, *boost::unit_test::expected_failures(2))
{
  using Barrel = detectors::ToyBarrel8;
  const Geometry<Barrel> geometry = toyGeometry<Barrel>();
  const auto tracking = std::make_unique<TrackingGeometry<Barrel>>(geometry);
  constexpr double kX2X0 = 1e-2;
  const auto material = bandMaterial<Barrel>(kX2X0);
  const Propagator prop;
  // The pion through every layer, its state on each.
  BoundTrackState state{};
  state.par[kPhi] = 0.2F;
  state.par[kTheta] = 1.55F;
  state.par[kQOverP] = 1.F / 0.1F;
  state.surface = kInvalidSensorID;
  const auto crossing = [&](BoundTrackState& s, LayerID layer, const TrackingSurface& from) {
    for (SensorID id = firstSensorOfLayer<Barrel>(layer); id < firstSensorOfLayer<Barrel>(static_cast<LayerID>(layer + 1)); ++id) {
      BoundTrackState probe = s;
      if (propagate(prop, probe, from, tracking->surface(id), PropagationDirection::kForward).status == PropagationStatus::kOk) {
        s = probe;
        return true;
      }
    }
    return false;
  };
  const auto origin = beamLinePlane(0.F, 0.F, state.phi());
  state.surface = origin.id;
  BOOST_REQUIRE(crossing(state, 0, origin));
  for (LayerID layer = 1; layer <= 6; ++layer) {
    BOOST_REQUIRE(crossing(state, layer, tracking->surface(state.surface)));
  }
  const BoundTrackState at6 = state;
  BOOST_REQUIRE(crossing(state, 7, tracking->surface(state.surface)));
  const BoundTrackState at7 = state;
  Scalar start[3];
  Scalar end[3];
  surfaceToGlobal(tracking->surface(at6.surface), at6.loc0(), at6.loc1(), start);
  surfaceToGlobal(tracking->surface(at7.surface), at7.loc0(), at7.loc1(), end);
  const auto step = material->step(6, 7, start, end);
  BOOST_REQUIRE(step.found);
  // The tangent's path factor through a barrel band at a point.
  const auto expected = [&](LayerID layer, const BoundTrackState& s, const Scalar* point, bool front) {
    Scalar direction[3];
    unitDirectionOf(s.phi(), s.theta(), direction);
    const auto [share, chordPath] = bandShare<Barrel>(layer, point, direction);
    static_cast<void>(chordPath);
    const double r = std::hypot(static_cast<double>(point[0]), static_cast<double>(point[1]));
    const double cosine = std::abs((static_cast<double>(direction[0]) * static_cast<double>(point[0])) + (static_cast<double>(direction[1]) * static_cast<double>(point[1]))) / r;
    return (front ? static_cast<double>(share) : 1. - static_cast<double>(share)) * kX2X0 / cosine;
  };
  const double left = expected(6, at6, start, false);
  const double reached = expected(7, at7, end, true);
  BOOST_TEST_MESSAGE(fmt::format("band left {:.5f} (tangent's {:.5f}), band reached {:.5f} (tangent's {:.5f})", step.left, left, step.after, reached));
  BOOST_TEST(static_cast<double>(step.left) == left, boost::test_tools::tolerance(5e-3));
  BOOST_TEST(static_cast<double>(step.after) == reached, boost::test_tools::tolerance(5e-3));
}

/// A segment from a vertex to a disc on the vertex's other side of z = 0:
/// ToyBarrel4Disc8's disc at z = -22 cm, its band of 1 % X0, from vertices
/// at z = -1 and z = +1 cm; the segment found and its band in front of the
/// point taken either way.
BOOST_AUTO_TEST_CASE(AVertexAcrossZeroReachesADisc)
{
  using Layout = detectors::ToyBarrel4Disc8;
  static_cast<void>(toyGeometry<Layout>());
  const auto material = bandMaterial<Layout>(1e-2);
  constexpr LayerID kDisc = 7; // z = -22 cm
  const auto& envelope = PlacedEnvelopes<Layout>::get(kDisc);
  const Scalar point[3] = {8.F, 1.F, static_cast<Scalar>(0.5 * (envelope.zMin + envelope.zMax))};
  for (const Scalar z : {-1.F, 1.F}) {
    const Scalar vertex[3] = {0.F, 0.F, z};
    const auto step = material->segment(kInvalidLayerID, vertex, kDisc, point);
    BOOST_TEST_MESSAGE(fmt::format("vertex at z = {} cm: found {}, band in front {:.5f}", z, step.found, step.after));
    BOOST_TEST_CONTEXT("vertex at z = " << z << " cm")
    {
      BOOST_TEST(step.found);
      BOOST_TEST(step.after > 0.F);
    }
  }
}

/// A free segment through the axis: from (5, 0, 0) to (-5, 0.2, 0) in
/// ToyBarrel8, its bands of 1 % X0, crosses layers 0 and 1 twice each, the
/// four crossings nearly radial: about 4 % X0 (each crossing's path factor
/// within 0.1 % of 1). Fails while a free segment's material is a share of
/// one ray between its ends' radii, which are equal here (found, and empty):
/// 1 check.
BOOST_AUTO_TEST_CASE(AFreeSegmentThroughTheAxisCrossesItsShellsTwice, *boost::unit_test::expected_failures(1))
{
  using Barrel = detectors::ToyBarrel8;
  static_cast<void>(toyGeometry<Barrel>());
  const auto material = bandMaterial<Barrel>(1e-2);
  const Scalar a[3] = {5.F, 0.F, 0.F};
  const Scalar b[3] = {-5.F, 0.2F, 0.F};
  const auto step = material->segment(kInvalidLayerID, a, kInvalidLayerID, b);
  BOOST_TEST_MESSAGE(fmt::format("found {}, x/X0 {:.5f}", step.found, step.before + step.after));
  BOOST_TEST(static_cast<double>(step.before + step.after) == 4e-2, boost::test_tools::tolerance(2e-3));
}

} // namespace o2::gtrk

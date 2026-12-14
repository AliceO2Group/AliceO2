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

/// \file FollowFixture.h
/// \brief What the follow's tests run it with on the toys of ToyBarrel8's
///        layers (ToyBarrel8Fixture.h): the sensors by place, the layers'
///        rows in time, and a fitted track of a fixture's rows.

#ifndef GTRK_TEST_FOLLOWFIXTURE_H_
#define GTRK_TEST_FOLLOWFIXTURE_H_

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/SensorCells.h"

#include "SerialReferences.h"
#include "ToyBarrel8Fixture.h"
#include "UniformMaterial.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace o2::gtrk::toybarrel8
{

/// A frame's layers' rows in time for the follow's last-row trim
/// (`follow::LayerOccupancy`), held.
template <DetectorLayout Toy>
struct HeldOccupancy {
  std::vector<std::uint32_t> offsets;
  std::vector<std::uint32_t> lower;
  std::vector<std::uint32_t> upper;
  std::array<Scalar, static_cast<std::size_t>(Detector<Toy>::nLayers)> area{};

  HeldOccupancy(const TimeFrame<Toy>& frame, const TrackingGeometry<Toy>& geometry)
    : offsets(static_cast<std::size_t>(Detector<Toy>::nLayers) + 1U), lower(frame.size()), upper(frame.size()), area(follow::layerAreas(geometry))
  {
    follow::fillLayerOccupancy(frame, geometry, std::span{offsets}, std::span{lower}, std::span{upper}, SerialForEach{});
  }
  [[nodiscard]] follow::LayerOccupancy view() const { return {.offsets = offsets.data(), .lower = lower.data(), .upper = upper.data(), .area = area.data()}; }
};

/// \a Toy's sensors by place, built once.
template <DetectorLayout Toy = Det>
const SensorCells<Toy>& toyCells()
{
  static const SensorCells<Toy> cells(trackingGeometry<Toy>());
  return cells;
}

template <DetectorLayout Toy>
using FollowTracks = BoundedColumns<TrackOf<maxChainLayers<Toy>>::template RecordT>;

/// One track of \a fixture's rows \a ordered, innermost first, fitted.
template <DetectorLayout Toy>
FollowTracks<Toy> fittedRows(const FixtureOf<Toy>& fixture, const std::vector<std::uint32_t>& ordered, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  constexpr std::uint32_t kMaxClusters = maxChainLayers<Toy>;
  ClusterList<kMaxClusters> rows;
  std::ranges::fill(rows.index, ClusterList<kMaxClusters>::kNoCluster);
  std::ranges::copy(ordered, rows.index);
  const auto count = static_cast<std::uint32_t>(ordered.size());
  const auto fit = fitMeasurements(Propagator{}, trackingGeometry<Toy>(), UniformMaterial{}, RowChain<Toy>{.frame = fixture.frame.get(), .rows = rows.index}, static_cast<std::int32_t>(count));
  BOOST_REQUIRE(fit.status == PropagationStatus::kOk);
  FollowTracks<Toy> tracks;
  tracks.setMemoryResource(pool.get());
  tracks.resize(1U);
  const auto view = tracks.view();
  view.state[0] = fit.state;
  view.outwardState[0] = fit.outwardState;
  view.chi2[0] = fit.chi2;
  view.ndf[0] = fit.ndf;
  view.status[0] = fit.status;
  view.clusters[0] = rows;
  view.count[0] = static_cast<std::uint8_t>(count);
  view.iteration[0] = 0U;
  view.addedOutward[0] = 0U;
  view.addedInward[0] = 0U;
  return tracks;
}

} // namespace o2::gtrk::toybarrel8

#endif // GTRK_TEST_FOLLOWFIXTURE_H_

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
///        layers (ToyBarrel8Fixture.h): an iteration that follows, the
///        sensors by place, the layers' rows in time, fitted tracks of a
///        fixture's rows, and the follow of one.

#ifndef GTRK_TEST_FOLLOWFIXTURE_H_
#define GTRK_TEST_FOLLOWFIXTURE_H_

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/CpuBackend.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TrackRefit.h"

#include "BandMaterial.h"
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

/// An iteration on \a Toy that follows, \a holes allowed, the beam
/// constraint with \a beamLine; without material.
template <DetectorLayout Toy = Det>
IterationParameters<Toy> followParameters(std::int32_t holes = 0, bool beamLine = false)
{
  auto settings = iterationSettings();
  settings.follow = true;
  settings.followHoles = holes;
  settings.beamConstraint = beamLine;
  return iterationParameters<Toy>(settings, VertexConstraint{}, noMaterial<Toy>());
}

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
  tracks.write(0U, {});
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

/// A track per list of \a fixture's rows, innermost first, fitted as the
/// iteration's refit fits them (`refitRows`, without a kink), all of
/// iteration 0.
template <DetectorLayout Toy>
FollowTracks<Toy> fittedTracks(const FixtureOf<Toy>& fixture, const IterationParameters<Toy>& parameters, const std::vector<std::vector<std::uint32_t>>& lists, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  using Rows = ClusterList<maxChainLayers<Toy>>;
  FollowTracks<Toy> tracks;
  tracks.setMemoryResource(pool.get());
  tracks.resize(static_cast<std::uint32_t>(lists.size()));
  const auto view = tracks.view();
  for (std::uint32_t track = 0; track < tracks.size(); ++track) {
    Rows rows;
    if (lists[track].size() > std::size(rows.index)) {
      BOOST_ERROR("track " << track << " has more rows than a road holds");
      return tracks;
    }
    std::ranges::fill(rows.index, Rows::kNoCluster);
    std::ranges::copy(lists[track], rows.index);
    const auto count = static_cast<std::uint8_t>(lists[track].size());
    const auto fit = refitRows<ExactScalar>(parameters, *fixture.frame, trackingGeometry<Toy>(), Propagator{}, detail::LinkSteps{}, rows.index, count, 0U);
    BOOST_REQUIRE(fit.status == PropagationStatus::kOk);
    writeFit(view, track, fit, rows, count, trackTimeBox(fixture.frame->measurements(), rows.index, count));
    view.iteration[track] = 0U;
    view.addedOutward[track] = 0U;
    view.addedInward[track] = 0U;
  }
  return tracks;
}

/// Where the inward follow of each of \a tracks starts (`follow::runSequence`).
template <DetectorLayout Toy>
std::vector<BoundTrackState> inwardStarts(const FixtureOf<Toy>& fixture, const FollowTracks<Toy>& tracks, const IterationParameters<Toy>& parameters)
{
  const auto view = tracks.view();
  std::vector<BoundTrackState> starts(view.state, view.state + tracks.size());
  if (parameters.beamConstraint) {
    const follow::StartAtBeamLine<Toy> start{&parameters, fixture.frame.get(), &trackingGeometry<Toy>(), Propagator{}, view, starts.data(), 0U};
    for (std::uint32_t track = 0; track < tracks.size(); ++track) {
      start(track);
    }
  }
  return starts;
}

/// The first of \a tracks followed (`FollowStage`), inward too with
/// \a inward; serially, or on \a threads in chunks of \a chunkSize.
template <DetectorLayout Toy>
FollowProposal<maxChainLayers<Toy>> followTrack(const FixtureOf<Toy>& fixture, const FollowTracks<Toy>& tracks, const std::vector<std::uint8_t>& used, const IterationParameters<Toy>& parameters, bool inward = true, std::int32_t threads = 0, std::uint32_t chunkSize = 1U)
{
  const auto widths = frameBounds(*fixture.frame).widthPS;
  std::vector<FollowProposal<maxChainLayers<Toy>>> proposals(tracks.size());
  const auto starts = inwardStarts(fixture, tracks, parameters);
  const FollowStage<Toy> stage{&parameters, fixture.frame.get(), &trackingGeometry<Toy>(), Propagator{}, tracks.view(), used.data(), widths.data(), toyCells<Toy>().view(), proposals.data(), inward, starts.data(), 0U};
  if (threads == 0) {
    for (std::uint32_t track = 0; track < tracks.size(); ++track) {
      stage(track);
    }
  } else {
    detail::TaskArena cpuArena{threads};
    CpuStage<TrackletT> cpu{cpuArena};
    cpu.setMemoryPool(std::make_shared<BoundedMemoryResource>());
    cpu.forEachElement(tracks.size(), chunkSize, stage);
  }
  return proposals.front();
}

} // namespace o2::gtrk::toybarrel8

#endif // GTRK_TEST_FOLLOWFIXTURE_H_

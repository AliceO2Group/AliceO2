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

/// \file GridTestSupport.h
/// \brief Test grids of a known shape, and the toys' time boxes, frames and
///        layer crossings.
///
/// The grid has no caps; tests that need a small grid set its counts
/// explicitly. `cappedGrid` gives
/// the layout one iteration with the given windows derives, each count held
/// to a ceiling.

#ifndef GTRK_TEST_GRIDTESTSUPPORT_H_
#define GTRK_TEST_GRIDTESTSUPPORT_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/FrameTiming.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Base/TimeEstPS.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/GridSizing.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/MeasurementGrid.h"
#include "GenericTracking/Tracking/MeasurementGridBuilder.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/SearchWindow.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "AnalyticLayout.h"
#include "BandMaterial.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace o2::gtrk::test
{

/// The toys' clock: 25 ns ticks, a tick's box widened by 8 ns at both ends,
/// so that two hits one tick apart are compatible
/// and two ticks apart are not.
inline constexpr double kToyTickNS = 25.;
inline constexpr double kToyMarginNS = 8.;
/// The width of every toy box not clamped at the timeframe's start [ps].
inline constexpr std::uint32_t kToyBoxWidthPS = 41'000U;
/// The time of a toy track whose hits share one tick [ns].
inline constexpr double kToyTrackTimeNS = 10.;

/// The box of the toy tick holding \a timeNS, clamped at the timeframe's start.
[[nodiscard]] inline TimeEstPS toyTimeBox(double timeNS)
{
  constexpr double kPSPerNS = 1000.;
  const double tick = std::floor(timeNS / kToyTickNS);
  const double lower = std::max((tick * kToyTickNS) - kToyMarginNS, 0.);
  const double upper = ((tick + 1.) * kToyTickNS) + kToyMarginNS;
  const auto start = std::llround(lower * kPSPerNS);
  return {.start = static_cast<std::uint32_t>(start), .width = static_cast<std::uint32_t>(std::llround(upper * kPSPerNS) - start)};
}

/// The toys' readout frames: one BC on every layer. Their boxes, widened
/// ticks, are not frames.
inline constexpr FrameTiming kToyFrames{.lengthBC = 1, .firstStartBC = 0};

/// \a params with the toys' frames on every layer.
[[nodiscard]] inline GridParams withToyFrames(GridParams params)
{
  std::ranges::fill(params.frames, kToyFrames);
  return params;
}

/// The toys' grid parameters: 20 ns blocks and the toys' frames.
[[nodiscard]] inline GridParams toyGridParameters()
{
  GridParams result;
  result.blockWidth = 20'000;
  return withToyFrames(result);
}

/// The toys' search windows: 1 GeV in their 2 T field at 3 sigma.
[[nodiscard]] inline SearchWindowParams toyWindows()
{
  SearchWindowParams result;
  result.minPtGeV = 1.;
  result.bzKiloGauss = 20.;
  result.nSigma = 3.;
  return result;
}

/// A toy iteration with \a windows on the beam line, its chains of at least
/// \a minClusters clusters.
[[nodiscard]] inline IterationSettings toyIteration(const SearchWindowParams& windows, std::int32_t minClusters = IterationSettings{}.minClusters) { return {.windows = windows, .vertexSource = VertexSource::kBeamLine, .minClusters = minClusters}; }

/// The windows of one iteration with \a windows, taking every link (chains
/// of two clusters, `takenLinks`) and extending: every layer a link touches
/// is sized; without material.
template <DetectorLayout Det>
[[nodiscard]] auto oneIterationWindows(const SearchWindowParams& windows, const VertexConstraint& beamSpot)
{
  const IterationSettings settings{.windows = windows, .minClusters = 2};
  return gridLayerWindows<Det>(std::span<const IterationSettings>{&settings, 1U}, beamSpot, noMaterial<Det>());
}

/// The derived layout of one iteration with \a windows, each layer's counts
/// at most \a maxPhi and \a maxSecond.
template <DetectorLayout Det>
[[nodiscard]] GridGeometry<Det> cappedGrid(double durationNS, GridParams params, const SearchWindowParams& windows, const VertexConstraint& beamSpot, std::int32_t maxPhi, std::int32_t maxSecond)
{
  const auto layers = oneIterationWindows<Det>(windows, beamSpot);
  // The toys' times are in ns; the grid's in ps.
  const std::int64_t durationPS = std::llround(durationNS * 1.e3);
  const GridGeometry<Det> derived{durationPS, params, layers};
  for (std::uint32_t layer = 0; layer < GridGeometry<Det>::kLayerCount; ++layer) {
    const auto& axes = derived.axes(static_cast<LayerID>(layer));
    params.phiBins[layer] = std::min(axes.nPhi, maxPhi);
    params.secondBins[layer] = std::min(axes.nSecond, maxSecond);
  }
  return GridGeometry<Det>{durationPS, params, layers};
}

/// Stable grid placement shared by frame fixtures and grid-only queries.
/// Callers supply the bucket of each input and fill its placed row.
template <typename BucketOf, typename Fill>
void buildGridRows(std::uint32_t count, std::span<std::uint32_t> offsets, const BucketOf& bucketOf, const Fill& fill)
{
  MeasurementGridBuilder builder{offsets};
  std::vector<std::uint32_t> buckets(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    buckets[i] = bucketOf(i);
    builder.count(buckets[i]);
  }
  builder.prefixSum();
  for (std::uint32_t i = 0; i < count; ++i) {
    fill(i, builder.place(buckets[i]));
  }
  builder.finish();
}

struct FramePoint {
  LayerID layer = kInvalidLayerID;
  Scalar x = 0.F;
  Scalar y = 0.F;
  Scalar z = 0.F;
  Scalar r = 0.F;
  Scalar phi = 0.F;
};

/// Where a track from the origin with direction \a phi0, dip slope \a slope
/// and \a ptGeV in the toys' 2 T field crosses \a layer, a disc by its z, its
/// azimuth in [0, 2 pi).
template <DetectorLayout Det>
[[nodiscard]] FramePoint toyHelixAt(double phi0, double slope, double ptGeV, LayerID layer)
{
  const bool barrel = Detector<Det>::isBarrelLayer(layer);
  const double curvature = 1. / curvatureRadius(ptGeV, 20.);
  const double arc = barrel ? 2. * std::asin(0.5 * curvature * layerDistance<Det>(layer)) / curvature : discZ<Det>(layer) / slope;
  const double direction = phi0 + (curvature * arc);
  const double x = (std::sin(direction) - std::sin(phi0)) / curvature;
  const double y = (std::cos(phi0) - std::cos(direction)) / curvature;
  return {
    .layer = layer,
    .x = static_cast<Scalar>(x),
    .y = static_cast<Scalar>(y),
    .z = static_cast<Scalar>(slope * arc),
    .r = static_cast<Scalar>(barrel ? layerDistance<Det>(layer) : std::hypot(x, y)),
    .phi = static_cast<Scalar>(to02PiOf(std::atan2(y, x))),
  };
}

/// \a state, on the plane \a from, carried forward to the first sensor of the
/// toy's \a layer whose bounds it meets: the sensors of a layer overlap, so
/// more than one may. False, the state as it was, where it meets none.
template <AnalyticToy Toy>
[[nodiscard]] bool crossLayer(const Propagator& propagator, const TrackingGeometry<Toy>& geometry, const TrackingSurface& from, BoundTrackState& state, LayerID layer)
{
  for (SensorID sensor = firstSensorOfLayer<Toy>(layer); sensor < firstSensorOfLayer<Toy>(static_cast<LayerID>(layer + 1)); ++sensor) {
    BoundTrackState probe = state;
    if (propagate(propagator, probe, from, geometry.surface(sensor), PropagationDirection::kForward).status == PropagationStatus::kOk) {
      state = probe;
      return true;
    }
  }
  return false;
}

/// The cluster index of track \a track's hit on \a layer in a fixture that
/// lists \a layers hits per track, track after track.
[[nodiscard]] constexpr std::uint32_t logicalIndex(std::uint32_t layers, std::uint32_t track, std::uint32_t layer) { return (layers * track) + layer; }

struct PointVariances {
  Scalar z = 0.F;
  Scalar r = 0.F;
  Scalar rPhi = 0.F;
};

/// Variances that differ between input \a i and its neighbours.
[[nodiscard]] constexpr PointVariances variedVariances(std::uint32_t i)
{
  const auto scale = static_cast<Scalar>(1U + (i % 3U));
  return {.z = scale * 1.e-6F, .r = scale * 2.e-6F, .rPhi = scale * 3.e-6F};
}

struct NoLocalMeasurement {
  void operator()(MeasurementStore& /*columns*/, std::uint32_t /*input*/, std::uint32_t /*row*/) const {}
};

/// A frame of \a size inputs on \a grid with the columns and offsets it
/// reads: the base of the stage tests' fixtures. The inputs' indices are the
/// cluster indices; \a fillLocal(columns, input, row) adds what else a test
/// reads, such as the local measurements.
template <DetectorLayout Det>
struct FrameFixture {
  template <typename PointOf, typename BoxOf, typename VarianceOf, typename FillLocal = NoLocalMeasurement>
  FrameFixture(const GridGeometry<Det>& grid, std::uint32_t size, const PointOf& pointOf, const BoxOf& boxOf, const VarianceOf& varianceOf, const FillLocal& fillLocal = {})
    : geometry(grid), offsets(static_cast<std::size_t>(grid.bucketCount()) + 1U)
  {
    resizeMeasurementColumns(columns, size);
    buildGridRows(
      size, offsets,
      [&](std::uint32_t i) {
        const auto p = pointOf(i);
        return geometry.bucketAt(p.layer, boxOf(i).start, p.phi, secondCoordinate<Det>(p.layer, p.r, p.z));
      },
      [&](std::uint32_t i, std::uint32_t row) {
        const auto p = pointOf(i);
        const auto box = boxOf(i);
        const auto variance = varianceOf(i);
        columns.timePS[row] = box.start;
        columns.widthPS[row] = box.width;
        columns.clusterIndex[row] = i;
        columns.x[row] = p.x;
        columns.y[row] = p.y;
        columns.z[row] = p.z;
        columns.r[row] = p.r;
        columns.phi[row] = p.phi;
        columns.varZ[row] = variance.z;
        columns.varR[row] = variance.r;
        columns.varRPhi[row] = variance.rPhi;
        fillLocal(columns, i, row);
      });
    frame = std::make_unique<TimeFrame<Det>>(measurementView(columns), geometry, std::span<const std::uint32_t>{offsets}); // NOLINT(cppcoreguidelines-prefer-member-initializer): of the rows placed above
  }

  /// The row input \a logical was placed in.
  [[nodiscard]] std::uint32_t row(std::uint32_t logical) const { return static_cast<std::uint32_t>(std::ranges::find(columns.clusterIndex, logical) - columns.clusterIndex.begin()); }

  GridGeometry<Det> geometry;
  std::vector<std::uint32_t> offsets;
  MeasurementStore columns;
  std::unique_ptr<TimeFrame<Det>> frame;
};

/// Iteration \a iteration of \a tracker over \a slice alone
/// (`Tracker::runSlice`), with the frame's bounds and the windows of
/// \a vertices as `planTimeframe` plans them, the slice planned as it plans
/// its slices.
template <typename Tracker, DetectorLayout Det>
[[nodiscard]] auto runSlice(Tracker& tracker, std::uint32_t iteration, const TimeFrame<Det>& frame, const typename TimeFrame<Det>::TimeSlice& slice, std::span<const SeedingVertex> vertices)
{
  const auto plan = tracker.planTimeframe(frame, frameBounds(frame), vertices, frame.grid().geometry().blockCount());
  const auto slicePlan = planSlice(frame, slice, seedingReach(frameBounds(frame), frame.grid().geometry(), std::span<const IterationParameters<Det>>{plan.parameters}).gatePS);
  return tracker.runSlice(iteration, frame, plan, slicePlan, vertices, plan.vertexWindows[iteration]);
}

} // namespace o2::gtrk::test

#endif // GTRK_TEST_GRIDTESTSUPPORT_H_

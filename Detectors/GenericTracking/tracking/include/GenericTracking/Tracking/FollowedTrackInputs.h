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

/// \file FollowedTrackInputs.h
/// \brief What a trained score reads of a track after the follow: its fit, its
///        distance to the beam line, and on each layer its cluster's size
///        beside the direction it is crossed in and whether the follow added
///        it.

#ifndef GTRK_TRACKING_FOLLOWEDTRACKINPUTS_H_
#define GTRK_TRACKING_FOLLOWEDTRACKINPUTS_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackRefit.h"
#include "GenericTracking/Tracking/TrackSelectionInputs.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

#include "GPUCommonMath.h"

#include <cstdint>

namespace o2::gtrk
{

/// A track's inputs in the model's order, as they are: the model takes the
/// logarithms, centres and scales.
enum FollowedTrackInput : std::uint8_t {
  kFollowedChi2PerDof,        ///< the inward pass's
  kFollowedOutwardChi2PerDof, ///< the outward pass's
  kFollowedPt,                ///< [GeV]
  kFollowedRelErrQOverP,
  kFollowedImpact, ///< its helix's transverse distance to the beam line, without its sign [cm]
  kFollowedWidth,  ///< its time box's width [ps]
  kFollowedCount,
  kFollowedKinks,
  kFollowedAbsEta,
  kFollowedFirstLayer ///< from here `FollowedTrackLayerInput`'s, each one for every layer
};

/// What the model reads of each layer; all 0 on a layer without a row.
enum FollowedTrackLayerInput : std::uint8_t {
  kFollowedRoadRow,    ///< 1 with a row of the road there
  kFollowedAddedRow,   ///< 1 with a row the follow added there
  kFollowedRowSpan,    ///< the row's cluster's span in pixel rows
  kFollowedColumnSpan, ///< and in columns
  kFollowedAlongLoc0,  ///< `track_selection::Crossing`'s
  kFollowedAlongLoc1,
  kNFollowedLayerInputs
};

template <DetectorLayout Det>
inline constexpr std::uint32_t kNFollowedTrackInputs = kFollowedFirstLayer + (kNFollowedLayerInputs * static_cast<std::uint32_t>(Detector<Det>::nLayers));

namespace followed_track
{

/// The transverse distance to the z axis of a helix at (\a x, \a y) with
/// direction \a phi and \a curvature. With r the position, B = r.dot(leftNormal):
/// d0 = (kappa r^2 + 2 B) / (1 + sqrt(1 + 2 kappa B + kappa^2 r^2)), which
/// holds at zero curvature too.
[[nodiscard]] GPUhdi() Scalar distanceToAxis(Scalar x, Scalar y, Scalar phi, Scalar curvature)
{
  using o2::gpu::CAMath;
  Scalar sinPhi = 0.F;
  Scalar cosPhi = 0.F;
  sincosOf(phi, sinPhi, cosPhi);
  const Scalar across = (-x * sinPhi) + (y * cosPhi);
  const Scalar squared = (x * x) + (y * y);
  return CAMath::Abs((curvature * squared) + (2.F * across)) / (1.F + CAMath::Sqrt(CAMath::Max(1.F + (2.F * curvature * across) + (curvature * curvature * squared), 0.F)));
}

/// The inputs of track \a track of \a tracks into \a inputs.
template <DetectorLayout Det, typename Tracks>
GPUhdi() void fillInputs(const Tracks& tracks, std::uint32_t track, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, float* inputs)
{
  using o2::gpu::CAMath;
  constexpr auto kLayers = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  const std::uint32_t count = tracks.count[track];
  const auto& state = tracks.state[track];
  const auto* rows = tracks.clusters[track].index;
  const auto& measurements = frame.measurements();
  const Scalar absQOverP = CAMath::Abs(state.qOverP());
  Scalar sinTheta = 0.F;
  Scalar cosTheta = 0.F;
  sincosOf(state.theta(), sinTheta, cosTheta);
  const auto dof = static_cast<Scalar>(CAMath::Max(static_cast<std::int32_t>(tracks.ndf[track]), 1));
  inputs[kFollowedChi2PerDof] = tracks.chi2[track] / dof;
  inputs[kFollowedOutwardChi2PerDof] = tracks.outwardChi2[track] / dof;
  inputs[kFollowedPt] = absQOverP > 0.F ? CAMath::Abs(sinTheta) / absQOverP : 0.F;
  inputs[kFollowedRelErrQOverP] = absQOverP > 0.F ? CAMath::Sqrt(CAMath::Max(state.variance(kQOverP), 0.F)) / absQOverP : 0.F;
  inputs[kFollowedImpact] = distanceToAxis(measurements.x[rows[0]], measurements.y[rows[0]], state.phi(), propagator.curvature(state.qOverP(), sinTheta));
  inputs[kFollowedWidth] = static_cast<float>(tracks.widthPS[track]);
  inputs[kFollowedCount] = static_cast<float>(count);
  inputs[kFollowedKinks] = static_cast<float>(tracks.kinks[track]);
  inputs[kFollowedAbsEta] = logOf((1.F + CAMath::Abs(cosTheta)) / CAMath::Abs(sinTheta));
  for (std::uint32_t input = kFollowedFirstLayer; input < kNFollowedTrackInputs<Det>; ++input) {
    inputs[input] = 0.F;
  }
  // The outward rows are the track's last, the inward ones its first.
  const std::uint32_t road = tracks.addedInward[track];
  const std::uint32_t roadEnd = count - tracks.addedOutward[track];
  for (std::uint32_t position = 0; position < count; ++position) {
    const std::uint32_t row = rows[position];
    const auto crossing = track_selection::crossingAt<Det>(rows, count, position, measurements, geometry);
    const auto layer = static_cast<std::uint32_t>(geometry.surface(measurements.surface[row]).layer);
    const auto at = [layer](std::uint32_t input) { return kFollowedFirstLayer + (input * kLayers) + layer; };
    inputs[at(position >= road && position < roadEnd ? kFollowedRoadRow : kFollowedAddedRow)] = 1.F;
    inputs[at(kFollowedRowSpan)] = static_cast<float>(measurementRowSpan(measurements.spans[row]));
    inputs[at(kFollowedColumnSpan)] = static_cast<float>(measurementColumnSpan(measurements.spans[row]));
    inputs[at(kFollowedAlongLoc0)] = crossing.loc0;
    inputs[at(kFollowedAlongLoc1)] = crossing.loc1;
  }
}

/// What a trained score reads (`FollowedTrackInput`) of the \a count rows
/// \a rows with \a fit as a track of its own, its first \a inward and last
/// \a outward rows the follow's, into \a inputs.
template <DetectorLayout Det>
GPUhdi() void versionInputs(const TrackFitResult& fit, const ClusterList<maxChainLayers<Det>>& rows, std::uint32_t count, std::uint32_t outward, std::uint32_t inward, const TimeEstPS& box, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, float* inputs)
{
  using Track = TrackOf<maxChainLayers<Det>>;
  typename Track::template RecordT<memlayout::value> record{};
  const ColumnsView<Track::template RecordT> one{typename Track::template RecordT<memlayout::pointer>{
    .state = &record.state,
    .outwardState = &record.outwardState,
    .timePS = &record.timePS,
    .widthPS = &record.widthPS,
    .chi2 = &record.chi2,
    .outwardChi2 = &record.outwardChi2,
    .ndf = &record.ndf,
    .status = &record.status,
    .clusters = &record.clusters,
    .count = &record.count,
    .iteration = &record.iteration,
    .addedOutward = &record.addedOutward,
    .addedInward = &record.addedInward,
    .kinks = &record.kinks,
    .kinkCluster = &record.kinkCluster,
  }};
  writeFit(one, 0U, fit, rows, static_cast<std::uint8_t>(count), box);
  record.addedOutward = static_cast<std::uint8_t>(outward);
  record.addedInward = static_cast<std::uint8_t>(inward);
  fillInputs<Det>(one, 0U, frame, geometry, propagator, inputs);
}

} // namespace followed_track

} // namespace o2::gtrk

#endif // GTRK_TRACKING_FOLLOWEDTRACKINPUTS_H_

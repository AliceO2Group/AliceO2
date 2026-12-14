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

/// \file TripletWindow.h
/// \brief The dip-angle window of a first tracklet on one of its middle
///        measurement's out-links: which second tracklets the triplet stage
///        takes as candidates, for every stage that must find the same ones.
///
/// What decides a window's edges is in three functions never inlined on a
/// device (`tripletWindowMaterial`, `tripletWindowTerms`,
/// `tripletWindowEdges`). Several kernels need the same window -- the triplet
/// stage's flat run counts its candidates in one and lists them in another,
/// the tracklet stage tests its tracklets' continuations in others -- and
/// inlined into each a compiler may contract and round the edges apart;
/// compiled alone they are the same code in all.

#ifndef GTRK_TRACKING_TRIPLETWINDOW_H_
#define GTRK_TRACKING_TRIPLETWINDOW_H_

#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TripletCut.h"
#include "GenericTracking/Tracking/TripletFit.h"

#include "GPUCommonAlgorithmCore.h"
#include "GPUCommonDef.h"

#include <cstdint>

namespace o2::gtrk
{

/// A dip-angle window [low, high].
struct DipWindow {
  Scalar low = 0.F;
  Scalar high = 0.F;
};

/// The material of the first tracklet `first -> middle` on \a link
/// (`firstTripletMaterial`), and where it puts the middle.
template <DetectorLayout Det>
[[nodiscard]] GPUhdnii() TripletMaterial tripletWindowMaterial(const IterationParameters<Det>& parameters, std::uint32_t link, const PairPoint& first, const PairPoint& middle, std::uint32_t& middlePhi, Scalar& middleSecond)
{
  return firstTripletMaterial(*parameters.material, link, first, middle, middlePhi, middleSecond);
}

/// The first tracklet's part of its windows (`tripletFirstTerms`), once for
/// every out-link of the middle.
template <DetectorLayout Det>
[[nodiscard]] GPUhdnii() TripletFirstTerms<Det> tripletWindowTerms(const IterationParameters<Det>& parameters, const TripletMaterial& material, std::uint32_t middlePhi, Scalar middleSecond, const PairPoint& first, const PairPoint& middle)
{
  return tripletFirstTerms(parameters, material, middlePhi, middleSecond, first, middle);
}

/// The window on \a secondLink about the first tracklet's dip \a lambda: less
/// and plus `tripletLambdaHalfWidth` with the target layer's \a targetBounds.
template <DetectorLayout Det>
[[nodiscard]] GPUhdnii() DipWindow tripletWindowEdges(const IterationParameters<Det>& parameters, const TripletFirstTerms<Det>& terms, std::uint32_t secondLink, Scalar lambda, const TripletTargetBounds* targetBounds)
{
  const Scalar halfWidth = tripletLambdaHalfWidth(parameters, secondLink, terms, targetBounds[parameters.linkTargets[secondLink]]);
  return {.low = lambda - halfWidth, .high = lambda + halfWidth};
}

/// Where a window's tracklets are: from `begin` on, below `end`, while their
/// dip is at most `high`.
struct TripletWindowScan {
  StageRows::Index begin = 0U;
  StageRows::Index end = 0U;
  Scalar high = 0.F;
};

/// The tracklets of one source's range [\a first, \a last), in the sort's
/// order (TrackletSort.h), that are on \a link and in the window \a edgesOf()
/// gives, called only where the link has tracklets. The end of the window is
/// left to the caller's walk: cheaper than a search on the host, the same on a
/// device, and a caller that looks for one tracklet stops there.
template <typename Tracklets, typename EdgesOf>
[[nodiscard]] GPUhdi() GPUAlwaysInline() TripletWindowScan tripletWindowScan(const Tracklets& tracklets, StageRows::Index first, StageRows::Index last, std::uint32_t link, const EdgesOf& edgesOf)
{
  using Index = StageRows::Index;
  const Index linkBegin = o2::gpu::CAAlgo::partitionPoint(first, last - first, [&](Index tracklet) { return tracklets.link[tracklet] < link; });
  const Index linkEnd = o2::gpu::CAAlgo::partitionPoint(linkBegin, last - linkBegin, [&](Index tracklet) { return tracklets.link[tracklet] <= link; });
  if (linkBegin == linkEnd) {
    return {};
  }
  const DipWindow edges = edgesOf();
  return {
    .begin = o2::gpu::CAAlgo::partitionPoint(linkBegin, linkEnd - linkBegin, [&](Index tracklet) { return tracklets.lambda[tracklet] < edges.low; }),
    .end = linkEnd,
    .high = edges.high,
  };
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRIPLETWINDOW_H_

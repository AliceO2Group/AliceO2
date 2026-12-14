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

/// \file RowRate.h
/// \brief The rate of every row of the last run's tracks (--row-rate): the
///        follow trim's evidence -- the row's Gaussian density under a
///        prediction without it, its size ratio, its layer's density of rows
///        in the track's time box -- and the rate rule's verdict on it
///        (`follow::unlikelyRow`), from each side of the track, against the
///        truth.

#ifndef GTRK_STUDY_TOOLS_ROWRATE_H_
#define GTRK_STUDY_TOOLS_ROWRATE_H_

#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/ShapeLikelihood.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TrackStore.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Study/TrackComparison.h"
#include "GenericTracking/Study/TrackingInput.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace o2::gtrk::study
{

/// Each pass's filtered states of a fit, by measurement: what the outward pass
/// holds after each row (the rows before it and itself), and the inward one.
struct PassStates {
  struct Entry {
    bool set = false;
    BoundParameters state;
    CovarianceFactors factors;
  };
  mutable std::vector<Entry> outward;
  mutable std::vector<Entry> inward;
  void operator()(PropagationDirection /*direction*/, std::int32_t /*index*/, Scalar /*chi2*/) const {}
  void state(PropagationDirection direction, std::int32_t index, const BoundParameters& state, const CovarianceFactors& factors) const
  {
    auto& entries = direction == PropagationDirection::kForward ? outward : inward;
    entries[static_cast<std::uint32_t>(index)] = {.set = true, .state = state, .factors = factors};
  }
};

/// For every track of \a store whose iteration is at least \a fromIteration,
/// every row: from the outward pass's state on the row before it (the rows
/// before it only) and from the inward pass's state on the row after it (the
/// rows after it only), the follow's evidence of the row (`rowEvidence`,
/// every row free), its size ratio (`logSizeRatioAlong` along the update's
/// direction) and its layer's density in the track's time box without it
/// (`layerDensity`), whether the rate rule finds it unlikely
/// (`follow::unlikelyRow`, where it passes the gate), with the row's truth --
/// the track's majority particle's own row, noise, or another particle's -- as
/// CSV into \a path. The tracks in parallel on \a arena.
template <DetectorLayout Det, typename ParametersOf>
void writeRowRate(const std::string& path, const TrackStore<Det>& store, const TrackingTruth& truth, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, ParametersOf parametersOf, std::uint32_t fromIteration, detail::TaskArena& arena)
{
  constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  constexpr auto kLayers = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  auto out = openOutput(path);
  out << "track,iteration,good,count,position,part,layer,truth,rowSpan,colSpan,"
         "outWindow,outFound,outChi2,outDet,outSize,outRho,outPassing,outUnlikely,"
         "inWindow,inFound,inChi2,inDet,inSize,inRho,inPassing,inUnlikely\n";
  // What the stages read: the sensors' cells, the layers' widest boxes, every
  // row free, the layers' rows in time with their areas.
  const SensorCells<Det> cells(geometry);
  const auto widths = frameBounds(frame).widthPS;
  const std::vector<std::uint8_t> used(frame.size(), 0U);
  std::vector<std::uint32_t> offsets(kLayers + 1U);
  std::vector<std::uint32_t> lower(frame.size());
  std::vector<std::uint32_t> upper(frame.size());
  follow::fillLayerOccupancy(frame, geometry, std::span{offsets}, std::span{lower}, std::span{upper}, [](std::uint32_t count, const auto& body) {
    for (std::uint32_t layer = 0; layer < count; ++layer) {
      body(layer);
    }
  });
  const auto areas = follow::layerAreas(geometry);
  const follow::LayerOccupancy occupancy{.offsets = offsets.data(), .lower = lower.data(), .upper = upper.data(), .area = areas.data()};
  const auto view = store.tracks().view();
  const auto rows = trackRows(store);
  const auto measurements = frame.measurements();
  const auto count = static_cast<std::uint32_t>(rows.size());
  std::vector<std::string> text(count);
  const auto work = [&](std::uint32_t begin, std::uint32_t end) {
    for (std::uint32_t track = begin; track < end; ++track) {
      const std::uint32_t iteration = view.iteration[track];
      const auto& own = rows[track];
      const auto n = static_cast<std::uint32_t>(own.size());
      if (iteration < fromIteration || n < 3U || n > kMaxClusters) {
        continue;
      }
      const auto& parameters = parametersOf(iteration);
      const auto majority = majorityParticle(truth.rows, own);
      const bool good = goodParticle(truth.rows, own) != kNoTrackParticle;
      PassStates states;
      states.outward.assign(n, {});
      states.inward.assign(n, {});
      std::array<std::uint32_t, kMaxClusters> chain{};
      std::copy(own.begin(), own.end(), chain.begin());
      static_cast<void>(fitMeasurements(propagator, geometry, detail::LinkSteps{}, RowChain<Det>{.frame = &frame, .rows = chain.data()}, static_cast<std::int32_t>(n), kinkBudget(parameters), states));
      const std::uint32_t addedIn = view.addedInward[track];
      const std::uint32_t addedOut = view.addedOutward[track];
      withBools(
        [&]<bool BeamLine, bool Shape>(std::bool_constant<BeamLine>, std::bool_constant<Shape>) {
          const FollowStage<Det, BeamLine, Shape> stage{&parameters, &frame, &geometry, propagator, typename FollowStage<Det, BeamLine, Shape>::TrackView{}, used.data(), widths.data(), cells.view(), nullptr, true, 0U};
          for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t row = own[i];
            const LayerID layer = geometry.surface(measurements.surface[row]).layer;
            // The track's time box without the row.
            std::optional<TimeEstPS> box;
            for (std::uint32_t j = 0; j < n; ++j) {
              if (j != i) {
                const auto at = timeBoxAt(measurements, own[j]);
                if (box) {
                  *box += at;
                } else {
                  box = at;
                }
              }
            }
            const auto& at = truth.rows[row];
            const std::int32_t kind = at.count == 0U ? 1 : (majority.particle != kNoTrackParticle && at.carries(majority.particle) ? 0 : 2);
            const std::uint32_t part = i < addedIn ? 1U : (i >= n - addedOut ? 2U : 0U);
            const auto spans = measurements.spans[row];
            std::string line = std::format("{},{},{},{},{},{},{},{},{},{}", track, iteration, good ? 1 : 0, n, i, part, static_cast<std::int32_t>(layer), kind, measurementRowSpan(spans), measurementColumnSpan(spans));
            const auto side = [&](const PassStates::Entry* from, PropagationDirection direction) {
              if (from == nullptr || !from->set) {
                line += ",-1,0,0,0,0,0,0,0";
                return;
              }
              const auto evidence = stage.rowEvidence(from->state, from->factors, layer, *box, direction, row);
              Scalar size = 0.F;
              if (evidence.found && frame.shapes() != nullptr) {
                Scalar dir[3]{};
                unitDirectionOf(evidence.phi, evidence.theta, dir);
                size = logSizeRatioAlong<Det>(*frame.shapes(), geometry, measurements, row, layer, dir);
              }
              const Scalar rho = evidence.window ? follow::layerDensity(occupancy, layer, evidence.box) : 0.F;
              const bool unlikely = evidence.found && follow::unlikelyRow(frame, geometry, row, layer, evidence.chi2, evidence.determinant, evidence.phi, evidence.theta, rho);
              line += std::format(",{},{},{:.5g},{:.5g},{:.5g},{:.5g},{},{:d}", evidence.window ? 1 : 0, evidence.found ? 1 : 0, static_cast<double>(evidence.chi2), static_cast<double>(evidence.determinant), static_cast<double>(size), static_cast<double>(rho), evidence.passing, unlikely);
            };
            side(i > 0U ? &states.outward[i - 1U] : nullptr, PropagationDirection::kForward);
            side(i + 1U < n ? &states.inward[i + 1U] : nullptr, PropagationDirection::kBackward);
            text[track] += line + '\n';
          }
        },
        parameters.beamConstraint, parameters.shapeTest);
    }
  };
  detail::parallelFor(arena, 0U, count, 64U, work);
  for (const auto& lines : text) {
    out << lines;
  }
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_TOOLS_ROWRATE_H_

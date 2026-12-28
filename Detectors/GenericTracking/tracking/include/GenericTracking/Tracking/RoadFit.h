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

/// \file RoadFit.h
/// \brief The road fit's per-road function and the selection record it
///        emits.

#ifndef GTRK_TRACKING_ROADFIT_H_
#define GTRK_TRACKING_ROADFIT_H_

#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/RoadCount.h"
#include "GenericTracking/Tracking/ShapeLikelihood.h"
#include "GenericTracking/Tracking/StageOutput.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/Triplet.h"
#include "GenericTracking/Tracking/WorkCounters.h"

#include "GPUCommonMath.h"

#include <memlayout/wrapper.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace o2::gtrk
{

/// A road's measurement rows, innermost first; the slots past its count hold
/// `kNoCluster`. \a K is the detector's longest chain. Rows are
/// timeframe-global and unique like cluster indices, and what the used mask
/// indexes; cluster indices are read only for the accepted tracks' output.
template <std::size_t K>
struct ClusterList {
  static constexpr std::uint32_t kNoCluster = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t index[K];
};

/// What the global selection needs of a road: its clusters' rows, in
/// road order -- a function of the set, the link table being acyclic -- and
/// its chi2; and the outward pass's end state, which the refit of a selected
/// road takes instead of running that pass again, and runs only the inward one.
/// An element's proxy holds references, as a measurement's (Measurement.h).
// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
template <std::size_t K>
struct TrackSelectionRecordOf {
  template <template <class> class C>
  struct RecordT {
    // NOLINTNEXTLINE(readability-identifier-naming): the columns are named after the fields
    MEMLAYOUT_APPLY(RecordT, clusters, count, chi2, score, kinks, allowance, outwardState)
    C<ClusterList<K>> clusters;
    C<std::uint8_t> count; ///< clusters on the road
    C<Scalar> chi2;        ///< the outward pass's, over all of them: spatial alone
    /// What the selection ranks by: `chi2` less twice the log of how much
    /// likelier the cluster sizes are for the road (`passesSizes`), plus the
    /// beam line's chi2 where the iteration asks for it; negative where the
    /// sizes are much likelier.
    C<Scalar> score;
    C<std::uint8_t> kinks;           ///< the directions the outward pass freed
    C<std::uint8_t> allowance;       ///< 1 where its last step took the kink allowance
    C<BoundTrackState> outwardState; ///< the outward pass's, on the outermost surface
  };
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

/// A road's measurements by their rows in the frame's columns: the fit reads
/// one when it needs it instead of copying the road's worth into the element.
template <DetectorLayout Det>
struct RowChain {
  const TimeFrame<Det>* frame = nullptr;
  const std::uint32_t* rows = nullptr;

  [[nodiscard]] GPUhdi() GPUAlwaysInline() Measurement operator[](std::int32_t i) const { return measurementAt(frame->measurements(), rows[i]); }
};

/// Whether \a state's pT reaches \a floor [GeV], as |sin theta| >= floor |q/p|
/// (no division); a state with a NaN fails.
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool reachesPt(const BoundParameters& state, Scalar floor)
{
  return o2::gpu::CAMath::Abs(sinOf(state.theta())) >= floor * o2::gpu::CAMath::Abs(state.qOverP());
}

/// Whether \a state, a fit of \a count clusters, is at or above the
/// iteration's pT floor for that count.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool clearsPtFloor(const IterationParameters<Det>& parameters, std::uint32_t count, const BoundTrackState& state)
{
  const Scalar floor = parameters.minPtByClusters[count];
  return !(floor > 0.F) || reachesPt(state, floor);
}

/// Whether a road of \a count clusters the fit accepted clears the
/// iteration's pT floor, at its outermost measurement. The floors are the
/// final track's: a road is one only where the
/// iteration does not follow; where it does, they act after the follow
/// (`keptAfterFollow`) and every road clears them here. O2 applies its
/// floor at the innermost, after the inward pass; between the two only the
/// energy lost in the road's own layers differs.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool clearsPtFloor(const IterationParameters<Det>& parameters, std::uint32_t count, const RoadFitResult& fit)
{
  return parameters.follow || clearsPtFloor(parameters, count, fit.state);
}

/// Whether the iteration drops tracks after the follow: it has a length
/// after the follow, or it follows and has a pT floor.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool dropsAfterFollow(const IterationParameters<Det>& parameters)
{
  bool floors = false;
  for (const auto floor : parameters.minPtByClusters) {
    floors = floors || floor > 0.F;
  }
  return parameters.minClustersAfterFollow != 0U || (parameters.follow && floors);
}

/// Whether a track of \a count clusters, \a state its refit as the follow
/// left it, stays after the follow: at least the iteration's length after
/// it, and, where the iteration follows, at or above its pT floor for that
/// count.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool keptAfterFollow(const IterationParameters<Det>& parameters, std::uint32_t count, const BoundTrackState& state)
{
  return count >= parameters.minClustersAfterFollow && (!parameters.follow || clearsPtFloor(parameters, count, state));
}

/// Whether \a fit, a track refitted after its follow, passes the road's
/// chi2 cut (`Refit`, `TrimAmbiguous`).
template <DetectorLayout Det, typename Fit>
[[nodiscard]] GPUhdi() GPUAlwaysInline() bool passesRoadChi2(const IterationParameters<Det>& parameters, const Fit& fit)
{
  return fit.status == PropagationStatus::kOk && fit.chi2 <= parameters.roadChi2MaxByNdf[fit.ndf];
}

/// \a start updated with the beam line's \a prediction into \a state
/// (`updateWithBeamLine`); where the iteration has a kink allowance and the
/// nominal update is above its gate, \a start's update with the scattering
/// inside scaled by it instead. The update \a state holds.
template <DetectorLayout Det>
[[nodiscard]] GPUdi() BeamLineUpdate updateWithBeamLineAllowance(const IterationParameters<Det>& parameters, const BeamLinePrediction& prediction, const BoundTrackState& start, BoundTrackState& state)
{
  state = start;
  auto update = updateWithBeamLine(parameters, prediction, state);
  if (update.ok && !(update.chi2 <= parameters.beamChi2Max) && parameters.kinkScale2 > 1.F) {
    state = start;
    update = updateWithBeamLine(parameters, prediction, state, parameters.kinkScale2);
  }
  return update;
}

/// The beam-line test of a road the fit accepted: its inward pass, as the
/// refit runs it from \a outwardState, and the update of the inward state
/// with the beam line, with the kink allowance
/// (`updateWithBeamLineAllowance`). False if either fails or the update is
/// above the iteration's gate; \a chi2 is the update's.
template <DetectorLayout Det>
[[nodiscard]] GPUdi() bool clearsBeamLine(const Propagator& propagator, const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const std::uint32_t* rows, std::uint32_t count, const BoundTrackState& outwardState, Scalar& chi2)
{
  const auto inward = fitInward<Scalar>(propagator, geometry, detail::LinkSteps{}, RowChain<Det>{.frame = &frame, .rows = rows}, static_cast<std::int32_t>(count), outwardState, kinkBudget(parameters));
  if (inward.status != PropagationStatus::kOk) {
    return false;
  }
  const auto prediction = predictBeamLine(propagator, parameters, geometry.planeOf(inward.state), pairPointAt(frame.measurements(), rows[0]), inward.state);
  BoundTrackState state;
  const auto update = updateWithBeamLineAllowance(parameters, prediction, inward.state, state);
  chi2 = update.chi2;
  return update.ok && update.chi2 <= parameters.beamChi2Max;
}

/// A road's measurement rows from the graph: the walk to its triplets, and
/// their clusters, innermost first. What the road fit reads of a road: the
/// host fits a road where it captures it (`RoadFitStage`), the device every
/// slice's captured roads of an iteration at once.
template <DetectorLayout Det>
class RoadRows
{
 public:
  using Index = StageRows::Index;
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;

  RoadRows(TrackletConstView tracklets, TripletConstView triplets, const RoadWalk& walk) : mTracklets(tracklets), mTriplets(triplets), mWalk(walk) {}

  /// Road \a road's rows into \a rows, which holds `kMaxClusters`; their
  /// count.
  GPUhdi() std::uint32_t capture(Index road, std::uint32_t* rows) const
  {
    Index triplets[kMaxClusters - 2U];
    const std::uint32_t length = mWalk(road, triplets);
    const Index first = mTriplets.first[triplets[0]];
    rows[0] = mTracklets.source[first];
    rows[1] = mTracklets.target[first];
    for (std::uint32_t i = 0; i < length; ++i) {
      rows[i + 2U] = mTracklets.target[mTriplets.second[triplets[i]]];
    }
    return length + 2U;
  }

 private:
  TrackletConstView mTracklets;
  TripletConstView mTriplets;
  RoadWalk mWalk;
};

/// The fit of one road by its rows (`RoadRows`): drop it if its boxes share
/// no time (with widened boxes a road can drift a frame per neighbour), fit
/// its measurements with the outward pass, and emit its selection record if
/// the chi2 is within the iteration's bound for its cluster count and its pT
/// at or above its floor. Everything in the element has a size fixed by
/// `maxChainLayers<Det>`. With \a BeamLine, for an iteration with
/// `beamConstraint`, a road must also clear the beam line
/// (`clearsBeamLine`), and its record's chi2 takes the update's. With
/// \a LastStepAllowance, for an iteration with a kink allowance, the fit's
/// last step takes it (`fitOutward`, against the road-end fakes): the host
/// and the device trackers instantiate it for such an iteration. A road the
/// fit refuses -- no common time, the fit, the floor, the beam line -- is
/// tried again without its innermost cluster, then without two, down to the
/// iteration's `innerTrim` of them and its shortest road (`minRoadStartLevel`),
/// and the first the fit takes is the road's record (a decay daughter's chain
/// walked on below it into a triplet of another's cluster). With \a Size, for
/// an iteration with `roadSize`, the rows' cluster spans join the chi2 after
/// the floor:
/// -2 log of each row's size ratio (`logSizeRatioAlong`, the frame's
/// shares; nothing without them), the row crossed along the chord between
/// its neighbours (its one neighbour at the road's ends), the sum held to
/// the road's cut at its degrees of freedom and carried into the record's
/// chi2. A sum of size ratios is no chi2: under the position's cut it
/// refuses roads of untypical own clusters as well as those holding noise,
/// so it serves the passes whose roads take noise most (an outer pass on the
/// noisiest layers), not every pass.
template <DetectorLayout Det, bool BeamLine, bool LastStepAllowance, bool Size>
class RoadRowsFit
{
 public:
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using Record = memlayout::Wrapper<TrackSelectionRecordOf<kMaxClusters>::template RecordT, memlayout::value>;

  /// Every argument is only stored: the inputs may be a device's copies.
  RoadRowsFit(const IterationParameters<Det>* parameters, const TimeFrame<Det>* frame, const TrackingGeometry<Det>* geometry, const Propagator& propagator)
    : mParameters(parameters),
      mFrame(frame),
      mGeometry(geometry),
      mPropagator(propagator)
  {
  }

  /// The road of \a count rows \a rows, innermost first: its record, if the
  /// fit takes it, emitted.
  template <typename Emitter>
  GPUhdi() void operator()(const std::uint32_t* rows, std::uint32_t count, Emitter& emitter) const
  {
    const std::uint32_t shortest = mParameters->minRoadStartLevel + 2U;
    const std::uint32_t trims = count > shortest ? o2::gpu::CAMath::Min(std::uint32_t{mParameters->innerTrim}, count - shortest) : 0U;
    for (std::uint32_t dropped = 0; dropped <= trims; ++dropped) {
      if (dropped != 0U) {
        countWork(WorkCounter::kRoadTrimFits);
      }
      if (fitRows(rows + dropped, count - dropped, emitter)) {
        if (dropped != 0U) {
          countWork(WorkCounter::kRoadTrimAccepted);
        }
        return;
      }
    }
  }

 private:
  /// The road of \a count rows \a rows, innermost first: dropped if its
  /// boxes share no time, else fitted with the outward pass, tested against
  /// its floor and, with \a BeamLine, the beam line, and its record emitted.
  /// Whether it was.
  template <typename Emitter>
  GPUhdi() GPUAlwaysInline() bool fitRows(const std::uint32_t* rows, std::uint32_t count, Emitter& emitter) const
  {
    const auto columns = mFrame->measurements();
    TimeEstPS common;
    if (!commonTimeBox(columns, rows, count, common)) {
      countWork(WorkCounter::kRoadTime);
      return false;
    }
    const auto fit = fitRoad<LastStepAllowance>(*mParameters, mPropagator, *mGeometry, detail::LinkSteps{}, RowChain<Det>{.frame = mFrame, .rows = rows}, static_cast<std::int32_t>(count));
    countWork(WorkCounter::kRoadFits);
    if (fit.status != RoadFitStatus::kAccepted) {
      return false;
    }
    if (!clearsPtFloor(*mParameters, count, fit)) {
      countWork(WorkCounter::kRoadFloor);
      return false;
    }
    Scalar score = fit.chi2;
    if (!passesSizes(score, columns, rows, count, fit)) {
      return false;
    }
    if constexpr (BeamLine) {
      Scalar beamChi2 = 0.F;
      if (!clearsBeamLine(mPropagator, *mParameters, *mFrame, *mGeometry, rows, count, fit.state, beamChi2)) {
        countWork(WorkCounter::kRoadBeam);
        return false;
      }
      score += beamChi2;
    }
    emitRecord(emitter, rows, count, fit, score);
    return true;
  }

  /// With \a Size and the frame's shares, \a chi2 less, row by row, twice
  /// the log of how much more likely each row's cluster spans in \a columns
  /// are for the road's direction there than for a row of its layer
  /// (`logSizeRatioAlong`), and whether that chi2 still passes the road's cut
  /// for \a fit's degrees of freedom -- its spatial ones, two fewer per freed
  /// direction, none fewer for the kink allowance -- (counted where not), and
  /// is finite. True and \a chi2 as it was without them.
  template <typename Columns>
  GPUhdi() GPUAlwaysInline() bool passesSizes(Scalar& chi2, const Columns& columns, const std::uint32_t* rows, std::uint32_t count, const RoadFitResult& fit) const
  {
    if constexpr (Size) {
      if (mFrame->shapes() != nullptr) {
        for (std::uint32_t i = 0; i < count; ++i) {
          const std::uint32_t from = i == 0U ? 0U : i - 1U;
          const std::uint32_t to = i + 1U == count ? i : i + 1U;
          const Scalar direction[3]{columns.x[rows[to]] - columns.x[rows[from]], columns.y[rows[to]] - columns.y[rows[from]], columns.z[rows[to]] - columns.z[rows[from]]};
          chi2 -= 2.F * logSizeRatioAlong<Det>(*mFrame->shapes(), *mGeometry, columns, rows[i], mGeometry->surface(columns.surface[rows[i]]).layer, direction);
        }
        const std::int32_t ndf = fit.chainNdf - (2 * static_cast<std::int32_t>(fit.kinks));
        if (!(chi2 <= mParameters->roadChi2MaxByNdf[ndf]) || !isFiniteOf(chi2)) {
          countWork(WorkCounter::kRoadSize);
          return false;
        }
      }
    }
    return true;
  }

  /// The accepted road's record, ranked by \a score.
  template <typename Emitter>
  GPUhdi() GPUAlwaysInline() static void emitRecord(Emitter& emitter, const std::uint32_t* rows, std::uint32_t count, const RoadFitResult& fit, Scalar score)
  {
    countWork(WorkCounter::kRoadAccepted);
    Record record;
    for (std::uint32_t i = 0; i < kMaxClusters; ++i) {
      record.clusters.index[i] = i < count ? rows[i] : ClusterList<kMaxClusters>::kNoCluster;
    }
    record.count = static_cast<std::uint8_t>(count);
    record.chi2 = fit.chi2;
    record.score = score;
    record.kinks = fit.kinks;
    record.allowance = fit.allowance;
    record.outwardState = fit.state;
    emitter.emit(record);
  }

  const IterationParameters<Det>* GPUrestrict() mParameters = nullptr;
  const TimeFrame<Det>* mFrame = nullptr;
  const TrackingGeometry<Det>* mGeometry = nullptr;
  Propagator mPropagator;
};

#ifndef GPUCA_GPUCODE_COMPILEKERNELS // the host stage, not in a kernel unit
/// One element per road, by its index: its rows captured (`RoadRows`) and
/// fitted (`RoadRowsFit`, whose template arguments these are).
template <DetectorLayout Det, bool BeamLine, bool LastStepAllowance, bool Size>
class RoadFitStage
{
 public:
  using Index = StageRows::Index;
  using Fit = RoadRowsFit<Det, BeamLine, LastStepAllowance, Size>;
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  using Record = Fit::Record;

  RoadFitStage(const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, const StageOutput<TrackletT>& tracklets, const StageOutput<TripletT>& triplets, const RoadWalk& walk)
    : mRows(tracklets.view(), triplets.view(), walk),
      mFit(&parameters, &frame, &geometry, propagator)
  {
  }

  template <typename Emitter>
  GPUhdi() void operator()(Index road, Emitter& emitter) const
  {
    std::uint32_t rows[kMaxClusters];
    const std::uint32_t count = mRows.capture(road, rows);
    mFit(rows, count, emitter);
  }

 private:
  RoadRows<Det> mRows;
  Fit mFit;
};
#endif

/// \a body called with the iteration's choices of `RoadRowsFit` and
/// `RoadFitStage`, each a `std::bool_constant`: the beam constraint (the fit
/// also tests the beam line), the kink allowance on the fit's last step
/// (`takesLastStepAllowance`, against the road-end fakes) and the rows'
/// cluster spans weighed (`roadSize`), from \a parameters, host code.
template <DetectorLayout Det, typename Body>
decltype(auto) withRoadFitVariant(const IterationParameters<Det>& parameters, const Body& body)
{
  return withBools(body, parameters.beamConstraint, takesLastStepAllowance(parameters), parameters.roadSize);
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_ROADFIT_H_

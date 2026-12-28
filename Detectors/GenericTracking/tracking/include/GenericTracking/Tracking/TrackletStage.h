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

/// \file TrackletStage.h
/// \brief The tracklet stage's per-source function.

#ifndef GTRK_TRACKING_TRACKLETSTAGE_H_
#define GTRK_TRACKING_TRACKLETSTAGE_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Lanes.h"
#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/DisplacedPair.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LayerRowMap.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/MeasurementGrid.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/Tracklet.h"
#include "GenericTracking/Tracking/WorkCounters.h"

#include "GPUCommonAlgorithmCore.h"
#include "GPUCommonMath.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace o2::gtrk
{

/// Which of a slice's source rows the tracklet stage works on: every core
/// row, and a halo row only if its box starts within the gate
/// (`SliceReach::gatePS`) of the core's: everything a chain the output
/// depends on can reach. The halo itself is whole time blocks,
/// far wider. With no core ranges every source is worked.
struct SourceGate {
  const MeasurementRange* core = nullptr; ///< per layer
  std::int64_t earliestPS = 0;
  std::int64_t latestPS = 0;
};

/// What one slice's tracklet stage is built from besides the timeframe, the
/// vertices and the used mask. The tracker derives it once per slice, so that
/// a device run of a slice uses exactly what the host run did.
/// Host memory throughout; the gate's core
/// ranges point into the slice, which must outlive it.
template <DetectorLayout Det>
struct TrackletInputs {
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const LayerRowMap<Det>* sources = nullptr;
  BlockRange targetBlocks{};
  std::array<std::uint32_t, LayerRowMap<Det>::kLayerCount> maxCandidateWidthPS{};
  SourceGate gate{};
  /// The slice's halo rows on every layer, source or not: what the later
  /// stages' variance bounds cover.
  std::array<MeasurementRange, LayerRowMap<Det>::kLayerCount> halo{};
};

/// Where a tracklet stage's inputs are for a run somewhere else: the same
/// objects copied to a device, each address in that device's memory.
/// `TrackletStage::bind` swaps them in.
template <DetectorLayout Det>
struct TrackletBindings {
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const LayerRowMap<Det>* sources = nullptr;
  const TimeFrame<Det>* frame = nullptr;
  const std::uint8_t* used = nullptr;
  const VertexWindowParameters<Det>* vertexWindows = nullptr;
  const SeedingVertex* vertices = nullptr;    ///< a copy of the vertices the stage reads: the beam line or the list
  const MeasurementRange* gateCore = nullptr; ///< per layer, if the stage is gated
};

/// A displaced iteration's pair test:
/// `displacedPairWithin` with the two points' errors, \a scattering the
/// source's (`sourceScattering`), \a between the material's between the two
/// (`betweenScattering`), the beam line's width (\a vertex, the beam line),
/// the pair cut's curvature bound and sigma, the iteration's impact bound,
/// and a z of the closest approach within the beam spot's reach widened by
/// the iteration's z bound. The tracklet stage's and the stage funnel's one
/// test.
template <DetectorLayout Det>
[[nodiscard]] GPUhdi() GPUAlwaysInline() displaced::DisplacedPairResult displacedPairOf(const IterationParameters<Det>& parameters, const SeedingVertex& vertex, const PairPoint& source, Scalar scattering, const PairPoint& target, Scalar between)
{
  const displaced::PairErrors<Scalar> errors{
    .sourceVarR = source.varR,
    .sourceVarRPhi = source.varRPhi,
    .sourceVarZ = source.varZ,
    .targetVarR = target.varR,
    .targetVarRPhi = target.varRPhi,
    .targetVarZ = target.varZ,
    .sourceScatter = scattering,
    .betweenScatter = between,
    .beamVarTransverse = vertex.varTransverse,
  };
  const Scalar reach = parameters.vertexZReach + parameters.impactZMax;
  return displaced::displacedPairWithin<Scalar>(source.x, source.y, source.z, target.x, target.y, target.z, errors, parameters.pairCut.nSigma, parameters.pairCut.maxCurvature, parameters.impactMax, parameters.vertexZCentre - reach, parameters.vertexZCentre + reach);
}

/// A disc->disc pair's window per source (`IterationSettings::minPGeV`):
/// the target radii and azimuths a track from the beam line through
/// \a source can reach on target disc \a to, in place of the link's window,
/// which holds every source of the disc at once.
///
/// The source's direction from the beam spot's z range bounds the track:
/// tan(theta) >= r_i / (z_i - z_v), so its curvature is at most
/// `cut.maxCurvature` and, with a momentum floor \a minP, at most that
/// momentum's at the smallest sin(theta). A helix from the beam line lands
/// at `r_j = r_i sin(rho u) / sin(u)`, `u = asin(k r_i / 2)`, `rho = (z_j -
/// z_v) / (z_i - z_v)`: at most the straight line's `rho r_i`, at least the
/// landing at the largest curvature that reaches the target before its
/// turn (`rho u <= pi / 2`), and it turns by `(rho - 1) u` in azimuth. Both
/// widen by n sigma of the scattering the pair test takes
/// (`addLongitudinalPairTerms`: the source's \a scattering and the link's
/// \a betweenBound, at pT_min along the source's direction), carried to the
/// momentum the floors admit, and of the two points' resolutions: the
/// source's own, the target layer's from its sensors (`layerResolution`).
/// False where no target radius is left; \a window as it was where the
/// source does not lie beyond the beam spot's reach towards the target.
/// The pair tests keep their pT_min bounds: the floor narrows the window,
/// which is part of the acceptance.
///
/// Out of line on a device: its count and fill kernels each make the
/// query, and the window's cells must be the same in both.
template <DetectorLayout Det>
[[nodiscard]] GPUhdnii() bool discPairWindow(const IterationParameters<Det>& parameters, LayerID to, const PairPoint& source, Scalar scattering, Scalar betweenBound, Scalar varTransverse, CandidateWindow& window)
{
  const auto& cut = parameters.pairCut;
  const auto& span = parameters.layerSpans[to];
  // Mirrored onto +z: the source, the target disc's z extent and the vertex range.
  const Scalar side = source.z < 0.F ? -1.F : 1.F;
  const Scalar zi = side * source.z;
  const Scalar va = side * (parameters.vertexZCentre - parameters.vertexZReach);
  const Scalar vb = side * (parameters.vertexZCentre + parameters.vertexZReach);
  const Scalar vLow = o2::gpu::CAMath::Min(va, vb);
  const Scalar vHigh = o2::gpu::CAMath::Max(va, vb);
  const Scalar ta = side * span.positionMin;
  const Scalar tb = side * span.positionMax;
  const Scalar tLow = o2::gpu::CAMath::Min(ta, tb);
  const Scalar tHigh = o2::gpu::CAMath::Max(ta, tb);
  const Scalar ri = source.r;
  if (!(zi > vHigh) || !(tLow > zi) || !(ri > 0.F)) {
    return true;
  }
  const Scalar rhoLow = (tLow - vLow) / (zi - vLow);
  const Scalar rhoHigh = (tHigh - vHigh) / (zi - vHigh);
  // The largest curvature: pT_min's, and the momentum floor's at the
  // smallest sin(theta), the chord from the farthest vertex.
  Scalar curvature = cut.maxCurvature;
  const Scalar minP = parameters.discWindowMinP;
  if (minP > 0.F) {
    const Scalar sinLow = ri / hypotOf(ri, zi - vLow);
    curvature = o2::gpu::CAMath::Min(curvature, cut.momentumCurvature / (minP * sinLow));
  }
  // A circle from the beam point reaches r_i at the half-turn u = asin(k r_i
  // / 2); the curvatures a track can have and still reach the target before
  // its turn hold u to pi / (2 rho).
  constexpr Scalar kHalfPi = 0.5F * kPi<Scalar>;
  const Scalar turnSource = asinOf(o2::gpu::CAMath::Min(1.F, 0.5F * curvature * ri));
  const Scalar uLow = o2::gpu::CAMath::Min(turnSource, kHalfPi / rhoLow);
  // r_i sin(rho u) / sin(u), and the source's arc r_i u / sin(u), in sinc.
  const Scalar sincLow = sinc(uLow);
  const Scalar landing = ri * rhoLow * sinc(rhoLow * uLow) / sincLow;
  const Scalar straight = rhoHigh * ri;
  const Scalar turn = (rhoHigh - 1.F) * o2::gpu::CAMath::Min(turnSource, kHalfPi / rhoHigh);
  // The scattering at the momentum the floors admit: the pair test's is at
  // p = pT_min g along the source's direction, beta at pT_min.
  Scalar scale = 1.F;
  if (minP > 0.F && cut.maxCurvature > 0.F && cut.maxCurvature < std::numeric_limits<Scalar>::infinity() && cut.momentumCurvature > 0.F) {
    const Scalar ptMin = cut.momentumCurvature / cut.maxCurvature;
    const Scalar slope = (source.z - parameters.vertexZCentre) / ri;
    const Scalar g2 = 1.F + (slope * slope);
    const Scalar ptMin2 = ptMin * ptMin;
    const Scalar taken = ptMin2 * ptMin2 * g2 / (ptMin2 + cut.mass2);
    const Scalar p2 = o2::gpu::CAMath::Max(minP * minP, ptMin2 * g2);
    scale = o2::gpu::CAMath::Min(1.F, taken * (p2 + cut.mass2) / (p2 * p2));
  }
  // The collinearity's variance (`addLongitudinalPairTerms`) at its largest
  // arcs: the scattering, rescaled, and the two points' z, the source's own
  // and the target layer's (its sensors' thickness); a change of D moves the
  // target's r by it over |z_i - z_v|.
  const auto& targetResolution = parameters.layerResolutions[to];
  const Scalar arcSource = ri / sincLow;
  const Scalar arcTarget = rhoHigh * arcSource;
  const Scalar arcGap = arcTarget - arcSource;
  const Scalar dz = tHigh - zi;
  const Scalar leverSource = zi - vLow;
  const Scalar varScattered = scale * (((arcGap * arcGap) + (dz * dz)) * scattering + ((arcSource * arcSource) + (leverSource * leverSource)) * betweenBound);
  const Scalar varDepth = (arcTarget * arcTarget * source.varZ) + (arcSource * arcSource * targetResolution.varNormal);
  const Scalar lever = zi - vHigh;
  // Moved alike in r and along r-phi: the scattering and the beam's width.
  const Scalar varMoved = ((varScattered + varDepth) / (lever * lever)) + (rhoHigh * rhoHigh * varTransverse);
  // Each point's own resolution: the source's measured, carried by rho, the
  // target layer's from its sensors.
  const Scalar varR = varMoved + (rhoHigh * rhoHigh * source.varR) + targetResolution.varSecond;
  const Scalar reach = cut.nSigma * sqrtOf(varR);
  const Scalar low = o2::gpu::CAMath::Max(landing - reach, span.low);
  const Scalar high = o2::gpu::CAMath::Min(straight + reach, span.high);
  if (!(low <= high)) {
    return false;
  }
  window.secondCentre = 0.5F * (low + high);
  window.secondHalfWidth = 0.5F * (high - low);
  const Scalar varPhi = ((varMoved + targetResolution.varRPhi) / (landing * landing)) + (source.varRPhi / (ri * ri));
  window.phiHalfWidth = o2::gpu::CAMath::Min(kPi<Scalar>, turn + (cut.nSigma * sqrtOf(varPhi)));
  return true;
}

/// The walk of `TrackletStage`: each source measurement's queries, one per
/// outgoing link, and their candidates in the grid; and an accepted
/// candidate's record. All of the stage but the candidates' tests, in a type
/// that knows nothing of their choice: a device lists and records the
/// candidates in kernels apart from the tests', which the stages of one walk
/// share.
///
/// Sources, outgoing links and grid candidates are visited in their canonical
/// order.
///
/// With \a BeamLine the walk serves only a beam-line iteration: one vertex,
/// no per-vertex intervals and no fallback past the cache, so neither is
/// compiled.
///
/// With \a DiscWindow, on the beam line only, an iteration with a
/// minimum momentum (`minPGeV`): a disc->disc query takes the source's own window
/// (`discPairWindow`).
template <DetectorLayout Det, std::uint32_t VertexCapacity, bool BeamLine, bool DiscWindow>
class TrackletWalk
{
 public:
  using Index = LayerRowMap<Det>::Index;
  static constexpr std::uint32_t kLayerCount = LayerRowMap<Det>::kLayerCount;
  static_assert(!BeamLine || VertexCapacity == 1U, "the beam line is one vertex");
  static_assert(!DiscWindow || BeamLine, "the disc windows per source are a beam-line iteration's");
  // How many compatible vertices get their own interval. A source with more
  // takes the beam-spot window with every one of them tested; both windows
  // hold every vertex `vertexUsable` admits, so the tracklets do not depend on
  // it.
  static constexpr std::uint32_t kVertexCapacity = VertexCapacity;
  static_assert(kVertexCapacity > 0U);
  static_assert(nLinks<Det> <= std::uint32_t{std::numeric_limits<std::uint16_t>::max()} + 1U);

  using Between = BetweenSource<Det>;
  /// The measurement columns, which a device's candidate tests read
  /// (`testCandidate`, `record`).
  [[nodiscard]] GPUhdi() GPUAlwaysInline() MeasurementView columns() const { return mFrame->measurements(); }

  /// The vertices a source can pair through, cached with their scattering at
  /// the source.
  struct CompatibleVertex {
    std::uint32_t vertexIndex;
    Scalar scattering;
    Scalar spanX;    ///< x/X0 of the span from the vertex through the source (`sourceScattering`)
    Scalar highland; ///< its Highland factor `1 + 0.038 ln(spanX / beta^2)`, 0 without material
    Scalar g2;       ///< the source's line from the vertex (`sourceLineFactor`), 1 for a source on the axis
  };

  /// The `CompatibleVertex` of vertex \a index for a source at \a point on
  /// \a layer, at \a table in the material tables (`tablePointOf`).
  [[nodiscard]] GPUhdi() GPUAlwaysInline() CompatibleVertex compatibleVertexOf(std::uint32_t index, LayerID layer, const PairPoint& point, const TablePoint& table) const
  {
    const auto& vertex = mVertices[index];
    Scalar spanX = 0.F;
    Scalar logSpan = 0.F;
    const Scalar scattering = sourceScattering<Det>(*mParameters->material, mParameters->pairCut, vertex, layer, point, table, spanX, logSpan);
    return {.vertexIndex = index, .scattering = scattering, .spanX = spanX, .highland = spanHighland(spanX, logSpan, mParameters->pairCut.logBeta2), .g2 = point.r > 0.F ? sourceLineFactor(vertex, point) : 1.F};
  }

  struct VertexRange {
    std::uint32_t begin = 0U;
    std::uint32_t end = 0U;
  };

  /// What one source brings to each of its queries (`prepare`), besides its
  /// cached vertices: an array apart, so that a compiler can keep the
  /// context's scalars in registers while the array is indexed at run time.
  struct SourceContext {
    LayerRowMap<Det>::Row at{};
    TimeEstPS box{};
    PairPoint point{};  ///< its position as the tests read it
    TablePoint table{}; ///< where the material tables hold it (`tablePointOf`)
    Scalar phi = 0.F;
    Scalar second = 0.F;
    VertexRange vertexRange{};
    VertexRange uncachedRange{};
    std::uint32_t cachedCount = 0U;
  };

  /// One query of a source: a link and the window it searches (`query`).
  struct QueryContext {
    std::uint32_t linkIndex = 0U;
    LayerID targetLayer = kInvalidLayerID;
    std::uint64_t holes = 0U;
    CandidateWindow window{};
    Scalar directLow = -std::numeric_limits<Scalar>::infinity();
    Scalar directHigh = std::numeric_limits<Scalar>::infinity();
  };

  /// The candidates of \a sourceElement that pass `cheap`, counted without
  /// the pair tests: what a flat candidate list holds for the source.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint32_t candidateCount(Index sourceElement) const
  {
    std::uint32_t count = 0U;
    const auto one = [&](const SourceContext&, const CompatibleVertex*, const BetweenSource<Det>&, const QueryContext&, const SecondRange*, const MeasurementView&, Index) { ++count; };
    forEachCandidate(sourceElement, one);
    return count;
  }

  /// \a body(source, cachedVertices, between, query, intervals, columns,
  /// targetRow) for every candidate of \a sourceElement that passes `cheap`,
  /// in the serial order -- the out-links in order, each query's rows in the
  /// grid walk's order: the one traversal the stage's forms share.
  ///
  /// With a \a group of lanes (`WarpGroup`) instead, every lane runs the
  /// source's and the queries' preparation alike and the group walks each
  /// query's rows in step (`MeasurementGrid::visitCandidates`): \a body(...,
  /// targetRow, has) on every lane at every step, \a has whether the lane's
  /// row is a candidate. A step's lanes hold consecutive rows of the walk, so
  /// the candidates in step order, and lane order within a step, are the
  /// serial order.
  template <typename Body, typename Share = Lanes>
  GPUhdi() void forEachCandidate(Index sourceElement, Body& body, Share share = {}) const
  {
    SourceContext source;
    CompatibleVertex cachedVertices[kVertexCapacity];
    if (!prepare(sourceElement, source, cachedVertices)) {
      return;
    }
    // Apart from the context, as the vertex cache: where the source reads its links' gaps.
    const BetweenSource<Det> between = betweenSource<Det>(source.point, source.at.layer, source.table);
    const MeasurementView columns = mFrame->measurements();
    // Every query: the body never stops the walk, so whether it did says nothing.
    static_cast<void>(forEachQuery(source, cachedVertices, [&](const QueryContext& query) {
      // One candidate of the query, against the vertices' second-coordinate
      // \a intervals, or nullptr when the query took the whole window.
      const auto visitTarget = [&](const SecondRange* intervals) {
        if constexpr (std::is_same_v<Share, Lanes>) {
          return [&, intervals](Index targetRow) {
            if (cheap(targetRow)) {
              body(source, cachedVertices, between, query, intervals, columns, targetRow);
            }
          };
        } else {
          return [&, intervals](Index targetRow, bool has) { body(source, cachedVertices, between, query, intervals, columns, targetRow, has && cheap(targetRow)); };
        }
      };
      if constexpr (BeamLine) {
        mFrame->grid().visitCandidates(query.targetLayer, query.window, mTargetBlocks, visitTarget(nullptr), share);
      } else {
        const bool fallback = source.uncachedRange.begin != source.vertexRange.end;
        if (mParameters->vertexSource == VertexSource::kBeamLine || fallback) {
          mFrame->grid().visitCandidates(query.targetLayer, query.window, mTargetBlocks, visitTarget(nullptr), share);
          return false;
        }

        SecondRange intervals[kVertexCapacity];
        SecondRun runs[kVertexCapacity];
        const std::uint32_t runCount = vertexRuns(source, cachedVertices, query, intervals, runs);
        mFrame->grid().visitCandidates(query.targetLayer, query.window, runs, runCount, mTargetBlocks, visitTarget(intervals), share);
      }
      return false;
    }));
  }

  /// Whether \a sourceElement has a query: `prepare` and some out-link's
  /// `prepareQuery`, as `operator()` decides them, without reading a target
  /// row. A source without one emits nothing, so a device launches the
  /// stage over the sources with one only.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool hasQuery(Index sourceElement) const
  {
    SourceContext source;
    CompatibleVertex cachedVertices[kVertexCapacity];
    return prepare(sourceElement, source, cachedVertices) && forEachQuery(source, cachedVertices, [](const QueryContext& /*query*/) { return true; });
  }

  /// The dip of the chord from \a source to \a target, a tracklet's `lambda`.
  /// Never inlined on a device: a flat run tests it against the source's
  /// windows in one kernel and stores it in another (as TripletWindow.h's
  /// edges).
  template <typename Source, typename Target>
  [[nodiscard]] GPUhdnii() static Scalar dipOf(const Source& source, const Target& target)
  {
    const Scalar dx = target.x - source.x;
    const Scalar dy = target.y - source.y;
    const Scalar dz = target.z - source.z;
    return atan2Of(dz, hypotOf(dx, dy));
  }

  /// The tracklet of an accepted candidate (`emit`'s record).
  template <typename Source, typename Target>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() Tracklet record(Index sourceRow, Index targetRow, std::uint32_t linkIndex, const Source& source, const Target& target) const
  {
    return Tracklet{
      .source = sourceRow,
      .target = targetRow,
      .link = static_cast<std::uint16_t>(linkIndex),
      .lambda = dipOf(source, target),
    };
  }

 protected:
  TrackletWalk(const IterationParameters<Det>& parameters, const LayerRowMap<Det>& sources, const TimeFrame<Det>& frame, BlockRange targetBlocks, const SeedingVertex& beamLine, std::span<const SeedingVertex> vertices, const std::array<std::uint32_t, kLayerCount>& maxCandidateWidthPS, const VertexWindowParameters<Det>& vertexWindows, const std::uint8_t* used, const SourceGate& gate)
    : mParameters(&parameters),
      mSources(&sources),
      mFrame(&frame),
      mTargetBlocks(targetBlocks),
      mGate(gate),
      mUsed(used),
      mVertexWindows(&vertexWindows),
      mMaxCandidateWidthPS(maxCandidateWidthPS)
  {
    if (BeamLine && parameters.vertexSource == VertexSource::kSeedingVertices) {
      throw std::invalid_argument("the beam-line tracklet stage serves no seeding-vertex iteration");
    }
    if (DiscWindow != (parameters.discWindowMinP > 0.F)) {
      throw std::invalid_argument("the tracklet stage with disc windows per source serves exactly the iterations with a minimum momentum");
    }
    if (parameters.vertexSource != VertexSource::kSeedingVertices) {
      mVertices = &beamLine;
      mVertexCount = 1U;
    } else {
      mVertices = vertices.data();
      mVertexCount = static_cast<std::uint32_t>(vertices.size());
    }
    for (std::uint32_t i = 0; i < mVertexCount; ++i) {
      mMaxVertexWidthPS = std::max(mMaxVertexWidthPS, mVertices[i].widthPS);
    }
  }

  /// The inputs read at \a bindings from here on (`TrackletStage::bind`).
  void rebind(const TrackletBindings<Det>& bindings)
  {
    const bool complete = bindings.parameters != nullptr && bindings.sources != nullptr && bindings.frame != nullptr && bindings.used != nullptr && bindings.vertexWindows != nullptr && (bindings.vertices != nullptr || mVertexCount == 0U) && (bindings.gateCore != nullptr || mGate.core == nullptr);
    if (!complete) {
      throw std::invalid_argument("a tracklet stage binding is missing an input the stage reads");
    }
    mParameters = bindings.parameters;
    mSources = bindings.sources;
    mFrame = bindings.frame;
    mUsed = bindings.used;
    mVertexWindows = bindings.vertexWindows;
    mVertices = bindings.vertices;
    mGate.core = mGate.core == nullptr ? nullptr : bindings.gateCore;
  }

 private:
  /// \a body(query) for each out-link of \a source that makes a query
  /// (`prepareQuery`), in the links' order, until it returns true; whether
  /// it did.
  template <typename Body>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool forEachQuery(const SourceContext& source, const CompatibleVertex* cachedVertices, const Body& body) const
  {
    for (auto at = mParameters->outLinkOffsets[source.at.layer]; at < mParameters->outLinkOffsets[source.at.layer + 1U]; ++at) {
      QueryContext query;
      if (prepareQuery(source, cachedVertices, mParameters->outLinkIndices[at], query) && body(query)) {
        return true;
      }
    }
    return false;
  }

  /// The source of \a sourceElement in \a source and its vertices in
  /// \a cachedVertices (`kVertexCapacity` of them): false when it has no
  /// query -- on a layer without out-links in the iteration, held
  /// exclusively by an earlier track, outside the slice's gate, or with no
  /// vertex to pair through.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool prepare(Index sourceElement, SourceContext& source, CompatibleVertex* cachedVertices) const
  {
    source.at = mSources->row(sourceElement);
    // A layer this iteration links nowhere from makes no query: nothing of
    // the row is read.
    if (mParameters->outLinkOffsets[source.at.layer] == mParameters->outLinkOffsets[source.at.layer + 1U]) {
      return false;
    }
    // A row an earlier iteration's track holds exclusively is on no road of
    // this one; a shared one may still be.
    if (mUsed[source.at.row] == kExclusive) {
      return false;
    }
    countWork(WorkCounter::kTrackletSources);
    const auto measurement = mFrame->measurement(source.at.row);
    source.box = timeBox(measurement);
    if (mGate.core != nullptr) {
      const auto& core = mGate.core[source.at.layer];
      const bool inCore = source.at.row >= core.begin && source.at.row < core.end;
      const std::int64_t start = source.box.lower();
      if (!inCore && (start < mGate.earliestPS || start > mGate.latestPS)) {
        return false;
      }
    }
    source.point = pairPoint(measurement);
    source.table = tablePointOf(mParameters->pairCut, source.point);
    source.phi = measurement.phi;
    source.vertexRange = compatibleVertexRange(source.box);
    source.cachedCount = 0U;
    source.uncachedRange = {.begin = source.vertexRange.end, .end = source.vertexRange.end};
    for (std::uint32_t i = source.vertexRange.begin; i < source.vertexRange.end; ++i) {
      const auto& vertex = mVertices[i];
      if (!vertexUsable(*mParameters, source.box, vertex)) {
        continue;
      }
      if (source.cachedCount == kVertexCapacity) {
        source.uncachedRange.begin = i;
        source.uncachedRange.end = source.vertexRange.end;
        break;
      }
      cachedVertices[source.cachedCount] = compatibleVertexOf(i, source.at.layer, source.point, source.table);
      ++source.cachedCount;
    }
    if (source.cachedCount == 0U) {
      return false;
    }
    source.second = secondCoordinate<Det>(source.at.layer, source.point.r, source.point.z);
    return true;
  }

  /// The query of \a source on link \a linkIndex in \a query: false when it
  /// makes none -- the source outside the link's reach, or no direct pair.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool prepareQuery(const SourceContext& source, [[maybe_unused]] const CompatibleVertex* cachedVertices, std::uint32_t linkIndex, QueryContext& query) const
  {
    query.linkIndex = linkIndex;
    query.targetLayer = mParameters->linkTargets[linkIndex];
    if (source.second < mParameters->sourceMin[linkIndex] || source.second > mParameters->sourceMax[linkIndex]) {
      return false;
    }
    query.holes = mParameters->holeLayers[linkIndex];
    const auto& at = source.point;
    query.window = candidateWindow(mParameters->windows[linkIndex], source.box, source.phi, at.r, at.z, mMaxCandidateWidthPS[query.targetLayer]);
    if constexpr (DiscWindow) {
      if (mParameters->windows[linkIndex].kind == PairKind::kDisc && !discPairWindow<Det>(*mParameters, query.targetLayer, at, cachedVertices[0].scattering, mParameters->betweenBound[linkIndex], mVertices[cachedVertices[0].vertexIndex].varTransverse, query.window)) {
        return false;
      }
    }
    // In an iteration without skips, a source queries only the part of its
    // window a pair of it can reach without crossing another layer, and
    // nothing when there is none (LinkHoles.h); every pair is still tested.
    query.directLow = -std::numeric_limits<Scalar>::infinity();
    query.directHigh = std::numeric_limits<Scalar>::infinity();
    if (query.holes != 0U) {
      const auto& target = mParameters->layerSpans[query.targetLayer];
      const auto direct = directPairRange(query.holes, mParameters->barrelLayers, mParameters->layerSpans, query.targetLayer, at.r, at.z, target.low, target.high);
      const Scalar low = o2::gpu::CAMath::Max(direct.low, query.window.secondCentre - query.window.secondHalfWidth);
      const Scalar high = o2::gpu::CAMath::Min(direct.high, query.window.secondCentre + query.window.secondHalfWidth);
      if (!(low <= high)) {
        countWork(WorkCounter::kTrackletHoleQueries);
        return false;
      }
      query.directLow = direct.low;
      query.directHigh = direct.high;
      query.window.secondCentre = 0.5F * (low + high);
      query.window.secondHalfWidth = 0.5F * (high - low);
    }
    countWork(WorkCounter::kTrackletQueries);
    countLinkWork(linkIndex, LinkCounter::kQueries);
    return true;
  }

  /// A candidate's first test: false when an earlier track holds the row
  /// exclusively.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool cheap(Index targetRow) const
  {
    if (mUsed[targetRow] == kExclusive) {
      countWork(WorkCounter::kTrackletUsed);
      return false;
    }
    return true;
  }

  /// A seeding-vertex query's second-coordinate runs: the cached vertices'
  /// intervals (\a intervals), sorted, merged and clipped to the direct part
  /// of the target; their count.
  GPUhdi() GPUAlwaysInline() std::uint32_t vertexRuns(const SourceContext& source, const CompatibleVertex* cachedVertices, const QueryContext& query, SecondRange* intervals, SecondRun* runs) const
  {
    for (std::uint32_t i = 0; i < source.cachedCount; ++i) {
      const auto& vertex = mVertices[cachedVertices[i].vertexIndex];
      intervals[i] = vertexSecondRange(mParameters->windows[query.linkIndex], mVertexWindows->windows[query.linkIndex], source.point.r, source.point.z, vertex.z, vertex.varZ, mParameters->pairCut.nSigma);
      runs[i] = {.low = intervals[i].centre - intervals[i].halfWidth, .high = intervals[i].centre + intervals[i].halfWidth};
    }
    // With one slot there is nothing to sort; compiling the loop out also
    // spares GCC's -Warray-bounds a subscript it cannot prove unreachable.
    if constexpr (kVertexCapacity > 1U) {
      insertionSort(runs, source.cachedCount, [](const SecondRun& a, const SecondRun& b) { return a.low < b.low; });
    }
    std::uint32_t runCount = 0U;
    for (std::uint32_t i = 0; i < source.cachedCount; ++i) {
      if (runCount == 0U || runs[i].low > runs[runCount - 1U].high) {
        runs[runCount++] = runs[i];
      } else if (runs[i].high > runs[runCount - 1U].high) {
        runs[runCount - 1U].high = runs[i].high;
      }
    }
    // The direct part of the target, as for the window (`prepareQuery`).
    if (query.holes != 0U) {
      std::uint32_t kept = 0U;
      for (std::uint32_t i = 0; i < runCount; ++i) {
        const SecondRun clipped{.low = o2::gpu::CAMath::Max(runs[i].low, query.directLow), .high = o2::gpu::CAMath::Min(runs[i].high, query.directHigh)};
        if (clipped.low <= clipped.high) {
          runs[kept++] = clipped;
        }
      }
      runCount = kept;
    }
    return runCount;
  }

  /// The vertices, sorted by their boxes' starts, that can overlap \a box:
  /// starting before its end, and no earlier than the widest vertex box
  /// before its start.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() VertexRange compatibleVertexRange(const TimeEstPS& box) const
  {
    if (mVertexCount == 0U) {
      return {};
    }
    const auto low = static_cast<std::int64_t>(box.lower()) - static_cast<std::int64_t>(mMaxVertexWidthPS);
    return {.begin = startingBefore(low), .end = startingBefore(box.upper())};
  }

  /// The first vertex whose box starts at or after \a timePS.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint32_t startingBefore(std::int64_t timePS) const
  {
    return o2::gpu::CAAlgo::partitionPoint(0U, mVertexCount, [&](std::uint32_t vertex) {
      const std::int64_t start = mVertices[vertex].timePS;
      return start < timePS;
    });
  }

 protected:
  const IterationParameters<Det>* GPUrestrict() mParameters = nullptr;
  const LayerRowMap<Det>* mSources = nullptr;
  const TimeFrame<Det>* mFrame = nullptr;
  BlockRange mTargetBlocks{};
  SourceGate mGate{};
  const std::uint8_t* mUsed = nullptr; ///< the used mask, per row
  const VertexWindowParameters<Det>* mVertexWindows = nullptr;
  const SeedingVertex* mVertices = nullptr;
  std::uint32_t mVertexCount = 0U;
  std::uint32_t mMaxVertexWidthPS = 0U;
  std::array<std::uint32_t, kLayerCount> mMaxCandidateWidthPS{};
};

/// Generate every accepted outgoing tracklet of one source measurement: the
/// candidates of the walk (`TrackletWalk`) and their tests.
///
/// The call operator has the common StageOutput/CpuStage generator shape. The
/// first compatible vertex whose pair cut passes accepts a target.
///
/// A beam-line iteration makes the same tracklets with \a BeamLine or without
/// it; the trackers take the stage with it.
///
/// With \a Shape, the iteration's `shapeTest`: a candidate's line must cross
/// both its measurements at a local slope in their slope intervals
/// (`slopeAdmits`, Measurement.h), tested before the pair cut.
///
/// With \a DiscWindow, a candidate outside its query's own window (the
/// walk's) is no tracklet.
///
/// Without \a Origin, an iteration without one (`VertexSource::kNone`): the
/// beam-line stage, its one seed compatible with every time, whose pairs
/// keep the no-turn condition alone (`noTurnBetween`); the iteration's
/// windows are any straight leg's (`originlessPairWindow`).
///
/// With \a Displaced, on the beam line only, a displaced iteration
/// (`IterationParameters::impactMax`): its pair test is `displacedPairOf`, a
/// helix above pT_min passing within the impact bound of the beam line at a
/// z within the beam spot's reach widened by the z bound, in place of the
/// beam point's.
template <DetectorLayout Det, std::uint32_t VertexCapacity = 8U, bool BeamLine = false, bool Shape = false, bool DiscWindow = false, bool Origin = true, bool Displaced = false>
class TrackletStage : public TrackletWalk<Det, VertexCapacity, BeamLine, DiscWindow>
{
 public:
  using Walk = TrackletWalk<Det, VertexCapacity, BeamLine, DiscWindow>;
  using typename Walk::CompatibleVertex;
  using typename Walk::Index;
  using typename Walk::QueryContext;
  using typename Walk::SourceContext;
  using typename Walk::VertexRange;
  using Walk::kLayerCount;
  using Walk::kVertexCapacity;
  static_assert(Origin || (BeamLine && !DiscWindow), "a pass without an origin is a beam-line stage without disc windows");
  static_assert(!Displaced || (BeamLine && Origin && !DiscWindow), "a displaced iteration pairs through the beam line, without disc windows");

  TrackletStage(const IterationParameters<Det>& parameters, const LayerRowMap<Det>& sources, const TimeFrame<Det>& frame, BlockRange targetBlocks, const SeedingVertex& beamLine, std::span<const SeedingVertex> vertices, const std::array<std::uint32_t, kLayerCount>& maxCandidateWidthPS, const VertexWindowParameters<Det>& vertexWindows, const std::uint8_t* used, const SourceGate& gate = {})
    : Walk(parameters, sources, frame, targetBlocks, beamLine, vertices, maxCandidateWidthPS, vertexWindows, used, gate)
  {
    if (Origin == (parameters.vertexSource == VertexSource::kNone)) {
      throw std::invalid_argument("the tracklet stage without an origin serves exactly the iterations without one");
    }
    if (Shape != parameters.shapeTest) {
      throw std::invalid_argument("the shape-testing tracklet stage serves exactly the iterations with shapeTest");
    }
    if (Displaced != (parameters.impactMax > 0.F)) {
      throw std::invalid_argument("the displaced tracklet stage serves exactly the displaced iterations");
    }
  }

  /// This stage reading its inputs at \a bindings instead: every pointer
  /// swapped, every value the constructor derived on the host -- the vertex
  /// choice and count, the bounds on the time widths, the gate's window -- kept, so
  /// that the bound stage runs on exactly the numbers this one does. Host
  /// code; the result is what a kernel receives.
  [[nodiscard]] TrackletStage bind(const TrackletBindings<Det>& bindings) const
  {
    TrackletStage bound = *this;
    bound.rebind(bindings);
    return bound;
  }

  /// The source's work: `prepare` once, a query per out-link, and per
  /// candidate `cheap`, then `expensive`; a device runs the candidates apart
  /// (`forEachCandidate`, `testCandidate`, `record`).
  template <typename Emitter>
  GPUhdi() void operator()(Index sourceElement, Emitter& emitter) const
  {
    BetweenMemo memos[kVertexCapacity];
    const auto test = [&](const SourceContext& source, const CompatibleVertex* cachedVertices, const BetweenSource<Det>& between, const QueryContext& query, const SecondRange* intervals, const MeasurementView& columns, Index targetRow) { expensive(source, cachedVertices, memos, between, query, intervals, columns, targetRow, emitter); };
    this->forEachCandidate(sourceElement, test);
  }

  /// `expensive`'s tests on \a target, the candidate's point: true where the
  /// candidate is a tracklet (the test apart from the record). \a memos: the
  /// source's `BetweenMemo` per cached vertex, kept across its candidates.
  template <typename Columns>
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool testCandidate(const SourceContext& source, const CompatibleVertex* cachedVertices, BetweenMemo* memos, const BetweenSource<Det>& between, const QueryContext& query, const SecondRange* intervals, const Columns& columns, Index targetRow, const PairPoint& target) const
  {
    countLinkWork(query.linkIndex, LinkCounter::kCandidates);
    // A disc->disc query's own window is part of the acceptance: tested here,
    // on the query the walk stored, so that a device's count and fill walk
    // the same cells and list the same candidates.
    if constexpr (DiscWindow) {
      if (mParameters->windows[query.linkIndex].kind == PairKind::kDisc && !spatiallyCompatible(query.window, columns.phi[targetRow], target.r)) {
        return false;
      }
    }
    if constexpr (Shape) {
      if (!shapeAdmits(columns, source.at.row, source.point.x, source.point.y, source.point.z, target.x, target.y, target.z) || !shapeAdmits(columns, targetRow, source.point.x, source.point.y, source.point.z, target.x, target.y, target.z)) {
        countWork(WorkCounter::kTrackletShape);
        return false;
      }
    }
    // Counting only: the candidate against the query's own window.
    [[maybe_unused]] bool inWindow = true; // NOLINT(misc-const-correctness): written with the work counters
    if constexpr (kWorkCounters) {
      inWindow = spatiallyCompatible(query.window, columns.phi[targetRow], secondCoordinate<Det>(query.targetLayer, target.r, target.z));
      if (inWindow) {
        countWork(WorkCounter::kTrackletInWindow);
      }
    }
    if (!accepted(source.at.layer, source.box, source.point, target, cachedVertices, memos, source.cachedCount, source.uncachedRange, intervals, secondCoordinate<Det>(query.targetLayer, target.r, target.z), mParameters->betweenBound[query.linkIndex], query.linkIndex, query.targetLayer, between, inWindow)) {
      return false;
    }
    if (query.holes != 0U && segmentLeavesHole(query.holes, mParameters->barrelLayers, mParameters->layerSpans, source.point.r, source.point.z, target.r, target.z)) {
      countWork(WorkCounter::kTrackletHoles);
      return false;
    }
    if (!inWindow) {
      countWork(WorkCounter::kTrackletAcceptedOutside);
    }
    return true;
  }

 private:
  using Walk::mParameters;
  using Walk::mVertices;

  /// The rest of a candidate's tests -- the pair cut through every vertex the
  /// source can pair with, then the hole -- and its tracklet if they pass.
  /// \a between: the source's part of `betweenScattering` (`betweenSource`).
  /// \a intervals: the vertices' second-coordinate intervals of the query, or
  /// nullptr when it took the whole window.
  ///
  /// The hole test last: both tests have to pass and neither has a side
  /// effect, and the pair test refuses most rows.
  template <typename Columns, typename Emitter>
  GPUhdi() void expensive(const SourceContext& source, const CompatibleVertex* cachedVertices, BetweenMemo* memos, const BetweenSource<Det>& between, const QueryContext& query, const SecondRange* intervals, const Columns& columns, Index targetRow, Emitter& emitter) const
  {
    const auto target = pairPointAt(columns, targetRow);
    if (!testCandidate(source, cachedVertices, memos, between, query, intervals, columns, targetRow, target)) {
      return;
    }
    emit(source.at.row, targetRow, query.linkIndex, source.point, target, emitter);
  }

  /// \a betweenBound: the link's bound on the kink of its gap's material
  /// (`IterationParameters::betweenBound`), 0 if it holds none. With one, the
  /// pair's transverse test runs at the bound first, and the pair's own kink
  /// (`betweenScattering`, from the link's gap at the pair's ends) is read
  /// only if it passes: the test only widens with the kink. \a link and
  /// \a targetLayer: the pair's link and its target's layer.
  [[nodiscard]] GPUhdi() GPUAlwaysInline() bool accepted(LayerID sourceLayer, const TimeEstPS& sourceBox, const PairPoint& source, const PairPoint& target, const CompatibleVertex* cachedVertices, BetweenMemo* memos, std::uint32_t cachedCount, VertexRange uncachedRange, const SecondRange* intervals, Scalar targetSecond, Scalar betweenBound, std::uint32_t link, LayerID targetLayer, const BetweenSource<Det>& between, [[maybe_unused]] bool inWindow) const
  {
    if constexpr (!Origin) {
      // A leg from anywhere: outward from the source to the target, nothing
      // else to test a pair by.
      countWork(WorkCounter::kPairTests);
      return noTurnBetween(source, target);
    }
    // Both forced inline: the candidate loop calls them per vertex, and the
    // compiler's budget for a unit's growth otherwise decides whether they
    // stay out of line.
    // The pair's own kink, per vertex: its momentum follows the source's line
    // from it. Its gap's part from the memo when the last candidate's gap was
    // the same.
    const auto betweenOf = [&](const CompatibleVertex& cached, BetweenMemo& memo) GPUAlwaysInline() { return betweenScattering(*mParameters->material, mParameters->pairCut, between, link, targetLayer, cached.g2, source, target, cached.spanX, cached.highland, memo); };
    // What the pair tests compute of the two positions alone, once.
    const auto chord = pairChord(source, target);
    const auto compatible = [&](const CompatibleVertex& cached, BetweenMemo& memo) GPUAlwaysInline() {
      const auto& vertex = mVertices[cached.vertexIndex];
      const Scalar scattering = cached.scattering;
      const auto& cut = mParameters->pairCut;
      if constexpr (Displaced) {
        countWork(WorkCounter::kPairTests);
        Scalar sourceScatter = scattering;
        Scalar betweenScatter = 0.F;
        if (betweenBound > 0.F) {
          const auto own = betweenOf(cached, memo);
          sourceScatter = scattering * own.sourceScale;
          betweenScatter = own.between;
        }
        const auto result = displacedPairOf(*mParameters, vertex, source, sourceScatter, target, betweenScatter);
        if constexpr (kWorkCounters) {
          using displaced::DisplacedPairStep;
          constexpr WorkCounter kSteps[] = {WorkCounter::kDisplacedNotOutward, WorkCounter::kDisplacedDiameter, WorkCounter::kDisplacedImpact,
                                            WorkCounter::kDisplacedCentred, WorkCounter::kDisplacedEnds, WorkCounter::kDisplacedExtremum,
                                            WorkCounter::kDisplacedZBound};
          countWork(kSteps[static_cast<std::uint32_t>(result.step)]);
          countWork(WorkCounter::kDisplacedCrossings, result.crossings);
          countWork(WorkCounter::kPairTransverse, result.transverse ? 1U : 0U);
          countWork(WorkCounter::kPairLongitudinal, result.transverse && result.longitudinal ? 1U : 0U);
          countWork(WorkCounter::kDisplacedExtremumAccepted, result.step == DisplacedPairStep::kExtremum && result.longitudinal ? 1U : 0U);
        }
        return result.transverse && result.longitudinal;
      }
      // Counting only: the cascade's stages split by the window.
      const auto countStages = [&](Scalar betweenScatter) {
        if constexpr (kWorkCounters) {
          if (inWindow) {
            countWork(WorkCounter::kPairTestsIn);
            if (transverseCompatible(cut, transversePairTerms(cut, vertex, source, scattering, target, chord, betweenScatter))) {
              countWork(WorkCounter::kPairLongitudinalTestsIn);
            }
          }
        }
      };
      if (!(betweenBound > 0.F)) {
        countStages(0.F);
        return pairCompatible(cut, vertex, source, scattering, target, chord);
      }
      // At the bound: the gap at its largest, the source's term at the largest span's logarithm.
      if (!transverseCompatible(cut, transversePairTerms(cut, vertex, source, scattering * mParameters->betweenSourceScale[link], target, chord, betweenBound))) {
        countWork(WorkCounter::kPairBetweenBound);
        if constexpr (kWorkCounters) {
          if (inWindow) {
            countWork(WorkCounter::kPairBetweenBoundIn);
          }
        }
        return false;
      }
      const auto own = betweenOf(cached, memo);
      countStages(own.between);
      return pairCompatible(cut, vertex, source, scattering * own.sourceScale, target, chord, own.between);
    };
    for (std::uint32_t i = 0; i < cachedCount; ++i) {
      if constexpr (!BeamLine) {
        if (intervals != nullptr && !secondRangeContains(intervals[i], targetSecond)) {
          continue;
        }
      }
      if (compatible(cachedVertices[i], memos[i])) {
        return true;
      }
    }
    if constexpr (!BeamLine) {
      for (std::uint32_t i = uncachedRange.begin; i < uncachedRange.end; ++i) {
        if (!vertexUsable(*mParameters, sourceBox, mVertices[i])) {
          continue;
        }
        BetweenMemo memo;
        if (compatible(this->compatibleVertexOf(i, sourceLayer, source, tablePointOf(mParameters->pairCut, source)), memo)) {
          return true;
        }
      }
    }
    return false;
  }

  template <typename Source, typename Target, typename Emitter>
  GPUhdi() GPUAlwaysInline() void emit(Index sourceRow, Index targetRow, std::uint32_t linkIndex, const Source& source, const Target& target, Emitter& emitter) const
  {
    countWork(WorkCounter::kTrackletAccepted);
    countLinkWork(linkIndex, LinkCounter::kTracklets);
    emitter.emit(this->record(sourceRow, targetRow, linkIndex, source, target));
  }
};

/// The tracklet stage a tracker runs for an iteration seeding from \a Source:
/// the beam-line one for a beam-line iteration, the general one for a
/// seeding-vertex list, the beam-line one without an origin for an iteration without
/// one; each testing the shapes with \a Shape, the beam-line one with disc
/// windows per source with \a DiscWindow, or displaced with \a Displaced.
template <DetectorLayout Det, VertexSource Source, bool Shape = false, bool DiscWindow = false, bool Displaced = false>
using TrackletStageFor = std::conditional_t<Source == VertexSource::kSeedingVertices, TrackletStage<Det, 8U, false, Shape>, TrackletStage<Det, 1U, true, Shape, DiscWindow, Source == VertexSource::kBeamLine, Displaced>>;

/// \a body called with a `std::integral_constant` of the iteration's
/// \a source, the choice of `TrackletStageFor`, host code.
template <typename Body>
decltype(auto) withTrackletVertices(VertexSource source, const Body& body)
{
  switch (source) {
    case VertexSource::kBeamLine:
      return body(std::integral_constant<VertexSource, VertexSource::kBeamLine>{});
    case VertexSource::kSeedingVertices:
      return body(std::integral_constant<VertexSource, VertexSource::kSeedingVertices>{});
    case VertexSource::kNone:
      return body(std::integral_constant<VertexSource, VertexSource::kNone>{});
  }
  throw std::invalid_argument("an iteration's vertex source is the beam line, a seeding-vertex list or none");
}

/// \a body called with a `std::bool_constant`: whether the iteration is
/// displaced (\a displaced, `impactMax` above 0), the choice of the tracklet
/// stage's Displaced; only where \a Possible, a beam-line stage
/// (`iterationParameters` refuses it elsewhere), host code.
template <bool Possible, typename Body>
decltype(auto) withDisplaced(bool displaced, const Body& body)
{
  if constexpr (Possible) {
    return displaced ? body(std::true_type{}) : body(std::false_type{});
  } else {
    return body(std::false_type{});
  }
}

/// \a body called with a `std::bool_constant`: whether the iteration tests
/// the shapes (\a shapeTest), the choice of the stages' Shape, host code.
template <typename Body>
decltype(auto) withShapeTest(bool shapeTest, const Body& body)
{
  return shapeTest ? body(std::true_type{}) : body(std::false_type{});
}

/// \a body called with a `std::bool_constant`: whether the iteration takes
/// the disc windows per source (\a discWindow, its minimum momentum above 0), the choice of the tracklet
/// stage's DiscWindow; only where \a Possible, a beam-line stage
/// (`iterationParameters` refuses it elsewhere), host code.
template <bool Possible, typename Body>
decltype(auto) withDiscWindow(bool discWindow, const Body& body)
{
  if constexpr (Possible) {
    return discWindow ? body(std::true_type{}) : body(std::false_type{});
  } else {
    return body(std::false_type{});
  }
}

/// \a body called with the iteration's choices of `TrackletStageFor`, each a
/// `std::integral_constant`: its vertex source, whether it tests the shapes,
/// takes the disc windows and is displaced (the last two only for a
/// beam-line iteration, never both), from \a parameters, host code.
template <DetectorLayout Det, typename Body>
decltype(auto) withTrackletVariant(const IterationParameters<Det>& parameters, const Body& body)
{
  return withTrackletVertices(parameters.vertexSource, [&](auto source) {
    constexpr bool beamLineSource = decltype(source)::value == VertexSource::kBeamLine;
    return withShapeTest(parameters.shapeTest, [&](auto shape) {
      return withDisplaced<beamLineSource>(parameters.impactMax > 0.F, [&](auto displaced) {
        constexpr bool discWindowPossible = beamLineSource && !decltype(displaced)::value;
        return withDiscWindow<discWindowPossible>(parameters.discWindowMinP > 0.F, [&](auto discWindow) { return body(source, shape, discWindow, displaced); });
      });
    });
  });
}

} // namespace o2::gtrk

#endif // GTRK_TRACKING_TRACKLETSTAGE_H_

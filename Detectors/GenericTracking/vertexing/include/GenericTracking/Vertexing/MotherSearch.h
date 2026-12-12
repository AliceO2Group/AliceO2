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

/// \file MotherSearch.h
/// \brief A decay's charged mother's own rows found from its fitted decay
///        ("strangeness tracking": a cascade's Xi or Omega on the layers it
///        crossed before it decayed), the secondary vertexing's
///        (SecondaryVertexing.h): its cascades refitted with them.
///
/// The mother's state at its fitted vertex (`motherStateAt`): its helix from
/// the vertex with its daughters' summed momentum and charge, bound to the
/// plane through the vertex normal to its transverse direction, its
/// covariance the fit's propagated (J C J^T over the vertex and the
/// momenta). From there inward, against the momentum, onto every layer --
/// barrel and disc -- the straight line back along the mother's direction to
/// the beam axis crosses within the layer's span, the nearest to the vertex
/// first, the follow's own step: the nominal crossing
/// (`predictLayerCrossing`), the window of the carried covariance with the
/// material on the way (`follow::predictedWindow`), the rows in the time
/// box, each updated on its own sensor (`follow::updateCandidate`); the
/// smallest chi2 under the gate taken, the state going on from it. The
/// first step starts from the vertex's plane, of no layer: its material the
/// table's gap share (`stepMaterial`). One row per layer; rows of the
/// decay's own tracks never.

#ifndef GTRK_VERTEXING_MOTHERSEARCH_H_
#define GTRK_VERTEXING_MOTHERSEARCH_H_

#include "GenericTracking/Base/FixedVector.h"
#include "GenericTracking/Tracking/BeamConstraint.h"
#include "GenericTracking/Tracking/CandidateWindow.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/LinkHoles.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Vertexing/DecayFitMath.h"
#include "GenericTracking/Vertexing/DecayVertexFit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace o2::gtrk
{

/// A decay's charged mother at its fitted vertex (`motherStateAt`).
struct MotherState {
  BoundTrackState state; ///< on `plane`, no sensor
  TrackingSurface plane; ///< through the vertex, normal to the mother's transverse direction; no layer
  bool found = false;
};

/// The mother decaying at vertex \a w of \a fit (\a topology's): its
/// daughters under \a w summed, their momentum and charge, from the vertex,
/// bound to the plane through it normal to that transverse direction
/// (`crossToPlane`'s dual numbers over the fit's parameters), its covariance
/// J C J^T from the fit's; none for a neutral one or where the fit holds no
/// covariance. \a fieldScale: Bz B2C. A fit of \a Shape at most.
template <DecayShape Shape>
[[nodiscard]] MotherState motherStateAt(const DecayVertexFitResult& fit, const DecayTopology& topology, std::uint32_t w, double fieldScale)
{
  using namespace decay_fit_detail;
  constexpr auto kInputs = Shape.parameters();
  using D = dual::Dual<kInputs>; // the covariance J C J^T of a near-singular C (a held mass): double, once per fit
  MotherState out;
  const auto vertices = fit.vertices.size();
  const auto count = fit.momenta.size();
  const auto inputs = (3 * vertices) + (3 * count);
  if (std::cmp_greater(inputs, kInputs) || fit.covariance.size() != covSize(inputs)) {
    return out;
  }
  FreeState<kInputs, double, double> from{};
  const auto vertex = vertexOfInputs<kInputs, double, double>(fit.vertices[w], w);
  for (std::uint32_t c = 0; c < 3; ++c) {
    from[c] = vertex[c];
  }
  MomentumSum<D> sum;
  double charge = 0.;
  for (std::uint32_t i = 0; i < count; ++i) {
    if (topology.under(i, w)) {
      const auto& m = fit.momenta[i];
      sum.add(momentumOfInputs<kInputs, double, double>(m[0], m[1], m[2], (3 * vertices) + (3 * i), fit.charges[i]).vector);
      charge += fit.charges[i];
    }
  }
  if (exactlyEqual(charge, 0.)) {
    return out;
  }
  const auto direction = directionOfMomentum(sum.vector);
  from[3] = direction.phi;
  from[4] = direction.theta;
  from[5] = D{charge} / direction.p;
  const auto& at = fit.vertices[w];
  out.plane = beamLinePlane(static_cast<Scalar>(at[0]), static_cast<Scalar>(at[1]), static_cast<Scalar>(direction.phi.v));
  FreeState<kInputs, double, double> to{};
  std::array<D, 2> local{};
  if (!crossToPlane<kInputs, double, double>(from, out.plane, fieldScale, to, local)) {
    return out;
  }
  const std::array<const D*, kNBoundParams> bound{local.data(), &local[1], &to[3], &to[4], &to[5]};
  for (std::uint32_t a = 0; a < kNBoundParams; ++a) {
    out.state.par[a] = static_cast<Scalar>(bound[a]->v);
  }
  for (std::uint32_t a = 0; a < kNBoundParams; ++a) {
    for (std::uint32_t b = 0; b <= a; ++b) {
      double value = 0.;
      for (std::uint32_t k = 0; k < inputs; ++k) {
        double row = 0.;
        for (std::uint32_t l = 0; l < inputs; ++l) {
          row += fit.covarianceAt(k, l) * bound[b]->d[l];
        }
        value += bound[a]->d[k] * row;
      }
      out.state.covAt(a, b) = static_cast<Scalar>(value);
    }
  }
  out.found = true;
  return out;
}

/// A mother's rows found (`MotherSearch::search`), the outermost first: one
/// per layer at most.
template <DetectorLayout Det>
struct MotherRows {
  static constexpr auto kLayers = static_cast<std::uint32_t>(Detector<Det>::nLayers);
  FixedVector<std::uint32_t, kLayers> rows;
  FixedVector<float, kLayers> chi2; ///< each row's update chi2, before the update
  std::uint8_t layers = 0U;         ///< the layers searched: crossed inside the vertex
};

/// The search's fixed parts for one timeframe: the layers' spans and the
/// gate, the widest time box per layer.
template <DetectorLayout Det>
class MotherSearch
{
 public:
  static constexpr std::size_t kLayerCount = static_cast<std::size_t>(Detector<Det>::nLayers);

  /// \a nSigma: the gate on each row, `chiSquareQuantile(2, nSigma)`.
  MotherSearch(const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, double nSigma) : mFrame(&frame), mGeometry(&geometry), mMaxWidthPS(frameBounds(frame).widthPS)
  {
    for (std::uint32_t layer = 0; layer < kLayerCount; ++layer) {
      mParameters.layerSpans[layer] = layerSpan<Det>(static_cast<LayerID>(layer));
    }
    mParameters.barrelLayers = barrelLayerBits<Det>();
    mParameters.clusterChi2Max = static_cast<Scalar>(chiSquareQuantile(2, nSigma));
  }

  /// From \a start (`motherStateAt`) with \a propagator (the mother's mass),
  /// in the time box \a box (the decay's tracks'), every row but those
  /// \a skip(row) names.
  template <typename Skip>
  [[nodiscard]] MotherRows<Det> search(const MotherState& start, const Propagator& propagator, TimeEstPS box, const Skip& skip) const
  {
    MotherRows<Det> out;
    BoundParameters state = static_cast<const BoundParameters&>(start.state);
    auto factors = factorCovariance(start.state.cov);
    TrackingSurface from = start.plane;
    const auto& frame = *mFrame;
    const auto& geometry = *mGeometry;
    for (const auto layer : layersBehind(start)) {
      const auto id = static_cast<LayerID>(layer);
      const auto nominal = predictLayerCrossing(propagator, mParameters, from, state, id, PropagationDirection::kBackward);
      if (nominal.status != PropagationStatus::kOk) {
        continue;
      }
      CandidateWindow window = follow::openWindow(mParameters, id, nominal, box, mMaxWidthPS[static_cast<std::uint32_t>(layer)]);
      if (!follow::predictedWindow(propagator, mParameters, geometry, detail::LinkSteps{}, from, state, factors, id, PropagationDirection::kBackward, nominal, window)) {
        continue;
      }
      ++out.layers;
      std::uint32_t best = std::numeric_limits<std::uint32_t>::max();
      Scalar bestChi2 = mParameters.clusterChi2Max;
      BoundParameters bestState;
      CovarianceFactors bestFactors;
      frame.grid().visitCandidates(id, window, frame.grid().geometry().allBlocks(), [&](std::uint32_t row) {
        if (skip(row)) {
          return;
        }
        const auto m = frame.measurement(row);
        if (!spatiallyCompatible(window, m.phi, secondCoordinate<Det>(id, m.r, m.z))) {
          return;
        }
        BoundParameters updated;
        CovarianceFactors updatedFactors;
        Scalar chi2 = 0.F;
        if (!follow::updateCandidate(propagator, geometry, detail::LinkSteps{}, from, measurementAt(frame.measurements(), row), PropagationDirection::kBackward, state, factors, updated, updatedFactors, chi2)) {
          return;
        }
        if (chi2 < bestChi2) {
          bestChi2 = chi2;
          best = row;
          bestState = updated;
          bestFactors = updatedFactors;
        }
      });
      if (best == std::numeric_limits<std::uint32_t>::max()) {
        continue;
      }
      out.rows.push_back(best);
      out.chi2.push_back(bestChi2);
      state = bestState;
      factors = bestFactors;
      from = geometry.planeOf(state);
      box += timeBoxAt(frame.measurements(), best);
    }
    return out;
  }

 private:
  /// The layers between \a start's vertex and the beam axis, on the straight
  /// line back along the mother's direction, crossed within their span (a
  /// barrel layer whose sensors begin inside the vertex's radius, a disc
  /// between the vertex's z and the line's at the axis), the nearest to the
  /// vertex first.
  [[nodiscard]] FixedVector<std::int32_t, MotherRows<Det>::kLayers> layersBehind(const MotherState& start) const
  {
    using Math = o2::gpu::CAMath;
    const Scalar vertexR = hypotOf(start.plane.origin[0], start.plane.origin[1]);
    const Scalar vertexZ = start.state.loc1();
    const Scalar cotTheta = Math::Cos(start.state.theta()) / Math::Sin(start.state.theta());
    const Scalar axisZ = vertexZ - (vertexR * cotTheta);
    FixedVector<std::pair<Scalar, std::int32_t>, MotherRows<Det>::kLayers> crossed;
    for (std::int32_t layer = 0; layer < Detector<Det>::nLayers; ++layer) {
      const auto& span = mParameters.layerSpans[layer];
      Scalar fraction = 0.F; // from the vertex towards the axis
      if (((mParameters.barrelLayers >> layer) & 1U) != 0U) {
        if (!(span.positionMin < vertexR)) {
          continue;
        }
        fraction = Math::Max(vertexR - span.position, Scalar{0}) / vertexR;
      } else {
        const Scalar dz = vertexZ - axisZ;
        if (!(Math::Abs(dz) > 0.F) || !((span.position - axisZ) / dz > 0.F && (span.position - axisZ) / dz < 1.F)) {
          continue;
        }
        fraction = (vertexZ - span.position) / dz;
      }
      const Scalar second = ((mParameters.barrelLayers >> layer) & 1U) != 0U ? vertexZ - (fraction * vertexR * cotTheta) : vertexR * (1.F - fraction);
      if (second < span.low || second > span.high) {
        continue;
      }
      crossed.push_back({fraction, layer});
    }
    std::ranges::sort(crossed);
    FixedVector<std::int32_t, MotherRows<Det>::kLayers> layers;
    for (const auto& [fraction, layer] : crossed) {
      layers.push_back(layer);
    }
    return layers;
  }

  const TimeFrame<Det>* mFrame = nullptr;
  const TrackingGeometry<Det>* mGeometry = nullptr;
  IterationParameters<Det> mParameters{};
  std::array<std::uint32_t, kLayerCount> mMaxWidthPS{};
};

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_MOTHERSEARCH_H_

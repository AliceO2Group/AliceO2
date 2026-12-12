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

/// \file DecayObservables.h
/// \brief What a decay's fit gives a finder to select on: the invariant mass
///        of its daughters and its sigma, and with a reference point (a
///        primary vertex) the mother's flight from it and its direction.
///
/// Each quantity is a function of the fit's parameters (the vertices, the
/// daughters' phi, theta, q/p at theirs), differentiated forward (dual
/// numbers); its sigma is the gradient's quadratic form with the fit's
/// covariance, given as an accessor at(a, b) over the parameters the
/// quantity takes (so a packed result, a full matrix or a block of one
/// serve alike). A reference point's covariance adds to the flight's
/// variance, taken as independent of the decay (the point must not contain
/// the daughters).

#ifndef GTRK_VERTEXING_DECAYOBSERVABLES_H_
#define GTRK_VERTEXING_DECAYOBSERVABLES_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Base/DenseSolve.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Vertexing/DecayFitConstraints.h"
#include "GenericTracking/Vertexing/DecayFitMath.h"

#include "GPUCommonDef.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace o2::gtrk
{

namespace decay_fit_detail
{

/// u^T C v over \a n entries of u and v, C's entry (a, b) \a at(a, b): a
/// projection's variance, or two projections' covariance.
template <typename U, typename V, typename At>
[[nodiscard]] GPUhdi() double quadraticForm(const U& u, const V& v, std::uint32_t n, const At& at)
{
  double sum = 0.;
  for (std::uint32_t a = 0; a < n; ++a) {
    for (std::uint32_t b = 0; b < n; ++b) {
      sum += static_cast<double>(u[a]) * at(a, b) * static_cast<double>(v[b]);
    }
  }
  return sum;
}

} // namespace decay_fit_detail

/// The invariant mass of a set of daughters and its sigma, and their summed
/// |p| and its sigma.
struct DecayKinematics {
  double mass = 0.;
  double sMass = 0.;
  double p = 0.;
  double sP = 0.;
};

/// \a momenta's (phi, theta, q/p each) kinematics with \a masses and
/// \a charges, at most \a Shape's daughters; \a at(a, b) their covariance,
/// momentum i's components at 3 i + c.
template <DecayShape Shape = kLargestDecayShape, typename At>
[[nodiscard]] GPUhdi() DecayKinematics decayKinematics(std::span<const Vec3D> momenta, std::span<const double> masses, std::span<const double> charges, const At& at)
{
  using namespace decay_fit_detail;
  using D = dual::Dual<Shape.momentumParameters()>;
  const auto count = static_cast<std::uint32_t>(momenta.size());
  MomentumSum<D> sum;
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto momentum = momentumOfInputs<D::kInputs, double, double>(momenta[i][0], momenta[i][1], momenta[i][2], 3 * i, charges[i]);
    sum.add(momentum.vector, energyOf(momentum, masses[i]));
  }
  const D p = sqrtOf(sum.squared());
  const D m2 = sum.massSquared();
  const auto sigma = [&](const D& value) { return sqrtClampedOf(quadraticForm(value.d, value.d, 3 * count, at)); };
  const double mass = sqrtClampedOf(m2.v);
  return {.mass = mass, .sMass = mass > 0. ? sigma(m2) / (2. * mass) : 0., .p = p.v, .sP = sigma(p)};
}

/// The mother's flight from a reference point: its decay length along its
/// momentum, ct with its mass, its direction, the cosine of the angle
/// between its momentum and the line from the point (pointing), each with
/// its sigma where it has one.
struct DecayFlight {
  double length = 0.;
  double sLength = 0.;
  double ct = 0.;
  double sCt = 0.;
  double phi = 0.;
  double sPhi = 0.;
  double theta = 0.;
  double sTheta = 0.;
  double cosPointing = 0.;
};

namespace decay_fit_detail
{

/// The flight from \a point to \a vertex of the momentum \a total, the
/// particle's mass \a mass: functions of the fit's \a n parameters (dual
/// numbers over N of them), \a at their covariance, \a pointCovariance an
/// external point's (zero for a vertex of the fit, whose covariance \a at
/// holds).
template <std::int32_t N, typename At>
[[nodiscard]] GPUhdi() DecayFlight flightBetween(const std::array<dual::Dual<N>, 3>& vertex, const std::array<dual::Dual<N>, 3>& point, const std::array<dual::Dual<N>, 3>& total, double mass, std::uint32_t n, const At& at, const std::array<double, 6>& pointCovariance)
{
  using D = dual::Dual<N>;
  const auto direction = directionOfMomentum(total);
  const D& p = direction.p;
  const D length = (((vertex[0] + (-point[0])) * total[0]) + ((vertex[1] + (-point[1])) * total[1]) + ((vertex[2] + (-point[2])) * total[2])) / p;
  const D ct = (mass * length) / p;
  const D& phi = direction.phi;
  const D& theta = direction.theta;
  // An external point's share: d length / d point = -P / |P|, d ct = (mass / |P|) d length.
  const std::array<double, 3> dLength{-total[0].v / p.v, -total[1].v / p.v, -total[2].v / p.v};
  const double pointLength = quadraticForm(dLength, dLength, 3, [&](std::uint32_t a, std::uint32_t b) { return pointCovariance[covIndex(a, b)]; });
  const double pointCt = (mass / p.v) * (mass / p.v) * pointLength;
  const auto variance = [&](const D& value) { return quadraticForm(value.d, value.d, n, at); };
  const Vec3D flight{vertex[0].v - point[0].v, vertex[1].v - point[1].v, vertex[2].v - point[2].v};
  const double flightNorm = sqrtOf(dotOf(flight, flight));
  const double cosPointing = flightNorm > 0. ? ((flight[0] * total[0].v) + (flight[1] * total[1].v) + (flight[2] * total[2].v)) / (flightNorm * p.v) : 0.;
  return {.length = length.v, .sLength = sqrtClampedOf(variance(length) + pointLength), .ct = ct.v, .sCt = sqrtClampedOf(variance(ct) + pointCt), .phi = phi.v, .sPhi = sqrtClampedOf(variance(phi)), .theta = theta.v, .sTheta = sqrtClampedOf(variance(theta)), .cosPointing = cosPointing};
}

} // namespace decay_fit_detail

/// The flight of the mother decaying at \a vertex into \a momenta (with
/// \a charges) from \a point, its mass \a mass; \a at(a, b) the fit's
/// covariance over its parameters, the vertices' first (\a vertices of
/// them, the mother's first), then the momenta; \a pointCovariance the
/// point's, packed (`covIndex`), zero for an exact point. A fit of \a Shape
/// at most.
template <DecayShape Shape = kLargestDecayShape, typename At>
[[nodiscard]] GPUhdi() DecayFlight decayFlight(const Vec3D& vertex, std::span<const Vec3D> momenta, std::span<const double> charges, const Vec3D& point, const std::array<double, 6>& pointCovariance, double mass, std::uint32_t vertices, const At& at)
{
  using namespace decay_fit_detail;
  constexpr auto kInputs = Shape.parameters();
  using D = dual::Dual<kInputs>;
  const auto count = static_cast<std::uint32_t>(momenta.size());
  MomentumSum<D> sum;
  for (std::uint32_t i = 0; i < count; ++i) {
    sum.add(momentumOfInputs<kInputs, double, double>(momenta[i][0], momenta[i][1], momenta[i][2], (3 * vertices) + (3 * i), charges[i]).vector);
  }
  std::array<D, 3> from{};
  for (std::uint32_t k = 0; k < 3; ++k) {
    from[k].v = point[k];
  }
  return flightBetween(vertexOfInputs<kInputs, double, double>(vertex, 0), from, sum.vector, mass, (3 * vertices) + (3 * count), at, pointCovariance);
}

/// The flight of a composite of a tree fit -- decaying at vertex \a w into
/// the daughters \a leaves of \a momenta (with \a charges) -- from vertex
/// \a from of the same fit (its parent's), its mass \a mass: both vertices
/// and the momenta the fit's, their correlations in \a at (over the fit's
/// parameters, \a vertices vertices first). A fit of \a Shape at most.
template <DecayShape Shape = kLargestDecayShape, typename At>
[[nodiscard]] GPUhdi() DecayFlight compositeFlight(std::span<const Vec3D> vertices, std::uint32_t w, std::uint32_t from, std::span<const Vec3D> momenta, std::span<const double> charges, std::span<const std::int32_t> leaves, double mass, const At& at)
{
  using namespace decay_fit_detail;
  constexpr auto kInputs = Shape.parameters();
  using D = dual::Dual<kInputs>;
  const auto k = static_cast<std::uint32_t>(vertices.size());
  const auto count = static_cast<std::uint32_t>(momenta.size());
  MomentumSum<D> sum;
  for (const std::int32_t leaf : leaves) {
    const auto i = static_cast<std::uint32_t>(leaf);
    sum.add(momentumOfInputs<kInputs, double, double>(momenta[i][0], momenta[i][1], momenta[i][2], (3 * k) + (3 * i), charges[i]).vector);
  }
  return flightBetween(vertexOfInputs<kInputs, double, double>(vertices[w], w), vertexOfInputs<kInputs, double, double>(vertices[from], from), sum.vector, mass, (3 * k) + (3 * count), at, {});
}

/// The kinematics of \a leaves of a fit's \a momenta (`decayKinematics`),
/// \a at the fit's covariance over its parameters (\a vertices vertices
/// first). A fit of \a Shape at most.
template <DecayShape Shape = kLargestDecayShape, typename At>
[[nodiscard]] GPUhdi() DecayKinematics subsetKinematics(std::span<const Vec3D> momenta, std::span<const double> masses, std::span<const double> charges, std::span<const std::int32_t> leaves, std::uint32_t vertices, const At& at)
{
  std::array<Vec3D, Shape.daughters> subset{};
  std::array<double, Shape.daughters> subsetMasses{};
  std::array<double, Shape.daughters> subsetCharges{};
  const auto count = leaves.size();
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto leaf = static_cast<std::uint32_t>(leaves[i]);
    subset[i] = momenta[leaf];
    subsetMasses[i] = masses[leaf];
    subsetCharges[i] = charges[leaf];
  }
  const auto indexOf = [&](std::uint32_t a) { return (3 * vertices) + (3 * static_cast<std::uint32_t>(leaves[a / 3])) + (a % 3); };
  return decayKinematics<Shape>(std::span<const Vec3D>{subset.data(), count}, std::span<const double>{subsetMasses.data(), count}, std::span<const double>{subsetCharges.data(), count}, [&](std::uint32_t a, std::uint32_t b) { return at(indexOf(a), indexOf(b)); });
}

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_DECAYOBSERVABLES_H_

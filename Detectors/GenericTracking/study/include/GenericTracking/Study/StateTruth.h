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

/// \file StateTruth.h
/// \brief A fitted state against its particle's MC crossing of the state's
///        sensor and its production point, with the records' columns of
///        both, and a particle's charge from its PDG code.

#ifndef GTRK_STUDY_STATETRUTH_H_
#define GTRK_STUDY_STATETRUTH_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Study/Alice/Hits.h"
#include "GenericTracking/Study/TrackComparison.h"

#include "SimulationDataFormat/O2DatabasePDG.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace o2::gtrk::study
{

/// The charge [e] of the species \a pdg, 0 for one O2's PDG table does not
/// have.
[[nodiscard]] inline double particleCharge(std::int32_t pdg)
{
  const auto* particle = o2::O2DatabasePDG::Instance()->GetParticle(pdg);
  return particle == nullptr ? 0. : particle->Charge() / 3.;
}

/// The mass [GeV] of the species \a pdg, 0 for one O2's PDG table does not
/// have.
[[nodiscard]] inline double particleMass(std::int32_t pdg)
{
  const auto* particle = o2::O2DatabasePDG::Instance()->GetParticle(pdg);
  return particle == nullptr ? 0. : particle->Mass();
}

/// A fitted state against its particle's MC crossing.
struct StateTruth {
  std::array<double, 5> residual{}; ///< fitted less true: loc0, loc1, phi, theta, q/p
  std::array<double, 5> sigma{};    ///< the fit's
  double pt = 0.;                   ///< the truth's [GeV]
  double momentum = 0.;             ///< the truth's [GeV]
  double fittedPt = 0.;             ///< [GeV]
  double ptSigma = 0.;              ///< of fittedPt, J C J^T over theta and q/p [GeV]
};

/// Where the straight MC segment from \a start to \a end crosses \a plane:
/// its loc0, loc1 there; none for a segment along the plane.
[[nodiscard]] inline std::optional<Vec2D> segmentCrossing(const TrackingSurface& plane, const Vec3D& start, const Vec3D& end)
{
  const Vec3D along{end[0] - start[0], end[1] - start[1], end[2] - start[2]};
  double step = 0.;
  Vec2D loc{};
  if (!lineCrossing(plane, start.data(), along.data(), step, loc.data())) {
    return std::nullopt;
  }
  return loc;
}

/// \a state of particle \a particle (of charge \a charge) against the
/// particle's MC crossing of the state's sensor, the one nearest the
/// measurement at \a row, on the plane the state is bound to
/// (TrackingGeometry::planeOf: a flat sensor's own at its measurement depth, a
/// curved sensor's tangent plane at the state's angle): where the MC
/// segment's normal coordinate is zero; its direction and momentum there.
/// None without the segment, for a neutral particle or a segment along the
/// plane.
template <DetectorLayout Det>
[[nodiscard]] std::optional<StateTruth> stateTruth(const TrackingGeometry<Det>& geometry, const HitIndex& hits, const TimeFrame<Det>& frame, const BoundTrackState& state, std::uint64_t particle, std::uint32_t row, double charge)
{
  const auto m = frame.measurement(row);
  const auto* segment = hits.crossing(particle, state.surface, {static_cast<double>(m.x), static_cast<double>(m.y), static_cast<double>(m.z)});
  if (segment == nullptr || exactlyEqual(charge, 0.)) {
    return std::nullopt;
  }
  const TrackingSurface plane = geometry.planeOf(state); // a copy: a curved sensor's is made on the spot
  const auto crossing = segmentCrossing(plane, segment->start, segment->end);
  if (!crossing) {
    return std::nullopt;
  }
  const auto& p = segment->momentum;
  StateTruth truth;
  truth.pt = std::hypot(p[0], p[1]);
  const double momentum = std::hypot(truth.pt, p[2]);
  truth.momentum = momentum;
  truth.residual = {static_cast<double>(state.par[kLoc0]) - (*crossing)[0], static_cast<double>(state.par[kLoc1]) - (*crossing)[1], toPMPiOf(static_cast<double>(state.par[kPhi]) - phiOf(p)), static_cast<double>(state.par[kTheta]) - std::atan2(truth.pt, p[2]), static_cast<double>(state.par[kQOverP]) - (charge / momentum)};
  for (std::uint32_t i = 0; i < 5; ++i) {
    truth.sigma[i] = sqrtClampedOf(static_cast<double>(state.covAt(i, i)));
  }
  // pT = |q| sin(theta) / |q/p|: d/dtheta = |q| cos(theta) / |q/p|, d/d(q/p) = -pT / (q/p).
  const auto theta = static_cast<double>(state.par[kTheta]);
  const auto qOverP = static_cast<double>(state.par[kQOverP]);
  const double absCharge = std::abs(charge);
  truth.fittedPt = absCharge * std::sin(theta) / std::abs(qOverP);
  const double dTheta = absCharge * std::cos(theta) / std::abs(qOverP);
  const double dQOverP = -truth.fittedPt / qOverP;
  const double variance = (dTheta * dTheta * static_cast<double>(state.covAt(kTheta, kTheta))) + (2. * dTheta * dQOverP * static_cast<double>(state.covAt(kTheta, kQOverP))) + (dQOverP * dQOverP * static_cast<double>(state.covAt(kQOverP, kQOverP)));
  truth.ptSigma = sqrtClampedOf(variance);
  return truth;
}

/// A record's columns of a fitted state against its MC crossing
/// (`stateColumns`); 0 without one.
struct StateColumns {
  std::array<float, 5> residual{}; ///< fitted less true: loc0, loc1, phi, theta, q/p
  std::array<float, 5> sigma{};    ///< the fit's
  float ptRel = 0.F;               ///< fitted pT over the crossing's, less 1

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("dLoc0", residual[0]);
    visit("dLoc1", residual[1]);
    visit("dPhi", residual[2]);
    visit("dTheta", residual[3]);
    visit("dQOverP", residual[4]);
    visit("sLoc0", sigma[0]);
    visit("sLoc1", sigma[1]);
    visit("sPhi", sigma[2]);
    visit("sTheta", sigma[3]);
    visit("sQOverP", sigma[4]);
    visit("dPtRel", ptRel);
  }
};

[[nodiscard]] inline StateColumns stateColumns(const StateTruth& truth)
{
  StateColumns result{.ptRel = static_cast<float>((truth.fittedPt / truth.pt) - 1.)};
  for (std::uint32_t i = 0; i < 5; ++i) {
    result.residual[i] = static_cast<float>(truth.residual[i]);
    result.sigma[i] = static_cast<float>(truth.sigma[i]);
  }
  return result;
}

/// A record's columns of a state on the perigee plane about its particle's
/// MC production point against the MC kinematics there (`perigeeTruth`);
/// NaN without one.
struct PerigeeColumns {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::array<float, 5> residual{kNaN, kNaN, kNaN, kNaN, kNaN}; ///< fitted less true: d0, z, phi, theta, q/p
  std::array<float, 5> sigma{kNaN, kNaN, kNaN, kNaN, kNaN};    ///< the fit's

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("perigeeD0", residual[0]);
    visit("perigeeZ", residual[1]);
    visit("perigeePhi", residual[2]);
    visit("perigeeTheta", residual[3]);
    visit("perigeeQOverP", residual[4]);
    visit("perigeeSD0", sigma[0]);
    visit("perigeeSZ", sigma[1]);
    visit("perigeeSPhi", sigma[2]);
    visit("perigeeSTheta", sigma[3]);
    visit("perigeeSQOverP", sigma[4]);
  }
};

/// \a state on the perigee plane about the production point of the particle
/// of \a truth and \a charge (`perigeePlaneOf`, BeamConstraint.h: loc0 the
/// signed transverse distance, the d0, loc1 the z) against its production
/// point and momentum.
[[nodiscard]] inline PerigeeColumns perigeeTruth(const BoundTrackState& state, const ParticleTruth& truth, double charge)
{
  const auto eta = static_cast<double>(truth.eta);
  const double momentum = static_cast<double>(truth.pt) * std::cosh(eta);
  const std::array<double, 5> residual{static_cast<double>(state.par[kLoc0]), static_cast<double>(state.par[kLoc1]) - static_cast<double>(truth.vz), toPMPiOf(static_cast<double>(state.par[kPhi]) - static_cast<double>(truth.phi)), static_cast<double>(state.par[kTheta]) - thetaOfEta(eta), static_cast<double>(state.par[kQOverP]) - (charge / momentum)};
  PerigeeColumns result;
  for (std::uint32_t i = 0; i < 5; ++i) {
    result.residual[i] = static_cast<float>(residual[i]);
    result.sigma[i] = static_cast<float>(sqrtClampedOf(static_cast<double>(state.covAt(i, i))));
  }
  return result;
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_STATETRUTH_H_

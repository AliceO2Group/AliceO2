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

/// \file DecayStudyTools.h
/// \brief What the decay studies on the tracker's tracks share: the V0
///        hypotheses (SecondaryVertexing.h's), the tracks' rows and the
///        daughter table filled from them on the event's threads, an
///        entry's displacement against a reference point, a candidate's fit
///        into a record, the fitted vertex against the true decay point, the
///        Armenteros-Podolanski variables, a mother's rapidities.

#ifndef GTRK_STUDY_DECAYSTUDYTOOLS_H_
#define GTRK_STUDY_DECAYSTUDYTOOLS_H_

#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Tracking/HypothesisRefit.h"
#include "GenericTracking/Study/StateTruth.h"
#include "GenericTracking/Study/TruthEvent.h"
#include "GenericTracking/Vertexing/DaughterTable.h"
#include "GenericTracking/Vertexing/DecayCandidateFit.h"
#include "GenericTracking/Vertexing/SecondaryVertexing.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace o2::gtrk::study
{

/// The V0s' mothers by PDG code: K0S, Lambda, anti-Lambda, the secondary
/// vertexing's pair channels in their order (`v0Hypotheses`).
inline constexpr std::array<std::int32_t, 3> kV0Mothers{310, 3122, -3122};

/// The V0 hypotheses in `kV0Mothers`' order: the secondary vertexing's pair
/// channels' (`secondaryVertexChannels`); std::logic_error where the channel
/// table has another order.
[[nodiscard]] inline std::array<DecayHypothesis, 3> v0Hypotheses()
{
  const auto channels = secondaryVertexChannels(SecondaryVertexSettings{});
  std::array<DecayHypothesis, 3> out;
  for (std::uint32_t k = 0; k < kV0Mothers.size(); ++k) {
    if (!channels[k].pair() || channels[k].pdg != kV0Mothers[k]) {
      throw std::logic_error("decay studies: the secondary vertexing's first channels are not the V0s");
    }
    out[k] = channels[k].hypothesis;
  }
  return out;
}

/// The daughter table's forEach on \a event's threads: body(i) for every i
/// below n.
template <DetectorLayout Det>
[[nodiscard]] auto eventForEach(const TruthEvent<Det>& event)
{
  return [&event](std::uint32_t n, const auto& body) {
    o2::gtrk::detail::parallelFor(*event.arena, 0U, n, 16, [&](std::uint32_t begin, std::uint32_t end) {
      for (std::uint32_t i = begin; i < end; ++i) {
        body(i);
      }
    });
  };
}

/// A track store's rows as the daughter table reads them: track t's
/// references [offsets[t], offsets[t + 1]) of `references`, in path order.
template <DetectorLayout Det>
struct FlatReferences {
  std::vector<std::uint32_t> offsets;
  std::vector<typename TrackStore<Det>::ReferenceRecord> references;
};

/// \a store's rows in its own track order.
template <DetectorLayout Det>
[[nodiscard]] FlatReferences<Det> storeReferences(const TrackStore<Det>& store)
{
  FlatReferences<Det> out;
  out.offsets.reserve(store.size() + 1U);
  out.offsets.push_back(0U);
  const auto& references = store.references();
  for (std::uint32_t t = 0; t < store.size(); ++t) {
    for (std::uint32_t k = 0; k < references.range(t).count; ++k) {
      out.references.push_back(references.read(t, k));
    }
    out.offsets.push_back(static_cast<std::uint32_t>(out.references.size()));
  }
  return out;
}

/// \a table begun for the tracks of \a rows, its pairs asked for by
/// \a request(table) and refitted on \a event's threads;
/// std::runtime_error naming \a study where it cannot be.
template <DetectorLayout Det, typename Request>
void fillDaughterTable(DaughterTable<Det>& table, const TruthEvent<Det>& event, const FlatReferences<Det>& rows, std::string_view study, const Request& request)
{
  if (table.begin(static_cast<std::uint32_t>(rows.offsets.size() - 1U)) != StageStatus::kComplete) {
    throw std::runtime_error(std::format("{}: no daughter table", study));
  }
  request(table);
  if (table.flush(eventForEach(event), 4096U, event.propagator, *event.geometry, *event.frame, std::span<const std::uint32_t>{rows.offsets}, std::span{rows.references}) != StageStatus::kComplete) {
    throw std::runtime_error(std::format("{}: the daughter table's flush failed", study));
  }
}

/// \a table's entries of the tracks of \a rows as the candidates' daughters.
template <DetectorLayout Det>
[[nodiscard]] DaughterSource<Det> daughterSource(const DaughterTable<Det>& table, const TruthEvent<Det>& event, const FlatReferences<Det>& rows)
{
  return {.table = &table, .trackOffsets = rows.offsets, .references = rows.references, .frame = event.frame, .geometry = event.geometry, .propagator = event.propagator};
}

/// Entry \a e's displacement against \a point: its impact parameters'
/// significance at its perigee about the point's transverse position,
/// S^2 = r^T (V + J C J^T)^-1 r -- r the transverse and longitudinal impact
/// parameters, V their covariance, C the point's, J their derivative by the
/// point (-u across, cot(theta) t - z along); NaN if the carry fails or the
/// matrix is singular.
template <DetectorLayout Det>
[[nodiscard]] double displacement(const DaughterSource<Det>& source, std::uint32_t e, const MeasuredPoint& point)
{
  const auto entries = source.table->view();
  HypothesisFit<> fit{.species = source.table->species()[entries.species[e]]};
  fit.innermost = entries.state[e];
  if (entries.mixture[e] >= 0) {
    fit.innermostMixture = source.table->mixture(static_cast<std::uint32_t>(entries.mixture[e]));
  }
  if (carryToPerigee(source.propagator, *source.geometry, source.innermostPlane(entries.track[e]), fit, static_cast<Scalar>(point.position[0]), static_cast<Scalar>(point.position[1])) != PropagationStatus::kOk) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const auto& perigee = fit.perigee;
  const std::array<double, 2> r{static_cast<double>(perigee.loc0()), static_cast<double>(perigee.loc1()) - point.position[2]};
  // The loc0 axis in global coordinates, from the plane itself.
  std::array<Scalar, 3> origin{};
  std::array<Scalar, 3> across{};
  surfaceToGlobal(fit.perigeePlane, 0.F, 0.F, origin.data());
  surfaceToGlobal(fit.perigeePlane, 1.F, 0.F, across.data());
  const auto phi = static_cast<double>(perigee.phi());
  const double cotTheta = 1. / std::tan(static_cast<double>(perigee.theta()));
  const std::array<std::array<double, 3>, 2> j{{{-(across[0] - origin[0]), -(across[1] - origin[1]), -(across[2] - origin[2])}, {cotTheta * std::cos(phi), cotTheta * std::sin(phi), -1.}}};
  std::array<double, 3> m{static_cast<double>(perigee.covAt(kLoc0, kLoc0)), static_cast<double>(perigee.covAt(kLoc0, kLoc1)), static_cast<double>(perigee.covAt(kLoc1, kLoc1))};
  const auto projected = [&](std::uint32_t a, std::uint32_t b) {
    double sum = 0.;
    for (std::uint32_t k = 0; k < 3; ++k) {
      for (std::uint32_t l = 0; l < 3; ++l) {
        sum += j[a][k] * point.covariance[covIndex(k, l)] * j[b][l];
      }
    }
    return sum;
  };
  m[0] += projected(0, 0);
  m[1] += projected(0, 1);
  m[2] += projected(1, 1);
  const double det = (m[0] * m[2]) - (m[1] * m[1]);
  if (!(det > 0.) || !(m[0] > 0.)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return ((r[0] * r[0] * m[2]) - (2. * r[0] * r[1] * m[1]) + (r[1] * r[1] * m[0])) / det;
}

/// The frame of a true flight from \a production to \a decay: along it,
/// across it in the transverse plane, and the third axis (along x across).
struct FlightFrame {
  Vec3D along{};
  Vec3D across{};
  Vec3D third{};
};

[[nodiscard]] inline FlightFrame flightFrame(const Vec3D& production, const Vec3D& decay)
{
  FlightFrame frame{.along = {decay[0] - production[0], decay[1] - production[1], decay[2] - production[2]}};
  const double flight = std::hypot(frame.along[0], frame.along[1], frame.along[2]);
  for (auto& component : frame.along) {
    component /= flight;
  }
  const double transverse = std::hypot(frame.along[0], frame.along[1]);
  frame.across = transverse > 0. ? Vec3D{-frame.along[1] / transverse, frame.along[0] / transverse, 0.} : Vec3D{1., 0., 0.};
  frame.third = crossOf(frame.along, frame.across);
  return frame;
}

/// A record's columns of a candidate's fit (`writeCandidateFit`):
/// its VertexFitStatus and iterations; with a converged fit its chi2, ndf
/// and mass [GeV], and with a point its flight from there [cm]; NaN
/// otherwise.
struct FitColumns {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint8_t status = 0U;
  std::uint8_t iterations = 0U;
  float chi2 = kNaN;
  std::int16_t ndf = 0;
  float mass = kNaN;
  float sMass = kNaN;
  float length = kNaN;
  float sLength = kNaN;
  float cosPointing = kNaN;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("status", status);
    visit("iterations", iterations);
    visit("chi2", chi2);
    visit("ndf", ndf);
    visit("mass", mass);
    visit("sMass", sMass);
    visit("length", length);
    visit("sLength", sLength);
    visit("cosPointing", cosPointing);
  }
};

/// A record's columns of a fitted vertex less the MC decay point
/// (`writeVertexResiduals`) [cm]: transverse distance and z difference,
/// then along and across the true flight with the fit's sigmas there; NaN
/// unfitted.
struct ResidualColumns {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  float dXY = kNaN;
  float dZ = kNaN;
  float dL = kNaN;
  float sL = kNaN;
  float dT = kNaN;
  float sT = kNaN;
  float dN = kNaN;
  float sN = kNaN;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("dXY", dXY);
    visit("dZ", dZ);
    visit("dL", dL);
    visit("sL", sL);
    visit("dT", dT);
    visit("sT", sT);
    visit("dN", dN);
    visit("sN", sN);
  }
};

/// \a fit's root vertex less the true \a decay point of a mother made at
/// \a production into \a record (`ResidualColumns` or a record of some of
/// those columns): the z difference (dZ), the transverse distance (dXY) if
/// the record has it, and, if the record has them, the residuals and the
/// fit's sigmas along and across the true flight (`FlightFrame`: dL, sL, dT,
/// sT, dN, sN) for the pulls.
template <typename Record>
void writeVertexResiduals(Record& record, const DecayVertexFitResult& fit, const Vec3D& production, const Vec3D& decay)
{
  const Vec3D d{fit.vertex[0] - decay[0], fit.vertex[1] - decay[1], fit.vertex[2] - decay[2]};
  if constexpr (requires { record.dXY; }) {
    record.dXY = static_cast<float>(std::hypot(d[0], d[1]));
  }
  record.dZ = static_cast<float>(d[2]);
  if constexpr (requires { record.dL; }) {
    const auto frame = flightFrame(production, decay);
    const auto project = [&](const Vec3D& axis, float& residual, float& sigma) {
      residual = static_cast<float>(dotOf(d, axis));
      sigma = static_cast<float>(sqrtClampedOf(decay_fit_detail::quadraticForm(axis, axis, 3, [&](std::uint32_t a, std::uint32_t b) { return fit.covarianceAt(a, b); })));
    };
    project(frame.along, record.dL, record.sL);
    project(frame.across, record.dT, record.sT);
    project(frame.third, record.dN, record.sN);
  }
}

/// The Armenteros-Podolanski variables of a two-prong fit's daughters at
/// their vertex, the first daughter the positive: alpha = (pL+ - pL-) /
/// (pL+ + pL-), pL each daughter's momentum along their sum, and qT the
/// first daughter's momentum across the sum [GeV].
struct Armenteros {
  float alpha = 0.F;
  float qT = 0.F;
};

[[nodiscard]] inline Armenteros armenteros(const DecayVertexFitResult& fit)
{
  std::array<Vec3D, 2> p{};
  for (std::uint32_t i = 0; i < p.size(); ++i) {
    const auto& m = fit.momenta[i];
    p[i] = decay_fit_detail::momentumOf<double>(m[0], m[1], m[2], decay_fit_detail::numeratorOf(fit.charges[i])).vector;
  }
  const Vec3D sum{p[0][0] + p[1][0], p[0][1] + p[1][1], p[0][2] + p[1][2]};
  const double norm = std::sqrt(dotOf(sum, sum));
  const double first = dotOf(p[0], sum) / norm;
  const double second = dotOf(p[1], sum) / norm;
  const auto across = crossOf(p[0], sum);
  return {.alpha = static_cast<float>((first - second) / (first + second)), .qT = static_cast<float>(std::sqrt(dotOf(across, across)) / norm)};
}

/// A particle's pseudorapidity and rapidity, its \a momentum and \a mass.
struct Rapidities {
  float eta = 0.F;
  float y = 0.F;
};

[[nodiscard]] inline Rapidities rapiditiesOf(const Vec3D& momentum, double mass)
{
  const double pt = std::hypot(momentum[0], momentum[1]);
  const double energy = std::sqrt(dotOf(momentum, momentum) + (mass * mass));
  return {.eta = static_cast<float>(pt > 0. ? etaOf(pt, momentum[2]) : std::copysign(std::numeric_limits<double>::infinity(), momentum[2])), .y = static_cast<float>(0.5 * std::log((energy + momentum[2]) / (energy - momentum[2])))};
}

/// \a result's fit into \a record's columns of the same names
/// (`FitColumns` or a record of those columns): its status and iterations;
/// with a converged fit its chi2, ndf, mass (and whether it has a point, if
/// the record has that column) and, with a point, its flight.
template <typename Record>
void writeCandidateFit(Record& record, const DecayCandidateResult& result)
{
  record.status = static_cast<std::uint8_t>(result.fit.status);
  record.iterations = result.fit.iterations;
  if (result.fit.status != VertexFitStatus::kOk) {
    return;
  }
  record.chi2 = static_cast<float>(result.fit.chi2);
  record.ndf = static_cast<std::int16_t>(result.fit.ndf);
  record.mass = static_cast<float>(result.kinematics.mass);
  record.sMass = static_cast<float>(result.kinematics.sMass);
  if constexpr (requires { record.hasPoint; }) {
    record.hasPoint = result.hasPoint ? 1U : 0U;
  }
  if (result.hasPoint) {
    record.length = static_cast<float>(result.flight.length);
    record.sLength = static_cast<float>(result.flight.sLength);
    record.cosPointing = static_cast<float>(result.flight.cosPointing);
  }
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_DECAYSTUDYTOOLS_H_

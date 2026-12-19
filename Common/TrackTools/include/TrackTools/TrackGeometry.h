// Copyright 2026-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

#ifndef ALICEO2_TRACKTOOLS_TRACKGEOMETRY_H_
#define ALICEO2_TRACKTOOLS_TRACKGEOMETRY_H_

/**
 * @file TrackGeometry.h
 * @brief Lightweight O2 track-geometry helpers for propagation to cylindrical radii and TPC row/sector-edge accounting.
 *
 * The header provides two related layers:
 *
 * 1. `o2::recohelpers`
 *    - propagation of an `o2::track::TrackPar` to a cylindrical radius;
 *    - H: fast analytic helix transport in a uniform Bz field;
 *    - K0: O2 `TrackPar` parameter propagation in Bz, without material correction;
 *    - derived global position/momentum, position azimuth, momentum azimuth, tan(lambda), and fractional sector position;
 *    - scalar and batch interfaces for primary-like and local O2 track parameters.
 *
 * 2. `o2::tpc::recohelpers`
 *    - TPC row sampling geometry from `o2::tpc::Mapper` (F6 centre correction pending);
 *    - H: analytic-helix row traversal;
 *    - L: stack-local linear approximation derived from helix endpoints;
 *    - K: O2 `Propagator` row traversal with `MatCorrType::USEMatCorrNONE`;
 *    - row counts, approximate track lengths, and 152-row masks for Crossed, Dead, Excluded, and Available rows;
 *    - configurable longitudinal, local-inclination, and active-pad-edge guard acceptance;
 *    - short scalar functions with every parameter explicit (`tpcNcl`, `tpcDead`, `tpcCrossed`, `tpcMaxRadius`,
 *      `tpcStatus` with suffix H, L or K, and `tpcDSectorAtR`), callable from C++ and from `TTree::Draw`;
 *    - boundaryCross: the dead-zone stretches of a track at the 18 sector boundaries, with crossing,
 *      angle, lost length (exact, parabolic, linear) and lost rows, in closed form without a loop over the rows;
 *      the crossings of the boundaries with their passage through the dead zone, and short functions `tpcCrossingN`,
 *      `tpcCrossingRadius`, `tpcCrossingAngle` (by index) and `tpcCrossingNInRange`, `tpcCrossingRadiusInRange`,
 *      `tpcCrossingAngleInRange` (by radius range) that count a crossing only if its passage reaches the TPC range, and
 *      `tpcRowsBelowRadius` for the rows before and after a crossing; the same short functions with suffix Local for
 *      a full track state (search from the helix point closest to the beam axis); `tpcCrossingsPrimaryBatch` and
 *      `tpcCrossingsLocalBatch` give all crossing outputs of many tracks from one crossing search per track, with
 *      explicit search radius and half-width (for Python through PyROOT);
 *    - compressed row masks (16, 32, 64 bits) of the rows with a cluster: `rowMaskBit` and the other definitions of the
 *      layout, and `nrowsCrossed16/32/64` (by rows) and `nrowsCrossedR16/32/64` (by radius) for the rows with a
 *      cluster in an interval.
 *
 * The row loops read the TPC row geometry from a table built once from the Mapper (`tpcRowGeometryTable()`) and the
 * sector rotation from a table of the 18 sector angles; the H and L evaluators pass the radial snp they already know to
 * the row classification, so it is not recomputed from angles for every row. The H and L row evaluators prepare the
 * helix of a track once (`TPCHelixTrajectory`: global state, circle centre and radius) and then only intersect it with
 * each row radius; the generic `getParametersAtRadiusH()` is unchanged. Within a stack the L evaluator first checks
 * whether the whole row range lies inside the acceptance and away from the active-pad edges; if so, all its rows are
 * Available and only their path lengths are computed (same result as the row-by-row classification).
 *
 * The TPC classification currently samples the Mapper's inner-row reference radius (F6: pad-centre correction pending).
 * `Dead` is defined by the physical Mapper active-pad boundary, while
 * `Excluded` is the additional configurable guard measured inward from that active-pad edge. The nominal 20-degree
 * sector boundary is not the guard reference.
 *
 * This header is intentionally self-contained and header-only so the same definitions can be used from compiled O2
 * code and from PyROOT/commissioning wrappers.
 *
 * @par Propagation hierarchy and implementation status
 *
 * The frozen TrackGeometry design distinguishes the following transport levels:
 *
 * - **H** — analytic helix, constant signed Bz, no material.
 *   Implemented for the generic state-at-radius API and for TPC row traversal.
 * - **L** — stack-local linear approximation.
 *   Implemented for the TPC row/length approximation path only.
 * - **K0** — O2 `TrackPar` / TrackParametrization, constant signed Bz, no material.
 *   Implemented for the generic state-at-radius API.
 * - **K1** — O2 `Propagator`, initialized O2 magnetic-field machinery, material OFF.
 *   The current TPC row evaluator named **K** already uses `Propagator` with
 *   `MatCorrType::USEMatCorrNONE` and therefore exercises the K1 transport ingredients for this bounded TPC-row use
 *   case. The common generic K0/K1/K2 state-at-radius dispatch and final public K1 naming are **not yet implemented**.
 * - **K2** — O2 `Propagator`, initialized O2 magnetic-field machinery, material ON.
 *   **Not yet implemented.** The production material mode and material-map initialization must be explicitly verified
 *   during K2 commissioning before this mode is exposed.
 *
 * The intended diagnostic decomposition is:
 * `H-K0` = implementation/convention closure,
 * `K1-K0` = realistic-field/Propagator effect,
 * `K2-K1` = material effect.
 *
 * Planned functionality is documented here deliberately so that the public contract is visible before implementation;
 * planned modes must not be presented by wrappers as available until the corresponding C++ path and validation exist.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstddef>
#include <vector>
#include <utility>

#include "CommonConstants/MathConstants.h"
#include "MathUtils/Utils.h"
#include "ReconstructionDataFormats/Track.h"
#include "TPCBase/Mapper.h"
#include "DetectorsBase/Propagator.h"

namespace o2::recohelpers
{

/** @brief Status returned by the cylindrical-radius track-parameter evaluators. */
enum class TrackParametersStatus : int32_t {
  OK = 0,
  InvalidInput = 1,
  UnreachableRadius = 2,
  WrongDirection = 3,
  PropagationFailed = 4,
  MomentumInvalid = 5
};

/** @brief Global track state evaluated at a requested cylindrical radius.
 *
 * Invalid components remain NaN. `valid()` is true only for `TrackParametersStatus::OK`.
 */
struct TrackParametersAtRadius {
  float gx = std::numeric_limits<float>::quiet_NaN();
  float gy = std::numeric_limits<float>::quiet_NaN();
  float gz = std::numeric_limits<float>::quiet_NaN();
  float px = std::numeric_limits<float>::quiet_NaN();
  float py = std::numeric_limits<float>::quiet_NaN();
  float pz = std::numeric_limits<float>::quiet_NaN();
  TrackParametersStatus status = TrackParametersStatus::InvalidInput;

  bool valid() const { return status == TrackParametersStatus::OK; }
};

/** @brief Global azimuth of the propagated position, atan2(y,x), or NaN for an invalid state. */
inline float statePhiPos(const TrackParametersAtRadius& state)
{
  return state.valid() ? std::atan2(state.gy, state.gx) : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Global azimuth of the propagated momentum, atan2(py,px), or NaN for an invalid state. */
inline float statePhiMom(const TrackParametersAtRadius& state)
{
  return state.valid() ? std::atan2(state.py, state.px) : std::numeric_limits<float>::quiet_NaN();
}

/** @brief tan(lambda)=pz/pT of the propagated state, or NaN for an invalid state. */
inline float stateTgl(const TrackParametersAtRadius& state)
{
  if (!state.valid()) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float pt = std::hypot(state.px, state.py);
  return pt > 0.f ? state.pz / pt : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Fractional azimuthal position inside a periodic sector pattern.
 *
 * @param phi Global azimuth [rad].
 * @param nSectors Number of equal azimuthal sectors.
 * @param sectorPhaseRad Azimuth corresponding to fractional sector coordinate 0.
 * @return Fractional sector coordinate in [0,1), or NaN for invalid input.
 *
 * This is a periodic coordinate, not a metric distance to the physical active-pad edge.
 */
inline float dSector(float phi, int nSectors = 18, float sectorPhaseRad = 0.f)
{
  if (!std::isfinite(phi) || !std::isfinite(sectorPhaseRad) || nSectors <= 0) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float x = 0.5f * nSectors * (phi - sectorPhaseRad) / o2::constants::math::PI;
  const float phase = x - std::floor(x);
  return phase < 1.f ? phase : 0.f;
}

/** @brief `dSector()` evaluated from the propagated global position azimuth. */
inline float stateDSector(const TrackParametersAtRadius& state, int nSectors = 18, float sectorPhaseRad = 0.f)
{
  return dSector(statePhiPos(state), nSectors, sectorPhaseRad);
}

/** @brief Build an O2 `TrackPar` from a reduced primary-like state.
 *
 * @param phi Momentum azimuth at the supplied vertex [rad].
 * @param tgl tan(lambda).
 * @param qpt Signed q/pT [(GeV/c)^-1].
 * @param vx,vy,vz Vertex coordinates [cm].
 *
 * The transverse momentum magnitude is reconstructed as 1/|qpt| and the charge sign from qpt.
 */
inline o2::track::TrackPar makeTrackParFromPrimaryApproximation(float phi, float tgl, float qpt,
                                                                float vx = 0.f, float vy = 0.f, float vz = 0.f)
{
  const float pt = 1.f / std::abs(qpt);
  const int charge = qpt >= 0.f ? 1 : -1;
  o2::track::TrackPar::dim3_t xyz{{vx, vy, vz}};
  o2::track::TrackPar::dim3_t pxyz{{pt * std::cos(phi), pt * std::sin(phi), pt * tgl}};
  return o2::track::TrackPar(xyz, pxyz, charge, false);
}

/// Backward-compatible reduced-primary constructor used by existing commissioning code.
inline o2::track::TrackPar makePrimaryTrackPar(float phi, float tgl, float qpt, float vz = 0.f)
{
  return makeTrackParFromPrimaryApproximation(phi, tgl, qpt, 0.f, 0.f, vz);
}

/** @brief Extract finite global position and momentum from an O2 `TrackPar`. */
inline bool extractGlobalState(const o2::track::TrackPar& track,
                               o2::track::TrackPar::dim3_t& xyz,
                               o2::track::TrackPar::dim3_t& pxyz)
{
  track.getXYZGlo(xyz);
  if (!track.getPxPyPzGlo(pxyz)) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(xyz[i]) || !std::isfinite(pxyz[i])) {
      return false;
    }
  }
  return true;
}

/** @brief Check whether the radial derivative is compatible with the requested propagation direction. */
inline bool directionMatches(o2::track::DirType dir, float drds)
{
  constexpr float eps = 1.e-6f;
  if (dir == o2::track::DirType::DirOutward) {
    return drds >= -eps;
  }
  if (dir == o2::track::DirType::DirInward) {
    return drds <= eps;
  }
  return true;
}

/** @brief H transport: analytic helix intersection with a cylindrical radius in uniform Bz.
 *
 * The implementation solves the transverse circle/circle intersection analytically, selects the first solution
 * compatible with the requested direction, and transports z with the constant input tan(lambda). Double precision is
 * used internally for the geometric construction, while the public state remains float.
 *
 * @param track Input O2 track parameters.
 * @param radius Target cylindrical radius [cm].
 * @param bzKG Uniform Bz field in O2 kG convention.
 * @param dir Required radial propagation direction.
 * @return Global state and status at the requested radius.
 */
inline TrackParametersAtRadius getParametersAtRadiusH(const o2::track::TrackPar& track, float radius, float bzKG,
                                                      o2::track::DirType dir = o2::track::DirType::DirOutward)
{
  TrackParametersAtRadius out;
  if (!(radius > 0.f) || !std::isfinite(radius) || !std::isfinite(bzKG) || !track.isValid()) {
    out.status = TrackParametersStatus::InvalidInput;
    return out;
  }

  o2::track::TrackPar::dim3_t xyz{}, pxyz{};
  if (!extractGlobalState(track, xyz, pxyz)) {
    out.status = TrackParametersStatus::MomentumInvalid;
    return out;
  }

  // Use double precision for the analytic construction even though TrackPar and
  // the public result are float-based.  For high-pT tracks the circle centre is
  // O(1/curvature) away while the requested detector radius is O(10^2 cm).
  // Performing the circle/circle intersection in float loses several microrad
  // through cancellation.  K0 is therefore the numerical oracle for the final
  // float state, while H keeps the fast analytic transport.
  const double x0 = static_cast<double>(xyz[0]);
  const double y0 = static_cast<double>(xyz[1]);
  const double z0 = static_cast<double>(xyz[2]);
  const double px0 = static_cast<double>(pxyz[0]);
  const double py0 = static_cast<double>(pxyz[1]);
  const double pz0 = static_cast<double>(pxyz[2]);
  const double targetR = static_cast<double>(radius);
  const double pt = std::hypot(px0, py0);
  if (!(pt > 0.) || !std::isfinite(pt)) {
    out.status = TrackParametersStatus::MomentumInvalid;
    return out;
  }

  const double phi0 = std::atan2(py0, px0);
  const double tgl = pz0 / pt;
  const double curv = static_cast<double>(track.getQ2Pt()) *
                      static_cast<double>(bzKG) *
                      static_cast<double>(o2::constants::math::B2C);
  constexpr double eps = 1.e-10;
  constexpr double curvEps = 1.e-12;
  const double twoPi = 2.0 * static_cast<double>(o2::constants::math::PI);

  bool foundAny = false;
  bool foundDirection = false;
  double bestSxy = std::numeric_limits<double>::infinity();
  double bestX = 0., bestY = 0., bestPhiMom = 0.;

  auto directionMatchesD = [&](double drds) {
    constexpr double dirEps = 1.e-10;
    if (dir == o2::track::DirType::DirOutward) {
      return drds >= -dirEps;
    }
    if (dir == o2::track::DirType::DirInward) {
      return drds <= dirEps;
    }
    return true;
  };

  auto consider = [&](double x, double y, double phiMom, double sxy) {
    if (!std::isfinite(sxy) || sxy < -eps) {
      return;
    }
    foundAny = true;
    sxy = std::max(0.0, sxy);
    const double drds = (x * std::cos(phiMom) + y * std::sin(phiMom)) / targetR;
    if (!directionMatchesD(drds)) {
      return;
    }
    foundDirection = true;
    if (sxy < bestSxy) {
      bestSxy = sxy;
      bestX = x;
      bestY = y;
      bestPhiMom = phiMom;
    }
  };

  if (std::abs(curv) < curvEps) {
    const double ux = px0 / pt, uy = py0 / pt;
    const double b = x0 * ux + y0 * uy;
    const double c = x0 * x0 + y0 * y0 - targetR * targetR;
    double disc = b * b - c;
    if (disc < -eps) {
      out.status = TrackParametersStatus::UnreachableRadius;
      return out;
    }
    disc = std::max(0.0, disc);
    const double root = std::sqrt(disc);
    for (const double sxy : {-b - root, -b + root}) {
      consider(x0 + sxy * ux, y0 + sxy * uy, phi0, sxy);
    }
  } else {
    const double xc = x0 - std::sin(phi0) / curv;
    const double yc = y0 + std::cos(phi0) / curv;
    const double rho = 1.0 / std::abs(curv);
    const double d = std::hypot(xc, yc);
    if (!(d > eps) || d > targetR + rho + eps || d < std::abs(targetR - rho) - eps) {
      out.status = TrackParametersStatus::UnreachableRadius;
      return out;
    }

    const double a = (targetR * targetR - rho * rho + d * d) / (2.0 * d);
    double h2 = targetR * targetR - a * a;
    if (h2 < -eps) {
      out.status = TrackParametersStatus::UnreachableRadius;
      return out;
    }
    h2 = std::max(0.0, h2);
    const double h = std::sqrt(h2);
    const double bx = a * xc / d, by = a * yc / d;
    const double ox = -yc * h / d, oy = xc * h / d;

    const std::array<std::array<double, 2>, 2> intersections{{{{bx + ox, by + oy}},
                                                              {{bx - ox, by - oy}}}};
    for (const auto& xy : intersections) {
      const double x = xy[0], y = xy[1];
      double sinPhi = curv * (x - xc);
      double cosPhi = -curv * (y - yc);
      const double norm = std::hypot(sinPhi, cosPhi);
      if (!(norm > 0.) || !std::isfinite(norm)) {
        continue;
      }
      sinPhi /= norm;
      cosPhi /= norm;
      const double phiMom = std::atan2(sinPhi, cosPhi);
      double delta = phiMom - phi0;
      if (curv > 0.) {
        while (delta < -eps) {
          delta += twoPi;
        }
      } else {
        while (delta > eps) {
          delta -= twoPi;
        }
      }
      consider(x, y, phiMom, delta / curv);
    }
  }

  if (!foundDirection || !std::isfinite(bestSxy)) {
    out.status = foundAny ? TrackParametersStatus::WrongDirection : TrackParametersStatus::UnreachableRadius;
    return out;
  }

  out.gx = static_cast<float>(bestX);
  out.gy = static_cast<float>(bestY);
  out.gz = static_cast<float>(z0 + bestSxy * tgl);
  out.px = static_cast<float>(pt * std::cos(bestPhiMom));
  out.py = static_cast<float>(pt * std::sin(bestPhiMom));
  out.pz = static_cast<float>(pz0);
  out.status = TrackParametersStatus::OK;
  return out;
}

/** @brief K0 transport: O2 `TrackPar` propagation to a cylindrical radius in Bz, without material correction.
 *
 * `getXatLabR()` locates the local-x target corresponding to the requested laboratory radius and
 * `propagateParamTo()` performs the O2 parameter transport. A state is reported as OK only when its final global
 * radius agrees with the requested cylinder within 2e-3 cm; an off-radius one-step result is PropagationFailed.
 * This path is used as an independent O2 transport reference for the fast analytic H implementation.
 *
 * @param track Input O2 track parameters.
 * @param radius Target cylindrical radius [cm].
 * @param bzKG Bz field in O2 kG convention.
 * @param dir Required radial propagation direction.
 * @return Global state and status at the requested radius.
 */
inline TrackParametersAtRadius getParametersAtRadiusK0(const o2::track::TrackPar& track, float radius, float bzKG,
                                                       o2::track::DirType dir = o2::track::DirType::DirOutward)
{
  TrackParametersAtRadius out;
  if (!(radius > 0.f) || !std::isfinite(radius) || !std::isfinite(bzKG) || !track.isValid()) {
    out.status = TrackParametersStatus::InvalidInput;
    return out;
  }

  float xAtR = 0.f;
  if (!track.getXatLabR(radius, xAtR, bzKG, dir)) {
    out.status = TrackParametersStatus::UnreachableRadius;
    return out;
  }

  auto propagated = track;
  if (!propagated.propagateParamTo(xAtR, bzKG)) {
    out.status = TrackParametersStatus::PropagationFailed;
    return out;
  }

  o2::track::TrackPar::dim3_t xyz{}, pxyz{};
  if (!extractGlobalState(propagated, xyz, pxyz)) {
    out.status = TrackParametersStatus::MomentumInvalid;
    return out;
  }

  // A successful internal TrackPar update is not sufficient: the returned
  // global state must actually lie on the requested cylinder (Architect A5).
  constexpr float radiusToleranceCm = 2.e-3f;
  const float resultRadius = std::hypot(xyz[0], xyz[1]);
  if (!std::isfinite(resultRadius) || std::abs(resultRadius - radius) > radiusToleranceCm) {
    out.status = TrackParametersStatus::PropagationFailed;
    return out;
  }

  out.gx = xyz[0];
  out.gy = xyz[1];
  out.gz = xyz[2];
  out.px = pxyz[0];
  out.py = pxyz[1];
  out.pz = pxyz[2];
  out.status = TrackParametersStatus::OK;
  return out;
}

/** @brief Backward-compatible scalar wrapper returning only the propagated position azimuth using K0. */
inline float phiAtRadius(const o2::track::TrackPar& track, float radius, float bzKG,
                         o2::track::DirType dir = o2::track::DirType::DirOutward)
{
  return statePhiPos(getParametersAtRadiusK0(track, radius, bzKG, dir));
}

/** @brief Backward-compatible scalar wrapper returning only the propagated fractional sector coordinate using K0. */
inline float dSectorAtRadius(const o2::track::TrackPar& track, float radius, float bzKG, int nSectors = 18,
                             o2::track::DirType dir = o2::track::DirType::DirOutward, float sectorPhaseRad = 0.f)
{
  return stateDSector(getParametersAtRadiusK0(track, radius, bzKG, dir), nSectors, sectorPhaseRad);
}

/** @brief Position azimuth at radius for the reduced primary-like parameterization, evaluated with K0. */
inline float primaryPhiAtRadius(float phi, float tgl, float qpt, float radius, float bzKG, float vz = 0.f)
{
  if (!std::isfinite(phi) || !std::isfinite(tgl) || !std::isfinite(qpt) || std::abs(qpt) < 1.e-12f) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  return phiAtRadius(makePrimaryTrackPar(phi, tgl, qpt, vz), radius, bzKG, o2::track::DirType::DirOutward);
}

/** @brief Fractional sector coordinate at radius for the reduced primary-like parameterization, evaluated with K0. */
inline float primaryDSectorAtRadius(float phi, float tgl, float qpt, float radius, float bzKG,
                                    int nSectors = 18, float vz = 0.f, float sectorPhaseRad = 0.f)
{
  const float phiR = primaryPhiAtRadius(phi, tgl, qpt, radius, bzKG, vz);
  return dSector(phiR, nSectors, sectorPhaseRad);
}

/** @brief Structure-of-arrays result for batch cylindrical-radius propagation.
 *
 * Besides the global position/momentum, the batch result stores commonly used derived observables and one status value
 * per input track.
 */
struct TrackParametersAtRadiusBatchResult {
  std::vector<float> gx, gy, gz, px, py, pz;
  std::vector<float> phiPos, phiMom, tgl, dSector;
  std::vector<int32_t> status;

  void resize(std::size_t n)
  {
    gx.resize(n);
    gy.resize(n);
    gz.resize(n);
    px.resize(n);
    py.resize(n);
    pz.resize(n);
    phiPos.resize(n);
    phiMom.resize(n);
    tgl.resize(n);
    dSector.resize(n);
    status.resize(n);
  }

  void set(std::size_t i, const TrackParametersAtRadius& state, int nSectors, float sectorPhaseRad)
  {
    gx[i] = state.gx;
    gy[i] = state.gy;
    gz[i] = state.gz;
    px[i] = state.px;
    py[i] = state.py;
    pz[i] = state.pz;
    phiPos[i] = statePhiPos(state);
    phiMom[i] = statePhiMom(state);
    tgl[i] = stateTgl(state);
    dSector[i] = stateDSector(state, nSectors, sectorPhaseRad);
    status[i] = static_cast<int32_t>(state.status);
  }
};

template <typename Evaluator>
inline TrackParametersAtRadiusBatchResult primaryTrackParametersAtRadiusBatch(
  const float* phi, const float* tgl, const float* qpt,
  const float* vx, const float* vy, const float* vz,
  std::size_t n, float radius, float bzKG, int nSectors, float sectorPhaseRad, Evaluator&& evaluate)
{
  TrackParametersAtRadiusBatchResult out;
  out.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (!phi || !tgl || !qpt || !std::isfinite(qpt[i]) || std::abs(qpt[i]) < 1.e-12f) {
      TrackParametersAtRadius invalid;
      invalid.status = TrackParametersStatus::InvalidInput;
      out.set(i, invalid, nSectors, sectorPhaseRad);
      continue;
    }
    const auto track = makeTrackParFromPrimaryApproximation(phi[i], tgl[i], qpt[i],
                                                            vx ? vx[i] : 0.f,
                                                            vy ? vy[i] : 0.f,
                                                            vz ? vz[i] : 0.f);
    out.set(i, evaluate(track, radius, bzKG), nSectors, sectorPhaseRad);
  }
  return out;
}

/** @brief Batch H transport for reduced primary-like inputs. */
inline TrackParametersAtRadiusBatchResult primaryTrackParametersAtRadiusHBatch(
  const float* phi, const float* tgl, const float* qpt,
  const float* vx, const float* vy, const float* vz,
  std::size_t n, float radius, float bzKG, int nSectors = 18, float sectorPhaseRad = 0.f)
{
  return primaryTrackParametersAtRadiusBatch(
    phi, tgl, qpt, vx, vy, vz, n, radius, bzKG, nSectors, sectorPhaseRad,
    [](const o2::track::TrackPar& track, float r, float bz) {
      return getParametersAtRadiusH(track, r, bz, o2::track::DirType::DirOutward);
    });
}

/** @brief Batch K0 transport for reduced primary-like inputs. */
inline TrackParametersAtRadiusBatchResult primaryTrackParametersAtRadiusK0Batch(
  const float* phi, const float* tgl, const float* qpt,
  const float* vx, const float* vy, const float* vz,
  std::size_t n, float radius, float bzKG, int nSectors = 18, float sectorPhaseRad = 0.f)
{
  return primaryTrackParametersAtRadiusBatch(
    phi, tgl, qpt, vx, vy, vz, n, radius, bzKG, nSectors, sectorPhaseRad,
    [](const o2::track::TrackPar& track, float r, float bz) {
      return getParametersAtRadiusK0(track, r, bz, o2::track::DirType::DirOutward);
    });
}

/** @brief Build an O2 `TrackPar` from the standard local O2 track parameterization. */
inline o2::track::TrackPar makeTrackParFromLocalParameters(float x, float alpha, float y, float z,
                                                           float snp, float tgl, float qpt, int absCharge = 1)
{
  o2::track::TrackPar::params_t par{{y, z, snp, tgl, qpt}};
  return o2::track::TrackPar(x, alpha, par, std::max(1, std::abs(absCharge)));
}

template <typename Evaluator>
inline TrackParametersAtRadiusBatchResult localTrackParametersAtRadiusBatch(
  const float* x, const float* alpha, const float* y, const float* z,
  const float* snp, const float* tgl, const float* qpt,
  std::size_t n, float radius, float bzKG, int nSectors, float sectorPhaseRad, Evaluator&& evaluate)
{
  TrackParametersAtRadiusBatchResult out;
  out.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (!x || !alpha || !y || !z || !snp || !tgl || !qpt) {
      TrackParametersAtRadius invalid;
      invalid.status = TrackParametersStatus::InvalidInput;
      out.set(i, invalid, nSectors, sectorPhaseRad);
      continue;
    }
    const auto track = makeTrackParFromLocalParameters(x[i], alpha[i], y[i], z[i], snp[i], tgl[i], qpt[i]);
    out.set(i, evaluate(track, radius, bzKG), nSectors, sectorPhaseRad);
  }
  return out;
}

/** @brief Batch H transport for tracks supplied in local O2 parameterization. */
inline TrackParametersAtRadiusBatchResult localTrackParametersAtRadiusHBatch(
  const float* x, const float* alpha, const float* y, const float* z,
  const float* snp, const float* tgl, const float* qpt,
  std::size_t n, float radius, float bzKG, int nSectors = 18, float sectorPhaseRad = 0.f)
{
  return localTrackParametersAtRadiusBatch(
    x, alpha, y, z, snp, tgl, qpt, n, radius, bzKG, nSectors, sectorPhaseRad,
    [](const o2::track::TrackPar& track, float r, float bz) {
      return getParametersAtRadiusH(track, r, bz, o2::track::DirType::DirOutward);
    });
}

/** @brief Batch K0 transport for tracks supplied in local O2 parameterization. */
inline TrackParametersAtRadiusBatchResult localTrackParametersAtRadiusK0Batch(
  const float* x, const float* alpha, const float* y, const float* z,
  const float* snp, const float* tgl, const float* qpt,
  std::size_t n, float radius, float bzKG, int nSectors = 18, float sectorPhaseRad = 0.f)
{
  return localTrackParametersAtRadiusBatch(
    x, alpha, y, z, snp, tgl, qpt, n, radius, bzKG, nSectors, sectorPhaseRad,
    [](const o2::track::TrackPar& track, float r, float bz) {
      return getParametersAtRadiusK0(track, r, bz, o2::track::DirType::DirOutward);
    });
}

/// Backward-compatible batch wrappers retained for existing commissioning notebooks/tests.
inline std::vector<float> primaryPhiAtRadiusBatch(const float* phi, const float* tgl, const float* qpt, const float* vz,
                                                  std::size_t n, float radius, float bzKG)
{
  auto batch = primaryTrackParametersAtRadiusK0Batch(phi, tgl, qpt, nullptr, nullptr, vz, n, radius, bzKG);
  return std::move(batch.phiPos);
}

inline std::vector<float> primaryDSectorAtRadiusBatch(const float* phi, const float* tgl, const float* qpt, const float* vz,
                                                      std::size_t n, float radius, float bzKG, int nSectors = 18,
                                                      float sectorPhaseRad = 0.f)
{
  auto batch = primaryTrackParametersAtRadiusK0Batch(phi, tgl, qpt, nullptr, nullptr, vz, n, radius, bzKG,
                                                     nSectors, sectorPhaseRad);
  return std::move(batch.dSector);
}

/** @brief Legacy compact batch result containing only position azimuth and fractional sector coordinate. */
struct PrimaryTrackGeometryBatchResult {
  std::vector<float> phi;
  std::vector<float> dSector;
};

inline PrimaryTrackGeometryBatchResult primaryTrackGeometryAtRadiusBatch(
  const float* phi, const float* tgl, const float* qpt, const float* vz,
  std::size_t n, float radius, float bzKG, int nSectors = 18, float sectorPhaseRad = 0.f)
{
  auto batch = primaryTrackParametersAtRadiusK0Batch(phi, tgl, qpt, nullptr, nullptr, vz, n, radius, bzKG,
                                                     nSectors, sectorPhaseRad);
  return {std::move(batch.phiPos), std::move(batch.dSector)};
}

} // namespace o2::recohelpers

namespace o2::tpc::recohelpers
{

/**
 * @name TPC row and sector-edge accounting
 *
 * These helpers evaluate the first outward TPC trajectory branch at sampled Mapper row radii and classify every accepted
 * crossed row using the physical active-pad edge plus an optional inward guard.
 */
///@{

/** @brief Status returned by the TPC row/sector-edge evaluators. */
enum class SectorEdgeStatus : int32_t {
  OK = 0,
  InvalidInput = 1,
  NoRowsCrossed = 2,
  PropagationFailed = 3,
  FieldNotInitialized = 4
};

/** @brief Reduced primary-track seed used by the TPC row evaluators.
 *
 * The seed assumes x=y=0 at the primary vertex. Bz follows the O2 kG convention.
 */
struct TPCPrimaryTrackSeed {
  float phi = 0.f;                                      // momentum azimuth at the primary vertex [rad]
  float tgl = 0.f;                                      // tan(lambda)
  float qpt = 0.f;                                      // signed q/pT [(GeV/c)^-1]
  float vz = 0.f;                                       // primary vertex z [cm]
  float bzKG = std::numeric_limits<float>::quiet_NaN(); // signed O2 field convention [kG]; must be supplied
};

/** @brief Configuration for TPC row acceptance and sector-edge classification.
 *
 * A row is `Crossed` only when its row-centre cylindrical surface is reached on the first outward trajectory branch and
 * the propagated state satisfies:
 *   - |z| <= `zMaxCm`;
 *   - |snp| < `maxSnp`.
 *
 * The row-reachability limit uses radial-frame `snp = sin(phiMom-phiPos)` from global position/momentum
 * azimuths. This is invariant under O2 tracking-frame rotation; the Mapper sector frame remains in use only
 * for local-y active-pad-edge classification.
 * Rows outside this acceptance are not Crossed and therefore are not Dead, Excluded, or Available.
 *
 * Every Crossed row belongs to exactly one of three mutually exclusive classes:
 *   - `Dead`: row-centre position lies outside the Mapper active-pad boundary; independent of guard width.
 *   - `Excluded`: position is inside the active-pad boundary but closer than the configured guard to that boundary.
 *   - `Available`: neither Dead nor Excluded.
 *
 * Therefore, independently for row counts, masks, and approximate lengths:
 * `Crossed = Dead + Excluded + Available`.
 *
 * `guardLowerCm` and `guardUpperCm` are measured inward from the physical active-pad edge on the negative and positive
 * local-y sides respectively. They are not measured from the nominal 20-degree sector boundary.
 */
struct TPCSectorEdgeConfig {
  float guardLowerCm = 0.f; // active-side exclusion adjacent to negative local-y edge
  float guardUpperCm = 0.f; // active-side exclusion adjacent to positive local-y edge
  float zMaxCm = 250.f;     // symmetric TPC longitudinal acceptance |z| <= zMaxCm
  float maxSnp = 0.9f;      // radial-frame |sin(phiMom-phiPos)| < maxSnp; not O2 TrackPar::getSnp()
};

/** @brief Result of one TPC row/sector-edge evaluation.
 *
 * `nRows*` count accepted row-centre intersections. `length*Cm` accumulates the corresponding approximate track length
 * as radial row thickness multiplied by ds/dr. The four 152-row masks deliberately retain redundant information so the
 * partition identity can be checked directly.
 *
 * `maxRadiusCm` is the radius of the last accepted sampled row; NaN if none. It is not the continuous
 * mathematical turning radius of a helix and is not a propagation-failure sentinel.
 * `firstDeadRow` and `lastDeadRow` delimit the first/last crossed rows classified outside the active-pad boundary;
 * they remain -1 when no Dead row is found.
 */
struct TPCSectorEdgeResult {
  float lengthCrossedCm = 0.f;
  float lengthDeadCm = 0.f;
  float lengthExcludedCm = 0.f;
  float lengthAvailableCm = 0.f;
  float maxRadiusCm = std::numeric_limits<float>::quiet_NaN(); // last accepted row radius [cm], not turning radius

  uint16_t nRowsCrossed = 0;
  uint16_t nRowsDead = 0;
  uint16_t nRowsExcluded = 0;
  uint16_t nRowsAvailable = 0;

  std::array<uint32_t, 5> crossedMask{};
  std::array<uint32_t, 5> deadMask{};
  std::array<uint32_t, 5> excludedMask{};
  std::array<uint32_t, 5> availableMask{};

  int16_t firstDeadRow = -1;
  int16_t lastDeadRow = -1;
  SectorEdgeStatus status = SectorEdgeStatus::OK;
};

/** @brief Structure-of-arrays batch result for the TPC row/sector-edge evaluators.
 *
 * The batch API exposes counts, approximate lengths, and status. Per-row masks remain available from the scalar API.
 */
struct TPCSectorEdgeBatchResult {
  std::vector<float> lengthCrossedCm;
  std::vector<float> lengthDeadCm;
  std::vector<float> lengthExcludedCm;
  std::vector<float> lengthAvailableCm;
  std::vector<float> maxRadiusCm;

  std::vector<int16_t> nRowsCrossed;
  std::vector<int16_t> nRowsDead;
  std::vector<int16_t> nRowsExcluded;
  std::vector<int16_t> nRowsAvailable;

  std::vector<int32_t> status;

  void resize(std::size_t n)
  {
    lengthCrossedCm.resize(n);
    lengthDeadCm.resize(n);
    lengthExcludedCm.resize(n);
    lengthAvailableCm.resize(n);
    maxRadiusCm.resize(n);
    nRowsCrossed.resize(n);
    nRowsDead.resize(n);
    nRowsExcluded.resize(n);
    nRowsAvailable.resize(n);
    status.resize(n);
  }

  void set(std::size_t i, const TPCSectorEdgeResult& r)
  {
    lengthCrossedCm[i] = r.lengthCrossedCm;
    lengthDeadCm[i] = r.lengthDeadCm;
    lengthExcludedCm[i] = r.lengthExcludedCm;
    lengthAvailableCm[i] = r.lengthAvailableCm;
    maxRadiusCm[i] = r.maxRadiusCm;
    nRowsCrossed[i] = static_cast<int16_t>(r.nRowsCrossed);
    nRowsDead[i] = static_cast<int16_t>(r.nRowsDead);
    nRowsExcluded[i] = static_cast<int16_t>(r.nRowsExcluded);
    nRowsAvailable[i] = static_cast<int16_t>(r.nRowsAvailable);
    status[i] = static_cast<int32_t>(r.status);
  }
};

/** @brief Internal global trajectory sample at one TPC row-centre radius.
 *
 * `snpRadial` = sin(phiMom-phiPos) is optional. An evaluator that knows it sets it, and then `phiPos` must be the
 * position azimuth of (x, y); the row classification then uses both directly instead of recomputing them with atan2.
 * When it is NaN (the K evaluator), the classification computes them from x, y and phiMom as before.
 */
struct TrajectoryPoint {
  float x = 0.f;
  float y = 0.f;
  float z = 0.f;
  float phiPos = 0.f;
  float phiMom = 0.f;
  float dsDr = 0.f;
  float snpRadial = std::numeric_limits<float>::quiet_NaN();
  bool valid = false;
};

/** @brief Debug-only row state; trajectory[row] is the state at that sampled TPC row.
 * Append even the first state rejected by maxSnp. With tracing disabled no momentum conversion is performed.
 */
inline void appendTrajectoryState(std::vector<o2::recohelpers::TrackParametersAtRadius>& trajectory,
                                  const TrajectoryPoint& p, float qpt, float tgl)
{
  const float pt = 1.f / std::abs(qpt);
  trajectory.push_back({p.x, p.y, p.z, pt * std::cos(p.phiMom), pt * std::sin(p.phiMom),
                        pt * tgl, o2::recohelpers::TrackParametersStatus::OK});
}

/** @brief Set one of the 152 TPC row bits in the five-word row mask. */
inline void setMaskBit(std::array<uint32_t, 5>& mask, int row)
{
  mask[row >> 5] |= uint32_t(1) << (row & 31);
}

/** @brief Return the Mapper pad-region index containing a global TPC row, or -1 if none. */
inline int regionForRow(const o2::tpc::Mapper& mapper, int row)
{
  for (int i = 0; i < mapper.getNumberOfPadRegions(); ++i) {
    const auto& r = mapper.getPadRegionInfo(i);
    const int first = r.getGlobalRowOffset(), last = first + r.getNumberOfPadRows();
    if (row >= first && row < last) {
      return i;
    }
  }
  return -1;
}

/** @brief Current sampled TPC row radius [cm]; F6 physical pad-centre correction remains pending. */
inline float rowRadius(const o2::tpc::Mapper& mapper, int row)
{
  const int ireg = regionForRow(mapper, row);
  if (ireg < 0) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const auto& r = mapper.getPadRegionInfo(ireg);
  return r.getRadiusFirstRow() + (row - r.getGlobalRowOffset()) * r.getPadHeight();
}

/** @brief Radial row thickness, taken from the Mapper pad height [cm]. */
inline float rowLengthRadial(const o2::tpc::Mapper& mapper, int row)
{
  const int ireg = regionForRow(mapper, row);
  return ireg < 0 ? 0.f : mapper.getPadRegionInfo(ireg).getPadHeight();
}

/** @brief Active half-width of one TPC row in local-y from Mapper pad count and pad width [cm]. */
inline float rowActiveHalfWidth(const o2::tpc::Mapper& mapper, int row)
{
  const int ireg = regionForRow(mapper, row);
  if (ireg < 0) {
    return 0.f;
  }
  const auto& r = mapper.getPadRegionInfo(ireg);
  return 0.5f * mapper.getNumberOfPadsInRowSector(row) * r.getPadWidth();
}

/** @brief Geometry of one TPC row [cm], as returned by rowRadius(), rowLengthRadial() and rowActiveHalfWidth(). */
struct TPCRowGeometry {
  float radiusCm = 0.f;          // sampled row radius
  float padHeightCm = 0.f;       // radial row thickness
  float activeHalfWidthCm = 0.f; // active half-width in sector-local y
  // min over this row and the following rows of the same stack (equal pad height) of activeHalfWidthCm / radiusCm;
  // used by the L evaluator to prove that a range of rows lies inside the active area
  float minHalfWidthOverRadiusToStackEnd = 0.f;
};

/** @brief Table of all TPC rows, built once from the Mapper with rowRadius(), rowLengthRadial() and rowActiveHalfWidth().
 *
 * The row loops read this table instead of searching the Mapper pad regions several times for every row; the values
 * are identical. Initialization is thread-safe (function-local static).
 */
inline const std::vector<TPCRowGeometry>& tpcRowGeometryTable()
{
  static const std::vector<TPCRowGeometry> table = [] {
    const auto& mapper = o2::tpc::Mapper::instance();
    std::vector<TPCRowGeometry> rows(std::max(0, static_cast<int>(mapper.getNumberOfRows())));
    for (int row = 0; row < static_cast<int>(rows.size()); ++row) {
      rows[row].radiusCm = rowRadius(mapper, row);
      rows[row].padHeightCm = rowLengthRadial(mapper, row);
      rows[row].activeHalfWidthCm = rowActiveHalfWidth(mapper, row);
    }
    // suffix minimum of halfWidth/radius within each stack; stacks are grouped exactly as in sectorEdgeStackLinear()
    for (int row = static_cast<int>(rows.size()) - 1; row >= 0; --row) {
      const float q = rows[row].radiusCm > 0.f ? rows[row].activeHalfWidthCm / rows[row].radiusCm : 0.f;
      const bool sameStackAsNext = row + 1 < static_cast<int>(rows.size()) &&
                                   std::abs(rows[row + 1].padHeightCm - rows[row].padHeightCm) < 1.e-6f;
      rows[row].minHalfWidthOverRadiusToStackEnd =
        sameStackAsNext ? std::min(q, rows[row + 1].minHalfWidthOverRadiusToStackEnd) : q;
    }
    return rows;
  }();
  return table;
}

/** @brief sin and cos of the 18 sector-centre angles `o2::math_utils::sector2Angle(sector)`, computed once. */
struct TPCSectorAngleTable {
  std::array<float, o2::constants::math::NSectors> sinAlpha{};
  std::array<float, o2::constants::math::NSectors> cosAlpha{};
};

inline const TPCSectorAngleTable& tpcSectorAngleTable()
{
  static const TPCSectorAngleTable table = [] {
    TPCSectorAngleTable t;
    for (int sector = 0; sector < o2::constants::math::NSectors; ++sector) {
      const float alpha = o2::math_utils::sector2Angle(sector);
      t.sinAlpha[sector] = std::sin(alpha);
      t.cosAlpha[sector] = std::cos(alpha);
    }
    return t;
  }();
  return table;
}

/** @brief Radial-frame sin(phiMom-phiPos); independent of the O2 TrackPar alpha rotation.
 *
 * This is the row-stopping convention ratified for PHASE_0_3. The Mapper sector-local
 * inclination (phiMom-alphaSector) is distinct and does not control row reachability.
 */
inline float trajectoryRadialSnp(const TrajectoryPoint& p)
{
  if (!p.valid) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  if (std::isfinite(p.snpRadial)) {
    return p.snpRadial; // supplied by the H and L evaluators
  }
  if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.phiMom)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  return std::sin(p.phiMom - std::atan2(p.y, p.x));
}

/** @brief Backward-compatible internal spelling; use trajectoryRadialSnp for new code. */
inline float trajectoryLocalSnp(const TrajectoryPoint& p) { return trajectoryRadialSnp(p); }

/** @brief True when a valid row-centre trajectory point satisfies the configured z and snp acceptance. */
inline bool rowWithinAcceptance(const TrajectoryPoint& p, const TPCSectorEdgeConfig& cfg)
{
  const float snp = trajectoryRadialSnp(p);
  return p.valid && std::isfinite(p.z) && std::abs(p.z) <= cfg.zMaxCm &&
         std::isfinite(snp) && std::abs(snp) < cfg.maxSnp;
}

/** @brief True when the radial-frame inclination reaches the configured stopping boundary. */
inline bool reachedMaxSnp(const TrajectoryPoint& p, const TPCSectorEdgeConfig& cfg)
{
  const float snp = trajectoryRadialSnp(p);
  return std::isfinite(snp) && std::abs(snp) >= cfg.maxSnp;
}

/** @brief Validate the complete input state and report its global reference radius.
 * An outward-only row query does not back-propagate to rows inside this radius.
 */
inline bool trackOutwardReference(const o2::track::TrackPar& track, float& radius)
{
  o2::track::TrackPar::dim3_t xyz{}, pxyz{};
  if (!track.isValid() || !o2::recohelpers::extractGlobalState(track, xyz, pxyz)) {
    return false;
  }
  radius = std::hypot(xyz[0], xyz[1]);
  if (!std::isfinite(radius) || !std::isfinite(track.getQ2Pt()) ||
      std::abs(track.getQ2Pt()) < 1.e-12f) {
    return false;
  }
  // Negative radial motion at the supplied reference is not the first outward branch.
  return radius < 1.e-5f || xyz[0] * pxyz[0] + xyz[1] * pxyz[1] >= 0.f;
}

/** @brief Analytic helix (H) of one track in uniform Bz, prepared once and then sampled at many TPC row radii.
 *
 * The constructor does the per-track part of `o2::recohelpers::getParametersAtRadiusH()` once: global position and
 * momentum, momentum azimuth, tan(lambda), curvature, circle centre, radius and centre distance (same expressions, double
 * precision). `at(radius)` solves only the circle/cylinder intersection with the same first-outward-branch selection;
 * the momentum direction at the intersection comes from the circle geometry, and the radial snp and ds/dr follow
 * algebraically from position and direction, without angle round trips. Positions are identical to
 * getParametersAtRadiusH(); snp, z and ds/dr agree to float rounding.
 */
class TPCHelixTrajectory
{
 public:
  TPCHelixTrajectory(const o2::track::TrackPar& track, float bzKG)
  {
    if (!std::isfinite(bzKG) || !track.isValid()) {
      return;
    }
    o2::track::TrackPar::dim3_t xyz{}, pxyz{};
    if (!o2::recohelpers::extractGlobalState(track, xyz, pxyz)) {
      return;
    }
    mX0 = static_cast<double>(xyz[0]);
    mY0 = static_cast<double>(xyz[1]);
    mZ0 = static_cast<double>(xyz[2]);
    const double px0 = static_cast<double>(pxyz[0]);
    const double py0 = static_cast<double>(pxyz[1]);
    const double pz0 = static_cast<double>(pxyz[2]);
    const double pt = std::hypot(px0, py0);
    if (!(pt > 0.) || !std::isfinite(pt)) {
      return;
    }
    mPhi0 = std::atan2(py0, px0);
    mSinPhi0 = std::sin(mPhi0);
    mCosPhi0 = std::cos(mPhi0);
    mTgl = pz0 / pt;
    mCurv = static_cast<double>(track.getQ2Pt()) * static_cast<double>(bzKG) *
            static_cast<double>(o2::constants::math::B2C);
    mStraight = std::abs(mCurv) < 1.e-12;
    if (mStraight) {
      mUx = px0 / pt;
      mUy = py0 / pt;
    } else {
      mXc = mX0 - mSinPhi0 / mCurv;
      mYc = mY0 + mCosPhi0 / mCurv;
      mRho = 1.0 / std::abs(mCurv);
      mD = std::hypot(mXc, mYc);
    }
    const float tglF = static_cast<float>(pz0 / pt);
    mPathPerTransverse = std::sqrt(1.f + tglF * tglF);
    mValid = true;
  }

  bool valid() const { return mValid; }

  /** @brief Trajectory point on the first outward branch at cylindrical radius `radius` [cm]; invalid if unreachable. */
  TrajectoryPoint at(float radius) const
  {
    TrajectoryPoint p;
    if (!mValid || !(radius > 0.f) || !std::isfinite(radius)) {
      return p;
    }
    constexpr double eps = 1.e-10;
    constexpr double dirEps = 1.e-10;
    const double targetR = static_cast<double>(radius);
    bool found = false;
    double bestSxy = std::numeric_limits<double>::infinity();
    double bestX = 0., bestY = 0., bestSin = 0., bestCos = 0., bestPhiMom = 0.;

    if (mStraight) {
      const double b = mX0 * mUx + mY0 * mUy;
      const double c = mX0 * mX0 + mY0 * mY0 - targetR * targetR;
      double disc = b * b - c;
      if (disc < -eps) {
        return p;
      }
      const double root = std::sqrt(std::max(0.0, disc));
      for (const double s : {-b - root, -b + root}) {
        if (!std::isfinite(s) || s < -eps) {
          continue;
        }
        const double x = mX0 + s * mUx, y = mY0 + s * mUy;
        if ((x * mCosPhi0 + y * mSinPhi0) / targetR < -dirEps) {
          continue; // not outward
        }
        if (std::max(0.0, s) < bestSxy) {
          found = true;
          bestSxy = std::max(0.0, s);
          bestX = x;
          bestY = y;
          bestSin = mSinPhi0;
          bestCos = mCosPhi0;
          bestPhiMom = mPhi0;
        }
      }
    } else {
      if (!(mD > eps) || mD > targetR + mRho + eps || mD < std::abs(targetR - mRho) - eps) {
        return p;
      }
      const double a = (targetR * targetR - mRho * mRho + mD * mD) / (2.0 * mD);
      double h2 = targetR * targetR - a * a;
      if (h2 < -eps) {
        return p;
      }
      const double h = std::sqrt(std::max(0.0, h2));
      const double bx = a * mXc / mD, by = a * mYc / mD;
      const double ox = -mYc * h / mD, oy = mXc * h / mD;
      const double twoPi = 2.0 * static_cast<double>(o2::constants::math::PI);
      for (int k = 0; k < 2; ++k) {
        const double x = k == 0 ? bx + ox : bx - ox;
        const double y = k == 0 ? by + oy : by - oy;
        double sinPhi = mCurv * (x - mXc);
        double cosPhi = -mCurv * (y - mYc);
        const double norm = std::sqrt(sinPhi * sinPhi + cosPhi * cosPhi);
        if (!(norm > 0.) || !std::isfinite(norm)) {
          continue;
        }
        sinPhi /= norm;
        cosPhi /= norm;
        if ((x * cosPhi + y * sinPhi) / targetR < -dirEps) {
          continue; // not outward: no path length needed
        }
        const double phiMom = std::atan2(sinPhi, cosPhi);
        double delta = phiMom - mPhi0;
        if (mCurv > 0.) {
          while (delta < -eps) {
            delta += twoPi;
          }
        } else {
          while (delta > eps) {
            delta -= twoPi;
          }
        }
        const double sxy = delta / mCurv;
        if (!std::isfinite(sxy) || sxy < -eps) {
          continue;
        }
        if (std::max(0.0, sxy) < bestSxy) {
          found = true;
          bestSxy = std::max(0.0, sxy);
          bestX = x;
          bestY = y;
          bestSin = sinPhi;
          bestCos = cosPhi;
          bestPhiMom = phiMom;
        }
      }
    }
    if (!found) {
      return p;
    }
    p.x = static_cast<float>(bestX);
    p.y = static_cast<float>(bestY);
    p.z = static_cast<float>(mZ0 + bestSxy * mTgl);
    p.phiPos = std::atan2(p.y, p.x);
    p.phiMom = static_cast<float>(bestPhiMom);
    // radial-frame inclination from position and direction: sin and cos of (phiMom - phiPos)
    p.snpRadial = static_cast<float>((bestX * bestSin - bestY * bestCos) / targetR);
    const float c = static_cast<float>(std::abs(bestX * bestCos + bestY * bestSin) / targetR);
    p.dsDr = mPathPerTransverse / std::max(c, 1.e-6f);
    p.valid = std::isfinite(p.dsDr);
    return p;
  }

 private:
  bool mValid = false;
  bool mStraight = false;
  double mX0 = 0., mY0 = 0., mZ0 = 0., mPhi0 = 0., mSinPhi0 = 0., mCosPhi0 = 1., mTgl = 0., mCurv = 0.;
  double mUx = 0., mUy = 0., mXc = 0., mYc = 0., mRho = 0., mD = 0.;
  float mPathPerTransverse = 1.f; // ds/dr_transverse = sqrt(1 + tgl^2)
};

/** @brief One TPC row trajectory sample from a complete O2 local five-parameter track (analytic helix).
 * For many radii of the same track construct one TPCHelixTrajectory and call at() instead. */
inline TrajectoryPoint helixAtRadius(const o2::track::TrackPar& track, float radius, float bzKG)
{
  return TPCHelixTrajectory(track, bzKG).at(radius);
}

/** @brief Legacy reduced-primary adapter to the same complete-track H implementation. */
inline TrajectoryPoint primaryHelixAtRadius(const TPCPrimaryTrackSeed& seed, float radius)
{
  if (!std::isfinite(seed.phi) || !std::isfinite(seed.tgl) || !std::isfinite(seed.qpt) ||
      !std::isfinite(seed.bzKG) || std::abs(seed.qpt) < 1.e-12f) {
    return {};
  }
  return helixAtRadius(o2::recohelpers::makeTrackParFromPrimaryApproximation(
                         seed.phi, seed.tgl, seed.qpt, 0.f, 0.f, seed.vz),
                       radius, seed.bzKG);
}

/** @brief Apply acceptance and classify one crossed row as Dead, Excluded, or Available.
 *
 * The physical active-pad edge is `N_pads(row) * padWidth / 2` in sector-local y. A point outside that edge is Dead.
 * Otherwise the side-dependent guard is measured inward from that edge; points inside the guard are Excluded and the
 * remaining crossed rows are Available.
 *
 * This function updates row counts, approximate lengths, row masks, and first/last Dead row consistently.
 */
inline void accumulateRow(const o2::tpc::Mapper& mapper, int row, const TrajectoryPoint& p, float rowLength,
                          const TPCSectorEdgeConfig& cfg, TPCSectorEdgeResult& out)
{
  if (!rowWithinAcceptance(p, cfg) || !std::isfinite(rowLength) || rowLength <= 0.f) {
    return;
  }

  const auto& rows = tpcRowGeometryTable();
  if (row < 0 || row >= static_cast<int>(rows.size())) {
    return;
  }
  (void)mapper; // the row geometry comes from tpcRowGeometryTable(), built from the same Mapper instance

  // Position azimuth: phiPos when the evaluator supplied snpRadial (then phiPos is the azimuth of x, y), else atan2.
  float phi = std::isfinite(p.snpRadial) ? p.phiPos : std::atan2(p.y, p.x);
  o2::math_utils::detail::bringToPMPi(phi);
  const int sector = o2::math_utils::angle2Sector(phi);
  float sinAlpha, cosAlpha;
  if (sector >= 0 && sector < o2::constants::math::NSectors) {
    sinAlpha = tpcSectorAngleTable().sinAlpha[sector];
    cosAlpha = tpcSectorAngleTable().cosAlpha[sector];
  } else {
    const float alpha = o2::math_utils::sector2Angle(sector);
    sinAlpha = std::sin(alpha);
    cosAlpha = std::cos(alpha);
  }
  const float localY = -p.x * sinAlpha + p.y * cosAlpha;
  const float halfWidth = rows[row].activeHalfWidthCm;
  const float edgeDistance = halfWidth - std::abs(localY);
  const float guard = localY < 0.f ? cfg.guardLowerCm : cfg.guardUpperCm;

  ++out.nRowsCrossed;
  out.maxRadiusCm = rows[row].radiusCm;
  out.lengthCrossedCm += rowLength;
  setMaskBit(out.crossedMask, row);

  if (edgeDistance < 0.f) {
    ++out.nRowsDead;
    out.lengthDeadCm += rowLength;
    setMaskBit(out.deadMask, row);
    if (out.firstDeadRow < 0) {
      out.firstDeadRow = row;
    }
    out.lastDeadRow = row;
  } else if (edgeDistance < guard) {
    ++out.nRowsExcluded;
    out.lengthExcludedCm += rowLength;
    setMaskBit(out.excludedMask, row);
  } else {
    ++out.nRowsAvailable;
    out.lengthAvailableCm += rowLength;
    setMaskBit(out.availableMask, row);
  }
}

/** @brief H row evaluator: analytic helix sampled at the current Mapper row radii.
 *
 * Rows are processed from inner to outer radius. Evaluation stops when radial |snp| reaches `cfg.maxSnp`.
 * The result uses the common Crossed/Dead/Excluded/Available classification in `accumulateRow()`.
 */
inline TPCSectorEdgeResult sectorEdgeHelixRows(const o2::track::TrackPar& track, float bzKG, const TPCSectorEdgeConfig& cfg = {},
                                               std::vector<o2::recohelpers::TrackParametersAtRadius>* trajectory = nullptr)
{
  TPCSectorEdgeResult out;
  if (trajectory) {
    trajectory->clear();
  }
  float startRadius = 0.f;
  if (!std::isfinite(bzKG) || !trackOutwardReference(track, startRadius)) {
    out.status = SectorEdgeStatus::InvalidInput;
    return out;
  }
  const auto& mapper = o2::tpc::Mapper::instance();
  const auto& rows = tpcRowGeometryTable();
  const TPCHelixTrajectory helix(track, bzKG); // per-track helix constants, computed once

  for (int row = 0; row < static_cast<int>(rows.size()); ++row) {
    const float r = rows[row].radiusCm;
    if (r + 1.e-4f < startRadius) {
      if (trajectory) {
        trajectory->emplace_back(); // Preserve trajectory[row] indexing for skipped rows.
      }
      continue; // A full track can start inside the TPC; do not count earlier rows.
    }
    const auto p = helix.at(r);
    if (!p.valid) {
      break; // a larger radius cannot re-enter the first outward primary-helix branch
    }
    if (trajectory) {
      appendTrajectoryState(*trajectory, p, track.getQ2Pt(), track.getTgl());
    }
    if (reachedMaxSnp(p, cfg)) {
      break;
    }
    accumulateRow(mapper, row, p, rows[row].padHeightCm * p.dsDr, cfg, out);
  }

  if (!out.nRowsCrossed) {
    out.status = SectorEdgeStatus::NoRowsCrossed;
  }
  return out;
}

/** @brief Reduced-primary compatibility adapter: construct TrackPar and call the full H evaluator. */
inline TPCSectorEdgeResult sectorEdgeHelixRows(const TPCPrimaryTrackSeed& seed, const TPCSectorEdgeConfig& cfg = {},
                                               std::vector<o2::recohelpers::TrackParametersAtRadius>* trajectory = nullptr)
{
  if (!std::isfinite(seed.phi) || !std::isfinite(seed.tgl) || !std::isfinite(seed.qpt) ||
      !std::isfinite(seed.bzKG) || std::abs(seed.qpt) < 1.e-12f) {
    TPCSectorEdgeResult r;
    r.status = SectorEdgeStatus::InvalidInput;
    return r;
  }
  return sectorEdgeHelixRows(o2::recohelpers::makeTrackParFromPrimaryApproximation(
                               seed.phi, seed.tgl, seed.qpt, 0.f, 0.f, seed.vz),
                             seed.bzKG, cfg, trajectory);
}

/** @brief Conservative path-continuity guard against a later outward orbit.
 *
 * This is a gross-branch-rejection criterion, NOT an H/K numerical-agreement tolerance.
 * The generous factor 10 avoids flagging near-boundary valid segments; a long detour
 * around a curl cannot be accepted merely because its final radial direction is outward.
 */
inline bool plausibleFirstOutwardStep(float dr, float ds, float tgl, float maxSnp)
{
  if (!(dr > 0.f) || !(ds > 0.f) || !std::isfinite(ds) || !std::isfinite(tgl) ||
      !(maxSnp > 0.f && maxSnp < 1.f)) {
    return false;
  }
  const float minRadialCos = std::sqrt(1.f - maxSnp * maxSnp);
  return ds <= 10.f * dr * std::sqrt(1.f + tgl * tgl) / minRadialCos;
}

/** @brief K row evaluator: O2 `Propagator` traversal of TPC row radii without material correction.
 *
 * The first eligible row is initialized from analytic H propagation of the supplied complete TrackPar,
 * after which the O2 Propagator advances the track
 * row by row with `MatCorrType::USEMatCorrNONE`. The radial-frame maxSnp stop and common row classification
 * are applied independently of the Propagator's rotating internal tracking frame.
 * Numerical propagation failures return `PropagationFailed`; a physical snp stop returns `OK` with the last
 * accepted row reported in `maxRadiusCm`.
 *
 * The O2 magnetic field must already be initialized; otherwise `FieldNotInitialized` is returned.
 */
inline TPCSectorEdgeResult sectorEdgeO2PropagatorRows(const o2::track::TrackPar& inputTrack, float bzKG,
                                                      const TPCSectorEdgeConfig& cfg = {},
                                                      std::vector<o2::recohelpers::TrackParametersAtRadius>* trajectory = nullptr)
{
  TPCSectorEdgeResult out;
  if (trajectory) {
    trajectory->clear();
  }
  const auto& mapper = o2::tpc::Mapper::instance();
  auto* prop = o2::base::Propagator::Instance();
  if (!prop->hasMagFieldSet()) {
    out.status = SectorEdgeStatus::FieldNotInitialized;
    return out;
  }
  float startRadius = 0.f;
  if (!std::isfinite(bzKG) || !trackOutwardReference(inputTrack, startRadius) ||
      !std::isfinite(cfg.maxSnp) || !(cfg.maxSnp > 0.f && cfg.maxSnp < 1.f)) {
    out.status = SectorEdgeStatus::InvalidInput;
    return out;
  }

  const auto& rows = tpcRowGeometryTable();
  const int nRows = static_cast<int>(rows.size());
  int firstRow = 0;
  while (firstRow < nRows && rows[firstRow].radiusCm + 1.e-4f < startRadius) {
    ++firstRow;
  }
  if (firstRow == nRows) {
    out.status = SectorEdgeStatus::NoRowsCrossed;
    return out;
  }
  const float r0 = rows[firstRow].radiusCm;
  if (trajectory) {
    trajectory->resize(firstRow); // Keep diagnostic trace indexed by global TPC row.
  }
  // Preserve the reviewed K first-row seeding convention, but use the complete
  // original track rather than reconstructing a primary vertex. K field-map
  // transport from the original reference remains a separate physics-validation item.
  const auto p0 = helixAtRadius(inputTrack, r0, bzKG);
  if (!p0.valid) {
    out.status = SectorEdgeStatus::NoRowsCrossed;
    return out;
  }

  const float qpt = inputTrack.getQ2Pt();
  const float pt = 1.f / std::abs(qpt);
  const int charge = qpt >= 0.f ? 1 : -1;
  o2::track::TrackPar::dim3_t xyz{{p0.x, p0.y, p0.z}};
  o2::track::TrackPar::dim3_t pxyz{{pt * std::cos(p0.phiMom), pt * std::sin(p0.phiMom), pt * inputTrack.getTgl()}};
  o2::track::TrackPar track(xyz, pxyz, charge, true);
  o2::track::TrackLTIntegral path;
  path.clear();
  path.setTimeNotNeeded();
  float previousPathCm = 0.f;
  float previousRadiusCm = r0;

  for (int row = firstRow; row < nRows; ++row) {
    const float radius = rows[row].radiusCm;
    if (row > firstRow) {
      // Record accumulated transported path length. A later outward *orbit* can have positive dr/ds
      // and lie on the requested cylinder; radialCos > 0 alone would accept that wrong branch.
      // With radial |snp| < maxSnp, a first-branch step should be short relative to its radial
      // increment. This deliberately generous guard only rejects gross discontinuities; numerical
      // H/K row-mask agreement is checked separately by the physics oracle.
      if (!prop->propagateToR(track, radius, false, o2::base::Propagator::MAX_SIN_PHI,
                              o2::base::Propagator::MAX_STEP,
                              o2::base::Propagator::MatCorrType::USEMatCorrNONE, &path)) {
        out.status = SectorEdgeStatus::PropagationFailed;
        return out;
      }
      const float deltaPathCm = path.getL() - previousPathCm;
      const float deltaRadiusCm = radius - previousRadiusCm;
      if (!plausibleFirstOutwardStep(deltaRadiusCm, deltaPathCm, track.getTgl(), cfg.maxSnp)) {
        out.status = SectorEdgeStatus::PropagationFailed;
        return out;
      }
      previousPathCm = path.getL();
      previousRadiusCm = radius;
    }

    const auto xyzg = track.getXYZGlo();
    TrajectoryPoint p;
    p.x = xyzg.X();
    p.y = xyzg.Y();
    p.z = xyzg.Z();
    p.phiPos = track.getPhiPos();
    p.phiMom = track.getPhi();
    const float dphi = p.phiMom - p.phiPos;
    const float radialCos = std::cos(dphi);
    // propagateToR() may return a state on a different branch or slightly off the target cylinder.
    // Neither may contribute a crossed row. The radial-frame snp limit is checked independently below.
    constexpr float radiusToleranceCm = 2.e-3f;
    const float actualRadius = std::hypot(p.x, p.y);
    if (!std::isfinite(actualRadius) || std::abs(actualRadius - radius) > radiusToleranceCm ||
        !std::isfinite(radialCos)) {
      out.status = SectorEdgeStatus::PropagationFailed;
      return out;
    }
    if (radialCos <= 0.f) {
      break; // reached the transverse turning point or a returning arc
    }
    p.dsDr = std::sqrt(1.f + track.getTgl() * track.getTgl()) / radialCos;
    p.valid = true;
    if (trajectory) {
      appendTrajectoryState(*trajectory, p, track.getQ2Pt(), track.getTgl());
    }
    if (reachedMaxSnp(p, cfg)) {
      break;
    }
    accumulateRow(mapper, row, p, rows[row].padHeightCm * p.dsDr, cfg, out);
  }

  if (!out.nRowsCrossed && out.status == SectorEdgeStatus::OK) {
    out.status = SectorEdgeStatus::NoRowsCrossed;
  }
  return out;
}

/** @brief Reduced-primary compatibility adapter to complete-state K row evaluation. */
inline TPCSectorEdgeResult sectorEdgeO2PropagatorRows(const TPCPrimaryTrackSeed& seed,
                                                      const TPCSectorEdgeConfig& cfg = {},
                                                      std::vector<o2::recohelpers::TrackParametersAtRadius>* trajectory = nullptr)
{
  if (!std::isfinite(seed.phi) || !std::isfinite(seed.tgl) || !std::isfinite(seed.qpt) ||
      !std::isfinite(seed.bzKG) || std::abs(seed.qpt) < 1.e-12f) {
    TPCSectorEdgeResult r;
    r.status = SectorEdgeStatus::InvalidInput;
    return r;
  }
  return sectorEdgeO2PropagatorRows(o2::recohelpers::makeTrackParFromPrimaryApproximation(
                                      seed.phi, seed.tgl, seed.qpt, 0.f, 0.f, seed.vz),
                                    seed.bzKG, cfg, trajectory);
}

/** @brief L row evaluator: stack-local linear approximation to the analytic helix.
 *
 * Rows with equal Mapper pad height are treated as one stack. Analytic H endpoints define linear interpolation in phi
 * and z versus radius. If the nominal outer endpoint is unreachable or reaches maxSnp first, the last reachable row
 * below maxSnp becomes the endpoint of a retained partial stack and the outward traversal stops after that stack.
 * Row position, momentum direction, and ds/dr are then evaluated from the local approximation before classification.
 */
inline TPCSectorEdgeResult sectorEdgeStackLinear(const o2::track::TrackPar& track, float bzKG, const TPCSectorEdgeConfig& cfg = {},
                                                 std::vector<o2::recohelpers::TrackParametersAtRadius>* trajectory = nullptr)
{
  TPCSectorEdgeResult out;
  if (trajectory) {
    trajectory->clear();
  }
  float startRadius = 0.f;
  if (!std::isfinite(bzKG) || !trackOutwardReference(track, startRadius)) {
    out.status = SectorEdgeStatus::InvalidInput;
    return out;
  }
  const auto& mapper = o2::tpc::Mapper::instance();
  const auto& rows = tpcRowGeometryTable();
  const int nRows = static_cast<int>(rows.size());
  const TPCHelixTrajectory helix(track, bzKG); // per-track helix constants for the stack end points

  int first = 0;
  while (first < nRows) {
    const float h = rows[first].padHeightCm;
    int last = first;
    while (last + 1 < nRows && std::abs(rows[last + 1].padHeightCm - h) < 1.e-6f) {
      ++last;
    }

    if (rows[first].radiusCm + 1.e-4f < startRadius) {
      if (trajectory) {
        trajectory->emplace_back(); // Preserve global row indexing.
      }
      ++first; // Ignore rows inside the complete track's reference radius.
      continue;
    }
    const float r0 = rows[first].radiusCm;
    const auto p0 = helix.at(r0);
    if (!p0.valid || reachedMaxSnp(p0, cfg)) {
      break;
    }

    // The frozen Linear contract keeps a reachable partial stack. If the nominal
    // outer endpoint is unreachable or already beyond maxSnp, walk inward to the
    // last reachable row below maxSnp and use that row as the interpolation endpoint.
    int endpoint = last;
    auto p1 = helix.at(rows[endpoint].radiusCm);
    bool stopAfterStack = false;
    while (endpoint > first && (!p1.valid || reachedMaxSnp(p1, cfg))) {
      --endpoint;
      p1 = helix.at(rows[endpoint].radiusCm);
      stopAfterStack = true;
    }
    if (!p1.valid || reachedMaxSnp(p1, cfg)) {
      break;
    }
    stopAfterStack = stopAfterStack || endpoint < last;

    const float r1 = rows[endpoint].radiusCm;
    float dphi = p1.phiPos - p0.phiPos;
    o2::math_utils::detail::bringToPMPi(dphi);
    const float dr = std::max(r1 - r0, 1.e-6f);
    const float dphiDr = dphi / dr, dzDr = (p1.z - p0.z) / dr;
    // ds/dr of the linear approximation at a row with u = r dphi/dr; one expression for both paths below
    const auto rowDsDr = [dzDr](float u) { return std::sqrt(1.f + u * u + dzDr * dzDr); };

    // Fast path, without debug trace: in a stack, phi, z and |u| = r|dphi/dr| are linear or monotonic in r, so the
    // two end rows bound the whole range. If both ends are inside the z and snp acceptance, inside one sector, and
    // every row is at least guard + 1e-3 cm inside the active-pad edge (bounded with the stack's minimum of
    // halfWidth/radius), all rows are Available and only their path lengths are computed, with the same expressions
    // as the row-by-row loop. Counts, masks and lengths are therefore identical to that loop.
    bool allAvailable = false;
    if (!trajectory && endpoint > first) {
      constexpr float marginCm = 1.e-3f, snpMargin = 1.e-6f, angleMargin = 1.e-3f;
      const float halfSector = 0.5f * o2::constants::math::SectorSpanRad;
      const float uEnd = r1 * dphiDr;
      const float snpEnd = uEnd / std::sqrt(1.f + uEnd * uEnd);
      const float zFirst = p0.z, zEnd = p0.z + 1.f * (p1.z - p0.z);
      float phiFirst = p0.phiPos;
      o2::math_utils::detail::bringToPMPi(phiFirst);
      const float alpha = o2::math_utils::sector2Angle(o2::math_utils::angle2Sector(phiFirst));
      float deltaFirst = phiFirst - alpha;
      o2::math_utils::detail::bringToPMPi(deltaFirst);
      const float maxDelta = std::max(std::abs(deltaFirst), std::abs(deltaFirst + dphi));
      const float guardPlusMargin = std::max(cfg.guardLowerCm, cfg.guardUpperCm) + marginCm;
      const float maxSinDelta = rows[first].minHalfWidthOverRadiusToStackEnd -
                                guardPlusMargin / (guardPlusMargin >= 0.f ? r0 : r1);
      allAvailable = std::abs(snpEnd) < cfg.maxSnp - snpMargin && std::isfinite(zFirst) && std::isfinite(zEnd) &&
                     std::abs(zFirst) <= cfg.zMaxCm - marginCm && std::abs(zEnd) <= cfg.zMaxCm - marginCm &&
                     maxDelta < halfSector - angleMargin && std::sin(maxDelta) <= maxSinDelta;
    }
    if (allAvailable) {
      for (int row = first; row <= endpoint; ++row) {
        const float r = rows[row].radiusCm;
        const float rowLength = rows[row].padHeightCm * rowDsDr(r * dphiDr);
        ++out.nRowsCrossed;
        out.maxRadiusCm = r;
        out.lengthCrossedCm += rowLength;
        setMaskBit(out.crossedMask, row);
        ++out.nRowsAvailable;
        out.lengthAvailableCm += rowLength;
        setMaskBit(out.availableMask, row);
      }
    }

    for (int row = first; row <= endpoint && !allAvailable; ++row) {
      const float r = rows[row].radiusCm, f = (r - r0) / dr;
      const float phi = p0.phiPos + f * dphi;
      const float u = r * dphiDr; // tan(phiMom - phiPos) of the linear approximation
      TrajectoryPoint p;
      p.x = r * std::cos(phi);
      p.y = r * std::sin(phi);
      p.z = p0.z + f * (p1.z - p0.z);
      p.phiPos = phi;
      p.snpRadial = u / std::sqrt(1.f + u * u); // = sin(atan(u)), the radial snp without trigonometric calls
      // phiMom is only needed for the debug trajectory; the row classification uses snpRadial and phiPos.
      p.phiMom = trajectory ? phi + std::atan(u) : std::numeric_limits<float>::quiet_NaN();
      p.dsDr = rowDsDr(u);
      // When the limit leaves a single reachable row, finite-difference derivatives are undefined.
      // Reuse the actual helix tangent and path length at that row rather than setting the slopes to zero.
      if (endpoint == first) {
        p.phiMom = p0.phiMom;
        p.dsDr = p0.dsDr;
        p.snpRadial = p0.snpRadial;
      }
      p.valid = true;
      if (trajectory) {
        appendTrajectoryState(*trajectory, p, track.getQ2Pt(), track.getTgl());
      }
      if (reachedMaxSnp(p, cfg)) {
        stopAfterStack = true;
        break;
      }
      accumulateRow(mapper, row, p, rows[row].padHeightCm * p.dsDr, cfg, out);
    }

    if (stopAfterStack) {
      break;
    }
    first = last + 1;
  }

  if (!out.nRowsCrossed) {
    out.status = SectorEdgeStatus::NoRowsCrossed;
  }
  return out;
}

/** @brief Reduced-primary compatibility adapter to complete-state L row evaluation. */
inline TPCSectorEdgeResult sectorEdgeStackLinear(const TPCPrimaryTrackSeed& seed, const TPCSectorEdgeConfig& cfg = {},
                                                 std::vector<o2::recohelpers::TrackParametersAtRadius>* trajectory = nullptr)
{
  if (!std::isfinite(seed.phi) || !std::isfinite(seed.tgl) || !std::isfinite(seed.qpt) ||
      !std::isfinite(seed.bzKG) || std::abs(seed.qpt) < 1.e-12f) {
    TPCSectorEdgeResult r;
    r.status = SectorEdgeStatus::InvalidInput;
    return r;
  }
  return sectorEdgeStackLinear(o2::recohelpers::makeTrackParFromPrimaryApproximation(
                                 seed.phi, seed.tgl, seed.qpt, 0.f, 0.f, seed.vz),
                               seed.bzKG, cfg, trajectory);
}

template <typename Evaluator>
inline TPCSectorEdgeBatchResult sectorEdgeBatch(const float* phi, const float* tgl, const float* qpt, const float* vz,
                                                std::size_t n, float bzKG, const TPCSectorEdgeConfig& cfg, Evaluator&& evaluate)
{
  TPCSectorEdgeBatchResult out;
  out.resize(n);

  if (!phi || !tgl || !qpt) {
    for (std::size_t i = 0; i < n; ++i) {
      TPCSectorEdgeResult r;
      r.status = SectorEdgeStatus::InvalidInput;
      out.set(i, r);
    }
    return out;
  }

  for (std::size_t i = 0; i < n; ++i) {
    TPCPrimaryTrackSeed seed;
    seed.phi = phi[i];
    seed.tgl = tgl[i];
    seed.qpt = qpt[i];
    seed.vz = vz ? vz[i] : 0.f;
    seed.bzKG = bzKG;
    out.set(i, evaluate(seed, cfg));
  }
  return out;
}

/** @brief Batch wrapper for the analytic H TPC row evaluator. */
inline TPCSectorEdgeBatchResult sectorEdgeHelixRowsBatch(const float* phi, const float* tgl, const float* qpt, const float* vz,
                                                         std::size_t n, float bzKG, const TPCSectorEdgeConfig& cfg = {})
{
  return sectorEdgeBatch(phi, tgl, qpt, vz, n, bzKG, cfg,
                         [](const TPCPrimaryTrackSeed& seed, const TPCSectorEdgeConfig& c) { return sectorEdgeHelixRows(seed, c); });
}

/** @brief Batch wrapper for the stack-linear L TPC row evaluator. */
inline TPCSectorEdgeBatchResult sectorEdgeStackLinearBatch(const float* phi, const float* tgl, const float* qpt, const float* vz,
                                                           std::size_t n, float bzKG, const TPCSectorEdgeConfig& cfg = {})
{
  return sectorEdgeBatch(phi, tgl, qpt, vz, n, bzKG, cfg,
                         [](const TPCPrimaryTrackSeed& seed, const TPCSectorEdgeConfig& c) { return sectorEdgeStackLinear(seed, c); });
}

/** @brief Batch wrapper for the O2 Propagator K TPC row evaluator, without material correction. */
inline TPCSectorEdgeBatchResult sectorEdgeO2PropagatorRowsBatch(const float* phi, const float* tgl, const float* qpt, const float* vz,
                                                                std::size_t n, float bzKG, const TPCSectorEdgeConfig& cfg = {})
{
  return sectorEdgeBatch(phi, tgl, qpt, vz, n, bzKG, cfg,
                         [](const TPCPrimaryTrackSeed& seed, const TPCSectorEdgeConfig& c) {
                           return sectorEdgeO2PropagatorRows(seed, c);
                         });
}

/** @brief Evaluate row acceptance for a batch of complete O2 local 5D track states.
 * Input arrays are x, alpha, y, z, snp, tgl, q/pT; all are mandatory.
 * `absCharge=1` is currently used by the convenience constructor, as in the generic
 * state-at-radius batch interface. For multi-charge tracks use the scalar TrackPar API.
 */
template <typename Evaluator>
inline TPCSectorEdgeBatchResult localSectorEdgeBatch(
  const float* x, const float* alpha, const float* y, const float* z,
  const float* snp, const float* tgl, const float* qpt,
  std::size_t n, float bzKG, const TPCSectorEdgeConfig& cfg, Evaluator&& evaluate)
{
  TPCSectorEdgeBatchResult out;
  out.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (!x || !alpha || !y || !z || !snp || !tgl || !qpt ||
        !std::isfinite(x[i]) || !std::isfinite(alpha[i]) || !std::isfinite(y[i]) ||
        !std::isfinite(z[i]) || !std::isfinite(snp[i]) || !std::isfinite(tgl[i]) ||
        !std::isfinite(qpt[i]) || std::abs(qpt[i]) < 1.e-12f || std::abs(snp[i]) >= 1.f) {
      TPCSectorEdgeResult r;
      r.status = SectorEdgeStatus::InvalidInput;
      out.set(i, r);
      continue;
    }
    const auto track = o2::recohelpers::makeTrackParFromLocalParameters(
      x[i], alpha[i], y[i], z[i], snp[i], tgl[i], qpt[i]);
    out.set(i, evaluate(track, bzKG, cfg));
  }
  return out;
}

inline TPCSectorEdgeBatchResult localSectorEdgeHelixRowsBatch(
  const float* x, const float* alpha, const float* y, const float* z,
  const float* snp, const float* tgl, const float* qpt,
  std::size_t n, float bzKG, const TPCSectorEdgeConfig& cfg = {})
{
  return localSectorEdgeBatch(x, alpha, y, z, snp, tgl, qpt, n, bzKG, cfg,
                              [](const o2::track::TrackPar& t, float bz, const TPCSectorEdgeConfig& c) {
                                return sectorEdgeHelixRows(t, bz, c);
                              });
}

inline TPCSectorEdgeBatchResult localSectorEdgeStackLinearBatch(
  const float* x, const float* alpha, const float* y, const float* z,
  const float* snp, const float* tgl, const float* qpt,
  std::size_t n, float bzKG, const TPCSectorEdgeConfig& cfg = {})
{
  return localSectorEdgeBatch(x, alpha, y, z, snp, tgl, qpt, n, bzKG, cfg,
                              [](const o2::track::TrackPar& t, float bz, const TPCSectorEdgeConfig& c) {
                                return sectorEdgeStackLinear(t, bz, c);
                              });
}

inline TPCSectorEdgeBatchResult localSectorEdgeO2PropagatorRowsBatch(
  const float* x, const float* alpha, const float* y, const float* z,
  const float* snp, const float* tgl, const float* qpt,
  std::size_t n, float bzKG, const TPCSectorEdgeConfig& cfg = {})
{
  return localSectorEdgeBatch(x, alpha, y, z, snp, tgl, qpt, n, bzKG, cfg,
                              [](const o2::track::TrackPar& t, float bz, const TPCSectorEdgeConfig& c) {
                                return sectorEdgeO2PropagatorRows(t, bz, c);
                              });
}

///@}

/**
 * @name boundaryCross: dead-zone stretches at the TPC sector boundaries
 *
 * Boundary k (k = 0..17) is the half-plane from the beam axis at phi = k*20 deg, between sector k-1 and sector k.
 * Its dead zone (band) is the set of points on the ray side of the beam axis whose distance from the middle line
 * y0(R) is at most kDead(R)/2. kDead(R) and y0(R) are written as parabolas in R [cm]: c0 + c1*R + c2*R^2.
 *
 * Only constant bands are supported: c1 = c2 = 0 for both kDead and y0. The root search below assumes that a band
 * edge is crossed at most once between two points where the track runs parallel to the boundary ray; with a band that
 * changes with R a stretch can be lost or shortened while its status is 0. This is not yet checked: the caller must
 * pass constant bands.
 *
 * A stretch is a maximal part of the outward arc of the track inside one band; a crossing is a point of a stretch
 * where the track crosses the middle line. The outward arc starts at the track's reference point (the vertex for a
 * primary seed) and stops at the first of: |radial snp| >= maxSnp (as the row-stopping rule above; maxSnp = 1 is the
 * turning point), |z| > zMax, R > rMax + margin.
 *
 * Rules:
 *   - stored if [R_entry, R_exit] meets [rMin - margin, rMax + margin]; clipped to [rMin, rMax];
 *   - below rMin - margin kDead and y0 are held at their value at rMin - margin;
 *   - the search starts at R_ov = (kDead/2 + |y0|)/sin(10 deg) at rMin - margin, where the bands of neighbouring
 *     boundaries stop overlapping, or at the track's reference point if that is farther out;
 *   - lost length: exact (the stretch), parabolic (default, around the crossing or the closest approach) and linear
 *     (cross-check, kDead(R_c)/|tan(alpha)|, only with a crossing);
 *   - rows lost: rows of `tpcRowGeometryTable()` inside the clipped interval, as planes of sector-local X (default) or
 *     as cylinders (the H convention); per track the union over the stored stretches.
 *
 * Numerics: double precision; the arc is evaluated at a given R in closed form (circle-cylinder intersection);
 * band edges and the middle line are found with a bracketed Newton iteration on pieces where the track's distance
 * to the boundary ray changes monotonically.
 */
///@{

/** @brief Maximal number of stretches kept in one `BoundaryCrossResult` (and of crossings in a
 * `BoundaryCrossingList`). Array members use the fully qualified name: ROOT's Python interface (ROOT 6.36)
 * cannot read a std::array member whose size is written as an unqualified constant. */
constexpr int kBoundaryCrossCapacity = 8;

/** @brief Configuration of boundaryCross. kDeadCm and y0Cm have no default and must be set (NaN = invalid input). */
struct BoundaryCrossConfig {
  std::array<float, 3> kDeadCm{{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::quiet_NaN()}}; // full width c0 + c1*R + c2*R^2 [cm]; constant only (c1 = c2 = 0)
  std::array<float, 3> y0Cm{{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::quiet_NaN()}}; // middle-line offset, same form [cm]; constant only
  float rMinCm = 80.f;                                                  // TPC radial range [cm]
  float rMaxCm = 250.f;                                                 //
  float marginCm = 1.f;                                                 // storage tolerance [cm]
  float zMaxCm = 250.f;                                                 // |z| <= zMaxCm, as TPCSectorEdgeConfig
  float maxSnp = 0.9f;                                                  // stop at |radial snp| >= maxSnp, as TPCSectorEdgeConfig
  int nMax = 3;                                                         // stored stretches, 1..kBoundaryCrossCapacity
  bool rowsAsPlanes = true;                                             // true: rows as planes of sector-local X; false: cylinders of fixed R (H convention)
};

/** @brief Status bits of one stretch; 0 = entry and exit on band edges inside [rMin, rMax], crossing (if any) inside. */
enum BoundaryStretchStatus : uint16_t {
  kStretchEntryClippedRMin = 1,      // entry below rMin
  kStretchExitClippedRMax = 2,       // exit above rMax
  kStretchInsideAtSearchStart = 4,   // inside the band at the track reference point or at R_ov
  kStretchInsideAtSnpStop = 8,       // still inside where the arc stops at maxSnp (or the turning point)
  kStretchInsideAtZStop = 16,        // still inside where the arc stops at zMax
  kStretchCrossingOutsideRange = 32, // first crossing outside [rMin, rMax]
  kStretchEmptyClippedInterval = 64  // the stretch lies only inside the margins
};

/** @brief One stored dead-zone stretch. Radii and lengths in cm. */
struct BoundaryStretch {
  int8_t boundary = -1;                                       // k: boundary at k*20 deg between sector k-1 and sector k
  int8_t nCrossings = 0;                                      // crossings of the middle line inside the stretch
  int8_t direction = 0;                                       // first crossing: +1 into sector k (increasing phi), -1 into sector k-1; 0 without crossing
  int8_t side = 0;                                            // +1 A side (z >= 0), -1 C side; at the crossing, else at the closest approach
  uint16_t status = 0;                                        // BoundaryStretchStatus bits
  float rEntryCm = std::numeric_limits<float>::quiet_NaN();   // clipped entry radius
  float rExitCm = std::numeric_limits<float>::quiet_NaN();    // clipped exit radius
  float rCrossCm = std::numeric_limits<float>::quiet_NaN();   // first crossing radius (not clipped); NaN if none
  float zCrossCm = std::numeric_limits<float>::quiet_NaN();   // z at the first crossing; NaN if none
  float rNearestCm = std::numeric_limits<float>::quiet_NaN(); // point nearest to the middle line: the crossing, or the
  float zNearestCm = std::numeric_limits<float>::quiet_NaN(); // closest approach without crossing
  float tanAlpha = std::numeric_limits<float>::quiet_NaN();   // signed, at the crossing or the closest approach
  float dMinCm = std::numeric_limits<float>::quiet_NaN();     // signed distance of the nearest point to the middle line; 0 with crossing
  float kDeadCm = std::numeric_limits<float>::quiet_NaN();    // width used for the parabolic and linear lengths
  float dRExactCm = 0.f;                                      // clipped exact length
  float dRParabolicCm = 0.f;                                  // clipped parabolic length (default)
  float dRLinearCm = std::numeric_limits<float>::quiet_NaN(); // clipped linear length; NaN without crossing
  uint16_t nRowsExact = 0;
  uint16_t nRowsParabolic = 0;
  uint16_t nRowsLinear = 0;
};

/** @brief boundaryCross result of one track. status: 0 OK, 1 invalid input. */
struct BoundaryCrossResult {
  int32_t status = 0;
  int16_t nTotal = 0;  // stretches that pass the range rule
  int16_t nStored = 0; // min(nTotal, nMax)
  bool overflow = false;
  std::array<BoundaryStretch, ::o2::tpc::recohelpers::kBoundaryCrossCapacity> stretch{};
  uint16_t nRowsLostExact = 0; // unique rows over the stored stretches
  uint16_t nRowsLostParabolic = 0;
  uint16_t nRowsLostLinear = 0;
  std::array<uint32_t, 5> lostMaskExact{};
  std::array<uint32_t, 5> lostMaskParabolic{};
  std::array<uint32_t, 5> lostMaskLinear{};
};

/** @brief Global track state used by boundaryCross, in double: position [cm], unit transverse direction, tan(lambda),
 * signed curvature [1/cm] (> 0 counterclockwise). `valid` is false for invalid input. `atBeamAxis` is set by
 * `boundaryCrossStateAtBeamAxis`: there the radial snp is +-1 unless the track passes through the axis, and the
 * maxSnp stop of the outward arc applies only where |radial snp| grows again (towards the turning point). */
struct BoundaryCrossState {
  double x = 0., y = 0., z = 0.;
  double ux = 1., uy = 0.;
  double tgl = 0.;
  double curv = 0.;
  bool valid = false;
  bool atBeamAxis = false;
};

/** @brief The global state boundaryCross uses for a track (one extraction from the O2 `TrackPar`).
 *
 * Tests that compare boundaryCross with a reference must take the state from this function once and pass the same
 * object to `boundaryCross(const BoundaryCrossState&, ...)`: two separate extractions can differ in the last float bit
 * (on ARM the compiler may fuse a multiplication and an addition in one inlined copy and not in the other), and a
 * track that grazes a band edge is sensitive to that bit. Invalid: non-finite Bz or state, |q/pT| < 1e-12.
 */
inline BoundaryCrossState boundaryCrossState(const o2::track::TrackPar& track, float bzKG)
{
  BoundaryCrossState st;
  o2::track::TrackPar::dim3_t xyz{}, pxyz{};
  if (!std::isfinite(bzKG) || !track.isValid() || !o2::recohelpers::extractGlobalState(track, xyz, pxyz)) {
    return st;
  }
  const double qpt = track.getQ2Pt();
  const double px = pxyz[0], py = pxyz[1], pz = pxyz[2];
  const double pt = std::hypot(px, py);
  if (!std::isfinite(qpt) || std::abs(qpt) < 1.e-12 || !(pt > 0.) || !std::isfinite(pt)) {
    return st;
  }
  st.x = xyz[0];
  st.y = xyz[1];
  st.z = xyz[2];
  st.ux = px / pt;
  st.uy = py / pt;
  st.tgl = pz / pt;
  st.curv = qpt * static_cast<double>(bzKG) * static_cast<double>(o2::constants::math::B2C);
  st.valid = true;
  return st;
}

/** @brief The same track moved along its helix to the point closest to the beam axis (the z axis); z changes by tgl
 * times the signed transverse path. The crossing functions of a full track state (`tpcCrossingsLocal`, ...) start
 * their search there: a TPC-only state at about 85 cm would otherwise miss the passages
 * that begin below it. For a track from the beam axis this point is its vertex; a secondary produced away from the
 * axis is extended back beyond its production point. Of the closest points (one per turn) the one nearest along the
 * helix is taken. A closest point within 10 um of the axis is put on the axis (as for a primary track). A track that
 * passes the axis at a larger distance d crosses boundary rays near the axis (R of order d); those crossings are in the
 * crossing list, but their passage does not reach the TPC, so they are not counted. Returned unchanged: an invalid
 * state, or a circle centred on the beam axis (no unique closest point).
 */
inline BoundaryCrossState boundaryCrossStateAtBeamAxis(const BoundaryCrossState& s)
{
  if (!s.valid) {
    return s;
  }
  BoundaryCrossState out = s;
  double path = 0.;                // signed transverse path from the state to the closest point, > 0 along the motion
  if (std::abs(s.curv) < 1.e-14) { // straight, as in boundary_cross_detail::Arc
    path = -(s.x * s.ux + s.y * s.uy);
    out.x = s.x + path * s.ux;
    out.y = s.y + path * s.uy;
  } else {
    const double xc = s.x - s.uy / s.curv, yc = s.y + s.ux / s.curv; // circle centre
    const double d = std::hypot(xc, yc), rho = 1. / std::abs(s.curv);
    if (!(d > 1.e-9)) {
      return s;
    }
    const double bx = -rho * xc / d, by = -rho * yc / d;                   // closest point minus centre
    const double ax = s.x - xc, ay = s.y - yc;                             // state minus centre
    const double angle = std::atan2(ax * by - ay * bx, ax * bx + ay * by); // counterclockwise, in (-pi, pi]
    path = angle / s.curv;
    out.x = xc + bx;
    out.y = yc + by;
    const double sg = s.curv > 0. ? 1. : -1.; // direction of motion: counterclockwise for curv > 0
    out.ux = -sg * by / rho;
    out.uy = sg * bx / rho;
  }
  out.z = s.z + s.tgl * path;
  if (std::hypot(out.x, out.y) < 1.e-3) {
    // within 10 um of the axis: on the axis, as a primary track. Off the axis by a few um, the azimuth of the position
    // would sweep by 90 deg within a few um of radius and cross boundary rays there.
    out.x = 0.;
    out.y = 0.;
  }
  out.atBeamAxis = true;
  return out;
}

namespace boundary_cross_detail
{

constexpr double kTwoPi = 6.283185307179586476925;

/** @brief Sort the first n entries of a small array (insertion sort). */
template <std::size_t N>
inline void sortSmall(std::array<double, N>& v, int n)
{
  for (int i = 1; i < n; ++i) {
    const double x = v[i];
    int j = i - 1;
    for (; j >= 0 && v[j] > x; --j) {
      v[j + 1] = v[j];
    }
    v[j + 1] = x;
  }
}

/** @brief Outward arc of one track in uniform Bz, evaluated at a given radius in closed form. */
class Arc
{
 public:
  bool valid = false;
  bool straight = false;
  double x0 = 0., y0 = 0., z0 = 0., tgl = 0., r0 = 0.;
  double curv = 0.;                          // signed curvature [1/cm], > 0 counterclockwise
  double ux = 1., uy = 0.;                   // initial direction (straight tracks)
  double xc = 0., yc = 0., rho = 0.;         // circle centre and radius
  double q = 0., dist = 0.;                  // q = rho^2 - D^2 (stable form), D = |centre|
  double cx = 1., cy = 0., nx = 0., ny = 1.; // unit vector to the centre, and its left normal
  double sigma = 1.;                         // branch: P = a*c + sigma*h*n on the outward arc
  double rEnd = 0.;                          // radius where the arc stops
  int endReason = 0;                         // 0: rMax + margin, 1: maxSnp or turning point, 2: zMax
  bool atBeamAxis = false;                   // start at the closest point to the beam axis (see BoundaryCrossState)

  bool init(const BoundaryCrossState& st, const BoundaryCrossConfig& cfg)
  {
    valid = false;
    if (!st.valid || !std::isfinite(st.x) || !std::isfinite(st.y) || !std::isfinite(st.z) || !std::isfinite(st.ux) ||
        !std::isfinite(st.uy) || !std::isfinite(st.tgl) || !std::isfinite(st.curv)) {
      return false;
    }
    x0 = st.x;
    y0 = st.y;
    z0 = st.z;
    ux = st.ux;
    uy = st.uy;
    tgl = st.tgl;
    atBeamAxis = st.atBeamAxis;
    r0 = std::hypot(x0, y0);
    // moving inward at the reference point: not an outward arc. The tolerance admits a state at the point closest to
    // the beam axis (boundaryCrossStateAtBeamAxis), where the radial direction is zero up to rounding.
    if (r0 > 1.e-5 && x0 * ux + y0 * uy < -1.e-9 * r0) {
      return false;
    }
    curv = st.curv;
    straight = std::abs(curv) < 1.e-14; // sagitta over 500 cm below 1e-9 cm
    if (!straight) {
      rho = 1. / std::abs(curv);
      xc = x0 - uy / curv;
      yc = y0 + ux / curv;
      // D^2 - rho^2 = r0^2 + 2 (P0 . n0) / curv, n0 = (-uy, ux): no cancellation for nearly straight tracks
      q = -(r0 * r0 + 2. * (-x0 * uy + y0 * ux) / curv);
      dist = std::sqrt(std::max(0., rho * rho - q));
      if (!(dist > 1.e-9)) {
        return false; // circle centred on the beam axis: R never grows
      }
      cx = xc / dist;
      cy = yc / dist;
      nx = -cy;
      ny = cx;
      sigma = curv > 0. ? -1. : 1.;
    }
    // where the arc stops
    rEnd = static_cast<double>(cfg.rMaxCm) + static_cast<double>(cfg.marginCm);
    endReason = 0;
    const double rSnp = snpStopRadius(cfg.maxSnp);
    if (rSnp < rEnd) {
      rEnd = rSnp;
      endReason = 1;
    }
    const double rZ = zStopRadius(cfg.zMaxCm);
    if (rZ < rEnd) {
      rEnd = rZ;
      endReason = 2;
    }
    valid = std::isfinite(rEnd);
    return valid;
  }

  /** @brief Position (x, y) and unit direction (tx, ty) at radius r on the outward arc; false if unreachable. */
  bool at(double r, double& x, double& y, double& tx, double& ty) const
  {
    if (straight) {
      const double b = x0 * ux + y0 * uy;
      const double disc = b * b - (r0 * r0 - r * r);
      if (disc < -1.e-9) {
        return false;
      }
      const double s = -b + std::sqrt(std::max(0., disc));
      x = x0 + s * ux;
      y = y0 + s * uy;
      tx = ux;
      ty = uy;
      return true;
    }
    const double a = (r * r - q) / (2. * dist);
    const double h2 = (r - a) * (r + a);
    if (h2 < -1.e-9 * (1. + r * r)) {
      return false;
    }
    const double h = std::sqrt(std::max(0., h2));
    x = a * cx + sigma * h * nx;
    y = a * cy + sigma * h * ny;
    const double sgn = curv > 0. ? 1. : -1.;
    tx = -sgn * (y - yc) * std::abs(curv);
    ty = sgn * (x - xc) * std::abs(curv);
    const double norm = std::hypot(tx, ty);
    tx /= norm;
    ty /= norm;
    return true;
  }

  /** @brief Transverse arc length from the reference point to the arc point (x, y). */
  double pathTo(double x, double y) const
  {
    if (straight) {
      return (x - x0) * ux + (y - y0) * uy;
    }
    // the outward arc spans less than half a turn: arc length from the chord, stable for nearly straight tracks
    const double chord = std::hypot(x - x0, y - y0);
    return 2. * rho * std::asin(std::min(1., chord / (2. * rho)));
  }

  double zAt(double x, double y) const { return z0 + tgl * pathTo(x, y); }

 private:
  /** @brief First radius beyond r0 where |radial snp| reaches maxSnp, or the turning point. */
  double snpStopRadius(float maxSnp) const
  {
    const double m = maxSnp;
    if (straight) {
      const double snp0 = r0 > 1.e-9 ? std::abs(x0 * uy - y0 * ux) / r0 : 0.;
      if (atBeamAxis) {
        return std::numeric_limits<double>::infinity(); // |snp| = b/R only decreases outward
      }
      return snp0 >= m ? r0 : std::numeric_limits<double>::infinity(); // |snp| = b/R decreases outward
    }
    const double rTurn = dist + rho;
    const double snp0 = r0 > 1.e-9 ? std::abs(x0 * uy - y0 * ux) / r0 : 0.;
    if (atBeamAxis) {
      // from the closest point to the axis |snp(R)| = |R^2 + q| / (2 R rho) first falls; stop at the first root where
      // it rises through m: d|snp|/dR has the sign of (R^2 + q)(R^2 - q)
      double best = rTurn;
      const double disc = m * m * rho * rho - q;
      if (disc >= 0.) {
        const double big = m * rho + std::sqrt(disc);
        for (const double r : {big, q / big, -q / big}) {
          if (r > r0 + 1.e-9 && r < best && (r * r + q) * (r * r - q) > 0.) {
            best = r;
          }
        }
      }
      return best;
    }
    if (snp0 >= m) {
      return r0;
    }
    // |snp(R)| = |R^2 + q| / (2 R rho); positive roots of R^2 -+ 2 m rho R + q = 0, in the stable form
    // (big root m rho + S; small roots q / big and -q / big), so a root at R = 0 stays at 0
    double best = rTurn;
    const double disc = m * m * rho * rho - q;
    if (disc >= 0.) {
      const double big = m * rho + std::sqrt(disc);
      for (const double r : {big, q / big, -q / big}) {
        if (r > r0 + 1.e-9 && r < best) {
          best = r;
        }
      }
    }
    return best;
  }

  /** @brief Radius where |z| reaches zMax on the outward arc, infinity if not before the turning point. */
  double zStopRadius(float zMax) const
  {
    const double zm = zMax;
    if (!(std::abs(z0) <= zm)) {
      return r0;
    }
    if (std::abs(tgl) < 1.e-12) {
      return std::numeric_limits<double>::infinity();
    }
    const double sZ = ((tgl > 0. ? zm : -zm) - z0) / tgl;
    if (straight) {
      return std::hypot(x0 + sZ * ux, y0 + sZ * uy);
    }
    const double rTurn = dist + rho;
    const double sTurn = pathTo(rTurn * cx, rTurn * cy); // farthest point
    if (sZ > sTurn) {
      return std::numeric_limits<double>::infinity();
    }
    // position after the arc length sZ: x0 + sZ (u f1 + n f2), f1 = sin(t)/t, f2 = (1 - cos t)/t, t = curv sZ
    const double t = curv * sZ;
    const double f1 = std::abs(t) < 1.e-4 ? 1. - t * t / 6. : std::sin(t) / t;
    const double f2 = std::abs(t) < 1.e-4 ? 0.5 * t * (1. - t * t / 12.) : 2. * std::sin(0.5 * t) * std::sin(0.5 * t) / t;
    const double r = std::hypot(x0 + sZ * (ux * f1 - uy * f2), y0 + sZ * (uy * f1 + ux * f2));
    return std::min(r, rTurn);
  }
};

inline double parabola(const std::array<float, 3>& c, double r) { return c[0] + r * (c[1] + r * c[2]); }
inline double parabolaDerivative(const std::array<float, 3>& c, double r) { return c[1] + 2. * r * c[2]; }

/** @brief Width and offset with the parabolas held at their value at rLow below rLow. */
struct Band {
  std::array<float, 3> k{}, y0{};
  double rLow = 0.;
  double width(double r) const { return parabola(k, std::max(r, rLow)); }
  double widthDerivative(double r) const { return r < rLow ? 0. : parabolaDerivative(k, r); }
  double offset(double r) const { return parabola(y0, std::max(r, rLow)); }
  double offsetDerivative(double r) const { return r < rLow ? 0. : parabolaDerivative(y0, r); }
  /** @brief Upper bound of width/2 + |offset| on [ra, rb]. */
  double maxHalfWidthPlusOffset(double ra, double rb) const
  {
    auto maxAbs = [&](const std::array<float, 3>& c, double sc) {
      double m = 0.;
      std::array<double, 3> rr{{std::max(ra, rLow), std::max(rb, rLow), std::max(ra, rLow)}};
      if (c[2] != 0.f) {
        rr[2] = std::clamp(-c[1] / (2. * c[2]), std::max(ra, rLow), std::max(rb, rLow));
      }
      for (double r : rr) {
        m = std::max(m, std::abs(sc * parabola(c, r)));
      }
      return m;
    };
    return maxAbs(k, 0.5) + maxAbs(y0, 1.);
  }
};

/** @brief Signed distance of the track point at radius r from a band edge or the middle line of one boundary. */
struct EdgeFunction {
  const Arc* arc = nullptr;
  const Band* band = nullptr;
  double er_x = 1., er_y = 0., en_x = 0., en_y = 1.; // ray direction and its normal (toward sector k)
  double edge = 0.;                                  // +1 upper edge, -1 lower edge, 0 middle line
  bool eval(double r, double& f, double& df) const
  {
    double x, y, tx, ty;
    if (!arc->at(r, x, y, tx, ty)) {
      return false;
    }
    const double yb = x * en_x + y * en_y;
    const double drds = (x * tx + y * ty) / std::max(r, 1.e-12);
    const double dyb = (tx * en_x + ty * en_y) / std::max(drds, 1.e-12);
    f = yb - band->offset(r) - 0.5 * edge * band->width(r);
    df = dyb - band->offsetDerivative(r) - 0.5 * edge * band->widthDerivative(r);
    return true;
  }
};

/** @brief Root of f on [a, b] with f(a), f(b) of opposite sign: Newton with bisection fallback. */
inline double findRoot(const EdgeFunction& fn, double a, double b, double fa, double fb)
{
  if (fa == 0.) {
    return a;
  }
  if (fb == 0.) {
    return b;
  }
  double lo = a, hi = b; // f(lo) < 0 < f(hi) after orientation
  if (fa > 0.) {
    std::swap(lo, hi);
  }
  double x = a + (b - a) * fa / (fa - fb); // secant start
  double dxOld = std::abs(b - a), dx = dxOld;
  for (int it = 0; it < 100; ++it) {
    double f, df;
    if (!fn.eval(x, f, df)) {
      x = 0.5 * (lo + hi);
      continue;
    }
    if (f == 0.) {
      return x;
    }
    if (f < 0.) {
      lo = x;
    } else {
      hi = x;
    }
    const double xNewton = x - f / df;
    const bool inside = std::isfinite(xNewton) && (xNewton - lo) * (xNewton - hi) < 0.;
    if (inside && std::abs(2. * f) < std::abs(dxOld * df)) {
      dxOld = dx;
      dx = xNewton - x;
      x = xNewton;
    } else {
      dxOld = dx;
      dx = 0.5 * (hi - lo);
      x = 0.5 * (lo + hi);
    }
    if (std::abs(dx) < 1.e-10 || std::abs(hi - lo) < 1.e-10) {
      return x;
    }
  }
  return x;
}

/** @brief Unique rows of `tpcRowGeometryTable()` with position in [va, vb]; sets them in mask and returns the count. */
inline uint16_t rowsInRange(double va, double vb, std::array<uint32_t, 5>& mask)
{
  const auto& rows = tpcRowGeometryTable();
  if (va > vb) {
    std::swap(va, vb);
  }
  auto first = std::lower_bound(rows.begin(), rows.end(), va,
                                [](const TPCRowGeometry& g, double v) { return g.radiusCm < v; });
  uint16_t n = 0;
  for (auto it = first; it != rows.end() && it->radiusCm <= vb; ++it) {
    setMaskBit(mask, static_cast<int>(it - rows.begin()));
    ++n;
  }
  return n;
}

/** @brief Row coordinate of the arc point at radius r: sector-local X (planes) or r (cylinders). */
inline bool rowCoordinate(const Arc& arc, double r, bool planes, double& v)
{
  if (!planes) {
    v = r;
    return true;
  }
  double x, y, tx, ty;
  if (!arc.at(r, x, y, tx, ty)) {
    return false;
  }
  const int sector = o2::math_utils::angle2Sector(static_cast<float>(std::atan2(y, x)));
  const auto& t = tpcSectorAngleTable();
  v = x * t.cosAlpha[sector] + y * t.sinAlpha[sector];
  return true;
}

/** @brief Clip [ra, rb] to [lo, hi]; false if empty. */
inline bool clipInterval(double& ra, double& rb, double lo, double hi)
{
  ra = std::max(ra, lo);
  rb = std::min(rb, hi);
  return rb > ra;
}

/** @brief Stable roots of a*u^2 + b*u + c = 0; returns the number of real roots. */
inline int quadraticRoots(double a, double b, double c, double& u1, double& u2)
{
  if (std::abs(a) < 1.e-300 || std::abs(a) * std::abs(c) < 1.e-30 * b * b) {
    if (b == 0.) {
      return 0;
    }
    u1 = -c / b; // linear (or nearly linear) case; the second root is far away
    if (a != 0.) {
      u2 = -b / a - u1;
      return 2;
    }
    return 1;
  }
  const double disc = b * b - 4. * a * c;
  if (disc < 0.) {
    return 0;
  }
  const double qq = -0.5 * (b + (b >= 0. ? 1. : -1.) * std::sqrt(disc));
  u1 = qq / a;
  u2 = qq != 0. ? c / qq : u1;
  return 2;
}

/** @brief Set the frame of boundary k: unit vector along the ray (phi = k*20 deg) and its normal toward sector k. */
inline void setBoundaryFrame(EdgeFunction& fn, int k)
{
  const double span = kTwoPi / o2::constants::math::NSectors; // exactly 20 deg in double
  fn.er_x = std::cos(k * span);
  fn.er_y = std::sin(k * span);
  fn.en_x = -fn.er_y;
  fn.en_y = fn.er_x;
}

/** @brief Boundaries that the arc can meet on [rLo, rEnd] within the distance halfWidthMax of the boundary line:
 * the azimuth range of the arc, widened by the half-angle. Returns the number of candidates, -1 if the arc cannot be
 * evaluated at rLo or rEnd. */
inline int candidateBoundaries(const Arc& arc, double rLo, double rEnd, double halfWidthMax,
                               std::array<int, o2::constants::math::NSectors>& cand)
{
  double xa, ya, xb, yb, tx, ty;
  if (!arc.at(rLo, xa, ya, tx, ty) || !arc.at(rEnd, xb, yb, tx, ty)) {
    return -1;
  }
  const double phiA = std::atan2(ya, xa);
  auto rel = [phiA](double phi) { return std::remainder(phi - phiA, kTwoPi); };
  double dMin = 0., dMax = rel(std::atan2(yb, xb));
  if (dMax < dMin) {
    std::swap(dMin, dMax);
  }
  if (!arc.straight && -arc.q > rLo * rLo && -arc.q < rEnd * rEnd) { // radial direction: extremum of the azimuth
    double xm, ym;
    if (arc.at(std::sqrt(-arc.q), xm, ym, tx, ty)) {
      const double dm = rel(std::atan2(ym, xm));
      dMin = std::min(dMin, dm);
      dMax = std::max(dMax, dm);
    }
  }
  const double halfAngle = std::asin(std::min(1., halfWidthMax / rLo)) + 1.e-6;
  const double span = kTwoPi / o2::constants::math::NSectors; // exactly 20 deg in double
  int nCand = 0;
  for (int k = 0; k < o2::constants::math::NSectors; ++k) {
    const double d = std::remainder(k * span - phiA, kTwoPi);
    if (d >= dMin - halfAngle && d <= dMax + halfAngle) {
      cand[nCand++] = k;
    }
  }
  return nCand;
}

/** @brief Pieces of [rStart, rEnd] on which the distance to the ray of fn's boundary changes monotonically: split
 * where the track runs parallel to the ray. Fills cut (sorted, nCut entries) and split (-1 if unused). */
inline int monotonePieces(const Arc& arc, const EdgeFunction& fn, double rStart, double rEnd, std::array<double, 4>& cut,
                          std::array<double, 2>& split)
{
  cut = {{rStart, rEnd, rEnd, rEnd}};
  split = {{-1., -1.}};
  int nCut = 1;
  if (!arc.straight) {
    for (const double sg : {1., -1.}) {
      const double px = arc.xc + sg * arc.rho * fn.en_x, py = arc.yc + sg * arc.rho * fn.en_y;
      const double r = std::hypot(px, py);
      double x, y, tx, ty;
      if (r > rStart && r < rEnd && arc.at(r, x, y, tx, ty) && std::hypot(x - px, y - py) < 1.e-6 * (1. + r)) {
        split[nCut - 1] = r;
        cut[nCut++] = r;
      }
    }
  }
  cut[nCut++] = rEnd;
  sortSmall(cut, nCut);
  return nCut;
}

/** @brief One stretch found on the arc, before clipping. */
struct RawStretch {
  int boundary = -1;
  double rIn = 0., rOut = 0.;
  bool insideAtStart = false, insideAtEnd = false;
  int nCrossings = 0;
  double rCross = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 2> rSplit{{-1., -1.}}; // where the track runs parallel to the ray (segments for the closest approach)
};

} // namespace boundary_cross_detail

/** @brief Dead-zone stretches of one track at the TPC sector boundaries, from its global state (see
 * `boundaryCrossState()`). */
inline BoundaryCrossResult boundaryCross(const BoundaryCrossState& state, const BoundaryCrossConfig& cfg)
{
  using namespace boundary_cross_detail;
  BoundaryCrossResult res;
  auto invalid = [&res]() {
    res.status = 1;
    return res;
  };
  for (float c : cfg.kDeadCm) {
    if (!std::isfinite(c)) {
      return invalid();
    }
  }
  for (float c : cfg.y0Cm) {
    if (!std::isfinite(c)) {
      return invalid();
    }
  }
  if (!(cfg.rMinCm > 0.f) || !(cfg.rMaxCm > cfg.rMinCm) || !(cfg.marginCm >= 0.f) || !(cfg.zMaxCm > 0.f) ||
      !(cfg.maxSnp > 0.f) || cfg.nMax < 1 || cfg.nMax > kBoundaryCrossCapacity) {
    return invalid();
  }
  Band band;
  band.k = cfg.kDeadCm;
  band.y0 = cfg.y0Cm;
  band.rLow = static_cast<double>(cfg.rMinCm) - static_cast<double>(cfg.marginCm);
  const double rHigh = static_cast<double>(cfg.rMaxCm) + static_cast<double>(cfg.marginCm);
  { // the width must be non-negative over [rLow, rHigh]
    double rv = band.rLow;
    if (band.k[2] != 0.f) {
      rv = std::clamp(-static_cast<double>(band.k[1]) / (2. * band.k[2]), band.rLow, rHigh);
    }
    for (double r : {band.rLow, rHigh, rv}) {
      if (parabola(band.k, r) < 0.) {
        return invalid();
      }
    }
  }
  Arc arc;
  if (!arc.init(state, cfg)) {
    return invalid();
  }
  const double sin10 = std::sin(0.5 * kTwoPi / o2::constants::math::NSectors);
  const double rOv = (0.5 * band.width(band.rLow) + std::abs(band.offset(band.rLow))) / sin10;
  const double rStart = std::max(arc.r0, rOv);
  const double rEnd = arc.rEnd;
  const double rLo = std::max(rStart, band.rLow);
  if (!(rEnd > rLo)) {
    return res; // nothing of the arc reaches the range: no stretches
  }

  // candidate boundaries: azimuth range of the arc on [rLo, rEnd], widened by the band half-angle
  std::array<int, o2::constants::math::NSectors> cand{};
  const int nCand = candidateBoundaries(arc, rLo, rEnd, band.maxHalfWidthPlusOffset(rLo, rEnd), cand);
  if (nCand < 0) {
    return res;
  }

  // stretches of each candidate boundary on [rStart, rEnd]
  std::array<RawStretch, 2 * o2::constants::math::NSectors> raw{};
  int nRaw = 0;
  auto push = [&raw, &nRaw](RawStretch& st, const std::array<double, 2>& splitPoints) {
    int ns = 0;
    for (double r : splitPoints) {
      if (r > st.rIn && r < st.rOut) {
        st.rSplit[ns++] = r; // where the track runs parallel to the ray: candidate closest approach
      }
    }
    if (nRaw < static_cast<int>(raw.size())) {
      raw[nRaw++] = st;
    }
  };
  for (int ic = 0; ic < nCand; ++ic) {
    const int k = cand[ic];
    EdgeFunction fn;
    fn.arc = &arc;
    fn.band = &band;
    setBoundaryFrame(fn, k);
    // pieces: split where the track runs parallel to the ray (extremum of the distance to the ray)
    std::array<double, 4> cut;
    std::array<double, 2> split;
    const int nCut = monotonePieces(arc, fn, rStart, rEnd, cut, split);
    // inside intervals per piece, merged across pieces
    bool open = false;
    RawStretch cur;
    for (int ip = 0; ip + 1 < nCut; ++ip) {
      const double a = cut[ip], b = cut[ip + 1];
      if (!(b > a)) {
        continue;
      }
      std::array<double, 4> pts{{a, b, b, b}};
      int nPts = 1;
      std::array<double, 3> edges{{1., -1., 0.}};
      double rootMid = -1.;
      for (int ie = 0; ie < 3; ++ie) {
        fn.edge = edges[ie];
        double fa, fb, d;
        if (!fn.eval(a, fa, d) || !fn.eval(b, fb, d)) {
          continue;
        }
        if ((fa < 0. && fb > 0.) || (fa > 0. && fb < 0.)) {
          const double r = findRoot(fn, a, b, fa, fb);
          if (ie < 2) {
            pts[nPts++] = r;
          } else {
            rootMid = r;
          }
        }
      }
      pts[nPts++] = b;
      sortSmall(pts, nPts);
      for (int is = 0; is + 1 < nPts; ++is) {
        const double sa = pts[is], sb = pts[is + 1];
        if (!(sb > sa)) {
          continue;
        }
        const double rm = 0.5 * (sa + sb);
        double x, y, tx, ty;
        bool in = false;
        if (arc.at(rm, x, y, tx, ty)) {
          const double xb = x * fn.er_x + y * fn.er_y, yb = x * fn.en_x + y * fn.en_y;
          in = xb > 0. && std::abs(yb - band.offset(rm)) <= 0.5 * band.width(rm);
        }
        if (in) {
          if (!open) {
            cur = RawStretch();
            cur.boundary = k;
            cur.rIn = sa;
            cur.insideAtStart = sa == rStart;
            open = true;
          }
          cur.rOut = sb;
          if (rootMid > sa && rootMid < sb) {
            if (cur.nCrossings == 0) {
              cur.rCross = rootMid;
            }
            ++cur.nCrossings;
          }
        } else if (open) {
          open = false;
          push(cur, split);
        }
      }
    }
    if (open) {
      cur.insideAtEnd = true;
      push(cur, split);
    }
  }

  // range rule and order
  std::array<int, 2 * o2::constants::math::NSectors> order{};
  int nKeep = 0;
  for (int i = 0; i < nRaw; ++i) {
    if (raw[i].rOut >= band.rLow && raw[i].rIn <= rHigh) {
      order[nKeep++] = i;
    }
  }
  std::sort(order.begin(), order.begin() + nKeep, [&raw](int a, int b) {
    return raw[a].rIn != raw[b].rIn ? raw[a].rIn < raw[b].rIn : raw[a].boundary < raw[b].boundary;
  });
  res.nTotal = static_cast<int16_t>(nKeep);
  res.nStored = static_cast<int16_t>(std::min(nKeep, cfg.nMax));
  res.overflow = nKeep > cfg.nMax;

  const double rMin = cfg.rMinCm, rMax = cfg.rMaxCm;
  const double clipLo = std::max(rMin, rStart), clipHi = std::min(rMax, rEnd);
  for (int is = 0; is < res.nStored; ++is) {
    const RawStretch& s = raw[order[is]];
    BoundaryStretch& out = res.stretch[is];
    out.boundary = static_cast<int8_t>(s.boundary);
    out.nCrossings = static_cast<int8_t>(std::min(s.nCrossings, 127));
    EdgeFunction fn;
    fn.arc = &arc;
    fn.band = &band;
    setBoundaryFrame(fn, s.boundary);
    fn.edge = 0.;
    uint16_t st = 0;
    if (s.rIn < rMin) {
      st |= kStretchEntryClippedRMin;
    }
    if (s.rOut > rMax) {
      st |= kStretchExitClippedRMax;
    }
    if (s.insideAtStart) {
      st |= kStretchInsideAtSearchStart;
    }
    if (s.insideAtEnd && arc.endReason == 1) {
      st |= kStretchInsideAtSnpStop;
    }
    if (s.insideAtEnd && arc.endReason == 2) {
      st |= kStretchInsideAtZStop;
    }
    // exact interval
    double ra = s.rIn, rb = s.rOut;
    const bool nonEmpty = clipInterval(ra, rb, rMin, rMax);
    if (!nonEmpty) {
      st |= kStretchEmptyClippedInterval;
      ra = rb = std::clamp(s.rIn, rMin, rMax);
    }
    out.rEntryCm = static_cast<float>(ra);
    out.rExitCm = static_cast<float>(rb);
    out.dRExactCm = static_cast<float>(nonEmpty ? rb - ra : 0.);
    // reference point: the first crossing, else the closest approach to the middle line
    double rRef = s.rCross;
    double f, df;
    if (s.nCrossings == 0) {
      // closest approach: smallest |distance to the middle line| over the stretch; golden-section search on
      // segments around the points where the track runs parallel to the ray, plus the stretch ends
      double best = std::numeric_limits<double>::infinity();
      auto consider = [&](double r) {
        if (fn.eval(r, f, df) && std::abs(f) < best) {
          best = std::abs(f);
          rRef = r;
        }
      };
      consider(s.rIn);
      consider(s.rOut);
      const int nSplit = (s.rSplit[0] > 0.) + (s.rSplit[1] > 0.);
      const double mid = nSplit == 2 ? 0.5 * (s.rSplit[0] + s.rSplit[1]) : s.rOut;
      for (int seg = 0; seg < std::max(1, nSplit); ++seg) {
        double a = seg == 0 ? s.rIn : mid, b = seg == 0 ? mid : s.rOut;
        auto absf = [&fn](double r) {
          double ff, dd;
          return fn.eval(r, ff, dd) ? std::abs(ff) : std::numeric_limits<double>::infinity();
        };
        constexpr double g = 0.381966011250105;
        double c1 = a + g * (b - a), c2 = b - g * (b - a), f1 = absf(c1), f2 = absf(c2);
        for (int it = 0; it < 80 && b - a > 1.e-9; ++it) {
          if (f1 < f2) {
            b = c2;
            c2 = c1;
            f2 = f1;
            c1 = a + g * (b - a);
            f1 = absf(c1);
          } else {
            a = c1;
            c1 = c2;
            f1 = f2;
            c2 = b - g * (b - a);
            f2 = absf(c2);
          }
        }
        consider(0.5 * (a + b));
      }
    }
    double x, y, tx, ty;
    if (!std::isfinite(rRef) || !arc.at(rRef, x, y, tx, ty) || !fn.eval(rRef, f, df)) {
      out.status = st;
      continue;
    }
    const double zRef = arc.zAt(x, y);
    const double txb = tx * fn.er_x + ty * fn.er_y, tyb = tx * fn.en_x + ty * fn.en_y;
    const double slope = band.offsetDerivative(rRef);
    const double tanA = (tyb - slope * txb) / (txb + slope * tyb);
    out.tanAlpha = static_cast<float>(tanA);
    out.rNearestCm = static_cast<float>(rRef);
    out.zNearestCm = static_cast<float>(zRef);
    out.side = zRef >= 0. ? 1 : -1;
    const double kRef = band.width(rRef);
    out.kDeadCm = static_cast<float>(kRef);
    if (s.nCrossings > 0) {
      out.rCrossCm = static_cast<float>(rRef);
      out.zCrossCm = static_cast<float>(zRef);
      out.direction = tyb > 0. ? 1 : -1;
      out.dMinCm = 0.f;
      if (rRef < rMin || rRef > rMax) {
        st |= kStretchCrossingOutsideRange;
      }
    } else {
      out.dMinCm = static_cast<float>(f);
    }
    out.status = st;
    // parabolic: y(u) = yc + t u + q/2 u^2 against y = +-k/2, in the frame of the middle line
    const double yRef = s.nCrossings > 0 ? 0. : f;
    const double qCurv = arc.straight ? 0. : arc.curv * std::pow(1. + tanA * tanA, 1.5);
    double uMinus = -std::numeric_limits<double>::infinity(), uPlus = std::numeric_limits<double>::infinity();
    for (const double e : {1., -1.}) {
      double u1 = 0., u2 = 0.;
      const int nr = quadraticRoots(0.5 * qCurv, tanA, yRef - 0.5 * e * kRef, u1, u2);
      for (int ir = 0; ir < nr; ++ir) {
        const double u = ir == 0 ? u1 : u2;
        if (u < 0.) {
          uMinus = std::max(uMinus, u);
        } else if (u > 0.) {
          uPlus = std::min(uPlus, u);
        }
      }
    }
    double pa = rRef + uMinus, pb = rRef + uPlus;
    const bool parOk = clipInterval(pa, pb, clipLo, clipHi);
    out.dRParabolicCm = static_cast<float>(parOk ? pb - pa : 0.);
    // linear: R_c +- k / (2 |tan(alpha)|), only with a crossing
    double la = 0., lb = 0.;
    bool linOk = false;
    if (s.nCrossings > 0) {
      const double half = std::abs(tanA) > 0. ? 0.5 * kRef / std::abs(tanA) : std::numeric_limits<double>::infinity();
      la = rRef - half;
      lb = rRef + half;
      linOk = clipInterval(la, lb, clipLo, clipHi);
      out.dRLinearCm = static_cast<float>(linOk ? lb - la : 0.);
    }
    // rows
    auto rows = [&](double r1, double r2, std::array<uint32_t, 5>& trackMask) -> uint16_t {
      double v1, v2;
      if (!rowCoordinate(arc, r1, cfg.rowsAsPlanes, v1) || !rowCoordinate(arc, r2, cfg.rowsAsPlanes, v2)) {
        return 0;
      }
      std::array<uint32_t, 5> m{};
      const uint16_t n = rowsInRange(v1, v2, m);
      for (int w = 0; w < 5; ++w) {
        trackMask[w] |= m[w];
      }
      return n;
    };
    if (nonEmpty) {
      out.nRowsExact = rows(ra, rb, res.lostMaskExact);
    }
    if (parOk) {
      out.nRowsParabolic = rows(pa, pb, res.lostMaskParabolic);
    }
    if (linOk) {
      out.nRowsLinear = rows(la, lb, res.lostMaskLinear);
    }
  }
  auto popcount = [](const std::array<uint32_t, 5>& m) {
    uint16_t n = 0;
    for (uint32_t w : m) {
      for (; w; w &= w - 1) {
        ++n;
      }
    }
    return n;
  };
  res.nRowsLostExact = popcount(res.lostMaskExact);
  res.nRowsLostParabolic = popcount(res.lostMaskParabolic);
  res.nRowsLostLinear = popcount(res.lostMaskLinear);
  return res;
}

/** @brief Dead-zone stretches of one track at the TPC sector boundaries (full O2 track state, signed Bz [kG]). */
inline BoundaryCrossResult boundaryCross(const o2::track::TrackPar& track, float bzKG, const BoundaryCrossConfig& cfg)
{
  return boundaryCross(boundaryCrossState(track, bzKG), cfg);
}

/** @brief boundaryCross for a primary-track seed (vertex at x = y = 0, z = seed.vz), as the other short functions. */
inline BoundaryCrossResult boundaryCross(const TPCPrimaryTrackSeed& seed, const BoundaryCrossConfig& cfg)
{
  if (!std::isfinite(seed.phi) || !std::isfinite(seed.tgl) || !std::isfinite(seed.qpt) || !std::isfinite(seed.vz) ||
      !std::isfinite(seed.bzKG) || std::abs(seed.qpt) < 1.e-12f) {
    BoundaryCrossResult res;
    res.status = 1;
    return res;
  }
  return boundaryCross(o2::recohelpers::makeTrackParFromPrimaryApproximation(seed.phi, seed.tgl, seed.qpt, 0.f, 0.f,
                                                                             seed.vz),
                       seed.bzKG, cfg);
}

/** @brief boundaryCross for arrays of primary-track seeds; one result per track. */
inline std::vector<BoundaryCrossResult> boundaryCrossPrimaryBatch(const float* phi, const float* tgl, const float* qpt,
                                                                  const float* vz, std::size_t n, float bzKG,
                                                                  const BoundaryCrossConfig& cfg)
{
  std::vector<BoundaryCrossResult> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    TPCPrimaryTrackSeed seed;
    seed.phi = phi[i];
    seed.tgl = tgl[i];
    seed.qpt = qpt[i];
    seed.vz = vz ? vz[i] : 0.f;
    seed.bzKG = bzKG;
    out[i] = boundaryCross(seed, cfg);
  }
  return out;
}

///@}

/**
 * @name Crossings of the sector boundaries: list and short functions for TTree::Draw and Python
 *
 * A crossing is a point where the outward arc of the track crosses a nominal sector boundary, the half-plane
 * phi = k*20 deg (no band, no offset). The arc is the one of boundaryCross: from the track's reference point to
 * |radial snp| >= maxSnp, |z| > zMax or R > the search radius (300 cm in the short functions). A track that starts on a
 * boundary line (a primary at the vertex) does not cross it there. Crossings are ordered by radius, which is the order
 * along the outward arc.
 *
 * A track that enters the +-halfWidth band of a boundary without crossing its line is not reported as a crossing, so
 * "no crossing" does not mean "no dead-zone exposure". `boundaryCross` reports such a stretch with its closest
 * approach; use it for the dead-zone exposure (constant bands only).
 *
 * Only the dead zones inside the TPC matter: is the track in the dead zone of a boundary
 * within the TPC radial range, and for how long. Each crossing therefore carries its passage: the radial range
 * [rPassInCm, rPassOutCm] around the crossing in which the track stays within +-halfWidth of the boundary line (1 cm in
 * the short functions). A crossing counts for a radial range [rMin, rMax] only if its passage reaches into that range
 * (`crossingReachesRange`). This is the exact form of the rule
 * "rMin - h/|tan(alpha)| <= R <= rMax + h/|tan(alpha)|": the passage follows the curved track, not the straight line
 * at the crossing angle, so a low-pt track that crosses a boundary near the vertex at a small angle and has left the
 * dead zone before rMin does not count, while a high-pt track that stays within +-h into the TPC does.
 *
 * The angle alpha is signed, in (-pi/2, pi/2): the angle between the track and the boundary ray at the crossing,
 * > 0 when the track crosses into sector k (increasing phi). For a primary track sin(alpha) = R/(2 R_curv).
 *
 * Short functions (float, every parameter explicit; NaN if there is no such crossing). The numbered functions count
 * only the crossings whose passage reaches the TPC range 80-250 cm (index 0 = the first of them, by radius); the InRange
 * functions count the crossings whose passage reaches [rMinCm, rMaxCm] and take the first of them. The radius returned
 * is that of the crossing itself, so it can lie outside the range by at most the length of the passage:
 * @code
 * tree->Draw("o2::tpc::recohelpers::tpcCrossingRadius(0,fPhi,fTgl,fSigned1Pt,5,0,250,0.9)");
 * tree->Draw("o2::tpc::recohelpers::tpcCrossingAngleInRange(80,250,fPhi,fTgl,fSigned1Pt,5,0,250,0.9)");
 * @endcode
 * Arguments: (index | rMinCm, rMaxCm), phi, tgl, q/pT, Bz [kG], vertex z [cm], zMax [cm], maxSnp, with the primary-track
 * seed of the other short functions (vertex at x = y = 0). The Batch functions do the same for arrays (Python: numpy
 * float32 arrays through PyROOT).
 */
///@{

/** @brief Search radius of the arc in the short crossing functions [cm]. */
constexpr float kTPCCrossingSearchRadiusCm = 300.f;
/** @brief Half-width of the dead zone around a boundary line for the passage of a crossing [cm] (+-1 cm). */
constexpr float kTPCCrossingHalfWidthCm = 1.f;
/** @brief TPC radial range of the numbered short crossing functions [cm] (as the BoundaryCrossConfig defaults). */
constexpr float kTPCCrossingRMinCm = 80.f;
constexpr float kTPCCrossingRMaxCm = 250.f;

/** @brief One crossing of a nominal sector boundary by the outward arc, with its passage through the dead zone. */
struct BoundaryCrossing {
  int8_t boundary = -1;                                       // k: boundary at k*20 deg between sector k-1 and sector k
  int8_t direction = 0;                                       // +1 into sector k (increasing phi), -1 into sector k-1
  float rCm = std::numeric_limits<float>::quiet_NaN();        // radius of the crossing
  float zCm = std::numeric_limits<float>::quiet_NaN();        // z at the crossing
  float alphaRad = std::numeric_limits<float>::quiet_NaN();   // signed angle between track and boundary [rad]
  float tanAlpha = std::numeric_limits<float>::quiet_NaN();   // tan(alpha)
  float rPassInCm = std::numeric_limits<float>::quiet_NaN();  // passage within +-halfWidth of the line: first radius
  float rPassOutCm = std::numeric_limits<float>::quiet_NaN(); // and last radius (both on the arc)
};

/** @brief Crossings of one track, ordered by radius. status: 0 OK, 1 invalid input. n counts all crossings found;
 * the first kBoundaryCrossCapacity are stored. The end of the searched arc: its radius, the local x of its end point
 * in the sector it lies in, and why it ends (0 the search radius, 1 maxSnp or turning point, 2 zMax); NaN and -1 for
 * invalid input. */
struct BoundaryCrossingList {
  int32_t status = 0;
  int16_t n = 0;
  std::array<BoundaryCrossing, ::o2::tpc::recohelpers::kBoundaryCrossCapacity> crossing{};
  float rEndCm = std::numeric_limits<float>::quiet_NaN();
  float xEndLocalCm = std::numeric_limits<float>::quiet_NaN();
  int8_t endReason = -1;
};

/** @brief True if the passage of the crossing reaches into [rMinCm, rMaxCm]: the track is within +-halfWidth of the
 * boundary line somewhere in that radial range, next to this crossing. */
inline bool crossingReachesRange(const BoundaryCrossing& c, float rMinCm, float rMaxCm)
{
  return c.rPassInCm <= rMaxCm && c.rPassOutCm >= rMinCm;
}

/** @brief Crossings of the nominal sector boundaries by the outward arc of a track (global state, see
 * `boundaryCrossState()`), up to |z| = zMaxCm, |radial snp| = maxSnp and R = rStopCm, each with its passage within
 * +-halfWidthCm of the boundary line. */
inline BoundaryCrossingList boundaryCrossings(const BoundaryCrossState& state, float zMaxCm, float maxSnp, float rStopCm,
                                              float halfWidthCm)
{
  using namespace boundary_cross_detail;
  BoundaryCrossingList out;
  BoundaryCrossConfig cfg; // only the limits of the arc are used
  cfg.rMaxCm = rStopCm;
  cfg.marginCm = 0.f;
  cfg.zMaxCm = zMaxCm;
  cfg.maxSnp = maxSnp;
  Arc arc;
  if (!(rStopCm > 0.f) || !(zMaxCm > 0.f) || !(maxSnp > 0.f) || !(halfWidthCm > 0.f) || !arc.init(state, cfg)) {
    out.status = 1;
    return out;
  }
  { // end of the searched arc, and the local x of its end point in the sector it lies in
    out.rEndCm = static_cast<float>(arc.rEnd);
    out.endReason = static_cast<int8_t>(arc.endReason);
    double xe = 0., ye = 0., txe = 0., tye = 0.;
    if (arc.at(arc.rEnd, xe, ye, txe, tye)) {
      const double span = o2::constants::math::SectorSpanRad;
      double phi = std::atan2(ye, xe);
      if (phi < 0.) {
        phi += kTwoPi;
      }
      const double centre = (std::floor(phi / span) + 0.5) * span;
      out.xEndLocalCm = static_cast<float>(xe * std::cos(centre) + ye * std::sin(centre));
    }
  }
  Band line; // the nominal boundary line: no offset; the width 2*halfWidth gives the edges of the passage
  line.k = {{2.f * halfWidthCm, 0.f, 0.f}};
  line.y0 = {{0.f, 0.f, 0.f}};
  line.rLow = 0.;
  const double halfWidth = halfWidthCm;
  const double rStart = arc.r0, rEnd = arc.rEnd;
  const double rLo = std::max(rStart, 1.e-3); // azimuth window from just outside the reference point
  if (!(rEnd > rLo)) {
    return out;
  }
  std::array<int, o2::constants::math::NSectors> cand{};
  const int nCand = candidateBoundaries(arc, rLo, rEnd, 0., cand);
  constexpr int kMaxRoots = 2 * o2::constants::math::NSectors;
  std::array<double, kMaxRoots> rRoot{}, pIn{}, pOut{};
  std::array<int, kMaxRoots> kRoot{};
  int nRoot = 0;
  for (int ic = 0; ic < nCand; ++ic) {
    EdgeFunction fn;
    fn.arc = &arc;
    fn.band = &line;
    setBoundaryFrame(fn, cand[ic]);
    std::array<double, 4> cut;
    std::array<double, 2> split;
    const int nCut = monotonePieces(arc, fn, rStart, rEnd, cut, split);
    // crossings: sign changes of the distance to the line, on the ray (x_b > 0)
    const int firstRoot = nRoot;
    fn.edge = 0.;
    for (int ip = 0; ip + 1 < nCut; ++ip) {
      const double a = cut[ip], b = cut[ip + 1];
      double fa, fb, d;
      if (!(b > a) || !fn.eval(a, fa, d) || !fn.eval(b, fb, d) || !((fa < 0. && fb > 0.) || (fa > 0. && fb < 0.))) {
        continue; // no sign change on this piece (a start on the line is not a crossing)
      }
      const double r = findRoot(fn, a, b, fa, fb);
      double x, y, tx, ty;
      if (arc.at(r, x, y, tx, ty) && x * fn.er_x + y * fn.er_y > 0. && nRoot < kMaxRoots) {
        rRoot[nRoot] = r; // on the ray of boundary k, not on the opposite one
        kRoot[nRoot] = cand[ic];
        pIn[nRoot] = pOut[nRoot] = r;
        ++nRoot;
      }
    }
    if (nRoot == firstRoot) {
      continue; // no crossing of this boundary: its passages are not needed
    }
    // passages: maximal parts of the arc within +-halfWidth of the ray (x_b > 0), from the edge roots per piece
    bool open = false;
    double passIn = 0., passOut = 0.;
    auto assign = [&](double ra, double rb) {
      for (int i = firstRoot; i < nRoot; ++i) {
        if (rRoot[i] >= ra && rRoot[i] <= rb) {
          pIn[i] = ra;
          pOut[i] = rb;
        }
      }
    };
    for (int ip = 0; ip + 1 < nCut; ++ip) {
      const double a = cut[ip], b = cut[ip + 1];
      if (!(b > a)) {
        continue;
      }
      std::array<double, 4> pts{{a, b, b, b}};
      int nPts = 1;
      for (const double edge : {1., -1.}) {
        fn.edge = edge;
        double fa, fb, d;
        if (fn.eval(a, fa, d) && fn.eval(b, fb, d) && ((fa < 0. && fb > 0.) || (fa > 0. && fb < 0.))) {
          pts[nPts++] = findRoot(fn, a, b, fa, fb);
        }
      }
      pts[nPts++] = b;
      sortSmall(pts, nPts);
      for (int is = 0; is + 1 < nPts; ++is) {
        const double sa = pts[is], sb = pts[is + 1];
        if (!(sb > sa)) {
          continue;
        }
        const double rm = 0.5 * (sa + sb);
        double x, y, tx, ty;
        bool in = false;
        if (arc.at(rm, x, y, tx, ty)) {
          const double xb = x * fn.er_x + y * fn.er_y, yb = x * fn.en_x + y * fn.en_y;
          in = xb > 0. && std::abs(yb) <= halfWidth;
        }
        if (in) {
          if (!open) {
            open = true;
            passIn = sa;
          }
          passOut = sb;
        } else if (open) {
          open = false;
          assign(passIn, passOut);
        }
      }
    }
    if (open) {
      assign(passIn, passOut);
    }
  }
  // order by radius (insertion sort on the few roots)
  for (int i = 1; i < nRoot; ++i) {
    const double r = rRoot[i], a = pIn[i], b = pOut[i];
    const int k = kRoot[i];
    int j = i - 1;
    for (; j >= 0 && rRoot[j] > r; --j) {
      rRoot[j + 1] = rRoot[j];
      kRoot[j + 1] = kRoot[j];
      pIn[j + 1] = pIn[j];
      pOut[j + 1] = pOut[j];
    }
    rRoot[j + 1] = r;
    kRoot[j + 1] = k;
    pIn[j + 1] = a;
    pOut[j + 1] = b;
  }
  out.n = static_cast<int16_t>(nRoot);
  for (int i = 0; i < std::min(nRoot, kBoundaryCrossCapacity); ++i) {
    EdgeFunction fn;
    setBoundaryFrame(fn, kRoot[i]);
    double x, y, tx, ty;
    if (!arc.at(rRoot[i], x, y, tx, ty)) {
      continue;
    }
    const double txb = tx * fn.er_x + ty * fn.er_y, tyb = tx * fn.en_x + ty * fn.en_y;
    BoundaryCrossing& c = out.crossing[i];
    c.boundary = static_cast<int8_t>(kRoot[i]);
    c.direction = tyb > 0. ? 1 : -1;
    c.rCm = static_cast<float>(rRoot[i]);
    c.zCm = static_cast<float>(arc.zAt(x, y));
    c.alphaRad = static_cast<float>(std::atan2(tyb, txb));
    c.tanAlpha = static_cast<float>(tyb / txb);
    c.rPassInCm = static_cast<float>(pIn[i]);
    c.rPassOutCm = static_cast<float>(pOut[i]);
  }
  return out;
}

/** @brief Crossings of a primary-track seed (vertex at x = y = 0, z = vzCm) up to the search radius rStopCm [cm], with
 * passages within +-halfWidthCm [cm] of the boundary line. */
inline BoundaryCrossingList tpcCrossingsPrimary(float phi, float tgl, float qpt, float bzKG, float vzCm, float zMaxCm,
                                                float maxSnp, float rStopCm, float halfWidthCm)
{
  if (!std::isfinite(phi) || !std::isfinite(tgl) || !std::isfinite(qpt) || !std::isfinite(vzCm) ||
      !std::isfinite(bzKG) || std::abs(qpt) < 1.e-12f) {
    BoundaryCrossingList out;
    out.status = 1;
    return out;
  }
  const auto track = o2::recohelpers::makeTrackParFromPrimaryApproximation(phi, tgl, qpt, 0.f, 0.f, vzCm);
  return boundaryCrossings(boundaryCrossState(track, bzKG), zMaxCm, maxSnp, rStopCm, halfWidthCm);
}

/** @brief Crossings of a primary-track seed (vertex at x = y = 0, z = vzCm) up to the search radius of 300 cm, with
 * passages within +-1 cm of the boundary line. */
inline BoundaryCrossingList tpcCrossingsPrimary(float phi, float tgl, float qpt, float bzKG, float vzCm, float zMaxCm,
                                                float maxSnp)
{
  return tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp, kTPCCrossingSearchRadiusCm,
                             kTPCCrossingHalfWidthCm);
}

/** @brief Crossings of a full track state in the local O2 parameterization (x, alpha, y, z, snp, tgl, q/pT; the
 * `TrackPar` of `makeTrackParFromLocalParameters`), for TPC-only tracks and secondaries. The search starts at the
 * helix point closest to the beam axis (`boundaryCrossStateAtBeamAxis`) and goes up to the search radius rStopCm [cm],
 * with passages within +-halfWidthCm [cm] of the boundary line. */
inline BoundaryCrossingList tpcCrossingsLocal(float x, float alpha, float y, float z, float snp, float tgl, float qpt,
                                              float bzKG, float zMaxCm, float maxSnp, float rStopCm,
                                              float halfWidthCm)
{
  if (!std::isfinite(x) || !std::isfinite(alpha) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(snp) ||
      !std::isfinite(tgl) || !std::isfinite(qpt) || !std::isfinite(bzKG) || !(std::abs(snp) < 1.f) ||
      std::abs(qpt) < 1.e-12f) {
    BoundaryCrossingList out;
    out.status = 1;
    return out;
  }
  const auto track = o2::recohelpers::makeTrackParFromLocalParameters(x, alpha, y, z, snp, tgl, qpt);
  return boundaryCrossings(boundaryCrossStateAtBeamAxis(boundaryCrossState(track, bzKG)), zMaxCm, maxSnp, rStopCm,
                           halfWidthCm);
}

/** @brief Crossings of a full track state (see the 12-argument version) up to 300 cm, passages within +-1 cm. */
inline BoundaryCrossingList tpcCrossingsLocal(float x, float alpha, float y, float z, float snp, float tgl, float qpt,
                                              float bzKG, float zMaxCm, float maxSnp)
{
  return tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp, kTPCCrossingSearchRadiusCm,
                           kTPCCrossingHalfWidthCm);
}

namespace boundary_cross_detail
{
/** @brief Index in the list of the crossing number `index` (0 = first) among those whose passage reaches
 * [rMinCm, rMaxCm]; -1 if there is no such crossing. */
inline int crossingInRange(const BoundaryCrossingList& l, int index, float rMinCm, float rMaxCm)
{
  int m = 0;
  for (int i = 0; i < std::min<int>(l.n, kBoundaryCrossCapacity); ++i) {
    if (crossingReachesRange(l.crossing[i], rMinCm, rMaxCm) && m++ == index) {
      return i;
    }
  }
  return -1;
}

/** @brief Number of crossings whose passage reaches [rMinCm, rMaxCm]. */
inline int crossingCountInRange(const BoundaryCrossingList& l, float rMinCm, float rMaxCm)
{
  int m = 0;
  for (int i = 0; i < std::min<int>(l.n, kBoundaryCrossCapacity); ++i) {
    m += crossingReachesRange(l.crossing[i], rMinCm, rMaxCm);
  }
  return m;
}
} // namespace boundary_cross_detail

/** @brief Number of crossings of a primary track whose passage reaches the TPC range 80-250 cm (0 for invalid input). */
inline float tpcCrossingN(float phi, float tgl, float qpt, float bzKG, float vzCm, float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp);
  return static_cast<float>(boundary_cross_detail::crossingCountInRange(l, kTPCCrossingRMinCm, kTPCCrossingRMaxCm));
}

/** @brief Radius [cm] of crossing number `index` (0 = first) among those whose passage reaches 80-250 cm; NaN if none. */
inline float tpcCrossingRadius(float index, float phi, float tgl, float qpt, float bzKG, float vzCm, float zMaxCm,
                               float maxSnp)
{
  const auto l = tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp);
  const int i =
    index >= 0.f ? boundary_cross_detail::crossingInRange(l, static_cast<int>(index), kTPCCrossingRMinCm, kTPCCrossingRMaxCm)
                 : -1;
  return i >= 0 ? l.crossing[i].rCm : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Signed angle alpha [rad] of crossing number `index` (0 = first) among those whose passage reaches 80-250 cm;
 * NaN if none. */
inline float tpcCrossingAngle(float index, float phi, float tgl, float qpt, float bzKG, float vzCm, float zMaxCm,
                              float maxSnp)
{
  const auto l = tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp);
  const int i =
    index >= 0.f ? boundary_cross_detail::crossingInRange(l, static_cast<int>(index), kTPCCrossingRMinCm, kTPCCrossingRMaxCm)
                 : -1;
  return i >= 0 ? l.crossing[i].alphaRad : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Number of crossings whose passage reaches [rMinCm, rMaxCm] (0 for invalid input). */
inline float tpcCrossingNInRange(float rMinCm, float rMaxCm, float phi, float tgl, float qpt, float bzKG, float vzCm,
                                 float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp);
  return static_cast<float>(boundary_cross_detail::crossingCountInRange(l, rMinCm, rMaxCm));
}

/** @brief Radius [cm] of the first crossing whose passage reaches [rMinCm, rMaxCm]; NaN if none. */
inline float tpcCrossingRadiusInRange(float rMinCm, float rMaxCm, float phi, float tgl, float qpt, float bzKG,
                                      float vzCm, float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp);
  const int i = boundary_cross_detail::crossingInRange(l, 0, rMinCm, rMaxCm);
  return i >= 0 ? l.crossing[i].rCm : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Signed angle alpha [rad] of the first crossing whose passage reaches [rMinCm, rMaxCm]; NaN if none. */
inline float tpcCrossingAngleInRange(float rMinCm, float rMaxCm, float phi, float tgl, float qpt, float bzKG,
                                     float vzCm, float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp);
  const int i = boundary_cross_detail::crossingInRange(l, 0, rMinCm, rMaxCm);
  return i >= 0 ? l.crossing[i].alphaRad : std::numeric_limits<float>::quiet_NaN();
}

// Short crossing functions of a full track state (local O2 parameterization x, alpha, y, z, snp, tgl, q/pT), for
// TPC-only tracks and secondaries: the same outputs as the functions above, from `tpcCrossingsLocal` (search from the
// helix point closest to the beam axis, up to 300 cm, passages within +-1 cm).

/** @brief Number of crossings whose passage reaches the TPC range 80-250 cm (0 for invalid input). */
inline float tpcCrossingNLocal(float x, float alpha, float y, float z, float snp, float tgl, float qpt, float bzKG,
                               float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp);
  return static_cast<float>(boundary_cross_detail::crossingCountInRange(l, kTPCCrossingRMinCm, kTPCCrossingRMaxCm));
}

/** @brief Radius [cm] of crossing number `index` (0 = first) among those whose passage reaches 80-250 cm; NaN if none. */
inline float tpcCrossingRadiusLocal(float index, float x, float alpha, float y, float z, float snp, float tgl, float qpt,
                                    float bzKG, float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp);
  const int i =
    index >= 0.f ? boundary_cross_detail::crossingInRange(l, static_cast<int>(index), kTPCCrossingRMinCm, kTPCCrossingRMaxCm)
                 : -1;
  return i >= 0 ? l.crossing[i].rCm : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Signed angle alpha [rad] of crossing number `index` (0 = first) among those whose passage reaches 80-250 cm;
 * NaN if none. */
inline float tpcCrossingAngleLocal(float index, float x, float alpha, float y, float z, float snp, float tgl, float qpt,
                                   float bzKG, float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp);
  const int i =
    index >= 0.f ? boundary_cross_detail::crossingInRange(l, static_cast<int>(index), kTPCCrossingRMinCm, kTPCCrossingRMaxCm)
                 : -1;
  return i >= 0 ? l.crossing[i].alphaRad : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Number of crossings whose passage reaches [rMinCm, rMaxCm] (0 for invalid input). */
inline float tpcCrossingNInRangeLocal(float rMinCm, float rMaxCm, float x, float alpha, float y, float z, float snp,
                                      float tgl, float qpt, float bzKG, float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp);
  return static_cast<float>(boundary_cross_detail::crossingCountInRange(l, rMinCm, rMaxCm));
}

/** @brief Radius [cm] of the first crossing whose passage reaches [rMinCm, rMaxCm]; NaN if none. */
inline float tpcCrossingRadiusInRangeLocal(float rMinCm, float rMaxCm, float x, float alpha, float y, float z,
                                           float snp, float tgl, float qpt, float bzKG, float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp);
  const int i = boundary_cross_detail::crossingInRange(l, 0, rMinCm, rMaxCm);
  return i >= 0 ? l.crossing[i].rCm : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Signed angle alpha [rad] of the first crossing whose passage reaches [rMinCm, rMaxCm]; NaN if none. */
inline float tpcCrossingAngleInRangeLocal(float rMinCm, float rMaxCm, float x, float alpha, float y, float z,
                                          float snp, float tgl, float qpt, float bzKG, float zMaxCm, float maxSnp)
{
  const auto l = tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp);
  const int i = boundary_cross_detail::crossingInRange(l, 0, rMinCm, rMaxCm);
  return i >= 0 ? l.crossing[i].alphaRad : std::numeric_limits<float>::quiet_NaN();
}

/** @brief Number of TPC pad rows with radius below rCm [cm], from `tpcRowGeometryTable()` (the row radius of the other
 * short functions); NaN for NaN input. With the radius R of a crossing, `tpcRowsBelowRadius(R)` is the number of rows
 * before it and `152 - tpcRowsBelowRadius(R)` the number of rows after it, for a track through all 152 rows:
 * @code
 * tree->Draw("ncl-o2::tpc::recohelpers::tpcRowsBelowRadius(o2::tpc::recohelpers::tpcCrossingRadiusInRange(80,250,fPhi,fTgl,fSigned1Pt,5,0,250,0.9))");
 * @endcode
 */
inline float tpcRowsBelowRadius(float rCm)
{
  if (std::isnan(rCm)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const auto& rows = tpcRowGeometryTable();
  const auto it = std::lower_bound(rows.begin(), rows.end(), rCm,
                                   [](const TPCRowGeometry& g, float v) { return g.radiusCm < v; });
  return static_cast<float>(it - rows.begin());
}

namespace boundary_cross_detail
{
/** @brief Apply a short crossing function to arrays of primary seeds (vz may be null: 0). */
template <typename F>
inline std::vector<float> primaryBatch(F f, const float* phi, const float* tgl, const float* qpt, const float* vz,
                                       std::size_t n)
{
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = f(phi[i], tgl[i], qpt[i], vz ? vz[i] : 0.f);
  }
  return out;
}
} // namespace boundary_cross_detail

/** @brief tpcCrossingN for arrays (e.g. numpy float32 arrays through PyROOT); vz may be null (0). */
inline std::vector<float> tpcCrossingNBatch(const float* phi, const float* tgl, const float* qpt, const float* vz,
                                            std::size_t n, float bzKG, float zMaxCm, float maxSnp)
{
  return boundary_cross_detail::primaryBatch(
    [=](float p, float t, float q, float v) { return tpcCrossingN(p, t, q, bzKG, v, zMaxCm, maxSnp); }, phi, tgl, qpt,
    vz, n);
}

/** @brief tpcCrossingRadius for arrays. */
inline std::vector<float> tpcCrossingRadiusBatch(float index, const float* phi, const float* tgl, const float* qpt,
                                                 const float* vz, std::size_t n, float bzKG, float zMaxCm, float maxSnp)
{
  return boundary_cross_detail::primaryBatch(
    [=](float p, float t, float q, float v) { return tpcCrossingRadius(index, p, t, q, bzKG, v, zMaxCm, maxSnp); }, phi,
    tgl, qpt, vz, n);
}

/** @brief tpcCrossingAngle for arrays. */
inline std::vector<float> tpcCrossingAngleBatch(float index, const float* phi, const float* tgl, const float* qpt,
                                                const float* vz, std::size_t n, float bzKG, float zMaxCm, float maxSnp)
{
  return boundary_cross_detail::primaryBatch(
    [=](float p, float t, float q, float v) { return tpcCrossingAngle(index, p, t, q, bzKG, v, zMaxCm, maxSnp); }, phi,
    tgl, qpt, vz, n);
}

/** @brief tpcCrossingNInRange for arrays. */
inline std::vector<float> tpcCrossingNInRangeBatch(float rMinCm, float rMaxCm, const float* phi, const float* tgl,
                                                   const float* qpt, const float* vz, std::size_t n, float bzKG,
                                                   float zMaxCm, float maxSnp)
{
  return boundary_cross_detail::primaryBatch(
    [=](float p, float t, float q, float v) {
      return tpcCrossingNInRange(rMinCm, rMaxCm, p, t, q, bzKG, v, zMaxCm, maxSnp);
    },
    phi, tgl, qpt, vz, n);
}

/** @brief tpcCrossingRadiusInRange for arrays. */
inline std::vector<float> tpcCrossingRadiusInRangeBatch(float rMinCm, float rMaxCm, const float* phi, const float* tgl,
                                                        const float* qpt, const float* vz, std::size_t n, float bzKG,
                                                        float zMaxCm, float maxSnp)
{
  return boundary_cross_detail::primaryBatch(
    [=](float p, float t, float q, float v) {
      return tpcCrossingRadiusInRange(rMinCm, rMaxCm, p, t, q, bzKG, v, zMaxCm, maxSnp);
    },
    phi, tgl, qpt, vz, n);
}

/** @brief tpcCrossingAngleInRange for arrays. */
inline std::vector<float> tpcCrossingAngleInRangeBatch(float rMinCm, float rMaxCm, const float* phi, const float* tgl,
                                                       const float* qpt, const float* vz, std::size_t n, float bzKG,
                                                       float zMaxCm, float maxSnp)
{
  return boundary_cross_detail::primaryBatch(
    [=](float p, float t, float q, float v) {
      return tpcCrossingAngleInRange(rMinCm, rMaxCm, p, t, q, bzKG, v, zMaxCm, maxSnp);
    },
    phi, tgl, qpt, vz, n);
}

/** @brief The crossings of many tracks from one crossing search per track (for Python), see
 * `tpcCrossingsPrimaryBatch()` and `tpcCrossingsLocalBatch()`.
 *
 * Per track (n entries): status, number of crossings counted for [rMinCm, rMaxCm], number of all crossings found up to
 * the search radius. Per counted crossing (nSlots x n entries; crossing j of track i at [j*n + i], j = 0 the first
 * counted crossing by radius): the values of `BoundaryCrossing`, and three row counts. A slot without a crossing holds
 * NaN (float values), -1 (boundary) and 0 (direction, row counts).
 *
 * Row counts, in the convention of the other short functions (rows from `tpcRowGeometryTable()`, compared with the
 * local x of the row planes). A point on a boundary line at radius R has local x = R cos(10 deg) in both neighbouring
 * sectors; the passage points, within +-halfWidth of the line, have a local x above that value by up to
 * halfWidth*sin(10 deg) (0.17 cm for 1 cm). The row counts use R cos(10 deg) for all of them, the same projection as
 * the radius getters of the compressed row masks below:
 * - rowsBefore: rows with local x below R_cross cos(10 deg), the rows before the crossing for a track that reaches
 *   every row below it (no z or turning limit is applied);
 * - rowsInPassage: rows with local x in [max(rPassIn, rMin), min(rPassOut, rMax)] cos(10 deg), the rows passed while
 *   the track is within +-halfWidth of the boundary line. The passage starts below the crossing, so its rows below the
 *   crossing are counted in rowsBefore too;
 * - rowsAfter: rows with local x above min(rPassOut, rMax) cos(10 deg), up to the local x of the end of the searched
 *   arc (`BoundaryCrossingList::xEndLocalCm`, at most rMax): the rows passed after the passage until the track stops
 *   (search radius, |z| = zMax, or maxSnp / turning point). Rows of later passages are included; they are also the
 *   rowsInPassage of the later crossing. Within one sector the local x grows along the arc for maxSnp below
 *   sin(80 deg); at a boundary it is the same in both sectors.
 *
 * status (bits): 1 invalid input of the track, 2 invalid configuration (then every track has status 2),
 * 4 more crossings than kBoundaryCrossCapacity: the count is over the first kBoundaryCrossCapacity crossings only. */
struct TPCCrossingsBatchResult {
  std::size_t n = 0;
  int nSlots = 0;
  std::vector<int32_t> status;
  std::vector<int16_t> nCrossings;    // crossings whose passage reaches [rMinCm, rMaxCm]
  std::vector<int16_t> nAll;          // all crossings found up to the search radius
  std::vector<float> radiusCm;        // per slot: BoundaryCrossing::rCm
  std::vector<float> zCm;             // per slot: BoundaryCrossing::zCm
  std::vector<float> alphaRad;        // per slot: BoundaryCrossing::alphaRad
  std::vector<float> tanAlpha;        // per slot: BoundaryCrossing::tanAlpha
  std::vector<float> passInCm;        // per slot: BoundaryCrossing::rPassInCm (not clipped)
  std::vector<float> passOutCm;       // per slot: BoundaryCrossing::rPassOutCm (not clipped)
  std::vector<int16_t> boundary;      // per slot: BoundaryCrossing::boundary
  std::vector<int16_t> direction;     // per slot: BoundaryCrossing::direction
  std::vector<int16_t> rowsBefore;    // per slot: rows before the crossing
  std::vector<int16_t> rowsInPassage; // per slot: rows passed within +-halfWidth of the line, inside [rMin, rMax]
  std::vector<int16_t> rowsAfter;     // per slot: rows passed after the passage until the track stops
};

namespace boundary_cross_detail
{
/** @brief Number of rows of `tpcRowGeometryTable()` with radiusCm < x (strict) or <= x. */
inline int rowsBelow(float x, bool inclusive)
{
  const auto& rows = tpcRowGeometryTable();
  const auto it = inclusive ? std::upper_bound(rows.begin(), rows.end(), x,
                                               [](float v, const TPCRowGeometry& g) { return v < g.radiusCm; })
                            : std::lower_bound(rows.begin(), rows.end(), x,
                                               [](const TPCRowGeometry& g, float v) { return g.radiusCm < v; });
  return static_cast<int>(it - rows.begin());
}

/** @brief Fill a TPCCrossingsBatchResult of n tracks; crossingsOf(i) returns the BoundaryCrossingList of track i. */
template <typename CrossingsOf>
inline TPCCrossingsBatchResult crossingsBatch(std::size_t n, bool inputOk, float zMaxCm, float maxSnp, float bzKG,
                                              float rMinCm, float rMaxCm, float rStopCm, float halfWidthCm, int nSlots,
                                              CrossingsOf&& crossingsOf)
{
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  TPCCrossingsBatchResult out;
  out.n = n;
  out.nSlots = std::min(std::max(nSlots, 1), kBoundaryCrossCapacity);
  const std::size_t ns = static_cast<std::size_t>(out.nSlots) * n;
  out.status.assign(n, 0);
  out.nCrossings.assign(n, 0);
  out.nAll.assign(n, 0);
  for (auto* v : {&out.radiusCm, &out.zCm, &out.alphaRad, &out.tanAlpha, &out.passInCm, &out.passOutCm}) {
    v->assign(ns, kNaN);
  }
  out.boundary.assign(ns, -1);
  out.direction.assign(ns, 0);
  out.rowsBefore.assign(ns, 0);
  out.rowsInPassage.assign(ns, 0);
  out.rowsAfter.assign(ns, 0);
  const bool configOk = nSlots >= 1 && nSlots <= kBoundaryCrossCapacity && std::isfinite(bzKG) && zMaxCm > 0.f &&
                        maxSnp > 0.f && rMinCm <= rMaxCm && rStopCm > 0.f && halfWidthCm > 0.f;
  if (!configOk) {
    out.status.assign(n, 2);
    return out;
  }
  if (!inputOk) {
    out.status.assign(n, 1);
    return out;
  }
  const float cosHalf = std::cos(0.5f * o2::constants::math::SectorSpanRad);
  for (std::size_t i = 0; i < n; ++i) {
    const BoundaryCrossingList l = crossingsOf(i);
    out.status[i] = l.status | (l.n > kBoundaryCrossCapacity ? 4 : 0);
    out.nAll[i] = l.n;
    const float xEnd = std::min(l.xEndLocalCm, rMaxCm); // NaN for invalid input: no rows after
    int m = 0;
    for (int k = 0; k < std::min<int>(l.n, kBoundaryCrossCapacity); ++k) {
      const auto& c = l.crossing[k];
      if (!crossingReachesRange(c, rMinCm, rMaxCm)) {
        continue;
      }
      if (m < out.nSlots) {
        const std::size_t j = static_cast<std::size_t>(m) * n + i;
        out.radiusCm[j] = c.rCm;
        out.zCm[j] = c.zCm;
        out.alphaRad[j] = c.alphaRad;
        out.tanAlpha[j] = c.tanAlpha;
        out.passInCm[j] = c.rPassInCm;
        out.passOutCm[j] = c.rPassOutCm;
        out.boundary[j] = c.boundary;
        out.direction[j] = c.direction;
        out.rowsBefore[j] = static_cast<int16_t>(rowsBelow(c.rCm * cosHalf, false));
        const float xIn = std::max(c.rPassInCm, rMinCm) * cosHalf;
        const float xOut = std::min(c.rPassOutCm, rMaxCm) * cosHalf;
        out.rowsInPassage[j] = static_cast<int16_t>(std::max(0, rowsBelow(xOut, true) - rowsBelow(xIn, false)));
        if (xEnd > xOut) {
          out.rowsAfter[j] = static_cast<int16_t>(rowsBelow(xEnd, true) - rowsBelow(xOut, true));
        }
      }
      ++m;
    }
    out.nCrossings[i] = static_cast<int16_t>(m);
  }
  return out;
}
} // namespace boundary_cross_detail

/** @brief Crossings of many primary tracks (arrays of n; vz may be null: 0), one crossing search per track; all outputs
 * of the short crossing functions and more in one call (see `TPCCrossingsBatchResult`). With rMinCm = 80, rMaxCm = 250,
 * rStopCm = 300 and halfWidthCm = 1, slot j equals tpcCrossingRadius(j, ...) and tpcCrossingAngle(j, ...), and
 * nCrossings equals tpcCrossingN(...). nSlots: 1 to kBoundaryCrossCapacity. */
inline TPCCrossingsBatchResult tpcCrossingsPrimaryBatch(const float* phi, const float* tgl, const float* qpt,
                                                        const float* vz, std::size_t n, float bzKG, float zMaxCm,
                                                        float maxSnp, float rMinCm, float rMaxCm, float rStopCm,
                                                        float halfWidthCm, int nSlots)
{
  return boundary_cross_detail::crossingsBatch(
    n, phi && tgl && qpt, zMaxCm, maxSnp, bzKG, rMinCm, rMaxCm, rStopCm, halfWidthCm, nSlots, [&](std::size_t i) {
      return tpcCrossingsPrimary(phi[i], tgl[i], qpt[i], bzKG, vz ? vz[i] : 0.f, zMaxCm, maxSnp, rStopCm, halfWidthCm);
    });
}

/** @brief Crossings of many full track states (arrays of n, local O2 parameterization: x, alpha, y, z, snp, tgl, q/pT),
 * one crossing search per track, from the helix point closest to the beam axis (see `tpcCrossingsLocal`). The same
 * outputs as `tpcCrossingsPrimaryBatch`; with the default parameters slot j equals tpcCrossingRadiusLocal(j, ...). */
inline TPCCrossingsBatchResult tpcCrossingsLocalBatch(const float* x, const float* alpha, const float* y,
                                                      const float* z, const float* snp, const float* tgl,
                                                      const float* qpt, std::size_t n, float bzKG, float zMaxCm,
                                                      float maxSnp, float rMinCm, float rMaxCm, float rStopCm,
                                                      float halfWidthCm, int nSlots)
{
  return boundary_cross_detail::crossingsBatch(
    n, x && alpha && y && z && snp && tgl && qpt, zMaxCm, maxSnp, bzKG, rMinCm, rMaxCm, rStopCm, halfWidthCm, nSlots,
    [&](std::size_t i) {
      return tpcCrossingsLocal(x[i], alpha[i], y[i], z[i], snp[i], tgl[i], qpt[i], bzKG, zMaxCm, maxSnp, rStopCm,
                               halfWidthCm);
    });
}

///@}

/**
 * @name Short scalar functions for C++ and TTree::Draw
 *
 * Every parameter is explicit and there is no global state, so a Draw string states exactly what was computed:
 * @code
 * tree->Draw("o2::tpc::recohelpers::tpcNclL(fPhi,fTgl,fSigned1Pt,5,0.5,0,250,0.9)");
 * @endcode
 * Input is the primary-track seed (momentum azimuth phi at the vertex, tan(lambda), signed q/pT [(GeV/c)^-1]) with the
 * vertex at x = y = 0 and z = vzCm, as in `TPCPrimaryTrackSeed`. `bzKG` is the signed field [kG]; `guardCm` is applied
 * on both sides of the active-pad edge; `zMaxCm` and `maxSnp` are the `TPCSectorEdgeConfig` acceptance.
 * H = analytic helix (reference), L = stack-linear approximation, K = O2 Propagator rows (reference with the field
 * map; needs the O2 field initialized, e.g. `o2::base::Propagator::initFieldFromGRP(file)`, otherwise status 4 and 0
 * rows). The results are returned as float for TTree::Draw; invalid input gives 0 rows. `tpcMaxRadius*` is the radius of
 * the last accepted row [cm] (NaN if none) and `tpcStatus*` the `SectorEdgeStatus` code: 0 OK, 1 invalid input, 2 no
 * rows crossed, 3 propagation failed, 4 field not initialized. Use `sectorEdgeHelixRows()`, `sectorEdgeStackLinear()`
 * or `sectorEdgeO2PropagatorRows()` when lengths or row masks are needed.
 */
///@{

/** @brief Row evaluator selector of the scalar functions: 0 = H (helix), 1 = L (stack-linear), 2 = K (O2 Propagator). */
enum class TPCRowMethod : int { Helix = 0,
                                Linear = 1,
                                Propagator = 2 };

/** @brief Evaluate the H, L or K row classification for a primary-track seed with one symmetric guard. */
inline TPCSectorEdgeResult tpcSectorEdgePrimary(TPCRowMethod method, float phi, float tgl, float qpt, float bzKG,
                                                float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  TPCPrimaryTrackSeed seed;
  seed.phi = phi;
  seed.tgl = tgl;
  seed.qpt = qpt;
  seed.vz = vzCm;
  seed.bzKG = bzKG;
  TPCSectorEdgeConfig cfg;
  cfg.guardLowerCm = guardCm;
  cfg.guardUpperCm = guardCm;
  cfg.zMaxCm = zMaxCm;
  cfg.maxSnp = maxSnp;
  switch (method) {
    case TPCRowMethod::Helix:
      return sectorEdgeHelixRows(seed, cfg);
    case TPCRowMethod::Linear:
      return sectorEdgeStackLinear(seed, cfg);
    default:
      return sectorEdgeO2PropagatorRows(seed, cfg);
  }
}

/** @brief Available rows (crossed, not dead, not excluded by the guard), analytic helix. */
inline float tpcNclH(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Helix, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).nRowsAvailable;
}

/** @brief Available rows (crossed, not dead, not excluded by the guard), stack-linear approximation. */
inline float tpcNclL(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Linear, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).nRowsAvailable;
}

/** @brief Rows lost at the sector edge: dead (outside the active pads) plus excluded (inside the guard), helix. */
inline float tpcDeadH(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  const auto r = tpcSectorEdgePrimary(TPCRowMethod::Helix, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp);
  return r.nRowsDead + r.nRowsExcluded;
}

/** @brief Rows lost at the sector edge: dead (outside the active pads) plus excluded (inside the guard), linear. */
inline float tpcDeadL(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  const auto r = tpcSectorEdgePrimary(TPCRowMethod::Linear, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp);
  return r.nRowsDead + r.nRowsExcluded;
}

/** @brief Crossed rows (inside the z and snp acceptance), analytic helix. */
inline float tpcCrossedH(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Helix, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).nRowsCrossed;
}

/** @brief Crossed rows (inside the z and snp acceptance), stack-linear approximation. */
inline float tpcCrossedL(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Linear, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).nRowsCrossed;
}

/** @brief Available rows, O2 Propagator rows (K; needs the O2 field). */
inline float tpcNclK(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Propagator, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).nRowsAvailable;
}

/** @brief Rows lost at the sector edge (dead plus excluded), O2 Propagator rows (K; needs the O2 field). */
inline float tpcDeadK(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  const auto r = tpcSectorEdgePrimary(TPCRowMethod::Propagator, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp);
  return r.nRowsDead + r.nRowsExcluded;
}

/** @brief Crossed rows, O2 Propagator rows (K; needs the O2 field). */
inline float tpcCrossedK(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Propagator, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).nRowsCrossed;
}

/** @brief Radius of the last accepted row [cm] (NaN if none), analytic helix. */
inline float tpcMaxRadiusH(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Helix, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).maxRadiusCm;
}

/** @brief Radius of the last accepted row [cm] (NaN if none), stack-linear approximation. */
inline float tpcMaxRadiusL(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Linear, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).maxRadiusCm;
}

/** @brief Radius of the last accepted row [cm] (NaN if none), O2 Propagator rows (K; needs the O2 field). */
inline float tpcMaxRadiusK(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return tpcSectorEdgePrimary(TPCRowMethod::Propagator, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).maxRadiusCm;
}

/** @brief SectorEdgeStatus code (0 OK, 1 invalid input, 2 no rows, 3 propagation failed, 4 no field), helix. */
inline float tpcStatusH(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return static_cast<float>(tpcSectorEdgePrimary(TPCRowMethod::Helix, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).status);
}

/** @brief SectorEdgeStatus code (0 OK, 1 invalid input, 2 no rows, 3 propagation failed, 4 no field), linear. */
inline float tpcStatusL(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return static_cast<float>(tpcSectorEdgePrimary(TPCRowMethod::Linear, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).status);
}

/** @brief SectorEdgeStatus code (0 OK, 1 invalid input, 2 no rows, 3 propagation failed, 4 no field), O2 Propagator rows. */
inline float tpcStatusK(float phi, float tgl, float qpt, float bzKG, float guardCm, float vzCm, float zMaxCm, float maxSnp)
{
  return static_cast<float>(tpcSectorEdgePrimary(TPCRowMethod::Propagator, phi, tgl, qpt, bzKG, guardCm, vzCm, zMaxCm, maxSnp).status);
}

/** @brief Fractional position inside the 20-degree sector at cylindrical radius `radiusCm`, in [0,1).
 *
 * 0 and 1 are the sector boundaries, 0.5 the sector centre (`o2::recohelpers::dSector()` with 18 sectors, phase 0).
 * Analytic helix from the primary-track seed (`getParametersAtRadiusH()` and `stateDSector()`).
 * NaN for invalid input or an unreachable radius. The radius is a
 * cylinder, also at TRD/TOF radii; the TRD and TOF chambers are planes in the sector frame.
 */
inline float tpcDSectorAtR(float phi, float tgl, float qpt, float bzKG, float radiusCm, float vzCm)
{
  if (!std::isfinite(phi) || !std::isfinite(tgl) || !std::isfinite(qpt) || std::abs(qpt) < 1.e-12f) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const auto track = o2::recohelpers::makeTrackParFromPrimaryApproximation(phi, tgl, qpt, 0.f, 0.f, vzCm);
  const auto state = o2::recohelpers::getParametersAtRadiusH(track, radiusCm, bzKG, o2::track::DirType::DirOutward);
  return o2::recohelpers::stateDSector(state, o2::constants::math::NSectors, 0.f);
}

///@}

// Compressed row masks. Per track, the TPC time series stores which of the
// 152 pad rows have a cluster in three compressed masks of 16, 32 and 64 bits. Bit 0 is the least
// significant bit; row r belongs to bit floor(r N / 152). Bit b is set if at least m rows of its window, the rows
// c - k to c + k around its centre row c = floor((b + 0.5) 152 / N + 0.5), cut at rows 0 and 151, have a cluster:
// k = 5, 2, 1 and m = 7, 3, 2 for N = 16, 32, 64. The getters count the rows of an interval whose bit is set. They
// count rows with a cluster as given by the mask; "Crossed" in the row classification above means the rows a track
// crosses geometrically. The getter names nrowsCrossed... will change to nrowsMask... in the next version.
//
// TTree::Draw passes a 64-bit mask as a double, which keeps only 53 bits: bits 53-63 (rows 126-151) are lost or
// wrong, and the result depends on the platform. In TTree::Draw use the 16- or 32-bit masks; use the 64-bit mask in
// compiled code, RDataFrame or Python.

/** @brief Number of TPC pad rows of the compressed row masks. */
constexpr int kTPCRowMaskRows = 152;

/** @brief Bit of a compressed row mask of nBits bits (16, 32 or 64) for row `row` (0-151): row*nBits/152. */
constexpr int rowMaskBit(int row, int nBits) { return row * nBits / kTPCRowMaskRows; }

/** @brief First row represented by bit `bit` of a compressed row mask of nBits bits. */
constexpr int rowMaskFirstRow(int bit, int nBits) { return (bit * kTPCRowMaskRows + nBits - 1) / nBits; }

/** @brief Centre row of the window of bit `bit`: floor((bit + 0.5) * 152 / nBits + 0.5), in integers. */
constexpr int rowMaskCentre(int bit, int nBits) { return ((2 * bit + 1) * kTPCRowMaskRows + nBits) / (2 * nBits); }

/** @brief Half width k of the window of a bit, in rows: 5, 2, 1 for 16, 32, 64 bits; -1 for another nBits. */
constexpr int rowMaskHalfWindow(int nBits)
{
  switch (nBits) {
    case 16:
      return 5;
    case 32:
      return 2;
    case 64:
      return 1;
    default:
      return -1;
  }
}

/** @brief Rows with a cluster needed in the window to set a bit: 7, 3, 2 for 16, 32, 64 bits; -1 for another nBits. */
constexpr int rowMaskThreshold(int nBits)
{
  switch (nBits) {
    case 16:
      return 7;
    case 32:
      return 3;
    case 64:
      return 2;
    default:
      return -1;
  }
}

namespace row_mask_detail
{
/** @brief Rows r in [rowMin, rowMax] (cut to 0-151) whose bit rowMaskBit(r, nBits) is set in mask. */
inline int nRowsSet(uint64_t mask, int nBits, int rowMin, int rowMax)
{
  const int lo = std::max(rowMin, 0);
  const int hi = std::min(rowMax, kTPCRowMaskRows - 1);
  if (lo > hi) {
    return 0;
  }
  int n = 0;
  for (int b = rowMaskBit(lo, nBits); b <= rowMaskBit(hi, nBits); ++b) {
    if ((mask >> b) & uint64_t(1)) { // rows of bit b inside [lo, hi]
      n += std::min(rowMaskFirstRow(b + 1, nBits) - 1, hi) - std::max(rowMaskFirstRow(b, nBits), lo) + 1;
    }
  }
  return n;
}

/** @brief As nRowsSet, for the rows with radius (local x) in [rMinCm, rMaxCm] cos(10 deg), the row geometry of the
 * crossing rows (rowsInPassage of tpcCrossingsPrimaryBatch); NaN if a radius is NaN. */
inline float nRowsSetR(uint64_t mask, int nBits, float rMinCm, float rMaxCm)
{
  if (std::isnan(rMinCm) || std::isnan(rMaxCm)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float cosHalf = std::cos(0.5f * o2::constants::math::SectorSpanRad);
  const int rowMin = boundary_cross_detail::rowsBelow(rMinCm * cosHalf, false);
  const int rowMax = boundary_cross_detail::rowsBelow(rMaxCm * cosHalf, true) - 1;
  return static_cast<float>(nRowsSet(mask, nBits, rowMin, rowMax));
}
} // namespace row_mask_detail

/** @brief Rows with a cluster in rows [rowMin, rowMax] (cut to 0-151), from the 16-bit compressed row mask.
 * @code
 * tree->Draw("o2::tpc::recohelpers::nrowsCrossed16(rowMask16,0,62)");
 * @endcode
 */
inline int nrowsCrossed16(uint16_t mask, int rowMin, int rowMax)
{
  return row_mask_detail::nRowsSet(mask, 16, rowMin, rowMax);
}

/** @brief Rows with a cluster in rows [rowMin, rowMax] (cut to 0-151), from the 32-bit compressed row mask. */
inline int nrowsCrossed32(uint32_t mask, int rowMin, int rowMax)
{
  return row_mask_detail::nRowsSet(mask, 32, rowMin, rowMax);
}

/** @brief Rows with a cluster in rows [rowMin, rowMax] (cut to 0-151), from the 64-bit compressed row mask.
 * Not for TTree::Draw (the mask is passed as a double there, see above). */
inline int nrowsCrossed64(uint64_t mask, int rowMin, int rowMax)
{
  return row_mask_detail::nRowsSet(mask, 64, rowMin, rowMax);
}

/** @brief Rows with a cluster among the rows with radius in [rMinCm, rMaxCm] (row local x in [rMin, rMax] cos(10 deg),
 * as the crossing rows), from the 16-bit compressed row mask; NaN if a radius is NaN. Rows with a cluster in the
 * passage of a crossing (radii rPassIn, rPassOut), next to its geometric rowsInPassage:
 * @code
 * tree->Draw("o2::tpc::recohelpers::nrowsCrossedR16(rowMask16,rPassIn,rPassOut)");
 * @endcode
 */
inline float nrowsCrossedR16(uint16_t mask, float rMinCm, float rMaxCm)
{
  return row_mask_detail::nRowsSetR(mask, 16, rMinCm, rMaxCm);
}

/** @brief As nrowsCrossedR16, from the 32-bit compressed row mask. */
inline float nrowsCrossedR32(uint32_t mask, float rMinCm, float rMaxCm)
{
  return row_mask_detail::nRowsSetR(mask, 32, rMinCm, rMaxCm);
}

/** @brief As nrowsCrossedR16, from the 64-bit compressed row mask. Not for TTree::Draw (see above). */
inline float nrowsCrossedR64(uint64_t mask, float rMinCm, float rMaxCm)
{
  return row_mask_detail::nRowsSetR(mask, 64, rMinCm, rMaxCm);
}

/** @brief nrowsCrossedR16/32/64 for arrays (numpy through PyROOT): masks as 64-bit integers (16- and 32-bit masks
 * widened), nBits 16, 32 or 64 (NaN for another nBits). */
inline std::vector<float> nrowsCrossedRBatch(const uint64_t* mask, const float* rMinCm, const float* rMaxCm,
                                             std::size_t n, int nBits)
{
  std::vector<float> out(n, std::numeric_limits<float>::quiet_NaN());
  if (rowMaskHalfWindow(nBits) < 0) {
    return out;
  }
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = row_mask_detail::nRowsSetR(mask[i], nBits, rMinCm[i], rMaxCm[i]);
  }
  return out;
}

} // namespace o2::tpc::recohelpers

#endif // ALICEO2_TRACKTOOLS_TRACKGEOMETRY_H_

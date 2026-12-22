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

#include "ReconstructionDataFormats/TrackParametrizationWithError.h"
#include "ReconstructionDataFormats/Vertex.h"
#include "ReconstructionDataFormats/DCA.h"
#include "CommonConstants/MathConstants.h"
#include <GPUCommonLogger.h>

#ifndef GPUCA_GPUCODE_DEVICE
#include <iostream>
#endif

#ifndef GPUCA_ALIGPUCODE
#include <fmt/printf.h>
#include "ReconstructionDataFormats/TrackFwd.h"
#endif

using namespace o2::track;
using namespace o2::gpu;

//______________________________________________________________
template <typename value_T>
GPUd() void TrackParametrizationWithError<value_T>::invert()
{
  // Transform this track to the local coord. system rotated by 180 deg.
  this->invertParam();
  // since the fP1 and fP2 are not inverted, their covariances with others change sign
  mC[kSigZY] = -mC[kSigZY];
  mC[kSigSnpY] = -mC[kSigSnpY];
  mC[kSigTglZ] = -mC[kSigTglZ];
  mC[kSigTglSnp] = -mC[kSigTglSnp];
  mC[kSigQ2PtZ] = -mC[kSigQ2PtZ];
  mC[kSigQ2PtSnp] = -mC[kSigQ2PtSnp];
}

//______________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::propagateTo(value_t xk, value_t bz)
{
  //----------------------------------------------------------------
  // propagate this track to the plane X=xk (cm) in the field "b" (kG)
  //----------------------------------------------------------------
  if (this->getAbsCharge() == 0) {
    bz = 0;
  }
  value_t dx = xk - this->getX();
  if (gpu::CAMath::Abs(dx) < constants::math::Almost0) {
    return true;
  }
  value_t crv = this->getCurvature(bz);
  value_t x2r = crv * dx;
  value_t f1 = this->getSnp(), f2 = f1 + x2r;
  if ((gpu::CAMath::Abs(f1) > constants::math::Almost1) || (gpu::CAMath::Abs(f2) > constants::math::Almost1)) {
    return false;
  }
  value_t r1 = math_utils::detail::sqrt<value_t>((1.f - f1) * (1.f + f1));
  if (gpu::CAMath::Abs(r1) < constants::math::Almost0) {
    return false;
  }
  value_t r2 = math_utils::detail::sqrt<value_t>((1.f - f2) * (1.f + f2));
  if (gpu::CAMath::Abs(r2) < constants::math::Almost0) {
    return false;
  }
  double r1pr2Inv = 1. / (r1 + r2);
  double dy2dx = (f1 + f2) * r1pr2Inv;
  const auto dy2dxF = static_cast<value_t>(dy2dx); // the parameter update does not need the double
  bool arcz = gpu::CAMath::Abs(x2r) > 0.05f;
  params_t dP{0.f};
  if (arcz) {
    // for small dx/R the linear apporximation of the arc by the segment is OK,
    // but at large dx/R the error is very large and leads to incorrect Z propagation
    // angle traversed delta = 2*asin(dist_start_end / R / 2), hence the arc is: R*deltaPhi
    // The dist_start_end is obtained from sqrt(dx^2+dy^2) = x/(r1+r2)*sqrt(2+f1*f2+r1*r2)
    //    double chord = dx*TMath::Sqrt(1+dy2dx*dy2dx);   // distance from old position to new one
    //    double rot = 2*TMath::ASin(0.5*chord*crv); // angular difference seen from the circle center
    //    track1 += rot/crv*track3;
    //
    auto arg = r1 * f2 - r2 * f1;
    if (gpu::CAMath::Abs(arg) > constants::math::Almost1) {
      return false;
    }
    value_t rot = math_utils::detail::asin<value_t>(arg); // more economic version from Yura.
    if (f1 * f1 + f2 * f2 > 1.f && f1 * f2 < 0.f) { // special cases of large rotations or large abs angles
      if (f2 > 0.f) {
        rot = constants::math::PI - rot; //
      } else {
        rot = -constants::math::PI - rot;
      }
    }
    dP[kZ] = this->getTgl() / crv * rot;
  } else {
    dP[kZ] = dx * (r2 + f2 * dy2dxF) * this->getTgl();
  }
  this->setX(xk);
  dP[kY] = dx * dy2dxF;
  dP[kSnp] = x2r;

  this->updateParams(dP); // apply corrections

  value_t &c00 = mC[kSigY2], &c10 = mC[kSigZY], &c11 = mC[kSigZ2], &c20 = mC[kSigSnpY], &c21 = mC[kSigSnpZ],
          &c22 = mC[kSigSnp2], &c30 = mC[kSigTglY], &c31 = mC[kSigTglZ], &c32 = mC[kSigTglSnp], &c33 = mC[kSigTgl2],
          &c40 = mC[kSigQ2PtY], &c41 = mC[kSigQ2PtZ], &c42 = mC[kSigQ2PtSnp], &c43 = mC[kSigQ2PtTgl],
          &c44 = mC[kSigQ2Pt2];

  // evaluate matrix in double prec.
  value_t kb = bz * constants::math::B2C;
  double r2inv = 1. / r2, r1inv = 1. / r1;
  double dx2r1pr2 = dx * r1pr2Inv;

  double hh = dx2r1pr2 * r2inv * (1. + r1 * r2 + f1 * f2), jj = dx * (dy2dx - f2 * r2inv);
  double f02 = hh * r1inv;
  double f04 = hh * dx2r1pr2 * kb;
  double f24 = dx * kb; // x2r/mP[kQ2Pt];
  double f12 = this->getTgl() * (f02 * f2 + jj);
  double f13 = dx * (r2 + f2 * dy2dx);
  double f14 = this->getTgl() * (f04 * f2 + jj * f24);

  // b = C*ft
  double b00 = f02 * c20 + f04 * c40, b01 = f12 * c20 + f14 * c40 + f13 * c30;
  double b02 = f24 * c40;
  double b10 = f02 * c21 + f04 * c41, b11 = f12 * c21 + f14 * c41 + f13 * c31;
  double b12 = f24 * c41;
  double b20 = f02 * c22 + f04 * c42, b21 = f12 * c22 + f14 * c42 + f13 * c32;
  double b22 = f24 * c42;
  double b40 = f02 * c42 + f04 * c44, b41 = f12 * c42 + f14 * c44 + f13 * c43;
  double b42 = f24 * c44;
  double b30 = f02 * c32 + f04 * c43, b31 = f12 * c32 + f14 * c43 + f13 * c33;
  double b32 = f24 * c43;

  // a = f*b = f*C*ft
  double a00 = f02 * b20 + f04 * b40, a01 = f02 * b21 + f04 * b41, a02 = f02 * b22 + f04 * b42;
  double a11 = f12 * b21 + f14 * b41 + f13 * b31, a12 = f12 * b22 + f14 * b42 + f13 * b32;
  double a22 = f24 * b42;

  // F*C*Ft = C + (b + bt + a)
  c00 += b00 + b00 + a00;
  c10 += b10 + b01 + a01;
  c20 += b20 + b02 + a02;
  c30 += b30;
  c40 += b40;
  c11 += b11 + b11 + a11;
  c21 += b21 + b12 + a12;
  c31 += b31;
  c41 += b41;
  c22 += b22 + b22 + a22;
  c32 += b32;
  c42 += b42;

  checkCovariance();

  return true;
}

//______________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::propagateTo(value_t xk, TrackParametrization<value_T>& linRef0, value_t bz)
{
  //----------------------------------------------------------------
  // propagate this track to the plane X=xk (cm) in the field "b" (kG), using linRef as linearization point
  //----------------------------------------------------------------
  if (this->getAbsCharge() == 0) {
    bz = 0;
  }
  value_t dx = xk - this->getX();
  if (gpu::CAMath::Abs(dx) < constants::math::Almost0) {
    this->setX(xk);
    linRef0.setX(xk);
    return true;
  }
  // propagate reference track
  TrackParametrization<value_T> linRef1 = linRef0;
  if (!linRef1.propagateTo(xk, bz)) {
    return false;
  }
  value_t kb = bz * constants::math::B2C;
  // evaluate in double prec.
  double snpRef0 = linRef0.getSnp(), cspRef0 = math_utils::detail::sqrt<value_t>((1 - snpRef0) * (1 + snpRef0));
  double snpRef1 = linRef1.getSnp(), cspRef1 = math_utils::detail::sqrt<value_t>((1 - snpRef1) * (1 + snpRef1));
  double cspRef0Inv = 1 / cspRef0, cspRef1Inv = 1 / cspRef1, cc = cspRef0 + cspRef1, ccInv = 1 / cc, dy2dx = (snpRef0 + snpRef1) * ccInv;
  double dxccInv = dx * ccInv, hh = dxccInv * cspRef1Inv * (1 + cspRef0 * cspRef1 + snpRef0 * snpRef1), jj = dx * (dy2dx - snpRef1 * cspRef1Inv);

  double f02 = hh * cspRef0Inv;
  double f04 = hh * dxccInv * kb;
  double f24 = dx * kb;
  double f12 = linRef0.getTgl() * (f02 * snpRef1 + jj);
  double f13 = dx * (cspRef1 + snpRef1 * dy2dx); // dS
  double f14 = linRef0.getTgl() * (f04 * snpRef1 + jj * f24);

  // difference between the current and reference state
  value_t diff[5];
  for (int i = 0; i < 5; i++) {
    diff[i] = this->getParam(i) - linRef0.getParam(i);
  }
  value_t snpUpd = snpRef1 + diff[kSnp] + f24 * diff[kQ2Pt];
  if (gpu::CAMath::Abs(snpUpd) > constants::math::Almost1) {
    return false;
  }
  linRef0 = linRef1; // update reference track
  this->setX(xk);
  this->setY(linRef1.getY() + diff[kY] + f02 * diff[kSnp] + f04 * diff[kQ2Pt]);
  this->setZ(linRef1.getZ() + diff[kZ] + f12 * diff[kSnp] + f13 * diff[kTgl] + f14 * diff[kQ2Pt]);
  this->setSnp(snpUpd);
  this->setTgl(linRef1.getTgl() + diff[kTgl]);
  this->setQ2Pt(linRef1.getQ2Pt() + diff[kQ2Pt]);

  value_t &c00 = mC[kSigY2], &c10 = mC[kSigZY], &c11 = mC[kSigZ2], &c20 = mC[kSigSnpY], &c21 = mC[kSigSnpZ],
          &c22 = mC[kSigSnp2], &c30 = mC[kSigTglY], &c31 = mC[kSigTglZ], &c32 = mC[kSigTglSnp], &c33 = mC[kSigTgl2],
          &c40 = mC[kSigQ2PtY], &c41 = mC[kSigQ2PtZ], &c42 = mC[kSigQ2PtSnp], &c43 = mC[kSigQ2PtTgl],
          &c44 = mC[kSigQ2Pt2];

  // b = C*ft
  double b00 = f02 * c20 + f04 * c40, b01 = f12 * c20 + f14 * c40 + f13 * c30;
  double b02 = f24 * c40;
  double b10 = f02 * c21 + f04 * c41, b11 = f12 * c21 + f14 * c41 + f13 * c31;
  double b12 = f24 * c41;
  double b20 = f02 * c22 + f04 * c42, b21 = f12 * c22 + f14 * c42 + f13 * c32;
  double b22 = f24 * c42;
  double b40 = f02 * c42 + f04 * c44, b41 = f12 * c42 + f14 * c44 + f13 * c43;
  double b42 = f24 * c44;
  double b30 = f02 * c32 + f04 * c43, b31 = f12 * c32 + f14 * c43 + f13 * c33;
  double b32 = f24 * c43;

  // a = f*b = f*C*ft
  double a00 = f02 * b20 + f04 * b40, a01 = f02 * b21 + f04 * b41, a02 = f02 * b22 + f04 * b42;
  double a11 = f12 * b21 + f14 * b41 + f13 * b31, a12 = f12 * b22 + f14 * b42 + f13 * b32;
  double a22 = f24 * b42;

  // F*C*Ft = C + (b + bt + a)
  c00 += b00 + b00 + a00;
  c10 += b10 + b01 + a01;
  c20 += b20 + b02 + a02;
  c30 += b30;
  c40 += b40;
  c11 += b11 + b11 + a11;
  c21 += b21 + b12 + a12;
  c31 += b31;
  c41 += b41;
  c22 += b22 + b22 + a22;
  c32 += b32;
  c42 += b42;

  checkCovariance();

  return true;
}

//______________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::testRotate(value_t) const
{
  // no ops
  return true;
}

//______________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::rotate(value_t alpha)
{
  // rotate to alpha frame
  if (gpu::CAMath::Abs(this->getSnp()) > constants::math::Almost1) {
    LOGP(debug, "Precondition is not satisfied: |sin(phi)|>1 ! {:f}", this->getSnp());
    return false;
  }
  //
  math_utils::detail::bringToPMPi<value_t>(alpha);
  //
  value_t ca = 0, sa = 0;
  math_utils::detail::sincos(alpha - this->getAlpha(), sa, ca);
  value_t snp = this->getSnp(), csp = math_utils::detail::sqrt<value_t>((1.f - snp) * (1.f + snp)); // Improve precision
  // RS: check if rotation does no invalidate track model (cos(local_phi)>=0, i.e. particle
  // direction in local frame is along the X axis
  if ((csp * ca + snp * sa) < 0) {
    // LOGP(warning,"Rotation failed: local cos(phi) would become {:.2f}", csp * ca + snp * sa);
    return false;
  }
  //

  value_t updSnp = snp * ca - csp * sa;
  if (gpu::CAMath::Abs(updSnp) > constants::math::Almost1) {
    LOGP(debug, "Rotation failed: new snp {:.2f}", updSnp);
    return false;
  }
  value_t xold = this->getX(), yold = this->getY();
  this->setAlpha(alpha);
  this->setX(xold * ca + yold * sa);
  this->setY(-xold * sa + yold * ca);
  this->setSnp(updSnp);

  if (gpu::CAMath::Abs(csp) < constants::math::Almost0) {
    LOGP(debug, "Too small cosine value {:f}", csp);
    csp = constants::math::Almost0;
  }

  value_t rr = (ca + snp / csp * sa);

  mC[kSigY2] *= (ca * ca);
  mC[kSigZY] *= ca;
  mC[kSigSnpY] *= ca * rr;
  mC[kSigSnpZ] *= rr;
  mC[kSigSnp2] *= rr * rr;
  mC[kSigTglY] *= ca;
  mC[kSigTglSnp] *= rr;
  mC[kSigQ2PtY] *= ca;
  mC[kSigQ2PtSnp] *= rr;

  checkCovariance();
  return true;
}

//______________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::rotate(value_t alpha, TrackParametrization<value_T>& linRef0, value_t bz)
{
  // RS: similar to int32_t GPUTPCGMPropagator::RotateToAlpha(float newAlpha), i.e. rotate the track to new frame alpha, using linRef as linearization point
  // rotate to alpha frame the reference (linearization point) trackParam, then align the current track to it
  if (gpu::CAMath::Abs(this->getSnp()) > constants::math::Almost1) {
    LOGP(debug, "Precondition is not satisfied: |sin(phi)|>1 ! {:f}", this->getSnp());
    return false;
  }
  //
  math_utils::detail::bringToPMPi<value_t>(alpha);
  //
  value_t ca = 0, sa = 0;
  TrackParametrization<value_T> linRef1 = linRef0;
  // rotate the reference, adjusting alpha to +-pi, return precalculated cos and sin of alpha - alphaOld
  if (!linRef1.rotateParam(alpha, ca, sa)) {
    return false;
  }

  value_t trackX = this->getX() * ca + this->getY() * sa; // X of the rotated current track
  if (!linRef1.propagateParamTo(trackX, bz)) {
    return false;
  }

  // now rotate the current track
  value_t snp = this->getSnp(), csp = math_utils::detail::sqrt<value_t>((1.f - snp) * (1.f + snp)), updSnp = snp * ca - csp * sa;
  if ((csp * ca + snp * sa) < 0 || gpu::CAMath::Abs(updSnp) > constants::math::Almost1) {
    // LOGP(warning,"Rotation failed: local cos(phi) would become {:.2f}", csp * ca + snp * sa);
    return false;
  }
  this->setY(-sa * this->getX() + ca * this->getY());
  this->setX(trackX);
  this->setSnp(updSnp);
  this->setAlpha(alpha);

  // rotate covariance, accounting for the extra error from the rotated X
  value_t snpRef0 = linRef0.getSnp(), cspRef0 = math_utils::detail::sqrt<value_t>((value_t(1) - snpRef0) * (value_t(1) + snpRef0)); // original reference
  value_t snpRef1 = linRef1.getSnp(), cspRef1 = ca * cspRef0 + sa * snpRef0;                                        // rotated reference
  value_t rr = cspRef1 / cspRef0;                                                                                   // cos1_ref / cos0_ref

  // "extra row" of the lower triangle of cov. matrix
  value_t cXSigY = mC[kSigY2] * ca * sa;
  value_t cXSigZ = mC[kSigZY] * sa;
  value_t cXSigSnp = mC[kSigSnpY] * rr * sa;
  value_t cXSigTgl = mC[kSigTglY] * sa;
  value_t cXSigQ2Pt = mC[kSigQ2PtY] * sa;
  value_t cSigX2 = mC[kSigY2] * sa * sa;

  // plane rotation of existing cov matrix
  mC[kSigY2] *= ca * ca;
  mC[kSigZY] *= ca;
  mC[kSigSnpY] *= ca * rr;
  mC[kSigSnpZ] *= rr;
  mC[kSigSnp2] *= rr * rr;
  mC[kSigTglY] *= ca;
  mC[kSigTglSnp] *= rr;
  mC[kSigQ2PtY] *= ca;
  mC[kSigQ2PtSnp] *= rr;

  // transport covariance from pseudo 6x6 matrix to usual 5x5, Jacobian (trust to Sergey):
  auto cspRef1Inv = value_t(1) / cspRef1;
  auto j3 = -snpRef1 * cspRef1Inv;          // -pYmod/pXmod = -tg_pho = -sin_phi_mod / cos_phi_mod
  auto j4 = -linRef1.getTgl() * cspRef1Inv; // -pZmod/pXmod = -tgl_mod / cos_phi_mod
  auto j5 = linRef1.getCurvature(bz);
  //       Y  Z Sin DzDs q/p  X
  //  { {  1, 0, 0,  0,  0,  j3 }, // Y
  //    {  0, 1, 0,  0,  0,  j4 }, // Z
  //    {  0, 0, 1,  0,  0,  j5 }, // snp
  //    {  0, 0, 0,  1,  0,   0 }, // tgl
  //    {  0, 0, 0,  0,  1,   0 } }; // q/pt
  auto hXSigY = cXSigY + cSigX2 * j3;
  auto hXSigZ = cXSigZ + cSigX2 * j4;
  auto hXSigSnp = cXSigSnp + cSigX2 * j5;

  mC[kSigY2] += j3 * (cXSigY + hXSigY);
  mC[kSigZ2] += j4 * (cXSigZ + hXSigZ);
  mC[kSigSnpY] += cXSigSnp * j3 + hXSigY * j5;
  mC[kSigSnp2] += j5 * (cXSigSnp + hXSigSnp);
  mC[kSigTglZ] += cXSigTgl * j4;
  mC[kSigQ2PtY] += cXSigQ2Pt * j3;
  mC[kSigQ2PtSnp] += cXSigQ2Pt * j5;

  mC[kSigZY] += cXSigZ * j3 + hXSigY * j4;
  mC[kSigSnpZ] += cXSigSnp * j4 + hXSigZ * j5;
  mC[kSigTglY] += cXSigTgl * j3;
  mC[kSigTglSnp] += cXSigTgl * j5;
  mC[kSigQ2PtZ] += cXSigQ2Pt * j4;

  checkCovariance();
  linRef0 = linRef1;

  return true;
}

//_______________________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::propagateToDCA(const o2::dataformats::VertexBase& vtx, value_t b, o2::dataformats::DCA* dca, value_t maxD)
{
  // propagate track to DCA to the vertex
  value_t sn, cs, alp = this->getAlpha();
  o2::math_utils::detail::sincos(alp, sn, cs);
  value_t x = this->getX(), y = this->getY(), snp = this->getSnp(), csp = math_utils::detail::sqrt<value_t>((1.f - snp) * (1.f + snp));
  value_t xv = vtx.getX() * cs + vtx.getY() * sn, yv = -vtx.getX() * sn + vtx.getY() * cs, zv = vtx.getZ();
  x -= xv;
  y -= yv;
  // Estimate the impact parameter neglecting the track curvature
  value_t d = gpu::CAMath::Abs(x * snp - y * csp);
  if (d > maxD) {
    if (dca) { // provide default DCA for failed propag
      dca->set(o2::track::DefaultDCA, o2::track::DefaultDCA,
               o2::track::DefaultDCACov, o2::track::DefaultDCACov, o2::track::DefaultDCACov);
    }
    return false;
  }
  value_t crv = this->getCurvature(b);
  value_t tgfv = -(crv * x - snp) / (crv * y + csp);
  sn = tgfv / math_utils::detail::sqrt<value_t>(1.f + tgfv * tgfv);
  cs = math_utils::detail::sqrt<value_t>((1.f - sn) * (1.f + sn));
  cs = (gpu::CAMath::Abs(tgfv) > constants::math::Almost0) ? sn / tgfv : constants::math::Almost1;

  x = xv * cs + yv * sn;
  yv = -xv * sn + yv * cs;
  xv = x;

  auto tmpT(*this); // operate on the copy to recover after the failure
  alp += math_utils::detail::asin<value_t>(sn);
  if (!tmpT.rotate(alp) || !tmpT.propagateTo(xv, b)) {
#if !defined(GPUCA_ALIGPUCODE)
    LOG(debug) << "failed to propagate to alpha=" << alp << " X=" << xv << vtx << " | Track is: " << tmpT.asString();
#endif
    if (dca) { // provide default DCA for failed propag
      dca->set(o2::track::DefaultDCA, o2::track::DefaultDCA,
               o2::track::DefaultDCACov, o2::track::DefaultDCACov, o2::track::DefaultDCACov);
    }
    return false;
  }
  *this = tmpT;
  if (dca) {
    o2::math_utils::detail::sincos(alp, sn, cs);
    auto s2ylocvtx = vtx.getSigmaX2() * sn * sn + vtx.getSigmaY2() * cs * cs - 2. * vtx.getSigmaXY() * cs * sn;
    dca->set(this->getY() - yv, this->getZ() - zv, getSigmaY2() + s2ylocvtx, getSigmaZY(), getSigmaZ2() + vtx.getSigmaZ2());
  }
  return true;
}

//______________________________________________________________
template <typename value_T>
GPUd() TrackParametrizationWithError<value_T>::TrackParametrizationWithError(const dim3_t& xyz, const dim3_t& pxpypz,
                                                                             const std::array<value_t, kLabCovMatSize>& cv, int charge, bool sectorAlpha, const PID pid)
{
  // construct track param and covariance from kinematics and lab errors
  set(xyz, pxpypz, cv, charge, sectorAlpha, pid);
}

//______________________________________________________________
template <typename value_T>
GPUd() void TrackParametrizationWithError<value_T>::set(const dim3_t& xyz, const dim3_t& pxpypz,
                                                        const std::array<value_t, kLabCovMatSize>& cv, int charge, bool sectorAlpha, const PID pid)
{
  // set track param and covariance from kinematics and lab errors

  // Alpha of the frame is defined as:
  // sectorAlpha == false : -> angle of pt direction
  // sectorAlpha == true  : -> angle of the sector from X,Y coordinate for r>1
  //                           angle of pt direction for r==0
  //
  //
  constexpr value_t kSafe = 1e-5f;
  value_t radPos2 = xyz[0] * xyz[0] + xyz[1] * xyz[1];
  value_t alp = 0;
  if (sectorAlpha || radPos2 < 1) {
    alp = math_utils::detail::atan2<value_t>(pxpypz[1], pxpypz[0]);
  } else {
    alp = math_utils::detail::atan2<value_t>(xyz[1], xyz[0]);
  }
  if (sectorAlpha) {
    alp = math_utils::detail::angle2Alpha<value_t>(alp);
  }
  //
  value_t sn, cs;
  math_utils::detail::sincos(alp, sn, cs);
  // protection against cosp<0
  if (cs * pxpypz[0] + sn * pxpypz[1] < 0) {
    LOG(debug) << "alpha from phiPos() will invalidate this track parameters, overriding to alpha from phi()";
    alp = math_utils::detail::atan2<value_t>(pxpypz[1], pxpypz[0]);
    if (sectorAlpha) {
      alp = math_utils::detail::angle2Alpha<value_t>(alp);
    }
    math_utils::detail::sincos(alp, sn, cs);
  }
  // protection:  avoid alpha being too close to 0 or +-pi/2
  if (gpu::CAMath::Abs(sn) < 2.f * kSafe) {
    if (alp > 0) {
      alp += alp < constants::math::PIHalf ? 2.f * kSafe : -2.f * kSafe;
    } else {
      alp += alp > -constants::math::PIHalf ? -2.f * kSafe : 2.f * kSafe;
    }
    math_utils::detail::sincos(alp, sn, cs);
  } else if (gpu::CAMath::Abs(cs) < 2.f * kSafe) {
    if (alp > 0) {
      alp += alp > constants::math::PIHalf ? 2.f * kSafe : -2.f * kSafe;
    } else {
      alp += alp > -constants::math::PIHalf ? 2.f * kSafe : -2.f * kSafe;
    }
    math_utils::detail::sincos(alp, sn, cs);
  }
  // get the vertex of origin and the momentum
  dim3_t ver{xyz[0], xyz[1], xyz[2]};
  dim3_t mom{pxpypz[0], pxpypz[1], pxpypz[2]};
  //
  // Rotate to the local coordinate system
  math_utils::detail::rotateZ<value_t>(ver, -alp);
  math_utils::detail::rotateZ<value_t>(mom, -alp);
  //
  const value_t pt2 = mom[0] * mom[0] + mom[1] * mom[1];
  const value_t pt = math_utils::detail::sqrt<value_t>(pt2);
  const value_t ptI = 1.f / pt;
  this->setX(ver[0]);
  this->setAlpha(alp);
  this->setY(ver[1]);
  this->setZ(ver[2]);
  this->setSnp(mom[1] * ptI); // cos(phi)
  this->setTgl(mom[2] * ptI); // tg(lambda)
  this->setAbsCharge(gpu::CAMath::Abs(charge));
  this->setQ2Pt(charge ? ptI * charge : ptI);
  this->setPID(pid);
  //
  if (gpu::CAMath::Abs(1.f - this->getSnp()) < kSafe) {
    this->setSnp(1.f - kSafe); // Protection
  } else if (gpu::CAMath::Abs(-1.f - this->getSnp()) < kSafe) {
    this->setSnp(-1.f + kSafe); // Protection
  }
  //
  // Covariance matrix from the fixed-alpha Jacobian
  // d(Y,Z,snp,tgl,q/pt) / d(X,Y,Z,Px,Py,Pz).
  const value_t pt3I = ptI / pt2;
  const value_t qeff = charge ? static_cast<value_t>(charge) : 1.f;

  value_t cLab[6][6] = {};
  int idx = 0;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j <= i; ++j) {
      cLab[i][j] = cLab[j][i] = cv[idx++];
    }
  }

  value_t jac[5][6] = {};
  jac[kY][0] = -sn;
  jac[kY][1] = cs;
  jac[kZ][2] = 1.;

  const value_t u = mom[0];
  const value_t v = mom[1];
  const value_t w = mom[2];
  const value_t dSnpDu = -u * v * pt3I;
  const value_t dSnpDv = u * u * pt3I;
  const value_t dTglDu = -w * u * pt3I;
  const value_t dTglDv = -w * v * pt3I;
  const value_t dTglDw = ptI;
  const value_t dQ2PtDu = -qeff * u * pt3I;
  const value_t dQ2PtDv = -qeff * v * pt3I;

  jac[kSnp][3] = dSnpDu * cs - dSnpDv * sn;
  jac[kSnp][4] = dSnpDu * sn + dSnpDv * cs;
  jac[kTgl][3] = dTglDu * cs - dTglDv * sn;
  jac[kTgl][4] = dTglDu * sn + dTglDv * cs;
  jac[kTgl][5] = dTglDw;
  jac[kQ2Pt][3] = dQ2PtDu * cs - dQ2PtDv * sn;
  jac[kQ2Pt][4] = dQ2PtDu * sn + dQ2PtDv * cs;

  for (int i = 0; i < kNParams; ++i) {
    for (int j = 0; j <= i; ++j) {
      value_t cij = 0.;
      for (int k = 0; k < 6; ++k) {
        for (int l = 0; l < 6; ++l) {
          cij += jac[i][k] * cLab[k][l] * jac[j][l];
        }
      }
      mC[CovarMap[i][j]] = cij;
    }
  }
  checkCovariance();
}

//____________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::propagateTo(value_t xk, const dim3_t& b)
{
  //----------------------------------------------------------------
  // Extrapolate this track to the plane X=xk in the field b[].
  //
  // X [cm] is in the "tracking coordinate system" of this track.
  // b[]={Bx,By,Bz} [kG] is in the Global coordidate system.
  //----------------------------------------------------------------

  value_t dx = xk - this->getX();
  if (gpu::CAMath::Abs(dx) < constants::math::Almost0) {
    return true;
  }
  // Do not propagate tracks outside the ALICE detector
  if (gpu::CAMath::Abs(dx) > 1e5 || gpu::CAMath::Abs(this->getY()) > 1e5 || gpu::CAMath::Abs(this->getZ()) > 1e5) {
    LOG(warning) << "Anomalous track, target X:" << xk;
    //    print();
    return false;
  }
  value_t crv = (gpu::CAMath::Abs(b[2]) < constants::math::Almost0) ? 0.f : this->getCurvature(b[2]);
  if (gpu::CAMath::Abs(crv) < constants::math::Almost0) {
    return propagateTo(xk, b[2]); // straight track, but its derivatives over q/pt depend on the field
  }
  value_t x2r = crv * dx;
  value_t f1 = this->getSnp(), f2 = f1 + x2r;
  if ((gpu::CAMath::Abs(f1) > constants::math::Almost1) || (gpu::CAMath::Abs(f2) > constants::math::Almost1)) {
    return false;
  }
  value_t r1 = math_utils::detail::sqrt<value_t>((1.f - f1) * (1.f + f1));
  if (gpu::CAMath::Abs(r1) < constants::math::Almost0) {
    return false;
  }
  value_t r2 = math_utils::detail::sqrt<value_t>((1.f - f2) * (1.f + f2));
  if (gpu::CAMath::Abs(r2) < constants::math::Almost0) {
    return false;
  }
  double r1pr2Inv = 1. / (r1 + r2), r2inv = 1. / r2, r1inv = 1. / r1;
  double dy2dx = (f1 + f2) * r1pr2Inv, dx2r1pr2 = dx * r1pr2Inv;
  value_t step = (gpu::CAMath::Abs(x2r) < 0.05f) ? value_t(dx * gpu::CAMath::Abs(r2 + f2 * dy2dx))                                                                          // chord
                                                 : 2.f * math_utils::detail::asin<value_t>(0.5f * dx * math_utils::detail::sqrt<value_t>(1.f + dy2dx * dy2dx) * crv) / crv; // arc
  step *= math_utils::detail::sqrt<value_t>(1.f + this->getTgl() * this->getTgl());
  //
  // get the track x,y,z,px/p,py/p,pz/p,p,sinAlpha,cosAlpha in the Global System
  std::array<value_t, 9> vecLab{0.f};
  if (!this->getPosDirGlo(vecLab)) {
    return false;
  }
  //
  // matrix transformed with Bz component only
  value_t &c00 = mC[kSigY2], &c10 = mC[kSigZY], &c11 = mC[kSigZ2], &c20 = mC[kSigSnpY], &c21 = mC[kSigSnpZ],
          &c22 = mC[kSigSnp2], &c30 = mC[kSigTglY], &c31 = mC[kSigTglZ], &c32 = mC[kSigTglSnp], &c33 = mC[kSigTgl2],
          &c40 = mC[kSigQ2PtY], &c41 = mC[kSigQ2PtZ], &c42 = mC[kSigQ2PtSnp], &c43 = mC[kSigQ2PtTgl],
          &c44 = mC[kSigQ2Pt2];

  // evaluate matrix in double prec.
  value_t kb = b[2] * constants::math::B2C;
  double hh = dx2r1pr2 * r2inv * (1. + r1 * r2 + f1 * f2), jj = dx * (dy2dx - f2 * r2inv);
  double f02 = hh * r1inv;
  double f04 = hh * dx2r1pr2 * kb;
  double f24 = dx * kb; // x2r/mP[kQ2Pt];
  double f12 = this->getTgl() * (f02 * f2 + jj);
  double f13 = dx * (r2 + f2 * dy2dx);
  double f14 = this->getTgl() * (f04 * f2 + jj * f24);

  // b = C*ft
  double b00 = f02 * c20 + f04 * c40, b01 = f12 * c20 + f14 * c40 + f13 * c30;
  double b02 = f24 * c40;
  double b10 = f02 * c21 + f04 * c41, b11 = f12 * c21 + f14 * c41 + f13 * c31;
  double b12 = f24 * c41;
  double b20 = f02 * c22 + f04 * c42, b21 = f12 * c22 + f14 * c42 + f13 * c32;
  double b22 = f24 * c42;
  double b40 = f02 * c42 + f04 * c44, b41 = f12 * c42 + f14 * c44 + f13 * c43;
  double b42 = f24 * c44;
  double b30 = f02 * c32 + f04 * c43, b31 = f12 * c32 + f14 * c43 + f13 * c33;
  double b32 = f24 * c43;

  // a = f*b = f*C*ft
  double a00 = f02 * b20 + f04 * b40, a01 = f02 * b21 + f04 * b41, a02 = f02 * b22 + f04 * b42;
  double a11 = f12 * b21 + f14 * b41 + f13 * b31, a12 = f12 * b22 + f14 * b42 + f13 * b32;
  double a22 = f24 * b42;

  // F*C*Ft = C + (b + bt + a)
  c00 += b00 + b00 + a00;
  c10 += b10 + b01 + a01;
  c20 += b20 + b02 + a02;
  c30 += b30;
  c40 += b40;
  c11 += b11 + b11 + a11;
  c21 += b21 + b12 + a12;
  c31 += b31;
  c41 += b41;
  c22 += b22 + b22 + a22;
  c32 += b32;
  c42 += b42;

  checkCovariance();

  // Rotate to the system where Bx=By=0.
  value_t bxy2 = b[0] * b[0] + b[1] * b[1];
  value_t bt = math_utils::detail::sqrt<value_t>(bxy2);
  value_t cosphi = 1.f, sinphi = 0.f;
  if (bt > constants::math::Almost0) {
    cosphi = b[0] / bt;
    sinphi = b[1] / bt;
  }
  value_t bb = math_utils::detail::sqrt<value_t>(bxy2 + b[2] * b[2]);
  value_t costet = 1., sintet = 0.;
  if (bb > constants::math::Almost0) {
    costet = b[2] / bb;
    sintet = bt / bb;
  }
  std::array<value_t, 7> vect{costet * cosphi * vecLab[0] + costet * sinphi * vecLab[1] - sintet * vecLab[2],
                              -sinphi * vecLab[0] + cosphi * vecLab[1],
                              sintet * cosphi * vecLab[0] + sintet * sinphi * vecLab[1] + costet * vecLab[2],
                              costet * cosphi * vecLab[3] + costet * sinphi * vecLab[4] - sintet * vecLab[5],
                              -sinphi * vecLab[3] + cosphi * vecLab[4],
                              sintet * cosphi * vecLab[3] + sintet * sinphi * vecLab[4] + costet * vecLab[5],
                              vecLab[6]};

  // Do the helix step
  value_t q = this->getCharge();
  g3helx3(q * bb, step, vect);

  // Rotate back to the Global System
  vecLab[0] = cosphi * costet * vect[0] - sinphi * vect[1] + cosphi * sintet * vect[2];
  vecLab[1] = sinphi * costet * vect[0] + cosphi * vect[1] + sinphi * sintet * vect[2];
  vecLab[2] = -sintet * vect[0] + costet * vect[2];

  vecLab[3] = cosphi * costet * vect[3] - sinphi * vect[4] + cosphi * sintet * vect[5];
  vecLab[4] = sinphi * costet * vect[3] + cosphi * vect[4] + sinphi * sintet * vect[5];
  vecLab[5] = -sintet * vect[3] + costet * vect[5];

  // Rotate back to the Tracking System
  value_t sinalp = -vecLab[7], cosalp = vecLab[8];
  value_t t = cosalp * vecLab[0] - sinalp * vecLab[1];
  vecLab[1] = sinalp * vecLab[0] + cosalp * vecLab[1];
  vecLab[0] = t;
  t = cosalp * vecLab[3] - sinalp * vecLab[4];
  vecLab[4] = sinalp * vecLab[3] + cosalp * vecLab[4];
  vecLab[3] = t;

  // Do the final correcting step to the target plane (linear approximation)
  value_t x = vecLab[0], y = vecLab[1], z = vecLab[2];
  if (gpu::CAMath::Abs(x - xk) > constants::math::Almost0) {
    if (gpu::CAMath::Abs(vecLab[3]) < constants::math::Almost0) {
      return false;
    }
    auto dxFin = xk - vecLab[0];
    x += dxFin;
    y += vecLab[4] / vecLab[3] * dxFin;
    z += vecLab[5] / vecLab[3] * dxFin;
  }

  // Calculate the track parameters
  t = 1.f / math_utils::detail::sqrt<value_t>(vecLab[3] * vecLab[3] + vecLab[4] * vecLab[4]);
  this->setX(xk);
  this->setY(y);
  this->setZ(z);
  this->setSnp(vecLab[4] * t);
  this->setTgl(vecLab[5] * t);
  this->setQ2Pt(q * t / vecLab[6]);

  return true;
}

//____________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::propagateTo(value_t xk, TrackParametrization<value_T>& linRef0, const dim3_t& b)
{
  //----------------------------------------------------------------
  // Extrapolate this track to the plane X=xk in the field b[].
  //
  // X [cm] is in the "tracking coordinate system" of this track.
  // b[]={Bx,By,Bz} [kG] is in the Global coordidate system.
  //----------------------------------------------------------------

  value_t dx = xk - this->getX();
  if (gpu::CAMath::Abs(dx) < constants::math::Almost0) {
    return true;
  }
  // Do not propagate tracks outside the ALICE detector
  if (gpu::CAMath::Abs(dx) > 1e5 || gpu::CAMath::Abs(this->getY()) > 1e5 || gpu::CAMath::Abs(this->getZ()) > 1e5) {
    LOG(warning) << "Anomalous track, target X:" << xk;
    //    print();
    return false;
  }
  if (gpu::CAMath::Abs(dx) < constants::math::Almost0) {
    this->setX(xk);
    linRef0.setX(xk);
    return true;
  }
  // preliminary calculations to find the step size
  value_t crv = (gpu::CAMath::Abs(b[2]) < constants::math::Almost0) ? 0.f : linRef0.getCurvature(b[2]);
  if (gpu::CAMath::Abs(crv) < constants::math::Almost0) {
    return propagateTo(xk, linRef0, b[2]); // straight reference, but the derivatives over q/pt depend on the field
  }
  value_t kb = b[2] * constants::math::B2C, x2r = crv * dx;
  // evaluate in double prec.
  value_t snpRef0 = linRef0.getSnp(), snpRef1 = snpRef0 + x2r;
  if ((gpu::CAMath::Abs(snpRef0) > constants::math::Almost1) || (gpu::CAMath::Abs(snpRef1) > constants::math::Almost1)) {
    return false;
  }
  value_t cspRef0 = math_utils::detail::sqrt<value_t>((1 - snpRef0) * (1 + snpRef0)), cspRef1 = math_utils::detail::sqrt<value_t>((1 - snpRef1) * (1 + snpRef1));
  if (gpu::CAMath::Abs(cspRef0) < constants::math::Almost0 || gpu::CAMath::Abs(cspRef1) < constants::math::Almost0) {
    return false;
  }
  value_t cspRef0Inv = value_t(1) / cspRef0, cspRef1Inv = value_t(1) / cspRef1, cc = cspRef0 + cspRef1, ccInv = value_t(1) / cc, dy2dx = (snpRef0 + snpRef1) * ccInv;
  value_t step = (gpu::CAMath::Abs(crv * dx) < 0.05f) ? dx * (cspRef1 + snpRef1 * dy2dx) : 2. * math_utils::detail::asin<value_t>(0.5 * dx * math_utils::detail::sqrt<value_t>(1.f + dy2dx * dy2dx) * crv) / crv; // arc
  step *= math_utils::detail::sqrt<value_t>(1.f + linRef0.getTgl() * linRef0.getTgl());

  //
  // get the track x,y,z,px/p,py/p,pz/p,p,sinAlpha,cosAlpha in the Global System
  std::array<value_t, 9> vecLab{0.f};
  if (!linRef0.getPosDirGlo(vecLab)) {
    return false;
  }
  //
  // Rotate to the system where Bx=By=0.
  value_t bxy2 = b[0] * b[0] + b[1] * b[1];
  value_t bt = math_utils::detail::sqrt<value_t>(bxy2);
  value_t cosphi = 1.f, sinphi = 0.f;
  if (bt > constants::math::Almost0) {
    cosphi = b[0] / bt;
    sinphi = b[1] / bt;
  }
  value_t bb = math_utils::detail::sqrt<value_t>(bxy2 + b[2] * b[2]);
  value_t costet = 1., sintet = 0.;
  if (bb > constants::math::Almost0) {
    costet = b[2] / bb;
    sintet = bt / bb;
  }
  std::array<value_t, 7> vect{costet * cosphi * vecLab[0] + costet * sinphi * vecLab[1] - sintet * vecLab[2],
                              -sinphi * vecLab[0] + cosphi * vecLab[1],
                              sintet * cosphi * vecLab[0] + sintet * sinphi * vecLab[1] + costet * vecLab[2],
                              costet * cosphi * vecLab[3] + costet * sinphi * vecLab[4] - sintet * vecLab[5],
                              -sinphi * vecLab[3] + cosphi * vecLab[4],
                              sintet * cosphi * vecLab[3] + sintet * sinphi * vecLab[4] + costet * vecLab[5],
                              vecLab[6]};

  // Do the helix step
  value_t q = linRef0.getCharge();
  g3helx3(q * bb, step, vect);

  // Rotate back to the Global System
  vecLab[0] = cosphi * costet * vect[0] - sinphi * vect[1] + cosphi * sintet * vect[2];
  vecLab[1] = sinphi * costet * vect[0] + cosphi * vect[1] + sinphi * sintet * vect[2];
  vecLab[2] = -sintet * vect[0] + costet * vect[2];

  vecLab[3] = cosphi * costet * vect[3] - sinphi * vect[4] + cosphi * sintet * vect[5];
  vecLab[4] = sinphi * costet * vect[3] + cosphi * vect[4] + sinphi * sintet * vect[5];
  vecLab[5] = -sintet * vect[3] + costet * vect[5];

  // Rotate back to the Tracking System
  value_t sinalp = -vecLab[7], cosalp = vecLab[8];
  value_t t = cosalp * vecLab[0] - sinalp * vecLab[1];
  vecLab[1] = sinalp * vecLab[0] + cosalp * vecLab[1];
  vecLab[0] = t;
  t = cosalp * vecLab[3] - sinalp * vecLab[4];
  vecLab[4] = sinalp * vecLab[3] + cosalp * vecLab[4];
  vecLab[3] = t;

  // Do the final correcting step to the target plane (linear approximation)
  value_t x = vecLab[0], y = vecLab[1], z = vecLab[2];
  if (gpu::CAMath::Abs(x - xk) > constants::math::Almost0) {
    if (gpu::CAMath::Abs(vecLab[3]) < constants::math::Almost0) {
      return false;
    }
    auto dxFin = xk - vecLab[0];
    x += dxFin;
    y += vecLab[4] / vecLab[3] * dxFin;
    z += vecLab[5] / vecLab[3] * dxFin;
  }

  // Calculate the track parameters
  auto linRef1 = linRef0;
  t = 1.f / math_utils::detail::sqrt<value_t>(vecLab[3] * vecLab[3] + vecLab[4] * vecLab[4]);
  linRef1.setX(xk);
  linRef1.setY(y);
  linRef1.setZ(z);
  linRef1.setSnp(snpRef1 = vecLab[4] * t); // reassign snpRef1
  linRef1.setTgl(vecLab[5] * t);
  linRef1.setQ2Pt(q * t / vecLab[6]);

  // recalculate parameters of the transported ref track needed for transport of this:
  cspRef1 = math_utils::detail::sqrt<value_t>((1 - snpRef1) * (1 + snpRef1));
  cspRef1Inv = value_t(1) / cspRef1;
  cc = cspRef0 + cspRef1;
  ccInv = value_t(1) / cc;
  dy2dx = (snpRef0 + snpRef1) * ccInv;
  double dxccInv = dx * ccInv, hh = dxccInv * cspRef1Inv * (1 + cspRef0 * cspRef1 + snpRef0 * snpRef1), jj = dx * (dy2dx - snpRef1 * cspRef1Inv);
  double f02 = hh * cspRef0Inv;
  double f04 = hh * dxccInv * kb;
  double f24 = dx * kb;
  double f12 = linRef0.getTgl() * (f02 * snpRef1 + jj);
  double f13 = dx * (cspRef1 + snpRef1 * dy2dx); // dS
  double f14 = linRef0.getTgl() * (f04 * snpRef1 + jj * f24);

  // difference between the current and reference state
  value_t diff[5];
  for (int i = 0; i < 5; i++) {
    diff[i] = this->getParam(i) - linRef0.getParam(i);
  }
  value_t snpUpd = snpRef1 + diff[kSnp] + f24 * diff[kQ2Pt];
  if (gpu::CAMath::Abs(snpUpd) > constants::math::Almost1) {
    return false;
  }
  this->setX(xk);
  this->setY(linRef1.getY() + diff[kY] + f02 * diff[kSnp] + f04 * diff[kQ2Pt]);
  this->setZ(linRef1.getZ() + diff[kZ] + f12 * diff[kSnp] + f13 * diff[kTgl] + f14 * diff[kQ2Pt]);
  this->setSnp(snpUpd);
  this->setTgl(linRef1.getTgl() + diff[kTgl]);
  this->setQ2Pt(linRef1.getQ2Pt() + diff[kQ2Pt]);

  linRef0 = linRef1; // update reference track

  // matrix transformed with Bz component only
  value_t &c00 = mC[kSigY2], &c10 = mC[kSigZY], &c11 = mC[kSigZ2], &c20 = mC[kSigSnpY], &c21 = mC[kSigSnpZ],
          &c22 = mC[kSigSnp2], &c30 = mC[kSigTglY], &c31 = mC[kSigTglZ], &c32 = mC[kSigTglSnp], &c33 = mC[kSigTgl2],
          &c40 = mC[kSigQ2PtY], &c41 = mC[kSigQ2PtZ], &c42 = mC[kSigQ2PtSnp], &c43 = mC[kSigQ2PtTgl],
          &c44 = mC[kSigQ2Pt2];

  // b = C*ft
  double b00 = f02 * c20 + f04 * c40, b01 = f12 * c20 + f14 * c40 + f13 * c30;
  double b02 = f24 * c40;
  double b10 = f02 * c21 + f04 * c41, b11 = f12 * c21 + f14 * c41 + f13 * c31;
  double b12 = f24 * c41;
  double b20 = f02 * c22 + f04 * c42, b21 = f12 * c22 + f14 * c42 + f13 * c32;
  double b22 = f24 * c42;
  double b40 = f02 * c42 + f04 * c44, b41 = f12 * c42 + f14 * c44 + f13 * c43;
  double b42 = f24 * c44;
  double b30 = f02 * c32 + f04 * c43, b31 = f12 * c32 + f14 * c43 + f13 * c33;
  double b32 = f24 * c43;

  // a = f*b = f*C*ft
  double a00 = f02 * b20 + f04 * b40, a01 = f02 * b21 + f04 * b41, a02 = f02 * b22 + f04 * b42;
  double a11 = f12 * b21 + f14 * b41 + f13 * b31, a12 = f12 * b22 + f14 * b42 + f13 * b32;
  double a22 = f24 * b42;

  // F*C*Ft = C + (b + bt + a)
  c00 += b00 + b00 + a00;
  c10 += b10 + b01 + a01;
  c20 += b20 + b02 + a02;
  c30 += b30;
  c40 += b40;
  c11 += b11 + b11 + a11;
  c21 += b21 + b12 + a12;
  c31 += b31;
  c41 += b41;
  c22 += b22 + b22 + a22;
  c32 += b32;
  c42 += b42;

  checkCovariance();

  return true;
}

//______________________________________________
template <typename value_T>
GPUd() void TrackParametrizationWithError<value_T>::checkCorrelations()
{
  // This function forces the abs of correlation coefficients to be <1.
  constexpr float MaxCorr = 0.99;
  for (int i = kNParams; i--;) {
    for (int j = i; j--;) {
      auto sig2 = mC[DiagMap[i]] * mC[DiagMap[j]];
      auto& cov = mC[CovarMap[i][j]];
      if (cov * cov >= MaxCorr * sig2) { // constrain correlation
        cov = math_utils::detail::sqrt<value_t>(sig2) * (cov > 0. ? MaxCorr : -MaxCorr);
      }
    }
  }
}

//______________________________________________
template <typename value_T>
GPUd() void TrackParametrizationWithError<value_T>::checkCovariance()
{
  // This function forces the diagonal elements of the covariance matrix to be positive and abs of correlation coefficients to be <1.
  // In case the diagonal element is bigger than the maximal allowed value, it is set to
  // the limit and the off-diagonal elements that correspond to it are set to zero.

  mC[kSigY2] = gpu::CAMath::Abs(mC[kSigY2]);
  if (mC[kSigY2] > kCY2max) {
    value_t scl = math_utils::detail::sqrt<value_t>(kCY2max / mC[kSigY2]);
    mC[kSigY2] = kCY2max;
    mC[kSigZY] *= scl;
    mC[kSigSnpY] *= scl;
    mC[kSigTglY] *= scl;
    mC[kSigQ2PtY] *= scl;
  }
  mC[kSigZ2] = gpu::CAMath::Abs(mC[kSigZ2]);
  if (mC[kSigZ2] > kCZ2max) {
    value_t scl = math_utils::detail::sqrt<value_t>(kCZ2max / mC[kSigZ2]);
    mC[kSigZ2] = kCZ2max;
    mC[kSigZY] *= scl;
    mC[kSigSnpZ] *= scl;
    mC[kSigTglZ] *= scl;
    mC[kSigQ2PtZ] *= scl;
  }
  mC[kSigSnp2] = gpu::CAMath::Abs(mC[kSigSnp2]);
  if (mC[kSigSnp2] > kCSnp2max) {
    value_t scl = math_utils::detail::sqrt<value_t>(kCSnp2max / mC[kSigSnp2]);
    mC[kSigSnp2] = kCSnp2max;
    mC[kSigSnpY] *= scl;
    mC[kSigSnpZ] *= scl;
    mC[kSigTglSnp] *= scl;
    mC[kSigQ2PtSnp] *= scl;
  }
  mC[kSigTgl2] = gpu::CAMath::Abs(mC[kSigTgl2]);
  if (mC[kSigTgl2] > kCTgl2max) {
    value_t scl = math_utils::detail::sqrt<value_t>(kCTgl2max / mC[kSigTgl2]);
    mC[kSigTgl2] = kCTgl2max;
    mC[kSigTglY] *= scl;
    mC[kSigTglZ] *= scl;
    mC[kSigTglSnp] *= scl;
    mC[kSigQ2PtTgl] *= scl;
  }
  mC[kSigQ2Pt2] = gpu::CAMath::Abs(mC[kSigQ2Pt2]);
  if (mC[kSigQ2Pt2] > kC1Pt2max) {
    value_t scl = math_utils::detail::sqrt<value_t>(kC1Pt2max / mC[kSigQ2Pt2]);
    mC[kSigQ2Pt2] = kC1Pt2max;
    mC[kSigQ2PtY] *= scl;
    mC[kSigQ2PtZ] *= scl;
    mC[kSigQ2PtSnp] *= scl;
    mC[kSigQ2PtTgl] *= scl;
  }
}

//______________________________________________
template <typename value_T>
GPUd() void TrackParametrizationWithError<value_T>::resetCovariance(value_t s2)
{
  // Reset the covarince matrix to "something big"
  double d0(kCY2max), d1(kCZ2max), d2(kCSnp2max), d3(kCTgl2max), d4(kC1Pt2max);
  if (s2 > constants::math::Almost0) {
    d0 = getSigmaY2() * s2;
    d1 = getSigmaZ2() * s2;
    d2 = getSigmaSnp2() * s2;
    d3 = getSigmaTgl2() * s2;
    d4 = getSigma1Pt2() * s2;
    if (d0 > kCY2max) {
      d0 = kCY2max;
    }
    if (d1 > kCZ2max) {
      d1 = kCZ2max;
    }
    if (d2 > kCSnp2max) {
      d2 = kCSnp2max;
    }
    if (d3 > kCTgl2max) {
      d3 = kCTgl2max;
    }
    if (d4 > kC1Pt2max) {
      d4 = kC1Pt2max;
    }
  }
  for (int i = 0; i < kCovMatSize; i++) {
    mC[i] = 0;
  }
  mC[kSigY2] = d0;
  mC[kSigZ2] = d1;
  mC[kSigSnp2] = d2;
  mC[kSigTgl2] = d3;
  mC[kSigQ2Pt2] = d4;
}

//______________________________________________
template <typename value_T>
GPUd() auto TrackParametrizationWithError<value_T>::getPredictedChi2(const value_t* p, const value_t* cov) const -> value_t
{
  // Estimate the chi2 of the space point "p" with the cov. matrix "cov"
  auto sdd = static_cast<double>(getSigmaY2()) + static_cast<double>(cov[0]);
  auto sdz = static_cast<double>(getSigmaZY()) + static_cast<double>(cov[1]);
  auto szz = static_cast<double>(getSigmaZ2()) + static_cast<double>(cov[2]);
  auto det = sdd * szz - sdz * sdz;

  if (gpu::CAMath::Abs(det) < constants::math::Almost0) {
    return constants::math::VeryBig;
  }

  value_t d = this->getY() - p[0];
  value_t z = this->getZ() - p[1];
  auto chi2 = (d * (szz * d - sdz * z) + z * (sdd * z - d * sdz)) / det;
  if (chi2 < 0.) {
#ifndef GPUCA_ALIGPUCODE
    LOGP(warning, "Negative chi2={}, Cluster: {} {} {} Dy:{} Dz:{} | sdd:{} sdz:{} szz:{} det:{}", chi2, cov[0], cov[1], cov[2], d, z, sdd, sdz, szz, det);
    LOGP(warning, "Track: {}", asString());
#endif
  }
  return chi2;
}

//______________________________________________
template <typename value_T>
GPUd() auto TrackParametrizationWithError<value_T>::getPredictedChi2Quiet(const value_t* p, const value_t* cov) const -> value_t
{
  // Estimate the chi2 of the space point "p" with the cov. matrix "cov"
  auto sdd = static_cast<double>(getSigmaY2()) + static_cast<double>(cov[0]);
  auto sdz = static_cast<double>(getSigmaZY()) + static_cast<double>(cov[1]);
  auto szz = static_cast<double>(getSigmaZ2()) + static_cast<double>(cov[2]);
  auto det = sdd * szz - sdz * sdz;

  if (gpu::CAMath::Abs(det) < constants::math::Almost0) {
    return constants::math::VeryBig;
  }

  value_t d = this->getY() - p[0];
  value_t z = this->getZ() - p[1];

  return (d * (szz * d - sdz * z) + z * (sdd * z - d * sdz)) / det;
}

//______________________________________________
template <typename value_T>
GPUd() auto TrackParametrizationWithError<value_T>::getPredictedChi2(const TrackParametrizationWithError<value_T>& rhs) const -> value_t
{
  MatrixDSym5 cov; // perform matrix operations in double!
  return getPredictedChi2(rhs, cov);
}

//______________________________________________
template <typename value_T>
GPUd() auto TrackParametrizationWithError<value_T>::getPredictedChi2Fast(const TrackParametrizationWithError<value_T>& rhs) const -> value_t
{
  // get chi2 wrt other track, which must be defined at the same parameters X,alpha.
  // Cheap variant for the cases where only the chi2 is needed and the inverted combined
  // covariance is discarded: chi2 = d^T C^-1 d does not need the inverse, the LDL^T
  // factorization of C = C_this + C_rhs plus one forward substitution suffice, at a
  // fraction of the cost of the pivoted Bunch-Kaufman inversion used by getPredictedChi2().
  // C is a sum of two covariance matrices, hence positive definite in any sane case. If the
  // factorization does run into a non-positive pivot the combined covariance is numerically
  // broken and no meaningful chi2 can be formed from it, so a rejecting value is returned:
  // callers of this overload use the chi2 as a quality cut. Use getPredictedChi2() instead if
  // the pivoted Bunch-Kaufman treatment of an indefinite matrix is really wanted.

  if (gpu::CAMath::Abs(this->getAlpha() - rhs.getAlpha()) > o2::constants::math::Epsilon) {
    LOG(error) << "The reference Alpha of the tracks differ: " << this->getAlpha() << " : " << rhs.getAlpha();
    return 2.f * HugeF;
  }
  if (gpu::CAMath::Abs(this->getX() - rhs.getX()) > o2::constants::math::Epsilon) {
    LOG(error) << "The reference X of the tracks differ: " << this->getX() << " : " << rhs.getX();
    return 2.f * HugeF;
  }
  MatrixDSym5 cov; // perform matrix operations in double!
  buildCombinedCovMatrix(rhs, cov);

  // Factorize cov = L * D * L^T with L unit lower triangular. The strictly lower triangle of
  // lmat holds L, its strictly upper triangle holds the transpose of L * D, so that the inner
  // products below need no extra multiplication by D. dInv holds the inverted diagonal of D.
  double lmat[kNParams][kNParams], dInv[kNParams];
  for (int j = 0; j < kNParams; j++) {
    double djj = cov(j, j);
    for (int k = 0; k < j; k++) {
      djj -= lmat[j][k] * lmat[k][j];
    }
    if (!(djj > 0.)) { // not positive definite (or NaN): the combined covariance is broken
      return 2.f * HugeF;
    }
    dInv[j] = 1. / djj;
    for (int i = j + 1; i < kNParams; i++) {
      double s = cov(i, j);
      for (int k = 0; k < j; k++) {
        s -= lmat[i][k] * lmat[k][j];
      }
      lmat[i][j] = s * dInv[j];
      lmat[j][i] = s;
    }
  }

  // chi2 = d^T C^-1 d = sum_i y_i^2 / D_i with y from the forward substitution L y = d
  double chi2 = 0., y[kNParams];
  for (int i = 0; i < kNParams; i++) {
    double s = double(this->getParam(i)) - double(rhs.getParam(i));
    for (int k = 0; k < i; k++) {
      s -= lmat[i][k] * y[k];
    }
    y[i] = s;
    chi2 += s * s * dInv[i];
  }
  return chi2;
}

//______________________________________________
template <typename value_T>
GPUd() void TrackParametrizationWithError<value_T>::buildCombinedCovMatrix(const TrackParametrizationWithError<value_T>& rhs, MatrixDSym5& cov) const
{
  // fill combined cov.matrix (NOT inverted)
  cov(kY, kY) = static_cast<double>(getSigmaY2()) + static_cast<double>(rhs.getSigmaY2());
  cov(kZ, kY) = static_cast<double>(getSigmaZY()) + static_cast<double>(rhs.getSigmaZY());
  cov(kZ, kZ) = static_cast<double>(getSigmaZ2()) + static_cast<double>(rhs.getSigmaZ2());
  cov(kSnp, kY) = static_cast<double>(getSigmaSnpY()) + static_cast<double>(rhs.getSigmaSnpY());
  cov(kSnp, kZ) = static_cast<double>(getSigmaSnpZ()) + static_cast<double>(rhs.getSigmaSnpZ());
  cov(kSnp, kSnp) = static_cast<double>(getSigmaSnp2()) + static_cast<double>(rhs.getSigmaSnp2());
  cov(kTgl, kY) = static_cast<double>(getSigmaTglY()) + static_cast<double>(rhs.getSigmaTglY());
  cov(kTgl, kZ) = static_cast<double>(getSigmaTglZ()) + static_cast<double>(rhs.getSigmaTglZ());
  cov(kTgl, kSnp) = static_cast<double>(getSigmaTglSnp()) + static_cast<double>(rhs.getSigmaTglSnp());
  cov(kTgl, kTgl) = static_cast<double>(getSigmaTgl2()) + static_cast<double>(rhs.getSigmaTgl2());
  cov(kQ2Pt, kY) = static_cast<double>(getSigma1PtY()) + static_cast<double>(rhs.getSigma1PtY());
  cov(kQ2Pt, kZ) = static_cast<double>(getSigma1PtZ()) + static_cast<double>(rhs.getSigma1PtZ());
  cov(kQ2Pt, kSnp) = static_cast<double>(getSigma1PtSnp()) + static_cast<double>(rhs.getSigma1PtSnp());
  cov(kQ2Pt, kTgl) = static_cast<double>(getSigma1PtTgl()) + static_cast<double>(rhs.getSigma1PtTgl());
  cov(kQ2Pt, kQ2Pt) = static_cast<double>(getSigma1Pt2()) + static_cast<double>(rhs.getSigma1Pt2());
}

//______________________________________________
template <typename value_T>
GPUd() auto TrackParametrizationWithError<value_T>::getPredictedChi2(const TrackParametrizationWithError<value_T>& rhs, MatrixDSym5& covToSet) const -> value_t
{
  // get chi2 wrt other track, which must be defined at the same parameters X,alpha
  // Supplied non-initialized covToSet matrix is filled by inverse combined matrix for further use

  if (gpu::CAMath::Abs(this->getAlpha() - rhs.getAlpha()) > o2::constants::math::Epsilon) {
    LOG(error) << "The reference Alpha of the tracks differ: " << this->getAlpha() << " : " << rhs.getAlpha();
    return 2.f * HugeF;
  }
  if (gpu::CAMath::Abs(this->getX() - rhs.getX()) > o2::constants::math::Epsilon) {
    LOG(error) << "The reference X of the tracks differ: " << this->getX() << " : " << rhs.getX();
    return 2.f * HugeF;
  }
  buildCombinedCovMatrix(rhs, covToSet);
  if (!covToSet.Invert()) {
    LOG(warning) << "Cov.matrix inversion failed: " << covToSet;
    return 2.f * HugeF;
  }
  double chi2diag = 0., chi2ndiag = 0., diff[kNParams];
  for (int i = kNParams; i--;) {
    diff[i] = this->getParam(i) - rhs.getParam(i);
    chi2diag += diff[i] * diff[i] * covToSet(i, i);
  }
  for (int i = kNParams; i--;) {
    for (int j = i; j--;) {
      chi2ndiag += diff[i] * diff[j] * covToSet(i, j);
    }
  }
  return chi2diag + 2. * chi2ndiag;
}

//______________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::update(const TrackParametrizationWithError<value_T>& rhs, const MatrixDSym5& covInv)
{
  // update track with other track, the inverted combined cov matrix should be supplied

  // consider skipping this check, since it is usually already done upstream
  if (gpu::CAMath::Abs(this->getAlpha() - rhs.getAlpha()) > o2::constants::math::Epsilon) {
    LOG(error) << "The reference Alpha of the tracks differ: " << this->getAlpha() << " : " << rhs.getAlpha();
    return false;
  }
  if (gpu::CAMath::Abs(this->getX() - rhs.getX()) > o2::constants::math::Epsilon) {
    LOG(error) << "The reference X of the tracks differ: " << this->getX() << " : " << rhs.getX();
    return false;
  }

  // gain matrix K = Cov0*H*(Cov0+Cov0)^-1 (for measurement matrix H=I)
  MatrixDSym5 matC0;
  matC0(kY, kY) = getSigmaY2();
  matC0(kZ, kY) = getSigmaZY();
  matC0(kZ, kZ) = getSigmaZ2();
  matC0(kSnp, kY) = getSigmaSnpY();
  matC0(kSnp, kZ) = getSigmaSnpZ();
  matC0(kSnp, kSnp) = getSigmaSnp2();
  matC0(kTgl, kY) = getSigmaTglY();
  matC0(kTgl, kZ) = getSigmaTglZ();
  matC0(kTgl, kSnp) = getSigmaTglSnp();
  matC0(kTgl, kTgl) = getSigmaTgl2();
  matC0(kQ2Pt, kY) = getSigma1PtY();
  matC0(kQ2Pt, kZ) = getSigma1PtZ();
  matC0(kQ2Pt, kSnp) = getSigma1PtSnp();
  matC0(kQ2Pt, kTgl) = getSigma1PtTgl();
  matC0(kQ2Pt, kQ2Pt) = getSigma1Pt2();
  MatrixD5 matK = matC0 * covInv;

  // updated state vector: x = K*(x1-x0)
  // RS: why SMatix, SVector does not provide multiplication operators ???
  double diff[kNParams];
  for (int i = kNParams; i--;) {
    diff[i] = rhs.getParam(i) - this->getParam(i);
  }
  for (int i = kNParams; i--;) {
    for (int j = kNParams; j--;) {
      this->updateParam(matK(i, j) * diff[j], i);
    }
  }

  // updated covariance: Cov0 = Cov0 - K*Cov0
  matK *= o2::math_utils::SMatrix<double, kNParams, kNParams, o2::math_utils::MatRepStd<double, kNParams>>(matC0);
  mC[kSigY2] -= matK(kY, kY);
  mC[kSigZY] -= matK(kZ, kY);
  mC[kSigZ2] -= matK(kZ, kZ);
  mC[kSigSnpY] -= matK(kSnp, kY);
  mC[kSigSnpZ] -= matK(kSnp, kZ);
  mC[kSigSnp2] -= matK(kSnp, kSnp);
  mC[kSigTglY] -= matK(kTgl, kY);
  mC[kSigTglZ] -= matK(kTgl, kZ);
  mC[kSigTglSnp] -= matK(kTgl, kSnp);
  mC[kSigTgl2] -= matK(kTgl, kTgl);
  mC[kSigQ2PtY] -= matK(kQ2Pt, kY);
  mC[kSigQ2PtZ] -= matK(kQ2Pt, kZ);
  mC[kSigQ2PtSnp] -= matK(kQ2Pt, kSnp);
  mC[kSigQ2PtTgl] -= matK(kQ2Pt, kTgl);
  mC[kSigQ2Pt2] -= matK(kQ2Pt, kQ2Pt);

  return true;
}

//______________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::update(const TrackParametrizationWithError<value_T>& rhs)
{
  // update track with other track
  MatrixDSym5 covI; // perform matrix operations in double!
  buildCombinedCovMatrix(rhs, covI);
  if (!covI.Invert()) {
    LOG(warning) << "Cov.matrix inversion failed: " << covI;
    return false;
  }
  return update(rhs, covI);
}

//______________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::update(const value_t* p, const value_t* cov)
{
  // Update the track parameters with the space point "p" having
  // the covariance matrix "cov"

  value_t &cm00 = mC[kSigY2], &cm10 = mC[kSigZY], &cm11 = mC[kSigZ2], &cm20 = mC[kSigSnpY], &cm21 = mC[kSigSnpZ],
          &cm22 = mC[kSigSnp2], &cm30 = mC[kSigTglY], &cm31 = mC[kSigTglZ], &cm32 = mC[kSigTglSnp], &cm33 = mC[kSigTgl2],
          &cm40 = mC[kSigQ2PtY], &cm41 = mC[kSigQ2PtZ], &cm42 = mC[kSigQ2PtSnp], &cm43 = mC[kSigQ2PtTgl],
          &cm44 = mC[kSigQ2Pt2];

  // use double precision?
  double r00 = static_cast<double>(cov[0]) + static_cast<double>(cm00);
  double r01 = static_cast<double>(cov[1]) + static_cast<double>(cm10);
  double r11 = static_cast<double>(cov[2]) + static_cast<double>(cm11);
  double det = r00 * r11 - r01 * r01;

  if (gpu::CAMath::Abs(det) < constants::math::Almost0) {
    return false;
  }
  double detI = 1. / det;
  double tmp = r00;
  r00 = r11 * detI;
  r11 = tmp * detI;
  r01 = -r01 * detI;

  double k00 = cm00 * r00 + cm10 * r01, k01 = cm00 * r01 + cm10 * r11;
  double k10 = cm10 * r00 + cm11 * r01, k11 = cm10 * r01 + cm11 * r11;
  double k20 = cm20 * r00 + cm21 * r01, k21 = cm20 * r01 + cm21 * r11;
  double k30 = cm30 * r00 + cm31 * r01, k31 = cm30 * r01 + cm31 * r11;
  double k40 = cm40 * r00 + cm41 * r01, k41 = cm40 * r01 + cm41 * r11;

  value_t dy = p[kY] - this->getY(), dz = p[kZ] - this->getZ();
  value_t dsnp = k20 * dy + k21 * dz;
  if (gpu::CAMath::Abs(this->getSnp() + dsnp) > constants::math::Almost1) {
    return false;
  }

  const params_t dP{value_t(k00 * dy + k01 * dz), value_t(k10 * dy + k11 * dz), dsnp, value_t(k30 * dy + k31 * dz),
                    value_t(k40 * dy + k41 * dz)};
  this->updateParams(dP);

  double c01 = cm10, c02 = cm20, c03 = cm30, c04 = cm40;
  double c12 = cm21, c13 = cm31, c14 = cm41;

  cm00 -= k00 * cm00 + k01 * cm10;
  cm10 -= k00 * c01 + k01 * cm11;
  cm20 -= k00 * c02 + k01 * c12;
  cm30 -= k00 * c03 + k01 * c13;
  cm40 -= k00 * c04 + k01 * c14;

  cm11 -= k10 * c01 + k11 * cm11;
  cm21 -= k10 * c02 + k11 * c12;
  cm31 -= k10 * c03 + k11 * c13;
  cm41 -= k10 * c04 + k11 * c14;

  cm22 -= k20 * c02 + k21 * c12;
  cm32 -= k20 * c03 + k21 * c13;
  cm42 -= k20 * c04 + k21 * c14;

  cm33 -= k30 * c03 + k31 * c13;
  cm43 -= k30 * c04 + k31 * c14;

  cm44 -= k40 * c04 + k41 * c14;

  checkCovariance();

  return true;
}

//______________________________________________
template <typename value_T>
GPUd() value_T TrackParametrizationWithError<value_T>::update(const o2::dataformats::VertexBase& vtx, value_T maxChi2)
{
  // Update track with vertex if the track-vertex chi2 does not exceed maxChi2. Track must be already propagated to the DCA to vertex
  // return update chi2 or -chi2 if chi2 if chi2 exceeds maxChi2
  auto vtLoc = this->getVertexInTrackFrame(vtx);
  value_T chi2 = getPredictedChi2(vtLoc.yz, vtLoc.yzerr);
  return chi2 < maxChi2 && update(vtLoc.yz, vtLoc.yzerr) ? chi2 : -chi2;
}

//______________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::correctForMaterial(value_t x2x0, value_t xrho, bool anglecorr)
{
  //------------------------------------------------------------------
  // This function corrects the track parameters for the crossed material.
  // "x2x0"   - X/X0, the thickness in units of the radiation length.
  // "xrho" - is the product length*density (g/cm^2).
  //     It should be passed as negative when propagating tracks
  //     from the intreaction point to the outside of the central barrel.
  // "dedx" - mean enery loss (GeV/(g/cm^2), if <=kCalcdEdxAuto : calculate on the fly
  // "anglecorr" - switch for the angular correction
  //------------------------------------------------------------------
  constexpr value_t kMSConst2 = 0.0136f * 0.0136f;
  constexpr value_t kMinP = 0.01f; // kill below this momentum

  if (x2x0 == 0.f && xrho == 0.f) {
    checkCovariance();
    return true;
  }

  value_t csp2 = 0.f, cst2I = 0.f;
  if (anglecorr || x2x0 != 0.f) {
    csp2 = (1.f - this->getSnp()) * (1.f + this->getSnp()); // cos(phi)^2
    cst2I = 1.f + this->getTgl() * this->getTgl();          // 1/cos(lambda)^2
  }
  if (anglecorr) {
    value_t angle = math_utils::detail::sqrt<value_t>(cst2I / csp2);
    x2x0 *= angle;
    xrho *= angle;
  }
  auto m = this->getPID().getMass();
  int charge2 = this->getAbsCharge() * this->getAbsCharge();
  const bool applyELoss = m > 0 && xrho != 0.f;
  value_t p02 = 0.f, e2 = 0.f, pscale = 1.f, elossVariance = 0.f;
  if (applyELoss) {
    value_t p = this->getP(), p0 = p;
    p02 = p * p;
    e2 = p02 + this->getPID().getMass2();
    value_t massInv = 1.f / m, bg = p * massInv;
    value_t e = math_utils::detail::sqrt<value_t>(e2), e0 = e;
    value_t ekin = e - m, dedx = this->getdEdxBBOpt(bg);
#ifdef _BB_NONCONST_CORR_
    value_t dedxDer = 0.f, dedx1 = dedx;
#endif
    if (charge2 != 1) {
      dedx *= charge2;
    }
    value_t dE = dedx * xrho;
    int na = this->nELossSteps(dE, ekin);
    if (na > 1) {
      dE /= na;
      xrho /= na;
#ifdef _BB_NONCONST_CORR_
      dedxDer = this->getBetheBlochSolidDerivativeApprox(dedx1, bg); // require correction for non-constantness of dedx vs betagamma
      if (charge2 != 1) {
        dedxDer *= charge2;
      }
#endif
    }
    while (na--) {
#ifdef _BB_NONCONST_CORR_
      if (dedxDer != 0.f) { // correction for non-constantness of dedx vs beta*gamma (in linear approximation): for a single step dE -> dE * [(exp(dedxDer) - 1)/dedxDer]
        if (xrho < 0) {
          dedxDer = -dedxDer; // E.loss ( -> positive derivative)
        }
        auto corrC = (math_utils::detail::exp<value_t>(dedxDer) - 1.f) / dedxDer;
        dE *= corrC;
      }
#endif
      e += dE;
      const value_t p2 = e * e - this->getPID().getMass2();
      if (!(e > m && p2 >= kMinP * kMinP)) {
        return false;
      }
      p = math_utils::detail::sqrt<value_t>(p2);
      if (na) {
        bg = p * massInv;
        dedx = this->getdEdxBBOpt(bg);
#ifdef _BB_NONCONST_CORR_
        dedxDer = this->getBetheBlochSolidDerivativeApprox(dedx, bg);
#endif
        if (charge2 != 1) {
          dedx *= charge2;
#ifdef _BB_NONCONST_CORR_
          dedxDer *= charge2;
#endif
        }
        dE = dedx * xrho;
      }
    }

    // Compute the variance directly: the square root of |dE| would be squared again.
    constexpr value_t knst = 0.0007f; // To be tuned.
    const value_t factor = knst * e0 / p02 * this->getCharge2Pt();
    elossVariance = gpu::CAMath::Abs(e - e0) * factor * factor;
    pscale = p0 / p;
  } else if (x2x0 != 0.f) {
    // Scattering needs squared momentum and energy, but no energy-loss square roots.
    p02 = this->getP2();
    e2 = p02 + this->getPID().getMass2();
  } // end of e.loss correction

  // Calculating the multiple scattering corrections******************
  value_t& fC22 = mC[kSigSnp2];
  value_t& fC33 = mC[kSigTgl2];
  value_t& fC43 = mC[kSigQ2PtTgl];
  value_t& fC44 = mC[kSigQ2Pt2];
  //
  value_t cC22(0.f), cC33(0.f), cC43(0.f), cC44(0.f);
  if (x2x0 != 0.f) {
    value_t beta2 = p02 / e2, theta2 = kMSConst2 / (beta2 * p02) * gpu::CAMath::Abs(x2x0);
    value_t fp34 = this->getTgl();
    if (charge2 != 1) {
      theta2 *= charge2;
      fp34 *= this->getCharge2Pt();
    }
    if (theta2 > constants::math::PI * constants::math::PI) {
      return false;
    }
    value_t t2c2I = theta2 * cst2I;
    cC22 = t2c2I * csp2;
    cC33 = t2c2I * cst2I;
    cC43 = t2c2I * fp34;
    cC44 = theta2 * fp34 * fp34;
    // optimize this
    //    cC22 = theta2*((1.-getSnp())*(1.+getSnp()))*(1. + this->getTgl()*getTgl());
    //    cC33 = theta2*(1. + this->getTgl()*getTgl())*(1. + this->getTgl()*getTgl());
    //    cC43 = theta2*getTgl()*this->getQ2Pt()*(1. + this->getTgl()*getTgl());
    //    cC44 = theta2*getTgl()*this->getQ2Pt()*getTgl()*this->getQ2Pt();
  }

  // Energy-loss fluctuation contribution to the momentum variance (M. Ivanov).
  cC44 += elossVariance;

  // Applying the corrections*****************************
  fC22 += cC22;
  fC33 += cC33;
  fC43 += cC43;
  fC44 += cC44;
  if (applyELoss) {
    this->setQ2Pt(this->getQ2Pt() * pscale);
  }

  checkCovariance();

  return true;
}

//______________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::correctForMaterial(TrackParametrization<value_T>& linRef, value_t x2x0, value_t xrho, bool anglecorr)
{
  //------------------------------------------------------------------
  // This function corrects the reference and current track parameters for the crossed material
  // "x2x0"   - X/X0, the thickness in units of the radiation length.
  // "xrho" - is the product length*density (g/cm^2).
  //     It should be passed as negative when propagating tracks
  //     from the intreaction point to the outside of the central barrel.
  // "dedx" - mean enery loss (GeV/(g/cm^2), if <=kCalcdEdxAuto : calculate on the fly
  // "anglecorr" - switch for the angular correction
  //------------------------------------------------------------------
  constexpr value_t kMSConst2 = 0.0136f * 0.0136f;
  constexpr value_t kMinP = 0.01f; // kill below this momentum

  if (x2x0 == 0.f && xrho == 0.f) {
    checkCovariance();
    return true;
  }

  value_t csp2 = 0.f, cst2I = 0.f;
  if (anglecorr || x2x0 != 0.f) {
    csp2 = (1.f - linRef.getSnp()) * (1.f + linRef.getSnp()); // cos(phi)^2
    cst2I = 1.f + linRef.getTgl() * linRef.getTgl();          // 1/cos(lambda)^2
  }
  if (anglecorr) {
    value_t angle = math_utils::detail::sqrt<value_t>(cst2I / csp2);
    x2x0 *= angle;
    xrho *= angle;
  }
  auto m = linRef.getPID().getMass();
  int charge2 = linRef.getAbsCharge() * linRef.getAbsCharge();
  const bool applyELoss = m > 0 && xrho != 0.f;
  value_t p02 = 0.f, e2 = 0.f, pscale = 1.f, elossVariance = 0.f;
  if (applyELoss) {
    value_t p = linRef.getP(), p0 = p;
    p02 = p * p;
    e2 = p02 + linRef.getPID().getMass2();
    value_t massInv = 1.f / m, bg = p * massInv;
    value_t e = math_utils::detail::sqrt<value_t>(e2), e0 = e;
    value_t ekin = e - m, dedx = this->getdEdxBBOpt(bg);
#ifdef _BB_NONCONST_CORR_
    value_t dedxDer = 0.f, dedx1 = dedx;
#endif
    if (charge2 != 1) {
      dedx *= charge2;
    }
    value_t dE = dedx * xrho;
    int na = this->nELossSteps(dE, ekin);
    if (na > 1) {
      dE /= na;
      xrho /= na;
#ifdef _BB_NONCONST_CORR_
      dedxDer = this->getBetheBlochSolidDerivativeApprox(dedx1, bg); // require correction for non-constantness of dedx vs betagamma
      if (charge2 != 1) {
        dedxDer *= charge2;
      }
#endif
    }
    while (na--) {
#ifdef _BB_NONCONST_CORR_
      if (dedxDer != 0.f) { // correction for non-constantness of dedx vs beta*gamma (in linear approximation): for a single step dE -> dE * [(exp(dedxDer) - 1)/dedxDer]
        if (xrho < 0) {
          dedxDer = -dedxDer; // E.loss ( -> positive derivative)
        }
        auto corrC = (math_utils::detail::exp<value_t>(dedxDer) - 1.f) / dedxDer;
        dE *= corrC;
      }
#endif
      e += dE;
      const value_t p2 = e * e - linRef.getPID().getMass2();
      if (!(e > m && p2 >= kMinP * kMinP)) {
        return false;
      }
      p = math_utils::detail::sqrt<value_t>(p2);
      if (na) {
        bg = p * massInv;
        dedx = this->getdEdxBBOpt(bg);
#ifdef _BB_NONCONST_CORR_
        dedxDer = this->getBetheBlochSolidDerivativeApprox(dedx, bg);
#endif
        if (charge2 != 1) {
          dedx *= charge2;
#ifdef _BB_NONCONST_CORR_
          dedxDer *= charge2;
#endif
        }
        dE = dedx * xrho;
      }
    }

    // Compute the variance directly: the square root of |dE| would be squared again.
    constexpr value_t knst = 0.0007f; // To be tuned.
    const value_t factor = knst * e0 / p02 * linRef.getCharge2Pt();
    elossVariance = gpu::CAMath::Abs(e - e0) * factor * factor;
    pscale = p0 / p;
  } else if (x2x0 != 0.f) {
    // Scattering needs squared momentum and energy, but no energy-loss square roots.
    p02 = linRef.getP2();
    e2 = p02 + linRef.getPID().getMass2();
  } // end of e.loss correction

  // Calculating the multiple scattering corrections******************
  value_t& fC22 = mC[kSigSnp2];
  value_t& fC33 = mC[kSigTgl2];
  value_t& fC43 = mC[kSigQ2PtTgl];
  value_t& fC44 = mC[kSigQ2Pt2];
  //
  value_t cC22(0.f), cC33(0.f), cC43(0.f), cC44(0.f);
  if (x2x0 != 0.f) {
    value_t beta2 = p02 / e2, theta2 = kMSConst2 / (beta2 * p02) * gpu::CAMath::Abs(x2x0);
    value_t fp34 = linRef.getTgl();
    if (charge2 != 1) {
      theta2 *= charge2;
      fp34 *= linRef.getCharge2Pt();
    }
    if (theta2 > constants::math::PI * constants::math::PI) {
      return false;
    }
    value_t t2c2I = theta2 * cst2I;
    cC22 = t2c2I * csp2;
    cC33 = t2c2I * cst2I;
    cC43 = t2c2I * fp34;
    cC44 = theta2 * fp34 * fp34;
    // optimize this
    //    cC22 = theta2*((1.-getSnp())*(1.+getSnp()))*(1. + this->getTgl()*getTgl());
    //    cC33 = theta2*(1. + this->getTgl()*getTgl())*(1. + this->getTgl()*getTgl());
    //    cC43 = theta2*getTgl()*this->getQ2Pt()*(1. + this->getTgl()*getTgl());
    //    cC44 = theta2*getTgl()*this->getQ2Pt()*getTgl()*this->getQ2Pt();
  }

  // Energy-loss fluctuation contribution to the momentum variance (M. Ivanov).
  cC44 += elossVariance;

  // Applying the corrections*****************************
  fC22 += cC22;
  fC33 += cC33;
  fC43 += cC43;
  fC44 += cC44;
  if (applyELoss) {
    linRef.setQ2Pt(linRef.getQ2Pt() * pscale);
    this->setQ2Pt(this->getQ2Pt() * pscale);
  }

  checkCovariance();

  return true;
}

//______________________________________________________________
template <typename value_T>
GPUd() bool TrackParametrizationWithError<value_T>::getCovXYZPxPyPzGlo(std::array<value_t, kLabCovMatSize>& cv) const
{
  //---------------------------------------------------------------------
  // This function returns the global covariance matrix of the track params
  //
  // Cov(x,x) ... :   cv[0]
  // Cov(y,x) ... :   cv[1]  cv[2]
  // Cov(z,x) ... :   cv[3]  cv[4]  cv[5]
  // Cov(px,x)... :   cv[6]  cv[7]  cv[8]  cv[9]
  // Cov(py,x)... :   cv[10] cv[11] cv[12] cv[13] cv[14]
  // Cov(pz,x)... :   cv[15] cv[16] cv[17] cv[18] cv[19] cv[20]
  //
  // Results for (nearly) straight tracks are meaningless !
  //---------------------------------------------------------------------
  if (gpu::CAMath::Abs(this->getQ2Pt()) <= constants::math::Almost0 || gpu::CAMath::Abs(this->getSnp()) > constants::math::Almost1) {
    for (int i = 0; i < 21; i++) {
      cv[i] = 0.;
    }
    return false;
  }

  const value_t pt = this->getPt();
  const value_t q2pt = this->getQ2Pt();
  value_t sn = 0.f, cs = 0.f;
  o2::math_utils::detail::sincos(this->getAlpha(), sn, cs);
  const value_t snp = this->getSnp();
  const value_t csp = math_utils::detail::sqrt<value_t>((1.f - snp) * (1.f + snp));
  const value_t pXLoc = pt * csp;
  const value_t pYLoc = pt * snp;
  const value_t pZ = pt * this->getTgl();
  const value_t pX = cs * pXLoc - sn * pYLoc;
  const value_t pY = sn * pXLoc + cs * pYLoc;

  value_t cTr[5][5] = {};
  for (int i = 0; i < kNParams; ++i) {
    for (int j = 0; j <= i; ++j) {
      cTr[i][j] = cTr[j][i] = mC[CovarMap[i][j]];
    }
  }

  double jac[6][5] = {};
  jac[0][kY] = -sn;
  jac[1][kY] = cs;
  jac[2][kZ] = 1.f;

  const value_t dPxDSnp = -pt * (cs * snp / csp + sn);
  const value_t dPyDSnp = pt * (cs - sn * snp / csp);
  jac[3][kSnp] = dPxDSnp;
  jac[4][kSnp] = dPyDSnp;
  jac[5][kTgl] = pt;

  jac[3][kQ2Pt] = -pX / q2pt;
  jac[4][kQ2Pt] = -pY / q2pt;
  jac[5][kQ2Pt] = -pZ / q2pt;

  int idx = 0;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j <= i; ++j) {
      double cij = 0.f;
      for (int k = 0; k < kNParams; ++k) {
        for (int l = 0; l < kNParams; ++l) {
          cij += jac[i][k] * cTr[k][l] * jac[j][l];
        }
      }
      cv[idx++] = cij;
    }
  }

  return true;
}

#ifndef GPUCA_ALIGPUCODE
//______________________________________________________________
template <typename value_T>
std::string TrackParametrizationWithError<value_T>::asString() const
{
  return TrackParametrization<value_t>::asString() +
         fmt::format(" Cov: [{:+.3e}] [{:+.3e} {:+.3e}] [{:+.3e} {:+.3e} {:+.3e}] [{:+.3e} {:+.3e} {:+.3e} {:+.3e}] [{:+.3e} {:+.3e} {:+.3e} {:+.3e} {:+.3e}]",
                     mC[kSigY2], mC[kSigZY], mC[kSigZ2], mC[kSigSnpY], mC[kSigSnpZ], mC[kSigSnp2], mC[kSigTglY],
                     mC[kSigTglZ], mC[kSigTglSnp], mC[kSigTgl2], mC[kSigQ2PtY], mC[kSigQ2PtZ], mC[kSigQ2PtSnp], mC[kSigQ2PtTgl],
                     mC[kSigQ2Pt2]);
}

template <typename value_T>
std::string TrackParametrizationWithError<value_T>::asStringHexadecimal()
{
  return TrackParametrization<value_t>::asStringHexadecimal() +
         fmt::format(" Cov: [{:x}] [{:x} {:x}] [{:x} {:x} {:x}] [{:x} {:x} {:x} {:x}] [{:x} {:x} {:x} {:x} {:x}]",
                     reinterpret_cast<const unsigned int&>(mC[kSigY2]), reinterpret_cast<const unsigned int&>(mC[kSigZY]), reinterpret_cast<const unsigned int&>(mC[kSigZ2]),
                     reinterpret_cast<const unsigned int&>(mC[kSigSnpY]), reinterpret_cast<const unsigned int&>(mC[kSigSnpZ]), reinterpret_cast<const unsigned int&>(mC[kSigSnp2]),
                     reinterpret_cast<const unsigned int&>(mC[kSigTglY]), reinterpret_cast<const unsigned int&>(mC[kSigTglZ]), reinterpret_cast<const unsigned int&>(mC[kSigTglSnp]),
                     reinterpret_cast<const unsigned int&>(mC[kSigTgl2]), reinterpret_cast<const unsigned int&>(mC[kSigQ2PtY]), reinterpret_cast<const unsigned int&>(mC[kSigQ2PtZ]),
                     reinterpret_cast<const unsigned int&>(mC[kSigQ2PtSnp]), reinterpret_cast<const unsigned int&>(mC[kSigQ2PtTgl]), reinterpret_cast<const unsigned int&>(mC[kSigQ2Pt2]));
}
#endif

//______________________________________________________________
template <typename value_T>
GPUd() void TrackParametrizationWithError<value_T>::print() const
{
  // print parameters
#ifndef GPUCA_ALIGPUCODE
  printf("%s\n", asString().c_str());
#elif !defined(GPUCA_GPUCODE_DEVICE) || (!defined(__OPENCL__) && defined(GPUCA_GPU_DEBUG_PRINT))
  TrackParametrization<value_T>::printParam();
  printf(
    " Cov: [%+.3e] [%+.3e %+.3e] [%+.3e %+.3e %+.3e] [%+.3e %+.3e %+.3e %+.3e] [%+.3e %+.3e %+.3e %+.3e %+.3e]\n",
    mC[kSigY2], mC[kSigZY], mC[kSigZ2], mC[kSigSnpY], mC[kSigSnpZ], mC[kSigSnp2], mC[kSigTglY],
    mC[kSigTglZ], mC[kSigTglSnp], mC[kSigTgl2], mC[kSigQ2PtY], mC[kSigQ2PtZ], mC[kSigQ2PtSnp], mC[kSigQ2PtTgl],
    mC[kSigQ2Pt2]);
#endif
}

//______________________________________________________________
template <typename value_T>
GPUd() void TrackParametrizationWithError<value_T>::printHexadecimal()
{
  // print parameters
#ifndef GPUCA_ALIGPUCODE
  printf("%s\n", asStringHexadecimal().c_str());
#elif !defined(GPUCA_GPUCODE_DEVICE) || (!defined(__OPENCL__) && defined(GPUCA_GPU_DEBUG_PRINT))
  TrackParametrization<value_T>::printParamHexadecimal();
  printf(
    " Cov: [%x] [%x %x] [%x %x %x] [%x %x %x %x] [%x %x %x %x %x]\n",
    gpu::CAMath::Float2UIntReint(mC[kSigY2]),
    gpu::CAMath::Float2UIntReint(mC[kSigZY]), gpu::CAMath::Float2UIntReint(mC[kSigZ2]),
    gpu::CAMath::Float2UIntReint(mC[kSigSnpY]), gpu::CAMath::Float2UIntReint(mC[kSigSnpZ]), gpu::CAMath::Float2UIntReint(mC[kSigSnp2]),
    gpu::CAMath::Float2UIntReint(mC[kSigTglY]), gpu::CAMath::Float2UIntReint(mC[kSigTglZ]), gpu::CAMath::Float2UIntReint(mC[kSigTglSnp]), gpu::CAMath::Float2UIntReint(mC[kSigTgl2]),
    gpu::CAMath::Float2UIntReint(mC[kSigQ2PtY]), gpu::CAMath::Float2UIntReint(mC[kSigQ2PtZ]), gpu::CAMath::Float2UIntReint(mC[kSigQ2PtSnp]), gpu::CAMath::Float2UIntReint(mC[kSigQ2PtTgl]), gpu::CAMath::Float2UIntReint(mC[kSigQ2Pt2]));
#endif
}

#ifndef GPUCA_ALIGPUCODE
//______________________________________________________________
template <typename value_T>
bool TrackParametrizationWithError<value_T>::toFwdTrackParCov(TrackParCovFwd& t) const
{
  auto p = this->getXYZGlo();
  t.setZ(p.Z());
  t.setX(p.X());
  t.setY(p.Y());
  t.setPhi(this->getPhi());
  t.setTanl(this->getTgl());
  t.setInvQPt(this->getQ2Pt());
  //
  if (gpu::CAMath::Abs(this->getSnp()) >= o2::constants::math::Almost1 ||
      gpu::CAMath::Abs(this->getTgl()) <= o2::constants::math::Almost0) {
    return false;
  }
  value_T csa, sna, csP, snP, csp = math_utils::detail::sqrt<value_t>((1. - this->getSnp()) * (1. + this->getSnp()));
  math_utils::detail::sincos(value_T(this->getAlpha()), sna, csa);
  math_utils::detail::sincos(value_T(t.getPhi()), snP, csP);
  /*
    Jacobian is
    /-sna  -csP/tgL 0     0 0 \
    | csa  -snP/tgL 0     0 0 |
    | 0     0       1/csp 0 0 |
    | 0     0       0     1 0 |
    \ 0     0       0     0 1 /
  */
  auto tgLI = 1 / this->getTgl();
  const value_T d1 = -sna;
  const value_T d2 = -csP * tgLI;
  const value_T e1 = csa;
  const value_T e2 = -snP * tgLI;
  const value_T f1 = 1 / csp;
  SMatrix55Sym C;
  C(0, 0) = d1 * d1 * getSigmaY2() + 2 * d1 * d2 * getSigmaZY() + d2 * d2 * getSigmaZ2();
  C(0, 1) = d1 * e1 * getSigmaY2() + (d1 * e2 + d2 * e1) * getSigmaZY() + d2 * e2 * getSigmaZ2();
  C(1, 1) = e1 * e1 * getSigmaY2() + 2 * e1 * e2 * getSigmaZY() + e2 * e2 * getSigmaZ2();

  C(0, 2) = f1 * (d1 * getSigmaSnpY() + d2 * getSigmaSnpZ());
  C(1, 2) = f1 * (e1 * getSigmaSnpY() + e2 * getSigmaSnpZ());
  C(2, 2) = f1 * f1 * getSigmaSnp2();

  C(0, 3) = d1 * getSigmaTglY() + d2 * getSigmaTglZ();
  C(1, 3) = e1 * getSigmaTglY() + e2 * getSigmaTglZ();
  C(2, 3) = f1 * getSigmaTglSnp();
  C(3, 3) = getSigmaTgl2();

  C(0, 4) = d1 * getSigma1PtY() + d2 * getSigma1PtZ();
  C(1, 4) = e1 * getSigma1PtY() + e2 * getSigma1PtZ();
  C(2, 4) = f1 * getSigma1PtSnp();
  C(3, 4) = getSigma1PtTgl();
  C(4, 4) = getSigma1Pt2();
  t.setCovariances(C);
  return true;
}
#endif

namespace o2::track
{
#if !defined(GPUCA_GPUCODE) || defined(GPUCA_GPUCODE_DEVICE) // FIXME: DR: WORKAROUND to avoid CUDA bug creating host symbols for device code.
template class TrackParametrizationWithError<float>;
#endif
#ifndef GPUCA_GPUCODE
template class TrackParametrizationWithError<double>;
#endif
} // namespace o2::track

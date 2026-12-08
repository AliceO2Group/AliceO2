// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

#ifndef O2_ALIGN_SENSORMFT_H
#define O2_ALIGN_SENSORMFT_H

#include "O2Align/Volume.h"

namespace o2::align
{

/// MFT chip. The sensors are (nearly) normal to the beam, hence the barrel tracking frame (rotated by alpha around Z) does
/// not apply. All MFT sensors share the forward tracking frame, the global one with permuted axes:
/// (X, Y, Z)_TRK = (z, x, y)_GLO, i.e. the measurement plane is X_TRK = z = const and the measured offsets are the global
/// (x, y). The permutation is cyclic, hence the frame is right-handed and the rigid-body derivatives of the barrel
/// (RigidBodyDOFSet, with the slopes dY/dX = dx/dz, dZ/dX = dy/dz) apply as they are.
class SensorMFT final : public Volume
{
 public:
  using Volume::Volume;
  void defineMatrixL2G() final;
  void defineMatrixT2L() final;

  /// (TRK) -> (GLO) rotation of the forward tracking frame
  static const TGeoHMatrix& getT2G();
};

} // namespace o2::align

#endif

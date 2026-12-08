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

#include <string>

#include <TGeoManager.h>
#include <TGeoPhysicalNode.h>

#include "Framework/Logger.h"
#include "ITSMFTBase/SegmentationAlpide.h"
#include "MFTBase/GeometryTGeo.h"
#include "O2Align/SensorMFT.h"

namespace o2::align
{

const TGeoHMatrix& SensorMFT::getT2G()
{
  // columns: the images of the TRK axes in GLO, X_TRK -> z, Y_TRK -> x, Z_TRK -> y
  static const TGeoHMatrix t2g = [] {
    TGeoHMatrix m;
    const double rot[9] = {0., 1., 0.,
                           0., 0., 1.,
                           1., 0., 0.};
    m.SetRotation(rot);
    return m;
  }();
  return t2g;
}

void SensorMFT::defineMatrixL2G()
{
  // the alignable entry is the chip, the measurement is done in its sensitive layer: the sensor volume inside the chip,
  // shifted to the centre of the effective sensitive thickness, as in o2::mft::GeometryTGeo::extractMatrixSensor (which
  // is not public), from the current, possibly pre-aligned, geometry
  const std::string path = std::string(mPNE->GetTitle()) + "/" + o2::mft::GeometryTGeo::getMFTSensorPattern() + "_1";
  gGeoManager->PushPath();
  if (!gGeoManager->cd(path.c_str())) {
    gGeoManager->PopPath();
    LOGP(fatal, "Cannot cd to the sensor {} of the MFT chip {}", path, getSymName());
  }
  mL2G = *gGeoManager->GetCurrentMatrix();
  gGeoManager->PopPath();
  using Seg = o2::itsmft::SegmentationAlpide;
  static const TGeoTranslation tra(0., 0.5 * (Seg::SensorLayerThickness - Seg::SensorLayerThicknessEff), 0.);
  mL2G *= tra;
}

void SensorMFT::defineMatrixT2L()
{
  mT2L = getT2G();
  mT2L.MultiplyLeft(mG2L); // GLO -> LOC
}

} // namespace o2::align

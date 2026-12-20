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

#include "IOTOFSimulation/Layer.h"
#include "IOTOFBase/GeometryTGeo.h"
#include "IOTOFSimulation/TF3Chip.h"

#include "Framework/Logger.h"

#include <TGeoBBox.h>
#include <TGeoMatrix.h>
#include <TGeoTube.h>
#include <TGeoVolume.h>
#include <TMath.h>

#include <algorithm>
#include <cmath>

namespace o2
{
namespace iotof
{

const int Layer::sChipsPerRow = 2;
const int Layer::sChipsPerCol = 6;
const double Layer::sChipGap = 200.e-4;       // cm
const double Layer::sModuleGap = 200.e-4;     // cm
const double Layer::sChipThickness = 300.e-4; // cm

const double Layer::sLpgbtX = 0.9; // cm
const double Layer::sLpgbtY = 0.1; // cm
const double Layer::sLpgbtZ = 0.9; // cm
const double Layer::sVtrxX = 1.0;  // cm
const double Layer::sVtrxY = 0.163;// cm
const double Layer::sVtrxZ = 2.0;  // cm

const double ITOFLayer::sStaggerRadialShift = 0.4; // cm

const double OTOFLayer::sSubStavesDistanceY = 0.3; // cm
const double OTOFLayer::sSubStavesOverlapX = 1.1;  // cm

Layer::Layer(std::string layerName, float rInn, float rOut, float zLength, float zOffset, float layerX2X0,
             int layout, int nStaves, float staveSize, double staveTiltAngle, int modulesPerStave, float sensorThickness)
  : mLayerName(layerName),
    mInnerRadius(rInn),
    mOuterRadius(rOut),
    mZLength(zLength),
    mZOffset(zOffset),
    mSensorThickness(sensorThickness),
    mX2X0(layerX2X0),
    mLayout(layout),
    mStaves(nStaves, staveSize),
    mModulesPerStave(modulesPerStave),
    mTiltAngle(staveTiltAngle)
{
  const float Si_X0 = 9.5f; // cm, radiation length of silicon
  mLayerThickness = mX2X0 * Si_X0;
  const bool isSegmented = (layout == kBarrelSegmented || layout == kDiskSegmented || layout == kBarrelStaggered);
  std::string name = "";
  switch (layout) {
    case kBarrel:
    case kBarrelSegmented:
    case kBarrelStaggered:
      name = "barrel";
      mOuterRadius = mInnerRadius + mLayerThickness;
      break;
    case kDisk:
    case kDiskSegmented:
      name = "forward";
      mZLength = mLayerThickness;
      break;
    default:
      LOG(fatal) << "Invalid layout " << layout;
  }
  // Sanity checks
  if (mInnerRadius > mOuterRadius) {
    LOG(fatal) << "Invalid layer dimensions: rInner " << mInnerRadius << " cm is larger than rOuter " << mOuterRadius << " cm";
  }
  if ((mStaves.first != 0 || mStaves.second != 0.0f) && !isSegmented) {
    LOG(fatal) << "Invalid configuration: number of segments " << mStaves.first << " is set for non-segmented layout " << layout;
  }
  if ((mStaves.first <= 1 || mStaves.second <= 0.0f) && isSegmented) {
    LOG(fatal) << "Invalid configuration: number of segments " << mStaves.first << " must be positive for segmented layout " << layout;
  }
  if (mModulesPerStave <= 0 && isSegmented) {
    LOG(fatal) << "Invalid configuration: number of sensors per segment " << mModulesPerStave << " must be positive for segmented layout " << layout;
  }
  if (std::abs(mTiltAngle) > 0.1 && !isSegmented) {
    LOG(fatal) << "Invalid configuration: tilt angle " << mTiltAngle << " is set for non-segmented layout " << layout;
  }
  if ((mTiltAngle < 0.0 || mTiltAngle > 90.0) && isSegmented) {
    LOG(fatal) << "Invalid configuration: tilt angle " << mTiltAngle << " is too large, it must be between 0 and 90 degrees";
  }
  // Staggered and tilted ("turbo") layouts are alternatives
  if (layout == kBarrelStaggered && std::abs(mTiltAngle) > 1.e-6) {
    LOG(fatal) << "Invalid configuration: staggered layout requires tilt angle = 0, got " << mTiltAngle;
  }
  if (layout == kBarrelStaggered && (mStaves.first % 2) != 0) {
    LOG(fatal) << "Invalid configuration: staggered layout requires an even number of staves, got " << mStaves.first;
  }
  if (mSensorThickness < 0.0f || mSensorThickness > mLayerThickness) {
    LOG(fatal) << "Invalid configuration: sensor thickness " << mSensorThickness << " cm is out of range (0, " << mLayerThickness << ") cm";
  }
  if (sensorThickness > 0.0f && (layout == kBarrel || layout == kDisk)) {
    LOG(fatal) << "Invalid configuration: sensor thickness " << mSensorThickness << " cm is set for non-segmented layout, it should be 0";
  }

  LOGP(info, "TOF: Creating {} layer: rInner: {} (cm) rOuter: {} (cm) zLength: {} (cm) zOffset: {} x2X0: {}", name.c_str(), mInnerRadius, mOuterRadius, mZLength, mZOffset, mX2X0);
}

void setLayerStyle(TGeoVolume* obj)
{
  obj->SetLineColor(kRed - 7);
  obj->SetFillColor(kRed - 7);
  obj->SetLineWidth(1);
  obj->SetTransparency(70);
}
void setStaveServiceStyle(TGeoVolume* obj)
{
  obj->SetLineColor(kRed - 5);
  obj->SetFillColor(kRed - 9);
  obj->SetLineWidth(2);
  obj->SetTransparency(5);
}
void setStaveAssemblyStyle(TGeoVolume* obj)
{
  obj->SetLineColor(kRed - 5);
  obj->SetFillColor(kRed - 9);
  obj->SetLineWidth(2);
  obj->SetTransparency(50);
}
void setModuleStyle(TGeoVolume* obj)
{
  obj->SetLineColor(kRed - 3);
  obj->SetFillColor(kRed - 8);
  obj->SetLineWidth(2);
  obj->SetTransparency(35);
}
void setChipStyle(TGeoVolume* obj)
{
  obj->SetLineColor(kOrange);
  obj->SetFillColor(kOrange - 9);
  obj->SetLineWidth(3);
  obj->SetTransparency(15);
}
void setSensorStyle(TGeoVolume* obj)
{
  obj->SetLineColor(kRed);
  obj->SetFillColor(kRed - 9);
  obj->SetLineWidth(3);
  obj->SetTransparency(5);
}

std::vector<std::string> ITOFLayer::mRegister;
void ITOFLayer::createLayer(TGeoVolume* motherVolume)
{
  const char* chipName = o2::iotof::GeometryTGeo::getITOFChipPattern();
  const char* sensName = o2::iotof::GeometryTGeo::getITOFSensorPattern();
  const char* moduleName = o2::iotof::GeometryTGeo::getITOFModulePattern();
  const char* staveName = o2::iotof::GeometryTGeo::getITOFStavePattern();

  TGeoMedium* medSi = gGeoManager->GetMedium("TF3_SILICON$");
  TGeoMedium* medAir = gGeoManager->GetMedium("TF3_AIR$");
  TGeoMedium* medPkg = gGeoManager->GetMedium("TF3_PACKAGE$");
  LOGP(info, "Media: {} {}", (void*)medSi, (void*)medAir);

  switch (mLayout) {
    case kBarrel: {
      TGeoTube* sensor = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);
      TGeoTube* chip = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);
      TGeoTube* layer = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);

      TGeoVolume* sensVol = new TGeoVolume(sensName, sensor, medSi);
      TGeoVolume* chipVol = new TGeoVolume(chipName, chip, medSi);
      TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
      setSensorStyle(sensVol);
      setChipStyle(chipVol);
      setLayerStyle(layerVol);

      LOGP(info, "Inserting Barrel {} in {} ", sensVol->GetName(), chipVol->GetName());
      ITOFLayer::mRegister.push_back(sensVol->GetName());
      chipVol->AddNode(sensVol, 1, nullptr);

      LOGP(info, "Inserting Barrel {} in {} ", chipVol->GetName(), layerVol->GetName());
      layerVol->AddNode(chipVol, 1, nullptr);

      LOGP(info, "Inserting Barrel {} in {} ", layerVol->GetName(), motherVolume->GetName());
      motherVolume->AddNode(layerVol, 1, nullptr);
      return;
    }
    case kBarrelSegmented:
    case kBarrelStaggered: {
      // kBarrelSegmented: staves tilted by mTiltAngle, all at the same radius ("turbo" layout)
      // kBarrelStaggered: untilted staves alternating between an inner and an outer radius
      const bool staggered = (mLayout == kBarrelStaggered);
      const double halfShift = staggered ? 0.5 * sStaggerRadialShift : 0.; // cm

      // First we create the volume for the whole layer, which will be used as mother volume for the segments
      const double avgRadius = mInnerRadius; // 0.5 * (mInnerRadius + mOuterRadius);
      const double staveSizeX = mStaves.second;                               // cm
      const double staveSizeY = mOuterRadius - mInnerRadius + sChipThickness; // cm
      const double staveSizeZ = mZLength;                                     // cm

      // Build the mother layer tube from the exact inscribed/circumscribed radii of the tilted stave rectangle.
      // For the staggered layout both the inner and the outer stave radii are taken into account.
      const double alpha = mTiltAngle * TMath::DegToRad();
      const double uCorners[4] = {-sChipThickness, staveSizeY - sChipThickness, staveSizeY - sChipThickness, -sChipThickness}; // {-0.5 * staveSizeY, 0.5 * staveSizeY, 0.5 * staveSizeY, -0.5 * staveSizeY};
      const double vCorners[4] = {-0.5 * staveSizeX, -0.5 * staveSizeX, 0.5 * staveSizeX, 0.5 * staveSizeX};
      double radiusMin = 1.e10;
      double radiusMax = 0.0;
      for (const int s : {-1, 1}) {
        const double rStave = avgRadius + s * halfShift;
        const double u0 = -rStave * std::cos(alpha);
        const double v0 = -rStave * std::sin(alpha);
        const double uClamped = -sChipThickness; //-0.5 * staveSizeY;
        const double vClamped = std::max(-0.5 * staveSizeX, std::min(0.5 * staveSizeX, v0));
        radiusMin = std::min(radiusMin, std::hypot(uClamped - u0, vClamped - v0));
        for (int i = 0; i < 4; ++i) {
          radiusMax = std::max(radiusMax, std::hypot(uCorners[i] - u0, vCorners[i] - v0));
        }
      }
      TGeoTube* layer = new TGeoTube(radiusMin, radiusMax, mZLength / 2); // cm, encapsulates all staves
      LOGP(info, "iTOF: min. layer radius = {}, max. ayer radius = {}", radiusMin, radiusMax);
      TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
      setLayerStyle(layerVol);

      // Now we create the volume for a single chip (chip + sensor)
      TGeoVolume* chipVol = TF3Chip::createChip(sChipThickness, mSensorThickness, chipName, sensName);
      ITOFLayer::mRegister.push_back(sensName);

      // Now we create the volume for a single module
      const double moduleSizeX = sChipsPerRow * TF3Chip::sChipSizeX + (sChipsPerRow - 1) * sChipGap; // cm
      const double moduleSizeY = sChipThickness;                                                     // cm
      const double moduleSizeZ = sChipsPerCol * TF3Chip::sChipSizeZ + (sChipsPerCol - 1) * sChipGap; // cm
      TGeoBBox* module = new TGeoBBox(0.5 * moduleSizeX, moduleSizeY * 0.5, moduleSizeZ * 0.5);
      TGeoVolume* moduleVol = new TGeoVolume(moduleName, module, medAir);
      setModuleStyle(moduleVol);

      // Now we create the volume for a single stave
      TGeoVolume* staveVol = new TGeoVolumeAssembly(staveName);
      setStaveAssemblyStyle(staveVol);

      TGeoBBox* staveService = new TGeoBBox(staveSizeX * 0.5, (staveSizeY - moduleSizeY) * 0.5, staveSizeZ * 0.5);
      TGeoVolume* staveServiceVol = new TGeoVolume("service", staveService, medSi);
      setStaveServiceStyle(staveServiceVol);

      // TGeoBBox* lpgbt = new TGeoBBox(0.5 * sLpgbtX, 0.5 * sLpgbtY, 0.5 * sLpgbtZ);
      // TGeoVolume* lpgbtVol = new TGeoVolume("lpGBT", lpgbt, medPkg);
      // setStaveServiceStyle(lpgbtVol);

      // TGeoBBox* vtrx = new TGeoBBox(0.5 * sVtrxX, 0.5 * sVtrxY, 0.5 * sVtrxZ);
      // TGeoVolume* vtrxVol = new TGeoVolume("VTRX+", vtrx, medPkg);
      // setStaveServiceStyle(vtrxVol);

      // Now we build a module from chips
      for (int i = 0; i < sChipsPerRow; ++i) {
        for (int j = 0; j < sChipsPerCol; ++j) {
          LOGP(info, "iTOF: Creating chip {}/{} for module {}/{}", i + 1, sChipsPerRow, j + 1, sChipsPerCol);
          auto* translation = new TGeoTranslation(Form("segmentTransChip%d", i + 1), (i - 0.5) * (TF3Chip::sChipSizeX + sChipGap), 0, (j + 0.5) * TF3Chip::sChipSizeZ + j * sChipGap - 0.5 * moduleSizeZ);
          TGeoRotation* rotation = nullptr;
          if (i == 1) {
            rotation = new TGeoRotation(Form("segmentRotChip%d", i + 1), 90, 180, 90, 90, 180, 0);
          } else {
            rotation = new TGeoRotation(Form("segmentRotChip%d", i + 1), 0, 0, 0);
          }
          auto* transformation = new TGeoCombiTrans(*translation, *rotation);
          moduleVol->AddNode(chipVol, 1 + i * sChipsPerCol + j, transformation);
        }
      }
      // auto* translationLpgbt = new TGeoTranslation(sLpgbtX, 0.5 * (sChipThickness + sLpgbtY), 0.);
      // moduleVol->AddNode(lpgbtVol, 1, translationLpgbt);

      // auto* translationVtrx = new TGeoTranslation(-sVtrxX, 0.5 * (sChipThickness + sVtrxY), 0.);
      // moduleVol->AddNode(vtrxVol, 1, translationVtrx);

      // Now we build a stave from modules
      for (int j = 0; j < mModulesPerStave; ++j) {
        LOGP(info, "iTOF: Creating module for stave {}/{}", j + 1, mModulesPerStave);
        auto* translation = new TGeoTranslation(0., moduleSizeY * 0.5, (j + 0.5) * moduleSizeZ + j * sModuleGap - 0.5 * staveSizeZ);
        staveVol->AddNode(moduleVol, 1 + j, translation);
      }
      auto* translation = new TGeoTranslation(0., -0.5 * (staveSizeY - moduleSizeY), 0.);
      staveVol->AddNode(staveServiceVol, 1, translation);

      // We finally put all the staves in the layer
      for (int i = 0; i < mStaves.first; ++i) {
        LOGP(info, "iTOF: Creating stave {}/{} for layer {}", i + 1, mStaves.first, layerVol->GetName());
        const double phi = TMath::TwoPi() * i / mStaves.first;
        // staggered: even staves on the inner radius, odd staves on the outer radius
        const double rStave = avgRadius + (staggered ? ((i % 2 == 0) ? -halfShift : halfShift) : 0.);
        const double x = rStave * TMath::Cos(phi);
        const double y = rStave * TMath::Sin(phi);
        auto* rotation = new TGeoRotation(Form("segmentRot%d", i + 1), phi * TMath::RadToDeg() + 90 + mTiltAngle, 0, 0);
        auto* transformation = new TGeoCombiTrans(x, y, 0, rotation);

        LOGP(info, "Inserting Barrel {} in {} ", staveVol->GetName(), layerVol->GetName());
        layerVol->AddNode(staveVol, 1 + i, transformation);
      }
      LOGP(info, "Inserting Barrel {} in {} at r={} cm{}", layerVol->GetName(), motherVolume->GetName(), avgRadius, staggered ? " (staggered)" : "");
      motherVolume->AddNode(layerVol, 1, nullptr);
      return;
    }
    default:
      LOG(fatal) << "Invalid layout " << mLayout;
  }
}

std::vector<std::string> OTOFLayer::mRegister;
void OTOFLayer::createLayer(TGeoVolume* motherVolume)
{
  const char* chipName = o2::iotof::GeometryTGeo::getOTOFChipPattern();
  const char* sensName = o2::iotof::GeometryTGeo::getOTOFSensorPattern();
  const char* moduleName = o2::iotof::GeometryTGeo::getOTOFModulePattern();
  const char* subStaveName = o2::iotof::GeometryTGeo::getOTOFSubStavePattern();
  const char* staveName = o2::iotof::GeometryTGeo::getOTOFStavePattern();

  TGeoMedium* medSi = gGeoManager->GetMedium("TF3_SILICON$");
  TGeoMedium* medAir = gGeoManager->GetMedium("TF3_AIR$");
  LOGP(info, "Media: {} {}", (void*)medSi, (void*)medAir);

  switch (mLayout) {
    case kBarrel: {
      TGeoTube* sensor = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);
      TGeoTube* chip = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);
      TGeoTube* layer = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);

      TGeoVolume* sensVol = new TGeoVolume(sensName, sensor, medSi);
      TGeoVolume* chipVol = new TGeoVolume(chipName, chip, medSi);
      TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
      setSensorStyle(sensVol);
      setChipStyle(chipVol);
      setLayerStyle(layerVol);

      LOGP(info, "Inserting {} in {} ", sensVol->GetName(), chipVol->GetName());
      OTOFLayer::mRegister.push_back(sensVol->GetName());
      chipVol->AddNode(sensVol, 1, nullptr);

      LOGP(info, "Inserting {} in {} ", chipVol->GetName(), layerVol->GetName());
      layerVol->AddNode(chipVol, 1, nullptr);

      LOGP(info, "Inserting {} in {} ", layerVol->GetName(), motherVolume->GetName());
      motherVolume->AddNode(layerVol, 1, nullptr);
      return;
    }
    case kBarrelSegmented: {

      // First we create the volume for the whole layer, which will be used as mother volume for the segments
      const double avgRadius = 0.5 * (mInnerRadius + mOuterRadius);
      const double staveSizeX = mStaves.second;                                                     // cm, tangential stave size
      const double staveSizeY = mOuterRadius - mInnerRadius + sSubStavesDistanceY + sChipThickness; // cm, radial stave size
      const double staveSizeZ = mZLength;                                                           // cm
      const double subStaveSizeX = 0.5 * mStaves.second + 0.5 * sSubStavesOverlapX;                 // cm, tangential substave size
      const double subStaveSizeY = mOuterRadius - mInnerRadius + sChipThickness;                    // cm, radial substave size
      const double subStaveSizeZ = mZLength;                                                        // cm

      // Build the mother layer tube from the exact inscribed/outscribed radii of a tilted stave rectangle.
      const double alpha = mTiltAngle * TMath::DegToRad();
      double radiusMin = 1.e10;
      double radiusMax = 0;
      const double u0 = -avgRadius * std::cos(alpha);
      const double v0 = -avgRadius * std::sin(alpha);
      for (const int s : {-1, 1}) {
        const double uMin = 0.5 * (-subStaveSizeY - s * sSubStavesDistanceY);
        const double uMax = 0.5 * (subStaveSizeY - s * sSubStavesDistanceY);
        const double vMin = 0.5 * (-subStaveSizeX + s * (subStaveSizeX - sSubStavesOverlapX));
        const double vMax = 0.5 * (subStaveSizeX + s * (subStaveSizeX - sSubStavesOverlapX));

        const double uClosest = std::clamp(u0, uMin, uMax);
        const double vClosest = std::clamp(v0, vMin, vMax);

        radiusMin = std::min(radiusMin, std::hypot(uClosest - u0, vClosest - v0));

        const double uCorners[4] = {uMin, uMax, uMax, uMin};
        const double vCorners[4] = {vMin, vMin, vMax, vMax};
        for (int i = 0; i < 4; ++i) {
          radiusMax = std::max(radiusMax, std::hypot(uCorners[i] - u0, vCorners[i] - v0));
        }
      }
      TGeoTube* layer = new TGeoTube(radiusMin, radiusMax, mZLength / 2);
      LOGP(info, "oTOF: min. layer radius = {}, max. ayer radius = {}", radiusMin, radiusMax);
      TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
      setLayerStyle(layerVol);

      // Now we create the volume for a single chip (chip + sensor)
      TGeoVolume* chipVol = TF3Chip::createChip(sChipThickness, mSensorThickness, chipName, sensName);
      OTOFLayer::mRegister.push_back(sensName);

      // Now we create the volume for a single module
      const double moduleSizeX = sChipsPerRow * TF3Chip::sChipSizeX + (sChipsPerRow - 1) * sChipGap; // cm
      const double moduleSizeY = sChipThickness;                                                     // cm
      const double moduleSizeZ = sChipsPerCol * TF3Chip::sChipSizeZ + (sChipsPerCol - 1) * sChipGap; // cm
      TGeoBBox* module = new TGeoBBox(0.5 * moduleSizeX, moduleSizeY * 0.5, moduleSizeZ * 0.5);
      TGeoVolume* moduleVol = new TGeoVolume(moduleName, module, medAir);
      setModuleStyle(moduleVol);

      // Now we create the volume for a single stave
      TGeoVolume* staveVol = new TGeoVolumeAssembly(staveName);
      setStaveAssemblyStyle(staveVol);

      // Now we create the volume for a single substave
      const int modulesPerSubStave = mModulesPerStave;
      TGeoBBox* subStave = new TGeoBBox(subStaveSizeX * 0.5, subStaveSizeY * 0.5, subStaveSizeZ * 0.5);
      TGeoVolume* subStaveVol = new TGeoVolume(subStaveName, subStave, medAir);
      setStaveAssemblyStyle(subStaveVol);

      TGeoBBox* staveService = new TGeoBBox(subStaveSizeX * 0.5, (subStaveSizeY - moduleSizeY) * 0.5, subStaveSizeZ * 0.5);
      TGeoVolume* staveServiceVol = new TGeoVolume("service", staveService, medSi);
      setStaveServiceStyle(staveServiceVol);

      // Now we build a module from chips
      for (int i = 0; i < sChipsPerRow; ++i) {
        for (int j = 0; j < sChipsPerCol; ++j) {
          LOGP(info, "oTOF: Creating chip {}/{} for module {}/{}", i + 1, sChipsPerRow, j + 1, sChipsPerCol);
          auto* translation = new TGeoTranslation(Form("segmentTransChip%d", i + 1), (i - 0.5) * (TF3Chip::sChipSizeX + sChipGap), 0, (j + 0.5) * TF3Chip::sChipSizeZ + j * sChipGap - 0.5 * moduleSizeZ);
          TGeoRotation* rotation = nullptr;
          if (i == 1) {
            rotation = new TGeoRotation(Form("segmentRotChip%d", i + 1), 90, 180, 90, 90, 180, 0);
          } else {
            rotation = new TGeoRotation(Form("segmentRotChip%d", i + 1), 0, 0, 0);
          }
          auto* transformation = new TGeoCombiTrans(*translation, *rotation);
          moduleVol->AddNode(chipVol, 1 + i * sChipsPerCol + j, transformation);
        }
      }

      // Now we build a substave from modules
      for (int j = 0; j < modulesPerSubStave; ++j) {
        LOGP(info, "oTOF: Creating module for substave {}/{}", j + 1, modulesPerSubStave);
        auto* translation = new TGeoTranslation(0., (subStaveSizeY - moduleSizeY) * 0.5, (j + 0.5) * moduleSizeZ + j * sModuleGap - 0.5 * subStaveSizeZ);
        subStaveVol->AddNode(moduleVol, 1 + j, translation);
      }
      auto* translation = new TGeoTranslation(0., -0.5 * moduleSizeY, 0.);
      subStaveVol->AddNode(staveServiceVol, 1, translation);

      // Now we build a stave from two substave
      for (int i = 0; i < 2; ++i) {
        LOGP(info, "oTOF: Creating substave {}/{} for stave {}/{}", i + 1, 2, 1, 1);
        int sign = i > 0 ? 1 : -1;
        auto* translation2 = new TGeoTranslation(sign * 0.5 * subStaveSizeX - sign * 0.5 * sSubStavesOverlapX, -sign * 0.5 * sSubStavesDistanceY, 0);
        staveVol->AddNode(subStaveVol, i + 1, translation2);
      }

      // We finally put all the staves in the layer
      for (int i = 0; i < mStaves.first; ++i) {
        LOGP(info, "oTOF: Creating stave {}/{} for layer {}", i + 1, mStaves.first, layerVol->GetName());
        const double phi = TMath::TwoPi() * i / mStaves.first;
        const double x = avgRadius * TMath::Cos(phi);
        const double y = avgRadius * TMath::Sin(phi);
        auto* rotation = new TGeoRotation(Form("segmentRot%d", i + 1), phi * TMath::RadToDeg() + 90 + mTiltAngle, 0, 0);
        auto* transformation = new TGeoCombiTrans(x, y, 0, rotation);

        LOGP(info, "Inserting Barrel {} in {} ", chipVol->GetName(), layerVol->GetName());
        layerVol->AddNode(staveVol, 1 + i, transformation);
      }
      LOGP(info, "Inserting Barrel {} in {} at r={} cm", layerVol->GetName(), motherVolume->GetName(), avgRadius);
      motherVolume->AddNode(layerVol, 1, nullptr);
      return;
    }
    default:
      LOG(fatal) << "Invalid layout " << mLayout;
  }
}

void FTOFLayer::createLayer(TGeoVolume* motherVolume)
{
  std::string chipName = o2::iotof::GeometryTGeo::getFTOFChipPattern(),
              sensName = o2::iotof::GeometryTGeo::getFTOFSensorPattern();

  TGeoTube* sensor = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);
  TGeoTube* chip = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);
  TGeoTube* layer = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);

  TGeoMedium* medSi = gGeoManager->GetMedium("TF3_SILICON$");
  TGeoMedium* medAir = gGeoManager->GetMedium("TF3_AIR$");

  TGeoVolume* sensVol = new TGeoVolume(sensName.c_str(), sensor, medSi);
  TGeoVolume* chipVol = new TGeoVolume(chipName.c_str(), chip, medSi);
  TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
  setSensorStyle(sensVol);
  setChipStyle(chipVol);
  setLayerStyle(layerVol);

  LOGP(info, "Inserting {} in {} ", sensVol->GetName(), chipVol->GetName());
  chipVol->AddNode(sensVol, 1, nullptr);

  LOGP(info, "Inserting {} in {} ", chipVol->GetName(), layerVol->GetName());
  layerVol->AddNode(chipVol, 1, nullptr);

  auto* fwdTOFRotation = new TGeoRotation("fwdTOFRotation", 0, 0, 180);
  auto* fwdTOFCombiTrans = new TGeoCombiTrans(0, 0, mZOffset, fwdTOFRotation);

  LOGP(info, "Inserting {} in {} ", layerVol->GetName(), motherVolume->GetName());
  motherVolume->AddNode(layerVol, 1, fwdTOFCombiTrans);
}

void BTOFLayer::createLayer(TGeoVolume* motherVolume)
{
  std::string chipName = o2::iotof::GeometryTGeo::getBTOFChipPattern(),
              sensName = o2::iotof::GeometryTGeo::getBTOFSensorPattern();

  TGeoTube* sensor = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);
  TGeoTube* chip = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);
  TGeoTube* layer = new TGeoTube(mInnerRadius, mOuterRadius, mZLength / 2);

  TGeoMedium* medSi = gGeoManager->GetMedium("TF3_SILICON$");
  TGeoMedium* medAir = gGeoManager->GetMedium("TF3_AIR$");

  TGeoVolume* sensVol = new TGeoVolume(sensName.c_str(), sensor, medSi);
  TGeoVolume* chipVol = new TGeoVolume(chipName.c_str(), chip, medSi);
  TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
  setSensorStyle(sensVol);
  setChipStyle(chipVol);
  setLayerStyle(layerVol);

  LOGP(info, "Inserting {} in {} ", sensVol->GetName(), chipVol->GetName());
  chipVol->AddNode(sensVol, 1, nullptr);

  LOGP(info, "Inserting {} in {} ", chipVol->GetName(), layerVol->GetName());
  layerVol->AddNode(chipVol, 1, nullptr);

  auto* bwdTOFRotation = new TGeoRotation("bwdTOFRotation", 0, 0, 180);
  auto* fwdTOFCombiTrans = new TGeoCombiTrans(0, 0, mZOffset, bwdTOFRotation);

  LOGP(info, "Inserting {} in {} ", layerVol->GetName(), motherVolume->GetName());
  motherVolume->AddNode(layerVol, 1, fwdTOFCombiTrans);
}

} // namespace iotof
} // namespace o2

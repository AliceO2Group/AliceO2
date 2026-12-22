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

#include "TRKSimulation/TRKLayer.h"

#include "Framework/Logger.h"

#include "TRKBase/GeometryTGeo.h"
#include "TRKBase/Specs.h"
#include "TRKBase/TRKBaseParam.h"
#include <TGeoBBox.h>
#include <TGeoCompositeShape.h>
#include <TGeoTube.h>
#include <TGeoXtru.h>
#include <TGeoVolume.h>
#include <TMath.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace o2
{
namespace trk
{
TRKCylindricalLayer::TRKCylindricalLayer(int layerNumber, std::string layerName, float rInn, float length, float thickOrX2X0, MatBudgetParamMode mode)
  : mLayerNumber(layerNumber), mLayerName(layerName), mInnerRadius(rInn), mLength(length)
{
  if (mode == MatBudgetParamMode::Thickness) {
    mChipThickness = thickOrX2X0;
    mX2X0 = thickOrX2X0 / Si_X0;
    mOuterRadius = rInn + thickOrX2X0;
  } else if (mode == MatBudgetParamMode::X2X0) {
    mX2X0 = thickOrX2X0;
    mChipThickness = thickOrX2X0 * Si_X0;
    mOuterRadius = rInn + thickOrX2X0 * Si_X0;
  }

  LOGP(info, "Creating layer: id: {} rInner: {} rOuter: {} zLength: {} x2X0: {}", mLayerNumber, mInnerRadius, mOuterRadius, mLength, mX2X0);
}

TGeoVolume* TRKCylindricalLayer::createSensor()
{
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string sensName = GeometryTGeo::getTRKSensorPattern() + std::to_string(mLayerNumber);
  TGeoShape* sensor = new TGeoTube(mInnerRadius, mInnerRadius + sSensorThickness, mLength / 2);
  TGeoVolume* sensVol = new TGeoVolume(sensName.c_str(), sensor, medSi);
  sensVol->SetLineColor(kYellow);

  return sensVol;
};

TGeoVolume* TRKCylindricalLayer::createMetalStack()
{
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string metalName = GeometryTGeo::getTRKMetalStackPattern() + std::to_string(mLayerNumber);
  TGeoShape* metalStack = new TGeoTube(mInnerRadius + sSensorThickness, mInnerRadius + mChipThickness, mLength / 2);
  TGeoVolume* metalVol = new TGeoVolume(metalName.c_str(), metalStack, medSi);
  metalVol->SetLineColor(kGray);

  return metalVol;
};

void TRKCylindricalLayer::createLayer(TGeoVolume* motherVolume)
{
  TGeoMedium* medAir = gGeoManager->GetMedium("TRK_AIR$");
  TGeoTube* layer = new TGeoTube(mInnerRadius, mInnerRadius + mChipThickness, mLength / 2);
  TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
  layerVol->SetLineColor(kYellow);

  TGeoVolume* sensVol = createSensor();
  LOGP(debug, "Inserting {} in {} ", sensVol->GetName(), layerVol->GetName());
  layerVol->AddNode(sensVol, 1, nullptr);

  TGeoVolume* metalVol = createMetalStack();
  LOGP(debug, "Inserting {} in {} ", metalVol->GetName(), layerVol->GetName());
  layerVol->AddNode(metalVol, 1, nullptr);

  LOGP(debug, "Inserting {} in {} ", layerVol->GetName(), motherVolume->GetName());
  motherVolume->AddNode(layerVol, 1, nullptr);
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

TRKSegmentedLayer::TRKSegmentedLayer(int layerNumber, std::string layerName, float rInn, float tiltAngle, int numberOfStaves, int numberOfModules, float thickOrX2X0, MatBudgetParamMode mode)
  : TRKCylindricalLayer(layerNumber, layerName, rInn, numberOfModules * sModuleLength, thickOrX2X0, mode), mTiltAngle(tiltAngle), mNumberOfStaves(numberOfStaves), mNumberOfModules(numberOfModules)
{
  assert(numberOfStaves % 2 == 0 && "Error: numberOfStaves must be even!");
}

TGeoVolume* TRKSegmentedLayer::createSensor()
{
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string sensName = GeometryTGeo::getTRKSensorPattern() + std::to_string(mLayerNumber);
  TGeoShape* sensor = new TGeoBBox((sChipWidth - sDeadzoneWidth) / 2, sSensorThickness / 2, sChipLength / 2);
  TGeoVolume* sensVol = new TGeoVolume(sensName.c_str(), sensor, medSi);
  sensVol->SetLineColor(kYellow);

  return sensVol;
}

TGeoVolume* TRKSegmentedLayer::createDeadzone()
{
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string deadName = GeometryTGeo::getTRKDeadzonePattern() + std::to_string(mLayerNumber);
  TGeoShape* deadzone = new TGeoBBox(sDeadzoneWidth / 2, sSensorThickness / 2, sChipLength / 2);
  TGeoVolume* deadVol = new TGeoVolume(deadName.c_str(), deadzone, medSi);
  deadVol->SetLineColor(kGray);

  return deadVol;
}

TGeoVolume* TRKSegmentedLayer::createMetalStack()
{
  if (mChipThickness - sSensorThickness <= sMinMetalStackThickness) {
    return nullptr; // chip as thick as its sensor: nothing to add
  }
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string metalName = GeometryTGeo::getTRKMetalStackPattern() + std::to_string(mLayerNumber);
  TGeoShape* metalStack = new TGeoBBox(sChipWidth / 2, (mChipThickness - sSensorThickness) / 2, sChipLength / 2);
  TGeoVolume* metalVol = new TGeoVolume(metalName.c_str(), metalStack, medSi);
  metalVol->SetLineColor(kGray);

  return metalVol;
}

TGeoVolume* TRKSegmentedLayer::createChip()
{
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string chipName = GeometryTGeo::getTRKChipPattern() + std::to_string(mLayerNumber);
  TGeoShape* chip = new TGeoBBox(sChipWidth / 2, mChipThickness / 2, sChipLength / 2);
  TGeoVolume* chipVol = new TGeoVolume(chipName.c_str(), chip, medSi);
  chipVol->SetLineColor(kYellow);

  TGeoVolume* sensVol = createSensor();
  TGeoVolume* deadVol = createDeadzone();
  TGeoVolume* metalVol = createMetalStack();
  TGeoCombiTrans* transSens = new TGeoCombiTrans();
  TGeoCombiTrans* transDead = new TGeoCombiTrans();

  const double sensY = mIsFlipped ? -(mChipThickness - sSensorThickness) / 2 : (mChipThickness - sSensorThickness) / 2;
  const double metalY = mIsFlipped ? sSensorThickness / 2 : -sSensorThickness / 2;
  transSens->SetTranslation(-sDeadzoneWidth / 2, sensY, 0);
  transDead->SetTranslation((sChipWidth - sDeadzoneWidth) / 2, sensY, 0);

  chipVol->AddNode(sensVol, 1, transSens);
  chipVol->AddNode(deadVol, 1, transDead);
  if (metalVol) {
    TGeoCombiTrans* transMetal = new TGeoCombiTrans();
    transMetal->SetTranslation(0, metalY, 0);
    chipVol->AddNode(metalVol, 1, transMetal);
  }

  return chipVol;
}

TGeoVolume* TRKSegmentedLayer::createModule()
{
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string moduleName = GeometryTGeo::getTRKModulePattern() + std::to_string(mLayerNumber);
  TGeoShape* module = new TGeoBBox(sModuleWidth / 2, mChipThickness / 2, sModuleLength / 2);
  TGeoVolume* moduleVol = new TGeoVolume(moduleName.c_str(), module, medSi);
  moduleVol->SetLineColor(kYellow);

  for (int iChip = 0; iChip < sHalfNumberOfChips; iChip++) {
    TGeoVolume* chipVolLeft = createChip();
    double xLeft = -sModuleWidth / 2 + constants::moduleMLOT::gaps::outerEdgeLongSide + constants::moduleMLOT::chip::width / 2;
    double zLeft = -sModuleLength / 2 + constants::moduleMLOT::gaps::outerEdgeShortSide + iChip * (constants::moduleMLOT::chip::length + constants::moduleMLOT::gaps::interChips) + constants::moduleMLOT::chip::length / 2;
    TGeoCombiTrans* transLeft = new TGeoCombiTrans();
    transLeft->SetTranslation(xLeft, 0, zLeft);
    TGeoRotation* rot = new TGeoRotation();
    rot->RotateY(180);
    transLeft->SetRotation(rot);
    LOGP(debug, "Inserting {} in {} ", chipVolLeft->GetName(), moduleVol->GetName());
    moduleVol->AddNode(chipVolLeft, iChip * 2, transLeft);

    TGeoVolume* chipVolRight = createChip();
    double xRight = +sModuleWidth / 2 - constants::moduleMLOT::gaps::outerEdgeLongSide - constants::moduleMLOT::chip::width / 2;
    double zRight = -sModuleLength / 2 + constants::moduleMLOT::gaps::outerEdgeShortSide + iChip * (constants::moduleMLOT::chip::length + constants::moduleMLOT::gaps::interChips) + constants::moduleMLOT::chip::length / 2;
    TGeoCombiTrans* transRight = new TGeoCombiTrans();
    transRight->SetTranslation(xRight, 0, zRight);
    LOGP(debug, "Inserting {} in {} ", chipVolRight->GetName(), moduleVol->GetName());
    moduleVol->AddNode(chipVolRight, iChip * 2 + 1, transRight);
  }

  return moduleVol;
}

std::pair<float, float> TRKSegmentedLayer::getBoundingRadii(double staveWidth) const
{
  const float avgRadius = 0.5 * (mInnerRadius + mOuterRadius);
  const float staveSizeX = staveWidth;
  const float staveSizeY = mOuterRadius - mInnerRadius;

  /*const float deltaForTilt = 0.5 * (std::sin(TMath::DegToRad() * mTiltAngle) * staveSizeX + std::cos(TMath::DegToRad() * mTiltAngle) * staveSizeY);

  float radiusMin = std::sqrt(avgRadius * avgRadius + 0.25 * staveSizeX * staveSizeX + 0.25 * staveSizeY * staveSizeY - avgRadius * 2. * deltaForTilt);
  float radiusMax = std::sqrt(avgRadius * avgRadius + 0.25 * staveSizeX * staveSizeX + 0.25 * staveSizeY * staveSizeY + avgRadius * 2. * deltaForTilt);*/

  const double alpha = TMath::DegToRad() * std::abs(mTiltAngle);

  // The maximum distance from the center is always the outer top corner
  double u_max = avgRadius * std::sin(alpha) + staveSizeX / 2.0;
  double v_max = avgRadius * std::cos(alpha) + staveSizeY / 2.0;
  double radiusMax = std::sqrt(u_max * u_max + v_max * v_max);

  // The perpendicular distance from the center to the line where the inner face lies
  double perpDistance = avgRadius * std::cos(alpha) - staveSizeY / 2.0;

  // The projection of the center along the width of the stave
  double projDistance = avgRadius * std::sin(alpha);

  double radiusMin;
  if (projDistance <= staveSizeX / 2.0) {
    // The center projects directly inside the flat face.
    // The closest point is on the face itself, not on the corner
    radiusMin = perpDistance;
  } else {
    // The center projects outside the face. The closest point is the inner corner
    double u_min = projDistance - staveSizeX / 2.0;
    radiusMin = std::sqrt(u_min * u_min + perpDistance * perpDistance);
  }

  // Add a 0.5 mm safety margin to prevent false-positive overlaps in ROOT's geometry checker caused by floating-point inaccuracies
  const float precisionMargin = 0.05f;

  return {radiusMin - precisionMargin, radiusMax + precisionMargin};
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

TRKMLLayer::TRKMLLayer(int layerNumber, std::string layerName, float rInn, float staggerOffset, float tiltAngle, int numberOfStaves, int numberOfModules, float thickOrX2X0, MatBudgetParamMode mode, int rInnRow, float phiOffset)
  : TRKSegmentedLayer(layerNumber, layerName, rInn, tiltAngle, numberOfStaves, numberOfModules, thickOrX2X0, mode), mStaggerOffset(staggerOffset), mRInnRow(rInnRow), mPhiOffset(phiOffset)
{
  if (mPhiOffset != 0.f) {
    LOGP(info, "Layer {}: staves rotated by {} deg about the beam axis (phiOffset)", mLayerNumber, mPhiOffset);
  }
  if (mLayerNumber == sFlippedLayerNumber) {
    mOuterRadius = rInn;
    mInnerRadius = rInn - mChipThickness;
    mIsFlipped = true;
    mStaggerOffset = -staggerOffset;
    LOGP(info, "Layer {} is flipped: sensor and metal stack positions are switched", mLayerNumber);
  }
  if (mRInnRow != 0 && mRInnRow != 1) {
    LOGP(fatal, "Layer {}: rInnRow = {}, use 0 (even staves at rInn) or 1 (odd staves at rInn)", mLayerNumber, mRInnRow);
  }
  if (mRInnRow != 0) {
    if (mLayerNumber == 3 || mLayerNumber == 4) {
      // even staves (stave 0) go to the shifted row: inside the rInn row in the flipped layer, outside
      // otherwise (stagOffset >= 0; a negative stagOffset is not handled by getBoundingRadii)
      LOGP(info, "Layer {} (staggered): even staves in the {} row (rInnRow = {})", mLayerNumber, mIsFlipped ? "inner" : "outer", mRInnRow);
    } else {
      LOGP(info, "Layer {} is not staggered: rInnRow = {} has no effect", mLayerNumber, mRInnRow);
    }
  }
}

TGeoVolume* TRKMLLayer::createStave()
{
  // Assembly (not a solid box) so the end-of-stave card can extend past the module envelope.
  std::string staveName = GeometryTGeo::getTRKStavePattern() + std::to_string(mLayerNumber);
  TGeoVolume* staveVol = new TGeoVolumeAssembly(staveName.c_str());
  staveVol->SetLineColor(kYellow);

  for (int iModule = 0; iModule < mNumberOfModules; iModule++) {
    TGeoVolume* moduleVol = createModule();
    double zPos = -0.5 * mNumberOfModules * sModuleLength + (iModule + 0.5) * sModuleLength;
    TGeoCombiTrans* trans = new TGeoCombiTrans();
    trans->SetTranslation(0, 0, zPos);
    LOGP(debug, "Inserting {} in {} ", moduleVol->GetName(), staveVol->GetName());
    staveVol->AddNode(moduleVol, iModule, trans);
  }

  // End-of-stave card on the A-side (+z) only, just past the stave end and in front of the
  // TRK_MIDBARCONN_DISK. Local frame: x = phi (width), y = radial (thickness), z = length.
  TGeoCombiTrans* tCard = new TGeoCombiTrans();
  tCard->SetTranslation(0, 0, mLength / 2 + constants::ML::eosCard::zGap + constants::ML::eosCard::length / 2);
  staveVol->AddNode(createEndOfStaveCard(), 0, tCard);

  return staveVol;
}

TGeoVolume* TRKMLLayer::createEndOfStaveCard()
{
  // FR4 board carrying evenly spaced copper planes; same construction as the OT card, with its
  // own constants::ML::eosCard dimensions and a configurable copper thickness (TRKBase.mlEosCardCuThickness),
  // which displaces FR4 inside the fixed envelope and sets the card x/X0.
  TGeoMedium* medFR4 = gGeoManager->GetMedium("TRK_FR4$");
  TGeoMedium* medCu = gGeoManager->GetMedium("TRK_COPPER$");
  const std::string name = GeometryTGeo::getTRKStavePattern() + std::to_string(mLayerNumber) + "_EOSCard";

  TGeoShape* board = new TGeoBBox(constants::ML::eosCard::width / 2, constants::ML::eosCard::thickness / 2, constants::ML::eosCard::length / 2);
  TGeoVolume* cardVol = new TGeoVolume(name.c_str(), board, medFR4);
  cardVol->SetLineColor(kGreen + 3);

  const double cuThickness = TRKBaseParam::Instance().mlEosCardCuThickness;
  const int nPlanes = constants::ML::eosCard::nCopperLayers;
  if (cuThickness * nPlanes >= constants::ML::eosCard::thickness) {
    LOGP(fatal, "TRKBase.mlEosCardCuThickness = {} cm x {} planes does not fit in the {} cm ML end-of-stave card",
         cuThickness, nPlanes, constants::ML::eosCard::thickness);
  }
  TGeoShape* plane = new TGeoBBox(constants::ML::eosCard::width / 2, cuThickness / 2, constants::ML::eosCard::length / 2);
  TGeoVolume* planeVol = new TGeoVolume((name + "_Cu").c_str(), plane, medCu);
  planeVol->SetLineColor(kOrange + 7);

  // Evenly spaced, the outermost two flush with the board surfaces.
  const double span = constants::ML::eosCard::thickness - cuThickness;
  for (int iPlane = 0; iPlane < nPlanes; iPlane++) {
    const double y = (nPlanes > 1) ? -span / 2 + iPlane * span / (nPlanes - 1) : 0.;
    cardVol->AddNode(planeVol, iPlane, new TGeoTranslation(0, y, 0));
  }

  return cardVol;
}

void TRKMLLayer::createLayer(TGeoVolume* motherVolume)
{
  // Retrieve exact bounding boundaries and create the logical container volume
  auto [rMin, rMax] = getBoundingRadii(sStaveWidth);

  TGeoMedium* medAir = gGeoManager->GetMedium("TRK_AIR$");
  // TGeoTube* layer = new TGeoTube(mInnerRadius - 0.333 * sLogicalVolumeThickness, mInnerRadius + 0.667 * sLogicalVolumeThickness, mLength / 2);
  // Extend the z half-length so the A-side end-of-stave card (past mLength/2) stays inside the layer.
  const double halfLengthZ = mLength / 2 + constants::ML::eosCard::zGap + constants::ML::eosCard::length;
  TGeoTube* layer = new TGeoTube(rMin, rMax, halfLengthZ);
  TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
  layerVol->SetLineColor(kYellow);

  // Compute the number of staves
  // int nStaves = (int)std::ceil(mInnerRadius * 2 * TMath::Pi() / sStaveWidth);
  // nStaves += nStaves % 2; // Require an even number of staves

  // Nominal average radii used as placement barycenters for the staves
  const double avgRadiusInner = 0.5 * (mInnerRadius + mOuterRadius);
  const double avgRadiusOuter = avgRadiusInner + mStaggerOffset;

  // Compute the size of the overlap region
  double theta = 2. * TMath::Pi() / mNumberOfStaves;
  double theta1 = std::atan(sStaveWidth / 2 / mInnerRadius);
  double st = std::sin(theta);
  double ct = std::cos(theta);
  double theta2 = std::atan((mInnerRadius * st - sStaveWidth / 2 * ct) / (mInnerRadius * ct + sStaveWidth / 2 * st));
  double overlap = (theta1 - theta2) * mInnerRadius;
  LOGP(info, "Creating a layer with {} staves and {} mm overlap", mNumberOfStaves, overlap * 10);

  for (int iStave = 0; iStave < mNumberOfStaves; iStave++) {
    TGeoVolume* staveVol = createStave();
    TGeoCombiTrans* trans = new TGeoCombiTrans();
    // If the number of staves is a multiple of 4, rotate by half a stave to avoid having the first one exactly on the x;
    // mPhiOffset rotates the whole layer (position and orientation of every stave) about the beam axis
    double phi = ((mNumberOfStaves % 4 == 0) ? theta * (iStave + 0.5) : theta * iStave) + mPhiOffset * TMath::DegToRad();
    double phiDeg = phi * TMath::RadToDeg();
    TGeoRotation* rot = new TGeoRotation("rot", phiDeg + 90 + mTiltAngle, 0, 0);
    trans->SetRotation(rot);
    // float trueRadius = (mLayerNumber == 3 || mLayerNumber == 4) ? (iStave % 2 == 0 ? mInnerRadius : mInnerRadius + mStaggerOffset) : mInnerRadius;
    float trueRadius = (mLayerNumber == 3 || mLayerNumber == 4) ? (iStave % 2 == mRInnRow ? avgRadiusInner : avgRadiusOuter) : avgRadiusInner;
    trans->SetTranslation(trueRadius * std::cos(phi), trueRadius * std::sin(phi), 0);
    LOGP(debug, "Inserting {} in {} ", staveVol->GetName(), layerVol->GetName());
    layerVol->AddNode(staveVol, iStave, trans);
  }

  LOGP(debug, "Inserting {} in {} ", layerVol->GetName(), motherVolume->GetName());
  motherVolume->AddNode(layerVol, 1, nullptr);
}

std::pair<float, float> TRKMLLayer::getBoundingRadii(double staveWidth) const
{
  // Get the baseline RMin from the base class
  auto [defaultRadiusMin, defaultRadiusMax] = TRKSegmentedLayer::getBoundingRadii(staveWidth);

  // If we are not in the staggered layers, return the baseline values
  if (mLayerNumber != 3 && mLayerNumber != 4) {
    return {defaultRadiusMin, defaultRadiusMax};
  }

  /*// For staggered layers, we must recalculate RMax based on the outer shifted row
  const float avgRadiusInner = 0.5 * (mInnerRadius + mOuterRadius);
  const float avgRadiusOuter = avgRadiusInner + mStaggerOffset;

  const float staveSizeX = staveWidth;
  const float staveSizeY = mOuterRadius - mInnerRadius;

  const float deltaForTiltOuter = 0.5 * (std::sin(TMath::DegToRad() * mTiltAngle) * staveSizeX + std::cos(TMath::DegToRad() * mTiltAngle) * staveSizeY);

  const float radiusMax = std::sqrt(avgRadiusOuter * avgRadiusOuter + 0.25 * staveSizeX * staveSizeX + 0.25 * staveSizeY * staveSizeY + avgRadiusOuter * 2. * deltaForTiltOuter);*/

  const float avgRadiusInner = 0.5 * (mInnerRadius + mOuterRadius);
  const float avgRadiusStaggered = avgRadiusInner + mStaggerOffset;

  const float staveSizeX = staveWidth;
  const float staveSizeY = mOuterRadius - mInnerRadius;
  const float alpha = TMath::DegToRad() * std::abs(mTiltAngle);

  const float precisionMargin = 0.05f;

  // If the layer is NOT flipped (e.g., Layer 4), the stagger goes outwards
  // Therefore, we must recalculate only the maximum radius based on the outer shifted row
  if (!mIsFlipped) {
    float u_max = avgRadiusStaggered * std::sin(alpha) + staveSizeX / 2.0;
    float v_max = avgRadiusStaggered * std::cos(alpha) + staveSizeY / 2.0;
    float radiusMax = std::sqrt(u_max * u_max + v_max * v_max);

    return {defaultRadiusMin, radiusMax + precisionMargin};
  }
  // If the layer IS flipped (e.g., Layer 3), the stagger goes inwards
  // Therefore, we must recalculate only the minimum radius based on the inner shifted row
  else {
    double perpDistance = avgRadiusStaggered * std::cos(alpha) - staveSizeY / 2.0;
    double projDistance = avgRadiusStaggered * std::sin(alpha);
    double newRadiusMin;

    if (projDistance <= staveSizeX / 2.0) {
      newRadiusMin = perpDistance;
    } else {
      double u_min = projDistance - staveSizeX / 2.0;
      newRadiusMin = std::sqrt(u_min * u_min + perpDistance * perpDistance);
    }

    return {newRadiusMin - precisionMargin, defaultRadiusMax};
  }
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

TRKOTLayer::TRKOTLayer(int layerNumber, std::string layerName, float rInn, float tiltAngle, int numberOfStaves, int numberOfModules, float thickOrX2X0, MatBudgetParamMode mode)
  : TRKSegmentedLayer(layerNumber, layerName, rInn, tiltAngle, numberOfStaves, numberOfModules, thickOrX2X0, mode)
{
}

TGeoVolume* TRKOTLayer::createHalfStave()
{
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string halfStaveName = GeometryTGeo::getTRKHalfStavePattern() + std::to_string(mLayerNumber);
  float lengthHalfBarrel = mLength / 2;
  TGeoShape* halfStave = new TGeoBBox(sHalfStaveWidth / 2, mChipThickness / 2, lengthHalfBarrel / 2);
  TGeoVolume* halfStaveVol = new TGeoVolume(halfStaveName.c_str(), halfStave, medSi);
  halfStaveVol->SetLineColor(kYellow);

  int nModulesPerHalfBarrel = mNumberOfModules / 2;
  for (int iModule = 0; iModule < nModulesPerHalfBarrel; iModule++) {
    double zPos = -0.5 * nModulesPerHalfBarrel * sModuleLength + (iModule + 0.5) * sModuleLength;
    TGeoCombiTrans* trans = new TGeoCombiTrans();
    trans->SetTranslation(0, 0, zPos);
    halfStaveVol->AddNode(createModule(), iModule, trans);
  }

  return halfStaveVol;
}

TGeoVolume* TRKOTLayer::createStave()
{
  std::string staveName = GeometryTGeo::getTRKStavePattern() + std::to_string(mLayerNumber);
  TGeoVolume* staveVol = new TGeoVolumeAssembly(staveName.c_str());

  TGeoCombiTrans* transLeft = new TGeoCombiTrans();
  transLeft->SetTranslation(-(sHalfStaveWidth - sInStaveOverlap) / 2, 0, 0);
  staveVol->AddNode(createHalfStave(), 0, transLeft);

  TGeoCombiTrans* transRight = new TGeoCombiTrans();
  transRight->SetTranslation((sHalfStaveWidth - sInStaveOverlap) / 2, 0.2, 0);
  staveVol->AddNode(createHalfStave(), 1, transRight);

  return staveVol;
}

void TRKOTLayer::createLayer(TGeoVolume* motherVolume)
{
  auto [rMin, rMax] = getBoundingRadii(sStaveWidth);

  TGeoMedium* medAir = gGeoManager->GetMedium("TRK_AIR$");
  TGeoTube* layer = new TGeoTube(rMin, rMax, (mLength + sGapBetweenOuterTrackerBarrelHalves) / 2);
  TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
  layerVol->SetLineColor(kYellow);

  int nStavesHalfBarrel = (int)std::ceil(mInnerRadius * 2 * TMath::Pi() / sStaveWidth);
  nStavesHalfBarrel += nStavesHalfBarrel % 2;

  const double avgRadius = 0.5 * (mInnerRadius + mOuterRadius);
  const double theta = 2. * TMath::Pi() / nStavesHalfBarrel;
  const float lengthHalfBarrel = mLength / 2;
  const int nStaves = nStavesHalfBarrel * 2;
  LOGP(info, "Creating OT layer {} with two half-barrels of {} staves each", mLayerNumber, nStavesHalfBarrel);

  for (int iStave = 0; iStave < nStaves; iStave++) {
    int whichHalfBarrel = iStave / nStavesHalfBarrel;
    double phi = theta * iStave;
    TGeoRotation* rot = new TGeoRotation("rot");
    if (whichHalfBarrel == 1) {
      rot->RotateY(180.);
    }
    rot->RotateZ(phi * TMath::RadToDeg() + 90 + (whichHalfBarrel == 0 ? +1 : -1) * mTiltAngle);
    double zPos = (whichHalfBarrel == 0 ? -1 : 1) * (0.5 * lengthHalfBarrel + sGapBetweenOuterTrackerBarrelHalves / 2);
    TGeoCombiTrans* trans = new TGeoCombiTrans();
    trans->SetRotation(rot);
    trans->SetTranslation(avgRadius * std::cos(phi), avgRadius * std::sin(phi), zPos);
    layerVol->AddNode(createStave(), iStave, trans);
  }

  motherVolume->AddNode(layerVol, 1, nullptr);
}

std::pair<float, float> TRKOTLayer::getBoundingRadii(double staveWidth) const
{
  auto [radiusMin, radiusMax] = TRKSegmentedLayer::getBoundingRadii(staveWidth);
  return {radiusMin - 0.201f, radiusMax};
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

namespace
{
// Inner structure of the simplified-realistic OT parts; their outer dimensions are in constants::OT.
using constants::mm;
constexpr double tol{1 * constants::mu}; // clearance between touching parts
namespace solder                         // SAC305 joints of the SMD parts, on the FPC surface
{
constexpr double capJointLength{0.25 * mm}; // phi-extent, beyond each end of a 0402
constexpr double capJointThickness{0.15 * mm};
constexpr double smallCapJointLength{0.15 * mm}; // the same for a 0201
constexpr double smallCapJointThickness{0.15 * mm};
constexpr double pinJointWidth{0.22 * mm}; // one per connector tail: the land, with the metal of a 0.12 mm paste print
constexpr double pinJointLength{0.6 * mm};
constexpr double pinJointThickness{0.055 * mm};
constexpr double tabJointWidth{0.85 * mm}; // one per connector metal fitting
constexpr double tabJointLength{1.25 * mm};
constexpr double tabJointThickness{0.04 * mm};
} // namespace solder
constexpr double connectorHalfLength{constants::OT::connector::length / 2 + std::max(solder::pinJointLength, solder::tabJointLength)};
constexpr double strutThickness{0.7 * mm}; // space-frame struts, normal to their face

std::string partName(const std::string& pattern, int layer, const std::string& tag)
{
  return pattern + std::to_string(layer) + tag;
}

TGeoVolume* makeBox(const std::string& name, double dx, double dy, double dz, const char* medium, int color)
{
  TGeoVolume* vol = new TGeoVolume(name.c_str(), new TGeoBBox(dx / 2, dy / 2, dz / 2), gGeoManager->GetMedium(medium));
  vol->SetLineColor(color);
  return vol;
}
} // namespace

TRKOTLayerRealistic::TRKOTLayerRealistic(int layerNumber, std::string layerName, float rInn, float tiltAngle, int numberOfStaves, int numberOfModules, float thickOrX2X0, MatBudgetParamMode mode)
  : TRKSegmentedLayer(layerNumber, layerName, rInn, tiltAngle, numberOfStaves, numberOfModules, thickOrX2X0, mode)
{
  // Outermost layer is flipped: cooling pipe and support rings on the inner side.
  if (mLayerNumber == constants::ML::nLayers + 2) {
    mIsFlipped = true;
  }
}

TGeoVolume* TRKOTLayerRealistic::createChip()
{
  TGeoMedium* medSi = gGeoManager->GetMedium("TRK_SILICON$");
  std::string chipName = GeometryTGeo::getTRKChipPattern() + std::to_string(mLayerNumber);
  TGeoShape* chip = new TGeoBBox(sChipWidth / 2, constants::OT::sensorThickness / 2, sChipLength / 2);
  TGeoVolume* chipVol = new TGeoVolume(chipName.c_str(), chip, medSi);
  chipVol->SetLineColor(kYellow);

  // Active sensor and passive read-out edge tile the chip width.
  chipVol->AddNode(createSensor(), 1, new TGeoTranslation(-sDeadzoneWidth / 2, 0, 0));
  chipVol->AddNode(createDeadzone(), 1, new TGeoTranslation((sChipWidth - sDeadzoneWidth) / 2, 0, 0));
  return chipVol;
}

TGeoVolume* TRKOTLayerRealistic::createFPC()
{
  TGeoMedium* med = gGeoManager->GetMedium("TRK_FPC$");
  TGeoShape* shape = new TGeoBBox(constants::OT::fpc::width / 2, constants::OT::fpc::thickness / 2, constants::OT::fpc::length / 2);
  TGeoVolume* vol = new TGeoVolume((GeometryTGeo::getTRKModulePattern() + std::to_string(mLayerNumber) + "_FPC").c_str(), shape, med);
  vol->SetLineColor(kOrange);
  return vol;
}

TGeoVolume* TRKOTLayerRealistic::getColdPlate()
{
  if (mColdPlateVol) {
    return mColdPlateVol;
  }
  // A rim, a rib along z between the chip columns and three cross ribs (under the lugs and at the
  // centre), leaving eight windows; the ribs sit in an air box: one physical volume per module.
  namespace cp = constants::OT::coldPlate;
  constexpr double rimWidth{4.0 * mm}, centreRibWidth{8.0 * mm}, lugRibWidth{9.0 * mm}, midRibWidth{6.0 * mm};
  const std::string name = partName(GeometryTGeo::getTRKModulePattern(), mLayerNumber, "_ColdPlate");
  mColdPlateVol = makeBox(name, cp::width, cp::thickness, cp::length, "TRK_AIR$", kGray);
  auto rib = [&](const char* tag, double width, double length) {
    return makeBox(name + tag, width, cp::thickness, length, "TRK_CARBONFIBER$", kGray + 2);
  };
  const double segWidth = cp::width / 2 - rimWidth - centreRibWidth / 2; // cross ribs, between rim and centre rib
  const double xSeg = centreRibWidth / 2 + segWidth / 2;
  const double zRim = cp::length / 2 - rimWidth / 2;
  const double zLug = constants::OT::lug::zOffset;
  TGeoVolume* rimLong = rib("RimLong", rimWidth, cp::length);
  TGeoVolume* rimEnd = rib("RimEnd", segWidth, rimWidth);
  TGeoVolume* lugRib = rib("LugRib", segWidth, lugRibWidth);
  TGeoVolume* midRib = rib("MidRib", segWidth, midRibWidth);
  mColdPlateVol->AddNode(rib("CentreRib", centreRibWidth, cp::length), 0, nullptr);
  for (int i = 0; i < 2; i++) {
    const double s = i ? 1. : -1.;
    mColdPlateVol->AddNode(rimLong, i, new TGeoTranslation(s * (cp::width - rimWidth) / 2, 0, 0));
    mColdPlateVol->AddNode(rimEnd, i, new TGeoTranslation(s * xSeg, 0, -zRim));
    mColdPlateVol->AddNode(rimEnd, i + 2, new TGeoTranslation(s * xSeg, 0, +zRim));
    mColdPlateVol->AddNode(lugRib, i, new TGeoTranslation(s * xSeg, 0, -zLug));
    mColdPlateVol->AddNode(lugRib, i + 2, new TGeoTranslation(s * xSeg, 0, +zLug));
    mColdPlateVol->AddNode(midRib, i, new TGeoTranslation(s * xSeg, 0, 0));
  }
  return mColdPlateVol;
}

double TRKOTLayerRealistic::getRowHalfLength() const
{
  const int nModulesPerRow = mNumberOfModules / 2;
  return (nModulesPerRow * constants::OT::fpc::length + (nModulesPerRow - 1) * constants::OT::interModuleGap) / 2;
}

double TRKOTLayerRealistic::getPipeTrim() const
{
  // The mid-rapidity ring sits across the space frame, between the z = 0 wall and the pipe.
  const double wallThickness = TRKBaseParam::Instance().otBarrelWallThickness;
  const double pipeStart = wallThickness + 2 * constants::OT::supportRing::zClearance + constants::OT::supportRing::zWidth;
  return std::max(0., pipeStart - constants::OT::barrelHalvesZGap / 2);
}

double TRKOTLayerRealistic::getPipeStart() const
{
  // Flush with the outer face of the mid-rapidity end piece, just past the support ring.
  return -getRowHalfLength() + getPipeTrim();
}

double TRKOTLayerRealistic::getPipeEnd() const
{
  // Through the outer end piece and on over the end-of-stave card, up to the support ring there.
  return getRowHalfLength() + constants::OT::eosCard::zGap + constants::OT::eosCard::length / 2 -
         constants::OT::supportRing::zWidth / 2 - constants::OT::supportRing::zClearance;
}

double TRKOTLayerRealistic::getChordLocalY() const
{
  // Behind the nearer row (row 1, at +rowRadialStagger).
  return constants::OT::rowRadialStagger + constants::OT::sensorThickness / 2 + constants::OT::spaceFrame::chipToChord;
}

double TRKOTLayerRealistic::getPipeLocalY() const
{
  // The apex member, just inside the struts of both inclined faces.
  return getChordLocalY() + constants::OT::spaceFrame::height - constants::OT::spaceFrame::chordROuter -
         constants::OT::coolingPipe::rOuter - tol;
}

double TRKOTLayerRealistic::getRingLocalY() const
{
  return getChordLocalY() + constants::OT::spaceFrame::height / 2; // half-way between chords and apex
}

double TRKOTLayerRealistic::getSupportReach() const
{
  const double endPieceReach = getChordLocalY() + constants::OT::endPiece::bottomOffset;
  const double pipeReach = getPipeLocalY() + constants::OT::coolingPipe::rOuter;
  const double ringReach = getRingLocalY() + constants::OT::supportRing::radialHeight / 2;
  return std::max({endPieceReach, pipeReach, ringReach});
}

TGeoVolume* TRKOTLayerRealistic::createSupportRing(double rMin, double rMax, double phi1, double phi2, int id)
{
  // Hollow rectangular-section half-ring, open at the two azimuthal ends.
  TGeoMedium* med = gGeoManager->GetMedium("TRK_CARBONFIBER$");
  const double t = constants::OT::supportRing::wallThickness;
  const double dz = constants::OT::supportRing::zWidth / 2;
  const std::string base = GeometryTGeo::getTRKLayerPattern() + std::to_string(mLayerNumber) + "_SupportRing" + std::to_string(id);
  new TGeoTubeSeg((base + "_outsh").c_str(), rMin, rMax, dz, phi1, phi2);
  new TGeoTubeSeg((base + "_insh").c_str(), rMin + t, rMax - t, dz - t, phi1, phi2);
  TGeoShape* shape = new TGeoCompositeShape((base + "sh").c_str(), (base + "_outsh-" + base + "_insh").c_str());
  TGeoVolume* vol = new TGeoVolume(base.c_str(), shape, med);
  vol->SetLineColor(kGray + 2);
  return vol;
}

TGeoVolume* TRKOTLayerRealistic::createCoolingPipe()
{
  TGeoMedium* med = gGeoManager->GetMedium("TRK_CARBONFIBER$");
  TGeoShape* tube = new TGeoTube(constants::OT::coolingPipe::rInner, constants::OT::coolingPipe::rOuter,
                                 (getPipeEnd() - getPipeStart()) / 2);
  TGeoVolume* vol = new TGeoVolume((GeometryTGeo::getTRKStavePattern() + std::to_string(mLayerNumber) + "_CoolingPipe").c_str(), tube, med);
  vol->SetLineColor(kBlue + 2);
  return vol;
}

TGeoVolume* TRKOTLayerRealistic::createEndOfStaveCard()
{
  // Two lanes side by side, each with two stave connectors (primary on top, redundant below), two
  // lpGBTs, a VTRx+, a converter cell under a shield can and its passives; service connectors on the
  // far edge. Card frame: x along phi, +y the top side, z along the beam, z positions from the stave edge.
  namespace eos = constants::OT::eosCard;
  constexpr double laneX[2] = {-20.0 * mm, 20.0 * mm};
  constexpr double zStaveConnector{3.6 * mm};
  constexpr double lpgbtSize{9.0 * mm}, lpgbtThickness{1.0 * mm}, lpgbtZ{25.0 * mm}; // BGA, 1.5 % x/X0 (design study)
  constexpr double lpgbtX[2] = {-10.0 * mm, 8.4 * mm};
  // VTRx+ with its receptacle, smeared into a box with the 2.5 % x/X0 of the design study
  constexpr double vtrxWidth{10.0 * mm}, vtrxLength{20.0 * mm}, vtrxThickness{1.63 * mm}, vtrxTop{2.5 * mm}, vtrxX{8.6 * mm}, vtrxZ{41.6 * mm};
  // bPOL12V cell under a tin-plated copper can, 4 mm high since the PCB air-core coil is flat (the wire coil design has 7.3 mm)
  constexpr double canSize{20.0 * mm}, canHeight{4.0 * mm}, canWall{0.3 * mm}, cellZ{64.0 * mm};
  constexpr double qfnSize{5.0 * mm}, qfnThickness{0.9 * mm}, cellPassiveThickness{0.193 * mm};
  constexpr double coilSize{14.0 * mm}, coilBoardThickness{1.0 * mm}, coilCuThickness{0.168 * mm}; // windings: 4 x 70 um at 60 %
  static_assert(coilSize + qfnSize + 0.2 * mm < canSize - 2 * canWall, "PCB coil and converter must fit side by side under the can");
  constexpr double lanePassiveWidth{36.0 * mm}, lanePassiveThickness{0.025 * mm}, lanePassiveZ[2] = {8.0 * mm, 50.0 * mm};
  constexpr double serviceWidth[4] = {7.6 * mm, 13.6 * mm, 13.6 * mm, 16.6 * mm}; // Molex Pico-Lock
  constexpr double serviceX[4] = {-30.0 * mm, -12.0 * mm, 8.0 * mm, 28.0 * mm};
  constexpr double serviceLength{5.6 * mm}, serviceHeight{1.5 * mm}, serviceZ{93.0 * mm};

  const std::string base = partName(GeometryTGeo::getTRKStavePattern(), mLayerNumber, "_EOS");
  TGeoVolume* cardVol = new TGeoVolumeAssembly(base.c_str());
  auto zCard = [](double zFromEdge) { return -eos::length / 2 + zFromEdge; };
  const double yTop = eos::thickness / 2;

  // Board: FR-4 with the copper layers. The copper per layer is configurable; it displaces FR-4
  // inside the fixed board envelope, so it is the knob for x/X0 scans.
  TGeoVolume* boardVol = makeBox(base + "Card", eos::width, eos::thickness, eos::length, "TRK_FR4$", kGreen + 3);
  const double cuThickness = TRKBaseParam::Instance().otEosCardCuThickness;
  const int nPlanes = eos::nCopperLayers;
  if (cuThickness * nPlanes >= eos::thickness) {
    LOGP(fatal, "TRKBase.otEosCardCuThickness = {} cm x {} planes does not fit in the {} cm end-of-stave card",
         cuThickness, nPlanes, eos::thickness);
  }
  TGeoVolume* planeVol = makeBox(base + "Card_Cu", eos::width, cuThickness, eos::length, "TRK_COPPER$", kOrange + 7);
  const double span = eos::thickness - cuThickness; // evenly spaced, the outermost two flush with the surfaces
  for (int iPlane = 0; iPlane < nPlanes; iPlane++) {
    boardVol->AddNode(planeVol, iPlane, new TGeoTranslation(0, (nPlanes > 1) ? -span / 2 + iPlane * span / (nPlanes - 1) : 0., 0));
  }
  cardVol->AddNode(boardVol, 0, nullptr);

  // Converter cell: an air box the size of the can, holding the can (lid and walls), the capacitors of
  // the cell (a BaTiO3 sheet) and on it, side by side, the PCB coil (FR-4 with copper) and the bPOL12V.
  const double inner = canSize - 2 * canWall;
  const double wallHeight = canHeight - canWall;
  const double yBottom = -canHeight / 2;
  TGeoVolume* cell = makeBox(base + "Cell", canSize, canHeight, canSize, "TRK_AIR$", kGray);
  cell->AddNode(makeBox(base + "CanLid", canSize, canWall, canSize, "TRK_COPPER$", kGray + 1), 0, new TGeoTranslation(0, canHeight / 2 - canWall / 2, 0));
  TGeoVolume* wallZ = makeBox(base + "CanWall", canSize, wallHeight, canWall, "TRK_COPPER$", kGray + 1);
  TGeoVolume* wallX = makeBox(base + "CanWallSide", canWall, wallHeight, inner, "TRK_COPPER$", kGray + 1);
  for (int i = 0; i < 2; i++) {
    const double s = i ? 1. : -1.;
    cell->AddNode(wallZ, i, new TGeoTranslation(0, yBottom + wallHeight / 2, s * (canSize - canWall) / 2));
    cell->AddNode(wallX, i, new TGeoTranslation(s * (canSize - canWall) / 2, yBottom + wallHeight / 2, 0));
  }
  cell->AddNode(makeBox(base + "Passives", inner, cellPassiveThickness, inner, "TRK_BATIO3$", kCyan), 0,
                new TGeoTranslation(0, yBottom + cellPassiveThickness / 2, 0));
  const double yOnSheet = yBottom + cellPassiveThickness + tol;
  TGeoVolume* coil = makeBox(base + "Coil", coilSize, coilBoardThickness, coilSize, "TRK_FR4$", kGreen + 2);
  coil->AddNode(makeBox(base + "CoilCu", coilSize, coilCuThickness, coilSize, "TRK_COPPER$", kOrange + 7), 0, nullptr);
  cell->AddNode(coil, 0, new TGeoTranslation(-inner / 2 + coilSize / 2 + 0.1 * mm, yOnSheet + coilBoardThickness / 2, 0));
  cell->AddNode(makeBox(base + "Converter", qfnSize, qfnThickness, qfnSize, "TRK_PACKAGE$", kGray + 3), 0,
                new TGeoTranslation(inner / 2 - qfnSize / 2 - 0.1 * mm, yOnSheet + qfnThickness / 2, 0));

  // Per lane; the connectors are the module ones, the top ones turned over so their joints face the board.
  TGeoVolume* conn = getConnector();
  TGeoVolume* lpgbt = makeBox(base + "LpGBT", lpgbtSize, lpgbtThickness, lpgbtSize, "TRK_PACKAGE$", kGray + 3);
  TGeoVolume* vtrx = makeBox(base + "VTRx", vtrxWidth, vtrxThickness, vtrxLength, "TRK_PACKAGE$", kGreen + 1);
  TGeoVolume* lanePassives = makeBox(base + "LanePassives", lanePassiveWidth, lanePassiveThickness, lanePassiveZ[1] - lanePassiveZ[0], "TRK_BATIO3$", kCyan);
  const double yConn = yTop + constants::OT::connector::thickness / 2 + tol;
  for (int lane = 0; lane < 2; lane++) {
    const double x = laneX[lane];
    TGeoRotation* over = new TGeoRotation();
    over->RotateZ(180.);
    cardVol->AddNode(conn, 2 * lane, new TGeoCombiTrans(x, +yConn, zCard(zStaveConnector), over));
    cardVol->AddNode(conn, 2 * lane + 1, new TGeoTranslation(x, -yConn, zCard(zStaveConnector)));
    for (int i = 0; i < 2; i++) {
      cardVol->AddNode(lpgbt, 2 * lane + i, new TGeoTranslation(x + lpgbtX[i], yTop + lpgbtThickness / 2 + tol, zCard(lpgbtZ)));
    }
    cardVol->AddNode(vtrx, lane, new TGeoTranslation(x + vtrxX, yTop + vtrxTop - vtrxThickness / 2, zCard(vtrxZ)));
    cardVol->AddNode(cell, lane, new TGeoTranslation(x, yTop + canHeight / 2 + tol, zCard(cellZ)));
    cardVol->AddNode(lanePassives, lane, new TGeoTranslation(x, -yTop - lanePassiveThickness / 2 - tol, zCard((lanePassiveZ[0] + lanePassiveZ[1]) / 2)));
  }
  for (int i = 0; i < 4; i++) {
    TGeoVolume* v = makeBox(base + "ServiceConn" + std::to_string(i), serviceWidth[i], serviceHeight, serviceLength, "TRK_CONNECTOR$", kBlue);
    cardVol->AddNode(v, 0, new TGeoTranslation(serviceX[i], yTop + serviceHeight / 2 + tol, zCard(serviceZ)));
  }
  return cardVol;
}

TGeoVolume* TRKOTLayerRealistic::makeCapacitor(const std::string& tag, double width, double length, double thickness,
                                               double jointLength, double jointThickness)
{
  // Ceramic body with a solder joint beyond each end on its FPC face (+y), in an air box: one
  // physical volume per capacitor.
  const std::string name = partName(GeometryTGeo::getTRKModulePattern(), mLayerNumber, "_" + tag);
  TGeoVolume* vol = makeBox(name, width + 2 * jointLength, thickness, length, "TRK_AIR$", kGray);
  vol->AddNode(makeBox(name + "Body", width, thickness, length, "TRK_BATIO3$", kCyan), 0, nullptr);
  TGeoVolume* joint = makeBox(name + "Solder", jointLength, jointThickness, length, "TRK_SOLDER$", kGray + 1);
  for (int i = 0; i < 2; i++) {
    vol->AddNode(joint, i, new TGeoTranslation((i ? 1 : -1) * (width + jointLength) / 2, (thickness - jointThickness) / 2, 0));
  }
  return vol;
}

TGeoVolume* TRKOTLayerRealistic::getCapacitor()
{
  if (!mCapacitorVol) {
    namespace cap = constants::OT::capacitor;
    mCapacitorVol = makeCapacitor("Cap", cap::width, cap::length, cap::thickness, solder::capJointLength, solder::capJointThickness);
  }
  return mCapacitorVol;
}

TGeoVolume* TRKOTLayerRealistic::getSmallCapacitorRow()
{
  if (!mSmallCapacitorRowVol) {
    // The 0201s of one chip, a row along z, in an air box: one physical volume per row.
    namespace cap = constants::OT::smallCapacitor;
    constexpr double pitch{1.8 * mm};
    TGeoVolume* capVol = makeCapacitor("SmallCap", cap::width, cap::length, cap::thickness, solder::smallCapJointLength, solder::smallCapJointThickness);
    mSmallCapacitorRowVol = makeBox(partName(GeometryTGeo::getTRKModulePattern(), mLayerNumber, "_SmallCapRow"), cap::width + 2 * solder::smallCapJointLength,
                                    cap::thickness, (cap::perChip - 1) * pitch + cap::length, "TRK_AIR$", kGray);
    for (int iCap = 0; iCap < cap::perChip; iCap++) {
      mSmallCapacitorRowVol->AddNode(capVol, iCap, new TGeoTranslation(0, 0, (iCap - 0.5 * (cap::perChip - 1)) * pitch));
    }
  }
  return mSmallCapacitorRowVol;
}

TGeoVolume* TRKOTLayerRealistic::getConnector()
{
  if (mConnectorVol) {
    return mConnectorVol;
  }
  // Envelope of the connector (PPS insulator, phosphor bronze contacts, metal fittings) filled with
  // their mixture, with a solder joint per tail (60 on each long side, staggered by half the pitch)
  // and per metal fitting on its FPC face (+y), in an air box: one physical volume per connector.
  namespace con = constants::OT::connector;
  constexpr int nPinsPerSide{60};
  constexpr double pinPitch{0.4 * mm};
  const std::string name = partName(GeometryTGeo::getTRKModulePattern(), mLayerNumber, "_Connector");
  mConnectorVol = makeBox(name, con::width, con::thickness, 2 * connectorHalfLength, "TRK_AIR$", kGray);
  mConnectorVol->AddNode(makeBox(name + "Body", con::width, con::thickness, con::length, "TRK_CONNECTOR$", kBlue), 0, nullptr);
  TGeoVolume* pin = makeBox(name + "PinSolder", solder::pinJointWidth, solder::pinJointThickness, solder::pinJointLength, "TRK_SOLDER$", kGray + 1);
  TGeoVolume* tab = makeBox(name + "TabSolder", solder::tabJointWidth, solder::tabJointThickness, solder::tabJointLength, "TRK_SOLDER$", kGray + 1);
  for (int i = 0; i < 2; i++) {
    const double s = i ? 1. : -1.;
    for (int iPin = 0; iPin < nPinsPerSide; iPin++) {
      const double x = (iPin - 0.5 * (nPinsPerSide - 1) + 0.25 * s) * pinPitch;
      mConnectorVol->AddNode(pin, i * nPinsPerSide + iPin, new TGeoTranslation(x, (con::thickness - solder::pinJointThickness) / 2, s * (con::length + solder::pinJointLength) / 2));
    }
    mConnectorVol->AddNode(tab, i, new TGeoTranslation(s * (con::width - solder::tabJointWidth) / 2, (con::thickness - solder::tabJointThickness) / 2, -(con::length + solder::tabJointLength) / 2));
  }
  return mConnectorVol;
}

TGeoVolume* TRKOTLayerRealistic::getLug()
{
  if (!mLugVol) {
    // A base glued on the cold plate and an upright, thinned in z to keep the CAD volume (177 mm3), in an air box.
    constexpr double baseWidth{8.0 * mm}, baseLength{8.0 * mm}, baseThickness{1.0 * mm}, uprightLength{2.88 * mm};
    constexpr double height = constants::OT::lug::height;
    const std::string name = partName(GeometryTGeo::getTRKModulePattern(), mLayerNumber, "_Lug");
    mLugVol = makeBox(name, baseWidth, height, baseLength, "TRK_AIR$", kGray);
    mLugVol->AddNode(makeBox(name + "Base", baseWidth, baseThickness, baseLength, "TRK_PEEK$", kGreen + 2), 0, new TGeoTranslation(0, (baseThickness - height) / 2, 0));
    mLugVol->AddNode(makeBox(name + "Upright", baseWidth, height - baseThickness, uprightLength, "TRK_PEEK$", kGreen + 2), 0, new TGeoTranslation(0, baseThickness / 2, 0));
  }
  return mLugVol;
}

TGeoVolume* TRKOTLayerRealistic::getHolder()
{
  if (mHolderVol) {
    return mHolderVol;
  }
  // In stave-local coordinates: a base bar on the module-side struts of the space frame and, under
  // each row, a clamp block up to that row's lugs. In the CAD the block wraps around the lug, pinned
  // to it; here it stops at the lug and is widened so that the holder keeps its CAD volume.
  namespace hol = constants::OT::holder;
  constexpr double volume{1.205};          // cm3
  constexpr double blockCentre{16.0 * mm}; // |phi| of the block under each row
  const std::string name = partName(GeometryTGeo::getTRKStavePattern(), mLayerNumber, "_Holder");
  mHolderVol = new TGeoVolumeAssembly(name.c_str());
  const double yBaseTop = getChordLocalY() - constants::OT::spaceFrame::chordROuter - strutThickness - 2 * tol;
  const double yBaseBot = yBaseTop - hol::baseThickness;
  mHolderVol->AddNode(makeBox(name + "Base", hol::width, hol::baseThickness, hol::length, "TRK_PEEK$", kGreen + 3), 0,
                      new TGeoTranslation(0, (yBaseTop + yBaseBot) / 2, 0));
  // Row 0 sits at -phi and local r = 0, row 1 at +phi and r = rowRadialStagger (see createStave).
  const double lugTop = constants::OT::sensorThickness / 2 + constants::OT::coldPlate::thickness + constants::OT::lug::height + 2 * tol;
  const double h[2] = {yBaseBot - lugTop, yBaseBot - lugTop - constants::OT::rowRadialStagger};
  const double blockWidth = (volume - hol::width * hol::baseThickness * hol::length) / (hol::length * (h[0] + h[1]));
  if (h[1] <= 0 || blockWidth <= 0 || blockCentre + blockWidth / 2 > hol::width / 2) {
    LOGP(fatal, "OT layer {}: the holder blocks do not fit between the lugs and the holder base", mLayerNumber);
  }
  for (int iRow = 0; iRow < 2; iRow++) {
    mHolderVol->AddNode(makeBox(name + "Block" + std::to_string(iRow), blockWidth, h[iRow], hol::length, "TRK_PEEK$", kGreen + 3), 0,
                        new TGeoTranslation((iRow ? 1 : -1) * blockCentre, yBaseBot - h[iRow] / 2, 0));
  }
  return mHolderVol;
}

TGeoVolume* TRKOTLayerRealistic::getSpaceFrame()
{
  if (mSpaceFrameVol) {
    return mSpaceFrameVol;
  }
  // Triangular truss in stave-local coordinates: two chords on the module side, the cooling pipe as
  // the apex member. Each face carries a zig-zag of struts with nodes every half period, alternating
  // between the corners and the apex (the module-side face meets on its centre line). Module-side
  // struts lie on the chords, the inclined ones outside them and end on the flanks of the pipe. All
  // stop short of the nodes so they do not overlap, and are widened to keep the CAD material per length.
  namespace sf = constants::OT::spaceFrame;
  constexpr double strutSection{0.617 * mm * mm}, strutHalfPeriod{18.6 * mm}, strutNodeCut{1.2 * mm};
  const std::string name = partName(GeometryTGeo::getTRKStavePattern(), mLayerNumber, "_SpaceFrame");
  mSpaceFrameVol = new TGeoVolumeAssembly(name.c_str());

  const double yC = getChordLocalY();
  const double b = sf::halfBase;
  const double side = std::hypot(b, sf::height);
  const double z0 = -getRowHalfLength() + getPipeTrim() + constants::OT::endPiece::length + tol;
  const double z1 = getRowHalfLength();

  TGeoVolume* chord = new TGeoVolume((name + "Chord").c_str(), new TGeoTube(sf::chordRInner, sf::chordROuter, (z1 - z0) / 2),
                                     gGeoManager->GetMedium("TRK_CARBONFIBER$"));
  chord->SetLineColor(kGray + 3);
  mSpaceFrameVol->AddNode(chord, 0, new TGeoTranslation(-b, yC, (z0 + z1) / 2));
  mSpaceFrameVol->AddNode(chord, 1, new TGeoTranslation(+b, yC, (z0 + z1) / 2));

  const int nHalf = std::max(1, (int)std::lround((z1 - z0) / strutHalfPeriod));
  const double halfPeriod = (z1 - z0) / nHalf;
  auto makeStrut = [&](const std::string& tag, double fullLength) {
    const double cutLength = fullLength - 2 * strutNodeCut;
    const double width = strutSection * fullLength / (cutLength * strutThickness);
    return makeBox(name + tag, width, strutThickness, cutLength, "TRK_CARBONFIBER$", kGray + 3);
  };
  // Inclined faces: strut mid-plane through the corner chord, outside it; at the apex the strut ends
  // where that plane is closest to the pipe axis, on the pipe flank.
  const double yP = getPipeLocalY();
  const double off = sf::chordROuter + strutThickness / 2 + tol;
  auto sideEnds = [&](int s, double* pt, double* pa) {
    const double n[2] = {s * sf::height / side, b / side};
    pt[0] = s * b + off * n[0];
    pt[1] = yC + off * n[1];
    const double d = pt[0] * n[0] + (pt[1] - yP) * n[1];
    pa[0] = d * n[0];
    pa[1] = yP + d * n[1];
  };
  double pt2[2], pa2[2];
  sideEnds(1, pt2, pa2);
  TGeoVolume* flatStrut = makeStrut("FlatStrut", std::hypot(b, halfPeriod));
  TGeoVolume* sideStrut = makeStrut("SideStrut", std::hypot(std::hypot(pa2[0] - pt2[0], pa2[1] - pt2[1]), halfPeriod));

  // Strut box: local z along the strut, local y along the face normal n, local x = n x axis.
  int copy = 0;
  auto place = [&](TGeoVolume* v, const double* p0, const double* p1, const double* n) {
    double a[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    const double len = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    for (double& c : a) {
      c /= len;
    }
    const double w[3] = {n[1] * a[2] - n[2] * a[1], n[2] * a[0] - n[0] * a[2], n[0] * a[1] - n[1] * a[0]};
    const double m[9] = {w[0], n[0], a[0], w[1], n[1], a[1], w[2], n[2], a[2]};
    TGeoRotation* rot = new TGeoRotation();
    rot->SetMatrix(m);
    mSpaceFrameVol->AddNode(v, copy++, new TGeoCombiTrans((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2, rot));
  };
  const double yFlat = yC - sf::chordROuter - strutThickness / 2 - tol; // module-side face, on the chords
  const double nFlat[3] = {0., 1., 0.};
  for (int k = 0; k < nHalf; k++) {
    // Even half periods run corner -> apex/centre in z, odd ones back.
    const double zCorner = z0 + (k % 2 == 0 ? k : k + 1) * halfPeriod;
    const double zOther = z0 + (k % 2 == 0 ? k + 1 : k) * halfPeriod;
    for (int s : {-1, 1}) {
      const double pc[3] = {s * b, yFlat, zCorner};
      const double pm[3] = {0., yFlat, zOther};
      place(flatStrut, pc, pm, nFlat);
      const double n[3] = {s * sf::height / side, b / side, 0.};
      double c[2], a[2];
      sideEnds(s, c, a);
      const double pt[3] = {c[0], c[1], zCorner};
      const double pa[3] = {a[0], a[1], zOther};
      place(sideStrut, pt, pa, n);
    }
  }
  return mSpaceFrameVol;
}

TGeoVolume* TRKOTLayerRealistic::getEndPiece()
{
  if (mEndPieceVol) {
    return mEndPieceVol;
  }
  // Triangular end plate on the frame side (+z) and a flange on the module side of it, both with a
  // passage for the cooling pipe. The plate is hollow: wallWidth of material along its outline,
  // solid around the chord ends and the pipe passage. Local origin at the centre of its z-extent.
  namespace ep = constants::OT::endPiece;
  constexpr double plateThickness{4.1 * mm}, flangeThickness{5.2 * mm}; // with these the CAD volume
  constexpr double wallWidth{3.0 * mm}, passageClearance{0.1 * mm};
  const std::string name = partName(GeometryTGeo::getTRKStavePattern(), mLayerNumber, "_EndPiece");
  mEndPieceVol = new TGeoVolumeAssembly(name.c_str());
  TGeoMedium* med = gGeoManager->GetMedium("TRK_PEEK$");

  const double yC = getChordLocalY();
  const double yP = getPipeLocalY();
  const double yTop = yC - ep::topOffset;
  const double yBot = yC + ep::bottomOffset;
  new TGeoTube((name + "_holesh").c_str(), 0., constants::OT::coolingPipe::rOuter + passageClearance, ep::length);
  auto xtru = [&](const std::string& shName, const double* x, const double* y, double halfZ) {
    auto* sh = new TGeoXtru(2);
    sh->SetName(shName.c_str());
    sh->DefinePolygon(6, x, y);
    sh->DefineSection(0, -halfZ);
    sh->DefineSection(1, +halfZ);
  };
  const double xs[6] = {-ep::halfWidth, -ep::halfWidth, -ep::bottomHalfWidth, ep::bottomHalfWidth, ep::halfWidth, ep::halfWidth};
  const double ys[6] = {yTop, yC, yBot, yBot, yC, yTop};
  xtru(name + "_platesh", xs, ys, plateThickness / 2);
  auto* plateHole = new TGeoTranslation((name + "_plateholepos").c_str(), 0., yP, 0.);
  plateHole->RegisterYourself();

  // Opening: the outline moved in by wallWidth, down to wallWidth above the pipe passage; xSide(y)
  // is the moved-in inclined side, which meets the moved-in vertical one at ySide.
  const double ex = ep::halfWidth - ep::bottomHalfWidth;
  const double el = std::hypot(ex, ep::bottomOffset);
  auto xSide = [&](double y) { return ep::halfWidth - (ex * (y - yC) + wallWidth * el) / ep::bottomOffset; };
  const double xIn = ep::halfWidth - wallWidth;
  const double yIn = yTop + wallWidth;
  const double ySide = yC + wallWidth * (ep::bottomOffset - el) / ex;
  const double yOut = yP - constants::OT::coolingPipe::rOuter - passageClearance - wallWidth;
  if (!(yIn < ySide && ySide < yOut && xSide(yOut) > 0)) {
    LOGP(fatal, "OT layer {}: no room for the opening of the end plate", mLayerNumber);
  }
  const double ox[6] = {-xIn, -xIn, -xSide(yOut), xSide(yOut), xIn, xIn};
  const double oy[6] = {yIn, ySide, yOut, yOut, ySide, yIn};
  xtru(name + "_opensh", ox, oy, plateThickness / 2 + passageClearance);
  new TGeoTube((name + "_bosssh").c_str(), 0., constants::OT::spaceFrame::chordROuter + wallWidth, plateThickness);
  // TGeoCompositeShape reads A-B-C as A-(B-C), hence the explicit parentheses:
  // ((plate - ((opening - bossL) - bossR)) - pipe passage).
  std::string bosses = name + "_opensh";
  for (int s : {-1, 1}) {
    const std::string pos = name + (s < 0 ? "_bossLpos" : "_bossRpos");
    (new TGeoTranslation(pos.c_str(), s * constants::OT::spaceFrame::halfBase, yC, 0.))->RegisterYourself();
    bosses = "(" + bosses + "-" + name + "_bosssh:" + pos + ")";
  }
  TGeoShape* plateShape = new TGeoCompositeShape((name + "_platecsh").c_str(),
                                                 ("(" + name + "_platesh-" + bosses + ")-" + name + "_holesh:" + name + "_plateholepos").c_str());
  TGeoVolume* plate = new TGeoVolume((name + "Plate").c_str(), plateShape, med);
  plate->SetLineColor(kGreen + 3);
  mEndPieceVol->AddNode(plate, 0, new TGeoTranslation(0, 0, ep::length / 2 - plateThickness / 2));

  const double flangeLength = ep::length - plateThickness;
  const double flangeMidY = yTop + flangeThickness / 2;
  new TGeoBBox((name + "_flangesh").c_str(), ep::halfWidth, flangeThickness / 2, flangeLength / 2);
  (new TGeoTranslation((name + "_flangeholepos").c_str(), 0., yP - flangeMidY, 0.))->RegisterYourself();
  TGeoShape* flangeShape = new TGeoCompositeShape((name + "_flangecsh").c_str(), (name + "_flangesh-" + name + "_holesh:" + name + "_flangeholepos").c_str());
  TGeoVolume* flange = new TGeoVolume((name + "Flange").c_str(), flangeShape, med);
  flange->SetLineColor(kGreen + 3);
  mEndPieceVol->AddNode(flange, 0, new TGeoTranslation(0, flangeMidY, -ep::length / 2 + flangeLength / 2));
  return mEndPieceVol;
}

TGeoVolume* TRKOTLayerRealistic::createModule()
{
  std::string modName = GeometryTGeo::getTRKModulePattern() + std::to_string(mLayerNumber);
  TGeoVolume* moduleVol = new TGeoVolumeAssembly(modName.c_str());

  // Flush component stack about the chip mid-plane (local r = 0).
  const double chipHalf = constants::OT::sensorThickness / 2;
  const double fpcMidY = -(chipHalf + constants::OT::fpc::thickness / 2);
  const double coldPlateMidY = +(chipHalf + constants::OT::coldPlate::thickness / 2);
  const double connMidY = -(chipHalf + constants::OT::fpc::thickness + constants::OT::connector::thickness / 2);
  const double capMidY = -(chipHalf + constants::OT::fpc::thickness + constants::OT::capacitor::thickness / 2);
  const double smallCapMidY = -(chipHalf + constants::OT::fpc::thickness + constants::OT::smallCapacitor::thickness / 2);
  const double lugY = chipHalf + constants::OT::coldPlate::thickness + constants::OT::lug::height / 2 + tol;

  // 8 chips: 2 phi columns x 4 z rows, on a uniform chip+gap pitch.
  const double pitchX = sChipWidth + constants::OT::interChipGap;
  const double pitchZ = sChipLength + constants::OT::interChipGap;
  const double chipX[2] = {-0.5 * pitchX, +0.5 * pitchX};
  const double chipZ[4] = {-1.5 * pitchZ, -0.5 * pitchZ, +0.5 * pitchZ, +1.5 * pitchZ};

  moduleVol->AddNode(getColdPlate(), 0, new TGeoTranslation(0, coldPlateMidY, 0));

  int chipCopy = 0;
  for (int iZ = 0; iZ < 4; iZ++) {
    for (int iX = 0; iX < 2; iX++) {
      TGeoCombiTrans* trans = new TGeoCombiTrans();
      trans->SetTranslation(chipX[iX], 0., chipZ[iZ]);
      if (iX == 0) { // inner column rotated so its dead zone faces the outer module edge
        TGeoRotation* rot = new TGeoRotation();
        rot->RotateY(180.);
        trans->SetRotation(rot);
      }
      moduleVol->AddNode(createChip(), chipCopy++, trans);
    }
  }

  moduleVol->AddNode(createFPC(), 0, new TGeoTranslation(0, fpcMidY, 0));
  // Connector centred in phi, between the capacitor rows of the two chips at +z.
  moduleVol->AddNode(getConnector(), 0, new TGeoTranslation(0, connMidY, constants::OT::fpc::length / 2 - constants::OT::connectorZDepth));

  // Per chip, four 0402 at the corners and a row of 0201 along the read-out edge, which faces the
  // outer module edge in both columns.
  constexpr double capX[4] = {-0.80, +0.80, -0.80, +0.80}; // [cm]
  constexpr double capZ[4] = {-0.95, -0.95, +0.95, +0.95};
  constexpr double smallCapInset{2.5 * mm}; // 0201 row from the read-out edge
  int capCopy = 0;
  for (int iZ = 0; iZ < 4; iZ++) {
    for (int iX = 0; iX < 2; iX++) {
      for (int iCap = 0; iCap < constants::OT::capacitor::perChip; iCap++) {
        moduleVol->AddNode(getCapacitor(), capCopy++, new TGeoTranslation(chipX[iX] + capX[iCap], capMidY, chipZ[iZ] + capZ[iCap]));
      }
      const double xRow = chipX[iX] + (iX ? 1. : -1.) * (sChipWidth / 2 - smallCapInset);
      moduleVol->AddNode(getSmallCapacitorRow(), 2 * iZ + iX, new TGeoTranslation(xRow, smallCapMidY, chipZ[iZ]));
    }
  }
  // Two lugs on the cold plate centre rib, over the cross ribs at the holders.
  for (int i = 0; i < 2; i++) {
    moduleVol->AddNode(getLug(), i, new TGeoTranslation(0, lugY, (i ? 1 : -1) * constants::OT::lug::zOffset));
  }
  return moduleVol;
}

TGeoVolume* TRKOTLayerRealistic::createHalfStave()
{
  std::string rowName = GeometryTGeo::getTRKHalfStavePattern() + std::to_string(mLayerNumber);
  TGeoVolume* rowVol = new TGeoVolumeAssembly(rowName.c_str());

  const int nModulesPerRow = mNumberOfModules / 2;
  const double moduleLength = constants::OT::fpc::length;
  const double step = moduleLength + constants::OT::interModuleGap;
  const double rowHalfLen = getRowHalfLength();

  for (int iModule = 0; iModule < nModulesPerRow; iModule++) {
    double zPos = -rowHalfLen + moduleLength / 2 + iModule * step;
    TGeoCombiTrans* trans = new TGeoCombiTrans();
    trans->SetTranslation(0, 0, zPos);
    rowVol->AddNode(createModule(), iModule, trans);
  }

  // FPC flaps: every module but the one at mid-rapidity continues its flex past its -z edge, under
  // the previous module just below its SMD parts, into that module's connector; the end-of-stave card
  // feeds the last module the same way. The part inside the connector is not modelled.
  namespace fl = constants::OT::flap;
  constexpr double clearance{0.05 * mm}; // to the SMD parts it runs under
  const double yFlap = -(constants::OT::sensorThickness / 2 + constants::OT::fpc::thickness +
                         std::max(constants::OT::capacitor::thickness, constants::OT::smallCapacitor::thickness) + clearance + fl::thickness / 2);
  const double zConnEnd = moduleLength / 2 - constants::OT::connectorZDepth + connectorHalfLength + tol; // in the module frame
  const double length[2] = {step - moduleLength / 2 - zConnEnd, constants::OT::eosCard::zGap - tol + moduleLength / 2 - zConnEnd};
  const std::string flapName = partName(GeometryTGeo::getTRKHalfStavePattern(), mLayerNumber, "_Flap");
  TGeoVolume* flap[2] = {makeBox(flapName, fl::width, fl::thickness, length[0], "TRK_FPC$", kOrange),
                         makeBox(flapName + "EOS", fl::width, fl::thickness, length[1], "TRK_FPC$", kOrange)};
  for (int iModule = 0; iModule < nModulesPerRow; iModule++) {
    const int fromCard = (iModule == nModulesPerRow - 1);
    const double zPos = -rowHalfLen + moduleLength / 2 + iModule * step;
    rowVol->AddNode(flap[fromCard], iModule, new TGeoTranslation(0, yFlap, zPos + zConnEnd + length[fromCard] / 2));
  }
  return rowVol;
}

TGeoVolume* TRKOTLayerRealistic::createStave()
{
  std::string staveName = GeometryTGeo::getTRKStavePattern() + std::to_string(mLayerNumber);
  TGeoVolume* staveVol = new TGeoVolumeAssembly(staveName.c_str());

  // Two rows overlapping in phi and staggered in r. They straddle the stave origin, so the
  // stave is tangent to the barrel circle at its centre and every row-to-row radial step,
  // within a stave and between neighbours, is rowRadialStagger.
  const double edgeDead = constants::OT::fpc::wireBondMargin + constants::moduleMLOT::chip::passiveEdgeReadOut;
  const double inStaveOverlap = 2 * edgeDead + constants::OT::rowActiveOverlap;
  const double rowOffset = constants::OT::fpc::width - inStaveOverlap;

  TGeoCombiTrans* tRow0 = new TGeoCombiTrans();
  tRow0->SetTranslation(-rowOffset / 2, 0, 0);
  staveVol->AddNode(createHalfStave(), 0, tRow0);
  TGeoCombiTrans* tRow1 = new TGeoCombiTrans();
  tRow1->SetTranslation(rowOffset / 2, constants::OT::rowRadialStagger, 0);
  staveVol->AddNode(createHalfStave(), 1, tRow1);

  // Support: two holders per module slot on the space frame, closed by an end piece at each end
  // (the outer one turned so its plate faces the frame), the cooling pipe in the apex corner.
  const double rowHalfLength = getRowHalfLength();
  const double step = constants::OT::fpc::length + constants::OT::interModuleGap;
  for (int iModule = 0; iModule < mNumberOfModules / 2; iModule++) {
    const double zMod = -rowHalfLength + constants::OT::fpc::length / 2 + iModule * step;
    for (int i = 0; i < 2; i++) {
      staveVol->AddNode(getHolder(), 2 * iModule + i, new TGeoTranslation(0, 0, zMod + (i ? 1 : -1) * constants::OT::holder::zOffset));
    }
  }
  staveVol->AddNode(getSpaceFrame(), 0, nullptr);
  const double epHalf = constants::OT::endPiece::length / 2;
  staveVol->AddNode(getEndPiece(), 0, new TGeoTranslation(0, 0, -rowHalfLength + getPipeTrim() + epHalf));
  TGeoRotation* flip = new TGeoRotation();
  flip->RotateY(180.);
  staveVol->AddNode(getEndPiece(), 1, new TGeoCombiTrans(0, 0, rowHalfLength + epHalf + tol, flip));
  staveVol->AddNode(createCoolingPipe(), 0, new TGeoTranslation(0, getPipeLocalY(), (getPipeStart() + getPipeEnd()) / 2));

  // Past the last module at the outer z end (local +z in both eta half-barrels).
  TGeoCombiTrans* tCard = new TGeoCombiTrans();
  tCard->SetTranslation(0, constants::OT::rowRadialStagger / 2,
                        rowHalfLength + constants::OT::eosCard::zGap + constants::OT::eosCard::length / 2);
  staveVol->AddNode(createEndOfStaveCard(), 0, tCard);
  return staveVol;
}

void TRKOTLayerRealistic::createLayer(TGeoVolume* motherVolume)
{
  const double edgeDead = constants::OT::fpc::wireBondMargin + constants::moduleMLOT::chip::passiveEdgeReadOut;
  const double inStaveOverlap = 2 * edgeDead + constants::OT::rowActiveOverlap;
  const double staveWidth = 2 * constants::OT::fpc::width - inStaveOverlap;

  // One eta half-barrel = one row of modules, length set by the FPC.
  const double lengthHalfBarrel = 2 * getRowHalfLength();

  // The envelope reaches past the last module to hold the end-of-stave cards.
  const double halfLength = lengthHalfBarrel + constants::OT::barrelHalvesZGap / 2 + constants::OT::eosCard::zGap + constants::OT::eosCard::length;

  // Cut on the vertical plane (x = 0) and at mid-rapidity into four quarter barrels. The
  // envelope is slotted along both cuts so the separation walls run continuously in r; the
  // slots clear the walls only, the staves stand back by barrelWallClearance.
  const double wallThickness = TRKBaseParam::Instance().otBarrelWallThickness;
  const bool hasWalls = wallThickness > 0.;
  const double slotHalfWidth = wallThickness / 2 + constants::OT::barrelWallSlotMargin;
  // The two mid-rapidity walls sit back to back, so the z slot must clear both.
  const double zSlotHalfWidth = wallThickness + constants::OT::barrelWallSlotMargin;
  if (hasWalls && zSlotHalfWidth >= constants::OT::barrelHalvesZGap / 2) {
    LOGP(fatal, "TRKBase.otBarrelWallThickness = {} cm leaves no room for the staves in the {} cm gap between the eta half-barrels",
         wallThickness, constants::OT::barrelHalvesZGap);
  }

  auto [rMin, rMax] = getBoundingRadii(staveWidth);
  TGeoMedium* medAir = gGeoManager->GetMedium("TRK_AIR$");
  TGeoShape* layer = nullptr;
  if (hasWalls) {
    const std::string tubeName = mLayerName + "_envelopesh";
    const std::string slotName = mLayerName + "_wallslotsh";
    const std::string zSlotName = mLayerName + "_midslotsh";
    new TGeoTube(tubeName.c_str(), rMin, rMax, halfLength);
    new TGeoBBox(slotName.c_str(), slotHalfWidth, rMax + 1., halfLength + 1.);
    new TGeoBBox(zSlotName.c_str(), rMax + 1., rMax + 1., zSlotHalfWidth);
    layer = new TGeoCompositeShape((mLayerName + "sh").c_str(), (tubeName + "-" + slotName + "-" + zSlotName).c_str());
  } else {
    layer = new TGeoTube(rMin, rMax, halfLength);
  }
  TGeoVolume* layerVol = new TGeoVolume(mLayerName.c_str(), layer, medAir);
  layerVol->SetLineColor(kYellow);

  const double avgRadius = 0.5 * (mInnerRadius + mOuterRadius);

  // Arc lost at each of the two azimuthal cuts: the wall plus the passive stave edge,
  // never less than the bare chip-to-chip gap.
  const double accGap = std::max(constants::OT::halfBarrelChipGap + 2 * constants::moduleMLOT::chip::passiveEdgeReadOut,
                                 2 * (wallThickness / 2 + constants::OT::barrelWallClearance + edgeDead));

  // Staves per ring: configured, or else the smallest even count leaving rowActiveOverlap between
  // neighbours (the two boundary staves take activeStaveWidth + accGap, nStaves - 2 junctions share the rest).
  const double activeStaveWidth = staveWidth - 2 * edgeDead;
  int nStavesHalfBarrel = mNumberOfStaves;
  if (nStavesHalfBarrel <= 0) {
    nStavesHalfBarrel = (int)std::ceil(2. + (avgRadius * 2 * TMath::Pi() - 2 * (activeStaveWidth + accGap)) /
                                              (activeStaveWidth - constants::OT::rowActiveOverlap));
    nStavesHalfBarrel += nStavesHalfBarrel % 2;
  }
  if (nStavesHalfBarrel % 2) {
    LOGP(fatal, "OT layer {}: {} staves per ring, must be even (two azimuthal halves)", mLayerNumber, nStavesHalfBarrel);
  }

  const int nHalf = nStavesHalfBarrel / 2;
  const double thetaGap = (activeStaveWidth + accGap) / avgRadius;
  const double thetaInt = (2. * TMath::Pi() - 2. * thetaGap) / (nStavesHalfBarrel - 2);
  const double overlap = activeStaveWidth - avgRadius * thetaInt;
  LOGP(info, "Creating realistic OT layer {}: {} staves/half-barrel, internal overlap {} mm, boundary gap {} mm, flipped={}",
       mLayerNumber, nStavesHalfBarrel, overlap * 10, accGap * 10, mIsFlipped);
  if (overlap < constants::OT::rowActiveOverlap) {
    LOGP(warning, "OT layer {}: active neighbour overlap {} mm is below the required {} mm",
         mLayerNumber, overlap * 10, constants::OT::rowActiveOverlap * 10);
  }

  const int nStaves = nStavesHalfBarrel * 2;

  for (int iStave = 0; iStave < nStaves; iStave++) {
    int whichHalfBarrel = iStave / nStavesHalfBarrel;
    int sInHB = iStave % nStavesHalfBarrel;
    int azHalf = sInHB / nHalf;
    int sInAz = sInHB % nHalf;

    // Stave centres placed so the boundary gaps land on the cut plane, keeping the
    // region where the beam-pipe supports run clear of staves in both half-barrels.
    const double phiCut = TMath::Pi() / 2;
    double phi = phiCut + azHalf * TMath::Pi() + thetaGap / 2 + sInAz * thetaInt;

    TGeoRotation* rot = new TGeoRotation("rot");
    rot->RotateX(180.); // cooling pipe faces the larger-R side (inner for the flipped layer); keeps local phi
    if (whichHalfBarrel == 1) {
      rot->RotateY(180.);
    }
    if (mIsFlipped) {
      rot->RotateZ(180.);
    }
    rot->RotateZ(phi * TMath::RadToDeg() + 90 + (whichHalfBarrel == 0 ? +1 : -1) * mTiltAngle);

    double zPos = (whichHalfBarrel == 0 ? -1 : 1) * (0.5 * lengthHalfBarrel + constants::OT::barrelHalvesZGap / 2);
    TGeoCombiTrans* trans = new TGeoCombiTrans();
    trans->SetRotation(rot);
    trans->SetTranslation(avgRadius * std::cos(phi), avgRadius * std::sin(phi), zPos);
    layerVol->AddNode(createStave(), iStave, trans);
  }

  // Support half-rings carrying the stave space frames, centred on the frame.
  // One per quarter barrel per z end (mid-rapidity and under the end-of-stave cards): 8 per layer.
  const double ringRMid = avgRadius + (mIsFlipped ? -1. : 1.) * getRingLocalY();
  const double ringRMin = ringRMid - constants::OT::supportRing::radialHeight / 2;
  const double ringRMax = ringRMid + constants::OT::supportRing::radialHeight / 2;
  // Stand off the cut plane by the same clearance the boundary staves keep.
  const double ringDPhi = TMath::RadToDeg() *
                          std::asin((wallThickness / 2 + constants::OT::barrelWallClearance) / ringRMin);
  const double zRingMid = wallThickness + constants::OT::supportRing::zClearance +
                          constants::OT::supportRing::zWidth / 2;
  const double zRingEos = lengthHalfBarrel + constants::OT::barrelHalvesZGap / 2 +
                          constants::OT::eosCard::zGap + constants::OT::eosCard::length / 2;

  for (int azHalf = 0; azHalf < 2; ++azHalf) {
    TGeoVolume* ringVol = createSupportRing(ringRMin, ringRMax,
                                            90. + 180. * azHalf + ringDPhi,
                                            270. + 180. * azHalf - ringDPhi, azHalf);
    int iRing = 0;
    for (int whichHalfBarrel = 0; whichHalfBarrel < 2; ++whichHalfBarrel) {
      const double zSign = (whichHalfBarrel == 0) ? -1. : 1.;
      for (double zAbs : {zRingMid, zRingEos}) {
        layerVol->AddNode(ringVol, iRing++, new TGeoTranslation(0., 0., zSign * zAbs));
      }
    }
  }

  motherVolume->AddNode(layerVol, 1, nullptr);
}

std::pair<float, float> TRKOTLayerRealistic::getBoundingRadii(double staveWidth) const
{
  auto [radiusMin, radiusMax] = TRKSegmentedLayer::getBoundingRadii(staveWidth);
  const float connectorReach = constants::OT::sensorThickness / 2 + constants::OT::fpc::thickness + constants::OT::connector::thickness;
  const float outerReach = getSupportReach();
  const float margin = 0.1f;
  if (!mIsFlipped) {
    return {radiusMin - connectorReach - margin, radiusMax + outerReach + margin};
  }
  return {radiusMin - outerReach - margin, radiusMax + connectorReach + margin};
}
// ClassImp(TRKLayer);

} // namespace trk
} // namespace o2

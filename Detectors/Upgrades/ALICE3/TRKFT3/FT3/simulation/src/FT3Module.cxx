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

/// \file FT3Module.cxx
/// \brief Implementation of the FT3Module class

#include "FT3Simulation/FT3Module.h"
#include "FT3Base/FT3BaseParam.h"
#include <TGeoManager.h>
#include <TGeoMedium.h>
#include <TGeoBBox.h>
#include <TGeoXtru.h>
#include <TGeoMatrix.h>
#include <TGeoCompositeShape.h>
#include <Framework/Logger.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <vector>
#include <set>
#include <algorithm>
#include <utility>

using o2::ft3::getMedium;

double calculate_y_circle(double x, double radius)
{
  return (x * x < radius * radius) ? std::sqrt(radius * radius - x * x) : 0;
}

std::pair<double, double> calculate_y_range(
  double x_left, double x_right, double Rin, double Rout)
{
  double max_y_abs;
  double min_y_abs;
  /*
   * Have 5 cases:
   * (1) Stave wholly on the left of inner radius
   * (2) Stave wholly on the left, but within inner radius
   * (3) Stave crosses the middle x=0
   * (4) Stave wholly on the right, but within inner radius
   * (5) Stave wholly on the right of inner radius
   */
  if (x_right < -Rin) {
    // Stave is completely on the left of inner radius
    min_y_abs = 0;
    max_y_abs = calculate_y_circle(x_left, Rout);
  } else if (x_left < -Constants::sensor1x2_width) {
    // Stave is completely on the left, but within inner radius
    min_y_abs = calculate_y_circle(x_right, Rin);
    max_y_abs = calculate_y_circle(x_left, Rout);
  } else if (x_left < 0) {
    // Stave crosses the middle x=0
    min_y_abs = Rin;
    // x_right should be > 0, but might have FLP issues, so do abs nonetheless
    max_y_abs = calculate_y_circle(std::max(std::abs(x_left), std::abs(x_right)), Rout);
  } else if (x_left < Rin) {
    // Stave is completely on the right, but within inner radius
    min_y_abs = calculate_y_circle(x_left, Rin);
    max_y_abs = calculate_y_circle(x_right, Rout);
  } else {
    // Stave is completely on the right of inner radius
    min_y_abs = 0.;
    max_y_abs = calculate_y_circle(x_right, Rout);
  }
  return {min_y_abs, max_y_abs};
}

/*
 * Greedy fill: determine the positions of sensors on the stave
 * by adding sensors until there is no more space available.
 *
 * Arguments:
 * y_positions: a pair of vectors, where each vector contains pairs of
 *              y position and stack height for the positive and negative y positions respectively.
 *              This argument will be appended with the new sensor positions and stack heights.
 * kSensorStack: the number of sensors to be stacked on top of each other
 * y_ranges: the y positions to start and end placing sensors,
 *           for positive and negative y respectively
 * absAllowedYRange: the absolute y range allowed for placing sensors,
 *                   used to cut placement if they go past allowed tolerances
 */
void FT3Module::fill_stave_greedy(PosNegPositionTypes& y_positions, unsigned kSensorStack,
                                  PositionRangeType y_ranges,
                                  std::pair<double, double>& absAllowedYRange)
{
  // start with upper half of the stave, then mirror to the bottom half
  // add the height of kSensorStack sensors + the gaps in between them
  double sensorStackHeight = Constants::getStackHeight(kSensorStack);
  double sensorAbsStackYShift = sensorStackHeight + Constants::moduleGap;

  // in case a big tolerance is given, cut on the given range instead
  double max_sensor_y_abs = std::min(absAllowedYRange.second, y_ranges.first.second);

  double y_top; // top half of the xy grid, y>0
  // either start at given value (adjusted for tolerance), or at last placed sensors
  if (!y_positions.first.empty()) { // sensors already placed
    double previousStackHeight = Constants::getStackHeight(y_positions.first.back().second);
    y_top = y_positions.first.back().first + previousStackHeight + Constants::moduleGap;
  } else if (absAllowedYRange.first > 0) {
    // there is a minimum inner value --> start at the max of the two
    y_top = std::max(absAllowedYRange.first, y_ranges.first.first);
  } else {
    // No inner minimum value, start at given value
    y_top = y_ranges.first.first;
  }
  // fill positive y sensor positions
  while ((y_top + sensorStackHeight) <= max_sensor_y_abs) {
    y_positions.first.emplace_back(y_top, kSensorStack);
    y_top += sensorAbsStackYShift;
  }

  // now we do the same for the negative y positions
  // they do not have to be exactly mirrored, hence done separately
  double y_bottom;
  if (!y_positions.second.empty()) {
    // subtract instead to move further down
    double previousStackHeight = Constants::getStackHeight(y_positions.second.back().second);
    y_bottom = y_positions.second.back().first - previousStackHeight - Constants::moduleGap;
  } else if (absAllowedYRange.first > 0) {
    // there is a minimum inner value --> start at the min of the two
    y_bottom = std::min(-absAllowedYRange.first, y_ranges.second.first);
  } else {
    // No inner minimum value, start at given value
    y_bottom = y_ranges.second.first;
  }
  // fill in the sensors on negative y
  while ((y_bottom - sensorStackHeight) >= -max_sensor_y_abs) {
    y_positions.second.emplace_back(y_bottom, kSensorStack);
    y_bottom -= sensorAbsStackYShift;
  }
}

/*
 * Exact fill: read the module positions of one stave straight out of the
 * tabulated layout. The counterpart to fill_stave_greedy, without any of its
 * checks -- the table is validated before it reaches the geometry, so there is
 * nothing here to cut, clip or derive.
 *
 * fills: the stave's fills, each an uninterrupted stretch of modules. A stave
 *        split by the beam pipe has one fill below the hole and one above it;
 *        nothing is mirrored, since the layout is symmetric about the y-axis
 *        but not about the x-axis.
 *
 * Returns one list holding every module of the stave, at negative y as well,
 * each stored by its BOTTOM edge.
 */
PositionTypes FT3Module::fill_stave_exact(const std::vector<Constants::StaveFill>& fills)
{
  PositionTypes y_positions;
  for (const auto& fill : fills) {
    double y_bottom = fill.yStart;
    for (unsigned kSensorStack : fill.stackHeights) {
      y_positions.emplace_back(y_bottom, kSensorStack);
      y_bottom += Constants::getStackHeight(kSensorStack) + Constants::moduleGap;
    }
  }
  return y_positions;
}

/*
 * Create the cross section of the two carbon legs the stave hangs from.
 *
 * The FPC is the face of the stave, so there is no carbon plate across the
 * front: the cross section is an open V with wings.
 * Vertex indices are all shown below in the xz plane.
 * All vertices are at y_mid since extrusion is in y.
 *          _________________________________
 *          |_______________________________|   <- FPC on top of carbon wings
 *                          |
 *                          V
 *          3_______2               0_______9
 * Wing ->  |________\             /________|   <- Wing
 *          4       5\\           //7       8
 *                    \\         //
 *                     \\       //
 *                      \\     //
 *                       \\   //
 *                        \\ //
 *                         \1/
 *                          6
 *
 * Returns: [x, z], each of which has ten values
 */
std::array<std::array<double, 10>, 2> buildStaveLegs(int direction)
{
  // Set some constants for readability
  const double d = Constants::effectiveCarbonThickness_Stave;
  const double H = Constants::staveHeight;
  const double xFoot = Constants::staveLegHalfSpan;
  const double xWing = Constants::staveWidth / 2;
  // the legs run BEHIND the face, away from the sensors
  const double s = (direction == 1) ? -1.0 : 1.0;

  /*
   * The inner surface of a leg is its outer surface moved d towards the inside
   * of the V. Cut flat at the face, that moves the foot d / cos(theta) inwards
   * along the face; on the axis the two inner surfaces meet d / sin(theta)
   * short of the outer apex. Both follow from the leg standing at theta =
   * staveOpeningAngle / 2 to the stave axis.
   */
  const double footInset = d / Constants::cosTheta;
  const double apexInset = d / Constants::sinTheta;
  const double wingRoot = xFoot - d * Constants::sinTheta / Constants::cosTheta;

  std::array<double, 10> xv, zv;
  // inner surface: right foot -> apex -> left foot
  xv[0] = xFoot - footInset;
  zv[0] = 0;
  xv[1] = 0;
  zv[1] = s * (H - apexInset);
  xv[2] = -xv[0];
  zv[2] = 0;
  // left wing, outer surface back over the apex, right wing
  xv[3] = -xWing;
  zv[3] = 0;
  xv[4] = -xWing;
  zv[4] = s * d;
  xv[5] = -wingRoot;
  zv[5] = s * d;
  xv[6] = 0;
  zv[6] = s * H;
  xv[7] = wingRoot;
  zv[7] = s * d;
  xv[8] = xWing;
  zv[8] = s * d;
  xv[9] = xWing;
  zv[9] = 0;

  return {xv, zv};
}

/*
 * This function creates a carbon fibre volume for the stave,
 * onto which the sensor and its support will be glued.
 */
void FT3Module::addStaveVolume(
  TGeoVolume* motherVolume, std::string volumeName, int direction,
  unsigned* volume_count, double staveLength,
  std::array<std::array<double, 10>, 2> staveLegs,
  std::pair<double, double>& absAllowedYRange,
  double x_mid, double y_mid, double z_stave_shift_forward)
{
  // The allowed y range is assumed to be non-negative.
  if (absAllowedYRange.first < 0 || absAllowedYRange.second < 0 ||
      absAllowedYRange.first >= absAllowedYRange.second) {
    LOG(error) << "Invalid allowed y range in addStaveVolume(): ("
              << absAllowedYRange.first << ", " << absAllowedYRange.second
              << "). Both values must be non-negative and the first "
              << "value must be less than the second value.";
    return;
  }
  // Set the lower and upper y values of the stave:
  double y_lower = y_mid - staveLength / 2;
  double y_upper = y_mid + staveLength / 2;
  bool splitStave = false;
  if (y_lower > 0) { // This stave is fully above x-axis
    y_lower = std::max(y_lower, absAllowedYRange.first);
    y_upper = std::min(y_upper, absAllowedYRange.second);
  } else if (y_upper < 0) { // stave entirely below x-axis
    y_lower = std::max(y_lower, -absAllowedYRange.second);
    y_upper = std::min(y_upper, -absAllowedYRange.first);
  } else { // Full range stave that goes across x-axis
    // Here we might have to cut the stave up into two pieces
    if (absAllowedYRange.first > 0) {
      // There is a minimum inner value --> Split stave
      splitStave = true;
      y_lower = absAllowedYRange.first;
    } else {
      // regular stave, use full length, but don't forget outer cut
      y_lower = std::max(y_lower, -absAllowedYRange.second);
    }
    y_upper = std::min(y_upper, absAllowedYRange.second);
  }
  double staveLengthToUse = y_upper - y_lower;
  /*
   * create the extruded volumes from z=0 (later y=0 after rotation) to stave length
   * and not from midpoint - staveLength/2 to midpoint + staveLength/2, translate later
   *
   * Note also that we first need to check if the length is allowed given the inner
   * and outer radius of the layer.
   */
  TGeoXtru* staveShape = new TGeoXtru(2);
  staveShape->SetName((volumeName + "_shape").c_str());
  staveShape->DefinePolygon(10, staveLegs[0].data(), staveLegs[1].data());
  staveShape->DefineSection(0, 0);
  staveShape->DefineSection(1, staveLengthToUse);

  TGeoVolume* staveVolume = new TGeoVolume(
    (volumeName).c_str(),
    staveShape,
    getMedium(Materials::MaterialID::CarbonFiber));
  const int carbonFiberColor = Materials::materials.at(Materials::MaterialID::CarbonFiber).colour;
  staveVolume->SetLineColor(carbonFiberColor);
  staveVolume->SetFillColorAlpha(carbonFiberColor, 0.4);

  TGeoRotation* rot = new TGeoRotation();
  rot->RotateX(-90); // lift from xy plane into xz plane
  /*
   * After rotations the face of the stave lies in the xy-plane,
   * facing downwards for direction == 1 and upwards for direction == 0.
   * We still need to shift it in z to get the right staggered layout.
   * This means moving the staves that must be shifted in the opposite
   * direction they are facing: up for direction 1, and down for direction 0.
   *
   * Unlike a regular node placement, we have to put the stave at its
   * starting point in y, not the midpoint. Hence, if we have the mirror,
   * the starting point is the upper y value, since that is the bottom
   * of the mirrored stave -- by the outer radius
   */
  double z_shift = (direction == 1) ? z_stave_shift_forward : -z_stave_shift_forward;
  TGeoCombiTrans* combiTrans =
    new TGeoCombiTrans(x_mid, y_lower, z_shift, rot);
  motherVolume->AddNode(staveVolume,
                        *volume_count,
                        combiTrans);
  (*volume_count)++;

  // if the stave needs to be split, reuse the same volume on opposite side
  if (splitStave) {
    TGeoCombiTrans* combiTransSplit =
      new TGeoCombiTrans(x_mid, -y_upper, z_shift, rot);
    motherVolume->AddNode(staveVolume,
                          *volume_count,
                          combiTransSplit);
    (*volume_count)++;
  }
}

/*
 * Generic helper function that adds a box at the given position with
 * the given dimensions to the given mother volume, with the given color and name.
 */

void FT3Module::addDetectorVolume(
  TGeoVolume* motherVolume, std::string volumeName, int color, TGeoMedium* med,
  unsigned volume_count, double x_mid, double y_mid, double z_mid,
  double x_half_length, double y_half_length, double z_half_length, double rotX)
{
  TGeoManager* geoManager = gGeoManager;
  TGeoVolume* volume = geoManager->MakeBox(volumeName.c_str(), med, x_half_length,
                                          y_half_length, z_half_length);
  volume->SetLineColor(color);
  volume->SetFillColorAlpha(color, 0.4);
  if (rotX == 0.) {
    motherVolume->AddNode(
      volume,
      volume_count,
      new TGeoTranslation( // midpoint of box to add
        x_mid,
        y_mid,
        z_mid) // TGeoTranslation
    );         // addNode
  } else {
    motherVolume->AddNode(
      volume,
      volume_count,
      new TGeoCombiTrans("",
                        x_mid,
                        y_mid,
                        z_mid,
                         new TGeoRotation("", 0., rotX, 0.)) // TGeoCombiTrans
    );                                                       // addNode
  }
}

/*
 * This function adds a glue volume between two element layers,
 * immediately for a whole Nx2 module, under both the active and inactive region.
 */
void FT3Module::addNx2GlueVolume(
  TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
  unsigned volume_count, double x_mid, double y_mid, double z_mid, double moduleHeight,
  std::string element_glued_to)
{
  std::string glue_name = "FT3glue_" + element_glued_to + "_" + std::to_string(direction) + "_" + std::to_string(layerNumber) + "_" + std::to_string(stave_idx) + "_" + std::to_string(volume_count);
  // Note that the FPC has to extend into the gap between two modules,
  // hence we add moduleGap to the height
  addDetectorVolume(
    motherVolume, glue_name, Materials::materials.at(Materials::MaterialID::Epoxy).colour,
    getMedium(Materials::MaterialID::Epoxy), volume_count,
    x_mid, y_mid, z_mid, Constants::staveWidth / 2,
    (moduleHeight + Constants::moduleGap) / 2, Constants::epoxyThickness / 2);
}

/*
 * This function adds a copper volume onto which the silicon sensor is glued.
 * As with the glue, this is a whole Nx2 module volume.
 */
void FT3Module::addNx2CopperVolume(
  TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
  unsigned volume_count, double x_mid, double y_mid, double z_mid, double moduleHeight)
{
  std::string copper_name = "FT3Copper_" + std::to_string(direction) + "_" + std::to_string(layerNumber) + "_" + std::to_string(stave_idx) + "_" + std::to_string(volume_count);
  // Note that the FPC has to extend into the gap between two modules,
  // hence we add moduleGap to the height
  addDetectorVolume(
    motherVolume, copper_name, Materials::materials.at(Materials::MaterialID::Copper).colour,
    getMedium(Materials::MaterialID::Copper), volume_count,
    x_mid, y_mid, z_mid, Constants::staveWidth / 2,
    (moduleHeight + Constants::moduleGap) / 2, Constants::copperThickness / 2);
}

/*
 * This function adds a kapton volume behind the copper, which represents the ???
 * As with copper and glue, this is a whole Nx2 module volume.
 */
void FT3Module::addNx2KaptonVolume(
  TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
  unsigned volume_count, double x_mid, double y_mid, double z_mid, double moduleHeight)
{
  std::string kapton_name = "FT3Kapton_" + std::to_string(direction) + "_" + std::to_string(layerNumber) + "_" + std::to_string(stave_idx) + "_" + std::to_string(volume_count);
  // Note that the FPC has to extend into the gap between two modules,
  // hence we add moduleGap to the height
  addDetectorVolume(
    motherVolume, kapton_name, Materials::materials.at(Materials::MaterialID::Kapton).colour,
    getMedium(Materials::MaterialID::Kapton), volume_count,
    x_mid, y_mid, z_mid, Constants::staveWidth / 2,
    (moduleHeight + Constants::moduleGap) / 2, Constants::kaptonThickness / 2);
}

/*
 * This function adds the carbon strip of a flat (middle disk) lane. It is the flat
 * carbon plate the modules of one fill are glued to: one continuous box, as wide as the
 * stave (the same as the FPC layers), that runs under all stacks of the fill, so it also
 * covers the gaps between the modules and between the stacks. halfLength is half the
 * length of the strip in y.
 */
void FT3Module::addLaneCarbonStripVolume(
  TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
  unsigned fill_idx, double x_mid, double y_mid, double z_mid, double halfLength)
{
  std::string carbon_name = "FT3CarbonStrip_" + std::to_string(direction) + "_" + std::to_string(layerNumber) + "_" + std::to_string(stave_idx) + "_" + std::to_string(fill_idx);
  addDetectorVolume(
    motherVolume, carbon_name, Materials::materials.at(Materials::MaterialID::CarbonFiber).colour,
    getMedium(Materials::MaterialID::CarbonFiber), fill_idx,
    x_mid, y_mid, z_mid,
    Constants::staveWidth / 2, halfLength, Constants::flatLaneCarbonBaseThickness / 2);
}

/*
 * This function adds a single sensor (currently 2.5x2.9cm) to the given mother volume
 * at the given (x,y,z) position of the module.
 *
 * Because the sensor has an inactive region of 1.5mm on one side, we also add a
 * separate volume for the inactive region, which will be either on the left or
 * or right dependent on the if the sensor is on the left or right in a 1x2 layout.
 * See FT3Module.h for more details on the layout.
 *
 * Arguments:
 * motherVolume: the volume to which the sensor volume will be added
 * layerNumber: the layer number of the sensor, used for naming
 * direction: the direction of the sensor (forward or backward eta), used for naming
 * x_mid: the x position of the center of the sensor volume
 * y_mid: the y position of the center of the sensor volume
 * z_mid: the z position of the center of the sensor volume
 * isLeft: whether the sensor is on the left or right in the 1x2 layout
 */
void FT3Module::addSingleSensorVolume(
  TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
  unsigned volume_count, double active_x_mid, double y_mid, double z_mid,
  bool isLeft)
{
  TGeoVolume* sensor;
  TGeoManager* geoManager = gGeoManager;
  TGeoMedium* siliconMed = getMedium(Materials::MaterialID::Silicon);
  // ACTIVE AREA
  // Sensor thickness is along the Y axis; this convention is used in digitisation by barrels and disks
  std::string sensor_name = "FT3Sensor_Active_" + std::to_string(direction) + "_" + std::to_string(layerNumber) + "_" + std::to_string(stave_idx) + "_" + std::to_string(volume_count);
  addDetectorVolume(
    motherVolume, sensor_name, Materials::materials.at(Materials::MaterialID::Silicon).colour, siliconMed,
    volume_count, active_x_mid, y_mid, z_mid,
    Constants::active_width / 2, Constants::siliconThickness / 2, Constants::single_sensor_height / 2, 90.);

  // INACTIVE STRIP ON LEFT OR RIGHT
  double inactive_x_mid = isLeft ? (active_x_mid - Constants::active_width / 2 - Constants::inactive_width / 2)
                                : (active_x_mid + Constants::active_width / 2 + Constants::inactive_width / 2);
  std::string sensor_inactive_name = "FT3Sensor_Inactive_" + std::to_string(direction) + "_" + std::to_string(layerNumber) + "_" + std::to_string(stave_idx) + "_" + std::to_string(volume_count);
  sensor = geoManager->MakeBox(sensor_inactive_name.c_str(), siliconMed, Constants::inactive_width / 2,
                              Constants::single_sensor_height / 2, Constants::siliconThickness / 2);
  addDetectorVolume(
    motherVolume, sensor_inactive_name, Materials::SiInactiveColor, siliconMed,
    volume_count, inactive_x_mid, y_mid, z_mid,
    Constants::inactive_width / 2, Constants::single_sensor_height / 2, Constants::siliconThickness / 2);
}

/*
 * Look up a stave's y midpoint and whether it is built as two pieces mirrored
 * about the x-axis. Returns false for a stave absent from the map, which sits
 * on y=0 in one piece and leaves both outputs untouched.
 */
bool staveMidpointAndMirror(const Constants::StaveConfig& staveConfig, int staveID,
                            double& y_midpoint, bool& mirrorStaveAroundX)
{
  auto y_midpoint_it = staveConfig.staveID_to_y_midpoint.find(staveID);
  if (y_midpoint_it == staveConfig.staveID_to_y_midpoint.end()) {
    return false;
  }
  y_midpoint = y_midpoint_it->second.first; // avoid double map lookup
  mirrorStaveAroundX = y_midpoint_it->second.second;
  return true;
}

/*
 * FR4 + Cu end-of-stave card at the outer-radius tip of a disk stave.
 * Mirrors the TRK barrel card: an FR4 board with evenly spaced copper planes.
 * Local card axes in the (layer) mother frame: x = stave width, y = stave axis
 * (radial at the tip), z = beam. The card sits downstream of the stave (away
 * from the IP), just past the disk envelope, in front of the connection disk.
 */
void FT3Module::addEndOfStaveCard(
  TGeoVolume* motherVolume, const std::string& name, int direction,
  unsigned volume_count, double x_mid, double y_tip, double z_sensor,
  bool isML, double cuThickness)
{
  const Constants::EosCardParams& c = Constants::getEosCardParams(isML);
  if (cuThickness * c.nCopperLayers >= c.thickness) {
    LOG(fatal) << "FT3 disk EoS card: Cu " << cuThickness << " cm x " << c.nCopperLayers
              << " planes does not fit in the " << c.thickness << " cm card";
  }

  // FR4 board (x = width, y = thickness, z = length)
  TGeoVolume* cardVol = gGeoManager->MakeBox(name.c_str(), getMedium(Materials::MaterialID::FR4),
                                            c.width / 2, c.thickness / 2, c.length / 2);
  cardVol->SetLineColor(kGreen + 3);

  // copper planes spread over the thickness (y), outermost two flush with the faces
  TGeoVolume* planeVol = gGeoManager->MakeBox((name + "_Cu").c_str(), getMedium(Materials::MaterialID::Copper),
                                              c.width / 2, cuThickness / 2, c.length / 2);
  planeVol->SetLineColor(kOrange + 7);
  const double span = c.thickness - cuThickness;
  for (int i = 0; i < c.nCopperLayers; ++i) {
    const double y = (c.nCopperLayers > 1) ? -span / 2 + i * span / (c.nCopperLayers - 1) : 0.;
    cardVol->AddNode(planeVol, i, new TGeoTranslation(0, y, 0));
  }

  // z: IP-facing edge starts just after the sensors (z_sensor), body extends
  //    downstream (away from the IP), toward the connection disk.
  // y: sit just radially OUTSIDE the stave outer tip so the long card runs past
  //    the carbon stave along z without overlapping it.
  const double s = (direction == 1) ? 1.0 : -1.0; // downstream sign
  const double zCard = z_sensor + s * (c.zGap + c.length / 2);
  const double yClear = 0.05; // radial clearance to the stave tip
  const double yCard = y_tip + (y_tip >= 0 ? 1.0 : -1.0) * (c.thickness / 2 + yClear);
  motherVolume->AddNode(cardVol, volume_count, new TGeoTranslation(x_mid, yCard, zCard));
}

/*
 * Create the carbon shell of one stave, staggered in z, plus the mirrored one
 * when the stave is built as two pieces.
 */
void FT3Module::add_stave_volumes(
  TGeoVolume* motherVolume, int layerNumber, int direction,
  const Constants::StaveConfig& staveConfig, unsigned i_stave,
  const std::array<std::array<double, 10>, 2>& staveLegs,
  double z_offset_to_stave_face, std::pair<double, double>& absAllowedYRange,
  double y_midpoint, bool mirrorStaveAroundX, unsigned* staveVolumeCount)
{
  // Get whether the stave is shifted backward or not before creating
  double z_stave_shift_abs = staveConfig.staveOnFront[i_stave] ? 0 : Constants::z_offsetStave(staveConfig.x_midpoint_spacing);
  double z_stave_shift_forward = // move staves more inward to fit in layer volume
    -z_offset_to_stave_face + z_stave_shift_abs;
  std::string stave_volume_name =
    "FT3_Stave_" + std::to_string(direction) + "_" + std::to_string(layerNumber) +
    "_" + std::to_string(i_stave);

  addStaveVolume(
    motherVolume, stave_volume_name, direction, staveVolumeCount,
    staveConfig.y_lengths[i_stave], staveLegs, absAllowedYRange,
    staveConfig.x_midpoints[i_stave], y_midpoint, z_stave_shift_forward);
  // Now create the mirrored stave
  if (mirrorStaveAroundX) {
    addStaveVolume(
      motherVolume, stave_volume_name + "_mirrored", direction, staveVolumeCount,
      staveConfig.y_lengths[i_stave], staveLegs, absAllowedYRange,
      staveConfig.x_midpoints[i_stave], -y_midpoint, z_stave_shift_forward);
  }

  // End-of-stave card at the outer-radius tip of each stave PIECE, placed
  // downstream of the stave in front of the connection disk. A whole stave gets
  // one card (the +y "top" tip). A split stave is built as two pieces (main +
  // mirror), each reaching the outer radius at opposite ends, so each piece gets
  // its own card at its outer tip (+y for the main, -y for the mirror).
  // Shared by the exact and greedy paths; the disk layer envelope is extended
  // downstream in FT3Layer::createLayer to contain the cards.
  auto& ft3Params = o2::ft3::FT3BaseParam::Instance();
  if (ft3Params.addDiskEosCards) {
    const bool isML = staveConfig.isML;
    const double cuT = isML ? ft3Params.ft3EosCardCuThicknessML : ft3Params.ft3EosCardCuThicknessOT;
    // Actual outer-radius tip of the stave: greedy clamps the stave to
    // absAllowedYRange.second, exact leaves it unbounded (DBL_MAX), so take the
    // smaller of the geometric end and the radial clamp.
    const double yTip = std::min(y_midpoint + staveConfig.y_lengths[i_stave] / 2,
                                absAllowedYRange.second);
    // Per-stave sensor silicon z in the layer frame, reconstructed from the
    // carbon-face offset exactly as the sensor-placement loop does, so the card
    // starts right after the sensors.
    const double z_offset_to_silicon = z_offset_to_stave_face +
                                      Constants::epoxyThickness + Constants::kaptonThickness +
                                      Constants::copperThickness + Constants::epoxyThickness +
                                      Constants::siliconThickness / 2;
    const double zOffMult = (direction == 1) ? -1.0 : 1.0;
    double zStaveShiftSensors = 0.0;
    if (!staveConfig.staveOnFront[i_stave]) {
      zStaveShiftSensors = (direction == 1) ? Constants::z_offsetStave(staveConfig.x_midpoint_spacing)
                                            : -Constants::z_offsetStave(staveConfig.x_midpoint_spacing);
    }
    const double zSensor = z_offset_to_silicon * zOffMult + zStaveShiftSensors;
    const std::string cardBase = "FT3_EOSdiskCard_" + std::to_string(direction) + "_" +
                                std::to_string(layerNumber) + "_" + std::to_string(i_stave);
    addEndOfStaveCard(motherVolume, cardBase + "_pos", direction, (*staveVolumeCount)++,
                      staveConfig.x_midpoints[i_stave], +yTip, zSensor, isML, cuT);
    // split stave: the mirror piece reaches the outer radius at -y, give it a card too
    if (mirrorStaveAroundX) {
      addEndOfStaveCard(motherVolume, cardBase + "_neg", direction, (*staveVolumeCount)++,
                        staveConfig.x_midpoints[i_stave], -yTip, zSensor, isML, cuT);
    }
  }
}

/*
 * Exact layout: build every stave of the layer from the tabulated layout in
 * exactStaveFills, the counterpart to build_staves_greedy.
 *
 * Deliberately stupid: the stave is built to the length y_lengths gives it and
 * the modules sit exactly where the table says. No tolerance is applied, the
 * stave is not cut on the layer radii, no stave is skipped and nothing is
 * mirrored, so none of Rin, Rout or the staveTol parameters are needed here.
 * Whatever produced the table is responsible for it fitting the layer.
 */
void FT3Module::build_staves_exact(
  TGeoVolume* motherVolume, int layerNumber, int direction,
  const Constants::StaveConfig& staveConfig,
  const std::array<std::array<double, 10>, 2>& staveLegs,
  double z_offset_to_stave_face,
  std::vector<PosNegPositionTypes>& y_positionsPosNeg,
  unsigned& staveVolumeCount)
{
  // number of modules per stack height, only used for logging. Keyed by height
  // rather than indexed by kSensorsPerStack, since the table is free to use
  // heights that are not in that list.
  std::map<unsigned, unsigned> nSensorStackTotal;
  for (unsigned i_stave = 0; i_stave < staveConfig.x_midpoints.size(); i_stave++) {
    const int staveID = Constants::staveIdxToID(i_stave, staveConfig.x_midpoints.size());

    // a stave in the map is built as two pieces, one either side of the beam pipe
    double y_midpoint = 0.;
    bool mirrorStaveAroundX = false;
    staveMidpointAndMirror(staveConfig, staveID, y_midpoint, mirrorStaveAroundX);

    // no radial limit, so addStaveVolume cuts nothing off the stave
    std::pair<double, double> absAllowedYRange = {0., std::numeric_limits<double>::max()};

    add_stave_volumes(motherVolume, layerNumber, direction, staveConfig, i_stave,
                      staveLegs, z_offset_to_stave_face, absAllowedYRange,
                      y_midpoint, mirrorStaveAroundX, &staveVolumeCount);

    /*
     * Every module goes in the positive-y list, whatever the sign of its y, and
     * the negative-y list stays empty. The placement loop reads that list with
     * y_sign = +1 and only ever adds to the stored bottom edge, so it does not
     * care that some of those edges are negative.
     */
    y_positionsPosNeg.emplace_back(fill_stave_exact(staveConfig.exactStaveFills[i_stave]),
                                  PositionTypes{});

    std::map<unsigned, unsigned> nSensorStackCount;
    for (const auto& [y_bottom, kSensorStack] : y_positionsPosNeg.back().first) {
      nSensorStackCount[kSensorStack]++;
      nSensorStackTotal[kSensorStack]++;
    }
    std::string moduleDebugStr = "Module size counts for layer " + std::to_string(layerNumber) + " in direction " + std::to_string(direction) + ":\n";
    for (const auto& [kSensorStack, nModules] : nSensorStackCount) {
      moduleDebugStr += "\t" + std::to_string(nModules) + " modules with " + std::to_string(kSensorStack) + " sensors stacked\n";
    }
    LOG(debug) << moduleDebugStr;
  }
  std::string totalModuleInfoStr =
    "Total module size counts for layer " + std::to_string(layerNumber) +
    " in direction " + std::to_string(direction) + ":\n";
  for (const auto& [kSensorStack, nModules] : nSensorStackTotal) {
    totalModuleInfoStr += "\t" + std::to_string(nModules) + " modules with " + std::to_string(kSensorStack) + " sensors stacked\n";
  }
  LOG(info) << totalModuleInfoStr;
}

/*
 * Greedy layout: work out the module positions from the layer radii and the
 * stave length, filling each stave from the middle outwards with the stack
 * sizes in kSensorsPerStack. Since it chooses the positions itself, this is
 * the path that applies the radial tolerances.
 *
 * Extracted verbatim from create_layout_staveGeo; the body is unchanged.
 */
void FT3Module::build_staves_greedy(
  TGeoVolume* motherVolume, int layerNumber, int direction, double Rin, double Rout,
  const Constants::StaveConfig& staveConfig,
  const std::array<std::array<double, 10>, 2>& staveLegs,
  double z_offset_to_stave_face,
  std::vector<PosNegPositionTypes>& y_positionsPosNeg, unsigned& staveVolumeCount)
{
  auto& ft3Params = o2::ft3::FT3BaseParam::Instance();
  // declare vector with number of 2xn sensor stacks (modules) -- only used for logging
  // each entry is a vector, where each entry is the number of modules of that stack height
  std::vector<std::vector<unsigned>> nSensorStackCountPerStave(
    staveConfig.x_midpoints.size(),
    std::vector<unsigned>(Constants::kSensorsPerStack.size(), 0));
  std::vector<unsigned> nSensorStackTotal(Constants::kSensorsPerStack.size(), 0);
  for (unsigned i_stave = 0; i_stave < staveConfig.x_midpoints.size(); i_stave++) {
    y_positionsPosNeg.emplace_back(PosNegPositionTypes{PositionTypes{}, PositionTypes{}});
    const int staveID = Constants::staveIdxToID(i_stave, staveConfig.x_midpoints.size());

    double y_midpoint = 0.;
    bool mirrorStaveAroundX = false;
    // default positive and negative starting points has a gap around x-axis for symmetry
    double stave_half_length = staveConfig.y_lengths[i_stave] / 2;
    /*
     * Have a gap around y=0, so sensors are not placed there.
     * This means the stave is perfectly mirrored around the x-axis.
     */
    PositionRangeType y_ranges = {{Constants::moduleGap / 2, stave_half_length},
                                  {-Constants::moduleGap / 2, -stave_half_length}};
    if (staveMidpointAndMirror(staveConfig, staveID, y_midpoint, mirrorStaveAroundX)) {
      // there is a defined midpoint for this stave, use this for starting points
      y_ranges.first = {y_midpoint - stave_half_length, y_midpoint + stave_half_length};
      y_ranges.second = {-y_midpoint + stave_half_length, -y_midpoint - stave_half_length};
    }

    // Define tolerances for cutting staves and placing sensors
    double tolerance_inner, tolerance_outer;
    if (staveConfig.isML) {
      tolerance_inner = ft3Params.staveTolMLInner;
      tolerance_outer = ft3Params.staveTolMLOuter;
    } else {
      tolerance_inner = ft3Params.staveTolOTInner;
      tolerance_outer = ft3Params.staveTolOTOuter;
    }
    // cut staves on nominal inner radius if specified
    if (tolerance_inner > staveConfig.maxToleranceInner) {
      tolerance_inner = staveConfig.maxToleranceInner;
    }
    if (tolerance_outer > staveConfig.maxToleranceOuter) {
      tolerance_outer = staveConfig.maxToleranceOuter;
    }

    /*
     * There are two cases in which we want to mirror the stave around the x-axis,
     * which correspond to the stave not going fully from + to - Rout in y.
     *
     * (1) The inner tolerance is 0 (or negative)
     *    a) AND either x_left or x_right lies within the inner radius
     * (2) The inner tolerance is large enough to allow stave placement as wished
     *    a) AND the given stave midpoint is above the inner radius
     */
    double x_left_stave = staveConfig.x_midpoints[i_stave] - Constants::staveWidth / 2;
    double x_right_stave = x_left_stave + Constants::staveWidth;
    std::pair<double, double> absAllowedYRange =
      calculate_y_range(x_left_stave, x_right_stave, Rin, Rout);

    /*
     * Shift allowed range by tolerance. Note that both values in the range must
     * be non-negative, and if the inner is not, then set it to 0. This just means
     * that there is no lower limit. The upper limit must however be larger than 0,
     * if it is not, then skip this stave and give a warning.
     */
    absAllowedYRange.first -= tolerance_inner;
    absAllowedYRange.second += tolerance_outer;

    if (absAllowedYRange.first < 0) {
      absAllowedYRange.first = 0;
    }
    if (absAllowedYRange.second <= 0) {
      LOG(warning) << "For stave " << i_stave << " in layer " << layerNumber
                  << " with direction " << direction << ": no space to place sensors after applying tolerances, skipping stave.";
      continue;
    }

    // Create the stave volumes and fill the y positions where to put sensors on the stave
    add_stave_volumes(motherVolume, layerNumber, direction, staveConfig, i_stave,
                      staveLegs, z_offset_to_stave_face, absAllowedYRange,
                      y_midpoint, mirrorStaveAroundX, &staveVolumeCount);

    // now add the sensor positions on the stave
    for (unsigned i_kSens = 0; i_kSens < Constants::kSensorsPerStack.size(); i_kSens++) {
      unsigned nModulesCurr = y_positionsPosNeg.back().first.size() + y_positionsPosNeg.back().second.size();
      fill_stave_greedy(y_positionsPosNeg.back(), Constants::kSensorsPerStack[i_kSens],
                        y_ranges, absAllowedYRange);
      unsigned nModulesAdded = y_positionsPosNeg.back().first.size() + y_positionsPosNeg.back().second.size() - nModulesCurr;
      nSensorStackCountPerStave[i_stave][i_kSens] = nModulesAdded;
      nSensorStackTotal[i_kSens] += nModulesAdded;
    }
    std::string moduleDebugStr = "Module size counts for layer " + std::to_string(layerNumber) + " in direction " + std::to_string(direction) + ":\n";
    for (unsigned i_kSens = 0; i_kSens < Constants::kSensorsPerStack.size(); i_kSens++) {
      moduleDebugStr += "\t" + std::to_string(nSensorStackCountPerStave[i_stave][i_kSens]) + " modules with " + std::to_string(Constants::kSensorsPerStack[i_kSens]) + " sensors stacked\n";
    }
    LOG(debug) << moduleDebugStr;
  }
  std::string totalModuleInfoStr =
    "Total module size counts for layer " + std::to_string(layerNumber) +
    " in direction " + std::to_string(direction) + ":\n";
  for (unsigned i_kSens = 0; i_kSens < Constants::kSensorsPerStack.size(); i_kSens++) {
    totalModuleInfoStr += "\t" + std::to_string(nSensorStackTotal[i_kSens]) + " modules with " + std::to_string(Constants::kSensorsPerStack[i_kSens]) + " sensors stacked\n";
  }
  LOG(info) << totalModuleInfoStr;
}

/*
 * Middle disks: flat corrugated lanes.
 *
 * There is no carbon shell per stave as for the large disks. Each lane is a flat
 * strip of Nx2 modules on one of two z planes, corrugationDepth apart. Lanes alternate
 * between the planes and neighbouring lanes overlap in x.
 *
 * staveOnFront picks the plane: true is the plane closer to the interaction point
 * (the near plane), false the one further away. The sensors of all lanes face the
 * interaction point, with the glue and the carbon base behind the silicon, away from it:
 *
 *   near plane, outward-facing lane (module on the outer side of the plate):
 *       IP <-- | SILICON | GLUE | CARBON BASE | --> towards the middle
 *   far plane, inward-facing lane (module on the inner side of the rear plate):
 *       IP <-- | SILICON | GLUE | CARBON BASE | --> away from the middle
 *
 * so the far-plane materials stick out a little beyond the far plane, where the rear
 * plate is.
 *
 * The module positions are read straight from exactStaveFills and placed with the
 * lane's own gaps (laneSensorGap, laneStackGap), which differ from the large-disk
 * constants that Constants::getStackHeight and fill_stave_exact use.
 *
 * The carbon base is one continuous strip per fill (the flat plate of the lane), not one box
 * per module.
 *
 * Not built yet: the corrugated carbon material and the end-of-stave cards. The carbon base
 * thickness is provisional.
 */
void FT3Module::create_layout_flatLanes(
  int layerNumber, int direction, double z_offset_local,
  const Constants::StaveConfig& staveConfig, TGeoVolume* motherVolume)
{
  LOG(debug) << "FT3Module: create_layout_flatLanes - Direction "
            << direction << ", Layer " << layerNumber;

  const unsigned nLanes = staveConfig.x_midpoints.size();
  if (staveConfig.exactStaveFills.size() != nLanes || staveConfig.staveOnFront.size() != nLanes) {
    LOG(fatal) << "FT3 flat-lane disk needs one tabulated fill and one front/back flag per lane, got "
              << staveConfig.exactStaveFills.size() << " fills and " << staveConfig.staveOnFront.size()
              << " flags for " << nLanes << " lanes";
  }

  const double sensorGap = staveConfig.laneSensorGap;
  const double stackGap = staveConfig.laneStackGap;
  const double halfDepth = staveConfig.corrugationDepth / 2;

  // unit z vector pointing towards the interaction point (forward disks sit at +z)
  const double towardsIP = (direction == 1) ? -1.0 : 1.0;
  // the glue and the carbon base sit behind the silicon, away from the interaction point
  const double behind = -towardsIP;

  // distance from the silicon mid-plane to the middle of each material behind it
  const double dGlue = Constants::siliconThickness / 2 + Constants::epoxyThickness / 2;
  const double dCarbon = Constants::siliconThickness / 2 + Constants::epoxyThickness +
                        Constants::flatLaneCarbonBaseThickness / 2;

  unsigned nModulesTotal = 0;
  for (unsigned i_lane = 0; i_lane < nLanes; i_lane++) {
    const double x_mid = staveConfig.x_midpoints[i_lane];
    const bool onNearPlane = staveConfig.staveOnFront[i_lane];
    // mid-plane of the silicon, in the frame of the layer volume (the layer is shifted
    // away from the interaction point by z_offset_local, which is 0 for flat disks)
    const double z_si = towardsIP * ((onNearPlane ? halfDepth : -halfDepth) + z_offset_local);

    unsigned sensor_count = 0; // reset for each lane
    unsigned fill_idx = 0;
    for (const auto& fill : staveConfig.exactStaveFills[i_lane]) {
      // yStart is the bottom edge of the first sensor of the fill
      double y_bottom = fill.yStart;
      for (unsigned nSensorsInStack : fill.stackHeights) {
        double y_mid = y_bottom + Constants::sensor1x2_height / 2;
        for (unsigned i_sens = 0; i_sens < nSensorsInStack; i_sens++) {
          // (1) Silicon sensors: left and right of the 1x2
          addSingleSensorVolume(
            motherVolume, layerNumber, direction, i_lane, sensor_count,
            x_mid - sensorGap / 2 - Constants::active_width / 2, y_mid, z_si, true);
          addSingleSensorVolume(
            motherVolume, layerNumber, direction, i_lane, sensor_count + 1,
            x_mid + sensorGap / 2 + Constants::active_width / 2, y_mid, z_si, false);
          // (2) Epoxy glue layer between silicon and the carbon base
          addNx2GlueVolume(
            motherVolume, layerNumber, direction, i_lane, sensor_count,
            x_mid, y_mid, z_si + behind * dGlue, Constants::sensor1x2_height, "SiCarbon");
          y_mid += Constants::sensor1x2_height + sensorGap;
          sensor_count += 2; // same count for each material in the glued stack
          nModulesTotal++;
        }
        // next stack starts a stack gap above the top of this one
        y_bottom += nSensorsInStack * Constants::single_sensor_height +
                    (nSensorsInStack - 1) * sensorGap + stackGap;
      }
      // (3) Carbon base: one strip under the whole fill, from the bottom of its first stack to
      // the top of its last one (y_bottom is now one stack gap above the top)
      // The glue reaches half a module gap beyond the first and the last module (as the FPC does
      // on the large disks), so the strip does as well.
      const double y_lo = fill.yStart - Constants::moduleGap / 2;
      const double y_hi = y_bottom - stackGap + Constants::moduleGap / 2;
      addLaneCarbonStripVolume(
        motherVolume, layerNumber, direction, i_lane, fill_idx,
        x_mid, (y_lo + y_hi) / 2, z_si + behind * dCarbon, (y_hi - y_lo) / 2);
      fill_idx++;
    }
  }
  LOG(info) << "Flat-lane layout for layer " << layerNumber << " in direction " << direction
            << ": " << nLanes << " lanes, " << nModulesTotal << " 1x2 modules";
}

void FT3Module::create_layout_staveGeo(double mZ, int layerNumber, int direction,
                                      double Rin, double Rout, double z_offset_local,
                                      const Constants::StaveConfig& staveConfig,
                                      TGeoVolume* motherVolume)
{
  LOG(debug) << "FT3Module: create_layout_staveGeo - Direction "
            << direction << ", Layer " << layerNumber;

  // Middle disks: flat lanes on two z planes, no triangular carbon staves
  if (staveConfig.isFlatCorrugated) {
    create_layout_flatLanes(layerNumber, direction, z_offset_local, staveConfig, motherVolume);
    return;
  }

  auto& ft3Params = o2::ft3::FT3BaseParam::Instance();

  // First let's define some constants used throughout
  /*
   * we build the volume from the outside in, starting with the silicon,
   * then glue & materials towards the stave. Depending on direction,
   * the distance from the center will be mirrored.
   *
   * | SILICON SENSOR | GLUE | COPPER | KAPTON | GLUE |
   * --------------------------------------------------> z
   *
   * The FPC is the face of the stave: nothing carbon lies across the front, and
   * the two legs rise from the back of this stack. The trailing GLUE is the
   * layer that used to bond the FPC to a carbon plate; it is kept for now.
   *
   * Naturally, this will be mirrored for layers in the backwards direction,
   * such that the face of the sensors always face the interaction region.
   *
   * Currently, we stipulate that the default stave face is at local z=0,
   * that is then shifted by the half air thickness encapsulating the layer
   * to avoid overlaps with the air and services. All offsets are
   * calculated for backward direction (since that is a positive shift),
   * and then flipped for forward. At that point, the innermost/frontmost
   * stave face is at the edge of the air volume, so we shift it back a little
   * to make space for the sensor materials and a slight margin.
   */
  double totalSensorMaterialThickness =
    Constants::epoxyThickness + Constants::kaptonThickness + Constants::copperThickness +
    Constants::epoxyThickness + Constants::siliconThickness;
  double z_offset_to_stave_face = z_offset_local - totalSensorMaterialThickness - 0.1;
  double z_offset_to_glue_Ka =
    z_offset_to_stave_face + Constants::epoxyThickness / 2;
  double z_offset_to_kapton =
    z_offset_to_stave_face + Constants::epoxyThickness +
    Constants::kaptonThickness / 2;
  double z_offset_to_copper =
    z_offset_to_stave_face + Constants::epoxyThickness +
    Constants::kaptonThickness + Constants::copperThickness / 2;
  double z_offset_to_glue_Si =
    z_offset_to_stave_face + Constants::epoxyThickness + Constants::kaptonThickness +
    Constants::copperThickness + Constants::epoxyThickness / 2;
  double z_offset_to_silicon =
    z_offset_to_stave_face + Constants::epoxyThickness +
    Constants::kaptonThickness + Constants::copperThickness +
    Constants::epoxyThickness + Constants::siliconThickness / 2;

  // initialise all y_positions, vector over all staves/columns
  std::vector<PosNegPositionTypes> y_positionsPosNeg;
  // stave triangle cross sections are the same for every stave (direction based)
  std::array<std::array<double, 10>, 2> staveLegs = buildStaveLegs(direction);
  unsigned staveVolumeCount = 0;
  /*
   * Either read the module positions out of the tabulated layout, or work them
   * out here from the layer radii and the stave length. Both create the stave
   * volumes and leave the module positions in y_positionsPosNeg, so the sensor
   * placement below does not care which of the two ran.
   *
   * A disc without a tabulated layout falls back to the greedy fill even when
   * the parameter is set, so that the discs which do have one can use it.
   */
  if (ft3Params.useExactStavePlacement && !staveConfig.exactStaveFills.empty()) {
    build_staves_exact(motherVolume, layerNumber, direction, staveConfig, staveLegs,
                      z_offset_to_stave_face, y_positionsPosNeg, staveVolumeCount);
  } else {
    build_staves_greedy(motherVolume, layerNumber, direction, Rin, Rout, staveConfig,
                        staveLegs, z_offset_to_stave_face, y_positionsPosNeg,
                        staveVolumeCount);
  }

  // Create volumes for the sensors and the support materials on top of the stave
  for (unsigned i_stave = 0; i_stave < staveConfig.x_midpoints.size(); i_stave++) {
    double x_mid = staveConfig.x_midpoints[i_stave];
    int staveID = Constants::staveIdxToID(i_stave, staveConfig.x_midpoints.size());
    /*
     * Declare an offset multiplier for the z offsets, used for distinguishing
     * sensors facing either forward or backward.
     *
     * In the stave layout, all sensors face inward, and isFront
     * refers to whether a stave is shifted backwards or not. Thus,
     * we decide the offset multiplier only with direction, to
     * keep the face facing inwards.
     */
    bool isFront;
    if (direction == 1) { // direction = 1 is forward
      isFront = staveConfig.staveOnFront[i_stave];
    } else {
      isFront = !(staveConfig.staveOnFront[i_stave]);
    }
    int z_offset_multiplier = (direction == 1) ? -1 : 1;

    // Get whether the stave is shifted for staggering or not
    double z_stave_shift = 0;
    if (!staveConfig.staveOnFront[i_stave]) {
      // in forward direction, shifting backwards means +z shift
      z_stave_shift = (direction == 1) ? Constants::z_offsetStave(staveConfig.x_midpoint_spacing)
                                      : -Constants::z_offsetStave(staveConfig.x_midpoint_spacing);
    }

    unsigned sensor_count = 0; // reset for each stave
    for (int y_sign = -1; y_sign < 2; y_sign += 2) {
      // place sensors at positive and negative y
      // recall for exact placement the first entry is filled, second is empty
      // (this has no effect on the placement as it loops over all positions)
      const auto& positions = (y_sign == 1) ? y_positionsPosNeg[i_stave].first
                                            : y_positionsPosNeg[i_stave].second;
      // define starting midpoint: y = y_start +- distance to middle of sensor
      for (unsigned i_y_pos = 0; i_y_pos < positions.size(); i_y_pos++) {
        // place FCP layers for the whole module, with gaps included and then sensors on top (z)
        double moduleHeight = Constants::getStackHeight(positions[i_y_pos].second);
        double y_mid_module = positions[i_y_pos].first + y_sign * moduleHeight / 2;
        // ------------ (2) Epoxy glue layer between silicon and copper (FPC) ------------
        addNx2GlueVolume(
          motherVolume, layerNumber, direction, i_stave, sensor_count,
          x_mid, y_mid_module, z_offset_to_glue_Si * z_offset_multiplier + z_stave_shift,
          moduleHeight, "SiCu");
        // ------------ (3) Copper layer (FPC) ------------
        addNx2CopperVolume(
          motherVolume, layerNumber, direction, i_stave, sensor_count,
          x_mid, y_mid_module, z_offset_to_copper * z_offset_multiplier + z_stave_shift,
          moduleHeight);
        // ------------ (4) Kapton layer (FPC) ------------
        addNx2KaptonVolume(
          motherVolume, layerNumber, direction, i_stave, sensor_count,
          x_mid, y_mid_module, z_offset_to_kapton * z_offset_multiplier + z_stave_shift,
          moduleHeight);
        // ------------ (5) Epoxy glue layer between stave and Kapton ------------
        // TODO: THIS WILL BE REMOVED SOON! THE STAVE FACE IS THE PCB
        addNx2GlueVolume(
          motherVolume, layerNumber, direction, i_stave, sensor_count,
          x_mid, y_mid_module, z_offset_to_glue_Ka * z_offset_multiplier + z_stave_shift,
          moduleHeight, "CarbonKapton");

        // increment to next sensor: (height + gap of one sensor)
        double y_mid_sensor = positions[i_y_pos].first + y_sign * Constants::sensor1x2_height / 2;
        for (unsigned i_sens = 0; i_sens < positions[i_y_pos].second; i_sens++) {
          TGeoVolume* sensor;
          // ------------ (1) Silicon sensor ------------
          // left single sensor of the 1x2: place right edge half of sensor gap from center
          double z_mid = z_offset_to_silicon * z_offset_multiplier + z_stave_shift;
          addSingleSensorVolume(
            motherVolume, layerNumber, direction, i_stave, sensor_count,
            x_mid - Constants::sensor1x2_gap / 2 - Constants::active_width / 2,
            y_mid_sensor, z_mid, true);
          // right single sensor of the 1x2: place left edge half of sensor gap from center
          addSingleSensorVolume(
            motherVolume, layerNumber, direction, i_stave, sensor_count + 1,
            x_mid + Constants::sensor1x2_gap / 2 + Constants::active_width / 2,
            y_mid_sensor, z_mid, false);
          y_mid_sensor += y_sign * (Constants::sensor1x2_height + Constants::sensor1x2_gap);
          sensor_count += 2; // same count for each material in the glued stack of materials
        } // sensors in stack
      } // for y_sign (writing of positive or negative y positions)
    } // i_y_pos
  } // i_stave
}

void FT3Module::create_layout(double mZ, int layerNumber, int direction, double Rin, double Rout, double overlap, const std::string& face, const std::string& layout_type, TGeoVolume* motherVolume)
{

  LOG(debug) << "FT3Module: create_layout - Layer " << layerNumber << ", Direction " << direction << ", Face " << face;
  TGeoManager* geoManager = gGeoManager;

  TGeoMedium* siliconMed = getMedium(Materials::MaterialID::Silicon);
  TGeoMedium* copperMed = getMedium(Materials::MaterialID::Copper);
  TGeoMedium* kaptonMed = getMedium(Materials::MaterialID::Kapton);
  TGeoMedium* epoxyMed = getMedium(Materials::MaterialID::Epoxy);
  TGeoMedium* AluminumMed = getMedium(Materials::MaterialID::Aluminum);

  // double sensor_width = 2.5;
  // double sensor_height = 9.6;
  // double active_width = 2.3;
  // double active_height = 9.6;

  double sensor_width = 5.0;
  double sensor_height = 9.6;
  double inactive_width = 0.2; // per side
  double active_width = 4.6;
  double active_height = 9.6;

  double silicon_thickness = 0.01;
  double copper_thickness = 0.006;
  double kapton_thickness = 0.03;
  double epoxy_thickness = 0.0012;

  double carbonFiberThickness = 0.01;

  double foamSpacingThickness = 1.0;

  int dist_offset = 0;

  double x_offset;
  double y_offset;

  double z_offset = (face == "front") ? -foamSpacingThickness / 2.0 - carbonFiberThickness : foamSpacingThickness / 2.0 + carbonFiberThickness;

  // offset correction
  if (sensor_height == 3.2 && sensor_width == 2.5) {
    x_offset = 0.8;
    y_offset = 1.5;
  } else if (sensor_height == 19.2 && sensor_width == 5) {
    x_offset = 0.7;
    y_offset = 9;
  } else {
    x_offset = sensor_width / 2;
    y_offset = sensor_height / 2;
  }

  double x_condition_min = 0;
  double x_condition_max = 0;
  double offset_Rin_lower = 0;
  double offset_Rin_upper = 0;
  bool adjust_bottom_y_pos = false;
  bool adjust_bottom_y_neg = false;
  double x_adjust_bottom_y_pos = 0;
  double bottom_y_pos_value = 0;
  double bottom_y_neg_value = 0;

  double Rin_offset = (sensor_height == 19.2) ? 1 : 0;
  double Rout_offset = (sensor_height == 19.2) ? 1 : 0;

  if (Rin == 7 && sensor_height == 9.6 && sensor_width == 5) {
    x_condition_min = -Rin - 2;
    x_condition_max = Rin;
    dist_offset = 2;
    adjust_bottom_y_pos = true;
    adjust_bottom_y_neg = true;
    x_adjust_bottom_y_pos = 3.5;
    bottom_y_pos_value = 3.5;
    bottom_y_neg_value = -3.5;
  } else if (Rin == 5 && sensor_height == 9.6 && sensor_width == 5) {
    x_condition_min = -Rin - 6;
    x_condition_max = Rin;
    adjust_bottom_y_pos = true;
    adjust_bottom_y_neg = true;
    x_adjust_bottom_y_pos = 3.5;
    bottom_y_pos_value = 3.5;
    bottom_y_neg_value = -3.5;
  } else if ((Rin == 5 || Rin == 7) && sensor_height == 19.2) {
    x_condition_min = -Rin - 3;
    x_condition_max = Rin - 0.2;
    dist_offset = 2;
    adjust_bottom_y_pos = false;
    adjust_bottom_y_neg = false;
  } else if (Rin == 5 && sensor_height == 3.2) {
    x_condition_min = -(Rin + 2.6);
    x_condition_max = Rin + 1.5;
    adjust_bottom_y_pos = true;
    adjust_bottom_y_neg = true;
    x_adjust_bottom_y_pos = 3.5;
    bottom_y_pos_value = 3.5;
    bottom_y_neg_value = -3.5;
  } else if (Rin == 7 && sensor_height == 3.2) {
    x_condition_min = -Rin - 1;
    x_condition_max = Rin - 0.2;
    adjust_bottom_y_pos = true;
    adjust_bottom_y_neg = true;
    x_adjust_bottom_y_pos = 3.5;
    bottom_y_pos_value = 3.5;
    bottom_y_neg_value = -3.5;
  } else if (Rin == 5 && sensor_height == 9.6 && sensor_width == 2.5) {
    x_condition_min = -(Rin + 2.6);
    x_condition_max = Rin;
    adjust_bottom_y_pos = true;
    adjust_bottom_y_neg = true;
    x_adjust_bottom_y_pos = 3.5;
    bottom_y_pos_value = 3.5;
    bottom_y_neg_value = -3.5;
  } else if (Rin == 7 && sensor_height == 9.6 && sensor_width == 2.5) {
    x_condition_min = -Rin - 2.6;
    x_condition_max = Rin + 1;
    dist_offset = 2;
    adjust_bottom_y_pos = true;
    adjust_bottom_y_neg = true;
    x_adjust_bottom_y_pos = 5.5;
    bottom_y_pos_value = 3.5;
    bottom_y_neg_value = -3.5;
  } else if (Rin == 10 && sensor_height == 9.6 && sensor_width == 5.0) {
    x_condition_min = -Rin - 4;
    x_condition_max = Rin;
    dist_offset = 2;
    adjust_bottom_y_pos = false;
    adjust_bottom_y_neg = false;
    x_adjust_bottom_y_pos = 3.5;
    bottom_y_pos_value = 3.5;
    bottom_y_neg_value = -3.5;
  } else if (Rin == 20 && sensor_height == 9.6 && sensor_width == 5.0) {
    x_condition_min = -Rin - 4;
    x_condition_max = Rin;
    dist_offset = 2;
    adjust_bottom_y_pos = false;
    adjust_bottom_y_neg = false;
    x_adjust_bottom_y_pos = 3.5;
    bottom_y_pos_value = 3.5;
    bottom_y_neg_value = -3.5;
  } else {
    LOG(warning) << "Different config - to determine offsets needed for " << "Rin = " << Rin << " ; sensor_height = " << sensor_height << " ; sensor_width = " << sensor_width << " layer " << layerNumber;
    x_condition_min = -Rin - sensor_width;
    x_condition_max = Rin;
    adjust_bottom_y_pos = false;
    adjust_bottom_y_neg = false;
  }

  offset_Rin_lower = Rin - Rin_offset;
  offset_Rin_upper = Rout + Rout_offset;

  std::set<std::pair<double, double>> placed_sensors;
  int sensor_count = 0;

  int placementCounter = 0;
  bool justSkipped = false;

  std::vector<double> X_positions;
  std::vector<int> justSkipped1;

  if (sensor_width == 2.5) {
    // logic for placement - x positions with complete overlap
    if (face == "front") {
      X_positions = {-63.4, -60.9, -54.2, -51.7, -45.0, -42.5, -35.8, -33.3, -26.6, -24.1, -17.4, -14.9,
                    -8.2, -5.7, 1.0, 3.5, 10.2, 12.7, 19.4, 21.9, 28.6, 31.1, 37.8, 40.3, 47.0, 49.5,
                    56.2, 58.7, 65.4};
      justSkipped1 = {1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
    } else if (face == "back") {
      X_positions = {-65.5, -58.8, -56.3, -49.6, -47.1, -40.4, -37.9, -31.2, -28.7, -22.0, -19.5, -12.8,
                    -10.3, -3.6, -1.1, 5.6, 8.1, 14.8, 17.3, 24.0, 26.5, 33.2, 35.7, 42.4, 44.9,
                    51.6, 54.1, 60.8, 63.3};
      justSkipped1 = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};
    }
  } else {
    if (Rin == 10 || Rin == 20) { // v3 paving, rough attempt
      float overlap = 0.3;
      // NB: these are left edges
      float X_start = -2.0 - 13.5 * (sensor_width - overlap);
      float X_start_pos = 2.0 - 0.5 * (sensor_width - overlap);
      if (face == "back") {
        X_start += (sensor_width - overlap);
        X_start_pos += (sensor_width - overlap);
      }
      while (X_start < -2) {
        X_positions.push_back(X_start);
        justSkipped1.push_back(1);
        X_start += 2 * (sensor_width - overlap);
      }
      while (X_start_pos < Rout + x_offset - sensor_width) {
        X_positions.push_back(X_start_pos);
        justSkipped1.push_back(1);
        X_start_pos += 2 * (sensor_width - overlap);
      }
    } else {
      // filling for sensors with 2x width, each row skipped
      if (face == "front") {
        X_positions = {-63.4, -54.2, -45, -35.8, -26.6, -17.4, -8.2, 1., 10.2, 19.4, 28.6, 37.8, 47., 56.2, 65.4};
        justSkipped1 = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      } else if (face == "back") {
        X_positions = {-58.8, -49.6, -40.4, -31.2, -22, -12.8, -3.6, 5.6, 14.8, 24, 33.2, 42.4, 51.6, 60.8};
        justSkipped1 = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      }
    }
  }

  if (layout_type == "rectangular") {

    double x_start = -Rout;
    double x_end = Rout;

    std::vector<double> x_positions;
    for (double x = x_start; x <= x_end; x += sensor_width) {
      x_positions.push_back(x);
    }

    int rowCounter = 0;
    const int rowsToAlternate = 2;

    for (size_t i = 0; i < X_positions.size(); ++i) {

      double x = X_positions[i];
      bool justSkippedValue = justSkipped1[i];

      std::vector<double> y_positions_positive;
      std::vector<double> y_positions_negative;

      for (double y = -Rout - Rin_offset; y <= Rout + Rin_offset; y += sensor_height) {
        std::vector<std::pair<double, double>> corners = {
          {x, y},
          {x + sensor_width, y},
          {x, y + sensor_height},
          {x + sensor_width, y + sensor_height}};

        bool within_bounds = std::all_of(corners.begin(), corners.end(), [&](const std::pair<double, double>& corner) {
          double cx = corner.first;
          double cy = corner.second;
          return (offset_Rin_lower <= std::sqrt(cx * cx + cy * cy) && std::sqrt(cx * cx + cy * cy) <= offset_Rin_upper);
        });

        if (within_bounds) {
          if (y >= 0) {
            y_positions_positive.push_back(y);
          } else {
            y_positions_negative.push_back(y);
          }
        }
      }

      // adjust y positions near inner circle for positive y
      if (x_condition_min <= x && x <= x_condition_max && !y_positions_positive.empty()) {
        double first_y_pos = y_positions_positive.front();
        double last_y_pos = y_positions_positive.back() - sensor_height;
        double top_y_pos = std::min(calculate_y_circle(x, Rout), calculate_y_circle(x + sensor_width, Rout));
        double bottom_y_pos = std::max(calculate_y_circle(x, Rin), calculate_y_circle(x + sensor_width, Rin));
        double top_distance_pos = top_y_pos - last_y_pos;

        if (adjust_bottom_y_pos && x > x_adjust_bottom_y_pos) {
          bottom_y_pos = bottom_y_pos_value;
        }

        double bottom_distance_pos = first_y_pos - bottom_y_pos;

        if (std::abs(top_distance_pos + bottom_distance_pos) >= sensor_height) {
          for (auto& y : y_positions_positive) {
            y -= bottom_distance_pos - 0.2;
          }
          y_positions_positive.push_back(y_positions_positive.back() + sensor_height);
        }
      }

      // adjust y positions near inner circle for negative y
      if (x_condition_min <= x && x <= x_condition_max && !y_positions_negative.empty()) {
        double first_y_neg = y_positions_negative.front();
        double last_y_neg = y_positions_negative.back() + sensor_height;
        double top_y_neg = -std::min(calculate_y_circle(x, Rout), calculate_y_circle(x + sensor_width, Rout));
        double bottom_y_neg = -std::max(calculate_y_circle(x, Rin), calculate_y_circle(x + sensor_width, Rin));
        double top_distance_neg = -(top_y_neg - first_y_neg);

        if (adjust_bottom_y_neg && x > x_adjust_bottom_y_pos) {
          bottom_y_neg = bottom_y_neg_value;
        }

        double bottom_distance_neg = -(last_y_neg - bottom_y_neg);

        top_distance_neg = std::abs(top_distance_neg);
        bottom_distance_neg = std::abs(bottom_distance_neg);
        std::sort(y_positions_negative.begin(), y_positions_negative.end());

        if (std::abs(top_distance_neg + bottom_distance_neg) >= sensor_height) {
          if (sensor_height == 19.2) {
            for (auto& y : y_positions_negative) {
              y -= bottom_distance_neg;
            }
          } else {
            for (auto& y : y_positions_negative) {
              y += bottom_distance_neg - 0.2;
            }
          }
          y_positions_negative.push_back(y_positions_negative.front() - sensor_height);
        }
      }

      // adjust positions for the rest of the disk
      if ((x < x_condition_min || x > x_condition_max) && !y_positions_negative.empty() && !y_positions_positive.empty()) {
        double first_y_neg = y_positions_negative.front();
        double last_y_pos = y_positions_positive.back() + sensor_height;
        double top_y_pos = std::min(calculate_y_circle(x, Rout), calculate_y_circle(x + sensor_width, Rout));
        double bottom_y_pos = -top_y_pos;

        double top_distance_pos = std::abs(top_y_pos - last_y_pos);
        double bottom_distance_pos = std::abs(first_y_neg - bottom_y_pos);

        if (top_distance_pos + bottom_distance_pos >= sensor_height) {
          for (auto& y : y_positions_positive) {
            y += top_distance_pos - 0.2;
          }
          for (auto& y : y_positions_negative) {
            y += top_distance_pos - 0.2;
          }
          double new_y = y_positions_negative.front() - sensor_height;

          if (static_cast<int>(new_y) > static_cast<int>(bottom_y_pos)) {
            y_positions_negative.push_back(new_y);
          }
        }

        // Make symmetric adjustments
        std::sort(y_positions_negative.begin(), y_positions_negative.end());
        std::sort(y_positions_positive.begin(), y_positions_positive.end());

        double first_y_pos = y_positions_negative.front();

        last_y_pos = y_positions_positive.back() + sensor_height;

        top_y_pos = std::min(calculate_y_circle(x, Rout), calculate_y_circle(x + sensor_width, Rout));
        bottom_y_pos = -top_y_pos;
        top_distance_pos = std::abs(top_y_pos - last_y_pos);
        bottom_distance_pos = std::abs(first_y_pos - bottom_y_pos);

        double Lb = (bottom_distance_pos + top_distance_pos) / 2;

        if (top_distance_pos < Lb) {
          double shift = Lb - top_distance_pos;
          for (auto& y : y_positions_negative) {
            y -= shift;
          }
          for (auto& y : y_positions_positive) {
            y -= shift;
          }
        } else if (top_distance_pos > Lb) {
          double shift = top_distance_pos - Lb;
          for (auto& y : y_positions_negative) {
            y += shift;
          }
          for (auto& y : y_positions_positive) {
            y += shift;
          }
        }
      }

      std::vector<double> y_positions = y_positions_positive;
      y_positions.insert(y_positions.end(), y_positions_negative.begin(), y_positions_negative.end());

      for (double y : y_positions) {

        int SiColor;
        double R_material_threshold = 0;

        if (placed_sensors.find({x, y}) == placed_sensors.end()) {
          placed_sensors.insert({x, y});
          TGeoVolume* sensor;

          double inactive_width = (sensor_width - active_width) / 2;
          double left_inactive_x_shift;
          double right_inactive_x_shift;
          double active_x_shift_sensor;

          if (face == "front") {

            double active_x_shift, inactive_x_shift;

            if (justSkippedValue) {
              active_x_shift = x + inactive_width / 2;
              active_x_shift_sensor = active_x_shift + inactive_width;

              inactive_x_shift = x - active_width / 2 + inactive_width / 2;
            } else {
              active_x_shift = x - inactive_width / 2;
              active_x_shift_sensor = active_x_shift - inactive_width;

              inactive_x_shift = x + active_width / 2 - inactive_width / 2;
            }

            double inactive_x_shift_left, inactive_x_shift_right;

            if (sensor_width == 5.0) {

              inactive_x_shift_left = x - sensor_width / 2 + inactive_width;
              inactive_x_shift_right = x + sensor_width / 2;
            }

            std::vector<std::pair<double, double>> corners_shifted = {
              {x, y},
              {x + sensor_width, y},
              {x, y + sensor_height},
              {x + sensor_width, y + sensor_height}};

            bool within_bounds = true;
            for (const auto& corner : corners_shifted) {
              double cx = corner.first;
              double cy = corner.second;
              double dist = std::sqrt(cx * cx + cy * cy);

              if (Rin > dist || dist >= Rout) {
                within_bounds = false;
                break;
              }
            }

            if (within_bounds) {

              double r_squared = (x + x_offset) * (x + x_offset) + (y + y_offset) * (y + y_offset);

              if (r_squared < R_material_threshold * R_material_threshold) {
                silicon_thickness = 0.005;
                copper_thickness = 0.00475;
                kapton_thickness = 0.03;
                epoxy_thickness = 0.0012;

                SiColor = kOrange;
              } else {
                silicon_thickness = 0.01;
                copper_thickness = 0.006;
                kapton_thickness = 0.03;
                epoxy_thickness = 0.0012;

                SiColor = kGreen;
              }

              if (sensor_width == 2.5) {
                // silicon
                std::string sensor_name = "FT3Sensor_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(sensor_name.c_str(), siliconMed, active_width / 2, active_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(SiColor);
                sensor->SetFillColorAlpha(SiColor, 0.4);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(active_x_shift_sensor + x_offset, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness - copper_thickness - epoxy_thickness - silicon_thickness / 2));

                std::string inactive_name = "FT3inactive_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(inactive_name.c_str(), siliconMed, (sensor_width - active_width) / 2, sensor_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(kRed);
                sensor->SetFillColorAlpha(kRed, 1.0);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + inactive_x_shift, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness - copper_thickness - epoxy_thickness - silicon_thickness / 2));

              } else {

                std::string sensor_name = "FT3Sensor_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(sensor_name.c_str(), siliconMed, active_width / 2, sensor_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(SiColor);
                sensor->SetFillColorAlpha(SiColor, 0.4);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + x + inactive_width / 2, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness - copper_thickness - epoxy_thickness - silicon_thickness / 2));

                std::string inactive_name_left = "FT3inactive_left_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(inactive_name_left.c_str(), siliconMed, inactive_width / 2, sensor_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(kRed);
                sensor->SetFillColorAlpha(kRed, 1.0);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + inactive_x_shift_left, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness - copper_thickness - epoxy_thickness - silicon_thickness / 2));

                std::string inactive_name_right = "FT3inactive_right_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(inactive_name_right.c_str(), siliconMed, inactive_width / 2, sensor_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(kRed);
                sensor->SetFillColorAlpha(kRed, 1.0);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + inactive_x_shift_right, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness - copper_thickness - epoxy_thickness - silicon_thickness / 2));
              }

              // silicon-to-FPC epoxy glue
              std::string glue_up_name = "FT3glue_up_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
              sensor = geoManager->MakeBox(glue_up_name.c_str(), epoxyMed, sensor_width / 2, sensor_height / 2, epoxy_thickness / 2);
              sensor->SetLineColor(kBlue);
              sensor->SetFillColorAlpha(kBlue, 1.0);
              motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + active_x_shift, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness - copper_thickness - epoxy_thickness / 2));

              if (r_squared < R_material_threshold * R_material_threshold) {
                std::string alu_name = "FT3aluminum_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(alu_name.c_str(), AluminumMed, sensor_width / 2, sensor_height / 2, copper_thickness / 2);
                sensor->SetLineColor(kBlack);
                sensor->SetFillColorAlpha(kBlack, 0.4);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(active_x_shift + x_offset, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness - copper_thickness / 2));

              } else {
                std::string copper_name = "FT3copper_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(copper_name.c_str(), copperMed, sensor_width / 2, sensor_height / 2, copper_thickness / 2);
                sensor->SetLineColor(kBlack);
                sensor->SetFillColorAlpha(kBlack, 0.4);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(active_x_shift + x_offset, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness - copper_thickness / 2));
              }

              // kapton
              std::string fpc_name = "FT3fpc_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
              sensor = geoManager->MakeBox(fpc_name.c_str(), kaptonMed, sensor_width / 2, sensor_height / 2, kapton_thickness / 2);
              sensor->SetLineColor(kGreen);
              sensor->SetFillColorAlpha(kGreen, 0.4);
              motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(active_x_shift + x_offset, y + y_offset, mZ + z_offset - epoxy_thickness - kapton_thickness / 2));

              // FPC-to-support epoxy glue
              std::string glue_down_name = "FT3glue_down_front_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
              sensor = geoManager->MakeBox(glue_down_name.c_str(), epoxyMed, sensor_width / 2, sensor_height / 2, epoxy_thickness / 2);
              sensor->SetLineColor(kBlue);
              sensor->SetFillColorAlpha(kBlue, 1.0);
              motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + active_x_shift, y + y_offset, mZ + z_offset - epoxy_thickness / 2));
            }
          } else {
            double x_shifted = x;
            double inactive_x_shift, active_x_shift;
            double active_x_shift_sensor;

            if (justSkippedValue) {
              active_x_shift = x + inactive_width / 2;
              active_x_shift_sensor = active_x_shift + inactive_width;

              inactive_x_shift = x - active_width / 2 + inactive_width / 2;
            } else {
              active_x_shift = x - inactive_width / 2;
              active_x_shift_sensor = active_x_shift - inactive_width;

              inactive_x_shift = x + active_width / 2 - inactive_width / 2;
            }

            double inactive_x_shift_left, inactive_x_shift_right;

            if (sensor_width == 5.0) {

              inactive_x_shift_left = x - sensor_width / 2 + inactive_width;
              inactive_x_shift_right = x + sensor_width / 2;
            }

            std::vector<std::pair<double, double>> corners_shifted = {
              {x_shifted, y},
              {x_shifted + sensor_width, y},
              {x_shifted, y + sensor_height},
              {x_shifted + sensor_width, y + sensor_height}};

            bool within_bounds = true;
            for (const auto& corner : corners_shifted) {
              double cx = corner.first;
              double cy = corner.second;
              double dist = std::sqrt(cx * cx + cy * cy);

              if (Rin > dist + dist_offset || dist >= Rout) {
                within_bounds = false;
                break;
              }
            }

            if (within_bounds) {

              double r_squared = (x + x_offset) * (x + x_offset) + (y + y_offset) * (y + y_offset);

              if (r_squared < R_material_threshold * R_material_threshold) {
                silicon_thickness = 0.005;
                copper_thickness = 0.00475; // thinner -> + replaced by alu
                kapton_thickness = 0.03;
                epoxy_thickness = 0.0006;

                SiColor = kOrange;
              } else {
                silicon_thickness = 0.01;
                copper_thickness = 0.006;
                kapton_thickness = 0.03;
                epoxy_thickness = 0.0012;

                SiColor = kGreen;
              }

              // FPC-to-support epoxy glue
              std::string glue_down_name = "FT3glue_down_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
              sensor = geoManager->MakeBox(glue_down_name.c_str(), epoxyMed, sensor_width / 2, sensor_height / 2, epoxy_thickness / 2);
              sensor->SetLineColor(kBlue);
              sensor->SetFillColorAlpha(kBlue, 1.0);
              motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + active_x_shift, y + y_offset, mZ + z_offset + epoxy_thickness / 2));

              // Kapton
              std::string fpc_name = "FT3fpc_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
              sensor = geoManager->MakeBox(fpc_name.c_str(), kaptonMed, sensor_width / 2, sensor_height / 2, kapton_thickness / 2);
              sensor->SetLineColor(kGreen);
              sensor->SetFillColorAlpha(kGreen, 0.4);
              motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(active_x_shift + x_offset, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness / 2));

              if (r_squared < R_material_threshold * R_material_threshold) {
                // replace copper with alu
                std::string alu_name = "FT3aluminum_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(alu_name.c_str(), AluminumMed, sensor_width / 2, sensor_height / 2, copper_thickness / 2);
                sensor->SetLineColor(kBlack);
                sensor->SetFillColorAlpha(kBlack, 0.4);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(active_x_shift + x_offset, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness + copper_thickness / 2));

              } else {
                std::string copper_name = "FT3copper_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(copper_name.c_str(), copperMed, sensor_width / 2, sensor_height / 2, copper_thickness / 2);
                sensor->SetLineColor(kBlack);
                sensor->SetFillColorAlpha(kBlack, 0.4);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(active_x_shift + x_offset, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness + copper_thickness / 2));
              }

              // silicon-to-FPC epoxy glue
              std::string glue_up_name = "FT3glue_up_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
              sensor = geoManager->MakeBox(glue_up_name.c_str(), epoxyMed, sensor_width / 2, sensor_height / 2, epoxy_thickness / 2);
              sensor->SetLineColor(kBlue);
              sensor->SetFillColorAlpha(kBlue, 1.0);
              motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + active_x_shift, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness + copper_thickness + epoxy_thickness / 2));

              if (sensor_width == 2.5) {

                std::string sensor_name = "FT3Sensor_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(sensor_name.c_str(), siliconMed, active_width / 2, active_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(SiColor);
                sensor->SetFillColorAlpha(SiColor, 0.4);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(active_x_shift_sensor + x_offset, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness + copper_thickness + epoxy_thickness + silicon_thickness / 2));

                std::string inactive_name = "FT3inactive_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(inactive_name.c_str(), siliconMed, (sensor_width - active_width) / 2, sensor_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(kRed);
                sensor->SetFillColorAlpha(kRed, 1.0);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + inactive_x_shift, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness + copper_thickness + epoxy_thickness + silicon_thickness / 2));

              } else {
                // active (4.6 cm centered)
                std::string sensor_name = "FT3Sensor_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(sensor_name.c_str(), siliconMed, active_width / 2, sensor_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(SiColor);
                sensor->SetFillColorAlpha(SiColor, 0.4);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + x_shifted + inactive_width / 2, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness + copper_thickness + epoxy_thickness + silicon_thickness / 2));

                // left inactive strip
                std::string inactive_name_left = "FT3inactive_left_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(inactive_name_left.c_str(), siliconMed, inactive_width / 2, sensor_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(kRed);
                sensor->SetFillColorAlpha(kRed, 1.0);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + inactive_x_shift_left, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness + copper_thickness + epoxy_thickness + silicon_thickness / 2));

                // right inactive strip
                std::string inactive_name_right = "FT3inactive_right_back_" + std::to_string(layerNumber) + "_" + std::to_string(direction) + "_" + std::to_string(sensor_count);
                sensor = geoManager->MakeBox(inactive_name_right.c_str(), siliconMed, inactive_width / 2, sensor_height / 2, silicon_thickness / 2);
                sensor->SetLineColor(kRed);
                sensor->SetFillColorAlpha(kRed, 1.0);
                motherVolume->AddNode(sensor, sensor_count++, new TGeoTranslation(x_offset + inactive_x_shift_right, y + y_offset, mZ + z_offset + epoxy_thickness + kapton_thickness + copper_thickness + epoxy_thickness + silicon_thickness / 2));
              }
            }
          }
        }
      }

      rowCounter++;
    }
  }
  LOG(debug) << "FT3Module: done create_layout";
}

void FT3Module::createModule(double mZ, int layerNumber, int direction, double Rin, double Rout, double overlap, const std::string& face, const std::string& layout_type, TGeoVolume* motherVolume)
{

  LOG(debug) << "FT3Module: createModule - Layer " << layerNumber << ", Direction " << direction << ", Face " << face;
  create_layout(mZ, layerNumber, direction, Rin, Rout, overlap, face, layout_type, motherVolume);
  LOG(debug) << "FT3Module: done createModule";
}

void FT3Module::createModule_staveGeo(double mZ, int layerNumber, int direction,
                                      double Rin, double Rout, double z_offset_local,
                                      const Constants::StaveConfig& staveConfig,
                                      TGeoVolume* motherVolume)
{
  LOG(debug) << "FT3Module: createModule_staveGeo - Layer " << layerNumber
            << " at z=" << mZ << ", Direction " << direction;
  create_layout_staveGeo(mZ, layerNumber, direction, Rin, Rout,
                        z_offset_local, staveConfig, motherVolume);
  LOG(debug) << "FT3Module: done createModule_staveGeo";
}
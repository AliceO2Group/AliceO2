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

/// \file FT3ModuleConstants.h
/// \brief Definition of various constants for tiling the modules of sensors
///
/// The materials themselves live in FT3Materials.h.

#ifndef FT3MODULECONSTANTS_H
#define FT3MODULECONSTANTS_H

#include <vector>
#include <map>
#include <TMath.h>

namespace o2::ft3::ModuleConstants
{
/* CURRENT STATUS:
 * 25x29mm sensors, 1.5mm inactive on one side
 * Most granular layout is 1x2 sensors, where the one on the right has the inactive region
 * on the right, and the one on the left has the inactive region on the left.
 * Sensors are 0.2mm apart everywhere: between the L&R sensors of a 1x2, between
 * neighbouring 1x2 rows within a stack, and between neighbouring stacks, the last of
 * which is carried as 0.1mm at each end of a stack. By default, we assume the stack
 * gap to be ABOVE the most recently placed module.
 *
 * |<- 25mm ->||<- 25mm ->|
 * _______________________
 * ------------------------  0.1mm gap above
 * | |        ||        | |
 * | |        ||        | |
 * | |        ||        | |
 * | |        ||        | |  29mm sensor height
 * | |        ||        | |
 * | |        ||        | |
 * ------------------------  0.1mm gap below
 *            ^
 *            |
 *   0.2mm gap in the middle
 */
// First set all layout constants for the rest of the function
const double single_sensor_width = 2.5;
const double single_sensor_height = 2.9;
const double inactive_width = 0.15;
const double sensor1x2_gap = 0.020; // gap between L&R sensors in 1x2, and between sensors in a stack
const double moduleGap = 0.020;     // gap between 2xN module stacks

const double active_width = single_sensor_width - inactive_width;
const double active_height = single_sensor_height;

const double sensor1x2_width = 2 * single_sensor_width + sensor1x2_gap;
const double sensor1x2_height = single_sensor_height;
const std::vector<unsigned> kSensorsPerStack = {4, 2, 1};
inline const double getStackHeight(unsigned nSensorsPerStack)
{
  return nSensorsPerStack * sensor1x2_height +
         (nSensorsPerStack - 1) * sensor1x2_gap;
}

// small helper function to get 1-indexed stave ID, counting from the middle outwards,
// with negative IDs on the left and positive IDs on the right
inline const int staveIdxToID(int staveIdx, unsigned nStavesPerDisc)
{
  unsigned nStavesOneSide = nStavesPerDisc / 2;
  bool isRight = staveIdx >= nStavesOneSide;
  return staveIdx - nStavesOneSide + isRight;
}

/*
 * Stave x midpoints follow from their number and spacing: they are spread
 * symmetrically about x=0, so an even count leaves a gap on the axis rather
 * than putting a stave on it. Deriving them keeps the spacing and the
 * positions from drifting apart.
 */
inline std::vector<double> makeStaveXMidpoints(unsigned nStaves, double spacing)
{
  std::vector<double> midpoints(nStaves);
  for (unsigned i = 0; i < nStaves; i++) {
    midpoints[i] = (i - (nStaves - 1) / 2.0) * spacing;
  }
  return midpoints;
}

/*
 * Staves alternate between the front and the back of the disc so that
 * neighbours can overlap in x without touching, staggered in z by
 * z_offsetStave. Starting at 0 puts the leftmost stave at the back.
 */
inline std::vector<bool> makeStaveOnFront(unsigned nStaves)
{
  std::vector<bool> staveOnFront(nStaves);
  for (unsigned i = 0; i < nStaves; i++) {
    staveOnFront[i] = i % 2;
  }
  return staveOnFront;
}

// material properties
const double siliconThickness = 0.01;
const double copperThickness = 0.006;
const double kaptonThickness = 0.03;
const double epoxyThickness = 0.0012;
// To get the effective carbon thickness we add the areal densities of
// (1) 40um Graphite (84g/m^2)
// (2) 30um Carbon Fibre UMS40 weave (19g/m^2)
// (3) 2x100um Carbon Fibre HS40 (2x65g/m^2)
// (4) 200um PEI Foam (42g/m^2)
// (5) 2x100um Carbon Fibre HS40 (2x65g/m^2)
//     Does not cover the whole stave, so (3) and (5) are combined as just one layer
// (6) 30um Carbon Fibre UMS40 Weave (19g/m^2)
// Material budget x/X0 = sum(sigma_i / X0_i), with sigma_i the areal densities
// above (1 g/m^2 = 1e-4 g/cm^2) and X0_i in g/cm^2 (PDG: carbon 42.7, PEI ~41).
const double staveMaterialBudget =
  (84. + 19. + 2 * 65. + 19.) * 1e-4 / 42.7 // graphite + carbon fibre
  + 42. * 1e-4 / 41.;                       // PEI foam
// for the eff. thickness, we use the CarbonFiber X0 = 27 cm from FT3Materials.h
const double effectiveCarbonThickness_Stave = staveMaterialBudget * 27.0; // ~187 um

/*
 * Flat (middle) disks. Every lane is a flat stack, from the silicon backwards (away from the IP):
 *   silicon | glue | FPC (copper, then kapton) | glue | carbon plate | glue | corrugated sheet
 * The plate is one continuous strip per fill, wider than the FPC by flatLaneOverhang on each
 * side. The overhang of the plate rests, through a layer of glue, on the flats of one
 * continuous corrugated carbon sheet that runs across all lanes (see FT3Module::create_layout_flatLanes).
 * The FPC (and its two layers of glue) is a module wide, 54.4 mm: the silicon with its periphery, plus the
 * 2.1 mm bond area on each side. The flats of the sheet reach under the overhang of the plate, through
 * the same depth as the FPC, so the FPC must end before them.
 */
// The FPC and the sensors are the same on all disks, so the flat lanes use the same copper and kapton as the staves
const double flatLaneFpcCopperThickness = copperThickness;
const double flatLaneFpcKaptonThickness = kaptonThickness;
const double flatLaneFpcThickness = flatLaneFpcCopperThickness + flatLaneFpcKaptonThickness; // 360 um
const double flatLaneGlueThickness = epoxyThickness;                                         // between all layers of the stack
const double flatLaneCarbonBaseThickness = effectiveCarbonThickness_Stave;                   // the plate, for now keep same as OD
const double flatLaneSheetThickness = effectiveCarbonThickness_Stave;                        // the corrugated sheet, for now keep same as OD
const double flatLaneOverhang = 0.29;                                                        // plate beyond the FPC, each side (2.9 mm)
const double flatLaneSheetReach = 0.06;                                                      // the flats of the sheet reach this far under the overhang
const double flatLaneSheetMinClearance = 0.005;                                              // the sheet must stay 50 um clear of the silicon
// distance from the silicon back face to the front face of the plate (towards the sheet side)
const double flatLaneStackToPlate = 2 * flatLaneGlueThickness + flatLaneFpcThickness;
// everything behind the silicon mid-plane, up to the back of the plate
const double flatLaneStackBehindSilicon = siliconThickness / 2 + flatLaneStackToPlate + flatLaneCarbonBaseThickness;
const double staveOpeningAngle = 60 * TMath::DegToRad();
const double sinTheta = TMath::Sin(staveOpeningAngle / 2);
const double cosTheta = TMath::Cos(staveOpeningAngle / 2);
const double alpha = TMath::Pi() / 2 - staveOpeningAngle / 2; // bottom angles
const double staveSensorGap = 0.21;                           // 2.1mm bonding region on each side: 54.4mm stave width
const double staveWidth = sensor1x2_width + 2 * staveSensorGap;
const double flatLaneFpcWidth = staveWidth;                                // FPC and its glue: 54.4 mm
const double flatLanePlateWidth = flatLaneFpcWidth + 2 * flatLaneOverhang; // the plate: 60.2 mm
/*
 * The stave is created from two carbon legs, and the FPC is its face -- being glued
 * onto carbon wings that stick out:
 * _      _  <-- wings
 *  \    /
 *   \  /  <-- legs
 *    \/
 */
const double staveLegLength = 3.76;
const double staveLegHalfSpan = staveLegLength * sinTheta; // foot, from x = 0
const double staveHeight = staveLegLength * cosTheta;      // apex, behind the face
/*
 * Now describe the offset of every other stave in z to avoid overlaps. The
 * horizontal bars are the FPC faces, the Vs the legs behind them.
 * ________      ________
 *  \    /________\    /   | <-- z_offsetStave
 *   \  /  \    /  \  /
 *    \/    \  /    \/
 *           \/
 */
const double staveFaceThickness = 0.05; // more than combined thickness of FCP (~470um)
const double staveStackThickness = staveFaceThickness + effectiveCarbonThickness_Stave;

// If midpoint spacing becomes non constant, this becomes a function
inline const double z_offsetStave(double x_midpoint_spacing)
{
  const double legSlope = staveHeight / staveLegHalfSpan;
  const double faceOverhang = staveWidth / 2 + staveLegHalfSpan - x_midpoint_spacing;
  return TMath::Max(legSlope * faceOverhang + staveStackThickness, staveStackThickness);
}

/*
 * One uninterrupted fill of 2xN modules along a stave.
 *
 * yStart is the y of the BOTTOM edge of the first module; modules follow
 * upwards, each separated from the previous one by moduleGap. Nothing is
 * mirrored: the layout is symmetric about the y-axis (stave +-ID) but NOT
 * about the x-axis, so every fill states its own y explicitly.
 *
 * A stave that the beam pipe cuts in two therefore carries two fills, one
 * below the hole and one above it, each with its own yStart.
 */
struct StaveFill {
  const double yStart;
  const std::vector<unsigned> stackHeights;
};

// Struct for stave position configuration (varies between ML/OT)
struct StaveConfig {
  const unsigned isML; // whether this config is for ML or OT
  /*
   * Constants for staves are written for both positive
   * and negative x even though they are just mirrored now,
   * because there might be design changes in the future
   * that require a non-mirrored layout, making it easier to
   * change here if so required, even though it looks uglier now.
   *
   * The second element in the mapping pair is whether the stave
   * with a certain ID should be mirrored around the x-axis.
   */
  // map from Stave ID (1-indexed from other documents) to midpoint
  // Do NOT add any zero midpoints, this is taken off separately
  const std::map<int, std::pair<double, bool>>& staveID_to_y_midpoint;
  // lengths of staves, their midpoint, and their face
  const std::vector<double>& y_lengths;
  const std::vector<double>& x_midpoints;
  const double x_midpoint_spacing;
  // whether staves can be placed outside of nominal radii
  const double maxToleranceInner;
  const double maxToleranceOuter;
  // which side of the disc do we place the stave?
  // kSegmentedStave: staggering staves in z (see z_offsetStave)
  // accessed via stave index, NOT stave ID
  const std::vector<bool>& staveOnFront;
  /*
   * Tabulated module layout, used when FT3Base.useExactStavePlacement is set.
   * One entry per stave, indexed like x_midpoints (NOT by stave ID), holding
   * that stave's fills: one for a stave reaching across y=0, two for a stave
   * split by the beam pipe.
   */
  const std::vector<std::vector<StaveFill>>& exactStaveFills;
  /*
   * Flat corrugated lanes (middle disks) instead of triangular staves: every stave is a
   * flat lane of modules on one of two z planes, corrugationDepth apart (staveOnFront picks
   * the plane: true is the plane closer to the interaction point), and neighbouring lanes
   * overlap in x. For such a config staveTriangleHeight and z_offsetStave do not apply.
   * laneSensorGap and laneStackGap are the gaps used to place the modules of a flat lane:
   * between sensors inside a stack, and between stacks along the lane.
   * All of these default to the triangular-stave behaviour used by the outer disks.
   */
  const bool isFlatCorrugated = false;
  const double corrugationDepth = 0.;
  const double laneSensorGap = sensor1x2_gap;
  const double laneStackGap = moduleGap;
};

namespace OT_StavePositions
{
/*
 * Staves that the beam pipe cuts in two, built as two pieces on +-y_midpoint.
 * Do NOT add any zero midpoints, this is taken off separately.
 */
const std::map<int, std::pair<double, bool>> staveID_to_y_midpoint = {
  {-4, {37.463, true}},
  {-3, {40.103, true}},
  {-2, {41.576, true}},
  {-1, {44.147, true}},
  {1, {44.147, true}},
  {2, {41.576, true}},
  {3, {40.103, true}},
  {4, {37.463, true}}};
/*
 * Length of one stave piece: for a stave in staveID_to_y_midpoint that is one
 * of its two pieces, otherwise the whole stave centred on y=0. Trimmed to the
 * modules in exactStaveFills, which the carbon overhangs by 100 um at each end,
 * rounded up to the nearest 10 um.
 */
const std::vector<double> y_lengths = {
  35.06, 58.42, 75.94, 87.62,
  96.38, 105.14, 113.9, 119.74,
  122.66, 128.5, 131.667, 58.42,
  55.5, 52.58, 49.66, 49.66,
  52.58, 55.5, 58.42, 131.667,
  128.5, 122.66, 119.74, 113.9,
  105.14, 96.38, 87.62, 75.94,
  58.42, 35.06};
const unsigned nStaves = 30; // y_lengths, staveOnFront and exactStaveFills follow this
const double x_midpoint_spacing = 4.52;
const std::vector<double> x_midpoints = makeStaveXMidpoints(nStaves, x_midpoint_spacing);
const double maxToleranceInner = 5.;  // intrusion the tiling below was solved with
const double maxToleranceOuter = 2.5; // extrusion the tiling below was solved with
const std::vector<bool> staveOnFront = makeStaveOnFront(nStaves);
/*
 * From the disk optimiser: stave width 5.44cm, overlap 0.92cm, with intrusion
 * <= 5cm and extrusion <= 2.5cm
 *
 * yStart is the bottom of the first SENSOR, which is half a module gap above
 * the bottom of the module the optimiser reports.
 */
const std::vector<std::vector<StaveFill>> exactStaveFills = {
  {{-17.51, {4, 4, 4}}},                                     // ID -15
  {{-29.19, {4, 4, 4, 4, 4}}},                               // ID -14
  {{-37.95, {4, 4, 4, 4, 4, 3, 3}}},                         // ID -13
  {{-43.79, {4, 4, 4, 4, 4, 4, 3, 3}}},                      // ID -12
  {{-48.17, {4, 4, 4, 4, 4, 4, 3, 3, 3}}},                   // ID -11
  {{-52.55, {4, 4, 4, 4, 4, 4, 4, 4, 4}}},                   // ID -10
  {{-56.93, {4, 4, 4, 4, 4, 4, 4, 4, 4, 3}}},                // ID -9
  {{-59.85, {4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3}}},             // ID -8
  {{-61.31, {4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3}}},             // ID -7
  {{-64.23, {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4}}},             // ID -6
  {{-65.8132, {4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3}}},        // ID -5
  {{-66.6534, {4, 4, 4, 4, 4}}, {8.2734, {4, 4, 4, 4, 4}}},  // ID -4
  {{-67.8333, {4, 4, 4, 4, 3}}, {12.3733, {4, 4, 4, 4, 3}}}, // ID -3
  {{-67.8462, {4, 4, 4, 3, 3}}, {15.3062, {4, 4, 4, 3, 3}}}, // ID -2
  {{-68.9569, {4, 4, 3, 3, 3}}, {19.3369, {4, 4, 3, 3, 3}}}, // ID -1
  {{-68.9569, {4, 4, 3, 3, 3}}, {19.3369, {4, 4, 3, 3, 3}}}, // ID +1
  {{-67.8462, {4, 4, 4, 3, 3}}, {15.3062, {4, 4, 4, 3, 3}}}, // ID +2
  {{-67.8333, {4, 4, 4, 4, 3}}, {12.3733, {4, 4, 4, 4, 3}}}, // ID +3
  {{-66.6534, {4, 4, 4, 4, 4}}, {8.2734, {4, 4, 4, 4, 4}}},  // ID +4
  {{-65.5668, {4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3}}},        // ID +5
  {{-64.23, {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4}}},             // ID +6
  {{-61.31, {4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3}}},             // ID +7
  {{-59.85, {4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3}}},             // ID +8
  {{-56.93, {4, 4, 4, 4, 4, 4, 4, 4, 4, 3}}},                // ID +9
  {{-52.55, {4, 4, 4, 4, 4, 4, 4, 4, 4}}},                   // ID +10
  {{-48.17, {4, 4, 4, 4, 4, 4, 3, 3, 3}}},                   // ID +11
  {{-43.79, {4, 4, 4, 4, 4, 4, 3, 3}}},                      // ID +12
  {{-37.95, {4, 4, 4, 4, 4, 3, 3}}},                         // ID +13
  {{-29.19, {4, 4, 4, 4, 4}}},                               // ID +14
  {{-17.51, {4, 4, 4}}},                                     // ID +15
};
} // namespace OT_StavePositions

namespace ML_StavePositions
{
/*
 * Middle disks: flat corrugated lanes instead of triangular staves.
 * Layout from the sensor table coords_custom.txt: Rin 9, Rout 37 cm (envelope; the
 * nearest corner of an active area is at 9.87 cm and the furthest at 36.35 cm, or 9.72 and
 * 36.49 cm with the inactive rims of the sensors), 20 lanes of Nx2
 * modules of 23.5 x 29 mm active sensors, 0.2 mm between all sensors (so the stack gap
 * equals the sensor gap), 644 sensors per disk. Lanes alternate between two z planes
 * 6 mm apart (747 and 753 mm for a disk centred on 750 mm), with a lane pitch of 34.475 mm
 * (overlap in x) except for the two innermost lanes, 37.8 mm apart. The six lanes that
 * the beam pipe cuts (IDs +-1, +-2, +-3) have two fills.
 *
 * Sensors face the interaction point on both planes; see FT3Module::create_layout_flatLanes.
 */
const double sensorGap = 0.02;       // between the L and R sensors of a 1x2 module and between stacked modules
const double stackGap = 0.02;        // same as sensorGap in this layout
const double corrugationDepth = 0.6; // distance between the two sensor planes
/*
 * Cut lanes are built as two pieces on +-y_midpoint. The flat-lane builder reads the
 * positions from exactStaveFills and does not use these two tables, they are kept
 * consistent with the layout for the code that does.
 */
const std::map<int, std::pair<double, bool>> staveID_to_y_midpoint = {
  {-3, {20.7895, true}},
  {-2, {21.291, true}},
  {-1, {21.6417, true}},
  {1, {21.6417, true}},
  {2, {21.291, true}},
  {3, {20.7895, true}}};
// Length of one piece for a cut lane, otherwise the whole lane, in lane order.
const std::vector<double> y_lengths = {
  17.5, 32.1, 43.78, 49.62,
  55.46, 61.3, 64.22, 26.26,
  23.34, 23.34, 23.34, 23.34,
  26.26, 64.22, 61.3, 55.46,
  49.62, 43.78, 32.1, 17.5};
const unsigned nStaves = 20; // y_lengths, x_midpoints, staveOnFront and exactStaveFills follow this
const double x_midpoint_spacing = 3.4475;
// Lane pitch is x_midpoint_spacing except between the two innermost lanes (+-1.89 cm), so the midpoints are tabulated
const std::vector<double> x_midpoints = {
  -32.9175, -29.47, -26.0225, -22.575,
  -19.1275, -15.68, -12.2325, -8.785,
  -5.3375, -1.89, 1.89, 5.3375,
  8.785, 12.2325, 15.68, 19.1275,
  22.575, 26.0225, 29.47, 32.9175};
const double maxToleranceInner = 0.; // the sensors stay inside the nominal radii
const double maxToleranceOuter = 0.;
/*
 * Front = the plane closer to the interaction point, as in the triangular-stave builder: for a
 * forward disk that is the 747 mm plane (the outward-facing lanes); the other lanes are on the
 * 753 mm plane (the inward-facing lanes). The first lane starts on the front plane and the
 * lanes then alternate.
 */
const std::vector<bool> staveOnFront = [] {
  std::vector<bool> onFront(nStaves);
  for (unsigned i = 0; i < nStaves; i++) {
    onFront[i] = (i % 2 == 0);
  }
  return onFront;
}();
/*
 * One entry per lane in x_midpoints order, one fill per piece. yStart is the bottom edge of the
 * lowest sensor; the modules follow upwards, 0.2 mm apart, so every fill is a single stack.
 */
const std::vector<std::vector<StaveFill>> exactStaveFills = {
  {{-8.75, {6}}},                   // ID -10 (753 mm)
  {{-16.05, {11}}},                 // ID -9 (747 mm)
  {{-21.89, {15}}},                 // ID -8 (753 mm)
  {{-24.81, {17}}},                 // ID -7 (747 mm)
  {{-27.73, {19}}},                 // ID -6 (753 mm)
  {{-30.65, {21}}},                 // ID -5 (747 mm)
  {{-32.11, {22}}},                 // ID -4 (753 mm)
  {{-33.9195, {9}}, {7.6595, {9}}}, // ID -3 (747 mm)
  {{-32.961, {8}}, {9.621, {8}}},   // ID -2 (753 mm)
  {{-33.3117, {8}}, {9.9717, {8}}}, // ID -1 (747 mm)
  {{-33.3117, {8}}, {9.9717, {8}}}, // ID +1 (753 mm)
  {{-32.961, {8}}, {9.621, {8}}},   // ID +2 (747 mm)
  {{-33.9195, {9}}, {7.6595, {9}}}, // ID +3 (753 mm)
  {{-32.11, {22}}},                 // ID +4 (747 mm)
  {{-30.65, {21}}},                 // ID +5 (753 mm)
  {{-27.73, {19}}},                 // ID +6 (747 mm)
  {{-24.81, {17}}},                 // ID +7 (753 mm)
  {{-21.89, {15}}},                 // ID +8 (747 mm)
  {{-16.05, {11}}},                 // ID +9 (753 mm)
  {{-8.75, {6}}},                   // ID +10 (747 mm)
};
} // namespace ML_StavePositions

// Get stave configuration based on tracker type: the inner (middle) disks are flat corrugated
// lanes (the middle disks), the outer disks are triangular staves
inline StaveConfig getStaveConfig(bool isInnerDisk)
{
  if (isInnerDisk) {
    return StaveConfig{
      true, // isML
      ML_StavePositions::staveID_to_y_midpoint,
      ML_StavePositions::y_lengths,
      ML_StavePositions::x_midpoints,
      ML_StavePositions::x_midpoint_spacing,
      ML_StavePositions::maxToleranceInner,
      ML_StavePositions::maxToleranceOuter,
      ML_StavePositions::staveOnFront,
      ML_StavePositions::exactStaveFills,
      true, // isFlatCorrugated: the middle disks have flat corrugated lanes
      ML_StavePositions::corrugationDepth,
      ML_StavePositions::sensorGap,
      ML_StavePositions::stackGap};
  } else {
    return StaveConfig{
      false, // isML
      OT_StavePositions::staveID_to_y_midpoint,
      OT_StavePositions::y_lengths,
      OT_StavePositions::x_midpoints,
      OT_StavePositions::x_midpoint_spacing,
      OT_StavePositions::maxToleranceInner,
      OT_StavePositions::maxToleranceOuter,
      OT_StavePositions::staveOnFront,
      OT_StavePositions::exactStaveFills};
  }
}

// ---------------------------------------------------------------------------
// End-of-stave (EoS) readout cards at the outer-radius tips of the disk staves.
// Same construction as the TRK barrel cards: an FR4 board carrying evenly spaced
// copper planes. Separate parameter sets for the Small (ML/inner) and Large (OT)
// disks. All lengths in cm. Local card axes at the outer stave tip:
//   length  -> along beam z, width -> along stave width, thickness -> stave axis.
struct EosCardParams {
  double length;          // along beam z
  double width;           // along stave width
  double thickness;       // along stave axis (radial at the tip): FR4 + Cu planes
  int nCopperLayers;      // copper planes, spread over the thickness
  double copperThickness; // per copper plane (default of the FT3Base Cu knob)
  double zGap;            // clearance from the stave's downstream face
};
// NOTE on width: a card spanning the full z-range must be narrower than the
// clearance to the staggered neighbour stave, whose carbon triangle is
// staveWidth/2 (= 2.72 cm) half-wide: half-width < x_midpoint_spacing - staveWidth/2.
// That is tightest on the ML disks (4.5 - 2.72 = 1.78 cm), so width = 3.4 cm
// (half 1.7 cm) clears both ML and OT (OT spacing 4.52 cm) neighbours, the ML
// one by only 0.8 mm.
// Large (OT) disks
constexpr EosCardParams eosCardOT{12.0, 3.4, 0.15, 4, 0.0122, 0.2};
// Small (ML) disks
constexpr EosCardParams eosCardML{8.0, 3.4, 0.15, 4, 0.0122, 0.2};
inline const EosCardParams& getEosCardParams(bool isML) { return isML ? eosCardML : eosCardOT; }

// Downstream half-length (beam z) that the disk layer envelope must gain to
// contain the EoS cards (card body + clearance + a small margin).
inline double eosCardEnvelopeExtension(bool isML)
{
  const EosCardParams& c = getEosCardParams(isML);
  return c.zGap + c.length + 0.2;
}

} // namespace o2::ft3::ModuleConstants

#endif // FT3MODULECONSTANTS_H
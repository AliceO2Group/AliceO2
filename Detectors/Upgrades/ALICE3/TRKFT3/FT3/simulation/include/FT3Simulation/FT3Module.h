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

/// \file FT3Module.h
/// \brief Definition of the FT3Module class

#ifndef FT3MODULE_H
#define FT3MODULE_H

#include <TGeoMedium.h>
#include <TGeoVolume.h>
#include <string>
#include <vector>

#include "FT3Simulation/FT3Materials.h"
#include "FT3Simulation/FT3ModuleConstants.h"

// define types for y positions, second element is the stack height
using PositionType = std::pair<double, unsigned>;
using PositionTypes = std::vector<PositionType>;
using PosNegPositionTypes = std::pair<PositionTypes, PositionTypes>;
// define type of the y position range: First pair is (min, max) for positive y
using PositionRangeType = std::pair<std::pair<double, double>, std::pair<double, double>>;
namespace Constants = o2::ft3::ModuleConstants;
namespace Materials = o2::ft3::Materials;

class FT3Module
{

 public:
  const char* mDetName;

  static void createModule(
    double mZ, int layerNumber, int direction, double Rin,
    double Rout, double overlap, const std::string& face,
    const std::string& layout_type, TGeoVolume* motherVolume);

  void createModule_staveGeo(
    double mZ, int layerNumber, int direction, double Rin,
    double Rout, double z_offset_local, const Constants::StaveConfig& staveConfig,
    TGeoVolume* motherVolume);

 private:
  static void create_layout(
    double mZ, int layerNumber, int direction, double Rin,
    double Rout, double overlap, const std::string& face,
    const std::string& layout_type, TGeoVolume* motherVolume);

  void create_layout_staveGeo(
    double mZ, int layerNumber, int direction, double Rin,
    double Rout, double z_offset_local, const Constants::StaveConfig& staveConfig,
    TGeoVolume* motherVolume);

  // Middle disks (StaveConfig::isFlatCorrugated): flat lanes on two z planes, built
  // straight from the tabulated fills, with no triangular carbon staves
  void create_layout_flatLanes(
    int layerNumber, int direction, double z_offset_local,
    const Constants::StaveConfig& staveConfig, TGeoVolume* motherVolume);

  // Walk every stave of a layer, create its volumes and work out where its
  // modules go, leaving the positions in y_positionsPosNeg
  void build_staves_exact(
    TGeoVolume* motherVolume, int layerNumber, int direction,
    const Constants::StaveConfig& staveConfig,
    const std::array<std::array<double, 10>, 2>& staveLegs,
    double z_offset_to_stave_face,
    std::vector<PosNegPositionTypes>& y_positionsPosNeg,
    unsigned& staveVolumeCount);

  void build_staves_greedy(
    TGeoVolume* motherVolume, int layerNumber, int direction, double Rin, double Rout,
    const Constants::StaveConfig& staveConfig,
    const std::array<std::array<double, 10>, 2>& staveLegs,
    double z_offset_to_stave_face,
    std::vector<PosNegPositionTypes>& y_positionsPosNeg, unsigned& staveVolumeCount);

  // Shared by both: one stave's carbon shell, plus its mirror where needed
  void add_stave_volumes(
    TGeoVolume* motherVolume, int layerNumber, int direction,
    const Constants::StaveConfig& staveConfig, unsigned i_stave,
    const std::array<std::array<double, 10>, 2>& staveLegs,
    double z_offset_to_stave_face, std::pair<double, double>& absAllowedYRange,
    double y_midpoint, bool mirrorStaveAroundX, unsigned* staveVolumeCount);

  // FR4 + Cu end-of-stave card at the outer-radius tip of a disk stave. One card
  // per stave tip, placed downstream of the stave (away from the IP), in front of
  // the connection disk. Dimensions from Constants::getEosCardParams(isML).
  void addEndOfStaveCard(
    TGeoVolume* motherVolume, const std::string& name, int direction,
    unsigned volume_count, double x_mid, double y_tip, double z_sensor,
    bool isML, double cuThickness);

  // Helper functions
  void fill_stave_greedy(
    PosNegPositionTypes& y_positions, unsigned kSensorStack,
    PositionRangeType y_range,
    std::pair<double, double>& absAllowedYRange);

  PositionTypes fill_stave_exact(const std::vector<Constants::StaveFill>& fills);

  void addStaveVolume(
    TGeoVolume* motherVolume, std::string volumeName, int direction,
    unsigned* volume_count, double staveLength,
    std::array<std::array<double, 10>, 2> staveLegs,
    std::pair<double, double>& absAllowedYRange,
    double x_mid, double y_mid, double z_stave_shift_forward);
  void addDetectorVolume(
    TGeoVolume* motherVolume, std::string volumeName, int color, TGeoMedium* med,
    unsigned volume_count, double x_mid, double y_mid, double z_mid,
    double x_half_length, double y_half_length, double z_half_length, double rotX = 0);

  void addNx2GlueVolume(
    TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
    unsigned volume_count, double x_mid, double y_mid, double z_mid, double moduleHeight,
    std::string element_glued_to);

  void addNx2CopperVolume(
    TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
    unsigned volume_count, double x_mid, double y_mid, double z_mid, double moduleHeight);

  void addNx2KaptonVolume(
    TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
    unsigned volume_count, double x_mid, double y_mid, double z_mid, double moduleHeight);

  // Box of one material for the flat lanes (glue, FPC copper and kapton, carbon plate, flat of the
  // corrugated sheet). Half lengths are in x, y, z of the layer.
  void addLaneBox(
    TGeoVolume* motherVolume, const std::string& name, Materials::MaterialID material,
    unsigned volume_count, double x_mid, double y_mid, double z_mid,
    double x_half_length, double y_half_length, double z_half_length);

  // Wall of the corrugated sheet: a slanted slab between two flats, extruded along y from y_lo to
  // y_hi. xa, xb are the x of its two vertical end faces and zLo/zHi the z of its two surfaces there.
  void addLaneSheetWall(
    TGeoVolume* motherVolume, const std::string& name, unsigned volume_count,
    double xa, double zaLo, double zaHi, double xb, double zbLo, double zbHi,
    double y_lo, double y_hi);

  void addSingleSensorVolume(
    TGeoVolume* motherVolume, int layerNumber, int direction, unsigned stave_idx,
    unsigned volume_count, double active_x_mid, double y_mid, double z_mid, bool isLeft);
};

#endif // FT3MODULE_H
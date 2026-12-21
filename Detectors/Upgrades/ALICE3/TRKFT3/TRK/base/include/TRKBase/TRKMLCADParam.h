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

#ifndef O2_TRK_MLCADPARAM_H
#define O2_TRK_MLCADPARAM_H

#include "CommonUtils/ConfigurableParam.h"
#include "CommonUtils/ConfigurableParamHelper.h"

#include <string>

namespace o2
{
namespace trk
{
/// Middle layers built from a CAD model (TRKBase.layoutML=kCAD).
///
/// The CAD model is the folder written by o2-cad-to-tgeo: a geom.C and the payloads it loads. Its
/// layers (volumes whose name starts with layerPattern) become TRKLayer0..4, ordered by radius;
/// their staves (name starting with stavePattern) become TRKStave<i>_<s>, numbered by phi; in every
/// stave the active volume (the silicon, volume named exactly activeVolume) is replaced by nModules TRK modules, so
/// that GeometryTGeo, the hits and the digitizer see the usual TRK hierarchy. Chips and pixels are the
/// TRK ones. Active volume and cold plate are matched by their exact name, layers and staves by a prefix.
///
/// The CAD names have no default: they belong to the CAD model, not to O2. A template with all the
/// parameters is installed in $O2_ROOT/share/Detectors/TRK/simulation/data/TRKMLCAD_template.ini (fill
/// in a copy and use it with --configFile, then override single values with --configKeyValues).
struct TRKMLCADParam : public o2::conf::ConfigurableParamHelper<TRKMLCADParam> {
  std::string dir = "";                          // folder written by o2-cad-to-tgeo (geom.C + payloads)
  std::string macro = "geom.C";                  // file name of the geometry macro, inside dir
  std::string layerPattern = "";                 // name prefix of the CAD layers (daughters of the CAD top volume)
  std::string stavePattern = "";                 // name prefix of the CAD staves (daughters of a layer)
  std::string activeVolume = "";                 // exact name of the active volume (silicon) inside a stave
  std::string coldPlateVolume = "";              // exact name of the cold plate, in the same assembly as the active volume
  std::string sensorFront = "awayFromColdPlate"; // where the chip front (sensor +y, epitaxial layer) faces:
                                                 // "awayFromColdPlate", "towardColdPlate", "beam" (inwards)
  int nModules = 11;                             // TRK modules per stave, along the active volume length
  float moduleGap = 0.f;                         // cm, gap between consecutive modules
  float zOffset = 0.f;                           // cm, shift of the module row along z (the active volume length)
  bool nativeServices = true;                    // build the native ML services of TRKServices; false skips the whole function that
                                                 // builds them, which also builds the ML/OT carbon fibre shell and the ML disk services

  O2ParamDef(TRKMLCADParam, "TRKMLCAD");
};

} // namespace trk
} // namespace o2

#endif

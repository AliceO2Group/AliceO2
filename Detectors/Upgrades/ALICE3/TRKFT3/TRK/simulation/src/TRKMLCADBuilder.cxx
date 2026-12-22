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

#include "TRKSimulation/TRKMLCADBuilder.h"

#include "CADSupport/CADGeometryUtils.h"
#include "CommonUtils/FileSystemUtils.h"
#include "Framework/Logger.h"
#include "TRKBase/GeometryTGeo.h"
#include "TRKBase/Specs.h"
#include "TRKBase/TRKMLCADParam.h"
#include "TRKSimulation/TRKLayer.h"

#include <TGeoBBox.h>
#include <TGeoMatrix.h>
#include <TGeoNode.h>
#include <TGeoVolume.h>
#include <TMath.h>
#include <TString.h>

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

// A TGeo geometry is a tree: a volume (TGeoVolume) holds placed copies of other volumes (TGeoNode).
// Each node has a matrix (node->GetMatrix()) that takes a point from the frame of the daughter to the
// frame of its mother. A.Multiply(B) means A = A x B: a point goes first through B, then through A. So
// (layer in CAD top) x (stave in layer) x (active volume in stave) takes a point from the active volume
// frame to the CAD top frame, which is taken as the TRKV frame: the CAD model must be drawn in the ALICE
// frame (origin at the interaction point, beam along z), the builder does not check it.
// LocalToMaster moves a point from the daughter frame to the mother frame of a matrix,
// MasterToLocal back; the Vect versions do the same for a direction (no translation).

namespace o2
{
namespace trk
{
namespace
{
// ---- tolerances ----------------------------------------------------------------------------------
constexpr double kSensorThicknessToleranceCm = 1e-4; // 1 um: warn if the active volume is thicker or thinner than the TRK sensor
constexpr double kBeamAngleToleranceDeg = 0.01;      // warn if the length of the active volume is further than this from the beam axis
constexpr double kStaggerToleranceCm = 1e-4;         // 1 um: the layer is staggered if rInn of its staves differ by more
constexpr double kTiltSpreadToleranceDeg = 0.01;     // the log prints a tilt range if the staves differ by more
constexpr double kNumberingEdgeToleranceDeg = 0.1;   // warn if a stave is this close to the edge of the numbering range

bool startsWith(const TGeoNode* node, const std::string& prefix)
{
  return TString(node->GetVolume()->GetName()).BeginsWith(prefix.c_str());
}

bool isNamed(const TGeoNode* node, const std::string& name)
{
  return name == node->GetVolume()->GetName();
}

// A layer of the CAD model
struct CadLayer {
  TGeoNode* node = nullptr;      // CAD layer, daughter of the CAD top volume
  std::vector<TGeoNode*> staves; // CAD staves, daughters of the layer
  std::vector<TGeoNode*> others; // other CAD parts of the layer
  double radius = 0;             // mean distance from the beam axis of the stave frame origins [cm]; only orders the layers
};

// The CAD model sorted out: its layers and the other daughters of its top volume
struct CadModel {
  std::vector<CadLayer> layers;      // the five layers, ordered by radius
  std::vector<TGeoNode*> otherParts; // daughters of the CAD top volume that are not layers
};

// The active volume of a CAD stave (the silicon replaced by the TRK modules): directly in the stave,
// or in an assembly of the stave
struct ActiveVolume {
  TGeoNode* holder = nullptr;    // daughter of the stave that holds the active volume (nullptr: it is a stave daughter)
  TGeoNode* node = nullptr;      // the active volume node
  TGeoNode* coldPlate = nullptr; // the cold plate node, in the same mother as the active volume
};

// Size and axes of the active volume, in its own frame
struct ActiveBox {
  const double* centre = nullptr; // centre of the box [cm]
  double half[3] = {0, 0, 0};     // half sizes along the local x, y, z [cm]
  int thicknessAxis = 0;          // local axis (0 = x, 1 = y, 2 = z) along the thickness: the shortest side
  int widthAxis = 0;              // local axis along the width: the middle side
  int lengthAxis = 0;             // local axis along the length: the longest side, expected along the beam
};

// The staves of one layer, measured on their active volume in the TRKV frame
struct StaveMeasurements {
  int nOutwards = 0;                     // staves whose active volume has the + side of its thickness axis away from the beam
  double rInnMin = 1e9;                  // rInn as in the native layers: distance from the beam of the face of the active
  double rInnMax = 0;                    // volume nearer to it, at its centre; min and max over the staves (they differ if
                                         // the layer is staggered) [cm]
  double tiltMinDeg = 180;               // tilt: angle between the thickness axis of the active volume and the radial
  double tiltMaxDeg = 0;                 // direction at its centre; min and max over the staves
  double beamAngleMaxDeg = 0;            // largest angle between the length of the active volume and the beam (z), expected 0
  int nLengthTowardMinusZ = 0;           // staves whose active volume has its local length axis pointing to -z in TRKV
  std::map<const TGeoNode*, double> phi; // azimuth of the centre of the active volume of each stave [rad], to number them
};

void checkParameters(const TRKMLCADParam& par)
{
  for (const auto& [key, value] : std::map<std::string, std::string>{{"layerPattern", par.layerPattern},
                                                                     {"stavePattern", par.stavePattern},
                                                                     {"activeVolume", par.activeVolume},
                                                                     {"coldPlateVolume", par.coldPlateVolume}}) {
    if (value.empty()) {
      LOGP(fatal,
           "TRKBase.layoutML=kCAD: TRKMLCAD.{} is not set (CAD names have no default, see the template "
           "$O2_ROOT/share/Detectors/TRK/simulation/data/TRKMLCAD_template.ini)",
           key);
    }
  }
  if (par.dir.empty()) {
    LOGP(fatal, "TRKBase.layoutML=kCAD: TRKMLCAD.dir is not set (folder written by o2-cad-to-tgeo)");
  }
  if (par.macro.empty()) {
    LOGP(fatal, "TRKBase.layoutML=kCAD: TRKMLCAD.macro is empty (file name of the geometry macro inside TRKMLCAD.dir, default geom.C)");
  }
  if (par.sensorFront != "awayFromColdPlate" && par.sensorFront != "towardColdPlate" && par.sensorFront != "beam") {
    LOGP(fatal, "TRKMLCAD.sensorFront = '{}': use awayFromColdPlate, towardColdPlate or beam", par.sensorFront);
  }
  if (par.nModules < 1) {
    LOGP(fatal, "TRKMLCAD.nModules = {}: at least one module per stave", par.nModules);
  }
}

// Length of the row of modules along a stave, gaps included [cm]
double moduleRowLength(const TRKMLCADParam& par)
{
  return par.nModules * constants::moduleMLOT::length + (par.nModules - 1) * par.moduleGap;
}

// Run the geometry macro written by o2-cad-to-tgeo (<dir>/<macro>) and register the CAD media.
// Returns the top volume of the CAD model.
TGeoVolume* buildCad(const TRKMLCADParam& par)
{
  const std::string dir = o2::utils::expandShellVarsInFileName(par.dir);
  const std::string macro = dir + "/" + par.macro;
  LOGP(info, "Building the TRK middle layers from the CAD macro {}", macro);
  TGeoVolume* cadTop = o2::cad::buildCADVolumeFromMacro(macro, "TRKML");
  if (!cadTop) {
    LOGP(fatal, "Could not build the CAD middle layers from {}", macro);
  }
  // CAD media under their own module name: "TRK" ids are already used by Detector::createMaterials
  o2::cad::remapCADMedia(cadTop, "TRKMLCAD");
  return cadTop;
}

// Sort the daughters of the CAD top volume into layers (name starting with layerPattern), each with
// its staves (name starting with stavePattern) and other parts, and other parts of the model.
// Returns the layers ordered by radius; stops with an error if there are not five or one has no stave.
CadModel findCadLayers(TGeoVolume* cadTop, const TRKMLCADParam& par)
{
  CadModel model;
  for (int i = 0; i < cadTop->GetNdaughters(); ++i) {
    TGeoNode* layerNode = cadTop->GetNode(i);
    if (!startsWith(layerNode, par.layerPattern)) {
      model.otherParts.push_back(layerNode);
      continue;
    }
    CadLayer layer;
    layer.node = layerNode;
    TGeoVolume* layerVolume = layerNode->GetVolume();
    for (int j = 0; j < layerVolume->GetNdaughters(); ++j) {
      TGeoNode* child = layerVolume->GetNode(j);
      if (!startsWith(child, par.stavePattern)) {
        layer.others.push_back(child);
        continue;
      }
      layer.staves.push_back(child);
      // stave frame -> CAD top frame: staveToTop = layerToTop x staveToLayer. Its translation is the
      // origin of the stave part in the CAD top frame, whose x, y give its distance from the beam axis
      TGeoHMatrix staveToTop(*layerNode->GetMatrix());
      staveToTop.Multiply(child->GetMatrix());
      const double* staveOrigin = staveToTop.GetTranslation();
      layer.radius += std::hypot(staveOrigin[0], staveOrigin[1]);
    }
    if (layer.staves.empty()) {
      LOGP(fatal, "CAD layer {} has no stave (TRKMLCAD.stavePattern = '{}')", layerVolume->GetName(), par.stavePattern);
    }
    layer.radius /= layer.staves.size();
    model.layers.push_back(layer);
  }
  if (static_cast<int>(model.layers.size()) != constants::ML::nLayers) {
    LOGP(fatal, "Found {} CAD layers starting with '{}' in {}, expected {}", model.layers.size(), par.layerPattern,
         cadTop->GetName(), constants::ML::nLayers);
  }
  std::sort(model.layers.begin(), model.layers.end(), [](const CadLayer& a, const CadLayer& b) { return a.radius < b.radius; });
  return model;
}

// The CAD volume of the staves of a layer. All the staves must be placements of this one volume:
// GeometryTGeo counts modules and chips in one TRKStave<i> volume per layer.
TGeoVolume* sharedStaveVolume(const CadLayer& cad)
{
  TGeoVolume* cadStave = cad.staves.front()->GetVolume();
  for (const TGeoNode* stave : cad.staves) {
    if (stave->GetVolume() != cadStave) {
      LOGP(fatal, "CAD layer {}: staves {} and {} are different volumes; all staves of a layer must share one definition",
           cad.node->GetVolume()->GetName(), cadStave->GetName(), stave->GetVolume()->GetName());
    }
  }
  return cadStave;
}

// Look for the active volume among the daughters of mother and, if it is there, for the cold plate
// next to it. holder: the stave daughter whose volume is mother (nullptr if mother is the stave).
// Fills found if the active volume is there; stops with an error if there are two of either.
void searchActiveVolume(TGeoVolume* mother, TGeoNode* holder, const TRKMLCADParam& par, ActiveVolume& found)
{
  int nActive = 0;
  for (int i = 0; i < mother->GetNdaughters(); ++i) {
    if (isNamed(mother->GetNode(i), par.activeVolume)) {
      found.holder = holder;
      found.node = mother->GetNode(i);
      ++nActive;
    }
  }
  if (!found.node) {
    return;
  }
  int nColdPlates = 0;
  for (int i = 0; i < mother->GetNdaughters(); ++i) {
    if (isNamed(mother->GetNode(i), par.coldPlateVolume)) {
      found.coldPlate = mother->GetNode(i);
      ++nColdPlates;
    }
  }
  if (nActive > 1 || nColdPlates > 1) {
    LOGP(fatal, "{} contains {} volumes {} and {} volumes {}: expected one active volume and one cold plate per stave",
         mother->GetName(), nActive, par.activeVolume, nColdPlates, par.coldPlateVolume);
  }
}

// Find the active volume and the cold plate of a CAD stave: among its daughters, or inside one of them.
// Stops with an error if there is no active volume, or no cold plate when sensorFront needs it.
ActiveVolume findActiveVolume(TGeoVolume* cadStave, const TRKMLCADParam& par)
{
  ActiveVolume found;
  searchActiveVolume(cadStave, nullptr, par, found);
  for (int i = 0; i < cadStave->GetNdaughters() && !found.node; ++i) {
    TGeoNode* daughter = cadStave->GetNode(i);
    searchActiveVolume(daughter->GetVolume(), daughter, par, found);
  }
  if (!found.node) {
    LOGP(fatal, "No volume named '{}' (TRKMLCAD.activeVolume) in the CAD stave {} or its daughters",
         par.activeVolume, cadStave->GetName());
  }
  if (!found.coldPlate && par.sensorFront != "beam") {
    LOGP(fatal, "No volume named '{}' (TRKMLCAD.coldPlateVolume) in the same assembly as the active volume {}", par.coldPlateVolume,
         found.node->GetVolume()->GetName());
  }
  return found;
}

// Matrix from the active volume frame to the stave frame: activeToStave = holderToStave x
// activeToHolder, a point in the active volume frame goes first into the holder frame, then into the
// stave frame (only activeToHolder if the active volume is a daughter of the stave)
TGeoHMatrix activeToStaveMatrix(const ActiveVolume& active)
{
  TGeoHMatrix activeToStave;
  if (active.holder) {
    activeToStave = *active.holder->GetMatrix();
  }
  activeToStave.Multiply(active.node->GetMatrix());
  return activeToStave;
}

// Read the box of the active volume and tell which local axis is its thickness, width and length (the
// CAD may use any of its local x, y, z for each). Every TGeo shape derives from TGeoBBox: for a shape
// that is not a box this is its bounding box. Stops with an error if two sides are equal.
ActiveBox measureActiveBox(const TGeoNode* activeNode)
{
  auto* box = static_cast<TGeoBBox*>(activeNode->GetVolume()->GetShape());
  ActiveBox result;
  result.centre = box->GetOrigin();
  result.half[0] = box->GetDX();
  result.half[1] = box->GetDY();
  result.half[2] = box->GetDZ();
  // the shortest side is the thickness, the longest the length
  for (int axis = 1; axis < 3; ++axis) {
    if (result.half[axis] < result.half[result.thicknessAxis]) {
      result.thicknessAxis = axis;
    }
    if (result.half[axis] > result.half[result.lengthAxis]) {
      result.lengthAxis = axis;
    }
  }
  // the width is the remaining axis (the three indices add up to 0 + 1 + 2 = 3)
  result.widthAxis = 3 - result.thicknessAxis - result.lengthAxis;
  const double thicknessHalf = result.half[result.thicknessAxis];
  const double widthHalf = result.half[result.widthAxis];
  const double lengthHalf = result.half[result.lengthAxis];
  if (!(thicknessHalf < widthHalf && widthHalf < lengthHalf)) {
    LOGP(fatal, "Active volume {}: thickness, width and length must differ (half sizes {} {} {} cm)",
         activeNode->GetVolume()->GetName(), result.half[0], result.half[1], result.half[2]);
  }
  return result;
}

// Stop with an error if the row of modules does not fit in the active volume, and warn if the active
// volume is not as thick as the TRK sensor
void checkActiveSize(const TGeoNode* activeNode, const ActiveBox& box, const TRKMLCADParam& par)
{
  const double activeWidth = 2 * box.half[box.widthAxis];
  const double activeLength = 2 * box.half[box.lengthAxis];
  const double activeThickness = 2 * box.half[box.thicknessAxis];
  const double moduleWidth = constants::moduleMLOT::width;
  const double rowLength = moduleRowLength(par);
  if (moduleWidth > activeWidth || rowLength + 2 * std::abs(par.zOffset) > activeLength) {
    LOGP(fatal, "{} modules ({} x {} cm, gap {} cm, offset {} cm) do not fit in the active volume {} ({} x {} cm)", par.nModules,
         moduleWidth, constants::moduleMLOT::length, par.moduleGap, par.zOffset, activeNode->GetVolume()->GetName(), activeWidth, activeLength);
  }
  const double sensorThickness = constants::moduleMLOT::silicon::thickness;
  if (std::abs(activeThickness - sensorThickness) > kSensorThicknessToleranceCm) {
    LOGP(warning, "Active volume {} is {} um thick, the TRK sensor {} um", activeNode->GetVolume()->GetName(), 1e4 * activeThickness, 1e4 * sensorThickness);
  }
}

// Rotation from the module frame to the active volume frame. Every TRK module (and chip) has x along
// its width, y along its thickness and z along its length, while the CAD may use any local axis of the
// active volume for each of them (measureActiveBox finds which). The rotation takes each module axis
// onto the matching axis of the active volume. E.g. ML_v5 (width along the local y of the silicon,
// thickness along z, length along x): module x -> silicon y, module y -> silicon z, module z -> silicon x.
// Such a permutation of the axes is a rotation only if it keeps the cyclic order x -> y -> z -> x;
// otherwise it is a mirror image, which cannot be applied to a placed volume, and the width axis is
// reversed to make it a rotation. Reversing one axis is enough; the width is chosen because the module
// is centred on the silicon width, so its box stays the same, while the direction of the thickness sets
// the face of the chip front (frontSign) and that of the length the order of the modules.
TGeoRotation moduleToActiveRotation(const ActiveBox& box)
{
  // 3 x 3 matrix, stored row by row: element (row r, column c) is matrix[3 * r + c]. Columns are the
  // module axes, rows the active volume axes, and a 1 in (r, c) means "module axis c goes onto active
  // volume axis r". For ML_v5 (see above) the matrix is:
  //                    column 0         column 1           column 2
  //                    module width     module thickness   module length
  //   row 0 (active x)      0                0                  1
  //   row 1 (active y)      1                0                  0
  //   row 2 (active z)      0                1                  0
  double matrix[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  matrix[3 * box.widthAxis + 0] = 1;
  matrix[3 * box.thicknessAxis + 1] = 1;
  matrix[3 * box.lengthAxis + 2] = 1;
  // cyclic order: the thickness axis comes right after the width axis (x then y, y then z, z then x)
  const bool keepsCyclicOrder = box.thicknessAxis == (box.widthAxis + 1) % 3;
  if (!keepsCyclicOrder) {
    matrix[3 * box.widthAxis + 0] = -1;
  }
  TGeoRotation moduleToActive;
  moduleToActive.SetMatrix(matrix);
  return moduleToActive;
}

// Measure every stave of a layer on its active volume, in the TRKV frame: on which side of the active
// volume the beam is, rInn, tilt, angle with the beam and azimuth.
// activeToStave: matrix from the active volume frame to the stave frame (the same for all staves).
StaveMeasurements measureStaves(const CadLayer& cad, const TGeoHMatrix& activeToStave, const ActiveBox& box)
{
  StaveMeasurements result;
  // unit vectors along the thickness and the length of the active volume, in its own frame
  double thicknessDirLocal[3] = {0, 0, 0};
  double lengthDirLocal[3] = {0, 0, 0};
  thicknessDirLocal[box.thicknessAxis] = 1;
  lengthDirLocal[box.lengthAxis] = 1;
  const double halfThickness = box.half[box.thicknessAxis];

  for (const TGeoNode* staveNode : cad.staves) {
    // active volume frame -> TRKV frame: activeToTop = layerToTop x staveToLayer x activeToStave, a
    // point in the active volume frame goes into the stave frame, then into the layer frame, then into
    // the CAD top frame, which is the TRKV frame
    TGeoHMatrix activeToTop(*cad.node->GetMatrix());
    activeToTop.Multiply(staveNode->GetMatrix());
    activeToTop.Multiply(&activeToStave);
    // centre of the active volume (a point: LocalToMaster) and its thickness and length directions
    // (LocalToMasterVect: directions, no translation), from the active volume frame to the TRKV frame
    double centreLocal[3] = {box.centre[0], box.centre[1], box.centre[2]};
    double centre[3], thicknessDir[3], lengthDir[3];
    activeToTop.LocalToMaster(centreLocal, centre);
    activeToTop.LocalToMasterVect(thicknessDirLocal, thicknessDir);
    activeToTop.LocalToMasterVect(lengthDirLocal, lengthDir);

    // cosine of the angle between the thickness direction and the radial direction at the centre (the
    // unit vector from the beam axis to the centre, in the xy plane): > 0 if the + side of the thickness
    // axis faces away from the beam
    const double rCentre = std::hypot(centre[0], centre[1]);
    const double cosThicknessToRadial = (thicknessDir[0] * centre[0] + thicknessDir[1] * centre[1]) / rCentre;
    if (cosThicknessToRadial > 0) {
      ++result.nOutwards;
    }

    // the two faces of the active volume are half a thickness from its centre, along the thickness
    // direction: rInn is the distance from the beam axis of the nearer one
    const double rFaceMinus = std::hypot(centre[0] - halfThickness * thicknessDir[0], centre[1] - halfThickness * thicknessDir[1]);
    const double rFacePlus = std::hypot(centre[0] + halfThickness * thicknessDir[0], centre[1] + halfThickness * thicknessDir[1]);
    const double rInn = std::min(rFaceMinus, rFacePlus);
    result.rInnMin = std::min(result.rInnMin, rInn);
    result.rInnMax = std::max(result.rInnMax, rInn);

    // tilt: angle between the thickness direction and the radial direction, whichever side faces out
    const double cosTilt = std::abs(cosThicknessToRadial);
    const double tiltDeg = std::acos(std::min(1., cosTilt)) * TMath::RadToDeg();
    result.tiltMinDeg = std::min(result.tiltMinDeg, tiltDeg);
    result.tiltMaxDeg = std::max(result.tiltMaxDeg, tiltDeg);

    // angle between the length of the active volume and the beam (z axis of TRKV): cos = |lengthDir . z|
    // = |lengthDir[2]|. Expected 0: it only checks the CAD (and the choice of the longest side as the
    // length), buildLayer warns if it is not
    const double beamAngleDeg = std::acos(std::min(1., std::abs(lengthDir[2]))) * TMath::RadToDeg();
    result.beamAngleMaxDeg = std::max(result.beamAngleMaxDeg, beamAngleDeg);
    // count the staves whose active volume has its local length axis pointing to -z in TRKV (moving
    // along it, z decreases): it depends on how the CAD draws the active volume, and in those staves the
    // modules must be laid against this axis to start from -z (moduleRowSign)
    if (lengthDir[2] < 0) {
      ++result.nLengthTowardMinusZ;
    }

    result.phi[staveNode] = std::atan2(centre[1], centre[0]);
  }
  return result;
}

// On which face of the active volume the chip front goes. The chip front is the TRK sensor face on its
// local +y, which the digitizer treats as the epitaxial layer. With moduleToActiveRotation the module
// +y is the + direction of the thickness axis of the active volume: returns +1 to put the chip front on
// that face, -1 for the opposite one (the modules are then turned by 180 deg about their length).
// nOutwards: staves with the + side of the thickness axis away from the beam (StaveMeasurements).
int chipFrontSign(const TRKMLCADParam& par, const CadLayer& cad, const ActiveVolume& active, const ActiveBox& box, int nOutwards)
{
  const int nStaves = cad.staves.size();
  if (par.sensorFront == "beam") {
    // the staves share one TRKStave<i> volume, so they must all need the same turn
    if (nOutwards != 0 && nOutwards != nStaves) {
      LOGP(fatal, "TRKMLCAD.sensorFront=beam: in CAD layer {} the + face of the active volume thickness points outwards in {} of {} staves",
           cad.node->GetVolume()->GetName(), nOutwards, nStaves);
    }
    // + side of the thickness axis away from the beam: the chip front goes on the other face
    if (nOutwards > 0) {
      return -1;
    }
    return 1;
  }
  // Centre of the cold plate, from its own frame into the active volume frame. Both are daughters of
  // the same mother: LocalToMaster takes the point from the cold plate frame to the mother frame, then
  // MasterToLocal from the mother frame to the active volume frame. Its coordinate along the thickness
  // axis tells on which face of the active volume the cold plate lies.
  auto* coldPlateBox = static_cast<TGeoBBox*>(active.coldPlate->GetVolume()->GetShape());
  double coldPlateInMother[3], coldPlateInActive[3];
  active.coldPlate->GetMatrix()->LocalToMaster(coldPlateBox->GetOrigin(), coldPlateInMother);
  active.node->GetMatrix()->MasterToLocal(coldPlateInMother, coldPlateInActive);
  const int axis = box.thicknessAxis;
  int coldPlateSide = -1;
  if (coldPlateInActive[axis] - box.centre[axis] > 0) {
    coldPlateSide = 1;
  }
  if (par.sensorFront == "towardColdPlate") {
    return coldPlateSide;
  }
  return -coldPlateSide; // awayFromColdPlate
}

// Direction of +z (TRKV, the beam) along the length axis of the active volume: +1 if the + side of the
// length axis points to +z, -1 if it points to -z. The native staves number the modules from -z to +z,
// and the chips of a module along its +z (TRKMLLayer::createStave, TRKSegmentedLayer::createModule):
// placeModules uses this sign to do the same. The modules are placed once in the TRKStave<i>
// volume shared by all the staves of the layer, so one sign serves them all: if the length axis points
// to -z in some staves and to +z in others, the sign of the majority is used and a warning is printed.
// The modules still fill the active volume of every stave, with the chip front on the chosen face; only
// in the other staves they are numbered from +z instead of -z.
int moduleRowSign(const CadLayer& cad, const StaveMeasurements& measured)
{
  const int nStaves = cad.staves.size();
  const int nTowardMinusZ = measured.nLengthTowardMinusZ;
  if (nTowardMinusZ != 0 && nTowardMinusZ != nStaves) {
    LOGP(warning, "CAD layer {}: the length axis of the active volume points to -z in {} of {} staves: modules and chips are numbered as in the native staves only in the majority",
         cad.node->GetVolume()->GetName(), nTowardMinusZ, nStaves);
  }
  // more than half of the staves point to -z (2 x n > N avoids the integer division N / 2)
  if (2 * nTowardMinusZ > nStaves) {
    return -1;
  }
  return 1;
}

// One TRK module, made by O2's own builder (TRKMLLayer::createModule), with chips as thick as the
// sensor: no metal stack, the material around the silicon is in the CAD. Only the module volume is
// created, with its chips and sensors inside; placeModules places it in the stave. The TRKMLLayer object
// is only needed to call createModule(), which uses the layer index (volume names) and the chip
// thickness; radius, stagger, tilt and stave count are not used, but the constructor needs them. The
// stave count is the CAD one rounded up to an even number, because the TRKSegmentedLayer constructor
// asserts that it is even, while a CAD layer may have an odd number of staves (e.g. 21).
TGeoVolume* createTrkModule(int layerIndex, const CadLayer& cad, int nModules)
{
  const int nStaves = cad.staves.size();
  const int nStavesEven = 2 * ((nStaves + 1) / 2);
  const std::string layerName = std::string(GeometryTGeo::getTRKLayerPattern()) + std::to_string(layerIndex);
  TRKMLLayer o2layer(layerIndex, layerName, cad.radius, 0.f, 0.f, nStavesEven, nModules,
                     constants::moduleMLOT::silicon::thickness, MatBudgetParamMode::Thickness);
  return o2layer.createModule();
}

// Swap the numbers of the two chips of each row of the module: 0 <-> 1, 2 <-> 3, ... A native module has
// its chip front (+y) towards the beam and its chips 0, 2, 4, 6 on its -x side. Where the chip front faces
// away from the beam, the module is turned so that its +y points outwards while its +z still points to +z
// (placeModules), so its -x side lies where the +x side of a native module is: with the swap each chip
// gets the number of the native chip at its place. The chip number is the copy number of the chip node
// (read by Detector for the hits) and the end of its name (used by GeometryTGeo for the chip paths).
void swapChipColumns(TGeoVolume* module)
{
  for (int i = 0; i < module->GetNdaughters(); ++i) {
    TGeoNode* chip = module->GetNode(i);
    const int number = chip->GetNumber();
    const int swappedNumber = (number % 2 == 0) ? number + 1 : number - 1;
    chip->SetNumber(swappedNumber);
    chip->SetName(Form("%s_%d", chip->GetVolume()->GetName(), swappedNumber));
  }
}

// Place the daughters of the CAD stave in staveVolume as they are, except the active volume, and the
// holder of the active volume, which is replaced by a copy without it. holderCopies keeps one copy per
// CAD holder volume, shared by the layers that use the same holder.
void copyStaveWithoutActive(TGeoVolume* cadStave, const ActiveVolume& active, std::map<TGeoVolume*, TGeoVolume*>& holderCopies,
                            TGeoVolume* staveVolume)
{
  for (int j = 0; j < cadStave->GetNdaughters(); ++j) {
    TGeoNode* node = cadStave->GetNode(j);
    if (node == active.node) {
      continue;
    }
    TGeoVolume* volume = node->GetVolume();
    if (node == active.holder) {
      TGeoVolume*& copy = holderCopies[volume];
      if (!copy) {
        copy = new TGeoVolumeAssembly(Form("TRKMLCAD_%s", volume->GetName()));
        for (int k = 0; k < volume->GetNdaughters(); ++k) {
          TGeoNode* part = volume->GetNode(k);
          if (part != active.node) {
            copy->AddNode(part->GetVolume(), part->GetNumber(), new TGeoHMatrix(*part->GetMatrix()));
          }
        }
      }
      volume = copy;
    }
    staveVolume->AddNode(volume, node->GetNumber(), new TGeoHMatrix(*node->GetMatrix()));
  }
}

// Place nModules modules in staveVolume, where the active volume was: in a row along its length,
// centred on its centre (shifted by zOffset along z), with the chip front on the face chosen by
// frontSign. As in the native staves, module 0 is at the -z end and the chips of each module are
// numbered along +z.
// activeToStave: matrix from the active volume frame to the stave frame.
// rowSign: +1 if the local length axis of the active volume points to +z, -1 if to -z (moduleRowSign).
void placeModules(TGeoVolume* staveVolume, TGeoVolume* module, const TGeoHMatrix& activeToStave, const ActiveBox& box,
                  const TGeoRotation& moduleToActive, int frontSign, int rowSign, const TRKMLCADParam& par)
{
  const double moduleLength = constants::moduleMLOT::length;
  const double rowLength = moduleRowLength(par);
  for (int m = 0; m < par.nModules; ++m) {
    // centre of module m along z, from the centre of the active volume [cm]: module 0 at the -z end
    const double offsetAlongZ = par.zOffset - rowLength / 2 + m * (moduleLength + par.moduleGap) + moduleLength / 2;
    // the same offset along the local length axis of the active volume, which points to rowSign * z
    double position[3] = {box.centre[0], box.centre[1], box.centre[2]};
    position[box.lengthAxis] += rowSign * offsetAlongZ;
    TGeoTranslation moduleShift(position[0], position[1], position[2]);
    // module frame -> stave frame: moduleToStave = activeToStave x moduleShift x moduleToActive
    // [x lengthTurn] [x frontTurn]. A point in the module frame is first [turned by 180 deg about the
    // module length (z), if the chip front goes on the - face], then [turned by 180 deg about the module
    // thickness (y), if the + side of the length axis points to -z], then its axes go onto those of the
    // active volume, then it is moved to the module position in the active volume, and finally it goes
    // into the stave frame.
    TGeoHMatrix moduleToStave(activeToStave);
    moduleToStave.Multiply(&moduleShift);
    moduleToStave.Multiply(&moduleToActive);
    if (rowSign < 0) {
      // the module z (along which its chips are numbered) would point to -z: turning about y reverses
      // the module z and x and keeps y, so the chips are numbered along +z and the chip front does not move
      TGeoRotation lengthTurn;
      lengthTurn.RotateY(180.);
      moduleToStave.Multiply(&lengthTurn);
    }
    if (frontSign < 0) {
      TGeoRotation frontTurn;
      frontTurn.RotateZ(180.);
      moduleToStave.Multiply(&frontTurn);
    }
    staveVolume->AddNode(module, m, new TGeoHMatrix(moduleToStave));
  }
}

// The CAD staves of a layer in the order of the native numbering (TRKMLLayer::createLayer): stave s at
// phi0 + s * 2pi/N, with phi0 = 0, or half a pitch if N is a multiple of 4. Stave 0 is the CAD stave
// whose active volume centre is nearest to phi0, then increasing phi: the azimuth is counted from half
// a pitch before phi0. Warns if a stave is so close to the edge of this range that rounding could
// make it the first or the last one.
// phi: azimuth of the active volume centre of each stave [rad] (StaveMeasurements).
std::vector<TGeoNode*> orderStavesAsNative(const CadLayer& cad, const std::map<const TGeoNode*, double>& phi)
{
  const int nStaves = cad.staves.size();
  const double pitch = 2 * M_PI / nStaves;
  double phi0 = 0.;
  if (nStaves % 4 == 0) {
    phi0 = pitch / 2;
  }
  // azimuth of a stave from the start of the numbering range (phi0 - pitch / 2), in [0, 2pi); the
  // 4 pi keeps the argument of fmod positive
  auto phiFromStart = [&](const TGeoNode* node) { return std::fmod(phi.at(node) - phi0 + pitch / 2 + 4 * M_PI, 2 * M_PI); };

  std::vector<TGeoNode*> ordered = cad.staves;
  std::sort(ordered.begin(), ordered.end(), [&](TGeoNode* a, TGeoNode* b) { return phiFromStart(a) < phiFromStart(b); });

  for (const TGeoNode* node : ordered) {
    const double fromStart = phiFromStart(node);
    const double fromEdgeDeg = std::min(fromStart, 2 * M_PI - fromStart) * TMath::RadToDeg();
    if (fromEdgeDeg < kNumberingEdgeToleranceDeg) {
      LOGP(warning, "CAD layer {}: a stave is {:.3f} deg from the edge of the numbering range (phi0 = {:.2f} deg +- half a pitch): the stave numbering may depend on rounding",
           cad.node->GetVolume()->GetName(), fromEdgeDeg, phi0 * TMath::RadToDeg());
    }
  }
  return ordered;
}

// TRKLayer<i>: staveVolume placed where each CAD stave is, with copy number s = its position in
// orderedStaves, and the other CAD parts of the layer as they are
TGeoVolume* buildLayerVolume(int layerIndex, TGeoVolume* staveVolume, const std::vector<TGeoNode*>& orderedStaves, const CadLayer& cad)
{
  auto* layerVolume = new TGeoVolumeAssembly(Form("%s%d", GeometryTGeo::getTRKLayerPattern(), layerIndex));
  for (size_t s = 0; s < orderedStaves.size(); ++s) {
    layerVolume->AddNode(staveVolume, s, new TGeoHMatrix(*orderedStaves[s]->GetMatrix()));
  }
  for (TGeoNode* node : cad.others) {
    layerVolume->AddNode(node->GetVolume(), node->GetNumber(), new TGeoHMatrix(*node->GetMatrix()));
  }
  return layerVolume;
}

// Number of staves with the chip front away from the beam
int countFrontOutwards(int frontSign, int nOutwards, int nStaves)
{
  if (frontSign < 0) {
    return nStaves - nOutwards;
  }
  return nOutwards;
}

// Where the chip front faces, for the log: "towards the beam", "outwards" or "outwards in n of N staves"
std::string describeChipFront(int frontSign, int nOutwards, int nStaves)
{
  const int nFrontOutwards = countFrontOutwards(frontSign, nOutwards, nStaves);
  if (nFrontOutwards == 0) {
    return "towards the beam";
  }
  if (nFrontOutwards == nStaves) {
    return "outwards";
  }
  return fmt::format("outwards in {} of {} staves", nFrontOutwards, nStaves);
}

// One log line per layer, with what was found in the CAD and how the modules fit
void logLayer(int layerIndex, const CadLayer& cad, const StaveMeasurements& measured, const TGeoNode* firstStave, int frontSign,
              const ActiveBox& box, const TRKMLCADParam& par)
{
  const int nStaves = cad.staves.size();
  std::string stagger = "";
  if (measured.rInnMax - measured.rInnMin > kStaggerToleranceCm) {
    stagger = fmt::format(" (staggered: up to +{:.2f} mm)", 10 * (measured.rInnMax - measured.rInnMin));
  }
  std::string tilt = fmt::format("{:.1f}", measured.tiltMaxDeg);
  if (measured.tiltMaxDeg - measured.tiltMinDeg > kTiltSpreadToleranceDeg) {
    tilt = fmt::format("{:.1f}-{:.1f}", measured.tiltMinDeg, measured.tiltMaxDeg);
  }
  const double phiStave0Deg = std::remainder(measured.phi.at(firstStave), 2 * M_PI) * TMath::RadToDeg();
  const std::string front = describeChipFront(frontSign, measured.nOutwards, nStaves);
  const char* axisName[3] = {"x", "y", "z"};
  // space left in the active volume around the modules, per side across the width and per end along the length [mm]
  const double spareSideMm = 10 * (box.half[box.widthAxis] - constants::moduleMLOT::width / 2);
  const double spareEndMm = 10 * (box.half[box.lengthAxis] - moduleRowLength(par) / 2 - std::abs(par.zOffset));
  LOGP(info,
       "TRK ML{} <- CAD {}: rInn = {:.2f} cm (silicon face nearest to the beam, at the stave centre){}, {} staves (tilt {} deg, stave 0 at phi = {:.2f} deg) x {} modules, chip front {} ({}), "
       "{} other CAD parts; active volume {:.3f} x {:.4f} x {:.2f} cm (width along its local {}, thickness {}, length {}), "
       "spare {:.3f} mm per side, {:.3f} mm per end",
       layerIndex, cad.node->GetVolume()->GetName(), measured.rInnMin, stagger, nStaves, tilt, phiStave0Deg, par.nModules, front, par.sensorFront,
       cad.others.size(), 2 * box.half[box.widthAxis], 2 * box.half[box.thicknessAxis], 2 * box.half[box.lengthAxis],
       axisName[box.widthAxis], axisName[box.thicknessAxis], axisName[box.lengthAxis], spareSideMm, spareEndMm);
}

// Build TRKLayer<layerIndex> from one CAD layer and place it in motherVolume (TRKV).
// holderCopies: copies of the CAD volumes that hold the active volume, without it (see copyStaveWithoutActive).
void buildLayer(int layerIndex, const CadLayer& cad, const TRKMLCADParam& par, std::map<TGeoVolume*, TGeoVolume*>& holderCopies,
                TGeoVolume* motherVolume)
{
  // the stave definition shared by the staves of the layer, its active volume and its cold plate
  TGeoVolume* cadStave = sharedStaveVolume(cad);
  const ActiveVolume active = findActiveVolume(cadStave, par);

  // size and axes of the active volume, and the rotation of the modules onto it
  const ActiveBox box = measureActiveBox(active.node);
  checkActiveSize(active.node, box, par);
  const TGeoRotation moduleToActive = moduleToActiveRotation(box);
  const TGeoHMatrix activeToStave = activeToStaveMatrix(active);

  // the staves in the TRKV frame, and the face of the active volume that gets the chip front
  const StaveMeasurements measured = measureStaves(cad, activeToStave, box);
  if (measured.beamAngleMaxDeg > kBeamAngleToleranceDeg) {
    LOGP(warning, "CAD layer {}: the length of the active volume is up to {:.2f} deg away from the beam axis",
         cad.node->GetVolume()->GetName(), measured.beamAngleMaxDeg);
  }
  const int frontSign = chipFrontSign(par, cad, active, box, measured.nOutwards);
  const int rowSign = moduleRowSign(cad, measured);

  // TRKStave<i>: the CAD stave without the active volume, plus the TRK modules where it was
  TGeoVolume* module = createTrkModule(layerIndex, cad, par.nModules);
  // chips numbered as in the native modules also where the chip front faces away from the beam. All the
  // staves of the layer share this module, so the swap is done for all or none: if the chip front faces
  // outwards in some staves only, it is done when they are more than half (the log line counts them)
  const int nStaves = cad.staves.size();
  const int nFrontOutwards = countFrontOutwards(frontSign, measured.nOutwards, nStaves);
  if (2 * nFrontOutwards > nStaves) {
    swapChipColumns(module);
  }
  auto* staveVolume = new TGeoVolumeAssembly(Form("%s%d", GeometryTGeo::getTRKStavePattern(), layerIndex));
  copyStaveWithoutActive(cadStave, active, holderCopies, staveVolume);
  placeModules(staveVolume, module, activeToStave, box, moduleToActive, frontSign, rowSign, par);

  // TRKLayer<i>: the staves numbered as in the native layers, plus the other CAD parts of the layer,
  // placed in TRKV where the CAD layer is (the CAD top frame is the TRKV frame)
  const std::vector<TGeoNode*> orderedStaves = orderStavesAsNative(cad, measured.phi);
  TGeoVolume* layerVolume = buildLayerVolume(layerIndex, staveVolume, orderedStaves, cad);
  motherVolume->AddNode(layerVolume, 1, new TGeoHMatrix(*cad.node->GetMatrix()));

  logLayer(layerIndex, cad, measured, orderedStaves.front(), frontSign, box, par);
}

// The daughters of the CAD top volume that are not layers (supports, services, ... if the CAD has
// any) go as they are into an assembly TRKMLCAD_Other, placed in motherVolume (TRKV)
void placeOtherParts(const std::vector<TGeoNode*>& otherParts, const TRKMLCADParam& par, TGeoVolume* motherVolume)
{
  if (otherParts.empty()) {
    return;
  }
  auto* others = new TGeoVolumeAssembly("TRKMLCAD_Other");
  for (TGeoNode* node : otherParts) {
    others->AddNode(node->GetVolume(), node->GetNumber(), new TGeoHMatrix(*node->GetMatrix()));
    LOGP(info, "CAD part {} is not a layer ('{}'): placed in TRKMLCAD_Other", node->GetVolume()->GetName(), par.layerPattern);
  }
  motherVolume->AddNode(others, 1, nullptr);
}
} // namespace

// Steps:
//  1. build the CAD (geom.C, as written by o2-cad-to-tgeo) and register its media (buildCad);
//  2. layers: the daughters of the CAD top named layerPattern*, ordered by radius -> TRKLayer0..4
//     (findCadLayers);
//  For each layer (buildLayer):
//  3. check that all its staves are one CAD volume (sharedStaveVolume), find the active volume and the
//     cold plate of that volume, check their sizes, measure the staves, choose on which face of the
//     active volume the chip front goes;
//  4. TRKStave<i>: a copy of the CAD stave without the active volume (copyStaveWithoutActive), plus
//     nModules TRK modules (TRKMLLayer::createModule) placed where the active volume was (placeModules);
//  5. TRKLayer<i>: TRKStave<i> placed at every CAD stave position, numbered as the native staves
//     (orderStavesAsNative), plus the other CAD parts of the layer (buildLayerVolume); TRKLayer<i> goes
//     into TRKV where the CAD layer was;
//  Then:
//  6. the CAD parts that are not layers, if any, go into TRKMLCAD_Other (placeOtherParts).
void createMLFromCAD(TGeoVolume* motherVolume)
{
  const auto& par = TRKMLCADParam::Instance();
  checkParameters(par);

  TGeoVolume* cadTop = buildCad(par);
  const CadModel model = findCadLayers(cadTop, par);

  // copies of the CAD volumes that hold the active volume, without it, shared by the layers
  std::map<TGeoVolume*, TGeoVolume*> holderCopies;
  for (int i = 0; i < constants::ML::nLayers; ++i) {
    buildLayer(i, model.layers[i], par, holderCopies, motherVolume);
  }

  placeOtherParts(model.otherParts, par, motherVolume);
}

} // namespace trk
} // namespace o2

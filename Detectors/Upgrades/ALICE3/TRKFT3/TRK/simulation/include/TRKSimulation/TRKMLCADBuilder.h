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

#ifndef ALICEO2_TRK_MLCADBUILDER_H
#define ALICEO2_TRK_MLCADBUILDER_H

class TGeoVolume;

namespace o2
{
namespace trk
{
/// Build the middle layers from a CAD model (TRKBase.layoutML=kCAD), configured by TRKMLCADParam.
///
/// Creates TRKLayer0..4 in motherVolume (TRKV) with the TRK hierarchy
///   TRKLayer<i>_1 / TRKStave<i>_<s> / TRKModule<i>_<m> / TRKChip<i>_<c> / TRKSensor<i>_1
/// Each node is named <volume>_<copy number>, as in the native layers: layers and sensors are placed once
/// (copy number 1), staves, modules and chips are numbered from 0 (s = 0..nStaves-1 in order of phi,
/// m = 0..nModules-1 along the stave from -z to +z, c = 0..7 in the module as in the native modules). GeometryTGeo
/// builds the chip IDs from these numbers.
/// The CAD parts of each stave and layer are kept; the active volume of each stave (its silicon) is replaced
/// by TRK modules (TRKMLLayer::createModule) with chips as thick as the sensor. CAD parts that are not layers
/// go into an extra assembly TRKMLCAD_Other.
void createMLFromCAD(TGeoVolume* motherVolume);
} // namespace trk
} // namespace o2

#endif

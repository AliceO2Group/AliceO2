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

/// \file TrackModel.h
/// \brief What the devices after the tracker carry its tracks through (the
///        primary vertexer, PrimaryVertexerDevice.h; the secondary vertexer,
///        SecondaryVertexerDevice.h): the tracking geometry, made on the first
///        timeframe, and its link material, filled as the tracker fills its
///        own, again for each new shipped beam line.

#ifndef GTRK_WORKFLOW_TRACKMODEL_H_
#define GTRK_WORKFLOW_TRACKMODEL_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Workflow/BeamLine.h"
#include "GenericTracking/Workflow/Conditions.h"
#include "GenericTracking/Workflow/GeometryProvider.h"
#include "GenericTracking/Workflow/GridConfig.h"
#include "GenericTracking/Workflow/MaterialLUT.h"
#include "GenericTracking/Workflow/RecoParam.h"

#include "Framework/Logger.h"

#include <format>
#include <memory>
#include <stdexcept>

namespace o2::gtrk::workflow
{

template <DetectorLayout Det>
class TrackModel
{
 public:
  /// Ready for \a beamLine: the tracking geometry on the first call (the
  /// measurement depths of \a conditions), its link material from the
  /// conditions' material LUT when \a beamLine is new.
  void configureFor(const BeamLine& beamLine, const Conditions<Det, true>& conditions)
  {
    if (mTracking && beamLine == mBeamLine) {
      return;
    }
    const auto* lut = conditions.materialLut();
    if (lut == nullptr) {
      throw std::runtime_error(std::format("{}: no material LUT from the CCDB ({})", Det::name, materialLutPath<Det>()));
    }
    if (!mTracking) {
      mTracking = std::make_unique<TrackingGeometry<Det>>(*makeGeometry<Det>(conditions.measurementDepthsCM()));
    }
    mBeamLine = beamLine;
    LOGP(info, "the beam line, the vertices' constraint: {}", describe(mBeamLine));
    const auto& param = recoParam<Det>();
    fillRunLinkMaterial<Det>(mTracking->material(), param, beamSpotConstraint(mBeamLine, param), *lut);
  }

  [[nodiscard]] const TrackingGeometry<Det>& tracking() const { return *mTracking; }
  [[nodiscard]] const BeamLine& beamLine() const { return mBeamLine; }

 private:
  std::unique_ptr<TrackingGeometry<Det>> mTracking; ///< the planes and link material the tracks are carried through
  BeamLine mBeamLine;                               ///< the producer's, the link material was filled for
};

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_TRACKMODEL_H_

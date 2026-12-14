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

/// \file ClusterConverterITS3.h
/// \brief ITS3's decode in the ITS's cluster converter (ITS3.cxx,
///        WorkflowITSMFT/ClusterConverter.h): the library's own, no installed
///        header.

#ifndef GTRK_WORKFLOWITS3_CLUSTERCONVERTERITS3_H_
#define GTRK_WORKFLOWITS3_CLUSTERCONVERTERITS3_H_

#include "GenericTracking/Detectors/ITS3.h"
#include "GenericTracking/WorkflowITS3/Clusters.h"
#include "GenericTracking/WorkflowITSMFT/ClusterConverter.h"
#include "GenericTracking/WorkflowITSMFT/ConditionsITSMFT.h"
#include "GenericTracking/WorkflowITSMFT/ITSMFTInput.h"

#include "Framework/CCDBParamSpec.h"
#include "Framework/ConcreteDataMatcher.h"
#include "Framework/InputRecord.h"
#include "Framework/InputSpec.h"
#include "Framework/Logger.h"
#include "Framework/ProcessingContext.h"
#include "Headers/DataHeader.h"
#include "ITS3Reconstruction/TopologyDictionary.h"
#include "ITSBase/GeometryTGeo.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace o2::gtrk::workflow
{

/// ITS3's: its own topology dictionary (IT3/Calib/ClusterDictionary) and its
/// tiles' orientation, from the ITS's geometry (ITS/Config/Geometry, which
/// builds ITS3's).
template <>
class ClusterDecoder<detectors::ITS3>
{
 public:
  /// None: ITS3's local clusters are in our sensors' frames (Clusters.h).
  [[nodiscard]] static double xOrigin() { return 0.; }

  static void addInputs(std::vector<o2::framework::InputSpec>& inputs)
  {
    const auto geometry = Conditions<detectors::ITS3>::origin();
    inputs.emplace_back("dictionary", o2::header::gDataOriginIT3, "CLUSDICT", 0, o2::framework::Lifetime::Condition, o2::framework::ccdbParamSpec("IT3/Calib/ClusterDictionary"));
    inputs.emplace_back("geomTGeo", geometry, "GEOMTGEO", 0, o2::framework::Lifetime::Condition, o2::framework::ccdbParamSpec(geometry.as<std::string>() + "/Config/Geometry"));
  }

  /// Each delivers a new object through finaliseCCDB; the tiles from the
  /// adopted geometry, at its first timeframe.
  void checkUpdates(o2::framework::ProcessingContext& pc)
  {
    pc.inputs().get<o2::its3::TopologyDictionary*>("dictionary");
    pc.inputs().get<o2::its::GeometryTGeo*>("geomTGeo");
    if (!mTiles) {
      mTiles.emplace(*o2::its::GeometryTGeo::Instance());
    }
  }

  void finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj)
  {
    if (matcher == o2::framework::ConcreteDataMatcher(o2::header::gDataOriginIT3, "CLUSDICT", 0)) {
      mDictionary = static_cast<const o2::its3::TopologyDictionary*>(obj);
      LOGP(info, "ITS3 topology dictionary from the CCDB: {} inner-layer, {} outer-barrel patterns", mDictionary->getSize(true), mDictionary->getSize(false));
      return;
    }
    if (matcher == o2::framework::ConcreteDataMatcher(Conditions<detectors::ITS3>::origin(), "GEOMTGEO", 0)) {
      o2::its::GeometryTGeo::adopt(static_cast<o2::its::GeometryTGeo*>(obj));
      mTiles.reset();
      LOGP(info, "ITS3 GeometryTGeo from the CCDB adopted");
    }
  }

  [[nodiscard]] std::vector<alice::LocalCluster> operator()(const ITSMFTInput::Stream& stream) const
  {
    if (!mTiles) {
      throw std::logic_error("ITS3 clusters decoded before checkUpdates built the tiles");
    }
    return alice::its3LocalClusters(stream.compact, stream.patterns, *mDictionary, *mTiles);
  }

 private:
  const o2::its3::TopologyDictionary* mDictionary = nullptr; ///< the CCDB cache's
  std::optional<alice::ITS3Tiles> mTiles;                    ///< from the adopted geometry, at its first timeframe
};

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOWITS3_CLUSTERCONVERTERITS3_H_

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

/// \file ClusterConverterSpec.h
/// \brief A detector's clusters, as O2's cluster readers publish them, into
///        GTRK/<DET>CLUSTERS (DataSpecs.h): the converter's device, and the
///        outputs every detector's converter shares.

#ifndef GTRK_WORKFLOW_CLUSTERCONVERTERSPEC_H_
#define GTRK_WORKFLOW_CLUSTERCONVERTERSPEC_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Clustering/Cluster.h"
#include "GenericTracking/Workflow/DataSpecs.h"

#include "Framework/ConfigContext.h"
#include "Framework/DataAllocator.h"
#include "Framework/DataProcessorSpec.h"
#include "Framework/OutputSpec.h"
#include "Framework/ProcessingContext.h"
#include "SimulationDataFormat/ConstMCTruthContainer.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"

#include <vector>

namespace o2::gtrk::workflow
{

/// Defined in the detector's own unit (ITS.cxx, MFT.cxx, ITS3.cxx, TRK.cxx,
/// TRKTOF.cxx). The ITS's, ITS3's and MFT's staggered input has one stream
/// per layer, concatenated in layer order.
template <DetectorLayout Det>
o2::framework::DataProcessorSpec getClusterConverterSpec(const o2::framework::ConfigContext& context, bool useMC);

/// A converter's outputs: GTRK/<DET>CLUSTERS, and with \a useMC their labels,
/// GTRK/<DET>CLUSMCTR.
template <DetectorLayout Det>
[[nodiscard]] std::vector<o2::framework::OutputSpec> clusterConverterOutputs(bool useMC)
{
  using o2::framework::Lifetime;
  std::vector<o2::framework::OutputSpec> outputs{o2::framework::OutputSpec{gDataOrigin, description<Det>(kClusters), 0, Lifetime::Timeframe}};
  if (useMC) {
    outputs.emplace_back(gDataOrigin, description<Det>(kClustersMCTruth), 0, Lifetime::Timeframe);
  }
  return outputs;
}

/// A converter's products: \a clusters, and their \a labels, flattened;
/// null without MC.
template <DetectorLayout Det>
void publishClusters(o2::framework::ProcessingContext& pc, const std::vector<Cluster>& clusters, const o2::dataformats::MCTruthContainer<o2::MCCompLabel>* labels)
{
  pc.outputs().snapshot(o2::framework::Output{gDataOrigin, description<Det>(kClusters), 0}, clusters);
  if (labels != nullptr) {
    auto& flat = pc.outputs().make<o2::dataformats::ConstMCTruthContainer<o2::MCCompLabel>>(o2::framework::Output{gDataOrigin, description<Det>(kClustersMCTruth), 0});
    labels->flatten_to(flat);
  }
}

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_CLUSTERCONVERTERSPEC_H_

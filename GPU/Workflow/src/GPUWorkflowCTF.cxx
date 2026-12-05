// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// @file   GPUWorkflowCTF.cxx
/// @author David Rohr
/// @brief  Filtering of the TPC compressed clusters input by selected IR frames, as in the TPC entropy encoder

#include "GPUWorkflow/GPUWorkflowSpec.h"
#include "GPUO2InterfaceConfiguration.h"
#include "TPCClusterDecompressionFilter.inc"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/InputRecord.h"
#include "CommonUtils/IRFrameSelector.h"
#include "CommonDataFormat/IRFrame.h"
#include <cmath>
#include <memory>

namespace o2::gpu
{
namespace gpurecoworkflow_internals
{
struct GPURecoWorkflowSpec_CTFFilter {
  o2::utils::IRFrameSelector selector;
  GPUTPCClusterInputFilter filter;
  size_t marginBwd = 0, marginFwd = 0;
};
} // namespace gpurecoworkflow_internals

void GPURecoWorkflowSpec::initFunctionCTFFilter(o2::framework::InitContext& ic)
{
  mCTFFilter = std::make_shared<gpurecoworkflow_internals::GPURecoWorkflowSpec_CTFFilter>();
  mCTFFilter->marginBwd = ic.options().get<uint32_t>("irframe-margin-bwd");
  mCTFFilter->marginFwd = ic.options().get<uint32_t>("irframe-margin-fwd");
  mCTFFilter->filter.maxZ = ic.options().get<float>("irframe-clusters-maxz");
  mCTFFilter->filter.etaFactor = 1.f / (tanf(2 * atanf(expf(-ic.options().get<float>("irframe-clusters-maxeta")))));
  mCTFFilter->filter.chkFunction = [selector = &mCTFFilter->selector](const o2::InteractionRecord& chkVal, float chkExt) { return selector->check(o2::dataformats::IRFrame(chkVal, chkVal + 1), chkExt, 0) < 0; };
  mConfig->configProcessing.tpcInputFilter = &mCTFFilter->filter;
}

void GPURecoWorkflowSpec::setCTFFilterIRFrames(o2::framework::ProcessingContext* pc)
{
  if (pc) {
    mCTFFilter->selector.setSelectedIRFrames(pc->inputs().get<gsl::span<o2::dataformats::IRFrame>>("selIRFrames"), mCTFFilter->marginBwd, mCTFFilter->marginFwd, 0, true);
  } else {
    mCTFFilter->selector.clear();
  }
}

} // namespace o2::gpu

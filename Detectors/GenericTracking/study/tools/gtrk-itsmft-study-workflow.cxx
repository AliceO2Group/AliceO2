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

/// \file gtrk-itsmft-study-workflow.cxx
/// \brief The clusters of `GTRK_STUDY_DETECTOR` -- the ITS, ITS3 (with the
///        ITS's cluster reader) or the MFT -- from O2's reader or upstream,
///        with the study's sink (StudyWorkflow.h); one executable per layout
///        (study/CMakeLists.txt).

#include "StudyWorkflow.h"

#include "CommonUtils/ConfigurableParam.h"
#include "Framework/CallbacksPolicy.h"

using namespace o2::framework;

// DPL looks both of these up by symbol before runDataProcessing.h is included,
// so they have to keep external linkage.
// NOLINTNEXTLINE(misc-use-internal-linkage)
void customize(std::vector<o2::framework::CallbacksPolicy>& policies) { o2::raw::HBFUtilsInitializer::addNewTimeSliceCallback(policies); }

// NOLINTNEXTLINE(misc-use-internal-linkage)
void customize(std::vector<o2::framework::ConfigParamSpec>& workflowOptions) { o2::gtrk::study::addStudyOptions(workflowOptions); }

#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/ITS3.h"
#include "GenericTracking/Detectors/MFT.h"

#include "Framework/runDataProcessing.h" // IWYU pragma: keep
#include "ITSMFTWorkflow/ClusterReaderSpec.h"

#include <string>
#include <type_traits>

WorkflowSpec defineDataProcessing(const ConfigContext& context)
{
  o2::conf::ConfigurableParam::updateFromString(context.options().get<std::string>("configKeyValues"));

  using Det = o2::gtrk::detectors::GTRK_STUDY_DETECTOR;
  const bool useMC = !context.options().get<bool>("disable-mc");
  const bool staggered = o2::gtrk::workflow::staggeredInput<Det>(context);
  const auto reader = [&] {
    if constexpr (std::is_same_v<Det, o2::gtrk::detectors::MFT>) {
      return o2::itsmft::getMFTClusterReaderSpec(useMC, staggered, true, false);
    } else {
      return o2::itsmft::getITSClusterReaderSpec(useMC, staggered, true, false);
    }
  }();
  auto specs = o2::gtrk::study::studyChain<Det>(context, {reader});

  const o2::raw::HBFUtilsInitializer hbfIni(context, specs);

  return specs;
}

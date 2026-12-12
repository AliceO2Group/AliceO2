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

#include "MFTWorkflow/RecoWorkflow.h"
#include "MFTWorkflow/CARecoWorkflow.h"
#include "DataFormatsITSMFT/DPLAlpideParamInitializer.h"
#include "CommonUtils/ConfigurableParam.h"
#include "DetectorsRaw/HBFUtilsInitializer.h"
#include "Framework/CallbacksPolicy.h"
#include "Framework/CompletionPolicyHelpers.h"

using namespace o2::framework;

void customize(std::vector<o2::framework::CallbacksPolicy>& policies)
{
  o2::raw::HBFUtilsInitializer::addNewTimeSliceCallback(policies);
}

void customize(std::vector<o2::framework::CompletionPolicy>& policies)
{
  policies.push_back(CompletionPolicyHelpers::consumeWhenAllOrdered(".*(?:MFT|mft).*[W,w]riter.*"));
}

void customize(std::vector<o2::framework::ConfigParamSpec>& workflowOptions)
{
  std::vector<o2::framework::ConfigParamSpec> options{
    {"digits-from-upstream", o2::framework::VariantType::Bool, false, {"digits will be provided from upstream, skip digits reader"}},
    {"clusters-from-upstream", o2::framework::VariantType::Bool, false, {"clusters will be provided from upstream, skip clusterizer"}},
    {"disable-root-output", o2::framework::VariantType::Bool, false, {"do not write output root files"}},
    {"disable-mc", o2::framework::VariantType::Bool, false, {"disable MC propagation even if available"}},
    {"disable-tracking", o2::framework::VariantType::Bool, false, {"disable tracking step"}},
    {"run-assessment", o2::framework::VariantType::Bool, false, {"run MFT assessment workflow"}},
    {"disable-process-gen", o2::framework::VariantType::Bool, false, {"disable processing of all generated tracks (depends on --run-assessment)"}},
    {"configKeyValues", VariantType::String, "", {"Semicolon separated key=value strings"}},
    {"nThreads", VariantType::Int, 1, {"Number of threads"}},
    {"use-geom", VariantType::Bool, false, {"alias for --use-full-geometry"}},
    {"use-full-geometry", o2::framework::VariantType::Bool, false, {"use full geometry instead of the light-weight MFT part"}},
    {"use-irframes", o2::framework::VariantType::Bool, false, {"consume ITS IR frames"}},
    {"tracking-mode", VariantType::String, "sync", {"sync,async,cosmics,unset,off; async uses 3 passes by default (MFTCATrackerParam.nIterations=-1); set nIterations=1 to retain one pass"}},
    {"run-tracks2records", o2::framework::VariantType::Bool, false, {"run MFT alignment tracks to records workflow"}},
    {"cluster-rof-branch-only", o2::framework::VariantType::Bool, false, {"writer will store only ClustersROF branch"}},
    {"enable-ca-tracking", o2::framework::VariantType::Bool, false, {"use the new CA algorithm for tracking"}}};
  o2::raw::HBFUtilsInitializer::addConfigOption(options);
  o2::itsmft::DPLAlpideParamInitializer::addMFTConfigOption(options);
  std::swap(workflowOptions, options);
}

#include "Framework/runDataProcessing.h"

WorkflowSpec defineDataProcessing(ConfigContext const& configcontext)
{
  // Update the (declared) parameters if changed from the command line
  o2::conf::ConfigurableParam::updateFromString(configcontext.options().get<std::string>("configKeyValues"));
  // write the configuration
  o2::conf::ConfigurableParam::writeINI("o2mftrecoflow_configuration.ini");

  // Check if the new CA tracking algorithm is requested
  bool useCATracking = configcontext.options().get<bool>("enable-ca-tracking");

  o2::framework::WorkflowSpec workflow;
  if (useCATracking) {
    const auto options = o2::mft::ca::readWorkflowOptions(configcontext, o2::mft::ca::WorkflowKind::Reconstruction);
    workflow = o2::mft::ca_reco_workflow::getWorkflow(options);
    o2::conf::ConfigurableParam::writeINI("o2mftcarecoflow_configuration.ini");
  } else {
    auto useMC = !configcontext.options().get<bool>("disable-mc");
    auto extDigits = configcontext.options().get<bool>("digits-from-upstream");
    auto extClusters = configcontext.options().get<bool>("clusters-from-upstream");
    auto disableRootOutput = configcontext.options().get<bool>("disable-root-output");
    auto runAssessment = configcontext.options().get<bool>("run-assessment");
    auto processGen = !configcontext.options().get<bool>("disable-process-gen");
    auto runTracking = !configcontext.options().get<bool>("disable-tracking");
    auto nThreads = configcontext.options().get<int>("nThreads");
    auto runTracks2Records = configcontext.options().get<bool>("run-tracks2records");
    auto useGeom = configcontext.options().get<bool>("use-full-geometry");
    auto doStag = o2::itsmft::DPLAlpideParamInitializer::isMFTStaggeringEnabled(configcontext);
    auto clrofOnly = configcontext.options().get<bool>("cluster-rof-branch-only");

    workflow = o2::mft::reco_workflow::getWorkflow(
      useMC,
      doStag,
      useGeom,
      extDigits,
      extClusters,
      clrofOnly,
      disableRootOutput,
      runAssessment,
      processGen,
      runTracking,
      nThreads,
      runTracks2Records);
  }

  o2::raw::HBFUtilsInitializer hbfInitializer(configcontext, workflow);
  return workflow;
}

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

#include <algorithm>
#include "CommonUtils/ConfigurableParam.h"
#include "CommonUtils/StringUtils.h"
#include "Framework/ConfigParamSpec.h"
#include "Framework/Logger.h"
#include "Framework/CallbacksPolicy.h"
#include "GlobalTrackingWorkflowHelpers/InputHelper.h"
#include "GlobalTrackingWorkflowHelpers/NoInpDummyOutSpec.h"
#include "DetectorsRaw/HBFUtilsInitializer.h"
#include "DataFormatsITSMFT/DPLAlpideParamInitializer.h"
#include "O2Align/AlignmentSpec.h"
#include "O2Align/Params.h"
#include "TPCCalibration/CorrectionMapsOptions.h"
#include "TPCWorkflow/TPCScalerSpec.h"

using namespace o2::framework;
using GID = o2::dataformats::GlobalTrackID;
using DetID = o2::detectors::DetID;

void customize(std::vector<o2::framework::CallbacksPolicy>& policies)
{
  o2::raw::HBFUtilsInitializer::addNewTimeSliceCallback(policies);
}
void customize(std::vector<ConfigParamSpec>& workflowOptions)
{
  std::vector<o2::framework::ConfigParamSpec> options{
    {"disable-mc", o2::framework::VariantType::Bool, false, {"enable MC propagation"}},
    {"track-sources", VariantType::String, std::string{GID::ALL}, {"comma-separated list of track sources to use, cosmic-ext for TrackCosmicExtended"}},
    {"detectors", VariantType::String, "ITS", {"comma-separated list of detectors or their hyphen-separated combinations, e.g. ITS,ITS-TRD,TOF-ITS: the union defines the detectors in the alignment (clusters to load), the tracks must be built by exactly the detectors of one of the listed combinations. MFT (standalone MFT tracks) implies loading ITS, which refits the vertex constraining them"}},
    {"with-its3", VariantType::Bool, false, {"ITS3 alignment mode"}},
    {"output", VariantType::String, "", {"output steering"}},
    {"disable-root-input", VariantType::Bool, false, {"disable root-files input reader"}},
    {"configKeyValues", VariantType::String, "", {"Semicolon separated key=value strings ..."}}};
  o2::raw::HBFUtilsInitializer::addConfigOption(options);
  o2::tpc::CorrectionMapsOptions::addGlobalOptions(options);
  o2::itsmft::DPLAlpideParamInitializer::addITSConfigOption(options);
  o2::itsmft::DPLAlpideParamInitializer::addMFTConfigOption(options);
  std::swap(workflowOptions, options);
}
#include "Framework/runDataProcessing.h"

WorkflowSpec defineDataProcessing(ConfigContext const& cfg)
{
  const std::string PVDef = "pvertexer.useMeanVertexConstraint=false;pvertexer.meanVertexExtraErrSelection=0.2;pvertexer.iniScale2=100;pvertexer.acceptableScale2=10.;pvertexer.useTimeInChi2=false;";
  o2::conf::ConfigurableParam::updateFromString(PVDef); // first set proper defaults of PV refitting, the CL options will override them if provided
  o2::conf::ConfigurableParam::updateFromString(cfg.options().get<std::string>("configKeyValues"));
  const GID::mask_t allowedSourcesTrc = GID::getSourcesMask("ITS,TPC,ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF,MFT");
  const GID::mask_t allowedSourcesClus = GID::getSourcesMask("ITS,TPC,TRD,TOF,MFT");
  const auto srcTracks = cfg.options().get<std::string>("track-sources");
  bool isCosmicExt = srcTracks == "cosmic-ext";
  GID::mask_t dets;
  std::vector<DetID::mask_t> detCombinations;
  for (const auto& combo : o2::utils::Str::tokenize(cfg.options().get<std::string>("detectors"), ',')) {
    std::string comboList = combo;
    std::replace(comboList.begin(), comboList.end(), '-', ',');
    const GID::mask_t comboMask = allowedSourcesClus & GID::getSourcesMask(comboList);
    if (comboMask.none()) {
      continue;
    }
    if (comboMask[GID::MFT] && comboMask.count() > 1) {
      LOGP(fatal, "MFT cannot be combined with other detectors in a track: {}", combo);
    }
    dets |= comboMask;
    detCombinations.push_back(GID::getSourcesDetectorsMask(comboMask));
  }
  const auto useMC = !cfg.options().get<bool>("disable-mc");
  const auto withITS3 = cfg.options().get<bool>("with-its3");
  o2::align::OutputEnum output(cfg.options().get<std::string>("output"));

  // rectify options
  if (output[o2::align::OutputOpt::Regularize] && (output[o2::align::OutputOpt::ProcessData] || output[o2::align::OutputOpt::MilleData] || output[o2::align::OutputOpt::VerboseGBL])) {
    LOGP(fatal, "Regularize cannot be combined with the options processing data (ProcessData, MilleData, VerboseGBL)");
  }
  if (output[o2::align::OutputOpt::MilleRes] || output[o2::align::OutputOpt::WeakModesDiag] || output[o2::align::OutputOpt::WeakModesDiagIni] || output[o2::align::OutputOpt::Regularize]) {
    output.reset(o2::align::OutputOpt::ProcessData);
  }
  if (output[o2::align::OutputOpt::MilleData] || output[o2::align::OutputOpt::VerboseGBL]) {
    output.set(o2::align::OutputOpt::ProcessData);
  }
  GID::mask_t srcTrc;
  if (!isCosmicExt) { // the cosmic tracks are read as a whole
    srcTrc = allowedSourcesTrc & GID::getSourcesMask(srcTracks);
  }
  if (dets[GID::MFT]) {
    if (isCosmicExt) {
      LOGP(fatal, "MFT is not supported for cosmics");
    }
    // the vertex constraining the MFT tracks is refitted with the ITS tracks of its contributors: the ITS clusters are loaded and the
    // ITS branch is built, the barrel tracks are aligned only if they match a --detectors combination. --track-sources is used as
    // given, see the checks below
    dets |= GID::getSourcesMask("ITS");
  } else {
    srcTrc &= ~GID::getSourcesMask("MFT");
  }

  if (!isCosmicExt) { // --track-sources is used as given: it must be able to provide every --detectors combination
    const bool fatal = output[o2::align::OutputOpt::ProcessData];
    for (const auto comb : detCombinations) {
      bool provided = false;
      for (int src = 0; src < GID::NSources && !provided; ++src) {
        provided = srcTrc[src] && (GID::getSourceDetectorsMask(src) & comb) == comb;
      }
      if (!provided) {
        if (fatal) {
          LOGP(fatal, "--track-sources {} cannot provide the --detectors combination {}", srcTracks, DetID::getNames(comb, '-'));
        } else {
          LOGP(warn, "No --track-sources entry contains all the detectors of the --detectors combination {}", DetID::getNames(comb, '-'));
        }
      }
    }
    // the PV refit (constraint of the barrel and of the MFT tracks) uses the standalone ITS tracks of the vertex contributors,
    // loaded only with the ITS source; it needs them only if ITS is aligned (refitPV is a no-op otherwise) or for the MFT tracks
    const bool needsITSTracks = dets[GID::MFT] || (dets[GID::ITS] && (srcTrc & GID::getSourcesMask("ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF")).any());
    if (fatal && o2::align::Params::Instance().usePVConstraintMinTracks > 0 && needsITSTracks && !srcTrc[GID::ITS]) {
      LOGP(fatal, "The PV constraint (AlignParams.usePVConstraintMinTracks > 0) needs the ITS source in --track-sources for the ITS refit of the vertex");
    }
  }

  WorkflowSpec specs;

  bool requestCTPLumi = false;

  if (output[o2::align::OutputOpt::ProcessData]) {
    if (!isCosmicExt) {
      if (dets[GID::TPC]) { // the TPC cluster transformation needs the scalers
        auto sclOpt = o2::tpc::CorrectionMapsOptions::parseGlobalOptions(cfg.options());
        requestCTPLumi = sclOpt.requestCTPLumi;
        srcTrc = srcTrc | (GID::getSourcesMask("CTP") | GID::getSourcesMask("TPC"));
        specs.emplace_back(o2::tpc::getTPCScalerSpec(sclOpt));
      }
      // the TPC refit needs the TPC tracks referred by the matches, even if standalone TPC is not processed
      const GID::mask_t srcTrcLoad = (dets[GID::TPC] && (srcTrc & GID::getSourcesMask("ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF")).any()) ? (srcTrc | GID::getSourcesMask("TPC")) : srcTrc;
      o2::globaltracking::InputHelper::addInputSpecs(cfg, specs, dets, srcTrc, srcTrcLoad, useMC);
      o2::globaltracking::InputHelper::addInputSpecsPVertex(cfg, specs, useMC);
    } else {
      o2::globaltracking::InputHelper::addInputSpecsCosmicsExtended(cfg, specs);
    }
  } else {
    specs.emplace_back(o2::globaltracking::getNoInpDummyOutSpec(0));
  }

  specs.emplace_back(o2::align::getAlignmentSpec(srcTrc, dets, detCombinations, isCosmicExt, useMC, withITS3, requestCTPLumi, output, o2::itsmft::DPLAlpideParamInitializer::isITSStaggeringEnabled(cfg), o2::itsmft::DPLAlpideParamInitializer::isMFTStaggeringEnabled(cfg)));

  o2::raw::HBFUtilsInitializer hbfIni(cfg, specs);
  return std::move(specs);
}

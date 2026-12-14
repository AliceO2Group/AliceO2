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

/// \file gtrk-trk-reco-workflow.cxx
/// \brief ALICE 3's tracking on the TRK's and FT3's clusters: GenericTracking's
///        tracks and vertices out (TrackerSpec.h).
///
/// O2's TRK and FT3 cluster readers (unless `--clusters-from-upstream`), the
/// converter of their per-layer streams, the measurement producer and the
/// tracker of the TRKFT3 layout, the topology dictionaries as CCDB
/// conditions. With `--vertices-from-upstream` the tracker takes the native
/// seeding vertices (GTRK/TRKEXTSEEDVTX) from the workflow before it in the pipe.
/// With `--detector trktof` the layout is TRKFT3TOF (Detectors/TRKFT3TOF.h): the
/// IOTOF's clusters too (O2's TF3 cluster reader, unless
/// `--clusters-from-upstream`), found, owned and fitted by the tracking as
/// the TRK's, the material LUT `TRK/Param/MatLUTTOF`. The products are the
/// same: GTRK/TRKTRACKS, whose cluster references then hold TOF rows.
/// With `--primary-vertexing` the primary vertexer follows the tracker
/// (PrimaryVertexerSpec.h): GTRK/TRKPV and GTRK/TRKPVCONTR, the vertices and
/// their contributors, from the tracks' fits and time boxes, and
/// GTRK/TRKPVASSOC with GTRK/TRKPVASSOCREF, every other track with the
/// vertices its time box holds; with
/// `--detector trktof` the tracks' fine TOF times also split candidates
/// within a nominal crossing and give each vertex its t0; with MC,
/// GTRK/TRKPVMCTR holds each vertex's collision.
/// With `--secondary-vertexing` (and `--primary-vertexing`) the secondary
/// vertexer follows the primary vertexer (SecondaryVertexerSpec.h):
/// GTRK/SVPAIR, GTRK/SVCASC and GTRK/SV3BODY, the pairs, cascades and
/// three-body decays of its channels among the tracks on the vertices'
/// association, as indices, and GTRK/SVCASCROW, the tracked cascades' own
/// rows; with `--secondary-vertex-records` their full records too,
/// GTRK/SVPAIRFULL, GTRK/SVCASCFULL, GTRK/SV3BODYFULL and the rows'
/// GTRK/SVCASCROWCHI2; with MC, GTRK/SVPAIRMCTR, GTRK/SVCASCMCTR and
/// GTRK/SV3BODYMCTR, the records' tracks' and own rows' MC labels.
/// No adaptor: ALICE 3 has no O2 track format yet.

#include "GenericTracking/Workflow/PrimaryVertexerSpec.h"
#include "GenericTracking/Workflow/RecoWorkflow.h"
#include "GenericTracking/Workflow/SecondaryVertexerSpec.h"

#include "CommonUtils/ConfigurableParam.h"
#include "Framework/CallbacksPolicy.h"

using namespace o2::framework;

// DPL looks both of these up by symbol before runDataProcessing.h is included,
// so they have to keep external linkage.
// NOLINTNEXTLINE(misc-use-internal-linkage)
void customize(std::vector<o2::framework::CallbacksPolicy>& policies) { o2::raw::HBFUtilsInitializer::addNewTimeSliceCallback(policies); }

// NOLINTNEXTLINE(misc-use-internal-linkage)
void customize(std::vector<o2::framework::ConfigParamSpec>& workflowOptions)
{
  o2::gtrk::workflow::addRecoOptions(workflowOptions);
  workflowOptions.push_back(ConfigParamSpec{"detector", VariantType::String, "trk", {"trk or trktof: the TRKFT3 layout, or TRKFT3TOF with the IOTOF's layers"}});
  workflowOptions.push_back(ConfigParamSpec{"primary-vertexing", VariantType::Bool, false, {"the primary vertexer after the tracker: primary vertices from the tracks and their time boxes"}});
  workflowOptions.push_back(ConfigParamSpec{"secondary-vertexing", VariantType::Bool, false, {"the secondary vertexer after the primary vertexer: the decays of its channels (V0s, cascades) among the tracks"}});
  workflowOptions.push_back(ConfigParamSpec{"secondary-vertex-records", VariantType::Bool, false, {"with --secondary-vertexing: the full records beside the indices"}});
}

#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Detectors/TRKFT3TOF.h"

#include "Framework/runDataProcessing.h" // IWYU pragma: keep
#include "IOTOFWorkflow/ClusterReaderSpec.h"
#include "TRKWorkflow/ClusterReaderSpec.h"

#include <stdexcept>
#include <string>

WorkflowSpec defineDataProcessing(const ConfigContext& context)
{
  o2::conf::ConfigurableParam::updateFromString(context.options().get<std::string>("configKeyValues"));

  const bool useMC = !context.options().get<bool>("disable-mc");
  const auto detector = context.options().get<std::string>("detector");
  if (detector != "trk" && detector != "trktof") {
    throw std::invalid_argument("--detector " + detector + ": trk or trktof");
  }
  auto specs = detector == "trktof"
                 ? o2::gtrk::workflow::trackingChain<o2::gtrk::detectors::TRKFT3TOF>(context, {o2::trk::getTRKClusterReaderSpec(useMC), o2::trk::getFT3ClusterReaderSpec(useMC), o2::iotof::getIOTOFClusterReaderSpec(useMC)})
                 : o2::gtrk::workflow::trackingChain<o2::gtrk::detectors::TRKFT3>(context, {o2::trk::getTRKClusterReaderSpec(useMC), o2::trk::getFT3ClusterReaderSpec(useMC)});
  if (context.options().get<bool>("primary-vertexing")) {
    specs.push_back(detector == "trktof" ? o2::gtrk::workflow::getPrimaryVertexerSpec<o2::gtrk::detectors::TRKFT3TOF>(useMC) : o2::gtrk::workflow::getPrimaryVertexerSpec<o2::gtrk::detectors::TRKFT3>(useMC));
  }

  if (context.options().get<bool>("secondary-vertexing")) {
    if (!context.options().get<bool>("primary-vertexing")) {
      throw std::invalid_argument("--secondary-vertexing takes the primary vertexer's association: it needs --primary-vertexing");
    }
    const bool fullRecords = context.options().get<bool>("secondary-vertex-records");
    specs.push_back(detector == "trktof" ? o2::gtrk::workflow::getSecondaryVertexerSpec<o2::gtrk::detectors::TRKFT3TOF>(fullRecords, useMC) : o2::gtrk::workflow::getSecondaryVertexerSpec<o2::gtrk::detectors::TRKFT3>(fullRecords, useMC));
  } else if (context.options().get<bool>("secondary-vertex-records")) {
    throw std::invalid_argument("--secondary-vertex-records goes with --secondary-vertexing");
  }

  const o2::raw::HBFUtilsInitializer hbfIni(context, specs);

  return specs;
}

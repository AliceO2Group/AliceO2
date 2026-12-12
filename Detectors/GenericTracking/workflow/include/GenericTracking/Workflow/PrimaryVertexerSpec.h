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

/// \file PrimaryVertexerSpec.h
/// \brief The primary vertexer, gtrk-<det>-primary-vertexer: the tracker's
///        tracks and the producer's measurements in, the primary vertices
///        out (DataSpecs.h's kPrimaryVertices, kPrimaryVertexContributors
///        and the other tracks' association, kPrimaryVertexAssociations and
///        kPrimaryVertexAssociationRanges; with MC, the clusters' labels in and
///        kPrimaryVertexMCTruth out). One device per detector, its own
///        instantiation; ALICE 3's layouts only.

#ifndef GTRK_WORKFLOW_PRIMARYVERTEXERSPEC_H_
#define GTRK_WORKFLOW_PRIMARYVERTEXERSPEC_H_

#include "GenericTracking/Base/LayerSpec.h"

#include "Framework/DataProcessorSpec.h"

namespace o2::gtrk::workflow
{

template <DetectorLayout Det>
o2::framework::DataProcessorSpec getPrimaryVertexerSpec(bool useMC);

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_PRIMARYVERTEXERSPEC_H_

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

/// \file SecondaryVertexerSpec.h
/// \brief The secondary vertexer, gtrk-<det>-secondary-vertexer: the
///        tracker's tracks, the producer's measurements and the primary
///        vertexer's vertices and association in, the pairs, cascades and
///        three-body decays of its channels out (DataSpecs.h's
///        kSecondaryPairs, kSecondaryCascades, kSecondaryThreeBodies and the
///        tracked cascades' own rows, kSecondaryCascadeRows; with
///        \a fullRecords their full records and kSecondaryCascadeRowChi2
///        too; with \a useMC, the clusters' labels in and the records'
///        kSecondaryPairMCTruth, kSecondaryCascadeMCTruth and
///        kSecondaryThreeBodyMCTruth out). One device
///        per detector, its own instantiation; ALICE 3's layouts only.

#ifndef GTRK_WORKFLOW_SECONDARYVERTEXERSPEC_H_
#define GTRK_WORKFLOW_SECONDARYVERTEXERSPEC_H_

#include "GenericTracking/Base/LayerSpec.h"

#include "Framework/DataProcessorSpec.h"

namespace o2::gtrk::workflow
{

template <DetectorLayout Det>
o2::framework::DataProcessorSpec getSecondaryVertexerSpec(bool fullRecords, bool useMC);

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_SECONDARYVERTEXERSPEC_H_

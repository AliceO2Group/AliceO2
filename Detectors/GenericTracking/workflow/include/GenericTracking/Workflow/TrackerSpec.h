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

/// \file TrackerSpec.h
/// \brief The tracking device, gtrk-<det>-tracker: the measurements in, the
///        tracks and the seeding vertexer's vertices out, in GenericTracking's
///        own formats (DataSpecs.h's kTracks, kTrackOffsets,
///        kTrackReferences, kSeedingVertices, kSeedingVertexContributors). One device per detector, its own
///        instantiation.

#ifndef GTRK_WORKFLOW_TRACKERSPEC_H_
#define GTRK_WORKFLOW_TRACKERSPEC_H_

#include "GenericTracking/Base/LayerSpec.h"

#include "Framework/DataProcessorSpec.h"

#include <memory>

namespace o2::gtrk::workflow
{

/// The device; with \a withVertices the native seeding vertices (kExternalSeedingVertices) are
/// an input.
template <DetectorLayout Det>
o2::framework::DataProcessorSpec getTrackerSpec(bool withVertices);

class GPURecoTracking;

/// \a Det's tracking inside the GPU reconstruction (GPURecoTracking.h), the
/// same timeframe as the device's.
template <DetectorLayout Det>
std::unique_ptr<GPURecoTracking> makeGPURecoTrackingOf();

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_TRACKERSPEC_H_

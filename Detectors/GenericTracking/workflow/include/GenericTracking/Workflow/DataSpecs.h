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

/// \file DataSpecs.h
/// \brief The origin and descriptions the GTRK devices exchange, and the
///        tracking's input as its consumers bind it.
///
/// One place, so that a producer and a consumer cannot disagree about a
/// spelling that the framework only checks at run time.
///
/// The timeframe's start is o2::framework::TimingInfo's, its length
/// o2::raw::HBFUtils'; the rest is the detector's RecoParam.

#ifndef GTRK_WORKFLOW_DATASPECS_H_
#define GTRK_WORKFLOW_DATASPECS_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Tracking/LinkMaterial.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/PairCut.h"
#include "GenericTracking/Workflow/GridConfig.h"
#include "GenericTracking/Workflow/RecoParam.h"

#include "DetectorsCommonDataFormats/DetID.h"
#include "Framework/InputRecord.h"
#include "Framework/InputSpec.h"
#include "Framework/Lifetime.h"
#include "Framework/ProcessingContext.h"
#include "Headers/DataHeader.h"

#include <gsl/span>

#include <cctype>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace o2::gtrk::workflow
{

inline constexpr o2::header::DataOrigin gDataOrigin{"GTRK"};

/// \a Det's data origin, its O2 detector's: its readers' and its conditions'
/// (`Conditions<Det>::origin()`).
template <DetectorLayout Det>
[[nodiscard]] constexpr o2::header::DataOrigin detectorOrigin()
{
  return o2::detectors::DetID::getDataOrigin(DetIDOf<Det>::value);
}

// A detector's messages are GTRK/<DET><kind>, <DET> its data origin
// (`detectorOrigin<Det>()`): GTRK/ITSCLUSTERS, GTRK/MFTMEAS, ..., so that
// the chains of several detectors run in one workflow; the secondary
// vertexer's products alone carry no prefix.

/// A flat array of gtrk::Cluster, one timeframe per message.
inline constexpr std::string_view kClusters{"CLUSTERS"};

/// The MC labels of that array, as an MCTruthContainer; with MC only.
inline constexpr std::string_view kClustersMCTruth{"CLUSMCTR"};

/// One SoA column of Measurement per message part, the subspecification being
/// gtrk::MeasurementColumn, followed by the grid prefix-offset part. DPL
/// frames the parts, so no additional message header is needed.
inline constexpr std::string_view kMeasurements{"MEAS"};

/// What the measurements are relative to (GridConfig.h's MeasurementGeometry):
/// the beam line subtracted from their x and y and the grid they are binned
/// in, the producer's for this timeframe.
inline constexpr std::string_view kMeasurementGeometry{"MEASGEO"};

/// The tracking's material about that beam line (LinkMaterial.h's
/// `LinkMaterial<Det>`, as its bytes), which the producer fills from the
/// material LUT to size the grid: whoever carries tracks through the
/// detector takes it from here, and only the producer needs the LUT for it.
/// Every timeframe of one beam line gets the same shared-memory block.
inline constexpr std::string_view kLinkMaterial{"LINKMAT"};

/// The external seeding vertices, an optional input of the tracking: a flat array of
/// gtrk::SeedingVertex sorted by `timePS`, `timePS` and `widthPS` in ps from the
/// timeframe's start, z in cm, `varZ` and `varTransverse` in cm^2 in the frame
/// of the shipped beam line. The study's MC vertex reader fills it.
inline constexpr std::string_view kExternalSeedingVertices{"EXTSEEDVTX"};

// The tracking device's products (TrackerSpec.h), one message each, every
// timeframe, empty when there is nothing.

/// The tracks: a flat array of the committed tracks' records
/// (`TrackRecord<Det>`), in the tracker's order, every record with its
/// refit's status.
inline constexpr std::string_view kTracks{"TRACKS"};

/// Where each track's references begin in kTrackReferences: a std::uint32_t
/// per track and one after the last, from 0.
inline constexpr std::string_view kTrackOffsets{"TRKOFF"};

/// The tracks' references (`TrackReferenceRecord<Det>`), track after track,
/// each in path order; a reference of source 0 is a row of the same
/// timeframe's measurement message.
inline constexpr std::string_view kTrackReferences{"TRKREF"};

/// The seeding vertexer's vertices: a flat array of gtrk::SeedingVertex, sorted
/// by time, then z; empty without the seeding vertexer.
inline constexpr std::string_view kSeedingVertices{"SEEDVTX"};

/// Each of those vertices' contributors, a std::uint32_t per vertex.
inline constexpr std::string_view kSeedingVertexContributors{"SEEDVTXCONTR"};

// The primary vertexer's products (PrimaryVertexerSpec.h), one message each,
// every timeframe, empty when there are no tracks.

/// The primary vertices fitted from the tracks, a flat array of
/// gtrk::PrimaryVertex ordered by time box and z; times in ps from the
/// timeframe's start.
inline constexpr std::string_view kPrimaryVertices{"PV"};

/// The vertices' contributors: std::uint32_t indices of kTracks records,
/// vertex after vertex, each vertex's from its `firstContributor` on, in
/// track order. A track is some vertex's contributor or in no range.
inline constexpr std::string_view kPrimaryVertexContributors{"PVCONTR"};

/// The tracks that contribute to no vertex, each with every vertex its time
/// box holds (PrimaryVertexing.h's `associatePrimaryVertices`): a flat array
/// of gtrk::PrimaryVertexAssociation, vertex after vertex, each vertex's in
/// track order, then the tracks compatible with no vertex.
inline constexpr std::string_view kPrimaryVertexAssociations{"PVASSOC"};

/// Where each vertex's kPrimaryVertexAssociations begin: a std::uint32_t per
/// kPrimaryVertices record, one where the tracks compatible with none begin
/// and one after the last.
inline constexpr std::string_view kPrimaryVertexAssociationRanges{"PVASSOCREF"};

/// With MC, one o2::MCEventLabel per kPrimaryVertices record: the collision
/// most of its contributors belong to, the fraction they make its weight.
inline constexpr std::string_view kPrimaryVertexMCTruth{"PVMCTR"};

// The secondary vertexer's products (SecondaryVertexerSpec.h), one message
// each, its records flat (SecondaryVertex.h). Their descriptions are these,
// without the detector's prefix: GTRK/SVPAIR, GTRK/SVCASC, ...

/// The pairs kept: gtrk::SecondaryPair, the tracks' indices of kTracks, the
/// vertex's of kPrimaryVertices.
inline constexpr o2::header::DataDescription kSecondaryPairs{"SVPAIR"};
/// The cascades kept: gtrk::SecondaryCascade, the composite's index of
/// kSecondaryPairs, a tracked one's own rows a range of kSecondaryCascadeRows.
inline constexpr o2::header::DataDescription kSecondaryCascades{"SVCASC"};
/// The tracked cascades' own rows: a std::uint32_t per row, a row of the
/// timeframe's measurement message, cascade after cascade, each's outermost
/// first.
inline constexpr o2::header::DataDescription kSecondaryCascadeRows{"SVCASCROW"};
/// The three-body decays kept: gtrk::SecondaryThreeBody, its tracks' indices
/// of kTracks.
inline constexpr o2::header::DataDescription kSecondaryThreeBodies{"SV3BODY"};
/// With the full records: one gtrk::SecondaryPairRecord per kSecondaryPairs
/// record, one gtrk::SecondaryCascadeRecord per kSecondaryCascades record,
/// one gtrk::SecondaryThreeBodyRecord per kSecondaryThreeBodies record.
inline constexpr o2::header::DataDescription kSecondaryPairRecords{"SVPAIRFULL"};
inline constexpr o2::header::DataDescription kSecondaryCascadeRecords{"SVCASCFULL"};
inline constexpr o2::header::DataDescription kSecondaryThreeBodyRecords{"SV3BODYFULL"};
/// With the full records: per row of kSecondaryCascadeRows its gate chi2, a
/// float.
inline constexpr o2::header::DataDescription kSecondaryCascadeRowChi2{"SVCASCROWCHI2"};
/// With MC, the records' MC labels (SecondaryVertexProducts.h's
/// `secondaryVertexLabels`), o2::MCCompLabel: two per kSecondaryPairs record,
/// its positive's and its negative's track's, two per kSecondaryCascades
/// record, its own track's and its own rows' (unset untracked), three per
/// kSecondaryThreeBodies record, its tracks' in its order.
inline constexpr o2::header::DataDescription kSecondaryPairMCTruth{"SVPAIRMCTR"};
inline constexpr o2::header::DataDescription kSecondaryCascadeMCTruth{"SVCASCMCTR"};
inline constexpr o2::header::DataDescription kSecondaryThreeBodyMCTruth{"SV3BODYMCTR"};

/// The ITS's frame mask from the converter's selection (ITSROFSelection.h):
/// part 0 each layer's frame count, a std::uint32_t per layer; part 1 a
/// std::uint8_t per frame, layer by layer; every frame enabled without a
/// selection.
inline constexpr std::string_view kFrameMask{"FRMASK"};

/// The ITS's selected frames on its clock layer, after the vertex cut: a
/// std::uint8_t per frame, 1 for selected; empty for a detector without a
/// frame selection (FrameSelection.h), every frame selected.
inline constexpr std::string_view kSelectedROFs{"ROFSEL"};

/// Detector \a Det's name in lower case: "its", "mft", "trk".
template <DetectorLayout Det>
[[nodiscard]] std::string detectorName()
{
  auto det = detectorOrigin<Det>().template as<std::string>();
  for (auto& c : det) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return det;
}

/// Detector \a Det's input binding \a name, "<det>_<name>": two detectors'
/// tracking inputs in one device (the GPU reconstruction) do not collide.
template <DetectorLayout Det>
[[nodiscard]] std::string inputBinding(std::string_view name)
{
  return detectorName<Det>() + "_" + std::string{name};
}

/// The input binding of the measurement message's part \a part: a
/// gtrk::MeasurementColumn, or the grid's prefix offsets (`kColGridOffsets`).
template <DetectorLayout Det>
[[nodiscard]] std::string columnBinding(std::uint32_t part)
{
  return inputBinding<Det>("col" + std::to_string(part));
}

/// Detector \a Det's description of \a kind.
template <DetectorLayout Det>
[[nodiscard]] o2::header::DataDescription description(std::string_view kind)
{
  o2::header::DataDescription result;
  result.runtimeInit((detectorOrigin<Det>().template as<std::string>() + std::string{kind}).c_str());
  return result;
}

/// The measurement message's inputs: its columns, its grid offsets, what
/// they are relative to (MEASGEO) and the link material (LINKMAT); \a
/// withVertices, the native seeds too.
template <DetectorLayout Det>
[[nodiscard]] std::vector<o2::framework::InputSpec> measurementInputs(bool withVertices)
{
  using o2::framework::Lifetime;
  std::vector<o2::framework::InputSpec> inputs;
  inputs.reserve(kNMeasurementParts + 3U);
  for (std::uint32_t part = 0; part < kNMeasurementParts; ++part) {
    inputs.emplace_back(columnBinding<Det>(part), gDataOrigin, description<Det>(kMeasurements), part, Lifetime::Timeframe);
  }
  inputs.emplace_back(inputBinding<Det>("measurementGeometry"), gDataOrigin, description<Det>(kMeasurementGeometry), 0, Lifetime::Timeframe);
  inputs.emplace_back(inputBinding<Det>("linkMaterial"), gDataOrigin, description<Det>(kLinkMaterial), 0, Lifetime::Timeframe);
  if (withVertices) {
    inputs.emplace_back(inputBinding<Det>("externalSeedingVertices"), gDataOrigin, description<Det>(kExternalSeedingVertices), 0, Lifetime::Timeframe);
  }
  return inputs;
}

/// A read-only span of a timeframe's message.
template <class T>
using MessageSpan = gsl::span<const T>;

/// The timeframe's inputs of `measurementInputs`, valid while its message is.
template <DetectorLayout Det>
struct TimeframeInput {
  MeasurementGeometry<Det> shipped;  ///< the producer's beam line and grid
  const LinkMaterial<Det>* material; ///< the producer's, for that beam line
  memlayout::Wrapper<MeasurementT, MessageSpan, memlayout::Layout::soa> columns;
  std::span<const std::uint32_t> offsets; ///< the grid's prefix offsets
  std::span<const SeedingVertex> seeds;   ///< the native seeds; empty without them
};

/// The timeframe's inputs of `measurementInputs` from \a pc.
template <DetectorLayout Det>
[[nodiscard]] TimeframeInput<Det> readTimeframe(o2::framework::ProcessingContext& pc, bool withVertices)
{
  auto& inputs = pc.inputs();
  const auto offsets = inputs.get<gsl::span<std::uint32_t>>(columnBinding<Det>(kColGridOffsets).c_str());
  const auto seeds = withVertices ? inputs.get<gsl::span<SeedingVertex>>(inputBinding<Det>("externalSeedingVertices").c_str()) : gsl::span<const SeedingVertex>{};
  return {
    .shipped = inputs.get<MeasurementGeometry<Det>>(inputBinding<Det>("measurementGeometry").c_str()),
    .material = &inputs.get<LinkMaterial<Det>>(inputBinding<Det>("linkMaterial").c_str()),
    .columns = makeMeasurementColumns<MessageSpan>([&]<class T>(std::type_identity<T>, MeasurementColumn column) { return inputs.get<gsl::span<T>>(columnBinding<Det>(static_cast<std::uint32_t>(column)).c_str()); }),
    .offsets = {offsets.data(), offsets.size()},
    .seeds = {seeds.data(), seeds.size()},
  };
}

/// Detector \a Det's device \a role: gtrk-<det>-<role>.
template <DetectorLayout Det>
[[nodiscard]] std::string deviceName(std::string_view role)
{
  return "gtrk-" + detectorName<Det>() + "-" + std::string{role};
}

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOW_DATASPECS_H_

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

/// \file DeviceSecondaryVertexFitter.h
/// \brief The secondary vertexing's candidates fitted on a device
///        (SecondaryVertexFit.h's `fitSecondary`, one thread each),
///        vendor-neutral.
///
/// `configure` uploads the run's material; `setTimeframe` a timeframe's
/// channels, daughter-table entries, species, mixtures, groups' points and
/// points, kept until the next; `fit` uploads a batch of candidates and fits
/// them, each in a workspace of the size the caller gives, in launches of as
/// many as the arena's free memory holds, the outputs copied back after each.
/// It fails if one candidate alone exceeds the free memory.

#ifndef GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITTER_H_
#define GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITTER_H_

#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Vertexing/SecondaryVertexFit.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace o2::gtrk
{

/// The alignment of a candidate's workspace in a launch.
inline constexpr std::size_t kSecondaryFitSliceAlignment = 256U;

/// The bytes a workspace of \a workspace bytes takes in a launch, aligned.
[[nodiscard]] constexpr std::size_t secondaryFitSlice(std::size_t workspace)
{
  return ((workspace + kSecondaryFitSliceAlignment - 1U) / kSecondaryFitSliceAlignment) * kSecondaryFitSliceAlignment;
}

template <DetectorLayout Det, typename Material>
class DeviceSecondaryVertexFitter
{
 public:
  using Mixture = GSFMixture<BetheHeitlerLoss::kMixture>;

  /// The wall times of a fit's parts [s], each ended by the stream's
  /// synchronisation, and its launches.
  struct Timing {
    double uploadSeconds = 0.;
    double fitSeconds = 0.;
    double downloadSeconds = 0.;
    std::uint32_t launches = 0U;
    std::size_t peakBytes = 0U; ///< the arena's peak
  };

  DeviceSecondaryVertexFitter() = default;
  virtual ~DeviceSecondaryVertexFitter() = default;
  DeviceSecondaryVertexFitter(const DeviceSecondaryVertexFitter&) = delete;
  DeviceSecondaryVertexFitter& operator=(const DeviceSecondaryVertexFitter&) = delete;
  DeviceSecondaryVertexFitter(DeviceSecondaryVertexFitter&&) = delete;
  DeviceSecondaryVertexFitter& operator=(DeviceSecondaryVertexFitter&&) = delete;

  /// \a material uploaded for the timeframes that follow; false if the arena
  /// cannot hold it. Releases a timeframe's.
  [[nodiscard]] virtual bool configure(const Material& material) = 0;
  /// A timeframe's arrays (SecondaryVertexFit.h's `SecondaryFitView`, the
  /// field \a propagator) uploaded for the fits that follow, the previous
  /// timeframe's released; false if the arena cannot hold them.
  [[nodiscard]] virtual bool setTimeframe(std::span<const SecondaryFitChannel> channels, std::span<const SecondaryFitEntry> entries, std::span<const Species> species, std::span<const Mixture> mixtures,
                                          std::span<const std::int32_t> groupPoints, std::span<const MeasuredPoint> points, const Propagator& propagator) = 0;
  /// A candidate's share of a launch [bytes] with a workspace of
  /// \a workspace bytes: its input, its offset, its workspace aligned, its
  /// output.
  [[nodiscard]] static constexpr std::size_t launchBytes(std::size_t workspace)
  {
    return sizeof(SecondaryFitInput) + sizeof(std::uint64_t) + secondaryFitSlice(workspace) + sizeof(SecondaryFitOutput);
  }
  /// The arena's bytes a launch may take, after the timeframe's arrays: the
  /// candidates' `launchBytes` one launch holds.
  [[nodiscard]] virtual std::size_t launchRoom() const = 0;
  /// \a inputs, their channels' trees all of \a shape (one of
  /// `kSecondaryFitShapes`, std::invalid_argument for another), their own
  /// rows \a rows (host memory, uploaded with them), fitted under \a variant
  /// into \a outputs (one per input, host memory), each in a workspace of its
  /// \a workspaces bytes (`secondaryFitWorkspace`), as many launches as the
  /// arena's room asks; false if the arena cannot hold the inputs and rows or
  /// one candidate's share.
  [[nodiscard]] virtual bool fit(DecayFitVariant variant, DecayShape shape, std::span<const SecondaryFitInput> inputs, const SecondaryFitRows& rows, std::span<const std::uint64_t> workspaces, std::span<SecondaryFitOutput> outputs,
                                 Timing& timing) = 0;
};

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITTER_H_

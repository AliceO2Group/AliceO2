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

/// \file ElementFunctors.h
/// \brief The element functors the host's tracker and a device's share between
///        the stages: the tests that list tracks, and the keys of the
///        arbitration of choices.
///
/// An arbitration gives each thing chosen (a row, an earlier track) to one of
/// the choices of it: each choice a key (`choiceKey`) with the thing chosen in
/// the high half and its score's order in the low half, the keys sorted with
/// ties by the choice's place, the first of each high half the winner. The
/// host takes them in `host_algorithms::firstPerKey`, a device in a sort.

#ifndef GTRK_TRACKING_ELEMENTFUNCTORS_H_
#define GTRK_TRACKING_ELEMENTFUNCTORS_H_

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/RoadFit.h"

#include <cstdint>

namespace o2::gtrk
{

/// The arbitration's key of a choice of \a chosen with \a score: \a chosen in
/// the high half, the score's order (`orderedBits`) in the low half, the
/// largest score first with \a Descending.
template <bool Descending>
[[nodiscard]] GPUhdi() GPUAlwaysInline() std::uint64_t choiceKey(std::uint32_t chosen, Scalar score)
{
  const std::uint32_t order = orderedBits(score);
  return (std::uint64_t{chosen} << 32U) | std::uint64_t{Descending ? ~order : order};
}

/// Whether the choice at \a at of \a choices made one: its \a Chosen not
/// `kNoIndex`.
template <typename Choice, auto Chosen>
struct Chose {
  const Choice* choices = nullptr;
  [[nodiscard]] GPUhdi() bool operator()(std::uint32_t at) const { return choices[at].*Chosen != kNoIndex; }
};

/// Each listed choice's key (`choiceKey` of its \a Chosen and its \a Score)
/// into \a keys and its place among \a choices into \a positions.
template <typename Choice, auto Chosen, auto Score, bool Descending = false>
struct ChoiceKeys {
  const Choice* choices = nullptr;
  const std::uint32_t* listed = nullptr;
  std::uint64_t* keys = nullptr;
  std::uint32_t* positions = nullptr;
  GPUhdi() void operator()(std::uint32_t at) const
  {
    const auto position = listed[at];
    keys[at] = choiceKey<Descending>(choices[position].*Chosen, choices[position].*Score);
    positions[at] = position;
  }
};

/// Whether a track has rows and its fit stands.
struct HasRows {
  const PropagationStatus* status = nullptr;
  const std::uint8_t* count = nullptr;
  [[nodiscard]] GPUhdi() bool operator()(std::uint32_t track) const { return status[track] == PropagationStatus::kOk && count[track] != 0U; }
};

/// Whether a track's refit succeeded and the iteration keeps it after the
/// follow (`keptAfterFollow`).
template <DetectorLayout Det>
struct KeptAfterFollow {
  const IterationParameters<Det>* GPUrestrict() parameters = nullptr;
  const std::uint8_t* count = nullptr;
  const BoundTrackState* state = nullptr;
  const PropagationStatus* status = nullptr;
  [[nodiscard]] GPUhdi() bool operator()(std::uint32_t track) const { return status[track] == PropagationStatus::kOk && keptAfterFollow(*parameters, count[track], state[track]); }
};

/// `KeptAfterFollow` where the cluster judge has \a scores of the tracks
/// (ClusterJudge.h): the refit succeeded and the score is not below \a least.
struct KeptByScore {
  const PropagationStatus* status = nullptr;
  const float* scores = nullptr;
  float least = 0.F;
  [[nodiscard]] GPUhdi() bool operator()(std::uint32_t track) const { return status[track] == PropagationStatus::kOk && scores[track] >= least; }
};

/// Whether the follow changed a track: a row proposed either way.
template <typename Proposal>
struct FollowChanged {
  const Proposal* proposals = nullptr;
  [[nodiscard]] GPUhdi() bool operator()(std::uint32_t at) const { return proposals[at].outwardCount + proposals[at].inwardCount != 0U; }
};

} // namespace o2::gtrk

#endif // GTRK_TRACKING_ELEMENTFUNCTORS_H_

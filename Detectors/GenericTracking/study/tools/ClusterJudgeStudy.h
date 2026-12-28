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

/// \file ClusterJudgeStudy.h
/// \brief What the training of the cluster judge's models (ClusterJudge.h)
///        needs recorded: a track judged step by step past any cut
///        (`judgeSteps`), and the inactive layers' rows judged in the chain
///        (`JudgedRowRecorder`), each with the MC truth.

#ifndef GTRK_STUDY_TOOLS_CLUSTERJUDGESTUDY_H_
#define GTRK_STUDY_TOOLS_CLUSTERJUDGESTUDY_H_

#include "GenericTracking/Tracking/ClusterJudge.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Study/TrackComparison.h"
#include "GenericTracking/Study/TrackingInput.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace o2::gtrk::study
{

/// What the judge reads of a timeframe beside a track (`cluster_judge::Judging`),
/// made once for a study's own judging.
template <DetectorLayout Det>
class JudgingInputs
{
 public:
  JudgingInputs(const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator)
    : mFrame(&frame), mGeometry(&geometry), mPropagator(propagator), mCells(geometry), mWidths(frameBounds(frame).widthPS), mOffsets(static_cast<std::uint32_t>(Detector<Det>::nLayers) + 1U), mLower(frame.size()), mUpper(frame.size()), mAreas(follow::layerAreas(geometry))
  {
    follow::fillLayerOccupancy(frame, geometry, std::span{mOffsets}, std::span{mLower}, std::span{mUpper}, [](std::uint32_t count, const auto& body) {
      for (std::uint32_t layer = 0; layer < count; ++layer) {
        body(layer);
      }
    });
  }
  ~JudgingInputs() = default;
  JudgingInputs(const JudgingInputs&) = delete;
  JudgingInputs& operator=(const JudgingInputs&) = delete;
  JudgingInputs(JudgingInputs&&) = delete;
  JudgingInputs& operator=(JudgingInputs&&) = delete;

  /// For the tracks of \a parameters' iteration, \a used the mask their follow read.
  [[nodiscard]] cluster_judge::Judging<Det> judging(const IterationParameters<Det>& parameters, const std::uint8_t* used) const
  {
    return {
      .parameters = &parameters,
      .frame = mFrame,
      .geometry = mGeometry,
      .propagator = mPropagator,
      .used = used,
      .maxCandidateWidthPS = mWidths.data(),
      .cells = mCells.view(),
      .occupancy = {.offsets = mOffsets.data(), .lower = mLower.data(), .upper = mUpper.data(), .area = mAreas.data()},
    };
  }

 private:
  const TimeFrame<Det>* mFrame;
  const TrackingGeometry<Det>* mGeometry;
  Propagator mPropagator;
  SensorCells<Det> mCells;
  decltype(frameBounds(std::declval<const TimeFrame<Det>&>()).widthPS) mWidths;
  std::vector<std::uint32_t> mOffsets;
  std::vector<std::uint32_t> mLower;
  std::vector<std::uint32_t> mUpper;
  decltype(follow::layerAreas(std::declval<const TrackingGeometry<Det>&>())) mAreas;
};

/// The evidence of \a track's clusters into \a out, the shape test as its
/// iteration has it (`cluster_judge::readEvidence`).
template <DetectorLayout Det>
TrackFitResult readEvidence(const cluster_judge::Judging<Det>& in, const cluster_judge::JudgedRows<Det>& track, cluster_judge::ClusterEvidence* out)
{
  cluster_judge::ReadScratch<Det> scratch;
  const auto fit = in.parameters->shapeTest ? cluster_judge::readEvidence<Det, true>(in, track, scratch) : cluster_judge::readEvidence<Det, false>(in, track, scratch);
  std::copy_n(scratch.evidence, track.count, out);
  return fit;
}

/// `cluster_judge::ClusterEvidence` as it is written, with the truth.
struct RecordedCluster {
  cluster_judge::SideEvidence before;
  cluster_judge::SideEvidence after;
  float bothChi2 = -1.F;
  float bothSqrtDet = -1.F;
  std::uint8_t layer = 0U;
  std::uint8_t part = 0U;
  std::uint8_t right = 0U; ///< it carries the track's majority particle
  std::uint8_t sides = 0U;
};
static_assert(sizeof(RecordedCluster) == 68U);

[[nodiscard]] inline RecordedCluster recorded(const cluster_judge::ClusterEvidence& evidence, bool right)
{
  return {.before = evidence.before, .after = evidence.after, .bothChi2 = evidence.bothChi2, .bothSqrtDet = evidence.bothSqrtDet, .layer = evidence.layer, .part = evidence.part, .right = static_cast<std::uint8_t>(right), .sides = evidence.sides};
}

/// A track with some of its clusters dropped, as the model judged it.
template <DetectorLayout Det>
struct JudgedStep {
  static constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
  cluster_judge::JudgedRows<Det> track;
  bool passes = false; ///< the road's chi2 cut
  std::array<float, kMaxClusters> chance{};
};

/// Every step of each of \a walks, on the calling thread: judged by \a model, the
/// least likely cluster dropped, down to `kFewestClusters`, until none is below
/// the model's cut.
template <DetectorLayout Det>
[[nodiscard]] std::vector<std::vector<JudgedStep<Det>>> judgeSteps(const cluster_judge::Judging<Det>& in, const CutModel& model, std::span<cluster_judge::Walk<Det>> walks)
{
  std::vector<std::vector<JudgedStep<Det>>> steps(walks.size());
  std::vector<float> inputs;
  std::vector<float> chances;
  cluster_judge::judge<Det>(in, model, walks, inputs, chances, [&](std::uint32_t i, const cluster_judge::Walk<Det>& walk, const float* own) {
    auto& step = steps[i].emplace_back(JudgedStep<Det>{.track = walk.now, .passes = walk.passes});
    std::copy_n(own, walk.now.count, step.chance.begin());
  });
  return steps;
}

/// An inactive layer's row the chain judged after its matching, as it is written.
struct JudgedRowRecord {
  float chance = 0.F;
  std::uint8_t matched = 0U; ///< 1 matched after the last iteration, 0 put into the track within one
  std::uint8_t layer = 0U;
  std::uint8_t right = 0U; ///< it carries the majority particle of the track without it
  std::uint8_t good = 0U;  ///< the track without it is good
  std::uint32_t iteration = 0U;
  std::uint32_t count = 0U; ///< the track's rows with it
};
static_assert(sizeof(JudgedRowRecord) == 16U);

/// Writes each of those rows (`Tracker::setJudgedRowObserver`) into
/// \a path.bin, what the model read of it into \a path.f32.
template <DetectorLayout Det>
class JudgedRowRecorder
{
 public:
  JudgedRowRecorder(const std::string& path, const TrackingTruth& truth) : mTruth(&truth), mRows(path + ".bin", std::ios::binary), mInputs(path + ".f32", std::ios::binary)
  {
    if (!mRows || !mInputs) {
      throw std::runtime_error("cannot write " + path);
    }
  }

  void operator()(const cluster_judge::JudgedInactiveRow<Det>& judged)
  {
    constexpr std::uint32_t kInputs = kNClusterJudgeInputs<Det>;
    const auto& track = judged.track;
    const auto without = cluster_judge::withoutRow(track, judged.place);
    const std::span<const std::uint32_t> rows{without.rows.index, without.count};
    const auto majority = majorityParticle(mTruth->rows, rows);
    std::array<cluster_judge::ClusterEvidence, maxChainLayers<Det>> evidence{};
    const auto fit = readEvidence<Det>(*judged.judging, track, evidence.data());
    std::vector<float> inputs(std::size_t{track.count} * kInputs);
    cluster_judge::fillInputs<Det>(*judged.judging, track, fit, evidence.data(), inputs.data());
    const JudgedRowRecord record{
      .chance = judged.chance,
      .matched = static_cast<std::uint8_t>(judged.matched),
      .layer = evidence[judged.place].layer,
      .right = static_cast<std::uint8_t>(majority.particle != kNoTrackParticle && mTruth->rows[track.rows.index[judged.place]].carries(majority.particle)),
      .good = static_cast<std::uint8_t>(goodParticle(mTruth->rows, rows) != kNoTrackParticle),
      .iteration = judged.iteration,
      .count = track.count,
    };
    writeRaw(mRows, &record, 1U);
    writeRaw(mInputs, inputs.data() + (std::size_t{judged.place} * kInputs), kInputs);
  }

 private:
  const TrackingTruth* mTruth;
  std::ofstream mRows;
  std::ofstream mInputs;
};

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_TOOLS_CLUSTERJUDGESTUDY_H_

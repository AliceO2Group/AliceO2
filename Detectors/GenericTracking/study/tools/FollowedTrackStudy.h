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

/// \file FollowedTrackStudy.h
/// \brief Every track each iteration's follow left (--followed-tracks), before
///        the cut after it: the inputs a trained score reads
///        (`FollowedTrackInput`) as floats, one track after the other, into
///        <prefix>-inputs.f32; its iteration, whether the length and the pT
///        floors keep it, the model's score and its truth into
///        <prefix>-tracks.csv; every particle the rows carry into
///        <prefix>-particles.csv. With `versions` (--trim-versions) also every
///        version the follow's trim could leave of each track
///        (`follow::TrimVersion`): the inputs into <prefix>-versions.f32, the
///        rest as `VersionRecord`s into <prefix>-versions.bin, `track` the
///        track's line in <prefix>-tracks.csv; and for every version its
///        majority particle (<prefix>-versions.i64) and each of its clusters'
///        evidence, one after the other (`RecordedCluster`,
///        <prefix>-clusters.bin). With `judges` (--judge-models), for each of
///        the networks NAME: every track before the trim judged and shortened
///        by it step by step (`judgeSteps`), the steps as `StepRecord`s into
///        <prefix>-NAME-steps.bin, their inputs of the score into
///        <prefix>-NAME-steps.f32 and their clusters' evidence into
///        <prefix>-NAME-steps-clusters.bin.

#ifndef GTRK_STUDY_FOLLOWEDTRACKSTUDY_H_
#define GTRK_STUDY_FOLLOWEDTRACKSTUDY_H_

#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/FollowedTrackInputs.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/RoadFit.h"
#include "GenericTracking/Study/StudyHelpers.h"

#include "ClusterJudgeStudy.h"
#include "TrackSelectionStudy.h"

#include <array>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace o2::gtrk::study
{

/// One version as it is written.
struct VersionRecord {
  std::int64_t good = -1; ///< the particle all its rows carry
  std::uint64_t layers = 0U;
  std::uint32_t track = 0U;
  std::uint32_t iteration = 0U;
  std::uint32_t outward = 0U;
  std::uint32_t inward = 0U;
  std::uint32_t count = 0U;
  std::uint32_t passes = 0U;
  std::uint32_t limits = 0U; ///< whether the iteration's length and pT floor keep it
  float pt = 0.F;
};
static_assert(sizeof(VersionRecord) == 48U);

/// One step of a judged track as it is written.
struct StepRecord {
  std::int64_t good = -1; ///< the particle all its rows carry
  std::int64_t majority = -1;
  std::uint64_t layers = 0U;
  std::uint32_t track = 0U;
  std::uint32_t step = 0U; ///< the clusters dropped so far
  std::uint32_t outward = 0U;
  std::uint32_t inward = 0U;
  std::uint32_t count = 0U;
  std::uint32_t passes = 0U; ///< the road's chi2 cut
  std::uint32_t least = 0U;  ///< the place of the least likely cluster, which the next step drops
  float leastChance = 0.F;
  float logChances = 0.F; ///< the sum of the logarithms of its clusters' chances
  float pt = 0.F;
};
static_assert(sizeof(StepRecord) == 64U);

/// A network that judges clusters and its name in the files.
struct Judge {
  std::string name;
  std::shared_ptr<const TrackSelectionModel> model;
};

template <DetectorLayout Det>
class FollowedTrackStudy
{
 public:
  FollowedTrackStudy(std::string prefix, const TrackingTruth& truth, ComparisonSettings settings, bool versions, std::vector<Judge> judges) : mPrefix(std::move(prefix)), mTruth(&truth), mSettings(std::move(settings)), mVersions(versions), mJudges(std::move(judges)), mSteps(mJudges.size())
  {
  }

  template <typename Observation>
  void observe(const Observation& iteration, const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, o2::gtrk::detail::TaskArena& arena)
  {
    if (!mTracks.is_open() || iteration.iteration < mNext) {
      mTracks.close();
      mTracks = openOutput(mPrefix + "-tracks.csv");
      mTracks << "iteration,ok,count,added,kept,score,pt,layers,good,majority,carried\n";
      mInputs.close();
      mInputs.open(mPrefix + "-inputs.f32", std::ios::binary);
      if (!mInputs) {
        throw std::runtime_error("cannot write " + mPrefix + "-inputs.f32");
      }
      writeRowParticles(mPrefix, *mTruth, mSettings);
      mTrack = 0U;
      if (mVersions) {
        mVersionRecords.close();
        mVersionRecords.open(mPrefix + "-versions.bin", std::ios::binary);
        mVersionInputs.close();
        mVersionInputs.open(mPrefix + "-versions.f32", std::ios::binary);
        mMajorities.close();
        mMajorities.open(mPrefix + "-versions.i64", std::ios::binary);
        mClusters.close();
        mClusters.open(mPrefix + "-clusters.bin", std::ios::binary);
        if (!mVersionRecords || !mVersionInputs || !mMajorities || !mClusters) {
          throw std::runtime_error("cannot write " + mPrefix + "-versions and -clusters");
        }
      }
      for (std::size_t judge = 0; judge < mJudges.size(); ++judge) {
        const std::string name = mPrefix + "-" + mJudges[judge].name + "-steps";
        const std::array<std::string, 3> files{name + ".bin", name + ".f32", name + "-clusters.bin"};
        for (std::size_t file = 0; file < files.size(); ++file) {
          mSteps[judge][file].close();
          mSteps[judge][file].open(files[file], std::ios::binary);
          if (!mSteps[judge][file]) {
            throw std::runtime_error("cannot write " + files[file]);
          }
        }
      }
    }
    mNext = iteration.iteration + 1U;
    writeRaw(mInputs, iteration.followedInputs.data(), iteration.followedInputs.size());
    std::string text;
    for (std::size_t at = 0; at < iteration.followEndCount.size(); ++at) {
      const std::uint32_t count = iteration.followEndCount[at];
      const std::span<const std::uint32_t> rows{iteration.followEndClusters[at].index, count};
      const auto& state = iteration.followEndState[at];
      const bool ok = iteration.followEndStatus[at] == PropagationStatus::kOk;
      const auto good = goodParticle(mTruth->rows, rows);
      const auto majority = majorityParticle(mTruth->rows, rows);
      text += std::format("{},{:d},{},{},{:d},{:.5f},{:.6g},{},{},{},{}\n", iteration.iteration, ok, count, static_cast<std::int32_t>(count) - static_cast<std::int32_t>(iteration.followStartCount[at]), ok && keptAfterFollow(parameters, count, state),
                          iteration.followedScores.empty() ? -1.F : iteration.followedScores[at], std::abs(std::sin(state.theta()) / state.qOverP()), layerMaskOf(mTruth->rows, rows),
                          good == kNoTrackParticle ? std::string{"-1"} : std::to_string(good), majority.particle == kNoTrackParticle ? std::string{"-1"} : std::to_string(majority.particle), majority.carried);
    }
    mTracks << text << std::flush;
    mInputs << std::flush;
    if (mVersions) {
      writeVersions(iteration, parameters);
      writeClusters(iteration, parameters, frame, geometry, propagator, arena);
    }
    for (std::size_t judge = 0; judge < mJudges.size(); ++judge) {
      writeSteps(judge, iteration, parameters, frame, geometry, propagator, arena);
    }
    mTrack += static_cast<std::uint32_t>(iteration.followEndCount.size());
  }

 private:
  template <typename Observation>
  void writeVersions(const Observation& iteration, const IterationParameters<Det>& parameters)
  {
    for (std::size_t at = 0; at < iteration.trimVersions.size(); ++at) {
      for (const auto& version : iteration.trimVersions[at]) {
        const std::span<const std::uint32_t> rows{version.rows.index, version.count};
        const auto good = goodParticle(mTruth->rows, rows);
        const Scalar floor = parameters.minPtByClusters[version.count];
        const VersionRecord record{
          .good = good == kNoTrackParticle ? std::int64_t{-1} : static_cast<std::int64_t>(good),
          .layers = layerMaskOf(mTruth->rows, rows),
          .track = mTrack + static_cast<std::uint32_t>(at),
          .iteration = iteration.iteration,
          .outward = version.outward,
          .inward = version.inward,
          .count = version.count,
          .passes = version.passes,
          .limits = version.count >= parameters.minClustersAfterFollow && (!(floor > 0.F) || version.pt >= floor) ? 1U : 0U,
          .pt = version.pt,
        };
        writeRaw(mVersionRecords, &record, 1U);
        writeRaw(mVersionInputs, version.inputs.data(), version.inputs.size());
      }
    }
    mVersionRecords << std::flush;
    mVersionInputs << std::flush;
  }

  [[nodiscard]] const JudgingInputs<Det>& judgingInputs(const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator)
  {
    if (!mJudgingInputs) {
      mJudgingInputs = std::make_unique<JudgingInputs<Det>>(frame, geometry, propagator);
    }
    return *mJudgingInputs;
  }

  /// Every track before the trim, shortened step by step by the network
  /// \a judge, with the truth of each step.
  template <typename Observation>
  void writeSteps(std::size_t judge, const Observation& iteration, const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, o2::gtrk::detail::TaskArena& arena)
  {
    // No rule looked at drops a cluster more likely than this: a track whose
    // least likely one is above it ends its walk.
    constexpr float kMost = 0.98F;
    const auto in = judgingInputs(frame, geometry, propagator).judging(parameters, iteration.followUsed.data());
    const CutModel model{.model = mJudges[judge].model, .cut = kMost};
    const auto& measurements = frame.measurements();
    const auto tracks = static_cast<std::uint32_t>(iteration.trimVersions.size());
    std::vector<std::vector<JudgedStep<Det>>> steps(tracks);
    o2::gtrk::detail::parallelFor(arena, 0U, (tracks + cluster_judge::kBatch - 1U) / cluster_judge::kBatch, 1U, [&](std::uint32_t begin, std::uint32_t end) {
      for (std::uint32_t batch = begin; batch < end; ++batch) {
        const std::uint32_t first = batch * cluster_judge::kBatch;
        const std::uint32_t last = std::min(first + cluster_judge::kBatch, tracks);
        std::vector<cluster_judge::Walk<Det>> walks;
        std::vector<std::uint32_t> of;
        for (std::uint32_t at = first; at < last; ++at) {
          if (iteration.trimVersions[at].empty()) {
            continue;
          }
          const auto& whole = iteration.trimVersions[at].front();
          walks.push_back(cluster_judge::walkOf(cluster_judge::JudgedRows<Det>{.rows = whole.rows, .count = whole.count, .inward = whole.inward, .outward = whole.outward}));
          of.push_back(at);
        }
        auto own = judgeSteps<Det>(in, model, std::span{walks});
        for (std::size_t i = 0; i < of.size(); ++i) {
          steps[of[i]] = std::move(own[i]);
        }
      }
    });
    auto& [records, inputs, clusters] = mSteps[judge];
    std::array<cluster_judge::ClusterEvidence, maxChainLayers<Det>> evidence{};
    std::array<float, kNFollowedTrackInputs<Det>> trackInputs{};
    for (std::uint32_t at = 0; at < tracks; ++at) {
      for (std::uint32_t k = 0; k < steps[at].size(); ++k) {
        const auto& step = steps[at][k];
        const auto& track = step.track;
        const std::span<const std::uint32_t> rows{track.rows.index, track.count};
        const auto good = goodParticle(mTruth->rows, rows);
        const auto majority = majorityParticle(mTruth->rows, rows);
        const bool hasParticle = majority.particle != kNoTrackParticle;
        const auto fit = readEvidence<Det>(in, track, evidence.data());
        followed_track::versionInputs<Det>(fit, track.rows, track.count, track.outward, track.inward, trackTimeBox(measurements, track.rows.index, track.count), frame, geometry, propagator, trackInputs.data());
        const auto least = static_cast<std::uint32_t>(std::ranges::min_element(step.chance.begin(), step.chance.begin() + track.count) - step.chance.begin());
        StepRecord record{
          .good = good == kNoTrackParticle ? std::int64_t{-1} : static_cast<std::int64_t>(good),
          .majority = hasParticle ? static_cast<std::int64_t>(majority.particle) : std::int64_t{-1},
          .layers = layerMaskOf(mTruth->rows, rows),
          .track = mTrack + at,
          .step = k,
          .outward = track.outward,
          .inward = track.inward,
          .count = track.count,
          .passes = step.passes ? 1U : 0U,
          .least = least,
          .leastChance = step.chance[least],
          .pt = o2::gpu::CAMath::Abs(sinOf(fit.state.theta()) / fit.state.qOverP()),
        };
        for (std::uint32_t i = 0; i < track.count; ++i) {
          record.logChances += std::log(std::max(step.chance[i], std::numeric_limits<float>::min()));
          const auto cluster = recorded(evidence[i], hasParticle && mTruth->rows[rows[i]].carries(majority.particle));
          writeRaw(clusters, &cluster, 1U);
        }
        writeRaw(records, &record, 1U);
        writeRaw(inputs, trackInputs.data(), trackInputs.size());
      }
    }
    records << std::flush;
    inputs << std::flush;
    clusters << std::flush;
  }

  /// Every cluster of every version against the rest of its version.
  template <typename Observation>
  void writeClusters(const Observation& iteration, const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, const Propagator& propagator, o2::gtrk::detail::TaskArena& arena)
  {
    const auto in = judgingInputs(frame, geometry, propagator).judging(parameters, iteration.followUsed.data());
    std::vector<const follow::TrimVersion<Det>*> versions;
    std::vector<std::size_t> first;
    std::size_t clusters = 0U;
    for (const auto& own : iteration.trimVersions) {
      for (const auto& version : own) {
        versions.push_back(&version);
        first.push_back(clusters);
        clusters += version.count;
      }
    }
    std::vector<std::int64_t> majorities(versions.size());
    std::vector<RecordedCluster> evidence(clusters);
    o2::gtrk::detail::parallelFor(arena, 0U, static_cast<std::uint32_t>(versions.size()), 64U, [&](std::uint32_t begin, std::uint32_t end) {
      std::array<cluster_judge::ClusterEvidence, maxChainLayers<Det>> found{};
      for (std::uint32_t at = begin; at < end; ++at) {
        const auto& version = *versions[at];
        const std::span<const std::uint32_t> rows{version.rows.index, version.count};
        const auto majority = majorityParticle(mTruth->rows, rows);
        const bool hasParticle = majority.particle != kNoTrackParticle;
        majorities[at] = hasParticle ? static_cast<std::int64_t>(majority.particle) : std::int64_t{-1};
        static_cast<void>(readEvidence<Det>(in, cluster_judge::JudgedRows<Det>{.rows = version.rows, .count = version.count, .inward = version.inward, .outward = version.outward}, found.data()));
        for (std::uint32_t i = 0; i < version.count; ++i) {
          evidence[first[at] + i] = recorded(found[i], hasParticle && mTruth->rows[rows[i]].carries(majority.particle));
        }
      }
    });
    writeRaw(mMajorities, majorities.data(), majorities.size());
    writeRaw(mClusters, evidence.data(), evidence.size());
    mMajorities << std::flush;
    mClusters << std::flush;
  }

  std::string mPrefix;
  const TrackingTruth* mTruth = nullptr;
  ComparisonSettings mSettings;
  std::ofstream mTracks;
  std::ofstream mInputs;
  std::uint32_t mNext = 0U;
  bool mVersions = false;
  std::uint32_t mTrack = 0U; ///< the tracks written before this iteration's
  std::ofstream mVersionRecords;
  std::ofstream mVersionInputs;
  std::unique_ptr<JudgingInputs<Det>> mJudgingInputs;
  std::ofstream mMajorities;
  std::ofstream mClusters;
  std::vector<Judge> mJudges;
  std::vector<std::array<std::ofstream, 3>> mSteps; ///< each judge's records, inputs and clusters
};

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_FOLLOWEDTRACKSTUDY_H_

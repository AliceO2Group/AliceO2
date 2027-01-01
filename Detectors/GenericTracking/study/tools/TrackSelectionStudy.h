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

/// \file TrackSelectionStudy.h
/// \brief Every record each iteration's selection had
///        (--track-selection-candidates), for a replay of the selection with
///        another order: in the quality order, the record's rows with
///        their layers and their states in the used mask as the selection
///        found it, its quality key's terms, its outward state, its
///        rows' cluster spans and crossings as the selection's model reads
///        them, whether the selection accepted it and its truth; and every
///        particle the rows carry.
///
/// The mask is the one the iteration's slices read (`observeSlice`): nothing
/// writes it between the slices and the selection.

#ifndef GTRK_STUDY_TRACKSELECTIONSTUDY_H_
#define GTRK_STUDY_TRACKSELECTIONSTUDY_H_

#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/Measurement.h"
#include "GenericTracking/Tracking/TimeFrame.h"
#include "GenericTracking/Tracking/TrackSelectionInputs.h"
#include "GenericTracking/Study/StudyHelpers.h"
#include "GenericTracking/Study/TrackComparison.h"
#include "GenericTracking/Study/TrackingInput.h"

#include <cstdint>
#include <format>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace o2::gtrk::study
{

/// A candidate's columns without the truth, which the dump writes first.
inline constexpr std::string_view kCandidateColumns = "iteration,shared,rank,accepted,count,kinks,chi2,qOverP,theta,phi,varQOverP,rows,layers,states";

/// \a record of \a records as `kCandidateColumns`' line, without its newline,
/// appended to \a text: its kinks with the allowance taken, as the selection
/// counts them, its rows, their layers and their states in \a mask.
template <DetectorLayout Det, typename Records>
void appendCandidate(std::string& text, std::uint32_t iteration, std::uint32_t shared, std::uint32_t rank, bool accepted, const Records& records, std::uint32_t record, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry, std::span<const std::uint8_t> mask)
{
  const auto& measurements = frame.measurements();
  const std::uint32_t count = records.count[record];
  const auto* rows = records.clusters[record].index;
  const auto& state = records.outwardState[record];
  text += std::format("{},{},{},{:d},{},{},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},", iteration, shared, rank, accepted, count, records.kinks[record] + records.allowance[record], static_cast<double>(records.chi2[record]),
                      static_cast<double>(state.qOverP()), static_cast<double>(state.theta()), static_cast<double>(state.phi()), static_cast<double>(state.variance(kQOverP)));
  for (std::uint32_t i = 0; i < count; ++i) {
    text += std::format("{}{}", i == 0U ? "" : " ", rows[i]);
  }
  text += ',';
  for (std::uint32_t i = 0; i < count; ++i) {
    text += std::format("{}{}", i == 0U ? "" : " ", static_cast<std::int32_t>(geometry.surface(measurements.surface[rows[i]]).layer));
  }
  text += ',';
  for (std::uint32_t i = 0; i < count; ++i) {
    text += std::format("{}{}", i == 0U ? "" : " ", static_cast<std::int32_t>(mask[rows[i]]));
  }
}

/// Every particle the rows of \a truth carry into `<prefix>-particles.csv`.
inline void writeRowParticles(const std::string& prefix, const TrackingTruth& truth, const ComparisonSettings& settings)
{
  auto particles = openOutput(prefix + "-particles.csv");
  particles << "particle,pt,eta,pdg,motherPdg,origin,layers,chain,findable\n";
  for (const auto& [id, own] : particleLayers(truth.rows, settings)) {
    const auto found = truth.particles.find(id);
    if (found == truth.particles.end()) {
      continue;
    }
    const auto& particle = found->second;
    particles << std::format("{},{:.6g},{:.6g},{},{},{},{},{},{:d}\n", id, particle.pt, particle.eta, particle.pdg, particle.motherPdg, static_cast<std::int32_t>(particle.origin), own.layers, own.chain, isFindable(particle.pt, own, settings));
  }
}

template <DetectorLayout Det>
class TrackSelectionStudy
{
 public:
  /// Writes `<prefix>-records.csv` and `<prefix>-particles.csv`; each run of
  /// the bench writes them anew, the last run's stay.
  TrackSelectionStudy(std::string prefix, const TrackingTruth& truth, ComparisonSettings settings) : mPrefix(std::move(prefix)), mTruth(&truth), mSettings(std::move(settings)) {}

  /// An iteration's slice, \a used the mask it read: the selection's.
  void observeSlice(std::uint32_t iteration, std::span<const std::uint8_t> used)
  {
    if (mMaskIteration != iteration) {
      mMask.assign(used.begin(), used.end());
      mMaskIteration = iteration;
    }
  }

  template <typename Observation>
  void observe(const Observation& iteration, const IterationParameters<Det>& parameters, const TimeFrame<Det>& frame, const TrackingGeometry<Det>& geometry)
  {
    if (!mRecords.is_open() || iteration.iteration < mNext) {
      begin();
    }
    mNext = iteration.iteration + 1U;
    if (mMaskIteration != iteration.iteration) {
      throw std::runtime_error(std::format("--track-selection-candidates: iteration {} without a slice", iteration.iteration));
    }
    const auto& selection = *iteration.selection;
    const auto records = selection.records();
    std::vector<std::uint8_t> accepted(selection.recordCount(), 0U);
    for (const auto record : selection.selected()) {
      accepted[record] = 1U;
    }
    const auto ranked = selection.qualityOrder();
    const auto& measurements = frame.measurements();
    std::string text;
    std::vector<std::uint32_t> rows;
    for (std::uint32_t rank = 0; rank < ranked.size(); ++rank) {
      const auto record = ranked[rank];
      const std::uint32_t count = records.count[record];
      rows.assign(records.clusters[record].index, records.clusters[record].index + count);
      appendCandidate(text, iteration.iteration, parameters.sharedInnermost, rank, accepted[record] != 0U, records, record, frame, geometry, std::span<const std::uint8_t>{mMask});
      const auto appendRows = [&](const auto& valueOf) {
        text += ',';
        for (std::uint32_t i = 0; i < count; ++i) {
          text += std::format("{}{}", i == 0U ? "" : " ", valueOf(i));
        }
      };
      appendRows([&](std::uint32_t i) { return measurementRowSpan(measurements.spans[rows[i]]); });
      appendRows([&](std::uint32_t i) { return measurementColumnSpan(measurements.spans[rows[i]]); });
      appendRows([&](std::uint32_t i) { return o2::gtrk::track_selection::crossingAt<Det>(rows.data(), count, i, measurements, geometry).loc0; });
      appendRows([&](std::uint32_t i) { return o2::gtrk::track_selection::crossingAt<Det>(rows.data(), count, i, measurements, geometry).loc1; });
      const auto good = goodParticle(mTruth->rows, std::span<const std::uint32_t>{rows});
      const auto majority = majorityParticle(mTruth->rows, std::span<const std::uint32_t>{rows});
      text += std::format(",{},{},{}\n", good == kNoTrackParticle ? std::string{"-1"} : std::to_string(good), majority.particle == kNoTrackParticle ? std::string{"-1"} : std::to_string(majority.particle), majority.carried);
    }
    mRecords << text;
  }

 private:
  void begin()
  {
    mRecords.close();
    mRecords = openOutput(mPrefix + "-records.csv");
    mRecords << kCandidateColumns << ",rowSpans,columnSpans,alongLoc0,alongLoc1,good,majority,carried\n";
    writeRowParticles(mPrefix, *mTruth, mSettings);
  }

  std::string mPrefix;
  const TrackingTruth* mTruth = nullptr;
  ComparisonSettings mSettings;
  std::ofstream mRecords;
  std::uint32_t mNext = 0U;
  std::vector<std::uint8_t> mMask;
  std::uint32_t mMaskIteration = ~0U;
};

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_TRACKSELECTIONSTUDY_H_

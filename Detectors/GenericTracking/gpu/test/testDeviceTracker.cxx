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

/// \file testDeviceTracker.cxx
/// \brief A timeframe on a device against the host tracker's, pass by pass
///        and iteration by iteration.
///
/// Built once per backend. The host tracker and the device run one plan in
/// lockstep: the host's slice observer runs the same slice on the device,
/// its iteration observer the device's iteration end, each with its own used
/// mask; every pass's output, every iteration's selection, proposals, tracks
/// and mask, and the timeframe's tracks are compared: byte for byte in the
/// deterministic build, up to the last bits of the float columns with fast
/// math. The device also runs a timeframe
/// alone, and its lifecycle and failures are checked. Needs the device.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK device tracker
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/ClusterJudge.h"
#include "GenericTracking/Tracking/Definitions.h"
#include "GenericTracking/Tracking/FollowedTrackInputs.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceTrackSelectionModel.h"
#include "GenericTracking/Tracking/GPU/DeviceTracker.h"
#include "GenericTracking/Tracking/Material.h"
#include "GenericTracking/Tracking/SeedingVertexPass.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"
#include "GenericTracking/Tracking/Tracker.h"
#include "GenericTracking/Study/HostScoredTrackSelection.h"
#include "GenericTracking/Study/StageComparison.h"

#include "DeviceTestFixture.h"
#include "DeviceTestKernels.h"
#include "FixedPointReferences.h"
#include "ToyBarrel8Fixture.h"
#include "UniformMaterial.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace o2::gtrk
{
namespace
{

using namespace device_test;

using namespace toybarrel8;
using Host = Tracker<Det>;

/// Twelve tracks on the sensors over 1.1 us, the even ones stiff (2 to 3
/// GeV), the odd ones soft (0.4 to 0.7 GeV): the first iteration takes the
/// stiff ones, and the second, down to 0.3 GeV, works around their rows.
constexpr std::uint32_t kTracks = 12U;
constexpr double kDurationNS = 1100.;

/// The layers from which the soft tracks get twins (`hits`).
constexpr LayerID kFirstTwinLayer = 5;

/// The first layer of the beam constraint's roads (`Options::beamConstraint`).
constexpr LayerID kFirstOuterLayer = 2;

/// Far above every track's pT: an iteration down to it finds none.
constexpr double kNoTrackPtGeV = 100.;

/// With \a twins, so many more hits beside each soft track's on the layers
/// from `kFirstTwinLayer` out but the outermost, the first 5 um away and each
/// 1 um further, on the same sensor and at the same time: rows for the follow
/// to choose between (its lookahead), where an iteration whose links stop below
/// those layers leaves them to it. The outermost row stays single: the follow's
/// trim drops an ambiguous last row
/// (`follow::TrimAmbiguous`), then the next one inward while that is ambiguous
/// too, so twins out to the last layer would leave no row added.
/// With \a pieces, for every track another one half way to the next in phi,
/// at its time, with hits on three layers in a row alone, from every layer in
/// turn: tracklets on no path of more clusters, inward, outward or both.
std::vector<Hit> hits(std::uint32_t twins = 0U, bool pieces = false)
{
  std::vector<Hit> result;
  for (std::uint32_t track = 0; track < kTracks; ++track) {
    const auto k = static_cast<double>(track);
    const bool stiff = track % 2U == 0U;
    const double pt = stiff ? 2. + (0.2 * static_cast<double>(track % 5U)) : 0.4 + (0.06 * static_cast<double>(track % 5U));
    const auto one = sensorHelixHits(std::fmod(0.3 + (0.9 * k), kTwoPi<double>), 0.03 * std::cos(1.3 * k), pt, 37. + (83. * k));
    // The twins first: a search's lanes take its rows in turn, and the track's
    // own is then not the first lane's.
    for (const auto& hit : one) {
      if (stiff || hit.point.layer < kFirstTwinLayer || hit.point.layer + 1 == Detector<Det>::nLayers) {
        continue;
      }
      for (std::uint32_t i = 0; i < twins; ++i) {
        const double away = 5.e-4 + (1.e-4 * i);
        Hit twin = hit;
        twin.point = moved(hit.point, away, away);
        const Scalar global[3]{twin.point.x, twin.point.y, twin.point.z};
        Scalar local[3]{};
        surfaceToLocal(trackingGeometry().surface(hit.surface), global, local);
        twin.loc0 = local[0];
        twin.loc1 = local[1];
        result.push_back(twin);
      }
    }
    result.insert(result.end(), one.begin(), one.end());
    if (pieces) {
      const auto first = static_cast<LayerID>(track % (Detector<Det>::nLayers - 2U));
      for (const auto& hit : sensorHelixHits(std::fmod(0.75 + (0.9 * k), kTwoPi<double>), 0.03 * std::cos(1.3 * k), pt, 37. + (83. * k))) {
        if (hit.point.layer >= first && hit.point.layer < first + 3) {
          result.push_back(hit);
        }
      }
    }
  }
  return result;
}

std::vector<IterationSettings> iterations(VertexSource source)
{
  auto first = iterationSettings();
  auto second = iterationSettings();
  second.windows.minPtGeV = 0.3;
  first.vertexSource = source;
  second.vertexSource = source;
  return {first, second};
}

/// One vertex per track, at its start time on the beam axis: a point box.
std::vector<SeedingVertex> trackVertices()
{
  std::vector<SeedingVertex> vertices;
  vertices.reserve(kTracks);
  for (std::uint32_t track = 0; track < kTracks; ++track) {
    const std::uint32_t timePS = 37'000U + (83'000U * track);
    vertices.push_back({.timePS = timePS, .widthPS = 0U, .z = 0.F, .varZ = 4.e-4F, .varTransverse = 1.e-6F});
  }
  return vertices;
}

/// The device's output is the host's whatever its schedule, in the
/// deterministic build byte for byte. With fast math, the same
/// records, whose float columns may differ in their last bits.
template <template <template <class> class> class S>
bool matchesHost(const StageOutput<S>& host, const StageOutput<S>& device)
{
  const auto comparison = study::compareStageOutputs(host, device);
#ifdef GPUCA_DETERMINISTIC_MODE
  return comparison.identical();
#else
  constexpr double kTolerance = 1.e-4;
  return comparison.sameElements && comparison.elementsWithOtherCount == 0U && comparison.elementsReordered == 0U && std::ranges::all_of(comparison.maxAbsDifference, [&](double difference) { return difference <= kTolerance; });
#endif
}

struct Totals {
  std::uint32_t iterations = 0U;
  std::uint32_t slices = 0U;
  std::uint32_t made = 0U; ///< tracklets before those on no path were dropped
  std::uint32_t tracklets = 0U;
  std::uint32_t triplets = 0U;
  std::uint32_t neighbours = 0U;
  std::uint32_t chained = 0U;
  std::uint32_t roads = 0U;
  std::uint32_t records = 0U;
  std::uint32_t gathered = 0U;
  std::uint32_t tracks = 0U;
  std::uint32_t rounds = 0U;
  std::uint32_t extended = 0U;     ///< tracks the follow added clusters to, on the device
  std::uint32_t maskedSlices = 0U; ///< slices that read a used mask with exclusive rows
  std::uint32_t recordless = 0U;   ///< iterations without a record
  bool missed = false;
};

/// A configuration of both trackers.
struct Options {
  VertexSource source = VertexSource::kBeamLine;
  std::int32_t width = 13;
  std::uint32_t sharedInnermost = 0U;
  bool extension = true;
  /// The second iteration's beam constraint, its links from
  /// `kFirstOuterLayer` on: its follow takes the rows below inward from the
  /// beam line's update.
  bool beamConstraint = false;
  /// The second iteration's kink allowance, whose follow runs in lane groups
  /// on the device, its links below
  /// `kFirstTwinLayer` and the soft tracks' twins there for the follow
  /// (`hits`), \a twins of each.
  double kinkSigma = 1.;
  std::uint32_t twins = 1U;
  /// More than the fixture's, whose tracklets on no path of so many layers go;
  /// 0 the fixture's.
  std::int32_t minClusters = 0;
  /// Between the two iterations one that finds no record (`kNoTrackPtGeV`),
  /// at whose end the first's tracks are followed again (`followEarlier`).
  bool emptyIteration = false;
  /// The selections by a score of the records' inputs (`InputsModel`).
  bool scored = false;
  /// The follow's tracks by the cluster judge (`InputModel`), in place of its trim.
  bool judged = false;
};

/// A score that depends on every input and refuses nothing, and the inputs it
/// was given.
class InputsModel final : public TrackSelectionModel
{
 public:
  void score(std::vector<float>& inputs, std::span<float> scores) const final
  {
    const std::size_t width = inputs.size() / scores.size();
    for (std::size_t record = 0; record < scores.size(); ++record) {
      float sum = 0.F;
      for (std::size_t input = 0; input < width; ++input) {
        sum += inputs[(record * width) + input] * static_cast<float>(input + 1U);
      }
      scores[record] = 0.5F + (0.5F / (1.F + std::abs(sum)));
    }
    seen.insert(seen.end(), inputs.begin(), inputs.end());
  }
  mutable std::vector<float> seen;
};

/// A chance that falls with the size of one of the inputs, how many were below
/// \a cut, and the inputs it was given, by record.
class InputModel final : public TrackSelectionModel
{
 public:
  InputModel(std::uint32_t input, float cut) : mInput(input), mCut(cut) {}
  void score(std::vector<float>& inputs, std::span<float> scores) const final
  {
    const std::size_t width = inputs.size() / scores.size();
    const std::scoped_lock lock{mMutex};
    for (std::size_t record = 0; record < scores.size(); ++record) {
      const auto* const own = inputs.data() + (record * width);
      scores[record] = 1.F / (1.F + std::abs(own[mInput]));
      refused += scores[record] < mCut ? 1U : 0U;
      seen.emplace_back(own, own + width);
    }
  }
  mutable std::uint32_t refused = 0U;
  mutable std::vector<std::vector<float>> seen;

 private:
  std::uint32_t mInput = 0U;
  float mCut = 0.F;
  mutable std::mutex mMutex;
};

/// A judge that takes the cluster of one layer off every track and refuses the
/// stiff ones (`hits`): the same for the host and the device.
struct TestJudge {
  static constexpr float kClusterCut = 0.6F; ///< between a cluster on the layer, 1/2, and one elsewhere, 1
  static constexpr float kTrackCut = 0.5F;   ///< at 1 GeV, between the soft tracks and the stiff
  static constexpr std::uint32_t kLayer = kNFollowedTrackInputs<Det> + cluster_judge::kNClusterValues + 4U;
  std::shared_ptr<const InputModel> clusters = std::make_shared<const InputModel>(kLayer, kClusterCut);
  std::shared_ptr<const InputModel> tracks = std::make_shared<const InputModel>(kFollowedPt, kTrackCut);

  [[nodiscard]] std::shared_ptr<const ClusterJudgeModels> host() const { return std::make_shared<const ClusterJudgeModels>(ClusterJudgeModels{.clusters = {.model = clusters, .cut = kClusterCut}, .tracks = {.model = tracks, .cut = kTrackCut}, .inactiveRows = {}}); }
  [[nodiscard]] std::shared_ptr<const DeviceClusterJudgeModels> device() const
  {
    return std::make_shared<const DeviceClusterJudgeModels>(DeviceClusterJudgeModels{
      .clusters = {.model = std::make_shared<study::HostScoredTrackSelection>(clusters, kNClusterJudgeInputs<Det>), .cut = kClusterCut},
      .tracks = {.model = std::make_shared<study::HostScoredTrackSelection>(tracks, kNJudgedTrackInputs<Det>), .cut = kTrackCut},
      .inactiveRows = {}});
  }
};

/// Every track of `hits`; with the judge the soft half.
std::uint32_t expectedTracks(const Options& options) { return options.judged ? kTracks / 2U : kTracks; }

std::string describe(const Options& options) { return std::string{options.source == VertexSource::kBeamLine ? "beam line" : "seeding-vertex list"} + ", width " + std::to_string(options.width) + ", shared " + std::to_string(options.sharedInnermost) + (options.extension ? ", follow" : ", no follow") + (options.beamConstraint ? ", beam constraint" : "") + (options.kinkSigma > 1. ? ", kink allowance " + std::to_string(options.kinkSigma) + " sigma, twins " + std::to_string(options.twins) : "") + (options.minClusters != 0 ? ", " + std::to_string(options.minClusters) + " clusters" : "") + (options.emptyIteration ? ", an iteration without records" : "") + (options.scored ? ", scored" : "") + (options.judged ? ", judged" : ""); }

std::unique_ptr<Host> makeHost(const Options& options)
{
  auto settings = iterations(options.source);
  for (auto& iteration : settings) {
    iteration.sharedInnermost = options.sharedInnermost;
    iteration.follow = options.extension;
    if (options.minClusters != 0) {
      iteration.minClusters = options.minClusters;
    }
  }
  if (options.beamConstraint) {
    settings.back().beamConstraint = true;
    settings.back().layerMask = (std::uint64_t{1} << Detector<Det>::nLayers) - (std::uint64_t{1} << kFirstOuterLayer);
  }
  settings.back().kinkSigma = options.kinkSigma;
  if (options.kinkSigma > 1.) {
    settings.back().layerMask = (std::uint64_t{1} << kFirstTwinLayer) - 1U;
  }
  if (options.emptyIteration) {
    settings.back().followEarlier = true;
    auto empty = settings.front();
    empty.windows.minPtGeV = kNoTrackPtGeV;
    settings.insert(settings.end() - 1, empty);
  }
  auto tracker = std::make_unique<Host>(settings, Fixture::kBeamConstraint, trackingGeometry().material(), std::make_shared<BoundedMemoryResource>(), 2U, 2);
  tracker->setTrackModel(trackingGeometry(), Propagator{});
  return tracker;
}

std::vector<IterationParameters<Det>> parametersOf(const Host& host)
{
  std::vector<IterationParameters<Det>> parameters;
  parameters.reserve(host.iterationCount());
  for (std::uint32_t iteration = 0; iteration < host.iterationCount(); ++iteration) {
    parameters.push_back(host.iteration(iteration));
  }
  return parameters;
}

void configure(DeviceTracker<Det>& device, const Host& host) { BOOST_REQUIRE((device.configureRun(parametersOf(host), trackingGeometry(), Propagator{}) == StageStatus::kComplete)); }

[[maybe_unused]] bool sameProposal(const FollowProposal<maxChainLayers<Det>>& lhs, const FollowProposal<maxChainLayers<Det>>& rhs) { return lhs.outwardCount == rhs.outwardCount && lhs.inwardCount == rhs.inwardCount && std::ranges::equal(lhs.outward, rhs.outward) && std::ranges::equal(lhs.inward, rhs.inward); }

/// The same for tracks: byte for byte in the deterministic build, the states field
/// by field. With fast math a chi2's last bits may reorder ties, so the same
/// tracks -- rows, count, iteration -- in any order, each with the same time
/// box: its rows', not the fit's.
template <typename View>
bool sameTracks(const View& host, std::uint32_t hostRows, const View& device, std::uint32_t deviceRows)
{
#ifdef GPUCA_DETERMINISTIC_MODE
  return study::compareColumns<TrackOf<maxChainLayers<Det>>::RecordT>(host, hostRows, device, deviceRows).identical();
#else
  const auto rowsOf = [](const View& view, std::uint32_t rows) {
    std::vector<std::vector<std::uint64_t>> result;
    result.reserve(rows);
    for (std::uint32_t i = 0; i < rows; ++i) {
      std::vector<std::uint64_t> track{view.clusters[i].index, view.clusters[i].index + view.count[i]};
      track.push_back(view.iteration[i]);
      track.push_back(view.timePS[i]);
      track.push_back(view.widthPS[i]);
      result.push_back(std::move(track));
    }
    std::ranges::sort(result);
    return result;
  };
  if (hostRows != deviceRows || rowsOf(host, hostRows) != rowsOf(device, deviceRows)) {
    return false;
  }
  // Check states explicitly: a non-arithmetic memlayout column has no scalar
  // maxAbsDifference in StageComparison, so matching identities is not a
  // numerical check of its parameters and covariance.
  const auto order = [](const View& view, std::uint32_t rows) {
    std::vector<std::pair<std::vector<std::uint32_t>, std::uint32_t>> sorted;
    sorted.reserve(rows);
    for (std::uint32_t i = 0; i < rows; ++i) {
      sorted.emplace_back(std::vector<std::uint32_t>{view.clusters[i].index, view.clusters[i].index + view.count[i]}, i);
    }
    std::ranges::sort(sorted);
    return sorted;
  };
  const auto lhs = order(host, hostRows);
  const auto rhs = order(device, deviceRows);
  const auto closeState = [](const BoundTrackState& a, const BoundTrackState& b) {
    constexpr Scalar tolerance = 1.e-4F;
    if (a.surface != b.surface || std::abs(a.surfacePhi - b.surfacePhi) > tolerance) {
      return false;
    }
    for (std::int32_t i = 0; i < kNBoundParams; ++i) {
      Scalar delta = a.par[i] - b.par[i];
      if (i == kPhi) {
        o2::math_utils::detail::bringToPMPi<Scalar>(delta);
      }
      if (!(std::abs(delta) <= tolerance)) {
        return false;
      }
    }
    return std::ranges::equal(a.cov, b.cov, [=](Scalar x, Scalar y) { return std::abs(x - y) <= tolerance; });
  };
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (!closeState(host.state[lhs[i].second], device.state[rhs[i].second]) || !closeState(host.outwardState[lhs[i].second], device.outwardState[rhs[i].second])) {
      return false;
    }
  }
  return true;
#endif
}

/// The same indices, in the same order in the deterministic build, in any
/// order with fast math.
bool sameIndices(std::span<const std::uint32_t> host, std::span<const std::uint32_t> device)
{
#ifdef GPUCA_DETERMINISTIC_MODE
  return std::ranges::equal(host, device);
#else
  std::vector<std::uint32_t> lhs{host.begin(), host.end()};
  std::vector<std::uint32_t> rhs{device.begin(), device.end()};
  std::ranges::sort(lhs);
  std::ranges::sort(rhs);
  return lhs == rhs;
#endif
}

/// The proposals, one per track: equal in the deterministic build; with fast
/// math, in the tracks' order, which may differ, so the clusters they add.
template <typename Proposals>
bool sameProposals(const Proposals& host, const std::vector<FollowProposal<maxChainLayers<Det>>>& device)
{
#ifdef GPUCA_DETERMINISTIC_MODE
  return std::ranges::equal(host, device, sameProposal);
#else
  const auto added = [](const auto& proposals) {
    std::uint32_t sum = 0U;
    for (const auto& proposal : proposals) {
      sum += std::uint32_t{proposal.outwardCount} + proposal.inwardCount;
    }
    return sum;
  };
  return host.size() == device.size() && added(host) == added(device);
#endif
}

/// Where the judge reads how many rows the search from inside a cluster let
/// pass (`cluster_judge::SideEvidence`).
constexpr std::uint32_t kPassingBefore = kNFollowedTrackInputs<Det> + 2U;

/// What the judge was given of every cluster in every round, in an order of its
/// own: the host judges the tracks batch by batch, the device all at once. With
/// fast math, whose last bits may differ, only the whole numbers of the searches
/// and the cluster's layer.
std::vector<std::vector<float>> judgedInputs(const InputModel& model)
{
  auto result = model.seen;
#ifndef GPUCA_DETERMINISTIC_MODE
  constexpr std::uint32_t kPassingAfter = kPassingBefore + (sizeof(cluster_judge::SideEvidence) / sizeof(float));
  for (auto& record : result) {
    // Of either side the window, the cluster found and the rows passing.
    std::vector<float> whole{record[kPassingBefore - 2U], record[kPassingBefore - 1U], record[kPassingBefore], record[kPassingAfter - 2U], record[kPassingAfter - 1U], record[kPassingAfter]};
    const auto layers = record.begin() + kNFollowedTrackInputs<Det> + cluster_judge::kNClusterValues;
    whole.insert(whole.end(), layers, layers + Detector<Det>::nLayers);
    record = std::move(whole);
  }
#endif
  std::ranges::sort(result);
  return result;
}

/// The host tracker's whole timeframe and the device's, in lockstep over one
/// plan: every slice compared pass by pass, every iteration's selection,
/// proposals, tracks and used mask, then the timeframe's tracks.
Totals compare(DeviceTracker<Det>& device, const Options& options)
{
  const Fixture fixture{hits(options.kinkSigma > 1. ? options.twins : 0U, options.minClusters != 0), kDurationNS};
  const auto vertexList = trackVertices();
  const std::span<const SeedingVertex> vertices = options.source == VertexSource::kSeedingVertices ? std::span<const SeedingVertex>{vertexList} : std::span<const SeedingVertex>{};
  const auto tracker = makeHost(options);
  const TestJudge hostJudge;
  const TestJudge deviceJudge;
  tracker->setClusterJudge(options.judged ? hostJudge.host() : nullptr);
  device.setClusterJudge(options.judged ? deviceJudge.device() : nullptr);
  configure(device, *tracker);
  const auto hostModel = std::make_shared<const InputsModel>();
  const auto deviceModel = std::make_shared<const InputsModel>();
  if (options.scored) {
    tracker->setTrackSelectionModel(hostModel);
    device.setTrackSelectionModel(std::make_shared<study::HostScoredTrackSelection>(deviceModel, kNTrackSelectionInputs<Det>));
  } else {
    device.setTrackSelectionModel(nullptr);
  }
  const auto plan = tracker->planTimeframe(*fixture.frame, frameBounds(*fixture.frame), vertices, options.width);
  BOOST_REQUIRE((device.beginTimeframe(*fixture.frame, plan) == StageStatus::kComplete));

  Totals totals;
  const auto pool = std::make_shared<BoundedMemoryResource>();
  bool open = false;
  std::uint32_t openIteration = 0U;
  std::uint32_t nextSlice = 0U;
  tracker->setIterationObserver([&](const Host&, const Host::IterationObservation& iteration) {
    BOOST_REQUIRE(open);
    BOOST_TEST(openIteration == iteration.iteration);
    DeviceIterationDownload<Det> onDevice{pool};
    BOOST_REQUIRE((device.endIteration(&onDevice) == StageStatus::kComplete));
    open = false;
    const auto& selection = *iteration.selection;
    const auto& report = device.lastIteration();
    BOOST_TEST_CONTEXT("iteration " << iteration.iteration)
    {
      // The records of every slice, gathered in slice order: the host's appended ones.
      const auto records = study::compareColumns<TrackSelectionRecordOf<maxChainLayers<Det>>::RecordT>(selection.records(), selection.recordCount(), std::as_const(onDevice.records).view(), onDevice.records.size());
#ifdef GPUCA_DETERMINISTIC_MODE
      BOOST_TEST(records.identical());
      BOOST_TEST(std::ranges::equal(selection.ranked(), onDevice.ranked));
      BOOST_TEST(report.rounds == selection.rounds());
#else
      BOOST_TEST(records.sameElements);
#endif
      BOOST_TEST(report.records == selection.recordCount());
      BOOST_TEST(report.duplicates == selection.duplicates());
      BOOST_TEST(report.mismatches == 0U);
      BOOST_TEST(sameIndices(selection.selected(), onDevice.selected));
      BOOST_TEST(report.tracks == selection.selected().size());
      BOOST_TEST(std::ranges::equal(iteration.used, onDevice.used));
      BOOST_TEST(sameProposals(iteration.proposals, onDevice.proposals));
      BOOST_TEST(onDevice.proposals.size() == (!options.extension ? 0U : (options.judged ? onDevice.tracks.size() : onDevice.selected.size())));
      const auto hostTracks = std::as_const(*iteration.tracks).view() + static_cast<std::ptrdiff_t>(iteration.trackOffset);
      BOOST_TEST(sameTracks(hostTracks, iteration.tracks->size() - iteration.trackOffset, std::as_const(onDevice.tracks).view(), onDevice.tracks.size()));
    }
    totals.gathered += onDevice.records.size();
    totals.recordless += onDevice.records.size() == 0U ? 1U : 0U;
    totals.tracks += onDevice.tracks.size();
    totals.rounds += report.rounds;
    totals.extended += static_cast<std::uint32_t>(std::ranges::count_if(onDevice.proposals, [](const auto& proposal) { return proposal.outwardCount + proposal.inwardCount != 0U; }));
    ++totals.iterations;
  });
  tracker->setSliceObserver([&](const Host& host, const Host::SliceObservation& slice) {
    if (!open || openIteration != slice.iteration) {
      device.beginIteration(slice.iteration);
      open = true;
      openIteration = slice.iteration;
      nextSlice = 0U;
    }
    BOOST_REQUIRE(nextSlice < plan.slices.size());
    BOOST_TEST(slice.slice == &plan.slices[nextSlice].slice);
    DeviceSliceDownload<Det> onDevice{pool};
    BOOST_REQUIRE((device.runSlice(nextSlice, &onDevice) == StageStatus::kComplete));
    ++nextSlice;
    const auto& result = *slice.result;
    BOOST_TEST_CONTEXT("iteration " << slice.iteration << ", slice from block " << slice.slice->coreBlocks.begin)
    {
      BOOST_TEST(matchesHost(*result.tracklets, onDevice.tracklets));
      BOOST_TEST(matchesHost(*result.triplets, onDevice.triplets));
      BOOST_TEST(matchesHost(*result.neighbours, onDevice.neighbours));
      BOOST_TEST(std::ranges::equal(chainedTriplets(*result.neighbours), onDevice.chained));
      BOOST_TEST(std::ranges::equal(slice.roads->successorAbove(), onDevice.successorAbove));
      BOOST_TEST(std::ranges::equal(slice.roads->roads(), onDevice.roads));
      BOOST_TEST(std::ranges::equal(slice.roads->starts(), onDevice.starts));
      BOOST_TEST(std::ranges::equal(slice.roads->roadOffsets(), onDevice.roadOffsets));
    }
    const auto& report = device.lastSlice();
    BOOST_TEST(report.tracklets == result.tracklets->size());
    BOOST_TEST(report.triplets == result.triplets->size());
    BOOST_TEST(report.neighbours == result.neighbours->size());
    BOOST_TEST(report.readbacks >= 6U);
    ++totals.slices;
    totals.made += report.trackletsMade;
    totals.tracklets += report.tracklets;
    totals.triplets += report.triplets;
    totals.neighbours += report.neighbours;
    totals.chained += report.chained;
    totals.roads += report.roads;
    totals.records += slice.records->size();
    totals.missed = totals.missed || report.stagingPredictionMissed;
    totals.maskedSlices += std::ranges::any_of(host.used(), [](std::uint8_t state) { return state == kExclusive; }) ? 1U : 0U;
  });
  const auto result = tracker->run(*fixture.frame, plan);
  BOOST_REQUIRE(result.status == StageStatus::kComplete);
  BOOST_TEST(result.store->size() > 0U);
  BOOST_TEST(totals.iterations == tracker->iterationCount());
  // What the model read of every record, in the quality order.
  BOOST_TEST(hostModel->seen.empty() != options.scored);
  BOOST_TEST(hostModel->seen.size() == deviceModel->seen.size());
#ifdef GPUCA_DETERMINISTIC_MODE
  BOOST_TEST(hostModel->seen == deviceModel->seen, boost::test_tools::per_element());
#endif
  // The judge took clusters off tracks and refused tracks, as many on the device.
  for (const auto& [onHost, onDevice] : {std::pair{hostJudge.clusters, deviceJudge.clusters}, std::pair{hostJudge.tracks, deviceJudge.tracks}}) {
    BOOST_TEST((onHost->refused != 0U) == options.judged);
    BOOST_TEST(onHost->refused == onDevice->refused);
  }
  BOOST_TEST(hostJudge.clusters->seen.empty() != options.judged);
  BOOST_TEST((judgedInputs(*hostJudge.clusters) == judgedInputs(*deviceJudge.clusters)));
  if (options.judged && options.kinkSigma > 1.) {
    // Windows with the rows of all twins: more than a search has lanes, fewer
    // than the inputs count to.
    BOOST_TEST(std::ranges::any_of(deviceJudge.clusters->seen, [&](const auto& record) { return record[kPassingBefore] > static_cast<float>(options.twins); }));
  }
  if (options.judged) {
    const auto view = tracker->workingTracks().view();
    BOOST_TEST(std::all_of(view.count, view.count + tracker->workingTracks().size(), [](std::uint8_t count) { return count + 1U == static_cast<std::uint32_t>(Detector<Det>::nLayers); }));
  }
  // The timeframe's tracks: every iteration's, in order.
  TrackRefit<Det>::Tracks tracks;
  tracks.setMemoryResource(pool.get());
  device.downloadTracks(tracks);
  BOOST_TEST(sameTracks(tracker->workingTracks().view(), tracker->workingTracks().size(), std::as_const(tracks).view(), tracks.size()));
  return totals;
}

std::vector<Options> configurations()
{
  std::vector<Options> result;
  for (const auto source : {VertexSource::kBeamLine, VertexSource::kSeedingVertices}) {
    for (const std::int32_t width : {5, 13, 1000}) {
      result.push_back({.source = source, .width = width});
    }
    result.push_back({.source = source, .width = 13, .sharedInnermost = 2U});
    result.push_back({.source = source, .width = 13, .extension = false});
    result.push_back({.source = source, .width = 13, .beamConstraint = true});
    result.push_back({.source = source, .width = 13, .kinkSigma = 5.});
    result.push_back({.source = source, .width = 13, .minClusters = 6});
    result.push_back({.source = source, .width = 1000, .minClusters = 8});
    result.push_back({.source = source, .width = 13, .emptyIteration = true});
    result.push_back({.source = source, .width = 13, .kinkSigma = 5., .scored = true});
    result.push_back({.source = source, .width = 13, .judged = true});
    result.push_back({.source = source, .width = 13, .kinkSigma = 5., .twins = 18U, .judged = true});
    result.push_back({.source = source, .width = 1000, .emptyIteration = true, .judged = true});
  }
  return result;
}

} // namespace

BOOST_AUTO_TEST_CASE(EverySliceAndIterationMatchesTheHostTracker)
{
  auto* device = runtime();
  const auto tracker = kernels().makeToyBarrel8Tracker(*device, block(kArenaBytes));
  BOOST_TEST(tracker->arenaBytes() == kArenaBytes);
  for (const auto& options : configurations()) {
    BOOST_TEST_CONTEXT(describe(options))
    {
      const auto totals = compare(*tracker, options);
      BOOST_TEST(totals.triplets > 0U);
      BOOST_TEST(totals.neighbours > 0U);
      BOOST_TEST(totals.chained > 0U);
      BOOST_TEST(totals.roads > 0U);
      BOOST_TEST(totals.records > 0U);
      BOOST_TEST(totals.gathered == totals.records);
      BOOST_TEST(totals.tracks == expectedTracks(options));
      // The judge refuses every track of the first iteration, the stiff ones: their
      // rows are free again.
      BOOST_TEST((totals.maskedSlices > 0U) == !options.judged);
      if (options.kinkSigma > 1. || options.beamConstraint) {
        BOOST_TEST(totals.extended > 0U);
      }
      if (options.minClusters != 0) {
        BOOST_TEST(totals.made > totals.tracklets);
      }
      BOOST_TEST(totals.recordless == (options.emptyIteration ? 1U : 0U));
      BOOST_TEST_MESSAGE(device->backend() << " " << describe(options) << ": " << totals.slices << " slices, " << totals.tracklets << " tracklets, " << totals.triplets << " triplets, " << totals.neighbours << " neighbours, " << totals.roads << " roads, " << totals.records << " records, " << totals.rounds << " rounds, " << totals.tracks << " tracks, " << totals.extended << " extended");
    }
  }
}

/// The flat runs in chunks of 16 pairs: sources and first tracklets split
/// across chunks, every chunk's elements re-walked past the others', the
/// chunks' outputs assembled; the slices are the host's as before.
BOOST_AUTO_TEST_CASE(ChunkedFlatRunsMatchTheHostTracker)
{
  auto* device = runtime();
  const auto tracker = kernels().makeToyBarrel8Tracker(*device, block(kArenaBytes));
  tracker->setFlatChunkPairs(16U);
  for (const auto& options : configurations()) {
    BOOST_TEST_CONTEXT(describe(options))
    {
      const auto totals = compare(*tracker, options);
      BOOST_TEST(totals.triplets > 0U);
      BOOST_TEST(totals.tracks == expectedTracks(options));
    }
  }
}

/// The captured roads fitted as each slice ends (a batch of one road), not
/// at the iteration's end: the same records, iterations and tracks.
BOOST_AUTO_TEST_CASE(RoadsFittedSliceBySliceGiveTheSameIterations)
{
  auto* device = runtime();
  const auto tracker = kernels().makeToyBarrel8Tracker(*device, block(kArenaBytes));
  tracker->setRoadBatch(1U);
  for (const auto& options : configurations()) {
    BOOST_TEST_CONTEXT(describe(options))
    {
      const auto totals = compare(*tracker, options);
      BOOST_TEST(totals.records > 0U);
      BOOST_TEST(totals.gathered == totals.records);
      BOOST_TEST(totals.tracks == expectedTracks(options));
    }
  }
}

/// The staged stages' staging at one record -- the neighbours, the road
/// fit's records and, where a wave is 64 lanes wide, the tracklet stage's
/// lane groups; the flat runs (the triplet stage, CUDA's tracklet stage) list
/// their candidates exactly and stage nothing: each overflows, retries at the
/// exact size and keeps it; the outputs do not change.
BOOST_AUTO_TEST_CASE(MispredictedStagingGivesTheSameSlices)
{
  auto* device = runtime();
  const auto tracker = kernels().makeToyBarrel8Tracker(*device, block(kArenaBytes));
  tracker->setStagingCapacity(1U);
  const auto totals = compare(*tracker, {.width = 1000});
  BOOST_TEST(totals.missed);
  BOOST_TEST(totals.neighbours > 0U);
  BOOST_TEST(totals.records > 0U);
}

BOOST_AUTO_TEST_CASE(AnEdgelessTripletGraphNeedsNoOverflowReadback)
{
  auto rows = sensorHelixHits(0.3, 0.03, 2., 37.);
  rows.resize(3U);
  const Fixture fixture{rows, kDurationNS};
  auto settings = iterationSettings();
  settings.minClusters = 3;
  settings.follow = false;
  const auto pool = std::make_shared<BoundedMemoryResource>();
  Host host{settings, Fixture::kBeamConstraint, trackingGeometry().material(), pool, 2U, 2};
  host.setTrackModel(trackingGeometry(), Propagator{});
  const auto plan = host.planTimeframe(*fixture.frame, frameBounds(*fixture.frame), {}, 1000);
  auto* device = runtime();
  const auto tracker = kernels().makeToyBarrel8Tracker(*device, block(kArenaBytes));
  configure(*tracker, host);
  tracker->setStagingCapacity(16U);
  BOOST_REQUIRE((tracker->beginTimeframe(*fixture.frame, plan) == StageStatus::kComplete));
  tracker->beginIteration(0U);
  DeviceSliceDownload<Det> output{pool};
  BOOST_REQUIRE((tracker->runSlice(0U, &output) == StageStatus::kComplete));
  const auto& report = tracker->lastSlice();
  BOOST_REQUIRE(report.triplets == 1U);
  BOOST_TEST(report.chained == 0U);
  // Three stages (the road fit is the iteration's), the tracklet launch's list, permutation, the chained count and (with a download)
  // the chained list, starts, offsets: 9; a flat run
  // reads back three -- the list's length, the selected count, the
  // limit flag -- for the staging's one: the tracklets' and the triplets'; the
  // count of the triplets kept on a path; and three for the tracklets' own
  // paths -- where the layers begin in the list and in the made tracklets, and
  // the count of the kept ones.
  BOOST_TEST(report.readbacks == 17U);
  BOOST_REQUIRE(output.roads.size() == 1U);
  BOOST_TEST(output.roads[0] == 1U);
  BOOST_TEST(output.successorAbove[0] == 0U);
  BOOST_TEST((tracker->endIteration(nullptr) == StageStatus::kComplete));
}

/// trackTimeframe alone, with no observer driving it: the host's tracks.
BOOST_AUTO_TEST_CASE(ARunAloneGivesTheHostsTracks)
{
  auto* device = runtime();
  const auto tracker = kernels().makeToyBarrel8Tracker(*device, block(kArenaBytes));
  const auto vertexList = trackVertices();
  const auto pool = std::make_shared<BoundedMemoryResource>();
  for (const auto& options : configurations()) {
    BOOST_TEST_CONTEXT(describe(options))
    {
      const Fixture fixture{hits(options.kinkSigma > 1. ? options.twins : 0U, options.minClusters != 0), kDurationNS};
      const std::span<const SeedingVertex> vertices = options.source == VertexSource::kSeedingVertices ? std::span<const SeedingVertex>{vertexList} : std::span<const SeedingVertex>{};
      const auto host = makeHost(options);
      configure(*tracker, *host);
      const auto plan = host->planTimeframe(*fixture.frame, frameBounds(*fixture.frame), vertices, options.width);
      const auto expected = host->run(*fixture.frame, plan);
      BOOST_REQUIRE(expected.status == StageStatus::kComplete);
      TrackRefit<Det>::Tracks tracks;
      tracks.setMemoryResource(pool.get());
      DeviceTracker<Det>::TimeframeReport report;
      BOOST_REQUIRE((tracker->trackTimeframe(*fixture.frame, plan, static_cast<std::uint32_t>(plan.parameters.size()), false, tracks, report) == StageStatus::kComplete));
      tracker->endTimeframe();
      BOOST_TEST(tracks.size() == kTracks);
      BOOST_TEST(sameTracks(host->workingTracks().view(), host->workingTracks().size(), std::as_const(tracks).view(), tracks.size()));
    }
  }
}

namespace
{

/// A configured tracker, the fixture's timeframe and its plan, for the
/// lifecycle tests.
struct Configured {
  explicit Configured(std::size_t arenaBytes = kArenaBytes)
    : runtime(device_test::runtime()),
      tracker(kernels().makeToyBarrel8Tracker(*runtime, block(arenaBytes))),
      fixture(hits(), kDurationNS),
      host(makeHost({}))
  {
    parameters = parametersOf(*host);
    plan = host->planTimeframe(*fixture.frame, frameBounds(*fixture.frame), {}, 13);
  }

  [[nodiscard]] StageStatus configure() { return tracker->configureRun(parameters, trackingGeometry(), Propagator{}); }

  SliceScope slices;
  DeviceRuntime* runtime;
  std::unique_ptr<DeviceTracker<Det>> tracker;
  Fixture fixture;
  std::unique_ptr<Host> host;
  std::vector<IterationParameters<Det>> parameters;
  TimeframePlan<Det> plan;
};

} // namespace

/// Every call out of order throws.
BOOST_AUTO_TEST_CASE(CallsOutOfOrderAreRefused)
{
  Configured configured;
  auto& tracker = *configured.tracker;
  const auto& frame = *configured.fixture.frame;
  BOOST_CHECK_THROW(static_cast<void>(tracker.beginTimeframe(frame, configured.plan)), std::logic_error);
  BOOST_REQUIRE((configured.configure() == StageStatus::kComplete));
  BOOST_CHECK_THROW(tracker.beginIteration(0U), std::logic_error);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  TrackRefit<Det>::Tracks tracks;
  tracks.setMemoryResource(pool.get());
  BOOST_CHECK_THROW(tracker.downloadTracks(tracks), std::logic_error);
  BOOST_REQUIRE((tracker.beginTimeframe(frame, configured.plan) == StageStatus::kComplete));
  BOOST_CHECK_THROW(static_cast<void>(tracker.runSlice(0U, nullptr)), std::logic_error);
  BOOST_CHECK_THROW(static_cast<void>(tracker.endIteration(nullptr)), std::logic_error);
  BOOST_CHECK_THROW(tracker.beginIteration(static_cast<std::uint32_t>(configured.parameters.size())), std::invalid_argument);
  tracker.beginIteration(0U);
  BOOST_CHECK_THROW(tracker.beginIteration(1U), std::logic_error);
  BOOST_CHECK_THROW(static_cast<void>(tracker.runSlice(static_cast<std::uint32_t>(configured.plan.slices.size()), nullptr)), std::logic_error);
  BOOST_CHECK_THROW(tracker.downloadTracks(tracks), std::logic_error);
  BOOST_TEST((tracker.runSlice(0U, nullptr) == StageStatus::kComplete));
  BOOST_TEST((tracker.endIteration(nullptr) == StageStatus::kComplete));
  BOOST_CHECK_THROW(static_cast<void>(tracker.endIteration(nullptr)), std::logic_error);
  tracker.downloadTracks(tracks);
  // A new timeframe closes an open iteration, and the tracks.
  tracker.beginIteration(1U);
  BOOST_REQUIRE((tracker.beginTimeframe(frame, configured.plan) == StageStatus::kComplete));
  BOOST_CHECK_THROW(static_cast<void>(tracker.endIteration(nullptr)), std::logic_error);
  BOOST_TEST(tracker.arenaUsedBytes(ArenaEnd::kScratch) == 0U);
  tracker.downloadTracks(tracks);
  BOOST_TEST(tracks.size() == 0U);
}

/// A plan of another frame or another run is refused before anything
/// changes.
BOOST_AUTO_TEST_CASE(APlanOfAnotherFrameOrRunIsRefused)
{
  Configured configured;
  auto& tracker = *configured.tracker;
  BOOST_REQUIRE((configured.configure() == StageStatus::kComplete));
  BOOST_REQUIRE((tracker.beginTimeframe(*configured.fixture.frame, configured.plan) == StageStatus::kComplete));
  const auto base = tracker.arenaUsedBytes(ArenaEnd::kBase);
  const Fixture longer{hits(), 2. * kDurationNS};
  BOOST_CHECK_THROW(static_cast<void>(tracker.beginTimeframe(*longer.frame, configured.plan)), std::invalid_argument);
  const auto other = makeHost({.source = VertexSource::kSeedingVertices});
  const auto otherPlan = other->planTimeframe(*configured.fixture.frame, frameBounds(*configured.fixture.frame), {}, 13);
  BOOST_CHECK_THROW(static_cast<void>(tracker.beginTimeframe(*configured.fixture.frame, otherPlan)), std::invalid_argument);
  BOOST_TEST(tracker.arenaUsedBytes(ArenaEnd::kBase) == base);
  // The timeframe is still there.
  tracker.beginIteration(0U);
  BOOST_TEST((tracker.runSlice(0U, nullptr) == StageStatus::kComplete));
  BOOST_TEST((tracker.endIteration(nullptr) == StageStatus::kComplete));
}

/// A slice refused for memory fails its iteration: the next slice is
/// refused, endIteration returns the failure and leaves the scratch empty,
/// and the next iteration begins.
BOOST_AUTO_TEST_CASE(AFailedSliceFailsItsIteration)
{
  std::size_t timeframeBytes = 0U;
  {
    Configured probe;
    BOOST_REQUIRE((probe.configure() == StageStatus::kComplete));
    BOOST_REQUIRE((probe.tracker->beginTimeframe(*probe.fixture.frame, probe.plan) == StageStatus::kComplete));
    timeframeBytes = probe.tracker->arenaUsedBytes(ArenaEnd::kBase);
  }
  // Room for the run and the timeframe, and not for a slice's staging.
  Configured configured{timeframeBytes + std::size_t{64} * 1024U};
  auto& tracker = *configured.tracker;
  BOOST_REQUIRE((configured.configure() == StageStatus::kComplete));
  BOOST_REQUIRE((tracker.beginTimeframe(*configured.fixture.frame, configured.plan) == StageStatus::kComplete));
  const auto base = tracker.arenaUsedBytes(ArenaEnd::kBase);
  tracker.beginIteration(0U);
  BOOST_TEST((tracker.runSlice(0U, nullptr) == StageStatus::kOutOfMemory));
  BOOST_TEST(tracker.arenaUsedBytes(ArenaEnd::kBase) == base);
  BOOST_CHECK_THROW(static_cast<void>(tracker.runSlice(1U, nullptr)), std::logic_error);
  BOOST_TEST((tracker.endIteration(nullptr) == StageStatus::kOutOfMemory));
  BOOST_TEST(tracker.arenaUsedBytes(ArenaEnd::kScratch) == 0U);
  BOOST_TEST(tracker.arenaUsedBytes(ArenaEnd::kBase) == base);
  tracker.beginIteration(1U);
  BOOST_TEST((tracker.endIteration(nullptr) == StageStatus::kComplete));

  // A run the arena cannot hold is refused, and leaves no run configured.
  Configured tiny{4096U};
  BOOST_TEST((tiny.configure() == StageStatus::kOutOfMemory));
  BOOST_CHECK_THROW(static_cast<void>(tiny.tracker->beginTimeframe(*tiny.fixture.frame, tiny.plan)), std::logic_error);
}

namespace
{

/// The tracks, and 30,000 hits on the outermost layer after them in time:
/// no layer's tracklets start there, and nothing reaches them in time, so
/// they only make the timeframe's rows -- the used mask, the rounds' slots
/// -- larger than anything a slice needs.
std::vector<Hit> hitsWithLonelyRows()
{
  constexpr std::uint32_t kLonely = 30000U;
  auto result = hits();
  result.reserve(result.size() + kLonely);
  for (std::uint32_t i = 0; i < kLonely; ++i) {
    const auto k = static_cast<double>(i);
    result.push_back({
      .point = helixAt(std::fmod(0.37 * k, kTwoPi<double>), 0.02 * std::sin(k), 5., static_cast<LayerID>(kLayers - 1U)),
      .timeNS = 1000. + (99. * k / static_cast<double>(kLonely)),
    });
  }
  return result;
}

} // namespace

/// An iteration whose end the arena refuses -- in the gather, the
/// selection, the refit's storage, the track chunk -- fails and leaves the
/// used mask and the tracks as they were: nothing kept, and the next
/// iteration runs on a free mask, as a host run of that iteration alone
/// does. Without the follow: a run that follows sorts the layers'
/// occupancy when the timeframe begins, in more scratch than an end takes,
/// so no arena would begin the timeframe and then refuse an end.
namespace
{

/// Two collisions of eight tracks each, 500 ns apart: one vertex each for
/// the seeding-vertex pass.
constexpr std::uint32_t kTracksPerCollision = 8U;
constexpr Vec2D kCollisionsNS{37., 537.};
constexpr double kCollisionDurationNS = 600.;

std::vector<Hit> collisionHits()
{
  std::vector<Hit> result;
  for (std::uint32_t track = 0; track < kTracksPerCollision * kCollisionsNS.size(); ++track) {
    const auto k = static_cast<double>(track);
    const double pt = 0.5 + (0.3 * static_cast<double>(track % kTracksPerCollision));
    const auto one = sensorHelixHits(std::fmod(0.3 + (2.1 * k), kTwoPi<double>), 0.03 * std::cos(1.3 * k), pt, kCollisionsNS[track / kTracksPerCollision]);
    result.insert(result.end(), one.begin(), one.end());
  }
  return result;
}

/// The pass: the beam line, the three innermost layers, no holes, 0.3 GeV.
IterationSettings passSettings()
{
  auto settings = iterationSettings();
  settings.windows.minPtGeV = 0.3;
  settings.minClusters = 3;
  settings.maxKinks = 0;
  settings.skipLinks = false;
  settings.layerMask = 0b111U;
  settings.follow = false;
  return settings;
}

} // namespace

/// The seeding-vertex pass on the device, configured after the tracking's
/// iterations, on the two collisions and, in a frame of its own, two tracks
/// whose vertex only the rerun at the lower floor finds: the host's vertex
/// list and rounds from it, and with the list -- the plan replaced, the
/// measurements kept -- the host's tracks; out of order it is refused.
BOOST_AUTO_TEST_CASE(TheSeedingVertexPassGivesTheHostsListAndTracks)
{
  auto* device = runtime();
  const auto tracker = kernels().makeToyBarrel8Tracker(*device, block(kArenaBytes));
  auto hits = collisionHits();
  for (const double pt : {0.8, 1.1}) {
    const auto one = sensorHelixHits(pt, 0.02 * pt, pt, 287.);
    hits.insert(hits.end(), one.begin(), one.end());
  }
  const Fixture fixture{hits, kCollisionDurationNS};
  const auto& scattering = trackingGeometry().material();
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const SeedingVertexerSettings settings{.minContributors = 2U};

  // The host: the pass's list, and the tracking from it.
  SeedingVertexPass<Det> pass{passSettings(), settings, Fixture::kBeamConstraint, scattering, pool, 2U, 2};
  const auto expected = pass.find(*fixture.frame, frameBounds(*fixture.frame), 13);
  BOOST_REQUIRE(expected.status == StageStatus::kComplete);
  BOOST_REQUIRE(expected.found.vertices.size() == kCollisionsNS.size() + 1U);
  const auto host = makeHost({.source = VertexSource::kSeedingVertices});
  const auto hostPlan = host->planTimeframe(*fixture.frame, frameBounds(*fixture.frame), expected.found.vertices, 13);
  const auto hostRun = host->run(*fixture.frame, hostPlan);
  BOOST_REQUIRE(hostRun.status == StageStatus::kComplete);
  BOOST_REQUIRE(hostRun.store->size() >= kTracksPerCollision * kCollisionsNS.size());

  // The device: the tracking's iterations, then the pass.
  auto parameters = parametersOf(*host);
  parameters.push_back(pass.passParameters());
  std::vector<SearchWindowParams> windows;
  windows.reserve(parameters.size());
  for (std::uint32_t iteration = 0; iteration < host->iterationCount(); ++iteration) {
    windows.push_back(iterations(VertexSource::kSeedingVertices)[iteration].windows);
  }
  windows.push_back(passSettings().windows);
  BOOST_REQUIRE((tracker->configureRun(parameters, trackingGeometry(), Propagator{}) == StageStatus::kComplete));
  const auto empty = planTimeframe<Det>(*fixture.frame, frameBounds(*fixture.frame), parameters, windows, host->beamLine(), {}, 13);
  BOOST_REQUIRE((tracker->beginTimeframe(*fixture.frame, empty) == StageStatus::kComplete));
  SeedingVertexerResult found;
  BOOST_REQUIRE((tracker->findVertices(host->iterationCount(), settings, Fixture::kBeamConstraint, found) == StageStatus::kComplete));
  BOOST_REQUIRE(found.vertices.size() == expected.found.vertices.size());
  BOOST_TEST(found.candidates == expected.found.candidates);
  BOOST_TEST(found.rounds == expected.found.rounds);
  for (std::size_t v = 0; v < found.vertices.size(); ++v) {
    BOOST_TEST_CONTEXT("vertex " << v)
    {
      BOOST_TEST(found.vertices[v].timePS == expected.found.vertices[v].timePS);
      BOOST_TEST(found.vertices[v].widthPS == expected.found.vertices[v].widthPS);
      BOOST_TEST(found.contributors[v] == expected.found.contributors[v]);
      BOOST_TEST(std::abs(found.vertices[v].z - expected.found.vertices[v].z) < 1.e-5F);
    }
  }

  // The tracking's plan with the device's list replaces the empty one.
  const auto trackingPlan = planTimeframe<Det>(*fixture.frame, frameBounds(*fixture.frame), parameters, windows, host->beamLine(), found.vertices, 13);
  BOOST_REQUIRE((tracker->replacePlan(trackingPlan) == StageStatus::kComplete));
  for (std::uint32_t iteration = 0; iteration < host->iterationCount(); ++iteration) {
    tracker->beginIteration(iteration);
    for (std::uint32_t slice = 0; slice < trackingPlan.slices.size(); ++slice) {
      BOOST_REQUIRE((tracker->runSlice(slice, nullptr) == StageStatus::kComplete));
    }
    BOOST_REQUIRE((tracker->endIteration(nullptr) == StageStatus::kComplete));
  }
  TrackRefit<Det>::Tracks tracks;
  tracks.setMemoryResource(pool.get());
  tracker->downloadTracks(tracks);
  BOOST_TEST(tracks.size() == hostRun.store->size());
  BOOST_TEST(sameTracks(host->workingTracks().view(), host->workingTracks().size(), std::as_const(tracks).view(), tracks.size()));

  // Out of order, or with another run's plan: refused.
  tracker->beginIteration(0U);
  BOOST_CHECK_THROW(static_cast<void>(tracker->findVertices(host->iterationCount(), settings, Fixture::kBeamConstraint, found)), std::logic_error);
  BOOST_CHECK_THROW(static_cast<void>(tracker->replacePlan(trackingPlan)), std::logic_error);
  static_cast<void>(tracker->endIteration(nullptr));
  BOOST_CHECK_THROW(static_cast<void>(tracker->replacePlan(hostPlan)), std::invalid_argument);
  BOOST_CHECK_THROW(static_cast<void>(tracker->findVertices(host->iterationCount() + 1U, settings, Fixture::kBeamConstraint, found)), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(AFailedEndLeavesTheMaskAndTheTracks)
{
  auto* device = runtime();
  const Fixture fixture{hitsWithLonelyRows(), kDurationNS};
  const auto host = makeHost({.extension = false});
  const auto parameters = parametersOf(*host);
  const auto plan = host->planTimeframe(*fixture.frame, frameBounds(*fixture.frame), {}, 13);
  const auto pool = std::make_shared<BoundedMemoryResource>();

  // The second iteration alone on the host: its mask from a free one.
  auto second = iterations(VertexSource::kBeamLine)[1];
  second.follow = false;
  auto alone = std::make_unique<Host>(std::vector<IterationSettings>{second}, Fixture::kBeamConstraint, trackingGeometry().material(), std::make_shared<BoundedMemoryResource>(), 2U, 2);
  alone->setTrackModel(trackingGeometry(), Propagator{});
  std::vector<std::uint32_t> aloneTracklets;
  alone->setSliceObserver([&](const Host&, const Host::SliceObservation& slice) { aloneTracklets.push_back(slice.result->tracklets->size()); });
  const auto aloneResult = alone->run(*fixture.frame, alone->planTimeframe(*fixture.frame, frameBounds(*fixture.frame), {}, 13));
  BOOST_REQUIRE(aloneResult.status == StageStatus::kComplete);
  const std::vector<std::uint8_t> aloneMask{alone->used().begin(), alone->used().end()};

  // What the first iteration's slices need, and what its end needs besides.
  std::vector<std::uint32_t> tracklets;
  const auto runSlices = [&](DeviceTracker<Det>& tracker, std::uint32_t iteration) {
    tracklets.clear();
    tracker.beginIteration(iteration);
    for (std::uint32_t slice = 0; slice < plan.slices.size(); ++slice) {
      if (tracker.runSlice(slice, nullptr) != StageStatus::kComplete) {
        return false;
      }
      tracklets.push_back(tracker.lastSlice().tracklets);
    }
    return true;
  };
  std::size_t slicePeak = 0U;
  std::size_t endPeak = 0U;
  {
    const auto probe = kernels().makeToyBarrel8Tracker(*device, block(kArenaBytes));
    probe->setStagingCapacity(1U);
    BOOST_REQUIRE((probe->configureRun(parameters, trackingGeometry(), Propagator{}) == StageStatus::kComplete));
    BOOST_REQUIRE((probe->beginTimeframe(*fixture.frame, plan) == StageStatus::kComplete));
    BOOST_REQUIRE(runSlices(*probe, 0U));
    slicePeak = probe->arenaPeakBytes();
    BOOST_REQUIRE((probe->endIteration(nullptr) == StageStatus::kComplete));
    endPeak = probe->arenaPeakBytes();
    // After a committed first iteration the second's tracklets are fewer:
    // the check below tells a free mask from a committed one.
    BOOST_REQUIRE(runSlices(*probe, 1U));
    BOOST_TEST(tracklets != aloneTracklets);
    BOOST_REQUIRE((probe->endIteration(nullptr) == StageStatus::kComplete));
  }
  BOOST_REQUIRE(endPeak > slicePeak);
  constexpr std::size_t kAlignment = 256U;
  const std::size_t step = std::max(kAlignment, ((endPeak - slicePeak) / 48U) / kAlignment * kAlignment);
  std::uint32_t failedEnds = 0U;
  std::uint32_t checkedAfter = 0U;
  for (std::size_t bytes = slicePeak; bytes < endPeak; bytes += step) {
    const SliceScope slices;
    const auto tracker = kernels().makeToyBarrel8Tracker(*device, block(bytes));
    tracker->setStagingCapacity(1U);
    BOOST_REQUIRE((tracker->configureRun(parameters, trackingGeometry(), Propagator{}) == StageStatus::kComplete));
    BOOST_REQUIRE((tracker->beginTimeframe(*fixture.frame, plan) == StageStatus::kComplete));
    const auto scratchBefore = tracker->arenaUsedBytes(ArenaEnd::kScratch);
    const auto baseBefore = tracker->arenaUsedBytes(ArenaEnd::kBase);
    if (!runSlices(*tracker, 0U)) {
      static_cast<void>(tracker->endIteration(nullptr));
      continue;
    }
    const auto status = tracker->endIteration(nullptr);
    if (status == StageStatus::kComplete) {
      continue;
    }
    BOOST_TEST_CONTEXT("arena of " << bytes << " bytes")
    {
      BOOST_TEST((status == StageStatus::kOutOfMemory));
      ++failedEnds;
      BOOST_TEST(tracker->arenaUsedBytes(ArenaEnd::kScratch) == scratchBefore);
      BOOST_TEST(tracker->arenaUsedBytes(ArenaEnd::kBase) == baseBefore);
      TrackRefit<Det>::Tracks tracks;
      tracks.setMemoryResource(pool.get());
      tracker->downloadTracks(tracks);
      BOOST_TEST(tracks.size() == 0U);
      // The next iteration reads a free mask: its tracklets are those of the
      // iteration alone, which would lose the first iteration's rows to a
      // committed mask. Its end, if the arena has room, leaves the mask the
      // iteration alone does.
      if (runSlices(*tracker, 1U)) {
        BOOST_TEST_INFO(boost::test_tools::per_element());
        BOOST_TEST(tracklets == aloneTracklets);
        ++checkedAfter;
        DeviceIterationDownload<Det> onDevice{pool};
        if (tracker->endIteration(&onDevice) == StageStatus::kComplete) {
          BOOST_TEST_INFO(boost::test_tools::per_element());
          BOOST_TEST(onDevice.used == aloneMask);
          BOOST_TEST(onDevice.tracks.size() == aloneResult.store->size());
        }
      } else {
        static_cast<void>(tracker->endIteration(nullptr));
      }
    }
  }
  BOOST_TEST(failedEnds > 0U);
  BOOST_TEST(checkedAfter > 0U);
  BOOST_TEST_MESSAGE(device->backend() << ": ends need " << slicePeak << " to " << endPeak << " bytes; " << failedEnds << " arenas failed the end, " << checkedAfter << " then ran the next iteration");
}

} // namespace o2::gtrk

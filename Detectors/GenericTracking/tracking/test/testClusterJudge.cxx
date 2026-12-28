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

/// \file testClusterJudge.cxx
/// \brief The cluster judge (ClusterJudge.h): which clusters it leaves a track,
///        what the track, its proposal and the used mask hold then, and what
///        the model of the tracks reads of it.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK cluster judge
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/ClusterJudge.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/KFTrackFitter.h"
#include "GenericTracking/Tracking/SlicePlan.h"
#include "GenericTracking/Tracking/TrackSelectionModel.h"
#include "GenericTracking/Tracking/Tracker.h"

#include "BandMaterial.h"
#include "FollowFixture.h"
#include "SerialReferences.h"
#include "ToyBarrel8Fixture.h"
#include "UniformMaterial.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace o2::gtrk
{

namespace
{

using namespace toybarrel8;
using Judge = ClusterJudge<Det>;
constexpr std::uint32_t kTrackInputs = kNJudgedTrackInputs<Det>;

/// A model that is a function of a record's inputs.
class FunctionModel final : public TrackSelectionModel
{
 public:
  explicit FunctionModel(std::function<float(std::span<const float>)> function) : mFunction(std::move(function)) {}
  void score(std::vector<float>& inputs, std::span<float> scores) const final
  {
    const std::size_t width = inputs.size() / scores.size();
    for (std::size_t i = 0; i < scores.size(); ++i) {
      scores[i] = mFunction(std::span<const float>{inputs}.subspan(i * width, width));
    }
  }

 private:
  std::function<float(std::span<const float>)> mFunction;
};

/// The models that give a layer's cluster the chance \a chanceOf(layer) and a
/// track the score \a scoreOf(its inputs), both cut at 0.5.
std::shared_ptr<const ClusterJudgeModels> models(std::function<float(std::uint32_t)> chanceOf, std::function<float(std::span<const float>)> scoreOf)
{
  constexpr std::uint32_t kLayerInput = kNFollowedTrackInputs<Det> + cluster_judge::kNClusterValues;
  const auto clusters = std::make_shared<const FunctionModel>([chanceOf = std::move(chanceOf)](std::span<const float> inputs) {
    const auto layers = inputs.subspan(kLayerInput, kLayers);
    return chanceOf(static_cast<std::uint32_t>(std::ranges::find(layers, 1.F) - layers.begin()));
  });
  return std::make_shared<const ClusterJudgeModels>(ClusterJudgeModels{.clusters = {.model = clusters, .cut = 0.5F}, .tracks = {.model = std::make_shared<const FunctionModel>(std::move(scoreOf)), .cut = 0.5F}, .inactiveRows = {}});
}

/// One helix's eight clusters as a track, layers 6 and 7 the outward follow's,
/// and what the judge reads beside it.
struct OneTrack {
  explicit OneTrack(const std::vector<Hit>& hits = sensorHelixHits(0.42, 0.025, 1.8)) : fixture(hits), occupancy(*fixture.frame, trackingGeometry()), widths(frameBounds(*fixture.frame).widthPS), free(fixture.frame->size(), kFree), parameters(iterationParameters<Det>(settings(), VertexConstraint{}, noMaterial<Det>()))
  {
    std::vector<std::uint32_t> rows;
    rows.reserve(kLayers);
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
      rows.push_back(fixture.row(layer));
    }
    tracks = fittedRows(fixture, rows, pool);
    tracks.view().addedOutward[0] = 2U;
    proposal.outwardCount = 2U;
    proposal.outward[0] = rows[6];
    proposal.outward[1] = rows[7];
    judge.setMemoryPool(pool);
  }
  static IterationSettings settings()
  {
    auto result = iterationSettings();
    result.follow = true;
    return result;
  }
  [[nodiscard]] cluster_judge::Judging<Det> judging(const std::vector<std::uint8_t>& used) const
  {
    return {
      .parameters = &parameters,
      .frame = fixture.frame.get(),
      .geometry = &trackingGeometry(),
      .propagator = Propagator{},
      .used = used.data(),
      .maxCandidateWidthPS = widths.data(),
      .cells = toyCells<Det>().view(),
      .occupancy = occupancy.view(),
    };
  }
  [[nodiscard]] cluster_judge::Judging<Det> judging() const { return judging(free); }
  void run(const ClusterJudgeModels& by)
  {
    BOOST_REQUIRE(judge.run(SerialForEach{}, judging(), by, tracks, 0U, std::span{&proposal, 1U}) == StageStatus::kComplete);
  }
  /// The track's layers, innermost first.
  [[nodiscard]] std::vector<std::uint32_t> layers() const
  {
    const auto view = tracks.view();
    std::vector<std::uint32_t> result;
    result.reserve(view.count[0]);
    for (std::uint32_t i = 0; i < view.count[0]; ++i) {
      result.push_back(fixture.frame->measurement(view.clusters[0].index[i]).clusterIndex);
    }
    return result;
  }

  Fixture fixture;
  std::shared_ptr<BoundedMemoryResource> pool = std::make_shared<BoundedMemoryResource>();
  HeldOccupancy<Det> occupancy;
  decltype(frameBounds(std::declval<const Frame&>()).widthPS) widths;
  std::vector<std::uint8_t> free;
  IterationParameters<Det> parameters;
  FollowTracks<Det> tracks;
  FollowProposal<maxChainLayers<Det>> proposal;
  Judge judge;
};

using Layers = std::vector<std::uint32_t>;

} // namespace

/// The unlikely clusters go one by one, a road's and a followed one alike; the
/// fit, the counts and the proposal are of those left, and the track's model
/// reads what was found.
BOOST_AUTO_TEST_CASE(TheUnlikelyClustersGoAndTheRestIsFittedAgain)
{
  OneTrack one;
  std::vector<float> read;
  const auto by = models([](std::uint32_t layer) { return layer == 3U ? 0.1F : layer == 7U ? 0.2F
                                                                                           : 0.9F; }, [&](std::span<const float> inputs) { read.assign(inputs.begin(), inputs.end()); return 0.7F; });
  one.run(*by);
  BOOST_TEST(one.layers() == (Layers{0, 1, 2, 4, 5, 6}), boost::test_tools::per_element());
  const auto view = one.tracks.view();
  BOOST_TEST((view.status[0] == PropagationStatus::kOk));
  BOOST_TEST(static_cast<std::uint32_t>(view.addedOutward[0]) == 1U);
  BOOST_REQUIRE(static_cast<std::uint32_t>(one.proposal.outwardCount) == 1U);
  BOOST_TEST(one.proposal.outward[0] == one.fixture.row(6));
  const auto refit = fittedRows(one.fixture, {one.fixture.row(0), one.fixture.row(1), one.fixture.row(2), one.fixture.row(4), one.fixture.row(5), one.fixture.row(6)}, one.pool);
  BOOST_TEST(view.ndf[0] == refit.view().ndf[0]);
  BOOST_TEST(view.state[0].qOverP() == refit.view().state[0].qOverP(), boost::test_tools::tolerance(1.e-4F));
  // `TrackDoubts`: the worst and the sum of those left, of all, and the number dropped.
  BOOST_REQUIRE(read.size() == kTrackInputs);
  const auto found = std::span<const float>{read}.subspan(kNFollowedTrackInputs<Det>);
  const std::array<float, kNTrackDoubts> expected{0.1F, -6.F * std::log(0.9F), 0.9F, -(6.F * std::log(0.9F)) - std::log(0.1F) - std::log(0.2F), 2.F};
  for (std::uint32_t i = 0; i < kNTrackDoubts; ++i) {
    BOOST_TEST(found[i] == expected[i], boost::test_tools::tolerance(1.e-5F));
  }
  BOOST_TEST(read[kFollowedCount] == 6.F);
  BOOST_TEST(one.judge.scores().front() == 0.7F);
}

/// Each pass's chi2 increments, by measurement.
struct Increments {
  std::array<Scalar, kLayers>* outward = nullptr;
  std::array<Scalar, kLayers>* inward = nullptr;
  void operator()(PropagationDirection direction, std::int32_t index, Scalar chi2) const { (*(direction == PropagationDirection::kForward ? outward : inward))[static_cast<std::size_t>(index)] = chi2; }
};

/// At a track's ends the prediction from both sides is one side's, the one the
/// fit's pass makes there: with material, at a momentum it changes, and with
/// clusters off the helix.
BOOST_AUTO_TEST_CASE(ThePredictionFromBothSidesIsTheFitsAtTheEnds)
{
  auto hits = sensorHelixHits(0.42, 0.025, 0.2);
  BOOST_REQUIRE(hits.size() == kLayers);
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    hits[layer].loc0 += layer % 2U == 0U ? 1.5e-3F : -1.5e-3F;
  }
  const OneTrack track{hits};
  const auto geometry = std::make_unique<TrackingGeometry<Det>>(toyGeometry<Det>());
  geometry->material() = *bandMaterial<Det>(0.01);
  auto in = track.judging();
  in.geometry = geometry.get();
  const auto rows = cluster_judge::judgedRowsOf<Det>(track.tracks.view(), 0U);
  std::array<Scalar, kLayers> outward{};
  std::array<Scalar, kLayers> inward{};
  const RowChain<Det> chain{.frame = track.fixture.frame.get(), .rows = rows.rows.index};
  BOOST_REQUIRE(fitMeasurements(Propagator{}, *geometry, detail::LinkSteps{}, chain, static_cast<std::int32_t>(kLayers), KinkBudget{}, Increments{.outward = &outward, .inward = &inward}).status == PropagationStatus::kOk);
  const auto scratch = std::make_unique<cluster_judge::ReadScratch<Det>>();
  BOOST_REQUIRE((cluster_judge::readEvidence<Det, false>(in, rows, *scratch).status == PropagationStatus::kOk));
  BOOST_TEST(scratch->evidence[0].sides == 2U);
  BOOST_TEST(scratch->evidence[kLayers - 1U].sides == 1U);
  BOOST_REQUIRE(inward[0] > 1e-3F);
  BOOST_REQUIRE(outward[kLayers - 1U] > 1e-3F);
  BOOST_TEST(scratch->evidence[0].bothChi2 == inward[0], boost::test_tools::tolerance(1e-3F));
  BOOST_TEST(scratch->evidence[kLayers - 1U].bothChi2 == outward[kLayers - 1U], boost::test_tools::tolerance(1e-3F));
  // One cluster alone determines no state, two do with the one judged.
  for (std::uint32_t i = 2; i + 2U < kLayers; ++i) {
    BOOST_TEST(scratch->evidence[i].sides == 3U);
  }
}

/// The rows the mask holds for the track itself are read as free ones are, from
/// both sides; another row within the gate counts where it is free alone.
BOOST_AUTO_TEST_CASE(TheTracksOwnRowsAreReadThoughTheMaskHoldsThem)
{
  auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  auto other = hits[3];
  other.point = moved(other.point, 0.0005, 0.0005);
  other.loc0 += 0.0005F;
  other.loc1 += 0.0005F;
  hits.push_back(other);
  const OneTrack track{hits};
  const auto rows = cluster_judge::judgedRowsOf<Det>(track.tracks.view(), 0U);
  const auto read = [&](const std::vector<std::uint8_t>& used) {
    auto scratch = std::make_unique<cluster_judge::ReadScratch<Det>>();
    BOOST_REQUIRE((cluster_judge::readEvidence<Det, false>(track.judging(used), rows, *scratch).status == PropagationStatus::kOk));
    return scratch;
  };
  const auto free = read(track.free);
  auto used = track.free;
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    used[track.fixture.row(layer)] = kExclusive;
  }
  const auto held = read(used);
  used[track.fixture.row(kLayers)] = kExclusive;
  const auto bothHeld = read(used);
  for (std::uint32_t i = 0; i < kLayers; ++i) {
    for (const auto side : {&cluster_judge::ClusterEvidence::before, &cluster_judge::ClusterEvidence::after}) {
      const auto& expected = free->evidence[i].*side;
      BOOST_TEST(expected.passing == expected.found + (i == 3U ? expected.window : 0.F));
      for (const auto* const by : {&held, &bothHeld}) {
        const auto& seen = (*by)->evidence[i].*side;
        BOOST_TEST(seen.found == expected.found);
        BOOST_TEST(seen.chi2 == expected.chi2);
        BOOST_TEST(seen.determinant == expected.determinant);
        BOOST_TEST(seen.passing == (by == &held ? expected.passing : expected.found));
      }
    }
  }
  BOOST_TEST(free->evidence[3].before.found == 1.F);
  BOOST_TEST(free->evidence[3].after.found == 1.F);
}

/// Powers of two, so that every product and sum is exact: the information times
/// the covariance is the unit matrix.
BOOST_AUTO_TEST_CASE(TheInformationInvertsTheFactorsCovariance)
{
  const CovarianceFactors factors{.upper = {64.F, -8.F, 32.F, 2.F, -16.F, 4.F, 128.F, 1.F, -32.F, 16.F}, .diagonal = {0x1p-24F, 0x1p-22F, 0x1p-20F, 0x1p-24F, 0x1p-10F}};
  double upper[kBoundUpperSize]{};
  double diagonal[kNBoundParams]{};
  double covariance[kBoundCovSize]{};
  std::ranges::copy(factors.upper, upper);
  std::ranges::copy(factors.diagonal, diagonal);
  detail::covarianceFromUD(upper, diagonal, covariance);
  double information[kNBoundParams][kNBoundParams]{};
  BOOST_REQUIRE(cluster_judge::detail::informationOf(factors, information));
  for (std::uint32_t row = 0; row < kNBoundParams; ++row) {
    for (std::uint32_t column = 0; column < kNBoundParams; ++column) {
      double product = 0.;
      for (std::uint32_t k = 0; k < kNBoundParams; ++k) {
        product += information[row][k] * covariance[covIndex(k, column)];
      }
      BOOST_TEST(product == (row == column ? 1. : 0.));
    }
  }
  auto singular = factors;
  singular.diagonal[3] = 0.F;
  BOOST_TEST(!cluster_judge::detail::informationOf(singular, information));
}

/// Of equal chances the innermost goes first, and none once the fewest are
/// left.
BOOST_AUTO_TEST_CASE(TheFewestClustersStay)
{
  OneTrack one;
  one.run(*models([](std::uint32_t /*layer*/) { return 0.1F; }, [](std::span<const float> /*inputs*/) { return 0.F; }));
  BOOST_TEST(one.layers() == (Layers{4, 5, 6, 7}), boost::test_tools::per_element());
}

/// A track without an unlikely cluster keeps its fit as it is.
BOOST_AUTO_TEST_CASE(ALikelyTrackIsNotTouched)
{
  OneTrack one;
  one.tracks.view().chi2[0] = 123.F;
  one.run(*models([](std::uint32_t /*layer*/) { return 0.9F; }, [](std::span<const float> /*inputs*/) { return 0.F; }));
  BOOST_TEST(one.layers().size() == kLayers);
  BOOST_TEST(one.tracks.view().chi2[0] == 123.F);
  BOOST_TEST(static_cast<std::uint32_t>(one.proposal.outwardCount) == 2U);
}

/// In the tracker: the clusters dropped and a refused track's are free, those
/// kept used, on any number of threads; and after every timeframe, larger or
/// smaller than the one before, the pool holds what it held before the first.
BOOST_AUTO_TEST_CASE(TheTrackerFreesWhatTheJudgeDrops)
{
  // More tracks than one call of the model takes, far apart in time.
  constexpr std::array<std::uint32_t, 3> kTracks{{100U, 20U, 100U}};
  static_assert(kTracks[0] > cluster_judge::kBatch);
  constexpr double kSpacingNS = 83.;
  const auto ptOf = [](std::uint32_t track) { return 1.5 + (0.3 * (track % 6U)); };
  const auto makeFixture = [&](std::uint32_t tracks) {
    std::vector<Hit> hits;
    for (std::uint32_t track = 0; track < tracks; ++track) {
      const auto one = sensorHelixHits(std::fmod(0.3 + (0.9 * track), kTwoPi<double>), 0.03 * std::cos(1.3 * track), ptOf(track), 37. + (kSpacingNS * track));
      BOOST_REQUIRE(one.size() == kLayers);
      hits.insert(hits.end(), one.begin(), one.end());
    }
    return Fixture{hits, kSpacingNS * (tracks + 1U)};
  };
  // The clusters on layer 3 are unlikely, and so are the tracks above 2.55 GeV.
  constexpr float kMostPt = 2.55F;
  const auto by = models([](std::uint32_t layer) { return layer == 3U ? 0.1F : 0.9F; }, [](std::span<const float> inputs) { return inputs[kFollowedPt] > kMostPt ? 0.1F : 0.9F; });
  for (const std::int32_t threads : {1, 4}) {
    const auto memory = std::make_shared<BoundedMemoryResource>();
    Controller tracker{{OneTrack::settings()}, Fixture::kBeamConstraint, noMaterial<Det>(), memory, 2U, threads};
    tracker.setTrackModel(trackingGeometry(), Propagator{});
    tracker.setClusterJudge(by);
    const auto before = memory->getUsedMemory();
    for (const auto tracks : kTracks) {
      BOOST_TEST_CONTEXT("threads " << threads << ", " << tracks << " tracks")
      {
        const auto fixture = makeFixture(tracks);
        const auto result = tracker.run(*fixture.frame, tracker.planTimeframe(*fixture.frame, frameBounds(*fixture.frame), {}, 4));
        BOOST_REQUIRE(result.status == StageStatus::kComplete);
        BOOST_REQUIRE(result.store != nullptr);
        std::uint32_t stay = 0U;
        std::uint32_t wrong = 0U;
        for (std::uint32_t track = 0; track < tracks; ++track) {
          const bool stays = ptOf(track) < static_cast<double>(kMostPt);
          stay += stays ? 1U : 0U;
          for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            wrong += tracker.used()[fixture.row((kLayers * track) + layer)] == (stays && layer != 3U ? kExclusive : kFree) ? 0U : 1U;
          }
        }
        BOOST_TEST(result.store->size() == stay);
        BOOST_TEST(wrong == 0U);
        tracker.endTimeframe();
        BOOST_TEST(memory->getUsedMemory() == before);
      }
    }
  }
}

} // namespace o2::gtrk

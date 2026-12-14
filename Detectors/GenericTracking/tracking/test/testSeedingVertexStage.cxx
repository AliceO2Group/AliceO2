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

/// \file testSeedingVertexStage.cxx
/// \brief The seeding vertexer on synthetic triplets: separated and close vertices,
///        frames, the contributor floor, the cuts, a fake tracklet shared by
///        many triplets, and a list that does not depend on the threads or on
///        the triplets' order.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK SeedingVertexStage
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Tracking/Parallel.h"
#include "GenericTracking/Tracking/SeedingVertexStage.h"

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace o2::gtrk
{

namespace
{

/// The ITS's readout frame [BC].
constexpr std::int64_t kFrameBC = 198;
constexpr double kSigmaZ = 5.e-4; // [cm]
constexpr Vec3D kRadii{2.34, 3.15, 3.93};

/// The seeding vertexer's candidate errors from the points alone: the r-z line's,
/// no scattering in the kink.
struct LineErrors {
  [[nodiscard]] SeedingVertexCandidateVariances operator()(const PairPoint& /*a*/, const PairPoint& /*b*/, const PairPoint& /*c*/, const SeedingVertexCandidateFit& fit) const { return {.weight = fit.varZ0Line, .reach = fit.varZ0Line}; }
  [[nodiscard]] static Scalar kinkScattering(const PairPoint& /*a*/, const PairPoint& /*b*/, const PairPoint& /*c*/, Scalar /*radius*/) { return 0.F; }
  [[nodiscard]] static Scalar dcaVariance(const PairPoint& a, const PairPoint& b, const PairPoint& c, const SeedingVertexCandidateFit& /*fit*/, Scalar /*kinkVariance*/) { return dcaPointsVariance(a, b, c); }
};

/// The columns `pairPointAt` and the seeding vertexer read, as plain vectors.
struct Measurements {
  std::vector<Scalar> x, y, z, r, varZ, varR, varRPhi;
  std::vector<std::uint32_t> timePS, widthPS;
};
struct Tracklets {
  std::vector<std::uint32_t> source, target;
};
struct Triplets {
  std::vector<std::uint32_t> first, second;
};

/// A timeframe of triplets, built track by track.
class Event
{
 public:
  explicit Event(std::uint64_t seed = 1U) : mRandom(seed) {}

  /// Its points exactly on their tracks, their errors still kSigmaZ: for a
  /// case about the vertexer's logic. With noise, the default cuts
  /// (`maxChi2RZ`, `dcaNSigma`, `clipNSigma`) drop a few % of true tracks,
  /// and candidates move by tens of um: a draw would decide a count or a
  /// window that the case is about.
  static Event noiseFree()
  {
    Event event;
    event.mNoiseZ = 0.;
    return event;
  }

  std::uint32_t point(double x, double y, double z, const TimeEstPS& box)
  {
    const auto row = static_cast<std::uint32_t>(m.x.size());
    m.x.push_back(static_cast<Scalar>(x));
    m.y.push_back(static_cast<Scalar>(y));
    m.z.push_back(static_cast<Scalar>(z));
    m.r.push_back(static_cast<Scalar>(std::hypot(x, y)));
    m.varZ.push_back(static_cast<Scalar>(kSigmaZ * kSigmaZ));
    m.varR.push_back(0.F);
    m.varRPhi.push_back(static_cast<Scalar>(kSigmaZ * kSigmaZ));
    m.timePS.push_back(box.start);
    m.widthPS.push_back(box.width);
    return row;
  }

  std::uint32_t tracklet(std::uint32_t source, std::uint32_t target)
  {
    t.source.push_back(source);
    t.target.push_back(target);
    return static_cast<std::uint32_t>(t.source.size() - 1U);
  }

  void triplet(std::uint32_t first, std::uint32_t second)
  {
    p.first.push_back(first);
    p.second.push_back(second);
  }

  /// A track from (0, 0, \a zVertex) at azimuth \a phi, with cot theta
  /// \a cotTheta and transverse radius of curvature \a radius [cm] (bending
  /// by \a charge), in frame \a frame; z measured with kSigmaZ. \a offset
  /// shifts its points sideways [cm], away from the beam axis.
  void track(double zVertex, double phi, double cotTheta, double radius, std::int32_t charge, std::int64_t frame, double offset = 0., double kink = 0.)
  {
    boost::random::normal_distribution<double> noise{0., 1.};
    std::array<std::uint32_t, 3> rows{};
    for (std::uint32_t layer = 0; layer < kRadii.size(); ++layer) {
      const double r = kRadii[layer];
      const double half = std::asin(r / (2. * radius));
      const double angle = phi + (charge * half);
      const double s = 2. * radius * half;
      const double z = zVertex + (s * cotTheta) + (layer == 2U ? kink : 0.) + (mNoiseZ * noise(mRandom));
      rows[layer] = point((r * std::cos(angle)) - (offset * std::sin(phi)), (r * std::sin(angle)) + (offset * std::cos(phi)), z, frameTime(frame));
    }
    triplet(tracklet(rows[0], rows[1]), tracklet(rows[1], rows[2]));
  }

  /// \a count tracks from \a zVertex in \a frame, spread in azimuth and dip.
  void vertex(double zVertex, std::uint32_t count, std::int64_t frame)
  {
    const boost::random::uniform_real_distribution<double> phi{0., kTwoPi<double>};
    const boost::random::uniform_real_distribution<double> cot{-1.2, 1.2};
    const boost::random::uniform_real_distribution<double> radius{300., 1500.};
    for (std::uint32_t i = 0; i < count; ++i) {
      track(zVertex, phi(mRandom), cot(mRandom), radius(mRandom), (i % 2U) == 0U ? 1 : -1, frame);
    }
  }

  /// \a count triplets of unrelated points in \a frame.
  void noise(std::uint32_t count, std::int64_t frame)
  {
    const boost::random::uniform_real_distribution<double> phi{0., kTwoPi<double>};
    const boost::random::uniform_real_distribution<double> z{-15., 15.};
    for (std::uint32_t i = 0; i < count; ++i) {
      std::array<std::uint32_t, 3> rows{};
      for (std::uint32_t layer = 0; layer < kRadii.size(); ++layer) {
        const double angle = phi(mRandom);
        rows[layer] = point(kRadii[layer] * std::cos(angle), kRadii[layer] * std::sin(angle), z(mRandom), frameTime(frame));
      }
      triplet(tracklet(rows[0], rows[1]), tracklet(rows[1], rows[2]));
    }
  }

  /// Move every point by (\a dx, \a dy): the tracks then come from a beam
  /// point off the axis the columns are about.
  void shift(double dx, double dy)
  {
    for (std::size_t i = 0; i < m.x.size(); ++i) {
      const double x = static_cast<double>(m.x[i]) + dx;
      const double y = static_cast<double>(m.y[i]) + dy;
      m.x[i] = static_cast<Scalar>(x);
      m.y[i] = static_cast<Scalar>(y);
      m.r[i] = static_cast<Scalar>(std::hypot(x, y));
    }
  }

  static TimeEstPS frameTime(std::int64_t frame) { return frameBox(frame * kFrameBC, (frame + 1) * kFrameBC, 0); }

  [[nodiscard]] SeedingVertexerResult find(const SeedingVertexerSettings& settings, detail::TaskArena* arena = nullptr) const { return SeedingVertexer{settings, VertexConstraint{}}.find(m, t, p, static_cast<std::uint32_t>(p.first.size()), arena, true, LineErrors{}); }

  Measurements m;
  Tracklets t;
  Triplets p;

 private:
  boost::random::mt19937_64 mRandom;
  double mNoiseZ = kSigmaZ; ///< the z noise's standard deviation [cm]
};

bool sameVertices(const SeedingVertexerResult& a, const SeedingVertexerResult& b)
{
  if (a.vertices.size() != b.vertices.size() || a.contributors != b.contributors) {
    return false;
  }
  // Bit for bit: every field widened to double exactly, then its bits.
  const auto same = [](auto x, auto y) { return sameBits(static_cast<double>(x), static_cast<double>(y)); };
  for (std::size_t v = 0; v < a.vertices.size(); ++v) {
    const auto& x = a.vertices[v];
    const auto& y = b.vertices[v];
    if (x.timePS != y.timePS || x.widthPS != y.widthPS || !same(x.z, y.z) || !same(x.varZ, y.varZ) || !same(x.varTransverse, y.varTransverse)) {
      return false;
    }
  }
  return true;
}

} // namespace

BOOST_AUTO_TEST_CASE(EmptyTimeframe)
{
  const Event event;
  const auto result = event.find({});
  BOOST_TEST(result.vertices.empty());
  BOOST_TEST(result.candidates == 0U);
}

BOOST_AUTO_TEST_CASE(TwoVerticesFarApartInOneFrame)
{
  Event event;
  event.vertex(-3.2, 60U, 7);
  event.vertex(1.8, 40U, 7);
  const auto result = event.find({});
  BOOST_TEST_REQUIRE(result.vertices.size() == 2U);
  BOOST_TEST(std::abs(result.vertices[0].z - -3.2F) < 1.e-3F);
  BOOST_TEST(std::abs(result.vertices[1].z - 1.8F) < 1.e-3F);
  // The chi2 cut takes the tail of the z noise, a few in a hundred; every
  // candidate left belongs to one of the two.
  BOOST_TEST(result.contributors[0] + result.contributors[1] == result.candidates);
  BOOST_TEST(result.contributors[0] >= 54U);
  BOOST_TEST(result.contributors[1] >= 36U);
  // The vertex's box spans its triplets', here all in frame 7.
  BOOST_TEST(result.vertices[0].timePS == Event::frameTime(7).start);
  BOOST_TEST(result.vertices[0].widthPS == Event::frameTime(7).width);
  // Its z error is the mean's from the core's spread, no floor:
  // a few micrometres for sixty candidates.
  BOOST_TEST(result.vertices[0].varZ > 0.F);
  BOOST_TEST(std::sqrt(result.vertices[0].varZ) < 1.e-3F);
  BOOST_TEST(result.rounds == 3U);
}

BOOST_AUTO_TEST_CASE(CloseVerticesMergeWithinTheClaim)
{
  Event event;
  event.vertex(0.50, 60U, 3);
  event.vertex(0.60, 30U, 3);
  SeedingVertexerSettings settings;
  // 1 mm apart: the 2 mm claim takes both.
  const auto merged = event.find(settings);
  BOOST_TEST_REQUIRE(merged.vertices.size() == 1U);
  BOOST_TEST(merged.contributors[0] == merged.candidates);
  // A 500 um claim separates them.
  settings.claimUM = 500;
  const auto separate = event.find(settings);
  BOOST_TEST_REQUIRE(separate.vertices.size() == 2U);
  BOOST_TEST(std::abs(separate.vertices[0].z - 0.50F) < 1.e-3F);
  BOOST_TEST(std::abs(separate.vertices[1].z - 0.60F) < 1.e-3F);
}

BOOST_AUTO_TEST_CASE(FramesStaySeparateAndInTimeOrder)
{
  Event event;
  event.vertex(2.0, 20U, 9);
  event.vertex(2.0, 20U, 5);
  const auto result = event.find({});
  BOOST_TEST_REQUIRE(result.vertices.size() == 2U);
  BOOST_TEST(result.vertices[0].timePS == Event::frameTime(5).start);
  BOOST_TEST(result.vertices[1].timePS == Event::frameTime(9).start);
}

/// A vertex found in a later frame whose box starts earlier (a margin into
/// the frame before) goes first; at the same time the more contributors,
/// then the smaller z variance; the counts move with their vertices.
BOOST_AUTO_TEST_CASE(TheListIsOrderedByTimeThenQuality)
{
  SeedingVertexerResult found;
  found.vertices = {{.timePS = 2000U, .z = 1.F, .varZ = 1.F},
                    {.timePS = 1000U, .z = 2.F, .varZ = 4.F},
                    {.timePS = 1000U, .z = 3.F, .varZ = 2.F},
                    {.timePS = 1000U, .z = 4.F, .varZ = 1.F}};
  found.contributors = {9U, 6U, 8U, 6U};
  const auto placeOf = orderVertices(found);
  const std::vector<float> z{3.F, 4.F, 2.F, 1.F};
  const std::vector<std::uint32_t> contributors{8U, 6U, 6U, 9U};
  const std::vector<std::int32_t> places{3, 2, 0, 1};
  for (std::size_t place = 0; place < z.size(); ++place) {
    BOOST_TEST(found.vertices[place].z == z[place]);
  }
  BOOST_TEST(found.contributors == contributors, boost::test_tools::per_element());
  BOOST_TEST(placeOf == places, boost::test_tools::per_element());
}

BOOST_AUTO_TEST_CASE(TheContributorFloor)
{
  const std::uint32_t floor = SeedingVertexerSettings{}.minContributors;
  auto below = Event::noiseFree();
  below.vertex(1.0, floor - 1U, 1);
  BOOST_TEST(below.find({}).vertices.empty());
  auto at = Event::noiseFree();
  at.vertex(1.0, floor, 1);
  BOOST_TEST(at.find({}).vertices.size() == 1U);
}

/// A peak's sidebands count every candidate of its frame, the claimed ones
/// too: two candidates just beyond a dense vertex's claim, beside candidates
/// that vertex claimed, are no peak, while two far from it in the same frame
/// are one -- at the same minimum everywhere.
BOOST_AUTO_TEST_CASE(TheSidebandsCountTheClaimedCandidates)
{
  auto event = Event::noiseFree();
  event.vertex(0.0, 40U, 3);
  event.vertex(0.04, 6U, 3); // within the dense vertex's claim: claimed by it
  event.vertex(0.25, 2U, 3); // beyond the claim, its sideband on the six
  event.vertex(-6.0, 2U, 3);
  const auto result = event.find({.minContributors = 2U});
  BOOST_TEST_REQUIRE(result.vertices.size() == 2U);
  BOOST_TEST(std::abs(result.vertices[0].z + 6.F) < 0.05F);
  BOOST_TEST(result.contributors[0] == 2U);
  BOOST_TEST(std::abs(result.vertices[1].z) < 0.05F);
}

/// A vertex whose claimed candidates do not agree in z within their own
/// errors is not listed with maxZChi2Ndf: two candidates 120 um apart in one
/// window, each measured to a few um, make a peak but no vertex; three from
/// one point in the same frame make one.
/// A claim narrower than half the window: the window over two clumps 800 um
/// apart has its centre 400 um from each, beyond a 200 um claim. The claim
/// holds at least the window (`claimHalfWidth`), so the round claims both
/// and the rounds end.
BOOST_AUTO_TEST_CASE(TheClaimHoldsTheWindow)
{
  Event event;
  event.vertex(0.0, 3U, 3);
  event.vertex(0.08, 3U, 3);
  const auto result = event.find({.windowUM = 1000, .claimUM = 200, .minContributors = 2U});
  BOOST_TEST_REQUIRE(result.vertices.size() == 1U);
  BOOST_TEST(result.contributors[0] == result.candidates);
  BOOST_TEST(result.rounds == 2U);
}

/// Two collisions 1 mm apart inside one 2 mm claim: the larger one's round
/// finds the smaller one's candidates disagreeing about its centre, claims
/// and owns within its window only (`roundClaim`), and the smaller one makes
/// its own vertex in the next round. Without the z test they merge into one
/// vertex.
BOOST_AUTO_TEST_CASE(ACollisionInsideADisagreeingClaimKeepsItsVertex)
{
  Event event;
  event.vertex(0.50, 60U, 3);
  event.vertex(0.60, 30U, 3);
  BOOST_TEST(event.find({}).vertices.size() == 1U);
  const auto result = event.find({.maxZChi2Ndf = 5.F});
  BOOST_TEST_REQUIRE(result.vertices.size() == 2U);
  BOOST_TEST(std::abs(result.vertices[0].z - 0.50F) < 1.e-3F);
  BOOST_TEST(std::abs(result.vertices[1].z - 0.60F) < 1.e-3F);
  BOOST_TEST(result.contributors[0] + result.contributors[1] == result.candidates);
}

BOOST_AUTO_TEST_CASE(AVertexOfDisagreeingCandidatesIsNotListed)
{
  auto event = Event::noiseFree();
  event.vertex(0.0, 1U, 3);
  event.vertex(0.012, 1U, 3);
  event.vertex(3.0, 3U, 3);
  BOOST_TEST(event.find({.minContributors = 2U}).vertices.size() == 2U);
  const auto result = event.find({.minContributors = 2U, .maxZChi2Ndf = 5.F});
  BOOST_TEST_REQUIRE(result.vertices.size() == 1U);
  BOOST_TEST(std::abs(result.vertices[0].z - 3.F) < 0.05F);
}

/// With maxMedianDcaUM a vertex is listed only if fewer than half its claimed
/// candidates pass the axis beyond the scale: two tracks from one point, one
/// of them 500 um beside the axis, make a peak but no vertex; four from the
/// axis, one of them 500 um beside it, make one.
BOOST_AUTO_TEST_CASE(AVertexOfDisplacedCandidatesIsNotListed)
{
  auto event = Event::noiseFree();
  event.track(1.0, 0.3, 0.4, 800., 1, 3, 0.05);
  event.track(1.0, 2.5, -0.6, 900., -1, 3);
  event.vertex(3.0, 3U, 3);
  event.track(3.0, 4.0, 0.2, 700., 1, 3, 0.05);
  const SeedingVertexerSettings open{.dcaNSigma = 0.F, .minContributors = 2U};
  BOOST_TEST(event.find(open).vertices.size() == 2U);
  auto settings = open;
  settings.maxMedianDcaUM = 200;
  const auto result = event.find(settings);
  BOOST_TEST_REQUIRE(result.vertices.size() == 1U);
  BOOST_TEST(std::abs(result.vertices[0].z - 3.F) < 0.05F);
  BOOST_TEST(result.contributors[0] == 4U);
}

/// With weightNSigma a candidate counts the share of its own error interval
/// the window covers: at a interval far wider than the window three tracks
/// from one point count a fraction of one and make no peak; each counting
/// one, they make it.
BOOST_AUTO_TEST_CASE(AWeightedCountNeedsThePrecisionOfItsCandidates)
{
  auto event = Event::noiseFree();
  event.vertex(1.0, 3U, 3);
  BOOST_TEST(event.find({.minContributors = 2U}).vertices.size() == 1U);
  BOOST_TEST(event.find({.minContributors = 2U, .weightNSigma = 1000.F}).vertices.empty());
}

/// A dense collision's measurements recombined into triplets that point
/// elsewhere make no vertex: the dense vertex owns the measurements of its
/// frame's triplets within its claim, and the free candidates with one are
/// dropped. A small collision beside it, on measurements of
/// its own, keeps its vertex.
BOOST_AUTO_TEST_CASE(AVertexOwnsItsMeasurements)
{
  auto event = Event::noiseFree();
  event.vertex(-2.0, 80U, 4);
  // Twelve fakes at z = 3 cm: each a dense track's innermost measurement
  // with two new points on its transverse path, on a line to z = 3 cm.
  const auto denseTriplets = static_cast<std::uint32_t>(event.p.first.size());
  for (std::uint32_t i = 0; i < 12U; ++i) {
    const auto a = event.t.source[event.p.first[i]];
    const auto b = event.t.target[event.p.first[i]];
    const auto c = event.t.target[event.p.second[i]];
    const double slope = (static_cast<double>(event.m.z[a]) - 3.) / static_cast<double>(event.m.r[a]);
    const auto box = Event::frameTime(4);
    const auto fakeB = event.point(event.m.x[b], event.m.y[b], 3. + (slope * static_cast<double>(event.m.r[b])), box);
    const auto fakeC = event.point(event.m.x[c], event.m.y[c], 3. + (slope * static_cast<double>(event.m.r[c])) + 2.e-4, box);
    event.triplet(event.tracklet(a, fakeB), event.tracklet(fakeB, fakeC));
  }
  event.vertex(6.0, 8U, 4);
  const auto result = event.find({});
  BOOST_TEST_REQUIRE(result.vertices.size() == 2U);
  BOOST_TEST(std::abs(result.vertices[0].z - -2.0F) < 1.e-3F);
  BOOST_TEST(std::abs(result.vertices[1].z - 6.0F) < 1.e-3F);
  BOOST_TEST(result.contributors[1] == 8U);
  // Every fake is free: kept by the deduplication or not, none claimed.
  for (std::uint32_t t = denseTriplets; t < denseTriplets + 12U; ++t) {
    BOOST_TEST(result.tripletVertex[t] < 0);
  }
}

BOOST_AUTO_TEST_CASE(TheCuts)
{
  auto event = Event::noiseFree();
  event.track(1.0, 0.3, 0.5, 800., 1, 2, 0.1);      // 1 mm from the axis
  event.track(1.0, 1.3, 0.5, 800., 1, 2, 0., 0.05); // a kink of 500 um in z
  event.track(1.0, 2.3, 0.5, 800., 1, 2);
  const auto result = event.find({});
  BOOST_TEST(result.accepted == 1U);
  BOOST_TEST(result.candidates == 1U);
  BOOST_TEST(result.tripletVertex[0] == SeedingVertexerResult::kNone);
  BOOST_TEST(result.tripletVertex[1] == SeedingVertexerResult::kNone);
  BOOST_TEST(result.tripletVertex[2] == SeedingVertexerResult::kFree);
}

BOOST_AUTO_TEST_CASE(OneTrackletSharedByManyTripletsCountsOnce)
{
  // One tracklet 0 -> 1 pointing at z = 4, with 12 third points along its
  // line: 12 triplets, nearly one z -- one candidate once they are made
  // cluster-disjoint, so no vertex.
  Event event;
  const auto a = event.point(2.34, 0., 4. + (2.34 * 0.5), Event::frameTime(4));
  const auto b = event.point(3.15, 0., 4. + (3.15 * 0.5), Event::frameTime(4));
  const auto shared = event.tracklet(a, b);
  for (std::int32_t i = 0; i < 12; ++i) {
    const double angle = 1.e-4 * i;
    const auto c = event.point(3.93 * std::cos(angle), 3.93 * std::sin(angle), 4. + (3.93 * 0.5) + (2.e-4 * i), Event::frameTime(4));
    event.triplet(shared, event.tracklet(b, c));
  }
  SeedingVertexerSettings settings;
  settings.maxChi2RZ = 0.;
  settings.dcaNSigma = 0.;
  const auto result = event.find(settings);
  BOOST_TEST(result.accepted == 12U);
  BOOST_TEST(result.candidates == 1U);
  BOOST_TEST(result.vertices.empty());
}

/// A particle with two clusters on a layer, where sensors overlap, makes two
/// triplets; it counts once, through the better-fitting one.
BOOST_AUTO_TEST_CASE(AParticleWithTwoTripletsCountsOnce)
{
  Event event;
  constexpr std::int32_t kTracks = 8;
  for (std::int32_t i = 0; i < kTracks; ++i) {
    const double phi = 0.7 * i;
    const auto at = [&](double r, double dz) { return event.point(r * std::cos(phi), r * std::sin(phi), 1. + (0.5 * r) + dz, Event::frameTime(2)); };
    const auto a = at(2.34, 0.);
    const auto b = at(3.15, 0.);
    const auto bOverlap = at(3.16, 4.e-4);
    const auto c = at(3.93, 0.);
    event.triplet(event.tracklet(a, b), event.tracklet(b, c));
    event.triplet(event.tracklet(a, bOverlap), event.tracklet(bOverlap, c));
  }
  const auto result = event.find({});
  BOOST_TEST(result.accepted == 2U * kTracks);
  BOOST_TEST(result.candidates == static_cast<std::uint32_t>(kTracks));
  BOOST_REQUIRE(result.vertices.size() == 1U);
  BOOST_TEST(result.contributors[0] == static_cast<std::uint32_t>(kTracks));
  BOOST_TEST(std::abs(result.vertices[0].z - 1.F) < 1.e-4F);
}

BOOST_AUTO_TEST_CASE(NoiseMakesNoVertex)
{
  Event event{7U};
  event.noise(3000U, 1);
  event.vertex(-6.0, 200U, 1);
  const auto result = event.find({});
  BOOST_TEST_REQUIRE(result.vertices.size() == 1U);
  BOOST_TEST(std::abs(result.vertices[0].z - -6.0F) < 1.e-3F);
}

BOOST_AUTO_TEST_CASE(TheListDoesNotDependOnThreadsOrOrder)
{
  Event event{11U};
  for (std::int64_t frame = 1; frame < 40; frame += 2) {
    event.vertex(-10. + (0.5 * static_cast<double>(frame)), 30U + static_cast<std::uint32_t>(frame), frame);
    event.vertex(4. - (0.3 * static_cast<double>(frame)), 12U, frame);
    event.noise(400U, frame);
  }
  const auto serial = event.find({});
  BOOST_TEST(serial.vertices.size() >= 40U);
  for (const std::int32_t threads : {1, 4, 16}) {
    detail::TaskArena arena{threads};
    const auto parallel = event.find({}, &arena);
    BOOST_TEST(sameVertices(serial, parallel));
    BOOST_TEST(serial.tripletVertex == parallel.tripletVertex);
  }
  // The triplets in reverse: the same vertices, the claims carried along.
  Event reversed = event;
  std::ranges::reverse(reversed.p.first);
  std::ranges::reverse(reversed.p.second);
  const auto backwards = reversed.find({});
  BOOST_TEST(sameVertices(serial, backwards));
  auto claims = backwards.tripletVertex;
  std::ranges::reverse(claims);
  BOOST_TEST(claims == serial.tripletVertex);
}

} // namespace o2::gtrk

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

#include "GenericTracking/Vertexing/PrimaryVertex.h"

#include "GenericTracking/Base/DenseSolve.h"
#include "GenericTracking/Tracking/MathUtils.h"
#include "GenericTracking/Tracking/Parallel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <numbers>
#include <numeric>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace o2::gtrk
{
namespace
{

using namespace primary_vertex;

/// No vertex, or no owner.
constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();

/// The finder's tracks are fewer than this (`findPrimaryVertices`).
constexpr std::uint32_t kMaxTracks = kNone / 4U;

/// The units of a bunch crossing's vote (`bestSupportedBC`) per 1/cm^2 of
/// weight, a numerical tolerance: votes are summed as integers, so that ties
/// are exact, and two crossings whose support differs by less than 1/256
/// cm^-2 -- 1e-5 of the vote of one track that resolves a 0.05 cm seed bin
/// (400 cm^-2) -- tie, the seed's crossing kept. A track's weight is at most
/// 1 / seedSigmaFloorCM^2; the floor must keep the sum of every track's
/// within 63 bits (`makeCuts`). In double, as the weights it scales.
constexpr double kVoteUnits = 1 << 8;

/// The beam line in the finder's float arithmetic: its position and its
/// transverse widths [cm].
struct Beam {
  Scalar x = 0.F;
  Scalar y = 0.F;
  Scalar sigmaX = 0.F;
  Scalar sigmaY = 0.F;
};

/// A candidate's fit in PVertexer's straight-line model: what seeding,
/// suppression, assignment and the time splits work on.
struct TukeyFit {
  Vec3F position{};
  Scalar covariance[6]{}; ///< xx, yx, yy, zx, zy, zz [cm^2]
  TimeEstPS time;         ///< intersection of the contributors' boxes, each with room above for an early collision, containing a nominal BC, ps from TF start
  Scalar chi2 = 0.F;      ///< sum of the contributors' Tukey-weighted spatial chi2
  Scalar weight = 0.F;    ///< sum of the contributors' Tukey weights
  std::uint32_t contributors = 0;
  std::uint32_t bc = 0; ///< nominal BC from the TF start, chosen by the first spatial fit
};

/// A candidate's fine time from its tracks' TOF times. With fewer than two
/// supporting times it has none.
struct VertexTime {
  // In double: a time in ps from the timeframe's start, beyond a float's 24
  // bits, and its error, formed beside it.
  double timePS = 0.;
  double sigmaPS = 0.; ///< estimated standard error from the supporting track likelihoods
  std::uint32_t contributors = 0;

  [[nodiscard]] bool valid() const { return contributors >= 2U; }
};

/// PVertexer's local straight-line model, evaluated in the perigee frame.
/// Express z around the seed to keep the information sums centred.
struct Residual {
  // NOLINTBEGIN(cppcoreguidelines-use-default-member-init,modernize-use-default-member-init): initialised from the constructor's arguments
  Scalar a[2][3];
  Scalar measurement[2];
  // NOLINTEND(cppcoreguidelines-use-default-member-init,modernize-use-default-member-init)
  Scalar yy, yz, zz;

  Residual(const PrimaryVertexTrack& track, Scalar seedZ)
    : a{{-track.sinPhi, track.cosPhi, 0.F}, {-track.cosPhi * track.cotTheta, -track.sinPhi * track.cotTheta, 1.F}},
      measurement{track.d0, track.z - seedZ}
  {
    const Scalar determinant = track.varianceD * track.varianceZ - track.covarianceDZ * track.covarianceDZ;
    yy = track.varianceZ / determinant;
    yz = -track.covarianceDZ / determinant;
    zz = track.varianceD / determinant;
  }

  [[nodiscard]] Scalar chi2(const Vec3F& point) const
  {
    const Scalar dy = measurement[0] - (a[0][0] * point[0] + a[0][1] * point[1]);
    const Scalar dz = measurement[1] - (a[1][0] * point[0] + a[1][1] * point[1] + point[2]);
    return dy * (yy * dy + yz * dz) + dz * (yz * dy + zz * dz);
  }
};

[[nodiscard]] Scalar tukeyWeight(Scalar chi2, Scalar cutoff)
{
  if (!(chi2 >= 0.F) || !(chi2 < cutoff)) {
    return 0.F;
  }
  const Scalar weight = 1.F - chi2 / cutoff;
  return weight * weight;
}

/// The fit is a reduction of independent track contributions followed by one
/// 3x3 solve per vertex. The prior constrains x and y.
struct FitSums {
  Scalar matrix[6]{};
  Scalar rhs[3]{};

  void add(const Residual& residual, Scalar weight)
  {
    for (std::uint32_t row = 0; row < 3; ++row) {
      const auto ay = weight * (residual.yy * residual.a[0][row] + residual.yz * residual.a[1][row]);
      const auto az = weight * (residual.yz * residual.a[0][row] + residual.zz * residual.a[1][row]);
      rhs[row] += ay * residual.measurement[0] + az * residual.measurement[1];
      for (std::uint32_t column = 0; column <= row; ++column) {
        matrix[covIndex(row, column)] += ay * residual.a[0][column] + az * residual.a[1][column];
      }
    }
  }

  [[nodiscard]] bool solve(const Beam& beam, Vec3F& point, Scalar* covariance = nullptr)
  {
    matrix[0] += 1.F / (beam.sigmaX * beam.sigmaX);
    matrix[2] += 1.F / (beam.sigmaY * beam.sigmaY);
    const dense::PackedView<Scalar> factor{matrix};
    if (!dense::choleskyFactor(factor, 3)) {
      return false;
    }
    dense::choleskySolve(factor, 3, rhs);
    if (covariance != nullptr) {
      dense::choleskyInverse(factor, 3, dense::PackedView<Scalar>{covariance});
    }
    point = {rhs[0], rhs[1], rhs[2]};
    return isFiniteOf(point[0]) && isFiniteOf(point[1]) && isFiniteOf(point[2]) &&
           (covariance == nullptr || (isFiniteOf(covariance[5]) && covariance[5] > 0.F));
  }
};

/// The settings (`PrimaryVertexSettings`) in the forms the finder's tests
/// take them, with what the conditions give: the TOF hit's resolution.
struct Cuts {
  Scalar tukeyChi2 = 0.F; ///< Tukey's cutoff on a two-component residual's chi2
  Scalar seedBinCM = 0.F;
  Scalar seedVarianceFloorCM2 = 0.F; ///< `seedSigmaFloorCM` squared
  Scalar fitWindowCM = 0.F;
  /// A peak must hold, beyond the tracks it shares with either time
  /// neighbour, at least the weight of one track that resolves a seed bin:
  /// tracks of millimetre z resolution do not locate a vertex [1/cm^2];
  /// double, as the seeder's sums it bounds (`makeSeeds`).
  double minSeedExcess = 0.;
  std::span<const Scalar> fitScales;
  std::uint32_t assignedStart = 0; ///< the first fit pass at the final cutoff
  Scalar duplicateNSigma = 0.F;
  Scalar duplicateSharedFraction = 0.F;

  // In double, as the times they bound: ps from the timeframe's start,
  // beyond a float's 24 bits.
  double hitSigmaPS = 0.;        ///< a TOF hit's resolution
  std::uint32_t densityBins = 0; ///< the time density's bins in one BC
  double binWidthPS = 0.;        ///< and their width
  double peakSeparationPS = 0.;  ///< `timePeakSeparationNSigma` hit resolutions
  double anchorMaxSigmaPS = 0.;  ///< `timeAnchorMaxSigma` hit resolutions
  double compatibleNSigma = 0.;  ///< `timeCompatibleNSigma`
  double timeBackground = 0.;    ///< exp(-n^2 / 2), n `timeOutlierNSigma`
  double valleyFraction = 0.;    ///< `timeValleyFraction`
  double modeLogLikelihood = 0.; ///< ln `timeModeLikelihoodRatio`
  std::uint32_t minTimeAnchors = 0;
  std::uint32_t timeAnchorShare = 0;
};

struct Endpoint {
  std::int32_t bin;
  std::uint32_t bc;
  std::uint32_t track;
  bool begin;
};

/// Half-bin index of a z; seed bin b of either grid covers half-bins b and b+1.
std::int32_t halfBinOf(Scalar z, Scalar seedBinCM) { return static_cast<std::int32_t>(std::floor(2.F * z / seedBinCM)); }

struct Seed {
  Scalar z = 0.F;
  std::uint32_t time = 0U;
  std::int32_t bin = 0;
  std::uint32_t tracks = 0;
  double weight = 0.;
  double plateau = 0.;
};

/// A z bin's support over one interval of bunch crossings. In double: the
/// sweep adds and takes off every track's weight (up to 1 / seedSigmaFloorCM^2
/// each) along a bin, and the peak tests compare and subtract what is left; a
/// float running sum would not come back to its plateau.
struct BinVote {
  std::int32_t bin;
  std::uint32_t bc;
  std::int32_t count;
  double weight;
  double weightedZ;
  double sharedWithPrevious;
};

/// Sweep sparse z bins in both grids, offset by half a bin. The box votes
/// for the nominal bunch crossings it contains. Its first and past-last BC
/// are the two sparse events, even for boxes that cover many crossings.
BoundedVector<Seed> makeSeeds(std::span<const PrimaryVertexTrack> tracks, std::span<const std::uint32_t> selected, const Cuts& cuts, std::ostream* density,
                              detail::TaskArena& arena, std::pmr::memory_resource& pool)
{
  // Each track's four endpoints in its own slots; a box without a crossing
  // leaves them past every bin (the finder's bins stay below a quarter of
  // the range). Bin, BC and track identify an endpoint, so the order is one.
  constexpr std::int32_t kPastBins = std::numeric_limits<std::int32_t>::max();
  const auto slotCount = static_cast<std::uint32_t>(4U * selected.size());
  BoundedVector<Endpoint> slots(slotCount, Endpoint{.bin = kPastBins, .bc = 0U, .track = 0U, .begin = false}, &pool);
  BoundedVector<std::uint32_t> order(slotCount, 0U, &pool);
  detail::parallelFor(arena, 0, selected.size(), 256, [&](auto first, auto last) {
    for (auto k = first; k < last; ++k) {
      const auto index = selected[k];
      std::iota(order.begin() + static_cast<std::ptrdiff_t>(4U * k), order.begin() + static_cast<std::ptrdiff_t>(4U * k + 4U), static_cast<std::uint32_t>(4U * k));
      const auto& track = tracks[index];
      const auto firstBC = static_cast<std::uint32_t>(bcOfPS(track.time.lower()));
      const auto endBC = static_cast<std::uint32_t>(bcOfPS(track.time.upper()));
      if (firstBC >= endBC) {
        continue;
      }
      const std::int32_t bin = halfBinOf(track.z, cuts.seedBinCM);
      auto slot = static_cast<std::uint32_t>(4U * k);
      for (const std::int32_t shiftedBin : {bin & ~1, bin % 2 == 0 ? bin - 1 : bin}) {
        slots[slot++] = {shiftedBin, firstBC, index, true};
        slots[slot++] = {shiftedBin, endBC, index, false};
      }
    }
  });
  detail::parallelSort(arena, order, [&](std::uint32_t a, std::uint32_t b) {
    return std::tie(slots[a].bin, slots[a].bc, slots[a].track) < std::tie(slots[b].bin, slots[b].bc, slots[b].track);
  });
  const auto used = static_cast<std::uint32_t>(std::ranges::partition_point(order, [&](std::uint32_t i) { return slots[i].bin != kPastBins; }) - order.begin());
  BoundedVector<Endpoint> endpoints(used, Endpoint{}, &pool);
  detail::parallelFor(arena, 0, used, 4096, [&](auto first, auto last) {
    for (auto k = first; k < last; ++k) {
      endpoints[k] = slots[order[k]];
    }
  });

  BoundedVector<BinVote> votes(&pool);
  std::int32_t count = 0;
  double weight = 0.;
  double weightedZ = 0.;
  for (auto it = endpoints.begin(); it != endpoints.end();) {
    const auto bin = it->bin;
    const auto bc = it->bc;
    double shared = weight;
    while (it != endpoints.end() && it->bin == bin && it->bc == bc) {
      const auto& track = tracks[it->track];
      const double w = (it->begin ? 1. : -1.) / static_cast<double>(track.varianceZ + cuts.seedVarianceFloorCM2);
      count += it->begin ? 1 : -1;
      weight += w;
      shared += it->begin ? 0. : w;
      weightedZ += w * static_cast<double>(track.z);
      ++it;
    }
    if (count == 0) {
      weight = weightedZ = 0.;
    }
    votes.push_back({.bin = bin, .bc = bc, .count = count, .weight = weight, .weightedZ = weightedZ, .sharedWithPrevious = shared});
  }

  // Bins separated by two are neighbours on the same z grid. Read their
  // support at the candidate BC, irrespective of their time endpoints.
  const auto weightAt = [&](std::int32_t bin, std::uint32_t bc) {
    const auto key = std::make_pair(bin, bc);
    const auto vote = std::ranges::upper_bound(votes, key, std::less{}, [](const BinVote& v) { return std::make_pair(v.bin, v.bc); });
    return vote != votes.begin() && std::prev(vote)->bin == bin ? std::prev(vote)->weight : 0.;
  };
  BoundedVector<Seed> seeds(&pool);
  for (std::uint32_t i = 0; i + 1U < votes.size(); ++i) {
    const auto& vote = votes[i];
    const auto& next = votes[i + 1];
    if (next.bin != vote.bin || vote.count == 0) {
      continue;
    }
    // A change of time interval can replace the population of a z bin.
    // Compare adjacent heights only where most of this peak's weight, more
    // than half, is shared.
    const bool higherTimeNeighbour = (next.weight > vote.weight && next.sharedWithPrevious > 0.5 * vote.weight) ||
                                     (i > 0 && votes[i - 1].bin == vote.bin && votes[i - 1].weight > vote.weight && vote.sharedWithPrevious > 0.5 * vote.weight);
    const auto peakBC = vote.bc + (next.bc - vote.bc - 1U) / 2U;
    // The plateau is the part of the peak's weight that continues into a time
    // neighbour: tracks whose boxes extend beyond this interval.
    const auto plateau = std::max(i > 0 && votes[i - 1].bin == vote.bin ? vote.sharedWithPrevious : 0., next.sharedWithPrevious);
    const bool peak = std::cmp_greater_equal(vote.count, kMinContributors) && !higherTimeNeighbour && vote.weight - plateau >= cuts.minSeedExcess &&
                      weightAt(vote.bin - 2, peakBC) <= vote.weight && weightAt(vote.bin + 2, peakBC) <= vote.weight;
    if (peak) {
      seeds.push_back({.z = static_cast<Scalar>(vote.weightedZ / vote.weight), .time = static_cast<std::uint32_t>(psOfBC(peakBC)), .bin = vote.bin, .tracks = static_cast<std::uint32_t>(vote.count), .weight = vote.weight, .plateau = plateau});
    }
    if (density != nullptr) {
      *density << vote.bin << ',' << cuts.seedBinCM / 2.F << ',' << vote.bc << ',' << next.bc << ',' << vote.count << ',' << vote.weight << ',';
      if (peak) {
        *density << peakBC << ',' << seeds.back().z;
      } else {
        *density << ',';
      }
      *density << '\n';
    }
  }
  return seeds;
}

struct Candidate {
  Seed seed{};
  Vec3F point{}; ///< relative to the beam and the seed z
  TukeyFit vertex{};
  VertexTime time{};
  /// A time split's side: the time its tracks were split about [ps from the
  /// timeframe's start; double: beyond a float's 24 bits]; NaN otherwise.
  double timeSeedPS = std::numeric_limits<double>::quiet_NaN();
  bool kept = false;
  std::uint32_t seedTracksHeld = 0; ///< seed tracks among the first fit's contributors
  std::uint32_t round = 0;          ///< the peeling round that seeded it
  std::uint32_t parent = kNone;     ///< the candidate a time split came from
};

bool inSeedBin(const PrimaryVertexTrack& track, const Seed& seed, Scalar seedBinCM)
{
  const auto halfBin = halfBinOf(track.z, seedBinCM);
  return (halfBin == seed.bin || halfBin == seed.bin + 1) && track.time.contains(seed.time);
}

/// How a fit starts: from the seed's own tracks (the first fit of a seed),
/// from the candidate's point with wide weights, or from its point with the
/// final weights (tracks assigned to it, or the first fit's tracks gated at
/// another BC).
enum class FitStart : std::uint8_t { SeedTracks,
                                     Point,
                                     Assigned };

/// The first fit of a seed starts from the seed's own tracks, then sees a
/// fixed z-range of the sorted tracks; it is captured, and dropped, when it
/// ends holding fewer than half of the seed's tracks. Every fit enforces the
/// anchor time and recomputes the support at the final point.
void fit(std::span<const PrimaryVertexTrack> tracks, std::span<const std::uint32_t> indices,
         const Beam& beam, const Cuts& cuts, Candidate& candidate, FitStart start)
{
  const bool anchored = start == FitStart::SeedTracks;
  auto& vertex = candidate.vertex;
  auto& point = candidate.point;
  const auto seed = candidate.seed;
  vertex = {};
  if (anchored) {
    candidate.seedTracksHeld = 0;
  }
  const auto scales = cuts.fitScales;
  for (std::uint32_t step = start == FitStart::Assigned ? cuts.assignedStart : 0U; step < scales.size(); ++step) {
    FitSums sums;
    std::uint32_t used = 0;
    for (const auto index : indices) {
      const auto& track = tracks[index];
      if (!track.time.contains(seed.time) || (anchored && step == 0U && !inSeedBin(track, seed, cuts.seedBinCM))) {
        continue;
      }
      const Residual residual{track, seed.z};
      const auto weight = tukeyWeight(residual.chi2(point), cuts.tukeyChi2 * scales[step]);
      if (weight > 0.F) {
        sums.add(residual, weight);
        ++used;
      }
    }
    if (used < kMinContributors || !sums.solve(beam, point, vertex.covariance)) {
      return;
    }
  }

  vertex.time = {.start = 0U, .width = std::numeric_limits<std::uint32_t>::max()};
  for (const auto index : indices) {
    const auto& track = tracks[index];
    if (!track.time.contains(seed.time)) {
      continue;
    }
    const auto chi2 = Residual{track, seed.z}.chi2(point);
    const auto weight = tukeyWeight(chi2, cuts.tukeyChi2);
    if (weight > 0.F) {
      vertex.time += track.time;
      vertex.chi2 += weight * chi2;
      vertex.weight += weight;
      ++vertex.contributors;
      candidate.seedTracksHeld += anchored && inSeedBin(track, seed, cuts.seedBinCM) ? 1U : 0U;
    }
  }
  vertex.position = {beam.x + point[0], beam.y + point[1], seed.z + point[2]};
  vertex.bc = static_cast<std::uint32_t>(bcOfPS(seed.time));
  if (anchored && 2U * candidate.seedTracksHeld < seed.tracks) {
    vertex.contributors = 0;
  }
}

/// Whether the candidate's fit accepts the track in space. The two-component
/// chi2 is at least the longitudinal one alone, which rejects most tracks of
/// a window without the full residual.
bool acceptsInSpace(const PrimaryVertexTrack& track, const Candidate& candidate, Scalar tukeyChi2)
{
  const auto& point = candidate.point;
  const auto dz = track.z - candidate.seed.z - (point[2] - track.cotTheta * (track.cosPhi * point[0] + track.sinPhi * point[1]));
  return dz * dz < tukeyChi2 * track.varianceZ && tukeyWeight(Residual{track, candidate.seed.z}.chi2(point), tukeyChi2) > 0.F;
}

/// How far in z a vertex can be from a track whose chi2 to it is below the
/// cutoff: the chi2 is at least the longitudinal one, whose residual adds the
/// vertex's transverse offset from the beam projected along the track, at
/// most `transverse`.
Scalar reachOf(const PrimaryVertexTrack& track, Scalar transverse, Scalar tukeyChi2)
{
  return std::sqrt(tukeyChi2 * track.varianceZ) + std::abs(track.cotTheta) * transverse;
}

/// The nominal BC that the tracks the fit accepts in space support best: the
/// largest sum of the seeder's weights, times the Tukey weights, of the boxes
/// containing it, among the BCs the first fit's own tracks allow -- the
/// union of the boxes of the tracks it took, all holding the seed's BC: a
/// BC none of them holds is a neighbouring collision's, whose tracks close
/// in z would otherwise carry the candidate away. Only tracks resolving a
/// seed bin vote: precise tracks decide, not the wide ones a neighbour's fit
/// also accepts. Silicon boxes span many BCs alike, so the timed tracks
/// decide among BCs; on a tie the seed's BC stays. The weights are summed as
/// fixed point (`kVoteUnits`) so that ties are exact.
std::uint32_t bestSupportedBC(std::span<const PrimaryVertexTrack> tracks, std::span<const std::uint32_t> indices, const Candidate& candidate, const Cuts& cuts,
                              BoundedVector<std::pair<std::uint32_t, std::int64_t>>& edges)
{
  const auto seedBC = static_cast<std::uint32_t>(bcOfPS(candidate.seed.time));
  edges.clear();
  // The BCs the first fit's tracks allow: the boxes holding the seed's BC
  // that the fit weighs overlap there, so their union is one interval.
  auto allowedFirst = seedBC;
  auto allowedEnd = seedBC + 1U;
  for (const auto index : indices) {
    const auto& track = tracks[index];
    if (track.time.contains(candidate.seed.time) && tukeyWeight(Residual{track, candidate.seed.z}.chi2(candidate.point), cuts.tukeyChi2) > 0.F) {
      allowedFirst = std::min(allowedFirst, static_cast<std::uint32_t>(bcOfPS(track.time.lower())));
      allowedEnd = std::max(allowedEnd, static_cast<std::uint32_t>(bcOfPS(track.time.upper())));
    }
  }
  for (const auto index : indices) {
    const auto& track = tracks[index];
    if (track.varianceZ > cuts.seedBinCM * cuts.seedBinCM || !acceptsInSpace(track, candidate, cuts.tukeyChi2)) {
      continue;
    }
    const auto weight = tukeyWeight(Residual{track, candidate.seed.z}.chi2(candidate.point), cuts.tukeyChi2);
    const auto firstBC = static_cast<std::uint32_t>(bcOfPS(track.time.lower()));
    const auto endBC = static_cast<std::uint32_t>(bcOfPS(track.time.upper()));
    if (weight > 0.F && firstBC < endBC) {
      const auto units = std::llround(kVoteUnits * static_cast<double>(weight) / static_cast<double>(track.varianceZ + cuts.seedVarianceFloorCM2));
      edges.emplace_back(firstBC, units);
      edges.emplace_back(endBC, -units);
    }
  }
  std::ranges::sort(edges);
  std::int64_t sum = 0;
  std::int64_t best = 0;
  std::int64_t atSeed = 0;
  std::uint32_t bestBC = seedBC;
  for (std::uint32_t i = 0; i < edges.size();) {
    const auto bc = edges[i].first;
    for (; i < edges.size() && edges[i].first == bc; ++i) {
      sum += edges[i].second;
    }
    const auto end = i < edges.size() ? edges[i].first : bc;
    if (bc <= seedBC && seedBC < end) {
      atSeed = sum;
    }
    // The best BC of this stretch that the first fit's tracks allow.
    const auto allowed = std::max(bc, allowedFirst);
    if (sum > best && allowed < std::min(end == bc ? bc + 1U : end, allowedEnd)) {
      best = sum;
      bestBC = allowed;
    }
  }
  return atSeed >= best ? seedBC : bestBC;
}

/// The contributors of a candidate the other must share to make it a
/// duplicate (`PrimaryVertexSettings::duplicateSharedFraction`).
std::uint32_t requiredShared(std::uint32_t contributors, Scalar fraction) { return static_cast<std::uint32_t>(std::ceil(static_cast<double>(fraction) * contributors)); }

/// How many of the candidate's contributors are also accepted, in time and
/// in chi2, by the other candidate, counted up to \a required: the share
/// `duplicateSharedFraction` makes it a duplicate. The acceptance is wide,
/// so two collisions a few resolutions apart share many of their tracks.
std::uint32_t sharedSupport(std::span<const PrimaryVertexTrack> tracks, std::span<const std::uint32_t> indices, const Cuts& cuts,
                            const Candidate& candidate, const Candidate& other, std::uint32_t required)
{
  std::uint32_t shared = 0;
  for (const auto index : indices) {
    const auto& track = tracks[index];
    if (track.time.contains(candidate.seed.time) && track.time.contains(other.seed.time) &&
        acceptsInSpace(track, candidate, cuts.tukeyChi2) && acceptsInSpace(track, other, cuts.tukeyChi2) && ++shared >= required) {
      break;
    }
  }
  return shared;
}

template <class ZOf>
auto zRange(std::span<const std::uint32_t> indices, Scalar z, Scalar radius, ZOf zOf)
{
  const auto first = std::lower_bound(indices.begin(), indices.end(), z - radius,
                                      [&](std::uint32_t index, Scalar bound) { return zOf(index) < bound; });
  const auto last = std::upper_bound(first, indices.end(), z + radius,
                                     [&](Scalar bound, std::uint32_t index) { return bound < zOf(index); });
  return std::span<const std::uint32_t>{first, last};
}

/// The largest transverse offset from the beam of the candidates' points.
Scalar maxTransverse(std::span<const Candidate> candidates, std::span<const std::uint32_t> ids)
{
  Scalar transverse = 0.F;
  for (const auto id : ids) {
    const auto& point = candidates[id].point;
    transverse = std::max(transverse, std::hypot(point[0], point[1]));
  }
  return transverse;
}

constexpr double kBCWidthPS = static_cast<double>(kPSPerBCNumerator) / kPSPerBCDenominator;
/// How far a time density's Gaussian reaches [sigma], a numerical tolerance:
/// each Gaussian's mass within it is scaled to its whole weight, so the
/// density's total is exact and only its shape loses the tails beyond, 6e-5
/// of a track's weight, far below the one track the peak and valley tests
/// resolve.
constexpr double kDensityReachSigmas = 4.;
constexpr double kInverseSqrt2 = 1. / std::numbers::sqrt2;

bool usableTime(const PrimaryVertexTimeHypothesis& hypothesis)
{
  return hypothesis.sigmaPS > 0.F && std::isfinite(hypothesis.sigmaPS) && std::isfinite(hypothesis.timePS) &&
         hypothesis.weight > 0.F && std::isfinite(hypothesis.weight);
}

// The time arithmetic below is in double: its times are ps from the
// timeframe's start, beyond a float's 24 bits; a TOF hit's resolution
// \a hitSigmaPS enters it beside them.

/// A hypothesis's time as the density and the likelihood take it: no
/// sharper than a single TOF hit, \a hitSigmaPS. Its hits share the track's
/// path and momentum, whose errors its variance holds to first order only.
double densitySigma(const PrimaryVertexTimeHypothesis& hypothesis, double hitSigmaPS)
{
  return std::max(hitSigmaPS, static_cast<double>(hypothesis.sigmaPS));
}

/// The time density of one candidate's bunch crossing: `Cuts::densityBins`
/// bins of `Cuts::binWidthPS` from \a firstPS.
struct TimeDensity {
  double firstPS;
  double binWidthPS;
  BoundedVector<double> votes;
  double boxVote = 0.;

  TimeDensity(double first, const Cuts& cuts, std::pmr::memory_resource& pool) : firstPS(first), binWidthPS(cuts.binWidthPS), votes(cuts.densityBins, 0., &pool) {}

  /// Empty again, from \a first on.
  void reset(double first)
  {
    firstPS = first;
    std::ranges::fill(votes, 0.);
    boxVote = 0.;
  }

  [[nodiscard]] std::uint32_t bins() const { return static_cast<std::uint32_t>(votes.size()); }
  [[nodiscard]] double centre(std::uint32_t bin) const { return firstPS + (bin + 0.5) * binWidthPS; }

  void addGaussian(double timePS, double sigmaPS, double weight)
  {
    const auto bin = [&](double t) { return static_cast<std::uint32_t>(std::clamp(std::floor((t - firstPS) / binWidthPS), 0., static_cast<double>(bins()))); };
    const std::uint32_t first = bin(timePS - kDensityReachSigmas * sigmaPS);
    const std::uint32_t end = std::min(bins(), bin(timePS + kDensityReachSigmas * sigmaPS) + 1);
    const auto cdf = [&](std::uint32_t edge) {
      const auto pull = (firstPS + edge * binWidthPS - timePS) / sigmaPS;
      return std::erf(std::clamp(pull, -kDensityReachSigmas, kDensityReachSigmas) * kInverseSqrt2);
    };
    const double scale = weight / (2. * std::erf(kDensityReachSigmas * kInverseSqrt2));
    double previous = cdf(first);
    for (std::uint32_t i = first; i < end; ++i) {
      const auto next = cdf(i + 1);
      votes[i] += scale * (next - previous);
      previous = next;
    }
  }

  /// A time-independent box contribution adds equal height to every bin
  /// in this crossing. Find time peaks on the excess over that pedestal.
  [[nodiscard]] double value(std::uint32_t bin) const { return votes[bin] + boxVote; }

  /// The local maxima into \a maxima, highest first.
  void peaks(BoundedVector<std::uint32_t>& maxima) const
  {
    maxima.clear();
    for (std::uint32_t i = 0; i < bins(); ++i) {
      if (value(i) > (i == 0 ? boxVote : value(i - 1)) &&
          value(i) >= (i + 1 == bins() ? boxVote : value(i + 1))) {
        maxima.push_back(i);
      }
    }
    std::ranges::stable_sort(maxima, [&](std::uint32_t a, std::uint32_t b) { return votes[a] > votes[b]; });
  }
};

double hypothesisWeight(const PrimaryVertexTrackTime& timing)
{
  double weight = 0.;
  for (const auto& hypothesis : timing.hypotheses) {
    if (usableTime(hypothesis)) {
      weight += static_cast<double>(hypothesis.weight);
    }
  }
  return weight;
}

/// A track's time likelihood at a vertex time. A broad background, the
/// density a time `timeOutlierNSigma` out has (`Cuts::timeBackground`),
/// keeps one outlying or wrongly matched TOF hit from excluding an otherwise
/// compatible vertex.
struct TimeLikelihood {
  double density = 0.;
  double peakBound = 0.;
  double precision = 0.;
  double shift = 0.;
  double background = 0.;

  [[nodiscard]] bool supports() const { return peakBound > 0. && density >= background; }
};

TimeLikelihood evaluateTime(const PrimaryVertexTrackTime& timing, double centrePS, const Cuts& cuts, double vertexVariancePS2 = 0.)
{
  TimeLikelihood sum;
  for (const auto& hypothesis : timing.hypotheses) {
    if (!usableTime(hypothesis)) {
      continue;
    }
    const auto sigmaPS = densitySigma(hypothesis, cuts.hitSigmaPS);
    const auto variance = sigmaPS * sigmaPS + vertexVariancePS2;
    const auto difference = hypothesis.timePS - centrePS;
    const auto density = static_cast<double>(hypothesis.weight) / std::sqrt(variance) * std::exp(-0.5 * difference * difference / variance);
    sum.density += density;
    sum.peakBound += static_cast<double>(hypothesis.weight) / sigmaPS;
    sum.precision += density / variance;
    sum.shift += density * difference / variance;
  }
  sum.background = cuts.timeBackground * sum.peakBound;
  return sum;
}

double timeCost(const PrimaryVertexTrackTime& timing, double centrePS, const Cuts& cuts, double vertexVariancePS2)
{
  const auto value = evaluateTime(timing, centrePS, cuts, vertexVariancePS2);
  return value.peakBound > 0. ? -2. * std::log((value.density + value.background) / (value.peakBound + value.background)) : 0.;
}

// A broad time can make a track compatible with two peaks, even when
// it is too weak to establish either peak on its own. Whether a track's
// time is compatible with \a timePS (`timeCompatibleNSigma`) and, if so,
// precise: one its hits set (`timeAnchorMaxSigma`), not the broad spread a
// poorly known momentum or path gives it.
std::pair<bool, bool> supportAt(const PrimaryVertexTrackTime& timing, double timePS, const Cuts& cuts)
{
  bool compatible = false;
  bool precise = false;
  for (const auto& hypothesis : timing.hypotheses) {
    if (usableTime(hypothesis) && std::abs(hypothesis.timePS - timePS) <= cuts.compatibleNSigma * densitySigma(hypothesis, cuts.hitSigmaPS)) {
      compatible = true;
      precise |= static_cast<double>(hypothesis.sigmaPS) <= cuts.anchorMaxSigmaPS;
    }
  }
  return {compatible, precise};
}

bool splitTimeDensity(const TimeDensity& density, std::span<const std::uint32_t> timed,
                      std::span<const PrimaryVertexTrackTime> times, const Cuts& cuts, std::array<double, 2>& centres,
                      std::array<BoundedVector<std::uint32_t>, 2>& cores, BoundedVector<std::uint32_t>& peaks)
{
  density.peaks(peaks);
  if (peaks.size() < 2U) {
    return false;
  }
  const std::uint32_t main = peaks.front();
  for (const std::uint32_t other : std::span{peaks}.subspan(1)) {
    const std::uint32_t left = std::min(main, other);
    const std::uint32_t right = std::max(main, other);
    if ((right - left) * density.binWidthPS < cuts.peakSeparationPS) {
      continue;
    }
    const auto valley = *std::min_element(density.votes.begin() + left, density.votes.begin() + right + 1);
    if (valley > cuts.valleyFraction * density.votes[other]) {
      continue;
    }
    centres = {density.centre(left), density.centre(right)};
    cores[0].clear();
    cores[1].clear();
    std::uint32_t compatible = 0;
    for (const auto i : timed) {
      const auto [leftSupport, leftPrecise] = supportAt(times[i], centres[0], cuts);
      const auto [rightSupport, rightPrecise] = supportAt(times[i], centres[1], cuts);
      compatible += static_cast<std::uint32_t>(leftSupport || rightSupport);
      if (leftPrecise && !rightSupport) {
        cores[0].push_back(i);
      }
      if (rightPrecise && !leftSupport) {
        cores[1].push_back(i);
      }
    }
    const auto need = std::max(cuts.minTimeAnchors, (compatible + cuts.timeAnchorShare - 1U) / cuts.timeAnchorShare);
    if (cores[0].size() >= need && cores[1].size() >= need) {
      return true;
    }
  }
  return false;
}

/// \a work(scratch, k) for every k in [0, \a count), the items claimed one at
/// a time; each of the arena's tasks makes its own scratch (\a make) once and
/// keeps it for every item it claims: scratch made per item from the shared
/// pool would hold the threads on the pool's lock.
template <class Make, class Work>
void forEachWithScratch(detail::TaskArena& arena, std::uint32_t count, Make make, Work work)
{
  std::atomic<std::uint32_t> next{0U};
  const auto tasks = std::min(static_cast<std::uint32_t>(std::max(arena.maxConcurrency(), 1)), count);
  detail::parallelFor(arena, 0U, tasks, 1U, [&](auto /*first*/, auto /*last*/) {
    auto scratch = make();
    for (auto k = next.fetch_add(1U, std::memory_order_relaxed); k < count; k = next.fetch_add(1U, std::memory_order_relaxed)) {
      work(scratch, k);
    }
  });
}

/// A vertex time fit's working space (`fitVertexTime`), kept across vertices.
struct TimeScratch {
  BoundedVector<std::uint32_t> timed;
  BoundedVector<std::uint32_t> peaks;
  BoundedVector<std::pair<VertexTime, double>> modes;
  TimeDensity density;

  TimeScratch(const Cuts& cuts, std::pmr::memory_resource& pool) : timed(&pool), peaks(&pool), modes(&pool), density(0., cuts, pool) {}
};

/// Refine nominal-BC candidates with fine TOF times. Recover compatible
/// tracks left unassigned by the spatial fit without stealing tracks from
/// its other accepted candidates.
std::uint32_t refineTimeSeeds(std::span<const PrimaryVertexTrack> tracks, const Beam& beam, const Cuts& cuts,
                              std::span<const std::uint32_t> selected, std::span<const std::uint32_t> members,
                              std::span<const std::uint32_t> offsets, std::span<const PrimaryVertexTrackTime> times,
                              BoundedVector<Candidate>& candidates, BoundedVector<std::uint32_t>& byZ,
                              BoundedVector<std::uint32_t>& owners, std::ostream* density, detail::TaskArena& arena, std::pmr::memory_resource& pool)
{
  const auto spatiallyAccepted = [&](auto i, auto id) {
    const auto& candidate = candidates[id];
    return tukeyWeight(Residual{tracks[i], candidate.seed.z}.chi2(candidate.point), cuts.tukeyChi2) > 0.F;
  };
  const auto vertexZ = [&](auto id) { return candidates[id].vertex.position[2]; };
  const auto trackOrder = [&](auto a, auto b) { return std::tie(tracks[a].z, a) < std::tie(tracks[b].z, b); };
  std::ranges::sort(byZ, [&](auto a, auto b) { return std::make_tuple(vertexZ(a), a) < std::make_tuple(vertexZ(b), b); });
  const auto transverse = maxTransverse(candidates, byZ);
  // Each track its spatial fit left without a vertex goes to the closest
  // candidate whose crossing its box holds; each candidate's in track order.
  BoundedVector<std::uint8_t> unowned(tracks.size(), 0U, &pool);
  BoundedVector<std::uint32_t> closestOf(tracks.size(), kNone, &pool);
  detail::parallelFor(arena, 0, selected.size(), 256, [&](auto first, auto last) {
    for (auto k = first; k < last; ++k) {
      const auto i = selected[k];
      const auto owner = owners[i];
      if (owner != kNone && candidates[owner].vertex.contributors >= kMinContributors && spatiallyAccepted(i, owner)) {
        continue;
      }
      unowned[i] = 1;
      owners[i] = kNone;
      const auto& track = tracks[i];
      // The widest fit pass's acceptance.
      Scalar best = cuts.fitScales.front() * cuts.tukeyChi2;
      for (const auto id : zRange(byZ, track.z, reachOf(track, transverse, best), vertexZ)) {
        const auto& candidate = candidates[id];
        if (track.time.contains(candidate.seed.time)) {
          const auto chi2 = Residual{track, candidate.seed.z}.chi2(candidate.point);
          if (chi2 >= 0.F && chi2 < best) {
            best = chi2;
            closestOf[i] = id;
          }
        }
      }
    }
  });
  BoundedVector<BoundedVector<std::uint32_t>> extra(candidates.size(), &pool);
  for (const auto i : selected) {
    if (closestOf[i] != kNone) {
      extra[closestOf[i]].push_back(i);
    }
  }

  // Each candidate's split, decided on its own tracks alone; applied below in
  // z order, which numbers the new candidates.
  struct Split {
    bool made = false;
    std::array<Candidate, 2> sides{};
    std::array<double, 2> centres{};
    BoundedVector<std::uint32_t> local;
    std::array<BoundedVector<std::uint32_t>, 2> assigned;
    std::string density; ///< its lines of the density diagnostics
  };
  BoundedVector<Split> splits(&pool);
  splits.reserve(byZ.size());
  for (std::uint32_t k = 0; k < byZ.size(); ++k) {
    splits.push_back({.local = BoundedVector<std::uint32_t>(&pool), .assigned = {BoundedVector<std::uint32_t>(&pool), BoundedVector<std::uint32_t>(&pool)}, .density = {}});
  }
  struct SplitScratch {
    BoundedVector<std::uint32_t> local;
    BoundedVector<std::uint32_t> timed;
    BoundedVector<std::uint32_t> peaks;
    std::array<BoundedVector<std::uint32_t>, 2> cores;
    std::array<BoundedVector<std::uint32_t>, 2> assigned;
    std::ostringstream lines;
    TimeDensity timeDensity;
  };
  const auto splitScratch = [&] {
    return SplitScratch{.local = BoundedVector<std::uint32_t>(&pool),
                        .timed = BoundedVector<std::uint32_t>(&pool),
                        .peaks = BoundedVector<std::uint32_t>(&pool),
                        .cores = {BoundedVector<std::uint32_t>(&pool), BoundedVector<std::uint32_t>(&pool)},
                        .assigned = {BoundedVector<std::uint32_t>(&pool), BoundedVector<std::uint32_t>(&pool)},
                        .lines = std::ostringstream{},
                        .timeDensity = TimeDensity(0., cuts, pool)};
  };
  forEachWithScratch(arena, static_cast<std::uint32_t>(byZ.size()), splitScratch, [&](SplitScratch& scratch, std::uint32_t k) {
    auto& [local, timed, peaks, cores, assigned, lines, timeDensity] = scratch;
    {
      const auto id = byZ[k];
      auto& result = splits[k];
      const auto& parent = candidates[id];
      const auto owned = members.subspan(offsets[id], offsets[id + 1U] - offsets[id]);
      local.clear();
      std::ranges::copy_if(owned, std::back_inserter(local), [&](auto i) { return !unowned[i]; });
      local.insert(local.end(), extra[id].begin(), extra[id].end());
      if (static_cast<std::uint32_t>(local.size()) < 2U * cuts.minTimeAnchors && density == nullptr) {
        return;
      }
      lines.str({});
      const auto bc = bcOfPS(parent.seed.time);
      timeDensity.reset(static_cast<double>(parent.seed.time) - 0.5 * kBCWidthPS);
      timed.clear();
      for (const auto i : local) {
        const auto& time = times[i];
        const auto totalWeight = hypothesisWeight(time);
        if (exactlyEqual(totalWeight, 0.)) {
          const auto coverage = bcOfPS(tracks[i].time.upper()) - bcOfPS(tracks[i].time.lower());
          const auto weight = 1. / static_cast<double>(coverage);
          timeDensity.boxVote += weight / timeDensity.bins();
          if (density != nullptr) {
            lines << id << ',' << bc << ",box," << parent.seed.time << ',' << tracks[i].z << ",0," << weight << '\n';
          }
          continue;
        }
        timed.push_back(i);
        for (const auto& hypothesis : time.hypotheses) {
          if (!usableTime(hypothesis)) {
            continue;
          }
          const auto sigma = densitySigma(hypothesis, cuts.hitSigmaPS);
          const double weight = static_cast<double>(hypothesis.weight) / totalWeight;
          timeDensity.addGaussian(hypothesis.timePS, sigma, weight);
          if (density != nullptr) {
            lines << id << ',' << bc << ",gaussian," << hypothesis.timePS << ',' << tracks[i].z << ',' << sigma << ',' << weight << '\n';
          }
        }
      }
      if (density != nullptr) {
        result.density = lines.str();
      }
      auto& centres = result.centres;
      if (static_cast<std::uint32_t>(timed.size()) < 2U * cuts.minTimeAnchors || !splitTimeDensity(timeDensity, timed, times, cuts, centres, cores, peaks)) {
        return;
      }
      auto& split = result.sides;
      bool valid = true;
      for (std::uint32_t side = 0; side < split.size(); ++side) {
        auto& core = cores[side];
        std::ranges::sort(core, trackOrder);
        auto& candidate = split[side];
        candidate.seed = {.z = parent.vertex.position[2], .time = parent.seed.time};
        candidate.point = {parent.point[0], parent.point[1], 0.F};
        candidate.timeSeedPS = centres[side];
        fit(tracks, core, beam, cuts, candidate, FitStart::Point);
        valid &= candidate.vertex.contributors >= cuts.minTimeAnchors;
      }
      if (!valid) {
        return;
      }

      std::ranges::sort(local, trackOrder);
      assigned[0].clear();
      assigned[1].clear();
      for (const auto i : local) {
        std::array<double, 2> costs{};
        for (std::uint32_t side = 0; side < split.size(); ++side) {
          const auto& candidate = split[side];
          const auto chi2 = Residual{tracks[i], candidate.seed.z}.chi2(candidate.point);
          const bool otherCore = std::ranges::binary_search(cores[1U - side], i, trackOrder);
          // Each centre as uncertain as a single TOF hit.
          costs[side] = !otherCore && chi2 >= 0.F && chi2 < cuts.tukeyChi2 ? static_cast<double>(chi2) + timeCost(times[i], centres[side], cuts, cuts.hitSigmaPS * cuts.hitSigmaPS) : std::numeric_limits<double>::infinity();
        }
        const auto side = static_cast<std::uint32_t>(costs[1] < costs[0]);
        if (std::isfinite(costs[side])) {
          assigned[side].push_back(i);
        }
      }
      for (std::uint32_t side = 0; side < split.size(); ++side) {
        auto& candidate = split[side];
        fit(tracks, assigned[side], beam, cuts, candidate, FitStart::Assigned);
        const auto kept = std::ranges::count_if(assigned[side], [&](auto i) {
          return std::ranges::binary_search(cores[side], i, trackOrder) &&
                 tukeyWeight(Residual{tracks[i], candidate.seed.z}.chi2(candidate.point), cuts.tukeyChi2) > 0.F;
        });
        valid &= candidate.vertex.contributors >= cuts.minTimeAnchors && std::cmp_greater_equal(kept, cuts.minTimeAnchors);
      }
      if (!valid) {
        return;
      }
      result.made = true;
      result.local.assign(local.begin(), local.end());
      result.assigned[0].assign(assigned[0].begin(), assigned[0].end());
      result.assigned[1].assign(assigned[1].begin(), assigned[1].end());
    }
  });

  BoundedVector<std::uint32_t> children(&pool);
  for (std::uint32_t k = 0; k < byZ.size(); ++k) {
    const auto id = byZ[k];
    auto& result = splits[k];
    if (density != nullptr) {
      *density << result.density;
    }
    if (!result.made) {
      continue;
    }
    const auto bc = bcOfPS(candidates[id].seed.time);
    const auto child = static_cast<std::uint32_t>(candidates.size());
    for (const auto i : result.local) {
      owners[i] = kNone;
    }
    auto& split = result.sides;
    candidates[id] = split[0];
    split[1].parent = id;
    candidates.push_back(split[1]);
    children.push_back(child);
    for (std::uint32_t side = 0; side < split.size(); ++side) {
      for (const auto i : result.assigned[side]) {
        owners[i] = side == 0U ? id : child;
      }
      if (density != nullptr) {
        *density << id << ',' << bc << ",peak," << result.centres[side] << ',' << split[side].vertex.position[2] << ",0,0\n";
      }
    }
  }
  byZ.insert(byZ.end(), children.begin(), children.end());
  return static_cast<std::uint32_t>(children.size());
}

struct VertexMembers {
  BoundedVector<std::uint32_t> offsets;
  BoundedVector<std::uint32_t> indices;

  [[nodiscard]] std::span<const std::uint32_t> of(std::uint32_t id) const
  {
    return std::span{indices}.subspan(offsets[id], offsets[id + 1] - offsets[id]);
  }
};

VertexMembers groupMembers(std::uint32_t vertices, std::span<const std::uint32_t> selected, std::span<const std::uint32_t> owners, std::pmr::memory_resource& pool)
{
  VertexMembers members{.offsets = BoundedVector<std::uint32_t>(vertices + 1U, 0U, &pool), .indices = BoundedVector<std::uint32_t>(&pool)};
  for (const auto i : selected) {
    if (owners[i] != kNone) {
      ++members.offsets[owners[i] + 1U];
    }
  }
  std::partial_sum(members.offsets.begin(), members.offsets.end(), members.offsets.begin());
  members.indices.resize(members.offsets.back());
  BoundedVector<std::uint32_t> next(members.offsets, &pool);
  for (const auto i : selected) {
    if (owners[i] != kNone) {
      members.indices[next[owners[i]]++] = i;
    }
  }
  return members;
}

/// A vertex time's mode is refined until its step is below this [ps], in at
/// most `kTimeModeSteps` steps (numerical tolerances): it starts at a density
/// peak, within a bin of a TOF hit's resolution of the mode, and the steps
/// stop at 0.01 ps, 1e-3 of that resolution and below the published t0's
/// float rounding within a bunch crossing; the bound keeps the cost fixed
/// for any input.
constexpr double kTimeModeTolerancePS = 0.01;
constexpr std::uint32_t kTimeModeSteps = 6;

VertexTime fitVertexTime(std::span<const PrimaryVertexTrack> tracks, std::span<const PrimaryVertexTrackTime> times, const Cuts& cuts,
                         std::span<const std::uint32_t> members, const Candidate& vertex, detail::TaskArena& arena, TimeScratch& scratch)
{
  auto& timed = scratch.timed;
  timed.clear();
  for (const auto i : members) {
    if (hypothesisWeight(times[i]) > 0. && tukeyWeight(Residual{tracks[i], vertex.seed.z}.chi2(vertex.point), cuts.tukeyChi2) > 0.F) {
      timed.push_back(i);
    }
  }
  if (timed.size() < 2U) {
    return {};
  }

  const double firstPS = vertex.seed.time - 0.5 * kBCWidthPS;
  const double lastPS = vertex.seed.time + 0.5 * kBCWidthPS;
  const auto fitMode = [&](double centrePS) {
    // Update the centre with the mixture's per-hypothesis responsibilities.
    // The background component absorbs hits inconsistent with this mode.
    for (std::uint32_t step = 0; step < kTimeModeSteps; ++step) {
      double precision = 0.;
      double shift = 0.;
      for (const auto i : timed) {
        const auto value = evaluateTime(times[i], centrePS, cuts);
        const auto normalization = value.density + value.background;
        precision += value.precision / normalization;
        shift += value.shift / normalization;
      }
      if (exactlyEqual(precision, 0.) || std::abs(shift) < precision * kTimeModeTolerancePS) {
        break;
      }
      centrePS = std::clamp(centrePS + shift / precision, firstPS, lastPS);
    }
    VertexTime estimate{.timePS = centrePS};
    double precision = 0.;
    double logLikelihood = 0.;
    for (const auto i : timed) {
      const auto value = evaluateTime(times[i], centrePS, cuts);
      logLikelihood += std::log1p(value.density / value.background);
      if (value.supports()) {
        ++estimate.contributors;
        precision += value.precision / (value.density + value.background);
      }
    }
    if (estimate.valid()) {
      estimate.sigmaPS = 1. / std::sqrt(precision);
    }
    return std::pair{estimate, logLikelihood};
  };

  if (std::isfinite(vertex.timeSeedPS)) {
    return fitMode(vertex.timeSeedPS).first;
  }
  auto& density = scratch.density;
  density.reset(firstPS);
  for (const auto i : timed) {
    const auto weight = hypothesisWeight(times[i]);
    for (const auto& hypothesis : times[i].hypotheses) {
      if (usableTime(hypothesis)) {
        density.addGaussian(hypothesis.timePS, densitySigma(hypothesis, cuts.hitSigmaPS), static_cast<double>(hypothesis.weight) / weight);
      }
    }
  }
  auto& peaks = scratch.peaks;
  density.peaks(peaks);
  // A single-hit mixture can give several disjoint solutions with similar
  // support. Keep the box when the best sampled modes are indistinguishable
  // (`timeModeLikelihoodRatio`) and apart (`timePeakSeparationNSigma`).
  // Each peak's mode on its own: a large collision's peaks in parallel.
  auto& modes = scratch.modes;
  modes.assign(peaks.size(), {});
  detail::parallelFor(arena, 0, peaks.size(), 1, [&](auto first, auto last) {
    for (auto k = first; k < last; ++k) {
      modes[k] = fitMode(density.centre(peaks[k]));
    }
  });
  VertexTime best;
  double bestScore = 0.;
  for (const auto& [estimate, score] : modes) {
    if (estimate.valid() && score > bestScore) {
      best = estimate;
      bestScore = score;
    }
  }
  for (const auto& [estimate, score] : modes) {
    if (estimate.valid() && bestScore - score < cuts.modeLogLikelihood &&
        std::abs(best.timePS - estimate.timePS) >= cuts.peakSeparationPS) {
      return {};
    }
  }
  return best;
}

std::uint32_t reassignWithTime(std::span<const PrimaryVertexTrack> tracks, std::span<const PrimaryVertexTrackTime> times, const Cuts& cuts,
                               std::span<const std::uint32_t> selected, const Beam& beam,
                               BoundedVector<Candidate>& candidates, BoundedVector<std::uint32_t>& byZ,
                               std::span<std::uint32_t> owners, detail::TaskArena& arena, std::pmr::memory_resource& pool)
{
  const auto vertexZ = [&](auto i) { return candidates[i].vertex.position[2]; };
  detail::parallelSort(arena, byZ, [&](auto a, auto b) {
    return std::make_tuple(vertexZ(a), a) < std::make_tuple(vertexZ(b), b);
  });
  const auto members = groupMembers(static_cast<std::uint32_t>(candidates.size()), selected, owners, pool);
  const auto transverse = maxTransverse(candidates, byZ);
  // One candidate at a time: a few large collisions hold most of the work.
  const auto timeScratch = [&] { return TimeScratch(cuts, pool); };
  forEachWithScratch(arena, static_cast<std::uint32_t>(byZ.size()), timeScratch, [&](TimeScratch& scratch, std::uint32_t i) {
    const auto id = byZ[i];
    candidates[id].time = fitVertexTime(tracks, times, cuts, members.of(id), candidates[id], arena, scratch);
  });

  BoundedVector<std::uint32_t> proposed(owners.begin(), owners.end(), &pool);
  detail::parallelFor(arena, 0, selected.size(), 256, [&](auto first, auto last) {
    for (auto i = first; i < last; ++i) {
      const auto index = selected[i];
      const auto owner = owners[index];
      if (owner == kNone || !candidates[owner].time.valid() || exactlyEqual(hypothesisWeight(times[index]), 0.)) {
        continue;
      }
      const auto& track = tracks[index];
      const auto& current = candidates[owner];
      const auto currentChi2 = Residual{track, current.seed.z}.chi2(current.point);
      const auto currentTimeCost = timeCost(times[index], current.time.timePS, cuts, current.time.sigmaPS * current.time.sigmaPS);
      double bestCost = static_cast<double>(currentChi2) + currentTimeCost;
      for (const auto other : zRange(byZ, track.z, reachOf(track, transverse, cuts.tukeyChi2), vertexZ)) {
        const auto& candidate = candidates[other];
        if (other == owner || !candidate.time.valid() || !track.time.contains(candidate.seed.time)) {
          continue;
        }
        const auto chi2 = Residual{track, candidate.seed.z}.chi2(candidate.point);
        if (chi2 >= 0.F && chi2 < cuts.tukeyChi2) {
          const auto cost = timeCost(times[index], candidate.time.timePS, cuts, candidate.time.sigmaPS * candidate.time.sigmaPS);
          if (cost < currentTimeCost && static_cast<double>(chi2) + cost < bestCost) {
            proposed[index] = other;
            bestCost = static_cast<double>(chi2) + cost;
          }
        }
      }
    }
  });

  BoundedVector<std::uint32_t> leaving(candidates.size(), 0U, &pool);
  for (const auto i : selected) {
    if (owners[i] != proposed[i]) {
      ++leaving[owners[i]];
    }
  }
  BoundedVector<std::uint8_t> changed(candidates.size(), 0U, &pool);
  std::uint32_t moved = 0;
  for (const auto i : selected) {
    auto& owner = owners[i];
    if (owner != proposed[i] && leaving[owner] + kMinContributors <= candidates[owner].vertex.contributors) {
      changed[owner] = changed[proposed[i]] = 1U;
      owner = proposed[i];
      ++moved;
    }
  }
  if (moved == 0) {
    return 0;
  }
  const auto assigned = groupMembers(static_cast<std::uint32_t>(candidates.size()), selected, owners, pool);
  forEachWithScratch(arena, static_cast<std::uint32_t>(byZ.size()), timeScratch, [&](TimeScratch& scratch, std::uint32_t i) {
    const auto id = byZ[i];
    if (changed[id] != 0U) {
      auto& candidate = candidates[id];
      fit(tracks, assigned.of(id), beam, cuts, candidate, FitStart::Assigned);
      candidate.time = fitVertexTime(tracks, times, cuts, assigned.of(id), candidate, arena, scratch);
    }
  });
  std::erase_if(byZ, [&](auto id) { return candidates[id].vertex.contributors < kMinContributors; });
  return moved;
}

/// \a settings as the finder's cuts, a TOF hit's resolution
/// \a hitSigmaPS [ps] (0 without times); std::invalid_argument for settings
/// that bound nothing.
Cuts makeCuts(const PrimaryVertexSettings& settings, Scalar hitSigmaPS)
{
  const auto positive = [](Scalar value) { return std::isfinite(value) && value > 0.F; };
  const auto& scales = settings.fitCutoffScales;
  const auto floor2 = settings.seedSigmaFloorCM * settings.seedSigmaFloorCM;
  if (!(kVoteUnits / static_cast<double>(floor2) * kMaxTracks < std::ldexp(1., 63))) {
    throw std::invalid_argument("primary vertex settings: seedSigmaFloorCM too small for the bunch crossings' integer votes");
  }
  if (!positive(settings.tukeyNSigma) || !positive(settings.seedBinCM) || !positive(settings.seedSigmaFloorCM) || !positive(settings.fitWindowCM) || !positive(settings.duplicateNSigma) ||
      !positive(settings.duplicateSharedFraction) || settings.duplicateSharedFraction > 1.F) {
    throw std::invalid_argument("primary vertex settings: tukeyNSigma, seedBinCM, seedSigmaFloorCM, fitWindowCM and duplicateNSigma must be positive, duplicateSharedFraction in (0, 1]");
  }
  if (scales.empty() || !exactlyEqual(scales.back(), 1.F) || !std::ranges::all_of(scales, [&](Scalar scale) { return std::isfinite(scale) && scale >= 1.F; }) ||
      !std::ranges::is_sorted(scales, std::greater{})) {
    throw std::invalid_argument("primary vertex settings: fitCutoffScales must be non-increasing, at least 1, ending at 1");
  }
  if (!positive(settings.timeOutlierNSigma) || !positive(settings.timeCompatibleNSigma) || !positive(settings.timePeakSeparationNSigma) ||
      !positive(settings.timeAnchorMaxSigma) || !positive(settings.timeValleyFraction) || !(settings.timeModeLikelihoodRatio >= 1.F) ||
      !std::isfinite(settings.timeModeLikelihoodRatio) || settings.minTimeAnchors == 0U || settings.timeAnchorShare == 0U) {
    throw std::invalid_argument("primary vertex settings: the time's sigmas and fractions must be positive, timeModeLikelihoodRatio at least 1, minTimeAnchors and timeAnchorShare at least 1");
  }
  const auto hit = static_cast<double>(hitSigmaPS);
  // The density's narrowest Gaussian is a TOF hit's: bins as wide resolve it.
  const auto densityBins = hit > 0. ? static_cast<std::uint32_t>(std::ceil(kBCWidthPS / hit)) : 0U;
  const auto outlier = static_cast<double>(settings.timeOutlierNSigma);
  return {
    .tukeyChi2 = 2.F * settings.tukeyNSigma * settings.tukeyNSigma,
    .seedBinCM = settings.seedBinCM,
    .seedVarianceFloorCM2 = floor2,
    .fitWindowCM = settings.fitWindowCM,
    .minSeedExcess = 1. / static_cast<double>(settings.seedBinCM * settings.seedBinCM),
    .fitScales = scales,
    .assignedStart = static_cast<std::uint32_t>(std::ranges::find_if(scales, [](Scalar scale) { return exactlyEqual(scale, 1.F); }) - scales.begin()),
    .duplicateNSigma = settings.duplicateNSigma,
    .duplicateSharedFraction = settings.duplicateSharedFraction,
    .hitSigmaPS = hit,
    .densityBins = densityBins,
    .binWidthPS = kBCWidthPS / densityBins,
    .peakSeparationPS = static_cast<double>(settings.timePeakSeparationNSigma) * hit,
    .anchorMaxSigmaPS = static_cast<double>(settings.timeAnchorMaxSigma) * hit,
    .compatibleNSigma = static_cast<double>(settings.timeCompatibleNSigma),
    .timeBackground = std::exp(-0.5 * outlier * outlier),
    .valleyFraction = static_cast<double>(settings.timeValleyFraction),
    .modeLogLikelihood = std::log(static_cast<double>(settings.timeModeLikelihoodRatio)),
    .minTimeAnchors = settings.minTimeAnchors,
    .timeAnchorShare = settings.timeAnchorShare,
  };
}

PrimaryVertexCandidateState stateOf(const Candidate& candidate)
{
  const auto& vertex = candidate.vertex;
  return {.seedZ = candidate.seed.z, .seedPS = candidate.seed.time, .point = candidate.point, .box = vertex.time, .varianceZ = vertex.covariance[5], .weight = vertex.weight, .contributors = vertex.contributors};
}

} // namespace

void findPrimaryVertices(std::span<const PrimaryVertexTrack> input, const BeamLine& beamLine, const PrimaryVertexSettings& settings, detail::TaskArena& arena, std::pmr::memory_resource& pool,
                         BoundedVector<PrimaryVertex>& vertices, BoundedVector<std::uint32_t>& contributors, const PrimaryVertexFitOptions& options, PrimaryVertexFitReport* report)
{
  if (report != nullptr) {
    *report = {};
  }
  vertices.clear();
  contributors.clear();
  auto* const records = options.diagnostics.candidateRecords;
  if (records != nullptr) {
    records->clear();
  }
  auto* const anatomy = options.diagnostics.anatomy;
  if (anatomy != nullptr) {
    if (records == nullptr) {
      throw std::invalid_argument("the primary vertex finder's anatomy needs its candidate records");
    }
    *anatomy = {};
    anatomy->tracks.resize(input.size());
  }
  if (options.diagnostics.seedDensity != nullptr) {
    *options.diagnostics.seedDensity << "z_half_bin,z_half_bin_width_cm,first_bc,end_bc,tracks,weight_inv_cm2,peak_bc,peak_z_cm\n";
  }
  if (!options.trackTimes.empty() && options.trackTimes.size() != input.size()) {
    throw std::invalid_argument("primary vertex times must use the input track order");
  }
  if (!options.trackTimes.empty() && (!std::isfinite(options.timeResolutionPS) || options.timeResolutionPS <= 0.F)) {
    throw std::invalid_argument("primary vertex times need a TOF hit's time resolution");
  }
  if (options.diagnostics.fineSeedDensity != nullptr) {
    *options.diagnostics.fineSeedDensity << "candidate,bc,kind,time_ps,z_cm,sigma_ps,weight\n";
  }
  if (!std::isfinite(beamLine.x) || !std::isfinite(beamLine.y) || !std::isfinite(beamLine.sigmaX) || !std::isfinite(beamLine.sigmaY) || !std::isfinite(beamLine.sigmaZ) ||
      beamLine.sigmaX <= 0. || beamLine.sigmaY <= 0. || beamLine.sigmaZ < 0.) {
    throw std::invalid_argument("invalid primary vertex beam line");
  }
  const Beam beam{.x = static_cast<Scalar>(beamLine.x), .y = static_cast<Scalar>(beamLine.y), .sigmaX = static_cast<Scalar>(beamLine.sigmaX), .sigmaY = static_cast<Scalar>(beamLine.sigmaY)};
  const auto cuts = makeCuts(settings, options.trackTimes.empty() ? 0.F : options.timeResolutionPS);
  if (anatomy != nullptr) {
    anatomy->tukeyChi2 = cuts.tukeyChi2;
  }
  if (input.size() < kMinContributors) {
    return;
  }
  if (input.size() >= kMaxTracks) {
    throw std::length_error("too many input tracks for primary vertexing");
  }
  // The boxes widened for an early collision.
  BoundedVector<PrimaryVertexTrack> tracks(input.begin(), input.end(), &pool);
  const auto marginPS = earlyCollisionMarginPS(beamLine, settings.earlyCollisionNSigma);
  for (auto& track : tracks) {
    track.time = effectiveTimeBox(track.time, marginPS);
    track.siliconTime = effectiveTimeBox(track.siliconTime, marginPS);
  }

  BoundedVector<std::uint32_t> selected(&pool);
  selected.reserve(tracks.size());
  for (std::uint32_t i = 0; i < tracks.size(); ++i) {
    // A real detector's perigee z is well inside this integer binning range.
    constexpr std::int32_t maxBin = std::numeric_limits<std::int32_t>::max() / 4;
    const Scalar maxZ = static_cast<Scalar>(maxBin) * cuts.seedBinCM;
    if (usable(tracks[i], beamLine, settings.maxD0NSigma) && std::abs(tracks[i].z) < maxZ) {
      selected.push_back(i);
    }
  }
  if (selected.size() < kMinContributors) {
    return;
  }

  BoundedVector<std::uint32_t> trackToVertex(tracks.size(), kNone, &pool);
  using Clock = std::chrono::steady_clock;
  auto stageStart = Clock::now();
  const auto lap = [&](double PrimaryVertexFitReport::* seconds) {
    const auto now = Clock::now();
    if (report != nullptr) {
      report->*seconds += std::chrono::duration<double>(now - stageStart).count();
    }
    stageStart = now;
  };
  const auto trackZ = [&](auto index) { return tracks[index].z; };
  detail::parallelSort(arena, selected, [&](auto a, auto b) {
    return std::make_tuple(trackZ(a), a) < std::make_tuple(trackZ(b), b);
  });
  // Peeling: each round seeds on the tracks no kept candidate accepts yet, so
  // a small collision under a larger one's plateau gets its own peak. A round
  // that keeps a candidate removes at least its contributors from the remaining tracks.
  BoundedVector<Candidate> candidates(&pool);
  BoundedVector<std::uint32_t> byZ(&pool); ///< kept candidates by z
  const auto vertexZ = [&](auto index) { return candidates[index].vertex.position[2]; };
  const auto accepts = [&](const Candidate& candidate, std::uint32_t index) {
    const auto& track = tracks[index];
    return track.time.contains(candidate.seed.time) && acceptsInSpace(track, candidate, cuts.tukeyChi2);
  };
  BoundedVector<std::uint32_t> remaining(selected, &pool); ///< the tracks no kept candidate accepts yet
  std::uint32_t decisions = 0;
  for (std::uint32_t round = 0; remaining.size() >= kMinContributors; ++round) {
    const auto seeds = makeSeeds(tracks, remaining, cuts, round == 0 ? options.diagnostics.seedDensity : nullptr, arena, pool);
    if (report != nullptr) {
      report->seeds += static_cast<std::uint32_t>(seeds.size());
      report->rounds = round + 1;
    }
    lap(&PrimaryVertexFitReport::seedSeconds);
    const auto first = static_cast<std::uint32_t>(candidates.size());
    candidates.resize(first + seeds.size());
    detail::parallelFor(arena, 0, seeds.size(), 32, [&](auto begin, auto end) {
      BoundedVector<std::pair<std::uint32_t, std::int64_t>> edges(&pool);
      for (auto i = begin; i < end; ++i) {
        auto& candidate = candidates[first + i];
        candidate.seed = seeds[i];
        candidate.round = round;
        const auto window = zRange(remaining, seeds[i].z, cuts.fitWindowCM, trackZ);
        fit(tracks, window, beam, cuts, candidate, FitStart::SeedTracks);
        if (candidate.vertex.contributors >= kMinContributors) {
          const auto bc = bestSupportedBC(tracks, window, candidate, cuts, edges);
          if (psOfBC(bc) != candidate.seed.time) {
            candidate.seed.time = static_cast<std::uint32_t>(psOfBC(bc));
            fit(tracks, window, beam, cuts, candidate, FitStart::Assigned);
          }
        }
      }
    });
    if (records != nullptr) {
      records->resize(candidates.size());
      for (auto i = first; i < candidates.size(); ++i) {
        const auto& seed = seeds[i - first]; // the BC of the candidate's may have moved
        const auto& vertex = candidates[i].vertex;
        (*records)[i] = {
          .seedZ = seed.z,
          .seedBC = static_cast<std::uint32_t>(bcOfPS(seed.time)),
          .seedTracks = seed.tracks,
          .seedWeight = seed.weight,
          .plateau = seed.plateau,
          .round = round,
          .firstZ = vertex.position[2],
          .firstVarianceZ = vertex.covariance[5],
          .firstContributors = vertex.contributors,
          .firstSeedTracks = candidates[i].seedTracksHeld,
          .firstBC = vertex.bc,
        };
      }
    }
    BoundedVector<std::uint32_t> fresh(&pool);
    for (auto i = first; i < candidates.size(); ++i) {
      if (candidates[i].vertex.contributors >= kMinContributors) {
        fresh.push_back(i);
      }
    }
    if (anatomy != nullptr) {
      // The first fit's contributors: its last pass's, in the window it saw.
      anatomy->candidates.resize(candidates.size());
      anatomy->formation.resize(candidates.size());
      for (auto i = first; i < candidates.size(); ++i) {
        anatomy->candidates[i].formed = stateOf(candidates[i]);
      }
      detail::parallelFor(arena, 0, fresh.size(), 8, [&](auto begin, auto end) {
        for (auto f = begin; f < end; ++f) {
          const auto& candidate = candidates[fresh[f]];
          for (const auto index : zRange(remaining, candidate.seed.z, cuts.fitWindowCM, trackZ)) {
            if (tracks[index].time.contains(candidate.seed.time) && tukeyWeight(Residual{tracks[index], candidate.seed.z}.chi2(candidate.point), cuts.tukeyChi2) > 0.F) {
              anatomy->formation[fresh[f]].push_back(index);
            }
          }
        }
      });
    }
    detail::parallelSort(arena, fresh, [&](auto a, auto b) {
      const auto& lhs = candidates[a].vertex;
      const auto& rhs = candidates[b].vertex;
      return std::make_tuple(rhs.contributors, lhs.chi2, a) < std::make_tuple(lhs.contributors, rhs.chi2, b);
    });
    // Every candidate of this round in z order, beside the earlier rounds'
    // kept ones; the strongest of this round decide first.
    BoundedVector<std::uint32_t> neighbourhood(byZ, &pool);
    neighbourhood.insert(neighbourhood.end(), fresh.begin(), fresh.end());
    detail::parallelSort(arena, neighbourhood, [&](auto a, auto b) {
      return std::make_tuple(vertexZ(a), a) < std::make_tuple(vertexZ(b), b);
    });
    const auto transverse = maxTransverse(candidates, neighbourhood);
    Scalar maxVarianceZ = 0.F;
    for (const auto j : neighbourhood) {
      maxVarianceZ = std::max(maxVarianceZ, candidates[j].vertex.covariance[5]);
    }
    // The neighbours that can pass a test below: compatible positions, the
    // fit window, or three quarters of the contributors shared, each within
    // its reach of both. Tracks of millimetre z resolution reach well beyond
    // the window.
    BoundedVector<Scalar> radii(fresh.size(), 0.F, &pool);
    detail::parallelFor(arena, 0, fresh.size(), 32, [&](auto begin, auto end) {
      BoundedVector<Scalar> reaches(&pool);
      for (auto f = begin; f < end; ++f) {
        const auto& candidate = candidates[fresh[f]];
        reaches.clear();
        for (const auto index : zRange(remaining, candidate.seed.z, cuts.fitWindowCM, trackZ)) {
          if (tracks[index].time.contains(candidate.seed.time) && acceptsInSpace(tracks[index], candidate, cuts.tukeyChi2)) {
            reaches.push_back(reachOf(tracks[index], transverse, cuts.tukeyChi2));
          }
        }
        auto& radius = radii[f];
        radius = std::max(cuts.fitWindowCM, cuts.duplicateNSigma * std::sqrt(candidate.vertex.covariance[5] + maxVarianceZ));
        const auto shared = std::min(static_cast<std::uint32_t>(reaches.size()), requiredShared(candidate.vertex.contributors, cuts.duplicateSharedFraction));
        if (shared > 0U) {
          std::ranges::nth_element(reaches, reaches.begin() + static_cast<std::ptrdiff_t>(shared - 1U), std::greater{});
          radius = std::max(radius, 2.F * reaches[shared - 1U]);
        }
      }
    });
    bool anyKept = false;
    for (std::uint32_t f = 0; f < fresh.size(); ++f) {
      const auto i = fresh[f];
      auto& candidate = candidates[i];
      const auto& vertex = candidate.vertex;
      // A weaker candidate goes when, at a common BC, its position is
      // compatible with a kept one or three quarters of its tracks are that
      // one's too: two fits to largely the same tracks can differ by much more
      // than their errors. Without a common BC, shared tracks only say that
      // their boxes span both. A later round's candidate whose box contains
      // the BC of an earlier one, within its fit window, is made of the tracks
      // that one rejected: silicon-only debris takes a BC of its box at random.
      // Collisions that close in z and time are the fine time's.
      const auto neighbours = zRange(neighbourhood, vertexZ(i), radii[f], vertexZ);
      const auto duplicate = std::ranges::find_if(neighbours, [&](auto j) {
        const auto& other = candidates[j];
        if (!other.kept) {
          return false;
        }
        const auto lo = std::max(vertex.time.lower(), other.vertex.time.lower());
        const auto hi = std::min(vertex.time.upper(), other.vertex.time.upper());
        const auto dz = vertexZ(i) - vertexZ(j);
        PrimaryVertexDuplicateTest test{.round = round,
                                        .candidate = i,
                                        .kept = j,
                                        .firstCommonBC = static_cast<std::uint32_t>(bcOfPS(lo)),
                                        .endCommonBC = static_cast<std::uint32_t>(bcOfPS(hi)),
                                        .dz = dz,
                                        .positionLimit = cuts.duplicateNSigma * std::sqrt(vertex.covariance[5] + other.vertex.covariance[5]),
                                        .earlierRound = other.round < round,
                                        .boxHoldsSeed = vertex.time.contains(other.seed.time)};
        if (test.firstCommonBC < test.endCommonBC) {
          test.duplicate = dz * dz <= cuts.duplicateNSigma * cuts.duplicateNSigma * (vertex.covariance[5] + other.vertex.covariance[5]) ||
                           (test.earlierRound && test.boxHoldsSeed && std::abs(dz) <= cuts.fitWindowCM);
          if (!test.duplicate) {
            test.sharedTested = true;
            test.required = requiredShared(vertex.contributors, cuts.duplicateSharedFraction);
            test.shared = sharedSupport(tracks, zRange(remaining, candidate.seed.z, cuts.fitWindowCM, trackZ), cuts, candidate, other, test.required);
            test.duplicate = test.shared >= test.required;
          }
        }
        if (anatomy != nullptr && test.firstCommonBC < test.endCommonBC) {
          anatomy->tests.push_back(test);
        }
        return test.duplicate;
      });
      candidate.kept = duplicate == neighbours.end();
      anyKept |= candidate.kept;
      if (!candidate.kept && records != nullptr) {
        (*records)[i].suppressedBy = *duplicate;
      }
      if (anatomy != nullptr) {
        auto& course = anatomy->candidates[i];
        course.decision = decisions++;
        course.reach = radii[f];
      }
    }
    lap(&PrimaryVertexFitReport::fitSeconds);
    if (!anyKept) {
      break;
    }
    // Suppression moves no candidate: the survivors stay in z order.
    BoundedVector<std::uint32_t> kept(&pool);
    byZ.clear();
    for (const auto j : neighbourhood) {
      if (candidates[j].kept) {
        byZ.push_back(j);
        if (candidates[j].round == round) {
          kept.push_back(j);
        }
      }
    }
    BoundedVector<std::uint8_t> claimed(remaining.size(), 0U, &pool);
    const auto keptTransverse = maxTransverse(candidates, kept);
    const auto keptNear = [&](std::uint32_t index) { return zRange(kept, tracks[index].z, reachOf(tracks[index], keptTransverse, cuts.tukeyChi2), vertexZ); };
    detail::parallelFor(arena, 0, remaining.size(), 256, [&](auto begin, auto end) {
      for (auto i = begin; i < end; ++i) {
        const auto neighbours = keptNear(remaining[i]);
        claimed[i] = static_cast<std::uint8_t>(std::ranges::any_of(neighbours, [&](auto j) { return accepts(candidates[j], remaining[i]); }));
      }
    });
    if (anatomy != nullptr) {
      for (std::uint32_t i = 0; i < remaining.size(); ++i) {
        if (claimed[i] != 0U) {
          auto& course = anatomy->tracks[remaining[i]];
          course.claimRound = round;
          const auto neighbours = keptNear(remaining[i]);
          course.claimedBy = *std::ranges::find_if(neighbours, [&](auto j) { return accepts(candidates[j], remaining[i]); });
        }
      }
    }
    std::uint32_t out = 0;
    for (std::uint32_t i = 0; i < remaining.size(); ++i) {
      if (claimed[i] == 0U) {
        remaining[out++] = remaining[i];
      }
    }
    remaining.resize(out);
  }

  if (byZ.empty()) {
    return;
  }
  if (report != nullptr) {
    report->candidates = static_cast<std::uint32_t>(byZ.size());
  }
  // A track compatible with several candidates goes to the most probable:
  // its likelihood times the candidate's share of the tracks, its weight.
  // Where the chi2 hardly differs, as for two candidates a few resolutions
  // apart, the larger one takes the track.
  BoundedVector<Scalar> logWeight(candidates.size(), 0.F, &pool);
  for (const auto j : byZ) {
    logWeight[j] = 2.F * std::log(candidates[j].vertex.weight);
  }
  const auto transverse = maxTransverse(candidates, byZ);
  detail::parallelFor(arena, 0, selected.size(), 256, [&](auto first, auto last) {
    for (auto i = first; i < last; ++i) {
      const auto index = selected[i];
      const auto& track = tracks[index];
      auto best = std::numeric_limits<Scalar>::infinity();
      for (const auto j : zRange(byZ, track.z, reachOf(track, transverse, cuts.tukeyChi2), vertexZ)) {
        const auto& candidate = candidates[j];
        if (track.time.contains(candidate.seed.time)) {
          const auto chi2 = Residual{track, candidate.seed.z}.chi2(candidate.point);
          if (chi2 >= 0.F && chi2 < cuts.tukeyChi2 && chi2 - logWeight[j] < best) {
            best = chi2 - logWeight[j];
            trackToVertex[index] = j;
          }
        }
      }
    }
  });

  // Preserve track order within each group for a deterministic fit.
  const auto members = groupMembers(static_cast<std::uint32_t>(candidates.size()), selected, trackToVertex, pool);
  detail::parallelFor(arena, 0, byZ.size(), 32, [&](auto first, auto last) {
    for (auto i = first; i < last; ++i) {
      const auto id = byZ[i];
      fit(tracks, members.of(id), beam, cuts, candidates[id], FitStart::Assigned);
    }
  });

  std::erase_if(byZ, [&](auto index) { return candidates[index].vertex.contributors < kMinContributors; });
  lap(&PrimaryVertexFitReport::assignSeconds);
  // Each track's owner after a stage, into its course.
  const auto owners = [&](std::uint32_t PrimaryVertexTrackAnatomy::* stage) {
    if (anatomy != nullptr) {
      for (const auto index : selected) {
        anatomy->tracks[index].*stage = trackToVertex[index];
      }
    }
  };
  owners(&PrimaryVertexTrackAnatomy::assigned);
  if (!options.trackTimes.empty()) {
    const auto splits = refineTimeSeeds(tracks, beam, cuts, selected, members.indices, members.offsets, options.trackTimes,
                                        candidates, byZ, trackToVertex, options.diagnostics.fineSeedDensity, arena, pool);
    owners(&PrimaryVertexTrackAnatomy::split);
    const auto moved = reassignWithTime(tracks, options.trackTimes, cuts, selected, beam, candidates, byZ, trackToVertex, arena, pool);
    if (report != nullptr) {
      report->timeSplits = splits;
      report->timeReassignments = moved;
    }
  } else {
    owners(&PrimaryVertexTrackAnatomy::split);
  }
  owners(&PrimaryVertexTrackAnatomy::reassigned);
  // A vertex whose tracks stronger ones take is their debris. A track is taken
  // when a stronger vertex (below) accepts it in space at a bunch crossing
  // its box holds -- its silicon rows' box when its vertex has no time: a
  // vertex whose crossing no two timed tracks agree on may stand on one TOF
  // row, which may be another particle's hit. A vertex left with fewer than
  // two tracks of its own is dropped; each of its taken tracks goes to the
  // most probable stronger vertex that stays (as the assignment weighs them),
  // the others to none. Decided on the owners after the time stage, without a
  // cascade.
  {
    const auto held = groupMembers(static_cast<std::uint32_t>(candidates.size()), selected, trackToVertex, pool);
    BoundedVector<std::uint32_t> inZ(byZ, &pool);
    detail::parallelSort(arena, inZ, [&](auto a, auto b) {
      return std::make_tuple(vertexZ(a), a) < std::make_tuple(vertexZ(b), b);
    });
    const auto inZTransverse = maxTransverse(candidates, inZ);
    const auto near = [&](std::uint32_t index) { return zRange(inZ, tracks[index].z, reachOf(tracks[index], inZTransverse, cuts.tukeyChi2), vertexZ); };
    // A vertex outranks another when its time stands and the other's does not,
    // else when it holds more tracks: two timed tracks that agree outweigh any
    // number of silicon ones, whose boxes span many crossings.
    const auto rank = [&](std::uint32_t j) { return std::make_pair(candidates[j].time.valid(), held.of(j).size()); };
    const auto takes = [&](std::uint32_t j, std::uint32_t taker, std::uint32_t index) {
      const auto& track = tracks[index];
      const auto& candidate = candidates[taker];
      const auto& box = candidates[j].time.valid() ? track.time : track.siliconTime;
      return taker != j && rank(taker) > rank(j) && box.contains(candidate.seed.time) && acceptsInSpace(track, candidate, cuts.tukeyChi2);
    };
    BoundedVector<std::uint8_t> dropped(candidates.size(), 0U, &pool);
    detail::parallelFor(arena, 0, byZ.size(), 32, [&](auto first, auto last) {
      for (auto i = first; i < last; ++i) {
        const auto j = byZ[i];
        std::uint32_t own = 0;
        for (const auto index : held.of(j)) {
          const auto takers = near(index);
          own += std::ranges::none_of(takers, [&](auto taker) { return takes(j, taker, index); }) ? 1U : 0U;
        }
        dropped[j] = own < kMinContributors ? 1U : 0U;
      }
    });
    detail::parallelFor(arena, 0, byZ.size(), 32, [&](auto first, auto last) {
      for (auto i = first; i < last; ++i) {
        const auto j = byZ[i];
        if (dropped[j] == 0U) {
          continue;
        }
        for (const auto index : held.of(j)) {
          auto best = std::numeric_limits<Scalar>::infinity();
          auto owner = kNone;
          for (const auto taker : near(index)) {
            if (dropped[taker] == 0U && takes(j, taker, index)) {
              const auto& candidate = candidates[taker];
              const auto cost = Residual{tracks[index], candidate.seed.z}.chi2(candidate.point) - 2.F * std::log(candidate.vertex.weight);
              if (cost < best) {
                best = cost;
                owner = taker;
              }
            }
          }
          trackToVertex[index] = owner;
        }
      }
    });
    BoundedVector<std::uint8_t> grown(candidates.size(), 0U, &pool);
    for (const auto j : byZ) {
      if (dropped[j] != 0U) {
        for (const auto index : held.of(j)) {
          if (const auto owner = trackToVertex[index]; owner != kNone) {
            grown[owner] = 1U;
          }
        }
      }
    }
    std::erase_if(byZ, [&](auto index) { return dropped[index] != 0U; });
    const auto regrouped = groupMembers(static_cast<std::uint32_t>(candidates.size()), selected, trackToVertex, pool);
    detail::parallelFor(arena, 0, byZ.size(), 32, [&](auto first, auto last) {
      for (auto i = first; i < last; ++i) {
        if (const auto id = byZ[i]; grown[id] != 0U) {
          fit(tracks, regrouped.of(id), beam, cuts, candidates[id], FitStart::Assigned);
        }
      }
    });
    std::erase_if(byZ, [&](auto index) { return candidates[index].vertex.contributors < kMinContributors; });
  }
  lap(&PrimaryVertexFitReport::timeSeconds);
  detail::parallelSort(arena, byZ, [&](auto a, auto b) {
    const auto& lhs = candidates[a].vertex;
    const auto& rhs = candidates[b].vertex;
    return std::tie(lhs.time.start, lhs.position[2], a) < std::tie(rhs.time.start, rhs.position[2], b);
  });
  // The published vertices in that order, then each track's final owner: a
  // track the owner's last fit gives no weight contributes to none.
  BoundedVector<std::uint32_t> outputIndex(candidates.size(), kNone, &pool);
  vertices.reserve(byZ.size());
  for (const auto index : byZ) {
    outputIndex[index] = static_cast<std::uint32_t>(vertices.size());
    const auto& candidate = candidates[index];
    const auto& fitted = candidate.vertex;
    auto& vertex = vertices.emplace_back();
    vertex.position = fitted.position;
    std::ranges::copy(fitted.covariance, vertex.covariance.begin());
    vertex.chi2 = fitted.chi2;
    vertex.timeBox = fitted.time;
    vertex.bcPS = static_cast<std::uint32_t>(psOfBC(fitted.bc));
    if (candidate.time.valid()) {
      vertex.t0PS = static_cast<Scalar>(candidate.time.timePS - static_cast<double>(vertex.bcPS));
      vertex.t0SigmaPS = static_cast<Scalar>(candidate.time.sigmaPS);
      vertex.t0Contributors = candidate.time.contributors;
    }
  }
  for (const auto index : selected) {
    auto& owner = trackToVertex[index];
    if (owner != kNone) {
      const auto& candidate = candidates[owner];
      const auto chi2 = Residual{tracks[index], candidate.seed.z}.chi2(candidate.point);
      owner = tracks[index].time.contains(candidate.seed.time) && tukeyWeight(chi2, cuts.tukeyChi2) > 0.F ? outputIndex[owner] : kNone;
      if (owner != kNone) {
        ++vertices[owner].contributors;
      }
    }
  }
  // The association: each vertex's tracks in track order.
  std::uint32_t first = 0;
  for (auto& vertex : vertices) {
    vertex.firstContributor = first;
    first += vertex.contributors;
  }
  contributors.resize(first);
  BoundedVector<std::uint32_t> next(vertices.size(), 0U, &pool);
  for (std::uint32_t i = 0; i < vertices.size(); ++i) {
    next[i] = vertices[i].firstContributor;
  }
  for (std::uint32_t index = 0; index < tracks.size(); ++index) {
    if (const auto owner = trackToVertex[index]; owner != kNone) {
      contributors[next[owner]++] = index;
    }
  }
  if (records != nullptr) {
    records->resize(candidates.size());
    for (std::uint32_t i = 0; i < candidates.size(); ++i) {
      auto& record = (*records)[i];
      record.parent = candidates[i].parent;
      record.finalContributors = record.suppressedBy == kNone ? candidates[i].vertex.contributors : 0U;
      record.output = outputIndex[i];
    }
  }
  if (anatomy != nullptr) {
    anatomy->candidates.resize(candidates.size());
    anatomy->formation.resize(candidates.size());
    for (std::uint32_t i = 0; i < candidates.size(); ++i) {
      auto& course = anatomy->candidates[i];
      course.last = stateOf(candidates[i]);
      course.timeSeedPS = candidates[i].timeSeedPS;
    }
    for (const auto index : selected) {
      anatomy->tracks[index].output = trackToVertex[index];
    }
  }
}

Scalar primary_vertex::spatialChi2(const PrimaryVertexTrack& track, Scalar seedZ, const Vec3F& point) { return Residual{track, seedZ}.chi2(point); }

} // namespace o2::gtrk

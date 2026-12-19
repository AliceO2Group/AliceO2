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

/// \file SecondaryVertexProducts.h
/// \brief The secondary vertexer's products (SecondaryVertex.h) from
///        `runSecondaryVertexing`'s candidates: a `SecondaryVertexSink` the
///        vertexer device and the bench's study both run, so that their
///        products, and digests, are the same.
///
/// Every fitted candidate whose fit converged is kept, in the candidates'
/// order: the pairs by group, positive, negative, channel; the cascades by
/// composite, group, track, channel, a tracked one with its own rows (its
/// fit the one with them); the three-body decays by seed, group, track,
/// channel. A cascade's composite is the pair record it took. With
/// `fullRecords` each kept one's full record too, and the rows' gate chi2.
/// Every array is from the caller's pool.

#ifndef GTRK_VERTEXING_SECONDARYVERTEXPRODUCTS_H_
#define GTRK_VERTEXING_SECONDARYVERTEXPRODUCTS_H_

#include "GenericTracking/Base/BoundedAllocator.h"
#include "GenericTracking/Tracking/Digest.h"
#include "GenericTracking/Tracking/TrackLabel.h"
#include "GenericTracking/Vertexing/MotherSearch.h"
#include "GenericTracking/Vertexing/SecondaryVertex.h"
#include "GenericTracking/Vertexing/SecondaryVertexing.h"

#include "SimulationDataFormat/MCCompLabel.h"

#include <array>
#include <cstdint>
#include <format>
#include <memory_resource>
#include <numeric>
#include <span>
#include <string>

namespace o2::gtrk
{

/// The products of a timeframe's secondary vertexing (see the file's
/// comment).
class SecondaryVertexProducts
{
 public:
  SecondaryVertexProducts(bool fullRecords, std::pmr::memory_resource& pool)
    : mFullRecords(fullRecords), mPairs(&pool), mCascades(&pool), mThreeBodies(&pool), mPairRecords(&pool), mCascadeRecords(&pool), mThreeBodyRecords(&pool), mCascadeRows(&pool), mCascadeRowChi2(&pool), mPairKept(&pool), mCascadeKept(&pool), mThreeBodyKept(&pool), mRowsKept(&pool), mRowChi2Kept(&pool), mCompositePair(&pool), mCompositeMass(&pool) {}

  // The sink (SecondaryVertexSink).
  void beginSlices(std::uint32_t slots)
  {
    while (mPairKept.size() < slots) {
      mPairKept.emplace_back();
      mCascadeKept.emplace_back();
      mThreeBodyKept.emplace_back();
      mRowsKept.emplace_back();
      mRowChi2Kept.emplace_back();
    }
  }
  void pairCut(const PairCandidate& /*pair*/) const {}
  void pairFitted(std::uint32_t slice, const PairCandidate& pair, const DecayCandidate& candidate, const DecayCandidateResult& result, const PairFit& fit)
  {
    if (result.fit.status != VertexFitStatus::kOk) {
      return;
    }
    auto& kept = mPairKept[slice].emplace_back();
    kept.record.pair = {.positive = pair.positive, .negative = pair.negative, .vertex = candidate.point, .channel = pair.channel};
    kept.composite = fit.composite;
    if (mFullRecords || kept.composite) {
      fillFit(kept.record.fit, result, pair.group, pair.sharedEnd);
    }
    if (mFullRecords) {
      fillPositions(std::span<float>{kept.record.position}, std::span<float>{}, result);
      fillMomenta(std::span<std::array<float, 3>>{kept.record.momenta}, result);
      fillCovariance(std::span<float>{kept.record.covariance}, 9U, result);
    }
  }
  [[nodiscard]] static bool sampleCascade(const SecondaryComposite& /*composite*/, std::uint32_t /*track*/, std::uint32_t /*channel*/) { return true; }
  void cascadeCut(const CascadeCandidate& /*cascade*/) const {}
  void cascadeFitted(std::uint32_t slice, const CascadeCandidate& cascade, const DecayCandidate& candidate, const DecayCandidateResult& result, const CascadeFit& fit, WorkspaceBuffer& /*workspace*/)
  {
    if (result.fit.status != VertexFitStatus::kOk) {
      return;
    }
    const auto& composite = *cascade.composite;
    auto& record = mCascadeKept[slice].emplace_back();
    // the rows a range of the slice's until its hand-off
    const auto rows = fit.tracked() ? fit.rows : std::span<const std::uint32_t>{};
    record.cascade = {.composite = mCompositePair[composite.index], .track = cascade.bachelor, .vertex = candidate.point, .channel = cascade.channel, .firstRow = static_cast<std::uint32_t>(mRowsKept[slice].size()), .rows = static_cast<std::uint32_t>(rows.size())};
    mRowsKept[slice].insert(mRowsKept[slice].end(), rows.begin(), rows.end());
    if (mFullRecords) {
      if (fit.tracked()) {
        mRowChi2Kept[slice].insert(mRowChi2Kept[slice].end(), fit.rowChi2.begin(), fit.rowChi2.end());
      }
      record.layers = fit.layers;
      record.pointChi2 = fit.pointChi2;
      fillFit(record.fit, result, cascade.group, cascade.sharedEnd);
      record.compositeMass = static_cast<float>(result.composites[0].mass);
      record.compositePairMass = mCompositeMass[composite.index];
      fillPositions(std::span<float>{record.position}, std::span<float>{record.compositePosition}, result);
      fillMomenta(std::span<std::array<float, 3>>{record.momenta}, result);
      fillCovariance(std::span<float>{record.covariance}, 15U, result);
    }
  }
  void seedCut(const SeedCandidate& /*seed*/) const {}
  void threeBodyCut(const ThreeBodyCandidate& /*candidate*/) const {}
  void threeBodyFitted(std::uint32_t slice, const ThreeBodyCandidate& threeBody, const DecayCandidate& candidate, const DecayCandidateResult& result, const ThreeBodyFit& /*fit*/)
  {
    if (result.fit.status != VertexFitStatus::kOk) {
      return;
    }
    auto& record = mThreeBodyKept[slice].emplace_back();
    record.threeBody = {.tracks = {threeBody.seed->positive, threeBody.seed->negative, threeBody.third}, .vertex = candidate.point, .channel = threeBody.channel};
    if (mFullRecords) {
      fillFit(record.fit, result, threeBody.group, threeBody.sharedEnd);
      fillPositions(std::span<float>{record.position}, std::span<float>{}, result);
      fillMomenta(std::span<std::array<float, 3>>{record.momenta}, result);
      fillCovariance(std::span<float>{record.covariance}, 12U, result);
    }
  }
  /// A slice's kept candidates into the products; the composites' pair
  /// records noted in their order.
  void endSlice(std::uint32_t slot)
  {
    for (const auto& one : mPairKept[slot]) {
      if (one.composite) {
        mCompositePair.push_back(static_cast<std::uint32_t>(mPairs.size()));
        mCompositeMass.push_back(one.record.fit.mass);
      }
      mPairs.push_back(one.record.pair);
      if (mFullRecords) {
        mPairRecords.push_back(one.record);
      }
    }
    mPairKept[slot].clear();
    const auto base = static_cast<std::uint32_t>(mCascadeRows.size());
    for (auto record : mCascadeKept[slot]) {
      record.cascade.firstRow += base;
      mCascades.push_back(record.cascade);
      if (mFullRecords) {
        mCascadeRecords.push_back(record);
      }
    }
    mCascadeRows.insert(mCascadeRows.end(), mRowsKept[slot].begin(), mRowsKept[slot].end());
    mCascadeRowChi2.insert(mCascadeRowChi2.end(), mRowChi2Kept[slot].begin(), mRowChi2Kept[slot].end());
    mCascadeKept[slot].clear();
    mRowsKept[slot].clear();
    mRowChi2Kept[slot].clear();
    for (const auto& record : mThreeBodyKept[slot]) {
      mThreeBodies.push_back(record.threeBody);
      if (mFullRecords) {
        mThreeBodyRecords.push_back(record);
      }
    }
    mThreeBodyKept[slot].clear();
  }

  /// The products (the full records empty without them).
  [[nodiscard]] std::span<const SecondaryPair> pairs() const { return mPairs; }
  [[nodiscard]] std::span<const SecondaryCascade> cascades() const { return mCascades; }
  [[nodiscard]] std::span<const SecondaryThreeBody> threeBodies() const { return mThreeBodies; }
  [[nodiscard]] std::span<const SecondaryPairRecord> pairRecords() const { return mPairRecords; }
  [[nodiscard]] std::span<const SecondaryCascadeRecord> cascadeRecords() const { return mCascadeRecords; }
  [[nodiscard]] std::span<const SecondaryThreeBodyRecord> threeBodyRecords() const { return mThreeBodyRecords; }
  [[nodiscard]] std::span<const std::uint32_t> cascadeRows() const { return mCascadeRows; }
  [[nodiscard]] std::span<const float> cascadeRowChi2() const { return mCascadeRowChi2; }
  [[nodiscard]] bool fullRecords() const { return mFullRecords; }

 private:
  struct KeptPair {
    SecondaryPairRecord record;
    bool composite = false;
  };

  static void fillFit(SecondaryFitColumns& columns, const DecayCandidateResult& result, std::uint32_t group, std::uint32_t sharedEnd)
  {
    columns.firstShared = group;
    columns.shared = sharedEnd - group;
    columns.chi2 = static_cast<float>(result.fit.chi2);
    columns.ndf = result.fit.ndf;
    columns.mass = static_cast<float>(result.kinematics.mass);
    columns.sMass = static_cast<float>(result.kinematics.sMass);
    if (result.hasPoint) {
      columns.length = static_cast<float>(result.flight.length);
      columns.sLength = static_cast<float>(result.flight.sLength);
      columns.cosPointing = static_cast<float>(result.flight.cosPointing);
    }
  }
  static void fillPositions(std::span<float> root, std::span<float> second, const DecayCandidateResult& result)
  {
    for (std::uint32_t k = 0; k < 3U; ++k) {
      root[k] = static_cast<float>(result.fit.vertices[0][k]);
      if (!second.empty()) {
        second[k] = static_cast<float>(result.fit.vertices[1][k]);
      }
    }
  }
  static void fillMomenta(std::span<std::array<float, 3>> momenta, const DecayCandidateResult& result)
  {
    for (std::uint32_t d = 0; d < momenta.size(); ++d) {
      for (std::uint32_t k = 0; k < 3U; ++k) {
        momenta[d][k] = static_cast<float>(result.fit.momenta[d][k]);
      }
    }
  }
  static void fillCovariance(std::span<float> packed, std::uint32_t parameters, const DecayCandidateResult& result)
  {
    for (std::uint32_t row = 0; row < parameters; ++row) {
      for (std::uint32_t column = 0; column <= row; ++column) {
        packed[covIndex(row, column)] = static_cast<float>(result.fit.covarianceAt(row, column));
      }
    }
  }

  bool mFullRecords = false;
  BoundedVector<SecondaryPair> mPairs;
  BoundedVector<SecondaryCascade> mCascades;
  BoundedVector<SecondaryThreeBody> mThreeBodies;
  BoundedVector<SecondaryPairRecord> mPairRecords;                       ///< with full records
  BoundedVector<SecondaryCascadeRecord> mCascadeRecords;                 ///< with full records
  BoundedVector<SecondaryThreeBodyRecord> mThreeBodyRecords;             ///< with full records
  BoundedVector<std::uint32_t> mCascadeRows;                             ///< the tracked cascades' own rows
  BoundedVector<float> mCascadeRowChi2;                                  ///< with full records: their gate chi2
  BoundedVector<BoundedVector<KeptPair>> mPairKept;                      ///< per slot, the slice's in it
  BoundedVector<BoundedVector<SecondaryCascadeRecord>> mCascadeKept;     ///< per slot, the slice's in it
  BoundedVector<BoundedVector<SecondaryThreeBodyRecord>> mThreeBodyKept; ///< per slot, the slice's in it
  BoundedVector<BoundedVector<std::uint32_t>> mRowsKept;                 ///< per slot, the slice's in it
  BoundedVector<BoundedVector<float>> mRowChi2Kept;                      ///< per slot, the slice's in it
  BoundedVector<std::uint32_t> mCompositePair;                           ///< per composite: its pair record
  BoundedVector<float> mCompositeMass;                                   ///< per composite: its pair fit's mass
};

/// What a timeframe's secondary vertexing did and made, one line: the
/// candidates by cut, the converged fits, the composites by `compositeCut`,
/// the cascades with own rows and the tracked, the products' sizes and
/// digests (`recordsDigest`; the full records' and the rows' gate chi2's 0
/// without them). The vertexer device and the bench's study print it alike.
[[nodiscard]] inline std::string describeSecondaryVertexing(const SecondaryVertexReport& report, const SecondaryVertexProducts& products)
{
  const auto& p = report.pairCuts;
  const auto& c = report.cascadeCuts;
  const auto& k = report.compositeCuts;
  const auto& t = report.threeBodyCuts;
  const auto all = [](const auto& counts) { return std::accumulate(counts.begin(), counts.end(), std::uint64_t{0}); };
  const auto by = [](const auto& counts, SecondaryVertexCut cut) { return counts[static_cast<std::size_t>(cut)]; };
  using enum SecondaryVertexCut;
  return std::format(
    "secondary vertexing: pair candidates {} -- {} passed, refused {} without a start, {} by the z gap, {} by qT, {} behind the vertices, {} by the mass; {} converged, as composites {} taken, refused {} by the mass, {} ahead of a leg; "
    "cascade candidates {} -- {} passed, refused {} without a start, {} by qT, {} by the mass; {} converged, {} with own rows, {} tracked; "
    "seeds {}, {} kept; three-body candidates {} -- {} passed, refused {} without a start, {} by qT, {} behind the vertices, {} by the mass; {} converged; "
    "products {} pairs, {} cascades, {} three-body decays, {} cascade rows; digests pairs {:016x}, cascades {:016x}, three-body decays {:016x}, cascade rows {:016x}, pair records {:016x}, cascade records {:016x}, three-body records {:016x}, rows' gate chi2 {:016x}",
    all(p), by(p, kPassed), by(p, kNoStart), by(p, kGapZ), by(p, kQT), by(p, kBehind), by(p, kMass), report.pairsConverged, k[0], k[1], k[2],
    all(c), by(c, kPassed), by(c, kNoStart), by(c, kQT), by(c, kMass), report.cascadesConverged, report.cascadesWithRows, report.cascadesTracked,
    report.seeds, report.seedsKept, all(t), by(t, kPassed), by(t, kNoStart), by(t, kQT), by(t, kBehind), by(t, kMass), report.threeBodiesConverged,
    products.pairs().size(), products.cascades().size(), products.threeBodies().size(), products.cascadeRows().size(), recordsDigest(products.pairs()), recordsDigest(products.cascades()), recordsDigest(products.threeBodies()), recordsDigest(products.cascadeRows()),
    products.fullRecords() ? recordsDigest(products.pairRecords()) : 0U, products.fullRecords() ? recordsDigest(products.cascadeRecords()) : 0U, products.fullRecords() ? recordsDigest(products.threeBodyRecords()) : 0U, products.fullRecords() ? recordsDigest(products.cascadeRowChi2()) : 0U);
}

/// The products' MC labels (DataSpecs.h's kSecondaryPairMCTruth and
/// kSecondaryCascadeMCTruth), the vertexer device's and the bench's study's
/// alike: per pair record its positive's and its negative's track label,
/// per cascade record its own track's (its composite's are its pair
/// record's) and its own rows' by the tracks' rule (unset untracked), per
/// three-body record its three tracks' in its order;
/// \a trackLabels per track (TrackLabel.h's `trackLabel`),
/// \a rowParticlesOf(row) a row's particles (`RowParticles`), the rows of
/// layout \a Det's measurements. Whether a
/// record is a true decay is not in them: that needs the MC decay trees, the
/// analysis's (see SecondaryVertex.h).
struct SecondaryVertexLabels {
  BoundedVector<o2::MCCompLabel> pairs;       ///< two per pair record: positive, negative
  BoundedVector<o2::MCCompLabel> cascades;    ///< two per cascade record: its own track, its own rows
  BoundedVector<o2::MCCompLabel> threeBodies; ///< three per three-body record: its tracks
};

template <DetectorLayout Det, typename RowParticlesOf>
[[nodiscard]] SecondaryVertexLabels secondaryVertexLabels(const SecondaryVertexProducts& products, std::span<const o2::MCCompLabel> trackLabels, const RowParticlesOf& rowParticlesOf, std::pmr::memory_resource& pool)
{
  SecondaryVertexLabels out{.pairs = BoundedVector<o2::MCCompLabel>(&pool), .cascades = BoundedVector<o2::MCCompLabel>(&pool), .threeBodies = BoundedVector<o2::MCCompLabel>(&pool)};
  out.pairs.reserve(2U * products.pairs().size());
  for (const auto& pair : products.pairs()) {
    out.pairs.push_back(trackLabels[pair.positive]);
    out.pairs.push_back(trackLabels[pair.negative]);
  }
  out.cascades.reserve(2U * products.cascades().size());
  const auto rows = products.cascadeRows();
  std::array<RowParticles, MotherRows<Det>::kLayers> particles{};
  std::array<std::uint32_t, MotherRows<Det>::kLayers> order{};
  for (const auto& cascade : products.cascades()) {
    out.cascades.push_back(trackLabels[cascade.track]);
    for (std::uint32_t k = 0; k < cascade.rows; ++k) {
      particles[k] = rowParticlesOf(rows[cascade.firstRow + k]);
      order[k] = k;
    }
    out.cascades.push_back(cascade.rows == 0U ? o2::MCCompLabel{} : trackLabel(trackParticle(particles, std::span<const std::uint32_t>{order.data(), cascade.rows})));
  }
  out.threeBodies.reserve(3U * products.threeBodies().size());
  for (const auto& threeBody : products.threeBodies()) {
    for (const auto t : threeBody.tracks) {
      out.threeBodies.push_back(trackLabels[t]);
    }
  }
  return out;
}

/// The labels' digests (`recordsDigest`), one line; the vertexer device and
/// the bench's study print it alike.
[[nodiscard]] inline std::string describeSecondaryVertexLabels(const SecondaryVertexLabels& labels)
{
  return std::format("secondary vertexing MC labels: {} pair labels, {} cascade labels, {} three-body labels; digests pair labels {:016x}, cascade labels {:016x}, three-body labels {:016x}", labels.pairs.size(), labels.cascades.size(), labels.threeBodies.size(),
                     recordsDigest(labels.pairs), recordsDigest(labels.cascades), recordsDigest(labels.threeBodies));
}

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_SECONDARYVERTEXPRODUCTS_H_

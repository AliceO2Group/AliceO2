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

/// \file DecayFinderStudy.h
/// \brief A V0 finder on the tracker's tracks with the primary vertex and the
///        association mocked from the MC, held to the MC decays.
///
/// The tracks and their primary vertices (`FinderGroups`,
/// `GTRKDecay.vertexerAssociation`): perfect -- every committed track
/// associated to its collision's mocked primary vertex (`mockAssociation`:
/// the collision of its good particle, a fake's of its majority particle;
/// the vertex a fit of the primaries made at the MC vertex), one of noise
/// only to none -- or the vertexer's: its vertices, each track with every one
/// its association box holds, a pair formed where its tracks share one and
/// pointed at the shared one its fit points at best. A track flagged as its
/// vertex's contributor (`TrackFlag::kPrimaryVertexContributor`) is not
/// combined unless `GTRKDecay.combineContributors`. Charm runs with the perfect association alone. The tracks go by
/// their published index (`TrackStore::flatten`), as the secondary vertexer
/// reads them.
///
/// The V0s and cascades are the secondary vertexing's (SecondaryVertexing.h,
/// `runSecondaryVertexing` under GTRKSVertex<DET>): no PID, every associated
/// track refitted as a pion, a proton and a kaon (DaughterTable.h); every
/// opposite-charge pair of a group under every V0 hypothesis (K0S -> pi+ pi-,
/// Lambda -> p pi-, anti-Lambda -> anti-p pi+) a candidate, fitted
/// (DecayCandidateFit.h) if it passes the cuts before the fit, the refused
/// ones counted by reason. The study writes every fitted one, its legs'
/// displacement S^2 (its impact parameters' significance against its
/// candidate's point at its perigee, `displacement`), the fit and its
/// observables beside it for the analysis to select on, and its MC truth.
/// The groups go in blocks, each block's records written before the next is
/// fitted, so the memory is a block's.
///
/// Records: one per candidate (`DecayFinderCandidateRecord`): its MC class,
/// whether its species are its tracks' true ones (`pidMatch`: perfect PID
/// keeps those alone) and how many of its tracks are primaries (a perfect
/// rejection of primaries keeps none), its legs' S^2, the start's and the
/// legs' innermost radii, the helices' gaps at the start, the fit and its
/// observables. One per MC V0 decaying into its two charged daughters
/// (`DecayFinderDecayRecord`, a second file beside the first, `-decays`):
/// the first stage that lost it, its legs' S^2 under their true species,
/// its own candidate's fit and its vertex against the MC decay point. One
/// per track the pairing takes (`DecayFinderLegRecord`, `-legs`): what a
/// selection of single tracks could read, its MC class; the candidates'
/// records name their tracks by the same index.
///
/// Cascades (CascadeFinder.h): the Lambda candidates a cascade takes, each
/// with every bachelor of its groups; records per candidate (`-cascades`)
/// and per MC cascade (`-cascadeDecays`).
///
/// Charm (CharmFinder.h): D0, D+, Ds+ and Lambda_c+ and their conjugates
/// from every combination of a collision's tracks of the hypothesis's
/// charges; records per candidate (`-charm`) and per MC decay
/// (`-charmDecays`).

#ifndef GTRK_STUDY_DECAYFINDERSTUDY_H_
#define GTRK_STUDY_DECAYFINDERSTUDY_H_

#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Tracking/TrackLabel.h"
#include "GenericTracking/Workflow/PVertexParam.h"
#include "GenericTracking/Workflow/SVertexParam.h"
#include "GenericTracking/WorkflowTRK/ConditionsTRK.h"
#include "GenericTracking/GPU/DeviceBackend.h"
#include "GenericTracking/GPU/DeviceContext.h"
#include "GenericTracking/Study/CascadeFinder.h"
#include "GenericTracking/Study/CharmFinder.h"
#include "GenericTracking/Study/DecayCandidates.h"
#include "GenericTracking/Study/DecayParam.h"
#include "GenericTracking/Study/DecayStudyTools.h"
#include "GenericTracking/Study/MCTruth.h"
#include "GenericTracking/Study/PrimaryVertexStudy.h"
#include "GenericTracking/Study/RecordWriter.h"
#include "GenericTracking/Study/StateTruth.h"
#include "GenericTracking/Study/StudyChains.h"
#include "GenericTracking/Study/ThreeBodyFinder.h"
#include "GenericTracking/Study/TruthEvent.h"
#include "GenericTracking/Study/TruthFit.h"
#include "GenericTracking/Vertexing/DaughterTable.h"
#include "GenericTracking/Vertexing/DecayCandidateFit.h"
#include "GenericTracking/Vertexing/GPU/DeviceSecondaryVertexFitter.h"
#include "GenericTracking/Vertexing/PrimaryVertexing.h"
#include "GenericTracking/Vertexing/SecondaryVertexProducts.h"
#include "GenericTracking/Vertexing/SecondaryVertexing.h"

#include "CommonConstants/PhysicsConstants.h"
#include "SimulationDataFormat/MCCompLabel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace o2::gtrk::study
{

/// A candidate's MC class (`DecayFinderCandidateRecord::truthClass`), one of:
enum class FinderClass : std::uint8_t {
  kTrue = 1,        ///< an MC V0's own pair under its own hypothesis, charges right
  kOtherHypothesis, ///< an MC V0's own pair under another hypothesis (a Lambda fitted as K0S)
  kWrongCharge,     ///< an MC V0's own pair, a track's reconstructed charge wrong
  kOtherDecay,      ///< both tracks from one mother that is no V0 of the hypotheses (a rho0, a Dalitz decay)
  kOneLeg,          ///< one track from an MC V0, the other not
  kCombinatorial,   ///< no common mother, every track with a good particle
  kFake             ///< a track without a good particle
};

/// Where an MC V0 was lost (`DecayFinderDecayRecord::stage`), the first of:
enum class FinderStage : std::uint8_t {
  kFound = 0,      ///< its own candidate was fitted
  kNotFound,       ///< a daughter has no good track
  kContributor,    ///< a daughter's track entered its primary vertex's fit: not combined without `combineContributors`
  kRefitFailed,    ///< a daughter's refit under its true species failed
  kNoPoint,        ///< its collision has no mocked primary vertex
  kCarryFailed,    ///< a daughter's carry to the point failed
  kWrongCharge,    ///< a daughter's good tracks all of the wrong reconstructed charge (a looper's way back, reconstructed outgoing); taken with kNotFound
  kNoStart,        ///< the helices give no start
  kFitFailed,      ///< the fit failed
  kNoSharedVertex, ///< the vertexer's association: its daughters' tracks share no vertex, never paired
  kPreselection    ///< its pair failed a cut before the fit (`DecayFinderDecayRecord::preselection`)
};

/// One candidate (`DecayFinderStudy`).
struct DecayFinderCandidateRecord {
  static constexpr std::string_view kName = "decayFinderCandidate";
  std::uint32_t timeframe = 0U;
  std::uint64_t collision = 0U;
  std::uint8_t hypothesis = 0U; ///< its pair channel (`secondaryVertexChannels`)
  std::uint8_t truthClass = 0U; ///< FinderClass
  std::uint8_t pidMatch = 0U;   ///< every slot's species its track's true one
  std::uint8_t primaries = 0U;  ///< its tracks whose particle is a physical primary
  std::uint64_t mother = 0U;    ///< the common MC mother, 0 without one
  std::int32_t motherPdg = 0;
  std::uint32_t trackPositive = 0U; ///< its tracks' published indices (`DecayFinderLegRecord::track`)
  std::uint32_t trackNegative = 0U;
  float s2Positive = 0.F; ///< the legs' displacement S^2
  float s2Negative = 0.F;
  float ptPositive = 0.F; ///< the legs' entries' pT [GeV]
  float ptNegative = 0.F;
  float firstPositive = 0.F; ///< the legs' innermost measurements' transverse radii [cm]
  float firstNegative = 0.F;
  float startRadius = 0.F; ///< the start's transverse radius [cm], 0 without one
  /// The legs' helices at the start (`approachOf`): the gap between their
  /// transverse circles (0 where they cross) and between their z [cm]; NaN
  /// without a start.
  float gapXY = std::numeric_limits<float>::quiet_NaN();
  float gapZ = std::numeric_limits<float>::quiet_NaN();
  /// Each leg at the start: its innermost state's cot(theta) and that one's
  /// sigma, and the transverse path along its helix from the start to its
  /// innermost measurement (`approachOf`'s turn over the curvature; z there is
  /// z at the start plus path times cot(theta)) [cm]; NaN without a start.
  float cotThetaPositive = std::numeric_limits<float>::quiet_NaN();
  float cotThetaNegative = std::numeric_limits<float>::quiet_NaN();
  float sigmaCotThetaPositive = std::numeric_limits<float>::quiet_NaN();
  float sigmaCotThetaNegative = std::numeric_limits<float>::quiet_NaN();
  float pathPositive = std::numeric_limits<float>::quiet_NaN();
  float pathNegative = std::numeric_limits<float>::quiet_NaN();
  /// Before the fit, from the legs' momenta at the start (`momentumAt`): the
  /// pair's mass under the hypothesis [GeV], its Armenteros-Podolanski qT
  /// [GeV] and alpha, the best cosine of pointing of its momentum against the
  /// start's direction from the shared groups' points; the legs' times at the
  /// start from their TOF hits (`timeAt`), positive less negative, and that
  /// difference's sigma [ps], NaN without a TOF row on either leg.
  float preMass = std::numeric_limits<float>::quiet_NaN();
  float preQT = std::numeric_limits<float>::quiet_NaN();
  float preAlpha = std::numeric_limits<float>::quiet_NaN();
  float preCosPointing = std::numeric_limits<float>::quiet_NaN();
  float preFlight = std::numeric_limits<float>::quiet_NaN(); ///< the start's flight along the pair's momentum from the shared groups' points in its sigma, the largest (`startFlight`)
  float tofDeltaPS = std::numeric_limits<float>::quiet_NaN();
  float tofSigmaPS = std::numeric_limits<float>::quiet_NaN();
  FitColumns fit{};
  float radius = 0.F;                                    ///< the vertex's transverse radius [cm]
  float alpha = std::numeric_limits<float>::quiet_NaN(); ///< the fit's Armenteros-Podolanski variables (`armenteros`); NaN unfitted
  float qT = std::numeric_limits<float>::quiet_NaN();    ///< [GeV]
  std::uint8_t ahead = 0U;                               ///< its legs whose first measurement lies behind the fitted vertex (`leavesAhead`)
  /// The association (`GTRKDecay.vertexerAssociation`): the groups its two
  /// tracks share -- 1 with the perfect one --, the vertexer's vertex it
  /// points at best (-1 for the perfect association or none), and, where its
  /// tracks have a common mother, whether a shared group is that mother's
  /// collision and whether the chosen one is (-1 without a common mother).
  /// `collision` is the chosen group's MC collision.
  std::uint16_t shared = 0U;
  std::int32_t vertex = -1;
  std::int8_t rightShared = -1;
  std::int8_t chosenRight = -1;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("collision", collision);
    visit("hypothesis", hypothesis);
    visit("truthClass", truthClass);
    visit("pidMatch", pidMatch);
    visit("trackPositive", trackPositive);
    visit("trackNegative", trackNegative);
    visit("primaries", primaries);
    visit("mother", mother);
    visit("motherPdg", motherPdg);
    visit("s2Positive", s2Positive);
    visit("s2Negative", s2Negative);
    visit("ptPositive", ptPositive);
    visit("ptNegative", ptNegative);
    visit("firstPositive", firstPositive);
    visit("firstNegative", firstNegative);
    visit("startRadius", startRadius);
    visit("gapXY", gapXY);
    visit("gapZ", gapZ);
    visit("cotThetaPositive", cotThetaPositive);
    visit("cotThetaNegative", cotThetaNegative);
    visit("sigmaCotThetaPositive", sigmaCotThetaPositive);
    visit("sigmaCotThetaNegative", sigmaCotThetaNegative);
    visit("pathPositive", pathPositive);
    visit("pathNegative", pathNegative);
    visit("preMass", preMass);
    visit("preQT", preQT);
    visit("preAlpha", preAlpha);
    visit("preCosPointing", preCosPointing);
    visit("preFlight", preFlight);
    visit("tofDeltaPS", tofDeltaPS);
    visit("tofSigmaPS", tofSigmaPS);
    fit.columns(visit);
    visit("radius", radius);
    visit("alpha", alpha);
    visit("qT", qT);
    visit("ahead", ahead);
    visit("shared", shared);
    visit("vertex", vertex);
    visit("rightShared", rightShared);
    visit("chosenRight", chosenRight);
  }
};

/// What a grouped track is in the MC (`DecayFinderLegRecord`).
enum class LegClass : std::uint8_t {
  kFake = 0, ///< without a good particle
  kPrimary,  ///< a physical primary
  kTarget,   ///< a daughter of an MC decay the channels look for: a pair's, a cascade's or a three-body decay's track
  kDecay,    ///< another decay's
  kMaterial  ///< the detector's (hadronic interactions, conversions not looked for, delta rays, ...)
};

/// One track the pairing takes (a file of its own, `-legs`): in a group, a
/// primary vertex's contributor or not as `GTRKDecay.combineContributors`
/// has it -- what a selection of single tracks before the pairing could
/// read, its MC class beside. The candidates' records name their tracks
/// (`trackPositive`, ...) by the same index.
struct DecayFinderLegRecord {
  static constexpr std::string_view kName = "decayFinderLeg";
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t timeframe = 0U;
  std::uint32_t track = 0U;     ///< its published index
  std::uint8_t truthClass = 0U; ///< LegClass
  std::int32_t pdg = 0;         ///< its particle's, 0 for a fake
  std::int32_t motherPdg = 0;   ///< its particle's mother's, 0 for none
  std::int8_t charge = 0;
  float pt = kNaN;          ///< at its innermost state, as a unit charge [GeV]
  float tanLambda = kNaN;   ///< there
  float firstRadius = kNaN; ///< its innermost measurement's transverse radius [cm]
  std::uint16_t rows = 0U;
  float chi2 = kNaN; ///< the inward pass's
  std::int16_t ndf = 0;
  std::uint8_t iteration = 0U; ///< the iteration that found it
  std::uint8_t kinks = 0U;
  std::uint8_t tof = 0U;     ///< whether it has a TOF row
  std::uint16_t groups = 0U; ///< the groups it is in
  float s2Min = kNaN;        ///< its displacement S^2 against its groups' points, the least over them and its species (`displacement`)

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("track", track);
    visit("truthClass", truthClass);
    visit("pdg", pdg);
    visit("motherPdg", motherPdg);
    visit("charge", charge);
    visit("pt", pt);
    visit("tanLambda", tanLambda);
    visit("firstRadius", firstRadius);
    visit("rows", rows);
    visit("chi2", chi2);
    visit("ndf", ndf);
    visit("iteration", iteration);
    visit("kinks", kinks);
    visit("tof", tof);
    visit("groups", groups);
    visit("s2Min", s2Min);
  }
};

/// One primary vertex of the vertexer's association (`vertexerGroups`, a
/// file of its own, `-vertices`): its fit, its contributors, its MC
/// collision -- the one most of its contributors' particles belong to
/// (`primaryVertexLabels`) and their fraction -- and that collision's MC
/// vertex; NaN without one.
struct DecayFinderVertexRecord {
  static constexpr std::string_view kName = "decayFinderVertex";
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t timeframe = 0U;
  std::uint32_t vertex = 0U;
  std::uint32_t contributors = 0U;
  std::uint32_t t0Contributors = 0U;
  std::uint64_t collision = 0U; ///< FinderGroups::kNoCollision without one
  float fraction = 0.F;
  float x = 0.F; ///< [cm]
  float y = 0.F;
  float z = 0.F;
  float sX = 0.F; ///< sqrt of the covariance's diagonal [cm]
  float sY = 0.F;
  float sZ = 0.F;
  float cXY = 0.F; ///< the covariance's xy [cm^2]
  float chi2 = 0.F;
  float mcX = kNaN; ///< [cm]
  float mcY = kNaN;
  float mcZ = kNaN;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("vertex", vertex);
    visit("contributors", contributors);
    visit("t0Contributors", t0Contributors);
    visit("collision", collision);
    visit("fraction", fraction);
    visit("x", x);
    visit("y", y);
    visit("z", z);
    visit("sX", sX);
    visit("sY", sY);
    visit("sZ", sZ);
    visit("cXY", cXY);
    visit("chi2", chi2);
    visit("mcX", mcX);
    visit("mcY", mcY);
    visit("mcZ", mcZ);
  }
};

/// One MC V0 (`DecayFinderStudy`).
struct DecayFinderDecayRecord {
  static constexpr std::string_view kName = "decayFinderDecay";
  std::uint32_t timeframe = 0U;
  std::uint64_t particle = 0U;
  std::int32_t pdg = 0;
  float decayR = 0.F; ///< the MC decay point's transverse radius [cm]
  float pt = 0.F;     ///< the mother's at production [GeV]
  float eta = 0.F;    ///< the mother's pseudorapidity and rapidity at production (`rapiditiesOf`)
  float y = 0.F;
  float ptPositive = 0.F; ///< the daughters' at production [GeV]
  float ptNegative = 0.F;
  std::uint8_t stage = 0U; ///< FinderStage
  float s2Positive = std::numeric_limits<float>::quiet_NaN();
  float s2Negative = std::numeric_limits<float>::quiet_NaN();
  FitColumns fit{};                                      ///< its own candidate's, status 0 without one
  float alpha = std::numeric_limits<float>::quiet_NaN(); ///< its own candidate's Armenteros-Podolanski variables (`armenteros`)
  float qT = std::numeric_limits<float>::quiet_NaN();    ///< [GeV]
  ResidualColumns residuals{};
  float opening = 0.F; ///< the daughters' MC opening angle at production [rad]
  /// Its own legs' tracks (both found): their rows; with their refits under
  /// the true species, those refits' innermost states against the MC
  /// crossing there (`stateTruth`), pulls of loc0, loc1, phi, theta, q/p;
  /// NaN without the crossing.
  std::uint8_t rowsPositive = 0U;  ///< its own leg's track: rows
  std::uint8_t wrongPositive = 0U; ///< its rows not of the daughter (`RowParticles::carries`)
  std::uint8_t layerPositive = 0U; ///< its innermost row's layer
  std::uint8_t rowsNegative = 0U;  ///< its own leg's track: rows
  std::uint8_t wrongNegative = 0U; ///< its rows not of the daughter (`RowParticles::carries`)
  std::uint8_t layerNegative = 0U; ///< its innermost row's layer
  static constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  float pullLoc0Positive = nan;
  float pullLoc1Positive = nan;
  float pullPhiPositive = nan;
  float pullThetaPositive = nan;
  float pullQOverPPositive = nan; ///< charge-signed: positive where |q/p| is too large (the momentum too small)
  float dpRelPositive = nan;      ///< fitted momentum over the MC's, less 1
  float pullLoc0Negative = nan;
  float pullLoc1Negative = nan;
  float pullPhiNegative = nan;
  float pullThetaNegative = nan;
  float pullQOverPNegative = nan; ///< charge-signed: positive where |q/p| is too large (the momentum too small)
  float dpRelNegative = nan;      ///< fitted momentum over the MC's, less 1
  /// Each leg's refit under its true species in the daughter table: its
  /// status (PropagationStatus, 0 ok), the pass that failed (FitPass), the
  /// layer of the measurement it failed at and how many rows the leg holds
  /// (255 without the leg's track or a failure).
  std::uint8_t refitStatusPositive = 255U;
  std::uint8_t refitStatusNegative = 255U;
  std::uint8_t refitPassPositive = 255U;
  std::uint8_t refitPassNegative = 255U;
  std::uint8_t refitLayerPositive = 255U;
  std::uint8_t refitLayerNegative = 255U;
  /// Its own candidate's association (`DecayFinderCandidateRecord`'s), 0 and
  /// -1 without one; the cut before the fit its own candidate failed
  /// (`SecondaryVertexCut`).
  std::uint8_t preselection = 0U;
  std::uint8_t ahead = 0U; ///< its own candidate's legs whose first measurement lies behind its fitted vertex (`leavesAhead`)
  std::uint16_t shared = 0U;
  std::int32_t vertex = -1;
  std::int8_t rightShared = -1;
  std::int8_t chosenRight = -1;
  /// Why its own candidate's vertex choice went as it did (converged, its
  /// collision's vertex among the shared ones; NaN otherwise): the cosine of
  /// pointing at its collision's vertex (the choice took the largest among
  /// the shared ones), that vertex's z less the MC production point's, the
  /// chosen vertex's z less that vertex's [cm], and the angle between the
  /// fitted momentum and the MC mother's [rad].
  float cosPointingRight = nan;
  float dzRightVertex = nan;
  float dzChosenRight = nan;
  float directionError = nan;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("particle", particle);
    visit("pdg", pdg);
    visit("decayR", decayR);
    visit("pt", pt);
    visit("eta", eta);
    visit("y", y);
    visit("ptPositive", ptPositive);
    visit("ptNegative", ptNegative);
    visit("stage", stage);
    visit("s2Positive", s2Positive);
    visit("s2Negative", s2Negative);
    fit.columns(visit);
    visit("alpha", alpha);
    visit("qT", qT);
    residuals.columns(visit);
    visit("opening", opening);
    visit("rowsPositive", rowsPositive);
    visit("wrongPositive", wrongPositive);
    visit("layerPositive", layerPositive);
    visit("pullLoc0Positive", pullLoc0Positive);
    visit("pullLoc1Positive", pullLoc1Positive);
    visit("pullPhiPositive", pullPhiPositive);
    visit("pullThetaPositive", pullThetaPositive);
    visit("pullQOverPPositive", pullQOverPPositive);
    visit("dpRelPositive", dpRelPositive);
    visit("rowsNegative", rowsNegative);
    visit("wrongNegative", wrongNegative);
    visit("layerNegative", layerNegative);
    visit("pullLoc0Negative", pullLoc0Negative);
    visit("pullLoc1Negative", pullLoc1Negative);
    visit("pullPhiNegative", pullPhiNegative);
    visit("pullThetaNegative", pullThetaNegative);
    visit("pullQOverPNegative", pullQOverPNegative);
    visit("dpRelNegative", dpRelNegative);
    visit("refitStatusPositive", refitStatusPositive);
    visit("refitStatusNegative", refitStatusNegative);
    visit("refitPassPositive", refitPassPositive);
    visit("refitPassNegative", refitPassNegative);
    visit("refitLayerPositive", refitLayerPositive);
    visit("refitLayerNegative", refitLayerNegative);
    visit("preselection", preselection);
    visit("ahead", ahead);
    visit("shared", shared);
    visit("vertex", vertex);
    visit("rightShared", rightShared);
    visit("chosenRight", chosenRight);
    visit("cosPointingRight", cosPointingRight);
    visit("dzRightVertex", dzRightVertex);
    visit("dzChosenRight", dzChosenRight);
    visit("directionError", directionError);
  }
};

namespace decay_finder_detail
{

/// Where a leg's columns of a `DecayFinderDecayRecord` go.
struct LegTruth {
  std::uint8_t* rows = nullptr;
  std::uint8_t* wrong = nullptr;
  std::uint8_t* layer = nullptr;
  std::array<float*, 5> pulls{};
  float* dpRel = nullptr;
};

/// \a path with \a tag before its extension.
[[nodiscard]] inline std::string taggedPath(const std::string& path, std::string_view tag)
{
  const auto dot = path.rfind('.');
  return path.substr(0, dot) + std::string{tag} + path.substr(dot);
}

/// The tracker's tracks as the tracking device publishes them
/// (`TrackStore::flatten`), by their published index: their records, their
/// rows, and each one's index in the store.
template <DetectorLayout Det>
struct FinderTracks {
  std::vector<TrackRecord<Det>> records;
  FlatReferences<Det> rows;
  std::vector<std::uint32_t> row;   ///< per reference: its row
  std::vector<std::uint32_t> order; ///< per track: its index in the store

  /// Track \a t's rows in path order.
  [[nodiscard]] std::span<const std::uint32_t> rowsOf(std::uint32_t t) const { return std::span<const std::uint32_t>{row}.subspan(rows.offsets[t], rows.offsets[t + 1U] - rows.offsets[t]); }
};

/// \a store's tracks published (`FinderTracks`).
template <DetectorLayout Det>
[[nodiscard]] FinderTracks<Det> finderTracks(const TrackStore<Det>& store)
{
  FinderTracks<Det> out;
  store.flatten(out.records, out.rows.offsets, out.rows.references);
  out.order = store.publicationOrder();
  out.row.reserve(out.rows.references.size());
  for (const auto& reference : out.rows.references) {
    out.row.push_back(reference.row);
  }
  return out;
}

/// \a association, of the store's tracks, by the published index of
/// \a tracks.
template <DetectorLayout Det>
[[nodiscard]] TrackAssociation publishedAssociation(TrackAssociation association, const FinderTracks<Det>& tracks)
{
  TrackAssociation out{.particle = {}, .fake = {}, .flags = {}, .vertices = std::move(association.vertices)};
  for (const auto t : tracks.order) {
    out.particle.push_back(association.particle[t]);
    out.fake.push_back(association.fake[t]);
    out.flags.push_back(association.flags[t]);
  }
  return out;
}

/// The decay finder's groups of tracks (SecondaryVertexing.h's), the
/// association (`GTRKDecay.vertexerAssociation`): a pair is formed in the
/// first group both its tracks belong to and pointed at the best of the
/// groups they share (its fit's flight from each point, the largest cosine
/// of pointing). The perfect association: a group per MC collision with a
/// track, each track in its particle's. The vertexer's: a group per vertex
/// in nominal bunch-crossing order, each track in the consecutive ones its
/// association box holds (`secondaryVertexGroups`). A
/// contributor is in no group, with `combineContributors` in its own
/// vertex's (its collision's).
struct FinderGroups {
  static constexpr std::uint64_t kNoCollision = std::numeric_limits<std::uint64_t>::max();
  SecondaryVertexGroups groups;
  std::vector<std::uint64_t> collision; ///< per group: its MC collision (the vertexer's: its vertex's label), kNoCollision for none
  std::vector<std::int32_t> vertex;     ///< per group: the vertexer's vertex, -1 for the perfect association
  /// The vertexer's, against the MC; none for the perfect association.
  std::vector<DecayFinderVertexRecord> vertices{}; // NOLINT(readability-redundant-member-init): GCC's -Wmissing-field-initializers wants it
};

/// \a tracks in the perfect association's groups: \a association's
/// particles and mocked points (`mockAssociation`).
template <DetectorLayout Det>
[[nodiscard]] FinderGroups perfectGroups(const FinderTracks<Det>& tracks, const TrackAssociation& association, bool combineContributors, std::pmr::memory_resource& pool)
{
  const auto n = static_cast<std::uint32_t>(tracks.records.size());
  FinderGroups out;
  BoundedVector<std::int32_t> point(&pool);
  BoundedVector<std::uint32_t> first(n, SecondaryVertexGroups::kNone, &pool);
  BoundedVector<std::uint32_t> end(n, SecondaryVertexGroups::kNone, &pool);
  std::unordered_map<std::uint64_t, std::uint32_t> groupOf;
  for (std::uint32_t t = 0; t < n; ++t) {
    if (association.particle[t] == kNoTrackParticle || (association.contributor(t) && !combineContributors)) {
      continue;
    }
    const auto collision = collisionOf(association.particle[t]);
    const auto [at, inserted] = groupOf.try_emplace(collision, static_cast<std::uint32_t>(out.collision.size()));
    if (inserted) {
      out.collision.push_back(collision);
      point.push_back(association.vertices.of(collision));
      out.vertex.push_back(-1);
    }
    first[t] = at->second;
    end[t] = at->second + 1U;
  }
  out.groups = groupTracks(std::move(point), std::move(first), std::move(end), [&](std::uint32_t t) { return tracks.records[t].state.qOverP() > 0.F; }, pool);
  return out;
}

/// \a tracks in the vertexer's groups: its primary vertexing of them
/// (`runPrimaryVertexing`, GTRKPVertex<DET>), its vertices \a association's
/// points and their contributors flagged; ALICE 3's layouts only.
template <DetectorLayout Det>
[[nodiscard]] FinderGroups vertexerGroups(const TruthEvent<Det>& event, const FinderTracks<Det>& tracks, TrackAssociation& association, bool combineContributors)
{
  if constexpr (std::same_as<Det, detectors::TRKFT3> || std::same_as<Det, detectors::TRKFT3TOF>) {
    const std::span<const TrackRecord<Det>> records{tracks.records};
    const std::span<const std::uint32_t> offsets{tracks.rows.offsets};
    const std::span<const TrackReferenceRecord<Det>> references{tracks.rows.references};
    auto& pool = *std::pmr::new_delete_resource();
    HitTimeResolution<Det> resolution{};
    if constexpr (kPrimaryVertexFineTime<Det>) {
      resolution = workflow::Conditions<Det>::hitTimeResolutionPS();
    }
    const auto vertexed = runPrimaryVertexing<Det>(event.propagator, *event.geometry, *event.frame, records, offsets, references, event.beamLine, resolution, pvertexParam<Det>(), *event.arena, pool);
    const auto& vertices = vertexed.vertices;
    const auto rowParticlesOf = [&](std::uint32_t row) -> const RowParticles& { return event.rows[row]; };
    const auto labels = primaryVertexLabels<Det>(offsets, references, vertices, vertexed.contributors, rowParticlesOf, *event.arena, pool);
    const auto points = secondaryVertexPoints(vertices, pool);
    association.vertices.points.assign(points.begin(), points.end());
    for (const auto& vertex : vertices) {
      for (const auto t : std::span<const std::uint32_t>{vertexed.contributors}.subspan(vertex.firstContributor, vertex.contributors)) {
        association.flags[t] |= static_cast<std::uint8_t>(TrackFlag::kPrimaryVertexContributor);
      }
    }
    FinderGroups out{.groups = secondaryVertexGroups<Det>(records, vertices, vertexed.association.entries, vertexed.association.offsets, pool), .collision = {}, .vertex = {}};
    if (combineContributors) {
      // Each contributor (in no association entry) in its own vertex's group.
      auto& groups = out.groups;
      BoundedVector<std::uint32_t> rankOf(vertices.size(), 0U, &pool);
      for (std::uint32_t g = 0; g < groups.groups(); ++g) {
        rankOf[static_cast<std::uint32_t>(groups.point[g])] = g;
      }
      auto first = groups.first;
      auto end = groups.end;
      for (std::uint32_t v = 0; v < vertices.size(); ++v) {
        for (const auto t : std::span<const std::uint32_t>{vertexed.contributors}.subspan(vertices[v].firstContributor, vertices[v].contributors)) {
          first[t] = rankOf[v];
          end[t] = rankOf[v] + 1U;
        }
      }
      groups = groupTracks(BoundedVector<std::int32_t>(groups.point, &pool), std::move(first), std::move(end), [&](std::uint32_t t) { return records[t].state.qOverP() > 0.F; }, pool);
    }
    for (std::uint32_t v = 0; v < vertices.size(); ++v) {
      const auto& vertex = vertices[v];
      const auto& label = labels[v];
      const auto& c = vertex.covariance;
      auto& record = out.vertices.emplace_back(DecayFinderVertexRecord{.timeframe = event.timeframe, .vertex = v, .contributors = vertex.contributors, .t0Contributors = vertex.t0Contributors, .collision = FinderGroups::kNoCollision, .fraction = label.getCorrWeight(), .x = vertex.position[0], .y = vertex.position[1], .z = vertex.position[2], .sX = std::sqrt(c[0]), .sY = std::sqrt(c[2]), .sZ = std::sqrt(c[5]), .cXY = c[1], .chi2 = vertex.chi2});
      if (label.isSet()) {
        record.collision = (static_cast<std::uint64_t>(label.getSourceID()) << o2::MCCompLabel::nbitsEvID) | static_cast<std::uint64_t>(label.getEventID());
        if (const auto mc = event.collisions->find(record.collision); mc != event.collisions->end()) {
          record.mcX = static_cast<float>(mc->second[0]);
          record.mcY = static_cast<float>(mc->second[1]);
          record.mcZ = static_cast<float>(mc->second[2]);
        }
      }
    }
    for (const auto v : out.groups.point) {
      const auto& label = labels[static_cast<std::uint32_t>(v)];
      out.collision.push_back(label.isSet() ? (static_cast<std::uint64_t>(label.getSourceID()) << o2::MCCompLabel::nbitsEvID) | static_cast<std::uint64_t>(label.getEventID()) : FinderGroups::kNoCollision);
      out.vertex.push_back(v);
    }
    return out;
  } else {
    throw std::runtime_error("decay finder study: the vertexer's association runs on ALICE 3's layouts");
  }
}

/// Layout \a Det's secondary vertexing settings (GTRKSVertex<DET>);
/// std::runtime_error for a layout without a secondary vertexer.
template <DetectorLayout Det>
[[nodiscard]] const SecondaryVertexSettings& finderSettings()
{
  if constexpr (kSVertexParamName<Det> != nullptr) {
    return svertexParam<Det>();
  } else {
    throw std::runtime_error("decay finder study: it runs on the layouts with a secondary vertexer, ALICE 3's");
  }
}

/// A `SecondaryVertexSink` of callables, one per call.
template <class BeginSlices, class PairCut, class PairFitted, class SampleCascade, class CascadeCut, class CascadeFitted, class SeedCut, class ThreeBodyCut, class ThreeBodyFitted, class EndSlice>
struct CallbackSink {
  BeginSlices beginSlices;
  PairCut pairCut;
  PairFitted pairFitted;
  SampleCascade sampleCascade;
  CascadeCut cascadeCut;
  CascadeFitted cascadeFitted;
  SeedCut seedCut;
  ThreeBodyCut threeBodyCut;
  ThreeBodyFitted threeBodyFitted;
  EndSlice endSlice;
};

/// The groups the charm candidates are made in at once: what bounds the
/// records held before they are written.
inline constexpr std::uint32_t kCharmGroupsPerBlock = 4096U;

/// When leg \a leg, of rows \a trackRows with momentum \a momentum at \a at and mass
/// \a mass [GeV], passed \a at [ps from the timeframe's start]: its TOF hit's
/// time (the inner TOF's row, else the outer's; a row's time is its box's end)
/// less the flight there along its helix at its speed; with the hit's
/// resolution from \a resolution. NaN without a TOF row.
template <DetectorLayout Det>
[[nodiscard]] std::pair<double, double> timeAt(const TruthEvent<Det>& event, std::span<const std::uint32_t> trackRows, const DecayDaughter& leg, const Vec3D& at, const Vec3D& momentum, double mass, std::span<const Scalar> resolution)
{
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  if constexpr (requires { Det::kInnerTOFLayer; }) {
    const auto rows = event.frame->measurements();
    auto hit = std::numeric_limits<std::uint32_t>::max();
    for (const auto row : trackRows) {
      const auto layer = event.geometry->surface(rows.surface[row]).layer;
      if (layer == Det::kInnerTOFLayer || (layer == Det::kOuterTOFLayer && hit == std::numeric_limits<std::uint32_t>::max())) {
        hit = row;
      }
    }
    if (hit == std::numeric_limits<std::uint32_t>::max()) {
      return {nan, nan};
    }
    const auto circle = helixCircleOf(leg.propagator, leg.innermost, leg.surface);
    const double hx = rows.x[hit];
    const double hy = rows.y[hit];
    const double hz = rows.z[hit];
    double length = std::hypot(hx - at[0], hy - at[1], hz - at[2]);
    if (std::isfinite(circle.radius) && circle.radius > 0.) {
      const double turn = toPMPiOf(std::atan2(hy - circle.cy, hx - circle.cx) - std::atan2(at[1] - circle.cy, at[0] - circle.cx));
      const double pt = std::hypot(momentum[0], momentum[1]);
      length = std::abs(turn) * circle.radius * std::hypot(pt, momentum[2]) / pt;
    }
    const double p = std::hypot(momentum[0], momentum[1], momentum[2]);
    const double beta = p / std::hypot(p, mass);
    // In double: a time in ps from the timeframe's start, beyond a float's 24 bits.
    const double hitPS = static_cast<double>(rows.timePS[hit]) + static_cast<double>(rows.widthPS[hit]);
    const auto layer = event.geometry->surface(rows.surface[hit]).layer;
    return {hitPS - (length / (beta * static_cast<double>(o2::constants::physics::LightSpeedCm2PS))), static_cast<double>(resolution[layer])};
  } else {
    return {nan, nan};
  }
}

/// An MC V0 decaying into its two charged daughters.
struct TruthV0 {
  const TreeParticle* mother = nullptr;
  std::array<const TreeParticle*, 2> legs{}; ///< the positive, the negative daughter
  std::int32_t hypothesis = 0;
  DecayFinderDecayRecord record;
  bool formed = false; ///< its own candidate was formed (its tracks share a group)
  bool fitted = false;
  bool pointed = false;                                    ///< its own candidate had a point
  LambdaRejection rejection = LambdaRejection::kNotFitted; ///< a Lambda's own candidate's, for its cascade
};

/// An MC cascade into a Lambda (a `TruthV0`) and a charged pion (Xi) or kaon (Omega).
struct TruthCascade {
  const TreeParticle* mother = nullptr;
  std::size_t lambda = 0U; ///< into `TruthDecays::decays`
  const TreeParticle* bachelor = nullptr;
  std::int32_t sign = 0; ///< 0 a Lambda's, 1 an anti-Lambda's
  std::int32_t omega = 0;
  CascadeFinderDecayRecord record;
  bool fitted = false;
};

/// An MC charm decay into a hypothesis's final state, its leaves in the hypothesis's slots.
struct TruthCharm {
  const TreeParticle* mother = nullptr;
  std::size_t hypothesis = 0U; ///< into `kCharmMothers`
  FixedVector<const TreeParticle*, 3> legs;
  CharmFinderDecayRecord record;
  bool fitted = false;
};

/// An MC three-body decay into a three-body channel's tracks, its leaves in
/// the channel's slots.
struct TruthThreeBody {
  const TreeParticle* mother = nullptr;
  std::array<const TreeParticle*, 3> legs{};
  std::uint32_t channel = 0U;
  ThreeBodyFinderDecayRecord record;
  bool seedFormed = false; ///< its own seed was formed (its two tracks share a group)
  bool seedTaken = false;  ///< and its channel's seed cuts took it
  bool formed = false;     ///< its own candidate was formed
};

/// The MC decays of a timeframe the candidates are matched to, each kind by
/// its particles' IDs.
struct TruthDecays {
  std::vector<TruthV0> decays;
  std::unordered_map<std::uint64_t, std::size_t> decayOfLeg;
  std::vector<TruthCascade> cascades;
  std::unordered_map<std::uint64_t, std::size_t> cascadeOfLambda;
  std::unordered_map<std::uint64_t, std::size_t> cascadeOfBachelor;
  std::vector<TruthCharm> charms;
  std::unordered_map<std::uint64_t, std::size_t> charmOfMother;
  std::unordered_map<std::uint64_t, std::size_t> charmOfLeaf;
  std::vector<TruthThreeBody> threeBodies;
  std::unordered_map<std::uint64_t, std::size_t> threeBodyOfLeg;
};

/// Whether \a legs are, slot by slot, \a h's species and charges.
[[nodiscard]] inline bool slotsMatch(const DecayHypothesis& h, std::span<const TreeParticle* const> legs)
{
  for (std::uint32_t slot = 0; slot < legs.size(); ++slot) {
    const auto truth = speciesOf(legs[slot]->pdg);
    if (!truth || *truth != h.species[slot] || (particleCharge(legs[slot]->pdg) > 0.) != (h.charges[slot] > 0)) {
      return false;
    }
  }
  return true;
}

/// The MC V0s, cascades and charm decays of \a event into the final states of
/// \a hypotheses (the charm hypotheses from \a charmFirst on); an MC V0 is
/// a mother of a pair channel of \a channels, its hypothesis that channel's.
template <DetectorLayout Det>
[[nodiscard]] TruthDecays truthDecays(const TruthEvent<Det>& event, std::span<const SecondaryVertexChannel> channels, std::span<const DecayHypothesis> hypotheses, std::size_t charmFirst)
{
  const auto& trees = *event.trees;
  // The MC V0s decaying into their two charged daughters, by daughter.
  TruthDecays out;
  auto& decays = out.decays;
  auto& decayOfLeg = out.decayOfLeg;
  for (const auto& member : trees.particles) {
    const auto found = std::ranges::find_if(channels, [&](const SecondaryVertexChannel& channel) { return channel.pair() && channel.pdg == member.pdg; });
    if (found == channels.end()) {
      continue;
    }
    const auto h = static_cast<std::int32_t>(found - channels.begin());
    const auto products = decayProducts(trees, member);
    if (products.size() != 2U) {
      continue;
    }
    const bool firstPositive = particleCharge(products[0]->pdg) > 0.;
    const std::array<const TreeParticle*, 2> legs{firstPositive ? products[0] : products[1], firstPositive ? products[1] : products[0]};
    bool matches = particleCharge(legs[0]->pdg) > 0. && particleCharge(legs[1]->pdg) < 0.;
    for (std::uint32_t slot = 0; slot < 2U && matches; ++slot) {
      const auto truth = speciesOf(legs[slot]->pdg);
      matches = truth && *truth == hypotheses[static_cast<std::size_t>(h)].species[slot];
    }
    if (!matches) {
      continue;
    }
    const auto& decayPoint = products.front()->vertex;
    const auto& p = member.momentum;
    const auto rapidities = rapiditiesOf(p, particleMass(member.pdg));
    decayOfLeg.emplace(legs[0]->id, decays.size());
    decayOfLeg.emplace(legs[1]->id, decays.size());
    decays.push_back({.mother = &member, .legs = legs, .hypothesis = h, .record = {.timeframe = event.timeframe, .particle = member.id, .pdg = member.pdg, .decayR = static_cast<float>(std::hypot(decayPoint[0], decayPoint[1])), .pt = static_cast<float>(std::hypot(p[0], p[1])), .eta = rapidities.eta, .y = rapidities.y, .ptPositive = static_cast<float>(std::hypot(legs[0]->momentum[0], legs[0]->momentum[1])), .ptNegative = static_cast<float>(std::hypot(legs[1]->momentum[0], legs[1]->momentum[1]))}});
  }
  // The MC three-body decays: a mother of a three-body channel into three
  // products, each the species and charge sign of one of the channel's slots.
  for (const auto& member : trees.particles) {
    for (std::uint32_t c = 0; c < channels.size(); ++c) {
      if (!channels[c].threeBody() || channels[c].pdg != member.pdg) {
        continue;
      }
      const auto products = decayProducts(trees, member);
      if (products.size() != 3U) {
        break;
      }
      const auto& h = channels[c].hypothesis;
      std::array<const TreeParticle*, 3> legs{};
      std::array<bool, 3> used{};
      bool matches = true;
      for (std::uint32_t slot = 0; slot < 3U && matches; ++slot) {
        matches = false;
        for (std::uint32_t k = 0; k < 3U && !matches; ++k) {
          const auto species = speciesOf(products[k]->pdg);
          if (!used[k] && species && *species == h.species[slot] && (particleCharge(products[k]->pdg) > 0.) == (h.charges[slot] > 0)) {
            used[k] = true;
            legs[slot] = products[k];
            matches = true;
          }
        }
      }
      if (!matches) {
        continue;
      }
      const auto& decayPoint = products.front()->vertex;
      const auto& p = member.momentum;
      const auto rapidities = rapiditiesOf(p, particleMass(member.pdg));
      TruthThreeBody decay;
      decay.mother = &member;
      decay.legs = legs;
      decay.channel = c;
      auto& record = decay.record;
      record.timeframe = event.timeframe;
      record.particle = member.id;
      record.pdg = member.pdg;
      record.channel = static_cast<std::uint8_t>(c);
      record.decayR = static_cast<float>(std::hypot(decayPoint[0], decayPoint[1]));
      record.flight = static_cast<float>(std::hypot(decayPoint[0] - member.vertex[0], decayPoint[1] - member.vertex[1], decayPoint[2] - member.vertex[2]));
      record.pt = static_cast<float>(std::hypot(p[0], p[1]));
      record.eta = rapidities.eta;
      for (std::uint32_t slot = 0; slot < 3U; ++slot) {
        decay.record.ptLeaves[slot] = static_cast<float>(std::hypot(legs[slot]->momentum[0], legs[slot]->momentum[1]));
        out.threeBodyOfLeg.emplace(legs[slot]->id, out.threeBodies.size());
      }
      out.threeBodies.push_back(decay);
      break;
    }
  }
  // The MC cascades into a Lambda (an MC V0 above) and a charged pion
  // (Xi) or kaon (Omega), by Lambda and by bachelor.
  std::unordered_map<std::uint64_t, std::size_t> decayOfMother;
  for (std::size_t i = 0; i < decays.size(); ++i) {
    decayOfMother.emplace(decays[i].mother->id, i);
  }
  auto& cascades = out.cascades;
  auto& cascadeOfLambda = out.cascadeOfLambda;
  for (const auto& member : trees.particles) {
    const std::int32_t sign = member.pdg == 3312 || member.pdg == 3334 ? 0 : (member.pdg == -3312 || member.pdg == -3334 ? 1 : -1);
    if (sign < 0) {
      continue;
    }
    const std::int32_t omega = std::abs(member.pdg) == 3334 ? 1 : 0;
    const auto products = decayProducts(trees, member);
    if (products.size() != 2U) {
      continue;
    }
    const bool lambdaFirst = products[0]->pdg == (sign == 0 ? 3122 : -3122);
    const auto* lambda = lambdaFirst ? products[0] : products[1];
    const auto* bachelor = lambdaFirst ? products[1] : products[0];
    const auto found = decayOfMother.find(lambda->id);
    if (lambda->pdg != (sign == 0 ? 3122 : -3122) || bachelor->pdg != (omega != 0 ? -321 : -211) * (sign == 0 ? 1 : -1) || found == decayOfMother.end()) {
      continue;
    }
    const auto& p = member.momentum;
    const auto rapidities = rapiditiesOf(p, particleMass(member.pdg));
    const auto& l = decays[found->second].legs;
    cascadeOfLambda.emplace(lambda->id, cascades.size());
    cascades.push_back({.mother = &member, .lambda = found->second, .bachelor = bachelor, .sign = sign, .omega = omega, .record = {.timeframe = event.timeframe, .particle = member.id, .lambda = decays[found->second].mother->id, .pdg = member.pdg, .decayR = static_cast<float>(std::hypot(lambda->vertex[0], lambda->vertex[1])), .lambdaDecayR = decays[found->second].record.decayR, .pt = static_cast<float>(std::hypot(p[0], p[1])), .eta = rapidities.eta, .y = rapidities.y, .ptPositive = static_cast<float>(std::hypot(l[0]->momentum[0], l[0]->momentum[1])), .ptNegative = static_cast<float>(std::hypot(l[1]->momentum[0], l[1]->momentum[1])), .ptBachelor = static_cast<float>(std::hypot(bachelor->momentum[0], bachelor->momentum[1]))}});
  }
  auto& cascadeOfBachelor = out.cascadeOfBachelor;
  for (std::size_t i = 0; i < cascades.size(); ++i) {
    cascadeOfBachelor.emplace(cascades[i].bachelor->id, i);
  }
  // The MC charm decays into a hypothesis's final state (through any
  // resonances, nothing unseen), their leaves in the hypothesis's slots.
  auto& charms = out.charms;
  auto& charmOfMother = out.charmOfMother;
  auto& charmOfLeaf = out.charmOfLeaf;
  for (const auto& member : trees.particles) {
    const auto found = std::ranges::find(kCharmMothers, member.pdg);
    if (found == kCharmMothers.end()) {
      continue;
    }
    const auto k = static_cast<std::size_t>(found - kCharmMothers.begin());
    const auto& hypothesis = hypotheses[charmFirst + k];
    const auto shape = decayShape(trees, member, particleCharge);
    if (!shape.closed() || shape.leaves.size() != hypothesis.species.size()) {
      continue;
    }
    std::vector<const TreeParticle*> slots = shape.leaves;
    std::ranges::sort(slots);
    bool matched = slotsMatch(hypothesis, slots);
    while (!matched && std::ranges::next_permutation(slots).found) {
      matched = slotsMatch(hypothesis, slots);
    }
    if (!matched) {
      continue;
    }
    TruthCharm charm{.mother = &member, .hypothesis = k, .legs = {}, .record = {}};
    float ptMin = std::numeric_limits<float>::infinity();
    for (const auto* leg : slots) {
      charm.legs.push_back(leg);
      ptMin = std::min(ptMin, static_cast<float>(std::hypot(leg->momentum[0], leg->momentum[1])));
      charmOfLeaf.emplace(leg->id, charms.size());
    }
    const auto& decayPoint = decayPointOf(trees, member);
    const auto rapidities = rapiditiesOf(member.momentum, particleMass(member.pdg));
    charm.record = {.timeframe = event.timeframe, .particle = member.id, .pdg = member.pdg, .hypothesis = static_cast<std::uint8_t>(k), .flight = static_cast<float>(std::hypot(decayPoint[0] - member.vertex[0], decayPoint[1] - member.vertex[1], decayPoint[2] - member.vertex[2])), .pt = static_cast<float>(std::hypot(member.momentum[0], member.momentum[1])), .eta = rapidities.eta, .y = rapidities.y, .ptMin = ptMin, .depth = shape.depth};
    if (const auto mc = event.collisions->find(collisionOf(member.id)); mc != event.collisions->end()) {
      charm.record.productionOffset = static_cast<float>(std::hypot(member.vertex[0] - mc->second[0], member.vertex[1] - mc->second[1], member.vertex[2] - mc->second[2]));
    }
    charmOfMother.emplace(member.id, charms.size());
    charms.push_back(charm);
  }
  return out;
}

/// The MC daughters' tracks: each one's longest good track of its own charge
/// (`longestChains`), and the daughters with good tracks of the other charge
/// alone.
struct LegTracks {
  std::unordered_map<std::uint64_t, std::uint32_t> trackOf;
  std::unordered_set<std::uint64_t> reversed;
};

/// The tracks of the daughters of \a truth's decays among \a tracks (`LegTracks`).
template <DetectorLayout Det>
[[nodiscard]] LegTracks legTracks(const TruthEvent<Det>& event, const FinderTracks<Det>& tracks, const TrackAssociation& association, const TruthDecays& truth)
{
  const auto n = static_cast<std::uint32_t>(tracks.records.size());
  std::vector<Chain> chains;
  for (std::uint32_t t = 0; t < n; ++t) {
    const auto particle = association.particle[t];
    if (association.fake[t] != 0U || (!truth.decayOfLeg.contains(particle) && !truth.cascadeOfBachelor.contains(particle) && !truth.charmOfLeaf.contains(particle) && !truth.threeBodyOfLeg.contains(particle))) {
      continue;
    }
    chains.push_back({.particle = particle, .rows = tracks.rowsOf(t), .track = TrackContext{.track = t, .state = tracks.records[t].state, .outward = {}}});
  }
  LegTracks out;
  for (const auto& [particle, chain] : longestChains(std::span<const Chain>{chains}, *event.particles)) {
    if (!chain->track) {
      throw std::logic_error("decay finder study: a track chain without its track");
    }
    out.trackOf.emplace(particle, chain->track->track);
  }
  for (const auto& chain : chains) {
    if (!out.trackOf.contains(chain.particle)) {
      out.reversed.insert(chain.particle);
    }
  }
  return out;
}

/// Each of \a association's tracks' charm ancestor (`kCharmHadrons`) in
/// \a trees, 0 for none or a fake.
template <typename Trees>
[[nodiscard]] std::vector<std::uint64_t> charmAncestors(const Trees& trees, const TrackAssociation& association)
{
  const auto n = static_cast<std::uint32_t>(association.particle.size());
  std::vector<std::uint64_t> charmAncestor(n, 0U);
  for (std::uint32_t t = 0; t < n; ++t) {
    if (association.fake[t] != 0U || association.particle[t] == kNoTrackParticle) {
      continue;
    }
    for (const auto* at = trees.find(association.particle[t]); at != nullptr; at = at->mother == kNoTreeParticle ? nullptr : trees.find(at->mother)) {
      if (std::ranges::find(kCharmHadrons, std::abs(at->pdg)) != kCharmHadrons.end()) {
        charmAncestor[t] = at->id;
        break;
      }
    }
  }
  return charmAncestor;
}

/// A charm candidate's MC class (`CharmClass`), and its tracks' common charm
/// ancestor with its PDG code, into \a record: \a tracks in the slots of
/// charm hypothesis \a k (`hypothesis`). Returns the MC decay it is the own
/// candidate of (each track its leaf's in \a legs), nullptr otherwise.
template <typename Trees>
[[nodiscard]] const TruthCharm* classifyCharm(CharmFinderCandidateRecord& record, std::size_t k, const DecayHypothesis& hypothesis, std::span<const std::uint32_t> tracks, const Trees& trees, const TrackAssociation& association, std::span<const std::uint64_t> charmAncestor, const TruthDecays& truth, const LegTracks& legs)
{
  const TruthCharm* own = nullptr;
  const bool anyFake = std::ranges::any_of(tracks, [&](std::uint32_t t) { return association.fake[t] != 0U; });
  const auto ancestor = charmAncestor[tracks[0]];
  const bool common = ancestor != 0U && std::ranges::all_of(tracks, [&](std::uint32_t t) { return charmAncestor[t] == ancestor; });
  if (anyFake) {
    record.truthClass = static_cast<std::uint8_t>(CharmClass::kFake);
  } else if (common) {
    record.mother = ancestor;
    const auto* m = trees.find(ancestor);
    record.motherPdg = m != nullptr ? m->pdg : 0;
    const auto decay = truth.charmOfMother.find(ancestor);
    bool whole = decay != truth.charmOfMother.end() && truth.charms[decay->second].legs.size() == tracks.size();
    for (std::size_t slot = 0; slot < tracks.size() && whole; ++slot) {
      whole = std::ranges::any_of(truth.charms[decay->second].legs, [&](const TreeParticle* leg) { return leg->id == association.particle[tracks[slot]]; });
    }
    if (whole) {
      const auto& charm = truth.charms[decay->second];
      std::array<const TreeParticle*, 3> mine{};
      for (std::size_t slot = 0; slot < tracks.size(); ++slot) {
        mine[slot] = trees.find(association.particle[tracks[slot]]);
      }
      const bool right = charm.hypothesis == k && slotsMatch(hypothesis, std::span<const TreeParticle* const>{mine.data(), tracks.size()});
      record.truthClass = static_cast<std::uint8_t>(right ? CharmClass::kTrue : CharmClass::kReflection);
      if (right && std::ranges::all_of(tracks, [&](std::uint32_t t) { const auto rep = legs.trackOf.find(association.particle[t]); return rep != legs.trackOf.end() && rep->second == t; })) {
        own = &charm;
      }
    } else {
      record.truthClass = static_cast<std::uint8_t>(CharmClass::kPartial);
    }
  } else {
    const bool some = std::ranges::any_of(tracks, [&](std::uint32_t t) { return charmAncestor[t] != 0U; });
    record.truthClass = static_cast<std::uint8_t>(some ? CharmClass::kSomeFromCharm : CharmClass::kCombinatorial);
  }
  return own;
}

/// Where MC V0 \a decay was lost (`FinderStage`): \a hypothesis its own; its
/// own candidate's S^2 and point as the pairing recorded them; contributors
/// lost unless \a combineContributors.
template <DetectorLayout Det>
[[nodiscard]] FinderStage v0Stage(const TruthV0& decay, const DecayHypothesis& hypothesis, const LegTracks& legs, const TrackAssociation& association, const DaughterTable<Det>& table, bool combineContributors)
{
  const auto& d = decay.record;
  const auto entries = table.view();
  const auto positive = legs.trackOf.find(decay.legs[0]->id);
  const auto negative = legs.trackOf.find(decay.legs[1]->id);
  if (positive == legs.trackOf.end() || negative == legs.trackOf.end()) {
    const bool reversed = (positive == legs.trackOf.end() && legs.reversed.contains(decay.legs[0]->id)) || (negative == legs.trackOf.end() && legs.reversed.contains(decay.legs[1]->id));
    return reversed ? FinderStage::kWrongCharge : FinderStage::kNotFound;
  }
  if (!combineContributors && (association.contributor(positive->second) || association.contributor(negative->second))) {
    return FinderStage::kContributor;
  }
  const auto ePositive = table.entryOf(positive->second, static_cast<std::uint8_t>(table.speciesIndex(hypothesis.species[0])));
  const auto eNegative = table.entryOf(negative->second, static_cast<std::uint8_t>(table.speciesIndex(hypothesis.species[1])));
  if (ePositive < 0 || eNegative < 0 || entries.status[static_cast<std::uint32_t>(ePositive)] != PropagationStatus::kOk || entries.status[static_cast<std::uint32_t>(eNegative)] != PropagationStatus::kOk) {
    return FinderStage::kRefitFailed;
  }
  if (!decay.formed) {
    return FinderStage::kNoSharedVertex;
  }
  if (d.preselection != 0U) {
    return FinderStage::kPreselection;
  }
  if (!decay.pointed) {
    return FinderStage::kNoPoint;
  }
  if (std::isnan(d.s2Positive) || std::isnan(d.s2Negative)) {
    return FinderStage::kCarryFailed;
  }
  if (d.fit.status == static_cast<std::uint8_t>(VertexFitStatus::kNoStart)) {
    return FinderStage::kNoStart;
  }
  return d.fit.status == static_cast<std::uint8_t>(VertexFitStatus::kOk) ? FinderStage::kFound : FinderStage::kFitFailed;
}

/// The columns of \a d of the V0 leg in \a slot (0 the positive, 1 the
/// negative), MC particle \a daughter, by its track \a t of rows \a rows: the track's rows, those
/// not the particle's, the first one's layer; the refit under \a species
/// against the MC at the first row (pulls, momentum).
template <DetectorLayout Det>
void writeLegTruth(DecayFinderDecayRecord& d, std::size_t slot, std::uint32_t t, std::span<const std::uint32_t> rows, const TreeParticle& daughter, Species species, const TruthEvent<Det>& event, const DaughterTable<Det>& table)
{
  const auto& geometry = *event.geometry;
  const auto entries = table.view();
  const auto particle = daughter.id;
  std::int32_t wrong = 0;
  for (const auto row : rows) {
    wrong += event.rows[row].carries(particle) ? 0 : 1;
  }
  const LegTruth leg = {.rows = &(slot == 0 ? d.rowsPositive : d.rowsNegative), .wrong = &(slot == 0 ? d.wrongPositive : d.wrongNegative), .layer = &(slot == 0 ? d.layerPositive : d.layerNegative), .pulls = {slot == 0 ? &d.pullLoc0Positive : &d.pullLoc0Negative, slot == 0 ? &d.pullLoc1Positive : &d.pullLoc1Negative, slot == 0 ? &d.pullPhiPositive : &d.pullPhiNegative, slot == 0 ? &d.pullThetaPositive : &d.pullThetaNegative, slot == 0 ? &d.pullQOverPPositive : &d.pullQOverPNegative}, .dpRel = slot == 0 ? &d.dpRelPositive : &d.dpRelNegative};
  *leg.rows = static_cast<std::uint8_t>(std::min<std::size_t>(rows.size(), 255U));
  *leg.wrong = static_cast<std::uint8_t>(std::min(wrong, 255));
  *leg.layer = static_cast<std::uint8_t>(event.rows[rows.front()].layer);
  const auto e = table.entryOf(t, static_cast<std::uint8_t>(table.speciesIndex(species)));
  if (e < 0 || entries.status[static_cast<std::uint32_t>(e)] != PropagationStatus::kOk || event.hits == nullptr) {
    return;
  }
  const double charge = particleCharge(daughter.pdg);
  const auto& state = entries.state[static_cast<std::uint32_t>(e)];
  const auto truth = stateTruth(geometry, *event.hits, *event.frame, state, particle, rows.front(), charge);
  if (!truth) {
    return;
  }
  for (std::uint32_t k = 0; k < 5; ++k) {
    const double sign = k == 4U ? (charge > 0. ? 1. : -1.) : 1.;
    *leg.pulls[k] = static_cast<float>(sign * truth->residual[k] / truth->sigma[k]);
  }
  *leg.dpRel = static_cast<float>((static_cast<double>(absChargeOf(species)) / std::abs(static_cast<double>(state.qOverP()))) / truth->momentum - 1.);
}

} // namespace decay_finder_detail

template <DetectorLayout Det>
class DecayFinderStudy
{
 public:
  using Device = DeviceSecondaryVertexFitter<Det, LinkMaterial<Det>>;

  /// With a GPU backend in \a device, the secondary vertexing's fits on it.
  explicit DecayFinderStudy(RecordWriter& writer, const TrackingDevice& device = {})
    : mWriter(&writer),
      mDecayWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-decays"))),
      mCascadeWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-cascades"))),
      mCascadeDecayWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-cascadeDecays"))),
      mCharmWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-charm"))),
      mCharmDecayWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-charmDecays"))),
      mThreeBodyWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-threeBody"))),
      mThreeBodyDecayWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-threeBodyDecays"))),
      mThreeBodyBinWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-threeBodyMass"))),
      mVertexWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-vertices"))),
      mLegWriter(std::make_unique<RecordWriter>(decay_finder_detail::taggedPath(writer.path(), "-legs")))
  {
    writer.begin<DecayFinderCandidateRecord>();
    mDecayWriter->begin<DecayFinderDecayRecord>();
    mCascadeWriter->begin<CascadeFinderCandidateRecord>();
    mCascadeDecayWriter->begin<CascadeFinderDecayRecord>();
    mCharmWriter->begin<CharmFinderCandidateRecord>();
    mCharmDecayWriter->begin<CharmFinderDecayRecord>();
    mThreeBodyWriter->begin<ThreeBodyFinderCandidateRecord>();
    mThreeBodyDecayWriter->begin<ThreeBodyFinderDecayRecord>();
    mThreeBodyBinWriter->begin<ThreeBodyMassBinRecord>();
    mVertexWriter->begin<DecayFinderVertexRecord>();
    mLegWriter->begin<DecayFinderLegRecord>();
    if (!device.backend.empty()) {
      const std::array<std::size_t, 1> blocks{device.arenaMB * 1024U * 1024U};
      mContext = std::make_unique<DeviceContext>(device.backend, device.device, blocks);
      mDevice = mContext->backend().template makeSecondaryVertexFitter<Det>(mContext->block(0));
      mBackend = device.backend;
    }
  }

  /// \a event's tracks, every one, whatever the source's chains.
  void process(const TruthEvent<Det>& event, std::span<const Chain> chains, ChainSource source);

  [[nodiscard]] std::vector<std::string> summary() const
  {
    // the counts the cuts before the fit refused, all and by reason
    const auto refused = [](const auto& counts) { return std::accumulate(counts.begin(), counts.end(), std::uint64_t{0}) - counts[static_cast<std::size_t>(SecondaryVertexCut::kPassed)]; };
    const auto by = [](const auto& counts, SecondaryVertexCut cut) { return counts[static_cast<std::size_t>(cut)]; };
    using enum SecondaryVertexCut;
    std::vector<std::string> lines{std::format("decay finder study: {} association; {} tracks combined ({} primary vertices' contributors and {} in no group not), {} groups, {} track-group memberships, {} leg records into {}; {} candidates, {} fitted (records into {}), {} MC V0s ({} found) into {}; the daughter table {} entries in {:.3f} s, the S^2 in {:.3f} s, the association in {:.3f} s",
                                               DecayParam::Instance().vertexerAssociation ? "the vertexer's" : "the perfect", mTracks, mContributors, mUnassociated, mGroups, mMemberships, mLegs, mLegWriter->path(), mPairs, mFitted, mWriter->path(), mDecays, mFound, mDecayWriter->path(), mEntries, mFlushSeconds, mDisplacementSeconds, mVertexSeconds),
                                   std::format("decay finder study, wall: {:.2f} s in all -- the association {:.2f}, the daughter table {:.2f}, the S^2 {:.2f}, the MC truth {:.2f}, the secondary vertexing {:.2f} (V0s {:.2f}, cascades {:.2f}; the hand-offs beside them {:.2f}, of which writing {:.2f}; the study's records on the threads {:.1f} thread-s), charm {:.2f}, the MC decays' stages {:.2f}",
                                               mProcessSeconds, mVertexSeconds, mFlushSeconds, mDisplacementSeconds, mTruthSeconds, mPairingSeconds, mV0Seconds, mCascadeSeconds, mHandOnSeconds, mWriteSeconds, static_cast<double>(mRecordNanoseconds.load()) * 1e-9, mCharmSeconds, mStageSeconds),
                                   std::format("decay finder study, before the fit: {} candidates refused -- {} without a start, {} by the z gap, {} by qT, {} behind the vertices, {} by the mass; cascades (Lambda, bachelor, Xi or Omega) refused {} -- {} without a start, {} by qT, {} by the mass", refused(mRejected), by(mRejected, kNoStart), by(mRejected, kGapZ), by(mRejected, kQT), by(mRejected, kBehind), by(mRejected, kMass),
                                               refused(mCascadeRefused), by(mCascadeRefused, kNoStart), by(mCascadeRefused, kQT), by(mCascadeRefused, kMass)),
                                   std::format("cascades: {} Lambdas taken, {} candidates, {} fitted (records into {}), {} MC cascades ({} found) into {}", mLambdasTaken, mCascadeCandidates, mCascadesFitted, mCascadeWriter->path(), mCascades, mCascadesFound, mCascadeDecayWriter->path()),
                                   std::format("charm: {} candidates, {} fitted (records into {}, their fits {:.1f} thread-s), {} MC decays ({} found) into {}", mCharmCandidates, mCharmFitted, mCharmWriter->path(), mCharmMicroseconds * 1e-6, mCharmDecays, mCharmFound, mCharmDecayWriter->path()),
                                   std::format("three-body: {} seeds ({} kept), {} candidates, {} fitted ({} converged; records into {}), {} MC decays ({} found) into {}, the masses' bins into {}; {:.2f} s", mSeeds, mSeedsKept, mThreeBodyCandidates, mThreeBodyFitted, mThreeBodiesConverged, mThreeBodyWriter->path(), mThreeBodyDecays, mThreeBodyFound, mThreeBodyDecayWriter->path(), mThreeBodyBinWriter->path(), mThreeBodySeconds)};
    if (mDevice) {
      lines.push_back(std::format("secondary vertexing on {}: {} launches, upload {:.2f} s, fits {:.2f} s, download {:.2f} s, arena peak {:.0f} MB", mBackend, mDeviceTotal.launches, mDeviceTotal.uploadSeconds, mDeviceTotal.fitSeconds, mDeviceTotal.downloadSeconds, static_cast<double>(mDeviceTotal.peakBytes) / (1024. * 1024.)));
    }
    lines.insert(lines.end(), mProducts.begin(), mProducts.end());
    return lines;
  }

 private:
  RecordWriter* mWriter = nullptr;
  std::unique_ptr<RecordWriter> mDecayWriter;
  std::unique_ptr<RecordWriter> mCascadeWriter;
  std::unique_ptr<RecordWriter> mCascadeDecayWriter;
  std::unique_ptr<RecordWriter> mCharmWriter;
  std::unique_ptr<RecordWriter> mCharmDecayWriter;
  std::unique_ptr<RecordWriter> mThreeBodyWriter;
  std::unique_ptr<RecordWriter> mThreeBodyDecayWriter;
  std::unique_ptr<RecordWriter> mThreeBodyBinWriter;
  std::unique_ptr<RecordWriter> mVertexWriter; ///< the vertexer's vertices against the MC
  std::unique_ptr<RecordWriter> mLegWriter;    ///< the tracks the pairing takes
  std::uint64_t mSeeds = 0U;
  std::uint64_t mSeedsKept = 0U;
  std::uint64_t mThreeBodyCandidates = 0U;
  std::uint64_t mThreeBodyFitted = 0U;
  std::uint64_t mThreeBodiesConverged = 0U;
  std::uint64_t mThreeBodyDecays = 0U;
  std::uint64_t mThreeBodyFound = 0U;
  double mThreeBodySeconds = 0.;      ///< the three-body pass (`SecondaryVertexReport`), wall
  std::vector<std::string> mProducts; ///< per timeframe: the secondary vertexing's line (`describeSecondaryVertexing`)
  std::uint64_t mCharmCandidates = 0U;
  std::uint64_t mCharmFitted = 0U;
  std::uint64_t mCharmDecays = 0U;
  std::uint64_t mCharmFound = 0U;
  double mCharmMicroseconds = 0.;
  std::uint64_t mLambdasTaken = 0U;
  std::uint64_t mCascadeCandidates = 0U;
  std::uint64_t mCascadesFitted = 0U;
  std::uint64_t mCascades = 0U;
  std::uint64_t mCascadesFound = 0U;
  std::uint64_t mTracks = 0U;
  std::uint64_t mUnassociated = 0U;
  std::uint64_t mGroups = 0U;
  std::uint64_t mLegs = 0U; ///< the leg records written
  std::uint64_t mMemberships = 0U;
  double mProcessSeconds = 0.; ///< the study's work on its timeframes, wall
  double mTruthSeconds = 0.;   ///< the MC decays and their legs' tracks, wall
  double mPairingSeconds = 0.; ///< the secondary vertexing, its sink included, wall
  double mV0Seconds = 0.;      ///< its parts (`SecondaryVertexReport`), wall
  double mCascadeSeconds = 0.;
  double mHandOnSeconds = 0.;
  std::atomic<std::uint64_t> mRecordNanoseconds{0U};                                                 ///< the study's records made on the threads, thread time
  double mCharmSeconds = 0.;                                                                         ///< the charm candidates, wall
  double mWriteSeconds = 0.;                                                                         ///< the records written, wall
  double mStageSeconds = 0.;                                                                         ///< the MC decays' stages and records, wall
  std::array<std::uint64_t, static_cast<std::size_t>(SecondaryVertexCut::kCount)> mRejected{};       ///< the candidates the cuts before the fit refused, by reason
  std::array<std::uint64_t, static_cast<std::size_t>(SecondaryVertexCut::kCount)> mCascadeRefused{}; ///< the cascade candidates (per Xi or Omega) the cuts before the fit refused
  std::uint64_t mContributors = 0U;
  std::uint64_t mPairs = 0U;
  std::uint64_t mFitted = 0U;
  std::uint64_t mDecays = 0U;
  std::uint64_t mFound = 0U;
  std::uint64_t mEntries = 0U;
  double mFlushSeconds = 0.;
  double mDisplacementSeconds = 0.;
  double mVertexSeconds = 0.;
  std::unique_ptr<DeviceContext> mContext;
  std::unique_ptr<Device> mDevice; ///< the secondary vertexing's fits, with a GPU backend
  std::string mBackend;
  const LinkMaterial<Det>* mConfigured = nullptr;
  Device::Timing mDeviceTotal;
};

template <DetectorLayout Det>
void DecayFinderStudy<Det>::process(const TruthEvent<Det>& event, std::span<const Chain> /*chains*/, ChainSource source) // NOLINT(readability-function-size): the study's driver, the secondary vertexing's sink callbacks sharing one timeframe's state
{
  using namespace decay_finder_detail;
  if (source != ChainSource::kTracks || event.tracks == nullptr || event.trees == nullptr) {
    throw std::runtime_error("decay finder study: it takes the tracker's tracks and the decay trees");
  }
  const auto& geometry = *event.geometry;
  const auto& trees = *event.trees;

  const auto& param = DecayParam::Instance();
  const auto& settings = finderSettings<Det>();
  // The secondary vertexing's channels (the V0s and the cascades with the
  // Lambda's mass held), then each cascade channel with the Lambda's mass
  // free (the study's comparison, `freeOf`), then charm's: the fits'
  // hypotheses, the channels' at their channel's index.
  const auto channels = secondaryVertexChannels(settings);
  const auto nChannels = static_cast<std::uint32_t>(channels.size());
  std::vector<std::uint32_t> freeOf(nChannels, 0U);
  const auto hypotheses = [&] {
    auto all = secondaryVertexHypotheses(std::span<const SecondaryVertexChannel>{channels});
    for (std::uint32_t c = 0; c < nChannels; ++c) {
      if (channels[c].cascade()) {
        freeOf[c] = static_cast<std::uint32_t>(all.size());
        all.push_back(channels[c].hypothesis);
        all.back().holdComposites = false;
      }
    }
    const auto charm = charmHypotheses();
    all.insert(all.end(), charm.begin(), charm.end());
    return all;
  }();
  const std::size_t charmFirst = hypotheses.size() - kCharmMothers.size();
  const std::span<const DecayHypothesis> allHypotheses{hypotheses};
  const auto svCuts = secondaryVertexCuts(std::span<const SecondaryVertexChannel>{channels}, settings);
  const auto lambdaRejectionOf = [](CompositeCut cut) { return cut == CompositeCut::kTaken ? LambdaRejection::kTaken : (cut == CompositeCut::kMass ? LambdaRejection::kMass : LambdaRejection::kAhead); };
  // A cascade channel's Lambda sign (0 Lambda, 1 anti-Lambda) and kind (0 Xi,
  // 1 Omega), the study's record columns, from its mother's PDG code.
  const auto signOf = [&](std::uint32_t c) { return channels[c].pdg < 0 ? 1 : 0; };
  const auto omegaOf = [&](std::uint32_t c) { return std::abs(channels[c].pdg) == 3334 ? 1 : 0; };

  using Clock = std::chrono::steady_clock;
  const auto secondsSince = [](Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); };
  const auto processStart = Clock::now();
  // The tracks as published, by their published index throughout; their
  // association (`FinderGroups`): the MC's mock or the vertexer's.
  const auto vertexStart = Clock::now();
  const auto published = finderTracks(*event.tracks);
  auto association = publishedAssociation(param.vertexerAssociation ? trackParticles(event) : mockAssociation(event), published);
  const auto finder = param.vertexerAssociation ? vertexerGroups(event, published, association, param.combineContributors) : perfectGroups(published, association, param.combineContributors, *std::pmr::new_delete_resource());
  const auto& groups = finder.groups;
  for (const auto& record : finder.vertices) {
    mVertexWriter->write(record);
  }
  mVertexSeconds += secondsSince(vertexStart);
  const auto& points = association.vertices.points;
  const auto& particleOf = association.particle;
  const auto& fake = association.fake;
  const auto n = static_cast<std::uint32_t>(published.records.size());
  const auto nGroups = groups.groups();
  for (std::uint32_t t = 0; t < n; ++t) {
    if (groups.first[t] != SecondaryVertexGroups::kNone) {
      ++mTracks;
      mMemberships += groups.end[t] - groups.first[t];
    } else if (association.contributor(t)) {
      ++mContributors;
    } else {
      ++mUnassociated;
    }
  }
  mGroups += nGroups;

  // The table: every grouped track under every species of the channels.
  const auto species = secondaryVertexSpecies(std::span<const SecondaryVertexChannel>{channels});
  DaughterTable<Det> table(std::span<const Species>{species});
  const auto flushStart = Clock::now();
  if (fillSecondaryVertexDaughters(table, groups, event.propagator, geometry, *event.frame, std::span<const std::uint32_t>{published.rows.offsets}, std::span{published.rows.references}, *event.arena) != StageStatus::kComplete) {
    throw std::runtime_error("decay finder study: the daughter table could not be filled");
  }
  mFlushSeconds += secondsSince(flushStart);
  mEntries += table.size();
  // The tracks' time boxes, where the cascades' own rows are searched.
  std::vector<TimeEstPS> trackTimes;
  trackTimes.reserve(published.records.size());
  for (const auto& record : published.records) {
    trackTimes.push_back({.start = record.timePS, .width = record.widthPS});
  }
  const auto daughters = [&] {
    auto timed = daughterSource(table, event, published.rows);
    timed.trackTimes = trackTimes;
    return timed;
  }();
  // The fits' arrays of the study's own fits (the free cascades), every
  // hypothesis's channel among them.
  const SecondaryFitArrays<Det> studyFits(allHypotheses, daughters, groups, std::span<const MeasuredPoint>{association.vertices.points}, *std::pmr::new_delete_resource());

  // Each entry's displacement against the point of each of its track's
  // groups: entry e's at [s2First[e], s2First[e + 1]), group after group.
  const auto entries = table.view();
  const auto nEntries = static_cast<std::uint32_t>(table.size());
  const auto displacementStart = Clock::now();
  std::vector<std::uint32_t> s2First(std::size_t{nEntries} + 1U, 0U);
  for (std::uint32_t e = 0; e < nEntries; ++e) {
    const auto t = entries.track[e];
    s2First[e + 1U] = s2First[e] + (groups.end[t] - groups.first[t]);
  }
  std::vector<float> s2(s2First[nEntries], std::numeric_limits<float>::quiet_NaN());
  eventForEach(event)(nEntries, [&](std::uint32_t e) {
    if (entries.status[e] != PropagationStatus::kOk) {
      return;
    }
    const auto t = entries.track[e];
    for (auto g = groups.first[t]; g < groups.end[t]; ++g) {
      if (groups.point[g] >= 0) {
        s2[s2First[e] + (g - groups.first[t])] = static_cast<float>(displacement(daughters, e, points[static_cast<std::uint32_t>(groups.point[g])]));
      }
    }
  });
  mDisplacementSeconds += secondsSince(displacementStart);
  // Entry \a e's against group \a g's point, NaN for none.
  const auto s2At = [&](std::int32_t e, std::uint32_t g) {
    const auto t = entries.track[static_cast<std::uint32_t>(e)];
    return g == SecondaryVertexGroups::kNone ? std::numeric_limits<float>::quiet_NaN() : s2[s2First[static_cast<std::uint32_t>(e)] + (g - groups.first[t])];
  };

  // The MC decays the candidates are matched to.
  const auto truthStart = Clock::now();
  auto truth = truthDecays(event, std::span<const SecondaryVertexChannel>{channels}, allHypotheses, charmFirst);
  auto& decays = truth.decays;
  const auto& decayOfLeg = truth.decayOfLeg;
  auto& cascades = truth.cascades;
  const auto& cascadeOfLambda = truth.cascadeOfLambda;
  auto& charms = truth.charms;
  const auto& charmOfMother = truth.charmOfMother;
  // The MC daughters' tracks (`LegTracks`).
  const auto legs = legTracks(event, published, association, truth);
  const auto& trackOfLeg = legs.trackOf;
  const auto& reversedLeg = legs.reversed;

  const auto motherOf = [&](std::uint32_t t) {
    const auto* particle = fake[t] != 0U ? nullptr : trees.find(particleOf[t]);
    return particle == nullptr ? kNoTreeParticle : particle->mother;
  };
  // Each layer's TOF hit resolution [ps] (0 off the TOF's layers).
  std::vector<Scalar> tofResolution(static_cast<std::size_t>(Detector<Det>::nLayers), 0.F);
  if constexpr (std::same_as<Det, detectors::TRKFT3TOF>) {
    const auto resolution = workflow::Conditions<Det>::hitTimeResolutionPS();
    tofResolution.assign(resolution.begin(), resolution.end());
  }
  // A track's particle's species, none without a particle (noise).
  const auto trueSpeciesOf = [&](std::uint32_t t) -> std::optional<Species> {
    const auto found = event.particles->find(particleOf[t]);
    return found == event.particles->end() ? std::nullopt : speciesOf(found->second.pdg);
  };
  const auto isPrimary = [&](std::uint32_t t) {
    const auto found = event.particles->find(particleOf[t]);
    return fake[t] == 0U && found != event.particles->end() && found->second.origin == ParticleOrigin::kPhysicalPrimary;
  };
  const auto radiusOf = [&](std::int32_t e) {
    const auto& state = entries.state[static_cast<std::uint32_t>(e)];
    std::array<Scalar, 3> at{};
    surfaceToGlobal(geometry.planeOf(state), state.loc0(), state.loc1(), at.data());
    return std::hypot(at[0], at[1]);
  };
  // The tracks the pairing takes, each with its MC class (`DecayFinderLegRecord`).
  {
    const auto writeStart = Clock::now();
    const auto measurements = event.frame->measurements();
    // Each track's least S^2 over its entries (species) and groups.
    std::vector<float> s2Min(n, std::numeric_limits<float>::quiet_NaN());
    for (std::uint32_t e = 0; e < nEntries; ++e) {
      auto& least = s2Min[entries.track[e]];
      for (auto k = s2First[e]; k < s2First[e + 1U]; ++k) {
        least = std::isnan(least) || s2[k] < least ? s2[k] : least;
      }
    }
    for (std::uint32_t t = 0; t < n; ++t) {
      if (groups.first[t] == SecondaryVertexGroups::kNone) {
        continue;
      }
      const auto& track = published.records[t];
      const auto& state = track.state;
      DecayFinderLegRecord leg{.timeframe = event.timeframe, .track = t};
      const auto found = fake[t] != 0U ? event.particles->end() : event.particles->find(particleOf[t]);
      auto truthClass = LegClass::kFake;
      if (found != event.particles->end()) {
        const auto id = particleOf[t];
        const auto origin = found->second.origin;
        leg.pdg = found->second.pdg;
        const bool target = truth.decayOfLeg.contains(id) || truth.cascadeOfBachelor.contains(id) || truth.threeBodyOfLeg.contains(id);
        truthClass = target ? LegClass::kTarget : origin == ParticleOrigin::kPhysicalPrimary ? LegClass::kPrimary
                                                : origin == ParticleOrigin::kDecay           ? LegClass::kDecay
                                                                                             : LegClass::kMaterial;
        const auto mother = motherOf(t);
        const auto* parent = mother == kNoTreeParticle ? nullptr : trees.find(mother);
        leg.motherPdg = parent == nullptr ? 0 : parent->pdg;
      }
      leg.truthClass = static_cast<std::uint8_t>(truthClass);
      leg.charge = static_cast<std::int8_t>(state.qOverP() > 0.F ? 1 : -1);
      leg.pt = std::abs(std::sin(state.theta()) / state.qOverP());
      leg.tanLambda = 1.F / std::tan(state.theta());
      std::array<Scalar, 3> at{};
      surfaceToGlobal(geometry.planeOf(state), state.loc0(), state.loc1(), at.data());
      leg.firstRadius = std::hypot(at[0], at[1]);
      const auto trackRows = published.rowsOf(t);
      leg.rows = static_cast<std::uint16_t>(trackRows.size());
      leg.chi2 = track.chi2;
      leg.ndf = track.ndf;
      leg.iteration = track.iteration;
      leg.kinks = track.kinks;
      if constexpr (requires { Det::kInnerTOFLayer; }) {
        for (const auto row : trackRows) {
          const auto layer = event.geometry->surface(measurements.surface[row]).layer;
          leg.tof = layer == Det::kInnerTOFLayer || layer == Det::kOuterTOFLayer ? 1U : leg.tof;
        }
      }
      leg.groups = static_cast<std::uint16_t>(groups.end[t] - groups.first[t]);
      leg.s2Min = s2Min[t];
      mLegWriter->write(leg);
      ++mLegs;
    }
    mWriteSeconds += secondsSince(writeStart);
  }
  // Each taken Lambda's V0 record and whether it is its MC Lambda's own
  // candidate, by the Lambda's rank (`SecondaryComposite::index`).
  std::vector<DecayFinderCandidateRecord> takenRecord;
  std::vector<std::uint8_t> takenOwn;
  // The records per slot, made on the threads, written in slice order;
  // per V0 record whether it is its MC V0's own candidate and a Lambda taken.
  struct V0Kept {
    DecayFinderCandidateRecord record;
    bool own = false;
    bool taken = false;
  };
  std::vector<std::vector<V0Kept>> v0Kept;
  std::vector<std::vector<CascadeFinderCandidateRecord>> cascadeKept;
  // Each track's charm ancestor (`kCharmHadrons`), 0 for none or a fake.
  const auto charmAncestor = charmAncestors(trees, association);
  // The rows any track holds, flagged: the cascades' own rows free or not.
  std::vector<std::uint8_t> owned(event.frame->size(), 0U);
  for (const auto row : published.row) {
    owned[row] = 1U;
  }
  const auto fieldScale = event.propagator.template fieldScale<double>();
  const auto prescale = std::max(param.cascadeBackgroundPrescale, 1U);

  // A V0 candidate's MC side: its tracks' common mother, its MC V0 if it is
  // one's pair, and whether it is that V0's own candidate (each leg its
  // daughter's track, its hypothesis the V0's).
  struct V0Truth {
    std::uint64_t mother = kNoTreeParticle;
    bool sameMother = false;
    std::unordered_map<std::uint64_t, std::size_t>::const_iterator decay;
    bool own = false;
  };
  const auto v0TruthOf = [&](const PairCandidate& v0) {
    V0Truth out{.mother = motherOf(v0.positive), .sameMother = false, .decay = decayOfLeg.end(), .own = false};
    out.sameMother = out.mother != kNoTreeParticle && out.mother == motherOf(v0.negative);
    out.decay = out.sameMother ? decayOfLeg.find(particleOf[v0.positive]) : decayOfLeg.end();
    const bool ownPair = out.decay != decayOfLeg.end() && trackOfLeg.contains(particleOf[v0.positive]) && trackOfLeg.at(particleOf[v0.positive]) == v0.positive && trackOfLeg.contains(particleOf[v0.negative]) && trackOfLeg.at(particleOf[v0.negative]) == v0.negative;
    out.own = ownPair && decays[out.decay->second].hypothesis == static_cast<std::int32_t>(v0.channel);
    return out;
  };

  const auto onPairCut = [&](const PairCandidate& v0) {
    if (const auto mc = v0TruthOf(v0); mc.own) {
      auto& decay = decays[mc.decay->second];
      decay.formed = true;
      decay.record.preselection = static_cast<std::uint8_t>(v0.cut);
    }
  };
  // A fitted V0 candidate's record (its MC truth beside), and whether it is
  // its MC V0's own candidate (whose decay record it fills).
  const auto v0RecordOf = [&](const PairCandidate& v0, const DecayCandidate& candidate, const DecayCandidateResult& result, const PairFit& fit, DecayFinderCandidateRecord& record) {
    const auto g = v0.group;
    const auto h = v0.channel;
    const auto& hypothesis = hypotheses[h];
    const auto positive = v0.positive;
    const auto negative = v0.negative;
    const auto mc = v0TruthOf(v0);
    record = DecayFinderCandidateRecord{.timeframe = event.timeframe, .hypothesis = static_cast<std::uint8_t>(h)};
    record.trackPositive = positive;
    record.trackNegative = negative;
    const auto ptOf = [&](std::int32_t e) {
      const auto entry = static_cast<std::uint32_t>(e);
      const auto& state = entries.state[entry];
      return static_cast<float>(absChargeOf(table.species()[entries.species[entry]]) * std::abs(std::sin(state.theta()) / state.qOverP()));
    };
    record.ptPositive = ptOf(v0.ePositive);
    record.ptNegative = ptOf(v0.eNegative);
    record.firstPositive = radiusOf(v0.ePositive);
    record.firstNegative = radiusOf(v0.eNegative);
    // The legs at the start: where the cuts took them.
    const auto& approach = v0.approach;
    const auto& start = approach.start;
    const auto pairLegs = candidateDaughters(candidate, daughters);
    record.startRadius = static_cast<float>(std::hypot(start[0], start[1]));
    record.gapXY = static_cast<float>(approach.gapXY);
    record.gapZ = v0.gapZ;
    // Each leg's way from the start to its innermost measurement.
    for (std::uint32_t slot = 0; slot < 2U; ++slot) {
      const auto& leg = pairLegs[slot];
      const auto circle = helixCircleOf(leg.propagator, leg.innermost, leg.surface);
      const double from = std::atan2(start[1] - circle.cy, start[0] - circle.cx);
      const double to = std::atan2(circle.point[1] - circle.cy, circle.point[0] - circle.cx);
      const double theta = leg.innermost.theta();
      const double sinTheta = std::sin(theta);
      const double sigmaTheta = std::sqrt(std::max(static_cast<double>(leg.innermost.cov[varIndex(kTheta)]), 0.));
      (slot == 0 ? record.cotThetaPositive : record.cotThetaNegative) = v0.cotTheta[slot];
      (slot == 0 ? record.sigmaCotThetaPositive : record.sigmaCotThetaNegative) = static_cast<float>(sigmaTheta / (sinTheta * sinTheta));
      (slot == 0 ? record.pathPositive : record.pathNegative) = static_cast<float>(toPMPiOf(to - from) / circle.rho);
    }
    record.preMass = v0.mass;
    record.preQT = v0.qT;
    const auto& pPositive = v0.pPositive;
    const auto& pNegative = v0.pNegative;
    const Vec3D pPair{pPositive[0] + pNegative[0], pPositive[1] + pNegative[1], pPositive[2] + pNegative[2]};
    const double pairP = std::sqrt(dotOf(pPair, pPair));
    if (pairP > 0.) {
      const double lPositive = dotOf(pPositive, pPair) / pairP;
      const double lNegative = dotOf(pNegative, pPair) / pairP;
      record.preAlpha = static_cast<float>((lPositive - lNegative) / (lPositive + lNegative));
      for (auto k = g; k < v0.sharedEnd; ++k) {
        if (groups.point[k] < 0) {
          continue;
        }
        const auto& from = points[static_cast<std::uint32_t>(groups.point[k])].position;
        const Vec3D flight{start[0] - from[0], start[1] - from[1], start[2] - from[2]};
        const double length = std::sqrt(dotOf(flight, flight));
        if (length > 0.) {
          const auto cosine = static_cast<float>(dotOf(flight, pPair) / (length * pairP));
          record.preCosPointing = std::isnan(record.preCosPointing) ? cosine : std::max(record.preCosPointing, cosine);
        }
      }
      record.preFlight = v0.flight;
    }
    // The legs' times at the start (`timeAt`).
    {
      const auto [tPositive, sPositive] = timeAt(event, published.rowsOf(positive), pairLegs[0], start, pPositive, static_cast<double>(massOf(hypothesis.species[0])), std::span<const Scalar>{tofResolution});
      const auto [tNegative, sNegative] = timeAt(event, published.rowsOf(negative), pairLegs[1], start, pNegative, static_cast<double>(massOf(hypothesis.species[1])), std::span<const Scalar>{tofResolution});
      record.tofDeltaPS = static_cast<float>(tPositive - tNegative);
      record.tofSigmaPS = static_cast<float>(std::hypot(sPositive, sNegative));
    }
    // Its MC class.
    record.primaries = static_cast<std::uint8_t>((isPrimary(positive) ? 1 : 0) + (isPrimary(negative) ? 1 : 0));
    const auto truthPositive = trueSpeciesOf(positive);
    const auto truthNegative = trueSpeciesOf(negative);
    record.pidMatch = static_cast<std::uint8_t>(truthPositive && truthNegative && *truthPositive == hypothesis.species[0] && *truthNegative == hypothesis.species[1] ? 1U : 0U);
    if (fake[positive] != 0U || fake[negative] != 0U) {
      record.truthClass = static_cast<std::uint8_t>(FinderClass::kFake);
    } else if (mc.sameMother) {
      const auto* m = trees.find(mc.mother);
      record.mother = mc.mother;
      record.motherPdg = m != nullptr ? m->pdg : 0;
      if (mc.decay != decayOfLeg.end()) {
        const bool chargesRight = particleCharge(event.particles->at(particleOf[positive]).pdg) > 0. && particleCharge(event.particles->at(particleOf[negative]).pdg) < 0.;
        record.truthClass = static_cast<std::uint8_t>(!chargesRight ? FinderClass::kWrongCharge : (decays[mc.decay->second].hypothesis == static_cast<std::int32_t>(h) ? FinderClass::kTrue : FinderClass::kOtherHypothesis));
      } else {
        record.truthClass = static_cast<std::uint8_t>(FinderClass::kOtherDecay);
      }
    } else {
      const bool positiveLeg = decayOfLeg.contains(particleOf[positive]);
      const bool negativeLeg = decayOfLeg.contains(particleOf[negative]);
      record.truthClass = static_cast<std::uint8_t>(positiveLeg != negativeLeg ? FinderClass::kOneLeg : FinderClass::kCombinatorial);
    }
    // Its fit and point.
    const auto chosen = fit.chosen;
    record.collision = finder.collision[chosen == SecondaryVertexGroups::kNone ? g : chosen];
    record.s2Positive = s2At(v0.ePositive, chosen);
    record.s2Negative = s2At(v0.eNegative, chosen);
    record.shared = static_cast<std::uint16_t>(v0.sharedEnd - g);
    record.vertex = chosen == SecondaryVertexGroups::kNone ? -1 : finder.vertex[chosen];
    if (const auto pairCollision = mc.sameMother ? collisionOf(mc.mother) : FinderGroups::kNoCollision; pairCollision != FinderGroups::kNoCollision) {
      bool shared = false;
      for (auto k = g; k < v0.sharedEnd && !shared; ++k) {
        shared = finder.collision[k] == pairCollision;
      }
      record.rightShared = static_cast<std::int8_t>(shared ? 1 : 0);
      record.chosenRight = static_cast<std::int8_t>(chosen != SecondaryVertexGroups::kNone && finder.collision[chosen] == pairCollision ? 1 : 0);
    }
    writeCandidateFit(record.fit, result);
    if (result.fit.status == VertexFitStatus::kOk) {
      record.radius = static_cast<float>(std::hypot(result.fit.vertex[0], result.fit.vertex[1]));
      record.ahead = static_cast<std::uint8_t>(fit.ahead);
      const auto ap = armenteros(result.fit);
      record.alpha = ap.alpha;
      record.qT = ap.qT;
    }
    if (mc.own) {
      // The decay's own candidate: its record's fit (one writer per decay).
      auto& decay = decays[mc.decay->second];
      if (h != 0U) {
        decay.rejection = result.fit.status != VertexFitStatus::kOk ? LambdaRejection::kNotFitted : lambdaRejectionOf(compositeCut(result, fit.ahead, svCuts.channels[v0.channel], svCuts));
      }
      auto& d = decay.record;
      decay.fitted = true;
      decay.pointed = chosen != SecondaryVertexGroups::kNone;
      writeCandidateFit(d.fit, result);
      d.s2Positive = record.s2Positive;
      d.s2Negative = record.s2Negative;
      d.shared = record.shared;
      d.vertex = record.vertex;
      d.rightShared = record.rightShared;
      d.chosenRight = record.chosenRight;
      if (result.fit.status == VertexFitStatus::kOk) {
        writeVertexResiduals(d.residuals, result.fit, decay.mother->vertex, decayPointOf(trees, *decay.mother));
        d.alpha = record.alpha;
        d.qT = record.qT;
        d.ahead = static_cast<std::uint8_t>(fit.ahead);
        // The vertex choice against its collision's vertex.
        const auto pairCollision = collisionOf(decay.mother->id);
        for (auto k = g; k < v0.sharedEnd; ++k) {
          if (finder.collision[k] != pairCollision || groups.point[k] < 0) {
            continue;
          }
          const auto& right = points[static_cast<std::uint32_t>(groups.point[k])].position;
          d.cosPointingRight = static_cast<float>(fitFlight(result.fit, points[static_cast<std::uint32_t>(groups.point[k])], hypothesis.massGeV).cosPointing);
          d.dzRightVertex = static_cast<float>(right[2] - decay.mother->vertex[2]);
          if (chosen != SecondaryVertexGroups::kNone && groups.point[chosen] >= 0) {
            d.dzChosenRight = static_cast<float>(points[static_cast<std::uint32_t>(groups.point[chosen])].position[2] - right[2]);
          }
          break;
        }
        decay_fit_detail::MomentumSum<double> total;
        for (std::uint32_t i = 0; i < result.fit.momenta.size(); ++i) {
          const auto& q = result.fit.momenta[i];
          total.add(decay_fit_detail::momentumOf<double>(q[0], q[1], q[2], decay_fit_detail::numeratorOf(result.fit.charges[i])).vector);
        }
        const auto& made = decay.mother->momentum;
        d.directionError = static_cast<float>(std::acos(std::clamp(dotOf(total.vector, made) / std::sqrt(total.squared() * dotOf(made, made)), -1., 1.)));
      }
    }
    return mc.own;
  };
  // The vertexer's products beside the study's records, full records and
  // all: their digests are the device's (`describeSecondaryVertexing`).
  auto& pool = *std::pmr::new_delete_resource();
  SecondaryVertexProducts products(true, pool);
  const auto onPairFitted = [&](std::uint32_t slice, const PairCandidate& v0, const DecayCandidate& candidate, const DecayCandidateResult& result, const PairFit& fit) {
    products.pairFitted(slice, v0, candidate, result, fit);
    const auto start = Clock::now();
    auto& kept = v0Kept[slice].emplace_back();
    kept.own = v0RecordOf(v0, candidate, result, fit, kept.record);
    kept.taken = fit.composite;
    mRecordNanoseconds += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
  };
  // A cascade candidate's MC side, from its Lambda's V0 record and its bachelor.
  struct CascadeTruth {
    const DecayFinderCandidateRecord* v0 = nullptr;
    bool ownLambda = false;
    std::unordered_map<std::uint64_t, std::size_t>::const_iterator cascade;
    bool clone = false;
    bool trueBachelor = false;
  };
  const auto cascadeTruthOf = [&](const SecondaryComposite& lambda, std::uint32_t bachelor) {
    CascadeTruth out{.v0 = &takenRecord[lambda.index], .ownLambda = takenOwn[lambda.index] != 0U, .cascade = cascadeOfLambda.end(), .clone = false, .trueBachelor = false};
    const auto& v0 = *out.v0;
    // its MC cascade, if the pair is an MC Lambda (its own hypothesis) from one
    out.cascade = v0.truthClass == static_cast<std::uint8_t>(FinderClass::kTrue) ? cascadeOfLambda.find(v0.mother) : cascadeOfLambda.end();
    out.clone = fake[bachelor] == 0U && ((fake[lambda.positive] == 0U && particleOf[bachelor] == particleOf[lambda.positive]) || (fake[lambda.negative] == 0U && particleOf[bachelor] == particleOf[lambda.negative]));
    out.trueBachelor = out.cascade != cascadeOfLambda.end() && fake[bachelor] == 0U && particleOf[bachelor] == cascades[out.cascade->second].bachelor->id;
    return out;
  };
  // The background sampled for measuring (`cascadeBackgroundPrescale`): one
  // candidate in N by its tracks, standing for N.
  const auto onSampleCascade = [&](const SecondaryComposite& lambda, std::uint32_t bachelor, std::uint32_t channel) {
    const auto omega = omegaOf(channel);
    if (prescale <= 1U || takenRecord[lambda.index].truthClass == static_cast<std::uint8_t>(FinderClass::kTrue)) {
      return true;
    }
    std::uint64_t key = (std::uint64_t{lambda.positive} * 0x9E3779B97F4A7C15ULL) ^ (std::uint64_t{lambda.negative} * 0xC2B2AE3D27D4EB4FULL) ^ (std::uint64_t{bachelor} * 0x165667B19E3779F9ULL) ^ std::uint64_t{omega != 0 ? 1U : 0U};
    key ^= key >> 31U;
    key *= 0xBF58476D1CE4E5B9ULL;
    key ^= key >> 29U;
    return key % prescale == 0U;
  };
  const auto onCascadeCut = [&](const CascadeCandidate& cascade) {
    if (cascade.cut != SecondaryVertexCut::kPassed) {
      const auto mc = cascadeTruthOf(*cascade.composite, cascade.bachelor);
      if (mc.trueBachelor && mc.ownLambda) {
        auto& truthCascade = cascades[mc.cascade->second];
        const auto own = trackOfLeg.find(truthCascade.bachelor->id);
        if (truthCascade.omega == omegaOf(cascade.channel) && own != trackOfLeg.end() && own->second == cascade.bachelor) {
          truthCascade.record.preselection = static_cast<std::uint8_t>(cascade.cut);
        }
      }
    }
  };
  // A cascade fit's record (its MC truth beside), the Lambda's mass free
  // (\a held 0) or held (1).
  const auto cascadeRecordOf = [&](const CascadeCandidate& cascade, std::int32_t held, const DecayCandidateResult& result, const CascadeFit& cascadeFit, CascadeFinderCandidateRecord& record) {
    const auto chosen = cascadeFit.chosen;
    const auto ahead = cascadeFit.ahead;
    const auto& lambda = *cascade.composite;
    const auto bachelor = cascade.bachelor;
    const auto omega = omegaOf(cascade.channel);
    const auto sign = signOf(cascade.channel);
    const auto mc = cascadeTruthOf(lambda, bachelor);
    const auto& v0 = *mc.v0;
    const auto bachelorTruth = trueSpeciesOf(bachelor);
    const Species bachelorSpecies = omega != 0 ? Species::kKaon : Species::kPion;
    record = CascadeFinderCandidateRecord{.timeframe = event.timeframe, .sign = static_cast<std::uint8_t>(sign), .omega = static_cast<std::uint8_t>(omega), .held = static_cast<std::uint8_t>(held), .lambdaClass = v0.truthClass, .s2Positive = v0.s2Positive, .s2Negative = v0.s2Negative, .lambdaV0Mass = v0.fit.mass, .lambdaV0SMass = v0.fit.sMass};
    // Before the fit: the cascade's start and the legs' momenta there.
    record.preMass = cascade.mass;
    record.preQT = cascade.qT;
    {
      const auto& x = cascade.cascadeStart;
      const auto& l = cascade.compositeStart;
      const auto& pLambda = cascade.pComposite;
      const Vec3D flight{l[0] - x[0], l[1] - x[1], l[2] - x[2]};
      const double fl = std::sqrt(dotOf(flight, flight));
      const double pl = std::sqrt(dotOf(pLambda, pLambda));
      if (fl > 0. && pl > 0.) {
        record.preCosLambda = static_cast<float>(dotOf(flight, pLambda) / (fl * pl));
      }
      if (pl > 0.) {
        // |(X - L) x pLambda| / |pLambda|: X's distance from the Lambda's line.
        const double cx = (-flight[1] * pLambda[2]) + (flight[2] * pLambda[1]);
        const double cy = (-flight[2] * pLambda[0]) + (flight[0] * pLambda[2]);
        const double cz = (-flight[0] * pLambda[1]) + (flight[1] * pLambda[0]);
        record.preGap = static_cast<float>(std::sqrt((cx * cx) + (cy * cy) + (cz * cz)) / pl);
      }
      record.preRadiusDiff = static_cast<float>(std::hypot(l[0], l[1]) - std::hypot(x[0], x[1]));
    }
    record.weight = v0.truthClass == static_cast<std::uint8_t>(FinderClass::kTrue) ? 1.F : static_cast<float>(prescale);
    record.pidMatch = static_cast<std::uint8_t>(v0.pidMatch != 0U && bachelorTruth && *bachelorTruth == bachelorSpecies ? 1U : 0U);
    record.primaries = static_cast<std::uint8_t>(v0.primaries + (isPrimary(bachelor) ? 1 : 0));
    const bool lambdaFake = v0.truthClass == static_cast<std::uint8_t>(FinderClass::kFake);
    if (lambdaFake || fake[bachelor] != 0U) {
      record.truthClass = static_cast<std::uint8_t>(CascadeClass::kFake);
    } else if (mc.clone) {
      record.truthClass = static_cast<std::uint8_t>(CascadeClass::kCloneBachelor);
    } else if (v0.truthClass == static_cast<std::uint8_t>(FinderClass::kTrue)) {
      if (mc.trueBachelor) {
        const auto& truthCascade = cascades[mc.cascade->second];
        record.truthClass = static_cast<std::uint8_t>(truthCascade.omega == omega ? CascadeClass::kTrue : CascadeClass::kReflection);
        record.cascade = truthCascade.mother->id;
      } else {
        record.truthClass = static_cast<std::uint8_t>(mc.cascade != cascadeOfLambda.end() ? CascadeClass::kOtherBachelor : CascadeClass::kPrimaryLambda);
      }
    } else if (v0.truthClass == static_cast<std::uint8_t>(FinderClass::kOtherHypothesis) || v0.truthClass == static_cast<std::uint8_t>(FinderClass::kWrongCharge)) {
      record.truthClass = static_cast<std::uint8_t>(CascadeClass::kWrongLambda);
    } else if (v0.truthClass == static_cast<std::uint8_t>(FinderClass::kOtherDecay)) {
      record.truthClass = static_cast<std::uint8_t>(CascadeClass::kOtherMother);
    } else {
      record.truthClass = static_cast<std::uint8_t>(CascadeClass::kCombinatorial);
    }
    // Its fit and point: the shared groups' its flight points at best.
    const auto common = cascade.group;
    record.collision = finder.collision[chosen == SecondaryVertexGroups::kNone ? common : chosen];
    record.shared = static_cast<std::uint16_t>(cascade.sharedEnd - common);
    record.vertex = chosen == SecondaryVertexGroups::kNone ? -1 : finder.vertex[chosen];
    const float s2Bachelor = s2At(cascade.eBachelor, chosen);
    record.s2Bachelor = s2Bachelor;
    writeCandidateFit(record.fit, result);
    const bool fitted = result.fit.status == VertexFitStatus::kOk;
    if (fitted) {
      const auto& fit = result.fit;
      record.ahead = static_cast<std::uint8_t>(ahead);
      record.lambdaMass = static_cast<float>(result.composites[0].mass);
      record.sLambdaMass = static_cast<float>(result.composites[0].sMass);
      record.radius = static_cast<float>(std::hypot(fit.vertices[0][0], fit.vertices[0][1]));
      record.lambdaRadius = static_cast<float>(std::hypot(fit.vertices[1][0], fit.vertices[1][1]));
      record.lambdaLength = static_cast<float>(result.compositeFlights[0].length);
      record.sLambdaLength = static_cast<float>(result.compositeFlights[0].sLength);
      record.lambdaCosPointing = static_cast<float>(result.compositeFlights[0].cosPointing);
    }
    // A true one's vertex under the other two scorings: the straight
    // flight's cosine of pointing, the helix's.
    if (fitted && held != 0 && record.cascade != 0U) {
      const auto root = rootState<kCascadeShape>(result.fit);
      const double mass = hypotheses[cascade.channel].massGeV;
      double straight = -2.;
      double helix = -2.;
      record.collisionStraight = FinderGroups::kNoCollision;
      record.collisionHelixCosine = FinderGroups::kNoCollision;
      for (auto k = common; k < cascade.sharedEnd; ++k) {
        if (groups.point[k] < 0) {
          continue;
        }
        const auto& at = points[static_cast<std::uint32_t>(groups.point[k])];
        if (const double cosine = fitFlight<kCascadeShape>(result.fit, at, mass).cosPointing; cosine > straight) {
          straight = cosine;
          record.collisionStraight = finder.collision[k];
        }
        if (const auto pointed = helixPointing(root.state, root.covariance, root.charge, mass, at, fieldScale, geometry.material()); pointed.found && pointed.cosPointing > helix) {
          helix = pointed.cosPointing;
          record.collisionHelixCosine = finder.collision[k];
        }
      }
    }
    // Its mother's own rows (the secondary vertexing's) and, tracked, the fit
    // without them beside.
    if (held != 0) {
      record.motherLayers = cascadeFit.layers;
      record.motherRows = static_cast<std::uint8_t>(cascadeFit.rows.size());
      record.trackedStatus = static_cast<std::uint8_t>(cascadeFit.trackedStatus);
      record.tracked = static_cast<std::uint8_t>(cascadeFit.tracked() ? 1U : 0U);
      record.pointChi2 = cascadeFit.pointChi2;
      record.pointSigma = cascadeFit.pointSigma;
      if (!cascadeFit.rows.empty()) {
        record.motherChi2 = std::accumulate(cascadeFit.rowChi2.begin(), cascadeFit.rowChi2.end(), 0.F);
      }
      for (const auto row : cascadeFit.rows) {
        record.motherFree = static_cast<std::uint8_t>(record.motherFree + (owned[row] == 0U ? 1U : 0U));
        record.motherTrue = static_cast<std::uint8_t>(record.motherTrue + (record.cascade != 0U && event.rows[row].carries(record.cascade) ? 1U : 0U));
      }
      if (const auto* untracked = cascadeFit.untracked; untracked != nullptr) {
        record.untrackedMass = static_cast<float>(untracked->kinematics.mass);
        record.untrackedSMass = static_cast<float>(untracked->kinematics.sMass);
        record.untrackedRadius = static_cast<float>(std::hypot(untracked->fit.vertices[0][0], untracked->fit.vertices[0][1]));
        record.untrackedCosPointing = untracked->hasPoint ? static_cast<float>(untracked->flight.cosPointing) : CascadeFinderCandidateRecord::kNaN;
        if (record.cascade != 0U) {
          const auto& decayPoint = decayPointOf(trees, *cascades[mc.cascade->second].mother);
          record.untrackedDXY = static_cast<float>(std::hypot(untracked->fit.vertex[0] - decayPoint[0], untracked->fit.vertex[1] - decayPoint[1]));
          record.untrackedDZ = static_cast<float>(untracked->fit.vertex[2] - decayPoint[2]);
          // The MC mother from its innermost crossing (its entry, its
          // momentum there) back along its helix, without material, to where
          // it was made: what scattering moved it by on the way.
          if (event.hits != nullptr) {
            const auto& mother = *cascades[mc.cascade->second].mother;
            const HitSegment* innermost = nullptr;
            for (const auto* segment : event.hits->segments(record.cascade)) {
              if (innermost == nullptr || std::hypot(segment->start[0], segment->start[1]) < std::hypot(innermost->start[0], innermost->start[1])) {
                innermost = segment;
              }
            }
            if (innermost != nullptr) {
              const auto& p = innermost->momentum;
              const double pt = std::hypot(p[0], p[1]);
              const double sinTheta = pt / std::hypot(pt, p[2]);
              const auto rho = static_cast<double>(event.propagator.curvature(static_cast<ExactScalar>(particleCharge(mother.pdg) / std::hypot(pt, p[2])), sinTheta));
              const double phi = std::atan2(p[1], p[0]);
              const double cx = innermost->start[0] - (std::sin(phi) / rho);
              const double cy = innermost->start[1] + (std::cos(phi) / rho);
              const double turn = toPMPiOf(std::atan2(mother.vertex[1] - cy, mother.vertex[0] - cx) - std::atan2(innermost->start[1] - cy, innermost->start[0] - cx));
              record.mcMissT = static_cast<float>(std::abs(std::hypot(mother.vertex[0] - cx, mother.vertex[1] - cy) - (1. / std::abs(rho))));
              record.mcMissZ = static_cast<float>(innermost->start[2] + ((turn / rho) * p[2] / pt) - mother.vertex[2]);
            }
          }
        }
      }
    }
    if (record.cascade != 0U) {
      auto& truthCascade = cascades[mc.cascade->second];
      const auto& decayPoint = decayPointOf(trees, *truthCascade.mother);
      if (fitted) {
        writeVertexResiduals(record, result.fit, truthCascade.mother->vertex, decayPoint);
      }
      auto& d = truthCascade.record;
      if (record.truthClass == static_cast<std::uint8_t>(CascadeClass::kTrue) && held != 0 && fitted) {
        d.recovered = 1U;
      }
      // its own candidate: its Lambda's own pair, its bachelor's own track, its own hypothesis (one writer per cascade)
      const auto own = trackOfLeg.find(truthCascade.bachelor->id);
      if (record.truthClass == static_cast<std::uint8_t>(CascadeClass::kTrue) && mc.ownLambda && own != trackOfLeg.end() && own->second == bachelor) {
        truthCascade.fitted = true;
        d.s2Bachelor = s2Bachelor;
        if (held != 0) {
          writeCandidateFit(d.fit, result);
          if (fitted) {
            writeVertexResiduals(d.residuals, result.fit, truthCascade.mother->vertex, decayPoint);
          }
          d.motherRows = record.motherRows;
          d.motherTrue = record.motherTrue;
          d.trackedStatus = record.trackedStatus;
          d.tracked = record.tracked;
          d.untrackedMass = record.untrackedMass;
          d.untrackedSMass = record.untrackedSMass;
          d.untrackedDXY = record.untrackedDXY;
          d.untrackedDZ = record.untrackedDZ;
        } else {
          d.statusFree = record.fit.status;
          d.massFree = record.fit.mass;
          d.sMassFree = record.fit.sMass;
          d.lambdaMass = record.lambdaMass;
          d.sLambdaMass = record.sLambdaMass;
        }
      }
    }
  };
  // A cascade with the Lambda's mass free (the study's own fit, as the
  // secondary vertexing makes the held one), then held.
  const auto onCascadeFitted = [&](std::uint32_t slice, const CascadeCandidate& cascade, const DecayCandidate& candidate, const DecayCandidateResult& result, const CascadeFit& fit, WorkspaceBuffer& workspace) {
    products.cascadeFitted(slice, cascade, candidate, result, fit, workspace);
    const auto start = Clock::now();
    const auto& lambda = *cascade.composite;
    DecayCandidate free{.hypothesis = static_cast<std::uint16_t>(freeOf[cascade.channel]), .point = -1, .entries = {}, .start = {}};
    free.entries.push_back(static_cast<std::uint32_t>(lambda.ePositive));
    free.entries.push_back(static_cast<std::uint32_t>(lambda.eNegative));
    free.entries.push_back(static_cast<std::uint32_t>(cascade.eBachelor));
    static_cast<void>(startDecayCandidate(free, allHypotheses, daughters, static_cast<std::uint32_t>(points.size())));
    SecondaryFitOutput freeOutput;
    fitSecondaryHost(studyFits, secondaryFitInput(free, cascade.group, cascade.sharedEnd), {}, workspace, freeOutput);
    free.point = freeOutput.chosen == kNoSecondaryGroup ? -1 : groups.point[freeOutput.chosen];
    const CascadeFit freeFit{.chosen = freeOutput.chosen, .ahead = freeOutput.ahead};
    auto& kept = cascadeKept[slice];
    cascadeRecordOf(cascade, 0, freeOutput.result, freeFit, kept.emplace_back());
    cascadeRecordOf(cascade, 1, result, fit, kept.emplace_back());
    mRecordNanoseconds += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
  };
  // The three-body decays: each MC decay's own seed and candidate (its
  // slots' own tracks, its channel), their values before the fit whatever
  // the cuts made of them; and per channel the distributions of its seeds'
  // mass less their bound and its candidates' less the mother's, among those
  // its other cuts took (`ThreeBodyMassBinRecord`).
  auto& threeBodies = truth.threeBodies;
  const auto& threeBodyOfLeg = truth.threeBodyOfLeg;
  // The seed kinds as the secondary vertexing makes them (the three-body
  // channels' first two species, in their first channel's order), each
  // kind's channels; per channel its kind and its bit in a seed's channels.
  std::vector<std::pair<Species, Species>> seedKinds;
  std::vector<std::vector<std::uint32_t>> kindChannels;
  std::vector<std::uint32_t> kindOf(nChannels, 0U);
  std::vector<std::uint32_t> seedBit(nChannels, 0U);
  for (std::uint32_t c = 0; c < nChannels; ++c) {
    if (!channels[c].threeBody()) {
      continue;
    }
    const std::pair<Species, Species> kind{channels[c].hypothesis.species[0], channels[c].hypothesis.species[1]};
    auto found = std::ranges::find(seedKinds, kind);
    if (found == seedKinds.end()) {
      seedKinds.push_back(kind);
      kindChannels.emplace_back();
      found = seedKinds.end() - 1;
    }
    kindOf[c] = static_cast<std::uint32_t>(found - seedKinds.begin());
    seedBit[c] = static_cast<std::uint32_t>(kindChannels[kindOf[c]].size());
    kindChannels[kindOf[c]].push_back(c);
  }
  std::vector<std::atomic<std::uint64_t>> threeBodyBins(std::size_t{2U} * nChannels * kThreeBodyBins);
  const auto fillBin = [&](std::uint32_t c, std::uint32_t quantity, double value) { threeBodyBins[(((2U * c) + quantity) * kThreeBodyBins) + threeBodyBinOf(value)].fetch_add(1U, std::memory_order_relaxed); };
  // The MC three-body decay whose own tracks in its first two slots are
  // \a positive and \a negative, or none.
  const auto ownThreeBody = [&](std::uint32_t positive, std::uint32_t negative) -> TruthThreeBody* {
    if (fake[positive] != 0U || fake[negative] != 0U) {
      return nullptr;
    }
    const auto found = threeBodyOfLeg.find(particleOf[positive]);
    if (found == threeBodyOfLeg.end()) {
      return nullptr;
    }
    auto& decay = threeBodies[found->second];
    const auto own = [&](std::uint32_t slot, std::uint32_t t) {
      const auto leg = trackOfLeg.find(decay.legs[slot]->id);
      return leg != trackOfLeg.end() && leg->second == t;
    };
    return own(0U, positive) && own(1U, negative) ? &decay : nullptr;
  };
  // A seed's mass and its positive's qT at the start under channel \a c.
  const auto seedValuesOf = [&](const SecondarySeed& seed, std::uint32_t c) {
    const auto& h = hypotheses[c];
    const auto& a = seed.pPositive;
    const auto& b = seed.pNegative;
    const Vec3D total{a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    const double m1 = massOf(h.species[0]);
    const double m2 = massOf(h.species[1]);
    const double energy = std::sqrt(dotOf(a, a) + (m1 * m1)) + std::sqrt(dotOf(b, b) + (m2 * m2));
    const double p = std::sqrt(dotOf(total, total));
    const double along = p > 0. ? dotOf(a, total) / p : 0.;
    return std::pair<float, float>{static_cast<float>(std::sqrt(std::max((energy * energy) - dotOf(total, total), 0.))), static_cast<float>(std::sqrt(std::max(dotOf(a, a) - (along * along), 0.)))};
  };
  const auto onSeedCut = [&](const SeedCandidate& seed) {
    for (const auto c : kindChannels[seed.kind]) {
      const auto cut = seedCut(seed, svCuts.channels[c]);
      if (cut == SecondaryVertexCut::kPassed || cut == SecondaryVertexCut::kMass) {
        fillBin(c, 0U, static_cast<double>(seed.mass) - (hypotheses[c].massGeV - static_cast<double>(massOf(hypotheses[c].species[2]))));
      }
    }
    auto* decay = ownThreeBody(seed.positive, seed.negative);
    if (decay == nullptr || kindOf[decay->channel] != seed.kind) {
      return;
    }
    auto& d = decay->record;
    decay->seedFormed = true;
    d.seedMass = seed.mass;
    d.seedQT = seed.qT;
    d.seedGap = gapAcross(seed.gapZ, seed.cotTheta);
    decay->seedTaken = ((seed.channels >> seedBit[decay->channel]) & 1U) != 0U;
    if (!decay->seedTaken) {
      d.cut = static_cast<std::uint8_t>(seedCut(seed, svCuts.channels[decay->channel]));
    }
  };
  // Whether \a candidate is its MC decay's own, and that decay.
  const auto ownCandidate = [&](const ThreeBodyCandidate& candidate) -> TruthThreeBody* {
    auto* decay = ownThreeBody(candidate.seed->positive, candidate.seed->negative);
    if (decay == nullptr || decay->channel != candidate.channel || fake[candidate.third] != 0U) {
      return nullptr;
    }
    const auto leg = trackOfLeg.find(decay->legs[2]->id);
    return leg != trackOfLeg.end() && leg->second == candidate.third ? decay : nullptr;
  };
  const auto onThreeBodyCut = [&](const ThreeBodyCandidate& candidate) {
    if (candidate.cut == SecondaryVertexCut::kPassed || candidate.cut == SecondaryVertexCut::kMass) {
      fillBin(candidate.channel, 1U, static_cast<double>(candidate.mass) - hypotheses[candidate.channel].massGeV);
    }
    auto* decay = ownCandidate(candidate);
    if (decay == nullptr) {
      return;
    }
    auto& d = decay->record;
    decay->formed = true;
    d.preMass = candidate.mass;
    d.qT = candidate.qT;
    d.cut = static_cast<std::uint8_t>(candidate.cut);
  };
  std::vector<std::vector<ThreeBodyFinderCandidateRecord>> threeBodyKept;
  const auto onThreeBodyFitted = [&](std::uint32_t slice, const ThreeBodyCandidate& candidate, const DecayCandidate& decayCandidate, const DecayCandidateResult& result, const ThreeBodyFit& fit) {
    products.threeBodyFitted(slice, candidate, decayCandidate, result, fit);
    const auto start = Clock::now();
    auto& record = threeBodyKept[slice].emplace_back();
    record.timeframe = event.timeframe;
    record.channel = static_cast<std::uint8_t>(candidate.channel);
    std::tie(record.seedMass, record.seedQT) = seedValuesOf(*candidate.seed, candidate.channel);
    record.preMass = candidate.mass;
    record.qT = candidate.qT;
    record.preFlight = candidate.flight;
    record.trackPositive = candidate.seed->positive;
    record.trackNegative = candidate.seed->negative;
    record.trackThird = candidate.third;
    {
      const auto& seed = *candidate.seed;
      const Vec3D sum{seed.pPositive[0] + seed.pNegative[0] + candidate.pThird[0], seed.pPositive[1] + seed.pNegative[1] + candidate.pThird[1], seed.pPositive[2] + seed.pNegative[2] + candidate.pThird[2]};
      const double sumP = std::sqrt(dotOf(sum, sum));
      for (auto k = candidate.group; k < candidate.sharedEnd && sumP > 0.; ++k) {
        if (groups.point[k] < 0) {
          continue;
        }
        const auto& from = points[static_cast<std::uint32_t>(groups.point[k])].position;
        const Vec3D flight{seed.start[0] - from[0], seed.start[1] - from[1], seed.start[2] - from[2]};
        const double length = std::sqrt(dotOf(flight, flight));
        if (length > 0.) {
          const auto cosine = static_cast<float>(dotOf(flight, sum) / (length * sumP));
          record.preCosPointing = std::isnan(record.preCosPointing) ? cosine : std::max(record.preCosPointing, cosine);
        }
      }
    }
    writeCandidateFit(record.fit, result);
    const bool converged = result.fit.status == VertexFitStatus::kOk;
    if (converged) {
      record.radius = static_cast<float>(std::hypot(result.fit.vertex[0], result.fit.vertex[1]));
    }
    const auto chosen = fit.chosen;
    record.shared = static_cast<std::uint16_t>(candidate.sharedEnd - candidate.group);
    record.vertex = chosen == SecondaryVertexGroups::kNone ? -1 : finder.vertex[chosen];
    // Its MC class: an MC decay's three particles' tracks in its slots under
    // its channel (any of a particle's tracks, as a pair's and a cascade's),
    // or that decay's three tracks otherwise, or neither. Its own candidate
    // (`ownCandidate`) fills the decay's record.
    auto* own = ownCandidate(candidate);
    const std::array<std::uint32_t, 3> tracks{candidate.seed->positive, candidate.seed->negative, candidate.third};
    std::size_t first = std::numeric_limits<std::size_t>::max();
    bool same = true;
    for (const auto t : tracks) {
      const auto found = fake[t] != 0U ? threeBodyOfLeg.end() : threeBodyOfLeg.find(particleOf[t]);
      same = same && found != threeBodyOfLeg.end() && (first == std::numeric_limits<std::size_t>::max() || found->second == first);
      if (same) {
        first = found->second;
      }
    }
    const TruthThreeBody* decay = same ? &threeBodies[first] : nullptr;
    bool inSlots = decay != nullptr && decay->channel == candidate.channel;
    for (std::uint32_t slot = 0; slot < 3U && inSlots; ++slot) {
      inSlots = decay->legs[slot]->id == particleOf[tracks[slot]];
    }
    record.truthClass = static_cast<std::uint8_t>(inSlots ? ThreeBodyClass::kTrue : (same ? ThreeBodyClass::kOtherChannel : ThreeBodyClass::kOther));
    if (decay != nullptr) {
      record.decay = decay->mother->id;
      const auto collision = collisionOf(decay->mother->id);
      bool shared = false;
      for (auto k = candidate.group; k < candidate.sharedEnd && !shared; ++k) {
        shared = finder.collision[k] == collision;
      }
      record.rightShared = static_cast<std::int8_t>(shared ? 1 : 0);
      record.chosenRight = static_cast<std::int8_t>(chosen != SecondaryVertexGroups::kNone && finder.collision[chosen] == collision ? 1 : 0);
    }
    if (own != nullptr) {
      auto& d = own->record;
      writeCandidateFit(d.fit, result);
      if (converged) {
        writeVertexResiduals(d.residuals, result.fit, own->mother->vertex, decayPointOf(trees, *own->mother));
      }
      d.shared = record.shared;
      d.rightShared = record.rightShared;
      d.chosenRight = record.chosenRight;
    }
    mRecordNanoseconds += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
  };
  const auto onBeginSlices = [&](std::uint32_t slots) {
    products.beginSlices(slots);
    v0Kept.resize(std::max<std::size_t>(v0Kept.size(), slots));
    cascadeKept.resize(std::max<std::size_t>(cascadeKept.size(), slots));
    threeBodyKept.resize(std::max<std::size_t>(threeBodyKept.size(), slots));
  };
  // A slice's records written, in slice order; the Lambdas taken ranked so.
  const auto onEndSlice = [&](std::uint32_t slot) {
    products.endSlice(slot);
    const auto writeStart = Clock::now();
    auto& v0s = v0Kept[slot];
    for (const auto& one : v0s) {
      mWriter->write(one.record);
      if (one.taken) {
        takenRecord.push_back(one.record);
        takenOwn.push_back(one.own ? 1U : 0U);
      }
    }
    mPairs += v0s.size();
    v0s.clear();
    auto& slotCascades = cascadeKept[slot];
    for (const auto& record : slotCascades) {
      mCascadeWriter->write(record);
    }
    mCascadeCandidates += slotCascades.size();
    slotCascades.clear();
    auto& slotThreeBodies = threeBodyKept[slot];
    for (const auto& record : slotThreeBodies) {
      mThreeBodyWriter->write(record);
    }
    mThreeBodyFitted += slotThreeBodies.size();
    slotThreeBodies.clear();
    mWriteSeconds += secondsSince(writeStart);
  };
  // A collision's charm candidates (CharmFinder.h): every combination of its
  // tracks of a hypothesis's charges, each slot assignment the hypothesis
  // tells apart, one fit each.
  // The mass of \a tracks under charm hypothesis \a k from their momenta at
  // their first measurements (the table's refits); NaN where a refit failed.
  const auto preMassOf = [&](std::size_t k, std::span<const std::uint32_t> tracks) {
    const auto& hypothesis = hypotheses[charmFirst + k];
    decay_fit_detail::MomentumSum<double> sum;
    for (std::uint32_t slot = 0; slot < tracks.size(); ++slot) {
      const auto e = table.entryOf(tracks[slot], static_cast<std::uint8_t>(table.speciesIndex(hypothesis.species[slot])));
      if (e < 0 || entries.status[static_cast<std::uint32_t>(e)] != PropagationStatus::kOk) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      const auto& state = entries.state[static_cast<std::uint32_t>(e)];
      const auto momentum = decay_fit_detail::momentumOf<double>(state.phi(), state.theta(), state.qOverP(), absChargeOf(hypothesis.species[slot]));
      sum.add(momentum.vector, decay_fit_detail::energyOf(momentum, massOf(hypothesis.species[slot])));
    }
    return std::sqrt(std::max(sum.massSquared(), 0.));
  };
  const auto insideWindow = [&](std::size_t k, double preMass) { return k < 2U || std::abs(preMass - hypotheses[charmFirst + k].massGeV) < param.charmPreMassWindow; };
  // The perfect association's alone: a group is a collision.
  const auto findCharm = [&](std::uint32_t g, WorkspaceBuffer& workspace, std::vector<CharmFinderCandidateRecord>& out) {
    out.clear();
    const auto collision = finder.collision[g];
    const auto point = groups.point[g];
    const std::array lists{groups.list(g, 0U), groups.list(g, 1U)};
    const auto fitOne = [&](std::size_t k, std::span<const std::uint32_t> tracks) {
      const auto h = charmFirst + k;
      const auto& hypothesis = hypotheses[h];
      const double preMass = preMassOf(k, tracks);
      if (!insideWindow(k, preMass)) {
        return; // a three-prong outside the pre-fit mass window: no candidate
      }
      CharmFinderCandidateRecord record{.timeframe = event.timeframe, .collision = collision, .hypothesis = static_cast<std::uint8_t>(k), .preMass = static_cast<float>(preMass)};
      DecayCandidate candidate{.hypothesis = static_cast<std::uint16_t>(h), .point = point, .entries = {}, .start = {}};
      bool refitted = true;
      bool pid = true;
      std::array<float*, 3> s2Slots{&record.s2First, &record.s2Second, &record.s2Third};
      float ptMin = std::numeric_limits<float>::infinity();
      for (std::uint32_t slot = 0; slot < tracks.size(); ++slot) {
        const auto e = table.entryOf(tracks[slot], static_cast<std::uint8_t>(table.speciesIndex(hypothesis.species[slot])));
        candidate.entries.push_back(static_cast<std::uint32_t>(e));
        refitted = refitted && entries.status[static_cast<std::uint32_t>(e)] == PropagationStatus::kOk;
        *s2Slots[slot] = s2At(e, g);
        if (refitted) {
          const auto& state = entries.state[static_cast<std::uint32_t>(e)];
          ptMin = std::min(ptMin, static_cast<float>(absChargeOf(hypothesis.species[slot]) * std::abs(std::sin(state.theta()) / state.qOverP())));
        }
        const auto trueSpecies = speciesOf(event.particles->at(particleOf[tracks[slot]]).pdg);
        pid = pid && trueSpecies && *trueSpecies == hypothesis.species[slot];
      }
      record.ptMin = refitted ? ptMin : CharmFinderCandidateRecord::kNaN;
      record.pidMatch = pid ? 1U : 0U;
      // The MC class: the tracks' common charm ancestor, its decay's set.
      const TruthCharm* own = classifyCharm(record, k, hypothesis, tracks, trees, association, charmAncestor, truth, legs);
      DecayCandidateResult result;
      const auto started = std::chrono::steady_clock::now();
      if (refitted) {
        static_cast<void>(startDecayCandidate(candidate, allHypotheses, daughters, static_cast<std::uint32_t>(points.size())));
      }
      fitDecayCandidate(candidate, allHypotheses, daughters, geometry.material(), std::span<const MeasuredPoint>{points}, workspace, result);
      record.microseconds = static_cast<float>(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count());
      writeCandidateFit(record.fit, result);
      const bool fitted = result.fit.status == VertexFitStatus::kOk;
      if (fitted) {
        record.radius = static_cast<float>(std::hypot(result.fit.vertex[0], result.fit.vertex[1]));
        record.ahead = static_cast<std::uint8_t>(leavesAhead(candidate, allHypotheses, daughters, result));
        if (point >= 0) {
          DecayCandidateResult made;
          fitDecayCandidate(candidate, allHypotheses, daughters, geometry.material(), std::span<const MeasuredPoint>{points}, workspace, made, {}, &points[static_cast<std::uint32_t>(point)]);
          if (made.fit.status == VertexFitStatus::kOk) {
            record.pointChi2 = static_cast<float>(made.fit.chi2 - result.fit.chi2);
          }
        }
        if (record.truthClass == static_cast<std::uint8_t>(CharmClass::kTrue) || record.truthClass == static_cast<std::uint8_t>(CharmClass::kReflection)) {
          const auto* mother = trees.find(record.mother);
          writeVertexResiduals(record, result.fit, mother->vertex, decayPointOf(trees, *mother));
        }
      }
      if (record.truthClass == static_cast<std::uint8_t>(CharmClass::kTrue) && fitted) {
        charms[charmOfMother.at(record.mother)].record.recovered = 1U;
      }
      if (own != nullptr) {
        // its own candidate (one writer per decay)
        auto& charm = charms[charmOfMother.at(record.mother)];
        charm.fitted = true;
        auto& d = charm.record;
        writeCandidateFit(d.fit, result);
        d.pointChi2 = record.pointChi2;
        if (fitted) {
          writeVertexResiduals(d.residuals, result.fit, charm.mother->vertex, decayPointOf(trees, *charm.mother));
        }
        if (const auto mc = event.collisions->find(collision); fitted && mc != event.collisions->end()) {
          const MeasuredPoint exact{.position = mc->second};
          DecayCandidateResult made;
          fitDecayCandidate(candidate, allHypotheses, daughters, geometry.material(), std::span<const MeasuredPoint>{points}, workspace, made, {}, &exact);
          if (made.fit.status == VertexFitStatus::kOk) {
            d.mcPointChi2 = static_cast<float>(made.fit.chi2 - result.fit.chi2);
          }
        }
      }
      out.push_back(record);
    };
    // D0 and its conjugate: every opposite-charge pair.
    for (const auto positive : lists[0]) {
      for (const auto negative : lists[1]) {
        const std::array<std::uint32_t, 2> pair{positive, negative};
        fitOne(0, pair);
        fitOne(1, pair);
      }
    }
    // The three-prongs: two of the first charge (the sign's), one of the other.
    for (std::size_t sign = 0; sign < 2U; ++sign) {
      const auto& same = lists[sign];
      const auto& other = lists[1U - sign];
      for (std::size_t i = 0; i < same.size(); ++i) {
        for (std::size_t j = i + 1; j < same.size(); ++j) {
          for (const auto third : other) {
            const std::array<std::uint32_t, 3> ij{same[i], same[j], third};
            const std::array<std::uint32_t, 3> ji{same[j], same[i], third};
            fitOne(2 + sign, ij); // D+: the two pions once
            fitOne(4 + sign, ij);
            fitOne(4 + sign, ji);
            fitOne(6 + sign, ij);
            fitOne(6 + sign, ji);
          }
        }
      }
    }
  };
  mTruthSeconds += secondsSince(truthStart);
  CallbackSink sink{onBeginSlices, onPairCut, onPairFitted, onSampleCascade, onCascadeCut, onCascadeFitted, onSeedCut, onThreeBodyCut, onThreeBodyFitted, onEndSlice};
  const auto pairingStart = Clock::now();
  const auto report = [&] {
    if (!mDevice) {
      return runSecondaryVertexing(daughters, groups, std::span<const MeasuredPoint>{points}, std::span<const SecondaryVertexChannel>{channels}, settings, *event.arena, pool, sink);
    }
    const auto& material = event.geometry->material();
    if (mConfigured != &material) {
      if (!mDevice->configure(material)) {
        throw std::runtime_error("decay finder study: the material does not fit the device arena");
      }
      mConfigured = &material;
    }
    return runSecondaryVertexing(daughters, groups, std::span<const MeasuredPoint>{points}, std::span<const SecondaryVertexChannel>{channels}, settings, *mDevice, *event.arena, pool, sink, &mDeviceTotal);
  }();
  mPairingSeconds += secondsSince(pairingStart);
  if (report.status != StageStatus::kComplete) {
    throw std::runtime_error("decay finder study: the secondary vertexing ran out of memory");
  }
  mProducts.push_back(std::format("timeframe {}: {}", event.timeframe, describeSecondaryVertexing(report, products)));
  // The products' MC labels as the device makes them (each track's from its
  // particle), and the records true by them (SecondaryVertex.h's rule).
  {
    std::vector<o2::MCCompLabel> trackLabels(n);
    for (std::uint32_t t = 0; t < n; ++t) {
      trackLabels[t] = trackLabel({.particle = particleOf[t], .good = fake[t] == 0U});
    }
    const auto labels = secondaryVertexLabels<Det>(products, std::span<const o2::MCCompLabel>{trackLabels}, [&](std::uint32_t row) { return static_cast<const RowParticles&>(event.rows[row]); }, pool);
    const auto good = [](const o2::MCCompLabel& label) { return label.isSet() && !label.isFake(); };
    // Pair record \a i's MC V0, none unless it is true.
    const auto truePair = [&](std::uint32_t i) -> const TruthV0* {
      const auto& positive = labels.pairs[2U * i];
      const auto& negative = labels.pairs[(2U * i) + 1U];
      if (!good(positive) || !good(negative)) {
        return nullptr;
      }
      const auto decay = decayOfLeg.find(positive.getTrackEventSourceID());
      if (decay == decayOfLeg.end()) {
        return nullptr;
      }
      const auto& v0 = decays[decay->second];
      const bool own = v0.legs[0]->id == positive.getTrackEventSourceID() && v0.legs[1]->id == negative.getTrackEventSourceID();
      return own && v0.hypothesis == static_cast<std::int32_t>(products.pairs()[i].channel) ? &v0 : nullptr;
    };
    const auto nPairs = static_cast<std::uint32_t>(products.pairs().size());
    const auto nCascades = static_cast<std::uint32_t>(products.cascades().size());
    std::uint32_t pairsTrue = 0;
    for (std::uint32_t i = 0; i < nPairs; ++i) {
      pairsTrue += truePair(i) != nullptr ? 1U : 0U;
    }
    std::uint32_t cascadesTrue = 0;
    for (std::uint32_t j = 0; j < nCascades; ++j) {
      const auto& cascade = products.cascades()[j];
      const auto* lambda = truePair(cascade.composite);
      const auto mc = lambda == nullptr ? cascadeOfLambda.end() : cascadeOfLambda.find(lambda->mother->id);
      const auto& own = labels.cascades[2U * j];
      if (mc != cascadeOfLambda.end() && good(own) && own.getTrackEventSourceID() == cascades[mc->second].bachelor->id && cascades[mc->second].omega == omegaOf(cascade.channel)) {
        ++cascadesTrue;
      }
    }
    const auto nThreeBodies = static_cast<std::uint32_t>(products.threeBodies().size());
    std::uint32_t threeBodiesTrue = 0;
    for (std::uint32_t j = 0; j < nThreeBodies; ++j) {
      const auto* first = &labels.threeBodies[3U * j];
      const auto decay = good(first[0]) ? threeBodyOfLeg.find(first[0].getTrackEventSourceID()) : threeBodyOfLeg.end();
      if (decay == threeBodyOfLeg.end() || threeBodies[decay->second].channel != products.threeBodies()[j].channel) {
        continue;
      }
      bool own = true;
      for (std::uint32_t slot = 0; slot < 3U; ++slot) {
        own = own && good(first[slot]) && threeBodies[decay->second].legs[slot]->id == first[slot].getTrackEventSourceID();
      }
      threeBodiesTrue += own ? 1U : 0U;
    }
    mProducts.push_back(std::format("timeframe {}: {}; true by them {} of {} pairs, {} of {} cascades, {} of {} three-body decays", event.timeframe, describeSecondaryVertexLabels(labels), pairsTrue, nPairs, cascadesTrue, nCascades, threeBodiesTrue, nThreeBodies));
  }
  for (std::size_t r = 0; r < mRejected.size(); ++r) {
    mRejected[r] += report.pairCuts[r];
    mCascadeRefused[r] += report.cascadeCuts[r];
  }
  mFitted += report.pairsConverged;
  mLambdasTaken += report.compositeCuts[static_cast<std::size_t>(CompositeCut::kTaken)];
  mCascadesFitted += report.cascadesConverged;
  mV0Seconds += report.pairSeconds;
  mCascadeSeconds += report.cascadeSeconds;
  mThreeBodySeconds += report.threeBodySeconds;
  mHandOnSeconds += report.handOnSeconds;
  mSeeds += report.seeds;
  mSeedsKept += report.seedsKept;
  mThreeBodyCandidates += std::accumulate(report.threeBodyCuts.begin(), report.threeBodyCuts.end(), std::uint64_t{0U});
  mThreeBodiesConverged += report.threeBodiesConverged;

  // Each MC three-body decay's stage; the distributions' bins.
  {
    const auto threeBodyStart = Clock::now();
    for (auto& decay : threeBodies) {
      auto& d = decay.record;
      const auto& h = hypotheses[decay.channel];
      std::array<std::uint32_t, 3> tracks{};
      for (std::uint32_t slot = 0; slot < 3U; ++slot) {
        const auto found = trackOfLeg.find(decay.legs[slot]->id);
        if (found == trackOfLeg.end()) {
          d.missing |= static_cast<std::uint8_t>(1U << slot);
        } else {
          tracks[slot] = found->second;
        }
      }
      const auto refitted = [&](std::uint32_t slot) {
        const auto e = table.entryOf(tracks[slot], static_cast<std::uint8_t>(table.speciesIndex(h.species[slot])));
        return e >= 0 && entries.status[static_cast<std::uint32_t>(e)] == PropagationStatus::kOk;
      };
      ThreeBodyStage stage = ThreeBodyStage::kFound;
      if (d.missing != 0U) {
        stage = ThreeBodyStage::kNotFound;
      } else if (!param.combineContributors && std::ranges::any_of(tracks, [&](std::uint32_t t) { return association.contributor(t); })) {
        stage = ThreeBodyStage::kContributor;
      } else if (!refitted(0U) || !refitted(1U) || !refitted(2U)) {
        stage = ThreeBodyStage::kRefitFailed;
      } else if (!decay.seedFormed) {
        stage = ThreeBodyStage::kSeedNotFormed;
      } else if (!decay.seedTaken) {
        stage = ThreeBodyStage::kSeedCut;
      } else if (!decay.formed) {
        stage = ThreeBodyStage::kThirdNotFormed;
      } else if (d.cut != static_cast<std::uint8_t>(SecondaryVertexCut::kPassed)) {
        stage = ThreeBodyStage::kCut;
      } else if (d.fit.status != static_cast<std::uint8_t>(VertexFitStatus::kOk)) {
        stage = ThreeBodyStage::kFitFailed;
      }
      d.stage = static_cast<std::uint8_t>(stage);
      mThreeBodyFound += stage == ThreeBodyStage::kFound ? 1U : 0U;
      mThreeBodyDecayWriter->write(d);
    }
    mThreeBodyDecays += threeBodies.size();
    for (std::uint32_t c = 0; c < nChannels; ++c) {
      for (std::uint32_t quantity = 0; quantity < 2U; ++quantity) {
        for (std::uint32_t bin = 0; bin < kThreeBodyBins; ++bin) {
          if (const auto count = threeBodyBins[(((2U * c) + quantity) * kThreeBodyBins) + bin].load(); count != 0U) {
            mThreeBodyBinWriter->write(ThreeBodyMassBinRecord{.timeframe = event.timeframe, .channel = static_cast<std::uint8_t>(c), .quantity = static_cast<std::uint8_t>(quantity), .bin = static_cast<std::uint16_t>(bin), .count = count});
          }
        }
      }
    }
    mStageSeconds += secondsSince(threeBodyStart);
  }

  // The charm candidates (the perfect association's alone), the groups in
  // blocks, each block's records written before the next is fitted.
  if (!param.vertexerAssociation) {
    const auto charmStart = Clock::now();
    std::vector<std::vector<CharmFinderCandidateRecord>> perGroupCharm(std::min(nGroups, kCharmGroupsPerBlock));
    for (std::uint32_t first = 0; first < nGroups; first += kCharmGroupsPerBlock) {
      const auto last = std::min(nGroups, first + kCharmGroupsPerBlock);
      o2::gtrk::detail::parallelFor(*event.arena, first, last, 1, [&](std::uint32_t begin, std::uint32_t end) {
        WorkspaceBuffer workspace;
        for (auto g = begin; g < end; ++g) {
          findCharm(g, workspace, perGroupCharm[g - first]);
        }
      });
      for (auto g = first; g < last; ++g) {
        for (const auto& record : perGroupCharm[g - first]) {
          mCharmWriter->write(record);
          mCharmFitted += record.fit.status == static_cast<std::uint8_t>(VertexFitStatus::kOk) ? 1U : 0U;
          mCharmMicroseconds += static_cast<double>(record.microseconds);
        }
        mCharmCandidates += perGroupCharm[g - first].size();
      }
    }
    mCharmSeconds += secondsSince(charmStart);
  }

  const auto stageStart = Clock::now();
  // Whether a collision has a point: a mocked vertex; the vertexer's, a
  // vertex labelled with it.
  std::unordered_set<std::uint64_t> labelled;
  for (std::uint32_t g = 0; g < nGroups; ++g) {
    if (groups.point[g] >= 0) {
      labelled.insert(finder.collision[g]);
    }
  }
  const auto hasPoint = [&](std::uint64_t collision) { return param.vertexerAssociation ? labelled.contains(collision) : association.vertices.of(collision) >= 0; };

  // Each MC V0's stage.
  for (auto& decay : decays) {
    auto& d = decay.record;
    const auto positive = trackOfLeg.find(decay.legs[0]->id);
    const auto negative = trackOfLeg.find(decay.legs[1]->id);
    d.stage = static_cast<std::uint8_t>(v0Stage(decay, hypotheses[static_cast<std::size_t>(decay.hypothesis)], legs, association, table, param.combineContributors));
    {
      const auto& a = decay.legs[0]->momentum;
      const auto& b = decay.legs[1]->momentum;
      d.opening = static_cast<float>(std::acos(std::clamp(dotOf(a, b) / std::sqrt(dotOf(a, a) * dotOf(b, b)), -1., 1.)));
    }
    if (positive != trackOfLeg.end() && negative != trackOfLeg.end()) {
      const auto& hypothesis = hypotheses[static_cast<std::size_t>(decay.hypothesis)];
      for (std::uint32_t slot = 0; slot < 2U; ++slot) {
        const auto t = (slot == 0 ? positive : negative)->second;
        writeLegTruth(d, slot, t, published.rowsOf(t), *decay.legs[slot], hypothesis.species[slot], event, table);
        // Its refit under its true species, and where a failed one failed.
        if (const auto e = table.entryOf(t, static_cast<std::uint8_t>(table.speciesIndex(hypothesis.species[slot]))); e >= 0) {
          const auto entry = static_cast<std::uint32_t>(e);
          (slot == 0 ? d.refitStatusPositive : d.refitStatusNegative) = static_cast<std::uint8_t>(entries.status[entry]);
          if (entries.status[entry] != PropagationStatus::kOk) {
            (slot == 0 ? d.refitPassPositive : d.refitPassNegative) = static_cast<std::uint8_t>(entries.failedPass[entry]);
            const auto at = entries.failedMeasurement[entry];
            const std::span<const TrackReferenceRecord<Det>> references{published.rows.references};
            std::array<std::uint32_t, kMaxRefitRows> rows{};
            const auto taken = refitPathRows<Det>(*event.frame, references.subspan(published.rows.offsets[t], published.rows.offsets[t + 1U] - published.rows.offsets[t]), std::span{rows});
            const auto index = static_cast<std::uint32_t>(std::max<std::int32_t>(at, 0));
            if (at >= 0 && index < std::min(taken, kMaxRefitRows)) {
              const std::uint32_t row = rows[index];
              (slot == 0 ? d.refitLayerPositive : d.refitLayerNegative) = static_cast<std::uint8_t>(event.rows[row].layer);
            }
          }
        }
      }
    }
    mFound += d.stage == static_cast<std::uint8_t>(FinderStage::kFound) ? 1U : 0U;
    mDecayWriter->write(d);
  }
  mDecays += decays.size();

  // Each MC cascade's stage.
  for (auto& cascade : cascades) {
    auto& d = cascade.record;
    const auto& lambda = decays[cascade.lambda];
    const std::array<const TreeParticle*, 3> leaves{lambda.legs[0], lambda.legs[1], cascade.bachelor};
    std::array<std::uint32_t, 3> tracks{};
    for (std::size_t i = 0; i < leaves.size(); ++i) {
      const auto found = trackOfLeg.find(leaves[i]->id);
      if (found == trackOfLeg.end()) {
        d.missing |= static_cast<std::uint8_t>(1U << i);
        d.reversed |= static_cast<std::uint8_t>(reversedLeg.contains(leaves[i]->id) ? 1U << i : 0U);
      } else {
        tracks[i] = found->second;
      }
    }
    d.hasPoint = static_cast<std::uint8_t>(hasPoint(collisionOf(cascade.mother->id)) ? 1U : 0U);
    if (const auto* own = event.chains != nullptr ? event.chains->find(cascade.mother->id) : nullptr; own != nullptr) {
      d.mcRows = static_cast<std::uint8_t>(std::min<std::size_t>(own->rows.size(), 255U));
    }
    d.lambdaRejection = static_cast<std::uint8_t>(lambda.rejection);
    const auto stageOf = [&] {
      if (d.missing != 0U) {
        return CascadeStage::kNotFound;
      }
      if (!param.combineContributors && std::ranges::any_of(tracks, [&](std::uint32_t t) { return association.contributor(t); })) {
        return CascadeStage::kContributor;
      }
      const auto& lambdaHypothesis = hypotheses[static_cast<std::size_t>(lambda.hypothesis)];
      for (std::uint32_t i = 0; i < 2U; ++i) {
        const auto e = table.entryOf(tracks[i], static_cast<std::uint8_t>(table.speciesIndex(lambdaHypothesis.species[i])));
        if (e < 0 || entries.status[static_cast<std::uint32_t>(e)] != PropagationStatus::kOk) {
          return CascadeStage::kLambdaRefitFailed;
        }
      }
      if (!lambda.formed) {
        return CascadeStage::kLambdaNoSharedVertex;
      }
      if (!lambda.fitted) {
        return CascadeStage::kLambdaCut;
      }
      if (lambda.record.fit.status != static_cast<std::uint8_t>(VertexFitStatus::kOk)) {
        return CascadeStage::kLambdaFitFailed;
      }
      if (lambda.rejection != LambdaRejection::kTaken) {
        return CascadeStage::kLambdaRejected;
      }
      const auto eBachelor = table.entryOf(tracks[2], static_cast<std::uint8_t>(table.speciesIndex(cascade.omega != 0 ? Species::kKaon : Species::kPion)));
      if (eBachelor < 0 || entries.status[static_cast<std::uint32_t>(eBachelor)] != PropagationStatus::kOk) {
        return CascadeStage::kBachelorRefitFailed;
      }
      if (!cascade.fitted) {
        return d.preselection != 0U ? CascadeStage::kPreselection : CascadeStage::kNoSharedVertex;
      }
      if (d.fit.status == static_cast<std::uint8_t>(VertexFitStatus::kNoStart)) {
        return CascadeStage::kNoStart;
      }
      return d.fit.status == static_cast<std::uint8_t>(VertexFitStatus::kOk) ? CascadeStage::kFound : CascadeStage::kFitFailed;
    };
    d.stage = static_cast<std::uint8_t>(stageOf());
    mCascadesFound += d.stage == static_cast<std::uint8_t>(CascadeStage::kFound) ? 1U : 0U;
    mCascadeDecayWriter->write(d);
  }
  mCascades += cascades.size();

  // Each MC charm decay's stage: the perfect association's alone.
  if (param.vertexerAssociation) {
    charms.clear();
  }
  for (auto& charm : charms) {
    auto& d = charm.record;
    const auto& hypothesis = hypotheses[charmFirst + charm.hypothesis];
    std::array<std::uint32_t, 3> tracks{};
    for (std::uint32_t slot = 0; slot < charm.legs.size(); ++slot) {
      const auto found = trackOfLeg.find(charm.legs[slot]->id);
      if (found == trackOfLeg.end()) {
        d.missing |= static_cast<std::uint8_t>(1U << slot);
      } else {
        tracks[slot] = found->second;
      }
    }
    const std::span<const std::uint32_t> own{tracks.data(), charm.legs.size()};
    const auto stageOf = [&] {
      if (d.missing != 0U) {
        return CharmStage::kNotFound;
      }
      if (!param.combineContributors && std::ranges::any_of(own, [&](std::uint32_t t) { return association.contributor(t); })) {
        return CharmStage::kContributor;
      }
      for (std::uint32_t slot = 0; slot < own.size(); ++slot) {
        const auto e = table.entryOf(own[slot], static_cast<std::uint8_t>(table.speciesIndex(hypothesis.species[slot])));
        if (e < 0 || entries.status[static_cast<std::uint32_t>(e)] != PropagationStatus::kOk) {
          return CharmStage::kRefitFailed;
        }
      }
      d.preMass = static_cast<float>(preMassOf(charm.hypothesis, own));
      // its tracks' refits at their first rows against the MC
      if (event.hits != nullptr) {
        float qMax = 0.F;
        float angleMax = 0.F;
        bool any = false;
        for (std::uint32_t slot = 0; slot < own.size(); ++slot) {
          const auto e = table.entryOf(own[slot], static_cast<std::uint8_t>(table.speciesIndex(hypothesis.species[slot])));
          const double charge = particleCharge(charm.legs[slot]->pdg);
          const auto legTruth = stateTruth(geometry, *event.hits, *event.frame, entries.state[static_cast<std::uint32_t>(e)], charm.legs[slot]->id, published.rowsOf(own[slot]).front(), charge);
          if (!legTruth) {
            continue;
          }
          any = true;
          qMax = std::max(qMax, static_cast<float>(std::abs(legTruth->residual[kQOverP] / legTruth->sigma[kQOverP])));
          angleMax = std::max({angleMax, static_cast<float>(std::abs(legTruth->residual[kPhi] / legTruth->sigma[kPhi])), static_cast<float>(std::abs(legTruth->residual[kTheta] / legTruth->sigma[kTheta]))});
        }
        if (any) {
          d.qOverPPullMax = qMax;
          d.anglePullMax = angleMax;
        }
      }
      if (!insideWindow(charm.hypothesis, d.preMass)) {
        return CharmStage::kOutsideWindow;
      }
      if (!charm.fitted) {
        throw std::logic_error("decay finder study: an MC charm decay's own candidate was never fitted");
      }
      if (d.fit.status == static_cast<std::uint8_t>(VertexFitStatus::kNoStart)) {
        return CharmStage::kNoStart;
      }
      return d.fit.status == static_cast<std::uint8_t>(VertexFitStatus::kOk) ? CharmStage::kFound : CharmStage::kFitFailed;
    };
    d.stage = static_cast<std::uint8_t>(stageOf());
    mCharmFound += d.stage == static_cast<std::uint8_t>(CharmStage::kFound) ? 1U : 0U;
    mCharmDecayWriter->write(d);
  }
  mCharmDecays += charms.size();
  mStageSeconds += secondsSince(stageStart);
  mProcessSeconds += secondsSince(processStart);
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_DECAYFINDERSTUDY_H_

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

/// \file CascadeFinder.h
/// \brief The decay finder's cascades (Xi, Omega -> Lambda + meson): their
///        hypotheses, MC classes, loss stages and records (`decayfinder`,
///        DecayFinderStudy.h, finds them).
///
/// A cascade candidate is a Lambda candidate of the V0 pass a cascade takes
/// (SecondaryVertexing.h: its mass window, its vertex before both legs' first
/// measurements) with a bachelor: every other track of its groups of the
/// cascade's charge (a Lambda with a negative, an anti-Lambda with a
/// positive), never one of the Lambda's tracks, under Xi (a pion bachelor)
/// and Omega (a kaon). One passing the cuts before the fit
/// (SecondaryVertexSettings.h) is fitted with the Lambda's mass free and
/// held: one tree fit of its three tracks (the V0 fit only selects).

#ifndef GTRK_STUDY_CASCADEFINDER_H_
#define GTRK_STUDY_CASCADEFINDER_H_

#include "GenericTracking/Base/Species.h"
#include "GenericTracking/Study/DecayStudyTools.h"
#include "GenericTracking/Vertexing/DecayCandidateFit.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace o2::gtrk::study
{

/// Why a cascade does not take an MC Lambda's own candidate
/// (`CascadeFinderDecayRecord::lambdaRejection`): its V0 fit failed, or the
/// secondary vertexing's `compositeCut`.
enum class LambdaRejection : std::uint8_t {
  kTaken = 0,
  kNotFitted,
  kMass,
  kAhead
};

/// A cascade candidate's MC class (`CascadeFinderCandidateRecord::truthClass`), the first of:
enum class CascadeClass : std::uint8_t {
  kTrue = 1,      ///< an MC cascade's Lambda pair and bachelor, under its own hypothesis
  kReflection,    ///< the same under the other (a Xi fitted as Omega, or the reverse)
  kFake,          ///< a track without a good particle
  kCloneBachelor, ///< the bachelor a track of a Lambda leg's particle
  kOtherBachelor, ///< a cascade's Lambda with another bachelor
  kPrimaryLambda, ///< a Lambda from no cascade
  kWrongLambda,   ///< an MC V0's pair under another hypothesis, or a leg's charge wrong
  kOtherMother,   ///< a pair of one mother that is no V0 of the hypotheses
  kCombinatorial  ///< a pair of no common mother
};

/// Where an MC cascade was lost (`CascadeFinderDecayRecord::stage`), the first of:
enum class CascadeStage : std::uint8_t {
  kFound = 0,            ///< its own candidate (Lambda's mass held) was fitted
  kNotFound,             ///< a leaf has no good track of its own charge (`missing`, `reversed`)
  kContributor,          ///< a leaf's track entered its primary vertex's fit
  kLambdaRefitFailed,    ///< a Lambda leg's refit under its true species failed
  kLambdaFitFailed,      ///< the Lambda's own V0 fit (made) failed
  kLambdaRejected,       ///< its own Lambda candidate not taken (`lambdaRejection`)
  kBachelorRefitFailed,  ///< the bachelor's refit under its true species failed
  kNoStart,              ///< the tree gives no start
  kFitFailed,            ///< the fit failed
  kNoSharedVertex,       ///< the vertexer's association: its Lambda and its bachelor share no vertex, never combined
  kPreselection,         ///< its own candidate failed a cut before the fit (`CascadeFinderDecayRecord::preselection`)
  kLambdaNoSharedVertex, ///< the Lambda's legs share no vertex: its own pair never formed
  kLambdaCut             ///< the Lambda's own pair failed a cut before the fit (its V0 record's `preselection`)
};

/// One cascade candidate (`decayfinder`, a third file, `-cascades`).
struct CascadeFinderCandidateRecord {
  static constexpr std::string_view kName = "cascadeFinderCandidate";
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t timeframe = 0U;
  std::uint64_t collision = 0U;
  std::uint8_t sign = 0U;        ///< 0 a Lambda's (negative bachelor), 1 an anti-Lambda's
  std::uint8_t omega = 0U;       ///< 0 Xi, 1 Omega
  std::uint8_t held = 0U;        ///< the Lambda's mass held
  std::uint8_t truthClass = 0U;  ///< CascadeClass
  std::uint8_t lambdaClass = 0U; ///< its Lambda pair's FinderClass (DecayFinderStudy.h)
  std::uint8_t pidMatch = 0U;    ///< all three tracks' species their true ones
  std::uint8_t primaries = 0U;   ///< its tracks whose particle is a physical primary
  std::uint64_t cascade = 0U;    ///< the MC cascade of kTrue and kReflection, 0 otherwise
  float s2Positive = kNaN;       ///< the Lambda legs' S^2 (the V0 pass's)
  float s2Negative = kNaN;
  float s2Bachelor = kNaN;
  float lambdaV0Mass = kNaN; ///< the V0 fit's Lambda mass and sigma
  float lambdaV0SMass = kNaN;
  FitColumns fit{};        ///< the three tracks' mass, the cascade's flight from the point
  std::uint8_t ahead = 0U; ///< its tracks whose first measurement lies behind their fitted vertex
  float lambdaMass = kNaN; ///< the Lambda's in the tree fit
  float sLambdaMass = kNaN;
  float radius = kNaN;       ///< the cascade's vertex's transverse radius [cm]
  float lambdaRadius = kNaN; ///< the Lambda's
  float lambdaLength = kNaN; ///< the Lambda's flight from the cascade's vertex [cm]
  float sLambdaLength = kNaN;
  float lambdaCosPointing = kNaN;
  float dXY = kNaN; ///< kTrue and kReflection: the cascade's vertex less its MC decay point [cm]
  float dZ = kNaN;
  /// Lambda's mass held: its mother's own rows found (the secondary
  /// vertexing's, MotherSearch.h) and whether its fit with them converged and
  /// replaced the one without (`tracked`: the fit's columns above are then
  /// that fit's, the `untracked*` the one without).
  std::uint8_t motherLayers = 0U; ///< the layers searched
  std::uint8_t motherRows = 0U;
  std::uint8_t motherFree = 0U;    ///< of those, rows no committed track holds
  std::uint8_t motherTrue = 0U;    ///< of those, rows of the MC cascade (kTrue, kReflection)
  float motherChi2 = kNaN;         ///< the rows' gate chi2 summed
  std::uint8_t trackedStatus = 1U; ///< the fit with them: VertexFitStatus, kNoStart without rows
  std::uint8_t tracked = 0U;
  float untrackedMass = kNaN;
  float untrackedSMass = kNaN;
  float untrackedRadius = kNaN;
  float untrackedCosPointing = kNaN;
  float untrackedDXY = kNaN; ///< kTrue and kReflection
  float untrackedDZ = kNaN;
  /// With a point: its pointing chi2 there (2 degrees of freedom, along its
  /// helix, tracked from its innermost row: `helixPointing`) -- how well it
  /// points back --, and its residual's sigma across the flight [cm].
  float pointChi2 = kNaN;
  float pointSigma = kNaN;
  /// Tracked, kTrue and kReflection, with the MC hits: the MC mother carried
  /// back from its innermost crossing along its helix, without material, to
  /// where it was made: its miss there across and along the beam [cm], what
  /// scattering moved it by.
  float mcMissT = kNaN;
  float mcMissZ = kNaN;
  /// The association (DecayFinderStudy.h): the groups its Lambda's two
  /// tracks and its bachelor share, and the vertexer's vertex the cascade
  /// points at best (-1 for the perfect association or none). `collision`
  /// is the chosen group's MC collision.
  std::uint16_t shared = 0U;
  std::int32_t vertex = -1;
  /// kTrue and kReflection, the Lambda's mass held: the MC collision of the
  /// group the straight flight's cosine of pointing would choose, and the
  /// helix's (`helixPointing`'s cosine), beside `collision`'s choice by the
  /// helix's chi2 -- which of the two changes moved the choice.
  std::uint64_t collisionStraight = 0U;
  std::uint64_t collisionHelixCosine = 0U;
  /// Before the fit, from the cascade's start (`startDecayCandidate`, the
  /// Lambda's mass free: X the cascade's vertex, L the Lambda's) and the
  /// legs' momenta there (`momentumAt`): the cascade's mass, the Lambda at its
  /// nominal mass [GeV]; the bachelor's Armenteros qT against the cascade's
  /// momentum [GeV]; the cosine between the Lambda's momentum and L - X; the
  /// distance of X from the Lambda's line [cm]; L's transverse radius less
  /// X's [cm]. NaN without a start.
  float preMass = kNaN;
  float preQT = kNaN;
  float preCosLambda = kNaN;
  float preGap = kNaN;
  float preRadiusDiff = kNaN;
  /// The candidates it stands for: 1, or `GTRKDecay.
  /// cascadeBackgroundPrescale` for one of the background sampled.
  float weight = 1.F;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("collision", collision);
    visit("sign", sign);
    visit("omega", omega);
    visit("held", held);
    visit("truthClass", truthClass);
    visit("lambdaClass", lambdaClass);
    visit("pidMatch", pidMatch);
    visit("primaries", primaries);
    visit("cascade", cascade);
    visit("s2Positive", s2Positive);
    visit("s2Negative", s2Negative);
    visit("s2Bachelor", s2Bachelor);
    visit("lambdaV0Mass", lambdaV0Mass);
    visit("lambdaV0SMass", lambdaV0SMass);
    fit.columns(visit);
    visit("ahead", ahead);
    visit("lambdaMass", lambdaMass);
    visit("sLambdaMass", sLambdaMass);
    visit("radius", radius);
    visit("lambdaRadius", lambdaRadius);
    visit("lambdaLength", lambdaLength);
    visit("sLambdaLength", sLambdaLength);
    visit("lambdaCosPointing", lambdaCosPointing);
    visit("dXY", dXY);
    visit("dZ", dZ);
    visit("motherLayers", motherLayers);
    visit("motherRows", motherRows);
    visit("motherFree", motherFree);
    visit("motherTrue", motherTrue);
    visit("motherChi2", motherChi2);
    visit("trackedStatus", trackedStatus);
    visit("tracked", tracked);
    visit("untrackedMass", untrackedMass);
    visit("untrackedSMass", untrackedSMass);
    visit("untrackedRadius", untrackedRadius);
    visit("untrackedCosPointing", untrackedCosPointing);
    visit("untrackedDXY", untrackedDXY);
    visit("untrackedDZ", untrackedDZ);
    visit("pointChi2", pointChi2);
    visit("pointSigma", pointSigma);
    visit("mcMissT", mcMissT);
    visit("mcMissZ", mcMissZ);
    visit("shared", shared);
    visit("vertex", vertex);
    visit("collisionStraight", collisionStraight);
    visit("collisionHelixCosine", collisionHelixCosine);
    visit("preMass", preMass);
    visit("preQT", preQT);
    visit("preCosLambda", preCosLambda);
    visit("preGap", preGap);
    visit("preRadiusDiff", preRadiusDiff);
    visit("weight", weight);
  }
};

/// One MC cascade decaying into a Lambda (into its proton and pion) and a
/// charged pion (Xi) or kaon (Omega) (`decayfinder`, `-cascadeDecays`).
struct CascadeFinderDecayRecord {
  static constexpr std::string_view kName = "cascadeFinderDecay";
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t timeframe = 0U;
  std::uint64_t particle = 0U;
  std::uint64_t lambda = 0U; ///< its Lambda's particle (`DecayFinderDecayRecord::particle`)
  std::int32_t pdg = 0;
  float decayR = 0.F;       ///< the MC decay point's transverse radius [cm]
  float lambdaDecayR = 0.F; ///< the Lambda's
  float pt = 0.F;           ///< at production [GeV]
  float eta = 0.F;          ///< the mother's pseudorapidity and rapidity at production (`rapiditiesOf`)
  float y = 0.F;
  float ptPositive = 0.F; ///< the Lambda's daughters' and the bachelor's at production [GeV]
  float ptNegative = 0.F;
  float ptBachelor = 0.F;
  std::uint8_t stage = 0U;           ///< CascadeStage
  std::uint8_t missing = 0U;         ///< kNotFound: the leaves without a good track of their own charge, bits 1 the Lambda's positive, 2 its negative, 4 the bachelor
  std::uint8_t reversed = 0U;        ///< of those, the leaves with good tracks of the other charge alone, the same bits
  std::uint8_t lambdaRejection = 0U; ///< LambdaRejection of its own Lambda candidate
  std::uint8_t preselection = 0U;    ///< the cut before the fit its own candidate failed (`SecondaryVertexCut`), 0 none
  std::uint8_t hasPoint = 0U;        ///< its collision has a mocked primary vertex
  std::uint8_t recovered = 0U;       ///< some kTrue candidate (Lambda's mass held) was fitted, its own or a clone's
  float s2Bachelor = kNaN;
  FitColumns fit{};             ///< its own candidate's (Lambda's mass held), status 0 without one
  std::uint8_t statusFree = 0U; ///< and with the Lambda's mass free
  float massFree = kNaN;        ///< the Lambda's mass free
  float sMassFree = kNaN;
  float lambdaMass = kNaN; ///< free: the Lambda's in the tree fit
  float sLambdaMass = kNaN;
  ResidualColumns residuals{};  ///< the fitted cascade vertex's
  std::uint8_t mcRows = 0U;     ///< the cascade's own rows in the MC (its chain's)
  std::uint8_t motherRows = 0U; ///< its own candidate's (held): rows found, and of those its own
  std::uint8_t motherTrue = 0U;
  std::uint8_t trackedStatus = 1U; ///< as the candidate's (`CascadeFinderCandidateRecord`)
  std::uint8_t tracked = 0U;
  float untrackedMass = kNaN;
  float untrackedSMass = kNaN;
  float untrackedDXY = kNaN;
  float untrackedDZ = kNaN;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("particle", particle);
    visit("lambda", lambda);
    visit("pdg", pdg);
    visit("decayR", decayR);
    visit("lambdaDecayR", lambdaDecayR);
    visit("pt", pt);
    visit("eta", eta);
    visit("y", y);
    visit("ptPositive", ptPositive);
    visit("ptNegative", ptNegative);
    visit("ptBachelor", ptBachelor);
    visit("stage", stage);
    visit("missing", missing);
    visit("reversed", reversed);
    visit("lambdaRejection", lambdaRejection);
    visit("hasPoint", hasPoint);
    visit("recovered", recovered);
    visit("s2Bachelor", s2Bachelor);
    fit.columns(visit);
    visit("statusFree", statusFree);
    visit("massFree", massFree);
    visit("sMassFree", sMassFree);
    visit("lambdaMass", lambdaMass);
    visit("sLambdaMass", sLambdaMass);
    residuals.columns(visit);
    visit("mcRows", mcRows);
    visit("motherRows", motherRows);
    visit("motherTrue", motherTrue);
    visit("trackedStatus", trackedStatus);
    visit("tracked", tracked);
    visit("untrackedMass", untrackedMass);
    visit("untrackedSMass", untrackedSMass);
    visit("untrackedDXY", untrackedDXY);
    visit("untrackedDZ", untrackedDZ);
    visit("preselection", preselection);
  }
};

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_CASCADEFINDER_H_

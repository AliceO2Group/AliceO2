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

/// \file ThreeBodyFinder.h
/// \brief The decay finder study's three-body decays (DecayFinderStudy.h):
///        the records of the secondary vertexing's three-body candidates,
///        of the MC three-body decays of its channels with where each was
///        lost, and of the distributions its cuts before the fit select on.
///
/// The candidates' file (`-threeBody`) holds every fitted candidate; the MC
/// decays' (`-threeBodyDecays`) one record per MC decay of a three-body
/// channel's mother into that channel's three tracks, its own candidate's
/// values before the fit whether or not they passed; the distributions'
/// (`-threeBodyMass`) per channel the counts in 1 MeV bins of every seed's
/// mass less its bound and every candidate's mass less its mother's, among
/// those the other cuts took -- what a mass window keeps of them.

#ifndef GTRK_STUDY_THREEBODYFINDER_H_
#define GTRK_STUDY_THREEBODYFINDER_H_

#include "GenericTracking/Study/DecayStudyTools.h"

#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

namespace o2::gtrk::study
{

/// A three-body candidate's MC class.
enum class ThreeBodyClass : std::uint8_t {
  kTrue = 1,     ///< an MC three-body decay's particles' tracks in its slots, under its own channel (a clone too)
  kOtherChannel, ///< an MC three-body decay's three tracks otherwise (another channel, other slots)
  kOther         ///< no MC three-body decay's three tracks
};

/// Where an MC three-body decay was lost (`ThreeBodyFinderDecayRecord::stage`), the first of:
enum class ThreeBodyStage : std::uint8_t {
  kFound = 0,      ///< its own candidate's fit converged
  kNotFound,       ///< a leaf has no good track (`missing`)
  kContributor,    ///< a leaf's track entered its primary vertex's fit
  kRefitFailed,    ///< a leaf's refit under its species failed
  kSeedNotFormed,  ///< its seed's two tracks share no group
  kSeedCut,        ///< its channel's seed cuts refused its seed (`cut`)
  kThirdNotFormed, ///< its third track shares no group with its seed's
  kCut,            ///< its own candidate failed a cut before the fit (`cut`)
  kFitFailed       ///< its own candidate's fit did not converge
};

/// One fitted three-body candidate.
struct ThreeBodyFinderCandidateRecord {
  static constexpr std::string_view kName = "threeBodyFinderCandidate";
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t timeframe = 0U;
  std::uint8_t channel = 0U;    ///< its channel (`secondaryVertexChannels`)
  std::uint8_t truthClass = 0U; ///< ThreeBodyClass
  std::uint64_t decay = 0U;     ///< kTrue, kOtherChannel: the MC decay's mother, 0 otherwise
  /// Its tracks' published indices (`DecayFinderLegRecord::track`): the seed's, the third.
  std::uint32_t trackPositive = 0U;
  std::uint32_t trackNegative = 0U;
  std::uint32_t trackThird = 0U;
  /// Before the fit (`startSeed`, `startThreeBody`): the seed's mass and qT,
  /// the three's mass and the third's qT [GeV].
  float seedMass = kNaN;
  float seedQT = kNaN;
  float preMass = kNaN;
  float qT = kNaN;
  /// Before the fit: the cosine between the three's momentum at the start
  /// and the straight flight from a shared group's vertex to the start, the
  /// largest over the shared groups (NaN without a vertex).
  float preCosPointing = kNaN;
  /// Before the fit: the start's flight along the three's momentum from the
  /// shared groups' points, in its sigma, the largest (`startFlight`: the
  /// three-body cut's variable; NaN without a point).
  float preFlight = kNaN;
  FitColumns fit{};
  float radius = kNaN; ///< the vertex's transverse radius [cm]
  /// The groups its tracks share, the vertex its flight points at (-1
  /// none), whether its MC decay's collision is a shared one and the chosen
  /// one (-1 without an MC decay).
  std::uint16_t shared = 0U;
  std::int32_t vertex = -1;
  std::int8_t rightShared = -1;
  std::int8_t chosenRight = -1;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("channel", channel);
    visit("truthClass", truthClass);
    visit("decay", decay);
    visit("trackPositive", trackPositive);
    visit("trackNegative", trackNegative);
    visit("trackThird", trackThird);
    visit("seedMass", seedMass);
    visit("seedQT", seedQT);
    visit("preMass", preMass);
    visit("qT", qT);
    visit("preCosPointing", preCosPointing);
    visit("preFlight", preFlight);
    fit.columns(visit);
    visit("radius", radius);
    visit("shared", shared);
    visit("vertex", vertex);
    visit("rightShared", rightShared);
    visit("chosenRight", chosenRight);
  }
};

/// One MC three-body decay of a three-body channel's mother into its tracks.
struct ThreeBodyFinderDecayRecord {
  static constexpr std::string_view kName = "threeBodyFinderDecay";
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t timeframe = 0U;
  std::uint64_t particle = 0U;
  std::int32_t pdg = 0;
  std::uint8_t channel = 0U;
  float decayR = 0.F; ///< the MC decay point's transverse radius [cm]
  float flight = 0.F; ///< the MC mother's flight from its production [cm]
  float pt = 0.F;     ///< the mother's at production [GeV]
  float eta = 0.F;
  std::array<float, 3> ptLeaves{}; ///< the leaves' at production, in the channel's slots [GeV]
  std::uint8_t stage = 0U;         ///< ThreeBodyStage
  std::uint8_t missing = 0U;       ///< kNotFound: the slots without a good track, bit k slot k
  std::uint8_t cut = 0U;           ///< kSeedCut, kCut: the cut (`SecondaryVertexCut`)
  /// Its own seed's and candidate's values before the fit, whatever the
  /// cuts made of them (NaN where never formed).
  float seedMass = kNaN;
  float seedQT = kNaN;
  float seedGap = kNaN; ///< the seed's z gap across its legs (`gapAcross`) [cm]
  float preMass = kNaN;
  float qT = kNaN;
  FitColumns fit{};
  ResidualColumns residuals{};
  std::uint16_t shared = 0U;
  std::int8_t rightShared = -1;
  std::int8_t chosenRight = -1;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("particle", particle);
    visit("pdg", pdg);
    visit("channel", channel);
    visit("decayR", decayR);
    visit("flight", flight);
    visit("pt", pt);
    visit("eta", eta);
    visit("ptFirst", ptLeaves[0]);
    visit("ptSecond", ptLeaves[1]);
    visit("ptThird", ptLeaves[2]);
    visit("stage", stage);
    visit("missing", missing);
    visit("cut", cut);
    visit("seedMass", seedMass);
    visit("seedQT", seedQT);
    visit("seedGap", seedGap);
    visit("preMass", preMass);
    visit("qT", qT);
    fit.columns(visit);
    residuals.columns(visit);
    visit("shared", shared);
    visit("rightShared", rightShared);
    visit("chosenRight", chosenRight);
  }
};

/// A distribution's bins (see the file's comment): per channel and quantity
/// -- 0 the seed's mass less its bound (the mother's less the third's), 1 the
/// three's mass less the mother's -- the count in bin `bin`, of 1 MeV from
/// kThreeBodyBinLow GeV; the first and the last hold what lies beyond.
inline constexpr double kThreeBodyBinLow = -0.2;
inline constexpr double kThreeBodyBinWidth = 0.001;
inline constexpr std::uint32_t kThreeBodyBins = 700U;
struct ThreeBodyMassBinRecord {
  static constexpr std::string_view kName = "threeBodyMassBin";
  std::uint32_t timeframe = 0U;
  std::uint8_t channel = 0U;
  std::uint8_t quantity = 0U;
  std::uint16_t bin = 0U;
  std::uint64_t count = 0U;

  template <typename Visit>
  void columns(const Visit& visit) const
  {
    visit("timeframe", timeframe);
    visit("channel", channel);
    visit("quantity", quantity);
    visit("bin", bin);
    visit("count", count);
  }
};

/// The bin of \a value (`ThreeBodyMassBinRecord`).
[[nodiscard]] inline std::uint32_t threeBodyBinOf(double value)
{
  const double at = (value - kThreeBodyBinLow) / kThreeBodyBinWidth;
  if (!(at > 0.)) {
    return 0U;
  }
  return at >= static_cast<double>(kThreeBodyBins - 1U) ? kThreeBodyBins - 1U : static_cast<std::uint32_t>(at);
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_THREEBODYFINDER_H_

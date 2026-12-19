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

/// \file SecondaryVertexSettings.h
/// \brief The secondary vertexing's settings: the cuts of its channels
///        (SecondaryVertexing.h's `secondaryVertexChannels`, which reads them)
///        and of the composites the cascades take. The workflow's `SVertexParam<Det>`
///        (SVertexParam.h) carries them as `GTRKSVertex<DET>` keys; the
///        defaults here are its defaults.
///
/// The cuts before a fit are taken from the legs' momenta at the candidate's
/// start (the legs' helices' closest approach), before any fit: what they
/// refuse is never fitted. Each is set above what a true decay of its kind
/// gives, so that it refuses the combinatorics; a large value takes every
/// candidate.

#ifndef GTRK_VERTEXING_SECONDARYVERTEXSETTINGS_H_
#define GTRK_VERTEXING_SECONDARYVERTEXSETTINGS_H_

#include "GenericTracking/Tracking/Definitions.h"

namespace o2::gtrk
{

struct SecondaryVertexSettings {
  // The pairs (K0S, Lambda, anti-Lambda, the photon's conversion, the
  // hypernuclei's two-body decays), before the fit.

  /// How far a pair's mass at the start may lie from the K0S's [GeV]: the
  /// legs' momenta there are those of their own fits, not of the decay's, so
  /// the mass spreads well beyond the fitted one's resolution.
  Scalar preMassWindowK0SGeV = 0.086F;
  /// The same about the Lambda's mass [GeV]: narrower, the decay being close
  /// to its threshold.
  Scalar preMassWindowLambdaGeV = 0.037F;
  /// The same about the hypernuclei's two-body decays' masses, H3L -> He3 pi
  /// and H4L -> He4 pi [GeV]: the Lambda's scaled by their decay momentum
  /// in their rest frame, as the pair's mass at the start spreads with it.
  Scalar preMassWindowHyperTritonGeV = 0.042F;
  Scalar preMassWindowHyperHydrogen4GeV = 0.049F;
  /// The same above a converted photon's zero mass [GeV]: its electrons leave
  /// nearly parallel, so the pair's mass at the start is the legs' direction
  /// resolution there.
  Scalar preMassWindowPhotonGeV = 0.049F;
  /// How far the pair's Armenteros qT at the start may exceed the decay's
  /// momentum in its rest frame (from the hypothesis's masses) [GeV]: a true
  /// decay's qT is at most that, within the legs' resolution.
  Scalar preQTMarginGeV = 0.022F;
  /// How far apart in z the legs' helices may pass at the start, across the
  /// legs (|gap z| sin(theta), theta the legs' mean) [cm]: two legs of one
  /// decay meet within their z resolution.
  Scalar preMaxGapZCM = 5.9F;

  // The cascades (Xi, Omega and their conjugates), before the fit.

  /// How far a cascade's mass at its start, the composite at its channel's mass,
  /// may lie from the hypothesis's [GeV].
  Scalar preCascadeMassWindowGeV = 0.020F;
  /// How far the bachelor's Armenteros qT at the start may exceed the decay's
  /// momentum in its rest frame [GeV].
  Scalar preCascadeQTMarginGeV = 0.020F;

  // The three-body decays (three tracks at one vertex), before the fit. A
  // three-body decay's first two tracks, of opposite charge, are its seed;
  // its kinematic bounds are the decay's (`secondaryVertexCuts`), these the
  // margins above them.

  /// How far a seed's mass at the start may exceed the most a three-body
  /// decay leaves its two tracks, its mother's mass less the third's [GeV]:
  /// the seed's mass resolution at the start.
  Scalar preSeedMassMarginGeV = 0.037F;
  /// How far a three-body candidate's mass at the start may exceed its
  /// mother's [GeV] (below, the three's masses bound it).
  Scalar preThreeBodyMassWindowGeV = 0.05F;
  /// How far a pair or three-body candidate's start may lie behind the shared
  /// groups' points along its momentum, in the start's sigma along it
  /// (`startFlight`) [sigma]: a decay's lies ahead of its own vertex.
  Scalar preBehindNSigma = 3.F;

  // The composites a cascade takes (a fitted pair of the channel the cascade
  // lists).

  /// How far a composite's fitted mass may lie from its channel's, in its own
  /// sigma [sigma]: the window bounds the combinations with further tracks. A
  /// decay's sigma is right in its core but has tails from large-angle
  /// scattering, so a window refuses more than its Gaussian share.
  Scalar compositeNSigma = 3.F;

  // A cascade's own rows: its charged mother's on the layers it crossed
  // before it decayed (MotherSearch.h), with which its fit is redone.

  /// The gate on each row, its update's chi2 below chiSquareQuantile(2, this)
  /// [sigma].
  Scalar motherNSigma = 3.F;
};

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_SECONDARYVERTEXSETTINGS_H_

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

/// \file PrimaryVertexSettings.h
/// \brief The primary vertexing's settings: the choices of the analysis that
///        neither the conditions (the beam line, a TOF hit's resolution), the
///        geometry nor a definition fix. The workflow's `PVertexParam<Det>`
///        (PVertexParam.h) carries them as `GTRKPVertex<DET>` keys; the
///        defaults here are its defaults.
///
/// A number of sigmas is in the error of what it bounds; a chi2 cut is the
/// quantile, at the degrees of freedom of its test, of the two-sided Gaussian
/// probability of a number of sigmas (`chiSquareQuantile`).

#ifndef GTRK_VERTEXING_PRIMARYVERTEXSETTINGS_H_
#define GTRK_VERTEXING_PRIMARYVERTEXSETTINGS_H_

#include "GenericTracking/Tracking/Definitions.h"

#include <cstdint>
#include <vector>

namespace o2::gtrk
{

struct PrimaryVertexSettings {
  // Which tracks take part.

  /// The vertex-detector layers a track's rows must cover at least: a track
  /// starting further out has millimetre z resolution and is mostly a
  /// material secondary. Fewer admits such tracks; more keeps only the most
  /// precise.
  std::uint32_t minVertexDetectorLayers = 2;
  /// How far a track's perigee may pass the beam line, in its own transverse
  /// error and the beam line's widths [sigma]: beyond, it is no primary and
  /// takes no part. Lower drops secondaries before the finding, and the
  /// primaries in the tails with them.
  Scalar maxD0NSigma = 5.F;
  /// How long before its nominal bunch crossing a collision may happen, in
  /// the collision times' spread about it (the luminous length over c)
  /// [sigma]: each track's time box reaches this much past its end, so that
  /// an early collision's hits recorded in the frame ending at its crossing
  /// still meet it. Larger keeps more early collisions' tracks and makes
  /// every box wider.
  Scalar earlyCollisionNSigma = 4.F;

  // The spatial finding.

  /// Tukey's cutoff of a candidate's robust fit, per residual component
  /// [sigma]: a track beyond it weighs nothing and joins no vertex; within,
  /// its weight falls as (1 - chi2 / cutoff)^2, the cutoff being this squared
  /// times the residual's two components. Larger takes more of a collision's
  /// tails and more of its neighbours' tracks. O2's PVertexer's 4.685 is the
  /// biweight's 95 % efficiency for Gaussian residuals.
  Scalar tukeyNSigma = 4.685F;
  /// The width of the seeding's z bins [cm] (two grids, offset by half a
  /// bin): a peak needs at least the weight of one track resolving a bin
  /// beyond what its time neighbours share, and only such tracks vote for a
  /// candidate's bunch crossing. Narrower separates collisions closer in z
  /// but leaves a collision's coarser tracks out of its peak.
  Scalar seedBinCM = 0.05F;
  /// The least z error a track's seeding weight takes [cm], added in
  /// quadrature to its own: a few tracks of micrometre resolution do not
  /// outweigh a peak's others, nor make a peak of their own. Smaller lets
  /// them; larger weighs every track alike.
  Scalar seedSigmaFloorCM = 0.003F;
  /// The half-length in z of the tracks a seed's fits take, and of the
  /// candidates a track can join [cm]: it bounds the work per seed and per
  /// track. Longer lets tracks of millimetre z resolution reach collisions
  /// farther from their perigee; a later round's candidate within it of an
  /// earlier one whose bunch crossing its box holds is that one's debris.
  Scalar fitWindowCM = 0.2F;
  /// The passes of a candidate's robust fit, each its Tukey cutoff in units
  /// of the final one (`tukeyNSigma`): the wide first ones carry the fit from
  /// its seed's bin to the collision, those at 1 settle its weights. A fit
  /// that starts from its own tracks skips the wide ones. Non-increasing, at
  /// least 1, the last 1.
  std::vector<Scalar> fitCutoffScales{16.F, 4.F, 1.F, 1.F, 1.F, 1.F};
  /// A weaker candidate is a kept one's duplicate, at a bunch crossing both
  /// hold, when their z differ by at most this in their combined error
  /// [sigma]. Larger merges collisions closer in z; smaller keeps fragments.
  Scalar duplicateNSigma = 3.F;
  /// ... or when the kept one also accepts at least this fraction of the
  /// weaker one's contributors: two fits to largely the same tracks differ by
  /// more than their errors. Lower merges more.
  Scalar duplicateSharedFraction = 0.75F;

  // The fine time, with the TOF.

  /// A time this far from what it is compared with, in its error [sigma],
  /// is an outlier: a mass hypothesis whose timed measurements disagree
  /// beyond it (the chi2 quantile at their degrees of freedom) has no time;
  /// in the vertex time's likelihood every track keeps the density a time
  /// this far out has, so that one wrongly matched TOF hit does not exclude
  /// an otherwise compatible vertex.
  Scalar timeOutlierNSigma = 3.F;
  /// A track's time supports a time peak within this many of its errors
  /// (at least a TOF hit's resolution) [sigma]: a track supporting both
  /// candidate peaks of a split anchors neither.
  Scalar timeCompatibleNSigma = 2.5F;
  /// The least distance of two time peaks of one candidate that may split
  /// it, and of two equally likely vertex times that leave it without a t0,
  /// in TOF hit resolutions: closer, they are one collision's.
  Scalar timePeakSeparationNSigma = 5.F;
  /// A track's time anchors a split only if its error is at most this many
  /// TOF hit resolutions: a time its hits set, not one spread by a poorly
  /// known momentum or path.
  Scalar timeAnchorMaxSigma = 4.F;
  /// The anchors each side of a split must hold at least: tracks precisely
  /// timed to its peak and compatible with no other. Fewer splits smaller
  /// collisions off a crossing and splits on fluctuations more often.
  std::uint32_t minTimeAnchors = 3;
  /// ... and at least one in this many of the timed tracks compatible with
  /// either peak: a large collision's tails anchor no split.
  std::uint32_t timeAnchorShare = 5;
  /// A split needs the time density between its two peaks to fall to at
  /// most this fraction of the lower peak.
  Scalar timeValleyFraction = 0.75F;
  /// Two vertex times whose likelihoods differ by less than this factor are
  /// equally likely: when they are separated (`timePeakSeparationNSigma`),
  /// the vertex has no t0.
  Scalar timeModeLikelihoodRatio = 3.F;

  // The final fit.

  /// A contributor whose chi2 against the vertex of the others (its
  /// increment, 2 degrees of freedom) exceeds the quantile of this many
  /// sigma is released, and the vertex fitted again without it [sigma]. A
  /// vertex left with fewer than two tracks is dropped. Lower releases more
  /// of a collision's genuine tracks (the two-sided Gaussian probability of
  /// this many sigma each); higher keeps the tails the finder's Tukey weights
  /// took, at full weight.
  Scalar contributorNSigma = 4.F;

  // The association of the tracks to the vertices.

  /// How much earlier than its inner TOF row's box a track's collision may
  /// be [ps]: that box is the bunch crossing ending at the hit, but a decay
  /// daughter's hit also waits for its parent's flight before the decay, a
  /// slow or looping particle's for its own. A track is associated with the
  /// vertices whose bunch crossing its box holds once this much wider below.
  /// Larger keeps more of those tracks' collisions and gives every track
  /// with that row more candidates; two bunch crossings, about two pion
  /// lifetimes. Moves no vertex.
  std::uint32_t associationLateHitPS = 50000;
};

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_PRIMARYVERTEXSETTINGS_H_

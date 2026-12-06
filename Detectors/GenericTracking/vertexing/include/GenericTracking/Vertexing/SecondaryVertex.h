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

/// \file SecondaryVertex.h
/// \brief The secondary vertexer's products (DataSpecs.h's kSecondaryPairs,
///        kSecondaryCascades and, as an option, their full records): flat,
///        their bytes the messages.
///
/// A pair or a cascade is kept where its fit converged (SecondaryVertexing.h).
/// The index records are what the reconstruction keeps, as O2's SVertexer
/// does: the tracks (indices of the tracker's published tracks), the channel
/// (an index of `secondaryVertexChannels`), the primary vertex pointed at (an
/// index of the primary vertexer's vertices, -1 for none). A cascade's
/// composite is a kept pair (an index of the pair records): every composite a
/// kept cascade takes is a kept pair. A tracked cascade -- its charged
/// mother's own rows found and its fit redone with them (SecondaryVertexing.h)
/// -- names those rows, a range of the rows' message (rows of the
/// timeframe's measurements, the outermost first); its fit is the one with
/// them, whatever its full record holds.
///
/// The full records, one per index record, carry the fit: its vertex (a
/// cascade's two) [cm, the tracking's global frame], chi2 and ndf, each
/// daughter's momentum at its vertex as the fit's parameters (phi, theta,
/// q/p [1/GeV]), the mass and its sigma [GeV], the flight from the primary
/// vertex and its sigma [cm] and the cosine of pointing (NaN without a
/// primary vertex), the groups the tracks share (the alternatives to the
/// vertex pointed at: ranks in the primary vertices' order by nominal bunch
/// crossing, then index) and the fit's covariance, packed (`covIndex`), in
/// float: the vertices, then the daughters' phi, theta, q/p. A cascade's
/// also the layers its own rows were searched on, its pointing chi2 at its
/// primary vertex (2 degrees of freedom, along its helix, a tracked one's
/// from its innermost row: SecondaryVertexFit.h; NaN without a vertex), and
/// beside it, per row of its range, the row's gate chi2.
///
/// With MC the records' tracks' labels go beside them
/// (SecondaryVertexProducts.h, `secondaryVertexLabels`): a track's label is
/// the particle every one of its rows carries, else, flagged fake, the one
/// most of them carry; unset on noise alone; a cascade's own rows by the same
/// rule. Whether a record is a true
/// decay takes the MC decay trees, which the reconstruction does not read:
/// a pair is true when both its labels are good (set, not fake) and name,
/// positive and negative, the two daughters of one decay of its channel's
/// mother into its channel's species; a cascade is true when its composite's
/// pair is true, that composite's mother decays as the cascade's channel and
/// its own track's label is good and names that decay's other daughter; a
/// three-body decay is true when its three labels are good and name, slot by
/// slot (its channel's species and charge signs, in its tracks' order), the
/// three daughters of one decay of its channel's mother. Every other record
/// is background. The bench's decay finder study counts
/// the true ones so.

#ifndef GTRK_VERTEXING_SECONDARYVERTEX_H_
#define GTRK_VERTEXING_SECONDARYVERTEX_H_

#include "GenericTracking/Tracking/Definitions.h"

#include <array>
#include <cstdint>
#include <limits>

namespace o2::gtrk
{

/// A pair kept (see the file's comment).
struct SecondaryPair {
  std::uint32_t positive = 0U;
  std::uint32_t negative = 0U;
  std::int32_t vertex = -1;
  std::uint32_t channel = 0U;
};

/// A cascade kept (see the file's comment): its composite, an index of the
/// pair records, its own track, and its charged mother's own rows, a range
/// of the rows' message (none untracked).
struct SecondaryCascade {
  std::uint32_t composite = 0U;
  std::uint32_t track = 0U;
  std::int32_t vertex = -1;
  std::uint32_t channel = 0U;
  std::uint32_t firstRow = 0U;
  std::uint32_t rows = 0U;
};

/// A three-body decay kept (see the file's comment): its three tracks, the
/// positive and the negative of its seed, then its third.
struct SecondaryThreeBody {
  std::array<std::uint32_t, 3> tracks{};
  std::int32_t vertex = -1;
  std::uint32_t channel = 0U;
};

/// What the full records share: the fit's quality and observables, the
/// groups shared.
struct SecondaryFitColumns {
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  std::uint32_t firstShared = 0U; ///< the first group the tracks share
  std::uint32_t shared = 0U;      ///< how many
  float chi2 = kNaN;
  std::int32_t ndf = 0;
  float mass = kNaN;
  float sMass = kNaN;
  float length = kNaN;
  float sLength = kNaN;
  float cosPointing = kNaN;

  template <typename Visit>
  void visit(const Visit& visit) const
  {
    visit(firstShared);
    visit(shared);
    visit(chi2);
    visit(ndf);
    visit(mass);
    visit(sMass);
    visit(length);
    visit(sLength);
    visit(cosPointing);
  }
};

/// A kept pair's full record: its fit (see the file's comment), the vertex
/// and the two daughters, 9 parameters.
struct SecondaryPairRecord {
  SecondaryPair pair;
  SecondaryFitColumns fit;
  std::array<float, 3> position{};
  std::array<std::array<float, 3>, 2> momenta{}; ///< positive, negative: phi, theta, q/p
  std::array<float, 45> covariance{};

  template <typename Visit>
  void visit(const Visit& visit) const
  {
    visit(pair.positive);
    visit(pair.negative);
    visit(pair.vertex);
    visit(pair.channel);
    fit.visit(visit);
    for (const auto x : position) {
      visit(x);
    }
    for (const auto& momentum : momenta) {
      for (const auto x : momentum) {
        visit(x);
      }
    }
    for (const auto x : covariance) {
      visit(x);
    }
  }
};

/// A kept cascade's full record: its fit (see the file's comment), the
/// cascade's and the composite's vertices and the three daughters, 15
/// parameters; the composite's mass in this fit (its channel's mass within
/// the fit's rounding where the channel holds it) and in its own pair fit.
struct SecondaryCascadeRecord {
  SecondaryCascade cascade;
  SecondaryFitColumns fit;
  float compositeMass = SecondaryFitColumns::kNaN;
  float compositePairMass = SecondaryFitColumns::kNaN;
  std::uint32_t layers = 0U; ///< the layers its own rows were searched on
  float pointChi2 = SecondaryFitColumns::kNaN;
  std::array<float, 3> position{};
  std::array<float, 3> compositePosition{};
  std::array<std::array<float, 3>, 3> momenta{}; ///< the composite's positive, negative, the cascade's own track: phi, theta, q/p
  std::array<float, 120> covariance{};

  template <typename Visit>
  void visit(const Visit& visit) const
  {
    visit(cascade.composite);
    visit(cascade.track);
    visit(cascade.vertex);
    visit(cascade.channel);
    visit(cascade.firstRow);
    visit(cascade.rows);
    fit.visit(visit);
    visit(compositeMass);
    visit(compositePairMass);
    visit(layers);
    visit(pointChi2);
    for (const auto x : position) {
      visit(x);
    }
    for (const auto x : compositePosition) {
      visit(x);
    }
    for (const auto& momentum : momenta) {
      for (const auto x : momentum) {
        visit(x);
      }
    }
    for (const auto x : covariance) {
      visit(x);
    }
  }
};

/// A kept three-body decay's full record: its fit (see the file's comment),
/// the vertex and the three daughters, 12 parameters.
struct SecondaryThreeBodyRecord {
  SecondaryThreeBody threeBody;
  SecondaryFitColumns fit;
  std::array<float, 3> position{};
  std::array<std::array<float, 3>, 3> momenta{}; ///< its tracks': phi, theta, q/p
  std::array<float, 78> covariance{};

  template <typename Visit>
  void visit(const Visit& visit) const
  {
    for (const auto t : threeBody.tracks) {
      visit(t);
    }
    visit(threeBody.vertex);
    visit(threeBody.channel);
    fit.visit(visit);
    for (const auto x : position) {
      visit(x);
    }
    for (const auto& momentum : momenta) {
      for (const auto x : momentum) {
        visit(x);
      }
    }
    for (const auto x : covariance) {
      visit(x);
    }
  }
};

} // namespace o2::gtrk

#endif // GTRK_VERTEXING_SECONDARYVERTEX_H_

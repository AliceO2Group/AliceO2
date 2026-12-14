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

/// \file DecayParam.h
/// \brief The decay finder's selections: GTRKDecay.

#ifndef GTRK_STUDY_DECAYPARAM_H_
#define GTRK_STUDY_DECAYPARAM_H_

#include "CommonUtils/ConfigurableParam.h"
#include "CommonUtils/ConfigurableParamHelper.h"

#include <cstdint>

namespace o2::gtrk::study
{

/// The decay finder study's own settings (`decayfinder`,
/// DecayFinderStudy.h); its cuts are the secondary vertexing's
/// (`GTRKSVertex<DET>`, SecondaryVertexSettings.h).
///
/// The tracks' association with primary vertices: `vertexerAssociation`
/// false, perfect -- each track's collision is its particle's, the point a
/// fit of the collision's primaries made at the MC vertex; true, the primary
/// vertexer's (PrimaryVertexing.h: its vertices, each track with every vertex
/// its time box holds) -- without charm. A vertex's contributors are
/// combined in neither, as the reconstruction combines them in none; with
/// `combineContributors` (a measurement of what that costs and gains) each
/// is in its own vertex's group (the perfect association: its collision's).
///
/// The cascades measured (CascadeFinder.h): every candidate whose Lambda is
/// an MC Lambda's own pair, of the others one in `cascadeBackgroundPrescale`
/// (by its tracks, deterministically), its record weighed by it; 1 takes
/// all; a cascade's own rows are the secondary vertexing's
/// (`GTRKSVertex<DET>.motherNSigma`). A charm three-prong (D+, Ds+, Lambda_c+: CharmFinder.h)
/// is fitted only where its tracks' mass from their first measurements'
/// momenta under its species lies within `charmPreMassWindow` [GeV] of the
/// hypothesis's mass.
// O2ParamDef deletes the copy constructor and supplies the rest of the boilerplate.
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
struct DecayParam : public o2::conf::ConfigurableParamHelper<DecayParam> {
  double charmPreMassWindow = 0.3;
  bool vertexerAssociation = false;
  bool combineContributors = false;
  std::uint32_t cascadeBackgroundPrescale = 1;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor,misc-explicit-constructor): O2ParamDef's constructor
  O2ParamDef(DecayParam, "GTRKDecay")
};

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_DECAYPARAM_H_

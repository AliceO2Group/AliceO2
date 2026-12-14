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

/// \file TruthRows.h
/// \brief Truth rows (TrackComparison.h) for the study's tests.

#ifndef GTRK_STUDY_TEST_TRUTHROWS_H_
#define GTRK_STUDY_TEST_TRUTHROWS_H_

#include "GenericTracking/Study/TrackComparison.h"

#include <cstdint>
#include <initializer_list>

namespace o2::gtrk::study::test
{

/// A measurement on \a layer that carries \a particles.
inline TruthRow row(LayerID layer, std::initializer_list<std::uint64_t> particles)
{
  TruthRow result;
  result.layer = layer;
  for (const auto particle : particles) {
    result.particles[result.count++] = particle;
  }
  return result;
}

} // namespace o2::gtrk::study::test

#endif // GTRK_STUDY_TEST_TRUTHROWS_H_

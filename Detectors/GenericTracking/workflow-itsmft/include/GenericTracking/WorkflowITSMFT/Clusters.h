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

/// \file Clusters.h
/// \brief The ITS's and MFT's compact clusters, `o2::itsmft::CompClusterExt`,
///        as our clusters: the first of the two steps of Alice/Clusters.h;
///        the second, `toClusters`, with our sensor's origin at
///        `kActiveCentreX` (Placement.h).

#ifndef GTRK_WORKFLOWITSMFT_CLUSTERS_H_
#define GTRK_WORKFLOWITSMFT_CLUSTERS_H_

#include "GenericTracking/Alice/Clusters.h"

#include <cstdint>
#include <span>
#include <vector>

namespace o2::itsmft
{
class CompClusterExt;
class TopologyDictionary;
} // namespace o2::itsmft

namespace o2::gtrk::alice
{

/// Every compact cluster's local position and errors, in order, reading the
/// patterns of the group and invalid ones as it goes. Throws
/// std::runtime_error for a pattern ID beyond \a dictionary; patterns that
/// run out before a cluster's fail gsl::span's bounds check.
[[nodiscard]] std::vector<LocalCluster> localClusters(std::span<const o2::itsmft::CompClusterExt> clusters, std::span<const std::uint8_t> patterns, const o2::itsmft::TopologyDictionary& dictionary);

} // namespace o2::gtrk::alice

#endif // GTRK_WORKFLOWITSMFT_CLUSTERS_H_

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

/// \file ToyBarrel8Tracker.cxx
/// \brief The host tracker of ToyBarrel8, instantiated here once for the tests
///        that run it (ToyBarrel8Fixture.h declares it `extern template`).

#include "GenericTracking/Tracking/Tracker.h"

#include "ToyBarrel8.h"

namespace o2::gtrk
{

template class Tracker<detectors::ToyBarrel8>;

} // namespace o2::gtrk

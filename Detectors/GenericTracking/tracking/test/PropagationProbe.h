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

/// \file PropagationProbe.h
/// \brief One propagation step of the precision sweep, as the host and the
///        device tests take it.

#ifndef GTRK_TEST_PROPAGATIONPROBE_H_
#define GTRK_TEST_PROPAGATIONPROBE_H_

#include "GenericTracking/Tracking/BoundTrackState.h"
#include "GenericTracking/Tracking/Propagator.h"
#include "GenericTracking/Tracking/TrackingSurface.h"

namespace o2::gtrk
{

struct PropagationProbe {
  Propagator prop;
  BoundTrackState before;
  TrackingSurface from;
  TrackingSurface to;
  PropagationDirection direction = PropagationDirection::kForward;
};

} // namespace o2::gtrk

#endif // GTRK_TEST_PROPAGATIONPROBE_H_

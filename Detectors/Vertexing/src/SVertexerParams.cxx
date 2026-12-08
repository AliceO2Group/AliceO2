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

/// \file PVertexerParams.cxx
/// \brief Configurable params for secondary vertexer
/// \author ruben.shahoyan@cern.ch

#include "DetectorsVertexing/SVertexerParams.h"
#include "Framework/Logger.h"

O2ParamImpl(o2::vertexing::SVertexerParams);

void o2::vertexing::SVertexerParams::checkCollinearType() const
{
  // values of DCAFitterN::CollinearMode allowed for the photon TPC-only tracks fit
  if (mTPCTrackPhotonTune && (mCollinearType < 1 || mCollinearType > 4)) {
    LOGP(fatal, "svertexer.mCollinearType={} is invalid, allowed: 1 (Seed), 2 (Penalty), 3 (Constrained), 4 (ConstrainedOpt)", mCollinearType);
  }
}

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

/// \file VDriftCorrFact.h
/// \brief calibration data from laser track calibration
///
/// This class holds the calibration output data ITS/TPC tgl difference calibration
///
/// \author ruben.shahoyan@cern.ch

#ifndef AliceO2_TPC_VDRIFT_CORRFACT_H
#define AliceO2_TPC_VDRIFT_CORRFACT_H

#include <vector>
#include "GPUCommonRtypes.h"
#include "CommonConstants/LHCConstants.h"

namespace o2::tpc
{

/// Corrections at a given time, with respect to the references of the VDriftCorrFact which holds the node
struct VDriftNode {
  long time{};              ///< time stamp in ms
  float corrFact{1.0};      ///< drift velocity correction factor (multiplicative)
  float timeOffsetCorr{0.}; ///< additive time offset correction (\mus)

  bool operator==(const VDriftNode&) const = default;

  ClassDefNV(VDriftNode, 1);
};

/// Drift velocity and time offset: one value, or a function of time if there are nodes (e.g. one object for a whole run).
/// With nodes:
///  - getAtTime gives the values at a given time: linear between the nodes, constant before the first and after the last one;
///  - the references are common to all nodes, i.e. constant over the validity of the object;
///  - the nodes are final values, they are not scaled with T/P;
///  - corrFact and timeOffsetCorr are only used by code which does not evaluate the nodes, they should describe the average.
struct VDriftCorrFact {
  long firstTime{};         ///< first time stamp of processed TFs
  long lastTime{};          ///< last time stamp of processed TFs
  long creationTime{};      ///< time of creation
  float corrFact{1.0};      ///< drift velocity correction factor (multiplicative)
  float corrFactErr{0.0};   ///< stat error of correction factor
  float refVDrift{0.};      ///< reference vdrift for which factor was extracted
  float refTimeOffset{0.};  ///< additive time offset reference (\mus)
  float timeOffsetCorr{0.}; ///< additive time offset correction (\mus)
  float refTP{0.};          ///< reference temperature / pressure for which refVDrift was extracted

  std::vector<VDriftNode> nodes{}; ///< optional: corrections as a function of time, sorted in time

  float getVDrift() const { return refVDrift * corrFact; }
  float getVDriftError() const { return refVDrift * corrFactErr; }

  float getTimeOffset() const { return refTimeOffset + timeOffsetCorr; }

  /// add a node, in any order. The references must be set before. Two nodes at the same time define a step: at this time the one added last is used.
  /// Throws if there is no reference or if a value is not valid
  /// \param timeMS time stamp in ms
  /// \param vDrift drift velocity
  /// \param timeOffset time offset (\mus)
  void addNode(long timeMS, float vDrift, float timeOffset);

  /// \return object without nodes with the corrections at the given time (in ms), not to be scaled with T/P (refTP = 0); a copy of this object if there are no nodes
  VDriftCorrFact getAtTime(long timeMS) const;

  // renormalize VDrift reference and correction either to provided new reference (if >0) or to correction 1 wrt current reference
  void normalize(float newVRef = 0.f)
  {
    float normVDrift = newVRef;
    if (newVRef == 0.f) {
      normVDrift = refVDrift * corrFact;
      newVRef = normVDrift;
    }
    float fact = refVDrift / normVDrift;
    refVDrift = newVRef;
    corrFactErr *= fact;
    corrFact *= fact;
    for (auto& node : nodes) {
      node.corrFact *= fact;
    }
  }

  // similarly, the time offset reference is set to provided newRefTimeOffset (if > -998) or modified to have timeOffsetCorr to
  // be 0 otherwise

  void normalizeOffset(float newRefTimeOffset = -999.)
  {
    const float prevRefTimeOffset = refTimeOffset;
    if (newRefTimeOffset > -999.) {
      timeOffsetCorr = getTimeOffset() - newRefTimeOffset;
      refTimeOffset = newRefTimeOffset;
    } else {
      refTimeOffset = getTimeOffset();
      timeOffsetCorr = 0.;
    }
    for (auto& node : nodes) {
      node.timeOffsetCorr += prevRefTimeOffset - refTimeOffset;
    }
  }

  // scale the drift velocity with the relative change of T/P wrt the reference T/P
  // The scaling is folded into the correction factor, keeping refVDrift constant. Nothing is done if there are nodes
  void normalizeTP(float tp)
  {
    if ((tp > 0) && (refTP > 0) && nodes.empty()) {
      const float scale = tp / refTP;
      corrFact *= scale;
      corrFactErr *= scale;
      refTP = tp;
    }
  }

  ClassDefNV(VDriftCorrFact, 4);
};

} // namespace o2::tpc
#endif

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

/// \file ParameterDetector.h
/// \brief Definition of the parameter class for the detector
/// \author Andi Mathis, TU München, andreas.mathis@ph.tum.de

#ifndef ALICEO2_TPC_ParameterDetector_H_
#define ALICEO2_TPC_ParameterDetector_H_

#include <array>
#include "DataFormatsTPC/Defs.h"
#include "GPUCommonConfigurableParam.h"

namespace o2
{
namespace tpc
{

struct ParameterDetector : public o2::conf::ConfigurableParamHelper<ParameterDetector> {

  float TPClength = 250.f;       ///< Length of the TPC [cm]
  float TPCRecoWindowSim = 1.5f; ///< length of the reconstruction window in units of drift time of the TPC in simulation (Neutron capture process can extend up to 30-40 TPC drift time)
  float PadCapacitance = 0.1f;   ///< Capacitance of a single pad [pF]
  TimeBin TmaxTriggered = 550;   ///< Maximum time bin in case of triggered readout mode
  float DriftTimeOffset = 7.3;   ///< drift time offset in time bins (we observe ~2.4\mus before October 2023 and ~1.45 \mus after)
  bool ExcludeFCGap = true;      ///< exclude electrons created in the gap between the IFC vessel and OFC vessel and FC strips
  bool UseGeant4Edep = false;    ///< use Geant4 energy deposit directly for ionisation (for Kr-83m calibration runs)
  float SpecialCutsGeV = 1e-6f;  ///< CUTELE/CUTGAM/DCUTE/BCUTE applied to TPC drift-gas media by SetSpecialPhysicsCuts() when UseGeant4Edep is set (Kr-83m calibration isolation test); default 1e-6 GeV (1 keV) matches the prior hardcoded value
  float TransferLogSlope = 0.f;  ///< dE/dx transfer correction in simulation: the primary-collision rate is divided by R(x) = 1 + TransferLogSlope * ln(x), x = z^2 * BB(bg) / BB_min clamped to [1, TransferXMax] (ionisation in units of minimum ionisation; BB = BetheBlochParam, which must describe the truncated-mean dE/dx measured in data). Use the correction slope fitted against the reconstructed ionisation. 0 (default): off
  float TransferXMax = 6.f;      ///< upper limit of x in the dE/dx transfer correction (fit range: R is constant above it, no extrapolation); must be >= 1

  O2ParamDef(ParameterDetector, "TPCDetParam");
};
} // namespace tpc
} // namespace o2

#endif // ALICEO2_TPC_ParameterDetector_H_

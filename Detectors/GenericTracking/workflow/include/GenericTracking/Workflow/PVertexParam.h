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

/// \file PVertexParam.h
/// \brief The primary vertexing's settings as a ConfigurableParam.
///
/// `--configKeyValues "GTRKPVertex<DET>.<field>=<value>"` reaches the
/// `PrimaryVertexSettings` fields (PrimaryVertexSettings.h, their meanings
/// and defaults) of the layouts that have a primary vertexer:
/// `GTRKPVertexTRK` and `GTRKPVertexTRKTOF`, each read through
/// `pvertexParam<Det>()` by the vertexer device and the bench's study.

#ifndef GTRK_WORKFLOW_PVERTEXPARAM_H_
#define GTRK_WORKFLOW_PVERTEXPARAM_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Vertexing/PrimaryVertexSettings.h"

#include "CommonUtils/ConfigurableParam.h"
#include "CommonUtils/ConfigurableParamHelper.h"
#include "DetectorsCommonDataFormats/DetID.h"

// ENABLE_UPGRADES comes with DetID.h (UpgradesStatus.h).
#ifdef ENABLE_UPGRADES
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Detectors/TRKFT3TOF.h"
#endif

namespace o2::gtrk
{

/// Layout \a Det's parameter name, the prefix of its keys; none for a layout
/// without a primary vertexer.
template <DetectorLayout Det>
inline constexpr const char* kPVertexParamName = nullptr;
#ifdef ENABLE_UPGRADES
template <>
inline constexpr const char* kPVertexParamName<detectors::TRKFT3> = "GTRKPVertexTRK";
template <>
inline constexpr const char* kPVertexParamName<detectors::TRKFT3TOF> = "GTRKPVertexTRKTOF";
#endif

/// Layout \a Det's primary vertexing settings, `kPVertexParamName<Det>`.
// O2ParamDef deletes the copy constructor and supplies the rest of the
// boilerplate, so the rule about declaring all five has nothing to act on here.
// Det is a plain type parameter, its name's constraint: ROOT's dictionary
// forward-declares the class without the concept, and a constrained
// definition would then not match that declaration.
template <typename Det>
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
struct PVertexParam : public o2::conf::ConfigurableParamPromoter<PVertexParam<Det>, PrimaryVertexSettings> {
  static_assert(kPVertexParamName<Det> != nullptr, "a layout's primary vertexing settings need a parameter name");
  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor,misc-explicit-constructor): O2ParamDef's constructor
  O2ParamDef(PVertexParam, kPVertexParamName<Det>)
};

template <typename Det>
PVertexParam<Det> PVertexParam<Det>::sInstance;

template <DetectorLayout Det>
[[nodiscard]] const PrimaryVertexSettings& pvertexParam()
{
  return PVertexParam<Det>::Instance();
}

} // namespace o2::gtrk

#endif // GTRK_WORKFLOW_PVERTEXPARAM_H_

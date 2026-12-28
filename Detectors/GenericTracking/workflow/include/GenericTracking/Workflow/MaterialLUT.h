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

/// \file MaterialLUT.h
/// \brief The tracking's material LUT, a CCDB condition per detector.
///
/// | detector | CCDB path |
/// |---|---|
/// | ITS | `ITS/Param/MatLUT` (`o2-gtrk-build-matlut -d ITS`) |
/// | MFT | `MFT/Param/MatLUT` (`o2-gtrk-build-matlut -d MFT`) |
/// | TRKFT3 | `TRK/Param/MatLUT` (`o2-gtrk-build-matlut -d TRKFT3`, one LUT for TRK and FT3) |
/// | TRKFT3TOF | `TRK/Param/MatLUTTOF` (`o2-gtrk-build-matlut -d TRKFT3TOF`, to the TOF, its layers bands of their own) |
///
/// The builder takes a LUT's extent from the layers it serves and makes each
/// barrel layer's material band a run of shells of its own; the tracking
/// refuses a LUT without such runs or one that does not reach a layer's
/// sensors (`detail::lutBands`). O2's global LUT, `GLO/Param/MatLUT`, has no
/// such runs and stays the rest of the reconstruction's.
///
/// The ITS's track adaptor reads one part of the ITS's only, in front of the
/// sensors a track can start on: a LUT of its own, `ITS/Param/MatLUTInner`,
/// the material bands of their layers, which the builder cuts from the ITS's
/// and writes beside it. The two go to the CCDB together.
///
/// A LUT is large, and constant over the run: a device declares it as
/// an input (`materialLutInput`, `innerMaterialLutInput`) and unpacks it
/// where it needs it (`takeMaterialLut`), past DPL's cache of condition
/// objects, which would keep it for the rest of the run. A device that needs
/// only the link material takes the producer's (DataSpecs.h's
/// `kLinkMaterial`) and declares none. Offline, from a CCDB snapshot through
/// DPL's `--condition-remap`; a program without DPL (the bench) reads the same
/// path through `o2::ccdb::BasicCCDBManager`.

#ifndef GTRK_WORKFLOWS_MATERIALLUT_H_
#define GTRK_WORKFLOWS_MATERIALLUT_H_

#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Detectors/TRKFT3TOF.h"
#include "GenericTracking/Workflow/DataSpecs.h"

#include "DetectorsBase/MatLayerCylSet.h"
#include "Framework/CCDBParamSpec.h"
#include "Framework/DataRefUtils.h"
#include "Framework/InputRecord.h"
#include "Framework/InputSpec.h"
#include "Framework/ProcessingContext.h"
#include "Framework/SerializationMethods.h"
#include "Headers/DataHeader.h"

#include <fairlogger/Logger.h>

#include <concepts>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace o2::gtrk::workflow
{

/// The CCDB path of \a Det's material LUT: TRKFT3TOF's its own, which
/// reaches the TOF, so that TRKFT3's stays TRKFT3's.
template <DetectorLayout Det>
[[nodiscard]] std::string materialLutPath()
{
  return detectorOrigin<Det>().template as<std::string>() + (std::same_as<Det, detectors::TRKFT3TOF> ? "/Param/MatLUTTOF" : "/Param/MatLUT");
}

/// The CCDB path of the ITS's adaptor's LUT (see above).
[[nodiscard]] inline std::string innerMaterialLutPath() { return materialLutPath<detectors::ITS>() + "Inner"; }

/// The ITS's layers a track's innermost cluster can be on, from the first: a
/// track holds at least 4 clusters, two triplets, each on a layer of its own.
inline constexpr std::uint32_t kInnermostLayers = Detector<detectors::ITS>::nLayers - 3;

/// A device's binding of its material LUT.
inline constexpr std::string_view kMaterialLutBinding{"materialLut"};

/// \a Det's material LUT as a condition input.
template <DetectorLayout Det>
[[nodiscard]] o2::framework::InputSpec materialLutInput()
{
  return {inputBinding<Det>(kMaterialLutBinding), detectorOrigin<Det>(), "MATLUT", 0, o2::framework::Lifetime::Condition, o2::framework::ccdbParamSpec(materialLutPath<Det>())};
}

/// The ITS's adaptor's.
[[nodiscard]] inline o2::framework::InputSpec innerMaterialLutInput()
{
  return {inputBinding<detectors::ITS>(kMaterialLutBinding), detectorOrigin<detectors::ITS>(), "MATLUTINNER", 0, o2::framework::Lifetime::Condition, o2::framework::ccdbParamSpec(innerMaterialLutPath())};
}

/// The device's material LUT, unpacked from the timeframe's message, which
/// every timeframe brings: the caller's own, whose memory goes with it.
template <DetectorLayout Det>
[[nodiscard]] std::unique_ptr<const o2::base::MatLayerCylSet> takeMaterialLut(o2::framework::ProcessingContext& pc)
{
  using o2::base::MatLayerCylSet;
  std::unique_ptr<MatLayerCylSet> lut = o2::framework::DataRefUtils::as<o2::framework::CCDBSerialized<MatLayerCylSet>>(pc.inputs().get(inputBinding<Det>(kMaterialLutBinding)));
  if (!lut) {
    throw std::runtime_error(std::format("{}: no material LUT in the CCDB's message", Det::name));
  }
  MatLayerCylSet::rectifyPtrFromFile(lut.get());
  LOGP(info, "{}'s material LUT from the CCDB: {} shells to r {:.1f} cm, {:.0f} MB", Det::name, lut->getNLayers(), lut->getRMax(), static_cast<double>(lut->getFlatBufferSize()) / 1e6);
  return lut;
}

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOWS_MATERIALLUT_H_

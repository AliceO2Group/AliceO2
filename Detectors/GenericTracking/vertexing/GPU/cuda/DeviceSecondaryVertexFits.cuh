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

/// \file DeviceSecondaryVertexFits.cuh
/// \brief The secondary vertexing's fit kernels of one layout and decay shape
///        (DeviceSecondaryVertexFitter.cuh's `ShapeFits`): included only by
///        the units that instantiate them (DeviceSecondaryVertexFits.cu.in).

#ifndef GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITS_CUH_
#define GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITS_CUH_

#include "DeviceAlgorithms.cuh"
#include "DeviceSecondaryVertexFitter.cuh"

#include <cstdint>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::secondary_fit_device
{

template <DetectorLayout Det, DecayShape Shape, typename Material>
void ShapeFits<Det, Shape, Material>::launch(DeviceRuntime& runtime, DeviceStream& stream, DecayFitVariant variant, std::uint32_t count, const FitLaunch<Material>& fits)
{
  withDecayFitVariant(variant, [&](auto one) {
    algorithms::forEach(runtime, stream, count, Fit<Det, decltype(one)::value, Shape, Material>{.view = fits.view, .inputs = fits.inputs, .material = fits.material, .first = fits.first, .offsets = fits.offsets, .scratch = fits.scratch, .outputs = fits.outputs});
  });
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::secondary_fit_device

#endif // GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITS_CUH_

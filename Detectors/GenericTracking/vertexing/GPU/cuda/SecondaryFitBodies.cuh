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

/// \file SecondaryFitBodies.cuh
/// \brief The secondary vertexing's fit functor (DeviceSecondaryVertexFitter.cuh),
///        apart from its launches, so that a kernel unit includes it alone.

#ifndef GTRK_VERTEXING_GPU_SECONDARYFITBODIES_CUH_
#define GTRK_VERTEXING_GPU_SECONDARYFITBODIES_CUH_

#include "Platform.cuh"

#include "GenericTracking/Vertexing/SecondaryVertexFit.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::secondary_fit_device
{

/// Candidate first + i in the workspace at offsets[i] of \a scratch, up to
/// offsets[i + 1], its output into outputs[i] (the launch's own).
template <DetectorLayout Det, DecayFitVariant Variant, DecayShape Shape, typename Material>
struct Fit {
  SecondaryFitView view;
  const SecondaryFitInput* inputs = nullptr;
  const Material* material = nullptr;
  std::uint32_t first = 0U;
  const std::uint64_t* offsets = nullptr;
  std::byte* scratch = nullptr;
  SecondaryFitOutput* outputs = nullptr;
  GPUd() void operator()(std::uint32_t i) const
  {
    fitSecondary<Det, Variant, Shape>(view, inputs[first + i], *material, std::span<std::byte>{scratch + offsets[i], static_cast<std::size_t>(offsets[i + 1U] - offsets[i])}, outputs[i]);
  }
};

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE::secondary_fit_device

#endif

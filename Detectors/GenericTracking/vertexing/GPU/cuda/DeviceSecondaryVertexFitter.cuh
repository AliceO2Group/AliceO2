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

/// \file DeviceSecondaryVertexFitter.cuh
/// \brief DeviceSecondaryVertexFitter<Det, Material> on one backend: a
///        timeframe's arrays kept, a batch of candidates uploaded, their
///        workspaces sized and the candidates fitted, one thread each, in
///        launches that fit the arena. The fits' kernels are another unit's
///        per layout and decay shape (`ShapeFits`).

#ifndef GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITTER_CUH_
#define GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITTER_CUH_

#include "Platform.cuh"

#include "GenericTracking/Tracking/GPU/DeviceArena.h"
#include "GenericTracking/Tracking/GPU/DeviceRuntime.h"
#include "GenericTracking/Tracking/GPU/DeviceStorage.h"
#include "GenericTracking/Tracking/GPU/DeviceStream.h"
#include "GenericTracking/Tracking/Profile.h"
#include "GenericTracking/Vertexing/GPU/DeviceSecondaryVertexFitter.h"
#include "GenericTracking/Vertexing/SecondaryVertexFit.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE
{

namespace secondary_fit_device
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

/// What a launch's fits read and write (`Fit`'s fields).
template <typename Material>
struct FitLaunch {
  SecondaryFitView view;
  const SecondaryFitInput* inputs = nullptr;
  const Material* material = nullptr;
  std::uint32_t first = 0U;
  const std::uint64_t* offsets = nullptr;
  std::byte* scratch = nullptr;
  SecondaryFitOutput* outputs = nullptr;
};

/// The fits of the trees of \a Shape on layout \a Det: \a count candidates of
/// \a fits under \a variant on \a stream. Defined in
/// DeviceSecondaryVertexFits.cuh, instantiated in one unit per layout and
/// shape (DeviceSecondaryVertexFits.cu.in), so that the shapes' kernels
/// compile in parallel.
template <DetectorLayout Det, DecayShape Shape, typename Material>
struct ShapeFits {
  static void launch(DeviceRuntime& runtime, DeviceStream& stream, DecayFitVariant variant, std::uint32_t count, const FitLaunch<Material>& fits);
};

/// The workspaces' alignment in a launch's scratch: every candidate's starts
/// at a multiple of it (the fitter's own alignment divides it).
inline constexpr std::uint64_t kSliceAlignment = kSecondaryFitSliceAlignment;
static_assert(kSliceAlignment % kArenaAlignment == 0U);

} // namespace secondary_fit_device

template <DetectorLayout Det, typename Material>
class DeviceSecondaryVertexFitterImpl final : public DeviceSecondaryVertexFitter<Det, Material>
{
 public:
  using Base = DeviceSecondaryVertexFitter<Det, Material>;
  using Timing = typename Base::Timing;
  using Mixture = typename Base::Mixture;

  DeviceSecondaryVertexFitterImpl(DeviceRuntime& runtime, DeviceBlock block) : mRuntime(&runtime), mArena(runtime, block), mStream(runtime.createStream()) {}
  ~DeviceSecondaryVertexFitterImpl() final { mStream.synchronize(); }
  DeviceSecondaryVertexFitterImpl(const DeviceSecondaryVertexFitterImpl&) = delete;
  DeviceSecondaryVertexFitterImpl& operator=(const DeviceSecondaryVertexFitterImpl&) = delete;
  DeviceSecondaryVertexFitterImpl(DeviceSecondaryVertexFitterImpl&&) = delete;
  DeviceSecondaryVertexFitterImpl& operator=(DeviceSecondaryVertexFitterImpl&&) = delete;

  [[nodiscard]] bool configure(const Material& material) final
  {
    mStream.synchronize();
    mTimeframe = {};
    mArena.reset();
    mMaterial = {};
    if (!mMaterial.allocate(mArena)) {
      return false;
    }
    uploadObject(material, mMaterial, mStream);
    mStream.synchronize(); // the host material may go once this returns
    return true;
  }

  [[nodiscard]] bool setTimeframe(std::span<const SecondaryFitChannel> channels, std::span<const SecondaryFitEntry> entries, std::span<const Species> species, std::span<const Mixture> mixtures,
                                  std::span<const std::int32_t> groupPoints, std::span<const MeasuredPoint> points, const Propagator& propagator) final
  {
    mStream.synchronize();
    // The previous timeframe's arrays go before this one's take the base end.
    mTimeframe = {};
    mChannels = {};
    mEntries = {};
    mSpecies = {};
    mMixtures = {};
    mGroupPoints = {};
    mPoints = {};
    mTimeframe = mArena.scope(ArenaEnd::kBase);
    const auto allocated = mChannels.allocate(mArena, channels.size()) && mEntries.allocate(mArena, entries.size()) && mSpecies.allocate(mArena, species.size()) && mMixtures.allocate(mArena, mixtures.size()) &&
                           mGroupPoints.allocate(mArena, groupPoints.size()) && mPoints.allocate(mArena, points.size());
    if (!allocated) {
      return false;
    }
    upload(channels.data(), mChannels, channels.size(), mStream);
    upload(entries.data(), mEntries, entries.size(), mStream);
    upload(species.data(), mSpecies, species.size(), mStream);
    upload(mixtures.data(), mMixtures, mixtures.size(), mStream);
    upload(groupPoints.data(), mGroupPoints, groupPoints.size(), mStream);
    upload(points.data(), mPoints, points.size(), mStream);
    mStream.synchronize(); // the host arrays may go once this returns
    // the candidates' own rows are a fit call's (`fitAs`)
    mView = {.channels = mChannels.data(), .entries = mEntries.data(), .species = mSpecies.data(), .mixtures = mMixtures.data(), .groupPoints = mGroupPoints.data(), .points = mPoints.data(), .rowPlanes = nullptr, .rowPositions = nullptr, .rowCovariance = nullptr, .propagator = propagator};
    return true;
  }

  [[nodiscard]] std::size_t launchRoom() const final { return mArena.capacity() - mArena.used(); }

  [[nodiscard]] bool fit(DecayFitVariant variant, DecayShape shape, std::span<const SecondaryFitInput> inputs, const SecondaryFitRows& rows, std::span<const std::uint64_t> workspaces, std::span<SecondaryFitOutput> outputs,
                         Timing& timing) final
  {
    return withDecayShape<kSecondaryFitShapes>(shape, [&](auto fixed) { return fitAs<decltype(fixed)::value>(variant, inputs, rows, workspaces, outputs, timing); });
  }

 private:
  using Clock = std::chrono::steady_clock;

  template <DecayShape Shape>
  [[nodiscard]] bool fitAs(DecayFitVariant variant, std::span<const SecondaryFitInput> inputs, const SecondaryFitRows& rows, std::span<const std::uint64_t> sizes, std::span<SecondaryFitOutput> outputs, Timing& timing)
  {
    using namespace secondary_fit_device;
    timing = {};
    const auto count = static_cast<std::uint32_t>(inputs.size());
    if (count == 0U) {
      return true;
    }
    mArena.resetPeak();
    // The inputs and their rows at the base end for this call; each launch's
    // offsets, workspaces and outputs at the scratch end, the outputs copied
    // out when it is done.
    auto scope = mArena.scope(ArenaEnd::kBase);
    DeviceSpan<SecondaryFitInput> deviceInputs;
    DeviceSpan<TrackingSurface> rowPlanes;
    DeviceSpan<Vec2D> rowPositions;
    DeviceSpan<Vec3D> rowCovariance;
    const auto nRows = static_cast<std::uint32_t>(rows.planes.size());
    if (!deviceInputs.allocate(mArena, count) || !rowPlanes.allocate(mArena, nRows) || !rowPositions.allocate(mArena, nRows) || !rowCovariance.allocate(mArena, nRows)) {
      return false;
    }
    auto start = Clock::now();
    upload(inputs.data(), deviceInputs, count, mStream);
    upload(rows.planes.data(), rowPlanes, nRows, mStream);
    upload(rows.positions.data(), rowPositions, nRows, mStream);
    upload(rows.covariance.data(), rowCovariance, nRows, mStream);
    mStream.synchronize();
    auto view = mView;
    view.rowPlanes = rowPlanes.data();
    view.rowPositions = rowPositions.data();
    view.rowCovariance = rowCovariance.data();
    timing.uploadSeconds = profile::secondsSince(start);

    // Launches of consecutive candidates while their slices and outputs fit
    // the scratch the arena has left; a candidate that alone does not makes
    // the call fail.
    std::vector<std::uint64_t> offsets;
    start = Clock::now();
    for (std::uint32_t first = 0; first < count;) {
      const std::size_t available = mArena.capacity() - mArena.used();
      offsets.assign(1U, 0U);
      std::uint32_t last = first;
      for (; last < count; ++last) {
        const std::uint64_t slice = ((sizes[last] + kSliceAlignment - 1U) / kSliceAlignment) * kSliceAlignment;
        const std::uint64_t total = offsets.back() + slice;
        const std::uint64_t offsetBytes = ((offsets.size() + 1U) * sizeof(std::uint64_t)) + kSliceAlignment;
        const std::uint64_t outputBytes = (offsets.size() * sizeof(SecondaryFitOutput)) + kSliceAlignment;
        if (total + offsetBytes + outputBytes + kSliceAlignment > available) {
          break;
        }
        offsets.push_back(total);
      }
      if (last == first) {
        return false;
      }
      auto launch = mArena.scope(ArenaEnd::kScratch);
      const auto launched = last - first;
      DeviceSpan<std::uint64_t> deviceOffsets;
      DeviceSpan<std::byte> scratch;
      DeviceSpan<SecondaryFitOutput> fitted;
      if (!deviceOffsets.allocate(mArena, offsets.size(), ArenaEnd::kScratch) || !scratch.allocate(mArena, offsets.back() == 0U ? 1U : offsets.back(), ArenaEnd::kScratch) || !fitted.allocate(mArena, launched, ArenaEnd::kScratch)) {
        return false;
      }
      upload(offsets.data(), deviceOffsets, offsets.size(), mStream);
      ShapeFits<Det, Shape, Material>::launch(*mRuntime, mStream, variant, launched, {.view = view, .inputs = deviceInputs.data(), .material = mMaterial.data(), .first = first, .offsets = deviceOffsets.data(), .scratch = scratch.data(), .outputs = fitted.data()});
      mStream.synchronize();
      const auto copied = Clock::now();
      download(fitted, outputs.data() + first, launched, mStream);
      // The next launch takes these slices: this one must be done with them.
      mStream.synchronize();
      timing.downloadSeconds += profile::secondsSince(copied);
      ++timing.launches;
      first = last;
    }
    timing.fitSeconds = profile::secondsSince(start) - timing.downloadSeconds;
    timing.peakBytes = mArena.peak();
    return true;
  }

  DeviceRuntime* mRuntime = nullptr;
  DeviceArena mArena;
  DeviceStream mStream;
  static_assert(std::is_trivially_copyable_v<Material>, "the material uploads as bytes");
  DeviceObject<Material> mMaterial;
  ArenaScope mTimeframe; ///< the timeframe's arrays, above the material
  DeviceSpan<SecondaryFitChannel> mChannels;
  DeviceSpan<SecondaryFitEntry> mEntries;
  DeviceSpan<Species> mSpecies;
  DeviceSpan<Mixture> mMixtures;
  DeviceSpan<std::int32_t> mGroupPoints;
  DeviceSpan<MeasuredPoint> mPoints;
  SecondaryFitView mView;
};

/// The backend's fitter for \a Det, instantiated for each layout by its own
/// translation unit (DeviceSecondaryVertexFitter.cu.in).
template <DetectorLayout Det>
std::unique_ptr<DeviceSecondaryVertexFitter<Det, LinkMaterial<Det>>> makeDeviceSecondaryVertexFitter(DeviceRuntime& runtime, DeviceBlock block)
{
  return std::make_unique<DeviceSecondaryVertexFitterImpl<Det, LinkMaterial<Det>>>(runtime, block);
}

} // namespace o2::gtrk::gpu::GTRK_BACKEND_NAMESPACE

#endif // GTRK_VERTEXING_GPU_DEVICESECONDARYVERTEXFITTER_CUH_

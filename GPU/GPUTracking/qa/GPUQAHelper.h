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

/// \file GPUQAHelper.h
/// \author David Rohr

#ifndef GPUQAHELPER_H
#define GPUQAHELPER_H

#include <utility>
#include <algorithm>
#include <vector>
#include <type_traits>

#ifdef GPUCA_STANDALONE
#include "AliHLTTPCClusterMCData.h"
#endif

struct AliHLTTPCClusterMCWeight;
struct AliHLTTPCClusterMCLabel;

namespace o2
{
class MCCompLabel;
namespace gpu
{
namespace internal
{

template <bool WEIGHT, class T, class S, class U = T>
class GPUTPCTrkLbl
{
 public:
  GPUTPCTrkLbl(const S* v, float maxFake = 0.1f) : mClusterLabels(v), mTrackMCMaxFake(maxFake) { mLabels.reserve(5); };
  GPUTPCTrkLbl(const GPUTPCTrkLbl&) = default;
  inline void reset()
  {
    mLabels.clear();
    mNCl = 0;
    mTotalWeight = 0.f;
  }
  inline void addLabel(uint32_t elementId)
  {
    if constexpr (std::is_same_v<T, AliHLTTPCClusterMCWeight>) {
      for (const auto& element : mClusterLabels[elementId].fClusterID) {
        if (element.fMCID >= 0) {
          if constexpr (WEIGHT) {
            mTotalWeight += element.fWeight;
          }
          const auto it = std::ranges::find(mLabels, element.fMCID, [](const auto& l) { return l.label.fMCID; });
          if (it == mLabels.end()) {
            mLabels.push_back({element, 1});
          } else {
            it->count++;
            if constexpr (WEIGHT) {
              it->label.fWeight += element.fWeight;
            }
          }
        }
      }
    } else {
      for (const auto& element : mClusterLabels->getLabels(elementId)) {
        const auto it = std::ranges::find(mLabels, element, &labelCount::label);
        if (it == mLabels.end()) {
          mLabels.push_back({element, 1});
        } else {
          it->count++;
        }
      }
    }
    mNCl++;
  }
  inline U computeLabel(float* labelWeight = nullptr, float* totalWeight = nullptr, int32_t* maxCount = nullptr)
  {
    if (mLabels.size() == 0) {
      return U(); // default constructor creates NotSet label
    } else {
      const auto& [bestLabel, bestLabelCount] = *std::ranges::max_element(mLabels, {}, &labelCount::count);
      if constexpr (std::is_same_v<T, AliHLTTPCClusterMCWeight> && WEIGHT) {
        *labelWeight = bestLabel.fWeight;
        *totalWeight = mTotalWeight;
        *maxCount = bestLabelCount;
      }
      U retVal = bestLabel;
      if (bestLabelCount < (1.f - mTrackMCMaxFake) * mNCl) {
        retVal.setFakeFlag();
      }
      return retVal;
    }
  }

 private:
  struct labelCount {
    T label;
    uint32_t count;
  };
  const S* mClusterLabels;
  std::vector<labelCount> mLabels;
  const float mTrackMCMaxFake;
  uint32_t mNCl = 0;
  float mTotalWeight = 0.f;
};
} // namespace internal

struct GPUTPCTrkLbl_ret {
  int64_t id = -1;
  GPUTPCTrkLbl_ret() = default;
  template <class T>
  GPUTPCTrkLbl_ret(T) {};
#ifndef GPUCA_RUN2
  GPUTPCTrkLbl_ret(const MCCompLabel& a) : id(a.getTrackEventSourceID()) {};
#endif
#ifdef GPUCA_STANDALONE
  GPUTPCTrkLbl_ret(const AliHLTTPCClusterMCWeight& a) : id(a.fMCID) {};
#endif
  void setFakeFlag()
  {
    id = -1;
  }
};

template <bool WEIGHT = false, class U = void, class T, template <class> class S, typename... Args>
static inline auto GPUTPCTrkLbl(const S<T>* x, Args... args)
{
  return internal::GPUTPCTrkLbl<WEIGHT, T, S<T>, std::conditional_t<std::is_void_v<U>, T, U>>(x, args...);
}

template <bool WEIGHT = false, class U = void, typename... Args>
static inline auto GPUTPCTrkLbl(const AliHLTTPCClusterMCLabel* x, Args... args)
{
  using S = AliHLTTPCClusterMCLabel;
  using T = AliHLTTPCClusterMCWeight;
  return internal::GPUTPCTrkLbl<WEIGHT, T, S, std::conditional_t<std::is_void_v<U>, T, U>>(x, args...);
}

template <class T>
static inline bool GPUTPCTrkLblSearch(const T& clusterLabels, const MCCompLabel& trkLabel)
{
  return std::ranges::any_of(clusterLabels, [&](const auto& clLabel) { return trkLabel.compare(clLabel) >= 0; });
}

} // namespace gpu
} // namespace o2

#endif

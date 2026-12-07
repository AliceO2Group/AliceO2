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

/// \file GPUGetConstexpr.h
/// \author David Rohr

#ifndef GPUGETCONSTEXPR_H
#define GPUGETCONSTEXPR_H

#include "GPUCommonDef.h"
#ifndef GPUCA_GPUCODE_DEVICE
#include <type_traits>
#endif

// This is a temporary workaround required for clang (with c++20), until we can go to C++23 with P2280R4, which allows getting constexpr static values from references

#if defined(GPUCA_GPUCODE_GENRTC) && (!defined(GPUCA_HAS_GLOBAL_SYMBOL_CONSTANT_MEM) || __cplusplus < 202302L || defined(__NVCC__))

namespace o2::gpu::internal
{

#define GPUCA_GET_CONSTEXPR(obj, val) ( \
  std::is_member_pointer_v<decltype(&std::remove_reference_t<decltype(obj)>::val)> ? o2::gpu::internal::getConstexpr(&std::remove_reference_t<decltype(obj)>::val, o2::gpu::internal::getConstexprHelper<decltype(&std::remove_reference_t<decltype(obj)>::val), decltype(&obj)>(&obj).value) : o2::gpu::internal::getConstexpr(&std::remove_reference_t<decltype(obj)>::val, o2::gpu::internal::getConstexprHelper<decltype(&std::remove_reference_t<decltype(obj)>::val), decltype(&obj)>().value))

template <class T, class S, bool = std::is_member_pointer_v<T>> // FIXME: C++17 not C++20 for OpenCL, fix once OpenCL can do C++20
struct getConstexprHelper {
  GPUdi() constexpr getConstexprHelper(const void* = nullptr) {}
  static constexpr const void* value = nullptr;
};

template <class T, class S>
struct getConstexprHelper<T, S, true> {
  GPUdi() constexpr getConstexprHelper(const S& v) : value(v) {}
  GPUdDefault() constexpr getConstexprHelper() = default;
  const S value = nullptr;
};

template <class T>
GPUdi() constexpr auto getConstexpr(const T* v, const void* = nullptr)
{
  return *v;
}

template <class T, class S>
GPUdi() constexpr auto getConstexpr(const T v, const S w)
{
  return w->*v;
}

} // namespace o2::gpu::internal

#else

#define GPUCA_GET_CONSTEXPR(obj, val) (obj).val

#endif

#endif // GPUGETCONSTEXPR_H

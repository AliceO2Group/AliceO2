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

/// \file GPUCommonMath.h
/// \author David Rohr, Sergey Gorbunov

#ifndef GPUCOMMONMATH_H
#define GPUCOMMONMATH_H

#include "GPUCommonDef.h"

#if defined(__CUDACC__) && !defined(__clang__) && !defined(GPUCA_GPUCODE_COMPILEKERNELS) && !defined(GPUCA_GPUCODE_HOSTONLY)
#include <sm_20_atomic_functions.h>
#include <cuda_fp16.h>
#endif

#if defined(__HIPCC__) && !defined(GPUCA_GPUCODE_COMPILEKERNELS) && !defined(GPUCA_GPUCODE_HOSTONLY)
#include <hip/hip_fp16.h>
#endif

#if !defined(GPUCA_GPUCODE_DEVICE)
#include <cmath>
#include <algorithm>
#include <atomic>
#include <limits>
#include <cstring>
#if __cplusplus >= 202302L && __has_include(<stdfloat>)
#include <stdfloat>
#endif
#endif

#if !defined(GPUCA_GPUCODE_COMPILEKERNELS) && (!defined(GPUCA_GPUCODE_DEVICE) || defined(__CUDACC__) || defined(__HIPCC__))
#include <cstdint>
#include <utility>
#endif

// GPUCA_CHOICE Syntax: GPUCA_CHOICE(Host, CUDA&HIP, OpenCL&Metal)
#if defined(GPUCA_GPUCODE_DEVICE) && (defined(__CUDACC__) || defined(__HIPCC__)) // clang-format off
    #define GPUCA_CHOICE(c1, c2, c3) (c2) // Select second option for CUDA and HIP
#elif defined(GPUCA_GPUCODE_DEVICE) && (defined(__OPENCL__) || defined(__METAL__))
    #define GPUCA_CHOICE(c1, c2, c3) (c3) // Select third option for OpenCL and Metal
#else
    #define GPUCA_CHOICE(c1, c2, c3) (c1) // Select first option for Host
#endif                                             // clang-format on
#if defined(__METAL__)                             // TODO: Support double also in Metal, for deterministic results
#define GPUCA_DETERMINISTIC_DOUBLE(dbl, flt) (flt) // Deterministic math functions computed in double where possible, MSL has no double
#else
#define GPUCA_DETERMINISTIC_DOUBLE(dbl, flt) (dbl)
#endif

#if defined(GPUCA_GPUCODE_DEVICE) && defined(__OPENCL__) && defined(__SPIRV__) // SPIR-V target: all atomics use SPIR-V builtins, which llvm-spirv lowers to instructions (OpenCL atomics on generic pointers stay unresolved imports, rusticl fails)
#define GPUCA_SPIRV_ATOMIC_ARGS 1, 0                                           // Scope device, memory semantics relaxed
#define GPUCA_SPIRV_ATOMICS(T, SIGN)                                           \
  T __spirv_AtomicExchange(__generic volatile T*, int, int, T);                \
  T __spirv_AtomicCompareExchange(__generic volatile T*, int, int, int, T, T); \
  T __spirv_AtomicIAdd(__generic volatile T*, int, int, T);                    \
  T __spirv_Atomic##SIGN##Max(__generic volatile T*, int, int, T);             \
  T __spirv_Atomic##SIGN##Min(__generic volatile T*, int, int, T);             \
  T __spirv_AtomicLoad(__generic volatile T*, int, int);                       \
  void __spirv_AtomicStore(__generic volatile T*, int, int, T);
GPUCA_SPIRV_ATOMICS(int, S)
GPUCA_SPIRV_ATOMICS(unsigned int, U)
#undef GPUCA_SPIRV_ATOMICS
#endif

namespace o2::gpu
{

class GPUCommonMath
{
 public:
#if (defined(GPUCA_GPUCODE_DEVICE) && !defined(__CPUDEVICE__)) || defined(__CUDACC__)
  using half_t = half;
#elif __cplusplus >= 202302L && defined(__STDCPP_FLOAT16_T__)
  using half_t = std::float16_t;
#else
  using half_t = _Float16;
#endif

  template <class T>
  GPUhd() constexpr static T Min(const T x, const T y)
  {
    return GPUCA_CHOICE(std::min(x, y), min(x, y), min(x, y));
  }
  template <class T>
  GPUhd() constexpr static T Max(const T x, const T y)
  {
    return GPUCA_CHOICE(std::max(x, y), max(x, y), max(x, y));
  }
  template <class T, class S, class R>
  GPUd() static T MinWithRef(T x, T y, S refX, S refY, R& r);
  template <class T, class S, class R>
  GPUd() static T MaxWithRef(T x, T y, S refX, S refY, R& r);
  template <class T, class S, class R>
  GPUd() static T MaxWithRef(T x, T y, T z, T w, S refX, S refY, S refZ, S refW, R& r);
  template <class T>
  GPUdi() constexpr static T Clamp(const T v, const T lo, const T hi) // Ordered such to retain NaN
  {
    return v < lo ? lo : (v > hi ? hi : v);
  }
  GPUhdni() constexpr static float Sqrt(float x);
  GPUd() constexpr static double Sqrtd(double x);
  GPUd() static float FastInvSqrt(float x);
  template <class T>
  GPUdi() constexpr static T Square(T x)
  {
    return x * x;
  }
  template <class T>
  GPUhd() constexpr static T Abs(T x);
  GPUd() constexpr static float ASin(float x);
  GPUd() constexpr static double ASind(double x);
  GPUd() constexpr static float ACos(float x);
  GPUd() constexpr static double ACosd(double x);
  GPUd() constexpr static float ATan(float x);
  GPUd() constexpr static double ATand(double x);
  GPUhd() constexpr static float ATan2(float y, float x);
  GPUd() constexpr static double ATan2d(double y, double x);
  GPUd() constexpr static float Sin(float x);
  GPUd() constexpr static double Sind(double x);
  GPUd() constexpr static float Cos(float x);
  GPUd() constexpr static double Cosd(double x);
  GPUhdni() static void SinCos(float x, float& s, float& c);
  GPUhdni() static void SinCosd(double x, double& s, double& c);
  GPUd() constexpr static float Tan(float x);
  GPUd() constexpr static double Tand(double x);
  GPUd() constexpr static float Pow(float x, float y);
  GPUd() constexpr static float Log(float x);
  GPUd() constexpr static double Logd(double x);
  GPUd() constexpr static float Exp(float x);
  GPUd() constexpr static double Expd(double x);
  GPUhdni() constexpr static float Copysign(float x, float y) { return GPUCA_CHOICE(std::copysignf(x, y), copysignf(x, y), copysign(x, y)); }
  GPUd() constexpr static double Copysignd(double x, double y);
  GPUd() constexpr static float TwoPi() { return 6.2831853f; }
  GPUd() constexpr static float Pi() { return 3.1415927f; }
  GPUd() constexpr static float Deg2Rad() { return Pi() / 180.f; }
  GPUd() constexpr static float Round(float x);
  GPUd() constexpr static float Floor(float x) { return GPUCA_CHOICE(floorf(x), floorf(x), floor(x)); }
  GPUd() static uint32_t Float2UIntReint(const float& x);
  GPUd() constexpr static uint32_t Float2UIntRn(float x) { return (uint32_t)(int32_t)(x + 0.5f); }
  GPUd() constexpr static int32_t Float2IntRn(float x);
  GPUd() constexpr static float Modf(float x, float y);
  GPUhdi() static float Remainderf(float x, float y);
  GPUd() constexpr static bool Finite(float x);
  GPUd() constexpr static bool IsNaN(float x);
#if !defined(__FAST_MATH__) && !defined(GPUCA_GPUCODE_GENRTC)
  GPUd() constexpr static float QuietNaN() { return GPUCA_CHOICE(std::numeric_limits<float>::quiet_NaN(), __builtin_nanf(""), NAN); }
#endif
  GPUd() constexpr static uint32_t Clz(uint32_t val);
  GPUd() constexpr static uint32_t Ctz(uint32_t val);
  GPUd() constexpr static uint32_t Popcount(uint32_t val);
  GPUd() constexpr static uint32_t Clz64(uint64_t val);
  GPUd() constexpr static uint32_t Ctz64(uint64_t val);
  GPUd() constexpr static uint32_t Popcount64(uint64_t val);

  GPUd() static void memcpy(void* dst, const void* src, size_t size);

  GPUhdi() constexpr static float Hypot(float x, float y) { return Sqrt(x * x + y * y); }
  GPUhdi() constexpr static float Hypot(float x, float y, float z) { return Sqrt(x * x + y * y + z * z); }
  GPUhdi() constexpr static float Hypot(float x, float y, float z, float w) { return Sqrt(x * x + y * y + z * z + w * w); }

  template <typename T>
  GPUhd() constexpr static void Swap(T& a, T& b);

  template <class T>
  GPUdi() static T AtomicExch(GPUglobalref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    return GPUCommonMath::AtomicExchInternal(addr, val);
  }

  template <class T>
  GPUdi() static bool AtomicCAS(GPUglobalref() GPUgeneric() GPUAtomic(T) * addr, T cmp, T val)
  {
    return GPUCommonMath::AtomicCASInternal(addr, cmp, val);
  }

  template <class T>
  GPUdi() static T AtomicAdd(GPUglobalref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    return GPUCommonMath::AtomicAddInternal(addr, val);
  }
  template <class T>
  GPUdi() static void AtomicMax(GPUglobalref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    GPUCommonMath::AtomicMaxInternal(addr, val);
  }
  template <class T>
  GPUdi() static void AtomicMin(GPUglobalref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    GPUCommonMath::AtomicMinInternal(addr, val);
  }
  template <class T>
  GPUdi() static T AtomicLoad(GPUglobalref() GPUgeneric() GPUAtomic(T) * addr)
  {
    return GPUCommonMath::AtomicLoadInternal<T>(addr);
  }
  template <class T>
  GPUdi() static void AtomicStore(GPUglobalref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    GPUCommonMath::AtomicStoreInternal(addr, val);
  }
  template <class T>
  GPUdi() static T AtomicExchShared(GPUsharedref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    return GPUCommonMath::AtomicExchInternal(addr, val);
  }
  template <class T>
  GPUdi() static T AtomicAddShared(GPUsharedref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    return GPUCommonMath::AtomicAddInternal(addr, val);
  }
  template <class T>
  GPUdi() static void AtomicMaxShared(GPUsharedref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    GPUCommonMath::AtomicMaxInternal(addr, val);
  }
  template <class T>
  GPUdi() static void AtomicMinShared(GPUsharedref() GPUgeneric() GPUAtomic(T) * addr, T val)
  {
    GPUCommonMath::AtomicMinInternal(addr, val);
  }
  GPUd() constexpr static int32_t Mul24(int32_t a, int32_t b);
  GPUd() constexpr static float FMulRZ(float a, float b);

  template <int32_t I, class T>
  GPUd() constexpr static T nextMultipleOf(T val);

  template <typename... Args>
  GPUhdni() constexpr static float Sum2(Args... args); // Sum of squares, as float

 private:
  template <class S, class T>
  GPUd() static T AtomicExchInternal(S* addr, T val);
  template <class S, class T>
  GPUd() static bool AtomicCASInternal(S* addr, T cmp, T val);
  template <class S, class T>
  GPUd() static T AtomicAddInternal(S* addr, T val);
  template <class S, class T>
  GPUd() static void AtomicMaxInternal(S* addr, T val);
  template <class S, class T>
  GPUd() static void AtomicMinInternal(S* addr, T val);
  template <class T, class S>
  GPUd() static T AtomicLoadInternal(S* addr);
  template <class S, class T>
  GPUd() static void AtomicStoreInternal(S* addr, T val);
};

typedef GPUCommonMath CAMath;

#ifdef __CUDACC__
template <>
GPUhd() half GPUCommonMath::Min(const half x, const half y) // BUG: CUDA __hmin / __hmax is not constexpr, fix once fixed in CUDA
{
  return __hmin(x, y);
}
template <>
GPUhd() half GPUCommonMath::Max(const half x, const half y)
{
  return __hmax(x, y);
}
#endif

template <typename... Args>
GPUhdi() constexpr float GPUCommonMath::Sum2(Args... args)
{
  static_assert(sizeof...(Args) > 0, "Sum2 needs at least one argument");
  return (((float)args * (float)args) + ...);
}

GPUdi() void GPUCommonMath::memcpy(void* dst, const void* src, size_t size)
{
#ifndef GPUCA_GPUCODE_DEVICE
  std::memcpy(dst, src, size);
#elif defined(__CUDACC__) || defined(__HIPCC__)
  ::memcpy(dst, src, size);
#elif defined(__clang__) || defined(__GNUC__) || defined(__GNUG__)
  __builtin_memcpy(dst, src, size);
#else
  char* d = (char*)dst;
  const char* s = (const char*)src;
  for (size_t i = 0; i < size; i++) {
    d[i] = s[i];
  }
#endif
}

template <int32_t I, class T>
GPUdi() constexpr T GPUCommonMath::nextMultipleOf(T val)
{
  if constexpr (I & (I - 1)) {
    T tmp = val % I;
    if (tmp) {
      val += I - tmp;
    }
    return val;
  } else {
    return (val + I - 1) & ~(T)(I - 1);
  }
}

GPUdi() constexpr float GPUCommonMath::Modf(float x, float y) { return GPUCA_CHOICE(fmodf(x, y), fmodf(x, y), fmod(x, y)); }
GPUhdi() float GPUCommonMath::Remainderf(float x, float y)
{
#ifdef __METAL__ // MSL has no remainder(), so reduce with fmod, which is exact
  const float r = fmod(x, y), h = 0.5f * fabs(y), a = fabs(r);
  if (a > h) {
    return r - copysign(y, r);
  }
  if (a == h && fmod((x - r) / y, 2.f) != 0.f) { // the quotient of a tie is rounded to even
    return r - copysign(y, r);
  }
  return r;
#else
  return GPUCA_CHOICE(std::remainderf(x, y), remainderf(x, y), remainder(x, y));
#endif
}

GPUdi() uint32_t GPUCommonMath::Float2UIntReint(const float& x)
{
#if defined(GPUCA_GPUCODE_DEVICE) && (defined(__CUDACC__) || defined(__HIPCC__))
  return __float_as_uint(x);
#elif defined(GPUCA_GPUCODE_DEVICE) && defined(__OPENCL__)
  return as_uint(x);
#elif !defined(GPUCA_GPUCODE_DEVICE)
  return __builtin_bit_cast(uint32_t, x);
#else
  return reinterpret_cast<const uint32_t&>(x);
#endif
}

GPUCA_DETERMINISTIC_CODE( // clang-format off
GPUdi() constexpr float GPUCommonMath::Round(float x) { return GPUCA_CHOICE(roundf(x), roundf(x), round(x)); }
GPUdi() constexpr int32_t GPUCommonMath::Float2IntRn(float x) { return (int32_t)Round(x); }
GPUhdi() constexpr float GPUCommonMath::Sqrt(float x) { return GPUCA_CHOICE(sqrtf(x), (float)sqrt((double)x), sqrt(x)); }
GPUdi() constexpr float GPUCommonMath::ATan(float x) { return GPUCA_CHOICE((float)atan((double)x), (float)atan((double)x), GPUCA_DETERMINISTIC_DOUBLE((float)atan((double)x), atan(x))); }
GPUhdi() constexpr float GPUCommonMath::ATan2(float y, float x) { return GPUCA_CHOICE((float)atan2((double)y, (double)x), (float)atan2((double)y, (double)x), GPUCA_DETERMINISTIC_DOUBLE((float)atan2((double)y, (double)x), atan2(y, x))); }
GPUdi() constexpr float GPUCommonMath::Sin(float x) { return GPUCA_CHOICE((float)sin((double)x), (float)sin((double)x), GPUCA_DETERMINISTIC_DOUBLE((float)sin((double)x), sin(x))); }
GPUdi() constexpr float GPUCommonMath::Cos(float x) { return GPUCA_CHOICE((float)cos((double)x), (float)cos((double)x), GPUCA_DETERMINISTIC_DOUBLE((float)cos((double)x), cos(x))); }
GPUdi() constexpr float GPUCommonMath::Tan(float x) { return GPUCA_CHOICE((float)tan((double)x), (float)tan((double)x), GPUCA_DETERMINISTIC_DOUBLE((float)tan((double)x), tan(x))); }
GPUdi() constexpr float GPUCommonMath::Pow(float x, float y) { return GPUCA_CHOICE((float)pow((double)x, (double)y), pow((double)x, (double)y), GPUCA_DETERMINISTIC_DOUBLE((float)pow((double)x, (double)y), pow(x, y))); }
GPUdi() constexpr float GPUCommonMath::ASin(float x) { return GPUCA_CHOICE((float)asin((double)x), (float)asin((double)x), GPUCA_DETERMINISTIC_DOUBLE((float)asin((double)x), asin(x))); }
GPUdi() constexpr float GPUCommonMath::ACos(float x) { return GPUCA_CHOICE((float)acos((double)x), (float)acos((double)x), GPUCA_DETERMINISTIC_DOUBLE((float)acos((double)x), acos(x))); }
GPUdi() constexpr float GPUCommonMath::Log(float x) { return GPUCA_CHOICE((float)log((double)x), (float)log((double)x), GPUCA_DETERMINISTIC_DOUBLE((float)log((double)x), log(x))); }
GPUdi() constexpr float GPUCommonMath::Exp(float x) { return GPUCA_CHOICE((float)exp((double)x), (float)exp((double)x), GPUCA_DETERMINISTIC_DOUBLE((float)exp((double)x), exp(x))); }
GPUdi() constexpr bool GPUCommonMath::Finite(float x) { return GPUCA_CHOICE(std::isfinite(x), isfinite(x), isfinite(x)); }
GPUdi() constexpr bool GPUCommonMath::IsNaN(float x) { return GPUCA_CHOICE(std::isnan(x), isnan(x), isnan(x)); }
, // !GPUCA_DETERMINISTIC_CODE
GPUdi() constexpr float GPUCommonMath::Round(float x) { return GPUCA_CHOICE(rintf(x), rintf(x), rint(x)); }
GPUdi() constexpr int32_t GPUCommonMath::Float2IntRn(float x) { return GPUCA_CHOICE((int32_t)Round(x), __float2int_rn(x), (int32_t)Round(x)); }
GPUhdi() constexpr float GPUCommonMath::Sqrt(float x) { return GPUCA_CHOICE(sqrtf(x), sqrtf(x), sqrt(x)); }
GPUdi() constexpr float GPUCommonMath::ATan(float x) { return GPUCA_CHOICE(atanf(x), atanf(x), atan(x)); }
GPUhdi() constexpr float GPUCommonMath::ATan2(float y, float x) { return GPUCA_CHOICE(atan2f(y, x), atan2f(y, x), atan2(y, x)); }
GPUdi() constexpr float GPUCommonMath::Sin(float x) { return GPUCA_CHOICE(sinf(x), sinf(x), sin(x)); }
GPUdi() constexpr float GPUCommonMath::Cos(float x) { return GPUCA_CHOICE(cosf(x), cosf(x), cos(x)); }
GPUdi() constexpr float GPUCommonMath::Tan(float x) { return GPUCA_CHOICE(tanf(x), tanf(x), tan(x)); }
GPUdi() constexpr float GPUCommonMath::Pow(float x, float y) { return GPUCA_CHOICE(powf(x, y), powf(x, y), pow(x, y)); }
GPUdi() constexpr float GPUCommonMath::ASin(float x) { return GPUCA_CHOICE(asinf(x), asinf(x), asin(x)); }
GPUdi() constexpr float GPUCommonMath::ACos(float x) { return GPUCA_CHOICE(acosf(x), acosf(x), acos(x)); }
GPUdi() constexpr float GPUCommonMath::Log(float x) { return GPUCA_CHOICE(logf(x), logf(x), log(x)); }
GPUdi() constexpr float GPUCommonMath::Exp(float x) { return GPUCA_CHOICE(expf(x), expf(x), exp(x)); }
GPUdi() constexpr bool GPUCommonMath::Finite(float x) { return true; }
GPUdi() constexpr bool GPUCommonMath::IsNaN(float x) { return false; }
) // clang-format on
#undef GPUCA_DETERMINISTIC_DOUBLE

GPUhdi() void GPUCommonMath::SinCos(float x, float& s, float& c)
{
  GPUCA_DETERMINISTIC_CODE( // clang-format off
    s = sin((double)x);
    c = cos((double)x);
  , // !GPUCA_DETERMINISTIC_CODE
#if !defined(GPUCA_GPUCODE_DEVICE) && defined(__APPLE__)
    __sincosf(x, &s, &c);
#elif !defined(GPUCA_GPUCODE_DEVICE) && (defined(__GNU_SOURCE__) || defined(_GNU_SOURCE) || defined(GPUCA_GPUCODE))
    sincosf(x, &s, &c);
#elif defined(__METAL__) // MSL's sincos returns sin and takes cos by thread reference, so it cannot write through a generic one
    float metalCos;
    s = sincos(x, metalCos);
    c = metalCos;
#else
    GPUCA_CHOICE((void)((s = sinf(x)) + (c = cosf(x))), sincosf(x, &s, &c), s = sincos(x, &c));
#endif
  ) // clang-format on
}

#ifndef __METAL__ // MSL has no double; math_utils::sincosd is excluded there, as it is for OpenCL
GPUhdi() void GPUCommonMath::SinCosd(double x, double& s, double& c)
{
#if !defined(GPUCA_GPUCODE_DEVICE) && defined(__APPLE__)
  __sincos(x, &s, &c);
#elif !defined(GPUCA_GPUCODE_DEVICE) && (defined(__GNU_SOURCE__) || defined(_GNU_SOURCE) || defined(GPUCA_GPUCODE))
  sincos(x, &s, &c);
#else
  GPUCA_CHOICE((void)((s = sin(x)) + (c = cos(x))), sincos(x, &s, &c), s = sincos(x, &c));
#endif
}

GPUdi() constexpr double GPUCommonMath::Sqrtd(double x) { return GPUCA_CHOICE(std::sqrt(x), sqrt(x), sqrt(x)); }
GPUdi() constexpr double GPUCommonMath::ASind(double x) { return GPUCA_CHOICE(std::asin(x), asin(x), asin(x)); }
GPUdi() constexpr double GPUCommonMath::ACosd(double x) { return GPUCA_CHOICE(std::acos(x), acos(x), acos(x)); }
GPUdi() constexpr double GPUCommonMath::ATand(double x) { return GPUCA_CHOICE(std::atan(x), atan(x), atan(x)); }
GPUdi() constexpr double GPUCommonMath::ATan2d(double y, double x) { return GPUCA_CHOICE(std::atan2(y, x), atan2(y, x), atan2(y, x)); }
GPUdi() constexpr double GPUCommonMath::Sind(double x) { return GPUCA_CHOICE(std::sin(x), sin(x), sin(x)); }
GPUdi() constexpr double GPUCommonMath::Cosd(double x) { return GPUCA_CHOICE(std::cos(x), cos(x), cos(x)); }
GPUdi() constexpr double GPUCommonMath::Tand(double x) { return GPUCA_CHOICE(std::tan(x), tan(x), tan(x)); }
GPUdi() constexpr double GPUCommonMath::Logd(double x) { return GPUCA_CHOICE(std::log(x), log(x), log(x)); }
GPUdi() constexpr double GPUCommonMath::Expd(double x) { return GPUCA_CHOICE(std::exp(x), exp(x), exp(x)); }
GPUdi() constexpr double GPUCommonMath::Copysignd(double x, double y) { return GPUCA_CHOICE(std::copysign(x, y), copysign(x, y), copysign(x, y)); }
#endif

GPUdi() constexpr uint32_t GPUCommonMath::Clz(uint32_t x)
{
#if (defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__) || defined(__HIPCC__))
  return x == 0 ? 32 : GPUCA_CHOICE(__builtin_clz(x), __clz(x), __builtin_clz(x)); // use builtin if available
#else
  for (int32_t i = 31; i >= 0; i--) {
    if (x & (1u << i)) {
      return (31 - i);
    }
  }
  return 32;
#endif
}

GPUdi() constexpr uint32_t GPUCommonMath::Ctz(uint32_t x)
{
#if (defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__) || defined(__HIPCC__))
  return x == 0 ? 32 : GPUCA_CHOICE(__builtin_ctz(x), __ffs(x) - 1, __builtin_ctz(x));
#else
  for (uint32_t i = 0; i < 32; ++i) {
    if (x & (1u << i)) {
      return i;
    }
  }
  return 32;
#endif
}

GPUdi() constexpr uint32_t GPUCommonMath::Popcount(uint32_t x)
{
#if (defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__) || defined(__HIPCC__))
  // use builtin if available
  return GPUCA_CHOICE(__builtin_popcount(x), __popc(x), __builtin_popcount(x));
#else
  x = x - ((x >> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
  return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24;
#endif
}

GPUdi() constexpr uint32_t GPUCommonMath::Clz64(uint64_t x)
{
#if (defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__) || defined(__HIPCC__))
  return x == 0 ? 64 : GPUCA_CHOICE(__builtin_clzll(x), __clzll(x), __builtin_clzll(x)); // use builtin if available
#else
  for (int32_t i = 63; i >= 0; i--) {
    if (x & (1ull << i)) {
      return (63 - i);
    }
  }
  return 64;
#endif
}

GPUdi() constexpr uint32_t GPUCommonMath::Ctz64(uint64_t x)
{
#if (defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__) || defined(__HIPCC__))
  return x == 0 ? 64 : GPUCA_CHOICE(__builtin_ctzll(x), __ffsll((long long)x) - 1, __builtin_ctzll(x));
#else
  for (uint32_t i = 0; i < 64; ++i) {
    if (x & (1ull << i)) {
      return i;
    }
  }
  return 64;
#endif
}

GPUdi() constexpr uint32_t GPUCommonMath::Popcount64(uint64_t x)
{
#if (defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__) || defined(__HIPCC__))
  // use builtin if available
  return GPUCA_CHOICE(__builtin_popcountll(x), __popcll(x), __builtin_popcountll(x));
#else
  return Popcount((uint32_t)x) + Popcount((uint32_t)(x >> 32));
#endif
}

template <typename T>
GPUhdi() constexpr void GPUCommonMath::Swap(T& a, T& b)
{
#ifndef GPUCA_GPUCODE_DEVICE
  std::swap(a, b);
#else
  T tmp = a;
  a = b;
  b = tmp;
#endif
}

template <class T, class S, class R>
GPUdi() T GPUCommonMath::MinWithRef(T x, T y, S refX, S refY, R& r)
{
  if (x < y) {
    r = refX;
    return x;
  }
  r = refY;
  return y;
}

template <class T, class S, class R>
GPUdi() T GPUCommonMath::MaxWithRef(T x, T y, S refX, S refY, R& r)
{
  if (x > y) {
    r = refX;
    return x;
  }
  r = refY;
  return y;
}

template <class T, class S, class R>
GPUdi() T GPUCommonMath::MaxWithRef(T x, T y, T z, T w, S refX, S refY, S refZ, S refW, R& r)
{
  T retVal = x;
  S retRef = refX;
  if (y > retVal) {
    retVal = y;
    retRef = refY;
  }
  if (z > retVal) {
    retVal = z;
    retRef = refZ;
  }
  if (w > retVal) {
    retVal = w;
    retRef = refW;
  }
  r = retRef;
  return retVal;
}

GPUdi() float GPUCommonMath::FastInvSqrt(float _x)
{
  GPUCA_DETERMINISTIC_CODE( // clang-format off
    return 1.f / Sqrt(_x);
  , // !GPUCA_DETERMINISTIC_CODE
#if defined(__CUDACC__) || defined(__HIPCC__)
    return __frsqrt_rn(_x);
#elif defined(__OPENCL__) || defined(__METAL__)
    return 1.f / sqrt(_x);
#else
    return 1.f / sqrtf(_x); // Todo: if GCC / Clang start to provide builtins for fastInvSqrt, use them
#endif
  ) // clang-format on
}

template <>
GPUhdi() constexpr float GPUCommonMath::Abs<float>(float x)
{
  return GPUCA_CHOICE(fabsf(x), fabsf(x), fabs(x));
}

#ifdef __METAL__ // MSL has no double, so the keyword names the emulated binary64 and fabs does not apply
template <>
GPUhdi() constexpr double GPUCommonMath::Abs<double>(double x)
{
  return GPUdoubleBinary64::fromBits(x.bits() & ~GPUCA_B64_SIGN);
}
// metal::fabs is not constant-evaluable, so this also fails to compile if the specialisation above is ever dropped and the call falls back to it in float
static_assert(GPUCommonMath::Abs<double>(GPUdoubleBinary64::fromBits(0xBFF0000000000001ULL)).bits() == 0x3FF0000000000001ULL, "Abs on the emulated double must clear the sign bit and keep every other one");
#else
template <>
GPUhdi() constexpr double GPUCommonMath::Abs<double>(double x)
{
  return GPUCA_CHOICE(fabs(x), fabs(x), fabs(x));
}
#endif

template <>
GPUhdi() constexpr int32_t GPUCommonMath::Abs<int32_t>(int32_t x)
{
  return GPUCA_CHOICE(abs(x), abs(x), abs(x));
}

#ifdef __METAL__ // All atomics must have the same size as plain int / float types. Use metal::atomic
template <class T>
GPUdi() threadgroup metal::atomic<T>* GPUCommonMathMetalAtomic(threadgroup T* p)
{
  return reinterpret_cast<threadgroup metal::atomic<T>*>(p);
}
template <class T>
GPUdi() device metal::atomic<T>* GPUCommonMathMetalAtomic(T* p)
{
  return (device metal::atomic<T>*)p;
}
#endif

template <class S, class T>
GPUdi() T GPUCommonMath::AtomicExchInternal(S* addr, T val)
{
#if defined(GPUCA_GPUCODE) && defined(__OPENCL__) && defined(__SPIRV__)
  return __spirv_AtomicExchange(addr, GPUCA_SPIRV_ATOMIC_ARGS, val);
#elif defined(GPUCA_GPUCODE) && defined(__OPENCL__)
  return ::atomic_xchg(addr, val);
#elif defined(GPUCA_GPUCODE) && (defined(__CUDACC__) || defined(__HIPCC__))
  return ::atomicExch(addr, val);
#elif defined(GPUCA_GPUCODE) && defined(__METAL__)
  return atomic_exchange_explicit(GPUCommonMathMetalAtomic(addr), val, memory_order_relaxed);
#elif defined(WITH_OPENMP)
  T old;
  __atomic_exchange(addr, &val, &old, __ATOMIC_SEQ_CST);
  return old;
#else
  return reinterpret_cast<std::atomic<T>*>(addr)->exchange(val);
#endif
}

template <class S, class T>
GPUdi() bool GPUCommonMath::AtomicCASInternal(S* addr, T cmp, T val)
{
#if defined(GPUCA_GPUCODE) && defined(__OPENCL__) && defined(__SPIRV__)
  return __spirv_AtomicCompareExchange(addr, GPUCA_SPIRV_ATOMIC_ARGS, 0, val, cmp) == cmp;
#elif defined(GPUCA_GPUCODE) && defined(__OPENCL__)
  return ::atomic_cmpxchg(addr, cmp, val) == cmp;
#elif defined(GPUCA_GPUCODE) && (defined(__CUDACC__) || defined(__HIPCC__))
  return ::atomicCAS(addr, cmp, val) == cmp;
#elif defined(GPUCA_GPUCODE) && defined(__METAL__)
  return atomic_compare_exchange_weak_explicit(GPUCommonMathMetalAtomic(addr), &cmp, val, memory_order_relaxed, memory_order_relaxed);
#elif defined(WITH_OPENMP)
  return __atomic_compare_exchange(addr, &cmp, &val, true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
#else
  return reinterpret_cast<std::atomic<T>*>(addr)->compare_exchange_strong(cmp, val);
#endif
}

template <class S, class T>
GPUdi() T GPUCommonMath::AtomicAddInternal(S* addr, T val)
{
#if defined(GPUCA_GPUCODE) && defined(__OPENCL__) && defined(__SPIRV__)
  return __spirv_AtomicIAdd(addr, GPUCA_SPIRV_ATOMIC_ARGS, val);
#elif defined(GPUCA_GPUCODE) && defined(__OPENCL__)
  return ::atomic_add(addr, val);
#elif defined(GPUCA_GPUCODE) && (defined(__CUDACC__) || defined(__HIPCC__))
  return ::atomicAdd(addr, val);
#elif defined(GPUCA_GPUCODE) && defined(__METAL__)
  return atomic_fetch_add_explicit(GPUCommonMathMetalAtomic(addr), val, memory_order_relaxed);
#elif defined(WITH_OPENMP)
  return __atomic_add_fetch(addr, val, __ATOMIC_SEQ_CST) - val;
#else
  return reinterpret_cast<std::atomic<T>*>(addr)->fetch_add(val);
#endif
}

template <class S, class T>
GPUdi() void GPUCommonMath::AtomicMaxInternal(S* addr, T val)
{
#if defined(GPUCA_GPUCODE) && defined(__OPENCL__) && defined(__SPIRV__)
  if constexpr ((T)-1 < (T)0) {
    __spirv_AtomicSMax(addr, GPUCA_SPIRV_ATOMIC_ARGS, val);
  } else {
    __spirv_AtomicUMax(addr, GPUCA_SPIRV_ATOMIC_ARGS, val);
  }
#elif defined(GPUCA_GPUCODE) && defined(__OPENCL__)
  ::atomic_max(addr, val);
#elif defined(GPUCA_GPUCODE) && (defined(__CUDACC__) || defined(__HIPCC__))
  ::atomicMax(addr, val);
#elif defined(GPUCA_GPUCODE) && defined(__METAL__)
  atomic_fetch_max_explicit(GPUCommonMathMetalAtomic(addr), val, memory_order_relaxed);
#else
  S current;
  while ((current = *(volatile S*)addr) < val && !AtomicCASInternal(addr, current, val)) {
  }
#endif // GPUCA_GPUCODE
}

template <class S, class T>
GPUdi() void GPUCommonMath::AtomicMinInternal(S* addr, T val)
{
#if defined(GPUCA_GPUCODE) && defined(__OPENCL__) && defined(__SPIRV__)
  if constexpr ((T)-1 < (T)0) {
    __spirv_AtomicSMin(addr, GPUCA_SPIRV_ATOMIC_ARGS, val);
  } else {
    __spirv_AtomicUMin(addr, GPUCA_SPIRV_ATOMIC_ARGS, val);
  }
#elif defined(GPUCA_GPUCODE) && defined(__OPENCL__)
  ::atomic_min(addr, val);
#elif defined(GPUCA_GPUCODE) && (defined(__CUDACC__) || defined(__HIPCC__))
  ::atomicMin(addr, val);
#elif defined(GPUCA_GPUCODE) && defined(__METAL__)
  atomic_fetch_min_explicit(GPUCommonMathMetalAtomic(addr), val, memory_order_relaxed);
#else
  S current;
  while ((current = *(volatile S*)addr) > val && !AtomicCASInternal(addr, current, val)) {
  }
#endif // GPUCA_GPUCODE
}

template <class T, class S>
GPUdi() T GPUCommonMath::AtomicLoadInternal(S* addr)
{
#if defined(GPUCA_GPUCODE) && defined(__OPENCL__) && defined(__SPIRV__)
  return __spirv_AtomicLoad(addr, GPUCA_SPIRV_ATOMIC_ARGS);
#elif defined(GPUCA_GPUCODE) && (defined(__OPENCL__) || defined(__CUDACC__) || defined(__HIPCC__))
  return *(volatile S*)addr;
#elif defined(GPUCA_GPUCODE) && defined(__METAL__)
  return atomic_load_explicit(GPUCommonMathMetalAtomic(addr), memory_order_relaxed);
#elif defined(WITH_OPENMP)
  T ret;
  __atomic_load(addr, &ret, __ATOMIC_RELAXED);
  return ret;
#else
  return reinterpret_cast<std::atomic<T>*>(addr)->load(std::memory_order_relaxed);
#endif
}

template <class S, class T>
GPUdi() void GPUCommonMath::AtomicStoreInternal(S* addr, T val)
{
#if defined(GPUCA_GPUCODE) && defined(__OPENCL__) && defined(__SPIRV__)
  __spirv_AtomicStore(addr, GPUCA_SPIRV_ATOMIC_ARGS, val);
#elif defined(GPUCA_GPUCODE) && (defined(__OPENCL__) || defined(__CUDACC__) || defined(__HIPCC__))
  *(volatile S*)addr = val;
#elif defined(GPUCA_GPUCODE) && defined(__METAL__)
  atomic_store_explicit(GPUCommonMathMetalAtomic(addr), val, memory_order_relaxed);
#elif defined(WITH_OPENMP)
  __atomic_store(addr, &val, __ATOMIC_RELAXED);
#else
  reinterpret_cast<std::atomic<T>*>(addr)->store(val, std::memory_order_relaxed);
#endif
}

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(G__ROOT) && !defined(__CLING__)
#define GPUCA_HAVE_ATOMIC_MINMAX_FLOAT
template <>
GPUdii() void GPUCommonMath::AtomicMaxInternal(GPUglobalref() GPUgeneric() GPUAtomic(float) * addr, float val)
{
  if (val == -0.f) {
    val = 0.f;
  }
  if (val >= 0) {
    AtomicMaxInternal((GPUAtomic(int32_t)*)addr, __float_as_int(val));
  } else {
    AtomicMinInternal((GPUAtomic(uint32_t)*)addr, __float_as_uint(val));
  }
}
template <>
GPUdii() void GPUCommonMath::AtomicMinInternal(GPUglobalref() GPUgeneric() GPUAtomic(float) * addr, float val)
{
  if (val == -0.f) {
    val = 0.f;
  }
  if (val >= 0) {
    AtomicMinInternal((GPUAtomic(int32_t)*)addr, __float_as_int(val));
  } else {
    AtomicMaxInternal((GPUAtomic(uint32_t)*)addr, __float_as_uint(val));
  }
}
#endif

#undef GPUCA_CHOICE
#undef GPUCA_SPIRV_ATOMIC_ARGS

} // namespace o2::gpu

#endif // GPUCOMMONMATH_H

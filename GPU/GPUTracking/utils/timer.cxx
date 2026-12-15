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

/// \file timer.cxx
/// \author David Rohr

#include "timer.h"
#include <chrono>
#include <ratio>

using HighResTimerClock = std::chrono::steady_clock; // Monotonic: vDSO clock_gettime(CLOCK_MONOTONIC) on Linux, QueryPerformanceCounter on Windows, mach_absolute_time on macOS (high_resolution_clock is the non-monotonic system_clock in libstdc++)
static_assert(std::ratio_less_equal_v<HighResTimerClock::period, std::micro>, "Timer resolution must be better than 1 us");

HighResTimer::HighResTimer(bool start)
{
  if (start) {
    ResetStart();
  }
}

inline int64_t HighResTimer::GetTime() { return std::chrono::duration_cast<std::chrono::nanoseconds>(HighResTimerClock::now().time_since_epoch()).count(); }

void HighResTimer::Start()
{
  StartTime = GetTime();
  running = 1;
}

void HighResTimer::ResetStart()
{
  ElapsedTime = 0;
  Start();
}

void HighResTimer::Stop()
{
  if (running == 0) {
    return;
  }
  running = 0;
  ElapsedTime += (GetTime() - StartTime) * 1.e-9;
  StartTime = 0;
}

void HighResTimer::Abort()
{
  StartTime = 0;
  running = 0;
}

void HighResTimer::StopAndStart(HighResTimer& startTimer)
{
  if (running == 0) {
    return;
  }
  running = 0;
  const int64_t EndTime = GetTime();
  ElapsedTime += (EndTime - StartTime) * 1.e-9;
  StartTime = 0;
  startTimer.StartTime = EndTime;
  startTimer.running = 1;
}

void HighResTimer::Reset()
{
  ElapsedTime = 0;
  StartTime = 0;
  running = 0;
}

double HighResTimer::GetElapsedTime() { return ElapsedTime; }

double HighResTimer::GetCurrentElapsedTime(bool reset)
{
  if (running == 0) {
    double retVal = GetElapsedTime();
    if (reset) {
      Reset();
    }
    return (retVal);
  }
  double retVal = (GetTime() - StartTime) * 1.e-9 + ElapsedTime;
  if (reset) {
    ElapsedTime = 0;
    Start();
  }
  return (retVal);
}

void HighResTimer::AddTime(double t) { ElapsedTime += t; }

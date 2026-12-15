// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file standaloneMultiProcess.cxx
/// \author David Rohr

#include "standaloneMultiProcess.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <new>
#include <thread>

#ifdef __linux__
#include <csignal>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

struct alignas(double) GPUStandaloneMultiProcess::SharedData { // In anonymous shared memory mapped before the fork, only with multiple processes
  std::atomic<uint32_t> arrived;
  std::atomic<uint32_t> generation;
  std::atomic<int32_t> abort;                                            // Rank + 1 of the first process that failed, -1 for an exited child process found by the first one
  double* timePerEvent() { return reinterpret_cast<double*>(this + 1); } // One per process, behind the struct (multiple processes only)
};
static_assert(std::atomic<uint32_t>::is_always_lock_free && std::atomic<int32_t>::is_always_lock_free); // Required for atomics shared between processes

int32_t GPUStandaloneMultiProcess::Init(uint32_t nProcesses, const std::function<void()>& childSetup)
{
  static_assert(sizeof(SharedData) % alignof(double) == 0);
  if (nProcesses <= 1) {
    return 0;
  }
#ifdef __linux__
  void* mem = mmap(nullptr, sizeof(SharedData) + nProcesses * sizeof(double), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) {
    printf("Error allocating shared memory for multiProcess\n");
    return 1;
  }
  mShared = new (mem) SharedData{};
  mNProcesses = nProcesses;
  fflush(stdout);
  const pid_t parent = getpid();
  for (uint32_t i = 1; i < nProcesses; i++) {
    const pid_t pid = fork();
    if (pid < 0) {
      printf("Error forking process %u\n", i);
      Abort();
      return 1;
    }
    if (pid == 0) {
      mRank = i;
      mChildPids.clear();
      prctl(PR_SET_PDEATHSIG, SIGTERM); // End with the first process
      if (getppid() != parent) {        // The first process ended before prctl
        _exit(1);
      }
      if (int fd = open("/dev/null", O_WRONLY); fd >= 0) {
        dup2(fd, STDOUT_FILENO);
        close(fd);
      }
      childSetup();
      return 0;
    }
    mChildPids.emplace_back(pid);
  }
  printf("Running %u processes\n", nProcesses);
  return 0;
#else
  printf("multiProcess requires Linux\n");
  return 1;
#endif
}

void GPUStandaloneMultiProcess::Abort()
{
  int32_t expected = 0;
  mShared->abort.compare_exchange_strong(expected, (int32_t)mRank + 1);
}

bool GPUStandaloneMultiProcess::CheckChildren(uint32_t gen)
{
#ifdef __linux__
  static std::mutex childMutex; // Both parent pipeline threads can poll at the same barrier
  std::lock_guard lock(childMutex);
  for (uint32_t i = 0; i < mChildPids.size(); i++) {
    int status;
    if (mChildPids[i] >= 0 && waitpid(mChildPids[i], &status, WNOHANG) == mChildPids[i]) {
      mChildPids[i] = -1;
      const bool failed = !WIFEXITED(status) || WEXITSTATUS(status);
      if (failed) {
        mChildFailures++;
      }
      if (failed || !mFinished || mShared->generation.load() == gen) { // Only a clean exit after the final barrier is expected
        printf("Process %u exited (%s %d)\n", i + 1, WIFEXITED(status) ? "exit code" : "signal", WIFEXITED(status) ? WEXITSTATUS(status) : WTERMSIG(status));
        int32_t expected = 0;
        mShared->abort.compare_exchange_strong(expected, -1);
        return false;
      }
    }
  }
#endif
  return true;
}

bool GPUStandaloneMultiProcess::Barrier(const char* where, uint32_t threadsPerProcess)
{
  if (mNProcesses <= 1) {
    if (threadsPerProcess > 1) {
      static std::barrier threadBarrier(threadsPerProcess); // Initialized at the first call: all calls with more than one thread must use the same count
      threadBarrier.arrive_and_wait();
    }
    return true;
  }
  const uint32_t gen = mShared->generation.load();
  if (mShared->arrived.fetch_add(1) + 1 == threadsPerProcess * mNProcesses) {
    mShared->arrived.store(0);
    mShared->generation.fetch_add(1);
  } else {
    while (mShared->generation.load() == gen && mShared->abort.load() == 0 && (mRank || CheckChildren(gen))) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  if (const int32_t abort = mShared->abort.load()) {
    if (mRank == 0) {
      printf(abort > 0 ? "Multi-process barrier %s failed: process %d failed\n" : "Multi-process barrier %s failed\n", where, abort - 1);
    }
    return false;
  }
  return true;
}

std::pair<double, double> GPUStandaloneMultiProcess::Finish(int32_t& retVal, double timePerEvent)
{
  mFinished = true;
  double average = -1., maximum = -1.;
  if (mNProcesses <= 1) {
    return {average, maximum};
  }
  if (retVal) {
    Abort();
  } else {
    mShared->timePerEvent()[mRank] = timePerEvent;
    if (Barrier("Finish") && mRank == 0) {
      average = 0.;
      for (uint32_t i = 0; i < mNProcesses; i++) {
        const double time = mShared->timePerEvent()[i];
        average += time / mNProcesses;
        maximum = std::max(maximum, time);
      }
    }
  }
#ifdef __linux__
  if (mRank == 0) {
    for (uint32_t i = 0; i < mChildPids.size(); i++) {
      int status;
      if (mChildPids[i] >= 0 && waitpid(mChildPids[i], &status, 0) == mChildPids[i] && (!WIFEXITED(status) || WEXITSTATUS(status))) {
        mChildFailures++;
      }
      mChildPids[i] = -1;
    }
    if (mChildFailures) {
      printf("%d of %u child processes failed\n", mChildFailures, mNProcesses - 1);
    }
  }
#endif
  retVal = retVal || (mShared->abort.load() != 0) || mChildFailures;
  return retVal ? std::pair{-1., -1.} : std::pair{average, maximum};
}

GPUStandaloneMultiProcess::~GPUStandaloneMultiProcess()
{
#ifdef __linux__
  if (mShared && !mFinished) { // Left without Finish (error return): the barriers of the other processes fail
    Abort();
    for (const auto pid : mChildPids) {
      if (pid >= 0) {
        waitpid(pid, nullptr, 0);
      }
    }
  }
#endif
}

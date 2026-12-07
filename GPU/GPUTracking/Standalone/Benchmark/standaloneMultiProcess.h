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

/// \file standaloneMultiProcess.h
/// \author David Rohr

#ifndef STANDALONEMULTIPROCESS_H
#define STANDALONEMULTIPROCESS_H

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

// Runs the standalone benchmark in several processes (Linux only): Init forks, the processes synchronize with Barrier and exchange their time per event in Finish. With one process, Barrier synchronizes only the threads of the process (std::barrier).
// A process leaving without Finish (error return, destructor) or crashing makes the barriers of all others fail.
class GPUStandaloneMultiProcess
{
 public:
  ~GPUStandaloneMultiProcess();
  int32_t Init(uint32_t nProcesses, const std::function<void()>& childSetup); // Forks nProcesses - 1 times (nProcesses > 1), the child processes write stdout to /dev/null and call childSetup. Returns 1 on error
  uint32_t Rank() const { return mRank; }                                     // 0 for the first process
  bool Barrier(const char* where, uint32_t threadsPerProcess = 1);            // Waits for threadsPerProcess threads of every process, false if a process failed or exited: the caller ends
  std::pair<double, double> Finish(int32_t& retVal, double timePerEvent);     // Last barrier and exchange of the time per event: returns the average and maximum over the processes in the first process (< 0 otherwise or on failure); retVal is set non-zero if any process failed

 private:
  struct SharedData;
  void Abort();
  bool CheckChildren(uint32_t gen); // First process: false if a child exited during the barrier of generation gen
  SharedData* mShared = nullptr;
  uint32_t mNProcesses = 1;
  uint32_t mRank = 0;
  bool mFinished = false;
  std::vector<int32_t> mChildPids; // Of the first process, -1 once collected
  int32_t mChildFailures = 0;
};

#endif

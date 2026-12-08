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

/// \file GPUROOTDump.h
/// \author David Rohr

#ifndef GPUROOTDUMP_H
#define GPUROOTDUMP_H

#include "GPUCommonDef.h"
#if !defined(GPUCA_NO_ROOT) && !defined(GPUCA_GPUCODE)
#include "GPUROOTDumpCore.h"
#include <TTree.h>
#include <TNtuple.h>
#include <cstddef>
#include <tuple>
#include <utility>
#else
class TNtuple;
#endif

namespace o2::gpu
{
#if !defined(GPUCA_NO_ROOT) && !defined(GPUCA_GPUCODE)
template <typename... Args>
class GPUROOTDump : public GPUROOTDumpBase // Tree with one branch per type of Args
{
 public:
  template <typename... Names>
  static GPUROOTDump& get(Names... names) // return always the same instance, identified by template
  {
    static GPUROOTDump instance(names...);
    return instance;
  }
  template <typename... Names>
  static GPUROOTDump getNew(Names... names) // return new individual instance
  {
    return GPUROOTDump(names...);
  }

  void write() override { mTree->Write(); }

  void Fill(const Args&... args)
  {
    stdspinlock spinlock(GPUROOTDumpBase::mMutex);
    mObjs = std::tuple<Args...>(args...);
    mTree->Fill();
  }

 private:
  template <typename... Names>
  GPUROOTDump(Names... names) // Branch names for Args, then the tree name (a second tree name overrides the first)
  {
    static_assert(sizeof...(Names) == sizeof...(Args) + 1 || sizeof...(Names) == sizeof...(Args) + 2, "Need one name per branch and the tree name");
    const char* n[] = {names...};
    constexpr size_t N = sizeof...(Args);
    const char* lastName = n[sizeof...(Names) - 1];
    const char* nameTree = lastName ? lastName : n[N];
    stdspinlock spinlock(GPUROOTDumpBase::mMutex);
    mTree = new TTree(nameTree, nameTree);
    [&]<size_t... I>(std::index_sequence<I...>) { (mTree->Branch(n[N - 1 - I], &std::get<N - 1 - I>(mObjs)), ...); }(std::make_index_sequence<N>());
  }
  std::tuple<Args...> mObjs;
  TTree* mTree = nullptr;
};

template <>
class GPUROOTDump<TNtuple> : public GPUROOTDumpBase
{
 public:
  static GPUROOTDump<TNtuple>& get(const char* name, const char* options)
  {
    static GPUROOTDump<TNtuple> instance(name, options);
    return instance;
  }
  static GPUROOTDump<TNtuple> getNew(const char* name, const char* options)
  {
    return GPUROOTDump<TNtuple>(name, options);
  }

  void write() override { mNTuple->Write(); }

  template <typename... Args>
  void Fill(const Args&... args)
  {
    stdspinlock spinlock(GPUROOTDumpBase::mMutex);
    mNTuple->Fill(args...);
  }

 private:
  GPUROOTDump(const char* name, const char* options)
  {
    stdspinlock spinlock(GPUROOTDumpBase::mMutex);
    mNTuple = new TNtuple(name, name, options);
  }
  TNtuple* mNTuple;
};
#else
template <typename... Args>
class GPUROOTDump
{
 public:
  template <typename... Names>
  GPUd() static void Fill(Args... args)
  {
  }
  template <typename... Names>
  GPUd() static GPUROOTDump<Args...>& get(Args... args)
  {
    return GPUROOTDump<Args...>();
  }
  template <typename... Names>
  GPUd() static GPUROOTDump<Args...>& getNew(Args... args)
  {
    return GPUROOTDump<Args...>();
  }
};
#endif
} // namespace o2::gpu

#endif

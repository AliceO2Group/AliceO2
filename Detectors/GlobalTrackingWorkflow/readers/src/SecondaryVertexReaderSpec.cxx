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

/// @file   SecondaryVertexReaderSpec.cxx

#include "Framework/DeviceSpec.h"
#include "Framework/TimingInfo.h"
#include <vector>

#include "Framework/ControlService.h"
#include "Framework/ConfigParamRegistry.h"
#include "Framework/Logger.h"
#include "GlobalTrackingWorkflowReaders/SecondaryVertexReaderSpec.h"
#include "CommonUtils/NameConf.h"
#include "CommonDataFormat/RangeReference.h"
#include "ReconstructionDataFormats/V0.h"
#include "ReconstructionDataFormats/Cascade.h"
#include "ReconstructionDataFormats/Decay3Body.h"
#include "TFile.h"
#include "TTree.h"

using namespace o2::framework;

namespace o2
{
namespace vertexing
{
// read secondary vertices produces by the o2-secondary-vertexing-workflow
class SecondaryVertexReader : public o2::framework::Task
{
  using RRef = o2::dataformats::RangeReference<int, int>;
  using V0Index = o2::dataformats::V0Index;
  using V0 = o2::dataformats::V0;
  using CascadeIndex = o2::dataformats::CascadeIndex;
  using Cascade = o2::dataformats::Cascade;
  using Decay3BodyIndex = o2::dataformats::Decay3BodyIndex;
  using Decay3Body = o2::dataformats::Decay3Body;
  using PoolRejRecord = o2::dataformats::PoolRejRecord;
  using V0RejRecord = o2::dataformats::V0RejRecord;

 public:
  SecondaryVertexReader() = default;
  ~SecondaryVertexReader() override = default;
  void init(o2::framework::InitContext& ic) final;
  void run(o2::framework::ProcessingContext& pc) final;

 protected:
  void connectTree();

  bool mVerbose = false;

  std::vector<V0Index> mV0sIdx, *mV0sIdxPtr = &mV0sIdx;
  std::vector<V0> mV0s, *mV0sPtr = &mV0s;
  std::vector<RRef> mPV2V0Ref, *mPV2V0RefPtr = &mPV2V0Ref;
  std::vector<CascadeIndex> mCascsIdx, *mCascsIdxPtr = &mCascsIdx;
  std::vector<Cascade> mCascs, *mCascsPtr = &mCascs;
  std::vector<RRef> mPV2CascRef, *mPV2CascRefPtr = &mPV2CascRef;
  std::vector<Decay3BodyIndex> m3BodysIdx, *m3BodysIdxPtr = &m3BodysIdx;
  std::vector<Decay3Body> m3Bodys, *m3BodysPtr = &m3Bodys;
  std::vector<RRef> mPV23BodyRef, *mPV23BodyRefPtr = &mPV23BodyRef;
  std::vector<PoolRejRecord> mPoolRej, *mPoolRejPtr = &mPoolRej; // optional, stays empty if the branch is absent
  bool mHasPoolRej = false;
  std::vector<V0RejRecord> mV0Rej, *mV0RejPtr = &mV0Rej; // optional, stays empty if the branch is absent
  bool mHasV0Rej = false;

  std::unique_ptr<TFile> mFile;
  std::unique_ptr<TTree> mTree;
  std::string mFileName = "";
  std::string mFileNameMatches = "";
  std::string mSVertexTreeName = "o2sim";
  std::string mV0IdxBranchName = "V0sID";
  std::string mV0BranchName = "V0s";
  std::string mPVertex2V0RefBranchName = "PV2V0Refs";
  std::string mCascIdxBranchName = "CascadesID";
  std::string mCascBranchName = "Cascades";
  std::string mPVertex2CascRefBranchName = "PV2CascRefs";
  std::string m3BodyIdxBranchName = "Decays3BodyID";
  std::string m3BodyBranchName = "Decays3Body";
  std::string mPVertex23BodyRefBranchName = "PV23BodyRefs";
  std::string mPoolRejBranchName = "PoolRejections";
  std::string mV0RejBranchName = "V0Rejections";
};

void SecondaryVertexReader::init(InitContext& ic)
{
  mFileName = o2::utils::Str::concat_string(o2::utils::Str::rectifyDirectory(ic.options().get<std::string>("input-dir")),
                                            ic.options().get<std::string>("secondary-vertex-infile"));
  connectTree();
}

void SecondaryVertexReader::run(ProcessingContext& pc)
{
  long ent = pc.services().get<o2::framework::TimingInfo>().timeslice;
  // A timeframe holds no collision at all whenever the interaction rate is low enough, and
  // the tree then has no entry to read. Publish empty containers instead of reading past the
  // end and pushing branch addresses that GetEntry has not filled, so that the consumers
  // downstream still see the timeframe. (This used to be an assert, which is compiled out of
  // every production build since ENABLE_CASSERT defaults to OFF.)
  const bool noEntry = ent >= mTree->GetEntries();
  if (noEntry) {
    LOGP(warning, "No entry {} to read, tree contains {} entries, publishing empty output", ent, mTree->GetEntries());
  } else {
    mTree->GetEntry(ent);
  }
  LOGP(info, "Pushing {} V0s ({} indices), {} cascades ({} indices) and {} 3-body ({} indices ) at entry {}",
       mV0s.size(), mV0sIdx.size(), mCascs.size(), mCascsIdx.size(), m3Bodys.size(), m3BodysIdx.size(), ent);

  pc.outputs().snapshot(Output{"GLO", "V0S_IDX", 0}, mV0sIdx);
  pc.outputs().snapshot(Output{"GLO", "V0S", 0}, mV0s);
  pc.outputs().snapshot(Output{"GLO", "PVTX_V0REFS", 0}, mPV2V0Ref);
  pc.outputs().snapshot(Output{"GLO", "CASCS_IDX", 0}, mCascsIdx);
  pc.outputs().snapshot(Output{"GLO", "CASCS", 0}, mCascs);
  pc.outputs().snapshot(Output{"GLO", "PVTX_CASCREFS", 0}, mPV2CascRef);
  pc.outputs().snapshot(Output{"GLO", "DECAYS3BODY_IDX", 0}, m3BodysIdx);
  pc.outputs().snapshot(Output{"GLO", "DECAYS3BODY", 0}, m3Bodys);
  pc.outputs().snapshot(Output{"GLO", "PVTX_3BODYREFS", 0}, mPV23BodyRef);
  pc.outputs().snapshot(Output{"GLO", "SVREJPOOL", 0}, mPoolRej); // empty if the branch is absent
  pc.outputs().snapshot(Output{"GLO", "SVREJV0", 0}, mV0Rej);     // empty if the branch is absent

  if (noEntry || mTree->GetReadEntry() + pc.services().get<const o2::framework::DeviceSpec>().maxInputTimeslices >= mTree->GetEntries()) {
    pc.services().get<ControlService>().endOfStream();
    pc.services().get<ControlService>().readyToQuit(QuitRequest::Me);
  }
}

void SecondaryVertexReader::connectTree()
{
  mTree.reset(nullptr); // in case it was already loaded
  mFile.reset(TFile::Open(mFileName.c_str()));
  assert(mFile && !mFile->IsZombie());
  mTree.reset((TTree*)mFile->Get(mSVertexTreeName.c_str()));
  assert(mTree);
  assert(mTree->GetBranch(mV0IdxBranchName.c_str()));
  assert(mTree->GetBranch(mV0BranchName.c_str()));
  assert(mTree->GetBranch(mPVertex2V0RefBranchName.c_str()));
  assert(mTree->GetBranch(mCascBranchName.c_str()));
  assert(mTree->GetBranch(mCascIdxBranchName.c_str()));
  assert(mTree->GetBranch(mPVertex2CascRefBranchName.c_str()));
  assert(mTree->GetBranch(m3BodyIdxBranchName.c_str()));
  assert(mTree->GetBranch(m3BodyBranchName.c_str()));
  assert(mTree->GetBranch(mPVertex23BodyRefBranchName.c_str()));

  mTree->SetBranchAddress(mV0IdxBranchName.c_str(), &mV0sIdxPtr);
  mTree->SetBranchAddress(mV0BranchName.c_str(), &mV0sPtr);
  mTree->SetBranchAddress(mPVertex2V0RefBranchName.c_str(), &mPV2V0RefPtr);
  mTree->SetBranchAddress(mCascIdxBranchName.c_str(), &mCascsIdxPtr);
  mTree->SetBranchAddress(mCascBranchName.c_str(), &mCascsPtr);
  mTree->SetBranchAddress(mPVertex2CascRefBranchName.c_str(), &mPV2CascRefPtr);
  mTree->SetBranchAddress(m3BodyIdxBranchName.c_str(), &m3BodysIdxPtr);
  mTree->SetBranchAddress(m3BodyBranchName.c_str(), &m3BodysPtr);
  mTree->SetBranchAddress(mPVertex23BodyRefBranchName.c_str(), &mPV23BodyRefPtr);
  mHasPoolRej = mTree->GetBranch(mPoolRejBranchName.c_str()) != nullptr;
  if (mHasPoolRej) {
    mTree->SetBranchAddress(mPoolRejBranchName.c_str(), &mPoolRejPtr);
  } else {
    LOG(debug) << "Branch " << mPoolRejBranchName << " not found, will publish empty pool rejection records";
  }
  mHasV0Rej = mTree->GetBranch(mV0RejBranchName.c_str()) != nullptr;
  if (mHasV0Rej) {
    mTree->SetBranchAddress(mV0RejBranchName.c_str(), &mV0RejPtr);
  } else {
    LOG(debug) << "Branch " << mV0RejBranchName << " not found, will publish empty V0 rejection records";
  }

  LOG(info) << "Loaded " << mSVertexTreeName << " tree from " << mFileName << " with " << mTree->GetEntries() << " entries";
}

DataProcessorSpec getSecondaryVertexReaderSpec()
{
  std::vector<OutputSpec> outputs;
  outputs.emplace_back("GLO", "V0S_IDX", 0, Lifetime::Timeframe);       // found V0s indices
  outputs.emplace_back("GLO", "V0S", 0, Lifetime::Timeframe);           // found V0s
  outputs.emplace_back("GLO", "PVTX_V0REFS", 0, Lifetime::Timeframe);   // prim.vertex -> V0s refs
  outputs.emplace_back("GLO", "CASCS_IDX", 0, Lifetime::Timeframe);     // found Cascades indices
  outputs.emplace_back("GLO", "CASCS", 0, Lifetime::Timeframe);         // found Cascades
  outputs.emplace_back("GLO", "PVTX_CASCREFS", 0, Lifetime::Timeframe); // prim.vertex -> Cascades refs
  outputs.emplace_back("GLO", "DECAYS3BODY_IDX", 0, Lifetime::Timeframe); // found 3 body vertices indices
  outputs.emplace_back("GLO", "DECAYS3BODY", 0, Lifetime::Timeframe);   // found 3 body Decays
  outputs.emplace_back("GLO", "PVTX_3BODYREFS", 0, Lifetime::Timeframe); // prim.vertex -> 3 body Decays refs
  outputs.emplace_back("GLO", "SVREJPOOL", 0, Lifetime::Timeframe);      // track pool rejection records
  outputs.emplace_back("GLO", "SVREJV0", 0, Lifetime::Timeframe);        // V0 pairs rejection records

  return DataProcessorSpec{
    "secondary-vertex-reader",
    Inputs{},
    outputs,
    AlgorithmSpec{adaptFromTask<SecondaryVertexReader>()},
    Options{
      {"secondary-vertex-infile", VariantType::String, "o2_secondary_vertex.root", {"Name of the input secondary vertex file"}},
      {"input-dir", VariantType::String, "none", {"Input directory"}}}};
}

} // namespace vertexing
} // namespace o2

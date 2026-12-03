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

#ifndef ALICEO2_NBODY_INDEX_H
#define ALICEO2_NBODY_INDEX_H

#include "ReconstructionDataFormats/VtxTrackIndex.h"
#include <unordered_map>
#include <vector>
#include <utility>

namespace o2::dataformats
{

template <int N>
class DecayNBodyIndex
{
 public:
  using GIndex = o2::dataformats::VtxTrackIndex;
  DecayNBodyIndex() = default;
  DecayNBodyIndex(int v, const std::array<GIndex, N>& arr) : mVertexID(v), mProngIDs(arr) {}
  DecayNBodyIndex(int v, std::initializer_list<GIndex> l) : mVertexID(v)
  {
    assert(l.size() == N);
    int i = 0;
    for (auto e : l) {
      mProngIDs[i++] = e;
    }
  }
  GIndex getProngID(int i) const { return mProngIDs[i]; }
  void setProngID(int i, GIndex gid) { mProngIDs[i] = gid; }
  int getVertexID() const { return mVertexID; }
  void setVertexID(int id) { mVertexID = id; }
  uint8_t getBits() const { return mBits; }
  bool testBit(int i) const { return (mBits & (0x1 << i)) != 0; }
  void setBit(int i) { mBits |= (0x1 << i); }
  void resetBit(int i) { mBits &= ~(0x1 << i); }

  const std::array<GIndex, N>& getProngs() const { return mProngIDs; }
  static constexpr int getNProngs() { return N; }

 protected:
  int mVertexID = -1;                // id of parent vertex
  std::array<GIndex, N> mProngIDs{}; // global IDs of prongs
  uint8_t mBits = 0;                 // user defined bits

  ClassDefNV(DecayNBodyIndex, 2);
};

class V0Index : public DecayNBodyIndex<2>
{
 public:
  enum V0Type : uint8_t {
    kStandaloneV0 = 0,
    kPhotonOnly,
    kCollinear,
  };
  using DecayNBodyIndex<2>::DecayNBodyIndex;
  V0Index(int v, GIndex p, GIndex n) : DecayNBodyIndex<2>(v, {p, n}) {}
  bool isStandaloneV0() const { return testBit(kStandaloneV0); }
  bool isPhotonOnly() const { return testBit(kPhotonOnly); }
  bool isCollinear() const { return testBit(kCollinear); }
  void setStandaloneV0() { setBit(kStandaloneV0); }
  void setPhotonOnly() { setBit(kPhotonOnly); }
  void setCollinear() { setBit(kCollinear); }
  ClassDefNV(V0Index, 1);
};

class Decay3BodyIndex : public DecayNBodyIndex<3>
{
 public:
  using DecayNBodyIndex<3>::DecayNBodyIndex;
  Decay3BodyIndex(int v, GIndex p0, GIndex p1, GIndex p2) : DecayNBodyIndex<3>(v, {p0, p1, p2}) {}
  ClassDefNV(Decay3BodyIndex, 1);
};

class CascadeIndex
{
 public:
  using GIndex = o2::dataformats::VtxTrackIndex;
  CascadeIndex() = default;
  CascadeIndex(int v, int v0id, GIndex bachelorID) : mVertexID(v), mV0ID(v0id), mBach(bachelorID) {}

  GIndex getBachelorID() const { return mBach; }
  void setBachelorID(GIndex gid) { mBach = gid; }

  int getV0ID() const { return mV0ID; }
  void setV0ID(int vid) { mV0ID = vid; }

  int getVertexID() const { return mVertexID; }
  void setVertexID(int id) { mVertexID = id; }

 protected:
  int mVertexID = -1;
  int mV0ID = -1;
  GIndex mBach{};

  ClassDefNV(CascadeIndex, 1);
};

// record of the reasons (bit pattern, see SVertexer::PoolRejection) for a track not entering the SVertexer V0 pools for the given vertex
struct PoolRejRecord {
  o2::dataformats::GlobalTrackID gid{}; // track GID (raw, with flags)
  int vtID = 0;                         // primary vertex ID for which the track was considered
  uint16_t rej = 0;                     // rejection bits

  // key of the rejection map: (vertexID << 32) | GlobalTrackID.getRaw()
  static uint64_t getPoolRejectionKey(o2::dataformats::GlobalTrackID gid, int iv)
  {
    return (uint64_t(iv) << 32) | uint64_t(gid.getRaw());
  }

  // inverse of getPoolRejectionKey: returns the track GID and the vertex ID
  static std::pair<o2::dataformats::GlobalTrackID, int> rejectionKey2GidIv(uint64_t k)
  {
    o2::dataformats::GlobalTrackID gid;
    gid.setRaw(static_cast<o2::dataformats::GlobalTrackID::Base_t>(k & 0xffffffff));
    return {gid, int(k >> 32)};
  }

  static std::unordered_map<uint64_t, uint16_t> vector2map(const std::vector<o2::dataformats::PoolRejRecord>& v);
  ClassDefNV(PoolRejRecord, 1);
};

// record of the reasons (bit pattern, see SVertexer::V0Rejection) for the rejection of a pos/neg track pair in SVertexer::checkV0,
// filled only in MC and only for the pairs whose prongs have MC labels of consecutive track IDs (same event and source), i.e. likely daughters of the same particle
struct V0RejRecord {
  o2::dataformats::GlobalTrackID gidP{}; // positive prong GID (raw, with flags)
  o2::dataformats::GlobalTrackID gidN{}; // negative prong GID (raw, with flags)
  uint32_t rej = 0;                      // rejection bits

  // key of the rejection map: (gidN.getRaw() << 32) | gidP.getRaw()
  static uint64_t getV0RejectionKey(o2::dataformats::GlobalTrackID gidP, o2::dataformats::GlobalTrackID gidN)
  {
    return (uint64_t(gidN.getRaw()) << 32) | uint64_t(gidP.getRaw());
  }

  // inverse of getV0RejectionKey: returns the GIDs of the positive and negative prongs
  static std::pair<o2::dataformats::GlobalTrackID, o2::dataformats::GlobalTrackID> rejectionKey2GidPN(uint64_t k)
  {
    o2::dataformats::GlobalTrackID gidP, gidN;
    gidP.setRaw(static_cast<o2::dataformats::GlobalTrackID::Base_t>(k & 0xffffffff));
    gidN.setRaw(static_cast<o2::dataformats::GlobalTrackID::Base_t>(k >> 32));
    return {gidP, gidN};
  }

  static std::unordered_map<uint64_t, uint32_t> vector2map(const std::vector<o2::dataformats::V0RejRecord>& v);
  ClassDefNV(V0RejRecord, 1);
};

} // namespace o2::dataformats

#endif

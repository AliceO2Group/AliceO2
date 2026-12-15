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

/// \file   CTFCoder.h
/// \author ruben.shahoyan@cern.ch
/// \brief class for entropy encoding/decoding of ZDC data

#ifndef O2_ZDC_CTFCODER_H
#define O2_ZDC_CTFCODER_H

#include <algorithm>
#include <iterator>
#include <string>
#include <array>
#include "DataFormatsZDC/CTF.h"
#include "DetectorsCommonDataFormats/DetID.h"
#include "DetectorsBase/CTFCoderBase.h"
#include "ZDCReconstruction/CTFHelper.h"

class TTree;

namespace o2
{
namespace zdc
{

class CTFCoder final : public o2::ctf::CTFCoderBase
{
 public:
  CTFCoder(o2::ctf::CTFCoderBase::OpType op, const std::string& ctfdictOpt = "none") : o2::ctf::CTFCoderBase(op, CTF::getNBlocks(), o2::detectors::DetID::ZDC, 1.f, ctfdictOpt) {}
  ~CTFCoder() final = default;

  /// entropy-encode data to buffer with CTF
  template <typename VEC>
  o2::ctf::CTFIOSize encode(VEC& buff, const gsl::span<const BCData>& trgData, const gsl::span<const ChannelData>& chanData, const gsl::span<const OrbitData>& pedData);

  /// entropy decode data from buffer with CTF
  template <typename VTRG, typename VCHAN, typename VPED>
  o2::ctf::CTFIOSize decode(const CTF::base& ec, VTRG& trigVec, VCHAN& chanVec, VPED& pedVec);

  void createCoders(const std::vector<char>& bufVec, o2::ctf::CTFCoderBase::OpType op) final;

  void setBCShiftOrbits(long v) { mBCShiftOrbits = v; }
  auto getBCShiftOrbits() const { return mBCShiftOrbits; }

 private:
  template <typename VEC>
  o2::ctf::CTFIOSize encode_impl(VEC& buff, const gsl::span<const BCData>& trgData, const gsl::span<const ChannelData>& chanData, const gsl::span<const OrbitData>& pedData);
  void appendToTree(TTree& tree, CTF& ec);
  void readFromTree(TTree& tree, int entry, std::vector<BCData>& trigVec, std::vector<ChannelData>& chanVec, std::vector<OrbitData>& pedVec);
  std::vector<BCData> mTrgDataFilt;
  std::vector<ChannelData> mChanDataFilt;
  std::vector<OrbitData> mPedDataFilt;
  int64_t mBCShiftOrbits = 0; // integer orbit shift (in BCs) corresponding to mBCShift. Since BCs 0 and 3563 should not be changed, this value will be used for them
};

/// decode entropy-encoded clusters to standard compact clusters
template <typename VTRG, typename VCHAN, typename VPED>
o2::ctf::CTFIOSize CTFCoder::decode(const CTF::base& ec, VTRG& trigVec, VCHAN& chanVec, VPED& pedVec)
{
  auto header = ec.getHeader();
  checkDictVersion(static_cast<const o2::ctf::CTFDictHeader&>(header));
  ec.print(getPrefix(), mVerbosity);
  std::vector<int16_t> bcIncTrig, scalerInc;
  std::vector<int32_t> orbitIncTrig, orbitIncEOD;
  std::vector<uint16_t> moduleTrig, nchanTrig, chanData, pedData, triggersHL, channelsHL;
  std::vector<uint8_t> extTriggers, chanID;

  o2::ctf::CTFIOSize iosize;
#define DECODEZDC(part, slot) ec.decode(part, int(slot), mCoders[int(slot)])
  // clang-format off
  iosize += DECODEZDC(bcIncTrig,      CTF::BLC_bcIncTrig);
  iosize += DECODEZDC(orbitIncTrig,   CTF::BLC_orbitIncTrig);
  iosize += DECODEZDC(moduleTrig,     CTF::BLC_moduleTrig);
  iosize += DECODEZDC(channelsHL,     CTF::BLC_channelsHL);
  iosize += DECODEZDC(triggersHL,     CTF::BLC_triggersHL);
  iosize += DECODEZDC(extTriggers,    CTF::BLC_extTriggers);
  iosize += DECODEZDC(nchanTrig,      CTF::BLC_nchanTrig);
  //
  iosize += DECODEZDC(chanID,         CTF::BLC_chanID);
  iosize += DECODEZDC(chanData,       CTF::BLC_chanData);
  //
  iosize += DECODEZDC(orbitIncEOD,    CTF::BLC_orbitIncEOD);
  iosize += DECODEZDC(pedData,        CTF::BLC_pedData);
  iosize += DECODEZDC(scalerInc,      CTF::BLC_sclInc);
  // clang-format on
  //
  trigVec.clear();
  chanVec.clear();
  pedVec.clear();
  trigVec.reserve(header.nTriggers);
  chanVec.reserve(header.nChannels);
  pedVec.reserve(header.nEOData);

  // triggers and channels
  uint32_t firstEntry = 0;
  o2::InteractionRecord ir(header.firstBC, header.firstOrbit);
  auto chanDataIt = chanData.begin();
  auto chanIdIt = chanID.begin();
  auto modTrigIt = moduleTrig.begin();
  auto pedValIt = pedData.begin();
  auto sclIncIt = scalerInc.begin();
  auto channelsHLIt = channelsHL.begin();
  auto triggersHLIt = triggersHL.begin();
  auto scalers = header.firstScaler;
  bool checkIROK = (mBCShift == 0); // need to check if CTP offset correction does not make the local time negative ?
  for (uint32_t itrig = 0; itrig < header.nTriggers; itrig++) {
    // restore TrigRecord
    if (orbitIncTrig[itrig]) {  // non-0 increment => new orbit
      ir.bc = bcIncTrig[itrig]; // bcInc has absolute meaning
      ir.orbit += orbitIncTrig[itrig];
    } else {
      ir.bc += bcIncTrig[itrig];
    }
    long bcshift = 0;
    if (mBCShift) {
      bcshift = (ir.bc == 0 || ir.bc == o2::constants::lhc::LHCMaxBunches - 1) ? mBCShiftOrbits : mBCShift; // we should never touch the BC of BC=0 or 3563
    }
    if (checkIROK || canApplyBCShift(ir, bcshift)) { // correction will be ok
      checkIROK = true;
    } else { // correction would make IR prior to mFirstTFOrbit, skip
      chanDataIt += NTimeBinsPerBC * nchanTrig[itrig];
      chanIdIt += nchanTrig[itrig];
      channelsHLIt += 2;
      triggersHLIt += 2;
      continue;
    }
    auto firstChanEntry = chanVec.size();
    for (uint16_t ic = 0; ic < nchanTrig[itrig]; ic++) {
      auto& chan = chanVec.emplace_back();
      chan.id = *chanIdIt++;
      std::copy_n(chanDataIt, NTimeBinsPerBC, chan.data.begin());
      chanDataIt += NTimeBinsPerBC;
    }
    uint32_t chHL = (uint32_t(*channelsHLIt++) << 16) + *channelsHLIt++;
    uint32_t trHL = (uint32_t(*triggersHLIt++) << 16) + *triggersHLIt++;

    auto& bcTrig = trigVec.emplace_back(firstChanEntry, chanVec.size() - firstChanEntry, ir - bcshift, chHL, trHL, extTriggers[itrig]);
    std::copy_n(modTrigIt, NModules, bcTrig.moduleTriggers.begin());
    modTrigIt += NModules;
  }

  // pedestal data
  ir = {o2::constants::lhc::LHCMaxBunches - 1, header.firstOrbitEOData};
  for (uint32_t ip = 0; ip < header.nEOData; ip++) {
    ir.orbit += orbitIncEOD[ip];
    long bcshift = 0;
    if (mBCShift) {
      bcshift = (ir.bc == 0 || ir.bc == o2::constants::lhc::LHCMaxBunches - 1) ? mBCShiftOrbits : mBCShift; // we should never touch the BC of BC=0 or 3563
    }
    if (checkIROK || canApplyBCShift(ir, bcshift)) { // correction will be ok
      checkIROK = true;
    } else { // correction would make IR prior to mFirstTFOrbit, skip
      sclIncIt += NChannels;
      pedValIt += NChannels;
      continue;
    }
    for (uint32_t ic = 0; ic < NChannels; ic++) {
      scalers[ic] += *sclIncIt++; // increment scaler
    }
    auto& ped = pedVec.emplace_back(OrbitData{ir - bcshift, {}, scalers});
    std::copy_n(pedValIt, NChannels, ped.data.begin());
    pedValIt += NChannels;
  }
  // make sure whole data was used
  assert(chanDataIt == chanData.end());
  assert(chanIdIt == chanID.end());
  assert(modTrigIt == moduleTrig.end());
  assert(pedValIt == pedData.end());
  assert(channelsHLIt == channelsHL.end());
  assert(triggersHLIt == triggersHL.end());
  assert(sclIncIt == scalerInc.end());
  iosize.rawIn = sizeof(BCData) * trigVec.size() + sizeof(ChannelData) * chanVec.size() + sizeof(OrbitData) * pedVec.size();
  return iosize;
}

} // namespace zdc
} // namespace o2

#endif // O2_ZDC_CTFCODER_H

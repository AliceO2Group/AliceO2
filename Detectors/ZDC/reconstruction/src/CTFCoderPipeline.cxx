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

/// \file   CTFCoderPipeline.cxx
/// \brief  Entropy encoding pipeline of the CTFCoder: definition of the encode member templates, instantiated explicitly for the buffer types in use, in a file of its own such that the entropy coder is compiled only once per detector and in parallel to CTFCoder.cxx

#include "ZDCReconstruction/CTFCoder.h"
#include <memory_resource>

namespace o2::zdc
{
/// entropy-encode clusters to buffer with CTF
template <typename VEC>
o2::ctf::CTFIOSize CTFCoder::encode(VEC& buff, const gsl::span<const BCData>& trigData, const gsl::span<const ChannelData>& chanData, const gsl::span<const OrbitData>& pedData)
{
  if (mIRFrameSelector.isSet()) { // preselect data
    std::unordered_map<uint32_t, int> orbitSaved;
    mTrgDataFilt.clear();
    mChanDataFilt.clear();
    mPedDataFilt.clear();
    for (const auto& trig : trigData) {
      if (mIRFrameSelector.check(trig.ir) >= 0) {
        mTrgDataFilt.push_back(trig);
        auto chanIt = chanData.begin() + trig.ref.getFirstEntry();
        auto& trigC = mTrgDataFilt.back();
        trigC.ref.set((int)mChanDataFilt.size(), trig.ref.getEntries());
        std::copy(chanIt, chanIt + trig.ref.getEntries(), std::back_inserter(mChanDataFilt));
        orbitSaved[trig.ir.orbit]++;
      }
    }
    // collect saved orbits data
    for (const auto& ped : pedData) {
      if (orbitSaved.find(ped.ir.orbit) != orbitSaved.end()) {
        mPedDataFilt.push_back(ped);
      }
    }
    return encode_impl(buff, mTrgDataFilt, mChanDataFilt, mPedDataFilt);
  }
  return encode_impl(buff, trigData, chanData, pedData);
}

template <typename VEC>
o2::ctf::CTFIOSize CTFCoder::encode_impl(VEC& buff, const gsl::span<const BCData>& trigData, const gsl::span<const ChannelData>& chanData, const gsl::span<const OrbitData>& pedData)
{
  using MD = o2::ctf::Metadata::OptStore;
  // what to do which each field: see o2::ctd::Metadata explanation
  constexpr MD optField[CTF::getNBlocks()] = {
    MD::EENCODE_OR_PACK, // _bcIncTrig
    MD::EENCODE_OR_PACK, // _orbitIncTrig,
    MD::EENCODE_OR_PACK, // _moduleTrig,
    MD::EENCODE_OR_PACK, // _channelsHL,
    MD::EENCODE_OR_PACK, // _triggersHL,
    MD::EENCODE_OR_PACK, // _extTriggers,
    MD::EENCODE_OR_PACK, // _nchanTrig,
    //
    MD::EENCODE_OR_PACK, // _chanID,
    MD::EENCODE_OR_PACK, // _chanData,
    //
    MD::EENCODE_OR_PACK, // _orbitIncEOD,
    MD::EENCODE_OR_PACK, // _pedData
    MD::EENCODE_OR_PACK, // _sclInc
  };

  CTFHelper helper(trigData, chanData, pedData);

  // book output size with some margin
  auto szIni = sizeof(CTFHeader) + helper.getSize() * 2. / 3; // will be autoexpanded if needed
  buff.resize(szIni);

  auto ec = CTF::create(buff);
  using ECB = CTF::base;

  ec->setHeader(helper.createHeader());
  assignDictVersion(static_cast<o2::ctf::CTFDictHeader&>(ec->getHeader()));
  ec->setANSHeader(mANSVersion);
  // at every encoding the buffer might be autoexpanded, so we don't work with fixed pointer ec
  o2::ctf::CTFIOSize iosize;
#define ENCODEZDC(beg, end, slot, bits) CTF::get(buff.data())->encode(beg, end, int(slot), bits, optField[int(slot)], &buff, mCoders[int(slot)], getMemMarginFactor());
  // clang-format off
  iosize += ENCODEZDC(helper.begin_bcIncTrig(),    helper.end_bcIncTrig(),     CTF::BLC_bcIncTrig,    0);
  iosize += ENCODEZDC(helper.begin_orbitIncTrig(), helper.end_orbitIncTrig(),  CTF::BLC_orbitIncTrig, 0);
  iosize += ENCODEZDC(helper.begin_moduleTrig(),   helper.end_moduleTrig(),    CTF::BLC_moduleTrig,   0);
  iosize += ENCODEZDC(helper.begin_channelsHL(),   helper.end_channelsHL(),    CTF::BLC_channelsHL,   0);
  iosize += ENCODEZDC(helper.begin_triggersHL(),   helper.end_triggersHL(),    CTF::BLC_triggersHL,   0);
  iosize += ENCODEZDC(helper.begin_extTriggers(),  helper.end_extTriggers(),   CTF::BLC_extTriggers,  0);
  iosize += ENCODEZDC(helper.begin_nchanTrig(),    helper.end_nchanTrig(),     CTF::BLC_nchanTrig,    0);
  //
  iosize += ENCODEZDC(helper.begin_chanID(),       helper.end_chanID(),        CTF::BLC_chanID,       0);
  iosize += ENCODEZDC(helper.begin_chanData(),     helper.end_chanData(),      CTF::BLC_chanData,     0);
  //
  iosize += ENCODEZDC(helper.begin_orbitIncEOD(),  helper.end_orbitIncEOD(),   CTF::BLC_orbitIncEOD,  0);
  iosize += ENCODEZDC(helper.begin_pedData(),      helper.end_pedData(),       CTF::BLC_pedData,      0);
  iosize += ENCODEZDC(helper.begin_sclInc(),       helper.end_sclInc(),        CTF::BLC_sclInc,       0);

  // clang-format on
  CTF::get(buff.data())->print(getPrefix(), mVerbosity);
  finaliseCTFOutput<CTF>(buff);
  iosize.rawIn = sizeof(BCData) * trigData.size() + sizeof(ChannelData) * chanData.size() + sizeof(OrbitData) * pedData.size();
  return iosize;
}

template o2::ctf::CTFIOSize CTFCoder::encode<std::vector<o2::ctf::BufferType>>(std::vector<o2::ctf::BufferType>& buff, const gsl::span<const BCData>& trigData, const gsl::span<const ChannelData>& chanData, const gsl::span<const OrbitData>& pedData);
template o2::ctf::CTFIOSize CTFCoder::encode<std::pmr::vector<o2::ctf::BufferType>>(std::pmr::vector<o2::ctf::BufferType>& buff, const gsl::span<const BCData>& trigData, const gsl::span<const ChannelData>& chanData, const gsl::span<const OrbitData>& pedData);
} // namespace o2::zdc

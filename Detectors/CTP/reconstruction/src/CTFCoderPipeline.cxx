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

#include "CTPReconstruction/CTFCoder.h"
#include <memory_resource>

namespace o2::ctp
{
/// entropy-encode clusters to buffer with CTF
template <typename VEC>
o2::ctf::CTFIOSize CTFCoder::encode(VEC& buff, const gsl::span<const CTPDigit>& data, const LumiInfo& lumi)
{
  if (mIRFrameSelector.isSet()) { // preselect data
    mDataFilt.clear();
    for (const auto& trig : data) {
      if (mIRFrameSelector.check(trig.intRecord) >= 0) {
        mDataFilt.push_back(trig);
      }
    }
    return encode_impl(buff, mDataFilt, lumi);
  }
  return encode_impl(buff, data, lumi);
}

template <typename VEC>
o2::ctf::CTFIOSize CTFCoder::encode_impl(VEC& buff, const gsl::span<const CTPDigit>& data, const LumiInfo& lumi)
{
  using MD = o2::ctf::Metadata::OptStore;
  // what to do which each field: see o2::ctd::Metadata explanation
  constexpr MD optField[CTF::getNBlocks()] = {
    MD::EENCODE_OR_PACK, // BLC_bcIncTrig
    MD::EENCODE_OR_PACK, // BLC_orbitIncTrig
    MD::EENCODE_OR_PACK, // BLC_bytesInput
    MD::EENCODE_OR_PACK, // BLC_bytesClass
  };

  CTFHelper helper(data);

  // book output size with some margin
  auto szIni = sizeof(CTFHeader) + helper.getSize() * 2. / 3; // will be autoexpanded if needed
  buff.resize(szIni);

  auto ec = CTF::create(buff);
  using ECB = CTF::base;

  ec->setHeader(helper.createHeader(lumi));
  assignDictVersion(static_cast<o2::ctf::CTFDictHeader&>(ec->getHeader()));
  ec->setANSHeader(mANSVersion);
  // at every encoding the buffer might be autoexpanded, so we don't work with fixed pointer ec
  o2::ctf::CTFIOSize iosize;
#define ENCODECTP(beg, end, slot, bits) CTF::get(buff.data())->encode(beg, end, int(slot), bits, optField[int(slot)], &buff, mCoders[int(slot)], getMemMarginFactor());
  // clang-format off
  iosize += ENCODECTP(helper.begin_bcIncTrig(),    helper.end_bcIncTrig(),     CTF::BLC_bcIncTrig,    0);
  iosize += ENCODECTP(helper.begin_orbitIncTrig(), helper.end_orbitIncTrig(),  CTF::BLC_orbitIncTrig, 0);
  iosize += ENCODECTP(helper.begin_bytesInput(),  helper.end_bytesInput(),     CTF::BLC_bytesInput,   0);
  iosize += ENCODECTP(helper.begin_bytesClass(),  helper.end_bytesClass(),     CTF::BLC_bytesClass,   0);
  // clang-format on
  CTF::get(buff.data())->print(getPrefix(), mVerbosity);
  finaliseCTFOutput<CTF>(buff);
  iosize.rawIn = data.size() * sizeof(CTPDigit);
  return iosize;
}

template o2::ctf::CTFIOSize CTFCoder::encode<std::vector<o2::ctf::BufferType>>(std::vector<o2::ctf::BufferType>& buff, const gsl::span<const CTPDigit>& data, const LumiInfo& lumi);
template o2::ctf::CTFIOSize CTFCoder::encode<std::pmr::vector<o2::ctf::BufferType>>(std::pmr::vector<o2::ctf::BufferType>& buff, const gsl::span<const CTPDigit>& data, const LumiInfo& lumi);
} // namespace o2::ctp

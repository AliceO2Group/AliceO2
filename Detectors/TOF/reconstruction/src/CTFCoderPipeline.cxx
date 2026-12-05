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

#include "TOFReconstruction/CTFCoder.h"
#include <memory_resource>

namespace o2::tof
{
///___________________________________________________________________________________
/// entropy-encode digits to buffer with CTF
template <typename VEC>
o2::ctf::CTFIOSize CTFCoder::encode(VEC& buff, const gsl::span<const ReadoutWindowData>& rofRecVec, const gsl::span<const Digit>& cdigVec, const gsl::span<const uint8_t>& pattVec)
{
  using MD = o2::ctf::Metadata::OptStore;
  // what to do which each field: see o2::ctd::Metadata explanation
  constexpr MD optField[CTF::getNBlocks()] = {
    MD::EENCODE_OR_PACK, // BLCbcIncROF
    MD::EENCODE_OR_PACK, // BLCorbitIncROF
    MD::EENCODE_OR_PACK, // BLCndigROF
    MD::EENCODE_OR_PACK, // BLCndiaROF
    MD::EENCODE_OR_PACK, // BLCndiaCrate
    MD::EENCODE_OR_PACK, // BLCtimeFrameInc
    MD::EENCODE_OR_PACK, // BLCtimeTDCInc
    MD::EENCODE_OR_PACK, // BLCstripID
    MD::EENCODE_OR_PACK, // BLCchanInStrip
    MD::EENCODE_OR_PACK, // BLCtot
    MD::EENCODE_OR_PACK, // BLCpattMap
  };
  CompressedInfos cc;
  compress(cc, rofRecVec, cdigVec, pattVec);
  // book output size with some margin
  auto szIni = estimateCompressedSize(cc);
  buff.resize(szIni);

  auto ec = CTF::create(buff);
  using ECB = CTF::base;

  ec->setHeader(cc.header);
  assignDictVersion(static_cast<o2::ctf::CTFDictHeader&>(ec->getHeader()));
  ec->setANSHeader(mANSVersion);
  // at every encoding the buffer might be autoexpanded, so we don't work with fixed pointer ec
  o2::ctf::CTFIOSize iosize;
#define ENCODETOF(part, slot, bits) CTF::get(buff.data())->encode(part, int(slot), bits, optField[int(slot)], &buff, mCoders[int(slot)], getMemMarginFactor());
  // clang-format off
  iosize += ENCODETOF(cc.bcIncROF,     CTF::BLCbcIncROF,     0);
  iosize += ENCODETOF(cc.orbitIncROF,  CTF::BLCorbitIncROF,  0);
  iosize += ENCODETOF(cc.ndigROF,      CTF::BLCndigROF,      0);
  iosize += ENCODETOF(cc.ndiaROF,      CTF::BLCndiaROF,      0);
  iosize += ENCODETOF(cc.ndiaCrate,    CTF::BLCndiaCrate,    0);
  iosize += ENCODETOF(cc.timeFrameInc, CTF::BLCtimeFrameInc, 0);
  iosize += ENCODETOF(cc.timeTDCInc,   CTF::BLCtimeTDCInc,   0);
  iosize += ENCODETOF(cc.stripID,      CTF::BLCstripID,      0);
  iosize += ENCODETOF(cc.chanInStrip,  CTF::BLCchanInStrip,  0);
  iosize += ENCODETOF(cc.tot,          CTF::BLCtot,          0);
  iosize += ENCODETOF(cc.pattMap,      CTF::BLCpattMap,      0);
  // clang-format on
  CTF::get(buff.data())->print(getPrefix(), mVerbosity);
  finaliseCTFOutput<CTF>(buff);
  iosize.rawIn = sizeof(ReadoutWindowData) * rofRecVec.size() + sizeof(Digit) * cdigVec.size() + sizeof(uint8_t) * pattVec.size();
  return iosize;
}

template o2::ctf::CTFIOSize CTFCoder::encode<std::vector<o2::ctf::BufferType>>(std::vector<o2::ctf::BufferType>& buff, const gsl::span<const ReadoutWindowData>& rofRecVec, const gsl::span<const Digit>& cdigVec, const gsl::span<const uint8_t>& pattVec);
template o2::ctf::CTFIOSize CTFCoder::encode<std::pmr::vector<o2::ctf::BufferType>>(std::pmr::vector<o2::ctf::BufferType>& buff, const gsl::span<const ReadoutWindowData>& rofRecVec, const gsl::span<const Digit>& cdigVec, const gsl::span<const uint8_t>& pattVec);
} // namespace o2::tof

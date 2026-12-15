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

#include "FDDReconstruction/CTFCoder.h"
#include <memory_resource>

namespace o2::fdd
{
/// entropy-encode clusters to buffer with CTF
template <typename VEC>
o2::ctf::CTFIOSize CTFCoder::encode(VEC& buff, const gsl::span<const Digit>& digitVec, const gsl::span<const ChannelData>& channelVec)
{
  using MD = o2::ctf::Metadata::OptStore;
  // what to do which each field: see o2::ctd::Metadata explanation
  constexpr MD optField[CTF::getNBlocks()] = {
    MD::EENCODE_OR_PACK, // BLC_trigger
    MD::EENCODE_OR_PACK, // BLC_bcInc
    MD::EENCODE_OR_PACK, // BLC_orbitInc
    MD::EENCODE_OR_PACK, // BLC_nChan

    MD::EENCODE_OR_PACK, // BLC_idChan
    MD::EENCODE_OR_PACK, // BLC_time
    MD::EENCODE_OR_PACK, // BLC_charge
    MD::EENCODE_OR_PACK  // BLC_feeBits
  };
  CompressedDigits cd;
  if (mExtHeader.isValidDictTimeStamp()) {
    if (mExtHeader.minorVersion == 0 && mExtHeader.majorVersion == 1) {
      compress<1, 0>(cd, digitVec, channelVec);
    } else {
      compress<1, 1>(cd, digitVec, channelVec);
    }
  } else {
    compress<1, 1>(cd, digitVec, channelVec);
  }
  // book output size with some margin
  auto szIni = estimateCompressedSize(cd);
  buff.resize(szIni);

  auto ec = CTF::create(buff);
  using ECB = CTF::base;

  ec->setHeader(cd.header);
  assignDictVersion(static_cast<o2::ctf::CTFDictHeader&>(ec->getHeader()));

  ec->setANSHeader(mANSVersion);
  // at every encoding the buffer might be autoexpanded, so we don't work with fixed pointer ec
  o2::ctf::CTFIOSize iosize;
#define ENCODEFDD(part, slot, bits) CTF::get(buff.data())->encode(part, int(slot), bits, optField[int(slot)], &buff, mCoders[int(slot)], getMemMarginFactor());
  // clang-format off
  iosize += ENCODEFDD(cd.trigger,   CTF::BLC_trigger,  0);
  iosize += ENCODEFDD(cd.bcInc,     CTF::BLC_bcInc,    0);
  iosize += ENCODEFDD(cd.orbitInc,  CTF::BLC_orbitInc, 0);
  iosize += ENCODEFDD(cd.nChan,     CTF::BLC_nChan,    0);

  iosize += ENCODEFDD(cd.idChan ,   CTF::BLC_idChan,   0);
  iosize += ENCODEFDD(cd.time,      CTF::BLC_time,     0);
  iosize += ENCODEFDD(cd.charge,    CTF::BLC_charge,   0);
  iosize += ENCODEFDD(cd.feeBits,   CTF::BLC_feeBits,  0);
  // clang-format on
  CTF::get(buff.data())->print(getPrefix(), mVerbosity);
  finaliseCTFOutput<CTF>(buff);
  iosize.rawIn = sizeof(Digit) * digitVec.size() + sizeof(ChannelData) * channelVec.size();
  return iosize;
}

template o2::ctf::CTFIOSize CTFCoder::encode<std::vector<o2::ctf::BufferType>>(std::vector<o2::ctf::BufferType>& buff, const gsl::span<const Digit>& digitVec, const gsl::span<const ChannelData>& channelVec);
template o2::ctf::CTFIOSize CTFCoder::encode<std::pmr::vector<o2::ctf::BufferType>>(std::pmr::vector<o2::ctf::BufferType>& buff, const gsl::span<const Digit>& digitVec, const gsl::span<const ChannelData>& channelVec);
} // namespace o2::fdd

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

#include "ITSMFTReconstruction/CTFCoder.h"
#include <memory_resource>

namespace o2::itsmft
{
/// entropy-encode clusters to buffer with CTF
template <int N>
template <typename VEC>
o2::ctf::CTFIOSize CTFCoder<N>::encode(VEC& buff, const gsl::span<const ROFRecord>& rofRecVec, const gsl::span<const CompClusterExt>& cclusVec,
                                       const gsl::span<const unsigned char>& pattVec, const LookUp& clPattLookup, int layer)
{
  using MD = o2::ctf::Metadata::OptStore;
  const auto& par = DPLAlpideParam<N>::Instance();
  int strobeLength = mDoStaggering ? par.roFrameLayerLengthInBC[layer] : par.roFrameLengthInBC;
  // what to do which each field: see o2::ctd::Metadata explanation
  constexpr MD optField[CTF::getNBlocks()] = {
    MD::EENCODE_OR_PACK, // BLCfirstChipROF
    MD::EENCODE_OR_PACK, // BLCbcIncROF
    MD::EENCODE_OR_PACK, // BLCorbitIncROF
    MD::EENCODE_OR_PACK, // BLCnclusROF
    MD::EENCODE_OR_PACK, // BLCchipInc
    MD::EENCODE_OR_PACK, // BLCchipMul
    MD::EENCODE_OR_PACK, // BLCrow
    MD::EENCODE_OR_PACK, // BLCcolInc
    MD::EENCODE_OR_PACK, // BLCpattID
    MD::EENCODE_OR_PACK  // BLCpattMap
  };
  CompressedClusters compCl;
  compress(compCl, rofRecVec, cclusVec, pattVec, clPattLookup, strobeLength);
  compCl.header.maxStreams = mDoStaggering ? par.getNLayers() : 1;
  compCl.header.streamID = mDoStaggering ? layer : 0;
  // book output size with some margin
  auto szIni = estimateCompressedSize(compCl);
  buff.resize(szIni);

  auto ec = CTF::create(buff);
  using ECB = CTF::base;

  ec->setHeader(compCl.header);
  assignDictVersion(static_cast<o2::ctf::CTFDictHeader&>(ec->getHeader()));
  ec->setANSHeader(mANSVersion);
  // at every encoding the buffer might be autoexpanded, so we don't work with fixed pointer ec
  o2::ctf::CTFIOSize iosize;
#define ENCODEITSMFT(part, slot, bits) CTF::get(buff.data())->encode(part, int(slot), bits, optField[int(slot)], &buff, mCoders[int(slot)], getMemMarginFactor());
  // clang-format off
  iosize += ENCODEITSMFT(compCl.firstChipROF, CTF::BLCfirstChipROF, 0);
  iosize += ENCODEITSMFT(compCl.bcIncROF, CTF::BLCbcIncROF, 0);
  iosize += ENCODEITSMFT(compCl.orbitIncROF, CTF::BLCorbitIncROF, 0);
  iosize += ENCODEITSMFT(compCl.nclusROF, CTF::BLCnclusROF, 0);
  //
  iosize += ENCODEITSMFT(compCl.chipInc, CTF::BLCchipInc, 0);
  iosize += ENCODEITSMFT(compCl.chipMul, CTF::BLCchipMul, 0);
  iosize += ENCODEITSMFT(compCl.row, CTF::BLCrow, 0);
  iosize += ENCODEITSMFT(compCl.colInc, CTF::BLCcolInc, 0);
  iosize += ENCODEITSMFT(compCl.pattID, CTF::BLCpattID, 0);
  iosize += ENCODEITSMFT(compCl.pattMap, CTF::BLCpattMap, 0);
  // clang-format on
  // CTF::get(buff.data())->print(getPrefix());
  iosize.rawIn = rofRecVec.size() * sizeof(ROFRecord) + cclusVec.size() * sizeof(CompClusterExt) + pattVec.size() * sizeof(unsigned char);
  return iosize;
}

template o2::ctf::CTFIOSize CTFCoder<o2::detectors::DetID::ITS>::encode<std::vector<o2::ctf::BufferType>>(std::vector<o2::ctf::BufferType>& buff, const gsl::span<const ROFRecord>& rofRecVec, const gsl::span<const CompClusterExt>& cclusVec, const gsl::span<const unsigned char>& pattVec, const LookUp& clPattLookup, int layer);
template o2::ctf::CTFIOSize CTFCoder<o2::detectors::DetID::MFT>::encode<std::vector<o2::ctf::BufferType>>(std::vector<o2::ctf::BufferType>& buff, const gsl::span<const ROFRecord>& rofRecVec, const gsl::span<const CompClusterExt>& cclusVec, const gsl::span<const unsigned char>& pattVec, const LookUp& clPattLookup, int layer);
template o2::ctf::CTFIOSize CTFCoder<o2::detectors::DetID::ITS>::encode<std::pmr::vector<o2::ctf::BufferType>>(std::pmr::vector<o2::ctf::BufferType>& buff, const gsl::span<const ROFRecord>& rofRecVec, const gsl::span<const CompClusterExt>& cclusVec, const gsl::span<const unsigned char>& pattVec, const LookUp& clPattLookup, int layer);
template o2::ctf::CTFIOSize CTFCoder<o2::detectors::DetID::MFT>::encode<std::pmr::vector<o2::ctf::BufferType>>(std::pmr::vector<o2::ctf::BufferType>& buff, const gsl::span<const ROFRecord>& rofRecVec, const gsl::span<const CompClusterExt>& cclusVec, const gsl::span<const unsigned char>& pattVec, const LookUp& clPattLookup, int layer);
} // namespace o2::itsmft

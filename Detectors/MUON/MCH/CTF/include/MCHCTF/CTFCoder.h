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
/// \brief class for entropy encoding/decoding of MCH digit data

#ifndef O2_MCH_CTFCODER_H
#define O2_MCH_CTFCODER_H

#include <algorithm>
#include <iterator>
#include <string>
#include <array>
#include "DataFormatsMCH/CTF.h"
#include "DataFormatsMCH/ROFRecord.h"
#include "DataFormatsMCH/Digit.h"
#include "DetectorsCommonDataFormats/DetID.h"
#include "DetectorsBase/CTFCoderBase.h"
#include "MCHCTF/CTFHelper.h"

class TTree;

namespace o2
{
namespace mch
{

class CTFCoder final : public o2::ctf::CTFCoderBase
{
 public:
  CTFCoder(o2::ctf::CTFCoderBase::OpType op, const std::string& ctfdictOpt = "none") : o2::ctf::CTFCoderBase(op, CTF::getNBlocks(), o2::detectors::DetID::MCH, 1.f, ctfdictOpt) {}
  ~CTFCoder() final = default;

  /// entropy-encode data to buffer with CTF
  template <typename VEC>
  o2::ctf::CTFIOSize encode(VEC& buff, const gsl::span<const ROFRecord>& rofData, const gsl::span<const Digit>& digData);

  /// entropy decode data from buffer with CTF
  template <typename VROF, typename VCOL>
  o2::ctf::CTFIOSize decode(const CTF::base& ec, VROF& rofVec, VCOL& digVec);

  void createCoders(const std::vector<char>& bufVec, o2::ctf::CTFCoderBase::OpType op) final;

 private:
  template <typename VEC>
  o2::ctf::CTFIOSize encode_impl(VEC& buff, const gsl::span<const ROFRecord>& rofData, const gsl::span<const Digit>& digData);
  void appendToTree(TTree& tree, CTF& ec);
  void readFromTree(TTree& tree, int entry, std::vector<ROFRecord>& rofVec, std::vector<Digit>& digVec);

  std::vector<ROFRecord> mROFRecFilt;
  std::vector<Digit> mDigDataFilt;
};

/// decode entropy-encoded clusters to standard compact clusters
template <typename VROF, typename VCOL>
o2::ctf::CTFIOSize CTFCoder::decode(const CTF::base& ec, VROF& rofVec, VCOL& digVec)
{
  auto header = ec.getHeader();
  checkDictVersion(static_cast<const o2::ctf::CTFDictHeader&>(header));
  ec.print(getPrefix(), mVerbosity);

  std::vector<uint16_t> nSamples;
  std::vector<uint32_t> ADC, nDigits;
  std::vector<int32_t> orbitInc;
  std::vector<int32_t> tfTime;
  std::vector<int16_t> bcInc, detID, padID;
  std::vector<uint8_t> isSaturated;

  o2::ctf::CTFIOSize iosize;
#define DECODEMCH(part, slot) ec.decode(part, int(slot), mCoders[int(slot)])
  // clang-format off
  iosize += DECODEMCH(bcInc,       CTF::BLC_bcIncROF);
  iosize += DECODEMCH(orbitInc,    CTF::BLC_orbitIncROF);
  iosize += DECODEMCH(nDigits,     CTF::BLC_nDigitsROF);

  iosize += DECODEMCH(tfTime,      CTF::BLC_tfTime);
  iosize += DECODEMCH(nSamples,    CTF::BLC_nSamples);
  iosize += DECODEMCH(isSaturated, CTF::BLC_isSaturated);
  iosize += DECODEMCH(detID,       CTF::BLC_detID);
  iosize += DECODEMCH(padID,       CTF::BLC_padID);
  iosize += DECODEMCH(ADC,         CTF::BLC_ADC);
  // clang-format on
  //
  rofVec.clear();
  digVec.clear();
  rofVec.reserve(header.nROFs);
  digVec.reserve(header.nDigits);

  uint32_t firstEntry = 0, rofCount = 0, digCount = 0;
  o2::InteractionRecord ir(header.firstBC, header.firstOrbit);

  for (uint32_t irof = 0; irof < header.nROFs; irof++) {
    // restore ROFRecord
    if (orbitInc[irof]) {  // non-0 increment => new orbit
      ir.bc = bcInc[irof]; // bcInc has absolute meaning
      ir.orbit += orbitInc[irof];
    } else {
      ir.bc += bcInc[irof];
    }

    firstEntry = digVec.size();
    for (auto ic = 0; ic < nDigits[irof]; ic++) {
      digVec.emplace_back(Digit{detID[digCount], padID[digCount], ADC[digCount], tfTime[digCount], nSamples[digCount]});
      digVec.back().setSaturated(isSaturated[digCount]);
      digCount++;
    }
    rofVec.emplace_back(ROFRecord{ir, int(firstEntry), static_cast<int>(nDigits[irof])});
  }
  assert(rofVec.size() == header.nROFs);
  assert(digCount == header.nDigits);
  iosize.rawIn = sizeof(ROFRecord) * rofVec.size() + sizeof(Digit) * digVec.size();
  return iosize;
}

} // namespace mch
} // namespace o2

#endif // O2_MCH_CTFCODER_H

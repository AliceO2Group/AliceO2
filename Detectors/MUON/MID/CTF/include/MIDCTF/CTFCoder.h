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
/// \brief class for entropy encoding/decoding of MID column data

#ifndef O2_MID_CTFCODER_H
#define O2_MID_CTFCODER_H

#include <algorithm>
#include <iterator>
#include <string>
#include <array>
#include "DataFormatsMID/CTF.h"
#include "DataFormatsMID/ROFRecord.h"
#include "DataFormatsMID/ColumnData.h"
#include "DetectorsCommonDataFormats/DetID.h"
#include "DetectorsBase/CTFCoderBase.h"
#include "MIDCTF/CTFHelper.h"

class TTree;

namespace o2
{
namespace mid
{

class CTFCoder final : public o2::ctf::CTFCoderBase
{
 public:
  CTFCoder(o2::ctf::CTFCoderBase::OpType op, const std::string& ctfdictOpt = "none") : o2::ctf::CTFCoderBase(op, CTF::getNBlocks(), o2::detectors::DetID::MID, 1.f, ctfdictOpt) {}
  ~CTFCoder() final = default;

  /// entropy-encode data to buffer with CTF
  template <typename VEC>
  o2::ctf::CTFIOSize encode(VEC& buff, const CTFHelper::TFData& tfData);

  /// entropy decode data from buffer with CTF
  template <typename VROF, typename VCOL>
  o2::ctf::CTFIOSize decode(const CTF::base& ec, std::array<VROF, NEvTypes>& rofVec, std::array<VCOL, NEvTypes>& colVec);

  void createCoders(const std::vector<char>& bufVec, o2::ctf::CTFCoderBase::OpType op) final;

 private:
  void appendToTree(TTree& tree, CTF& ec);
  void readFromTree(TTree& tree, int entry, std::array<std::vector<ROFRecord>, NEvTypes>& rofVec, std::array<std::vector<ColumnData>, NEvTypes>& colVec);
};

/// decode entropy-encoded clusters to standard compact clusters
template <typename VROF, typename VCOL>
o2::ctf::CTFIOSize CTFCoder::decode(const CTF::base& ec, std::array<VROF, NEvTypes>& rofVec, std::array<VCOL, NEvTypes>& colVec)
{
  auto header = ec.getHeader();
  checkDictVersion(static_cast<const o2::ctf::CTFDictHeader&>(header));
  ec.print(getPrefix(), mVerbosity);
  std::vector<int16_t> bcInc;
  std::vector<int32_t> orbitInc;
  std::vector<uint16_t> entries, pattern;
  std::vector<uint8_t> evType, deId, colId;

  o2::ctf::CTFIOSize iosize;
#define DECODEMID(part, slot) ec.decode(part, int(slot), mCoders[int(slot)])
  // clang-format off
  iosize += DECODEMID(bcInc,       CTF::BLC_bcIncROF);
  iosize += DECODEMID(orbitInc,    CTF::BLC_orbitIncROF);
  iosize += DECODEMID(entries,     CTF::BLC_entriesROF);
  iosize += DECODEMID(evType,      CTF::BLC_evtypeROF);

  iosize += DECODEMID(pattern,     CTF::BLC_pattern);
  iosize += DECODEMID(deId,        CTF::BLC_deId);
  iosize += DECODEMID(colId,       CTF::BLC_colId);
  // clang-format on
  //
  for (uint32_t i = 0; i < NEvTypes; i++) {
    rofVec[i].clear();
    colVec[i].clear();
    rofVec[i].reserve(header.nROFs);
    colVec[i].reserve(header.nColumns);
  }

  uint32_t firstEntry = 0, rofCount = 0, colCount = 0, pCount = 0;
  o2::InteractionRecord ir(header.firstBC, header.firstOrbit);

  for (uint32_t irof = 0; irof < header.nROFs; irof++) {
    // restore ROFRecord
    if (orbitInc[irof]) {  // non-0 increment => new orbit
      ir.bc = bcInc[irof]; // bcInc has absolute meaning
      ir.orbit += orbitInc[irof];
    } else {
      ir.bc += bcInc[irof];
    }
    auto& cv = colVec[evType[irof]];
    firstEntry = cv.size();
    for (uint16_t ic = 0; ic < entries[irof]; ic++) {
      cv.emplace_back(ColumnData{deId[colCount], colId[colCount], std::array{pattern[pCount], pattern[pCount + 1], pattern[pCount + 2], pattern[pCount + 3], pattern[pCount + 4]}});
      pCount += 5;
      colCount++;
    }
    rofVec[evType[irof]].emplace_back(ROFRecord{ir, EventType(evType[irof]), firstEntry, entries[irof]});
  }
  assert(colCount == header.nColumns);
  iosize.rawIn = iosize.ctfIn;
  return iosize;
}

} // namespace mid
} // namespace o2

#endif // O2_MID_CTFCODER_H

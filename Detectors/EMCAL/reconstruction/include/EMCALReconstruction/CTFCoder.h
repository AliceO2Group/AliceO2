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
/// \brief class for entropy encoding/decoding of EMCAL data

#ifndef O2_EMCAL_CTFCODER_H
#define O2_EMCAL_CTFCODER_H

#include <algorithm>
#include <iterator>
#include <string>
#include <array>
#include "DataFormatsEMCAL/CTF.h"
#include "DetectorsCommonDataFormats/DetID.h"
#include "DetectorsBase/CTFCoderBase.h"
#include "EMCALReconstruction/CTFHelper.h"

class TTree;

namespace o2
{
namespace emcal
{

class CTFCoder final : public o2::ctf::CTFCoderBase
{
 public:
  CTFCoder(o2::ctf::CTFCoderBase::OpType op, const std::string& ctfdictOpt = "none") : o2::ctf::CTFCoderBase(op, CTF::getNBlocks(), o2::detectors::DetID::EMC, 1.f, ctfdictOpt) {}
  ~CTFCoder() final = default;

  /// entropy-encode data to buffer with CTF
  template <typename VEC>
  o2::ctf::CTFIOSize encode(VEC& buff, const gsl::span<const TriggerRecord>& trigData, const gsl::span<const Cell>& cellData);

  /// entropy decode data from buffer with CTF
  template <typename VTRG, typename VCELL>
  o2::ctf::CTFIOSize decode(const CTF::base& ec, VTRG& trigVec, VCELL& cellVec);

  void createCoders(const std::vector<char>& bufVec, o2::ctf::CTFCoderBase::OpType op) final;

 private:
  template <typename VEC>
  o2::ctf::CTFIOSize encode_impl(VEC& buff, const gsl::span<const TriggerRecord>& trigData, const gsl::span<const Cell>& cellData);
  void appendToTree(TTree& tree, CTF& ec);
  void readFromTree(TTree& tree, int entry, std::vector<TriggerRecord>& trigVec, std::vector<Cell>& cellVec);
  void assignDictVersion(o2::ctf::CTFDictHeader& h) const final;
  std::vector<TriggerRecord> mTrgDataFilt;
  std::vector<Cell> mCellDataFilt;
};

/// decode entropy-encoded clusters to standard compact clusters
template <typename VTRG, typename VCELL>
o2::ctf::CTFIOSize CTFCoder::decode(const CTF::base& ec, VTRG& trigVec, VCELL& cellVec)
{
  const auto& header = ec.getHeader();
  checkDictVersion(static_cast<const o2::ctf::CTFDictHeader&>(header));
  ec.print(getPrefix(), mVerbosity);
  std::vector<int32_t> orbitInc;
  std::vector<int16_t> bcInc;
  std::vector<uint16_t> entries, energy, cellTime, tower, trigger;
  std::vector<uint8_t> status;

  o2::ctf::CTFIOSize iosize;
#define DECODEEMCAL(part, slot) ec.decode(part, int(slot), mCoders[int(slot)])
  // clang-format off
  iosize += DECODEEMCAL(bcInc,       CTF::BLC_bcIncTrig);
  iosize += DECODEEMCAL(orbitInc,    CTF::BLC_orbitIncTrig);
  iosize += DECODEEMCAL(entries,     CTF::BLC_entriesTrig);
  iosize += DECODEEMCAL(tower,       CTF::BLC_towerID);

  iosize += DECODEEMCAL(cellTime,    CTF::BLC_time);
  iosize += DECODEEMCAL(energy,      CTF::BLC_energy);
  iosize += DECODEEMCAL(status,      CTF::BLC_status);
  // extra slot was added in the end
  iosize += DECODEEMCAL(trigger,     CTF::BLC_trigger);
  // triggers were added later, in old data they are absent:
  if (trigger.empty()) {
    trigger.resize(header.nTriggers);
  }
  //
  // clang-format on
  //
  trigVec.clear();
  cellVec.clear();
  trigVec.reserve(header.nTriggers);
  status.reserve(header.nCells);

  Cell::EncoderVersion encodingversion = o2::emcal::Cell::EncoderVersion::EncodingV0;
  if (header.majorVersion == 1 && header.minorVersion == 1) {
    encodingversion = o2::emcal::Cell::EncoderVersion::EncodingV1;
  } else if (header.majorVersion == 1 && header.minorVersion == 2) {
    encodingversion = o2::emcal::Cell::EncoderVersion::EncodingV2;
  }

  uint32_t firstEntry = 0, cellCount = 0;
  o2::InteractionRecord ir(header.firstBC, header.firstOrbit);
  bool checkIROK = (mBCShift == 0); // need to check if CTP offset correction does not make the local time negative ?
  // Cell cell;
  TriggerRecord trg;
  for (uint32_t itrig = 0; itrig < header.nTriggers; itrig++) {
    // restore TrigRecord
    if (orbitInc[itrig]) {  // non-0 increment => new orbit
      ir.bc = bcInc[itrig]; // bcInc has absolute meaning
      ir.orbit += orbitInc[itrig];
    } else {
      ir.bc += bcInc[itrig];
    }
    if (checkIROK || canApplyBCShift(ir)) { // correction will be ok
      checkIROK = true;
    } else { // correction would make IR prior to mFirstTFOrbit, skip
      cellCount += entries[itrig];
      continue;
    }
    firstEntry = cellVec.size();

    for (uint16_t ic = 0; ic < entries[itrig]; ic++) {
      cellVec.emplace_back(tower[cellCount], energy[cellCount], cellTime[cellCount], status[cellCount], encodingversion);
      cellCount++;
    }
    trg.setBCData(ir - mBCShift);
    trg.setDataRange(firstEntry, entries[itrig]);
    trg.setTriggerBitsCompressed(trigger[itrig]);
    trigVec.emplace_back(trg);
  }
  assert(cellCount == header.nCells);
  iosize.rawIn = sizeof(TriggerRecord) * trigVec.size() + sizeof(Cell) * cellVec.size();
  return iosize;
}

} // namespace emcal
} // namespace o2

#endif // O2_EMCAL_CTFCODER_H

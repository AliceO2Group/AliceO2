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

#include "AODNative/Container.h"
#include "AODNative/Errors.h"
#include "RootFraming.h"
#include <catch_amalgamated.hpp>

using namespace o2::aod::native;
using namespace o2::aod::native::test;

TEST_CASE("a key list whose end wraps around 2^64 is past the end of the file")
{
  // A 300-byte file whose top directory has its key list 10 bytes before
  // 2^64: offset + length wraps to 90, which is inside the head read at open.
  constexpr uint64_t seekKeys = -10;
  BigEndianWriter w;
  w.bytes = {'r', 'o', 'o', 't'};
  w.put<int32_t>(62206); // fVersion, 32-bit seeks
  w.put<int32_t>(100);   // fBEGIN
  w.put<uint32_t>(300);  // fEND
  w.put<uint32_t>(0);    // fSeekFree
  w.put<int32_t>(0);     // fNbytesFree
  w.put<int32_t>(0);     // nfree
  w.put<int32_t>(50);    // fNbytesName: the directory record is at 150
  w.put<uint8_t>(4);     // fUnits
  w.put<int32_t>(505);   // fCompress
  w.put<uint32_t>(0);    // fSeekInfo
  w.put<int32_t>(0);     // fNbytesInfo
  w.bytes.resize(150);
  w.put<int16_t>(1005);      // directory version, 64-bit seeks
  w.put<uint32_t>(0);        // fDatimeC
  w.put<uint32_t>(0);        // fDatimeM
  w.put<int32_t>(100);       // fNbytesKeys
  w.put<int32_t>(50);        // fNbytesName
  w.put<uint64_t>(100);      // fSeekDir
  w.put<uint64_t>(0);        // fSeekParent
  w.put<uint64_t>(seekKeys); // fSeekKeys
  w.bytes.resize(300);

  RootFile file{std::make_shared<MemoryByteSource>(w.bytes)};
  try {
    file.topKeys();
    FAIL("a key list past the end of the file was read");
  } catch (CorruptData const& e) {
    CHECK(e.offset == seekKeys);
    CHECK(e.detail == "range of 100 bytes past the end of the file");
  }
}

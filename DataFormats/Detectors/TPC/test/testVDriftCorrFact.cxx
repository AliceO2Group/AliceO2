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

/// \file testVDriftCorrFact.cxx
/// \brief drift velocity and time offset as a function of time (nodes)

#define BOOST_TEST_MODULE Test TPC VDriftCorrFact
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include "TMemFile.h"
#include "DataFormatsTPC/VDriftCorrFact.h"

namespace o2::tpc
{

namespace
{
constexpr float RefVDrift = 2.58f;
constexpr float RefOffset = 0.2f;
constexpr long Start = 1760000000000; // ms, as real time stamps: must not be rounded
constexpr long Step = 300000;         // ms

VDriftCorrFact makeObject()
{
  VDriftCorrFact vd;
  vd.firstTime = Start;
  vd.lastTime = Start + 2 * Step;
  vd.creationTime = 10;
  vd.corrFactErr = 1e-4f;
  vd.refVDrift = RefVDrift;
  vd.refTimeOffset = RefOffset;
  return vd;
}

// nodes at Start, Start + Step and Start + 2 * Step, not added in this order
VDriftCorrFact makeObjectWithNodes()
{
  auto vd = makeObject();
  vd.addNode(Start + 2 * Step, RefVDrift * 1.004f, RefOffset + 0.03f);
  vd.addNode(Start, RefVDrift, RefOffset);
  vd.addNode(Start + Step, RefVDrift * 1.002f, RefOffset + 0.01f);
  return vd;
}
} // namespace

BOOST_AUTO_TEST_CASE(VDriftCorrFact_noNodes)
{
  // one value for all times, as it was stored
  auto vd = makeObject();
  vd.corrFact = 1.01f;
  vd.timeOffsetCorr = 0.05f;
  vd.refTP = 0.3f;
  const auto at = vd.getAtTime(Start + Step);
  BOOST_CHECK_EQUAL(at.getVDrift(), vd.getVDrift());
  BOOST_CHECK_EQUAL(at.getTimeOffset(), vd.getTimeOffset());
  BOOST_CHECK_EQUAL(at.refTP, vd.refTP);
  // the scaling with T/P is applied
  vd.normalizeTP(0.303f);
  BOOST_CHECK_CLOSE(vd.corrFact, 1.01f * 1.01f, 1e-4);
}

BOOST_AUTO_TEST_CASE(VDriftCorrFact_interpolation)
{
  const auto vd = makeObjectWithNodes();
  BOOST_REQUIRE_EQUAL(vd.nodes.size(), 3);
  BOOST_CHECK_EQUAL(vd.nodes.front().time, Start); // sorted in time

  // at the nodes, between them, and constant outside
  const auto check = [&vd](long time, float corrFact, float offsetCorr) {
    const auto at = vd.getAtTime(time);
    BOOST_CHECK_CLOSE(at.corrFact, corrFact, 2e-5);
    BOOST_CHECK_SMALL(at.timeOffsetCorr - offsetCorr, 1e-6f);
    BOOST_CHECK(at.nodes.empty());
    BOOST_CHECK_EQUAL(at.refTP, 0.f);
    BOOST_CHECK_EQUAL(at.refVDrift, RefVDrift); // the same for all times
    BOOST_CHECK_EQUAL(at.refTimeOffset, RefOffset);
    BOOST_CHECK_EQUAL(at.corrFactErr, vd.corrFactErr);
    BOOST_CHECK_EQUAL(at.creationTime, vd.creationTime);
  };
  check(Start, 1.f, 0.f);
  check(Start + Step, 1.002f, 0.01f);
  check(Start + 2 * Step, 1.004f, 0.03f);
  check(Start + Step / 4, 1.0005f, 0.0025f);
  check(Start + 3 * Step / 2, 1.003f, 0.02f);
  check(Start - 10 * Step, 1.f, 0.f);
  check(Start + 10 * Step, 1.004f, 0.03f);
}

BOOST_AUTO_TEST_CASE(VDriftCorrFact_step)
{
  // two nodes at the same time: the one added last is used at this time
  auto vd = makeObject();
  const long border = Start + Step;
  vd.addNode(Start, RefVDrift, RefOffset);
  vd.addNode(border, RefVDrift * 1.001f, RefOffset);
  vd.addNode(border, RefVDrift * 1.005f, RefOffset);
  vd.addNode(border + Step, RefVDrift * 1.006f, RefOffset);
  BOOST_CHECK_CLOSE(vd.getAtTime(border - 1).corrFact, 1.001f, 2e-5);
  BOOST_CHECK_CLOSE(vd.getAtTime(border).corrFact, 1.005f, 2e-5);
  BOOST_CHECK_CLOSE(vd.getAtTime(border + 1).corrFact, 1.005f, 2e-5);
}

BOOST_AUTO_TEST_CASE(VDriftCorrFact_normalize)
{
  // another reference does not change the values; they are not scaled with T/P
  const auto vd = makeObjectWithNodes();
  auto other = vd;
  other.normalize(2.62f);
  other.normalizeOffset(0.25f);
  other.refTP = 0.3f;
  other.normalizeTP(0.33f);
  for (long time = Start - Step; time <= Start + 3 * Step; time += Step / 10) {
    const auto at = other.getAtTime(time);
    BOOST_CHECK_EQUAL(at.refVDrift, 2.62f);
    BOOST_CHECK_EQUAL(at.refTimeOffset, 0.25f);
    BOOST_CHECK_CLOSE(at.getVDrift(), vd.getAtTime(time).getVDrift(), 3e-5);
    BOOST_CHECK_SMALL(at.getTimeOffset() - vd.getAtTime(time).getTimeOffset(), 1e-6f);
  }
}

BOOST_AUTO_TEST_CASE(VDriftCorrFact_invalidNode)
{
  auto vd = makeObject();
  BOOST_CHECK_THROW(vd.addNode(0, RefVDrift, RefOffset), std::invalid_argument); // no time
  BOOST_CHECK_THROW(vd.addNode(Start, 0.f, RefOffset), std::invalid_argument);
  BOOST_CHECK_THROW(vd.addNode(Start, std::numeric_limits<float>::quiet_NaN(), RefOffset), std::invalid_argument);
  BOOST_CHECK_THROW(vd.addNode(Start, RefVDrift, std::numeric_limits<float>::infinity()), std::invalid_argument);
  BOOST_CHECK(vd.nodes.empty());
  VDriftCorrFact noReference;
  BOOST_CHECK_THROW(noReference.addNode(Start, RefVDrift, RefOffset), std::invalid_argument);
  vd.refVDrift = std::numeric_limits<float>::infinity();
  BOOST_CHECK_THROW(vd.addNode(Start, RefVDrift, RefOffset), std::invalid_argument);
  vd.refVDrift = RefVDrift;
  vd.refTimeOffset = std::numeric_limits<float>::quiet_NaN();
  BOOST_CHECK_THROW(vd.addNode(Start, RefVDrift, RefOffset), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(VDriftCorrFact_io)
{
  TMemFile file("VDriftCorrFact.root", "RECREATE");
  const auto vd = makeObjectWithNodes();
  file.WriteObjectAny(&vd, "o2::tpc::VDriftCorrFact", "ccdb_object");
  const std::unique_ptr<VDriftCorrFact> in(file.Get<VDriftCorrFact>("ccdb_object"));
  BOOST_REQUIRE(in);
  BOOST_CHECK(in->nodes == vd.nodes);
  BOOST_CHECK_EQUAL(in->refVDrift, vd.refVDrift);
  BOOST_CHECK_EQUAL(in->refTimeOffset, vd.refTimeOffset);
}

} // namespace o2::tpc

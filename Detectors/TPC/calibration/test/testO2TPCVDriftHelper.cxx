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

/// \file testO2TPCVDriftHelper.cxx
/// \brief sources of the drift velocity: ITS-TPC tgl with and without nodes, laser, command line

#define BOOST_TEST_MODULE Test TPC VDriftHelper
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <unistd.h>
#include <filesystem>
#include <string>
#include <vector>
#include "TFile.h"
#include "CCDB/BasicCCDBManager.h"
#include "CommonUtils/ConfigurableParam.h"
#include "DataFormatsTPC/DCS.h"
#include "DataFormatsTPC/LtrCalibData.h"
#include "TPCBase/ParameterGas.h"
#include "TPCCalibration/VDriftHelper.h"

namespace o2::tpc
{

namespace
{
constexpr long Start = 1760000000000; // ms
constexpr long Window = 300000;       // ms

/// access to the update, which needs a DPL device or the CCDB otherwise
class Helper : public VDriftHelper
{
 public:
  Helper()
  {
    // pressure rising by 1 % over two windows, constant temperature
    const std::vector<ULong64_t> times{static_cast<ULong64_t>(Start), static_cast<ULong64_t>(Start + 2 * Window)};
    mPTHelper.setPressure({{1000.f, 1010.f}, times});
    mPTHelper.setTemperature({{293.f, 293.f}, times}, {{293.f, 293.f}, times});
  }
  const VDriftCorrFact& get(long timeMS)
  {
    updateVDrift(timeMS);
    return getVDriftObject();
  }
  void forceOffset() { mForceParamOffset = true; }
};

/// one value
VDriftCorrFact makeTgl(long start = Start, float vDrift = 2.60f, long creationTime = 1000)
{
  VDriftCorrFact vd;
  vd.firstTime = start;
  vd.lastTime = start + Window;
  vd.creationTime = creationTime;
  vd.refVDrift = vDrift;
  vd.refTimeOffset = 0.3f;
  return vd;
}

/// two nodes, as a run object: the correction is 1 on average, but not at the nodes. Created before the laser object
VDriftCorrFact makeNodes(long start = Start, float refVDrift = 2.58f)
{
  auto vd = makeTgl(start, refVDrift);
  vd.lastTime = start + 2 * Window;
  vd.addNode(start + Window / 2, 0.999f * refVDrift, 0.28f);
  vd.addNode(start + 3 * Window / 2, 1.001f * refVDrift, 0.32f);
  return vd;
}

LtrCalibData makeLaser()
{
  LtrCalibData laser;
  laser.creationTime = 2000;
  laser.refVDrift = 2.62f;
  laser.tp = 0.292f; // T/P for which it was extracted, needed for the T/P scaling
  laser.dvCorrectionA = 1.f;
  laser.dvCorrectionC = 1.f;
  laser.nTracksA = 1000;
  laser.nTracksC = 1000;
  return laser;
}

void checkEqual(const VDriftCorrFact& a, const VDriftCorrFact& b)
{
  BOOST_CHECK_EQUAL(a.creationTime, b.creationTime);
  BOOST_CHECK_EQUAL(a.corrFact, b.corrFact);
  BOOST_CHECK_EQUAL(a.refVDrift, b.refVDrift);
  BOOST_CHECK_EQUAL(a.refTimeOffset, b.refTimeOffset);
  BOOST_CHECK_EQUAL(a.timeOffsetCorr, b.timeOffsetCorr);
  BOOST_CHECK_EQUAL(a.refTP, b.refTP);
  BOOST_CHECK(a.nodes == b.nodes);
}
} // namespace

BOOST_AUTO_TEST_CASE(VDriftHelper_noNodes)
{
  // one value, scaled with T/P; the laser calibration is used if it was created later
  const auto laser = makeLaser();
  const auto tgl = makeTgl();
  for (const bool useLaser : {false, true}) {
    Helper helper;
    helper.accountDriftCorrectionITSTPCTgl(&tgl);
    if (useLaser) {
      helper.accountLaserCalibration(&laser);
    }
    const float vdStart = helper.get(Start).getVDrift();
    const float vdEnd = helper.get(Start + 2 * Window).getVDrift();
    BOOST_CHECK_CLOSE(vdStart / vdEnd, 1.01f, 1e-3);
    BOOST_CHECK(helper.getSource() == (useLaser ? VDriftHelper::Laser : VDriftHelper::ITSTPCTgl));
  }
}

BOOST_AUTO_TEST_CASE(VDriftHelper_nodes)
{
  // the nodes are used although the laser object was created later, whatever the order of the objects, and without T/P scaling
  const auto laser = makeLaser();
  const auto nodes = makeNodes();
  for (const bool nodesFirst : {false, true}) {
    Helper helper;
    if (nodesFirst) {
      helper.accountDriftCorrectionITSTPCTgl(&nodes);
    }
    helper.accountLaserCalibration(&laser);
    if (!nodesFirst) {
      helper.accountDriftCorrectionITSTPCTgl(&nodes);
    }
    for (long time = Start - Window; time <= Start + 3 * Window; time += 20000) {
      checkEqual(helper.get(time), nodes.getAtTime(time));
      BOOST_CHECK(helper.getSource() == VDriftHelper::ITSTPCTgl);
    }
  }
}

BOOST_AUTO_TEST_CASE(VDriftHelper_reference)
{
  // jobs which start at different times of the run have the same reference, the one of the object
  const auto nodes = makeNodes();
  for (const long time : {Start, Start + Window, Start + 2 * Window}) {
    Helper helper;
    helper.accountDriftCorrectionITSTPCTgl(&nodes);
    BOOST_CHECK_EQUAL(helper.get(time).refVDrift, nodes.refVDrift);
    BOOST_CHECK_EQUAL(helper.get(time).refTimeOffset, nodes.refTimeOffset);
  }
}

BOOST_AUTO_TEST_CASE(VDriftHelper_update)
{
  // an update is signalled only if the values change
  const auto nodes = makeNodes();
  Helper helper;
  helper.accountDriftCorrectionITSTPCTgl(&nodes);
  helper.get(Start);
  BOOST_CHECK(helper.isUpdated());
  helper.acknowledgeUpdate();
  helper.get(Start + 10000); // before the first node
  BOOST_CHECK(!helper.isUpdated());
  helper.get(Start + Window);
  BOOST_CHECK(helper.isUpdated());
}

BOOST_AUTO_TEST_CASE(VDriftHelper_nextRun)
{
  // the next run has an object with nodes of its own: its values and its reference
  const auto nodes = makeNodes();
  const auto next = makeNodes(Start + 10 * Window, 2.61f);
  Helper helper;
  helper.accountDriftCorrectionITSTPCTgl(&nodes);
  helper.get(Start);
  helper.acknowledgeUpdate();
  helper.accountDriftCorrectionITSTPCTgl(&next);
  checkEqual(helper.get(Start + 11 * Window), next.getAtTime(Start + 11 * Window));
  BOOST_CHECK(helper.isUpdated());

  // then one with a single value: no interpolation, T/P scaling
  helper.acknowledgeUpdate();
  const auto tgl = makeTgl();
  helper.accountDriftCorrectionITSTPCTgl(&tgl);
  Helper reference;
  reference.accountDriftCorrectionITSTPCTgl(&tgl);
  for (const long time : {Start, Start + 2 * Window}) {
    BOOST_CHECK_CLOSE(helper.get(time).getVDrift(), reference.get(time).getVDrift(), 3e-5);
  }
  BOOST_CHECK(helper.isUpdated());
}

BOOST_AUTO_TEST_CASE(VDriftHelper_ccdbManager)
{
  // objects from a local folder, read again when the manager asks for the object
  const auto folder = std::filesystem::temp_directory_path() / ("testVDriftHelper_" + std::to_string(getpid()));
  const auto write = [&folder](const std::string& path, const auto& object, const char* className) {
    std::filesystem::create_directories(folder / path);
    TFile file((folder / path / "snapshot.root").c_str(), "RECREATE");
    file.WriteObjectAny(&object, className, "ccdb_object");
  };
  const auto writeVDrift = [&write](const VDriftCorrFact& vd) { write("TPC/Calib/VDriftTgl", vd, "o2::tpc::VDriftCorrFact"); };
  dcs::Pressure pressure;
  pressure.robustPressure.time = {static_cast<ULong64_t>(Start)};
  pressure.robustPressure.robustPressure = {1000.f};
  write("TPC/Calib/Pressure", pressure, "o2::tpc::dcs::Pressure");
  write("TPC/Calib/Temperature", dcs::Temperature{}, "o2::tpc::dcs::Temperature");

  auto& ccdb = o2::ccdb::BasicCCDBManager::instance();
  ccdb.setURL("file://" + folder.string());
  VDriftHelper helper;
  // one value, then nodes of two runs: all with the same creation time
  writeVDrift(makeTgl());
  helper.extractCCDBInputs(ccdb, Start);
  BOOST_CHECK_CLOSE(helper.getVDriftObject().getVDrift(), 2.60f, 1e-4);
  for (const auto& nodes : {makeNodes(), makeNodes(Start + 10 * Window, 2.61f)}) {
    ccdb.clearCache();
    writeVDrift(nodes);
    for (const long time : {nodes.firstTime, nodes.firstTime + Window, nodes.lastTime}) {
      helper.extractCCDBInputs(ccdb, time);
      checkEqual(helper.getVDriftObject(), nodes.getAtTime(time));
    }
  }

  // the same nodes and creation time, only the references differ
  auto other = makeNodes(Start + 10 * Window, 2.61f);
  other.refVDrift = 2.63f;
  other.refTimeOffset = 0.35f;
  ccdb.clearCache();
  writeVDrift(other);
  helper.extractCCDBInputs(ccdb, other.firstTime);
  checkEqual(helper.getVDriftObject(), other.getAtTime(other.firstTime));

  ccdb.clearCache();
  std::filesystem::remove_all(folder);
}

BOOST_AUTO_TEST_CASE(VDriftHelper_laserAfterNodes)
{
  // a laser object which arrives while the nodes are used is taken when the next object has none and is older than the laser one
  const auto laser = makeLaser();
  const auto nodes = makeNodes();
  const auto tgl = makeTgl();
  Helper helper;
  helper.accountDriftCorrectionITSTPCTgl(&nodes);
  helper.get(Start);
  helper.accountLaserCalibration(&laser);
  checkEqual(helper.get(Start + Window), nodes.getAtTime(Start + Window));
  helper.accountDriftCorrectionITSTPCTgl(&tgl);
  Helper reference;
  reference.accountLaserCalibration(&laser);
  BOOST_CHECK_CLOSE(helper.get(Start).getVDrift(), reference.get(Start).getVDrift(), 3e-5);
  BOOST_CHECK(helper.getSource() == VDriftHelper::Laser);
}

BOOST_AUTO_TEST_CASE(VDriftHelper_forcedOffset)
{
  // only the time offset is set, as from the command line: the drift velocity is the one of the nodes
  const auto nodes = makeNodes();
  Helper helper;
  helper.forceOffset();
  const float offset = helper.getVDriftObject().getTimeOffset();
  helper.accountDriftCorrectionITSTPCTgl(&nodes);
  for (const long time : {Start, Start + Window}) {
    BOOST_CHECK_EQUAL(helper.get(time).getTimeOffset(), offset);
    BOOST_CHECK_EQUAL(helper.get(time).getVDrift(), nodes.getAtTime(time).getVDrift());
  }
}

// last test: the parameters stay set from the command line
BOOST_AUTO_TEST_CASE(VDriftHelper_commandLine)
{
  o2::conf::ConfigurableParam::updateFromString("TPCGasParam.DriftV=2.5");
  const auto nodes = makeNodes();
  Helper helper;
  helper.accountDriftCorrectionITSTPCTgl(&nodes);
  for (const long time : {Start, Start + Window}) {
    const auto& vd = helper.get(time);
    BOOST_CHECK_EQUAL(vd.getVDrift(), 2.5f);
    BOOST_CHECK_EQUAL(vd.getTimeOffset(), nodes.getAtTime(time).getTimeOffset()); // only the drift velocity was set
  }

  // both are set: the object is not used
  o2::conf::ConfigurableParam::updateFromString("TPCDetParam.DriftTimeOffset=3.");
  Helper both;
  const float offset = both.getVDriftObject().getTimeOffset();
  both.accountDriftCorrectionITSTPCTgl(&nodes);
  BOOST_CHECK_EQUAL(both.get(Start).getVDrift(), 2.5f);
  BOOST_CHECK_EQUAL(both.get(Start).getTimeOffset(), offset);
}

} // namespace o2::tpc

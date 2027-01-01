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

/// \file VDriftHelper.h
/// \brief Helper class to extract VDrift from different sources
/// \author ruben.shahoian@cern.ch

#ifndef TPC_VDRIFT_HELPER_H_
#define TPC_VDRIFT_HELPER_H_

#include "GPUCommonRtypes.h"
#include "DataFormatsTPC/VDriftCorrFact.h"
#include "TPCCalibration/PressureTemperatureHelper.h"
#include <array>
#include <vector>
#include <string_view>

namespace o2::framework
{
class ProcessingContext;
class ConcreteDataMatcher;
class InputSpec;
} // namespace o2::framework

namespace o2::ccdb
{
class BasicCCDBManager;
} // namespace o2::ccdb

namespace o2::tpc
{
class LtrCalibData;

/// Sources of the drift velocity and time offset, in the order of their priority:
///  - the drift velocity and / or time offset set from the command line;
///  - the ITS-TPC tgl object if it has nodes: interpolated to the time of the TF, without T/P scaling. Its reference is not changed,
///    i.e. it is the same for all jobs of a run;
///  - the laser or the ITS-TPC tgl calibration, the one with the latest creation time, scaled with T/P.
class VDriftHelper
{
 public:
  enum Source : int { Param,
                      Laser,
                      ITSTPCTgl,
                      NSources
  };
  static constexpr std::array<std::string_view, NSources> SourceNames = {
    "Param",
    "Laser",
    "TPCITSTgl"};

  VDriftHelper();
  void accountLaserCalibration(const LtrCalibData* calib, long fallBackTimeStamp = 2);
  void accountDriftCorrectionITSTPCTgl(const VDriftCorrFact* calib);
  bool isUpdated() const { return mUpdated; }
  void acknowledgeUpdate() { mUpdated = false; }

  const VDriftCorrFact& getVDriftObject() const { return mVD; }
  Source getSource() const { return mSource; }
  static std::string_view getSourceName(Source s) { return SourceNames[s]; }
  std::string_view getSourceName() const { return SourceNames[mSource]; }
  const auto& getPTHelper() const { return mPTHelper; }

  bool accountCCDBInputs(const o2::framework::ConcreteDataMatcher& matcher, void* obj);
  void extractCCDBInputs(o2::framework::ProcessingContext& pc, bool laser = true, bool itstpcTgl = true);
  static void requestCCDBInputs(std::vector<o2::framework::InputSpec>& inputs, bool laser = true, bool itstpcTgl = true);

  /// Fetch calibration objects via a BasicCCDBManager and update the VDrift accordingly (for use outside a DPL
  /// device, e.g. O2Physics). Objects are only re-accounted if they actually changed since the last call.
  void extractCCDBInputs(o2::ccdb::BasicCCDBManager& ccdb, long timestampMS, bool laser = false, bool itstpcTgl = true);

 protected:
  static void addInput(std::vector<o2::framework::InputSpec>& inputs, o2::framework::InputSpec&& isp);
  bool extractTPForVDrift(VDriftCorrFact& vdrift, int64_t tsStepMS = 100 * 1000);

  /// Combine the previously accounted laser/ITS-TPC-Tgl inputs, applying T/P scaling if possible, into mVD.
  /// If the ITS-TPC-Tgl object has nodes, only this one is used.
  void updateVDrift(long currentTimeMS);

  /// Set mVD from the nodes of the ITS-TPC tgl object, interpolated to the given time.
  void updateVDriftFromNodes(long currentTimeMS);
  VDriftCorrFact mVDLaser{};
  VDriftCorrFact mVDTPCITSTgl{};
  VDriftCorrFact mVD{};
  Source mSource{Source::Param};       // update source
  bool mUpdated = false;               // signal update, must be reset once new value is fetched
  bool mIsTPScalingPossible = false;   // if T/P scaling is possible always perform the updating
  bool mForceParamDrift = false;       // enforce vdrift from gasParam
  bool mForceParamOffset = false;      // enforce offset from DetectorParam
  bool mForceTPScaling = false;        // enforce T/P scaling from gasParam (scaling disabled by negative T or P)
  uint32_t mMayRenormSrc = 0xffffffff; // if starting VDrift correction != 1, we will renorm reference in such a way that initial correction is 1.0, flag per source
  PressureTemperatureHelper mPTHelper; // helper to extract pressure and temperature from CCDB

  ClassDefNV(VDriftHelper, 2);
};
} // namespace o2::tpc
#endif

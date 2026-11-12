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

#ifndef STEER_DIGITIZERWORKFLOW_TPCSECTORDIGITIZATION_H_
#define STEER_DIGITIZERWORKFLOW_TPCSECTORDIGITIZATION_H_

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <RtypesCore.h>
#include "CommonDataFormat/RangeReference.h"
#include "DataFormatsTPC/Digit.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"
#include "TPCSimulation/CommonMode.h"
#include "TPCSimulation/DigitizerCalibrations.h"
#include "TPCCalibration/VDriftHelper.h"
#include "Framework/ConcreteDataMatcher.h"
#include "Framework/ConfigParamSpec.h"
#include "Framework/InputSpec.h"

class TChain;
class TFile;
class TTree;

namespace o2
{
namespace steer
{
class DigitizationContext;
}
namespace framework
{
class InitContext;
class ProcessingContext;
} // namespace framework
namespace tpc
{
class Digitizer;

/// Output buffers of one flush of a sector
struct SectorFlushBuffers {
  std::vector<Digit> digits;
  dataformats::MCTruthContainer<MCCompLabel> labels;
  std::vector<CommonMode> commonMode;
};

/// Digitize all collisions of one sector of a timeframe, calling onFlush after each flush
/// \return the digit groups, one per collision part in triggered mode, one for the timeframe in continuous mode
std::vector<dataformats::RangeReference<int, int>> digitizeSector(Digitizer& digitizer, const steer::DigitizationContext& context,
                                                                  const std::vector<TChain*>& simChains, int sector, ULong64_t timeframe,
                                                                  SectorFlushBuffers& buffers, const std::function<void()>& onFlush);

/// The base seed of the per-sector seeding: DigiParams.seed, or a random seed from gRandom if that is 0
ULong64_t sectorSeedingBaseSeed();

/// Name of the chunked digit file of a lane, which the chunked digit merger reads
std::string laneDigitFileName(int lane);

/// Remove the chunked digit files in the working directory whose lane passes the selection
void removeLaneDigitFiles(const std::function<bool(int)>& select);

/// Writes the flushes of the sectors of one lane to the chunked digit file of the lane
class LaneDigitFileWriter
{
 public:
  LaneDigitFileWriter(int lane, bool withMCTruth);
  ~LaneDigitFileWriter();
  /// open the lane file and start the tree of a sector
  void beginSector(int sector);
  /// write the latest flush of the current sector
  void writeFlush(SectorFlushBuffers& buffers);
  /// write the tree of the current sector and close the file
  void endSector();

 private:
  std::unique_ptr<TFile> mFile;
  TTree* mTree = nullptr; ///< owned by the file
  size_t mFlushes = 0;
  int mLane = 0;
  int mSector = 0;
  bool mWithMCTruth = true;
};

/// CCDB conditions and calibration files of the TPC digitizer devices
class TPCDigitizerConditions
{
 public:
  /// options common to the TPC digitizer devices
  static std::vector<framework::ConfigParamSpec> options();
  /// CCDB inputs common to the TPC digitizer devices
  static void addInputs(std::vector<framework::InputSpec>& inputs, int distortionType);

  /// drift velocity and time offset to apply to the digitizers
  struct VDrift {
    float vdrift;
    float tdriftOffset;
  };

  void init(framework::InitContext& ic, int distortionType);
  /// whether the digitizer applies the gain map for MC (TPC/Calib/PadGainFullMC) instead of TPC/Calib/PadGainFull
  bool useGainMapMC() const { return mUseGainMapMC; }
  /// pass a CCDB object to the digitizer
  void finaliseCCDB(framework::ConcreteDataMatcher& matcher, void* obj, Digitizer& digitizer);
  /// fetch the conditions of a timeframe and prepare the digitizer, which then holds the distortions
  /// \return the drift velocity and time offset if they changed
  std::optional<VDrift> update(framework::ProcessingContext& pc, Digitizer& digitizer);
  /// the calibration snapshot of the timeframe, read by update() and shared read-only by the digitizers
  const std::shared_ptr<const DigitizerCalibrations>& calibrations() const { return mCalibrations; }

 private:
  VDriftHelper mVDriftHelper{};
  std::shared_ptr<const DigitizerCalibrations> mCalibrations;
  int mDistortionType = 0;
  bool mUseCalibrationsFromCCDB = false;
  bool mUseGainMapMC = false;
  bool mRecalcDistortions = false;
  int mRecalcDistortionsMethod = 1; ///< method of Digitizer::recalculateDistortions()
  float mMeanLumiDistortions = -1;
  float mMeanLumiDistortionsDerivative = -1;
};

} // namespace tpc
} // namespace o2

#endif

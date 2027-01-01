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

/// \file Digitizer.h
/// \brief Definition of the ALICE TPC digitizer
/// \author Andi Mathis, TU München, andreas.mathis@ph.tum.de

#ifndef ALICEO2_TPC_Digitizer_H_
#define ALICEO2_TPC_Digitizer_H_

#include "TPCSimulation/DigitContainer.h"
#include "TPCSimulation/DigitizerCalibrations.h"
#include "TPCSimulation/Point.h"
#include "TPCBase/Mapper.h"

#include <cmath>

class TTree;
class TH3;

namespace o2
{
namespace tpc
{

class DigitContainer;
class ElectronTransport;
class GEMAmplification;

template <class T>
class SpaceCharge;

enum class SCDistortionType : int;

/// \class Digitizer
/// This is the digitizer for the ALICE GEM TPC.
/// It is the main class and steers all relevant physical processes for the signal formation in the detector.
/// -# Transformation of energy deposit of the incident particle to a number of primary electrons
/// -# Drift and diffusion of the primary electrons while moving in the active volume towards the readout chambers
/// (ElectronTransport)
/// -# Amplification of the electrons in the stack of four GEM foils (GEMAmplification)
/// -# Induction of the signal on the pad plane, including a spread of the signal due to the pad response (SignalInduction)
/// -# Shaping and further signal processing in the Front-End Cards (SampaProcessing)
/// The such created Digits and then sorted in an intermediate Container (DigitContainer) and after processing of the
/// full event/drift time summed up
/// and sorted as Digits into a vector which is then passed further on

class Digitizer
{
 public:
  using SC = SpaceCharge<float>;

  /// Default constructor
  Digitizer();

  /// Destructor
  ~Digitizer();

  Digitizer(const Digitizer&) = delete;
  Digitizer& operator=(const Digitizer&) = delete;

  /// Initializer, with the calibrations set by setCalibrations or else read from the CDBInterface
  void init();

  /// Use this calibration snapshot from the next init() on; digitizers in several threads share one snapshot
  void setCalibrations(std::shared_ptr<const DigitizerCalibrations> calib) { mCalibrations = std::move(calib); }

  /// Process a single hit group
  /// \param hits Container with TPC hit groups
  /// \param eventID ID of the event to be processed
  /// \param sourceID ID of the source to be processed
  void process(const std::vector<o2::tpc::HitGroup>& hits, const int eventID,
               const int sourceID = 0);

  /// Flush the data
  /// \param digits Container for the digits
  /// \param labels Container for the MC labels
  /// \param commonModeOutput Output container for the common mode
  /// \param finalFlush Flag whether the whole container is dumped
  void flush(std::vector<o2::tpc::Digit>& digits,
             o2::dataformats::MCTruthContainer<o2::MCCompLabel>& labels,
             std::vector<o2::tpc::CommonMode>& commonModeOutput, bool finalFlush = false);

  /// Set the sector to be processed
  /// \param sec Sector to be processed
  void setSector(Sector sec)
  {
    mSector = sec;
    mDigitContainer.reset();
  }

  /// Set the start time of the first event
  /// \param time Time of the first event
  void setStartTime(double time);

  /// Set mOutputDigitTimeOffset
  void setOutputDigitTimeOffset(double offset) { mOutputDigitTimeOffset = offset; }

  /// Set the time of the event to be processed
  /// \param time Time of the event
  void setEventTime(double time) { mEventTime = time; }

  /// Switch for triggered / continuous readout
  /// \param isContinuous - false for triggered readout, true for continuous readout
  void setContinuousReadout(bool isContinuous) { mIsContinuous = isContinuous; }

  /// Option to retrieve triggered / continuous readout
  /// \return true for continuous readout
  bool isContinuousReadout() { return mIsContinuous; }

  /// Enable the use of space-charge distortions and provide space-charge density histogram as input
  /// \param distortionType select the type of space-charge distortions (constant or realistic)
  /// \param hisInitialSCDensity optional space-charge density histogram to use at the beginning of the simulation
  /// \param nZSlices number of grid points in z, must be (2**N)+1
  /// \param nPhiBins number of grid points in phi
  /// \param nRBins number of grid points in r, must be (2**N)+1
  void setUseSCDistortions(const SCDistortionType& distortionType, const TH3* hisInitialSCDensity);
  /// Enable the use of space-charge distortions and provide SpaceCharge object as input
  /// \param spaceCharge spaceCharge object, not owned: the caller (e.g. the DPL CCDB cache) keeps it alive
  void setUseSCDistortions(SC* spaceCharge);

  /// \param spaceCharge spaceCharge object of the derivative map, not owned: the caller keeps it alive
  void setSCDistortionsDerivative(SC* spaceCharge);

  /// Enable the use of space-charge distortions by providing global distortions and global corrections stored in a ROOT file
  /// The storage of the values should be done by the methods provided in the SpaceCharge class
  /// \param file containing distortions
  void setUseSCDistortions(std::string_view finp);

  void setVDrift(float v) { mVDrift = v; }
  void setTDriftOffset(float t) { mTDriftOffset = t; }

  void setDistortionScaleType(int distortionScaleType) { mDistortionScaleType = distortionScaleType; }
  int getDistortionScaleType() const { return mDistortionScaleType; }
  void setLumiScaleFactor();
  void setMeanLumiDistortions(float meanLumi);
  void setMeanLumiDistortionsDerivative(float meanLumi);

  /// method of recalculateDistortions()
  /// \param method 0: invert the average and the derivative distortions to corrections and invert the scaled corrections C_avg + s * C_der to distortions,
  ///               1: invert only the derivative distortions and apply the scaled derivative corrections directly to the average distortions (SpaceCharge::scaleGlobalDistWithDerivativeCorr).
  ///               Other values are a fatal error
  void setRecalcDistortionsMethod(int method);
  int getRecalcDistortionsMethod() const { return mRecalcDistortionsMethod; }

  /// in case of scaled distortions, the distortions can be recalculated to ensure consistent distortions and corrections
  void recalculateDistortions();

  /// Use the distortion maps and scaling of another digitizer, which keeps ownership of the maps
  void setSCDistortionsFrom(const Digitizer& other);

  /// Use digitizer-owned random rings filled from seed and positioned per sector and timeframe in init(),
  /// so that the digits of a sector do not depend on which sectors were processed before.
  /// All sectors share the ring contents and differ in the start positions, as with the singleton rings.
  /// \param seed base seed, typically DigiParams.seed
  void setUseSectorSeeding(ULong64_t seed);

  /// Set the timeframe identifier that enters the sector seeding
  void setSeedingTimeframe(ULong64_t timeframe) { mSeedingTimeframe = timeframe; }

  /// Use copies of the sector-seeding random rings of another digitizer, which fills them if needed
  void setSectorSeedingFrom(Digitizer& other);

  /// Whether flush() also flushes the process-wide debug streamer
  void setFlushDebugStreamer(bool flush) { mFlushDebugStreamer = flush; }

  /// Apply the gain map for MC (TPC/Calib/PadGainFullMC) instead of the one of the reconstruction (TPC/Calib/PadGainFull)
  void setUseGainMapMC(bool use) { mUseGainMapMC = use; }

 private:
  /// Fill the random rings of the sector seeding, if not done yet
  void initSectorSeeding();
  /// the calibration snapshot, read from the CDBInterface if none was set
  const DigitizerCalibrations& calibrations();

  ElectronTransport& electronTransport();
  GEMAmplification& gemAmplification();
  SAMPAProcessing& sampaProcessing();

  std::unique_ptr<ElectronTransport> mElectronTransport; //!< Digitizer-owned instance with sector seeding, else the singleton is used
  std::unique_ptr<GEMAmplification> mGEMAmplification;   //!< Digitizer-owned instance with sector seeding, else the singleton is used
  std::unique_ptr<SAMPAProcessing> mSAMPAProcessing;     //!< Digitizer-owned instance with sector seeding, else the singleton is used
  ULong64_t mSeed = 0;                                   //!< Base seed for sector seeding
  ULong64_t mSeedingTimeframe = 0;                       //!< Timeframe identifier for sector seeding
  bool mUseSectorSeeding = false;                        //!< Whether sector seeding is used
  bool mFlushDebugStreamer = true;                       //!< Whether flush() flushes the debug streamer
  bool mUseGainMapMC = false;                            //!< Whether the gain map for MC is applied instead of the one of the reconstruction

  std::shared_ptr<const DigitizerCalibrations> mCalibrations; //!< Calibration snapshot used by init()

  DigitContainer mDigitContainer;        ///< Container for the Digits
  std::vector<float> mSignalArray;       //!< Workspace for the shaped signal of one electron
  std::unique_ptr<SC> mSpaceChargeOwned; //!< Distortions created by the digitizer itself
  SC* mSpaceCharge = nullptr;            //!< Handler of full distortions (static + IR dependant), owned by mSpaceChargeOwned or by the caller
  SC* mSpaceChargeDer = nullptr;         //!< Handler of reference static distortions, owned by the caller
  Sector mSector = -1;                   ///< ID of the currently processed sector
  double mEventTime = 0.f;               ///< Time of the currently processed event
  double mOutputDigitTimeOffset = 0;     ///< Time of the first IR sampled in the digitizer
  float mVDrift = 0;                     ///< VDrift for current timestamp
  float mTDriftOffset = 0;               ///< drift time additive offset in \mus
  bool mIsContinuous;                    ///< Switch for continuous readout
  bool mUseSCDistortions = false;        ///< Flag to switch on the use of space-charge distortions
  int mDistortionScaleType = 0;          ///< type=0: no scaling of distortions, type=1 distortions without any scaling, type=2 distortions scaling with lumi
  float mLumiScaleFactor = 0;            ///< value used to scale the derivative map
  bool mUseScaledDistortions = false;    ///< whether the distortions are already scaled
  int mRecalcDistortionsMethod = 1;      ///< method of recalculateDistortions(): 0 = inversion of the scaled corrections, 1 = derivative corrections applied to the distortions
  ClassDefNV(Digitizer, 5);
};
} // namespace tpc
} // namespace o2

#endif // ALICEO2_TPC_Digitizer_H_

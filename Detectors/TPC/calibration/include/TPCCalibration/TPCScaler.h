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

/// \file TPCScaler.h
/// \author Matthias Kleiner <mkleiner@ikf.uni-frankfurt.de>

#ifndef ALICEO2_TPC_TPCSCALER
#define ALICEO2_TPC_TPCSCALER

#include "DataFormatsTPC/Defs.h"
#include <vector>

class TTree;

namespace o2::tpc
{

/*
Class for storing the scalers which are used to calculate an estimate for the mean space-charge density for the last ion drift time
*/

struct TPCScalerWeights {
  /// \return weight for the time deltaTime relative to the timestamp; 1 if deltaTime is outside the stored weights (see isInRange)
  float getWeight(float deltaTime) const;
  /// \return true if the stored weights cover deltaTime
  bool isInRange(float deltaTime) const;
  bool isValid() const { return (mSamplingTimeMS > 0 && !mWeights.empty()); }
  float getDurationMS() const { return mSamplingTimeMS * mWeights.size(); }

  /// component of the correction for which the weights at the |z| nodes are used
  enum Component : int {
    XY = 0, ///< corrections in x and y
    Z = 1,  ///< correction in z
    NComponents = 2
  };

  /// \return true if there are weights which depend on the drift length: nodes in ascending order, with weights for one side (used for both) or for two sides
  bool hasNodes() const;
  int getNNodes() const { return mAbsZNodes.size(); }

  /// set the weights which depend on the drift length, after mWeights: they have the same time sampling
  /// \param absZ |z| of the nodes in cm, ascending
  /// \param weights weights in the order [side][component][node][time], for one side (used for both) or for two sides
  /// \return false if the sizes or the order are not consistent, a value is not finite or the sum of the weights of a node is not positive; the weights are not changed then
  bool setNodes(const std::vector<float>& absZ, const std::vector<float>& weights);

  /// \return weight of a node for the time deltaTime relative to the timestamp, see getWeight(float)
  /// \param side side of the TPC which is corrected
  float getWeight(float deltaTime, o2::tpc::Side side, Component component, int node) const { return interpolate(getNodeWeights(side, component, node), deltaTime); }

  float mSamplingTimeMS = -1;       ///< sampling of the stored weights
  float mFirstTimeStampMS = 0;      ///< first timestamp
  std::vector<float> mWeights;      ///< stored weights
  std::vector<float> mAbsZNodes;    ///< |z| nodes in cm of the weights which depend on the drift length (empty: mWeights are used for all drift lengths)
  std::vector<float> mWeightsNodes; ///< weights [side][component][node][time] at the |z| nodes, time sampling as mWeights

 private:
  static bool isConsistent(const std::vector<float>& absZ, const std::vector<float>& weights, size_t nTimes);
  const float* getNodeWeights(o2::tpc::Side side, Component component, int node) const;
  float interpolate(const float* weights, float deltaTime) const;

  ClassDefNV(TPCScalerWeights, 2);
};

class TPCScaler
{
 public:
  /// default constructor
  TPCScaler() = default;

  /// default move assignment
  TPCScaler& operator=(TPCScaler&& other) = default;

  /// \return returns number of stored TPC scaler values
  int getNValues(o2::tpc::Side side) const { return (side == o2::tpc::Side::A ? mScalerA.size() : mScalerC.size()); }

  /// set TPC scalers
  /// \param values scaling values
  void setScaler(const std::vector<float>& values, const o2::tpc::Side side) { (side == o2::tpc::Side::A ? (mScalerA = values) : (mScalerC = values)); }

  /// \return returns ion drift time in ms
  void setIonDriftTimeMS(float ionDriftTimeMS) { mIonDriftTimeMS = ionDriftTimeMS; }

  /// \return returns run number for which this object is valid
  void setRun(int run) { mRun = run; }

  /// \param firstTFOrbit first TF orbit of first data
  void setFirstTFOrbit(unsigned int firstTFOrbit) { mFirstTFOrbit = firstTFOrbit; }

  /// \param timeStampMS first time in ms
  void setStartTimeStampMS(double timeStampMS) { mTimeStampMS = timeStampMS; }

  /// \param integrationTimeMS integration time for each scaler value
  void setIntegrationTimeMS(float integrationTimeMS) { mIntegrationTimeMS = integrationTimeMS; }

  /// dump this object to a file
  /// \param file output file
  void dumpToFile(const char* file, const char* name);

  /// dump this object to a file for a given time range
  /// \param file output file
  /// \param startTime start time stamp in ms of the dumped object
  /// \param endTime end time stamp in ms of the dumped object (if endTimeMS=-1 the end of the stored data is used)
  void dumpToFile(const char* file, const char* name, double startTimeMS, double endTimeMS);

  /// dump this object to several file each containing the scalers for n minutes
  /// \param file output file
  /// \param minutesPerObject minutes each output file is covering
  /// \param marginMS additional margin to the beginning of each object (should be >= getIonDriftTimeMS())
  /// \param marginCCDBMinutes margin for CCDB timestamp
  void dumpToFileSlices(const char* file, const char* name, int minutesPerObject, float marginMS = 500, float marginCCDBMinutes = 1);

  /// load parameters from input file (which were written using the writeToFile method)
  /// \param inpf input file
  void loadFromFile(const char* inpf, const char* name);

  /// set this object from input tree
  void setFromTree(TTree& tpcScalerTree);

  /// \return returns stored scalers for given side and data index
  float getScalers(unsigned int idx, o2::tpc::Side side) const { return (side == o2::tpc::Side::A) ? mScalerA[idx] : mScalerC[idx]; }

  /// \return returns stored scalers for given side
  const auto& getScalers(o2::tpc::Side side) const { return (side == o2::tpc::Side::A) ? mScalerA : mScalerC; }

  /// \return returns ion drift time in ms
  float getIonDriftTimeMS() const { return mIonDriftTimeMS; }

  /// \return returns run number for which this object is valid
  int getRun() const { return mRun; }

  /// \return returns first TF orbit of first data
  unsigned int getFirstTFOrbit() const { return mFirstTFOrbit; }

  /// \return return first time in ms
  double getStartTimeStampMS() const { return mTimeStampMS; }

  /// \return return end time in ms
  double getEndTimeStampMS(o2::tpc::Side side) const { return mTimeStampMS + getDurationMS(side); }

  /// \return returns integration time for each scaler value
  float getIntegrationTimeMS() const { return mIntegrationTimeMS; }

  /// \return returns numbers of scalers for one ion drift time
  int getNValuesIonDriftTime() const { return mIonDriftTimeMS / mIntegrationTimeMS + 0.5; }

  /// \return returns mean scaler value for last ion drift time
  /// \param timestamp timestamp for which the last values are used to calculate the mean
  float getMeanScaler(double timestamp, o2::tpc::Side side) const;

  /// mean scaler values (average of both sides) for the last ion drift time with the weights at each |z| node, see TPCScalerWeights
  /// \param timestamp timestamp for which the last values are used to calculate the mean
  /// \param side side of the TPC which is corrected
  /// \return one value per node; empty if there are no such weights or if the stored scalers do not cover the time range of the weights
  std::vector<float> getMeanScalerNodes(double timestamp, o2::tpc::Side side, TPCScalerWeights::Component component) const;

  /// \return returns duration in ms for which the scalers are defined
  float getDurationMS(o2::tpc::Side side) const { return mIntegrationTimeMS * getNValues(side); }

  /// clamp scaler values
  /// \param minThreshold minimum accepted scaler value
  /// \param maxThreshold maximum accepted scaler value
  void clampScalers(float minThreshold, float maxThreshold, Side side);

  /// setting the weights for the scalers
  void setScalerWeights(const TPCScalerWeights& weights) { mScalerWeights = weights; }

  /// \return returns stored weights for TPC scalers
  const auto& getScalerWeights() const { return mScalerWeights; }

  /// enable usage of weights
  void useWeights(bool useWeights) { mUseWeights = useWeights; }

  /// return if weights are used
  bool weightsUsed() const { return mUseWeights; }

 private:
  float mIonDriftTimeMS{200};        ///< ion drift time in ms
  int mRun{};                        ///< run for which this object is valid
  unsigned int mFirstTFOrbit{};      ///< first TF orbit of the stored scalers
  double mTimeStampMS{};             ///< time stamp of the first stored values
  float mIntegrationTimeMS{1.};      ///< integration time for each stored value in ms
  std::vector<float> mScalerA{};     ///< TPC scaler for A-side
  std::vector<float> mScalerC{};     ///< TPC scaler for C-side
  TPCScalerWeights mScalerWeights{}; ///< weights for the scalers for A-side
  bool mUseWeights{false};           ///< use weights when calculating the mean scaler

  /// range of the scaler values for the last ion drift time
  /// \return false if there are not enough values
  bool getIndexRange(double timestamp, o2::tpc::Side side, int& firstIdx, int& lastIdx) const;

  // get index to data for given timestamp
  int getDataIdx(double timestamp) const { return (timestamp - mTimeStampMS) / mIntegrationTimeMS + 0.5; }

  ClassDefNV(TPCScaler, 2);
};

} // namespace o2::tpc
#endif

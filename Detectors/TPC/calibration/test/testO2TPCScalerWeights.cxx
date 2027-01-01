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
/// \file testO2TPCScalerWeights.cxx
/// \brief test the weights of the TPC scalers which depend on the drift length

#define BOOST_TEST_MODULE Test TPC ScalerWeights
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>
#include "TMemFile.h"
#include "TPCCalibration/TPCScaler.h"

namespace o2::tpc
{

constexpr double StartTime = 1.7e12; // ms
constexpr int NTimes = 200;          // samples of the weights, 1 ms each

/// weights which rise linearly up to the timestamp, as mWeights
TPCScalerWeights makeWeights()
{
  TPCScalerWeights weights;
  weights.mSamplingTimeMS = 1.f;
  weights.mFirstTimeStampMS = -NTimes;
  for (int i = 0; i < NTimes; ++i) {
    weights.mWeights.emplace_back(0.01f + 0.001f * i);
  }
  return weights;
}

/// weights which select the scaler value of one time: 'age' ms before the timestamp
void addDelta(std::vector<float>& weights, int age)
{
  std::vector<float> values(NTimes, 0.f);
  values[NTimes - age] = 1.f;
  weights.insert(weights.end(), values.begin(), values.end());
}

/// scaler values which identify time and side: 0, 1, 2 ... on the A side, 1000 more on the C side
void fillScaler(TPCScaler& scaler, const TPCScalerWeights& weights, int nValues = 2000)
{
  std::vector<float> valuesA, valuesC;
  for (int i = 0; i < nValues; ++i) {
    valuesA.emplace_back(i);
    valuesC.emplace_back(i + 1000);
  }
  scaler.setStartTimeStampMS(StartTime);
  scaler.setIntegrationTimeMS(1.f);
  scaler.setScaler(valuesA, Side::A);
  scaler.setScaler(valuesC, Side::C);
  scaler.setIonDriftTimeMS(NTimes);
  scaler.setScalerWeights(weights);
  scaler.useWeights(true);
}

BOOST_AUTO_TEST_CASE(NoNodes_test)
{
  TPCScaler scaler;
  fillScaler(scaler, makeWeights());
  BOOST_CHECK(!scaler.getScalerWeights().hasNodes());
  BOOST_CHECK(scaler.getMeanScalerNodes(StartTime + 500, Side::A, TPCScalerWeights::XY).empty());
}

BOOST_AUTO_TEST_CASE(SameWeights_test)
{
  // the weights for all drift lengths at every node: the mean scaler
  auto weights = makeWeights();
  std::vector<float> nodeWeights;
  for (int i = 0; i < 3 * TPCScalerWeights::NComponents; ++i) {
    nodeWeights.insert(nodeWeights.end(), weights.mWeights.begin(), weights.mWeights.end());
  }
  BOOST_REQUIRE(weights.setNodes({10.f, 100.f, 200.f}, nodeWeights));
  TPCScaler scaler;
  fillScaler(scaler, weights);
  for (const double time : {200., 500., 777.3, 2000.}) {
    const float expected = (scaler.getMeanScaler(StartTime + time, Side::A) + scaler.getMeanScaler(StartTime + time, Side::C)) / 2;
    for (const auto side : {Side::A, Side::C}) {
      for (const auto component : {TPCScalerWeights::XY, TPCScalerWeights::Z}) {
        const auto mean = scaler.getMeanScalerNodes(StartTime + time, side, component);
        BOOST_REQUIRE(mean.size() == 3);
        for (const auto value : mean) {
          BOOST_CHECK_CLOSE(value, expected, 1.e-4f);
        }
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(NodesComponentsSides_test)
{
  // each node, component and side selects another time: checks the order of the stored weights
  for (const int nSides : {1, 2}) {
    auto weights = makeWeights();
    std::vector<float> nodeWeights;
    auto getAge = [](int side, int component, int node) { return 5 + 50 * side + 20 * component + 3 * node; };
    for (int side = 0; side < nSides; ++side) {
      for (int component = 0; component < TPCScalerWeights::NComponents; ++component) {
        for (int node = 0; node < 2; ++node) {
          addDelta(nodeWeights, getAge(side, component, node));
        }
      }
    }
    BOOST_REQUIRE(weights.setNodes({50.f, 150.f}, nodeWeights));
    TPCScaler scaler;
    fillScaler(scaler, weights);
    for (const auto side : {Side::A, Side::C}) {
      for (const auto component : {TPCScalerWeights::XY, TPCScalerWeights::Z}) {
        const auto mean = scaler.getMeanScalerNodes(StartTime + 600, side, component);
        BOOST_REQUIRE(mean.size() == 2);
        for (int node = 0; node < 2; ++node) {
          // average of the scalers of both sides: 1000 / 2 more than on the A side
          BOOST_CHECK_CLOSE(mean[node], 600.f - getAge(nSides == 2 ? side : 0, component, node) + 500.f, 1.e-3f);
        }
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(NotCovered_test)
{
  auto weights = makeWeights();
  std::vector<float> nodeWeights;
  addDelta(nodeWeights, 10);
  addDelta(nodeWeights, 20);
  BOOST_REQUIRE(weights.setNodes({100.f}, nodeWeights));
  TPCScaler scaler;
  fillScaler(scaler, weights);
  BOOST_CHECK(!scaler.getMeanScalerNodes(StartTime + 500, Side::A, TPCScalerWeights::Z).empty());
  // less data before the timestamp than the weights need, and after the end of the data
  BOOST_CHECK(scaler.getMeanScalerNodes(StartTime + 100, Side::A, TPCScalerWeights::Z).empty());
  BOOST_CHECK(scaler.getMeanScalerNodes(StartTime + 2100, Side::A, TPCScalerWeights::Z).empty());
  // more scaler values than the weights cover
  scaler.setIonDriftTimeMS(NTimes + 5);
  BOOST_CHECK(scaler.getMeanScalerNodes(StartTime + 500, Side::A, TPCScalerWeights::Z).empty());
}

BOOST_AUTO_TEST_CASE(FineSampling_test)
{
  // weights with a finer sampling than the scaler values: the rounding of the range must not reject a timestamp
  TPCScalerWeights weights;
  weights.mSamplingTimeMS = 0.1f;
  weights.mFirstTimeStampMS = -NTimes;
  weights.mWeights.resize(10 * NTimes, 1.f);
  BOOST_REQUIRE(weights.setNodes({100.f}, std::vector<float>(2 * 10 * NTimes, 1.f)));
  TPCScaler scaler;
  fillScaler(scaler, weights);
  for (const double time : {777., 777.3, 777.49, 777.51, 777.7}) {
    const auto mean = scaler.getMeanScalerNodes(StartTime + time, Side::A, TPCScalerWeights::XY);
    BOOST_REQUIRE(mean.size() == 1);
    BOOST_CHECK_SMALL(mean[0] - float(time - 100. + 500.), 1.1f);
  }
}

BOOST_AUTO_TEST_CASE(Inconsistent_test)
{
  auto weights = makeWeights();
  const std::vector<float> values(2 * 2 * NTimes, 1.f); // two nodes, one side
  BOOST_CHECK(!weights.setNodes({50.f}, {}));
  BOOST_CHECK(!weights.setNodes({50.f, 100.f, 150.f}, values));
  BOOST_CHECK(!weights.setNodes({100.f, 50.f}, values));
  BOOST_CHECK(!TPCScalerWeights().setNodes({50.f, 100.f}, values));
  auto valuesNaN = values;
  valuesNaN[7] = NAN;
  BOOST_CHECK(!weights.setNodes({50.f, 100.f}, valuesNaN));
  BOOST_CHECK(!weights.setNodes({50.f, NAN}, values));
  // the weights of one node are all zero
  auto valuesZero = values;
  std::fill(valuesZero.begin() + NTimes, valuesZero.begin() + 2 * NTimes, 0.f);
  BOOST_CHECK(!weights.setNodes({50.f, 100.f}, valuesZero));
  BOOST_CHECK(!weights.hasNodes());
  BOOST_CHECK(weights.setNodes({50.f, 100.f}, values));
  BOOST_CHECK(weights.hasNodes());
}

BOOST_AUTO_TEST_CASE(WriteRead_test)
{
  auto weights = makeWeights();
  std::vector<float> nodeWeights;
  addDelta(nodeWeights, 10);
  addDelta(nodeWeights, 20);
  BOOST_REQUIRE(weights.setNodes({100.f}, nodeWeights));
  TMemFile file("testO2TPCScalerWeights.root", "RECREATE");
  file.WriteObject(&weights, "weights");
  std::unique_ptr<TPCScalerWeights> read(file.Get<TPCScalerWeights>("weights"));
  BOOST_REQUIRE(read);
  BOOST_CHECK(read->hasNodes());
  BOOST_CHECK(read->mWeights == weights.mWeights);
  BOOST_CHECK(read->mAbsZNodes == weights.mAbsZNodes);
  BOOST_CHECK(read->mWeightsNodes == weights.mWeightsNodes);
}

} // namespace o2::tpc

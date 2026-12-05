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

#ifndef GPUCA_STANDALONE
#include "Rtypes.h"
#include "TFile.h"
#endif
#include "CalibdEdxTrackTopologyPol.h"

#include <cstddef>
#include <string>

using namespace o2::tpc;

#if !defined(GPUCA_STANDALONE) // code invisible on GPU and in the standalone compilation
#include "NDPiecewisePolynomials.inc"
void CalibdEdxTrackTopologyPol::dumpToTree(const uint32_t nSamplingPoints[/* Dim */], const char* outName) const
{
  for (int32_t j = 0; j < 2; j++) { // qMax, then qTot
    for (uint32_t i = 0; i < FFits; i++) {
      (j ? mCalibPolsqTot : mCalibPolsqMax)[i].dumpToTree(nSamplingPoints, outName, getPolyName(i, j ? ChargeType::Tot : ChargeType::Max).data(), false);
    }
  }
}
#endif

void CalibdEdxTrackTopologyPol::cloneFromObject(const CalibdEdxTrackTopologyPol& obj, char* newFlatBufferPtr)
{
  const char* oldFlatBufferPtr = obj.mFlatBufferPtr;
  FlatObject::cloneFromObject(obj, newFlatBufferPtr);

  for (int32_t j = 0; j < 2; j++) { // qTot, then qMax
    auto* pols = j ? mCalibPolsqMax : mCalibPolsqTot;
    const auto* objPols = j ? obj.mCalibPolsqMax : obj.mCalibPolsqTot;
    for (uint32_t i = 0; i < FFits; i++) {
      pols[i].cloneFromObject(objPols[i], FlatObject::relocatePointer(oldFlatBufferPtr, mFlatBufferPtr, objPols[i].getFlatBufferPtr()));
    }
  }

  for (int32_t i = 0; i < FFits; ++i) {
    mScalingFactorsqTot[i] = obj.mScalingFactorsqTot[i];
    mScalingFactorsqMax[i] = obj.mScalingFactorsqMax[i];
  }
}

void CalibdEdxTrackTopologyPol::moveBufferTo(char* newFlatBufferPtr)
{
  char* oldFlatBufferPtr = mFlatBufferPtr;
  FlatObject::moveBufferTo(newFlatBufferPtr);
  char* currFlatBufferPtr = mFlatBufferPtr;
  mFlatBufferPtr = oldFlatBufferPtr;
  setActualBufferAddress(currFlatBufferPtr);
}

void CalibdEdxTrackTopologyPol::destroy()
{
  for (uint32_t i = 0; i < FFits; i++) {
    mCalibPolsqTot[i].destroy();
    mCalibPolsqMax[i].destroy();
  }
  FlatObject::destroy();
}

void CalibdEdxTrackTopologyPol::setActualBufferAddress(char* actualFlatBufferPtr)
{
  FlatObject::setActualBufferAddress(actualFlatBufferPtr);
  size_t offset = 0;
  for (int32_t j = 0; j < 2; j++) { // qTot, then qMax
    auto* pols = j ? mCalibPolsqMax : mCalibPolsqTot;
    for (uint32_t i = 0; i < FFits; i++) {
      offset = alignSize(offset, pols[i].getBufferAlignmentBytes());
      pols[i].setActualBufferAddress(mFlatBufferPtr + offset);
      offset += pols[i].getFlatBufferSize();
    }
  }
}

void CalibdEdxTrackTopologyPol::setFutureBufferAddress(char* futureFlatBufferPtr)
{
  for (int32_t j = 0; j < 2; j++) { // qTot, then qMax
    auto* pols = j ? mCalibPolsqMax : mCalibPolsqTot;
    for (uint32_t i = 0; i < FFits; i++) {
      pols[i].setFutureBufferAddress(relocatePointer(mFlatBufferPtr, futureFlatBufferPtr, pols[i].getFlatBufferPtr()));
    }
  }
  FlatObject::setFutureBufferAddress(futureFlatBufferPtr);
}

void CalibdEdxTrackTopologyPol::construct()
{
  FlatObject::startConstruction();

  size_t buffSize = 0;
  size_t offsets[2][FFits];
  for (int32_t j = 0; j < 2; j++) { // qTot, then qMax
    auto* pols = j ? mCalibPolsqMax : mCalibPolsqTot;
    for (int32_t index = 0; index < FFits; ++index) {
      buffSize = alignSize(buffSize, pols[index].getBufferAlignmentBytes());
      offsets[j][index] = buffSize;
      buffSize += pols[index].getFlatBufferSize();
    }
  }

  FlatObject::finishConstruction(buffSize);

  for (int32_t j = 0; j < 2; j++) {
    auto* pols = j ? mCalibPolsqMax : mCalibPolsqTot;
    for (uint32_t i = 0; i < FFits; i++) {
      pols[i].moveBufferTo(mFlatBufferPtr + offsets[j][i]);
    }
  }
}

void CalibdEdxTrackTopologyPol::setDefaultPolynomials()
{
  for (int32_t i = 0; i < FFits; ++i) {
    const uint32_t n[FDim]{6, 5, 5, 5, 5};

    //                        z tan(theta) sin(phi) |relPad| relTime
    const float minqMax[FDim]{0, 0, 0, 0, -0.5f};
    const float maxqMax[FDim]{250, 1.5f, 0.9f, 0.5f, 0.5f};
    mCalibPolsqMax[i].init(minqMax, maxqMax, n);
    mCalibPolsqMax[i].setDefault();

    //                        z tan(theta) sin(phi) threshold <qTot>
    const float minqTot[FDim]{0, 0, 0, 2, 30};
    const float maxqTot[FDim]{250, 1.5f, 0.9f, 5, 200};
    mCalibPolsqTot[i].init(minqTot, maxqTot, n);
    mCalibPolsqTot[i].setDefault();
  }
  construct();
}

void CalibdEdxTrackTopologyPol::setFromContainer(const CalibdEdxTrackTopologyPolContainer& container)
{
  if (2 * FFits != container.mCalibPols.size()) {
    LOGP(warning, "wrong number of polynomials stored! this {} container {}", 2 * FFits, container.mCalibPols.size());
    return;
  }

  if (FFits != container.mScalingFactorsqMax.size() || FFits != container.mScalingFactorsqTot.size()) {
    LOGP(warning, "wrong number of scaling factors stored! this {} container {} / {}", FFits, container.mScalingFactorsqTot.size(), container.mScalingFactorsqMax.size());
    return;
  }

  for (int32_t i = 0; i < FFits; ++i) {
    mCalibPolsqTot[i].setFromContainer(container.mCalibPols[i]);
  }

  for (int32_t i = 0; i < FFits; ++i) {
    mCalibPolsqMax[i].setFromContainer(container.mCalibPols[FFits + i]);
  }

  for (int32_t i = 0; i < FFits; ++i) {
    mScalingFactorsqTot[i] = container.mScalingFactorsqTot[i];
    mScalingFactorsqMax[i] = container.mScalingFactorsqMax[i];
  }
  construct();
}

#ifndef GPUCA_STANDALONE

std::string CalibdEdxTrackTopologyPol::getPolyName(const int32_t region, const ChargeType charge)
{
  const std::string typeName[2] = {"qMax", "qTot"};
  const std::string polname = fmt::format("polynomial_{}_region{}", typeName[charge], region).data();
  return polname;
}

void CalibdEdxTrackTopologyPol::writeToFile(TFile& outf, const char* name) const
{
  CalibdEdxTrackTopologyPolContainer cont;
  cont.mCalibPols.reserve(2 * FFits);

  for (const auto& par : mCalibPolsqTot) {
    cont.mCalibPols.emplace_back(par.getContainer());
  }

  for (const auto& par : mCalibPolsqMax) {
    cont.mCalibPols.emplace_back(par.getContainer());
  }

  for (const auto par : mScalingFactorsqTot) {
    cont.mScalingFactorsqTot.emplace_back(par);
  }

  for (const auto par : mScalingFactorsqMax) {
    cont.mScalingFactorsqMax.emplace_back(par);
  }

  outf.WriteObject(&cont, name);
}

void CalibdEdxTrackTopologyPol::loadFromFile(const char* fileName, const char* name)
{
  TFile inpf(fileName, "READ");
  CalibdEdxTrackTopologyPolContainer* polTmp = nullptr;
  inpf.GetObject(name, polTmp);
  if (polTmp) {
    setFromContainer(*polTmp);
    delete polTmp;
  } else {
    LOGP(info, "couldnt load object {} from input file", name);
  }
}

void CalibdEdxTrackTopologyPol::setPolynomialsFromFile(TFile& inpf)
{
  for (int32_t ireg = 0; ireg < FFits; ++ireg) {
    const auto polnameqTot = getPolyName(ireg, ChargeType::Tot);
    mCalibPolsqTot[ireg].loadFromFile(inpf, polnameqTot.data());
    const auto polnameqMax = getPolyName(ireg, ChargeType::Max);
    mCalibPolsqMax[ireg].loadFromFile(inpf, polnameqMax.data());
  }
  construct();
}

#endif // GPUCA_STANDALONE

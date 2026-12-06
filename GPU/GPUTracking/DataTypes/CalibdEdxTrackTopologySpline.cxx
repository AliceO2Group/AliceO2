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

/// \file  dEdxCalibrationSplines.cxx
/// \brief Definition of dEdxCalibrationSplines class
///
/// \author  Matthias Kleiner <matthias.kleiner@cern.ch>

#if !defined(GPUCA_STANDALONE)
#include "TFile.h"
#endif
#include "CalibdEdxTrackTopologySpline.h"
#include <string>
#include <vector>

using namespace o2::gpu;
using namespace o2::tpc;

#if !defined(GPUCA_STANDALONE)
CalibdEdxTrackTopologySpline::CalibdEdxTrackTopologySpline(const char* dEdxSplinesFile, const char* name)
  : FlatObject()
{
  TFile dEdxFile(dEdxSplinesFile);
  setFromFile(dEdxFile, name);
}
#endif

CalibdEdxTrackTopologySpline::CalibdEdxTrackTopologySpline(const CalibdEdxTrackTopologySpline& obj)
  : FlatObject()
{
  /// Copy constructor
  this->cloneFromObject(obj, nullptr);
}

CalibdEdxTrackTopologySpline& CalibdEdxTrackTopologySpline::operator=(const CalibdEdxTrackTopologySpline& obj)
{
  /// Assignment operator
  this->cloneFromObject(obj, nullptr);
  return *this;
}

void CalibdEdxTrackTopologySpline::recreate(const int32_t nKnots[])
{
  /// Default constructor
  FlatObject::startConstruction();

  int32_t buffSize = 0;
  int32_t offsets[2][FSplines];
  for (int32_t j = 0; j < 2; j++) { // qMax, then qTot
    auto* splines = j ? mCalibSplinesqTot : mCalibSplinesqMax;
    for (uint32_t i = 0; i < FSplines; i++) {
      splines[i].recreate(nKnots);
      buffSize = alignSize(buffSize, splines[i].getBufferAlignmentBytes());
      offsets[j][i] = buffSize;
      buffSize += splines[i].getFlatBufferSize();
    }
  }

  FlatObject::finishConstruction(buffSize);

  for (int32_t j = 0; j < 2; j++) {
    auto* splines = j ? mCalibSplinesqTot : mCalibSplinesqMax;
    for (uint32_t i = 0; i < FSplines; i++) {
      splines[i].moveBufferTo(mFlatBufferPtr + offsets[j][i]);
    }
  }
}

void CalibdEdxTrackTopologySpline::cloneFromObject(const CalibdEdxTrackTopologySpline& obj, char* newFlatBufferPtr)
{
  /// See FlatObject for description

  const char* oldFlatBufferPtr = obj.mFlatBufferPtr;
  FlatObject::cloneFromObject(obj, newFlatBufferPtr);

  for (int32_t j = 0; j < 2; j++) { // qMax, then qTot
    auto* splines = j ? mCalibSplinesqTot : mCalibSplinesqMax;
    const auto* objSplines = j ? obj.mCalibSplinesqTot : obj.mCalibSplinesqMax;
    for (uint32_t i = 0; i < FSplines; i++) {
      splines[i].cloneFromObject(objSplines[i], FlatObject::relocatePointer(oldFlatBufferPtr, mFlatBufferPtr, objSplines[i].getFlatBufferPtr()));
    }
  }
  mMaxTanTheta = obj.mMaxTanTheta;
  mMaxSinPhi = obj.mMaxSinPhi;

  for (uint32_t i = 0; i < FSplines; ++i) {
    mScalingFactorsqTot[i] = obj.mScalingFactorsqTot[i];
    mScalingFactorsqMax[i] = obj.mScalingFactorsqMax[i];
  }
}

void CalibdEdxTrackTopologySpline::moveBufferTo(char* newFlatBufferPtr)
{
  /// See FlatObject for description
  char* oldFlatBufferPtr = mFlatBufferPtr;
  FlatObject::moveBufferTo(newFlatBufferPtr);
  char* currFlatBufferPtr = mFlatBufferPtr;
  mFlatBufferPtr = oldFlatBufferPtr;
  setActualBufferAddress(currFlatBufferPtr);
}

void CalibdEdxTrackTopologySpline::destroy()
{
  /// See FlatObject for description
  for (uint32_t i = 0; i < FSplines; i++) {
    mCalibSplinesqMax[i].destroy();
    mCalibSplinesqTot[i].destroy();
  }
  FlatObject::destroy();
}

void CalibdEdxTrackTopologySpline::setActualBufferAddress(char* actualFlatBufferPtr)
{
  /// See FlatObject for description

  FlatObject::setActualBufferAddress(actualFlatBufferPtr);
  int32_t offset = 0;
  for (int32_t j = 0; j < 2; j++) { // qMax, then qTot
    auto* splines = j ? mCalibSplinesqTot : mCalibSplinesqMax;
    for (uint32_t i = 0; i < FSplines; i++) {
      offset = alignSize(offset, splines[i].getBufferAlignmentBytes());
      splines[i].setActualBufferAddress(mFlatBufferPtr + offset);
      offset += splines[i].getFlatBufferSize();
    }
  }
}

void CalibdEdxTrackTopologySpline::setFutureBufferAddress(char* futureFlatBufferPtr)
{
  /// See FlatObject for description

  for (int32_t j = 0; j < 2; j++) { // qMax, then qTot
    auto* splines = j ? mCalibSplinesqTot : mCalibSplinesqMax;
    for (uint32_t i = 0; i < FSplines; i++) {
      splines[i].setFutureBufferAddress(relocatePointer(mFlatBufferPtr, futureFlatBufferPtr, splines[i].getFlatBufferPtr()));
    }
  }
  FlatObject::setFutureBufferAddress(futureFlatBufferPtr);
}

#if !defined(GPUCA_STANDALONE)

CalibdEdxTrackTopologySpline* CalibdEdxTrackTopologySpline::readFromFile(
  TFile& inpf, const char* name)
{
  /// read a class object from the file
  return FlatObject::readFromFile<CalibdEdxTrackTopologySpline>(inpf, name);
}

void CalibdEdxTrackTopologySpline::setFromFile(TFile& inpf, const char* name)
{
  LOGP(info, "Warnings when reading from file can be ignored");
  o2::tpc::CalibdEdxTrackTopologySpline* cont = readFromFile(inpf, name);
  if (!cont) {
    LOGP(error, "couldnt load object {} from input file", name);
    return;
  }
  *this = *cont;
  delete cont;
  LOGP(info, "CalibdEdxTrackTopologySpline sucessfully loaded from file");
}

int32_t CalibdEdxTrackTopologySpline::writeToFile(TFile& outf, const char* name)
{
  /// write a class object to the file
  LOGP(info, "Warnings when writting to file can be ignored");
  return FlatObject::writeToFile(*this, outf, name);
}

void CalibdEdxTrackTopologySpline::setDefaultSplines()
{
  FlatObject::startConstruction();

  int32_t buffSize = 0;
  int32_t offsets[2][FSplines];

  auto defaultF = [&](const double x[], double f[]) {
    f[0] = 1.f;
  };
  double xMin[FDimX]{};
  double xMax[FDimX]{};

  for (int32_t iDimX = 0; iDimX < FDimX; ++iDimX) {
    xMin[iDimX] = 0;
    xMax[iDimX] = 1;
  }

  for (int32_t j = 0; j < 2; j++) { // qMax, then qTot
    auto* splines = j ? mCalibSplinesqTot : mCalibSplinesqMax;
    for (uint32_t ireg = 0; ireg < FSplines; ++ireg) {
      SplineType splineTmp;
      splineTmp.approximateFunction(xMin, xMax, defaultF);
      splines[ireg] = splineTmp;
      buffSize = alignSize(buffSize, splines[ireg].getBufferAlignmentBytes());
      offsets[j][ireg] = buffSize;
      buffSize += splines[ireg].getFlatBufferSize();
    }
  }

  FlatObject::finishConstruction(buffSize);

  for (int32_t j = 0; j < 2; j++) {
    auto* splines = j ? mCalibSplinesqTot : mCalibSplinesqMax;
    for (uint32_t i = 0; i < FSplines; i++) {
      splines[i].moveBufferTo(mFlatBufferPtr + offsets[j][i]);
    }
  }
}

inline void CalibdEdxTrackTopologySpline::setRangesFromFile(TFile& inpf)
{
  std::vector<float>* tanThetaMax = nullptr;
  std::vector<float>* sinPhiMax = nullptr;
  inpf.GetObject("tanThetaMax", tanThetaMax);
  inpf.GetObject("sinPhiMax", sinPhiMax);
  if (tanThetaMax) {
    mMaxTanTheta = (*tanThetaMax).front();
    delete tanThetaMax;
  }
  if (sinPhiMax) {
    mMaxSinPhi = (*sinPhiMax).front();
    delete sinPhiMax;
  }
}

std::string CalibdEdxTrackTopologySpline::getSplineName(const int32_t region, const ChargeType charge)
{
  const std::string typeName[2] = {"qMax", "qTot"};
  const std::string polname = fmt::format("spline_{}_region{}", typeName[charge], region).data();
  return polname;
}

#endif

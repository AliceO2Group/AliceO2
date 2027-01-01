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

/// \file TPCFastSpaceChargeCorrectionHelper.cxx
/// \author Sergey Gorbunov

#include "TPCCalibration/TPCFastSpaceChargeCorrectionHelper.h"

#include "TPCBase/Mapper.h"
#include "TPCBase/PadRegionInfo.h"
#include "TPCBase/ParameterDetector.h"
#include "TPCBase/ParameterElectronics.h"
#include "TPCBase/ParameterGas.h"
#include "TPCBase/Sector.h"
#include "SpacePoints/TrackResiduals.h"
#include "SpacePoints/SpacePointsCalibConfParam.h"
#include "DataFormatsTPC/Defs.h"
#include "TPCFastTransform.h"
#include "ChebyshevFit1D.h"
#include "Spline2DHelper.h"
#include "Riostream.h"
#include <fairlogger/Logger.h>
#include <cmath>
#include <thread>
#include "TStopwatch.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"
#include "ROOT/TTreeProcessorMT.hxx"
#include <algorithm>
#include <sstream>

using namespace o2::gpu;

namespace o2
{
namespace tpc
{

TPCFastSpaceChargeCorrectionHelper* TPCFastSpaceChargeCorrectionHelper::sInstance = nullptr;

TPCFastSpaceChargeCorrectionHelper* TPCFastSpaceChargeCorrectionHelper::instance()
{
  // returns TPCFastSpaceChargeCorrectionHelper instance (singleton)
  if (!sInstance) {
    sInstance = new TPCFastSpaceChargeCorrectionHelper();
    sInstance->initGeometry();
  }
  return sInstance;
}

void TPCFastSpaceChargeCorrectionHelper::initGeometry()
{
  // initialize geometry

  const Mapper& mapper = Mapper::instance();

  const int nRows = mapper.getNumberOfRows();

  mGeo.startConstruction(nRows);

  auto& detParam = ParameterDetector::Instance();

  mGeo.setTPCzLength(detParam.TPClength);

  for (int iRow = 0; iRow < mGeo.getNumberOfRows(); iRow++) {
    Sector sector = 0;
    int regionNumber = 0;
    while (iRow >= mapper.getGlobalRowOffsetRegion(regionNumber) + mapper.getNumberOfRowsRegion(regionNumber)) {
      regionNumber++;
    }

    const PadRegionInfo& region = mapper.getPadRegionInfo(regionNumber);

    int nPads = mapper.getNumberOfPadsInRowSector(iRow);
    float padWidth = region.getPadWidth();

    const GlobalPadNumber pad = mapper.globalPadNumber(PadPos(iRow, nPads / 2));
    const PadCentre& padCentre = mapper.padCentre(pad);
    float xRow = padCentre.X();

    mGeo.setTPCrow(iRow, xRow, nPads, padWidth);
  }

  mGeo.finishConstruction();

  // check if calculated pad geometry is consistent with the map
  testGeometry(mGeo);

  mIsInitialized = 1;
}

void TPCFastSpaceChargeCorrectionHelper::setNthreads(int n)
{
  LOG(info) << "fast space charge correction helper: use " << n << ((n > 1) ? " cpu threads" : " cpu thread");
  mNthreads = (n > 0) ? n : 1;
}

void TPCFastSpaceChargeCorrectionHelper::setNthreadsToMaximum()
{
  /// sets number of threads to N cpu cores

  mNthreads = std::thread::hardware_concurrency();

  LOG(info) << "fast space charge correction helper: use " << mNthreads << ((mNthreads > 1) ? " cpu threads" : " cpu thread");

  if (mNthreads < 1) {
    mNthreads = 1;
  }
}

void TPCFastSpaceChargeCorrectionHelper::fillSpaceChargeCorrectionFromMap(TPCFastSpaceChargeCorrection& correction, bool processingInverseCorrection)
{
  // calculate correction map: dx,du,dv = ( origTransform() -> x,u,v) - fastTransformNominal:x,u,v
  // for the future: switch TOF correction off for a while

  TStopwatch watch;

  if (!mIsInitialized) {
    initGeometry();
  }

  if (!mCorrectionMap.isInitialized()) {
    correction.setNoCorrection();
    return;
  }

  LOG(info) << "fast space charge correction helper: init from data points";

  for (int sector = 0; sector < correction.getGeometry().getNumberOfSectors(); sector++) {

    auto myThread = [&](int iThread) {
      for (int row = iThread; row < correction.getGeometry().getNumberOfRows(); row += mNthreads) {

        TPCFastSpaceChargeCorrection::SplineType& spline = correction.getSplineForRow(row);
        Spline2DHelper<float> helper;
        std::vector<float> splineParameters;
        splineParameters.resize(spline.getNumberOfParameters());

        const std::vector<o2::gpu::TPCFastSpaceChargeCorrectionMap::CorrectionPoint>& data = mCorrectionMap.getPoints(sector, row);
        int nDataPoints = data.size();

        if (nDataPoints >= 4) {
          std::vector<double> pointGU(nDataPoints);
          std::vector<double> pointGV(nDataPoints);
          std::vector<double> pointWeight(nDataPoints);
          std::vector<double> pointCorr(3 * nDataPoints); // 3 dimensions
          for (int i = 0; i < nDataPoints; ++i) {
            o2::gpu::TPCFastSpaceChargeCorrectionMap::CorrectionPoint p = data[i];
            // not corrected grid coordinates
            float gu, gv, scale;
            correction.convLocalToGrid(sector, row, p.mY, p.mZ, gu, gv, scale);
            if (scale - 1.f > 1.e-6) { // point is outside the grid
              continue;
            }
            pointGU[i] = gu;
            pointGV[i] = gv;
            pointWeight[i] = p.mWeight;
            pointCorr[3 * i + 0] = p.mDx;
            pointCorr[3 * i + 1] = p.mDy;
            pointCorr[3 * i + 2] = p.mDz;
          }
          helper.approximateDataPoints(spline, splineParameters.data(), 0., spline.getGridX1().getUmax(), 0., spline.getGridX2().getUmax(), pointGU.data(),
                                       pointGV.data(), pointCorr.data(), pointWeight.data(), nDataPoints);
        } else {
          for (int i = 0; i < spline.getNumberOfParameters(); i++) {
            splineParameters[i] = 0.f;
          }
        }

        if (processingInverseCorrection) {
          float* splineX = correction.getCorrectionDataInvX(sector, row);
          float* splineYZ = correction.getCorrectionDataInvYZ(sector, row);
          for (int i = 0; i < spline.getNumberOfParameters() / 3; i++) {
            splineX[i] = splineParameters[3 * i + 0];
            splineYZ[2 * i + 0] = splineParameters[3 * i + 1];
            splineYZ[2 * i + 1] = splineParameters[3 * i + 2];
          }
        } else {
          float* splineXYZ = correction.getCorrectionData(sector, row);
          for (int i = 0; i < spline.getNumberOfParameters(); i++) {
            splineXYZ[i] = splineParameters[i];
          }
        }
      } // row
    }; // thread

    std::vector<std::thread> threads(mNthreads);

    // run n threads
    for (int i = 0; i < mNthreads; i++) {
      threads[i] = std::thread(myThread, i);
    }

    // wait for the threads to finish
    for (auto& th : threads) {
      th.join();
    }

  } // sector

  watch.Stop();

  LOGP(info, "Space charge correction tooks: {}s", watch.RealTime());
} // fillSpaceChargeCorrectionFromMap

std::unique_ptr<TPCFastSpaceChargeCorrection> TPCFastSpaceChargeCorrectionHelper::createFromGlobalCorrection(
  std::function<void(int sector, double gx, double gy, double gz,
                     double& dgx, double& dgy, double& dgz)>
    correctionGlobal,
  const int nKnotsY, const int nKnotsZ)
{
  /// creates TPCFastSpaceChargeCorrection object from a continious space charge correction in global coordinates

  auto correctionLocal = [&](int sector, int irow, double ly, double lz,
                             double& dlx, double& dly, double& dlz) {
    double lx = mGeo.getRowInfo(irow).x;
    float gx, gy, gz;
    mGeo.convLocalToGlobal(sector, lx, ly, lz, gx, gy, gz);
    double dgx, dgy, dgz;
    correctionGlobal(sector, gx, gy, gz, dgx, dgy, dgz);
    float lx1, ly1, lz1;
    mGeo.convGlobalToLocal(sector, gx + dgx, gy + dgy, gz + dgz, lx1, ly1, lz1);
    dlx = lx1 - lx;
    dly = ly1 - ly;
    dlz = lz1 - lz;
  };
  return std::move(createFromLocalCorrection(correctionLocal, nKnotsY, nKnotsZ));
}

std::unique_ptr<TPCFastSpaceChargeCorrection> TPCFastSpaceChargeCorrectionHelper::createFromLocalCorrection(
  std::function<void(int sector, int irow, double y, double z, double& dx, double& dy, double& dz)> correctionLocal,
  const int nKnotsY, const int nKnotsZ)
{
  /// creates TPCFastSpaceChargeCorrection object from a continious space charge correction in local coordinates

  LOG(info) << "fast space charge correction helper: create correction using " << mNthreads << " threads";

  std::unique_ptr<TPCFastSpaceChargeCorrection> correctionPtr(new TPCFastSpaceChargeCorrection);
  TPCFastSpaceChargeCorrection& correction = *correctionPtr;

  { // create a correction map

    if (!mIsInitialized) {
      initGeometry();
    }

    const int nRows = mGeo.getNumberOfRows();
    const int nCorrectionScenarios = nRows / 10 + 1;

    correction.startConstruction(mGeo, nCorrectionScenarios);

    // assign spline type for TPC rows
    for (int row = 0; row < mGeo.getNumberOfRows(); row++) {
      int scenario = row / 10;
      if (scenario >= nCorrectionScenarios) {
        scenario = nCorrectionScenarios - 1;
      }
      correction.setRowScenarioID(row, scenario);
    }

    for (int scenario = 0; scenario < nCorrectionScenarios; scenario++) {
      int row = scenario * 10;
      TPCFastSpaceChargeCorrection::SplineType spline;
      spline.recreate(nKnotsY, nKnotsZ);
      correction.setSplineScenario(scenario, spline);
    }
    correction.finishConstruction();
  }

  LOG(info) << "fast space charge correction helper: fill data points from an input SP correction function";

  {
    /// set space charge correction in the local coordinates
    /// as a continious function

    int nSectors = mGeo.getNumberOfSectors();
    int nRows = mGeo.getNumberOfRows();
    mCorrectionMap.init(nSectors, nRows);

    for (int iSector = 0; iSector < nSectors; iSector++) {

      auto myThread = [&](int iThread) {
        for (int iRow = iThread; iRow < nRows; iRow += mNthreads) {
          const auto& info = mGeo.getRowInfo(iRow);
          double dl = mGeo.getTPCzLength() / (6. * (nKnotsZ - 1));
          double dpad = info.maxPad / (6. * (nKnotsY - 1));
          for (double pad = 0; pad < info.maxPad + .5 * dpad; pad += dpad) {
            for (double l = 0.; l < mGeo.getTPCzLength() + .5 * dl; l += dl) {
              float y, z;
              mGeo.convPadDriftLengthToLocal(iSector, iRow, pad, l, y, z);
              double dx, dy, dz;
              correctionLocal(iSector, iRow, y, z, dx, dy, dz);
              mCorrectionMap.addCorrectionPoint(iSector, iRow,
                                                y, z, dx, dy, dz, 1.);
            }
          }
        } // row
      }; // thread

      std::vector<std::thread> threads(mNthreads);

      // run n threads
      for (int i = 0; i < mNthreads; i++) {
        threads[i] = std::thread(myThread, i);
      }

      // wait for the threads to finish
      for (auto& th : threads) {
        th.join();
      }

    } // sector

    fillSpaceChargeCorrectionFromMap(correction, false);
    initInverse(correction, false);
  }

  return std::move(correctionPtr);
} // createFromLocalCorrection

std::unique_ptr<TPCFastSpaceChargeCorrection> TPCFastSpaceChargeCorrectionHelper::createFromLocalCorrection(
  std::function<void(int sector, int irow, double y, double z, double& dx, double& dy, double& dz)> correctionLocal,
  const std::vector<double>& knotsY, const std::vector<double>& knotsZ)
{
  /// creates TPCFastSpaceChargeCorrection object from a continuous space charge correction in local coordinates,
  /// with irregular spline knots

  LOG(info) << "fast space charge correction helper: create correction with irregular knots using " << mNthreads << " threads";

  if (!mIsInitialized) {
    initGeometry();
  }

  // spline knots must be positioned on the grid with an integer internal coordinate:
  // the knot positioning accuracy is set to 0.1 * the smallest knot distance
  std::vector<int> knotsInt[2];
  for (int dim = 0; dim < 2; dim++) {
    const std::vector<double>& knots = (dim == 0) ? knotsY : knotsZ;
    if (knots.size() < 2) {
      LOG(error) << "fast space charge correction helper: at least 2 knots needed in " << (dim == 0 ? "y" : "z");
      return nullptr;
    }
    double minDistance = knots[1] - knots[0];
    for (size_t i = 2; i < knots.size(); i++) {
      minDistance = std::min(minDistance, knots[i] - knots[i - 1]);
    }
    if (!(minDistance > 0.)) {
      LOG(error) << "fast space charge correction helper: the knots in " << (dim == 0 ? "y" : "z") << " must be strictly increasing";
      return nullptr;
    }
    const double pitch = 0.1 * minDistance;
    for (const double knot : knots) {
      knotsInt[dim].push_back(int((knot - knots[0]) / pitch + 0.5));
    }
  }

  std::unique_ptr<TPCFastSpaceChargeCorrection> correctionPtr(new TPCFastSpaceChargeCorrection);
  TPCFastSpaceChargeCorrection& correction = *correctionPtr;

  { // create the correction object: one spline scenario for all rows
    correction.startConstruction(mGeo, 1);
    for (int row = 0; row < mGeo.getNumberOfRows(); row++) {
      correction.setRowScenarioID(row, 0);
    }
    TPCFastSpaceChargeCorrection::SplineType spline;
    spline.recreate(knotsInt[0].size(), knotsInt[0].data(), knotsInt[1].size(), knotsInt[1].data());
    correction.setSplineScenario(0, spline);
    correction.finishConstruction();
  }

  // sampling points, relative to the grid (0: the first knot, 1: the last one): 6 per knot interval
  std::vector<double> samplingPoints[2];
  for (int dim = 0; dim < 2; dim++) {
    const std::vector<int>& knots = knotsInt[dim];
    const double uMax = knots.back();
    for (size_t i = 0; i + 1 < knots.size(); i++) {
      for (int j = 0; j < 6; j++) {
        samplingPoints[dim].push_back((knots[i] + (knots[i + 1] - knots[i]) * j / 6.) / uMax);
      }
    }
    samplingPoints[dim].push_back(1.);
  }

  LOG(info) << "fast space charge correction helper: fill data points from an input SP correction function";

  const int nSectors = mGeo.getNumberOfSectors();
  const int nRows = mGeo.getNumberOfRows();
  mCorrectionMap.init(nSectors, nRows);

  for (int iSector = 0; iSector < nSectors; iSector++) {

    auto myThread = [&](int iThread) {
      for (int iRow = iThread; iRow < nRows; iRow += mNthreads) {
        const auto& rowInfo = mGeo.getRowInfo(iRow);
        for (const double pointY : samplingPoints[0]) {
          const double y = rowInfo.getYmin() + pointY * rowInfo.getYwidth();
          for (const double pointZ : samplingPoints[1]) {
            // z of the grid: 0 at the central electrode, mirrored on the C side
            const double z = (iSector < mGeo.getNumberOfSectorsA() ? 1. : -1.) * pointZ * mGeo.getTPCzLength();
            double dx;
            double dy;
            double dz;
            correctionLocal(iSector, iRow, y, z, dx, dy, dz);
            mCorrectionMap.addCorrectionPoint(iSector, iRow, y, z, dx, dy, dz, 1.);
          }
        }
      } // row
    }; // thread

    std::vector<std::thread> threads(mNthreads);

    // run n threads
    for (int i = 0; i < mNthreads; i++) {
      threads[i] = std::thread(myThread, i);
    }

    // wait for the threads to finish
    for (auto& th : threads) {
      th.join();
    }

  } // sector

  fillSpaceChargeCorrectionFromMap(correction, false);
  initInverse(correction, false);

  return correctionPtr;
} // createFromLocalCorrection with irregular knots

void TPCFastSpaceChargeCorrectionHelper::testGeometry(const TPCFastTransformGeo& geo) const
{
  const Mapper& mapper = Mapper::instance();

  if (geo.getNumberOfSectors() != Sector::MAXSECTOR) {
    LOG(fatal) << "Wrong number of sectors :" << geo.getNumberOfSectors() << " instead of " << Sector::MAXSECTOR << std::endl;
  }

  if (geo.getNumberOfRows() != mapper.getNumberOfRows()) {
    LOG(fatal) << "Wrong number of rows :" << geo.getNumberOfRows() << " instead of " << mapper.getNumberOfRows() << std::endl;
  }

  double maxDx = 0, maxDy = 0;

  for (int row = 0; row < geo.getNumberOfRows(); row++) {

    const int nPads = geo.getRowInfo(row).maxPad + 1;

    if (nPads != mapper.getNumberOfPadsInRowSector(row)) {
      LOG(fatal) << "Wrong number of pads :" << nPads << " instead of " << mapper.getNumberOfPadsInRowSector(row) << std::endl;
    }

    const double x = geo.getRowInfo(row).x;

    // check if calculated pad positions are equal to the real ones

    for (int pad = 0; pad < nPads; pad++) {
      const GlobalPadNumber p = mapper.globalPadNumber(PadPos(row, pad));
      const PadCentre& c = mapper.padCentre(p);
      float y, z;
      geo.convPadDriftLengthToLocal(0, row, pad, 0., y, z);
      const double dx = x - c.X();
      const double dy = y - (-c.Y()); // diferent sign convention for Y coordinate in the map

      if (fabs(dx) >= 1.e-6 || fabs(dy) >= 1.e-5) {
        LOG(warning) << "wrong calculated pad position:"
                     << " row " << row << " pad " << pad << " x calc " << x << " x in map " << c.X() << " dx " << (x - c.X())
                     << " y calc " << y << " y in map " << -c.Y() << " dy " << dy << std::endl;
      }
      if (fabs(maxDx) < fabs(dx)) {
        maxDx = dx;
      }
      if (fabs(maxDy) < fabs(dy)) {
        maxDy = dy;
      }
    }
  }

  if (fabs(maxDx) >= 1.e-4 || fabs(maxDy) >= 1.e-4) {
    LOG(fatal) << "wrong calculated pad position:"
               << " max Dx " << maxDx << " max Dy " << maxDy << std::endl;
  }
}

std::unique_ptr<o2::gpu::TPCFastSpaceChargeCorrection> TPCFastSpaceChargeCorrectionHelper::createFromTrackResiduals(
  const o2::tpc::TrackResiduals& trackResiduals, TTree* voxResTree, TTree* voxResTreeInverse, bool useSmoothed, bool invertSigns,
  TPCFastSpaceChargeCorrectionMap* fitPointsDirect,
  TPCFastSpaceChargeCorrectionMap* fitPointsInverse)
{
  // create o2::gpu::TPCFastSpaceChargeCorrection  from o2::tpc::TrackResiduals::VoxRes voxel tree

  LOG(info) << "fast space charge correction helper: create correction from track residuals using " << mNthreads << " threads";

  TStopwatch watch, watch1;

  std::unique_ptr<o2::gpu::TPCFastSpaceChargeCorrection> correctionPtr(new o2::gpu::TPCFastSpaceChargeCorrection);

  o2::gpu::TPCFastSpaceChargeCorrection& correction = *correctionPtr;

  auto* helper = o2::tpc::TPCFastSpaceChargeCorrectionHelper::instance();
  const o2::gpu::TPCFastTransformGeo& geo = helper->getGeometry();

  int nY2Xbins = trackResiduals.getNY2XBins();
  int nZ2Xbins = trackResiduals.getNZ2XBins();

  std::vector<double> knotsDouble[2];

  knotsDouble[0].reserve(nY2Xbins);
  knotsDouble[1].reserve(nZ2Xbins);

  // the spline knots, in the coordinate of the knot calculation below (y/x of row 0, z/x): the bin centres and widths of the voxels
  std::vector<double> binCentres[2];
  std::vector<double> binWidths[2];
  for (int i = 0; i < nY2Xbins; i++) {
    binCentres[0].push_back(trackResiduals.getY2X(0, i));
    binWidths[0].push_back(1. / trackResiduals.getDY2XI(0, i));
  }
  for (int i = 0; i < nZ2Xbins; i++) {
    binCentres[1].push_back(trackResiduals.getZ2X(i));
    binWidths[1].push_back(trackResiduals.getDZ2X(i));
  }
  // explicit knots (setY2XKnots / setZ2XKnots) are given in the coordinate of the voxel binning: y/x scaled to -1..1, z/x scaled to 0..1
  const double knotScale[2] = {trackResiduals.getMaxY2X(0), o2::tpc::SpacePointsCalibConfParam::Instance().maxZ2X};
  const std::vector<double>* explicitKnots[2] = {&mY2XKnots, &mZ2XKnots};

  for (int dim = 0; dim < 2; dim++) {
    const auto& centres = binCentres[dim];
    auto& knots = knotsDouble[dim];
    if (explicitKnots[dim]->empty()) {
      // default: to get enough measurements, a spline knot at every second bin, counted from both ends. Boundary bins are always included.
      for (int i = 0, j = int(centres.size()) - 1; i <= j; i += 2, j -= 2) {
        knots.push_back(centres[i]);
        if (j >= i + 1) {
          knots.push_back(centres[j]);
        }
      }
      continue;
    }
    // explicit knots: the spline of a row spans its first to its last bin centre, so those are knots and the others must lie between them.
    // A knot closer than half the narrowest voxel bin to its neighbouring knot is dropped: the knots are put on an integer grid with 1/10 of
    // the smallest knot distance as step, and the spline stores a table with one entry per grid step, so nearly coinciding knots would make
    // the correction object arbitrarily large
    const double first = centres.front();
    const double last = centres.back();
    const double eps = 1.e-6 * std::abs(last - first);
    const double minKnotDistance = 0.5 * *std::min_element(binWidths[dim].begin(), binWidths[dim].end());
    std::vector<double> innerKnots;
    int nOutside = 0;
    for (const double k : *explicitKnots[dim]) {
      const double u = k * knotScale[dim];
      if (u < first - eps || u > last + eps) {
        ++nOutside;
      } else {
        innerKnots.push_back(u);
      }
    }
    std::sort(innerKnots.begin(), innerKnots.end());
    int nTooClose = 0;
    knots.push_back(first);
    for (const double u : innerKnots) {
      if (std::abs(u - knots.back()) <= eps || std::abs(u - last) <= eps) {
        continue; // a repeated knot, or the first / the last bin centre given explicitly
      }
      if (u - knots.back() < minKnotDistance || last - u < minKnotDistance) {
        ++nTooClose;
        continue;
      }
      knots.push_back(u);
    }
    knots.push_back(last);
    if (nOutside > 0) {
      LOG(warning) << "fast space charge correction helper: " << nOutside << (dim == 0 ? " y/x" : " z/x") << " knots outside the first and the last bin centre dropped";
    }
    if (nTooClose > 0) {
      LOG(warning) << "fast space charge correction helper: " << nTooClose << (dim == 0 ? " y/x" : " z/x") << " knots closer than half the narrowest voxel bin ("
                   << minKnotDistance / knotScale[dim] << ") to the neighbouring knot dropped";
    }
    // a knot interval without a voxel centre (endpoints included) leaves the spline there without data
    for (size_t i = 1; i < knots.size(); i++) {
      const bool covered = std::any_of(centres.begin(), centres.end(), [&](double c) { return c >= knots[i - 1] - eps && c <= knots[i] + eps; });
      if (!covered) {
        LOG(warning) << "fast space charge correction helper: no " << (dim == 0 ? "y/x" : "z/x") << " voxel centre between the knots " << knots[i - 1] / knotScale[dim] << " and " << knots[i] / knotScale[dim];
      }
    }
  }
  LOG(info) << "fast space charge correction helper: " << knotsDouble[0].size() << " y/x knots for " << nY2Xbins << " bins (" << (mY2XKnots.empty() ? "default" : "explicit") << "), "
            << knotsDouble[1].size() << " z/x knots for " << nZ2Xbins << " bins (" << (mZ2XKnots.empty() ? "default" : "explicit") << ")";

  std::vector<int> knotsInt[2];

  for (int dim = 0; dim < 2; dim++) {
    auto& knotsD = knotsDouble[dim];
    std::sort(knotsD.begin(), knotsD.end());

    double pitch = knotsD[1] - knotsD[0]; // min distance between the knots
    for (int i = 2; i < knotsD.size(); i++) {
      double d = knotsD[i] - knotsD[i - 1];
      if (d < pitch) {
        pitch = d;
      }
    }
    // spline knots must be positioned on the grid with an integer internal coordinate
    // we set the knot positioning accuracy to 0.1*pitch
    pitch = 0.1 * pitch;
    auto& knotsI = knotsInt[dim];
    knotsI.reserve(knotsD.size());
    double u0 = knotsD[0];
    double u1 = knotsD[knotsD.size() - 1];
    for (auto& u : knotsD) {
      u -= u0;
      int iu = int(u / pitch + 0.5);
      knotsI.push_back(iu);
      // debug printout: corrected vs original knot positions, scaled to [-1,1] interval
      double uorig = u / (u1 - u0) * 2 - 1.;
      u = (iu * pitch) / (u1 - u0) * 2 - 1.;
      LOG(info) << "TPC SC splines: convert " << (dim == 0 ? "y" : (dim == 1 ? "z" : "-z")) << " bin to the knot: " << uorig << " -> " << u << " -> " << iu;
    }

    if (knotsI.size() < 2) { // minimum 2 knots
      knotsI.clear();
      knotsI.push_back(0);
      knotsI.push_back(1);
    }
  }

  auto& yKnotsInt = knotsInt[0];
  auto& zKnotsInt = knotsInt[1];

  int nKnotsY = yKnotsInt.size();
  int nKnotsZ = zKnotsInt.size();

  // std::cout << "n knots Y: " << nKnotsY << std::endl;
  // std::cout << "n knots Z: " << nKnotsZA << ",  " << nKnotsZC << std::endl;

  const int nRows = geo.getNumberOfRows();
  const int nSectors = geo.getNumberOfSectors();

  { // create the correction object

    const int nCorrectionScenarios = 1;

    correction.startConstruction(geo, nCorrectionScenarios);

    // init rows
    for (int row = 0; row < geo.getNumberOfRows(); row++) {
      correction.setRowScenarioID(row, 0);
    }

    { // init spline scenario
      TPCFastSpaceChargeCorrection::SplineType spline;
      spline.recreate(nKnotsY, &yKnotsInt[0], nKnotsZ, &zKnotsInt[0]);
      correction.setSplineScenario(0, spline);
    }
    correction.finishConstruction();
  } // .. create the correction object

  // set the grid borders
  for (int iRow = 0; iRow < geo.getNumberOfRows(); iRow++) {
    auto& info = correction.getRowInfo(iRow);
    const auto& spline = correction.getSplineForRow(iRow);
    double rowX = geo.getRowInfo(iRow).x;
    double yMin = rowX * trackResiduals.getY2X(iRow, 0);
    double yMax = rowX * trackResiduals.getY2X(iRow, trackResiduals.getNY2XBins() - 1);
    double zMin = rowX * trackResiduals.getZ2X(0);
    double zMax = rowX * trackResiduals.getZ2X(trackResiduals.getNZ2XBins() - 1);
    double zOut = std::min(zMax, (double)geo.getTPCzLength());                // clamp to physical TPC extent to avoid negative spline scale
    info.gridMeasured.set(yMin, spline.getGridX1().getUmax() / (yMax - yMin), // y
                          zMin, spline.getGridX2().getUmax() / (zMax - zMin), // z
                          zOut, geo.getTPCzLength());                         // correction scaling region

    info.gridReal = info.gridMeasured;

    // std::cout << " iSector " << iSector << " iRow " << iRow << " uMin: " << uMin << " uMax: " << uMax << " vMin: " << vMin << " vMax: " << vMax
    //<< " grid scale u "<< info.scaleUtoGrid << " grid scale v "<< info.scaleVtoGrid<< std::endl;
  }

  LOG(info) << "fast space charge correction helper: preparation took " << watch1.RealTime() << "s";

  for (int processingInverseCorrection = 0; processingInverseCorrection <= 1; processingInverseCorrection++) {

    TTree* currentTree = (processingInverseCorrection) ? voxResTreeInverse : voxResTree;

    if (!currentTree) {
      continue;
    }
    const char* directionName = (processingInverseCorrection) ? "inverse" : "direct";
    LOG(info) << "\n fast space charge correction helper: Process " << directionName
              << " correction: fill data points from track residuals.. ";

    TStopwatch watch3;
    o2::gpu::TPCFastSpaceChargeCorrectionMap& map = helper->getCorrectionMap();
    map.init(geo.getNumberOfSectors(), geo.getNumberOfRows());

    // read the data Sector by Sector

    // data in the tree is not sorted by row
    // first find which data belong to which row

    struct VoxelData {
      int mNentries{0};    // number of entries
      float mX, mY, mZ;    // mean position in the local coordinates
      float mCx, mCy, mCz; // corrections to the local coordinates
    };

    std::vector<VoxelData> vSectorData[nRows * nSectors];
    for (int ir = 0; ir < nRows * nSectors; ir++) {
      vSectorData[ir].resize(nY2Xbins * nZ2Xbins);
    }

    { // read data from the tree to vSectorData

      ROOT::TTreeProcessorMT processor(*currentTree, mNthreads);
      std::string errMsg = std::string("Error reading ") + directionName + " track residuals: ";
      auto myThread = [&](TTreeReader& readerSubRange) {
        TTreeReaderValue<o2::tpc::TrackResiduals::VoxRes> v(readerSubRange, "voxRes");
        while (readerSubRange.Next()) {
          int iSector = (int)v->bsec;
          if (iSector < 0 || iSector >= nSectors) {
            LOG(fatal) << errMsg << "Sector number " << iSector << " is out of range";
            continue;
          }
          int iRow = (int)v->bvox[o2::tpc::TrackResiduals::VoxX]; // bin number in x (= pad row)
          if (iRow < 0 || iRow >= nRows) {
            LOG(fatal) << errMsg << "Row number " << iRow << " is out of range";
          }
          double rowX = trackResiduals.getX(iRow);         // X of the pad row
          int iy = v->bvox[o2::tpc::TrackResiduals::VoxF]; // bin number in y/x 0..14
          int iz = v->bvox[o2::tpc::TrackResiduals::VoxZ]; // bin number in z/x 0..4
          auto& data = vSectorData[iSector * nRows + iRow][iy * nZ2Xbins + iz];
          data.mNentries = (int)v->stat[o2::tpc::TrackResiduals::VoxV];
          data.mX = v->stat[o2::tpc::TrackResiduals::VoxX];
          data.mY = v->stat[o2::tpc::TrackResiduals::VoxF] * rowX;
          data.mZ = v->stat[o2::tpc::TrackResiduals::VoxZ] * rowX;
          data.mCx = useSmoothed ? v->DS[o2::tpc::TrackResiduals::ResX] : v->D[o2::tpc::TrackResiduals::ResX];
          data.mCy = useSmoothed ? v->DS[o2::tpc::TrackResiduals::ResY] : v->D[o2::tpc::TrackResiduals::ResY];
          data.mCz = useSmoothed ? v->DS[o2::tpc::TrackResiduals::ResZ] : v->D[o2::tpc::TrackResiduals::ResZ];
          if (invertSigns) {
            data.mCx *= -1.;
            data.mCy *= -1.;
            data.mCz *= -1.;
          }
        }
      };
      processor.Process(myThread);
    }

    // debug: mirror the data for TPC C side

    if (mDebugMirrorAdata2C) {
      for (int iSector = 0; iSector < geo.getNumberOfSectorsA(); iSector++) {
        for (int iRow = 0; iRow < nRows; iRow++) {
          for (int iy = 0; iy < nY2Xbins; iy++) {
            for (int iz = 0; iz < nZ2Xbins; iz++) {
              auto& dataA = vSectorData[iSector * nRows + iRow][iy * nZ2Xbins + iz];
              auto& dataC = vSectorData[(iSector + geo.getNumberOfSectorsA()) * nRows + iRow][iy * nZ2Xbins + iz];
              dataC = dataA;          // copy the data
              dataC.mZ = -dataC.mZ;   // mirror the Z coordinate
              dataC.mCz = -dataC.mCz; // mirror the Z correction
            }
          }
        }
      }
    }

    double maxError[3] = {0., 0., 0.};
    int nErrors = 0;

    for (int iSector = 0; iSector < nSectors; iSector++) {

      // now process the data row-by-row

      auto myThread = [&](int iThread, int nTreads) {
        struct Voxel {
          float mY, mZ;            // non-distorted local coordinates
          float mDy, mDz;          // voxel size
          int mSmoothingStep{100}; // is the voxel data original or smoothed at this step
        };

        std::vector<Voxel> vRowVoxels(nY2Xbins * nZ2Xbins);

        for (int iRow = iThread; iRow < nRows; iRow += nTreads) {
          // LOG(info) << "Processing Sector " << iSector << " row " << iRow;

          // complete the voxel data
          {
            int xBin = iRow;
            double x = trackResiduals.getX(xBin); // radius of the pad row
            double dx = 1. / trackResiduals.getDXI(xBin);
            bool isDataFound = false;
            for (int iy = 0; iy < nY2Xbins; iy++) {
              for (int iz = 0; iz < nZ2Xbins; iz++) {
                auto& data = vSectorData[iSector * nRows + iRow][iy * nZ2Xbins + iz];
                auto& vox = vRowVoxels[iy * nZ2Xbins + iz];
                // y/x coordinate of the bin ~-0.15 ... 0.15
                double y2x = trackResiduals.getY2X(xBin, iy);
                // z/x coordinate of the bin 0.1 .. 0.9
                double z2x = trackResiduals.getZ2X(iz);
                vox.mY = x * y2x;
                vox.mZ = x * z2x;
                vox.mDy = x / trackResiduals.getDY2XI(xBin, iy);
                vox.mDz = x * trackResiduals.getDZ2X(iz);
                if (iSector >= geo.getNumberOfSectorsA()) {
                  vox.mZ = -vox.mZ;
                }
                if (data.mNentries > 0) { // voxel contains data
                  vox.mSmoothingStep = 0; // take original data
                  isDataFound = true;

                  // correct the mean position if it is outside the voxel
                  std::stringstream msg;
                  if (fabs(x - data.mX) > mVoxelMeanValidityRange * dx / 2.) {
                    msg << "\n         x: center " << x << " dx " << data.mX - x << " half bin size " << dx / 2;
                  }

                  if (fabs(vox.mY - data.mY) > mVoxelMeanValidityRange * vox.mDy / 2.) {
                    msg << "\n         y: center " << vox.mY << " dy " << data.mY - vox.mY << " half bin size " << vox.mDy / 2;
                    data.mY = vox.mY;
                  }

                  if (fabs(vox.mZ - data.mZ) > mVoxelMeanValidityRange * vox.mDz / 2.) {
                    msg << "\n         z: center " << vox.mZ << " dz " << data.mZ - vox.mZ << " half bin size " << vox.mDz / 2;
                    data.mZ = vox.mZ;
                  }

                  if (!msg.str().empty()) {
                    bool isMaxErrorExceeded = (fabs(data.mX - x) / dx > maxError[0]) ||
                                              (fabs(data.mY - vox.mY) / vox.mDy > maxError[1]) ||
                                              (fabs(data.mZ - vox.mZ) / vox.mDz > maxError[2]);
                    static std::mutex mutex;
                    mutex.lock();
                    nErrors++;
                    if (nErrors < 20 || isMaxErrorExceeded) {
                      LOG(warning) << directionName << " correction: error N " << nErrors << "fitted voxel position is outside the voxel: "
                                   << " sector " << iSector << " row " << iRow << " bin y " << iy << " bin z " << iz
                                   << msg.str();
                      maxError[0] = GPUCommonMath::Max<double>(maxError[0], fabs(data.mX - x) / dx);
                      maxError[1] = GPUCommonMath::Max<double>(maxError[1], fabs(data.mY - vox.mY) / vox.mDy);
                      maxError[2] = GPUCommonMath::Max<double>(maxError[2], fabs(data.mZ - vox.mZ) / vox.mDz);
                    }
                    mutex.unlock();
                  }

                } else { // no data, take voxel center position
                  data.mCx = 0.;
                  data.mCy = 0.;
                  data.mCz = 0.;
                  data.mX = x;
                  data.mY = vox.mY;
                  data.mZ = vox.mZ;
                  vox.mSmoothingStep = 100; // fill this data point with smoothed values from the neighbours
                }
                if (mDebugUseVoxelCenters) { // debug: always use voxel center instead of the mean position
                  data.mY = vox.mY;
                  data.mZ = vox.mZ;
                }
              }
            }

            if (!isDataFound) { // fill everything with 0
              for (int iy = 0; iy < nY2Xbins; iy++) {
                for (int iz = 0; iz < nZ2Xbins; iz++) {
                  vRowVoxels[iy * nZ2Xbins + iz].mSmoothingStep = 0;
                }
              }
            }
          } // complete the voxel data

          // repare the voxel data: fill empty voxels

          int nRepairs = 0;

          for (int ismooth = 1; ismooth <= 2; ismooth++) {
            for (int iy = 0; iy < nY2Xbins; iy++) {
              for (int iz = 0; iz < nZ2Xbins; iz++) {
                auto& data = vSectorData[iSector * nRows + iRow][iy * nZ2Xbins + iz];
                auto& vox = vRowVoxels[iy * nZ2Xbins + iz];
                if (vox.mSmoothingStep <= ismooth) { // already filled
                  continue;
                }
                nRepairs++;
                data.mCx = 0.;
                data.mCy = 0.;
                data.mCz = 0.;
                double w = 0.;
                bool filled = false;
                auto update = [&](int iy1, int iz1) {
                  auto& data1 = vSectorData[iSector * nRows + iRow][iy1 * nZ2Xbins + iz1];
                  auto& vox1 = vRowVoxels[iy1 * nZ2Xbins + iz1];
                  if (vox1.mSmoothingStep >= ismooth) {
                    return false;
                  }
                  double w1 = 1. / (abs(iy - iy1) + abs(iz - iz1) + 1);
                  data.mCx += w1 * data1.mCx;
                  data.mCy += w1 * data1.mCy;
                  data.mCz += w1 * data1.mCz;
                  w += w1;
                  filled = true;
                  return true;
                };

                for (int iy1 = iy - 1; iy1 >= 0 && !update(iy1, iz); iy1--) {
                }
                for (int iy1 = iy + 1; iy1 < nY2Xbins && !update(iy1, iz); iy1++) {
                }
                for (int iz1 = iz - 1; iz1 >= 0 && !update(iy, iz1); iz1--) {
                }
                for (int iz1 = iz + 1; iz1 < nZ2Xbins && !update(iy, iz1); iz1++) {
                }

                if (filled) {
                  data.mCx /= w;
                  data.mCy /= w;
                  data.mCz /= w;
                  vox.mSmoothingStep = ismooth;
                }
              } // iz
            } // iy
          } // ismooth

          if (nRepairs > 0) {
            LOG(debug) << "Sector " << iSector << " row " << iRow << ": " << nRepairs << " voxel repairs for " << nY2Xbins * nZ2Xbins << " voxels";
          }

          // feed the row data to the helper

          auto& info = correction.getRowInfo(iRow);
          const auto& spline = correction.getSplineForRow(iRow);

          auto addVoxel = [&](int iy, int iz, double weight) {
            auto& vox = vRowVoxels[iy * nZ2Xbins + iz];
            if (vox.mSmoothingStep > 2) {
              LOG(fatal) << "empty voxel is not repared: y " << iy << " z " << iz;
            }
            auto& data = vSectorData[iSector * nRows + iRow][iy * nZ2Xbins + iz];
            map.addCorrectionPoint(iSector, iRow, data.mY, data.mZ, data.mCx, data.mCy, data.mCz, weight);
          };

          auto addEdge = [&](int iy1, int iz1, int iy2, int iz2, int nPoints) {
            // add n points on the edge between two voxels excluding the voxel points
            if (nPoints < 1) {
              return;
            }
            if (iy1 < 0 || iy1 >= nY2Xbins || iz1 < 0 || iz1 >= nZ2Xbins) {
              return;
            }
            if (iy2 < 0 || iy2 >= nY2Xbins || iz2 < 0 || iz2 >= nZ2Xbins) {
              return;
            }
            auto& data1 = vSectorData[iSector * nRows + iRow][iy1 * nZ2Xbins + iz1];
            auto& vox1 = vRowVoxels[iy1 * nZ2Xbins + iz1];
            auto& data2 = vSectorData[iSector * nRows + iRow][iy2 * nZ2Xbins + iz2];
            auto& vox2 = vRowVoxels[iy2 * nZ2Xbins + iz2];
            double y1 = data1.mY;
            double z1 = data1.mZ;
            double cx1 = data1.mCx;
            double cy1 = data1.mCy;
            double cz1 = data1.mCz;
            double y2 = data2.mY;
            double z2 = data2.mZ;
            double cx2 = data2.mCx;
            double cy2 = data2.mCy;
            double cz2 = data2.mCz;

            for (int is = 1; is <= nPoints; is++) {
              double s2 = is / (double)(nPoints + 1);
              double s1 = 1. - s2;
              double y = s1 * y1 + s2 * y2;
              double z = s1 * z1 + s2 * z2;
              double cx = s1 * cx1 + s2 * cx2;
              double cy = s1 * cy1 + s2 * cy2;
              double cz = s1 * cz1 + s2 * cz2;
              map.addCorrectionPoint(iSector, iRow, y, z, cx, cy, cz, 1.);
            }
          };

          // original measurements weighted by 8 at each voxel and 8 additional artificial measurements around each voxel
          //
          // (y+1, z) 8 1 1 8 (y+1, z+1)
          //          1 1 1 1 1
          //          1 1 1 1 1
          //    (y,z) 8 1 1 8 1
          //          1 1 1 1 1

          for (int iy = 0; iy < nY2Xbins; iy++) {
            for (int iz = 0; iz < nZ2Xbins; iz++) {
              addVoxel(iy, iz, 8);
              addEdge(iy, iz, iy, iz + 1, 2);
              addEdge(iy, iz, iy + 1, iz, 2);
              addEdge(iy, iz, iy + 1, iz + 1, 2);
              addEdge(iy + 1, iz, iy, iz + 1, 2);
            }
          }

        } // iRow
      }; // myThread

      // run n threads

      int nThreads = mNthreads;
      // nThreads = 1;

      std::vector<std::thread> threads(nThreads);

      for (int i = 0; i < nThreads; i++) {
        threads[i] = std::thread(myThread, i, nThreads);
      }

      // wait for the threads to finish
      for (auto& th : threads) {
        th.join();
      }
    } // iSector

    LOGP(info, "Reading & reparing of the track residuals tooks: {}s", watch3.RealTime());

    LOG(info) << "fast space charge correction helper: create space charge from the map of data points..";

    TStopwatch watch4;

    if (!processingInverseCorrection && fitPointsDirect) {
      *fitPointsDirect = helper->getCorrectionMap();
    }
    if (processingInverseCorrection && fitPointsInverse) {
      *fitPointsInverse = helper->getCorrectionMap();
    }

    helper->fillSpaceChargeCorrectionFromMap(correction, processingInverseCorrection);

    LOG(info) << "fast space charge correction helper: creation from the data map took " << watch4.RealTime() << "s";

  } // processingInverseCorrection

  if (voxResTree && !voxResTreeInverse) {
    LOG(info) << "fast space charge correction helper: init inverse correction from direct correction..";
    TStopwatch watch4;
    helper->initInverse(correction, false);
    LOG(info) << "fast space charge correction helper: init inverse correction took " << watch4.RealTime() << "s";
  }

  LOGP(info, "Creation from track residuals tooks in total: {}s", watch.RealTime());

  return std::move(correctionPtr);

} // createFromTrackResiduals

void TPCFastSpaceChargeCorrectionHelper::initInverse(o2::gpu::TPCFastSpaceChargeCorrection& correction, bool prn)
{
  std::vector<o2::gpu::TPCFastSpaceChargeCorrection*> corr{&correction};
  initInverse(corr, std::vector<float>{1}, prn);
}

void TPCFastSpaceChargeCorrectionHelper::initInverse(std::vector<o2::gpu::TPCFastSpaceChargeCorrection*>& corrections, const std::vector<float>& scaling, bool prn)
{
  /// Initialise the inverse correction splines from the direct ones.
  ///
  /// Convention: the direct correction d maps a measured cluster position m (y, z in a pad row) to the real one, r = m + d(m). The inverse
  /// splines are a function of the REAL position and hold the same correction d, evaluated at the measured position that belongs to r:
  ///   d_inv(r) = d(m(r)),  with m(r) the solution of m + d(m) = r.
  /// The tracker uses them to go back from a real (track) position to the measured one: m = r - d_inv(r).
  ///
  /// Method, per sector and pad row:
  ///   1. fit points on a regular grid of REAL positions r, 10 per knot interval in u and v, so every knot cell gets points;
  ///   2. at each r, solve m + d(m) = r for m and take d(m) as the fit value (exact inverse up to the solver tolerance);
  ///   3. points whose solve does not converge (e.g. close to a fold of the direct map) take the value and weight of a nearby converged
  ///      point of the row (if no point of the row converges: the direct correction at r, with a warning);
  ///   4. least-squares spline fit of the points (Spline2DHelper::approximateDataPoints).
  /// Where the direct map folds (two measured positions map onto the same r) there is no unique inverse. This is not detected: the solve
  /// usually still converges there, to one of the solutions, and such points are not counted as not converged.
  /// The former scheme took the measured grid points moved by the correction as fit points. Wherever the correction pushes clusters away
  /// from a region (e.g. narrow knot cells at the sector edges), knot cells there got no point at all and were held only by the spline
  /// helper's tiny smoothness term, which gave arbitrary inverse values (up to 1e7 cm).
  TStopwatch watch;
  LOG(info) << "fast space charge correction helper: init inverse";

  if (corrections.size() != scaling.size()) {
    LOGP(error, "Input corrections and scaling values have different size");
    return;
  }

  auto& correction = *(corrections.front());

  double tpcR2min = mGeo.getRowInfo(0).x - 1.;
  tpcR2min = tpcR2min * tpcR2min;
  double tpcR2max = mGeo.getRowInfo(mGeo.getNumberOfRows() - 1).x;
  tpcR2max = tpcR2max / cos(2 * M_PI / mGeo.getNumberOfSectorsA() / 2) + 1.;
  tpcR2max = tpcR2max * tpcR2max;

  // the real-position grid of the inverse splines is the measured one
  for (int row = 0; row < mGeo.getNumberOfRows(); row++) {
    auto& rowInfo = correction.getRowInfo(row);
    rowInfo.gridReal = rowInfo.gridMeasured;
  }

  // Fit weight of points whose measured position lies beyond the drift-direction ends of the grid (of any of the corrections). There the
  // direct correction is the edge value (beyond the grid's z end times the spline scale s(z)), so the exact inverse has a kink where the
  // region reached from inside the grid ends; with full weight these points pull the spline in the last knot row. A low (but non-zero)
  // weight keeps their knot cells constrained. Points beyond the pad-direction edges keep the full weight: tracks at the sector boundary
  // are evaluated there, and a lower weight makes the edge knot columns worse.
  constexpr double kWeightBeyondDriftEnd = 1.e-2;
  constexpr float kDriftEndTolerance = 1.e-5f; // fraction of the grid length in z: float rounding of a position at the grid end
  constexpr double kTolerance = 1.e-4;         // cm, solver tolerance on |m + d(m) - r|
  constexpr int kMaxIterations = 30;           // per solver stage

  std::vector<long> nNewton(mNthreads, 0);     // fit points that needed the Newton solve, per thread
  std::vector<long> nFailed(mNthreads, 0);     // fit points whose solve did not converge, per thread
  std::vector<long> nRowsFailed(mNthreads, 0); // sector rows without any converged fit point, per thread

  // positions along one spline axis: 10 per knot interval (knot included, next knot excluded) and the last knot
  auto samplePositions = [](const auto& grid) {
    std::vector<double> positions;
    for (int i = 0; i < grid.getNumberOfKnots(); i++) {
      if (i == grid.getNumberOfKnots() - 1) {
        positions.push_back(grid.getKnot(i).u);
        break;
      }
      for (int k = 0; k < 10; ++k) { // integer loop: a floating-point step would add an 11th point at the next knot
        positions.push_back(grid.getKnot(i).u + 0.1 * k * (grid.getKnot(i + 1).u - grid.getKnot(i).u));
      }
    }
    return positions;
  };

  for (int sector = 0; sector < mGeo.getNumberOfSectors(); sector++) {
    // LOG(info) << "inverse transform for sector " << sector ;

    auto myThread = [&](int iThread) {
      Spline2DHelper<float> helper;
      std::vector<float> splineParameters;

      for (int row = iThread; row < mGeo.getNumberOfRows(); row += mNthreads) {
        auto& rowInfo = correction.getRowInfo(row);

        TPCFastSpaceChargeCorrection::SplineType spline = correction.getSplineForRow(row);
        helper.setSpline(spline, 10, 10);

        // the summed (scaled) direct correction d at a measured position y, z of this sector and row
        auto directCorrection = [&](double y, double z, double& dx, double& dy, double& dz) {
          dx = 0.;
          dy = 0.;
          dz = 0.;
          for (int i = 0; i < corrections.size(); ++i) {
            if (scaling[i] == 0.f) {
              continue; // not part of the sum; also keeps a non-finite value of an unused map out of it (0 * NaN = NaN)
            }
            float dxTmp = 0.f;
            float dyTmp = 0.f;
            float dzTmp = 0.f;
            corrections[i]->getCorrectionLocal(sector, row, y, z, dxTmp, dyTmp, dzTmp);
            dx += dxTmp * scaling[i];
            dy += dyTmp * scaling[i];
            dz += dzTmp * scaling[i];
          }
        };

        // Solve m + d(m) = r for the measured position m = (y, z) of the real position r = (yReal, zReal); on return dx, dy, dz = d(m).
        // Outside the measured grid d is the edge value (beyond the grid's z end times the spline scale s(z)), so a solution exists there too.
        // Returns false if neither stage converges, e.g. close to a fold of the direct map (two measured positions map onto the same r,
        // no unique inverse). It is no test for a fold: inside one the iteration usually converges, to one of the solutions.
        auto solveMeasured = [&](double yReal, double zReal, double& y, double& z, double& dx, double& dy, double& dz) {
          // residual of a candidate m: m + d(m) - r, and d(m)
          auto residual = [&](double yM, double zM, double& ry, double& rz, double& cx, double& cy, double& cz) {
            directCorrection(yM, zM, cx, cy, cz);
            ry = yM + cy - yReal;
            rz = zM + cz - zReal;
          };
          double ry = 0.;
          double rz = 0.;
          // stage 1, fixed-point iteration m <- r - d(m): cheap, converges wherever d changes by less than the distance (|dd/dm| < 1)
          y = yReal;
          z = zReal;
          double bestY = y;
          double bestZ = z;
          double bestNorm = 1.e30;
          for (int it = 0; it < kMaxIterations; ++it) {
            residual(y, z, ry, rz, dx, dy, dz);
            const double norm = std::hypot(ry, rz);
            if (norm < kTolerance) {
              return true;
            }
            if (norm < bestNorm) {
              bestNorm = norm;
              bestY = y;
              bestZ = z;
            }
            y = yReal - dy;
            z = zReal - dz;
          }
          // stage 2, Newton with a numerical Jacobian and step halving: for strong gradients of d (e.g. at the sector edges), where the
          // fixed-point iteration may diverge; it starts from the stage-1 point with the smallest residual
          nNewton[iThread]++;
          y = bestY;
          z = bestZ;
          for (int it = 0; it < kMaxIterations; ++it) {
            constexpr double kStep = 1.e-2; // cm, finite-difference step of the Jacobian
            double r1y = 0.;
            double r1z = 0.;
            double r2y = 0.;
            double r2z = 0.;
            double tx = 0.;
            double ty = 0.;
            double tz = 0.;
            residual(y, z, ry, rz, dx, dy, dz);
            const double norm0 = std::hypot(ry, rz);
            if (norm0 < kTolerance) {
              return true;
            }
            residual(y + kStep, z, r1y, r1z, tx, ty, tz);
            residual(y, z + kStep, r2y, r2z, tx, ty, tz);
            const double jyy = (r1y - ry) / kStep;
            const double jyz = (r2y - ry) / kStep;
            const double jzy = (r1z - rz) / kStep;
            const double jzz = (r2z - rz) / kStep;
            const double det = jyy * jzz - jyz * jzy;
            if (std::abs(det) < 1.e-6) {
              return false; // singular Jacobian: the map folds here
            }
            // Newton step -J^-1 (ry, rz), halved until the residual decreases; no decrease: give up (fold or close to it)
            const double stepY = -(jzz * ry - jyz * rz) / det;
            const double stepZ = -(-jzy * ry + jyy * rz) / det;
            double lambda = 1.;
            bool decreased = false;
            for (int k = 0; k < 10 && !decreased; ++k) {
              double qy = 0.;
              double qz = 0.;
              residual(y + lambda * stepY, z + lambda * stepZ, qy, qz, tx, ty, tz);
              decreased = std::hypot(qy, qz) < norm0;
              if (!decreased) {
                lambda *= 0.5;
              }
            }
            if (!decreased) {
              return false;
            }
            y += lambda * stepY;
            z += lambda * stepZ;
          }
          // the point reached with the last step
          residual(y, z, ry, rz, dx, dy, dz);
          return std::hypot(ry, rz) < kTolerance;
        };

        // 1. sample positions: a regular grid in (u, v) of the real-position grid
        const std::vector<double> gridU = samplePositions(spline.getGridX1());
        const std::vector<double> gridV = samplePositions(spline.getGridX2());

        std::vector<double> dataPointGridU;
        std::vector<double> dataPointGridV;
        std::vector<double> dataPointF;
        std::vector<double> dataPointWeight;
        dataPointGridU.reserve(gridU.size() * gridV.size());
        dataPointGridV.reserve(gridU.size() * gridV.size());
        dataPointF.reserve(3 * gridU.size() * gridV.size());
        dataPointWeight.reserve(gridU.size() * gridV.size());
        std::vector<char> converged;
        converged.reserve(gridU.size() * gridV.size());

        // 2. one fit point per sample: position (u, v) of r, value d(m(r)) / s(r), as the inverse is evaluated as s(r) x spline (s(r) = 1
        // on the real grid, which ends where the spline scale starts)
        for (int iu = 0; iu < gridU.size(); iu++) {
          for (int iv = 0; iv < gridV.size(); iv++) {
            float yReal = 0.f;
            float zReal = 0.f;
            correction.convGridToRealLocal(sector, row, gridU[iu], gridV[iv], yReal, zReal);
            float pointU = 0.f;
            float pointV = 0.f;
            float scale = 0.f;
            correction.convRealLocalToGrid(sector, row, yReal, zReal, pointU, pointV, scale);

            double y = 0.;
            double z = 0.;
            double dx = 0.;
            double dy = 0.;
            double dz = 0.;
            const bool ok = solveMeasured(yReal, zReal, y, z, dx, dy, dz);
            if (!ok) {
              nFailed[iThread]++;
              directCorrection(yReal, zReal, dx, dy, dz); // placeholder (step 3), the direct correction at r
            }
            converged.push_back(ok);
            dataPointGridU.push_back(pointU);
            dataPointGridV.push_back(pointV);
            const double invScale = scale > 1.e-6f ? 1. / scale : 0.;
            dataPointF.push_back(dx * invScale);
            dataPointF.push_back(dy * invScale);
            dataPointF.push_back(dz * invScale);

            // weight: low beyond the drift-direction ends of the measured grid of any of the corrections (see kWeightBeyondDriftEnd)
            bool beyondDriftEnd = false;
            for (int i = 0; ok && i < corrections.size(); ++i) {
              if (scaling[i] == 0.f) {
                continue;
              }
              float measuredU = 0.f;
              float measuredV = 0.f;
              float measuredScale = 0.f;
              corrections[i]->getRowInfo(row).gridMeasured.convLocalToGridUntruncated(sector, y, z, measuredU, measuredV, measuredScale);
              const float vMax = corrections[i]->getSplineForRow(row).getGridX2().getUmax();
              // with a tolerance: a position at the grid end may come out beyond it by float rounding
              beyondDriftEnd |= measuredV < -kDriftEndTolerance * vMax || measuredV > (1.f + kDriftEndTolerance) * vMax;
            }
            dataPointWeight.push_back(beyondDriftEnd ? kWeightBeyondDriftEnd : 1.);
          }
        }

        // 3. a point whose search failed borrows value and weight from the nearest point of the row whose search worked, so that its part
        // of the map still has data. The sample points form a regular lattice (index iu along the row, iv along z). The neighbours are
        // tried in square rings around the failed point: first its 8 direct neighbours, then the border of the 5 x 5 square around it,
        // then of the 7 x 7 square, and so on. In the first ring that contains a successful point, the one closest to the failed point
        // (in grid coordinates) is taken. If no point of the row succeeded at all, the points keep the first guess of the search, the
        // direct correction at the corrected position r, and a warning is printed at the end.
        const int nU = gridU.size();
        const int nV = gridV.size();
        const bool anyConverged = std::find(converged.begin(), converged.end(), 1) != converged.end();
        if (!anyConverged) {
          nRowsFailed[iThread]++;
        }
        for (int i = 0; anyConverged && i < nU * nV; ++i) {
          if (converged[i]) {
            continue;
          }
          const int iu0 = i / nV;
          const int iv0 = i % nV;
          int nearest = -1;
          double nearestDist2 = 1.e30;
          for (int ring = 1; nearest < 0 && ring < std::max(nU, nV); ++ring) {
            for (int iu = std::max(0, iu0 - ring); iu <= std::min(nU - 1, iu0 + ring); ++iu) {
              // only the positions on the ring: all iv in its first and its last iu line, the two end points in the lines between
              const int ivStep = (std::abs(iu - iu0) == ring) ? 1 : 2 * ring;
              for (int iv = iv0 - ring; iv <= iv0 + ring; iv += ivStep) {
                if (iv < 0 || iv >= nV || !converged[iu * nV + iv]) {
                  continue;
                }
                const int j = iu * nV + iv;
                const double du = dataPointGridU[j] - dataPointGridU[i];
                const double dv = dataPointGridV[j] - dataPointGridV[i];
                if (du * du + dv * dv < nearestDist2) {
                  nearestDist2 = du * du + dv * dv;
                  nearest = j;
                }
              }
            }
          }
          for (int k = 0; k < 3; ++k) {
            dataPointF[3 * i + k] = dataPointF[3 * nearest + k];
          }
          dataPointWeight[i] = dataPointWeight[nearest];
        }

        // 4. fit the inverse splines (x, and y-z) to the points and store their parameters
        int nDataPoints = dataPointGridU.size();
        splineParameters.resize(spline.getNumberOfParameters());

        helper.approximateDataPoints(spline, splineParameters.data(), 0., spline.getGridX1().getUmax(),
                                     0., spline.getGridX2().getUmax(),
                                     dataPointGridU.data(), dataPointGridV.data(),
                                     dataPointF.data(), dataPointWeight.data(), nDataPoints);

        float* splineX = correction.getCorrectionDataInvX(sector, row);
        float* splineUV = correction.getCorrectionDataInvYZ(sector, row);
        for (int i = 0; i < spline.getNumberOfParameters() / 3; i++) {
          splineX[i] = splineParameters[3 * i + 0];
          splineUV[2 * i + 0] = splineParameters[3 * i + 1];
          splineUV[2 * i + 1] = splineParameters[3 * i + 2];
        }
      } // row
    }; // thread

    std::vector<std::thread> threads(mNthreads);

    // run n threads
    for (int i = 0; i < mNthreads; i++) {
      threads[i] = std::thread(myThread, i);
    }

    // wait for the threads to finish
    for (auto& th : threads) {
      th.join();
    }

  } // sector
  float duration = watch.RealTime();
  long nNewtonTotal = 0;
  long nFailedTotal = 0;
  long nRowsFailedTotal = 0;
  for (int i = 0; i < mNthreads; i++) {
    nNewtonTotal += nNewton[i];
    nFailedTotal += nFailed[i];
    nRowsFailedTotal += nRowsFailed[i];
  }
  LOGP(info, "Inverse tooks: {}s; fit points that needed the Newton solve: {}, not converged (value of a nearby converged point): {}", duration, nNewtonTotal, nFailedTotal);
  if (nRowsFailedTotal > 0) {
    LOGP(warning, "Inverse: {} sector rows without any converged fit point, their inverse is the direct correction at the real position", nRowsFailedTotal);
  }
}

void TPCFastSpaceChargeCorrectionHelper::addCorrections(
  o2::gpu::TPCFastSpaceChargeCorrection& mainCorrection, double mainScale,
  const std::vector<std::pair<const o2::gpu::TPCFastSpaceChargeCorrection*, double>>& additionalCorrections)
{
  /// weighted add of several corrections
  SectorScales mainSectorScale;
  mainSectorScale.fill(mainScale);
  std::vector<AdditionalCorrection> additionalSectorScales;
  for (const auto& corr : additionalCorrections) {
    SectorScales sectorScale;
    sectorScale.fill(corr.second);
    additionalSectorScales.emplace_back(corr.first, sectorScale);
  }

  addCorrections(mainCorrection, mainSectorScale, additionalSectorScales);
}

std::pair<double, double> TPCFastSpaceChargeCorrectionHelper::ZScales::getScale(double z) const
{
  if (absZ.empty()) {
    return {1., 0.};
  }
  if (absZ.size() == 1 || z < absZ.front()) {
    return {scale.front(), 0.};
  }
  if (z > absZ.back()) {
    return {scale.back(), 0.};
  }
  // at a node the slope towards larger |z|, at the last node the one before it: the grid of the map can end there
  const size_t i = std::min<size_t>(std::upper_bound(absZ.begin(), absZ.end(), z) - absZ.begin(), absZ.size() - 1);
  const double slope = (scale[i] - scale[i - 1]) / (static_cast<double>(absZ[i]) - absZ[i - 1]);
  return {scale[i - 1] + slope * (z - absZ[i - 1]), slope};
}

void TPCFastSpaceChargeCorrectionHelper::addCorrections(
  o2::gpu::TPCFastSpaceChargeCorrection& mainCorrection, SectorScales mainScale,
  const std::vector<AdditionalCorrection>& additionalCorrections)
{
  /// weighted add of several corrections

  TStopwatch watch;
  LOG(info) << "fast space charge correction helper: Add corrections";

  const auto& geo = mainCorrection.getGeometry();

  for (const auto& corr : additionalCorrections) {
    for (const auto* zScales : {&corr.zScalesXY, &corr.zScalesZ}) {
      for (const auto& scales : *zScales) {
        if (scales.absZ.size() != scales.scale.size() || std::adjacent_find(scales.absZ.begin(), scales.absZ.end(), std::greater_equal<float>()) != scales.absZ.end()) {
          LOGP(fatal, "Scaling factors of a correction: {} |z| nodes with {} values, or the nodes are not in ascending order", scales.absZ.size(), scales.scale.size());
        }
      }
    }
  }

  for (int sector = 0; sector < geo.getNumberOfSectors(); sector++) {

    float secMainScale = mainScale[sector];
    const int side = (sector < geo.getNumberOfSectorsA()) ? 0 : 1;

    auto myThread = [&](int iThread) {
      for (int row = iThread; row < geo.getNumberOfRows(); row += mNthreads) {
        auto& rowInfo = mainCorrection.getRowInfo(row);
        const auto& spline = mainCorrection.getSplineForRow(row);

        float* splineParameters = mainCorrection.getCorrectionData(sector, row);
        float* splineParametersInvX = mainCorrection.getCorrectionDataInvX(sector, row);
        float* splineParametersInvYZ = mainCorrection.getCorrectionDataInvYZ(sector, row);

        constexpr int nKnotPar1d = 4;
        constexpr int nKnotPar2d = nKnotPar1d * 2;
        constexpr int nKnotPar3d = nKnotPar1d * 3;

        { // scale the main correction
          // a spline is linear in its parameters: scaling the function scales all of them, the mixed derivative included
          double parscale[4] = {secMainScale, secMainScale, secMainScale, secMainScale};
          for (int iknot = 0, ind = 0; iknot < spline.getNumberOfKnots(); iknot++) {
            for (int ipar = 0; ipar < nKnotPar1d; ++ipar) {
              for (int idim = 0; idim < 3; idim++, ind++) {
                splineParameters[ind] *= parscale[ipar];
              }
            }
          }
          for (int iknot = 0, ind = 0; iknot < spline.getNumberOfKnots(); iknot++) {
            for (int ipar = 0; ipar < nKnotPar1d; ++ipar) {
              for (int idim = 0; idim < 1; idim++, ind++) {
                splineParametersInvX[ind] *= parscale[ipar];
              }
            }
          }
          for (int iknot = 0, ind = 0; iknot < spline.getNumberOfKnots(); iknot++) {
            for (int ipar = 0; ipar < nKnotPar1d; ++ipar) {
              for (int idim = 0; idim < 2; idim++, ind++) {
                splineParametersInvYZ[ind] *= parscale[ipar];
              }
            }
          }
        }

        // add the other corrections

        const auto& gridU = spline.getGridX1();
        const auto& gridV = spline.getGridX2();

        for (int icorr = 0; icorr < additionalCorrections.size(); ++icorr) {
          const auto& corr = *(additionalCorrections[icorr].correction);
          double scale = additionalCorrections[icorr].sectorScales[sector];
          if (scale == 0.) {
            continue;
          }

          auto& linfo = corr.getRowInfo(row);

          // chain rule for the derivatives: u = (y - y0) * yScale, v = (z - z0) * zScale => d/du_main = (du_corr / du_main) d/du_corr
          double scaleU = linfo.gridMeasured.getYscale() / rowInfo.gridMeasured.getYscale();
          double scaleV = linfo.gridMeasured.getZscale() / rowInfo.gridMeasured.getZscale();
          double scaleRealU = linfo.gridReal.getYscale() / rowInfo.gridReal.getYscale();
          double scaleRealV = linfo.gridReal.getZscale() / rowInfo.gridReal.getZscale();

          // add the knot parameters {S, dS/dv, dS/du, d2S/dudv} of the correction (nDim values each), multiplied with the factor f(|z|) of the given dimension:
          // the product rule gives f' S for dS/dv and f' dS/du for d2S/dudv in addition. |z| increases with v on both sides
          const auto& zScalesXY = additionalCorrections[icorr].zScalesXY[side];
          const auto& zScalesZ = additionalCorrections[icorr].zScalesZ[side];
          auto addKnot = [&](float* parameters, const float* P, const double* parscale, int nDim, float z, double gridScaleZ, int firstDimZ) {
            const double absZ = (side == 0) ? z : -z;
            const std::pair<double, double> factors[2] = {zScalesXY.getScale(absZ), zScalesZ.getScale(absZ)};
            for (int ipar = 0, ind = 0; ipar < nKnotPar1d; ++ipar) {
              for (int idim = 0; idim < nDim; idim++, ind++) {
                const auto& [factor, slope] = factors[idim >= firstDimZ];
                double value = parscale[ipar] * factor * P[ind];
                if (ipar & 1) { // derivatives along v: f' times the value of the parameter without this derivative
                  value += parscale[ipar - 1] * (slope / gridScaleZ) * P[ind - nDim];
                }
                parameters[ind] += value;
              }
            }
          };

          for (int iu = 0; iu < gridU.getNumberOfKnots(); iu++) {
            double u = gridU.getKnot(iu).u;
            for (int iv = 0; iv < gridV.getNumberOfKnots(); iv++) {
              double v = gridV.getKnot(iv).u;
              int knotIndex = spline.getKnotIndex(iu, iv);
              float P[nKnotPar3d];

              { // direct correction
                float y, z;
                mainCorrection.convGridToLocal(sector, row, u, v, y, z);
                // return values: u, v, scaling factor
                float lu, lv, ls;
                corr.convLocalToGrid(sector, row, y, z, lu, lv, ls);
                ls *= scale;
                // knot parameters: {S, dS/dv, dS/du, d2S/dudv}
                double parscale[4] = {ls, ls * scaleV, ls * scaleU, ls * scaleU * scaleV};
                const auto& spl = corr.getSplineForRow(row);
                spl.interpolateParametersAtU(corr.getCorrectionData(sector, row), lu, lv, P);
                addKnot(splineParameters + knotIndex * nKnotPar3d, P, parscale, 3, z, rowInfo.gridMeasured.getZscale(), 2);
              }

              // TODO: the inverse corrections are added like the direct ones, i.e. the inverse of the sum is approximated by the scaled sum
              // of the inverses, each one computed for its map alone. That holds only to lowest order: the added inverse is the added correction
              // at the measured position of the added map alone instead of that of the sum (they differ by the main correction and by
              // (1 - scale) x the added one), and the main inverse does not see the shift of the measured position by the added map. In a test
              // with maps of PbPb run 568041 (a map with fine sector-edge knots plus its luminosity-derivative map scaled by 0.15) this roughly
              // doubled the inverse error in the inner rows (99 % quantile ~80 -> ~150 um); each further added map contributes. Possible improvement: recompute the inverse of the summed map (initInverse with the list of
              // corrections and scales) when the set of maps changes, and store for each added map its first-order term
              // (1 + dC_main/dm)^-1 C_add(m) instead of its stand-alone inverse, so that the per-TF linear update stays as it is.
              float y, z;
              mainCorrection.convGridToRealLocal(sector, row, u, v, y, z);
              // return values: u, v, scaling factor
              float lu, lv, ls;
              corr.convRealLocalToGrid(sector, row, y, z, lu, lv, ls);
              ls *= scale;
              double parscale[4] = {ls, ls * scaleRealV, ls * scaleRealU, ls * scaleRealU * scaleRealV};

              { // inverse X correction
                corr.getSplineInvXforRow(row).interpolateParametersAtU(corr.getCorrectionDataInvX(sector, row), lu, lv, P);
                addKnot(splineParametersInvX + knotIndex * nKnotPar1d, P, parscale, 1, z, rowInfo.gridReal.getZscale(), 1);
              }

              { // inverse YZ correction
                corr.getSplineInvYZforRow(row).interpolateParametersAtU(corr.getCorrectionDataInvYZ(sector, row), lu, lv, P);
                addKnot(splineParametersInvYZ + knotIndex * nKnotPar2d, P, parscale, 2, z, rowInfo.gridReal.getZscale(), 1);
              }

            } // iv
          } // iu
        } // corrections

      } // row
    }; // thread

    std::vector<std::thread> threads(mNthreads);

    // run n threads
    for (int i = 0; i < mNthreads; i++) {
      threads[i] = std::thread(myThread, i);
    }

    // wait for the threads to finish
    for (auto& th : threads) {
      th.join();
    }

  } // sector
  double duration = watch.RealTime();
  LOGP(info, "Merge of corrections tooks: {}s", duration);
}

void TPCFastSpaceChargeCorrectionHelper::mergeCorrections(o2::gpu::TPCFastSpaceChargeCorrection& destinationCorrection,
                                                          const o2::gpu::TPCFastSpaceChargeCorrection& sourceCorrection,
                                                          const std::vector<int>& sectors)
{
  /// merge of two corrections sector-wise
  TStopwatch watch;
  LOG(info) << "fast space charge correction helper: Merge corrections";

  const auto& geo = destinationCorrection.getGeometry();

  for (int sector : sectors) {
    if (sector < 0 || sector >= geo.getNumberOfSectors()) {
      LOGP(fatal, "Invalid sector number {}. Valid range is [0, {})", sector, geo.getNumberOfSectors());
      continue;
    }
    auto myThread = [&](int iThread) {
      for (int row = iThread; row < geo.getNumberOfRows(); row += mNthreads) {

        { // replace the direct correction
          const auto& destSpline = destinationCorrection.getSplineForRow(row);
          float* destSplineParameters = destinationCorrection.getCorrectionData(sector, row);
          const auto& sourceSpline = sourceCorrection.getSplineForRow(row);
          const float* sourceSplineParameters = sourceCorrection.getCorrectionData(sector, row);

          // ensure the splines are compatible
          if (destSpline.getGridX1().getNumberOfKnots() != sourceSpline.getGridX1().getNumberOfKnots() ||
              destSpline.getGridX2().getNumberOfKnots() != sourceSpline.getGridX2().getNumberOfKnots()) {
            LOGP(error, "Splines for sector {} row {} are not compatible: number of knots in U or V direction do not match", sector, row);
            continue;
          }
          // replace the destination correction with the source correction for this sector and row
          memcpy(destSplineParameters, sourceSplineParameters, destSpline.getNumberOfParameters() * sizeof(float));
        }

        { // replace the inverse correction X
          const auto& destSpline = destinationCorrection.getSplineInvXforRow(row);
          float* destSplineParameters = destinationCorrection.getCorrectionDataInvX(sector, row);
          const auto& sourceSpline = sourceCorrection.getSplineInvXforRow(row);
          const float* sourceSplineParameters = sourceCorrection.getCorrectionDataInvX(sector, row);
          // ensure the splines are compatible
          if (destSpline.getGridX1().getNumberOfKnots() != sourceSpline.getGridX1().getNumberOfKnots() ||
              destSpline.getGridX2().getNumberOfKnots() != sourceSpline.getGridX2().getNumberOfKnots()) {
            LOGP(error, "Inverse X splines for sector {} row {} are not compatible: number of knots in U or V direction do not match", sector, row);
            continue;
          }
          memcpy(destSplineParameters, sourceSplineParameters, destSpline.getNumberOfParameters() * sizeof(float));
        }

        { // replace the inverse correction YZ
          const auto& destSpline = destinationCorrection.getSplineInvYZforRow(row);
          float* destSplineParameters = destinationCorrection.getCorrectionDataInvYZ(sector, row);
          const auto& sourceSpline = sourceCorrection.getSplineInvYZforRow(row);
          const float* sourceSplineParameters = sourceCorrection.getCorrectionDataInvYZ(sector, row);
          // ensure the splines are compatible
          if (destSpline.getGridX1().getNumberOfKnots() != sourceSpline.getGridX1().getNumberOfKnots() ||
              destSpline.getGridX2().getNumberOfKnots() != sourceSpline.getGridX2().getNumberOfKnots()) {
            LOGP(error, "Inverse YZ splines for sector {} row {} are not compatible: number of knots in U or V direction do not match", sector, row);
            continue;
          }
          memcpy(destSplineParameters, sourceSplineParameters, destSpline.getNumberOfParameters() * sizeof(float));
        }

        // replace the sector row info
        auto& destSecRowInfo = destinationCorrection.getRowInfo(row);
        const auto& sourceSecRowInfo = sourceCorrection.getRowInfo(row);
        destSecRowInfo = sourceSecRowInfo;
      } // row
    }; // thread

    std::vector<std::thread> threads(mNthreads);

    // run n threads
    for (int i = 0; i < mNthreads; i++) {
      threads[i] = std::thread(myThread, i);
    }

    // wait for the threads to finish
    for (auto& th : threads) {
      th.join();
    }

  } // sector
  double duration = watch.RealTime();
  LOGP(info, "Merge of corrections tooks: {}s", duration);
}

void TPCFastSpaceChargeCorrectionHelper::setDebugUseVoxelCenters()
{
  LOG(info) << "fast space charge correction helper: use voxel centers for correction";
  mDebugUseVoxelCenters = true;
}

void TPCFastSpaceChargeCorrectionHelper::setDebugMirrorAdata2C()
{
  LOG(info) << "fast space charge correction helper: mirror A data to C data";
  mDebugMirrorAdata2C = true;
}

} // namespace tpc
} // namespace o2

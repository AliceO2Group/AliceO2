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

/// \file TPCFastSpaceChargeCorrectionHelper.h
/// \brief class to create TPC fast space charge correction
/// \author Sergey Gorbunov
///
/// Usage:
///
///  std::unique_ptr<TPCFastTransform> fastTransform = TPCFastSpaceChargeCorrectionHelper::instance()->create( 0 );
///

#ifndef ALICEO2_TPC_TPCFastSpaceChargeCorrectionHelper_H_
#define ALICEO2_TPC_TPCFastSpaceChargeCorrectionHelper_H_

#include "Rtypes.h"
#include <array>
#include <functional>
#include <utility>
#include <vector>
#include "TPCFastSpaceChargeCorrectionMap.h"
#include "TPCFastSpaceChargeCorrection.h"
#include "TPCFastTransformGeo.h"
#include "SpacePoints/TrackResiduals.h"

class TTree;

namespace o2
{
namespace tpc
{

class TrackResiduals;

using namespace o2::gpu;

class TPCFastSpaceChargeCorrectionHelper
{
 public:
  using SectorScales = std::array<double, TPCFastTransformGeo::getNumberOfSectors()>;

  /// scaling factors of a correction which depend on |z|: straight lines between the nodes, the values of the first and last node outside.
  /// Between the end of the spline grid and the readout, where the corrections go to zero, the factor stays the one at the end of the grid
  struct ZScales {
    std::vector<float> absZ;   ///< |z| of the nodes in cm, ascending
    std::vector<double> scale; ///< scaling factor at the nodes

    /// \return scaling factor and its derivative with respect to |z|; {1, 0} without nodes
    std::pair<double, double> getScale(double z) const;
  };

  /// correction which is added to the main correction in addCorrections
  struct AdditionalCorrection {
    AdditionalCorrection(const o2::gpu::TPCFastSpaceChargeCorrection* corr, const SectorScales& scales) : correction(corr), sectorScales(scales) {}

    const o2::gpu::TPCFastSpaceChargeCorrection* correction{nullptr}; ///< correction to be added
    SectorScales sectorScales{};                                      ///< scaling factor for each sector
    std::array<ZScales, 2> zScalesXY{};                               ///< factors for the corrections in x and y on the A and C side, on top of the scaling factor of the sector (default: 1)
    std::array<ZScales, 2> zScalesZ{};                                ///< same for the correction in z
  };

 public:
  /// _____________  Constructors / destructors __________________________

  /// Default constructor
  TPCFastSpaceChargeCorrectionHelper() = default;

  /// Copy constructor: disabled
  TPCFastSpaceChargeCorrectionHelper(const TPCFastSpaceChargeCorrectionHelper&) = delete;

  /// Assignment operator: disabled
  TPCFastSpaceChargeCorrectionHelper& operator=(const TPCFastSpaceChargeCorrectionHelper&) = delete;

  /// Destructor
  ~TPCFastSpaceChargeCorrectionHelper() = default;

  /// Singleton
  static TPCFastSpaceChargeCorrectionHelper* instance();

  /// _______________  Settings   ________________________

  /// sets number of threads to use
  void setNthreads(int n);

  /// sets number of threads to N cpu cores
  void setNthreadsToMaximum();

  /// get the number of threads
  int getNthreads() const { return mNthreads; }

  /// sets the y/x spline knots of createFromTrackResiduals, in the coordinate of the voxel binning (y/x scaled to -1..1, as the
  /// bin boundaries of TrackResiduals::setY2XBinning). The spline of a row spans its first to its last voxel bin centre: those two are
  /// always knots, knots outside them are dropped, as are knots closer than half the narrowest voxel bin to their neighbouring knot.
  /// Empty (default): a knot at every second voxel bin, counted from both ends.
  void setY2XKnots(const std::vector<double>& knots) { mY2XKnots = knots; }

  /// get the y/x spline knots of createFromTrackResiduals (empty: the default knots)
  const std::vector<double>& getY2XKnots() const { return mY2XKnots; }

  /// sets the z/x spline knots of createFromTrackResiduals, in the coordinate of the voxel binning (z/x scaled to 0..1, i.e. z/x divided by
  /// SpacePointsCalibConfParam::maxZ2X, as the bin boundaries of TrackResiduals::setZ2XBinning). As for y/x, the first and the last voxel
  /// bin centre are always knots, knots outside them are dropped, as are knots closer than half the narrowest voxel bin to their
  /// neighbouring knot. Empty (default): a knot at every second voxel bin, counted from both ends.
  void setZ2XKnots(const std::vector<double>& knots) { mZ2XKnots = knots; }

  /// get the z/x spline knots of createFromTrackResiduals (empty: the default knots)
  const std::vector<double>& getZ2XKnots() const { return mZ2XKnots; }

  /// _______________  Main functionality  ________________________

  /// creates TPCFastSpaceChargeCorrection object from a continious space charge correction in local coordinates
  std::unique_ptr<TPCFastSpaceChargeCorrection> createFromLocalCorrection(
    std::function<void(int roc, int irow, double y, double z, double& dx, double& dy, double& dz)> correctionLocal,
    const int nKnotsY = 10, const int nKnotsZ = 20);

  /// creates TPCFastSpaceChargeCorrection object from a continuous space charge correction in local coordinates,
  /// with irregular spline knots (e.g. denser where the correction changes fast)
  /// \param correctionLocal correction function in local coordinates
  /// \param knotsY knot positions along the row, increasing; the first and the last knot are put at the row's y edges, the others in proportion
  /// \param knotsZ knot positions along the drift, increasing; the first knot is put at the central electrode, the last one at the readout
  /// \note the knots are rounded to an integer grid with 1/10 of the smallest knot distance as step (as in createFromTrackResiduals).
  ///       The correction is sampled at 6 points per knot interval over the whole grid, in y and in z.
  std::unique_ptr<TPCFastSpaceChargeCorrection> createFromLocalCorrection(
    std::function<void(int roc, int irow, double y, double z, double& dx, double& dy, double& dz)> correctionLocal,
    const std::vector<double>& knotsY, const std::vector<double>& knotsZ);

  /// creates TPCFastSpaceChargeCorrection object from a continious space charge correction in global coordinates
  std::unique_ptr<TPCFastSpaceChargeCorrection> createFromGlobalCorrection(
    std::function<void(int roc, double gx, double gy, double gz,
                       double& dgx, double& dgy, double& dgz)>
      correctionGlobal,
    const int nKnotsY = 10, const int nKnotsZ = 20);

  /// Create SpaceCharge correction out of the voxel tree
  /// \param trackResiduals TrackResiduals object
  /// \param voxResTree TTree with voxel residuals
  /// \param voxResTreeInverse TTree with inverse voxel residuals
  /// \param useSmoothed if true, use smoothed residuals
  /// \param invertSigns if true, invert the signs of the residuals
  /// \param fitPointsDirect debug: pointer to the data used for the direct correction
  /// \param fitPointsInverse debug: pointer to the data used for the inverse correction
  /// \return pointer to the created TPCFastSpaceChargeCorrection object
  /// \note voxel trees wont be changed. They are read as non-const because of the ROOT::TTreeProcessorMT interface
  ///
  std::unique_ptr<o2::gpu::TPCFastSpaceChargeCorrection> createFromTrackResiduals(
    const o2::tpc::TrackResiduals& trackResiduals, TTree* voxResTree, TTree* voxResTreeInverse, //
    bool useSmoothed, bool invertSigns,                                                         //
    TPCFastSpaceChargeCorrectionMap* fitPointsDirect = nullptr,
    TPCFastSpaceChargeCorrectionMap* fitPointsInverse = nullptr);

  /// _______________  Utilities   ________________________

  const TPCFastTransformGeo& getGeometry() { return mGeo; }

  TPCFastSpaceChargeCorrectionMap& getCorrectionMap() { return mCorrectionMap; }

  void testGeometry(const TPCFastTransformGeo& geo) const;

  /// initialise inverse transformation
  void initInverse(o2::gpu::TPCFastSpaceChargeCorrection& correction, bool prn);

  /// initialise inverse transformation from linear combination of several input corrections
  void initInverse(std::vector<o2::gpu::TPCFastSpaceChargeCorrection*>& corrections, const std::vector<float>& scaling, bool prn);

  /// weighted add of several corrections
  /// \param mainCorrection main correction
  /// \param scale scaling factor for the main correction
  /// \param additionalCorrections vector of pairs of additional corrections and their scaling factors
  /// \return main correction merged with additional corrections
  void addCorrections(
    o2::gpu::TPCFastSpaceChargeCorrection& mainCorrection, double scale,
    const std::vector<std::pair<const o2::gpu::TPCFastSpaceChargeCorrection*, double>>& additionalCorrections);

  /// weighted add of several corrections with scaling factors which depend on the sector and optionally on |z|
  /// \param mainCorrection main correction
  /// \param scale scaling factor for the main correction
  /// \param additionalCorrections additional corrections and their scaling factors
  /// \return main correction merged with additional corrections
  void addCorrections(
    o2::gpu::TPCFastSpaceChargeCorrection& mainCorrection, SectorScales scale,
    const std::vector<AdditionalCorrection>& additionalCorrections);

  /// merge of two corrections sector-wise
  /// \param destinationCorrection main correction to which the source correction will be added
  /// \param sourceCorrection correction to be added to the main correction
  /// \param sectors vector of sector indices for which the correction will be added
  /// \return main correction merged with the source correction
  void mergeCorrections(
    o2::gpu::TPCFastSpaceChargeCorrection& destinationCorrection, const o2::gpu::TPCFastSpaceChargeCorrection& sourceCorrection,
    const std::vector<int>& sectors);

  /// how far the voxel mean is allowed to be outside of the voxel (1.1 means 10%)
  void setVoxelMeanValidityRange(double range)
  {
    mVoxelMeanValidityRange = range;
  }

  double getVoxelMeanValidityRange() const { return mVoxelMeanValidityRange; }

  /// debug: if true, use voxel centers instead of the fitted positions for correction
  void setDebugUseVoxelCenters();

  bool isDebugUseVoxelCenters() const { return mDebugUseVoxelCenters; }

  /// debug: if true, mirror the data from the A side to the C side of the TPC
  void setDebugMirrorAdata2C();

  bool isDebugMirrorAdata2C() const { return mDebugMirrorAdata2C; }

 private:
  /// geometry initialization
  void initGeometry();

  void fillSpaceChargeCorrectionFromMap(TPCFastSpaceChargeCorrection& correction, bool processingInverseCorrection);

  static TPCFastSpaceChargeCorrectionHelper* sInstance; ///< singleton instance
  bool mIsInitialized = 0;                              ///< initialization flag
  int mNthreads = 1;                                    ///< n of threads to use
  std::vector<double> mY2XKnots;                        ///< y/x spline knots of createFromTrackResiduals (empty: the default)
  std::vector<double> mZ2XKnots;                        ///< z/x spline knots of createFromTrackResiduals (empty: the default)
  TPCFastTransformGeo mGeo;                             ///< geometry parameters

  TPCFastSpaceChargeCorrectionMap mCorrectionMap{0, 0};

  double mVoxelMeanValidityRange{1.1}; ///< debug: how far the voxel mean is allowed to be outside of the voxel (1.1 means 10%)

  bool mDebugUseVoxelCenters{false}; ///< debug: if true, use voxel centers instead of the fitted positions for correction
  bool mDebugMirrorAdata2C{false};   ///< debug: if true, mirror the data from the A side to the C side of the TPC

  ClassDefNV(TPCFastSpaceChargeCorrectionHelper, 0);
};

} // namespace tpc
} // namespace o2
#endif

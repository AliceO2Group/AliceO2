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

/// \file GPUTPCGMTrackParam.cxx
/// \author David Rohr, Sergey Gorbunov

#define GPUCA_CADEBUG 0
// #define DEBUG_REBUILD_MC

#include "GPUTPCDef.h"
#include "GPUTPCGMTrackParam.h"
#include "GPUTPCGMPhysicalTrackModel.h"
#include "GPUTPCGMPropagator.h"
#include "GPUTPCGMBorderTrack.h"
#include "GPUTPCGMMergedTrack.h"
#include "GPUTPCGMPolynomialField.h"
#include "GPUTPCGMMerger.h"
#include "GPUTPCGMMergerRebuildInternal.h"
#include "GPUTPCTracker.h"
#include "GPUdEdx.h"
#include "GPUParam.h"
#include "GPUO2DataTypes.h"
#include "GPUConstantMem.h"
#include "TPCFastTransformPOD.h"
#include "GPUTPCConvertImpl.h"
#include "GPUTPCGMMergerTypes.h"
#include "GPUParam.inc"
#include "GPUGetConstexpr.h"

#ifdef GPUCA_CADEBUG_ENABLED
#include "GPUSettings.h"
#include <set>
#include <string>
#include <cstring>
#include "AliHLTTPCClusterMCData.h"
static thread_local bool CADEBUG_CONDITION = true;
#endif

#ifndef GPUCA_GPUCODE
#include "SimulationDataFormat/ConstMCTruthContainer.h"
#include "SimulationDataFormat/MCCompLabel.h"
#ifdef DEBUG_REBUILD_MC
#include "GPUQAHelper.h"
#endif
#endif

#ifndef GPUCA_GPUCODE_DEVICE
#include <cmath>
#include <cstdlib>
#endif

using namespace o2::gpu;
using namespace o2::tpc;

struct GPUTPCGMTrackParam::ExtrapolationState {
  float segmentStartChi2, lastFoundX, lastFoundAlpha;
  uint8_t lastGoodRow, lastExtrapolateRow, lastFoundRow, consecGoodRows, segmentRows;
  bool revert;
};

template <bool rebuiltKernel, bool retryAttempt>
GPUd() bool GPUTPCGMTrackParam::Fit(GPUTPCGMMerger& GPUrestrict() merger, GPUTPCGMMergerRebuildTmp* GPUrestrict() tmpRows, const int32_t iTrk, int32_t& GPUrestrict() N, int32_t& GPUrestrict() NTolerated, float& GPUrestrict() Alpha, GPUTPCGMMergedTrack& GPUrestrict() track)
{
  constexpr float maxSinPhi = constants::MAX_SIN_PHI;

  const GPUParam& GPUrestrict() param = merger.Param();
  GPUCA_RTC_CONSTEXPR const bool rebuilt = retryAttempt ? GPUCA_GET_CONSTEXPR(param.rec.tpc, rebuildTrackInFit) : rebuiltKernel; // The retry runs on the rebuilt tracks if the rebuild is enabled
  GPUCA_RTC_CONSTEXPR const float maxSinForUpdate = GPUCA_GET_CONSTEXPR(param.rec.tpc, maxSinPhiForFitUpdate);
  GPUTPCGMMergedTrackHit* GPUrestrict() clusters = merger.Clusters() + track.FirstClusterRef();

  GPUdEdx dEdx, dEdxAlt;
  GPUTPCGMPropagator prop;
  gputpcgmmergertypes::InterpolationErrors interpolation;
  prop.SetMaterialTPC();
  prop.SetPolynomialField(&param.polynomialField);
  prop.SetMaxSinPhi(maxSinPhi);
  if GPUCA_RTC_CONSTEXPR ((GPUCA_GET_CONSTEXPR(param.rec.tpc, rebuildTrackInFit) && !rebuilt) || GPUCA_GET_CONSTEXPR(param.rec.tpc, mergerInterpolateErrors)) { // Both the rebuild ways and the interpolation-rejection ways fill the interpolation
    for (uint32_t i = 0; i < interpolation.size; i++) {                                                                                                         // TODO: Tune the zeroing range
      interpolation.hit[i].markInvalid();
    }
  }
  if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.rec.tpc, rebuildTrackInFit) && !rebuilt) {
    merger.TrackRebuildHelper()[iTrk].highInclRowLow = merger.TrackRebuildHelper()[iTrk].highInclRowHigh = 255;
  }

  GPUCA_RTC_CONSTEXPR const int8_t nWays = GPUCA_GET_CONSTEXPR(param.rec.tpc, nWays);
  const int32_t maxN = N;
  if (rebuilt && param.par.continuousTracking && !track.CCE() && !track.Looper()) { // The rebuilt track can have other first / last clusters than the track the Z shift was computed for
    const float t0 = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[clusters[0].num].getTime(), tN = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[clusters[maxN - 1].num].getTime();
    ConstrainZ(merger, clusters[0].sector, CAMath::Max(t0, tN), CAMath::Min(t0, tN));
  }
  int32_t ihitStart = 0;
  int32_t ihitStartInterpolateReject = 0; // First hit of the interpolation rejection way, the hits beyond are not covered by its search for adjacent clusters
  int32_t interpolatedStart = 0;
  float covYYUpd = 0.f;
  float deltaZ = 0.f;
  GPUCA_RTC_CONSTEXPR const int8_t wayRebuildStart = GPUCA_GET_CONSTEXPR(param.rec.tpc, mergerInitial3wayFit) ? 2 : 0;
  GPUCA_RTC_CONSTEXPR const bool adjacentInRebuild = GPUCA_GET_CONSTEXPR(param.rec.tpc, rebuildTrackInFit) && !GPUCA_GET_CONSTEXPR(param.rec.tpc, mergerInterpolateErrors);
  const int8_t adjacentLeg = 1 + (track.Leg() == 0);

  for (int8_t iWay = rebuilt ? (wayRebuildStart + 2) : 0; iWay < nWays; iWay++) { // TODO DR: Unrolling has no performance improvement on GPU, why?
    GPUbarrierWarp();                                                             // TODO: Validate on different GPUs, check if we should do similar things in other places
    int16_t nMissed = 0, nMissedHard = 0;                                         // nMissed: cluster rejected, fit failure. nMissedHard: also propagation failure / high incl.
    float sumInvSqrtCharge = 0.f;                                                 // TODO: Compute in first iteration and store!
    int16_t nAvgCharge = 0;

    int16_t resetT0 = CAMath::Max(10, CAMath::Min<int32_t>(40, 150.f / CAMath::Abs(mP[4])));
    const bool refit = (nWays == 1 || iWay >= 1);
    const bool finalOutInFit = iWay >= nWays - 2;
    const bool finalFit = iWay == nWays - 1;

    if (iWay && finalFit) {
      StoreOuter(&track.OuterParam(), rebuilt && iWay == wayRebuildStart + 2 ? Alpha : prop.GetAlpha()); // In the first way of the rebuilt pass, prop is not yet initialized
    }

    ResetCovariance();
    prop.SetSeedingErrors(!(refit && !retryAttempt));
    prop.SetFitInProjections(true); // param.rec.fitInProjections == -1 ? (iWay == 0) : param.rec.fitInProjections); // TODO: Reenable once fixed
    prop.SetPropagateBzOnly(param.rec.fitPropagateBzOnly == -1 ? !finalFit : param.rec.fitPropagateBzOnly);
    prop.SetMatLUT((param.rec.useMatLUT && finalFit) ? merger.GetConstantMem()->calibObjects.matLUT : nullptr);
    prop.SetTrack(this, iWay && (!rebuilt || iWay > wayRebuildStart + 2) ? prop.GetAlpha() : Alpha);
    ConstrainSinPhi(iWay == 0 ? 0.95f : constants::MAX_SIN_PHI_LOW);
    CADEBUG(printf("Fitting track %d way %d (sector %d, alpha %f) !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n", iTrk, iWay, CAMath::Float2IntRn(prop.GetAlpha() / GPUTPCGeometry::kSectAngle()) + (mP[1] < 0 ? 18 : 0), prop.GetAlpha()));

    N = NTolerated = 0;
    uint8_t lastUpdateRow = 255, lastPropagateRow = 255, lastSector = 255, lastIndexRow = 255, lastIndexSector = 255;
    bool fitBroken = false;
    float lastUpdateX = -1;
    const bool inFlyDirection = iWay & 1;
    const int8_t wayDirection = (iWay & 1) ? -1 : 1;
    const bool searchSkippedHits = param.rec.tpc.rebuildTrackInFit && iWay == wayRebuildStart + 1 && (param.rec.tpc.rebuildTrackMaxNonIntCov > 0 ? !(param.rec.tpc.disableRebuildAttachment & 4) : adjacentInRebuild); // Search at the interpolated position for hits the fit skips or stops at. With maxNonIntCov 0 no one-sided candidates, only the adjacent search

    if (param.rec.tpc.mergerInterpolateErrors && iWay == nWays - 2) {
      ihitStartInterpolateReject = ihitStart;
    }
    for (int32_t ihit = ihitStart, interpolationIndex = interpolatedStart; ihit >= 0 && ihit < maxN; ihit += wayDirection) {
      if (lastIndexRow != 255) { // One index per pad row (2 if the track has clusters of 2 sectors in the row), counted also for hits skipped below, such that all ways use the same index for a hit
        interpolationIndex += (clusters[ihit].row == lastIndexRow ? (int32_t)(clusters[ihit].sector != lastIndexSector) : CAMath::Abs(clusters[ihit].row - lastIndexRow)) * wayDirection;
      }
      lastIndexRow = clusters[ihit].row;
      lastIndexSector = clusters[ihit].sector;
      if GPUCA_RTC_CONSTEXPR (!GPUCA_GET_CONSTEXPR(param.rec.tpc, rebuildTrackInFit) || rebuilt) {
        if ((param.rec.tpc.trackFitAbortNMissedHits > 0 && nMissed >= param.rec.tpc.trackFitAbortNMissedHits) || nMissedHard >= param.rec.tpc.trackFitAbortNMissedHitsHard) { // Too many missed hits in a row, abort this way and drop the remaining hits
          CADEBUG(printf("\tAborting at hit %d: %d, %d hits rejected\n", ihit, nMissed, nMissedHard));
          if (finalOutInFit) {
            MarkClusters(clusters, ihit, wayDirection > 0 ? maxN - 1 : 0, wayDirection, GPUTPCGMMergedTrackHit::flagRejectErr);
          }
          break;
        }
        if ((clusters[ihit].state & GPUTPCGMMergedTrackHit::flagReject) || (rebuilt && (clusters[ihit].state & GPUTPCGMMergedTrackHit::flagHighIncl))) {
          CADEBUG(printf("\tSkipping hit %d, flag %X\n", ihit, (int32_t)clusters[ihit].state));
          if (rebuilt && (clusters[ihit].state & GPUTPCGMMergedTrackHit::flagHighIncl)) {
            NTolerated++;
          }
          continue;
        }
      }

      const bool allowChangeClusters = finalOutInFit && (nWays == 1 || ((iWay & 1) ? (ihit <= CAMath::Max(maxN / 2, maxN - 30)) : (ihit >= CAMath::Min(maxN / 2, 30))));

      const int32_t ihitMergeFirst = ihit;
      uint8_t clusterState = clusters[ihit].state;
      const float clAlpha = param.Alpha(clusters[ihit].sector);
      float xx, yy, zz;
      const int8_t currentClusterStatus = MergeDoubleRowClusters(ihit, wayDirection, clusters, merger, prop, xx, yy, zz, maxN, clAlpha, clusterState, (param.rec.tpc.rebuildTrackInFit && !param.rec.tpc.mergerInterpolateErrors) ? rebuilt : allowChangeClusters);
      // TODO: Check about tracks who have clusters in the same row multiple times in different sectors

      const auto& cluster = clusters[ihit];
      CADEBUG(printf("\tSector %2d %11sTrack   Alpha %8.3f %s, X %8.3f - Y %8.3f, Z %8.3f   -   QPt %7.2f (%7.2f), SP %5.2f (%5.2f) %28s    ---   Cov sY %8.3f sZ %8.3f sSP %8.3f sPt %8.3f   -   YPt %8.3f\n", (int32_t)cluster.sector, "", prop.GetAlpha(), (CAMath::Abs(prop.GetAlpha() - clAlpha) < 0.01 ? "   " : " R!"), mX, mP[0], mP[1], mP[4], prop.GetQPt0(), mP[2], prop.GetSinPhi0(), "", sqrtf(CAMath::Max(0.f, mC[0])), sqrtf(CAMath::Max(0.f, mC[2])), sqrtf(CAMath::Max(0.f, mC[5])), sqrtf(CAMath::Max(0.f, mC[14])), mC[10]));
      CADEBUG(printf("\tHit %3d/%3d Row %3d: Cluster Alpha %8.3f %3d, X %8.3f - Y %8.3f, Z %8.3f (Missed %d, %d)\n", ihit, maxN, (int32_t)clusters[ihit].row, clAlpha, (int32_t)clusters[ihit].sector, xx, yy, zz, nMissed, nMissedHard));

      const uint8_t rowGap = lastPropagateRow == 255 ? 0 : CAMath::Max(0, CAMath::Abs(cluster.row - lastPropagateRow) - 1);
      if GPUCA_RTC_CONSTEXPR (rebuilt) {
        interpolationIndex = ihit;
      } else if ((uint32_t)interpolationIndex >= interpolation.size) { // covers all indices of the row gap, since they are monotonic
        merger.raiseError(GPUErrors::ERROR_MERGER_INTERPOLATION_OVERFLOW, interpolationIndex, interpolation.size);
        fitBroken = true;
        break;
      }

      uint8_t dEdxSubThresholdRow = 255;
      if (rowGap) {
        const bool dodEdx = param.dodEdxEnabled && param.rec.tpc.adddEdxSubThresholdClusters && finalFit && CAMath::Abs(cluster.row - lastUpdateRow) == 2 && cluster.sector == lastSector && currentClusterStatus == 0;
        const bool crossCE = lastSector != 255 && ((cluster.sector >= GPUTPCGeometry::NSECTORS / 2) != (lastSector >= GPUTPCGeometry::NSECTORS / 2));
        const bool ceOverlap = crossCE && ((cluster.row > lastPropagateRow) != ((clusters[0].row < clusters[maxN - 1].row) ^ (iWay & 1))); // Row gap goes backwards at the CE crossing, these rows were already searched on both sides
        const bool doAttach = (adjacentInRebuild ? (iWay == wayRebuildStart + 1 && !ceOverlap) : (allowChangeClusters && !param.rec.tpc.rebuildTrackInFit)) && !(param.rec.tpc.disableMarkAdjacent & 2);
        const uint8_t doInterpolate = (!param.rec.tpc.rebuildTrackInFit || (param.rec.tpc.disableRebuildAttachment & 2) || ceOverlap) ? 0 : (iWay == wayRebuildStart ? 1 : (iWay == wayRebuildStart + 1 ? 2 : 0));
        if (lastUpdateRow != 255 && (dodEdx || doAttach || doInterpolate)) {
          const int8_t step = cluster.row > lastPropagateRow ? 1 : -1;
          const uint8_t sector = lastSector;

          for (int32_t iRow = lastPropagateRow + step, index = rebuilt ? interpolationIndex : (interpolationIndex - rowGap * wayDirection); iRow != cluster.row; iRow += step, index += wayDirection) {
            float tmpX, tmpY, tmpZ;
            if (prop.GetPropagatedYZ(GPUTPCGeometry::Row2X(iRow), tmpY, tmpZ)) {
              break;
            }
            merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoX(sector, iRow, tmpY, tmpZ, tmpX);
            if (prop.PropagateToXAlpha(tmpX, prop.GetAlpha(), inFlyDirection)) {
              break;
            }
            FitAddRow(iRow, sector, iTrk, track, prop, inFlyDirection, merger, tmpRows, &dEdxSubThresholdRow, dodEdx, doAttach, doInterpolate, interpolation.hit[index], deltaZ, sumInvSqrtCharge, nAvgCharge);
            if (crossCE && doInterpolate == 2) { // Track crosses the CE within the row gap, search also on the other side, the sector there has the same alpha
              FitAddRow(iRow, sector >= GPUTPCGeometry::NSECTORS / 2 ? sector - GPUTPCGeometry::NSECTORS / 2 : sector + GPUTPCGeometry::NSECTORS / 2, iTrk, track, prop, inFlyDirection, merger, tmpRows, &dEdxSubThresholdRow, false, false, doInterpolate, interpolation.hit[index], deltaZ, sumInvSqrtCharge, nAvgCharge);
            }
          }
        }
      }
      lastPropagateRow = cluster.row;

      auto& inter = interpolation.hit[interpolationIndex];
      const int8_t retValProp = prop.PropagateToXAlpha(xx, clAlpha, inFlyDirection);
      if ((retValProp == -2 &&                                                  // Rotation failed, try to bring to new x with old alpha first, rotate, and then propagate to x, alpha
           (prop.PropagateToXAlpha(xx, prop.GetAlpha(), inFlyDirection) != 0 || // Cannot rotate to new alpha at all
            prop.PropagateToXAlpha(xx, clAlpha, inFlyDirection))) ||            // propagation fails nonetheless
          retValProp) {                                                         // failed for other reason but rotation
        CADEBUG(printf(" --- break-prop\n"));
        MarkClusters(clusters, ihitMergeFirst, ihit, wayDirection, GPUTPCGMMergedTrackHit::flagHighIncl);
        nMissedHard++;
        NTolerated++;
        MarkAdjacentSearch(param, iWay, inter);
        if (searchSkippedHits) {
          FindBestInterpolatedHit(merger, tmpRows, inter, cluster.sector, cluster.row, deltaZ, sumInvSqrtCharge, nAvgCharge, prop, iTrk, true, adjacentInRebuild && !(param.rec.tpc.disableMarkAdjacent & 1) ? adjacentLeg : 0);
        }
        continue;
      }
      // clang-format off
      CADEBUG(if (!CheckCov()){printf("INVALID COV AFTER PROPAGATE!!!\n");});
      CADEBUG(printf("\t%21sPropaga Alpha %8.3f    , X %8.3f - Y %8.3f, Z %8.3f   -   QPt %7.2f (%7.2f), SP %5.2f (%5.2f)   ---   Res %8.3f %8.3f   ---   Cov sY %8.3f sZ %8.3f sSP %8.3f sPt %8.3f   -   YPt %8.3f   -   PErr %d\n", "", prop.GetAlpha(), mX, mP[0], mP[1], mP[4], prop.GetQPt0(), mP[2], prop.GetSinPhi0(), mP[0] - yy, mP[1] - zz, sqrtf(CAMath::Max(0.f, mC[0])), sqrtf(CAMath::Max(0.f, mC[2])), sqrtf(CAMath::Max(0.f, mC[5])), sqrtf(CAMath::Max(0.f, mC[14])), mC[10], retValProp));
      // clang-format on
      if (mNDF >= 0 && (mC[0] > param.rec.tpc.trackFitCovLimit || mC[2] > param.rec.tpc.trackFitCovLimit)) {
        if (searchSkippedHits) {
          InterpolateMissingRows(merger, tmpRows, interpolation, clusters, ihit, interpolationIndex, cluster.row, deltaZ, sumInvSqrtCharge, nAvgCharge, prop, iTrk, adjacentInRebuild && !(param.rec.tpc.disableMarkAdjacent & 1) ? adjacentLeg : 0);
        }
        MarkAdjacentSearch(param, iWay, inter);
        fitBroken = true;
        break; // bad chi2 for the whole track, stop the fit
      }

      float uncorrectedY = -1e6f;
      if (param.rec.tpc.rebuildTrackInFit && iWay == wayRebuildStart + 1 && !(param.rec.tpc.disableRebuildAttachment & 1)) {
        uncorrectedY = FindBestInterpolatedHit(merger, tmpRows, inter, cluster.sector, cluster.row, deltaZ, sumInvSqrtCharge, nAvgCharge, prop, iTrk, false, adjacentInRebuild && !(param.rec.tpc.disableMarkAdjacent & 1) ? adjacentLeg : 0);                                              // TODO: Check whether we do not need to use track Y for some rejection steps
      } else if (adjacentInRebuild ? iWay == wayRebuildStart + 1 : (param.rec.tpc.mergerInterpolateErrors ? (finalFit && (retryAttempt || !inter.isValid() || (ihit - ihitStartInterpolateReject) * wayDirection > 0 || (param.rec.tpc.disableMarkAdjacent & 1))) : allowChangeClusters)) { // With interpolation rejection: in the last way all hits InterpolateReject did not search: in a retry, beyond its first hit, or without interpolated position (also invalidated where it skipped a hit)
        uncorrectedY = FindAdjacentClusters(merger, cluster.sector, cluster.row, iTrk, track.Leg() == 0, prop);
      }
      if (param.rec.tpc.rejectEdgeClustersInTrackFit && uncorrectedY <= -1e6f) {
        float tmpZ;
        merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoNominalYZ(cluster.sector, cluster.row, mP[0], mP[1], uncorrectedY, tmpZ);
      }

      HandleCrossCE(param, cluster.sector, lastSector);
      lastSector = cluster.sector;

      if ((param.rec.tpc.mergerInterpolateErrors && iWay == nWays - 3) || (param.rec.tpc.rebuildTrackInFit && iWay == wayRebuildStart)) {
        prop.InterpolateFill(&inter);
      }

      if (currentClusterStatus) {
        nMissed++;
        nMissedHard++;
        MarkAdjacentSearch(param, iWay, inter);
        continue;
      }

      if (mNDF > 0 && CAMath::Abs(prop.GetSinPhi0()) >= maxSinForUpdate) { // TODO: If NDF is large enough, and mP[2] is not yet out of range, reinit linearization
        const bool inward = clusters[0].row > clusters[maxN - 1].row;
        const bool markHighIncl = (mP[2] > 0) ^ (mP[4] < 0) ^ inward ^ (iWay & 1);
        if (mNDF > 10 && CAMath::Abs(mP[2]) < maxSinForUpdate && markHighIncl) {
          CADEBUG(printf("Reinit linearization\n"));
          prop.SetTrack(this, prop.GetAlpha());
        } else {
          if (!markHighIncl && nWays > 1 && CAMath::Abs(mP[2]) < maxSinPhi && CAMath::Max(CAMath::Abs(yy - mP[0]), CAMath::Abs(zz - mP[1])) <= 5.f) { // abs(sinPhi) decreases in the direction we are going (we come from another sector) and the cluster is close: continue from the cluster position, a normal update could distort sinPhi and QPt at this inclination
            float err2Y, err2Z;
            prop.GetErr2(err2Y, err2Z, param, zz, cluster.row, clusterState, cluster.sector, -1.f, 0.f, 0.f);
            prop.Model().Y() = mP[0] = yy; // Like an update that takes the position fully from the cluster and leaves the other parameters untouched
            prop.Model().Z() = mP[1] = zz;
            mC[0] = err2Y;
            mC[2] = err2Z;
            mC[1] = mC[3] = mC[4] = mC[6] = mC[7] = mC[10] = mC[11] = 0.f;
            lastUpdateX = mX;
          } else {
            nMissedHard++;
          }
          MarkClusters(clusters, ihitMergeFirst, ihit, wayDirection, GPUTPCGMMergedTrackHit::flagHighIncl);
          CADEBUG(printf(" --- break-sinphi\n"));
          NTolerated++;
          if (param.rec.tpc.rebuildTrackInFit && markHighIncl) {
            if (inward ^ (iWay & 1)) {
              if (merger.TrackRebuildHelper()[iTrk].highInclRowLow == 255) {
                merger.TrackRebuildHelper()[iTrk].highInclRowLow = cluster.row;
              }
            } else {
              if (merger.TrackRebuildHelper()[iTrk].highInclRowHigh == 255) {
                merger.TrackRebuildHelper()[iTrk].highInclRowHigh = cluster.row;
              }
            }
            // TODO: We can perhaps break here, if we pick up remaining rows
          }
          MarkAdjacentSearch(param, iWay, inter);
          continue;
        }
      }

      const int8_t retValHit = FitHit(merger, tmpRows, iTrk, track, xx, yy, zz, clusterState, clAlpha, iWay, inFlyDirection, deltaZ, lastUpdateX, clusters, prop, inter, dEdx, dEdxAlt, sumInvSqrtCharge, nAvgCharge, ihit, ihitMergeFirst, allowChangeClusters, refit, finalFit, nMissed, nMissedHard, uncorrectedY, retryAttempt);
      if (retValHit == 0) {
        DodEdx(dEdx, dEdxAlt, merger, finalFit, ihit, ihitMergeFirst, wayDirection, clusters, clusterState, zz, dEdxSubThresholdRow GPUCA_DEBUG_STREAMER_CHECK(, iTrk));
        if (CAMath::Abs(mP[4]) * param.qptB5Scaler > 10 && --resetT0 <= 0 && CAMath::Abs(mP[2]) < 0.15f && CAMath::Square(mP[0] - prop.Model().Y()) + CAMath::Square(mP[1] - prop.Model().Z()) > 1) { // TODO: Could be investigated to reinit the linearization also when sinPhi drifts away from it (a reinit when QPt differs makes things worse, early in the way the QPt of the linearization is usually the better one)
          CADEBUG(printf("Reinit linearization: way %d, QPt %7.2f (%7.2f), SP %5.2f (%5.2f), NDF %d\n", iWay, mP[4], prop.GetQPt0(), mP[2], prop.GetSinPhi0(), mNDF));
          prop.SetTrack(this, prop.GetAlpha());
          resetT0 = 20;
        }

        ihitStart = ihit;
        interpolatedStart = interpolationIndex;
        N++;
        covYYUpd = mC[0];
        if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.rec.tpc, rebuildTrackInFit) && !rebuilt) { // The high inclination row range is valid only if it lasts until the end of the way, reset it since this later hit was fitted
          auto& highInclRow = ((clusters[0].row > clusters[maxN - 1].row) ^ (iWay & 1)) ? merger.TrackRebuildHelper()[iTrk].highInclRowLow : merger.TrackRebuildHelper()[iTrk].highInclRowHigh;
          if (highInclRow != 255) {
            highInclRow = 255;
          }
        }
      } else if (retValHit == 1) {
        if (searchSkippedHits) {
          InterpolateMissingRows(merger, tmpRows, interpolation, clusters, ihit + wayDirection, interpolationIndex + wayDirection, cluster.row, deltaZ, sumInvSqrtCharge, nAvgCharge, prop, iTrk, adjacentInRebuild && !(param.rec.tpc.disableMarkAdjacent & 1) ? adjacentLeg : 0);
        }
        fitBroken = true;
        break;
      }

      lastUpdateRow = cluster.row;
      assert(((!param.rec.tpc.rebuildTrackInFit || iWay != wayRebuildStart + 1) && (!param.rec.tpc.mergerInterpolateErrors || iWay != nWays - 2)) || ihit || interpolationIndex == 0);
    }
    if (!(iWay & 1) && !finalFit && !track.CCE() && !track.Looper()) {
      deltaZ = ShiftZ(clusters, merger, maxN);
    } else {
      deltaZ = 0.f;
    }

    const bool upwards = (clusters[0].row < clusters[maxN - 1].row) ^ (iWay & 1);
    if (param.rec.tpc.rebuildTrackInFit && !rebuilt && !(param.rec.tpc.disableRebuildAttachment & 16) && param.rec.tpc.rebuildTrackMaxNonIntCov > 0 && iWay >= wayRebuildStart && !(fitBroken && iWay == wayRebuildStart + 1) && CAMath::Abs(mP[2]) < maxSinForUpdate && lastUpdateRow != 255 && mNDF > (int32_t)param.rec.tpc.rebuildTrackNonIntMinNDF) {
      const int8_t up = upwards ? 1 : -1;
      int8_t sector = lastSector;
      CADEBUG(if (merger.MergedTrackMC()) printf("Extrapolate Start Track %d - sector %2d row %3d %s - fake %d\n", iTrk, sector, (int32_t)lastPropagateRow, upwards ? "upwards" : "downwards", (int)merger.MergedTrackMC()[iTrk].isFake()));
      ExtrapolationState es;
      es.lastGoodRow = es.lastExtrapolateRow = es.lastFoundRow = lastPropagateRow;
      es.consecGoodRows = ihitStart == ((iWay & 1) ? 0 : maxN - 1) ? param.rec.tpc.rebuildTrackExtrMinConsecGoodRows : 0; // Continue the track directly only if its last hit was accepted in the fit
      es.segmentRows = 0;
      es.segmentStartChi2 = mChi2;
      es.lastFoundX = es.lastFoundAlpha = 0.f;
      es.revert = false;
      const float qPtStart = mP[4], alphaStart = prop.GetAlpha();
      const GPUTPCGMTrackParam paramStart = *this; // To revert to if the extrapolation fails
      prop.SetTrack(this, prop.GetAlpha());
      const uint8_t iExtrapolatedRow = ExtrapolateRows<false>(merger, tmpRows, prop, es, sector, lastPropagateRow, up, inFlyDirection, refit, sumInvSqrtCharge, nAvgCharge, deltaZ, iTrk, adjacentInRebuild && !(param.rec.tpc.disableMarkAdjacent & 4) ? adjacentLeg : 0, param.rec.tpc.rebuildTrackMaxNonIntCov, qPtStart);
      const uint8_t lastGoodRow = es.lastGoodRow, lastFoundRow = es.lastFoundRow;
      const float lastFoundX = es.lastFoundX, lastFoundAlpha = es.lastFoundAlpha;
      const bool revert = es.revert;
      if (finalOutInFit && !(param.rec.tpc.disableMarkAdjacent & 8) && iExtrapolatedRow < GPUTPCGeometry::NROWS) { // Continue the looper following from where the extrapolation stopped
        StoreLoopPropagation(merger, sector, iExtrapolatedRow, iTrk, up == 1, inFlyDirection, prop.GetAlpha());
        CADEBUG(printf("\t\tSTORING %d extrapolated row %d sector %d out %d\n", iTrk, (int)iExtrapolatedRow, sector, up == 1));
      }
      const int16_t rowsMoved = CAMath::Abs((int32_t)(iExtrapolatedRow < GPUTPCGeometry::NROWS ? iExtrapolatedRow : (uint8_t)(iExtrapolatedRow - up)) - (int32_t)lastGoodRow); // 255 after row 0 with up = -1
      if (revert || lastGoodRow == lastPropagateRow || lastFoundRow != lastGoodRow || (iWay == wayRebuildStart && sector != lastSector) || rowsMoved > param.rec.tpc.rebuildTrackExtrMaxRowsBack || (rowsMoved && prop.PropagateToXAlpha(lastFoundX, lastFoundAlpha, !inFlyDirection))) {
        *this = paramStart; // Failure, nothing accepted, rejected clusters in the fit, sector changed before the next way goes back, or too far from the last accepted cluster to go back to it
        prop.SetTrack(this, alphaStart);
      }
    } else if (finalOutInFit && lastUpdateRow != 255 && !retryAttempt) {
      int8_t loopStored = -1; // Not attempted: handle like no looper
      if GPUCA_RTC_CONSTEXPR (!(GPUCA_GET_CONSTEXPR(param.rec.tpc, disableMarkAdjacent) & 8)) {
        loopStored = StoreLoopPropagation(merger, lastSector, lastUpdateRow, iTrk, lastUpdateRow > clusters[(iWay & 1) ? (maxN - 1) : 0].row, inFlyDirection, prop.GetAlpha());
        CADEBUG(printf("\t\tSTORING %d lastUpdateRow %d row %d out %d\n", iTrk, (int)lastUpdateRow, (int)clusters[(iWay & 1) ? (maxN - 1) : 0].row, lastUpdateRow > clusters[(iWay & 1) ? (maxN - 1) : 0].row));
      }
      if (loopStored == -1 && GPUTPCGMMerger::FollowExtrapolationEnabled(param) && !fitBroken && CAMath::Abs(mP[2]) < maxSinForUpdate && mNDF > (int32_t)param.rec.tpc.rebuildTrackNonIntMinNDF && (!GPUTPCGMMerger::FollowExtrapolationAfterRebuild(param) || (track.Leg() == 0 && CAMath::Abs(GetQPt() * param.qptB5Scaler) <= param.rec.tpc.rejectQPtB5))) {
        StoreFollowExtrapolation(merger, lastSector, lastPropagateRow, iTrk, upwards, inFlyDirection, prop.GetAlpha()); // Follow the track beyond its end for adjacent clusters (same conditions as for the extrapolation), in the 5-way fit only to protect clusters, i.e. for good legs of tracks not rejected by rejectQPtB5
      }
    }

    if (param.rec.tpc.rebuildTrackInFit && iWay == wayRebuildStart + 1) {
      Alpha = prop.GetAlpha();
      if (ihitStart != 0) {
        MarkClusters(clusters, 0, ihitStart - 1, 1, GPUTPCGMMergedTrackHit::flagHighIncl);
        if (CAMath::Abs(clusters[ihitStart].row - clusters[0].row) > param.rec.tpc.rebuildTrackMaxRowsFromEnd) { // The fit ended far away from the end of the track, the final fit cannot start from there, so let it start from the original parameters like the first way
          const int32_t ndf = mNDF;
          const float chi2 = mChi2;
          *this = track.GetParam();
          mNDF = ndf;
          mChi2 = chi2;
          Alpha = track.GetAlpha();
        }
      }
      return true;
    }
  }
  ConstrainSinPhi();

  GPUCA_DEBUG_STREAMER_CHECK(if (o2::utils::DebugStreamer::checkStream(o2::utils::StreamFlags::streamUpdateTrack, iTrk)) {
    o2::utils::DebugStreamer::instance()->getStreamer("debug_accept_track", "UPDATE") << o2::utils::DebugStreamer::instance()->getUniqueTreeName("debug_accept_track").data() << "iTrk=" << iTrk << "outerParam=" << track.OuterParam() << "track=" << this << "ihitStart=" << ihitStart << "\n";
  })

  if (!(N + NTolerated >= (int32_t)merger.MinHitsForQPt(mP[4], mC[14]) && 2 * NTolerated <= CAMath::Max(10, N) && CheckNumericalQuality(covYYUpd))) {
    return false; // TODO: NTolerated should never become that large, check what is going wrong!
  }
  if (param.rec.tpc.minNClustersFinalTrack != -1 && N + NTolerated < param.rec.tpc.minNClustersFinalTrack) {
    return false;
  }

  if (param.par.dodEdx && param.dodEdxEnabled) {
    dEdx.computedEdx(merger.MergedTracksdEdx()[iTrk], param);
    if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.rec.tpc, dEdxClusterRejectionFlagMask) != GPUCA_GET_CONSTEXPR(param.rec.tpc, dEdxClusterRejectionFlagMaskAlt)) {
      dEdxAlt.computedEdx(merger.MergedTracksdEdxAlt()[iTrk], param);
    }
  }
  Alpha = prop.GetAlpha();
  MoveToReference(prop, param, Alpha);
  NormalizeAlpha(Alpha);

  return true;
}

GPUdi() void GPUTPCGMTrackParam::MarkAdjacentSearch(const GPUParam& GPUrestrict() param, const int8_t iWay, gputpcgmmergertypes::InterpolationErrorHit& GPUrestrict() inter)
{
  if (param.rec.tpc.mergerInterpolateErrors && iWay == param.rec.tpc.nWays - 2) { // Hit not passed to InterpolateReject, search adjacent clusters in the last way
    inter.markAdjacentSearch();
  }
}

GPUdii() void GPUTPCGMTrackParam::FitAddRow(const int32_t iRow, const uint8_t sector, const int32_t iTrk, const GPUTPCGMMergedTrack& GPUrestrict() track, GPUTPCGMPropagator& GPUrestrict() prop, const bool inFlyDirection, GPUTPCGMMerger& GPUrestrict() merger, GPUTPCGMMergerRebuildTmp* GPUrestrict() tmpRows, uint8_t* GPUrestrict() dEdxSubThresholdRow, const bool dodEdx, const bool doAttach, const uint8_t doInterpolate, gputpcgmmergertypes::InterpolationErrorHit& GPUrestrict() inter, const float deltaZ, const float sumInvSqrtCharge, const int16_t nAvgCharge)
{
  if (CAMath::Abs(mP[2]) > constants::MAX_SIN_PHI || CAMath::Abs(mP[0]) > CAMath::Abs(mX) * CAMath::Tan(GPUTPCGeometry::kSectAngle() / 2.f)) {
    return;
  }
  const GPUParam& GPUrestrict() param = merger.Param();
  if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.par, dodEdx)) {
    if (dodEdx) {
      float yUncorrected, zUncorrected;
      merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoNominalYZ(sector, iRow, mP[0], mP[1], yUncorrected, zUncorrected);
      const uint32_t pad = CAMath::Float2UIntRn(GPUTPCGeometry::LinearY2Pad(sector, iRow, yUncorrected));
      if (!(pad >= GPUTPCGeometry::NPads(iRow) || (merger.GetConstantMem()->calibObjects.dEdxCalibContainer && merger.GetConstantMem()->calibObjects.dEdxCalibContainer->isDead(sector, iRow, pad)))) {
        *dEdxSubThresholdRow = iRow;
      }
    }
  }
  if (doInterpolate == 2) {
    if (inter.isValid() && CAMath::Abs(inter.posY - mP[0]) > param.rec.tpc.rebuildTrackMaxInterpolationDistY) {
      inter.markInvalid();
    }
    FindBestInterpolatedHit(merger, tmpRows, inter, sector, iRow, deltaZ, sumInvSqrtCharge, nAvgCharge, prop, iTrk, false, doAttach ? (1 + (track.Leg() == 0)) : 0);
  } else {
    if (doInterpolate == 1) {
      prop.InterpolateFill(&inter);
    }
    if (doAttach) {
      FindAdjacentClusters(merger, sector, iRow, iTrk, track.Leg() == 0, prop);
    }
  }
}

GPUdii() void GPUTPCGMTrackParam::HandleCrossCE(const GPUParam& GPUrestrict() param, const uint8_t sector, const uint8_t& GPUrestrict() lastSector)
{
  const bool crossCE = lastSector != 255 && ((lastSector < 18) ^ (sector < 18));
  if (crossCE) {
    if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.rec.tpc, addErrorsCECrossing)) {
      if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.rec.tpc, addErrorsCECrossing) >= 2) {
        AddCovDiagErrorsWithCorrelations(param.rec.tpc.errorsCECrossing);
      } else {
        AddCovDiagErrors(param.rec.tpc.errorsCECrossing);
      }
    } else if (mC[2] < 0.5f) {
      mC[2] = 0.5f;
    }
  }
}

GPUdii() int32_t GPUTPCGMTrackParam::FitHit(GPUTPCGMMerger& GPUrestrict() merger, GPUTPCGMMergerRebuildTmp* GPUrestrict() tmpRows, const int32_t iTrk, const GPUTPCGMMergedTrack& GPUrestrict() track, const float xx, const float yy, const float zz, const uint8_t clusterState, const float clAlpha, const int8_t iWay, const bool inFlyDirection, const float deltaZ, float& GPUrestrict() lastUpdateX, GPUTPCGMMergedTrackHit* GPUrestrict() clusters, GPUTPCGMPropagator& GPUrestrict() prop, gputpcgmmergertypes::InterpolationErrorHit& GPUrestrict() inter, GPUdEdx& GPUrestrict() dEdx, GPUdEdx& GPUrestrict() dEdxAlt, float& GPUrestrict() sumInvSqrtCharge, int16_t& GPUrestrict() nAvgCharge, const int32_t ihit, const int32_t ihitMergeFirst, const bool allowChangeClusters, const bool refit, const bool finalFit, int16_t& GPUrestrict() nMissed, int16_t& GPUrestrict() nMissedHard, const float uncorrectedY, const bool retryAttempt)
{
  const GPUParam& GPUrestrict() param = merger.Param();
  GPUCA_RTC_CONSTEXPR const int8_t nWays = GPUCA_GET_CONSTEXPR(param.rec.tpc, nWays);
  GPUCA_RTC_CONSTEXPR const int8_t wayRebuildStart = GPUCA_GET_CONSTEXPR(param.rec.tpc, mergerInitial3wayFit) ? 2 : 0;
  const int8_t wayDirection = (iWay & 1) ? -1 : 1;
  const bool finalOutInFit = iWay >= nWays - 2;
  const auto& cluster = clusters[ihit];

  int8_t retValUpd = 0, retValInt = 0;
  const float threshold = 3.f + (lastUpdateX >= 0 ? (CAMath::Abs(mX - lastUpdateX) / 2) : 0.f);
  if (mNDF > (int32_t)param.rec.tpc.mergerNonInterpolateRejectMinNDF && (CAMath::Abs(yy - mP[0]) > threshold || CAMath::Abs(zz - mP[1]) > threshold)) {
    retValUpd = GPUTPCGMPropagator::updateErrorClusterRejectedDistance;
    MarkAdjacentSearch(param, iWay, inter);
    if (param.rec.tpc.rebuildTrackInFit && (finalOutInFit || iWay < wayRebuildStart + 2)) {
      MarkClusters(clusters, ihitMergeFirst, ihit, wayDirection, GPUTPCGMMergedTrackHit::flagRejectDistance); // Will enable rejectChi2 in further rounds
    }
  } else {
    float err2Y, err2Z;
    const ClusterNative& GPUrestrict() cl = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[cluster.num];
    const float time = cl.getTime();
    const float invSqrtCharge = CAMath::InvSqrt(cl.qMax);
    const float invCharge = 1.f / cl.qMax;
    float invAvgCharge = (sumInvSqrtCharge += invSqrtCharge) / ++nAvgCharge;
    invAvgCharge *= invAvgCharge;

    prop.GetErr2(err2Y, err2Z, param, zz, cluster.row, clusterState, cluster.sector, time, invAvgCharge, invCharge);

    bool rejectChi2 = !retryAttempt && (clusterState & GPUTPCGMMergedTrackHit::flagReject);
    if (!retryAttempt) {
      if (finalFit && (param.rec.tpc.mergerInterpolateErrors || param.rec.tpc.rebuildTrackInFit)) {
        if (param.rec.tpc.mergerInterpolateRejectAlsoOnCurrentPosition && GetNDF() > (int32_t)param.rec.tpc.mergerNonInterpolateRejectMinNDF) {
          rejectChi2 = true;
        }
      } else if (param.rec.tpc.mergerInterpolateErrors && iWay == nWays - 2) {
        if (inter.isValid()) {
          retValInt = InterpolateReject(merger, prop, yy, zz, clusterState, &inter, err2Y, err2Z, deltaZ, cluster.sector, cluster.row, iTrk, (param.rec.tpc.disableMarkAdjacent & 1) ? 0 : (1 + (track.Leg() == 0)));
        } else {
          rejectChi2 = true;
        }
      } else if (param.rec.tpc.rebuildTrackInFit && iWay == wayRebuildStart + 1) {
        if (track.NClusters() <= param.rec.tpc.rebuildTrackFallbackMaxNCl && inter.isValid() && merger.RebuildRowInRange(iTrk, cluster.row, tmpRows)) { // Short track: keep the original cluster as candidate if the search found none, but it passes the interpolated chi2 cut
          auto& GPUrestrict() candidate = merger.ClusterCandidates(iTrk, cluster.row, tmpRows)[0];
          if (!candidate.hasCluster() && !InterpolateReject(merger, prop, yy, zz, clusterState, &inter, err2Y, err2Z, deltaZ, cluster.sector, cluster.row, iTrk, 0)) {
            const float wY = mC[0] / (mC[0] + (float)inter.errorY), wZ = mC[2] / (mC[2] + (float)inter.errorZ); // Weight of the stored position in the interpolation
            candidate.set(merger.CandidateId(cluster.num, cluster.sector, cluster.row), cluster.sector, (CAMath::half_t)(CAMath::Square(yy - mP[0] - wY * ((float)inter.posY - mP[0])) + CAMath::Square(zz - mP[1] - wZ * ((float)inter.posZ + deltaZ - mP[1]))));
          }
        }
      } else if GPUCA_RTC_CONSTEXPR (!GPUCA_GET_CONSTEXPR(param.rec.tpc, mergerInterpolateErrors) && !GPUCA_GET_CONSTEXPR(param.rec.tpc, rebuildTrackInFit)) {
        rejectChi2 = allowChangeClusters;
      }
    }

    if (param.rec.tpc.rejectEdgeClustersInTrackFit && uncorrectedY > -1e6f && param.rejectEdgeClusterByY(uncorrectedY, cluster.row, CAMath::Sqrt(mC[0]))) {
      retValUpd = GPUTPCGMPropagator::updateErrorClusterRejectedEdge;
    } else {
      retValUpd = prop.Update(yy, zz, cluster.row, param, clusterState, rejectChi2, refit, err2Y, err2Z);
    }
    GPUCA_DEBUG_STREAMER_CHECK(if (o2::utils::DebugStreamer::checkStream(o2::utils::StreamFlags::streamUpdateTrack, iTrk)) {
      merger.DebugStreamerUpdate(iTrk, ihit, xx, yy, zz, cluster, merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[cluster.num], *this, prop, inter, rejectChi2, refit, retValUpd, sumInvSqrtCharge / nAvgCharge * sumInvSqrtCharge / nAvgCharge, yy, zz, clusterState, retValInt, err2Y, err2Z);
    });
  }
  // clang-format off
  CADEBUG(if (!CheckCov()) GPUError("INVALID COV AFTER UPDATE!!!"));
  CADEBUG(printf("\t%21sFit     Alpha %8.3f    , X %8.3f - Y %8.3f, Z %8.3f   -   QPt %7.2f (%7.2f), SP %5.2f (%5.2f), DzDs %5.2f %16s    ---   Cov sY %8.3f sZ %8.3f sSP %8.3f sPt %8.3f   -   YPt %8.3f   -   FErr %d %d\n", "", prop.GetAlpha(), mX, mP[0], mP[1], mP[4], prop.GetQPt0(), mP[2], prop.GetSinPhi0(), mP[3], "", sqrtf(CAMath::Max(0.f, mC[0])), sqrtf(CAMath::Max(0.f, mC[2])), sqrtf(CAMath::Max(0.f, mC[5])), sqrtf(CAMath::Max(0.f, mC[14])), mC[10], retValUpd, retValInt));
  // clang-format on

  ConstrainSinPhi();            // TODO: Limit using ConstrainSinPhi everywhere!
  if (!retValUpd && !retValInt) // track is updated
  {
    lastUpdateX = mX;
    nMissed = nMissedHard = 0;
    UnmarkClusters(clusters, ihitMergeFirst, ihit, wayDirection, GPUTPCGMMergedTrackHit::flagHighIncl);
    return 0;                                                                            // ok
  } else if (retValInt || retValUpd >= GPUTPCGMPropagator::updateErrorClusterRejected) { // cluster far away form the track
    if (retValInt || allowChangeClusters) {
      MarkClusters(clusters, ihitMergeFirst, ihit, wayDirection, GPUTPCGMMergedTrackHit::flagRejectDistance);
    } else if (finalFit) {
      MarkClusters(clusters, ihitMergeFirst, ihit, wayDirection, retValUpd >= GPUTPCGMPropagator::updateErrorClusterRejected ? GPUTPCGMMergedTrackHit::flagRejectDistance : GPUTPCGMMergedTrackHit::flagRejectErr);
    }
    nMissed++;
    nMissedHard++;
    return -1; // cluster rejected
  } else {
    return 1; // bad chi2 for the whole track, stop the fit
  }
}

GPUd() int32_t GPUTPCGMTrackParam::InterpolateReject(const GPUTPCGMMerger& GPUrestrict() merger, const GPUTPCGMPropagator& GPUrestrict() prop, const float posY, const float posZ, const int16_t clusterState, const gputpcgmmergertypes::InterpolationErrorHit* GPUrestrict() inter, const float err2Y, const float err2Z, const float deltaZ, const uint8_t sector, const uint8_t row, const int32_t iTrk, const int8_t doAttach)
{
  const GPUParam& GPUrestrict() param = merger.Param();
  float chi2Y, chi2Z, ImP0, ImP1, ImC0, ImC2; // Interpolated position and errors
  if (mNDF <= 0) {
    ImP0 = (float)inter->posY;
    ImP1 = (float)inter->posZ + deltaZ;
    ImC0 = (float)inter->errorY;
    ImC2 = (float)inter->errorZ;
    chi2Y = CAMath::Square((float)inter->posY - posY) / ((float)inter->errorY + err2Y);
    chi2Z = CAMath::Square((float)inter->posZ + deltaZ - posZ) / ((float)inter->errorZ + err2Z);
  } else if (prop.GetFitInProjections()) {
    const float Iz0 = inter->posY - mP[0];
    const float Iz1 = inter->posZ + deltaZ - mP[1];
    const float Iw0 = 1.f / (mC[0] + (float)inter->errorY);
    const float Iw2 = 1.f / (mC[2] + (float)inter->errorZ);
    const float Ik00 = mC[0] * Iw0;
    const float Ik11 = mC[2] * Iw2;
    ImP0 = mP[0] + Ik00 * Iz0;
    ImP1 = mP[1] + Ik11 * Iz1;
    ImC0 = mC[0] - Ik00 * mC[0];
    ImC2 = mC[2] - Ik11 * mC[2];
    // printf("\t%21sInterpo ----- abde artaf%16s Y %8.3f, Z %8.3f (Errors %f <-- (%f, %f) %f <-- (%f, %f))\n", "", "", ImP0, ImP1, sqrtf(ImC0), sqrtf(mC[0]), sqrtf(inter->errorY), sqrtf(ImC2), sqrtf(mC[2]), sqrtf(inter->errorZ));
    const float Jz0 = posY - ImP0;
    const float Jz1 = posZ - ImP1;
    const float Jw0 = 1.f / (ImC0 + err2Y);
    const float Jw2 = 1.f / (ImC2 + err2Z);
    chi2Y = Jw0 * Jz0 * Jz0;
    chi2Z = Jw2 * Jz1 * Jz1;
  } else {
    const float Iz0 = inter->posY - mP[0];
    const float Iz1 = inter->posZ + deltaZ - mP[1];
    float Iw0 = mC[2] + (float)inter->errorZ;
    float Iw2 = mC[0] + (float)inter->errorY;
    float Idet = CAMath::Max(1e-10f, Iw0 * Iw2 - mC[1] * mC[1]);
    Idet = 1.f / Idet;
    Iw0 *= Idet;
    const float Iw1 = mC[1] * Idet;
    Iw2 *= Idet;
    const float Ik00 = mC[0] * Iw0 + mC[1] * Iw1;
    const float Ik01 = mC[0] * Iw1 + mC[1] * Iw2;
    const float Ik10 = mC[1] * Iw0 + mC[2] * Iw1;
    const float Ik11 = mC[1] * Iw1 + mC[2] * Iw2;
    ImP0 = mP[0] + Ik00 * Iz0 + Ik01 * Iz1;
    ImP1 = mP[1] + Ik10 * Iz0 + Ik11 * Iz1;
    ImC0 = mC[0] - Ik00 * mC[0] + Ik01 * mC[1];
    const float ImC1 = mC[1] - Ik10 * mC[0] + Ik11 * mC[1];
    ImC2 = mC[2] - Ik10 * mC[1] + Ik11 * mC[2];
    const float Jz0 = posY - ImP0;
    const float Jz1 = posZ - ImP1;
    float Jw0 = ImC2 + err2Z;
    float Jw2 = ImC0 + err2Y;
    float Jdet = CAMath::Max(1e-10f, Jw0 * Jw2 - ImC1 * ImC1);
    Jdet = 1.f / Jdet;
    Jw0 *= Jdet;
    const float Jw1 = ImC1 * Jdet;
    Jw2 *= Jdet;
    chi2Y = CAMath::Abs((Jw0 * Jz0 + Jw1 * Jz1) * Jz0);
    chi2Z = CAMath::Abs((Jw1 * Jz0 + Jw2 * Jz1) * Jz1);
  }
  if (doAttach) { // Search adjacent clusters here, at the interpolated position with its errors (1 = other leg, 2 = good leg)
    float uncorrectedY, uncorrectedZ, clErr2Y, clErr2Z;
    merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoNominalYZ(sector, row, ImP0, ImP1, uncorrectedY, uncorrectedZ);
    if (CAMath::Abs(uncorrectedY) <= merger.GetConstantMem()->tpcTrackers[sector].Row(row).getTPCMaxY()) {
      param.GetClusterErrors2(sector, row, ImP1, mP[2], mP[3], -1.f, 0.f, 0.f, clErr2Y, clErr2Z); // TODO: Use correct time/avgCharge
      FindAdjacentClustersUncorrectedPos(merger, sector, row, iTrk, doAttach == 2, uncorrectedY, uncorrectedZ, ImP1, clErr2Y + CAMath::Abs(ImC0), clErr2Z + CAMath::Abs(ImC2));
    }
  }
  if (GPUTPCGMPropagator::RejectCluster(chi2Y * param.rec.tpc.clusterRejectChi2TolleranceY, chi2Z * param.rec.tpc.clusterRejectChi2TolleranceZ, clusterState)) { // TODO: Relative Pt resolution decreases slightly, why?
    // printf("Reject Cluster chiy2 %f chiz2 %f (Pos Y: %f - %f %f ; Pos Z: %f - %f %f)\n", chi2Y, chi2Z, posY, mP[0], (float)inter->posY, posZ, mP[1], (float)inter->posZ + deltaZ);
    return GPUTPCGMPropagator::updateErrorClusterRejectedInInterpolation;
  }
  return 0;
}

template <bool followOnly>
GPUdi() uint8_t GPUTPCGMTrackParam::ExtrapolateRows(GPUTPCGMMerger& GPUrestrict() merger, GPUTPCGMMergerRebuildTmp* GPUrestrict() tmpRows, GPUTPCGMPropagator& GPUrestrict() prop, ExtrapolationState& GPUrestrict() s, int8_t& GPUrestrict() sector, const uint8_t startRow, const int8_t up, const bool inFlyDirection, const bool refit, float& GPUrestrict() sumInvSqrtCharge, int16_t& GPUrestrict() nAvgCharge, const float deltaZ, const int32_t iTrk, const int8_t doAttach, const float maxCov, const float qPtStart)
{
  const GPUParam& GPUrestrict() param = merger.Param();
  GPUCA_RTC_CONSTEXPR const float maxSinForUpdate = GPUCA_GET_CONSTEXPR(param.rec.tpc, maxSinPhiForFitUpdate);
  uint8_t &lastGoodRow = s.lastGoodRow, &lastExtrapolateRow = s.lastExtrapolateRow, &lastFoundRow = s.lastFoundRow, &consecGoodRows = s.consecGoodRows, &segmentRows = s.segmentRows;
  float &segmentStartChi2 = s.segmentStartChi2, &lastFoundX = s.lastFoundX, &lastFoundAlpha = s.lastFoundAlpha;
  bool& revert = s.revert;
  uint8_t rowGapActive = 0, rowGapTotal = 0, missingRowsTotal = 0, consecGoodRowsMissing = 0;
  uint8_t iExtrapolatedRow = startRow + up; // Wraps to 255 >= NROWS below row 0
  for (; iExtrapolatedRow < GPUTPCGeometry::NROWS && (followOnly || merger.RebuildRowInRange(iTrk, iExtrapolatedRow, tmpRows)); iExtrapolatedRow += up) {
    bool fail = false;
    for (int8_t iAttempt = 0; iAttempt < 2; iAttempt++) {
      float tmpX, tmpY, tmpZ;
      if (prop.GetPropagatedYZ(GPUTPCGeometry::Row2X(iExtrapolatedRow), tmpY, tmpZ)) {
        fail = revert = true;
        break;
      }
      merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoX(sector, iExtrapolatedRow, tmpY, tmpZ, tmpX);
      if (prop.PropagateToXAlpha(tmpX, param.Alpha(sector), inFlyDirection)) {
        fail = revert = true;
        break;
      }
      if (CAMath::Abs(mP[2]) > maxSinForUpdate || CAMath::Abs(prop.GetSinPhi0()) >= maxSinForUpdate || mC[0] >= maxCov || mC[2] >= maxCov) { // No further clusters can be attached to the fit
        fail = true;
        break;
      }
      if (CAMath::Abs(mP[0]) > CAMath::Abs(mX) * CAMath::Tan(GPUTPCGeometry::kSectAngle() / 2.f) + 0.1f) {
        if (iAttempt) {
          fail = true;
          break;
        }
        const int8_t sectorSide = sector >= (int8_t)(GPUTPCGeometry::NSECTORS / 2) ? (GPUTPCGeometry::NSECTORS / 2) : 0;
        if (mP[0] > 0) {
          if (++sector >= sectorSide + 18) {
            sector -= 18;
          }
        } else {
          if (--sector < sectorSide) {
            sector += 18;
          }
        }
        if (prop.RotateToAlpha(param.Alpha(sector))) { // GetPropagatedYZ / InverseTransformYZtoX of the next attempt need Y in the frame of the new sector
          fail = revert = true;
          break;
        }
      }
    }
    if (fail) {
      break;
    }
    CADEBUG(printf("\tExtrapol. Sec %2d Row %3d Propaga Alpha %8.3f    , X %8.3f - Y %8.3f, Z %8.3f   -   QPt %7.2f (%7.2f), SP %5.2f (%5.2f)   ---   Cov sY %8.3f sZ %8.3f sSP %8.3f sPt %8.3f   -   YPt %8.3f\n", sector, iExtrapolatedRow, prop.GetAlpha(), mX, mP[0], mP[1], mP[4], prop.GetQPt0(), mP[2], prop.GetSinPhi0(), sqrtf(CAMath::Max(0.f, mC[0])), sqrtf(CAMath::Max(0.f, mC[2])), sqrtf(CAMath::Max(0.f, mC[5])), sqrtf(CAMath::Max(0.f, mC[14])), mC[10]));
    gputpcgmmergertypes::InterpolationErrorHit inter;
    inter.markInvalid();
    float uncorrectedY;
    const auto candidate = [&]() {
      if constexpr (followOnly) {
        GPUTPCGMMerger::trackRebuildHelperCandidate followCandidate{}; // Value 0: empty
        uncorrectedY = FindBestInterpolatedHit<true>(merger, tmpRows, inter, sector, iExtrapolatedRow, deltaZ, 0.f, 0, prop, iTrk, false, doAttach, true, &followCandidate);
        return followCandidate;
      } else {
        uncorrectedY = FindBestInterpolatedHit(merger, tmpRows, inter, sector, iExtrapolatedRow, deltaZ, sumInvSqrtCharge, nAvgCharge, prop, iTrk, false, doAttach, true);
        return *merger.ClusterCandidates(iTrk, iExtrapolatedRow, tmpRows);
      }
    }();
    bool found = candidate.hasCluster();
    if (found) {
      lastExtrapolateRow = iExtrapolatedRow;
#if defined(DEBUG_REBUILD_MC) && !defined(GPUCA_GPUCODE)
      if (merger.MergedTrackMC() && merger.GetConstantMem()->ioPtrs.clustersNative->clustersMCTruth) {
        const int32_t labelCorrect = GPUTPCTrkLblSearch(merger.GetConstantMem()->ioPtrs.clustersNative->clustersMCTruth->getLabels(merger.CandidateClusterId(candidate, iExtrapolatedRow)), merger.MergedTrackMC()[iTrk]);
        CADEBUG(printf("\t%21sLabel correct: %d\n", "", labelCorrect));
      }
#endif
      float err2Y, err2Z, xx, yy, zz;
      const ClusterNative& GPUrestrict() cl = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[merger.CandidateClusterId(candidate, iExtrapolatedRow)];
      merger.GetConstantMem()->calibObjects.fastTransform->Transform(sector, iExtrapolatedRow, cl.getPad(), cl.getTime(), xx, yy, zz, mTOffset);
      if (prop.PropagateToXAlpha(xx, prop.GetAlpha(), inFlyDirection)) {
        if constexpr (!followOnly) {
          merger.TrackRebuildHelperRow(iTrk, iExtrapolatedRow, tmpRows).setBest(GPUTPCGMMerger::trackRebuildHelperRow::bestRowRemoved);
        }
        revert = true;
        break;
      }
      const float time = cl.getTime();
      const float invSqrtCharge = CAMath::InvSqrt(cl.qMax);
      const float invCharge = 1.f / cl.qMax;
      float invAvgCharge = 0.f;
      if constexpr (!followOnly) {
        invAvgCharge = (sumInvSqrtCharge += invSqrtCharge) / ++nAvgCharge;
        invAvgCharge *= invAvgCharge;
      }
      const uint8_t clusterState = cl.getFlags();
      prop.GetErr2(err2Y, err2Z, param, zz, iExtrapolatedRow, clusterState, sector, time, invAvgCharge, invCharge);
      CADEBUG(printf("\t%21sResiduals %8.3f %8.3f   ---   Errors %8.3f %8.3f\n", "", yy - mP[0], zz - mP[1], CAMath::Sqrt(err2Y), CAMath::Sqrt(err2Z)));
      if (consecGoodRows == 0) { // New segment
        segmentStartChi2 = mChi2;
        segmentRows = 0;
      }
      const int8_t retValUpd = prop.Update(yy, zz, iExtrapolatedRow, param, clusterState, true, refit, err2Y, err2Z);
      CADEBUG(printf("\tExtrapol. Sec %2d Row %3d Fit     Alpha %8.3f    , X %8.3f - Y %8.3f, Z %8.3f   -   QPt %7.2f (%7.2f), SP %5.2f (%5.2f), DzDs %5.2f %16s    ---   Cov sY %8.3f sZ %8.3f sSP %8.3f sPt %8.3f   -   YPt %8.3f   -   FErr %d\n", sector, iExtrapolatedRow, prop.GetAlpha(), mX, mP[0], mP[1], mP[4], prop.GetQPt0(), mP[2], prop.GetSinPhi0(), mP[3], "", sqrtf(CAMath::Max(0.f, mC[0])), sqrtf(CAMath::Max(0.f, mC[2])), sqrtf(CAMath::Max(0.f, mC[5])), sqrtf(CAMath::Max(0.f, mC[14])), mC[10], retValUpd));
      if (retValUpd == 0 && param.rec.tpc.rebuildTrackMaxQPtDrift > 0 && CAMath::Abs(mP[4] - qPtStart) > param.rec.tpc.rebuildTrackMaxQPtDrift * CAMath::Max(1.f, CAMath::Abs(qPtStart))) { // Track changed too much, probably following something else
        if constexpr (!followOnly) {
          merger.TrackRebuildHelperRow(iTrk, iExtrapolatedRow, tmpRows).setBest(GPUTPCGMMerger::trackRebuildHelperRow::bestRowRemoved);
        }
        revert = true; // The rejected cluster is already in the fit
        break;
      }
      if (retValUpd != 0) {
        if constexpr (!followOnly) {
          merger.TrackRebuildHelperRow(iTrk, iExtrapolatedRow, tmpRows).setBest(GPUTPCGMMerger::trackRebuildHelperRow::bestRowRemoved);
        }
        if (retValUpd < GPUTPCGMPropagator::updateErrorClusterRejected) {
          revert = true;
          break;
        }
        found = false; // Cluster rejected by chi2, handle as missing row
      } else {
        segmentRows++;
      }
    }
    if (found) {
      lastFoundRow = iExtrapolatedRow;
      lastFoundX = mX;
      lastFoundAlpha = prop.GetAlpha();
      if (++consecGoodRows >= param.rec.tpc.rebuildTrackExtrMinConsecGoodRows) {
        if (param.rec.tpc.rebuildTrackExtrMaxAvgChi2 <= 0 || mChi2 - segmentStartChi2 <= param.rec.tpc.rebuildTrackExtrMaxAvgChi2 * segmentRows) {
          lastGoodRow = iExtrapolatedRow; // TODO: Could optionally store the track state here, and revert to the good state in case we reject further clusters
        }
        consecGoodRowsMissing = 0;
      }
      rowGapActive = rowGapTotal = 0;
    } else {
      if (++missingRowsTotal > param.rec.tpc.rebuildTrackExtrMaxMissingRows) {
        break;
      }
      if (++rowGapTotal > param.rec.tpc.trackFollowingMaxRowGap) {
        consecGoodRows = consecGoodRowsMissing = 0;
      }
      const uint32_t pad = CAMath::Float2UIntRn(GPUTPCGeometry::LinearY2Pad(sector, iExtrapolatedRow, uncorrectedY));
      if (pad < GPUTPCGeometry::NPads(iExtrapolatedRow) && (!merger.GetConstantMem()->calibObjects.dEdxCalibContainer || !merger.GetConstantMem()->calibObjects.dEdxCalibContainer->isDead(sector, iExtrapolatedRow, pad))) {
        if (rowGapActive++ >= param.rec.tpc.trackFollowingMaxRowGap) {
          break;
        }
        if (consecGoodRowsMissing++ >= param.rec.tpc.rebuildTrackExtrConsecGoodRowsMaxGap) {
          consecGoodRows = consecGoodRowsMissing = 0;
        }
      }
    }
  }
  if (iExtrapolatedRow >= GPUTPCGeometry::NROWS && consecGoodRows >= param.rec.tpc.rebuildTrackExtrMinConsecGoodRowsEdge && (param.rec.tpc.rebuildTrackExtrMaxAvgChi2 <= 0 || mChi2 - segmentStartChi2 <= param.rec.tpc.rebuildTrackExtrMaxAvgChi2 * segmentRows)) { // Reached the inner / outer end of the TPC, a shorter last segment is sufficient
    lastGoodRow = lastFoundRow;
  }
  if constexpr (!followOnly) {
    if (lastGoodRow != lastExtrapolateRow) {
      for (int32_t iRow = lastGoodRow + up; iRow != lastExtrapolateRow + up; iRow += up) {
        merger.TrackRebuildHelperRow(iTrk, iRow, tmpRows).setBest(GPUTPCGMMerger::trackRebuildHelperRow::bestRowRemoved);
      }
    }
  }
  return iExtrapolatedRow;
}

template <bool follow, class... C>
GPUdii() float GPUTPCGMTrackParam::FindBestInterpolatedHit(GPUTPCGMMerger& GPUrestrict() merger, GPUTPCGMMergerRebuildTmp* GPUrestrict() tmpRows, const gputpcgmmergertypes::InterpolationErrorHit& GPUrestrict() inter, const uint8_t sector, const uint8_t row, const float deltaZ, const float sumInvSqrtCharge, const int16_t nAvgCharge, const GPUTPCGMPropagator& GPUrestrict() prop, const int32_t iTrk, const bool interOnly, const int8_t doAttach, const bool extrapolation, C*... followCandidate)
{
  const GPUParam& GPUrestrict() param = merger.Param();
  const GPUTPCTracker& GPUrestrict() tracker = *(merger.GetConstantMem()->tpcTrackers + sector);
  const GPUTPCRow& GPUrestrict() rowData = tracker.Row(row);
  GPUglobalref() const cahit2* GPUrestrict() hits = tracker.HitData(rowData);
  GPUglobalref() const calink* GPUrestrict() firsthit = tracker.FirstHitInBin(rowData);
  float uncorrectedY = -1e6f, uncorrectedZ;
  const float maxNonIntCov = follow ? param.rec.tpc.followExtrapolationMaxCov : param.rec.tpc.rebuildTrackMaxNonIntCov;
  bool useInter = inter.isValid();
  if (useInter && interOnly) { // One-sided from the other direction, same limit as for the current track position
    useInter = (float)inter.errorY < maxNonIntCov && (float)inter.errorZ < maxNonIntCov;
  }
  const bool useCurrent = !interOnly && maxNonIntCov > 0 && mC[0] < maxNonIntCov && mC[2] < maxNonIntCov && mNDF > (int32_t)param.rec.tpc.rebuildTrackNonIntMinNDF;
  if ((useInter || useCurrent) && (follow || merger.RebuildRowInRange(iTrk, row, tmpRows))) { // No candidates for rows outside of the row range of the track
    GPUTPCGMMerger::trackRebuildHelperCandidate* GPUrestrict() candidates;
    if constexpr (follow) {
      candidates = [](auto* c, auto*...) { return c; }(followCandidate...);
    } else {
      candidates = merger.ClusterCandidates(iTrk, row, tmpRows);
    }
    const int8_t nMaxCandidates = follow ? 1 : param.rec.tpc.rebuildTrackInFitClusterCandidates;
    const float zOffset = param.par.continuousTracking ? merger.GetConstantMem()->calibObjects.fastTransform->convVertexTimeToZOffset(sector, mTOffset, param.continuousMaxTimeBin) : 0;
    const float y0 = rowData.Grid().YMin();
    const float stepY = rowData.HstepY();
    const float z0 = rowData.Grid().ZMin() - zOffset; // We can use our own ZOffset, since this is only used temporarily anyway
    const float stepZ = rowData.HstepZ();
    int32_t bin, ny, nz;

    float ImP0, ImP1, ImC0, ImC2;
    if (interOnly) {
      ImP0 = (float)inter.posY;
      ImP1 = (float)inter.posZ + deltaZ;
      ImC0 = (float)inter.errorY;
      ImC2 = (float)inter.errorZ;
    } else if (useInter) {
      const float Iz0 = (float)inter.posY - mP[0];
      const float Iz1 = (float)inter.posZ + deltaZ - mP[1];
      const float Iw0 = 1.f / (mC[0] + (float)inter.errorY);
      const float Iw2 = 1.f / (mC[2] + (float)inter.errorZ);
      const float Ik00 = mC[0] * Iw0;
      const float Ik11 = mC[2] * Iw2;
      ImP0 = mP[0] + Ik00 * Iz0;
      ImP1 = mP[1] + Ik11 * Iz1;
      ImC0 = mC[0] - Ik00 * mC[0];
      ImC2 = mC[2] - Ik11 * mC[2];
    } else {
      ImP0 = mP[0];
      ImP1 = mP[1];
      ImC0 = mC[0];
      ImC2 = mC[2];
    }

    merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoNominalYZ(sector, row, ImP0, ImP1, uncorrectedY, uncorrectedZ);

    float xMoved = mX, yMoved = mP[0], zMoved = mP[1], sinPhiMoved = prop.GetSinPhi0();
    if (interOnly) { // Track is not at this row: estimate track position and angle there (for the cluster errors) from the interpolated position and the helix of the current linearization
      float sA, cA;
      CAMath::SinCos(param.Alpha(sector) - prop.GetAlpha(), sA, cA);
      xMoved = GPUTPCGeometry::Row2X(row);
      yMoved = ImP0;
      zMoved = ImP1;
      const float sinPhi = prop.GetSinPhi0() - prop.GetQPt0() * prop.GetBz(mX, mP[0], mP[1]) * (xMoved * cA - yMoved * sA - mX); // at the X of the row in the current track frame
      if (CAMath::Abs(sinPhi) < constants::MAX_SIN_PHI) {
        sinPhiMoved = sinPhi * cA - CAMath::Copysign(CAMath::Sqrt(1.f - sinPhi * sinPhi), prop.GetCosPhi0()) * sA;
      }
      sinPhiMoved = CAMath::Clamp(sinPhiMoved, -constants::MAX_SIN_PHI, constants::MAX_SIN_PHI);
    }

    int8_t nCandidates = 0;
    while (nCandidates < nMaxCandidates && candidates[nCandidates].hasCluster()) {
      nCandidates++;
    }
    if (CAMath::Abs(uncorrectedY) <= rowData.getTPCMaxY()) {
      float err2Y, err2Z;
      param.GetClusterErrors2(sector, row, zMoved, sinPhiMoved, mP[3], -1.f, 0.f, 0.f, err2Y, err2Z); // TODO: Use correct time/avgCharge
      if (doAttach) {
        FindAdjacentClustersUncorrectedPos(merger, sector, row, iTrk, doAttach == 2, uncorrectedY, uncorrectedZ, ImP1, err2Y + CAMath::Abs(ImC0), err2Z + CAMath::Abs(ImC2));
      }

      const float kFactor = tracker.GetChiSeedFactor();
      const float sy2 = 4 * CAMath::Min(param.rec.tpc.hitSearchArea2, kFactor * (err2Y + CAMath::Abs(ImC0))); // TODO: is 4 a good factor??
      const float sz2 = 4 * CAMath::Min(param.rec.tpc.hitSearchArea2, kFactor * (err2Z + CAMath::Abs(ImC2)));
      const float tubeY = CAMath::Sqrt(sy2);
      const float tubeZ = CAMath::Sqrt(sz2);
      rowData.Grid().GetBinArea(uncorrectedY, uncorrectedZ + zOffset, tubeY, tubeZ, bin, ny, nz);

      const float errFactor = extrapolation ? param.rec.tpc.rebuildTrackErrFactorExtrapolation : ((interOnly || !useInter) ? param.rec.tpc.rebuildTrackErrFactorOneSided : 1.f); // Downweight candidates not found by two-sided interpolation
      const int32_t nBinsY = rowData.Grid().Ny();
      const int32_t idOffset = tracker.Data().ClusterIdOffset();
      const int32_t* GPUrestrict() ids = &(tracker.Data().ClusterDataIndex()[rowData.HitNumberOffset()]);
      for (int32_t k = 0; k <= nz; k++) {
        const int32_t mybin = bin + k * nBinsY;
        const uint32_t hitFst = firsthit[mybin];
        const uint32_t hitLst = firsthit[mybin + ny + 1];
        for (uint32_t ih = hitFst; ih < hitLst; ih++) {
          const cahit2 hh = hits[ih];
          const float y = y0 + hh.x * stepY;
          const float z = z0 + hh.y * stepZ;
          const float dy = y - uncorrectedY;
          const float dz = z - uncorrectedZ;

          if (dy * dy < sy2 && dz * dz < sz2) {
            float err2YA, err2ZA;
            const ClusterNative& GPUrestrict() cl = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[idOffset + ids[ih]];
            const auto clflags = cl.getFlags() & GPUTPCGMMergedTrackHit::clustererAndSharedFlags;
            const float time = cl.getTime();
            const float invSqrtCharge = CAMath::InvSqrt(cl.qMax);
            const float invCharge = 1.f / cl.qMax;
            float invAvgCharge = 0.f;
            if constexpr (!follow) {
              invAvgCharge = (sumInvSqrtCharge + invSqrtCharge) / (nAvgCharge + 1);
              invAvgCharge *= invAvgCharge;
            }

            if (interOnly) {
              GPUTPCGMPropagator::GetErr2(err2YA, err2ZA, param, sinPhiMoved, mP[3], zMoved, xMoved, yMoved, row, clflags, sector, time, invAvgCharge, invCharge, false);
            } else {
              prop.GetErr2(err2YA, err2ZA, param, mP[1], row, clflags, sector, time, invAvgCharge, invCharge);
            }
            const float Jw0 = 1.f / (ImC0 + err2YA);
            const float Jw2 = 1.f / (ImC2 + err2ZA);
            const float chi2Y = Jw0 * dy * dy;
            const float chi2Z = Jw2 * dz * dz;
            const float chi2Factor = follow && GPUTPCGMMerger::FollowExtrapolationAfterRebuild(param) ? param.rec.tpc.followExtrapolationChi2Factor : 1.f;
            const bool ok = !prop.RejectCluster(chi2Y * param.rec.tpc.clusterRejectChi2TolleranceY * chi2Factor, chi2Z * param.rec.tpc.clusterRejectChi2TolleranceZ * chi2Factor, clflags);
            const float err = (param.rec.tpc.rebuildTrackCandidateErrChi2 ? (chi2Y + chi2Z) : (dy * dy + dz * dz)) * errFactor;
            if (ok) {
              int8_t insert = nCandidates;
              for (int8_t c = 0; c < nCandidates; c++) {
                if (err < (float)candidates[c].error) {
                  insert = c;
                  break;
                }
              }
              if (insert < nMaxCandidates) {
                if constexpr (!follow) { // Only one candidate in follow mode, nothing to shift
                  for (int8_t c = CAMath::Min<int8_t>(nCandidates, nMaxCandidates - 1); c > insert; c--) {
                    candidates[c] = candidates[c - 1];
                  }
                }
                candidates[insert].set(merger.CandidateId(idOffset + ids[ih], sector, row), sector, (CAMath::half_t)err);
                nCandidates += (nCandidates < nMaxCandidates);
              }
            }
          }
        }
      }
      CADEBUG(const auto* dbgCand = candidates; for (int dbgi = 0; dbgi < nCandidates; dbgi++) { if (dbgCand[dbgi].hasCluster()) printf("\t\t\tiTrk %d Row %d Candidate %d hit %d err %f\n", iTrk, (int)row, dbgi, merger.CandidateClusterId(dbgCand[dbgi], row), (float)dbgCand[dbgi].error); else break; });
    }
    if (nCandidates == 0 && !interOnly) {
      candidates[0].setNoCandidate();
    }
  } else if (doAttach && (!interOnly || inter.isValid())) {
    const float y = interOnly ? (float)inter.posY : mP[0], z = interOnly ? (float)inter.posZ + deltaZ : mP[1];
    merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoNominalYZ(sector, row, y, z, uncorrectedY, uncorrectedZ);
    if (CAMath::Abs(uncorrectedY) <= rowData.getTPCMaxY()) {
      float err2Y, err2Z;
      param.GetClusterErrors2(sector, row, z, mP[2], mP[3], -1.f, 0.f, 0.f, err2Y, err2Z); // TODO: Use correct time/avgCharge
      FindAdjacentClustersUncorrectedPos(merger, sector, row, iTrk, doAttach == 2, uncorrectedY, uncorrectedZ, z, err2Y + (interOnly ? (float)inter.errorY : CAMath::Abs(mC[0])), err2Z + (interOnly ? (float)inter.errorZ : CAMath::Abs(mC[2])));
    }
  }
  return uncorrectedY;
}

GPUdni() void GPUTPCGMTrackParam::InterpolateMissingRows(GPUTPCGMMerger& GPUrestrict() merger, GPUTPCGMMergerRebuildTmp* GPUrestrict() tmpRows, const gputpcgmmergertypes::InterpolationErrors& GPUrestrict() interpolation, const GPUTPCGMMergedTrackHit* GPUrestrict() clusters, int32_t ihit, int32_t interpolationIndex, int32_t lastRow, const float deltaZ, const float sumInvSqrtCharge, const int16_t nAvgCharge, const GPUTPCGMPropagator& GPUrestrict() prop, const int32_t iTrk, const int8_t doAttach)
{
  for (; ihit >= 0; ihit--, interpolationIndex--) {
    while (ihit > 0 && clusters[ihit].row == clusters[ihit - 1].row && clusters[ihit].sector == clusters[ihit - 1].sector) {
      ihit--;
    }
    const auto& GPUrestrict() cluster = clusters[ihit];
    if (CAMath::Abs(cluster.row - lastRow) > 1) {
      interpolationIndex -= CAMath::Abs(cluster.row - lastRow) - 1;
    }
    lastRow = cluster.row;
    if (interpolationIndex < 0) { // TODO: Is this check needed?
      return;
    }
    const auto inter = interpolation.hit[interpolationIndex];
    FindBestInterpolatedHit(merger, tmpRows, inter, cluster.sector, cluster.row, deltaZ, sumInvSqrtCharge, nAvgCharge, prop, iTrk, true, doAttach);
  }
}

GPUd() void GPUTPCGMTrackParam::DodEdx(GPUdEdx& GPUrestrict() dEdx, GPUdEdx& GPUrestrict() dEdxAlt, GPUTPCGMMerger& GPUrestrict() merger, const bool finalFit, const int ihit, const int ihitMergeFirst, const int wayDirection, const GPUTPCGMMergedTrackHit* GPUrestrict() clusters, const uint8_t clusterState, const float zz, const uint8_t dEdxSubThresholdRow GPUCA_DEBUG_STREAMER_CHECK(, const int32_t iTrk))
{
  const GPUParam& GPUrestrict() param = merger.Param();
  if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.par, dodEdx)) {
    const GPUCalibObjectsConst& GPUrestrict() calib = merger.GetConstantMem()->calibObjects;
    const ClusterNative* GPUrestrict() clustersArray = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear;
    if (param.dodEdxEnabled && finalFit) { // TODO: Costimize flag to remove, and option to remove double-clusters
      const bool acc = (clusterState & param.rec.tpc.dEdxClusterRejectionFlagMask) == 0, accAlt = (clusterState & param.rec.tpc.dEdxClusterRejectionFlagMaskAlt) == 0;
      if (acc || accAlt) {
        float qtot = 0, qmax = 0, pad = 0, relTime = 0;
        const int32_t clusterCount = CAMath::Abs(ihit - ihitMergeFirst) + 1;
        for (int32_t iTmp = ihitMergeFirst; iTmp != ihit + wayDirection; iTmp += wayDirection) {
          const ClusterNative& GPUrestrict() cl = clustersArray[clusters[iTmp].num];
          qtot += cl.getQtot();
          qmax = CAMath::Max<float>(qmax, cl.qMax);
          pad += cl.getPad();
          relTime += cl.getTime();
        }
        qtot /= clusterCount; // TODO: Weighted Average
        pad /= clusterCount;
        relTime /= clusterCount;
        relTime = relTime - CAMath::Round(relTime);
        const auto& GPUrestrict() cluster = clusters[ihit];
        if (acc) {
          if (dEdxSubThresholdRow != 255) { // Must be called before fillCluster, which flushes pending sub-threshold rows with the min charge of their ROC when the ROC changes
            dEdx.fillSubThreshold(dEdxSubThresholdRow);
          }
          dEdx.fillCluster(qtot, qmax, cluster.row, cluster.sector, mP[2], mP[3], calib, zz, pad, relTime GPUCA_DEBUG_STREAMER_CHECK(, iTrk, clusterState));
        }
        if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.rec.tpc, dEdxClusterRejectionFlagMask) != GPUCA_GET_CONSTEXPR(param.rec.tpc, dEdxClusterRejectionFlagMaskAlt)) {
          if (accAlt) {
            if (dEdxSubThresholdRow != 255) {
              dEdxAlt.fillSubThreshold(dEdxSubThresholdRow);
            }
            dEdxAlt.fillCluster(qtot, qmax, cluster.row, cluster.sector, mP[2], mP[3], calib, zz, pad, relTime GPUCA_DEBUG_STREAMER_CHECK(, iTrk, clusterState));
          }
        }
      }
    }
  }
}

GPUdni() void GPUTPCGMTrackParam::MoveToReference(GPUTPCGMPropagator& GPUrestrict() prop, const GPUParam& GPUrestrict() param, float& GPUrestrict() Alpha)
{
  if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.rec.tpc, trackReferenceX) <= 500) {
    const GPUTPCGMTrackParam save = *this;
    const float saveAlpha = Alpha;
    for (int8_t attempt = 0; attempt < 3; attempt++) {
      const float dAngle = CAMath::Round(CAMath::ATan2(mP[0], mX) / CAMath::Deg2Rad() / 20.f) * GPUTPCGeometry::kSectAngle();
      Alpha += dAngle;
      if (prop.PropagateToXAlpha(param.rec.tpc.trackReferenceX, Alpha, 0)) {
        break;
      }
      ConstrainSinPhi();
      if (CAMath::Abs(mP[0]) <= mX * CAMath::Tan(GPUTPCGeometry::kSectAngle() / 2.f)) {
        return;
      }
    }
    *this = save;
    Alpha = saveAlpha;
  }
  if (CAMath::Abs(mP[0]) > mX * CAMath::Tan(GPUTPCGeometry::kSectAngle() / 2.f)) {
    const float dAngle = CAMath::Round(CAMath::ATan2(mP[0], mX) / CAMath::Deg2Rad() / 20.f) * GPUTPCGeometry::kSectAngle();
    Rotate(dAngle);
    ConstrainSinPhi();
    Alpha += dAngle;
  }
}

GPUd() void GPUTPCGMTrackParam::MirrorTo(GPUTPCGMPropagator& GPUrestrict() prop, const float toY, const float toZ, const bool inFlyDirection, const GPUParam& GPUrestrict() param, const uint8_t row, const uint8_t clusterState, const bool mirrorParameters, const int8_t sector)
{
  if (mirrorParameters) {
    prop.Mirror(inFlyDirection);
  }
  float err2Y, err2Z;
  prop.GetErr2(err2Y, err2Z, param, toZ, row, clusterState, sector, -1.f, 0.f, 0.f); // Use correct time / avgCharge
  prop.Model().Y() = mP[0] = toY;
  prop.Model().Z() = mP[1] = toZ;
  if (mC[0] < err2Y) {
    mC[0] = err2Y;
  }
  if (mC[2] < err2Z) {
    mC[2] = err2Z;
  }
  if (CAMath::Abs(mC[5]) < 0.1f) {
    mC[5] = mC[5] > 0 ? 0.1f : -0.1f;
  }
  if (mC[9] < 1.f) {
    mC[9] = 1.f;
  }
  mC[1] = mC[4] = mC[6] = mC[8] = mC[11] = mC[13] = 0;
  prop.SetTrack(this, prop.GetAlpha());
  mNDF = -3;
  mChi2 = 0;
}

GPUd() int32_t GPUTPCGMTrackParam::MergeDoubleRowClusters(int32_t& GPUrestrict() ihit, const int32_t wayDirection, GPUTPCGMMergedTrackHit* GPUrestrict() clusters, const GPUTPCGMMerger& GPUrestrict() merger, GPUTPCGMPropagator& GPUrestrict() prop, float& GPUrestrict() xx, float& GPUrestrict() yy, float& GPUrestrict() zz, const int32_t maxN, const float clAlpha, uint8_t& GPUrestrict() clusterState, const bool markReject)
{
  const int32_t ihitFirst = ihit;
  {
    const ClusterNative& GPUrestrict() cl = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[clusters[ihit].num];
    merger.GetConstantMem()->calibObjects.fastTransform->Transform(clusters[ihit].sector, clusters[ihit].row, cl.getPad(), cl.getTime(), xx, yy, zz, mTOffset);
  }
  if (ihit + wayDirection >= 0 && ihit + wayDirection < maxN && clusters[ihit].row == clusters[ihit + wayDirection].row && clusters[ihit].sector == clusters[ihit + wayDirection].sector) {
    float maxDistY2, maxDistZ2;
    bool noReject = false; // Cannot reject if simple estimation of y/z fails (extremely unlike case)
    if (CAMath::Abs(clAlpha - prop.GetAlpha()) > 1.e-4f) {
      noReject = prop.RotateToAlpha(clAlpha);
    }
    float projY = 0, projZ = 0;
    if (!noReject) {
      noReject |= prop.GetPropagatedYZ(xx, projY, projZ);
    }
    prop.GetErr2(maxDistY2, maxDistZ2, merger.Param(), zz, clusters[ihit].row, 0, clusters[ihit].sector, -1.f, 0.f, 0.f); // TODO: Use correct time, avgCharge
    const float kFactor = merger.GetConstantMem()->tpcTrackers[0].GetChiSeedFactor() * 4.f;
    maxDistY2 = (maxDistY2 + mC[0]) * kFactor;
    maxDistZ2 = (maxDistZ2 + mC[2]) * kFactor;
    const auto chkFunction = [clusters, markReject, maxDistY2, maxDistZ2, projY, projZ, noReject CADEBUG3(, this)](const int32_t ih, const float y, const float z) {
      const float dy = y - projY;
      const float dz = z - projZ;
      if (!noReject && (dy * dy > maxDistY2 || dz * dz > maxDistZ2)) {
        CADEBUG(printf("\t\t\tRejecting double-row cluster: dy %f, dz %f, chiY %f, chiZ %f (Y: trk %f prj %f cl %f - Z: trk %f prj %f cl %f)\n", dy, dz, sqrtf(maxDistY2), sqrtf(maxDistZ2), mP[0], projY, y, mP[1], projZ, z));
        if (markReject) {
          clusters[ih].state |= GPUTPCGMMergedTrackHit::flagRejectDistance;
        }
        return false;
      } else {
        CADEBUG(printf("\t\t\tMerging hit row %d Y %f Z %f (dy %f, dz %f, chiY %f, chiZ %f)\n", clusters[ih].row, y, z, dy, dz, sqrtf(maxDistY2), sqrtf(maxDistZ2)));
        return true;
      }
    };
    const float tmpX = xx;
    float count;
    if (chkFunction(ihit, yy, zz)) {
      const ClusterNative& GPUrestrict() cl = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[clusters[ihit].num];
      const float clamp = cl.getQtot();
      xx *= clamp;
      yy *= clamp;
      zz *= clamp;
      clusterState = clusters[ihit].state;
      count = clamp;
    } else {
      xx = yy = zz = count = 0.f;
      clusterState = 0;
    }
    do {
      ihit += wayDirection;
      const ClusterNative& GPUrestrict() cl = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear[clusters[ihit].num];
      const float clamp = cl.getQtot();
      float clx, cly, clz;
      merger.GetConstantMem()->calibObjects.fastTransform->Transform(clusters[ihit].sector, clusters[ihit].row, cl.getPad(), cl.getTime(), clx, cly, clz, mTOffset);
      if (chkFunction(ihit, cly, clz)) {
        xx += clx * clamp;
        yy += cly * clamp;
        zz += clz * clamp;
        clusterState |= clusters[ihit].state;
        count += clamp;
      }
    } while (ihit + wayDirection >= 0 && ihit + wayDirection < maxN && clusters[ihit].row == clusters[ihit + wayDirection].row && clusters[ihit].sector == clusters[ihit + wayDirection].sector);
    if (count < 0.1f) {
      CADEBUG(printf("\t\tNo matching cluster in double-row, skipping\n"));
      xx = tmpX;
      return -1;
    }
    xx /= count;
    yy /= count;
    zz /= count;
  }
  if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(merger.Param().rec.tpc, rejectIFCLowRadiusCluster)) {
    const float r2 = xx * xx + yy * yy;
    GPUCA_RTC_CONSTEXPR const float rmax2 = CAMath::Square(83.5f + GPUCA_GET_CONSTEXPR(merger.Param().rec.tpc, sysClusErrorMinDist));
    if (r2 < rmax2) {
      if (markReject) {
        MarkClusters(clusters, ihitFirst, ihit, wayDirection, GPUTPCGMMergedTrackHit::flagRejectErr);
      }
      return -1;
    }
  }
  return 0;
}

GPUd() float GPUTPCGMTrackParam::FindAdjacentClusters(const GPUTPCGMMerger& GPUrestrict() merger, const int32_t sector, const int32_t iRow, const int32_t iTrack, const bool goodLeg, GPUTPCGMPropagator& GPUrestrict() prop)
{
  float Y, Z;
  float X = 0;
  merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoX(sector, iRow, mP[0], mP[1], X);
  if (prop.GetPropagatedYZ(X, Y, Z)) {
    Y = mP[0];
    Z = mP[1];
  }
  return FindAdjacentClusters(merger, sector, iRow, iTrack, goodLeg, Y, Z);
}

GPUd() float GPUTPCGMTrackParam::FindAdjacentClusters(const GPUTPCGMMerger& GPUrestrict() merger, const int32_t sector, const int32_t iRow, const int32_t iTrack, const bool goodLeg, const float Y, const float Z)
{
  const GPUParam& GPUrestrict() param = merger.Param();
  const GPUTPCTracker& GPUrestrict() tracker = *(merger.GetConstantMem()->tpcTrackers + sector);
  const GPUTPCRow& GPUrestrict() row = tracker.Row(iRow);
  if GPUCA_RTC_CONSTEXPR (GPUCA_GET_CONSTEXPR(param.rec.tpc, disableMarkAdjacent) & 1) {
    return -1e6f;
  }

  float uncorrectedY, uncorrectedZ;
  merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformYZtoNominalYZ(sector, iRow, Y, Z, uncorrectedY, uncorrectedZ);
  if (CAMath::Abs(uncorrectedY) > row.getTPCMaxY()) {
    return uncorrectedY;
  }

  float err2Y, err2Z;
  param.GetClusterErrors2(sector, iRow, Z, mP[2], mP[3], -1.f, 0.f, 0.f, err2Y, err2Z);                                                                             // TODO: Use correct time/avgCharge
  FindAdjacentClustersUncorrectedPos(merger, sector, iRow, iTrack, goodLeg, uncorrectedY, uncorrectedZ, Z, err2Y + CAMath::Abs(mC[0]), err2Z + CAMath::Abs(mC[2])); // Cov can be bogus when following circle

  return uncorrectedY;
}

GPUd() void GPUTPCGMTrackParam::FindAdjacentClustersUncorrectedPos(const GPUTPCGMMerger& GPUrestrict() merger, const int32_t sector, const int32_t iRow, const int32_t iTrack, const bool goodLeg, const float uncorrectedY, const float uncorrectedZ, const float Z, const float err2Y, const float err2Z)
{
  const GPUParam& GPUrestrict() param = merger.Param();
  const GPUTPCTracker& GPUrestrict() tracker = *(merger.GetConstantMem()->tpcTrackers + sector);
  const GPUTPCRow& GPUrestrict() row = tracker.Row(iRow);
  GPUglobalref() const cahit2* GPUrestrict() hits = tracker.HitData(row);
  GPUglobalref() const calink* GPUrestrict() firsthit = tracker.FirstHitInBin(row);

  const float zOffset = param.par.continuousTracking ? merger.GetConstantMem()->calibObjects.fastTransform->convVertexTimeToZOffset(sector, mTOffset, param.continuousMaxTimeBin) : 0; // TODO: do some validatiomns for the transform conv functions...
  const float y0 = row.Grid().YMin();
  const float stepY = row.HstepY();
  const float z0 = row.Grid().ZMin() - zOffset; // We can use our own ZOffset, since this is only used temporarily anyway
  const float stepZ = row.HstepZ();
  int32_t bin, ny, nz;

  const bool protect = CAMath::Abs(GetQPt() * param.qptB5Scaler) <= param.rec.tpc.rejectQPtB5 && goodLeg;
  const float tubeMaxSize2 = protect ? param.rec.tpc.tubeProtectMaxSize2 : param.rec.tpc.tubeRemoveMaxSize2;
  const float tubeMinSize2 = protect ? param.rec.tpc.tubeProtectMinSize2 : 0.f;
  float tubeSigma2 = protect ? param.rec.tpc.tubeProtectSigma2 : param.rec.tpc.tubeRemoveSigma2;
  const uint32_t pad = CAMath::Float2UIntRn(GPUTPCGeometry::LinearY2Pad(sector, iRow, uncorrectedY));
  const float time = merger.GetConstantMem()->calibObjects.fastTransform->InverseTransformInTimeFrame(sector, uncorrectedZ + (param.par.continuousTracking ? merger.GetConstantMem()->calibObjects.fastTransform->convVertexTimeToZOffset(sector, mTOffset, param.continuousMaxTimeBin) : 0), param.continuousMaxTimeBin); // TODO: Simplify this call in TPCFastTransform
  if (iRow < param.rec.tpc.tubeExtraProtectMinRow ||
      pad < param.rec.tpc.tubeExtraProtectEdgePads || pad >= (uint32_t)(GPUTPCGeometry::NPads(iRow) - param.rec.tpc.tubeExtraProtectEdgePads) ||
      param.GetUnscaledMult(time) / GPUTPCGeometry::Row2X(iRow) > param.rec.tpc.tubeExtraProtectMinOccupancy) {
    tubeSigma2 *= protect ? 2 : 0.5;
  }
  const float sy2 = CAMath::Max(tubeMinSize2, CAMath::Min(tubeMaxSize2, tubeSigma2 * err2Y));
  const float sz2 = CAMath::Max(tubeMinSize2, CAMath::Min(tubeMaxSize2, tubeSigma2 * err2Z));
  const float tubeY = CAMath::Sqrt(sy2);
  const float tubeZ = CAMath::Sqrt(sz2);
  const float sy21 = 1.f / sy2;
  const float sz21 = 1.f / sz2;

  row.Grid().GetBinArea(uncorrectedY, uncorrectedZ + zOffset, tubeY, tubeZ, bin, ny, nz);
  const int32_t nBinsY = row.Grid().Ny();
  const int32_t idOffset = tracker.Data().ClusterIdOffset();
  const int32_t* GPUrestrict() ids = &(tracker.Data().ClusterDataIndex()[row.HitNumberOffset()]);
  uint32_t myWeight = (merger.TrackOrderAttach()[iTrack] << gputpcgmmergertypes::nPureFlags) | gputpcgmmergertypes::attachAttached | gputpcgmmergertypes::attachTube;
  GPUAtomic(uint32_t)* const weights = merger.ClusterAttachment();
  if (goodLeg) {
    myWeight |= gputpcgmmergertypes::attachGoodLeg;
  }
  if (protect) {
    myWeight |= gputpcgmmergertypes::attachProtect;
  }

  for (int32_t k = 0; k <= nz; k++) {
    const int32_t mybin = bin + k * nBinsY;
    const uint32_t hitFst = firsthit[mybin];
    const uint32_t hitLst = firsthit[mybin + ny + 1];
    for (uint32_t ih = hitFst; ih < hitLst; ih++) {
      const int32_t id = idOffset + ids[ih];
      GPUAtomic(uint32_t)* const weight = weights + id;
      if constexpr (GPUCA_PAR_NO_ATOMIC_PRECHECK == 0) {
        if (myWeight <= *weight) {
          continue;
        }
      }
      const cahit2 hh = hits[ih];
      const float y = y0 + hh.x * stepY;
      const float z = z0 + hh.y * stepZ;
      const float dy = y - uncorrectedY;
      const float dz = z - uncorrectedZ;
      if (dy * dy * sy21 + dz * dz * sz21 <= CAMath::Sqrt(2.f)) {
        // CADEBUG(printf("Found Y %f Z %f\n", y, z));
        CAMath::AtomicMax(weight, myWeight);
      }
    }
  }
}

GPUdii() void GPUTPCGMTrackParam::StoreOuter(gputpcgmmergertypes::GPUTPCOuterParam* GPUrestrict() outerParam, const float alpha)
{
  CADEBUG(printf("\t%21sStorO   Alpha %8.3f    , X %8.3f - Y %8.3f, Z %8.3f   -   QPt %7.2f, SP %5.2f   ---   Cov sY %8.3f sZ %8.3f sSP %8.3f sPt %8.3f\n", "", alpha, mX, mP[0], mP[1], mP[4], mP[2], sqrtf(CAMath::Max(0.f, mC[0])), sqrtf(CAMath::Max(0.f, mC[2])), sqrtf(CAMath::Max(0.f, mC[5])), sqrtf(CAMath::Max(0.f, mC[14]))));
  for (int32_t i = 0; i < 5; i++) {
    outerParam->P[i] = mP[i];
  }
  for (int32_t i = 0; i < 15; i++) {
    outerParam->C[i] = mC[i];
  }
  outerParam->X = mX;
  outerParam->alpha = alpha;
}

GPUdic(0, 1) int32_t GPUTPCGMTrackParam::StoreLoopPropagation(const GPUTPCGMMerger& GPUrestrict() merger, const int32_t sector, const int32_t iRow, const int32_t iTrack, const bool outwards, const bool inFlyDirection, const float alpha)
{
  if (iRow == 0 || iRow == GPUTPCGeometry::NROWS - 1) {
    return 0;
  }
  if (CAMath::Abs(mP[2]) >= constants::MAX_SIN_PHI) { // TODO: How can we avoid this?
    return 0;
  }
  if (CAMath::Abs(mP[2]) < 0.75) {
    return -1;
  }
  if ((mP[2] * mP[4] < 0) ^ outwards) {
    return -1;
  }

  const uint32_t n = CAMath::AtomicAdd(&merger.Memory()->nLoopData, 1u);
  if (n >= merger.NMaxLoopExtrData()) { // Overlap with the FollowExtrapolation data at the end of the array is checked in the kernels
    merger.raiseError(GPUErrors::ERROR_MERGER_LOOPER_OVERFLOW, n, merger.NMaxLoopExtrData(), 1);
    CAMath::AtomicExch(&merger.Memory()->nLoopData, merger.NMaxLoopExtrData());
    return 0;
  }
  GPUTPCGMLoopAndExtData data;
  data.param = *this;
  data.track = iTrack;
  data.alpha = alpha;
  data.sector = sector;
  data.row = iRow;
  data.outwards = (uint8_t)outwards | ((uint8_t)inFlyDirection << 1);
  merger.LoopAndExtData()[n] = data;
  return 1;
}

GPUd() void GPUTPCGMTrackParam::StoreFollowExtrapolation(const GPUTPCGMMerger& GPUrestrict() merger, const int32_t sector, const int32_t iRow, const int32_t iTrack, const bool outwards, const bool inFlyDirection, const float alpha)
{
  const uint32_t n = CAMath::AtomicAdd(&merger.Memory()->nFollowExtrapolationData, 1u);
  if (n >= merger.NMaxLoopExtrData()) {
    merger.raiseError(GPUErrors::ERROR_MERGER_LOOPER_OVERFLOW, n, merger.NMaxLoopExtrData(), 2);
    CAMath::AtomicExch(&merger.Memory()->nFollowExtrapolationData, merger.NMaxLoopExtrData());
    return;
  }
  GPUTPCGMLoopAndExtData& GPUrestrict() data = merger.LoopAndExtData()[merger.NMaxLoopExtrData() - 1 - n];
  data.param = *this;
  data.track = iTrack;
  data.alpha = alpha;
  data.sector = sector;
  data.row = iRow;
  data.outwards = (uint8_t)outwards | ((uint8_t)inFlyDirection << 1);
}

GPUdii() void GPUTPCGMTrackParam::FollowExtrapolation(GPUTPCGMMerger& GPUrestrict() merger, const int32_t idx)
{
  const GPUTPCGMLoopAndExtData& GPUrestrict() data = merger.LoopAndExtData()[merger.NMaxLoopExtrData() - merger.Memory()->nFollowExtrapolationData + idx];
  const GPUTPCGMMergedTrack& GPUrestrict() track = merger.MergedTracks()[data.track];
  if (!track.OK()) {
    return;
  }
  const GPUParam& GPUrestrict() param = merger.Param();
  GPUTPCGMPropagator prop; // Settings as in the extrapolation of the fit, which runs in the ways before the final one
  prop.SetMaterialTPC();
  prop.SetPolynomialField(&param.polynomialField);
  prop.SetMaxSinPhi(constants::MAX_SIN_PHI);
  prop.SetSeedingErrors(false);
  prop.SetFitInProjections(true);
  prop.SetPropagateBzOnly(param.rec.fitPropagateBzOnly == -1 ? true : param.rec.fitPropagateBzOnly);
  prop.SetMatLUT(nullptr);
  GPUTPCGMTrackParam t = data.param;
  prop.SetTrack(&t, data.alpha);
  ExtrapolationState es;
  es.lastGoodRow = es.lastExtrapolateRow = es.lastFoundRow = data.row;
  es.consecGoodRows = param.rec.tpc.rebuildTrackExtrMinConsecGoodRows; // Assume the last hit was accepted in the fit
  es.segmentRows = 0;
  es.segmentStartChi2 = t.mChi2;
  es.lastFoundX = es.lastFoundAlpha = 0.f;
  es.revert = false;
  int8_t sector = data.sector;
  int16_t nAvgCharge = 0;
  float sumInvSqrtCharge = 0.f; // Not used by ExtrapolateRows<true>
  t.ExtrapolateRows<true>(merger, nullptr, prop, es, sector, data.row, (data.outwards & 1) ? 1 : -1, data.outwards & 2, true, sumInvSqrtCharge, nAvgCharge, 0.f, data.track, 1 + (track.Leg() == 0), param.rec.tpc.followExtrapolationMaxCov, t.mP[4]);
}

GPUdii() void GPUTPCGMTrackParam::PropagateLooper(const GPUTPCGMMerger& GPUrestrict() merger, const int32_t loopIdx)
{
  const GPUTPCGMLoopAndExtData& GPUrestrict() data = merger.LoopAndExtData()[loopIdx];
  if (!merger.MergedTracks()[data.track].OK()) {
    return;
  }
  GPUTPCGMPropagator prop;
  prop.SetMaterialTPC();
  prop.SetPolynomialField(&merger.Param().polynomialField);
  prop.SetMaxSinPhi(constants::MAX_SIN_PHI);
  prop.SetMatLUT(merger.Param().rec.useMatLUT ? merger.GetConstantMem()->calibObjects.matLUT : nullptr);
  prop.SetSeedingErrors(false);
  prop.SetFitInProjections(true);
  prop.SetPropagateBzOnly(false);

  GPUTPCGMTrackParam t = data.param; // Work on a local copy, not in global memory
  prop.SetTrack(&t, data.alpha);
  if (merger.Param().rec.tpc.looperFollowMode == 1) {
    t.FindAdjacentClustersLooperFollow(merger, prop, data.sector, data.track, data.outwards & 1, data.outwards & 2);
  } else {
    t.FindAdjacentClustersLooperMirror(merger, data.sector, data.row, data.track, data.outwards & 1, prop);
  }
}

GPUdi() void GPUTPCGMTrackParam::FindAdjacentClustersLooperFollow(const GPUTPCGMMerger& GPUrestrict() merger, GPUTPCGMPropagator& GPUrestrict() prop, int8_t sector, const int32_t iTrack, const bool up, const bool inFlyDirection)
{
  const float toX = mX;

  const GPUParam& GPUrestrict() param = merger.Param();
  const bool right = (mP[2] < 0) ^ up;
  const int8_t sectorSide = sector >= (int8_t)(GPUTPCGeometry::NSECTORS / 2) ? (GPUTPCGeometry::NSECTORS / 2) : 0;
  const float lrFactor = right ^ !up ? 1.f : -1.f;
  // clang-format off
  CADEBUG(printf("\nCIRCLE Track %d: Sector %d Alpha %f X %f Y %f Z %f SinPhi %f DzDs %f QPt %f - Right %d Up %d lrFactor %f\n", iTrack, sector, prop.GetAlpha(), mX, mP[0], mP[1], mP[2], mP[3], mP[4], (int32_t)right, (int32_t)up, lrFactor));
  // clang-format on

  if (prop.RotateToAlpha(prop.GetAlpha() + (CAMath::Pi() / 2.f) * lrFactor)) {
    return;
  }
  CADEBUG(printf("\tRotated: X %f Y %f Z %f SinPhi %f (Alpha %f / %f)\n", mP[0], mX, mP[1], mP[2], prop.GetAlpha(), prop.GetAlpha() + CAMath::Pi() / 2.f));
  uint32_t maxTries = 100;
  while (true) {
    while (CAMath::Abs(mX) <= CAMath::Abs(mP[0]) * CAMath::Tan(GPUTPCGeometry::kSectAngle() / 2.f) + 0.1f) {
      float localX = -mP[0] * lrFactor;
      if (maxTries-- == 0) {
        return;
      }
      if (CAMath::Abs(mP[2]) > 0.7f) {
        return;
      }
      if (up ? (localX > GPUTPCGeometry::Row2X(GPUTPCGeometry::NROWS - 1)) : (localX < GPUTPCGeometry::Row2X(0))) {
        return;
      }
      if (!((up ? (localX >= toX) : (localX <= toX)) || (right ^ (mP[2] > 0)))) {
        return;
      }
      const int8_t err = prop.PropagateToXAlpha(mX + (up ? 1.f : -1.f), prop.GetAlpha(), inFlyDirection);
      if (err) {
        CADEBUG(printf("\t\tpropagation error (%d)\n", err));
        return;
      }
      CADEBUG(printf("\tPropagated to y = %f: X %f Z %f SinPhi %f\n", mX, mP[0], mP[1], mP[2]));
      localX = -mP[0] * lrFactor;
      uint32_t j = CAMath::Max(0.f, GPUTPCGeometry::X2Row(localX) - 2.5f);
      while (j < GPUTPCGeometry::NROWS && !(GPUTPCGeometry::Row2X(j) - localX > -1.5f)) {
        j++;
      }
      for (float rowX; j < GPUTPCGeometry::NROWS && (rowX = GPUTPCGeometry::Row2X(j), rowX - localX < 1.5f); j++) {
        CADEBUG(printf("\t\tAttempt row %d (X %f Y %f Z %f)\n", j, rowX, mX * lrFactor, mP[1]));
        FindAdjacentClusters(merger, sector, j, iTrack, false, mX * lrFactor, mP[1]);
      }
    }
    if (maxTries-- == 0) {
      return;
    }
    if (right) {
      if (++sector >= sectorSide + 18) {
        sector -= 18;
      }
    } else {
      if (--sector < sectorSide) {
        sector += 18;
      }
    }
    CADEBUG(printf("\tRotating to sector %d: %f --> %f\n", sector, prop.GetAlpha(), param.Alpha(sector) + (CAMath::Pi() / 2.f) * lrFactor));
    const int8_t err = prop.RotateToAlpha(param.Alpha(sector) + (CAMath::Pi() / 2.f) * lrFactor);
    if (err) {
      CADEBUG(printf("Rotation Error %d\n", err));
      return;
    }
    CADEBUG(printf("\tAfter Rotating Alpha %f Position X %f Y %f Z %f SinPhi %f\n", prop.GetAlpha(), mP[0], mX, mP[1], mP[2]));
  }
}

GPUdi() void GPUTPCGMTrackParam::FindAdjacentClustersLooperMirror(const GPUTPCGMMerger& GPUrestrict() merger, const int32_t sector, const int32_t iRow, const int32_t iTrack, const bool up, const GPUTPCGMPropagator& GPUrestrict() prop)
{
  // Note that the coordinate system is rotated by 90 degree swapping X and Y!
  float X = mP[2] > 0 ? mP[0] : -mP[0];
  float Y = mP[2] > 0 ? -mX : mX;
  float Z = mP[1];
  float SinPhi = CAMath::Sqrt(1 - mP[2] * mP[2]) * (mP[2] > 0 ? -1 : 1);
  const float b = prop.GetBz(prop.GetAlpha(), mX, mP[0], mP[1]);

  const float dx = up ? 1.f : -1.f;
  const float myRowX = GPUTPCGeometry::Row2X(iRow);
  // printf("\nAttachMirror sector %d row %d outwards %d\n", (int)sector, (int)iRow, (int)outwards);
  // printf("X %f Y %f Z %f SinPhi %f -->\n", mX, mP[0], mP[1], mP[2]);
  // printf("X %f Y %f Z %f SinPhi %f, dx %f\n", X, Y, Z, SinPhi, dx);
  uint32_t maxTries = 100;
  while (maxTries--) {
    const float ex = CAMath::Sqrt(1 - SinPhi * SinPhi);
    const float exi = 1.f / ex;
    const float dxBzQ = dx * -b * mP[4];
    const float newSinPhi = SinPhi + dxBzQ;
    if (CAMath::Abs(newSinPhi) > constants::MAX_SIN_PHI_LOW) {
      // printf("Abort, newSinPhi %f\n", newSinPhi);
      return;
    }
    if (mP[2] > 0 ? (newSinPhi > 0.5) : (newSinPhi < -0.5)) {
      // printf("Finished, newSinPhi %f\n", newSinPhi);
      return;
    }
    const float dS = dx * exi;
    const float h2 = dS * exi * exi;
    const float h4 = .5f * h2 * dxBzQ;

    X += dx;
    Y += dS * SinPhi + h4;
    Z += dS * mP[3];
    SinPhi = newSinPhi;
    if (CAMath::Abs(X) > CAMath::Abs(Y) * CAMath::Tan(GPUTPCGeometry::kSectAngle() / 2.f)) {
      // printf("Abort, sector edge\n");
      return;
    }

    // printf("count %d: At X %f Y %f Z %f SinPhi %f\n", maxTries, mP[2] > 0 ? -Y : Y, mP[2] > 0 ? X : -X, Z, SinPhi);
    const float paramX = mP[2] > 0 ? -Y : Y;
    const int8_t step = up ? 1 : -1;
    const int8_t found = 0;
    for (int16_t j = iRow; j >= 0 && j < (int16_t)GPUTPCGeometry::NROWS && found < 3; j += step) {
      const float rowX = mX + GPUTPCGeometry::Row2X(j) - myRowX;
      if (CAMath::Abs(rowX - paramX) < 1.5f) {
        // printf("Attempt row %d at y %f\n", j, X);
        FindAdjacentClusters(merger, sector, j, iTrack, false, mP[2] > 0 ? X : -X, Z);
      }
    }
  }
}

GPUd() float GPUTPCGMTrackParam::ShiftZ(const GPUTPCGMMergedTrackHit* GPUrestrict() clusters, const GPUTPCGMMerger& GPUrestrict() merger, int32_t N)
{
  if (N == 0) {
    N = 1;
  }
  const auto& GPUrestrict() cls = merger.GetConstantMem()->ioPtrs.clustersNative->clustersLinear;
  const float z0 = cls[clusters[0].num].getTime(), zn = cls[clusters[N - 1].num].getTime();
  const auto tmp = zn > z0 ? std::array<float, 3>{zn, z0, GPUTPCGeometry::Row2X(clusters[N - 1].row)} : std::array<float, 3>{z0, zn, GPUTPCGeometry::Row2X(clusters[0].row)};
  return ShiftZ(merger, clusters[0].sector, tmp[0], tmp[1], tmp[2]);
}

GPUd() float GPUTPCGMTrackParam::ShiftZ(const GPUTPCGMMerger& GPUrestrict() merger, const uint32_t sector, const float cltmax, const float cltmin, const float clx)
{
  const GPUParam& GPUrestrict() param = merger.Param();
  if GPUCA_RTC_CONSTEXPR (!GPUCA_GET_CONSTEXPR(param.par, continuousTracking)) {
    return 0.f;
  }
  float deltaZ = 0.f;
  bool beamlineReached = false;
  const float r1 = CAMath::Max(0.0001f, CAMath::Abs(mP[4] * param.polynomialField.GetNominalBz()));
  if (r1 < 0.01501) { // 100 MeV @ 0.5T ~ 0.66m cutof
    const float dist2 = mX * mX + mP[0] * mP[0];
    const float dist1r2 = dist2 * r1 * r1;
    if (dist1r2 < 4) {
      const float alpha = CAMath::ACos(1 - 0.5f * dist1r2); // Angle of a circle, such that |(cosa, sina) - (1,0)| == dist
      const float beta = CAMath::ATan2(mP[0], mX);
      const int32_t comp = mP[2] > CAMath::Sin(beta);
      const float sinab = CAMath::Sin((comp ? 0.5f : -0.5f) * alpha + beta); // Angle of circle through origin and track position, to be compared to Snp
      const float res = CAMath::Abs(sinab - mP[2]);

      if (res < 0.2) {
        const float r = 1.f / r1;
        const float dS = alpha * r;
        float z0 = dS * mP[3];
        if (CAMath::Abs(z0) > GPUTPCGeometry::TPCLength()) {
          z0 = z0 > 0 ? GPUTPCGeometry::TPCLength() : -GPUTPCGeometry::TPCLength();
        }
        deltaZ = mP[1] - z0;
        beamlineReached = true;

        // printf("X %9.3f Y %9.3f QPt %9.3f R %9.3f --> Alpha %9.3f Snp %9.3f Snab %9.3f Res %9.3f dS %9.3f z0 %9.3f\n", mX, mP[0], mP[4], r, alpha / 3.1415 * 180, mP[2], sinab, res, dS, z0);
      }
    }
  }

  if (!beamlineReached) {
    const float refZ = ((sector < GPUTPCGeometry::NSECTORS / 2) ? param.rec.tpc.defaultZOffsetOverR : -param.rec.tpc.defaultZOffsetOverR) * clx;
    float basez;
    merger.GetConstantMem()->calibObjects.fastTransform->TransformIdealZ(sector, cltmax, basez, mTOffset);
    deltaZ = basez - refZ;
  }
  mTOffset += merger.GetConstantMem()->calibObjects.fastTransform->convDeltaZtoDeltaTimeInTimeFrame(sector, deltaZ);
  return -ConstrainZ(merger, sector, cltmax, cltmin, deltaZ);
}

GPUd() float GPUTPCGMTrackParam::ConstrainZ(const GPUTPCGMMerger& GPUrestrict() merger, const uint32_t sector, const float cltmax, const float cltmin, float deltaZ)
{
  const float maxT = cltmin - merger.GetConstantMem()->calibObjects.fastTransform->getT0();
  const float minT = cltmax - merger.GetConstantMem()->calibObjects.fastTransform->getMaxDriftTime(sector);
  // printf("T Check: Clusters %f %f, min %f max %f vtx %f\n", tz1, tz2, minT, maxT, mTOffset);
  float deltaT = 0.f;
  if (mTOffset < minT) {
    deltaT = minT - mTOffset;
  }
  if (mTOffset + deltaT > maxT) {
    deltaT = maxT - mTOffset;
  }
  if (deltaT != 0.f) {
    deltaZ += merger.GetConstantMem()->calibObjects.fastTransform->convDeltaTimeToDeltaZinTimeFrame(sector, deltaT);
    // printf("Moving clusters to TPC Range: QPt %f, New mTOffset %f, t1 %f, t2 %f, Shift %f in Z: %f to %f --> %f to %f in T\n", mP[4], mTOffset + deltaT, tz1, tz2, deltaZ, tz2 - mTOffset, tz1 - mTOffset, tz2 - mTOffset - deltaT, tz1 - mTOffset - deltaT);
    mTOffset += deltaT;
  }
  mP[1] -= deltaZ;
  return deltaZ;
}

GPUd() bool GPUTPCGMTrackParam::CheckCov() const
{
  const float* GPUrestrict() c = mC;
  const bool ok = c[0] >= 0 && c[2] >= 0 && c[5] >= 0 && c[9] >= 0 && c[14] >= 0 && (c[1] * c[1] <= c[2] * c[0]) && (c[3] * c[3] <= c[5] * c[0]) && (c[4] * c[4] <= c[5] * c[2]) && (c[6] * c[6] <= c[9] * c[0]) && (c[7] * c[7] <= c[9] * c[2]) && (c[8] * c[8] <= c[9] * c[5]) &&
                  (c[10] * c[10] <= c[14] * c[0]) && (c[11] * c[11] <= c[14] * c[2]) && (c[12] * c[12] <= c[14] * c[5]) && (c[13] * c[13] <= c[14] * c[9]);
  return ok;
}

GPUd() bool GPUTPCGMTrackParam::CheckNumericalQuality(const float overrideCovYY) const
{
  //* Check that the track parameters and covariance matrix are reasonable
  bool ok = CAMath::Finite(mX) && CAMath::Finite(mChi2);
  // CADEBUG(printf("OK %d - %f - ", (int32_t)ok, mX); for (int32_t i = 0; i < 5; i++) { printf("%f ", mP[i]); } printf(" - "); for (int32_t i = 0; i < 15; i++) { printf("%f ", mC[i]); } printf("\n"));
  const float* GPUrestrict() c = mC;
  for (int32_t i = 0; i < 15; i++) {
    ok = ok && CAMath::Finite(c[i]);
  }
  for (int32_t i = 0; i < 5; i++) {
    ok = ok && CAMath::Finite(mP[i]);
  }
  if ((overrideCovYY > 0 ? overrideCovYY : c[0]) > 4.f * 4.f || c[2] > 4.f * 4.f || c[5] > 2.f * 2.f || c[9] > 2.f * 2.f) {
    ok = 0;
  }
  if (CAMath::Abs(mP[2]) > constants::MAX_SIN_PHI) {
    ok = 0;
  }
  if (!CheckCov()) {
    ok = false;
  }
  return ok;
}

template <bool rebuiltKernel, bool retryAttempt>
GPUdii() void GPUTPCGMTrackParam::RefitTrack(GPUTPCGMMergedTrack& GPUrestrict() track, const int32_t iTrk, GPUTPCGMMerger& GPUrestrict() merger)
{
  if (!track.OK() || track.NClusters() == 0) {
    return;
  }
  GPUCA_RTC_CONSTEXPR const bool rebuilt = retryAttempt ? GPUCA_GET_CONSTEXPR(merger.Param().rec.tpc, rebuildTrackInFit) : rebuiltKernel;

  CADEBUG3(if (GPUCA_CADEBUG_ENABLED >= 2) { static const std::set<int32_t> dbgTracks = []() { std::set<int32_t> m; if (const char* e = getenv("DEBUG_TRACK")) { std::string s(e); for (char* t = strtok(s.data(), ";, \n\t"); t; t = strtok(nullptr, ";, \n\t")) { m.insert(atoi(t)); } } return m; }(); CADEBUG_CONDITION = dbgTracks.count(iTrk); });

  int32_t nTrackHits = track.NClusters();
  int32_t NTolerated = 0; // Clusters not fit but tollerated for track length cut
  GPUTPCGMTrackParam t = track.Param();
  float Alpha = track.Alpha();
  GPUTPCGMMergerRebuildTmp tmpRowsData;
  GPUTPCGMMergerRebuildTmp* const GPUrestrict() tmpRows = (merger.Param().rec.tpc.rebuildTrackInFit && !rebuilt) ? &tmpRowsData : nullptr; // Filled by the candidate search, used only with GPUCA_PAR_TPC_MERGER_REBUILD_CONSTRAINED_ROW_MEMORY == 2
  if (tmpRows) {
    merger.ClearRebuildTmpRows(iTrk, tmpRows);
  }
  bool ok = t.Fit<rebuiltKernel, retryAttempt>(merger, tmpRows, iTrk, nTrackHits, NTolerated, Alpha, track);
  CADEBUG(if (!merger.Param().rec.tpc.rebuildTrackInFit || rebuilt) printf("Finished Fit Track %7d --- OUTPUT hits %d -> %d+%d = %d, QPt %f -> %f, SP %f, OK %d chi2 %f chi2ndf %f\n", iTrk, track.NClusters(), nTrackHits, NTolerated, nTrackHits + NTolerated, track.GetParam().GetQPt(), t.QPt(), t.SinPhi(), (int32_t)ok, t.Chi2(), t.Chi2() / CAMath::Max(1, nTrackHits)));

  if (!ok && (!merger.Param().rec.tpc.rebuildTrackInFit || rebuilt) && !retryAttempt && merger.Param().rec.tpc.retryRefit) {
    for (uint32_t i = 0; i < track.NClusters(); i++) {
      merger.Clusters()[track.FirstClusterRef() + i].state &= GPUTPCGMMergedTrackHit::clustererAndSharedFlags;
    }
    CADEBUG(printf("Track rejected, marking for retry\n"));
    const uint32_t nRefit = CAMath::AtomicAdd(&merger.Memory()->nRetryRefit, 1u);
    merger.RetryRefitIds()[nRefit] = iTrk; // TODO: With rebuildTrackInFit the retry runs on the rebuilt clusters, so it cannot recover tracks that lost their clusters in the rebuild
    return;
  }
  if (retryAttempt && (t.mNDF < 10 || t.mChi2 / t.mNDF >= 6.f)) {
    ok = false;
  }

  if (CAMath::Abs(t.QPt()) < 1.e-4f) {
    t.QPt() = CAMath::Copysign(1.e-4f, t.QPt());
  }

  CADEBUG(if (t.GetX() > 250) { printf("ERROR, Track %d at impossible X %f, Pt %f, Looper %d\n", iTrk, t.GetX(), CAMath::Abs(1.f / t.QPt()), (int32_t)merger.MergedTracks()[iTrk].Looper()); });

  if (ok && tmpRows && !merger.StoreRebuildTmpRows(iTrk, tmpRows)) {
    ok = false; // Rebuild memory overflow, error raised
  }
  track.SetOK(ok);
  if (t.GetNDF() <= 0 && !rebuilt && merger.Param().rec.tpc.rebuildTrackInFit) { // TODO: Better handling of NDF<0 tracks, how do we want to do cluster rejection?
    track.Param().NDF() = 0;
  } else {
    track.Param() = t;
    track.Alpha() = Alpha;
  }
  if GPUCA_RTC_CONSTEXPR (!GPUCA_GET_CONSTEXPR(merger.Param().rec.tpc, rebuildTrackInFit) || rebuilt) {
    track.SetNClustersFitted(nTrackHits);
  }

  // if (track.OK()) merger.DebugRefitMergedTrack(track);
}

#ifndef GPUCA_GPUCODE // The host needs explicit instantiations, RefitTrack is called from another compilation unit
template void GPUTPCGMTrackParam::RefitTrack<false, false>(GPUTPCGMMergedTrack& track, const int32_t iTrk, GPUTPCGMMerger& merger);
template void GPUTPCGMTrackParam::RefitTrack<true, false>(GPUTPCGMMergedTrack& track, const int32_t iTrk, GPUTPCGMMerger& merger);
template void GPUTPCGMTrackParam::RefitTrack<false, true>(GPUTPCGMMergedTrack& track, const int32_t iTrk, GPUTPCGMMerger& merger);
#endif

GPUd() void GPUTPCGMTrackParam::Rotate(const float alpha)
{
  float cA, sA;
  CAMath::SinCos(alpha, sA, cA);
  const float x0 = mX;
  const float sinPhi0 = mP[2], cosPhi0 = CAMath::Sqrt(1 - mP[2] * mP[2]);
  const float cosPhi = cosPhi0 * cA + sinPhi0 * sA;
  const float sinPhi = -cosPhi0 * sA + sinPhi0 * cA;
  const float j0 = cosPhi0 / cosPhi;
  const float j2 = cosPhi / cosPhi0;
  mX = x0 * cA + mP[0] * sA;
  mP[0] = -x0 * sA + mP[0] * cA;
  mP[2] = sinPhi;
  mC[0] *= j0 * j0;
  mC[1] *= j0;
  mC[3] *= j0;
  mC[6] *= j0;
  mC[10] *= j0;

  mC[3] *= j2;
  mC[4] *= j2;
  mC[5] *= j2 * j2;
  mC[8] *= j2;
  mC[12] *= j2;
  if (cosPhi < 0) { // change direction ( t0 direction is already changed in t0.UpdateValues(); )
    SinPhi() = -SinPhi();
    DzDs() = -DzDs();
    QPt() = -QPt();
    mC[3] = -mC[3];
    mC[4] = -mC[4];
    mC[6] = -mC[6];
    mC[7] = -mC[7];
    mC[10] = -mC[10];
    mC[11] = -mC[11];
  }
}

GPUd() void GPUTPCGMTrackParam::AddCovDiagErrors(const float* GPUrestrict() errors2)
{
  mC[0] += errors2[0];
  mC[2] += errors2[1];
  mC[5] += errors2[2];
  mC[9] += errors2[3];
  mC[14] += errors2[4];
}

GPUd() void GPUTPCGMTrackParam::AddCovDiagErrorsWithCorrelations(const float* GPUrestrict() errors2)
{
  const int32_t diagMap[5] = {0, 2, 5, 9, 14};
  const float oldDiag[5] = {mC[0], mC[2], mC[5], mC[9], mC[14]};
  for (int32_t i = 0; i < 5; i++) {
    mC[diagMap[i]] += errors2[i];
    for (int32_t j = 0; j < i; j++) {
      mC[diagMap[i - 1] + j + 1] *= gpu::CAMath::Sqrt(mC[diagMap[i]] * mC[diagMap[j]] / (oldDiag[i] * oldDiag[j]));
    }
  }
}

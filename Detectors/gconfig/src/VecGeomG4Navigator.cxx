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

// before the VecGeom headers, which define a VECGEOM macro
#include "DetectorsBase/GeometryManager.h"

#include "VecGeomG4Navigator.h"

#include "VecGeomParallelWorld.h"

#include "G4Exception.hh"
#include "G4TouchableHistory.hh"
#include "G4VPhysicalVolume.hh"

#include <VecGeom/base/Transformation3D.h>
#include <VecGeom/management/GeoManager.h>
#include <VecGeom/navigation/GlobalLocator.h>
#include <VecGeom/navigation/VNavigator.h>
#include <VecGeom/navigation/VSafetyEstimator.h>
#include <VecGeom/volumes/LogicalVolume.h>
#include <VecGeom/volumes/PlacedVolume.h>

#include <fairlogger/Logger.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace
{
const G4ThreeVector kNoPoint(-1e8, -1e8, -1e8);

bool samePoint(const G4ThreeVector& a, const G4ThreeVector& b) { return a.diff2(b) < 1e-20; }

vecgeom::VPlacedVolume const* topOf(vecgeom::NavigationState const& st)
{
  return st.IsOutside() ? nullptr : st.Top();
}
} // namespace

namespace o2::simsetup
{

VecGeomG4Navigator::VecGeomG4Navigator(VecGeomG4Map const& map, double pushDepth, bool zeroSafety,
                                       VecGeomParallelWorld const* parallelWorld, bool leanLocate)
  : VecGeomG4NavigatorBase(map),
    mPushDepth(pushDepth),
    mZeroSafety(zeroSafety),
    mLeanLocate(leanLocate),
    mParallelWorld(parallelWorld)
{
  mEmptyState.Clear();
}

VecGeomG4Navigator::~VecGeomG4Navigator()
{
  LOG(info) << "VecGeom navigation: zero steps " << mZeroStepCount << ", stuck pushes " << mStuckPushCount
            << ", abandoned " << mAbandonCount << ", negative safeties " << mNegativeSafetyCount
            << ", unmappable touchables " << mUnmappableHistoryCount << ", relocated resumes "
            << mRelocatedResumeCount << ", missing exit normals " << mNoNormalCount << ", crossings restepped "
            << mCrossingRestepCount;
  if (mParallelWorld != nullptr) {
    LOG(info) << "VecGeom parallel world: " << mParallelEntries << " steps ended on a node, " << mParallelRelocated
              << " locates overridden";
  }
  if (mPushRestartCount > 0) {
    LOG(info) << "VecGeom stuck tracks: " << mPushRestartCount << " runs of zero steps restarted after a push";
  }
  LOG(debug) << "VecGeom history: " << mHistoryStepCount << " updated by one level, " << mHistoryRebuildCount
             << " rebuilt";
}

void VecGeomG4Navigator::locateFromWorld(const V3& point)
{
  mCurState.Clear();
  vecgeom::GlobalLocator::LocateGlobalPoint(vecgeom::GeoManager::Instance().GetWorld(), point, mCurState, true);
}

/// The push is set across the face, as a depth, so that a grazing track is moved off the face as
/// surely as one at normal incidence, and it is kept small: TOF has layers 2.4e-8 cm apart, and a
/// fixed push along the direction steps over them. It never goes below a thousand times the rounding
/// of the largest coordinate, which matters far from the origin.
double VecGeomG4Navigator::boundaryPush(const V3& point, const V3& dir)
{
  constexpr double kMaxPush = 1.e-4; // cm along the direction
  const double big = std::max({std::abs(point.x()), std::abs(point.y()), std::abs(point.z())});
  const double rounding = 1.e3 * big * std::numeric_limits<double>::epsilon();

  // The face just crossed: the entered daughter's, or the current volume's own.
  vecgeom::NavigationState const& st = mWouldEnter ? mNextState : mCurState;
  double cosn = 1.;
  mPushNormalValid = false;
  if (!st.IsOutside() && st.Top() != nullptr) {
    vecgeom::Transformation3D m;
    st.TopMatrix(m);
    V3 n;
    st.Top()->GetUnplacedVolume()->Normal(m.Transform(point), n);
    const double c = std::abs(n.Dot(m.TransformDirection(dir)));
    if (c > 0. && n.Mag2() > 0.5) {
      cosn = c;
    }
    if (n.Mag2() > 0.5) {
      mPushNormal = m.InverseTransformDirection(n);
      mPushNormalValid = true;
    }
  }
  return std::max(rounding, std::min(mPushDepth / cosn, kMaxPush));
}

double VecGeomG4Navigator::distanceToCurrentVolume(const V3& point, const V3& dir) const
{
  vecgeom::Transformation3D m;
  mCurState.TopMatrix(m);
  return mCurState.Top()->GetUnplacedVolume()->DistanceToIn(m.Transform(point), m.TransformDirection(dir),
                                                            vecgeom::kInfLength);
}

G4double VecGeomG4Navigator::ComputeStep(const G4ThreeVector& globalPoint, const G4ThreeVector& direction,
                                         const G4double proposedStepLength, G4double& newSafety)
{
  newSafety = 0.;
  mWouldEnter = false;
  mWouldExit = false;

  auto const* top = topOf(mCurState);
  if (top == nullptr) { // the track is outside the world
    return kInfinity;
  }
  // With the lean locate, the geometry setup gives every mother with daughters the BVH navigator.
  auto const* navigator = top->GetLogicalVolume()->GetNavigator();

  // On the point a boundary locate left the track on, the safety is zero; a point seen before
  // reuses its safety. Otherwise the navigator computes it with the step.
  bool calcSafety = !mZeroSafety && !(mLocatedOnBoundary && samePoint(globalPoint, mLastLocatedPoint));
  if (calcSafety && samePoint(globalPoint, mSafetyOrig) && mLastSafety < mLastSafetyLimit) {
    calcSafety = false;
    newSafety = mLastSafety;
  }

  // The step is computed on a copy. The state stays as the locate left it for every call until the
  // next locate, which is what the field propagator relies on when it calls this from trial points
  // along the curve. The volume the last crossing left is blocked in the first call only, and only
  // while the direction points away from it; a track turning back into it must see its boundary.
  mStepState = mCurState;
  bool blockExited = false;
  bool leanExitPending = false; // a parallel world node left by the lean locate is blocked by the same rule
  if (mExitBlockPending && mLeanLocate) {
    leanExitPending = samePoint(globalPoint, mLastLocatedPoint);
    mExitBlockPending = false;
  } else if (mExitBlockPending) {
    const bool block = samePoint(globalPoint, mLastLocatedPoint) &&
                       (mExitNormalFromPush ? directionLeaves(mPushNormal, toDir(direction))
                                            : directionLeaves(mExitedState, toVG(globalPoint), toDir(direction)));
    if (!block) {
      mStepState.SetLastExited(mEmptyState.GetLastExitedState());
    }
    blockExited = block;
    clearLastExited();
  }
  const double limit = std::min(proposedStepLength * kG4ToVG, static_cast<double>(vecgeom::kInfLength));
  double safety = 0.;
  double vgStep = navigator->ComputeStepAndSafety(toVG(globalPoint), toDir(direction), limit, mStepState, calcSafety,
                                                  safety, true);
  // Under a field a step can end a little short of the face it crosses. The volume the lean locate found from the
  // pushed point then does not hold the point and VecGeom gives a zero step out of it. If the direction reaches the
  // volume just ahead, that exit is spurious: step from where the direction enters it.
  if (vgStep < 0.05 * kCarTolerance * kG4ToVG && mLeanLocate && samePoint(globalPoint, mPushedFrom) &&
      mStepState.GetCurrentLevel() <= mCurState.GetCurrentLevel()) {
    const V3 p = toVG(globalPoint), dir = toDir(direction);
    const double toFace = distanceToCurrentVolume(p, dir);
    if (toFace >= 0. && toFace < std::min(kMaxFaceShortfall, limit)) {
      mPathScratch = mStepState;
      mStepState = mCurState;
      double unused = 0.;
      const double across =
        navigator->ComputeStepAndSafety(p + toFace * dir, dir, limit - toFace, mStepState, false, unused, true);
      if (across > 0.) {
        vgStep = toFace + across;
        ++mCrossingRestepCount;
      } else {
        mStepState = mPathScratch;
      }
    }
  }
  // Outside the parallel world its nodes limit the step and the safety like daughters of every volume;
  // inside a node they are not seen, as in TGeo. A node at the distance of the main boundary is left to
  // the main hierarchy, which is safe because the locate descends from what was entered and then asks the
  // parallel world again. The nodes just left are blocked by the rule of the volume just left.
  int parallelHit = -1;
  if (mParallelWorld != nullptr && !mInParallelNode) {
    const V3 p = toVG(globalPoint);
    double pwStep = std::min(std::max(vgStep, 0.), limit);
    parallelHit = mParallelWorld->distanceToIn(p, toDir(direction), pwStep, [&](int node) {
      if (leanExitPending) {
        return mParallelWorld->isInNode(node, mExitedState) && directionLeaves(mExitedState, p, toDir(direction));
      }
      return blockExited && mParallelWorld->isInNode(node, mExitedState);
    });
    if (parallelHit >= 0) {
      vgStep = pwStep;
      ++mParallelEntries;
    }
    if (calcSafety && safety > 0.) {
      safety = mParallelWorld->safetyToIn(p, safety);
    }
  }
  if (calcSafety) {
    if (safety < 0.) {
      ++mNegativeSafetyCount;
      safety = 0.;
    }
    newSafety = safety * kVGToG4;
    mSafetyOrig = globalPoint;
    mLastSafety = newSafety;
    mLastSafetyLimit = kInfinity;
  }
  const bool boundaryLimited = vgStep < limit;
  G4double step = std::max(vgStep, 0.) * kVGToG4;
  const bool entering = parallelHit >= 0 || mStepState.GetCurrentLevel() > mCurState.GetCurrentLevel();

  // A track that is not moving, with G4Navigator's thresholds: after ten zero steps the step is
  // lengthened, after twenty-five the event is aborted.
  if (step < 0.05 * kCarTolerance) {
    ++mZeroStepCount;
    // A push that took the track off its face and into a volume this run of zero steps did not alternate
    // between starts a new run there, with its own chords and momentum. Bounded until the next finite step.
    if (mPushPending && mPushRestarts < kMaxPushRestarts &&
        (globalPoint - mPushOrigin).mag2() >= 0.25 * mPushLength * mPushLength && !inZeroRun(mCurState)) {
      mNzeroSteps = 0;
      mZeroLinearSeen = false;
      mZeroRunSize = 0;
      ++mPushRestarts;
      ++mPushRestartCount;
    }
    mPushPending = false;
    // Without a field Geant4 asks along the momentum it located the track with, and takes a lengthened step.
    // The field propagator asks along chords and takes a step longer than its chord for a miss.
    const bool linear = (direction - mLastLocatedDir).mag2() < 1.e-18;
    mZeroLinearSeen = mZeroLinearSeen || linear;
    // The volumes the run alternates between, recorded only when it gets near the threshold.
    if (++mNzeroSteps >= kRecordZeroRun && mZeroRunSize < 2 && !inZeroRun(mCurState)) {
      mZeroRun[mZeroRunSize++] = mCurState;
    }
    if (mNzeroSteps >= kActionThresholdNoZeroSteps) {
      // A track going back and forth over a face between a medium with a field and one without is tangent
      // to the face: the chord crosses it one way and the momentum the other way. The crossing along the
      // chord is left at zero length, so that it takes place, and the step along the momentum is lengthened.
      if (linear || !mZeroLinearSeen) {
        ++mStuckPushCount;
        // The push grows fourfold per try from 100 kCarTolerance, capped below the thinnest layers (15 um).
        constexpr double kMaxStuckPush = 10. * CLHEP::um;
        const int tries = mNzeroSteps - kActionThresholdNoZeroSteps;
        const double push = std::min(100. * kCarTolerance * std::pow(4., tries), kMaxStuckPush);
        step += push;
        mPushPending = true;
        mPushOrigin = globalPoint;
        mPushLength = push;
      }
      if (mNzeroSteps >= kAbandonThresholdNoZeroSteps) {
        ++mAbandonCount;
        std::ostringstream msg;
        msg << "Track stuck or not moving: " << mNzeroSteps << " zero steps in " << top->GetLabel() << " at ("
            << globalPoint.x() << ", " << globalPoint.y() << ", " << globalPoint.z() << ") mm. Event aborted, as "
            << "G4Navigator does.";
        resetZeroSteps();
        G4Exception("VecGeomG4Navigator::ComputeStep()", "GeomNav0003", EventMustBeAborted, msg.str().c_str());
      }
    }
  } else {
    resetZeroSteps();
  }

  if (boundaryLimited) {
    mWouldEnter = entering;
    mWouldExit = !entering;
    mNextPoint = globalPoint + step * direction;
    mNextDir = toDir(direction);
    if (entering) {
      // A parallel world node is entered from anywhere in the hierarchy, not only from its mother.
      mNextState = parallelHit >= 0 ? mParallelWorld->state(parallelHit) : mStepState;
    }
    // The surface this step ends on, for the exit normal: the entered daughter's or our own.
    mNormalState = entering ? mNextState : mCurState;
    mNormalEnter = entering;
    mNormalPoint = mNextPoint;
    mNormalValid = true;
  } else {
    step = kInfinity;
    mNormalValid = false;
  }
  return step;
}

/// Geant4's rule for a point on several coincident faces: go up past every volume the point is on
/// the surface of and heading out of, then look down again from there, never back into the volume
/// just left, which stays blocked for the next step. Bounded, because popping and descending can
/// meet another flush face. It never pops to or above minLevel: a daughter the step entered stays
/// entered, as the step decided. Nor does it descend back into `avoid`, the volume the crossing
/// exited. Both guard the decision of the step against a locate direction that disagrees with it
/// about the side of the face.
void VecGeomG4Navigator::leaveFlushVolumes(const V3& point, const V3& dir, int minLevel,
                                           vecgeom::NavigationState const* avoid)
{
  for (int round = 0; round < 4; ++round) {
    vecgeom::VPlacedVolume const* left = nullptr;
    while (topOf(mCurState) != nullptr && static_cast<int>(mCurState.GetCurrentLevel()) > minLevel) {
      vecgeom::Transformation3D m;
      mCurState.TopMatrix(m);
      if (mCurState.Top()->GetUnplacedVolume()->DistanceToOut(m.Transform(point), m.TransformDirection(dir)) > 0.) {
        break;
      }
      left = mCurState.Top();
      mCurState.SetLastExited();
      setExited(mCurState, false);
      if (mCurState.GetCurrentLevel() <= 1) {
        mCurState.Clear(); // nothing to travel in even in the world: the track left it
        return;
      }
      mCurState.Pop();
    }
    if (left == nullptr) {
      return;
    }
    auto const* mother = mCurState.Top();
    vecgeom::Transformation3D m;
    mCurState.TopMatrix(m);
    const auto level = mCurState.GetCurrentLevel();
    const auto blocked = mCurState.GetLastExitedState();
    mCurState.Pop();
    vecgeom::GlobalLocator::LocateGlobalPointExclVolume(mother, left, m.Transform(point), mCurState, false);
    mCurState.SetLastExited(blocked);
    if (mCurState.GetCurrentLevel() == level) {
      return; // no daughter holds the point
    }
    if (avoid != nullptr && mCurState.GetCurrentLevel() > level) {
      // Undo a descent into the volume the crossing exited. It is told by its whole path: the same
      // placement also sits in every other copy of its mother, where the track may well go.
      const int exited = avoid->GetCurrentLevel();
      bool back = static_cast<int>(mCurState.GetCurrentLevel()) >= exited;
      for (int l = exited - 1; back && l > 0; --l) {
        back = mCurState.At(l) == avoid->At(l);
      }
      if (back) {
        while (mCurState.GetCurrentLevel() > level) {
          mCurState.Pop();
        }
        return;
      }
    }
  }
}

/// Geant4's two flags describe the transition, not a change of depth: a track leaving one volume
/// straight into a touching sibling has both exited and entered. Everything below the common prefix
/// of the old path (mReloScratch) was left, everything below it on the new path entered.
void VecGeomG4Navigator::updateCrossingFlags(bool entering)
{
  const int preLevel = mReloScratch.IsOutside() ? 0 : static_cast<int>(mReloScratch.GetCurrentLevel());
  const int curLevel = mCurState.IsOutside() ? 0 : static_cast<int>(mCurState.GetCurrentLevel());
  mPathScratch = mReloScratch;
  mStepState = mCurState;
  int la = preLevel, lb = curLevel;
  while (la > lb) {
    mPathScratch.Pop();
    --la;
  }
  while (lb > la) {
    mStepState.Pop();
    --lb;
  }
  while (la > 0 && !mPathScratch.HasSamePathAsOther(mStepState)) {
    mPathScratch.Pop();
    mStepState.Pop();
    --la;
  }
  fExitedMother = !entering || la < preLevel;
  fEnteredDaughter = entering || la < curLevel;
}

G4VPhysicalVolume* VecGeomG4Navigator::LocateGlobalPointAndSetup(const G4ThreeVector& point,
                                                                 const G4ThreeVector* direction,
                                                                 const G4bool relativeSearch, const G4bool)
{
  // A boundary is being crossed when Geant4 says the last step was limited by the geometry (or the
  // point is where the last ComputeStep put the boundary) and that step found one.
  const bool onBoundary = relativeSearch && (fWasLimitedByGeometry || samePoint(point, mNextPoint));
  const bool crossing = onBoundary && (mWouldEnter || mWouldExit) && direction != nullptr;
  const bool entering = crossing && mWouldEnter;
  const V3 p = toVG(point);
  // A crossing is located along the direction of the step that found the boundary. The direction given
  // here is the one after the step, which multiple scattering can have turned back into the volume left;
  // the track then belongs to what lies behind the face, as G4Navigator does, not to the mother of the two.
  const V3 dir = crossing ? mNextDir : (direction != nullptr ? toDir(*direction) : V3(0., 0., 0.));
  const double push = (onBoundary && direction != nullptr) ? (mLeanLocate ? kLeanPush : boundaryPush(p, dir)) : 0.;
  const V3 q = p + push * dir;

  fWasLimitedByGeometry = false;
  fEnteredDaughter = false;
  fExitedMother = false;
  mLocatedOnBoundary = false;
  mLastLocatedPoint = point;
  mLastLocatedDir = direction != nullptr ? *direction : G4ThreeVector(0., 0., 0.);
  // Kept by a locate within the volume, which the field propagator makes at this point before its chords.
  mPushedFrom = push > 0. ? point : kNoPoint;
  mSafetyOrig = kNoPoint;
  clearLastExited();

  if (!relativeSearch) {
    resetZeroSteps(); // a new track: nothing of the previous one applies
    if (mLeanLocate && !o2::base::GeometryManager::vecGeomSmallMothersUseBvh()) {
      LOG(fatal) << "The lean locate needs GeometryManager::setVecGeomBvhForSmallMothers(true)";
    }
    locateFromWorld(p);
  } else if (topOf(mCurState) == nullptr) {
    locateFromWorld(p);
  } else if (entering) {
    // Into the daughter the step hit, then down inside it.
    mReloScratch = mCurState;
    mCurState = mNextState;
    // mNextState is a copy of the step state and can still carry the block of the volume the previous
    // crossing left, which was meant for the first step after that exit only.
    mCurState.SetLastExited(mEmptyState.GetLastExitedState());
    descendInto(mCurState, q);
    mLocatedOnBoundary = true;
  } else if (crossing) {
    // Out of the current volume: up until the point is contained, then down, never back into the
    // volume just left; that volume is blocked at zero distance in the next ComputeStep while the
    // direction points away from it, as G4Navigator's fBlockedPhysicalVolume.
    mReloScratch = mCurState;
    if (mCurState.GetCurrentLevel() <= 1) {
      mCurState.Clear(); // left the world
    } else if (mLeanLocate) {
      // The volume left is popped whatever the point; ten nanometres past the face, containment pops
      // every flush mother too. The next step refuses the volume left by the BVH navigator's rule.
      vecgeom::Transformation3D m;
      mCurState.TopMatrix(m);
      vecgeom::GlobalLocator::RelocatePointFromPathForceDifferent(m.Transform(q), mCurState);
      if (topOf(mCurState) == nullptr) {
        mCurState.Clear();
      }
      if (mParallelWorld != nullptr) {
        setExited(mReloScratch, false);
      }
    } else {
      vecgeom::Transformation3D m;
      mCurState.TopMatrix(m);
      vecgeom::GlobalLocator::RelocatePointFromPathForceDifferent(m.Transform(q), mCurState);
      // As G4Navigator, block the volume left that is a daughter of the deepest volume both paths share.
      int shared = 0;
      while (!mCurState.IsOutside() && shared + 1 < static_cast<int>(mCurState.GetCurrentLevel()) &&
             shared + 1 < static_cast<int>(mReloScratch.GetCurrentLevel()) &&
             mCurState.At(shared + 1) == mReloScratch.At(shared + 1)) {
        ++shared;
      }
      mPathScratch = mReloScratch;
      while (static_cast<int>(mPathScratch.GetCurrentLevel()) > shared + 2) {
        mPathScratch.Pop();
      }
      mPathScratch.SetLastExited();
      mCurState.SetLastExited(mPathScratch.GetLastExitedState());
      setExited(mReloScratch, true);
    }
    mLocatedOnBoundary = true;
  } else {
    // Anywhere else: from the current path, up until contained, then down.
    vecgeom::Transformation3D m;
    mCurState.TopMatrix(m);
    vecgeom::GlobalLocator::RelocatePointFromPath(m.Transform(q), mCurState);
    if (topOf(mCurState) == nullptr) {
      locateFromWorld(p);
    }
    mLocatedOnBoundary = onBoundary;
  }
  if (crossing && !mLeanLocate) {
    leaveFlushVolumes(q, dir, entering ? static_cast<int>(mNextState.GetCurrentLevel()) : 0,
                      entering || topOf(mReloScratch) == nullptr ? nullptr : &mReloScratch);
  }
  if (mParallelWorld != nullptr) {
    applyParallelWorld(q, crossing && !entering);
  }
  if (crossing) {
    updateCrossingFlags(entering);
  }
  mWouldEnter = false;
  mWouldExit = false;
  return updateHistory(mCurState);
}

/// TGeo's rule: the node added first among those holding the point is where the track is. The
/// locate then goes on into the node's daughters, which TGeo leaves out; with sensors and metal
/// layers added before their chips, as ITS does, the result is the same.
bool VecGeomG4Navigator::applyParallelWorld(const V3& point, bool exiting)
{
  mInParallelNode = false;
  if (topOf(mCurState) == nullptr || !mParallelWorld->nearNodes(point)) {
    return false;
  }
  // The pushed point can still be within the tolerance of a node the step just left.
  const int node = mParallelWorld->findNode(point, [&](int k) {
    return exiting && mParallelWorld->isInNode(k, mReloScratch) && !mParallelWorld->isInNode(k, mCurState);
  });
  if (node < 0) {
    // No node holds the point, but the main hierarchy may have put the track in one within its tolerance.
    mInParallelNode = mParallelWorld->isInAnyNode(mCurState);
    return false;
  }
  mInParallelNode = true;
  if (mParallelWorld->isInNode(node, mCurState)) {
    return false;
  }
  mCurState = mParallelWorld->state(node);
  descendInto(mCurState, point);
  clearLastExited(); // the volume left is no daughter of this branch
  ++mParallelRelocated;
  return true;
}

void VecGeomG4Navigator::descendInto(vecgeom::NavigationState& state, const V3& point)
{
  auto const* placed = state.Top();
  state.Pop();
  vecgeom::Transformation3D m;
  state.TopMatrix(m);
  vecgeom::GlobalLocator::LocateGlobalPoint(placed, placed->GetTransformation()->Transform(m.Transform(point)), state,
                                            false);
}

G4VPhysicalVolume* VecGeomG4Navigator::ResetHierarchyAndLocate(const G4ThreeVector& point,
                                                               const G4ThreeVector& direction,
                                                               const G4TouchableHistory& history)
{
  // A track resumes from a stored touchable, usually a secondary starting where its parent's step
  // ended. The touchable names its volume; it is kept unless it does not hold the point.
  fWasLimitedByGeometry = false;
  fEnteredDaughter = false;
  fExitedMother = false;
  mWouldEnter = false;
  mWouldExit = false;
  mLocatedOnBoundary = false;
  mLastLocatedPoint = point;
  mLastLocatedDir = direction;
  mPushedFrom = kNoPoint;
  mSafetyOrig = kNoPoint;
  resetZeroSteps();
  fHistory = *history.GetHistory();
  const V3 p = toVG(point);
  bool kept = false;
  if (stateFromHistory(mCurState)) {
    vecgeom::Transformation3D m;
    mCurState.TopMatrix(m);
    if (mCurState.Top()->GetUnplacedVolume()->Contains(m.Transform(p))) {
      kept = true;
    } else {
      ++mRelocatedResumeCount;
      vecgeom::GlobalLocator::RelocatePointFromPath(m.Transform(p), mCurState);
      if (topOf(mCurState) == nullptr) {
        locateFromWorld(p);
      }
    }
  } else {
    if (++mUnmappableHistoryCount <= 10) {
      LOG(warning) << "VecGeom navigation: a touchable matches no VecGeom path; locating from the world";
    }
    locateFromWorld(p);
  }
  clearLastExited();
  if (mParallelWorld != nullptr) {
    // A node holding the point has priority over the touchable too, as in TGeo's search on a resume.
    kept = !applyParallelWorld(p, false) && kept;
  }
  if (kept) {
    // The touchable's history is the path of the state: keep it rather than rebuild it.
    keepTouchableHistory(mCurState);
    return fHistory.GetTopVolume();
  }
  invalidateHistory();
  return updateHistory(mCurState);
}

void VecGeomG4Navigator::LocateGlobalPointWithinVolume(const G4ThreeVector& position)
{
  // The caller guarantees the point is in the current volume, so the state stays; only what
  // described the last crossing is dropped, as in G4Navigator.
  mLastLocatedPoint = position;
  mLocatedOnBoundary = false;
  mWouldEnter = false;
  mWouldExit = false;
  fEnteredDaughter = false;
  fExitedMother = false;
  clearLastExited();
}

G4double VecGeomG4Navigator::ComputeSafety(const G4ThreeVector& globalPoint, const G4double proposedMaxLength,
                                           const G4bool)
{
  if (mZeroSafety) {
    return 0.;
  }
  if (mLocatedOnBoundary && samePoint(globalPoint, mLastLocatedPoint)) {
    return 0.;
  }
  if ((mWouldEnter || mWouldExit) && samePoint(globalPoint, mNextPoint)) {
    return 0.;
  }
  if (samePoint(globalPoint, mSafetyOrig) && (mLastSafety < mLastSafetyLimit || mLastSafety >= proposedMaxLength)) {
    return mLastSafety;
  }
  if (topOf(mCurState) == nullptr) {
    return 0.;
  }
  // Every point closer to the last safety origin than its safety is in the same volume, so s0 - d is a
  // valid safety there; it is used when it covers the caller's bound. Every locate drops the cache.
  const double rest = mLastSafety - std::sqrt(globalPoint.diff2(mSafetyOrig));
  if (rest >= proposedMaxLength) {
    return rest;
  }
  double safety = boundedSafety(mCurState, globalPoint, proposedMaxLength);
  if (mParallelWorld != nullptr && !mInParallelNode && safety > 0.) {
    // Up to the full safety, so that a node farther away leaves it as it is without the parallel world.
    safety = mParallelWorld->safetyToIn(toVG(globalPoint), safety * kG4ToVG) * kVGToG4;
  }
  if (safety < 0.) {
    ++mNegativeSafetyCount;
    safety = 0.;
  }
  mSafetyOrig = globalPoint;
  mLastSafety = safety;
  mLastSafetyLimit = proposedMaxLength;
  return mLastSafety;
}

/// The normal of the surface the last ComputeStep ended on, in global coordinates, with Geant4's
/// convention: out of the volume being left, or into the daughter being entered. The field
/// propagator's intersection locator compares it with the momentum to see whether a curved track
/// turns back through the surface, so the sign is the geometric one, not the direction of travel.
/// VecGeom's Normal() also reports whether the point was on the surface; Geant4 hands back points a
/// few nanometres off the face, so only a degenerate vector is refused.
bool VecGeomG4Navigator::computeExitNormal(const G4ThreeVector& point, V3& globalNormal) const
{
  if (!mNormalValid || topOf(mNormalState) == nullptr) {
    return false;
  }
  vecgeom::Transformation3D m;
  mNormalState.TopMatrix(m);
  V3 localNormal(0., 0., 0.);
  mNormalState.Top()->GetUnplacedVolume()->Normal(m.Transform(toVG(point)), localNormal);
  globalNormal = m.InverseTransformDirection(localNormal);
  const double mag = globalNormal.Mag();
  if (!(mag > 0.5)) {
    return false;
  }
  globalNormal /= mag;
  if (mNormalEnter) {
    globalNormal = -globalNormal;
  }
  return true;
}

G4ThreeVector VecGeomG4Navigator::GetLocalExitNormal(G4bool* valid)
{
  V3 n;
  if (!computeExitNormal(mNormalPoint, n) || topOf(mCurState) == nullptr) {
    ++mNoNormalCount;
    if (valid != nullptr) {
      *valid = false;
    }
    return G4ThreeVector();
  }
  vecgeom::Transformation3D m;
  mCurState.TopMatrix(m);
  const auto local = m.TransformDirection(n);
  if (valid != nullptr) {
    *valid = true;
  }
  return G4ThreeVector(local[0], local[1], local[2]);
}

G4ThreeVector VecGeomG4Navigator::GetGlobalExitNormal(const G4ThreeVector& point, G4bool* valid)
{
  V3 n;
  if (!computeExitNormal(point, n)) {
    ++mNoNormalCount;
    if (valid != nullptr) {
      *valid = false;
    }
    return G4ThreeVector();
  }
  if (valid != nullptr) {
    *valid = true;
  }
  return G4ThreeVector(n[0], n[1], n[2]);
}

} // namespace o2::simsetup

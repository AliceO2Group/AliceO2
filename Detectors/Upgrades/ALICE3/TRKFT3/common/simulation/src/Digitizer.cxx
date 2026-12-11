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

/// \file Digitizer.cxx

#include "DataFormatsTRKFT3/Digit.h"
#include "TRKBase/SegmentationChip.h"
#include "TRKBase/Specs.h"
#include "TRKFT3Simulation/Digitizer.h"
#include "DetectorsRaw/HBFUtils.h"

#include <TRandom.h>
// #include <climits>
#include <vector>
#include <iostream>
#include <numeric>
#include <ranges>
#include <fairlogger/Logger.h> // for LOG
#include <algorithm>
#include <cmath>
#include <iterator>
#include <unordered_map>

using o2::trkft3::Digit;
using o2::trkft3::Hit;
using Segmentation = o2::trk::SegmentationChip;

using namespace o2::trkft3;
using namespace o2::itsmft;
// using namespace o2::base;
//_______________________________________________________________________
template <int DetID>
void Digitizer<DetID>::init()
{
  LOG(info) << "Initializing digitizer";
  if constexpr (DetID == o2::detectors::DetID::TRK) {
    Segmentation::Print(); // the VD segmentation needs the number of petals, set when the TRK geometry is built
  }
  mNumberOfChips = mGeometry->getNumberOfChips();
  mChips.resize(mNumberOfChips); /// temporary, to not make it crash
  mFiringsNextROF.resize(mNumberOfChips);
  for (int i = mNumberOfChips; i--;) {
    mChips[i].setChipIndex(i);
    if (mNoiseMap) {
      mChips[i].setNoiseMap(mNoiseMap);
    }
    if (mDeadChanMap) {
      mChips[i].disable(mDeadChanMap->isFullChipMasked(i));
      mChips[i].setDeadChanMap(mDeadChanMap);
    }
  }

  // setting the correct response function (for the moment, for both VD and MLOT the same response function is used)
  mChipSimResp = mParams.getResponse();
  mChipSimRespVD = mChipSimResp;   /// for the moment considering the same response
  mChipSimRespMLOT = mChipSimResp; /// for the moment considering the same response

  /// setting scale factors to adapt to the APTS response function (adjusting pitch and Y shift)
  // TODO: adjust Y shift when the geometry is improved
  LOG(info) << " Depth max VD: " << mChipSimRespVD->getDepthMax();
  LOG(info) << " Depth min VD: " << mChipSimRespVD->getDepthMin();

  LOG(info) << " Depth max MLOT: " << mChipSimRespMLOT->getDepthMax();
  LOG(info) << " Depth min MLOT: " << mChipSimRespMLOT->getDepthMin();

  float thicknessVD = 0.0095;                                            // cm --- hardcoded based on geometry currently present
  float thicknessMLOT = o2::trk::SegmentationChip::SiliconThicknessMLOT; // 0.01 cm = 100 um --- based on geometry currently present

  LOG(info) << "Using response name: " << mRespName;
  mSimRespOrientation = false;

  if (mRespName == "APTS") { // default
    mSimRespVDScaleX = o2::trk::constants::apts::pitchX / o2::trk::SegmentationChip::PitchRowVD;
    mSimRespVDScaleZ = o2::trk::constants::apts::pitchZ / o2::trk::SegmentationChip::PitchColVD;
    mSimRespVDShift = mChipSimRespVD->getDepthMax(); // the curved, rescaled, sensors have a width from 0 to -45. Must add ~10 um (= max depth) to match the APTS response.
    mSimRespMLOTScaleX = o2::trk::constants::apts::pitchX / o2::trk::SegmentationChip::PitchRowMLOT;
    mSimRespMLOTScaleZ = o2::trk::constants::apts::pitchZ / o2::trk::SegmentationChip::PitchColMLOT;
    mSimRespOrientation = true; /// APTS response function is flipped along x wrt the ones of ALPIDE and ALICE3
  } else if (mRespName == "ALICE3") {
    mSimRespVDScaleX = o2::trk::constants::alice3resp::pitchX / o2::trk::SegmentationChip::PitchRowVD;
    mSimRespVDScaleZ = o2::trk::constants::alice3resp::pitchZ / o2::trk::SegmentationChip::PitchColVD;
    mSimRespVDShift = mChipSimRespVD->getDepthMax(); // the curved, rescaled, sensors have a width from 0 to -95 um. Must align the start of epi layer with the response function.
    mSimRespMLOTScaleX = o2::trk::constants::alice3resp::pitchX / o2::trk::SegmentationChip::PitchRowMLOT;
    mSimRespMLOTScaleZ = o2::trk::constants::alice3resp::pitchZ / o2::trk::SegmentationChip::PitchColMLOT;
  } else {
    LOG(fatal) << "Unknown response name: " << mRespName;
  }

  mSimRespMLOTShift = mChipSimRespMLOT->getDepthMax() - thicknessMLOT / 2.f; // the shift should be done considering the rescaling done to adapt to the wrong silicon thickness. TODO: remove the scaling factor for the depth when the silicon thickness match the simulated response

  LOGP(info, "{} Digitizer is initialised.", o2::detectors::DetID::getName(DetID));
  mParams.print();
  LOGP(info, "VD shift = {}  ; ML/OT shift = {} = {} - {}", mSimRespVDShift, mSimRespMLOTShift, mChipSimRespMLOT->getDepthMax(), thicknessMLOT / 2.f);
  LOGP(info, "VD pixel scale on x = {} ; z = {}", mSimRespVDScaleX, mSimRespVDScaleZ);
  LOGP(info, "ML/OT pixel scale on x = {} ; z = {}", mSimRespMLOTScaleX, mSimRespMLOTScaleZ);
  LOGP(info, "Response orientation: {}", mSimRespOrientation ? "flipped" : "normal");

  mIRFirstSampledTF = o2::raw::HBFUtils::Instance().getFirstSampledTFIR();
}

template <int DetID>
const o2::trkft3::ChipSimResponse* Digitizer<DetID>::getChipResponse(int chipID)
{
  if (mGeometry->getSubDetID(chipID) == 0) { /// VD
    return mChipSimRespVD;
  }

  else if (mGeometry->getSubDetID(chipID) == 1 || mGeometry->getSubDetID(chipID) == 2) { /// ML/OT
    return mChipSimRespMLOT;
  }
  return nullptr;
};

//_______________________________________________________________________
template <int DetID>
void Digitizer<DetID>::process(const std::vector<Hit>* hits, int evID, int srcID, int layer)
{
  // digitize single event, the time must have been set beforehand

  LOG(debug) << " Digitizing " << mGeometry->getName() << " (ID: " << mGeometry->getDetID()
             << ") hits of event " << evID << " from source " << srcID
             << " at time " << mEventTime.getTimeNS() << " ROFrame = " << mNewROFrame
             << " Min/Max ROFrames " << mROFrameMin << "/" << mROFrameMax << " layer " << layer;

  // std::cout << "Printing segmentation info: " << std::endl;
  // SegmentationChip::Print();

  // is there something to flush ?
  if (mNewROFrame > mROFrameMin) {
    fillOutputContainer(mNewROFrame - 1, layer); // flush out all frames preceding the new one
  }

  int nHits = hits->size();
  std::vector<int> hitIdx(nHits);
  std::iota(std::begin(hitIdx), std::end(hitIdx), 0);
  // sort hits to improve memory access
  std::sort(hitIdx.begin(), hitIdx.end(),
            [hits](auto lhs, auto rhs) {
              return (*hits)[lhs].GetDetectorID() < (*hits)[rhs].GetDetectorID();
            });
  LOG(debug) << "Processing " << nHits << " hits";
  std::vector<float> respMatrix; // the hits' charge response, reused from hit to hit within the event
  for (int i : hitIdx | std::views::filter([&](int idx) {
                 if (layer < 0) {
                   return true;
                 }
                 return getROFLayer((*hits)[idx].GetDetectorID()) == layer;
               })) {
    processHit((*hits)[i], mROFrameMax, evID, srcID, layer, respMatrix);
  }
}

//_______________________________________________________________________
template <int DetID>
void Digitizer<DetID>::setEventTime(const o2::InteractionTimeRecord& irt, int layer)
{
  LOG(debug) << "Setting event time to " << irt.getTimeNS() << " ns after orbit 0 bc 0";
  // assign event time in ns
  mEventTime = irt;
  // RO frame corresponding to provided time
  mCollisionTimeWrtROF = mEventTime.timeInBCNS; // in triggered mode the ROF starts at BC (is there a delay?)
  auto nbc = mEventTime.differenceInBC(mIRFirstSampledTF);

  if (mCollisionTimeWrtROF < 0 && nbc > 0) {
    // move to the ROF it actually belongs to and account this in the time offset wrt updated reference BC
    nbc--;
    mCollisionTimeWrtROF += o2::constants::lhc::LHCBunchSpacingNS;
  }

  mROFsWrtFirstRO = std::floor(float(nbc) / mParams.getROFrameLengthInBC(layer));
  if (nbc < 0) {
    mNewROFrame = 0;
  } else {
    mNewROFrame = nbc / mParams.getROFrameLengthInBC(layer);
  }

  LOG(debug) << " NewROFrame " << mNewROFrame << " nbc " << nbc << " ROFsWrtFirstRO " << mROFsWrtFirstRO;

  // in continuous mode depends on starts of periodic readout frame
  mCollisionTimeWrtROF += (nbc % mParams.getROFrameLengthInBC(layer)) * o2::constants::lhc::LHCBunchSpacingNS;

  if (mNewROFrame < mROFrameMin) {
    LOG(error) << "New ROFrame " << mNewROFrame << " (" << irt << ") precedes currently cashed " << mROFrameMin;
    throw std::runtime_error("deduced ROFrame precedes already processed one");
  }

  if (mROFrameMax < mNewROFrame) {
    mROFrameMax = mNewROFrame - 1; // all frames up to this are finished
  }
}

//_______________________________________________________________________
template <int DetID>
void Digitizer<DetID>::fillOutputContainer(uint32_t frameLast, int layer)
{
  const bool finalFlush = (frameLast == 0xffffffff);

  // // fill output with digits from min.cached up to requested frame, generating the noise beforehand
  if (frameLast > mROFrameMax) {
    frameLast = mROFrameMax;
  }
  // // make sure all buffers for extra digits are created up to the maxFrame
  getExtraDigBuffer(mROFrameMax);
  LOG(debug) << "Filling " << mGeometry->getName() << " digits output for RO frames " << mROFrameMin << ":"
             << frameLast;

  o2::trkft3::ROFRecord rcROF; /// using temporarly trkft3::ROFRecord

  std::vector<o2::trkft3::PreDigitContribution> contribs; // contributions to a pixel in a ROF, reused
  // events acknowledged after the end of the last ROF, still waiting to be written
  auto hasQueued = [&]() {
    for (const auto& chip : mChips) {
      if (!mFiringsNextROF[chip.getChipIndex()].empty() && (layer < 0 || getROFLayer(chip.getChipIndex()) == layer)) {
        return true;
      }
    }
    return false;
  };
  // we have to write chips in RO increasing order, therefore have to loop over the frames here.
  // At the final flush, extra "drain" ROFs after the last one with signal write the queued events (no noise)
  for (; mROFrameMin <= frameLast || (finalFlush && hasQueued()); mROFrameMin++) {
    const bool drain = mROFrameMin > frameLast;
    if (drain) {
      getExtraDigBuffer(mROFrameMin); // make sure a buffer for extra digits exists for this ROF
    }
    rcROF.setROFrame(mROFrameMin);
    rcROF.setFirstEntry(mDigits->size()); // start of current ROF in digits

    auto& extra = *(mExtraBuff.front().get());
    for (auto& chip : mChips) {
      if (chip.isDisabled() || (layer >= 0 && getROFLayer(chip.getChipIndex()) != layer)) {
        continue;
      }
      if (!drain) { // no noise in the drain ROFs: only the queued events are written there
        chip.addNoise(mROFrameMin, &mParams, mGeometry->getSubDetID(chip.getChipIndex()), mGeometry->getLayer(chip.getChipIndex()), mParams.getROFrameLength(getROFLayer(chip.getChipIndex())), extra);
      }
      const double rofLength = mParams.getROFrameLength(getROFLayer(chip.getChipIndex())); // ns
      const double rofStart = mROFrameMin * rofLength;                                     // absolute start time of the ROF (ns)
      auto& states = chip.getPixelStates();
      // write the digits waiting for this ROF and drop the states of the signals already over
      for (auto it = states.begin(); it != states.end();) {
        auto& st = it->second;
        if (st.pending && st.pendingROF == mROFrameMin) {
          const uint16_t row = it->first & 0xffff, col = it->first >> 16; // inverse of getPixelKey
          addFiring(row, col, st.pendingCharge, st.pendingToA, st);
          st.pending = false;
        }
        if (!st.pending && st.tEnd <= rofStart) {
          it = states.erase(it);
        } else {
          ++it;
        }
      }
      auto& buffer = chip.getPreDigits();
      if (buffer.empty()) {
        processPixelMacros(chip, layer); // the pending leading edges collected above
        continue;
      }
      const int thr = mParams.getChargeThreshold();
      const auto& signal = mParams.getAlmiraSignal();

      auto itBeg = buffer.begin();
      auto iter = itBeg;
      ULong64_t maxKey = chip.getOrderingKey(mROFrameMin + 1, 0, 0) - 1; // fetch pre-digits with key below that
      for (; iter != buffer.end(); ++iter) {
        if (iter->first > maxKey) {
          break; // is the digit ROFrame from the key > the max requested frame
        }
        auto& preDig = iter->second; // preDigit

        // collect the contributions to the pixel in this ROF and sort them in time
        contribs.clear();
        contribs.push_back(preDig.contrib);
        for (int nxt = preDig.contrib.next; nxt >= 0; nxt = extra[nxt].next) {
          contribs.push_back(extra[nxt]);
        }
        std::sort(contribs.begin(), contribs.end(), [](const auto& a, const auto& b) { return a.toa < b.toa; });

        // process them in time order together with the state of the pixel signal
        auto& state = states[chip.getPixelKey(preDig.row, preDig.col)]; // created if not existing
        for (const auto& c : contribs) {
          const double t = rofStart + c.toa; // absolute arrival time
          if (t >= state.tEnd) {             // previous signal over (or no signal): a new signal starts
            state.tStart = t;
            state.charge = 0;
            state.labels.clear();
          }
          const int qPrev = state.charge;
          state.charge += c.charge;
          state.tEnd = state.tStart + signal.getToT(state.charge);
          if (qPrev >= thr) {
            ++mNDeadTime; // contribution in the dead time: adds charge (extends t_end), no edge, no label
            continue;     // pile-up on a signal already above threshold: no new edge, no label
          }
          state.labels.push_back(c.label);
          if (state.charge < thr) {
            continue; // still below threshold
          }
          // upward threshold crossing: leading edge delayed by the time walk of the total charge
          if (qPrev > 0) {
            ++mNPreCharged;
          }
          const double tLE = t + signal.getTimeWalk(state.charge);
          if (tLE >= state.tEnd) { // the signal ends before the leading edge: no digit (approximation)
            ++mNLEAfterEnd;
            state.labels.clear();
            continue;
          }
          const uint32_t rofLE = uint32_t(tLE / rofLength);
          float toaLE = float(tLE - rofLE * rofLength); // leading edge w.r.t. the start of its ROF
          if (toaLE >= float(rofLength)) {              // float rounding at the end of the ROF: keep the LE in its ROF
            toaLE = std::nextafter(float(rofLength), 0.f);
          }
          if (rofLE == state.lastDigitROF) { // one digit per pixel per ROF: keep the first
            ++mNSameROF;
            state.labels.clear();
            continue;
          }
          if (rofLE == mROFrameMin) {
            addFiring(preDig.row, preDig.col, state.charge, toaLE, state);
          } else { // the leading edge falls in a later ROF: the digit waits in the pixel state
            state.pending = true;
            state.pendingROF = rofLE;
            state.pendingToA = toaLE;
            state.pendingCharge = state.charge;
            ++mNMovedROF;
          }
        }
      }
      buffer.erase(itBeg, iter);
      processPixelMacros(chip, layer);
    }
    // finalize ROF record
    rcROF.setNEntries(mDigits->size() - rcROF.getFirstEntry()); // number of digits
    rcROF.getBCData().setFromLong(mIRFirstSampledTF.toLong() + mROFrameMin * mParams.getROFrameLengthInBC(layer));
    if (mROFRecords) {
      mROFRecords->push_back(rcROF);
    }
    extra.clear(); // clear container for extra digits of the mROFrameMin ROFrame
                   // and move it as a new slot in the end
    mExtraBuff.emplace_back(mExtraBuff.front().release());
    mExtraBuff.pop_front();
  }
  if (finalFlush) { // only for logging
    // pending digits never written: leading edge in a ROF which was not flushed. Expected only for the
    // noise of the last flushed ROF, since noise is generated only in the flushed ROFs
    long nPendingParticle = 0, nPendingNoise = 0;
    long nNextROFLeft = 0; // leading edges moved to a ROF which was not flushed: 0 with the drain ROFs (sanity check)
    for (auto& chip : mChips) {
      if (layer >= 0 && getROFLayer(chip.getChipIndex()) != layer) {
        continue;
      }
      nNextROFLeft += mFiringsNextROF[chip.getChipIndex()].size();
      for (const auto& [key, st] : chip.getPixelStates()) {
        if (!st.pending) {
          continue;
        }
        const bool onlyNoise = std::all_of(st.labels.begin(), st.labels.end(), [](const auto& l) { return l.isNoise() && !l.isQED(); });
        onlyNoise ? ++nPendingNoise : ++nPendingParticle;
      }
    }
    LOGP(debug, "{} layer {}: digits {}, moved to a later ROF by the time walk {}, threshold crossings on a pre-charged pixel {}, contributions in the dead time {} | edges discarded: leading edge after signal end {}, second edge in the same ROF {} | pending noise digits not written {} | contributions outside the Pixel Macros {}",
         mGeometry->getName(), layer, mNDigits, mNMovedROF, mNPreCharged, mNDeadTime, mNLEAfterEnd, mNSameROF, nPendingNoise, mNOutsidePM);
    LOGP(debug, "{} layer {}: Pixel Macros: events {}, ACK pile-up (first hit -> ACK, same PM column) {}, store pile-up (ACK -> frame end, same PM) {}, moved to the next ROF (ACK after the frame end) {}, never written (moved to a ROF not flushed) {} | pixel ToA - time tag: mean {:.2f} ns, max {:.2f} ns",
         mGeometry->getName(), layer, mNPMEvents, mNAckPileUp, mNStorePileUp, mNMovedNextROF, nNextROFLeft, mNDigits > 0 ? mSumTagShift / mNDigits : 0., mMaxTagShift);
    if (nPendingParticle > 0) {
      LOGP(warning, "{} layer {}: {} pending digits from particles never written (leading edge in a ROF which was not flushed)", mGeometry->getName(), layer, nPendingParticle);
    }
    if (nNextROFLeft > 0) {
      LOGP(warning, "{} layer {}: {} leading edges of events acknowledged after the last ROF never written", mGeometry->getName(), layer, nNextROFLeft);
    }
    mNDigits = mNPreCharged = mNLEAfterEnd = mNSameROF = mNMovedROF = mNDeadTime = mNOutsidePM = 0;
    mNPMEvents = mNAckPileUp = mNStorePileUp = mNMovedNextROF = 0;
    mSumTagShift = 0.;
    mMaxTagShift = 0.f;
  }
}

//_______________________________________________________________________
template <int DetID>
void Digitizer<DetID>::processHit(const o2::trkft3::Hit& hit, uint32_t& maxFr, int evID, int srcID, int rofLayer, std::vector<float>& respMatrix)
{
  int chipID = hit.GetDetectorID(); //// the chip ID at the moment is not referred to the chip but to a wider detector element (e.g. quarter of layer or disk in VD, stave in ML, half stave in OT)
  int subDetID = mGeometry->getSubDetID(chipID);

  int layer = mGeometry->getLayer(chipID); // local layer nr for response
  int disk = getDisk(chipID);

  if (disk != -1) {
    LOG(debug) << "Skipping VD disk " << disk;
    return; // skipping hits on disks for the moment
  }

  LOG(debug) << "Processing hit for chip " << chipID;
  auto& chip = mChips[chipID];
  if (chip.isDisabled()) {
    LOG(debug) << "Skipping disabled chip " << chipID;
    return;
  }
  float timeInROF = hit.GetTime() * sec2ns;
  LOG(debug) << "Hit time: " << timeInROF << " ns";
  if (timeInROF > 20e3) {
    const int maxWarn = 10;
    static int warnNo = 0;
    if (warnNo < maxWarn) {
      LOG(warning) << "Ignoring hit with time_in_event = " << timeInROF << " ns"
                   << ((++warnNo < maxWarn) ? "" : " (suppressing further warnings)");
    }
    return;
  }
  timeInROF += mCollisionTimeWrtROF;
  if (mROFsWrtFirstRO < -1 || (mROFsWrtFirstRO == -1 && timeInROF < 0)) {
    // disregard this hit because it comes from an event byefore readout starts and it does not effect this RO
    LOG(debug) << "Ignoring hit with timeInROF = " << timeInROF;
    return;
  }

  // calculate RO Frame for this hit
  if (timeInROF < 0) {
    timeInROF = 0.;
  }
  // frame of the leading edge of the signal wrt event ROFrame (edge detection: the hit is read only in this ROF)
  int roFrameRel = int(timeInROF * mParams.getROFrameLengthInv(rofLayer));
  // Time of Arrival w.r.t. the start of the ROF where the signal starts (= w.r.t. roFrameAbs)
  float toaInROF = timeInROF - roFrameRel * mParams.getROFrameLength(rofLayer);
  uint32_t roFrameAbs = mNewROFrame + roFrameRel;
  // the leading edge can be delayed by the time walk, at most TW(threshold) since the charge at the
  // threshold crossing is >= threshold: make sure the ROFs it can reach are flushed
  const float twMax = mParams.getAlmiraSignal().getTimeWalk(mParams.getChargeThreshold());
  uint32_t roFrameMaxLE = mNewROFrame + uint32_t((timeInROF + twMax) * mParams.getROFrameLengthInv(rofLayer));
  if (roFrameMaxLE > maxFr) {
    maxFr = roFrameMaxLE;
  }

  // here we start stepping in the depth of the sensor to generate charge diffusion
  float nStepsInv = mParams.getNSimStepsInv();
  int nSteps = mParams.getNSimSteps();

  const auto& matrix = mGeometry->getMatrixL2G(hit.GetDetectorID());
  // matrix.print();

  /// transorm from the global detector coordinates to the local detector coordinates
  math_utils::Vector3D<float> xyzLocS(matrix ^ (hit.GetPosStart())); // start position in sensor frame
  math_utils::Vector3D<float> xyzLocE(matrix ^ (hit.GetPos()));      // end position in sensor frame

  if (subDetID == 0) { // VD - need to take into account for the curved layers. TODO: consider the disks
    // transform the point on the curved surface to a flat one
    math_utils::Vector2D<float> xyFlatS = Segmentation::curvedToFlat(layer, xyzLocS.x(), xyzLocS.y());
    math_utils::Vector2D<float> xyFlatE = Segmentation::curvedToFlat(layer, xyzLocE.x(), xyzLocE.y());
    LOG(debug) << "Called curved to flat: " << xyzLocS.x() << " -> " << xyFlatS.x() << ", " << xyzLocS.y() << " -> " << xyFlatS.y();
    // update the local coordinates with the flattened ones
    xyzLocS.SetXYZ(xyFlatS.x(), xyFlatS.y(), xyzLocS.Z());
    xyzLocE.SetXYZ(xyFlatE.x(), xyFlatE.y(), xyzLocE.Z());
  }

  // std::cout<<"Printing example of point in 0.35 0.35 0 in global frame: "<<std::endl;
  // math_utils::Point3D<float> examplehitGlob(0.35, 0.35, 0);
  // math_utils::Vector3D<float> exampleLoc(matrix ^ (examplehitGlob)); // start position in sensor frame
  // std::cout<< "Example hit in local frame: " << exampleLoc << std::endl;
  // std::cout<<"Going back to glob coordinates: " << (matrix * exampleLoc) << std::endl;

  math_utils::Vector3D<float> step(xyzLocE);
  step -= xyzLocS;
  step *= nStepsInv; // position increment at each step
  // the electrons will injected in the middle of each step
  // starting from the middle of the first step
  math_utils::Vector3D<float> stepH(step * 0.5);
  xyzLocS += stepH;
  xyzLocE -= stepH;

  LOG(debug) << "Step into the sensitive volume: " << step << ".  Number of steps: " << nSteps;
  int rowS = -1, colS = -1, rowE = -1, colE = -1, nSkip = 0;

  /// here it is the control whether the hit is in the sensitive matrix based on the segmentation
  // get entrance pixel row and col
  while (!Segmentation::localToDetector(xyzLocS.X(), xyzLocS.Z(), rowS, colS, subDetID, layer, disk)) { // guard-ring ?
    if (++nSkip >= nSteps) {
      LOG(debug) << "Did not enter to sensitive matrix, " << nSkip << " >= " << nSteps;
      return; // did not enter to sensitive matrix
    }
    xyzLocS += step;
  }

  // get exit pixel row and col
  while (!Segmentation::localToDetector(xyzLocE.X(), xyzLocE.Z(), rowE, colE, subDetID, layer, disk)) { /// for the moment chipID = bigger element
    if (++nSkip >= nSteps) {
      LOG(debug) << "Did not enter to sensitive matrix, " << nSkip << " >= " << nSteps;
      return; // did not enter to sensitive matrix
    }
    xyzLocE -= step;
  }

  int nCols = getNCols(subDetID, layer);
  int nRows = getNRows(subDetID, layer);

  // estimate the limiting min/max row and col where the non-0 response is possible
  if (rowS > rowE) {
    std::swap(rowS, rowE);
  }
  if (colS > colE) {
    std::swap(colS, colE);
  }
  rowS -= AlpideRespSimMat::NPix / 2;
  rowE += AlpideRespSimMat::NPix / 2;
  if (rowS < 0) {
    rowS = 0;
  }
  if (rowE >= nRows) {
    rowE = nRows - 1;
  }
  colS -= AlpideRespSimMat::NPix / 2;
  colE += AlpideRespSimMat::NPix / 2;
  if (colS < 0) {
    colS = 0;
  }
  if (colE >= nCols) {
    colE = nCols - 1;
  }
  int rowSpan = rowE - rowS + 1, colSpan = colE - colS + 1; // size of plaquet where some response is expected

  respMatrix.assign(static_cast<size_t>(rowSpan) * colSpan, 0.f); // response accumulated here, row by row

  float nElectrons = hit.GetEnergyLoss() * mParams.getEnergyToNElectrons(); // total number of deposited electrons
  nElectrons *= nStepsInv;                                                  // N electrons injected per step
  if (nSkip) {
    nSteps -= nSkip;
  }

  int rowPrev = -1, colPrev = -1, row, col;
  float cRowPix = 0.f, cColPix = 0.f; // local coordinate of the current pixel center

  const o2::trkft3::ChipSimResponse* resp = getChipResponse(chipID);
  // std::cout << "Printing chip response:" << std::endl;
  // resp->print();

  // take into account that the ChipSimResponse depth defintion has different min/max boundaries
  // although the max should coincide with the surface of the epitaxial layer, which in the chip
  // local coordinates has Y = +SensorLayerThickness/2
  // LOG(info)<<"SubdetID = " << subDetID<< " shift: "<<mSimRespVDShift<<" or "<<mSimRespMLOTShift;
  // LOG(info)<< " Before shift: S = " << xyzLocS.Y()*1e4 << "  E = " << xyzLocE.Y()*1e4;
  xyzLocS.SetY(xyzLocS.Y() + ((subDetID == 0) ? mSimRespVDShift : mSimRespMLOTShift));
  // LOG(info)<< " After shift: S = " << xyzLocS.Y()*1e4 << "  E = " << xyzLocE.Y()*1e4;

  // collect charge in every pixel which might be affected by the hit
  for (int iStep = nSteps; iStep--;) {
    // Get the pixel ID
    Segmentation::localToDetector(xyzLocS.X(), xyzLocS.Z(), row, col, subDetID, layer, disk);
    if (row != rowPrev || col != colPrev) { // update pixel and coordinates of its center
      if (!Segmentation::detectorToLocal(row, col, cRowPix, cColPix, subDetID, layer, disk)) {
        continue; // should not happen
      }
      rowPrev = row;
      colPrev = col;
    }
    bool flipCol = false, flipRow = false;
    // note that response needs coordinates along column row (locX) (locZ) then depth (locY)
    float rowMax{}, colMax{};
    const AlpideRespSimMat* rspmat{nullptr};
    if (subDetID == 0) { // VD
      rowMax = 0.5f * Segmentation::PitchRowVD * mSimRespVDScaleX;
      colMax = 0.5f * Segmentation::PitchColVD * mSimRespVDScaleZ;
      rspmat = resp->getResponse(mSimRespVDScaleX * (xyzLocS.X() - cRowPix), mSimRespVDScaleZ * (xyzLocS.Z() - cColPix), xyzLocS.Y(), flipRow, flipCol, rowMax, colMax);
    } else { // ML/OT
      rowMax = 0.5f * Segmentation::PitchRowMLOT * mSimRespMLOTScaleX;
      colMax = 0.5f * Segmentation::PitchColMLOT * mSimRespMLOTScaleZ;
      rspmat = resp->getResponse(mSimRespMLOTScaleX * (xyzLocS.X() - cRowPix), mSimRespMLOTScaleZ * (xyzLocS.Z() - cColPix), xyzLocS.Y(), flipRow, flipCol, rowMax, colMax);
    }

    xyzLocS += step;

    if (rspmat == nullptr) {
      LOG(debug) << "Error in rspmat for step " << iStep << " / " << nSteps;
      continue;
    }
    // LOG(info) << "rspmat valid! for step " << iStep << " / " << nSteps << ", (row,col) = (" << row << "," << col << ")";
    // LOG(info) << "rspmat valid! for step " << iStep << " / " << nSteps << " Y= " << xyzLocS.Y()*1e4 << " , (row,col) = (" << row << "," << col << ")";
    // rspmat->print(); // print the response matrix for debugging

    for (int irow = AlpideRespSimMat::NPix; irow--;) {
      int rowDest = row + irow - AlpideRespSimMat::NPix / 2 - rowS; // destination row in the respMatrix
      if (rowDest < 0 || rowDest >= rowSpan) {
        continue;
      }
      for (int icol = AlpideRespSimMat::NPix; icol--;) {
        int colDest = col + icol - AlpideRespSimMat::NPix / 2 - colS; // destination column in the respMatrix
        if (colDest < 0 || colDest >= colSpan) {
          continue;
        }
        respMatrix[rowDest * colSpan + colDest] += rspmat->getValue(irow, icol, mSimRespOrientation ? !flipRow : flipRow, flipCol);
      }
    }
  }
  LOG(debug) << "Response done; adding labels; making digits";
  // fire the pixels assuming Poisson(n_response_electrons)
  o2::MCCompLabel lbl(hit.GetTrackID(), evID, srcID, false);
  LOG(debug) << "\nSpanning through rows and columns; rowspan = " << rowSpan << " colspan = " << colSpan << " = " << colE << " - " << colS << " +1 ";
  for (int irow = rowSpan; irow--;) {                     // irow ranging from 4 to 0
    uint16_t rowIS = irow + rowS;                         // row distant irow from the row of the hit start
    for (int icol = colSpan; icol--;) {                   // icol ranging from 4 to 0
      float nEleResp = respMatrix[irow * colSpan + icol]; // value of the probability of the response in this pixel
      if (nEleResp <= 1.e-36) {
        continue;
      }
      LOG(debug) << "nEleResp: value " << nEleResp << " for pixel " << irow << " " << icol;
      int nEle = gRandom->Poisson(nElectrons * nEleResp); // total charge in given pixel = number of electrons generated in the hit multiplied by the probability of being detected in their position
      LOG(debug) << "Charge detected in the pixel: " << nEle << " for pixel " << irow << " " << icol;
      // ignore contributions too small to matter, even when summed with others on the same pixel
      if (nEle < mParams.getMinChargeToAccount()) {
        LOG(debug) << "Ignoring pixel with nEle = " << nEle << " < min charge to account "
                   << mParams.getMinChargeToAccount() << " for pixel " << irow << " " << icol;
        continue;
      }

      uint16_t colIS = icol + colS; // col distant icol from the col of the hit start
      if (mNoiseMap && mNoiseMap->isNoisy(chipID, rowIS, colIS)) {
        continue;
      }
      if (mDeadChanMap && mDeadChanMap->isNoisy(chipID, rowIS, colIS)) {
        continue;
      }
      if (!Segmentation::isInPixelMacro(rowIS, colIS, subDetID, layer)) {
        ++mNOutsidePM;
        continue; // TEMPORARY: pixel outside an integer number of Pixel Macros, dead until the final chip size is defined
      }
      registerDigits(chip, roFrameAbs, toaInROF, rowIS, colIS, nEle, lbl, rofLayer);
    }
  }
}

//________________________________________________________________________________
template <int DetID>
void Digitizer<DetID>::registerDigits(o2::trkft3::ChipDigitsContainer& chip, uint32_t roFrame, float toaInROF,
                                      uint16_t row, uint16_t col, int nEle, o2::MCCompLabel& lbl, int layer)
{
  // Register the contribution (label, arrival time, charge) of a hit to the given pixel in the ROF
  // of arrival. No summing here: the digit is built at the flush (fillOutputContainer), processing
  // the contributions in time order together with the pixel state (edge detection)
  LOG(debug) << "Registering digits for chip " << chip.getChipIndex() << " at ROFrame " << roFrame
             << " row " << row << " col " << col << " nEle " << nEle << " label " << lbl << " layer " << layer << " toa " << toaInROF;
  if (roFrame > mEventROFrameMax) {
    mEventROFrameMax = roFrame;
  }
  if (roFrame < mEventROFrameMin) {
    mEventROFrameMin = roFrame;
  }
  auto key = chip.getOrderingKey(roFrame, row, col);
  chip.addContribution(key, roFrame, row, col, nEle, lbl, toaInROF, *getExtraDigBuffer(roFrame));
  LOG(debug) << "Added contribution with key: " << key << "  ROF: " << roFrame << "  row: " << row << "  col: " << col << "  charge: " << nEle;
}

//________________________________________________________________________________
template <int DetID>
void Digitizer<DetID>::addFiring(uint16_t row, uint16_t col, int charge, float toa, o2::trkft3::PixelState& state)
{
  // Register a leading edge in the ROF being flushed (mROFrameMin): the digit is written later by
  // processPixelMacros. The labels move to the firing and the pixel is marked as fired in this ROF
  // (one digit per pixel per ROF)
  mFirings.push_back({row, col, charge, toa, std::move(state.labels)});
  state.labels.clear(); // moved-from vector: make sure it is empty
  state.lastDigitROF = mROFrameMin;
}

//________________________________________________________________________________
template <int DetID>
void Digitizer<DetID>::processPixelMacros(o2::trkft3::ChipDigitsContainer& chip, int layer)
{
  // Pixel Macro (PM) readout logic of ALMIRA, applied to the leading edges of the chip in the ROF being
  // flushed (mROFrameMin = one frame). The leading edges are taken in time order:
  // - a leading edge in a PM which is not silent opens a new event, with its time as time tag. The EoC of its
  //   PM column acknowledges the event (ACK) nAckDelayCycles clock cycles later. The fall of the column
  //   fast-OR after the ACK is assumed instantaneous (no re-check by the EoC)
  // - ACK pile-up: a leading edge in the PM column of an event before its ACK (the column fast-OR is already up)
  //   joins that event, in another PM or in another pixel of a PM which already joined it
  // - store pile-up: a PM which joined an event is silent until the end of the frame: its leading edges after
  //   the ACK (other pixels) are merged into that event. A second edge in the same pixel is already excluded
  //   by the edge detector (one digit per pixel per ROF)
  // - if the ACK falls after the end of the frame, the PMs of the event do not shift at the end of this frame:
  //   the event is moved to the next frame, keeping its time tag (to be confirmed)
  // Each digit gets the time tag of its event, while firing.toa keeps the ToA of the pixel
  const int chipID = chip.getChipIndex();
  auto& nextROF = mFiringsNextROF[chipID];
  if (!nextROF.empty()) { // events of the previous frame acknowledged in this one (toa < 0), kept first: append and swap
    nextROF.insert(nextROF.end(), std::make_move_iterator(mFirings.begin()), std::make_move_iterator(mFirings.end()));
    mFirings.swap(nextROF);
    nextROF.clear();
  }
  if (mFirings.empty()) {
    return;
  }
  const int subDetID = mGeometry->getSubDetID(chipID), chipLayer = mGeometry->getLayer(chipID), rofLayer = getROFLayer(chipID);
  const float rofLength = mParams.getROFrameLength(rofLayer);
  const float ackDelay = Segmentation::getAckDelayCycles(subDetID) * mParams.getClockPeriod(rofLayer);
  const size_t n = mFirings.size();

  if (n == 1) { // a single leading edge: one new event, no grouping
    auto& f = mFirings.front();
    if (f.toa + ackDelay >= rofLength) { // ACK after the end of the frame: the leading edge goes to the next ROF
      f.toa -= rofLength;
      nextROF.push_back(std::move(f));
      ++mNMovedNextROF;
    } else {
      writeDigit(chip, f, f.toa, layer);
      ++mNPMEvents;
    }
    mFirings.clear();
    return;
  }

  // scratch buffers, reused for all chips and ROFs
  mPMEvents.clear();
  mPMEventOfPM.clear();
  mPMEventOfColumn.clear();
  mPMOrder.resize(n);
  mPMFiringEvent.resize(n);
  mPMFiringType.resize(n);
  std::iota(mPMOrder.begin(), mPMOrder.end(), 0);
  std::stable_sort(mPMOrder.begin(), mPMOrder.end(), [this](int a, int b) { return mFirings[a].toa < mFirings[b].toa; });
  for (int i : mPMOrder) {
    const auto& f = mFirings[i];
    const int pm = Segmentation::getPMIndex(f.row, f.col, subDetID, chipLayer);
    if (auto itPM = mPMEventOfPM.find(pm); itPM != mPMEventOfPM.end()) { // PM already in an event: ACK pile-up until the ACK, then silent (store pile-up)
      mPMFiringEvent[i] = itPM->second;
      mPMFiringType[i] = f.toa <= mPMEvents[itPM->second].tAck ? AckPileUp : StorePileUp;
      continue;
    }
    const int column = Segmentation::getPMColumnIndex(f.row, f.col, subDetID, chipLayer);
    if (auto itCol = mPMEventOfColumn.find(column); itCol != mPMEventOfColumn.end() && f.toa <= mPMEvents[itCol->second].tAck) { // column fast-OR still up
      mPMFiringEvent[i] = itCol->second;
      mPMFiringType[i] = AckPileUp;
    } else {
      mPMFiringEvent[i] = mPMEvents.size();
      mPMFiringType[i] = NewEvent;
      mPMEvents.push_back({f.toa, f.toa + ackDelay});
      mPMEventOfColumn[column] = mPMFiringEvent[i];
    }
    mPMEventOfPM[pm] = mPMFiringEvent[i];
  }

  for (size_t i = 0; i < n; ++i) { // same order as the leading edges were collected
    auto& f = mFirings[i];
    const auto& ev = mPMEvents[mPMFiringEvent[i]];
    if (ev.tAck >= rofLength) { // ACK after the end of the frame: the leading edge goes to the next ROF
      f.toa -= rofLength;
      nextROF.push_back(std::move(f));
      ++mNMovedNextROF;
      continue;
    }
    writeDigit(chip, f, ev.tag, layer);
    mNPMEvents += mPMFiringType[i] == NewEvent;
    mNAckPileUp += mPMFiringType[i] == AckPileUp;
    mNStorePileUp += mPMFiringType[i] == StorePileUp;
    const float shift = f.toa - ev.tag;
    mSumTagShift += shift;
    mMaxTagShift = std::max(mMaxTagShift, shift);
  }
  mFirings.clear();
}

//________________________________________________________________________________
template <int DetID>
void Digitizer<DetID>::writeDigit(o2::trkft3::ChipDigitsContainer& chip, const PixelFiring& firing, float toaInROF, int layer)
{
  // Write the digit of a pixel in the ROF being flushed (mROFrameMin) with the given ToA, and the labels
  // of the contributions up to the threshold crossing, each label written once
  int digID = mDigits->size();
  mDigits->emplace_back(chip.getChipIndex(), firing.row, firing.col, firing.charge, mParams.encodeTimestamp(toaInROF, mROFrameMin, layer));
  ++mNDigits;
  if (mMCTimestamps) { // MC truth of the time: ToA of the pixel itself, not the time tag of its Pixel Macro event
    mMCTimestamps->push_back(mParams.encodeTimestamp(firing.toa, mROFrameMin, layer));
  }
  LOG(debug) << "Adding digit ID: " << digID << " with chipID: " << chip.getChipIndex() << ", row: " << firing.row << ", col: " << firing.col << ", charge: " << firing.charge << ", ToA: " << toaInROF;
  const auto& lbls = firing.labels;
  for (size_t i = 0; i < lbls.size(); ++i) {
    if (std::find(lbls.begin(), lbls.begin() + i, lbls[i]) == lbls.begin() + i) { // not already written
      mMCLabels->addElement(digID, lbls[i]);
    }
  }
}

template class o2::trkft3::Digitizer<o2::detectors::DetID::TRK>;
template class o2::trkft3::Digitizer<o2::detectors::DetID::FT3>;

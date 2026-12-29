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

#ifndef O2_MC_APPLICATION_H
#define O2_MC_APPLICATION_H

#include "FairMCApplication.h"
#include "Steer/O2MCApplicationBase.h"
#include "Rtypes.h" // for Int_t, Bool_t, Double_t, etc
#include <iostream>
#include <TParticle.h>
#include <vector>
#include <DetectorsBase/Stack.h>
#include <SimulationDataFormat/PrimaryChunk.h>
#include <FairRootManager.h>
#include <FairDetector.h>

#include <fairmq/FwdDecls.h>
#include <TRandom.h>
#include <memory>

namespace o2
{
namespace steer
{

// O2 specific changes/overrides to FairMCApplication
// (like for device based processing in which we
//  forward the data instead of using FairRootManager::Fill())
class O2MCApplication : public O2MCApplicationBase
{
 public:
  using O2MCApplicationBase::O2MCApplicationBase;
  ~O2MCApplication() override = default;

  // multithreaded Geant4: each worker thread gets its own copy of the application
  O2MCApplication(const O2MCApplication& rhs);
  TVirtualMCApplication* CloneForWorker() const override;
  void InitOnWorker() override;
  void BeginRunOnWorker() override;
  void FinishRunOnWorker() override;

  /// a worker thread asks the primary server for its sub-event here, as a worker process does before ProcessEvent
  void BeginEvent() override;

  // triggers data sending/io
  void SendData();

  void initLate();

  /** Define actions at the end of event */
  void FinishEvent() override
  {
    if (mIsEndOfWork) {
      // the empty event that ends a worker thread's loop: nothing to send
      for (auto det : listActiveDetectors) {
        det->EndOfEvent();
      }
      fStack->Reset();
      return;
    }
    // update the stack
    fStack->FillTrackArray();
    fStack->UpdateTrackIndex(fActiveDetectors);

    finishEventCommon();

    // detectors finalize their hits (e.g. sorting, summing duplicates) before these are sent
    for (auto det : listActiveDetectors) {
      det->FinishEvent();
    }

    // This special finish event version does not fill the output tree of FairRootManager
    // but forwards the data to the HitMerger
    SendData();

    // call end of event on active detectors
    for (auto det : listActiveDetectors) {
      det->EndOfEvent();
    }
    fStack->Reset();
  }

  /** Define actions at the end of run */
  void FinishRun();

  void attachSubEventInfo(fair::mq::Parts&, o2::data::SubEventInfo const& info) const;

  /** Generate primary particles */
  void GeneratePrimaries() override
  {
    // ordinarily we would call the event generator ...
    LOG(debug) << "O2MCApplication: Init primaries from external buffer " << mPrimaries.size();
    GetStack()->Reset();
    // but here we init the stack from
    // a vector of particles that someone sets externally
    static_cast<o2::data::Stack*>(GetStack())->initFromPrimaries(mPrimaries, mPrimaryMotherPdgs);
  }

  void setPrimaries(std::vector<TParticle> const& p, std::vector<double> const& motherPdgs = {})
  {
    mPrimaries = p;
    mPrimaryMotherPdgs = motherPdgs;
  }
  void setPrimaries(std::vector<TParticle>&& p)
  {
    mPrimaries = std::move(p);
  }

  /// whether a sub-event passes the O2SIM_RESTRICT_EVENTPART ("event:part") selection, a debugging aid
  static bool isSelectedSubEvent(int eventID, int part);

  void setSimDataChannel(fair::mq::Channel* channel) { mSimDataChannel = channel; }
  void setSubEventInfo(o2::data::SubEventInfo* i);

  std::vector<TParticle> mPrimaries; //!
  std::vector<double> mPrimaryMotherPdgs; //! full-event mother context for each chunk input

  fair::mq::Channel* mSimDataChannel = nullptr;        //! generic channel on which to send sim data
  o2::data::SubEventInfo* mSubEventInfo = nullptr;     //! what are we currently processing?
  std::vector<o2::base::Detector*> mActiveO2Detectors; //! active (data taking) o2 detectors

 private:
  void fetchWorkerChunk();
  bool mIsMTWorker = false;                   //! this is the application of a multithreaded Geant4 worker
  bool mIsEndOfWork = false;                  //! the current event is the empty one ending the worker's loop
  bool mWorkerInitialized = false;            //! this worker's detectors and data channel are set up
  o2::data::SubEventInfo mWorkerSubEventInfo; //! sub-event being transported by this worker
  std::unique_ptr<TRandom> mWorkerRandom;     //! this worker's transport random generator

  ClassDefOverride(O2MCApplication, 1); //Interface to MonteCarlo application
};

} // end namespace steer
} // end namespace o2

#endif

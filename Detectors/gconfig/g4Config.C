// Copyright 2020-2022 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.
R__LOAD_LIBRARY(libG4ptl)
R__LOAD_LIBRARY(libG4zlib)
R__LOAD_LIBRARY(libG4expat)
R__LOAD_LIBRARY(libG4clhep)
R__LOAD_LIBRARY(libG4tools)
R__LOAD_LIBRARY(libG4global)
R__LOAD_LIBRARY(libG4intercoms)
R__LOAD_LIBRARY(libG4graphics_reps)
R__LOAD_LIBRARY(libG4materials)
R__LOAD_LIBRARY(libG4geometry)
R__LOAD_LIBRARY(libG4particles)
R__LOAD_LIBRARY(libG4track)
R__LOAD_LIBRARY(libG4digits_hits)
R__LOAD_LIBRARY(libG4analysis)
R__LOAD_LIBRARY(libG4processes)
R__LOAD_LIBRARY(libG4parmodels)
R__LOAD_LIBRARY(libG4tracking)
R__LOAD_LIBRARY(libG4event)
R__LOAD_LIBRARY(libG4run)
R__LOAD_LIBRARY(libG4physicslists)
R__LOAD_LIBRARY(libG4readout)
R__LOAD_LIBRARY(libG4error_propagation)
R__LOAD_LIBRARY(libG4persistency)
R__LOAD_LIBRARY(libG4interfaces)
R__LOAD_LIBRARY(libG3toG4)
R__LOAD_LIBRARY(libG4tasking)
R__LOAD_LIBRARY(libG4modeling)
R__LOAD_LIBRARY(libG4vis_management)
R__LOAD_LIBRARY(libG4VRML)
R__LOAD_LIBRARY(libG4RayTracer)
R__LOAD_LIBRARY(libG4visHepRep)
R__LOAD_LIBRARY(libG4GMocren)
R__LOAD_LIBRARY(libG4FR)
R__LOAD_LIBRARY(libG4Tree)
R__LOAD_LIBRARY(libClhepVGM)
R__LOAD_LIBRARY(libBaseVGM)
R__LOAD_LIBRARY(libGeant4GM)
R__LOAD_LIBRARY(libRootGM)
R__LOAD_LIBRARY(libXmlVGM)
R__LOAD_LIBRARY(libVMCLibrary)
R__LOAD_LIBRARY(libg4root)
R__LOAD_LIBRARY(libgeant4vmc)

#if !defined(__CLING__) || defined(__ROOTCLING__)
#include <iostream>
#include <functional>
#include "TGeant4.h"
#include "TString.h"
#include "FairRunSim.h"
#include "TSystem.h"
#include "TG4RunConfiguration.h"
#include "SimConfig/G4Params.h"
#include "SimConfig/FluenceWeightCalculator.h"
#include "SimSetup/O2MonopolePhysics.h"
#include "SimConfig/G4ScoringMerger.h"
#include "G4ScoringManager.hh"
#include "G4VScoringMesh.hh"
#include <unistd.h>
#include "SimSetup/G4RunConfiguration.h"
#include "SimSetup/VecGeomNavigation.h"
#include "SimSetup/G4FieldCache.h"
#include "DetectorsBase/VMCSeederService.h"
#include "CLHEP/Random/Random.h"
#include "TRandom.h"
#include "CommonUtils/ConfigurableParam.h"
#include <boost/property_tree/ptree.hpp>
#include "DetectorsBase/MTWorkerHooks.h"
#include "G4RunManager.hh"
#include "G4Threading.hh"
#include "G4UImanager.hh"
#include "G4RegionStore.hh"
#include "G4ProductionCuts.hh"
#include "G4HadronicParameters.hh"
#endif
#include "commonConfig.C"

// skips particles unknown to Geant4 (e.g. some ions) with a warning instead of a crash
constexpr const char* kSkipUnknownParticles = "/mcPrimaryGenerator/skipUnknownParticles true";

// whether the TRD charge comes from the Geant4 energy deposit (TRDSimParams.ionisationModel=0), true without TRD
bool trdUsesEnergyDeposit(bool useG4HepEm)
{
  try {
    const int model = o2::conf::ConfigurableParam::getValueAs<int>("TRDSimParams.ionisationModel");
    // -1 selects the collision tables (1) with G4HepEm and the energy deposit (0) otherwise
    return model == 0 || (model < 0 && !useG4HepEm);
  } catch (...) {
    return true;
  }
}

// Configuration macro for Geant4 VirtualMC
void Config()
{
  ///    Create the run configuration
  /// In constructor user has to specify the geometry input
  /// and select geometry navigation via the following options:
  /// - geomVMCtoGeant4   - geometry defined via VMC, G4 native navigation
  /// - geomVMCtoRoot     - geometry defined via VMC, Root navigation
  /// - geomRoot          - geometry defined via Root, Root navigation
  /// - geomRootToGeant4  - geometry defined via Root, G4 native navigation
  /// - geomGeant4        - geometry defined via Geant4, G4 native navigation
  ///
  /// The second argument in the constructor selects physics list:
  ///    Available options:
  ///    EMonly, EMonly+Extra, Hadron_EM, Hadron_EM+Extra
  ///    where EMonly = emStandard
  ///    Hadron = FTFP_BERT FTFP_BERT_TRV FTFP_BERT_HP FTFP_INCLXX FTFP_INCLXX_HP FTF_BIC LBE QBBC QGSP_BERT
  ///             QGSP_BERT_HP QGSP_BIC QGSP_BIC_HP QGSP_FTFP_BERT QGSP_INCLXX QGSP_INCLXX_HP QGS_BIC
  ///                  Shielding ShieldingLEND
  ///    EM =  _EMV _EMX _EMY _EMZ _LIV _PEN
  ///    Extra = extra optical radDecay
  ///    The Extra selections are cumulative, while Hadron selections are exlusive.

  /// The third argument activates the special processes in the TG4SpecialPhysicsList,
  /// which implement VMC features:
  /// - stepLimiter       - step limiter (default)
  /// - specialCuts       - VMC cuts
  /// - specialControls   - VMC controls for activation/inactivation selected processes
  /// - stackPopper       - stackPopper process
  /// When more than one options are selected, they should be separated with '+'
  /// character: eg. stepLimit+specialCuts.

  //Geant4 VMC 3.x
  Bool_t mtMode = FairRunSim::Instance()->IsMT();
#ifndef G4MULTITHREADED
  if (mtMode) {
    LOG(fatal) << "Multithreaded mode (--isMT) needs Geant4 built with GEANT4_BUILD_MULTITHREADED=ON";
  }
#endif
  Bool_t specialStacking = true; // leads to default stack behaviour in which new primaries are only started if the previous
                                 // one and all of its secondaries have been transported
                                 // any other choice is dangerously inconsistent with the FinishPrimary() interface of VMCApp

  auto& g4Params = ::o2::conf::G4Params::Instance();
  auto physicsSetup = g4Params.getPhysicsConfigString();
  std::cout << "PhysicsSetup wanted " << physicsSetup << "\n";
  std::string geomNavStr;
  if (g4Params.navmode == o2::conf::EG4Nav::kTGeo) {
    geomNavStr = "geomRoot";
  } else if (g4Params.navmode == o2::conf::EG4Nav::kG4) {
    geomNavStr = "geomVMC+RootToGeant4";
  } else if (g4Params.navmode == o2::conf::EG4Nav::kVecGeom) {
    // The geometry, its materials and the touchable stay the ones g4root builds from TGeo;
    // only the navigator is swapped, once the engine below has built that hierarchy.
    geomNavStr = "geomRoot";
  } else {
    LOG(fatal) << "Unsupported geometry navigation mode";
  }

  TG4RunConfiguration* runConfiguration = nullptr;
  if (g4Params.monopole) {
    // Reference physics list + magnetic-monopole ionisation attached
    // The reference physics is unchanged.
    std::cout << "Monopole ionisation physics requested (G4.monopole=1)\n";
    runConfiguration = o2::g4config::createMonopoleRunConfiguration(
      geomNavStr, physicsSetup, "stepLimiter+specialCuts", specialStacking, mtMode,
      g4Params.monopoleMagneticCharge);
  } else {
    // o2::g4config::G4RunConfiguration adds the fast-simulation hook and the local
    // magnetic fields; with neither configured it behaves like TG4RunConfiguration.
    runConfiguration = new o2::g4config::G4RunConfiguration(geomNavStr, physicsSetup,
                                                            "stepLimiter+specialCuts",
                                                            specialStacking, mtMode);
  }
  if (g4Params.g4scoring) {
    runConfiguration->SetUseOfG4Scoring();
    if (g4Params.g4fluenceweight) {
      FluenceWeightCalculator::InitWeightsFromCSV(g4Params.fluenceWeightFile);
      runConfiguration->SetScoreWeightCalculator(&FluenceWeightCalculator::GetWeight);
    }
  }
  /// avoid the use of G4BACKTRACE (it seems to inferfere with process logic in o2-sim)
  setenv("G4BACKTRACE", "none", 1);
  if (mtMode) {
    // one transport thread per worker, read by the TGeant4 constructor
    const char* nthreads = getenv("ALICE_NSIMWORKERS");
    setenv("G4FORCENUMBEROFTHREADS", nthreads ? nthreads : "1", 1);
  }
  // Geant4 gives its light hypernuclei and their antiparticles (3LH, 4LH, 4LHe, 5LHe, ...)
  // ionisation, multiple scattering and hadronic interactions only when enabled; otherwise they
  // cross the detectors without depositing energy. It must be set before the physics is built.
  G4HadronicParameters::Instance()->SetEnableHyperNuclei(true);

  /// Create the G4 VMC
  TGeant4* geant4 = new TGeant4("TGeant4", "The Geant4 Monte Carlo", runConfiguration);
  std::cout << "Geant4 has been created." << std::endl;

  // seeds the Geant4 engine of the calling thread from a ROOT generator, as TG4RunManager::SetRandomSeed does from gRandom
  o2::base::VMCSeederService::setGeant4Seeder([](TRandom* r) {
    long seeds[10];
    seeds[0] = r->GetSeed();
    seeds[1] = r->GetSeed();
    seeds[2] = 0;
    CLHEP::HepRandom::setTheSeeds(seeds);
  });

  if (mtMode) {
    if (g4Params.navmode == o2::conf::EG4Nav::kVecGeom) {
      // each worker thread steps with its own navigator on the VecGeom geometry built below
      o2::base::MTWorkerHooks::instance().initOnWorker = &o2::simsetup::installVecGeomNavigatorOnWorker;
    }
    // each thread takes one sub-event at a time
    geant4->ProcessGeantCommand("/run/eventModulo 1");
    // a thread without more work ends its own event loop after the current (empty) event
    o2::base::MTWorkerHooks::instance().stopWorker = []() { G4RunManager::GetRunManager()->AbortRun(true); };
    // each worker thread creates its own external decayer
    o2::base::MTWorkerHooks::instance().makeDecayer = &makeDecayer;
    // the field seen by a track must not depend on the previous track of the thread
    o2::base::MTWorkerHooks::instance().beginTrack = &o2::simsetup::invalidateFieldCache;
    // the primary generator exists only on the worker threads, so its commands are applied there
    o2::base::MTWorkerHooks::instance().beginRunOnWorker = []() { G4UImanager::GetUIpointer()->ApplyCommand(kSkipUnknownParticles); };
    // makes the first run apply the media energy cuts
    o2::base::MTWorkerHooks::instance().beforeTransport = []() {
      for (auto region : *G4RegionStore::GetInstance()) {
        if (auto cuts = region->GetProductionCuts()) {
          for (int i = 0; i < NumberOfG4CutIndex; ++i) {
            cuts->SetProductionCut(cuts->GetProductionCut(i), i);
          }
        }
      }
      G4UImanager::GetUIpointer()->ApplyCommand("/run/physicsModified");
    };
  }

  if (g4Params.navmode == o2::conf::EG4Nav::kVecGeom) {
    o2::simsetup::installVecGeomNavigator();
  }

  // setup the stack
  stackSetup(geant4, FairRunSim::Instance());

  // setup decayer
  decayerSetup(geant4);

  // eventually apply custom g4config.in
  if (g4Params.configMacroFile.size() > 0) {
    std::cout << "Applying custom config file " << g4Params.configMacroFile << "\n";
    geant4->ProcessGeantMacro(g4Params.configMacroFile.c_str());
  } else {
    TString configm(gSystem->Getenv("VMCWORKDIR"));
    auto configm1 = configm + "/Detectors/gconfig/g4config.in";

    /// Customise Geant4 setting
    /// (verbose level, global range cut, ..)
    geant4->ProcessGeantMacro(configm1.Data());

    // PAI in the TRD gas only when the TRD charge comes from the energy deposit
    if (trdUsesEnergyDeposit(g4Params.isG4HepEmActive())) {
      geant4->ProcessGeantMacro((configm + "/Detectors/gconfig/g4config_trd_pai.in").Data());
    }
  }
  if (!mtMode) {
    geant4->ProcessGeantCommand(kSkipUnknownParticles);
  }

  // Enter in Geant4 Interactive mode
  // geant4->StartGeantUI();

  std::cout << "g4Config.C finished" << std::endl;
}

// Write each Geant4 scoring mesh to a file named after this process, so that parallel workers do not overwrite each other
void dumpScoringMeshesPerWorker()
{
  auto scoringManager = G4ScoringManager::GetScoringManagerIfExist();
  if (!scoringManager) {
    return;
  }
  for (size_t i = 0; i < scoringManager->GetNumberOfMesh(); ++i) {
    const auto meshName = scoringManager->GetMesh(i)->GetWorldName();
    scoringManager->DumpAllQuantitiesToFile(meshName, o2::conf::g4ScoringWorkerFileName(meshName, getpid()));
  }
}

void Terminate()
{
  static bool terminated = false;
  if (!terminated) {
    terminated = true;
    std::cout << "Executing G4 terminate\n";
    TGeant4* geant4 = dynamic_cast<TGeant4*>(TVirtualMC::GetMC());
    if (geant4) {
      dumpScoringMeshesPerWorker();
      // we need to call finish run for Geant4 ... Since we use ProcessEvent() interface;
      geant4->FinishRun();
    }
  }
}

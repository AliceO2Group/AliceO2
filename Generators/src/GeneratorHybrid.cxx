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

#include "Generators/GeneratorHybrid.h"
#include <chrono>
#include <fairlogger/Logger.h>
#include <algorithm>
#include <unordered_map>
#include <tbb/concurrent_queue.h>
#include <tbb/task_arena.h>
#include <tbb/parallel_for.h>
#include <CommonUtils/FileSystemUtils.h>
#include <filesystem>
#include "TGrid.h"

namespace o2
{
namespace eventgen
{

GeneratorHybrid& GeneratorHybrid::Instance(const std::string& inputgens)
{
  static GeneratorHybrid instance(inputgens);
  return instance;
}

GeneratorHybrid::GeneratorHybrid(const std::string& inputgens)
{
  // This generator has trivial unit conversions
  setTimeUnit(1.);
  setPositionUnit(1.);
  setMomentumUnit(1.);
  setEnergyUnit(1.);

  // Pull file from alien for dynamic configuration if needed
  bool isAlien = false;
  if (inputgens.starts_with("alien://")) {
    if (!gGrid) {
      TGrid::Connect("alien://");
      if (!gGrid) {
        LOG(fatal) << "AliEn connection failed, check token.";
        exit(1);
      }
    }
    TString aliencp = Form("alien_cp %s file:./%s",
                           inputgens.c_str(), "hybridAlien.json");
    if (gSystem->Exec(aliencp.Data()) != 0) {
      LOG(fatal) << "Error: Issues in fetching file" << inputgens;
      exit(1);
    }
    isAlien = true;
  }

  if (!parseJSON(isAlien ? "hybridAlien.json" : inputgens)) {
    LOG(fatal) << "Failed to parse JSON configuration from input generators";
    exit(1);
  }
  mRandomize = GeneratorHybridParam::Instance().randomize;
  if (mConfigs.size() != mInputGens.size()) {
    LOG(fatal) << "Number of configurations does not match the number of generators";
    exit(1);
  }
  if (mConfigs.size() == 0) {
    for (auto gen : mInputGens) {
      mConfigs.push_back("");
    }
  }
  int index = 0;
  // Parallel mode ignores the fractions.
  if (mGenerationMode != GenMode::kParallel && mGroups.size() != mFractions.size()) {
    LOG(fatal) << "Number of fractions does not match the number of entries in the generators list";
    return;
  }
  if (!(mRandomize || mGenerationMode == GenMode::kParallel)) {
    // Check if all elements of mFractions are 0
    if (std::all_of(mFractions.begin(), mFractions.end(), [](int i) { return i == 0; })) {
      LOG(fatal) << "All fractions provided are 0, no simulation will be performed";
      return;
    }
  }
  for (auto gen : mInputGens) {
    // Search if the generator name is inside generatorNames (which is a vector of strings)
    LOG(info) << "Checking if generator " << gen << " is in the list of available generators \n";
    if (std::find(generatorNames.begin(), generatorNames.end(), gen) != generatorNames.end()) {
      LOG(info) << "Found generator " << gen << " in the list of available generators \n";
      if (gen.compare("boxgen") == 0) {
        if (mConfigs[index].compare("") == 0) {
          gens.push_back(std::make_shared<o2::eventgen::BoxGenerator>());
        } else {
          // Get the index of boxgen configuration
          int confBoxIndex = std::stoi(mConfigs[index].substr(7));
          gens.push_back(std::make_shared<o2::eventgen::BoxGenerator>(*mBoxGenConfigs[confBoxIndex]));
        }
        mGens.push_back(gen);
      } else if (gen.compare(0, 7, "pythia8") == 0) {
        // Check if mConfigs[index] contains pythia8_ and a number
        if (mConfigs[index].compare("") == 0) {
          auto pars = Pythia8GenConfig();
          gens.push_back(std::make_shared<o2::eventgen::GeneratorPythia8>(pars));
        } else {
          // Get the index of pythia8 configuration
          int confPythia8Index = std::stoi(mConfigs[index].substr(8));
          gens.push_back(std::make_shared<o2::eventgen::GeneratorPythia8>(*mPythia8GenConfigs[confPythia8Index]));
        }
        mConfsPythia8.push_back(mConfigs[index]);
        mGens.push_back(gen);
      } else if (gen.compare("evtpool") == 0) {
        int confEvtPoolIndex = std::stoi(mConfigs[index].substr(8));
        gens.push_back(std::make_shared<o2::eventgen::GeneratorFromEventPool>(mEventPoolConfigs[confEvtPoolIndex]));
        mGens.push_back(gen);
      } else if (gen.compare("external") == 0) {
        int confextIndex = std::stoi(mConfigs[index].substr(9));
        // Hybrid configs can clone the same external generator config multiple times so
        // an external macro that self-seeds from gRandom could sample the same seed.
        // For this reason the shared RNG state is advanced as a precaution
        // mirroring what GeneratorPythia8::seedGenerator() does for multiple Pythia8 instances.
        if (std::count(mGens.begin(), mGens.end(), "external") > 0) {
          gRandom->Rndm();
        }
        // we need analyse the ini file to update the config key param
        if (mExternalGenConfigs[confextIndex]->iniFile.size() > 0) {
          LOG(info) << "Setting up external gen using the given INI file";

          // this means that we go via the ConfigurableParam system ---> in order not to interfere with other
          // generators we use an approach with backup and restore of the system

          // we write the current state to a file
          // create a tmp file name
          std::string tmp_config_file = "configkey_tmp_backup_" + std::to_string(getpid()) + std::string(".ini");
          o2::conf::ConfigurableParam::writeINI(tmp_config_file);

          auto expandedFileName = o2::utils::expandShellVarsInFileName(mExternalGenConfigs[confextIndex]->iniFile);
          o2::conf::ConfigurableParam::updateFromFile(expandedFileName);
          // toDo: check that this INI file makes sense

          auto& params = GeneratorExternalParam::Instance();
          LOG(info) << "Setting up external generator with following parameters";
          LOG(info) << params;
          auto extgen_filename = params.fileName;
          auto extgen_func = params.funcName;
          auto extgen = std::shared_ptr<o2::eventgen::Generator>(o2::conf::GetFromMacro<o2::eventgen::Generator*>(extgen_filename, extgen_func, "FairGenerator*", "extgen"));
          if (!extgen) {
            LOG(fatal) << "Failed to retrieve \'extgen\': problem with configuration ";
          }
          // restore old state
          o2::conf::ConfigurableParam::updateFromFile(tmp_config_file);
          // delete tmp file
          std::filesystem::remove(tmp_config_file);

          gens.push_back(std::move(extgen));
          mGens.push_back(gen);
        } else {
          LOG(info) << "Setting up external gen using the given fileName and funcName";
          // we need to restore the config key param system to what is was before
          auto& extgen_filename = mExternalGenConfigs[confextIndex]->fileName;
          auto& extgen_func = mExternalGenConfigs[confextIndex]->funcName;
          auto extGen = std::shared_ptr<o2::eventgen::Generator>(o2::conf::GetFromMacro<o2::eventgen::Generator*>(extgen_filename, extgen_func, "FairGenerator*", "extgen"));
          if (!extGen) {
            LOG(fatal) << "Failed to load external generator from " << extgen_filename << " with function " << extgen_func;
          }
          gens.push_back(std::move(extGen));
          mGens.push_back(gen);
        }
      } else if (gen.compare("hepmc") == 0) {
        int confHepMCIndex = std::stoi(mConfigs[index].substr(6));
        gens.push_back(std::make_shared<o2::eventgen::GeneratorHepMC>());
        auto& globalConfig = o2::conf::SimConfig::Instance();
        dynamic_cast<o2::eventgen::GeneratorHepMC*>(gens.back().get())->setup(*mFileOrCmdGenConfigs[confHepMCIndex], *mHepMCGenConfigs[confHepMCIndex], globalConfig);
        mGens.push_back(gen);
      }
    } else {
      LOG(fatal) << "Generator " << gen << " not found in the list of available generators \n";
      exit(1);
    }
    index++;
  }
}

GeneratorHybrid::~GeneratorHybrid()
{
  LOG(info) << "Destructor of generator hybrid called";
  // stop() is the designated shutdown hook (called via GeneratorService::stopGenerators),
  // normally running end-of-stream, in which case this is a no-op. It is not reached on every exit path, e.g. when the
  // driver quits before the event budget or the TTL is up, so it is repeated here.
  stop();
}

void GeneratorHybrid::stop()
{
  mStopFlag = true;
  // The worker lambdas reference mInputTaskQueue, mResultQueue and mTaskArena, which are
  // destroyed together with this object, so they must not be left running.
  // We wait for the thread to finish, which will happen once the worker lambdas notice mStopFlag.
  if (mTBBTaskPoolRunner.joinable()) {
    auto t0 = std::chrono::steady_clock::now();
    mTBBTaskPoolRunner.join();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    LOG(info) << "HybridGen: stop() joined TBB task pool after " << ms << " ms";
  }
  // Forward the hook to the sub-generators
  for (auto& gen : gens) {
    if (gen) {
      gen->stop();
    }
  }
}

Bool_t GeneratorHybrid::Init()
{
  // protection against additional Init() which would assign over a joinable mTBBTaskPoolRunner, which calls std::terminate
  if (mIsInitialized) {
    return true;
  }
  // init all sub-gens
  int count = 0;
  for (auto& gen : mGens) {
    if (gen == "pythia8pp") {
      auto config = std::string(std::getenv("O2_ROOT")) + "/share/Generators/egconfig/pythia8_inel.cfg";
      LOG(info) << "Setting \'Pythia8\' base configuration: " << config << std::endl;
      dynamic_cast<o2::eventgen::GeneratorPythia8*>(gens[count].get())->setConfig(config);
    } else if (gen == "pythia8hf") {
      auto config = std::string(std::getenv("O2_ROOT")) + "/share/Generators/egconfig/pythia8_hf.cfg";
      LOG(info) << "Setting \'Pythia8\' base configuration: " << config << std::endl;
      dynamic_cast<o2::eventgen::GeneratorPythia8*>(gens[count].get())->setConfig(config);
    } else if (gen == "pythia8hi") {
      auto config = std::string(std::getenv("O2_ROOT")) + "/share/Generators/egconfig/pythia8_hi.cfg";
      LOG(info) << "Setting \'Pythia8\' base configuration: " << config << std::endl;
      dynamic_cast<o2::eventgen::GeneratorPythia8*>(gens[count].get())->setConfig(config);
    } else if (gen == "pythia8powheg") {
      auto config = std::string(std::getenv("O2_ROOT")) + "/share/Generators/egconfig/pythia8_powheg.cfg";
      LOG(info) << "Setting \'Pythia8\' base configuration: " << config << std::endl;
      dynamic_cast<o2::eventgen::GeneratorPythia8*>(gens[count].get())->setConfig(config);
    }
    gens[count]->Init(); // TODO: move this to multi-threaded
    if (mTriggerModes[count] != o2::eventgen::Generator::kTriggerOFF) {
      gens[count]->setTriggerMode(mTriggerModes[count]);
      LOG(info) << "Setting Trigger mode of generator " << gen << " to: " << mTriggerModes[count];
      o2::eventgen::Trigger trigger = nullptr;
      o2::eventgen::DeepTrigger deeptrigger = nullptr;
      int nTriggersSet = 0;
      for (int trg = 0; trg < mTriggerMacros[count].size(); trg++) {
        // an empty function name is derived from the macro file name by GetFromMacro
        if (mTriggerMacros[count][trg].empty()) {
          continue;
        }
        std::string expandedMacro = o2::utils::expandShellVarsInFileName(mTriggerMacros[count][trg]);
        LOG(info) << "Setting trigger " << trg << " of generator " << gen << " with following parameters";
        LOG(info) << "Macro filename: " << expandedMacro;
        LOG(info) << "Function name: " << mTriggerFuncs[count][trg];
        trigger = o2::conf::GetFromMacro<o2::eventgen::Trigger>(expandedMacro, mTriggerFuncs[count][trg], "o2::eventgen::Trigger", "trigger");
        if (!trigger) {
          LOG(info) << "Trying to retrieve a \'o2::eventgen::DeepTrigger\' type";
          deeptrigger = o2::conf::GetFromMacro<o2::eventgen::DeepTrigger>(expandedMacro, mTriggerFuncs[count][trg], "o2::eventgen::DeepTrigger", "deeptrigger");
        }
        if (!trigger && !deeptrigger) {
          LOG(fatal) << "Failed to retrieve trigger " << trg << " of generator " << gen << ": problem with configuration";
          return false;
        } else {
          LOG(info) << "Trigger " << trg << " of generator " << gen << " successfully set";
        }
        if (trigger) {
          gens[count]->addTrigger(trigger);
        } else {
          gens[count]->addDeepTrigger(deeptrigger);
        }
        ++nTriggersSet;
      }
      if (nTriggersSet == 0) {
        LOG(fatal) << "Trigger mode set for generator " << gen << " but no trigger macro given";
        return false;
      }
    }
    count++;
  }
  // A sub-generator ID identifies an entry of the generators list rather than a single generator:
  // an entry can be served by several generators (a cocktail) or share one with another entry (a
  // 'ref'). Descriptions are therefore registered per entry, under the ID that entry reports, so
  // that every ID written to the event header has one. Entries sharing an ID (a 'ref' and the
  // entry it points to) are served by the same generators, and addSubGenerator keeps the first.
  for (size_t entry = 0; entry < mGroups.size(); ++entry) {
    std::string description;
    for (const auto generator : mGroups[entry]) {
      if (!description.empty()) {
        description += "+";
      }
      description += mGens[generator];
    }
    LOG(debug) << "Sub-generator " << mGroupSubGenIds[entry] << " (entry " << entry << "): " << description;
    addSubGenerator(mGroupSubGenIds[entry], description);
  }

  // Label for groups: concatenation of the names of the generators in the group, separated by '+'.
  // Currently used only if randomisation is enabled
  auto groupLabel = [this](int k) {
    std::string label;
    for (auto subIndex : mGroups[k]) {
      if (!label.empty()) {
        label += "+";
      }
      label += (mConfigs[subIndex] == "" ? mGens[subIndex] : mConfigs[subIndex]);
    }
    return label;
  };
  if (mRandomize) {
    if (std::all_of(mFractions.begin(), mFractions.end(), [](int i) { return i == 1; })) {
      LOG(info) << "Full randomisation of generators order";
    } else {
      LOG(info) << "Randomisation based on fractions";
      int allfracs = 0;
      for (auto& f : mFractions) {
        allfracs += f;
      }
      // Assign new rng fractions
      float sum = 0;
      float chance = 0;
      for (int k = 0; k < mFractions.size(); k++) {
        if (mFractions[k] == 0) {
          // Generator will not be used if fraction is 0
          mRngFractions.push_back(-1);
          LOG(info) << "Generator " << groupLabel(k) << " will not be used";
        } else {
          chance = static_cast<float>(mFractions[k]) / allfracs;
          sum += chance;
          mRngFractions.push_back(sum);
          LOG(info) << "Generator " << groupLabel(k) << " has a " << chance * 100 << "% chance of being used";
        }
      }
    }
  } else {
    LOG(info) << "Generators will be used in sequence, following provided fractions";
  }

  mGenIsInitialized.resize(gens.size(), false);
  if (mGenerationMode == GenMode::kParallel) {
    // in parallel mode we just use one queue --> collaboration
    mResultQueue.resize(1);
  } else {
    // in sequential mode we have one queue per generator
    mResultQueue.resize(gens.size());
  }
  // Create a task arena with a specified number of threads.
  // Workers beyond the number of generators defined in the JSON are
  // never busy so a cap is applied to avoid wasting resources
  const int requestedWorkers = GeneratorHybridParam::Instance().num_workers;
  const int nWorkers = std::max(1, std::min(requestedWorkers, static_cast<int>(gens.size())));
  if (nWorkers != requestedWorkers) {
    LOG(info) << "GeneratorHybrid.num_workers = " << requestedWorkers << " adjusted to " << nWorkers
              << " (number of generators: " << gens.size() << ")";
  }
  mTaskArena.initialize(nWorkers);

  // the process task function actually calls event generation
  // when it is done it notifies the outside world by pushing it's index into an appropriate queue
  // This should be a lambda, which can be given at TaskPool creation time
  auto process_generator_task = [this](std::vector<std::shared_ptr<o2::eventgen::Generator>> const& generatorvec, int task) {
    LOG(debug) << "Starting eventgen for task " << task;
    auto& generator = generatorvec[task];
    if (!mStopFlag) {
      // TODO: activate this once we are use Init is threadsafe
      // if (!mGenIsInitialized[task]) {
      //   if(!generator->Init()) {
      //     LOG(error) << "failed to init generator " << task;
      //   }
      //   mGenIsInitialized[task] = true;
      // }
    }
    bool isTriggered = false;
    while (!isTriggered && !mStopFlag) {
      generator->clearParticles();
      generator->generateEvent();
      generator->importParticles();
      isTriggered = generator->triggerEvent();
    }
    LOG(debug) << "eventgen finished for task " << task;
    if (!mStopFlag) {
      if (mGenerationMode == GenMode::kParallel) {
        mResultQueue[0].push(task);
      } else {
        mResultQueue[task].push(task);
      }
    }
  };

  // fundamental tbb thread-worker function
  auto worker_function = [this, process_generator_task]() {
    // we increase the reference count in the generator pointers
    // by making a copy of the vector. In this way we ensure that the lifetime
    // of the generators is no shorter than the lifetime of the thread for this worker function
    auto generators_copy = gens;

    while (!mStopFlag) {
      int task;
      if (mInputTaskQueue.try_pop(task)) {
        process_generator_task(generators_copy, task); // Process the task
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(10)); // Wait if no task
      }
    }
  };

  // let the TBB task system run in it's own thread
  mTBBTaskPoolRunner = std::thread([this, worker_function]() { mTaskArena.execute([&]() { tbb::parallel_for(0, mTaskArena.max_concurrency(), [&](int) { worker_function(); }); }); });
  // NOTE: thread deliberately NOT detached. We never wait for it during the run, but the
  // pool must be joined in the destructor before the queues and the arena are destroyed.

  // let's also push initial generation tasks for each event generator
  for (size_t genindex = 0; genindex < gens.size(); ++genindex) {
    mInputTaskQueue.push(genindex);
    mTasksStarted++;
  }
  mIsInitialized = true;
  return Generator::Init();
}

bool GeneratorHybrid::generateEvent()
{
  if (!mIsInitialized) {
    Init();
  }
  if (mGenerationMode == GenMode::kParallel) {
    mIndex = -1;           // this means any index is welcome
    notifySubGenerator(0); // we shouldn't distinguish the sub-gen ids
  } else {
    // Order randomisation or sequence of generators
    // following provided fractions, if not generators are used in proper sequence
    // Order randomisation or sequence of generators
    // following provided fractions. If not available generators will be used sequentially
    if (mRandomize) {
      if (mRngFractions.size() != 0) {
        // Generate number between 0 and 1
        float rnum = gRandom->Rndm();
        // Find generator index
        for (int k = 0; k < mRngFractions.size(); k++) {
          if (rnum <= mRngFractions[k]) {
            mIndex = k;
            break;
          }
        }
      } else {
        mIndex = gRandom->Integer(mFractions.size());
      }
    } else {
      while (mFractions[mCurrentFraction] == 0 || mseqCounter == mFractions[mCurrentFraction]) {
        if (mFractions[mCurrentFraction] != 0) {
          mseqCounter = 0;
        }
        mCurrentFraction = (mCurrentFraction + 1) % mFractions.size();
      }
      mIndex = mCurrentFraction;
    }
    notifySubGenerator(mGroupSubGenIds[mIndex]);
  }
  return true;
}

bool GeneratorHybrid::importParticles()
{
  int genIndex = -1;
  if (mIndex == -1) {
    // this means parallel mode ---> we have a common queue
    mResultQueue[0].pop(genIndex);
  } else if (!mCocktailMode) {
    // need to pop from the queue of the generator serving this entry of the list
    mResultQueue[mGroups[mIndex].front()].pop(genIndex);
  }
  // in cocktail mode the events of the group members are popped one by one while they are
  // imported, so that one generator shared by two members of the same group can serve both

  auto unit_transformer = [](auto& p, auto pos_unit, auto time_unit, auto en_unit, auto mom_unit) {
    p.SetMomentum(p.Px() * mom_unit, p.Py() * mom_unit, p.Pz() * mom_unit, p.Energy() * en_unit);
    p.SetProductionVertex(p.Vx() * pos_unit, p.Vy() * pos_unit, p.Vz() * pos_unit, p.T() * time_unit);
  };

  auto index_transformer = [](auto& p, int offset) {
    for (int i = 0; i < 2; ++i) {
      if (p.GetMother(i) != -1) {
        const auto newindex = p.GetMother(i) + offset;
        p.SetMother(i, newindex);
      }
    }
    if (p.GetNDaughters() > 0) {
      for (int i = 0; i < 2; ++i) {
        const auto newindex = p.GetDaughter(i) + offset;
        p.SetDaughter(i, newindex);
      }
    }
  };

  // Clear particles and event header
  mParticles.clear();
  // event header of underlying generator must be fully reset
  // this is important when using event pools where the full header information is forwarded from the generator
  // otherwise some events might have mixed header information from different generators
  mMCEventHeader.Reset();
  // Once the event budget is exhausted there is no further event to prepare, and re-queueing a
  // sub-generator would start an event nobody consumes and that stop() then has to wait for
  const bool queueNextEvent = getTotalNEvents() == 0 || mEventCounter + 1 < getTotalNEvents();
  if (mCocktailMode) {
    // in cocktail mode we need to merge the particles from the different generators
    const auto& group = mGroups[mIndex];
    for (size_t pos = 0; pos < group.size(); ++pos) {
      const auto member = group[pos];
      int subIndex = -1;
      // wait for the event of this generator; the queue index is the generator index
      mResultQueue[member].pop(subIndex);
      if (!mIsHyperloop) {
        LOG(info) << "Getting generator " << mGens[subIndex] << " from cocktail group " << mIndex;
        LOG(info) << "Importing particles for task " << subIndex;
      }
      auto subParticles = gens[subIndex]->getParticles();

      auto time_unit = gens[subIndex]->getTimeUnit();
      auto pos_unit = gens[subIndex]->getPositionUnit();
      auto mom_unit = gens[subIndex]->getMomentumUnit();
      auto energy_unit = gens[subIndex]->getEnergyUnit();

      // The particles carry mother and daughter indices, which are relative
      // to the sub-generator. We need to adjust these indices to reflect that particles
      // are now embedded into a cocktail.
      auto offset = mParticles.size();
      for (auto& p : subParticles) {
        // apply the mother-daugher index transformation
        index_transformer(p, offset);
        // apply unit transformation of sub-generator
        unit_transformer(p, pos_unit, time_unit, energy_unit, mom_unit);
      }

      mParticles.insert(mParticles.end(), subParticles.begin(), subParticles.end());
      // first generator of the cocktail is used as reference to update the event header information
      if (mHeaderGeneratorIndex == -1) {
        gens[subIndex]->updateHeader(&mMCEventHeader);
        mHeaderGeneratorIndex = subIndex; // store index of generator updating the header
      }
      // One generator can serve several members of the same group on the reference/label mechanism,
      // and each of them consumes one event of it. The remaining members would then wait forever for an event nobody
      // prepares, so such a generator is queued again even when the event budget is over.
      // The event is consumed before this loop ends, hence nothing is left running.
      const bool neededAgainInThisGroup = std::find(group.begin() + pos + 1, group.end(), member) != group.end();
      if (queueNextEvent || neededAgainInThisGroup) {
        mInputTaskQueue.push(subIndex);
        mTasksStarted++;
      }
    }
  } else {
    if (!mIsHyperloop) {
      LOG(info) << "Importing particles for task " << genIndex;
    }
    // at this moment the mIndex-th generator is ready to be used
    mParticles = gens[genIndex]->getParticles();

    auto time_unit = gens[genIndex]->getTimeUnit();
    auto pos_unit = gens[genIndex]->getPositionUnit();
    auto mom_unit = gens[genIndex]->getMomentumUnit();
    auto energy_unit = gens[genIndex]->getEnergyUnit();

    // transform units to units of the hybrid generator
    for (auto& p : mParticles) {
      // apply unit transformation
      unit_transformer(p, pos_unit, time_unit, energy_unit, mom_unit);
    }

    // fetch the event Header information from the underlying generator
    gens[genIndex]->updateHeader(&mMCEventHeader);
    mHeaderGeneratorIndex = genIndex; // store index of generator updating the header
    if (queueNextEvent) {
      mInputTaskQueue.push(genIndex);
      mTasksStarted++;
    }
  }

  mseqCounter++;
  mEventCounter++;
  if (mEventCounter == getTotalNEvents()) {
    LOG(info) << "HybridGen: Stopping TBB task pool";
    mStopFlag = true;
  }

  return true;
}

void GeneratorHybrid::updateHeader(o2::dataformats::MCEventHeader* eventHeader)
{
  if (eventHeader) {
    // Overwrite current vertex information to the underlying generator header,
    // otherwise the info will be dropped when copying the FairMCEventHeader part of the header
    mMCEventHeader.SetVertex(eventHeader->GetX(), eventHeader->GetY(), eventHeader->GetZ());
    mHeaderGeneratorIndex = -1; // reset header generator index for next event
    // Forward the base class fields from FairMCEventHeader
    static_cast<FairMCEventHeader&>(*eventHeader) = static_cast<FairMCEventHeader&>(mMCEventHeader);
    // Copy the key-value store info
    eventHeader->copyInfoFrom(mMCEventHeader);

    // put additional information about
    eventHeader->putInfo<std::string>("forwarding-generator", "HybridGen");
  }
}

template <typename T>
std::string GeneratorHybrid::jsonValueToString(const T& value)
{
  rapidjson::StringBuffer buffer;
  rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
  value.Accept(writer);
  return buffer.GetString();
}

Bool_t GeneratorHybrid::confSetter(const auto& gen)
{
  std::string name = gen["name"].GetString();
  mInputGens.push_back(name);
  if (gen.HasMember("config")) {
    if (name == "boxgen") {
      const auto& boxconf = gen["config"];
      auto boxConfig = TBufferJSON::FromJSON<o2::eventgen::BoxGenConfig>(jsonValueToString(boxconf).c_str());
      mBoxGenConfigs.push_back(std::move(boxConfig));
      mConfigs.push_back("boxgen_" + std::to_string(mBoxGenConfigs.size() - 1));
    } else if (name == "pythia8") {
      const auto& pythia8conf = gen["config"];
      auto pythia8Config = TBufferJSON::FromJSON<o2::eventgen::Pythia8GenConfig>(jsonValueToString(pythia8conf).c_str());
      mPythia8GenConfigs.push_back(std::move(pythia8Config));
      mConfigs.push_back("pythia8_" + std::to_string(mPythia8GenConfigs.size() - 1));
    } else if (name == "evtpool") {
      const auto& o2kineconf = gen["config"];
      auto poolConfig = TBufferJSON::FromJSON<o2::eventgen::EventPoolGenConfig>(jsonValueToString(o2kineconf).c_str());
      mEventPoolConfigs.push_back(*poolConfig);
      mConfigs.push_back("evtpool_" + std::to_string(mEventPoolConfigs.size() - 1));
    } else if (name == "external") {
      const auto& extconf = gen["config"];
      auto extConfig = TBufferJSON::FromJSON<o2::eventgen::ExternalGenConfig>(jsonValueToString(extconf).c_str());
      mExternalGenConfigs.push_back(std::move(extConfig));
      mConfigs.push_back("external_" + std::to_string(mExternalGenConfigs.size() - 1));
    } else if (name == "hepmc") {
      const auto& genconf = gen["config"];
      const auto& cmdconf = genconf["configcmd"];
      const auto& hepmcconf = genconf["confighepmc"];
      auto cmdConfig = TBufferJSON::FromJSON<o2::eventgen::FileOrCmdGenConfig>(jsonValueToString(cmdconf).c_str());
      auto hepmcConfig = TBufferJSON::FromJSON<o2::eventgen::HepMCGenConfig>(jsonValueToString(hepmcconf).c_str());
      mFileOrCmdGenConfigs.push_back(std::move(cmdConfig));
      mHepMCGenConfigs.push_back(std::move(hepmcConfig));
      mConfigs.push_back("hepmc_" + std::to_string(mFileOrCmdGenConfigs.size() - 1));
    } else {
      mConfigs.push_back("");
    }
  } else {
    if (name == "boxgen" || name == "pythia8" || name == "external" || name == "hepmc") {
      LOG(fatal) << "No configuration provided for generator " << name;
      return false;
    } else {
      mConfigs.push_back("");
    }
  }
  if (gen.HasMember("triggers")) {
    const auto& trigger = gen["triggers"];
    auto trigger_specs = [this, &trigger]() {
      mTriggerMacros.push_back({});
      mTriggerFuncs.push_back({});
      if (trigger.HasMember("specs")) {
        for (auto& spec : trigger["specs"].GetArray()) {
          if (spec.HasMember("macro")) {
            const auto& macro = spec["macro"].GetString();
            if (!(strcmp(macro, "") == 0)) {
              mTriggerMacros.back().push_back(macro);
            } else {
              mTriggerMacros.back().push_back("");
            }
          } else {
            mTriggerMacros.back().push_back("");
          }
          if (spec.HasMember("function")) {
            const auto& function = spec["function"].GetString();
            if (!(strcmp(function, "") == 0)) {
              mTriggerFuncs.back().push_back(function);
            } else {
              mTriggerFuncs.back().push_back("");
            }
          } else {
            mTriggerFuncs.back().push_back("");
          }
        }
      } else {
        mTriggerMacros.back().push_back("");
        mTriggerFuncs.back().push_back("");
      }
    };
    if (trigger.HasMember("mode")) {
      const auto& trmode = trigger["mode"].GetString();
      if (strcmp(trmode, "or") == 0) {
        mTriggerModes.push_back(o2::eventgen::Generator::kTriggerOR);
        trigger_specs();
      } else if (strcmp(trmode, "and") == 0) {
        mTriggerModes.push_back(o2::eventgen::Generator::kTriggerAND);
        trigger_specs();
      } else if (strcmp(trmode, "off") == 0) {
        mTriggerModes.push_back(o2::eventgen::Generator::kTriggerOFF);
        mTriggerMacros.push_back({""});
        mTriggerFuncs.push_back({""});
      } else {
        LOG(warn) << "Wrong trigger mode provided for generator " << name << ", keeping trigger OFF";
        mTriggerModes.push_back(o2::eventgen::Generator::kTriggerOFF);
        mTriggerMacros.push_back({""});
        mTriggerFuncs.push_back({""});
      }
    } else {
      LOG(warn) << "No trigger mode provided for generator " << name << ", turning trigger OFF";
      mTriggerModes.push_back(o2::eventgen::Generator::kTriggerOFF);
      mTriggerMacros.push_back({""});
      mTriggerFuncs.push_back({""});
    }
  } else {
    mTriggerModes.push_back(o2::eventgen::Generator::kTriggerOFF);
    mTriggerMacros.push_back({""});
    mTriggerFuncs.push_back({""});
  }
  return true;
}

Bool_t GeneratorHybrid::parseJSON(const std::string& path)
{
  auto expandedPath = o2::utils::expandShellVarsInFileName(path);
  // Check if configuration file exists
  if (gSystem->AccessPathName(expandedPath.c_str())) {
    LOG(fatal) << "Configuration file " << expandedPath << " for hybrid generator does not exist";
    return false;
  }
  // Parse JSON file to build map
  std::ifstream fileStream(expandedPath, std::ios::in);
  if (!fileStream.is_open()) {
    LOG(error) << "Cannot open " << expandedPath;
    return false;
  }
  rapidjson::IStreamWrapper isw(fileStream);
  rapidjson::Document doc;
  doc.ParseStream(isw);
  if (doc.HasParseError()) {
    LOG(error) << "Error parsing provided json file " << expandedPath;
    LOG(error) << "  - Error -> " << rapidjson::GetParseError_En(doc.GetParseError());
    return false;
  }

  // check if there is a mode field
  if (doc.HasMember("mode")) {
    const auto& mode = doc["mode"].GetString();
    if (strcmp(mode, "sequential") == 0) {
      // events are generated in the order given by fractions or random weight
      mGenerationMode = GenMode::kSeq;
    }
    if (strcmp(mode, "parallel") == 0) {
      // events are generated fully in parallel and the order will be random
      // this is mainly for event pool generation or mono-type generators
      mGenerationMode = GenMode::kParallel;
      LOG(info) << "Setting mode to parallel";
    }
  }

  // Put the generator names in mInputGens
  if (doc.HasMember("generators")) {
    // A generator, or a whole cocktail, can be given a name with 'label' and reused by any later
    // entry with {"ref": "<label>"}. A referring entry does not configure a new generator: it is
    // served by the very same one and it reports its sub-generator ID.
    struct LabelledEntry {
      std::vector<int> generators; // the generators declared under the label
      int subGenId;                // ID reported by the labelled entry; -1 if the label is on a
                                   // cocktail member, which has no ID of its own (see below)
    };
    std::unordered_map<std::string, LabelledEntry> labelled;
    // declares the label of an entry, if it has one
    auto declareLabel = [&labelled](const auto& gen, const std::vector<int>& generators, int subGenId) {
      if (!gen.HasMember("label")) {
        return true;
      }
      if (!gen["label"].IsString() || gen["label"].GetStringLength() == 0) {
        LOG(fatal) << "The 'label' of a generator entry must be a non-empty string";
        return false;
      }
      std::string label = gen["label"].GetString();
      if (!labelled.emplace(label, LabelledEntry{generators, subGenId}).second) {
        LOG(fatal) << "Label '" << label << "' is declared by more than one generator entry";
        return false;
      }
      LOG(debug) << "Generator entry labelled '" << label << R"(' can be reused with {"ref": ")" << label << "\"}";
      return true;
    };
    // resolves the 'ref' of an entry to the label it points to
    auto resolveRef = [&labelled](const auto& gen) -> const LabelledEntry* {
      for (const auto& member : {"name", "config", "triggers", "cocktail", "label"}) {
        if (gen.HasMember(member)) {
          LOG(fatal) << "A 'ref' generator entry must not define '" << member
                     << "': it reuses the referenced generator exactly as it is declared";
          return nullptr;
        }
      }
      if (!gen["ref"].IsString()) {
        LOG(fatal) << "The 'ref' of a generator entry must be a string";
        return nullptr;
      }
      const auto target = labelled.find(gen["ref"].GetString());
      if (target == labelled.end()) {
        LOG(fatal) << "Generator entry refers to '" << gen["ref"].GetString()
                   << "', which is not the label of any entry declared before it";
        return nullptr;
      }
      return &target->second;
    };
    const auto& gens = doc["generators"];
    for (const auto& gen : gens.GetArray()) {
      mGroups.push_back({});
      // by default an entry reports its own position in the generators list as sub-generator ID
      mGroupSubGenIds.push_back(mGroups.size() - 1);
      if (gen.HasMember("ref")) {
        const auto* target = resolveRef(gen);
        if (!target) {
          return false;
        }
        // the entry is served by the generators of the entry it points to.
        // It reports its sub-generator ID as well, unless the label is on a cocktail
        // member (-1), which has no ID to pass on and leaves this entry with its own
        mGroups.back() = target->generators;
        if (target->subGenId >= 0) {
          mGroupSubGenIds.back() = target->subGenId;
        }
        LOG(debug) << "Generator entry " << mGroups.size() - 1 << " reuses the generator(s) labelled '"
                   << gen["ref"].GetString() << "'";
        if (mGenerationMode == GenMode::kParallel) {
          LOG(warn) << "In parallel mode the generators collaborate on a single stream of events and the "
                    << "entries of the generators list are not used one by one: a 'ref' entry has no effect";
        }
      } else if (gen.HasMember("cocktail")) {
        // Check if gen is an array (cocktail mode)
        mCocktailMode = true;
        for (const auto& subgen : gen["cocktail"].GetArray()) {
          if (subgen.HasMember("ref")) {
            const auto* target = resolveRef(subgen);
            if (!target) {
              return false;
            }
            if (target->generators.size() != 1) {
              LOG(fatal) << "A cocktail member refers to '" << subgen["ref"].GetString()
                         << "', which is a cocktail itself: cocktails cannot be nested";
              return false;
            }
            mGroups.back().push_back(target->generators.front());
          } else if (confSetter(subgen)) {
            mGroups.back().push_back(mInputGens.size() - 1);
            // Sub-generator IDs are assigned per entry of the 'generators' list, and a cocktail
            // member is not an entry of its own.
            if (!declareLabel(subgen, {mGroups.back().back()}, -1)) {
              return false;
            }
          } else {
            return false;
          }
        }
        if (!declareLabel(gen, mGroups.back(), mGroupSubGenIds.back())) {
          return false;
        }
      } else {
        if (!confSetter(gen)) {
          return false;
        }
        // Groups are created in case cocktail mode is activated, this way
        // cocktails can be declared anywhere in the JSON file, without the need
        // of grouping single generators. If no cocktail is defined
        // groups will be ignored nonetheless.
        mGroups.back().push_back(mInputGens.size() - 1);
        if (!declareLabel(gen, mGroups.back(), mGroupSubGenIds.back())) {
          return false;
        }
      }
    }
  }

  // parallel mode takes each event from one shared queue and never collects the members of a cocktail
  if (mGenerationMode == GenMode::kParallel && mCocktailMode) {
    LOG(fatal) << "Cocktails cannot be used in parallel mode: use the sequential mode";
    return false;
  }

  // Without cocktails every entry is served by exactly one generator, and a 'ref' entry makes the
  // position of an entry in the list differ from the index of that generator. Reporting the index
  // keeps the IDs of such a configuration the same as those of the equivalent one without any
  // 'ref', instead of leaving gaps where the referring entries are.
  if (!mCocktailMode) {
    for (size_t entry = 0; entry < mGroups.size(); ++entry) {
      mGroupSubGenIds[entry] = mGroups[entry].front();
    }
  }

  // Get fractions and put them in mFractions
  if (doc.HasMember("fractions")) {
    const auto& fractions = doc["fractions"];
    for (const auto& frac : fractions.GetArray()) {
      if (!frac.IsInt()) {
        LOG(fatal) << "Fractions must be integers. Wrong type found in JSON";
        return false;
      }
      mFractions.push_back(frac.GetInt());
    }
  } else {
    // Set fractions to unity for all generators in case they are not provided
    const auto& gens = doc["generators"];
    for (const auto& gen : gens.GetArray()) {
      mFractions.push_back(1);
    }
  }
  return true;
}

} // namespace eventgen
} // namespace o2

ClassImp(o2::eventgen::GeneratorHybrid);

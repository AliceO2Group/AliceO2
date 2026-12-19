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

/// @author Sandro Wenzel

#include "O2HitMerger.h"
#include <memory>
#include <string>
#include <type_traits>
#include <fairmq/Message.h>
#include <fairmq/Device.h>
#include <fairlogger/Logger.h>
#include <SimulationDataFormat/MCEventHeader.h>
#include <DetectorsBase/Stack.h>
#include <DetectorsBase/TrackTransportTruth.h>
#include <SimulationDataFormat/StackParam.h>
#include <CommonUtils/ConfigurableParam.h>
#include <numeric>
#include <locale>
#include <SimulationDataFormat/PrimaryChunk.h>
#include <DetectorsCommonDataFormats/DetID.h>
#include <DetectorsCommonDataFormats/DetectorNameConf.h>
#include <gsl/gsl>
#include <TFile.h>
#include <TMemFile.h>
#include <TTree.h>
#include <TString.h>
#include <TSystem.h>
#include <TROOT.h>
#include <memory>
#include <TMessage.h>
#include <fairmq/Parts.h>
#include <ctime>
#include <TStopwatch.h>
#include <sstream>
#include <cassert>
#include "FairSystemInfo.h"

#include "PrimaryServerState.h"
#include <SimConfig/SimConfig.h>
#include <TPCSimulation/Detector.h>
#include <ITSSimulation/Detector.h>
#include <MFTSimulation/Detector.h>
#include <EMCALSimulation/Detector.h>
#include <TOFSimulation/Detector.h>
#include <TRDSimulation/Detector.h>
#include <FT0Simulation/Detector.h>
#include <FV0Simulation/Detector.h>
#include <FDDSimulation/Detector.h>
#include <HMPIDSimulation/Detector.h>
#include <PHOSSimulation/Detector.h>
#include <CPVSimulation/Detector.h>
#include <MCHSimulation/Detector.h>
#include <MIDSimulation/Detector.h>
#include <ZDCSimulation/Detector.h>
#include <FOCALSimulation/Detector.h>
#include <ExternalDetectors/ExternalDetector.h>

#include "CommonUtils/ShmManager.h"
#include <map>
#include <vector>
#include <list>
#include <csignal>
#include <mutex>
#include <atomic>
#include <filesystem>
#include <functional>

#include "SimPublishChannelHelper.h"

#ifdef ENABLE_UPGRADES
#include <TRKSimulation/Detector.h>
#include <FT3Simulation/Detector.h>
#include <FCTSimulation/Detector.h>
#include <ITS3Simulation/DescriptorInnerBarrelITS3.h>
#include <IOTOFSimulation/Detector.h>
#include <RICHSimulation/Detector.h>
#include <ECalSimulation/Detector.h>
#include <MI3Simulation/Detector.h>
#include <FD3Simulation/Detector.h>
#endif

#include <tbb/concurrent_unordered_map.h>
#include <thread>

namespace o2
{
namespace devices
{

namespace
{
// Function communicating to primary particle server that it is now safe to shutdown.
// From the perspective of o2-sim, this is the case when all configs have been propagated and the system
// is running ok: For instance after the HitMerger is initialized and got it's first data from Geant workers.
bool primaryServer_sendShutdownPermission(fair::mq::Channel& channel)
{
  std::unique_ptr<fair::mq::Message> request(channel.NewSimpleMessage((int)o2::O2PrimaryServerInfoRequest::AllowShutdown));
  std::unique_ptr<fair::mq::Message> reply(channel.NewMessage());

  int timeoutinMS = 100;
  if (channel.Send(request, timeoutinMS) > 0) {
    LOG(info) << "Sending Shutdown permission to particle server";
    if (channel.Receive(reply, timeoutinMS) > 0) {
      // the answer is a simple ack with a status code
      LOG(info) << "Shutdown permission was acknowledged";
    } else {
      LOG(error) << "No answer received within " << timeoutinMS << "ms\n";
      return false;
    }
    return true;
  }
  return false;
}
} // namespace

O2HitMerger::O2HitMerger()
{
  mTimer.Start();
  mInitialOutputDir = std::filesystem::current_path().string();
  mCurrentOutputDir = mInitialOutputDir;
}

O2HitMerger::~O2HitMerger()
{
  FairSystemInfo sysinfo;
  LOG(info) << "TIME-STAMP " << mTimer.RealTime() << "\t";
  mTimer.Continue();
  LOG(info) << "MEM-STAMP " << sysinfo.GetCurrentMemory() / (1024. * 1024) << " "
            << sysinfo.GetMaxMemory() << " MB\n";
}

void O2HitMerger::InitTask()
{
  LOG(info) << "INIT HIT MERGER";
  ROOT::EnableThreadSafety();

  std::string outfilename("o2sim_merged_hits.root"); // default name
  // query the sim config ... which is used to extract the filenames
  if (o2::querySimConfig(GetChannels().at("o2sim-primserv-info").at(0))) {
    outfilename = o2::base::NameConf::getMCKinematicsFileName(o2::conf::SimConfig::Instance().getOutPrefix().c_str());
    mNExpectedEvents = o2::conf::SimConfig::Instance().getNEvents();
  } else {
    // we didn't manage to get a configuration --> better to fail
    LOG(fatal) << "No configuration received. Aborting";
  }
  // querySimConfig transfers SimConfigData, but does not initialize the
  // ConfigurableParam values in this process. Use the same precedence as workers.
  const auto& simData = o2::conf::SimConfig::Instance().getConfigData();
  if (!simData.mConfigFile.empty()) {
    o2::conf::ConfigurableParam::updateFromFile(simData.mConfigFile);
  }
  o2::conf::ConfigurableParam::updateFromString(simData.mKeyValueTokens);
  initTransportScoreCsv(o2::conf::SimConfig::Instance().getOutPrefix());
  mAsService = o2::conf::SimConfig::Instance().asService();
  mForwardKine = o2::conf::SimConfig::Instance().forwardKine();
  mWriteToDisc = o2::conf::SimConfig::Instance().writeToDisc();

  mOutFileName = outfilename.c_str();
  if (mWriteToDisc) {
    mOutFile = new TFile(outfilename.c_str(), "RECREATE");
    mOutTree = new TTree("o2sim", "o2sim");
    mOutTree->SetDirectory(mOutFile);

    mMCHeaderOnlyOutFile = new TFile(o2::base::NameConf::getMCHeadersFileName(o2::conf::SimConfig::Instance().getOutPrefix().c_str()).c_str(), "RECREATE");
    mMCHeaderTree = new TTree("o2sim", "o2sim");
    mMCHeaderTree->SetDirectory(mMCHeaderOnlyOutFile);
  }
  // detectors init only once
  if (mDetectorInstances.size() == 0) {
    initDetInstances();
    // has to be after init of Detectors
    o2::utils::ShmManager::Instance().attachToGlobalSegment();
    initHitFiles(o2::conf::SimConfig::Instance().getOutPrefix());
  }

  // init pipe
  auto pipeenv = getenv("ALICE_O2SIMMERGERTODRIVER_PIPE");
  if (pipeenv) {
    mPipeToDriver = atoi(pipeenv);
    LOG(info) << "ASSIGNED PIPE HANDLE " << mPipeToDriver;
  } else {
    LOG(warning) << "DID NOT FIND ENVIRONMENT VARIABLE TO INIT PIPE";
  }

  // if no data to expect we shut down the device NOW since it would otherwise hang
  if (mNExpectedEvents == 0) {
    if (mAsService) {
      waitForControlInput();
    } else {
      LOG(info) << "NOT EXPECTING ANY DATA; SHUTTING DOWN";
      raise(SIGINT);
    }
  }
}

void O2HitMerger::initTransportScoreCsv(const std::string& prefix)
{
  if (mTransportScoreCsv.is_open()) {
    mTransportScoreCsv.close();
  }
  mTransportScoreCsv.clear();
  mTransportScoreEventEntry = 0;
  const auto& param = o2::sim::StackParam::Instance();
  if (!param.transportPrimaryOnnxShadow || param.transportPrimaryOnnxCsv.empty()) {
    return;
  }
  if (param.transportPrimary != "onnx" || param.pruneKine || !param.storeSecondaries) {
    throw std::runtime_error("Transport-score CSV needs ONNX shadow mode with all kinematics retained");
  }
  mTransportScorePrefix = prefix;
  mTransportModelLabel = param.transportPrimaryOnnxModelLabel.empty() ? (param.transportPrimaryOnnxModelFile.empty() ? param.transportPrimaryOnnxCCDBPath : param.transportPrimaryOnnxModelFile) : param.transportPrimaryOnnxModelLabel;
  const auto filename = param.transportPrimaryOnnxCsv == "auto" ? prefix + "_transport_scores.csv" : param.transportPrimaryOnnxCsv;
  const auto parent = std::filesystem::path(filename).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  mTransportScoreCsv.open(filename, std::ios::out | std::ios::trunc);
  mTransportScoreCsv.imbue(std::locale::classic());
  if (!mTransportScoreCsv) {
    throw std::runtime_error("Cannot open transport-score CSV " + filename);
  }
  o2::data::detail::writeTransportCsvHeader(mTransportScoreCsv);
  mTransportScoreCsv.flush();
  if (!mTransportScoreCsv) {
    throw std::runtime_error("Cannot write transport-score CSV header " + filename);
  }
  LOG(info) << "Shadow scores and full transport-subtree truth will be written to " << filename
            << "; CSV rows=" << (param.transportPrimaryOnnxCsvRootsOnly ? "simulation roots only" : "all tracks");
  if (o2::conf::SimConfig::Instance().isFilterOutNoHitEvents()) {
    LOG(warning) << "Keeping zero-hit events for unbiased shadow CSV evaluation";
  }
}

bool O2HitMerger::setWorkingDirectory(std::string const& dir)
{
  namespace fs = std::filesystem;

  // sets the output directory where simulation files are produced
  // and creates it when it doesn't exist already

  // 2 possibilities:
  // a) dir is relative dir. Then we interpret it as relative to the initial
  //    base directory
  // b) or dir is itself absolut.
  try {
    fs::current_path(fs::path(mInitialOutputDir)); // <--- to make sure relative start is always the same
    if (!dir.empty()) {
      auto absolutePath = fs::absolute(fs::path(dir));
      if (!fs::exists(absolutePath)) {
        if (!fs::create_directory(absolutePath)) {
          LOG(error) << "Could not create directory " << absolutePath.string();
          return false;
        }
      }
      // set the current path
      fs::current_path(absolutePath.string().c_str());
      mCurrentOutputDir = fs::current_path().string();
    }
    LOG(info) << "FINAL PATH " << mCurrentOutputDir;
  } catch (std::exception e) {
    LOG(error) << " could not change path to " << dir;
  }
  return true;
}

bool O2HitMerger::ReInit(o2::conf::SimReconfigData const& reconfig)
{
  if (reconfig.stop) {
    return false;
  }
  if (!setWorkingDirectory(reconfig.outputDir)) {
    return false;
  }

  std::string outfilename("o2sim_merged_hits.root"); // default name
  outfilename = o2::base::NameConf::getMCKinematicsFileName(reconfig.outputPrefix);
  mNExpectedEvents = reconfig.nEvents;
  mOutFileName = outfilename.c_str();
  if (mWriteToDisc) {
    mOutFile = new TFile(outfilename.c_str(), "RECREATE");
    mOutTree = new TTree("o2sim", "o2sim");
    mOutTree->SetDirectory(mOutFile);

    mMCHeaderOnlyOutFile = new TFile(o2::base::NameConf::getMCHeadersFileName(reconfig.outputPrefix).c_str(), "RECREATE");
    mMCHeaderTree = new TTree("o2sim", "o2sim");
    mMCHeaderTree->SetDirectory(mMCHeaderOnlyOutFile);
  }
  initTransportScoreCsv(reconfig.outputPrefix);

  // reinit detectorInstance files (also make sure they are closed before continuing)
  initHitFiles(reconfig.outputPrefix);

  // clear "counter" datastructures
  mPartsCheckSum.clear();
  mEventChecksum = 0;

  // clear collector datastructures
  mMCTrackBuffer.clear();
  mTrackRefBuffer.clear();
  mSubEventInfoBuffer.clear();
  mFlushableEvents.clear();
  mNextFlushID = 1;

  return true;
}

template <typename T, typename V>
V O2HitMerger::insertAdd(std::map<T, V>& m, T const& key, V value)
{
  const auto iter = m.find(key);
  V accum{0};
  if (iter != m.end()) {
    iter->second += value;
    accum = iter->second;
  } else {
    m.insert(std::make_pair(key, value));
    accum = value;
  }
  return accum;
}

template <typename T>
bool O2HitMerger::isDataComplete(T checksum, T nparts)
{
  return checksum == nparts * (nparts + 1) / 2;
}

void O2HitMerger::consumeHits(int eventID, fair::mq::Parts& data, int& index)
{
  auto headermessage = std::move(data.At(index++));
  // this should be the header announcing the hits of one detector
  if (headermessage->GetSize() == sizeof(o2::base::HitsHeader)) {
    auto header = *static_cast<o2::base::HitsHeader const*>(headermessage->GetData());
    o2::detectors::DetID id(header.detID);
    LOG(debug2) << "I1 " << header.detID << " NAME " << id.getName() << " MB "
                << data.At(index)->GetSize() / 1024. / 1024.;

    // get the detector that can interpret it
    auto detector = mDetectorInstances[id].get();
    if (detector) {
      detector->collectHits(eventID, data, index, header.shm);
    }
  }
}

template <typename T, typename BT>
void O2HitMerger::consumeData(int eventID, fair::mq::Parts& data, int& index, BT& buffer)
{
  auto decodeddata = o2::base::decodeTMessage<T*>(data, index);
  if (buffer.find(eventID) == buffer.end()) {
    buffer[eventID] = typename BT::mapped_type();
  }
  buffer[eventID].push_back(decodeddata);
  // delete decodeddata; --> we store the pointers
  index++;
}

void O2HitMerger::fillSubEventInfoEntry(o2::data::SubEventInfo& info)
{
  if (mSubEventInfoBuffer.find(info.eventID) == mSubEventInfoBuffer.end()) {
    mSubEventInfoBuffer[info.eventID] = std::list<o2::data::SubEventInfo*>();
  }
  mSubEventInfoBuffer[info.eventID].push_back(&info);
}

bool O2HitMerger::waitForControlInput()
{
  o2::simpubsub::publishMessage(GetChannels()["merger-notifications"].at(0), o2::simpubsub::simStatusString("MERGER", "STATUS", "AWAITING INPUT"));

  auto factory = fair::mq::TransportFactory::CreateTransportFactory("zeromq");
  auto channel = fair::mq::Channel{"o2sim-control", "sub", factory};
  auto controlsocketname = getenv("ALICE_O2SIMCONTROL");
  LOG(info) << "SOCKETNAME " << controlsocketname;
  channel.Connect(std::string(controlsocketname));
  channel.Validate();
  std::unique_ptr<fair::mq::Message> reply(channel.NewMessage());

  LOG(info) << "WAITING FOR INPUT";
  if (channel.Receive(reply) > 0) {
    auto data = reply->GetData();
    auto size = reply->GetSize();

    std::string command(reinterpret_cast<char const*>(data), size);
    LOG(info) << "message: " << command;

    o2::conf::SimReconfigData reconfig;
    o2::conf::parseSimReconfigFromString(command, reconfig);
    return ReInit(reconfig);
  } else {
    LOG(info) << "NOTHING RECEIVED";
  }
  return true;
}

bool O2HitMerger::ConditionalRun()
{
  auto& channel = GetChannels().at("simdata").at(0);
  fair::mq::Parts request;
  auto bytes = channel.Receive(request);
  if (bytes < 0) {
    LOG(error) << "Some error occurred on socket during receive on sim data";
    return true; // keep going
  }
  TStopwatch timer;
  timer.Start();
  auto more = handleSimData(request, 0);
  LOG(info) << "HitMerger processing took " << timer.RealTime();
  if (!more && mAsService) {
    LOG(info) << " CONTROL ";
    // if we are done treating data we may go back to init phase
    // for the next batch
    return waitForControlInput();
  }

  static bool initAcknowledged = false;
  if (!initAcknowledged) {
    primaryServer_sendShutdownPermission(GetChannels().at("o2sim-primserv-info").at(0));
    initAcknowledged = true;
  }

  return more;
}

bool O2HitMerger::handleSimData(fair::mq::Parts& data, int /*index*/)
{
  bool expectmore = true;
  int index = 0;
  auto infoptr = o2::base::decodeTMessage<o2::data::SubEventInfo*>(data, index++);
  o2::data::SubEventInfo& info = *infoptr;
  // once a merge thread runs, the buffered info of a complete event may be freed at any time
  const auto eventID = info.eventID;
  const auto maxEvents = info.maxEvents;
  auto accum = insertAdd<uint32_t, uint32_t>(mPartsCheckSum, info.eventID, (uint32_t)info.part);

  LOG(info) << "SIMDATA channel got " << data.Size() << " parts for event " << info.eventID << " part " << info.part << " out of " << info.nparts;

  fillSubEventInfoEntry(info);
  consumeData<std::vector<o2::MCTrack>>(info.eventID, data, index, mMCTrackBuffer);
  consumeData<std::vector<o2::TrackReference>>(info.eventID, data, index, mTrackRefBuffer);
  while (index < data.Size()) {
    consumeHits(info.eventID, data, index);
  }

  if (isDataComplete<uint32_t>(accum, info.nparts)) {
    LOG(info) << "Event " << info.eventID << " complete. Marking as flushable";
    mFlushableEvents[info.eventID] = true;

    // check if previous flush finished
    // start merging only when no merging currently happening
    // Like this we don't have to join/wait on the thread here and do not block the outer ConditionalRun handling
    // TODO: Let this run fully asynchronously (not even triggered by ConditionalRun)
    if (!mergingInProgress) {
      if (mMergerIOThread.joinable()) {
        mMergerIOThread.join();
      }
      // start hit merging and flushing in a separate thread in order not to block
      mMergerIOThread = std::thread([this]() { mergingInProgress = true; mergeAndFlushData(); mergingInProgress = false; });
    }

    mEventChecksum += eventID;
    // we also need to check if we have all events
    if (isDataComplete<uint32_t>(mEventChecksum, maxEvents)) {
      LOG(info) << "ALL EVENTS HERE; CHECKSUM " << mEventChecksum;

      // flush remaining data and close file
      if (mMergerIOThread.joinable()) {
        mMergerIOThread.join();
      }
      mMergerIOThread = std::thread([this]() { mergingInProgress = true; mergeAndFlushData(); mergingInProgress = false; });
      if (mMergerIOThread.joinable()) {
        mMergerIOThread.join();
      }
      writeOutputFiles();

      expectmore = false;
    }

    if (mPipeToDriver != -1) {
      if (write(mPipeToDriver, &eventID, sizeof(eventID)) == -1) {
        LOG(error) << "FAILED WRITING TO PIPE";
      };
    }
  }
  return expectmore;
}

void O2HitMerger::cleanEvent(int eventID)
{
  auto release = [eventID](auto& buffer) {
    auto iter = buffer.find(eventID);
    if (iter != buffer.end()) {
      for (auto ptr : iter->second) {
        delete ptr;
      }
      iter->second = {};
    }
  };
  release(mMCTrackBuffer);
  release(mTrackRefBuffer);
  release(mSubEventInfoBuffer);
}

template <typename T>
void O2HitMerger::backInsert(T const& from, T& to)
{
  std::copy(from.begin(), from.end(), std::back_inserter(to));
}

void O2HitMerger::reorderAndMergeMCTracks(int eventID, TTree* target, const std::vector<int>& nprimaries, const std::vector<int>& nsubevents, std::function<void(std::vector<MCTrack> const&)> tracks_analysis_hook, o2::dataformats::MCEventHeader const* mceventheader)
{
  // avoid doing this for trivial cases
  std::vector<MCTrack>* mcTracksPerSubEvent = nullptr;
  auto targetdata = std::make_unique<std::vector<MCTrack>>();

  auto& vectorOfSubEventMCTracks = mMCTrackBuffer[eventID];
  const auto entries = vectorOfSubEventMCTracks.size();

  if (entries > 1) {
    size_t ntracks = 0;
    for (auto tracks : vectorOfSubEventMCTracks) {
      ntracks += tracks->size();
    }
    targetdata->reserve(ntracks);
    //
    // loop over subevents to store the primary events
    //
    int nprimTot = 0;
    for (int entry = entries - 1; entry >= 0; --entry) {
      int index = nsubevents[entry];
      nprimTot += nprimaries[index];
      for (int i = 0; i < nprimaries[index]; i++) {
        auto& track = (*vectorOfSubEventMCTracks[index])[i];
        if (track.isTransported()) { // reset daughters only if track was transported, it will be fixed below
          track.SetFirstDaughterTrackId(-1);
          track.SetLastDaughterTrackId(-1);
        }
        targetdata->push_back(track);
      }
    }
    //
    // loop a second time to store the secondaries and fix the mother track IDs
    //
    Int_t idelta1 = nprimTot;
    Int_t idelta0 = 0;
    for (int entry = entries - 1; entry >= 0; --entry) {
      int index = nsubevents[entry];

      auto& subEventTracks = *(vectorOfSubEventMCTracks[index]);
      // we need to fetch the right mctracks here!!
      Int_t npart = (int)(subEventTracks.size());
      Int_t nprim = nprimaries[index];
      idelta1 -= nprim;

      for (Int_t i = nprim; i < npart; i++) {
        auto& track = subEventTracks[i];
        Int_t cId = track.getMotherTrackId();
        if (cId >= nprim) {
          cId += idelta1;
        } else {
          cId += idelta0;
        }
        track.SetMotherTrackId(cId);
        track.SetFirstDaughterTrackId(-1);

        Int_t hwm = (int)(targetdata->size());
        auto& mother = (*targetdata)[cId];
        if (mother.getFirstDaughterTrackId() == -1) {
          mother.SetFirstDaughterTrackId(hwm);
        }
        mother.SetLastDaughterTrackId(hwm);

        targetdata->push_back(track);
      }
      idelta0 += nprim;
      idelta1 += npart;
    }
  }
  //
  // write to output
  auto filladdr = (entries > 1) ? targetdata.get() : vectorOfSubEventMCTracks[0];

  // we give the possibility to produce some MC track statistics
  // to be saved as part of the MCHeader structure
  tracks_analysis_hook(*filladdr);
  if (mTransportScoreCsv.is_open()) {
    const int nInputs = std::accumulate(nprimaries.begin(), nprimaries.end(), 0);
    o2::data::detail::writeTransportCsvEvent(mTransportScoreCsv, *filladdr, nInputs,
                                             mTransportModelLabel, mTransportScorePrefix, eventID, mTransportScoreEventEntry++,
                                             o2::sim::StackParam::Instance().transportPrimaryOnnxThreshold,
                                             o2::sim::StackParam::Instance().transportPrimaryOnnxCsvRootsOnly);
    // Commit each complete event so a running job's completed rows can be read.
    mTransportScoreCsv.flush();
    if (!mTransportScoreCsv) {
      throw std::runtime_error("Failed to flush transport-score CSV");
    }
  }

  if (mWriteToDisc && target) {
    auto targetbr = o2::base::getOrMakeBranch(*target, "MCTrack", &filladdr);
    targetbr->SetAddress(&filladdr);
    targetbr->Fill();
    targetbr->ResetAddress();
  }
  // forwarding the track data to other consumers (pub/sub)
  if (mForwardKine) {
    auto free_tmessage = [](void* data, void* hint) { delete static_cast<TMessage*>(hint); };
    auto& channel = GetChannels().at("kineforward").at(0);
    TMessage* tmsg = new TMessage(kMESS_OBJECT);
    tmsg->WriteObjectAny((void*)filladdr, TClass::GetClass("std::vector<o2::MCTrack>"));
    std::unique_ptr<fair::mq::Message> trackmessage(channel.NewMessage(tmsg->Buffer(), tmsg->BufferSize(), free_tmessage, tmsg));
    tmsg = new TMessage(kMESS_OBJECT);
    tmsg->WriteObjectAny((void*)mceventheader, TClass::GetClass("o2::dataformats::MCEventHeader"));
    std::unique_ptr<fair::mq::Message> headermessage(channel.NewMessage(tmsg->Buffer(), tmsg->BufferSize(), free_tmessage, tmsg));
    fair::mq::Parts reply;
    reply.AddPart(std::move(headermessage));
    reply.AddPart(std::move(trackmessage));
    channel.Send(reply);
    LOG(info) << "Forward publish MC tracks on channel";
  }
}

template <typename T, typename M>
void O2HitMerger::remapTrackIdsAndMerge(std::string brname, int eventID, TTree& target, const std::vector<int>& trackoffsets, const std::vector<int>& nprimaries, const std::vector<int>& subevOrdered, M& mapOfVectorOfTs)
{
  //
  // Remap the mother track IDs by adding an offset.
  // The offset calculated as the sum of the number of entries in the particle list of the previous subevents.
  // This method is called by O2HitMerger::mergeAndFlushData(int)
  //
  T* incomingdata = nullptr;
  std::unique_ptr<T> targetdata(nullptr);
  auto& vectorOfT = mapOfVectorOfTs[eventID];
  const auto entries = vectorOfT.size();

  if (entries == 1) {
    // nothing to do in case there is only one entry
    incomingdata = vectorOfT[0];
  } else {
    targetdata = std::make_unique<T>();
    size_t nentries = 0;
    for (auto data : vectorOfT) {
      nentries += data->size();
    }
    targetdata->reserve(nentries);
    // loop over subevents
    Int_t nprimTot = 0;
    for (int entry = 0; entry < entries; entry++) {
      nprimTot += nprimaries[entry];
    }
    Int_t idelta0 = 0;
    Int_t idelta1 = nprimTot;
    for (int entry = entries - 1; entry >= 0; --entry) {
      Int_t index = subevOrdered[entry];
      Int_t nprim = nprimaries[index];
      incomingdata = vectorOfT[index];
      idelta1 -= nprim;
      for (auto& data : *incomingdata) {
        updateTrackIdWithOffset(data, nprim, idelta0, idelta1);
        targetdata->push_back(data);
      }
      idelta0 += nprim;
      idelta1 += trackoffsets[index];
    }
  }
  auto dataaddr = (entries == 1) ? incomingdata : targetdata.get();
  auto targetbr = o2::base::getOrMakeBranch(target, brname.c_str(), &dataaddr);
  targetbr->SetAddress(&dataaddr);
  targetbr->Fill();
  targetbr->ResetAddress();
}

void O2HitMerger::updateTrackIdWithOffset(MCTrack& track, Int_t nprim, Int_t idelta0, Int_t idelta1)
{
  Int_t cId = track.getMotherTrackId();
  Int_t ioffset = (cId < nprim) ? idelta0 : idelta1;
  if (cId != -1) {
    track.SetMotherTrackId(cId + ioffset);
  }
}

void O2HitMerger::updateTrackIdWithOffset(TrackReference& ref, Int_t nprim, Int_t idelta0, Int_t idelta1)
{
  ref.setTrackID(o2::base::Detector::offsetTrackIndex(ref.getTrackID(), nprim, idelta0, idelta1));
}

void O2HitMerger::initHitTreeAndOutFile(std::string prefix, int detID)
{
  using o2::detectors::DetID;
  if (mDetectorOutFiles.find(detID) != mDetectorOutFiles.end() && mDetectorOutFiles[detID]) {
    LOG(warn) << "Hit outfile for detID " << DetID::getName(detID) << " already initialized --> Reopening";
    mDetectorOutFiles[detID]->Close();
    delete mDetectorOutFiles[detID];
  }
  std::string name(o2::base::DetectorNameConf::getHitsFileName(detID, prefix));
  if (mWriteToDisc) {
    mDetectorOutFiles[detID] = new TFile(name.c_str(), "RECREATE");
    mDetectorToTTreeMap[detID] = new TTree("o2sim", "o2sim");
    mDetectorToTTreeMap[detID]->SetDirectory(mDetectorOutFiles[detID]);
  } else {
    mDetectorOutFiles[detID] = nullptr;
    mDetectorToTTreeMap[detID] = nullptr;
  }
}

bool O2HitMerger::mergeAndFlushData()
{
  auto isFlushable = [this](int eventID) {
    auto iter = mFlushableEvents.find(eventID);
    return iter != mFlushableEvents.end() && iter->second;
  };

  LOG(info) << "Launching merge kernel ";
  if (!isFlushable(mNextFlushID)) {
    return false;
  }
  for (; isFlushable(mNextFlushID); ++mNextFlushID) {
    auto flusheventID = mNextFlushID;
    LOG(info) << "Merge and flush event " << flusheventID;
    auto iter = mSubEventInfoBuffer.find(flusheventID);
    if (iter == mSubEventInfoBuffer.end() || iter->second.size() == 0 || mNExpectedEvents == 0) {
      LOG(error) << "No data entries found for event " << flusheventID;
      continue;
    }
    auto& subEventInfoList = iter->second;

    TStopwatch timer;
    timer.Start();

    // calculate trackoffsets
    auto& confref = o2::conf::SimConfig::Instance();

    // collecting trackoffsets (per data arrival id) to be used for global track-ID correction pass
    std::vector<int> trackoffsets;
    // collecting primary particles in each subevent (data arrival id)
    std::vector<int> nprimaries;
    // mapping of id to actual sub-event id (or part)
    std::vector<int> nsubevents;

    o2::dataformats::MCEventHeader* eventheader = nullptr; // The event header

    // the MC labels (trackID) for hits
    for (auto info : subEventInfoList) {
      assert(info->npersistenttracks >= 0);
      trackoffsets.emplace_back(info->npersistenttracks);
      nprimaries.emplace_back(info->nprimarytracks);
      nsubevents.emplace_back(info->part);
      if (eventheader == nullptr) {
        eventheader = &info->mMCEventHeader;
      } else {
        eventheader->getMCEventStats().add(info->mMCEventHeader.getMCEventStats());
      }
    }

    // now see which events can be discarded in any case due to no hits
    if (confref.isFilterOutNoHitEvents() && !mTransportScoreCsv.is_open()) {
      if (eventheader && eventheader->getMCEventStats().getNHits() == 0) {
        LOG(info) << " Taking out event " << flusheventID << " due to no hits ";
        cleanEvent(flusheventID);
        continue;
      }
    }

    // attention: We need to make sure that we write everything in the same event order
    // but iteration over keys of a standard map in C++ is ordered

    // b) merge the general data
    //
    // for MCTrack remap the motherIds and merge at the same go
    const auto entries = subEventInfoList.size();
    std::vector<int> subevOrdered((int)(nsubevents.size()));
    for (int entry = entries - 1; entry >= 0; --entry) {
      subevOrdered[nsubevents[entry] - 1] = entry;
    }

    // This is a hook that collects some useful statistics/properties on the event
    // for use by other components;
    // Properties are attached making use of the extensible "Info" feature which is already
    // part of MCEventHeader. In such a way, one can also do this pass outside and attach arbitrary
    // metadata to MCEventHeader without needing to change the data layout or API of the class itself.
    // NOTE: This function might also be called directly in the primary server!?
    auto mcheaderhook = [eventheader](std::vector<MCTrack> const& tracks) {
      int eta1Point2Counter = 0;
      int eta1Point0Counter = 0;
      int eta0Point8Counter = 0;
      int eta1Point2CounterPi = 0;
      int eta1Point0CounterPi = 0;
      int eta0Point8CounterPi = 0;
      int prims = 0;
      for (auto& tr : tracks) {
        if (tr.isPrimary()) {
          prims++;
          const auto eta = tr.GetEta();
          if (eta < 1.2) {
            eta1Point2Counter++;
            if (std::abs(tr.GetPdgCode()) == 211) {
              eta1Point2CounterPi++;
            }
          }
          if (eta < 1.0) {
            eta1Point0Counter++;
            if (std::abs(tr.GetPdgCode()) == 211) {
              eta1Point0CounterPi++;
            }
          }
          if (eta < 0.8) {
            eta0Point8Counter++;
            if (std::abs(tr.GetPdgCode()) == 211) {
              eta0Point8CounterPi++;
            }
          }
        } else {
          break; // track layout is such that all prims are first anyway
        }
      }
      // attach these properties to eventheader
      // we only need to make the names standard
      eventheader->putInfo("prims_eta_1.2", eta1Point2Counter);
      eventheader->putInfo("prims_eta_1.0", eta1Point0Counter);
      eventheader->putInfo("prims_eta_0.8", eta0Point8Counter);
      eventheader->putInfo("prims_eta_1.2_pi", eta1Point2CounterPi);
      eventheader->putInfo("prims_eta_1.0_pi", eta1Point0CounterPi);
      eventheader->putInfo("prims_eta_0.8_pi", eta0Point8CounterPi);
      eventheader->putInfo("prims_total", prims);
    };
    // the kinematics and each detector go to separate files, so we merge and flush them concurrently
    // plain threads, since the TBB pool teardown crashed the merger
    std::vector<std::thread> tasks;
    tasks.emplace_back([&]() {
      reorderAndMergeMCTracks(flusheventID, mOutTree, nprimaries, subevOrdered, mcheaderhook, eventheader);

      if (mOutTree) {
        // adjusting and merging track references
        remapTrackIdsAndMerge<std::vector<o2::TrackReference>>("TrackRefs", flusheventID, *mOutTree, trackoffsets, nprimaries, subevOrdered, mTrackRefBuffer);

        // write MC event headers
        for (auto tree : {mOutTree, mMCHeaderTree}) {
          auto headerbr = o2::base::getOrMakeBranch(*tree, "MCEventHeader.", &eventheader);
          headerbr->SetAddress(&eventheader);
          headerbr->Fill();
          headerbr->ResetAddress();
        }

        // increase the entry count in the trees
        mOutTree->SetEntries(mOutTree->GetEntries() + 1);
        mMCHeaderTree->SetEntries(mMCHeaderTree->GetEntries() + 1);
      }
    });

    // c) do the merge procedure for all hits ... delegate this to detector specific functions
    // since they know about types; number of branches; etc.
    // this will also fix the trackIDs inside the hits
    for (int id = 0; id < mDetectorInstances.size(); ++id) {
      auto& det = mDetectorInstances[id];
      auto hittree = det ? mDetectorToTTreeMap[id] : nullptr;
      if (hittree) {
        tasks.emplace_back([&, det = det.get(), hittree]() {
          det->mergeHitEntriesAndFlush(flusheventID, *hittree, trackoffsets, nprimaries, subevOrdered);
          hittree->SetEntries(hittree->GetEntries() + 1);
        });
      }
    }
    for (auto& t : tasks) {
      t.join();
    }

    cleanEvent(flusheventID);
    LOG(info) << "Merge/flush for event " << flusheventID << " took " << timer.RealTime();
  }
  return true;
}

void O2HitMerger::writeOutputFiles()
{
  if (mWriteToDisc && mOutFile) {
    LOG(info) << "Writing TTrees";
    std::vector<TFile*> files{mOutFile, mMCHeaderOnlyOutFile};
    for (int id = 0; id < mDetectorInstances.size(); ++id) {
      if (mDetectorInstances[id] && mDetectorOutFiles[id]) {
        files.push_back(mDetectorOutFiles[id]);
      }
    }
    std::vector<std::thread> writers;
    for (auto file : files) {
      writers.emplace_back([file]() { file->Write("", TObject::kOverwrite); });
    }
    for (auto& t : writers) {
      t.join();
    }
  }
}

void O2HitMerger::initHitFiles(std::string prefix)
{
  using o2::detectors::DetID;

  // a little helper lambda
  auto isActivated = [](std::string s) -> bool {
    // access user configuration for list of wanted modules
    auto& modulelist = o2::conf::SimConfig::Instance().getReadoutDetectors();
    auto active = std::find(modulelist.begin(), modulelist.end(), s) != modulelist.end();
    return active; };

  for (int i = DetID::First; i <= DetID::Last; ++i) {
    if (!isActivated(DetID::getName(i))) {
      continue;
    }
    // init the detector specific output files
    initHitTreeAndOutFile(prefix, i);
  }

  // external (CAD) detectors are not part of the readout-detector list (their module names
  // are not DetID names); their slots were determined in initDetInstances()
  for (auto detID : mExternalDetIDs) {
    initHitTreeAndOutFile(prefix, detID);
  }
}

// init detector instances used to write hit data to a TTree
void O2HitMerger::initDetInstances()
{
  using o2::detectors::DetID;

  // a little helper lambda
  auto isActivated = [](std::string s) -> bool {
    // access user configuration for list of wanted modules
    auto& modulelist = o2::conf::SimConfig::Instance().getReadoutDetectors();
    auto active = std::find(modulelist.begin(), modulelist.end(), s) != modulelist.end();
    return active; };

  // readout-only detector instances able to interpret and write the hits of each detector
  using Factory = std::function<std::unique_ptr<o2::base::Detector>()>;
  const std::map<int, Factory> factories{
    {DetID::TPC, [] { return std::make_unique<o2::tpc::Detector>(true); }},
    {DetID::ITS, [] { return std::make_unique<o2::its::Detector>(true); }},
    {DetID::MFT, [] { return std::make_unique<o2::mft::Detector>(true); }},
    {DetID::TRD, [] { return std::make_unique<o2::trd::Detector>(true); }},
    {DetID::PHS, [] { return std::make_unique<o2::phos::Detector>(true); }},
    {DetID::CPV, [] { return std::make_unique<o2::cpv::Detector>(true); }},
    {DetID::EMC, [] { return std::make_unique<o2::emcal::Detector>(true); }},
    {DetID::HMP, [] { return std::make_unique<o2::hmpid::Detector>(true); }},
    {DetID::TOF, [] { return std::make_unique<o2::tof::Detector>(true); }},
    {DetID::FT0, [] { return std::make_unique<o2::ft0::Detector>(true); }},
    {DetID::FV0, [] { return std::make_unique<o2::fv0::Detector>(true); }},
    {DetID::FDD, [] { return std::make_unique<o2::fdd::Detector>(true); }},
    {DetID::MCH, [] { return std::make_unique<o2::mch::Detector>(true); }},
    {DetID::MID, [] { return std::make_unique<o2::mid::Detector>(true); }},
    {DetID::ZDC, [] { return std::make_unique<o2::zdc::Detector>(true); }},
    {DetID::FOC, [] {
       TString sName = "$O2_ROOT/share/Detectors/Geometry/FOC/geometryFiles/geometry_Sheets.txt";
       gSystem->ExpandPathName(sName);
       return std::make_unique<o2::focal::Detector>(true, sName.Data());
     }},
#ifdef ENABLE_UPGRADES
    {DetID::IT3, [] { return std::make_unique<o2::its::Detector>(true, "IT3"); }},
    {DetID::TRK, [] { return std::make_unique<o2::trk::Detector>(true); }},
    {DetID::FT3, [] { return std::make_unique<o2::ft3::Detector>(true); }},
    {DetID::FCT, [] { return std::make_unique<o2::fct::Detector>(true); }},
    {DetID::TF3, [] { return std::make_unique<o2::iotof::Detector>(true); }},
    {DetID::RCH, [] { return std::make_unique<o2::rich::Detector>(true); }},
    {DetID::MI3, [] { return std::make_unique<o2::mi3::Detector>(true); }},
    {DetID::ECL, [] { return std::make_unique<o2::ecal::Detector>(true); }},
    {DetID::FD3, [] { return std::make_unique<o2::fd3::Detector>(true); }},
#endif
  };

  mDetectorInstances.resize(DetID::nDetectors);
  for (int i = DetID::First; i <= DetID::Last; ++i) {
    if (!isActivated(DetID::getName(i))) {
      continue;
    }
    auto factory = factories.find(i);
    if (factory == factories.end()) {
      LOG(warning) << "O2HitMerger: no hit merging available for readout detector " << DetID::getName(i);
      continue;
    }
    mDetectorInstances[i] = factory->second();
  }

  // also register external (CAD-derived) sensitive detectors so their hits are persisted
  // in parallel (multi-worker) mode
  initExternalDetInstances();
}

// init detector instances for external (CAD-derived) sensitive detectors.
// These are not part of the hard-coded DetID switch above: they are described in the
// external geometry JSON (the same file used by build_geometry.C on the worker side) and
// tied to an existing (free) DetID. The merger only needs an instance able to interpret the
// generic o2::ext::Hit wire format and write the "<name>Hit" branch; no geometry is built here.
void O2HitMerger::initExternalDetInstances()
{
  using o2::detectors::DetID;

  auto& simConfig = o2::conf::SimConfig::Instance();
  const auto extGeomFile = simConfig.getExtGeomFilename();
  if (extGeomFile.empty()) {
    return;
  }

  // mirror the worker-side activation: an external detector participates when its module
  // name is part of the active module list
  auto const& activeModules = simConfig.getActiveModules();
  auto isActivated = [&activeModules](std::string const& s) -> bool {
    return std::find(activeModules.begin(), activeModules.end(), s) != activeModules.end();
  };

  for (auto* extdet : o2::ext::ExternalDetector::createFromJSON(extGeomFile)) {
    const std::string name = extdet->GetName();
    if (!isActivated(name)) {
      delete extdet; // not requested in the active module list
      continue;
    }
    const int detID = extdet->GetDetId();
    if (detID < DetID::First || detID > DetID::Last) {
      LOG(error) << "O2HitMerger: external detector " << name << " has invalid DetID " << detID << "; skipping";
      delete extdet;
      continue;
    }
    if (mDetectorInstances[detID]) {
      LOG(error) << "O2HitMerger: DetID " << DetID::getName(detID) << " requested by external detector " << name
                 << " is already occupied; its hits will not be persisted. Assign a free DetID.";
      delete extdet;
      continue;
    }
    mDetectorInstances[detID].reset(extdet);
    mExternalDetIDs.emplace_back(detID);
    LOG(info) << "O2HitMerger: registered external detector " << name << " on DetID " << DetID::getName(detID)
              << " (branch " << name << "Hit)";
  }
}

} // namespace devices
} // namespace o2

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
#include "DataInputDirector.h"
#include "Framework/DataDescriptorQueryBuilder.h"
#include "Framework/Logger.h"
#include "Framework/PluginManager.h"
#include "Framework/RootArrowFilesystem.h"
#include "Framework/AnalysisDataModelHelpers.h"
#include "Framework/Output.h"
#include "Framework/Signpost.h"
#include "Framework/FragmentToBatch.h"
#include "Headers/DataHeader.h"
#include "Monitoring/Tags.h"
#include "Monitoring/Metric.h"
#include "Monitoring/Monitoring.h"

#include "rapidjson/document.h"
#include "rapidjson/prettywriter.h"
#include "rapidjson/filereadstream.h"

#include "NativeAOD.h"
#include "AODNative/Errors.h"

#include "TGrid.h"
#include "TFile.h"
#include "TError.h"

#include <arrow/dataset/file_base.h>
#include <arrow/dataset/dataset.h>
#include <uv.h>
#include <exception>
#include <memory>
#include <string_view>
#include <utility>

#include <dlfcn.h>
O2_DECLARE_DYNAMIC_LOG(reader_memory_dump);

namespace o2::framework
{
using namespace rapidjson;

FileNameHolder makeFileNameHolder(std::string fileName)
{

  FileNameHolder holder;
  holder.fileName = fileName;
  return holder;
}

namespace
{
// ROOT reports a failed key read (a folder's key list or the object itself) and carries on,
// so the lookup returns nullptr, or an object built from whatever was in the buffer, and a
// failed read looks like a missing object. Count the reports while the watch is alive.
struct RootReadErrorWatch {
  RootReadErrorWatch()
    : mPrevious(SetErrorHandler(handler))
  {
    sPrevious = mPrevious;
    sErrors = 0;
  }
  ~RootReadErrorWatch()
  {
    SetErrorHandler(mPrevious);
  }
  RootReadErrorWatch(RootReadErrorWatch const&) = delete;
  RootReadErrorWatch& operator=(RootReadErrorWatch const&) = delete;

  [[nodiscard]] bool failed() const { return sErrors > 0; }

  static void handler(int level, Bool_t abort, char const* location, char const* msg)
  {
    if (level >= kError && location && std::string_view{location} == "TKey::ReadFile") {
      ++sErrors;
    }
    (sPrevious ? sPrevious : DefaultErrorHandler)(level, abort, location, msg);
  }

  ErrorHandlerFunc_t mPrevious;
  // Errors from other threads are passed on but not counted.
  static inline thread_local int sErrors = 0;
  static inline ErrorHandlerFunc_t sPrevious = nullptr;
};
} // namespace

DataInputDescriptor::DataInputDescriptor(bool alienSupport, int level, DataInputDirectorContext& context)
  : mAlienSupport(alienSupport),
    mContext(context),
    mLevel(level)
{
  std::vector<char const*> capabilitiesSpecs = {
    "O2Framework:RNTupleObjectReadingCapability",
    "O2Framework:TTreeObjectReadingCapability",
  };
  // The native reader comes first, so that it wins for files it opened. For
  // files opened with ROOT it provides no handle, and the others are used.
  if (mContext.readerBackend != "root") {
    capabilitiesSpecs.insert(capabilitiesSpecs.begin(), "O2FrameworkAnalysisNativeAODSupport:NativeAODObjectReadingCapability");
  }

  std::vector<LoadablePlugin> plugins;
  for (auto spec : capabilitiesSpecs) {
    auto morePlugins = PluginManager::parsePluginSpecString(spec);
    for (auto& extra : morePlugins) {
      plugins.push_back(extra);
    }
  }

  PluginManager::loadFromPlugin<RootObjectReadingCapability, RootObjectReadingCapabilityPlugin>(plugins, mFactory.capabilities);
}

void DataInputDescriptor::printOut() const
{
  LOGP(info, "DataInputDescriptor");
  LOGP(info, "  Table name        : {}", tablename);
  LOGP(info, "  Tree name         : {}", treename);
  LOGP(info, "  Input files file  : {}", getInputfilesFilename());
  LOGP(info, "  File name regex   : {}", getFilenamesRegexString());
  LOGP(info, "  Input files       : {}", mfilenames.size());
  for (auto& fn : mfilenames) {
    LOGP(info, "    {} {}", fn.fileName, fn.numberOfTimeFrames);
  }
  LOGP(info, "  Total number of TF: {}", getNumberTimeFrames());
}

std::string DataInputDescriptor::getInputfilesFilename() const
{
  return (minputfilesFile.empty() && minputfilesFilePtr) ? (std::string)*minputfilesFilePtr : minputfilesFile;
}

std::string DataInputDescriptor::getFilenamesRegexString() const
{
  return (mFilenameRegex.empty() && mFilenameRegexPtr) ? (std::string)*mFilenameRegexPtr : mFilenameRegex;
}

std::regex DataInputDescriptor::getFilenamesRegex()
{
  return std::regex(getFilenamesRegexString());
}

void DataInputDescriptor::addFileNameHolder(FileNameHolder fn)
{
  // remove leading file:// from file name
  if (fn.fileName.rfind("file://", 0) == 0) {
    fn.fileName.erase(0, 7);
  } else if (!mAlienSupport && fn.fileName.rfind("alien://", 0) == 0 && !gGrid) {
    LOGP(debug, "AliEn file requested. Enabling support.");
    connectToGrid();
    mAlienSupport = true;
  }

  mtotalNumberTimeFrames += fn.numberOfTimeFrames;
  mfilenames.emplace_back(fn);
}

bool DataInputDescriptor::setFile(int counter, int wantedParentLevel, std::string_view origin)
{
  // no files left
  if (counter >= getNumberInputfiles()) {
    return false;
  }

  // In case the origin starts with a anything but AOD, we add the origin as the suffix
  // of the filename. In the future we might expand this for proper rewriting of the
  // filename based on the origin and the original file information.
  std::string filename = mfilenames[counter].fileName;
  // In case we do not need to remap parent levels, the requested origin is what
  // drives the filename.
  if (wantedParentLevel == -1 && !origin.starts_with("AOD")) {
    filename = std::regex_replace(filename, std::regex("[.]root$"), fmt::format("_{}.root", origin));
  }

  // open file
  if (mCurrentFile) {
    if (mCurrentFile->name() == filename) {
      return true;
    }
    closeInputFile();
  }

  TFile* externalFile = nullptr;
  for (auto& [name, f] : mContext.openFiles) {
    if (name == filename) {
      externalFile = f;
      break;
    }
  }
  // In-memory files given by tests can only be read with ROOT.
  auto backend = externalFile ? std::string("root") : mContext.readerBackend;
  if (backend != "root") {
    try {
      mCurrentFile = openNativeAOD(filename, mFactory, mContext.nativeOptions);
    } catch (std::exception const& e) {
      if (backend == "native") {
        throw AODReadError(AODReadError::Kind::FileOpen, fmt::format("Couldn't open file \"{}\" with the native reader: {}", filename, e.what()));
      }
      LOGP(info, "Reading \"{}\" with ROOT, the native reader cannot: {}", filename, e.what());
      if (mContext.monitoring) {
        mContext.monitoring->send(o2::monitoring::Metric{filename, "aod-native-fallback"}.addTag(o2::monitoring::tags::Key::Subsystem, o2::monitoring::tags::Value::DPL));
      }
    }
  }
  if (!mCurrentFile) {
    mCurrentFile = RootAODInputFile::open(filename, mFactory, externalFile);
  }
  if (!mCurrentFile) {
    throw AODReadError(AODReadError::Kind::FileOpen, fmt::format("Couldn't open file \"{}\"!", filename));
  }
  mCurrentFilesystem = mCurrentFile->filesystem();
  printFileOpening();

  // get the parent file map if exists
  mParentFileMap = mCurrentFile->parentFiles();
  if (!mParentFileMap.empty() && !mContext.parentFileReplacement.empty()) {
    auto pos = mContext.parentFileReplacement.find(';');
    if (pos == std::string::npos) {
      throw std::runtime_error(fmt::format("Invalid syntax in aod-parent-base-path-replacement: \"{}\"", mContext.parentFileReplacement.c_str()));
    }
    auto from = mContext.parentFileReplacement.substr(0, pos);
    auto to = mContext.parentFileReplacement.substr(pos + 1);

    for (auto& [df, parent] : mParentFileMap) {
      // Same as TString::ReplaceAll
      for (size_t at = 0; !from.empty() && (at = parent.find(from, at)) != std::string::npos; at += to.size()) {
        parent.replace(at, from.size(), to);
      }
    }
  }

  // get the directory names
  if (mfilenames[counter].numberOfTimeFrames <= 0) {
    const std::regex TFRegex = std::regex("/?DF_([0-9]+)(|-.*)$");

    // extract TF numbers and sort accordingly
    // We use an extra seen set to make sure we preserve the order in which
    // we instert things in the final list and to make sure we do not have duplicates.
    // Multiple folder numbers can happen if we use a flat structure /DF_<df>-<tablename>
    std::unordered_set<size_t> seen;
    for (auto& key : mCurrentFile->topLevelKeys()) {
      std::smatch matchResult;
      std::string const& keyName = key.name;
      bool match = std::regex_match(keyName, matchResult, TFRegex);
      if (match) {
        auto folderNumber = std::stoul(matchResult[1].str());
        if (seen.find(folderNumber) == seen.end()) {
          seen.insert(folderNumber);
          mfilenames[counter].listOfTimeFrameNumbers.emplace_back(folderNumber);
        }
      }
    }

    if (!mParentFileMap.empty()) {
      // If we have a parent map, we should not process in DF alphabetical order but according to parent file to avoid swapping between files
      auto parentOf = [this](long df) -> std::string const& {
        static const std::string none;
        auto it = mParentFileMap.find("DF_" + std::to_string(df));
        return it == mParentFileMap.end() ? none : it->second;
      };
      std::ranges::sort(mfilenames[counter].listOfTimeFrameNumbers,
                        [&parentOf](long const& l1, long const& l2) -> bool {
                          // Same DF order as in the parent file
                          auto const& p1 = parentOf(l1);
                          auto const& p2 = parentOf(l2);
                          return p1 != p2 ? p1 < p2 : l1 < l2;
                        });
    } else {
      std::sort(mfilenames[counter].listOfTimeFrameNumbers.begin(), mfilenames[counter].listOfTimeFrameNumbers.end());
    }

    mfilenames[counter].alreadyRead.resize(mfilenames[counter].alreadyRead.size() + mfilenames[counter].listOfTimeFrameNumbers.size(), false);
    mfilenames[counter].numberOfTimeFrames = mfilenames[counter].listOfTimeFrameNumbers.size();

    // An AO2D without any DF folder is what is left when the data was lost upstream (e.g. an
    // AO2D merged from one which was not closed). Report it as a file which cannot be opened,
    // so that it is either skipped and counted (--skip-invalid-reads) or stops the processing.
    if (mfilenames[counter].numberOfTimeFrames == 0) {
      mCurrentFileID = counter; // for the statistics reported on closing it
      mCurrentFileStartedAt = uv_hrtime();
      mIOTime = 0;
      closeInputFile();
      throw AODReadError(AODReadError::Kind::FileOpen, fmt::format("File \"{}\" has no DF folder!", filename));
    }
  }
  std::vector<std::string> readOrder;
  for (auto number : mfilenames[counter].listOfTimeFrameNumbers) {
    readOrder.push_back(fmt::format("DF_{}", number));
  }
  mCurrentFile->setReadOrder(readOrder);

  mCurrentFileID = counter;
  mCurrentFileStartedAt = uv_hrtime();
  mIOTime = 0;

  return true;
}

uint64_t DataInputDescriptor::getTimeFrameNumber(int counter, int numTF, int wantedParentLevel, std::string_view wantedOrigin)
{

  // open file
  if (!setFile(counter, wantedParentLevel, wantedOrigin)) {
    return 0ul;
  }

  // no TF left, or none at all: setFile() has counted them, an empty AO2D has 0
  if (numTF < 0 || numTF >= mfilenames[counter].numberOfTimeFrames) {
    return 0ul;
  }

  return (mfilenames[counter].listOfTimeFrameNumbers)[numTF];
}

std::pair<std::shared_ptr<DataInputDescriptor>, int> DataInputDescriptor::navigateToLevel(int counter, int numTF, int wantedParentLevel, std::string_view wantedOrigin)
{
  if (!setFile(counter, wantedParentLevel, wantedOrigin)) {
    return {nullptr, -1};
  }
  if (numTF < 0 || numTF >= mfilenames[counter].numberOfTimeFrames) {
    return {nullptr, -1};
  }
  recordTimeFrameRead(counter, numTF);
  auto folderName = fmt::format("DF_{}", mfilenames[counter].listOfTimeFrameNumbers[numTF]);
  auto parentFile = getParentFile(counter, numTF, "", wantedParentLevel, wantedOrigin);
  if (parentFile == nullptr) {
    return {nullptr, -1};
  }
  return {parentFile, parentFile->findDFNumber(0, folderName)};
}

arrow::dataset::FileSource DataInputDescriptor::getFileFolder(int counter, int numTF, int wantedParentLevel, std::string_view wantedOrigin)
{
  // If mapped to a parent level deeper than current, skip directly to the right level.
  if ((wantedParentLevel != -1) && (mLevel < wantedParentLevel)) {
    auto [parentFile, parentNumTF] = navigateToLevel(counter, numTF, wantedParentLevel, wantedOrigin);
    if (parentFile == nullptr || parentNumTF == -1) {
      return {};
    }
    return parentFile->getFileFolder(0, parentNumTF, wantedParentLevel, wantedOrigin);
  }

  // open file
  if (!setFile(counter, wantedParentLevel, wantedOrigin)) {
    return {};
  }

  // no TF left, or none at all: setFile() has counted them, an empty AO2D has 0
  if (numTF < 0 || numTF >= mfilenames[counter].numberOfTimeFrames) {
    return {};
  }

  recordTimeFrameRead(counter, numTF);
  mfilenames[counter].alreadyRead[numTF] = true;

  return {fmt::format("DF_{}", mfilenames[counter].listOfTimeFrameNumbers[numTF]), mCurrentFilesystem};
}

void DataInputDescriptor::recordTimeFrameRead(int counter, int numTF)
{
  auto read = std::pair{counter, numTF};
  if (std::find(mTimeFrameReads.begin(), mTimeFrameReads.end(), read) == mTimeFrameReads.end()) {
    mTimeFrameReads.push_back(read);
  }
}

void DataInputDescriptor::beginTimeFrame()
{
  mTimeFrameReads.clear();
  mTimeFrameActive = true;
  if (mParentFile) {
    mParentFile->beginTimeFrame();
  }
}

void DataInputDescriptor::finishTimeFrame(bool skipped)
{
  mTimeFrameActive = false;
  if (skipped) {
    for (auto [file, df] : mTimeFrameReads) {
      mfilenames[file].alreadyRead[df] = false;
      ++mfilenames[file].invalidReadSkipped;
    }
  }
  mTimeFrameReads.clear();
  if (mParentFile) {
    mParentFile->finishTimeFrame(skipped);
  }
  for (auto& parent : mRetainedParents) {
    parent->finishTimeFrame(skipped);
    parent->closeInputFile();
  }
  mRetainedParents.clear();
  for (auto& [counter, info] : mPendingFileStatistics) {
    reportFileStatistics(counter, std::move(info));
  }
  mPendingFileStatistics.clear();
}

void DataInputDescriptor::releaseParentFile()
{
  if (!mParentFile) {
    return;
  }
  if (mTimeFrameActive) {
    // Keep both the read bookkeeping and the open file for final statistics.
    mRetainedParents.push_back(std::move(mParentFile));
  } else {
    mParentFile->closeInputFile();
    mParentFile.reset();
  }
}

std::shared_ptr<DataInputDescriptor> DataInputDescriptor::getParentFile(int counter, int numTF, std::string treename, int wantedParentLevel, std::string_view wantedOrigin)
{
  if (mParentFileMap.empty()) {
    // This file has no parent map
    return nullptr;
  }

  auto folderName = fmt::format("DF_{}", mfilenames[counter].listOfTimeFrameNumbers[numTF]);
  auto parentEntry = mParentFileMap.find(folderName);
  // The current DF is not found in the parent map (this should not happen and is a fatal error)
  if (parentEntry == mParentFileMap.end()) {
    throw AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format(R"(parent file map exists but does not contain the current DF "{}" in file "{}")", folderName.c_str(), mCurrentFile->name()));
  }
  auto const& parentFileName = parentEntry->second;

  if (mParentFile) {
    // Is this still the corresponding to the correct file?
    if (parentFileName == mParentFile->mCurrentFile->name()) {
      return mParentFile;
    } else {
      releaseParentFile();
    }
  }

  if (mLevel == mContext.allowedParentLevel) {
    throw std::runtime_error(fmt::format(R"(while looking for tree "{}", the parent file was requested but we are already at level {} of maximal allowed level {} for DF "{}" in file "{}")", treename.c_str(), mLevel, mContext.allowedParentLevel, folderName.c_str(),
                                         mCurrentFile->name()));
  }

  LOGP(info, "Opening parent file {} for DF {}", parentFileName, folderName.c_str());
  mParentFile = std::make_shared<DataInputDescriptor>(mAlienSupport, mLevel + 1, mContext);
  mParentFile->mdefaultFilenamesPtr.emplace_back(makeFileNameHolder(parentFileName));
  mParentFile->fillInputfiles();
  try {
    mParentFile->setFile(0, wantedParentLevel, wantedOrigin);
    if (mTimeFrameActive) {
      mParentFile->beginTimeFrame();
    }
  } catch (...) {
    mParentFile.reset();
    std::throw_with_nested(AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format("Unable to open parent file \"{}\" for {}", parentFileName, folderName)));
  }
  return mParentFile;
}

int DataInputDescriptor::getTimeFramesInFile(int counter)
{
  return mfilenames.at(counter).numberOfTimeFrames;
}

int DataInputDescriptor::getReadTimeFramesInFile(int counter)
{
  auto& list = mfilenames.at(counter).alreadyRead;
  return std::count(list.begin(), list.end(), true);
}

void DataInputDescriptor::printFileOpening()
{
  std::string monitoringInfo(fmt::format("lfn={},size={}", mCurrentFile->name(), mCurrentFile->size()));
  monitoringInfo += mCurrentFile->monitoringDetails();
  if (mContext.monitoring) {
    mContext.monitoring->send(o2::monitoring::Metric{monitoringInfo, "aod-file-open-info"}.addTag(o2::monitoring::tags::Key::Subsystem, o2::monitoring::tags::Value::DPL));
  }
  LOGP(info, "Opening file: {}", monitoringInfo);
}

void DataInputDescriptor::printFileStatistics()
{
  int64_t wait_time = (int64_t)uv_hrtime() - (int64_t)mCurrentFileStartedAt - (int64_t)mIOTime;
  if (wait_time < 0) {
    wait_time = 0;
  }
  std::string monitoringInfo(fmt::format("lfn={},size={},total_df={},read_bytes={},read_calls={},io_time={:.1f},wait_time={:.1f},level={}", mCurrentFile->name(),
                                         mCurrentFile->size(), getTimeFramesInFile(mCurrentFileID), mCurrentFile->bytesRead(), mCurrentFile->readCalls(),
                                         ((float)mIOTime / 1e9), ((float)wait_time / 1e9), mLevel));
  monitoringInfo += mCurrentFile->monitoringDetails();
  if (mTimeFrameActive) {
    // Snapshot I/O statistics now, but publish DF counts after commit or rollback.
    mPendingFileStatistics.emplace_back(mCurrentFileID, std::move(monitoringInfo));
  } else {
    reportFileStatistics(mCurrentFileID, std::move(monitoringInfo));
  }
}

void DataInputDescriptor::reportFileStatistics(int counter, std::string monitoringInfo)
{
  monitoringInfo += fmt::format(",read_df={},skipped_df={}", getReadTimeFramesInFile(counter), mfilenames.at(counter).invalidReadSkipped);
  if (mContext.monitoring) {
    mContext.monitoring->send(o2::monitoring::Metric{monitoringInfo, "aod-file-read-info"}.addTag(o2::monitoring::tags::Key::Subsystem, o2::monitoring::tags::Value::DPL));
  }
  LOGP(info, "Read info: {}", monitoringInfo);
}

void DataInputDescriptor::closeInputFile()
{
  if (mCurrentFile) {
    releaseParentFile();

    mParentFileMap.clear();

    printFileStatistics();
    mCurrentFilesystem.reset();
    mCurrentFile.reset();
  }
}

int DataInputDescriptor::fillInputfiles()
{
  if (getNumberInputfiles() > 0) {
    // 1. mfilenames
    return getNumberInputfiles();
  }

  auto fileName = getInputfilesFilename();
  if (!fileName.empty()) {
    // 2. getFilenamesRegex() @ getInputfilesFilename()
    try {
      std::ifstream filelist(fileName);
      if (!filelist.is_open()) {
        throw std::runtime_error(fmt::format(R"(Couldn't open file "{}")", fileName));
      }
      while (std::getline(filelist, fileName)) {
        // remove white spaces, empty lines are skipped
        fileName.erase(std::remove_if(fileName.begin(), fileName.end(), ::isspace), fileName.end());
        if (!fileName.empty() && (getFilenamesRegexString().empty() ||
                                  std::regex_match(fileName, getFilenamesRegex()))) {
          addFileNameHolder(makeFileNameHolder(fileName));
        }
      }
    } catch (...) {
      LOGP(error, "Check the input files file! Unable to process \"{}\"!", getInputfilesFilename());
      return 0;
    }
  } else {
    // 3. getFilenamesRegex() @ mdefaultFilenamesPtr
    if (!mdefaultFilenamesPtr.empty()) {
      for (auto& fileNameHolder : mdefaultFilenamesPtr) {
        if (getFilenamesRegexString().empty() ||
            std::regex_match(fileNameHolder.fileName, getFilenamesRegex())) {
          addFileNameHolder(fileNameHolder);
        }
      }
    }
  }

  return getNumberInputfiles();
}

int DataInputDescriptor::findDFNumber(int file, std::string dfName)
{
  auto dfList = mfilenames[file].listOfTimeFrameNumbers;
  auto it = std::find_if(dfList.begin(), dfList.end(), [dfName](size_t i) { return fmt::format("DF_{}", i) == dfName; });
  if (it == dfList.end()) {
    return -1;
  }
  return it - dfList.begin();
}

struct CalculateDelta {
  CalculateDelta(uint64_t& target)
    : mTarget(target)
  {
    start = uv_hrtime();
  }
  ~CalculateDelta()
  {
    if (!active) {
      return;
    }
    O2_SIGNPOST_ACTION(reader_memory_dump, [](void*) {
      void (*dump_)(const char*);
      if (void* sym = dlsym(nullptr, "igprof_dump_now")) {
        dump_ = __extension__(void (*)(const char*)) sym;
        if (dump_) {
          std::string filename = fmt::format("reader-memory-dump-{}.gz", uv_hrtime());
          dump_(filename.c_str());
        }
      }
    });
    mTarget += (uv_hrtime() - start);
  }

  void deactivate()
  {
    active = false;
  }

  bool active = true;
  uint64_t& mTarget;
  uint64_t start;
  uint64_t stop;
};

bool DataInputDescriptor::readTree(DataAllocator& outputs, header::DataHeader dh, int counter, int numTF, std::string treename, size_t& totalSizeCompressed, size_t& totalSizeUncompressed)
try {
  CalculateDelta t(mIOTime);
  std::string wantedOrigin = dh.dataOrigin.as<std::string>();
  int wantedLevel = mContext.levelForOrigin(wantedOrigin);

  // If this origin is mapped to a parent level deeper than current, skip directly without
  // attempting to read from this level.
  if (wantedLevel != -1 && mLevel < wantedLevel) {
    auto [parentFile, parentNumTF] = navigateToLevel(counter, numTF, wantedLevel, wantedOrigin);
    if (counter >= getNumberInputfiles() || numTF < 0 || numTF >= mfilenames[counter].numberOfTimeFrames) {
      t.deactivate();
      return false;
    }
    if (parentFile == nullptr) {
      throw AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format(R"(No parent file found for "{}" while looking for level {} in "{}")", treename, wantedLevel, mCurrentFile->name()));
    }
    if (parentNumTF == -1) {
      throw AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format(R"(DF not found in parent file "{}")", parentFile->mCurrentFile->name()));
    }
    t.deactivate();
    return parentFile->readTree(outputs, dh, 0, parentNumTF, treename, totalSizeCompressed, totalSizeUncompressed);
  }

  auto folder = getFileFolder(counter, numTF, wantedLevel, wantedOrigin);
  if (!folder.filesystem()) {
    t.deactivate();
    return false;
  }

  auto rootFS = std::dynamic_pointer_cast<VirtualRootFileSystemBase>(folder.filesystem());

  if (!rootFS) {
    t.deactivate();
    throw std::runtime_error(fmt::format(R"(Not a ROOT file filesystem!)"));
  }
  // FIXME: Ugly. We should detect the format from the treename, good enough for now.
  std::shared_ptr<arrow::dataset::FileFormat> format;
  FragmentToBatch::StreamerCreator creator = nullptr;

  auto fullpath = arrow::dataset::FileSource{folder.path() + "/" + treename, folder.filesystem()};

  for (auto& capability : mFactory.capabilities) {
    auto objectPath = capability.lfn2objectPath(fullpath.path());
    void* handle = nullptr;
    bool readFailed = false;
    try {
      RootReadErrorWatch watch;
      handle = capability.getHandle(rootFS, objectPath);
      readFailed = watch.failed();
    } catch (...) {
      // Sizes from a partial read can be garbage, e.g. giving std::bad_alloc.
      std::throw_with_nested(AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format(R"(Unable to look up "{}" in "{}")", objectPath, mCurrentFile->name())));
    }
    if (readFailed) {
      throw AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format(R"(Unable to read "{}" from "{}")", objectPath, mCurrentFile->name()));
    }
    if (handle) {
      format = capability.factory().format();
      creator = capability.factory().deferredOutputStreamer;
      // Account for the bytes we are about to read. This used to sit further down, where
      // the TTree was opened by hand; moving the reading to the arrow::Dataset API left
      // the accounting behind, which is why aod-bytes-read-* and the --aod-max-read-rate
      // pacing that derives from them both read zero. Each format reports its own size,
      // so we just ask; here is where the object is resolved and its size is known.
      if (capability.accountBytes) {
        capability.accountBytes(handle, totalSizeCompressed, totalSizeUncompressed);
      }
      break;
    }
  }

  // FIXME: we should distinguish between an actually missing object and one which has a non compatible
  // format.
  if (!format) {
    t.deactivate();
    LOGP(debug, "Could not find tree {}. Trying in parent file.", fullpath.path());
    auto parentFile = getParentFile(counter, numTF, treename, wantedLevel, wantedOrigin);
    if (parentFile == nullptr) {
      throw std::runtime_error(fmt::format(R"(Couldn't get TTree "{}" from "{}". Please check https://aliceo2group.github.io/analysis-framework/docs/troubleshooting/#tree-not-found for more information.)", fullpath.path(), mCurrentFile->name()));
    }
    int parentNumTF = parentFile->findDFNumber(0, folder.path());
    if (parentNumTF == -1) {
      throw AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format(R"(DF {} listed in parent file map but not found in the corresponding file "{}")", folder.path(), parentFile->mCurrentFile->name()));
    }
    // first argument is 0 as the parent file object contains only 1 file
    return parentFile->readTree(outputs, dh, 0, parentNumTF, treename, totalSizeCompressed, totalSizeUncompressed);
  }

  auto schemaOpt = format->Inspect(fullpath);
  if (!schemaOpt.ok()) {
    throw AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format("Unable to inspect tree {}: {}", treename, schemaOpt.status().ToString()));
  }
  auto physicalSchema = schemaOpt;
  std::vector<std::shared_ptr<arrow::Field>> fields;
  for (auto& original : (*schemaOpt)->fields()) {
    if (original->name().ends_with("_size")) {
      continue;
    }
    fields.push_back(original);
  }
  auto datasetSchema = std::make_shared<arrow::Schema>(fields);

  auto fragment = format->MakeFragment(fullpath, {}, *physicalSchema);

  // create table output
  auto o = Output(dh);

  // FIXME: This should allow me to create a memory pool
  // which I can then use to scan the dataset.
  auto f2b = outputs.make<FragmentToBatch>(o, creator, *fragment);

  //// add branches to read
  //// fill the table
  f2b->setLabel(treename.c_str());
  char const* operation = "read";
  try {
    f2b->fill(datasetSchema, format);
    operation = "finalize";
    f2b.release();
  } catch (...) {
    f2b.discard();
    std::throw_with_nested(AODReadError(AODReadError::Kind::InvalidTimeframe, fmt::format("Unable to {} tree {}", operation, treename)));
  }

  return true;
} catch (AODReadError const& e) {
  auto filename = mCurrentFile ? mCurrentFile->name() : mfilenames.at(counter).fileName;
  auto const& dfs = mfilenames.at(counter).listOfTimeFrameNumbers;
  auto df = numTF >= 0 && static_cast<size_t>(numTF) < dfs.size() ? fmt::format("DF_{}", dfs[numTF]) : fmt::format("timeframe index {}", numTF);
  std::throw_with_nested(AODReadError(e.getKind(), fmt::format("Reading tree {} in {} from file \"{}\" at parent level {}", treename, df, filename, mLevel)));
}

DataInputDirector::DataInputDirector(std::vector<std::string> inputFiles, DataInputDirectorContext&& context)
  : mContext{context}
{
  if (inputFiles.size() == 1 && !inputFiles[0].empty() && inputFiles[0][0] == '@') {
    setInputfilesFile(inputFiles.back().substr(1, -1));
  } else {
    for (auto inputFile : inputFiles) {
      mdefaultInputFiles.emplace_back(makeFileNameHolder(inputFile));
    }
  }

  createDefaultDataInputDescriptor();
}

DataInputDirector::~DataInputDirector()
{
  mdefaultInputFiles.clear();
  mdefaultDataInputDescriptor = nullptr;

  mdataInputDescriptors.clear();
}

void DataInputDirector::reset()
{
  mdataInputDescriptors.clear();
  mdefaultInputFiles.clear();
  mFilenameRegex = std::string("");
};

void DataInputDirector::createDefaultDataInputDescriptor()
{
  if (mdefaultDataInputDescriptor) {
    mdefaultDataInputDescriptor.reset();
  }
  mdefaultDataInputDescriptor = std::make_shared<DataInputDescriptor>(mAlienSupport, 0, mContext);

  mdefaultDataInputDescriptor->setInputfilesFile(minputfilesFile);
  mdefaultDataInputDescriptor->setFilenamesRegex(mFilenameRegex);
  mdefaultDataInputDescriptor->setDefaultInputfiles(mdefaultInputFiles);
  mdefaultDataInputDescriptor->tablename = "any";
  mdefaultDataInputDescriptor->treename = "any";
  mdefaultDataInputDescriptor->fillInputfiles();

  mAlienSupport &= mdefaultDataInputDescriptor->isAlienSupportOn();
}

bool DataInputDirector::readJson(std::string const& fnjson)
{
  // open the file
  FILE* f = fopen(fnjson.c_str(), "r");
  if (!f) {
    LOGP(error, "Could not open JSON file \"{}\"!", fnjson);
    return false;
  }

  // create streamer
  char readBuffer[65536];
  FileReadStream inputStream(f, readBuffer, sizeof(readBuffer));

  // parse the json file
  Document jsonDoc;
  jsonDoc.ParseStream(inputStream);
  auto status = readJsonDocument(&jsonDoc);

  // clean up
  fclose(f);

  return status;
}

bool DataInputDirector::readJsonDocument(Document* jsonDoc)
{
  // initialisations
  std::string fileName("");
  const char* itemName;

  // is it a proper json document?
  if (jsonDoc->HasParseError()) {
    LOGP(error, "Check the JSON document! There is a problem with the format!");
    return false;
  }

  // InputDirector
  itemName = "InputDirector";
  const Value& didirItem = (*jsonDoc)[itemName];
  if (!didirItem.IsObject()) {
    LOGP(info, "No \"{}\" object found in the JSON document!", itemName);
    return true;
  }

  // now read various items
  itemName = "debugmode";
  if (didirItem.HasMember(itemName)) {
    if (didirItem[itemName].IsBool()) {
      mDebugMode = (didirItem[itemName].GetBool());
    } else {
      LOGP(error, "Check the JSON document! Item \"{}\" must be a boolean!", itemName);
      return false;
    }
  } else {
    mDebugMode = false;
  }

  if (mDebugMode) {
    StringBuffer buffer;
    buffer.Clear();
    PrettyWriter<StringBuffer> writer(buffer);
    didirItem.Accept(writer);
    LOGP(info, "InputDirector object: {}", std::string(buffer.GetString()));
  }

  itemName = "fileregex";
  if (didirItem.HasMember(itemName)) {
    if (didirItem[itemName].IsString()) {
      setFilenamesRegex(didirItem[itemName].GetString());
    } else {
      LOGP(error, "Check the JSON document! Item \"{}\" must be a string!", itemName);
      return false;
    }
  }

  itemName = "resfiles";
  if (didirItem.HasMember(itemName)) {
    if (didirItem[itemName].IsString()) {
      fileName = didirItem[itemName].GetString();
      if (fileName.size() && fileName[0] == '@') {
        fileName.erase(0, 1);
        setInputfilesFile(fileName);
      } else {
        setInputfilesFile("");
        mdefaultInputFiles.emplace_back(makeFileNameHolder(fileName));
      }
    } else if (didirItem[itemName].IsArray()) {
      setInputfilesFile("");
      auto fns = didirItem[itemName].GetArray();
      for (auto& fn : fns) {
        mdefaultInputFiles.emplace_back(makeFileNameHolder(fn.GetString()));
      }
    } else {
      LOGP(error, "Check the JSON document! Item \"{}\" must be a string or an array!", itemName);
      return false;
    }
  }

  itemName = "InputDescriptors";
  if (didirItem.HasMember(itemName)) {
    if (!didirItem[itemName].IsArray()) {
      LOGP(error, "Check the JSON document! Item \"{}\" must be an array!", itemName);
      return false;
    }

    // loop over DataInputDescriptors
    for (auto& didescItem : didirItem[itemName].GetArray()) {
      if (!didescItem.IsObject()) {
        LOGP(error, "Check the JSON document! \"{}\" must be objects!", itemName);
        return false;
      }
      // create a new dataInputDescriptor
      auto didesc = DataInputDescriptor(mAlienSupport, 0, mContext);
      didesc.setDefaultInputfiles(mdefaultInputFiles);

      itemName = "table";
      if (didescItem.HasMember(itemName)) {
        if (didescItem[itemName].IsString()) {
          didesc.tablename = didescItem[itemName].GetString();
          didesc.matcher = DataDescriptorQueryBuilder::buildNode(didesc.tablename);
        } else {
          LOGP(error, "Check the JSON document! Item \"{}\" must be a string!", itemName);
          return false;
        }
      } else {
        LOGP(error, "Check the JSON document! Item \"{}\" is missing!", itemName);
        return false;
      }

      itemName = "treename";
      if (didescItem.HasMember(itemName)) {
        if (didescItem[itemName].IsString()) {
          didesc.treename = didescItem[itemName].GetString();
        } else {
          LOGP(error, "Check the JSON document! Item \"{}\" must be a string!", itemName);
          return false;
        }
      } else {
        auto m = DataDescriptorQueryBuilder::getTokens(didesc.tablename);
        didesc.treename = m[2];
      }

      itemName = "fileregex";
      if (didescItem.HasMember(itemName)) {
        if (didescItem[itemName].IsString()) {
          if (didesc.getNumberInputfiles() == 0) {
            didesc.setFilenamesRegex(didescItem[itemName].GetString());
          }
        } else {
          LOGP(error, "Check the JSON document! Item \"{}\" must be a string!", itemName);
          return false;
        }
      } else {
        if (didesc.getNumberInputfiles() == 0) {
          didesc.setFilenamesRegex(mFilenameRegexPtr);
        }
      }

      itemName = "resfiles";
      if (didescItem.HasMember(itemName)) {
        if (didescItem[itemName].IsString()) {
          fileName = didescItem[itemName].GetString();
          if (fileName.size() && fileName[0] == '@') {
            didesc.setInputfilesFile(fileName.erase(0, 1));
          } else {
            if (didesc.getFilenamesRegexString().empty() ||
                std::regex_match(fileName, didesc.getFilenamesRegex())) {
              didesc.addFileNameHolder(makeFileNameHolder(fileName));
            }
          }
        } else if (didescItem[itemName].IsArray()) {
          auto fns = didescItem[itemName].GetArray();
          for (auto& fn : fns) {
            if (didesc.getFilenamesRegexString().empty() ||
                std::regex_match(fn.GetString(), didesc.getFilenamesRegex())) {
              didesc.addFileNameHolder(makeFileNameHolder(fn.GetString()));
            }
          }
        } else {
          LOGP(error, "Check the JSON document! Item \"{}\" must be a string or an array!", itemName);
          return false;
        }
      } else {
        didesc.setInputfilesFile(minputfilesFilePtr);
      }

      // fill mfilenames and add InputDescriptor to InputDirector
      if (didesc.fillInputfiles() > 0) {
        mdataInputDescriptors.emplace_back(didesc);
      } else {
        didesc.printOut();
        LOGP(info, "This DataInputDescriptor is ignored because its file list is empty!");
      }
      mAlienSupport &= didesc.isAlienSupportOn();
    }
  }

  // add a default DataInputDescriptor
  createDefaultDataInputDescriptor();

  // check that all DataInputDescriptors have the same number of input files
  if (!isValid()) {
    printOut();
    return false;
  }

  // print the DataIputDirector
  if (mDebugMode) {
    printOut();
  }

  return true;
}

DataInputDescriptor* DataInputDirector::getDataInputDescriptor(header::DataHeader dh)
{
  // compute list of matching outputs
  data_matcher::VariableContext context;

  for (auto& didesc : mdataInputDescriptors) {
    if (didesc.matcher->match(dh, context)) {
      return &didesc;
    }
  }

  return nullptr;
}

arrow::dataset::FileSource DataInputDirector::getFileFolder(header::DataHeader dh, int counter, int numTF)
{
  auto didesc = getDataInputDescriptor(dh);
  // if NOT match then use defaultDataInputDescriptor
  if (!didesc) {
    didesc = mdefaultDataInputDescriptor.get();
  }
  std::string origin = dh.dataOrigin.as<std::string>();
  int wantedLevel = mContext.levelForOrigin(origin);

  return didesc->getFileFolder(counter, numTF, wantedLevel, origin);
}

void DataInputDirector::beginTimeFrame()
{
  mdefaultDataInputDescriptor->beginTimeFrame();
  for (auto& descriptor : mdataInputDescriptors) {
    descriptor.beginTimeFrame();
  }
}

void DataInputDirector::finishTimeFrame(bool skipped)
{
  mdefaultDataInputDescriptor->finishTimeFrame(skipped);
  for (auto& descriptor : mdataInputDescriptors) {
    descriptor.finishTimeFrame(skipped);
  }
}

int DataInputDirector::getTimeFramesInFile(header::DataHeader dh, int counter)
{
  auto didesc = getDataInputDescriptor(dh);
  // if NOT match then use defaultDataInputDescriptor
  if (!didesc) {
    didesc = mdefaultDataInputDescriptor.get();
  }

  return didesc->getTimeFramesInFile(counter);
}

uint64_t DataInputDirector::getTimeFrameNumber(header::DataHeader dh, int counter, int numTF)
{
  auto didesc = getDataInputDescriptor(dh);
  // if NOT match then use defaultDataInputDescriptor
  if (!didesc) {
    didesc = mdefaultDataInputDescriptor.get();
  }
  std::string origin = dh.dataOrigin.as<std::string>();
  int wantedLevel = mContext.levelForOrigin(origin);

  return didesc->getTimeFrameNumber(counter, numTF, wantedLevel, origin);
}

bool DataInputDirector::readTree(DataAllocator& outputs, header::DataHeader dh, int counter, int numTF, size_t& totalSizeCompressed, size_t& totalSizeUncompressed, bool wasAOD)
{
  std::string treename;

  auto didesc = getDataInputDescriptor(dh);
  if (didesc) {
    // if match then use filename and treename from DataInputDescriptor
    treename = didesc->treename;
  } else {
    // if NOT match then use
    //  . filename from defaultDataInputDescriptor
    //  . treename from DataHeader
    didesc = mdefaultDataInputDescriptor.get();
    treename = aod::datamodel::getTreeName(dh, wasAOD);
  }
  std::string origin = dh.dataOrigin.as<std::string>();

  auto result = didesc->readTree(outputs, dh, counter, numTF, treename, totalSizeCompressed, totalSizeUncompressed);
  return result;
}

void DataInputDirector::closeInputFiles()
{
  finishTimeFrame();
  mdefaultDataInputDescriptor->closeInputFile();
  for (auto& didesc : mdataInputDescriptors) {
    didesc.closeInputFile();
  }
}

bool DataInputDirector::isValid()
{
  bool status = true;
  int numberFiles = mdefaultDataInputDescriptor->getNumberInputfiles();
  for (auto& didesc : mdataInputDescriptors) {
    status &= didesc.getNumberInputfiles() == numberFiles;
  }

  return status;
}

bool DataInputDirector::atEnd(int counter)
{
  bool status = mdefaultDataInputDescriptor->getNumberInputfiles() <= counter;
  for (auto& didesc : mdataInputDescriptors) {
    status &= (didesc.getNumberInputfiles() <= counter);
  }

  return status;
}

void DataInputDirector::printOut()
{
  LOGP(info, "DataInputDirector");
  LOGP(info, "  Default input files file   : {}", minputfilesFile);
  LOGP(info, "  Default file name regex    : {}", mFilenameRegex);
  LOGP(info, "  Default file names         : {}", mdefaultInputFiles.size());
  for (auto const& fn : mdefaultInputFiles) {
    LOGP(info, "    {} {}", fn.fileName, fn.numberOfTimeFrames);
  }
  LOGP(info, "  Default DataInputDescriptor:");
  mdefaultDataInputDescriptor->printOut();
  LOGP(info, "  DataInputDescriptors       : {}", getNumberInputDescriptors());
  for (auto const& didesc : mdataInputDescriptors) {
    didesc.printOut();
  }
}

int DataInputDirector::getLevelForOrigin(header::DataOrigin origin) const
{
  return mContext.levelForOrigin(origin.as<std::string>());
}

} // namespace o2::framework

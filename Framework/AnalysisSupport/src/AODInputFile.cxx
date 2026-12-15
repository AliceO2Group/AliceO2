// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

#include "AODInputFile.h"
#include "NativeAOD.h"
#include "AODNative/Errors.h"
#include "Framework/Logger.h"
#include <TDirectory.h>
#include <TError.h>
#include <TFile.h>
#include <TGrid.h>
#include <TGridResult.h>
#include <TKey.h>
#include <TMap.h>
#include <TObjString.h>
#include <fmt/format.h>
#include <algorithm>
#include <chrono>
#if __has_include(<TJAlienFile.h>)
#include <TJAlien.h>
#include <TJAlienFile.h>
#endif

namespace o2::framework
{

std::shared_ptr<RootAODInputFile> RootAODInputFile::open(std::string const& name, RootObjectReadingFactory& factory, TFile* external)
{
  TFile* file = external ? external : TFile::Open(name.c_str());
  if (!file || file->IsZombie()) {
    if (file && !external) {
      delete file;
    }
    return nullptr;
  }
  auto filesystem = std::make_shared<TFileFileSystem>(file, 50 * 1024 * 1024, factory, external == nullptr);
  return std::shared_ptr<RootAODInputFile>(new RootAODInputFile(file, std::move(filesystem)));
}

RootAODInputFile::RootAODInputFile(TFile* file, std::shared_ptr<TFileFileSystem> filesystem)
  : mFile(file), mFilesystem(std::move(filesystem))
{
}

std::string RootAODInputFile::name() const { return mFile->GetName(); }
uint64_t RootAODInputFile::size() const { return mFile->GetSize(); }
uint64_t RootAODInputFile::bytesRead() const { return mFile->GetBytesRead(); }
uint64_t RootAODInputFile::readCalls() const { return mFile->GetReadCalls(); }

std::vector<AODInputFile::Key> RootAODInputFile::topLevelKeys()
{
  std::vector<Key> keys;
  for (auto* obj : *mFile->GetListOfKeys()) {
    auto* key = (TKey*)obj;
    keys.push_back({key->GetName(), key->GetClassName()});
  }
  return keys;
}

std::vector<std::string> RootAODInputFile::keysIn(std::string const& dir)
{
  std::vector<std::string> names;
  auto* d = (TDirectory*)mFile->GetObjectChecked(dir.c_str(), TClass::GetClass("TDirectory"));
  if (!d) {
    return names;
  }
  for (auto* key : *d->GetListOfKeys()) {
    names.emplace_back(key->GetName());
  }
  return names;
}

std::map<std::string, std::string> RootAODInputFile::readStringMap(char const* key)
{
  std::map<std::string, std::string> result;
  std::unique_ptr<TMap> map{(TMap*)mFile->Get(key)};
  if (!map) {
    return result;
  }
  map->SetOwnerKeyValue(true, true);
  std::unique_ptr<TIterator> it{map->MakeIterator()};
  while (auto* key = it->Next()) {
    auto* value = (TObjString*)map->GetValue(key);
    result[key->GetName()] = value ? value->String().Data() : "";
  }
  return result;
}

std::map<std::string, std::string> RootAODInputFile::parentFiles() { return readStringMap("parentFiles"); }
std::map<std::string, std::string> RootAODInputFile::metaData() { return readStringMap("metaData"); }

std::string RootAODInputFile::monitoringDetails() const
{
#if __has_include(<TJAlienFile.h>)
  if (auto* alienFile = dynamic_cast<TJAlienFile*>(mFile)) {
    return fmt::format(",se={},open_time={:.1f}", alienFile->GetSE(), alienFile->GetElapsed());
  }
#endif
  return "";
}

void connectToGrid()
{
  if (gGrid) {
    return;
  }
#if __has_include(<TJAlienFile.h>)
  // What TGrid::Connect("alien://") does, minus the plugin handler, which starts the interpreter.
  // So does ROOT's default error handler on the first message (TJAlien prints one), when it
  // reads Root.ErrorIgnoreLevel through gROOT: set its default, Print, beforehand.
  if (gErrorIgnoreLevel == kUnset) {
    gErrorIgnoreLevel = kPrint;
  }
  new TJAlien("alien://", "", "", "");
#else
  TGrid::Connect("alien://");
#endif
}

std::vector<GridReplica> gridReplicas(std::string const& lfn)
{
  // alien://[host]/path[?options][#member], split by hand: a TUrl reads
  // Url.Special from gEnv, which goes through gROOT and starts the interpreter.
  // Archive members are not for the native reader.
  std::string_view path = lfn;
  if (!path.starts_with("alien://") || path.find('#') != std::string_view::npos) {
    return {};
  }
  path.remove_prefix(std::string_view("alien://").size());
  path = path.substr(0, path.find('?'));
  // After a host, TUrl keeps the path without its leading '/'.
  auto slash = path.find('/');
  path = slash == std::string_view::npos ? std::string_view{} : path.substr(slash == 0 ? 0 : slash + 1);
  if (!gGrid) {
    connectToGrid();
  }
  if (!gGrid) {
    return {};
  }
  // As TJAlienFile::Open does for reading.
  auto command = fmt::format("access read {}", path);
  std::vector<GridReplica> replicas;
  auto add = [&replicas](std::string const& pfn, std::string const& envelope, std::string const& se) {
    if (!pfn.empty() && !envelope.empty() && pfn.find('#') == std::string::npos) {
      replicas.push_back({pfn + "?&authz=" + envelope, se});
    }
  };
#ifdef TJALIEN_HAS_COMMAND_RAW
  // Plain strings rather than a TGridResult of TMaps, whose hashing starts the interpreter.
  if (auto* jalien = dynamic_cast<TJAlien*>(gGrid)) {
    TJAlien::RawResult results;
    std::map<std::string, std::string> metadata;
    jalien->CommandRaw(command.c_str(), results, metadata);
    for (auto const& entry : results) {
      auto value = [&entry](std::string const& key) -> std::string {
        auto it = std::ranges::find(entry, key, &std::pair<std::string, std::string>::first);
        return it != entry.end() ? it->second : "";
      };
      add(value("url"), value("envelope"), value("se"));
    }
    return replicas;
  }
#endif
  std::unique_ptr<TGridResult> result(gGrid->Command(command.c_str()));
  if (!result) {
    return {};
  }
  for (auto* object : *result) {
    auto* map = dynamic_cast<TMap*>(object);
    if (!map) {
      continue;
    }
    auto value = [map](char const* key) -> std::string {
      auto* v = map->GetValue(key);
      return v ? v->GetName() : "";
    };
    add(value("url"), value("envelope"), value("se"));
  }
  return replicas;
}

std::shared_ptr<AODInputFile> openNativeAOD(std::string const& filename, RootObjectReadingFactory& factory, o2::aod::native::Options const& options)
{
  if (!filename.starts_with("alien://")) {
    return NativeAODInputFile::open(filename, factory, options);
  }
  auto start = std::chrono::steady_clock::now();
  auto replicas = gridReplicas(filename);
  auto accessed = std::chrono::steady_clock::now();
  if (replicas.empty()) {
    throw o2::aod::native::IoError(filename, "no replica the native reader can read");
  }
  // The file is read from the first replica which opens; a read error later on
  // is retried and then continues on the next replica (FailoverByteSource).
  std::vector<o2::aod::native::Replica> list;
  for (auto const& replica : replicas) {
    LOGP(debug, "Replica of \"{}\": {} {}", filename, replica.se, replica.url.substr(0, replica.url.find("?&authz=")));
    list.push_back({replica.url, replica.se});
  }
  auto source = o2::aod::native::ByteSource::openReplicas(std::move(list), options, [filename](std::string const& message) {
    LOGP(info, "\"{}\": {}", filename, message);
  });
  auto replicaOpen = std::chrono::duration<double>(std::chrono::steady_clock::now() - accessed).count() - source->failoverSeconds();
  auto se = source->replicaLabel();
  auto file = NativeAODInputFile::open(std::move(source), factory, options, filename);
  file->setGridInfo(se, std::chrono::duration<double>(accessed - start).count(), replicaOpen);
  return file;
}

} // namespace o2::framework

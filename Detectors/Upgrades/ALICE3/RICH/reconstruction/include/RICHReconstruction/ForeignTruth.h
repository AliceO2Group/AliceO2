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

#ifndef O2_RICH_FOREIGN_TRUTH_H
#define O2_RICH_FOREIGN_TRUTH_H
#include "RICHReconstruction/RootIO.h"
#include "SimulationDataFormat/MCTrack.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include <map>
#include <vector>
namespace o2::rich::reco
{
// Foreign collision labels may occur in acquired digits. Separate reader avoids
// invalidating the current collision's MC vector; cache only per reconstructed event.
class ForeignTruth
{
  std::unique_ptr<TFile> file;
  TTree* tree = nullptr;
  std::vector<o2::MCTrack> storage;
  std::vector<o2::MCTrack>* ptr = &storage;
  std::map<std::pair<int, int>, o2::MCTrack> cache;
  fs::path path;
  int loaded = -1;

 public:
  explicit ForeignTruth(fs::path p) : path(std::move(p)) {}
  ~ForeignTruth()
  {
    if (tree)
      tree->ResetBranchAddresses();
  }
  void clear() { cache.clear(); }
  const o2::MCTrack& get(const o2::MCCompLabel& l, Long64_t event, const std::vector<o2::MCTrack>& current)
  {
    require(l.isValid() && l.getSourceID() == 0 && l.getTrackID() >= 0, "Invalid cluster MC label");
    int id = l.getTrackID(), ev = l.getEventID();
    if (ev == event) {
      require(size_t(id) < current.size(), "Invalid current MC track ID");
      return current[id];
    }
    auto key = std::make_pair(ev, id);
    auto it = cache.find(key);
    if (it != cache.end())
      return it->second;
    if (!tree) {
      file = open(path);
      tree = object<TTree>(*file, "o2sim");
      tree->SetBranchStatus("*", 0);
      tree->SetBranchStatus("MCTrack*", 1);
      bind(tree, "MCTrack", &ptr);
    }
    require(ev >= 0 && ev < tree->GetEntries(), "Invalid foreign event");
    if (loaded != ev) {
      require(tree->GetEntry(ev) > 0, "Cannot read foreign event");
      loaded = ev;
    }
    require(ptr && size_t(id) < ptr->size(), "Invalid foreign MC label");
    return cache.emplace(key, ptr->at(id)).first->second;
  }
};
} // namespace o2::rich::reco
#endif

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
#ifndef O2_FRAMEWORK_OBJECTCACHE_H_
#define O2_FRAMEWORK_OBJECTCACHE_H_

#include "Framework/DataRefUtils.h"
#include <unordered_map>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace o2::framework
{

/// A cache for CCDB objects or objects in general
/// which have more than one timeframe of lifetime.
/// The cache is keyed *per path* rather than by a global id-derived hash.
struct ObjectCache {
  struct Id {
    int64_t value;
    /// The address can be the one of an older payload, released since. Hash of the
    /// flat headers which the fetcher appends to the payload if they have an ETag,
    /// of the whole payload otherwise.
    size_t content = 0;
    static Id fromRef(DataRef& ref)
    {
      using namespace std::string_view_literals;
      auto blob = DataRefUtils::getCCDBPayloadBlob(ref);
      std::string_view content{blob.data(), DataRefUtils::getHeader<header::DataHeader*>(ref)->payloadSize};
      auto headers = content.substr(blob.size());
      // Without a value, the server did not give any.
      if (auto etag = headers.find("ETag\0"sv); etag != headers.npos && headers[etag + 5] != 0) {
        content = headers;
      }
      return {reinterpret_cast<int64_t>(ref.payload), std::hash<std::string_view>{}(content)};
    }
    bool operator==(const Id& other) const = default;

    struct hash_fn {
      std::size_t operator()(const Id& id) const
      {
        return id.value;
      }
    };
  };

  /// Per-path cache entry for a deserialised CCDB object.
  struct Entry {
    Id id{0};
    void* obj{nullptr};
  };

  /// Per-path cache entry for the CCDB metadata map.
  struct MetadataEntry {
    Id id{0};
    std::unique_ptr<std::map<std::string, std::string>> metadata;
  };

  /// Taken by InputRecord around a lookup, which several streams of a processor
  /// labelled reentrant can make at once.
  std::recursive_mutex mutex;

  /// A per-path cache for deserialised objects.
  /// This keeps a mapping so that we can tell if a given
  /// path was already received and it's blob stored in .second.obj
  std::unordered_map<std::string, Entry> matcherToEntry;

  /// A per-path cache to the deserialised metadata
  /// We keep it separate because we want to avoid that looking up
  /// the metadata also pollutes the object cache.
  std::unordered_map<std::string, MetadataEntry> matcherToMetadata;

  /// What was replaced in the cache, until no dispatch which may have got it
  /// before is running any more: with a processor labelled reentrant, other
  /// streams may still be using it.
  struct Retired {
    /// The path it was cached for. The id alone does not identify it: once its
    /// payload is released, the one of another path can get the same address.
    std::string path;
    Id id;
    void* obj;
    void (*destroy)(void*);
    /// The latest epoch in which a dispatch can have got it.
    uint64_t epoch;
  };
  std::vector<Retired> retired;
  /// The epochs in which the dispatches still running started.
  std::multiset<uint64_t> inUse;
  uint64_t epoch = 0;

  /// Held by a dispatch from start to end: what it got from the cache is kept
  /// until then.
  [[nodiscard]] auto use()
  {
    std::scoped_lock lock(mutex);
    inUse.insert(epoch);
    auto done = [started = epoch](ObjectCache* cache) {
      std::scoped_lock lock(cache->mutex);
      cache->inUse.erase(cache->inUse.find(started));
      cache->collect();
    };
    return std::unique_ptr<ObjectCache, decltype(done)>(this, done);
  }

  /// Destroy @a obj, which was cached as @a id for @a path, once no dispatch can
  /// use it.
  void retire(std::string const& path, Id id, void* obj, void (*destroy)(void*))
  {
    std::scoped_lock lock(mutex);
    retired.push_back({path, id, obj, destroy, epoch++});
    collect();
  }

  /// The object cached as @a id for @a path before being replaced, still kept
  /// for a dispatch of an older timeslice, and now for this one as well; or null.
  void* reuse(std::string const& path, Id id)
  {
    std::scoped_lock lock(mutex);
    for (auto& r : retired) {
      if (r.id == id && r.path == path) {
        r.epoch = epoch++;
        return r.obj;
      }
    }
    return nullptr;
  }

  void collect()
  {
    auto oldest = inUse.empty() ? epoch : *inUse.begin();
    std::erase_if(retired, [oldest](Retired& r) {
      if (r.epoch >= oldest) {
        return false;
      }
      r.destroy(r.obj);
      return true;
    });
  }
};

} // namespace o2::framework

#endif // O2_FRAMEWORK_OBJECTCACHE_H_

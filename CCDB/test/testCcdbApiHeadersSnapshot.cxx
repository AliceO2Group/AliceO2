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

/// \file   testCcdbApiHeadersSnapshot.cxx
/// \brief  Tests without a server: retrieveHeaders serves a valid local snapshot and does not cache a failed call; a redirect keeps the validity of the entry at the path

#define BOOST_TEST_MODULE CCDB
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK

#include "CCDB/CcdbApi.h"
#include "CCDB/CCDBDownloader.h"
#include <boost/test/unit_test.hpp>
#include <fmt/format.h>
#include <TFile.h>
#include <TObjString.h>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using Headers = std::map<std::string, std::string>;

namespace
{
// a port nobody listens on, so every call fails at once
const std::string sUnreachable = "http://127.0.0.1:1";
const long sTimestamp = 1000;

// a fresh cache directory, used as ALICEO2_CCDB_LOCALCACHE and removed at the end of the test
struct Cache {
  std::string dir;
  explicit Cache(std::string const& name) : dir((fs::temp_directory_path() / fmt::format("ccdbheaders-{}-{}", getpid(), name)).string())
  {
    fs::create_directories(dir);
    setenv("ALICEO2_CCDB_LOCALCACHE", dir.c_str(), 1);
    // a proxy would answer for the unreachable host
    setenv("no_proxy", "127.0.0.1", 1);
    setenv("NO_PROXY", "127.0.0.1", 1);
  }
  ~Cache()
  {
    unsetenv("ALICEO2_CCDB_LOCALCACHE");
    fs::remove_all(dir);
  }
};

void writeSnapshot(std::string const& cache, std::string const& path, Headers const& meta)
{
  fs::create_directories(cache + "/" + path);
  TFile f((cache + "/" + path + "/snapshot.root").c_str(), "RECREATE");
  TObjString obj("payload");
  f.WriteObjectAny(&obj, TObjString::Class(), "ccdb_object");
  f.WriteObjectAny(&meta, TClass::GetClass(typeid(meta)), o2::ccdb::CcdbApi::CCDBMETA_ENTRY);
}
} // namespace

BOOST_AUTO_TEST_CASE(headers_served_from_snapshot)
{
  Cache cache("snapshot");
  const std::string path = "Test/Headers/Valid";
  const Headers stored{{"Valid-From", "500"}, {"Valid-Until", "2000"}, {"ETag", "\"abc\""}, {"Created", "5"}};
  writeSnapshot(cache.dir, path, stored);

  o2::ccdb::CcdbApi api;
  api.init(sUnreachable);
  auto headers = api.retrieveHeaders(path, {}, sTimestamp);
  BOOST_CHECK(headers == stored);
  BOOST_CHECK(!fs::exists(cache.dir + "/" + path + "/" + std::to_string(sTimestamp)));
}

BOOST_AUTO_TEST_CASE(snapshot_not_valid_at_timestamp)
{
  Cache cache("expired");
  const std::string path = "Test/Headers/Expired";
  writeSnapshot(cache.dir, path, {{"Valid-From", "7"}, {"Valid-Until", "8"}, {"Created", "5"}});

  o2::ccdb::CcdbApi api;
  api.init(sUnreachable);
  BOOST_CHECK(api.retrieveHeaders(path, {}, sTimestamp).empty());
}

BOOST_AUTO_TEST_CASE(failed_call_not_cached)
{
  Cache cache("failed");
  const std::string path = "Test/Headers/Absent";

  o2::ccdb::CcdbApi api;
  api.init(sUnreachable);
  auto headers = api.retrieveHeaders(path, {}, sTimestamp);
  BOOST_CHECK(headers.empty());
  BOOST_CHECK(!fs::exists(cache.dir + "/" + path + "/" + std::to_string(sTimestamp) + "/header.json"));
}

BOOST_AUTO_TEST_CASE(redirect_keeps_entry_validity)
{
  // the entry at the path, a redirect to another entry, then the file download of that entry
  Headers headers;
  o2::ccdb::addTransferHeaders(headers, {{"Valid-From", "100"}, {"Valid-Until", "200"}, {"Created", "150"}, {"ETag", "\"a\""}, {"Redirect", "/Other/7/uuid"}, {"Content-Length", "0"}});
  o2::ccdb::addTransferHeaders(headers, {{"Valid-From", "7"}, {"Valid-Until", "8"}, {"Created", "5"}, {"ETag", "\"b\""}, {"Content-Length", "0"}});
  o2::ccdb::addTransferHeaders(headers, {{"Valid-From", "7"}, {"Valid-Until", "8"}, {"Created", "5"}, {"ETag", "\"b\""}, {"Content-Length", "1000"}, {"ObjectType", "T"}});
  BOOST_CHECK_EQUAL(headers["Valid-From"], "100");
  BOOST_CHECK_EQUAL(headers["Valid-Until"], "200");
  BOOST_CHECK_EQUAL(headers["Created"], "150");
  BOOST_CHECK_EQUAL(headers["ETag"], "\"a\"");
  BOOST_CHECK_EQUAL(headers["Redirect-Valid-From"], "7");
  BOOST_CHECK_EQUAL(headers["Redirect-Valid-Until"], "8");
  BOOST_CHECK_EQUAL(headers["Redirect-Created"], "5");
  BOOST_CHECK_EQUAL(headers["Redirect-ETag"], "\"b\"");
  BOOST_CHECK_EQUAL(headers["Content-Length"], "1000");
  BOOST_CHECK_EQUAL(headers["ObjectType"], "T");
}

BOOST_AUTO_TEST_CASE(plain_entry_unchanged)
{
  // the entry, then its file download carrying the same validity
  Headers headers;
  o2::ccdb::addTransferHeaders(headers, {{"Valid-From", "100"}, {"Valid-Until", "200"}, {"Created", "150"}, {"Content-Length", "0"}});
  o2::ccdb::addTransferHeaders(headers, {{"Valid-From", "100"}, {"Valid-Until", "200"}, {"Created", "150"}, {"Content-Length", "1000"}});
  const Headers expected{{"Valid-From", "100"}, {"Valid-Until", "200"}, {"Created", "150"}, {"Content-Length", "1000"}};
  BOOST_CHECK(headers == expected);
}

BOOST_AUTO_TEST_CASE(reused_map_takes_new_entry)
{
  // a map filled by an earlier request, cleared at the start of the next one
  Headers headers{{"Valid-From", "100"}, {"Valid-Until", "200"}, {"Redirect-Valid-From", "7"}, {"Other", "x"}};
  o2::ccdb::clearTransferHeaders(headers);
  o2::ccdb::addTransferHeaders(headers, {{"Valid-From", "300"}, {"Valid-Until", "400"}});
  const Headers expected{{"Valid-From", "300"}, {"Valid-Until", "400"}, {"Other", "x"}};
  BOOST_CHECK(headers == expected);
}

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

/// \file testKeyFiles.cxx
/// \brief An installed key file (workflow-itsmft/keys), the test's argument, is
///        a configuration its detector's tracking takes.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK key files
#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Workflow/GridConfig.h"
#include "GenericTracking/Workflow/RecoParam.h"

#include "CommonUtils/ConfigurableParam.h"
#include "CommonUtils/StringUtils.h"

#include <boost/test/unit_test.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>

namespace o2::gtrk::workflow
{

namespace
{

template <DetectorLayout Det>
void checkKeys(const std::string& keys)
{
  // Of a key set twice the last value counts, without a word.
  std::set<std::string> names;
  for (const auto& entry : o2::utils::Str::tokenize(keys, ';')) {
    const auto name = entry.substr(0, entry.find('='));
    BOOST_TEST(name.starts_with(RecoParam<Det>::Instance().getName() + "."), name << " is not " << Det::name << "'s");
    BOOST_TEST(names.insert(name).second, name << " is set twice");
  }
  // Fatal on a key that does not exist.
  o2::conf::ConfigurableParam::updateFromString(keys);
  BOOST_CHECK_NO_THROW(checkRecoParam<Det>(recoParam<Det>()));
  std::uint32_t iterations = 0;
  BOOST_CHECK_NO_THROW(iterations = iterationCount(recoParam<Det>()));
  BOOST_TEST(iterations > 0U);
}

} // namespace

BOOST_AUTO_TEST_CASE(TheKeyFileIsAConfiguration)
{
  const auto& suite = boost::unit_test::framework::master_test_suite();
  BOOST_REQUIRE(suite.argc == 2);
  const std::filesystem::path path{suite.argv[1]};
  std::ifstream file{path};
  BOOST_REQUIRE(file.is_open());
  std::stringstream keys;
  keys << file.rdbuf();
  if (path.filename().string().starts_with("its-")) {
    checkKeys<detectors::ITS>(keys.str());
  } else {
    checkKeys<detectors::MFT>(keys.str());
  }
}

} // namespace o2::gtrk::workflow

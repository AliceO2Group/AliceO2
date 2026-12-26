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

#include "../src/ControlServiceHelpers.h"
#include <catch_amalgamated.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace std::literals;

namespace
{
// "command|arg" as captured by parseControl, or "no match".
std::string parse(std::string_view s)
{
  using namespace o2::framework;
  std::string_view command, arg;
  if (!ControlServiceHelpers::parseControl(s, command, arg)) {
    return "no match";
  }
  return std::string(command) + "|" + std::string(arg);
}
} // namespace

TEST_CASE("TestControlServiceHelper")
{
  std::vector<std::pair<std::string_view, std::string>> cases{
    {"foo", "no match"},
    {"CONTROL_ACTION: READY_TO_QUIT_ME", "QUIT|ME"},
    {"CONTROL_ACTION: READY_TO_QUIT_ALL", "QUIT|ALL"},
    {"   dsca  CONTROL_ACTION: READY_TO_QUIT_ME", "QUIT|ME"},
    {"CONTROL_ACTION: READY_TO_QUIT_MEX", "QUIT|ME"},
    {"CONTROL_ACTION: READY_TO_QUIT_NOW", "no match"},
    {"CONTROL_ACTION: READY_TO_QUIT_", "no match"},
    {"CONTROL_ACTION: READY_TO_STOP_ME", "no match"},
    {"CONTROL_ACTION: NOTIFY_STREAMING_STATE IDLE", "NOTIFY_STREAMING_STATE|IDLE"},
    {"   dsca  CONTROL_ACTION: NOTIFY_STREAMING_STATE STREAMING", "NOTIFY_STREAMING_STATE|STREAMING"},
    {"CONTROL_ACTION: NOTIFY_STREAMING_STATE EOS", "NOTIFY_STREAMING_STATE|EOS"},
    {"CONTROL_ACTION: NOTIFY_STREAMING_STATE EOSX", "NOTIFY_STREAMING_STATE|EOS"},
    {"CONTROL_ACTION: NOTIFY_STREAMING_STATE RUNNING", "no match"},
    {"CONTROL_ACTION: NOTIFY_STREAMING_STATEIDLE", "no match"},
    {"   asdsca  CONTROL_ACTION: NOTIFY_DEVICE_STATE STOP", "NOTIFY_DEVICE_STATE|STOP"},
    {"CONTROL_ACTION: NOTIFY_DEVICE_STATE RUNNING READY", "NOTIFY_DEVICE_STATE|RUNNING READY"},
    {"CONTROL_ACTION: NOTIFY_DEVICE_STATE READY_X", "NOTIFY_DEVICE_STATE|READY"},
    {"CONTROL_ACTION: NOTIFY_DEVICE_STATE ready", "NOTIFY_DEVICE_STATE|"},
    {"CONTROL_ACTION: NOTIFY_DEVICE_STATE ", "NOTIFY_DEVICE_STATE|"},
    {"CONTROL_ACTION: NOTIFY_DEVICE_STATE", "no match"},
    {"CONTROL_ACTION: PUT foo bar=1", "PUT|foo bar=1"},
    {"CONTROL_ACTION: PUT ", "PUT|"},
    {"CONTROL_ACTION: PUT a\nb", "PUT|a"},
    {"CONTROL_ACTION: PUT a\rb", "PUT|a"},
    {"CONTROL_ACTION: PUT a\0b"sv, "PUT|a\0b"s},
    {"CONTROL_ACTION: PUT", "no match"},
    {"CONTROL_ACTION: put x", "no match"},
    {"   asdsca  CONTROL_ACTION: ", "no match"},
    {"CONTROL_ACTION:READY_TO_QUIT_ME", "no match"},
    {"CONTROL_ACTION:  READY_TO_QUIT_ME", "no match"},
    {"CONTROL_ACTION: CONTROL_ACTION: READY_TO_QUIT_ME", "no match"},
  };
  for (auto& [input, expected] : cases) {
    CAPTURE(input);
    REQUIRE(parse(input) == expected);
  }
}

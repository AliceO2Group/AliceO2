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

// The workflow quits while one of its devices is still starting: that device
// must stop cleanly once it is able to, not be killed by the SIGTERM.
#include "Framework/ControlService.h"
#include "Framework/runDataProcessing.h"

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <string_view>
#include <thread>

using namespace o2::framework;

// Keep the device "late" from starting until the driver asked it to quit
void waitForSigterm()
{
  sigset_t pending;
  for (int i = 0; i < 2000; ++i) {
    sigpending(&pending);
    if (sigismember(&pending, SIGTERM)) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  LOG(error) << "No SIGTERM received";
  exit(1);
}

WorkflowSpec defineDataProcessing(ConfigContext const& ctx)
{
  for (int i = 1; i < ctx.argc(); ++i) {
    if (std::string_view{ctx.argv()[i - 1]} == "--id" && std::string_view{ctx.argv()[i]} == "late") {
      waitForSigterm();
    }
  }
  return {
    {.name = "source",
     .outputs = {OutputSpec{"TST", "A"}},
     .algorithm = AlgorithmSpec{[](ProcessingContext& pc) {
       pc.services().get<ControlService>().readyToQuit(QuitRequest::All);
     }}},
    {.name = "late",
     .outputs = {OutputSpec{"TST", "B"}},
     .algorithm = AlgorithmSpec{[](ProcessingContext&) {}}}};
}

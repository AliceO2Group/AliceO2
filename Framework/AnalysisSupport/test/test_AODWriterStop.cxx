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

// The workflow is stopped while the AOD writer still has its file open and
// before any EndOfStream: the writer must close the file when it is stopped,
// not leave it to ROOT at exit, where closing it can hang or crash.
#include "Framework/runDataProcessing.h"
#include "Framework/TableBuilder.h"

#include <TROOT.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unistd.h>

using namespace o2::framework;

// Fail a process which leaves ROOT files to close at exit
void failOnOpenFiles()
{
  if (auto open = gROOT->GetListOfFiles()->GetSize(); open > 0) {
    fprintf(stderr, "%d file(s) left open for ROOT to close at exit\n", open);
    _exit(1);
  }
}

WorkflowSpec defineDataProcessing(ConfigContext const&)
{
  // create gROOT first, so that the check runs before ROOT's exit-time cleanup
  gROOT->GetListOfFiles();
  std::atexit(failOnOpenFiles);
  return {DataProcessorSpec{
    .name = "endless-source",
    .outputs = {OutputSpec{"AOD", "TESTTAB"}, OutputSpec{"TFN", "TFNumber"}, OutputSpec{"TFF", "TFFilename"}},
    .algorithm = AlgorithmSpec{[](InitContext&) {
      return [count = uint64_t{0}](ProcessingContext& pc) mutable {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        pc.outputs().make<uint64_t>(Output{"TFN", "TFNumber"}) = count;
        pc.outputs().make<std::string>(Output{"TFF", "TFFilename"}) = "endless";
        auto builder = pc.outputs().make<TableBuilder>(Output{"AOD", "TESTTAB"});
        auto row = builder->persist<int32_t>({"fValue"});
        row(0, static_cast<int32_t>(count));
        // stop the driver, as a time limit would, without ever sending EndOfStream
        if (++count == 20) {
          kill(getppid(), SIGTERM);
        }
      };
    }}}};
}

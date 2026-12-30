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

// Another program listens on 127.0.0.1 at the port which the driver tries first. On macOS
// the driver can nevertheless bind it on 0.0.0.0, but its devices then connect to the other
// program: the driver must take another port, or it never knows that the devices are done.
#include "Framework/ControlService.h"
#include "Framework/runDataProcessing.h"

#include <arpa/inet.h>
#include <cstdlib>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

using namespace o2::framework;

void listenOnLocalhost()
{
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  for (int port = 40000 + getpid() % 20000; port < 64000; ++port) {
    addr.sin_port = htons(port);
    if (bind(fd, (sockaddr*)&addr, sizeof(addr)) == 0 && listen(fd, 100) == 0) {
      setenv("DPL_REMOTE_GUI_PORT", std::to_string(port).c_str(), 1);
      return;
    }
  }
  LOG(fatal) << "No port to listen on";
}

WorkflowSpec defineDataProcessing(ConfigContext const&)
{
  // Only in the driver: the devices inherit its environment
  if (getenv("DPL_REMOTE_GUI_PORT") == nullptr) {
    listenOnLocalhost();
  }
  return {
    {.name = "source",
     .outputs = {OutputSpec{"TST", "A"}},
     .algorithm = AlgorithmSpec{[](ProcessingContext& pc) {
       pc.services().get<ControlService>().readyToQuit(QuitRequest::All);
     }}}};
}

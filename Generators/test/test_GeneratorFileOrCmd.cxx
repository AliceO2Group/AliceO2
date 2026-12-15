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

#define BOOST_TEST_MODULE Test GeneratorFileOrCmd class
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <Generators/GeneratorFileOrCmd.h>
#include <sys/resource.h>
#include <csignal>
#include <cerrno>
#include <cstdio>
#include <chrono>
#include <thread>

namespace
{
// Exposes the protected command handling of GeneratorFileOrCmd
struct CmdRunner : public o2::eventgen::GeneratorFileOrCmd {
  using GeneratorFileOrCmd::executeCmdLine;
  using GeneratorFileOrCmd::terminateCmd;
  pid_t pid() const { return mCmdPid; }
};

double childrenCPU()
{
  rusage ru{};
  getrusage(RUSAGE_CHILDREN, &ru);
  auto sec = [](const timeval& t) { return t.tv_sec + 1e-6 * t.tv_usec; };
  return sec(ru.ru_utime) + sec(ru.ru_stime);
}
} // namespace

// The CPU time of a generator started behind an intermediate shell must
// reach RUSAGE_CHILDREN when the command is terminated
BOOST_AUTO_TEST_CASE(terminateCmd_accounts_grandchild_cpu)
{
  CmdRunner runner;
  const double before = childrenCPU();
  // The trailing "; true" keeps sh from exec'ing the inner command
  BOOST_REQUIRE(runner.executeCmdLine("sh -c 'while :; do :; done'; true"));
  const pid_t pgid = runner.pid();
  BOOST_REQUIRE(pgid > 0);
  std::this_thread::sleep_for(std::chrono::seconds(1));
  BOOST_REQUIRE(runner.terminateCmd());
  const double gained = childrenCPU() - before;
  BOOST_TEST_MESSAGE("children CPU gained: " << gained << " s");
  BOOST_CHECK_GT(gained, 0.5);
  // No process of the command's group is left
  errno = 0;
  BOOST_CHECK(kill(-pgid, 0) == -1 && errno == ESRCH);
}

// A command that exits by itself within the grace period is not killed
BOOST_AUTO_TEST_CASE(terminateCmd_lets_command_finish)
{
  CmdRunner runner;
  BOOST_REQUIRE(runner.executeCmdLine("sleep 0.2; touch generatorFileOrCmd_finished"));
  const pid_t pgid = runner.pid();
  BOOST_REQUIRE(runner.terminateCmd(5000));
  BOOST_CHECK(std::remove("generatorFileOrCmd_finished") == 0);
  errno = 0;
  BOOST_CHECK(kill(-pgid, 0) == -1 && errno == ESRCH);
}

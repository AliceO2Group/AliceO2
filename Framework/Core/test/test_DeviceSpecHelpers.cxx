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

#include "Mocking.h"
#include "Framework/WorkflowSpec.h"
#include "Framework/DataProcessorSpec.h"
#include "Framework/DeviceExecution.h"
#include "Framework/DriverConfig.h"
#include "Framework/ResourcePolicyHelpers.h"
#include "Framework/RuntimeError.h"
#include "../src/DeviceSpecHelpers.h"
#include <catch_amalgamated.hpp>
#include <sstream>
#include <cstring>
#include <vector>
#include <map>
#include <cstring>
#include "../src/SimpleResourceManager.h"
#include "../src/ComputingResourceHelpers.h"

namespace o2::framework
{

using CheckMatrix = std::map<std::string, std::vector<std::pair<std::string, std::string>>>;

// search for an option in the device execution
bool search(DeviceExecution const& execution, std::string const& option, std::string const& argument)
{
  bool foundOption = false;
  for (auto const& execArg : execution.args) {
    if (execArg == nullptr) {
      break;
    }
    if (!foundOption) {
      foundOption = option == execArg;
    } else if (argument == execArg) {
      return true;
    } else {
      // the required argument to the option is not found
      foundOption = false;
    }
  }
  return false;
}

// create the device execution from the device specs and process the command line arguments
// the check matrix contains a map of options to be founf per processor
void check(const std::vector<std::string>& arguments,
           const std::vector<ConfigParamSpec>& workflowOptions,
           const std::vector<DeviceSpec>& deviceSpecs,
           CheckMatrix& matrix)
{
  std::stringstream output;
  for (auto const& arg : arguments) {
    output << " " << arg;
  }

  std::vector<DeviceExecution> deviceExecutions(deviceSpecs.size());
  std::vector<DeviceControl> deviceControls(deviceSpecs.size());
  std::vector<DataProcessorInfo> dataProcessorInfos;
  for (auto& [name, _] : matrix) {
    dataProcessorInfos.push_back(DataProcessorInfo{
      .name = name,
      .executable = "executable-name",
      .cmdLineArgs = arguments,
      .workflowOptions = workflowOptions,
    });
  }
  DriverConfig driverConfig{};
  DeviceSpecHelpers::prepareArguments(true, true, false, 8080,
                                      driverConfig,
                                      dataProcessorInfos,
                                      deviceSpecs,
                                      deviceExecutions,
                                      deviceControls, {},
                                      "workflow-id");

  for (size_t index = 0; index < deviceSpecs.size(); index++) {
    const auto& deviceSpec = deviceSpecs[index];
    const auto& deviceExecution = deviceExecutions[index];
    std::stringstream execArgs;
    for (const auto& arg : deviceExecution.args) {
      if (arg == nullptr) {
        // the nullptr terminates the argument list
        break;
      }
      execArgs << "  " << arg;
    }
    for (auto const& testCase : matrix[deviceSpec.name]) {
      INFO(std::string("can not find option: ") + testCase.first + " " + testCase.second);
      REQUIRE(search(deviceExecution, testCase.first, testCase.second));
    }
  }
}

TEST_CASE("test_prepareArguments")
{
  int lm[1][2] = {{1, 2}};
  std::string om[2][3] = {{"MC", "/path/L0.root", ""}, {"", "/path/L1.root", "1"}};
  std::vector<ConfigParamSpec> workflowOptions{
    {"foo", VariantType::String, "bar", {"charlie foxtrot"}},
    {"depth", VariantType::Int, 1, {"height"}},
    {"labeled", VariantType::LabeledArrayInt, LabeledArray<int>{&lm[0][0], 1, 2, {"r"}, {"c1", "c2"}}, {"a labeled array"}},
    {"aod-metadata-origins", VariantType::LabeledArrayString, LabeledArray<std::string>{&om[0][0], 2, 3, {"EMB", "AOD"}, {"DataType", "source", "disable"}}, {"metadata per origin"}},
  };
  std::string labeledDefault = R"({"labels_rows":["r"],"labels_cols":["c1","c2"],"values":[[1,2]]})";
  std::string originsDefault = R"({"labels_rows":["EMB","AOD"],"labels_cols":["DataType","source","disable"],"values":[["MC","/path/L0.root",""],["","/path/L1.root","1"]]})";
  std::string labeledOther = R"({"labels_rows":["r"],"labels_cols":["c1","c2"],"values":[[3,4]]})";

  auto algorithm = [](ProcessingContext& /*ctx*/) {};

  WorkflowSpec workflow{
    {"processor0",
     {},
     {OutputSpec{{"output"}, "TST", "DUMMYDATA", 0, Lifetime::Timeframe}},
     AlgorithmSpec(algorithm),
     Options{
       {"mode", VariantType::String, "default", {"The Mode"}},
     }},
    {"processor1",
     {InputSpec{"input", "TST", "DUMMYDATA", 0, Lifetime::Timeframe}},
     {},
     AlgorithmSpec(algorithm),
     Options{
       {"mode", VariantType::String, "default", {"The Mode"}},
     }},
  };

  std::vector<DeviceSpec> deviceSpecs;

  std::vector<ComputingResource> resources = {ComputingResourceHelpers::getLocalhostResource()};
  auto rm = std::make_unique<SimpleResourceManager>(resources);

  auto configContext = makeEmptyConfigContext();
  auto channelPolicies = ChannelConfigurationPolicy::createDefaultPolicies(*configContext);
  auto callbacksPolicies = CallbacksPolicy::createDefaultPolicies();

  DeviceSpecHelpers::dataProcessorSpecs2DeviceSpecs(workflow,
                                                    channelPolicies,
                                                    CompletionPolicy::createDefaultPolicies(),
                                                    callbacksPolicies,
                                                    deviceSpecs,
                                                    *rm, "workflow-id", *configContext);

  // Now doing the test cases
  CheckMatrix matrix;

  // checking with empty command line arguments, all processors must have the options with
  // default arguments
  matrix["processor0"] = {{"--depth", "1"}, {"--foo", "bar"}, {"--mode", "default"}};
  matrix["processor1"] = matrix["processor0"];
  check({}, workflowOptions, deviceSpecs, matrix);

  // checking with unknown arguments, silently ignored, same test matrix
  check({"--unknown", "option"}, workflowOptions, deviceSpecs, matrix);

  // configuring mode, both devices must have the option set
  matrix["processor0"] = {{"--depth", "1"}, {"--foo", "bar"}, {"--mode", "silly"}};
  matrix["processor1"] = matrix["processor0"];
  check({"--mode", "silly"}, workflowOptions, deviceSpecs, matrix);

  // configuring option group, only processor0 must have the option set, processor1 default
  matrix["processor0"] = {{"--depth", "1"}, {"--foo", "bar"}, {"--mode", "silly"}};
  matrix["processor1"] = {{"--depth", "1"}, {"--foo", "bar"}, {"--mode", "default"}};
  check({"--processor0", "--mode silly"}, workflowOptions, deviceSpecs, matrix);

  // processor0 must have the mode set to silly via option group, processor1 advanced from the argument
  matrix["processor0"] = {{"--depth", "1"}, {"--foo", "bar"}, {"--mode", "silly"}};
  matrix["processor1"] = {{"--depth", "1"}, {"--foo", "bar"}, {"--mode", "advanced"}};
  check({"--mode", "advanced", "--processor0", "--mode silly"}, workflowOptions, deviceSpecs, matrix);

  // both devices have the workflow option propagated, others defaulted
  matrix["processor0"] = {{"--depth", "2"}, {"--foo", "bar"}, {"--mode", "default"}};
  matrix["processor1"] = matrix["processor0"];
  check({"--depth", "2"}, workflowOptions, deviceSpecs, matrix);

  // both devices have the workflow option propagated, processor0 mode silly via option group
  matrix["processor0"] = {{"--depth", "2"}, {"--foo", "bar"}, {"--mode", "silly"}};
  matrix["processor1"] = {{"--depth", "2"}, {"--foo", "bar"}, {"--mode", "default"}};
  check({"--depth", "2", "--processor0", "--mode silly"}, workflowOptions, deviceSpecs, matrix);

  // a LabeledArray workflow option is forwarded as a single JSON argument, defaulted or set
  matrix["processor0"] = {{"--depth", "1"}, {"--labeled", labeledDefault}, {"--aod-metadata-origins", originsDefault}};
  matrix["processor1"] = matrix["processor0"];
  check({}, workflowOptions, deviceSpecs, matrix);
  matrix["processor0"] = {{"--depth", "1"}, {"--labeled", labeledOther}};
  matrix["processor1"] = matrix["processor0"];
  check({"--labeled", labeledOther}, workflowOptions, deviceSpecs, matrix);
}

TEST_CASE("CheckOptionReworking")
{
  {
    std::vector<DataProcessorInfo> infos = {
      {.cmdLineArgs = {"--driver-client-backend", "foo"}},
      {}};
    DeviceSpecHelpers::reworkHomogeneousOption(infos, "--driver-client-backend", "stdout://");
    REQUIRE(infos[0].cmdLineArgs[1] == "foo");
    REQUIRE(infos[1].cmdLineArgs[1] == "foo");
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {.cmdLineArgs = {"--driver-client-backend", "foo"}},
      {.cmdLineArgs = {"--driver-client-backend", "bar"}}};
    REQUIRE_THROWS_AS(DeviceSpecHelpers::reworkHomogeneousOption(infos, "--driver-client-backend", "stdout://"), o2::framework::RuntimeErrorRef);
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {.cmdLineArgs = {"--driver-client-backend", "foo"}},
      {.cmdLineArgs = {"--driver-client-backend", "foo"}}};
    DeviceSpecHelpers::reworkHomogeneousOption(infos, "--driver-client-backend", "stdout://");
    REQUIRE(infos[0].cmdLineArgs[1] == "foo");
    REQUIRE(infos[1].cmdLineArgs[1] == "foo");
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {.cmdLineArgs = {"foo", "bar"}},
      {.cmdLineArgs = {"fnjcnak", "foo"}}};
    DeviceSpecHelpers::reworkHomogeneousOption(infos, "--driver-client-backend", "stdout://");
    REQUIRE(infos[0].cmdLineArgs[3] == "stdout://");
    REQUIRE(infos[1].cmdLineArgs[3] == "stdout://");
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {.cmdLineArgs = {"foo", "bar", "--driver-client-backend", "bar"}},
      {.cmdLineArgs = {"fnjcnak", "foo"}}};
    DeviceSpecHelpers::reworkHomogeneousOption(infos, "--driver-client-backend", "stdout://");
    REQUIRE(infos[0].cmdLineArgs[3] == "bar");
    REQUIRE(infos[1].cmdLineArgs[3] == "bar");
  }
}

TEST_CASE("CheckIntegerReworking")
{
  {
    std::vector<DataProcessorInfo> infos = {
      {{}, {}, {"--readers", "2"}},
      {}};
    DeviceSpecHelpers::reworkIntegerOption(
      infos, "--readers", nullptr, 1, [](long long x, long long y) { return x > y ? x : y; });
    REQUIRE(infos[0].cmdLineArgs[1] == "2");
    REQUIRE(infos[1].cmdLineArgs[1] == "2");
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {},
      {}};
    DeviceSpecHelpers::reworkIntegerOption(
      infos, "--readers", nullptr, 1, [](long long x, long long y) { return x > y ? x : y; });
    REQUIRE(infos[0].cmdLineArgs.size() == 0);
    REQUIRE(infos[1].cmdLineArgs.size() == 0);
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {},
      {}};
    DeviceSpecHelpers::reworkIntegerOption(
      infos, "--readers", []() { return 1; }, 3, [](long long x, long long y) { return x > y ? x : y; });
    REQUIRE(infos[0].cmdLineArgs.size() == 2);
    REQUIRE(infos[1].cmdLineArgs.size() == 2);
    REQUIRE(infos[0].cmdLineArgs[1] == "1");
    REQUIRE(infos[1].cmdLineArgs[1] == "1");
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {{}, {}, {"--readers", "2"}},
      {{}, {}, {"--readers", "3"}}};
    DeviceSpecHelpers::reworkIntegerOption(
      infos, "--readers", []() { return 1; }, 1, [](long long x, long long y) { return x > y ? x : y; });
    REQUIRE(infos[0].cmdLineArgs.size() == 2);
    REQUIRE(infos[1].cmdLineArgs.size() == 2);
    REQUIRE(infos[0].cmdLineArgs[1] == "3");
    REQUIRE(infos[1].cmdLineArgs[1] == "3");
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {{}, {}, {"--readers", "3"}},
      {{}, {}, {"--readers", "2"}}};
    DeviceSpecHelpers::reworkIntegerOption(
      infos, "--readers", []() { return 1; }, 1, [](long long x, long long y) { return x > y ? x : y; });
    REQUIRE(infos[0].cmdLineArgs.size() == 2);
    REQUIRE(infos[1].cmdLineArgs.size() == 2);
    REQUIRE(infos[0].cmdLineArgs[1] == "3");
    REQUIRE(infos[1].cmdLineArgs[1] == "3");
  }
  {
    std::vector<DataProcessorInfo> infos = {
      {.cmdLineArgs = {"foo", "bar", "--readers", "3"}},
      {.cmdLineArgs = {"--readers", "2"}}};
    DeviceSpecHelpers::reworkIntegerOption(
      infos, "--readers", []() { return 1; }, 1, [](long long x, long long y) { return x > y ? x : y; });
    REQUIRE(infos[0].cmdLineArgs.size() == 4);
    REQUIRE(infos[1].cmdLineArgs.size() == 2);
    REQUIRE(infos[0].cmdLineArgs[3] == "3");
    REQUIRE(infos[1].cmdLineArgs[1] == "3");
  }
}

TEST_CASE("Check validity of the workflow")
{
  WorkflowSpec workflow1{
    {
      .name = "processor0",
      .outputs = {OutputSpec{{"output"}, "TST", "DUMMYDATA", 0, Lifetime::Timeframe}},
    },
    {
      .name = "processor1",
      .inputs = {InputSpec{"input", "TST", "DUMMYDATA", 0, Lifetime::Timeframe}},
    },
  };
  REQUIRE_NOTHROW(DeviceSpecHelpers::validate(workflow1));

  WorkflowSpec workflow2{
    {
      .name = "processor0",
      .outputs = {OutputSpec{{"output"}, "TST", "DUMMYDATA", 0, Lifetime::Timeframe},
                  OutputSpec{{"output2"}, "TST", "DUMMYDATA", 0, Lifetime::Timeframe}},
    },
    {
      .name = "processor1",
      .inputs = {InputSpec{"input", "TST", "DUMMYDATA", 0, Lifetime::Timeframe}},
    },
  };
  REQUIRE_THROWS(DeviceSpecHelpers::validate(workflow2));

  WorkflowSpec workflow3{
    {
      .name = "processor0",
      .outputs = {OutputSpec{{"output"}, "TST", "DUMMYDATA", 0, Lifetime::Timeframe},
                  OutputSpec{{"output2"}, "TST", "DUMMYDATA", 2, Lifetime::Sporadic}},
    },
    {
      .name = "processor1",
      .outputs = {OutputSpec{{"output"}, "TST", "DUMMYDATA", 1, Lifetime::Timeframe},
                  OutputSpec{{"output2"}, "TST", "DUMMYDATA", 2, Lifetime::Sporadic}},
    },
    {
      .name = "processor2",
      .inputs = {InputSpec{"input", "TST", "DUMMYDATA", 2, Lifetime::Timeframe}},
    },
  };
  REQUIRE_NOTHROW(DeviceSpecHelpers::validate(workflow3));

  WorkflowSpec workflow4{
    {
      .name = "processor0",
      .outputs = {OutputSpec{{"output"}, "TST", "DUMMYDATA", 0, Lifetime::Timeframe},
                  OutputSpec{{"output2"}, "TST", "DUMMYDATA", 2, Lifetime::Sporadic}},
    },
    {
      .name = "processor1",
      .outputs = {OutputSpec{{"output"}, "TST", "DUMMYDATA", 0, Lifetime::Timeframe},
                  OutputSpec{{"output2"}, "TST", "DUMMYDATA", 2, Lifetime::Sporadic}},
    },
    {
      .name = "processor2",
      .inputs = {InputSpec{"input", "TST", "DUMMYDATA", 2, Lifetime::Timeframe}},
    },
  };
  REQUIRE_THROWS(DeviceSpecHelpers::validate(workflow4));
}

TEST_CASE("Devices which share cannot be in a cycle")
{
  // The channels as DPL would make them, forwarding included.
  using Channels = std::vector<std::string>;
  auto device = [](std::string const& name, Channels const& from, Channels const& to) {
    DeviceSpec spec{.name = name, .id = name, .maxInputTimeslices = 1, .labels = {{"shareable"}}};
    for (auto& other : from) {
      spec.inputChannels.push_back({.name = "from_" + other + "_to_" + name});
    }
    for (auto& other : to) {
      spec.outputChannels.push_back({.name = "from_" + name + "_to_" + other});
    }
    return spec;
  };
  // P is read by all of A, B and C: each forwards it to the next one.
  std::vector<DeviceSpec> chain{device("P", {}, {"A"}), device("A", {"P"}, {"B"}), device("B", {"A"}, {"C"}), device("C", {"B"}, {})};
  auto adjacent = chain;
  REQUIRE_NOTHROW(DeviceSpecHelpers::muxDevices(adjacent, "A,B"));
  auto whole = chain;
  REQUIRE_NOTHROW(DeviceSpecHelpers::muxDevices(whole, "A,B,C"));
  REQUIRE(whole.size() == 2);
  REQUIRE_THROWS_AS(DeviceSpecHelpers::muxDevices(chain, "A,C"), RuntimeErrorRef);

  // A -> B and C -> D: each group is fine alone, but not both.
  std::vector<DeviceSpec> pairs{device("P", {}, {"A", "C"}), device("A", {"P"}, {"B"}), device("B", {"A"}, {}),
                                device("C", {"P"}, {"D"}), device("D", {"C"}, {})};
  for (auto* alone : {"A,D", "B,C"}) {
    auto devices = pairs;
    REQUIRE_NOTHROW(DeviceSpecHelpers::muxDevices(devices, alone));
  }
  REQUIRE_THROWS_AS(DeviceSpecHelpers::muxDevices(pairs, "A,D;B,C"), RuntimeErrorRef);
}

TEST_CASE("Devices which share keep their own options")
{
  std::vector<DeviceSpec> devices;
  for (auto* name : {"A", "B"}) {
    devices.push_back({.name = name, .id = name, .inputChannels = {{.name = std::string("from_P_to_") + name}}, .options = {{"mode", VariantType::String, std::string("default") + name, {"The Mode"}}, {"flag", VariantType::Bool, false, {"A flag"}}}, .maxInputTimeslices = 1, .labels = {{"shareable"}}});
  }
  devices[1].options.push_back({"list,l", VariantType::String, "", {"Only in B"}});
  devices[1].options.push_back({"channel-config", VariantType::String, "name=raw", {"Of the device"}});
  DeviceSpecHelpers::muxDevices(devices, "A,B");
  REQUIRE(devices.size() == 1);
  REQUIRE(devices[0].options.size() == 2);

  auto arguments = [&devices](std::vector<std::string> const& commandLine) {
    std::vector<DeviceExecution> executions(1);
    std::vector<DeviceControl> controls(1);
    std::vector<DataProcessorInfo> infos{{.name = "A", .executable = "exe", .cmdLineArgs = commandLine}, {.name = "B", .executable = "exe", .cmdLineArgs = commandLine}};
    DeviceSpecHelpers::prepareArguments(true, true, false, 8080, DriverConfig{}, infos, devices, executions, controls, {}, "workflow-id");
    return executions[0];
  };
  auto execution = arguments({});
  REQUIRE(search(execution, "--mode", "defaultA"));
  REQUIRE(search(execution, "--B.mode", "defaultB"));
  REQUIRE(search(execution, "--B.list", ""));
  REQUIRE(search(execution, "--channel-config", "name=raw"));
  execution = arguments({"--mode", "x", "--list", "[1, 2]"});
  REQUIRE(search(execution, "--mode", "x"));
  REQUIRE(search(execution, "--B.mode", "x"));
  REQUIRE(search(execution, "--B.list", "[1, 2]"));
  execution = arguments({"--A", "--mode y", "--B", "--mode z --flag --session other"});
  REQUIRE(search(execution, "--mode", "y"));
  REQUIRE(search(execution, "--B.mode", "z"));
  // What is the device's comes from the first one only.
  REQUIRE(search(execution, "--session", "dpl_workflow-id"));
  auto isArg = [&execution](std::string const& wanted) { return std::ranges::count_if(execution.args, [&wanted](char const* arg) { return arg && wanted == arg; }); };
  REQUIRE(isArg("--B.flag") == 1);
  REQUIRE(isArg("--flag") == 0);
  REQUIRE(isArg("--session") == 1);
}

TEST_CASE("Devices which share come from one command line")
{
  std::vector<DeviceSpec> devices;
  for (auto* name : {"A", "B"}) {
    devices.push_back({.name = name, .id = name, .inputChannels = {{.name = std::string("from_P_to_") + name}}, .maxInputTimeslices = 1, .labels = {{"shareable"}}});
  }
  std::vector<DataProcessorInfo> infos{{.name = "A", .executable = "a", .cmdLineArgs = {"-b"}}, {.name = "B", .executable = "b", .cmdLineArgs = {"-b"}}};
  REQUIRE_THROWS_AS(DeviceSpecHelpers::muxDevices(devices, "A,B", infos), RuntimeErrorRef);
  infos[1] = {.name = "B", .executable = "a", .cmdLineArgs = {"--other"}};
  REQUIRE_THROWS_AS(DeviceSpecHelpers::muxDevices(devices, "A,B", infos), RuntimeErrorRef);
  infos[1].cmdLineArgs = infos[0].cmdLineArgs;
  REQUIRE_NOTHROW(DeviceSpecHelpers::muxDevices(devices, "A,B", infos));
  REQUIRE(devices.size() == 1);
}

TEST_CASE("Devices which cannot share")
{
  std::vector<DeviceSpec> devices;
  for (auto* name : {"A", "B"}) {
    devices.push_back({.name = name, .id = name, .inputChannels = {{.name = std::string("from_P_to_") + name}}, .resourcePolicy = ResourcePolicyHelpers::trivialTask(".*"), .maxInputTimeslices = 1, .labels = {{"shareable"}}});
  }
  auto refusal = [](std::vector<DeviceSpec> devices, bool o2control = false, std::string const& groups = "") -> std::string {
    try {
      DeviceSpecHelpers::muxDevices(devices, groups.empty() ? devices[0].id + "," + devices[1].id : groups, {}, o2control);
    } catch (RuntimeErrorRef ref) {
      return error_from_ref(ref).what;
    }
    return "";
  };
  REQUIRE(refusal(devices) == "");
  SECTION("Each of them only once")
  {
    CHECK(refusal(devices, false, "A,A") == "Cannot run A twice in the same device.");
    CHECK(refusal(devices, false, "A,B,A") == "Cannot run A twice in the same device.");
  }
  SECTION("Only the first one gets offers")
  {
    auto policy = [&](int which, ResourcePolicy const& policy) {
      devices[0].resourcePolicy = devices[1].resourcePolicy = ResourcePolicyHelpers::trivialTask(".*");
      devices[which].resourcePolicy = policy;
      return refusal(devices);
    };
    auto memory = ResourcePolicyHelpers::sharedMemoryBoundTask(".*", 1000);
    auto custom = memory;
    custom.minRequired = {};
    CHECK(policy(1, ResourcePolicy::createDefaultPolicies().back()) == "");
    CHECK(policy(1, ResourcePolicy{}) == "");
    CHECK(policy(1, ResourcePolicyHelpers::cpuBoundTask(".*")).starts_with("Cannot run B in the same device as A: its resource policy cpu-bound"));
    CHECK(policy(0, memory) == "");
    CHECK(policy(1, memory).starts_with("Cannot run B in the same device as A: its resource policy shm-bound"));
    CHECK(policy(1, custom).starts_with("Cannot run B in the same device as A: its resource policy shm-bound"));
    CHECK(policy(1, ResourcePolicyHelpers::rateLimitedSharedMemoryBoundTask(".*", 1000, 1)).starts_with("Cannot run B in the same device as A: its resource policy ratelimited-shm-bound"));
  }
  SECTION("The device is expendable or not as a whole")
  {
    devices[0].labels.push_back({"expendable"});
    CHECK(refusal(devices) == "Cannot run B in the same device as A: only one of them is expendable.");
    devices[1].labels.push_back({"expendable"});
    CHECK(refusal(devices) == "");
  }
  SECTION("ECS does not know the channels inside a device")
  {
    CHECK(refusal(devices, true) == "");
    devices[0].outputChannels = {{.name = "from_A_to_B"}};
    devices[1].inputChannels = {{.name = "from_A_to_B"}};
    CHECK(refusal(devices) == "");
    CHECK(refusal(devices, true).starts_with("Cannot run B in a shared device with --o2-control"));
  }
  SECTION("<member>.<option> is an option of that member only")
  {
    auto option = [&](std::string const& name) {
      devices[0].options = {{name, VariantType::Int, 1, {"An option"}}};
      return refusal(devices);
    };
    CHECK(option("Bc") == "");
    CHECK(option("B.c").starts_with("Cannot run B in the same device as A: --B.c"));
    CHECK(option("B,b").starts_with("Cannot run B in the same device as A: --B"));
    devices[0].options.clear();
    devices[1].name = devices[1].id = "A.B";
    CHECK(refusal(devices).starts_with("Cannot run A.B in the same device as A: --A.B"));
    std::swap(devices[0], devices[1]);
    CHECK(refusal(devices).starts_with("Cannot run A in the same device as A.B: --A.B"));
    devices[0].name = devices[0].id = "AB";
    CHECK(refusal(devices) == "");
  }
}

TEST_CASE("CheckReworkingEnv")
{
  DeviceSpec spec{.inputTimesliceId = 1};
  std::string env = "FOO={timeslice0}";
  REQUIRE(DeviceSpecHelpers::reworkTimeslicePlaceholder(env, spec) == "FOO=1");
  env = "FOO={timeslice0} BAR={timeslice4}";
  REQUIRE(DeviceSpecHelpers::reworkTimeslicePlaceholder(env, spec) == "FOO=1 BAR=5");
  env = "FOO={timeslice0} BAR={timeslice4} BAZ={timeslice5}";
  REQUIRE(DeviceSpecHelpers::reworkTimeslicePlaceholder(env, spec) == "FOO=1 BAR=5 BAZ=6");
  env = "";
  REQUIRE(DeviceSpecHelpers::reworkTimeslicePlaceholder(env, spec) == "");
  env = "Plottigat";
  REQUIRE(DeviceSpecHelpers::reworkTimeslicePlaceholder(env, spec) == "Plottigat");
  env = "{timeslice}";
  REQUIRE(DeviceSpecHelpers::reworkTimeslicePlaceholder(env, spec) == "{timeslice}");
  env = "{timeslicepluto";
  REQUIRE(DeviceSpecHelpers::reworkTimeslicePlaceholder(env, spec) == "{timeslicepluto");
}

} // namespace o2::framework

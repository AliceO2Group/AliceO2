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

/// \file ProgramOptions.h
/// \brief The command line of GenericTracking's executables: Boost's
///        program_options, its parse with the help, the detector option's
///        layout, the frame of a tool's main.
///
/// Boost's typed_value::notify dereferences an any_cast result that GCC cannot
/// prove non-null. GCC's -Wnull-dereference comes from its optimiser after the
/// code is inlined into the executable's translation unit, where the -isystem
/// of Boost's headers does not silence it.

#ifndef GTRK_BASE_PROGRAMOPTIONS_H_
#define GTRK_BASE_PROGRAMOPTIONS_H_

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#include <boost/program_options.hpp>
#pragma GCC diagnostic pop

#include "GenericTracking/Base/LayerSpec.h"

#include <cstdint>
#include <exception>
#include <format>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace o2::gtrk
{

/// Parses \a argv by \a description into \a vm. The exit code where the
/// tool stops: 0 after printing the help (--help, before any required option
/// is asked for), 1 after printing a bad command line's error with the help;
/// none to go on.
[[nodiscard]] inline std::optional<std::int32_t> parseCommandLine(std::int32_t argc, char** argv, const boost::program_options::options_description& description, boost::program_options::variables_map& vm)
{
  namespace bpo = boost::program_options;
  try {
    bpo::store(bpo::parse_command_line(argc, argv, description), vm);
    if (vm.contains("help")) {
      std::cout << description << '\n';
      return 0;
    }
    bpo::notify(vm);
  } catch (const bpo::error& error) {
    std::cerr << error.what() << "\n\n"
              << description << '\n';
    return 1;
  }
  return std::nullopt;
}

/// What `f.template operator()<Det>()` returns for the layout among \a Dets
/// whose name is \a name. Throws std::invalid_argument, naming \a Dets, for
/// another name.
template <DetectorLayout... Dets, typename F>
[[nodiscard]] auto forLayout(std::string_view name, const F& f)
{
  using Result = std::common_type_t<decltype(f.template operator()<Dets>())...>;
  std::optional<Result> result;
  static_cast<void>(((name == Dets::name && (result.emplace(f.template operator()<Dets>()), true)) || ...));
  if (!result) {
    std::string names;
    ((names += std::string{names.empty() ? "" : ", "} + Dets::name), ...);
    throw std::invalid_argument(std::format("unknown detector '{}': {}", name, names));
  }
  return std::move(*result);
}

/// A tool's main: \a run's exit code, 1 after printing an exception that
/// leaves it.
inline std::int32_t runTool(std::int32_t argc, char** argv, std::int32_t (*run)(std::int32_t, char**))
{
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}

} // namespace o2::gtrk

#endif // GTRK_BASE_PROGRAMOPTIONS_H_

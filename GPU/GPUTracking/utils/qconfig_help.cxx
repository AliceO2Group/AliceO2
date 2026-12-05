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

/// \file qconfig_help.cxx
/// \author David Rohr

#include <cstdio>
#include <cstdlib>
#include <memory.h>
#include <utility>
#include <vector>
#include <algorithm>
#include <concepts>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#define QCONFIG_INTERNAL
#include "qconfig.h"
#undef QCONFIG_INTERNAL
#include "qconfig_helpers.h"
#include "qconfig_internal_helpers.h"
#include "qconfig_cxx_helpers.h"

#define QCONFIG_PARSER_CXX

namespace qConfig
{

template <typename T>
inline void qAddOptionMessage(qConfigSettings<T>& settings, T& ref)
{
  if (settings.message) {
    std::string tmp = print_type(ref);
    std::string msg = std::string(settings.message) + "\n";
    printf(msg.c_str(), tmp.c_str());
  }
}

using qConfigHelpEntries = std::vector<std::pair<const char*, std::function<void()>>>; // Name (nullptr for non-options) and print function of help entries

static void qConfigHelpPrintSorted(qConfigHelpEntries& options, const qConfigHelpEntries& other) // Prints the options sorted by name, then the other entries in the listed order
{
  std::stable_sort(options.begin(), options.end(), [](const auto& a, const auto& b) { return std::lexicographical_compare(a.first, a.first + strlen(a.first), b.first, b.first + strlen(b.first), [](char x, char y) { return tolower(x) < tolower(y); }); });
  for (const auto& entry : options) {
    entry.second();
  }
  for (const auto& entry : other) {
    entry.second();
  }
}

void qConfigHelp(const char* subConfig, int32_t followSub)
{
  if (followSub < 2) {
    printf("Usage Info:");
  }
#define QCONFIG_HELP
#include "qconfig_internal.h"
#undef QCONFIG_HELP
  if (followSub < 2) {
    printf("\n");
  }
}

} // end namespace qConfig

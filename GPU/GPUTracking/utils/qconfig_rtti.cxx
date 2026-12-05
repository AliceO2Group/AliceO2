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

/// \file qconfig_rtti.cxx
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
#include "qconfig_rtti.h"
#include "qconfig_internal_helpers.h"

#define QCONFIG_PARSER_CXX
#define QCONFIG_INSTANCE 2
#include "qconfig_internal.h"
#undef QCONFIG_INSTANCE

namespace qConfig
{

namespace internal
{
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-var-tracking-assignments") // qConfigGenRTTI exceeds GCC's variable-tracking size limit with -g
#endif
#include "qconfig_genrtti.inc"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
} // namespace internal

std::tuple<std::vector<qConfigRTTIentry>, std::vector<std::string>> qConfigGenRTTI(const std::vector<std::string>* configStructs) { return internal::qConfigGenRTTI(configStructs); }

} // end namespace qConfig

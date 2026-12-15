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

/// \file qconfig_print.cxx
/// \author David Rohr

#include <vector>
#include <functional>
#include <iostream>
#include <string>
#define QCONFIG_INTERNAL
#include "qconfig.h"
#undef QCONFIG_INTERNAL
#include "qconfig_helpers.h"
#include "qconfig_internal_helpers.h"

#define QCONFIG_PARSER_CXX
#define QCONFIG_INSTANCE 2
#include "qconfig_internal.h"
#undef QCONFIG_INSTANCE

namespace qConfig
{

#include "qconfig_print.inc"

void qConfigPrint()
{
  for (auto& f : qprint_global) {
    f();
  }
}

} // end namespace qConfig

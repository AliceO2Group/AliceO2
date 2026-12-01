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

/// \file unique_file.h
/// \author David Rohr

#ifndef Q_UNIQUE_FILE_H
#define Q_UNIQUE_FILE_H

#include <cstdio>
#include <memory>

namespace o2::gpu
{
struct unique_file_deleter {
  void operator()(FILE* fp) const { fclose(fp); }
};
using unique_file = std::unique_ptr<FILE, unique_file_deleter>; // FILE* closed with fclose when going out of scope: unique_file fp(fopen(name, mode));
} // namespace o2::gpu

#endif // Q_UNIQUE_FILE_H

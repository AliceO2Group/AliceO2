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

/// \file trackBenchRun.cxx
/// \brief The bench's run of one detector layout, `GTRK_BENCH_DETECTOR`, in a
///        unit of its own: compiled once per layout (study/CMakeLists.txt).

#include "TrackBench.h"

namespace o2::gtrk
{
extern template class Tracker<detectors::GTRK_BENCH_DETECTOR>;
} // namespace o2::gtrk

namespace o2::gtrk::study
{
extern template class TruthStudies<detectors::GTRK_BENCH_DETECTOR>;
template std::int32_t track<detectors::GTRK_BENCH_DETECTOR>(const Options& options);
} // namespace o2::gtrk::study

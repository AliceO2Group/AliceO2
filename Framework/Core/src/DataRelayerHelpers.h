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
#ifndef O2_FRAMEWORK_DATARELAYERHELPERS_H_
#define O2_FRAMEWORK_DATARELAYERHELPERS_H_

#include "Framework/InputRoute.h"
#include "Framework/DataRelayer.h"
#include <vector>

namespace o2::framework
{

struct DataRelayerHelpers {
  /// Calculate how many input routes there are, doublecounting different
  /// timeslices.
  static std::vector<size_t> createDistinctRouteIndex(std::vector<InputRoute> const&);
  /// This converts from InputRoute to the associated DataDescriptorMatcher.
  static std::vector<data_matcher::DataDescriptorMatcher> createInputMatchers(std::vector<InputRoute> const&);
  /// Index the routes at the positions @a distinct for the lookup in matchToContext.
  static InputRouteIndex createInputRouteIndex(std::vector<InputRoute> const&, std::vector<size_t> const& distinct);
};

/// The position in @a index of the first route whose matcher accepts @a data,
/// as a scan of the matchers in order finds it, or -1.
size_t matchToContext(void const* data,
                      std::vector<data_matcher::DataDescriptorMatcher> const& matchers,
                      std::vector<size_t> const& index,
                      InputRouteIndex const& routes,
                      data_matcher::VariableContext& context);

} // namespace o2::framework

#endif // O2_FRAMEWORK_DATARELAYERHELPERS_H_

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
#ifndef O2_FRAMEWORK_FAIROPTIONSRETRIEVER_H_
#define O2_FRAMEWORK_FAIROPTIONSRETRIEVER_H_

#include "Framework/ParamRetriever.h"
#include "Framework/ConfigParamSpec.h"

#include <boost/property_tree/ptree_fwd.hpp>
#include <fairmq/ProgOptionsFwd.h>

#include <string>
#include <utility>
#include <vector>

namespace o2::framework
{

class FairOptionsRetriever : public ParamRetriever
{
 public:
  /// @a prefix: what comes before the name of each option in @a opts
  FairOptionsRetriever(const fair::mq::ProgOptions* opts, std::string prefix = "") : mOpts{opts}, mPrefix{std::move(prefix)} {}

  void update(std::vector<ConfigParamSpec> const& schema,
              boost::property_tree::ptree& store,
              boost::property_tree::ptree& provenance) override;

 private:
  const fair::mq::ProgOptions* mOpts;
  std::string mPrefix;
};

} // namespace o2::framework
#endif // O2_FRAMEWORK_FAIROPTIONSRETRIEVER_H_

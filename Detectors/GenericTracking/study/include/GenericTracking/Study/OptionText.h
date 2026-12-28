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

/// \file OptionText.h
/// \brief Reading the studies' option values: lists.

#ifndef GTRK_STUDY_OPTIONTEXT_H_
#define GTRK_STUDY_OPTIONTEXT_H_

#include <string_view>
#include <vector>

namespace o2::gtrk::study
{

/// \a text split at \a separator, empty pieces left out.
[[nodiscard]] inline std::vector<std::string_view> splitList(std::string_view text, char separator)
{
  std::vector<std::string_view> pieces;
  while (!text.empty()) {
    const auto at = text.find(separator);
    const auto piece = text.substr(0, at);
    if (!piece.empty()) {
      pieces.push_back(piece);
    }
    if (at == std::string_view::npos) {
      break;
    }
    text.remove_prefix(at + 1U);
  }
  return pieces;
}

} // namespace o2::gtrk::study

#endif // GTRK_STUDY_OPTIONTEXT_H_

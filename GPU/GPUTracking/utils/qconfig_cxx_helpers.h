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

/// \file qconfig_cxx_helpers.h
/// \author David Rohr

#ifndef QCONFIG_CXX_HELPERS_H
#define QCONFIG_CXX_HELPERS_H

#include <iostream>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace qConfig
{
static inline const char* getOptName(const char** argv, int32_t i)
{
  while (i > 1 && argv[i][0] != '-') {
    i--;
  }
  return (argv[i]);
}

template <typename T>
struct qConfigArgType { // First argument of an option of this type can be omitted
  static constexpr bool isTuple = false, optional = std::is_same_v<T, bool>;
};
template <typename A, typename... X>
struct qConfigArgType<std::tuple<A, X...>> {
  static constexpr bool isTuple = true, optional = std::is_same_v<A, bool>;
};

template <typename T>
struct qConfigType : public qConfigSettingsParser<T> {
  using qConfigSettingsParser<T>::qConfigGetSettings;

  template <typename... Args>
  static inline int8_t qNeedsArg(const char* /*help*/, Args&&... args) // 0 = no argument, 1 = argument required, 2 = argument optional
  {
    auto settings = qConfigGetSettings(args...);
    return settings.doSet ? 0 : ((qConfigArgType<T>::optional || (settings.doDefault && !qConfigArgType<T>::isTuple)) ? 2 : 1);
  }

  template <typename... Args>
  static inline int32_t qAddOption(T& ref, int32_t& i, const char** argv, const int argc, T def, const char* /*help*/, Args&&... args)
  {
    auto settings = qConfigGetSettings(args...);
    return qAddOptionMain<T>(settings, ref, i, argv, argc, def);
  }

  template <typename... Args>
  static inline int32_t qAddOptionVec(std::vector<T>& ref, int32_t& i, const char** argv, const int argc, const char* /*help*/, Args&&... args)
  {
    auto settings = qConfigGetSettings(args...);
    int32_t iFirst = i, iLast;
    do {
      iLast = i;
      T tmp = T(), def = T();
      settings.allowEmpty = (i != iFirst);
      int32_t retVal = qAddOptionMain<T>(settings, tmp, i, argv, argc, def);
      if (retVal) {
        return (retVal != qcrArgMissing || i == iFirst ? retVal : 0);
      }
      if (i == iFirst || i != iLast) {
        ref.push_back(std::move(tmp));
      }
    } while (i != iLast);
    return (0);
  }

  template <typename... Args>
  static inline int32_t qAddOptionArray(T* ref, int32_t count, int32_t& i, const char** argv, const int argc, const char* /*help*/, Args&&... args)
  {
    auto settings = qConfigGetSettings(args...);
    int32_t iFirst = i, iLast;
    do {
      iLast = i;
      T tmp = T(), def = T();
      settings.allowEmpty = (i != iFirst);
      int32_t retVal = qAddOptionMain<T>(settings, tmp, i, argv, argc, def);
      if (retVal) {
        return (retVal != qcrArgMissing || i == iFirst ? retVal : 0);
      }
      if (i - iFirst > count) {
        printf("Too many values provided for option %s\n", getOptName(argv, i));
        return (qcrArrayOverflow);
      }
      if (i == iFirst || i != iLast) {
        ref[i == iFirst ? 0 : i - iFirst - 1] = std::move(tmp); // i points to the argument just read
      }
    } while (i != iLast);
    return (0);
  }

  template <typename S>
  static inline decltype(auto) printable(const S& v) // 8 bit integers as numbers, not characters
  {
    if constexpr (std::is_same_v<S, int8_t> || std::is_same_v<S, uint8_t>) {
      return (int32_t)v;
    } else {
      return (v);
    }
  }

  template <typename... Args>
  static inline void qConfigHelpOption(const char* name, const char* type, const char* def, const char* optname, char optnameshort, const char* preopt, char preoptshort, int32_t optionType, const char* help, Args&&... args)
  {
    auto settings = qConfigGetSettings(args...);
    const bool boolType = optionType != 1 && std::is_same_v<T, bool>;
    const char* arguments = settings.doSet ? " (" : ((settings.doDefault || optionType == 1 || boolType) ? " [arg] (" : (optionType == 2 ? " [...] (" : " arg ("));
    char argBuffer[4] = {0};
    uint32_t argBufferPos = 0;
    if (optnameshort && preoptshort) {
      argBuffer[argBufferPos++] = '-';
    }
    if (optnameshort) {
      argBuffer[argBufferPos++] = preoptshort == 0 ? '-' : preoptshort;
      argBuffer[argBufferPos++] = optnameshort;
    }
    std::cout << "\t" << name << ": " << argBuffer << (optnameshort == 0 ? "" : arguments) << "--";
    if (optname[0] == 0) {
      std::cout << preopt << name;
    } else {
      std::cout << optname;
    }
    std::cout << (optnameshort == 0 ? arguments : ", ") << "type: " << type;
    if (optionType == 0) {
      std::cout << ", default: " << def;
    }
    if (optionType == 1) {
      std::cout << ", sets " << name << " to " << def;
    }
    if (settings.checkMin) {
      std::cout << ", minimum: " << printable(settings.min);
    }
    if (settings.checkMax) {
      std::cout << ", maximum: " << printable(settings.max);
    }
    std::cout << ")\n\t\t" << help << ".\n";
    if (settings.doSet) {
      std::cout << "\t\tSets " << name << " to " << printable(settings.set) << ".\n";
    } else if (settings.doDefault) {
      std::cout << "\t\tIf no argument is supplied, " << name << " is set to " << printable(settings.set) << ".\n";
    } else if (boolType) {
      std::cout << "\t\tIf no argument is supplied, " << name << " is set to true.\n";
    }
    if (optionType == 2) {
      std::cout << "\t\tCan be set multiple times, accepts multiple arguments.\n";
    }
    std::cout << "\n";
  }
};

} // namespace qConfig

#endif

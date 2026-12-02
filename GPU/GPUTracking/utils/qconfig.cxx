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

/// \file qconfig.cxx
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

// Create config instances
#define QCONFIG_PARSER_CXX
#define QCONFIG_INSTANCE
#include "qconfig_internal.h"
#undef QCONFIG_INSTANCE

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
static int32_t qAddOptionType(qConfigSettings<T>& settings, T& ref, int32_t& i, const char** argv, const int argc, T def);
template <typename T>
static void qAddOptionMessage(qConfigSettings<T>& settings, T& ref);
template <typename T>
static int32_t qAddOptionMinMax(qConfigSettings<T>& settings, T& ref, const char* arg);

template <typename T>
struct qConfigArgType { // First argument of an option of this type can be omitted
  static constexpr bool isTuple = false, optional = std::is_same_v<T, bool>;
};
template <typename A, typename... X>
struct qConfigArgType<std::tuple<A, X...>> {
  static constexpr bool isTuple = true, optional = std::is_same_v<A, bool>;
};

template <typename T>
static inline int32_t qAddOptionMainTupleElem(qConfigSettings<typename qSettingsType<T>::settingsType> settingsTup, T& ref, int32_t& i, const char** argv, const int argc)
{
  T def = T();
  qConfigSettings<T> settings = settingsTup;
  return (qAddOptionType<T>(settings, ref, i, argv, argc, std::move(def)));
}
template <typename T, int32_t index = 0>
static inline int32_t qAddOptionMainTuple(qConfigSettings<typename qSettingsType<T>::settingsType> settings, T& tup, int32_t& i, const char** argv, const int argc)
{
  if constexpr (index < std::tuple_size_v<T>) {
    auto& ref = std::get<index>(tup);
    int32_t retVal = qAddOptionMainTupleElem(settings, ref, i, argv, argc);
    if (retVal) {
      if (retVal == qcrArgMissing && index != 0) {
        printf("Invalid number of arguments for option %s\n", getOptName(argv, i));
        retVal = qcrArgIncomplete;
      }
      return (retVal);
    }
    return (qAddOptionMainTuple<T, index + 1>(settings, tup, i, argv, argc));
  } else {
    return 0;
  }
}

// Main processing function for arguments
template <class T>
static inline int32_t qAddOptionMain(qConfigSettings<typename qSettingsType<T>::settingsType>& settings, T& ref, int32_t& i, const char** argv, const int argc, T& def)
{
  if constexpr (qConfigArgType<T>::isTuple) {
    return (qAddOptionMainTuple<T>(settings, ref, i, argv, argc));
  } else {
    int32_t retVal = 0;
    int32_t iOrg = i;
    if (settings.doSet) {
      ref = settings.set;
    } else if ((retVal = qAddOptionType<T>(settings, ref, i, argv, argc, std::move(def)))) {
      return (retVal);
    }
    if ((retVal = qAddOptionMinMax<T>(settings, ref, iOrg < argc ? argv[iOrg] : ""))) {
      return (retVal);
    }
    qAddOptionMessage<T>(settings, ref);
    return (0);
  }
}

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

static inline const char* getArg(int32_t& i, const char** argv, const int argc, bool allowOption = false)
{
  if (i + 1 < argc && argv[i + 1][0] && ((allowOption && argv[i + 1][0] == '-' && argv[i + 1][1] != '-') || argv[i + 1][0] != '-')) {
    return (argv[++i]);
  }
  return (nullptr);
}

template <class T>
static inline int32_t qAddOptionGeneric(qConfigSettings<T>& settings, T& ref, int32_t& i, const char** argv, const int argc, T def, std::function<T(const char*)> func, bool allowDefault = false)
{
  const char* arg = getArg(i, argv, argc, !allowDefault);
  if (arg) {
    ref = func(arg);
    return (0);
  } else if (allowDefault) {
    ref = std::move(def);
    return (0);
  }
  if (!settings.allowEmpty) {
    printf("Argument missing for option %s!\n", getOptName(argv, i));
  }
  return (qcrArgMissing);
}

// Handling of all supported types
template <typename T>
static inline int32_t qAddOptionType(qConfigSettings<T>& settings, T& ref, int32_t& i, const char** argv, const int argc, T def)
{
  constexpr bool isBool = std::is_same_v<T, bool>;
  if constexpr (isBool) {
    def = settings.doDefault ? settings.set : true;
  } else {
    def = settings.set;
  }
  return qAddOptionGeneric<T>(
    settings, ref, i, argv, argc, std::move(def), [](const char* a) -> T {
      if constexpr (isBool || std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t> || std::is_same_v<T, int32_t> || std::is_same_v<T, int16_t>) {
        return atoi(a);
      } else if constexpr (std::is_same_v<T, uint32_t> || std::is_same_v<T, uint16_t>) {
        return strtoul(a, nullptr, 0);
      } else if constexpr (std::is_same_v<T, int64_t>) {
        return strtoll(a, nullptr, 0);
      } else if constexpr (std::is_same_v<T, uint64_t>) {
        return strtoull(a, nullptr, 0);
      } else if constexpr (std::is_same_v<T, float>) {
        return (float)atof(a);
      } else if constexpr (std::is_same_v<T, double>) {
        return atof(a);
      } else if constexpr (std::is_same_v<T, const char*> || std::is_same_v<T, std::string>) {
        return a;
      } else {
        static_assert(sizeof(T) == 0, "unsupported qconfig type");
      }
    },
    isBool || settings.doDefault);
}

// Checks and messages for additional settings
template <typename T>
static inline int32_t qAddOptionMinMax(qConfigSettings<T>& settings, T& ref, const char* arg)
{
  if constexpr (std::is_same_v<T, bool>) {
    return 0;
  } else {
    if (settings.checkMin && ref < settings.min) {
      std::cout << "Invalid setting for " << arg << ": minimum threshold exceeded (" << ref << " < " << settings.min << ")!\n";
      return (qcrMinFailure);
    }
    if (settings.checkMax && ref > settings.max) {
      std::cout << "Invalid setting for " << arg << ": maximum threshold exceeded (" << ref << " > " << settings.max << ")!\n";
      return (qcrMaxFailure);
    }
    return (0);
  }
}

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

static inline void qConfigHelp(const char* subConfig = nullptr, int32_t followSub = 0)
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

// Create parser for configuration
struct qConfigOption {
  int32_t handler = -1;          // Index in mHandlers, -1 = no option
  int8_t needsArg = 0;           // 0 = no argument, 1 = argument required, 2 = argument optional
  const char* forward = nullptr; // Shortcut: option to continue with after the handler
};

struct qConfigOptionRegistry {
  std::vector<std::function<int32_t(int32_t& i, const char** argv, const int argc)>> mHandlers;
  std::unordered_map<std::string, qConfigOption> mLong; // Full name after --
  std::vector<qConfigOption> mShort;                    // Index (preoptshort << 8) | optnameshort

  void add(const char* preopt, char preoptshort, const char* name, const char* optname, char optnameshort, int8_t needsArg, const char* forward, std::function<int32_t(int32_t&, const char**, const int)> handler)
  {
    const qConfigOption opt{(int32_t)mHandlers.size(), needsArg, forward};
    mHandlers.emplace_back(std::move(handler));
    if (optname[0] && !mLong.try_emplace(optname, opt).second) {
      throw std::runtime_error(std::string("qConfig: option name registered twice: --") + optname);
    }
    if (name[0] && std::string(preopt) + name != optname && !mLong.try_emplace(std::string(preopt) + name, opt).second) {
      throw std::runtime_error(std::string("qConfig: option name registered twice: --") + preopt + name);
    }
    if (optnameshort) {
      const size_t index = ((size_t)(uint8_t)preoptshort << 8) | (uint8_t)optnameshort;
      if (index >= mShort.size()) {
        mShort.resize(index + 1);
      }
      if (mShort[index].handler >= 0) {
        throw std::runtime_error(std::string("qConfig: short option registered twice: -") + (preoptshort ? std::string(1, preoptshort) : std::string()) + optnameshort);
      }
      mShort[index] = opt;
    }
  }

  const qConfigOption* find(const char* option) const // --name, -x or -px
  {
    if (option[0] != '-' || option[1] == 0) {
      return nullptr;
    }
    if (option[1] == '-') {
      const auto it = mLong.find(&option[2]);
      return it == mLong.end() ? nullptr : &it->second;
    }
    if (option[2] != 0 && option[3] != 0) {
      return nullptr;
    }
    const size_t index = option[2] ? (((size_t)(uint8_t)option[1] << 8) | (uint8_t)option[2]) : (uint8_t)option[1];
    return index < mShort.size() && mShort[index].handler >= 0 ? &mShort[index] : nullptr;
  }

  qConfigOptionRegistry()
  {
#define QCONFIG_PARSE
#include "qconfig_internal.h"
#undef QCONFIG_PARSE
  }
};

int32_t qConfigParse(int argc, const char** argv, const char* /*filename*/)
{
  static const qConfigOptionRegistry registry;
  for (int32_t i = 1; i < argc; i++) {
    const char* thisoption = argv[i];
    while (true) {
      const qConfigOption* opt = registry.find(thisoption);
      if (opt == nullptr) {
        printf("Invalid argument: %s\n", argv[i]);
        return (1);
      }
      if (opt->forward == nullptr) {
        const char* next = i + 1 < argc ? argv[i + 1] : nullptr;
        if (opt->needsArg == 0 && next && next[0] != '-') {
          printf("Option %s does not take an argument (%s)\n", argv[i], next);
          return (qcrError);
        }
        if (opt->needsArg == 1 && (next == nullptr || next[0] == 0 || (next[0] == '-' && next[1] == '-'))) {
          printf("Argument missing for option %s!\n", argv[i]);
          return (qcrArgMissing);
        }
      }
      if (int32_t retVal = registry.mHandlers[opt->handler](i, argv, argc)) {
        return (retVal);
      }
      if (opt->forward == nullptr) {
        break;
      }
      thisoption = opt->forward;
    }
  }
  return (0);
}

#include "qconfig_print.inc"

void qConfigPrint()
{
  for (auto& f : qprint_global) {
    f();
  }
}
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

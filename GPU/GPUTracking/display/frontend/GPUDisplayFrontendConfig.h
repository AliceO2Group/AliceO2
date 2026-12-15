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

/// \file GPUDisplayFrontendConfig.h
/// \author David Rohr

#ifndef GPUDISPLAYFRONTENDCONFIG_H
#define GPUDISPLAYFRONTENDCONFIG_H

#include "GPUDisplayFrontend.h"
#include "GPUDisplay.h"
#include "GPUDisplayGUIChannel.h"
#include "GPUDisplayConsole.h"

#include "utils/qconfig_rtti.h"
#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace o2::gpu
{

struct GPUDisplayFrontend::configRTTIExt : public qConfig::qConfigRTTIentry {
};

struct GPUDisplayFrontend::GPUDisplayFrontendConfig {
  using configKeyCallback = std::function<void()>;
  static constexpr std::tuple configStructs{&GPUDisplay::mCfgL, &GPUDisplay::mCfgH, &GPUDisplay::mCfgR, &GPUDisplay::mCfgO, &GPUDisplay::mCfgC}; // Config structs with RTTI, as members of GPUDisplay

  std::vector<configRTTIExt> rttiEntries;                                                // qconfig RTTI of all options of configStructs (struct, name, type, offset, default, min / max, description, message), the index identifies an option
  std::vector<configKeyCallback> configInfos;                                            // SetInfo callback for an option, indexed like rttiEntries, called after the callback of a key bound to it
  std::vector<std::vector<uint32_t>> rttiReverseId;                                      // [configStructIndex][offset] -> index in rttiEntries, INVALID_INDEX if no member at that offset
  static constexpr uint32_t INVALID_INDEX = std::numeric_limits<uint32_t>::max();        // No entry: option index (rttiEntries) or, for keyAction / guiElements, no option
  static constexpr int32_t KEY_UNBOUND = -1;                                             // configKeys entry of a key without binding
  static constexpr int32_t KEY_MAP_INDEX = 1 << 24;                                      // configKeys entry of keys mapped to mKeyDownMap[entry - KEY_MAP_INDEX], entries below are indices in keyActions
  static bool isKeyMap(int32_t binding) { return binding >= KEY_MAP_INDEX; }             // configKeys entry of a key down mapping
  using keyDownMapEntry = std::tuple<uint8_t, uint8_t>;                                  // KEY_DOWN_MAP: key, KEY_MAP_ id
  using keyLambdaEntry = std::tuple<uint16_t, std::string, uint32_t, configKeyCallback>; // KEY_LAMBDA / KEY_ACTION: key, actionName, index in rttiEntries (INVALID_INDEX for KEY_ACTION), callback
  struct keyAction {
    std::string actionName;     // Unique, UPPER_SNAKE, used by bindKey
    uint32_t rttiIndex;         // Option changed by the action, INVALID_INDEX if none
    configKeyCallback callback; // Lambda of KEY_LAMBDA / KEY_ACTION
  };
  std::vector<keyAction> keyActions;                                                       // Key functions of KEY_LAMBDA / KEY_ACTION, keys can be bound to them by name (bindKey)
  std::unordered_map<std::string, uint32_t> keyActionsNames;                               // actionName -> index in keyActions
  std::vector<std::string> configStructNames;                                              // Names of the configStructs, by configStructIndex
  std::vector<std::vector<int32_t>> currentActionKeys;                                     // Reverse lookup of configKeys: keys bound to each action, by index in keyActions, in the order of binding
  std::vector<int32_t> currentMappedKeys;                                                  // Reverse lookup of configKeys: key of each key down mapping, by id, -1 if none
  std::array<int32_t, N_TOTAL_KEYS> configKeys;                                            // By key code, special keys with SHIFT at code + SPECIAL_KEYS_SHIFTED: index in keyActions, KEY_MAP_INDEX + id, or KEY_UNBOUND (filled in buildConfig)
  std::vector<std::string> keyNames;                                                       // Names of special keys (KEY_*) by key code < N_SPECIAL_KEYS, empty for other codes; for getKeyName and key names in console commands
  std::vector<std::string> keyMapNames;                                                    // Names of the key down mapping ids (KEY_MAP_*)
  std::vector<std::tuple<std::string, std::string, std::vector<int32_t>>> helpTextEntries; // Keys, text, and bindings (configKeys entries) of each add_key_binding call
  std::vector<std::string> helpText;                                                       // Aligned lines from helpTextEntries, by buildHelpText; use getHelpText, which rebuilds them if needed
  bool helpTextUpToDate = false;                                                           // Set by buildHelpText, reset when a key binding changes: getHelpText calls rebuildHelpText
  struct guiElementCallbacks {
    uint32_t rttiIndex;                                 // Option of the element
    std::function<void(const GPUDisplayGUIValue&)> set; // GUI_LAMBDA setter, applies a value from the GUI
  };
  std::vector<guiElementCallbacks> guiElements;                                                                               // By element id
  std::vector<GPUDisplayGUIChannel::Frame> guiLayout;                                                                         // Frames of the add_gui_binding calls
  static constexpr std::string_view possibleKeys = " 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ#.:;>'^_"; // Bindable keys >= 32 (space), special keys < 32 are those with a name in keyNames

  template <class T, size_t I = 0>
  static constexpr uint32_t configStructIndex() // Index of struct T in configStructs, compile-time error if not present
  {
    if constexpr (std::is_same_v<std::tuple_element_t<I, std::remove_cv_t<decltype(configStructs)>>, T GPUDisplay::*>) {
      return I;
    } else {
      return configStructIndex<T, I + 1>();
    }
  }
  template <class T>
  static T& configStruct(GPUDisplay& display)
  {
    return display.*std::get<configStructIndex<T>()>(configStructs);
  }
  static char* configStructPtr(GPUDisplay& display, uint32_t index) // Runtime version of configStruct by index
  {
    char* retVal = nullptr;
    uint32_t i = 0;
    std::apply([&](auto... s) { ((retVal = i++ == index ? reinterpret_cast<char*>(&(display.*s)) : retVal), ...); }, configStructs);
    return retVal;
  }
  std::string setValue(GPUDisplay& display, uint32_t index, const GPUDisplayConsole::consoleArg& value);   // Converted to the type of the option, empty string on success, otherwise the error
  std::optional<std::string> valueString(GPUDisplay& display, uint32_t index, bool precise = false) const; // Current value of an option, printed with print_type as in qconfig.cxx, nullopt for unsupported types; precise: floats with all digits, to read them back exactly
  template <class T, class M>
  uint32_t getRTTIIndex(GPUDisplay& display, M T::* member) // RTTI index of a direct member of a config struct
  {
    const T& obj = configStruct<T>(display);
    return rttiReverseId[configStructIndex<T>()][(const char*)&(obj.*member) - (const char*)&obj];
  }
  void buildHelpText() // Keys left-aligned, the ':' aligned after the longest keys
  {
    size_t width = 0;
    for (const auto& [keys, text, bindings] : helpTextEntries) {
      width = std::max(width, keys.size());
    }
    helpText.clear();
    for (const auto& [keys, text, bindings] : helpTextEntries) {
      helpText.emplace_back(keys + std::string(width - keys.size(), ' ') + ": " + text);
    }
    helpTextUpToDate = true;
  }
  void rebuildHelpText() // Keys of each entry from the current bindings, in the order of add_key_binding: [N/A] if unbound, [a|b] for several keys; entries without bindings (mouse) keep their text
  {
    for (auto& [keys, text, bindings] : helpTextEntries) {
      if (bindings.empty()) {
        continue;
      }
      keys.clear();
      for (int32_t binding : bindings) {
        std::string bound;
        std::vector<int32_t> keyCodes = boundKeys(binding);
        std::sort(keyCodes.begin(), keyCodes.end()); // By key code, independent of the order of binding
        for (int32_t k : keyCodes) {
          bound += (bound.empty() ? "" : "|") + getKeyName(k);
        }
        keys += (keys.empty() ? "[" : " [") + (bound.empty() ? "N/A" : bound) + "]";
      }
    }
    buildHelpText();
  }
  std::vector<int32_t> boundKeys(int32_t binding) const // Keys bound to the action or key down mapping
  {
    if (isKeyMap(binding)) {
      const int32_t key = currentMappedKeys[binding - KEY_MAP_INDEX];
      return key < 0 ? std::vector<int32_t>() : std::vector<int32_t>{key};
    }
    return currentActionKeys[binding];
  }
  void setKeyBinding(uint32_t key, int32_t binding) // Binds the unbound key, also in the reverse lookups (mKeyDownMap is set by the caller)
  {
    configKeys[key] = binding;
    if (isKeyMap(binding)) {
      currentMappedKeys[binding - KEY_MAP_INDEX] = key;
    } else {
      currentActionKeys[binding].emplace_back(key);
    }
    helpTextUpToDate = false;
  }
  int32_t removeKeyBinding(uint32_t key) // Unbinds the key, also in the reverse lookups (mKeyDownMap is reset by the caller), returns the previous binding
  {
    const int32_t binding = configKeys[key];
    if (isKeyMap(binding)) {
      currentMappedKeys[binding - KEY_MAP_INDEX] = -1;
    } else if (binding != KEY_UNBOUND) {
      std::erase(currentActionKeys[binding], key);
    }
    configKeys[key] = KEY_UNBOUND;
    helpTextUpToDate = false;
    return binding;
  }
  void unbindAllKeys() // Unbinds all keys, also in the reverse lookups (mKeyDownMap is reset by the caller)
  {
    configKeys.fill(KEY_UNBOUND);
    currentMappedKeys.assign(KEY_MAP_MAX, -1);
    for (auto& keys : currentActionKeys) {
      keys.clear();
    }
    helpTextUpToDate = false;
  }
  std::string bindingName(int32_t binding) const // Name of the action or key down mapping, empty if unbound
  {
    return isKeyMap(binding) ? keyMapNames[binding - KEY_MAP_INDEX] : (binding >= 0 ? keyActions[binding].actionName : "");
  }
  uint32_t keyRTTIIndex(uint32_t key) const // Option changed by the action bound to the key, INVALID_INDEX if none
  {
    const int32_t binding = configKeys[key];
    return binding != KEY_UNBOUND && !isKeyMap(binding) ? keyActions[binding].rttiIndex : INVALID_INDEX;
  }
  std::string getKeyName(uint16_t key) const // Name of a special key (KEY_*), the character otherwise, the code if neither, SHIFT_ for shifted special keys
  {
    if (key >= 256) {
      return "SHIFT_" + getKeyName(key - SPECIAL_KEYS_SHIFTED);
    }
    return key < keyNames.size() && !keyNames[key].empty() ? keyNames[key] : (key < 32 ? std::to_string(key) : std::string(1, (char)key));
  }

  static inline std::pair<int32_t, uint16_t> keyOrder(uint16_t k) // 0-9, a-z, A-Z, other characters, special keys, special keys with SHIFT
  {
    return {k >= '0' && k <= '9'   ? 0
            : k >= 'a' && k <= 'z' ? 1
            : k >= 'A' && k <= 'Z' ? 2
            : k >= 256             ? 5
            : k > 32               ? 3
                                   : 4,
            k};
  }
};

} // namespace o2::gpu

#endif // GPUDISPLAYFRONTENDCONFIG_H

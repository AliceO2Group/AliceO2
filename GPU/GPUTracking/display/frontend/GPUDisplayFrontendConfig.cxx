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

/// \file GPUDisplayFrontendConfig.cxx
/// \author David Rohr

#include "GPUDisplayFrontendConfig.h"

#include "frontend/GPUDisplayInfo.inc"
#include "GPULogging.h"
#include "GPUCommonMath.h"
#define GPUSETTINGS_ALL
#include "GPUSettings.h"
#include "utils/qconfig_internal_helpers.h"
#include "GPUDisplayFrontendConfig.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <array>
#include <cctype>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <mutex>
#include <type_traits>

using namespace o2::gpu;

namespace
{
#include "utils/qconfig_genrtti.inc"
} // namespace

void GPUDisplay::checkAndApplyConfigChanges()
{
  const auto& [oldCfgH, oldCfgL, oldCfgR] = mOldCfg;
  const bool changedH = memcmp((void*)&oldCfgH, (void*)&mCfgH, sizeof(mCfgH)) != 0, changedL = memcmp((void*)&oldCfgL, (void*)&mCfgL, sizeof(mCfgL)) != 0, changedR = memcmp((void*)&oldCfgR, (void*)&mCfgR, sizeof(mCfgR)) != 0;
  if (mAnimate && (changedH || changedL || changedR || mCfgC.resetScene.load())) {
    StopAnimation();
  }
  if (changedH) {
    mUpdateEventData = true;
  }
  if (mCfgL.propagateTracks != 0 && !mTracksArePropagated) {
    mUpdateVertexLists = true;
  }
  if (changedL || changedR) {
    mUpdateDrawCommands = true;
  }
  if (oldCfgR.drawQualityMSAA != mCfgR.drawQualityMSAA || oldCfgR.drawQualityDownsampleFSAA != mCfgR.drawQualityDownsampleFSAA || oldCfgL.depthBuffer != mCfgL.depthBuffer || oldCfgR.screenshotScaleFactor != mCfgR.screenshotScaleFactor) {
    mUpdateRenderPipeline = true;
  }
  if (oldCfgL.depthBuffer != mCfgL.depthBuffer) { // Also for set / scripts, not only key and GUI
    mBackend->setDepthBuffer();
  }

  if (oldCfgR.drawQualityVSync != mCfgR.drawQualityVSync) {
    mFrontend->SetVSync(mCfgR.drawQualityVSync);
    mBackend->SetVSync(mCfgR.drawQualityVSync);
  }
  if (oldCfgR.fullScreen != mCfgR.fullScreen) {
    mFrontend->requestFullScreen(mCfgR.fullScreen);
  }
  if (oldCfgR.maximized != mCfgR.maximized) {
    mFrontend->requestMaximized(mCfgR.maximized);
  }
  if (oldCfgR.useGLIndirectDraw != mCfgR.useGLIndirectDraw) {
    mUpdateEventData = true;
  }
  if (oldCfgH.trackFilter != mCfgH.trackFilter) {
    mUpdateTrackFilter = true;
  }
  mCfgO.rotateModel |= mCfgO.rotateAroundZ;
  if (mCfgC.showConsole != mConsoleShown) {
    mConsoleShown = mCfgC.showConsole;
    const double start = mConsoleTimer.IsRunning() ? std::max(0., mConfig.internal.consoleDelay - mConsoleTimer.GetCurrentElapsedTime()) : 0.; // Reverse a running animation from its current position
    mConsoleTimer.Reset();
    mConsoleTimer.AddTime(start);
    mConsoleTimer.Start();
    if (mCfgC.showConsole) {
      const bool shift = mFrontend->mKeys[mFrontend->KEY_SHIFT]; // Kept while the console is shown (scrolling, shifted keys), frontends still update it
      std::fill(std::begin(mFrontend->mKeys), std::end(mFrontend->mKeys), false);
      mFrontend->mKeys[mFrontend->KEY_SHIFT] = shift;
    }
  }
  if (mCfgO.applyToAllPoints && oldCfgL.animationMode != mCfgL.animationMode) { // Also for keys; the animation's own changes are in mOldCfg, so this is only user input
    for (auto& p : mAnimationVectors) {
      p.cfgL.animationMode = mCfgL.animationMode;
    }
  }
  if (mCfgC.animationPoints.selected >= 0 && mCfgC.animationPoints.selected < (int32_t)mAnimationVectors.size()) { // Update animation settings of selected point
    mAnimationVectors[mCfgC.animationPoints.selected].cfgL = mCfgL;
  }
  updateAnimationPointsGUI();
}

void GPUDisplay::HandleExternalGUIKey(int32_t key, bool bypassConsole)
{
  bool shifted = key >= 'A' && key <= 'Z';
  if (key >= 256) { // Special key with SHIFT, from translateExternalKey
    shifted = true;
    key -= mFrontend->SPECIAL_KEYS_SHIFTED;
  }
  bool oldShift = mFrontend->mKeys[mFrontend->KEY_SHIFT];
  mFrontend->mKeys[mFrontend->KEY_SHIFT] = shifted;
  HandleKey(key, true, bypassConsole);
  mFrontend->mKeys[mFrontend->KEY_SHIFT] = oldShift;
}

void GPUDisplayFrontend::HandleExternalGUIKeys()
{
  std::lock_guard lock(mExternalGUIKeyMutex);
  for (auto key : mExternalGUIKeys) {
    mDisplay->HandleExternalGUIKey(key);
  }
  mExternalGUIKeys.clear();
}

const std::vector<std::string>& GPUDisplayFrontend::getHelpText()
{
  if (!mConfiguration->helpTextUpToDate) {
    mConfiguration->rebuildHelpText();
  }
  return mConfiguration->helpText;
}

void GPUDisplayFrontend::listConfig()
{
  const auto& rtti = *mConfiguration;
  std::vector<uint16_t> boundKeys, availableKeys;
  for (uint32_t k = 1; k < rtti.configKeys.size(); k++) {
    const uint32_t base = k >= 256 ? k - SPECIAL_KEYS_SHIFTED : k; // A shifted special key is possible if the special key is, SHIFT itself is the modifier
    const bool possible = base != KEY_SHIFT && ((base < N_SPECIAL_KEYS && !rtti.keyNames[base].empty()) || (k < 256 && rtti.possibleKeys.find((char)k) != std::string_view::npos));
    if (rtti.configKeys[k] != GPUDisplayFrontendConfig::KEY_UNBOUND) {
      boundKeys.emplace_back(k);
    } else if (possible) {
      availableKeys.emplace_back(k);
    }
  }
  std::sort(boundKeys.begin(), boundKeys.end(), [&](uint16_t a, uint16_t b) { return GPUDisplayFrontend::GPUDisplayFrontendConfig::keyOrder(a) < GPUDisplayFrontend::GPUDisplayFrontendConfig::keyOrder(b); });
  std::sort(availableKeys.begin(), availableKeys.end(), [&](uint16_t a, uint16_t b) { return GPUDisplayFrontend::GPUDisplayFrontendConfig::keyOrder(a) < GPUDisplayFrontend::GPUDisplayFrontendConfig::keyOrder(b); });

  GPUInfo("");
  GPUInfo("Display config options with RTTI (struct, option, type, default, in Qt GUI, keys):");
  uint32_t nOptionsWithKey = 0, nOptionsInGUI = 0;
  int32_t structWidth = 0, nameWidth = 0, typeWidth = 0, defaultWidth = 0; // Columns aligned to the longest entry
  for (const auto& e : rtti.rttiEntries) {
    structWidth = std::max<int32_t>(structWidth, e.configStruct.size());
    nameWidth = std::max<int32_t>(nameWidth, e.name.size());
    typeWidth = std::max<int32_t>(typeWidth, e.type.size());
    defaultWidth = std::max<int32_t>(defaultWidth, e.defaultValue.size());
  }
  for (uint32_t i = 0; i < rtti.rttiEntries.size(); i++) {
    const auto& e = rtti.rttiEntries[i];
    std::string keys;
    for (uint16_t k : boundKeys) {
      if (rtti.keyRTTIIndex(k) == i) {
        keys += (keys.empty() ? "[" : " [") + rtti.getKeyName(k) + "]";
      }
    }
    const bool inGUI = std::any_of(rtti.guiElements.begin(), rtti.guiElements.end(), [i](const auto& g) { return g.rttiIndex == i; });
    nOptionsWithKey += !keys.empty();
    nOptionsInGUI += inGUI;
    GPUInfo("  %-*s %-*s %-*s %-*s %-3s %s", structWidth, e.configStruct.c_str(), nameWidth, e.name.c_str(), typeWidth, e.type.c_str(), defaultWidth, e.defaultValue.c_str(), inGUI ? "GUI" : "---", keys.c_str());
  }
  GPUInfo("");
  listKeys([](const std::string& line) { GPUInfo("%s", line.c_str()); });
  GPUInfo("");
  static constexpr std::string_view availablePrefix = "Available keys: ";
  static constexpr size_t MAX_LINE_LENGTH = 240;
  std::string available(availablePrefix);
  for (uint16_t k : availableKeys) {
    const std::string key = "[" + rtti.getKeyName(k) + "]";
    if (available.size() > availablePrefix.size() && available.size() + 1 + key.size() > MAX_LINE_LENGTH) { // Wrap, without splitting a key
      GPUInfo("%s", available.c_str());
      available.assign(availablePrefix.size(), ' ');
    } else if (available.size() > availablePrefix.size()) {
      available += ' ';
    }
    available += key;
  }
  GPUInfo("%s", available.c_str());
  GPUInfo("");
  GPUInfo("Help text:");
  for (const auto& line : getHelpText()) {
    GPUInfo("  %s", line.c_str());
  }
  GPUInfo("");
  mConsole->printCommands([](const std::string& line) { GPUInfo("%s", line.c_str()); });
  GPUInfo("");
  GPUInfo("%zu options with RTTI, %u of them with a key, %u in the Qt GUI, %zu bound keys, %zu available keys, %zu console commands", rtti.rttiEntries.size(), nOptionsWithKey, nOptionsInGUI, boundKeys.size(), availableKeys.size(), mConsole->mConsoleCommands.size());
  GPUInfo("");
}

void GPUDisplay::buildConfig()
{
  auto& rtti = mFrontend->mConfiguration;
  rtti = {new GPUDisplayFrontend::GPUDisplayFrontendConfig, [](GPUDisplayFrontend::GPUDisplayFrontendConfig* p) { delete p; }};

  rtti->unbindAllKeys();
  mFrontend->mKeyDownMap.fill(0); // Set again by buildConfigKeys, also when the display is started again
  rtti->keyNames.resize(rtti->configKeys.size());
  rtti->keyMapNames.resize(GPUDisplayFrontend::KEY_MAP_MAX + 1); // Including MAX
#define GPUDisplayFrontendAddKey(code, key) rtti->keyNames[code] = #key
#define GPUDisplayFrontendKeyDownMap(code, key) rtti->keyMapNames[code] = #key
#include "frontend/GPUDisplayFrontendKeys.h"

  std::tie(rtti->rttiEntries, rtti->configStructNames) = std::apply([this](auto... s) { return qConfigGenRTTI<GPUDisplayFrontend::configRTTIExt, std::remove_reference_t<decltype(this->*s)>...>(); }, rtti->configStructs);
  std::apply([&](auto... s) { (rtti->rttiReverseId.emplace_back(sizeof(this->*s), GPUDisplayFrontend::GPUDisplayFrontendConfig::INVALID_INDEX), ...); }, rtti->configStructs);
  for (uint32_t i = 0; i < rtti->rttiEntries.size(); i++) {
    const auto& entry = rtti->rttiEntries[i];
    rtti->rttiReverseId[entry.configStructIndex][entry.offset] = i;
  }

  buildConfigKeys();

  rtti->configInfos.resize(rtti->rttiEntries.size());
  for (uint32_t i = 0; i < rtti->rttiEntries.size(); i++) { // Info from the qConfig message, with the value as %s as in qconfig.cxx
    const auto& e = rtti->rttiEntries[i];
    if (e.message.empty()) {
      continue;
    }
    if (!rtti->valueString(*this, i)) {
      GPUError("No info message support for type %s of %s", e.type.c_str(), e.name.c_str());
      continue;
    }
    rtti->configInfos[i] = [this, i, message = e.message]() {
      char buffer[256];
      const int32_t n = snprintf(buffer, sizeof(buffer), message.c_str(), mFrontend->mConfiguration->valueString(*this, i)->c_str());
      if (n < 0 || n >= (int32_t)sizeof(buffer)) {
        GPUError("Info message too long: %s", message.c_str());
        return;
      }
      SetInfo("%s", buffer);
    };
  }
  buildConfigInfo();
  buildConfigQtGUI();
  mFrontend->buildConsoleCommands();
  mFrontend->mConsole->mPrintToTerminal = mConfig.internal.consolePrintToTerminal;
  rtti->buildHelpText();
}

uint32_t GPUDisplayFrontend::shiftedKey(uint32_t key) const { return key < N_SPECIAL_KEYS && mKeys[KEY_SHIFT] ? key + SPECIAL_KEYS_SHIFTED : key; }

bool GPUDisplayFrontend::processKeyLambda(uint32_t key)
{
  key = shiftedKey(key);
  const int32_t binding = key < mConfiguration->configKeys.size() ? mConfiguration->configKeys[key] : GPUDisplayFrontendConfig::KEY_UNBOUND;
  if (binding != GPUDisplayFrontendConfig::KEY_UNBOUND && !GPUDisplayFrontendConfig::isKeyMap(binding)) {
    const auto& action = mConfiguration->keyActions[binding];
    action.callback();
    if (action.rttiIndex < mConfiguration->configInfos.size()) {
      showConfigInfo(action.rttiIndex);
    }
    return true;
  }
  return false;
}

void GPUDisplayFrontend::showConfigInfo(uint32_t index)
{
  if (mConfiguration->configInfos[index]) {
    mConfiguration->configInfos[index]();
  } else if (const auto value = mConfiguration->valueString(*mDisplay, index)) { // Generic info for options without info callback
    const auto& e = mConfiguration->rttiEntries[index];
    mDisplay->SetInfo("%s.%s changed to %s", mConfiguration->configStructNames[e.configStructIndex].c_str(), e.name.c_str(), value->c_str());
  }
}

void GPUDisplay::HandleKey(uint8_t key, bool external, bool bypassConsole)
{
  if (mCfgC.showConsole && !bypassConsole && mFrontend->mConfiguration->keyRTTIIndex(mFrontend->shiftedKey(key)) != mFrontend->mConfiguration->getRTTIIndex(*this, &GPUDisplayControl::showConsole)) { // All keys except the one toggling the console go to the console
    if (!external) {
      mFrontend->mConsole->handleConsoleKey(key, mFrontend->mKeys[mFrontend->KEY_SHIFT]);
    }
    return;
  }
  const uint8_t originKey = mFrontend->mKeyDownMap[mFrontend->KEY_MAP_FOCUS_ORIGIN], upKey = mFrontend->mKeyDownMap[mFrontend->KEY_MAP_FOCUS_ORIENT_UP];
  if (originKey && upKey && (key >= 'a' && key <= 'z' ? key + 'A' - 'a' : key) == originKey) { // mKeyDownMap has letters in upper case
    mFrontend->mKeys[upKey] = false;                                                           // Release the orient up key (CTRL) with the focus origin key (ALT), to avoid orienting along y automatically!
  }
  mFrontend->processKeyLambda(key);
}

std::string GPUDisplayFrontend::GPUDisplayFrontendConfig::setValue(GPUDisplay& display, uint32_t index, const GPUDisplayConsole::consoleArg& value)
{
  const auto& e = rttiEntries[index];
  char* ptr = configStructPtr(display, e.configStructIndex) + e.offset;
  if (e.type == "std::string") {
    const std::string* str = std::get_if<std::string>(&value);
    if (!str) {
      return "string expected";
    }
    *(std::string*)ptr = *str;
    return "";
  }
  if (e.isVector || e.arraySize) {
    return "unsupported type " + e.type;
  }
  if (e.type == "float") { // Floating point: also from an integer
    const double v = std::holds_alternative<int64_t>(value) ? (double)std::get<int64_t>(value) : (std::holds_alternative<double>(value) ? std::get<double>(value) : std::nan(""));
    if (std::isnan(v)) {
      return "number expected";
    } else if ((e.min.size() && v < std::stod(e.min)) || (e.max.size() && v > std::stod(e.max))) {
      return "value out of range [" + e.min + ", " + e.max + "]";
    }
    *(float*)ptr = v;
    return "";
  }
  int64_t v; // Integer types and bool, exactly, not through double
  if (const std::string* str = std::get_if<std::string>(&value)) {
    if (e.type != "bool" || (*str != "true" && *str != "false")) {
      return "number expected";
    }
    v = *str == "true";
  } else if (const int64_t* i = std::get_if<int64_t>(&value)) {
    v = *i;
  } else {
    return "integer expected";
  }
  if ((e.min.size() && v < std::stoll(e.min)) || (e.max.size() && v > std::stoll(e.max))) {
    return "value out of range [" + e.min + ", " + e.max + "]";
  }
  auto store = [&]<class T>(auto&& assign) -> std::string { // Within the range of the type T
    if (v < (int64_t)std::numeric_limits<T>::min() || (v > 0 && (uint64_t)v > (uint64_t)std::numeric_limits<T>::max())) {
      return "value out of range of " + e.type;
    }
    assign((T)v);
    return "";
  };
  if (e.type == "bool") {
    return store.template operator()<bool>([&](bool x) { *(bool*)ptr = x; });
  } else if (e.type == "int8_t") {
    return store.template operator()<int8_t>([&](int8_t x) { *(int8_t*)ptr = x; });
  } else if (e.type == "uint8_t") {
    return store.template operator()<uint8_t>([&](uint8_t x) { *(uint8_t*)ptr = x; });
  } else if (e.type == "int32_t") {
    return store.template operator()<int32_t>([&](int32_t x) { *(int32_t*)ptr = x; });
  } else if (e.type == "uint32_t") {
    return store.template operator()<uint32_t>([&](uint32_t x) { *(uint32_t*)ptr = x; });
  } else if (e.type == "int64_t") {
    return store.template operator()<int64_t>([&](int64_t x) { *(int64_t*)ptr = x; });
  } else if (e.type == "uint64_t") {
    return store.template operator()<uint64_t>([&](uint64_t x) { *(uint64_t*)ptr = x; });
  } else if (e.type == "GPUDisplayCopyableAtomic<int32_t>") {
    return store.template operator()<int32_t>([&](int32_t x) { ((GPUDisplayCopyableAtomic<int32_t>*)ptr)->store(x); });
  } else if (e.type == "GPUDisplayCopyableAtomic<bool>") {
    return store.template operator()<bool>([&](bool x) { ((GPUDisplayCopyableAtomic<bool>*)ptr)->store(x); });
  }
  return "unsupported type " + e.type;
}

std::optional<std::string> GPUDisplayFrontend::GPUDisplayFrontendConfig::valueString(GPUDisplay& display, uint32_t index, bool precise) const
{
  const auto& e = rttiEntries[index];
  const char* ptr = configStructPtr(display, e.configStructIndex) + e.offset;
  if (e.isVector || e.arraySize) {
    return std::nullopt;
  } else if (e.type == "bool") {
    return qConfig::print_type(*(const bool*)ptr);
  } else if (e.type == "float") {
    if (precise) {
      return std::format("{:.{}g}", *(const float*)ptr, std::numeric_limits<float>::max_digits10);
    }
    return qConfig::print_type(*(const float*)ptr);
  } else if (e.type == "int8_t") {
    return qConfig::print_type(*(const int8_t*)ptr);
  } else if (e.type == "uint8_t") {
    return qConfig::print_type(*(const uint8_t*)ptr);
  } else if (e.type == "int32_t") {
    return qConfig::print_type(*(const int32_t*)ptr);
  } else if (e.type == "uint32_t") {
    return qConfig::print_type(*(const uint32_t*)ptr);
  } else if (e.type == "int64_t") {
    return qConfig::print_type(*(const int64_t*)ptr);
  } else if (e.type == "uint64_t") {
    return qConfig::print_type(*(const uint64_t*)ptr);
  } else if (e.type == "GPUDisplayCopyableAtomic<int32_t>") {
    return qConfig::print_type(((const GPUDisplayCopyableAtomic<int32_t>*)ptr)->load());
  } else if (e.type == "GPUDisplayCopyableAtomic<bool>") {
    return qConfig::print_type(((const GPUDisplayCopyableAtomic<bool>*)ptr)->load());
  } else if (e.type == "std::string") {
    return *(const std::string*)ptr;
  }
  return std::nullopt;
}

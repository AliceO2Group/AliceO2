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

// first version 8/2018, Sandro Wenzel

#include "CommonUtils/ConfigurableParam.h"
#include <cstddef>
#include "CommonUtils/ConfigurableParamHelper.h"
#include "CommonUtils/StringUtils.h"
#include "CommonUtils/KeyValParam.h"
#include "CommonUtils/ConfigurableParamReaders.h"
#define BOOST_BIND_GLOBAL_PLACEHOLDERS
#include <boost/algorithm/string/predicate.hpp>
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/ini_parser.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <boost/tokenizer.hpp>
#include <boost/lexical_cast.hpp>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <limits>
#include <utility>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
#include <sstream>
#include <string>
#include <fairlogger/Logger.h>
#include <typeindex>
#include <typeinfo>
#include "TDataMember.h"
#include "TDataType.h"
#include "TFile.h"
#include "TEnum.h"
#include "TEnumConstant.h"
#include "TVirtualCollectionProxy.h"
#include "TClassEdit.h"
#include "TROOT.h"
#include <memory>
#include <mutex>
#include <filesystem>
#include <map>
#include <unordered_map>
#include <set>
#include <unordered_set>
#include <deque>
#include <vector>
#include <list>

namespace o2
{
namespace conf
{
std::vector<ConfigurableParam*>* ConfigurableParam::sRegisteredParamClasses = nullptr;
boost::property_tree::ptree* ConfigurableParam::sPtree = nullptr;
std::map<std::string, std::pair<std::type_info const&, void*>>* ConfigurableParam::sKeyToStorageMap = nullptr;
std::map<std::string, ConfigurableParam::EParamProvenance>* ConfigurableParam::sValueProvenanceMap = nullptr;
std::string ConfigurableParam::sOutputDir = "";
EnumRegistry* ConfigurableParam::sEnumRegistry = nullptr;

bool ConfigurableParam::sIsFullyInitialized = false;
bool ConfigurableParam::sRegisterMode = true;

namespace
{
std::map<std::string, std::string> sKeyToContainerTypeMap;
} // namespace

// ------------------------------------------------------------------

std::ostream& operator<<(std::ostream& out, ConfigurableParam const& param)
{
  param.output(out);
  return out;
}

// Does the given key exist in the boost property tree?
bool keyInTree(boost::property_tree::ptree* pt, const std::string& key)
{
  if (key.size() == 0 || pt == nullptr) {
    return false;
  }
  bool reply = false;
  try {
    reply = pt->get_optional<std::string>(key).is_initialized();
  } catch (std::exception const& e) {
    LOG(error) << "ConfigurableParam: Exception when checking for key " << key << " : " << e.what();
  }
  return reply;
}

// Convert a type info to the appropriate literal suffix
std::string getLiteralSuffixFromType(const std::type_info& type)
{
  if (type == typeid(float)) {
    return "f";
  }
  if (type == typeid(long double)) {
    return "l";
  }
  if (type == typeid(unsigned int)) {
    return "u";
  }
  if (type == typeid(unsigned long)) {
    return "ul";
  }
  if (type == typeid(long long)) {
    return "ll";
  }
  if (type == typeid(unsigned long long)) {
    return "ull";
  }
  return "";
}

namespace
{

// Container members are handled through the ROOT collection proxy of their
// type, which rootcling generates for every STL member of a ConfigurableParam.
// Supported are vector, list, deque, set and unordered_set of a scalar, and
// map and unordered_map from a scalar to a scalar, a scalar being bool, an
// integer or floating point type or std::string.
template <typename F>
auto visitScalar(EDataType type, F&& f)
{
  switch (type) {
    case kBool_t:
      return f(std::type_identity<bool>{});
    case kChar_t: // char and signed char
      return f(std::type_identity<char>{});
    case kUChar_t:
      return f(std::type_identity<unsigned char>{});
    case kShort_t:
      return f(std::type_identity<short>{});
    case kUShort_t:
      return f(std::type_identity<unsigned short>{});
    case kInt_t:
      return f(std::type_identity<int>{});
    case kUInt_t:
      return f(std::type_identity<unsigned int>{});
    case kLong_t:
      return f(std::type_identity<long>{});
    case kULong_t:
      return f(std::type_identity<unsigned long>{});
    case kLong64_t:
      return f(std::type_identity<long long>{});
    case kULong64_t:
      return f(std::type_identity<unsigned long long>{});
    case kFloat_t:
      return f(std::type_identity<float>{});
    case kDouble_t:
      return f(std::type_identity<double>{});
    default: // kNoType_t: std::string
      return f(std::type_identity<std::string>{});
  }
}

bool isSupportedScalar(EDataType type)
{
  return type == kBool_t || type == kChar_t || type == kUChar_t || type == kShort_t || type == kUShort_t || type == kInt_t || type == kUInt_t ||
         type == kLong_t || type == kULong_t || type == kLong64_t || type == kULong64_t || type == kFloat_t || type == kDouble_t;
}

template <typename T>
std::string scalarAsString(const T& value)
{
  if constexpr (std::is_same_v<T, bool>) {
    return value ? "1" : "0";
  } else if constexpr (std::is_same_v<T, char> || std::is_same_v<T, signed char>) {
    return std::to_string(static_cast<int>(value));
  } else if constexpr (std::is_same_v<T, unsigned char>) {
    return std::to_string(static_cast<unsigned int>(value));
  } else if constexpr (std::is_same_v<T, std::string>) {
    return value;
  } else if constexpr (std::is_floating_point_v<T>) {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<T>::max_digits10) << value;
    return out.str();
  } else {
    return std::to_string(value);
  }
}

// a scalar element, or the key or mapped value of a map element at offset in the pair
struct Scalar {
  EDataType type = kNoType_t; // kNoType_t: std::string
  size_t offset = 0;

  template <typename T>
  T& at(const void* element) const
  {
    return *reinterpret_cast<T*>(static_cast<char*>(const_cast<void*>(element)) + offset);
  }
  std::string toString(const void* element) const
  {
    return visitScalar(type, [&](auto v) { return scalarAsString(at<typename decltype(v)::type>(element)); });
  }
  void fromString(void* element, const std::string& value) const
  {
    visitScalar(type, [&](auto v) { at<typename decltype(v)::type>(element) = ContainerParser::parse<typename decltype(v)::type>(value); });
  }
  bool equal(const void* lhs, const void* rhs) const
  {
    return visitScalar(type, [&](auto v) { return at<typename decltype(v)::type>(lhs) == at<typename decltype(v)::type>(rhs); });
  }
  size_t size() const
  {
    return visitScalar(type, [](auto v) { return sizeof(typename decltype(v)::type); });
  }
  size_t align() const
  {
    return visitScalar(type, [](auto v) { return alignof(typename decltype(v)::type); });
  }
  void construct(void* element) const
  {
    visitScalar(type, [&](auto v) { new (static_cast<char*>(element) + offset) typename decltype(v)::type(); });
  }
  void destroy(void* element) const
  {
    visitScalar(type, [&](auto v) { using T = typename decltype(v)::type; at<T>(element).~T(); });
  }
};

bool getScalar(const std::string& typeName, Scalar& scalar)
{
  auto* dataType = gROOT->GetType(typeName.c_str());
  scalar.type = dataType ? (EDataType)dataType->GetType() : kNoType_t;
  return dataType ? isSupportedScalar(scalar.type) : (typeName == "string" || typeName == "std::string");
}

class ContainerHandler
{
 public:
  explicit ContainerHandler(TClass* cl) : mClass(cl), mProxy(cl ? cl->GetCollectionProxy() : nullptr) {}

  // false if the type is not a supported container with a compiled collection proxy
  bool init()
  {
    if (!mProxy || !mClass->IsLoaded() || (mProxy->GetProperties() & TVirtualCollectionProxy::kIsEmulated) || mProxy->HasPointers()) {
      return false;
    }
    const auto kind = mProxy->GetCollectionType();
    mIsUnordered = kind == ROOT::kSTLunorderedset || kind == ROOT::kSTLunorderedmap;
    mIsMap = kind == ROOT::kSTLmap || kind == ROOT::kSTLunorderedmap;
    if (kind != ROOT::kSTLvector && kind != ROOT::kSTLlist && kind != ROOT::kSTLdeque && kind != ROOT::kSTLset && !mIsUnordered && !mIsMap) {
      return false;
    }
    TClassEdit::TSplitType split(mClass->GetName()); // e.g. {"map", "int", "string"}
    if (split.fElements.size() < (mIsMap ? 3u : 2u) || !getScalar(split.fElements[1], mKey) || (mIsMap && !getScalar(split.fElements[2], mValue))) {
      return false;
    }
    // the second member of a map's std::pair<const Key, Value> element
    mValue.offset = mIsMap ? (mKey.size() + mValue.align() - 1) / mValue.align() * mValue.align() : 0;
    return true;
  }

  void parseAssign(void* target, const std::string& value) const
  {
    auto deleter = [this](void* p) { mClass->Destructor(p); };
    std::unique_ptr<void, decltype(deleter)> parsed(mClass->New(), deleter);
    std::unique_ptr<TVirtualCollectionProxy> proxy(mProxy->Generate());
    TVirtualCollectionProxy::TPushPop helper(proxy.get(), parsed.get());
    std::string cleaned = value;
    if (mIsMap && !cleaned.empty() && cleaned.front() == '{' && cleaned.back() == '}') { // {a:1,b:2} -> [a:1,b:2]
      cleaned = "[" + cleaned.substr(1, cleaned.length() - 2) + "]";
    }
    auto tokens = ContainerParser::parse<std::vector<std::string>>(cleaned);
    if (mIsMap) {
      std::reverse(tokens.begin(), tokens.end()); // insert ignores a repeated key, the last one is to win
    }
    for (const auto& token : tokens) {
      const auto colon = token.find(':');
      if (mIsMap && (colon == std::string::npos || token.find(':', colon + 1) != std::string::npos)) {
        throw std::runtime_error("Invalid map syntax: " + token + ". Expected 'key:value' format, got ");
      }
      alignas(std::max_align_t) char buffer[2 * sizeof(std::string)];
      auto destroy = [this](char* element) { mKey.destroy(element); if (mIsMap) { mValue.destroy(element); } };
      mKey.construct(buffer);
      if (mIsMap) {
        mValue.construct(buffer);
      }
      std::unique_ptr<char, decltype(destroy)> element(buffer, destroy);
      mKey.fromString(buffer, mIsMap ? ContainerParser::trim(token.substr(0, colon)) : token);
      if (mIsMap) {
        mValue.fromString(buffer, ContainerParser::trim(token.substr(colon + 1)));
      }
      proxy->Insert(buffer, parsed.get(), 1);
    }
    assign(target, parsed.get());
  }

  std::string serialize(const void* source) const
  {
    std::vector<std::pair<std::string, std::string>> values;
    forEach(source, [&](void* element) { values.emplace_back(mKey.toString(element), mIsMap ? mValue.toString(element) : ""); });
    if (mIsUnordered) {
      std::sort(values.begin(), values.end());
    }
    std::string out(1, mIsMap ? '{' : '[');
    for (const auto& [key, value] : values) {
      out += (out.size() > 1 ? "," : "") + key + (mIsMap ? ":" + value : "");
    }
    return out + (mIsMap ? '}' : ']');
  }

  void assign(void* target, const void* source) const
  {
    std::unique_ptr<TVirtualCollectionProxy> proxy(mProxy->Generate());
    TVirtualCollectionProxy::TPushPop helper(proxy.get(), target);
    proxy->Clear();
    forEach(source, [&](void* element) { proxy->Insert(element, target, 1); });
  }

  bool equal(const void* lhs, const void* rhs) const
  {
    std::unique_ptr<TVirtualCollectionProxy> left(mProxy->Generate()), right(mProxy->Generate());
    TVirtualCollectionProxy::TPushPop leftHelper(left.get(), const_cast<void*>(lhs)), rightHelper(right.get(), const_cast<void*>(rhs));
    const UInt_t n = left->Size();
    auto same = [this](void* a, void* b) { return mKey.equal(a, b) && (!mIsMap || mValue.equal(a, b)); };
    auto contains = [&](void* a) { // elements are unique in unordered containers
      for (UInt_t j = 0; j < n; ++j) {
        if (same(a, right->At(j))) {
          return true;
        }
      }
      return false;
    };
    if (right->Size() != n) {
      return false;
    }
    for (UInt_t i = 0; i < n; ++i) {
      if (mIsUnordered ? !contains(left->At(i)) : !same(left->At(i), right->At(i))) {
        return false;
      }
    }
    return true;
  }

 private:
  template <typename F>
  void forEach(const void* container, F&& f) const
  {
    std::unique_ptr<TVirtualCollectionProxy> proxy(mProxy->Generate());
    TVirtualCollectionProxy::TPushPop helper(proxy.get(), const_cast<void*>(container));
    for (UInt_t i = 0, n = proxy->Size(); i < n; ++i) {
      f(proxy->At(i));
    }
  }

  TClass* mClass = nullptr;
  TVirtualCollectionProxy* mProxy = nullptr;
  Scalar mKey; // the element of a sequence or set
  Scalar mValue;
  bool mIsMap = false;
  bool mIsUnordered = false;
};

const ContainerHandler* getContainerHandler(TClass* cl)
{
  static std::mutex mutex;
  static std::map<TClass*, std::unique_ptr<ContainerHandler>> handlers;
  std::lock_guard<std::mutex> lock(mutex);
  auto [iter, inserted] = handlers.try_emplace(cl);
  if (inserted) {
    auto handler = std::make_unique<ContainerHandler>(cl);
    iter->second = handler->init() ? std::move(handler) : nullptr;
  }
  return iter->second.get();
}

const ContainerHandler* getContainerHandler(const std::string& typeName)
{
  std::string_view name(typeName); // only ask ROOT about STL container names
  name.remove_prefix(name.starts_with("std::") ? 5 : 0);
  for (std::string_view prefix : {"vector<", "list<", "deque<", "set<", "unordered_set<", "map<", "unordered_map<"}) {
    if (name.starts_with(prefix)) {
      return getContainerHandler(TClass::GetClass(typeName.c_str()));
    }
  }
  return nullptr;
}

const ContainerHandler* getContainerHandler(const std::type_info& type)
{
  return getContainerHandler(TClass::GetClass(type));
}

std::pair<std::string_view, std::string_view> splitConfigurableParamKey(std::string_view key)
{
  const auto separator = key.find('.');
  if (separator == std::string_view::npos) {
    return {key, {}};
  }
  return {key.substr(0, separator), key.substr(separator + 1)};
}

std::string findClosestConfigurableParamKey(const std::string& requestedKey,
                                            const std::map<std::string, std::pair<std::type_info const&, void*>>& storageMap)
{
  if (storageMap.empty()) {
    return {};
  }

  const auto [requestedMainKey, requestedSubKey] = splitConfigurableParamKey(requestedKey);
  bool mainKeyExists = false;
  for (const auto& entry : storageMap) {
    const auto mainKey = splitConfigurableParamKey(entry.first).first;
    if (mainKey == requestedMainKey) {
      mainKeyExists = true;
      break;
    }
  }

  std::string closest;
  std::size_t closestDistance = std::numeric_limits<std::size_t>::max();
  for (const auto& entry : storageMap) {
    const auto& key = entry.first;
    const auto [mainKey, subKey] = splitConfigurableParamKey(key);
    if (mainKeyExists && mainKey != requestedMainKey) {
      continue;
    }
    const auto distance = mainKeyExists ? damerauLevenshteinDistance(requestedSubKey, subKey) : damerauLevenshteinDistance(requestedKey, key);
    if (distance < closestDistance || (distance == closestDistance && (closest.empty() || key < closest))) {
      closest = key;
      closestDistance = distance;
    }
  }
  return closest;
}

std::string formatUnknownConfigurableParamKeyMessage(const std::string& prefix, const std::string& key,
                                                     const std::map<std::string, std::pair<std::type_info const&, void*>>& storageMap)
{
  std::string message = prefix + key;
  auto closest = findClosestConfigurableParamKey(key, storageMap);
  if (!closest.empty()) {
    message += ". Did you mean '" + closest + "'?";
  }
  return message;
}

} // namespace

// ------------------------------------------------------------------

void EnumRegistry::add(const std::string& key, const TDataMember* dm)
{
  if (!dm->IsEnum() || this->contains(key)) {
    return;
  }

  EnumLegalValues legalVals;
  auto enumtype = TEnum::GetEnum(dm->GetTypeName());
  assert(enumtype != nullptr);
  auto constantlist = enumtype->GetConstants();
  assert(constantlist != nullptr);
  if (enumtype) {
    for (int i = 0; i < constantlist->GetEntries(); ++i) {
      auto e = (TEnumConstant*)(constantlist->At(i));
      std::pair<std::string, int> val(e->GetName(), (int)e->GetValue());
      legalVals.vvalues.push_back(val);
    }
  }

  // The other method of fetching enum constants from TDataMember->GetOptions
  // stopped working with ROOT6-18-0:

  // auto opts = dm->GetOptions();
  // for (int i = 0; i < opts->GetEntries(); ++i) {
  //   auto opt = (TOptionListItem*)opts->At(i);
  //   std::pair<std::string, int> val(opt->fOptName, (int)opt->fValue);
  //   legalVals.vvalues.push_back(val);
  //   LOG(info) << "Adding legal value " << val.first << " " << val.second;
  // }

  auto entry = std::pair<std::string, EnumLegalValues>(key, legalVals);
  this->entries.insert(entry);
}

std::string EnumRegistry::toString() const
{
  std::string out = "";
  for (auto& entry : entries) {
    out.append(entry.first + " => ");
    out.append(entry.second.toString());
    out.append("\n");
  }

  return out;
}

std::string EnumLegalValues::toString() const
{
  std::string out = "";

  for (auto& value : vvalues) {
    out.append("[");
    out.append(value.first);
    out.append(" | ");
    out.append(std::to_string(value.second));
    out.append("] ");
  }

  return out;
}

// getIntValue takes a string value which is supposed to be
// a legal enum value and tries to cast it to an int.
// If it succeeds, and if the int value is legal, it is returned.
// If it fails, and if it is a legal string enum value, we look up
// and return the equivalent int value. In any case, if it is not
// a legal value we return -1 to indicate this fact.
int EnumLegalValues::getIntValue(const std::string& value) const
{
  try {
    int val = boost::lexical_cast<int>(value);
    if (isLegal(val)) {
      return val;
    }
  } catch (const boost::bad_lexical_cast& e) {
    if (isLegal(value)) {
      for (auto& pair : vvalues) {
        if (pair.first == value) {
          return pair.second;
        }
      }
    }
  }

  return -1;
}

// -----------------------------------------------------------------

bool ConfigurableParam::isRegisteredContainerType(const std::string& typeName)
{
  return getContainerHandler(typeName) != nullptr;
}

void ConfigurableParam::registerContainerType(const std::string& key, const std::string& typeName)
{
  sKeyToContainerTypeMap[key] = typeName;
}

std::string ConfigurableParam::getRegisteredContainerType(const std::string& key)
{
  auto iter = sKeyToContainerTypeMap.find(key);
  return iter == sKeyToContainerTypeMap.end() ? std::string{} : iter->second;
}

bool ConfigurableParam::assignRegisteredContainer(const std::string& typeName, void* target, const void* source)
{
  if (const auto* handler = getContainerHandler(typeName)) {
    handler->assign(target, source);
    return true;
  }
  return false;
}

bool ConfigurableParam::areRegisteredContainersEqual(const std::string& typeName, const void* lhs, const void* rhs)
{
  if (const auto* handler = getContainerHandler(typeName)) {
    return handler->equal(lhs, rhs);
  }
  return false;
}

std::string ConfigurableParam::registeredContainerAsString(const std::string& typeName, const void* source)
{
  if (const auto* handler = getContainerHandler(typeName)) {
    return handler->serialize(source);
  }
  return {};
}

// -----------------------------------------------------------------

void ConfigurableParam::write(std::string const& filename, std::string const& keyOnly)
{
  if (o2::utils::Str::endsWith(filename, ".ini")) {
    writeINI(filename, keyOnly);
  } else if (o2::utils::Str::endsWith(filename, ".json")) {
    writeJSON(filename, keyOnly);
  } else {
    throw std::invalid_argument(fmt::format("ConfigurabeParam output file name {} extension is neither .json nor .ini", filename));
  }
}

// -----------------------------------------------------------------

void ConfigurableParam::writeINI(std::string const& filename, std::string const& keyOnly)
{
  if (sOutputDir == "/dev/null") {
    LOG(debug) << "ignoring writing of ini file " << filename;
    return;
  }
  auto outfilename = o2::utils::Str::concat_string(sOutputDir, filename);
  initPropertyTree();     // update the boost tree before writing
  if (!keyOnly.empty()) { // write ini for selected key only
    try {
      boost::property_tree::ptree kTree;
      auto keys = o2::utils::Str::tokenize(keyOnly, " ,;", true, true);
      for (const auto& k : keys) {
        kTree.add_child(k, sPtree->get_child(k));
      }
      boost::property_tree::write_ini(outfilename, kTree);
    } catch (const boost::property_tree::ptree_bad_path& err) {
      LOG(fatal) << "non-existing key " << keyOnly << " provided to writeINI";
    }
  } else {
    boost::property_tree::write_ini(outfilename, *sPtree);
  }
}

// ------------------------------------------------------------------

bool ConfigurableParam::configFileExists(std::string const& filepath)
{
  return std::filesystem::exists(o2::utils::Str::concat_string(ConfigurableParamReaders::getInputDir(), filepath));
}

// ------------------------------------------------------------------

void ConfigurableParam::setValue(std::string const& key, std::string const& valuestring)
{
  if (!sIsFullyInitialized) {
    initialize();
  }
  assert(sPtree);
  auto setValueImpl = [&](std::string const& value) {
    sPtree->put(key, value);
    auto changed = updateThroughStorageMapWithConversion(key, value);
    if (changed != EParamUpdateStatus::Failed) {
      sValueProvenanceMap->find(key)->second = kRT; // set to runtime
    }
  };
  try {
    if (sPtree->get_optional<std::string>(key).is_initialized()) {
      auto iter = sKeyToStorageMap->find(key);
      if (iter != sKeyToStorageMap->end()) {
        if (!getRegisteredContainerType(key).empty() || getContainerHandler(iter->second.first)) {
          setContainerValue(key, valuestring);
          return;
        }
      }
      try {
        // try first setting value without stripping a literal suffix
        setValueImpl(valuestring);
      } catch (...) {
        // try second stripping the expected literal suffix value for fundamental types
        auto iter = sKeyToStorageMap->find(key);
        if (iter == sKeyToStorageMap->end()) {
          std::cerr << "Error in setValue (string) key is not known\n";
          return;
        }
        const auto expectedSuffix = getLiteralSuffixFromType(iter->second.first);
        if (!expectedSuffix.empty()) {
          auto valuestringLower = valuestring;
          std::transform(valuestring.cbegin(), valuestring.cend(), valuestringLower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
          if (valuestringLower.ends_with(expectedSuffix)) {
            std::string strippedValue = valuestringLower.substr(0, valuestringLower.length() - expectedSuffix.length());
            setValueImpl(strippedValue);
          } else {
            // check if it has a different suffix and throw
            for (const auto& suffix : {"f", "l", "u", "ul", "ll", "ull"}) {
              if (valuestringLower.ends_with(suffix) && suffix != expectedSuffix) {
                throw std::invalid_argument("Wrong type suffix: expected " + expectedSuffix + " but got " + suffix);
              }
            }
            throw; // just rethrow the original exception
          }
        }
      }
    }
  } catch (std::exception const& e) {
    std::cerr << "Error in setValue (string) " << e.what() << "\n";
  }
}

// ------------------------------------------------------------------

void ConfigurableParam::writeJSON(std::string const& filename, std::string const& keyOnly)
{
  if (sOutputDir == "/dev/null") {
    LOG(info) << "ignoring writing of json file " << filename;
    return;
  }
  initPropertyTree(); // update the boost tree before writing
  auto outfilename = o2::utils::Str::concat_string(sOutputDir, filename);
  if (!keyOnly.empty()) { // write ini for selected key only
    try {
      boost::property_tree::ptree kTree;
      auto keys = o2::utils::Str::tokenize(keyOnly, " ,;", true, true);
      for (const auto& k : keys) {
        kTree.add_child(k, sPtree->get_child(k));
      }
      boost::property_tree::write_json(outfilename, kTree);
    } catch (const boost::property_tree::ptree_bad_path& err) {
      LOG(fatal) << "non-existing key " << keyOnly << " provided to writeJSON";
    }
  } else {
    boost::property_tree::write_json(outfilename, *sPtree);
  }
}

// ------------------------------------------------------------------

std::string ConfigurableParam::asJSON(std::string const& keyOnly)
{
  initPropertyTree(); // update the boost tree before writing
  std::ostringstream os;
  if (!keyOnly.empty()) { // write ini for selected key only
    try {
      boost::property_tree::ptree kTree;
      auto keys = o2::utils::Str::tokenize(keyOnly, " ,;", true, true);
      for (const auto& k : keys) {
        kTree.add_child(k, sPtree->get_child(k));
      }
      boost::property_tree::write_json(os, kTree);
    } catch (const boost::property_tree::ptree_bad_path& err) {
      LOG(fatal) << "non-existing key " << keyOnly << " provided to writeJSON";
    }
  } else {
    boost::property_tree::write_json(os, *sPtree);
  }
  return os.str();
}

// ------------------------------------------------------------------

void ConfigurableParam::initPropertyTree()
{
  sPtree->clear();
  for (auto p : *sRegisteredParamClasses) {
    p->putKeyValues(sPtree);
  }
}

// ------------------------------------------------------------------

void ConfigurableParam::printAllKeyValuePairs(bool useLogger)
{
  if (!sIsFullyInitialized) {
    initialize();
  }
  std::cout << "####\n";
  for (auto p : *sRegisteredParamClasses) {
    p->printKeyValues(true, useLogger);
  }
  std::cout << "----\n";
}

// ------------------------------------------------------------------

ConfigurableParam::EParamProvenance ConfigurableParam::getProvenance(const std::string& key)
{
  if (!sIsFullyInitialized) {
    initialize();
  }
  auto iter = sValueProvenanceMap->find(key);
  if (iter == sValueProvenanceMap->end()) {
    throw std::runtime_error(fmt::format("provenace of unknown {:s} parameter is requested", key));
  }
  return iter->second;
}

// ------------------------------------------------------------------

// evidently this could be a local file or an OCDB server
// ... we need to generalize this ... but ok for demonstration purposes
void ConfigurableParam::toCCDB(std::string filename)
{
  if (!sIsFullyInitialized) {
    initialize();
  }
  TFile file(filename.c_str(), "RECREATE");
  for (auto p : *sRegisteredParamClasses) {
    p->serializeTo(&file);
  }
  file.Close();
}

// ------------------------------------------------------------------

void ConfigurableParam::fromCCDB(std::string filename)
{
  if (!sIsFullyInitialized) {
    initialize();
  }
  TFile file(filename.c_str(), "READ");
  for (auto p : *sRegisteredParamClasses) {
    p->initFrom(&file);
  }
  file.Close();
}

// ------------------------------------------------------------------

ConfigurableParam::ConfigurableParam()
{
  if (sRegisteredParamClasses == nullptr) {
    sRegisteredParamClasses = new std::vector<ConfigurableParam*>;
  }
  if (sPtree == nullptr) {
    sPtree = new boost::property_tree::ptree;
  }
  if (sKeyToStorageMap == nullptr) {
    sKeyToStorageMap = new std::map<std::string, std::pair<std::type_info const&, void*>>;
  }
  if (sValueProvenanceMap == nullptr) {
    sValueProvenanceMap = new std::map<std::string, ConfigurableParam::EParamProvenance>;
  }

  if (sEnumRegistry == nullptr) {
    sEnumRegistry = new EnumRegistry();
  }

  if (sRegisterMode == true) {
    sRegisteredParamClasses->push_back(this);
  }
}

// ------------------------------------------------------------------

void ConfigurableParam::initialize()
{
  initPropertyTree();
  // initialize the provenance map
  // initially the values come from code
  for (auto& key : *sKeyToStorageMap) {
    sValueProvenanceMap->insert(std::pair<std::string, ConfigurableParam::EParamProvenance>(key.first, kCODE));
  }
  sIsFullyInitialized = true;
}

// ------------------------------------------------------------------

void ConfigurableParam::printAllRegisteredParamNames()
{
  for (auto p : *sRegisteredParamClasses) {
    std::cout << p->getName() << "\n";
  }
}

// ------------------------------------------------------------------

namespace
{
void updateFromPropertyTree(boost::property_tree::ptree const& pt, std::string const& source, std::string const& paramsList, bool unchangedOnly)
{
  std::vector<std::pair<std::string, std::string>> keyValPairs;
  auto request = o2::utils::Str::tokenize(paramsList, ',', true);
  std::unordered_map<std::string, int> requestMap;
  for (const auto& par : request) {
    if (!par.empty()) {
      requestMap[par] = 0;
    }
  }

  try {
    for (auto& section : pt) {
      std::string mainKey = section.first;
      if (requestMap.size()) {
        if (requestMap.find(mainKey) == requestMap.end()) {
          continue; // if something was requested, ignore everything else
        } else {
          requestMap[mainKey] = 1;
        }
      }
      for (auto& subKey : section.second) {
        auto name = subKey.first;
        auto value = subKey.second.get_value<std::string>();
        std::string key = mainKey + "." + name;
        if (!unchangedOnly || ConfigurableParam::getProvenance(key) == ConfigurableParam::kCODE) {
          std::pair<std::string, std::string> pair = std::make_pair(key, o2::utils::Str::trim_copy(value));
          keyValPairs.push_back(pair);
        }
      }
    }
  } catch (std::exception const& error) {
    LOG(error) << "Error while updating params " << error.what();
  } catch (...) {
    LOG(error) << "Unknown while updating params ";
  }

  // make sure all requested params were retrieved
  for (const auto& req : requestMap) {
    if (req.second == 0) {
      throw std::runtime_error(fmt::format("Param {:s} was not found in {:s}", req.first, source));
    }
  }

  try {
    ConfigurableParam::setValues(keyValPairs);
  } catch (std::exception const& error) {
    LOG(error) << "Error while setting values " << error.what();
  }
}
} // namespace

// Update the storage map of params from the given configuration file.
// It can be in JSON or INI format.
// If nonempty comma-separated paramsList is provided, only those params will
// be updated, absence of data for any of requested params will lead to fatal
// If unchangedOnly is true, then only those parameters whose provenance is kCODE will be updated
// (to allow preference of run-time settings)
void ConfigurableParam::updateFromFile(std::string const& configFile, std::string const& paramsList, bool unchangedOnly)
{
  if (!sIsFullyInitialized) {
    initialize();
  }

  auto cfgfile = o2::utils::Str::trim_copy(configFile);

  if (cfgfile.length() == 0) {
    return;
  }

  updateFromPropertyTree(ConfigurableParamReaders::readConfigFile(cfgfile), configFile, paramsList, unchangedOnly);
}

// ------------------------------------------------------------------

void ConfigurableParam::updateFromJSONString(std::string const& configJSON, std::string const& paramsList, bool unchangedOnly)
{
  if (!sIsFullyInitialized) {
    initialize();
  }

  auto json = o2::utils::Str::trim_copy(configJSON);
  if (json.length() == 0) {
    return;
  }

  boost::property_tree::ptree pt;
  std::istringstream input(json);
  try {
    boost::property_tree::read_json(input, pt);
  } catch (const boost::property_tree::ptree_error& e) {
    LOG(fatal) << "Failed to read JSON config string (" << e.what() << ")";
  }

  updateFromPropertyTree(pt, "provided JSON string", paramsList, unchangedOnly);
}

// ------------------------------------------------------------------
// ------------------------------------------------------------------

void ConfigurableParam::updateFromString(std::string const& configString)
{
  if (!sIsFullyInitialized) {
    initialize();
  }

  auto cfgStr = o2::utils::Str::trim_copy(configString);
  if (cfgStr.length() == 0) {
    return;
  }

  // Take a vector of strings with elements of form a=b, and
  // return a vector of pairs with each pair of form <a, b>
  auto toKeyValPairs = [](std::vector<std::string>& tokens) {
    std::vector<std::pair<std::string, std::string>> pairs;

    for (auto& token : tokens) {
      auto s = token.find('=');
      if (s == 0 || s == std::string::npos || s == token.size() - 1) {
        LOG(fatal) << "Illegal command-line key/value string: " << token;
        continue;
      }
      pairs.emplace_back(token.substr(0, s), token.substr(s + 1, token.size()));
    }

    return pairs;
  };

  // Simple check that the string starts/ends with an open square bracket
  // Find the maximum index of a given key with array value.
  // We store string keys for arrays as a[0]...a[size_of_array]
  /*
  auto maxIndex = [](std::string baseName) {
    bool isFound = true;
    int index = -1;
    do {
      index++;
      std::string key = baseName + "[" + std::to_string(index) + "]";
      isFound = keyInTree(sPtree, key);
    } while (isFound);

    return index;
  };
*/

  // ---- end of helper functions --------------------

  // Command-line string is a ;-separated list of key=value params
  auto params = o2::utils::Str::tokenize(configString, ';', true);

  // Now split each key=value string into its std::pair<key, value> parts
  auto keyValues = toKeyValPairs(params);

  setValues(keyValues);

  const auto& kv = o2::conf::KeyValParam::Instance();
  if (getProvenance("keyval.input_dir") != kCODE) {
    ConfigurableParamReaders::setInputDir(o2::utils::Str::concat_string(o2::utils::Str::rectifyDirectory(kv.input_dir)));
  }
  if (getProvenance("keyval.output_dir") != kCODE) {
    if (kv.output_dir == "/dev/null") {
      sOutputDir = kv.output_dir;
    } else {
      sOutputDir = o2::utils::Str::concat_string(o2::utils::Str::rectifyDirectory(kv.output_dir));
    }
  }
}

// setValues takes a vector of pairs where each pair is a key and value
// to be set in the storage map
void ConfigurableParam::setValues(std::vector<std::pair<std::string, std::string>> const& keyValues)
{
  auto isArray = [](std::string& el) {
    return el.size() > 0 && (el.at(0) == '[') && (el.at(el.size() - 1) == ']');
  };

  bool nonFatal = getenv("ALICEO2_CONFIGURABLEPARAM_WRONGKEYISNONFATAL") != nullptr;

  // Take a vector of param key/value pairs
  // and update the storage map for each of them by calling setValue.
  // 1. For string/scalar types this is simple.
  // 2. For array values we need to iterate over each array element
  // and call setValue on the element, using an appropriately constructed key.
  // 3. For enum types we check for the existence of the key in the enum registry
  // and also confirm that the value is in the list of legal values
  for (auto& keyValue : keyValues) {
    std::string key = keyValue.first;
    std::string value = o2::utils::Str::trim_copy(keyValue.second);

    if (!keyInTree(sPtree, key)) {
      if (nonFatal) {
        LOG(warn) << formatUnknownConfigurableParamKeyMessage("Ignoring non-existent ConfigurableParam key: ", key, *sKeyToStorageMap);
        continue;
      }
      LOG(fatal) << formatUnknownConfigurableParamKeyMessage("Inexistent ConfigurableParam key: ", key, *sKeyToStorageMap);
    }

    auto iter = sKeyToStorageMap->find(key);
    if (iter != sKeyToStorageMap->end()) {
      if (!getRegisteredContainerType(key).empty() || getContainerHandler(iter->second.first)) {
        setContainerValue(key, value);
        continue;
      }
    }

    if (sEnumRegistry->contains(key)) {
      setEnumValue(key, value);
    } else if (isArray(value)) {
      setArrayValue(key, value);
    } else {
      assert(sKeyToStorageMap->find(key) != sKeyToStorageMap->end());

      // If the value is given as a boolean true|false, change to 1|0 int equivalent
      if (value == "true") {
        value = "1";
      } else if (value == "false") {
        value = "0";
      }

      // Non-registered complex types still fall through to scalar conversion and fail there.
      setValue(key, value);
    }
  }
}

void ConfigurableParam::setArrayValue(const std::string& key, const std::string& value)
{
  // We remove the lead/trailing square bracket
  // value.erase(0, 1).pop_back();
  auto elems = o2::utils::Str::tokenize(value.substr(1, value.length() - 2), ',', true);

  // TODO:
  // 1. Should not assume each array element is a scalar/string. We may need to recurse.
  // 2. Should not assume each array element - even if not complex - is correctly written. Validate.
  // 3. Validation should include finding same types as in provided defaults.
  for (int i = 0; i < elems.size(); ++i) {
    std::string indexKey = key + "[" + std::to_string(i) + "]";
    setValue(indexKey, elems[i]);
  }
}

void ConfigurableParam::setContainerValue(const std::string& key, const std::string& value)
{
  auto iter = sKeyToStorageMap->find(key);
  if (iter == sKeyToStorageMap->end()) {
    LOG(error) << "Container parameter " << key << " not found";
    return;
  }
  void* targetAddress = iter->second.second;
  const auto typeName = getRegisteredContainerType(key);
  const auto* handler = typeName.empty() ? getContainerHandler(iter->second.first) : getContainerHandler(typeName);
  if (!handler) {
    LOG(error) << "Unsupported container configuration: " << (typeName.empty() ? iter->second.first.name() : typeName);
    return;
  }
  try {
    handler->parseAssign(targetAddress, value);
    sPtree->put(key, handler->serialize(targetAddress));
    if (auto prov = sValueProvenanceMap->find(key); prov != sValueProvenanceMap->end()) {
      prov->second = kRT;
    }
  } catch (const std::exception& e) {
    LOG(error) << "Failed to parse container " << key << ": " << e.what();
  }
}

void ConfigurableParam::setEnumValue(const std::string& key, const std::string& value)
{
  int val = (*sEnumRegistry)[key]->getIntValue(value);
  if (val == -1) {
    LOG(fatal) << "Illegal value "
               << value << " for enum " << key
               << ". Legal string|int values:\n"
               << (*sEnumRegistry)[key]->toString() << std::endl;
  }

  setValue(key, std::to_string(val));
}

void unsupp() { std::cerr << "currently unsupported\n"; }

template <typename T>
bool isMemblockDifferent(void const* block1, void const* block2)
{
  // loop over thing in elements of bytes
  for (int i = 0; i < sizeof(T) / sizeof(char); ++i) {
    if (((char*)block1)[i] != ((char*)block2)[i]) {
      return true;
    }
  }
  return false;
}

// copies data from one place to other and returns
// true of data was actually changed
template <typename T>
ConfigurableParam::EParamUpdateStatus Copy(void const* addr, void* targetaddr)
{
  if (isMemblockDifferent<T>(addr, targetaddr)) {
    std::memcpy(targetaddr, addr, sizeof(T));
    return ConfigurableParam::EParamUpdateStatus::Changed;
  }
  return ConfigurableParam::EParamUpdateStatus::Unchanged;
}

ConfigurableParam::EParamUpdateStatus ConfigurableParam::updateThroughStorageMap(std::string mainkey, std::string subkey, std::type_info const& tinfo,
                                                                                 void* addr)
{
  // check if key_exists
  auto key = mainkey + "." + subkey;
  auto iter = sKeyToStorageMap->find(key);
  if (iter == sKeyToStorageMap->end()) {
    LOG(warn) << "Cannot update parameter " << key << " not found";
    return ConfigurableParam::EParamUpdateStatus::Failed;
  }

  // the type we need to convert to
  int type = TDataType::GetType(tinfo);

  // check that type matches
  if (iter->second.first != tinfo) {
    LOG(warn) << "Types do not match; cannot update value";
    return ConfigurableParam::EParamUpdateStatus::Failed;
  }

  auto targetaddress = iter->second.second;
  switch (type) {
    case kChar_t: {
      return Copy<char>(addr, targetaddress);
      break;
    }
    case kUChar_t: {
      return Copy<unsigned char>(addr, targetaddress);
      break;
    }
    case kShort_t: {
      return Copy<short>(addr, targetaddress);
      break;
    }
    case kUShort_t: {
      return Copy<unsigned short>(addr, targetaddress);
      break;
    }
    case kInt_t: {
      return Copy<int>(addr, targetaddress);
      break;
    }
    case kUInt_t: {
      return Copy<unsigned int>(addr, targetaddress);
      break;
    }
    case kLong_t: {
      return Copy<long>(addr, targetaddress);
      break;
    }
    case kULong_t: {
      return Copy<unsigned long>(addr, targetaddress);
      break;
    }
    case kFloat_t: {
      return Copy<float>(addr, targetaddress);
      break;
    }
    case kDouble_t: {
      return Copy<double>(addr, targetaddress);
      break;
    }
    case kDouble32_t: {
      return Copy<double>(addr, targetaddress);
      break;
    }
    case kchar: {
      unsupp();
      break;
    }
    case kBool_t: {
      return Copy<bool>(addr, targetaddress);
      break;
    }
    case kLong64_t: {
      return Copy<long long>(addr, targetaddress);
      break;
    }
    case kULong64_t: {
      return Copy<unsigned long long>(addr, targetaddress);
      break;
    }
    case kOther_t: {
      unsupp();
      break;
    }
    case kNoType_t: {
      unsupp();
      break;
    }
    case kFloat16_t: {
      unsupp();
      break;
    }
    case kCounter: {
      unsupp();
      break;
    }
    case kCharStar: {
      return Copy<char*>(addr, targetaddress);
      break;
    }
    case kBits: {
      unsupp();
      break;
    }
    case kVoid_t: {
      unsupp();
      break;
    }
    case kDataTypeAliasUnsigned_t: {
      unsupp();
      break;
    }
    /*
    case kDataTypeAliasSignedChar_t: {
      unsupp();
      break;
    }
    case kNumDataTypes: {
      unsupp();
      break;
  }*/
    default: {
      unsupp();
      break;
    }
  }
  return ConfigurableParam::EParamUpdateStatus::Failed;
}

template <typename T>
ConfigurableParam::EParamUpdateStatus ConvertAndCopy(std::string const& valuestring, void* targetaddr)
{
  auto addr = boost::lexical_cast<T>(valuestring);
  if (isMemblockDifferent<T>(targetaddr, (void*)&addr)) {
    std::memcpy(targetaddr, (void*)&addr, sizeof(T));
    return ConfigurableParam::EParamUpdateStatus::Changed;
  }
  return ConfigurableParam::EParamUpdateStatus::Unchanged;
}

// special version for std::string
template <>
ConfigurableParam::EParamUpdateStatus ConvertAndCopy<std::string>(std::string const& valuestring, void* targetaddr)
{
  std::string& target = *((std::string*)targetaddr);
  if (target.compare(valuestring) != 0) {
    // the targetaddr is a std::string to which we can simply assign
    // and all the magic will happen internally
    target = valuestring;
    return ConfigurableParam::EParamUpdateStatus::Changed;
  }
  return ConfigurableParam::EParamUpdateStatus::Unchanged;
}
// special version for char and unsigned char since we are interested in the numeric
// meaning of char as an 8-bit integer (boost lexical cast is assigning the string as a character i// nterpretation
template <>
ConfigurableParam::EParamUpdateStatus ConvertAndCopy<char>(std::string const& valuestring, void* targetaddr)
{
  int intvalue = boost::lexical_cast<int>(valuestring);
  if (intvalue > std::numeric_limits<char>::max() || intvalue < std::numeric_limits<char>::min()) {
    LOG(error) << "Cannot assign " << valuestring << " to a char variable";
    return ConfigurableParam::EParamUpdateStatus::Failed;
  }
  char addr = intvalue;
  if (isMemblockDifferent<char>(targetaddr, (void*)&addr)) {
    std::memcpy(targetaddr, (void*)&addr, sizeof(char));
    return ConfigurableParam::EParamUpdateStatus::Changed;
  }
  return ConfigurableParam::EParamUpdateStatus::Unchanged;
}

template <>
ConfigurableParam::EParamUpdateStatus ConvertAndCopy<unsigned char>(std::string const& valuestring, void* targetaddr)
{
  unsigned int intvalue = boost::lexical_cast<int>(valuestring);
  if (intvalue > std::numeric_limits<unsigned char>::max() || intvalue < std::numeric_limits<unsigned char>::min()) {
    LOG(error) << "Cannot assign " << valuestring << " to an unsigned char variable";
    return ConfigurableParam::EParamUpdateStatus::Failed;
  }
  unsigned char addr = intvalue;
  if (isMemblockDifferent<unsigned char>(targetaddr, (void*)&addr)) {
    std::memcpy(targetaddr, (void*)&addr, sizeof(unsigned char));
    return ConfigurableParam::EParamUpdateStatus::Changed;
  }
  return ConfigurableParam::EParamUpdateStatus::Unchanged;
}

ConfigurableParam::EParamUpdateStatus ConfigurableParam::updateThroughStorageMapWithConversion(std::string const& key, std::string const& valuestring)
{
  // check if key_exists
  auto iter = sKeyToStorageMap->find(key);
  if (iter == sKeyToStorageMap->end()) {
    LOG(warn) << "Cannot update parameter " << key << " (parameter not found) ";
    return ConfigurableParam::EParamUpdateStatus::Failed;
  }

  auto targetaddress = iter->second.second;

  // treat some special cases first:
  // the type is actually a std::string
  if (iter->second.first == typeid(std::string)) {
    return ConvertAndCopy<std::string>(valuestring, targetaddress);
  }

  // the type (aka ROOT::EDataType which the type identification in the map) we need to convert to
  int targettype = TDataType::GetType(iter->second.first);

  switch (targettype) {
    case kChar_t: {
      return ConvertAndCopy<char>(valuestring, targetaddress);
      break;
    }
    case kUChar_t: {
      return ConvertAndCopy<unsigned char>(valuestring, targetaddress);
      break;
    }
    case kShort_t: {
      return ConvertAndCopy<short>(valuestring, targetaddress);
      break;
    }
    case kUShort_t: {
      return ConvertAndCopy<unsigned short>(valuestring, targetaddress);
      break;
    }
    case kInt_t: {
      return ConvertAndCopy<int>(valuestring, targetaddress);
      break;
    }
    case kUInt_t: {
      return ConvertAndCopy<unsigned int>(valuestring, targetaddress);
      break;
    }
    case kLong_t: {
      return ConvertAndCopy<long>(valuestring, targetaddress);
      break;
    }
    case kULong_t: {
      return ConvertAndCopy<unsigned long>(valuestring, targetaddress);
      break;
    }
    case kFloat_t: {
      return ConvertAndCopy<float>(valuestring, targetaddress);
      break;
    }
    case kDouble_t: {
      return ConvertAndCopy<double>(valuestring, targetaddress);
      break;
    }
    case kDouble32_t: {
      return ConvertAndCopy<double>(valuestring, targetaddress);
      break;
    }
    case kchar: {
      unsupp();
      break;
    }
    case kBool_t: {
      return ConvertAndCopy<bool>(valuestring, targetaddress);
      break;
    }
    case kLong64_t: {
      return ConvertAndCopy<long long>(valuestring, targetaddress);
      break;
    }
    case kULong64_t: {
      return ConvertAndCopy<unsigned long long>(valuestring, targetaddress);
      break;
    }
    case kOther_t: {
      unsupp();
      break;
    }
    case kNoType_t: {
      unsupp();
      break;
    }
    case kFloat16_t: {
      unsupp();
      break;
    }
    case kCounter: {
      unsupp();
      break;
    }
    case kCharStar: {
      unsupp();
      // return ConvertAndCopy<char*>(valuestring, targetaddress);
      break;
    }
    case kBits: {
      unsupp();
      break;
    }
    case kVoid_t: {
      unsupp();
      break;
    }
    case kDataTypeAliasUnsigned_t: {
      unsupp();
      break;
    }
    /*
    case kDataTypeAliasSignedChar_t: {
      unsupp();
      break;
    }
    case kNumDataTypes: {
      unsupp();
      break;
  }*/
    default: {
      unsupp();
      break;
    }
  }
  return ConfigurableParam::EParamUpdateStatus::Failed;
}

} // namespace conf
} // namespace o2

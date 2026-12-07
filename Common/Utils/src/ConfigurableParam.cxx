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
#include <compare>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
#include <sstream>
#include <string>
#include <fairlogger/Logger.h>
#include <typeinfo>
#include "TClass.h"
#include "TClassEdit.h"
#include "TDataMember.h"
#include "TDataType.h"
#include "TFile.h"
#include "TEnum.h"
#include "TEnumConstant.h"
#include "TVirtualCollectionProxy.h"
#include <filesystem>
#include <map>
#include <unordered_map>
#include <vector>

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

std::string trim(const std::string& str)
{
  auto start = str.find_first_not_of(" \t\n\r\f\v");
  if (start == std::string::npos) {
    return "";
  }
  auto end = str.find_last_not_of(" \t\n\r\f\v");
  return str.substr(start, end - start + 1);
}

// Parses one element of a container; throws on text that is not entirely a value of T in its range.
template <typename T>
T parseScalar(const std::string& str)
{
  if constexpr (std::is_same_v<T, std::string>) {
    return str;
  } else if constexpr (std::is_same_v<T, bool>) {
    std::string lower = str;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "true" || lower == "1") {
      return true;
    }
    if (lower == "false" || lower == "0") {
      return false;
    }
    throw std::runtime_error("Invalid boolean value: " + str);
  } else if constexpr (std::is_same_v<T, char> || std::is_same_v<T, signed char>) {
    size_t pos = 0;
    long long value = std::stoll(str, &pos);
    if (pos != str.size()) {
      throw std::runtime_error("Failed to parse '" + str + "' as char type");
    }
    if (value < std::numeric_limits<T>::min() || value > std::numeric_limits<T>::max()) {
      throw std::runtime_error("Value out of range for char type: " + str);
    }
    return static_cast<T>(value);
  } else if constexpr (std::is_same_v<T, unsigned char>) {
    size_t pos = 0;
    unsigned long long value = std::stoull(str, &pos);
    if (pos != str.size()) {
      throw std::runtime_error("Failed to parse '" + str + "' as unsigned char type");
    }
    if (value > std::numeric_limits<T>::max()) {
      throw std::runtime_error("Value out of range for unsigned char type: " + str);
    }
    return static_cast<T>(value);
  } else if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T>) {
    if (!str.empty() && str.front() == '-') {
      throw std::runtime_error("Value out of range for unsigned integer type: " + str);
    }
    size_t pos = 0;
    unsigned long long value = std::stoull(str, &pos);
    if (pos != str.size() || value > std::numeric_limits<T>::max()) {
      throw std::runtime_error("Failed to parse '" + str + "' as unsigned integer type");
    }
    return static_cast<T>(value);
  } else if constexpr (std::is_integral_v<T>) {
    size_t pos = 0;
    long long value = std::stoll(str, &pos);
    if (pos != str.size() || value < std::numeric_limits<T>::min() || value > std::numeric_limits<T>::max()) {
      throw std::runtime_error("Failed to parse '" + str + "' as signed integer type");
    }
    return static_cast<T>(value);
  } else {
    static_assert(std::is_floating_point_v<T>);
    size_t pos = 0;
    long double value = std::stold(str, &pos);
    if (pos != str.size()) {
      throw std::runtime_error("Failed to parse '" + str + "' as floating point type");
    }
    return static_cast<T>(value);
  }
}

// Split respecting nested brackets and braces
std::vector<std::string> split(const std::string& str, char delimiter)
{
  std::vector<std::string> tokens;
  std::string current;
  int bracket_depth = 0;
  int brace_depth = 0;
  for (char c : str) {
    if (c == '[') {
      bracket_depth++;
    } else if (c == ']') {
      bracket_depth--;
    } else if (c == '{') {
      brace_depth++;
    } else if (c == '}') {
      brace_depth--;
    } else if (c == delimiter && bracket_depth == 0 && brace_depth == 0) {
      // Keep empty fields: a stray delimiter (e.g. "[1,,3]" or "key:") must
      // surface as a parse error downstream rather than silently dropping an
      // element. The empty-container case ("[]"/"{}") is handled by the
      // callers before split() is ever reached.
      tokens.push_back(current);
      current.clear();
      continue;
    }
    current += c;
  }
  tokens.push_back(current);
  return tokens;
}

// Container members are read and written through the collection proxy of their ROOT dictionary (which a
// member needs to be part of a ConfigurableParam at all), so no code is compiled per container type: the
// elements are parsed, printed and compared by one function per scalar type. The text form is only for
// parsing and printing: it does not quote strings, so copies and comparisons go element by element.
enum class ScalarKind {
  Bool,
  Char,
  SignedChar,
  UnsignedChar,
  Short,
  UnsignedShort,
  Int,
  UnsignedInt,
  Long,
  UnsignedLong,
  LongLong,
  UnsignedLongLong,
  Float,
  Double,
  String
};

std::string normalizeTypeName(std::string typeName)
{
  typeName = trim(typeName);
  for (size_t pos = typeName.find("std::"); pos != std::string::npos; pos = typeName.find("std::", pos)) {
    typeName.erase(pos, 5);
  }

  std::string out;
  bool pendingSpace = false;
  for (char c : typeName) {
    if (std::isspace(static_cast<unsigned char>(c))) {
      if (!out.empty() && out.back() != '<' && out.back() != ',') {
        pendingSpace = true;
      }
      continue;
    }
    if ((c == ',' || c == '>') && !out.empty() && out.back() == ' ') {
      out.pop_back();
    }
    if (pendingSpace && c != ',' && c != '>' && !out.empty() && out.back() != '<' && out.back() != ',') {
      out += ' ';
    }
    out += c;
    pendingSpace = false;
  }
  return out;
}

std::optional<ScalarKind> scalarKind(const std::string& typeName)
{
  // ROOT spells the 64-bit integers Long64_t and ULong64_t in the names of its collection classes
  static const std::map<std::string, ScalarKind> kinds{
    {"bool", ScalarKind::Bool},
    {"char", ScalarKind::Char},
    {"signed char", ScalarKind::SignedChar},
    {"unsigned char", ScalarKind::UnsignedChar},
    {"short", ScalarKind::Short},
    {"unsigned short", ScalarKind::UnsignedShort},
    {"int", ScalarKind::Int},
    {"unsigned int", ScalarKind::UnsignedInt},
    {"long", ScalarKind::Long},
    {"unsigned long", ScalarKind::UnsignedLong},
    {"long long", ScalarKind::LongLong},
    {"Long64_t", ScalarKind::LongLong},
    {"unsigned long long", ScalarKind::UnsignedLongLong},
    {"ULong64_t", ScalarKind::UnsignedLongLong},
    {"float", ScalarKind::Float},
    {"double", ScalarKind::Double},
    {"string", ScalarKind::String}};
  auto iter = kinds.find(normalizeTypeName(typeName));
  return iter == kinds.end() ? std::nullopt : std::optional{iter->second};
}

// Calls f with std::type_identity<T> for the C++ type T of the kind.
template <typename F>
decltype(auto) withScalarType(ScalarKind kind, F&& f)
{
  switch (kind) {
    case ScalarKind::Bool:
      return f(std::type_identity<bool>{});
    case ScalarKind::Char:
      return f(std::type_identity<char>{});
    case ScalarKind::SignedChar:
      return f(std::type_identity<signed char>{});
    case ScalarKind::UnsignedChar:
      return f(std::type_identity<unsigned char>{});
    case ScalarKind::Short:
      return f(std::type_identity<short>{});
    case ScalarKind::UnsignedShort:
      return f(std::type_identity<unsigned short>{});
    case ScalarKind::Int:
      return f(std::type_identity<int>{});
    case ScalarKind::UnsignedInt:
      return f(std::type_identity<unsigned int>{});
    case ScalarKind::Long:
      return f(std::type_identity<long>{});
    case ScalarKind::UnsignedLong:
      return f(std::type_identity<unsigned long>{});
    case ScalarKind::LongLong:
      return f(std::type_identity<long long>{});
    case ScalarKind::UnsignedLongLong:
      return f(std::type_identity<unsigned long long>{});
    case ScalarKind::Float:
      return f(std::type_identity<float>{});
    case ScalarKind::Double:
      return f(std::type_identity<double>{});
    case ScalarKind::String:
      return f(std::type_identity<std::string>{});
  }
  throw std::logic_error("unknown scalar kind");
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

std::string scalarAsString(ScalarKind kind, const void* source)
{
  return withScalarType(kind, [source](auto type) {
    using T = typename decltype(type)::type;
    return scalarAsString(*static_cast<const T*>(source));
  });
}

void parseScalarInto(ScalarKind kind, const std::string& text, void* target)
{
  withScalarType(kind, [&text, target](auto type) {
    using T = typename decltype(type)::type;
    *static_cast<T*>(target) = parseScalar<T>(text);
  });
}

// What the conversions need to know about a supported container class: its kind and the scalar types of
// its elements (a map's element is a std::pair of key and value).
struct ContainerLayout {
  TClass* containerClass = nullptr;
  bool isMap = false;
  bool isUnordered = false;
  ScalarKind element{};    // the element of a sequence or set, the key of a map
  ScalarKind mapped{};     // the value of a map
  size_t mappedOffset = 0; // of the value in a map element
};

std::optional<ContainerLayout> containerLayout(TClass* containerClass)
{
  auto* proxy = containerClass ? containerClass->GetCollectionProxy() : nullptr;
  // an emulated proxy works on ROOT's own layout of the collection, not on the compiled one of the member
  if (proxy == nullptr || (proxy->GetProperties() & TVirtualCollectionProxy::kIsEmulated)) {
    return std::nullopt;
  }
  ContainerLayout layout;
  layout.containerClass = containerClass;
  switch (proxy->GetCollectionType()) {
    case ROOT::kSTLvector:
    case ROOT::kSTLlist:
    case ROOT::kSTLdeque:
    case ROOT::kSTLset:
      break;
    case ROOT::kSTLunorderedset:
      layout.isUnordered = true;
      break;
    case ROOT::kSTLmap:
      layout.isMap = true;
      break;
    case ROOT::kSTLunorderedmap:
      layout.isMap = true;
      layout.isUnordered = true;
      break;
    default:
      return std::nullopt;
  }
  // the split name holds the template name, then its arguments
  TClassEdit::TSplitType splitName(containerClass->GetName());
  const auto element = splitName.fElements.size() > 1 ? scalarKind(splitName.fElements[1]) : std::nullopt;
  if (!element) {
    return std::nullopt;
  }
  layout.element = *element;
  if (layout.isMap) {
    const auto mapped = splitName.fElements.size() > 2 ? scalarKind(splitName.fElements[2]) : std::nullopt;
    if (!mapped) {
      return std::nullopt;
    }
    layout.mapped = *mapped;
    // std::pair holds first, then second at its natural alignment (ROOT's pair classes may lack member info)
    const auto keySize = withScalarType(layout.element, [](auto type) { return sizeof(typename decltype(type)::type); });
    const auto mappedAlignment = withScalarType(layout.mapped, [](auto type) { return alignof(typename decltype(type)::type); });
    layout.mappedOffset = (keySize + mappedAlignment - 1) / mappedAlignment * mappedAlignment;
  }
  return layout;
}

std::optional<ContainerLayout> containerLayout(const std::string& typeName)
{
  // only a template can be a container: scalars and enums need no class lookup
  if (typeName.find('<') == std::string::npos) {
    return std::nullopt;
  }
  return containerLayout(TClass::GetClass(typeName.c_str()));
}

std::string containerAsString(const ContainerLayout& layout, const void* container)
{
  // a proxy of our own: the class's proxy is shared by every thread
  std::unique_ptr<TVirtualCollectionProxy> proxy{layout.containerClass->GetCollectionProxy()->Generate()};
  TVirtualCollectionProxy::TPushPop pushed(proxy.get(), const_cast<void*>(container));
  // key and value as text; sequences leave the value empty
  std::vector<std::pair<std::string, std::string>> items;
  for (UInt_t i = 0, size = proxy->Size(); i < size; ++i) {
    const auto* item = static_cast<const char*>(proxy->At(i));
    items.emplace_back(scalarAsString(layout.element, item), layout.isMap ? scalarAsString(layout.mapped, item + layout.mappedOffset) : std::string{});
  }
  if (layout.isUnordered) { // the text of equal containers must not depend on their hashing
    std::sort(items.begin(), items.end());
  }
  std::string out(1, layout.isMap ? '{' : '[');
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) {
      out += ',';
    }
    out += items[i].first;
    if (layout.isMap) {
      out += ':';
      out += items[i].second;
    }
  }
  out += layout.isMap ? '}' : ']';
  return out;
}

// Replaces the content of the container with the elements in the text ("[1,2,3]", "{a:1,b:2}"). Every
// element is parsed before the container changes, so a malformed text throws and leaves it as it was.
void containerFromString(const ContainerLayout& layout, void* container, const std::string& text)
{
  std::string cleaned = text;
  const char open = layout.isMap ? '{' : '[';
  const char close = layout.isMap ? '}' : ']';
  if (!cleaned.empty() && cleaned.front() == open && cleaned.back() == close) {
    cleaned = cleaned.substr(1, cleaned.length() - 2);
  }
  std::vector<std::string> tokens;
  if (!cleaned.empty() && (layout.isMap || cleaned != "{}")) {
    tokens = split(cleaned, ',');
  }

  std::unique_ptr<TVirtualCollectionProxy> proxy{layout.containerClass->GetCollectionProxy()->Generate()};
  // the parsed elements, laid out as an array of the container's value_type for Insert
  const size_t stride = proxy->GetIncrement();
  const auto elements = std::make_unique<std::byte[]>(tokens.size() * stride);
  std::vector<std::pair<ScalarKind, size_t>> fields{{layout.element, 0}};
  if (layout.isMap) {
    fields.emplace_back(layout.mapped, layout.mappedOffset);
  }
  const auto forEachString = [&](auto&& f) {
    for (size_t i = 0; i < tokens.size(); ++i) {
      for (const auto& [kind, offset] : fields) {
        if (kind == ScalarKind::String) {
          f(elements.get() + i * stride + offset);
        }
      }
    }
  };
  forEachString([](std::byte* field) { new (field) std::string; });
  const auto destroyStrings = [&] {
    forEachString([](std::byte* field) { std::launder(reinterpret_cast<std::string*>(field))->~basic_string(); });
  };
  try {
    for (size_t t = 0; t < tokens.size(); ++t) {
      if (!layout.isMap) {
        parseScalarInto(layout.element, trim(tokens[t]), elements.get() + t * stride);
        continue;
      }
      const auto keyValue = split(tokens[t], ':');
      if (keyValue.size() != 2) {
        throw std::runtime_error("Invalid map syntax: " + tokens[t] + ". Expected 'key:value' format");
      }
      // a map keeps the first of equal keys it is given: fill in reverse so that the last one in the text wins
      auto* element = elements.get() + (tokens.size() - 1 - t) * stride;
      parseScalarInto(layout.element, trim(keyValue[0]), element);
      parseScalarInto(layout.mapped, trim(keyValue[1]), element + layout.mappedOffset);
    }
    {
      TVirtualCollectionProxy::TPushPop pushed(proxy.get(), container);
      proxy->Clear();
    }
    proxy->Insert(elements.get(), container, tokens.size());
  } catch (...) {
    destroyStrings();
    throw;
  }
  destroyStrings();
}

// Replaces the content of target with copies of the elements of source.
void copyContainer(const ContainerLayout& layout, void* target, const void* source)
{
  if (target == source) {
    return;
  }
  std::unique_ptr<TVirtualCollectionProxy> sourceProxy{layout.containerClass->GetCollectionProxy()->Generate()};
  std::unique_ptr<TVirtualCollectionProxy> targetProxy{layout.containerClass->GetCollectionProxy()->Generate()};
  TVirtualCollectionProxy::TPushPop pushedSource(sourceProxy.get(), const_cast<void*>(source));
  {
    TVirtualCollectionProxy::TPushPop pushedTarget(targetProxy.get(), target);
    targetProxy->Clear();
  }
  for (UInt_t i = 0, size = sourceProxy->Size(); i < size; ++i) {
    targetProxy->Insert(sourceProxy->At(i), target, 1);
  }
}

bool scalarsEqual(ScalarKind kind, const void* lhs, const void* rhs)
{
  return withScalarType(kind, [lhs, rhs](auto type) {
    using T = typename decltype(type)::type;
    return *static_cast<const T*>(lhs) == *static_cast<const T*>(rhs);
  });
}

// A total order (floating-point NaN included), so that sorting is defined for every value.
bool scalarBefore(ScalarKind kind, const void* lhs, const void* rhs)
{
  return withScalarType(kind, [lhs, rhs](auto type) {
    using T = typename decltype(type)::type;
    return std::strong_order(*static_cast<const T*>(lhs), *static_cast<const T*>(rhs)) < 0;
  });
}

// Equal as the containers' operator== has them: the same elements, in the same order unless unordered.
bool containersEqual(const ContainerLayout& layout, const void* lhs, const void* rhs)
{
  std::unique_ptr<TVirtualCollectionProxy> lhsProxy{layout.containerClass->GetCollectionProxy()->Generate()};
  std::unique_ptr<TVirtualCollectionProxy> rhsProxy{layout.containerClass->GetCollectionProxy()->Generate()};
  TVirtualCollectionProxy::TPushPop pushedLhs(lhsProxy.get(), const_cast<void*>(lhs));
  TVirtualCollectionProxy::TPushPop pushedRhs(rhsProxy.get(), const_cast<void*>(rhs));
  const UInt_t size = lhsProxy->Size();
  if (rhsProxy->Size() != size) {
    return false;
  }
  const auto elementsEqual = [&layout](const char* a, const char* b) {
    return scalarsEqual(layout.element, a, b) && (!layout.isMap || scalarsEqual(layout.mapped, a + layout.mappedOffset, b + layout.mappedOffset));
  };
  if (!layout.isUnordered) {
    for (UInt_t i = 0; i < size; ++i) {
      if (!elementsEqual(static_cast<const char*>(lhsProxy->At(i)), static_cast<const char*>(rhsProxy->At(i)))) {
        return false;
      }
    }
    return true;
  }
  // unordered containers iterate equal contents in any order: line both up by their unique elements or keys
  // (At gives the address of the element in the container here, which stays valid)
  std::vector<const char*> lhsElements(size), rhsElements(size);
  for (UInt_t i = 0; i < size; ++i) {
    lhsElements[i] = static_cast<const char*>(lhsProxy->At(i));
    rhsElements[i] = static_cast<const char*>(rhsProxy->At(i));
  }
  const auto before = [&layout](const char* a, const char* b) { return scalarBefore(layout.element, a, b); };
  std::sort(lhsElements.begin(), lhsElements.end(), before);
  std::sort(rhsElements.begin(), rhsElements.end(), before);
  return std::equal(lhsElements.begin(), lhsElements.end(), rhsElements.begin(), elementsEqual);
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
  return containerLayout(typeName).has_value();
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
  if (const auto layout = containerLayout(typeName)) {
    copyContainer(*layout, target, source);
    return true;
  }
  return false;
}

bool ConfigurableParam::areRegisteredContainersEqual(const std::string& typeName, const void* lhs, const void* rhs)
{
  if (const auto layout = containerLayout(typeName)) {
    return containersEqual(*layout, lhs, rhs);
  }
  return false;
}

std::string ConfigurableParam::registeredContainerAsString(const std::string& typeName, const void* source)
{
  if (const auto layout = containerLayout(typeName)) {
    return containerAsString(*layout, source);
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
        if (!getRegisteredContainerType(key).empty()) {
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
      if (!getRegisteredContainerType(key).empty()) {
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
  const auto layout = containerLayout(typeName);
  if (!layout) {
    LOG(error) << "Unsupported container configuration: " << typeName;
    return;
  }
  try {
    containerFromString(*layout, targetAddress, value);
    sPtree->put(key, containerAsString(*layout, targetAddress));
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

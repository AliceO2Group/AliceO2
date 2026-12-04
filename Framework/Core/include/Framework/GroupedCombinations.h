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

#ifndef FRAMEWORK_GROUPEDCOMBINATIONS_H
#define FRAMEWORK_GROUPEDCOMBINATIONS_H

#include "Framework/ASoAHelpers.h"
#include "Framework/BinningPolicy.h"
#include "Framework/Pack.h"
#include "Framework/SliceCache.h"
#include <optional>

namespace o2::framework
{

template <typename T, typename G>
using is_index_to_g_t = typename std::conditional<o2::soa::is_binding_compatible_v<G, typename T::binding_t>(), std::true_type, std::false_type>::type;

template <typename G, typename A>
expressions::BindingNode getMatchingIndexNode()
{
  using external_index_columns_pack = typename A::external_index_columns_t;
  using selected_indices_t = selected_pack_multicondition<is_index_to_g_t, pack<G>, external_index_columns_pack>;
  static_assert(pack_size(selected_indices_t{}) == 1, "No matching index column from associated to grouping");
  using index_column_t = pack_head_t<selected_indices_t>;
  return expressions::BindingNode{index_column_t::mLabel, o2::framework::TypeIdHelpers::uniqueId<typename index_column_t::column_t>(), expressions::selectArrowType<typename index_column_t::type>()};
}

namespace detail
{
/// Makes a T when converted to it. An element of a tuple (or of a tuple in an
/// optional) initialized from it is made in place by the conversion function,
/// instead of being moved from a temporary T. This is the resolution of
/// CWG 2327 that clang and GCC implement; with a compiler that does not, the
/// element is moved, as it would be from a T.
template <typename T, typename F>
struct MakeOnConversion {
  F make;
  operator T() const { return make(); }
};
} // namespace detail

template <typename T1, typename GroupingPolicy, typename BP, typename G, typename... As>
  requires(sizeof...(As) > 0)
struct GroupedCombinationsGenerator {
  using grouping_policy_t = GroupingPolicy;
  using g_t = G;
  using associated_pack_t = framework::pack<As...>;

  using GroupedIteratorType = pack_to_tuple_t<interleaved_pack_t<repeated_type_pack_t<typename G::iterator, sizeof...(As)>, pack<As...>>>;

  /// End-of-iteration marker: the iterator itself knows when it is exhausted
  struct GroupedSentinel {
  };

  struct GroupedIterator : public GroupingPolicy {
   public:
    using reference = GroupedIteratorType&;
    using value_type = GroupedIteratorType;
    using pointer = GroupedIteratorType*;
    using iterator_category = std::forward_iterator_tag;

    GroupedIterator(const GroupingPolicy& groupingPolicy, SliceCache* cache_)
      : GroupingPolicy(groupingPolicy), mIndexColumns{getMatchingIndexNode<G, As>()...}, cache{cache_}
    {
    }
    template <typename... T2s>
    GroupedIterator(const GroupingPolicy& groupingPolicy, const G& grouping, const std::tuple<T2s...>& associated, SliceCache* cache_)
      : GroupingPolicy(groupingPolicy),
        mAssociated{std::make_shared<std::tuple<As...>>(std::make_tuple(std::get<has_type_at<As>(pack<T2s...>{})>(associated)...))},
        mIndexColumns{getMatchingIndexNode<G, As>()...},
        cache{cache_}
    {
      if constexpr (soa::is_filtered_table<std::decay_t<G>>) {
        mGrouping = std::make_shared<G>(soa::makeTableOn<G>(grouping.asArrowTableRef(), grouping, grouping.getSelectedRows()));
      } else {
        mGrouping = std::make_shared<G>(soa::makeTableOn<G>(grouping.asArrowTableRef(), grouping));
      }
      setMultipleGroupingTables<sizeof...(As)>(grouping);
      updateSliceInfos(std::make_index_sequence<sizeof...(As)>());
      if (!this->mIsEnd) {
        setCurrentGroupedCombination();
      }
    }

    GroupedIterator(GroupedIterator const&) = default;
    GroupedIterator& operator=(GroupedIterator const&) = default;
    ~GroupedIterator() = default;

    template <typename... T2s>
    void setTables(const G& grouping, const std::tuple<T2s...>& associated)
    {
      if constexpr (soa::is_filtered_table<std::decay_t<G>>) {
        mGrouping = std::make_shared<G>(soa::makeTableOn<G>(grouping.asArrowTableRef(), grouping, grouping.getSelectedRows()));
      } else {
        mGrouping = std::make_shared<G>(soa::makeTableOn<G>(grouping.asArrowTableRef(), grouping));
      }
      mAssociated = std::make_shared<std::tuple<As...>>(std::make_tuple(std::get<has_type_at_v<As>(pack<T2s...>{})>(associated)...));
      setMultipleGroupingTables<sizeof...(As)>(grouping);
      updateSliceInfos(std::make_index_sequence<sizeof...(As)>());
      if (!this->mIsEnd) {
        setCurrentGroupedCombination();
      }
    }

    template <std::size_t N, typename T, typename... Args>
    void setMultipleGroupingTables(const T& param, const Args&... args)
    {
      if constexpr (N == 1) {
        GroupingPolicy::setTables(param, args...);
      } else {
        setMultipleGroupingTables<N - 1>(param, param, args...);
      }
    }

    void moveToEnd()
    {
      GroupingPolicy::moveToEnd();
    }

    // prefix increment
    GroupedIterator& operator++()
    {
      if (!this->mIsEnd) {
        this->addOne();
        setCurrentGroupedCombination();
      }
      return *this;
    }
    // postfix increment
    GroupedIterator operator++(int /*unused*/)
    {
      GroupedIterator copy(*this);
      operator++();
      return copy;
    }
    // return reference
    reference operator*()
    {
      return *mCurrentGrouped;
    }
    bool operator==(const GroupedIterator& rh) const
    {
      return (this->mIsEnd && rh.mIsEnd) || (this->mCurrent == rh.mCurrent);
    }
    bool operator!=(const GroupedIterator& rh) const
    {
      return !(*this == rh);
    }
    bool operator==(GroupedSentinel) const
    {
      return this->mIsEnd;
    }

   private:
    /// Look up the slicing cache entries of the associated tables once per
    /// set of tables, instead of once per slice
    template <std::size_t... Is>
    void updateSliceInfos(std::index_sequence<Is...>)
    {
      ([this]() {
        if (std::get<Is>(*mAssociated).size() != 0) {
          mSliceInfos[Is] = soa::getSliceInfoFor<std::decay_t<pack_element_t<Is, pack<As...>>>>(mIndexColumns[Is], *cache);
        }
      }(),
       ...);
    }

    template <std::size_t I>
    auto getAssociatedTable()
    {
      uint64_t ind = *std::get<0>(std::get<I>(this->mCurrent).getIndices());
      if (std::get<I>(*mAssociated).size() == 0) {
        return std::get<I>(*mAssociated);
      }
      return soa::doSliceByCached(&std::get<I>(*mAssociated), mSliceInfos[I], ind);
    }

    void setCurrentGroupedCombination()
    {
      if (!this->mIsEnd) {
        emplaceCurrentGrouped(std::make_index_sequence<sizeof...(As)>());
      }
    }

    /// Make the current combination: the grouping elements interleaved with the
    /// slices of the associated tables. Each slice is made by a conversion
    /// function when its element of the combination is initialized, so that it
    /// is made in place rather than moved there.
    template <std::size_t... Is>
    void emplaceCurrentGrouped(std::index_sequence<Is...>)
    {
      std::apply([this](auto&&... elements) { mCurrentGrouped.emplace(std::forward<decltype(elements)>(elements)...); },
                 std::tuple_cat(std::forward_as_tuple(std::get<Is>(GroupingPolicy::mCurrent),
                                                      makeSliceOnConversion<Is>())...));
    }

    template <std::size_t I>
    auto makeSliceOnConversion()
    {
      using slice_t = std::tuple_element_t<2 * I + 1, GroupedIteratorType>;
      auto make = [this]() { return getAssociatedTable<I>(); };
      return detail::MakeOnConversion<slice_t, decltype(make)>{make};
    }

    std::array<expressions::BindingNode, sizeof...(As)> mIndexColumns;
    std::array<SliceInfoPtr, sizeof...(As)> mSliceInfos;
    std::shared_ptr<G> mGrouping;
    std::shared_ptr<std::tuple<As...>> mAssociated;
    std::optional<GroupedIteratorType> mCurrentGrouped;
    SliceCache* cache = nullptr;
  };

  using iterator = GroupedIterator;
  using const_iterator = GroupedIterator;
  using sentinel = GroupedSentinel;

  inline iterator begin()
  {
    return iterator(mBegin);
  }
  inline sentinel end()
  {
    return {};
  }
  inline const_iterator begin() const
  {
    return iterator(mBegin);
  }
  inline sentinel end() const
  {
    return {};
  }

  GroupedCombinationsGenerator(const BP& binningPolicy, int catNeighbours, const T1& outsider, SliceCache* cache)
    : mBegin(GroupingPolicy(binningPolicy, catNeighbours, outsider), cache) {}
  template <typename... T2s>
  GroupedCombinationsGenerator(const BP& binningPolicy, int catNeighbours, const T1& outsider, const G& grouping, const std::tuple<T2s...>& associated, SliceCache* cache)
    : GroupedCombinationsGenerator(binningPolicy, catNeighbours, outsider, cache)
  {
    setTables(grouping, associated);
  }
  GroupedCombinationsGenerator(GroupedCombinationsGenerator const&) = default;
  GroupedCombinationsGenerator& operator=(GroupedCombinationsGenerator const&) = default;
  ~GroupedCombinationsGenerator() = default;

  template <typename... T2s>
  void setTables(const G& grouping, const std::tuple<T2s...>& associated)
  {
    mBegin.setTables(grouping, associated);
  }

 private:
  iterator mBegin;
};

template <typename T>
concept is_combinations_generator = requires(T t, typename T::g_t const& g, pack_to_tuple_t<typename T::associated_pack_t>& a) {
  typename T::GroupedIterator;
  t.setTables(g, a);
  { t.begin() } -> std::same_as<typename T::iterator>;
  { t.end() } -> std::same_as<typename T::sentinel>;
  { t.begin() != t.end() } -> std::convertible_to<bool>;
};

// Aliases for 2-particle correlations
// 'Pair' and 'Triple' can be used for same kind pair/triple, too, just specify the same type twice
template <typename G, typename A1, typename A2, typename BP, typename T1 = int, typename GroupingPolicy = o2::soa::CombinationsBlockStrictlyUpperSameIndexPolicy<BP, T1, G, G>>
using Pair = GroupedCombinationsGenerator<T1, GroupingPolicy, BP, G, A1, A2>;
template <typename G, typename A, typename BP, typename T1 = int, typename GroupingPolicy = o2::soa::CombinationsBlockStrictlyUpperSameIndexPolicy<BP, T1, G, G>>
using SameKindPair = GroupedCombinationsGenerator<T1, GroupingPolicy, BP, G, A, A>;

// Aliases for 3-particle correlations
template <typename G, typename A1, typename A2, typename A3, typename BP, typename T1 = int, typename GroupingPolicy = o2::soa::CombinationsBlockStrictlyUpperSameIndexPolicy<BP, T1, G, G, G>>
using Triple = GroupedCombinationsGenerator<T1, GroupingPolicy, BP, G, A1, A2, A3>;
template <typename G, typename A, typename BP, typename T1 = int, typename GroupingPolicy = o2::soa::CombinationsBlockStrictlyUpperSameIndexPolicy<BP, T1, G, G, G>>
using SameKindTriple = GroupedCombinationsGenerator<T1, GroupingPolicy, BP, G, A, A, A>;

} // namespace o2::framework
#endif // FRAMEWORK_GROUPEDCOMBINATIONS_H_

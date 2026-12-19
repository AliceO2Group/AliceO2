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

/// \file Clusterer.h
/// \brief Definition of the ITS cluster finder
#ifndef ALICEO2_ITS_CLUSTERER_H
#define ALICEO2_ITS_CLUSTERER_H

#define _PERFORM_TIMING_

// uncomment this to not allow diagonal clusters, e.g. like |* |
//                                                          | *|
#define _ALLOW_DIAGONAL_ALPIDE_CLUSTERS_

#include <algorithm>
#include <array>
#include <utility>
#include <vector>
#include <cstring>
#include <memory>
#include <gsl/span>

#include "ITSMFTBase/SegmentationAlpide.h"
#include "ITS3Base/SegmentationMosaix.h"
#include "DataFormatsITSMFT/CompCluster.h"
#include "DataFormatsITSMFT/ROFRecord.h"
#include "ITSMFTReconstruction/PixelReader.h"
#include "ITSMFTReconstruction/PixelData.h"
#include "ITS3Reconstruction/LookUp.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "CommonConstants/LHCConstants.h"

#ifdef _PERFORM_TIMING_
#include <TStopwatch.h>
#endif

class TTree;

namespace o2
{
class MCCompLabel;
namespace dataformats
{
template <typename T>
class ConstMCTruthContainerView;
template <typename T>
class MCTruthContainer;
} // namespace dataformats

namespace its3
{

using CompClusCont = std::vector<itsmft::CompClusterExt>;
using PatternCont = std::vector<unsigned char>;
using ROFRecCont = std::vector<itsmft::ROFRecord>;

// template <class CompClusCont, class PatternCont, class ROFRecCont> // container types (PMR or std::vectors)

class Clusterer
{
  using PixelReader = o2::itsmft::PixelReader;
  using PixelData = o2::itsmft::PixelData;
  using ChipPixelData = o2::itsmft::ChipPixelData;
  using CompCluster = o2::itsmft::CompCluster;
  using CompClusterExt = o2::itsmft::CompClusterExt;
  using Label = o2::MCCompLabel;
  using MCTruth = o2::dataformats::MCTruthContainer<o2::MCCompLabel>;
  using ConstMCTruth = o2::dataformats::ConstMCTruthContainerView<o2::MCCompLabel>;

 public:
  static constexpr int MaxLabels = 10;
  static constexpr int MaxHugeClusWarn = 5; // max number of warnings for HugeCluster

  struct BBox {
    uint16_t chipID = 0xffff;
    uint16_t rowMin = 0xffff;
    uint16_t colMin = 0xffff;
    uint16_t rowMax = 0;
    uint16_t colMax = 0;
    BBox(uint16_t c) : chipID(c) {}
    bool isInside(uint16_t row, uint16_t col) const { return row >= rowMin && row <= rowMax && col >= colMin && col <= colMax; }
    [[nodiscard]] auto rowSpan() const { return rowMax - rowMin + 1; }
    [[nodiscard]] auto colSpan() const { return colMax - colMin + 1; }
    bool isAcceptableSize() const { return colMax - colMin < o2::itsmft::ClusterPattern::MaxColSpan && rowMax - rowMin < o2::itsmft::ClusterPattern::MaxRowSpan; }
    void clear()
    {
      rowMin = colMin = 0xffff;
      rowMax = colMax = 0;
    }
    void adjust(uint16_t row, uint16_t col)
    {
      rowMin = std::min(row, rowMin);
      rowMax = std::max(row, rowMax);
      colMin = std::min(col, colMin);
      colMax = std::max(col, colMax);
    }
  };

  //=========================================================
  /// methods and transient data used within a thread
  struct ThreadStat {
    uint16_t firstChip = 0;
    uint16_t nChips = 0;
    uint32_t firstClus = 0;
    uint32_t firstPatt = 0;
    uint32_t nClus = 0;
    uint32_t nPatt = 0;
  };

  struct ClustererThread {
    /// every processed pixel is a node of the union-find structure of the chip clusters, the pixels of the same
    /// cluster being also linked in a circular list, so that 2 clusters are merged by swapping the "next" of their roots
    struct Group {
      uint32_t pixelIndex = 0; ///< entry of the pixel in the ChipPixelData
      int parent = 0;          ///< union-find link, always to a smaller index, == own index for the root (the 1st pixel of the cluster)
      int next = 0;            ///< next pixel of the same cluster in the circular list
    };

    /// single column cache of the groups of the last fired pixel seen in every row. The entries are tagged by the
    /// pixel column, hence they don't need to be reset when passing to a new column: the entry of a row refers either
    /// to the current column (the row was already processed) or to the previous one (or it is obsolete).
    /// Entry row+1 refers to the pixel row, i.e. there is a guard entry on each side to avoid boundary checks.
    struct Cache {
      struct Entry {
        uint16_t col = 0xffff; ///< column of the cached pixel, 0xffff for invalid entry
        int groupID = -1;
      };
      std::array<Entry, std::max(itsmft::SegmentationAlpide::NRows, SegmentationMosaix::NRows) + 2> entries{}; // large enough for both sensor types
      ///< group of the pixel at (row, col) or -1 if no fired pixel there
      int lookup(int row, int col) const { return entries[row + 1].col == col ? entries[row + 1].groupID : -1; }
      void update(int row, int col, int groupID) { entries[row + 1] = {uint16_t(col), groupID}; }
      void invalidate(int row) { entries[row + 1].col = 0xffff; }
    };

    Clusterer* parent = nullptr; // parent clusterer
    int id = -1;
    Cache cache;                             //! groups of the pixels in the current and previous columns
    std::vector<Group> groups;               //! one group per processed pixel of the chip
    std::array<Label, MaxLabels> labelsBuff; //! temporary buffer for building cluster labels
    std::vector<PixelData> pixArrBuff;       //! temporary buffer for pattern calc.
    //
    /// temporary storage for the thread output
    CompClusCont compClusters;
    PatternCont patterns;
    MCTruth labels;
    std::vector<ThreadStat> stats; // statistics for each thread results, used at merging
    ///
    ///< create a singleton group for the pixel with index ip
    int makeGroup(uint32_t ip)
    {
      int groupID = groups.size();
      groups.emplace_back(ip, groupID, groupID);
      return groupID;
    }

    ///< root of the group the given one was eventually merged to: the cache may still refer to a
    ///< group which was merged to another one after its index was stored there
    int root(int groupID)
    {
      int r = groupID;
      while (groups[r].parent != r) {
        r = groups[r].parent;
      }
      while (groups[groupID].parent != groupID) { // path compression: links always point to a smaller index
        int next = groups[groupID].parent;
        groups[groupID].parent = r;
        groupID = next;
      }
      return r;
    }

    ///< merge the clusters of 2 groups, return the new root, i.e. the smallest of the 2 roots.
    ///< Only distinct roots are relinked: swapping the "next" of 2 nodes of the same circular list would split it!
    int merge(int g1, int g2)
    {
      g1 = root(g1);
      g2 = root(g2);
      if (g1 == g2) {
        return g1;
      }
      if (g1 > g2) {
        std::swap(g1, g2);
      }
      std::swap(groups[g1].next, groups[g2].next); // concatenate the pixel lists
      groups[g2].parent = g1;
      return g1;
    }

    ///< add the singleton (just created) group g to the cluster of the group member, no root resolution needed
    void addToGroup(int g, int member)
    {
      groups[g].parent = member;
      std::swap(groups[g].next, groups[member].next);
    }

    void fetchMCLabels(int digID, const ConstMCTruth* labelsDig, int& nfilled);
    void initChip(const ChipPixelData* curChipData, uint32_t first);
    void updateChip(const ChipPixelData* curChipData, uint32_t ip);
    void finishChip(ChipPixelData* curChipData, CompClusCont* compClus, PatternCont* patterns,
                    const ConstMCTruth* labelsDig, MCTruth* labelsClus);
    void finishChipSingleHitFast(uint32_t hit, ChipPixelData* curChipData, CompClusCont* compClusPtr,
                                 PatternCont* patternsPtr, const ConstMCTruth* labelsDigPtr, MCTruth* labelsClusPTr);
    void process(uint16_t chip, uint16_t nChips, CompClusCont* compClusPtr, PatternCont* patternsPtr,
                 const ConstMCTruth* labelsDigPtr, MCTruth* labelsClPtr, const itsmft::ROFRecord& rofPtr);

    ClustererThread(Clusterer* par = nullptr, int _id = -1) : parent(par), id(_id) {}
    ClustererThread(const ClustererThread&) = delete;
    ClustererThread(ClustererThread&&) = delete;
    ClustererThread& operator=(const ClustererThread&) = delete;
    ClustererThread& operator=(ClustererThread&&) = delete;
  };
  //=========================================================

  Clusterer();
  Clusterer(Clusterer&&) = delete;
  Clusterer& operator=(Clusterer&&) = delete;
  ~Clusterer() = default;
  Clusterer(const Clusterer&) = delete;
  Clusterer& operator=(const Clusterer&) = delete;

  void process(int nThreads, PixelReader& r, CompClusCont* compClus, PatternCont* patterns, ROFRecCont* vecROFRec, MCTruth* labelsCl = nullptr);

  template <typename VCLUS, typename VPAT>
  static void streamCluster(const std::vector<PixelData>& pixbuf, const std::array<Label, MaxLabels>* lblBuff, const BBox& bbox, const its3::LookUp& pattIdConverter,
                            VCLUS* compClusPtr, VPAT* patternsPtr, MCTruth* labelsClusPtr, int nlab, bool isIB, bool isHuge = false);

  bool isContinuousReadOut() const { return mContinuousReadout; }
  void setContinuousReadOut(bool v) { mContinuousReadout = v; }

  bool isDropHugeClusters() const { return mDropHugeClusters; }
  void setDropHugeClusters(bool v) { mDropHugeClusters = v; }

  int getMaxBCSeparationToMask() const { return mMaxBCSeparationToMask; }
  void setMaxBCSeparationToMask(int n) { mMaxBCSeparationToMask = n; }

  int getMaxRowColDiffToMask() const { return mMaxRowColDiffToMask; }
  void setMaxRowColDiffToMask(int v) { mMaxRowColDiffToMask = v; }

  int getMaxROFDepthToSquash(int layer = -1) const { return (layer < 0) ? mSquashingDepth : mSquashingLayerDepth[layer]; }
  void setMaxROFDepthToSquash(int v) { mSquashingDepth = v; }
  void addMaxROFDepthToSquash(int v) { mSquashingLayerDepth.push_back(v); }

  int getMaxBCSeparationToSquash(int layer = -1) const { return (layer < 0) ? mMaxBCSeparationToSquash : mMaxBCSeparationToSquashLayer[layer]; }
  void setMaxBCSeparationToSquash(int n) { mMaxBCSeparationToSquash = n; }
  void addMaxBCSeparationToSquash(int n) { mMaxBCSeparationToSquashLayer.push_back(n); }

  void print(bool showsTiming) const;
  void reset();
  void clear();

  ///< load the dictionary of cluster topologies
  void setDictionary(const its3::TopologyDictionary* dict)
  {
    LOGP(info, "Setting TopologyDictionary with IB size={} & OB size={}", dict->getSize(true), dict->getSize(false));
    mPattIdConverter.setDictionary(dict);
    // dict->print();
  }

  TStopwatch& getTimer() { return mTimer; }           // cannot be const
  TStopwatch& getTimerMerge() { return mTimerMerge; } // cannot be const

  void setNChips(int n)
  {
    mChips.resize(n);
    mChipsOld.resize(n);
  }

 private:
  void flushClusters(CompClusCont* compClus, MCTruth* labels);

  // clusterization options
  bool mContinuousReadout = true; ///< flag continuous readout
  bool mDropHugeClusters = false; ///< don't include clusters that would be split in more than one

  ///< mask continuosly fired pixels in frames separated by less than this amount of BCs (fired from hit in prev. ROF)
  int mMaxBCSeparationToMask = static_cast<int>(6000. / o2::constants::lhc::LHCBunchSpacingNS + 10);
  int mMaxRowColDiffToMask = 0; ///< provide their difference in col/row is <= than this
  int mNHugeClus = 0;           ///< number of encountered huge clusters

  ///< Squashing options
  int mSquashingDepth = 0; ///< squashing is applied to next N rofs
  int mMaxBCSeparationToSquash = 6000. / o2::constants::lhc::LHCBunchSpacingNS + 10;
  std::vector<int> mSquashingLayerDepth;
  std::vector<int> mMaxBCSeparationToSquashLayer;

  std::vector<std::unique_ptr<ClustererThread>> mThreads; // buffers for threads
  std::vector<ChipPixelData> mChips;                      // currently processed ROF's chips data
  std::vector<ChipPixelData> mChipsOld;                   // previously processed ROF's chips data (for masking)
  std::vector<ChipPixelData*> mFiredChipsPtr;             // pointers on the fired chips data in the decoder cache

  its3::LookUp mPattIdConverter; //! Convert the cluster topology to the corresponding entry in the dictionary.
                                 //
#ifdef _PERFORM_TIMING_
  TStopwatch mTimer;
  TStopwatch mTimerMerge;
#endif
};

template <typename VCLUS, typename VPAT>
void Clusterer::streamCluster(const std::vector<PixelData>& pixbuf, const std::array<Label, MaxLabels>* lblBuff, const Clusterer::BBox& bbox, const its3::LookUp& pattIdConverter,
                              VCLUS* compClusPtr, VPAT* patternsPtr, MCTruth* labelsClusPtr, int nlab, bool isIB, bool isHuge)
{
  if (labelsClusPtr && lblBuff) { // MC labels were requested
    auto cnt = compClusPtr->size();
    for (int i = 0; i < nlab; i++) {
      labelsClusPtr->addElement(cnt, (*lblBuff)[i]);
    }
  }
  auto colSpanW = bbox.colSpan();
  auto rowSpanW = bbox.rowSpan();
  // add to compact clusters, which must be always filled
  std::array<unsigned char, itsmft::ClusterPattern::MaxPatternBytes> patt;
  int nBytes = (rowSpanW * colSpanW + 7) / 8; // only this many bytes of the pattern are used
  std::memset(patt.data(), 0, nBytes);
  for (const auto& pix : pixbuf) {
    uint32_t ir = pix.getRowDirect() - bbox.rowMin, ic = pix.getCol() - bbox.colMin;
    int nbits = ir * colSpanW + ic;
    patt[nbits >> 3] |= (0x1 << (7 - (nbits % 8)));
  }
  uint16_t pattID = (isHuge || pattIdConverter.size(isIB) == 0) ? CompCluster::InvalidPatternID : pattIdConverter.findGroupID(rowSpanW, colSpanW, isIB, patt.data());
  uint16_t row = bbox.rowMin, col = bbox.colMin;
  LOGP(debug, "PattID: findGroupID({},{},{})={}", row, col, patt[0], pattID);
  if (pattID == CompCluster::InvalidPatternID || pattIdConverter.isGroup(pattID, isIB)) {
    if (pattID != CompCluster::InvalidPatternID) {
      // For groupped topologies, the reference pixel is the COG pixel
      float xCOG = 0., zCOG = 0.;
      itsmft::ClusterPattern::getCOG(rowSpanW, colSpanW, patt.data(), xCOG, zCOG);
      row += round(xCOG);
      col += round(zCOG);
    }
    if (patternsPtr) {
      patternsPtr->emplace_back((unsigned char)rowSpanW);
      patternsPtr->emplace_back((unsigned char)colSpanW);
      patternsPtr->insert(patternsPtr->end(), std::begin(patt), std::begin(patt) + nBytes);
    }
  }
  compClusPtr->emplace_back(row, col, pattID, bbox.chipID);
}

} // namespace its3
} // namespace o2
#endif /* ALICEO2_ITS_CLUSTERER_H */

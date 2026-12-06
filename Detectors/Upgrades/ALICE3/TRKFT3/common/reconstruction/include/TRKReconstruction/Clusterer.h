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

/// \file Clusterer.h
/// \brief Definition of the TRK cluster finder
///
/// A hit's low-charge pixels fire later than its high-charge ones by the ALMIRA front end's time walk
/// (AlmiraSignal), up to its spread, and can land in the next readout frames. The clusterer squashes them: a
/// frame's chip is clustered together with the following frames' pixels that can be such late pixels, and a
/// cluster with pixels of the frame takes the later pixels connected to it that fire within the spread (plus
/// one clock period, the timestamp's granularity) of its earliest pixel; they leave their own frames. A group
/// of later pixels alone is clustered in its own frame.

#ifndef ALICEO2_TRK_CLUSTERER_H
#define ALICEO2_TRK_CLUSTERER_H

// uncomment to allow diagonal clusters, e.g. |* |
//                                            | *|
#define _ALLOW_DIAGONAL_TRK_CLUSTERS_

#include "DataFormatsTRKFT3/Digit.h"
#include "DataFormatsITSMFT/ClusterPattern.h"
#include "DataFormatsTRKFT3/Cluster.h"
#include "DataFormatsTRKFT3/ROFRecord.h"
#include "DetectorsCommonDataFormats/DetID.h"
#include "SimulationDataFormat/ConstMCTruthContainer.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"
#include "TRKBase/Specs.h"
#include "MathUtils/Cartesian.h"
#include <gsl/span>
#include <vector>
#include <array>
#include <memory>
#include <cstring>
#include <type_traits>
#include <utility>

namespace o2::ft3
{
class GeometryTGeo;
}

namespace o2::trk
{

class GeometryTGeo;

template <int DetID>
class Clusterer
{
  static_assert(DetID == o2::detectors::DetID::TRK || DetID == o2::detectors::DetID::FT3, "only TRK and FT3 clusterers are supported");

 public:
  static constexpr int MaxLabels = 10;
  static constexpr int MaxHugeClusWarn = 5;

  using Digit = o2::trkft3::Digit;
  using DigROFRecord = o2::trkft3::ROFRecord;
  using ClusterType = o2::trkft3::Cluster<DetID>;
  using ClusterTruth = o2::dataformats::MCTruthContainer<o2::MCCompLabel>;
  using ConstDigitTruth = o2::dataformats::ConstMCTruthContainerView<o2::MCCompLabel>;
  using Label = o2::MCCompLabel;
  /// The geometry that gives a chip's sub-detector and layer.
  using GeometryTGeo = std::conditional_t<DetID == o2::detectors::DetID::TRK, o2::trk::GeometryTGeo, o2::ft3::GeometryTGeo>;

  //----------------------------------------------
  struct BBox {
    uint16_t chipID = 0xffff;
    uint16_t rowMin = 0xffff, colMin = 0xffff;
    uint16_t rowMax = 0, colMax = 0;
    explicit BBox(uint16_t c) : chipID(c) {}
    bool isInside(uint16_t r, uint16_t c) const { return r >= rowMin && r <= rowMax && c >= colMin && c <= colMax; }
    uint16_t rowSpan() const { return rowMax - rowMin + 1; }
    uint16_t colSpan() const { return colMax - colMin + 1; }
    bool isAcceptableSize() const
    {
      return rowSpan() <= o2::itsmft::ClusterPattern::MaxRowSpan &&
             colSpan() <= o2::itsmft::ClusterPattern::MaxColSpan;
    }
    void adjust(uint16_t r, uint16_t c)
    {
      if (r < rowMin) {
        rowMin = r;
      }
      if (r > rowMax) {
        rowMax = r;
      }
      if (c < colMin) {
        colMin = c;
      }
      if (c > colMax) {
        colMax = c;
      }
    }
  };

  //----------------------------------------------
  struct ClustererThread {
    Clusterer<DetID>* parent = nullptr;
    /// every processed pixel is a node of the union-find structure of the chip clusters, the pixels of the same
    /// cluster being also linked in a circular list, so that 2 clusters are merged by swapping the "next" of their roots
    struct Group {
      uint32_t pixelIndex = 0; ///< global index of the digit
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
      std::vector<Entry> entries;

      ///< make sure there are entries for nRows rows (+ guards), the new entries are invalid
      void reserveRows(int nRows)
      {
        if (int(entries.size()) < nRows + 2) {
          entries.resize(nRows + 2);
        }
      }
      ///< group of the pixel at (row, col) or -1 if no fired pixel there
      int lookup(int row, int col) const { return entries[row + 1].col == col ? entries[row + 1].groupID : -1; }
      void update(int row, int col, int groupID) { entries[row + 1] = {uint16_t(col), groupID}; }
      void invalidate(int row) { entries[row + 1].col = 0xffff; }
    };

    Cache cache;               ///< groups of the pixels in the current and previous columns
    std::vector<Group> groups; ///< one group per processed pixel of the chip

    std::array<Label, MaxLabels> labelsBuff;               ///< MC label buffer for one cluster
    std::vector<std::pair<uint16_t, uint16_t>> pixArrBuff; ///< (row,col) pixel buffer for pattern
    std::vector<uint32_t> groupBuff;                       ///< the digit indices of one cluster's pixels

    // per-thread output (accumulated, then merged back by caller)
    std::vector<ClusterType> clusters;
    std::vector<unsigned char> patterns;
    ClusterTruth labels;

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

    void fetchMCLabels(uint32_t digID, const ConstDigitTruth* labelsDig, int& nfilled);
    void initChip(gsl::span<const Digit> digits, uint32_t first, GeometryTGeo* geom);
    void updateChip(gsl::span<const Digit> digits, uint32_t ip);
    void finishChip(gsl::span<const Digit> digits,
                    const ConstDigitTruth* labelsDigPtr, ClusterTruth* labelsClusPtr,
                    GeometryTGeo* geom);
    void finishChipSingleHitFast(gsl::span<const Digit> digits, uint32_t hit,
                                 const ConstDigitTruth* labelsDigPtr, ClusterTruth* labelsClusPtr,
                                 GeometryTGeo* geom);
    void processChip(gsl::span<const Digit> digits, int chipFirst, int chipN,
                     std::vector<ClusterType>* clustersOut, std::vector<unsigned char>* patternsOut,
                     const ConstDigitTruth* labelsDigPtr, ClusterTruth* labelsClusPtr,
                     GeometryTGeo* geom);
    void streamCluster(const BBox& bbox, const std::vector<std::pair<uint16_t, uint16_t>>& pixbuf,
                       uint32_t totalCharge, bool doLabels, int nlab,
                       uint16_t chipID, int subDetID, int layer);

    explicit ClustererThread(Clusterer<DetID>* par = nullptr) : parent(par) {}
    ClustererThread(const ClustererThread&) = delete;
    ClustererThread& operator=(const ClustererThread&) = delete;
  };
  //----------------------------------------------

  /// The layer's entry of TRKAlmiraParam (FT3's discs after TRK's barrel layers): its readout clock dates the
  /// digits. Set before process.
  void setParamLayer(int layer) { mParamLayer = layer; }

  virtual void process(gsl::span<const Digit> digits,
                       gsl::span<const DigROFRecord> digitROFs,
                       std::vector<ClusterType>& clusters,
                       std::vector<unsigned char>& patterns,
                       std::vector<o2::trkft3::ROFRecord>& clusterROFs,
                       const ConstDigitTruth* digitLabels = nullptr,
                       ClusterTruth* clusterLabels = nullptr);

  static o2::math_utils::Point3D<float> getClusterLocalCoordinates(const ClusterType& cluster, const uint8_t* patt,
                                                                   float yPlaneMLOT = 0.f) noexcept;

 protected:
  int mNHugeClus = 0;
  std::unique_ptr<ClustererThread> mThread;
  std::vector<int> mSortIdx; ///< reusable per-ROF sort buffer

  int mParamLayer = -1;           ///< the layer's TRKAlmiraParam entry
  float mSpillWindow = 0.f;       ///< how much later than a cluster's earliest pixel a squashed pixel may fire [ns]
  std::vector<double> mTime;      ///< per digit: its leading edge's time from the first frame's start [ns]
  std::vector<uint8_t> mLater;    ///< per digit: 1 while it is a later frame's candidate for the frame being clustered
  std::vector<uint8_t> mSquashed; ///< per digit: 1 once a cluster of an earlier frame took it
};

using TRKClusterer = Clusterer<o2::detectors::DetID::TRK>;
using FT3Clusterer = Clusterer<o2::detectors::DetID::FT3>;

} // namespace o2::trk

#endif

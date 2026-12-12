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

/// \file Clusterer.cxx
/// \brief Implementation of the TRK cluster finder

#include "TRKReconstruction/Clusterer.h"
#include "CommonConstants/LHCConstants.h"
#include "FT3Base/GeometryTGeo.h"
#include "TRKBase/AlmiraParam.h"
#include "TRKBase/AlmiraSignal.h"
#include "TRKBase/GeometryTGeo.h"
#include "TRKBase/SegmentationChip.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace o2::trk
{

//__________________________________________________
template <int DetID>
o2::math_utils::Point3D<float> Clusterer<DetID>::getClusterLocalCoordinates(const typename Clusterer<DetID>::ClusterType& cluster, const uint8_t* patt,
                                                                            float yPlaneMLOT) noexcept
{
  const uint8_t rowSpan = *patt++;
  const uint8_t colSpan = *patt++;
  const int nBytes = (rowSpan * colSpan + 7) / 8;

  float cogDr{0.f}, cogDc{0.f};
  int nPix{0}, pixIdx{0};
  for (int ib = 0; ib < nBytes; ib++) {
    const uint8_t byte = *patt++;
    for (int bit = 7; bit >= 0 && pixIdx < rowSpan * colSpan; bit--, pixIdx++) {
      if (byte & (1 << bit)) {
        cogDr += pixIdx / colSpan;
        cogDc += pixIdx % colSpan;
        nPix++;
      }
    }
  }
  if (nPix > 1) {
    cogDr /= nPix;
    cogDc /= nPix;
  }

  float x{0.f}, y{0.f}, z{0.f};
  SegmentationChip::detectorToLocalUnchecked(cluster.row, cluster.col, x, z,
                                             cluster.subDetID, cluster.layer, cluster.layer);

  const float pitchRow = (cluster.subDetID == 0) ? SegmentationChip::PitchRowVD : SegmentationChip::PitchRowMLOT;
  const float pitchCol = (cluster.subDetID == 0) ? SegmentationChip::PitchColVD : SegmentationChip::PitchColMLOT;
  x -= cogDr * pitchRow;
  z += cogDc * pitchCol;

  if (cluster.subDetID == 0) {
    auto cv = SegmentationChip::flatToCurved(cluster.layer, x, 0.f);
    x = cv.X();
    y = cv.Y();
  } else {
    y = yPlaneMLOT;
  }

  return {x, y, z};
}

//__________________________________________________
template <int DetID>
void Clusterer<DetID>::process(gsl::span<const Digit> digits,
                               gsl::span<const DigROFRecord> digitROFs,
                               std::vector<ClusterType>& clusters,
                               std::vector<unsigned char>& patterns,
                               std::vector<o2::trkft3::ROFRecord>& clusterROFs,
                               const ConstDigitTruth* digitLabels,
                               ClusterTruth* clusterLabels)
{
  if (!mThread) {
    mThread = std::make_unique<ClustererThread>(this);
  }

  auto* geom = GeometryTGeo::Instance();
  if (mParamLayer < 0) {
    LOGP(fatal, "{} clusterer: the layer's TRKAlmiraParam entry is not set (setParamLayer)", DetID == o2::detectors::DetID::TRK ? "TRK" : "FT3");
  }

  // Every digit's leading edge in time: its frame's start and its clock cycle in the frame.
  const auto& almira = o2::trk::AlmiraParam::Instance();
  const float clock = almira.getClockPeriod(mParamLayer);
  mSpillWindow = o2::trkft3::AlmiraSignal{}.getTimeWalkSpread() + clock;
  mTime.assign(digits.size(), 0.);
  mLater.assign(digits.size(), 0);
  mSquashed.assign(digits.size(), 0);
  std::vector<double> rofStart(digitROFs.size());
  const auto firstBC = digitROFs.empty() ? 0 : digitROFs[0].getBCData().toLong();
  for (size_t iROF = 0; iROF < digitROFs.size(); ++iROF) {
    const auto& rof = digitROFs[iROF];
    rofStart[iROF] = (rof.getBCData().toLong() - firstBC) * o2::constants::lhc::LHCBunchSpacingNS;
    for (int i = rof.getFirstEntry(); i < rof.getFirstEntry() + rof.getNEntries(); ++i) {
      mTime[i] = rofStart[iROF] + almira.getClockCycle(digits[i].getTimestampToA()) * clock;
    }
  }

  std::vector<int> candidates;
  for (size_t iROF = 0; iROF < digitROFs.size(); ++iROF) {
    const auto& inROF = digitROFs[iROF];
    const auto outFirst = static_cast<int>(clusters.size());
    const int first = inROF.getFirstEntry();

    // The frame's own digits that no earlier frame's cluster took.
    mSortIdx.clear();
    for (int i = first; i < first + inROF.getNEntries(); ++i) {
      if (!mSquashed[i]) {
        mSortIdx.push_back(i);
      }
    }
    if (mSortIdx.empty()) {
      clusterROFs.emplace_back(inROF.getBCData(), inROF.getROFrame(), outFirst, 0);
      continue;
    }
    // The following frames' digits that can be late pixels of this frame's hits: before the frame's end plus the
    // spill window.
    candidates.clear();
    const double latest = iROF + 1 < digitROFs.size() ? rofStart[iROF + 1] + mSpillWindow : -std::numeric_limits<double>::infinity();
    for (size_t next = iROF + 1; next < digitROFs.size() && rofStart[next] < latest; ++next) {
      const auto& rof = digitROFs[next];
      for (int i = rof.getFirstEntry(); i < rof.getFirstEntry() + rof.getNEntries(); ++i) {
        if (!mSquashed[i] && mTime[i] < latest) {
          mLater[i] = 1;
          candidates.push_back(i);
          mSortIdx.push_back(i);
        }
      }
    }

    // Sort by (chipID, col, row) so we can process chip by chip, column by column -- the same ordering the ALPIDE
    // scanner expects; a pixel of this frame before a later frame's at the same place, which is dropped (one pixel,
    // one entry: the later one is another signal).
    std::sort(mSortIdx.begin(), mSortIdx.end(), [&digits, this](int a, int b) {
      const auto& da = digits[a];
      const auto& db = digits[b];
      if (da.getChipIndex() != db.getChipIndex()) {
        return da.getChipIndex() < db.getChipIndex();
      }
      if (da.getColumn() != db.getColumn()) {
        return da.getColumn() < db.getColumn();
      }
      if (da.getRow() != db.getRow()) {
        return da.getRow() < db.getRow();
      }
      return mLater[a] < mLater[b];
    });
    mSortIdx.erase(std::unique(mSortIdx.begin(), mSortIdx.end(), [&digits](int a, int b) {
                     return digits[a].getChipIndex() == digits[b].getChipIndex() && digits[a].getColumn() == digits[b].getColumn() && digits[a].getRow() == digits[b].getRow();
                   }),
                   mSortIdx.end());
    const int nEntries = static_cast<int>(mSortIdx.size());

    // Process one chip at a time
    int sliceStart = 0;
    while (sliceStart < nEntries) {
      const int chipFirst = sliceStart;
      const uint16_t chipID = digits[mSortIdx[sliceStart]].getChipIndex();
      while (sliceStart < nEntries && digits[mSortIdx[sliceStart]].getChipIndex() == chipID) {
        ++sliceStart;
      }
      const int chipN = sliceStart - chipFirst;

      mThread->processChip(digits, chipFirst, chipN, &clusters, &patterns, digitLabels, clusterLabels, geom);
    }
    for (const auto i : candidates) {
      mLater[i] = 0;
    }

    clusterROFs.emplace_back(inROF.getBCData(), inROF.getROFrame(),
                             outFirst, static_cast<int>(clusters.size()) - outFirst);
  }
}

//__________________________________________________
template <int DetID>
void Clusterer<DetID>::ClustererThread::processChip(gsl::span<const Digit> digits,
                                                    int chipFirst, int chipN,
                                                    std::vector<ClusterType>* clustersOut,
                                                    std::vector<unsigned char>* patternsOut,
                                                    const ConstDigitTruth* labelsDigPtr,
                                                    ClusterTruth* labelsClusPtr,
                                                    GeometryTGeo* geom)
{
  // chipFirst and chipN are relative to mSortIdx (i.e. mSortIdx[chipFirst..chipFirst+chipN-1]
  // are the global digit indices for this chip, already sorted by col then row).
  // We use parent->mSortIdx to resolve the global index of each pixel.
  const auto& sortIdx = parent->mSortIdx;

  if (chipN == 1) {
    finishChipSingleHitFast(digits, sortIdx[chipFirst], labelsDigPtr, labelsClusPtr, geom);
  } else {
    initChip(digits, sortIdx[chipFirst], geom);
    for (int i = chipFirst + 1; i < chipFirst + chipN; ++i) {
      updateChip(digits, sortIdx[i]);
    }
    finishChip(digits, labelsDigPtr, labelsClusPtr, geom);
  }

  // Flush per-thread output into the caller's containers
  if (!clusters.empty()) {
    clustersOut->insert(clustersOut->end(), clusters.begin(), clusters.end());
    clusters.clear();
  }
  if (!patterns.empty()) {
    patternsOut->insert(patternsOut->end(), patterns.begin(), patterns.end());
    patterns.clear();
  }
  if (labelsClusPtr && labels.getNElements()) {
    labelsClusPtr->mergeAtBack(labels);
    labels.clear();
  }
}

//__________________________________________________
template <int DetID>
void Clusterer<DetID>::ClustererThread::initChip(gsl::span<const Digit> digits, uint32_t first, GeometryTGeo* geom)
{
  const uint16_t chipID = digits[first].getChipIndex();

  // Determine the number of rows for this chip's sensor type
  size = constants::moduleMLOT::chip::nRows + 2; // default for ML/OT
  if (geom) {
    if (geom->getSubDetID(chipID) == 0) { // VD
      const int layer = geom->getLayer(chipID);
      size = SegmentationChip::getNRowsVD(layer) + 2;
    }
  }

  delete[] column1;
  delete[] column2;
  column1 = new int[size];
  column2 = new int[size];
  column1[0] = column1[size - 1] = -1;
  column2[0] = column2[size - 1] = -1;
  prev = column1 + 1;
  curr = column2 + 1;
  resetColumn(curr);

  pixels.clear();
  preClusterHeads.clear();
  preClusterIndices.clear();

  const auto& pix = digits[first];
  currCol = pix.getColumn();
  curr[pix.getRow()] = 0;
  preClusterHeads.push_back(0);
  preClusterIndices.push_back(0);
  pixels.emplace_back(-1, first);
  noLeftCol = true;
}

//__________________________________________________
template <int DetID>
void Clusterer<DetID>::ClustererThread::updateChip(gsl::span<const Digit> digits, uint32_t ip)
{
  const auto& pix = digits[ip];
  uint16_t row = pix.getRow();

  if (currCol != pix.getColumn()) {
    swapColumnBuffers();
    resetColumn(curr);
    noLeftCol = false;
    if (pix.getColumn() > currCol + 1) {
      // gap: no connection with previous column
      currCol = pix.getColumn();
      addNewPreCluster(ip, row);
      noLeftCol = true;
      return;
    }
    currCol = pix.getColumn();
  }

  bool orphan = true;

  if (noLeftCol) {
    if (curr[row - 1] >= 0) {
      expandPreCluster(ip, row, curr[row - 1]);
      return;
    }
  } else {
    int nnb = 0, *nbrCol[4], nbrRow[4], nbrIdx[4];
    if (curr[row - 1] >= 0) {
      nbrCol[nnb] = curr;
      nbrRow[nnb] = row - 1;
      nbrIdx[nnb++] = curr[row - 1];
    }
    if (prev[row] >= 0) {
      nbrCol[nnb] = prev;
      nbrRow[nnb] = row;
      nbrIdx[nnb++] = prev[row];
    }
#ifdef _ALLOW_DIAGONAL_TRK_CLUSTERS_
    for (int i : {-1, 1}) {
      if (prev[row + i] >= 0) {
        nbrCol[nnb] = prev;
        nbrRow[nnb] = row + i;
        nbrIdx[nnb++] = prev[row + i];
      }
    }
#endif
    if (nnb) {
      orphan = false;
      bool same = true; // all neighbours refer to the same pre-cluster: nothing to merge, no need to resolve the roots
      for (int inb = 1; inb < nnb; inb++) {
        if (nbrIdx[inb] != nbrIdx[0]) {
          same = false;
          break;
        }
      }
      if (same) { // covers also the single neighbour case
        expandPreCluster(ip, row, nbrIdx[0]);
      } else {
        // merge the pre-clusters: the minimum must be taken over the roots of the merge chains and not over the
        // raw values cached in the column buffers, since the latter may refer to pre-clusters merged to another
        // one after they were cached. Relinking them directly would destroy the earlier merge and split the cluster
        int lowestIndex = 0x7fffffff;
        for (int inb = 0; inb < nnb; inb++) {
          nbrIdx[inb] = findRoot(nbrIdx[inb]);
          lowestIndex = std::min(lowestIndex, nbrIdx[inb]);
        }
        expandPreCluster(ip, row, lowestIndex);
        for (int inb = 0; inb < nnb; inb++) { // relink the roots only, replicating updated values to the column caches
          preClusterIndices[nbrIdx[inb]] = lowestIndex;
          (nbrCol[inb])[nbrRow[inb]] = lowestIndex;
        }
      }
    }
  }
  if (orphan) {
    addNewPreCluster(ip, row);
  }
}

//__________________________________________________
template <int DetID>
void Clusterer<DetID>::ClustererThread::finishChip(gsl::span<const Digit> digits,
                                                   const ConstDigitTruth* labelsDigPtr,
                                                   ClusterTruth* labelsClusPtr,
                                                   GeometryTGeo* geom)
{
  const uint16_t chipID = digits[pixels[0].second].getChipIndex();

  // account for the eventual reindexing of pre-clusters: Id2 might have been reindexed to Id1, which later was reindexed to Id0
  for (size_t i = 1; i < preClusterIndices.size(); i++) {
    if (preClusterIndices[i] != int(i)) { // reindexing is always done towards smallest index
      preClusterIndices[i] = preClusterIndices[preClusterIndices[i]];
    }
  }
  // chain the pre-clusters merged to the same cluster, otherwise the whole tail of the pre-clusters
  // would have to be scanned for every cluster built
  const int nPreClusters = preClusterIndices.size();
  nextInGroup.clear();
  nextInGroup.resize(nPreClusters, -1);
  groupTail.resize(nPreClusters);
  for (int i = 0; i < nPreClusters; i++) {
    int root = preClusterIndices[i]; // always <= i, i.e. the root was already accounted for
    if (root == i) {
      groupTail[i] = i;
    } else {
      nextInGroup[groupTail[root]] = i;
      groupTail[root] = i;
    }
  }
  for (int i1 = 0; i1 < nPreClusters; ++i1) {
    if (preClusterIndices[i1] != i1) { // not a root, will be accounted for via the chain of its cluster
      continue;
    }
    BBox bbox(chipID);
    int nlab = 0;
    uint32_t totalCharge = 0;
    pixArrBuff.clear();
    groupBuff.clear();

    // Walk the linked list for this pre-cluster head
    auto collectPixels = [&](int head) {
      for (int next = head; next >= 0; next = pixels[next].first) {
        groupBuff.push_back(pixels[next].second);
      }
    };

    for (int ipc = i1; ipc >= 0; ipc = nextInGroup[ipc]) { // all pre-clusters of this cluster
      collectPixels(preClusterHeads[ipc]);
    }

    // The frame's pixels and the later frames' that fire within the spill window of its earliest; a group of
    // later pixels alone is left to its own frame.
    double earliest = std::numeric_limits<double>::infinity();
    for (const auto idx : groupBuff) {
      if (!parent->mLater[idx]) {
        earliest = std::min(earliest, parent->mTime[idx]);
      }
    }
    if (earliest == std::numeric_limits<double>::infinity()) {
      continue;
    }
    for (const auto idx : groupBuff) {
      if (parent->mLater[idx]) {
        if (parent->mTime[idx] - earliest > parent->mSpillWindow) {
          continue;
        }
        parent->mSquashed[idx] = 1;
      }
      const auto& d = digits[idx];
      const uint16_t r = d.getRow(), c = d.getColumn();
      pixArrBuff.emplace_back(r, c);
      bbox.adjust(r, c);
      totalCharge += d.getCharge();
      if (labelsClusPtr) {
        fetchMCLabels(idx, labelsDigPtr, nlab);
      }
    }

    // Determine geometry info
    int subDetID = -1, layer = -1;
    if (geom) {
      subDetID = geom->getSubDetID(chipID);
      layer = geom->getLayer(chipID);
    }

    const bool doLabels = (labelsClusPtr != nullptr);
    if (bbox.isAcceptableSize()) {
      streamCluster(bbox, pixArrBuff, totalCharge, doLabels, nlab, chipID, subDetID, layer);
    } else {
      // Huge cluster: split into MaxRowSpan x MaxColSpan tiles (same as ITS3)
      auto warnLeft = MaxHugeClusWarn - parent->mNHugeClus;
      if (warnLeft > 0) {
        LOGP(warn, "Splitting huge TRK cluster: chipID {}, rows {}:{} cols {}:{}{}",
             chipID, bbox.rowMin, bbox.rowMax, bbox.colMin, bbox.colMax,
             warnLeft == 1 ? " (further warnings muted)" : "");
        parent->mNHugeClus++;
      }
      BBox bboxT(chipID);
      bboxT.colMin = bbox.colMin;
      do {
        bboxT.rowMin = bbox.rowMin;
        bboxT.colMax = std::min(bbox.colMax, uint16_t(bboxT.colMin + o2::itsmft::ClusterPattern::MaxColSpan - 1));
        do {
          bboxT.rowMax = std::min(bbox.rowMax, uint16_t(bboxT.rowMin + o2::itsmft::ClusterPattern::MaxRowSpan - 1));
          std::vector<std::pair<uint16_t, uint16_t>> subPix;
          uint32_t subCharge = 0;
          for (const auto& [r, c] : pixArrBuff) {
            if (bboxT.isInside(r, c)) {
              subPix.emplace_back(r, c);
              subCharge += 1;
            }
          }
          if (!subPix.empty()) {
            streamCluster(bboxT, subPix, subCharge, doLabels, nlab, chipID, subDetID, layer);
          }
          bboxT.rowMin = bboxT.rowMax + 1;
        } while (bboxT.rowMin <= bbox.rowMax);
        bboxT.colMin = bboxT.colMax + 1;
      } while (bboxT.colMin <= bbox.colMax);
    }
  }
  // flush per-thread output to the caller via processChip
}

//__________________________________________________
template <int DetID>
void Clusterer<DetID>::ClustererThread::finishChipSingleHitFast(gsl::span<const Digit> digits, uint32_t hit,
                                                                const ConstDigitTruth* labelsDigPtr,
                                                                ClusterTruth* labelsClusPtr,
                                                                GeometryTGeo* geom)
{
  if (parent->mLater[hit]) {
    return; // a later frame's pixel alone on the chip: clustered in its own frame
  }
  const auto& d = digits[hit];
  const uint16_t chipID = d.getChipIndex();
  const uint16_t row = d.getRow();
  const uint16_t col = d.getColumn();

  if (labelsClusPtr) {
    int nlab = 0;
    fetchMCLabels(hit, labelsDigPtr, nlab);
    const auto cnt = static_cast<uint32_t>(clusters.size());
    for (int i = 0; i < nlab; i++) {
      labels.addElement(cnt, labelsBuff[i]);
    }
  }

  // 1×1 pattern: rowSpan=1, colSpan=1, one byte = 0x80
  patterns.emplace_back(1);
  patterns.emplace_back(1);
  patterns.emplace_back(0x80);

  ClusterType cluster;
  cluster.chipID = chipID;
  cluster.row = row;
  cluster.col = col;
  cluster.size = 1;
  if (geom) {
    cluster.subDetID = geom->getSubDetID(chipID);
    cluster.layer = geom->getLayer(chipID);
  }
  clusters.emplace_back(cluster);
}

//__________________________________________________
template <int DetID>
void Clusterer<DetID>::ClustererThread::streamCluster(const BBox& bbox,
                                                      const std::vector<std::pair<uint16_t, uint16_t>>& pixbuf,
                                                      uint32_t totalCharge,
                                                      bool doLabels, int nlab,
                                                      uint16_t chipID, int subDetID, int layer)
{
  if (doLabels) {
    const auto cnt = static_cast<uint32_t>(clusters.size());
    for (int i = 0; i < nlab; i++) {
      labels.addElement(cnt, labelsBuff[i]); // accumulate in thread-local buffer
    }
  }

  const uint16_t rowSpanW = bbox.rowSpan();
  const uint16_t colSpanW = bbox.colSpan();

  // Encode the pixel pattern bitmap (rowSpan, colSpan, bytes...)
  std::array<unsigned char, o2::itsmft::ClusterPattern::MaxPatternBytes> patt;
  const int nBytes = (rowSpanW * colSpanW + 7) / 8; // only this many bytes of the pattern are used
  std::memset(patt.data(), 0, nBytes);
  for (const auto& [r, c] : pixbuf) {
    uint32_t ir = r - bbox.rowMin, ic = c - bbox.colMin;
    int nbit = ir * colSpanW + ic;
    patt[nbit >> 3] |= (0x1 << (7 - (nbit % 8)));
  }
  patterns.emplace_back(static_cast<unsigned char>(rowSpanW));
  patterns.emplace_back(static_cast<unsigned char>(colSpanW));
  patterns.insert(patterns.end(), patt.begin(), patt.begin() + nBytes);

  ClusterType cluster;
  cluster.chipID = chipID;
  cluster.row = bbox.rowMin;
  cluster.col = bbox.colMin;
  cluster.size = static_cast<uint16_t>(pixbuf.size());
  cluster.subDetID = static_cast<int16_t>(subDetID);
  cluster.layer = static_cast<int16_t>(layer);
  clusters.emplace_back(cluster);
}

//__________________________________________________
template <int DetID>
void Clusterer<DetID>::ClustererThread::fetchMCLabels(uint32_t digID, const ConstDigitTruth* labelsDig, int& nfilled)
{
  if (!labelsDig || digID >= labelsDig->getIndexedSize()) {
    return;
  }
  auto sortBuffer = [this]() { std::sort(this->labelsBuff.begin(), this->labelsBuff.end(), [](Label const& a, Label const& b) { return a.getTrackID() < b.getTrackID(); }); };
  for (const auto& label : labelsDig->getLabels(digID)) {
    bool skip = false;
    for (int ic = 0; ic < nfilled; ic++) {
      if (labelsBuff[ic] == label) {
        skip = true;
        break;
      }
    }
    if (!skip) {
      if (nfilled < MaxLabels) {
        labelsBuff[nfilled++] = label;
        if (nfilled == MaxLabels) {
          sortBuffer();
        }
      } else if (labelsBuff.back().getTrackID() > label.getTrackID()) {
        labelsBuff.back() = label;
        sortBuffer();
      }
    }
  }
}

template class Clusterer<o2::detectors::DetID::TRK>;
template class Clusterer<o2::detectors::DetID::FT3>;

} // namespace o2::trk

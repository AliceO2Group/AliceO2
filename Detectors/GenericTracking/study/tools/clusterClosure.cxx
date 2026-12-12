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

/// \file clusterClosure.cxx
/// \brief Convert one timeframe of O2's ITS, ITS3, MFT or TRKFT3 clusters
///        and hold the result to O2.
///
/// Reads a cluster file, the topology dictionary, the geometry and the
/// digitiser's configuration (for HBFUtils; the readout frames' length is read
/// off the frames themselves), converts the clusters as the converter device
/// will (GenericTracking/Alice/Clusters.h), and checks, cluster by cluster:
///
/// - the global position through our double geometry against O2's L2G matrix
///   applied to the same local position in double, and through our float
///   tracking surfaces against the float position O2's trackers load
///   (`getMatrixL2G(chip) * locXYZ`);
/// - the layer against `GeometryTGeo::getLayer`;
/// - that the position is inside the active matrix, which is what the
///   in-plane origin shift is for;
/// - that the time is inside the timeframe, and the labels as many as the
///   clusters;
/// - that the pattern's spans hold its pixels: n pixels over r rows and c
///   columns, r and c at least 1 and n <= r c (not max(r, c) <= n: O2's
///   clusterer makes a few clusters with rows between their pixels).
///
/// It prints the counts per layer, the readout frames and the error spread,
/// and exits non-zero if a check fails.
///
/// For TRKFT3 (-d TRKFT3, --cluster-dictionaries) every barrel layer's and
/// disc's stream is converted at the dictionaries' measurement depths and held
/// to O2 the same way, with the frames against the digitiser's configuration;
/// then each signal cluster against its particle's MC hit on the chip: the
/// residuals at its layer's measurement depth by sub-detector, axis and span,
/// with their tails (the clusters without such a hit are counted, not failed).
///
/// For ITS3 (-d ITS3, --dictionary its ITS3 dictionary, --hits sgn_HitsIT3.root)
/// the ITS's checks, the tiles at each cluster's own depth, then the tile
/// clusters' residuals to their MC hits at a scan of depths.
///
/// The closure of GTRK's converter and geometry against O2 on real files:
/// run it whenever the geometry, the placement or the converter changes.

#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/ProgramOptions.h"
#include "GenericTracking/Base/Statistics.h"
#include "GenericTracking/Detectors/ITS.h"
#include "GenericTracking/Detectors/ITS3.h"
#include "GenericTracking/Detectors/MFT.h"
#include "GenericTracking/Detectors/TRKFT3.h"
#include "GenericTracking/Alice/Placement.h"
#include "GenericTracking/Tracking/MeasurementGridBuilder.h"
#include "GenericTracking/Tracking/TrackingSurface.h"
#include "GenericTracking/Workflow/GeometryProvider.h"
#include "GenericTracking/WorkflowITS3/Clusters.h"
#include "GenericTracking/WorkflowITSMFT/Clusters.h"
#include "GenericTracking/WorkflowITSMFT/Placement.h"
#include "GenericTracking/WorkflowTRK/TRK.h"
#include "GenericTracking/Study/Alice/Hits.h"
#include "GenericTracking/Tools/SensorFrame.h"

#include "CommonConstants/LHCConstants.h"
#include "CommonUtils/ConfigurableParam.h"
#include "DataFormatsITSMFT/CompCluster.h"
#include "DataFormatsITSMFT/ROFRecord.h"
#include "DataFormatsITSMFT/TopologyDictionary.h"
#include "DataFormatsTRKFT3/Cluster.h"
#include "DataFormatsTRKFT3/ROFRecord.h"
#include "DetectorsBase/GeometryManager.h"
#include "DetectorsRaw/HBFUtils.h"
#include "FT3Base/GeometryTGeo.h"
#include "ITS3Base/SpecsV2.h"
#include "ITS3Reconstruction/IOUtils.h"
#include "ITS3Reconstruction/TopologyDictionary.h"
#include "ITSBase/GeometryTGeo.h"
#include "MFTBase/GeometryTGeo.h"
#include "MathUtils/Cartesian.h"
#include "MathUtils/Utils.h"
#include "SimulationDataFormat/MCCompLabel.h"
#include "SimulationDataFormat/MCTruthContainer.h"
#include "TRKBase/GeometryTGeo.h"
#include "TRKBase/SegmentationChip.h"
#include "TRKReconstruction/TopologyDictionary.h"

#include <TFile.h>
#include <TTree.h>
#include <gsl/span>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bpo = boost::program_options;

namespace o2::gtrk::study
{
namespace
{

constexpr double kDoubleTolerance = 1e-6; // [cm]
constexpr double kFloatTolerance = 1e-4;  // [cm]

/// The centre of \a cluster's time box [ns from the timeframe's start]: its
/// readout frame's middle, which the timeframe must hold.
[[nodiscard]] double boxCentreNS(const Cluster& cluster) { return 1e-3 * (static_cast<double>(cluster.timePS) + (0.5 * static_cast<double>(cluster.widthPS))); }

struct Options {
  std::string detector;
  std::string clusters;
  std::string dictionary;
  std::string geometry;
  std::string config;
  std::string hits;
  std::string ft3Clusters;
  std::string ft3Hits;
  std::string clusterDictionaries;
};

/// One layer's stream of an ALICE 3 cluster file (TRK's or FT3's).
template <typename ClusterType>
struct Alice3Stream {
  std::vector<ClusterType> compact;
  std::vector<std::uint8_t> patterns;
  std::vector<o2::trkft3::ROFRecord> rofs;
  o2::dataformats::MCTruthContainer<o2::MCCompLabel> labels;
};

/// Stream \a stream of \a tree, whose branches start with \a prefix (TRK, FT3).
template <typename ClusterType>
Alice3Stream<ClusterType> readStream(TTree& tree, const std::string& prefix, std::int32_t stream)
{
  Alice3Stream<ClusterType> result;
  auto* compactPtr = &result.compact;
  auto* patternsPtr = &result.patterns;
  auto* rofsPtr = &result.rofs;
  auto* labelsPtr = &result.labels;
  tree.SetBranchAddress(std::format("{}ClusterComp_{}", prefix, stream).c_str(), &compactPtr);
  tree.SetBranchAddress(std::format("{}ClusterPatt_{}", prefix, stream).c_str(), &patternsPtr);
  tree.SetBranchAddress(std::format("{}ClustersROF_{}", prefix, stream).c_str(), &rofsPtr);
  tree.SetBranchAddress(std::format("{}ClusterMCTruth_{}", prefix, stream).c_str(), &labelsPtr);
  tree.GetEntry(0);
  tree.ResetBranchAddresses();
  return result;
}

/// The o2sim tree of the cluster file \a path, held open by \a file.
TTree& clusterTree(const std::string& path, std::unique_ptr<TFile>& file)
{
  file.reset(TFile::Open(path.c_str()));
  if (!file || file->IsZombie()) {
    throw std::runtime_error("cannot open " + path);
  }
  auto* tree = file->Get<TTree>("o2sim");
  if (tree == nullptr || tree->GetEntries() < 1) {
    throw std::runtime_error(path + ": no o2sim tree, or an empty one");
  }
  return *tree;
}

/// One timeframe of one detector's cluster file.
struct ClusterFile {
  std::vector<o2::itsmft::CompClusterExt> clusters;
  std::vector<std::uint8_t> patterns;
  std::vector<o2::itsmft::ROFRecord> rofs;
  o2::dataformats::MCTruthContainer<o2::MCCompLabel> labels;
  bool hasLabels = false;
};

ClusterFile readClusters(const std::string& path, const std::string& prefix)
{
  std::unique_ptr<TFile> file;
  auto* tree = &clusterTree(path, file);
  ClusterFile result;
  auto* clusters = &result.clusters;
  auto* patterns = &result.patterns;
  auto* rofs = &result.rofs;
  auto* labels = &result.labels;
  tree->SetBranchAddress((prefix + "ClusterComp").c_str(), &clusters);
  tree->SetBranchAddress((prefix + "ClusterPatt").c_str(), &patterns);
  tree->SetBranchAddress((prefix + "ClustersROF").c_str(), &rofs);
  result.hasLabels = tree->GetBranch((prefix + "ClusterMCTruth").c_str()) != nullptr;
  if (result.hasLabels) {
    tree->SetBranchAddress((prefix + "ClusterMCTruth").c_str(), &labels);
  }
  tree->GetEntry(0);
  return result;
}

struct Deviation {
  double worst = 0.;
  std::uint32_t at = 0;

  void add(double value, std::uint32_t index)
  {
    if (value > worst) {
      worst = value;
      at = index;
    }
  }
};

/// The largest coordinate difference [cm] of our point (\a x, \a y, \a z)
/// from O2's \a o2, taken in the points' own precision.
template <typename T, typename Point>
[[nodiscard]] double largestDifference(T x, T y, T z, const Point& o2)
{
  return std::max({std::abs(static_cast<double>(x - o2.X())), std::abs(static_cast<double>(y - o2.Y())), std::abs(static_cast<double>(z - o2.Z()))});
}

/// Whether a pattern's spans, \a rows by \a columns, hold its \a pixels:
/// both at least 1 and the pixels at most their product.
[[nodiscard]] bool spansHold(std::uint32_t rows, std::uint32_t columns, std::uint32_t pixels) { return rows != 0U && columns != 0U && pixels <= rows * columns; }

/// The first signal label (valid, no noise, the signal source) of cluster
/// \a cluster in \a labels; nullptr without one.
[[nodiscard]] const o2::MCCompLabel* firstSignalLabel(const o2::dataformats::MCTruthContainer<o2::MCCompLabel>& labels, std::uint32_t cluster)
{
  if (cluster >= labels.getIndexedSize()) {
    return nullptr;
  }
  for (const auto& candidate : labels.getLabels(cluster)) {
    if (candidate.isValid() && !candidate.isNoise() && candidate.getSourceID() == 0) {
      return &candidate;
    }
  }
  return nullptr;
}

/// The MC particles' crossings of the chips in a hit file, each event's
/// indexed by (track, chip) in file order at its first use: a signal cluster
/// looks up its particle's crossings of its chip without scanning its event
/// (Pb-Pb events are large).
class ChipCrossings
{
 public:
  explicit ChipCrossings(study::HitFile& hits) : mHits(&hits), mIndex(static_cast<std::size_t>(hits.nEvents())) {}

  /// The crossings of chip \a chip by track \a track of event \a event;
  /// none for an event outside the file.
  [[nodiscard]] std::span<const study::HitSegment* const> of(std::int32_t event, std::int32_t track, std::uint32_t chip)
  {
    if (event < 0 || event >= mHits->nEvents()) {
      return {};
    }
    auto& index = mIndex[static_cast<std::uint32_t>(event)];
    if (!index) {
      index.emplace();
      for (const auto& segment : mHits->event(event)) {
        (*index)[study::packKey(static_cast<std::uint32_t>(segment.track), segment.chip)].push_back(&segment);
      }
    }
    const auto found = index->find(study::packKey(static_cast<std::uint32_t>(track), chip));
    return found == index->end() ? std::span<const study::HitSegment* const>{} : std::span<const study::HitSegment* const>{found->second};
  }

 private:
  using Index = std::unordered_map<std::uint64_t, std::vector<const study::HitSegment*>>;
  study::HitFile* mHits = nullptr;
  std::vector<std::optional<Index>> mIndex;
};

/// Of a particle's \a crossings of a chip (`ChipCrossings`), the one whose
/// middle is nearest the cluster at the unrolled position \a cluster (a
/// looper's crosses several times): its two ends unrolled on \a spec, the
/// chip's, from \a sensor's frame (across, along, depth); none without a
/// crossing.
template <typename Sensor, typename Spec>
[[nodiscard]] std::optional<std::array<Vec3D, 2>> nearestCrossing(std::span<const study::HitSegment* const> crossings, const Sensor& sensor, const Spec& spec, const Vec2D& cluster)
{
  std::optional<std::array<Vec3D, 2>> nearest;
  double best = std::numeric_limits<double>::max();
  for (const auto* segment : crossings) {
    std::array<Vec3D, 2> ends{};
    for (std::size_t end = 0; end < 2; ++end) {
      double hitFrame[3];
      tools::toLocal(sensor, end == 0 ? segment->start.data() : segment->end.data(), hitFrame);
      tools::frameToUnrolled(spec, hitFrame, ends[end].data());
    }
    const double distance = std::hypot(cluster[0] - (0.5 * (ends[0][0] + ends[1][0])), cluster[1] - (0.5 * (ends[0][1] + ends[1][1])));
    if (distance < best) {
      best = distance;
      nearest = ends;
    }
  }
  return nearest;
}

/// The unrolled \a cluster less the crossing from \a ends[0] to \a ends[1]
/// (`nearestCrossing`) at the unrolled depth \a depth; on the segment: a
/// particle that starts or stops in the silicon crosses no deeper plane than
/// its own end.
[[nodiscard]] Vec2D residualAt(const Vec2D& cluster, const std::array<Vec3D, 2>& ends, double depth)
{
  const auto& [a, b] = ends;
  const double t = std::abs(b[2] - a[2]) > 1e-9 ? std::clamp((depth - a[2]) / (b[2] - a[2]), 0., 1.) : 0.5;
  return Vec2D{cluster[0] - (a[0] + (t * (b[0] - a[0]))), cluster[1] - (a[1] + (t * (b[1] - a[1])))};
}

template <DetectorLayout Det, typename GeometryTGeo>
std::int32_t runFor(const Options& options, GeometryTGeo& o2Geometry, const std::string& prefix)
{
  const auto geometry = workflow::makeGeometry<Det>();
  const auto tracking = std::make_unique<const TrackingGeometry<Det>>(*geometry);
  o2Geometry.fillMatrixCache(o2::math_utils::bit2Mask(o2::math_utils::TransformType::L2G));

  const std::unique_ptr<o2::itsmft::TopologyDictionary> dictionary{o2::itsmft::TopologyDictionary::loadFrom(options.dictionary)};
  if (!dictionary) {
    throw std::runtime_error("cannot read the topology dictionary " + options.dictionary);
  }
  const auto file = readClusters(options.clusters, prefix);
  const auto local = alice::localClusters(file.clusters, file.patterns, *dictionary);
  const auto frames = alice::readoutFrames(file.rofs);
  const auto& hbf = o2::raw::HBFUtils::Instance();
  const auto tfFirstOrbit = hbf.getFirstSampledTFIR().orbit;
  const auto clusters = alice::toClusters(local, file.rofs, frames, tfFirstOrbit, alice::kActiveCentreX);
  const double durationNS = static_cast<double>(hbf.getNOrbitsPerTF()) * o2::constants::lhc::LHCOrbitNS;

  Deviation exact;
  Deviation narrow;
  std::uint32_t wrongLayer = 0;
  std::uint32_t outside = 0;
  std::uint32_t outsideTime = 0;
  std::uint32_t badSpans = 0;
  std::vector<std::uint32_t> perLayer(static_cast<std::size_t>(Detector<Det>::nLayers), 0U);
  std::vector<float> rowSpans;
  std::vector<float> colSpans;
  rowSpans.reserve(clusters.size());
  colSpans.reserve(clusters.size());
  std::vector<float> sigmaX;
  std::vector<float> sigmaY;
  sigmaX.reserve(clusters.size());
  sigmaY.reserve(clusters.size());
  for (std::uint32_t i = 0; i < clusters.size(); ++i) {
    const auto& cluster = clusters[i];
    const auto chip = static_cast<std::int32_t>(cluster.chipID);
    const auto& l2g = o2Geometry.getMatrixL2G(chip);

    // Double: O2's matrix and our sensor, on the same local position.
    const auto o2Double = l2g(o2::math_utils::Point3D<double>{local[i].x, 0., local[i].z});
    const double ours[3] = {static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal), 0.};
    double global[3];
    geometry->toGlobal(cluster.chipID, ours, global);
    exact.add(largestDifference(global[0], global[1], global[2], o2Double), i);

    // Float: what O2's trackers load, and what our tracking surfaces give.
    const auto o2Float = l2g * o2::math_utils::Point3D<float>{local[i].x, 0.F, local[i].z};
    const auto& surface = tracking->surface(cluster.chipID);
    Scalar point[3];
    surfaceToGlobal(surface, cluster.xLocal, cluster.yLocal, point);
    narrow.add(largestDifference(point[0], point[1], point[2], o2Float), i);

    const auto layer = geometry->sensor(cluster.chipID).layer;
    wrongLayer += static_cast<std::int32_t>(layer) != o2Geometry.getLayer(chip) ? 1U : 0U;
    // The active area: the float tracking surface's rectangular bounds on
    // the unrolled coordinates, the ones the tracking reads.
    outside += surface.bounds.isInside(cluster.xLocal, cluster.yLocal) ? 0U : 1U;
    outsideTime += boxCentreNS(cluster) < durationNS ? 0U : 1U;
    const auto rows = static_cast<std::uint32_t>(cluster.rowSpan);
    const auto columns = static_cast<std::uint32_t>(cluster.colSpan);
    if (!spansHold(rows, columns, local[i].nPixels)) {
      if (badSpans < 10U) {
        const auto id = file.clusters[i].getPatternID();
        std::cout << std::format("  spans {} x {} for {} pixels: cluster {}, pattern ID {}{}\n", rows, columns, local[i].nPixels, i, id, id != o2::itsmft::CompCluster::InvalidPatternID && dictionary->isGroup(id) ? ", a group" : "");
      }
      ++badSpans;
    }
    rowSpans.push_back(static_cast<float>(rows));
    colSpans.push_back(static_cast<float>(columns));
    ++perLayer[layer];
    sigmaX.push_back(cluster.sigmaXLocal);
    sigmaY.push_back(cluster.sigmaYLocal);
  }

  std::uint32_t filled = 0;
  for (const auto& rof : file.rofs) {
    filled += rof.getNEntries() > 0 ? 1U : 0U;
  }
  // The error spread as quantiles: a few huge clusters own the mean.
  const auto quantiles = [](std::vector<float> values) {
    const auto at = [&values](double q) { return values.empty() ? 0. : 1e4 * static_cast<double>(quantile(std::span{values}, q)); };
    return std::format("{:.2f} / {:.2f} / {:.2f} / {:.2f}", at(0.5), at(0.9), at(0.99), at(1.));
  };
  const auto spanQuantiles = [](std::vector<float> values) {
    const auto at = [&values](double q) { return values.empty() ? 0.F : quantile(std::span{values}, q); };
    return std::format("{} / {} / {} / {}", at(0.5), at(0.9), at(0.99), at(1.));
  };
  std::cout << std::format("{}: {} clusters in {} readout frames of {} BC ({} with clusters), first TF orbit {}\n", Det::name, clusters.size(), file.rofs.size(), frames.lengthBC, filled, tfFirstOrbit) << std::format("  per layer:");
  for (std::uint32_t layer = 0; layer < perLayer.size(); ++layer) {
    std::cout << std::format(" {}:{}", layer, perLayer[layer]);
  }
  std::cout << std::format("\n  sigma across, median / 90 % / 99 % / max: {} um\n", quantiles(sigmaX)) << std::format("  sigma along,  median / 90 % / 99 % / max: {} um\n", quantiles(sigmaY)) << std::format("  double position: worst {:.3g} cm (cluster {}), tolerance {:.0e}\n", exact.worst, exact.at, kDoubleTolerance) << std::format("  float position:  worst {:.3g} cm (cluster {}), tolerance {:.0e}\n", narrow.worst, narrow.at, kFloatTolerance) << std::format("  wrong layer {}, outside the active matrix {}, outside the timeframe {}\n", wrongLayer, outside, outsideTime) << std::format("  rows, median / 90 % / 99 % / max: {}; columns: {}; spans that cannot hold their pixels {}\n", spanQuantiles(rowSpans), spanQuantiles(colSpans), badSpans);

  // Which topologies the errors come from: the most used, with the
  // dictionary's errors and whether each is a group.
  std::map<std::int32_t, std::uint32_t> use;
  std::uint32_t invalid = 0;
  std::uint32_t groups = 0;
  for (const auto& cluster : file.clusters) {
    const auto id = cluster.getPatternID();
    if (id == o2::itsmft::CompCluster::InvalidPatternID) {
      ++invalid;
      continue;
    }
    groups += dictionary->isGroup(id) ? 1U : 0U;
    ++use[id];
  }
  std::vector<std::pair<std::uint32_t, std::int32_t>> top;
  top.reserve(use.size());
  for (const auto& [id, count] : use) {
    top.emplace_back(count, id);
  }
  std::ranges::sort(top, std::greater{});
  std::cout << std::format("  topologies: {} used, {} clusters in groups, {} with an invalid ID; the most used:\n", use.size(), groups, invalid);
  for (std::size_t i = 0; i < std::min<std::size_t>(top.size(), 6U); ++i) {
    const auto id = top[i].second;
    std::cout << std::format("    id {:5} x{:7}: {:2} pixels, error {:6.2f} x {:6.2f} um{}\n", id, top[i].first, dictionary->getNpixels(id), 1e4 * static_cast<double>(dictionary->getErrX(id)), 1e4 * static_cast<double>(dictionary->getErrZ(id)), dictionary->isGroup(id) ? ", group" : "");
  }

  bool ok = exact.worst <= kDoubleTolerance && narrow.worst <= kFloatTolerance && wrongLayer == 0U && outside == 0U && outsideTime == 0U && badSpans == 0U;
  if (file.hasLabels) {
    const bool labelled = file.labels.getIndexedSize() == clusters.size();
    std::cout << std::format("  MC labels for {} of {} clusters\n", file.labels.getIndexedSize(), clusters.size());
    ok = ok && labelled;
  }
  std::cout << (ok ? "closure: pass\n" : "closure: FAIL\n");
  return ok ? 0 : 1;
}

/// The spread of residuals [cm]: their count, mean, rms, the core's width,
/// half the 15.9 - 84.1 % range, which a few delta electrons do not move, and
/// the fractions further than 3 and 5 core widths from the median: the tails
/// a fit taking the core as its error meets.
struct Spread {
  std::vector<double> values;

  [[nodiscard]] std::string describe() const
  {
    if (values.empty()) {
      return "      -";
    }
    auto sample = values; // the medians and quantiles reorder it
    const auto [mean, rms] = meanRms(sample);
    const double centre = median(sample);
    const double width = halfWidth68(sample);
    // The normalised median absolute deviation beside it: the width the pulls measure (TrackPulls).
    const double mad = robustSigma(sample);
    return std::format("{:8} {:6.2f} {:6.2f} {:6.2f} {:6.2f} | >3 {:5.2f} % >5 {:5.2f} %", sample.size(), 1e4 * mean, 1e4 * rms, 1e4 * width, 1e4 * mad, shareBeyond(sample, centre, width, 3.), shareBeyond(sample, centre, width, 5.));
  }
};

/// The TRK and FT3: the stream of
/// every barrel layer and every disc converted on its own, held to O2's centre
/// of gravity and L2G matrix, to O2's layer, the active area, the digitiser's
/// frames and the labels; then each signal cluster against its MC hit, the
/// residuals of its centre of gravity per sub-detector (VD, ML/OT, FT3), axis
/// and span, at its layer's measurement depth. Every cluster is converted as
/// the converter device does, by its topology dictionary's entry
/// (--cluster-dictionaries),
/// and held to O2's position of the same entry at the layer's depth, our
/// geometry placed at the dictionaries' depths; the residuals are the
/// dictionary's, taken at those depths.
std::int32_t runTRK(const Options& options)
{
  if (options.clusterDictionaries.empty()) {
    throw std::runtime_error("TRKFT3 needs --cluster-dictionaries");
  }
  using Det = detectors::TRKFT3;
  using Segmentation = o2::trk::SegmentationChip;
  constexpr std::int32_t kLayers = Detector<Det>::nLayers;
  constexpr std::int32_t kBarrelLayers = Detector<Det>::nBarrelLayers;
  constexpr auto kFirstDisc = static_cast<std::uint32_t>(Det::kFirstDiscSensor);
  auto& o2Geometry = *o2::trk::GeometryTGeo::Instance();
  o2Geometry.fillMatrixCache(o2::math_utils::bit2Mask(o2::math_utils::TransformType::L2G));
  auto& ft3Geometry = *o2::ft3::GeometryTGeo::Instance();
  ft3Geometry.fillMatrixCache(o2::math_utils::bit2Mask(o2::math_utils::TransformType::L2G));
  // The dictionaries' CCDB snapshots below the directory, as the devices take them.
  const auto load = [&]<typename Dictionary>(std::unique_ptr<Dictionary>& dictionary, const char* path) { dictionary.reset(Dictionary::loadFrom(options.clusterDictionaries + "/" + path + "/snapshot.root")); };
  std::unique_ptr<alice::TrkDictionary> trkDictionary;
  std::unique_ptr<alice::Ft3Dictionary> ft3Dictionary;
  load(trkDictionary, "TRK/Calib/ClusterDictionary");
  load(ft3Dictionary, "FT3/Calib/ClusterDictionary");
  const auto depths = alice::measurementDepthsCM(*trkDictionary, *ft3Dictionary);
  const auto geometry = workflow::makeGeometry<Det>(depths);
  // The digitiser's frames, from its configuration.
  o2::conf::ConfigurableParam::updateFromFile(options.config, "TRKAlmiraParam");
  const auto frames = alice::trkFrameTiming();
  const auto& hbf = o2::raw::HBFUtils::Instance();
  const auto tfFirstOrbit = hbf.getFirstSampledTFIR().orbit;
  const double durationNS = static_cast<double>(hbf.getNOrbitsPerTF()) * o2::constants::lhc::LHCOrbitNS;

  std::unique_ptr<TFile> trkFile;
  std::unique_ptr<TFile> ft3File;
  auto& trkTree = clusterTree(options.clusters, trkFile);
  auto& ft3Tree = clusterTree(options.ft3Clusters, ft3File);
  study::HitFile hits(options.hits, study::Chips::kTRK, options.ft3Hits);
  ChipCrossings crossings(hits);

  Deviation exact;
  Deviation narrow;
  std::uint32_t total = 0;
  std::uint32_t wrongLayer = 0;
  std::uint32_t outside = 0;
  std::uint32_t outsideTime = 0;
  std::uint32_t badFrames = 0;
  std::uint32_t unlabelled = 0;
  std::uint32_t signal = 0;
  std::uint32_t noHit = 0;
  // Every signal cluster with its particle's hit on its chip: the cluster's
  // unrolled position, the hit's two ends unrolled (across, along, depth),
  // its sub-detector and its spans.
  struct Match {
    std::int32_t layer = 0;
    std::int32_t subDet = 0;
    std::int32_t rowSpan = 0;
    std::int32_t colSpan = 0;
    Vec2D cluster{};
    std::array<Vec3D, 2> ends{};
  };
  std::vector<Match> matches;
  std::cout << "TRKFT3 layer | clusters | frames: records' length, configured length@first start\n";
  // One layer's stream: TRK's barrel layer, or FT3's disc after them.
  const auto checkLayer = [&]<typename ClusterType>(std::int32_t layer, const Alice3Stream<ClusterType>& stream) {
    constexpr bool kDisc = std::is_same_v<ClusterType, o2::trkft3::FT3Cluster>;
    const auto& [compact, patterns, rofs, labels] = stream;
    const auto local = [&]() {
      if constexpr (kDisc) {
        return alice::ft3LocalClusters(compact, patterns, *ft3Dictionary);
      } else {
        return alice::trkLocalClusters(compact, patterns, *trkDictionary);
      }
    }();
    const auto spacing = alice::readoutFrames(rofs);
    badFrames += spacing.lengthBC != frames[static_cast<std::uint32_t>(layer)].lengthBC ? 1U : 0U;
    const auto clusters = alice::toClusters(local, rofs, spacing, tfFirstOrbit, 0.);
    unlabelled += labels.getIndexedSize() == clusters.size() ? 0U : 1U;
    std::cout << std::format("{:9} | {:8} | {:3} BC, {}@{}\n", layer, clusters.size(), spacing.lengthBC, frames[static_cast<std::uint32_t>(layer)].lengthBC, frames[static_cast<std::uint32_t>(layer)].firstStartBC);

    std::size_t offset = 0;
    for (std::uint32_t i = 0; i < clusters.size(); ++i, ++total) {
      const auto& cluster = clusters[i];
      const auto& o2Cluster = compact[i];
      const auto* pattern = patterns.data() + offset;
      const std::size_t bytes = 2U + ((static_cast<std::size_t>(pattern[0]) * pattern[1] + 7U) / 8U);
      offset += bytes;
      const auto chip = static_cast<std::int32_t>(kDisc ? cluster.chipID - kFirstDisc : cluster.chipID); // O2's
      const auto& l2g = kDisc ? ft3Geometry.getMatrixL2G(chip) : o2Geometry.getMatrixL2G(chip);

      // O2's position: its dictionary entry's at the layer's depth, curved on
      // the VD, through its matrix.
      const auto o2Local = [&]() {
        if constexpr (kDisc) {
          return ft3Dictionary->getClusterCoordinates(o2Cluster, pattern);
        } else {
          return trkDictionary->getClusterCoordinates(o2Cluster, pattern);
        }
      }();
      const auto o2Double = l2g(o2::math_utils::Point3D<double>{o2Local.X(), o2Local.Y(), o2Local.Z()});
      const auto& spec = geometry->specOf(cluster.chipID);
      double frame[3];
      spec.unrolledToFrame(static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal), geometry->measurementDepth(geometry->sensor(cluster.chipID).layer), frame);
      double global[3];
      geometry->toGlobal(cluster.chipID, frame, global);
      exact.add(largestDifference(global[0], global[1], global[2], o2Double), total);
      // Float: what O2's tracker loads, and what our producer ships.
      const auto o2Float = l2g * o2Local;
      const auto point = gridPoint<Det>(*geometry, cluster.chipID, static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal));
      narrow.add(largestDifference(point.x, point.y, point.z, o2Float), total);

      const auto ourLayer = static_cast<std::int32_t>(geometry->sensor(cluster.chipID).layer);
      const std::int32_t o2Layer = kDisc ? kBarrelLayers + ft3Geometry.getLayer(chip) : o2Geometry.getLayerTRK(chip);
      wrongLayer += ourLayer != layer || ourLayer != o2Layer ? 1U : 0U;
      // The active area: the double sensor spec's rectangular bounds on the
      // unrolled coordinates (a curved VD sensor's too).
      outside += tools::contains(spec, static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal)) ? 0U : 1U;
      outsideTime += boxCentreNS(cluster) < durationNS ? 0U : 1U;

      // The residual to the MC hit of its first signal label, its
      // particle's crossing of the chip, in the unrolled frame.
      const auto* label = firstSignalLabel(labels, i);
      if (label == nullptr) {
        continue;
      }
      ++signal;
      Match match{
        .layer = layer,
        .subDet = o2Cluster.subDetID,
        .rowSpan = pattern[0],
        .colSpan = pattern[1],
        .cluster = {static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal)},
      };
      const auto ends = nearestCrossing(crossings.of(label->getEventID(), label->getTrackID(), cluster.chipID), geometry->sensor(cluster.chipID), spec, match.cluster);
      if (!ends) {
        ++noHit;
        continue;
      }
      match.ends = *ends;
      matches.push_back(match);
    }
  };
  for (std::int32_t layer = 0; layer < kLayers; ++layer) {
    if (layer < kBarrelLayers) {
      checkLayer(layer, readStream<o2::trkft3::TRKCluster>(trkTree, "TRK", layer));
    } else {
      checkLayer(layer, readStream<o2::trkft3::FT3Cluster>(ft3Tree, "FT3", layer - kBarrelLayers));
    }
  }

  std::cout << std::format(
                 "TRKFT3: {} clusters; double position: worst {:.3g} cm (cluster {}), tolerance {:.0e}; float position: worst {:.3g} cm "
                 "(cluster {}), tolerance {:.0e}\n",
                 total, exact.worst, exact.at, kDoubleTolerance, narrow.worst, narrow.at, kFloatTolerance)
            << std::format(
                 "  wrong layer {}, outside the active area {}, outside the timeframe {}, layers with other frames than configured {}, "
                 "layers whose labels do not match {}\n",
                 wrongLayer, outside, outsideTime, badFrames, unlabelled)
            << std::format("  signal clusters {}, without their particle's hit on the chip {}\n", signal, noHit);

  // The residuals, cluster minus the particle's crossing of the plane at
  // its layer's measurement depth -- the dictionaries', the converter's
  // (the hit's ends interpolated) [um], by sub-detector, axis and span, with
  // the tails a fit taking the core as its error meets. Every signal cluster
  // counts, at the matrix's edge and the pieces of a split crossing too
  // (where O2's CheckTopologyDictionary.C leaves them out).
  constexpr std::size_t kSubDets = 3;
  const std::array<const char*, kSubDets> subDets{"VD", "ML/OT", "FT3"};
  const std::array<Vec2D, kSubDets> pitches{{{static_cast<double>(Segmentation::PitchRowVD), static_cast<double>(Segmentation::PitchColVD)}, {static_cast<double>(Segmentation::PitchRowMLOT), static_cast<double>(Segmentation::PitchColMLOT)}, {static_cast<double>(Segmentation::PitchRowMLOT), static_cast<double>(Segmentation::PitchColMLOT)}}};
  std::cout << "  each layer's measurement depth, the dictionaries' (our unrolled z) [um]:";
  for (std::int32_t layer = 0; layer < kLayers; ++layer) {
    std::cout << std::format(" {}:{:.1f}", layer, 1e4 * geometry->measurementDepth(static_cast<LayerID>(layer)));
  }
  std::cout << '\n';

  const std::array<const char*, 2> axes{"across (rows)", "along (columns)"};
  constexpr std::size_t kSpans = 7; // 1-5, 6+; 0 every span
  std::array<std::array<std::array<Spread, kSpans>, 2>, kSubDets> residuals{};
  for (const auto& match : matches) {
    const auto subDet = static_cast<std::uint32_t>(match.subDet);
    const auto residual = residualAt(match.cluster, match.ends, geometry->measurementDepth(static_cast<LayerID>(match.layer)));
    const std::array<std::int32_t, 2> spans{match.rowSpan, match.colSpan};
    for (std::uint32_t axis = 0; axis < 2; ++axis) {
      residuals[subDet][axis][0].values.push_back(residual[axis]);
      residuals[subDet][axis][static_cast<std::uint32_t>(std::min(spans[axis], 6))].values.push_back(residual[axis]);
    }
  }
  std::cout << "  residuals at each layer's measurement depth [um]: clusters, mean, rms, core (half the 68 % range), 1.4826 MAD\n";
  for (std::uint32_t subDet = 0; subDet < kSubDets; ++subDet) {
    for (std::uint32_t axis = 0; axis < 2; ++axis) {
      const double pitch = 1e4 * pitches[subDet][axis];
      std::cout << std::format("  {} {}: pitch {:.1f}, pitch/sqrt(12) {:.2f}, pitch/2 {:.2f}\n", subDets[subDet], axes[axis], pitch, pitch / std::sqrt(12.), 0.5 * pitch) << std::format("    every span {}\n", residuals[subDet][axis][0].describe());
      for (std::uint32_t span = 1; span < kSpans; ++span) {
        std::cout << std::format("    span {}{} {}\n", span, span + 1 == kSpans ? "+" : " ", residuals[subDet][axis][span].describe());
      }
    }
  }

  const bool ok = exact.worst <= kDoubleTolerance && narrow.worst <= kFloatTolerance && wrongLayer == 0U && outside == 0U && outsideTime == 0U && badFrames == 0U && unlabelled == 0U;
  std::cout << (ok ? "closure: pass\n" : "closure: FAIL\n");
  return ok ? 0 : 1;
}

/// ITS3: the ITS's checks, our tiles' positions held to O2's at each
/// cluster's own depth (O2 puts a common topology's and a group's at
/// different depths, our converter every one at its layer's), the float
/// position the producer ships against O2's across and along the beam; then
/// each signal tile cluster against its particle's MC hit on the tile, the
/// residuals at a scan of depths, by O2's topology class, to read which depth
/// the clusters are measured at.
std::int32_t runITS3(const Options& options)
{
  using Det = detectors::ITS3;
  auto& o2Geometry = *o2::its::GeometryTGeo::Instance();
  o2Geometry.fillMatrixCache(o2::math_utils::bit2Mask(o2::math_utils::TransformType::L2G));
  std::array<double, Detector<Det>::nLayers> depths{};
  for (std::uint32_t layer = 0; layer < detectors::mosaix::kNominalRadius.size(); ++layer) {
    depths[layer] = detectors::mosaix::measurementDepth(static_cast<std::int32_t>(layer));
  }
  const auto geometry = workflow::makeGeometry<Det>(depths);
  const alice::ITS3Tiles tiles(o2Geometry);
  const std::unique_ptr<o2::its3::TopologyDictionary> dictionary{o2::its3::TopologyDictionary::loadFrom(options.dictionary)};
  if (!dictionary) {
    throw std::runtime_error("cannot read the ITS3 topology dictionary " + options.dictionary);
  }
  const auto file = readClusters(options.clusters, "ITS");
  const auto local = alice::its3LocalClusters(file.clusters, file.patterns, *dictionary, tiles);
  const auto frames = alice::readoutFrames(file.rofs);
  const auto& hbf = o2::raw::HBFUtils::Instance();
  const auto tfFirstOrbit = hbf.getFirstSampledTFIR().orbit;
  const auto clusters = alice::toClusters(local, file.rofs, frames, tfFirstOrbit, 0.);
  const double durationNS = static_cast<double>(hbf.getNOrbitsPerTF()) * o2::constants::lhc::LHCOrbitNS;
  study::HitFile hits(options.hits, study::Chips::kITS3);
  ChipCrossings crossings(hits);

  // O2's local positions, decoded again in step with the patterns.
  std::vector<o2::math_utils::Point3D<double>> o2Local;
  std::vector<std::uint8_t> common; // a common topology's, which O2 puts at the response depth
  o2Local.reserve(file.clusters.size());
  {
    const gsl::span<const std::uint8_t> stream{file.patterns.data(), file.patterns.size()};
    auto pattern = stream.begin();
    for (const auto& cluster : file.clusters) {
      double sigma2X = 0.;
      double sigma2Z = 0.;
      o2Local.push_back(o2::its3::ioutils::extractClusterData<decltype(pattern), double>(cluster, pattern, dictionary.get(), sigma2X, sigma2Z));
      const auto id = cluster.getPatternID();
      const bool tile = o2::its3::constants::detID::isDetITS3(static_cast<std::int32_t>(cluster.getSensorID()));
      common.push_back(id != o2::itsmft::CompCluster::InvalidPatternID && !dictionary->isGroup(id, tile) ? 1U : 0U);
    }
  }

  Deviation exact;
  Deviation narrow;
  std::uint32_t wrongLayer = 0;
  std::uint32_t outside = 0;
  std::uint32_t outsideTime = 0;
  std::uint32_t badSpans = 0;
  std::uint32_t badErrors = 0;
  std::uint32_t defaultErrors = 0; // the dictionary's entry without errors, O2's default taken
  std::uint32_t signal = 0;
  std::uint32_t noHit = 0;
  std::array<std::uint32_t, 2> tileClusters{}; // by class: group or invalid, common
  std::array<std::uint32_t, 2> offDepth{};     // O2's depth more than 0.1 um from the layer's, by class
  std::vector<std::uint32_t> perLayer(static_cast<std::size_t>(Detector<Det>::nLayers), 0U);
  struct Match {
    bool common = false;
    Vec2D cluster{};
    std::array<Vec3D, 2> ends{};
  };
  std::vector<Match> matches;
  for (std::uint32_t i = 0; i < clusters.size(); ++i) {
    const auto& cluster = clusters[i];
    const auto chip = static_cast<std::int32_t>(cluster.chipID);
    const auto& l2g = o2Geometry.getMatrixL2G(chip);
    const auto& spec = geometry->specOf(cluster.chipID);
    const auto layer = geometry->sensor(cluster.chipID).layer;
    const bool tile = spec.curved();
    const auto& p = o2Local[i];
    const auto o2Double = l2g(p);

    // Double: ours at O2's own depth of the cluster, the unrolled z of its point.
    const double depth = tile ? alice::tileUnrolled(tiles, cluster.chipID, p.X(), p.Y(), p.Z())[2] : 0.;
    double frame[3];
    spec.unrolledToFrame(static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal), depth, frame);
    double global[3];
    geometry->toGlobal(cluster.chipID, frame, global);
    exact.add(largestDifference(global[0], global[1], global[2], o2Double), i);

    // Float: what O2's tracker loads, and what our producer ships at the
    // layer's depth; on a tile across (the arc at our point's radius) and along.
    const auto o2Float = l2g * o2::math_utils::Point3D<float>{static_cast<float>(p.X()), static_cast<float>(p.Y()), static_cast<float>(p.Z())};
    const auto point = gridPoint<Det>(*geometry, cluster.chipID, static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal));
    if (tile) {
      const double radius = std::hypot(static_cast<double>(point.x), static_cast<double>(point.y));
      const double across = radius * std::abs(toPMPiOf(std::atan2(static_cast<double>(point.y), static_cast<double>(point.x)) - std::atan2(static_cast<double>(o2Float.Y()), static_cast<double>(o2Float.X()))));
      narrow.add(std::max(across, std::abs(static_cast<double>(point.z - o2Float.Z()))), i);
      const auto kind = static_cast<std::uint32_t>(common[i]);
      ++tileClusters[kind];
      offDepth[kind] += std::abs(depth - geometry->measurementDepth(layer)) > 1e-5 ? 1U : 0U;
    } else {
      narrow.add(largestDifference(point.x, point.y, point.z, o2Float), i);
    }
    wrongLayer += static_cast<std::int32_t>(layer) != o2Geometry.getLayer(chip) ? 1U : 0U;
    outside += tools::contains(spec, static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal)) ? 0U : 1U;
    outsideTime += boxCentreNS(cluster) < durationNS ? 0U : 1U;
    const auto rows = static_cast<std::uint32_t>(cluster.rowSpan);
    const auto columns = static_cast<std::uint32_t>(cluster.colSpan);
    badSpans += spansHold(rows, columns, local[i].nPixels) ? 0U : 1U;
    badErrors += cluster.sigmaXLocal > 0.F && cluster.sigmaYLocal > 0.F ? 0U : 1U;
    if (const auto id = file.clusters[i].getPatternID(); id != o2::itsmft::CompCluster::InvalidPatternID && (!(dictionary->getErr2X(id, tile) > 0.F) || !(dictionary->getErr2Z(id, tile) > 0.F))) {
      ++defaultErrors;
    }
    ++perLayer[layer];

    // The tile's signal clusters against their particle's crossing of the tile.
    const auto* label = tile ? firstSignalLabel(file.labels, i) : nullptr;
    if (label == nullptr) {
      continue;
    }
    ++signal;
    Match match{.common = common[i] != 0U, .cluster = {static_cast<double>(cluster.xLocal), static_cast<double>(cluster.yLocal)}};
    const auto ends = nearestCrossing(crossings.of(label->getEventID(), label->getTrackID(), cluster.chipID), geometry->sensor(cluster.chipID), spec, match.cluster);
    if (!ends) {
      ++noHit;
      continue;
    }
    match.ends = *ends;
    matches.push_back(match);
  }

  std::cout << std::format("{}: {} clusters in {} readout frames of {} BC, first TF orbit {}\n  per layer:", Det::name, clusters.size(), file.rofs.size(), frames.lengthBC, tfFirstOrbit);
  for (std::uint32_t layer = 0; layer < perLayer.size(); ++layer) {
    std::cout << std::format(" {}:{}", layer, perLayer[layer]);
  }
  std::cout << std::format("\n  double position (at O2's depth): worst {:.3g} cm (cluster {}), tolerance {:.0e}\n", exact.worst, exact.at, kDoubleTolerance)
            << std::format("  float position (tiles across and along): worst {:.3g} cm (cluster {}), tolerance {:.0e}\n", narrow.worst, narrow.at, kFloatTolerance)
            << std::format("  wrong layer {}, outside the active area {}, outside the timeframe {}, spans that cannot hold their pixels {}, errors not positive {}\n", wrongLayer, outside, outsideTime, badSpans, badErrors)
            << std::format("  clusters whose dictionary entry has no errors (O2's default taken) {}\n", defaultErrors)
            << std::format("  tile clusters: common topologies {} ({} off the layer's depth), groups and invalid IDs {} ({} off it)\n", tileClusters[1], offDepth[1], tileClusters[0], offDepth[0])
            << std::format("  tile signal clusters {}, without their particle's hit on the tile {}\n", signal, noHit);
  std::cout << "  each layer's measurement depth (our unrolled z) [um]:";
  for (std::int32_t layer = 0; layer < Detector<Det>::nLayers; ++layer) {
    std::cout << std::format(" {}:{:.1f}", layer, 1e4 * geometry->measurementDepth(static_cast<LayerID>(layer)));
  }
  std::cout << "\n  tile residuals to the MC hit at depths from the inner surface [um]: clusters, mean, rms, core (half the 68 % range), 1.4826 MAD\n";
  for (const double depthUM : {0., 11.25, 22.5, 30., 38., 45.}) {
    const double at = depthUM * 1e-4;
    for (const bool commonClass : {true, false}) {
      std::array<Spread, 2> spread{};
      for (const auto& match : matches) {
        if (match.common != commonClass) {
          continue;
        }
        const auto residual = residualAt(match.cluster, match.ends, at);
        spread[0].values.push_back(residual[0]);
        spread[1].values.push_back(residual[1]);
      }
      std::cout << std::format("    {:5.2f} um {:6} across {}\n", depthUM, commonClass ? "common" : "group", spread[0].describe()) << std::format("    {:5.2f} um {:6} along  {}\n", depthUM, commonClass ? "common" : "group", spread[1].describe());
    }
  }
  bool ok = exact.worst <= kDoubleTolerance && narrow.worst <= kFloatTolerance && wrongLayer == 0U && outside == 0U && outsideTime == 0U && badSpans == 0U && badErrors == 0U;
  if (file.hasLabels) {
    std::cout << std::format("  MC labels for {} of {} clusters\n", file.labels.getIndexedSize(), clusters.size());
    ok = ok && file.labels.getIndexedSize() == clusters.size();
  }
  std::cout << (ok ? "closure: pass\n" : "closure: FAIL\n");
  return ok ? 0 : 1;
}

std::int32_t run(std::int32_t argc, char** argv)
{
  Options options;
  bpo::options_description description("Convert one timeframe of O2's ITS, ITS3, MFT or TRKFT3 clusters and hold the result to O2");
  description.add_options()                                                                                                                                   //
    ("help,h", "this message")                                                                                                                                //
    ("detector,d", bpo::value(&options.detector)->default_value("ITS"), "ITS, ITS3, MFT or TRKFT3")                                                           //
    ("clusters,c", bpo::value(&options.clusters)->default_value(""), "cluster file; o2clus_its.root, mftclusters.root or o2clus_trk.root if empty")           //
    ("dictionary", bpo::value(&options.dictionary)->default_value(""), "ITS, ITS3, MFT: topology dictionary (a CCDB snapshot)")                               //
    ("hits", bpo::value(&options.hits)->default_value("sgn_HitsTRK.root"), "TRKFT3, ITS3: the MC hits the residuals are taken to")                            //
    ("ft3-clusters", bpo::value(&options.ft3Clusters)->default_value("o2clus_ft3.root"), "TRKFT3: FT3's cluster file, the discs'")                            //
    ("ft3-hits", bpo::value(&options.ft3Hits)->default_value("sgn_HitsFT3.root"), "TRKFT3: FT3's MC hits")                                                    //
    ("cluster-dictionaries", bpo::value(&options.clusterDictionaries)->default_value(""), "TRKFT3: the topology dictionaries' snapshot directory (required)") //
    ("geometry,g", bpo::value(&options.geometry)->default_value("o2sim_geometry-aligned.root"), "o2sim geometry")                                             //
    ("config", bpo::value(&options.config)->default_value("o2simdigitizerworkflow_configuration.ini"), "the digitiser's configuration, for HBFUtils (and the TRK's frames)");
  bpo::variables_map vm;
  if (const auto exit = parseCommandLine(argc, argv, description, vm)) {
    return *exit;
  }

  o2::conf::ConfigurableParam::updateFromFile(options.config, "HBFUtils");
  o2::base::GeometryManager::loadGeometry(options.geometry);
  if (options.detector == "TRKFT3") {
    if (options.clusters.empty()) {
      options.clusters = "o2clus_trk.root";
    }
    return runTRK(options);
  }
  if (options.dictionary.empty()) {
    throw std::runtime_error("the ITS, ITS3 and the MFT need --dictionary");
  }
  if (options.detector == "ITS3") {
    if (options.clusters.empty()) {
      options.clusters = "o2clus_its.root";
    }
    return runITS3(options);
  }
  if (options.detector == "ITS") {
    if (options.clusters.empty()) {
      options.clusters = "o2clus_its.root";
    }
    return runFor<detectors::ITS>(options, *o2::its::GeometryTGeo::Instance(), "ITS");
  }
  if (options.detector == "MFT") {
    if (options.clusters.empty()) {
      options.clusters = "mftclusters.root";
    }
    return runFor<detectors::MFT>(options, *o2::mft::GeometryTGeo::Instance(), "MFT");
  }
  std::cerr << "unknown detector '" << options.detector << "'\n";
  return 1;
}

} // namespace
} // namespace o2::gtrk::study

int main(int argc, char** argv)
{
  return o2::gtrk::runTool(argc, argv, o2::gtrk::study::run);
}

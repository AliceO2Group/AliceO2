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

#include <algorithm>
#include <cmath>
#include <map>
#include <sstream>
#include <unordered_map>

#include <Eigen/Dense>

#include "DataFormatsGlobalTracking/RecoContainer.h"
#include "DataFormatsITSMFT/TopologyDictionary.h"
#include "DataFormatsMFT/TrackMFT.h"
#include "Framework/Logger.h"
#include "ITSMFTBase/SegmentationAlpide.h"
#include "MFTBase/GeometryTGeo.h"
#include "O2Align/DetectorMFT.h"
#include "O2Align/FwdTrackFit.h"
#include "O2Align/Params.h"
#include "O2Align/SensorMFT.h"

namespace o2::align
{

// MFT -> halves -> half-disks -> ladders -> chips, the chip label being the chip (sensor) ID of the clusters. The ladders are
// named by their geometry ID, as in the alignable entries (o2::mft::Detector::addAlignableVolumes).
Volume::Ptr DetectorMFT::buildHierarchy(Volume::SensorMapping& sensorMap)
{
  uint32_t gLbl{0};
  const uint32_t det = mDetIdx;
  auto geom = o2::mft::GeometryTGeo::Instance();
  auto root = std::make_unique<Volume>(geom->composeSymNameMFT(), gLbl++, det, false);
  std::unordered_map<std::string, Volume*> sym2vol;
  auto getVolume = [&](Volume* parent, const std::string& symName) {
    auto& vol = sym2vol[symName];
    if (!vol) {
      vol = parent->addChild(symName.c_str(), gLbl++, det, false);
    }
    return vol;
  };
  const int nChips = geom->getNumberOfChips();
  mSensors.assign(nChips, nullptr);
  for (int ich = 0; ich < nChips; ++ich) {
    int half = 0, disk = 0, ladder = 0, chip = 0;
    if (!geom->getSensorID(ich, half, disk, ladder, chip)) {
      LOGP(fatal, "Cannot decode MFT chip {}", ich);
    }
    const int ladderID = geom->getLadderID(disk, ladder);
    auto* volHalf = getVolume(root.get(), geom->composeSymNameHalf(half));
    auto* volDisk = getVolume(volHalf, geom->composeSymNameDisk(half, disk));
    auto* volLadder = getVolume(volDisk, geom->composeSymNameLadder(half, disk, ladderID));
    const Label lbl(det, ich, true);
    auto* sensor = volLadder->addChild<SensorMFT>(geom->composeSymNameChip(half, disk, ladderID, chip), lbl);
    sensor->setSensorId(ich);
    sensorMap[lbl] = sensor;
    mSensors[ich] = sensor;
  }
  return root;
}

// Point of a compact cluster in the forward tracking frame: X = global z, (Y, Z) = global (x, y). The dictionary errors are
// along the local rows (x) and columns (z) of the chip, rotated to the global frame with the (pre-aligned) L2G of the sensor.
// pattIt must be at the pattern of this cluster in the pattern stream (if it has one there) and is advanced past it.
template <typename PattIt>
FrameInfoExt DetectorMFT::makeClusterPoint(const o2::itsmft::CompClusterExt& cls, PattIt& pattIt) const
{
  const auto& params = Params::Instance();
  const auto sensID = cls.getSensorID();
  const auto pattID = cls.getPatternID();
  o2::math_utils::Point3D<float> locXYZ;
  float sig2Row = o2::itsmft::SegmentationAlpide::PitchRow * o2::itsmft::SegmentationAlpide::PitchRow / 12.f;
  float sig2Col = o2::itsmft::SegmentationAlpide::PitchCol * o2::itsmft::SegmentationAlpide::PitchCol / 12.f;
  if (pattID != o2::itsmft::CompCluster::InvalidPatternID) {
    sig2Row = mDict->getErr2X(pattID);
    sig2Col = mDict->getErr2Z(pattID);
    if (!mDict->isGroup(pattID)) {
      locXYZ = mDict->getClusterCoordinates(cls);
    } else {
      o2::itsmft::ClusterPattern patt(pattIt);
      locXYZ = mDict->getClusterCoordinates(cls, patt);
    }
  } else {
    o2::itsmft::ClusterPattern patt(pattIt);
    locXYZ = mDict->getClusterCoordinates(cls, patt, false);
  }
  FrameInfoExt pointInfo;
  if (sensID >= static_cast<int>(mSensors.size()) || !mSensors[sensID]) {
    return pointInfo; // invalid
  }
  const auto& l2g = mSensors[sensID]->getMatrixL2G();
  const double loc[3] = {locXYZ.X(), locXYZ.Y(), locXYZ.Z()};
  double glo[3];
  l2g.LocalToMaster(loc, glo);
  Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> rot(l2g.GetRotationMatrix());
  const Eigen::Matrix3d covGlo = rot * Eigen::Vector3d(sig2Row, 0., sig2Col).asDiagonal() * rot.transpose();
  pointInfo.detIdx = mDetIdx;
  pointInfo.lr = o2::mft::GeometryTGeo::Instance()->getLayer(sensID);
  pointInfo.label = Label(mDetIdx, sensID, true);
  pointInfo.x = static_cast<float>(glo[2]);
  pointInfo.alpha = 0.f;
  pointInfo.cluster = o2::BaseCluster<float>(sensID, glo[2], glo[0], glo[1],
                                             covGlo(0, 0) + (params.extraClsErrXMFT * params.extraClsErrXMFT),
                                             covGlo(1, 1) + (params.extraClsErrYMFT * params.extraClsErrYMFT),
                                             covGlo(0, 1));
  return pointInfo;
}

void DetectorMFT::prepareData(o2::globaltracking::RecoContainer* recoData)
{
  if (!mDict) {
    LOGP(fatal, "MFT topology dictionary is not set");
  }
  const int nLayers = recoData->getMFTPerLayer() ? o2::itsmft::MaxMFTClusLayers : 1;
  mPointsInfo.init(nLayers);
  size_t nClusters = 0;
  for (int lr = 0; lr < nLayers; ++lr) {
    nClusters += recoData->getMFTClusters(lr).size();
  }
  auto& points = mPointsInfo.getClusters();
  points.reserve(nClusters);
  for (int lr = 0; lr < nLayers; ++lr) {
    mPointsInfo.beginLayer(lr);
    const auto clusters = recoData->getMFTClusters(lr);
    const auto patterns = recoData->getMFTClustersPatterns(lr);
    auto pattIt = patterns.begin();
    for (const auto& cls : clusters) {
      points.emplace_back(makeClusterPoint(cls, pattIt));
    }
  }
  mPointsInfo.finalize();
}

bool DetectorMFT::prepareFwdTrack(o2::globaltracking::RecoContainer* recoData, GTrackID gid, FwdTrack& resTrack) const
{
  const auto& params = Params::Instance();
  const auto& trkMFT = recoData->getMFTTrack(gid);
  const int nCl = trkMFT.getNumberOfPoints();
  if (nCl < params.minMFTClsTrack) {
    return false;
  }
  const auto clRefs = recoData->getMFTTracksClusterRefs();
  resTrack.info.clear();
  resTrack.info.emplace_back(); // the slot of the eventual vertex point, invalid
  for (int icl = 0; icl < nCl; ++icl) {
    const auto& frame = mPointsInfo[clRefs[trkMFT.getExternalClusterIndexOffset() + icl]];
    if (frame.isValid()) {
      resTrack.info.push_back(frame);
    }
  }
  if (static_cast<int>(resTrack.info.size()) - 1 < params.minMFTClsTrack) {
    return false;
  }
  // from the IP outward
  std::stable_sort(resTrack.info.begin() + 1, resTrack.info.end(), [](const auto& a, const auto& b) { return std::abs(a.x) < std::abs(b.x); });
  resTrack.gid = gid;
  resTrack.inputPar = trkMFT; // the parameters at the innermost cluster
  resTrack.track = trkMFT;
  return true;
}

std::string DetectorMFT::reportDOFSummary() const
{
  if (mTopVolume == nullptr) {
    return {};
  }
  struct Counts {
    int nRB{0}, nCal{0}, nTot{0};
    void add(const Volume* v)
    {
      ++nTot;
      nRB += v->getRigidBody() && v->getRigidBody()->nFreeDOFs() > 0;
      nCal += v->getCalib() && v->getCalib()->nFreeDOFs() > 0;
    }
  };
  std::ostringstream oss;
  Counts top, halves;
  top.add(mTopVolume);
  std::map<int, std::array<Counts, 3>> byDisk; // per disk: half-disks, ladders, sensors
  mTopVolume->forEachChild([&](const Volume* half) {
    halves.add(half);
    int disk = 0;
    half->forEachChild([&](const Volume* halfDisk) {
      auto& c = byDisk[disk++];
      c[0].add(halfDisk);
      halfDisk->forEachChild([&](const Volume* ladder) {
        c[1].add(ladder);
        ladder->forEachChild([&](const Volume* chip) { c[2].add(chip); });
      });
    });
  });
  auto fmt = [](const Counts& c) { return std::to_string(c.nRB) + '/' + std::to_string(c.nCal) + '/' + std::to_string(c.nTot); };
  oss << "MFT: " << fmt(top) << ", halves: " << fmt(halves) << '\n';
  for (const auto& [disk, c] : byDisk) {
    oss << "Disk " << disk << ": half-disks: " << fmt(c[0]) << ", ladders: " << fmt(c[1]) << ", sensors: " << fmt(c[2]) << '\n';
  }
  return oss.str();
}

} // namespace o2::align

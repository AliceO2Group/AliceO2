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

#ifndef O2_ALIGN_DETECTORMFT_H
#define O2_ALIGN_DETECTORMFT_H

#include <array>
#include <string>
#include <vector>

#include "DataFormatsITSMFT/ClustersPerLayer.h"
#include "DataFormatsITSMFT/CompCluster.h"
#include "O2Align/AlignmentTypes.h"
#include "O2Align/Detector.h"
#include "O2Align/Volume.h"

namespace o2::itsmft
{
class TopologyDictionary;
}

namespace o2::align
{
struct FwdTrack;

/// The MFT: hierarchy MFT -> half -> half-disk -> ladder -> chip (SensorMFT). Its tracks are standalone forward tracks,
/// never PV contributors and never combined with the barrel ones: they are prepared by prepareFwdTrack in the forward
/// track model (FwdTrack), with the points in the forward tracking frame of SensorMFT, and processed by a dedicated path of
/// the alignment, see doc/MFT.md. The barrel interface prepareTrack provides nothing.
class DetectorMFT final : public Detector
{
 public:
  DetectorMFT() : Detector(DetMFT) {}

  void prepareData(o2::globaltracking::RecoContainer* recoData) final;
  bool prepareTrack(o2::globaltracking::RecoContainer* /*recoData*/, const GlobalIDSet& /*ids*/, Track& /*resTrack*/) final { return false; }

  /// set the input of the MFT track gid in resTrack: the parameters of the reconstruction, the info[0] slot prebooked for
  /// the vertex point and the points of its clusters, from the IP outward. False if it has less than Params::minMFTClsTrack
  /// usable clusters.
  bool prepareFwdTrack(o2::globaltracking::RecoContainer* recoData, GTrackID gid, FwdTrack& resTrack) const;

  void setTopologyDictionary(const o2::itsmft::TopologyDictionary* dict)
  {
    if (dict) {
      mDict = dict;
    }
  }

  std::string reportDOFSummary() const final;

 protected:
  Volume::Ptr buildHierarchy(Volume::SensorMapping& sensorMap) final;

 private:
  template <typename PattIt>
  FrameInfoExt makeClusterPoint(const o2::itsmft::CompClusterExt& cls, PattIt& pattIt) const;

  const o2::itsmft::TopologyDictionary* mDict{nullptr};
  std::vector<Volume*> mSensors;                          // chip volumes, indexed by the chip (sensor) ID
  o2::itsmft::ClustersPerLayer<FrameInfoExt> mPointsInfo; // point per MFT cluster of the TF, in the forward tracking frame, by composed cluster ID
};

} // namespace o2::align

#endif

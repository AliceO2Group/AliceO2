# Copyright 2019-2020 CERN and copyright holders of ALICE O2.
# See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
# All rights not expressly granted are reserved.
#
# This software is distributed under the terms of the GNU General Public
# License v3 (GPL Version 3), copied verbatim in the file "COPYING".
#
# In applying this license CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization
# or submit itself to any jurisdiction.

# The device test library's own kernels (gtrk_add_kernel, GTrkKernels.cmake):
# those of the device library's list it runs are marked TEST there.

set(GTRK_KERNEL_GROUP test)
gtrk_add_kernel(FlagIndices_AllElements "forEach" BODY "algorithms::FlagIndices<test_detail::AllElements>" HEADERS DeviceTestBodies.cuh ElementBodies.cuh)
gtrk_add_kernel(FlagIndices_ListedSynthetic "forEach" BODY "algorithms::FlagIndices<test_detail::ListedSynthetic>" HEADERS DeviceTestBodies.cuh ElementBodies.cuh)
gtrk_add_kernel(FlagIndices_SelectByMask "forEach" BODY "algorithms::FlagIndices<test_detail::SelectByMask>" HEADERS DeviceTestBodies.cuh ElementBodies.cuh)
gtrk_add_kernel(FlagIndices_TestPairsFlatSynthetic "forEach" BODY "algorithms::FlagIndices<flat::detail::TestPairs<test_detail::FlatSynthetic>>" HEADERS FlatBodies.cuh DeviceTestBodies.cuh ElementBodies.cuh)
gtrk_add_kernel(CountElements_FlatSynthetic "forEach" BODY "flat::detail::CountElements<test_detail::FlatSynthetic>" HEADERS FlatBodies.cuh DeviceTestBodies.cuh)
gtrk_add_kernel(EmitPairs_Tracklet_FlatSynthetic "forEach" BODY "flat::detail::EmitPairs<TrackletT, test_detail::FlatSynthetic>" HEADERS GenericTracking/Tracking/Tracklet.h FlatBodies.cuh DeviceTestBodies.cuh)
gtrk_add_kernel(FillElements_FlatSynthetic "forEach<flat::detail::fillLanes<test_detail::FlatSynthetic>()>" BODY "flat::detail::FillElements<test_detail::FlatSynthetic>" HEADERS FlatBodies.cuh DeviceTestBodies.cuh)
gtrk_add_kernel(GenerateElements_Tracklet_syntheticCountGeneratorsyntheticCount "forEach" BODY "stage_detail::GenerateElements<TrackletT, synthetic::CountGenerator<synthetic::Count>>" HEADERS GenericTracking/Tracking/Tracklet.h StageBodies.cuh SyntheticStage.h)
gtrk_add_kernel(GenerateListed_Tracklet_syntheticCountGeneratorsyntheticCount "forEach" BODY "stage_detail::GenerateListed<TrackletT, synthetic::CountGenerator<synthetic::Count>>" HEADERS GenericTracking/Tracking/Tracklet.h StageBodies.cuh SyntheticStage.h)
gtrk_add_kernel(PlaceRecords_Tracklet "forEach" BODY "stage_detail::PlaceRecords<TrackletT>" HEADERS GenericTracking/Tracking/Tracklet.h StageBodies.cuh)
gtrk_add_kernel(ChainStep "forEach" BODY "test_detail::ChainStep" HEADERS DeviceTestBodies.cuh)
gtrk_add_kernel(CountAtLevel "forEach" BODY "test_detail::CountAtLevel" HEADERS DeviceTestBodies.cuh)
gtrk_add_kernel(LaneGroupBody_L16 "forEach<16U>" BODY "test_detail::LaneGroupBody" HEADERS DeviceTestBodies.cuh)
gtrk_add_kernel(LaneGroupBody_L2 "forEach<2U>" BODY "test_detail::LaneGroupBody" HEADERS DeviceTestBodies.cuh)
gtrk_add_kernel(LaneGroupBody_L32 "forEach<32U>" BODY "test_detail::LaneGroupBody" HEADERS DeviceTestBodies.cuh)
gtrk_add_kernel(LaneGroupBody_L4 "forEach<4U>" BODY "test_detail::LaneGroupBody" HEADERS DeviceTestBodies.cuh)
gtrk_add_kernel(LaneGroupBody_L64 "forEach<64U>" BODY "test_detail::LaneGroupBody" HEADERS DeviceTestBodies.cuh IF "GPUCA_WARP_SIZE == 64")
gtrk_add_kernel(LaneGroupBody_L8 "forEach<8U>" BODY "test_detail::LaneGroupBody" HEADERS DeviceTestBodies.cuh)
gtrk_add_kernel(PropagateProbe "forEach" BODY "test_detail::PropagateProbe" HEADERS DeviceTestBodies.cuh)
gtrk_add_kernel(TrigRows "forEach" BODY "test_detail::TrigRows" HEADERS DeviceTestBodies.cuh)

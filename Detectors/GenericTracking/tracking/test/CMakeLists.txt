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

# The toy layouts, the oracles and the fixtures live beside the tests. The host
# tracker of ToyBarrel8 is a library, which the tests that include
# ToyBarrel8Fixture.h link, the device's and the study's too; without debug
# information, which costs compile time.
if(BUILD_TESTING)
  add_library(GTrkToyBarrel8Tracker STATIC ToyBarrel8Tracker.cxx)
  add_library(O2::GTrkToyBarrel8Tracker ALIAS GTrkToyBarrel8Tracker)
  target_link_libraries(GTrkToyBarrel8Tracker PUBLIC O2::GTrkTracking)
  target_compile_options(GTrkToyBarrel8Tracker PRIVATE $<$<CONFIG:RelWithDebInfo>:-g0>)
endif()

function(gtrk_tracking_test name source)
  o2_add_test(${name} SOURCES ${source} COMPONENT_NAME generic-tracking
              PUBLIC_LINK_LIBRARIES O2::GTrkTracking ${ARGN}
              LABELS generic-tracking TARGETVARNAME target)
  if(target)
    # the study's header-only helpers (digests, the point-only stage functions):
    # these tests build without the upgrades too
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../study/include)
  endif()
endfunction()

gtrk_tracking_test(math-utils testMathUtils.cxx)
gtrk_tracking_test(placed-layouts testPlacedLayouts.cxx)
gtrk_tracking_test(tracking-surface testTrackingSurface.cxx)
gtrk_tracking_test(timeframe testTimeFrame.cxx)
gtrk_tracking_test(timeframe-scratch testTimeFrameScratch.cxx)
gtrk_tracking_test(stage-output testStageOutput.cxx)
gtrk_tracking_test(track-store testTrackStore.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(device-arena testDeviceArena.cxx)
gtrk_tracking_test(profile testProfile.cxx)
gtrk_tracking_test(tracklet-stage testTrackletStage.cxx)
gtrk_tracking_test(tracklet-continuations testTrackletContinuations.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(tracklet-sort testTrackletSort.cxx)
gtrk_tracking_test(triplet-fit testTripletFit.cxx)
gtrk_tracking_test(seed-cuts testSeedCuts.cxx)
gtrk_tracking_test(triplet-stage testTripletStage.cxx)
gtrk_tracking_test(tracklet-paths testTrackletPaths.cxx)
gtrk_tracking_test(triplet-end-index testTripletEndIndex.cxx)
gtrk_tracking_test(host-algorithms testHostAlgorithms.cxx)
gtrk_tracking_test(neighbour-stage testNeighbourStage.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(roads testRoads.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(road-fit testRoadFit.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(track-selection testTrackSelection.cxx)
gtrk_tracking_test(iterations testIterations.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(tracker testTracker.cxx)
gtrk_tracking_test(seeding-vertex-stage testSeedingVertexStage.cxx)
gtrk_tracking_test(seeding-vertex-pass testSeedingVertexPass.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(measurement-grid testMeasurementGrid.cxx)
gtrk_tracking_test(layer-links testLayerLinks.cxx)
gtrk_tracking_test(iteration testIteration.cxx)
gtrk_tracking_test(measurement-update testMeasurementUpdate.cxx)
gtrk_tracking_test(propagator testPropagator.cxx)
gtrk_tracking_test(propagation-precision testPropagationPrecision.cxx)
gtrk_tracking_test(covariance-transport testCovarianceTransport.cxx)
gtrk_tracking_test(kf-track-fitter testKFTrackFitter.cxx O2::ReconstructionDataFormats)
gtrk_tracking_test(bethe-heitler testBetheHeitler.cxx)
gtrk_tracking_test(gsf-track-fitter testGSFTrackFitter.cxx)
# The coverage of sampled losses is half the module's time: a test of its own
# on the same executable, and the module's test without it.
if(TARGET O2test-generic-tracking-gsf-track-fitter)
  file(RELATIVE_PATH gsfTest ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testGSFTrackFitter.cxx)
  set_property(TEST ${gsfTest} PROPERTY ENVIRONMENT "BOOST_TEST_RUN_FILTERS=!TheMixtureCoversSampledLosses")
  add_test(NAME ${gsfTest}:TheMixtureCoversSampledLosses
           COMMAND O2test-generic-tracking-gsf-track-fitter --run_test=TheMixtureCoversSampledLosses)
  set_property(TEST ${gsfTest}:TheMixtureCoversSampledLosses PROPERTY LABELS generic-tracking)
endif()
gtrk_tracking_test(hypothesis-refit testHypothesisRefit.cxx O2::ReconstructionDataFormats)
gtrk_tracking_test(track-time testTrackTime.cxx O2::ReconstructionDataFormats)
gtrk_tracking_test(fit-truth testFitTruth.cxx)
gtrk_tracking_test(link-material testLinkMaterial.cxx)
gtrk_tracking_test(passive-scattering testPassiveScattering.cxx)
gtrk_tracking_test(displaced-pair testDisplacedPair.cxx)
gtrk_tracking_test(follow testFollow.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(cluster-judge testClusterJudge.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(track-selection-model testTrackSelectionModel.cxx)
gtrk_tracking_test(inactive-layers testInactiveLayers.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(track-join testTrackJoin.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(looper-tag testLooperTag.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(inactive-match testInactiveMatch.cxx O2::GTrkToyBarrel8Tracker)
gtrk_tracking_test(shape-shares testShapeShares.cxx O2::GTrkToyBarrel8Tracker)


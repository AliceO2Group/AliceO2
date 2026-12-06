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

# The tracking tests' toy layouts, materials and fixtures, and the study's
# header-only helpers: these tests build without the upgrades too.
function(gtrk_vertexing_test name source)
  o2_add_test(${name} SOURCES ${source} COMPONENT_NAME generic-tracking
              PUBLIC_LINK_LIBRARIES O2::GTrkVertexing ${ARGN}
              LABELS generic-tracking TARGETVARNAME target)
  if(target)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../tracking/test ${CMAKE_CURRENT_SOURCE_DIR}/../../study/include)
  endif()
endfunction()

gtrk_vertexing_test(primary-vertex testPrimaryVertex.cxx O2::ReconstructionDataFormats)
gtrk_vertexing_test(decay-vertex-fit testDecayVertexFit.cxx)
gtrk_vertexing_test(primary-vertexing testPrimaryVertexing.cxx)

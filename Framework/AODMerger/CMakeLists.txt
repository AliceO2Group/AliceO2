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

o2_add_executable(merger
                  COMPONENT_NAME aod
                  SOURCES src/aodMerger.cxx
                  PUBLIC_LINK_LIBRARIES  ROOT::Core ROOT::Net
                  TARGETVARNAME mergerTarget)

o2_add_executable(thinner
                  COMPONENT_NAME aod
                  SOURCES src/aodThinner.cxx
                  PUBLIC_LINK_LIBRARIES  ROOT::Core ROOT::Net)

o2_add_executable(strainer
                  COMPONENT_NAME aod
                  SOURCES src/aodStrainer.cxx
                  PUBLIC_LINK_LIBRARIES  ROOT::Core ROOT::Net)

o2_add_executable(validator
                  COMPONENT_NAME aod
                  SOURCES src/aodValidator.cxx
                  PUBLIC_LINK_LIBRARIES  ROOT::Core ROOT::Net ROOT::Tree)

o2_add_test(Merger
            SOURCES test/test_AODMerger.cxx
            COMPONENT_NAME aod
            LABELS framework
            PUBLIC_LINK_LIBRARIES ROOT::Core ROOT::RIO ROOT::Tree
            COMMAND_LINE_ARGS $<TARGET_FILE:${mergerTarget}>)

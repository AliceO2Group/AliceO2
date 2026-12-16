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

o2_add_library(RICHSimulation
               SOURCES src/RICHRing.cxx
                       src/Detector.cxx
                       src/Digitizer.cxx
                       src/ElectronicsResponse.cxx
               PUBLIC_LINK_LIBRARIES O2::RICHBase
                                     O2::ITSMFTSimulation
                                     O2::DataFormatsRICH
                                     O2::SimulationDataFormat)

o2_target_root_dictionary(RICHSimulation
                          HEADERS include/RICHSimulation/Detector.h
                                  include/RICHSimulation/RICHRing.h)

o2_add_executable(rich-digitize
                  SOURCES src/digitizeRICH.cxx
                  PUBLIC_LINK_LIBRARIES O2::RICHSimulation O2::RICHBase
                                        O2::DataFormatsRICH O2::SimulationDataFormat
                                        O2::ITSMFTSimulation ROOT::Geom ROOT::Tree ROOT::Hist ROOT::RIO ROOT::Graf)
# Independent auxiliary MC reference-track digitizer (does not read RCHHit).
o2_add_executable(rich-track-digitize
                  SOURCES src/digitizeRICHTracks.cxx
                  PUBLIC_LINK_LIBRARIES O2::SimulationDataFormat O2::ITSMFTSimulation O2::CommonUtils
                                        ROOT::Geom ROOT::Tree ROOT::Hist ROOT::RIO ROOT::Physics ROOT::EG)

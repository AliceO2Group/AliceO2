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

o2_add_library(RICHReconstruction
               SOURCES src/CherenkovReconstruction.cxx
               PUBLIC_LINK_LIBRARIES O2::DataFormatsRICH)

o2_add_executable(rich-clusterize
                  SOURCES src/clusterizeRICH.cxx
                  PUBLIC_LINK_LIBRARIES O2::RICHReconstruction O2::DataFormatsRICH O2::SimulationDataFormat
                                        O2::CommonUtils ROOT::Tree ROOT::RIO ROOT::Hist)

o2_add_executable(rich-reconstruct-aerogel
                  SOURCES src/reconstructRICHAerogel.cxx
                  PUBLIC_LINK_LIBRARIES O2::RICHReconstruction O2::RICHBase
                                        O2::DataFormatsRICH O2::SimulationDataFormat O2::CommonUtils
                                        ROOT::Geom ROOT::Tree ROOT::RIO ROOT::Hist ROOT::Physics)

o2_add_executable(rich-reco-debug
                  SOURCES src/debugRICHReconstruction.cxx
                  PUBLIC_LINK_LIBRARIES O2::RICHReconstruction ROOT::Tree ROOT::RIO ROOT::Hist
                                        ROOT::Graf ROOT::Gpad)

o2_add_executable(rich-reconstruct-gas
                  SOURCES src/reconstructRICHGas.cxx
                  PUBLIC_LINK_LIBRARIES O2::RICHReconstruction O2::RICHBase
                                        O2::DataFormatsRICH O2::SimulationDataFormat O2::CommonUtils
                                        ROOT::Geom ROOT::Tree ROOT::RIO ROOT::Hist ROOT::Physics)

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

o2_add_library(CPVReconstruction
               SOURCES src/Clusterer.cxx
                       src/FullCluster.cxx
                       src/RawDecoder.cxx
                       src/RawReaderMemory.cxx
                       src/CTFCoder.cxx
                       src/CTFCoderPipeline.cxx
                       src/CTFHelper.cxx
               PUBLIC_LINK_LIBRARIES O2::CPVBase
                                     O2::DataFormatsCPV
                                     O2::DetectorsRaw
                                     AliceO2::InfoLogger
                                     O2::rANS
                                     Microsoft.GSL::GSL)

o2_target_root_dictionary(CPVReconstruction
                          HEADERS include/CPVReconstruction/Clusterer.h
                                  include/CPVReconstruction/FullCluster.h
                                  include/CPVReconstruction/RawReaderMemory.h
                                  include/CPVReconstruction/RawDecoder.h)

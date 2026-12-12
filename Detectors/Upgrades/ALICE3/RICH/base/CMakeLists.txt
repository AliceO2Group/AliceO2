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

o2_add_library(RICHBase
               SOURCES src/GeometryTGeo.cxx
                       src/RICHBaseParam.cxx
                       src/Segmentation.cxx
                       src/DigitizationGeometry.cxx
               PUBLIC_LINK_LIBRARIES O2::DetectorsBase ROOT::Geom)

o2_target_root_dictionary(RICHBase
               HEADERS include/RICHBase/GeometryTGeo.h
                       include/RICHBase/RICHBaseParam.h)

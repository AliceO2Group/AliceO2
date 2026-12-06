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

# The vertexing, on the tracking's tracks: the primary vertex finder and fit,
# the decays' fits and the secondary vertexing, and the algorithms the
# vertexer devices run (PrimaryVertexing.h, SecondaryVertexing.h). Header code
# but for the primary vertex finder; the secondary vertexing fitter's device
# code (GPU/cuda) is compiled by the GPU layer's backend libraries. TBB stays
# behind the tracking's Parallel.h.
o2_add_library(GTrkVertexing
               SOURCES src/PrimaryVertex.cxx
               PUBLIC_LINK_LIBRARIES O2::GTrkTracking
               TARGETVARNAME targetName)

gtrk_install_headers(${targetName})

add_subdirectory(test)

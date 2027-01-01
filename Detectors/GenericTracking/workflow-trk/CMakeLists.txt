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

# ALICE 3's TRK and FT3 workflow: their sensors, clusters and conditions, the
# converter, the measurement producer, the tracking device and the vertexers;
# TRKFT3 alone and TRKFT3TOF, with the IOTOF's layers: a unit per device and
# layout, generated from src/<device>.cxx.in.
set(trackerUnits)
foreach(device Tracker PrimaryVertexer SecondaryVertexer)
  foreach(LAYOUT TRKFT3 TRKFT3TOF)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/${device}${LAYOUT}.cxx")
    configure_file(src/${device}.cxx.in "${source}" @ONLY)
    list(APPEND trackerUnits "${source}")
  endforeach()
endforeach()
o2_add_library(GTrkWorkflowTRK
               SOURCES src/TRK.cxx src/TRKTOF.cxx ${trackerUnits}
               PUBLIC_LINK_LIBRARIES O2::GTrkWorkflow O2::DataFormatsTRKFT3 O2::TRKReconstruction O2::TRKBase O2::DataFormatsIOTOF O2::IOTOFBase O2::IOTOFReconstruction
               PRIVATE_LINK_LIBRARIES O2::FT3Base O2::Field O2::SimulationDataFormat O2::CommonConstants ROOT::Geom
               TARGETVARNAME targetName)

# The tracking devices' and the vertexers' units compile the vertexers' fits
# (GTRK_TRACKER_OPTIONS).
set_source_files_properties(${trackerUnits} PROPERTIES COMPILE_OPTIONS "${GTRK_TRACKER_OPTIONS}")

gtrk_install_headers(${targetName})

o2_add_executable(trk-reco-workflow
                  SOURCES src/gtrk-trk-reco-workflow.cxx
                  COMPONENT_NAME gtrk
                  PUBLIC_LINK_LIBRARIES O2::GTrkWorkflowTRK O2::DetectorsRaw O2::TRKWorkflow O2::IOTOFWorkflow)

add_subdirectory(test)

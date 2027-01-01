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

# The tracking: the track model, the stages, the tracker, the seeding vertexer
# and the MC truth rule of a track's particle (TrackLabel.h),
# header code compiled into whichever target includes it, but for the host's
# tracker, which has one unit per layout here, generated from src/Tracker.cxx.in.
# The compiled part is host only; TBB stays private behind Parallel.h.
set(trackerLayouts ITS MFT)
if(ENABLE_UPGRADES)
  list(APPEND trackerLayouts ITS3 TRKFT3 TRKFT3TOF)
endif()
set(trackerUnits)
foreach(LAYOUT IN LISTS trackerLayouts)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/Tracker${LAYOUT}.cxx")
  configure_file(src/Tracker.cxx.in "${source}" @ONLY)
  list(APPEND trackerUnits "${source}")
endforeach()
o2_add_library(GTrkTracking
               SOURCES src/Parallel.cxx
                       src/Profile.cxx
                       src/TrackSelectionModel.cxx
                       src/WorkCounters.cxx
                       src/GPU/DeviceArena.cxx
                       src/GPU/DeviceStream.cxx
                       ${trackerUnits}
               PUBLIC_LINK_LIBRARIES O2::GTrkBase O2::GPUCommon O2::CommonConstants O2::MathUtils O2::DetectorsBase O2::SimulationDataFormat
               PRIVATE_LINK_LIBRARIES TBB::tbb O2::ML onnxruntime::onnxruntime
               TARGETVARNAME targetName)
set_source_files_properties(${trackerUnits} PROPERTIES COMPILE_OPTIONS "${GTRK_TRACKER_OPTIONS}")

# The library calls its own functions, not the first copy of theirs in the
# process: a program that includes the headers holds copies of the inline
# functions and the templates, compiled with its own options, and would lend
# them to the tracker. Functions only: the data of the headers (the placed
# layers) stays one per process.
if(NOT APPLE)
  target_link_options(${targetName} PRIVATE "LINKER:-Bsymbolic-functions")
endif()

# The work counters (Tracking/WorkCounters.h) count only where this is on: a
# tree of its own for the studies, since a count touches the hot loops. Public,
# so that every unit that instantiates the tracking counts alike.
option(GTRK_WORK_COUNTERS "Count the work inside the generic tracking's stages" OFF)
if(GTRK_WORK_COUNTERS)
  target_compile_definitions(${targetName} PUBLIC GTRK_WORK_COUNTERS)
endif()

gtrk_install_headers(${targetName})

add_subdirectory(test)

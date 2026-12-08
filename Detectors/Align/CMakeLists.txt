# Copyright 2019-2026 CERN and copyright holders of ALICE O2.
# See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
# All rights not expressly granted are reserved.
#
# This software is distributed under the terms of the GNU General Public
# License v3 (GPL Version 3), copied verbatim in the file "COPYING".
#
# In applying this license CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization
# or submit itself to any jurisdiction.

find_package(Mille CONFIG REQUIRED)
if(NOT TARGET Mille::Mille2)
  # Mille provides only the non-namespaced target Mille2; O2 requires namespaced ones
  add_library(Mille::Mille2 INTERFACE IMPORTED)
  target_link_libraries(Mille::Mille2 INTERFACE Mille2)
endif()

o2_add_library(Align
               SOURCES src/DOFSet.cxx
                       src/Volume.cxx
                       src/Constraint.cxx
                       src/Params.cxx
                       src/AlignGeomUtils.cxx
                       src/Detector.cxx
                       src/DetectorPVT.cxx
                       src/DetectorITS.cxx
                       src/DetectorTPC.cxx
                       src/DetectorTRD.cxx
                       src/DetectorTOF.cxx
                       src/DetectorMFT.cxx
                       src/SensorITS.cxx
                       src/SensorTPC.cxx
                       src/SensorTRD.cxx
                       src/SensorTOF.cxx
                       src/SensorMFT.cxx
                       src/FwdTrackFit.cxx
                       src/MisalignmentUtils.cxx
                       src/AlignmentTypes.cxx
                       src/TimeSlotsSet.cxx
                       src/WeakModes.cxx
                       src/ProcessingStats.cxx
                       src/AlignmentSpec.cxx
                       src/AlignmentSpecFwd.cxx
               PUBLIC_LINK_LIBRARIES O2::MathUtils
                                     O2::Steer
                                     O2::ITSBase
                                     O2::MFTBase
                                     O2::DataFormatsMFT
                                     O2::ITSMFTSimulation
                                     $<$<BOOL:${ENABLE_UPGRADES}>:O2::ITS3Reconstruction>
                                     O2::TRDBase
                                     O2::TOFBase
                                     O2::GPUTracking
                                     O2::TPCCalibration
                                     O2::Framework
                                     O2::GlobalTrackingWorkflowReaders
                                     O2::GlobalTrackingWorkflowHelpers
                                     O2::DataFormatsGlobalTracking
                                     O2::DetectorsVertexing
                                     nlohmann_json::nlohmann_json
                                     GBL::GBL
                                     Eigen3::Eigen
                                     Mille::Mille2
               TARGETVARNAME targetName)

if(OpenMP_CXX_FOUND)
  target_compile_definitions(${targetName} PRIVATE WITH_OPENMP)
  target_link_libraries(${targetName} PRIVATE OpenMP::OpenMP_CXX)
endif()

o2_target_root_dictionary(Align
                          HEADERS include/O2Align/Label.h
                                  include/O2Align/Params.h
                                  include/O2Align/DOFSet.h
                                  include/O2Align/Volume.h
                                  include/O2Align/Constraint.h
                                  include/O2Align/AlignmentTypes.h
                                  include/O2Align/AlignmentDbg.h
                                  include/O2Align/TimeSlotsSet.h
                                  include/O2Align/ProcessingStats.h
                          LINKDEF src/O2AlignLinkDef.h)

o2_add_executable(alignment-workflow
                  COMPONENT_NAME barrel
                  SOURCES src/alignment-workflow.cxx
                  PUBLIC_LINK_LIBRARIES O2::Align
                                        O2::TPCWorkflow
                                        ROOT::XMLIO)

# stand-alone replay of Mille binaries with a pede solution (no O2/ROOT dependency), see doc/MilleReplay.md
find_package(Threads REQUIRED)
o2_add_executable(mille-replay
                  COMPONENT_NAME barrel
                  SOURCES src/milleReplay.cxx
                  PUBLIC_LINK_LIBRARIES Threads::Threads
                  TARGETVARNAME milleReplayTarget)
target_compile_options(${milleReplayTarget} PRIVATE -O2)

# the ROOT macros are only checked to load; scripts/ is installed below
o2_add_test_root_macro(scripts/algDump.C
                       PUBLIC_LINK_LIBRARIES O2::CommonUtils O2::DataFormatsTRD O2::DetectorsBase O2::DetectorsCommonDataFormats O2::ITSMFTBase O2::ITSMFTReconstruction O2::TOFBase O2::TRDBase
                       LABELS align)

o2_add_test_root_macro(scripts/CreateTimeSlots.C
                       PUBLIC_LINK_LIBRARIES O2::CCDB O2::CommonConstants O2::CommonDataFormat O2::DataFormatsParameters O2::Framework
                       LABELS align)

o2_add_test_root_macro(scripts/drawHBShift.C
                       LABELS align)

o2_add_test_root_macro(scripts/drawLocalFrames.C
                       PUBLIC_LINK_LIBRARIES O2::Align O2::DetectorsBase O2::Framework O2::ITSBase
                       LABELS align)

o2_add_test_root_macro(scripts/drawWeakModes.C
                       LABELS align)

o2_add_test_root_macro(scripts/getSagitta.C
                       LABELS align)

o2_add_test_root_macro(scripts/MFTResid.C
                       PUBLIC_LINK_LIBRARIES O2::Align O2::CommonUtils O2::DetectorsBase O2::GlobalTrackingStudy O2::MFTBase
                       LABELS align)

o2_add_test_root_macro(scripts/printAlignableVolumes.C
                       LABELS align)

o2_add_test_root_macro(scripts/skimCosmExt.C
                       PUBLIC_LINK_LIBRARIES O2::CommonDataFormat O2::DataFormatsGlobalTracking
                       LABELS align)

o2_add_test_root_macro(scripts/TRDTOFResid.C
                       PUBLIC_LINK_LIBRARIES O2::Align O2::CommonUtils O2::DetectorsBase O2::GlobalTrackingStudy O2::TOFBase O2::TRDBase
                       LABELS align)

o2_add_test_root_macro(varia/drawChipResidualMaps.C
                       PUBLIC_LINK_LIBRARIES O2::CCDB O2::DetectorsBase O2::GlobalTrackingStudy O2::ITSBase O2::ITSMFTReconstruction
                       LABELS align)

o2_add_test_root_macro(varia/drawITSAlignableVolumes.C
                       PUBLIC_LINK_LIBRARIES O2::DetectorsBase O2::ITSBase
                       LABELS align)

# helper scripts and macros, installed to share/Detectors/Align/scripts, keeping the executable bits of the scripts
# (o2_data_file installs the directory without the source permissions)
install(DIRECTORY scripts DESTINATION ${CMAKE_INSTALL_DATADIR}/Detectors/Align USE_SOURCE_PERMISSIONS)
file(COPY scripts DESTINATION ${CMAKE_BINARY_DIR}/stage/${CMAKE_INSTALL_DATADIR}/Detectors/Align)

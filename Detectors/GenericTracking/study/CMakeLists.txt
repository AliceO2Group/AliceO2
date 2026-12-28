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

# What measures or checks the tracking: the bench and its analyses, the replay
# format of the dumps, the study workflow's sink and its QA, the MC vertex
# reader, the checks of the material LUT, the clusters and the hits. Built
# with the upgrades (the bench, the hits and the replay format name the TRK).
# The library, the sink and the benches compile the tracking's stages and fits
# for their studies (GTRK_TRACKER_OPTIONS).
function(gtrk_study_options target)
  target_compile_options(${target} PRIVATE ${GTRK_TRACKER_OPTIONS})
endfunction()

# The layouts the study is built for: the truth studies, the sink and the bench
# have one unit each.
set(studyLayouts ITS ITS3 MFT TRKFT3 TRKFT3TOF)
set(truthStudyUnits)
foreach(LAYOUT IN LISTS studyLayouts)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/TruthStudies${LAYOUT}.cxx")
  configure_file(src/TruthStudies.cxx.in "${source}" @ONLY)
  list(APPEND truthStudyUnits "${source}")
endforeach()

o2_add_library(GTrkStudy
               SOURCES src/Hits.cxx
                       src/Tracks.cxx
                       src/DecayParam.cxx
                       src/MCVertexParam.cxx
                       src/MCVertexReaderSpec.cxx
                       src/ProfileReport.cxx
                       src/TrackComparison.cxx
                       src/TrackPulls.cxx
                       src/TrackingInput.cxx
                       src/TrackingQA.cxx
                       src/RecordWriter.cxx
                       src/StudyChains.cxx
                       ${truthStudyUnits}
               PUBLIC_LINK_LIBRARIES O2::GTrkTools O2::GTrkWorkflowITSMFT O2::GTrkWorkflowTRK O2::GTrkTracking O2::Framework O2::CommonUtils O2::CommonConstants
                                     O2::DetectorsBase O2::SimulationDataFormat O2::ReconstructionDataFormats
               PRIVATE_LINK_LIBRARIES O2::ITSMFTSimulation O2::DataFormatsTRKFT3 O2::DataFormatsITS O2::DataFormatsMFT O2::Steer O2::DetectorsRaw
                                      ROOT::Core ROOT::RIO ROOT::Tree
               TARGETVARNAME targetName)
gtrk_study_options(${targetName})

gtrk_install_headers(${targetName})

# GTRKMCVertex and GTRKDecay, ConfigurableParams: a dictionary for --configKeyValues.
o2_target_root_dictionary(GTrkStudy
                          HEADERS include/GenericTracking/Study/DecayParam.h
                                  include/GenericTracking/Study/MCVertexParam.h
                          LINKDEF src/GTrkStudyLinkDef.h)

# The study workflows' sink, one unit per detector: each instantiates the
# detector's QA. A library of its own: every unit that links GTrkStudy, the
# benches' first of all, would wait for these to compile.
set(sinkObjects)
foreach(detector IN LISTS studyLayouts)
  add_library(gtrk_sink_${detector} OBJECT src/MeasurementSinkSpec.cxx)
  set_property(TARGET gtrk_sink_${detector} PROPERTY POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(gtrk_sink_${detector} PRIVATE GTRK_SINK_DETECTOR=${detector})
  target_link_libraries(gtrk_sink_${detector} PRIVATE O2::GTrkStudy O2::GTrkWorkflowITS3 O2::Steer)
  gtrk_study_options(gtrk_sink_${detector})
  list(APPEND sinkObjects $<TARGET_OBJECTS:gtrk_sink_${detector}>)
endforeach()
o2_add_library(GTrkStudySink
               SOURCES ${sinkObjects}
               PUBLIC_LINK_LIBRARIES O2::GTrkStudy O2::GTrkWorkflowITS3
               PRIVATE_LINK_LIBRARIES O2::Steer)

# The study workflows, one per detector (tools/StudyWorkflow.h): the ITS,
# ITS3 and the MFT from one source, its layout a compile definition.
foreach(detector ITS ITS3 MFT)
  string(TOLOWER ${detector} name)
  o2_add_executable(${name}-study-workflow
                    SOURCES tools/gtrk-itsmft-study-workflow.cxx
                    COMPONENT_NAME gtrk
                    PUBLIC_LINK_LIBRARIES O2::GTrkStudySink O2::DetectorsRaw O2::ITSMFTWorkflow
                    TARGETVARNAME workflowTarget)
  target_compile_definitions(${workflowTarget} PRIVATE GTRK_STUDY_DETECTOR=${detector})
endforeach()
o2_add_executable(trk-study-workflow
                  SOURCES tools/gtrk-trk-study-workflow.cxx
                  COMPONENT_NAME gtrk
                  PUBLIC_LINK_LIBRARIES O2::GTrkStudySink O2::DetectorsRaw O2::TRKWorkflow O2::IOTOFWorkflow)

# One unit per detector's run (TrackBench.h, tools/trackBenchRun.cxx with its
# layout a compile definition), the options and the dispatch in
# trackBench.cxx: the detectors compile in parallel.
set(benchLibraries O2::GTrkStudy O2::GTrkWorkflowITS3 O2::Steer O2::CCDB Boost::program_options)
o2_add_executable(track-bench
                  SOURCES tools/trackBench.cxx
                  COMPONENT_NAME gtrk
                  PUBLIC_LINK_LIBRARIES ${benchLibraries}
                  TARGETVARNAME benchTarget)
gtrk_study_options(${benchTarget})
foreach(detector IN LISTS studyLayouts)
  add_library(gtrk_bench_${detector} OBJECT tools/trackBenchRun.cxx)
  target_compile_definitions(gtrk_bench_${detector} PRIVATE GTRK_BENCH_DETECTOR=${detector})
  target_link_libraries(gtrk_bench_${detector} PRIVATE ${benchLibraries})
  gtrk_study_options(gtrk_bench_${detector})
  target_sources(${benchTarget} PRIVATE $<TARGET_OBJECTS:gtrk_bench_${detector}>)
endforeach()

o2_add_executable(fit-bench
                  SOURCES tools/fitBench.cxx
                  COMPONENT_NAME gtrk
                  PUBLIC_LINK_LIBRARIES O2::GTrkStudy Boost::program_options
                  TARGETVARNAME fitBenchTarget)
gtrk_study_options(${fitBenchTarget})

o2_add_executable(check-matlut
                  SOURCES tools/checkMatLUT.cxx
                  COMPONENT_NAME gtrk
                  PUBLIC_LINK_LIBRARIES O2::GTrkStudy O2::DetectorsBase O2::Steer ROOT::Geom ROOT::RIO ROOT::Tree Boost::program_options)

o2_add_executable(cluster-closure
                  SOURCES tools/clusterClosure.cxx
                  COMPONENT_NAME gtrk
                  PUBLIC_LINK_LIBRARIES O2::GTrkStudy O2::GTrkWorkflowITS3 O2::ITSBase O2::MFTBase O2::DataFormatsITSMFT O2::TRKBase O2::FT3Base
                                        O2::TRKReconstruction O2::ITS3Base O2::ITS3Reconstruction O2::DataFormatsTRKFT3 O2::DetectorsRaw O2::CommonUtils ROOT::RIO ROOT::Tree
                                        Boost::program_options)

o2_add_executable(check-hits
                  SOURCES tools/checkHits.cxx
                  COMPONENT_NAME gtrk
                  PUBLIC_LINK_LIBRARIES O2::GTrkStudy Boost::program_options)

add_subdirectory(test)

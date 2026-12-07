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

if(pythia_FOUND)
  set(pythiaTarget MC::Pythia)
endif()

if(HepMC3_FOUND)
  set(hepmcTarget MC::HepMC3)
endif()

o2_add_library(Generators
               SOURCES src/Generator.cxx
                       src/Trigger.cxx
                       src/TriggerParticle.cxx
                       src/GeneratorTGenerator.cxx
                       src/GeneratorExternalParam.cxx
                       src/GeneratorFromFile.cxx
                       src/GeneratorFromO2KineParam.cxx
                       src/GeneratorFileOrCmd.cxx
                       src/GeneratorFileOrCmdParam.cxx
                       src/PrimaryGenerator.cxx
                       src/PrimaryGeneratorParam.cxx
                       src/TriggerExternalParam.cxx
                       src/TriggerParticleParam.cxx
                       src/BoxGunParam.cxx
                       src/BoxGenerator.cxx
                       src/QEDGenParam.cxx
                       src/GenCosmicsParam.cxx
                       src/GeneratorFactory.cxx
                       src/GeneratorGeantinos.cxx
                       src/GeneratorTParticle.cxx
                       src/GeneratorTParticleParam.cxx
                       src/GeneratorService.cxx
                       src/FlowMapper.cxx
                       src/TPCLoopers.cxx
                       src/TPCLoopersParam.cxx
                       $<$<BOOL:${pythia_FOUND}>:src/GeneratorPythia8.cxx>
                       $<$<BOOL:${pythia_FOUND}>:src/DecayerPythia8.cxx>
                       $<$<BOOL:${pythia_FOUND}>:src/GeneratorPythia8Param.cxx>
                       $<$<BOOL:${pythia_FOUND}>:src/DecayerPythia8Param.cxx>
                       $<$<BOOL:${pythia_FOUND}>:src/EventDecayer.cxx>
                       $<$<BOOL:${pythia_FOUND}>:src/EventDecayerParam.cxx>
                       $<$<BOOL:${HepMC3_FOUND}>:src/GeneratorHepMC.cxx>
                       $<$<BOOL:${HepMC3_FOUND}>:src/GeneratorHepMCParam.cxx>
                       $<$<BOOL:${HepMC3_FOUND}>:src/AODToHepMC.cxx>
                       $<$<AND:$<BOOL:${pythia_FOUND}>,$<BOOL:${HepMC3_FOUND}>>:src/GeneratorHybrid.cxx>
                       $<$<AND:$<BOOL:${pythia_FOUND}>,$<BOOL:${HepMC3_FOUND}>>:src/GeneratorHybridParam.cxx>
               PUBLIC_LINK_LIBRARIES O2::FairRootBase O2::SimConfig O2::CommonUtils O2::DetectorsBase O2::ZDCBase O2::DetectorsRaw
                                     O2::SimulationDataFormat ${pythiaTarget} ${hepmcTarget}
                                     onnxruntime::onnxruntime
               TARGETVARNAME targetName)

if(pythia_FOUND)
  target_compile_definitions(${targetName} PUBLIC GENERATORS_WITH_PYTHIA8)
endif()

if(HepMC3_FOUND)
  target_compile_definitions(${targetName} PUBLIC GENERATORS_WITH_HEPMC3)
endif()

target_compile_definitions(${targetName} PUBLIC GENERATORS_WITH_TPCLOOPERS)

set(headers
    include/Generators/Generator.h
    include/Generators/Trigger.h
    include/Generators/TriggerParticle.h
    include/Generators/GeneratorTGenerator.h
    include/Generators/GeneratorExternalParam.h
    include/Generators/GeneratorFromFile.h
    include/Generators/GeneratorFromO2KineParam.h
    include/Generators/GeneratorFileOrCmd.h
    include/Generators/GeneratorFileOrCmdParam.h
    include/Generators/PrimaryGenerator.h
    include/Generators/PrimaryGeneratorParam.h
    include/Generators/TriggerExternalParam.h
    include/Generators/TriggerParticleParam.h
    include/Generators/BoxGunParam.h
    include/Generators/QEDGenParam.h
    include/Generators/GenCosmicsParam.h
    include/Generators/GeneratorGeantinos.h
    include/Generators/GeneratorTParticle.h
    include/Generators/GeneratorTParticleParam.h
    include/Generators/GeneratorService.h
    include/Generators/BoxGenerator.h
    include/Generators/FlowMapper.h
    )

list(APPEND headers
            include/Generators/TPCLoopers.h
            include/Generators/TPCLoopersParam.h)

if(pythia_FOUND)
  list(APPEND headers
              include/Generators/GeneratorPythia8.h
              include/Generators/DecayerPythia8.h
              include/Generators/GeneratorPythia8Param.h
              include/Generators/DecayerPythia8Param.h
              include/Generators/EventDecayerParam.h
              include/Generators/GeneratorFactory.h)
endif()

if(HepMC3_FOUND)
  list(APPEND headers include/Generators/GeneratorHepMC.h)
  list(APPEND headers include/Generators/GeneratorHepMCParam.h)
endif()

if(pythia_FOUND AND HepMC3_FOUND)
  list(APPEND headers include/Generators/GeneratorHybrid.h)
  list(APPEND headers include/Generators/GeneratorHybridParam.h)
endif()

o2_target_root_dictionary(Generators HEADERS ${headers})

o2_add_test_root_macro(share/external/extgen.C
                       PUBLIC_LINK_LIBRARIES O2::Generators O2::FairRootBase
                       LABELS generators COMPILE_ONLY)

if(doBuildSimulation)
  o2_add_test_root_macro(share/external/QEDLoader.C
                         PUBLIC_LINK_LIBRARIES O2::Generators
                                               O2::SimConfig
                                               LABELS generators)

  o2_add_test_root_macro(share/external/GenCosmicsLoader.C
                         PUBLIC_LINK_LIBRARIES O2::Generators
                                               O2::SimConfig
                                               LABELS generators)

  o2_add_test(GeneratorService NAME test_Generator_test_GeneratorService
              SOURCES test/test_GeneratorService.cxx
              COMPONENT_NAME Generator
              LABELS generator
              PUBLIC_LINK_LIBRARIES O2::Generators)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    o2_add_test(GeneratorFileOrCmd NAME test_Generator_test_GeneratorFileOrCmd
                SOURCES test/test_GeneratorFileOrCmd.cxx
                COMPONENT_NAME Generator
                LABELS generator
                PUBLIC_LINK_LIBRARIES O2::Generators)
  endif()

  if(HepMC3_FOUND)
    o2_add_test(GeneratorHepMCIndexed NAME test_Generator_test_GeneratorHepMCIndexed
                SOURCES test/test_GeneratorHepMCIndexed.cxx
                COMPONENT_NAME Generator
                LABELS generator
                PUBLIC_LINK_LIBRARIES O2::Generators)
  endif()

  if(pythia_FOUND)
    o2_add_test(EventDecayer NAME test_Generator_test_EventDecayer
                SOURCES test/test_EventDecayer.cxx
                COMPONENT_NAME Generator
                ENVIRONMENT O2_ROOT=${CMAKE_BINARY_DIR}/stage
                LABELS generator
                PUBLIC_LINK_LIBRARIES O2::Generators)

    o2_add_test(GeneratorEventDecayer NAME test_Generator_test_GeneratorEventDecayer
                SOURCES test/test_GeneratorEventDecayer.cxx
                COMPONENT_NAME Generator
                ENVIRONMENT O2_ROOT=${CMAKE_BINARY_DIR}/stage
                LABELS generator
                PUBLIC_LINK_LIBRARIES O2::Generators)
  endif()

  # o2_add_test(GeneratorPythia8Param NAME test_Generator_test_GeneratorPythia8Param
  #             SOURCES test/test_GeneratorPythia8Param.cxx
  #             COMPONENT_NAME Generator
  #             LABELS generator
  #             PUBLIC_LINK_LIBRARIES O2::Generators)
endif()

o2_add_test_root_macro(share/external/tgenerator.C
                       PUBLIC_LINK_LIBRARIES O2::Generators
                       LABELS generators)

o2_add_test_root_macro(share/external/trigger_multiplicity.C
                       PUBLIC_LINK_LIBRARIES O2::Generators
                       LABELS generators)

if(pythia_FOUND)
o2_add_test_root_macro(share/external/trigger_mpi.C
                       PUBLIC_LINK_LIBRARIES O2::Generators
                       LABELS generators)

o2_add_test_root_macro(share/egconfig/pythia8_userhooks_charm.C
        PUBLIC_LINK_LIBRARIES O2::Generators
                       LABELS generators)
endif()

o2_add_executable(merge-evtpool
                  COMPONENT_NAME generators
                  SOURCES src/MergeEventPool.cxx
                  PUBLIC_LINK_LIBRARIES O2::CommonUtils
                                        O2::SimulationDataFormat
                                        ROOT::Core
                                        ROOT::RIO
                                        ROOT::Tree
                                        ROOT::Net
                                        Boost::program_options)

o2_data_file(COPY share/external DESTINATION Generators)
o2_data_file(COPY share/egconfig DESTINATION Generators)
o2_data_file(COPY share/TPCLoopers DESTINATION Generators)
o2_data_file(COPY share/pythia8 DESTINATION Generators)

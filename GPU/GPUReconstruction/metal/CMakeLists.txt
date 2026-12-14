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

set(MODULE GPUTrackingMETAL)
enable_language(ASM)

message(STATUS "Building GPUTracking with Metal support")

# convenience variables
if(ALIGPU_BUILD_TYPE STREQUAL "Standalone")
  set(GPUDIR ${CMAKE_SOURCE_DIR}/../)
else()
  set(GPUDIR ${CMAKE_SOURCE_DIR}/GPU)
endif()
set(METAL_SRC ${GPUDIR}/GPUReconstruction/metal/GPUReconstructionMETAL.metal)
set(METAL_BIN ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionMetalCode)

# MSL 4.1 is the first version with a generic address space: earlier versions
# reject an unannotated pointer or `this` outright, which GPUCommonDefAPI.h
# relies on for GPUgeneric() and GPUdDefault().
set(METAL_FLAGS -std=metal4.1 ${GPUCA_METAL_DENORMALS_FLAGS})
if(GPUCA_DETERMINISTIC_MODE GREATER_EQUAL ${GPUCA_DETERMINISTIC_MODE_MAP_NO_FAST_MATH})
  # A string of several flags, which the custom commands below would pass as one
  separate_arguments(GPUCA_METAL_NO_FAST_MATH_FLAGS_LIST UNIX_COMMAND "${GPUCA_METAL_NO_FAST_MATH_FLAGS}")
  set(METAL_FLAGS ${METAL_FLAGS} ${GPUCA_METAL_NO_FAST_MATH_FLAGS_LIST})
endif()
set(METAL_DEFINES "-D$<JOIN:$<TARGET_PROPERTY:O2::GPUTracking,COMPILE_DEFINITIONS>,$<SEMICOLON>-D>"
            "-I$<JOIN:$<FILTER:$<TARGET_PROPERTY:O2::GPUTracking,INCLUDE_DIRECTORIES>,EXCLUDE,^/usr/include/?>,$<SEMICOLON>-I>"
            -I${CMAKE_SOURCE_DIR}/Detectors/TRD/base/src
            -I${CMAKE_SOURCE_DIR}/Detectors/Base/src
            -I${CMAKE_SOURCE_DIR}/DataFormats/Reconstruction/src
)

set(SRCS GPUReconstructionMetal.mm GPUReconstructionMetalKernels.mm)
set(HDRS GPUReconstructionMetal.h GPUReconstructionMetalIncludesHost.h)

if(ALIGPU_BUILD_TYPE STREQUAL "O2")
  o2_add_library(${MODULE}
                 SOURCES ${SRCS}
                 PUBLIC_LINK_LIBRARIES O2::GPUTracking
                 TARGETVARNAME targetName)

  target_link_libraries(${targetName} PUBLIC ${METAL_FRAMEWORKS} "-framework IOKit")

  target_compile_definitions(${targetName} PRIVATE $<TARGET_PROPERTY:O2::GPUTracking,COMPILE_DEFINITIONS>)
  # the compile_defitions are not propagated automatically on purpose (they are
  # declared PRIVATE) so we are not leaking them outside of the GPU**
  # directories
endif()

if(ALIGPU_BUILD_TYPE STREQUAL "Standalone")
  add_library(${MODULE} SHARED ${SRCS})
  target_link_libraries(${MODULE} GPUTracking)
  install(TARGETS ${MODULE})
  set(targetName ${MODULE})
endif()

if(METAL_ENABLED) # BUILD Metal source code for runtime compilation target

  # executes clang to preprocess
  add_custom_command(
      OUTPUT ${METAL_BIN}.metal
      COMMAND xcrun -sdk macosx metal
              -Wno-unused-command-line-argument
              ${METAL_FLAGS}
              ${METAL_DEFINES}
              -MD -MT ${METAL_BIN}.src -MF ${METAL_BIN}.src.d
              -E -P ${METAL_SRC} > ${METAL_BIN}.metal
      DEPENDS ${METAL_SRC}
      DEPFILE ${METAL_BIN}.src.d
      COMMAND_EXPAND_LISTS
      COMMENT "Preparing Metal source file for run time compilation ${METAL_BIN}.metal")

  # Create the ir
  add_custom_command(
      OUTPUT ${METAL_BIN}.ir
      COMMAND xcrun -sdk macosx metal
              -Wno-unused-command-line-argument
              -Wno-c++17-extensions
              -ferror-limit=10000
              ${METAL_FLAGS}
              ${METAL_DEFINES}
              ${METAL_BIN}.metal
              -o ${METAL_BIN}.ir
      DEPENDS ${METAL_BIN}.metal
      COMMAND_EXPAND_LISTS
      COMMENT "Preparing Metal intermediate representation for run time compilation ${METAL_BIN}.ir")

  add_custom_target(metal_preprocessed_code ALL DEPENDS ${METAL_BIN}.metal COMMENT "Needed to inject dependency on its creation")
  add_custom_target(metal_intermediate_representation ALL DEPENDS ${METAL_BIN}.ir COMMENT "Needed to inject dependency on its creation")

  # Pack the compiled library into __DATA,__gpu_resource during final link. This
  # way we do not need to create an intermediate object. Compiling the source at
  # run time is not an option: the driver's compiler service dies on it.
  target_link_options(${targetName}
                      PRIVATE
                      "-Wl,-sectcreate,__DATA,__gpu_resource,${METAL_BIN}.ir")
  # The linker reads the IR, so relink when it changes: otherwise a change to the
  # kernels alone leaves the old code in the library.
  set_property(TARGET ${targetName} APPEND PROPERTY LINK_DEPENDS ${METAL_BIN}.ir)
  add_dependencies(${targetName} metal_preprocessed_code)
  add_dependencies(${targetName} metal_intermediate_representation)
endif()

install(FILES ${HDRS} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/GPU)

target_compile_definitions(${targetName} PRIVATE GPUCA_METAL_BUILD_FLAGS=$<JOIN:${METAL_FLAGS},\ > )

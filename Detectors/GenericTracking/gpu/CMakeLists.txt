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

# The GPU layer, above the tracking and the vertexing: the backends and the
# device products they make (DeviceBackend.h).
#
# GTrkGPU, the host part, with or without a GPU backend: the device context
# (DeviceContext.h), which holds O2's GPU reconstruction, the blocks of its
# pool (GPUChainGenericTracking) and the backend.
o2_add_library(GTrkGPU
               SOURCES src/DeviceContext.cxx
                       src/GPUChainGenericTracking.cxx
               PUBLIC_LINK_LIBRARIES O2::GTrkVertexing
               PRIVATE_LINK_LIBRARIES O2::GPUTracking
               TARGETVARNAME targetName)

gtrk_install_headers(${targetName})

# One shared library per backend, GTrkGPUCUDA and, hipified from the same
# sources, GTrkGPUHIP, each unit whole (no relocatable device code: the
# products' device code is all in their headers), which O2's GPU backend links
# and asks for the backend (GPUReconstruction::GetGenericTrackingRuntime).
# The device code stays with its layer, in tracking/GPU/cuda and
# vertexing/GPU/cuda; the units here instantiate it.

if(NOT CUDA_ENABLED AND NOT HIP_ENABLED)
  return()
endif()

# gtrk_device_library(<name> <CUDA|HIP> <source.cu>...): an O2 library of
# the sources as written for CUDA, hipified for HIP; its target in
# <name>_TARGET.
function(gtrk_device_library name backend)
  if(backend STREQUAL "HIP")
    o2_add_hipified_library(${name} SOURCES ${ARGN} TARGETVARNAME target)
  else()
    o2_add_library(${name} SOURCES ${ARGN} TARGETVARNAME target)
  endif()
  set(${name}_TARGET ${target} PARENT_SCOPE)
endfunction()

# gtrk_device_target(<target> <CUDA|HIP> <SHARED|OBJECT> [<exported symbol pattern>...]):
# a library of device code for one backend. The CUDA runtime is the shared
# one, so every library of a process talks to the same runtime state. A
# shared library exports only its entries.
set(GTRK_DEVICE_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/../tracking/GPU/cuda" "${CMAKE_CURRENT_SOURCE_DIR}/../vertexing/GPU/cuda" CACHE INTERNAL "")
function(gtrk_device_target target backend type)
  # The device headers next to the CUDA sources: a hipified .hip lives in the
  # build tree, so a quoted include does not find them beside it.
  target_include_directories(${target} PRIVATE "${CMAKE_SOURCE_DIR}" ${GTRK_DEVICE_HEADERS})
  string(TOLOWER "${backend}" backend_namespace)
  target_compile_definitions(${target} PRIVATE GTRK_BACKEND_NAMESPACE=${backend_namespace} GTRK_BACKEND_${backend})
  set_target_gpu_arch("${backend}" ${target})
  # The architecture's parameters (GPUCA_WARP_SIZE): GPUDefParametersWrapper.h.
  target_link_libraries(${target} PRIVATE O2::GPUTracking)
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(type STREQUAL "SHARED")
    set(version_script "${CMAKE_CURRENT_BINARY_DIR}/${target}.exports")
    list(JOIN ARGN "; " exported)
    if(exported)
      file(GENERATE OUTPUT "${version_script}" CONTENT "{ global: ${exported}; local: *; };\n")
    else()
      file(GENERATE OUTPUT "${version_script}" CONTENT "{ local: *; };\n")
    endif()
    target_link_options(${target} PRIVATE "LINKER:--version-script=${version_script}")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${version_script}")
  endif()
  if(backend STREQUAL "CUDA")
    set_target_properties(${target} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  else()
    # FindO2GPU compiles HIP with -ffast-math outside the deterministic mode,
    # and that includes -ffinite-math-only: comparisons with an infinite
    # start value or a NaN guard become undefined. Only the finite-math
    # assumption is taken out (CUDA's -use_fast_math makes none).
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fno-finite-math-only>)
    # hipCUB, CUB's interface on rocPRIM, for the scans.
    target_link_libraries(${target} PRIVATE hip::hipcub)
    if(type STREQUAL "SHARED")
      target_link_libraries(${target} PRIVATE hip::host)
    endif()
  endif()
endfunction()

# The device trackers' layouts, each <layout>:<register cap>: the layouts of
# DeviceTrackerLayouts (DeviceBackend.h). One unit per layout, compiled in
# parallel, generated from cuda/DeviceTracker.cu.in into the build tree as
# DeviceTracker<layout>.cu; HIP's hipified from it like the written sources.
#
# The register caps apply to the CUDA units. Fewer registers per thread leave
# more warps resident to hide the memory waits of the fits and the follow;
# each cap is where its unit runs fastest. nvcc applies one cap to every
# architecture a unit is compiled for. HIP has none: there the follow already
# runs at the register file's limit, and a lower one only spills.
set(GTRK_DEVICE_TRACKER_LAYOUTS ITS:96 ITS3:96 MFT:128 TRKFT3:96 TRKFT3TOF:96)
set(gtrk_tracker_sources)
set(gtrk_tracker_caps)
foreach(entry IN LISTS GTRK_DEVICE_TRACKER_LAYOUTS)
  string(REPLACE ":" ";" entry "${entry}")
  list(GET entry 0 LAYOUT)
  list(GET entry 1 cap)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/DeviceTracker${LAYOUT}.cu")
  configure_file(cuda/DeviceTracker.cu.in "${source}" @ONLY)
  list(APPEND gtrk_tracker_sources "${source}")
  list(APPEND gtrk_tracker_caps "${cap}")
endforeach()

# The secondary vertexing's fitters, the layouts of
# DeviceSecondaryVertexFitterLayouts (DeviceBackend.h): per layout one unit of
# its maker, generated from cuda/DeviceSecondaryVertexFitter.cu.in, and one
# unit per decay shape (SecondaryVertexFit.h's kSecondaryFitShapes) of its fit
# kernels, so that they compile in parallel.
set(GTRK_SECONDARY_FIT_LAYOUTS TRKFT3 TRKFT3TOF)
set(GTRK_SECONDARY_FIT_SHAPES Pair:kPairShape Cascade:kCascadeShape ThreeBody:kThreeBodyShape)
set(gtrk_secondary_fit_sources)
foreach(LAYOUT IN LISTS GTRK_SECONDARY_FIT_LAYOUTS)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/DeviceSecondaryVertexFitter${LAYOUT}.cu")
  configure_file(cuda/DeviceSecondaryVertexFitter.cu.in "${source}" @ONLY)
  list(APPEND gtrk_secondary_fit_sources "${source}")
  foreach(entry IN LISTS GTRK_SECONDARY_FIT_SHAPES)
    string(REPLACE ":" ";" entry "${entry}")
    list(GET entry 0 SHAPE)
    list(GET entry 1 CONSTANT)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/DeviceSecondaryVertexFits${LAYOUT}${SHAPE}.cu")
    configure_file(cuda/DeviceSecondaryVertexFits.cu.in "${source}" @ONLY)
    list(APPEND gtrk_secondary_fit_sources "${source}")
  endforeach()
endforeach()

foreach(backend IN ITEMS CUDA HIP)
  if(NOT ${backend}_ENABLED)
    continue()
  endif()
  string(TOLOWER ${backend} lower)
  string(LENGTH ${lower} lower_length)

  gtrk_device_library(GTrkGPU${backend} ${backend} cuda/DeviceBackend.cu ${gtrk_tracker_sources} ${gtrk_secondary_fit_sources})
  set(target ${GTrkGPU${backend}_TARGET})
  target_link_libraries(${target} PUBLIC O2::GTrkGPU)
  if(backend STREQUAL "CUDA" AND NOT GPUCA_DETERMINISTIC_MODE GREATER_EQUAL ${GPUCA_DETERMINISTIC_MODE_MAP_NO_FAST_MATH})
    foreach(source cap IN ZIP_LISTS gtrk_tracker_sources gtrk_tracker_caps)
      set_source_files_properties("${source}" PROPERTIES COMPILE_OPTIONS -maxrregcount=${cap})
    endforeach()
  endif()
  gtrk_device_target(${target} ${backend} SHARED "_ZN2o24gtrk3gpu${lower_length}${lower}11makeRuntimeEi")
endforeach()

add_subdirectory(test)

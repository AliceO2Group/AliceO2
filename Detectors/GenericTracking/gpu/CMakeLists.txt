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

# gtrk_device_target(<target> <CUDA|HIP> [<exported symbol pattern>...]): a
# shared library of device code for one backend, which exports only its entries.
# The CUDA runtime is the shared one, so every library of a process talks to
# the same runtime state.
set(GTRK_DEVICE_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/../tracking/GPU/cuda" "${CMAKE_CURRENT_SOURCE_DIR}/../vertexing/GPU/cuda" CACHE INTERNAL "")
function(gtrk_device_target target backend)
  # The device headers next to the CUDA sources: a hipified .hip lives in the
  # build tree, so a quoted include does not find them beside it.
  target_include_directories(${target} PRIVATE "${CMAKE_SOURCE_DIR}" ${GTRK_DEVICE_HEADERS})
  string(TOLOWER "${backend}" backend_namespace)
  target_compile_definitions(${target} PRIVATE GTRK_BACKEND_NAMESPACE=${backend_namespace} GTRK_BACKEND_${backend})
  set_target_gpu_arch("${backend}" ${target})
  # The architecture's parameters (GPUCA_WARP_SIZE): GPUDefParametersWrapper.h.
  target_link_libraries(${target} PRIVATE O2::GPUTracking)
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set(version_script "${CMAKE_CURRENT_BINARY_DIR}/${target}.exports")
  list(JOIN ARGN "; " exported)
  if(exported)
    file(GENERATE OUTPUT "${version_script}" CONTENT "{ global: ${exported}; local: *; };\n")
  else()
    file(GENERATE OUTPUT "${version_script}" CONTENT "{ local: *; };\n")
  endif()
  target_link_options(${target} PRIVATE "LINKER:--version-script=${version_script}")
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${version_script}")
  # Every device image compressed: fatbinary compresses only large ELF
  # images by default and clang leaves the offload bundle as it is, and a
  # kernel's unit holds a small one.
  if(backend STREQUAL "CUDA")
    set_target_properties(${target} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>)
  else()
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:--offload-compress>)
    # FindO2GPU compiles HIP with -ffast-math outside the deterministic mode,
    # and that includes -ffinite-math-only: comparisons with an infinite
    # start value or a NaN guard become undefined. Only the finite-math
    # assumption is taken out (CUDA's -use_fast_math makes none).
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fno-finite-math-only>)
    # hipCUB, CUB's interface on rocPRIM, for the scans.
    target_link_libraries(${target} PRIVATE hip::hipcub hip::host)
  endif()
endfunction()

# The kernels, each in a unit of its own (GTrkKernels.cmake, kernels.cmake),
# with their launch parameters from KernelParameters.csv.
include(GTrkKernels.cmake)
set(GTRK_KERNEL_UNIT_TEMPLATE "${CMAKE_CURRENT_SOURCE_DIR}/cuda/KernelUnit.cu.in")
gtrk_kernel_parameters("${CMAKE_CURRENT_SOURCE_DIR}/KernelParameters.csv" "${CMAKE_SOURCE_DIR}/GPU/GPUDataTypes/Definitions/Parameters/csv_to_json.sh")

# The device trackers' layouts, those of DeviceTrackerLayouts
# (DeviceBackend.h): per layout one orchestration unit, generated from
# cuda/DeviceTracker.cu.in into the build tree as DeviceTracker<layout>.cu
# (HIP's hipified from it like the written sources). What it compiles itself
# is the library calls' (CUB's) kernels.
set(GTRK_DEVICE_TRACKER_LAYOUTS ITS ITS3 MFT TRKFT3 TRKFT3TOF)
set(gtrk_tracker_sources)
foreach(LAYOUT IN LISTS GTRK_DEVICE_TRACKER_LAYOUTS)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/DeviceTracker${LAYOUT}.cu")
  configure_file(cuda/DeviceTracker.cu.in "${source}" @ONLY)
  list(APPEND gtrk_tracker_sources "${source}")
endforeach()

# The secondary vertexing's fitters, the layouts of
# DeviceSecondaryVertexFitterLayouts (DeviceBackend.h): per layout one unit of
# its maker, generated from cuda/DeviceSecondaryVertexFitter.cu.in.
set(GTRK_SECONDARY_FIT_LAYOUTS TRKFT3 TRKFT3TOF)
set(gtrk_secondary_fit_sources)
foreach(LAYOUT IN LISTS GTRK_SECONDARY_FIT_LAYOUTS)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/DeviceSecondaryVertexFitter${LAYOUT}.cu")
  configure_file(cuda/DeviceSecondaryVertexFitter.cu.in "${source}" @ONLY)
  list(APPEND gtrk_secondary_fit_sources "${source}")
endforeach()

set(GTRK_KERNEL_LIBRARY main)
include(kernels.cmake)

# The kernel units that need several GB in a compile job (GTRK_KERNEL_LARGE in
# kernels.cmake) compile in a job pool of their own, sized as O2's analysis
# pool but for at most 4 GB per job: one job per 4 GB of the machine's memory
# beyond 4 GB. The other units need far less and share the build's jobs.
cmake_host_system_information(RESULT gtrk_memory QUERY TOTAL_PHYSICAL_MEMORY)
math(EXPR gtrk_large_jobs "(${gtrk_memory} - 4096) / 4096")
if(gtrk_large_jobs LESS 1)
  set(gtrk_large_jobs 1)
endif()
set(GTRK_LARGE_COMPILE_POOL ${gtrk_large_jobs} CACHE STRING "How many of GenericTracking's large kernel units compile at once")
set_property(GLOBAL APPEND PROPERTY JOB_POOLS gtrk_large=${GTRK_LARGE_COMPILE_POOL})

# Where a kernel unit's headers are: GenericTracking's, and the few of the rest
# of O2 they include, system headers as for every GenericTracking target
# (../CMakeLists.txt). The library's own units see the directories of all it
# links, which a compiler tries one after the other for every include, for the
# host and for each architecture anew. A unit that includes a header from
# elsewhere does not compile: its directory is added here.
set(GTRK_KERNEL_HEADERS ${GTRK_DEVICE_HEADERS}
                        "${CMAKE_CURRENT_SOURCE_DIR}/../base/include"
                        "${CMAKE_CURRENT_SOURCE_DIR}/../tracking/include"
                        "${CMAKE_CURRENT_SOURCE_DIR}/../vertexing/include")
set(GTRK_KERNEL_SYSTEM_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/../base/External"
                               "${CMAKE_SOURCE_DIR}/Common/Constants/include"
                               "${CMAKE_SOURCE_DIR}/Common/MathUtils/include"
                               "${CMAKE_SOURCE_DIR}/DataFormats/Detectors/TPC/include"
                               "${CMAKE_SOURCE_DIR}/DataFormats/Reconstruction/include"
                               "${CMAKE_SOURCE_DIR}/Detectors/Base/include"
                               "${CMAKE_SOURCE_DIR}/GPU/Common"
                               "${CMAKE_SOURCE_DIR}/GPU/GPUDataTypes/Definitions"
                               "${CMAKE_SOURCE_DIR}/GPU/GPUReconstruction"
                               "${CMAKE_BINARY_DIR}/GPU/include_gpu_onthefly") # the architectures' parameters, written at configure time

# gtrk_kernel_objects(<target> <CUDA|HIP> <library> [<include directory>...]):
# <library>'s kernel units, compiled with <target>'s options and definitions but
# with the include directories above and those given only, and linked into it:
# the object library <target>-kernels, and <target>-large of the large ones, in
# the pool gtrk_large. HIP's units are hipified as o2_add_hipified_library does,
# whose per-source steps cannot be called alone.
function(gtrk_kernel_objects target backend library)
  foreach(kind IN ITEMS kernels large)
    if(kind STREQUAL "large")
      get_property(sources GLOBAL PROPERTY GTRK_KERNEL_SOURCES_${library}_LARGE)
    else()
      get_property(sources GLOBAL PROPERTY GTRK_KERNEL_SOURCES_${library})
    endif()
    if(NOT sources)
      continue()
    endif()
    if(backend STREQUAL "HIP")
      set(hip_sources)
      foreach(source IN LISTS sources)
        get_filename_component(name "${source}" NAME)
        string(REPLACE ".cu" ".hip" name "${name}")
        set(hip_source "${CMAKE_CURRENT_BINARY_DIR}/${name}")
        add_custom_command(OUTPUT "${hip_source}" COMMAND ${hip_HIPIFY_PERL_EXECUTABLE} --quiet-warnings "${source}" > "${hip_source}" DEPENDS "${source}" COMMENT "Hippifying ${name}")
        list(APPEND hip_sources "${hip_source}")
      endforeach()
      set(sources ${hip_sources})
    endif()
    set(objects ${target}-${kind})
    add_library(${objects} OBJECT ${sources})
    target_include_directories(${objects} PRIVATE ${GTRK_KERNEL_HEADERS} ${ARGN})
    target_include_directories(${objects} SYSTEM PRIVATE ${GTRK_KERNEL_SYSTEM_HEADERS})
    foreach(property IN ITEMS COMPILE_DEFINITIONS COMPILE_OPTIONS)
      set_property(TARGET ${objects} PROPERTY ${property} "$<TARGET_PROPERTY:${target},${property}>")
    endforeach()
    set_target_properties(${objects} PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_RUNTIME_LIBRARY Shared)
    if(backend STREQUAL "HIP")
      target_link_libraries(${objects} PRIVATE hip::hipcub roc::rocthrust) # what the kernels' bodies include of them
    endif()
    if(kind STREQUAL "large")
      set_property(TARGET ${objects} PROPERTY JOB_POOL_COMPILE gtrk_large)
    endif()
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:${objects}>)
  endforeach()
endfunction()

# gtrk_kernel_units_test(<name> <target>): the test <name> of the kernel list
# against <target>'s objects and its kernel units' (checkKernelUnits.sh): no
# kernel listed twice or without a launch.
function(gtrk_kernel_units_test name target)
  set(objects "$<TARGET_OBJECTS:${target}>")
  foreach(kind IN ITEMS kernels large)
    if(TARGET ${target}-${kind})
      list(APPEND objects "$<TARGET_OBJECTS:${target}-${kind}>")
    endif()
  endforeach()
  add_test(NAME ${name} COMMAND "${GTRK_KERNEL_UNITS_CHECK}" ${objects} COMMAND_EXPAND_LISTS)
  set_tests_properties(${name} PROPERTIES LABELS generic-tracking)
endfunction()
set(GTRK_KERNEL_UNITS_CHECK "${CMAKE_CURRENT_SOURCE_DIR}/checkKernelUnits.sh")

foreach(backend IN ITEMS CUDA HIP)
  if(NOT ${backend}_ENABLED)
    continue()
  endif()
  string(TOLOWER ${backend} lower)
  string(LENGTH ${lower} lower_length)

  gtrk_device_library(GTrkGPU${backend} ${backend} cuda/DeviceBackend.cu ${gtrk_tracker_sources} ${gtrk_secondary_fit_sources})
  set(target ${GTrkGPU${backend}_TARGET})
  target_link_libraries(${target} PUBLIC O2::GTrkGPU)
  gtrk_device_target(${target} ${backend} "_ZN2o24gtrk3gpu${lower_length}${lower}11makeRuntimeE*")
  gtrk_kernel_objects(${target} ${backend} main)
  gtrk_kernel_units_test(generic-tracking-kernel-units-${lower} ${target})
endforeach()

add_subdirectory(test)

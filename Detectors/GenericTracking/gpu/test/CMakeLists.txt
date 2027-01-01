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

# The device tests on each backend, labelled gpu because they need one.

if(NOT CUDA_ENABLED AND NOT HIP_ENABLED)
  return()
endif()

# The fixtures: these tests', the tracking tests' (the toy layouts, the
# serial references) and the study's header-only helpers.
set(fixtures "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../tracking/test" "${CMAKE_CURRENT_SOURCE_DIR}/../../study/include")

function(gtrk_device_test name source backend)
  string(TOLOWER ${backend} lower)
  o2_add_test(${name}-${lower} SOURCES ${source} COMPONENT_NAME generic-tracking NAME generic-tracking-${name}-${lower}
              PUBLIC_LINK_LIBRARIES O2::GTrkGPU${backend} O2::GTrkDeviceTest${backend} O2::GTrkGPU O2::GPUTracking ${ARGN}
              LABELS generic-tracking gpu TARGETVARNAME target)
  if(target)
    target_include_directories(${target} PRIVATE ${fixtures})
    target_compile_definitions(${target} PRIVATE GTRK_TEST_${backend})
  endif()
endfunction()

# The test library's kernels, each in a unit of its own: those of the device
# library's list (../kernels.cmake) its tests run (TEST), for the test layout,
# and its own (kernels.cmake).
set(GTRK_KERNEL_LIBRARY test)
set(GTRK_TEST_LAYOUTS ToyBarrel8)
set(GTRK_LAYOUT_HEADER_ToyBarrel8 ToyBarrel8.h)
set(GTRK_KERNEL_TEST_PASS ON)
include(../kernels.cmake)
set(GTRK_KERNEL_TEST_PASS OFF)
include(kernels.cmake)

foreach(backend IN ITEMS CUDA HIP)
  if(NOT ${backend}_ENABLED)
    continue()
  endif()
  string(TOLOWER ${backend} lower)

  gtrk_device_library(GTrkDeviceTest${backend} ${backend} DeviceTestKernels.cu)
  set(target ${GTrkDeviceTest${backend}_TARGET})
  target_include_directories(${target} PRIVATE ${fixtures})
  target_link_libraries(${target} PRIVATE O2::GTrkTracking)
  gtrk_device_target(${target} ${backend} "_ZN2o24gtrk*testKernels${backend}E*")
  gtrk_kernel_objects(${target} ${backend} test "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../tracking/test")
  gtrk_kernel_units_test(generic-tracking-kernel-units-test-${lower} ${target})

  gtrk_device_test(device-runtime testDeviceRuntime.cxx ${backend})
  gtrk_device_test(gpu-stage testGpuStage.cxx ${backend})
  gtrk_device_test(flat-stage testFlatStage.cxx ${backend})
  gtrk_device_test(device-tracker testDeviceTracker.cxx ${backend} O2::GTrkToyBarrel8Tracker)
  gtrk_device_test(slice-glue testSliceGlue.cxx ${backend} O2::GTrkToyBarrel8Tracker)
  gtrk_device_test(device-storage testDeviceStorage.cxx ${backend})
  gtrk_device_test(road-glue testRoadGlue.cxx ${backend} O2::GTrkToyBarrel8Tracker)
  gtrk_device_test(track-selection-glue testTrackSelectionGlue.cxx ${backend})
endforeach()

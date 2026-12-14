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

set(MODULE GPUTrackingOCL)
enable_language(ASM)

message(STATUS "Building GPUTracking with OpenCL support")

# convenience variables
if(ALIGPU_BUILD_TYPE STREQUAL "Standalone")
  set(GPUDIR ${CMAKE_SOURCE_DIR}/../)
else()
  set(GPUDIR ${CMAKE_SOURCE_DIR}/GPU)
endif()
set(CL_SRC ${GPUDIR}/GPUReconstruction/opencl/GPUReconstructionOCL.cl)
set(CL_BIN ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionOCLCode)

set(OCL_MATH_FLAGS ${GPUCA_OCL_DENORMALS_FLAGS}) # Also passed to clBuildProgram for SPIR-V, for the code generation of the runtime
if(NOT GPUCA_DETERMINISTIC_MODE GREATER_EQUAL ${GPUCA_DETERMINISTIC_MODE_MAP_NO_FAST_MATH})
  set(OCL_MATH_FLAGS ${OCL_MATH_FLAGS} -cl-mad-enable -cl-no-signed-zeros -cl-fast-relaxed-math)
else()
  set(OCL_MATH_FLAGS ${OCL_MATH_FLAGS} ${GPUCA_OCL_NO_FAST_MATH_FLAGS})
endif()
set(OCL_BASE_FLAGS -Dcl_clang_storage_class_specifiers -cl-std=CLC++2021)
set(OCL_FLAGS -x cl ${OCL_BASE_FLAGS} ${OCL_MATH_FLAGS})
set(OCL_DEFINECL "-D$<JOIN:$<TARGET_PROPERTY:O2::GPUTracking,COMPILE_DEFINITIONS>,$<SEMICOLON>-D>"
            "-I$<JOIN:$<FILTER:$<TARGET_PROPERTY:O2::GPUTracking,INCLUDE_DIRECTORIES>,EXCLUDE,^/usr/include/?>,$<SEMICOLON>-I>"
            -I${CMAKE_SOURCE_DIR}/Detectors/TRD/base/src
            -I${CMAKE_SOURCE_DIR}/Detectors/Base/src
            -I${CMAKE_SOURCE_DIR}/DataFormats/Reconstruction/src
)

set(SRCS GPUReconstructionOCL.cxx GPUReconstructionOCLKernels.cxx)
set(HDRS GPUReconstructionOCL.h GPUReconstructionOCLIncludesHost.h)

if (NOT DEFINED GPUCA_OCL_SPIRV_VERSION)
  set(GPUCA_OCL_SPIRV_VERSION 1.5)
endif()

# execute_process(COMMAND bash -c "${LLVM_CLANG} -stdlib=libc++ -E -H -x c++ - <<< '#include <type_traits>' 2>&1 1>/dev/null | grep type_traits | head -n 1 | sed 's/^\\.* *//'"
#                 OUTPUT_VARIABLE CLANG_STD_INCLUDE_DIR)
# get_filename_component(CLANG_STD_INCLUDE_DIR "${CLANG_STD_INCLUDE_DIR}" DIRECTORY)
# get_filename_component(CLANG_STD_INCLUDE_DIR "${CLANG_STD_INCLUDE_DIR}" ABSOLUTE) # TODO: For using <type_traits> in OpenCL, we would need to add -I${CLANG_STD_INCLUDE_DIR}

if(OPENCL_ENABLED_SPIRV) # BUILD OpenCL intermediate code for SPIR-V target
  # executes clang to create llvm IL code
  cmake_path(GET LLVM_SPIRV PARENT_PATH TMP_LLVM_SPIRV_PATH)
  add_custom_command(
      OUTPUT ${CL_BIN}.spirv
      COMMAND ${CMAKE_COMMAND} -E env "PATH=${TMP_LLVM_SPIRV_PATH}:\$$PATH" ${LLVM_CLANG}
              -O0
              --target=spirv64v${GPUCA_OCL_SPIRV_VERSION}
              -ferror-limit=1000 -Wno-invalid-constexpr -Wno-unused-command-line-argument
              ${OCL_FLAGS}
              ${OCL_DEFINECL}
              -MD -MT ${CL_BIN}.spirv -MF ${CL_BIN}.spirv.d
              -o ${CL_BIN}.spirv -c ${CL_SRC}
      DEPENDS ${CL_SRC}
      DEPFILE ${CL_BIN}.spirv.d
      COMMAND_EXPAND_LISTS
      COMMENT "Compiling OpenCL CL source file ${CL_SRC} to SPIRV ${CL_BIN}.spirv")

  create_binary_resource(${CL_BIN}.spirv ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionOCLCode.spirv.o)
  set(SRCS ${SRCS} ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionOCLCode.spirv.o)

  # RTC: the kernel source preprocessed in GENRTC mode, compiled at run time to SPIR-V with the same Clang and flags as above
  set(GPU_RTC_SRC ${GPUDIR}/GPUReconstruction/opencl/GPUReconstructionOCLrtc.cl)
  set(GPU_RTC_BIN ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionOCLrtc)
  add_custom_command(
      OUTPUT ${GPU_RTC_BIN}.src
      COMMAND ${LLVM_CLANG} --target=spirv64v${GPUCA_OCL_SPIRV_VERSION} -Wno-unused-command-line-argument ${OCL_FLAGS} ${OCL_DEFINECL} -cl-no-stdinc -nostdinc
              -MD -MT ${GPU_RTC_BIN}.src -MF ${GPU_RTC_BIN}.src.d -E -P ${GPU_RTC_SRC} -o ${GPU_RTC_BIN}.src
      DEPENDS ${GPU_RTC_SRC} ${CL_SRC}
      DEPFILE ${GPU_RTC_BIN}.src.d
      COMMAND_EXPAND_LISTS
      COMMENT "Preparing OpenCL RTC source file ${GPU_RTC_BIN}.src")
  add_custom_command(
      OUTPUT ${GPU_RTC_BIN}.command
      COMMAND echo -n "env PATH=${TMP_LLVM_SPIRV_PATH}:$PATH ${LLVM_CLANG} -O0 --target=spirv64v${GPUCA_OCL_SPIRV_VERSION} -ferror-limit=1000 -Wno-invalid-constexpr -Wno-unused-command-line-argument -w -x cl" > ${GPU_RTC_BIN}.command
      COMMAND_EXPAND_LISTS VERBATIM
      COMMENT "Preparing OpenCL RTC command file ${GPU_RTC_BIN}.command")
  add_custom_command(
      OUTPUT ${GPU_RTC_BIN}.command.no_fast_math
      COMMAND echo -n "-ffp-contract=off" > ${GPU_RTC_BIN}.command.no_fast_math
      COMMAND_EXPAND_LISTS VERBATIM
      COMMENT "Preparing OpenCL RTC NO_FAST_MATH Clang flags file ${GPU_RTC_BIN}.command.no_fast_math")
  foreach(TMP_RESOURCE src command command.no_fast_math)
    create_binary_resource(${GPU_RTC_BIN}.${TMP_RESOURCE} ${GPU_RTC_BIN}.${TMP_RESOURCE}.o)
    list(APPEND SRCS ${GPU_RTC_BIN}.${TMP_RESOURCE}.o)
  endforeach()
  list(APPEND SRCS GPUReconstructionOCLGenRTC.cxx)
endif()

if(OPENCL_ENABLED) # BUILD OpenCL source code for runtime compilation target
  # executes clang to preprocess
  add_custom_command(
      OUTPUT ${CL_BIN}.src
      COMMAND ${LLVM_CLANG}
              -target spir64
              -Wno-unused-command-line-argument
              ${OCL_FLAGS}
              ${OCL_DEFINECL}
              -cl-no-stdinc
              -nostdinc
              -MD -MT ${CL_BIN}.src -MF ${CL_BIN}.src.d
              -E -P ${CL_SRC} > ${CL_BIN}.src
      DEPENDS ${CL_SRC}
      DEPFILE ${CL_BIN}.src.d
      COMMAND_EXPAND_LISTS
      COMMENT "Preparing OpenCL CL source file for run time compilation ${CL_BIN}.src")

  create_binary_resource(${CL_BIN}.src ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionOCLCode.src.o)
  set(SRCS ${SRCS} ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionOCLCode.src.o)
endif()

# Build flags for the OpenCL runtime (compilation from sources, SPIR-V code generation) and for RTC: base flags + math flags (default of the build, or no fast math for deterministic RTC / source compilation)
set(OCL_FLAGS_BIN ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionOCLFlags)
add_custom_command(
    OUTPUT ${OCL_FLAGS_BIN}.base ${OCL_FLAGS_BIN}.math ${OCL_FLAGS_BIN}.no_fast_math
    COMMAND echo -n "${OCL_BASE_FLAGS}" > ${OCL_FLAGS_BIN}.base
    COMMAND echo -n "${OCL_MATH_FLAGS}" > ${OCL_FLAGS_BIN}.math
    COMMAND echo -n "${GPUCA_OCL_DENORMALS_FLAGS} ${GPUCA_OCL_NO_FAST_MATH_FLAGS}" > ${OCL_FLAGS_BIN}.no_fast_math
    COMMAND_EXPAND_LISTS VERBATIM
    COMMENT "Preparing OpenCL build flags files ${OCL_FLAGS_BIN}.*")
foreach(TMP_RESOURCE base math no_fast_math)
  create_binary_resource(${OCL_FLAGS_BIN}.${TMP_RESOURCE} ${OCL_FLAGS_BIN}.${TMP_RESOURCE}.o)
  list(APPEND SRCS ${OCL_FLAGS_BIN}.${TMP_RESOURCE}.o)
endforeach()

if(ALIGPU_BUILD_TYPE STREQUAL "O2")
  o2_add_library(${MODULE}
                 SOURCES ${SRCS}
                 PUBLIC_LINK_LIBRARIES OpenCL::OpenCL O2::GPUTracking
                 TARGETVARNAME targetName)
  target_link_libraries(${targetName} PRIVATE TBB::tbb)

  target_compile_definitions(${targetName} PRIVATE $<TARGET_PROPERTY:O2::GPUTracking,COMPILE_DEFINITIONS>)
  # the compile_defitions are not propagated automatically on purpose (they are
  # declared PRIVATE) so we are not leaking them outside of the GPU**
  # directories
endif()

if(ALIGPU_BUILD_TYPE STREQUAL "Standalone")
  add_library(${MODULE} SHARED ${SRCS})
  if(TARGET OpenCL::OpenCL)
    target_link_libraries(${MODULE} GPUTracking OpenCL::OpenCL TBB::tbb)
  else()
    target_link_libraries(${MODULE} GPUTracking OpenCL TBB::tbb)
  endif()
  install(TARGETS ${MODULE})
  set(targetName ${MODULE})
endif()

install(FILES ${HDRS} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/GPU)

if(OPENCL_ENABLED_SPIRV)
  target_compile_definitions(${targetName} PRIVATE OPENCL_ENABLED_SPIRV)
endif()
target_compile_definitions(${targetName} PRIVATE GPUCA_OCL_SPIRV_VERSION=${GPUCA_OCL_SPIRV_VERSION})

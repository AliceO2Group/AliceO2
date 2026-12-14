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

# Subdirectories will be compiled with O2 / Standalone To simplify the
# CMake, variables are defined for Sources / Headers first. Then, the actual
# CMake build scripts use these variables.

add_subdirectory(Common)
add_subdirectory(Utils)
add_subdirectory(TPCFastTransformation)

set(MODULE GPUTracking)
option(GPUCA_BUILD_SOFIE "Enable experimental SOFIE GPU inference" OFF)
option(GPUCA_BUILD_ORT "Enable ONNXRuntime inference in GPUTracking" ON)
if(NOT GPUCA_BUILD_ORT)
  set(onnxruntime_FOUND OFF)
endif()
if(GPUCA_BUILD_SOFIE)
  find_package(SOFIE CONFIG REQUIRED)
endif()

# set(CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER} "${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER}} -O0") # to uncomment if needed, tired of typing this...
# set(GPUCA_BUILD_DEBUG 1)

if(GPUCA_DETERMINISTIC_MODE GREATER_EQUAL ${GPUCA_DETERMINISTIC_MODE_MAP_NO_FAST_MATH})
  set(CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER} "${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER}} ${GPUCA_CXX_NO_FAST_MATH_FLAGS}")
elseif(NOT CMAKE_BUILD_TYPE_UPPER STREQUAL "DEBUG")
  if(GPUCA_DETERMINISTIC_MODE GREATER_EQUAL ${GPUCA_DETERMINISTIC_MODE_MAP_OPTO2})
    set(CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER} "${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER}} -O2")
  elseif(GPUCA_BUILD_OPT_LEVEL) # Standalone build only, host code only
    set(CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER} "${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER}} -${GPUCA_BUILD_OPT_LEVEL} -ffast-math")
  else()
    set(CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER} "${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER}} -O3 -ffast-math")
  endif()
endif()
set(CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER} "${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE_UPPER}} ${GPUCA_CXX_DENORMALS_FLAGS}")

include(GPUTracking/cmake/helpers.cmake)

if((ALIGPU_BUILD_TYPE STREQUAL "Standalone" AND GPUCA_BUILD_EVENT_DISPLAY) OR (ALIGPU_BUILD_TYPE STREQUAL "O2" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND TARGET AliceO2::DebugGUI AND (NOT DEFINED GPUCA_BUILD_EVENT_DISPLAY OR GPUCA_BUILD_EVENT_DISPLAY)))
  set(GPUCA_EVENT_DISPLAY ON)
endif()
if(ROOT_FOUND)
  set(GPUCA_QA ON)
endif()

# General sources
set(SRCS
    TPCSectorTracker/GPUTPCTrack.cxx
    TPCSectorTracker/GPUTPCTrackParam.cxx
    TPCSectorTracker/GPUTPCStartHitsFinder.cxx
    TPCSectorTracker/GPUTPCStartHitsSorter.cxx
    TPCSectorTracker/GPUTPCNeighboursCleaner.cxx
    TPCSectorTracker/GPUTPCTracker.cxx
    TPCSectorTracker/GPUTPCTrackingData.cxx
    TPCSectorTracker/GPUTPCTrackletConstructor.cxx
    TPCSectorTracker/GPUTPCSectorDebugSortKernels.cxx
    TPCSectorTracker/GPUTPCCreateOccupancyMap.cxx
    TPCSectorTracker/GPUTPCNeighboursFinder.cxx
    TPCSectorTracker/GPUTPCGrid.cxx
    TPCSectorTracker/GPUTPCTrackletSelector.cxx
    TPCSectorTracker/GPUTPCExtrapolationTracking.cxx
    TPCSectorTracker/GPUTPCCreateTrackingData.cxx
    TPCMerger/GPUTPCGMMerger.cxx
    TPCMerger/GPUTPCGMSectorTrack.cxx
    TPCMerger/GPUTPCGMTrackParam.cxx
    TPCMerger/GPUTPCGMPropagator.cxx
    TPCMerger/GPUTPCGlobalDebugSortKernels.cxx
    TPCMerger/GPUTPCGMPhysicalTrackModel.cxx
    TPCMerger/GPUTPCGMPolynomialFieldManager.cxx
    GPUDataTypes/GPUTRDTrack.cxx
    GPUDataTypes/GPUTRDRecoParam.cxx
    TRDTracking/GPUTRDTracker.cxx
    TRDTracking/GPUTRDTrackletWord.cxx
    TRDTracking/GPUTRDTrackerKernels.cxx
    GPUReconstruction/GPUParam.cxx)

set(SRCS_DATATYPES GPUDataTypes/GPUDataTypesConfig.cxx GPUDataTypes/GPUConfigDump.cxx GPUDataTypes/GPUTPCGMPolynomialField.cxx)

set(ON_THE_FLY_DIR ${CMAKE_CURRENT_BINARY_DIR}/include_gpu_onthefly) # Also holds the kernel wrappers of kernel_helpers.cmake
file(MAKE_DIRECTORY ${ON_THE_FLY_DIR})
file(TOUCH ${ON_THE_FLY_DIR}/.cmake_stamp)
set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES ${ON_THE_FLY_DIR})               # Files are generated at configure time, remove them with "make / ninja clean"
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${ON_THE_FLY_DIR}/.cmake_stamp) # and rerun CMake afterwards to regenerate them, since the stamp is gone
include(GPUTracking/cmake/gpu_settings_list_generator.cmake)
foreach(GPU_SETTINGS_LIST GPUSettingsList GPUSettingsListDisplay GPUSettingsListStandalone)
  generate_gpu_settings_list(${CMAKE_CURRENT_SOURCE_DIR}/GPUDataTypes/Definitions/${GPU_SETTINGS_LIST}.template ${ON_THE_FLY_DIR}/${GPU_SETTINGS_LIST}.h)
  list(APPEND GPU_SETTINGS_LIST_HEADERS ${ON_THE_FLY_DIR}/${GPU_SETTINGS_LIST}.h)
endforeach()

set(HDRS_CINT_O2 TPCMerger/GPUTPCGMTrackParam.h TPCMerger/GPUTPCGMMergedTrack.h TPCMerger/GPUTPCGMSectorTrack.h TPCMerger/GPUTPCGMBorderTrack.h TRDTracking/GPUTRDInterfaces.h)
set(HDRS_CINT_DATATYPES GPUDataTypes/GPUTPCGMMergedTrackHit.h)
set(HDRS_CINT_O2_ADDITIONAL GPUDataTypes/GPUSettings.h GPUDataTypes/GPUSettingsTypes.h GPUDataTypes/GPUDataTypesIO.h GPUDataTypes/GPUDataTypesConfig.h GPUDataTypes/GPUDataTypesQA.h GPUDataTypes/GPUTRDTrack.h GPUDataTypes/GPUTRDRecoParam.h GPUDataTypes/CalibdEdxTrackTopologyPol.h GPUDataTypes/CalibdEdxTrackTopologySpline.h) # Manual dependencies for ROOT dictionary generation

set(SRCS_NO_CINT
    GPUDataTypes/GPUMemorySizeScalers.cxx
    GPUDataTypes/GPUNewCalibValues.cxx
    GPUDataTypes/GPUTPCClusterOccupancyMap.cxx
    GPUReconstruction/GPUReconstruction.cxx
    GPUReconstruction/GPUReconstructionProcessing.cxx
    GPUReconstruction/GPUReconstructionCPU.cxx
    GPUReconstruction/GPUProcessor.cxx
    GPUDataTypes/GPUMemoryResource.cxx
    GPUReconstruction/GPUGeneralKernels.cxx
    GPUReconstruction/GPUReconstructionDeviceBase.cxx
    GPUReconstruction/GPUReconstructionConvert.cxx
    GPUReconstruction/GPUKernelDebugOutput.cxx
    GPUChains/GPUChain.cxx
    GPUChains/GPUChainTracking.cxx
    GPUChains/GPUTrackingInputProvider.cxx
    GPUChains/GPUErrors.cxx
    TPCMerger/GPUTPCGMMergerGPU.cxx
    GPUDataTypes/GPUROOTDumpCore.cxx
    GPUChains/GPUTPCClusterFilter.cxx
    GPUUtilities/utils/timer.cxx)

set(SRCS_NO_H TPCSectorTracker/GPUTPCTrackerDump.cxx
              TPCMerger/GPUTPCGMMergerDump.cxx
              GPUReconstruction/GPUReconstructionLibrary.cxx
              GPUReconstruction/GPUReconstructionDebug.cxx
              GPUChains/GPUChainTrackingClusterizer.cxx
              GPUChains/GPUChainTrackingNN.cxx
              GPUChains/GPUChainTrackingTransformation.cxx
              GPUChains/GPUChainTrackingTRD.cxx
              GPUChains/GPUChainTrackingRefit.cxx
              GPUChains/GPUChainTrackingSectorTracker.cxx
              GPUChains/GPUChainTrackingMerger.cxx
              GPUChains/GPUChainTrackingCompression.cxx
              GPUChains/GPUChainTrackingDebugAndProfiling.cxx
              GPUChains/GPUChainTrackingIO.cxx)

set(HDRS_INSTALL
    ${HDRS_CINT_O2}
    ${HDRS_CINT_DATATYPES}
    ${HDRS_CINT_O2_ADDITIONAL}
    GPUReconstruction/GPUConstantMem.h
    GPUReconstruction/GPUParam.inc
    GPUReconstruction/GPUParamRTC.h
    GPUReconstruction/GPUReconstructionIncludes.h
    GPUReconstruction/GPUReconstructionThreading.h
    GPUReconstruction/GPUReconstructionIO.h
    GPUReconstruction/GPUReconstructionIncludesITS.h
    GPUReconstruction/GPUReconstructionKernelMacros.h
    GPUReconstruction/GPUReconstructionCPUKernels.h
    GPUReconstruction/GPUStdSystemHeaders.h
    TPCCompression/GPUTPCClusterRejection.h
    TPCCompression/GPUTPCCompressionKernels.inc
    TPCCompression/TPCClusterDecompressionCore.inc
    TPCCompression/TPCClusterDecompressionFilter.inc
    GPUDataTypes/GPUdEdxInfo.h
    GPUDataTypes/GPUHostDataTypes.h
    GPUDataTypes/GPUO2DataTypes.h
    GPUDataTypes/GPUOutputControl.h
    GPUDataTypes/GPUTPCGeometry.h
    GPUDataTypes/GPUTRDDef.h
    GPUDataTypes/GPUTRDInterfaceO2Track.h
    GPUDataTypes/GPUTriggerOutputs.h
    GPUDataTypes/GPUKernelClassesFwd.h
    GPUDataTypes/GPUO2ExternalUser.h
    GPUDataTypes/GPUROOTDump.h
    GPUDataTypes/Definitions/GPUDefConstantsAndSettings.h
    GPUDataTypes/Definitions/GPUDefParametersWrapper.h
    GPUDataTypes/Definitions/GPUDefParametersConstants.h
    GPUDataTypes/Definitions/GPUDef.h
    GPUDataTypes/Definitions/GPUDefMacros.h
    GPUDataTypes/Definitions/GPULogging.h
    GPUChains/GPUChainTrackingDefs.h
    GPUChains/GPUChainTrackingDebug.h
    GPUChains/GPUChainTrackingGetters.inc
    GPUChains/GPUErrorCodes.h
    TPCMerger/GPUTPCGMMergerTypes.h
    GPUUtilities/qa/GPUQAHelper.h
    GPUTracking/qconfigoptions.h
    TPCRefit/GPUTrackParamConvert.h
    TPCSectorTracker/GPUTPCBaseTrackParam.h
    TPCSectorTracker/GPUTPCClusterData.h
    TPCSectorTracker/GPUTPCDef.h
    TPCSectorTracker/GPUTPCExtrapolationCandidate.h
    TPCSectorTracker/GPUTPCHit.h
    TPCSectorTracker/GPUTPCHitId.h
    TPCSectorTracker/GPUTPCMCInfo.h
    TPCSectorTracker/GPUTPCTracklet.h
    TPCSectorTracker/GPUTPCTrackLinearisation.h
    TPCSectorTracker/GPUTPCRow.h
    GPUTPCBase/GPUTPCConvertImpl.h
    TRDTracking/GPUTRDGeometry.h
    TRDTracking/GPUTRDSpacePoint.h
    TRDTracking/GPUTRDTrackerDebug.h
    TRDTracking/GPUTRDTrackletLabels.h
    GPUDataTypes/GPUTPCGMPolynomialField.h
    GPUDataTypes/GPUSettingsParam.h
)

set(SRCS_NO_CINT ${SRCS_NO_CINT} GPUUtilities/display/GPUDisplayInterface.cxx)

set(SRCS_NO_CINT ${SRCS_NO_CINT}
    GPUChains/GPUChainITS.cxx
    GPUTPCBase/dEdx/GPUdEdx.cxx
    TPCCompression/GPUTPCCompression.cxx
    TPCCompression/GPUTPCCompressionTrackModel.cxx
    TPCCompression/GPUTPCCompressionKernels.cxx
    TPCCompression/GPUTPCDecompression.cxx
    TPCCompression/GPUTPCDecompressionKernels.cxx
    TPCCompression/TPCClusterDecompressor.cxx
    TPCCompression/GPUTPCClusterStatistics.cxx
    TPCClusterFinder/GPUTPCClusterFinder.cxx
    TPCClusterFinder/ClusterAccumulator.cxx
    TPCClusterFinder/MCLabelAccumulator.cxx
    TPCClusterFinder/GPUTPCCFCheckPadBaseline.cxx
    TPCClusterFinder/GPUTPCCFStreamCompaction.cxx
    TPCClusterFinder/GPUTPCCFChargeMapFiller.cxx
    TPCClusterFinder/GPUTPCCFPeakFinder.cxx
    TPCClusterFinder/GPUTPCCFNoiseSuppression.cxx
    TPCClusterFinder/GPUTPCCFClusterizer.cxx
    TPCClusterFinder/GPUTPCCFDeconvolution.cxx
    TPCClusterFinder/GPUTPCCFMCLabelFlattener.cxx
    TPCClusterFinder/GPUTPCCFDecodeZS.cxx
    TPCClusterFinder/GPUTPCCFGather.cxx
    TPCRefit/GPUTrackingRefit.cxx
    TPCRefit/GPUTrackingRefitKernel.cxx
    TPCMerger/GPUTPCGMO2Output.cxx)

if(onnxruntime_FOUND OR GPUCA_BUILD_SOFIE)
  list(APPEND SRCS_NO_CINT TPCClusterFinder/GPUTPCNNClusterizerKernels.cxx TPCClusterFinder/GPUTPCNNClusterizer.cxx TPCClusterFinder/GPUTPCNNClusterizerHost.cxx)
endif()

set(SRCS_DATATYPES
    ${SRCS_DATATYPES}
    GPUDataTypes/TPCPadGainCalib.cxx
    GPUDataTypes/TPCPadBitMap.cxx
    GPUDataTypes/TPCZSLinkMapping.cxx
    GPUDataTypes/CalibdEdxContainer.cxx
    GPUDataTypes/ORTRootSerializer.cxx
    GPUDataTypes/CalibdEdxTrackTopologyPol.cxx
    GPUDataTypes/CalibdEdxTrackTopologySpline.cxx
    GPUDataTypes/GPUTRDTrackO2.cxx)

set(SRCS_NO_H ${SRCS_NO_H}
    TPCClusterFinder/GPUTPCClusterFinderDump.cxx)

set(HDRS_INSTALL ${HDRS_INSTALL}
                  TPCClusterFinder/CfArray2D.h
                  TPCClusterFinder/CfConsts.h
                  TPCClusterFinder/CfFragment.h
                  TPCClusterFinder/CfUtils.h
                  TPCClusterFinder/CfChargePos.h
                  GPUDataTypes/Definitions/clusterFinderDefs.h
                  TPCClusterFinder/PackedCharge.h
                  TPCClusterFinder/GPUTPCCFChainContext.h)

if(ALIGPU_BUILD_TYPE STREQUAL "O2")
  set(SRCS_DATATYPES
      ${SRCS_DATATYPES}
      GPUDataTypes/GPUO2ConfigurableParam.cxx)
endif()

set(TEMPLATE_HEADER_LIST GPUReconstruction/GPUReconstructionKernelList.template.h
                         GPUReconstruction/GPUReconstructionKernelIncludes.template.h
                         GPUReconstruction/GPUReconstructionIncludesDeviceAll.template.h
                         GPUTracking/cmake/GPUNoFastMathKernels.template.h
                         GPUDataTypes/Definitions/GPUDefParametersRuntime.template.h
                         GPUDataTypes/Definitions/GPUDefParametersLoad.template.inc)
set(GENERATED_HEADERS_LIST ${GPU_SETTINGS_LIST_HEADERS})

foreach(TEMPLATE_FILE ${TEMPLATE_HEADER_LIST})
  get_filename_component(OUTPUT_FILE_NAME ${TEMPLATE_FILE} NAME)
  string(REPLACE ".template" "" OUTPUT_FILE_NAME ${OUTPUT_FILE_NAME})
  file(GENERATE OUTPUT ${ON_THE_FLY_DIR}/${OUTPUT_FILE_NAME} INPUT ${TEMPLATE_FILE})
  list(APPEND GENERATED_HEADERS_LIST ${ON_THE_FLY_DIR}/${OUTPUT_FILE_NAME})
endforeach()
set(GPUDEFPARAMETERSLBLIST "$<JOIN:$<LIST:TRANSFORM,$<LIST:TRANSFORM,$<TARGET_PROPERTY:O2_GPU_KERNELS,O2_GPU_KERNEL_NAMES>,REPLACE,[^A-Za-z0-9]+,_>,PREPEND,LB_>,\n>\n")
string(APPEND GPUDEFPARAMETERSLBLIST "$<JOIN:$<LIST:TRANSFORM,$<TARGET_PROPERTY:O2_GPU_KERNELS,O2_GPU_KERNEL_PARAMS>,PREPEND,PAR_>,\n>\n")
string(APPEND GPUDEFPARAMETERSLBLIST "$<JOIN:$<LIST:TRANSFORM,$<TARGET_PROPERTY:O2_GPU_KERNELS,O2_GPU_KERNEL_STRING_PARAMS>,PREPEND,PAR_>,\n>")
file(GENERATE
     OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/GPUDefParametersLoadPrepareBase
     CONTENT ${GPUDEFPARAMETERSLBLIST})
set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES ${CMAKE_CURRENT_BINARY_DIR}/GPUDefParametersLoadPrepareBase)
add_custom_command(
  OUTPUT ${ON_THE_FLY_DIR}/GPUDefParametersLoadPrepare.h
  COMMAND awk "{print(\"#ifndef GPUCA_\" $0 \"\\n#define GPUCA_\" $0 \" 0\\n#endif\")}" ${CMAKE_CURRENT_BINARY_DIR}/GPUDefParametersLoadPrepareBase > ${ON_THE_FLY_DIR}/GPUDefParametersLoadPrepare.h
  COMMENT "Generating GPUDefParametersLoadPrepare.h"
  DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/GPUDefParametersLoadPrepareBase
  VERBATIM
  COMMAND_EXPAND_LISTS
)
list(APPEND GENERATED_HEADERS_LIST ${ON_THE_FLY_DIR}/GPUDefParametersLoadPrepare.h)

if(GPUCA_OVERRIDE_PARAMETER_FILE)
  set(GPU_PARAM_JSON ${GPUCA_OVERRIDE_PARAMETER_FILE})
else()
  set(GPU_PARAM_JSON ${CMAKE_CURRENT_SOURCE_DIR}/GPUDataTypes/Definitions/Parameters/GPUParameters.csv)
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GPU_PARAM_JSON}")

set(GPU_PARAM_JSON_FILES)
set(GPU_PARAM_JSON_N_FILES 0)
foreach(GPU_PARAM_JSON_FILE IN LISTS GPU_PARAM_JSON)
  if(NOT EXISTS "${GPU_PARAM_JSON_FILE}")
    message(FATAL_ERROR "Parameter file ${GPU_PARAM_JSON_FILE} does not exist")
  endif()
  get_filename_component(GPU_PARAM_JSON_EXT ${GPU_PARAM_JSON_FILE} EXT)
  string(TOLOWER "${GPU_PARAM_JSON_EXT}" GPU_PARAM_JSON_EXT)
  if(GPU_PARAM_JSON_EXT STREQUAL .csv)
    get_filename_component(GPU_PARAM_JSON_NAME ${GPU_PARAM_JSON_FILE} NAME_WE)
    set(CONVOUTFILE "GPUParameters_${GPU_PARAM_JSON_NAME}_${GPU_PARAM_JSON_N_FILES}.json")
    execute_process(COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/GPUDataTypes/Definitions/Parameters/csv_to_json.sh "${GPU_PARAM_JSON_FILE}"
                    OUTPUT_FILE ${CMAKE_CURRENT_BINARY_DIR}/${CONVOUTFILE}
                    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                    COMMAND_ERROR_IS_FATAL ANY
    )
    message(STATUS "Converted ${GPU_PARAM_JSON_FILE} to ${CONVOUTFILE}")
    set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES ${CMAKE_CURRENT_BINARY_DIR}/${CONVOUTFILE})
    list(APPEND GPU_PARAM_JSON_FILES ${CMAKE_CURRENT_BINARY_DIR}/${CONVOUTFILE})
  else()
    list(APPEND GPU_PARAM_JSON_FILES ${GPU_PARAM_JSON_FILE})
  endif()
  math(EXPR GPU_PARAM_JSON_N_FILES "${GPU_PARAM_JSON_N_FILES} + 1")
endforeach()

include(GPUDataTypes/Definitions/Parameters/gpu_param_header_generator.cmake)
set(GPU_DEFAULT_PARAMS_HEADER ${ON_THE_FLY_DIR}/GPUDefParametersDefaults.h)
set(GPU_DEFAULT_PARAMS_HEADER_DEVICE ${ON_THE_FLY_DIR}/GPUDefParametersDefaultsDevice.h)
generate_gpu_param_header("${GPU_PARAM_JSON_FILES}" "ALL" "${GPU_DEFAULT_PARAMS_HEADER}" "${GPU_DEFAULT_PARAMS_HEADER_DEVICE}" GPU_CONST_PARAM_ARCHITECTUES) # generate header with default GPU parameters for all architectures
list(APPEND GENERATED_HEADERS_LIST ${GPU_DEFAULT_PARAMS_HEADER} ${GPU_DEFAULT_PARAMS_HEADER_DEVICE})

file(GENERATE
    OUTPUT "${ON_THE_FLY_DIR}/GPUKernelsWith1Warp.inc"
    CONTENT "namespace o2::gpu { static const std::vector<std::string> gpuKernelsWith1Warp = {\"$<JOIN:$<TARGET_PROPERTY:O2_GPU_KERNELS,O2_GPU_KERNELS_FORCE_1_WARP>,\"$<COMMA> \">\"}; }")
list(APPEND GENERATED_HEADERS_LIST ${GPU_DEFAULT_PARAMS_HEADER} ${ON_THE_FLY_DIR}/GPUKernelsWith1Warp.inc)

set(HDRS_INSTALL ${HDRS_INSTALL} ${GENERATED_HEADERS_LIST})
file(GLOB GPU_STALE_GENERATED_HEADERS LIST_DIRECTORIES false ${ON_THE_FLY_DIR}/*.h ${ON_THE_FLY_DIR}/*.inc) # Remove headers of previous configurations, which are no longer generated
list(REMOVE_ITEM GPU_STALE_GENERATED_HEADERS ${GENERATED_HEADERS_LIST})
if(GPU_STALE_GENERATED_HEADERS)
  message(STATUS "Removing stale generated GPU headers: ${GPU_STALE_GENERATED_HEADERS}")
  file(REMOVE ${GPU_STALE_GENERATED_HEADERS})
endif()
include(GPUTracking/kernels.cmake)
check_gpu_param_json("${GPU_PARAM_JSON_FILES}") # Needs the kernel and parameter lists from kernels.cmake

# Optional sources depending on optional dependencies
if(GPUCA_EVENT_DISPLAY)
  add_subdirectory(GPUUtilities/display)
endif()

if(GPUCA_QA)
  set(SRCS_NO_CINT ${SRCS_NO_CINT} GPUUtilities/qa/GPUQA.cxx)
else()
  set(HDRS_INSTALL ${HDRS_INSTALL} GPUUtilities/qa/GPUQA.h)
endif()

# Update HDR variables with files derrived from SRC variables
string(REPLACE ".cxx" ".h" HDRS_SRCS "${SRCS}")
string(REPLACE ".cxx" ".h" HDRS_TMP "${SRCS_NO_CINT}")
set(HDRS_INSTALL ${HDRS_INSTALL} ${HDRS_TMP})
string(REPLACE ".cxx" ".h" HDRS_TMP "${SRCS_DATATYPES}")
set(HDRS_CINT_DATATYPES ${HDRS_CINT_DATATYPES} ${HDRS_TMP})
unset(HDRS_TMP)

set(INCDIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/../Common/ML/include
    ${ON_THE_FLY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUTracking
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUDataTypes/Definitions
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUDataTypes
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUReconstruction
    ${CMAKE_CURRENT_SOURCE_DIR}/TPCSectorTracker
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUTPCBase
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUTPCBase/dEdx
    ${CMAKE_CURRENT_SOURCE_DIR}/TRDTracking
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUUtilities
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUUtilities/qa
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUChains
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUDataTypes/HLTHeaders
    ${CMAKE_CURRENT_SOURCE_DIR}/GPUInterface
    ${CMAKE_CURRENT_SOURCE_DIR}/TPCMerger
    ${CMAKE_CURRENT_SOURCE_DIR}/TPCRefit
    ${CMAKE_CURRENT_SOURCE_DIR}/TPCCompression
    ${CMAKE_CURRENT_SOURCE_DIR}/TPCClusterFinder)

# Main CMake part for O2
if(ALIGPU_BUILD_TYPE STREQUAL "O2")
  o2_add_library(GPUDataTypes
                 TARGETVARNAME targetName
                 PUBLIC_INCLUDE_DIRECTORIES GPUTracking
                                            ${ON_THE_FLY_DIR}
                                            GPUDataTypes/Definitions
                                            GPUDataTypes
                                            GPUUtilities
                 PUBLIC_LINK_LIBRARIES O2::GPUUtils
                                       O2::GPUCommon
                                       O2::ReconstructionDataFormats
                 PRIVATE_LINK_LIBRARIES O2::DataFormatsTPC
                                        O2::TPCBase
                                        ROOT::RIO
                 SOURCES ${SRCS_DATATYPES})
  target_compile_definitions(${targetName} PRIVATE GPUCA_O2_LIB)
  target_include_directories(${targetName} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/GPUInterface) # GPUO2ConfigurableParam.cxx includes GPUO2InterfaceConfiguration.h

  o2_target_root_dictionary(GPUDataTypes
                            HEADERS ${HDRS_CINT_DATATYPES} ${HDRS_CINT_O2_ADDITIONAL}
                            LINKDEF GPUDataTypes/GPUTrackingLinkDef_O2_DataTypes.h)
  get_target_property(GPU_DICT_NAME ${targetName} OUTPUT_NAME)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/G__${GPU_DICT_NAME}.cxx APPEND DEPENDS ${GPU_SETTINGS_LIST_HEADERS}) # Generated headers cannot be in HEADERS, which must be relative to the source dir

  o2_add_library(${MODULE}
                 TARGETVARNAME targetName
                 PUBLIC_LINK_LIBRARIES O2::GPUCommon
                                       O2::GPUUtils
                                       O2::GPUDataTypes
                                       O2::DataFormatsTPC
                                       O2::DataFormatsTOF
                                       O2::TPCBase
                                       O2::TRDBase
                                       O2::TOFBase
                                       O2::ITSBase
                                       O2::ITStracking
                                       O2::TPCFastTransformation
                                       O2::DetectorsRaw
                                       O2::Steer
                 PUBLIC_INCLUDE_DIRECTORIES ${INCDIRS}
                 SOURCES ${SRCS} ${SRCS_NO_CINT} ${SRCS_NO_H})

  target_include_directories(
    ${targetName}
    PRIVATE $<TARGET_PROPERTY:O2::Framework,INTERFACE_INCLUDE_DIRECTORIES>)

  target_compile_definitions(${targetName} PRIVATE GPUCA_O2_LIB)

  o2_target_root_dictionary(${MODULE}
                            HEADERS ${HDRS_CINT_O2} ${HDRS_CINT_O2_ADDITIONAL}
                            LINKDEF GPUTracking/GPUTrackingLinkDef_O2.h)
  get_target_property(GPU_DICT_NAME ${targetName} OUTPUT_NAME)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/G__${GPU_DICT_NAME}.cxx APPEND DEPENDS ${GPU_SETTINGS_LIST_HEADERS}) # Generated headers cannot be in HEADERS, which must be relative to the source dir

  o2_add_test_root_macro(GPUStandalone/tools/createGeo.C
                         PUBLIC_LINK_LIBRARIES O2::GPUTracking
                         LABELS its COMPILE_ONLY)
  o2_add_test_root_macro(GPUStandalone/tools/createLUT.C
                         PUBLIC_LINK_LIBRARIES O2::GPUTracking
                         LABELS its COMPILE_ONLY)

  add_subdirectory(GPUInterface)

  if(BUILD_TESTING AND GPUCA_BUILD_SOFIE)
    # Inference test of SOFIE on the GPU, compared to ONNXRuntime on the CPU. Uses the same model as the ONNXRuntime execution-provider test.
    set(SOFIE_INFERENCE_TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/test/sofie-inference)
    set(SOFIE_INFERENCE_TEST_MODEL ${CMAKE_SOURCE_DIR}/Common/ML/test/onnxruntime-inference/net.onnx)
    o2_add_executable(sofie-inference
                      SOURCES ${SOFIE_INFERENCE_TEST_DIR}/sofie_gpu_inference.cxx
                      COMPONENT_NAME gpu
                      IS_TEST
                      NO_INSTALL
                      TARGETVARNAME sofieInferenceTestTarget
                      PUBLIC_LINK_LIBRARIES SOFIE::SOFIE_core SOFIE::SOFIE_parsers)
    target_link_libraries(${sofieInferenceTestTarget} PRIVATE ${CMAKE_DL_LIBS}) # o2_add_executable only accepts namespaced targets
    target_compile_features(${sofieInferenceTestTarget} PRIVATE cxx_std_20)
    if(onnxruntime_FOUND)
      target_compile_definitions(${sofieInferenceTestTarget} PRIVATE SOFIE_TEST_WITH_ORT)
      target_link_libraries(${sofieInferenceTestTarget} PRIVATE onnxruntime::onnxruntime)
    endif()

    set(SOFIE_INFERENCE_INSTALL_DIR share/test/sofie-inference)
    install(TARGETS ${sofieInferenceTestTarget}
            RUNTIME DESTINATION ${SOFIE_INFERENCE_INSTALL_DIR})
    install(PROGRAMS
            ${SOFIE_INFERENCE_TEST_DIR}/run-ci-sofie-inference-test.sh
            ${SOFIE_INFERENCE_TEST_DIR}/run-sofie-all-backends.sh
            ${SOFIE_INFERENCE_TEST_DIR}/run-sofie-cuda.sh
            ${SOFIE_INFERENCE_TEST_DIR}/run-sofie-hip.sh
            DESTINATION ${SOFIE_INFERENCE_INSTALL_DIR})
    install(FILES ${SOFIE_INFERENCE_TEST_MODEL}
            DESTINATION ${SOFIE_INFERENCE_INSTALL_DIR})

    o2_add_test_command(NAME GPU/GPUTracking/sofie-inference
                        COMMAND ${SOFIE_INFERENCE_TEST_DIR}/run-sofie-all-backends.sh
                        COMMAND_LINE_ARGS ${SOFIE_INFERENCE_TEST_MODEL}
                        ENVIRONMENT
                          "SOFIE_INFERENCE_TEST_BINARY=$<TARGET_FILE:${sofieInferenceTestTarget}>"
                        LABELS gpu sofie
                        TIMEOUT 600)
  endif()
endif()

# Main CMake part for Standalone
if(ALIGPU_BUILD_TYPE STREQUAL "Standalone")
  add_library(${MODULE} SHARED ${SRCS} ${SRCS_NO_CINT} ${SRCS_NO_H} ${SRCS_DATATYPES})
  set(targetName ${MODULE})
  add_library(O2::${MODULE} ALIAS ${MODULE})
  install(TARGETS ${targetName})
  target_link_libraries(${targetName} PUBLIC TPCFastTransformation)
  target_include_directories(${targetName} PUBLIC ${INCDIRS})

  if(GPUCA_CONFIG_ROOT)
    ROOT_GENERATE_DICTIONARY(G__${targetName} ${HDRS_CINT_O2} ${HDRS_CINT_DATATYPES} ${HDRS_CINT_O2_ADDITIONAL} GPUStandalone/GPUTrackingLinkDef_Standalone.h MODULE ${targetName})
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/G__${targetName}.cxx APPEND DEPENDS ${GPU_SETTINGS_LIST_HEADERS})
    install(FILES
      ${CMAKE_CURRENT_BINARY_DIR}/lib${targetName}_rdict.pcm
      ${CMAKE_CURRENT_BINARY_DIR}/lib${targetName}.rootmap
    DESTINATION .)
  else()
    target_compile_definitions(${targetName} PRIVATE GPUCA_NO_ROOT)
  endif()
endif()

install(FILES ${HDRS_SRCS} ${HDRS_CINT_O2} ${HDRS_CINT_DATATYPES} ${HDRS_INSTALL}
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/GPU)
install(DIRECTORY GPUUtilities/utils
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/GPU
        FILES_MATCHING PATTERN *.h)

set(GPUCA_COMPILER_VERSIONS "CUDA ${CMAKE_CUDA_COMPILER_VERSION} HIP ${hip_VERSION} ${CMAKE_HIP_COMPILER_VERSION} ROCM ${CMAKE_HIP_COMPILER_ROCM_ROOT} LLVM ${LLVM_PACKAGE_VERSION}")

if(ENABLE_CPUDEVICE)
  set(CPUDEVICE_ENABLED ON)
endif()

# GPUReconstructionLibrary needs to know which GPU backends are enabled for proper error messages
configure_file(GPUReconstruction/GPUReconstructionAvailableBackends.template.h ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionAvailableBackends.h)
set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES ${CMAKE_CURRENT_BINARY_DIR}/GPUReconstructionAvailableBackends.h)
set_source_files_properties(GPUReconstruction/GPUReconstructionLibrary.cxx
                            PROPERTIES
                            INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}")

# Make sure header files generated with add_custom_command are built before being used
target_sources(${targetName}
               PRIVATE FILE_SET "generatedHeaders"
               TYPE HEADERS
               FILES ${GENERATED_HEADERS_LIST}
               BASE_DIRS ${CMAKE_CURRENT_BINARY_DIR})

# Add compile definitions and libraries depending on available optional dependencies
if(GPUCA_QA)
  message(STATUS "Building GPU QA")
  target_compile_definitions(${targetName} PRIVATE GPUCA_BUILD_QA)
endif()

target_link_libraries(${targetName} PRIVATE TBB::tbb)
if(GPUCA_BUILD_SOFIE)
  target_compile_definitions(${targetName} PRIVATE GPUCA_HAS_SOFIE=1)
  target_link_libraries(${targetName} PRIVATE SOFIE::SOFIE_core SOFIE::SOFIE_parsers)
endif()

target_compile_options(${targetName} PRIVATE -Wno-instantiation-after-specialization)

if (onnxruntime_FOUND)
  target_compile_definitions(${targetName} PRIVATE GPUCA_HAS_ONNX=1)
  target_link_libraries(${targetName} PRIVATE onnxruntime::onnxruntime)
  if(TARGET O2::ML)
    target_link_libraries(${targetName} PRIVATE O2::ML)
  endif()
endif()

# Add CMake recipes for GPU Tracking librararies
if(METAL_ENABLED)
  add_subdirectory(GPUReconstruction/metal)
elseif(CUDA_ENABLED OR OPENCL_ENABLED OR HIP_ENABLED)
  file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/genGPUArch)
  set(GPU_CONST_PARAM_FILES)
  foreach(GPU_ARCH ${GPU_CONST_PARAM_ARCHITECTUES})
    set(PARAMFILE ${CMAKE_CURRENT_BINARY_DIR}/genGPUArch/gpu_const_param_${GPU_ARCH}.par)
    add_custom_command(
      OUTPUT ${PARAMFILE}
      COMMAND ${CMAKE_COMMAND} -E rm -f ${PARAMFILE}
      COMMAND bash -c
              "echo -e '#define GPUCA_GPUTYPE_${GPU_ARCH}\\n#define PARAMETER_FILE \"GPUDefParametersDefaults.h\"\\ngInterpreter->AddIncludePath(\"${CMAKE_CURRENT_SOURCE_DIR}/GPUDataTypes/Definitions\");\\ngInterpreter->AddIncludePath(\"${ON_THE_FLY_DIR}\");\\n.x ${CMAKE_CURRENT_SOURCE_DIR}/GPUStandalone/tools/dumpGPUDefParam.C(\"${PARAMFILE}\")\\n.q\\n'"
              | root -l -b > /dev/null
      COMMAND test -f ${PARAMFILE} # root returns 0 also if the macro fails
      VERBATIM
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/genGPUArch
      MAIN_DEPENDENCY GPUStandalone/tools/dumpGPUDefParam.C
      DEPENDS ${GPU_DEFAULT_PARAMS_HEADER}
              ${GPU_DEFAULT_PARAMS_HEADER_DEVICE}
              ${ON_THE_FLY_DIR}/GPUDefParametersLoadPrepare.h
              ${ON_THE_FLY_DIR}/GPUDefParametersLoad.inc
      COMMENT "Generating GPU parameter set for architecture ${GPU_ARCH}")
    LIST(APPEND GPU_CONST_PARAM_FILES ${PARAMFILE})
  endforeach()
  add_custom_target(${MODULE}_GPU_CONST_PARAM_ARCHS ALL DEPENDS ${GPU_CONST_PARAM_FILES})
  install(FILES ${GPU_CONST_PARAM_FILES} DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/GPU/arch_param)

  if(CUDA_ENABLED)
    add_subdirectory(GPUReconstruction/cuda)
  endif()
  if(OPENCL_ENABLED)
    add_subdirectory(GPUReconstruction/opencl)
  endif()
  if(HIP_ENABLED)
    add_subdirectory(GPUReconstruction/hip)
  endif()
endif()
if(CPUDEVICE_ENABLED)
  add_subdirectory(GPUReconstruction/cpudevice)
endif()

if(ALIGPU_BUILD_TYPE STREQUAL "O2" OR ALIGPU_BUILD_TYPE STREQUAL "Standalone")
  add_subdirectory(GPUStandalone/Benchmark)
endif()

if(GPUCA_DETERMINISTIC_MODE GREATER_EQUAL ${GPUCA_DETERMINISTIC_MODE_MAP_GPU})
  target_compile_definitions(${targetName} PRIVATE GPUCA_DETERMINISTIC_MODE)
endif()

# Disable all non-deterministic floating point to make TPC track model encoding / decoding precise
set_source_files_properties(TPCCompression/GPUTPCCompressionTrackModel.cxx
                            TPCCompression/GPUTPCCompressionKernels.cxx
                            TPCCompression/TPCClusterDecompressor.cxx
                            TPCCompression/GPUTPCDecompressionKernels.cxx
                            TARGET_DIRECTORY ${targetName}
                            PROPERTIES
                            COMPILE_FLAGS "${GPUCA_CXX_NO_FAST_MATH_FLAGS}"
                            COMPILE_DEFINITIONS "GPUCA_DETERMINISTIC_MODE")
o2_gpu_kernel_set_deterministic(GPUTPCCompressionKernels_step0attached
                                GPUTPCCompressionKernels_step1unattached
                                GPUTPCDecompressionKernels_step0attached
                                GPUTPCDecompressionKernels_step1unattached)

# TODO: Temporary: GPUbenchmark and Workflow are added from the top-level CMakeLists.txt to not inherit the CMAKE_CXX_FLAGS of this file, move back here when GPUTracking has its own scope

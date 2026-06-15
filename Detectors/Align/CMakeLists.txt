cmake_minimum_required(VERSION 3.16)

project(O2Align LANGUAGES CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(O2 REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(OpenMP)
find_package(Mille CONFIG REQUIRED)

include(AddRootDictionary)

set(O2_ALIGN_PUBLIC_LIBRARIES
    O2::MathUtils
    O2::Steer
    O2::ITSBase
    O2::ITSMFTSimulation
    O2::ITS3Reconstruction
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
    Mille2)

add_library(O2Align SHARED
            src/DOFSet.cxx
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
            src/SensorITS.cxx
            src/SensorTPC.cxx
            src/SensorTRD.cxx
            src/SensorTOF.cxx
            src/MisalignmentUtils.cxx # tmp?
            src/AlignmentTypes.cxx
            src/TimeSlotsSet.cxx
            src/WeakModes.cxx
            src/ProcessingStats.cxx
            src/AlignmentSpec.cxx)

# Keep ROOT macros visible to IDE C++ indexing without adding them to the library or default build.
add_library(O2AlignRootMacros OBJECT EXCLUDE_FROM_ALL
            scripts/TRDTOFResid.C)
target_link_libraries(O2AlignRootMacros PRIVATE O2Align)
#add_library(O2::Align ALIAS O2Align)

set_property(TARGET O2Align PROPERTY EXPORT_NAME O2Align)
set_property(TARGET O2Align PROPERTY OUTPUT_NAME O2AlignRS)
set_property(TARGET O2Align PROPERTY POSITION_INDEPENDENT_CODE ON)

target_include_directories(O2Align
                           PUBLIC
                             $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
                             $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
                           PRIVATE
                             $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
                             $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/src>)

target_link_libraries(O2Align PUBLIC ${O2_ALIGN_PUBLIC_LIBRARIES})

if(OpenMP_CXX_FOUND)
  target_compile_definitions(O2Align PRIVATE WITH_OPENMP)
  target_link_libraries(O2Align PRIVATE OpenMP::OpenMP_CXX)
endif()

add_root_dictionary(O2Align
                    HEADERS include/O2Align/Params.h
                            include/O2Align/DOFSet.h
                            include/O2Align/Volume.h
                            include/O2Align/Constraint.h
                            include/O2Align/AlignmentTypes.h
                            include/O2Align/AlignmentDbg.h
                            include/O2Align/TimeSlotsSet.h
                            include/O2Align/ProcessingStats.h
			    LINKDEF src/O2AlignLinkDef.h)

add_executable(O2exe-alignment-workflow src/alignment-workflow.cxx)
set_property(TARGET O2exe-alignment-workflow
             PROPERTY OUTPUT_NAME o2-dev-alignment-workflow)
target_include_directories(O2exe-alignment-workflow
                           PRIVATE ${CMAKE_CURRENT_LIST_DIR}/include)
target_link_libraries(O2exe-alignment-workflow
                      PUBLIC O2Align O2::TPCWorkflow ROOT::XMLIO)

if(TARGET O2::fpu_support)
  target_link_libraries(O2exe-alignment-workflow PUBLIC O2::fpu_support)
endif()

# stand-alone replay of Mille binaries with a pede solution (no O2/ROOT dependency), see doc/MilleReplay.md
find_package(Threads REQUIRED)
add_executable(O2exe-mille-replay src/milleReplay.cxx)
set_property(TARGET O2exe-mille-replay
             PROPERTY OUTPUT_NAME o2-dev-mille-replay)
target_compile_options(O2exe-mille-replay PRIVATE -O2)
target_link_libraries(O2exe-mille-replay PRIVATE Threads::Threads)

# target_compile_options(O2Align PRIVATE -O0 -g)
# target_compile_options(O2exe-alignment-workflow PRIVATE -O0 -g)
target_compile_options(O2Align PRIVATE -g -fno-omit-frame-pointer)
target_compile_options(O2exe-alignment-workflow PRIVATE -g -fno-omit-frame-pointer)

install(TARGETS O2Align
        EXPORT AlignTargets
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS O2exe-alignment-workflow O2exe-mille-replay
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/O2Align DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY macro/ DESTINATION ${CMAKE_INSTALL_DATADIR}/macro USE_SOURCE_PERMISSIONS)
install(DIRECTORY scripts/ DESTINATION ${CMAKE_INSTALL_DATADIR}/scripts USE_SOURCE_PERMISSIONS)

get_target_property(O2_ALIGN_EIGEN_INCLUDE_DIRS Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
string(REPLACE ";" ":" O2_ALIGN_EIGEN_INCLUDE_PATH "${O2_ALIGN_EIGEN_INCLUDE_DIRS}")

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/init.sh.in
  ${CMAKE_CURRENT_BINARY_DIR}/bin/init.sh
  @ONLY)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/bin/init.sh
        DESTINATION .
        PERMISSIONS OWNER_EXECUTE OWNER_WRITE OWNER_READ
                    GROUP_EXECUTE GROUP_READ
                    WORLD_EXECUTE WORLD_READ)

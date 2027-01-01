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
# The units with the host's tracking code -- the trackers' instantiations and
# the tracking devices' (GTRK_TRACKER_OPTIONS), the study library's, the sink's
# and the benches' (GTRK_STUDY_OPTIONS) -- compile at -O3 in RelWithDebInfo,
# where the tracker runs faster than at O2's -O2, and without debug
# information, which costs them compile time. Nothing here reads the math
# functions' errno or traps floating-point exceptions: without the two a
# square root is one instruction, and a comparison may be computed ahead of
# its branch or in place of it. Neither changes a result.
set(GTRK_STUDY_OPTIONS "$<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANGUAGE:CXX>>:-O3>"
                       "$<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANGUAGE:CXX>>:-g0>"
                       "$<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANGUAGE:CXX>>:-fno-math-errno>"
                       "$<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANGUAGE:CXX>>:-fno-trapping-math>")
# GCC stops inlining once a unit has grown by a share of its own size, 40 %
# by default: the trackers' units reach it, hot functions stay calls, and which
# ones changes with any edit that changes a unit's size. The share here is
# above all they grow by, so that only GCC's limits per function decide.
# -ftracer copies the short stretches of code where a hot function's branches
# meet, so that what follows is compiled for the way it was reached; together
# with unrolled loops it makes the trackers faster and their code larger.
set(GTRK_TRACKER_OPTIONS ${GTRK_STUDY_OPTIONS}
                         "$<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANG_AND_ID:CXX,GNU>>:--param=inline-unit-growth=10000>"
                         "$<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANG_AND_ID:CXX,GNU>>:-ftracer>"
                         "$<$<AND:$<CONFIG:RelWithDebInfo>,$<COMPILE_LANG_AND_ID:CXX,GNU>>:-funroll-loops>")

# The targets created in `dir` and its subdirectories.
function(gtrk_targets dir out)
  get_property(targets DIRECTORY ${dir} PROPERTY BUILDSYSTEM_TARGETS)
  get_property(subdirs DIRECTORY ${dir} PROPERTY SUBDIRECTORIES)
  foreach(subdir IN LISTS subdirs)
    gtrk_targets(${subdir} more)
    list(APPEND targets ${more})
  endforeach()
  set(${out} ${targets} PARENT_SCOPE)
endfunction()

# The include directories of the targets outside GenericTracking whose headers
# `target` sees: those of its links and of their links in turn, crossing the
# GenericTracking targets on the way without taking theirs. Read from each
# target's own INTERFACE_INCLUDE_DIRECTORIES, not through
# $<TARGET_PROPERTY:...>: evaluating a link's transitive includes inside the
# target's own marks the targets it passes as seen, and CMake then drops their
# directories from the target's regular includes.
function(gtrk_foreign_includes target root out)
  get_target_property(queue ${target} LINK_LIBRARIES)
  set(seen)
  set(includes)
  while(queue)
    list(POP_FRONT queue link)
    # O2's conditional link, $<$<BOOL:${ENABLE_UPGRADES}>:O2::ITS3Base>: the
    # condition is already a constant here.
    if(link MATCHES "^\\$<\\$<BOOL:([^>]*)>:([^<>$]+)>$")
      if(NOT CMAKE_MATCH_1)
        continue()
      endif()
      set(link ${CMAKE_MATCH_2})
    endif()
    if(NOT TARGET ${link})
      continue() # a plain library, a $<LINK_ONLY:...> or a ::@ directory marker: no headers
    endif()
    get_target_property(aliased ${link} ALIASED_TARGET)
    if(aliased)
      set(link ${aliased})
    endif()
    get_target_property(imported ${link} IMPORTED)
    if(link IN_LIST seen OR imported)
      continue() # an imported target's headers are system headers already
    endif()
    list(APPEND seen ${link})
    get_target_property(dir ${link} SOURCE_DIR)
    if(NOT (dir STREQUAL root OR dir MATCHES "^${root}/"))
      get_target_property(dirs ${link} INTERFACE_INCLUDE_DIRECTORIES)
      foreach(include IN LISTS dirs)
        if(include AND NOT include MATCHES "^\\$<INSTALL_INTERFACE:" AND NOT include MATCHES "/Detectors/GenericTracking/")
          list(APPEND includes "${include}")
        endif()
      endforeach()
    endif()
    get_target_property(links ${link} INTERFACE_LINK_LIBRARIES)
    if(links)
      list(APPEND queue ${links})
    endif()
  endwhile()
  list(REMOVE_DUPLICATES includes)
  set(${out} ${includes} PARENT_SCOPE)
endfunction()

# Every GenericTracking target gets the warnings for its C++ units. The headers
# of the rest of O2 that it includes become system headers for it (O2 and the
# compilers then pass them as -isystem), so that the warnings and the errors
# are those of GenericTracking's code only: O2's own headers are not ours to
# fix. Called at the end of the configuration, when every target that
# GenericTracking links exists.
function(gtrk_strict_warnings root)
  # GenericTracking's own C++ compiles with a strict warning set, as errors.
  # Silent narrowing between the floating-point payloads and the integer indices
  # is the main bug class here, hence -Wconversion and -Wsign-conversion.
  # -Warray-bounds and -Wnull-dereference stay warnings: GCC derives them from
  # its optimiser's view after inlining, which cannot see a caller's invariants
  # (an index below a table's size, a range that is never empty) and changes
  # with the compiler version.
  set(GTRK_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Woverloaded-virtual -Wold-style-cast -Wcast-align
                    -Wconversion -Wsign-conversion -Wextra-semi -Wimplicit-fallthrough -Wnull-dereference
                    -Wmisleading-indentation -Wformat=2 -Wundef -Werror -Wno-error=array-bounds -Wno-error=null-dereference)
  # GCC-only spellings: Clang does not know them, and under -Werror an unknown
  # warning option is itself an error. Clang knows -Wdouble-promotion and
  # -Wfloat-equal but reads them more broadly (every float-to-double
  # initialisation, every defaulted operator== on a struct with float members);
  # for the host, GCC's reading is the one meant.
  set(GTRK_GCC_WARNINGS -Wdouble-promotion -Wfloat-equal -Wduplicated-cond -Wduplicated-branches -Wlogical-op -Wuseless-cast)
  # The device code. The HIP units compile with Clang and take the same set,
  # with Clang's broader -Wdouble-promotion and -Wfloat-equal: every implicit
  # float-to-double conversion there is FP64 work on GPUs that run it at a
  # fraction of the FP32 rate, so a deliberate one is written as a cast. nvcc
  # makes its own warnings errors; the host compiler is not given the set
  # there, as it would read nvcc's generated host code, not ours.
  set(GTRK_HIP_WARNINGS ${GTRK_WARNINGS} -Wdouble-promotion -Wfloat-equal)
  gtrk_targets(${root} targets)
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(type STREQUAL "UTILITY" OR type STREQUAL "INTERFACE_LIBRARY")
      continue()
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${GTRK_WARNINGS}>"
                                             "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:${GTRK_GCC_WARNINGS}>"
                                             "$<$<COMPILE_LANGUAGE:HIP>:${GTRK_HIP_WARNINGS}>" "$<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings>")
    gtrk_foreign_includes(${target} ${root} includes)
    if(includes)
      target_include_directories(${target} SYSTEM PRIVATE ${includes})
    endif()
    # ROOT's generated dictionary code is not ours either.
    get_target_property(sources ${target} SOURCES)
    foreach(source IN LISTS sources)
      if(source MATCHES "/G__[^/]*\\.cxx$")
        set_source_files_properties(${source} TARGET_DIRECTORY ${target} PROPERTIES COMPILE_OPTIONS -w)
      endif()
    endforeach()
  endforeach()
endfunction()
cmake_language(EVAL CODE "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]] CALL gtrk_strict_warnings [[${CMAKE_CURRENT_SOURCE_DIR}]])")

# A library's headers, under its include/GenericTracking: o2_add_library finds
# them in the build tree but installs those of include/<library name> only.
function(gtrk_install_headers target)
  target_include_directories(${target} PUBLIC $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/GenericTracking DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endfunction()

add_subdirectory(base)
add_subdirectory(tracking)
add_subdirectory(vertexing)
add_subdirectory(gpu)
add_subdirectory(workflow)
add_subdirectory(workflow-itsmft)
if(ENABLE_UPGRADES)
  add_subdirectory(workflow-trk)
  add_subdirectory(workflow-its3)
  add_subdirectory(tools)
  add_subdirectory(study)
endif()

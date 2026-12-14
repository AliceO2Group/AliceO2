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

# GenericTracking's kernels, one unit each (cuda/KernelUnit.cu.in), and their
# launch parameters.
#
#   gtrk_kernel_parameters(<csv> <csv_to_json.sh>)
#     reads the parameter table (O2's GPUParameters.csv format, converted by
#     O2's own csv_to_json.sh). LB rows: a kernel's launch bounds in O2's form,
#     a block size or [block size, blocks per multiprocessor], on both backends
#     as O2's kernels take them (GPUCA_KRNL_REG_DEFAULT): the block size is the
#     launch's (GPUCA_GET_THREAD_COUNT), for which the compiler builds; the
#     blocks ask for a residency, from which CUDA's compiler derives a register
#     limit, and become waves per execution unit on HIP. A kernel takes the
#     first row of its name, <group>_<layout> (a LAYOUTS kernel's), <group> and
#     `default` that has an entry for the architecture or a default column. One
#     column serves a whole build: the one of its first target
#     (GPUCA_GPUTYPE_<arch>, set_target_gpu_arch).
#
#   gtrk_add_kernel(<name> <launcher> BODY <type> HEADERS <header>...
#                   [LAYOUTS <layout>... | KLAYOUTS <layout>...] [TEST]
#                   [IF <condition>])
#     a kernel: <launcher> forEach, forEach<lanes> or launchGrid, over <type>,
#     in the group GTRK_KERNEL_GROUP names, for the library
#     GTRK_KERNEL_LIBRARY names. LAYOUTS: one kernel per layout, @LAYOUT@ in
#     <name>, <launcher> and <type> replaced by it and its header
#     (GTRK_LAYOUT_HEADER_<layout>, else GenericTracking/Detectors/<layout>.h)
#     included. KLAYOUTS: the same for a layout-free kernel of a layout's chain
#     length, @KLAYOUT@ replaced: one layout per distinct length; it serves
#     every layout of that length, so its parameters skip the layout's group
#     row (<group>_<layout>). TEST: the
#     kernel is the test library's too, there for its layouts
#     (GTRK_TEST_LAYOUTS) where it has layouts; while the test library reads
#     this list (GTRK_KERNEL_TEST_PASS), the other lines are skipped. IF: the
#     unit's code only where the preprocessor condition holds (where its
#     caller launches it). The generated sources go to the global property
#     GTRK_KERNEL_SOURCES_<library>, with GTRK_KERNEL_LARGE set to
#     GTRK_KERNEL_SOURCES_<library>_LARGE: units whose compile job takes many
#     times the memory of the others', compiled in O2's job pool for such jobs
#     (gtrk_large_kernels, gpu/CMakeLists.txt). A name or a kernel given twice
#     for one library is an error.

function(gtrk_kernel_parameters csv converter)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${csv}")
  execute_process(COMMAND "${converter}" "${csv}" OUTPUT_VARIABLE json COMMAND_ERROR_IS_FATAL ANY)
  set_property(GLOBAL PROPERTY GTRK_KERNEL_PARAMETERS "${json}")
endfunction()

# The entry of the first of <rows> in <section> for <arch> or the row's
# default column, into <out> ("a, b" for a list); empty if none has one.
function(gtrk_kernel_parameter out section arch)
  get_property(json GLOBAL PROPERTY GTRK_KERNEL_PARAMETERS)
  foreach(row IN LISTS ARGN)
    foreach(column IN ITEMS ${arch} default)
      string(JSON value ERROR_VARIABLE missing GET "${json}" ${section} ${row} ${column})
      if(missing)
        continue()
      endif()
      string(JSON type TYPE "${json}" ${section} ${row} ${column})
      if(type STREQUAL "ARRAY")
        string(JSON n LENGTH "${json}" ${section} ${row} ${column})
        if(n EQUAL 0)
          message(FATAL_ERROR "gtrk kernel parameters: ${section} ${row} ${column} is an empty list")
        endif()
        math(EXPR last "${n} - 1")
        set(items)
        foreach(i RANGE ${last})
          string(JSON item GET "${json}" ${section} ${row} ${column} ${i})
          list(APPEND items "${item}")
        endforeach()
        list(JOIN items ", " value)
      endif()
      set(${out} "${value}" PARENT_SCOPE)
      return()
    endforeach()
  endforeach()
  set(${out} "" PARENT_SCOPE)
endfunction()

# The architectures <section>'s <rows> name besides the default column.
function(gtrk_kernel_architectures out section)
  get_property(json GLOBAL PROPERTY GTRK_KERNEL_PARAMETERS)
  set(architectures)
  foreach(row IN LISTS ARGN)
    string(JSON entries ERROR_VARIABLE missing GET "${json}" ${section} ${row})
    if(missing)
      continue()
    endif()
    string(JSON n LENGTH "${entries}")
    if(n EQUAL 0)
      continue()
    endif()
    math(EXPR last "${n} - 1")
    foreach(i RANGE ${last})
      string(JSON arch MEMBER "${entries}" ${i})
      if(NOT arch STREQUAL "default")
        list(APPEND architectures ${arch})
      endif()
    endforeach()
  endforeach()
  set(${out} ${architectures} PARENT_SCOPE)
endfunction()

# The preprocessor block defining GTRK_UNIT_LB (the launch bounds) for a
# kernel with the parameter rows <rows>, into <out>: a branch per architecture
# the rows name.
function(gtrk_kernel_parameter_block out)
  gtrk_kernel_architectures(architectures LB ${ARGN})
  list(REMOVE_DUPLICATES architectures)
  set(block)
  set(keyword "#if")
  foreach(arch IN LISTS architectures ITEMS default)
    gtrk_kernel_parameter(lb LB ${arch} ${ARGN})
    if(NOT lb MATCHES "^([0-9]+)(, [0-9]+)?$")
      message(FATAL_ERROR "gtrk kernel rows ${ARGN}: LB entry '${lb}' for ${arch} is not a block size or [block size, blocks per multiprocessor]")
    endif()
    set(threads ${CMAKE_MATCH_1})
    math(EXPR power "${threads} & (${threads} - 1)")
    if(threads EQUAL 0 OR NOT power EQUAL 0)
      message(FATAL_ERROR "gtrk kernel rows ${ARGN}: a block of ${threads} threads for ${arch}, not a power of two")
    endif()
    set(entry "#define GTRK_UNIT_LB ${lb}\n")
    if(arch STREQUAL "default")
      if(keyword STREQUAL "#if")
        string(APPEND block "${entry}")
      else()
        string(APPEND block "#else\n${entry}#endif\n")
      endif()
    else()
      string(APPEND block "${keyword} defined(GPUCA_GPUTYPE_${arch})\n${entry}")
      set(keyword "#elif")
    endif()
  endforeach()
  set(${out} "${block}" PARENT_SCOPE)
endfunction()

function(gtrk_add_kernel name launcher)
  cmake_parse_arguments(PARSE_ARGV 2 K "TEST" "BODY;IF" "HEADERS;LAYOUTS;KLAYOUTS")
  if(NOT K_BODY OR NOT K_HEADERS)
    message(FATAL_ERROR "gtrk_add_kernel(${name}): BODY and HEADERS are required")
  endif()
  if(NOT GTRK_KERNEL_GROUP OR NOT GTRK_KERNEL_LIBRARY)
    message(FATAL_ERROR "gtrk_add_kernel(${name}): set GTRK_KERNEL_LIBRARY and GTRK_KERNEL_GROUP")
  endif()
  if(K_LAYOUTS AND K_KLAYOUTS)
    message(FATAL_ERROR "gtrk_add_kernel(${name}): LAYOUTS or KLAYOUTS, not both")
  endif()
  if(GTRK_KERNEL_TEST_PASS)
    if(NOT K_TEST)
      return()
    endif()
    if(K_LAYOUTS)
      set(K_LAYOUTS ${GTRK_TEST_LAYOUTS})
    elseif(K_KLAYOUTS)
      set(K_KLAYOUTS ${GTRK_TEST_LAYOUTS})
    endif()
  endif()
  if(launcher STREQUAL "forEach")
    set(lanes 1U)
  elseif(launcher MATCHES "^forEach<(.+)>$")
    set(lanes "${CMAKE_MATCH_1}")
  elseif(NOT launcher STREQUAL "launchGrid")
    message(FATAL_ERROR "gtrk_add_kernel(${name}): launcher ${launcher} is not forEach, forEach<lanes> or launchGrid")
  endif()
  if(launcher STREQUAL "launchGrid")
    set(item_template "gridItem")
    set(kernel_template "Grid<Body>")
    set(launcher_template "launchGrid")
    set(signature "DeviceRuntime& runtime, DeviceStream& stream, std::size_t threads, std::uint32_t rows, const Body& body")
  else()
    set(item_template "forEachItem<${lanes}>")
    set(kernel_template "ForEach<${lanes}, Body>")
    set(launcher_template "forEach<${lanes}>")
    set(signature "DeviceRuntime& runtime, DeviceStream& stream, std::uint32_t count, const Body& body")
  endif()
  if(K_LAYOUTS)
    set(placeholder "@LAYOUT@")
    set(layouts ${K_LAYOUTS})
  elseif(K_KLAYOUTS)
    set(placeholder "@KLAYOUT@")
    set(layouts ${K_KLAYOUTS})
  else()
    set(placeholder "")
    set(layouts "-")
  endif()
  foreach(LAYOUT IN LISTS layouts)
    set(unit_name "${name}")
    set(body "${K_BODY}")
    set(headers ${K_HEADERS})
    set(launcher_text "${launcher_template}")
    set(item "${item_template}")
    set(kernel_tag "${kernel_template}")
    if(NOT LAYOUT STREQUAL "-")
      foreach(var unit_name body launcher_text item kernel_tag)
        string(REPLACE "${placeholder}" "${LAYOUT}" ${var} "${${var}}")
      endforeach()
      if(DEFINED GTRK_LAYOUT_HEADER_${LAYOUT})
        list(APPEND headers "${GTRK_LAYOUT_HEADER_${LAYOUT}}")
      else()
        list(APPEND headers "GenericTracking/Detectors/${LAYOUT}.h")
      endif()
    endif()
    # After the layout is filled in, so that a row of the kernel's own name is
    # found for a KLAYOUTS kernel too.
    set(rows "${unit_name}" "${GTRK_KERNEL_GROUP}" default)
    if(K_LAYOUTS)
      set(rows "${unit_name}" "${GTRK_KERNEL_GROUP}_${LAYOUT}" "${GTRK_KERNEL_GROUP}" default)
    endif()
    get_property(names GLOBAL PROPERTY GTRK_KERNEL_NAMES_${GTRK_KERNEL_LIBRARY})
    get_property(kernels GLOBAL PROPERTY GTRK_KERNEL_IDENTITIES_${GTRK_KERNEL_LIBRARY})
    set(identity "${launcher_text}(${body})")
    string(REPLACE ";" "," identity_key "${identity}")
    if(unit_name IN_LIST names)
      message(FATAL_ERROR "gtrk_add_kernel: the name ${unit_name} is given twice")
    endif()
    if(identity_key IN_LIST kernels)
      message(FATAL_ERROR "gtrk_add_kernel(${unit_name}): ${identity} is listed already")
    endif()
    set_property(GLOBAL APPEND PROPERTY GTRK_KERNEL_NAMES_${GTRK_KERNEL_LIBRARY} "${unit_name}")
    set_property(GLOBAL APPEND PROPERTY GTRK_KERNEL_IDENTITIES_${GTRK_KERNEL_LIBRARY} "${identity_key}")
    set(INCLUDES)
    foreach(header IN LISTS headers)
      string(APPEND INCLUDES "#include \"${header}\"\n")
    endforeach()
    gtrk_kernel_parameter_block(PARAMETERS ${rows})
    if(K_IF)
      set(IF_BEGIN "#if ${K_IF}\n")
      set(IF_END "#endif\n")
    else()
      set(IF_BEGIN "")
      set(IF_END "")
    endif()
    set(NAME "${unit_name}")
    set(BODY "${body}")
    set(ITEM "${item}")
    set(KERNEL "${kernel_tag}")
    set(LAUNCHER "${launcher_text}")
    set(SIGNATURE "${signature}")
    set(source "${CMAKE_CURRENT_BINARY_DIR}/kernels/krnl_${unit_name}.cu")
    configure_file("${GTRK_KERNEL_UNIT_TEMPLATE}" "${source}" @ONLY)
    if(GTRK_KERNEL_LARGE)
      set_property(GLOBAL APPEND PROPERTY GTRK_KERNEL_SOURCES_${GTRK_KERNEL_LIBRARY}_LARGE "${source}")
    else()
      set_property(GLOBAL APPEND PROPERTY GTRK_KERNEL_SOURCES_${GTRK_KERNEL_LIBRARY} "${source}")
    endif()
  endforeach()
endfunction()

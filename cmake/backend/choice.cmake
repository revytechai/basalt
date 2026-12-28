# cmake/backends.cmake - the compute backends a build contains, and the backend-neutral layer under them.
#
# The neutral layer (src/backend: the registry, the vendor policy, the probe, the builder and the list text) is host-only code
# and is built in both builds. Adding a backend is one word in BASALT_BUILTIN_BACKENDS, its own directory under
# src/backend/<name> built when the word is in BASALT_BACKENDS, and a row in the policy table (src/backend/policy.cpp); the
# registration, the switch and --list-backends do not change.

# The Vulkan backend needs the API headers and a GLSL compiler at build time and nothing at link time (the loader library
# is opened at run time). It is on by default where both are found; -DBASALT_VULKAN=OFF builds nothing under src/backend/vulkan.
find_path(BASALT_VULKAN_INCLUDE_DIR vulkan/vulkan.h DOC "The directory holding vulkan/vulkan.h")
find_program(BASALT_GLSLC glslc DOC "The GLSL to SPIR-V compiler of the Vulkan backend's shaders")
if(BASALT_VULKAN_INCLUDE_DIR AND BASALT_GLSLC)
  set(_vulkan_default ON)
else()
  set(_vulkan_default OFF)
endif()
option(BASALT_VULKAN "Build the Vulkan backend (needs the Vulkan headers and glslc)" ${_vulkan_default})
if(BASALT_VULKAN AND NOT (BASALT_VULKAN_INCLUDE_DIR AND BASALT_GLSLC))
  message(FATAL_ERROR "BASALT_VULKAN is ON but vulkan/vulkan.h (${BASALT_VULKAN_INCLUDE_DIR}) or glslc (${BASALT_GLSLC}) is missing")
endif()
set(BASALT_VK_HAVE_INT_DOT_SHADER 1)
set(BASALT_VK_INT_DOT_NOTE "")
if(BASALT_VULKAN)   # the integer-dot shader is optional: a glslc that is there but too old leaves it out, with a warning
  include(${CMAKE_CURRENT_LIST_DIR}/../glslc_check.cmake)
  basalt_glslc_int_dot("${BASALT_GLSLC}" "${CMAKE_BINARY_DIR}/glslc_check" _glslc_dot _glslc_note _glslc_warning)
  if(NOT _glslc_dot)
    if(_glslc_note STREQUAL "glslc cannot be run")
      message(FATAL_ERROR "BASALT_VULKAN is ON but ${_glslc_warning}: -DBASALT_GLSLC=PATH names another, -DBASALT_VULKAN=OFF builds without the Vulkan backend")
    endif()
    set(BASALT_VK_HAVE_INT_DOT_SHADER 0)
    set(BASALT_VK_INT_DOT_NOTE "${_glslc_note}")
    message(WARNING "basalt: ${_glslc_warning}")
  endif()
endif()

# Every backend that ships, by the word the switch takes; one is in the list only where this build can compile it.
set(BASALT_BUILTIN_BACKENDS "")
if(BASALT_CUDA)
  list(APPEND BASALT_BUILTIN_BACKENDS cuda)
endif()
if(BASALT_VULKAN)
  list(APPEND BASALT_BUILTIN_BACKENDS vulkan)
endif()

# "all" (the default) builds every backend this build can; a semicolon list names some; empty builds none.
set(BASALT_BACKENDS all CACHE STRING "Backends to build: all (the default), or a semicolon list from: ${BASALT_BUILTIN_BACKENDS}")
if(BASALT_BACKENDS STREQUAL "all")
  set(BASALT_BACKENDS "${BASALT_BUILTIN_BACKENDS}")
endif()
list(REMOVE_DUPLICATES BASALT_BACKENDS)
foreach(_b IN LISTS BASALT_BACKENDS)
  if(NOT _b IN_LIST BASALT_BUILTIN_BACKENDS)
    message(FATAL_ERROR "BASALT_BACKENDS names '${_b}', which this build cannot compile. Valid here: ${BASALT_BUILTIN_BACKENDS}")
  endif()
endforeach()
message(STATUS "basalt: backends ${BASALT_BACKENDS}")

# The registration list src/backend/builtin.cpp expands, one entry per built backend.
set(_backend_registrations "")
foreach(_b IN LISTS BASALT_BACKENDS)
  string(APPEND _backend_registrations "BASALT_BUILT_BACKEND(${_b})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_backends.inc CONTENT "${_backend_registrations}" @ONLY)

# the neutral layer's sources: the registry, the probe, the vendor policy, the builder, the list text, the selector
target_sources(backend PRIVATE src/backend/registry.cpp src/backend/probe.cpp src/backend/policy.cpp src/backend/builder.cpp src/backend/list.cpp src/backend/builtin.cpp src/backend/plan_json.cpp src/backend/workload.cpp src/backend/pairing.cpp src/backend/selector.cpp src/backend/device_defaults.cpp)

if(BUILD_TESTING)
  # the neutral layer names no vendor API and no product name (a script test, so it runs where grep does not); the product
  # word is given here once, as the thing the layer must not hold
  set(_product_word basalt)
  basalt_cpu_test(NAME neutral_headers_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} "-DTARGETS=include/basalt/backend|src/backend|include/basalt/offload|src/offload"
            "-DNAME_TARGETS=include/basalt/backend|src/backend|include/basalt/offload|src/offload" -DPRODUCT=${_product_word}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/neutral_headers_test.cmake)
  # the same script pointed at engine files that do name the vendor and the product must fail: both scans bite
  basalt_cpu_test(NAME neutral_headers_bite_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DTARGETS=include/basalt/core/device.hpp
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/neutral_headers_test.cmake)
  set_tests_properties(neutral_headers_bite_test PROPERTIES WILL_FAIL TRUE)
  # the offload layer's scan bites too: the same run with an engine header that names the vendor added must fail
  basalt_cpu_test(NAME neutral_offload_bite_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}
            "-DTARGETS=include/basalt/offload|src/offload|include/basalt/core/expert_tier.hpp"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/neutral_headers_test.cmake)
  set_tests_properties(neutral_offload_bite_test PROPERTIES WILL_FAIL TRUE)
  # a list's second item is read too: with the engine header listed after a clean directory the run must fail
  basalt_cpu_test(NAME neutral_list_bite_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}
            "-DTARGETS=include/basalt/backend|include/basalt/core/device.hpp"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/neutral_headers_test.cmake)
  set_tests_properties(neutral_list_bite_test PROPERTIES WILL_FAIL TRUE)
  basalt_cpu_test(NAME neutral_names_bite_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DNAME_TARGETS=src/program/cli/gpu.cpp -DPRODUCT=${_product_word}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/neutral_headers_test.cmake)
  set_tests_properties(neutral_names_bite_test PROPERTIES WILL_FAIL TRUE)
  # the dry-run answer of a start on the chosen backend: the card listing's keys, from the backend's device, no card listing needed
  add_executable(plan_json_test tests/backend/plan_json_test.cpp)
  target_link_libraries(plan_json_test PRIVATE backend model_file warnings)
  basalt_cpu_test(NAME plan_json_test COMMAND plan_json_test)
  set_tests_properties(plan_json_test PROPERTIES TIMEOUT 30)
endif()

if(BUILD_TESTING)
  foreach(_t policy_test builder_test builder_cpu_test list_text_test probe_test pairing_test workload_test selector_test list_command_test)
    add_executable(${_t} tests/backend/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE backend warnings)
    basalt_cpu_test(NAME ${_t} COMMAND ${_t})
    set_tests_properties(${_t} PROPERTIES TIMEOUT 30)
  endforeach()
endif()

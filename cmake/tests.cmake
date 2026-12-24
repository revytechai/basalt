# cmake/tests.cmake - how a test is registered, read by the top-level CMakeLists.txt (and by tests/cmake's probes).
include_guard(GLOBAL)

# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
# Exit status 77 is how a test program here says "skipped" (no device, no model pack, no fixture), so every test
# registered through these reads 77 as a skip; a test with another skip code sets its own SKIP_RETURN_CODE after.
function(_basalt_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
  set_property(TEST ${_t_NAME} PROPERTY SKIP_RETURN_CODE 77)
endfunction()
function(basalt_cpu_test)
  _basalt_labelled_test(cpu ${ARGN})
endfunction()
function(basalt_gpu_test)
  _basalt_labelled_test(gpu ${ARGN})
endfunction()

# Python a test runs (a driver script, a unittest suite, the server a program starts) writes the bytecode of what it
# imports under BASALT_PYCACHE_DIR, not as __pycache__ beside the sources in serve/ and tools/. Every test gets
# PYTHONPYCACHEPREFIX, whether it came through the helpers above or a bare add_test, from one sweep over the tests once
# the directory that read this file is done (a deferred call runs after a return() as well). It is set through
# ENVIRONMENT_MODIFICATION, so a test's own ENVIRONMENT property neither drops it nor is dropped by it.
set(BASALT_PYCACHE_DIR "${CMAKE_BINARY_DIR}/pycache" CACHE PATH "Where Python run by the tests writes its bytecode")
function(_basalt_tests_pycache dir)
  get_property(_tests DIRECTORY "${dir}" PROPERTY TESTS)
  foreach(_test IN LISTS _tests)
    if(dir STREQUAL CMAKE_CURRENT_SOURCE_DIR)
      set_property(TEST "${_test}" APPEND PROPERTY ENVIRONMENT_MODIFICATION "PYTHONPYCACHEPREFIX=set:${BASALT_PYCACHE_DIR}")
    elseif(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
      set_property(TEST "${_test}" DIRECTORY "${dir}" APPEND
                   PROPERTY ENVIRONMENT_MODIFICATION "PYTHONPYCACHEPREFIX=set:${BASALT_PYCACHE_DIR}")
    else()
      message(WARNING "basalt: test ${_test} in ${dir} gets no PYTHONPYCACHEPREFIX before CMake 3.28: register it in "
                      "the top-level directory")
    endif()
  endforeach()
  get_property(_subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(_sub IN LISTS _subdirs)
    _basalt_tests_pycache("${_sub}")
  endforeach()
endfunction()
cmake_language(DEFER CALL _basalt_tests_pycache "${CMAKE_CURRENT_SOURCE_DIR}")

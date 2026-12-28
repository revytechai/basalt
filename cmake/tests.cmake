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
# The GPU tests that take most of the device's free memory, found by what they allocate: batch_graph_memory_test
# allocates until cudaMalloc fails; ds41_vision_reserve_test fills the card down to 64 MiB; exl3_gpu_parity's
# benchmarks take up to a quarter of it. (ds41_prefill_ffn_parity is not one: its peer_reserve_bytes is room the peer
# tier leaves free, and it allocates only a footprint picked to fit beside it.) They share one ctest resource lock, so
# no two run at once, and batch_graph_memory_test (it holds most of the device's memory) runs alone: beside other GPU
# tests under ctest -j4 the OOM killer can end it and the others. The lock only orders basalt's own tests: on an
# integrated GPU, whose memory is the host's, the tests themselves skip or bound what they take
# (tests/core/discrete_only.hpp). The properties go on by name once the directory is read, wherever each test is
# registered. A CUDA build without one of the names warns: a model turned off leaves its tests out, and a renamed test
# must not lose the lock without a word.
set(BASALT_GPU_MEMORY_LOCK "gpu_memory")
set(BASALT_GPU_MEMORY_TESTS batch_graph_memory_test ds41_vision_reserve_test exl3_gpu_parity)
set(BASALT_GPU_SERIAL_TESTS batch_graph_memory_test)
function(_basalt_tests_gpu_memory)
  foreach(_test IN LISTS BASALT_GPU_MEMORY_TESTS)
    if(TEST "${_test}")
      set_property(TEST "${_test}" APPEND PROPERTY RESOURCE_LOCK "${BASALT_GPU_MEMORY_LOCK}")
    elseif(BASALT_CUDA)
      message(WARNING "basalt: ${_test} is in BASALT_GPU_MEMORY_TESTS but no test has that name (its model is off, or "
                      "it was renamed): it takes no ${BASALT_GPU_MEMORY_LOCK} lock")
    endif()
  endforeach()
  foreach(_test IN LISTS BASALT_GPU_SERIAL_TESTS)
    if(TEST "${_test}")
      set_property(TEST "${_test}" PROPERTY RUN_SERIAL TRUE)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER CALL _basalt_tests_gpu_memory)

function(basalt_cpu_test)
  _basalt_labelled_test(cpu ${ARGN})
endfunction()
function(basalt_gpu_test)
  _basalt_labelled_test(gpu ${ARGN})
endfunction()

# A test that prints a line beginning with the word FAIL or FAILED has failed, whatever its exit status: a program whose
# main loses the line that returns the count of its failures prints them and exits 0, and moe_handoff_test passed that way
# for a while. So has one that prints "FAILURES: N" with N above 0: the programs that do return N, and an exit status is N
# modulo 256. ("FAILURES: 0" is their good end.) An exit status that means "skipped" wins over this in ctest. The pattern
# is added to each test's own once every property is set, the ones a deferred call copies to a twin test too, so it
# goes on in a deferred call that this deferred call makes. Two kinds of test do not get it:
#   a test with WILL_FAIL: ctest would take the line for the failure it waits for, and a program that exits 0 would pass;
#   the tests named here, each with the reason why it prints such a line and is right (a name stands for its _gpu and _oneq
#   twins as well).
set(BASALT_TESTS_THAT_PRINT_FAIL
    vulkan_open_late_test   # injects devices that do not open, and reads the FAIL that open_or_skip gives for each
    vulkan_reopen_test)     # the same, for a device that opened before in the process
set(BASALT_FAIL_LINE "(^|\n)(FAIL(ED)?([^A-Za-z]|$)|FAILURES: *[1-9])")
function(_basalt_tests_fail_line)
  get_property(_tests DIRECTORY PROPERTY TESTS)
  foreach(_test IN LISTS _tests)
    get_property(_will_fail TEST "${_test}" PROPERTY WILL_FAIL)
    string(REGEX REPLACE "_(gpu|oneq)$" "" _name "${_test}")
    if(NOT _will_fail AND NOT _name IN_LIST BASALT_TESTS_THAT_PRINT_FAIL)
      set_property(TEST "${_test}" APPEND PROPERTY FAIL_REGULAR_EXPRESSION "${BASALT_FAIL_LINE}")
    endif()
  endforeach()
endfunction()
function(_basalt_tests_fail_line_last)
  cmake_language(DEFER CALL _basalt_tests_fail_line)
endfunction()
cmake_language(DEFER CALL _basalt_tests_fail_line_last)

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

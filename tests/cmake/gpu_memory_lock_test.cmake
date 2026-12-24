# tests/cmake/gpu_memory_lock_test.cmake - the GPU tests that take most of the device's free memory never run beside
# one another, and batch_graph_memory_test runs alone.
#
#   cmake -DSOURCE=<checkout> -DWORK=<scratch dir> [-DGENERATOR=...] -P tests/cmake/gpu_memory_lock_test.cmake
#
# A probe project includes the checkout's cmake/tests.cmake and registers, through basalt_gpu_test as the real build
# does, a test under each of those names and one ordinary GPU test. `ctest --show-only=json-v1` then has to show:
#   batch_graph_memory_test     RUN_SERIAL true and RESOURCE_LOCK gpu_memory
#   ds41_vision_reserve_test, exl3_gpu_parity   RESOURCE_LOCK gpu_memory
#   ds41_prefill_ffn_parity, an_ordinary_gpu_test   neither (the properties go to the named tests only;
#                               ds41_prefill_ffn_parity allocates a footprint that fits, not the free memory)
# On a GB10 a parallel ctest ran batch_graph_memory_test (it holds about 110 GiB of a GB10's 121) beside other GPU
# tests, and the OOM killer ended it and six others.

cmake_minimum_required(VERSION 3.24)

foreach(_var SOURCE WORK)
  if(NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
    message(FATAL_ERROR "gpu_memory_lock_test: -D${_var}= is required")
  endif()
endforeach()
set(_tag "gpu_memory_lock_test")
set(_lock "gpu_memory")
set(_locked batch_graph_memory_test ds41_vision_reserve_test exl3_gpu_parity)
set(_serial batch_graph_memory_test)
set(_plain ds41_prefill_ffn_parity an_ordinary_gpu_test)

set(_toolchain)
if(DEFINED GENERATOR AND NOT "${GENERATOR}" STREQUAL "")
  list(APPEND _toolchain -G "${GENERATOR}")
endif()

set(_probe "${WORK}/probe")
set(_build "${WORK}/build")
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${_probe}")
set(_lists "cmake_minimum_required(VERSION 3.24)\nproject(gpu_memory_lock_probe NONE)\nenable_testing()\n")
string(APPEND _lists "include(\"${SOURCE}/cmake/tests.cmake\")\n")
foreach(_name IN LISTS _locked _plain)
  string(APPEND _lists "basalt_gpu_test(NAME ${_name} COMMAND \"${CMAKE_COMMAND}\" -E true)\n")
endforeach()
file(WRITE "${_probe}/CMakeLists.txt" "${_lists}")

execute_process(COMMAND "${CMAKE_COMMAND}" -S "${_probe}" -B "${_build}" ${_toolchain}
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "${_tag}: the probe did not configure:\n${_out}")
endif()
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${_build}" --show-only=json-v1
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _json ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "${_tag}: ctest --show-only=json-v1 failed:\n${_err}")
endif()

# name -> "lock=<RESOURCE_LOCK list>;serial=<RUN_SERIAL>" for every test the probe registered
string(JSON _n LENGTH "${_json}" tests)
set(_seen)
set(_bad)
math(EXPR _last "${_n} - 1")
foreach(_i RANGE ${_last})
  string(JSON _name GET "${_json}" tests ${_i} name)
  list(APPEND _seen "${_name}")
  set(_lockv "")
  set(_serialv "")
  string(JSON _np LENGTH "${_json}" tests ${_i} properties)
  if(_np GREATER 0)
    math(EXPR _plast "${_np} - 1")
    foreach(_j RANGE ${_plast})
      string(JSON _pname GET "${_json}" tests ${_i} properties ${_j} name)
      if(_pname STREQUAL "RESOURCE_LOCK")
        string(JSON _lockv GET "${_json}" tests ${_i} properties ${_j} value)
      elseif(_pname STREQUAL "RUN_SERIAL")
        string(JSON _serialv GET "${_json}" tests ${_i} properties ${_j} value)
      endif()
    endforeach()
  endif()
  string(FIND "${_lockv}" "\"${_lock}\"" _has_lock)
  list(FIND _locked "${_name}" _want_lock)
  list(FIND _serial "${_name}" _want_serial)
  if(_want_lock GREATER -1 AND _has_lock EQUAL -1)
    list(APPEND _bad "${_name} has no RESOURCE_LOCK ${_lock} (RESOURCE_LOCK: '${_lockv}')")
  endif()
  if(_want_lock EQUAL -1 AND NOT _has_lock EQUAL -1)
    list(APPEND _bad "${_name} takes the ${_lock} lock but is not one of the memory tests")
  endif()
  if(_want_serial GREATER -1 AND NOT _serialv)
    list(APPEND _bad "${_name} is not RUN_SERIAL (RUN_SERIAL: '${_serialv}')")
  endif()
  if(_want_serial EQUAL -1 AND _serialv)
    list(APPEND _bad "${_name} is RUN_SERIAL but should not be")
  endif()
endforeach()
foreach(_name IN LISTS _locked _plain)
  if(NOT _name IN_LIST _seen)
    list(APPEND _bad "${_name} is missing from ctest's listing")
  endif()
endforeach()
if(_bad)
  list(JOIN _bad "\n  " _bad)
  message(FATAL_ERROR "${_tag}: wrong properties:\n  ${_bad}")
endif()
message(STATUS "${_tag}: ${_n} tests listed; the three memory tests hold ${_lock}, batch_graph_memory_test runs alone, "
               "the others have neither")

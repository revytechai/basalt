# tests/cmake/skip_code_test.cmake - a test registered through basalt_cpu_test or basalt_gpu_test that exits 77 is
# skipped, not failed.
#
#   cmake -DSOURCE=<checkout> -DWORK=<scratch dir> [-DGENERATOR=...] [-DCXX=...] -P tests/cmake/skip_code_test.cmake
#
# A probe project includes the checkout's cmake/tests.cmake and registers one small program, which exits with the
# status it is given, as five tests. ctest then has to report:
#   gpu_exits_77, cpu_exits_77   Skipped   (77 is how a test here says "skipped": no device, no pack, no fixture)
#   cpu_exits_0                  Passed
#   cpu_exits_1                  Failed    (a real failure is still one)
#   own_code_3_exits_77          Failed    (a test that sets its own SKIP_RETURN_CODE keeps it)
# Before the default, the Muse Glimmer pack tests on a Spark without a pack exited 77 and were counted as failures.

cmake_minimum_required(VERSION 3.24)

foreach(_var SOURCE WORK)
  if(NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
    message(FATAL_ERROR "skip_code_test: -D${_var}= is required")
  endif()
endforeach()
set(_tag "skip_code_test")

set(_toolchain)
if(DEFINED GENERATOR AND NOT "${GENERATOR}" STREQUAL "")
  list(APPEND _toolchain -G "${GENERATOR}")
endif()
if(DEFINED CXX AND NOT "${CXX}" STREQUAL "")
  list(APPEND _toolchain "-DCMAKE_CXX_COMPILER=${CXX}")
endif()

set(_probe "${WORK}/probe")
set(_build "${WORK}/build")
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${_probe}")
file(WRITE "${_probe}/exits.cpp" "#include <cstdlib>\nint main(int argc, char** argv) { return argc > 1 ? std::atoi(argv[1]) : 0; }\n")
file(WRITE "${_probe}/CMakeLists.txt" "cmake_minimum_required(VERSION 3.24)
project(skip_code_probe CXX)
enable_testing()
include(\"${SOURCE}/cmake/tests.cmake\")
add_executable(exits exits.cpp)
basalt_gpu_test(NAME gpu_exits_77 COMMAND exits 77)
basalt_cpu_test(NAME cpu_exits_77 COMMAND exits 77)
basalt_cpu_test(NAME cpu_exits_0 COMMAND exits 0)
basalt_cpu_test(NAME cpu_exits_1 COMMAND exits 1)
basalt_cpu_test(NAME own_code_3_exits_77 COMMAND exits 77)
set_tests_properties(own_code_3_exits_77 PROPERTIES SKIP_RETURN_CODE 3)
")

execute_process(COMMAND "${CMAKE_COMMAND}" -S "${_probe}" -B "${_build}" ${_toolchain}
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "${_tag}: the probe did not configure:\n${_out}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${_build}" RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "${_tag}: the probe did not build:\n${_out}")
endif()
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${_build}" --no-tests=error
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)

set(_bad)
foreach(_pair "gpu_exits_77=Skipped" "cpu_exits_77=Skipped" "cpu_exits_0=Passed" "cpu_exits_1=Failed"
              "own_code_3_exits_77=Failed")
  string(REPLACE "=" ";" _pair "${_pair}")
  list(GET _pair 0 _name)
  list(GET _pair 1 _want)
  # one result line a test: "1/5 Test #1: gpu_exits_77 .....***Skipped   0.00 sec" or "... Passed ..."
  if(NOT _out MATCHES "Test +#[0-9]+: ${_name} [^\n]*${_want}")
    list(APPEND _bad "${_name} is not ${_want}")
  endif()
endforeach()
if(_bad)
  list(JOIN _bad "\n  " _bad)
  message(FATAL_ERROR "${_tag}: wrong results:\n  ${_bad}\nctest said:\n${_out}")
endif()
message(STATUS "${_tag}: 77 skips a basalt_cpu_test and a basalt_gpu_test; 1 still fails; a test's own skip code wins")

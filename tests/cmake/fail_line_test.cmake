# tests/cmake/fail_line_test.cmake - a test that prints a line beginning with FAIL, or a count of failures above 0, has failed, whatever its exit status (cmake/tests.cmake).
#
#   cmake -DSOURCE=<checkout> -DWORK=<scratch dir> [-DGENERATOR=...] -P tests/cmake/fail_line_test.cmake
#
# A probe project includes the checkout's cmake/tests.cmake and registers one script, which prints a text and exits 0 or 1, as the tests below; ctest has to give each its result.
cmake_minimum_required(VERSION 3.24)

foreach(_var SOURCE WORK)
  if("${${_var}}" STREQUAL "")
    message(FATAL_ERROR "fail_line_test: -D${_var}= is required")
  endif()
endforeach()
set(_generator)
if(NOT "${GENERATOR}" STREQUAL "")
  set(_generator -G "${GENERATOR}")
endif()

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}/probe")
file(WRITE "${WORK}/probe/say.cmake" [[
execute_process(COMMAND ${CMAKE_COMMAND} -E echo "first line")
execute_process(COMMAND ${CMAKE_COMMAND} -E echo_append "${TEXT}")   # no end of line: the word may be the last thing a program says
if(CODE)
  message(FATAL_ERROR "exits with an error")
endif()
]])
file(WRITE "${WORK}/probe/CMakeLists.txt" "cmake_minimum_required(VERSION 3.24)
project(fail_line_probe NONE)
enable_testing()
include(\"${SOURCE}/cmake/tests.cmake\")
" [[
function(say name code text)
  basalt_cpu_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -DCODE=${code} "-DTEXT=${text}" -P ${CMAKE_CURRENT_SOURCE_DIR}/say.cmake)
endfunction()
say(prints_fail_exits_0 0 "FAIL a.cpp:3: x == y")
say(prints_ok_exits_0 0 "probe: ok")
say(names_a_failure_inside_a_line 0 "the refusal is right: FAIL was expected")
say(counts_no_failures 0 "FAILURES: 0")
say(counts_failures_exits_0 0 "FAILURES: 256")
say(another_word_from_fail 0 "FAILOVER is on")
say(prints_failed_exits_0 0 "FAILED: 3 checks")
say(prints_the_word_alone 0 "FAIL")
say(prints_fail_exits_1 1 "FAIL a.cpp:3: x == y")
say(vulkan_reopen_test 0 "FAIL: injected")
say(vulkan_reopen_test_gpu 0 "FAIL: injected")
# a pattern of the test's own stands beside it
say(own_pattern_and_fail 0 "FAIL a.cpp:3: x == y")
say(own_pattern_alone 0 "HAZARD")
set_tests_properties(own_pattern_and_fail own_pattern_alone PROPERTIES FAIL_REGULAR_EXPRESSION "HAZARD")
# a test that must fail does so by its exit status: the line is no failure of its own
say(must_fail_exits_1 1 "FAIL a.cpp:3: x == y")
say(must_fail_exits_0 0 "FAIL a.cpp:3: x == y")
set_tests_properties(must_fail_exits_1 must_fail_exits_0 PROPERTIES WILL_FAIL TRUE)
# and one that learns of it in a deferred call of its own, as the twins of the Vulkan tests do
say(must_fail_late_exits_0 0 "FAIL a.cpp:3: x == y")
function(late)
  set_tests_properties(must_fail_late_exits_0 PROPERTIES WILL_FAIL TRUE)
endfunction()
cmake_language(DEFER CALL late)
]])

execute_process(COMMAND "${CMAKE_COMMAND}" -S "${WORK}/probe" -B "${WORK}/build" ${_generator} RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "fail_line_test: the probe did not configure:\n${_out}")
endif()
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${WORK}/build" --no-tests=error OUTPUT_VARIABLE _out ERROR_VARIABLE _out)

set(_passed prints_ok_exits_0 names_a_failure_inside_a_line counts_no_failures another_word_from_fail vulkan_reopen_test vulkan_reopen_test_gpu must_fail_exits_1)
set(_failed prints_fail_exits_0 prints_fail_exits_1 counts_failures_exits_0 prints_failed_exits_0 prints_the_word_alone own_pattern_and_fail own_pattern_alone must_fail_exits_0 must_fail_late_exits_0)
foreach(_want passed failed)
  string(SUBSTRING ${_want} 1 -1 _word)   # ctest writes Passed or ***Failed
  foreach(_name IN LISTS _${_want})
    if(NOT _out MATCHES "Test +#[0-9]+: ${_name} [^\n]*[PF]${_word}")
      message(SEND_ERROR "fail_line_test: ${_name} is not ${_want}; ctest said:\n${_out}")
    endif()
  endforeach()
endforeach()

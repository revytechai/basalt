# tests/red/speed/decode-drafted/red.cmake - the program of the red test of the row speed:decode-drafted.
#
# The red set has no list of tests: every folder under tests/red/ holds one of these, and cmake/red_set.cmake finds the
# folders with a glob and includes this one. The program reads the engine's own line of a decode's milliseconds out of the
# runs it is given, so it needs nothing of the device.
add_executable(red_speed_drafted_test ${CMAKE_CURRENT_LIST_DIR}/red_speed_drafted_test.cpp)
target_include_directories(red_speed_drafted_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_LIST_DIR}/../../support)
target_link_libraries(red_speed_drafted_test PRIVATE platform warnings)

set_property(GLOBAL APPEND PROPERTY BASALT_RED_PROGRAMS red_speed_drafted_test)

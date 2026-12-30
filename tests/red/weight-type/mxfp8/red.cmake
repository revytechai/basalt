# tests/red/weight-type/mxfp8/red.cmake - the program of the red test of the rows weight-type:46-MXFP8 and
# pack:Qwen4-35B-A3B-MXFP8.basalt.
#
# The red set has no list of tests: every folder under tests/red/ holds one of these, and cmake/red_set.cmake finds the
# folders with a glob and includes this one. The program opens a small pack whose experts are MXFP8, so it needs the
# Vulkan model and the offload layer of the tree.
add_executable(red_mxfp8_test ${CMAKE_CURRENT_LIST_DIR}/red_mxfp8_test.cpp)
target_include_directories(red_mxfp8_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/offload
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend
  ${CMAKE_CURRENT_LIST_DIR}/../../support
  ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan
  ${CMAKE_BINARY_DIR}/generated/vulkan
  ${BASALT_VULKAN_INCLUDE_DIR})
target_link_libraries(red_mxfp8_test PRIVATE models op_start backend warnings)

set_property(GLOBAL APPEND PROPERTY BASALT_RED_PROGRAMS red_mxfp8_test)

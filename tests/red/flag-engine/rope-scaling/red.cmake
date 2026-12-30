# tests/red/flag-engine/rope-scaling/red.cmake - the program of the red test of the row flag-engine:rope-scaling.
#
# The red set has no list of tests: every folder under tests/red/ holds one of these, and cmake/red_set.cmake finds the
# folders with a glob and includes this one. The program reads the flags of a start the way the program does (the flag
# table of the backend) and starts the small pack, so it needs the Vulkan model and the offload layer of the tree.
add_executable(red_rope_scaling_test
  ${CMAKE_CURRENT_LIST_DIR}/red_rope_scaling_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/program/cli/backend_flags.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/program/generate/backend_start.cpp)
target_include_directories(red_rope_scaling_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/src/program/cli
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/offload
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/program
  ${CMAKE_CURRENT_LIST_DIR}/../../support
  ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan
  ${CMAKE_BINARY_DIR}/generated/vulkan
  ${BASALT_VULKAN_INCLUDE_DIR})
target_link_libraries(red_rope_scaling_test PRIVATE models adapter_files model op_start backend warnings)

set_property(GLOBAL APPEND PROPERTY BASALT_RED_PROGRAMS red_rope_scaling_test)

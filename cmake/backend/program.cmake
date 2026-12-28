# what the start does with an empty card listing (an AMD or Intel host), CPU only
add_library(gpu_listing STATIC src/program/gpu_listing.cpp)
target_include_directories(gpu_listing PUBLIC ${BASALT_CMAKE_ROOT}/include)
target_link_libraries(gpu_listing PRIVATE warnings)

if(BUILD_TESTING)
  # what a start on another backend does with each flag (data/vulkan-flags.toml): refused by name, a notice, or silent when honoured; CPU only, the table's own code
  add_executable(backend_flags_test tests/program/backend_flags_test.cpp src/program/cli/backend_flags.cpp)
  target_include_directories(backend_flags_test PRIVATE src/program/cli)
  target_link_libraries(backend_flags_test PRIVATE warnings)
  basalt_cpu_test(NAME backend_flags_test COMMAND backend_flags_test)
  set_tests_properties(backend_flags_test PROPERTIES TIMEOUT 30)
  add_executable(gpu_listing_test tests/backend/gpu_listing_test.cpp)
  target_link_libraries(gpu_listing_test PRIVATE gpu_listing warnings)
  basalt_cpu_test(NAME gpu_listing_test COMMAND gpu_listing_test)
  set_tests_properties(gpu_listing_test PROPERTIES TIMEOUT 30)
endif()

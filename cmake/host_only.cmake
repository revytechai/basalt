# cmake/host_only.cmake - the build with BASALT_CUDA=OFF: the parts of Basalt that need no CUDA toolkit.
# Included from the top-level CMakeLists.txt after cmake/platform.cmake when BASALT_CUDA is OFF, for hosts that have
# no CUDA compiler (FreeBSD today). It builds the platform layer, the .basalt reader, the dequantizer and the
# speculation components, and with BUILD_TESTING the CPU tests of those parts. The engine itself is not built.

find_package(Threads REQUIRED)
include(GNUInstallDirs)

add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

add_executable(basalt-dequant src/artifact/dequant.cpp)
target_link_libraries(basalt-dequant PRIVATE artifact)
target_compile_definitions(basalt-dequant PRIVATE DEQUANT_SELFTEST)

add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)

install(TARGETS basalt-dequant RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(BUILD_TESTING)
  add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE artifact)
  basalt_cpu_test(NAME gguf_reader_test COMMAND gguf_reader_test)

  add_executable(spec_tests tests/spec/spec_suite_main.cpp tests/spec/suffix_drafter_test.cpp
                 tests/spec/controller_test.cpp tests/spec/draft_policy_test.cpp)
  target_link_libraries(spec_tests PRIVATE spec)
  basalt_cpu_test(NAME spec_tests COMMAND spec_tests)

  add_executable(mapped_file_test tests/platform/mapped_file_test.cpp)
  target_link_libraries(mapped_file_test PRIVATE platform)
  basalt_cpu_test(NAME mapped_file_test COMMAND mapped_file_test)
  add_executable(path_utf8_test tests/platform/path_utf8_test.cpp)
  target_link_libraries(path_utf8_test PRIVATE platform)
  basalt_cpu_test(NAME path_utf8_test COMMAND path_utf8_test)
  # the platform seams: thread placement and topology, the system questions, the piped child, the file writes
  foreach(_t cpu_test compiler_test region_test process_pipe_test system_test file_write_test temp_dir_test)
    add_executable(platform_${_t} tests/platform/${_t}.cpp)
    target_link_libraries(platform_${_t} PRIVATE platform Threads::Threads)
    target_include_directories(platform_${_t} PRIVATE include)
    basalt_cpu_test(NAME platform_${_t} COMMAND platform_${_t})
    set_tests_properties(platform_${_t} PROPERTIES TIMEOUT 120)
  endforeach()
endif()

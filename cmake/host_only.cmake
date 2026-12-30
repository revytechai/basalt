# cmake/host_only.cmake - the build with BASALT_CUDA=OFF: the parts of Basalt that need no CUDA toolkit.
# Included from the top-level CMakeLists.txt after cmake/platform.cmake when BASALT_CUDA is OFF, for hosts that have
# no CUDA compiler (FreeBSD today). It builds the platform layer, the .basalt reader, the dequantizer and the
# speculation components, and with BUILD_TESTING the CPU tests of those parts. The CUDA engine is not built; the `basalt`
# program is (cmake/program_host.cmake), with the other backends and without a model yet.

find_package(Threads REQUIRED)
include(GNUInstallDirs)

add_executable(basalt-dequant src/artifact/dequant.cpp)
target_link_libraries(basalt-dequant PRIVATE artifact)
target_compile_definitions(basalt-dequant PRIVATE DEQUANT_SELFTEST)

add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/fields.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)

install(TARGETS basalt-dequant RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

include(${CMAKE_CURRENT_LIST_DIR}/program_host.cmake)

if(BUILD_TESTING)
  add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE artifact)
  basalt_cpu_test(NAME gguf_reader_test COMMAND gguf_reader_test)

  # masked and biased redraws use disjoint Philox counters: the rule is in a header that needs no CUDA, so the check runs in this build too
  add_executable(redraw_counter_test tests/core/redraw_counter_test.cpp)
  target_include_directories(redraw_counter_test PRIVATE ${BASALT_CMAKE_ROOT}/include)
  target_link_libraries(redraw_counter_test PRIVATE warnings)
  basalt_cpu_test(NAME redraw_counter_test COMMAND redraw_counter_test)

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
  foreach(_t cpu_test compiler_test region_test process_pipe_test system_test build_paths_test file_write_test)
    add_executable(platform_${_t} tests/platform/${_t}.cpp)
    target_link_libraries(platform_${_t} PRIVATE platform Threads::Threads)
    target_include_directories(platform_${_t} PRIVATE include)
    basalt_cpu_test(NAME platform_${_t} COMMAND platform_${_t})
    set_tests_properties(platform_${_t} PROPERTIES TIMEOUT 120)
  endforeach()
  # a program holds no path of the machine that built it (the two programs this build makes, basalt and basalt-dequant, go to its install list)
  include(${CMAKE_CURRENT_LIST_DIR}/tests_baked_paths.cmake)
  basalt_baked_paths_tests(PROGRAMS basalt basalt-dequant ARCHIVE_PROGRAM basalt
    INSTALL ${CMAKE_INSTALL_BINDIR}/basalt ${CMAKE_INSTALL_BINDIR}/basalt-dequant ${CMAKE_INSTALL_MANDIR}/man1/basalt-convert.1 ${CMAKE_INSTALL_MANDIR}/man5/basalt.5
    IMAGE basalt basalt-bench basalt-device basalt-vision)
endif()

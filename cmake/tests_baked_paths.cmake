# cmake/tests_baked_paths.cmake - the tests that a program holds no path of the machine that built it (tests/cmake/baked_paths_test.cmake),
# registered by the host-only build (cmake/host_only.cmake) and the CUDA build (cmake/tests_host.cmake) with the programs each makes.
include_guard(GLOBAL)

# basalt_baked_paths_tests(PROGRAMS <targets> [OPTIONAL <files>] [BIN_DIR <dir>] INSTALL <files under the install prefix> ARCHIVE_PROGRAM <target> IMAGE <names>)
#   PROGRAMS         the programs this build makes, by target: a program on no list is a failure when BIN_DIR is given, so a new one is put here
#   OPTIONAL         programs another configuration makes into the same folder (basalt-vision), searched when they are there
#   INSTALL          exactly what `cmake --install` puts under the prefix
#   ARCHIVE_PROGRAM  a real program of this build, copied under the four names of the release archive
#   IMAGE            the programs the Dockerfile copies, by name
function(basalt_baked_paths_tests)
  cmake_parse_arguments(A "" "BIN_DIR;ARCHIVE_PROGRAM" "PROGRAMS;OPTIONAL;INSTALL;IMAGE" ${ARGN})
  add_executable(baked_paths_scan tests/platform/baked_paths_scan.cpp)
  target_link_libraries(baked_paths_scan PRIVATE warnings)
  set(_venv "${BASALT_VENV_DIR}")
  if("${_venv}" STREQUAL "")
    set(_venv "${CMAKE_BINARY_DIR}/.venv")
  endif()
  string(REPLACE ";" "|" _paths "${CMAKE_CURRENT_SOURCE_DIR};${CMAKE_BINARY_DIR};${_venv}")
  set(_common "-DSCAN=$<TARGET_FILE:baked_paths_scan>" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}" "-DBUILD=${CMAKE_BINARY_DIR}" "-DPATHS=${_paths}")
  set(_script "${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/baked_paths_test.cmake")
  set(_work "${CMAKE_CURRENT_BINARY_DIR}/baked_paths")

  # the programs of this build, in place
  set(_files)
  foreach(_t IN LISTS A_PROGRAMS)
    list(APPEND _files "$<TARGET_FILE:${_t}>")
  endforeach()
  string(REPLACE ";" "|" _files "${_files}")
  string(REPLACE ";" "|" _optional "${A_OPTIONAL}")
  set(_bin)
  if(A_BIN_DIR)
    set(_bin "-DBIN_DIR=${A_BIN_DIR}")
  endif()
  basalt_cpu_test(NAME baked_paths_programs_test
    COMMAND ${CMAKE_COMMAND} -DCASE=programs ${_common} "-DPROGRAMS=${_files}" "-DOPTIONAL=${_optional}" ${_bin} -P ${_script})

  # what `cmake --install` puts down
  string(REPLACE ";" "|" _expect "${A_INSTALL}")
  basalt_cpu_test(NAME baked_paths_install_test
    COMMAND ${CMAKE_COMMAND} -DCASE=install ${_common} "-DEXPECT=${_expect}" "-DWORK=${_work}/install" -P ${_script})

  # the release archive (needs Python for tools/package_release.py)
  find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    basalt_cpu_test(NAME baked_paths_archive_test
      COMMAND ${CMAKE_COMMAND} -DCASE=archive ${_common} "-DPROGRAM=$<TARGET_FILE:${A_ARCHIVE_PROGRAM}>" "-DPYTHON=${Python3_EXECUTABLE}"
              "-DWORK=${_work}/archive" -P ${_script})
  else()
    message(WARNING "baked_paths_archive_test is not registered: no Python 3 for tools/package_release.py")
  endif()

  # the image the Dockerfile makes, and the two ways the record is written and read
  string(REPLACE ";" "|" _names "${A_IMAGE}")
  basalt_cpu_test(NAME baked_paths_image_test COMMAND ${CMAKE_COMMAND} -DCASE=image ${_common} "-DNAMES=${_names}" -P ${_script})
  basalt_cpu_test(NAME baked_paths_record_test COMMAND ${CMAKE_COMMAND} -DCASE=record ${_common} "-DWORK=${_work}/record" -P ${_script})
  # the scanner's own rules: where a path is found and where it is not
  basalt_cpu_test(NAME baked_paths_scan_test COMMAND ${CMAKE_COMMAND} -DCASE=scan ${_common} "-DWORK=${_work}/scan" -P ${_script})
  basalt_cpu_test(NAME baked_paths_copy_test
    COMMAND ${CMAKE_COMMAND} -DCASE=copy ${_common} "-DWORK=${_work}/copy" -DGENERATOR=${CMAKE_GENERATOR} -DCXX=${CMAKE_CXX_COMPILER} -P ${_script})
  foreach(_t programs install archive image record scan)
    if(TEST baked_paths_${_t}_test)
      set_tests_properties(baked_paths_${_t}_test PROPERTIES TIMEOUT 300)
    endif()
  endforeach()
  set_tests_properties(baked_paths_copy_test PROPERTIES TIMEOUT 900)
endfunction()

# The `warnings` and `platform` targets in one file, read by the root project and by the standalone
# `tools/vision` configuration alike, so the platform source list and the warning flags are written once.
# Paths hang off this file's own directory, so either project can include it wherever it is configured.

get_filename_component(BASALT_CMAKE_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

# Link the MSVC C/C++ runtime statically so Windows executables start on a clean machine without a separate
# Visual C++ Redistributable install (matching static cudart and runtime-loaded cuBLAS).
if(MSVC AND NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Ninja matches /showIncludes byte for byte. With a UTF-8 console and a different system code page, CMake can
# decode cl's localized prefix in the latter and write a prefix Ninja never sees. Keep CMake's conversion for a
# legacy console: only take the raw prefix if it round-trips as UTF-8.
function(basalt_ninja_includes)
  set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/basalt-includes")
  file(WRITE "${probe}/probe.h" "\n")
  file(WRITE "${probe}/probe.c" "#include \"probe.h\"\n")
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /nologo /Zs /showIncludes probe.c
                  WORKING_DIRECTORY "${probe}" OUTPUT_VARIABLE includes RESULT_VARIABLE result ENCODING NONE)
  if(result EQUAL 0 AND includes MATCHES "(^|\n)([^\r\n]+: +)([^\r\n]*probe\\.h)")
    set(prefix "${CMAKE_MATCH_2}")
    file(WRITE "${probe}/prefix.txt" "${prefix}")
    file(STRINGS "${probe}/prefix.txt" utf8 ENCODING UTF-8)
    if(prefix STREQUAL utf8)
      set(CMAKE_CL_SHOWINCLUDES_PREFIX "${prefix}" PARENT_SCOPE)
    endif()
  elseif(result EQUAL 0)
    message(WARNING "basalt_ninja_includes: cl /showIncludes did not report probe.h; keeping CMake's prefix")
  endif()
endfunction()
if(CMAKE_GENERATOR MATCHES "^Ninja" AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC"
   AND CMAKE_CL_SHOWINCLUDES_PREFIX MATCHES "[^ -~]")
  basalt_ninja_includes()
endif()

# Warnings live on an INTERFACE target the project's own C++ code links, NOT in add_compile_options: applied
# globally they would also hit the extracted ggml C and CUDA sources, whose warnings are not this project's to fix.
# The flags are guarded by COMPILE_LANGUAGE:CXX so nvcc never receives them as inputs, and by the compiler id:
# MSVC reads -Wall/-Wextra as /Wall and the invalid /Wextra, so it takes its own spellings. The sources are UTF-8,
# which MSVC only assumes when told (the Windows SDK's headers are not), hence /utf-8 for both languages.
add_library(warnings INTERFACE)
target_compile_options(warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>)
# Standard C file APIs (fopen/_wfopen/_wopen) emit C4996 on MSVC and break -DWERROR=ON builds.
target_compile_definitions(warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:_CRT_SECURE_NO_WARNINGS>)
if(WERROR)
  target_compile_options(warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:CUDA>:SHELL:--Werror all-warnings>)
endif()

# The file, memory and process calls the engine makes, so the Win32 and POSIX spellings live in one place.
# Host-only: no CUDA runtime, which is why the header-only `artifact` target, the vision library, the bench and the
# standalone test programs can all link it.
add_library(platform STATIC
  ${BASALT_CMAKE_ROOT}/src/platform/file.cpp ${BASALT_CMAKE_ROOT}/src/platform/memory.cpp
  ${BASALT_CMAKE_ROOT}/src/platform/memory_advise.cpp ${BASALT_CMAKE_ROOT}/src/platform/memory_available.cpp
  ${BASALT_CMAKE_ROOT}/src/platform/direct_file.cpp ${BASALT_CMAKE_ROOT}/src/platform/direct_file_posix.cpp
  ${BASALT_CMAKE_ROOT}/src/platform/process.cpp ${BASALT_CMAKE_ROOT}/src/platform/build_paths.cpp
  ${BASALT_CMAKE_ROOT}/src/platform/mapped_file.cpp ${BASALT_CMAKE_ROOT}/src/platform/cpu.cpp
  ${BASALT_CMAKE_ROOT}/src/platform/system.cpp ${BASALT_CMAKE_ROOT}/src/platform/dynlib.cpp
  ${BASALT_CMAKE_ROOT}/src/platform/shared_memory.cpp ${BASALT_CMAKE_ROOT}/src/platform/log.cpp ${BASALT_CMAKE_ROOT}/src/platform/throw.cpp)
target_include_directories(platform PUBLIC ${BASALT_CMAKE_ROOT}/include)
# dlopen (DynLib) lives in libdl before glibc 2.34
target_link_libraries(platform PUBLIC warnings ${CMAKE_DL_LIBS})

# FreeBSD keeps backtrace() in libexecinfo and the thread calls in libthr, not in libc
if(CMAKE_SYSTEM_NAME STREQUAL "FreeBSD")
  find_package(Threads REQUIRED)
  target_link_libraries(platform PUBLIC execinfo Threads::Threads)
endif()

if(WIN32)
  target_link_libraries(platform PUBLIC advapi32 dxgi user32 dwmapi)   # processor name, adapter memory budgets, the
  # battery usage window
endif()

# The GGUF reader and a split model's shards (host-only like `platform`).
add_library(artifact STATIC ${BASALT_CMAKE_ROOT}/src/artifact/gguf_file.cpp ${BASALT_CMAKE_ROOT}/src/artifact/gguf_split.cpp)
target_include_directories(artifact PUBLIC ${BASALT_CMAKE_ROOT}/include)
target_link_libraries(artifact PUBLIC platform warnings)

# The .basalt reader (host-only like `platform`): the engine's `core` and the vision programs, which open a section in
# place, link the one copy.
add_library(model_file STATIC ${BASALT_CMAKE_ROOT}/src/core/model_file.cpp)
target_include_directories(model_file PUBLIC ${BASALT_CMAKE_ROOT}/include)
target_link_libraries(model_file PUBLIC artifact platform warnings)

# The executables a release ships go to <build>/bin for every generator: a build writes nothing into the source tree.
# A plain RUNTIME_OUTPUT_DIRECTORY gets a per-configuration subdirectory (bin/Release) from the multi-config generators
# (Visual Studio, Ninja Multi-Config), and the programs find their siblings beside them; the generator expression stops
# that. BASALT_BIN_DIR puts them elsewhere (an artifacts directory, or <source>/bin as before).
if(NOT DEFINED BASALT_BIN_DIR)
  set(BASALT_BIN_DIR "${CMAKE_BINARY_DIR}/bin")
endif()
# One absolute path, which is where CMake puts a relative one (against the build folder); every rule below uses it.
cmake_path(ABSOLUTE_PATH BASALT_BIN_DIR BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)

# A program in <build>/bin has no serve/ or data/ above it. It holds no path of the machine that built it: the build
# writes the file basalt-build.paths (the source tree, the Python environment, and the folder of the programs it was
# written for) as the last step, beside the programs, and install_root() reads it there (src/platform/build_paths.cpp). The file
# is written here, at configure, into <build>/build-paths/, and copied beside the programs by the `build_paths` target
# (cmake/copy_build_paths.cmake), which every shipped program depends on: no program, archive (tools/package_release.py
# names its files), image (the Dockerfile names them) or `cmake --install` carries it. The one `venv=` line is added by
# cmake/python_env.cmake when the build makes the environment.
function(basalt_write_build_paths venv)
  # the folder as it really is (links resolved), though the build has not made it yet: the part that exists is resolved, the rest follows it
  set(_existing "${BASALT_BIN_DIR}")
  set(_rest "")
  while(NOT EXISTS "${_existing}")
    cmake_path(GET _existing FILENAME _name)
    cmake_path(GET _existing PARENT_PATH _existing)
    string(PREPEND _rest "/${_name}")
  endwhile()
  file(REAL_PATH "${_existing}" _real_bin)
  string(APPEND _real_bin "${_rest}")
  set(_text "source_root=${BASALT_CMAKE_ROOT}\nbin_dir=${_real_bin}\n")
  if(NOT "${venv}" STREQUAL "")
    string(APPEND _text "venv=${venv}\n")
  endif()
  file(WRITE "${CMAKE_BINARY_DIR}/build-paths/basalt-build.paths" "${_text}")
endfunction()
basalt_write_build_paths("")

# __FILE__ (assert, error macros) names a source file by its path from the source folder, not by the folder of the
# machine that built it. nvcc passes the option on to the host compiler, which expands the macro.
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fmacro-prefix-map=${BASALT_CMAKE_ROOT}/=>
                      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fmacro-prefix-map=${BASALT_CMAKE_ROOT}/=>)
endif()

function(basalt_ship_to_bin target)
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${BASALT_BIN_DIR}>")
  if(NOT TARGET build_paths)
    add_custom_target(build_paths ALL
      COMMAND ${CMAKE_COMMAND} "-DRECORD=${CMAKE_BINARY_DIR}/build-paths/basalt-build.paths" "-DBIN_DIR=${BASALT_BIN_DIR}"
              -P "${BASALT_CMAKE_ROOT}/cmake/copy_build_paths.cmake"
      COMMENT "Writing basalt-build.paths beside the programs" VERBATIM)
  endif()
  add_dependencies(${target} build_paths)
  basalt_version_resource(${target})
endfunction()

# On Windows a shipped program carries a version block and the Basalt icon (src/platform/basalt.rc.in), so the system
# names its process "Basalt" (Task Manager, the battery usage per app) rather than by a bare file name. The version is
# the root project's; the standalone tools/vision configuration has none of its own and reads it from there.
function(basalt_version_resource target)
  if(NOT WIN32 OR NOT CMAKE_RC_COMPILER)
    return()
  endif()
  if(basalt_VERSION)
    set(_version "${basalt_VERSION}")
  else()
    file(STRINGS "${BASALT_CMAKE_ROOT}/CMakeLists.txt" _project REGEX "^project\\(basalt VERSION [0-9.]+")
    string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" _version "${_project}")
  endif()
  if(NOT _version MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    set(_version "0.0.0")
  endif()
  string(REPLACE "." "," BASALT_RC_VERSION_COMMAS "${_version},0")
  set(BASALT_RC_VERSION "${_version}")
  set(BASALT_RC_NAME "${target}")
  string(REGEX REPLACE "^basalt-?" "" _part "${target}")
  if(_part STREQUAL "")
    set(BASALT_RC_DESCRIPTION "Basalt")
  else()
    set(BASALT_RC_DESCRIPTION "Basalt ${_part}")
  endif()
  set(BASALT_RC_ICON "${BASALT_CMAKE_ROOT}/src/platform/basalt.ico")
  set(_rc "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}.rc")
  configure_file("${BASALT_CMAKE_ROOT}/src/platform/basalt.rc.in" "${_rc}" @ONLY)
  target_sources(${target} PRIVATE "${_rc}")
  # the icon is read by the resource compiler only, so an edit to it has to rebuild the .res
  set_property(SOURCE "${_rc}" APPEND PROPERTY OBJECT_DEPENDS "${BASALT_RC_ICON}")
endfunction()

if(BUILD_TESTING)
  if(NOT BASALT_CUDA)   # a build with CUDA has it from cmake/tests_host.cmake; the fault it looks for shows with libc++ alone
    add_executable(ram_guard_exit_test tests/platform/ram_guard_exit_test.cpp)
    target_link_libraries(ram_guard_exit_test PRIVATE platform warnings)
    basalt_cpu_test(NAME ram_guard_exit_test COMMAND ram_guard_exit_test)
    basalt_cpu_test(NAME ram_guard_exit_paused_test COMMAND ram_guard_exit_test paused)
    set_tests_properties(ram_guard_exit_test ram_guard_exit_paused_test PROPERTIES TIMEOUT 30)
  endif()
  add_executable(direct_file_backing_test tests/platform/direct_file_backing_test.cpp)
  target_link_libraries(direct_file_backing_test PRIVATE platform warnings)
  target_compile_definitions(direct_file_backing_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
  basalt_cpu_test(NAME direct_file_backing_test COMMAND direct_file_backing_test)
endif()

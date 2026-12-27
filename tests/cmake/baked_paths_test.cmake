# tests/cmake/baked_paths_test.cmake - a program holds no path of the machine that built it, and the record that tells a build's own
# programs where their source and environment are goes beside them and nowhere else.
#
#   cmake -DCASE=<case> [-D...] -P tests/cmake/baked_paths_test.cmake
#
# The cases are one ctest test each (cmake/tests_host.cmake and cmake/host_only.cmake register them):
#   programs  the programs of this build, from a list by name (PROGRAMS, `|` between them), hold none of the paths in PATHS (the source
#             folder, the build folder, the environment's, each also as the folder really is). A program in BIN_DIR that is on neither the
#             list (PROGRAMS) nor the optional one (OPTIONAL) is a failure: a new program has to be put on a list. Running in place.
#   install   `cmake --install` of this build puts exactly the files of EXPECT (`|` between them) under a scratch prefix, and the programs
#             among them hold none of the paths. The record is no part of an install.
#   archive   tools/package_release.py, given a folder of four programs named like the shipped ones (copies of PROGRAM, a real program of
#             this build) with a record planted beside them, makes an archive that holds the four, holds no record, and whose programs
#             hold none of the paths.
#   image     the Dockerfile copies the programs by name, from the list NAMES, and never the folder build/bin the record sits in.
#   record    cmake/copy_build_paths.cmake, the build step that puts the record beside the programs: mode 0644 whatever the umask, a
#             warning when it replaces another build's record and none when it rewrites its own, a link at the name replaced and not
#             followed, nothing written when the folder above the programs holds a pyproject.toml.
#   copy      the whole path on a probe program that links the platform library: its build writes the record, it finds the source folder
#             from it, in place and with the programs' folder anywhere; the folder copied elsewhere does not (written for another
#             folder) and falls back to the folder above the programs; with a pyproject.toml above the programs, no record is written.
#
# SCAN is baked_paths_scan (tests/platform/baked_paths_scan.cpp). Scratch files go under WORK.

cmake_minimum_required(VERSION 3.24)
set(_tag "baked_paths_test(${CASE})")

function(_fail what)
  message(FATAL_ERROR "${_tag}: ${what}")
endfunction()

# the paths a program must not hold: each as given and as the folder really is
function(_scan_args out)
  set(_args)
  foreach(_p IN LISTS PATHS)
    if("${_p}" STREQUAL "")
      continue()
    endif()
    set(_real "${_p}")
    if(EXISTS "${_p}")
      file(REAL_PATH "${_p}" _real)
    endif()
    list(APPEND _args --path "${_p}")
    if(NOT "${_real}" STREQUAL "${_p}")
      list(APPEND _args --path "${_real}")
    endif()
  endforeach()
  set(${out} "${_args}" PARENT_SCOPE)
endfunction()

# fails, naming each finding, when a file holds one of the paths
function(_assert_no_paths)
  _scan_args(_args)
  execute_process(COMMAND "${SCAN}" ${_args} -- ${ARGN} RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
  message("${_out}${_err}")
  if(NOT _rc EQUAL 0)
    _fail("a program holds a path of the machine that built it (baked_paths_scan exit ${_rc}):\n${_out}${_err}")
  endif()
endfunction()

function(_split_list var)
  string(REPLACE "|" ";" _l "${${var}}")
  set(${var} "${_l}" PARENT_SCOPE)
endfunction()

function(_run what)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
  if(NOT _rc EQUAL 0)
    _fail("${what} failed (${_rc}):\n${_out}${_err}")
  endif()
  set(_run_out "${_out}" PARENT_SCOPE)
  set(_run_err "${_err}" PARENT_SCOPE)
endfunction()

# the `ls -ln` listing of a file: its mode string, then its owner's number
function(_mode_owner path mode owner)
  execute_process(COMMAND ls -ln "${path}" RESULT_VARIABLE _rc OUTPUT_VARIABLE _l)
  if(NOT _rc EQUAL 0 OR NOT _l MATCHES "^([-a-zA-Z]+)[ ]+[0-9]+[ ]+([0-9]+)")
    _fail("cannot list ${path}: ${_l}")
  endif()
  set(${mode} "${CMAKE_MATCH_1}" PARENT_SCOPE)
  set(${owner} "${CMAKE_MATCH_2}" PARENT_SCOPE)
endfunction()

# ------------------------------------------------------------------------------------------------------------------------ programs
function(_case_programs)
  _split_list(PROGRAMS)
  _split_list(OPTIONAL)
  foreach(_p IN LISTS PROGRAMS)
    if(NOT EXISTS "${_p}")
      _fail("the program ${_p} is on the list and is not there: the build did not make it")
    endif()
  endforeach()
  if(DEFINED BIN_DIR AND EXISTS "${BIN_DIR}")
    file(GLOB _present "${BIN_DIR}/*")
    foreach(_f IN LISTS _present)
      get_filename_component(_name "${_f}" NAME)
      if(_name STREQUAL "basalt-build.paths" OR IS_DIRECTORY "${_f}")
        continue()
      endif()
      set(_listed FALSE)
      foreach(_p IN LISTS PROGRAMS OPTIONAL)
        if("${_p}" STREQUAL "${_f}" OR "${_p}" MATCHES "/${_name}$")
          set(_listed TRUE)
        endif()
      endforeach()
      if(NOT _listed)
        _fail("${_f} is in the programs' folder and on no list: put the new program on the list of cmake/tests_host.cmake (programs) or the optional one")
      endif()
    endforeach()
    foreach(_o IN LISTS OPTIONAL)
      if(EXISTS "${_o}")
        list(APPEND PROGRAMS "${_o}")
      endif()
    endforeach()
  endif()
  if(NOT PROGRAMS)
    _fail("no program on the list")
  endif()
  _assert_no_paths(${PROGRAMS})
endfunction()

# ------------------------------------------------------------------------------------------------------------------------ install
function(_case_install)
  _split_list(EXPECT)
  file(REMOVE_RECURSE "${WORK}")
  _run("cmake --install" "${CMAKE_COMMAND}" --install "${BUILD}" --prefix "${WORK}/prefix")
  file(GLOB_RECURSE _installed RELATIVE "${WORK}/prefix" "${WORK}/prefix/*")
  list(SORT _installed)
  list(SORT EXPECT)
  if(NOT "${_installed}" STREQUAL "${EXPECT}")
    list(JOIN _installed "\n  " _a)
    list(JOIN EXPECT "\n  " _e)
    _fail("the install holds other files than the list:\ninstalled:\n  ${_a}\nthe list:\n  ${_e}\n(a new installed file, a program above all, is put on the list on purpose; basalt-build.paths is never on it)")
  endif()
  set(_programs)
  foreach(_f IN LISTS _installed)
    if(_f MATCHES "^bin/")
      list(APPEND _programs "${WORK}/prefix/${_f}")
    endif()
  endforeach()
  if(_programs)
    _assert_no_paths(${_programs})
  endif()
endfunction()

# ------------------------------------------------------------------------------------------------------------------------ archive
function(_case_archive)
  file(REMOVE_RECURSE "${WORK}")
  file(MAKE_DIRECTORY "${WORK}/standin")
  foreach(_n basalt basalt-bench basalt-device basalt-vision)
    file(COPY_FILE "${PROGRAM}" "${WORK}/standin/${_n}")
  endforeach()
  file(WRITE "${WORK}/standin/basalt-build.paths" "source_root=${SOURCE}\nbin_dir=${WORK}/standin\n")
  file(READ "${SOURCE}/CMakeLists.txt" _top)
  if(NOT _top MATCHES "project\\(basalt VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
    _fail("no project version in ${SOURCE}/CMakeLists.txt")
  endif()
  _run("tools/package_release.py" "${PYTHON}" -I "${SOURCE}/tools/package_release.py" --tag "v${CMAKE_MATCH_1}" --platform linux-x64
       --root "${SOURCE}" --bin "${WORK}/standin" --out "${WORK}/dist")
  string(STRIP "${_run_out}" _archive)
  if(NOT EXISTS "${_archive}")
    _fail("the packager named no archive: ${_run_out}")
  endif()
  _run("listing the archive" "${CMAKE_COMMAND}" -E tar tf "${_archive}")
  string(REPLACE "\n" ";" _members "${_run_out}")
  set(_programs)
  foreach(_m IN LISTS _members)
    if(_m MATCHES "basalt-build\\.paths")
      _fail("the archive holds the record: ${_m}")
    endif()
    if(_m MATCHES "/bin/[^/]+$")
      list(APPEND _programs "${_m}")
    endif()
  endforeach()
  list(LENGTH _programs _n)
  if(NOT _n EQUAL 4)
    _fail("the archive holds ${_n} programs, not the four named by the packager: ${_programs}")
  endif()
  file(MAKE_DIRECTORY "${WORK}/unpacked")
  _run("unpacking the archive" "${CMAKE_COMMAND}" -E chdir "${WORK}/unpacked" "${CMAKE_COMMAND}" -E tar xf "${_archive}")
  file(GLOB _unpacked "${WORK}/unpacked/*/bin/*")
  _assert_no_paths(${_unpacked})
endfunction()

# ------------------------------------------------------------------------------------------------------------------------ image
function(_case_image)
  _split_list(NAMES)
  file(READ "${SOURCE}/Dockerfile" _text)
  string(REPLACE "\\\n" " " _text "${_text}")   # a COPY continued over lines is one instruction
  string(REPLACE "\n" ";" _lines "${_text}")
  set(_named)
  foreach(_l IN LISTS _lines)
    if(NOT _l MATCHES "^COPY --from=builder +(.*)$")
      continue()
    endif()
    string(REGEX REPLACE " +" " " _args "${CMAKE_MATCH_1}")
    string(REPLACE " " ";" _args "${_args}")
    list(POP_BACK _args _dest)
    foreach(_a IN LISTS _args)
      if(_a MATCHES "/build/bin/?$")
        _fail("the Dockerfile copies the folder ${_a}, which holds the record: copy the programs by name (${NAMES})")
      endif()
      if(_a MATCHES "/build/bin/([^/]+)$")
        list(APPEND _named "${CMAKE_MATCH_1}")
      endif()
    endforeach()
  endforeach()
  list(SORT _named)
  list(SORT NAMES)
  if(NOT "${_named}" STREQUAL "${NAMES}")
    _fail("the Dockerfile copies the programs [${_named}] and the list is [${NAMES}]: a new program is put on the list on purpose")
  endif()
  # the image carries what a release archive carries: tools/package_release.py has that list
  file(STRINGS "${SOURCE}/tools/package_release.py" _line REGEX "^EXECUTABLES = ")
  string(REGEX MATCHALL "basalt[a-z-]*" _released "${_line}")
  list(SORT _released)
  if(NOT "${_named}" STREQUAL "${_released}")
    _fail("the Dockerfile copies the programs [${_named}] and a release has [${_released}]")
  endif()
endfunction()

# ------------------------------------------------------------------------------------------------------------------------ record
function(_case_record)
  file(REMOVE_RECURSE "${WORK}")
  set(_bin "${WORK}/out/bin")
  set(_a "${WORK}/a.paths")
  set(_b "${WORK}/b.paths")
  file(WRITE "${_a}" "source_root=/one/source\nbin_dir=${_bin}\nvenv=/one/venv\n")
  file(WRITE "${_b}" "source_root=/two/source\nbin_dir=${_bin}\nvenv=/one/venv\n")
  set(_copy "${SOURCE}/cmake/copy_build_paths.cmake")
  # under umask 077 a file written by the step would be mode 0600; the record is read by whoever runs the programs
  set(_step sh -c "umask 077 && exec \"$0\" \"-DRECORD=$1\" \"-DBIN_DIR=$2\" -P \"$3\"" "${CMAKE_COMMAND}")

  _run("the first copy" ${_step} "${_a}" "${_bin}" "${_copy}")
  if(NOT EXISTS "${_bin}/basalt-build.paths")
    _fail("the step wrote no record beside the programs")
  endif()
  _mode_owner("${_bin}/basalt-build.paths" _mode _owner)
  execute_process(COMMAND id -u OUTPUT_VARIABLE _me OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _mode STREQUAL "-rw-r--r--" OR NOT _owner STREQUAL "${_me}")
    _fail("the record is ${_mode} owned by ${_owner}; wanted -rw-r--r-- owned by ${_me} whatever the umask")
  endif()
  file(READ "${_bin}/basalt-build.paths" _got)
  file(READ "${_a}" _want)
  if(NOT _got STREQUAL _want)
    _fail("the record beside the programs is not the one configure wrote:\n${_got}")
  endif()
  if(_run_err MATCHES "WARNING")
    _fail("a first copy warned: ${_run_err}")
  endif()
  if(EXISTS "${_bin}/basalt-build.paths.new")
    _fail("the step left basalt-build.paths.new behind")
  endif()

  _run("the same build again" ${_step} "${_a}" "${_bin}" "${_copy}")
  if(_run_err MATCHES "WARNING")
    _fail("a build that rewrote its own record warned: ${_run_err}")
  endif()

  _run("another build over it" ${_step} "${_b}" "${_bin}" "${_copy}")
  if(NOT _run_err MATCHES "named another build" OR NOT _run_err MATCHES "/one/source" OR NOT _run_err MATCHES "/two/source")
    _fail("replacing another build's record said nothing useful: ${_run_err}")
  endif()
  file(READ "${_bin}/basalt-build.paths" _got)
  file(READ "${_b}" _want)
  if(NOT _got STREQUAL _want)
    _fail("the record is not the second build's:\n${_got}")
  endif()

  # a link at the name is replaced, never followed
  file(WRITE "${WORK}/target.txt" "kept\n")
  file(REMOVE "${_bin}/basalt-build.paths")
  file(CREATE_LINK "${WORK}/target.txt" "${_bin}/basalt-build.paths" SYMBOLIC)
  _run("over a link" ${_step} "${_a}" "${_bin}" "${_copy}")
  if(IS_SYMLINK "${_bin}/basalt-build.paths")
    _fail("the record is still a link")
  endif()
  file(READ "${WORK}/target.txt" _t)
  if(NOT _t STREQUAL "kept\n")
    _fail("the file the link pointed to was written")
  endif()

  # the folder above holds a pyproject.toml: a source tree, which writes nothing into itself
  file(MAKE_DIRECTORY "${WORK}/tree")
  file(WRITE "${WORK}/tree/pyproject.toml" "[project]\n")
  _run("a source tree's bin" ${_step} "${_a}" "${WORK}/tree/bin" "${_copy}")
  if(EXISTS "${WORK}/tree/bin")
    _fail("the step wrote into a source tree")
  endif()
endfunction()

# ------------------------------------------------------------------------------------------------------------------------ scan
# The scanner's own rules: a path is found where it stands at a place where no longer path name can run into it.
function(_scan_case file after want)
  file(WRITE "${file}" "/a/source${after}")
  execute_process(COMMAND "${SCAN}" --path "/a/source" -- "${file}" RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
  message("${_out}${_err}")
  if(want EQUAL 1 AND NOT _rc EQUAL 1)
    _fail("the scanner did not find the path in ${file} (exit ${_rc})")
  endif()
  if(want EQUAL 0 AND NOT _rc EQUAL 0)
    _fail("the scanner found a path in ${file} where there is none (exit ${_rc})")
  endif()
endfunction()

function(_case_scan)
  file(REMOVE_RECURSE "${WORK}")
  file(MAKE_DIRECTORY "${WORK}")
  # the path at the end of a file, and followed by a character that cannot continue a path name: found
  _scan_case("${WORK}/end" "" 1)
  _scan_case("${WORK}/space" " " 1)
  _scan_case("${WORK}/quote" "\"" 1)
  _scan_case("${WORK}/colon" ":" 1)
  _scan_case("${WORK}/bracket" ")" 1)
  # the path continued by a longer path name: not found
  _scan_case("${WORK}/old" ".old" 0)
  _scan_case("${WORK}/digit" "2" 0)
endfunction()

# ------------------------------------------------------------------------------------------------------------------------ copy
function(_toolchain_args out)
  set(_t)
  if(DEFINED GENERATOR AND NOT "${GENERATOR}" STREQUAL "")
    list(APPEND _t -G "${GENERATOR}")
  endif()
  if(DEFINED CXX AND NOT "${CXX}" STREQUAL "")
    list(APPEND _t "-DCMAKE_CXX_COMPILER=${CXX}")
  endif()
  set(${out} "${_t}" PARENT_SCOPE)
endfunction()

# the folder the probe program names as the install root, run with the folder `dir` as it is (the program's own folder)
function(_root_of exe out err)
  execute_process(COMMAND "${exe}" RESULT_VARIABLE _rc OUTPUT_VARIABLE _o ERROR_VARIABLE _e)
  if(NOT _rc EQUAL 0)
    _fail("${exe} failed (${_rc}): ${_o}${_e}")
  endif()
  string(STRIP "${_o}" _o)
  set(${out} "${_o}" PARENT_SCOPE)
  set(${err} "${_e}" PARENT_SCOPE)
endfunction()

function(_same_folder a b what)
  file(REAL_PATH "${a}" _ra)
  file(REAL_PATH "${b}" _rb)
  if(NOT _ra STREQUAL _rb)
    _fail("${what}: got ${a}, wanted ${b}")
  endif()
endfunction()

function(_case_copy)
  file(REMOVE_RECURSE "${WORK}")
  file(MAKE_DIRECTORY "${WORK}/probe")
  file(WRITE "${WORK}/probe/probe_root.cpp"
    "#include \"basalt/platform/file.hpp\"\n#include <cstdio>\n"
    "int main() { std::printf(\"%s\\n\", basalt::platform::install_root().c_str()); return 0; }\n")
  file(WRITE "${WORK}/probe/CMakeLists.txt"
    "cmake_minimum_required(VERSION 3.24)\nproject(basalt_paths_probe CXX)\nset(CMAKE_CXX_STANDARD 20)\n"
    "include(\"${SOURCE}/cmake/platform.cmake\")\n"
    "add_executable(probe_root probe_root.cpp)\ntarget_link_libraries(probe_root PRIVATE platform)\n"
    "basalt_ship_to_bin(probe_root)\n")
  _toolchain_args(_tc)
  set(_build "${WORK}/probe-build")
  _run("configuring the probe" "${CMAKE_COMMAND}" -S "${WORK}/probe" -B "${_build}" ${_tc})
  _run("building the probe" "${CMAKE_COMMAND}" --build "${_build}" --parallel 3)

  # in place: the build wrote the record beside the program, and the program finds its source folder from it
  if(NOT EXISTS "${_build}/bin/basalt-build.paths")
    _fail("the build wrote no record beside the program in ${_build}/bin")
  endif()
  _root_of("${_build}/bin/probe_root" _root _err)
  _same_folder("${_root}" "${SOURCE}" "in place, the program finds the source folder of its build")
  if(NOT _err STREQUAL "")
    _fail("in place the program said something: ${_err}")
  endif()

  # the folder copied elsewhere (another machine, an image, a user's /usr/local/bin): the record is not believed
  file(COPY "${_build}/bin" DESTINATION "${WORK}/copied")
  _root_of("${WORK}/copied/bin/probe_root" _root _err)
  _same_folder("${_root}" "${WORK}/copied" "a copy of the programs' folder finds the folder above itself, not the source folder of the build")
  if(NOT _err MATCHES "written for another folder")
    _fail("the copy refused the record without saying so: ${_err}")
  endif()

  # the programs' folder anywhere else: the record goes beside the programs there
  _run("reconfiguring with the programs' folder elsewhere" "${CMAKE_COMMAND}" -S "${WORK}/probe" -B "${_build}"
       "-DBASALT_BIN_DIR=${WORK}/elsewhere/programs")
  _run("rebuilding" "${CMAKE_COMMAND}" --build "${_build}" --parallel 3)
  _root_of("${WORK}/elsewhere/programs/probe_root" _root _err)
  _same_folder("${_root}" "${SOURCE}" "programs in another folder find the source folder of their build")

  # a source tree's bin: the tree is found above it and no record is written
  file(MAKE_DIRECTORY "${WORK}/tree")
  file(WRITE "${WORK}/tree/pyproject.toml" "[project]\n")
  _run("reconfiguring with the programs in a source tree's bin" "${CMAKE_COMMAND}" -S "${WORK}/probe" -B "${_build}"
       "-DBASALT_BIN_DIR=${WORK}/tree/bin")
  _run("rebuilding for the tree" "${CMAKE_COMMAND}" --build "${_build}" --parallel 3)
  if(EXISTS "${WORK}/tree/bin/basalt-build.paths")
    _fail("a record was written into the source tree")
  endif()
  _root_of("${WORK}/tree/bin/probe_root" _root _err)
  _same_folder("${_root}" "${WORK}/tree" "in a source tree's bin the tree above is the root")
endfunction()

# ------------------------------------------------------------------------------------------------------------------------
if(NOT DEFINED CASE OR NOT COMMAND "_case_${CASE}")
  _fail("-DCASE= is one of programs, install, archive, image, record, copy, scan")
endif()
if(DEFINED PATHS)
  string(REPLACE "|" ";" PATHS "${PATHS}")
endif()
cmake_language(CALL "_case_${CASE}")
message("${_tag}: ok")

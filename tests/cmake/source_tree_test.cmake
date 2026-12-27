# tests/cmake/source_tree_test.cmake - a build writes into its build directory and never into the source tree.
#
#   cmake -DSOURCE=<checkout> -DWORK=<scratch dir> [-DGENERATOR=...] [-DCXX=...] [-DC=...] [-DPARALLEL=4]
#         -P tests/cmake/source_tree_test.cmake
#
# The files git knows of in SOURCE are copied to WORK/src, and every path in that copy is listed. Three builds and
# a test run then run out of the copy, each into its own directory under WORK:
#   1. the whole tree, host-only (BASALT_CUDA=OFF, BASALT_PYTHON_ENV=OFF, BUILD_TESTING=ON), configured and built;
#   2. a probe project that includes the copy's cmake/platform.cmake and ships one host executable with
#      basalt_ship_to_bin, the rule that places basalt, basalt-bench, basalt-device and basalt-vision. Those four only
#      exist in a CUDA build, which needs nvcc to configure at all; the probe runs the same rule with the host compiler;
#   3. a probe project that includes the copy's cmake/python_env.cmake, the server's Python environment (also CUDA
#      builds only), and builds its python_env target with a stub in place of uv. The stub makes the environment where
#      uv would: at $UV_PROJECT_ENVIRONMENT when that is set, else at <--project>/.venv. The rule hands uv the top
#      level's source directory, so this probe's source directory stands for the checkout: it holds the copy's
#      pyproject.toml and uv.lock, and it is listed before and after as the copy is;
#   4. a probe project that includes the copy's cmake/tests.cmake and registers two tests that run Python on the copy's
#      modules (tools/ and serve/), one through basalt_cpu_test and one through a bare add_test as
#      cmake/artifact_tools.cmake has; ctest runs them. The Python tests of a CUDA build (the serve and program drivers,
#      the converter and migration suites) need that build; these two import from the same trees the same way.
# The test fails, naming each path, when a listing differs. Each probe also has to find what it made in its own build
# directory (the executable, the environment's sync stamp, the imported modules' bytecode), so a rule that wrote
# nowhere cannot pass. Without a Python on PATH, step 4 is left out and the test says so.
#
# Without git or outside a checkout there is nothing to copy from, and the test says so and is skipped.

cmake_minimum_required(VERSION 3.24)

foreach(_var SOURCE WORK)
  if(NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
    message(FATAL_ERROR "source_tree_test: -D${_var}= is required")
  endif()
endforeach()
if(NOT DEFINED PARALLEL OR "${PARALLEL}" STREQUAL "")
  set(PARALLEL 4)
endif()
set(_tag "source_tree_test")

# the generator and compilers of the build that runs this test, so the nested builds need nothing else
set(_toolchain)
if(DEFINED GENERATOR AND NOT "${GENERATOR}" STREQUAL "")
  list(APPEND _toolchain -G "${GENERATOR}")
endif()
if(DEFINED CXX AND NOT "${CXX}" STREQUAL "")
  list(APPEND _toolchain "-DCMAKE_CXX_COMPILER=${CXX}")
endif()
if(DEFINED C AND NOT "${C}" STREQUAL "")
  list(APPEND _toolchain "-DCMAKE_C_COMPILER=${C}")
endif()

find_program(_git git)
if(NOT _git)
  message("${_tag}: skipped: git is not on PATH, so the checkout's files cannot be listed")
  return()
endif()
execute_process(COMMAND "${_git}" -C "${SOURCE}" -c core.quotePath=false ls-files --cached
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _listed ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
  message("${_tag}: skipped: ${SOURCE} is not a git checkout (${_err})")
  return()
endif()

set(_copy "${WORK}/src")
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${_copy}")

# one name a line, unquoted (core.quotePath=false); a ';' in a name is escaped before the lines become a CMake list
string(REPLACE ";" "\\;" _listed "${_listed}")
string(REPLACE "\n" ";" _files "${_listed}")
set(_copied 0)
foreach(_rel IN LISTS _files)
  if(_rel STREQUAL "" OR NOT EXISTS "${SOURCE}/${_rel}" OR IS_DIRECTORY "${SOURCE}/${_rel}")
    continue()   # deleted in the work tree, or a submodule
  endif()
  get_filename_component(_dir "${_copy}/${_rel}" DIRECTORY)
  file(MAKE_DIRECTORY "${_dir}")
  file(COPY_FILE "${SOURCE}/${_rel}" "${_copy}/${_rel}" ONLY_IF_DIFFERENT)
  math(EXPR _copied "${_copied} + 1")
endforeach()
if(NOT EXISTS "${_copy}/CMakeLists.txt" OR NOT EXISTS "${_copy}/cmake/platform.cmake")
  message(FATAL_ERROR "${_tag}: the copy of ${SOURCE} has no CMakeLists.txt or cmake/platform.cmake (${_copied} files copied)")
endif()

function(_list_tree out dir)
  file(GLOB_RECURSE _paths LIST_DIRECTORIES true RELATIVE "${dir}" "${dir}/*")
  list(SORT _paths)
  set(${out} "${_paths}" PARENT_SCOPE)
endfunction()
# fails, naming each path, when the listing of `dir` is not `before`
function(_same_tree dir before)
  _list_tree(_after "${dir}")
  set(_appeared ${_after})
  if(before)
    list(REMOVE_ITEM _appeared ${before})
  endif()
  set(_vanished ${before})
  if(_after)
    list(REMOVE_ITEM _vanished ${_after})
  endif()
  if(_appeared OR _vanished)
    list(JOIN _appeared "\n  " _a)
    list(JOIN _vanished "\n  " _v)
    message(FATAL_ERROR "${_tag}: the builds changed the source tree ${dir}\n"
                        "appeared:\n  ${_a}\nvanished:\n  ${_v}")
  endif()
endfunction()
_list_tree(_before "${_copy}")
list(LENGTH _before _n_before)
message("${_tag}: ${_copied} files copied from ${SOURCE}; ${_n_before} paths in the copy")

function(_run what)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "${_tag}: ${what} failed (${_rc}):\n${_out}")
  endif()
endfunction()

# 1. the whole tree, host-only
set(_build "${WORK}/build")
_run("configuring the host-only tree" "${CMAKE_COMMAND}" -S "${_copy}" -B "${_build}" ${_toolchain}
     -DBASALT_CUDA=OFF -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON)
_run("building the host-only tree" "${CMAKE_COMMAND}" --build "${_build}" --parallel ${PARALLEL})

# 2. the shipped-executable rule, on a host executable
set(_probe_src "${WORK}/probe")
set(_probe_build "${WORK}/probe-build")
file(MAKE_DIRECTORY "${_probe_src}")
file(WRITE "${_probe_src}/probe.cpp" "int main() { return 0; }\n")
file(WRITE "${_probe_src}/CMakeLists.txt"
  "cmake_minimum_required(VERSION 3.24)\n"
  "project(basalt_ship_probe CXX)\n"
  "set(CMAKE_CXX_STANDARD 20)\n"
  "include(\"${_copy}/cmake/platform.cmake\")\n"
  "add_executable(basalt-ship-probe probe.cpp)\n"
  "basalt_ship_to_bin(basalt-ship-probe)\n")
_run("configuring the basalt_ship_to_bin probe" "${CMAKE_COMMAND}" -S "${_probe_src}" -B "${_probe_build}" ${_toolchain})
_run("building the basalt_ship_to_bin probe" "${CMAKE_COMMAND}" --build "${_probe_build}" --target basalt-ship-probe)

# 3. the server's Python environment, with a stub for uv (no network, no download)
set(_env_src "${WORK}/env-probe")
set(_env_build "${WORK}/env-probe-build")
set(_stub_dir "${WORK}/uv-stub")
file(MAKE_DIRECTORY "${_env_src}" "${_stub_dir}")
file(COPY_FILE "${_copy}/pyproject.toml" "${_env_src}/pyproject.toml")
file(COPY_FILE "${_copy}/uv.lock" "${_env_src}/uv.lock")
file(WRITE "${_env_src}/CMakeLists.txt"
  "cmake_minimum_required(VERSION 3.24)\n"
  "project(basalt_env_probe CXX)\n"
  "set(CMAKE_CXX_STANDARD 20)\n"
  "include(\"${_copy}/cmake/platform.cmake\")\n"
  "include(\"${_copy}/cmake/python_env.cmake\")\n")
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
  set(_stub "${_stub_dir}/uv.cmd")
  file(WRITE "${_stub}"
    "@echo off\r\nsetlocal\r\nset \"project=.\"\r\n"
    ":next\r\nif \"%~1\"==\"\" goto made\r\nif \"%~1\"==\"--project\" set \"project=%~2\"\r\nshift\r\ngoto next\r\n"
    ":made\r\nset \"env=%project%\\.venv\"\r\nif defined UV_PROJECT_ENVIRONMENT set \"env=%UV_PROJECT_ENVIRONMENT%\"\r\n"
    "mkdir \"%env%\" 2>nul\r\ntype nul > \"%env%\\pyvenv.cfg\"\r\n")
else()
  set(_stub "${_stub_dir}/uv")
  file(WRITE "${_stub}"
    "#!/bin/sh\n"
    "# stands in for uv: `sync --project DIR` makes the environment where uv does, and nothing else\n"
    "project=. prev=\n"
    "for a in \"$@\"; do [ \"$prev\" = --project ] && project=$a; prev=$a; done\n"
    "env=\${UV_PROJECT_ENVIRONMENT:-$project/.venv}\n"
    "mkdir -p \"$env\" && : > \"$env/pyvenv.cfg\"\n")
  file(CHMOD "${_stub}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE)
endif()
_list_tree(_env_before "${_env_src}")
_run("configuring the python_env probe" "${CMAKE_COMMAND}" -S "${_env_src}" -B "${_env_build}" ${_toolchain}
     "-DBASALT_UV=${_stub}")
_run("building the python_env probe" "${CMAKE_COMMAND}" --build "${_env_build}" --target python_env)

# 4. Python run by ctest, on the copy's modules
find_program(_python NAMES python3 python)
set(_test_build "${WORK}/test-probe-build")
if(_python)
  set(_test_src "${WORK}/test-probe")
  file(MAKE_DIRECTORY "${_test_src}")
  file(WRITE "${_test_src}/imports.py"
    "import sys\n"
    "root = sys.argv[1]\n"
    "sys.path[:0] = [root, root + '/tools']\n"
    "import importlib\n"
    "for name in sys.argv[2:]:\n"
    "    importlib.import_module(name)\n")
  file(WRITE "${_test_src}/CMakeLists.txt"
    "cmake_minimum_required(VERSION 3.24)\n"
    "project(basalt_test_probe NONE)\n"
    "enable_testing()\n"
    "include(\"${_copy}/cmake/tests.cmake\")\n"
    "basalt_cpu_test(NAME python_labelled COMMAND \"${_python}\" \"${_test_src}/imports.py\" \"${_copy}\"\n"
    "                model_file WORKING_DIRECTORY \"${_copy}\")\n"
    "add_test(NAME python_bare COMMAND \"${_python}\" \"${_test_src}/imports.py\" \"${_copy}\"\n"
    "         serve.flag_table serve.util.config_json migrations.config_v1_to_v2 WORKING_DIRECTORY \"${_copy}\")\n")
  _run("configuring the Python test probe" "${CMAKE_COMMAND}" -S "${_test_src}" -B "${_test_build}" ${_toolchain})
  get_filename_component(_cmake_bin "${CMAKE_COMMAND}" DIRECTORY)
  find_program(_ctest NAMES ctest HINTS "${_cmake_bin}")
  # this test runs under ctest itself, whose own PYTHONPYCACHEPREFIX would otherwise hide what the probe's tests set
  _run("running the Python test probe" "${CMAKE_COMMAND}" -E env --unset=PYTHONPYCACHEPREFIX
       --unset=PYTHONDONTWRITEBYTECODE "${_ctest}" --test-dir "${_test_build}" --output-on-failure)
else()
  message("${_tag}: no python3 or python on PATH: the ctest run of Python (step 4) is left out")
endif()

_same_tree("${_copy}" "${_before}")
_same_tree("${_env_src}" "${_env_before}")

# the probe's executable is in its build directory: the rule placed it somewhere, and not in the sources
file(GLOB_RECURSE _probe_exe "${_probe_build}/*basalt-ship-probe" "${_probe_build}/*basalt-ship-probe.exe")
list(FILTER _probe_exe EXCLUDE REGEX "/CMakeFiles/")
if(NOT _probe_exe)
  message(FATAL_ERROR "${_tag}: basalt_ship_to_bin put basalt-ship-probe nowhere under ${_probe_build}")
endif()
# the environment's stamp (written after uv sync) is in the probe's build directory
file(GLOB_RECURSE _env_stamp "${_env_build}/*.basalt-synced")
if(NOT _env_stamp)
  message(FATAL_ERROR "${_tag}: python_env made its environment nowhere under ${_env_build}")
endif()
# the bytecode of the copy's modules the two tests imported is under the test probe's build directory
set(_n_pyc 0)
if(_python)
  file(GLOB_RECURSE _all_pyc "${_test_build}/*.pyc")
  foreach(_module tools/model_file tools/migrations/config_v1_to_v2)
    set(_pyc ${_all_pyc})
    list(FILTER _pyc INCLUDE REGEX "/src/${_module}\\.[^/]*\\.pyc$")
    if(NOT _pyc)
      message(FATAL_ERROR "${_tag}: no bytecode of ${_module}.py under ${_test_build}: the Python the tests ran "
                          "wrote it elsewhere, or did not import it")
    endif()
  endforeach()
  list(LENGTH _all_pyc _n_pyc)
endif()
message("${_tag}: ${_n_before} paths in the copy before and after; the probe is at ${_probe_exe}, the environment's "
        "stamp at ${_env_stamp}; ${_n_pyc} bytecode files under ${_test_build}")

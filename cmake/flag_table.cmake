# data/flags.toml declares every flag once. tools/flags/gen.py writes the engine's rows and help text from it
# (include/basalt/model/flag_table.inc, src/program/cli/flag_help.inc) and they are committed, so the build needs no
# Python. An engine built from rows older than the table would disagree with the server, which reads the table itself:
# the rows carry the table's SHA-256 and a table they were not written from stops the configure.
set(_flag_table ${CMAKE_CURRENT_SOURCE_DIR}/data/flags.toml)
set(_flag_rows ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/model/flag_table.inc)
file(SHA256 ${_flag_table} _flag_table_sha)
file(STRINGS ${_flag_rows} _flag_rows_stamp REGEX "^// table sha256 " LIMIT_COUNT 1)
if(NOT _flag_rows_stamp STREQUAL "// table sha256 ${_flag_table_sha}")
  message(FATAL_ERROR "include/basalt/model/flag_table.inc was not written from this data/flags.toml: "
                      "run python3 tools/flags/gen.py and commit what it writes")
endif()
# a row's masks hold a bit per model in the order of BASALT_BUILTIN_MODELS: rows written for another list are stale too
string(REPLACE ";" "," _flag_models "${BASALT_BUILTIN_MODELS}")
string(SHA256 _flag_models_sha "${_flag_models}")
file(STRINGS ${_flag_rows} _flag_models_stamp REGEX "^// models sha256 " LIMIT_COUNT 1)
if(NOT _flag_models_stamp STREQUAL "// models sha256 ${_flag_models_sha}")
  message(FATAL_ERROR "include/basalt/model/flag_table.inc was written for another list of models than "
                      "cmake/models.cmake's: run python3 tools/flags/gen.py and commit what it writes")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_flag_table} ${_flag_rows})

# The check above reads one stamp of one file. Every file written from data/flags.toml (the engine's rows, the help text, the Vulkan backend's flag classes, the docs, the schema) must be what
# tools/flags/gen.py writes from it now: the test runs the generator's own `--check`. It needs a Python with tomllib (3.11 or later) and nothing installed; without one it skips, by its name.
if(BUILD_TESTING)
  find_program(_flag_files_python NAMES python3 python)
  set(_flag_files_ok OFF)
  if(_flag_files_python)
    execute_process(COMMAND ${_flag_files_python} -c "import tomllib" RESULT_VARIABLE _flag_files_probe OUTPUT_QUIET ERROR_QUIET)
    if(_flag_files_probe EQUAL 0)
      set(_flag_files_ok ON)
    endif()
  endif()
  if(_flag_files_ok)
    set(_flag_files_command ${_flag_files_python} -B ${CMAKE_CURRENT_SOURCE_DIR}/tools/flags/gen.py --check)
  else()
    set(_flag_files_command ${CMAKE_COMMAND} -E echo "SKIP flag_files_current: no python3 with tomllib (3.11 or later) was found")
  endif()
  if(COMMAND basalt_cpu_test)
    basalt_cpu_test(NAME flag_files_current COMMAND ${_flag_files_command})
  else()
    add_test(NAME flag_files_current COMMAND ${_flag_files_command})
    set_tests_properties(flag_files_current PROPERTIES LABELS cpu)
  endif()
  set_tests_properties(flag_files_current PROPERTIES SKIP_REGULAR_EXPRESSION "^SKIP flag_files_current" TIMEOUT 120)
endif()

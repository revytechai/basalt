# cmake/copy_build_paths.cmake - the build's last step for the record basalt-build.paths: copies the file configure wrote
# (cmake/platform.cmake) beside the programs, mode 0644 whatever the umask, so a program run from its build folder finds
# the source tree and the Python environment of its own build (src/platform/build_paths.cpp reads it there, and believes it only
# when it names that very folder).
#
#   cmake -DRECORD=<build>/build-paths/basalt-build.paths -DBIN_DIR=<the programs' folder> -P cmake/copy_build_paths.cmake
#
# Nothing is written into a source tree: when the folder above BIN_DIR holds a pyproject.toml (BASALT_BIN_DIR=<source>/bin)
# the programs find the tree there and need no record. A record already there that names another source tree or another
# environment (another build's, left in a folder two builds share) is replaced, and the line says so.
if(NOT DEFINED RECORD OR NOT DEFINED BIN_DIR)
  message(FATAL_ERROR "copy_build_paths: -DRECORD= and -DBIN_DIR= are required")
endif()
cmake_path(GET BIN_DIR PARENT_PATH _above)
if(EXISTS "${_above}/pyproject.toml")
  return()
endif()

file(READ "${RECORD}" _new)
set(_dest "${BIN_DIR}/basalt-build.paths")
if(EXISTS "${_dest}" AND NOT IS_SYMLINK "${_dest}")
  file(READ "${_dest}" _old)
  foreach(_key source_root venv)
    set(_was)
    set(_now)
    if(_old MATCHES "(^|\n)${_key}=([^\n]*)")
      set(_was "${CMAKE_MATCH_2}")
    endif()
    if(_new MATCHES "(^|\n)${_key}=([^\n]*)")
      set(_now "${CMAKE_MATCH_2}")
    endif()
    if(NOT "${_was}" STREQUAL "${_now}")
      message(WARNING "basalt: ${_dest} named another build (${_key}=${_was}); it now names this one (${_key}=${_now})")
    endif()
  endforeach()
endif()

# written beside the final name and renamed over it, so a program never reads half a file, and a link at the final name is replaced, not followed
file(MAKE_DIRECTORY "${BIN_DIR}")
set(_tmp "${BIN_DIR}/basalt-build.paths.new")
file(WRITE "${_tmp}" "${_new}")
file(CHMOD "${_tmp}" PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)
file(RENAME "${_tmp}" "${_dest}")

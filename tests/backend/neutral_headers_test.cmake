# tests/backend/neutral_headers_test.cmake - the backend-neutral layer names no vendor API and no product name.
#
# Run as: cmake -DSOURCE=<repo> -DTARGETS="<dir or file>|..." [-DNAME_TARGETS="<dir or file>|..." -DPRODUCT=<word>]
#         -P neutral_headers_test.cmake
# TARGETS: every line of every file is read (a directory's own files: the folders below src/backend are the backends themselves); a vendor runtime call, a vendor type, a shader word or a compiler name fails
# the run. The backend names themselves ("cuda", "vulkan") are data the policy table holds and are not API words, so a bare
# lowercase name passes where a runtime call (cuda followed by a letter or underscore) does not. The loader's environment
# variables (VK_LOADER_DEBUG) are words for the user and pass too.
# NAME_TARGETS (directories are read recursively, file names too): the lowercase PRODUCT word may appear only as the
# namespace, as a qualified name (`product::`) and as a path (`product/`), so the layer can be renamed by changing those
# and nothing else. A name shown to a user comes from one constant, which this repository does not have yet; the layer
# adds none and prints none.
# A list given as a test's -D argument is split at its semicolons by the test registration (ctest then hands each piece to
# cmake -P as its own argument, and only the first stays in the variable), so lists are written with "|" and read here.
string(REPLACE "|" ";" TARGETS "${TARGETS}")
string(REPLACE "|" ";" NAME_TARGETS "${NAME_TARGETS}")
set(_api_pattern "cuda[A-Za-z0-9_]|CUDA|Vk[A-Za-z]|vk[A-Z]|vk::|VK_(SUCCESS|TIMEOUT|NOT_READY|NULL|ERROR_|STRUCTURE_|API_|EXT_|KHR_|NV_|BUFFER_|MEMORY_|QUEUE_|DEVICE_)|Spv[A-Z]|SPIR|nvcc|cublas|__global__|__device__|__shared__")

function(_collect out recursive)
  set(_files "")
  foreach(_t IN LISTS ARGN)
    if(IS_DIRECTORY "${SOURCE}/${_t}")
      set(_globs hpp cpp h cu cuh comp)
      set(_found "")
      foreach(_g IN LISTS _globs)
        if(recursive)
          file(GLOB_RECURSE _one "${SOURCE}/${_t}/*.${_g}")
        else()
          file(GLOB _one "${SOURCE}/${_t}/*.${_g}")
        endif()
        list(APPEND _found ${_one})
      endforeach()
      list(APPEND _files ${_found})
    elseif(EXISTS "${SOURCE}/${_t}")
      list(APPEND _files "${SOURCE}/${_t}")
    else()
      message(FATAL_ERROR "neutral_headers_test: ${_t} does not exist")
    endif()
  endforeach()
  set(${out} "${_files}" PARENT_SCOPE)
endfunction()

_collect(_api_files OFF ${TARGETS})
_collect(_name_files ON ${NAME_TARGETS})
list(LENGTH _api_files _na)
list(LENGTH _name_files _nn)
if(_na EQUAL 0 AND _nn EQUAL 0)
  message(FATAL_ERROR "neutral_headers_test: no files to read")
endif()

set(_hits 0)
foreach(_f IN LISTS _api_files)
  file(STRINGS "${_f}" _lines REGEX "${_api_pattern}")
  foreach(_l IN LISTS _lines)
    message(SEND_ERROR "neutral_headers_test: ${_f}: ${_l}")
    math(EXPR _hits "${_hits} + 1")
  endforeach()
endforeach()

if(_nn GREATER 0)
  if(NOT PRODUCT)
    message(FATAL_ERROR "neutral_headers_test: NAME_TARGETS needs -DPRODUCT=<word>")
  endif()
  foreach(_f IN LISTS _name_files)
    get_filename_component(_base "${_f}" NAME)
    if(_base MATCHES "${PRODUCT}")
      message(SEND_ERROR "neutral_headers_test: file name ${_f} holds the product name")
      math(EXPR _hits "${_hits} + 1")
    endif()
    file(STRINGS "${_f}" _lines REGEX "${PRODUCT}")
    foreach(_l IN LISTS _lines)
      set(_rest "${_l}")
      # the three places the word may stand: the namespace, a qualified name and a path
      string(REGEX REPLACE "namespace ${PRODUCT}" "" _rest "${_rest}")
      string(REGEX REPLACE "${PRODUCT}::" "" _rest "${_rest}")
      string(REGEX REPLACE "${PRODUCT}/" "" _rest "${_rest}")
      if(_rest MATCHES "${PRODUCT}")
        message(SEND_ERROR "neutral_headers_test: ${_f}: the product name outside namespace and path: ${_l}")
        math(EXPR _hits "${_hits} + 1")
      endif()
    endforeach()
  endforeach()
endif()

if(_hits GREATER 0)
  message(FATAL_ERROR "neutral_headers_test: ${_hits} hit(s) in ${_na} api file(s) and ${_nn} name file(s)")
endif()
message(STATUS "neutral_headers_test: ${_na} api file(s) and ${_nn} name file(s) clean")

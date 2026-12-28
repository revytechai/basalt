# The models a build contains. Adding a model is one word in BASALT_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace basalt::models::<arch>, with make_adapter()), gated by
# `if(BASALT_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(BASALT_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next mistral5 museglimmer)

# Deprecated architectures remain available by explicit selection. Give each a successor for the loader diagnostic.
set(BASALT_DEPRECATED_MODELS qwen35moe)
set(BASALT_SUCCESSOR_qwen35moe "Qwen4-35B-A3B (qwen4exp)")

# BASALT_MODELS defaults to "all", which picks up new non-deprecated models automatically.
# The cache keeps the word, not the list: a list would stay in the folder and leave every newer model out. A folder that
# already holds a value keeps it.
set(BASALT_MODELS all CACHE STRING
    "Models to build: all (the default), a semicolon list from: ${BASALT_BUILTIN_MODELS}, or both")
string(REPLACE ";" ", " _basalt_valid "${BASALT_BUILTIN_MODELS}")
if(NOT BASALT_MODELS)
  message(FATAL_ERROR "BASALT_MODELS is empty: leave it out to build the default models, or give a semicolon list from: "
                      "${_basalt_valid} (quote the list, as in \"-DBASALT_MODELS=qwen4exp;deepseek41\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure. "all" may stand in a list:
# "all;qwen35moe" is the default models and that one, which is what a release holds.
if("all" IN_LIST BASALT_MODELS)
  set(_basalt_default ${BASALT_BUILTIN_MODELS})
  list(REMOVE_ITEM _basalt_default ${BASALT_DEPRECATED_MODELS})
  list(REMOVE_ITEM BASALT_MODELS all)
  set(BASALT_MODELS ${_basalt_default} ${BASALT_MODELS})
endif()
# A build without CUDA holds only the models whose adapter compiles without it. A model joins this list with its other backend.
# qwen4exp: its adapter describes the pack, and Qwen4-35B-A3B starts on the Vulkan backend (src/models/qwen4a3b).
# (DEFINED: a script that asks this file for the models of a list, as tools/test_release_models.py does, has no such option and gets the whole list.)
set(BASALT_MODELS_WITHOUT_CUDA qwen4exp)
if(DEFINED BASALT_CUDA AND NOT BASALT_CUDA)
  foreach(_m IN LISTS BASALT_MODELS)
    if(NOT "$CACHE{BASALT_MODELS}" STREQUAL "all" AND NOT _m IN_LIST BASALT_MODELS_WITHOUT_CUDA)
      message(FATAL_ERROR "BASALT_MODELS names '${_m}', which needs CUDA, and this build has none (BASALT_CUDA=OFF). "
                          "Models without CUDA: '${BASALT_MODELS_WITHOUT_CUDA}'")
    endif()
  endforeach()
  set(BASALT_MODELS "${BASALT_MODELS_WITHOUT_CUDA}")   # quoted: an empty list must hide the cache entry, not unset this
endif()

list(REMOVE_DUPLICATES BASALT_MODELS)
foreach(_m IN LISTS BASALT_MODELS)
  if(NOT _m IN_LIST BASALT_BUILTIN_MODELS)
    message(FATAL_ERROR "BASALT_MODELS names '${_m}', which is not a Basalt model. Valid: all, ${_basalt_valid}")
  endif()
endforeach()

foreach(_m IN LISTS BASALT_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST BASALT_MODELS)
    set(BASALT_MODEL_${_up} ON)
  else()
    set(BASALT_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "basalt: models ${BASALT_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_basalt_registrations "")
foreach(_m IN LISTS BASALT_MODELS)
  string(APPEND _basalt_registrations "BASALT_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_basalt_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _basalt_known "${BASALT_BUILTIN_MODELS}")
string(REPLACE ";" "," _basalt_built "${BASALT_MODELS}")

set(_basalt_successors "")
foreach(_m IN LISTS BASALT_DEPRECATED_MODELS)
  if(NOT _m IN_LIST BASALT_BUILTIN_MODELS OR NOT BASALT_SUCCESSOR_${_m})
    message(FATAL_ERROR "Deprecated model '${_m}' needs a built-in architecture and successor")
  endif()
  string(APPEND _basalt_successors "{\"${_m}\", \"${BASALT_SUCCESSOR_${_m}}\"},\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/deprecated_models.inc CONTENT "${_basalt_successors}" @ONLY)

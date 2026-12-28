# tests/program/no_cuda_real_pack_test.cmake - Qwen4-35B-A3B through the program of a build without CUDA, end to end: the one-shot run and the
# engine's serve protocol give the same greedy tokens as each other and as the model's own test tool.
# Run as: cmake -DPROGRAM=<basalt> -DTOOL=<model_run> -DIDS=<prose.ids> -P no_cuda_real_pack_test.cmake, with BASALT_QWEN4_PACK naming the pack.
# Skipped without that pack (34 GB; on a CPU Vulkan driver this takes several minutes and about 20 GB of memory).
set(_pack "$ENV{BASALT_QWEN4_PACK}")
if("${_pack}" STREQUAL "" OR NOT EXISTS "${_pack}")
  message(STATUS "SKIP: BASALT_QWEN4_PACK names no pack")   # the test's SKIP_REGULAR_EXPRESSION
  return()
endif()
file(READ "${IDS}" _all)   # natural text, 128 ids: the first 16 are the prompt
string(REGEX MATCHALL "[0-9]+" _all "${_all}")
list(SUBLIST _all 0 16 _ids)
string(REPLACE ";" "," _ids "${_ids}")
set(_n 8)
set(_common --model "${_pack}" --backend vulkan --device 0 --max-context 4096)   # --device 0 names the device: a CPU implementation (lavapipe) runs only when it is named

function(tokens_of text out)
  string(REGEX MATCHALL "(^|\n)T [0-9]+" _t "${text}")
  string(REGEX REPLACE "[^0-9;]" "" _t "${_t}")
  set(${out} "${_t}" PARENT_SCOPE)
endfunction()

execute_process(COMMAND "${PROGRAM}" ${_common} --tokens ${_ids} --max-new ${_n} RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
tokens_of("${_out}" _generate)
list(LENGTH _generate _count)
if(NOT _rc EQUAL 0 OR NOT _count EQUAL ${_n})
  message(FATAL_ERROR "generate: exit ${_rc}, ${_count} tokens:\n${_out}${_err}")
endif()
message(STATUS "generate: ${_generate}")

# no seed in the request, as an ordinary client sends it
set(_file "${CMAKE_CURRENT_BINARY_DIR}/no_cuda_serve.out")
file(REMOVE "${_file}")
execute_process(COMMAND "${CMAKE_COMMAND}" "-DREQUEST=GEN ${_n} temperature=0 ${_ids}" "-DOUT=${_file}" -P "${CMAKE_CURRENT_LIST_DIR}/no_cuda_serve_feed.cmake"
                COMMAND "${PROGRAM}" --serve ${_common} OUTPUT_FILE "${_file}" RESULTS_VARIABLE _rc ERROR_VARIABLE _err)
file(READ "${_file}" _out)
tokens_of("${_out}" _serve)
if(NOT "${_rc}" STREQUAL "0;0" OR NOT "${_out}" MATCHES "\nREADY" OR NOT "${_out}" MATCHES "\nDONE ${_n} ")
  message(FATAL_ERROR "serve: exit ${_rc}:\n${_out}${_err}")
endif()
message(STATUS "serve:    ${_serve}")
if(NOT "${_serve}" STREQUAL "${_generate}")
  message(SEND_ERROR "serve's tokens differ from generate's")
endif()

# every expert on the card, as the program places them: a host expert rounds differently and may change a greedy pick
execute_process(COMMAND "${TOOL}" "${_pack}" --card-slots 256 --tokens ${_ids} --max-new ${_n} --max-cells 4096 --prefill-chunk 16 --sync-timeout-s 600
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
message(STATUS "tool, exit ${_rc}:\n${_out}")
string(REPLACE ";" " " _want "${_generate}")
if(NOT _rc EQUAL 0 OR NOT "${_out}" MATCHES "(^|[^0-9 ]) *${_want} *(\n|$)")   # the whole list, no token before or after
  message(SEND_ERROR "the test tool's tokens are not '${_want}':\n${_out}${_err}")
endif()

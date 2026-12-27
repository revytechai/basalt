# tests/offload/temp_dir_run.cmake - two processes of temp_dir_test at once, with the same clock value: cmake -DPROGRAM=<temp_dir_test> -P temp_dir_run.cmake
execute_process(COMMAND ${PROGRAM} first COMMAND ${PROGRAM} second RESULTS_VARIABLE _rcs OUTPUT_VARIABLE _out ERROR_VARIABLE _err TIMEOUT 50)
message("${_out}${_err}")
if(NOT "${_rcs}" STREQUAL "0;0")
  message(FATAL_ERROR "temp_dir_run: exit codes ${_rcs}")
endif()

# tests/program/no_cuda_link_test.cmake - a program of a build without CUDA must not need a CUDA library to start, nor the Vulkan loader, which it opens at run time.
# Run as: cmake -DREADELF=<readelf> -DPROGRAM=<file> -P no_cuda_link_test.cmake
# It reads the libraries the file names itself (its NEEDED entries), so a machine that happens to have CUDA does not hide one.
execute_process(COMMAND "${READELF}" -d "${PROGRAM}" RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "readelf -d ${PROGRAM} failed (${_rc}): ${_err}")
endif()
string(REGEX MATCHALL "\\(?NEEDED\\)?[^\n]*\\[[^]\n]+\\]" _needed "${_out}")
if(NOT _needed)
  message(FATAL_ERROR "no NEEDED entry was read from ${PROGRAM}: the check read nothing\n${_out}")
endif()
foreach(_n IN LISTS _needed)
  message(STATUS "${_n}")
  if(_n MATCHES "cud[a]|cudnn|cublas|cufft|cusolver|cusparse|curand|cufile|npp|nvjitlink|nccl|nvidia|nvrtc|vulkan")
    message(SEND_ERROR "${PROGRAM} needs a GPU library to start: ${_n}")
  endif()
endforeach()

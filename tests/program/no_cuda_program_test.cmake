# tests/program/no_cuda_program_test.cmake - the `basalt` of a build without CUDA (BASALT_CUDA=OFF): what it answers and how it refuses.
# Run as: cmake -DPROGRAM=<basalt> -DREADER=<pack_reader_test> -DDATA=<data/profiles> -DPACK=<file> -P no_cuda_program_test.cmake
# Each case fixes the exit code and the words, so a crash, a hang-up or another refusal does not pass for this one. No driver is needed:
# the Vulkan loader is pointed at none, so what a machine has does not decide the answers.
set(ENV{VK_ICD_FILENAMES} "/nonexistent")
set(ENV{VK_DRIVER_FILES} "/nonexistent")

function(expect name code pattern)
  execute_process(COMMAND "${PROGRAM}" ${ARGN} RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err TIMEOUT 120)
  if(NOT "${_rc}" STREQUAL "${code}")
    message(SEND_ERROR "${name}: exit '${_rc}', not ${code}:\n${_out}${_err}")
  elseif(NOT "${_out}${_err}" MATCHES "${pattern}")
    message(SEND_ERROR "${name}: the output does not match '${pattern}':\n${_out}${_err}")
  else()
    message(STATUS "${name}: ok")
  endif()
endfunction()

expect("--version" 0 "^v[0-9]+\\.[0-9]+\\.[0-9]+" --version)
expect("--list-flags" 0 "(^|\n)--list-backends(\r?\n|$)" --list-flags)
expect("--help" 0 "--backend auto\\|cuda\\|vulkan" --help)
# a backend this build does not hold is refused, not replaced by another one
expect("--backend cuda" 2 "cuda: not compiled in" --backend cuda)
# the settings that choose CUDA cards name what they are and what to use instead
expect("--gpu 1" 2 "without CUDA[^\n]*--device" --gpu 1)
expect("--gpu 0,1" 2 "without CUDA[^\n]*--device" --gpu 0,1)
expect("--gpu 0 --gpu-mode split" 2 "without CUDA[^\n]*--device" --gpu 0 --gpu-mode split)
# but not the first card of this program's own plan, which the server passes back to it: the start goes on to the backend
expect("--gpu 0" 2 "no backend can run" --gpu 0)
# the dry run basalt-bench reads the model's facts from: the JSON, with no CUDA card in it
expect("--gpu-plan" 0 "\"cards\":\\[\\][^\n]*\"visible_count\":0" --gpu-plan)
# doctor does not ask for an NVIDIA driver or cuBLAS; with no backend it says so
execute_process(COMMAND "${PROGRAM}" doctor --python "${CMAKE_COMMAND}" RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err TIMEOUT 120)
if(NOT "${_rc}" STREQUAL "1" OR NOT "${_out}${_err}" MATCHES "backend: no backend can run" OR "${_out}${_err}" MATCHES "NVIDIA driver|cuBLAS")
  message(SEND_ERROR "doctor: exit '${_rc}':\n${_out}${_err}")
endif()

# a pack of the model this build holds (the synthetic one pack_reader_test writes, architecture qwen4exp), with no device to run it on
file(REMOVE "${PACK}")
set(ENV{BASALT_TEST_KEEP_PACK} "${PACK}")
execute_process(COMMAND "${READER}" "${DATA}" RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0 OR NOT EXISTS "${PACK}")
  message(FATAL_ERROR "the reader test did not leave its pack (${_rc}): ${_err}")
endif()
expect("a pack, no device" 2 "no backend can run" --model "${PACK}" --eos-ids 1 --tokens 1,2,3)
# the dry run of a backend that cannot run says so: a plan of no card and no device would say nothing of the refusal
expect("--gpu-plan --backend vulkan" 2 "VK_ERROR_INCOMPATIBLE_DRIVER|not compiled in" --model "${PACK}" --eos-ids 1 --tokens 1,2,3 --gpu-plan --backend vulkan)
file(REMOVE "${PACK}")

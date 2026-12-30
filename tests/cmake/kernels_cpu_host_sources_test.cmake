# tests/cmake/kernels_cpu_host_sources_test.cmake - the x86-64 host build's CPU expert library is the engine build's kernels_cpu.
#
# Run as: cmake -DSOURCE=<repo> -P kernels_cpu_host_sources_test.cmake
# cmake/kernels_cpu_host.cmake (BASALT_CUDA=OFF, x86-64) lists the sources and the per-file flags of kernels_cpu a second time,
# between the "x86-sources" and "x86-flags" markers, because the engine's list is made after the host-only build returns. This reads
# both files and fails when they differ: a source added to one and not the other, or a rung compiled with other flags. The two iq_*
# AVX-512 files are compared by name only (the engine's file has an MSVC and a GNU form of their flags).
set(_engine "${SOURCE}/cmake/cpu_prefill_libs.cmake")
set(_host "${SOURCE}/cmake/kernels_cpu_host.cmake")
file(READ "${_engine}" _e)
file(READ "${SOURCE}/cmake/long_compiles.cmake" _e_first)   # the add_library itself; cpu_prefill_libs.cmake adds to it
file(READ "${_host}" _h)

# the sources: every src/kernels/cpu/... .cpp of kernels_cpu's add_library and of each of its target_sources
string(REGEX MATCH "add_library\\(kernels_cpu STATIC[^)]*\\)" _e_lib "${_e_first}")
string(REGEX MATCHALL "target_sources\\(kernels_cpu PRIVATE[^)]*\\)" _e_more "${_e}")
string(REGEX MATCH "# x86-sources: begin(.*)# x86-sources: end" _h_srcs "${_h}")
if(NOT _e_lib OR NOT _e_more OR NOT _h_srcs)
  message(FATAL_ERROR "kernels_cpu_host_sources_test: cannot find the source lists (engine ${_e_lib}${_e_more}; host ${_h_srcs})")
endif()
string(REGEX MATCHALL "src/kernels/cpu/[A-Za-z0-9_/]+\\.cpp" _e_list "${_e_lib};${_e_more}")
string(REGEX MATCHALL "src/kernels/cpu/[A-Za-z0-9_/]+\\.cpp" _h_list "${_h_srcs}")
list(SORT _e_list)
list(SORT _h_list)
list(REMOVE_DUPLICATES _e_list)
list(REMOVE_DUPLICATES _h_list)
if(NOT "${_e_list}" STREQUAL "${_h_list}")
  set(_only_e "${_e_list}")
  list(REMOVE_ITEM _only_e ${_h_list})
  set(_only_h "${_h_list}")
  list(REMOVE_ITEM _only_h ${_e_list})
  message(FATAL_ERROR "kernels_cpu_host_sources_test: the host library's sources differ from kernels_cpu's: only in the engine's: [${_only_e}]; only in the host's: [${_only_h}]")
endif()
list(LENGTH _e_list _n)

# the flags: set_source_files_properties(<file> PROPERTIES COMPILE_OPTIONS "<flags>") of each file, and the definitions added
# to one with set_property (without its definition a rung is built and never called), whitespace squeezed
function(_flags text out)
  string(REPLACE ";" "|" text "${text}")   # a flag list has semicolons, which would split the matches
  string(REGEX MATCHALL "set_source_files_properties\\(src/kernels/cpu/[A-Za-z0-9_/]+\\.cpp[ \n]+PROPERTIES COMPILE_OPTIONS[ \n]+\"[^\"]*\"\\)" _all "${text}")
  string(REGEX MATCHALL "set_property\\(SOURCE src/kernels/cpu/[A-Za-z0-9_/]+\\.cpp APPEND PROPERTY COMPILE_DEFINITIONS [^)]*\\)" _defs "${text}")
  list(APPEND _all ${_defs})
  set(_r "")
  foreach(_s IN LISTS _all)
    string(REGEX REPLACE "[ \n]+" " " _s "${_s}")
    if(NOT _s MATCHES "iq_avx512.cpp|iq_novbmi_avx512.cpp")
      list(APPEND _r "${_s}")
    endif()
  endforeach()
  list(SORT _r)
  set(${out} "${_r}" PARENT_SCOPE)
endfunction()
string(REGEX MATCH "# x86-flags: begin(.*)# x86-flags: end" _h_fl "${_h}")
_flags("${_e}" _ef)
_flags("${_h_fl}" _hf)
if(NOT "${_ef}" STREQUAL "${_hf}")
  set(_only_e "${_ef}")
  list(REMOVE_ITEM _only_e ${_hf})
  set(_only_h "${_hf}")
  list(REMOVE_ITEM _only_h ${_ef})
  message(FATAL_ERROR "kernels_cpu_host_sources_test: the per-file flags differ: only in the engine's: [${_only_e}]; only in the host's: [${_only_h}]")
endif()
list(LENGTH _ef _nf)
if(_nf EQUAL 0)
  message(FATAL_ERROR "kernels_cpu_host_sources_test: no flag statements were read: the check reads nothing")
endif()
message(STATUS "kernels_cpu_host_sources_test: ${_n} sources and ${_nf} flag statements equal the engine build's")

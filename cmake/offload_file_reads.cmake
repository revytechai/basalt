# cmake/offload_file_reads.cmake - where the offload layer gets core::FileReads, so that one build holds exactly one copy of it.
#
# FileReads (src/core/file_reads.cpp) lives in the `core` library of the CUDA build and in nothing of the host-only build. The
# offload layer needs it in both. Compiling it into `offload` as well as `core` would put two definitions of its symbols in one
# program, which a plain static link hides (the linker takes the first archive's member) and a whole-archive or shared link
# reports as duplicate symbols. So the choice is made once every target exists, at the end of the directory: where `core` holds
# the source `offload` links `core`; where there is no `core` it compiles the source itself. Either way the source is in exactly
# one library, and the check below says so when it is not.
# OFFLOAD_FILE_READS_SOURCE: the path of file_reads.cpp (the scratch tests of this file set it to a stand-in).
if(NOT OFFLOAD_FILE_READS_SOURCE)
  set(OFFLOAD_FILE_READS_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/core/file_reads.cpp)
endif()

if(NOT OFFLOAD_PLE_READER_SOURCE)
  set(OFFLOAD_PLE_READER_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/ngram/ple_reader.cpp)
endif()

function(_offload_once_source SOURCE)
  get_filename_component(_name "${SOURCE}" NAME)
  set(_in_core FALSE)
  if(TARGET core)
    get_target_property(_core_sources core SOURCES)
    foreach(_s IN LISTS _core_sources)
      if(_s MATCHES "${_name}$")
        set(_in_core TRUE)
      endif()
    endforeach()
  endif()
  if(_in_core)
    target_link_libraries(offload PUBLIC core)
  else()
    target_sources(offload PRIVATE ${SOURCE})
  endif()
  # the check: the source is in exactly one of the two libraries
  get_target_property(_offload_sources offload SOURCES)
  set(_n 0)
  foreach(_s IN LISTS _offload_sources _core_sources)
    if(_s MATCHES "${_name}$")
      math(EXPR _n "${_n} + 1")
    endif()
  endforeach()
  if(NOT _n EQUAL 1)
    message(FATAL_ERROR "offload: ${_name} is compiled ${_n} times across core and offload; it must be exactly once")
  endif()
  if(_in_core)
    message(STATUS "offload: ${_name} comes from core")
  else()
    message(STATUS "offload: ${_name} is compiled into offload (no core in this build)")
  endif()
endfunction()
function(_offload_file_reads)
  _offload_once_source(${OFFLOAD_FILE_READS_SOURCE})
  # the n-gram table's row reader (src/ngram/ple_reader.cpp) is shared the same way: `core` holds it in the CUDA build
  _offload_once_source(${OFFLOAD_PLE_READER_SOURCE})
endfunction()
cmake_language(DEFER CALL _offload_file_reads)

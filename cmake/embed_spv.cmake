# cmake/embed_spv.cmake - writes a compiled shader as a C++ header of 32-bit words, with no tool beyond cmake.
#
# Run as: cmake -DIN=<x.spv> -DOUT=<x.spv.h> -DNAME=<symbol> -P embed_spv.cmake
# The header holds `static const uint32_t kSpv_<NAME>[]` and `kSpv_<NAME>_words`. file(READ ... HEX) and a regular
# expression do the work, so the step runs the same on every host (no xxd, no od).
foreach(_v IN ITEMS IN OUT NAME)
  if(NOT DEFINED ${_v})
    message(FATAL_ERROR "embed_spv: -D${_v}= is required")
  endif()
endforeach()
file(READ "${IN}" _hex HEX)
string(LENGTH "${_hex}" _hexlen)
math(EXPR _bytes "${_hexlen} / 2")
math(EXPR _rest "${_bytes} % 4")
if(_bytes EQUAL 0 OR NOT _rest EQUAL 0)
  message(FATAL_ERROR "embed_spv: ${IN} is ${_bytes} bytes, not a whole number of SPIR-V words")
endif()
# four bytes, least significant first, become one word
string(REGEX REPLACE "([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])" "0x\\4\\3\\2\\1u,\n" _words "${_hex}")
math(EXPR _count "${_bytes} / 4")
file(WRITE "${OUT}" "// generated from ${NAME} by cmake/embed_spv.cmake: do not edit\n#pragma once\n#include <cstddef>\n#include <cstdint>\n"
     "static const uint32_t kSpv_${NAME}[] = {\n${_words}};\nstatic const size_t kSpv_${NAME}_words = ${_count};\n")

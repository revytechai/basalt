# tests/cmake/glslc_check_test.cmake - the configure-time check of the GLSL compiler (cmake/glslc_check.cmake): a glslc that
# rejects GL_EXT_integer_dot_product (shaderc 2023.8 of Ubuntu 24.04, glslang 14, which matvec_q8_0_dot.comp needs) is not refused:
# the check says the integer-dot shader is not to be built, with the version found in the note and the version needed in the
# warning; one that accepts it passes; one that cannot be run at all is the only one the caller stops for.
#
#   cmake -DSOURCE=<checkout> -DWORK=<scratch dir> -P tests/cmake/glslc_check_test.cmake
#
# The compilers are two shell scripts written here: each answers --version, and compiles by looking at the shader it is given.
cmake_minimum_required(VERSION 3.24)
foreach(_var SOURCE WORK)
  if(NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
    message(FATAL_ERROR "glslc_check_test: -D${_var}= is required")
  endif()
endforeach()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
include("${SOURCE}/cmake/glslc_check.cmake")

# a fake glslc: $1 is the text --version prints; the extension is known or not
function(fake_glslc path version_text knows_extension)
  file(WRITE "${path}" "#!/bin/sh
for a in \"$@\"; do
  case \"$a\" in
  --version) printf '%s\\n' '${version_text}'; exit 0 ;;
  esac
done
out=; src=
while [ $# -gt 0 ]; do
  case \"$1\" in -o) out=$2; shift ;; -*) ;; *) src=$1 ;; esac
  shift
done
if [ ${knows_extension} -eq 0 ] && grep -q GL_EXT_integer_dot_product \"$src\"; then
  echo \"$src:3: error: '#extension' : extension not supported: GL_EXT_integer_dot_product\" >&2
  exit 1
fi
: > \"$out\"
")
  file(CHMOD "${path}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
endfunction()

# the checks read the answer by the name of its variable, so that its text is never split as a list
function(expect_empty var what)
  if("${${var}}" STREQUAL "")
    message(STATUS "glslc_check_test: ok ${what}")
  else()
    message(SEND_ERROR "glslc_check_test: FAIL ${what}: ${${var}}")
  endif()
endfunction()
function(expect_true var what)
  if(${var})
    message(STATUS "glslc_check_test: ok ${what}")
  else()
    message(SEND_ERROR "glslc_check_test: FAIL ${what}")
  endif()
endfunction()
function(expect_false var what)
  if(${var})
    message(SEND_ERROR "glslc_check_test: FAIL ${what}")
  else()
    message(STATUS "glslc_check_test: ok ${what}")
  endif()
endfunction()
function(expect_match var regex what)
  if("${${var}}" MATCHES "${regex}")
    message(STATUS "glslc_check_test: ok ${what}")
  else()
    message(SEND_ERROR "glslc_check_test: FAIL ${what}: ${${var}}")
  endif()
endfunction()

fake_glslc("${WORK}/glslc_old" "shaderc v2023.8\nspirv-tools v2023.6\nglslang 14.0.0\nTarget: SPIR-V 1.6" 0)
fake_glslc("${WORK}/glslc_new" "shaderc v2026.4\nspirv-tools v2026.4\nglslang 16.6.0\nTarget: SPIR-V 1.6" 1)

basalt_glslc_int_dot("${WORK}/glslc_old" "${WORK}/probe_old" _ok _note _warning)
expect_false(_ok "a glslc without the extension does not pass the check")
expect_match(_note "^glslc lacks GL_EXT_integer_dot_product: shaderc v2023.8, spirv-tools v2023.6, glslang 14.0.0" "the note names the extension and the version found")
expect_match(_warning "not built" "the warning says the shader is left out")
expect_match(_warning "plain Q8_0 matvec" "the warning says what is used instead")
expect_match(_warning "glslang 16 or newer" "the warning names the version needed")
expect_match(_warning "-DBASALT_GLSLC=PATH" "the warning says what to install and name")

basalt_glslc_int_dot("${WORK}/glslc_new" "${WORK}/probe_new" _ok _note _warning)
expect_true(_ok "a glslc with the extension passes")
expect_empty(_note "and has no note")
expect_empty(_warning "and no warning")

basalt_glslc_int_dot("${WORK}/no_such_glslc" "${WORK}/probe_none" _ok _note _warning)
expect_false(_ok "a glslc that cannot be run does not pass")
expect_match(_note "^glslc cannot be run$" "and is told apart from one that lacks the extension")

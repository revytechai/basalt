# cmake/glslc_check.cmake - can this glslc compile the Vulkan backend's integer-dot shader?
#
# matvec_q8_0_dot.comp needs GL_EXT_integer_dot_product, which the glslang of shaderc 2023.8 (glslang 14, the glslc of Ubuntu 24.04)
# does not know and the one of glslang 16 does.  The integer-dot matvec is an optional fast path (the plain Q8_0 matvec is the
# one a device without integer dot uses), so a glslc that lacks the extension does not stop the build: the shader is left out and
# the path says so.  A version number says little about what a distribution backported, so the check compiles a few lines that use
# the extension with the glslc it is given.
include_guard(GLOBAL)

set(BASALT_GLSLC_NEEDED_GLSLANG 16)   # the glslang whose glslc was checked to accept the extension

# basalt_glslc_int_dot(<glslc> <scratch dir> <ok var> <note var> <warning var>)
#   ok       TRUE when the glslc compiles the probe
#   note     when not: "glslc lacks GL_EXT_integer_dot_product (<version found>)", the text --list-backends puts in the caps
#   warning  when not: what the configure prints, with what to install for the fast path
# A glslc that cannot be run at all is not this question: the note says so too, and the caller stops.
function(basalt_glslc_int_dot glslc scratch ok note warning)
  file(MAKE_DIRECTORY "${scratch}")
  set(_src "${scratch}/int_dot.comp")
  file(WRITE "${_src}" "#version 450
#extension GL_EXT_integer_dot_product : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Y { uint y[]; };
void main() { y[0] = dotPacked4x8EXT(0u, 1u); }
")
  execute_process(COMMAND "${glslc}" --version OUTPUT_VARIABLE _version ERROR_VARIABLE _version_err RESULT_VARIABLE _version_rc)
  if(NOT _version_rc EQUAL 0)
    set(${ok} FALSE PARENT_SCOPE)
    set(${note} "glslc cannot be run" PARENT_SCOPE)
    set(${warning} "the GLSL compiler ${glslc} cannot be run (${_version_err}${_version})" PARENT_SCOPE)
    return()
  endif()
  string(REGEX REPLACE "\n+$" "" _version "${_version}")
  string(REGEX REPLACE "\n+" ", " _found "${_version}")
  execute_process(COMMAND "${glslc}" -fshader-stage=compute --target-env=vulkan1.1 -o "${scratch}/int_dot.spv" "${_src}"
                  RESULT_VARIABLE _rc ERROR_VARIABLE _err OUTPUT_VARIABLE _unused)
  if(_rc EQUAL 0)
    set(${ok} TRUE PARENT_SCOPE)
    set(${note} "" PARENT_SCOPE)
    set(${warning} "" PARENT_SCOPE)
    return()
  endif()
  string(STRIP "${_err}" _err)
  set(${ok} FALSE PARENT_SCOPE)
  set(${note} "glslc lacks GL_EXT_integer_dot_product: ${_found}" PARENT_SCOPE)
  set(${warning} "the GLSL compiler ${glslc} (${_found}) does not compile GL_EXT_integer_dot_product: the integer-dot Q8_0 matvec \
(matvec_q8_0_dot.comp) is not built and the Vulkan backend uses the plain Q8_0 matvec. For the fast path install a glslc built \
from glslang ${BASALT_GLSLC_NEEDED_GLSLANG} or newer (glslang 14, in shaderc 2023.8, rejects the extension and glslang 16 accepts it): \
the Vulkan SDK's, or shaderc built from a newer glslang, named with -DBASALT_GLSLC=PATH. The compiler said: ${_err}" PARENT_SCOPE)
endfunction()

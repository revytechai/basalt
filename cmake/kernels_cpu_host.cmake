include_guard(GLOBAL)   # included by cmake/offload.cmake and cmake/vulkan_backend.cmake: its targets are made once
# cmake/kernels_cpu_host.cmake - the CPU expert kernels for the host-only build (BASALT_CUDA=OFF), as a test oracle.
#
# The host-only build returns before cmake/cpu_prefill_libs.cmake, where `kernels_cpu` is made, so a test that wants the CPU
# kernels as its oracle (native_gu_rows, native_down_rows) has none there. This file builds the same sources for Arm64 (the NEON
# set that cmake/arm64.cmake leaves in kernels_cpu) as `kernels_cpu_host`, and for x86-64 (AMD64, x86_64; FreeBSD says amd64) the
# set the engine build gives kernels_cpu there: one library, every instruction set rung (AVX1, AVX2, AVX-VNNI, AVX-512 with and
# without VBMI) compiled into its own files with its own flags, and the run-time probes of expert_layout.cpp (cpu_avx2_ok,
# cpu_avx512_ok, cpu_avxvnni_ok, ...) choosing among them, so one binary runs on a CPU with AVX2 only and uses more where there
# is more. On another architecture it makes nothing and BASALT_KERNELS_CPU_HOST stays OFF, so the tests that need it are not
# registered. Included by cmake/vulkan_backend.cmake and cmake/offload.cmake.
set(BASALT_KERNELS_CPU_HOST OFF)
# ggml's extracted reference quantizers and format table (plain C, any architecture): the oracle of the tests of Q8_0 and IQ4_NL.
# BASALT_GGML_QUANTS names the target that has them in this build.
if(BASALT_CUDA)
  set(BASALT_GGML_QUANTS ggml_quants)
else()
  add_library(ggml_quants_host STATIC src/kernels/cpu/ggml/ggml_quants.c)
  target_include_directories(ggml_quants_host PUBLIC include PRIVATE src/kernels/cpu/ggml)
  set_target_properties(ggml_quants_host PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
  target_compile_options(ggml_quants_host PRIVATE -ffp-contract=off)
  set(BASALT_GGML_QUANTS ggml_quants_host)
endif()
if(NOT BASALT_CUDA AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" AND NOT MSVC)
  set(_kc_neon_flags "-march=armv8.2-a+dotprod")
  find_package(Threads REQUIRED)
  add_library(ggml_dots_neon_host OBJECT src/kernels/cpu/ggml/ggml_cpu_dots_neon.c)
  target_include_directories(ggml_dots_neon_host PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_neon_host PRIVATE ${_kc_neon_flags} -ffp-contract=off)
  target_compile_definitions(ggml_dots_neon_host PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_neon
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_neon
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_neon ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_neon)
  set_target_properties(ggml_dots_neon_host PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
  add_library(kernels_cpu_host STATIC
    src/kernels/cpu/pool.cpp src/kernels/cpu/pool_groups.cpp src/kernels/cpu/pool_native.cpp src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp
    src/kernels/cpu/native_expert.cpp src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/stq_pair_cpu.cpp
    src/kernels/cpu/q2_neon.cpp src/kernels/cpu/mxfp4_neon.cpp src/kernels/cpu/stq_pair_neon.cpp src/kernels/cpu/x86_absent.cpp
    $<TARGET_OBJECTS:ggml_dots_neon_host>)
  target_include_directories(kernels_cpu_host PUBLIC include)
  target_compile_options(kernels_cpu_host PRIVATE -ffp-contract=off)
  set_source_files_properties(src/kernels/cpu/q2_neon.cpp src/kernels/cpu/mxfp4_neon.cpp PROPERTIES COMPILE_OPTIONS "${_kc_neon_flags}")
  target_link_libraries(kernels_cpu_host PUBLIC Threads::Threads platform trace ggml_quants_host)
  set(BASALT_KERNELS_CPU_HOST ON)
elseif(NOT BASALT_CUDA AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$" AND NOT MSVC)
  # ---- x86-64: the engine build's kernels_cpu (cmake/cpu_prefill_libs.cmake), file for file and flag for flag ----
  # A TU compiled with an instruction set may use it anywhere in itself, so each rung is its own file with its own flags and
  # no file is compiled for a rung the rest of the library does not need: pool.cpp, native_expert.cpp, expert_layout.cpp (the
  # probes) and the dispatch files are plain x86-64. The AVX-512 files are reached only behind cpu_avx512_ok() /
  # cpu_avx512_novbmi_ok(), the AVX-VNNI ones behind cpu_avxvnni_ok() / cpu_avxvnni_int8_ok(), the AVX2 ones behind
  # cpu_avx2_ok(); a CPU without AVX-512 never executes an AVX-512 instruction. tests/cmake/kernels_cpu_host_sources_test.cmake
  # keeps this list and these flags equal to the engine build's.
  include(CheckCXXCompilerFlag)
  foreach(_f -mavx512vbmi -mavxvnni -mavxvnniint8)
    string(MAKE_C_IDENTIFIER "BASALT_CXX_HAS${_f}" _kc_var)
    check_cxx_compiler_flag(${_f} ${_kc_var})
    if(NOT ${_kc_var})
      message(FATAL_ERROR "the x86-64 CPU expert kernels need a compiler that takes ${_f} (Clang 16 or later, GCC 13 or later): ${CMAKE_CXX_COMPILER} does not")
    endif()
  endforeach()
  find_package(Threads REQUIRED)
  # ggml's CPU dot products, once for AVX2 and once for AVX-512, each build with its own names (ggml_cpu_dispatch.cpp picks one)
  foreach(_isa avx2 avx512)
    add_library(ggml_dots_${_isa}_host OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
    target_include_directories(ggml_dots_${_isa}_host PRIVATE include src/kernels/cpu/ggml)
    target_compile_options(ggml_dots_${_isa}_host PRIVATE ${_isa_${_isa}_flags})
    target_compile_definitions(ggml_dots_${_isa}_host PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                               ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                               ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                               ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
    set_target_properties(ggml_dots_${_isa}_host PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
  endforeach()
  # the rungs with the GFNI unpacking and with the half broadcast are optional, as in the engine build: a compiler without the instructions leaves them out
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(_gfni_flags ${_isa_avxvnni_flags} -mgfni)
  string(JOIN " " CMAKE_REQUIRED_FLAGS ${_gfni_flags})
  check_cxx_source_compiles("#include <immintrin.h>
    int main() {
      __m256i x = _mm256_setzero_si256();
      return _mm256_movemask_epi8(_mm256_gf2p8affine_epi64_epi8(x, x, 0));
    }" BASALT_HAVE_Q2_GFNI)
  cmake_pop_check_state()
  cmake_push_check_state(RESET)
  set(_ne_flags ${_isa_avxvnni_flags} -mavxneconvert)
  string(JOIN " " CMAKE_REQUIRED_FLAGS ${_ne_flags})
  check_cxx_source_compiles("#include <immintrin.h>
    int main() {
      unsigned short d = 0;
      return _mm256_movemask_ps(_mm256_bcstnesh_ps(&d));
    }" BASALT_HAVE_AVXNECONVERT)
  cmake_pop_check_state()
  # x86-sources: begin
  add_library(kernels_cpu_host STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp src/kernels/cpu/pool_groups.cpp
              src/kernels/cpu/pool_native.cpp src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp
              src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/q2_avx2_vnni.cpp
              src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
              src/kernels/cpu/iq_novbmi_avx512.cpp
              src/kernels/cpu/nvfp4_avx512.cpp
              src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
              src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
              src/kernels/cpu/mxfp4_avx512.cpp
              src/kernels/cpu/mxfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2_vnni.cpp
              src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_bmi2.cpp src/kernels/cpu/iq_avx2_vnni.cpp
              src/kernels/cpu/iq1_avx2.cpp src/kernels/cpu/iq1_avx2_bmi2.cpp src/kernels/cpu/iq1_avx2_vnni.cpp
              src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/kq_avx2_vnni.cpp
              src/kernels/cpu/kq_avx2_vnni_int8.cpp src/kernels/cpu/kq_avx512.cpp
              src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
              src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/exl3_avx2.cpp
              src/kernels/cpu/exl3_avx2_vnni.cpp src/kernels/cpu/exl3_avx512.cpp
              src/kernels/cpu/stq_pair_cpu.cpp src/kernels/cpu/stq_pair_avx2.cpp
              src/kernels/cpu/stq_pair_avx2_vnni.cpp src/kernels/cpu/stq_pair_avx512.cpp
              $<TARGET_OBJECTS:ggml_dots_avx2_host> $<TARGET_OBJECTS:ggml_dots_avx512_host>)
  if(BASALT_HAVE_Q2_GFNI)
    target_sources(kernels_cpu_host PRIVATE src/kernels/cpu/q2_avx2_gfni.cpp)
  endif()
  if(BASALT_HAVE_AVXNECONVERT)
    target_sources(kernels_cpu_host PRIVATE src/kernels/cpu/q2_avx2_ne.cpp)
    if(BASALT_HAVE_Q2_GFNI)
      target_sources(kernels_cpu_host PRIVATE src/kernels/cpu/q2_avx2_gfni_ne.cpp)
    endif()
  endif()
  # x86-sources: end
  target_include_directories(kernels_cpu_host PUBLIC include)
  # position independent: the STQ encoder's shared library (tools/convert) carries the decoder in it
  set_target_properties(kernels_cpu_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
  # x86-flags: begin
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
  if(BASALT_HAVE_AVXNECONVERT)
    set_source_files_properties(src/kernels/cpu/q2_avx2_ne.cpp PROPERTIES COMPILE_OPTIONS "${_ne_flags}")
    set_property(SOURCE src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS BASALT_HAVE_AVXNECONVERT=1)
  endif()
  if(BASALT_HAVE_Q2_GFNI)
    set_source_files_properties(src/kernels/cpu/q2_avx2_gfni.cpp PROPERTIES COMPILE_OPTIONS "${_gfni_flags}")
    set_property(SOURCE src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS BASALT_HAVE_Q2_GFNI=1)
    if(BASALT_HAVE_AVXNECONVERT)
      set(_gfni_ne_flags ${_gfni_flags} -mavxneconvert)
      set_source_files_properties(src/kernels/cpu/q2_avx2_gfni_ne.cpp PROPERTIES COMPILE_OPTIONS "${_gfni_ne_flags}")
    endif()
  endif()
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
  set_source_files_properties(src/kernels/cpu/iq_novbmi_avx512.cpp PROPERTIES COMPILE_OPTIONS
                              "-march=x86-64;-mavx2;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mno-avx512vbmi;-mf16c;-mfma;-mbmi2")
  set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
  set_source_files_properties(src/kernels/cpu/mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_novbmi_flags}")
  set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/iq1_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/iq_avx2_bmi2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_bmi2_flags}")
  set_source_files_properties(src/kernels/cpu/iq1_avx2_bmi2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_bmi2_flags}")
  set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
  set_source_files_properties(src/kernels/cpu/iq1_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
  set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
  set_source_files_properties(src/kernels/cpu/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
  set_source_files_properties(src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
  set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/kq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
  set_source_files_properties(src/kernels/cpu/kq_avx2_vnni_int8.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
  set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
  set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/exl3_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
  set_source_files_properties(src/kernels/cpu/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_novbmi_flags}")
  set_source_files_properties(src/kernels/cpu/stq_pair_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
  set_source_files_properties(src/kernels/cpu/stq_pair_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
  set_source_files_properties(src/kernels/cpu/stq_pair_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_novbmi_flags}")
  # x86-flags: end
  target_link_libraries(kernels_cpu_host PUBLIC Threads::Threads platform trace ggml_quants_host)
  set(BASALT_KERNELS_CPU_HOST ON)
  if(BUILD_TESTING)
    # The CPU expert kernels' own tests, the ones the engine build registers with no GPU (cmake/tests_prefill_cpu.cmake): each
    # rung against the scalar row or a double reference where the CPU has it, and a 77 (skip) where it has not. A CPU with AVX2
    # only runs the AVX2 rows and skips the AVX-512 ones; it never fails for lacking them.
    set(_kc_tests
      tests/kernels/cpu/nvfp4_cpu_rows_test.cpp tests/kernels/cpu/mxfp4_cpu_rows_test.cpp tests/kernels/cpu/mxfp8_cpu_rows_test.cpp
      tests/kernels/cpu/kq_cpu_rows_test.cpp tests/kernels/cpu/pool_stress.cpp tests/kernels/cpu/pool_shared_test.cpp
      tests/kernels/cpu/pool_native_test.cpp tests/kernels/cpu/iq1_avx2_test.cpp tests/kernels/cpu/iq_avx512_test.cpp
      tests/kernels/exl3_cpu_parity.cpp tests/kernels/stq_pair1_parity.cpp tests/models/inkling2/native_expert_cpu_parity.cpp)
    foreach(_src IN LISTS _kc_tests)
      get_filename_component(_name ${_src} NAME_WE)
      set(_exe x86host_${_name})
      add_executable(${_exe} ${_src})
      target_link_libraries(${_exe} PRIVATE kernels_cpu_host platform)
      if(_name STREQUAL "pool_stress")
        basalt_cpu_test(NAME ${_exe} COMMAND ${_exe} 20)
      else()
        basalt_cpu_test(NAME ${_exe} COMMAND ${_exe})
      endif()
      set_tests_properties(${_exe} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "cpu;x86host")
    endforeach()
    add_executable(x86host_iq_avx2_test tests/kernels/cpu/iq_avx2_test.cpp tests/kernels/cpu/iq_avx2_checks.cpp tests/kernels/cpu/iq_avx2_rows.cpp)
    target_link_libraries(x86host_iq_avx2_test PRIVATE kernels_cpu_host platform)
    basalt_cpu_test(NAME x86host_iq_avx2_test COMMAND x86host_iq_avx2_test)
    set_tests_properties(x86host_iq_avx2_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "cpu;x86host")
    # which CPU rungs this machine has, and which the dispatch picks: printed, so a run on a plain AVX2 machine says what it did
    add_executable(x86host_cpu_rungs tests/kernels/cpu/cpu_rungs.cpp)
    target_link_libraries(x86host_cpu_rungs PRIVATE kernels_cpu_host platform)
    basalt_cpu_test(NAME x86host_cpu_rungs COMMAND x86host_cpu_rungs)
    set_tests_properties(x86host_cpu_rungs PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77 LABELS "cpu;x86host")
  endif()
endif()
if(BUILD_TESTING)
  # the x86-64 source list and flags above are the engine build's: the test reads the two files only, so it runs on every processor
  basalt_cpu_test(NAME x86host_sources_test COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}
                  -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/kernels_cpu_host_sources_test.cmake)
endif()

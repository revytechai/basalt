# basalt: a local inference engine for one NVIDIA GPU.
cmake_minimum_required(VERSION 3.24)
# The compute capability defaults by target architecture (120 on x86-64, 121 on Arm64), which is known only after
# project(): cmake/target_arch.cmake sets it there when the caller named none.
# BASALT_CUDA=OFF builds only the parts that need no CUDA toolkit (cmake/host_only.cmake), for hosts without nvcc.
option(BASALT_CUDA "Build the CUDA engine (needs the CUDA toolkit); OFF builds the host-only tools and tests" ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_basalt_cuda_arch_default ON)
endif()
# The generator, its build tool and nvcc, before project() runs any of them (cmake/requirements.cmake).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/requirements.cmake)
if(BASALT_CUDA)
  basalt_check_build_tools()
endif()
# Set the default after reading the toolchain and before enabling the languages.
list(APPEND CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
set(_basalt_languages C CXX)
if(BASALT_CUDA)
  list(APPEND _basalt_languages CUDA)
endif()
project(basalt VERSION 0.12.0 LANGUAGES ${_basalt_languages})
list(REMOVE_ITEM CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if("${CMAKE_PROJECT_TOP_LEVEL_INCLUDES}" STREQUAL "")
  unset(CMAKE_PROJECT_TOP_LEVEL_INCLUDES)
endif()
basalt_check_host_compiler()
if(BASALT_CUDA)
  include(cmake/target_arch.cmake)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
  # A build without CUDA on Arm64 (Vulkan only) takes the same project-wide flag as the CUDA build:
  # -ffp-contract=off. Arm64 always has FMA, and the default would fuse a*b+c wherever the optimizer
  # likes, so a scalar reference would round differently under GCC, under Clang and in the x86 build.
  # (BASALT_ARM64 stays unset: host_only.cmake returns before the files that read it.)
  include(cmake/arm64.cmake)
  basalt_arm64_global_flags()
endif()
# The version reaches the sources that print it as a header (on the include path of the targets that hold them), not
# as a definition on every compile command: a new version recompiles those sources alone.
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/basalt_version.h
     CONTENT "#define BASALT_VERSION \"@PROJECT_VERSION@\"\n" @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build the tests and parity programs" OFF)
option(BASALT_BUILD_BENCH "Build microbenchmark executables when BUILD_TESTING is ON" OFF)
# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
# Optional peer architectures: building the peer-tier kernels for sm_89 (Ada) in addition to sm_120
# allows a non-Blackwell card to serve as the expert tier, but adds build time.
option(PEER_ADA "Compile peer kernels for sm_89 (Ada) in addition to sm_120" OFF)
option(PEER_AMPERE "Compile peer kernels for sm_86 and sm_80 (Ampere) in addition to sm_120" OFF)
option(BASALT_NVTX "NVTX ranges and marks in domain basalt (header-only, no cost without a tool attached)" ON)
# Test-only failure injection in the async loan return (env BASALT_TEST_LOAN_FAIL_BATCH); off in shipped builds.
option(BASALT_TEST_INJECTION "Compile the loan-return failure-injection test hook" OFF)
if(BASALT_TEST_INJECTION)
  add_compile_definitions(BASALT_TEST_INJECTION=1)
endif()
# A CUDA toolkit installed without its nvtx3 headers builds with NVTX off.
if(BASALT_NVTX AND BASALT_CUDA)
  find_path(BASALT_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH)
  if(NOT BASALT_NVTX_INCLUDE_DIR)
    message(STATUS "basalt: NVTX off, the CUDA toolkit has no nvtx3/nvToolsExt.h")
  endif()
endif()
if(BUILD_TESTING)
  enable_testing()
endif()

# With Ninja a static library's archive waits for its own files only, not for the archives it names. Ninja starts the
# files with the longest chain of steps behind them first; without the false steps between archives those are the kernels
# (their stack sizes are measured before the engine links), in the order their libraries are declared, and the C++
# files fill the end of the build. Not for Makefiles: `make -j` without a number would start every compile at once.
if(CMAKE_GENERATOR MATCHES "Ninja")
  set(CMAKE_OPTIMIZE_DEPENDENCIES ON)
endif()

# basalt_cpu_test and basalt_gpu_test, which every test is registered through (cmake/tests.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests.cmake)

if(BASALT_CUDA)
# the toolkit libraries (cudart, cuBLAS) come from the CUDA compiler's own toolkit: without a root, FindCUDAToolkit can take
# them from a distribution package's library root instead (Debian's nvidia-cuda-toolkit), an older cuBLAS beside a newer nvcc
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
  set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
endif()
# the CUDA language gives the .cu compile rules but not the imported targets, so the runtime is brought in explicitly
# for the host-side programs that call it themselves
find_package(CUDAToolkit REQUIRED)
# Main kernels (NVFP4 tensor cores, TMA, Blackwell instructions) compile for sm_120 only.
# When PEER_ADA or PEER_AMPERE is enabled, peer kernels (Q8_1/Q2_0 expert rows, standard CUDA) additionally
# compile for sm_89 (Ada) or sm_86 / sm_80 (Ampere) so a non-Blackwell card can serve as the expert tier.
# cmake/target_arch.cmake has checked CMAKE_CUDA_ARCHITECTURES: one capability, 12.0 or 12.1 (BASALT_CUDA_CC).
message(STATUS "basalt: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
# The CUDA runtime is linked statically everywhere (CUDA code takes it so by default, CMAKE_CUDA_RUNTIME_LIBRARY), so a
# program never needs a cudart library at run time; only the driver's own library loads. cuBLAS is reached through
# `cublas_library` (cmake/cublas.cmake), never linked.
set(_gpu_runtime_target CUDA::cudart_static)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# MSVC reports __cplusplus as 199711L unless /Zc:__cplusplus is given. cuda.h applies alignas(TENSOR_MAP_ALIGN) to
# CUtensorMap only when __cplusplus says C++11 or later, so without the option the type keeps the 8-byte alignment
# of its single array member and the TMA descriptors inside a __grid_constant__ kernel-argument struct fault on a
# misaligned address. The option has to be global: the alignment is decided in the translation unit that reads the
# header, which is not necessarily one that links the target carrying a compile option.
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:C>:/Zc:__cplusplus>)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
  # nvcc takes host-compiler options through -Xcompiler, and this reaches every CUDA target.
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:__cplusplus")
endif()
# CCCL in CUDA 13.2 and later rejects cl.exe's traditional preprocessor (C1189); nvcc's default Windows host is cl.exe.
if(WIN32)
  file(TO_CMAKE_PATH "${CMAKE_CUDA_HOST_COMPILER}" _cuda_host)
  get_filename_component(_cuda_host "${_cuda_host}" NAME)
  string(TOLOWER "${_cuda_host}" _cuda_host)
  if(_cuda_host STREQUAL "" OR _cuda_host MATCHES "^cl(\\.exe)?$")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:preprocessor")
  endif()
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/cuda_host_flags.cmake)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/host_tuning.cmake)

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/host_parts.cmake)
# A build writes into its build directory and never into the source tree: a copy of the checkout is built host-only,
# with the shipped-executable rule run on a probe, and its listing compared before and after (CPU only, both builds).
if(BUILD_TESTING)
  basalt_cpu_test(NAME source_tree_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/source_tree_test
            -DGENERATOR=${CMAKE_GENERATOR} -DCXX=${CMAKE_CXX_COMPILER} -DC=${CMAKE_C_COMPILER}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/source_tree_test.cmake)
  set_tests_properties(source_tree_test PROPERTIES TIMEOUT 1800 SKIP_REGULAR_EXPRESSION "source_tree_test: skipped")
  # a test that exits 77 is skipped, not failed, whichever helper registered it (CPU only, both builds)
  basalt_cpu_test(NAME skip_code_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/skip_code_test
            -DGENERATOR=${CMAKE_GENERATOR} -DCXX=${CMAKE_CXX_COMPILER}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/skip_code_test.cmake)
  set_tests_properties(skip_code_test PROPERTIES TIMEOUT 300)
  # a test that prints a line beginning with FAIL has failed, even when it exits 0 (CPU only, both builds)
  basalt_cpu_test(NAME fail_line_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/fail_line_test
            -DGENERATOR=${CMAKE_GENERATOR} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/fail_line_test.cmake)
  set_tests_properties(fail_line_test PROPERTIES TIMEOUT 120)
  # the test files of tools/convert and tools/migrations run under plain unittest, where convert_tests and migration_tests run them: no pytest,
  # no test function outside a TestCase (a python3 only, no numpy; CPU only, both builds)
  find_program(BASALT_PYTHON3 NAMES python3 python)
  if(BASALT_PYTHON3)
    basalt_cpu_test(NAME unittest_files_test
      COMMAND ${BASALT_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_unittest_files.py ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(unittest_files_test PROPERTIES TIMEOUT 60)
    # a source the CUDA build adds to a target that cmake/host_only.cmake builds too, or to a library cmake/program_host.cmake takes its program from, is on that list as well
    basalt_cpu_test(NAME host_only_sources_test
      COMMAND ${BASALT_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_host_only.py ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(host_only_sources_test PROPERTIES TIMEOUT 60)
    # the tool that reads model_run --pipeline-stats and sets each kernel's share of the time beside it
    basalt_cpu_test(NAME pipeline_stats_tool_test
      COMMAND ${BASALT_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_pipeline_stats.py)
    set_tests_properties(pipeline_stats_tool_test PROPERTIES TIMEOUT 60)
  else()
    message(WARNING "basalt tests: no python3 was found: unittest_files_test and host_only_sources_test are NOT registered, so nothing checks that the converter's test files run under plain unittest and that cmake/host_only.cmake lists every source")
  endif()
  # the Vulkan backend's GLSL compiler is checked at configure for the extension its int-dot shader needs (CPU only, both builds)
  basalt_cpu_test(NAME glslc_check_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/glslc_check_test
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/glslc_check_test.cmake)
  set_tests_properties(glslc_check_test PROPERTIES TIMEOUT 60)
  basalt_cpu_test(NAME vulkan_icds_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/vulkan_icds_test
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/vulkan_icds_test.cmake)
  set_tests_properties(vulkan_icds_test PROPERTIES TIMEOUT 60)
  # the GPU tests that take most of the device's memory hold one lock, and batch_graph_memory_test runs alone (CPU only)
  basalt_cpu_test(NAME gpu_memory_lock_test
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/gpu_memory_lock_test
            -DGENERATOR=${CMAKE_GENERATOR} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/gpu_memory_lock_test.cmake)
  set_tests_properties(gpu_memory_lock_test PROPERTIES TIMEOUT 300)
  # whether a GPU test written for a discrete card runs, from the device's cudaDevAttrIntegrated (CPU only, both builds)
  add_executable(discrete_only_test tests/core/discrete_only_test.cpp)
  target_link_libraries(discrete_only_test PRIVATE warnings)
  basalt_cpu_test(NAME discrete_only_test COMMAND discrete_only_test)
  set_tests_properties(discrete_only_test PROPERTIES TIMEOUT 30)
endif()
# the remote expert peer's link (framing, credits, fake and TCP), CPU only: in both builds
include(${CMAKE_CURRENT_LIST_DIR}/cmake/expert_link.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/ergo.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/moe_warm.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/spec_generic.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/isa_flags.cmake)
# the backend-neutral layer, one file a part: the interface, the choice of a backend (registry, vendor policy, builder, list text), the reference computations, the CUDA adapter, the Vulkan runtime, the
# serving session, what the start does with a card listing (CPU only, both builds)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/interface.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/choice.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/reference_ops.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/cuda_adapter.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/vulkan_runtime.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/op_start.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/program.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/stq_fixture.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/backend/device_contract.cmake)
# the red set: the tests that stand for the rows of the Vulkan coverage matrix that are missing (their own target)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/red_set.cmake)
# the offload layer: the expert placement tier and what hangs off it (CPU only, both builds)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/offload.cmake)

# Manual pages (mdoc): installed under CMAKE_INSTALL_MANDIR (default share/man), in man1 and man5, where a FreeBSD port picks them up.
include(GNUInstallDirs)
install(FILES man/basalt-convert.1 DESTINATION ${CMAKE_INSTALL_MANDIR}/man1)
install(FILES man/basalt.5 DESTINATION ${CMAKE_INSTALL_MANDIR}/man5)

# the shared MoE expert cache and warm-restart snapshot (the model-neutral code the ergo model uses too)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/moe.cmake)
if(NOT BASALT_CUDA)
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/host_only.cmake)
  return()
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/cublas.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/python_env.cmake)

# BASALT_MODELS: which models this build contains (all by default).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/flag_table.cmake)

# The application manifest, for every program that names a file path in its command line. Windows decodes argv and
# the CRT's narrow opens in the machine's ANSI code page unless the image says otherwise, so the same pack path
# opens at one call site and fails at another. The manifest says the process code page is UTF-8 and that long paths
# are in use; it is listed as a source, so CMake hands it to its own manifest step, which embeds it in the
# RT_MANIFEST resource. Nothing changes on Linux, where a path is bytes.
set(_basalt_manifest ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/basalt.exe.manifest)
function(basalt_embed_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${_basalt_manifest})
    # a manifest edit has to relink the program, and the link command is the only thing that reads the file
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_basalt_manifest})
  endif()
endfunction()

# The vector-extension flags per file (_isa_*_flags) are in cmake/isa_flags.cmake, included above the backends.

include(${CMAKE_CURRENT_LIST_DIR}/cmake/long_compiles.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/model_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/artifact_tools.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/core_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/programs.cmake)
if(BUILD_TESTING)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_runs_kernels.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_host.cmake)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/cpu_prefill_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_prefill_cpu.cmake)
# Sources compiled together, and the standard library as one precompiled header: after every target.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/batches.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/precompiled_header.cmake)

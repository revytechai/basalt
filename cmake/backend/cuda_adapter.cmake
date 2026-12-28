# the CUDA backend: an adapter over the existing runtime and kernels, which the engine itself never goes through
if("cuda" IN_LIST BASALT_BACKENDS)
  target_sources(backend PRIVATE src/backend/cuda/cuda_backend.cpp src/backend/cuda/cuda_ops.cpp src/backend/cuda/cuda_probe.cu)
  target_include_directories(backend PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda)
  target_link_libraries(backend PUBLIC ${_gpu_runtime_target} PRIVATE kernels cublas_library)
endif()

if(BUILD_TESTING)
  if("cuda" IN_LIST BASALT_BACKENDS)
    # needs a CUDA device and skips (77) without one; the red step is `cuda_probe_test --red`
    add_executable(cuda_probe_test tests/backend/cuda_probe_test.cpp)
    target_link_libraries(cuda_probe_test PRIVATE backend warnings)
    basalt_gpu_test(NAME cuda_probe_test COMMAND cuda_probe_test)
    set_tests_properties(cuda_probe_test PROPERTIES TIMEOUT 120)
  endif()
endif()

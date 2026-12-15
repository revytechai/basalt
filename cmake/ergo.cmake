# cmake/ergo.cmake - Amazon Ergo (2823): the CPU-only pieces of the ergo architecture, built in the host-only build too.
# The CUDA kernels and the model adapter join BASALT_BUILTIN_MODELS once they exist.
if(BUILD_TESTING)
  # pack hyperparameters: the ergo.* keys, refusal of packs the engine cannot run, layer / expert-blob / KV geometry
  add_executable(ergo_hparams_test src/models/ergo/hparams_test.cpp)
  target_include_directories(ergo_hparams_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(ergo_hparams_test PRIVATE warnings)
  basalt_cpu_test(NAME ergo_hparams_test COMMAND ergo_hparams_test)
  set_tests_properties(ergo_hparams_test PROPERTIES TIMEOUT 30)
  # CPU reference ops: BF16 rounding, the RMS norm, relu^2, the residual gate, the router, MXFP4 rows, one expert
  add_executable(ergo_ref_ops_test src/models/ergo/ref_ops_test.cpp)
  target_include_directories(ergo_ref_ops_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(ergo_ref_ops_test PRIVATE warnings)
  target_compile_definitions(ergo_ref_ops_test PRIVATE ERGO_TESTDATA_DIR="${CMAKE_CURRENT_LIST_DIR}/../src/models/ergo/testdata")
  basalt_cpu_test(NAME ergo_ref_ops_test COMMAND ergo_ref_ops_test)
  set_tests_properties(ergo_ref_ops_test PROPERTIES TIMEOUT 30)
endif()

# cmake/ergo.cmake - Amazon Ergo (2823): the CPU-only pieces of the ergo architecture, built in the host-only build too, and
# (BASALT_CUDA) the CUDA kernels of kernels/ops.cu with the GPU test that holds them to the CPU reference.  The model
# adapter joins BASALT_BUILTIN_MODELS once it exists.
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
  # the pack loader on a tiny synthetic ergo pack: tensor table, expert layout and offsets, refusals; and the 2-bit
  # warm copy pass (warm_pack.cpp, any src/moe/warm_format.hpp format) on the same pack
  add_executable(ergo_pack_test src/models/ergo/pack_test.cpp src/models/ergo/pack.cpp src/models/ergo/warm_pack.cpp)
  target_include_directories(ergo_pack_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(ergo_pack_test PRIVATE model_file platform warnings)
  target_compile_definitions(ergo_pack_test PRIVATE ERGO_TESTDATA_DIR="${CMAKE_CURRENT_LIST_DIR}/../src/models/ergo/testdata")
  basalt_cpu_test(NAME ergo_pack_test COMMAND ergo_pack_test)
  set_tests_properties(ergo_pack_test PROPERTIES TIMEOUT 30)
  # the expert block cache: block LFU with aging, the precision tiers, pins; red cases where whole-expert LRU differs
  add_executable(ergo_expert_cache_test src/models/ergo/expert_cache_test.cpp)
  target_include_directories(ergo_expert_cache_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(ergo_expert_cache_test PRIVATE warnings)
  basalt_cpu_test(NAME ergo_expert_cache_test COMMAND ergo_expert_cache_test)
  set_tests_properties(ergo_expert_cache_test PROPERTIES TIMEOUT 30)
  # the 2-bit warm tier: MXFP4 to Q2 on synthetic blocks, the half-step bound, the block-aligned layout, refusals
  add_executable(ergo_q2_test src/models/ergo/q2_test.cpp)
  target_include_directories(ergo_q2_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(ergo_q2_test PRIVATE warnings)
  basalt_cpu_test(NAME ergo_q2_test COMMAND ergo_q2_test)
  set_tests_properties(ergo_q2_test PROPERTIES TIMEOUT 30)
  # warm restart: the cache snapshot's round trip, its refusals (another pack or block size, damage), preload order
  add_executable(ergo_cache_snapshot_test src/models/ergo/cache_snapshot_test.cpp)
  target_include_directories(ergo_cache_snapshot_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(ergo_cache_snapshot_test PRIVATE platform warnings)
  basalt_cpu_test(NAME ergo_cache_snapshot_test COMMAND ergo_cache_snapshot_test)
  set_tests_properties(ergo_cache_snapshot_test PROPERTIES TIMEOUT 30)
endif()
if(BASALT_CUDA)
  # the ops of src/models/ergo/ref_ops.hpp on the device (kernels/ops.cu): the RMS norm, the residual gate, the sigmoid
  # top-k router, the two MXFP4 products of a routed expert and the BF16 rounding that closes it
  add_library(ergo_kernels STATIC src/models/ergo/kernels/ops.cu src/models/ergo/kernels/spec_target.cu)
  target_include_directories(ergo_kernels PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  # spec_target.cu is the speculative loop's view of the model (spec::Verifier over verify_window_launch)
  target_link_libraries(ergo_kernels PUBLIC ${_gpu_runtime_target} spec_run)
  if(BUILD_TESTING)
    # every launcher against the CPU reference on the same seeded inputs, plus the router's tie rule and short row, the
    # expert on testdata/ref_ops_blob.bin and each launcher's geometry refusals
    add_executable(ergo_ops_gpu_test src/models/ergo/kernels/ops_gpu_test.cu)
    target_include_directories(ergo_ops_gpu_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include
                                                         ${_gpu_include_directories})
    target_link_libraries(ergo_ops_gpu_test PRIVATE ergo_kernels warnings)
    target_compile_definitions(ergo_ops_gpu_test PRIVATE ERGO_TESTDATA_DIR="${CMAKE_CURRENT_LIST_DIR}/../src/models/ergo/testdata")
    basalt_gpu_test(NAME ergo_ops_gpu_test COMMAND ergo_ops_gpu_test)
    set_tests_properties(ergo_ops_gpu_test PROPERTIES TIMEOUT 60)
  endif()
endif()

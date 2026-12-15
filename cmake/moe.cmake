# cmake/moe.cmake - the shared MoE expert cache and its warm-restart snapshot: the model-neutral code any MoE model
# that streams experts from disk uses.  The tests here run on a synthetic non-ergo layout (a qwen-style and a
# deepseek-style model), so the shared code is held to a model other than the one it came from.
if(BUILD_TESTING)
  # the block-level LFU with aging, the precision tiers, the pins and the layout bounds, on a non-ergo layout
  add_executable(moe_block_cache_test src/moe/block_cache_test.cpp)
  target_include_directories(moe_block_cache_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(moe_block_cache_test PRIVATE warnings)
  basalt_cpu_test(NAME moe_block_cache_test COMMAND moe_block_cache_test)
  set_tests_properties(moe_block_cache_test PROPERTIES TIMEOUT 30)
  # the warm restart: the snapshot round trip, its refusals (another pack, another block size) and the reload order
  add_executable(moe_cache_snapshot_test src/moe/cache_snapshot_test.cpp)
  target_include_directories(moe_cache_snapshot_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(moe_cache_snapshot_test PRIVATE platform warnings)
  basalt_cpu_test(NAME moe_cache_snapshot_test COMMAND moe_cache_snapshot_test)
  set_tests_properties(moe_cache_snapshot_test PROPERTIES TIMEOUT 30)
endif()

# the source-pack identity (sha256 of the sorted section digests, pack size, block size, warm format) that the warm
# copy and the warm-restart snapshot carry, so neither is ever used with other model files
if(BUILD_TESTING)
  add_executable(moe_pack_identity_test src/moe/pack_identity_test.cpp)
  target_include_directories(moe_pack_identity_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(moe_pack_identity_test PRIVATE warnings)
  basalt_cpu_test(NAME moe_pack_identity_test COMMAND moe_pack_identity_test)
  set_tests_properties(moe_pack_identity_test PROPERTIES TIMEOUT 60)
endif()

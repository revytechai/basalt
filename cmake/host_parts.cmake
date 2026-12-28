# cmake/host_parts.cmake - libraries that need no GPU runtime and that both builds link: the one with CUDA (cmake/core_libs.cmake,
# cmake/model_libs.cmake) and the one without (cmake/program_host.cmake), and the offload layer in either. Included before all of them.

# ---- trace (profiler ranges) ------------------------------------------
# The one file with the NVTX headers, which compile the whole library into every file that includes them.
add_library(trace STATIC src/core/trace.cpp)
target_include_directories(trace PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(trace PUBLIC warnings ${CMAKE_DL_LIBS})
if(BASALT_NVTX AND BASALT_NVTX_INCLUDE_DIR)
  target_compile_definitions(trace PRIVATE BASALT_NVTX=1)
  target_include_directories(trace SYSTEM PRIVATE ${BASALT_NVTX_INCLUDE_DIR})
  if(WIN32)   # the NVTX headers include <windows.h>
    target_compile_definitions(trace PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
endif()

# ---- core_host (the parts of core that need no GPU runtime) -----------
add_library(core_host STATIC src/core/conversation_buffer.cpp src/core/conversation_cache.cpp src/core/conversation_memory.cpp
                             src/core/conversation_pool.cpp src/core/conversation_prefault.cpp src/core/diag.cpp
                             src/core/kv_floor.cpp src/core/load_progress.cpp src/core/protocol.cpp src/core/tier_policy.cpp)
target_include_directories(core_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(core_host PUBLIC platform warnings)

# ---- draft_lists (the block drafter's vocabulary list) ----------------
# The CUDA engine of Qwen4 and its Vulkan model (cmake/offload.cmake) read the same lists.
add_library(draft_lists STATIC src/models/qwen4exp/decode/dflash2_vocab.cpp)
target_include_directories(draft_lists PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(draft_lists PUBLIC platform model_file artifact warnings)

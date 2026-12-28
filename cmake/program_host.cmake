# cmake/program_host.cmake - the `basalt` program of a build without CUDA (BASALT_CUDA=OFF), for hosts whose cards another
# backend drives. Included by cmake/host_only.cmake.
#
# It is the CUDA build's program, serve loop included, with src/program/no_cuda.cpp linked in place of the files that call the
# CUDA runtime (src/program/cli/gpu.cpp, src/core/checkpoint_transfer.cpp). BASALT_NO_CUDA leaves the CUDA parts out of the shared
# files; a CUDA call in shared code outside such a guard does not compile here (include/basalt/core/gpu_handles.hpp).
#
# The source lists repeat those of cmake/programs.cmake, cmake/model_libs.cmake, cmake/core_libs.cmake and
# tools/vision/CMakeLists.txt for the parts used here. tools/check_host_only.py (host_only_sources_test) names a source added
# there and missing here; add it below, or to the check's list of what this program leaves out, with the reason.
include(${CMAKE_CURRENT_LIST_DIR}/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/flag_table.cmake)

# the commit stamp `--version` prints, refreshed on every build as in cmake/programs.cmake
set(_host_stamp ${CMAKE_BINARY_DIR}/stamp/basalt_git.h)
set(_host_stamp_run ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_host_stamp} -P ${CMAKE_CURRENT_LIST_DIR}/git_stamp.cmake)
execute_process(COMMAND ${_host_stamp_run})
add_custom_target(git_stamp COMMAND ${_host_stamp_run} BYPRODUCTS ${_host_stamp} COMMENT "Refreshing the commit stamp")

# the adapter registry and the flag table, as in cmake/model_libs.cmake, less src/model/start.cpp (the start that loads a CUDA model) and src/model/batch_driver.cpp (the batch driver on CUDA streams)
add_library(model STATIC src/model/registry.cpp src/model/flag_table.cpp src/model/rope_flags.cpp src/model/kv_formats.cpp src/model/memory_plan.cpp src/model/route_flags.cpp
  src/model/batch_check.cpp src/model/session_check.cpp src/model/session_continuation.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp
  src/model/batch_window.cpp src/model/adapter.cpp)
target_compile_definitions(model PUBLIC BASALT_NO_CUDA=1 PRIVATE BASALT_KNOWN_MODELS="${_basalt_known}" BASALT_BUILT_MODELS="${_basalt_built}")
target_include_directories(model PUBLIC include PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(model PUBLIC artifact core_host trace PRIVATE warnings)
# the files of --adapter, as in cmake/model_libs.cmake: the shared program reads the flag, and the start on another backend refuses it
add_library(adapter_files STATIC src/adapter/adapter.cpp src/adapter/read_gguf.cpp src/adapter/read_peft.cpp)
target_link_libraries(adapter_files PUBLIC artifact platform warnings)
# the rest of the shared program: the serve loop, the grammar, the tokenizer, the conversation store and the host half of the video reader
add_library(program_host STATIC
  src/program/serve/commands.cpp src/program/serve/batch_round.cpp src/program/serve/slot_window.cpp src/program/serve/protocol.cpp
  src/program/serve/runtime.cpp src/program/serve/request.cpp src/program/serve/request_finish.cpp src/program/serve/request_image.cpp
  src/program/serve/request_parse.cpp src/program/serve/request_prefill.cpp src/program/serve/request_restore.cpp
  src/program/serve/prompt_handles.cpp src/program/serve/shared_prompt.cpp src/program/serve/session_engine.cpp
  src/program/serve/session_copy.cpp src/program/serve/session_park.cpp
  src/program/serve/session_pool.cpp src/program/serve/session_request.cpp src/program/serve/session_request_read.cpp
  src/program/serve/session_swap.cpp src/program/serve/session_write.cpp src/program/serve/runtime_state.cpp
  src/program/serve/batch_plan.cpp src/program/serve/decode_gaps.cpp src/program/ppl_gate.cpp
  src/program/json_scan.cpp src/program/grammar/json_value.cpp
  src/program/cli/tokens.cpp src/program/cli/help.cpp
  src/program/load_summary.cpp src/program/community_row.cpp src/program/model_registry.cpp src/program/host_rates.cpp
  src/program/gpu_select.cpp src/program/image_loan.cpp
  src/program/grammar/grammar.cpp src/program/grammar/grammar_mask.cpp src/program/grammar/grammar_parse.cpp
  src/program/grammar/schema.cpp src/program/grammar/schema_tools.cpp src/program/grammar/schema_tool_params.cpp
  src/program/grammar/schema_free_text.cpp src/program/grammar/json_schema.cpp
  src/program/grammar/schema_convert.cpp src/program/grammar/schema_convert_rules.cpp
  src/program/grammar/schema_convert_pattern.cpp src/program/grammar/schema_convert_charset.cpp
  src/program/grammar/schema_convert_visit.cpp
  src/program/grammar/guard.cpp src/program/grammar/json_key_guard.cpp src/program/script_guard.cpp
  src/program/tokenizer/bpe.cpp src/program/tokenizer/bpe_merge.cpp src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
  src/program/tokenizer/pretok_glm4.cpp src/program/tokenizer/pretok_cased.cpp
  src/core/conversation_store.cpp src/core/conversation_store_format.cpp src/core/conversation_store_load.cpp
  src/core/conversation_store_write.cpp src/core/host_range_lock.cpp src/core/trace_recorder.cpp
  src/core/profile_save_path.cpp
  src/vision/preprocess.cpp src/vision/ffmpeg_api.cpp src/vision/video.cpp src/vision/mrope_positions.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  target_sources(program_host PRIVATE src/vision/preprocess_avx2.cpp)   # called only after a run-time CPU check
  set_source_files_properties(src/vision/preprocess_avx2.cpp PROPERTIES COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-mavx2;-mfma;-mf16c;-mno-avx512f>")
endif()
target_include_directories(program_host PUBLIC include PRIVATE src/program/tokenizer src/vision ${CMAKE_BINARY_DIR}/generated ${CMAKE_BINARY_DIR}/stamp)
target_link_libraries(program_host PUBLIC adapter_files model spec model_file platform Threads::Threads PRIVATE warnings)
add_dependencies(program_host git_stamp)
# what the CUDA files define in a CUDA build; the two libraries name each other's functions, so each links the other
add_library(program_no_cuda STATIC src/program/no_cuda.cpp src/program/cli/doctor.cpp)
target_link_libraries(program_no_cuda PUBLIC program_host backend PRIVATE warnings)
target_link_libraries(program_host PUBLIC program_no_cuda)

# Qwen4's adapter without its engine: what the pack is, its flags, its tokens and its chat form
if(BASALT_MODEL_QWEN4EXP)
  add_library(model_qwen4exp STATIC src/models/qwen4exp/adapter.cpp src/models/qwen4exp/flags.cpp)
  target_include_directories(model_qwen4exp PUBLIC src PRIVATE src/program/tokenizer)
  target_link_libraries(model_qwen4exp PUBLIC program_host PRIVATE warnings)
endif()

# the composition root, a target of its own as in cmake/model_libs.cmake (tools/check_model_layering.sh)
add_library(models STATIC src/models/builtin.cpp src/models/registry_table.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(models PUBLIC program_host PRIVATE warnings)
foreach(_m IN LISTS BASALT_MODELS)
  target_link_libraries(models PUBLIC model_${_m})
endforeach()
# The model's start on the Vulkan backend. A Vulkan build without it would be a program that runs no model and does not say so.
if(TARGET model_qwen4a3b_vk)
  target_link_libraries(models PUBLIC model_qwen4a3b_vk)
  target_compile_definitions(models PRIVATE BASALT_QWEN4_OP_MODEL=1)
elseif("vulkan" IN_LIST BASALT_BACKENDS)
  message(FATAL_ERROR "basalt: the Vulkan backend is on, but this build has no Qwen4-35B-A3B for it (model_qwen4a3b_vk): the CPU expert kernels it needs "
                      "are not built for ${CMAKE_SYSTEM_PROCESSOR} without CUDA (cmake/kernels_cpu_host.cmake). -DBASALT_VULKAN=OFF builds without the backend")
endif()

add_executable(basalt src/program/generate.cpp src/program/generate/configure.cpp src/program/generate/adapter.cpp
  src/program/generate/backend_start.cpp
  src/program/cli/arguments.cpp src/program/cli/serve.cpp src/program/cli/startup.cpp src/program/cli/backend.cpp src/program/cli/backend_flags.cpp
  src/program/cli/doctor_run.cpp src/program/cli/config_check.cpp)
target_include_directories(basalt PRIVATE ${CMAKE_BINARY_DIR}/generated ${CMAKE_BINARY_DIR}/stamp)
target_link_libraries(basalt PRIVATE models program_host op_start backend warnings)
add_dependencies(basalt git_stamp)
basalt_ship_to_bin(basalt)
install(TARGETS basalt RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(BUILD_TESTING)
  # what the program answers and how it refuses; it needs no driver
  basalt_cpu_test(NAME no_cuda_program_test
    COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:basalt> -DREADER=$<TARGET_FILE:pack_reader_test> -DDATA=${CMAKE_CURRENT_SOURCE_DIR}/data/profiles
            -DPACK=${CMAKE_CURRENT_BINARY_DIR}/no_cuda_program_tiny.basalt -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/no_cuda_program_test.cmake)
  set_tests_properties(no_cuda_program_test PROPERTIES TIMEOUT 300)
  add_executable(no_cuda_parts_test tests/program/no_cuda_parts_test.cpp)
  target_link_libraries(no_cuda_parts_test PRIVATE program_host warnings)
  basalt_cpu_test(NAME no_cuda_parts_test COMMAND no_cuda_parts_test)
  set_tests_properties(no_cuda_parts_test PROPERTIES TIMEOUT 60)
  add_executable(doctor_test tests/program/doctor_test.cpp src/program/cli/doctor.cpp)   # as in cmake/doctor.cmake
  target_include_directories(doctor_test PRIVATE include src/program/cli)
  target_link_libraries(doctor_test PRIVATE warnings)
  basalt_cpu_test(NAME doctor_test COMMAND doctor_test)
  set_tests_properties(doctor_test PROPERTIES TIMEOUT 30)
  if(CMAKE_READELF AND NOT WIN32 AND NOT APPLE)
    basalt_cpu_test(NAME no_cuda_link_test
      COMMAND ${CMAKE_COMMAND} -DREADELF=${CMAKE_READELF} -DPROGRAM=$<TARGET_FILE:basalt> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/no_cuda_link_test.cmake)
    set_tests_properties(no_cuda_link_test PROPERTIES TIMEOUT 30)
  endif()
  if("vulkan" IN_LIST BASALT_BACKENDS)
    # on a machine with a Vulkan device the program itself lists it, and without a pack the backend chosen refuses in words
    basalt_vulkan_run(no_cuda_list_backends_test basalt --list-backends)
    set_tests_properties(no_cuda_list_backends_test no_cuda_list_backends_test_gpu PROPERTIES PASS_REGULAR_EXPRESSION "vulkan: available")
    basalt_vulkan_run(vulkan_device_line_once_test basalt --list-backends)   # the same run: each device's own line comes once
    set_tests_properties(vulkan_device_line_once_test vulkan_device_line_once_test_gpu PROPERTIES FAIL_REGULAR_EXPRESSION "vulkan: device 0: .*vulkan: device 0: ")
    basalt_vulkan_run(no_cuda_choose_vulkan_test basalt --backend vulkan --device 0)   # --device 0 names the device: lavapipe, a CPU implementation, runs only when it is named
    set_tests_properties(no_cuda_choose_vulkan_test no_cuda_choose_vulkan_test_gpu PROPERTIES PASS_REGULAR_EXPRESSION "backend vulkan: no model was started on it")
    # the program cannot exit 77 for a test: where there is no driver, the loader's own words say so. The lavapipe entries skip on them only when this
    # configure found no lavapipe at all; one that was found and does not load is a failure
    set(_no_driver no_cuda_list_backends_test_gpu vulkan_device_line_once_test_gpu no_cuda_choose_vulkan_test_gpu)
    if(NOT BASALT_LAVAPIPE_ICD)
      list(APPEND _no_driver no_cuda_list_backends_test vulkan_device_line_once_test no_cuda_choose_vulkan_test)
    endif()
    set_tests_properties(${_no_driver} PROPERTIES SKIP_REGULAR_EXPRESSION "VK_ERROR_INCOMPATIBLE_DRIVER")
    # a device named on a machine whose loader finds no driver (no ICD configured): the refusal says why, with the loader's result and the hint, not only that no backend lists a device
    basalt_cpu_test(NAME no_cuda_no_driver_test
      COMMAND ${CMAKE_COMMAND} -E env VK_ICD_FILENAMES=${CMAKE_BINARY_DIR}/no-such-icd.json VK_DRIVER_FILES=${CMAKE_BINARY_DIR}/no-such-icd.json $<TARGET_FILE:basalt> --backend vulkan --device 0)
    set_tests_properties(no_cuda_no_driver_test PROPERTIES TIMEOUT 30 PASS_REGULAR_EXPRESSION
      "no backend lists a device to choose from; vulkan: vkCreateInstance: VK_ERROR_INCOMPATIBLE_DRIVER \\(no driver found, or none could start; VK_LOADER_DEBUG=error shows why\\)")
    if(TARGET model_qwen4a3b_vk)
      # the serve loop itself over a small pack, driven by a client over its protocol: a chat in both KV formats, every kind of request, a restart on the cache folder
      add_executable(serve_loop_vulkan_test tests/program/serve_loop_vulkan_test.cpp)
      target_include_directories(serve_loop_vulkan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests/offload ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend
        ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan ${CMAKE_BINARY_DIR}/generated/vulkan ${BASALT_VULKAN_INCLUDE_DIR})
      target_link_libraries(serve_loop_vulkan_test PRIVATE models program_host op_start backend warnings)
      # --vram-reserve-mib from the options into the request a model's factory is given (start_on_backend), over a factory that keeps it
      add_executable(backend_start_reserves_test tests/program/backend_start_reserves_test.cpp src/program/generate/backend_start.cpp)
      target_include_directories(backend_start_reserves_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend
        ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan ${CMAKE_BINARY_DIR}/generated/vulkan ${BASALT_VULKAN_INCLUDE_DIR})
      target_link_libraries(backend_start_reserves_test PRIVATE models program_host op_start backend warnings)
      basalt_vulkan_run(backend_start_reserves_test backend_start_reserves_test)
      basalt_vulkan_run(serve_loop_chat_fp16_test serve_loop_vulkan_test chat fp16)
      basalt_vulkan_run(serve_loop_chat_int8_test serve_loop_vulkan_test chat int8)
      basalt_vulkan_run(serve_loop_requests_test serve_loop_vulkan_test requests)
      basalt_vulkan_run(serve_loop_restart_test serve_loop_vulkan_test restart)
      basalt_vulkan_run(serve_loop_lookup_test serve_loop_vulkan_test lookup)
      basalt_vulkan_run(serve_loop_drafter_test serve_loop_vulkan_test drafter)
      basalt_vulkan_run(serve_loop_pack_drafter_test serve_loop_vulkan_test pack-drafter)
      set_tests_properties(serve_loop_pack_drafter_test PROPERTIES TIMEOUT 900)
      basalt_vulkan_run(serve_loop_cancel_test serve_loop_vulkan_test cancel)
      basalt_vulkan_run(serve_loop_lost_test serve_loop_vulkan_test lost)
      basalt_vulkan_run(serve_loop_slots_test serve_loop_vulkan_test slots)
      set_tests_properties(serve_loop_slots_test PROPERTIES TIMEOUT 900)
      set_tests_properties(serve_loop_chat_fp16_test serve_loop_chat_int8_test serve_loop_requests_test serve_loop_restart_test serve_loop_lookup_test serve_loop_drafter_test serve_loop_cancel_test
        serve_loop_lost_test PROPERTIES TIMEOUT 900)
    endif()
    if(TARGET model_run)   # the real pack, where BASALT_QWEN4_PACK names one
      basalt_vulkan_run(no_cuda_real_pack_test ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:basalt> -DTOOL=$<TARGET_FILE:model_run> -DIDS=${CMAKE_CURRENT_SOURCE_DIR}/tests/parity/qwen4/prose.ids
                        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/no_cuda_real_pack_test.cmake)
      set_tests_properties(no_cuda_real_pack_test no_cuda_real_pack_test_gpu PROPERTIES TIMEOUT 3600 SKIP_REGULAR_EXPRESSION "SKIP: ")
      set_property(TEST no_cuda_real_pack_test_gpu APPEND PROPERTY SKIP_REGULAR_EXPRESSION "VK_ERROR_INCOMPATIBLE_DRIVER")
      if(NOT BASALT_LAVAPIPE_ICD)
        set_property(TEST no_cuda_real_pack_test APPEND PROPERTY SKIP_REGULAR_EXPRESSION "VK_ERROR_INCOMPATIBLE_DRIVER")
      endif()
    endif()
  endif()
endif()

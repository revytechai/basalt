# cmake/vulkan_backend.cmake - the Vulkan backend: sources, shaders, and its tests. Included by cmake/backend/vulkan_runtime.cmake when
# "vulkan" is among the built backends. Nothing here links the Vulkan library: the loader is opened at run time.

set(_vk_dir ${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan)
set(_vk_gen ${CMAKE_BINARY_DIR}/generated/vulkan)
file(MAKE_DIRECTORY ${_vk_gen})
# whether the integer-dot shader is in this build, and the words for --list-backends when it is not (vk_shaders.cpp)
file(CONFIGURE OUTPUT ${_vk_gen}/vk_int_dot_config.h CONTENT
"#pragma once
#define BASALT_VK_HAVE_INT_DOT_SHADER @BASALT_VK_HAVE_INT_DOT_SHADER@
#define BASALT_VK_INT_DOT_NOTE \"@BASALT_VK_INT_DOT_NOTE@\"
" @ONLY NEWLINE_STYLE UNIX)

# One shader: glslc to SPIR-V 1.3 (Vulkan 1.1), then the embedding step writes <name>.spv.h. Extra arguments are glslc's
# (-D defines). The header is a source of the backend, so a changed shader rebuilds what includes it.
set(_vk_headers "")
# every shader with the options it is built with, one line each (name|source|options), for vulkan_shader_compile_test
set(_vk_manifest ${_vk_gen}/shader_manifest.txt)
file(WRITE ${_vk_manifest} "")
file(GLOB _vk_shader_includes CONFIGURE_DEPENDS ${_vk_dir}/shaders/*.glsl)   # every shader is built again when one of them changes
function(basalt_vulkan_shader name source)
  string(JOIN " " _opts ${ARGN})
  file(APPEND ${_vk_manifest} "${name}|${source}|${_opts}\n")
  set(_spv ${_vk_gen}/${name}.spv)
  set(_hdr ${_vk_gen}/${name}.spv.h)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${BASALT_GLSLC} -fshader-stage=compute --target-env=vulkan1.1 -O -I ${_vk_dir}/shaders ${ARGN} -o ${_spv} ${_vk_dir}/shaders/${source}
    DEPENDS ${_vk_dir}/shaders/${source} ${_vk_shader_includes}
    COMMENT "glslc ${source} -> ${name}.spv" VERBATIM)
  add_custom_command(OUTPUT ${_hdr}
    COMMAND ${CMAKE_COMMAND} -DIN=${_spv} -DOUT=${_hdr} -DNAME=${name} -P ${CMAKE_CURRENT_LIST_DIR}/embed_spv.cmake
    DEPENDS ${_spv} ${CMAKE_CURRENT_LIST_DIR}/embed_spv.cmake
    COMMENT "embed ${name}.spv.h" VERBATIM)
  set(_vk_headers ${_vk_headers} ${_hdr} PARENT_SCOPE)
endfunction()

set(_vk_shared_only -DREDUCE_SHARED_ONLY=1)   # the module of a reducing shader that has no subgroup operation in it
basalt_vulkan_shader(scale scale.comp)
basalt_vulkan_shader(add add.comp)
basalt_vulkan_shader(mul mul.comp)
basalt_vulkan_shader(silu silu.comp)
basalt_vulkan_shader(rms_norm_rows rms_norm_rows.comp)
basalt_vulkan_shader(rms_norm_rows_shared rms_norm_rows.comp ${_vk_shared_only})
basalt_vulkan_shader(softmax_rows softmax_rows.comp)
basalt_vulkan_shader(softmax_rows_shared softmax_rows.comp ${_vk_shared_only})
basalt_vulkan_shader(matvec_f32 matvec.comp)
basalt_vulkan_shader(matvec_f32_shared matvec.comp ${_vk_shared_only})
basalt_vulkan_shader(matvec_f16 matvec.comp -DWEIGHTS_F16=1)
basalt_vulkan_shader(matvec_f16_shared matvec.comp -DWEIGHTS_F16=1 ${_vk_shared_only})
basalt_vulkan_shader(matmul_f32 matmul.comp)
basalt_vulkan_shader(matmul_f16 matmul.comp -DA_F16=1 -DB_F16=1)
basalt_vulkan_shader(matmul_f32_f16 matmul.comp -DB_F16=1)   # f32 activations by f16 weights
basalt_vulkan_shader(matmul_f16_f32 matmul.comp -DA_F16=1)   # f16 weights by f32 activations

basalt_vulkan_shader(rope rope.comp)
basalt_vulkan_shader(kv_write kv_write.comp)
basalt_vulkan_shader(attention attention.comp)
basalt_vulkan_shader(matvec_q8_0 matvec_q8_0.comp)
basalt_vulkan_shader(matvec_q8_0_shared matvec_q8_0.comp ${_vk_shared_only})
basalt_vulkan_shader(quantize_act quantize_act.comp)
# the integer-dot matvec needs a glslc that knows GL_EXT_integer_dot_product (cmake/glslc_check.cmake): without one it is left out, and
# the plain Q8_0 matvec is the only path
if(BASALT_VK_HAVE_INT_DOT_SHADER)
  basalt_vulkan_shader(matvec_q8_0_dot matvec_q8_0_dot.comp)
  basalt_vulkan_shader(matvec_q8_0_dot_shared matvec_q8_0_dot.comp ${_vk_shared_only})
endif()
basalt_vulkan_shader(embed_f16 embed.comp)
basalt_vulkan_shader(embed_q8_0 embed.comp -DTABLE_Q8=1)
basalt_vulkan_shader(add_rms_norm add_rms_norm.comp)
basalt_vulkan_shader(add_rms_norm_shared add_rms_norm.comp ${_vk_shared_only})
basalt_vulkan_shader(swiglu swiglu.comp)
basalt_vulkan_shader(argmax argmax.comp)
basalt_vulkan_shader(argmax_part argmax_part.comp)
basalt_vulkan_shader(argmax_merge argmax_merge.comp)
basalt_vulkan_shader(moe_route_rank moe_route_rank.comp)
basalt_vulkan_shader(quantize_q8_0_lanes quantize_q8_0_lanes.comp)
basalt_vulkan_shader(sample sample.comp)

# the routed half of a mixture-of-experts layer: the router, the packed 4-bit and 8-bit expert rows, the combine (vk_ops_moe.cpp).
# None reduces through reduce.glsl: each sums in a fixed shared-memory tree of its own, so one module serves every device.
basalt_vulkan_shader(moe_route moe_route.comp)
basalt_vulkan_shader(moe_gate_up_nvfp4 moe_gate_up.comp)
basalt_vulkan_shader(moe_gate_up_mxfp8 moe_gate_up.comp -DFMT_MXFP8=1)
basalt_vulkan_shader(moe_down_nvfp4 moe_down.comp)
basalt_vulkan_shader(moe_down_mxfp8 moe_down.comp -DFMT_MXFP8=1)
basalt_vulkan_shader(moe_combine moe_combine.comp)
# the experts in several banks: by bank (one dispatch a bank) and by device address (one dispatch; Vulkan 1.2 for the buffer references, made into
# a pipeline only on a device that has bufferDeviceAddress)
foreach(_fmt nvfp4 mxfp8)
  set(_fdef "")
  if(_fmt STREQUAL "mxfp8")
    set(_fdef -DFMT_MXFP8=1)
  endif()
  basalt_vulkan_shader(moe_gate_up_banked_${_fmt} moe_gate_up.comp -DBANKED=1 ${_fdef})
  basalt_vulkan_shader(moe_down_banked_${_fmt} moe_down.comp -DBANKED=1 ${_fdef})
  basalt_vulkan_shader(moe_gate_up_address_${_fmt} moe_gate_up.comp -DADDRESS=1 ${_fdef} --target-env=vulkan1.2)
  basalt_vulkan_shader(moe_down_address_${_fmt} moe_down.comp -DADDRESS=1 ${_fdef} --target-env=vulkan1.2)
  # the banked experts over pairs grouped by expert: a weight row decoded once for all the rows of its expert (fp4_group.glsl)
  basalt_vulkan_shader(moe_gate_up_grouped_${_fmt} moe_gate_up_grouped.comp ${_fdef})
  basalt_vulkan_shader(moe_down_grouped_${_fmt} moe_down_grouped.comp ${_fdef})
endforeach()
# the dense formats and the activation rounding (vk_ops_dense.cpp); like the expert shaders, each sums in a fixed tree of its own
basalt_vulkan_shader(quantize_q8_0_blocks quantize_q8_0_blocks.comp)
basalt_vulkan_shader(quantize_q8_0_values quantize_q8_0_values.comp)
basalt_vulkan_shader(matvec_i8_rows matvec_i8_rows.comp)
basalt_vulkan_shader(matvec_fp8_rows matvec_fp8_rows.comp)
basalt_vulkan_shader(matvec_bf16 matvec_bf16.comp)
basalt_vulkan_shader(w8a8_quantize w8a8_quantize.comp)
basalt_vulkan_shader(head_i8 head_i8.comp)
basalt_vulkan_shader(iq4nl_rows iq4nl_rows.comp)
# the hyper-connection mix and write and the per-layer n-gram block's two halves (vk_ops_hc.cpp); sums are fixed trees, one module serves every device
basalt_vulkan_shader(hc_mix hc_mix.comp)
basalt_vulkan_shader(hc_write hc_write.comp)
basalt_vulkan_shader(ple_gate ple_gate.comp)
basalt_vulkan_shader(ple_conv ple_conv.comp)
# and for a window of a prompt's rows
basalt_vulkan_shader(ple_gate_rows ple_gate.comp -DROWS=1)
basalt_vulkan_shader(ple_conv_rows ple_conv.comp -DROWS=1)
# the gated delta-net's conv with SiLU and L2, its gates, and its delta rule with the closing norm (vk_ops_gdn.cpp); sums are fixed trees, one module serves every device
basalt_vulkan_shader(gdn_conv_silu_l2 gdn_conv_silu_l2.comp)
basalt_vulkan_shader(gdn_alpha_beta gdn_alpha_beta.comp)
basalt_vulkan_shader(gdn_step_norm gdn_step_norm.comp)
# the same two, the history and the state left in another buffer: a window whose rows may be taken back
basalt_vulkan_shader(gdn_conv_silu_l2_out gdn_conv_silu_l2.comp -DHISTORY_OUT=1)
basalt_vulkan_shader(gdn_step_norm_out gdn_step_norm.comp -DSTATE_OUT=1)
# the STQ-Trellis experts (vk_ops_stq.cpp): the activation prep, the pair-major rows, the finish and the SwiGLU; integer parts exact, fixed trees, no subgroup operation
basalt_vulkan_shader(stq_prep stq_prep.comp)
basalt_vulkan_shader(stq_rows stq_rows.comp)
basalt_vulkan_shader(stq_finish stq_finish.comp)
basalt_vulkan_shader(stq_swiglu stq_swiglu.comp)
# the same ops across the experts of a layer, each expert's rate and blob read from tables (stq_batch.glsl): one dispatch an op for the whole layer
basalt_vulkan_shader(stq_prep_batch stq_prep_batch.comp)
basalt_vulkan_shader(stq_rows_batch stq_rows_batch.comp)
basalt_vulkan_shader(stq_finish_batch stq_finish_batch.comp)
# a layer's routing plan on the device (moe_plan): the pairs sorted by expert, the jobs, the tables the experts read
basalt_vulkan_shader(moe_plan moe_plan.comp)
# MICROBENCH variants (tests/backend/vulkan_microbench.cpp): the slow ops built other ways, to measure what each candidate cause costs. The bit-identical ones are marked in the bench's output; the
# NB_WIDE ones are NOT bit-identical (a measure of what wide loads would buy). None is used by a model.
basalt_vulkan_shader(bench_stream_read stream_read.comp)
basalt_vulkan_shader(bench_gate_up_arith moe_gate_up_grouped.comp -DFP4_ARITH=1)
basalt_vulkan_shader(bench_gate_up_c1 moe_gate_up_grouped.comp -DCOUNT1=1)
basalt_vulkan_shader(bench_gate_up_arith_c1 moe_gate_up_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1)
basalt_vulkan_shader(bench_gate_up_arith_c1_shuf moe_gate_up_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_down_arith moe_down_grouped.comp -DFP4_ARITH=1)
basalt_vulkan_shader(bench_down_c1 moe_down_grouped.comp -DCOUNT1=1)
basalt_vulkan_shader(bench_down_arith_c1 moe_down_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1)
basalt_vulkan_shader(bench_down_arith_c1_shuf moe_down_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_gate_up_rows4 moe_gate_up_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DROWS_PER_WG=4 -DSTAGE_ACT=1)
basalt_vulkan_shader(bench_gate_up_rows8 moe_gate_up_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DROWS_PER_WG=8 -DSTAGE_ACT=1)
basalt_vulkan_shader(bench_gate_up_rows4_shuf moe_gate_up_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DROWS_PER_WG=4 -DSTAGE_ACT=1 -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_down_rows4 moe_down_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DROWS_PER_WG=4 -DSTAGE_ACT=1)
basalt_vulkan_shader(bench_down_rows8 moe_down_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DROWS_PER_WG=8 -DSTAGE_ACT=1)
basalt_vulkan_shader(bench_down_rows4_shuf moe_down_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DROWS_PER_WG=4 -DSTAGE_ACT=1 -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_gate_up_rows8_shuf moe_gate_up_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DROWS_PER_WG=8 -DSTAGE_ACT=1 -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_down_rows8_shuf moe_down_grouped.comp -DFP4_ARITH=1 -DCOUNT1=1 -DROWS_PER_WG=8 -DSTAGE_ACT=1 -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_bf16_rows4_shuf matvec_bf16.comp -DROWS_PER_WG=4 -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_bf16_rows4 matvec_bf16.comp -DROWS_PER_WG=4)
basalt_vulkan_shader(bench_bf16_shuf matvec_bf16.comp -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_bf16_wide matvec_bf16.comp -DNB_WIDE=1)
basalt_vulkan_shader(bench_fp8_rows4 matvec_fp8_rows.comp -DROWS_PER_WG=4)
basalt_vulkan_shader(bench_fp8_shuf matvec_fp8_rows.comp -DTREE_SHUFFLE=1)
basalt_vulkan_shader(bench_fp8_wide matvec_fp8_rows.comp -DNB_WIDE=1)
# NEGATIVE CONTROL of vulkan_stq_parity swiglu: the SwiGLU with the ln2 reduction as a folding driver evaluates it (one f32 constant, the product rounded). It must FAIL the sweep limit on every driver.
basalt_vulkan_shader(bench_stq_swiglu_fold stq_swiglu.comp -DBASALT_EXP_FOLD=1)
# KernelChoices::dense_tokens: a workgroup takes one matrix row for 16 tokens (the same sums as the plain shaders, a weight word loaded once for the 16)
basalt_vulkan_shader(dense_tok_i8 matvec_i8_rows.comp -DTOK_PER_WG=16)
basalt_vulkan_shader(dense_tok_fp8 matvec_fp8_rows.comp -DTOK_PER_WG=16)
basalt_vulkan_shader(dense_tok_bf16 matvec_bf16.comp -DTOK_PER_WG=16)
basalt_vulkan_shader(dense_tok_head head_i8.comp -DTOK_PER_WG=16)
# decode attention over a selection of a paged cache (vk_ops_qsa_attend.cpp): the split-K partials in two pool forms, the merge, the output gate
basalt_vulkan_shader(qsa_attend_splitk_f16 qsa_attend_splitk.comp)
basalt_vulkan_shader(qsa_attend_splitk_q8 qsa_attend_splitk.comp -DKV_INT8=1)
# the same partials with an invocation a (cell, query head): measured against the two above, not used by a model
basalt_vulkan_shader(qsa_attend_lanes_f16 qsa_attend_lanes.comp)
basalt_vulkan_shader(qsa_attend_lanes_q8 qsa_attend_lanes.comp -DKV_INT8=1)
basalt_vulkan_shader(qsa_merge qsa_merge.comp)
basalt_vulkan_shader(qsa_gate_apply qsa_gate_apply.comp)
# the sparse-attention layer's paged cache append (FP16 and int8), the indexer's key append and pooling, the block scores and the radix select
# (vk_ops_qsa_select.cpp); sums are fixed trees, one module serves every device
basalt_vulkan_shader(qsa_kv_append_f16 qsa_kv_append.comp)
basalt_vulkan_shader(qsa_kv_append_q8 qsa_kv_append.comp -DQ8=1)
basalt_vulkan_shader(qsa_idx_append qsa_idx_append.comp)
basalt_vulkan_shader(qsa_block_scores qsa_block_scores.comp)
basalt_vulkan_shader(qsa_block_topk qsa_block_topk.comp)
# the two ops a block drafter needs (vk_ops_draft.cpp)
basalt_vulkan_shader(dyn_conv2 dyn_conv2.comp)
basalt_vulkan_shader(row_topk row_topk.comp)
# a strided copy of rows (copy_rows)
basalt_vulkan_shader(copy_rows copy_rows.comp)
# fused forms (fusion-1): scale + silu, and the shared expert's tail with the stack write
basalt_vulkan_shader(scale_silu scale_silu.comp)
basalt_vulkan_shader(shared_write shared_write.comp)
# the routing plan for more than 128 pairs (a prompt chunk of more than 16 rows)
basalt_vulkan_shader(moe_plan_big moe_plan_big.comp)
# and for more than 2048 pairs (a prompt chunk of more than 256 rows)
basalt_vulkan_shader(moe_plan_blocks moe_plan_blocks.comp)
# KernelChoices::expert_kernel: the coding pass, and the NVFP4 experts on fp16 cooperative matrices (SPIR-V 1.6: full subgroups; run only on a Vulkan 1.3 device that has them)
basalt_vulkan_shader(moe_code moe_code.comp)
# -O0 after the function's -O: the optimiser of shaderc 2023.8 (Ubuntu 24.04) crashes on these two; the driver optimises them itself
basalt_vulkan_shader(moe_experts_mma_gate_up moe_experts_mma.comp -DDOWN=0 --target-env=vulkan1.3 -O0)
basalt_vulkan_shader(moe_experts_mma_down moe_experts_mma.comp -DDOWN=1 --target-env=vulkan1.3 -O0)
# KernelChoices::expert_one_token: the coded experts of one token, where a workgroup reads a row's whole weight in one round trip (no cooperative matrix)
basalt_vulkan_shader(moe_experts_one_gate_up moe_experts_one.comp -DDOWN=0)
basalt_vulkan_shader(moe_experts_one_down moe_experts_one.comp -DDOWN=1)
# KernelChoices::dense_matrix: the coding pass of the dense products, and the products on fp16 cooperative matrices (SPIR-V 1.6: full subgroups; a Vulkan 1.3 device that has them).
# The shape is a build-time constant, so there is a module a shape: the device's 8 x 8 x 8 and its 16 x 16 x 16.
basalt_vulkan_shader(dense_code dense_code.comp)
foreach(_shape 8 16)
  basalt_vulkan_shader(dense_matrix_i8_${_shape} dense_matrix.comp -DCOOP_M=${_shape} -DCOOP_N=${_shape} -DCOOP_K=${_shape} --target-env=vulkan1.3 -O0)
  basalt_vulkan_shader(dense_matrix_fp8_${_shape} dense_matrix.comp -DCOOP_M=${_shape} -DCOOP_N=${_shape} -DCOOP_K=${_shape} -DDENSE_FP8=1 --target-env=vulkan1.3 -O0)
  # the BF16 products: the weights are read as BF16 values and the row's scale is made in the workgroup, so the build binds one buffer less
  basalt_vulkan_shader(dense_matrix_bf16_${_shape} dense_matrix.comp -DCOOP_M=${_shape} -DCOOP_N=${_shape} -DCOOP_K=${_shape} -DDENSE_BF16=1 --target-env=vulkan1.3 -O0)
endforeach()

target_sources(backend PRIVATE
  src/backend/vulkan/vk_memory.cpp src/backend/vulkan/vk_queues.cpp src/backend/vulkan/vk_spirv.cpp src/backend/vulkan/vk_shaders.cpp src/backend/vulkan/vk_backend.cpp ${_vk_headers})
target_sources(backend PRIVATE src/backend/vulkan/vk_runtime.cpp src/backend/vulkan/vk_device.cpp src/backend/vulkan/vk_submit.cpp src/backend/vulkan/vk_events.cpp src/backend/vulkan/vk_host.cpp src/backend/vulkan/vk_batch.cpp src/backend/vulkan/vk_binding_limit.cpp src/backend/vulkan/vk_cache.cpp)
target_sources(backend PRIVATE src/backend/vulkan/vk_kernel_plan.cpp src/backend/vulkan/vk_matrix.cpp src/backend/vulkan/vk_dispatch.cpp src/backend/vulkan/vk_profile.cpp src/backend/vulkan/vk_pipeline_stats.cpp src/backend/vulkan/vk_record.cpp)
target_sources(backend PRIVATE src/backend/vulkan/vk_ops.cpp src/backend/vulkan/vk_ops_model.cpp)
target_sources(backend PRIVATE src/backend/vulkan/vk_ops_hc.cpp src/backend/vulkan/vk_ops_dense.cpp src/backend/vulkan/vk_ops_dense_matrix.cpp)
target_sources(backend PRIVATE src/backend/vulkan/vk_ops_qsa_attend.cpp src/backend/vulkan/vk_ops_gdn.cpp src/backend/vulkan/vk_ops_qsa_select.cpp src/backend/vulkan/vk_ops_draft.cpp)
target_sources(backend PRIVATE src/backend/vulkan/vk_ops_moe.cpp src/backend/vulkan/vk_ops_moe_coded.cpp)
target_sources(backend PRIVATE src/backend/vulkan/vk_ops_stq.cpp)
target_include_directories(backend PRIVATE ${_vk_dir} ${_vk_gen} ${BASALT_VULKAN_INCLUDE_DIR})
# the application and engine names of the instance come from the project name, through one constant (vk_runtime.cpp)
target_compile_definitions(backend PUBLIC "BASALT_PRODUCT_NAME=\"${PROJECT_NAME}\"")

if(NOT BUILD_TESTING)
  return()
endif()

# The Vulkan drivers (ICDs) the tests run on: see cmake/vulkan_icds.cmake. Every test is registered for lavapipe (label
# vulkan-lavapipe, the correctness run that needs no GPU) and for the machine's own GPU drivers (label vulkan-gpu, <test>_gpu); ctest -L
# picks one. Lavapipe is found by name in the system's ICD directories or named (-DBASALT_LAVAPIPE_ICD=<file>); the GPU drivers are the
# other ICD files there or named (-DBASALT_VULKAN_GPU_ICDS=<files, ;-separated>). A driver that is missing makes its entries skip
# with the reason, and the GPU entries never run on lavapipe.
include(${CMAKE_CURRENT_LIST_DIR}/vulkan_icds.cmake)
set(BASALT_VULKAN_ICD_DIRS /usr/local/share/vulkan/icd.d /usr/share/vulkan/icd.d /etc/vulkan/icd.d /usr/local/etc/vulkan/icd.d CACHE STRING
  "The directories the Vulkan tests look for ICD files in")
find_file(BASALT_LAVAPIPE_ICD NAMES lvp_icd.aarch64.json lvp_icd.x86_64.json lvp_icd.json
  PATHS ${BASALT_VULKAN_ICD_DIRS}
  DOC "The lavapipe ICD file the vulkan-lavapipe tests run on")
set(BASALT_VULKAN_GPU_ICDS "" CACHE STRING "The GPU ICD files the vulkan-gpu tests run on; empty: every ICD file in the directories but lavapipe's")
set(BASALT_LAVAPIPE_LIBRARY_PATH "/usr/local/llvm19/lib" CACHE PATH
  "A library directory the lavapipe driver needs on LD_LIBRARY_PATH when it does not find its libraries itself")
basalt_vulkan_icd_scan(DIRS ${BASALT_VULKAN_ICD_DIRS} LAVAPIPE _vk_found_lvp GPU _vk_gpu_icds GPU_OVERRIDE ${BASALT_VULKAN_GPU_ICDS})
# the platform's cache directory, redirected into the build tree: a test run never writes the user's own pipeline cache
set(_vk_env_common "XDG_CACHE_HOME=${CMAKE_BINARY_DIR}/vulkan-test-xdg-cache")
basalt_vulkan_icd_env(KIND lavapipe FILES ${BASALT_LAVAPIPE_ICD} DIRS ${BASALT_VULKAN_ICD_DIRS} OUT _vk_env_lavapipe)
basalt_vulkan_icd_env(KIND gpu FILES ${_vk_gpu_icds} DIRS ${BASALT_VULKAN_ICD_DIRS} OUT _vk_env_gpu)
if(BASALT_LAVAPIPE_ICD)
  # LD_LIBRARY_PATH only when the driver's library does not resolve without it: ldd of it, run without the variable
  file(READ "${BASALT_LAVAPIPE_ICD}" _icd_json)
  string(JSON _icd_lib ERROR_VARIABLE _icd_err GET "${_icd_json}" ICD library_path)
  if(NOT _icd_err AND IS_ABSOLUTE "${_icd_lib}" AND EXISTS "${_icd_lib}")
    execute_process(COMMAND ${CMAKE_COMMAND} -E env --unset=LD_LIBRARY_PATH ldd "${_icd_lib}"
      OUTPUT_VARIABLE _icd_ldd ERROR_VARIABLE _icd_ldd_err RESULT_VARIABLE _icd_ldd_rc)
    if("${_icd_ldd}${_icd_ldd_err}" MATCHES "not found" AND EXISTS "${BASALT_LAVAPIPE_LIBRARY_PATH}")
      list(APPEND _vk_env_lavapipe "LD_LIBRARY_PATH=${BASALT_LAVAPIPE_LIBRARY_PATH}")
      message(STATUS "basalt: lavapipe needs LD_LIBRARY_PATH=${BASALT_LAVAPIPE_LIBRARY_PATH} in the tests")
    endif()
  endif()
  message(STATUS "basalt: the vulkan-lavapipe tests run on ${BASALT_LAVAPIPE_ICD}")
else()
  message(STATUS "basalt: no lavapipe ICD found; the vulkan-lavapipe tests skip (77) and say so")
endif()
if(_vk_gpu_icds)
  message(STATUS "basalt: the vulkan-gpu tests run on ${_vk_gpu_icds}")
else()
  message(STATUS "basalt: no GPU ICD found; the vulkan-gpu tests skip (77) and say so")
endif()

# A Vulkan test: a program over the backend, and one ctest entry per way of running it: <name>[_<tag>] with its arguments.
function(basalt_vulkan_program name)
  add_executable(${name} tests/backend/${name}.cpp)
  target_link_libraries(${name} PRIVATE backend warnings)
  target_include_directories(${name} PRIVATE ${_vk_dir} ${_vk_gen} ${BASALT_VULKAN_INCLUDE_DIR})
endfunction()
# one entry on lavapipe (<test_name>, label vulkan-lavapipe) and one on the GPU drivers (<test_name>_gpu, labels gpu and vulkan-gpu)
# The ONE-QUEUE variant: the tests that use queues, copies, events, streaming and the hand-off run a second time with BASALT_TEST_ONE_QUEUE=1 (the shared Env makes every device with one
# queue only, as a driver with no second queue gives it), as <name>_oneq, label vulkan-one-queue (`ctest -L vulkan-one-queue`). A lavapipe whose compute family has two queues is
# otherwise never exercised in that shape. The whole suite can be run so by hand: BASALT_TEST_ONE_QUEUE=1 ctest -L vulkan-lavapipe.
set(_vk_one_queue_names expert_stream_vulkan_test layer_ring_vulkan_test moe_handoff_vulkan_test moe_handoff_vulkan_banks_test moe_handoff_vulkan_banks_unbounded_test
    moe_handoff_vulkan_onebank_test vulkan_queue_test vulkan_retire_event_test vulkan_retire_queue_test vulkan_retire_buffer_test vulkan_retire_teardown_test vulkan_event_release_test
    vulkan_submit_path_test vulkan_batch_test vulkan_many_submits_test vulkan_host_buffer_test vulkan_contract_test vulkan_kv_banks_test)
function(basalt_vulkan_run test_name program)
  basalt_cpu_test(NAME ${test_name} COMMAND ${program} ${ARGN})
  set_tests_properties(${test_name} PROPERTIES TIMEOUT 300 ENVIRONMENT "${_vk_env_common};${_vk_env_lavapipe}")
  set_property(TEST ${test_name} APPEND PROPERTY LABELS ${BASALT_VULKAN_ICD_LABEL_lavapipe})
  if(test_name IN_LIST _vk_one_queue_names)
    basalt_cpu_test(NAME ${test_name}_oneq COMMAND ${program} ${ARGN})
    set_tests_properties(${test_name}_oneq PROPERTIES TIMEOUT 300 ENVIRONMENT "${_vk_env_common};${_vk_env_lavapipe};BASALT_TEST_ONE_QUEUE=1")
    set_property(TEST ${test_name}_oneq APPEND PROPERTY LABELS ${BASALT_VULKAN_ICD_LABEL_lavapipe} vulkan-one-queue)
  endif()
  basalt_gpu_test(NAME ${test_name}_gpu COMMAND ${program} ${ARGN})
  set_tests_properties(${test_name}_gpu PROPERTIES TIMEOUT 300 ENVIRONMENT "${_vk_env_common};${_vk_env_gpu}")
  set_property(TEST ${test_name}_gpu APPEND PROPERTY LABELS ${BASALT_VULKAN_ICD_LABEL_gpu})
  set_property(GLOBAL APPEND PROPERTY BASALT_VULKAN_RUN_TESTS ${test_name})
endfunction()
# SYNCHRONIZATION VALIDATION: a test run on lavapipe under the Khronos validation layer's synchronization checks, where the layer is installed (a machine without it registers none of these). CLEAN: the run
# must report no hazard (the output must not say SYNC-HAZARD); HAZARD: the run is a deliberately wrong one and the layer must report it (a negative control: the check can fail).
find_file(_vk_validation_json VkLayer_khronos_validation.json PATHS /usr/local/share/vulkan/explicit_layer.d /usr/share/vulkan/explicit_layer.d NO_DEFAULT_PATH)
function(basalt_vulkan_sync_run test_name program expect)
  if(NOT _vk_validation_json)
    return()
  endif()
  get_filename_component(_layer_dir ${_vk_validation_json} DIRECTORY)
  basalt_cpu_test(NAME ${test_name} COMMAND ${program} ${ARGN})
  set_tests_properties(${test_name} PROPERTIES TIMEOUT 900
    ENVIRONMENT "${_vk_env_common};${_vk_env_lavapipe};VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation;VK_LAYER_PATH=${_layer_dir};VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT")
  if(expect STREQUAL "CLEAN")
    set_tests_properties(${test_name} PROPERTIES FAIL_REGULAR_EXPRESSION "SYNC-HAZARD")
  else()
    set_tests_properties(${test_name} PROPERTIES PASS_REGULAR_EXPRESSION "SYNC-HAZARD")
  endif()
  set_property(TEST ${test_name} APPEND PROPERTY LABELS ${BASALT_VULKAN_ICD_LABEL_lavapipe})
endfunction()
# what the file sets on a lavapipe entry afterwards (a longer TIMEOUT, WILL_FAIL, a lock, an environment of its own) holds for its GPU twin and its one-queue twin too: one list, for both kinds
set(_vk_twin_properties TIMEOUT WILL_FAIL SKIP_RETURN_CODE SKIP_REGULAR_EXPRESSION PASS_REGULAR_EXPRESSION FAIL_REGULAR_EXPRESSION RESOURCE_LOCK PROCESSORS RUN_SERIAL COST WORKING_DIRECTORY)
function(_basalt_vulkan_copy_to_twin base twin)
  foreach(_p IN LISTS _vk_twin_properties)
    get_property(_set TEST ${base} PROPERTY ${_p} SET)
    if(_set)
      get_property(_v TEST ${base} PROPERTY ${_p})
      set_property(TEST ${twin} PROPERTY ${_p} "${_v}")
    endif()
  endforeach()
  # the environment the file added to the lavapipe entry (the entry's own driver variables stay the twin's own)
  get_property(_env TEST ${base} PROPERTY ENVIRONMENT)
  list(REMOVE_ITEM _env ${_vk_env_common} ${_vk_env_lavapipe})
  if(_env)
    set_property(TEST ${twin} APPEND PROPERTY ENVIRONMENT "${_env}")
  endif()
endfunction()
function(_basalt_vulkan_gpu_twins)
  get_property(_names GLOBAL PROPERTY BASALT_VULKAN_RUN_TESTS)
  foreach(_t IN LISTS _names)
    _basalt_vulkan_copy_to_twin(${_t} ${_t}_gpu)
    if(TEST ${_t}_oneq)
      _basalt_vulkan_copy_to_twin(${_t} ${_t}_oneq)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER CALL _basalt_vulkan_gpu_twins)

basalt_vulkan_program(vulkan_shader_embed_test)
basalt_vulkan_run(vulkan_shader_embed_test vulkan_shader_embed_test)
basalt_vulkan_program(vulkan_loader_test)
basalt_vulkan_run(vulkan_loader_test vulkan_loader_test present)
# the same program over a driver that is not there: the listing names the failed step and the API's code
basalt_cpu_test(NAME vulkan_loader_absent_test COMMAND vulkan_loader_test absent)
set_tests_properties(vulkan_loader_absent_test PROPERTIES TIMEOUT 60 ENVIRONMENT "VK_ICD_FILENAMES=/nonexistent")
basalt_vulkan_program(vulkan_probe_test)
basalt_vulkan_run(vulkan_probe_test vulkan_probe_test)
basalt_vulkan_program(vulkan_memory_test)
basalt_vulkan_run(vulkan_memory_test vulkan_memory_test)
basalt_vulkan_program(vulkan_sync_test)
basalt_vulkan_run(vulkan_sync_test vulkan_sync_test)
basalt_vulkan_program(vulkan_ops_parity)
basalt_vulkan_run(vulkan_ops_parity_subgroup vulkan_ops_parity subgroup)
basalt_vulkan_run(vulkan_ops_parity_shared vulkan_ops_parity shared)
basalt_vulkan_run(vulkan_ops_parity_module vulkan_ops_parity module)
basalt_vulkan_program(vulkan_matmul_parity)
basalt_vulkan_run(vulkan_matmul_parity_subgroup vulkan_matmul_parity subgroup)
basalt_vulkan_run(vulkan_matmul_parity_shared vulkan_matmul_parity shared)
basalt_vulkan_run(vulkan_matmul_parity_module vulkan_matmul_parity module)
basalt_vulkan_program(vulkan_matmul_mixed_test)
basalt_vulkan_run(vulkan_matmul_mixed_test vulkan_matmul_mixed_test)
basalt_vulkan_program(vulkan_toy_forward_test)
basalt_vulkan_run(vulkan_toy_forward_test vulkan_toy_forward_test)
# the integer-dot paths alone: a skip (77) with the reason where the build made no shader or the device has no integer dot
basalt_vulkan_run(vulkan_toy_forward_dot_test vulkan_toy_forward_test dot)
basalt_vulkan_program(vulkan_queue_plan_test)
basalt_vulkan_run(vulkan_queue_plan_test vulkan_queue_plan_test)
basalt_vulkan_program(vulkan_queue_test)
basalt_vulkan_run(vulkan_queue_test vulkan_queue_test)
basalt_vulkan_program(vulkan_host_buffer_test)
basalt_vulkan_run(vulkan_host_buffer_test vulkan_host_buffer_test)
basalt_vulkan_program(vulkan_contract_test)
basalt_vulkan_run(vulkan_contract_test vulkan_contract_test)
# a device with one queue only: work of another Queue object runs behind the work gathered on the device's own queue (the expert stream's copy behind its gap)
basalt_vulkan_program(vulkan_one_queue_test)
basalt_vulkan_run(vulkan_one_queue_test vulkan_one_queue_test)
basalt_vulkan_program(vulkan_retire_test)
foreach(_w event queue buffer teardown)
  basalt_vulkan_run(vulkan_retire_${_w}_test vulkan_retire_test ${_w})
endforeach()
foreach(_t vulkan_rope_test vulkan_attention_test vulkan_q8_matvec_test vulkan_small_ops_test vulkan_record_test vulkan_embed_windows_test vulkan_sampler_test vulkan_pipeline_cache_test)
  basalt_vulkan_program(${_t})
  basalt_vulkan_run(${_t} ${_t})
endforeach()
# the two ops a block drafter needs (dyn_conv2, row_topk) against host references, bit for bit
basalt_vulkan_program(vulkan_draft_ops_test)
foreach(_m dyn_conv2 row_topk)
  basalt_vulkan_run(vulkan_draft_ops_${_m}_test vulkan_draft_ops_test ${_m})
endforeach()
basalt_vulkan_run(vulkan_q8_matvec_dot_test vulkan_q8_matvec_test dot)   # the integer-dot path alone: a skip with the reason where there is none
# the attention half of a sparse-attention layer: decode attention over a selection of a paged cache (fp16 and int8 pools), the output gate, and the
# partial multimodal rotary of the query and key
basalt_vulkan_program(vulkan_qsa_attend_test)
foreach(_m attend int8_dequant gate rope)
  basalt_vulkan_run(vulkan_qsa_attend_${_m}_test vulkan_qsa_attend_test ${_m})
endforeach()
# decode attention's partials with an invocation a (cell, query head), bit for bit the engine's shader
basalt_vulkan_program(vulkan_attend_lanes_test)
basalt_vulkan_run(vulkan_attend_lanes_test vulkan_attend_lanes_test)
basalt_vulkan_program(vulkan_list_test)
basalt_vulkan_run(vulkan_list_test vulkan_list_test)
# the routed half of a mixture-of-experts layer (T2a); the CPU expert kernels are the oracle
# (the host-only build has no kernels_cpu: cmake/kernels_cpu_host.cmake builds the same NEON sources for it; on another host
# architecture there is no oracle and the experts tests are not registered)
include(${CMAKE_CURRENT_LIST_DIR}/kernels_cpu_host.cmake)
basalt_vulkan_program(vulkan_moe_parity)
if(BASALT_CUDA)
  target_link_libraries(vulkan_moe_parity PRIVATE kernels_cpu)
  set(_moe_oracle ON)
elseif(BASALT_KERNELS_CPU_HOST)
  target_link_libraries(vulkan_moe_parity PRIVATE kernels_cpu_host)
  set(_moe_oracle ON)
else()
  set(_moe_oracle OFF)
  message(STATUS "basalt: no CPU expert kernels for this host-only architecture; the moe expert parity tests are not registered")
endif()
target_compile_definitions(vulkan_moe_parity PRIVATE BASALT_MOE_ORACLE=$<BOOL:${_moe_oracle}>)
basalt_vulkan_run(vulkan_moe_parity_route vulkan_moe_parity route)
basalt_vulkan_run(vulkan_moe_parity_combine vulkan_moe_parity combine)
if(_moe_oracle)
  basalt_vulkan_run(vulkan_moe_parity_nvfp4 vulkan_moe_parity experts nvfp4)
  basalt_vulkan_run(vulkan_moe_parity_mxfp8 vulkan_moe_parity experts mxfp8)
endif()
# the dense formats of Qwen4-class packs and the activation rounding (T2b); ggml's quantizers are the oracle of two of them
basalt_vulkan_program(vulkan_dense_formats)
target_link_libraries(vulkan_dense_formats PRIVATE ${BASALT_GGML_QUANTS})
if(BASALT_CUDA)
  target_link_libraries(vulkan_dense_formats PRIVATE kernels_cpu)
elseif(BASALT_KERNELS_CPU_HOST)
  target_link_libraries(vulkan_dense_formats PRIVATE kernels_cpu_host)
endif()
target_compile_definitions(vulkan_dense_formats PRIVATE BASALT_MOE_ORACLE=$<BOOL:${_moe_oracle}>)
set(_dense_ops i8 fp8 bf16 tokens head iq4nl)
if(_moe_oracle)
  list(PREPEND _dense_ops quantize)
endif()
foreach(_op IN LISTS _dense_ops)
  basalt_vulkan_run(vulkan_dense_formats_${_op} vulkan_dense_formats ${_op})
endforeach()
# the same ops over a head-sized matrix (151936 rows, 311 MiB of int8), above lavapipe's binding range: bound as windows of whole rows
foreach(_op i8 fp8 bf16 head)
  basalt_vulkan_run(vulkan_dense_formats_windows_${_op} vulkan_dense_formats windows ${_op})
endforeach()
# the gated delta-net recurrence (T6b): the conv with SiLU and the L2 norm, the gates, and the delta rule with its closing norm
# the device's profiler (model_run --profile): timestamps around each dispatch and copy, and the submit, wait and readback counters
basalt_vulkan_program(vulkan_profile_test)
basalt_vulkan_run(vulkan_profile_test vulkan_profile_test)
# the driver's statistics of each pipeline, through a stand-in for the driver's answer (lavapipe has no VK_KHR_pipeline_executable_properties)
basalt_vulkan_program(vulkan_pipeline_stats_test)
basalt_vulkan_run(vulkan_pipeline_stats_test vulkan_pipeline_stats_test)
# command batching on the device's queue: one submit for a run of commands, bit for bit the immediate results, and the events and host waits that must flush it
basalt_vulkan_program(vulkan_batch_test)
basalt_vulkan_run(vulkan_batch_test vulkan_batch_test)
# a layer's routing plan built on the device (moe_plan): the sort of the pairs by expert and the jobs, integer for integer the host's (offload/pair_plan.hpp)
basalt_vulkan_program(vulkan_plan_test)
basalt_vulkan_run(vulkan_plan_test vulkan_plan_test)
basalt_vulkan_program(vulkan_gdn_test)
foreach(_op conv ab step drift bits)
  basalt_vulkan_run(vulkan_gdn_${_op} vulkan_gdn_test ${_op})
endforeach()
# the sparse-attention layer's cache and block selection (T6d part 1)
# the routing plan built on the device against the host's definition, for 8 to 16384 pairs (moe_plan.comp, moe_plan_big.comp and moe_plan_blocks.comp), and every size from 1 to 16384
basalt_vulkan_program(vulkan_moe_plan_test)
basalt_vulkan_run(vulkan_moe_plan_test vulkan_moe_plan_test)
basalt_vulkan_run(vulkan_moe_plan_sweep vulkan_moe_plan_test sweep)
set_tests_properties(vulkan_moe_plan_sweep PROPERTIES TIMEOUT 1500)
# a strided copy of rows in one dispatch (copy_rows): the gated query's head split was a copy a head
basalt_vulkan_program(vulkan_copy_rows_test)
basalt_vulkan_run(vulkan_copy_rows_test vulkan_copy_rows_test)
basalt_vulkan_program(vulkan_qsa_select_test)
foreach(_op kv idx scores topk sel chain)
  basalt_vulkan_run(vulkan_qsa_select_${_op} vulkan_qsa_select_test ${_op})
endforeach()
# the sparse-attention cache in banks (pools above one binding) and the selection's count written on the device (#2901)
basalt_vulkan_program(vulkan_round_exact_test)
basalt_vulkan_run(vulkan_round_exact_test vulkan_round_exact_test)
basalt_vulkan_program(vulkan_many_submits_test)
basalt_vulkan_run(vulkan_many_submits_test vulkan_many_submits_test)
# the submit path at its limits: a command buffer is submitted as it was ended, the host events counted, the commands behind an unfired one bounded
basalt_vulkan_program(vulkan_submit_path_test)
# the skip rule of the Vulkan tests: a device that opened earlier and does not open now is a failure, never a skip
basalt_vulkan_program(vulkan_open_late_test)
basalt_vulkan_run(vulkan_open_late_test vulkan_open_late_test)
# open and close the device 40 times in one process, through the helper and through the public backend builder: the driver stays loaded (one instance is kept)
basalt_vulkan_program(vulkan_reopen_test)
basalt_vulkan_run(vulkan_reopen_test vulkan_reopen_test)
basalt_vulkan_run(vulkan_submit_path_test vulkan_submit_path_test)
basalt_vulkan_program(vulkan_event_release_test)
basalt_vulkan_run(vulkan_event_release_test vulkan_event_release_test)
# the microbench of the slow ops (dense matvecs, the NVFP4 experts, attention) and their variants; the ctest run is --smoke (tiny shapes: it checks that every bit-identical variant is bit-identical,
# not the times); the real run is on the device
# hazard barriers (per-buffer ordering of the commands of a batch): the write masks, the barrier counts of known patterns, the same bits; then under the synchronization validation layer, clean, and a
# deliberately dropped hazard that the layer must report
basalt_vulkan_program(vulkan_overlap_test)
basalt_vulkan_run(vulkan_overlap_test vulkan_overlap_test)
basalt_vulkan_sync_run(vulkan_overlap_sync_test vulkan_overlap_test CLEAN --clean)
# the router by rank and the lane-an-element activation rounding: the plain kernels' bits
basalt_vulkan_program(vulkan_route_quant_test)
basalt_vulkan_run(vulkan_route_quant_test vulkan_route_quant_test)
# the GPU held (a queue waiting for the host) with uploads and reads of one buffer behind it
basalt_vulkan_program(vulkan_hold_test)
basalt_vulkan_run(vulkan_hold_test vulkan_hold_test)
basalt_vulkan_sync_run(vulkan_overlap_dropped_test vulkan_overlap_test HAZARD --drop)
# KernelChoices: the alternative forms of the NVFP4 experts and the BF16 matvec, the plain kernels' bits for groups of one and of several pairs and for rows the workgroup does not divide
basalt_vulkan_program(vulkan_kernel_choices_test)
basalt_vulkan_run(vulkan_kernel_choices_test vulkan_kernel_choices_test)
# the opt-in variants fit a device only where its limits allow: refused by name at the specification's minimum, taken at GB10's (the audit of workgroup limits asks the same device which shaders are variants)
basalt_vulkan_program(vulkan_variant_limits_test)
basalt_vulkan_run(vulkan_variant_limits_test vulkan_variant_limits_test)
# KernelChoices::dense_tokens: the dense matvecs and the head with a workgroup a matrix row and 16 tokens (a weight word read once for the window), the plain form's bits
# the kernel plan: every set of options selects the plan it always selected (the one place that decides which shader an op family runs), and the run says which shaders ran
basalt_vulkan_program(vulkan_kernel_plan_test)
basalt_vulkan_run(vulkan_kernel_plan_test vulkan_kernel_plan_test)
# the device chooses its forms itself (#2968): the table of proven forms, the diagnostic switch by the names of KernelChoices' fields, and the line that says what runs and why a form is off
basalt_vulkan_program(vulkan_auto_kernels_test)
basalt_vulkan_run(vulkan_auto_kernels_test vulkan_auto_kernels_test)
# KernelChoices::expert_kernel: which expert kernel a request selects and what a refusal says (the device's support is pretended), then the coded experts themselves
basalt_vulkan_program(vulkan_expert_kernel_test)
basalt_vulkan_run(vulkan_expert_kernel_test vulkan_expert_kernel_test)
# the fp16 expert kernel's own text run on the host for every matrix shape, the GB10's 16 x 16 x 16 among them, which no software driver lists: sums, shared memory, addresses, outputs. No device.
basalt_vulkan_program(moe_experts_tiles_test)
target_include_directories(moe_experts_tiles_test PRIVATE ${_vk_dir}/shaders)
basalt_cpu_test(NAME moe_experts_tiles_test COMMAND moe_experts_tiles_test)
set_tests_properties(moe_experts_tiles_test PROPERTIES TIMEOUT 120)
option(BASALT_LAVAPIPE_COOPMAT "The lavapipe of the tests has cooperative matrices (with 256-bit vectors): the tests that need them fail where it does not; OFF: they skip" OFF)
set(_vk_env_coopmat LP_NATIVE_VECTOR_WIDTH=256)
if(BASALT_LAVAPIPE_COOPMAT)
  list(APPEND _vk_env_coopmat BASALT_TEST_EXPECT_COOPMAT=1)
endif()
basalt_vulkan_program(vulkan_moe_experts_test)
basalt_vulkan_run(vulkan_moe_experts_test vulkan_moe_experts_test)
set_tests_properties(vulkan_moe_experts_test PROPERTIES TIMEOUT 1500)
set_property(TEST vulkan_moe_experts_test APPEND PROPERTY ENVIRONMENT ${_vk_env_coopmat})
# KernelChoices::expert_one_token: the coded experts of one token, where a workgroup reads a row's whole weight in one round trip (the values against double, the plan's order, the special rows, the planted faults)
basalt_vulkan_program(vulkan_moe_one_token_test)
basalt_vulkan_run(vulkan_moe_one_token_test vulkan_moe_one_token_test)
set_tests_properties(vulkan_moe_one_token_test PROPERTIES TIMEOUT 1500)
set_property(TEST vulkan_moe_one_token_test APPEND PROPERTY ENVIRONMENT ${_vk_env_coopmat})
basalt_vulkan_program(vulkan_dense_tokens_test)
foreach(_m i8 fp8 bf16 head windows limits minrows)
  basalt_vulkan_run(vulkan_dense_tokens_${_m} vulkan_dense_tokens_test ${_m})
  set_tests_properties(vulkan_dense_tokens_${_m} PROPERTIES TIMEOUT 1500)
endforeach()
# KernelChoices::dense_matrix: the dense int8 and FP8 products of a window on fp16 cooperative matrices (the values against a double oracle, the grouping, the special rows, the planted faults and the refusals)
basalt_vulkan_program(vulkan_dense_matrix_test)
foreach(_m values grouping special faults refusals precision)
  basalt_vulkan_run(vulkan_dense_matrix_${_m} vulkan_dense_matrix_test ${_m})
  set_tests_properties(vulkan_dense_matrix_${_m} PROPERTIES TIMEOUT 1500)
  set_property(TEST vulkan_dense_matrix_${_m} APPEND PROPERTY ENVIRONMENT ${_vk_env_coopmat})
endforeach()
# the timing mode: what a call costs, plain against the 16-tokens form, by matrix and tokens (the smoke checks the bits and the lines on any device; the times are for the GB10)
basalt_vulkan_run(vulkan_dense_tokens_bench_smoke vulkan_dense_tokens_test bench --smoke)
set_tests_properties(vulkan_dense_tokens_bench_smoke PROPERTIES TIMEOUT 600)
basalt_vulkan_program(vulkan_microbench)
basalt_vulkan_run(vulkan_microbench_smoke vulkan_microbench --smoke)
basalt_vulkan_program(vulkan_binding_limit_test)
basalt_vulkan_run(vulkan_binding_limit_test vulkan_binding_limit_test)
# the reducing shaders the parity tests above do not run (matvec_q8_0 and its integer-dot form, add_rms_norm), in the three reduction modes
basalt_vulkan_program(vulkan_reduce_modes_test)
basalt_vulkan_run(vulkan_reduce_modes_subgroup vulkan_reduce_modes_test subgroup)
basalt_vulkan_run(vulkan_reduce_modes_shared vulkan_reduce_modes_test shared)
basalt_vulkan_run(vulkan_reduce_modes_module vulkan_reduce_modes_test module)
# what every shader asks of the device besides buffers (the AMD and Intel readiness audit): workgroup memory, the push block, the subgroup
# not a test: what a sampled token costs on the host and on the device at the real vocabulary (#2912)
basalt_vulkan_program(vulkan_sample_cost)
basalt_vulkan_program(vulkan_workgroup_limits_test)
basalt_vulkan_run(vulkan_workgroup_limits_test vulkan_workgroup_limits_test)
basalt_vulkan_program(vulkan_kv_banks_test)
basalt_vulkan_run(vulkan_kv_banks_test vulkan_kv_banks_test)
set_tests_properties(vulkan_kv_banks_test PROPERTIES TIMEOUT 900)

# the STQ-Trellis (PAIR1) experts (T2c): the CPU kernels are the oracle, so the tests need them like the expert parity tests do
if(_moe_oracle)
  basalt_vulkan_program(vulkan_stq_parity)
  if(BASALT_CUDA)
    target_link_libraries(vulkan_stq_parity PRIVATE kernels_cpu)
  else()
    target_link_libraries(vulkan_stq_parity PRIVATE kernels_cpu_host)
  endif()
  foreach(_m prep rows finish swiglu expert refusals)
    basalt_vulkan_run(vulkan_stq_parity_${_m} vulkan_stq_parity ${_m})
  endforeach()
endif()

# Source rules (script tests, so they run where grep does not), each with a fixture that breaks it so the rule shows it bites.
set(_vk_rules ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/vulkan_rules_test.cmake)
function(basalt_vulkan_rule test_name)
  cmake_parse_arguments(_r "" "FILES;FORBID;REQUIRE;LINE_SELECT;LINE_MUST" "" ${ARGN})
  set(_args -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} "-DFILES=${_r_FILES}")
  foreach(_k IN ITEMS FORBID REQUIRE LINE_SELECT LINE_MUST)
    if(_r_${_k})
      list(APPEND _args "-D${_k}=${_r_${_k}}")
    endif()
  endforeach()
  basalt_cpu_test(NAME ${test_name} COMMAND ${CMAKE_COMMAND} ${_args} -P ${_vk_rules})
endfunction()
function(basalt_vulkan_rule_bites test_name)
  basalt_vulkan_rule(${test_name} ${ARGN})
  set_tests_properties(${test_name} PROPERTIES WILL_FAIL TRUE)
endfunction()
set(_vk_fixture_bad tests/backend/vulkan_fixtures/bad.comp)
set(_vk_fixture_names tests/backend/vulkan_fixtures/bad_names.cpp.txt)
set(_vk_shader_dir src/backend/vulkan/shaders)
# no f64 in a shader (MoltenVK has none): host code builds the constant tables
set(_vk_f64 "double|dvec|dmat|float64|f64")
basalt_vulkan_rule(vulkan_no_f64_test FILES ${_vk_shader_dir} FORBID "${_vk_f64}")
basalt_vulkan_rule_bites(vulkan_no_f64_bite_test FILES ${_vk_fixture_bad} FORBID "${_vk_f64}")
# a wait on the whole queue or device has no place in the backend: `sync` waits on fences with a timeout
set(_vk_idle "QueueWaitIdle|DeviceWaitIdle")
basalt_vulkan_rule(vulkan_no_queue_idle_test FILES src/backend/vulkan FORBID "${_vk_idle}")
basalt_vulkan_rule_bites(vulkan_no_queue_idle_bite_test FILES ${_vk_fixture_names} FORBID "${_vk_idle}")
# the arithmetic of the bit-exact ops is `precise`: no driver may fuse or reassociate it
foreach(_s add mul scale)
  basalt_vulkan_rule(vulkan_precise_${_s}_test FILES ${_vk_shader_dir}/${_s}.comp REQUIRE "precise float")
endforeach()
foreach(_s stq_prep stq_rows stq_finish stq_swiglu gdn_conv_silu_l2)
  basalt_vulkan_rule(vulkan_precise_${_s}_test FILES ${_vk_shader_dir}/${_s}.comp REQUIRE "precise float")
endforeach()
# the experts' last operations are `precise`, in fp4_decode.glsl alone: a shader with its own would let a driver give a window's pairs other bits than a step's
basalt_vulkan_rule(vulkan_precise_expert_tail_test FILES ${_vk_shader_dir}/fp4_decode.glsl REQUIRE "precise float h = ")
basalt_vulkan_rule(vulkan_expert_tail_once_test FILES ${_vk_shader_dir}/moe_gate_up.comp ${_vk_shader_dir}/moe_gate_up_grouped.comp ${_vk_shader_dir}/moe_down.comp ${_vk_shader_dir}/moe_down_grouped.comp FORBID "exp\\(|pc\\.tail_off")
# exact_exp.glsl: every local of the reduction and the series is `precise`, so no driver folds the two parts of ln2 into one f32 (that fold is 9.4 ulp on the SwiGLU sweep, the size a GB10 host's
# lavapipe showed) or reassociates the series
set(_vk_exp_local "^[ \t]*(precise )?(const )?float [a-z_0-9]+ *=")
basalt_vulkan_rule(vulkan_exact_exp_precise_test FILES ${_vk_shader_dir}/exact_exp.glsl LINE_SELECT "${_vk_exp_local}" LINE_MUST "^[ \t]*precise float")
basalt_vulkan_rule_bites(vulkan_exact_exp_precise_bite_test FILES tests/backend/vulkan_fixtures/bad_exp.glsl LINE_SELECT "${_vk_exp_local}" LINE_MUST "^[ \t]*precise float")
basalt_vulkan_rule_bites(vulkan_precise_bite_test FILES ${_vk_fixture_bad} REQUIRE "precise float")
# a global `const` of a shader is initialised by a literal or a constant constructor, never by a call of a built-in function: the
# glslang of shaderc 2023.8 and of glslang 16.0 refuse "global const initializers must be constant" for uintBitsToFloat(...) where a
# newer glslang folds it, so a host with the newer one never sees it. (A call of a built-in is a name from this list followed by "(".)
set(_vk_const_call "^const [^=]*=.*[^A-Za-z_0-9.](([a-z]*Bits[A-Za-z]*|pack[A-Za-z0-9]*|unpack[A-Za-z0-9]*|sqrt|inversesqrt|exp|exp2|log|log2|pow|sin|cos|tan|abs|sign|floor|ceil|round|fract|mod|min|max|clamp|mix|step|smoothstep|fma|ldexp|frexp|dot|cross|length)\\()")
basalt_vulkan_rule(vulkan_global_const_literal_test FILES ${_vk_shader_dir} FORBID "${_vk_const_call}")
basalt_vulkan_rule_bites(vulkan_global_const_literal_bite_test FILES tests/backend/vulkan_fixtures/bad_const.comp FORBID "${_vk_const_call}")
# the f16 rounding of a value is never written as packHalf2x16 followed by unpackHalf2x16: the Mesa 25.2 lavapipe (on a GB10 host) folds that pair to the identity and the
# value stays an unrounded f32. The shaders round with the integer form (f16_round in qsa_attend_splitk.comp), which no driver sees through.
set(_vk_f16_fold "unpackHalf2x16[ ]*\\([ ]*packHalf2x16")
basalt_vulkan_rule(vulkan_f16_round_trip_test FILES ${_vk_shader_dir} FORBID "${_vk_f16_fold}")
basalt_vulkan_rule_bites(vulkan_f16_round_trip_bite_test FILES tests/backend/vulkan_fixtures/bad_f16_round.comp FORBID "${_vk_f16_fold}")
# every shader compiles with each compiler this build has: glslc, and the glslangValidator (a strict one, and a different front end,
# finds what the one the build uses folds away); the SPIR-V of stq_prep carries 2^-100, bit for bit
find_program(BASALT_GLSLANG_VALIDATOR glslangValidator DOC "A second GLSL front end that vulkan_shader_compile_test compiles every shader with")
basalt_cpu_test(NAME vulkan_shader_compile_test
  COMMAND ${CMAKE_COMMAND} -DMANIFEST=${_vk_manifest} -DSHADERS=${_vk_dir}/shaders -DGLSLC=${BASALT_GLSLC}
          "-DGLSLANG=${BASALT_GLSLANG_VALIDATOR}" -DWORK=${CMAKE_BINARY_DIR}/vulkan_shader_compile_test
          -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/vulkan_shader_compile_test.cmake)
set_tests_properties(vulkan_shader_compile_test PROPERTIES TIMEOUT 600)
# the application and engine names of the instance are the one constant, never a literal
set(_vk_name_lines "pApplicationName|pEngineName")
basalt_vulkan_rule(vulkan_product_constant_test FILES src/backend/vulkan/vk_runtime.cpp
  LINE_SELECT "${_vk_name_lines}" LINE_MUST "kProductName")
basalt_vulkan_rule_bites(vulkan_product_constant_bite_test FILES ${_vk_fixture_names}
  LINE_SELECT "${_vk_name_lines}" LINE_MUST "kProductName")

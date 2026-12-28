// src/backend/vulkan/vk_shaders.cpp - the table of embedded shader modules.
#include "vk_shaders.hpp"
#include "vk_int_dot_config.h"   // BASALT_VK_INT_DOT_NOTE, written by cmake/vulkan_backend.cmake

#include <array>

// the SPIR-V of each run of shaders (shader_table/<run>.def is the run's lines)
#include "shader_table/scale_to_rope.spv.inc"
#include "shader_table/kv_write_to_attention.spv.inc"
#include "shader_table/matvec_q8_to_matvec_q8_dot.spv.inc"
#include "shader_table/embed_f16_to_sample.spv.inc"
#include "shader_table/moe_route_to_quantize_q8_values.spv.inc"
#include "shader_table/matvec_i8_rows_to_iq4nl_rows.spv.inc"
#include "shader_table/moe_gate_up_banked_nvfp4_to_moe_down_address_mxfp8.spv.inc"
#include "shader_table/hc_mix_to_ple_conv.spv.inc"
#include "shader_table/gdn_conv_silu_l2_to_qsa_block_topk.spv.inc"
#include "shader_table/stq_prep_to_stq_swiglu.spv.inc"
#include "shader_table/moe_gate_up_grouped_nvfp4_to_moe_down_grouped_mxfp8.spv.inc"
#include "shader_table/stq_prep_batch_to_stq_finish_batch.spv.inc"
#include "shader_table/moe_plan.spv.inc"
#include "shader_table/dyn_conv2_to_copy_rows.spv.inc"
#include "shader_table/scale_silu.spv.inc"
#include "shader_table/shared_write.spv.inc"
#include "shader_table/moe_plan_big.spv.inc"
#include "shader_table/argmax_part_to_argmax_merge.spv.inc"
#include "shader_table/moe_route_rank_to_quantize_q8_values_lanes.spv.inc"
#include "shader_table/bench_stream_read.spv.inc"
#include "shader_table/bench_gate_up_arith_to_bench_down_rows8_shuf.spv.inc"
#include "shader_table/bench_bf16_rows4_shuf_to_bench_fp8_wide.spv.inc"
#include "shader_table/bench_stq_swiglu_fold.spv.inc"
#include "shader_table/dense_tok_i8_to_dense_tok_head.spv.inc"
#include "shader_table/moe_plan_blocks.spv.inc"
#include "shader_table/ple_rows.spv.inc"
#include "shader_table/moe_experts_mma.spv.inc"
#include "shader_table/moe_experts_one.spv.inc"
#include "shader_table/dense_matrix.spv.inc"
#include "shader_table/head_i8_matrix.spv.inc"

namespace basalt::backend::vulkan_detail {

namespace {

constexpr uint32_t kWord = sizeof(uint32_t);

#define BASALT_BLOB(shader, n_bindings, push_struct_bytes, does_reduce)                                           \
    ShaderBlob { #shader, kSpv_##shader, kSpv_##shader##_words, n_bindings, push_struct_bytes, does_reduce }

// the modules, from the list in vk_shaders.def
#define BASALT_SHADER(id, shader, n_bindings, push_words, does_reduce) const ShaderBlob k##id = BASALT_BLOB(shader, n_bindings, push_words * kWord, does_reduce);
#define BASALT_SHADER_PAIR(id, shader, n_bindings, push_words, does_reduce) \
    BASALT_SHADER(id, shader, n_bindings, push_words, does_reduce)         \
    const ShaderBlob k##id##Shared = BASALT_BLOB(shader##_shared, n_bindings, push_words * kWord, does_reduce);
#define BASALT_SHADER_ALIAS(id, other)
#define BASALT_OPT_IN(id)
#if BASALT_VK_HAVE_INT_DOT_SHADER
#define BASALT_SHADER_INT_DOT(id, shader, n_bindings, push_words, does_reduce, other) BASALT_SHADER_PAIR(id, shader, n_bindings, push_words, does_reduce)
#else
#define BASALT_SHADER_INT_DOT(id, shader, n_bindings, push_words, does_reduce, other) BASALT_SHADER_ALIAS(id, other)
#endif
#include "vk_shaders.def"
#undef BASALT_SHADER
#undef BASALT_SHADER_PAIR
#undef BASALT_SHADER_ALIAS
#undef BASALT_OPT_IN
#undef BASALT_SHADER_INT_DOT

// what a shader id names: its module, and the one built without subgroup operations where it has one (reducing shaders only)
struct Entry {
    const ShaderBlob* plain = nullptr;
    const ShaderBlob* shared = nullptr;
};
using Table = std::array<Entry, (size_t) ShaderId::Count>;

constexpr Table make_table() {
    Table t;
#define BASALT_SHADER(id, shader, n_bindings, push_words, does_reduce) t[(size_t) ShaderId::id] = {&k##id};
#define BASALT_SHADER_PAIR(id, shader, n_bindings, push_words, does_reduce) t[(size_t) ShaderId::id] = {&k##id, &k##id##Shared};
#define BASALT_SHADER_ALIAS(id, other) t[(size_t) ShaderId::id] = t[(size_t) ShaderId::other];
#define BASALT_OPT_IN(id)
#if BASALT_VK_HAVE_INT_DOT_SHADER
#define BASALT_SHADER_INT_DOT(id, shader, n_bindings, push_words, does_reduce, other) BASALT_SHADER_PAIR(id, shader, n_bindings, push_words, does_reduce)
#else
#define BASALT_SHADER_INT_DOT(id, shader, n_bindings, push_words, does_reduce, other) BASALT_SHADER_ALIAS(id, other)
#endif
#include "vk_shaders.def"
#undef BASALT_SHADER
#undef BASALT_SHADER_PAIR
#undef BASALT_SHADER_ALIAS
#undef BASALT_OPT_IN
#undef BASALT_SHADER_INT_DOT
    return t;
}

// the opt-in variants: the lines of vk_shaders.def that say BASALT_OPT_IN(id)
constexpr std::array<bool, (size_t) ShaderId::Count> make_opt_in() {
    std::array<bool, (size_t) ShaderId::Count> t{};
#define BASALT_SHADER(id, ...)
#define BASALT_SHADER_PAIR(id, ...)
#define BASALT_SHADER_ALIAS(id, ...)
#define BASALT_SHADER_INT_DOT(id, ...)
#define BASALT_OPT_IN(id) t[(size_t) ShaderId::id] = true;
#include "vk_shaders.def"
#undef BASALT_SHADER
#undef BASALT_SHADER_PAIR
#undef BASALT_SHADER_ALIAS
#undef BASALT_SHADER_INT_DOT
#undef BASALT_OPT_IN
    return t;
}

constexpr bool every_id_has_a_module(const Table& t) {
    for (const Entry& e : t)
        if (e.plain == nullptr) return false;
    return true;
}

constexpr Table kTable = make_table();
// a ShaderId (vk_device.hpp) with no line in vk_shaders.def is a build error here, not a null module at the first dispatch
static_assert(every_id_has_a_module(kTable), "every ShaderId needs a line in vk_shaders.def");
constexpr auto kOptIn = make_opt_in();

}  // namespace

bool shader_opt_in(ShaderId id) { return (size_t) id < kOptIn.size() && kOptIn[(size_t) id]; }
bool VulkanDevice::opt_in_shader(ShaderId id) { return shader_opt_in(id); }

const ShaderBlob& shader_blob(ShaderId id, bool shared_only) {
    static const ShaderBlob kNone{};   // no id of this build (Count): an empty module, never a dispatch
    if ((size_t) id >= kTable.size()) return kNone;
    const Entry& e = kTable[(size_t) id];
    return shared_only && e.shared != nullptr ? *e.shared : *e.plain;
}

}  // namespace basalt::backend::vulkan_detail

namespace basalt::backend::vulkan_detail {
bool int_dot_shader_built() { return BASALT_VK_HAVE_INT_DOT_SHADER != 0; }
const char* int_dot_shader_note() { return BASALT_VK_INT_DOT_NOTE; }
}  // namespace basalt::backend::vulkan_detail

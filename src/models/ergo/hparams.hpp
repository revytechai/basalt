// src/models/ergo/hparams.hpp - Amazon Ergo pack hyperparameters (CPU-only): read and check the ergo.* keys
// tools/convert/checkpoint_ergo.py writes, and the layer, expert-blob and KV geometry derived from them.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <string>

namespace basalt::models::ergo {

inline constexpr int64_t kMxfp4Block = 32;       // values per MXFP4 block
inline constexpr int64_t kMxfp4BlockBytes = 17;  // one E8M0 scale byte and 16 bytes of E2M1 pairs
inline constexpr uint64_t kExpertAlign = 4096;   // each expert blob starts on a 4 KiB boundary (one pread each)
inline constexpr int64_t kMaxDim = int64_t(1) << 24;  // no ergo.* count or width exceeds 16M

/// The ergo.* keys the converter writes, named once and shared by the readers and their messages.
namespace keys {
inline constexpr const char* arch = "general.architecture";
inline constexpr const char* block_count = "block_count";
inline constexpr const char* embedding_length = "embedding_length";
inline constexpr const char* vocab_size = "vocab_size";
inline constexpr const char* context_length = "context_length";
inline constexpr const char* head_count = "attention.head_count";
inline constexpr const char* head_count_kv = "attention.head_count_kv";
inline constexpr const char* key_length = "attention.key_length";
inline constexpr const char* value_length = "attention.value_length";
inline constexpr const char* sliding_window = "attention.sliding_window";
inline constexpr const char* global_every_n_layers = "attention.global_every_n_layers";
inline constexpr const char* rope_dimension_count = "rope.dimension_count";
inline constexpr const char* rope_freq_base = "rope.freq_base";
inline constexpr const char* first_dense_blocks = "first_dense_blocks";
inline constexpr const char* feed_forward_length = "feed_forward_length";
inline constexpr const char* expert_count = "expert_count";
inline constexpr const char* expert_used_count = "expert_used_count";
inline constexpr const char* expert_shared_count = "expert_shared_count";
inline constexpr const char* expert_feed_forward_length = "expert_feed_forward_length";
inline constexpr const char* expert_shared_feed_forward_length = "expert_shared_feed_forward_length";
inline constexpr const char* layer_norm_rms_epsilon = "attention.layer_norm_rms_epsilon";
inline constexpr const char* expert_routed_scaling_factor = "expert_routed_scaling_factor";
}  // namespace keys

/// The full metadata name of an ergo.* key ("ergo." + key).
inline std::string ergo_key(const char* key) { return std::string("ergo.") + key; }

struct HParams {
    int64_t n_layers = 0, hidden = 0, vocab = 0, ctx = 0;
    int64_t n_heads = 0, n_kv = 0, head_dim = 0;
    int64_t window = 0, global_every = 0;        // sliding layers see the last window tokens; every Nth is global
    int64_t n_dense = 0, dense_ff = 0;           // the first n_dense layers have a plain relu² MLP of dense_ff
    int64_t n_expert = 0, top_k = 0, expert_ff = 0, shared_ff = 0;
    double eps = 0, rope_base = 0, scaling = 0;  // scaling: the routed output factor (sqrt(top_k) for Ergo)

    /// Global layers attend to every position, without RoPE; the rest use the sliding window.
    bool is_global(int64_t layer) const { return global_every > 0 && (layer + 1) % global_every == 0; }
    bool is_dense(int64_t layer) const { return layer < n_dense; }
    /// One routed expert's [up | down] MXFP4 blob, rounded up to kExpertAlign; 0 means it does not fit.
    uint64_t expert_blob_bytes() const {
        if (hidden <= 0 || expert_ff <= 0) return 0;
        uint64_t blocks = 0;
        if (__builtin_mul_overflow((uint64_t) hidden, (uint64_t) expert_ff, &blocks)) return 0;
        blocks /= (uint64_t) kMxfp4Block;
        uint64_t raw = 0;
        if (__builtin_mul_overflow(blocks, (uint64_t) kMxfp4BlockBytes, &raw)) return 0;
        if (__builtin_mul_overflow(raw, 2ull, &raw)) return 0;
        uint64_t aligned = 0;
        if (__builtin_add_overflow(raw, kExpertAlign - 1, &aligned)) return 0;
        aligned /= kExpertAlign;
        if (__builtin_mul_overflow(aligned, kExpertAlign, &aligned)) return 0;
        return aligned;
    }
    /// K and V bytes for ctx_tokens positions at bytes_per_elem; 0 means it does not fit.
    uint64_t kv_bytes(int64_t ctx_tokens, int64_t bytes_per_elem) const {
        if (n_kv <= 0 || head_dim <= 0 || bytes_per_elem <= 0) return 0;
        uint64_t per_pos = 0;
        if (__builtin_mul_overflow((uint64_t) n_kv, (uint64_t) head_dim, &per_pos)) return 0;
        if (__builtin_mul_overflow(per_pos, (uint64_t) bytes_per_elem, &per_pos)) return 0;
        if (__builtin_mul_overflow(per_pos, 2ull, &per_pos)) return 0;
        const uint64_t tokens = ctx_tokens > 0 ? (uint64_t) ctx_tokens : 0;
        const uint64_t window_u = window > 0 ? (uint64_t) window : 0;
        const uint64_t span = tokens < window_u ? tokens : window_u;
        uint64_t total = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const uint64_t positions = is_global(l) ? tokens : span;
            uint64_t add = 0;
            if (__builtin_mul_overflow(positions, per_pos, &add)) return 0;
            if (__builtin_add_overflow(total, add, &total)) return 0;
        }
        return total;
    }
};

using MetaLookup = std::function<const MetaValue*(const std::string&)>;

namespace detail {
inline bool is_int_type(MetaType t) {
    switch (t) {
    case MetaType::U8: case MetaType::I8: case MetaType::U16: case MetaType::I16:
    case MetaType::U32: case MetaType::I32: case MetaType::U64: case MetaType::I64: return true;
    default: return false;
    }
}
/// An integer key in [lo, kMaxDim]; a float, a string or anything out of range is refused, naming the key.
inline std::string read_u(const MetaLookup& get, const char* key, int64_t& out, int64_t lo = 1) {
    const MetaValue* v = get(ergo_key(key));
    if (!v) return std::string("missing ") + ergo_key(key);
    if (!is_int_type(v->type)) return ergo_key(key) + " is not an integer";
    const double n = v->num();
    if (n < (double) lo || n > (double) kMaxDim)
        return ergo_key(key) + " is out of range (at least " + std::to_string(lo) + ")";
    out = (int64_t) n;
    return {};
}
inline std::string read_f(const MetaLookup& get, const char* key, double& out) {
    const MetaValue* v = get(ergo_key(key));
    if (!v || !v->is_num()) return std::string("missing or non-positive ") + ergo_key(key);
    const double n = v->num();
    if (!std::isfinite(n) || !(n > 0)) return std::string("missing, non-positive or non-finite ") + ergo_key(key);
    out = n;
    return {};
}
/// Keys the converter writes that this engine supports only at one value.
inline std::string check_fixed(const MetaLookup& get, const HParams& h) {
    int64_t v_len = 0, rope_dim = 0, n_shared = 0;
    if (std::string e = read_u(get, keys::value_length, v_len); !e.empty()) return e;
    if (std::string e = read_u(get, keys::rope_dimension_count, rope_dim); !e.empty()) return e;
    if (std::string e = read_u(get, keys::expert_shared_count, n_shared); !e.empty()) return e;
    if (v_len != h.head_dim) return ergo_key(keys::value_length) + " must equal " + ergo_key(keys::key_length);
    if (rope_dim != h.head_dim)
        return ergo_key(keys::rope_dimension_count) + " must equal " + ergo_key(keys::key_length) + " (full RoPE)";
    if (n_shared != 1) return ergo_key(keys::expert_shared_count) + " must be 1";
    return {};
}
inline std::string check_shape(const HParams& h) {
    if (h.n_heads % h.n_kv) return ergo_key(keys::head_count_kv) + " must divide " + ergo_key(keys::head_count);
    if (h.top_k > h.n_expert) return ergo_key(keys::expert_used_count) + " exceeds " + ergo_key(keys::expert_count);
    if (h.n_dense >= h.n_layers) return ergo_key(keys::first_dense_blocks) + " leaves no MoE layer";
    const struct { const char* key; int64_t width; } widths[] = {
        {keys::embedding_length, h.hidden},
        {keys::expert_feed_forward_length, h.expert_ff},
        {keys::expert_shared_feed_forward_length, h.shared_ff},
        {keys::feed_forward_length, h.n_dense ? h.dense_ff : 0},
    };
    for (const auto& w : widths)
        if (w.width % kMxfp4Block) return ergo_key(w.key) + " is not a multiple of 32";
    if (h.expert_blob_bytes() == 0)
        return ergo_key(keys::expert_feed_forward_length) + " is too large: one expert blob does not fit";
    return {};
}
}  // namespace detail

/// Fills hp from the pack's metadata; an empty string, or what is wrong (naming the key).
inline std::string parse(const MetaLookup& get, HParams& hp) {
    const MetaValue* arch = get(keys::arch);
    if (!arch) return std::string("missing ") + keys::arch;
    if (arch->s != "ergo") return "architecture is '" + arch->s + "', this adapter requires 'ergo'";
    HParams h;
    const struct { const char* key; int64_t* out; } ints[] = {
        {keys::block_count, &h.n_layers}, {keys::embedding_length, &h.hidden}, {keys::vocab_size, &h.vocab},
        {keys::context_length, &h.ctx}, {keys::head_count, &h.n_heads}, {keys::head_count_kv, &h.n_kv},
        {keys::key_length, &h.head_dim}, {keys::sliding_window, &h.window},
        {keys::global_every_n_layers, &h.global_every}, {keys::expert_count, &h.n_expert},
        {keys::expert_used_count, &h.top_k},
        {keys::expert_feed_forward_length, &h.expert_ff},
        {keys::expert_shared_feed_forward_length, &h.shared_ff},
    };
    for (const auto& k : ints)
        if (std::string e = detail::read_u(get, k.key, *k.out); !e.empty()) return e;
    // zero dense layers is a valid pack; the dense MLP width is only needed when there is one
    if (std::string e = detail::read_u(get, keys::first_dense_blocks, h.n_dense, 0); !e.empty()) return e;
    if (h.n_dense > 0)
        if (std::string e = detail::read_u(get, keys::feed_forward_length, h.dense_ff); !e.empty()) return e;
    const struct { const char* key; double* out; } floats[] = {
        {keys::layer_norm_rms_epsilon, &h.eps}, {keys::rope_freq_base, &h.rope_base},
        {keys::expert_routed_scaling_factor, &h.scaling},
    };
    for (const auto& k : floats)
        if (std::string e = detail::read_f(get, k.key, *k.out); !e.empty()) return e;
    if (std::string e = detail::check_fixed(get, h); !e.empty()) return e;
    if (std::string e = detail::check_shape(h); !e.empty()) return e;
    hp = h;
    return {};
}

}  // namespace basalt::models::ergo

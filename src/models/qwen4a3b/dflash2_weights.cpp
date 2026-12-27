// src/models/qwen4a3b/dflash2_weights.cpp - see include/basalt/models/qwen4a3b/dflash2_weights.hpp.
#include "basalt/models/qwen4a3b/dflash2_weights.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"

#include <algorithm>
#include <climits>
#include <cmath>

namespace basalt::models::qwen4a3b {

namespace {

using core::Json;
using Kind = Dflash2Matrix::Kind;

constexpr int kQ8Block = 32, kQ8BlockBytes = 34;   // a FP16 scale, then 32 codes
constexpr int kHeadDim = 128;                      // the heads the engine's drafter runs

bool refuse(std::string& err, const std::string& why) {
    err = "dflash2: " + why;
    return false;
}

uint64_t stored_bytes(Kind kind, int64_t rows, int64_t cols) {
    const uint64_t n = (uint64_t) rows * (uint64_t) cols;
    return kind == Kind::Bf16 ? n * 2 : kind == Kind::Q8 ? n / kQ8Block * kQ8BlockBytes : kernels::nvfp4p::bytes(rows, cols);
}

bool stored_kind(const Json* t, Kind& kind) {
    const Json* type = t != nullptr ? t->get("type") : nullptr;
    const std::string s = type != nullptr && type->is_string() ? type->s : "BF16";   // a record without a type is as it came: BF16
    kind = s == "Q8_0" ? Kind::Q8 : s == "NVFP4_PLANES" ? Kind::Nvfp4 : Kind::Bf16;
    return s == "BF16" || kind != Kind::Bf16;
}

/// The value of a UE4M3 scale: bit 7 is not used, and the NaN code is 0, as every reader of the format here has it.
float block_scale(uint8_t code) {
    const int e = (code >> 3) & 15, m = code & 7;
    if ((code & 0x7F) == 0x7F) return 0.0f;
    return e == 0 ? std::ldexp((float) m, -9) : std::ldexp((float) (8 + m), e - 10);
}
float fp4_value(int code) {
    constexpr float kValues[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8) != 0 ? -kValues[code & 7] : kValues[code & 7];
}

void expand_q8(const uint8_t* src, int64_t values, uint16_t* out) {
    for (int64_t b = 0; b < values / kQ8Block; ++b, src += kQ8BlockBytes) {
        const float d = kernels::f32_from_f16((uint16_t) (src[0] | src[1] << 8));
        for (int i = 0; i < kQ8Block; ++i) *out++ = kernels::bf16_from_f32(d * (float) (int8_t) src[2 + i]);
    }
}

}  // namespace

bool Dflash2Weights::settings(const Json& d, int64_t n_layers, std::string& err) {
    const struct { const char* key; int* to; } ints[] = {{"layers", &shape.layers}, {"block", &shape.block}, {"mask_token_id", &shape.mask_id}, {"window", &shape.window}, {"heads", &shape.n_head},
                                                         {"kv_heads", &shape.n_kv}, {"head_dim", &shape.head_dim}, {"ff", &shape.ff}, {"conv_group", &shape.conv_group}, {"rank", &shape.rank},
                                                         {"top_k", &shape.top_k}};
    for (const auto& [key, to] : ints) {
        const Json* v = d.get(key);
        if (v == nullptr || v->type != Json::Type::Int || v->neg || v->u > (uint64_t) INT_MAX) return refuse(err, std::string("meta.dflash2.") + key + " is missing or no size");
        *to = (int) v->u;
    }
    const struct { const char* key; float* to; } floats[] = {{"rope_theta", &shape.theta}, {"eps", &shape.eps}};
    for (const auto& [key, to] : floats) {
        const Json* v = d.get(key);
        if (v == nullptr || !v->is_number()) return refuse(err, std::string("meta.dflash2.") + key + " is missing or no number");
        *to = (float) v->num();
    }
    const Json *causal = d.get("causal"), *targets = d.get("target_layers");
    if (causal == nullptr || causal->type != Json::Type::Bool) return refuse(err, "meta.dflash2.causal is missing or neither true nor false");
    shape.causal = causal->b;
    shape.targets.clear();
    if (targets == nullptr || !targets->is_array() || targets->count != targets->items.size()) return refuse(err, "meta.dflash2.target_layers is no list, or longer than the reader keeps");
    for (const Json& x : targets->items) {
        if (!core::dflash2_target_ok(x, n_layers)) return refuse(err, "a target layer outside the model");
        shape.targets.push_back((int) x.u);
    }
    return true;
}

bool Dflash2Weights::fits(const Dflash2Target& t, std::string& err) const {
    const bool runs = shape.block >= 2 && shape.block <= 16 && shape.layers >= 1 && shape.head_dim == kHeadDim && shape.n_kv >= 1 && shape.n_head % shape.n_kv == 0 && shape.top_k >= 1 &&
                      shape.top_k <= t.n_vocab && shape.theta > 0.0f && shape.eps >= 0.0f && !shape.targets.empty() && shape.mask_id < t.n_vocab;
    if (!runs || !core::dflash2_shapes_bounded(t.n_embd, shape.n_head, shape.n_kv, shape.head_dim, shape.ff, shape.conv_group, (int64_t) shape.targets.size(), shape.rank, shape.window))
        return refuse(err, "a drafter shape this backend does not run");
    if (!core::dflash2_shapes_fit(t.n_embd, shape.layers, shape.n_head, shape.n_kv, shape.head_dim, shape.ff, shape.conv_group, (int64_t) shape.targets.size(), section_.size()))
        return refuse(err, "the drafter's shapes do not fit its section");
    return true;
}

bool Dflash2Weights::matrix(const Json& tensors, const std::string& name, int64_t rows, int64_t cols, Dflash2Matrix& out, std::string& err) const {
    const Json* t = tensors.get(name);
    out = Dflash2Matrix{name, rows, cols, Kind::Bf16, 0, 0, 1.0f};
    if (!stored_kind(t, out.kind)) return refuse(err, "tensor " + name + " is of a type this reader does not know");
    if ((out.kind == Kind::Q8 && cols % kQ8Block != 0) || (out.kind == Kind::Nvfp4 && !kernels::nvfp4p::fits(rows, cols))) return refuse(err, "tensor " + name + " has a shape its type cannot hold");
    out.bytes = stored_bytes(out.kind, rows, cols);
    if (!core::dflash2_span(t, out.bytes, section_.size(), out.offset)) return refuse(err, "tensor " + name + " is missing, or not " + std::to_string(out.bytes) + " bytes inside its section");
    if (out.kind != Kind::Nvfp4) return true;
    const Json* scale = t->get("scale");
    if (scale == nullptr || !scale->is_number() || !std::isfinite((float) scale->num())) return refuse(err, "tensor " + name + " lacks its scale");
    out.scale = (float) scale->num();
    return true;
}

bool Dflash2Weights::vector(const Json& tensors, const std::string& name, int64_t n, std::vector<float>& out, std::string& err) const {
    Dflash2Matrix m;
    if (!matrix(tensors, name, 1, n, m, err)) return false;
    if (m.kind != Kind::Bf16) return refuse(err, "tensor " + name + " is not BF16");
    std::vector<uint16_t> raw;
    if (!rows(m, 0, 1, raw, err)) return false;
    out.resize(raw.size());
    std::transform(raw.begin(), raw.end(), out.begin(), kernels::f32_from_bf16);
    return true;
}

bool Dflash2Weights::layer(const Json& tensors, int index, int64_t N, Layer& l, std::string& err) const {
    const std::string p = "layers." + std::to_string(index) + ".";
    const int64_t heads = (int64_t) shape.n_head * shape.head_dim, kv = (int64_t) shape.n_kv * shape.head_dim, ff = shape.ff, conv = 4 * (N / shape.conv_group);
    const struct { const char* name; int64_t rows, cols; Dflash2Matrix* to; } mats[] = {
        {"self_attn.q_proj.weight", heads, N, &l.q}, {"self_attn.k_proj.weight", kv, N, &l.k}, {"self_attn.v_proj.weight", kv, N, &l.v}, {"self_attn.o_proj.weight", N, heads, &l.o},
        {"mlp.gate_proj.weight", ff, N, &l.gate}, {"mlp.up_proj.weight", ff, N, &l.up}, {"mlp.down_proj.weight", N, ff, &l.down},
        {"attention_conv.kernel_projection.weight", conv, N, &l.conv_attn}, {"mlp_conv.kernel_projection.weight", conv, N, &l.conv_mlp}};
    for (const auto& m : mats)
        if (!matrix(tensors, p + m.name, m.rows, m.cols, *m.to, err)) return false;
    const struct { const char* name; int64_t n; std::vector<float>* to; } vecs[] = {
        {"input_layernorm.weight", N, &l.attn_norm}, {"post_attention_layernorm.weight", N, &l.mlp_norm}, {"self_attn.q_norm.weight", shape.head_dim, &l.q_norm},
        {"self_attn.k_norm.weight", shape.head_dim, &l.k_norm}, {"attention_conv.base_kernel", 4 * N, &l.base_attn}, {"mlp_conv.base_kernel", 4 * N, &l.base_mlp}};
    for (const auto& v : vecs)
        if (!vector(tensors, p + v.name, v.n, *v.to, err)) return false;
    return true;
}

bool Dflash2Weights::shared(const Json& tensors, const Dflash2Target& t, std::string& err) {
    const int64_t N = t.n_embd;
    if (!matrix(tensors, "fc.weight", N, N * (int64_t) shape.targets.size(), fc, err) || !matrix(tensors, "candidate_selector.hidden_projection.weight", shape.rank, N, selector, err) ||
        !vector(tensors, "hidden_norm.weight", N, context_norm, err) || !vector(tensors, "norm.weight", N, norm, err))
        return false;
    const struct { const char* name; Dflash2Matrix* to; } books[] = {{"candidate_selector.predecessor_codebook", &predecessor}, {"candidate_selector.successor_codebook", &successor}};
    for (const auto& b : books) {
        if (!matrix(tensors, b.name, t.n_vocab, shape.rank, *b.to, err)) return false;
        if (b.to->kind != Kind::Bf16) return refuse(err, std::string("tensor ") + b.name + " is not BF16");
    }
    return true;
}

bool Dflash2Weights::open(const Json& meta, const core::FileRange& section, const core::FileRange& vocab, const Dflash2Target& t, std::string& err) {
    section_ = section;
    if (section.empty() || section.size() == 0) return refuse(err, "the pack has no dflash2 section");
    const Json* record = meta.get("dflash2");
    if (record == nullptr || !record->is_object()) return refuse(err, "the pack has no meta.dflash2");
    if (!settings(*record, t.n_layers, err) || !fits(t, err)) return false;
    const Json* tensors = record->get("tensors");
    if (tensors == nullptr || !tensors->is_object()) return refuse(err, "meta.dflash2 has no tensor table");
    bool ok = shared(*tensors, t, err);
    layers.assign((size_t) shape.layers, Layer{});
    for (int i = 0; ok && i < shape.layers; ++i) ok = layer(*tensors, i, t.n_embd, layers[(size_t) i], err);
    listed.clear();
    if (ok && !vocab.empty()) ok = core::dflash2_read_list(vocab, t.n_vocab, shape.top_k, listed, err);
    return ok;
}

bool Dflash2Weights::rows(const Dflash2Matrix& m, int64_t first, int64_t n, std::vector<uint16_t>& out, std::string& err) const {
    if (first < 0 || n < 0 || first > m.rows - n) return refuse(err, "rows " + std::to_string(first) + " to " + std::to_string(first + n) + " of " + m.name + ", which has " + std::to_string(m.rows));
    const size_t values = (size_t) (n * m.cols);
    out.resize(values);
    if (m.kind == Kind::Bf16) return core::read_range_at(section_, m.offset + (uint64_t) (first * m.cols) * 2, out.data(), values * 2, err);
    std::vector<uint8_t> raw;
    if (m.kind == Kind::Q8) {
        const uint64_t row = stored_bytes(Kind::Q8, 1, m.cols);
        raw.resize((size_t) (row * (uint64_t) n));
        if (!core::read_range_at(section_, m.offset + row * (uint64_t) first, raw.data(), raw.size(), err)) return false;
        expand_q8(raw.data(), (int64_t) values, out.data());
        return true;
    }
    // the codes are rows; the scales are tiles of 128 rows, so those of every tile the rows touch are read
    const int64_t tile0 = first / 128, tiles = n == 0 ? 0 : (first + n - 1) / 128 - tile0 + 1;
    const uint64_t half = (uint64_t) m.cols / 2, tile_bytes = (uint64_t) m.cols / 16 * 128;
    std::vector<uint8_t> scales((size_t) ((uint64_t) tiles * tile_bytes));
    raw.resize((size_t) (half * (uint64_t) n));
    if (!core::read_range_at(section_, m.offset + half * (uint64_t) first, raw.data(), raw.size(), err) ||
        !core::read_range_at(section_, m.offset + kernels::nvfp4p::scale_offset(m.rows, m.cols) + tile_bytes * (uint64_t) tile0, scales.data(), scales.size(), err))
        return false;
    for (int64_t r = 0; r < n; ++r)
        for (int64_t c = 0; c < m.cols; ++c) {
            const uint8_t two = raw[(size_t) (r * (int64_t) half + c / 2)];
            const float s = block_scale(scales[(size_t) kernels::nvfp4p::scale_index(first + r - tile0 * 128, c / 16, m.cols)]);
            out[(size_t) (r * m.cols + c)] = kernels::bf16_from_f32(fp4_value(c % 2 == 0 ? two & 15 : two >> 4) * s);
        }
    return true;
}

std::vector<const Dflash2Matrix*> Dflash2Weights::matrices() const {
    std::vector<const Dflash2Matrix*> all{&fc, &selector};
    for (const Layer& l : layers) all.insert(all.end(), {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down, &l.conv_attn, &l.conv_mlp});
    return all;
}

uint64_t Dflash2Weights::bf16_bytes() const {
    uint64_t n = 0;
    for (const Dflash2Matrix* m : matrices()) n += stored_bytes(Kind::Bf16, m->rows, m->cols);
    return n;
}

}  // namespace basalt::models::qwen4a3b

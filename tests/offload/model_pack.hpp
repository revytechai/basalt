// tests/offload/model_pack.hpp - writes a whole model pack to disk from tiny::Weights, in the forms of the real pack: the metadata (the geometry keys, the n-gram hash,
// the records of the int8, FP8 and head sections), `dense_i8` (int8 codes then f32 row scales), `hc_fp8` (E4M3 codes and BF16 row scales), `head_i8`, the `dense` pool and
// its `dense.index` (BF16 promoted to f32, f32, f16 promoted to f32, raw BF16 halves), `gguf` (the Q8_0 embedding and the IQ4_NL n-gram table), `experts` (NVFP4 blobs)
// and `experts.layout` (v8). A fault knob breaks one thing at a time for the refusal tests.
#pragma once

#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include "nvfp4_blobs.hpp"
#include "stq_blobs.hpp"
#include "synthetic_pack.hpp"
#include "tiny_model.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace modelpack {

using namespace tiny;

inline constexpr basalt::offload::PackProfile kProfile = {"Tiny-A3B", "qwen4exp", LAYERS, 4, E, TOP, N, NH, HD, NKV, HV, HK, S, IDX, INH, ITOPK, IBLK, FF, HC, LR, NROT, VOCAB,
                                                          PLE_LAYER, 32, 16, synth::kPleEos, "tiny.prof"};

struct Faults {
    int stq_layer = -1, stq_expert = 0;     // a trellis expert (type 164) in that layer
    std::string drop_dense;                 // a tensor of the dense pool left out
    std::string wrong_shape_i8;             // a dense_i8 tensor whose record names half its rows
    std::string f32_dense;                  // a dense tensor held as f32 where the op reads BF16
    bool no_dense_i8 = false;
    bool swap_shexp = false;
    std::string rope_scaling_type;          // the model file's rope.scaling.type ("yarn", "linear"), with the next two: what the engine resolves its rotation from
    double rope_factor = 0, rope_orig_ctx = 0;                // the shared expert's gate and up tensors under each other's names
    int swap_types_layer = -1;              // STQ packs: in that layer the layout lines of experts 0 and 1 swap their types, the blobs staying (each blob a rate the line does not name)
};

inline std::string align_to(std::string s, size_t a) {
    s.resize((s.size() + a - 1) / a * a, '\0');
    return s;
}
inline void put(std::string& out, const void* p, size_t n) { out.append((const char*) p, n); }
inline std::string num(uint64_t v) { return std::to_string(v); }

struct DenseWriter {
    std::string pool, index;
    void add(const std::string& name, int kind, int64_t ne0, int64_t ne1, const std::string& bytes) {
        pool = align_to(pool, 256);
        const uint64_t at = pool.size();
        pool += bytes;
        index += name + " 0 " + std::to_string(kind) + " " + num(at) + " " + num(bytes.size()) + " 0 " + num(bytes.size()) + " " + std::to_string(ne0) + " " + std::to_string(ne1) +
                 " 0 0 1 0 0 0 0 0 0 0\n";
    }
    void bf16_promoted(const std::string& name, const std::vector<uint16_t>& v, int64_t ne0, int64_t ne1) {   // kind 1: the bf16 value as an f32
        std::string b;
        for (uint16_t h : v) { const uint32_t u = (uint32_t) h << 16; put(b, &u, 4); }
        add(name, 1, ne0, ne1, b);
    }
    void bf16_raw(const std::string& name, const std::vector<uint16_t>& v, int64_t ne0, int64_t ne1) {   // kind 4: raw halves
        std::string b;
        put(b, v.data(), v.size() * 2);
        add(name, 4, ne0, ne1, b);
    }
    void f32(const std::string& name, const std::vector<float>& v, int64_t ne0, int64_t ne1) {   // kind 2
        std::string b;
        put(b, v.data(), v.size() * 4);
        add(name, 2, ne0, ne1, b);
    }
    void f16_promoted(const std::string& name, const std::vector<uint16_t>& halves, int64_t ne0, int64_t ne1) {   // kind 3: the f16 value as an f32
        std::string b;
        for (uint16_t h : halves) { const float f = vkt::from_half(h); put(b, &f, 4); }
        add(name, 3, ne0, ne1, b);
    }
};

// Q8_0 rows of the f16-valued embedding; the decoded values go to w.embed_f32 (what a read of the pack gives)
inline std::string q8_rows(Weights& w) {
    std::string out;
    w.embed_f32.assign((size_t) VOCAB * N, 0.0f);
    for (int r = 0; r < VOCAB; ++r)
        for (int b = 0; b < N / 32; ++b) {
            float x[32], amax = 0;
            for (int i = 0; i < 32; ++i) { x[i] = vkt::from_half(w.embed[(size_t) r * N + b * 32 + i]); amax = std::max(amax, std::fabs(x[i])); }
            const uint16_t dh = vkt::to_half(amax / 127.0f);
            const float d = vkt::from_half(dh), id = d != 0.0f ? 1.0f / d : 0.0f;
            put(out, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t q = (int8_t) std::nearbyint(x[i] * id);
                put(out, &q, 1);
                w.embed_f32[(size_t) r * N + b * 32 + i] = d * (float) q;
            }
        }
    return out;
}

// the hyper-connection matrices (FP8): the section's bytes, the json of its tensors, its size
struct HcSection {
    std::string data, json;
    uint64_t total = 0;
};

inline HcSection hc_section(const Weights& w) {
    using namespace synth;
    Spec hcspec;
    hcspec.hc.clear();
    std::vector<const HcSet*> sets;
    tiny::hc_matrix_list(w, "output_hc_down.weight", "output_hc_up.weight", hcspec.hc, sets);
    uint64_t hc_total = 0;
    const std::vector<HcPlace> at = hc_layout(hcspec.hc, hc_total);
    std::string hc_data(hc_total, '\0');
    std::string hc_json;
    tiny::place_hc_sets(hc_data, at, sets);
    for (size_t i = 0; i < sets.size(); ++i) {
        for (size_t k = 0; k < 2; ++k) {
            const auto& m = hcspec.hc[2 * i + k];
            hc_json += std::string(hc_json.empty() ? "" : ",") + "\"" + m.name + "\":{\"rows\":" + num(m.rows) + ",\"cols\":" + num(m.cols) + ",\"codes\":" + num(at[2 * i + k].codes) +
                       ",\"scales\":" + num(at[2 * i + k].scales) + "}";
        }
    }
    return {hc_data, hc_json, hc_total};
}

// the dense tensors of layer l, in the order the reader looks them up
inline void dense_layer(DenseWriter& dw, const Weights& w, int l, const Faults& fx) {
        const LayerW& x = w.layer[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto drop = [&](const std::string& n) { return fx.drop_dense == p + n; };
        for (int half = 0; half < 2; ++half) {
            const std::string pre = half ? "hc_ffn_" : "hc_attn_";
            if (!drop(pre + "norm.weight")) dw.f32(p + pre + "norm.weight", x.hc[half].w_norm, D, 0);
            dw.bf16_promoted(p + pre + "inject.weight", x.hc[half].w_inject, D, HC);
        }
        if (fx.f32_dense == p + "ffn_gate_inp.weight") {
            std::vector<float> f;
            for (uint16_t h : x.wr) f.push_back(bf16_value(h));
            dw.f32(p + "ffn_gate_inp.weight", f, N, E);
        } else {
            dw.bf16_promoted(p + "ffn_gate_inp.weight", x.wr, N, E);
        }
        dw.bf16_promoted(p + "ffn_gate_inp_shexp.weight", x.wsgate, N, 0);
        if (!x.gamma.empty()) {
            dw.bf16_promoted(p + "ssm_alpha.weight", x.wa, N, HV);
            dw.bf16_promoted(p + "ssm_beta.weight", x.wb, N, HV);
            dw.f32(p + "ssm_conv1d.weight", x.conv_w, 4, C);
            if (!drop("ssm_a")) dw.f32(p + "ssm_a", x.ssm_a, HV, 0);
            dw.f32(p + "ssm_dt.bias", x.dt, HV, 0);
            dw.f32(p + "ssm_norm.weight", x.gamma, S, 0);
        } else {
            dw.f32(p + "attn_q_norm.weight", x.q_norm, HD, 0);
            dw.f32(p + "attn_k_norm.weight", x.k_norm, HD, 0);
            dw.f32(p + "indexer.q_norm.weight", x.iq_norm, IDX, 0);
            dw.f32(p + "indexer.k_norm.weight", x.ik_norm, IDX, 0);
        }
        if (l == PLE_LAYER) {
            dw.bf16_raw(p + "ple_key.weight", w.ple_key, N, D);
            dw.bf16_promoted(p + "ple_value.weight", w.ple_value, N, N);
            dw.f16_promoted(p + "ple_conv1d.weight", w.ple_conv_h, 4, D);
            dw.f32(p + "ple_norm_key.weight", w.ple_gk, D, 0);
            dw.f32(p + "ple_norm_query.weight", w.ple_gq, D, 0);
            dw.f32(p + "ple_norm_conv.weight", w.ple_gc, D, 0);
        }
}

// the dense pool and its index
inline void dense_sections(const Weights& w, const Faults& fx, std::vector<synth::Sec>& secs) {
    DenseWriter dw;
    for (int l = 0; l < LAYERS; ++l) dense_layer(dw, w, l, fx);
    dw.f32("output_hc_norm.weight", w.final_hc.w_norm, D, 0);
    secs.push_back({"dense", dw.pool});
    secs.push_back({"dense.index", "# dense index v3\n# align 256 pool " + num(dw.pool.size()) + " tensors 0\n" + dw.index});
}

// the int8 projections: the section's bytes and the json of its tensors
struct I8Section {
    std::string sec, json;
};

inline I8Section i8_section(const Weights& w, const Faults& fx) {
    using namespace synth;
    std::string i8sec, i8json;
    const auto add_i8 = [&](const std::string& n, const Proj& pr, int rows, int in) {
        i8sec = align_to(i8sec, 256);
        const uint64_t off = i8sec.size();
        put(i8sec, pr.codes.data(), pr.codes.size());
        put(i8sec, pr.scales.data(), pr.scales.size() * 4);
        const int rec_rows = fx.wrong_shape_i8 == n ? rows / 2 : rows;
        i8json += std::string(i8json.empty() ? "" : ",") + "\"" + n + "\":{\"offset\":" + num(off) + ",\"in\":" + std::to_string(in) + ",\"out\":" + std::to_string(rec_rows) +
                  ",\"scales_offset\":" + num(off + (uint64_t) rec_rows * in) + "}";
    };
    for (int l = 0; l < LAYERS; ++l) {
        const LayerW& x = w.layer[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        if (x.gamma.empty()) {
            add_i8(p + "attn_q.weight", x.wq, 2 * NH * HD, N);
            add_i8(p + "attn_k.weight", x.wk, NKV * HD, N);
            add_i8(p + "attn_v.weight", x.wv, NKV * HD, N);
            add_i8(p + "attn_output.weight", x.wo, N, NH * HD);
            add_i8(p + "indexer.q_proj.weight", x.wiq, INH * IDX, N);
            add_i8(p + "indexer.k_proj.weight", x.wik, IDX, N);
        } else {
            add_i8(p + "attn_qkv.weight", x.wqkv, C, N);
            add_i8(p + "attn_gate.weight", x.wz, VD, N);
            add_i8(p + "ssm_out.weight", x.wout, N, VD);
        }
        add_i8(p + "ffn_gate_shexp.weight", fx.swap_shexp ? x.wsu : x.wsg, FF, N);
        add_i8(p + "ffn_up_shexp.weight", fx.swap_shexp ? x.wsg : x.wsu, FF, N);
        add_i8(p + "ffn_down_shexp.weight", x.wsd, N, FF);
    }
    return {i8sec, i8json};
}

// the int8 head: codes, then scales
inline std::string head_section(const Weights& w) {
    std::string head;
    put(head, w.head_codes.data(), w.head_codes.size());
    put(head, w.head_scales.data(), w.head_scales.size() * 4);
    return head;
}

// the gguf section: the Q8_0 embedding and the n-gram table
struct GgufSection {
    std::string bytes;
    uint64_t embed_bytes = 0, ple_at = 0;
};

inline GgufSection gguf_section(Weights& w) {
    std::string gg = q8_rows(w);
    const uint64_t embed_bytes = gg.size();
    gg = align_to(gg, 4096);
    const uint64_t ple_at = gg.size();
    for (int r = 0; r < synth::kPleRows; ++r) {
        uint8_t row[synth::kPleRowBytes];
        synth::ple_row_bytes(r, row);
        put(gg, row, sizeof row);
    }
    return {align_to(gg, 4096), embed_bytes, ple_at};
}

// the experts' blobs and their layout text
struct ExpertsSection {
    std::string experts, layout;
};

inline ExpertsSection experts_section(const Weights& w, const Faults& fx) {
    std::string experts, layout;
    uint64_t total = 0;
    std::vector<std::string> layer_lines;
    for (int l = 0; l < LAYERS; ++l) {
        const uint64_t layer_off = experts.size();
        const bool stq = l == fx.stq_layer;
        std::string lines;
        uint64_t max_blob = 0;
        for (int e = 0; e < E; ++e) {
            std::string blob((const char*) w.layer[(size_t) l].blobs[(size_t) e].data(), w.layer[(size_t) l].blobs[(size_t) e].size());
            const bool odd = stq && e == fx.stq_expert;
            if (odd) blob.resize(blob.size() / 2);
            max_blob = std::max<uint64_t>(max_blob, blob.size());
            std::string ty = odd ? "164" : "40";
            if (!w.expert_types.empty() && !odd) {
                int t = w.expert_types[(size_t) l * E + (size_t) e];
                if (l == fx.swap_types_layer && e < 2) t = w.expert_types[(size_t) l * E + (size_t) (1 - e)];
                ty = std::to_string(t);
            }
            lines += "e " + std::to_string(l) + " " + std::to_string(e) + " " + ty + " " + ty + " " + ty + " " + num(blob.size()) + "\n";
            experts += blob;
        }
        const std::string layer_ty = w.expert_types.empty() ? "40" : std::to_string(w.expert_types[(size_t) l * E]);
        layer_lines.push_back(std::to_string(l) + " " + layer_ty + " " + layer_ty + " " + num(layer_off) + " " + num(max_blob) + " " + layer_ty + "\n" + (stq || !w.expert_types.empty() ? lines : ""));
        total = experts.size();
    }
    layout = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " + std::to_string(E) + ", total " + num(total) + ")\n";
    for (const std::string& l : layer_lines) layout += l;
    return {experts, layout};
}

// the metadata section: the gguf keys and the tensor table of the other sections
inline std::string meta_json(const Faults& fx, const GgufSection& gg, const I8Section& i8, const HcSection& hc, const std::string& head) {
    using namespace synth;
    const uint64_t embed_bytes = gg.embed_bytes, ple_at = gg.ple_at;
    std::string j = "{\"format\":\"basalt\",\"gguf_kv\":{\"general.architecture\":\"qwen4exp\",";
    const auto kv = [&](const char* k, int64_t v) { j += std::string("\"qwen4exp.") + k + "\":" + std::to_string(v) + ","; };
    kv("block_count", LAYERS); kv("expert_count", E); kv("expert_used_count", TOP); kv("embedding_length", N); kv("expert_feed_forward_length", FF);
    kv("attention.head_count", NH); kv("attention.head_count_kv", NKV); kv("attention.key_length", HD); kv("full_attention_interval", 4); kv("ssm.time_step_rank", HV);
    kv("ssm.group_count", HK); kv("attention.indexer.key_length", IDX); kv("attention.indexer.top_k", ITOPK); kv("rope.dimension_count", NROT); kv("hyper_connection.count", HC);
    kv("hyper_connection.low_rank", LR); kv("embedding_length_per_layer_input", 32);
    j += "\"qwen4exp.ple.layer_multipliers\":[" + num(synth::kPleMult[0]) + "," + num(synth::kPleMult[1]) + "," + num(synth::kPleMult[2]) + "],";
    std::string vs, os;
    for (int h = 0; h < 16; ++h) { vs += (h ? "," : "") + num(synth::ple_vocab_of(h)); os += (h ? "," : "") + num(synth::ple_offset_of(h)); }
    j += "\"qwen4exp.ple.head_vocab_sizes\":[" + vs + "],\"qwen4exp.ple.head_offsets\":[" + os + "],\"qwen4exp.ple.eos_token_id\":" + std::to_string(synth::kPleEos) + ",";
    j += "\"qwen4exp.rope.freq_base\":10000000.0";
    if (!fx.rope_scaling_type.empty())
        j += ",\"qwen4exp.rope.scaling.type\":\"" + fx.rope_scaling_type + "\",\"qwen4exp.rope.scaling.factor\":" + std::to_string(fx.rope_factor) + ",\"qwen4exp.rope.scaling.original_context_length\":" +
             std::to_string(fx.rope_orig_ctx);
    j += "},\"tensors\":{";
    j += "\"token_embd.weight\":{\"type\":\"Q8_0\",\"type_id\":8,\"shape\":[" + std::to_string(N) + "," + std::to_string(VOCAB) + "],\"bytes\":" + num(embed_bytes) + ",\"offset\":0},";
    j += "\"per_layer_token_embd.weight\":{\"type\":\"IQ4_NL\",\"type_id\":20,\"shape\":[32," + std::to_string(synth::kPleRows) + "],\"bytes\":" + num((uint64_t) synth::kPleRows * synth::kPleRowBytes) +
         ",\"offset\":" + num(ple_at) + "}},";
    if (!fx.no_dense_i8) j += "\"dense_i8\":{\"section\":\"dense_i8\",\"bytes\":" + num(align_to(i8.sec, 256).size()) + ",\"align\":256,\"scale\":\"fp32\",\"tensors\":{" + i8.json + "}},";
    j += "\"hc_fp8\":{\"section\":\"hc_fp8\",\"bytes\":" + num(hc.total) + ",\"align\":256,\"scale\":\"bf16\",\"tensors\":{" + hc.json + "}},";
    j += "\"head_i8\":{\"section\":\"head_i8\",\"bytes\":" + num(align_to(head, 256).size()) + ",\"in\":" + std::to_string(N) + ",\"out\":" + std::to_string(VOCAB) +
         ",\"align\":256,\"scales_offset\":" + num((uint64_t) VOCAB * N) + ",\"scale\":\"fp32\"}}";
    return j;
}

// the model's weights with NVFP4 experts, or with STQ-Trellis experts, a rate each (layout v8 per-expert types)
// the blob seeds are 8 * (1000 + 100 layer) + expert (make_weights), so the layer and the expert come back out of the seed
inline Weights weights_for(const basalt::kernels::cpu::NativeFmt& f, bool stq) {
    Weights w = make_weights(
        [&](uint32_t seed) {
            if (!stq) return nvfp4::make_blob(f, seed);
            const int e = (int) (seed % 8), l = (int) ((seed / 8 - 1000) / 100);
            return stqblob::make_blob(stqblob::type_at(l, e), N, FF, seed);
        },
        true);
    if (stq)
        for (int l = 0; l < LAYERS; ++l)
            for (int e = 0; e < E; ++e) w.expert_types.push_back(stqblob::type_at(l, e));
    return w;
}

/// Every kernel option model_run has but the dense tokens, which a drafter excludes, and fusion.
inline void every_option(basalt::models::qwen4a3b::VulkanOptions& o) {
    o.expert_rows = 8, o.shuffle_tree = o.dense_rows = o.attend_lanes = o.hazard_barriers = o.ple_late = o.argmax_split = o.route_rank = o.act_lanes = true;
    o.flush_layers = 2;
}

/// What a pack holds beside the model, a drafter for one: its records of the metadata (`"key": {...}, ` each) and its sections.
struct Beside { std::string records; std::vector<synth::Sec> sections; };

inline std::string write_model(const fs::path& dir, Weights& w, const basalt::kernels::cpu::NativeFmt&, const Faults& fx, const char* name, const Beside& beside = {}) {
    std::vector<synth::Sec> secs = beside.sections;
    const HcSection hc = hc_section(w);
    dense_sections(w, fx, secs);
    const I8Section i8 = i8_section(w, fx);
    if (!fx.no_dense_i8) secs.push_back({"dense_i8", align_to(i8.sec, 256)});
    const std::string head = head_section(w);
    secs.push_back({"head_i8", align_to(head, 256)});
    secs.push_back({"hc_fp8", hc.data});
    const GgufSection gg = gguf_section(w);
    secs.push_back({"gguf", gg.bytes});
    const ExpertsSection ex = experts_section(w, fx);
    secs.push_back({"experts.layout", ex.layout});
    secs.push_back({"experts", ex.experts});
    secs.insert(secs.begin(), {"meta", "{" + beside.records + meta_json(fx, gg, i8, hc, head).substr(1)});
    return write_pack(dir / name, secs);
}

}  // namespace modelpack

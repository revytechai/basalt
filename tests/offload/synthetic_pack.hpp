// tests/offload/synthetic_pack.hpp - the synthetic pack the offload tests write: every section a small model of the first model's kind
// has (experts and their layout, the int8 and FP8 sections, the head, the source tensors and the n-gram table), with a knob for each
// thing a refusal test turns. Shared by pack_reader_test, ple_rows_test and the device tests of the hyper-connection and PLE ops.
#pragma once

#include "basalt/core/model_format.hpp"
#include "basalt/offload/pack_profile.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/offload/pack_reader.hpp"

#include "temp_dir.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace synth {
using basalt::offload::Pack;
using basalt::offload::PackProfile;

// a small model of the same kind: the widths the formats need (NVFP4 rows of 64, MXFP8 rows of 128) and nothing larger
constexpr PackProfile kTiny = {"Tiny", "qwen4exp", 2, 2, 8, 2, 512, 4, 256, 2, 8, 4, 128, 128, 4, 2048, 4,
                               128, 4, 64, 64, 256, 1, 32, 16, 1, "tiny.prof"};

struct Sec { std::string name; std::string data; };

inline std::string write_pack(const fs::path& path, const std::vector<Sec>& secs, size_t cut = 0) {
    using namespace basalt::core;
    std::vector<char> file((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, 8);
    h.version = kModelVersion;
    h.n_sections = (uint32_t) secs.size();
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        SectionEntry e{};
        std::memcpy(e.name, secs[i].name.data(), secs[i].name.size());
        e.offset = off;
        e.bytes = secs[i].data.size();
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    if (cut) file.resize(file.size() - cut);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

// the sizes of the two expert formats at the tiny widths (NVFP4 3 matrices at 36 B per 64 values plus 16 B of scales; MXFP8 33 B per 32)
constexpr uint64_t kNv = 3ull * 512 * 128 / 64 * 36 + 16, kMx = 3ull * 512 * 128 / 32 * 33;

// every knob a refusal test turns
// round-to-nearest-even f32 -> f16 bits for the values the tests use (normal range)
inline uint16_t to_half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t h = ((uint32_t) exp << 10) | ((x & 0x7fffffu) >> 13);
    const uint32_t rest = x & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}

struct Spec {
    int block_count = 2, embd = 512, ple_dim = 32, vocab = 256;
    std::string arch = "qwen4exp";
    std::string layout_header = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 8, total ";
    bool mixed_layer0 = true;
    uint64_t experts_cut = 0;           // bytes the experts section is short of the layout
    uint64_t dense_scales_at = 8192;    // tensor 0's scales_offset
    uint64_t dense_tensor1_at = 8448;   // tensor 1's codes offset (inside tensor 0's codes when it lies over it)
    uint64_t dense_section_cut = 0;
    uint64_t tensor_offset = 4096;      // the F32 tensor's offset in the gguf section
    std::string tensor_shape = R"([512],"bytes":2048)";   // its shape, and what the record says of its bytes
    uint64_t head_section_cut = 0;
    uint64_t hc_codes_past = 0;         // added to the second hc matrix's codes offset
    bool dense_pool = false;            // the dense pool and its index (the bundle's source)
    std::string dense_data;             // the pool's bytes
    std::string dense_index;            // the index's text
    struct HcMatrix { std::string name; uint64_t rows, cols; };
    // the FP8 section's matrices, laid end to end as the converter does (codes, then BF16 row scales, each start a multiple of 256)
    std::vector<HcMatrix> hc = {{"blk.0.hc_attn_down.weight", 16, 512}, {"blk.1.hc_attn_down.weight", 16, 512}};
    std::string hc_data;                // the section's bytes, when a test wants its own (hc_layout says where each part goes)
    bool ple_consts = true;             // the hash constants in the metadata (ple_test_consts)
    int ple_consts_heads = 16;          // the length of qwen4exp.ple.head_vocab_sizes
};

// the n-gram table of the tiny pack: 1000 IQ4_NL rows of 32 values, row r a function of r (ple_row_bytes), at offset 16384 of gguf
inline constexpr int kPleRows = 1000, kPleRowBytes = 18, kPleTableAt = 16384;
// the hash constants of the tiny pack: the published multipliers, a small vocabulary a head (53 + head) laid end to end, an end id of 255
inline constexpr uint64_t kPleMult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
inline uint64_t ple_vocab_of(int h) { return 53 + (uint64_t) h; }
inline uint64_t ple_offset_of(int h) { uint64_t o = 0; for (int i = 0; i < h; ++i) o += ple_vocab_of(i); return o; }
inline constexpr int kPleEos = 255;
inline uint16_t ple_scale_bits(int r) { return to_half_bits(0.5f + (float) (r % 7) * 0.25f); }
inline void ple_row_bytes(int r, uint8_t* out) {
    const uint16_t d = ple_scale_bits(r);
    out[0] = (uint8_t) d;
    out[1] = (uint8_t) (d >> 8);
    for (int j = 0; j < 16; ++j) out[2 + j] = (uint8_t) (r * 13 + j * 7);
}

struct HcPlace { uint64_t codes, scales; };
inline uint64_t align256(uint64_t v) { return (v + 255) / 256 * 256; }
/// Where each matrix of `list` lies in the FP8 section, and the section's size.
inline std::vector<HcPlace> hc_layout(const std::vector<Spec::HcMatrix>& list, uint64_t& total) {
    std::vector<HcPlace> out;
    uint64_t off = 0;
    for (const Spec::HcMatrix& m : list) {
        const uint64_t scales = off + align256(m.rows * m.cols);
        out.push_back({off, scales});
        off = align256(scales + 2 * m.rows);
    }
    total = off;
    return out;
}

inline std::string layout_text(const Spec& s, uint64_t& total) {
    // layer 0: eight experts, the odd ones MXFP8 and the even ones NVFP4 (per-expert lines); layer 1: eight NVFP4, uniform
    std::string out;
    uint64_t l0 = 0;
    std::string elines;
    if (s.mixed_layer0)
        for (int e = 0; e < 8; ++e) {
            const bool mx = e % 2 == 1;
            const int t = mx ? 46 : 40;
            elines += "e 0 " + std::to_string(e) + " " + std::to_string(t) + " " + std::to_string(t) + " " + std::to_string(t) + " " +
                      std::to_string(mx ? kMx : kNv) + "\n";
            l0 += mx ? kMx : kNv;
        }
    else
        l0 = 8 * kNv;
    total = l0 + 8 * kNv;
    out = s.layout_header + std::to_string(total) + ")\n";
    if (s.mixed_layer0) out += "0 46 46 0 " + std::to_string(kMx) + " 46\n" + elines;
    else out += "0 40 40 0 " + std::to_string(kNv) + " 40\n";
    out += "1 40 40 " + std::to_string(l0) + " " + std::to_string(kNv) + " 40\n";
    return out;
}

inline std::string meta_json(const Spec& s, uint64_t gguf_bytes) {
    std::string j = R"({"format":"basalt","gguf_kv":{"general.architecture":")" + s.arch + R"(",)";
    const auto kv = [&](const char* k, int64_t v) { j += std::string("\"qwen4exp.") + k + "\":" + std::to_string(v) + ","; };
    kv("block_count", s.block_count);
    kv("expert_count", 8);
    kv("expert_used_count", 2);
    kv("embedding_length", s.embd);
    kv("expert_feed_forward_length", 128);
    kv("attention.head_count", 4);
    kv("hyper_connection.low_rank", 64);
    kv("embedding_length_per_layer_input", s.ple_dim);
    if (s.ple_consts) {
        j += R"("qwen4exp.ple.layer_multipliers":[)" + std::to_string(kPleMult[0]) + "," + std::to_string(kPleMult[1]) + "," + std::to_string(kPleMult[2]) + "],";
        std::string vs, os;
        for (int h = 0; h < s.ple_consts_heads; ++h) {
            vs += (h ? "," : "") + std::to_string(ple_vocab_of(h));
            os += (h ? "," : "") + std::to_string(ple_offset_of(h));
        }
        j += R"("qwen4exp.ple.head_vocab_sizes":[)" + vs + R"(],"qwen4exp.ple.head_offsets":[)" + os + "],";
        j += R"("qwen4exp.ple.eos_token_id":)" + std::to_string(kPleEos) + ",";
    }
    j += R"("qwen4exp.rope.freq_base":10000000.0},"tensors":{)";
    j += R"("blk.0.ffn_gate_inp.weight":{"type":"BF16","type_id":30,"shape":[512,8],"bytes":8192,"offset":0},)";
    j += R"("blk.0.attn_norm.weight":{"type":"F32","type_id":0,"shape":)" + s.tensor_shape + R"(,"offset":)" + std::to_string(s.tensor_offset) + "},";
    j += R"("blk.0.ssm_a":{"type":"F16","type_id":1,"shape":[32],"bytes":64,"offset":12288},)";
    j += R"("per_layer_token_embd.weight":{"type":"IQ4_NL","type_id":20,"shape":[)" + std::to_string(s.ple_dim) +
         R"(,1000],"bytes":18000,"offset":16384}},)";
    j += R"("dense_i8":{"section":"dense_i8","bytes":10752,"align":256,"scale":"fp32","tensors":{)"
         R"("blk.0.attn_q.weight":{"offset":0,"in":128,"out":64,"scales_offset":)" + std::to_string(s.dense_scales_at) + "},"
         R"("blk.1.ssm_out.weight":{"offset":)" + std::to_string(s.dense_tensor1_at) + R"(,"in":64,"out":32,"scales_offset":10496}}},)";
    uint64_t hc_total = 0;
    const std::vector<HcPlace> place = hc_layout(s.hc, hc_total);
    j += R"("hc_fp8":{"section":"hc_fp8","bytes":)" + std::to_string(hc_total) + R"(,"align":256,"scale":"bf16","tensors":{)";
    for (size_t i = 0; i < s.hc.size(); ++i)
        j += std::string(i ? "," : "") + "\"" + s.hc[i].name + R"(":{"rows":)" + std::to_string(s.hc[i].rows) + R"(,"cols":)" + std::to_string(s.hc[i].cols) +
             R"(,"codes":)" + std::to_string(place[i].codes + (i == 1 ? s.hc_codes_past : 0)) + R"(,"scales":)" + std::to_string(place[i].scales) + "}";
    j += "}},";
    j += R"("head_i8":{"section":"head_i8","bytes":132096,"in":512,"out":)" + std::to_string(s.vocab) + R"(,"align":256,"scales_offset":131072,"scale":"fp32"}})";
    (void) gguf_bytes;
    return j;
}

inline std::string hc_section(const Spec& s) {
    uint64_t total = 0;
    hc_layout(s.hc, total);
    return s.hc_data.empty() ? std::string((size_t) total, '\x33') : s.hc_data;
}

inline std::string gguf_bytes(const Spec&) {
    std::string g(36864, '\x55');
    for (int r = 0; r < kPleRows; ++r) ple_row_bytes(r, (uint8_t*) &g[(size_t) kPleTableAt + (size_t) r * kPleRowBytes]);
    return g;
}

inline std::vector<Sec> sections(const Spec& s) {
    uint64_t total = 0;
    const std::string layout = layout_text(s, total);
    std::vector<Sec> out{{"meta", meta_json(s, 36864)},
                          {"experts.layout", layout},
                          {"experts", std::string((size_t) (total - s.experts_cut), '\x11')},
                          {"dense_i8", std::string((size_t) (10752 - s.dense_section_cut), '\x22')},
                          {"hc_fp8", hc_section(s)},
                          {"head_i8", std::string((size_t) (132096 - s.head_section_cut), '\x44')},
                          {"gguf", gguf_bytes(s)}};
    if (s.dense_pool) {   // the dense pool and its index: the bundle's source (a promoted f16 tensor)
        out.push_back({"dense", s.dense_data});
        out.push_back({"dense.index", s.dense_index});
    }
    return out;
}

inline bool open_spec(const fs::path& dir, const Spec& s, const PackProfile& p, Pack& pack, std::string& err, const char* name = "p.basalt") {
    const std::string path = write_pack(dir / name, sections(s));
    return basalt::offload::read_pack(path, p, pack, err);
}

inline bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

}  // namespace synth

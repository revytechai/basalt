// tests/offload/dflash2_pack.hpp - a small DFlash 2 drafter written as the converter writes one (tools/convert/dflash2_attach.py), for the tests: its projections as NVFP4 planes, Q8_0 rows and
// BF16 at 256-byte boundaries, the record that says where they lie, and the BF16 values each must come back as. The scale tiles are laid out in the order of the converter's transposition
// (nvfp4_scale_tiles), not by the function the reader finds them with. Host only.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace dflash2_pack {

using basalt::kernels::bf16_from_f32;

inline constexpr int64_t N = 256, VOCAB = 300, LAYERS_OF_TARGET = 12;
inline constexpr int HEADS = 4, KV = 2, HD = 128, FF = 384, GROUP = 32, RANK = 8, TAPS = 3, LAYERS = 2;

struct Tensor { std::string type; int64_t rows = 0, cols = 0; uint64_t offset = 0, bytes = 0; float scale = 0; std::vector<uint16_t> want; };
struct Drafter {
    std::vector<uint8_t> section;
    std::map<std::string, Tensor> tensors;
    std::mt19937 rng{7};

    void place(const std::string& name, Tensor t, const std::vector<uint8_t>& bytes) {
        section.resize((section.size() + 255) / 256 * 256);
        t.offset = section.size();
        t.bytes = bytes.size();
        section.insert(section.end(), bytes.begin(), bytes.end());
        tensors[name] = std::move(t);
    }
    void bf16(const std::string& name, int64_t rows, int64_t cols) {
        Tensor t{"BF16", rows, cols, 0, 0, 0, {}};
        std::normal_distribution<float> d(0.0f, 0.3f);
        for (int64_t i = 0; i < rows * cols; ++i) t.want.push_back(bf16_from_f32(d(rng)));
        std::vector<uint8_t> b(t.want.size() * 2);
        std::memcpy(b.data(), t.want.data(), b.size());
        place(name, t, b);
    }
    void q8(const std::string& name, int64_t rows, int64_t cols) {
        Tensor t{"Q8_0", rows, cols, 0, 0, 0, {}};
        std::vector<uint8_t> b;
        for (int64_t i = 0; i < rows * cols / 32; ++i) {
            const uint16_t scale = (uint16_t) (0x1400 + rng() % 0x0800);   // small positive FP16 numbers
            b.push_back((uint8_t) (scale & 255));
            b.push_back((uint8_t) (scale >> 8));
            for (int j = 0; j < 32; ++j) {
                const int code = (int) (rng() % 255) - 127;
                b.push_back((uint8_t) (int8_t) code);
                t.want.push_back(bf16_from_f32(basalt::kernels::f32_from_f16(scale) * (float) code));
            }
        }
        place(name, t, b);
    }
    void nvfp4(const std::string& name, int64_t rows, int64_t cols) {
        Tensor t{"NVFP4_PLANES", rows, cols, 0, 0, 0.00390625f * (float) (1 + rng() % 9), {}};
        const float values[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
        std::vector<int> codes((size_t) (rows * cols));
        std::vector<uint8_t> scales((size_t) (rows * cols / 16));   // [rows][cols / 16], as the converter has them before the tiles
        for (int& c : codes) c = (int) (rng() % 16);
        for (uint8_t& s : scales) s = (uint8_t) (rng() % 127);      // every code but the NaN, the subnormal ones too
        std::vector<uint8_t> b;
        for (size_t i = 0; i < codes.size(); i += 2) b.push_back((uint8_t) (codes[i] | codes[i + 1] << 4));
        const int64_t groups = cols / 16;
        for (int64_t block = 0; block < rows / 128; ++block)   // sc.reshape(rows // 128, 4, 32, groups // 4, 4).transpose(0, 3, 2, 1, 4)
            for (int64_t tile = 0; tile < groups / 4; ++tile)
                for (int64_t r = 0; r < 32; ++r)
                    for (int64_t q = 0; q < 4; ++q)
                        for (int64_t g = 0; g < 4; ++g) b.push_back(scales[(size_t) ((block * 128 + q * 32 + r) * groups + tile * 4 + g)]);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < cols; ++c) {
                const int s = scales[(size_t) (r * groups + c / 16)], e = s >> 3, m = s & 7;
                const double scale = e == 0 ? m / 8.0 * std::pow(2.0, -6) : (1 + m / 8.0) * std::pow(2.0, e - 7);
                const double v = values[codes[(size_t) (r * cols + c)]] * scale;
                t.want.push_back(bf16_from_f32((float) v));
                if ((double) basalt::kernels::f32_from_bf16(t.want.back()) != v) { std::printf("FAIL %s: a code times its scale is not exact in BF16\n", name.c_str()); std::exit(1); }
            }
        place(name, t, b);
    }
    /// For a target `n` wide with `vocab` tokens.
    explicit Drafter(int64_t n = N, int64_t vocab = VOCAB) {
        nvfp4("fc.weight", n, n * TAPS);
        bf16("hidden_norm.weight", 1, n);
        bf16("norm.weight", 1, n);
        bf16("candidate_selector.hidden_projection.weight", RANK, n);
        bf16("candidate_selector.predecessor_codebook", vocab, RANK);
        bf16("candidate_selector.successor_codebook", vocab, RANK);
        for (int l = 0; l < LAYERS; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const auto mat = [&](const char* name, int64_t rows, int64_t cols) { l == 0 ? nvfp4(p + name, rows, cols) : q8(p + name, rows, cols); };
            mat("self_attn.q_proj.weight", HEADS * HD, n);
            mat("self_attn.k_proj.weight", KV * HD, n);
            mat("self_attn.v_proj.weight", KV * HD, n);
            mat("self_attn.o_proj.weight", n, HEADS * HD);
            mat("mlp.gate_proj.weight", FF, n);
            mat("mlp.up_proj.weight", FF, n);
            mat("mlp.down_proj.weight", n, FF);
            bf16(p + "attention_conv.kernel_projection.weight", 4 * n / GROUP, n);
            bf16(p + "mlp_conv.kernel_projection.weight", 4 * n / GROUP, n);
            bf16(p + "attention_conv.base_kernel", 1, 4 * n);
            bf16(p + "mlp_conv.base_kernel", 1, 4 * n);
            bf16(p + "input_layernorm.weight", 1, n);
            bf16(p + "post_attention_layernorm.weight", 1, n);
            bf16(p + "self_attn.q_norm.weight", 1, HD);
            bf16(p + "self_attn.k_norm.weight", 1, HD);
        }
    }
    std::string meta(const std::map<std::string, std::string>& instead = {}) const {
        std::map<std::string, std::string> set{{"layers", std::to_string(LAYERS)}, {"block", "8"}, {"mask_token_id", "299"}, {"window", "64"}, {"heads", std::to_string(HEADS)},
                                               {"kv_heads", std::to_string(KV)}, {"head_dim", std::to_string(HD)}, {"ff", std::to_string(FF)}, {"conv_group", std::to_string(GROUP)},
                                               {"rank", std::to_string(RANK)}, {"top_k", "16"}, {"rope_theta", "10000000.0"}, {"eps", "1e-06"}, {"causal", "true"}, {"target_layers", "[2, 5, 9]"}};
        for (const auto& [k, v] : instead) set[k] = v;
        std::string s = "{\"dflash2\": {";
        for (const auto& [k, v] : set)
            if (!v.empty()) s += "\"" + k + "\": " + v + ", ";
        s += "\"tensors\": {";
        bool first = true;
        for (const auto& [name, t] : tensors) {
            char scale[64] = "";
            if (t.type == "NVFP4_PLANES" && t.scale != 0) std::snprintf(scale, sizeof scale, ", \"scale\": %.9g", (double) t.scale);
            s += std::string(first ? "" : ", ") + "\"" + name + "\": {\"type\": \"" + t.type + "\", \"offset\": " + std::to_string(t.offset) + ", \"bytes\": " + std::to_string(t.bytes) + scale + "}";
            first = false;
        }
        return s + "}}}";
    }
};

struct Files {
    std::filesystem::path dir = std::filesystem::temp_directory_path() / ("dflash2-weights-test-" + std::to_string(std::random_device{}()));
    Files() { std::filesystem::create_directories(dir); }
    ~Files() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
    }
    // the bytes inside a larger file, as a section lies in a pack
    basalt::core::FileRange section(const std::string& name, const void* data, size_t bytes) const {
        const std::string path = (dir / name).string();
        std::ofstream f(path, std::ios::binary);
        f << std::string(777, 'x');
        f.write((const char*) data, (std::streamsize) bytes);
        f << std::string(333, 'y');
        return basalt::core::FileRange(path, 777, bytes);
    }
};

}  // namespace dflash2_pack

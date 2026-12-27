// include/basalt/models/qwen4a3b/dflash2_weights.hpp - the DFlash 2 block drafter of a pack as plain data, for a backend: the settings it runs by, where each matrix lies, and each matrix
// as BF16 rows. Host only: no device, no kernel library. What a pack may state is checked by the engine's own rules (qwen4exp/decode/dflash2_checks.hpp, dflash2_vocab.hpp).
//
// The section (tools/convert/dflash2_attach.py) stores a projection as NVFP4 planes (kernels/nvfp4_planes.hpp), as Q8_0 rows, or as BF16. A backend's dense product here reads BF16, so
// rows() expands: NVFP4 exactly, for a code times its block's scale fits BF16, with the matrix's own FP32 scale left to the caller as in the engine's product; Q8_0 rounded to the nearest
// BF16. The drafter only proposes (every draft is verified), so a rounding changes how many drafts are right and never the text.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4a3b {

/// What of the target the drafter must fit.
struct Dflash2Target { int64_t n_embd = 0, n_layers = 0, n_vocab = 0; };

struct Dflash2Shape {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0, rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.0f, eps = 0.0f;
    std::vector<int> targets;   ///< the target's layers whose completed outputs it reads, in the order of fc's input
};

struct Dflash2Matrix {
    enum class Kind { Bf16, Q8, Nvfp4 };
    std::string name;
    int64_t rows = 0, cols = 0;
    Kind kind = Kind::Bf16;
    uint64_t offset = 0, bytes = 0;   ///< inside the section
    float scale = 1.0f;               ///< the product's multiplier: an NVFP4 matrix's FP32 scale, else 1
};

class Dflash2Weights {
public:
    struct Layer {
        Dflash2Matrix q, k, v, o, gate, up, down, conv_attn, conv_mlp;
        std::vector<float> attn_norm, mlp_norm, q_norm, k_norm;
        std::vector<float> base_attn, base_mlp;   ///< the convolutions' own kernels, [2 taps][2][n_embd] as the section has them
    };

    /// Reads `meta`'s dflash2 record, checks it against `target`, finds every matrix in `section` and reads the small vectors. `vocab` is the pack's draft vocabulary (empty: none, the head
    /// scores every token). False with `err` when the drafter cannot run; this object is then not to be used.
    bool open(const core::Json& meta, const core::FileRange& section, const core::FileRange& vocab, const Dflash2Target& target, std::string& err);

    /// Rows [first, first + n) of `m` as BF16, [n][m.cols], to be multiplied by m.scale.
    bool rows(const Dflash2Matrix& m, int64_t first, int64_t n, std::vector<uint16_t>& out, std::string& err) const;

    /// The bytes on a device of every matrix as BF16 but the selector's codebooks, which stay in the pack.
    uint64_t bf16_bytes() const;
    std::vector<const Dflash2Matrix*> matrices() const;   ///< the same matrices, in the section's order of use

    Dflash2Shape shape;
    Dflash2Matrix fc, selector;             ///< [n_embd][n_embd x targets], [rank][n_embd]
    Dflash2Matrix predecessor, successor;   ///< the selector's codebooks, [n_vocab][rank]
    std::vector<float> context_norm, norm;  ///< hidden_norm and norm
    std::vector<Layer> layers;
    std::vector<int32_t> listed;            ///< the tokens the head scores, ascending; empty: every token

private:
    bool settings(const core::Json& record, int64_t n_layers, std::string& err);   ///< shape, from the record
    bool fits(const Dflash2Target& t, std::string& err) const;                     ///< shape runs here, beside this target, and its section can hold it
    bool matrix(const core::Json& tensors, const std::string& name, int64_t rows, int64_t cols, Dflash2Matrix& out, std::string& err) const;
    bool vector(const core::Json& tensors, const std::string& name, int64_t n, std::vector<float>& out, std::string& err) const;
    bool shared(const core::Json& tensors, const Dflash2Target& t, std::string& err);   ///< what is not a layer's: fc, the two norms, the selector
    bool layer(const core::Json& tensors, int index, int64_t n_embd, Layer& out, std::string& err) const;

    core::FileRange section_;
};

}  // namespace basalt::models::qwen4a3b

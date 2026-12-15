// src/models/ergo/ref_ops.hpp - Amazon Ergo (2823) CPU reference ops: the BF16 rounding, the RMS norm, relu^2, the
// residual gate, the sigmoid top-k router, MXFP4 row dequantization and one routed expert, in the arithmetic of
// tools/convert/ergo_reference.py so the kernels can be checked against them.  Header-only, no CUDA.
#pragma once

#include "models/ergo/hparams.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace basalt::models::ergo::ref {

constexpr int kBlock = (int) kMxfp4Block;            // values per MXFP4 block
constexpr int kBlockBytes = (int) kMxfp4BlockBytes;  // one E8M0 scale byte and 16 bytes of E2M1 nibble pairs

/// The guard added to the router's weight sum (ref_ops_golden.py adds the same), so an all-zero pick cannot divide by 0.
inline constexpr double kRouteEps = 1e-20;

/// The E2M1 code table of an MXFP4 nibble (the checkpoint's MXFP4_VALUES); ggml keeps it doubled against a halved
/// scale and reaches the same products.
inline constexpr float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

namespace detail {

/// np.round on the 256-scaled significand: a tie goes to the even neighbour.
inline double round_half_even(double v) {
    const double f = std::floor(v);
    const double d = v - f;
    if (d > 0.5) return f + 1.0;
    if (d < 0.5) return f;
    return std::fmod(f, 2.0) == 0.0 ? f : f + 1.0;
}

}  // namespace detail

/// A double rounded to BF16 (nearest, ties to even), as a float.  The two steps of ergo_reference.bf16 are kept
/// apart on purpose: the significand is rounded to 8 bits in double, held in a float32 and its low 16 bits are
/// dropped.  A value too large for float32 is an infinity, and one that lands in the float32 subnormals is
/// rounded twice.
inline float bf16_round(double x) {
    int e = 0;
    const double m = std::frexp(x, &e);
    const double y = std::ldexp(detail::round_half_even(m * 256.0), e - 8);
    float f;
    if (std::isnan(y)) {
        f = std::numeric_limits<float>::quiet_NaN();
    } else if (std::fabs(y) > (double) std::numeric_limits<float>::max()) {
        f = y > 0.0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
    } else {
        f = (float) y;
    }
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    u &= 0xFFFF0000u;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

/// F.rms_norm: x / sqrt(mean(x^2) + eps) * w, the squares accumulated in double.
inline void rms_norm(const float* x, const float* w, int n, double eps, float* out) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) x[i] * (double) x[i];
    const double s = std::sqrt(sum / (double) n + eps);
    for (int i = 0; i < n; ++i) out[i] = (float) ((double) x[i] / s * (double) w[i]);
}

/// The reference's relu^2 activation, rounded as the BF16 tensor it runs on.  A NaN survives, as np.maximum does.
inline float relu2(double x) {
    const double v = (std::isnan(x) || x > 0.0) ? x : 0.0;
    return bf16_round(v * v);
}

/// ErgoResidualGate: branch * sigmoid(w) + residual * sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2), the softplus
/// taken as log1p(exp(-|w|)) + max(w, 0) so that neither tail overflows.
inline float residual_gate(double branch, double residual, double w) {
    const double g = 1.0 / (1.0 + std::exp(-w));
    const double sp = std::log1p(std::exp(-std::fabs(w))) + (w > 0.0 ? w : 0.0);
    return (float) (g * branch + std::sqrt(1.0 + g) * std::exp(-0.5 * sp) * residual);
}

/// The sigmoid top-k router: the scores are sigmoid(logits), the pick is the top_k by (score + bias) with a tie
/// going to the lower index, and the weights are the picked scores normalized, scaled and rounded to BF16, in
/// pick order.  A top_k larger than n_expert picks every expert.
inline void route(const float* logits, const float* bias, int n_expert, int top_k, double scaling, int* idx,
                  float* weight) {
    const int picks = top_k < n_expert ? top_k : n_expert;
    std::vector<double> score((size_t) n_expert);
    std::vector<char> taken((size_t) n_expert, 0);
    for (int i = 0; i < n_expert; ++i) score[(size_t) i] = 1.0 / (1.0 + std::exp(-(double) logits[i]));
    double total = 0.0;
    for (int k = 0; k < picks; ++k) {
        int best = -1;
        double best_v = 0.0;
        for (int i = 0; i < n_expert; ++i) {
            const double v = score[(size_t) i] + (double) bias[i];
            if (!taken[(size_t) i] && (best < 0 || v > best_v)) {
                best = i;
                best_v = v;
            }
        }
        taken[(size_t) best] = 1;
        idx[k] = best;
        total += score[(size_t) best];
    }
    for (int k = 0; k < picks; ++k)
        weight[k] = bf16_round(score[(size_t) idx[k]] / (total + kRouteEps) * scaling);
}

/// One MXFP4 row (ggml type 39) as floats: 17 bytes per 32 values, the first byte an E8M0 scale of 2^(e - 127)
/// and the next 16 bytes 32 E2M1 codes, byte j holding value j in its low nibble and value j + 16 in its high
/// one.  `cols` is a whole number of blocks, and the product is taken in float as the checkpoint's dequantizer
/// takes it.
inline void mxfp4_dequant_row(const uint8_t* blocks, int cols, float* out) {
    for (int b = 0; b < cols / kBlock; ++b) {
        const uint8_t* blk = blocks + (size_t) b * (size_t) kBlockBytes;
        const float d = std::ldexp(1.0f, (int) blk[0] - 127);
        float* o = out + (size_t) b * (size_t) kBlock;
        for (int j = 0; j < kBlock / 2; ++j) {
            const uint8_t q = blk[1 + j];
            o[j] = kE2M1[q & 0x0F] * d;
            o[j + kBlock / 2] = kE2M1[q >> 4] * d;
        }
    }
}

/// Bytes of one MXFP4 row of cols values (whole 32-value blocks).
inline size_t mxfp4_row_bytes(int cols) { return (size_t) cols / (size_t) kBlock * (size_t) kBlockBytes; }

/// A row format of 32-value blocks: bytes per block and the dequantizer giving a row's floats (mxfp4_dequant_row
/// here; the retired q2.hpp's q2_dequant_row for its GPU tests. The warm tier now runs through warm_pack.hpp).
struct RowFormat {
    int block_bytes;
    void (*dequant_row)(const uint8_t* row, int cols, float* out);
};

/// One expert's weight rows: up [ff x hidden] rows of up_row bytes at blob, then down [hidden x ff] rows of dn_row.
struct ExpertRows {
    const uint8_t* blob;
    int hidden, ff;
    size_t up_row, dn_row;   // bytes per up row and per down row
};

/// One routed expert as ErgoReference.moe runs it, over any row format: the rows are e (ExpertRows), and dequant(row, cols, floats) gives a row's values
/// (false refuses the row).  y = relu^2(bf16(up @ x)) per up row, z = bf16(down @ y) per down row and
/// out = bf16(rms_norm(z, out_norm)).  The dot products accumulate in double.  False, with out untouched, when a
/// row is refused.  The MXFP4 forward and the warm tier's forward (warm_pack.hpp) are both this one function.
template <class Dequant>
bool expert_forward_any(const ExpertRows& e, Dequant&& dequant, const float* x, const float* out_norm, double eps,
                        float* out) {
    const uint8_t* blob = e.blob;
    const int hidden = e.hidden, ff = e.ff;
    const size_t up_row = e.up_row, dn_row = e.dn_row;
    const uint8_t* down = blob + (size_t) ff * up_row;
    std::vector<float> row((size_t) (hidden > ff ? hidden : ff));
    std::vector<float> y((size_t) ff), z((size_t) hidden);
    for (int i = 0; i < ff; ++i) {
        if (!dequant(blob + (size_t) i * up_row, hidden, row.data())) return false;
        double acc = 0.0;
        for (int c = 0; c < hidden; ++c) acc += (double) row[(size_t) c] * (double) x[c];
        y[(size_t) i] = relu2(bf16_round(acc));
    }
    for (int j = 0; j < hidden; ++j) {
        if (!dequant(down + (size_t) j * dn_row, ff, row.data())) return false;
        double acc = 0.0;
        for (int i = 0; i < ff; ++i) acc += (double) row[(size_t) i] * (double) y[(size_t) i];
        z[(size_t) j] = bf16_round(acc);
    }
    // the norm stays in double up to the one BF16 rounding, as the reference rounds it (no float step between)
    double sum = 0.0;
    for (int j = 0; j < hidden; ++j) sum += (double) z[(size_t) j] * (double) z[(size_t) j];
    const double s = std::sqrt(sum / (double) hidden + eps);
    for (int j = 0; j < hidden; ++j) out[j] = bf16_round((double) z[(size_t) j] / s * (double) out_norm[j]);
    return true;
}

/// expert_forward_any over rows of 32-value blocks in fmt (fmt.block_bytes per block).
inline void expert_forward_rows(const uint8_t* blob, int hidden, int ff, RowFormat fmt, const float* x,
                                const float* out_norm, double eps, float* out) {
    const size_t up_row = (size_t) (hidden / kBlock * fmt.block_bytes), dn_row = (size_t) (ff / kBlock * fmt.block_bytes);
    expert_forward_any(
        {blob, hidden, ff, up_row, dn_row},
        [&](const uint8_t* r, int cols, float* o) {
            fmt.dequant_row(r, cols, o);
            return true;
        },
        x, out_norm, eps, out);
}

/// expert_forward_rows over MXFP4 rows: the expert as the converted pack stores it.
inline void expert_forward(const uint8_t* blob, int hidden, int ff, const float* x, const float* out_norm,
                           double eps, float* out) {
    expert_forward_rows(blob, hidden, ff, {kBlockBytes, mxfp4_dequant_row}, x, out_norm, eps, out);
}

/// One BF16 value (the high 16 bits of a float) as a float.
inline float bf16_to_float(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

/// x @ W.T for a BF16 weight W of n_out rows of n_in values (the GGUF shape [n_in, n_out], innermost first), as
/// the reference takes it: each dot product in double, no rounding (the caller rounds where the reference does).
inline void bf16_matvec(const uint16_t* w, int n_out, int n_in, const float* x, double* out) {
    for (int r = 0; r < n_out; ++r) {
        const uint16_t* row = w + (size_t) r * (size_t) n_in;
        double acc = 0.0;
        for (int c = 0; c < n_in; ++c) acc += (double) bf16_to_float(row[c]) * (double) x[c];
        out[r] = acc;
    }
}

/// The geometry and weights of one MoE branch (ErgoReference.moe) for one token, every pointer host memory.  gate is
/// [n_expert rows x hidden] BF16, bias [n_expert], blobs the n_expert expert blobs blob_stride bytes apart (each up
/// [ff x hidden] then down [hidden x ff], MXFP4), out_norm [n_expert rows x hidden] (exp_out_norm), up_sh
/// [shared_ff rows x hidden] and down_sh [hidden rows x shared_ff] BF16, sh_norm [hidden] (ffn_shexp_norm).
struct MoeWeights {
    int hidden = 0, ff = 0, shared_ff = 0, n_expert = 0, top_k = 0;
    double scaling = 1.0, eps = 1e-6;
    const uint16_t* gate = nullptr;
    const float* bias = nullptr;
    const uint8_t* blobs = nullptr;
    uint64_t blob_stride = 0;
    const float* out_norm = nullptr;
    const uint16_t* up_sh = nullptr;
    const uint16_t* down_sh = nullptr;
    const float* sh_norm = nullptr;
};

/// The shared expert of ErgoReference.moe: s = relu^2(bf16(up_sh @ x)), s = bf16(down_sh @ s) and
/// out = bf16(rms_norm(s, sh_norm)), the dot products and the norm in double.
inline void shared_expert(const MoeWeights& m, const float* x, float* out) {
    std::vector<double> acc((size_t) (m.shared_ff > m.hidden ? m.shared_ff : m.hidden));
    std::vector<float> s((size_t) m.shared_ff), z((size_t) m.hidden);
    bf16_matvec(m.up_sh, m.shared_ff, m.hidden, x, acc.data());
    for (int i = 0; i < m.shared_ff; ++i) s[(size_t) i] = relu2(bf16_round(acc[(size_t) i]));
    bf16_matvec(m.down_sh, m.hidden, m.shared_ff, s.data(), acc.data());
    double sum = 0.0;
    for (int j = 0; j < m.hidden; ++j) {
        z[(size_t) j] = bf16_round(acc[(size_t) j]);
        sum += (double) z[(size_t) j] * (double) z[(size_t) j];
    }
    const double sc = std::sqrt(sum / (double) m.hidden + m.eps);
    for (int j = 0; j < m.hidden; ++j) out[j] = bf16_round((double) z[(size_t) j] / sc * (double) m.sh_norm[j]);
}

/// ErgoReference.moe for one token x (BF16-rounded, [hidden]): the router's logits gate @ x (taken in double and
/// handed to route as float, as the device hands them), route, the top_k experts weighted and summed in double
/// then rounded to BF16, plus the shared expert, rounded to BF16.  idx and weight get the picks ([top_k]).
inline void moe_branch(const MoeWeights& m, const float* x, float* out, int* idx, float* weight) {
    std::vector<double> lg((size_t) m.n_expert);
    std::vector<float> logits((size_t) m.n_expert), e((size_t) m.hidden), sh((size_t) m.hidden);
    std::vector<double> routed((size_t) m.hidden, 0.0);
    bf16_matvec(m.gate, m.n_expert, m.hidden, x, lg.data());
    for (int i = 0; i < m.n_expert; ++i) logits[(size_t) i] = (float) lg[(size_t) i];
    route(logits.data(), m.bias, m.n_expert, m.top_k, m.scaling, idx, weight);
    const int picks = m.top_k < m.n_expert ? m.top_k : m.n_expert;
    for (int k = 0; k < picks; ++k) {
        const size_t ex = (size_t) idx[k];
        expert_forward(m.blobs + ex * m.blob_stride, m.hidden, m.ff, x, m.out_norm + ex * (size_t) m.hidden, m.eps,
                       e.data());
        for (int j = 0; j < m.hidden; ++j) routed[(size_t) j] += (double) weight[k] * (double) e[(size_t) j];
    }
    shared_expert(m, x, sh.data());
    for (int j = 0; j < m.hidden; ++j)
        out[j] = bf16_round((double) bf16_round(routed[(size_t) j]) + (double) sh[(size_t) j]);
}

/// The attention core of ErgoReference.attention for the last of n_pos positions (a decode step): q [n_heads x
/// head_dim] and the caches k, v [n_pos x n_kv x head_dim], all BF16-rounded (normed and rotated already).  Head h
/// reads KV head h / (n_heads / n_kv); scores = bf16(bf16(q . k_j) * scale) over the allowed j (all for a global
/// layer, i - j < window for a local one, window <= 0 meaning global), softmax in double rounded to BF16, and
/// out = bf16(weights @ v), the dot products in double.
struct AttnShape {
    int n_heads = 0, n_kv = 0, head_dim = 0, n_pos = 0, window = 0;   // window <= 0: a global layer
    double scale = 1.0;
};

inline void attention_decode(const AttnShape& a, const float* q, const float* k, const float* v, float* out) {
    const int n_heads = a.n_heads, n_kv = a.n_kv, head_dim = a.head_dim, n_pos = a.n_pos, window = a.window;
    const double scale = a.scale;
    const int group = n_heads / n_kv, i = n_pos - 1;
    const int first = window > 0 && i - window + 1 > 0 ? i - window + 1 : 0;
    std::vector<double> s((size_t) n_pos);
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q + (size_t) h * (size_t) head_dim;
        const int kv = h / group;
        double mx = -INFINITY;
        for (int j = first; j <= i; ++j) {
            const float* kj = k + ((size_t) j * (size_t) n_kv + (size_t) kv) * (size_t) head_dim;
            double acc = 0.0;
            for (int d = 0; d < head_dim; ++d) acc += (double) qh[d] * (double) kj[d];
            s[(size_t) j] = bf16_round((double) bf16_round(acc) * scale);
            if (s[(size_t) j] > mx) mx = s[(size_t) j];
        }
        double sum = 0.0;
        for (int j = first; j <= i; ++j) sum += (s[(size_t) j] = std::exp(s[(size_t) j] - mx));
        for (int j = first; j <= i; ++j) s[(size_t) j] = bf16_round(s[(size_t) j] / sum);
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int j = first; j <= i; ++j)
                acc += s[(size_t) j] * (double) v[((size_t) j * (size_t) n_kv + (size_t) kv) * (size_t) head_dim + (size_t) d];
            out[(size_t) h * (size_t) head_dim + (size_t) d] = bf16_round(acc);
        }
    }
}

/// ErgoReference.attention's per-head norm: each of n_heads rows of head_dim values becomes
/// bf16(rms_norm(row, w)), the squares and the division in double.
inline void head_norm(float* v, int n_heads, int head_dim, const float* w, double eps) {
    for (int h = 0; h < n_heads; ++h) {
        float* row = v + (size_t) h * (size_t) head_dim;
        double sum = 0.0;
        for (int d = 0; d < head_dim; ++d) sum += (double) row[d] * (double) row[d];
        const double s = std::sqrt(sum / (double) head_dim + eps);
        for (int d = 0; d < head_dim; ++d) row[d] = bf16_round((double) row[d] / s * (double) w[d]);
    }
}

/// ErgoReference.rope at one position, applied in place to n_heads rows of head_dim values: pair i (values 2i, 2i+1)
/// turns by pos * theta^(-2i / head_dim), cos and sin taken in double and rounded to float as the reference's, the
/// rotation in double and rounded to BF16: out[2i] = x[2i] cos - x[2i+1] sin, out[2i+1] = x[2i+1] cos + x[2i] sin.
inline void rope(float* v, int n_heads, int head_dim, int pos, double theta) {
    for (int i = 0; i < head_dim / 2; ++i) {
        const double inv = 1.0 / std::pow(theta, (double) (2 * i) / (double) head_dim);
        const double c = (double) (float) std::cos((double) pos * inv), s = (double) (float) std::sin((double) pos * inv);
        for (int h = 0; h < n_heads; ++h) {
            float* p = v + (size_t) h * (size_t) head_dim + (size_t) (2 * i);
            const double a = p[0], b = p[1];
            p[0] = bf16_round(a * c - b * s);
            p[1] = bf16_round(b * c + a * s);
        }
    }
}

/// The weights and geometry of one attention branch (ErgoReference.attention), host memory: qkv
/// [(n_heads + 2 n_kv) head_dim rows x hidden] and wo [hidden rows x n_heads head_dim] BF16, q_norm and k_norm
/// [head_dim]. window > 0 is a sliding window, window <= 0 global attention; rope turns RoPE on, independently of
/// window (Ergo sets both on its local layers and neither on its global ones).
struct AttnWeights {
    int hidden = 0, n_heads = 0, n_kv = 0, head_dim = 0, window = 0;
    bool rope = false;   // RoPE on q and the new k row (Ergo: the local layers)
    double eps = 1e-6, theta = 10000.0;
    const uint16_t* qkv = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const uint16_t* wo = nullptr;
};

/// One decode step of ErgoReference.attention at position pos: qkv = bf16(qkv @ x); q and k head-normed; RoPE when
/// a.rope; k and v stored at row pos of the caches ([n_pos x n_kv x head_dim], rows 0..pos-1 already filled);
/// attention_decode over rows 0..pos; out = bf16(wo @ attention).
inline void attention_branch(const AttnWeights& a, const float* x, float* k_cache, float* v_cache, int pos,
                             float* out) {
    const int nq = a.n_heads * a.head_dim, nk = a.n_kv * a.head_dim;
    std::vector<double> acc((size_t) (nq + 2 * nk > a.hidden ? nq + 2 * nk : a.hidden));
    std::vector<float> q((size_t) nq), att((size_t) nq);
    bf16_matvec(a.qkv, nq + 2 * nk, a.hidden, x, acc.data());
    float* kr = k_cache + (size_t) pos * (size_t) nk;
    float* vr = v_cache + (size_t) pos * (size_t) nk;
    for (int i = 0; i < nq; ++i) q[(size_t) i] = bf16_round(acc[(size_t) i]);
    for (int i = 0; i < nk; ++i) kr[i] = bf16_round(acc[(size_t) (nq + i)]);
    for (int i = 0; i < nk; ++i) vr[i] = bf16_round(acc[(size_t) (nq + nk + i)]);
    head_norm(q.data(), a.n_heads, a.head_dim, a.q_norm, a.eps);
    head_norm(kr, a.n_kv, a.head_dim, a.k_norm, a.eps);
    if (a.rope) {
        rope(q.data(), a.n_heads, a.head_dim, pos, a.theta);
        rope(kr, a.n_kv, a.head_dim, pos, a.theta);
    }
    attention_decode(AttnShape{a.n_heads, a.n_kv, a.head_dim, pos + 1, a.window, 1.0 / std::sqrt((double) a.head_dim)},
                     q.data(), k_cache, v_cache, att.data());
    bf16_matvec(a.wo, a.hidden, nq, att.data(), acc.data());
    for (int j = 0; j < a.hidden; ++j) out[j] = bf16_round(acc[(size_t) j]);
}

/// ErgoReference.forward's dense feed-forward (layer 0): out = bf16(down @ relu^2(bf16(up @ x))), up
/// [dense_ff rows x hidden] and down [hidden rows x dense_ff] BF16, the dot products in double.
inline void dense_ffn(const uint16_t* up, const uint16_t* down, int hidden, int dense_ff, const float* x, float* out) {
    std::vector<double> acc((size_t) (dense_ff > hidden ? dense_ff : hidden));
    std::vector<float> y((size_t) dense_ff);
    bf16_matvec(up, dense_ff, hidden, x, acc.data());
    for (int i = 0; i < dense_ff; ++i) y[(size_t) i] = relu2(bf16_round(acc[(size_t) i]));
    bf16_matvec(down, hidden, dense_ff, y.data(), acc.data());
    for (int j = 0; j < hidden; ++j) out[j] = bf16_round(acc[(size_t) j]);
}


/// The norms and residual gates around one layer's two branches (ErgoReference.forward), host memory, each [hidden].
struct LayerNorms {
    const float* attn_norm = nullptr;       // before the attention branch (output rounded to BF16)
    const float* attn_post_norm = nullptr;  // on the attention branch's output (kept in float)
    const float* attn_gate = nullptr;       // attn_residual_gate
    const float* ffn_norm = nullptr;
    const float* ffn_post_norm = nullptr;
    const float* ffn_gate = nullptr;
};

/// One whole layer: the attention branch, then a dense FFN (dense_ff > 0, layers below n_dense) or the MoE branch.
struct LayerWeights {
    int hidden = 0;
    double eps = 1e-6;
    LayerNorms norms;
    AttnWeights attn;
    int dense_ff = 0;   // > 0: a dense layer (up, down); 0: an MoE layer (moe)
    const uint16_t* up = nullptr;
    const uint16_t* down = nullptr;
    MoeWeights moe;
};

/// h = residual_gate(rms_norm(branch, norm_w), h, gate_w), elementwise over n, the post-norm kept in float.
inline void gated_residual(const float* branch, const float* norm_w, const float* gate_w, int n, double eps, float* h) {
    std::vector<float> t((size_t) n);
    rms_norm(branch, norm_w, n, eps, t.data());
    for (int i = 0; i < n; ++i) h[i] = residual_gate(t[(size_t) i], h[i], gate_w[i]);
}

/// One decode step of one layer of ErgoReference.forward at position pos, on the residual stream h [hidden],
/// updated in place: x = bf16(rms_norm(h, attn_norm)); h = gated_residual(attention_branch(x)); x =
/// bf16(rms_norm(h, ffn_norm)); h = gated_residual(dense_ffn(x) or moe_branch(x)).  k and v land in row pos of the
/// layer's caches.  On an MoE layer idx and weight get the picks ([top_k]); a dense layer ignores them.
inline void layer_step(const LayerWeights& L, float* h, float* k_cache, float* v_cache, int pos, int* idx,
                       float* weight) {
    const int n = L.hidden;
    std::vector<float> x((size_t) n), b((size_t) n);
    rms_norm(h, L.norms.attn_norm, n, L.eps, x.data());
    for (float& v : x) v = bf16_round(v);
    attention_branch(L.attn, x.data(), k_cache, v_cache, pos, b.data());
    gated_residual(b.data(), L.norms.attn_post_norm, L.norms.attn_gate, n, L.eps, h);
    rms_norm(h, L.norms.ffn_norm, n, L.eps, x.data());
    for (float& v : x) v = bf16_round(v);
    if (L.dense_ff > 0)
        dense_ffn(L.up, L.down, n, L.dense_ff, x.data(), b.data());
    else
        moe_branch(L.moe, x.data(), b.data(), idx, weight);
    gated_residual(b.data(), L.norms.ffn_post_norm, L.norms.ffn_gate, n, L.eps, h);
}


/// The embedding of one token: h = token_embd[id] ([hidden]), BF16 widened to float (ErgoReference.forward's first
/// step; the residual stream is float from here on).
inline void embed(const uint16_t* embd, int hidden, int id, float* h) {
    const uint16_t* row = embd + (size_t) id * (size_t) hidden;
    for (int j = 0; j < hidden; ++j) h[j] = bf16_to_float(row[j]);
}

/// The model's head: x = bf16(rms_norm(h, output_norm)), logits = output @ x, the dot products in double and the
/// logits left unrounded (ErgoReference.forward's last two lines), handed back as float.
inline void lm_head(const uint16_t* out_w, const float* norm_w, int hidden, int vocab, double eps, const float* h,
                    float* logits) {
    std::vector<float> x((size_t) hidden);
    rms_norm(h, norm_w, hidden, eps, x.data());
    for (float& v : x) v = bf16_round(v);
    std::vector<double> acc((size_t) vocab);
    bf16_matvec(out_w, vocab, hidden, x.data(), acc.data());
    for (int i = 0; i < vocab; ++i) logits[i] = (float) acc[(size_t) i];
}

/// Greedy sampling: the index of the largest of n values, the lower index on a tie.  A NaN never wins; -1 when every
/// value is NaN.
inline int argmax(const float* v, int n) {
    int best = -1;
    for (int i = 0; i < n; ++i)
        if (!std::isnan(v[i]) && (best < 0 || v[i] > v[best])) best = i;
    return best;
}


/// A whole model for decoding, host memory: the embedding, n_layers layers and the head (output_norm, output).
struct ModelWeights {
    int hidden = 0, vocab = 0;
    double eps = 1e-6;
    const uint16_t* embd = nullptr;        // [vocab x hidden] BF16
    const LayerWeights* layers = nullptr;  // [n_layers]
    int n_layers = 0;
    const uint16_t* out_w = nullptr;       // [vocab x hidden] BF16
    const float* out_norm = nullptr;       // [hidden]
};

/// One decode step of ErgoReference.forward for token at position pos: embed, every layer_step (layer l's caches are
/// k_caches[l] and v_caches[l], rows 0..pos-1 filled), lm_head into logits [vocab]; returns the greedy pick.
inline int decode_step(const ModelWeights& m, int token, int pos, float* const* k_caches, float* const* v_caches,
                       float* logits) {
    std::vector<float> h((size_t) m.hidden);
    embed(m.embd, m.hidden, token, h.data());
    for (int l = 0; l < m.n_layers; ++l) {
        const int top_k = m.layers[l].dense_ff > 0 ? 1 : m.layers[l].moe.top_k;
        std::vector<int> idx((size_t) top_k);
        std::vector<float> weight((size_t) top_k);
        layer_step(m.layers[l], h.data(), k_caches[l], v_caches[l], pos, idx.data(), weight.data());
    }
    lm_head(m.out_w, m.out_norm, m.hidden, m.vocab, m.eps, h.data(), logits);
    return argmax(logits, m.vocab);
}

}  // namespace basalt::models::ergo::ref

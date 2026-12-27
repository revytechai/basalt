// tests/offload/tiny_model.hpp - a synthetic tiny model of Qwen4-35B-A3B's kind for the forward test (T6f): its dimensions, its random weights, and a
// reference forward in double. Four layers in the real 3:1 order (three gated delta-net layers, then one sparse-attention layer), each with the
// hyper-connection reads and writes of both halves and a mixture-of-experts feed-forward (8 experts, top 2, a shared expert); the per-layer n-gram block
// at layer 1; a token embedding, the final hyper-connection mixer, an output norm and an int8 head. Everything but the routed experts' rows is double;
// those are the engine's CPU pool (the experts have their own parity tests) over the device's own normed row, since they round it to Q8_0.
//
// The order of each layer is the engine's (decode/layer.hpp, decode/layer_run.cpp:150-260, kernels/fused_gr.hpp, kernels/shared_expert.hpp):
//   delta-net half:  hc_read, RMS norm, qkv/z (BF16 rows), alpha/beta, conv + SiLU + L2, the recurrence and its norm, out projection, hc_write
//   sparse half:     hc_read, RMS norm, the indexer's raw key, K and V (K normed and rotated), the cache append and the indexer's pooling, the query
//                    projection (its first half the query, normed and rotated; its second half the gate), the indexer's query (normed and rotated), block
//                    scores and selection, attention over the selected cells, the gate, the output projection, hc_write
//   MoE half:        hc_read, RMS norm, the router, the experts and the shared expert (added once, gated by a sigmoid), hc_write
#pragma once

#include "gdn_ref.hpp"
#include "basalt/backend/rope_table.hpp"
#include "ref_helpers.hpp"
#include "vulkan_test.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

namespace tiny {

constexpr int N = 512, HC = 4, D = HC * N, LR = 64, LAYERS = 4, VOCAB = 256;
constexpr int S = 32, HK = 2, HV = 4, C = (2 * HK + HV) * S, VD = HV * S;                         // the delta-net
constexpr int NH = 4, NKV = 2, G = NH / NKV, HD = 64, NROT = 16;                                    // the sparse attention
constexpr int INH = 2, IDX = 32, IBLK = 4, ITOPK = 4, PAGE = 4, MAXC = 32, WIDTH = ITOPK + IBLK - 1;   // its indexer, selection and cache
#ifndef BASALT_TINY_FF
#define BASALT_TINY_FF 128   // the fp16 expert kernel takes multiples of 512: model_vulkan_wide_test is built with that
#endif
constexpr int E = 8, TOP = 2, FF = BASALT_TINY_FF;
constexpr float EPS = 1e-6f;
constexpr int PLE_LAYER = 1;
inline bool is_qsa(int layer) { return layer % 4 == 3; }

/// The dimensions of a layer's hyper-connection sets: the hidden size, the streams, the rank and the epsilon of the norms. The two layer references (this one and
/// layer_moe_vulkan_test.cpp's) share the steps and differ in their sizes, so the steps take the sizes as arguments.
struct HcDims {
    int n = 0;         ///< the hidden size (the width of one stream)
    int hc = 0;        ///< the streams
    int lr = 0;        ///< the rank
    double eps = 0.0;  ///< the epsilon of the norms
    int d() const { return hc * n; }   ///< the width of the streams together
};
constexpr HcDims kHcDims{N, HC, LR, (double) EPS};

using reftest::bf16_bits;
using reftest::bf16_value;
using reftest::e4m3_ref;
inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x) { return x * sigmoid(x); }
inline float half_round(float f) { return vkt::from_half(vkt::to_half(f)); }

// the hyper-connection matrices' codes and scales of every set, put where the layout `at` says (two places a set: the down matrix, then the up matrix)
template <class At, class Sets>
inline void place_hc_sets(std::string& data, const At& at, const Sets& sets) {
    for (size_t i = 0; i < sets.size(); ++i) {
        std::memcpy(&data[at[2 * i].codes], sets[i]->down_codes.data(), sets[i]->down_codes.size());
        std::memcpy(&data[at[2 * i].scales], sets[i]->down_scales.data(), sets[i]->down_scales.size() * 2);
        std::memcpy(&data[at[2 * i + 1].codes], sets[i]->up_codes.data(), sets[i]->up_codes.size());
        std::memcpy(&data[at[2 * i + 1].scales], sets[i]->up_scales.data(), sets[i]->up_scales.size() * 2);
    }
}

// the reference's experts read the device's normed row when ours is the same row to rounding, so a Q8_0 boundary cannot fall otherwise
template <class Ex, class Rows>
inline auto experts_on_device_rows(Ex& ex, const int& step, const Rows& dev_rows) {
    return [&ex, &step, &dev_rows](int layer, const std::vector<float>& xn2, const std::vector<int>& ids) {
        const std::vector<float>& dev_row = dev_rows[(size_t) step][(size_t) layer];
        double d = 0, mx = 1e-30;
        for (size_t i = 0; i < xn2.size(); ++i) { d = std::max(d, (double) std::fabs(xn2[i] - dev_row[i])); mx = std::max(mx, (double) std::fabs(dev_row[i])); }
        return ex.rows(layer, d / mx < 1e-4 ? dev_row : xn2, ids);
    };
}

// the reference's greedy pick `best` of a step's logits and its margin over the runner-up, relative to the largest logit
inline double greedy_margin(const std::vector<double>& lg, int& best) {
    best = 0;
    for (int i = 1; i < VOCAB; ++i)
        if (lg[(size_t) i] > lg[(size_t) best]) best = i;
    int second = best == 0 ? 1 : 0;
    for (int i = 0; i < VOCAB; ++i)
        if (i != best && lg[(size_t) i] > lg[(size_t) second]) second = i;
    double mx = 1e-30;
    for (double v : lg) mx = std::max(mx, std::fabs(v));
    return (lg[(size_t) best] - lg[(size_t) second]) / mx;
}

// The values a row of K or V holds in the int8 cache (the rule of the kv_append op, backend.hpp): per 64 values the scale is the half of max|x| / 127 (at most 65504), the code is
// rint(x / scale) clamped to +-qcap with qcap = min(127, floor(65504 / scale)) (no scale: code 0), and a read gives the half nearest code * scale. `n` is a multiple of 64.
inline void int8_kv_round(const float* x, int n, float* out) {
    for (int g = 0; g < n / 64; ++g) {
        float amax = 0;
        for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(x[g * 64 + i]));
        const float scale = vkt::from_half(vkt::to_half(std::min(amax / 127.0f, 65504.0f)));
        const float qcap = scale > 0.0f ? std::min(127.0f, std::floor(65504.0f / scale)) : 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float code = scale > 0.0f ? std::max(-qcap, std::min(qcap, std::nearbyint(x[g * 64 + i] / scale))) : 0.0f;
            out[g * 64 + i] = half_round(code * scale);
        }
    }
}

inline std::vector<uint16_t> bf_matrix(size_t count, float amp, uint32_t seed) {
    std::vector<uint16_t> v;
    for (float f : vkt::random_floats(count, -amp, amp, seed)) v.push_back(bf16_bits(f));
    return v;
}

// a projection: BF16 rows (the T6f test's form), or int8 rows with an f32 scale a row (the pack's dense_i8 form: value = code * scale)
struct Proj {
    bool i8 = false;
    std::vector<uint16_t> bf;
    std::vector<int8_t> codes;
    std::vector<float> scales;
};
inline Proj make_proj(size_t rows, size_t K, float amp, uint32_t seed, bool i8) {
    Proj p;
    p.i8 = i8;
    if (!i8) {
        p.bf = bf_matrix(rows * K, amp, seed);
        return p;
    }
    std::mt19937 rng(seed);
    p.codes.resize(rows * K);
    for (int8_t& c : p.codes) c = (int8_t) ((int) (rng() % 255) - 127);
    p.scales.resize(rows);
    for (float& sc : p.scales) sc = amp / 127.0f * (0.5f + (float) (rng() % 1000) / 1000.0f);
    return p;
}

struct HcSet {
    std::vector<float> w_norm;
    std::vector<uint8_t> down_codes, up_codes;
    std::vector<uint16_t> down_scales, up_scales, w_inject;   // w_inject empty: the final mixer
    std::vector<uint8_t> down_back, up_back, down_scales_raw, up_scales_raw;   // as the pack reader returned them
};
/// The hyper-connection matrices of a set: the norm's weights, the FP8 codes of the down and up matrices, the BF16 scales of their rows and the injection's matrix.
/// The set is the caller's: the two layer references keep their own sets (each has the fields the pack reader fills).
template <class Set>
inline void make_hc_matrices(Set& h, uint32_t seed, const HcDims& dims, bool inject) {
    std::mt19937 rng(seed);
    h.w_norm = vkt::random_floats((size_t) dims.d(), 0.5f, 1.5f, seed + 1);
    const auto codes = [&](size_t count) {
        std::vector<uint8_t> v(count);
        for (uint8_t& b : v) b = (uint8_t) (((rng() & 1) << 7) | ((rng() % 11) << 3) | (rng() % 8));
        return v;
    };
    const auto scales = [&](size_t rows, int K) {
        std::vector<uint16_t> v(rows);
        for (uint16_t& s : v) s = bf16_bits((0.5f + (float) (rng() % 1000) / 1000.0f) / (4.0f * std::sqrt((float) K)));
        return v;
    };
    h.down_codes = codes((size_t) dims.lr * dims.d());
    h.down_scales = scales(dims.lr, dims.d());
    h.up_codes = codes((size_t) dims.d() * dims.lr);
    h.up_scales = scales(dims.d(), dims.lr);
    if (inject) h.w_inject = bf_matrix((size_t) dims.hc * dims.d(), 0.05f, seed + 3);
}

struct LayerW {
    HcSet hc[2];
    // the delta-net
    std::vector<float> gamma, dt, ssm_a, conv_w;
    Proj wqkv, wz, wout;
    std::vector<uint16_t> wa, wb;
    // the sparse attention
    std::vector<float> q_norm, k_norm, iq_norm, ik_norm;
    Proj wq, wk, wv, wo, wiq, wik;
    // the feed-forward
    Proj wsg, wsu, wsd;
    std::vector<uint16_t> wr, wsgate;
    std::vector<std::vector<uint8_t>> blobs;
};

struct Weights {
    std::vector<LayerW> layer;
    HcSet final_hc;
    std::vector<uint16_t> embed;                 // f16 bits [VOCAB][N]
    std::vector<float> embed_f32;                // when set: the embedding's values as the pack holds them (Q8_0 rows decoded), used instead of `embed`
    std::vector<int> expert_types;               // STQ-Trellis experts: the type of each blob, [layer * E + e]; empty: NVFP4 (40)
    std::vector<int8_t> head_codes;              // [VOCAB][N]
    std::vector<float> head_scales;              // [VOCAB]
    // the n-gram block of layer PLE_LAYER
    std::vector<uint16_t> ple_key, ple_value;
    std::vector<float> ple_gk, ple_gq, ple_gc, ple_conv;
    std::vector<uint16_t> ple_conv_h;
};

template <class MakeBlob>
Weights make_weights(MakeBlob make_blob, bool i8 = false) {
    Weights w;
    const float a = 2.0f / std::sqrt((float) N);
    for (int l = 0; l < LAYERS; ++l) {
        LayerW x;
        const uint32_t s = 1000 + 100 * (uint32_t) l;
        make_hc_matrices(x.hc[0], s + 1, kHcDims, true);
        make_hc_matrices(x.hc[1], s + 2, kHcDims, true);        if (!is_qsa(l)) {
            x.gamma = vkt::random_floats(S, 0.5f, 1.5f, s + 5);
            x.dt = vkt::random_floats(HV, -1.0f, 1.0f, s + 6);
            x.ssm_a = vkt::random_floats(HV, -1.0f, -0.2f, s + 7);
            x.conv_w = vkt::random_floats((size_t) C * 4, -0.6f, 0.6f, s + 8);
            x.wqkv = make_proj((size_t) C, N, a, s + 9, i8);
            x.wz = make_proj((size_t) VD, N, a, s + 10, i8);
            x.wa = bf_matrix((size_t) HV * N, a, s + 11);
            x.wb = bf_matrix((size_t) HV * N, a, s + 12);
            x.wout = make_proj((size_t) N, VD, 1.0f / std::sqrt((float) VD), s + 13, i8);
        } else {
            x.q_norm = vkt::random_floats(HD, 0.5f, 1.5f, s + 14);
            x.k_norm = vkt::random_floats(HD, 0.5f, 1.5f, s + 15);
            x.iq_norm = vkt::random_floats(IDX, 0.5f, 1.5f, s + 16);
            x.ik_norm = vkt::random_floats(IDX, 0.5f, 1.5f, s + 17);
            x.wq = make_proj((size_t) NH * 2 * HD, N, a, s + 18, i8);
            x.wk = make_proj((size_t) NKV * HD, N, a, s + 19, i8);
            x.wv = make_proj((size_t) NKV * HD, N, a, s + 20, i8);
            x.wo = make_proj((size_t) N, NH * HD, 4.0f / std::sqrt((float) (NH * HD)), s + 21, i8);
            x.wiq = make_proj((size_t) INH * IDX, N, a, s + 22, i8);
            x.wik = make_proj((size_t) IDX, N, a, s + 23, i8);
        }
        x.wr = bf_matrix((size_t) E * N, 2.0f / std::sqrt((float) N), s + 24);
        x.wsg = make_proj((size_t) FF, N, 2.0f * a, s + 25, i8);
        x.wsu = make_proj((size_t) FF, N, 2.0f * a, s + 26, i8);
        x.wsd = make_proj((size_t) N, FF, 3.0f / std::sqrt((float) FF), s + 27, i8);
        x.wsgate = bf_matrix(N, a, s + 28);
        for (int e = 0; e < E; ++e) x.blobs.push_back(make_blob(s * 8 + (uint32_t) e));
        w.layer.push_back(std::move(x));
    }
    make_hc_matrices(w.final_hc, 77, kHcDims, false);
    {
        const std::vector<float> e = vkt::random_floats((size_t) VOCAB * N, -1.0f, 1.0f, 79);
        for (float f : e) w.embed.push_back(vkt::to_half(f));
        // the head: int8 rows with one f32 scale a row (amax / 127 of a random row)
        const std::vector<float> h = vkt::random_floats((size_t) VOCAB * N, -1.0f, 1.0f, 80);
        for (int r = 0; r < VOCAB; ++r) {
            float amax = 0;
            for (int i = 0; i < N; ++i) amax = std::max(amax, std::fabs(h[(size_t) r * N + i]));
            const float scale = amax / 127.0f;
            w.head_scales.push_back(scale * 0.05f);   // logits of order one
            for (int i = 0; i < N; ++i) w.head_codes.push_back((int8_t) std::max(-127, std::min(127, (int) std::nearbyint(h[(size_t) r * N + i] / scale))));
        }
    }
    w.ple_key = bf_matrix((size_t) D * N, 1.0f / std::sqrt((float) N), 90);
    w.ple_value = bf_matrix((size_t) N * N, 1.0f / std::sqrt((float) N), 91);
    w.ple_gk = vkt::random_floats(D, 0.5f, 1.5f, 92);
    w.ple_gq = vkt::random_floats(D, 0.5f, 1.5f, 93);
    w.ple_gc = vkt::random_floats(D, 0.5f, 1.5f, 94);
    w.ple_conv = vkt::random_floats((size_t) D * 4, -0.6f, 0.6f, 95);
    for (float& f : w.ple_conv) { w.ple_conv_h.push_back(vkt::to_half(f)); f = vkt::from_half(w.ple_conv_h.back()); }
    return w;
}

// ----------------------------------------------------------------------------------------------------------------------------- reference

inline std::vector<double> bf_matvec(const std::vector<uint16_t>& w, const std::vector<double>& x, int rows, int K);

inline std::vector<double> rms_ref(const std::vector<double>& x, const float* w) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double rs = 1.0 / std::sqrt(ss / (double) x.size() + (double) EPS);
    std::vector<double> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * rs * (double) w[i];
    return out;
}
inline std::vector<double> bf_matvec(const std::vector<uint16_t>& w, const std::vector<double>& x, int rows, int K) {
    std::vector<double> y((size_t) rows, 0.0);
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < K; ++k) y[(size_t) r] += (double) bf16_value(w[(size_t) r * K + k]) * x[(size_t) k];
    return y;
}

inline std::vector<double> proj_matvec(const Proj& p, const std::vector<double>& x, int rows, int K) {
    if (!p.i8) return bf_matvec(p.bf, x, rows, K);
    std::vector<double> y((size_t) rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double acc = 0;
        for (int k = 0; k < K; ++k) acc += (double) p.codes[(size_t) r * K + k] * x[(size_t) k];
        y[(size_t) r] = acc * (double) p.scales[(size_t) r];
    }
    return y;
}

/// The hyper-connection read: the normed rows of the streams, the rank's rows and the mixed rows. `inject` gets the injection's rows when it is not null.
/// The set is the caller's: the two layer references keep their own sets (each has the fields the pack reader fills).
template <class Set>
inline void hc_read_ref(const std::vector<double>& R, const Set& h, const HcDims& dims, std::vector<double>& mixed, std::vector<double>* inject) {
    const int n = dims.n, hc = dims.hc, d = dims.d(), lr = dims.lr;
    std::vector<double> xn((size_t) d);
    for (int s = 0; s < hc; ++s) {
        const double rs = vkt::rms_inverse(&R[(size_t) s * n], n, dims.eps);
        for (int i = 0; i < n; ++i) xn[(size_t) s * n + i] = R[(size_t) s * n + i] * rs * h.w_norm[(size_t) s * n + i];
    }
    std::vector<double> lo((size_t) lr);
    for (int k = 0; k < lr; ++k) {
        double dot = 0;
        for (int i = 0; i < d; ++i) dot += e4m3_ref(h.down_codes[(size_t) k * d + i]) * xn[(size_t) i];
        lo[(size_t) k] = silu(dot * (double) bf16_value(h.down_scales[(size_t) k]) / hc);
    }
    mixed.assign((size_t) n, 0.0);
    for (int s = 0; s < hc; ++s)
        for (int i = 0; i < n; ++i) {
            const size_t row = (size_t) s * n + i;
            double dot = 0;
            for (int k = 0; k < lr; ++k) dot += e4m3_ref(h.up_codes[row * lr + k]) * lo[(size_t) k];
            mixed[(size_t) i] += xn[row] * sigmoid(dot * (double) bf16_value(h.up_scales[row]));
        }
    for (double& v : mixed) v /= hc;
    if (inject != nullptr && !h.w_inject.empty()) {
        inject->assign((size_t) hc, 0.0);
        for (int s = 0; s < hc; ++s)
            for (int i = 0; i < d; ++i) (*inject)[(size_t) s] += (double) bf16_value(h.w_inject[(size_t) s * d + i]) * xn[(size_t) i];
    }
}
/// The hyper-connection write: the block's rows, weighted by each stream's gate.
inline void hc_write_ref(std::vector<double>& R, const std::vector<double>& block, const std::vector<double>& inject, const HcDims& dims) {
    for (int s = 0; s < dims.hc; ++s) {
        const double w = 2.0 * sigmoid(inject[(size_t) s] / dims.hc);
        for (int i = 0; i < dims.n; ++i) R[(size_t) s * dims.n + i] += block[(size_t) i] * w;
    }
}

// the rotation of the first NROT channels of a head by the table's row (neox pairs (i, i + NROT / 2)), in double
inline void rotate_ref(double* x, const std::vector<float>& table, int pos) {
    for (int i = 0; i < NROT / 2; ++i) {
        const double c = table[(size_t) pos * NROT + i], s = table[(size_t) pos * NROT + NROT / 2 + i];
        const double a = x[i], b = x[i + NROT / 2];
        x[i] = a * c - b * s;
        x[i + NROT / 2] = a * s + b * c;
    }
}

struct GdnRef {
    std::vector<double> state = std::vector<double>((size_t) S * HV * S, 0.0), hist = std::vector<double>((size_t) C * 3, 0.0);
};
struct QsaRef {
    std::vector<std::vector<double>> K, V;      // per cell [NKV][HD], as the f16 cache holds them
    std::vector<std::vector<double>> raw;       // per cell, the indexer's raw key rounded through f16
    std::vector<std::vector<double>> pooled;    // per completed block
    std::vector<double> dead;
};
struct PleRef {
    std::vector<double> hist = std::vector<double>((size_t) D * 9, 0.0);   // [channel][row], oldest first
};

struct RefModel {
    const Weights* w = nullptr;
    const std::vector<float>* rope = nullptr;   // the position table, n_rot 16
    std::vector<GdnRef> gdn;
    std::vector<QsaRef> qsa;
    PleRef ple;
    bool kv_int8 = false;      // the K and V caches are int8 codes with an f16 scale per 64 values (the engine's int8 rule), not f16 halves
    bool select_all = false;   // falsifier: the sparse layer attends every cell
    bool skip_ple = false;     // falsifier: no n-gram block
    // the experts: the routed rows of layer `layer` for the normed row `xn2` and the ids, [TOP][N]
    std::function<std::vector<float>(int layer, const std::vector<float>& xn2, const std::vector<int>& ids)> experts;
    // what the layers left behind, for the test to look at
    std::vector<std::vector<double>> after_layer;   // the stack after each layer of the last token
    std::vector<int32_t> last_ids;                  // the sparse layer's selected cells of the last token
    std::vector<double> last_head_in;               // the final normed row
    RefModel(const Weights& weights, const std::vector<float>& table) : w(&weights), rope(&table), gdn(LAYERS), qsa(LAYERS) {}
};

/// The delta-net half's weights: the norm's, the two gates' and the convolution's.
struct GdnWeights {
    const std::vector<float>& gamma;
    const std::vector<float>& dt;
    const std::vector<float>& ssm_a;
    const std::vector<float>& conv_w;
};
/// The delta-net half's projections: the qkv rows, the z rows and the two gates' rows.
struct GdnProjections {
    const std::vector<double>& qkv;
    const std::vector<double>& z;
    const std::vector<double>& a;
    const std::vector<double>& b;
};
/// The delta-net half of a layer: the gates, the conv, the recurrence and its closing norm. The out projection is the caller's (its matrix's form differs).
template <class State>
inline std::vector<double> gdn_half_ref(const GdnProjections& p, const GdnWeights& w, State& st, const GdnDims& dims) {
    const int S = dims.S, HV = dims.HV, HK = dims.HK, C = (2 * HK + HV) * S;
    std::vector<double> gate((size_t) HV), beta((size_t) HV);
    for (int j = 0; j < HV; ++j) {
        const double v = p.a[(size_t) j] + (double) w.dt[(size_t) j];
        gate[(size_t) j] = (v > 20.0 ? v : std::log1p(std::exp(v))) * (double) w.ssm_a[(size_t) j];
        beta[(size_t) j] = sigmoid(p.b[(size_t) j]);
    }
    // the conv over [history | this column], SiLU on every channel, L2 on the q and k heads; the history moves one column on
    std::vector<double> h((size_t) C);
    for (int c = 0; c < C; ++c) {
        double acc = 0;
        for (int i = 0; i < 4; ++i) acc += (i < 3 ? st.hist[(size_t) c * 3 + i] : p.qkv[(size_t) c]) * (double) w.conv_w[(size_t) c * 4 + i];
        h[(size_t) c] = silu(acc);
    }
    for (int c = 0; c < C; ++c) {
        st.hist[(size_t) c * 3 + 0] = st.hist[(size_t) c * 3 + 1];
        st.hist[(size_t) c * 3 + 1] = st.hist[(size_t) c * 3 + 2];
        st.hist[(size_t) c * 3 + 2] = p.qkv[(size_t) c];
    }
    for (int g = 0; g < 2 * HK; ++g) {
        double ss = 0;
        for (int i = 0; i < S; ++i) ss += h[(size_t) g * S + i] * h[(size_t) g * S + i];
        const double inv = 1.0 / std::sqrt(ss + (double) dims.eps);
        for (int i = 0; i < S; ++i) h[(size_t) g * S + i] *= inv;
    }
    return gdn_heads_ref(h, gate, beta, p.z, w.gamma, st.state, dims);
}

inline std::vector<double> gdn_half(RefModel& m, int l, const std::vector<double>& mixed) {
    const LayerW& x = m.w->layer[(size_t) l];
    GdnRef& st = m.gdn[(size_t) l];
    const std::vector<double>& xn = mixed;   // the read's output goes straight into the block (no further norm)
    const std::vector<double> qkv = proj_matvec(x.wqkv, xn, C, N), z = proj_matvec(x.wz, xn, VD, N);
    const std::vector<double> a = bf_matvec(x.wa, xn, HV, N), b = bf_matvec(x.wb, xn, HV, N);
    const GdnProjections p{qkv, z, a, b};
    const GdnWeights w{x.gamma, x.dt, x.ssm_a, x.conv_w};
    const std::vector<double> y = gdn_half_ref(p, w, st, GdnDims{S, HV, HK, EPS});
    return proj_matvec(x.wout, y, N, VD);
}

// the cells the sparse layer selects, by the engine's rule (qsa_select.hpp:8-14): the blocks with the largest scores, ties to the lowest index, each block
// counting its cells; the boundary block gives its lowest cells; ascending
inline std::vector<int32_t> select_ref(const std::vector<double>& block_score, int n_kv) {
    std::vector<int32_t> ids;
    const int width = std::min(n_kv, WIDTH);
    if (n_kv <= width) {
        for (int c = 0; c < n_kv; ++c) ids.push_back(c);
        return ids;
    }
    const int n_blocks = (n_kv + IBLK - 1) / IBLK;
    std::vector<int> order((size_t) n_blocks);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return block_score[(size_t) a] > block_score[(size_t) b]; });
    int taken = 0;
    for (int b : order) {
        const int cells = std::min(IBLK, n_kv - b * IBLK);
        const int use = std::min(cells, width - taken);
        for (int i = 0; i < use; ++i) ids.push_back(b * IBLK + i);
        taken += use;
        if (taken >= width) break;
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

// the hyper-connection matrices of every half of every layer and then the final mixer (named `final_down` and `final_up`): the entries of the pack's list (down, then up, of each
// set) and the sets in the same order
template <class List, class SetPtrs>
inline void hc_matrix_list(const Weights& w, const char* final_down, const char* final_up, List& list, SetPtrs& sets) {
    for (int l = 0; l < LAYERS; ++l)
        for (int half = 0; half < 2; ++half) {
            const std::string pre = "blk." + std::to_string(l) + (half ? ".hc_ffn_" : ".hc_attn_");
            list.push_back({pre + "down.weight", (uint64_t) LR, (uint64_t) D});
            list.push_back({pre + "up.weight", (uint64_t) D, (uint64_t) LR});
            sets.push_back(&w.layer[(size_t) l].hc[half]);
        }
    list.push_back({final_down, (uint64_t) LR, (uint64_t) D});
    list.push_back({final_up, (uint64_t) D, (uint64_t) LR});
    sets.push_back(&w.final_hc);
}

// head h of the projected K: normed, then rotated for position pos
inline std::vector<double> k_head_ref(const LayerW& x, const std::vector<double>& kcur, int h, const std::vector<float>& rope, int pos) {
    const std::vector<double> head(kcur.begin() + h * HD, kcur.begin() + (h + 1) * HD);
    std::vector<double> kn = rms_ref(head, x.k_norm.data());
    rotate_ref(kn.data(), rope, pos);
    return kn;
}

// K and V of the new cell as the cache holds them: half-rounded, or the int8 rule's value of the float K and V
inline void qsa_kv_cells(const RefModel& m, const LayerW& x, int pos, const std::vector<double>& xn, std::vector<double>& kc, std::vector<double>& vc) {
    const std::vector<float>& rope = *m.rope;
    std::vector<double> kcur = proj_matvec(x.wk, xn, NKV * HD, N), vcur = proj_matvec(x.wv, xn, NKV * HD, N);
    kc.assign((size_t) NKV * HD, 0.0);
    vc.assign((size_t) NKV * HD, 0.0);
    for (int h = 0; h < NKV; ++h) {
        const std::vector<double> kn = k_head_ref(x, kcur, h, rope, pos);
        for (int d = 0; d < HD; ++d) {
            kc[(size_t) h * HD + d] = (double) half_round((float) kn[(size_t) d]);
            vc[(size_t) h * HD + d] = (double) half_round((float) vcur[(size_t) h * HD + d]);
        }
    }
    if (m.kv_int8) {   // the cache holds codes and scales: what a read gives is the int8 rule's value of the float K and V the device made
        std::vector<float> kf((size_t) NKV * HD), vf((size_t) NKV * HD), ko(kf.size()), vo(vf.size());
        for (int h = 0; h < NKV; ++h) {
            const std::vector<double> kn = k_head_ref(x, kcur, h, rope, pos);
            for (int d = 0; d < HD; ++d) {
                kf[(size_t) h * HD + d] = (float) kn[(size_t) d];
                vf[(size_t) h * HD + d] = (float) vcur[(size_t) h * HD + d];
            }
        }
        int8_kv_round(kf.data(), NKV * HD, ko.data());
        int8_kv_round(vf.data(), NKV * HD, vo.data());
        for (size_t i = 0; i < kc.size(); ++i) { kc[i] = (double) ko[i]; vc[i] = (double) vo[i]; }
    }
}

// the pooled keys: a block completes with its last cell; the spare ("dead") key is cell 0's key normed and rotated by row 0
inline void qsa_pool_keys(QsaRef& st, const LayerW& x, const std::vector<float>& rope, int pos, const std::vector<double>& raw) {
    if (pos == 0) {
        std::vector<double> dead = rms_ref(raw, x.ik_norm.data());
        rotate_ref(dead.data(), rope, 0);
        st.dead = dead;
    }
    if ((pos + 1) % IBLK == 0) {
        const int b = pos / IBLK;
        std::vector<double> mean((size_t) IDX, 0.0);
        for (int j = 0; j < IBLK; ++j)
            for (int d = 0; d < IDX; ++d) mean[(size_t) d] += st.raw[(size_t) (b * IBLK + j)][(size_t) d];
        for (double& v : mean) v /= IBLK;
        std::vector<double> key = rms_ref(mean, x.ik_norm.data());
        rotate_ref(key.data(), rope, b * IBLK);
        st.pooled.push_back(key);
    }
}

// the query heads (normed and rotated) and, returned, the full projection whose second half is the gate
inline std::vector<double> qsa_query(const LayerW& x, const std::vector<float>& rope, int pos, const std::vector<double>& xn, std::vector<double>& q) {
    std::vector<double> qfull = proj_matvec(x.wq, xn, NH * 2 * HD, N);
    q.assign((size_t) NH * HD, 0.0);
    for (int h = 0; h < NH; ++h) {
        const std::vector<double> head(qfull.begin() + h * 2 * HD, qfull.begin() + h * 2 * HD + HD);
        std::vector<double> qn = rms_ref(head, x.q_norm.data());
        rotate_ref(qn.data(), rope, pos);
        for (int d = 0; d < HD; ++d) q[(size_t) h * HD + d] = qn[(size_t) d];
    }
    return qfull;
}

// the indexer's query, and the score of every block of the cache
inline std::vector<double> qsa_block_scores(const QsaRef& st, const LayerW& x, const std::vector<float>& rope, int pos, const std::vector<double>& xn) {
    const std::vector<double> qi_raw = proj_matvec(x.wiq, xn, INH * IDX, N);
    std::vector<double> qi((size_t) INH * IDX);
    for (int h = 0; h < INH; ++h) {
        const std::vector<double> head(qi_raw.begin() + h * IDX, qi_raw.begin() + (h + 1) * IDX);
        std::vector<double> qn = rms_ref(head, x.iq_norm.data());
        rotate_ref(qn.data(), rope, pos);
        for (int d = 0; d < IDX; ++d) qi[(size_t) h * IDX + d] = qn[(size_t) d];
    }
    const int n_kv = pos + 1, n_bid = n_kv / IBLK;
    std::vector<double> score((size_t) ((n_kv + IBLK - 1) / IBLK), 0.0);
    for (size_t b = 0; b < score.size(); ++b) {
        const std::vector<double>& key = (int) b < n_bid ? st.pooled[b] : st.dead;
        double s = 0;
        for (int h = 0; h < INH; ++h) {
            double dot = 0;
            for (int d = 0; d < IDX; ++d) dot += key[(size_t) d] * qi[(size_t) h * IDX + d];
            s += std::max(dot, 0.0);
        }
        score[b] = s + ((int) b >= n_bid ? 1e9 : 0.0);   // the incomplete tail block always wins
    }
    return score;
}

// attention over the selected cells, the gate, the output projection's input
inline std::vector<double> qsa_attend(const QsaRef& st, const std::vector<double>& q, const std::vector<double>& qfull, const std::vector<int32_t>& ids) {
    std::vector<double> attn((size_t) NH * HD, 0.0);
    for (int h = 0; h < NH; ++h) {
        const int kv = h / G;
        std::vector<double> sc(ids.size());
        double mx = -1e300;
        for (size_t j = 0; j < ids.size(); ++j) {
            double dot = 0;
            for (int d = 0; d < HD; ++d) dot += q[(size_t) h * HD + d] * st.K[(size_t) ids[j]][(size_t) kv * HD + d];
            sc[j] = dot * 0.125;
            mx = std::max(mx, sc[j]);
        }
        double l = 0;
        for (double& v : sc) { v = std::exp(v - mx); l += v; }
        for (size_t j = 0; j < ids.size(); ++j)
            for (int d = 0; d < HD; ++d) attn[(size_t) h * HD + d] += sc[j] / l * st.V[(size_t) ids[j]][(size_t) kv * HD + d];
        for (int d = 0; d < HD; ++d) attn[(size_t) h * HD + d] *= sigmoid(qfull[(size_t) h * 2 * HD + HD + d]);   // the SECOND half is the gate
    }
    return attn;
}

inline std::vector<double> qsa_half(RefModel& m, int l, int pos, const std::vector<double>& mixed) {
    const LayerW& x = m.w->layer[(size_t) l];
    QsaRef& st = m.qsa[(size_t) l];
    const std::vector<float>& rope = *m.rope;
    const std::vector<double>& xn = mixed;   // the read's output goes straight into the block (no further norm)
    // the indexer's raw key, rounded through f16 (the tail holds half-rounded values)
    std::vector<double> raw = proj_matvec(x.wik, xn, IDX, N);
    for (double& v : raw) v = (double) half_round((float) v);
    st.raw.push_back(raw);
    std::vector<double> kc, vc;
    qsa_kv_cells(m, x, pos, xn, kc, vc);
    st.K.push_back(kc);
    st.V.push_back(vc);
    qsa_pool_keys(st, x, rope, pos, raw);
    std::vector<double> q;
    const std::vector<double> qfull = qsa_query(x, rope, pos, xn, q);
    const int n_kv = pos + 1;
    const std::vector<double> score = qsa_block_scores(st, x, rope, pos, xn);
    std::vector<int32_t> ids = select_ref(score, n_kv);
    if (m.select_all) {
        ids.resize((size_t) n_kv);
        std::iota(ids.begin(), ids.end(), 0);
    }
    m.last_ids = ids;
    return proj_matvec(x.wo, qsa_attend(st, q, qfull, ids), N, NH * HD);
}

/// The router of a mixture-of-experts layer: the experts it takes and their share of the kept probability.
struct Route {
    std::vector<int> ids;         ///< the experts, the largest logit first
    std::vector<double> weights;  ///< their share of the kept probability
};
/// The smallest the kept probability is (2^-14): the layer's weights stay finite when the router is sure of one expert.
inline constexpr double kKeptFloor = 6.103515625e-05;
/// The router: the `top` experts of the logits and their weights.
inline Route route_ref(const std::vector<double>& logits, int top) {
    Route r;
    const size_t n = logits.size();
    double mx = -1e300;
    for (double v : logits) mx = std::max(mx, v);
    std::vector<double> p(n);
    double sum = 0;
    for (size_t e = 0; e < n; ++e) { p[e] = std::exp(logits[e] - mx); sum += p[e]; }
    for (double& v : p) v /= sum;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    r.ids.assign(order.begin(), order.begin() + top);
    double kept = 0;
    for (int id : r.ids) kept += p[(size_t) id];
    kept = std::max(kept, kKeptFloor);
    for (int id : r.ids) r.weights.push_back(p[(size_t) id] / kept);
    return r;
}
/// The routed experts' rows, weighted by the router's weights, added to the block.
inline void add_routed_experts(const std::vector<double>& weights, const std::vector<float>& rows, int n, std::vector<double>& block) {
    for (size_t j = 0; j < weights.size(); ++j)
        for (int d = 0; d < n; ++d) block[(size_t) d] += weights[j] * (double) rows[j * (size_t) n + d];
}
/// The shared expert: silu(gate x) * up x, the down projection, added to the block times the gate.
template <class Down>
inline void add_shared_expert(const std::vector<double>& gate_rows, const std::vector<double>& up_rows, const Down& down, int rows, int K, double gate,
                              std::vector<double>& block) {
    std::vector<double> hs((size_t) gate_rows.size());
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = silu(gate_rows[i]) * up_rows[i];
    const std::vector<double> sh = down(hs, rows, K);
    for (int d = 0; d < rows; ++d) block[(size_t) d] += sh[(size_t) d] * gate;
}

inline std::vector<double> moe_half(RefModel& m, int l, const std::vector<double>& mixed, std::vector<float>* xn2_out) {
    const LayerW& x = m.w->layer[(size_t) l];
    const std::vector<double>& xn2 = mixed;   // the read's output goes straight into the router and the experts (no further norm)
    const std::vector<double> logits = bf_matvec(x.wr, xn2, E, N);
    const Route route = route_ref(logits, TOP);
    std::vector<float> xf(xn2.begin(), xn2.end());
    if (xn2_out) *xn2_out = xf;
    const std::vector<float> rows = m.experts(l, xf, route.ids);
    std::vector<double> block((size_t) N, 0.0);
    add_routed_experts(route.weights, rows, N, block);
    const std::vector<double> g1 = proj_matvec(x.wsg, xn2, FF, N), u1 = proj_matvec(x.wsu, xn2, FF, N);
    add_shared_expert(g1, u1, [&](const std::vector<double>& v, int rows, int K) { return proj_matvec(x.wsd, v, rows, K); }, N, FF,
                      sigmoid(bf_matvec(x.wsgate, xn2, 1, N)[0]), block);
    return block;
}

// the n-gram block on the stack (in place), with its history; `emb` the sixteen decoded rows
inline void ple_block_ref(RefModel& m, const std::vector<float>& emb, std::vector<double>& R) {
    const Weights& w = *m.w;
    std::vector<double> key(D, 0.0), value(N, 0.0);
    for (int o = 0; o < D; ++o)
        for (int i = 0; i < N; ++i) key[(size_t) o] += (double) bf16_value(w.ple_key[(size_t) o * N + i]) * emb[(size_t) i];
    for (int o = 0; o < N; ++o)
        for (int i = 0; i < N; ++i) value[(size_t) o] += (double) bf16_value(w.ple_value[(size_t) o * N + i]) * emb[(size_t) i];
    const auto grouped = [&](const std::vector<double>& v, const std::vector<float>& gamma) { return reftest::grouped_rms(v, gamma, HC, N); };
    const std::vector<double> nk = grouped(key, w.ple_gk), nq = grouped(R, w.ple_gq);
    std::vector<double> gate(HC), gated((size_t) D);
    for (int g = 0; g < HC; ++g) {
        gate[(size_t) g] = sigmoid(reftest::signed_sqrt(reftest::scaled_dot(nk, nq, g, N)));
        for (int d = 0; d < N; ++d) gated[(size_t) g * N + d] = value[(size_t) d] * gate[(size_t) g];
    }
    const std::vector<double> normalized = grouped(gated, w.ple_gc);
    PleRef& st = m.ple;
    for (int ch = 0; ch < D; ++ch) {
        double sum = 0;
        for (int k = 0; k < 4; ++k) sum += (k == 3 ? normalized[(size_t) ch] : st.hist[(size_t) ch * 9 + 3 * k]) * (double) w.ple_conv[(size_t) ch * 4 + k];
        R[(size_t) ch] = R[(size_t) ch] + (gated[(size_t) ch] + silu(sum));
    }
    for (int ch = 0; ch < D; ++ch) {
        for (int r = 0; r < 8; ++r) st.hist[(size_t) ch * 9 + r] = st.hist[(size_t) ch * 9 + r + 1];
        st.hist[(size_t) ch * 9 + 8] = normalized[(size_t) ch];
    }
}

// one token through the model: the logits. `emb16` the n-gram rows of the token, `xn2s` the device's normed rows the experts read (one per layer)
inline std::vector<double> forward_ref(RefModel& m, int token, int pos, const std::vector<float>& emb16, std::vector<std::vector<float>>* xn2s,
                                       const std::vector<float>* dev_head_in = nullptr) {
    const Weights& w = *m.w;
    std::vector<double> R((size_t) D);
    for (int s = 0; s < HC; ++s)
        for (int d = 0; d < N; ++d) R[(size_t) s * N + d] = w.embed_f32.empty() ? (double) vkt::from_half(w.embed[(size_t) token * N + d]) : (double) w.embed_f32[(size_t) token * N + d];   // the embedding on every stream
    m.after_layer.clear();
    for (int l = 0; l < LAYERS; ++l) {
        if (l == PLE_LAYER && !m.skip_ple) ple_block_ref(m, emb16, R);
        const LayerW& x = w.layer[(size_t) l];
        std::vector<double> mixed, inj0, inj1;
        hc_read_ref(R, x.hc[0], kHcDims, mixed, &inj0);
        const std::vector<double> block = is_qsa(l) ? qsa_half(m, l, pos, mixed) : gdn_half(m, l, mixed);
        hc_write_ref(R, block, inj0, kHcDims);
        hc_read_ref(R, x.hc[1], kHcDims, mixed, &inj1);
        std::vector<float> xn2;
        const std::vector<double> ffn = moe_half(m, l, mixed, &xn2);
        if (xn2s) xn2s->push_back(xn2);
        hc_write_ref(R, ffn, inj1, kHcDims);
        m.after_layer.push_back(R);
    }
    std::vector<double> mixed;
    hc_read_ref(R, w.final_hc, kHcDims, mixed, nullptr);
    std::vector<double> xn = mixed;   // the head reads the final mixer's output directly
    m.last_head_in = xn;
    // the head rounds its input to int8: a value on a rounding boundary can fall either way between f32 and double, so the head reads the device's row
    if (dev_head_in != nullptr)
        for (int i = 0; i < N; ++i) xn[(size_t) i] = (double) (*dev_head_in)[(size_t) i];
    // the W8A8 head: the row rounded to int8 with one scale, an exact integer dot, two f32 products (the op's contract)
    float amax = 0;
    for (double v : xn) amax = std::max(amax, std::fabs((float) v));
    const float s = amax / 127.0f;
    std::vector<double> logits((size_t) VOCAB);
    for (int r = 0; r < VOCAB; ++r) {
        long long dot = 0;
        for (int i = 0; i < N; ++i) {
            const int q = std::max(-127, std::min(127, (int) std::nearbyint((float) xn[(size_t) i] / s)));
            dot += (long long) q * w.head_codes[(size_t) r * N + i];
        }
        logits[(size_t) r] = (double) ((float) dot * s) * (double) w.head_scales[(size_t) r];
    }
    return logits;
}

}  // namespace tiny

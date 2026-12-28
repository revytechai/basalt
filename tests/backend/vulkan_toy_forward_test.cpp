// tests/backend/vulkan_toy_forward_test.cpp - a two-layer decoder forward through the op table alone, against a host
// reference in double.
//
// The model is synthetic: n_embd 256, 4 heads of 64, n_ff 512, vocab 1024, up to 8 positions, seeded random f16 weights
// (rounded to half, so the reference multiplies what the device reads), f32 activations. The forward uses only the eight ops
// and the buffer calls of the neutral Device: rms_norm_rows, matmul (the attention over the positions is matmul, scale and
// add of a causal mask, softmax_rows, matmul), silu and mul for the gated feed-forward, add for the residuals. Left out and
// said so: RoPE, a KV cache (every step recomputes the whole prefix), the embedding gather and the argmax (both on the host),
// quantised weights (all of that is the second model below). Eight greedy decode steps are driven by the reference's own argmax; at each the device's logits must be
// within kToyLogitsRelTol of the reference (measured against the largest logit of the row) and name the same token.
#include "vulkan_q8.hpp"
#include "vulkan_test_util.hpp"
#include "ops_account.hpp"

#include "basalt/backend/rope_table.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kToyLogitsRelTol = 5e-3;
static constexpr int kLayers = 2, kEmbd = 256, kHeads = 4, kHeadDim = 64, kFf = 512, kVocab = 1024, kSteps = 8;
static constexpr int kStartToken = 3;
static constexpr float kEps = 1e-6f;
static constexpr float kMaskedOut = -1.0e9f;   // added to the scores of positions after the query
static constexpr uint32_t kSeed = 4242;
static constexpr float kWeightGain = 1.7f;     // uniform in +-gain/sqrt(fan_in): keeps the activations near one
static constexpr float kEmbedRange = 0.1f;     // small next to the layers' output, so the context, not the last token, picks the next one

struct Layer {
    std::vector<float> wq, wk, wv, wo, gate, up, down, attn_norm, ffn_norm;   // wq/wk/wv/gate/up/down: [out][in]; wo: [head][embd][head_dim]
    Span s_wq, s_wk, s_wv, s_wo, s_gate, s_up, s_down, s_attn_norm, s_ffn_norm;
};
struct Model {
    Layer layer[kLayers];
    std::vector<float> embed, final_norm;   // embed: [vocab][embd], also the output projection
    Span s_embed, s_final_norm;
};

static std::vector<float> weights(size_t n, int fan_in, uint32_t seed) {
    const float a = kWeightGain / std::sqrt((float) fan_in);
    return random_floats(n, -a, a, seed);
}

static bool build(Device& d, Model& m) {
    bool ok = true;
    uint32_t seed = kSeed;
    auto half_span = [&](std::vector<float>& v) { bool o = false; Span s = upload_halves(d, v, &o); ok = ok && o; return s; };
    auto f32_span = [&](const std::vector<float>& v) { bool o = false; Span s = upload_floats(d, v, &o); ok = ok && o; return s; };
    for (Layer& l : m.layer) {
        l.wq = weights((size_t) kEmbd * kEmbd, kEmbd, ++seed); l.s_wq = half_span(l.wq);
        l.wk = weights((size_t) kEmbd * kEmbd, kEmbd, ++seed); l.s_wk = half_span(l.wk);
        l.wv = weights((size_t) kEmbd * kEmbd, kEmbd, ++seed); l.s_wv = half_span(l.wv);
        l.wo = weights((size_t) kEmbd * kEmbd, kEmbd, ++seed); l.s_wo = half_span(l.wo);
        l.gate = weights((size_t) kFf * kEmbd, kEmbd, ++seed); l.s_gate = half_span(l.gate);
        l.up = weights((size_t) kFf * kEmbd, kEmbd, ++seed); l.s_up = half_span(l.up);
        l.down = weights((size_t) kEmbd * kFf, kFf, ++seed); l.s_down = half_span(l.down);
        l.attn_norm = random_floats(kEmbd, 0.8f, 1.2f, ++seed); l.s_attn_norm = f32_span(l.attn_norm);
        l.ffn_norm = random_floats(kEmbd, 0.8f, 1.2f, ++seed); l.s_ffn_norm = f32_span(l.ffn_norm);
    }
    m.embed = random_floats((size_t) kVocab * kEmbd, -kEmbedRange, kEmbedRange, ++seed);
    m.s_embed = half_span(m.embed);
    m.final_norm = random_floats(kEmbd, 0.8f, 1.2f, ++seed);
    m.s_final_norm = f32_span(m.final_norm);
    return ok;
}

// ---- the device forward ----

struct Run {
    Device& d;
    std::vector<Buffer> temps;
    bool ok = true;
    explicit Run(Device& dev) : d(dev) {}
    ~Run() { for (Buffer& b : temps) d.free(b); }
    Span temp(size_t n) {   // an f32 scratch of n elements
        Span s = upload_floats(d, std::vector<float>(n, 0.0f), &ok);
        temps.push_back(s.buf);
        return s;
    }
    Span temp_from(const std::vector<float>& v) {
        Span s = upload_floats(d, v, &ok);
        temps.push_back(s.buf);
        return s;
    }
    void check(const Outcome& o, const char* what) {
        if (!o.ok) { std::printf("FAIL: %s: %s\n", what, o.why.c_str()); ok = false; ++g_fail; }
    }
};

static Span slice(Span s, size_t offset, size_t count) { s.offset += offset; s.count = count; return s; }

static std::vector<float> device_logits(VulkanDevice& dev, const Model& m, const std::vector<int>& tokens) {
    Run r(dev);
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    const int T = (int) tokens.size();
    std::vector<float> x0((size_t) T * kEmbd);
    for (int i = 0; i < T; ++i) std::copy_n(&m.embed[(size_t) tokens[i] * kEmbd], kEmbd, &x0[(size_t) i * kEmbd]);
    std::vector<float> mask((size_t) T * T, 0.0f);
    for (int i = 0; i < T; ++i)
        for (int j = i + 1; j < T; ++j) mask[(size_t) i * T + j] = kMaskedOut;
    Span x = r.temp_from(x0), mask_s = r.temp_from(mask);
    Span xn = r.temp((size_t) T * kEmbd), acc = r.temp((size_t) T * kEmbd), tmp = r.temp((size_t) T * kEmbd);
    for (const Layer& l : m.layer) {
        r.check(t.rms_norm_rows(dev, q, x, l.s_attn_norm, T, kEmbd, kEps, xn), "attn norm");
        r.check(t.scale(dev, q, acc, 0.0f), "clear");
        for (int h = 0; h < kHeads; ++h) {
            const size_t hw = (size_t) h * kHeadDim * kEmbd;
            Span qh = r.temp((size_t) T * kHeadDim), kh = r.temp((size_t) T * kHeadDim), vt = r.temp((size_t) kHeadDim * T);
            Span sc = r.temp((size_t) T * T), ctx = r.temp((size_t) T * kHeadDim);
            r.check(t.matmul(dev, q, MatmulArgs{.a = xn, .b = slice(l.s_wq, hw, (size_t) kHeadDim * kEmbd), .c = qh, .M = T, .N = kHeadDim, .K = kEmbd, .acc = Dtype::F32}), "q");
            r.check(t.matmul(dev, q, MatmulArgs{.a = xn, .b = slice(l.s_wk, hw, (size_t) kHeadDim * kEmbd), .c = kh, .M = T, .N = kHeadDim, .K = kEmbd, .acc = Dtype::F32}), "k");
            r.check(t.matmul(dev, q, MatmulArgs{.a = slice(l.s_wv, hw, (size_t) kHeadDim * kEmbd), .b = xn, .c = vt, .M = kHeadDim, .N = T, .K = kEmbd, .acc = Dtype::F32}), "v transposed");
            r.check(t.matmul(dev, q, MatmulArgs{.a = qh, .b = kh, .c = sc, .M = T, .N = T, .K = kHeadDim, .acc = Dtype::F32}), "scores");
            r.check(t.scale(dev, q, sc, 1.0f / std::sqrt((float) kHeadDim)), "scores scale");
            r.check(t.add(dev, q, sc, mask_s), "causal mask");
            r.check(t.softmax_rows(dev, q, sc, T, T, sc), "softmax");
            r.check(t.matmul(dev, q, MatmulArgs{.a = sc, .b = vt, .c = ctx, .M = T, .N = kHeadDim, .K = T, .acc = Dtype::F32}), "context");
            r.check(t.matmul(dev, q, MatmulArgs{.a = ctx, .b = slice(l.s_wo, (size_t) h * kEmbd * kHeadDim, (size_t) kEmbd * kHeadDim), .c = tmp, .M = T, .N = kEmbd, .K = kHeadDim, .acc = Dtype::F32}), "out projection");
            r.check(t.add(dev, q, acc, tmp), "head sum");
        }
        r.check(t.add(dev, q, x, acc), "attention residual");
        r.check(t.rms_norm_rows(dev, q, x, l.s_ffn_norm, T, kEmbd, kEps, xn), "ffn norm");
        Span g = r.temp((size_t) T * kFf), u = r.temp((size_t) T * kFf);
        r.check(t.matmul(dev, q, MatmulArgs{.a = xn, .b = l.s_gate, .c = g, .M = T, .N = kFf, .K = kEmbd, .acc = Dtype::F32}), "gate");
        r.check(t.matmul(dev, q, MatmulArgs{.a = xn, .b = l.s_up, .c = u, .M = T, .N = kFf, .K = kEmbd, .acc = Dtype::F32}), "up");
        r.check(t.silu(dev, q, g), "silu");
        r.check(t.mul(dev, q, g, u), "gate times up");
        r.check(t.matmul(dev, q, MatmulArgs{.a = g, .b = l.s_down, .c = tmp, .M = T, .N = kEmbd, .K = kFf, .acc = Dtype::F32}), "down");
        r.check(t.add(dev, q, x, tmp), "ffn residual");
    }
    r.check(t.rms_norm_rows(dev, q, x, m.s_final_norm, T, kEmbd, kEps, xn), "final norm");
    Span logits = r.temp((size_t) T * kVocab);
    r.check(t.matmul(dev, q, MatmulArgs{.a = xn, .b = m.s_embed, .c = logits, .M = T, .N = kVocab, .K = kEmbd, .acc = Dtype::F32}), "logits");
    if (!r.ok) return {};
    std::vector<float> all = download_floats(dev, logits);
    return std::vector<float>(all.end() - kVocab, all.end());
}

// ---- the reference, in double ----

static void ref_rms_norm(const std::vector<double>& x, const std::vector<float>& w, int T, std::vector<double>& out) {
    out.assign((size_t) T * kEmbd, 0.0);
    for (int i = 0; i < T; ++i) {
        const double inv = rms_inverse(&x[(size_t) i * kEmbd], kEmbd, (double) kEps);
        for (int e = 0; e < kEmbd; ++e) out[(size_t) i * kEmbd + e] = x[(size_t) i * kEmbd + e] * inv * w[e];
    }
}

/// out[m][n] = sum_k a[m][k] * w[n][k]
static void ref_matmul(const std::vector<double>& a, const float* w, int M, int N, int K, std::vector<double>& out) {
    out.assign((size_t) M * N, 0.0);
    for (int i = 0; i < M; ++i)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += a[(size_t) i * K + k] * (double) w[(size_t) n * K + k];
            out[(size_t) i * N + n] = s;
        }
}
// causal attention of one query row (kHeadDim values at q) over the cells 0..last: softmax(q . k / sqrt(d)), then the weighted sum of the values added to out;
// key(j, e) and val(j, e) give value e of cell j's key and value
template <class Key, class Val>
static void attend_cells(const double* q, int last, Key key, Val val, double* out) {
    std::vector<double> p(last + 1);
    double mx = -1e300, sum = 0;
    for (int j = 0; j <= last; ++j) {
        double s = 0;
        for (int e = 0; e < kHeadDim; ++e) s += q[e] * key(j, e);
        p[j] = s / std::sqrt((double) kHeadDim);
        mx = std::max(mx, p[j]);
    }
    for (int j = 0; j <= last; ++j) { p[j] = std::exp(p[j] - mx); sum += p[j]; }
    for (int j = 0; j <= last; ++j)
        for (int e = 0; e < kHeadDim; ++e) out[e] += p[j] / sum * val(j, e);
}


static std::vector<double> reference_logits(const Model& m, const std::vector<int>& tokens) {
    const int T = (int) tokens.size();
    std::vector<double> x((size_t) T * kEmbd), xn, tmp;
    for (int i = 0; i < T; ++i)
        for (int e = 0; e < kEmbd; ++e) x[(size_t) i * kEmbd + e] = m.embed[(size_t) tokens[i] * kEmbd + e];
    for (const Layer& l : m.layer) {
        ref_rms_norm(x, l.attn_norm, T, xn);
        std::vector<double> acc((size_t) T * kEmbd, 0.0);
        for (int h = 0; h < kHeads; ++h) {
            const size_t hw = (size_t) h * kHeadDim * kEmbd;
            std::vector<double> qh, kh, vh, ctx((size_t) T * kHeadDim, 0.0), o;
            ref_matmul(xn, &l.wq[hw], T, kHeadDim, kEmbd, qh);
            ref_matmul(xn, &l.wk[hw], T, kHeadDim, kEmbd, kh);
            ref_matmul(xn, &l.wv[hw], T, kHeadDim, kEmbd, vh);   // [T][head_dim]
            for (int i = 0; i < T; ++i) {
                attend_cells(&qh[(size_t) i * kHeadDim], i, [&](int j, int e) { return kh[(size_t) j * kHeadDim + e]; }, [&](int j, int e) { return vh[(size_t) j * kHeadDim + e]; },
                             &ctx[(size_t) i * kHeadDim]);
            }
            ref_matmul(ctx, &l.wo[(size_t) h * kEmbd * kHeadDim], T, kEmbd, kHeadDim, o);
            for (size_t i = 0; i < acc.size(); ++i) acc[i] += o[i];
        }
        for (size_t i = 0; i < x.size(); ++i) x[i] += acc[i];
        ref_rms_norm(x, l.ffn_norm, T, xn);
        std::vector<double> g, u, down;
        ref_matmul(xn, l.gate.data(), T, kFf, kEmbd, g);
        ref_matmul(xn, l.up.data(), T, kFf, kEmbd, u);
        for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
        ref_matmul(g, l.down.data(), T, kEmbd, kFf, down);
        for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
    }
    ref_rms_norm(x, m.final_norm, T, xn);
    std::vector<double> logits;
    ref_matmul(xn, m.embed.data(), T, kVocab, kEmbd, logits);
    return std::vector<double>(logits.end() - kVocab, logits.end());
}

static int argmax_of(const std::vector<double>& v) { return (int) (std::max_element(v.begin(), v.end()) - v.begin()); }

static void run_v1() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const OpsAccount have = account_ops(dev.ops());
    std::printf("device: %s; ops %s\n", dev.desc().name.c_str(), ops_count(have).c_str());
    CHECK(have.problem.empty());
    // the ops this model runs are the ones the device must fill; how many the table has is not this test's to say
    for (const char* used : {"scale", "add", "mul", "silu", "rms_norm_rows", "softmax_rows", "matmul", "rope", "kv_write", "attention",
                             "matvec_q8_0", "embed_gather", "add_rms_norm", "swiglu", "argmax"})
        CHECK_MSG(std::find(have.missing.begin(), have.missing.end(), used) == have.missing.end(), "the device lacks %s", used);
    Model m;
    if (!build(dev, m)) { std::printf("FAIL: the weights did not upload\n"); ++g_fail; return; }
    std::vector<int> tokens = {kStartToken};
    int agreed = 0;
    for (int step = 0; step < kSteps; ++step) {
        const std::vector<float> got = device_logits(dev, m, tokens);
        const std::vector<double> want = reference_logits(m, tokens);
        if (got.size() != (size_t) kVocab) { std::printf("FAIL: step %d: the device forward failed\n", step); ++g_fail; break; }
        double scale = 0, worst = 0;
        for (double v : want) scale = std::max(scale, std::fabs(v));
        for (int i = 0; i < kVocab; ++i) worst = std::max(worst, std::fabs(got[i] - want[i]) / scale);
        const int gi = (int) (std::max_element(got.begin(), got.end()) - got.begin()), wi = argmax_of(want);
        std::vector<double> sorted = want;
        std::sort(sorted.begin(), sorted.end());
        const double margin = (sorted[kVocab - 1] - sorted[kVocab - 2]) / scale;
        std::printf("step %d (T=%zu): logits max rel %.3g (tolerance %.3g), device token %d, reference token %d, top-2 margin %.3g\n", step,
                    tokens.size(), worst, kToyLogitsRelTol, gi, wi, margin);
        CHECK_MSG(worst <= kToyLogitsRelTol, "step %d: logits max rel %.3g > %.3g", step, worst, kToyLogitsRelTol);
        CHECK_MSG(gi == wi, "step %d: device picks %d, reference picks %d", step, gi, wi);
        agreed += gi == wi;
        tokens.push_back(wi);   // the reference drives the sequence
    }
    std::printf("greedy agreement: %d of %d steps\n", agreed, kSteps);
    CHECK(agreed == kSteps);
}

// ======================================================================================================================
// The second model: what a real decoder step uses. RoPE (NEOX, partial rotation, YaRN scaling, the angle table built on the host),
// grouped-query attention (4 heads over 2 KV heads) over an f16 KV cache that each step appends to (no prefix recompute), Q8_0
// weights in the repo's block_q8_0 layout through matvec_q8_0, the embedding gather from a Q8_0 table, the residual add fused
// with the norm, swiglu, a Q8_0 output head and the argmax on the device. 16 greedy steps against a double reference.
// ======================================================================================================================

namespace second {

static constexpr int kLayers = 2, kEmbd = 256, kHeads = 4, kKvHeads = 2, kHeadDim = 64, kFf = 512, kVocab = 1024, kSteps = 16, kRot = 32;
static constexpr int kQDim = kHeads * kHeadDim, kKvDim = kKvHeads * kHeadDim, kPositions = 32;
static constexpr double kLogitsRelTol = 5e-3;      // plain path, against the largest logit of the row
static constexpr double kDotLogitsRelTol = 5e-2;   // integer-dot path: the activations are quantised too
static constexpr double kAgreeMargin = 6e-2;       // the dot path must name the reference's token wherever its top-2 margin exceeds this
static constexpr float kEps = 1e-6f;
static constexpr uint32_t kSeed = 777;
static constexpr float kEmbedRange = 0.5f;

struct Layer {
    Q8Rows wq, wk, wv, wo, gate, up, down;
    std::vector<float> attn_norm, ffn_norm;
    Span s_wq, s_wk, s_wv, s_wo, s_gate, s_up, s_down, s_attn_norm, s_ffn_norm, s_kcache, s_vcache;
    std::vector<double> ref_k, ref_v;   // the reference's caches [position][kv_dim], rounded to half as the device's are
};
struct Model {
    Layer layer[kLayers];
    Q8Rows embed, head;   // the output head is its own matrix: a tied one lets the last token win every step
    std::vector<float> final_norm, table;
    Span s_embed, s_head, s_final_norm, s_table;
};

static Q8Rows q8_weights(int rows, int K, uint32_t seed) {
    const float a = 1.7f / std::sqrt((float) K);
    return quantize_q8_0(random_floats((size_t) rows * K, -a, a, seed), rows, K);
}

static bool build(Device& d, Model& m, const std::vector<float>& table) {
    bool ok = true;
    uint32_t seed = kSeed;
    auto q8 = [&](int rows, int K, Q8Rows& into, Span& span) { into = q8_weights(rows, K, ++seed); bool o = false; span = upload_q8(d, into, &o); ok = ok && o; };
    auto f32 = [&](std::vector<float>& v, Span& span, size_t n) { v = random_floats(n, 0.8f, 1.2f, ++seed); bool o = false; span = upload_floats(d, v, &o); ok = ok && o; };
    auto cache = [&](Span& span) {
        Buffer b;
        ok = d.alloc((size_t) kPositions * kKvDim * 2, false, b).ok && ok;
        span.buf = b;
        span.count = (size_t) kPositions * kKvDim;
        span.dtype = Dtype::F16;
    };
    for (Layer& l : m.layer) {
        q8(kQDim, kEmbd, l.wq, l.s_wq); q8(kKvDim, kEmbd, l.wk, l.s_wk); q8(kKvDim, kEmbd, l.wv, l.s_wv); q8(kEmbd, kQDim, l.wo, l.s_wo);
        q8(kFf, kEmbd, l.gate, l.s_gate); q8(kFf, kEmbd, l.up, l.s_up); q8(kEmbd, kFf, l.down, l.s_down);
        f32(l.attn_norm, l.s_attn_norm, kEmbd);
        f32(l.ffn_norm, l.s_ffn_norm, kEmbd);
        cache(l.s_kcache);
        cache(l.s_vcache);
    }
    m.embed = quantize_q8_0(random_floats((size_t) kVocab * kEmbd, -kEmbedRange, kEmbedRange, ++seed), kVocab, kEmbd);
    bool o = false;
    m.s_embed = upload_q8(d, m.embed, &o);
    ok = ok && o;
    q8(kVocab, kEmbd, m.head, m.s_head);
    f32(m.final_norm, m.s_final_norm, kEmbd);
    m.table = table;
    m.s_table = upload_floats(d, table, &o);
    return ok && o;
}

// ---- the device step ----

struct Step {
    std::vector<float> logits;
    int token = -1;          // the device's own argmax
    uint64_t submits = 0;    // vkQueueSubmit calls the step's ops made (the download after them is not counted)
    bool ok = false;
};

/// The buffers one step works in, made once: a recording holds these, and a replay runs on whatever they hold then.
struct StepBuffers {
    Span ids, pos, idx, x, xn, qv, kv, vv, ctx, o_proj, gate, up, down, logits;
    std::vector<Buffer> all;
    bool ok = true;
};

static StepBuffers make_buffers(VulkanDevice& dev) {
    StepBuffers b;
    auto temp = [&](size_t n) { Span s = upload_floats(dev, std::vector<float>(n, 0.0f), &b.ok); b.all.push_back(s.buf); return s; };
    auto ints = [&](int v) { Span s = upload_ints(dev, {v}, &b.ok); b.all.push_back(s.buf); return s; };
    b.ids = ints(0); b.pos = ints(0); b.idx = ints(-1);
    b.x = temp(kEmbd); b.xn = temp(kEmbd); b.qv = temp(kQDim); b.kv = temp(kKvDim); b.vv = temp(kKvDim); b.ctx = temp(kQDim); b.o_proj = temp(kEmbd);
    b.gate = temp(kFf); b.up = temp(kFf); b.down = temp(kEmbd); b.logits = temp(kVocab);
    return b;
}

/// The ops of one decoder step on the buffers, in order. Called with a queue that records, they are written into a recording.
static bool encode_step(VulkanDevice& dev, Model& m, StepBuffers& b) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    bool ok = true;
    auto check = [&](const Outcome& o, const char* what) { if (!o.ok) { std::printf("FAIL: %s: %s\n", what, o.why.c_str()); ok = false; ++g_fail; } };
    check(t.embed_gather(dev, q, m.s_embed, b.ids, b.x, 1, kEmbd), "embedding gather");
    for (Layer& l : m.layer) {
        check(t.rms_norm_rows(dev, q, b.x, l.s_attn_norm, 1, kEmbd, kEps, b.xn), "attention norm");
        check(t.matvec_q8_0(dev, q, l.s_wq, b.xn, b.qv, kQDim, kEmbd), "q");
        check(t.matvec_q8_0(dev, q, l.s_wk, b.xn, b.kv, kKvDim, kEmbd), "k");
        check(t.matvec_q8_0(dev, q, l.s_wv, b.xn, b.vv, kKvDim, kEmbd), "v");
        check(t.rope(dev, q, {.x = b.qv, .table = m.s_table, .positions = b.pos, .rows = 1, .n_heads = kHeads, .head_dim = kHeadDim, .n_rot = kRot, .neox = true}), "rope q");
        check(t.rope(dev, q, {.x = b.kv, .table = m.s_table, .positions = b.pos, .rows = 1, .n_heads = kKvHeads, .head_dim = kHeadDim, .n_rot = kRot, .neox = true}), "rope k");
        check(t.kv_write(dev, q, b.kv, l.s_kcache, b.pos, 1, kKvDim), "k cache write");
        check(t.kv_write(dev, q, b.vv, l.s_vcache, b.pos, 1, kKvDim), "v cache write");
        check(t.attention(dev, q, {.q = b.qv, .k_cache = l.s_kcache, .v_cache = l.s_vcache, .positions = b.pos, .out = b.ctx, .rows = 1, .n_head = kHeads, .n_kv = kKvHeads, .head_dim = kHeadDim, .scale = 1.0f / std::sqrt((float) kHeadDim)}), "attention");
        check(t.matvec_q8_0(dev, q, l.s_wo, b.ctx, b.o_proj, kEmbd, kQDim), "output projection");
        check(t.add_rms_norm(dev, q, {.x = b.x, .y = b.o_proj, .w = l.s_ffn_norm, .rows = 1, .n = kEmbd, .eps = kEps, .sum = b.x, .out = b.xn}), "residual and ffn norm");   // x += o_proj, in place
        check(t.matvec_q8_0(dev, q, l.s_gate, b.xn, b.gate, kFf, kEmbd), "gate");
        check(t.matvec_q8_0(dev, q, l.s_up, b.xn, b.up, kFf, kEmbd), "up");
        check(t.swiglu(dev, q, b.gate, b.up, b.gate, kFf), "swiglu");
        check(t.matvec_q8_0(dev, q, l.s_down, b.gate, b.down, kEmbd, kFf), "down");
        check(t.add(dev, q, b.x, b.down), "ffn residual");
    }
    check(t.rms_norm_rows(dev, q, b.x, m.s_final_norm, 1, kEmbd, kEps, b.xn), "final norm");
    check(t.matvec_q8_0(dev, q, m.s_head, b.xn, b.logits, kVocab, kEmbd), "logits");
    check(t.argmax(dev, q, b.logits, b.idx, kVocab), "argmax");
    return ok;
}

static void set_inputs(VulkanDevice& dev, StepBuffers& b, int token, int position) {
    CHECK(dev.upload(b.ids.buf, 0, &token, sizeof token, dev.queue()).ok);
    CHECK(dev.upload(b.pos.buf, 0, &position, sizeof position, dev.queue()).ok);
}

static Step read_outputs(VulkanDevice& dev, StepBuffers& b) {
    Step out;
    out.logits = download_floats(dev, b.logits);
    out.token = download_ints(dev, b.idx)[0];
    out.ok = true;
    return out;
}

static Step device_step(VulkanDevice& dev, Model& m, int token, int position) {
    StepBuffers b = make_buffers(dev);
    Step out;
    set_inputs(dev, b, token, position);
    const uint64_t before = dev.submit_count();
    const bool ok = b.ok && encode_step(dev, m, b);
    const uint64_t submits = dev.submit_count() - before;
    if (ok) { out = read_outputs(dev, b); out.submits = submits; }
    for (Buffer& x : b.all) dev.free(x);
    return out;
}

// ---- the reference, in double ----

static void ref_norm(std::vector<double>& v, const std::vector<float>& w) {
    double ss = 0;
    for (double x : v) ss += x * x;
    const double inv = 1.0 / std::sqrt(ss / kEmbd + (double) kEps);
    for (int i = 0; i < kEmbd; ++i) v[i] = v[i] * inv * w[i];
}
static std::vector<double> ref_matvec(const Q8Rows& w, const std::vector<double>& x) {
    std::vector<double> y(w.rows, 0.0);
    for (int r = 0; r < w.rows; ++r)
        for (int k = 0; k < w.K; ++k) y[r] += (double) w.dequant[(size_t) r * w.K + k] * x[k];
    return y;
}
/// The activation of the integer-dot path, quantised the way quantize_act.comp does: per 32 values d = amax / 127 in f32, q = round-half-even(x / d). The values the device's dot
/// multiplies are d * q, so a value the block's scale rounds away is multiplied by zero. The plain path multiplies the activation as it is.
static std::vector<double> ref_quantize_activation(const std::vector<double>& x) {
    std::vector<double> out(x.size());
    for (size_t b = 0; b * kQ8Block < x.size(); ++b) {
        float amax = 0;
        for (int j = 0; j < kQ8Block; ++j) amax = std::fmax(amax, std::fabs((float) x[b * kQ8Block + j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < kQ8Block; ++j) {
            const int q = (int) std::nearbyint((float) x[b * kQ8Block + j] * id);
            out[b * kQ8Block + j] = (double) (d * (float) q);
        }
    }
    return out;
}
/// The integer-dot path's matvec: the activation is quantised first (as the device does), then the dequantised weights multiply it.
static std::vector<double> ref_matvec_dot(const Q8Rows& w, const std::vector<double>& x) {
    const std::vector<double> xq = ref_quantize_activation(x);
    std::vector<double> y(w.rows, 0.0);
    for (int r = 0; r < w.rows; ++r)
        for (int k = 0; k < w.K; ++k) y[r] += (double) w.dequant[(size_t) r * w.K + k] * xq[k];
    return y;
}
static void ref_rope(std::vector<double>& v, int heads, const std::vector<float>& table, int position) {
    const int half = kRot / 2;
    const float* tr = &table[(size_t) position * kRot];
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < half; ++i) {
            double& a = v[h * kHeadDim + i];
            double& b = v[h * kHeadDim + i + half];
            const double na = a * tr[i] - b * tr[half + i], nb = a * tr[half + i] + b * tr[i];
            a = na; b = nb;
        }
}

static std::vector<double> ref_step(Model& m, int token, int position, bool dot) {
    std::vector<double> x(kEmbd);
    for (int i = 0; i < kEmbd; ++i) x[i] = m.embed.dequant[(size_t) token * kEmbd + i];
    const auto matvec = [&](const Q8Rows& w, const std::vector<double>& v) { return dot ? ref_matvec_dot(w, v) : ref_matvec(w, v); };
    for (Layer& l : m.layer) {
        std::vector<double> xn = x;
        ref_norm(xn, l.attn_norm);
        std::vector<double> qv = matvec(l.wq, xn), kv = matvec(l.wk, xn), vv = matvec(l.wv, xn);
        ref_rope(qv, kHeads, m.table, position);
        ref_rope(kv, kKvHeads, m.table, position);
        for (double& e : kv) e = from_half(to_half((float) e));   // the device's cache holds halves
        for (double& e : vv) e = from_half(to_half((float) e));
        l.ref_k.insert(l.ref_k.end(), kv.begin(), kv.end());
        l.ref_v.insert(l.ref_v.end(), vv.begin(), vv.end());
        std::vector<double> ctx(kQDim, 0.0);
        const int group = kHeads / kKvHeads;
        for (int h = 0; h < kHeads; ++h) {
            attend_cells(&qv[h * kHeadDim], position, [&](int j, int d) { return l.ref_k[(size_t) j * kKvDim + (h / group) * kHeadDim + d]; },
                         [&](int j, int d) { return l.ref_v[(size_t) j * kKvDim + (h / group) * kHeadDim + d]; }, &ctx[h * kHeadDim]);
        }
        const std::vector<double> o = ref_matvec(l.wo, ctx);
        for (int i = 0; i < kEmbd; ++i) x[i] += o[i];
        xn = x;
        ref_norm(xn, l.ffn_norm);
        std::vector<double> g = matvec(l.gate, xn);
        const std::vector<double> u = matvec(l.up, xn);
        for (int i = 0; i < kFf; ++i) g[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
        const std::vector<double> dn = matvec(l.down, g);
        for (int i = 0; i < kEmbd; ++i) x[i] += dn[i];
    }
    ref_norm(x, m.final_norm);
    return matvec(m.head, x);
}

/// The dot path's boundary: an activation whose first block holds a large value and small ones. The block's scale is the large one's, so the small ones round to zero and the device's dot multiplies
/// them by zero: the reference that does not quantise the activation is a different number. The case says which of the two the device gives.
static void dot_quantization_boundary(VulkanDevice& dev) {
    constexpr int kRows = 1, kK = 64;
    std::vector<float> x((size_t) kK, 0.2f);
    x[0] = 100.0f;   // the block's scale: the small values of that block round to zero
    // the weights: the big activation's own place is empty (so its value shows in neither reference), one weight on a small value of the first block and one in the second block
    std::vector<float> wf((size_t) kRows * kK, 0.0f);
    wf[1] = 1.0f;
    wf[kQ8Block] = 1.0f;   // the second block's first value
    const Q8Rows w = quantize_q8_0(wf, kRows, kK);
    bool ok = true;
    Span sw = upload_q8(dev, w, &ok), sx = upload_floats(dev, x, &ok);
    Span sy = upload_floats(dev, std::vector<float>((size_t) kRows, -7.0f), &ok);
    CHECK(ok);
    const Outcome o = dev.ops().matvec_q8_0(dev, dev.queue(), sw, sx, sy, kRows, kK);
    CHECK_MSG(o.ok, "the dot matvec: %s", o.why.c_str());
    std::vector<float> got;
    if (o.ok) got = download_floats(dev, sy);
    const std::vector<double> in(x.begin(), x.end());
    const std::vector<double> quantised = ref_matvec_dot(w, in);
    const std::vector<double> plain = ref_matvec(w, in);
    std::printf("dot boundary: the device %.6g, the reference that quantises the activation %.6g, the one that does not %.6g\n", got.empty() ? 0.0 : (double) got[0], quantised[0], plain[0]);
    CHECK_MSG(rel_err(got, quantised) <= 1e-4, "the dot path does not give the reference that quantises the activation: the error is %.3g", rel_err(got, quantised));
    CHECK_MSG(rel_err(got, plain) > 0.05, "the case is not telling: the device agrees with the reference that does not quantise the activation");
    for (Span* s : {&sw, &sx, &sy}) dev.free(s->buf);
}

static void run(bool dot) {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (dot && !dev.has_int8_dot_usable()) skip_without_int_dot(dev);
    dev.set_int8_dot_for_test(dot);
    basalt::kernels::RopeScaling scaling;   // YaRN, so the ramp and the magnitude correction are in the table
    scaling.freq_base = 10000.0;
    scaling.type = basalt::kernels::RopeScalingType::YaRN;
    scaling.factor = 4.0;
    scaling.orig_ctx = 8;
    scaling.ext_factor = 1.0;
    Model m;
    if (!build(dev, m, basalt::backend::build_rope_table(scaling, kRot, kPositions))) { std::printf("FAIL: the second model did not upload\n"); ++g_fail; return; }
    const double tol = dot ? kDotLogitsRelTol : kLogitsRelTol;
    int token = kStartToken, agreed = 0, forced_agree = 0;
    int distinct_mask[kVocab] = {0};
    int distinct = 0;
    for (int step = 0; step < kSteps; ++step) {
        const Step got = device_step(dev, m, token, step);
        const std::vector<double> want = ref_step(m, token, step, dot);
        if (!got.ok) { std::printf("FAIL: step %d: the device step failed\n", step); ++g_fail; break; }
        double scale = 0, worst = 0;
        for (double v : want) scale = std::max(scale, std::fabs(v));
        for (int i = 0; i < kVocab; ++i) worst = std::max(worst, std::fabs(got.logits[i] - want[i]) / scale);
        const int wi = argmax_of(want), host_gi = (int) (std::max_element(got.logits.begin(), got.logits.end()) - got.logits.begin());
        std::vector<double> sorted = want;
        std::sort(sorted.begin(), sorted.end());
        const double margin = (sorted[kVocab - 1] - sorted[kVocab - 2]) / scale;
        std::printf("%s step %2d (position %2d): logits max rel %.3g (tolerance %.3g), device token %d, reference token %d, margin %.3g\n",
                    dot ? "dot  " : "plain", step, step, worst, tol, got.token, wi, margin);
        CHECK_MSG(worst <= tol, "step %d: logits max rel %.3g > %.3g", step, worst, tol);
        CHECK_MSG(got.token == host_gi, "step %d: the device argmax %d is not the argmax of its own logits %d", step, got.token, host_gi);
        if (!dot || margin > kAgreeMargin) CHECK_MSG(got.token == wi, "step %d: device picks %d, reference picks %d (margin %.3g)", step, got.token, wi, margin);
        agreed += got.token == wi;
        forced_agree += (!dot || margin > kAgreeMargin) ? 1 : 0;
        if (!distinct_mask[wi]) { distinct_mask[wi] = 1; ++distinct; }
        token = wi;   // the reference drives the sequence
    }
    std::printf("%s path: greedy agreement %d of %d steps (%d of them required), %d distinct tokens\n", dot ? "integer-dot" : "plain", agreed, kSteps,
                forced_agree, distinct);
    CHECK(distinct >= 4);   // the sequence moves: the model is not stuck on one token
    if (dot) dot_quantization_boundary(dev);
}

/// The same step as ONE recorded submission: bit-identical logits and tokens to the per-op path on its own copy of the model, one
/// submit per step against one per op, replayed with new inputs each step. The recording holds the buffers, not their values.
static void run_recorded(bool dot) {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (dot && !dev.has_int8_dot_usable()) skip_without_int_dot(dev);
    dev.set_int8_dot_for_test(dot);
    basalt::kernels::RopeScaling scaling;
    scaling.freq_base = 10000.0;
    scaling.type = basalt::kernels::RopeScalingType::YaRN;
    scaling.factor = 4.0;
    scaling.orig_ctx = 8;
    scaling.ext_factor = 1.0;
    const std::vector<float> table = basalt::backend::build_rope_table(scaling, kRot, kPositions);
    Model per_op, recorded;
    if (!build(dev, per_op, table) || !build(dev, recorded, table)) { std::printf("FAIL: the models did not upload\n"); ++g_fail; return; }
    StepBuffers bufs = make_buffers(dev);
    const uint64_t before_record = dev.submit_count();
    Outcome o = dev.record_begin(dev.queue());
    CHECK_MSG(o.ok, "record_begin: %s", o.why.c_str());
    const bool encoded = o.ok && encode_step(dev, recorded, bufs);
    std::unique_ptr<Recording> rec;
    o = dev.record_end(dev.queue(), rec);
    CHECK_MSG(o.ok && rec != nullptr, "record_end: %s", o.why.c_str());
    CHECK_MSG(dev.submit_count() == before_record, "recording the step submitted %llu times", (unsigned long long) (dev.submit_count() - before_record));
    if (!encoded || !rec) return;
    int token = kStartToken, identical = 0;
    uint64_t per_op_submits = 0, recorded_submits = 0;
    for (int step = 0; step < kSteps; ++step) {
        const Step a = device_step(dev, per_op, token, step);
        set_inputs(dev, bufs, token, step);
        const uint64_t before = dev.submit_count();
        CHECK((o = dev.replay(dev.queue(), *rec)).ok);
        recorded_submits = dev.submit_count() - before;
        const Step r = read_outputs(dev, bufs);
        per_op_submits = a.submits;
        const bool same = a.ok && r.ok && a.token == r.token && std::memcmp(a.logits.data(), r.logits.data(), a.logits.size() * 4) == 0;
        identical += same;
        CHECK_MSG(same, "step %d: the recorded step differs from the per-op step (tokens %d and %d)", step, a.token, r.token);
        CHECK_MSG(recorded_submits == 1, "step %d: the replay took %llu submits", step, (unsigned long long) recorded_submits);
        token = a.token;   // the device drives both paths
    }
    CHECK(per_op_submits > 20);
    std::printf("%s recorded step: %d of %d steps bit-identical to the per-op path; submits per step: %llu per-op, %llu recorded\n", dot ? "integer-dot" : "plain", identical, kSteps,
                (unsigned long long) per_op_submits, (unsigned long long) recorded_submits);
    CHECK(identical == kSteps);
    rec.reset();   // the recording goes before its buffers
    for (Buffer& x : bufs.all) dev.free(x);
}

}  // namespace second

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "dot") {   // the integer-dot paths alone: a skip with the reason where there is none
        {
            Env e;
            open_or_skip(e);
            if (!e.dev->has_int8_dot_usable()) skip_without_int_dot(*e.dev);
        }
        second::run(true);
        second::run_recorded(true);
        return finish("vulkan_toy_forward_dot_test");
    }
    run_v1();
    second::run(false);
    second::run_recorded(false);
    return finish("vulkan_toy_forward_test");
}

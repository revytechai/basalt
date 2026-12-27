// tests/backend/vulkan_gdn_test.cpp - the gated delta-net (GDN) layer's recurrence on the Vulkan backend (T6b): gdn_conv_silu_l2, gdn_alpha_beta and
// gdn_step_norm, for a window of 1 to 16 consecutive tokens of one sequence.
//
// The reference is written here in double from the engine's semantics (include/basalt/models/qwen4exp/kernels/gdn.hpp and fused_gdn.hpp, and the
// CUDA kernels in src/models/qwen4exp/kernels/fused_gdn.cu): the 4-tap conv and SiLU over every channel, THEN the split and the L2 norm of the q and
// k heads (x / sqrt(sum of squares + eps)); gate = softplus(alpha + dt) * ssm_a and beta = sigmoid; the delta rule with the decay applied BEFORE the
// rank-1 update, o = (S^T q) / sqrt(S), and y = rms_norm(o) * gamma * sigmoid(z). The device sums in f32 in its own order, so the bound is a named
// relative tolerance (the worst error over a tensor against the tensor's largest value), and each order the layer must not take is written as a
// second reference that the device must NOT match: decay after the update, SiLU after the split, no L2 norm.
//
//   vulkan_gdn_test conv | ab | step | drift | bits
#include "vulkan_test_util.hpp"

#include "kvqsa_shared.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kGdnTol = 1e-5;        // worst |got - ref| over a tensor's largest |ref|: one call, f32 sums of 128 terms (observed 2e-6 at most)
static constexpr double kGdnDriftTol = 2e-5;   // the same on the state and the output after 32 sequential steps (observed 5e-7 at most)
static constexpr double kFalsifierFactor = 20.0;   // a wrong order must be this many tolerances away on the constructed input
static constexpr float kEps = 1e-6f;

namespace {

struct Shape {
    const char* name;
    int S, h_k, h_v, n_embd;
    int C() const { return (2 * h_k + h_v) * S; }
};
// Qwen4-35B-A3B (h_v 32, 8192 channels), Flash-Next (h_v 48, 10240), a small shape and one with a narrower head
const Shape kShapes[] = {{"a3b", 128, 16, 32, 2048}, {"flash", 128, 16, 48, 2560}, {"small", 128, 2, 4, 256}, {"narrow", 32, 2, 4, 64}};


Span scratch(Device& d, size_t n) { return scratch_floats(d, n); }

struct Gauss {
    std::mt19937 rng;
    explicit Gauss(uint32_t seed) : rng(seed) {}
    float next(float sd) { return sd * std::normal_distribution<float>(0.0f, 1.0f)(rng); }
    float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }
};

std::vector<float> gauss_vec(Gauss& g, size_t n, float sd) {
    std::vector<float> v(n);
    for (float& x : v) x = g.next(sd);
    return v;
}

// ---- the references, in double

enum class ConvVariant { Right, SiluAfterSplit, NoL2 };

// h [rows][C]; hist_out [C][3]
void conv_ref(const Shape& s, const std::vector<float>& hist, const std::vector<float>& qkv, const std::vector<float>& w, int rows, ConvVariant var,
              std::vector<double>& h, std::vector<float>* hist_out = nullptr) {
    const int C = s.C();
    h.assign((size_t) rows * C, 0.0);
    std::vector<double> sum((size_t) C);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < C; ++c) {
            double acc = 0;
            for (int i = 0; i < 4; ++i) {
                const int at = t + i;   // the sequence [h0 h1 h2 x0 x1 ...]
                const double v = at < 3 ? (double) hist[(size_t) c * 3 + at] : (double) qkv[(size_t) (at - 3) * C + c];
                acc += v * (double) w[(size_t) c * 4 + i];
            }
            sum[(size_t) c] = acc;
        }
        for (int g = 0; g < C / s.S; ++g) {
            const bool norm = g < 2 * s.h_k && var != ConvVariant::NoL2;
            std::vector<double> y((size_t) s.S);
            for (int i = 0; i < s.S; ++i) {
                const double x = sum[(size_t) g * s.S + i];
                y[(size_t) i] = var == ConvVariant::SiluAfterSplit && g < 2 * s.h_k ? x : x / (1.0 + std::exp(-x));
            }
            if (norm) {
                double ss = 0;
                for (double v : y) ss += v * v;
                const double inv = 1.0 / std::sqrt(ss + (double) kEps);
                for (double& v : y) v *= inv;
            }
            for (int i = 0; i < s.S; ++i) {
                double v = y[(size_t) i];
                if (var == ConvVariant::SiluAfterSplit && g < 2 * s.h_k) v = v / (1.0 + std::exp(-v));   // the SiLU applied to the normalised head
                h[(size_t) t * C + (size_t) g * s.S + i] = v;
            }
        }
    }
    if (hist_out != nullptr) {
        hist_out->assign((size_t) C * 3, 0.0f);
        for (int c = 0; c < C; ++c)
            for (int i = 0; i < 3; ++i) {
                const int at = rows + i;
                (*hist_out)[(size_t) c * 3 + i] = at < 3 ? hist[(size_t) c * 3 + at] : qkv[(size_t) (at - 3) * C + c];
            }
    }
}

float bf16_round(float f) {   // the BF16 the weights are stored as: the top half of the f32 (truncated)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u &= 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

struct AbIn {   // what the alpha/beta reference reads
    int n_embd, h_v;
    const std::vector<float>&x, &wa, &wb, &dt, &ssm_a;
};
void ab_ref(const AbIn& in, int rows, std::vector<double>& gate, std::vector<double>& beta, std::vector<double>* mag = nullptr) {
    const int n_embd = in.n_embd, h_v = in.h_v;
    const std::vector<float>&x = in.x, &wa = in.wa, &wb = in.wb, &dt = in.dt, &ssm_a = in.ssm_a;
    gate.assign((size_t) rows * h_v, 0.0);
    beta.assign((size_t) rows * h_v, 0.0);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < h_v; ++j) {
            double a = 0, b = 0;
            for (int i = 0; i < n_embd; ++i) {
                a += (double) wa[(size_t) j * n_embd + i] * x[(size_t) t * n_embd + i];
                b += (double) wb[(size_t) j * n_embd + i] * x[(size_t) t * n_embd + i];
            }
            const double v = a + (double) dt[(size_t) j];
            const double sp = v > 20.0 ? v : std::log1p(std::exp(v));
            gate[(size_t) t * h_v + j] = sp * (double) ssm_a[(size_t) j];
            beta[(size_t) t * h_v + j] = 1.0 / (1.0 + std::exp(-b));
        }
    (void) mag;
}

// the delta rule and the closing norm; state [S][h_v][S] updated in place, y [rows][h_v S]
struct StepIn {   // what the step/norm reference reads
    const std::vector<float>&h, &gate, &beta, &z, &gamma;
};
void step_ref(const Shape& s, std::vector<double>& state, const StepIn& in, int rows, bool decay_after, std::vector<double>& y) {
    const std::vector<float>&h = in.h, &gate = in.gate, &beta = in.beta, &z = in.z, &gamma = in.gamma;
    const int C = s.C(), S = s.S;
    y.assign((size_t) rows * s.h_v * S, 0.0);
    for (int t = 0; t < rows; ++t)
        for (int head = 0; head < s.h_v; ++head) {
            const int qh = head % s.h_k;
            const float* q = &h[(size_t) t * C + (size_t) qh * S];
            const float* k = &h[(size_t) t * C + (size_t) (s.h_k + qh) * S];
            const float* v = &h[(size_t) t * C + (size_t) (2 * s.h_k) * S + (size_t) head * S];
            const double g = std::exp((double) gate[(size_t) t * s.h_v + head]), b = beta[(size_t) t * s.h_v + head];
            std::vector<double> o((size_t) S, 0.0);
            for (int j = 0; j < S; ++j) {
                double kv = 0;
                for (int i = 0; i < S; ++i) kv += state[((size_t) i * s.h_v + head) * S + j] * (double) k[i];
                // the layer: S <- g S, then d = (v - S^T k) beta, then S += k d. After the update instead: d = (v - S^T k) beta first, then g (S + k d)
                const double delta = decay_after ? ((double) v[j] - kv) * b : ((double) v[j] - g * kv) * b;
                double acc = 0;
                for (int i = 0; i < S; ++i) {
                    double& cell = state[((size_t) i * s.h_v + head) * S + j];
                    cell = decay_after ? g * (cell + (double) k[i] * delta) : g * cell + (double) k[i] * delta;
                    acc += cell * (double) q[i];
                }
                o[(size_t) j] = acc / std::sqrt((double) S);
            }
            double ss = 0;
            for (double x : o) ss += x * x;
            const double scale = 1.0 / std::sqrt(ss / S + (double) kEps);
            for (int j = 0; j < S; ++j) {
                const double zz = z[(size_t) t * s.h_v * S + (size_t) head * S + j];
                y[(size_t) t * s.h_v * S + (size_t) head * S + j] = o[(size_t) j] * scale * (double) gamma[(size_t) j] / (1.0 + std::exp(-zz));
            }
        }
}

// ---- comparing



// ---- inputs

struct Inputs {
    std::vector<float> hist, qkv, w;
};
Inputs conv_inputs(const Shape& s, int rows, uint32_t seed) {
    Gauss g(seed);
    Inputs in;
    in.hist = gauss_vec(g, (size_t) s.C() * 3, 1.0f);
    in.qkv = gauss_vec(g, (size_t) rows * s.C(), 2.0f);
    in.w = gauss_vec(g, (size_t) s.C() * 4, 0.5f);
    return in;
}

// h as the conv leaves it (q, k L2-normalised heads, v free), random, for the step on its own
std::vector<float> step_h(const Shape& s, int rows, Gauss& g) {
    std::vector<float> h = gauss_vec(g, (size_t) rows * s.C(), 1.0f);
    for (int t = 0; t < rows; ++t)
        for (int grp = 0; grp < 2 * s.h_k; ++grp) {
            float* p = &h[(size_t) t * s.C() + (size_t) grp * s.S];
            double ss = 0;
            for (int i = 0; i < s.S; ++i) ss += (double) p[i] * p[i];
            for (int i = 0; i < s.S; ++i) p[i] = (float) (p[i] / std::sqrt(ss + 1e-6));
        }
    return h;
}

// ---- the cases

int mode_conv(Device& dev) {
    if (!op_present(dev, dev.ops().gdn_conv_silu_l2 != nullptr, "gdn_conv_silu_l2")) return 1;
    for (const Shape& s : kShapes)
        for (int rows : {1, 5, 16}) {
            const Inputs in = conv_inputs(s, rows, 100 + (uint32_t) rows + (uint32_t) s.C());
            char label[96];
            std::snprintf(label, sizeof label, "gdn_conv_silu_l2 %s rows=%d", s.name, rows);
            Span sh = upload_floats(dev, in.hist), sq = upload_floats(dev, in.qkv), sw = upload_floats(dev, in.w), so = scratch(dev, (size_t) rows * s.C());
            const Outcome o = dev.ops().gdn_conv_silu_l2(dev, dev.queue(), {.history = sh, .qkv = sq, .conv_w = sw, .h = so, .rows = rows, .channels = s.C(), .head_dim = s.S, .l2_groups = 2 * s.h_k, .eps = kEps});
            CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
            if (o.ok) {
                std::vector<double> ref, alt1, alt2, tmp;
                std::vector<float> hist_ref;
                conv_ref(s, in.hist, in.qkv, in.w, rows, ConvVariant::Right, ref, &hist_ref);
                conv_ref(s, in.hist, in.qkv, in.w, rows, ConvVariant::SiluAfterSplit, alt1);
                conv_ref(s, in.hist, in.qkv, in.w, rows, ConvVariant::NoL2, alt2);
                const std::vector<float> got = download_floats(dev, so), hist_got = download_floats(dev, sh);
                const double w = worst_rel(got, ref), wa = worst_rel(got, alt1), wb = worst_rel(got, alt2);
                CHECK_MSG(w <= kGdnTol, "%s: worst %.3g > %.3g", label, w, kGdnTol);
                CHECK_MSG(same_bits(hist_got.data(), hist_ref.data(), hist_ref.size()), "%s: the history is not the last three inputs", label);
                CHECK_MSG(wa > kFalsifierFactor * kGdnTol, "%s: SiLU after the split is not told apart (%.3g)", label, wa);
                CHECK_MSG(wb > kFalsifierFactor * kGdnTol, "%s: a missing L2 norm is not told apart (%.3g)", label, wb);
                std::printf("%s: worst rel %.3g (tolerance %.3g); SiLU after the split %.3g, no L2 %.3g away\n", label, w, kGdnTol, wa, wb);
            }
            for (Span* t : {&sh, &sq, &sw, &so}) dev.free(t->buf);
        }
    {   // refusals name the argument
        Span x = scratch(dev, 4096);
        Outcome o = dev.ops().gdn_conv_silu_l2(dev, dev.queue(), {.history = x, .qkv = x, .conv_w = x, .h = x, .rows = 0, .channels = 512, .head_dim = 128, .l2_groups = 2, .eps = kEps});   // no rows (a chunk of more than 16 rows runs as windows of 16)
        CHECK(!o.ok && has(o.why, "rows"));
        expect_refusal(dev.ops().gdn_conv_silu_l2(dev, dev.queue(), {.history = x, .qkv = x, .conv_w = x, .h = x, .rows = 1, .channels = 500, .head_dim = 128, .l2_groups = 2, .eps = kEps}), "channels");
        expect_refusal(dev.ops().gdn_conv_silu_l2(dev, dev.queue(), {.history = x, .qkv = x, .conv_w = x, .h = x, .rows = 1, .channels = 512, .head_dim = 256, .l2_groups = 2, .eps = kEps}), "head_dim");
        dev.free(x.buf);
    }
    return 0;
}

int mode_ab(Device& dev) {
    if (!op_present(dev, dev.ops().gdn_alpha_beta != nullptr, "gdn_alpha_beta")) return 1;
    for (const Shape& s : kShapes)
        for (int rows : {1, 7}) {
            Gauss g((uint32_t) (200 + rows + s.h_v));
            const std::vector<float> x = gauss_vec(g, (size_t) rows * s.n_embd, 1.0f);
            std::vector<float> wa = gauss_vec(g, (size_t) s.h_v * s.n_embd, 0.05f), wb = gauss_vec(g, (size_t) s.h_v * s.n_embd, 0.05f);
            std::vector<float> dt(s.h_v), ssm_a(s.h_v);
            for (int j = 0; j < s.h_v; ++j) { dt[(size_t) j] = g.uniform(-2.0f, 2.0f); ssm_a[(size_t) j] = -g.uniform(0.05f, 1.0f); }
            dt[0] = 25.0f;   // the softplus branch above 20
            std::vector<uint8_t> ba(wa.size() * 2), bb(wb.size() * 2);
            for (size_t i = 0; i < wa.size(); ++i) {
                const uint16_t a = bf16_bits(wa[i]), b = bf16_bits(wb[i]);
                std::memcpy(&ba[i * 2], &a, 2);
                std::memcpy(&bb[i * 2], &b, 2);
                wa[i] = bf16_round(wa[i]);
                wb[i] = bf16_round(wb[i]);
            }
            Span sx = upload_floats(dev, x), swa = upload_bytes(dev, ba), swb = upload_bytes(dev, bb), sdt = upload_floats(dev, dt), sa = upload_floats(dev, ssm_a);
            swa.dtype = swb.dtype = Dtype::BF16;
            swa.count = wa.size();
            swb.count = wb.size();
            Span sg = scratch(dev, (size_t) rows * s.h_v), sb = scratch(dev, (size_t) rows * s.h_v);
            char label[96];
            std::snprintf(label, sizeof label, "gdn_alpha_beta %s rows=%d", s.name, rows);
            const Outcome o = dev.ops().gdn_alpha_beta(dev, dev.queue(), {.x = sx, .w_alpha = swa, .w_beta = swb, .dt = sdt, .ssm_a = sa, .gate = sg, .beta = sb, .rows = rows, .n_embd = s.n_embd, .h_v = s.h_v});
            CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
            if (o.ok) {
                std::vector<double> gref, bref;
                ab_ref({s.n_embd, s.h_v, x, wa, wb, dt, ssm_a}, rows, gref, bref);
                const double wg = worst_rel(download_floats(dev, sg), gref), wbeta = worst_rel(download_floats(dev, sb), bref);
                CHECK_MSG(wg <= kGdnTol && wbeta <= kGdnTol, "%s: gate %.3g, beta %.3g > %.3g", label, wg, wbeta, kGdnTol);
                std::printf("%s: gate worst rel %.3g, beta %.3g (tolerance %.3g)\n", label, wg, wbeta, kGdnTol);
                // the falsifier: the gate without its softplus (alpha + dt times ssm_a) is far away
                std::vector<double> lin(gref.size());
                for (int t = 0; t < rows; ++t)
                    for (int j = 0; j < s.h_v; ++j) {
                        double a = 0;
                        for (int i = 0; i < s.n_embd; ++i) a += (double) wa[(size_t) j * s.n_embd + i] * x[(size_t) t * s.n_embd + i];
                        lin[(size_t) t * s.h_v + j] = (a + dt[(size_t) j]) * ssm_a[(size_t) j];
                    }
                CHECK_MSG(worst_rel(download_floats(dev, sg), lin) > kFalsifierFactor * kGdnTol, "%s: a gate without the softplus is not told apart", label);
            }
            for (Span* t : {&sx, &swa, &swb, &sdt, &sa, &sg, &sb}) dev.free(t->buf);
        }
    return 0;
}

// one call of the step op on `state` (device) with rows of inputs; returns y
struct StepData {
    std::vector<float> h, gate, beta, z, gamma, state;
};
StepData step_data(const Shape& s, int rows, uint32_t seed, bool with_state) {
    Gauss g(seed);
    StepData d;
    d.h = step_h(s, rows, g);
    d.gate.resize((size_t) rows * s.h_v);
    d.beta.resize(d.gate.size());
    for (size_t i = 0; i < d.gate.size(); ++i) { d.gate[i] = -g.uniform(0.02f, 1.5f); d.beta[i] = g.uniform(0.1f, 0.95f); }
    d.z = gauss_vec(g, (size_t) rows * s.h_v * s.S, 1.0f);
    d.gamma.resize((size_t) s.S);
    for (float& v : d.gamma) v = 1.0f + g.next(0.2f);
    if (with_state) d.state = gauss_vec(g, (size_t) s.S * s.h_v * s.S, 0.3f);
    else d.state.assign((size_t) s.S * s.h_v * s.S, 0.0f);
    return d;
}

Span half_of(Span s, int which) {   // two spans of one buffer, side by side
    s.count /= 2;
    s.offset += (uint64_t) which * s.count;
    return s;
}
std::vector<float> twice(std::vector<float> v) {
    v.resize(v.size() * 2, -7.0f);
    return v;
}

// The history and the state left in another place, against the same rows in place, bit for bit, and the ones read untouched: 1 row, a window, and more rows than one dispatch takes.
void leaves_apart(Device& dev) {
    for (const Shape& s : kShapes)
        for (const int rows : {1, 8, 16, 37}) {
            const Inputs in = conv_inputs(s, rows, 500 + (uint32_t) rows);
            const StepData d = step_data(s, rows, 600 + (uint32_t) rows, true);
            const size_t y_size = (size_t) rows * s.h_v * s.S;
            Span qkv = upload_floats(dev, in.qkv), w = upload_floats(dev, in.w), h1 = scratch(dev, (size_t) rows * s.C()), h2 = scratch(dev, (size_t) rows * s.C()), hist = upload_floats(dev, in.hist),
                 hists = upload_floats(dev, twice(in.hist));
            Span h = upload_floats(dev, d.h), g = upload_floats(dev, d.gate), b = upload_floats(dev, d.beta), z = upload_floats(dev, d.z), gamma = upload_floats(dev, d.gamma), y1 = scratch(dev, y_size),
                 y2 = scratch(dev, y_size), state = upload_floats(dev, d.state), states = upload_floats(dev, twice(d.state));
            GdnConvSiluL2Args c{.history = hist, .qkv = qkv, .conv_w = w, .h = h1, .rows = rows, .channels = s.C(), .head_dim = s.S, .l2_groups = 2 * s.h_k, .eps = kEps};
            GdnStepNormArgs n{.state = state, .h = h, .gate = g, .beta = b, .z = z, .gamma = gamma, .y = y1, .rows = rows, .h_k = s.h_k, .h_v = s.h_v, .head_dim = s.S, .eps = kEps};
            CHECK(dev.ops().gdn_conv_silu_l2(dev, dev.queue(), c).ok && dev.ops().gdn_step_norm(dev, dev.queue(), n).ok);
            c.history = half_of(hists, 0); c.history_out = half_of(hists, 1); c.h = h2;
            n.state = half_of(states, 0); n.state_out = half_of(states, 1); n.y = y2;
            const Outcome oc = dev.ops().gdn_conv_silu_l2(dev, dev.queue(), c), on = dev.ops().gdn_step_norm(dev, dev.queue(), n);
            CHECK_MSG(oc.ok && on.ok, "%s, %d rows: %s %s", s.name, rows, oc.why.c_str(), on.why.c_str());
            const auto bits = [&](const Span& got, const std::vector<float>& want, const char* what) {
                CHECK_MSG(got.count == want.size() && same_bits(download_floats(dev, got).data(), want.data(), want.size()), "%s, %d rows: %s", s.name, rows, what);
            };
            bits(h2, download_floats(dev, h1), "the conv's output");
            bits(y2, download_floats(dev, y1), "the step's output");
            bits(c.history_out, download_floats(dev, hist), "the history left apart");
            bits(n.state_out, download_floats(dev, state), "the state left apart");
            bits(c.history, in.hist, "the history read was changed");
            bits(n.state, d.state, "the state read was changed");
            // refused: the place it reads, a place that begins inside it, one too small
            c.history_out = c.history;
            n.state_out = n.state;
            const Outcome same_c = dev.ops().gdn_conv_silu_l2(dev, dev.queue(), c), same_n = dev.ops().gdn_step_norm(dev, dev.queue(), n);
            CHECK(!same_c.ok && has(same_c.why, "history_out overlaps") && !same_n.ok && has(same_n.why, "state_out overlaps"));
            n.state_out.offset += n.state.count - 1;
            CHECK(!dev.ops().gdn_step_norm(dev, dev.queue(), n).ok);
            n.state_out = half_of(states, 1);
            n.state_out.count -= 1;
            const Outcome small = dev.ops().gdn_step_norm(dev, dev.queue(), n);
            CHECK(!small.ok && has(small.why, "state_out holds"));
            for (Span* t : {&qkv, &w, &h1, &h2, &hist, &hists, &h, &g, &b, &z, &gamma, &y1, &y2, &state, &states}) dev.free(t->buf);
        }
    std::printf("the history and the state left in another place: the bits of the rows in place, and the ones read untouched\n");
}

int mode_step(Device& dev) {
    if (!op_present(dev, dev.ops().gdn_step_norm != nullptr, "gdn_step_norm")) return 1;
    leaves_apart(dev);
    for (const Shape& s : kShapes)
        for (int rows : {1, 3, 16}) {
            const StepData d = step_data(s, rows, 300 + (uint32_t) rows + (uint32_t) s.h_v, true);
            char label[96];
            std::snprintf(label, sizeof label, "gdn_step_norm %s rows=%d", s.name, rows);
            Span sst = upload_floats(dev, d.state), sh = upload_floats(dev, d.h), sg = upload_floats(dev, d.gate), sb = upload_floats(dev, d.beta),
                 sz = upload_floats(dev, d.z), sgm = upload_floats(dev, d.gamma), sy = scratch(dev, (size_t) rows * s.h_v * s.S);
            const Outcome o = dev.ops().gdn_step_norm(dev, dev.queue(), {.state = sst, .h = sh, .gate = sg, .beta = sb, .z = sz, .gamma = sgm, .y = sy, .rows = rows, .h_k = s.h_k, .h_v = s.h_v, .head_dim = s.S, .eps = kEps});
            CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
            if (o.ok) {
                std::vector<double> st((size_t) d.state.size()), st_alt, y, y_alt;
                for (size_t i = 0; i < st.size(); ++i) st[i] = d.state[i];
                st_alt = st;
                step_ref(s, st, {d.h, d.gate, d.beta, d.z, d.gamma}, rows, false, y);
                step_ref(s, st_alt, {d.h, d.gate, d.beta, d.z, d.gamma}, rows, true, y_alt);
                const std::vector<float> yg = download_floats(dev, sy), sg_ = download_floats(dev, sst);
                const double wy = worst_rel(yg, y), ws = worst_rel(sg_, st), wya = worst_rel(yg, y_alt), wsa = worst_rel(sg_, st_alt);
                CHECK_MSG(wy <= kGdnTol && ws <= kGdnTol, "%s: y %.3g, state %.3g > %.3g", label, wy, ws, kGdnTol);
                CHECK_MSG(wsa > kFalsifierFactor * kGdnTol && wya > kFalsifierFactor * kGdnTol, "%s: decay after the update is not told apart (state %.3g, y %.3g)", label,
                          wsa, wya);
                std::printf("%s: y worst rel %.3g, state %.3g (tolerance %.3g); decay after the update: y %.3g, state %.3g away\n", label, wy, ws, kGdnTol, wya, wsa);
            }
            for (Span* t : {&sst, &sh, &sg, &sb, &sz, &sgm, &sy}) dev.free(t->buf);
        }
    {   // a window of 8 rows equals eight single-row calls, bit for bit (row t sees what row t - 1 left)
        const Shape& s = kShapes[0];
        const int rows = 8;
        const StepData d = step_data(s, rows, 777, true);
        Span w_state = upload_floats(dev, d.state), s_state = upload_floats(dev, d.state);
        Span sh = upload_floats(dev, d.h), sg = upload_floats(dev, d.gate), sb = upload_floats(dev, d.beta), sz = upload_floats(dev, d.z), sgm = upload_floats(dev, d.gamma);
        Span wy = scratch(dev, (size_t) rows * s.h_v * s.S), sy = scratch(dev, (size_t) rows * s.h_v * s.S);
        CHECK(dev.ops().gdn_step_norm(dev, dev.queue(), {.state = w_state, .h = sh, .gate = sg, .beta = sb, .z = sz, .gamma = sgm, .y = wy, .rows = rows, .h_k = s.h_k, .h_v = s.h_v, .head_dim = s.S, .eps = kEps}).ok);
        for (int t = 0; t < rows; ++t) {
            Span h1 = sh, g1 = sg, b1 = sb, z1 = sz, y1 = sy;
            h1.offset = (uint64_t) t * s.C(); h1.count = (uint64_t) s.C();
            g1.offset = (uint64_t) t * s.h_v; g1.count = (uint64_t) s.h_v;
            b1.offset = (uint64_t) t * s.h_v; b1.count = (uint64_t) s.h_v;
            z1.offset = (uint64_t) t * s.h_v * s.S; z1.count = (uint64_t) s.h_v * s.S;
            y1.offset = (uint64_t) t * s.h_v * s.S; y1.count = (uint64_t) s.h_v * s.S;
            CHECK(dev.ops().gdn_step_norm(dev, dev.queue(), {.state = s_state, .h = h1, .gate = g1, .beta = b1, .z = z1, .gamma = sgm, .y = y1, .rows = 1, .h_k = s.h_k, .h_v = s.h_v, .head_dim = s.S, .eps = kEps}).ok);
        }
        const std::vector<float> a = download_floats(dev, wy), b = download_floats(dev, sy), sa = download_floats(dev, w_state), sb2 = download_floats(dev, s_state);
        CHECK_MSG(same_bits(a.data(), b.data(), a.size()) && same_bits(sa.data(), sb2.data(), sa.size()), "a window of 8 rows differs from 8 single-row steps");
        for (Span* t : {&w_state, &s_state, &sh, &sg, &sb, &sz, &sgm, &wy, &sy}) dev.free(t->buf);
        std::printf("a window of 8 rows is bit-identical to 8 single-row steps (state and output)\n");
    }
    {   // refusals
        Span x = scratch(dev, 4096);
        const auto args = [&](int rows, int h_k, int head_dim) {
            return GdnStepNormArgs{.state = x, .h = x, .gate = x, .beta = x, .z = x, .gamma = x, .y = x, .rows = rows, .h_k = h_k, .h_v = 4, .head_dim = head_dim, .eps = kEps};
        };
        struct Refusal { GdnStepNormArgs a; const char* word; };
        for (const Refusal& r : {Refusal{args(0, 2, 128), "rows"}, Refusal{args(1, 3, 128), "h_v"}, Refusal{args(1, 2, 256), "head_dim"}})
            expect_refusal(dev.ops().gdn_step_norm(dev, dev.queue(), r.a), r.word);
        dev.free(x.buf);
    }
    return 0;
}

// state carried across 32 sequential steps of the whole chain (conv, gates, step) against the reference: the drift of the state and the output
// the weights as the pack stores them (BF16 bits), and `w` rounded to them in place: the reference reads what the device reads
std::vector<uint8_t> bf16_pack(std::vector<float>& w) {
    std::vector<uint8_t> bytes(w.size() * 2);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint16_t v = bf16_bits(w[i]);
        std::memcpy(&bytes[i * 2], &v, 2);
        w[i] = bf16_round(w[i]);
    }
    return bytes;
}

// one shape and window size: 32 rows through the three ops against a reference that carries its own state
void drift_case(Device& dev, const Shape& s, int rows) {
    const int steps = 32 / rows;
    Gauss g(900 + (uint32_t) rows);
    Inputs in = conv_inputs(s, rows, 1);   // the history and the weights; the columns change every step
    std::vector<float> wa = gauss_vec(g, (size_t) s.h_v * s.n_embd, 0.05f), wb = gauss_vec(g, (size_t) s.h_v * s.n_embd, 0.05f), dt(s.h_v), ssm_a(s.h_v);
    for (int j = 0; j < s.h_v; ++j) { dt[(size_t) j] = g.uniform(-2.0f, 2.0f); ssm_a[(size_t) j] = -g.uniform(0.05f, 1.0f); }
    const std::vector<uint8_t> ba = bf16_pack(wa), bb = bf16_pack(wb);
    const std::vector<float> gamma = [&] { std::vector<float> v((size_t) s.S); for (float& x : v) x = 1.0f + g.next(0.2f); return v; }();
    Span shist = upload_floats(dev, in.hist), sw = upload_floats(dev, in.w), swa = upload_bytes(dev, ba), swb = upload_bytes(dev, bb), sdt = upload_floats(dev, dt),
         sA = upload_floats(dev, ssm_a), sgm = upload_floats(dev, gamma);
    swa.dtype = swb.dtype = Dtype::BF16;
    swa.count = wa.size();
    swb.count = wb.size();
    Span sstate = upload_floats(dev, std::vector<float>((size_t) s.S * s.h_v * s.S, 0.0f));
    std::vector<double> state((size_t) s.S * s.h_v * s.S, 0.0);
    std::vector<float> hist = in.hist;
    char label[96];
    std::snprintf(label, sizeof label, "gdn drift %s, %d rows a step", s.name, rows);
    double first_y = 0, first_s = 0, last_y = 0, last_s = 0;
    for (int step = 0; step < steps; ++step) {
        const std::vector<float> qkv = gauss_vec(g, (size_t) rows * s.C(), 2.0f), x = gauss_vec(g, (size_t) rows * s.n_embd, 1.0f),
                                 z = gauss_vec(g, (size_t) rows * s.h_v * s.S, 1.0f);
        Span sq = upload_floats(dev, qkv), sx = upload_floats(dev, x), sz = upload_floats(dev, z), sh = scratch(dev, (size_t) rows * s.C()),
             sg = scratch(dev, (size_t) rows * s.h_v), sb = scratch(dev, (size_t) rows * s.h_v), sy = scratch(dev, (size_t) rows * s.h_v * s.S);
        const Outcome a = dev.ops().gdn_conv_silu_l2(dev, dev.queue(), {.history = shist, .qkv = sq, .conv_w = sw, .h = sh, .rows = rows, .channels = s.C(), .head_dim = s.S, .l2_groups = 2 * s.h_k, .eps = kEps});
        const Outcome b = dev.ops().gdn_alpha_beta(dev, dev.queue(), {.x = sx, .w_alpha = swa, .w_beta = swb, .dt = sdt, .ssm_a = sA, .gate = sg, .beta = sb, .rows = rows, .n_embd = s.n_embd, .h_v = s.h_v});
        const Outcome c = dev.ops().gdn_step_norm(dev, dev.queue(), {.state = sstate, .h = sh, .gate = sg, .beta = sb, .z = sz, .gamma = sgm, .y = sy, .rows = rows, .h_k = s.h_k, .h_v = s.h_v, .head_dim = s.S, .eps = kEps});
        CHECK_MSG(a.ok && b.ok && c.ok, "%s step %d: %s %s %s", label, step, a.why.c_str(), b.why.c_str(), c.why.c_str());
        if (!(a.ok && b.ok && c.ok)) break;
        // the reference carries its own state, history and the f32 gate and beta it computed (the ops are held to their own tolerances above),
        // so what drifts here is the recurrence and the chain
        std::vector<double> href, gref, bref, yref;
        std::vector<float> hist_next;
        conv_ref(s, hist, qkv, in.w, rows, ConvVariant::Right, href, &hist_next);
        hist = hist_next;
        ab_ref({s.n_embd, s.h_v, x, wa, wb, dt, ssm_a}, rows, gref, bref);
        std::vector<float> h32(href.begin(), href.end()), g32(gref.begin(), gref.end()), b32(bref.begin(), bref.end());
        step_ref(s, state, {h32, g32, b32, z, gamma}, rows, false, yref);
        const double wy = worst_rel(download_floats(dev, sy), yref), ws = worst_rel(download_floats(dev, sstate), state);
        if (step == 0) { first_y = wy; first_s = ws; }
        last_y = wy;
        last_s = ws;
        if (step == 0 || step == steps - 1 || (step + 1) * rows == 8 || (step + 1) * rows == 16)
            std::printf("%s: after %d rows: y worst rel %.3g, state %.3g\n", label, (step + 1) * rows, wy, ws);
        for (Span* t : {&sq, &sx, &sz, &sh, &sg, &sb, &sy}) dev.free(t->buf);
    }
    CHECK_MSG(last_y <= kGdnDriftTol && last_s <= kGdnDriftTol, "%s: after 32 rows y %.3g, state %.3g > %.3g", label, last_y, last_s, kGdnDriftTol);
    CHECK_MSG(last_s <= std::max(8.0 * first_s, kGdnTol), "%s: the state error grew from %.3g to %.3g", label, first_s, last_s);
    (void) first_y;
    for (Span* t : {&shist, &sw, &swa, &swb, &sdt, &sA, &sgm, &sstate}) dev.free(t->buf);
}

int mode_drift(Device& dev) {
    if (!op_present(dev, dev.ops().gdn_conv_silu_l2 != nullptr, "gdn_conv_silu_l2") || !op_present(dev, dev.ops().gdn_alpha_beta != nullptr, "gdn_alpha_beta") ||
        !op_present(dev, dev.ops().gdn_step_norm != nullptr, "gdn_step_norm"))
        return 1;
    for (const Shape& s : {kShapes[0], kShapes[2]})
        for (int rows : {1, 4}) drift_case(dev, s, rows);
    return 0;
}

// ---- the bits: the recurrence reads its state once a row now, and the bits must not move.
//
// A call of one row walks the state for its kv, as every row did before; a call of many rows walks it for its first row alone. So the same rows, run
// as one call and as single calls, must give the same bits, on the device itself. The order the sums are in shows on these inputs: a column's kv,
// summed on the host in float with std::fma in the shader's order and in the reverse order, differs in more than a tenth of the columns.

/// A case: the shape, the rows of the call, and whether the state leaves apart.
struct BitCase {
    const char* name;
    int S, h_k, h_v, rows;
    bool apart;
    uint32_t seed;
};

/// How the same rows run: as one call, as single calls, as calls of 16.
enum class Way { OneCall, SingleCalls, CallsOf16 };

/// The pad of a buffer before and after the values: the offset of a span is never 0 in this test.
constexpr size_t kPad = 16;
constexpr int kWindow = 16;   // the rows a call of the window comparison takes

/// A buffer of `v` whose span starts at an offset that is not 0: the pads are the marker value, so a shader that wrote over them shows.
Span padded(Device& dev, const std::vector<float>& v) {
    std::vector<float> buf(v.size() + 2 * kPad, -7.0f);
    for (size_t i = 0; i < v.size(); ++i) buf[kPad + i] = v[i];
    const Span all = upload_floats(dev, buf);
    const Span s{all.buf, kPad, v.size(), all.dtype};
    return s;
}

/// The pads of a buffer are still the marker: a shader that wrote over them shows.
bool pads_untouched(Device& dev, const Span& s) {
    const Span all{s.buf, 0, s.count + 2 * kPad, s.dtype};
    const std::vector<float> v = download_floats(dev, all);
    for (size_t i = 0; i < kPad; ++i)
        if (v[i] != -7.0f || v[v.size() - 1 - i] != -7.0f) return false;
    return true;
}

/// The values of a span, put back where they were: the state before the next run.
Outcome put_at(Device& dev, const Span& s, const std::vector<float>& v) {
    return dev.upload(s.buf, s.offset * sizeof(float), v.data(), v.size() * sizeof(float), dev.queue());
}

/// The rows of a span, for a window of rows.
Span rows_of(Span s, int first, int n, uint64_t row_len) {
    s.offset += (uint64_t) first * row_len;
    s.count = (uint64_t) n * row_len;
    return s;
}

/// The values of two vectors that are not the same bit for bit.
size_t bit_diff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = 0, m = std::min(a.size(), b.size());
    for (size_t i = 0; i < m; ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
    return n + (a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}

/// The columns whose kv, summed in float with std::fma in the shader's order (the state's rows in turn) and in the reverse order, differ.
size_t order_visible(const Shape& s, const std::vector<float>& state, const std::vector<float>& h) {
    const int S = s.S, V = s.h_v;
    size_t differ = 0;
    for (int head = 0; head < V; ++head)
        for (int j = 0; j < S; ++j) {
            float fwd = 0.0f, rev = 0.0f;
            for (int i = 0; i < S; ++i) fwd = std::fma(state[((size_t) i * V + head) * S + j], h[(size_t) (s.h_k + head % s.h_k) * S + i], fwd);
            for (int i = S - 1; i >= 0; --i) rev = std::fma(state[((size_t) i * V + head) * S + j], h[(size_t) (s.h_k + head % s.h_k) * S + i], rev);
            if (std::memcmp(&fwd, &rev, sizeof(float)) != 0) ++differ;
        }
    return differ;
}

struct Run {   // the y and the state a run leaves
    std::vector<float> y, state;
};

/// The rows of a case, run as one call, as single calls and as calls of 16: the y and the state must be the same bits.
void bits_case(Device& dev, const BitCase& c) {
    const Shape s{c.name, c.S, c.h_k, c.h_v, 0};
    const StepData d = step_data(s, c.rows, c.seed, true);
    const size_t y_size = (size_t) c.rows * c.h_v * c.S;
    Span st = padded(dev, d.state), sto = padded(dev, d.state), h = padded(dev, d.h), g = padded(dev, d.gate), b = padded(dev, d.beta), z = padded(dev, d.z),
         gm = padded(dev, d.gamma), y = padded(dev, std::vector<float>(y_size));
    const GdnStepNormArgs a{.state = st, .h = h, .gate = g, .beta = b, .z = z, .gamma = gm, .y = y, .rows = c.rows, .h_k = c.h_k, .h_v = c.h_v, .head_dim = c.S, .eps = kEps};
    const auto call = [&](int first, int n) {
        GdnStepNormArgs w = a;
        w.rows = n;
        w.h = rows_of(h, first, n, (uint64_t) s.C());
        w.gate = rows_of(g, first, n, (uint64_t) c.h_v);
        w.beta = rows_of(b, first, n, (uint64_t) c.h_v);
        w.z = rows_of(z, first, n, (uint64_t) c.h_v * c.S);
        w.y = rows_of(y, first, n, (uint64_t) c.h_v * c.S);
        const Outcome o = dev.ops().gdn_step_norm(dev, dev.queue(), w);
        CHECK_MSG(o.ok, "%s: %d rows at %d: %s", c.name, n, first, o.why.c_str());
    };
    const auto run = [&](Way way) {
        CHECK(put_at(dev, st, d.state).ok);
        const int step = way == Way::OneCall ? c.rows : way == Way::SingleCalls ? 1 : kWindow;
        for (int first = 0; first < c.rows; first += step) call(first, std::min(step, c.rows - first));
        return Run{download_floats(dev, y), download_floats(dev, st)};
    };
    const Run one = run(Way::OneCall), single = run(Way::SingleCalls), win = run(Way::CallsOf16);
    CHECK_MSG(bit_diff(one.y, single.y) == 0 && bit_diff(one.y, win.y) == 0, "%s: %d rows: the single calls differ in %zu y values, the calls of 16 in %zu", c.name, c.rows,
              bit_diff(one.y, single.y), bit_diff(one.y, win.y));
    CHECK_MSG(bit_diff(one.state, single.state) == 0 && bit_diff(one.state, win.state) == 0, "%s: %d rows: the state of the single calls differs in %zu values, of the calls of 16 in %zu",
              c.name, c.rows, bit_diff(one.state, single.state), bit_diff(one.state, win.state));
    CHECK_MSG(pads_untouched(dev, y) && pads_untouched(dev, st), "%s: %d rows: the pads around an output were written", c.name, c.rows);
    if (c.apart) {   // the state left apart: the same bits as in place, and the state read untouched
        CHECK(put_at(dev, st, d.state).ok);
        GdnStepNormArgs w = a;
        w.state_out = sto;
        const Outcome o = dev.ops().gdn_step_norm(dev, dev.queue(), w);
        CHECK_MSG(o.ok, "%s: %d rows apart: %s", c.name, c.rows, o.why.c_str());
        const std::vector<float> ya = download_floats(dev, y), sa = download_floats(dev, sto);
        CHECK_MSG(bit_diff(one.y, ya) == 0 && bit_diff(one.state, sa) == 0, "%s: %d rows apart: y differs in %zu values, the state in %zu", c.name, c.rows, bit_diff(one.y, ya),
                  bit_diff(one.state, sa));
        CHECK_MSG(bit_diff(d.state, download_floats(dev, st)) == 0, "%s: %d rows apart: the state read was changed", c.name, c.rows);
        CHECK_MSG(pads_untouched(dev, sto), "%s: %d rows apart: the pads around the state left apart were written", c.name, c.rows);
    }
    const size_t columns = (size_t) c.S * c.h_v, differ = order_visible(s, d.state, d.h);
    CHECK_MSG(differ * 10 > columns, "%s: the order of the sums shows in %zu of %zu columns only", c.name, differ, columns);
    std::printf("%s: %d rows: one call, %d single calls and %d calls of 16: the same bits (y %zu values, the state %zu); the order shows in %zu of %zu columns\n", c.name, c.rows, c.rows,
                (c.rows + kWindow - 1) / kWindow, one.y.size(), one.state.size(), differ, columns);
    for (Span* t : {&st, &sto, &h, &g, &b, &z, &gm, &y}) dev.free(t->buf);
}

int mode_bits(Device& dev) {
    if (!op_present(dev, dev.ops().gdn_step_norm != nullptr, "gdn_step_norm")) return 1;
    // the rows, the shapes (S = 128 and an S that is not a multiple of 8, one head and the model's heads), and the state in place and left apart
    const int shapes[][3] = {{128, 16, 32}, {100, 2, 4}, {128, 1, 1}};
    const char* names[] = {"a3b", "S=100", "one head"};
    const std::vector<int> rows{2, 3, 16, 17, 128, 512}, apart_rows{3, 17, 128};
    uint32_t seed = 11;
    for (int sh = 0; sh < 3; ++sh)
        for (int apart = 0; apart < 2; ++apart)
            for (int r : apart == 0 ? rows : apart_rows) {
                char name[64];
                std::snprintf(name, sizeof name, "%s %d rows%s", names[sh], r, apart == 0 ? "" : " apart");
                bits_case(dev, BitCase{name, shapes[sh][0], shapes[sh][1], shapes[sh][2], r, apart != 0, seed++});
            }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    static const vkt::Mode modes[] = {
        {"conv", mode_conv},
        {"ab", mode_ab},
        {"step", mode_step},
        {"drift", mode_drift},
        {"bits", mode_bits},
    };
    return vkt::run_modes(argc, argv, "vulkan_gdn_test", "usage: vulkan_gdn_test conv | ab | step | drift | bits\n", modes);
}

// src/spec/dspark_forward.cpp - see dspark_forward.hpp.
#include "spec/dspark_forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

namespace basalt::spec {

namespace {

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// y[r, out] = x[r, in] W^T, W BF16 [out, in]
void linear(const uint16_t* w, int out_n, int in_n, const float* x, int rows, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * in_n;
        float* yr = y + (size_t) r * out_n;
        for (int o = 0; o < out_n; ++o) {
            const uint16_t* wo = w + (size_t) o * in_n;
            double acc = 0;
            for (int j = 0; j < in_n; ++j) acc += (double) xr[j] * (double) bf16_to_f32(wo[j]);
            yr[o] = (float) acc;
        }
    }
}

void rms(const float* x, const uint16_t* w, int n, double eps, float* y) {
    double ss = 0;
    for (int j = 0; j < n; ++j) ss += (double) x[j] * x[j];
    double sc = 1.0 / std::sqrt(ss / n + eps);
    for (int j = 0; j < n; ++j) y[j] = (float) ((double) x[j] * sc * (double) bf16_to_f32(w[j]));
}

void rms_rows(float* x, const uint16_t* w, int rows, int n, double eps) {
    std::vector<float> t(n);
    for (int r = 0; r < rows; ++r) {
        rms(x + (size_t) r * n, w, n, eps, t.data());
        std::copy(t.begin(), t.end(), x + (size_t) r * n);
    }
}

// NeoX RoPE on each head of a row of heads
void rope(float* x, int heads, int hd, int64_t pos, double theta) {
    for (int h = 0; h < heads; ++h) {
        float* v = x + (size_t) h * hd;
        for (int j = 0; j < hd / 2; ++j) {
            double f = std::pow(theta, -2.0 * j / hd);
            double a = pos * f, c = std::cos(a), s = std::sin(a);
            float x1 = v[j], x2 = v[j + hd / 2];
            v[j] = (float) (x1 * c - x2 * s);
            v[j + hd / 2] = (float) (x2 * c + x1 * s);
        }
    }
}

float shared_at(const void* p, bool bf16, size_t i) {
    return bf16 ? bf16_to_f32(((const uint16_t*) p)[i]) : ((const float*) p)[i];
}

}  // namespace

struct DSparkImpl {
    DSparkConfig cfg;
    DSparkShape shape;
    SharedHead shared;
    std::map<std::string, std::vector<uint16_t>> w;
    std::map<int64_t, std::vector<float>> ctx;   // committed context: position -> tap row
    std::vector<float> hidden, base;
    const uint16_t* get(const std::string& n) const { return w.at(n).data(); }
};

DSparkCpuDrafter::DSparkCpuDrafter() : impl_(new DSparkImpl) {}
DSparkCpuDrafter::~DSparkCpuDrafter() {}
const DrafterDecl& DSparkCpuDrafter::decl() const { return impl_->cfg.decl; }
int DSparkCpuDrafter::tap_width() const { return (int) impl_->cfg.decl.tap_layers.size() * impl_->cfg.hidden; }
const std::vector<float>& DSparkCpuDrafter::last_hidden() const { return impl_->hidden; }
const std::vector<float>& DSparkCpuDrafter::last_base_logits() const { return impl_->base; }
int DSparkCpuDrafter::block_rows() const {
    return impl_->shape.sample_from_anchor ? impl_->cfg.decl.block_size : impl_->cfg.decl.block_size + 1;
}

std::unique_ptr<DSparkCpuDrafter> DSparkCpuDrafter::load(const DSparkDrafter& d, const SharedHead& sh, std::string& err) {
    if (sh.vocab != d.cfg.vocab || sh.hidden != d.cfg.hidden || !sh.embed || !sh.lm_head) {
        err = "dspark: the shared embedding and head do not match the drafter";
        return nullptr;
    }
    std::unique_ptr<DSparkCpuDrafter> p(new DSparkCpuDrafter);
    p->impl_->cfg = d.cfg;
    p->impl_->shape = d.shape;
    p->impl_->shared = sh;
    FILE* f = std::fopen(d.weights_path.c_str(), "rb");
    if (!f) { err = "dspark: cannot open " + d.weights_path; return nullptr; }
    for (const auto& t : d.tensors) {
        if (t.dtype != "BF16") continue;
        std::vector<uint16_t> v((size_t) ((t.end - t.begin) / 2));
        if (std::fseek(f, (long) (d.data_offset + t.begin), SEEK_SET) != 0 ||
            std::fread(v.data(), 2, v.size(), f) != v.size()) {
            std::fclose(f);
            err = "dspark: short read of " + t.name;
            return nullptr;
        }
        p->impl_->w[t.name] = std::move(v);
    }
    std::fclose(f);
    return p;
}

bool DSparkCpuDrafter::commit(const float* taps, int n_rows, int64_t pos0, std::string& err) {
    if (n_rows <= 0 || pos0 < 0 || !taps) { err = "dspark commit: bad rows"; return false; }
    int tw = tap_width();
    for (int r = 0; r < n_rows; ++r)
        impl_->ctx[pos0 + r] = std::vector<float>(taps + (size_t) r * tw, taps + (size_t) (r + 1) * tw);
    return true;
}

// block attention of every row and head over the context in its window and the block (causal or not)
struct AttnBufs {
    const std::vector<float> *q, *kb, *vb, *kc, *vc;
    std::vector<float>* att;
};

static void attend(DSparkImpl& m, const std::vector<int64_t>& cpos, int64_t pos, int B, AttnBufs bufs) {
    const std::vector<float>&q = *bufs.q, &kb = *bufs.kb, &vb = *bufs.vb, &kc = *bufs.kc, &vc = *bufs.vc;
    std::vector<float>& att = *bufs.att;
    const DSparkConfig& c = m.cfg;
    const DSparkShape& s = m.shape;
    const int hd = c.head_dim, nh = c.heads, nkv = c.kv_heads, C = (int) cpos.size();
    const double scale = 1.0 / std::sqrt((double) hd);
    const int rep = nh / nkv;
    for (int r = 0; r < B; ++r) {
        for (int h = 0; h < nh; ++h) {
        const int kvh = h / rep;
        const float* qh = q.data() + ((size_t) r * nh + h) * hd;
        std::vector<double> sc;
        std::vector<const float*> vs;
        for (int j = 0; j < C; ++j) {
            if (s.sliding_window > 0 && cpos[j] <= pos + r - s.sliding_window) continue;
            const float* k = kc.data() + ((size_t) j * nkv + kvh) * hd;
            double d = 0;
            for (int e = 0; e < hd; ++e) d += (double) qh[e] * k[e];
            sc.push_back(d * scale);
            vs.push_back(vc.data() + ((size_t) j * nkv + kvh) * hd);
        }
        for (int b = 0; b < B; ++b) {
            if (s.causal && b > r) continue;
            const float* k = kb.data() + ((size_t) b * nkv + kvh) * hd;
            double d = 0;
            for (int e = 0; e < hd; ++e) d += (double) qh[e] * k[e];
            sc.push_back(d * scale);
            vs.push_back(vb.data() + ((size_t) b * nkv + kvh) * hd);
        }
        double mx = *std::max_element(sc.begin(), sc.end()), sum = 0;
        for (double& z : sc) { z = std::exp(z - mx); sum += z; }
        float* oh = att.data() + ((size_t) r * nh + h) * hd;
        for (int e = 0; e < hd; ++e) {
            double acc = 0;
            for (size_t z = 0; z < sc.size(); ++z) acc += sc[z] / sum * vs[z][e];
            oh[e] = (float) acc;
        }
        }
    }
}

// one draft layer l over the block, with the normed context t [C, H] at positions cpos
static void draft_layer(DSparkImpl& m, int l, const std::vector<float>& t, const std::vector<int64_t>& cpos, int64_t pos, int B,
                 std::vector<float>& x) {
    const DSparkConfig& c = m.cfg;
    const DSparkShape& s = m.shape;
    const int H = c.hidden, hd = c.head_dim, nh = c.heads, nkv = c.kv_heads, I = s.intermediate;
    const int C = (int) cpos.size();
    std::vector<float> y((size_t) B * H), q((size_t) B * nh * hd), kb((size_t) B * nkv * hd), vb((size_t) B * nkv * hd);
    std::vector<float> kc((size_t) C * nkv * hd), vc((size_t) C * nkv * hd), att((size_t) B * nh * hd), o((size_t) B * H);
    std::vector<float> g((size_t) B * I), u((size_t) B * I);
        std::string p = "layers." + std::to_string(l) + ".";
        for (int r = 0; r < B; ++r)
            rms(x.data() + (size_t) r * H, m.get(p + "input_layernorm.weight"), H, s.rms_eps, y.data() + (size_t) r * H);
        linear(m.get(p + "self_attn.q_proj.weight"), nh * hd, H, y.data(), B, q.data());
        linear(m.get(p + "self_attn.k_proj.weight"), nkv * hd, H, y.data(), B, kb.data());
        linear(m.get(p + "self_attn.v_proj.weight"), nkv * hd, H, y.data(), B, vb.data());
        linear(m.get(p + "self_attn.k_proj.weight"), nkv * hd, H, t.data(), C, kc.data());
        linear(m.get(p + "self_attn.v_proj.weight"), nkv * hd, H, t.data(), C, vc.data());
        for (int r = 0; r < B; ++r) {
            rms_rows(q.data() + (size_t) r * nh * hd, m.get(p + "self_attn.q_norm.weight"), nh, hd, s.rms_eps);
            rms_rows(kb.data() + (size_t) r * nkv * hd, m.get(p + "self_attn.k_norm.weight"), nkv, hd, s.rms_eps);
            rope(q.data() + (size_t) r * nh * hd, nh, hd, pos + r, s.rope_theta);
            rope(kb.data() + (size_t) r * nkv * hd, nkv, hd, pos + r, s.rope_theta);
        }
        for (int j = 0; j < C; ++j) {
            rms_rows(kc.data() + (size_t) j * nkv * hd, m.get(p + "self_attn.k_norm.weight"), nkv, hd, s.rms_eps);
            rope(kc.data() + (size_t) j * nkv * hd, nkv, hd, cpos[j], s.rope_theta);
        }
        attend(m, cpos, pos, B, AttnBufs{&q, &kb, &vb, &kc, &vc, &att});
        linear(m.get(p + "self_attn.o_proj.weight"), H, nh * hd, att.data(), B, o.data());
        for (size_t j = 0; j < x.size(); ++j) x[j] += o[j];
        for (int r = 0; r < B; ++r)
            rms(x.data() + (size_t) r * H, m.get(p + "post_attention_layernorm.weight"), H, s.rms_eps, y.data() + (size_t) r * H);
        linear(m.get(p + "mlp.gate_proj.weight"), I, H, y.data(), B, g.data());
        linear(m.get(p + "mlp.up_proj.weight"), I, H, y.data(), B, u.data());
        for (size_t j = 0; j < g.size(); ++j) {
            double z = g[j];
            g[j] = (float) (z / (1.0 + std::exp(-z)) * u[j]);
        }
        linear(m.get(p + "mlp.down_proj.weight"), H, I, g.data(), B, o.data());
        for (size_t j = 0; j < x.size(); ++j) x[j] += o[j];
    }

// base logits of the draft rows through the target's head, then the Markov chain and the confidence head
static void draft_heads(DSparkImpl& m, int32_t anchor, DraftBlock& out) {
    const DSparkConfig& c = m.cfg;
    const DSparkShape& s = m.shape;
    const int H = c.hidden, V = c.vocab, drafts = c.decl.block_size;
    const int first = s.sample_from_anchor ? 0 : 1;
    m.base.assign((size_t) drafts * V, 0.0f);
    for (int i = 0; i < drafts; ++i) {
        const float* hr = m.hidden.data() + (size_t) (first + i) * H;
        for (int v = 0; v < V; ++v) {
            double acc = 0;
            for (int j = 0; j < H; ++j) acc += (double) hr[j] * shared_at(m.shared.lm_head, m.shared.lm_head_bf16, (size_t) v * H + j);
            m.base[(size_t) i * V + v] = (float) acc;
        }
    }
    int prev = anchor;
    const int R = c.markov_rank;
    for (int i = 0; i < drafts; ++i) {
        std::vector<float> mk(R > 0 ? R : 1, 0.0f);
        if (R > 0)
            for (int j = 0; j < R; ++j) mk[j] = bf16_to_f32(m.get("markov_head.markov_w1.weight")[(size_t) prev * R + j]);
        int best = 0;
        double bestv = -1e300;
        std::vector<float> bias(R > 0 ? V : 0);
        if (R > 0) linear(m.get("markov_head.markov_w2.weight"), V, R, mk.data(), 1, bias.data());
        for (int v = 0; v < V; ++v) {
            double z = m.base[(size_t) i * V + v] + (R > 0 ? bias[v] : 0.0);
            if (z > bestv) { bestv = z; best = v; }
        }
        out.tokens.push_back(best);
        if (c.confidence_head) {
            const float* hr = m.hidden.data() + (size_t) (first + i) * H;
            const uint16_t* cw = m.get("confidence_head.proj.weight");
            double z = bf16_to_f32(m.get("confidence_head.proj.bias")[0]);
            for (int j = 0; j < H; ++j) z += (double) hr[j] * bf16_to_f32(cw[j]);
            if (c.confidence_with_markov)
                for (int j = 0; j < R; ++j) z += (double) mk[j] * bf16_to_f32(cw[H + j]);
            out.confidence.push_back((float) (1.0 / (1.0 + std::exp(-z))));
        }
        prev = best;
    }
}

bool DSparkCpuDrafter::draft(int32_t anchor, int64_t pos, DraftBlock& out, std::string& err) {
    DSparkImpl& m = *impl_;
    const DSparkConfig& c = m.cfg;
    const DSparkShape& s = m.shape;
    const int H = c.hidden, V = c.vocab, taps = (int) c.decl.tap_layers.size();
    const int B = block_rows();
    out = DraftBlock{};
    if (anchor < 0 || anchor >= V) { err = "dspark draft: anchor out of range"; return false; }
    if (pos <= 0) { err = "dspark draft: no context before the block"; return false; }
    // rows at or past the anchor belong to drafts that were not accepted
    m.ctx.erase(m.ctx.lower_bound(pos), m.ctx.end());
    std::vector<int64_t> cpos;
    for (auto it = m.ctx.begin(); it != m.ctx.end() && it->first < pos; ++it)
        if (s.sliding_window <= 0 || it->first >= pos - s.sliding_window) cpos.push_back(it->first);
    if (cpos.empty()) { err = "dspark draft: no committed context"; return false; }
    const int C = (int) cpos.size();
    std::vector<float> taps_in((size_t) C * taps * H), t((size_t) C * H);
    for (int j = 0; j < C; ++j)
        std::copy(m.ctx[cpos[j]].begin(), m.ctx[cpos[j]].end(), taps_in.begin() + (size_t) j * taps * H);
    linear(m.get("fc.weight"), H, taps * H, taps_in.data(), C, t.data());
    rms_rows(t.data(), m.get("hidden_norm.weight"), C, H, s.rms_eps);

    std::vector<float> x((size_t) B * H);
    for (int r = 0; r < B; ++r) {
        int tok = r == 0 ? anchor : c.mask_token_id;
        if (tok < 0 || tok >= V) { err = "dspark draft: mask token out of range"; return false; }
        for (int j = 0; j < H; ++j)
            x[(size_t) r * H + j] = shared_at(m.shared.embed, m.shared.embed_bf16, (size_t) tok * H + j);
    }

    for (int l = 0; l < c.layers; ++l) draft_layer(m, l, t, cpos, pos, B, x);
    m.hidden.assign((size_t) B * H, 0.0f);
    for (int r = 0; r < B; ++r) rms(x.data() + (size_t) r * H, m.get("norm.weight"), H, s.rms_eps, m.hidden.data() + (size_t) r * H);

    draft_heads(m, anchor, out);
    return true;
}


}  // namespace basalt::spec

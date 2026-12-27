// tests/spec/verify_rows_test.cpp - attention_rows, the rows of a verify window through one attention branch, on global
// and sliding-window layers, with and without RoPE. Checks that do not depend on how the reference loops: causality (a
// row's output does not change when the inputs of later rows change, and does change when an earlier row's input
// changes), the cache rows written, the decode step for a single row, and the refusals.
#include "spec/verify_rows.hpp"
#include "models/ergo/ref_ops.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace ref = basalt::models::ergo::ref;

namespace {

struct ErgoStep {
    const ref::AttnWeights* a;
    void operator()(const float* x, int pos, const basalt::spec::KvRows& kv, float* out) const {
        ref::attention_branch(*a, x, kv.k, kv.v, pos, out);
    }
};
ErgoStep step_for(const ref::AttnWeights& a) { return ErgoStep{&a}; }

int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

uint16_t to_bf16(float f) {
    const float b = ref::bf16_round(f);
    uint32_t u;
    std::memcpy(&u, &b, 4);
    return (uint16_t) (u >> 16);
}

struct Case {
    ref::AttnWeights a;
    std::vector<uint16_t> qkv, wo;
    std::vector<float> qn, kn, prefix_k, prefix_v, xin;
    int hidden = 32, nk = 16, rows_total = 0, pos0 = 0;
};

Case make_case(int window, bool rope, int pos0, int n, unsigned seed) {
    Case c;
    c.pos0 = pos0;
    const int heads = 4, kv = 2, hd = 8;
    c.rows_total = pos0 + n + 2;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int nq = heads * hd;
    c.qkv.resize((size_t) (nq + 2 * c.nk) * c.hidden);
    c.wo.resize((size_t) c.hidden * nq);
    for (auto& v : c.qkv) v = to_bf16(nd(rng));
    for (auto& v : c.wo) v = to_bf16(nd(rng));
    c.qn.assign(hd, 1.0f);
    c.kn.assign(hd, 1.0f);
    c.a.hidden = c.hidden; c.a.n_heads = heads; c.a.n_kv = kv; c.a.head_dim = hd; c.a.window = window; c.a.rope = rope;
    c.a.eps = 1e-6; c.a.theta = 10000.0;
    c.prefix_k.assign((size_t) c.rows_total * c.nk, 0.0f);
    c.prefix_v.assign(c.prefix_k.size(), 0.0f);
    c.xin.resize((size_t) (pos0 + n) * c.hidden);
    for (auto& v : c.xin) v = ref::bf16_round(nd(rng));
    return c;
}

void bind(Case& c) {
    c.a.qkv = c.qkv.data(); c.a.q_norm = c.qn.data(); c.a.k_norm = c.kn.data(); c.a.wo = c.wo.data();
    std::vector<float> tmp(c.hidden);
    for (int p = 0; p < c.pos0; ++p)
        ref::attention_branch(c.a, c.xin.data() + (size_t) p * c.hidden, c.prefix_k.data(), c.prefix_v.data(), p,
                              tmp.data());
}

std::vector<float> rows_out(Case& c, const std::vector<float>& xin, int n, std::vector<float>& k, std::vector<float>& v) {
    k = c.prefix_k;
    v = c.prefix_v;
    std::vector<float> out((size_t) n * c.hidden, 0.0f);
    std::string err;
    expect(basalt::spec::attention_rows(step_for(c.a), c.a.hidden, xin.data() + (size_t) c.pos0 * c.hidden, n, basalt::spec::KvRows{k.data(), v.data(), c.rows_total}, c.pos0,
                                        out.data(), err),
           "attention_rows runs");
    return out;
}

void test_causality(int window, bool rope) {
    const int n = 6;
    Case c = make_case(window, rope, 3, n, 11 + (unsigned) window);
    bind(c);
    std::vector<float> k, v;
    const std::vector<float> base = rows_out(c, c.xin, n, k, v);
    const std::string tag = "window " + std::to_string(window) + " rope " + std::to_string(rope);
    for (int m = 1; m < n; ++m) {
        // change the input of row m only
        std::vector<float> alt = c.xin;
        for (int j = 0; j < c.hidden; ++j) alt[(size_t) (c.pos0 + m) * c.hidden + (size_t) j] += 0.75f;
        std::vector<float> k2, v2;
        const std::vector<float> got = rows_out(c, alt, n, k2, v2);
        int before = 0, after = 0;
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < c.hidden; ++j)
                before += base[(size_t) r * c.hidden + (size_t) j] != got[(size_t) r * c.hidden + (size_t) j];
        for (int r = m; r < n; ++r)
            for (int j = 0; j < c.hidden; ++j)
                after += base[(size_t) r * c.hidden + (size_t) j] != got[(size_t) r * c.hidden + (size_t) j];
        expect(before == 0, tag + ": rows before " + std::to_string(m) + " ignore the change at row " + std::to_string(m));
        expect(after > 0, tag + ": row " + std::to_string(m) + " or a later row sees the change at row " + std::to_string(m));
    }
    // the cache rows past the window are untouched, and the rows inside it are written
    int untouched = 0, written = 0;
    for (int p = c.pos0 + n; p < c.rows_total; ++p)
        for (int j = 0; j < c.nk; ++j) {
            const size_t at = (size_t) p * c.nk + (size_t) j;
            untouched += k[at] != c.prefix_k[at] || v[at] != c.prefix_v[at];
        }
    for (int p = c.pos0; p < c.pos0 + n; ++p)
        for (int j = 0; j < c.nk; ++j) written += k[(size_t) p * c.nk + (size_t) j] != 0.0f;
    expect(untouched == 0, tag + ": cache rows past the window untouched");
    expect(written > 0, tag + ": cache rows of the window written");
}

void test_refusals() {
    Case c = make_case(0, false, 3, 4, 21);
    bind(c);
    std::vector<float> k = c.prefix_k, v = c.prefix_v, out(4 * 32, -7.0f);
    const float* x = c.xin.data() + 3 * 32;
    std::string err;
    expect(!basalt::spec::attention_rows(step_for(c.a), c.a.hidden, x, 0, basalt::spec::KvRows{k.data(), v.data(), c.rows_total}, 3, out.data(), err) && !err.empty(),
           "refuses n = 0");
    expect(!basalt::spec::attention_rows(step_for(c.a), c.a.hidden, x, 4, basalt::spec::KvRows{k.data(), v.data(), c.rows_total}, -1, out.data(), err), "refuses pos < 0");
    expect(!basalt::spec::attention_rows(step_for(c.a), c.a.hidden, x, 4, basalt::spec::KvRows{k.data(), v.data(), 0}, 3, out.data(), err), "refuses empty cache");
    expect(!basalt::spec::attention_rows(step_for(c.a), c.a.hidden, nullptr, 4, basalt::spec::KvRows{k.data(), v.data(), c.rows_total}, 3, out.data(), err), "refuses null x");
    expect(!basalt::spec::attention_rows(step_for(c.a), c.a.hidden, x, 4, basalt::spec::KvRows{k.data(), v.data(), c.rows_total}, c.rows_total - 3, out.data(), err),
           "refuses a window past the cache");
    expect(k == c.prefix_k && v == c.prefix_v, "a refusal writes nothing to the caches");
    expect(basalt::spec::attention_rows(step_for(c.a), c.a.hidden, x, 4, basalt::spec::KvRows{k.data(), v.data(), c.rows_total}, c.rows_total - 4, out.data(), err),
           "a window that ends at the last cache row is allowed");
}


void test_other_model() {
    // a model that is not Ergo: out[j] = x[j] + pos, its position added to every element
    const int hidden = 3, n = 4, pos0 = 5, cap = 16;
    std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<float> k(cap, 0.0f), v(cap, 0.0f), out((size_t) n * hidden, 0.0f);
    std::string err;
    std::vector<int> seen;
    auto step = [&](const float* xr, int pos, const basalt::spec::KvRows&, float* o) {
        seen.push_back(pos);
        for (int j = 0; j < hidden; ++j) o[j] = xr[j] + (float) pos;
    };
    expect(basalt::spec::attention_rows(step, hidden, x.data(), n, basalt::spec::KvRows{k.data(), v.data(), cap}, pos0,
                                        out.data(), err),
           "a non-Ergo step runs");
    expect(seen == std::vector<int>({5, 6, 7, 8}), "rows run at pos .. pos + n - 1 in order");
    bool ok = true;
    for (int r = 0; r < n; ++r)
        for (int j = 0; j < hidden; ++j) ok = ok && out[(size_t) r * hidden + j] == x[(size_t) r * hidden + j] + (float) (pos0 + r);
    expect(ok, "each row's output is its step's output");
    expect(!basalt::spec::attention_rows(step, 0, x.data(), n, basalt::spec::KvRows{k.data(), v.data(), cap}, pos0, out.data(), err),
           "refuses hidden 0");
}

}  // namespace

int main() {
    test_causality(0, false);
    test_causality(3, true);
    test_causality(4, true);
    test_refusals();
    test_other_model();
    std::printf("verify_rows_test: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}

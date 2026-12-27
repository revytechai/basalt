// tests/offload/dflash2_ref_test.cpp - the DFlash 2 drafter in double (dflash2_ref.hpp) against what is known without it: its small parts by hand, a whole layer worked out from the
// stored matrices by another form of the rotation, the selector's walk by counting, and the rules a causal, windowed, position-relative drafter must keep. Host only.
#include "dflash2_pack.hpp"
#include "dflash2_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <initializer_list>

namespace q4 = basalt::models::qwen4a3b;
namespace core = basalt::core;
using namespace dflash2_pack;
using Row = std::vector<double>;
using dflash2_ref::Rows;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL %s\n", what.c_str());
    ++g_fail;
}
double apart(const Row& a, const Row& b) {
    if (a.size() != b.size()) return INFINITY;
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = std::fabs(a[i] - b[i]) <= d ? d : std::fabs(a[i] - b[i]);
    return d;
}
double apart(const Rows& a, const Rows& b) {
    if (a.size() != b.size()) return INFINITY;
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, apart(a[i], b[i]));
    return d;
}
Row noise(int seed, size_t n) {
    std::mt19937 rng((unsigned) seed);
    std::normal_distribution<double> d(0.0, 1.0);
    Row r(n);
    for (double& x : r) x = d(rng);
    return r;
}
Row embedding(int32_t id) { return noise(1000 + id, (size_t) N); }
Row scores(const Row& row) {   // a head of its own row a token
    Row s;
    for (int id = 0; id < VOCAB; ++id) {
        const Row w = noise(5000 + id, (size_t) N);
        double dot = 0;
        for (size_t i = 0; i < w.size(); ++i) dot += w[i] * row[i];
        s.push_back(dot / 16);
    }
    return s;
}
Row taps(int token) { return noise(9000 + token, (size_t) (N * TAPS)); }

void silence(Drafter& d, std::initializer_list<const char*> names) {
    for (const char* name : names) {
        const Tensor& t = d.tensors.at(name);
        std::fill_n(d.section.begin() + (std::ptrdiff_t) t.offset, t.bytes, (uint8_t) 0);
    }
}

dflash2_ref::Drafter ready(const Files& files, const Drafter& d, const std::map<std::string, std::string>& instead = {}, const std::vector<int32_t>& listed = {}) {
    static int n = 0;
    const std::string tag = std::to_string(n++), meta = d.meta(instead);
    core::Json j;
    std::string err;
    q4::Dflash2Weights w;
    dflash2_ref::Drafter ref;
    ref.embed = embedding;
    ref.head = scores;
    const core::FileRange list = listed.empty() ? core::FileRange{} : files.section("list" + tag, listed.data(), listed.size() * 4);
    check(core::parse_json(meta.data(), meta.size(), j, err) && w.open(j, files.section("pack" + tag, d.section.data(), d.section.size()), list, {N, LAYERS_OF_TARGET, VOCAB}, err) && ref.load(w, err),
          "the drafter opens: " + err);
    return ref;
}

void parts_by_hand() {
    check(apart(dflash2_ref::rms_norm({3, 4}, {1, 2}, 0), {3 / std::sqrt(12.5), 8 / std::sqrt(12.5)}) < 1e-15, "the norm");
    check(apart(dflash2_ref::rms_norm({9, 0, 0}, {5, 5}, 4, 1), {0, 0}) == 0, "the norm from the second value on");
    Row head{1, 0, 0, 1};   // pairs (0, 2) at one radian a position and (1, 3) at a hundredth
    dflash2_ref::rotate(head, 10000, 3);
    check(apart(head, {std::cos(3.0), -std::sin(0.03), std::sin(3.0), std::cos(0.03)}) < 1e-15, "the rotation");
    // four values wide in groups of two; base and dynamic parts are read apart by their size
    const Rows x{{1, 2, 3, 4}, {5, 6, 7, 8}}, dyn{{10, 20, 30, 40, 50, 60, 70, 80}, {1, 2, 3, 4, 5, 6, 7, 8}};
    const Row base{.1, .2, .3, .4, .5, .6, .7, .8, .01, .02, .03, .04, .05, .06, .07, .08};
    check(apart(dflash2_ref::convolve(x, dyn, base, 0, 2), {{10.1, 20.4, 60.9, 81.6}, {1.1 * 5 + 3.5 * 1, 1.2 * 6 + 3.6 * 2, 2.3 * 7 + 4.7 * 3, 2.4 * 8 + 4.8 * 4}}) < 1e-12, "the convolution before");
    check(apart(dflash2_ref::convolve(x, dyn, base, 1, 2), {{50.01, 100.04, 180.09, 240.16}, {5.01 * 5 + 7.05 * 1, 5.02 * 6 + 7.06 * 2, 6.03 * 7 + 8.07 * 3, 6.04 * 8 + 8.08 * 4}}) < 1e-12,
          "the convolution after");
}

// The stored matrices, read from the pack's own values.
struct Stored {
    const Drafter& d;
    double at(const std::string& name, int64_t i) const {
        const Tensor& t = d.tensors.at(name);
        return (double) basalt::kernels::f32_from_bf16(t.want[(size_t) i]) * (t.type == "NVFP4_PLANES" ? (double) t.scale : 1.0);
    }
    Row times(const std::string& name, const Row& x) const {
        const Tensor& t = d.tensors.at(name);
        const double scale = t.type == "NVFP4_PLANES" ? (double) t.scale : 1.0;
        Row y((size_t) t.rows);
        for (size_t i = 0; i < t.want.size(); ++i) y[i / (size_t) t.cols] += (double) basalt::kernels::f32_from_bf16(t.want[i]) * scale * x[i % (size_t) t.cols];
        return y;
    }
    // x normed in heads of the norm's width
    Row normed(const std::string& name, Row x) const {
        const size_t width = (size_t) d.tensors.at(name).cols;
        for (size_t h = 0; h < x.size(); h += width) {
            double sum = 0;
            for (size_t i = h; i < h + width; ++i) sum += x[i] * x[i];
            for (size_t i = h; i < h + width; ++i) x[i] *= at(name, (int64_t) (i - h)) / std::sqrt(sum / (double) width + (double) 1e-6f);
        }
        return x;
    }
    // the convolution's half: what a row keeps of itself, and what it takes from the row before it
    Rows mixed(const std::string& base, const Rows& dyn, const Rows& x, int half) const {
        const auto factor = [&](size_t t, int tap, int64_t c) { return at(base, (half * 2 + tap) * N + c) + dyn[t][(size_t) ((half * 2 + tap) * N / GROUP + c / GROUP)]; };
        Rows y;
        for (size_t t = 0; t < x.size(); ++t) {
            y.push_back(x[t]);
            for (int64_t c = 0; c < N; ++c) y[t][(size_t) c] = factor(t, 0, c) * x[t][(size_t) c] + (t == 0 ? 0 : factor(t, 1, c) * x[t - 1][(size_t) c]);
        }
        return y;
    }
};

// q's head h against k's head for a key `back` positions before: the turn by the difference alone, where the reference turns both
double meets(const Row& q, const Row& k, int h, int64_t back) {
    const int half = HD / 2;
    const double *a = &q[(size_t) (h * HD)], *b = &k[(size_t) (h / (HEADS / KV) * HD)];
    double s = 0;
    for (int i = 0; i < half; ++i) {
        const double turn = (double) back * std::exp(-std::log(1e7) * i / half);
        s += (a[i] * b[i] + a[i + half] * b[i + half]) * std::cos(turn) - (a[i + half] * b[i] - a[i] * b[i + half]) * std::sin(turn);
    }
    return s / std::sqrt((double) HD);
}

Rows each(const Rows& x, const std::function<Row(const Row&)>& f) {
    Rows y;
    for (const Row& row : x) y.push_back(f(row));
    return y;
}
void add(Rows& x, const Rows& y) {
    for (size_t t = 0; t < x.size(); ++t)
        for (size_t c = 0; c < x[t].size(); ++c) x[t][c] += y[t][c];
}

// Layer 0's attention for the token whose key is the last of k: the 64 positions that end with its own.
Row looks_back(const Row& q, const Rows& k, const Rows& v, size_t last) {
    Row out;
    for (int h = 0; h < HEADS; ++h) {
        Row sum((size_t) HD);
        double total = 0;
        for (size_t p = last < 63 ? 0 : last - 63; p <= last; ++p) {
            const double share = std::exp(meets(q, k[p], h, (int64_t) (last - p)));
            total += share;
            for (int i = 0; i < HD; ++i) sum[(size_t) i] += share * v[p][(size_t) (h / (HEADS / KV) * HD + i)];
        }
        for (const double y : sum) out.push_back(y / total);
    }
    return out;
}

// `mlp` false: that half is silent too, and what the attention half adds is seen without the far larger numbers of the other.
void a_layer_by_another_way(const Files& files, int context, bool mlp) {
    Drafter d;
    silence(d, {"layers.1.self_attn.o_proj.weight", "layers.1.mlp.down_proj.weight"});
    if (!mlp) silence(d, {"layers.0.mlp.down_proj.weight"});
    const Stored s{d};
    const std::string l = "layers.0.";
    const auto by = [&](const std::string& name) { return [&s, name](const Row& x) { return s.times(name, x); }; };
    const auto norm = [&](const std::string& name) { return [&s, name](const Row& x) { return s.normed(name, x); }; };
    const auto key = [&](const Row& x) { return s.normed(l + "self_attn.k_norm.weight", s.times(l + "self_attn.k_proj.weight", x)); };
    dflash2_ref::Drafter ref = ready(files, d);
    ref.reset(40);
    Rows k, v, x{embedding(17)};
    for (int t = 0; t < context; ++t) {
        ref.commit(taps(t));
        const Row row = s.normed("hidden_norm.weight", s.times("fc.weight", taps(t)));
        k.push_back(key(row));
        v.push_back(s.times(l + "self_attn.v_proj.weight", row));
    }
    while (x.size() < 8) x.push_back(embedding(299));
    Rows n = each(x, norm(l + "input_layernorm.weight")), dyn = each(n, by(l + "attention_conv.kernel_projection.weight")), out;
    for (const Row& row : s.mixed(l + "attention_conv.base_kernel", dyn, n, 0)) {
        k.push_back(key(row));
        v.push_back(s.times(l + "self_attn.v_proj.weight", row));
        out.push_back(s.times(l + "self_attn.o_proj.weight", looks_back(s.normed(l + "self_attn.q_norm.weight", s.times(l + "self_attn.q_proj.weight", row)), k, v, k.size() - 1)));
    }
    add(x, s.mixed(l + "attention_conv.base_kernel", dyn, out, 1));
    if (mlp) {
        n = each(x, norm(l + "post_attention_layernorm.weight"));
        dyn = each(n, by(l + "mlp_conv.kernel_projection.weight"));
        const Rows in = s.mixed(l + "mlp_conv.base_kernel", dyn, n, 0), u = each(in, by(l + "mlp.up_proj.weight"));
        Rows g = each(in, by(l + "mlp.gate_proj.weight"));
        for (size_t t = 0; t < g.size(); ++t)
            for (size_t i = 0; i < g[t].size(); ++i) g[t][i] *= u[t][i] / (1 + std::exp(-g[t][i]));
        add(x, s.mixed(l + "mlp_conv.base_kernel", dyn, each(g, by(l + "mlp.down_proj.weight")), 1));
    }
    const Rows got = ref.draft(17).hidden;
    double size = 0;
    for (const Row& row : x)
        for (const double y : row) size = std::max(size, std::fabs(y));
    std::printf("a layer over %d kept tokens%s: %.3g apart, values up to %.3g\n", context, mlp ? "" : ", its attention half", apart(got, x), size);
    check(apart(got, x) < 1e-10 * size, "a layer by another way");
}

// A text repeats its tokens; each is a candidate once.
dflash2_ref::Drafter noting(const std::vector<int32_t>& ids, dflash2_ref::Drafter ref) {
    for (int again = 0; again < 2; ++again)
        for (const int32_t id : ids) ref.note(id);
    return ref;
}

// With silent layers a row's hidden state is its embedding, so the walk can be worked out alone.
void the_walk(const Files& files, const std::vector<int32_t>& listed, const std::vector<int32_t>& noted = {}) {
    Drafter d;
    silence(d, {"layers.0.self_attn.o_proj.weight", "layers.0.mlp.down_proj.weight", "layers.1.self_attn.o_proj.weight", "layers.1.mlp.down_proj.weight"});
    const Stored s{d};
    const dflash2_ref::Draft got = noting(noted, ready(files, d, {}, listed)).draft(17);
    check(got.ids.size() == 7 && got.chance.size() == 7 && got.hidden.size() == 8 && got.hidden[0] == embedding(17) && got.hidden[7] == embedding(299), "silent layers leave the embeddings");
    const Row row = s.normed("norm.weight", embedding(299)), score = scores(row), h = s.times("candidate_selector.hidden_projection.weight", row);
    const auto in = [](const std::vector<int32_t>& v, int32_t id) { return std::find(v.begin(), v.end(), id) != v.end(); };
    const auto may = [&](int32_t id) { return listed.empty() || in(listed, id) || in(noted, id); };
    check(noted.empty() || std::any_of(got.ids.begin(), got.ids.end(), [&](int32_t id) { return !in(listed, id); }), "no pick is a noted token: they were not tried");
    int32_t before = 17;
    int moved = 0;
    for (size_t t = 0; t < 7 && t < got.ids.size(); ++t) {
        std::vector<std::pair<double, int32_t>> all;
        double head_best = -INFINITY;
        for (int32_t id = 0; id < VOCAB; ++id) {
            int better = 0;
            for (int32_t o = 0; o < VOCAB; ++o) better += may(o) && score[(size_t) o] > score[(size_t) id];
            if (!may(id) || better >= 16) continue;
            head_best = std::max(head_best, score[(size_t) id]);
            double sum = score[(size_t) id];
            for (int r = 0; r < RANK; ++r)
                sum += s.at("candidate_selector.predecessor_codebook", before * RANK + r) * s.at("candidate_selector.successor_codebook", id * RANK + r) * h[(size_t) r];
            all.push_back({sum, id});
        }
        const auto best = *std::max_element(all.begin(), all.end());
        double total = 0;
        for (const auto& one : all) total += std::exp(one.first);
        check(all.size() == 16 && got.ids[t] == best.second && std::fabs(got.chance[t] - std::exp(best.first) / total) < 1e-12, "the walk's pick " + std::to_string(t));
        moved += score[(size_t) best.second] != head_best;
        before = best.second;
    }
    check(moved > 0, "the selector never moved a pick: the walk was not tested");
}

void keeps_its_rules(const Files& files) {
    const Drafter d;
    const auto after = [&](dflash2_ref::Drafter ref, int64_t from, int first, int last) {
        ref.reset(from);
        for (int t = first; t < last; ++t) ref.commit(taps(t));
        check(ref.end() == from + last - first, "the end");
        return ref.draft(17);
    };
    const dflash2_ref::Drafter whole = ready(files, d);
    const dflash2_ref::Draft want = after(whole, 0, 0, 100);
    // causal: a shorter block is the longer one's beginning
    const dflash2_ref::Draft four = after(ready(files, d, {{"block", "4"}}), 0, 0, 100);
    check(four.ids == std::vector<int32_t>(want.ids.begin(), want.ids.begin() + 3) && apart(four.hidden, Rows(want.hidden.begin(), want.hidden.begin() + 4)) == 0, "a shorter block");
    const std::map<std::string, std::string> open{{"causal", "false"}};
    check(apart(after(ready(files, d, open), 0, 0, 100).hidden[0], want.hidden[0]) > 1e-6, "a block that is not causal sees its later rows");
    // the window is 64: the anchor at 100 reaches 37 and no further
    check(apart(after(whole, 37, 37, 100).hidden, want.hidden) == 0, "what lies before the window");
    check(apart(after(whole, 38, 38, 100).hidden[0], want.hidden[0]) > 1e-9, "the window's first position");
    check(apart(after(whole, 38, 38, 100).hidden[1], after(whole, 39, 39, 100).hidden[1]) > 1e-9, "the next row's first position");
    // only distances count, and they do count
    const double moved = apart(after(whole, 5000, 0, 100).hidden, want.hidden);
    check(moved < 1e-7, "the same text further on: " + std::to_string(moved));
    dflash2_ref::Drafter swapped = whole;
    swapped.reset(0);
    for (int t = 0; t < 100; ++t) swapped.commit(taps(t == 90 ? 91 : t == 91 ? 90 : t));
    check(apart(swapped.draft(17).hidden, want.hidden) > 1e-6, "two tokens in the other order");
    // a draft leaves nothing behind
    dflash2_ref::Drafter twice = whole;
    twice.reset(0);
    for (int t = 0; t < 100; ++t) {
        if (t % 25 == 0) (void) twice.draft(t);
        twice.commit(taps(t));
    }
    check(apart(twice.draft(17).hidden, want.hidden) == 0, "drafts between the commits");
}

}  // namespace

int main() {
    const Files files;
    parts_by_hand();
    a_layer_by_another_way(files, 5, true);
    a_layer_by_another_way(files, 70, false);   // past the window of 64, which each row of the block leaves at another place
    the_walk(files, {});
    std::vector<int32_t> odd;
    for (int32_t id = 1; id < VOCAB; id += 2) odd.push_back(id);
    the_walk(files, odd);
    std::vector<int32_t> noted;
    for (int32_t id = 0; id < VOCAB; id += 3) noted.push_back(id);   // some of them listed
    the_walk(files, odd, noted);
    keeps_its_rules(files);
    std::printf(g_fail == 0 ? "dflash2_ref_test: ok\n" : "dflash2_ref_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}

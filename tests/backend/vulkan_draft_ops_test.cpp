// tests/backend/vulkan_draft_ops_test.cpp - the two ops a block drafter (DFlash 2) needs that the op table lacked, against host references, bit for bit.
//
//   dyn_conv2  the two-tap grouped dynamic convolution along a block's rows:
//                out[t][c] = (base[0][c] + dyn[t][c / group]) * x[t][c]  +  (base[1][c] + dyn[t][groups + c / group]) * x[t - 1][c]   (no second term at t = 0)
//              every sum and every product rounded in turn, no fused multiply-add; the `add` form puts the result added to out. Run as `dyn_conv2`.
//   row_topk   the `top` largest of each row of f32 logits, best first, the lower index first among equals, a NaN never in the list; a row with fewer entries ends with id -1 and
//              score -inf. Run as `row_topk`.
// A falsifier for each: the fused form of the convolution differs from the unfused on the input, so a shader that fused would fail; a top-k that broke ties the other way
// would fail on the constructed ties (at a chunk boundary, too).
#include "vulkan_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

using namespace vkt;

namespace {

constexpr int kRows = 8, kHidden = 2048, kGroup = 128, kGroups = kHidden / kGroup;

// the reference: each operation its own statement through a volatile, so no compiler fuses the product and the sum
std::vector<float> conv_ref(const std::vector<float>& x, const std::vector<float>& dyn, int ld, const std::vector<float>& base, int rows, int n, int group, bool fused) {
    std::vector<float> out((size_t) rows * n);
    const int groups = n / group;
    for (int t = 0; t < rows; ++t)
        for (int c = 0; c < n; ++c) {
            volatile float s0 = base[(size_t) c] + dyn[(size_t) t * ld + c / group];
            volatile float first = s0 * x[(size_t) t * n + c];
            float acc = first;
            if (t > 0) {
                volatile float s1 = base[(size_t) n + c] + dyn[(size_t) t * ld + groups + c / group];
                if (fused) acc = std::fma((float) s1, x[(size_t) (t - 1) * n + c], (float) first);
                else {
                    volatile float second = s1 * x[(size_t) (t - 1) * n + c];
                    acc = (float) first + (float) second;
                }
            }
            out[(size_t) t * n + c] = acc;
        }
    return out;
}

Span sub_span(Span s, size_t count) {   // the same buffer, fewer elements
    s.count = count;
    return s;
}

size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], 4) != 0;
    return bad;
}

// the inputs of the convolution's cases and what the host reference says of them
struct Conv2Input {
    int ld;
    std::vector<float> x, dyn, base, want, fused;
};

Conv2Input make_conv2_input() {
    const int ld = 4 * kGroups + 6;   // rows of dyn a little apart, as the convolution's two kernel projections sit in one row
    // magnitudes over several binades so the order of the roundings matters
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> expo(-4.0f, 4.0f), sgn(0.0f, 1.0f);
    auto wide = [&]() { return (sgn(rng) < 0.5f ? -1.0f : 1.0f) * std::exp2(expo(rng)) * (1.0f + sgn(rng)); };
    std::vector<float> x((size_t) kRows * kHidden), dyn((size_t) kRows * ld), base((size_t) 2 * kHidden);
    for (float& v : x) v = wide();
    for (float& v : dyn) v = wide();
    for (float& v : base) v = wide();
    const std::vector<float> want = conv_ref(x, dyn, ld, base, kRows, kHidden, kGroup, false);
    const std::vector<float> fused = conv_ref(x, dyn, ld, base, kRows, kHidden, kGroup, true);
    return {ld, x, dyn, base, want, fused};
}

// the two-tap convolution through spans that start inside their buffers, written and added
void conv2_padded_cases(VulkanDevice& dev, const Conv2Input& in) {
    const int ld = in.ld;
    const std::vector<float>& x = in.x;
    const std::vector<float>& dyn = in.dyn;
    const std::vector<float>& base = in.base;
    const std::vector<float>& want = in.want;
    const std::vector<float>& fused = in.fused;
    bool ok = true;
    // the spans start inside their buffers: a shader that ignored the offsets would read the padding
    const size_t pad = 64;
    auto padded = [&](const std::vector<float>& v) { std::vector<float> p(pad + v.size() + pad, 777.0f); std::copy(v.begin(), v.end(), p.begin() + (ptrdiff_t) pad); return p; };
    auto at = [&](Span s, size_t n) { s.offset = pad; s.count = n; return s; };
    for (const bool add : {false, true}) {
        Span sx = upload_floats(dev, padded(x), &ok), sd = upload_floats(dev, padded(dyn)), sb = upload_floats(dev, padded(base));
        std::vector<float> start((size_t) kRows * kHidden);
        for (size_t i = 0; i < start.size(); ++i) start[i] = add ? 0.25f * (float) (i % 7) - 0.5f : -3.0f;
        Span so = upload_floats(dev, padded(start));
        const Outcome o = dev.ops().dyn_conv2(dev, dev.queue(), {.x = at(sx, x.size()), .dyn = at(sd, dyn.size()), .ld_dyn = ld, .base = at(sb, base.size()), .out = at(so, start.size()), .rows = kRows, .n = kHidden, .group = kGroup, .add = add});
        CHECK_MSG(o.ok, "dyn_conv2 %s: %s", add ? "add" : "write", o.why.c_str());
        if (o.ok) {
            const std::vector<float> got = download_floats(dev, so);
            std::vector<float> expect(start.size());
            for (size_t i = 0; i < expect.size(); ++i) expect[i] = add ? start[i] + want[i] : want[i];
            const std::vector<float> body(got.begin() + (ptrdiff_t) pad, got.begin() + (ptrdiff_t) (pad + start.size()));
            const size_t bad = differing(body, expect);
            CHECK_MSG(bad == 0, "dyn_conv2 %s: %zu of %zu elements differ from the reference", add ? "add" : "write", bad, expect.size());
            bool pads_whole = true;
            for (size_t i = 0; i < pad; ++i) pads_whole = pads_whole && got[i] == 777.0f && got[pad + start.size() + i] == 777.0f;
            CHECK_MSG(pads_whole, "dyn_conv2 %s wrote outside its span", add ? "add" : "write");
            std::printf("dyn_conv2 %s: %d rows x %d, group %d: %zu of %zu differ (the fused sum would differ in %zu)\n", add ? "add" : "write", kRows, kHidden, kGroup, bad, expect.size(), differing(want, fused));
        }
        for (Span* t : {&sx, &sd, &sb, &so}) dev.free(t->buf);
    }
}

// one row: no previous row, the second term absent; and a single group
void conv2_one_row(VulkanDevice& dev, const Conv2Input& in) {
    const int ld = in.ld;
    const std::vector<float>& x = in.x;
    const std::vector<float>& dyn = in.dyn;
    const std::vector<float>& base = in.base;
    {
        std::vector<float> x1(x.begin(), x.begin() + 256), dyn1(dyn.begin(), dyn.begin() + ld), base1(base.begin(), base.begin() + 512);
        const std::vector<float> w1 = conv_ref(x1, dyn1, ld, base1, 1, 256, 256, false);
        Span sx = upload_floats(dev, x1), sd = upload_floats(dev, dyn1), sb = upload_floats(dev, base1), so = upload_floats(dev, std::vector<float>(256, 0.0f));
        const Outcome o = dev.ops().dyn_conv2(dev, dev.queue(), {.x = sx, .dyn = sd, .ld_dyn = ld, .base = sb, .out = so, .rows = 1, .n = 256, .group = 256, .add = false});
        CHECK_MSG(o.ok, "dyn_conv2 one row: %s", o.why.c_str());
        if (o.ok) CHECK_MSG(differing(download_floats(dev, so), w1) == 0, "dyn_conv2 one row differs");
        for (Span* t : {&sx, &sd, &sb, &so}) dev.free(t->buf);
    }
}

// the refusals, each naming what is wrong
// an op that must refuse its arguments did, and its words name `word`
void expect_refused(const char* what, const Outcome& o, const char* word) {
    CHECK_MSG(!o.ok && o.why.find(word) != std::string::npos, "%s: %s", what, o.ok ? "accepted" : o.why.c_str());
}

void conv2_refusals(VulkanDevice& dev, int ld) {
    {
        Span a = upload_floats(dev, std::vector<float>((size_t) kRows * kHidden, 1.0f)), d = upload_floats(dev, std::vector<float>((size_t) kRows * ld, 1.0f)),
             b = upload_floats(dev, std::vector<float>((size_t) 2 * kHidden, 1.0f)), r = upload_floats(dev, std::vector<float>((size_t) kRows * kHidden, 0.0f));
        expect_refused("a width the group does not divide", dev.ops().dyn_conv2(dev, dev.queue(), {.x = a, .dyn = d, .ld_dyn = ld, .base = b, .out = r, .rows = kRows, .n = 2000, .group = kGroup, .add = false}), "group");
        expect_refused("a dyn row narrower than two groups of kernels", dev.ops().dyn_conv2(dev, dev.queue(), {.x = a, .dyn = d, .ld_dyn = 2 * kGroups - 1, .base = b, .out = r, .rows = kRows, .n = kHidden, .group = kGroup, .add = false}), "dyn");
        expect_refused("a base of one kernel", dev.ops().dyn_conv2(dev, dev.queue(), {.x = a, .dyn = d, .ld_dyn = ld, .base = sub_span(b, kHidden), .out = r, .rows = kRows, .n = kHidden, .group = kGroup, .add = false}), "base");
        expect_refused("an output too small", dev.ops().dyn_conv2(dev, dev.queue(), {.x = a, .dyn = d, .ld_dyn = ld, .base = b, .out = sub_span(r, kHidden), .rows = kRows, .n = kHidden, .group = kGroup, .add = false}), "out");
        expect_refused("a negative row count", dev.ops().dyn_conv2(dev, dev.queue(), {.x = a, .dyn = d, .ld_dyn = ld, .base = b, .out = r, .rows = -1, .n = kHidden, .group = kGroup, .add = false}), "rows");
        CHECK(dev.ops().dyn_conv2(dev, dev.queue(), {.x = a, .dyn = d, .ld_dyn = ld, .base = b, .out = r, .rows = 0, .n = kHidden, .group = kGroup, .add = false}).ok);   // no rows: nothing to do
        for (Span* t : {&a, &d, &b, &r}) dev.free(t->buf);
    }
}

int mode_dyn_conv2(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().dyn_conv2 != nullptr, "dyn_conv2")) return 1;
    const Conv2Input in = make_conv2_input();
    CHECK_MSG(differing(in.want, in.fused) > (size_t) kRows * kHidden / 50, "the input does not tell the fused sum from the unfused (%zu of %d)", differing(in.want, in.fused), kRows * kHidden);
    conv2_padded_cases(dev, in);
    conv2_one_row(dev, in);
    conv2_refusals(dev, in.ld);
    return 0;
}

// ---- row_topk

struct Entry { int32_t id; float score; };

std::vector<Entry> topk_ref(const float* row, int n, int top) {
    std::vector<int> order;
    for (int i = 0; i < n; ++i)
        if (!std::isnan(row[i])) order.push_back(i);
    const int keep = std::min<int>(top, (int) order.size());
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    std::vector<Entry> out((size_t) top, Entry{-1, -INFINITY});
    for (int j = 0; j < keep; ++j) out[(size_t) j] = {order[(size_t) j], row[order[(size_t) j]]};
    return out;
}

size_t topk_check(VulkanDevice& dev, const char* what, const std::vector<float>& logits, int rows, int n, int top, size_t offset_floats = 0) {
    std::vector<float> padded(offset_floats, 5.0f);
    padded.insert(padded.end(), logits.begin(), logits.end());
    bool ok = true;
    Span sl = upload_floats(dev, padded, &ok);
    sl.offset = offset_floats;
    sl.count = logits.size();
    const size_t scratch_floats = row_topk_scratch_floats(rows, n, top);
    Span scratch = upload_floats(dev, std::vector<float>(scratch_floats, -9.0f));
    Span ids = upload_ints(dev, std::vector<int32_t>((size_t) rows * top, -7));
    Span scores = upload_floats(dev, std::vector<float>((size_t) rows * top, -9.0f));
    const Outcome o = dev.ops().row_topk(dev, dev.queue(), {.logits = sl, .scratch = scratch, .ids = ids, .scores = scores, .rows = rows, .n = n, .top = top});
    CHECK_MSG(o.ok, "row_topk %s: %s", what, o.why.c_str());
    size_t bad = 0;
    if (o.ok) {
        const std::vector<int32_t> gi = download_ints(dev, ids);
        const std::vector<float> gs = download_floats(dev, scores);
        for (int r = 0; r < rows; ++r) {
            const std::vector<Entry> want = topk_ref(logits.data() + (size_t) r * n, n, top);
            for (int j = 0; j < top; ++j) {
                const size_t k = (size_t) r * top + j;
                bad += gi[k] != want[(size_t) j].id || std::memcmp(&gs[k], &want[(size_t) j].score, 4) != 0;
            }
        }
        CHECK_MSG(bad == 0, "row_topk %s: %zu of %d entries differ from the reference", what, bad, rows * top);
        std::printf("row_topk %s: %d rows x %d, top %d: %zu entries differ\n", what, rows, n, top, bad);
    }
    for (Span* t : {&sl, &scratch, &ids, &scores}) dev.free(t->buf);
    return bad;
}

int mode_row_topk(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().row_topk != nullptr, "row_topk")) return 1;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> val(-8.0f, 8.0f);
    {   // a vocabulary-sized row set, distinct values
        std::vector<float> l((size_t) 7 * 248320);
        for (float& v : l) v = val(rng);
        topk_check(dev, "distinct values", l, 7, 248320, 16);
        topk_check(dev, "distinct values, the span inside its buffer", l, 7, 248320, 16, 33);
    }
    {   // ties: values from a few levels, so the lower index must win throughout, across the workgroups' chunks
        std::vector<float> l((size_t) 3 * 248320);
        for (float& v : l) v = (float) (rng() % 5) - 2.0f;
        topk_check(dev, "five levels (ties everywhere)", l, 3, 248320, 16);
        std::fill(l.begin(), l.end(), 1.5f);   // every entry equal: the first 16 indices
        topk_check(dev, "one level", l, 3, 248320, 16);
        std::fill(l.begin(), l.end(), -4.0f);
        for (int r = 0; r < 3; ++r) { l[(size_t) r * 248320 + 4095] = 9.0f; l[(size_t) r * 248320 + 4096] = 9.0f; l[(size_t) r * 248320 + 4097] = 9.0f; l[(size_t) r * 248320 + 247000] = 9.0f; }   // a tie across a chunk edge
        topk_check(dev, "a tie at a chunk boundary", l, 3, 248320, 16);
    }
    {   // NaN and infinities: a NaN is never listed, -inf only when nothing is above it
        std::vector<float> l((size_t) 2 * 1000, -INFINITY);
        for (int i = 0; i < 1000; i += 3) l[(size_t) i] = NAN;
        l[7] = -1.0f; l[8] = INFINITY; l[9] = 3.0f;
        for (int i = 0; i < 1000; ++i) l[(size_t) 1000 + i] = i % 2 ? NAN : (float) (i % 11);
        topk_check(dev, "NaN and infinity", l, 2, 1000, 16);
    }
    {   // fewer entries than top: the rest is id -1 and -inf
        std::vector<float> l((size_t) 4 * 5);
        for (float& v : l) v = val(rng);
        topk_check(dev, "a row shorter than top", l, 4, 5, 16);
        std::vector<float> m((size_t) 2 * 20);
        for (float& v : m) v = val(rng);
        for (int i = 0; i < 20; i += 2) m[(size_t) i] = NAN;
        topk_check(dev, "a row with few numbers", m, 2, 20, 16);
    }
    {   // other sizes: top 1 (the argmax), top 8, one row, a width of one chunk and of one more
        std::vector<float> l((size_t) 248320);
        for (float& v : l) v = val(rng);
        topk_check(dev, "top 1", l, 1, 248320, 1);
        topk_check(dev, "top 8", l, 1, 248320, 8);
        std::vector<float> a((size_t) 4096), b((size_t) 4097);
        for (float& v : a) v = val(rng);
        for (float& v : b) v = val(rng);
        topk_check(dev, "one chunk", a, 1, 4096, 16);
        topk_check(dev, "one chunk and an element", b, 1, 4097, 16);
    }
    {   // the refusals
        Span l = upload_floats(dev, std::vector<float>(1000, 1.0f)), s = upload_floats(dev, std::vector<float>(1 << 16, 0.0f)), i = upload_ints(dev, std::vector<int32_t>(64, 0)),
             f = upload_floats(dev, std::vector<float>(64, 0.0f));
        expect_refused("top 17", dev.ops().row_topk(dev, dev.queue(), {.logits = l, .scratch = s, .ids = i, .scores = f, .rows = 1, .n = 1000, .top = 17}), "top");
        expect_refused("top 0", dev.ops().row_topk(dev, dev.queue(), {.logits = l, .scratch = s, .ids = i, .scores = f, .rows = 1, .n = 1000, .top = 0}), "top");
        expect_refused("logits too small", dev.ops().row_topk(dev, dev.queue(), {.logits = l, .scratch = s, .ids = i, .scores = f, .rows = 2, .n = 1000, .top = 16}), "logits");
        expect_refused("a scratch too small", dev.ops().row_topk(dev, dev.queue(), {.logits = l, .scratch = sub_span(s, 3), .ids = i, .scores = f, .rows = 1, .n = 1000, .top = 16}), "scratch");
        expect_refused("ids too small", dev.ops().row_topk(dev, dev.queue(), {.logits = l, .scratch = s, .ids = sub_span(i, 8), .scores = f, .rows = 1, .n = 1000, .top = 16}), "ids");
        expect_refused("scores too small", dev.ops().row_topk(dev, dev.queue(), {.logits = l, .scratch = s, .ids = i, .scores = sub_span(f, 8), .rows = 1, .n = 1000, .top = 16}), "scores");
        CHECK(dev.ops().row_topk(dev, dev.queue(), {.logits = l, .scratch = s, .ids = i, .scores = f, .rows = 0, .n = 1000, .top = 16}).ok);
        for (Span* t : {&l, &s, &i, &f}) dev.free(t->buf);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (mode == "dyn_conv2") mode_dyn_conv2(dev);
    else if (mode == "row_topk") mode_row_topk(dev);
    else { std::printf("usage: vulkan_draft_ops_test dyn_conv2 | row_topk\n"); return 2; }
    return finish(("vulkan_draft_ops_test " + mode).c_str());
}

// tests/backend/vulkan_route_quant_test.cpp - the router by rank (KernelChoices::route_rank) and the lane-an-element activation rounding (KernelChoices::act_lanes) against the plain kernels, bit for bit:
//   - moe_route: ids and weights over row counts, expert counts, k, renorm on and off, on random logits, logits with many exact ties, NaNs, infinities, and all-equal rows;
//   - quantize_q8_0 (the f32 rounded output): random rows, zero blocks, a huge value (an infinite scale), subnormals, signed zeros, one block, many blocks.
#include "vulkan_test.hpp"

#include <cmath>
#include <cstring>

using namespace vkt;

namespace {

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

struct Routed { std::vector<int32_t> ids; std::vector<float> w; bool ok = false; };

struct RouteShape { int rows, n, k; bool renorm; };

Routed route(VulkanDevice& dev, const std::vector<float>& logits, const RouteShape& sh) {
    Routed r;
    Span sl = upload_floats(dev, logits), si = upload_ints(dev, std::vector<int32_t>((size_t) sh.rows * sh.k, -9)), sw = upload_floats(dev, std::vector<float>((size_t) sh.rows * sh.k, -7.0f));
    const Outcome o = dev.ops().moe_route(dev, dev.queue(), MoeRouteArgs{.logits = sl, .ids = si, .weights = sw, .rows = sh.rows, .n_expert = sh.n, .k = sh.k, .renorm = sh.renorm, .renorm_floor = 1e-20f});
    if (o.ok) { r.ids = download_ints(dev, si); r.w = download_floats(dev, sw); r.ok = true; }
    else { std::printf("FAIL: moe_route: %s\n", o.why.c_str()); ++g_fail; }
    for (Span* s : {&sl, &si, &sw}) dev.free(s->buf);
    return r;
}

std::vector<float> rounded(VulkanDevice& dev, const std::vector<float>& x, int rows, int n) {
    Span sx = upload_floats(dev, x), so = upload_floats(dev, std::vector<float>(x.size(), -7.0f));
    Span none;
    const Outcome o = dev.ops().quantize_q8_0(dev, dev.queue(), sx, none, so, rows, n);
    std::vector<float> r;
    if (o.ok) r = download_floats(dev, so);
    else { std::printf("FAIL: quantize_q8_0: %s\n", o.why.c_str()); ++g_fail; }
    dev.free(sx.buf);
    dev.free(so.buf);
    return r;
}

void select(VulkanDevice& dev, bool rank, bool lanes) {
    KernelChoices c;
    c.route_rank = rank;
    c.act_lanes = lanes;
    CHECK(dev.select_kernels(c).ok);
}

/// Router logits of one of five kinds: random, many exact ties, NaNs, infinities, all equal.
std::vector<float> route_logits(const RouteShape& sh, int kind) {
    std::vector<float> l = random_floats((size_t) sh.rows * sh.n, -4.0f, 4.0f, (uint32_t) (sh.n * 31 + sh.k * 7 + sh.rows * 3 + kind));
    for (size_t i = 0; i < l.size(); ++i) {
        if (kind == 1) l[i] = std::floor(l[i]);                                      // many exact ties
        if (kind == 2 && i % 5 == 0) l[i] = std::nanf("");                           // NaNs (a NaN probability counts as the lowest)
        if (kind == 3 && i % 4 == 0) l[i] = i % 8 == 0 ? INFINITY : -INFINITY;      // infinities
        if (kind == 4) l[i] = 0.5f;                                                  // all equal: the lowest indices
    }
    return l;
}

int check_router(VulkanDevice& dev) {
    int cases = 0;
    for (int n : {8, 64, 256, 300, 512})
        for (int k : {1, 4, 8, 16})
            for (int rows : {1, 3})
                for (int kind = 0; kind < 5; ++kind)
                    for (bool renorm : {true, false}) {
                        if (k > n) continue;
                        const RouteShape sh{rows, n, k, renorm};
                        const std::vector<float> l = route_logits(sh, kind);
                        select(dev, false, false);
                        const Routed plain = route(dev, l, sh);
                        select(dev, true, false);
                        const Routed rk = route(dev, l, sh);
                        ++cases;
                        CHECK_MSG(plain.ok && rk.ok && plain.ids == rk.ids && same_bits(plain.w, rk.w), "moe_route by rank: n=%d k=%d rows=%d kind=%d renorm=%d is not the plain kernel's", n, k, rows, kind, (int) renorm);
                    }
    select(dev, false, false);
    return cases;
}

/// Activations of one of six kinds: random, zero blocks, a huge value, tiny values, signed zeros, values on ties of the rounding.
std::vector<float> quant_values(int rows, int n, int kind) {
    std::vector<float> x = random_floats((size_t) rows * n, -3.0f, 3.0f, (uint32_t) (rows * 100 + n + kind));
    for (size_t i = 0; i < x.size(); ++i) {
        if (kind == 1 && (i / 32) % 3 == 0) x[i] = 0.0f;                  // zero blocks
        if (kind == 3) x[i] *= 1.0e-30f;                                  // tiny values: subnormal fp16 scales
        if (kind == 4) x[i] = i % 2 ? -0.0f : 0.0f;                       // signed zeros
        if (kind == 5) x[i] = std::round(x[i] * 4.0f) / 4.0f;             // values on ties of the rounding
    }
    if (kind == 2) x[x.size() / 2] = 3.0e38f;                             // an infinite scale (the block's fp16 d overflows)
    return x;
}

int check_quantize(VulkanDevice& dev) {
    int cases = 0;
    for (int rows : {1, 2, 5})
        for (int n : {32, 64, 2048, 4096})
            for (int kind = 0; kind < 6; ++kind) {
                const std::vector<float> x = quant_values(rows, n, kind);
                select(dev, false, false);
                const std::vector<float> plain = rounded(dev, x, rows, n);
                select(dev, false, true);
                const std::vector<float> lane = rounded(dev, x, rows, n);
                ++cases;
                CHECK_MSG(!plain.empty() && same_bits(plain, lane), "quantize_q8_0 lanes: rows=%d n=%d kind=%d is not the plain kernel's", rows, n, kind);
            }
    select(dev, false, false);
    return cases;
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (dev.ops().moe_route == nullptr || dev.ops().quantize_q8_0 == nullptr) { std::printf("SKIP: moe_route or quantize_q8_0 is not in this device's table\n"); return kSkipExit; }
    std::printf("moe_route by rank: %d cases (n 8..512, k 1..16, ties, NaN, infinities, equal rows): the plain kernel's ids and weights\n", check_router(dev));
    std::printf("quantize_q8_0 with a lane an element: %d cases (zero blocks, an infinite scale, subnormals, signed zeros, ties): the plain kernel's bits\n", check_quantize(dev));
    return finish("vulkan_route_quant_test");
}

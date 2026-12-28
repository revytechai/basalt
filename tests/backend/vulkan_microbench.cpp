// tests/backend/vulkan_microbench.cpp - what the slow ops of the decode step cost, and why: each op at the model's shapes, one at a time, with variants built other ways side by side, GPU time from
// the timestamp queries, achieved GB/s against the device's own streaming ceiling, and every variant compared bit for bit with today's output (a variant that is NOT bit-identical is labelled).
//   vulkan_microbench [--smoke] [--only NAME] [--ws-mb N] [--iters N]
// --smoke: tiny shapes, a few iterations, for the lavapipe ctest (it checks the bit comparisons, not the times). The full run is for the real device.
// Output: one line a measurement, `BENCH op=<name> shape=<...> variant=<...> bits=<same|NOT-IDENTICAL|n/a> us=<median GPU microseconds a call> gbps=<bytes / us> bytes=<N>`.
// The model's shapes (Qwen4-35B-A3B, one decode token): n_embd 2048, hc 4 (D 8192), hc rank 256, 16 heads x 256, 2 kv heads, 256 experts of width 512, top-8.
#include "vk_ops_common.hpp"
#include "vulkan_test.hpp"

#include "microbench_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>

using namespace vkt;

namespace {

struct Options {
    bool smoke = false;
    std::string only;
    uint64_t ws_bytes = 640ull << 20;   // the working set a measurement cycles through: above any L2, so the weights come from memory as they do in a step
    int iters = 200, warm = 20;
};

uint64_t g_lcg = 88172645463325252ull;
uint32_t next_u32() {
    g_lcg ^= g_lcg << 13;
    g_lcg ^= g_lcg >> 7;
    g_lcg ^= g_lcg << 17;
    return (uint32_t) (g_lcg >> 16);
}

Span alloc_span(VulkanDevice& dev, uint64_t bytes, Dtype t, uint64_t count) {
    Buffer b;
    Outcome o = dev.alloc((bytes + 3) / 4 * 4, false, b);
    if (!o.ok) { std::printf("FAIL: alloc %llu bytes: %s\n", (unsigned long long) bytes, o.why.c_str()); ++g_fail; }
    Span s;
    s.buf = b;
    s.count = count;
    s.dtype = t;
    return s;
}

/// Uploads `bytes` of pseudo-random data of `fill(i)` per byte, in pieces (a large buffer is not built in host memory at once).
void fill_random(VulkanDevice& dev, const Span& s, uint64_t bytes, const std::function<uint8_t(uint32_t)>& byte) {
    constexpr uint64_t kPiece = 16ull << 20;
    std::vector<uint8_t> piece((size_t) std::min(bytes, kPiece));
    for (uint64_t at = 0; at < bytes; at += kPiece) {
        const uint64_t n = std::min(kPiece, bytes - at);
        for (uint64_t i = 0; i < n; ++i) piece[(size_t) i] = byte(next_u32());
        const Outcome o = dev.upload(s.buf, at, piece.data(), n, dev.queue());
        if (!o.ok) { std::printf("FAIL: upload: %s\n", o.why.c_str()); ++g_fail; return; }
    }
}

struct Timing {
    double median_us = 0, min_us = 0;
    bool ok = false;
};

/// Issues `issue(i)` warm + iters times inside one profiled window and reads the GPU time of the dispatches whose label starts with `label`; the first `warm` are dropped.
Timing measure(VulkanDevice& dev, const std::string& label, int warm, int iters, const std::function<Outcome(int)>& issue) {
    Timing t;
    const uint32_t events = (uint32_t) std::min(4000, (warm + iters) * 2 + 32);
    Outcome o = dev.profile_begin(events);
    if (!o.ok) { std::printf("FAIL: profile_begin: %s\n", o.why.c_str()); ++g_fail; return t; }
    for (int i = 0; i < warm + iters && o.ok; ++i) o = issue(i);
    VulkanDevice::ProfReport rep;
    const Outcome e = dev.profile_end(rep);
    if (!o.ok || !e.ok) { std::printf("FAIL: measure: %s %s\n", o.why.c_str(), e.why.c_str()); ++g_fail; return t; }
    std::vector<double> us;
    int seen = 0;
    for (const auto& s : rep.samples)
        if (s.label.compare(0, label.size(), label) == 0 && ++seen > warm) us.push_back((double) s.gpu_ns / 1000.0);
    if (us.empty()) { std::printf("FAIL: measure: no sample labelled %s (%zu samples)\n", label.c_str(), rep.samples.size()); ++g_fail; return t; }
    std::sort(us.begin(), us.end());
    t.median_us = us[us.size() / 2];
    t.min_us = us.front();
    t.ok = true;
    return t;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

/// `calls`: how many times the model makes this call in one decode step; the line carries the projection (us a call x calls) in ms a step.
void report(const char* op, const std::string& shape, const std::string& variant, const char* bits, const Timing& t, double bytes, int calls = 0) {
    std::printf("BENCH op=%s shape=%s variant=%s bits=%s us=%.2f min_us=%.2f gbps=%.1f bytes=%.0f calls_step=%d proj_ms_step=%.3f\n", op, shape.c_str(), variant.c_str(), bits, t.median_us, t.min_us,
                t.median_us > 0 ? bytes / t.median_us / 1000.0 : 0.0, bytes, calls, t.median_us * calls / 1000.0);
}

struct Variant {
    const char* name;
    ShaderId from, to;
    uint32_t divisor;
    bool identical;       ///< the contract: a variant that is not bit-identical is measured and labelled
    bool needs_sg32;      ///< built with subgroup shuffles: only on a device whose subgroups are 32 wide
};

void clear_substitutes(VulkanDevice& dev) {
    for (size_t i = 0; i < (size_t) ShaderId::Count; ++i) dev.set_shader_substitute((ShaderId) i, ShaderId::Count);
}

// ------------------------------------------------------------------------------------------------------------------ the streaming ceiling

double bench_stream(VulkanDevice& dev, const Options& opt) {
    const uint64_t bytes = opt.smoke ? (4ull << 20) : opt.ws_bytes;
    Span in = alloc_span(dev, bytes, Dtype::U8, bytes);
    fill_random(dev, in, bytes, [](uint32_t r) { return (uint8_t) r; });
    Span out = alloc_span(dev, 1 << 16, Dtype::I32, 1 << 14);
    Binding b[2];
    dev.binding_of(in.buf, b[0]);
    dev.binding_of(out.buf, b[1]);
    const uint32_t vec_count = (uint32_t) (bytes / 16);
    double best_gbps = 0;
    for (const uint32_t groups : {256u, 1024u, 4096u}) {
        struct { uint32_t vec_count, groups; } pc{vec_count, groups};
        const Timing t = measure(dev, "bench_stream_read", opt.smoke ? 1 : 5, opt.smoke ? 3 : 20, [&](int) {
            return dev.dispatch(*static_cast<VulkanQueue*>(&dev.queue()), ShaderId::BenchStreamRead, b, 2, &pc, sizeof pc, groups, 1);
        });
        if (!t.ok) continue;
        report("stream_read", "bytes=" + std::to_string(bytes) + ",groups=" + std::to_string(groups), "uvec4 grid-stride", "n/a", t, (double) bytes);
        best_gbps = std::max(best_gbps, (double) bytes / t.median_us / 1000.0);
    }
    dev.free(in.buf);
    dev.free(out.buf);
    return best_gbps;
}

// ------------------------------------------------------------------------------------------------------------------ the dense matvecs (bf16, fp8) at the model's shapes

struct DenseShape {
    const char* name;
    int rows, K;
    int calls;   // calls of this shape in one decode step (for the total)
};

/// The weights' format of one dense matvec: bf16's rows in one buffer, or fp8's codes and their scales.
enum class DenseFormat { Bf16, Fp8 };

/// One dense matvec the bench measures: the op, the shaders its variants put in place of the production one, and the shapes it runs at.
struct DenseSpec {
    DenseFormat format;
    const char* op;              // the op's name: the report's and the profiler's label
    const char* bench;           // the profiler's label of the bench shaders
    ShaderId from, rows4, shuf, wide;   // the shaders the variants substitute
    uint32_t seed;               // the seed of the activations
    std::vector<DenseShape> smoke, full;   // the shapes: the smoke ones and the model's
};

/// The bf16 matvec: the rows in one buffer, and the four ways the reduction tree can be built.
static const DenseSpec kBf16Spec{DenseFormat::Bf16, "matvec_bf16", "bench_bf16", ShaderId::MatvecBf16, ShaderId::BenchBf16Rows4, ShaderId::BenchBf16Shuf, ShaderId::BenchBf16Wide, 5,
                                 {{"smoke-router", 64, 256, 1}, {"smoke-inject", 4, 1024, 1}, {"smoke-one-row", 1, 256, 1}},
                                 {{"router-256x2048", 256, 2048, 40}, {"shexp-gate-1x2048", 1, 2048, 40}, {"inject-4x8192", 4, 8192, 80},
                                  {"ple-value-2048x2048", 2048, 2048, 1}, {"ple-key-8192x2048", 8192, 2048, 1}}};

/// The fp8 matvec: the codes of the rows and their scales, and the same four variants.
static const DenseSpec kFp8Spec{DenseFormat::Fp8, "matvec_fp8_rows", "bench_fp8", ShaderId::MatvecFp8Rows, ShaderId::BenchFp8Rows4, ShaderId::BenchFp8Shuf, ShaderId::BenchFp8Wide, 6,
                                {{"smoke-down", 16, 512, 1}, {"smoke-up", 128, 64, 1}},
                                {{"hc-down-256x8192", 256, 8192, 81}, {"hc-up-8192x256", 8192, 256, 81}}};

/// The weights of one dense matvec: bf16's rows in `w`, or fp8's codes in `w` and their scales in `scales`.
struct DenseWeights {
    Span w, scales;
};

/// One shape of a dense matvec, ready to measure: its weights' working set, its activations, its output and the bytes a copy of the weights takes.
struct DenseCase {
    DenseShape shape;
    DenseWeights weights;
    int copies = 0;
    uint64_t copy_bytes = 0;
    Span x, y;
};

/// The weights' first words, decoded: none of them may be an infinity or a NaN, and the signs and the exponents must vary (a generator that always wrote the same bytes
/// would measure nothing).
static void check_bf16_weights(VulkanDevice& dev, const Span& w) {
    const size_t bytes = (size_t) std::min<uint64_t>(w.buf.bytes, 64 * 1024);
    std::vector<uint16_t> words(bytes / 2);
    (void) dev.sync();
    const Outcome o = dev.download(w.buf, 0, words.data(), words.size() * 2, dev.queue());
    if (!o.ok) {
        std::printf("FAIL: the bf16 weights do not download: %s\n", o.why.c_str());
        ++g_fail;
        return;
    }
    size_t bad = 0, negative = 0;
    std::vector<size_t> seen(256, 0);
    for (const uint16_t h : words) {
        const uint32_t bits = (uint32_t) h << 16;   // a bf16 word is the high half of a f32
        float v;
        std::memcpy(&v, &bits, 4);
        bad += !std::isfinite(v);
        negative += (h >> 15) & 1u;
        ++seen[(h >> 7) & 0xffu];
    }
    size_t exponents = 0;
    for (const size_t c : seen) exponents += c != 0;
    CHECK_MSG(bad == 0, "the bf16 weights: %zu of %zu words are not finite (an infinity or a NaN)", bad, words.size());
    CHECK_MSG(negative > 0 && negative < words.size(), "the bf16 weights: %zu of %zu words are negative (the signs do not vary)", negative, words.size());
    CHECK_MSG(exponents >= 2, "the bf16 weights: every word has the same exponent");
}

/// True when the host writes the low byte of a word first: the order the device's bf16 words are in.
static constexpr bool kLittleEndian = __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__;

/// A bf16 word with a random sign, one of eight finite exponents (0x70..0x77: the reserved 0xff, an infinity or a NaN, is never used) and a random mantissa.
static uint16_t bf16_word(uint32_t r) {
    const uint16_t sign = (r & 1u) ? 0x8000u : 0u;
    const uint16_t exponent = (uint16_t) (0x70u + ((r >> 1) % 8u));
    const uint16_t mantissa = (uint16_t) ((r >> 8) & 0x7fu);
    return (uint16_t) (sign | (exponent << 7) | mantissa);
}

/// The working set of a matvec's weights: `copies` copies of the rows, filled with bf16 words, so a measurement reads them from memory as a step does.
/// The words are built a byte at a time, in the host's order of the bytes of a word.
static Span weight_copies(VulkanDevice& dev, int rows, int K, int copies) {
    const uint64_t row_bytes = (uint64_t) rows * K * 2;
    Span w = alloc_span(dev, row_bytes * copies, Dtype::BF16, (uint64_t) rows * K * copies);
    // bf16 values in a sane range: a random sign, one of eight finite exponents (0x70..0x77: the reserved 0xff, an infinity or a NaN, is never used) and a random mantissa
    uint32_t word = 0;
    int byte = 0;
    fill_random(dev, w, row_bytes * copies, [&](uint32_t r) {
        if (byte == 0) word = r;
        const uint16_t h = bf16_word(word);
        const uint8_t low = (uint8_t) (h & 0xffu), high = (uint8_t) (h >> 8);
        const uint8_t b = kLittleEndian ? (byte == 0 ? low : high) : (byte == 0 ? high : low);
        byte = (byte + 1) & 1;
        return b;
    });
    check_bf16_weights(dev, w);
    return w;
}

/// The part of a working buffer that copy `i` of `copies` reads: the copy's own rows.
static Span copy_slice(const Span& s, int i, int copies) {
    Span r = s;
    r.offset = (uint64_t) (i % copies) * (s.count / copies);
    r.count = s.count / copies;
    return r;
}

/// The bytes one copy of the weights takes: bf16's row of values, or fp8's row of codes and its scale.
static uint64_t dense_bytes(const DenseSpec& f, const DenseShape& s) {
    const uint64_t code_bytes = (uint64_t) s.rows * s.K;
    return f.format == DenseFormat::Fp8 ? code_bytes + (uint64_t) s.rows * 2 : code_bytes * 2;
}

/// The weights of one dense matvec at one shape: `copies` copies of them, filled with the bytes the format reads.
static DenseWeights dense_weights(VulkanDevice& dev, const DenseSpec& f, const DenseShape& s, int copies) {
    DenseWeights w;
    const uint64_t code_bytes = (uint64_t) s.rows * s.K, scale_bytes = (uint64_t) s.rows * 2;
    if (f.format == DenseFormat::Fp8) {
        w.w = alloc_span(dev, code_bytes * copies, Dtype::U8, code_bytes * copies);
        w.scales = alloc_span(dev, scale_bytes * copies, Dtype::BF16, (uint64_t) s.rows * copies);
        fill_random(dev, w.w, code_bytes * copies, [](uint32_t r) { return (uint8_t) (r & 0x77); });   // small exponents, both signs avoided: sums stay finite
        fill_random(dev, w.scales, scale_bytes * copies, [](uint32_t r) { return (uint8_t) ((r & 1u) ? 0x3C : 0x3D); });   // bf16 ~ 0.01..0.03 (each half-word: low byte random-ish, high byte 0x3C/0x3D)
    } else {
        w.w = weight_copies(dev, s.rows, s.K, copies);
    }
    return w;
}

/// One variant of a dense matvec: the bits against the base, and the measurement.
static void measure_dense_variant(VulkanDevice& dev, const Options& opt, bool sg32, const DenseSpec& f, const DenseCase& c, const Variant& v, std::vector<float>& base_out) {
    if (v.needs_sg32 && !sg32) return;
    clear_substitutes(dev);
    if (v.from != ShaderId::Count) dev.set_shader_substitute(v.from, v.to, v.divisor);
    const OpTable& t = dev.ops();
    auto issue = [&](int i) {
        Span wi = copy_slice(c.weights.w, i, c.copies);
        if (f.format == DenseFormat::Fp8) {
            Span si = copy_slice(c.weights.scales, i, c.copies);
            return t.matvec_fp8_rows(dev, dev.queue(), wi, si, c.x, c.y, c.shape.rows, c.shape.K);
        }
        return t.matvec_bf16(dev, dev.queue(), wi, c.x, c.y, c.shape.rows, c.shape.K);
    };
    // the bits: copy 0 once
    Outcome o = issue(0);
    std::vector<float> out;
    if (o.ok) { (void) dev.sync(); out = download_floats(dev, c.y); }
    const char* bits = "n/a";
    if (std::strcmp(v.name, "base") == 0) base_out = out;
    else bits = same_bits(out, base_out) ? "same" : "NOT-IDENTICAL";
    if (v.identical && std::strcmp(bits, "NOT-IDENTICAL") == 0) { std::printf("FAIL: %s variant %s (%s) is not bit-identical to the base\n", f.op, v.name, c.shape.name); ++g_fail; }
    const Timing tm = measure(dev, v.from == ShaderId::Count ? f.op : f.bench, opt.warm, opt.smoke ? 3 : opt.iters, issue);
    if (tm.ok) report(f.op, c.shape.name, v.name, bits, tm, (double) c.copy_bytes, c.shape.calls);
}

/// The dense matvecs at the model's shapes: bf16 and fp8, each with its variants side by side.
static void bench_dense(VulkanDevice& dev, const Options& opt, bool sg32, const DenseSpec& f) {
    const OpTable& t = dev.ops();
    const bool fp8 = f.format == DenseFormat::Fp8;
    if (!op_present(dev, fp8 ? t.matvec_fp8_rows != nullptr : t.matvec_bf16 != nullptr, f.op)) return;
    const std::vector<DenseShape>& shapes = opt.smoke ? f.smoke : f.full;
    const Variant variants[] = {
        {"base", ShaderId::Count, ShaderId::Count, 1, true, false},
        {"rows4-per-workgroup", f.from, f.rows4, 4, true, false},
        {"tree-by-subgroup-shuffle", f.from, f.shuf, 1, true, true},
        {"wide-128bit-loads", f.from, f.wide, 1, false, false},
    };
    for (const DenseShape& s : shapes) {
        DenseCase c;
        c.shape = s;
        c.copy_bytes = dense_bytes(f, s);
        c.copies = (int) std::max<uint64_t>(2, std::min<uint64_t>(4096, opt.ws_bytes / c.copy_bytes));
        c.weights = dense_weights(dev, f, s, c.copies);
        c.x = upload_floats(dev, random_floats((size_t) s.K, -1.0f, 1.0f, f.seed));
        c.y = alloc_span(dev, (uint64_t) s.rows * 4, Dtype::F32, (uint64_t) s.rows);
        std::vector<float> base_out;
        for (const Variant& v : variants) measure_dense_variant(dev, opt, sg32, f, c, v, base_out);
        clear_substitutes(dev);
        for (Span* sp : {&c.weights.w, &c.weights.scales, &c.x, &c.y})
            if (sp->buf.bytes) dev.free(sp->buf);
    }
}

// ------------------------------------------------------------------------------------------------------------------ the NVFP4 experts, grouped gate/up and down, a decode token (8 pairs, 8 experts)

/// One variant of the experts: the shaders it puts in place of the grouped ones, and what the comparison must show.
struct ExpertVariant { const char* name; ShaderId gu, dn; bool identical, needs_sg32; uint32_t rows; };   // rows: rows a workgroup (the grid's x is divided by it)

/// The variants of the experts, each built another way, side by side.
static const ExpertVariant kExpertVariants[] = {
    {"base", ShaderId::Count, ShaderId::Count, true, false, 1},
    {"E2-arithmetic-fp4-decode", ShaderId::BenchGateUpArith, ShaderId::BenchDownArith, true, false, 1},
    {"E1-one-pair-group-as-per-pair", ShaderId::BenchGateUpC1, ShaderId::BenchDownC1, true, false, 1},
    {"E1+E2", ShaderId::BenchGateUpArithC1, ShaderId::BenchDownArithC1, true, false, 1},
    {"E1+E2+E3-shuffle-tree", ShaderId::BenchGateUpArithC1Shuf, ShaderId::BenchDownArithC1Shuf, true, true, 1},
    {"E1+E2+E4-rows4-staged-activation", ShaderId::BenchGateUpRows4, ShaderId::BenchDownRows4, true, false, 4},
    {"E1+E2+E4-rows8-staged-activation", ShaderId::BenchGateUpRows8, ShaderId::BenchDownRows8, true, false, 8},
    {"BEST-E1+E2+E3+E4-rows4-staged-shuffle", ShaderId::BenchGateUpRows4Shuf, ShaderId::BenchDownRows4Shuf, true, true, 4},
};

/// What the measurements of the experts share: the device, the options, the shape of the model and the buffers of one call.
struct ExpertBench {
    VulkanDevice& dev;
    const Options& opt;
    const OpTable& ops;
    bool sg32 = false;
    int n_embd = 0, n_ff = 0, n_expert = 0, pairs = 0, calls = 0, P = 0, plan_n = 0;
    uint64_t gu_row = 0, d_row = 0, up_off = 0, down_off = 0, tail_off = 0, blob = 0, stride = 0;
    Span bank, table, ids_dev, plan, x, h, hq_in, y;
    double gu_bytes = 0, dn_bytes = 0;

    ExpertBench(VulkanDevice& d, const Options& o, bool subgroups) : dev(d), opt(o), ops(d.ops()), sg32(subgroups) {}
};

// the inputs of the experts: the NVFP4 blob geometry, the bank of experts, the routing of every call and the device's plan of it
static bool prepare_expert_bench(ExpertBench& b) {
    const Options& opt = b.opt;
    const int n_expert_all = opt.smoke ? 16 : 256;
    // NVFP4 blob geometry (vk_ops_moe.cpp): 36 bytes per 64 values; [gate rows | up rows | down rows | tail 16 bytes]
    b.gu_row = (uint64_t) b.n_embd / 64 * 36;
    b.d_row = (uint64_t) b.n_ff / 64 * 36;
    b.up_off = b.gu_row * b.n_ff;
    b.down_off = 2 * b.up_off;
    b.tail_off = b.down_off + b.d_row * b.n_embd;
    b.blob = b.tail_off + 16;
    b.stride = (b.blob + 255) / 256 * 256;
    b.n_expert = (int) std::min<uint64_t>((uint64_t) n_expert_all, std::max<uint64_t>(b.pairs, opt.ws_bytes / b.stride));
    const uint64_t bank_bytes = b.stride * (uint64_t) b.n_expert;
    b.bank = alloc_span(b.dev, bank_bytes, Dtype::U8, bank_bytes);
    fill_random(b.dev, b.bank, bank_bytes, [](uint32_t r) { return (uint8_t) r; });
    {   // the tails: the three f32 scales of the blob, finite (the random bytes would not be)
        const float tail[4] = {0.015625f, 0.0078125f, 0.00390625f, 0.0f};
        for (int e = 0; e < b.n_expert; ++e) (void) b.dev.upload(b.bank.buf, (uint64_t) e * b.stride + b.tail_off, tail, 16, b.dev.queue());
    }
    std::vector<int32_t> tab((size_t) b.n_expert * 2);
    for (int e = 0; e < b.n_expert; ++e) { tab[(size_t) e * 2] = 0; tab[(size_t) e * 2 + 1] = (int32_t) ((uint64_t) e * b.stride); }
    b.table = upload_ints(b.dev, tab);
    b.calls = opt.smoke ? 3 : opt.iters + opt.warm;
    // the routing of each call: 8 distinct experts, then the device's plan of them
    std::vector<int32_t> ids((size_t) b.calls * b.pairs);
    for (int c = 0; c < b.calls; ++c) {
        std::vector<int32_t> pool((size_t) b.n_expert);
        for (int e = 0; e < b.n_expert; ++e) pool[(size_t) e] = e;
        for (int j = 0; j < b.pairs; ++j) {
            const size_t pick = (size_t) j + next_u32() % (pool.size() - (size_t) j);
            std::swap(pool[(size_t) j], pool[pick]);
            ids[(size_t) c * b.pairs + j] = pool[(size_t) j];
        }
    }
    b.ids_dev = upload_ints(b.dev, ids);
    b.P = b.pairs;
    b.plan_n = moe_plan_ints(b.P);
    b.plan = alloc_span(b.dev, (uint64_t) b.calls * b.plan_n * 4, Dtype::I32, (uint64_t) b.calls * b.plan_n);
    for (int c = 0; c < b.calls; ++c) {
        MoePlanArgs a;
        a.ids = b.ids_dev; a.ids.offset = (uint64_t) c * b.pairs; a.ids.count = (uint64_t) b.pairs;
        a.plan = b.plan; a.plan.offset = (uint64_t) c * b.plan_n; a.plan.count = (uint64_t) b.plan_n;
        a.pairs = b.P; a.k = 8; a.n_expert = b.n_expert; a.group_max = 16;
        const Outcome o = b.ops.moe_plan(b.dev, b.dev.queue(), a);
        if (!o.ok) { std::printf("FAIL: moe_plan: %s\n", o.why.c_str()); ++g_fail; return false; }
    }
    (void) b.dev.sync();
    b.x = upload_floats(b.dev, random_floats((size_t) b.n_embd, -1.0f, 1.0f, 8));
    b.h = alloc_span(b.dev, (uint64_t) b.pairs * b.n_ff * 4, Dtype::F32, (uint64_t) b.pairs * b.n_ff);
    b.hq_in = upload_floats(b.dev, random_floats((size_t) b.pairs * b.n_ff, -1.0f, 1.0f, 9));
    b.y = alloc_span(b.dev, (uint64_t) b.pairs * b.n_embd * 4, Dtype::F32, (uint64_t) b.pairs * b.n_embd);
    b.gu_bytes = (double) b.pairs * (double) (2 * b.up_off);
    b.dn_bytes = (double) b.pairs * (double) (b.d_row * b.n_embd);
    return true;
}

// the banks of one call: the experts, the table and the device's plan of the pairs
static ExpertBanks banks_for(const ExpertBench& b, int c) {
    ExpertBanks e;
    e.banks.push_back(b.bank);
    e.table = b.table;
    e.n_experts = b.n_expert;
    e.blob_bytes = b.blob;
    e.groups = b.plan;
    e.groups.offset = (uint64_t) c * b.plan_n + (uint64_t) b.P;
    e.groups.count = 4 * (uint64_t) b.P;
    e.n_groups = b.P;
    e.group_max = 16;
    return e;
}

// the experts of one call, in the order the plan gives them
static Span sorted_ids(const ExpertBench& b, int c) {
    Span s = b.plan; s.offset = (uint64_t) c * b.plan_n; s.count = (uint64_t) b.P;
    return s;
}

// the gate/up of one call
static Outcome gate_up_call(const ExpertBench& b, int c) {
    return b.ops.moe_gate_up_banked(b.dev, b.dev.queue(), MoeGateUpBankedArgs{.fmt = ExpertFormat::Nvfp4, .banks = banks_for(b, c), .ids = sorted_ids(b, c), .x = b.x, .h = b.h, .pairs = b.pairs, .k = 1, .n_embd = b.n_embd, .n_ff = b.n_ff, .swiglu_limit = 7.0f});
}

// the down of one call
static Outcome down_call(const ExpertBench& b, int c) {
    return b.ops.moe_down_banked(b.dev, b.dev.queue(), MoeDownBankedArgs{.fmt = ExpertFormat::Nvfp4, .banks = banks_for(b, c), .ids = sorted_ids(b, c), .h = b.hq_in, .y = b.y, .pairs = b.pairs, .n_embd = b.n_embd, .n_ff = b.n_ff});
}

// the two lines of a variant: the gate/up and the down
static void print_expert_variant(const ExpertBench& b, const ExpertVariant& v, const char* bits, const Timing& tg, const Timing& td) {
    if (tg.ok) report("moe_gate_up_grouped_nvfp4", "8-experts-2048x512", v.name, bits, tg, b.gu_bytes, 40);
    if (td.ok) report("moe_down_grouped_nvfp4", "8-experts-512x2048", v.name, bits, td, b.dn_bytes, 40);
}

// one measured variant: the shaders it substitutes, the bits against the base, and the two measurements
static void measure_expert_variant(ExpertBench& b, const ExpertVariant& v, std::vector<float>& base_h, std::vector<float>& base_y) {
    if (v.needs_sg32 && !b.sg32) return;
    clear_substitutes(b.dev);
    if (v.gu != ShaderId::Count) {
        b.dev.set_shader_substitute(ShaderId::MoeGateUpGroupedNvfp4, v.gu, v.rows, true);
        b.dev.set_shader_substitute(ShaderId::MoeDownGroupedNvfp4, v.dn, v.rows, true);
    }
    Outcome o = gate_up_call(b, 0);
    if (o.ok) o = down_call(b, 0);
    std::vector<float> oh, oy;
    if (o.ok) { (void) b.dev.sync(); oh = download_floats(b.dev, b.h); oy = download_floats(b.dev, b.y); }
    const char* bits = "n/a";
    if (std::strcmp(v.name, "base") == 0) { base_h = oh; base_y = oy; }
    else bits = same_bits(oh, base_h) && same_bits(oy, base_y) ? "same" : "NOT-IDENTICAL";
    if (v.identical && std::strcmp(bits, "NOT-IDENTICAL") == 0) { std::printf("FAIL: experts variant %s is not bit-identical to the base\n", v.name); ++g_fail; }
    const Timing tg = measure(b.dev, v.gu == ShaderId::Count ? "moe_gate_up_grouped" : "bench_gate_up", b.opt.warm, b.opt.smoke ? 2 : b.opt.iters, [&](int c) { return gate_up_call(b, c); });
    const Timing td = measure(b.dev, v.gu == ShaderId::Count ? "moe_down_grouped" : "bench_down", b.opt.warm, b.opt.smoke ? 2 : b.opt.iters, [&](int c) { return down_call(b, c); });
    print_expert_variant(b, v, bits, tg, td);
}

void bench_experts(VulkanDevice& dev, const Options& opt, bool sg32) {
    const OpTable& t = dev.ops();
    if (!op_present(dev, t.moe_gate_up_banked != nullptr && t.moe_down_banked != nullptr && t.moe_plan != nullptr, "moe_gate_up_banked, moe_down_banked, moe_plan")) return;
    ExpertBench b(dev, opt, sg32);
    b.n_embd = opt.smoke ? 128 : 2048;
    b.n_ff = opt.smoke ? 128 : 512;
    b.pairs = 8;
    if (!prepare_expert_bench(b)) return;
    std::vector<float> base_h, base_y;
    for (const ExpertVariant& v : kExpertVariants) measure_expert_variant(b, v, base_h, base_y);
    clear_substitutes(dev);
    for (Span* sp : {&b.bank, &b.table, &b.ids_dev, &b.plan, &b.x, &b.h, &b.hq_in, &b.y}) dev.free(sp->buf);
}


// ------------------------------------------------------------------------------------------------------------------ the ops that are already near the ceiling (calibration), and attention

void bench_calibration(VulkanDevice& dev, const Options& opt) {
    const OpTable& t = dev.ops();
    if (!op_present(dev, t.matvec_i8_rows != nullptr, "matvec_i8_rows")) return;
    struct Shape { const char* name; int rows1, rows2, K; };
    const std::vector<Shape> shapes = opt.smoke ? std::vector<Shape>{{"smoke-pair", 32, 16, 256}}
                                                : std::vector<Shape>{{"delta-net-qkv+gate-8192+4096x2048", 8192, 4096, 2048}, {"sparse-q+indexer-8192+512x2048", 8192, 512, 2048}};
    for (const Shape& s : shapes) {
        const uint64_t b1 = (uint64_t) s.rows1 * s.K + (uint64_t) s.rows1 * 4, b2 = (uint64_t) s.rows2 * s.K + (uint64_t) s.rows2 * 4;
        const int copies = (int) std::max<uint64_t>(2, std::min<uint64_t>(64, opt.ws_bytes / (b1 + b2)));
        Span w1 = alloc_span(dev, b1 * copies, Dtype::U8, b1 * copies), w2 = alloc_span(dev, b2 * copies, Dtype::U8, b2 * copies);
        fill_random(dev, w1, b1 * copies, [](uint32_t r) { return (uint8_t) r; });
        fill_random(dev, w2, b2 * copies, [](uint32_t r) { return (uint8_t) r; });
        // the scales at the end of each copy must be finite floats: patch every copy's scale tail to 0.01
        for (int c = 0; c < copies; ++c) {
            const std::vector<float> sc1((size_t) s.rows1, 0.01f), sc2((size_t) s.rows2, 0.01f);
            (void) dev.upload(w1.buf, (uint64_t) c * b1 + (uint64_t) s.rows1 * s.K, sc1.data(), sc1.size() * 4, dev.queue());
            (void) dev.upload(w2.buf, (uint64_t) c * b2 + (uint64_t) s.rows2 * s.K, sc2.data(), sc2.size() * 4, dev.queue());
        }
        Span x = upload_floats(dev, random_floats((size_t) s.K, -1.0f, 1.0f, 12));
        Span y1 = alloc_span(dev, (uint64_t) s.rows1 * 4, Dtype::F32, (uint64_t) s.rows1), y2 = alloc_span(dev, (uint64_t) s.rows2 * 4, Dtype::F32, (uint64_t) s.rows2);
        auto sub = [&](const Span& w, uint64_t bytes, int i, uint64_t rows) { Span r = w; r.offset = (uint64_t) (i % copies) * bytes; r.count = bytes; (void) rows; return r; };
        const Timing tr = measure(dev, "matvec_i8_rows", opt.warm, opt.smoke ? 3 : std::min(opt.iters, 100), [&](int i) { return t.matvec_i8_rows(dev, dev.queue(), sub(w1, b1, i, s.rows1), x, y1, s.rows1, s.K); });
        if (tr.ok) report("matvec_i8_rows", s.name, "production (the first matrix alone)", "n/a", tr, (double) b1);
        for (Span* sp : {&w1, &w2, &x, &y1, &y2}) dev.free(sp->buf);
    }
    // the small single calls whose time is latency: the pick over the vocabulary, and the router's top-8 of 256
    if (t.argmax != nullptr) {
        const int V = opt.smoke ? 4096 : 248320;
        Span logits = upload_floats(dev, random_floats((size_t) V, -10.0f, 10.0f, 21));
        Span pick = alloc_span(dev, 16, Dtype::I32, 1);
        const Timing ta = measure(dev, "argmax", opt.warm, opt.smoke ? 3 : opt.iters, [&](int) { return t.argmax(dev, dev.queue(), logits, pick, V); });
        if (ta.ok) report("argmax", "vocab=" + std::to_string(V), "production", "n/a", ta, (double) V * 4, 1);
        dev.free(logits.buf);
        dev.free(pick.buf);
    }
    if (t.moe_route != nullptr) {
        const int E = opt.smoke ? 16 : 256, K = 8;
        Span lg = upload_floats(dev, random_floats((size_t) E, -5.0f, 5.0f, 22));
        Span ids = alloc_span(dev, 64, Dtype::I32, 8), wts = alloc_span(dev, 64, Dtype::F32, 8);
        const Timing tr = measure(dev, "moe_route", opt.warm, opt.smoke ? 3 : opt.iters, [&](int) { return t.moe_route(dev, dev.queue(), MoeRouteArgs{.logits = lg, .ids = ids, .weights = wts, .rows = 1, .n_expert = E, .k = K, .renorm = true, .renorm_floor = 1e-20f}); });
        if (tr.ok) report("moe_route", "experts=" + std::to_string(E) + ",k=8", "production", "n/a", tr, (double) E * 4, 40);
        for (Span* sp : {&lg, &ids, &wts}) dev.free(sp->buf);
    }
}

void bench_attend(VulkanDevice& dev, const Options& opt) {
    const OpTable& t = dev.ops();
    if (!op_present(dev, t.qsa_attend_splitk != nullptr && t.qsa_merge != nullptr, "qsa_attend_splitk, qsa_merge")) return;
    constexpr int kHeads = 16, kKv = 2, kHd = 256, kPage = 4;
    const int cells_max = opt.smoke ? 64 : 2052, cap = opt.smoke ? 64 : 2051, chunk = 64;
    const AttendGeometry geom{kHeads, kKv, kHd, kPage, cap, chunk};
    const int pages = cells_max / kPage;
    const uint64_t pool_rows = (uint64_t) pages * kKv * kPage, pool_bytes = pool_rows * kHd * 2;
    Span k = alloc_span(dev, pool_bytes, Dtype::F16, pool_rows * kHd), v = alloc_span(dev, pool_bytes, Dtype::F16, pool_rows * kHd);
    // f16 values of small magnitude: the high byte of each half 0x30..0x3B (|x| 0.125..1), the low byte random
    auto half_bytes = [](uint32_t r) { static uint32_t n = 0; return (uint8_t) ((++n & 1u) ? (r & 0xFF) : (0x30 + (r % 12))); };
    fill_random(dev, k, pool_bytes, [&](uint32_t r) { return half_bytes(r); });
    fill_random(dev, v, pool_bytes, [&](uint32_t r) { return half_bytes(r); });
    std::vector<int32_t> table((size_t) pages);
    for (int p = 0; p < pages; ++p) table[(size_t) p] = p;
    Span tab = upload_ints(dev, table);
    Span q = upload_floats(dev, random_floats((size_t) kHeads * kHd, -1.0f, 1.0f, 14));
    Span part = alloc_span(dev, (uint64_t) (qsa_attend_scratch_floats(1, cap, chunk, kHeads, kHd) + 4) * 4, Dtype::F32, (uint64_t) qsa_attend_scratch_floats(1, cap, chunk, kHeads, kHd) + 4);
    Span out = alloc_span(dev, (uint64_t) kHeads * kHd * 4, Dtype::F32, (uint64_t) kHeads * kHd);
    for (const int count : opt.smoke ? std::vector<int>{16, 64} : std::vector<int>{70, 256, 1024, 2051}) {
        std::vector<int32_t> sel((size_t) (1 + cap), 0);
        sel[0] = count;
        for (int j = 0; j < count; ++j) sel[(size_t) (1 + j)] = j;
        Span ss = upload_ints(dev, sel);
        const QsaAttendArgs a = attend_args(geom, q, k, v, tab, ss, part, out);
        const double bytes = (double) count * kKv * kHd * 2 * 2;   // K and V of the selected cells, f16
        const Timing ta = measure(dev, "qsa_attend_splitk", opt.warm, opt.smoke ? 3 : opt.iters, [&](int) { return t.qsa_attend_splitk(dev, dev.queue(), a); });
        if (ta.ok) report("qsa_attend_splitk", "cells=" + std::to_string(count) + ",cap=" + std::to_string(cap), "production", "n/a", ta, bytes, 10);
        if (const std::string why = qsa_attend_lanes_refusal(dev); !why.empty()) {
            std::printf("BENCH-SKIP %s\n", why.c_str());
        } else {   // an invocation a (cell, query head), qsa_attend_lanes.comp: the same partials, bit for bit
            const size_t written = (size_t) qsa_attend_scratch_floats(1, cap, chunk, kHeads, kHd) * 4;
            const std::vector<float> want = download_floats(dev, part);
            const Timing tl = measure(dev, "qsa_attend_lanes", opt.warm, opt.smoke ? 3 : opt.iters, [&](int) { return qsa_attend_splitk_lanes(dev, dev.queue(), a); });
            const std::vector<float> got = download_floats(dev, part);
            const bool same = std::memcmp(want.data(), got.data(), written) == 0;
            CHECK_MSG(same, "qsa_attend_lanes at %d cells: not the production bits", count);
            if (tl.ok) report("qsa_attend_splitk", "cells=" + std::to_string(count) + ",cap=" + std::to_string(cap), "lane-per-cell-and-head", same ? "same" : "DIFFERENT", tl, bytes, 10);
        }
        const Timing tm = measure(dev, "qsa_merge", opt.warm, opt.smoke ? 3 : opt.iters, [&](int) { return t.qsa_merge(dev, dev.queue(), a); });
        if (tm.ok) report("qsa_merge", "cells=" + std::to_string(count) + ",cap=" + std::to_string(cap), "production", "n/a", tm, (double) kHeads * kHd * 4, 10);
        dev.free(ss.buf);
    }
    for (Span* sp : {&k, &v, &tab, &q, &part, &out}) dev.free(sp->buf);
}

// ------------------------------------------------------------------------------------------------------------------ overlap: what the barrier between commands costs

/// The GPU time from the first of `n` commands' start to the last one's end (the profiler's span), the barrier between them recorded or left out (a test hook: the commands are independent).
double span_us(VulkanDevice& dev, bool barriers, int n, const std::function<Outcome(int)>& issue) {
    dev.set_barriers_elided(!barriers);
    Outcome o = dev.profile_begin((uint32_t) std::min(4000, n * 2 + 32));
    for (int i = 0; i < n && o.ok; ++i) o = issue(i);
    VulkanDevice::ProfReport rep;
    const Outcome e = dev.profile_end(rep);
    dev.set_barriers_elided(false);
    if (!o.ok || !e.ok) { std::printf("FAIL: span: %s %s\n", o.why.c_str(), e.why.c_str()); ++g_fail; return 0; }
    return rep.gpu_span_ms * 1000.0;
}

void bench_overlap(VulkanDevice& dev, const Options& opt) {
    const OpTable& t = dev.ops();
    const int n = opt.smoke ? 4 : 64;
    {   // the fixed cost of one command: an empty dispatch (one workgroup that does nothing), one after another
        Span in = alloc_span(dev, 4096, Dtype::U8, 4096), out = alloc_span(dev, 4096, Dtype::I32, 1024);
        Binding b[2];
        dev.binding_of(in.buf, b[0]);
        dev.binding_of(out.buf, b[1]);
        struct { uint32_t vec_count, groups; } pc{0, 1};
        auto issue = [&](int) { return dev.dispatch(*static_cast<VulkanQueue*>(&dev.queue()), ShaderId::BenchStreamRead, b, 2, &pc, sizeof pc, 1, 1); };
        (void) span_us(dev, true, n, issue);   // warm-up (pipeline creation)
        const double with = span_us(dev, true, n, issue) / n, without = span_us(dev, false, n, issue) / n;
        std::printf("BENCH op=empty_dispatch shape=%d-in-a-row variant=barrier-between bits=n/a us=%.2f min_us=%.2f gbps=0 bytes=0 calls_step=1223 proj_ms_step=%.3f\n", n, with, with, with * 1223 / 1000.0);
        std::printf("BENCH op=empty_dispatch shape=%d-in-a-row variant=no-barrier bits=n/a us=%.2f min_us=%.2f gbps=0 bytes=0 calls_step=1223 proj_ms_step=%.3f\n", n, without, without, without * 1223 / 1000.0);
        std::printf("BENCH-SUMMARY empty dispatch: %.2f us a command with the barrier, %.2f without: the fixed cost of one command's barrier is %.2f us, 1223 commands a step = %.2f ms\n", with, without, with - without,
                    (with - without) * 1223 / 1000.0);
        dev.free(in.buf);
        dev.free(out.buf);
    }
    if (!op_present(dev, t.matvec_bf16 != nullptr, "matvec_bf16")) return;
    // small independent matvecs, each its own output: the model's router, shared-expert gate and injection shapes, n of them back to back
    const std::vector<DenseShape> shapes = opt.smoke ? std::vector<DenseShape>{{"smoke-gate", 1, 256, 40}, {"smoke-inject", 4, 512, 80}}
                                                     : std::vector<DenseShape>{{"shexp-gate-1x2048", 1, 2048, 40}, {"inject-4x8192", 4, 8192, 80}, {"router-256x2048", 256, 2048, 40}};
    for (const DenseShape& s : shapes) {
        const uint64_t row_bytes = (uint64_t) s.rows * s.K * 2;
        const int copies = (int) std::max<uint64_t>(2, std::min<uint64_t>(4096, opt.ws_bytes / row_bytes));
        Span w = weight_copies(dev, s.rows, s.K, copies);
        Span x = upload_floats(dev, random_floats((size_t) s.K, -1.0f, 1.0f, 31));
        Span y = alloc_span(dev, (uint64_t) n * s.rows * 4, Dtype::F32, (uint64_t) n * s.rows);   // a row of outputs for each of the n calls
        auto issue = [&](int i) {
            Span wi = copy_slice(w, i, copies), yi = y;
            yi.offset = (uint64_t) i * s.rows;
            yi.count = (uint64_t) s.rows;
            return t.matvec_bf16(dev, dev.queue(), wi, x, yi, s.rows, s.K);
        };
        (void) span_us(dev, true, n, issue);
        std::vector<float> ref;
        const double with = span_us(dev, true, n, issue) / n;
        (void) dev.sync();
        ref = download_floats(dev, y);
        const double without = span_us(dev, false, n, issue) / n;
        (void) dev.sync();
        const std::vector<float> got = download_floats(dev, y);
        const char* bits = same_bits(ref, got) ? "same" : "NOT-IDENTICAL";
        if (!same_bits(ref, got)) { std::printf("FAIL: independent matvecs differ with no barrier between them (%s)\n", s.name); ++g_fail; }
        std::printf("BENCH op=matvec_bf16_x%d shape=%s variant=barrier-between bits=n/a us=%.2f min_us=%.2f gbps=%.1f bytes=%.0f calls_step=%d proj_ms_step=%.3f\n", n, s.name, with, with,
                    with > 0 ? (double) row_bytes / with / 1000.0 : 0.0, (double) row_bytes, s.calls, with * s.calls / 1000.0);
        std::printf("BENCH op=matvec_bf16_x%d shape=%s variant=no-barrier-between bits=%s us=%.2f min_us=%.2f gbps=%.1f bytes=%.0f calls_step=%d proj_ms_step=%.3f\n", n, s.name, bits, without, without,
                    without > 0 ? (double) row_bytes / without / 1000.0 : 0.0, (double) row_bytes, s.calls, without * s.calls / 1000.0);
        std::printf("BENCH-SUMMARY overlap %s: %.2f us a call back to back with barriers, %.2f with none between: %.2f ms a step over %d calls if each overlapped its neighbour\n", s.name, with, without,
                    (with - without) * s.calls / 1000.0, s.calls);
        for (Span* sp : {&w, &x, &y}) dev.free(sp->buf);
    }
}

// ------------------------------------------------------------------------------------------------------------------ slots

// attention decomposition (DW): the production qsa_attend_splitk is measured in bench_attend; a variant shader is added the way the others are: a ShaderId (vk_device.hpp), a line in vk_shaders.def (and the shader's header included in vk_shaders.cpp), a
// cmake line, an entry in the `variants` table there, and set_shader_substitute(ShaderId::QsaAttendF16, <the new id>, <grid divisor>, <divide x>), compared with the production output bit for bit.
// cooperative matrix (f16, NOT bit-identical): not in this round: it needs the device created with VK_KHR_cooperative_matrix, shaderFloat16 and 16-bit storage (vk_device.cpp's feature chain), the tile
// shapes the device lists, and a shader per shape; see the real device's run.

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") { opt.smoke = true; opt.ws_bytes = 8ull << 20; opt.iters = 3; opt.warm = 1; }
        else if (a == "--only" && i + 1 < argc) opt.only = argv[++i];
        else if (a == "--ws-mb" && i + 1 < argc) opt.ws_bytes = (uint64_t) std::atoll(argv[++i]) << 20;
        else if (a == "--iters" && i + 1 < argc) opt.iters = std::atoi(argv[++i]);
    }
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_sync_timeout_ns(300ull * 1000000000ull);
    CHECK(dev.set_batching(true).ok);
    const bool sg32 = dev.desc().caps.subgroup_size == 32;
    std::printf("microbench: device %s, subgroup size %u, %s, working set %llu MB, %d iterations (+%d warm-up)\n", dev.desc().name.c_str(), dev.desc().caps.subgroup_size, opt.smoke ? "SMOKE (times mean nothing)" : "full",
                (unsigned long long) (opt.ws_bytes >> 20), opt.iters, opt.warm);
    const auto want = [&](const char* name) { return opt.only.empty() || opt.only == name; };
    double ceiling = 0;
    if (want("stream")) ceiling = bench_stream(dev, opt);
    if (want("stream")) std::printf("BENCH-SUMMARY streaming ceiling %.1f GB/s (the best of the grids tried)\n", ceiling);
    if (want("experts")) bench_experts(dev, opt, sg32);
    if (want("bf16")) bench_dense(dev, opt, sg32, kBf16Spec);
    if (want("fp8")) bench_dense(dev, opt, sg32, kFp8Spec);
    if (want("calibration")) bench_calibration(dev, opt);
    if (want("attend")) bench_attend(dev, opt);
    if (want("overlap")) bench_overlap(dev, opt);
    return finish("vulkan_microbench");
}

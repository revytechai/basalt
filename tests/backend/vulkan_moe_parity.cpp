// tests/backend/vulkan_moe_parity.cpp - the routed half of a mixture-of-experts layer on the Vulkan backend (T2a): moe_route,
// moe_gate_up_fp4, moe_down_fp4 and moe_combine, for Qwen4-35B-A3B's shapes (n_embd 2048, expert width 512, 256 experts, top 8).
//
// Run by ctest as `vulkan_moe_parity route`, `experts nvfp4`, `experts mxfp8` and `combine`. An op the table leaves null is a FAIL
// named "not implemented", never a skip.
//
//  * route: against a host reference of the model's rule (softmax over all experts, stable descending order with ties by index,
//    gather, the sum clamped below, divide). The ids are exact; the weights are held to kRouteWeightRelTol. An exact tie goes to
//    the lower index, also across the cut at k. The clamp: with finite logits the sum of the top k is at least k / n_expert, far
//    above 2^-14, so at the model's floor the clamp never acts (asserted); a raised floor acts, and the result must change.
//  * experts: the blobs are random bytes in the exact block layout (every code, the special scale bytes, the NaN codes); the oracle
//    is kernels::cpu::native_gu_rows / native_down_rows over the same bytes with the same Q8_0-rounded activation. The device reads
//    that activation as the f32 values the Q8_0 blocks hold and accumulates in f32 in another order, so the bound is
//    kFp4RelTol, named; pair independence is asserted bit for bit across pair counts and orders.
//  * combine: the contract of native_moe_combine, bit for bit; each other order a combine could take (reversed, unfused, the shared
//    row first) gives other bits on the constructed input, so a shader that summed that way would fail the same comparison.
#include "vulkan_test_util.hpp"

#if BASALT_MOE_ORACLE
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace vkt;
#if BASALT_MOE_ORACLE
namespace cpu = basalt::kernels::cpu;
#endif

static constexpr double kFp4RelTol = 3e-5;          // |got - ref| / (|ref| + kFp4Floor * max|ref|): f32 accumulation against ggml's order
static constexpr double kFp4Floor = 1e-2;
static constexpr double kRouteWeightRelTol = 1e-5;  // f32 exp and divide against the host reference in double
static constexpr double kRenormFloor = 6.103515625e-05;   // 2^-14, the model's lower clamp (the reference's own copy of the value)




// ------------------------------------------------------------------------------------------------------------ route

struct RouteRef { std::vector<int> ids; std::vector<double> w; double sum = 0; };

// the model's rule in double: softmax over ALL experts, stable descending argsort (ties by index), gather, clamp the sum, divide
static RouteRef route_reference(const float* logits, int n, int k, bool renorm, double floor_) {
    double mx = logits[0];
    for (int e = 1; e < n; ++e) mx = std::max(mx, (double) logits[e]);
    std::vector<double> p(n);
    double sum = 0;
    for (int e = 0; e < n; ++e) { p[e] = std::exp((double) logits[e] - mx); sum += p[e]; }
    for (double& v : p) v /= sum;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
    RouteRef r;
    for (int i = 0; i < k; ++i) { r.ids.push_back(order[i]); r.sum += p[order[i]]; }
    const double scale = renorm ? std::max(r.sum, floor_) : 1.0;
    for (int i = 0; i < k; ++i) r.w.push_back(p[order[i]] / scale);
    return r;
}

/// What one routing run needs: the logits, the shape of the run and what is compared.
struct RouteRun {
    Device& dev;
    const char* label;
    const std::vector<float>& logits;
    int rows;
    int n;
    int k;
    bool renorm;
    double floor_;
    bool exact_ids = true;
};

/// One moe_route run on the device: the spans it wrote into (the caller frees them) and what the op said.
struct RouteCall {
    Outcome o;
    bool upload_ok = false;    // the logits went up
    Span logits, weights, ids;
};

/// One moe_route run on the device: the logits uploaded, the ids and the weights written, the op's answer.
static RouteCall route_on_the_device(Device& dev, const std::vector<float>& logits, int rows, int n, int k, bool renorm, double floor_) {
    RouteCall call;
    bool ok = true;
    call.logits = upload_floats(dev, logits, &ok);
    call.weights = scratch_floats(dev, (size_t) rows * k);
    call.ids = upload_ints(dev, std::vector<int32_t>((size_t) rows * k, -1));
    call.upload_ok = ok;
    call.o = dev.ops().moe_route(dev, dev.queue(), MoeRouteArgs{.logits = call.logits, .ids = call.ids, .weights = call.weights, .rows = rows, .n_expert = n, .k = k, .renorm = renorm, .renorm_floor = (float) floor_});
    return call;
}

static void run_route(const RouteRun& run) {
    RouteCall call = route_on_the_device(run.dev, run.logits, run.rows, run.n, run.k, run.renorm, run.floor_);
    CHECK_MSG(call.upload_ok, "%s: upload", run.label);
    CHECK_MSG(call.o.ok, "%s: %s", run.label, call.o.why.c_str());
    if (call.o.ok) {
        const std::vector<int32_t> ids = download_ints(run.dev, call.ids);
        const std::vector<float> w = download_floats(run.dev, call.weights);
        int id_bad = 0;
        double worst = 0;
        for (int r = 0; r < run.rows; ++r) {
            const RouteRef ref = route_reference(&run.logits[(size_t) r * run.n], run.n, run.k, run.renorm, run.floor_);
            for (int i = 0; i < run.k; ++i) {
                if (ids[(size_t) r * run.k + i] != ref.ids[i]) ++id_bad;
                worst = std::max(worst, std::fabs(w[(size_t) r * run.k + i] - ref.w[i]) / ref.w[i]);
            }
        }
        if (run.exact_ids) CHECK_MSG(id_bad == 0, "%s: %d ids differ from the reference", run.label, id_bad);
        CHECK_MSG(worst <= kRouteWeightRelTol, "%s: weights worst rel %.3g > %.3g", run.label, worst, kRouteWeightRelTol);
        std::printf("%s: ids %s, weights worst rel %.3g (tolerance %.3g)\n", run.label, id_bad == 0 ? "exact" : "DIFFER", worst, kRouteWeightRelTol);
    }
    for (Span* s : {&call.logits, &call.weights, &call.ids}) run.dev.free(s->buf);
}

static int mode_route(Device& dev) {
    if (!op_present(dev, dev.ops().moe_route != nullptr, "moe_route")) return 1;
    struct Shape { int rows, n, k; };
    for (const Shape s : {Shape{16, 256, 8}, Shape{5, 512, 10}, Shape{3, 128, 8}, Shape{1, 256, 1}, Shape{4, 16, 16}}) {
        const std::vector<float> l = random_floats((size_t) s.rows * s.n, -6.0f, 6.0f, 100 + s.n + s.k);
        char label[80];
        std::snprintf(label, sizeof label, "moe_route rows=%d n_expert=%d k=%d", s.rows, s.n, s.k);
        run_route(RouteRun{dev, label, l, s.rows, s.n, s.k, true, kRenormFloor});
        // at the model's floor the clamp is inert for finite logits: the top k hold at least k / n_expert of the mass
        for (int r = 0; r < s.rows; ++r) CHECK(route_reference(&l[(size_t) r * s.n], s.n, s.k, true, 0.0).sum > 10 * kRenormFloor);
    }
    // renorm off: the weights are the softmax probabilities
    {
        const std::vector<float> l = random_floats(2 * 256, -4.0f, 4.0f, 7);
        run_route(RouteRun{dev, "moe_route renorm off", l, 2, 256, 8, false, kRenormFloor});
    }
    // exact ties: the lower index wins, also where the tie straddles the cut at k
    {
        const int n = 256, k = 8;
        std::vector<float> l(3 * (size_t) n, -3.0f);
        // row 0: five experts share the largest logit, scattered; they come out in index order, then the next block
        for (int e : {200, 3, 77, 5, 130}) l[e] = 2.0f;
        for (int e : {250, 9, 41}) l[e] = 1.0f;
        // row 1: the tie at the cut: 12 experts share the 3rd place, only the 6 lowest indices fit (k = 8, two above)
        l[(size_t) n + 90] = 5.0f; l[(size_t) n + 17] = 4.0f;
        for (int e : {255, 40, 41, 3, 100, 101, 102, 7, 8, 9, 200, 31}) l[(size_t) n + e] = 1.5f;
        // row 2: every logit equal: the ids are 0..7
        std::fill(l.begin() + 2 * (size_t) n, l.end(), 0.25f);
        RouteCall call = route_on_the_device(dev, l, 3, n, k, true, kRenormFloor);
        CHECK_MSG(call.o.ok, "tie: %s", call.o.why.c_str());
        if (call.o.ok) {
            const std::vector<int32_t> ids = download_ints(dev, call.ids);
            const std::vector<float> w = download_floats(dev, call.weights);
            const std::vector<int32_t> want0 = {3, 5, 77, 130, 200, 9, 41, 250};
            const std::vector<int32_t> want1 = {90, 17, 3, 7, 8, 9, 31, 40};
            const std::vector<int32_t> want2 = {0, 1, 2, 3, 4, 5, 6, 7};
            CHECK(std::equal(want0.begin(), want0.end(), ids.begin()));
            CHECK(std::equal(want1.begin(), want1.end(), ids.begin() + k));
            CHECK(std::equal(want2.begin(), want2.end(), ids.begin() + 2 * k));
            // tied experts get one weight, bit for bit
            CHECK(w[0] == w[1] && w[1] == w[2] && w[2] == w[3] && w[3] == w[4]);
            for (int i = 1; i < k; ++i) CHECK(w[2 * k + i] == w[2 * k]);
            std::printf("moe_route ties: ids row0 %d %d %d %d %d | row1 cut %d %d %d | row2 %d..%d\n", ids[0], ids[1], ids[2], ids[3], ids[4], ids[k + 5],
                        ids[k + 6], ids[k + 7], ids[2 * k], ids[2 * k + 7]);
        }
        for (Span* s : {&call.logits, &call.weights, &call.ids}) dev.free(s->buf);
    }
    // the clamp: a raised floor above the top k's sum divides by the floor, not by the sum, so the weights change
    {
        const int n = 256, k = 4;
        std::vector<float> l = random_floats(2 * (size_t) n, -3.0f, 3.0f, 21);
        const double sum0 = route_reference(&l[0], n, k, true, 0.0).sum;
        const double floor_hi = 4.0 * sum0;
        const RouteRef plain = route_reference(&l[0], n, k, true, 0.0), clamped = route_reference(&l[0], n, k, true, floor_hi);
        CHECK(std::fabs(plain.w[0] - clamped.w[0]) > 0.5 * plain.w[0]);   // the host reference itself says it changes
        run_route(RouteRun{dev, "moe_route raised floor (clamp acts)", l, 2, n, k, true, floor_hi});
        // and the device does differ from the unclamped answer: weights sum to sum/floor < 1 on row 0
        RouteCall call = route_on_the_device(dev, l, 2, n, k, true, floor_hi);
        CHECK(call.o.ok);
        const std::vector<float> w = download_floats(dev, call.weights);
        double s = 0;
        for (int i = 0; i < k; ++i) s += w[i];
        CHECK_MSG(std::fabs(s - 0.25) < 1e-4, "clamped weights sum to %.6g, want 0.25", s);
        for (Span* t : {&call.logits, &call.weights, &call.ids}) dev.free(t->buf);
    }
    // refusals name the argument
    {
        Span x = scratch_floats(dev, 8);
        Span ids = upload_ints(dev, std::vector<int32_t>(8, 0));
        expect_refusal(dev.ops().moe_route(dev, dev.queue(), MoeRouteArgs{.logits = x, .ids = ids, .weights = x, .rows = 1, .n_expert = 8, .k = 9, .renorm = true, .renorm_floor = (float) kRenormFloor}), "k");
        expect_refusal(dev.ops().moe_route(dev, dev.queue(), MoeRouteArgs{.logits = x, .ids = ids, .weights = x, .rows = 1, .n_expert = 1024, .k = 2, .renorm = true, .renorm_floor = (float) kRenormFloor}), "n_expert");
        dev.free(x.buf);
        dev.free(ids.buf);
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------- experts
#if BASALT_MOE_ORACLE

struct Fmt { ExpertFormat fmt; int ggml_type; const char* name; };

// how many experts a bank holds: the banks are deliberately smaller than the expert set
static constexpr size_t kExpertsPerBank = 3;

static void fill_region(std::mt19937& rng, uint8_t* p, size_t rows, size_t row_bytes, ExpertFormat fmt) {
    const size_t block = fmt == ExpertFormat::Nvfp4 ? 36 : 132;
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < row_bytes / block; ++b) {
            uint8_t* q = p + r * row_bytes + b * block;
            for (size_t i = 0; i < block; ++i) q[i] = (uint8_t) rng();
            if (fmt == ExpertFormat::Nvfp4) {   // four UE4M3 scales: exponents 1..6, now and then the special bytes (zero, NaN, NaN with the sign)
                for (int s = 0; s < 4; ++s) {
                    const uint32_t v = rng();
                    q[s] = (uint8_t) (((1 + v % 6) << 3) | ((v >> 8) % 8));
                    if ((v >> 16) % 64 == 0) q[s] = "\x00\x7f\xff"[(v >> 24) % 3];
                }
            } else {                              // four UE8M0 scales around 2^-12, now and then 0 and 255; codes: now and then zero or the NaN codes
                for (int s = 0; s < 4; ++s) {
                    const uint32_t v = rng();
                    q[s] = (uint8_t) (111 + v % 8);
                    if ((v >> 16) % 64 == 0) q[s] = (v >> 24) % 2 ? 0xFF : 0x00;
                }
                for (int i = 4; i < 132; ++i)
                    if (rng() % 32 == 0) q[i] = "\x00\x7f\xff\x80"[rng() % 4];
            }
        }
}

static std::vector<uint8_t> make_blob(const cpu::NativeFmt& f, ExpertFormat fmt, uint32_t seed) {
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(seed);
    fill_region(rng, blob.data(), (size_t) f.n_ff, f.gu_row, fmt);
    fill_region(rng, blob.data() + f.up_off, (size_t) f.n_ff, f.up_row, fmt);
    fill_region(rng, blob.data() + f.down_off, (size_t) f.n_embd, f.d_row, fmt);
    if (fmt == ExpertFormat::Nvfp4) {
        const float tail[4] = {0.05f * (1.0f + 0.1f * (seed % 5)), 0.04f, 0.1f, 0.0f};   // {gate, up, down, 0}
        std::memcpy(blob.data() + f.bytes - f.tail, tail, sizeof tail);
    }
    return blob;
}

static std::vector<float> q8_values(const uint8_t* q8, int n) {
    std::vector<float> v((size_t) n);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q8, v.data(), n);
    return v;
}

/// The CPU's own Q8_0 quantisers: the activation's and the hidden's.
using Quantiser = void (*)(const cpu::NativeFmt&, const float*, void*);

/// One row of floats quantised to Q8_0 by the CPU's own quantiser, and the values the blocks hold: what the device reads.
static void quantise_row(const cpu::NativeFmt& f, Quantiser quant, const float* src, int n, uint8_t* dst, std::vector<float>& values, size_t at) {
    quant(f, src, dst);
    const std::vector<float> v = q8_values(dst, n);
    std::copy(v.begin(), v.end(), values.begin() + at);
}

static double worst_err(const std::vector<float>& got, const std::vector<float>& ref, bool* finite) {
    double maxref = 0;
    for (float r : ref) maxref = std::max(maxref, (double) std::fabs(r));
    double worst = 0;
    *finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) *finite = false;
        worst = std::max(worst, std::fabs((double) got[i] - ref[i]) / (std::fabs((double) ref[i]) + kFp4Floor * maxref));
    }
    return worst;
}

// the output of an expert op against the reference: reported when the op failed, else its worst relative error must stay within the bound; `got` keeps the output
static void check_expert_output(Device& dev, const char* label, const char* op, const Outcome& o, const Span& out, const std::vector<float>& ref, std::vector<float>& got) {
    CHECK_MSG(o.ok, "%s: %s: %s", label, op, o.why.c_str());
    if (!o.ok) return;
    got = download_floats(dev, out);
    bool finite = true;
    const double worst = worst_err(got, ref, &finite);
    CHECK_MSG(finite && worst <= kFp4RelTol, "%s: %s worst %.3g > %.3g (finite %d)", label, op, worst, kFp4RelTol, (int) finite);
    std::printf("%s: %s worst rel %.3g (tolerance %.3g)\n", label, op, worst, kFp4RelTol);
}

/// What the blocks of one expert shape share: the format, the sizes, the blobs, the ids, the activations, the references, the spans.
struct ExpertCase {
    Device& dev;
    Fmt F;
    int n_embd = 0, n_ff = 0, n_experts = 0, rows = 0, k = 0, pairs = 0;
    float limit = 0;
    size_t n_banks = 0;
    char label[128] = {0};
    cpu::NativeFmt f;
    std::vector<std::vector<uint8_t>> blobs;   // one blob per expert
    std::vector<uint8_t> all;                  // the blobs one after another
    std::vector<int32_t> ids;                  // the expert every pair is routed to
    std::vector<std::vector<uint8_t>> act;     // the Q8_0 activation of every row
    std::vector<float> raw_x;                  // the activation as the test made it
    std::vector<float> x;                      // the values the Q8_0 activation blocks hold
    std::vector<float> ff_ref;                 // the gate/up oracle
    std::vector<std::vector<uint8_t>> hq;      // the Q8_0 hidden of every pair
    std::vector<float> h_in;                   // the values the hidden blocks hold
    std::vector<float> y_ref;                  // the down oracle
    Span sb, sx, sids, sh_in, sh, sy;         // the spans of the device
    std::vector<float> h_got, y_got;           // what the device returned
    std::vector<Span> bank_spans;              // the banks, each a span inside a buffer of its own
    std::vector<int32_t> bank_table;           // the bank and the offset of every expert
    ExpertBanks banks;                         // the banks as the banked ops take them

    ExpertCase(Device& d, const Fmt& fmt) : dev(d), F(fmt) {}
};

// the blobs of every expert, one after another
static void fill_expert_blobs(ExpertCase& c) {
    for (int e = 0; e < c.n_experts; ++e) {
        c.blobs.push_back(make_blob(c.f, c.F.fmt, 1000 + e));
        c.all.insert(c.all.end(), c.blobs.back().begin(), c.blobs.back().end());
    }
}

// the expert every pair is routed to: every expert is routed to at least once (the banked falsifiers corrupt entries that must be read)
static void fill_routed_ids(ExpertCase& c) {
    std::mt19937 rng(77);
    c.ids.resize((size_t) c.pairs);
    for (int32_t& i : c.ids) i = (int32_t) (rng() % (uint32_t) c.n_experts);
    for (int p = 0; p < c.pairs && p < c.n_experts; ++p) c.ids[(size_t) p] = p;
}

// the activations: Q8_0-rounded by the CPU's own quantiser; the device reads the values the blocks hold
static void fill_activations(ExpertCase& c) {
    c.act.assign((size_t) c.rows, std::vector<uint8_t>(std::max<size_t>(c.f.act_bytes, 64)));
    c.x.resize((size_t) c.rows * c.n_embd);
    c.raw_x = random_floats(c.x.size(), -1.5f, 1.5f, 5);
    const std::vector<float>& raw = c.raw_x;
    for (int r = 0; r < c.rows; ++r)
        quantise_row(c.f, cpu::native_quant_act, &raw[(size_t) r * c.n_embd], c.n_embd, c.act[r].data(), c.x, (size_t) r * c.n_embd);
}

// the gate/up oracle: the CPU kernel over each pair's blob and activation
static void fill_gate_up_oracle(ExpertCase& c) {
    c.ff_ref.resize((size_t) c.pairs * c.n_ff);
    for (int p = 0; p < c.pairs; ++p) {
        const void* a = c.act[p / c.k].data();
        float* out = &c.ff_ref[(size_t) p * c.n_ff];
        cpu::native_gu_rows(c.f, c.blobs[c.ids[p]].data(), &a, 1, &out, 0, c.n_ff);
    }
}

// the down oracle: its own h, rounded to Q8_0 the same way
static void fill_down_oracle(ExpertCase& c) {
    c.hq.assign((size_t) c.pairs, std::vector<uint8_t>(std::max<size_t>(c.f.h_bytes, 64)));
    c.h_in.resize((size_t) c.pairs * c.n_ff);
    c.y_ref.resize((size_t) c.pairs * c.n_embd);
    const std::vector<float> raw = random_floats(c.h_in.size(), -2.0f, 2.0f, 6);
    for (int p = 0; p < c.pairs; ++p) {
        quantise_row(c.f, cpu::native_quant_h, &raw[(size_t) p * c.n_ff], c.n_ff, c.hq[p].data(), c.h_in, (size_t) p * c.n_ff);
        const void* a = c.hq[p].data();
        float* out = &c.y_ref[(size_t) p * c.n_embd];
        cpu::native_down_rows(c.f, c.blobs[c.ids[p]].data(), &a, 1, &out, 0, c.n_embd);
    }
}

// the spans of the device: the blobs, the activation, the ids, the hidden, and the two outputs
static void upload_case_spans(ExpertCase& c) {
    c.sb = upload_bytes(c.dev, c.all);
    c.sx = upload_floats(c.dev, c.x);
    c.sids = upload_ints(c.dev, c.ids);
    c.sh_in = upload_floats(c.dev, c.h_in);
    c.sh = scratch_floats(c.dev, (size_t) c.pairs * c.n_ff);
    c.sy = scratch_floats(c.dev, (size_t) c.pairs * c.n_embd);
}

// the inputs and the CPU oracle: everything the blocks below share
static bool fill_expert_case(ExpertCase& c) {
    std::snprintf(c.label, sizeof c.label, "%s (%d, %d) experts=%d rows=%d k=%d limit=%g", c.F.name, c.n_embd, c.n_ff, c.n_experts, c.rows, c.k, c.limit);
    std::string err;
    if (!cpu::native_fmt(c.F.ggml_type, c.F.ggml_type, c.n_embd, c.n_ff, c.f, err, c.limit)) {
        std::printf("FAIL %s: native_fmt: %s\n", c.label, err.c_str());
        ++g_fail;
        return false;
    }
    c.pairs = c.rows * c.k;
    fill_expert_blobs(c);
    fill_routed_ids(c);
    fill_activations(c);
    fill_gate_up_oracle(c);
    fill_down_oracle(c);
    upload_case_spans(c);
    return true;
}

// the two ops against it: the gate/up and the down on the device, each against the CPU oracle
static void two_ops_against_the_oracle(ExpertCase& c) {
    Outcome o = c.dev.ops().moe_gate_up_fp4(c.dev, c.dev.queue(), MoeGateUpFp4Args{.fmt = c.F.fmt, .blobs = c.sb, .blob_bytes = c.f.bytes, .ids = c.sids, .x = c.sx, .h = c.sh, .pairs = c.pairs, .k = c.k, .n_embd = c.n_embd, .n_ff = c.n_ff, .swiglu_limit = c.limit});
    check_expert_output(c.dev, c.label, "gate_up", o, c.sh, c.ff_ref, c.h_got);
    o = c.dev.ops().moe_down_fp4(c.dev, c.dev.queue(), MoeDownFp4Args{.fmt = c.F.fmt, .blobs = c.sb, .blob_bytes = c.f.bytes, .ids = c.sids, .h = c.sh_in, .y = c.sy, .pairs = c.pairs, .n_embd = c.n_embd, .n_ff = c.n_ff});
    check_expert_output(c.dev, c.label, "down", o, c.sy, c.y_ref, c.y_got);
}

/// The gate/up op on the device over a given activation: what the op said, the h it wrote, and that h against the oracle.
struct GateUpRun {
    Outcome o;
    std::vector<float> got;    // the device's h
    double worst = 0;          // against the gate/up oracle
    bool finite = false;
};

/// The gate/up op on the device over a given activation, and the h it wrote against the gate/up oracle.
static GateUpRun gate_up_against_the_oracle(ExpertCase& c, const Span& x, const Span& h) {
    GateUpRun run;
    run.o = c.dev.ops().moe_gate_up_fp4(c.dev, c.dev.queue(), MoeGateUpFp4Args{.fmt = c.F.fmt, .blobs = c.sb, .blob_bytes = c.f.bytes, .ids = c.sids, .x = x, .h = h, .pairs = c.pairs, .k = c.k, .n_embd = c.n_embd, .n_ff = c.n_ff, .swiglu_limit = c.limit});
    run.got = download_floats(c.dev, h);
    run.worst = worst_err(run.got, c.ff_ref, &run.finite);
    return run;
}

// the chain on the device (T2b's quantize_q8_0 beside these ops): the raw activation rounded to Q8_0 on the device, then gate/up; the
// device's h rounded the same way, then down. The oracle is the CPU's own quantiser and kernels. Unrounded activations, fed straight in,
// are far from the oracle: the rounding is what the chain must do.
static void device_chain_rounds_like_the_oracle(ExpertCase& c) {
    if (c.h_got.empty() || c.y_got.empty() || c.dev.ops().quantize_q8_0 == nullptr) return;
    Span none = c.sh;
    none.count = 0;
    Span rx = upload_floats(c.dev, c.raw_x), qx = scratch_floats(c.dev, c.raw_x.size()), sh_c = scratch_floats(c.dev, (size_t) c.pairs * c.n_ff);
    CHECK(c.dev.ops().quantize_q8_0(c.dev, c.dev.queue(), rx, none, qx, c.rows, c.n_embd).ok);
    // the device's rounded activation is the CPU quantizer's, value for value (the oracle's `x`)
    CHECK_MSG(same_bits(download_floats(c.dev, qx).data(), c.x.data(), c.x.size()), "%s: the device's Q8_0 rounding differs from the CPU quantizer's", c.label);
    const GateUpRun gate = gate_up_against_the_oracle(c, qx, sh_c);
    CHECK(gate.o.ok);
    const std::vector<float>& h_c = gate.got;
    const double w_gate = gate.worst;
    CHECK_MSG(gate.finite && w_gate <= kFp4RelTol, "%s: chained gate_up worst %.3g > %.3g", c.label, w_gate, kFp4RelTol);
    Span sh_raw = scratch_floats(c.dev, (size_t) c.pairs * c.n_ff);
    const GateUpRun raw = gate_up_against_the_oracle(c, rx, sh_raw);
    CHECK(raw.o.ok);
    const double w_raw = raw.worst;
    CHECK_MSG(w_raw > 10 * kFp4RelTol, "%s: unrounded activations are not told apart from the Q8_0 oracle (%.3g)", c.label, w_raw);
    // down from the device's own h, rounded on the device
    bool fin = true;
    Span qh = scratch_floats(c.dev, h_c.size()), sy_c = scratch_floats(c.dev, (size_t) c.pairs * c.n_embd);
    CHECK(c.dev.ops().quantize_q8_0(c.dev, c.dev.queue(), sh_c, none, qh, c.pairs, c.n_ff).ok);
    CHECK(c.dev.ops().moe_down_fp4(c.dev, c.dev.queue(), MoeDownFp4Args{.fmt = c.F.fmt, .blobs = c.sb, .blob_bytes = c.f.bytes, .ids = c.sids, .h = qh, .y = sy_c, .pairs = c.pairs, .n_embd = c.n_embd, .n_ff = c.n_ff}).ok);
    std::vector<float> y_chain_ref((size_t) c.pairs * c.n_embd);
    std::vector<uint8_t> hqc(std::max<size_t>(c.f.h_bytes, 64));
    for (int p = 0; p < c.pairs; ++p) {
        cpu::native_quant_h(c.f, &h_c[(size_t) p * c.n_ff], hqc.data());
        const void* a = hqc.data();
        float* out = &y_chain_ref[(size_t) p * c.n_embd];
        cpu::native_down_rows(c.f, c.blobs[c.ids[p]].data(), &a, 1, &out, 0, c.n_embd);
    }
    const double w_down = worst_err(download_floats(c.dev, sy_c), y_chain_ref, &fin);
    CHECK_MSG(fin && w_down <= kFp4RelTol, "%s: chained down worst %.3g > %.3g", c.label, w_down, kFp4RelTol);
    std::printf("%s: device chain quantize -> gate_up -> quantize -> down: worst %.3g and %.3g (unrounded activations %.3g)\n", c.label, w_gate, w_down, w_raw);
    for (Span* t : {&rx, &qx, &sh_c, &sh_raw, &qh, &sy_c}) c.dev.free(t->buf);
}

// the bound bites: the oracle on a blob with one sign-flipped block of a row (the first block of gate row 0, of down row 0) is far
// outside it from the device's output on the unmutated blob
static void the_bound_bites(ExpertCase& c) {
    if (c.h_got.empty() || c.y_got.empty()) return;
    const int p = (int) (std::find(c.ids.begin(), c.ids.end(), 0) - c.ids.begin());
    if (p >= c.pairs) return;
    std::vector<uint8_t> bad = c.blobs[0];
    const size_t block = c.F.fmt == ExpertFormat::Nvfp4 ? 36 : 132;
    for (size_t i = 4; i < block; ++i) { bad[i] ^= 0xFF; bad[c.f.down_off + i] ^= 0xFF; }
    const void* a = c.act[p / c.k].data();
    float ff0 = 0, y0 = 0;
    float* po = &ff0;
    cpu::native_gu_rows(c.f, bad.data(), &a, 1, &po, 0, 1);
    std::vector<float> mutated = c.ff_ref, mutated_y = c.y_ref;
    mutated[(size_t) p * c.n_ff] = ff0;
    const void* hb = c.hq[p].data();
    po = &y0;
    cpu::native_down_rows(c.f, bad.data(), &hb, 1, &po, 0, 1);
    mutated_y[(size_t) p * c.n_embd] = y0;
    bool fin = true;
    const double wg = worst_err(c.h_got, mutated, &fin), wd = worst_err(c.y_got, mutated_y, &fin);
    CHECK_MSG(wg > 10 * kFp4RelTol && wd > 10 * kFp4RelTol, "%s: the tolerance does not bite (gate_up %.3g, down %.3g)", c.label, wg, wd);
    std::printf("%s: a sign-flipped block is %.3g (gate_up) and %.3g (down) from the device, far above the tolerance\n", c.label, wg, wd);
}

// the banks: each a buffer of its own with other bytes before and after the span, the last expert of a full bank at the bank's last valid offset
static void build_expert_banks(ExpertCase& c) {
    const size_t per_bank = kExpertsPerBank;
    c.n_banks = ((size_t) c.n_experts + per_bank - 1) / per_bank;
    constexpr uint64_t kPad = 64;   // bytes before and after a bank in its buffer: the span starts inside the buffer
    c.bank_table.assign((size_t) c.n_experts * 2, 0);
    for (size_t b = 0; b < c.n_banks; ++b) {
        std::vector<uint8_t> bytes((size_t) kPad, 0xAB);
        const size_t first = b * per_bank, count = std::min(per_bank, (size_t) c.n_experts - first);
        for (size_t i = 0; i < count; ++i) {
            bytes.insert(bytes.end(), c.blobs[first + i].begin(), c.blobs[first + i].end());
            c.bank_table[(first + i) * 2] = (int32_t) b;
            c.bank_table[(first + i) * 2 + 1] = (int32_t) (i * c.f.bytes);
        }
        const uint64_t span_bytes = count * c.f.bytes;
        bytes.resize(bytes.size() + kPad, 0xAB);
        Span sp = upload_bytes(c.dev, bytes);
        sp.offset = kPad;
        sp.count = span_bytes;
        c.bank_spans.push_back(sp);
    }
    c.banks.banks = c.bank_spans;
    c.banks.n_experts = c.n_experts;
    c.banks.blob_bytes = c.f.bytes;
    c.banks.table = upload_ints(c.dev, c.bank_table);
}

// the gate/up and the down of the banked ops over `banks`, into the buffers bh and by
static std::pair<Outcome, Outcome> run_banked(ExpertCase& c, const ExpertBanks& banks, const Span& bh, const Span& by) {
    const Outcome a = c.dev.ops().moe_gate_up_banked(c.dev, c.dev.queue(), MoeGateUpBankedArgs{.fmt = c.F.fmt, .banks = banks, .ids = c.sids, .x = c.sx, .h = bh, .pairs = c.pairs, .k = c.k, .n_embd = c.n_embd, .n_ff = c.n_ff, .swiglu_limit = c.limit});
    return std::make_pair(a, c.dev.ops().moe_down_banked(c.dev, c.dev.queue(), MoeDownBankedArgs{.fmt = c.F.fmt, .banks = banks, .ids = c.sids, .h = c.sh_in, .y = by, .pairs = c.pairs, .n_embd = c.n_embd, .n_ff = c.n_ff}));
}

// the banked ops over `banks`: the parity with the oracle, or that the corrupted table is noticed
static void run_banked_pair(ExpertCase& c, const ExpertBanks& banks, const char* what, bool expect_good) {
    Span bh = scratch_floats(c.dev, (size_t) c.pairs * c.n_ff), by = scratch_floats(c.dev, (size_t) c.pairs * c.n_embd);
    const auto [a, b] = run_banked(c, banks, bh, by);
    CHECK_MSG(a.ok && b.ok, "%s: %s: %s %s", c.label, what, a.why.c_str(), b.why.c_str());
    if (a.ok && b.ok) {
        bool fin1 = true, fin2 = true;
        const double wg = worst_err(download_floats(c.dev, bh), c.ff_ref, &fin1), wd = worst_err(download_floats(c.dev, by), c.y_ref, &fin2);
        const bool good = fin1 && fin2 && wg <= kFp4RelTol && wd <= kFp4RelTol;
        if (expect_good) {
            CHECK_MSG(good, "%s: %s: gate_up worst %.3g, down worst %.3g (finite %d %d)", c.label, what, wg, wd, (int) fin1, (int) fin2);
            std::printf("%s: %s: gate_up worst rel %.3g, down worst rel %.3g over %zu banks of up to %zu experts\n", c.label, what, wg, wd, c.n_banks, kExpertsPerBank);
        } else {
            CHECK_MSG(!good, "%s: %s: the parity check did not notice the corrupted table (gate_up %.3g, down %.3g)", c.label, what, wg, wd);
            std::printf("%s: %s: caught (gate_up %.3g%s, down %.3g%s)\n", c.label, what, wg, fin1 ? "" : " with NaN", wd, fin2 ? "" : " with NaN");
        }
    }
    c.dev.free(bh.buf);
    c.dev.free(by.buf);
}

// the falsifiers of the table: an off-by-one at a bank boundary, an expert named in the next bank, one that starts one blob early
static void banked_falsifiers(ExpertCase& c) {
    const size_t per_bank = kExpertsPerBank;
    std::vector<int32_t> bad = c.bank_table;
    bad[(per_bank - 1) * 2 + 1] += 4;
    ExpertBanks e2 = c.banks;
    e2.table = upload_ints(c.dev, bad);
    run_banked_pair(c, e2, "falsifier: the last expert of bank 0 four bytes past its last valid offset", false);
    c.dev.free(e2.table.buf);
    e2 = c.banks;
    e2.banks[0].count -= 4;   // the bank's end one word early: its last blob no longer lies wholly inside it
    run_banked_pair(c, e2, "falsifier: bank 0 one word short of its last blob", false);
    e2 = c.banks;
    bad = c.bank_table;
    bad[(per_bank - 1) * 2] += 1;
    bad[(per_bank - 1) * 2 + 1] = 0;
    e2.table = upload_ints(c.dev, bad);
    run_banked_pair(c, e2, "falsifier: the last expert of bank 0 named in bank 1", false);
    c.dev.free(e2.table.buf);
    bad = c.bank_table;
    const size_t early = std::min<size_t>(per_bank + 1, (size_t) c.n_experts - 1);
    bad[early * 2 + 1] -= (int32_t) c.f.bytes;   // one blob early: it reads the expert before it, or before the bank
    e2.table = upload_ints(c.dev, bad);
    run_banked_pair(c, e2, "falsifier: an expert one blob early in its bank", false);
    c.dev.free(e2.table.buf);
}

// a bank number past the banks writes NaN for the pair like every other bad table entry (the outputs hold a sentinel first)
static void bank_number_past_the_banks(ExpertCase& c) {
    std::vector<int32_t> bad = c.bank_table;
    const size_t victim = (size_t) c.n_experts - 1;
    bad[victim * 2] = (int32_t) c.n_banks;   // one past the last bank
    ExpertBanks e2 = c.banks;
    e2.table = upload_ints(c.dev, bad);
    Span bh = scratch_floats(c.dev, (size_t) c.pairs * c.n_ff), by = scratch_floats(c.dev, (size_t) c.pairs * c.n_embd);   // -7 everywhere
    const auto [a, b] = run_banked(c, e2, bh, by);
    CHECK(a.ok && b.ok);
    if (a.ok && b.ok) {
        const std::vector<float> hh = download_floats(c.dev, bh), yy = download_floats(c.dev, by);
        size_t nan_pairs = 0, sentinel = 0, other_bad = 0;
        for (int p = 0; p < c.pairs; ++p) {
            const bool victim_pair = (size_t) c.ids[p] == victim;
            const float* hrow = &hh[(size_t) p * c.n_ff];
            const float* yrow = &yy[(size_t) p * c.n_embd];
            size_t nans = 0;
            for (int i = 0; i < c.n_ff; ++i) { nans += std::isnan(hrow[i]); sentinel += hrow[i] == -7.0f; }
            for (int i = 0; i < c.n_embd; ++i) { nans += std::isnan(yrow[i]); sentinel += yrow[i] == -7.0f; }
            if (victim_pair) nan_pairs += nans == (size_t) (c.n_ff + c.n_embd);
            else other_bad += nans != 0;
        }
        size_t victims = 0;
        for (int p = 0; p < c.pairs; ++p) victims += (size_t) c.ids[p] == victim;
        CHECK_MSG(victims > 0 && nan_pairs == victims && sentinel == 0 && other_bad == 0,
                  "%s: a bank number past the banks: %zu of %zu pairs NaN, %zu sentinel values left, %zu other pairs hit", c.label, nan_pairs, victims, sentinel, other_bad);
        if (nan_pairs == victims && sentinel == 0) std::printf("%s: a bank number past the banks writes NaN for all %zu pairs of that expert, no sentinel left\n", c.label, victims);
    }
    for (Span* t : {&bh, &by}) c.dev.free(t->buf);
    c.dev.free(e2.table.buf);
}

// the one-dispatch form, by device address, where the device gives addresses
static void banked_by_device_address(ExpertCase& c) {
    if (!c.dev.can_address_buffers()) {
        std::printf("%s: SKIP (by device address): this device gives no buffer device address\n", c.label);
        return;
    }
    std::vector<int32_t> addr_table((size_t) c.n_experts * 2);
    bool ok_addr = true;
    for (int e = 0; e < c.n_experts; ++e) {
        uint64_t base = 0;
        const size_t b = (size_t) e / kExpertsPerBank, i = (size_t) e % kExpertsPerBank;
        const Outcome ao = c.dev.buffer_address(c.bank_spans[b].buf, base);
        ok_addr = ok_addr && ao.ok;
        const uint64_t a = base + c.bank_spans[b].offset + i * c.f.bytes;
        addr_table[(size_t) e * 2] = (int32_t) (uint32_t) (a & 0xFFFFFFFFu);
        addr_table[(size_t) e * 2 + 1] = (int32_t) (uint32_t) (a >> 32);
    }
    CHECK_MSG(ok_addr, "%s: buffer_address failed", c.label);
    ExpertBanks ea = c.banks;
    ea.addresses = true;
    ea.table = upload_ints(c.dev, addr_table);
    if (ok_addr) {
        run_banked_pair(c, ea, "by device address, one dispatch", true);
        // an address one word off in the last expert of bank 0 is caught as well
        std::vector<int32_t> bad = addr_table;
        bad[(kExpertsPerBank - 1) * 2] += 4;
        ExpertBanks e3 = ea;
        e3.table = upload_ints(c.dev, bad);
        run_banked_pair(c, e3, "falsifier (address): the last expert of bank 0 four bytes off", false);
        c.dev.free(e3.table.buf);
    }
    c.dev.free(ea.table.buf);
}

// the experts in several banks (T2c): banks deliberately smaller than the expert set, so the routed set spans several of them, each in a buffer of
// its own with other bytes before and after it, the last expert of a full bank at the bank's last valid offset
static void experts_in_several_banks(ExpertCase& c) {
    build_expert_banks(c);
    if (op_present(c.dev, c.dev.ops().moe_gate_up_banked != nullptr, "moe_gate_up_banked") &&
        op_present(c.dev, c.dev.ops().moe_down_banked != nullptr, "moe_down_banked")) {
        run_banked_pair(c, c.banks, "banked, one dispatch per bank", true);
        banked_falsifiers(c);
        bank_number_past_the_banks(c);
        banked_by_device_address(c);
    }
    for (Span& sp : c.bank_spans) c.dev.free(sp.buf);
    c.dev.free(c.banks.table.buf);
}

// pair independence, bit for bit: the same pair at another pair count, and in another place of another order
static void pair_independence_bit_for_bit(ExpertCase& c) {
    if (c.h_got.empty() || c.y_got.empty() || c.pairs < 8) return;
    for (int count : {1, 8, c.pairs}) {
        if (count > c.pairs) continue;
        Span sh2 = scratch_floats(c.dev, (size_t) count * c.n_ff), sy2 = scratch_floats(c.dev, (size_t) count * c.n_embd);
        const Outcome a = c.dev.ops().moe_gate_up_fp4(c.dev, c.dev.queue(), MoeGateUpFp4Args{.fmt = c.F.fmt, .blobs = c.sb, .blob_bytes = c.f.bytes, .ids = c.sids, .x = c.sx, .h = sh2, .pairs = count, .k = c.k, .n_embd = c.n_embd, .n_ff = c.n_ff, .swiglu_limit = c.limit});
        const Outcome b = c.dev.ops().moe_down_fp4(c.dev, c.dev.queue(), MoeDownFp4Args{.fmt = c.F.fmt, .blobs = c.sb, .blob_bytes = c.f.bytes, .ids = c.sids, .h = c.sh_in, .y = sy2, .pairs = count, .n_embd = c.n_embd, .n_ff = c.n_ff});
        CHECK(a.ok && b.ok);
        if (a.ok && b.ok) {
            CHECK_MSG(same_bits(download_floats(c.dev, sh2).data(), c.h_got.data(), (size_t) count * c.n_ff), "%s: gate_up at %d pairs differs from %d pairs", c.label, count, c.pairs);
            CHECK_MSG(same_bits(download_floats(c.dev, sy2).data(), c.y_got.data(), (size_t) count * c.n_embd), "%s: down at %d pairs differs from %d pairs", c.label, count, c.pairs);
        }
        c.dev.free(sh2.buf);
        c.dev.free(sy2.buf);
    }
    // the first 8 pairs of row 0 in reverse order (k = 1: pair i reads activation row i, here eight copies of row 0)
    std::vector<int32_t> rids(8);
    std::vector<float> xr, hr;
    for (int i = 0; i < 8; ++i) {
        rids[i] = c.ids[7 - i];
        xr.insert(xr.end(), c.x.begin(), c.x.begin() + c.n_embd);
        hr.insert(hr.end(), c.h_in.begin() + (size_t) (7 - i) * c.n_ff, c.h_in.begin() + (size_t) (8 - i) * c.n_ff);
    }
    Span rid = upload_ints(c.dev, rids), rx = upload_floats(c.dev, xr), rh = upload_floats(c.dev, hr);
    Span sh2 = scratch_floats(c.dev, 8 * (size_t) c.n_ff), sy2 = scratch_floats(c.dev, 8 * (size_t) c.n_embd);
    const Outcome a = c.dev.ops().moe_gate_up_fp4(c.dev, c.dev.queue(), MoeGateUpFp4Args{.fmt = c.F.fmt, .blobs = c.sb, .blob_bytes = c.f.bytes, .ids = rid, .x = rx, .h = sh2, .pairs = 8, .k = 1, .n_embd = c.n_embd, .n_ff = c.n_ff, .swiglu_limit = c.limit});
    const Outcome b = c.dev.ops().moe_down_fp4(c.dev, c.dev.queue(), MoeDownFp4Args{.fmt = c.F.fmt, .blobs = c.sb, .blob_bytes = c.f.bytes, .ids = rid, .h = rh, .y = sy2, .pairs = 8, .n_embd = c.n_embd, .n_ff = c.n_ff});
    CHECK(a.ok && b.ok);
    if (a.ok && b.ok && c.k >= 8) {   // pairs 0..7 read activation row 0 when k >= 8
        const std::vector<float> h2 = download_floats(c.dev, sh2), y2 = download_floats(c.dev, sy2);
        for (int i = 0; i < 8; ++i) {
            CHECK_MSG(same_bits(&h2[(size_t) i * c.n_ff], &c.h_got[(size_t) (7 - i) * c.n_ff], (size_t) c.n_ff), "%s: gate_up of a reordered pair %d differs", c.label, i);
            CHECK_MSG(same_bits(&y2[(size_t) i * c.n_embd], &c.y_got[(size_t) (7 - i) * c.n_embd], (size_t) c.n_embd), "%s: down of a reordered pair %d differs", c.label, i);
        }
    }
    for (Span* s : {&rid, &rx, &rh, &sh2, &sy2}) c.dev.free(s->buf);
    std::printf("%s: pair independence checked at 1, 8 and %d pairs and in reverse order\n", c.label, c.pairs);
}

static void experts_shape(Device& dev, const Fmt& F, int n_embd, int n_ff, int n_experts, int rows, int k, float limit) {
    ExpertCase c(dev, F);
    c.n_embd = n_embd;
    c.n_ff = n_ff;
    c.n_experts = n_experts;
    c.rows = rows;
    c.k = k;
    c.limit = limit;
    if (!fill_expert_case(c)) return;
    two_ops_against_the_oracle(c);
    device_chain_rounds_like_the_oracle(c);
    the_bound_bites(c);
    experts_in_several_banks(c);
    pair_independence_bit_for_bit(c);
    for (Span* s : {&c.sb, &c.sx, &c.sids, &c.sh_in, &c.sh, &c.sy}) dev.free(s->buf);
}


static int mode_experts(Device& dev, const Fmt& F) {
    if (!op_present(dev, dev.ops().moe_gate_up_fp4 != nullptr, "moe_gate_up_fp4")) return 1;
    if (!op_present(dev, dev.ops().moe_down_fp4 != nullptr, "moe_down_fp4")) return 1;
    experts_shape(dev, F, 2048, 512, 8, 16, 8, 0.0f);       // Qwen4's shape: 128 pairs
    experts_shape(dev, F, 256, 128, 4, 2, 8, 0.0f);          // a tiny one
    experts_shape(dev, F, 256, 128, 4, 2, 8, 0.7f);          // the limited SwiGLU
    // refusals
    {
        Span x = scratch_floats(dev, 4096);
        Span ids = upload_ints(dev, std::vector<int32_t>(4, 0));
        Span blob = x;
        blob.dtype = Dtype::U8;
        blob.count = 16;
        expect_refusal(dev.ops().moe_gate_up_fp4(dev, dev.queue(), MoeGateUpFp4Args{.fmt = F.fmt, .blobs = blob, .blob_bytes = 1000, .ids = ids, .x = x, .h = x, .pairs = 1, .k = 1, .n_embd = 256, .n_ff = 128, .swiglu_limit = 0.0f}), "blob_bytes");
        blob.count = 4096 * 4;
        expect_refusal(dev.ops().moe_gate_up_fp4(dev, dev.queue(), MoeGateUpFp4Args{.fmt = F.fmt, .blobs = blob, .blob_bytes = 1000, .ids = ids, .x = x, .h = x, .pairs = 1, .k = 1, .n_embd = 100, .n_ff = 128, .swiglu_limit = 0.0f}), "n_embd");
        dev.free(x.buf);
        dev.free(ids.buf);
    }
    return 0;
}

#endif   // BASALT_MOE_ORACLE

// ---------------------------------------------------------------------------------------------------------- combine

// the contract of native_moe_combine, and three orders a combine could take instead
static float comb_ref(const float* parts, const float* w, const float* shared, int k, int n, int col, int variant) {
    auto P = [&](int j) { return parts[(size_t) j * n + col]; };
    float sum;
    switch (variant) {
        case 0:   // the contract: the first product rounds, the rest fused in expert order, the shared row added once
        sum = P(0) * w[0];
        for (int j = 1; j < k; ++j) sum = std::fma(P(j), w[j], sum);
        return shared ? sum + shared[col] : sum;
        case 1:   // reversed expert order
        sum = P(k - 1) * w[k - 1];
        for (int j = k - 2; j >= 0; --j) sum = std::fma(P(j), w[j], sum);
        return shared ? sum + shared[col] : sum;
        case 2: { // unfused: every product rounds, then the add
            sum = P(0) * w[0];
            for (int j = 1; j < k; ++j) { volatile float t = P(j) * w[j]; sum = sum + t; }
            return shared ? sum + shared[col] : sum;
        }
        default:  // the shared row first
        sum = shared ? shared[col] : 0.0f;
        for (int j = 0; j < k; ++j) sum = std::fma(P(j), w[j], sum);
        return sum;
    }
}

/// One shape of the combine: the contract's bits and the other orders' bits.
static void combine_shape(Device& dev, int rows, int k, int n, bool shared) {
    // constructed input: magnitudes spread over many binades with signs, so the order of the additions and the fusion matter
    std::mt19937 rng(900 + k + n);
    std::uniform_real_distribution<float> expo(-12.0f, 12.0f), sgn(0.0f, 1.0f);
    auto wide = [&]() { return (sgn(rng) < 0.5f ? -1.0f : 1.0f) * std::exp2(expo(rng)) * (1.0f + sgn(rng)); };
    std::vector<float> parts((size_t) rows * k * n), w((size_t) rows * k), sh((size_t) rows * n);
    for (float& v : parts) v = wide();
    for (float& v : w) v = wide();
    for (float& v : sh) v = wide();
    bool ok = true;
    Span sp = upload_floats(dev, parts, &ok), sw = upload_floats(dev, w), ss = upload_floats(dev, sh), so = scratch_floats(dev, (size_t) rows * n);
    Span none = ss;
    none.count = 0;
    const Outcome o = dev.ops().moe_combine(dev, dev.queue(), MoeCombineArgs{.parts = sp, .weights = sw, .shared = shared ? ss : none, .out = so, .rows = rows, .k = k, .n_embd = n});
    char label[96];
    std::snprintf(label, sizeof label, "moe_combine rows=%d k=%d n=%d shared=%d", rows, k, n, (int) shared);
    CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
    if (o.ok) {
        const std::vector<float> got = download_floats(dev, so);
        size_t bad = 0, differ[4] = {0, 0, 0, 0};
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < n; ++c) {
                float v[4];
                for (int var = 0; var < 4; ++var)
                    v[var] = comb_ref(&parts[(size_t) r * k * n], &w[(size_t) r * k], shared ? &sh[(size_t) r * n] : nullptr, k, n, c, var);
                if (!same_bits(&got[(size_t) r * n + c], &v[0], 1)) ++bad;
                for (int var = 1; var < 4; ++var)
                    if (!same_bits(&v[var], &v[0], 1)) ++differ[var];
            }
        CHECK_MSG(bad == 0, "%s: %zu of %zu elements differ from the contract's bits", label, bad, (size_t) rows * n);
        // the falsifier: each other order gives other bits on this input (so a shader summing that way fails the comparison above)
        const size_t total = (size_t) rows * n;
        if (k >= 2 && total >= 500) {   // a handful of columns may by chance agree; the real shapes have thousands
            CHECK_MSG(differ[1] > total / 20, "%s: reversed order does not differ on the constructed input (%zu)", label, differ[1]);
            CHECK_MSG(differ[2] > total / 20, "%s: unfused sum does not differ on the constructed input (%zu)", label, differ[2]);
        }
        if (shared && total >= 500) CHECK_MSG(differ[3] > total / 20, "%s: shared-first does not differ on the constructed input (%zu)", label, differ[3]);
        std::printf("%s: bit-exact; other orders differ in reversed %zu, unfused %zu, shared-first %zu of %zu\n", label, differ[1], differ[2], differ[3], total);
    }
    for (Span* t : {&sp, &sw, &ss, &so}) dev.free(t->buf);
}

/// The refusals of the combine.
static void combine_refusals(Device& dev) {
    Span x = scratch_floats(dev, 64);
    expect_refusal(dev.ops().moe_combine(dev, dev.queue(), MoeCombineArgs{.parts = x, .weights = x, .shared = x, .out = x, .rows = 1, .k = 16, .n_embd = 2}), "k");
    dev.free(x.buf);
}

static int mode_combine(Device& dev) {
    if (!op_present(dev, dev.ops().moe_combine != nullptr, "moe_combine")) return 1;
    struct Shape { int rows, k, n; bool shared; };
    for (const Shape s : {Shape{4, 8, 2048, true}, Shape{3, 8, 2048, false}, Shape{2, 15, 300, true}, Shape{3, 1, 64, true}, Shape{1, 2, 7, true}})
        combine_shape(dev, s.rows, s.k, s.n, s.shared);
    combine_refusals(dev);
    return 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const std::string arg = argc > 2 ? argv[2] : "";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s, subgroup size %u (a CI stand-in when it is lavapipe: these are correctness runs, not performance)\n", dev.desc().name.c_str(),
                dev.desc().caps.subgroup_size);
    if (mode == "route") mode_route(dev);
#if BASALT_MOE_ORACLE
    else if (mode == "experts" && arg == "nvfp4") mode_experts(dev, {ExpertFormat::Nvfp4, GGML_TYPE_NVFP4, "nvfp4"});
    else if (mode == "experts" && arg == "mxfp8") mode_experts(dev, {ExpertFormat::Mxfp8, GGML_TYPE_MXFP8, "mxfp8"});
#endif
    else if (mode == "combine") { skip_without_fused_fma(dev); mode_combine(dev); }
    else { std::printf("usage: vulkan_moe_parity route | experts nvfp4|mxfp8 | combine\n"); return 2; }
    return finish("vulkan_moe_parity");
}

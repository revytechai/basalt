// tests/offload/moe_handoff_vulkan_test.cpp - MoeHandoff on a real Vulkan device (lavapipe in the host build) with the real expert ops:
// a two-layer synthetic mixture-of-experts forward (random MXFP8 blobs, 16 experts, top 2, 4 rows; a router matmul, the hand-off, the
// residual add) run three ways, every expert on the card, half of them, and none (the CPU's own expert kernels compute those), and the
// final rows of the three agree. The CPU and the shader differ in summation order, and the host rounds the hidden rows to Q8_0 before
// the down rows where the shader reads them as f32 (the device has no Q8_0 quantiser in this tree), so they agree within a named
// bound, not bit for bit. Falsifiers, each shown red: the host never fires (the forward ends with the named timeout, not a hang); the
// host rows zeroed after the pool wrote them (the rows differ by far more than the bound, so the device does read H_out).
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/offload/host_experts.hpp"
#include "basalt/offload/moe_handoff.hpp"
#include "basalt/platform/clock.hpp"
#include "mxfp8_blobs.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace off = basalt::offload;

namespace {

constexpr int kLayers = 2, kExperts = 16, kRows = 4, kTop = 2, kEmbd = 128, kFf = 128;
// |got - ref| / (|ref| + kFloor * max|ref|), the bound of the expert ops' own parity test (vulkan_moe_parity): the f32 summation order of the
// shader against ggml's. The hidden rows are rounded to Q8_0 on the device by quantize_q8_0, bit for bit the CPU engine's rounding, so no
// rounding step differs between the card and the host.
constexpr double kHandoffRelTol = 3e-5;
constexpr double kFloor = 1e-2;

struct Forward {
    std::vector<float> x;
    bool ok = true;
    std::string why;
    off::HandoffReport report;
};

// what a forward reads: the blob format, the blobs, the routers and the rows in
struct Inputs {
    cpu::NativeFmt f;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<std::vector<float>> wr;
    std::vector<float> x0;
};

Forward run(int card_slots, bool never_fire, bool zero_rows, const Inputs& in, bool one_layer, uint64_t pad = 0) {
    Forward out;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    static const bool said = (std::printf("a wait for this device gives up after %.0f s (the tests' bound; in the program %.0f s)\n", (double) dev.host_wait_bound_ns() / 1e9,
                                          (double) std::max(default_sync_timeout_ns(dev.desc().kind), basalt::backend::kHostWaitLeastNs) / 1e9), true);
    (void) said;
    dev.set_lifetime_check(true);
    off::Spec spec;
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.card_slots = card_slots;
    spec.homes = off::ExpertHomes::plan(off::Budgets::all_in_ram(kExperts, card_slots));
    spec.expert_bytes.assign((size_t) kLayers * kExperts, in.f.bytes + pad);   // pad: slots larger than the blobs, read through the table
    off::ExpertHomes homes(spec);
    {
        off::ExpertStream stream(dev, homes);
        Outcome o = stream.open();
        if (!o.ok) { out.ok = false; out.why = o.why; return out; }
        for (int l = 0; l < kLayers; ++l)
            for (int x = 0; x < kExperts; ++x) std::memcpy(stream.ram_ptr(l, x), in.blobs[(size_t) (l * kExperts + x)].data(), in.f.bytes);
        if (!(o = stream.seed()).ok) { out.ok = false; out.why = o.why; return out; }
        off::HandoffConfig cfg;
        cfg.rows_max = kRows;
        cfg.k = kTop;
        cfg.n_embd = kEmbd;
        cfg.n_ff = kFf;
        cfg.n_expert = kExperts;
        cfg.fmt = ExpertFormat::Mxfp8;
        cfg.blob_bytes = in.f.bytes;
        cfg.stall_ns = never_fire ? 300'000'000 : 20'000'000'000ull;
        cfg.never_fire_for_test = never_fire;
        cfg.zero_rows_for_test = zero_rows;
        off::MoeHandoff handoff(dev, homes, stream, cfg);
        if (!(o = handoff.open()).ok) { out.ok = false; out.why = o.why; return out; }
        Span xs = upload_floats(dev, in.x0);
        std::vector<Span> wrs, logits;
        for (int l = 0; l < kLayers; ++l) {
            wrs.push_back(upload_floats(dev, in.wr[(size_t) l]));
            logits.push_back(upload_floats(dev, std::vector<float>((size_t) kRows * kExperts, 0.0f)));
        }
        // the host's experts are the engine's CPU expert pool
        off::HostExpertsSpec hs;
        hs.fmt = ExpertFormat::Mxfp8;
        hs.n_embd = kEmbd;
        hs.n_ff = kFf;
        hs.rows_max = kRows;
        hs.workers = 2;
        off::HostExperts host(stream, hs);
        if (!(o = host.open()).ok) { out.ok = false; out.why = o.why; return out; }
        off::HostHooks hooks = host.hooks();
        for (int l = 0; l < (one_layer ? 1 : kLayers) && out.ok; ++l) {
            o = dev.ops().matmul(dev, dev.queue(), MatmulArgs{.a = xs, .b = wrs[(size_t) l], .c = logits[(size_t) l], .M = kRows, .N = kExperts, .K = kEmbd, .acc = Dtype::F32});
            if (o.ok) o = handoff.begin(l, logits[(size_t) l], xs, kRows);
            if (o.ok) o = handoff.serve(l, hooks);
            if (o.ok) o = handoff.finish();
            if (o.ok) o = dev.ops().add(dev, dev.queue(), xs, handoff.output());
            if (!o.ok) { out.ok = false; out.why = o.why; }
        }
        out.report = handoff.report();
        if (out.ok) out.x = download_floats(dev, xs);
        (void) dev.sync();
        for (Span& s : wrs) dev.free(s.buf);
        for (Span& s : logits) dev.free(s.buf);
        dev.free(xs.buf);
    }   // the handoff, then the stream, go before the device
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return out;
}

double rms_rel(const std::vector<float>& got, const std::vector<float>& ref) {
    double maxref = 0;
    for (float r : ref) maxref = std::max(maxref, (double) std::fabs(r));
    double worst = 0;
    for (size_t i = 0; i < ref.size() && i < got.size(); ++i) worst = std::max(worst, std::fabs((double) got[i] - ref[i]) / (std::fabs((double) ref[i]) + kFloor * maxref));
    return worst;
}

// A layer whose slots span more than one binding (lavapipe's range is 128 MiB; 48 slots of a (2048, 512) MXFP8 blob are 155 MB): the banks
// are cut by the stream, the table carries each blob's bank and offset, and the banked ops read them. Two rows route to experts in the first
// bank (3, 20) and in the second (45, 47); the rows must equal what the host's pool gives with no expert on the card. `one_bank` makes the
// stream put the whole layer in one buffer, which the ops must refuse: the falsifier.
constexpr int kBigExperts = 64, kBigEmbd = 2048, kBigFf = 512, kBigSlots = 48, kBigRows = 2;
// The bound the banks are cut by in this test. It is the test's own, not the device's: a layer of kBigSlots slots is 156 MB, which lavapipe's 128 MiB binding range cuts into two banks,
// but a device whose range is 4 GiB (the GB10) takes it whole and the test would exercise nothing ("banks: 1"). 48 MiB makes four banks on every device; `banks BYTES` runs it with
// another bound (4294967295 is the GB10's: the red run of this fix).
constexpr uint64_t kForcedBankBytes = 48ull << 20;
uint64_t g_bank_bound = kForcedBankBytes;
// The one-bank falsifier's own binding range: below the layer's 156 MB on every device (lavapipe's 128 MiB, the GB10's 4 GiB), so the refusal it looks for is the ops' and
// not the device's luck. `onebank BYTES` runs it with another range (4294967295 is the GB10's: the red run of this fix, where the layer is accepted).
constexpr uint64_t kOneBankRangeBytes = 64ull << 20;
uint64_t g_one_bank_range = kOneBankRangeBytes;

Forward big_layer(bool on_card, bool one_bank, const cpu::NativeFmt& f, const std::vector<std::vector<uint8_t>>& blobs, const std::vector<float>& x0,
                  const std::vector<float>& logits, uint64_t* bank_range) {
    Forward out;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    if (one_bank) dev.limit_storage_range(g_one_bank_range);
    off::Spec spec;
    spec.n_layers = 1;
    spec.n_expert = kBigExperts;
    spec.card_slots = on_card ? kBigSlots : 0;
    spec.homes = off::ExpertHomes::plan(off::Budgets::all_in_ram(kBigExperts, spec.card_slots));
    spec.expert_bytes.assign((size_t) kBigExperts, f.bytes);
    off::ExpertHomes homes(spec);
    {
        off::ExpertStream stream(dev, homes, one_bank ? UINT64_MAX : g_bank_bound);
        Outcome o = stream.open();
        if (!o.ok) { out.ok = false; out.why = o.why; return out; }
        if (bank_range != nullptr) *bank_range = one_bank ? dev.desc().caps.max_storage_range_bytes : std::min<uint64_t>(g_bank_bound, dev.desc().caps.max_storage_range_bytes);
        for (int x = 0; x < kBigExperts; ++x) std::memcpy(stream.ram_ptr(0, x), blobs[(size_t) x].data(), f.bytes);
        if (!(o = stream.seed()).ok) { out.ok = false; out.why = o.why; return out; }
        if (on_card && !one_bank) {
            CHECK_MSG(stream.bank_count(0) >= 2, "banks: %d", stream.bank_count(0));
            for (int b = 0; b < stream.bank_count(0); ++b) CHECK(stream.bank(0, b).bytes <= dev.desc().caps.max_storage_range_bytes);
        }
        off::HandoffConfig cfg;
        cfg.rows_max = kBigRows;
        cfg.k = kTop;
        cfg.n_embd = kBigEmbd;
        cfg.n_ff = kBigFf;
        cfg.n_expert = kBigExperts;
        cfg.fmt = ExpertFormat::Mxfp8;
        cfg.blob_bytes = f.bytes;
        cfg.stall_ns = 30'000'000'000ull;
        off::MoeHandoff handoff(dev, homes, stream, cfg);
        if (!(o = handoff.open()).ok) { out.ok = false; out.why = o.why; return out; }
        off::HostExpertsSpec hs;
        hs.fmt = ExpertFormat::Mxfp8;
        hs.n_embd = kBigEmbd;
        hs.n_ff = kBigFf;
        hs.rows_max = kBigRows;
        hs.workers = 2;
        off::HostExperts host(stream, hs);
        if (!(o = host.open()).ok) { out.ok = false; out.why = o.why; return out; }
        off::HostHooks hooks = host.hooks();
        Span xs = upload_floats(dev, x0), ls = upload_floats(dev, logits);
        o = handoff.begin(0, ls, xs, kBigRows);
        if (o.ok) o = handoff.serve(0, hooks);
        if (o.ok) o = handoff.finish();
        if (!o.ok) { out.ok = false; out.why = o.why; }
        else out.x = download_floats(dev, handoff.output());
        out.report = handoff.report();
        (void) dev.sync();
        dev.free(xs.buf);
        dev.free(ls.buf);
    }
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return out;
}

int big_banks(bool one_bank) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, kBigEmbd, kBigFf, f, err, 0.0f)) {
        std::printf("FAIL native_fmt: %s\n", err.c_str());
        return 1;
    }
    std::vector<std::vector<uint8_t>> blobs;
    for (int i = 0; i < kBigExperts; ++i) blobs.push_back(mxfp8::make_blob(f, 7000 + (uint32_t) i));
    const std::vector<float> x0 = random_floats((size_t) kBigRows * kBigEmbd, -1.0f, 1.0f, 8);
    std::vector<float> logits((size_t) kBigRows * kBigExperts, -5.0f);
    logits[3] = 2.0f; logits[45] = 1.0f;                               // row 0: experts 3 (first bank), 45 (second)
    logits[(size_t) kBigExperts + 47] = 2.0f; logits[(size_t) kBigExperts + 20] = 1.0f;   // row 1: 47 (second), 20 (first)
    uint64_t range = 0;
    Forward card = big_layer(true, one_bank, f, blobs, x0, logits, &range);
    if (one_bank) {
        const bool refused = !card.ok && (has(card.why, "binding") || has(card.why, "range") || has(card.why, "bank"));
        std::printf("one bank for the whole layer: %s\n", card.ok ? "accepted (the falsifier is red)" : card.why.c_str());
        return refused ? 1 : 0;   // the ctest entry expects the failure: a refusal here is the falsifier doing its job
    }
    Forward host = big_layer(false, false, f, blobs, x0, logits, nullptr);
    CHECK_MSG(card.ok && host.ok, "big layer: %s %s", card.why.c_str(), host.why.c_str());
    if (!(card.ok && host.ok)) return finish("moe_handoff_vulkan_test big banks");
    const uint64_t layer_bytes = (uint64_t) kBigSlots * ((f.bytes + 255) / 256 * 256);
    std::printf("big layer: %llu slot bytes against a binding range of %llu\n", (unsigned long long) layer_bytes, (unsigned long long) range);
    CHECK(layer_bytes > range);
    CHECK(card.report.card_pairs == kBigRows * kTop && card.report.host_pairs == 0);
    const double d = rms_rel(card.x, host.x);
    std::printf("big layer: the rows from the card's banks against the host's: %.3g (bound %.3g)\n", d, kHandoffRelTol);
    CHECK(d <= kHandoffRelTol);
    double nonzero = 0;
    for (float v : card.x) nonzero = std::max(nonzero, (double) std::fabs(v));
    CHECK(nonzero > 0.1);
    return finish("moe_handoff_vulkan_test big banks");
}

}  // namespace

// every expert on the card, half of them, none: the final rows agree within the bound
static bool test_placements(const Inputs& in, Forward& all) {
    all = run(kExperts, false, false, in, false);
    Forward half = run(kExperts / 2, false, false, in, false);
    Forward none = run(0, false, false, in, false);
    CHECK_MSG(all.ok && half.ok && none.ok, "forward: %s %s %s", all.why.c_str(), half.why.c_str(), none.why.c_str());
    if (!(all.ok && half.ok && none.ok)) return false;
    CHECK(all.report.host_pairs == 0 && none.report.card_pairs == 0 && half.report.card_pairs > 0 && half.report.host_pairs > 0);
    const double d_half = rms_rel(half.x, all.x), d_none = rms_rel(none.x, all.x);
    std::printf("final rows against every expert on the card: half off %.3g, none on %.3g (bound %.3g); host wait for the router per layer: mean %.0f us, max %.0f us\n",
                d_half, d_none, kHandoffRelTol, half.report.wait_us_mean(), half.report.wait_us_max);
    CHECK(d_half <= kHandoffRelTol && d_none <= kHandoffRelTol);
    double moved = 0;   // the forward did something: the residual changed by far more than the bound
    for (size_t i = 0; i < in.x0.size(); ++i) moved = std::max(moved, (double) std::fabs(all.x[i] - in.x0[i]));
    CHECK(moved > 0.5);
    return true;
}

// padded slots: each slot 100 bytes past its blob (the planner rounds it up to 256 more), the banked ops find every blob by the table
static void test_padded_slots(const Inputs& in, const Forward& all) {
    Forward padded = run(kExperts / 2, false, false, in, false, 100);
    CHECK_MSG(padded.ok, "padded slots: %s", padded.why.c_str());
    const double d = padded.ok ? rms_rel(padded.x, all.x) : 1.0;
    std::printf("padded slots, half off: final rows differ from every expert on the card by %.3g (bound %.3g)\n", d, kHandoffRelTol);
    CHECK(d <= kHandoffRelTol);
}

// falsifier (a): the host never fires; the forward ends with the named timeout
static void test_never_fires(const Inputs& in) {
    const auto t0 = std::chrono::steady_clock::now();
    Forward r = run(kExperts / 2, true, false, in, true);
    CHECK(!r.ok);
    CHECK(has(r.why, "layer 0") && has(r.why, "timed out"));
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20));
    std::printf("host never fires: %s\n", r.why.c_str());
}

// falsifier (b): the host rows zeroed after they were written: the rows the forward ends with move far beyond the bound
static void test_zeroed_rows(const Inputs& in, const Forward& all) {
    Forward z = run(kExperts / 2, false, true, in, false);
    CHECK(z.ok);
    const double d = z.ok ? rms_rel(z.x, all.x) : 0;
    std::printf("host rows zeroed: final rows differ by %.3g (bound %.3g)\n", d, kHandoffRelTol);
    CHECK(d > 10 * kHandoffRelTol);
    Forward zall = run(kExperts, false, true, in, false);
    CHECK(zall.ok && rms_rel(zall.x, all.x) == 0.0);   // nothing to zero with every expert on the card
}

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "banks") g_bank_bound = (uint64_t) std::strtoull(argv[2], nullptr, 10);
    if (argc > 1 && std::string(argv[1]) == "banks") return big_banks(false);
    if (argc > 2 && std::string(argv[1]) == "onebank") g_one_bank_range = (uint64_t) std::strtoull(argv[2], nullptr, 10);
    if (argc > 1 && std::string(argv[1]) == "onebank") return big_banks(true);
    Inputs in;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, kEmbd, kFf, in.f, err, 0.0f)) {
        std::printf("FAIL native_fmt: %s\n", err.c_str());
        return 1;
    }
    CHECK(in.f.bytes % 256 == 0);   // the slots are exactly the blobs: the expert ops index them in place
    for (int i = 0; i < kLayers * kExperts; ++i) in.blobs.push_back(mxfp8::make_blob(in.f, 500 + (uint32_t) i));
    for (int l = 0; l < kLayers; ++l) in.wr.push_back(random_floats((size_t) kExperts * kEmbd, -0.3f, 0.3f, 40 + (uint32_t) l));
    in.x0 = random_floats((size_t) kRows * kEmbd, -1.0f, 1.0f, 3);

    Forward all;
    if (!test_placements(in, all)) return finish("moe_handoff_vulkan_test");
    test_padded_slots(in, all);
    test_never_fires(in);
    test_zeroed_rows(in, all);
    return finish("moe_handoff_vulkan_test");
}

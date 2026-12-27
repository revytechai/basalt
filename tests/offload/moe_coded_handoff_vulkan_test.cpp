// tests/offload/moe_coded_handoff_vulkan_test.cpp - MoeHandoff with the coded NVFP4 experts (backend::KernelChoices::expert_kernel fp16) on a real Vulkan device: random NVFP4 blobs of (512, 512), two
// layers, 16 experts, top 4, 6 rows, the router's logits given.
//   * routed on the device, routed by the host, batched, with hazard barriers, every op waited for, and a row at a time: the same bits, and the matrix shaders ran, not the plain ones;
//   * against the plain kernels: other bits (another order of the sum), within a bound; half of the experts computed by the host: within the same bound;
//   * what does not go together is refused when the hand-off opens, and a kernel plan changed behind its back is refused when a layer is served.
// Without a usable matrix shape: a skip with the reason (exit 77), unless BASALT_TEST_EXPECT_COOPMAT is set.
#include "basalt/offload/host_experts.hpp"
#include "basalt/offload/moe_handoff.hpp"
#include "moe_experts_checks.hpp"
#include "vulkan_test.hpp"

using namespace vkt;
namespace mx = moe_experts_check;
namespace off = basalt::offload;

namespace {

constexpr int kLayers = 2, kExperts = 16, kRows = 6, kTop = 4, kEmbd = 512, kFf = 512;
// How far two summation orders may be apart, by row: the root mean square of the difference over the row's. A hidden value that lies on a rounding tie takes another Q8_0 code when its last bit
// differs (moe_handoff.cpp says so of the card and the host): that row is off by one code of one block, and there may be a few such rows.
constexpr double kRowTol = 1e-6, kTieTol = 2e-3;
constexpr int kTieRows = 3;

struct Case {
    ExpertKernel kernel = ExpertKernel::Fp16;
    int card_slots = kExperts, window = kRows;   ///< window: the rows of one begin/serve
    bool device_routing = true, batching = false, hazard = false, serialize = false;
    bool replan = false;                          ///< the plain plan is selected after the hand-off opened
    std::function<void(off::HandoffConfig&)> change;
};
struct Forward {
    std::vector<float> y;   ///< [layer][row][n_embd]
    std::string why;
    std::string ran;
    bool ok = false, device_routed = false;
    off::HandoffReport report;
};

struct Input {
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<float> x, logits;   ///< [rows][n_embd]; [layer][rows][experts]
};

Input make_input() {
    Input in;
    std::mt19937 rng(77);
    const mx::Geometry g{kEmbd, kFf};
    for (int i = 0; i < kLayers * kExperts; ++i) {
        in.blobs.emplace_back(g.bytes());
        mx::random_blob(in.blobs.back().data(), g, rng);
    }
    in.x = random_floats((size_t) kRows * kEmbd, -1.0f, 1.0f, 5);
    in.logits = random_floats((size_t) kLayers * kRows * kExperts, -2.0f, 2.0f, 6);
    for (int l = 0; l < kLayers; ++l)   // expert 3 in every row: a group of all the rows
        for (int r = 0; r < kRows; ++r) in.logits[(size_t) (l * kRows + r) * kExperts + 3] = 3.0f;
    return in;
}

off::HandoffConfig config_of(const Case& c, uint64_t blob_bytes) {
    off::HandoffConfig cfg;
    cfg.rows_max = kRows;
    cfg.k = kTop;
    cfg.n_embd = kEmbd;
    cfg.n_ff = kFf;
    cfg.n_expert = kExperts;
    cfg.fmt = ExpertFormat::Nvfp4;
    cfg.blob_bytes = blob_bytes;
    cfg.device_routing = c.device_routing;
    cfg.serialize = c.serialize;
    if (c.change) c.change(cfg);
    return cfg;
}

/// Both layers over the same rows (no residual: a layer's bits are its own), `window` rows at a time.
Outcome layers(VulkanDevice& dev, off::MoeHandoff& handoff, off::HostHooks& hooks, const Input& in, int window, std::vector<float>& y) {
    Span xs = upload_floats(dev, in.x), ls = upload_floats(dev, in.logits);
    Outcome o;
    for (int l = 0; l < kLayers && o.ok; ++l)
        for (int r = 0; r < kRows && o.ok; r += window) {
            const Span x{xs.buf, (uint64_t) r * kEmbd, (uint64_t) window * kEmbd, Dtype::F32}, logits{ls.buf, (uint64_t) (l * kRows + r) * kExperts, (uint64_t) window * kExperts, Dtype::F32};
            o = handoff.begin(l, logits, x, window);
            if (o.ok) o = handoff.serve(l, hooks);
            if (o.ok) o = handoff.finish();
            if (!o.ok) break;
            Span out = handoff.output();
            out.count = (uint64_t) window * kEmbd;
            const std::vector<float> got = download_floats(dev, out);
            y.insert(y.end(), got.begin(), got.end());
        }
    (void) dev.sync();
    dev.free(xs.buf);
    dev.free(ls.buf);
    return o;
}

Outcome forward(VulkanDevice& dev, const Case& c, const Input& in, Forward& out) {
    const uint64_t bytes = in.blobs[0].size();
    off::Spec spec;
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.card_slots = c.card_slots;
    spec.homes = off::ExpertHomes::plan(off::Budgets::all_in_ram(kExperts, c.card_slots));
    spec.expert_bytes.assign((size_t) kLayers * kExperts, bytes);
    off::ExpertHomes homes(spec);
    off::ExpertStream stream(dev, homes);
    if (Outcome o = stream.open(); !o.ok) return o;
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) std::memcpy(stream.ram_ptr(l, e), in.blobs[(size_t) (l * kExperts + e)].data(), bytes);
    if (Outcome o = stream.seed(); !o.ok) return o;
    off::MoeHandoff handoff(dev, homes, stream, config_of(c, bytes));
    if (Outcome o = handoff.open(); !o.ok) return o;
    out.device_routed = handoff.device_routed();
    off::HostExpertsSpec hs;
    hs.fmt = ExpertFormat::Nvfp4;
    hs.n_embd = kEmbd;
    hs.n_ff = kFf;
    hs.rows_max = kRows;
    hs.workers = 2;
    off::HostExperts host(stream, hs);
    if (Outcome o = host.open(); !o.ok) return o;
    off::HostHooks hooks = host.hooks();
    if (c.batching) CHECK(dev.set_batching(true).ok);
    if (c.replan) CHECK(dev.select_kernels(KernelChoices{}).ok);
    const Outcome o = layers(dev, handoff, hooks, in, c.window, out.y);
    out.report = handoff.report();
    return o;
}

Forward run(const Case& c, const Input& in) {
    Forward out;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    KernelChoices kc;
    kc.expert_kernel = c.kernel;
    kc.hazard_barriers = c.hazard;
    if (Outcome o = dev.select_kernels(kc); !o.ok) { out.why = o.why; return out; }
    const Outcome o = forward(dev, c, in, out);
    out.ok = o.ok;
    out.why = o.why;
    out.ran = dev.kernels_ran();
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return out;
}

/// The rows of `got` against those of `ref`: near, with a few tie rows at most.
void check_near(const char* name, const std::vector<float>& got, const std::vector<float>& ref) {
    CHECK_MSG(got.size() == ref.size() && !ref.empty(), "%s: %zu values against %zu", name, got.size(), ref.size());
    if (got.size() != ref.size()) return;
    int far = 0, ties = 0;
    double most = 0;
    for (size_t r = 0; r < ref.size() / kEmbd; ++r) {
        double e = 0, s = 0;
        for (size_t i = r * kEmbd; i < (r + 1) * kEmbd; ++i) {
            e += ((double) got[i] - ref[i]) * ((double) got[i] - ref[i]);
            s += (double) ref[i] * ref[i];
        }
        const double d = std::sqrt(e / s);
        far += !(d <= kTieTol);   // a NaN is far
        ties += d > kRowTol;
        most = std::max(most, d);
    }
    CHECK_MSG(far == 0 && ties <= kTieRows, "%s: %d rows further than %.1g, %d further than %.1g (largest %.3g)", name, far, kTieTol, ties, kRowTol, most);
    std::printf("%s: %zu rows, %d on a rounding tie, the largest difference %.3g of the row\n", name, ref.size() / kEmbd, ties, most);
}

bool same(const std::vector<float>& a, const std::vector<float>& b) { return !a.empty() && a.size() == b.size() && mx::same_bits(a.data(), b.data(), a.size()); }

const char* const kPlainShaders[] = {"ran: moe_gate_up_grouped_nvfp4 ", "ran: moe_down_grouped_nvfp4 ", "ran: quantize_q8_0_values "};
const char* const kCodedShaders[] = {"ran: moe_code ", "ran: moe_experts_mma_gate_up ", "ran: moe_experts_mma_down "};

void check_ran(const char* name, const Forward& f, bool coded) {
    for (const char* s : kPlainShaders) CHECK_MSG(has(f.ran, s) == !coded, "%s: \"%s\": %s", name, s, f.ran.c_str());
    for (const char* s : kCodedShaders) CHECK_MSG(has(f.ran, s) == coded, "%s: \"%s\": %s", name, s, f.ran.c_str());
}

void check_same_bits(const Input& in, const Forward& ref) {
    struct Form { const char* name; Case c; };
    std::vector<Form> forms(6);
    forms[0].name = "routed by the host";
    forms[0].c.device_routing = false;
    forms[1].name = "batched";
    forms[1].c.batching = true;
    forms[2].name = "batched, hazard barriers";
    forms[2].c.batching = forms[2].c.hazard = true;
    forms[3].name = "every op waited for";
    forms[3].c.serialize = true;
    forms[4].name = "a row at a time";
    forms[4].c.window = 1;
    forms[5].name = "a row at a time, routed by the host";
    forms[5].c.window = 1;
    forms[5].c.device_routing = false;
    for (const Form& f : forms) {
        const Forward got = run(f.c, in);
        CHECK_MSG(got.ok, "%s: %s", f.name, got.why.c_str());
        CHECK_MSG(got.device_routed == f.c.device_routing, "%s: device routing is %d", f.name, got.device_routed);
        CHECK_MSG(same(got.y, ref.y), "%s: not the bits of the device-routed run", f.name);
        check_ran(f.name, got, true);
        std::printf("coded, %s: %s\n", f.name, same(got.y, ref.y) ? "the same bits" : "OTHER BITS");
    }
}

void check_against_plain(const Input& in, const Forward& ref) {
    Case c;
    c.kernel = ExpertKernel::Plain;
    const Forward plain = run(c, in);
    CHECK_MSG(plain.ok, "plain: %s", plain.why.c_str());
    check_ran("plain", plain, false);
    CHECK(!same(ref.y, plain.y));
    check_near("coded against plain", ref.y, plain.y);
    Case half;
    half.card_slots = kExperts / 2;
    const Forward mixed = run(half, in);
    CHECK_MSG(mixed.ok && mixed.report.host_pairs > 0 && mixed.report.card_pairs > 0, "half on the card: %s", mixed.why.c_str());
    check_ran("half on the card", mixed, true);
    check_near("half of the experts on the host", mixed.y, ref.y);
}

void check_refusals(const Input& in) {
    struct Refusal { const char* words; std::function<void(off::HandoffConfig&)> change; };
    for (const Refusal& r : {Refusal{"grouped", [](off::HandoffConfig& c) { c.group_experts = false; }}, Refusal{"act_f16", [](off::HandoffConfig& c) { c.act_f16 = true; }},
                             Refusal{"NVFP4", [](off::HandoffConfig& c) { c.fmt = ExpertFormat::Mxfp8; }}}) {
        Case c;
        c.change = r.change;
        const Forward f = run(c, in);
        CHECK_MSG(!f.ok && has(f.why, "coded experts") && has(f.why, r.words) && f.y.empty(), "want a refusal with \"%s\": %s", r.words, f.ok ? "accepted" : f.why.c_str());
    }
    for (const bool device_routing : {true, false}) {
        Case c;
        c.replan = true;
        c.device_routing = device_routing;
        const Forward f = run(c, in);
        CHECK_MSG(!f.ok && has(f.why, "kernel plan changed") && f.y.empty(), "a plan changed behind the hand-off: %s", f.ok ? "accepted" : f.why.c_str());
    }
}

}  // namespace

int main() {
    const Input in = make_input();
    const Forward ref = run(Case{}, in);
    if (has(ref.why, "select_kernels")) {
        const bool expected = std::getenv("BASALT_TEST_EXPECT_COOPMAT") != nullptr;
        std::printf("%s: %s\n", expected ? "FAIL" : "SKIP", ref.why.c_str());
        return expected ? 1 : kSkipExit;
    }
    CHECK_MSG(ref.ok && ref.device_routed && ref.y.size() == (size_t) kLayers * kRows * kEmbd, "coded, routed on the device: %s", ref.why.c_str());
    if (g_fail != 0) return finish("moe_coded_handoff_vulkan_test");
    check_ran("routed on the device", ref, true);
    double most = 0;
    for (const float v : ref.y) most = std::max(most, (double) std::fabs(v));
    CHECK_MSG(most > 0.01, "the rows are all near zero (%.3g): nothing is compared", most);
    check_same_bits(in, ref);
    check_against_plain(in, ref);
    check_refusals(in);
    return finish("moe_coded_handoff_vulkan_test");
}

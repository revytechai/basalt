// tests/offload/auto_size_vulkan_test.cpp - the placement the sizing chooses (models/qwen4a3b/auto_size.hpp) runs the model: over the tiny pack written to disk in the real layout,
// on a Vulkan device (lavapipe in the host build), the card is made smaller by the sizing's own budget (the real plan_memory as its probe) and the model is opened with what the
// sizing chose. A small plan must give the tokens of the full one:
//   * the card holds half of the experts the full plan has on it: the rest run on the host;
//   * the card holds none of them and only part of the layers: the rest through the ring;
//   * the sizing itself: the plan fits the budget it was given, and the full plan did not.
#include "rounding_tie.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4a3b/auto_size.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include <algorithm>

#include "model_pack.hpp"
#include "nvfp4_blobs.hpp"

using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace off = basalt::offload;
namespace q4 = basalt::models::qwen4a3b;
using namespace tiny;

namespace {

constexpr int kPrompt = 4, kGenerate = 10, kSteps = kPrompt + kGenerate;
constexpr int kPromptIds[kPrompt] = {17, 201, 33, 5};
constexpr double kLogitTol = 1e-4;

struct Run {
    bool ok = true;
    std::string why;
    std::vector<int> tokens;
    std::vector<std::vector<float>> logits;
    tie::Rows expert_in;
    q4::MemoryReport memory;
    off::HandoffReport report;
    off::RingCounters ring;
};

Run run_model(const std::string& path, const q4::VulkanOptions& opt) {
    Run r;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    {
        q4::VulkanModel model;
        if (!model.open(dev, modelpack::kProfile, path, opt, r.why)) { r.ok = false; return r; }
        r.memory = model.memory();
        int token = kPromptIds[0];
        for (int step = 0; step < kSteps && r.ok; ++step) {
            if (step < kPrompt) token = kPromptIds[step];
            r.tokens.push_back(token);
            std::vector<float> lg;
            int greedy = 0;
            q4::StepTrace st;
            if (!model.step(token, &lg, greedy, r.why, &st)) { r.ok = false; break; }
            r.logits.push_back(lg);
            r.expert_in.push_back(st.expert_input);
            if (step >= kPrompt - 1) token = greedy;
        }
        r.report = model.handoff_report();
        r.ring = model.ring_counters();
    }
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return r;
}

// the worst distance of the steps [from, to)
double distance(const Run& a, const Run& b, size_t from, size_t to) {
    double worst = 0;
    for (size_t i = from; i < std::min({a.logits.size(), b.logits.size(), to}); ++i) {
        double scale = 1e-30;
        for (float v : b.logits[i]) scale = std::max(scale, (double) std::fabs(v));
        for (size_t j = 0; j < a.logits[i].size(); ++j) worst = std::max(worst, std::fabs((double) a.logits[i][j] - (double) b.logits[i][j]) / scale);
    }
    return worst;
}

}  // namespace

// what the sections below share: the pack on disk, the plans and the full run they are compared with
struct Fixture {
    std::string path;
    off::Pack pack;
    q4::VulkanOptions asked, one_slot;
    q4::SizeProbe probe;
    q4::MemoryReport full;
    Run reference;
    uint64_t half_experts = 0, no_experts_part_layers = 0;
    std::string err;

    q4::Sizing sized(uint64_t budget_bytes, const q4::VulkanOptions& from) const {
        q4::SizingBudget b;
        b.known = true;
        b.device_bytes = budget_bytes;
        b.basis = "a simulated card of " + std::to_string(budget_bytes) + " bytes";
        return q4::choose_sizing(probe, b, from, E, false, false, *pack.profile);
    }
};

// what the model needs of a device: not the device's sampler (a request draws on the host), so a device that drops that op for lack of workgroup memory still takes the model
static void test_workload(const off::Pack& pack) {
    q4::VulkanOptions o;
    o.max_cells = 32;
    const Workload wl = q4::workload_of(pack, o);
    CHECK(std::find(wl.ops.begin(), wl.ops.end(), "sample") == wl.ops.end());
    CHECK(std::find(wl.ops.begin(), wl.ops.end(), "argmax") != wl.ops.end() && std::find(wl.ops.begin(), wl.ops.end(), "qsa_attend_splitk") != wl.ops.end());
}

// writes the pack and runs the full plan; -1 to go on, else the exit code (after the report)
static int prepare_full(Fixture& fx) {
    cpu::NativeFmt f;
    if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, f, fx.err, 0.0f)) {
        std::printf("FAIL native_fmt: %s\n", fx.err.c_str());
        return 1;
    }
    Weights w = make_weights([&](uint32_t seed) { return nvfp4::make_blob(f, seed); }, true);
    static synth::TempDir dir;
    fx.path = modelpack::write_model(dir.path, w, f, modelpack::Faults{}, "model.basalt");
    CHECK_MSG(off::read_pack(fx.path, modelpack::kProfile, fx.pack, fx.err), "the pack on disk: %s", fx.err.c_str());
    test_workload(fx.pack);
    fx.asked.expert_card_slots = E;   // the start's own: every expert on the card
    fx.asked.max_cells = 32;
    fx.asked.ring_slots = 2;
    const off::Pack* pk = &fx.pack;
    fx.probe = [pk](const q4::VulkanOptions& o, q4::MemoryReport& m, std::string& why) { return q4::plan_memory(*pk, o, m, why); };
    CHECK(fx.probe(fx.asked, fx.full, fx.err));
    fx.reference = run_model(fx.path, fx.asked);
    CHECK_MSG(fx.reference.ok, "the full plan: %s", fx.reference.why.c_str());
    return fx.reference.ok ? -1 : finish("auto_size_vulkan_test");
}

// the budgets of the two simulated cards
static void prepare_budgets(Fixture& fx) {
    fx.half_experts = fx.full.device_total() - fx.full.experts_card / 2;
    // the layers through a ring of one slot: the smallest plan with one slot, and room for the first layer beside it (the tiny pack has four layers, the widest over half of them, so two slots would be all of them)
    fx.one_slot = fx.asked;
    fx.one_slot.ring_slots = 1;
    uint64_t widest = 0;
    for (uint64_t b : fx.full.layer_sizes) widest = std::max(widest, b);
    q4::VulkanOptions least = fx.one_slot;
    least.expert_card_slots = 0;
    least.layer_budget_bytes = widest;
    q4::MemoryReport least_mem;
    CHECK(fx.probe(least, least_mem, fx.err));
    fx.no_experts_part_layers = least_mem.device_total() + fx.full.layer_sizes[0];   // the first layer resident beside the slot
}

struct Case { const char* name; uint64_t budget; const q4::VulkanOptions* from; };

// one simulated card: the plan fits the budget, and its run gives the full plan's tokens
static void check_case(const Fixture& fx, const Case& c) {
    const q4::Sizing s = fx.sized(c.budget, *c.from);
    CHECK_MSG(s.ok, "%s: %s", c.name, s.err.c_str());
    if (!s.ok) return;
    std::printf("%s: %s\n", c.name, s.line.c_str());
    CHECK(fx.full.device_total() > c.budget && s.mem.device_total() <= c.budget && s.narrowed);
    const Run r = run_model(fx.path, s.opt);
    CHECK_MSG(r.ok, "%s: %s", c.name, r.why.c_str());
    if (!r.ok) return;
    const size_t first = tie::first_tie(fx.reference.expert_in, r.expert_in);   // where the two part at a rounding tie, if they do
    const double d = distance(r, fx.reference, 0, first), after = distance(r, fx.reference, first, r.logits.size());
    std::printf("  the run: %d of %d experts on the card, %d of %d layers resident; the tokens %s the full plan's, logits differ by %.3g\n", s.opt.expert_card_slots, E, r.memory.resident_layers,
                LAYERS, r.tokens == fx.reference.tokens ? "are those of" : "DIFFER from", d);
    CHECK(r.tokens == fx.reference.tokens);
    CHECK_MSG(d <= kLogitTol && after <= tie::kAfterTie, "%zu steps up to a rounding tie differ by %.3g, the rest by %.3g", first, d, after);
    if (s.opt.expert_card_slots < E) CHECK(r.report.host_pairs > 0);
    if (r.memory.resident_layers < LAYERS) CHECK(r.ring.copies + r.ring.direct_writes > 0);
}

// the program's own start (start_sizing, which the factory calls): with room for everything it is start_options' own; on a smaller card it is narrowed
static void test_start_sizing_own(Fixture& fx, const q4::VulkanOptions& own, const q4::MemoryReport& own_mem, const Capabilities& big, uint64_t kBig) {
    Capabilities small = big;
    small.free_bytes = small.total_bytes = q4::sizing_reserve_bytes() + own_mem.device_total() - own_mem.experts_card / 2;
    const q4::Sizing s = q4::start_sizing(fx.pack, small, kBig, own, {}, E);
    CHECK_MSG(s.ok && s.narrowed && s.opt.expert_card_slots > 0 && s.opt.expert_card_slots < E, "a card with room for half the experts: %s", s.ok ? s.line.c_str() : s.err.c_str());
    // --spec: the rows of a verify window are kept on the device, and the sizing counts them
    const q4::VulkanOptions drafting = q4::start_options(0, 0, E, false, 8);
    q4::MemoryReport drafting_mem;
    CHECK(fx.probe(drafting, drafting_mem, fx.err) && drafting.rewind_windows == 1 && own.rewind_windows == 0 && drafting_mem.scratch > own_mem.scratch);
    Capabilities exact = big;
    exact.free_bytes = exact.total_bytes = q4::sizing_reserve_bytes() + own_mem.device_total();
    const q4::Sizing d = q4::start_sizing(fx.pack, exact, kBig, drafting, {}, E);
    CHECK_MSG(d.ok && d.narrowed && d.opt.rewind_windows == 1, "a card that holds the model but not the window beside it: %s", d.ok ? d.line.c_str() : d.err.c_str());
}

// a setting that does not fit is refused, naming it
static void test_start_sizing_refused(Fixture& fx, const q4::VulkanOptions& own, const q4::MemoryReport& own_mem, const Capabilities& big, uint64_t kBig) {
    q4::VulkanOptions floor_o = own;   // the smallest plan the sizing falls back to: no expert on the card, the least context, the layers through the least ring
    floor_o.expert_card_slots = 0;
    floor_o.max_cells = off::min_context_cells(modelpack::kProfile);
    uint64_t widest_layer = 0;
    for (uint64_t b : own_mem.layer_sizes) widest_layer = std::max(widest_layer, b);
    floor_o.layer_budget_bytes = (uint64_t) own.ring_slots * widest_layer;
    q4::MemoryReport floor_mem;
    CHECK(fx.probe(floor_o, floor_mem, fx.err));
    Capabilities tight = big;
    tight.free_bytes = tight.total_bytes = q4::sizing_reserve_bytes() + floor_mem.device_total() + own_mem.experts_card / 2;
    const q4::Sizing r = q4::start_sizing(fx.pack, tight, kBig, q4::start_options(0, E, E), {.expert_cache = true}, E);
    CHECK(!r.ok && r.err.find("--expert-cache") != std::string::npos);
    std::printf("--expert-cache %d on a card with room for half of them: %s\n", E, r.err.c_str());
    const q4::Sizing c = q4::start_sizing(fx.pack, tight, kBig, q4::start_options(100000000, 0, E), {.max_context = true}, E);
    CHECK(!c.ok && c.err.find("--max-context") != std::string::npos);
}

static void test_start_sizing(Fixture& fx) {
    constexpr uint64_t kBig = 64ull << 30;
    Capabilities big;
    big.total_bytes = big.free_bytes = kBig;
    big.free_source = FreeBytesSource::Budget;
    const q4::VulkanOptions own = q4::start_options(0, 0, E);
    const q4::Sizing g = q4::start_sizing(fx.pack, big, kBig, own, {}, E);
    CHECK_MSG(g.ok, "%s", g.err.c_str());
    CHECK(g.ok && g.opt.expert_card_slots == own.expert_card_slots && g.opt.max_cells == own.max_cells && g.opt.layer_budget_bytes == own.layer_budget_bytes && g.opt.ring_slots == own.ring_slots && !g.narrowed);
    q4::MemoryReport own_mem;
    CHECK(fx.probe(own, own_mem, fx.err));
    test_start_sizing_own(fx, own, own_mem, big, kBig);
    test_start_sizing_refused(fx, own, own_mem, big, kBig);
}

int main() {
    {
        Env probe_env;
        open_or_skip(probe_env);
        skip_without_fused_fma(*probe_env.dev);
    }
    Fixture fx;
    if (const int rc = prepare_full(fx); rc >= 0) return rc;
    prepare_budgets(fx);
    for (const Case& c : {Case{"half of the experts on the card", fx.half_experts, &fx.asked}, Case{"no expert on the card, part of the layers through the ring", fx.no_experts_part_layers, &fx.one_slot}}) check_case(fx, c);
    test_start_sizing(fx);
    const q4::Sizing a = fx.sized(fx.half_experts, fx.asked);
    CHECK(a.ok && a.opt.expert_card_slots > 0 && a.opt.expert_card_slots < E);
    const q4::Sizing b = fx.sized(fx.no_experts_part_layers, fx.one_slot);
    CHECK(b.ok && b.opt.expert_card_slots == 0 && b.mem.resident_layers < LAYERS);
    return finish("auto_size_vulkan_test");
}

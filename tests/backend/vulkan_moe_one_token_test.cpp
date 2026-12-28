// tests/backend/vulkan_moe_one_token_test.cpp - the coded NVFP4 experts of ONE TOKEN (moe_experts_one.comp, KernelChoices::expert_one_token) against moe_experts_checks.hpp: the values against a
// sum in double on the host from the blob's bytes, the plan's order, the special rows, the faults planted in the blobs, and the calls the one-token kernel does not take. The present kernels (the
// plain grouped ones and the fp16 cooperative-matrix ones) are the A/B: the one-token kernel adds the blocks of a row in another order, so its bits are not theirs, but its error against double is no
// larger. A device without a usable fp16 cooperative-matrix shape is a skip with the reason (exit 77), like vulkan_moe_experts_test.
#include "vulkan_test.hpp"

#include "moe_experts_checks.hpp"
#include "moe_experts_device.hpp"

#include <functional>
#include <map>

using namespace vkt;

namespace {

namespace mx = moe_experts_check;

/// The forms the test runs: the plain grouped kernels, the fp16 cooperative-matrix ones (moe_experts_mma.comp) and the one-token ones (moe_experts_one.comp).
enum class Form { Plain, Coded, One };

/// The rig the experts run on (moe_experts_device.hpp) and the kernels this test asks the device for.
struct Runner : moe_experts_device::Rig {
    using Rig::Rig;

    /// The device's kernels for a form: the one-token form rides on the coded path (the codes of moe_code.comp).
    bool select(Form f, std::string& why) {
        KernelChoices c;
        if (f == Form::Coded) c.expert_kernel = ExpertKernel::Fp16;
        if (f == Form::One) {
            c.expert_kernel = ExpertKernel::Fp16;
            c.expert_one_token = true;
        }
        const Outcome o = dev.select_kernels(c);
        why = o.why;
        return o.ok;
    }

    /// The kernels of the form the checks ask for.
    bool prepare(mx::Form form, std::string& why) override {
        return select(form == mx::Form::Plain ? Form::Plain : Form::Coded, why);
    }

    /// The layer in one form: every output buffer is filled with NaN before it.
    bool run_form(Form f, const mx::Layer& l, mx::Result& out, std::string& why) {
        if (!select(f, why)) return false;
        return run_path(f == Form::Plain ? moe_experts_device::Path::Plain : moe_experts_device::Path::Coded, l, out, why);
    }
};

/// A blob whose codes and scales hold every value: the scale bytes of the first 128 blocks cycle through the 128 UE4M3 codes, and the code bytes through the 16 E2M1 ones.
void every_value_blob(uint8_t* blob, const mx::Geometry& g, std::mt19937& rng) {
    mx::random_blob(blob, g, rng);
    size_t block = 0;
    for (size_t o = 0; o < g.tail(); o += 36, ++block) {
        if (block < 128u)
            for (int s = 0; s < 4; ++s) blob[o + (size_t) s] = (uint8_t) ((block * 4u + (uint32_t) s) % 128u);
        for (size_t i = 4; i < 36; ++i) {
            const uint8_t v = (uint8_t) ((block * 11u + (uint32_t) i * 3u) % 16u);
            blob[o + i] = (uint8_t) (v | (uint8_t) (((v + 8u) % 16u) << 4u));   // the low nibble a code, the high one the code eight places on
        }
    }
    mx::set_tail(blob, g, 1.0f, 1.0f, 1.0f);
}

/// A pool of blobs whose codes and scales hold every value.
mx::Pool every_value_pool(const mx::Geometry& g, int blobs, uint32_t seed) {
    mx::Pool pool(g, blobs, seed);
    std::mt19937 rng(seed);
    for (int b = 0; b < blobs; ++b) every_value_blob(pool.blob(b), g, rng);
    return pool;
}

/// The same pool with the ordinary random blobs: the weights in a pack's range, so the SwiGLU does not saturate.
mx::Pool random_pool(const mx::Geometry& g, int blobs, uint32_t seed) { return mx::Pool(g, blobs, seed); }

/// One activation row and one pair an expert: the plan's order is by the expert's id, and every pair reads the one row.
mx::Layer one_token_layer(const mx::Geometry& g, const mx::Pool& pool, const std::vector<int>& experts, uint32_t seed) {
    mx::Layer l;
    l.n_embd = g.n_embd;
    l.n_ff = g.n_ff;
    l.rows = 1;
    l.pairs = (int) experts.size();
    l.banks = &pool.banks;
    l.table = pool.table;
    l.blob_bytes = g.bytes();
    l.plan = mx::plan_of(experts).ints;
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    l.x.resize((size_t) g.n_embd);
    for (float& v : l.x) v = normal(rng);
    return l;
}

/// The values: the one-token kernel's error against double, beside the two present kernels' (the bound: at most twice the larger of theirs).
/// `failed` names the reference that could not be built: a reference that was never built keeps its default error (finite, and zero), which a bound of zero would accept.
/// `quiet` leaves the failure line unprinted: the failure-injection check below runs the same path, and ctest reads a line that begins with FAIL as a failure of the test.
int check_values(Runner& run, const mx::Geometry& g, int experts, std::string* failed = nullptr, bool quiet = false) {
    const mx::Pool pool = random_pool(g, 8, 17u + (uint32_t) experts);
    std::vector<int> ids((size_t) experts);
    for (int i = 0; i < experts; ++i) ids[(size_t) i] = i;   // the pool's blobs, one expert each
    const mx::Layer l = one_token_layer(g, pool, ids, 23u + (uint32_t) experts);
    const mx::Plan p = mx::plan_of(ids);
    mx::Result plain, coded, one;
    std::string why;
    if (!run.run_form(Form::Plain, l, plain, why) || !run.run_form(Form::Coded, l, coded, why) || !run.run_form(Form::One, l, one, why)) return mx::fail("values", why);
    mx::Error ep, ec, eo;
    const auto reference = [&](const char* which, const mx::Result& r, mx::Error& e) {
        if (mx::error_of(run, pool, l, p, r, e, why, mx::kOneTokenReference)) return true;
        if (failed != nullptr) *failed = std::string(which) + ": " + why;
        if (!quiet) mx::fail("values", std::string(which) + ": " + why);
        return false;
    };
    if (!reference("the plain form's reference", plain, ep)) return 1;
    if (!reference("the fp16 form's reference", coded, ec)) return 1;
    if (!reference("the one-token form's reference", one, eo)) return 1;
    const bool good = ep.finite && ec.finite && eo.finite;
    std::printf("%s values (%d x %d, %d experts): plain rms %.3e/%.3e worst %.3e/%.3e; fp16 rms %.3e/%.3e worst %.3e/%.3e; one token rms %.3e/%.3e worst %.3e/%.3e (gate and up, then down)\n",
                good ? "ok  " : "FAIL", g.n_embd, g.n_ff, experts, ep.rms[0], ep.rms[1], ep.worst[0], ep.worst[1], ec.rms[0], ec.rms[1], ec.worst[0], ec.worst[1], eo.rms[0], eo.rms[1], eo.worst[0], eo.worst[1]);
    int bad = good ? 0 : 1;
    for (int d = 0; d < 2; ++d) {
        const double bound = 2.0 * std::max(ep.rms[d], ec.rms[d]);
        if (!(eo.rms[d] <= bound)) {
            std::printf("FAIL values: the one-token kernel's rms %.3e is over the bound %.3e (the larger of the plain %.3e and the fp16 %.3e)\n", eo.rms[d], bound, ep.rms[d], ec.rms[d]);
            ++bad;
        }
    }
    return bad;
}

/// The runner whose coding pass fails: the values check must report that failure, with its reason, and not the zero error of a reference that was never built.
struct FailingCodingRunner final : Runner {
    using Runner::Runner;
    bool code(const std::vector<float>& in, int rows, int n, std::vector<float>& rounded, std::vector<float>& codes, std::vector<float>& scales, std::string& why) override {
        (void) in;
        (void) rows;
        (void) n;
        (void) rounded;
        (void) codes;
        (void) scales;
        why = "the coding pass failed (injected)";
        return false;
    }
};

/// The coding pass's failure: the values check must report it, with its reason.
int check_coding_failure(VulkanDevice& dev, const mx::Geometry& g) {
    FailingCodingRunner run(dev);
    std::string why;
    const int bad = check_values(run, g, 3, &why, /*quiet=*/true);
    const bool good = bad == 1 && has(why, "coding");
    std::printf("%s coding failure: the reference's coding pass fails: %d failure(s), the reason: %s\n", good ? "ok  " : "FAIL", bad, why.c_str());
    return good ? 0 : 1;
}

/// The plan's order: the same expert in another place, and with other experts beside it, gives the same bits.
int check_order(Runner& run, const mx::Geometry& g) {
    const mx::Pool pool = random_pool(g, 8, 41u);
    const std::vector<std::vector<int>> plans = {{1, 2, 3}, {3, 1, 2}, {2, 3, 1}, {1, 5, 6}, {7, 1}, {1}};   // every one with expert 1, the others beside it or not
    const size_t H = (size_t) g.n_embd, F = (size_t) g.n_ff;
    std::map<int, std::pair<std::vector<float>, std::vector<float>>> first;   // expert -> its hidden row and its output row
    int compared = 0, bad = 0;
    for (const std::vector<int>& experts : plans) {
        const mx::Layer l = one_token_layer(g, pool, experts, 43u);
        const mx::Plan plan = mx::plan_of(experts);
        mx::Result r;
        std::string why;
        if (!run.run_form(Form::One, l, r, why)) return mx::fail("order", why);
        for (size_t at = 0; at < experts.size(); ++at) {   // the hidden rows lie in the plan's order, the output rows in the call's
            const float *h = &r.h[at * F], *y = &r.y[(size_t) plan.order[at] * H];
            const auto [it, fresh] = first.try_emplace(l.plan[at], std::vector<float>(h, h + F), std::vector<float>(y, y + H));
            if (fresh) continue;
            ++compared;
            bad += !mx::same_bits(h, it->second.first.data(), F) || !mx::same_bits(y, it->second.second.data(), H);
        }
    }
    const bool ok = bad == 0 && compared == 9;
    std::printf("%s order: an expert in another place of the plan, and with other experts beside it: %d of %d experts differ\n", ok ? "ok  " : "FAIL", bad, compared);
    return !ok;
}

/// The special rows and the special experts: as the present kernel treats them.
int check_special(Runner& run, const mx::Geometry& g) {
    const mx::Pool pool = random_pool(g, 8, 61u);
    const mx::Layer clean = one_token_layer(g, pool, {1, 2, 3}, 67u);
    mx::Result want;
    std::string why;
    if (!run.run_form(Form::One, clean, want, why)) return mx::fail("special", why);
    const size_t F = (size_t) clean.n_ff, H = (size_t) clean.n_embd, P = (size_t) clean.pairs;
    struct Case {
        const char* name;
        mx::Layer l;
        std::vector<bool> hit;
    };
    std::vector<Case> cases;
    const auto add = [&](const char* name, std::vector<bool> hit) -> mx::Layer& {
        cases.push_back({name, clean, hit});
        return cases.back().l;
    };
    {   // a NaN and an infinity in the activation, the one row that every pair reads: the block's scale is NaN, so all the outputs are NaN
        mx::Layer& a = add("a NaN in the activation", {true, true, true});
        a.x[5] = NAN;
        mx::Layer& b = add("an infinity in the activation", {true, true, true});
        b.x[9] = INFINITY;
    }
    {   // an expert id outside the blobs: NaN for that pair
        mx::Layer& a = add("an expert id outside the blobs", {true, false, false});
        a.plan[0] = a.experts();
    }
    {   // a bank outside the banks: NaN for that pair
        mx::Layer& a = add("a bank outside the banks", {true, false, false});
        a.table[2] = 2;
    }
    {   // an empty room: the pair in it is not written at all, and the other pairs' bits are untouched
        mx::Layer& a = add("an empty room", {false, false, true});
        a.plan[(size_t) clean.pairs + 2u * (size_t) (clean.pairs - 1)] = 0;
        a.plan[(size_t) clean.pairs + 2u * (size_t) (clean.pairs - 1) + 1u] = 0;
    }
    int bad = 0;
    {   // a row of zeros: the outputs are zeros, not NaN
        mx::Layer l = clean;
        std::fill(l.x.begin(), l.x.end(), 0.0f);
        mx::Result r;
        if (!run.run_form(Form::One, l, r, why)) return mx::fail("special", why);
        const auto zero = [](float v) { return v == 0.0f; };
        const bool ok = std::all_of(r.h.begin(), r.h.end(), zero) && std::all_of(r.y.begin(), r.y.end(), zero);
        std::printf("%s special: a row of zeros gives zeros\n", ok ? "ok  " : "FAIL");
        bad += !ok;
    }
    for (const Case& c : cases) {
        mx::Result r;
        if (!run.run_form(Form::One, c.l, r, why)) return mx::fail("special", why);
        int finite_wrong = 0, touched = 0;
        for (size_t s = 0; s < P; ++s) {
            const float* h = &r.h[s * F], *y = &r.y[s * H];
            if (c.hit[s]) {
                for (size_t i = 0; i < H; ++i) finite_wrong += std::isfinite(y[i]);
                for (size_t i = 0; i < F; ++i) finite_wrong += std::isfinite(h[i]);
            } else
                touched += !(mx::same_bits(h, &want.h[s * F], F) && mx::same_bits(y, &want.y[s * H], H));
        }
        std::printf("%s special: %s: %d finite values in its pairs, %d other pairs changed\n", finite_wrong == 0 && touched == 0 ? "ok  " : "FAIL", c.name, finite_wrong, touched);
        bad += finite_wrong != 0 || touched != 0;
    }
    return bad;
}

/// The faults planted in a copy of the blobs: each is seen by the error check against the clean blobs.
int check_faults(Runner& run, const mx::Geometry& g) {
    const mx::Pool pool = random_pool(g, 8, 71u);   // ordinary weights: with every scale there is, the largest hide a fault in the others
    const mx::Layer l = one_token_layer(g, pool, {1, 2, 3}, 73u);
    const mx::Plan p = mx::plan_of({1, 2, 3});
    mx::Result clean;
    std::string reason;
    if (!run.run_form(Form::One, l, clean, reason)) return mx::fail("faults", reason);
    mx::Error none;
    mx::error_of(run, pool, l, p, clean, none, reason, mx::kOneTokenReference);
    const double seen_from = 20.0 * std::max(none.rms[0], none.rms[1]);
    if (!(none.finite && none.rms[0] > 0 && none.rms[1] > 0 && seen_from < 1e-3)) return mx::fail("faults", "the clean run is no measure: rms " + std::to_string(none.rms[0]) + "/" + std::to_string(none.rms[1]));
    struct Fault {
        const char* name;
        std::function<void(mx::Pool&)> plant;
    };
    const std::vector<Fault> faults = {
        {"two rows swapped",
         [](mx::Pool& b) {
             const mx::Geometry& geo = b.g;
             uint8_t* row_a = b.blob(1) + geo.at(0);
             uint8_t* row_b = row_a + geo.gu_row();
             std::vector<uint8_t> tmp(row_a, row_a + geo.gu_row());
             std::memcpy(row_a, row_b, geo.gu_row());
             std::memcpy(row_b, tmp.data(), geo.gu_row());
         }},
        {"one block's scale changed",
         [](mx::Pool& b) { b.blob(1)[b.g.at(0) + 3] = (uint8_t) (b.blob(1)[b.g.at(0) + 3] ^ 0x20u); }},
        {"the last block left out",
         [](mx::Pool& b) {
             const size_t last = (size_t) b.g.n_embd / 64u - 1u;
             std::memset(b.blob(1) + b.g.at(0) + last * 36u, 0, 36);
         }},
        {"up and gate exchanged",
         [](mx::Pool& b) {
             const size_t bytes = b.g.at(1) - b.g.at(0);
             uint8_t* gate = b.blob(1) + b.g.at(0);
             std::vector<uint8_t> tmp(gate, gate + bytes);
             std::memcpy(gate, gate + bytes, bytes);
             std::memcpy(gate + bytes, tmp.data(), bytes);
         }},
    };
    int bad = 0;
    for (const Fault& f : faults) {
        mx::Pool broken = pool;
        f.plant(broken);
        mx::Layer l2 = l;
        l2.banks = &broken.banks;
        mx::Result one;
        std::string why;
        if (!run.run_form(Form::One, l2, one, why)) return mx::fail("faults", why);
        mx::Error e;
        mx::error_of(run, pool, l2, p, one, e, why, mx::kOneTokenReference);   // the clean blobs are the truth: the fault shows
        const bool seen = !e.finite || e.rms[0] > seen_from || e.rms[1] > seen_from;
        std::printf("%s faults: %s: rms %.3e/%.3e against the clean blobs, a clean run %.3e/%.3e\n", seen ? "ok  " : "FAIL", f.name, e.rms[0], e.rms[1], none.rms[0], none.rms[1]);
        bad += !seen;
    }
    return bad;
}

/// The calls the one-token kernel does not take: two activation rows run the present kernel, and a shape it does not take is refused by name.
int check_not_taken(Runner& run, const mx::Geometry& g) {
    const mx::Pool pool = every_value_pool(g, 8, 83u);
    const mx::Layer l = one_token_layer(g, pool, {1, 2, 3}, 89u);
    mx::Layer two = l;
    two.rows = 2;
    two.pairs = 6;
    two.x.assign((size_t) 2 * (size_t) g.n_embd, 0.5f);
    two.plan = mx::plan_of(std::vector<int>(6, 1)).ints;
    for (int s = 0; s < 6; ++s) two.plan[(size_t) (3 * 6 + 2 * s)] = s / 3;
    mx::Result off, on;
    std::string why;
    if (!run.run_form(Form::Coded, two, off, why)) return mx::fail("not taken", why);
    if (!run.run_form(Form::One, two, on, why)) return mx::fail("not taken", why);
    const bool same = mx::same_bits(off.h.data(), on.h.data(), off.h.size()) && mx::same_bits(off.y.data(), on.y.data(), off.y.size());
    std::printf("%s not taken: two activation rows: the present kernel's bits are the same with the switch on and off\n", same ? "ok  " : "FAIL");
    int bad = same ? 0 : 1;
    mx::Layer odd = l;
    odd.n_embd = 1088;   // 17 blocks of 64 values: they do not divide the lanes of a workgroup
    odd.x.resize((size_t) odd.n_embd);
    mx::Result r;
    const bool refused = !run.run_form(Form::One, odd, r, why) && has(why, "one-token") && has(why, "moe_experts_mma.comp");
    std::printf("%s not taken: a shape it does not take: %s\n", refused ? "ok  " : "FAIL", refused ? why.c_str() : "it ran");
    bad += refused ? 0 : 1;
    return bad;
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const int rc = moe_experts_device::open_fp16_experts(dev);
    if (rc != 0) return rc;
    if (g_fail != 0) return finish("vulkan_moe_one_token_test");
    Runner run(dev);
    int bad = 0;
    bad += check_values(run, mx::Geometry{2048, 512}, 1);
    bad += check_values(run, mx::Geometry{2048, 512}, 3);
    bad += check_values(run, mx::Geometry{2048, 512}, 8);
    bad += check_values(run, mx::Geometry{1024, 512}, 8);
    bad += check_order(run, mx::Geometry{2048, 512});
    bad += check_special(run, mx::Geometry{2048, 512});
    bad += check_faults(run, mx::Geometry{2048, 512});
    bad += check_not_taken(run, mx::Geometry{2048, 512});
    bad += check_coding_failure(dev, mx::Geometry{2048, 512});
    std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAILED", bad);
    return finish("vulkan_moe_one_token_test");
}

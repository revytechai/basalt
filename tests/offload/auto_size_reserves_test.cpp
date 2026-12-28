// tests/offload/auto_size_reserves_test.cpp - --vram-reserve-mib and --ram-reserve-mib in the program's start sizing (models/qwen4a3b/auto_size.hpp, op_options.hpp): no device, a
// small pack written to disk and read back, the real plan_memory as the probe.
//   * a reserve given is used as it is; an unset one is the model's own, lowered to 300 MiB only where the smallest plan does not fit otherwise;
//   * the refusals name the flag that would help, and the RAM refusal comes before the card's;
//   * the edges: a plan that needs exactly what the card or the RAM has fits, one byte less does not;
//   * reserves_of(request): what the factory reads from the request and from the program's RAM reserve.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/model/op_registry.hpp"
#include "basalt/models/qwen4a3b/auto_size.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "basalt/platform/memory.hpp"
#include <algorithm>

#include "model_pack.hpp"
#include "nvfp4_blobs.hpp"

using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace off = basalt::offload;
namespace q4 = basalt::models::qwen4a3b;
using namespace tiny;

namespace {

constexpr uint64_t kBig = 64ull << 30, kMiB = 1ull << 20;

Capabilities card_of(uint64_t bytes) {
    Capabilities c;
    c.total_bytes = c.free_bytes = bytes;
    c.free_source = FreeBytesSource::Budget;
    return c;
}

/// What the tiny pack costs at the program's own start, and at the smallest plan the sizing falls back to.
struct Costs {
    q4::VulkanOptions own;
    q4::MemoryReport own_mem, floor_mem;
};

Costs costs_of(const off::Pack& pack) {
    Costs c;
    std::string err;
    c.own = q4::start_options(0, 0, E);
    CHECK(q4::plan_memory(pack, c.own, c.own_mem, err));
    q4::VulkanOptions floor_o = c.own;
    floor_o.expert_card_slots = 0;
    floor_o.max_cells = off::min_context_cells(modelpack::kProfile);
    uint64_t widest = 0;
    for (uint64_t b : c.own_mem.layer_sizes) widest = std::max(widest, b);
    floor_o.layer_budget_bytes = (uint64_t) c.own.ring_slots * widest;
    CHECK(q4::plan_memory(pack, floor_o, c.floor_mem, err));
    return c;
}

// a reserve given is the one used: 0 leaves the whole card, a larger one takes more of it
void given_reserve_is_used(const off::Pack& pack, const Costs& c) {
    const uint64_t model_reserve = q4::sizing_reserve_bytes();
    const Capabilities exact = card_of(c.own_mem.device_total());
    const q4::Sizing zero = q4::start_sizing(pack, exact, kBig, c.own, {}, E, {0, true, 2048});
    CHECK_MSG(zero.ok && !zero.narrowed, "--vram-reserve-mib 0 on a card that holds the model exactly: %s", zero.ok ? zero.line.c_str() : zero.err.c_str());
    const q4::Sizing unset = q4::start_sizing(pack, exact, kBig, c.own, {}, E, {0, false, 2048});
    CHECK_MSG(!unset.ok || unset.narrowed, "an unset reserve is the model's own (%llu MiB), so the same card is short", (unsigned long long) (model_reserve / kMiB));
    const Capabilities roomy = card_of(model_reserve + c.own_mem.device_total());
    CHECK(q4::start_sizing(pack, roomy, kBig, c.own, {}, E, {0, false, 2048}).ok);
    const q4::Sizing big = q4::start_sizing(pack, roomy, kBig, c.own, {}, E, {(int) (model_reserve / kMiB) + 4096, true, 2048});
    CHECK_MSG(!big.ok || big.narrowed, "a reserve of 4 GiB more than the model's own narrows the plan on the same card");
}

// the smallest plan does not fit beside the model's reserve: unset, the reserve is lowered to 300 MiB; given, it stands and the refusal names the flag
void small_card_lowers_the_reserve(const off::Pack& pack, const Costs& c) {
    const uint64_t model_reserve = q4::sizing_reserve_bytes();
    const Capabilities small = card_of(c.floor_mem.device_total() + 400 * kMiB);   // 400 MiB over the least plan: the 300 fits, the 544 does not
    const q4::Sizing lowered = q4::start_sizing(pack, small, kBig, c.own, {}, E, {0, false, 2048});
    CHECK_MSG(lowered.ok && lowered.line.find("300 MiB") != std::string::npos, "a small card, no flag: %s", lowered.ok ? lowered.line.c_str() : lowered.err.c_str());
    const q4::Sizing given = q4::start_sizing(pack, small, kBig, c.own, {}, E, {(int) (model_reserve / kMiB), true, 2048});
    CHECK(!given.ok && given.err.find("--vram-reserve-mib") != std::string::npos);
    std::printf("the model's own reserve given on a small card: %s\n", given.err.c_str());
    const q4::Sizing unset_ok = q4::start_sizing(pack, card_of(c.floor_mem.device_total() + 200 * kMiB), kBig, c.own, {}, E, {0, false, 2048});
    CHECK_MSG(!unset_ok.ok && unset_ok.err.find("--vram-reserve-mib") != std::string::npos, "short even with the 300 MiB reserve: the refusal names the flag");
}

/// What the experts, the server's caches and the hand-off's host buffers take in RAM, as the sizing counts it (auto_size.cpp, check_ram).
uint64_t ram_need(const Costs& c) {
    return c.own_mem.experts_ram + c.own_mem.ple_table + q4::kSizingCacheBlocks * c.own_mem.checkpoint_block + (uint64_t) std::min(c.own.max_cells, 8192) * q4::kSizingKvBytesFp16 + c.own_mem.handoff_host;
}

// --ram-reserve-mib: the RAM left to the system comes off what the experts and the caches may take; the RAM refusal comes before the card's
void ram_reserve_is_used(const off::Pack& pack, const Costs& c) {
    const uint64_t need = ram_need(c);
    const Capabilities big = card_of(kBig);
    const uint64_t host = need + 10 * kMiB;
    CHECK(q4::start_sizing(pack, big, host, c.own, {}, E, {0, false, 0}).ok);
    const q4::Sizing refused = q4::start_sizing(pack, big, host, c.own, {}, E, {0, false, 2048});
    CHECK_MSG(!refused.ok && refused.err.find("--ram-reserve-mib") != std::string::npos, "%s", refused.ok ? "RAM taken" : refused.err.c_str());
    std::printf("--ram-reserve-mib 2048 with too little RAM: %s\n", refused.err.c_str());
    CHECK(q4::start_sizing(pack, big, need + 2048 * kMiB + 10 * kMiB, c.own, {}, E, {0, false, 2048}).ok);
    // both short: the card cannot hold even the smallest plan and the RAM cannot hold the experts: the RAM is said first
    const q4::Sizing both = q4::start_sizing(pack, card_of(1 * kMiB), host, c.own, {}, E, {0, false, 2048});
    CHECK_MSG(!both.ok && both.err.find("RAM cannot hold") != std::string::npos && !both.smallest_plan, "both short: %s", both.ok ? "taken" : both.err.c_str());
}

// the edges: what the plan needs of the card or the RAM, to the byte
void edges(const off::Pack& pack, const Costs& c) {
    constexpr int kReserveMib = 100;
    const uint64_t reserve = (uint64_t) kReserveMib * kMiB;
    const q4::Reserves given{kReserveMib, true, 0};
    // the card: the whole plan needs exactly the budget, then one byte less
    const q4::Sizing full = q4::start_sizing(pack, card_of(reserve + c.own_mem.device_total()), kBig, c.own, {}, E, given);
    CHECK_MSG(full.ok && !full.narrowed, "a card with exactly what the whole plan needs: %s", full.ok ? full.line.c_str() : full.err.c_str());
    const q4::Sizing less = q4::start_sizing(pack, card_of(reserve + c.own_mem.device_total() - 1), kBig, c.own, {}, E, given);
    CHECK_MSG(less.ok && less.narrowed, "one byte less than the whole plan needs narrows it: %s", less.ok ? less.line.c_str() : less.err.c_str());
    // the card: the smallest plan needs exactly the budget, then one byte less
    const q4::Sizing floor = q4::start_sizing(pack, card_of(reserve + c.floor_mem.device_total()), kBig, c.own, {}, E, given);
    CHECK_MSG(floor.ok, "a card with exactly what the smallest plan needs: %s", floor.ok ? floor.line.c_str() : floor.err.c_str());
    const q4::Sizing under = q4::start_sizing(pack, card_of(reserve + c.floor_mem.device_total() - 1), kBig, c.own, {}, E, given);
    CHECK_MSG(!under.ok && under.smallest_plan, "one byte less than the smallest plan needs is a refusal: %s", under.ok ? "taken" : under.err.c_str());
    // the RAM: the experts and the caches need exactly what is left after the reserve, then one byte less
    constexpr int kRamMib = 64;
    const uint64_t host = ram_need(c) + (uint64_t) kRamMib * kMiB;
    const q4::Reserves ram{0, false, kRamMib};
    CHECK_MSG(q4::start_sizing(pack, card_of(kBig), host, c.own, {}, E, ram).ok, "RAM with exactly what the experts and the caches need");
    // one byte less: the context the user did not set is lowered, not refused
    const q4::Sizing short_ram = q4::start_sizing(pack, card_of(kBig), host - 1, c.own, {}, E, ram);
    CHECK_MSG(short_ram.ok && short_ram.opt.max_cells < c.own.max_cells, "one byte less RAM lowers the context: %s", short_ram.ok ? short_ram.line.c_str() : short_ram.err.c_str());
    // a context the user gave stands: one byte less RAM is a refusal naming the flag
    const q4::Sizing asked = q4::start_sizing(pack, card_of(kBig), host - 1, c.own, {.max_context = true}, E, ram);
    CHECK_MSG(!asked.ok && asked.err.find("--ram-reserve-mib") != std::string::npos, "%s", asked.ok ? "taken" : asked.err.c_str());
}

// several requests at once (--max-running) on a card that carries three: never fewer in silence, the refusal says how many fit; where not even one does, it does not blame their number
void requests_that_fit(const off::Pack& pack, const Costs& c) {
    const q4::Reserves none{0, true, 0};
    const auto asked = [&](int n) {
        q4::VulkanOptions o = c.own;
        o.sequences = n;
        return o;
    };
    const auto least = [&](int n) {   // of the card, with the context the user gave and every expert on the host but the ring's
        q4::VulkanOptions o = asked(n);
        o.expert_card_slots = 0;
        uint64_t widest = 0;
        for (uint64_t b : c.own_mem.layer_sizes) widest = std::max(widest, b);
        o.layer_budget_bytes = (uint64_t) o.ring_slots * widest;
        q4::MemoryReport m;
        std::string err;
        CHECK(q4::plan_memory(pack, o, m, err));
        return m.device_total();
    };
    const auto start = [&](uint64_t card, int n) { return q4::start_sizing(pack, card_of(card), kBig, asked(n), {true, false}, E, none); };
    const uint64_t card = least(3);
    CHECK_MSG(least(4) > card && card > least(2), "a request more takes more of the card");
    const q4::Sizing three = start(card, 3), four = start(card, 4), eight = start(card, 8), no_room = start(1 * kMiB, 4);
    CHECK_MSG(three.ok && three.opt.sequences == 3 && three.opt.max_cells == c.own.max_cells, "three on a card for three: %s", three.err.c_str());
    for (const auto& [s, n] : {std::pair{&four, "4"}, std::pair{&eight, "8"}})
        CHECK_MSG(!s->ok && s->err.find(std::string("--max-running ") + n + " does not fit") != std::string::npos && s->err.find("--max-running 3 fits") != std::string::npos, "%s on a card for three: %s", n,
                  s->ok ? "taken" : s->err.c_str());
    CHECK_MSG(!no_room.ok && no_room.err.find("--max-running") == std::string::npos, "a card with no room for one request: %s", no_room.err.c_str());
    std::printf("%s\n", four.err.c_str());
}

// what the factory reads from the request and from the program's RAM reserve
void reserves_of_request() {
    basalt::model::OpModelRequest req;
    req.vram_reserve_mib = 123;
    req.vram_reserve_given = true;
    const uint64_t before = basalt::platform::ram_reserve();
    basalt::platform::set_ram_reserve(777 * kMiB);
    const q4::Reserves given = q4::reserves_of(req);
    CHECK_MSG(given.vram_mib == 123 && given.vram_given && given.ram_mib == 777, "reserves_of: %d %d %lld", given.vram_mib, (int) given.vram_given, (long long) given.ram_mib);
    req.vram_reserve_given = false;
    basalt::platform::set_ram_reserve(3000 * kMiB);
    const q4::Reserves unset = q4::reserves_of(req);
    CHECK_MSG(!unset.vram_given && unset.ram_mib == 3000, "reserves_of, flag not given: %d %lld", (int) unset.vram_given, (long long) unset.ram_mib);
    basalt::platform::set_ram_reserve(before);
}

}  // namespace

int main() {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, f, err, 0.0f)) {
        std::printf("FAIL native_fmt: %s\n", err.c_str());
        return 1;
    }
    Weights w = make_weights([&](uint32_t seed) { return nvfp4::make_blob(f, seed); }, true);
    synth::TempDir dir;
    const std::string path = modelpack::write_model(dir.path, w, f, modelpack::Faults{}, "model.basalt");
    off::Pack pack;
    CHECK_MSG(off::read_pack(path, modelpack::kProfile, pack, err), "the pack on disk: %s", err.c_str());
    const Costs c = costs_of(pack);
    given_reserve_is_used(pack, c);
    small_card_lowers_the_reserve(pack, c);
    ram_reserve_is_used(pack, c);
    edges(pack, c);
    requests_that_fit(pack, c);
    reserves_of_request();
    return finish("auto_size_reserves_test");
}

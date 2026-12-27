// src/models/qwen4a3b/auto_size.cpp - see include/basalt/models/qwen4a3b/auto_size.hpp.
#include "basalt/models/qwen4a3b/auto_size.hpp"

#include "basalt/models/vram_reserve.hpp"

#include <algorithm>
#include <cstdio>

namespace basalt::models::qwen4a3b {

namespace {

constexpr uint64_t kMiB = 1ull << 20, kKiB = 1ull << 10;

std::string gib(uint64_t b) {
    char s[48];
    if (b >= (1ull << 30) / 10) std::snprintf(s, sizeof s, "%.2f GiB", (double) b / (1024.0 * 1024.0 * 1024.0));
    else std::snprintf(s, sizeof s, "%.1f MiB", (double) b / (double) kMiB);
    return s;
}

// the largest v in [lo, hi] for which `ok(v)` holds, given that ok(lo) does (ok is monotone: a larger value costs more)
template <class F> int64_t largest(int64_t lo, int64_t hi, F ok) {
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (ok(mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

}  // namespace

uint64_t sizing_reserve_bytes() { return (uint64_t) kQwen4A3bReserve.mib * kMiB; }

SizingBudget sizing_budget(const backend::Capabilities& c, uint64_t host_available, uint64_t reserve_bytes, uint64_t ram_reserve_bytes) {
    SizingBudget b;
    b.host_bytes = host_available;
    b.host_margin = ram_reserve_bytes;
    b.reserve_bytes = reserve_bytes;
    b.unified = c.unified_memory;
    b.binding_bytes = backend::binding_limit(c).bytes;
    const uint64_t margin = c.total_bytes / 100 * kSizingNoBudgetMarginPercent;
    uint64_t have = 0;
    if (c.free_source == backend::FreeBytesSource::Budget) {
        have = c.free_bytes;
        b.known = true;
        b.basis = "the driver's budget " + gib(c.free_bytes) + " free, less the reserve of " + gib(reserve_bytes);
        have = have > reserve_bytes ? have - reserve_bytes : 0;
    } else if (c.free_source == backend::FreeBytesSource::OwnAllocations || c.total_bytes != 0) {
        const uint64_t free_now = c.free_source == backend::FreeBytesSource::OwnAllocations ? c.free_bytes : c.total_bytes;
        b.known = true;
        b.basis = "the heap " + gib(c.total_bytes) + " (" + gib(free_now) + " not taken by this process; " +
                  (c.budget_ignored ? "the driver's memory budget contradicts itself and is ignored" : "no memory budget from the driver") + "), less the reserve of " + gib(reserve_bytes) +
                  " and a margin of " + std::to_string(kSizingNoBudgetMarginPercent) + "% of the heap (" + gib(margin) + ")";
        const uint64_t less = reserve_bytes + margin;
        have = free_now > less ? free_now - less : 0;
    } else {
        b.basis = "the device reports neither free memory nor a heap size";
    }
    b.device_bytes = have;
    return b;
}

namespace {

// what one sizing works on: the inputs, the probe's costing of the plan asked for, the RAM the experts and caches need, and the card's share
struct Sizer {
    const SizeProbe& probe;
    const SizingBudget& budget;
    const VulkanOptions& asked;
    int n_expert;
    bool experts_given, context_given;
    MemoryReport full;
    uint64_t cache_ram = 0, ram_need = 0, ram_avail = 0;
    uint64_t dev = 0;     // what the model may take of the card, after the shared pool
    std::string pool;     // words, when the shared pool is what limits it
    uint64_t ring_floor = 0;

    Sizer(const SizeProbe& p, const SizingBudget& b, const VulkanOptions& a, int n, bool eg, bool cg) : probe(p), budget(b), asked(a), n_expert(n), experts_given(eg), context_given(cg) {}
    bool cost(const VulkanOptions& o, MemoryReport& m) const {
        std::string e;
        return probe(o, m, e) && m.device_total() <= dev;
    }
};

// the device reports no memory: the placement asked for stands
Sizing kept_as_asked(const Sizer& z) {
    Sizing r;
    r.ok = true;
    r.opt = z.asked;
    r.mem = z.full;
    r.line = "sizing: " + z.budget.basis + "; the placement asked for is kept (" + std::to_string(z.asked.expert_card_slots) + " experts a layer on the card, " + std::to_string(z.asked.max_cells) +
             " positions), prompt chunks of " + std::to_string(z.asked.prefill_chunk) + " rows, card plan " + gib(z.full.device_total());
    return r;
}

// the host: every expert is in RAM whatever sits on the card, and the server's caches beside them (SessionRuntime::reserve_checkpoints, the conversation cache) are counted in host RAM
// from the start: ten checkpoint blocks, one for a save in flight and the staging block, one outgoing conversation (a block and its cells, at most the default 8192 positions: the cache
// gives way before it takes more). On a unified device it is the card's pool too. A non-empty return is the refusal.
std::string check_ram(Sizer& z) {
    const SizingBudget& budget = z.budget;
    z.cache_ram = kSizingCacheBlocks * z.full.checkpoint_block + (uint64_t) std::min(z.asked.max_cells, 8192) * (z.asked.kv_int8 ? kSizingKvBytesInt8 : kSizingKvBytesFp16);
    z.ram_need = z.full.experts_ram + z.full.ple_table + z.cache_ram;
    z.ram_avail = budget.host_bytes > budget.host_margin ? budget.host_bytes - budget.host_margin : 0;
    if (budget.host_bytes != 0 && z.ram_need > z.ram_avail)
        return "RAM cannot hold the experts: this pack's experts and the server's caches take " + gib(z.ram_need) + " in RAM (experts " + gib(z.full.experts_ram + z.full.ple_table) + ", caches " + gib(z.cache_ram) + ") and " + gib(budget.host_bytes) + " is available, less " + gib(budget.host_margin) +
               " left to the system (" + gib(z.ram_need > z.ram_avail ? z.ram_need - z.ram_avail : 0) + " short); --ram-reserve-mib sets what is left to the system (" + std::to_string(budget.host_margin >> 20) + " MiB now), or close other programs that use memory";
    z.dev = budget.device_bytes;
    if (budget.unified && budget.host_bytes != 0) {   // one pool: what the experts take in RAM is not there for the card
        const uint64_t shared = z.ram_avail - z.ram_need;
        if (shared < z.dev) { z.dev = shared; z.pool = ", the memory shared with the host (" + gib(z.ram_avail) + " free less the experts' and the caches' " + gib(z.ram_need) + " in RAM)"; }
    }
    return {};
}

// the smallest plan the card cannot hold: what it needs, part by part, and what is short
std::string smallest_plan_error(const Sizer& z, const MemoryReport& lm, int cells) {
    return "the card cannot hold even the smallest plan: it needs " + gib(lm.device_total()) + " (embedding " + gib(lm.embedding) + ", head " + gib(lm.head) + ", final mixer " +
           gib(lm.output_mixer) + ", a ring of " + std::to_string(lm.ring_slots) + " layer slots " + gib(lm.ring) + ", " + std::to_string(cells) + " positions " + gib(lm.kv) +
           ", scratch " + gib(lm.scratch) + ") and the model may take " + gib(z.dev) + " (" + z.budget.basis + z.pool + "): " + gib(lm.device_total() - z.dev) + " short; to make room: --vram-reserve-mib (" + std::to_string(z.budget.reserve_bytes >> 20) + " MiB now; a smaller value leaves the model more of the card), a shorter --max-context, --kv int8, close other programs that use the card's memory, or choose another device with --device (--list-backends lists them)";
}

// the user's setting is what does not fit: say what would
std::string settings_error(const Sizer& z, const VulkanOptions& floor_o, const MemoryReport& fm) {
    std::string msg = "the settings asked for need " + gib(fm.device_total()) + " on the card and the model may take " + gib(z.dev) + " (" + z.budget.basis + z.pool + ")";
    if (z.experts_given) {
        VulkanOptions t = floor_o;
        const int64_t fit = largest(0, z.asked.expert_card_slots, [&](int64_t s) { MemoryReport m; t.expert_card_slots = (int) s; return s == 0 || z.cost(t, m); });
        msg += "; with this context at most " + std::to_string(fit) + " experts a layer fit (--expert-cache " + std::to_string(fit) + ")";
        if (fit == 0) msg += ", which is none: leave --expert-cache unset";
    }
    if (z.context_given) {
        VulkanOptions t = floor_o;
        const int64_t step = 4;
        const int64_t fit = largest(0, z.asked.max_cells / step, [&](int64_t c) { MemoryReport m; t.max_cells = (int) (c * step); return c == 0 || z.cost(t, m); }) * step;
        msg += "; with this expert cache at most " + std::to_string(fit) + " positions fit (--max-context " + std::to_string(fit) + ")";
    }
    return msg;
}

// the floor does not fit: is it the user's setting, or is the card too small for any plan? Always a refusal; `why` is a probe's own.
// `card_too_small` is set from the figures, not from the text: the smallest plan itself is over what the card may give.
std::string floor_error(const Sizer& z, const VulkanOptions& floor_o, const MemoryReport& fm, bool& card_too_small) {
    VulkanOptions least = floor_o;
    least.expert_card_slots = 0;
    least.max_cells = std::min(z.asked.max_cells, kSizingMinCells);
    MemoryReport lm;
    std::string why;
    card_too_small = false;
    if (!z.probe(least, lm, why)) return why;
    if (lm.device_total() > z.dev) {
        card_too_small = true;
        return smallest_plan_error(z, lm, least.max_cells);
    }
    return settings_error(z, floor_o, fm);
}

// 1. the context, up to what was asked
void grow_context(const Sizer& z, VulkanOptions& o) {
    if (z.context_given || z.asked.max_cells <= o.max_cells) return;
    const int64_t lo = o.max_cells / 4, hi = z.asked.max_cells / 4;   // in units of 4 positions, as the cache is paged
    VulkanOptions t = o;
    const int64_t best = largest(lo, hi, [&](int64_t u) {
        MemoryReport m;
        t.max_cells = (int) (u * 4);
        return z.cost(t, m);
    });
    o.max_cells = (int) (best * 4);
}

// 2. the layers: all resident when they fit, else the most the budget holds beside a ring
void grow_layers(const Sizer& z, VulkanOptions& o) {
    VulkanOptions t = o;
    t.layer_budget_bytes = 0;
    MemoryReport m;
    if (z.cost(t, m)) {
        o.layer_budget_bytes = 0;
        return;
    }
    VulkanOptions u = o;
    const int64_t best = largest((int64_t) (z.ring_floor / kKiB), (int64_t) (z.full.layer_bundles / kKiB), [&](int64_t kib) {
        MemoryReport mm;
        u.layer_budget_bytes = (uint64_t) kib * kKiB;
        return z.cost(u, mm);
    });
    o.layer_budget_bytes = std::max<uint64_t>(z.ring_floor, (uint64_t) best * kKiB);
}

// 3. the experts, up to what was asked (all of them when nothing was)
void grow_experts(const Sizer& z, VulkanOptions& o) {
    if (z.experts_given || z.asked.expert_card_slots <= 0) return;
    VulkanOptions t = o;
    const int64_t best = largest(0, z.asked.expert_card_slots, [&](int64_t s) {
        MemoryReport m;
        t.expert_card_slots = (int) s;
        return z.cost(t, m);
    });
    o.expert_card_slots = (int) best;
}

// why the prompt's chunk cannot have `rows` rows beside the rest of the plan; empty: it can
std::string chunk_refusal(const Sizer& z, const VulkanOptions& o, int rows) {
    VulkanOptions t = o;
    t.prefill_chunk = rows;
    MemoryReport m;
    std::string why;
    if (!z.probe(t, m, why)) return why;
    const std::string need = std::to_string(rows) + " rows need ";
    if (z.budget.binding_bytes != 0 && m.chunk_buffer > z.budget.binding_bytes) return need + "a buffer of " + gib(m.chunk_buffer) + ", above the " + gib(z.budget.binding_bytes) + " one binding holds";
    const uint64_t card = m.device_total() + (z.budget.unified ? m.handoff_host : 0);
    if (card > z.dev) return need + gib(card - z.dev) + " more than the card has left";
    if (!z.budget.unified && z.budget.host_bytes != 0 && z.ram_need + m.handoff_host > z.ram_avail) return need + gib(m.handoff_host) + " of RAM, more than is left";
    return {};
}

// 4. the prompt's chunk, out of what the others leave: doubled while it fits, up to `most`. Returns why it stopped below that
std::string grow_chunk(const Sizer& z, VulkanOptions& o, int most) {
    while (o.prefill_chunk < most) {
        const int next = std::min(o.prefill_chunk * 2, most);
        if (const std::string why = chunk_refusal(z, o, next); !why.empty()) return "cut from the " + std::to_string(most) + " asked: " + why;
        o.prefill_chunk = next;
    }
    return {};
}

// the one line the start prints
std::string sizing_line(const Sizer& z, const VulkanOptions& o, const MemoryReport& fin, const std::string& chunk_stop) {
    const int n_layers = (int) z.full.layer_sizes.size();
    return "sizing: the model may take " + gib(z.dev) + " of the card (" + z.budget.basis + z.pool + "); RAM " + (z.budget.host_bytes != 0 ? gib(z.budget.host_bytes) : std::string("unknown")) +
           " free, the experts and caches take " + gib(z.ram_need) + " -> " + std::to_string(o.expert_card_slots) + " of " + std::to_string(z.n_expert) + " experts a layer on the card" +
           (z.experts_given ? " (asked)" : "") + ", " + std::to_string(fin.resident_layers) + " of " + std::to_string(n_layers) + " layers resident" +
           (fin.ring_slots > 0 && fin.resident_layers < n_layers ? ", the rest through a ring of " + std::to_string(fin.ring_slots) + (fin.ring_slots == 1 ? " slot" : " slots") : std::string()) + ", " +
           std::to_string(o.max_cells) + " positions" + (z.context_given ? " (asked)" : "") + " of " + (o.kv_int8 ? "int8" : "fp16") + " KV, prompt chunks of " + std::to_string(o.prefill_chunk) + " rows" + (chunk_stop.empty() ? "" : " (" + chunk_stop + ")") + "; card plan " + gib(fin.device_total());
}

// the smallest plan: the context at its floor, the layers through a ring of the least size, no expert on the card; what the user set stays as set
VulkanOptions floor_options(Sizer& z) {
    VulkanOptions floor_o = z.asked;
    if (!z.context_given) floor_o.max_cells = std::min(z.asked.max_cells, kSizingMinCells);
    if (!z.experts_given) floor_o.expert_card_slots = 0;
    uint64_t widest = 0;
    for (uint64_t s : z.full.layer_sizes) widest = std::max(widest, s);
    z.ring_floor = (uint64_t) std::max(z.asked.ring_slots, 1) * widest;
    floor_o.layer_budget_bytes = z.ring_floor;
    return floor_o;
}

}  // namespace

Sizing choose_sizing(const SizeProbe& probe, const SizingBudget& budget, const VulkanOptions& asked, int n_expert, bool experts_given, bool context_given) {
    Sizing r;
    VulkanOptions first = asked;   // everything else is sized beside the smallest chunk
    first.prefill_chunk = std::min(asked.prefill_chunk, kSizingMinChunk);
    Sizer z(probe, budget, first, n_expert, experts_given, context_given);
    std::string why;
    if (!probe(first, z.full, why)) { r.err = why; return r; }
    if (!budget.known) {
        r = kept_as_asked(z);
        if (first.prefill_chunk < asked.prefill_chunk) r.line += "; the prompt chunk is cut from the " + std::to_string(asked.prefill_chunk) + " rows asked: with no figure of the memory it is not raised";
        return r;
    }
    if (r.err = check_ram(z); !r.err.empty()) return r;

    VulkanOptions floor_o = floor_options(z);
    MemoryReport fm;
    if (!probe(floor_o, fm, why)) { r.err = why; return r; }
    if (fm.device_total() > z.dev) {
        r.err = floor_error(z, floor_o, fm, r.smallest_plan);
        return r;
    }

    VulkanOptions o = floor_o;
    grow_context(z, o);
    grow_layers(z, o);
    grow_experts(z, o);
    const std::string chunk_stop = grow_chunk(z, o, asked.prefill_chunk);
    MemoryReport fin;
    if (!probe(o, fin, why)) { r.err = why; return r; }
    if (fin.device_total() > z.dev) { r.err = "sizing: the chosen plan needs " + gib(fin.device_total()) + ", above the " + gib(z.dev) + " the model may take"; return r; }

    r.ok = true;
    r.opt = o;
    r.mem = fin;
    r.narrowed = o.expert_card_slots < asked.expert_card_slots || o.max_cells < asked.max_cells || fin.resident_layers < (int) z.full.layer_sizes.size();
    r.line = sizing_line(z, o, fin, chunk_stop);
    return r;
}

}  // namespace basalt::models::qwen4a3b

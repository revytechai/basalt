// tests/offload/auto_size_test.cpp - the placement the program chooses when the user sets none (models/qwen4a3b/auto_size.hpp), over a probe that costs a Qwen4-35B-A3B-sized model
// in bytes (40 layers, 256 experts, 18 GiB of experts), no device and no pack:
//   * a card of 8, 12, 16 and 24 GB: the plan fits the card's budget, no more expert would, the layers are all resident where the card can hold them, and a bigger card never gets less;
//   * a unified device with room (the GB10): every expert on the card, every layer resident, the context asked, nothing narrowed;
//   * a card with no room for the smallest plan, and RAM that cannot hold the experts: refused with the numbers;
//   * a setting the user gave stands (--expert-cache), or is refused naming the setting that would fit;
//   * a device with no free figure keeps what was asked; the budget from the driver's figure and from a bare heap size.
//   * the rows of a verify window the program chooses when the user gives no --spec: the user's, and the start's own where the device and the memory allow it.
#include "basalt/models/qwen4a3b/auto_size.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "basalt/offload/layer_ring.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace basalt;
namespace q4 = basalt::models::qwen4a3b;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define CHECK_MSG(c, ...)                                                    \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); \
            std::fprintf(stderr, __VA_ARGS__);                               \
            std::fprintf(stderr, "\n");                                      \
            ++g_fail;                                                        \
        }                                                                     \
    } while (0)

namespace {

constexpr uint64_t kGiB = 1ull << 30, kMiB = 1ull << 20;
constexpr int kLayers = 40, kExperts = 256;
constexpr uint64_t kSlotBytes = 1'770'000;                 // one expert's blob (NVFP4, 2048 x 512 x 3 with its scales), rounded to 256
constexpr uint64_t kEmbed = 580 * kMiB, kHead = 510 * kMiB, kMixer = 100 * kMiB, kScratch = 300 * kMiB;
constexpr uint64_t kChunkRow = kMiB, kChunkRowHost = 80 * 1024, kChunkRowBuffer = 545 * 1024;   // of a row of the prompt chunk: on the card, in RAM, and in its largest buffer
constexpr uint64_t kKvPerCell = 20 * 1024, kStateFixed = 300 * kMiB;
constexpr uint64_t kCheckpointBlock = 66'200'000;   // one checkpoint of the running state (DW: 66.2 MB)
constexpr uint64_t kExpertsRam = (uint64_t) kLayers * kExperts * kSlotBytes;

// the RAM the server's caches take at `cells` positions, as the sizing counts it: its checkpoint blocks and the conversation's cells
uint64_t caches_at(int cells) {
    return q4::kSizingCacheBlocks * kCheckpointBlock + (uint64_t) std::min(cells, 8192) * q4::kSizingKvBytesFp16;
}

uint64_t layer_bytes(int l) { return (60 + (l % 3)) * kMiB; }

bool probe(const q4::VulkanOptions& o, q4::MemoryReport& m, std::string& why) {
    if (o.max_cells < 4) { why = "cells"; return false; }
    q4::MemoryReport r;
    for (int l = 0; l < kLayers; ++l) r.layer_sizes.push_back(layer_bytes(l));
    for (uint64_t s : r.layer_sizes) r.layer_bundles += s;
    offload::LayerRingOptions ro;
    ro.slots = o.ring_slots;
    ro.budget_bytes = o.layer_budget_bytes;
    ro.direct = offload::RingDirect::Off;
    offload::LayerRingPlan plan;
    const backend::Outcome out = offload::plan_layer_ring(r.layer_sizes, ro, 0, plan);
    if (!out.ok) { why = out.why; return false; }
    r.embedding = kEmbed;
    r.head = kHead;
    r.output_mixer = kMixer;
    r.resident_layers = plan.resident;
    r.ring_slots = plan.slots;
    r.layers_resident = plan.resident_bytes;
    r.ring = plan.ring_bytes;
    r.experts_card = (uint64_t) o.expert_card_slots * kLayers * kSlotBytes;
    r.kv = (uint64_t) o.max_cells * (o.kv_int8 ? kKvPerCell / 2 : kKvPerCell) + kStateFixed;   // int8 codes are half the halves (and a scale a 64)
    r.scratch = kScratch + (uint64_t) o.prefill_chunk * kChunkRow;
    r.handoff_host = (uint64_t) o.prefill_chunk * kChunkRowHost;
    r.chunk_buffer = (uint64_t) o.prefill_chunk * kChunkRowBuffer;
    r.experts_ram = kExpertsRam;
    r.checkpoint_block = kCheckpointBlock;   // one checkpoint of the running state (DW: 66.2 MB)
    m = r;
    return true;
}

q4::VulkanOptions asked_options() {
    q4::VulkanOptions o;
    o.expert_card_slots = kExperts;
    o.max_cells = 8192;
    return o;
}

backend::Capabilities card(uint64_t heap, bool unified = false, backend::FreeBytesSource src = backend::FreeBytesSource::Budget) {
    backend::Capabilities c;
    c.total_bytes = heap;
    c.free_bytes = heap;
    c.free_source = src;
    c.unified_memory = unified;
    return c;
}

q4::Sizing size_for(const backend::Capabilities& c, uint64_t host_free, bool experts_given = false, int slots = 0, bool context_given = false, int cells = 0, bool kv_int8 = false) {
    q4::VulkanOptions asked = asked_options();
    asked.kv_int8 = kv_int8;
    if (experts_given) asked.expert_card_slots = slots;
    if (context_given) asked.max_cells = cells;
    const q4::SizingBudget b = q4::sizing_budget(c, host_free, q4::sizing_reserve_bytes());
    return q4::choose_sizing(probe, b, asked, kExperts, experts_given, context_given, offload::kQwen4A3b);
}

// no more expert fits: the plan with one more expert a layer is over the budget (or every expert is on the card)
bool maximal(const q4::Sizing& s, uint64_t budget) {
    if (s.opt.expert_card_slots >= kExperts) return true;
    q4::VulkanOptions o = s.opt;
    ++o.expert_card_slots;
    q4::MemoryReport m;
    std::string why;
    return !probe(o, m, why) || m.device_total() > budget;
}

}  // namespace

static const uint64_t host = 96 * kGiB;

// a card of 8, 12, 16 and 24 GB: the plan fits the budget, no more expert would, a bigger card never gets fewer experts
static void test_cards() {
    int last_slots = -1;
    for (const uint64_t gb : {8ull, 12ull, 16ull, 24ull}) {
        const backend::Capabilities c = card(gb * kGiB);
        const q4::SizingBudget b = q4::sizing_budget(c, host, q4::sizing_reserve_bytes());
        // the placement the program had before: every expert on the card, whatever the card is
        q4::MemoryReport legacy;
        std::string why;
        CHECK(probe(asked_options(), legacy, why));
        const q4::Sizing s = size_for(c, host);
        CHECK_MSG(s.ok, "%llu GB: %s", (unsigned long long) gb, s.err.c_str());
        if (!s.ok) continue;
        std::printf("%2llu GB card: %s\n", (unsigned long long) gb, s.line.c_str());
        CHECK_MSG(s.mem.device_total() <= b.device_bytes, "%llu GB: plan %llu B over the budget %llu B", (unsigned long long) gb, (unsigned long long) s.mem.device_total(), (unsigned long long) b.device_bytes);
        CHECK(maximal(s, b.device_bytes));
        CHECK(s.opt.expert_card_slots >= last_slots);   // a bigger card never gets fewer experts
        last_slots = s.opt.expert_card_slots;
        if (gb < 24) CHECK(legacy.device_total() > b.device_bytes && s.narrowed && s.opt.expert_card_slots < kExperts);   // the old placement does not fit these cards
        else CHECK(s.opt.expert_card_slots == kExperts && !s.narrowed);                                                 // 24 GB holds all of it
        if (gb >= 12) CHECK(s.mem.resident_layers == kLayers);                                                         // the dense layers all resident wherever the experts get room
        CHECK(s.opt.max_cells == 8192);                                                                                 // the context is spent first
        CHECK(s.line.find("sizing:") == 0 && s.line.find("experts a layer on the card") != std::string::npos);
    }
}

// a unified device with room: the GB10's outcome stays the one it had
static void test_unified_room() {
    const q4::Sizing s = size_for(card(120 * kGiB, true), 100 * kGiB);
    CHECK_MSG(s.ok, "%s", s.err.c_str());
    CHECK(s.ok && s.opt.expert_card_slots == kExperts && s.opt.max_cells == 8192 && s.opt.layer_budget_bytes == 0 && !s.narrowed && s.mem.resident_layers == kLayers);
    std::printf("unified: %s\n", s.line.c_str());
}

// a unified device draws the card's plan and the experts' RAM from one pool
static void test_unified_shared() {
    const q4::Sizing s = size_for(card(120 * kGiB, true), 30 * kGiB);
    CHECK_MSG(s.ok, "%s", s.err.c_str());
    CHECK(s.ok && s.narrowed && s.opt.expert_card_slots < kExperts && s.line.find("shared with the host") != std::string::npos);
}

// small cards lower the context and the resident layers before refusing
static void test_small_cards() {
    const q4::Sizing s = size_for(card(2 * kGiB + 512 * kMiB), host);
    CHECK_MSG(s.ok, "%s", s.err.c_str());
    std::printf(" 2.5 GB card: %s\n", s.ok ? s.line.c_str() : s.err.c_str());
    CHECK(s.ok && s.opt.expert_card_slots == 0 && s.mem.resident_layers < kLayers && s.opt.max_cells < 8192 && s.opt.max_cells >= offload::min_context_cells(offload::kQwen4A3b));
}

// the fewest positions the model runs with: the smallest multiple of four not below the indexer's width. The sizing's floor is that, so a plan it takes always runs, and a card that holds
// fewer cells than that is refused with the real minimum and not with a number the model cannot run.
static void test_min_context() {
    const int least = offload::min_context_cells(offload::kQwen4A3b);
    CHECK_MSG(least == 2052, "the fewest positions of this model: %d", least);
    // the smallest budget the sizing takes: below it the card cannot hold the smallest plan
    uint64_t lo = 0, hi = 64ull << 30;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (size_for(card(mid), host).ok) hi = mid;
        else lo = mid + 1;
    }
    const q4::Sizing ok = size_for(card(lo), host);
    CHECK_MSG(ok.ok, "a card of %llu bytes: %s", (unsigned long long) lo, ok.err.c_str());
    CHECK_MSG(ok.ok && ok.opt.max_cells >= least, "a plan that fits runs with %d positions, the model needs %d", ok.opt.max_cells, least);
    const q4::Sizing low = size_for(card(lo - 1), host);
    CHECK_MSG(!low.ok && low.smallest_plan, "one byte less than the smallest plan needs: %s", low.ok ? "taken" : low.err.c_str());
    // a card with room for the fewest positions but not for a thousand more: the plan it could hold is not one the model runs, so it is refused with the real minimum
    const uint64_t fewer = lo - (uint64_t) (least - 1024) * kKvPerCell;
    const q4::Sizing s = size_for(card(fewer), host);
    CHECK_MSG(!s.ok && s.smallest_plan, "a card that holds 1024 cells: %s", s.ok ? "taken" : s.err.c_str());
    CHECK_MSG(s.err.find(std::to_string(least) + " positions") != std::string::npos, "the refusal does not name the real minimum: %s", s.err.c_str());
}

// no room for the smallest plan: refused with the numbers
static void test_no_room() {
    const q4::Sizing s = size_for(card(1 * kGiB), host);
    CHECK(!s.ok);
    std::printf(" 1 GB card: %s\n", s.err.c_str());
    CHECK(s.err.find("smallest plan") != std::string::npos && s.err.find("short") != std::string::npos && s.err.find("GiB") != std::string::npos);
    // the program lowers the card's reserve to 300 MiB on this refusal and no other (op_factory.cpp): it reads the flag, never the words, so rewording the refusal cannot switch that off
    CHECK_MSG(s.smallest_plan, "a card too small for the smallest plan must say so in Sizing::smallest_plan");
}

// RAM cannot hold the experts
static void test_ram_short() {
    const q4::Sizing s = size_for(card(24 * kGiB), 12 * kGiB);
    CHECK(!s.ok);
    std::printf("12 GB RAM: %s\n", s.err.c_str());
    CHECK(s.err.find("RAM cannot hold the experts") != std::string::npos && s.err.find("short") != std::string::npos);
    CHECK_MSG(!s.smallest_plan, "a RAM refusal is not the card's: a smaller reserve would not help");
}

// the server's caches (about 1 GB at 8192 positions) are counted in RAM: RAM that holds the experts and the 2 GiB margin (--ram-reserve-mib's default) but not the caches of the whole context lowers the context
// instead of refusing, and a context the user gave is refused with the caches named
static void test_server_caches() {
    const uint64_t slack = 900 * kMiB;   // the caches of the fewest positions fit, the caches of the whole context do not
    const q4::Sizing tight = size_for(card(24 * kGiB), kExpertsRam + 2 * kGiB + slack);
    CHECK_MSG(tight.ok, "RAM that holds the experts and a short context: %s", tight.err.c_str());
    CHECK(tight.ok && tight.opt.max_cells < 8192 && tight.opt.max_cells >= offload::min_context_cells(offload::kQwen4A3b));
    const q4::Sizing roomy = size_for(card(24 * kGiB), kExpertsRam + 3 * kGiB);
    CHECK_MSG(roomy.ok, "%s", roomy.err.c_str());
    // the same RAM with a context the user gave: it stands, and the refusal names the caches
    const q4::Sizing asked = size_for(card(24 * kGiB), kExpertsRam + 2 * kGiB + slack, false, 0, true, 8192);
    CHECK_MSG(!asked.ok && asked.err.find("RAM cannot hold the experts") != std::string::npos, "%s", asked.ok ? "taken" : asked.err.c_str());
}

// the RAM the plan needs counts the context the plan ends with: a RAM that holds the experts and the caches of the fewest positions but not of the whole context lowers the context instead of refusing
static void test_ram_lowers_the_context() {
    const int least = offload::min_context_cells(offload::kQwen4A3b);
    const uint64_t ram = kExpertsRam + 2 * kGiB + 900 * kMiB;   // the experts, the margin and room for the caches of a short context
    const q4::Sizing s = size_for(card(24 * kGiB), ram);
    CHECK_MSG(s.ok, "%s", s.err.c_str());
    if (!s.ok) return;
    CHECK_MSG(s.opt.max_cells >= least && s.opt.max_cells < 8192, "the context is %d of the 8192 asked", s.opt.max_cells);
    std::printf("a RAM that holds the experts and a short context: %s\n", s.line.c_str());
    // the same RAM with the whole context asked: it stands, and the refusal says what is short
    const q4::Sizing asked = size_for(card(24 * kGiB), ram, false, 0, true, 8192);
    CHECK_MSG(!asked.ok && asked.err.find("RAM cannot hold the experts") != std::string::npos, "%s", asked.ok ? "taken" : asked.err.c_str());
}

// the hand-off's buffers are in RAM: a RAM that holds the experts and the caches but not the buffers of the chunk the plan ends with is refused
static void test_handoff_in_ram() {
    const int least = offload::min_context_cells(offload::kQwen4A3b);
    const uint64_t handoff = (uint64_t) asked_options().prefill_chunk * kChunkRowHost;   // the buffers of the chunk the plan ends with
    const q4::Sizing short_by = size_for(card(24 * kGiB), kExpertsRam + 2 * kGiB + caches_at(least) + handoff - 1);
    CHECK_MSG(!short_by.ok && short_by.err.find("RAM cannot hold the experts") != std::string::npos && short_by.err.find("the hand-off's buffers") != std::string::npos, "one byte less than the hand-off's buffers: %s", short_by.ok ? "taken" : short_by.err.c_str());
    const q4::Sizing enough = size_for(card(24 * kGiB), kExpertsRam + 2 * kGiB + caches_at(least) + handoff);
    CHECK_MSG(enough.ok, "the hand-off's buffers and no more: %s", enough.err.c_str());
}

// a unified device: the card's plan and the hand-off's host buffers come out of one pool, so the pool holds both or the plan is refused
static void test_unified_one_pool() {
    const int least = offload::min_context_cells(offload::kQwen4A3b);
    const uint64_t handoff = (uint64_t) asked_options().prefill_chunk * kChunkRowHost;   // the buffers of the chunk the plan ends with
    // the floor the sizing falls back to: the context at its fewest, the layers through the least ring, no expert on the card
    q4::VulkanOptions floor_o = asked_options();
    floor_o.max_cells = least;
    floor_o.expert_card_slots = 0;
    floor_o.prefill_chunk = std::min(asked_options().prefill_chunk, q4::kSizingMinChunk);
    q4::MemoryReport m;
    std::string why;
    CHECK(probe(floor_o, m, why));
    uint64_t widest = 0;
    for (uint64_t s : m.layer_sizes) widest = std::max(widest, s);
    floor_o.layer_budget_bytes = (uint64_t) floor_o.ring_slots * widest;
    CHECK(probe(floor_o, m, why));
    // the pool holds the card's plan, but not the hand-off's host buffers beside it
    const uint64_t ram = kExpertsRam + 2 * kGiB + caches_at(least) + m.device_total();
    const q4::Sizing no_room = size_for(card(24 * kGiB, true), ram);
    CHECK_MSG(!no_room.ok, "a unified device whose pool holds the card's plan and not the hand-off's buffers: %s", no_room.ok ? "taken" : no_room.err.c_str());
    CHECK_MSG(no_room.err.find(": 0.0 MiB short") == std::string::npos, "the refusal does not say what is short: %s", no_room.err.c_str());
    const q4::Sizing room = size_for(card(24 * kGiB, true), ram + handoff);
    CHECK_MSG(room.ok, "a unified device whose pool holds both: %s", room.err.c_str());
    if (room.ok) CHECK(room.mem.device_total() + room.mem.handoff_host <= ram + handoff - kExpertsRam - caches_at(least));
}

// the user's --expert-cache stands when it fits, and is refused naming what would fit when it does not
static void test_expert_cache_setting() {
    const q4::Sizing fits = size_for(card(16 * kGiB), host, true, 60);
    CHECK_MSG(fits.ok && fits.opt.expert_card_slots == 60, "%s", fits.err.c_str());
    CHECK(fits.ok && fits.line.find("(asked)") != std::string::npos);
    const q4::Sizing nope = size_for(card(16 * kGiB), host, true, 256);
    CHECK(!nope.ok);
    CHECK_MSG(!nope.smallest_plan, "a setting the user gave that does not fit is not a card too small for any plan");
    std::printf("--expert-cache 256 on 16 GB: %s\n", nope.err.c_str());
    // the number it names is the most that fits with the context and the layers lowered, and it works when given
    const q4::Sizing auto16 = size_for(card(16 * kGiB), host);
    const size_t at = nope.err.find("--expert-cache ");
    CHECK(at != std::string::npos);
    const int named = at == std::string::npos ? 0 : std::atoi(nope.err.c_str() + at + std::strlen("--expert-cache "));
    CHECK(named >= auto16.opt.expert_card_slots && named < kExperts);
    const q4::Sizing took = size_for(card(16 * kGiB), host, true, named), over = size_for(card(16 * kGiB), host, true, named + 1);
    CHECK_MSG(took.ok && took.opt.expert_card_slots == named, "--expert-cache %d: %s", named, took.err.c_str());
    CHECK(!over.ok);
    const q4::Sizing ctx = size_for(card(16 * kGiB), host, false, 0, true, 8'000'000);
    CHECK(!ctx.ok && ctx.err.find("--max-context") != std::string::npos);
}

// the KV format is counted: a long context in int8 codes leaves the experts the half of the cache it does not take
static void test_kv_format() {
    const q4::Sizing f16 = size_for(card(16 * kGiB), host, false, 0, true, 262144), i8 = size_for(card(16 * kGiB), host, false, 0, true, 262144, true);
    CHECK_MSG(f16.ok && i8.ok, "%s | %s", f16.err.c_str(), i8.err.c_str());
    if (f16.ok && i8.ok) {
        std::printf("262144 positions on 16 GB: fp16 KV %d experts a layer, int8 KV %d\n", f16.opt.expert_card_slots, i8.opt.expert_card_slots);
        CHECK(i8.opt.expert_card_slots > f16.opt.expert_card_slots && i8.opt.kv_int8 && !f16.opt.kv_int8);
        CHECK(i8.mem.kv < f16.mem.kv && i8.line.find("int8 KV") != std::string::npos && f16.line.find("fp16 KV") != std::string::npos);
    }
}

// a device with no free figure and no heap size: sizing leaves what was asked
static void test_no_free_figure() {
    backend::Capabilities none;
    const q4::Sizing s = size_for(none, host);
    CHECK(s.ok && s.opt.expert_card_slots == kExperts && s.line.find("kept") != std::string::npos);
}

// the device reports no memory: the smallest prompt chunk, and the report is the one of the options returned
static void test_report_of_the_options() {
    backend::Capabilities none;   // neither a free figure nor a heap size
    q4::VulkanOptions asked = asked_options();
    asked.prefill_chunk = 512;
    const q4::Sizing s = q4::choose_sizing(probe, q4::sizing_budget(none, host, q4::sizing_reserve_bytes()), asked, kExperts, false, false, offload::kQwen4A3b);
    CHECK_MSG(s.ok, "%s", s.err.c_str());
    if (!s.ok) return;
    CHECK_MSG(s.opt.prefill_chunk == q4::kSizingMinChunk, "the options returned hold %d rows a chunk", s.opt.prefill_chunk);
    q4::MemoryReport m;
    std::string why;
    CHECK(probe(s.opt, m, why));
    CHECK_MSG(m.scratch == s.mem.scratch && m.handoff_host == s.mem.handoff_host && m.chunk_buffer == s.mem.chunk_buffer,
              "the report is not the one of the options returned: the report holds %llu of hand-off bytes, the report of the options %llu", (unsigned long long) s.mem.handoff_host, (unsigned long long) m.handoff_host);
}

// the budget: the driver's figure less the reserve; a bare heap less the reserve and a tenth of the heap
static void test_budget() {
    const q4::SizingBudget with = q4::sizing_budget(card(16 * kGiB), host, q4::sizing_reserve_bytes());
    CHECK(with.known && with.device_bytes == 16 * kGiB - q4::sizing_reserve_bytes());
    const q4::SizingBudget without = q4::sizing_budget(card(16 * kGiB, false, backend::FreeBytesSource::OwnAllocations), host, q4::sizing_reserve_bytes());
    CHECK(without.known && without.device_bytes == 16 * kGiB - q4::sizing_reserve_bytes() - 16 * kGiB / 100 * 10);
    CHECK(without.basis.find("no memory budget") != std::string::npos && with.basis.find("budget") != std::string::npos);
    CHECK(q4::sizing_reserve_bytes() == 544 * kMiB);   // the CUDA engine's reserve for this model
    // a budget that was ignored: the same figure as with none, and the line says why
    backend::Capabilities odd = card(124 * kGiB, true, backend::FreeBytesSource::OwnAllocations);
    odd.budget_ignored = true;
    const q4::Sizing s = size_for(odd, 70 * kGiB);
    CHECK(s.ok && s.opt.expert_card_slots == kExperts);
    CHECK_MSG(s.line.find("the driver's memory budget contradicts itself and is ignored") != std::string::npos, "%s", s.line.c_str());
}

// the prompt chunk is sized last: it grows only into what the context, the layers and the experts leave, to what was asked and what one buffer may hold
static q4::Sizing chunk_for(const backend::Capabilities& c, uint64_t host_free, int chunk) {
    q4::VulkanOptions asked = asked_options();
    asked.prefill_chunk = chunk;
    return q4::choose_sizing(probe, q4::sizing_budget(c, host_free, q4::sizing_reserve_bytes()), asked, kExperts, false, false, offload::kQwen4A3b);
}

static void test_chunk() {
    // what everything but the chunk takes, at the smallest chunk: a card of that and N MiB more has room for a chunk of 16 + N rows
    q4::VulkanOptions full = asked_options();
    full.prefill_chunk = q4::kSizingMinChunk;
    q4::MemoryReport base;
    std::string why;
    CHECK(probe(full, base, why));
    const uint64_t all = base.device_total() + q4::sizing_reserve_bytes();
    struct Row { const char* what; uint64_t card_bytes, range; bool unified; uint64_t host_free; int asked, want; };
    const Row rows[] = {
        {"a card of 8 GB: the experts leave 2 MiB", 8 * kGiB, 0, false, host, 2048, 16},
        {"a card of 16 GB: the experts leave 24 MiB, less than one more a layer (68 MiB) and enough for 16 rows more", 16 * kGiB, 0, false, host, 2048, 32},
        {"all but one byte of the next chunk", all + 16 * kMiB - 1, 0, false, host, 2048, 16},
        {"exactly the next chunk", all + 16 * kMiB, 0, false, host, 2048, 32},
        {"room for 500 rows more", all + 500 * kMiB, 0, false, host, 2048, 512},
        {"room for the largest", all + 2032 * kMiB, 0, false, host, 2048, 2048},
        {"the GB10, 128 GB shared", 120 * kGiB, 0, true, 100 * kGiB, 2048, 2048},
        {"no more than what was asked", 120 * kGiB, 0, true, 100 * kGiB, 64, 64},
        {"asked for the smallest", 120 * kGiB, 0, true, 100 * kGiB, 16, 16},
        {"asked for fewer than the smallest", 120 * kGiB, 0, true, 100 * kGiB, 1, 1},
        {"a binding of 128 MiB holds 240 rows", 48 * kGiB, 128 * kMiB, false, host, 2048, 128},
        {"a binding of 1 GiB holds 1923 rows", 48 * kGiB, kGiB, false, host, 2048, 1024},
        {"no figure of the memory: the smallest", 0, 0, false, host, 2048, 16},
    };
    for (const Row& r : rows) {
        backend::Capabilities c = r.card_bytes != 0 ? card(r.card_bytes, r.unified) : backend::Capabilities{};
        c.max_storage_range_bytes = r.range;
        const q4::Sizing s = chunk_for(c, r.host_free, r.asked), least = chunk_for(c, r.host_free, std::min(r.asked, q4::kSizingMinChunk));
        CHECK_MSG(s.ok && least.ok, "%s: %s%s", r.what, s.err.c_str(), least.err.c_str());
        CHECK_MSG(s.opt.prefill_chunk == r.want, "%s: a chunk of %d rows, expected %d", r.what, s.opt.prefill_chunk, r.want);
        CHECK_MSG(s.opt.expert_card_slots == least.opt.expert_card_slots && s.opt.max_cells == least.opt.max_cells && s.opt.layer_budget_bytes == least.opt.layer_budget_bytes,
                  "%s: the chunk took room from the experts, the context or the layers", r.what);
        const std::string said = "prompt chunks of " + std::to_string(r.want) + " rows";
        CHECK_MSG(s.line.find(said) != std::string::npos, "%s: the start line does not say \"%s\": %s", r.what, said.c_str(), s.line.c_str());
    }
    // a chunk cut below what was asked says what was asked and what is short; one that is as asked says nothing of a cut
    const auto says = [](const q4::Sizing& s, const char* what) { CHECK_MSG(s.line.find(what) != std::string::npos, "the start line does not say \"%s\": %s", what, s.line.c_str()); };
    says(chunk_for(card(all + 500 * kMiB), host, 2048), "prompt chunks of 512 rows (cut from the 2048 asked: 1024 rows need 0.50 GiB more than the card has left)");
    backend::Capabilities narrow = card(48 * kGiB);
    narrow.max_storage_range_bytes = 128 * kMiB;
    says(chunk_for(narrow, host, 512), "prompt chunks of 128 rows (cut from the 512 asked: 256 rows need a buffer of 0.13 GiB, above the 0.12 GiB one binding holds)");
    says(chunk_for(backend::Capabilities{}, host, 512), "cut from the 512 rows asked: with no figure of the memory");
    CHECK(chunk_for(card(120 * kGiB, true), 100 * kGiB, 512).line.find("cut from") == std::string::npos);
    std::printf("prompt chunk: %zu stubbed devices\n", sizeof rows / sizeof rows[0]);
}

// the rows of a verify window the program chooses when the user gives no --spec (models/qwen4a3b/op_options.hpp: choose_spec_rows): the user's, and the start's own where the device and the
// memory allow it. The decision is a function of its own arguments, so every row of the table is here.
static void test_spec_rows() {
    // the placement: every expert on the card, every layer resident, the context asked, the prompt chunk as asked
    const auto placement = [](int experts, int layers, int cells, int chunk) {
        q4::Sizing s;
        s.ok = true;
        s.opt.expert_card_slots = experts;
        s.opt.max_cells = cells;
        s.opt.prefill_chunk = chunk;
        s.mem.resident_layers = layers;
        return s;
    };
    const q4::Sizing same = placement(kExperts, kLayers, 8192, 512);
    const auto drafter = [](bool runs, const char* absent = "") {
        q4::DrafterHere d;
        d.runs = runs;
        d.absent = absent;
        return d;
    };
    // the user's rows: 0 and 1 are one row a window (no drafts), 2 and 8 as given, and more than the backend runs is refused by name
    for (const int rows : {0, 1}) {
        const q4::SpecChoice c = q4::choose_spec_rows(backend::DeviceKind::Discrete, true, rows, drafter(true), same, same);
        CHECK_MSG(c.ok && c.rows == 1, "--spec %d: %d rows", rows, c.rows);
        CHECK_MSG(c.line.empty(), "--spec %d: the start says something of its own: %s", rows, c.line.c_str());
    }
    for (const int rows : {2, 8, 16}) {
        const q4::SpecChoice c = q4::choose_spec_rows(backend::DeviceKind::Discrete, true, rows, drafter(true), same, same);
        CHECK_MSG(c.ok && c.rows == rows, "--spec %d: %d rows", rows, c.rows);
    }
    {
        const q4::SpecChoice c = q4::choose_spec_rows(backend::DeviceKind::Discrete, true, 17, drafter(true), same, same);
        CHECK_MSG(!c.ok, "--spec 17: it was taken");
        CHECK_MSG(c.err.find("--spec 17") != std::string::npos && c.err.find("16") != std::string::npos, "--spec 17: %s", c.err.c_str());
    }
    // a GPU with the pack's drafter and the same placement either way: the start's own rows
    for (const backend::DeviceKind kind : {backend::DeviceKind::Discrete, backend::DeviceKind::Integrated}) {
        const q4::SpecChoice c = q4::choose_spec_rows(kind, false, 0, drafter(true), same, same);
        CHECK_MSG(c.ok && c.rows == q4::kProgramSpecRows, "a GPU with a drafter: %d rows", c.rows);
        CHECK_MSG(c.line.find("drafting is on") != std::string::npos, "a GPU with a drafter: the line does not say it drafts: %s", c.line.c_str());
    }
    // one row a window, and the line names why
    const auto no_drafts = [](const q4::SpecChoice& c, const char* what, const char* word) {
        CHECK_MSG(c.ok && c.rows == 1, "%s: %d rows", what, c.rows);
        CHECK_MSG(c.line.find(word) != std::string::npos, "%s: the line does not say \"%s\": %s", what, word, c.line.c_str());
    };
    // a device that is not a GPU
    for (const backend::DeviceKind kind : {backend::DeviceKind::Cpu, backend::DeviceKind::Virtual, backend::DeviceKind::Unknown}) {
        const q4::SpecChoice c = q4::choose_spec_rows(kind, false, 0, drafter(true), same, same);
        no_drafts(c, "a device that is not a GPU", "not a GPU");
        CHECK_MSG(c.line.find(backend::device_kind_name(kind)) != std::string::npos, "a device that is not a GPU: the line does not name it: %s", c.line.c_str());
    }
    // a pack without a drafter, and a pack whose drafter is another kind
    no_drafts(q4::choose_spec_rows(backend::DeviceKind::Discrete, false, 0, drafter(false, "the pack has no drafter"), same, same), "a pack without a drafter", "no drafter");
    no_drafts(q4::choose_spec_rows(backend::DeviceKind::Discrete, false, 0,
                                   drafter(false, "the pack's drafter is DMTP, which does not run on this backend (of the drafters only DFlash 2 runs here)"), same, same),
              "a pack with another drafter", "DMTP");
    // a placement the drafter would change: one row a window, and the line says what differs
    no_drafts(q4::choose_spec_rows(backend::DeviceKind::Discrete, false, 0, drafter(true), placement(kExperts / 2, kLayers, 8192, 512), same), "fewer experts on the card", "experts a layer");
    no_drafts(q4::choose_spec_rows(backend::DeviceKind::Discrete, false, 0, drafter(true), placement(kExperts, kLayers / 2, 8192, 512), same), "fewer layers resident", "layers would stay resident");
    no_drafts(q4::choose_spec_rows(backend::DeviceKind::Discrete, false, 0, drafter(true), placement(kExperts, kLayers, 4096, 512), same), "fewer positions", "positions");
    no_drafts(q4::choose_spec_rows(backend::DeviceKind::Discrete, false, 0, drafter(true), placement(kExperts, kLayers, 8192, 64), same), "a shorter prompt chunk", "prompt chunk");
    // a drafter that does not fit beside the model: one row a window, and the line says so
    {
        q4::Sizing refused;
        refused.err = "the card cannot hold even the smallest plan";
        no_drafts(q4::choose_spec_rows(backend::DeviceKind::Discrete, false, 0, drafter(true), refused, same), "a drafter that does not fit", "does not fit");
    }
    std::printf("verify windows: the user's rows and the start's own\n");
}

int main() {
    test_chunk();
    test_cards();
    test_unified_room();
    test_unified_shared();
    test_small_cards();
    test_min_context();
    test_no_room();
    test_ram_short();
    test_server_caches();
    test_ram_lowers_the_context();
    test_handoff_in_ram();
    test_unified_one_pool();
    test_expert_cache_setting();
    test_kv_format();
    test_no_free_figure();
    test_report_of_the_options();
    test_budget();
    test_spec_rows();
    if (g_fail == 0) std::printf("auto_size_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}

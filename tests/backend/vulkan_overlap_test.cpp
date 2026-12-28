// tests/backend/vulkan_overlap_test.cpp - hazard barriers (VulkanDevice::set_hazard_barriers): in a command batch a command is ordered after the ones before it only where it CONFLICTS with them (it
// reads or writes a range one wrote, or writes a range one read), so independent commands overlap on the device. What this checks:
//   - the write masks read from the shaders' SPIR-V (which bindings a shader may write) against what the GLSL declares;
//   - the barrier counts of known patterns (a chain, independent commands, shared reads, a write after a read, disjoint ranges of one buffer, copies and fills): exact numbers;
//   - every pattern gives the same bits with hazard barriers on and off;
//   - the test hook that drops one conflict's barrier changes the counts, and (under the synchronization validation layer, which ctest sets for `--drop`) is reported as a hazard.
//   vulkan_overlap_test [--drop | --clean]    --drop: only the deliberately dropped hazard, for the validation layer to see (ctest checks its output); --clean: all but that, for the layer to find silent
#include "vulkan_test.hpp"

#include <cstring>
#include <functional>

using namespace vkt;

namespace {

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }
constexpr int kN = 1024;

Span buf(VulkanDevice& dev, float fill, int n = kN) { return upload_floats(dev, std::vector<float>((size_t) n, fill)); }

struct Counts { uint64_t barriers = 0, unbarriered = 0; };

/// Runs `body` in one batch with hazard barriers `on` and returns the barriers and the unbarriered commands it made (the batch is submitted by the sync).
Counts counted(VulkanDevice& dev, bool on, const std::function<void()>& body) {
    CHECK(dev.sync().ok);
    dev.set_hazard_barriers(on);
    const uint64_t b0 = dev.barriers_recorded(), u0 = dev.commands_unbarriered();
    body();
    const Counts made{dev.barriers_recorded() - b0, dev.commands_unbarriered() - u0};   // before the sync: it records a command of its own, the barrier to the host
    CHECK(dev.sync().ok);
    dev.set_hazard_barriers(false);
    return made;
}

/// The five buffers the patterns work on, and the ops that read and write them.
struct Bench {
    VulkanDevice& dev;
    Queue& q;
    Span a, b, c, d, s;
    explicit Bench(VulkanDevice& v) : dev(v), q(v.queue()), a(buf(v, 1.0f)), b(buf(v, 2.0f)), c(buf(v, 3.0f)), d(buf(v, 4.0f)), s(buf(v, 0.5f)) {}
    ~Bench() { for (Span* x : {&a, &b, &c, &d, &s}) dev.free(x->buf); }
    void sc(Span x) const { CHECK(dev.ops().scale(dev, q, x, 1.0f).ok); }                    // writes (and reads) x
    void ad(Span dst, Span src) const { CHECK(dev.ops().add(dev, q, dst, src).ok); }       // writes dst, reads src
    void reset() const {
        for (const auto& [x, v] : {std::pair<const Span*, float>{&a, 1.0f}, {&b, 2.0f}, {&c, 3.0f}, {&d, 4.0f}, {&s, 0.5f}}) {
            const std::vector<float> vals((size_t) kN, v);
            CHECK(dev.upload(x->buf, 0, vals.data(), vals.size() * 4, q).ok);
        }
    }
};

struct Pattern { const char* what; std::function<void()> body; uint64_t barriers, unbarriered; };

void check_masks(VulkanDevice& dev) {
    // what the SPIR-V says each shader may write against what its GLSL declares (`readonly` bindings are not written)
    struct Mask { ShaderId id; const char* name; uint32_t want; };
    const Mask masks[] = {
        {ShaderId::Scale, "scale", 0b1},                      {ShaderId::Add, "add (dst written, src readonly)", 0b01},   {ShaderId::Mul, "mul", 0b01},   {ShaderId::Silu, "silu", 0b1},
        {ShaderId::RmsNormRows, "rms_norm_rows (out is binding 2)", 0b100}, {ShaderId::MatvecI8Rows, "matvec_i8_rows (y is binding 3)", 0b1000},
        {ShaderId::MatvecBf16, "matvec_bf16", 0b100},         {ShaderId::MatvecFp8Rows, "matvec_fp8_rows", 0b1000},      {ShaderId::MoePlan, "moe_plan (plan is binding 2, faults 3)", 0b1100},
        {ShaderId::MoeGateUpGroupedNvfp4, "moe_gate_up_grouped (out is binding 3)", 0b001000}, {ShaderId::MoeDownGroupedNvfp4, "moe_down_grouped (out is binding 3)", 0b001000},
    };
    for (const Mask& m : masks) {
        uint32_t got = 0;
        const bool ok = dev.shader_write_mask(m.id, got);
        CHECK_MSG(ok && got == m.want, "%s: write mask %#x, expected %#x", m.name, got, m.want);
    }
    std::printf("write masks of %zu shaders: the SPIR-V's readonly bindings are the GLSL's\n", sizeof masks / sizeof masks[0]);
}

std::vector<Pattern> make_patterns(const Bench& w) {
    const auto copy = [&w](const Span& dst, uint64_t doff, const Span& src, uint64_t soff, uint64_t bytes) { CHECK(w.dev.copy_async(w.q, dst.buf, doff, src.buf, soff, bytes).ok); };   // (destination, offset, source, offset, bytes)
    return {
        {"five scales of one buffer: each reads and writes what the one before wrote", [&] { for (int i = 0; i < 5; ++i) w.sc(w.a); }, 5, 0},
        {"four scales of four buffers: independent", [&] { w.sc(w.a); w.sc(w.b); w.sc(w.c); w.sc(w.d); }, 1, 3},
        {"two adds that only share a READ of s: independent", [&] { w.ad(w.a, w.s); w.ad(w.b, w.s); }, 1, 1},
        {"add reads s, then a scale writes s: a write after a read", [&] { w.ad(w.a, w.s); w.sc(w.s); }, 2, 0},
        {"scale a, then add into b from a: a read after a write", [&] { w.sc(w.a); w.ad(w.b, w.a); }, 2, 0},
        {"scale a, add into b from c, add into d from c: only the first is first", [&] { w.sc(w.a); w.ad(w.b, w.c); w.ad(w.d, w.c); }, 1, 2},
        {"a chain with an independent command in the middle (the barrier is for the chain, not the pair)", [&] { w.sc(w.a); w.sc(w.b); w.ad(w.c, w.a); }, 2, 1},
        {"disjoint halves of one buffer copied: the ranges do not overlap", [&w, copy] { copy(w.c, 0, w.a, 0, kN * 2); copy(w.c, kN * 2, w.a, kN * 2, kN * 2); }, 1, 1},
        {"overlapping ranges of one buffer: a conflict", [&w, copy] { copy(w.a, 0, w.c, 0, kN * 2); copy(w.a, kN, w.c, kN, kN * 2); }, 2, 0},   // writes a [1024, 3072) over a [0, 2048)
        {"two copies that read overlapping ranges and write apart: two reads are no conflict", [&w, copy] { copy(w.c, 0, w.a, 0, kN * 2); copy(w.d, 0, w.a, kN, kN * 2); }, 1, 1},
        {"a fill, then a copy reading it: a conflict; a copy of other data: none", [&w, copy] {
             CHECK(w.dev.fill_async(w.q, w.d.buf, 0, kN * 2, 0u).ok);
             copy(w.b, 0, w.d, 0, kN * 2);
             copy(w.c, 0, w.s, 0, kN * 2);
         }, 2, 1},
    };
}

/// One pattern with every barrier (hazard barriers off) and with hazard barriers: the counts, and the same bits.
void check_pattern(const Bench& w, const Pattern& p) {
    const auto read_all = [&w] { return std::vector<std::vector<float>>{download_floats(w.dev, w.a), download_floats(w.dev, w.b), download_floats(w.dev, w.c), download_floats(w.dev, w.d)}; };
    w.reset();
    const Counts off = counted(w.dev, false, p.body);
    const auto want = read_all();
    w.reset();
    const Counts on = counted(w.dev, true, p.body);
    const auto got = read_all();
    std::printf("%-98s barriers %llu (every command: %llu), commands with none %llu\n", p.what, (unsigned long long) on.barriers, (unsigned long long) off.barriers, (unsigned long long) on.unbarriered);
    CHECK_MSG(on.barriers == p.barriers && on.unbarriered == p.unbarriered, "%s: expected %llu barriers and %llu unbarriered, got %llu and %llu", p.what, (unsigned long long) p.barriers,
              (unsigned long long) p.unbarriered, (unsigned long long) on.barriers, (unsigned long long) on.unbarriered);
    CHECK_MSG(off.unbarriered == 0, "%s: with hazard barriers off a command went without its barrier", p.what);
    bool same = true;
    for (size_t i = 0; i < want.size(); ++i) same = same && same_bits(want[i], got[i]);
    CHECK_MSG(same, "%s: not the same bits with hazard barriers on", p.what);
}

/// A read after a write on one buffer with the barrier between them dropped: nothing but the validation layer can see it.
void run_dropped_hazard(const Bench& w) {
    w.dev.set_hazard_barriers(true);
    w.dev.drop_hazard_barrier_for_test(1);
    w.sc(w.a);          // the first command of a batch (always a barrier)
    w.ad(w.b, w.a);     // reads a, which the scale wrote: the hazard whose barrier is dropped
    CHECK(w.dev.sync().ok);
    w.dev.set_hazard_barriers(false);
    w.dev.drop_hazard_barrier_for_test(0);
}

/// The hook that drops one conflict's barrier changes the counts (the layer sees it under --drop; the run under the layer, --clean, leaves it out: it is a wrong recording on purpose).
void check_drop_counts(const Bench& w) {
    w.dev.set_hazard_barriers(true);
    w.dev.drop_hazard_barrier_for_test(1);
    const uint64_t b0 = w.dev.barriers_recorded(), u0 = w.dev.commands_unbarriered();
    for (int i = 0; i < 3; ++i) w.sc(w.a);   // the first: its batch's barrier; the second: a conflict, dropped; the third: a conflict, barrier
    const Counts made{w.dev.barriers_recorded() - b0, w.dev.commands_unbarriered() - u0};
    CHECK(w.dev.sync().ok);
    w.dev.set_hazard_barriers(false);
    w.dev.drop_hazard_barrier_for_test(0);
    CHECK_MSG(made.barriers == 2 && made.unbarriered == 1, "the dropped hazard: %llu barriers and %llu unbarriered", (unsigned long long) made.barriers,
              (unsigned long long) made.unbarriered);
}

/// Without batching the setting changes nothing (every command is its own submit with its barrier).
void check_unbatched(const Bench& w) {
    CHECK(w.dev.set_batching(false).ok);
    w.dev.set_hazard_barriers(true);
    const uint64_t b0 = w.dev.barriers_recorded(), u0 = w.dev.commands_unbarriered();
    w.sc(w.a);
    w.sc(w.b);
    const Counts made{w.dev.barriers_recorded() - b0, w.dev.commands_unbarriered() - u0};
    CHECK(w.dev.sync().ok);
    w.dev.set_hazard_barriers(false);
    CHECK_MSG(made.barriers == 2 && made.unbarriered == 0, "no batching: %llu barriers and %llu unbarriered", (unsigned long long) made.barriers,
              (unsigned long long) made.unbarriered);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    CHECK(dev.set_batching(true).ok);
    const Bench w(dev);
    if (mode == "--drop") {
        run_dropped_hazard(w);
        std::printf("the dropped hazard was recorded without its barrier (the synchronization validation layer reports it: SYNC-HAZARD)\n");
        return finish("vulkan_overlap_test --drop");
    }
    check_masks(dev);
    for (const Pattern& p : make_patterns(w)) check_pattern(w, p);
    if (mode != "--clean") check_drop_counts(w);
    check_unbatched(w);
    return finish("vulkan_overlap_test");
}

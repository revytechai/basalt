// tests/offload/layer_ring_test.cpp - the layer ring on the recording device: the plan (resident prefix, slots, the direct path, what is refused),
// the two ordering rules under every ring size from 1 to the number of streamed layers (checked as happens-before over the device's log, and
// by the data the fake compute adds up), the falsifiers (a ring copy without the compute wait, a compute without the landing wait must be
// caught by the same checker), the resident prefix never written again, a pinned and a filled source, the failures, and the ceiling's arithmetic.
#include "basalt/offload/layer_ring.hpp"
#include "recording_backend.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace basalt::offload;
using basalt::backend::Buffer;
using basalt::backend::HostBuffer;
using basalt::backend::Outcome;
using basalt::backend::Span;
using basalt::backend::Dtype;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define CHECK_MSG(c, ...)                                                                \
    do {                                                                                 \
        if (!(c)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);            \
            std::fprintf(stderr, __VA_ARGS__);                                           \
            std::fprintf(stderr, "\n");                                                  \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

namespace {

constexpr uint64_t kMiB = 1ull << 20;
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// layer l holds 16 + 4 * (l % 3) floats: the first four are (l + 1) * (i + 1), the rest zero (a slot is sized by the largest)
uint64_t layer_size(int l) { return (16 + 4 * (uint64_t) (l % 3)) * 4; }
std::vector<uint64_t> layer_sizes(int n) {
    std::vector<uint64_t> v;
    for (int l = 0; l < n; ++l) v.push_back(layer_size(l));
    return v;
}
void layer_bytes_of(int l, std::vector<uint8_t>& out) {
    out.assign(layer_size(l), 0);
    float* f = reinterpret_cast<float*>(out.data());
    for (int i = 0; i < 4; ++i) f[i] = (float) ((l + 1) * (i + 1));
}

// a source whose layers sit in pinned memory of the recording device
class PinnedSource : public LayerSource {
public:
    PinnedSource(fake::RecDevice& dev, int n) {
        for (int l = 0; l < n; ++l) {
            HostBuffer h;
            dev.alloc_host(layer_size(l), h);
            std::vector<uint8_t> b;
            layer_bytes_of(l, b);
            std::memcpy(h.ptr, b.data(), b.size());
            bufs_.push_back(h);
        }
    }
    bool pinned(int layer, HostBuffer& buf, uint64_t& offset) override { buf = bufs_[(size_t) layer]; offset = 0; return true; }
private:
    std::vector<HostBuffer> bufs_;
};
// a source that fills (the file read of a real run)
class FillSource : public LayerSource {
public:
    Outcome fill(int layer, uint8_t* dst, uint64_t bytes) override {
        ++calls;
        std::vector<uint8_t> b;
        layer_bytes_of(layer, b);
        if (b.size() != bytes) return {false, "the ring asked for " + std::to_string(bytes) + " B of layer " + std::to_string(layer) + ", it has " + std::to_string(b.size())};
        std::memcpy(dst, b.data(), b.size());
        return {};
    }
    int calls = 0;
};

// ---- the ordering checker: happens-before over the device's log
struct Checker {
    const std::vector<fake::Entry>& log;
    std::vector<std::vector<int>> pred;   // log index -> the entries that must precede it (same queue, and the event a wait waits on)
    explicit Checker(const std::vector<fake::Entry>& l) : log(l), pred(l.size()) {
        std::map<int, int> last_in_queue, creator;
        for (int i = 0; i < (int) log.size(); ++i) {
            const fake::Entry& e = log[(size_t) i];
            if (last_in_queue.count(e.queue)) pred[(size_t) i].push_back(last_in_queue[e.queue]);
            last_in_queue[e.queue] = i;
            if (e.what == fake::What::Record || e.what == fake::What::Signal) creator[e.event] = i;
            if (e.what == fake::What::Wait && creator.count(e.event)) pred[(size_t) i].push_back(creator[e.event]);
        }
    }
    bool before(int a, int b) const {   // a happens before b
        std::vector<char> seen(log.size(), 0);
        std::vector<int> stack{b};
        while (!stack.empty()) {
            const int x = stack.back();
            stack.pop_back();
            if (x == a) return true;
            if (seen[(size_t) x]) continue;
            seen[(size_t) x] = 1;
            for (int p : pred[(size_t) x]) stack.push_back(p);
        }
        return false;
    }
};

// the two rules for a ring of `n_slots` over `n_layers` layers with `resident` resident, `passes` passes: returns the number of violations
int ordering_violations(const std::vector<fake::Entry>& log, int n_layers, int resident, int n_slots, int passes, int copy_queue) {
    const int streamed = n_layers - resident;
    std::vector<int> ops, copies;
    int loads = 0;
    for (int i = 0; i < (int) log.size(); ++i) {
        const fake::Entry& e = log[(size_t) i];
        if (e.what == fake::What::Op) ops.push_back(i);
        if (e.what == fake::What::CopyIn && e.queue == copy_queue) {
            if (loads < resident) ++loads;   // the resident prefix is loaded first, one copy a layer, and waited for
            else copies.push_back(i);
        }
    }
    Checker c(log);
    int bad = 0;
    for (int q = 0; q < (int) copies.size() && streamed > 0; ++q) {
        const int pass = q / streamed, i = q % streamed;
        const int op_index = pass * n_layers + resident + i;
        if (pass < passes && op_index < (int) ops.size() && !c.before(copies[(size_t) q], ops[(size_t) op_index])) ++bad;   // read after write
        if (q >= n_slots) {
            const int prev = q - n_slots, pp = prev / streamed, pi = prev % streamed;
            const int prev_op = pp * n_layers + resident + pi;
            if (prev_op < (int) ops.size() && !c.before(ops[(size_t) prev_op], copies[(size_t) q])) ++bad;   // write after read
        }
    }
    return bad;
}

struct RunResult {
    bool ok = false;
    std::string why;
    int violations = -1;
    std::vector<float> acc;
    int resident = 0, slots = 0;
};

RunResult run(int n_layers, int resident, int slots, int passes, bool pinned, RingFault fault = RingFault::None, bool check_order = true) {
    RunResult r;
    fake::RecDevice dev;
    PinnedSource ps(dev, n_layers);
    FillSource fs;
    LayerSource& src = pinned ? static_cast<LayerSource&>(ps) : static_cast<LayerSource&>(fs);
    Span acc;
    acc.count = 4;
    dev.alloc(16, false, acc.buf);
    {
        LayerRing ring(dev);
        LayerRingOptions opt;
        opt.slots = slots;
        opt.resident_layers = resident;
        opt.slot_bytes = 0;
        opt.direct = RingDirect::Off;
        opt.fault = fault;
        // a budget that forces the prefix: the layers do not all fit (resident prefix + slots)
        uint64_t resident_sum = 0, widest = 0;
        for (int l = 0; l < n_layers; ++l) {
            if (l < resident) resident_sum += layer_size(l);
            else widest = std::max(widest, layer_size(l));
        }
        opt.budget_bytes = resident_sum + (uint64_t) std::min(slots, std::max(n_layers - resident, 1)) * widest;
        if (resident >= n_layers) opt.budget_bytes = 0;
        Outcome o = ring.open(layer_sizes(n_layers), src, opt);
        if (!o.ok) { r.why = o.why; return r; }
        r.resident = ring.plan().resident;
        r.slots = ring.plan().slots;
        for (int p = 0; p < passes; ++p)
            for (int l = 0; l < n_layers; ++l) {
                Buffer w;
                o = ring.acquire(l, w);
                if (!o.ok) { r.why = "acquire " + std::to_string(l) + ": " + o.why; return r; }
                Span s;
                s.buf = w;
                s.count = 4;
                o = dev.ops().add(dev, dev.queue(), acc, s);
                if (!o.ok) { r.why = o.why; return r; }
                o = ring.release(l);
                if (!o.ok) { r.why = "release " + std::to_string(l) + ": " + o.why; return r; }
            }
        o = dev.sync();
        if (!o.ok) { r.why = o.why; return r; }
        r.acc.resize(4);
        dev.download(acc.buf, 0, r.acc.data(), 16, dev.queue());
        if (check_order) r.violations = ordering_violations(dev.log, n_layers, r.resident, std::max(r.slots, 1), passes, 1);
    }
    CHECK(dev.book().freed_in_use == 0 && dev.book().order_violations == 0);
    dev.free(acc.buf);
    r.ok = true;
    return r;
}

std::vector<float> expected(int n_layers, int passes) {
    std::vector<float> v(4, 0.0f);
    for (int i = 0; i < 4; ++i)
        for (int p = 0; p < passes; ++p)
            for (int l = 0; l < n_layers; ++l) v[(size_t) i] += (float) ((l + 1) * (i + 1));
    return v;
}

}  // namespace

// ---- the plan
static void case_the_plan() {
    const std::vector<uint64_t> eight(8, 100 * kMiB);
    LayerRingPlan p;
    LayerRingOptions o;
    o.budget_bytes = 450 * kMiB;
    o.slots = 2;
    CHECK(plan_layer_ring(eight, o, 0, p).ok);
    CHECK(p.resident == 2 && p.slots == 2 && p.slot_bytes == 100 * kMiB && p.resident_bytes == 200 * kMiB && p.ring_bytes == 200 * kMiB);
    CHECK(p.streamed_bytes_per_pass == 600 * kMiB && !p.direct && !p.why_not_direct.empty());
    o.budget_bytes = 0;   // no bound: everything resident, no ring
    CHECK(plan_layer_ring(eight, o, 0, p).ok && p.resident == 8 && p.slots == 0 && p.streamed_bytes_per_pass == 0);
    o.budget_bytes = 800 * kMiB;
    CHECK(plan_layer_ring(eight, o, 0, p).ok && p.resident == 8 && p.slots == 0);   // exactly fits
    o.budget_bytes = 799 * kMiB;
    CHECK(plan_layer_ring(eight, o, 0, p).ok && p.resident == 5 && p.slots == 2);   // 6 resident with 2 slots would need 800 MiB
}

// a budget that cannot hold a slot, a layer above an explicit slot, a forced prefix that does not fit, more slots than layers, none
static void case_the_plan_refusals() {
    const std::vector<uint64_t> eight(8, 100 * kMiB);
    LayerRingPlan p;
    LayerRingOptions o;
    o.slots = 2;
    o.budget_bytes = 50 * kMiB;   // not even one slot
    Outcome r = plan_layer_ring(eight, o, 0, p);
    CHECK(!r.ok && has(r.why, std::to_string(100 * kMiB)) && has(r.why, std::to_string(50 * kMiB)));
    o.budget_bytes = 450 * kMiB;
    o.slot_bytes = 64 * kMiB;   // a layer above an explicit slot
    r = plan_layer_ring(eight, o, 0, p);
    CHECK(!r.ok && has(r.why, std::to_string(100 * kMiB)) && has(r.why, std::to_string(64 * kMiB)) && has(r.why, "layer"));
    o.slot_bytes = 0;
    o.resident_layers = 5;   // forced prefix that does not fit
    r = plan_layer_ring(eight, o, 0, p);
    CHECK(!r.ok && has(r.why, std::to_string(450 * kMiB)));
    o.resident_layers = 0;
    CHECK(plan_layer_ring(eight, o, 0, p).ok && p.resident == 0 && p.slots == 2);
    o.slots = 20;   // more slots wanted than layers
    o.budget_bytes = 0;
    o.resident_layers = 0;
    CHECK(plan_layer_ring(eight, o, 0, p).ok && p.slots == 8);
    o.slots = 0;
    CHECK(!plan_layer_ring(eight, o, 0, p).ok);
}

// uneven layers: the slot is the largest streamed layer, the prefix may hold the larger ones
static void case_the_plan_of_uneven_layers() {
    LayerRingPlan p;
    LayerRingOptions o;
    const std::vector<uint64_t> uneven = {300 * kMiB, 100 * kMiB, 100 * kMiB, 50 * kMiB};
    o.budget_bytes = 500 * kMiB;
    o.slots = 2;
    CHECK(plan_layer_ring(uneven, o, 0, p).ok && p.resident == 1 && p.slot_bytes == 100 * kMiB && p.slots == 2 && p.streamed_bytes_per_pass == 250 * kMiB);
}

// the direct path: the ring must fit in the host-visible device memory
static void case_the_plan_of_the_direct_path() {
    const std::vector<uint64_t> eight(8, 100 * kMiB);
    LayerRingPlan p;
    LayerRingOptions o;
    o.budget_bytes = 450 * kMiB;
    CHECK(plan_layer_ring(eight, o, 300 * kMiB, p).ok && p.direct && p.why_not_direct.empty());
    CHECK(plan_layer_ring(eight, o, 100 * kMiB, p).ok && !p.direct && has(p.why_not_direct, std::to_string(100 * kMiB)) && has(p.why_not_direct, std::to_string(200 * kMiB)));
    o.direct = RingDirect::Off;
    CHECK(plan_layer_ring(eight, o, 300 * kMiB, p).ok && !p.direct);
    o.direct = RingDirect::On;
    const Outcome r = plan_layer_ring(eight, o, 100 * kMiB, p);
    CHECK(!r.ok && has(r.why, std::to_string(100 * kMiB)));
    CHECK(plan_layer_ring(eight, o, 300 * kMiB, p).ok && p.direct);
}

// ---- the ceiling and its report
static void case_the_ceiling_and_its_report() {
    LayerRingPlan p;
    p.n_layers = 8;
    p.resident = 2;
    p.slots = 2;
    p.slot_bytes = 100 * kMiB;
    p.resident_bytes = 200 * kMiB;
    p.ring_bytes = 200 * kMiB;
    p.streamed_bytes_per_pass = 600 * kMiB;
    const double bus = 12.0 * 1024 * 1024 * 1024;
    const RingCeiling c = ring_ceiling(p, bus, false, true);
    CHECK(std::fabs(c.tokens_per_s - 12.0 * 1024 / 600.0) < 1e-9 && c.measured && !c.ci_stand_in);
    const std::string line = ring_report(p, c);
    CHECK(has(line, "ceiling") && has(line, "20.5 tokens/s") && has(line, "measured") && !has(line, "CI stand-in"));
    CHECK(has(line, "2 of 8 layers resident") && has(line, "2 ring slots of 100 MiB") && has(line, "600 MiB a token"));
    const RingCeiling s = ring_ceiling(p, bus, true, true);
    CHECK(has(ring_report(p, s), "CI stand-in") && has(ring_report(p, s), "not a bus"));
    const RingCeiling given = ring_ceiling(p, bus, false, false);
    CHECK(has(ring_report(p, given), "assumed") && !has(ring_report(p, given), "measured"));
    LayerRingPlan all = p;
    all.resident = 8;
    all.slots = 0;
    all.streamed_bytes_per_pass = 0;
    CHECK(has(ring_report(all, ring_ceiling(all, bus, false, true)), "no streaming"));
    CHECK(has(ring_report(p, ring_ceiling(p, 0, false, false)), "no bandwidth figure"));
    // the ceiling is a bus ceiling and the report says so: it is never given as a speed
    CHECK(has(line, "bus ceiling"));
}

// ---- the ordering rules under every ring size, a resident prefix of 0 and 2, both kinds of source
static void case_the_ordering_rules_under_every() {
    const int L = 6, passes = 3;
    for (const bool pinned : {true, false})
        for (const int resident : {0, 2}) {
            const int streamed = L - resident;
            for (int slots = 1; slots <= streamed; ++slots) {
                const RunResult r = run(L, resident, slots, passes, pinned);
                CHECK_MSG(r.ok, "L %d resident %d slots %d %s: %s", L, resident, slots, pinned ? "pinned" : "filled", r.why.c_str());
                if (!r.ok) continue;
                CHECK(r.resident == resident && r.slots == slots);
                CHECK_MSG(r.violations == 0, "L %d resident %d slots %d %s: %d ordering violations", L, resident, slots, pinned ? "pinned" : "filled", r.violations);
                CHECK_MSG(r.acc == expected(L, passes), "L %d resident %d slots %d: the layers' sum is wrong", L, resident, slots);
                // the falsifiers: each broken ordering is caught by the same checker, at every ring size
                const RunResult a = run(L, resident, slots, passes, pinned, RingFault::SkipComputeWait);
                const RunResult b = run(L, resident, slots, passes, pinned, RingFault::SkipLandedWait);
                CHECK_MSG(a.ok && a.violations > 0, "slots %d: a ring copy without the compute wait was not caught (%d)", slots, a.violations);
                CHECK_MSG(b.ok && b.violations > 0, "slots %d: a compute without the landing wait was not caught (%d)", slots, b.violations);
            }
        }
    // everything resident: no ring, no copy after the load
    const RunResult all = run(L, L, 2, passes, true);
    CHECK(all.ok && all.slots == 0 && all.resident == L && all.acc == expected(L, passes));
}

// ---- the resident prefix is never written again; the counters say what happened
static void case_the_resident_prefix_is_never() {
    fake::RecDevice dev;
    PinnedSource ps(dev, 6);
    LayerRing ring(dev);
    LayerRingOptions opt;
    opt.slots = 2;
    opt.resident_layers = 2;
    opt.budget_bytes = layer_size(0) + layer_size(1) + 2 * layer_size(2);
    opt.direct = RingDirect::Off;
    CHECK(ring.open(layer_sizes(6), ps, opt).ok);
    std::vector<Buffer> resident_bufs;
    std::map<uint64_t, int> writes;
    for (int p = 0; p < 4; ++p)
        for (int l = 0; l < 6; ++l) {
            Buffer w;
            CHECK(ring.acquire(l, w).ok);
            if (p == 0 && l < 2) resident_bufs.push_back(w);
            if (p > 0 && l < 2) CHECK(w.id == resident_bufs[(size_t) l].id);   // the same buffer every pass
            CHECK(ring.release(l).ok);
        }
    CHECK(dev.sync().ok);
    for (const fake::Entry& e : dev.log)
        if (e.what == fake::What::CopyIn) ++writes[e.buf];
    for (const Buffer& b : resident_bufs) CHECK_MSG(writes[b.id] == 1, "a resident buffer was written %d times", writes[b.id]);
    const RingCounters c = ring.counters();
    CHECK(c.copies >= 2 + 4 * 4 && c.compute_waits > 0 && c.landed_waits > 0);
}

// ---- failures: a bad order, a copy that fails (the next cases: a fill that fails, a source with no way in)
static void case_a_bad_order_and_a_failing_copy() {
    fake::RecDevice dev;
    FillSource fs;
    LayerRing ring(dev);
    LayerRingOptions opt;
    opt.slots = 2;
    opt.resident_layers = 0;
    opt.budget_bytes = 2 * layer_size(2);
    opt.direct = RingDirect::Off;
    CHECK(ring.open(layer_sizes(4), fs, opt).ok);
    Buffer w;
    CHECK(!ring.acquire(2, w).ok);              // out of order
    CHECK(!ring.release(0).ok);                 // not acquired
    CHECK(ring.acquire(0, w).ok);
    CHECK(!ring.acquire(1, w).ok);              // 0 is not released
    CHECK(ring.release(0).ok);
    CHECK(!ring.release(0).ok);                 // twice
    CHECK(!ring.acquire(7, w).ok);              // no such layer
    CHECK(dev.sync().ok);
}

static void case_a_copy_fails_on_the_device() {
    fake::RecDevice dev;
    FillSource fs;
    LayerRing ring(dev);
    LayerRingOptions opt;
    opt.slots = 1;
    opt.resident_layers = 0;
    opt.budget_bytes = layer_size(2);
    opt.direct = RingDirect::Off;
    dev.book().fail_data_op = 2;   // the second copy fails on the device
    CHECK(ring.open(layer_sizes(3), fs, opt).ok);
    bool failed = false;
    for (int l = 0; l < 3 && !failed; ++l) {
        Buffer w;
        Outcome o = ring.acquire(l, w);
        if (o.ok) o = ring.release(l);
        failed = !o.ok;
    }
    const Outcome s = dev.sync();
    CHECK(failed || !s.ok);   // the failure is reported by the ring or by the queue, never swallowed
}

static void case_a_source_with_no_way_in() {
    fake::RecDevice dev;
    LayerSource nothing;   // neither pinned nor fill: refused at open, naming the layer
    LayerRing ring(dev);
    LayerRingOptions opt;
    opt.slots = 1;
    opt.resident_layers = 0;
    opt.budget_bytes = layer_size(2);
    const Outcome o = ring.open(layer_sizes(3), nothing, opt);
    CHECK(!o.ok && has(o.why, "layer"));
}

// a slow device that works (every event takes 30 s on the recording device's word): waited for where the device's own bound is 10 minutes, given up where it is 10 s
static void case_a_slow_device() {
    for (const bool pinned : {false, true}) {
        const fake::Slow slow(30'000'000'000ull, 600'000'000'000ull);
        const RunResult r = run(6, 1, 2, 2, pinned);
        CHECK(r.ok && r.acc == expected(6, 2));
        if (!r.ok) std::fprintf(stderr, "a slow device with a bound of 10 minutes: %s\n", r.why.c_str());
    }
    const fake::Slow slow(30'000'000'000ull, 10'000'000'000ull);
    const RunResult r = run(6, 1, 2, 2, false);
    CHECK(!r.ok && has(r.why, "layer ring") && has(r.why, "not complete within 10000000000 ns"));
}

int main() {
    case_the_plan();
    case_the_plan_refusals();
    case_the_plan_of_uneven_layers();
    case_the_plan_of_the_direct_path();
    case_the_ceiling_and_its_report();
    case_the_ordering_rules_under_every();
    case_the_resident_prefix_is_never();
    case_a_bad_order_and_a_failing_copy();
    case_a_copy_fails_on_the_device();
    case_a_source_with_no_way_in();
    case_a_slow_device();





    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("layer_ring_test: ok\n");
    return 0;
}

// tests/offload/moe_handoff_test.cpp - MoeHandoff, the per-layer router -> host -> combine protocol, on the recording device (its fake
// ops compute from what the protocol must deliver, so a pair moved between the card and the host changes nothing but where its bytes
// come from). A two-layer forward runs with every expert on the card, half of them on it, and none; the three results are bit-equal to
// each other and to a host model; the log shows the order the protocol promises; and each falsifier is shown red: the host never
// fires (the forward ends with a named timeout, not a hang), the host rows are zeroed after they were written (the forward changes), a
// copy queued without its gap wait fails the gap check. The real ops on lavapipe are in moe_handoff_vulkan_test.
#include "basalt/offload/moe_handoff.hpp"
#include "basalt/platform/clock.hpp"
#include "recording_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

using namespace basalt;
using backend::Span;
using fake::Entry;
using fake::What;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 2, kExperts = 16, kRows = 4, kTop = 2, kEmbd = 128, kFf = 128;
constexpr uint64_t kBlob = 50688;   // an MXFP8 expert of (128, 128): 3 * 128 rows * 132 bytes, a multiple of 256
constexpr float kQuantum = 1.0f / 16.0f;

struct Run {
    std::vector<float> x;       // the final rows
    std::vector<Entry> log;     // the last layer's log
    std::vector<Entry> everything;   // every entry from the seed on
    offload::HandoffReport report;
    bool ok = true;
    std::string why;
};

std::vector<float> random_values(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

float round16(float v) { return std::floor(v / kQuantum + 0.5f) * kQuantum; }

offload::HostHooks hooks() {
    offload::HostHooks h;
    h.quantise = [](int rows, const float* x, float* out) {
        for (int i = 0; i < rows * kEmbd; ++i) out[i] = round16(x[i]);
    };
    h.compute = [](int, const std::vector<offload::HostPair>& pairs, const float* xq, float* out) -> backend::Outcome {
        for (const offload::HostPair& p : pairs)
            for (int d = 0; d < kEmbd; ++d) out[(size_t) p.pair * kEmbd + d] = xq[(size_t) p.row * kEmbd] * (float) (p.expert + 1) + (float) d;
        return {};
    };
    return h;
}

// the forward on the host, the way the protocol defines it
std::vector<float> host_model(std::vector<float> x, const std::vector<std::vector<float>>& logits) {
    for (int l = 0; l < kLayers; ++l) {
        std::vector<float> out((size_t) kRows * kEmbd);
        for (int r = 0; r < kRows; ++r) {
            std::vector<int> ids;
            std::vector<char> taken(kExperts, 0);
            for (int j = 0; j < kTop; ++j) {
                int best = -1;
                for (int e = 0; e < kExperts; ++e)
                    if (!taken[(size_t) e] && (best < 0 || logits[(size_t) l][(size_t) r * kExperts + e] > logits[(size_t) l][(size_t) r * kExperts + best])) best = e;
                taken[(size_t) best] = 1;
                ids.push_back(best);
            }
            const float xq = round16(x[(size_t) r * kEmbd]);
            for (int d = 0; d < kEmbd; ++d) {
                float acc = (1.0f / kTop) * (xq * (float) (ids[0] + 1) + (float) d);
                for (int j = 1; j < kTop; ++j) acc = std::fmaf(1.0f / kTop, xq * (float) (ids[(size_t) j] + 1) + (float) d, acc);
                out[(size_t) r * kEmbd + d] = acc;
            }
        }
        for (size_t i = 0; i < x.size(); ++i) x[i] += out[i];
    }
    return x;
}

offload::HandoffConfig config() {
    offload::HandoffConfig c;
    c.rows_max = kRows;
    c.k = kTop;
    c.n_embd = kEmbd;
    c.n_ff = kFf;
    c.n_expert = kExperts;
    c.fmt = backend::ExpertFormat::Mxfp8;
    c.blob_bytes = kBlob;
    c.stall_ns = 300'000'000;
    return c;
}

offload::Spec spec_for(int card_slots) {
    offload::Spec spec;
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.card_slots = card_slots;
    spec.homes = offload::ExpertHomes::plan(offload::Budgets::all_in_ram(kExperts, card_slots));
    spec.expert_bytes.assign((size_t) kLayers * kExperts, kBlob);
    return spec;
}

// two layers with `card_slots` slots a layer; `cfg` carries a test hook when a falsifier asks for one
Run forward(int card_slots, offload::HandoffConfig cfg, const std::vector<std::vector<float>>& logits, const std::vector<float>& x0, bool stop_after_first = false, int pad = 0) {
    Run run;
    fake::RecDevice dev;
    offload::Spec sp = spec_for(card_slots);
    if (pad != 0) sp.expert_bytes.assign((size_t) kLayers * kExperts, kBlob + (uint64_t) pad);   // slots padded past the blob
    offload::ExpertHomes homes(sp);
    {
        offload::ExpertStream stream(dev, homes);
        run.ok = stream.open().ok;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e)
                if (uint8_t* p = stream.ram_ptr(l, e)) {
                    std::memset(p, 0, kBlob);
                    p[0] = (uint8_t) (e + 1);   // the tag the fake ops read
                }
        backend::Outcome o = stream.seed();
        if (!o.ok) { run.ok = false; run.why = o.why; return run; }
        offload::MoeHandoff handoff(dev, homes, stream, cfg);
        o = handoff.open();
        if (!o.ok) { run.ok = false; run.why = o.why; return run; }
        backend::Buffer xb;
        std::vector<backend::Buffer> lb((size_t) kLayers);
        dev.alloc(x0.size() * 4, false, xb);
        dev.upload(xb, 0, x0.data(), x0.size() * 4, dev.queue());
        for (int l = 0; l < kLayers; ++l) {
            dev.alloc(logits[(size_t) l].size() * 4, false, lb[(size_t) l]);
            dev.upload(lb[(size_t) l], 0, logits[(size_t) l].data(), logits[(size_t) l].size() * 4, dev.queue());
        }
        Span xs{xb, 0, (uint64_t) kRows * kEmbd, backend::Dtype::F32};
        offload::HostHooks h = hooks();
        for (int l = 0; l < kLayers && run.ok; ++l) {
            run.everything.insert(run.everything.end(), dev.log.begin(), dev.log.end());
            dev.log.clear();
            Span ls{lb[(size_t) l], 0, (uint64_t) kRows * kExperts, backend::Dtype::F32};
            o = handoff.begin(l, ls, xs, kRows);
            if (o.ok) o = handoff.serve(l, h);
            if (o.ok) o = handoff.finish();
            if (!o.ok) { run.ok = false; run.why = o.why; break; }
            run.log = dev.log;
            run.everything.insert(run.everything.end(), dev.log.begin(), dev.log.end());
            o = dev.ops().add(dev, dev.queue(), xs, handoff.output());
            if (!o.ok) { run.ok = false; run.why = o.why; break; }
            if (stop_after_first) break;
        }
        run.report = handoff.report();
        if (run.ok) {
            run.x.resize(x0.size());
            dev.download(xb, 0, run.x.data(), x0.size() * 4, dev.queue());
        }
        // the handoff and the stream go in the contract's order; the buffers made here after waiting for everything
        (void) dev.sync();
        for (backend::Buffer& b : lb) dev.free(b);
        dev.free(xb);
    }
    CHECK(dev.book().freed_in_use == 0 || !run.ok);
    CHECK(dev.book().order_violations == 0);
    return run;
}

int find(const std::vector<Entry>& log, What what, int code = -1, int from = 0, int queue = -1) {
    for (size_t i = (size_t) from; i < log.size(); ++i)
        if (log[i].what == what && (code < 0 || log[i].event == code) && (queue < 0 || log[i].queue == queue)) return (int) i;
    return -1;
}

// A happens-before check over a whole log: two entries on different queues that use the same device buffer must be ordered by events (a record on the first's queue after
// it, a wait for that event on the second's queue before it). Vector clocks: a record takes its queue's clock, a wait takes the maximum of its queue's and the event's. Host
// events (Signal, Fire) order nothing here. Returns a sentence for the first unordered pair, or empty. Lavapipe has one queue family and runs in order, so a missing edge
// never shows there; a driver with a transfer-only copy queue lets the two queues run at once.
std::string unordered_use(const std::vector<Entry>& log) {
    std::map<int, std::map<int, size_t>> clock;               // queue -> queue -> the position it has seen of that queue
    std::map<int, std::map<int, size_t>> event_clock;
    struct Touch { int queue; size_t pos; };
    std::map<uint64_t, std::vector<Touch>> seen;               // buffer -> earlier uses
    for (size_t i = 0; i < log.size(); ++i) {
        const Entry& e = log[i];
        clock[e.queue][e.queue] = i + 1;
        if (e.what == What::Record) event_clock[e.event] = clock[e.queue];
        if (e.what == What::Wait)
            for (const auto& kv : event_clock[e.event]) clock[e.queue][kv.first] = std::max(clock[e.queue][kv.first], kv.second);
        std::vector<uint64_t> bufs = e.touches;
        if (e.what == What::CopyIn || e.what == What::CopyOut || e.what == What::CopyDev) bufs.push_back(e.buf);
        for (uint64_t b : bufs)
            for (const Touch& t : seen[b])
                if (t.queue != e.queue && clock[e.queue][t.queue] < t.pos)
                    return "entry " + std::to_string(i) + " on queue " + std::to_string(e.queue) + " uses buffer " + std::to_string(b) + " that entry " + std::to_string(t.pos - 1) + " on queue " +
                           std::to_string(t.queue) + " used, with no event between them";
        for (uint64_t b : bufs) seen[b].push_back({e.queue, i + 1});
    }
    return "";
}

bool copies_follow_gap(const std::vector<Entry>& log, int copy_queue, int compute_queue) {
    int gap = -1;
    bool waited = false;
    for (const Entry& e : log) {
        if (e.what == What::Record && e.queue == compute_queue) {
            gap = e.event;
            waited = false;
        } else if (e.what == What::Wait && e.queue == copy_queue && e.event == gap) {
            waited = true;
        } else if (e.what == What::CopyIn && e.queue == copy_queue && !waited) {
            return false;
        }
    }
    return true;
}

}  // namespace

// what the sections share: the inputs, the host model's rows, and the forward with every expert on the card, half of them, and none
struct Ctx {
    std::vector<float> x0;
    std::vector<std::vector<float>> logits;
    std::vector<float> want;
    Run all, half, none;
};

static Ctx make_ctx() {
    Ctx c;
    c.x0 = random_values((size_t) kRows * kEmbd, 1, -1.0f, 1.0f);
    for (int l = 0; l < kLayers; ++l) c.logits.push_back(random_values((size_t) kRows * kExperts, 10 + (uint32_t) l, -3.0f, 3.0f));
    c.want = host_model(c.x0, c.logits);
    c.all = forward(kExperts, config(), c.logits, c.x0);
    c.half = forward(kExperts / 2, config(), c.logits, c.x0);
    c.none = forward(0, config(), c.logits, c.x0);
    return c;
}

// every expert on the card, half of them, none: the same rows, and the host model's
static void test_placements(const Ctx& c) {
    for (const Run* r : {&c.all, &c.half, &c.none}) {
        CHECK(r->ok);
        if (!r->ok) std::fprintf(stderr, "run: %s\n", r->why.c_str());
        CHECK(r->x.size() == c.want.size() && std::memcmp(r->x.data(), c.want.data(), c.want.size() * 4) == 0);
    }
    CHECK(c.all.report.layers == kLayers && c.all.report.card_pairs == kLayers * kRows * kTop && c.all.report.host_pairs == 0);
    CHECK(c.none.report.card_pairs == 0 && c.none.report.host_pairs == kLayers * kRows * kTop);
    CHECK(c.half.report.card_pairs + c.half.report.host_pairs == kLayers * kRows * kTop && c.half.report.card_pairs > 0 && c.half.report.host_pairs > 0);
}

// the order the protocol promises, in the log of the half-off layer: route, rows to the host, the router's event; the card's
// experts queued before the host's rows are due (they overlap the host); then the host event, the host rows copied in behind it,
// the combine behind those, the layer's done event last
static void test_order(const Ctx& cx) {
    const auto& all = cx.all;
    const auto& half = cx.half;
    const auto& none = cx.none;
    const std::vector<Entry>& g = half.log;
    const int route = find(g, What::Op, fake::kOpRoute), t = find(g, What::Record, -1, route + 1, 0);
    const int gate_up = find(g, What::Op, fake::kOpGateUp), down = find(g, What::Op, fake::kOpDown);
    const int sig = find(g, What::Signal), rows_in = find(g, What::CopyIn, -1, sig + 1), combine = find(g, What::Op, fake::kOpCombine);
    CHECK(route >= 0 && t > route && gate_up > t && down > gate_up && sig > down && rows_in > sig && combine > rows_in);
    CHECK(find(g, What::Record, -1, combine + 1, 0) > combine);
    // all on the card: no host event at all; none on the card: no expert op
    CHECK(find(all.log, What::Signal) < 0 && find(all.log, What::CopyIn) < 0);
    CHECK(find(none.log, What::Op, fake::kOpGateUp) < 0 && find(none.log, What::Op, fake::kOpDown) < 0 && find(none.log, What::Signal) >= 0);
}

// every placement, seed included: no buffer is used by two queues without an event between the uses (the copy queue seeds the slots, the compute queue reads them)
static void test_unordered_use(const Ctx& cx) {
    const auto& all = cx.all;
    const auto& half = cx.half;
    const auto& none = cx.none;
    for (const Run* r : {&all, &half, &none}) {
        const std::string bad = unordered_use(r->everything);
        CHECK(bad.empty());
        if (!bad.empty()) std::fprintf(stderr, "unordered use: %s\n", bad.c_str());
    }
    CHECK(all.everything.size() > all.log.size() && find(all.everything, What::CopyIn, -1, 0, 1) >= 0);   // the seed is in it, on the copy queue
    std::printf("happens-before over the seed and %d layers: all on the card, half and none: every buffer two queues use is ordered by an event (%zu, %zu, %zu entries)\n", kLayers, all.everything.size(),
                half.everything.size(), none.everything.size());
    // falsifier: the compute queue's wait for the seed taken out of the log: the check names the pair
    std::vector<Entry> broken = all.everything;
    int removed = 0;
    for (size_t i = 0; i < broken.size(); ++i)
        if (broken[i].what == What::Wait && broken[i].queue == 0) { broken.erase(broken.begin() + (long) i); ++removed; break; }
    const std::string bad = unordered_use(broken);
    CHECK(removed == 1 && !bad.empty());
    std::printf("falsifier, the compute queue's wait for the seed removed: %s\n", bad.empty() ? "NOT SEEN" : bad.c_str());
}

// A slow device that works: every event takes 30 s (on the recording device's word, nobody waits). A device whose own bound is 10 minutes, a CPU one, is waited for, by the hand-off and by the seed
// of the experts; a device with the usual 10 s is given up, by name and with the bound in the reason.
static void test_slow_device(const Ctx& cx) {
    offload::HandoffConfig c = config();
    c.stall_ns = offload::HandoffConfig{}.stall_ns;   // what a model uses, not this test's own 0.3 s
    for (const bool every_wait : {false, true}) {
        c.defer_done_wait = !every_wait;   // the wait for the layer's own end too
        const fake::Slow slow(30'000'000'000ull, 600'000'000'000ull);
        const Run r = forward(kExperts / 2, c, cx.logits, cx.x0);
        CHECK(r.ok);
        if (!r.ok) std::fprintf(stderr, "a slow device with a bound of 10 minutes: %s\n", r.why.c_str());
        CHECK(r.x.size() == cx.want.size() && std::memcmp(r.x.data(), cx.want.data(), cx.want.size() * 4) == 0);
    }
    const fake::Slow slow(30'000'000'000ull, 10'000'000'000ull);
    const Run r = forward(kExperts / 2, c, cx.logits, cx.x0);
    CHECK(!r.ok && r.why.find("not complete within 10000000000 ns") != std::string::npos);
}

// falsifier (a): the host never fires, and the forward ends with the named timeout, not a hang
static void test_never_fires(const Ctx& cx) {
    const auto& x0 = cx.x0;
    const auto& logits = cx.logits;
    offload::HandoffConfig c = config();
    c.never_fire_for_test = true;
    c.stall_ns = 150'000'000;
    const auto t0 = std::chrono::steady_clock::now();
    Run r = forward(kExperts / 2, c, logits, x0, true);
    CHECK(!r.ok);
    CHECK(r.why.find("layer 0") != std::string::npos && r.why.find("timed out") != std::string::npos && r.why.find("150000000 ns") != std::string::npos);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
    std::printf("host never fires: %s\n", r.why.c_str());
}

// falsifier (b): the host rows zeroed after the host wrote them change the rows the forward ends with, so the device does read them
static void test_zeroed_rows(const Ctx& cx) {
    const auto& x0 = cx.x0;
    const auto& logits = cx.logits;
    const auto& want = cx.want;
    offload::HandoffConfig c = config();
    c.zero_rows_for_test = true;
    Run z = forward(kExperts / 2, c, logits, x0);
    CHECK(z.ok);
    CHECK(z.x.size() == want.size() && std::memcmp(z.x.data(), want.data(), want.size() * 4) != 0);
    double worst = 0;
    for (size_t i = 0; i < want.size() && i < z.x.size(); ++i) worst = std::max(worst, (double) std::fabs(z.x[i] - want[i]));
    CHECK(worst > 1.0);
    // and with every expert on the card the zeroing has nothing to zero
    Run zall = forward(kExperts, c, logits, x0);
    CHECK(zall.ok && std::memcmp(zall.x.data(), want.data(), want.size() * 4) == 0);
}

// falsifier (c): a copy queued without its gap wait fails the gap check (the check itself, on hand-built logs)
static void test_gap_check() {
    std::vector<Entry> bad = {{What::Record, 0, 0, 0, 0, 1, {}}, {What::CopyIn, 1, 7, 0, 1 << 20, -1, {}}};
    CHECK(!copies_follow_gap(bad, 1, 0));
    std::vector<Entry> good = {{What::Record, 0, 0, 0, 0, 1, {}}, {What::Wait, 1, 0, 0, 0, 1, {}}, {What::CopyIn, 1, 7, 0, 1 << 20, -1, {}}};
    CHECK(copies_follow_gap(good, 1, 0));
}

// padded slots: the blobs are smaller than their slots (the planner aligns a slot to 256 bytes), and the table says where each starts
static void test_padded_slots() {
    fake::RecDevice dev;
    offload::Spec spec = spec_for(8);
    spec.expert_bytes.assign((size_t) kLayers * kExperts, kBlob - 300);   // slots round up to 256: 50432 bytes for a 50388-byte blob
    offload::ExpertHomes homes(spec);
    CHECK(homes.slot_cap(0, 0) == 50432);
    offload::ExpertStream stream(dev, homes);
    CHECK(stream.open().ok);
    offload::HandoffConfig c = config();
    c.blob_bytes = kBlob - 300;
    offload::MoeHandoff h(dev, homes, stream, c);
    CHECK(h.open().ok);
    // a slot that cannot hold a blob is refused by name
    offload::HandoffConfig big = config();
    big.blob_bytes = 60000;
    offload::MoeHandoff h2(dev, homes, stream, big);
    const backend::Outcome o = h2.open();
    CHECK(!o.ok && o.why.find("slot") != std::string::npos && o.why.find("less than one blob") != std::string::npos);
}

// and a forward over padded slots gives the same rows
static void test_padded_forward(const Ctx& cx) {
    const auto& x0 = cx.x0;
    const auto& logits = cx.logits;
    const auto& want = cx.want;
    offload::HandoffConfig c = config();
    c.blob_bytes = kBlob;
    Run padded = forward(kExperts / 2, c, logits, x0, false, 300);
    CHECK(padded.ok && padded.x.size() == want.size() && std::memcmp(padded.x.data(), want.data(), want.size() * 4) == 0);
}

// a layer that did not run to its end leaves the hand-off half done (its router's event is alive): the layer is
// dropped, so the next one may begin and the model may be reset and used again (MoeHandoff::abort)
static void test_abort_after_a_failed_layer() {
    fake::RecDevice dev;
    offload::Spec sp = spec_for(kExperts / 2);   // half the experts on the card: the other half is the host's
    offload::ExpertHomes homes(sp);
    offload::ExpertStream stream(dev, homes);
    CHECK(stream.open().ok);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e)
            if (uint8_t* p = stream.ram_ptr(l, e)) {
                std::memset(p, 0, kBlob);
                p[0] = (uint8_t) (e + 1);
            }
    CHECK(stream.seed().ok);
    offload::HandoffConfig cfg = config();
    offload::MoeHandoff handoff(dev, homes, stream, cfg);
    CHECK(handoff.open().ok);
    backend::Buffer xb;
    std::vector<backend::Buffer> lb((size_t) kLayers);
    std::vector<float> x0((size_t) kRows * kEmbd, 0.5f), lg((size_t) kRows * kExperts, 0.0f);
    for (int r = 0; r < kRows; ++r)   // the router picks the highest logits: the experts the card does not hold
        for (int e = 0; e < kExperts; ++e) lg[(size_t) r * kExperts + (size_t) e] = (float) e;
    dev.alloc(x0.size() * 4, false, xb);
    dev.upload(xb, 0, x0.data(), x0.size() * 4, dev.queue());
    for (int l = 0; l < kLayers; ++l) {
        dev.alloc(lg.size() * 4, false, lb[(size_t) l]);
        dev.upload(lb[(size_t) l], 0, lg.data(), lg.size() * 4, dev.queue());
    }
    Span xs{xb, 0, (uint64_t) kRows * kEmbd, backend::Dtype::F32};
    Span ls{lb[0], 0, (uint64_t) kRows * kExperts, backend::Dtype::F32};
    // the host's experts fail: the layer does not run to its end
    offload::HostHooks h = hooks();
    h.compute = [](int, const std::vector<offload::HostPair>&, const float*, float*) -> backend::Outcome {
        return {false, "the host's experts failed"};
    };
    CHECK(handoff.begin(0, ls, xs, kRows).ok);
    CHECK(!handoff.serve(0, h).ok);
    // the failed layer is dropped: the next layer may begin, and the model may be reset and used again
    CHECK(handoff.begin(0, ls, xs, kRows).ok);
    offload::HostHooks good = hooks();
    CHECK(handoff.serve(0, good).ok);
    CHECK(handoff.finish().ok);
    for (backend::Buffer& b : lb) dev.free(b);
    dev.free(xb);
    CHECK(dev.book().freed_in_use == 0 && dev.book().order_violations == 0);
}

int main() {
    const Ctx c = make_ctx();
    test_placements(c);
    test_order(c);
    test_unordered_use(c);
    test_slow_device(c);
    test_never_fires(c);
    test_zeroed_rows(c);
    test_gap_check();
    test_padded_slots();
    test_padded_forward(c);
    test_abort_after_a_failed_layer();
    if (g_fail) return 1;
    std::printf("moe_handoff_test: ok\n");
    return 0;
}

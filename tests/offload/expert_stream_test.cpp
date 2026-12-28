// tests/offload/expert_stream_test.cpp - ExpertStream, the device half of the offload layer, over the recording device: what it
// issues and in which order (a promotion is its pieces on the copy queue behind the window's gap event and one record after the
// last; a fetch is one copy on the fetch queue and one wait on the compute queue), that the bytes arrive, that the table holds the
// (bank, offset) pairs ExpertHomes says, and that a failed copy lands nothing. No GPU: the recording device is the oracle for what
// was asked of the device; the same cases on a real device wait for a driver (none on this host).
#include "basalt/offload/expert_stream.hpp"
#include "recording_backend.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace basalt;
using offload::Where;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

#define CHECK_MSG(c, ...)                                                               \
    do {                                                                                \
        if (!(c)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);          \
            std::fprintf(stderr, __VA_ARGS__);                                          \
            std::fprintf(stderr, "\n");                                                 \
            ++g_fail;                                                                   \
        }                                                                               \
    } while (0)

namespace {

constexpr int kLayers = 2, kExperts = 8, kSlots = 2;
constexpr uint64_t kBlob = 3ull << 20;   // three pieces of core::policy::kPieceBytes

// the rule the stream must keep: every copy on the copy queue is behind a wait for the compute queue's latest gap record
bool copies_follow_gap(const std::vector<fake::Entry>& log, int copy_queue, int compute_queue) {
    int gap = -1;
    bool waited = false;
    for (const fake::Entry& e : log) {
        if (e.what == fake::What::Record && e.queue == compute_queue) {
            gap = e.event;
            waited = false;
        } else if (e.what == fake::What::Wait && e.queue == copy_queue && e.event == gap) {
            waited = true;
        } else if (e.what == fake::What::CopyIn && e.queue == copy_queue && !waited) {
            return false;
        }
    }
    return true;
}

offload::Spec make_spec() {
    offload::Spec spec;
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.card_slots = kSlots;
    spec.homes = offload::ExpertHomes::plan(offload::Budgets::all_in_ram(kExperts, kSlots));
    spec.expert_bytes.assign((size_t) kLayers * kExperts, kBlob);
    return spec;
}

void pattern(uint8_t* p, int layer, int expert) {
    for (uint64_t i = 0; i < kBlob; ++i) p[i] = (uint8_t) (layer * 37 + expert * 11 + i * 7 + (i >> 12));
}

// expert 5 of layer 0 misses twice within the window: admitted, a move into the slot of the expert used longest ago
offload::Moves one_promotion(offload::ExpertHomes& h) {
    const int32_t id = 5;
    offload::Lookup lk;
    h.begin_token(1);
    h.lookup(0, &id, 1, lk);
    h.stamp(0, lk);
    h.promote(0, lk);
    h.begin_token(2);
    h.lookup(0, &id, 1, lk);
    h.stamp(0, lk);
    return h.promote(0, lk);
}

}  // namespace

// the checker bites: a copy with no wait for the gap fails it
static void case_the_checker_bites() {
    std::vector<fake::Entry> bad = {{fake::What::Record, 0, 0, 0, 0, 1, {}}, {fake::What::CopyIn, 1, 7, 0, 1 << 20, -1, {}}};
    CHECK(!copies_follow_gap(bad, 1, 0));
    std::vector<fake::Entry> good = {{fake::What::Record, 0, 0, 0, 0, 1, {}}, {fake::What::Wait, 1, 0, 0, 0, 1, {}}, {fake::What::CopyIn, 1, 7, 0, 1 << 20, -1, {}}};
    CHECK(copies_follow_gap(good, 1, 0));
    std::vector<fake::Entry> stale = {{fake::What::Record, 0, 0, 0, 0, 1, {}}, {fake::What::Wait, 1, 0, 0, 0, 1, {}},
                                      {fake::What::Record, 0, 0, 0, 0, 2, {}}, {fake::What::CopyIn, 1, 7, 0, 1 << 20, -1, {}}};
    CHECK(!copies_follow_gap(stale, 1, 0));   // waiting for an older gap is not waiting for this one
}

// a promotion: pieces behind the gap, one record after the last, the bytes arrive, the placement lands
// the table: (bank, offset) per (layer, expert), zero off the card
static void check_published_table(fake::RecDevice& dev, offload::ExpertHomes& homes, offload::ExpertStream& stream) {
        dev.log.clear();
    CHECK(stream.publish().ok);
    CHECK(dev.sync().ok);
    std::vector<offload::TableEntry> t((size_t) kLayers * kExperts);
    CHECK(dev.download(stream.table(), 0, t.data(), t.size() * sizeof(offload::TableEntry), dev.queue()).ok);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) {
            const offload::Spot at = homes.where(l, e);
            const offload::TableEntry& te = t[(size_t) l * kExperts + e];
            if (at.where == Where::Card) CHECK(te.bank == (uint32_t) l + 1 && te.offset == stream.slot_offset(l, at.index));
            else CHECK(te.bank == 0 && te.offset == 0);
        }
    CHECK(t[5].bank == 1);   // expert 5 of layer 0 is on the card now
}

static void case_a_promotion() {
    fake::RecDevice dev;
    offload::ExpertHomes homes(make_spec());
    {
        offload::ExpertStream stream(dev, homes);
        CHECK(stream.open().ok);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) pattern(stream.ram_ptr(l, e), l, e);
        const offload::Moves mv = one_promotion(homes);
        CHECK(mv.size() == 1 && mv[0].expert == 5 && mv[0].from.where == Where::Ram);
        CHECK(!stream.carry(mv).ok);   // no gap marked yet: refused, nothing queued
        dev.log.clear();
        CHECK(stream.mark_gap().ok);
        CHECK(stream.carry(mv).ok);
        const int copy_q = dev.log.size() > 1 ? dev.log[1].queue : -1;   // the wait is the copy queue's first entry
        // [record gap on compute] [wait gap on copy] [3 pieces] [record on copy]
        CHECK(dev.log.size() == 6);
        if (dev.log.size() == 6) {
            CHECK(dev.log[0].what == fake::What::Record && dev.log[0].queue == 0);
            CHECK(dev.log[1].what == fake::What::Wait && dev.log[1].event == dev.log[0].event && copy_q != 0);
            for (int i = 2; i < 5; ++i) {
                CHECK(dev.log[(size_t) i].what == fake::What::CopyIn && dev.log[(size_t) i].queue == copy_q);
                CHECK(dev.log[(size_t) i].bytes == (1ull << 20));
                CHECK(dev.log[(size_t) i].off == dev.log[2].off + (uint64_t) (i - 2) * (1ull << 20));
            }
            CHECK(dev.log[5].what == fake::What::Record && dev.log[5].queue == copy_q);
        }
        CHECK(copies_follow_gap(dev.log, copy_q, 0));
        CHECK(homes.where(0, 5).where == Where::Ram);   // not landed until the copy is
        CHECK(stream.land(0).ok);
        CHECK(homes.where(0, 5).where == Where::Card && homes.where(0, 5).index == mv[0].to);
        std::vector<uint8_t> back(kBlob), want(kBlob);
        CHECK(dev.download(stream.bank(0), stream.slot_offset(0, mv[0].to), back.data(), kBlob, dev.queue()).ok);
        pattern(want.data(), 0, 5);
        CHECK(std::memcmp(back.data(), want.data(), kBlob) == 0);

        check_published_table(dev, homes, stream);
    }
    // destroyed with nothing queued under it and in order: no breach of the lifetime or the destroy order
    CHECK(dev.book().freed_in_use == 0 && dev.book().order_violations == 0 && dev.book().live_queues == 1);
}

// banks: a layer's slots are cut into banks no larger than the bound (a binding's range), a slot lies wholly in one, and the table's bank
// numbers are global (the layer's first bank, then the slot's)
static void case_banks() {
    fake::RecDevice dev;
    offload::ExpertHomes homes(make_spec());
    offload::ExpertStream stream(dev, homes, kBlob);   // one blob per bank
    CHECK(stream.open().ok);
    for (int l = 0; l < kLayers; ++l) CHECK(stream.bank_count(l) == kSlots);
    for (int l = 0; l < kLayers; ++l)
        for (int sl = 0; sl < kSlots; ++sl) {
            CHECK(stream.slot_bank(l, sl) == sl && stream.slot_offset(l, sl) == 0);
            CHECK(stream.bank(l, sl).bytes == kBlob);
        }
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) pattern(stream.ram_ptr(l, e), l, e);
    CHECK(stream.seed().ok);
    CHECK(dev.sync().ok);
    for (int sl = 0; sl < kSlots; ++sl) {   // the seeded experts 0 and 1 of layer 1 are in the two banks of layer 1
        std::vector<uint8_t> back(kBlob);
        CHECK(dev.download(stream.bank(1, sl), 0, back.data(), kBlob, dev.queue()).ok);
        std::vector<uint8_t> want(kBlob);
        pattern(want.data(), 1, homes.slot_owner(1, sl));
        CHECK(std::memcmp(back.data(), want.data(), kBlob) == 0);
    }
    CHECK(stream.publish().ok == false);   // no gap marked
    CHECK(stream.mark_gap().ok && stream.publish().ok && dev.sync().ok);
    std::vector<offload::TableEntry> t((size_t) kLayers * kExperts);
    CHECK(dev.download(stream.table(), 0, t.data(), t.size() * sizeof(offload::TableEntry), dev.queue()).ok);
    CHECK(t[(size_t) 0 * kExperts + 0].bank == 1 && t[(size_t) 0 * kExperts + 1].bank == 2);
    CHECK(t[(size_t) 1 * kExperts + 0].bank == 3 && t[(size_t) 1 * kExperts + 1].bank == 4);
    // a slot larger than the bound is refused by name
    fake::RecDevice dev2;
    offload::ExpertHomes homes2(make_spec());
    offload::ExpertStream tiny(dev2, homes2, kBlob - 256);
    const backend::Outcome o = tiny.open();
    CHECK(!o.ok && o.why.find("slot") != std::string::npos && o.why.find("bank") != std::string::npos);
}

// a fetch: one whole copy on the fetch queue, one record, and the compute queue waits for it
static void case_a_fetch() {
    fake::RecDevice dev;
    offload::ExpertHomes homes(make_spec());
    offload::ExpertStream stream(dev, homes);
    CHECK(stream.open().ok);
    pattern(stream.ram_ptr(1, 6), 1, 6);
    dev.log.clear();
    uint64_t at = 99;
    CHECK(stream.fetch(1, 6, at).ok);
    CHECK(at == 0);
    CHECK(dev.log.size() == 3);
    if (dev.log.size() == 3) {
        CHECK(dev.log[0].what == fake::What::CopyIn && dev.log[0].bytes == kBlob && dev.log[0].queue != 0);
        CHECK(dev.log[1].what == fake::What::Record && dev.log[1].queue == dev.log[0].queue);
        CHECK(dev.log[2].what == fake::What::Wait && dev.log[2].queue == 0 && dev.log[2].event == dev.log[1].event);
    }
    CHECK(!stream.fetch(1, 7, at).ok);   // the scratch is still in use until released
    CHECK(dev.sync().ok);
    std::vector<uint8_t> back(kBlob), want(kBlob);
    CHECK(dev.download(stream.scratch(), at, back.data(), kBlob, dev.queue()).ok);
    pattern(want.data(), 1, 6);
    CHECK(std::memcmp(back.data(), want.data(), kBlob) == 0);
    CHECK(stream.release_fetch().ok);
    CHECK(stream.fetch(1, 7, at).ok);
    {   // a copy that takes longer than the host waits: the scratch stays in use
        fake::Slow slow(50'000'000, 1'000'000);
        CHECK(!stream.release_fetch().ok);
        CHECK_MSG(!stream.fetch(1, 6, at).ok, "the scratch was given out while a copy into it runs");
    }
    CHECK(stream.release_fetch().ok);   // done by now: given back
    CHECK(stream.fetch(1, 6, at).ok);
}

// the experts copied ahead: behind the gap, found at lookup with no copy then, a wrong prediction wastes bandwidth only, places reused cleanly
// the experts copied ahead, a step at a time on one stream: each step starts from where the one before it left the places
struct AheadRig {
    fake::RecDevice dev;
    offload::ExpertHomes homes{make_spec()};
    offload::ExpertStream stream{dev, homes};
    int queued = -1;
    offload::ExpertStream::Located loc;

    AheadRig() {
        stream.set_ahead_places(4);
        CHECK(stream.open().ok);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) pattern(stream.ram_ptr(l, e), l, e);
    }

    // no gap marked: refused, nothing queued
    void refused_without_a_gap() {
    dev.log.clear();
    CHECK(!stream.carry_ahead(1, {4, 5}, queued).ok && queued == 0);   // no gap marked: refused, nothing queued
    int copies = 0;
    for (const fake::Entry& e : dev.log) copies += e.what == fake::What::CopyIn;
    CHECK(copies == 0);
    }

    // behind the gap: pieces, one record each
    void carry_behind_the_gap() {
    CHECK(stream.mark_gap().ok);
    // expert 0 of layer 1 is on the card (slots 0 and 1 hold experts 0 and 1): left alone; 4, 6 and 5 are RAM experts
    CHECK(stream.carry_ahead(1, {4, 0, 6, 5}, queued).ok);
    CHECK(queued == 3);
    int copy_q = -1, pieces = 0, records = 0;
    for (const fake::Entry& e : dev.log) {
        if (e.what == fake::What::CopyIn) { copy_q = e.queue; ++pieces; }
        if (e.what == fake::What::Record && e.queue != 0) ++records;
    }
    CHECK_MSG(pieces == 9 && records == 3, "pieces %d records %d", pieces, records);   // three blobs of three pieces, one record each
    CHECK(copy_q > 0 && copies_follow_gap(dev.log, copy_q, 0));
    CHECK(stream.ahead_stats().queued == 3 && stream.ahead_stats().bytes == 3 * kBlob);
    }

    // the lookup finds the blob ahead
    void lookup_finds_it_ahead() {
    // the lookup: the blob is found ahead; no copy is issued, the compute queue waits for the one that was
    dev.log.clear();
    CHECK(stream.locate(1, 6, loc).ok);
    CHECK(loc.ahead && loc.buf.id == stream.ahead_scratch().id);
    int waits_on_compute = 0;
    int copies = 0;
    for (const fake::Entry& e : dev.log) {
        copies += e.what == fake::What::CopyIn || e.what == fake::What::CopyDev || e.what == fake::What::CopyOut;
        waits_on_compute += e.what == fake::What::Wait && e.queue == 0;
    }
    CHECK_MSG(copies == 0 && waits_on_compute == 1, "at the lookup: %d copies, %d waits on the compute queue", copies, waits_on_compute);
    CHECK(stream.ahead_stats().served == 1 && stream.ahead_stats().fetched == 0);
    {
        std::vector<uint8_t> back(kBlob), want(kBlob);
        CHECK(dev.download(loc.buf, loc.offset, back.data(), kBlob, dev.queue()).ok);
        pattern(want.data(), 1, 6);
        CHECK(std::memcmp(back.data(), want.data(), kBlob) == 0);
    }
    }

    // a wrong prediction wastes places, and the next lookup fetches
    void a_wrong_prediction() {
    // a wrong prediction: the routing wants 2 and 3, none of the 3 copied ahead (6 was located, so it was used: its place is reusable)
    const int32_t truth[2] = {6, 3};
    stream.resolve_ahead(1, truth, 2);
    CHECK_MSG(stream.ahead_stats().wasted == 2, "wasted %lld", (long long) stream.ahead_stats().wasted);   // 4 and 5
    dev.log.clear();
    CHECK(stream.locate(1, 4, loc).ok && !loc.ahead && loc.buf.id == stream.scratch().id);   // not ahead any more: a fetch, a copy at lookup time
    CHECK(stream.ahead_stats().fetched == 1);
    int copies = 0;
    for (const fake::Entry& e : dev.log) copies += e.what == fake::What::CopyIn;
    CHECK(copies == 1);
    CHECK(stream.release_fetch().ok);
    }

    // the places are reused, and places waiting for their routing are not taken
    void places_are_reused() {
    // the places are reused: layer 0's experts 2..5 take all four, behind a new gap, each place holding its own expert's bytes
    dev.log.clear();
    CHECK(stream.mark_gap().ok);
    CHECK(stream.carry_ahead(0, {2, 3, 4, 5}, queued).ok && queued == 4);
    CHECK(copies_follow_gap(dev.log, dev.log.size() > 1 ? dev.log[1].queue : 1, 0));
    // places still waiting for their routing are not taken: all four are pending, a fifth finds none
    CHECK(stream.mark_gap().ok);
    int more = -1;
    CHECK(stream.carry_ahead(1, {7}, more).ok && more == 0);
    for (int e : {2, 3, 4, 5}) {
        CHECK(stream.locate(0, e, loc).ok && loc.ahead);
        std::vector<uint8_t> back(kBlob), want(kBlob);
        CHECK(dev.download(loc.buf, loc.offset, back.data(), kBlob, dev.queue()).ok);
        pattern(want.data(), 0, e);
        CHECK_MSG(std::memcmp(back.data(), want.data(), kBlob) == 0, "reused place of expert %d holds other bytes", e);
    }
    CHECK(stream.locate(1, 5, loc).ok && !loc.ahead);   // the old key is gone
    CHECK(stream.release_fetch().ok);
    // all four were read since the last gap: that gap does not cover the reads, so none is taken until another is marked
    CHECK_MSG(stream.carry_ahead(1, {7}, more).ok && more == 0, "a place was reused behind a gap older than its last read");
    CHECK(stream.mark_gap().ok && stream.carry_ahead(1, {7}, more).ok && more == 1);
    }
};

static void case_the_experts_copied_ahead() {
    AheadRig rig;
    rig.refused_without_a_gap();
    rig.carry_behind_the_gap();
    rig.lookup_finds_it_ahead();
    rig.a_wrong_prediction();
    rig.places_are_reused();
}

// a copy that fails lands nothing, and the error says so
static void case_a_copy_that_fails_lands() {
    fake::RecDevice dev;
    offload::ExpertHomes homes(make_spec());
    offload::ExpertStream stream(dev, homes);
    CHECK(stream.open().ok);
    const offload::Moves mv = one_promotion(homes);
    CHECK(mv.size() == 1);
    dev.book().fail_data_op = 2;   // the second piece
    CHECK(stream.mark_gap().ok && stream.carry(mv).ok);
    const backend::Outcome o = stream.land(0);
    CHECK(!o.ok);
    CHECK(o.why.find("injected device fault") != std::string::npos);
    CHECK(homes.where(0, 5).where == Where::Ram);
    CHECK(homes.where(0, mv[0].evicts).where == Where::Card);   // the victim keeps its slot
}

// the bandwidth probe: iters copies of the chunk on the copy queue, a rate
static void case_the_bandwidth_probe() {
    fake::RecDevice dev;
    backend::HostBuffer src;
    CHECK(dev.alloc_host(4ull << 20, src).ok);
    dev.log.clear();
    double gib = 0;
    CHECK(offload::stream_bandwidth(dev, src, 1ull << 20, 5, gib).ok);
    int copies = 0;
    for (const fake::Entry& e : dev.log) copies += e.what == fake::What::CopyIn && e.bytes == (1ull << 20);
    CHECK(copies == 5);
    CHECK(gib > 0);
    CHECK(!offload::stream_bandwidth(dev, src, 8ull << 20, 5, gib).ok);   // a chunk larger than the buffer is refused
    dev.free_host(src);
}

int main() {
    case_the_checker_bites();
    case_a_promotion();
    case_banks();
    case_a_fetch();
    case_the_experts_copied_ahead();
    case_a_copy_that_fails_lands();
    case_the_bandwidth_probe();







    if (g_fail) return 1;
    std::printf("expert_stream_test: ok\n");
    return 0;
}

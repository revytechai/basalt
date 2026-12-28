// tests/backend/vulkan_kv_banks_test.cpp - the sparse-attention cache in BANKS (#2901): K and V pools larger than one binding, split into banks of whole pages
// (KvBanks), through kv_append, qsa_attend_splitk and qsa_merge; and the selection's count written on the device by qsa_block_topk.
//   vulkan_kv_banks_test
// The check is exactness against the SINGLE pool: the same cells appended to a small contiguous pool (the table naming pages 0, 1, 2, ...) and to the banks
// (the table naming pages spread over every bank, the neighbours of each bank boundary among them, so a selection straddles banks), then the same selections
// attended: the pools' bytes at each page, the partials and the outputs must be IDENTICAL (the arithmetic reads the cells in the same order wherever a page
// lives). The big case is above maxStorageBufferRange (a pool no single binding can hold); the small-bank cases use banks of a few pages. Falsifiers: the
// banks' size off by one (a page at a boundary lands in the wrong place) in the append and in the attend.
#include "vulkan_test.hpp"

#include "kvqsa_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>

using namespace vkt;

namespace {

// the geometry of the case being run (set_geometry): a small one, and the real one of the model (head width 256, 24 query heads on 2 key/value heads: 12 share one)
int kKvHeads = 2, kHeads = 4, kHd = 64;
constexpr int kPage = 4, kCap = 208, kChunk = 64, kLogicalPages = 64, kRowsPerCall = 16;
float kScale = 0.125f;
void set_geometry(int kv_heads, int heads, int hd) {
    kKvHeads = kv_heads;
    kHeads = heads;
    kHd = hd;
    kScale = 1.0f / std::sqrt((float) hd);
}

uint64_t rowvals() { return (uint64_t) kKvHeads * kPage * kHd; }   // values of a page of one pool

Span make_span(Device& d, uint64_t bytes, uint64_t count, Dtype type) {
    Buffer b;
    const Outcome o = d.alloc((bytes + 3) / 4 * 4, false, b);
    if (!o.ok) { std::printf("FAIL: alloc %llu bytes: %s\n", (unsigned long long) bytes, o.why.c_str()); ++g_fail; }
    Span s;
    s.buf = b;
    s.count = count;
    s.dtype = type;
    return s;
}

struct Pools {
    bool q8 = false;
    Span k, v, ks, vs;        // the single pool (small), or the scales of the banks
    KvBanks banks;
    std::vector<Span> owned;
    void free_all(Device& d) {
        for (const Span& s : {k, v, ks, vs}) if (s.buf.bytes != 0) release(d, s);
        for (const Span& s : banks.k) release(d, s);
        for (const Span& s : banks.v) release(d, s);
    }
};

// the single pool of `pages` pages
Pools make_single(Device& d, bool q8, int pages) {
    Pools p;
    p.q8 = q8;
    const uint64_t n = (uint64_t) pages * rowvals();
    p.k = make_span(d, n * (q8 ? 1 : 2), n, q8 ? Dtype::U8 : Dtype::F16);
    p.v = make_span(d, n * (q8 ? 1 : 2), n, q8 ? Dtype::U8 : Dtype::F16);
    if (q8) {
        const uint64_t sn = n / 64;
        p.ks = make_span(d, sn * 2, sn, Dtype::F16);
        p.vs = make_span(d, sn * 2, sn, Dtype::F16);
    }
    return p;
}

// `total` pages in banks of `ppb` (the last may be short); the scales of the whole pool in one span each
Pools make_banked(Device& d, bool q8, int total, int ppb) {
    Pools p;
    p.q8 = q8;
    p.banks.pages_per_bank = ppb;
    for (int first = 0; first < total; first += ppb) {
        const uint64_t n = (uint64_t) std::min(ppb, total - first) * rowvals();
        p.banks.k.push_back(make_span(d, n * (q8 ? 1 : 2), n, q8 ? Dtype::U8 : Dtype::F16));
        p.banks.v.push_back(make_span(d, n * (q8 ? 1 : 2), n, q8 ? Dtype::U8 : Dtype::F16));
    }
    if (q8) {
        const uint64_t sn = (uint64_t) total * rowvals() / 64;
        p.ks = make_span(d, sn * 2, sn, Dtype::F16);
        p.vs = make_span(d, sn * 2, sn, Dtype::F16);
    }
    return p;
}

struct Fill { std::vector<float> k, v; };   // [cell][kv head][hd]

Outcome append_all(Device& d, const Pools& p, bool banked, const KvBanks* banks_override, const std::vector<int32_t>& table, const Fill& f, int cells) {
    Span table_s = upload_ints(d, table);
    Outcome o;
    for (int c0 = 0; c0 < cells && o.ok; c0 += kRowsPerCall) {
        const int rows = std::min(kRowsPerCall, cells - c0);
        std::vector<int32_t> pos((size_t) rows);
        std::iota(pos.begin(), pos.end(), c0);
        Span pos_s = upload_ints(d, pos);
        std::vector<float> kc(f.k.begin() + (size_t) c0 * kKvHeads * kHd, f.k.begin() + (size_t) (c0 + rows) * kKvHeads * kHd);
        std::vector<float> vc(f.v.begin() + (size_t) c0 * kKvHeads * kHd, f.v.begin() + (size_t) (c0 + rows) * kKvHeads * kHd);
        Span ks = upload_floats(d, kc), vs = upload_floats(d, vc);
        const KvBanks* use = banked ? (banks_override != nullptr ? banks_override : &p.banks) : nullptr;
        o = d.ops().kv_append(d, d.queue(), {.k_pool = banked ? Span{} : p.k, .v_pool = banked ? Span{} : p.v, .k_scale = p.q8 ? p.ks : Span{p.ks.buf, 0, 0, Dtype::F16}, .v_scale = p.q8 ? p.vs : Span{p.vs.buf, 0, 0, Dtype::F16}, .page_table = table_s, .pos = pos_s, .kcur = ks, .vcur = vs, .rows = rows, .n_head_kv = kKvHeads, .head_dim = kHd, .page_size = kPage, .banks = use});
        (void) d.sync();
        for (const Span& s : {pos_s, ks, vs}) release(d, s);
    }
    release(d, table_s);
    return o;
}

// page `phys` of the pool as bytes: K, V (codes), and the scales when int8
struct PageBytes { std::vector<uint8_t> k, v, ks, vs; };
PageBytes page_of(Device& d, const Pools& p, bool banked, int phys) {
    PageBytes out;
    const uint64_t eb = p.q8 ? 1 : 2, pb = rowvals() * eb;
    if (banked) {
        const int ppb = p.banks.pages_per_bank, b = phys / ppb, local = phys % ppb;
        out.k = read_bytes(d, p.banks.k[(size_t) b], (uint64_t) local * pb, pb);
        out.v = read_bytes(d, p.banks.v[(size_t) b], (uint64_t) local * pb, pb);
    } else {
        out.k = read_bytes(d, p.k, (uint64_t) phys * pb, pb);
        out.v = read_bytes(d, p.v, (uint64_t) phys * pb, pb);
    }
    if (p.q8) {
        const uint64_t sb = rowvals() / 64 * 2;
        out.ks = read_bytes(d, p.ks, (uint64_t) phys * sb, sb);
        out.vs = read_bytes(d, p.vs, (uint64_t) phys * sb, sb);
    }
    return out;
}

struct Attended { std::vector<float> out, partials; bool ok = true; std::string why; };

Attended attend(Device& d, const Pools& p, bool banked, const KvBanks* banks_override, const std::vector<int32_t>& table, const std::vector<int32_t>& sel, int n_q, const std::vector<float>& qv) {
    Attended r;
    Span table_s = upload_ints(d, table), sel_s = upload_ints(d, sel), q_s = upload_floats(d, qv);
    const uint64_t scratch = qsa_attend_scratch_floats(n_q, kCap, kChunk, kHeads, kHd);
    Span part = upload_floats(d, std::vector<float>(scratch, -3.0f)), out = upload_floats(d, std::vector<float>((size_t) n_q * kHeads * kHd, -5.0f));
    QsaAttendArgs a;
    a.q = q_s;
    a.k = banked ? Span{} : p.k;
    a.v = banked ? Span{} : p.v;
    a.banks = banked ? (banks_override != nullptr ? banks_override : &p.banks) : nullptr;
    a.k_scale = p.ks;
    a.v_scale = p.vs;
    a.page_table = table_s;
    a.sel = sel_s;
    a.partials = part;
    a.out = out;
    const AttendShape shape{.n_q = n_q, .n_head = kHeads, .n_head_kv = kKvHeads, .head_dim = kHd, .page_size = kPage, .cap = kCap, .chunk = kChunk, .scale = kScale, .int8 = p.q8};
    const Outcome o = attend_splitk_merge(d, a, shape);
    if (!o.ok) { r.ok = false; r.why = o.why; }
    else { r.out = download_floats(d, out); r.partials = download_floats(d, part); }
    (void) d.sync();
    for (const Span& s : {table_s, sel_s, q_s, part, out}) release(d, s);
    return r;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

// The pages of the logical table: the boundary neighbours of every bank first (adjacent logically, so a selection straddles), then others
std::vector<int32_t> spread_pages(int total, int ppb, int count, uint32_t seed) {
    std::vector<int32_t> pages;
    const auto add = [&](int p) {
        if (p >= 0 && p < total && std::find(pages.begin(), pages.end(), p) == pages.end() && (int) pages.size() < count) pages.push_back(p);
    };
    for (int b = 1; b * ppb < total; ++b) { add(b * ppb - 1); add(b * ppb); }
    add(0);
    add(total - 1);
    for (int b = 1; b * ppb < total; ++b) { add(b * ppb - 2); add(b * ppb + 1); }
    std::mt19937 rng(seed);
    while ((int) pages.size() < count) add((int) (rng() % (uint32_t) total));
    return pages;
}

// the case to run: the shape of the pools and what to falsify
struct Case {
    const char* label;
    bool q8;
    int total, ppb;
    bool identity, also_falsify_append;
};

/// What the parts of a case share: the device, the case, the two pools, the cells, the tables of pages and the selection.
struct KvCase {
    Device& d;
    const Case& c;
    Pools single{}, banked{};
    Fill f{};
    std::vector<int32_t> phys_big{}, phys_small{}, sel{};
    std::vector<float> qv{};
    int cells = 0, nbanks = 0, straddle = 0;
};

// the pools of the case and the tables of pages: the same cells in the single pool and in the banks
void make_the_pools(KvCase& k) {
    const int total = k.c.total, ppb = k.c.ppb;
    k.nbanks = (total + ppb - 1) / ppb;
    k.phys_big = k.c.identity ? std::vector<int32_t>((size_t) kLogicalPages) : spread_pages(total, ppb, kLogicalPages, 7u + (uint32_t) total);
    if (k.c.identity) std::iota(k.phys_big.begin(), k.phys_big.end(), 0);
    k.phys_small.assign((size_t) kLogicalPages, 0);
    std::iota(k.phys_small.begin(), k.phys_small.end(), 0);
    k.cells = kLogicalPages * kPage;
    k.f.k = random_floats((size_t) k.cells * kKvHeads * kHd, -2.0f, 2.0f, 11);
    k.f.v = random_floats((size_t) k.cells * kKvHeads * kHd, -2.0f, 2.0f, 12);
    k.single = make_single(k.d, k.c.q8, kLogicalPages);
    k.banked = make_banked(k.d, k.c.q8, total, ppb);
    CHECK_MSG(k.banked.banks.k.size() == (size_t) k.nbanks && k.nbanks <= kMaxKvBanks, "%s: %d banks", k.c.label, k.nbanks);
    Outcome o = append_all(k.d, k.single, false, nullptr, k.phys_small, k.f, k.cells);
    CHECK_MSG(o.ok, "%s: single append: %s", k.c.label, o.why.c_str());
    o = append_all(k.d, k.banked, true, nullptr, k.phys_big, k.f, k.cells);
    CHECK_MSG(o.ok, "%s: banked append: %s", k.c.label, o.why.c_str());
}

// the bytes of every logical page: the banks' pages are the single pool's
void the_pages_of_the_case(KvCase& k) {
    int bad_pages = 0;
    k.straddle = 0;
    for (int i = 0; i < kLogicalPages; ++i) {
        const PageBytes a = page_of(k.d, k.single, false, i), b = page_of(k.d, k.banked, true, k.phys_big[(size_t) i]);
        if (a.k != b.k || a.v != b.v || a.ks != b.ks || a.vs != b.vs) ++bad_pages;
        if (i > 0 && k.phys_big[(size_t) i] / k.c.ppb != k.phys_big[(size_t) i - 1] / k.c.ppb) ++k.straddle;
    }
    CHECK_MSG(bad_pages == 0, "%s: %d of %d logical pages differ from the single pool's", k.c.label, bad_pages, kLogicalPages);
    CHECK_MSG(k.c.identity || k.straddle > 0, "%s: no neighbouring logical pages lie in different banks", k.c.label);
}

// the attend: two queries, one over 200 cells drawn from every page, one over 20; the banked attend against the single pool's
void the_attend_of_the_case(KvCase& k, Attended& ref, Attended& got, bool& eq) {
    std::mt19937 rng(5);
    k.sel.assign((size_t) 2 * (1 + kCap), 0);
    std::vector<int> all((size_t) k.cells);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    for (int qi = 0; qi < 2; ++qi) {
        const int n = qi == 0 ? 200 : 20;
        std::vector<int> pick(all.begin() + qi * 7, all.begin() + qi * 7 + n);
        std::sort(pick.begin(), pick.end());
        k.sel[(size_t) qi * (1 + kCap)] = n;
        for (int j = 0; j < n; ++j) k.sel[(size_t) qi * (1 + kCap) + 1 + j] = pick[(size_t) j];
    }
    k.qv = random_floats((size_t) 2 * kHeads * kHd, -1.0f, 1.0f, 13);
    ref = attend(k.d, k.single, false, nullptr, k.phys_small, k.sel, 2, k.qv);
    got = attend(k.d, k.banked, true, nullptr, k.phys_big, k.sel, 2, k.qv);
    CHECK_MSG(ref.ok && got.ok, "%s: attend: %s %s", k.c.label, ref.why.c_str(), got.why.c_str());
    eq = false;
    if (ref.ok && got.ok) {
        eq = same_bits(ref.out, got.out) && same_bits(ref.partials, got.partials);
        CHECK_MSG(eq, "%s: the banked attend differs from the single pool's", k.c.label);
        double mx = 0;
        for (float x : ref.out) mx = std::max(mx, (double) std::fabs(x));
        CHECK_MSG(mx > 1e-3, "%s: the reference output is all zero", k.c.label);
        // a selection that lies wholly in one page's neighbour pair of banks: every selected cell is read, so the bank boundary is crossed
        std::printf("%s: %s pool, %d pages in %d bank(s) of %d, %d of %d neighbouring logical pages in different banks: the pages' bytes, the partials and the outputs are %s the single pool's\n", k.c.label,
                    k.c.q8 ? "int8" : "fp16", k.c.total, k.nbanks, k.c.ppb, k.straddle, kLogicalPages - 1, eq ? "identical to" : "DIFFERENT FROM");
    }
}

// falsifier: an off-by-one at a bank boundary. The first page of each bank after the first is named as the last page of the bank before (the page table
// one short at the boundary): the cells there are read from, and written to, the wrong place, and the comparison with the single pool must see it
void the_falsifier_of_the_case(KvCase& k, const Attended& ref) {
    if (k.nbanks <= 1) return;
    std::vector<int32_t> wrong = k.phys_big;
    int moved = 0;
    for (int32_t& p : wrong)
        if (p > 0 && p % k.c.ppb == 0) { --p; ++moved; }
    CHECK_MSG(moved > 0, "%s: no page at the start of a bank", k.c.label);
    const Attended bad = attend(k.d, k.banked, true, nullptr, wrong, k.sel, 2, k.qv);
    const bool differs = bad.ok && !same_bits(ref.out, bad.out);
    CHECK_MSG(differs, "%s: falsifier: a page table one short at the bank boundary gave the same output", k.c.label);
    std::printf("%s: falsifier, %d page(s) named one short at a bank boundary: the attend's output %s\n", k.c.label, moved, differs ? "moves" : "DOES NOT MOVE");
    if (k.c.also_falsify_append) {
        Pools fresh = make_banked(k.d, k.c.q8, k.c.total, k.c.ppb);
        Outcome o = append_all(k.d, fresh, true, nullptr, wrong, k.f, k.cells);
        int differ = 0;
        if (o.ok)
            for (int i = 0; i < kLogicalPages; ++i) {
                const PageBytes a = page_of(k.d, k.single, false, i), b = page_of(k.d, fresh, true, k.phys_big[(size_t) i]);
                if (a.k != b.k || a.v != b.v) ++differ;
            }
        CHECK_MSG(o.ok && differ > 0, "%s: falsifier: the same table in the append left every page where it belongs", k.c.label);
        std::printf("%s: falsifier, the same table in the append: %d of %d pages differ from the single pool's\n", k.c.label, differ, kLogicalPages);
        fresh.free_all(k.d);
    }
}

// a page past the banks is not resident: nothing is written, a read gives zeros
void the_page_past_the_banks(KvCase& k) {
    if (k.c.identity) return;
    std::vector<int32_t> t = k.phys_big;
    t[0] = k.c.total + 5;
    Outcome ob = append_all(k.d, k.banked, true, nullptr, t, k.f, kPage);
    CHECK_MSG(ob.ok, "%s: append to a page past the banks: %s", k.c.label, ob.why.c_str());
    std::vector<int32_t> one((size_t) 2 * (1 + kCap), 0);
    one[0] = 1;
    one[1] = 1;   // cell 1: logical page 0
    const Attended z = attend(k.d, k.banked, true, nullptr, t, one, 2, k.qv);
    CHECK_MSG(z.ok, "%s: attend over a page past the banks: %s", k.c.label, z.why.c_str());
    bool zeros = z.ok;
    for (size_t i = 0; z.ok && i < (size_t) kHeads * kHd; ++i) zeros = zeros && z.out[i] == 0.0f;
    CHECK_MSG(zeros, "%s: a read of a page past the banks is not zeros", k.c.label);
}

// one case: the single pool against the banks, bytes and attend, with the falsifiers
void run_case(Device& d, const Case& c) {
    KvCase k{d, c};
    make_the_pools(k);
    the_pages_of_the_case(k);
    Attended ref, got;
    bool eq = false;
    the_attend_of_the_case(k, ref, got, eq);
    the_falsifier_of_the_case(k, ref);
    the_page_past_the_banks(k);
    k.single.free_all(d);
    k.banked.free_all(d);
}

// the sizes of a pool above one binding: the bytes of a page in fp16 and in int8, and the pages a bank of it holds
struct BigPool {
    uint64_t page_bytes_fp16, page_bytes_q8;
    int ppb16, ppbq8;
};

// the pool above one binding, in banks of three quarters of the range: the fp16 case and the int8 one, and the sizes they worked out. The range is at most
// 512 MiB here: above it the banks would take gigabytes of this machine.
BigPool big_pool_cases(Device& d, uint64_t range, const char* label, const char* int8_label) {
    BigPool bp;
    bp.page_bytes_fp16 = rowvals() * 2;
    bp.page_bytes_q8 = rowvals();
    bp.ppb16 = (int) (range * 3 / 4 / bp.page_bytes_fp16);
    bp.ppbq8 = (int) (range * 3 / 4 / bp.page_bytes_q8);
    run_case(d, Case{label, false, bp.ppb16 * 3, bp.ppb16, false, false});
    run_case(d, Case{int8_label, true, bp.ppbq8 * 2, bp.ppbq8, false, false});
    return bp;
}

void refusals(Device& d, uint64_t range) {
    Pools p = make_banked(d, false, 8, 2);   // 4 banks
    const std::vector<int32_t> table(kLogicalPages, 0);
    std::vector<int32_t> sel((size_t) 1 + kCap, 0);
    sel[0] = 1;
    const std::vector<float> qv = random_floats((size_t) kHeads * kHd, -1.0f, 1.0f, 3);
    {
        KvBanks b = p.banks;
        b.k.push_back(b.k[0]);
        b.v.push_back(b.v[0]);
        const Attended r = attend(d, p, true, &b, table, sel, 1, qv);
        CHECK(!r.ok && has(r.why, "bank") && has(r.why, std::to_string(kMaxKvBanks).c_str()));
        std::printf("too many banks: %s\n", r.why.c_str());
    }
    {
        KvBanks b = p.banks;
        b.v.pop_back();
        const Attended r = attend(d, p, true, &b, table, sel, 1, qv);
        CHECK(!r.ok && has(r.why, "bank"));
        std::printf("k and v with different bank counts: %s\n", r.why.c_str());
    }
    {
        KvBanks b = p.banks;
        b.pages_per_bank = 0;
        const Attended r = attend(d, p, true, &b, table, sel, 1, qv);
        CHECK(!r.ok && has(r.why, "pages_per_bank"));
        std::printf("pages_per_bank zero: %s\n", r.why.c_str());
        b = p.banks;
        b.pages_per_bank = 3;   // a bank span holds 2 pages: 3 pages a bank would reach past it
        const Attended r2 = attend(d, p, true, &b, table, sel, 1, qv);
        CHECK(!r2.ok && has(r2.why, "pages_per_bank"));
        std::printf("pages_per_bank above what a bank holds: %s\n", r2.why.c_str());
        b = p.banks;
        b.pages_per_bank = 1;   // off by one the other way: the banks hold 2 pages each
        const Attended r3 = attend(d, p, true, &b, table, sel, 1, qv);
        CHECK(!r3.ok && has(r3.why, "pages_per_bank"));
        std::printf("pages_per_bank one short of what the banks hold: %s\n", r3.why.c_str());
    }
    {
        // a bank above one binding. Which limit refuses first depends on the device: a driver whose allocation limit is under its binding range (a GB10 with NVIDIA's driver: range
        // 4294967295, allocation 4292870144) cannot even make a buffer above the range, and says so at the allocation; one with room gives the op's refusal of the range
        const basalt::backend::BindingLimit lim = basalt::backend::binding_limit(d.desc().caps);
        const uint64_t elems = range / 2 + 2048;   // fp16 elements: above one binding's range
        const uint64_t bytes = elems * 2;
        const uint64_t alloc_cap = d.desc().caps.max_buffer_bytes;   // the most one allocation holds
        if (alloc_cap != 0 && bytes > alloc_cap) {
            Buffer over;
            const Outcome ao = d.alloc(bytes, false, over);
            CHECK_MSG(!ao.ok && has(ao.why, "maxMemoryAllocationSize"), "an allocation of %llu bytes over this device's limit (%s): %s", (unsigned long long) bytes, lim.names.c_str(), ao.why.c_str());
            std::printf("a bank above one binding cannot be allocated here (the %s binds first): %s\n", lim.names.c_str(), ao.why.c_str());
        } else {
            Span big = make_span(d, bytes, elems, Dtype::F16);
            KvBanks b;
            b.k = {big};
            b.v = {big};
            b.pages_per_bank = (int) (elems / rowvals());
            const Attended r = attend(d, p, true, &b, table, sel, 1, qv);
            CHECK_MSG(!r.ok && has(r.why, "maxStorageBufferRange"), "the binding range is the limit that binds on this device (%s): %s", lim.names.c_str(), r.why.c_str());
            std::printf("a bank above one binding: %s\n", r.why.c_str());
            release(d, big);
        }
    }
    p.free_all(d);
}

void topk_counts(Device& d) {
    constexpr int nq = 3, max_blocks = 130, cap = 64, iblk = 4;
    const std::vector<float> sc = random_floats((size_t) nq * max_blocks, -1.0f, 1.0f, 21);
    const std::vector<int32_t> steps = {9, 10, 2, 64,   499, 500, 125, 64,   63, 64, 16, 64};
    Span dsc = upload_floats(d, sc), dst = upload_ints(d, steps);
    Span ids_a = upload_ints(d, std::vector<int32_t>((size_t) nq * cap, -9)), ids_b = upload_ints(d, std::vector<int32_t>((size_t) nq * cap, -9));
    Span counts = upload_ints(d, std::vector<int32_t>(nq, -7));
    Outcome o = d.ops().qsa_block_topk(d, d.queue(), {.scores = dsc, .steps = dst, .ids = ids_a, .nq = nq, .max_blocks = max_blocks, .cap = cap, .idx_block = iblk, .counts = Span{}});
    CHECK_MSG(o.ok, "qsa_block_topk without counts: %s", o.why.c_str());
    o = d.ops().qsa_block_topk(d, d.queue(), {.scores = dsc, .steps = dst, .ids = ids_b, .nq = nq, .max_blocks = max_blocks, .cap = cap, .idx_block = iblk, .counts = counts});
    CHECK_MSG(o.ok, "qsa_block_topk with counts: %s", o.why.c_str());
    const std::vector<int32_t> c = download_ints(d, counts);
    const int expect[nq] = {10, 64, 64};
    for (int i = 0; i < nq; ++i) CHECK_MSG(c[(size_t) i] == expect[i], "query %d: count %d, expected %d", i, c[(size_t) i], expect[i]);
    CHECK(download_ints(d, ids_a) == download_ints(d, ids_b));
    std::printf("qsa_block_topk counts: %d, %d, %d (n_kv 10, 500, 64 at width 64); the ids are those of the run without counts\n", c[0], c[1], c[2]);
    // a count span too short, and one of the wrong type
    Span shortc = upload_ints(d, std::vector<int32_t>(2, 0));
    o = d.ops().qsa_block_topk(d, d.queue(), {.scores = dsc, .steps = dst, .ids = ids_b, .nq = nq, .max_blocks = max_blocks, .cap = cap, .idx_block = iblk, .counts = shortc});
    CHECK(!o.ok && has(o.why, "counts"));
    std::printf("a counts span of two for three queries: %s\n", o.why.c_str());
    Span wrongt = upload_floats(d, std::vector<float>(nq, 0));
    o = d.ops().qsa_block_topk(d, d.queue(), {.scores = dsc, .steps = dst, .ids = ids_b, .nq = nq, .max_blocks = max_blocks, .cap = cap, .idx_block = iblk, .counts = wrongt});
    CHECK(!o.ok && has(o.why, "counts"));
    for (const Span& s : {dsc, dst, ids_a, ids_b, counts, shortc, wrongt}) release(d, s);
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    const OpTable& t = dev.ops();
    if (!op_present(dev, t.kv_append && t.qsa_attend_splitk && t.qsa_merge && t.qsa_block_topk, "kv_append, qsa_attend_splitk, qsa_merge, qsa_block_topk")) return finish("vulkan_kv_banks_test");
    const uint64_t range = dev.limits().maxStorageBufferRange;
    std::printf("maxStorageBufferRange %llu MiB\n", (unsigned long long) (range >> 20));
    // small banks: whole pages, the last short; identity and scattered tables
    run_case(dev, Case{"small banks (identity)", false, kLogicalPages, kLogicalPages / 4, true, true});
    run_case(dev, Case{"small banks (scattered)", false, 100, 28, false, true});
    run_case(dev, Case{"small banks int8 (scattered)", true, 100, 28, false, true});
    // a pool above one binding: banks of three quarters of the range; skipped (stated) when the range is so large the pool would take gigabytes
    if (range <= (512ull << 20)) {
        const BigPool bp = big_pool_cases(dev, range, "big pool", "big pool int8");
        CHECK((uint64_t) bp.ppb16 * 3 * bp.page_bytes_fp16 > range);
        CHECK((uint64_t) bp.ppbq8 * 2 * bp.page_bytes_q8 > range * 3 / 2 - 1);
    } else {
        std::printf("the big-pool cases are skipped: maxStorageBufferRange is above 512 MiB (the banks would take gigabytes of this machine)\n");
    }
    // the real geometry: head width 256, 24 query heads on 2 key/value heads (12 query heads to a kv head), fp16 and int8
    set_geometry(2, 24, 256);
    run_case(dev, Case{"real geometry, small banks", false, 100, 28, false, true});
    run_case(dev, Case{"real geometry, small banks int8", true, 100, 28, false, true});
    if (range <= (512ull << 20)) {
        const BigPool bp = big_pool_cases(dev, range, "real geometry, big pool", "real geometry, big pool int8");
        CHECK((uint64_t) bp.ppb16 * 3 * bp.page_bytes_fp16 > range);
    }
    set_geometry(2, 4, 64);
    refusals(dev, range);
    topk_counts(dev);
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work");
    return finish("vulkan_kv_banks_test");
}

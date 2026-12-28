// tests/backend/vulkan_attend_lanes_test.cpp - decode attention's partials with an invocation a (cell, query head) (qsa_attend_lanes.comp, qsa_attend_splitk_lanes) against the engine's
// shader (qsa_attend_splitk.comp), BIT FOR BIT: the whole partials buffer (values, maxima, sums, the empty chunks and the guard floats around them) from the same bindings.
//   vulkan_attend_lanes_test
// Covered: f16 and int8 pools; 0 to 2051 selected cells, every count from 0 to 130 among them; chunks of 64 and 128 cells; one query row and many (T > 1), each with its own selection;
// 1 to 16 query heads to a kv head and every head width; one pool and banks; pages that are not resident; pools, query, selection, table and partials that start inside their buffers.
// Falsifiers: the same mathematical sums taken in another order must NOT give the same bits, or the inputs could not show a reordered sum. For the score chain the dims of the query and
// of K are reversed together; for the softmax and the value sums the selection is shuffled (its reverse gives the softmax tree the same pairs, so the same sum).
#include "vk_ops_common.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>

using namespace vkt;

namespace {

constexpr int kPage = 4, kCells = 2400, kPages = kCells / kPage;
constexpr float kFill = -7.0f;
constexpr uint64_t kGuard = 5;   // floats before and after the partials that no shader may touch

struct Shape { int heads, kv_heads, hd; };

Span upload_raw(Device& d, const std::vector<uint8_t>& bytes, Dtype type, uint64_t offset, uint64_t count) {
    Buffer b;
    Outcome o = d.alloc((bytes.size() + 3) / 4 * 4, false, b);
    if (o.ok) o = d.upload(b, 0, bytes.data(), bytes.size(), d.queue());
    CHECK_MSG(o.ok, "upload: %s", o.why.c_str());
    Span s;
    s.buf = b;
    s.offset = offset;
    s.count = count;
    s.dtype = type;
    return s;
}
Span shifted(Span s, uint64_t by) {   // the span without its first `by` elements
    s.offset += by;
    s.count -= by;
    return s;
}

// Pools of random values. f16: every magnitude from the subnormals to 2; int8: every code (-128 too) with a scale of its own per 64 values.
struct Pools {
    bool int8 = false;
    std::vector<uint8_t> k, v, ks, vs;
};
Pools make_pools(const Shape& s, bool int8, uint32_t seed) {
    Pools p;
    p.int8 = int8;
    std::mt19937 rng(seed);
    const size_t rows = (size_t) kPages * s.kv_heads * kPage, values = rows * s.hd;
    for (std::vector<uint8_t>* pool : {&p.k, &p.v}) {
        pool->resize(values * (int8 ? 1 : 2));
        if (int8) {
            for (uint8_t& b : *pool) b = (uint8_t) rng();
        } else {
            for (size_t i = 0; i < values; ++i) {
                const uint32_t r = rng();
                const uint16_t exponent = (uint16_t) ((r >> 16) % 16 == 0 ? (r >> 20) % 16 : 11 + (r >> 20) % 5);   // mostly 2^-4 to 2, one in 16 anywhere below
                const uint16_t half = (uint16_t) ((r & 0x83FFu) | (exponent << 10));
                std::memcpy(&(*pool)[i * 2], &half, 2);
            }
        }
    }
    if (int8)
        for (std::vector<uint8_t>* scales : {&p.ks, &p.vs}) {
            scales->resize(rows * (s.hd / 64) * 2);
            std::uniform_real_distribution<float> dist(0.001f, 0.01f);
            for (size_t i = 0; i < scales->size() / 2; ++i) {
                const uint16_t half = to_half(dist(rng));
                std::memcpy(&(*scales)[i * 2], &half, 2);
            }
        }
    return p;
}
// each row's values in reverse (the int8 scales' groups too)
void reverse_dims(std::vector<uint8_t>& pool, size_t row_values, size_t value_bytes) {
    for (size_t row = 0; row < pool.size(); row += row_values * value_bytes)
        for (size_t a = 0, b = row_values - 1; a < b; ++a, --b)
            for (size_t i = 0; i < value_bytes; ++i) std::swap(pool[row + a * value_bytes + i], pool[row + b * value_bytes + i]);
}

struct DevPools {
    std::vector<Span> k, v;   // one span, or the banks
    Span ks, vs;
    int pages_per_bank = 0;
};
// `lead` elements stand before each span: halves of an f16 pool, words of an int8 one (its codes start on a word)
DevPools upload_pools(Device& dev, const Shape& s, const Pools& p, int banks, uint64_t lead) {
    DevPools d;
    const size_t value_bytes = p.int8 ? 1 : 2, page_values = (size_t) s.kv_heads * kPage * s.hd;
    d.pages_per_bank = (kPages + banks - 1) / banks;
    for (int which = 0; which < 2; ++which) {
        const std::vector<uint8_t>& pool = which == 0 ? p.k : p.v;
        for (int b = 0; b < banks; ++b) {
            const size_t first = (size_t) b * d.pages_per_bank * page_values, last = std::min((size_t) (b + 1) * d.pages_per_bank, (size_t) kPages) * page_values;
            const uint64_t before = p.int8 ? 4 * lead : lead;
            std::vector<uint8_t> bytes(before * value_bytes, 0x11);
            bytes.insert(bytes.end(), pool.begin() + (long) (first * value_bytes), pool.begin() + (long) (last * value_bytes));
            (which == 0 ? d.k : d.v).push_back(upload_raw(dev, bytes, p.int8 ? Dtype::U8 : Dtype::F16, before, last - first));
        }
    }
    if (p.int8) {
        d.ks = upload_raw(dev, p.ks, Dtype::F16, 0, p.ks.size() / 2);
        d.vs = upload_raw(dev, p.vs, Dtype::F16, 0, p.vs.size() / 2);
    }
    return d;
}
void free_pools(Device& dev, DevPools& d) {
    for (std::vector<Span>* list : {&d.k, &d.v})
        for (Span& s : *list) dev.free(s.buf);
    for (Span* s : {&d.ks, &d.vs})
        if (s->buf.bytes != 0) dev.free(s->buf);
}

std::vector<int32_t> page_table(uint32_t seed, bool holes) {
    std::vector<int32_t> t(kPages);
    std::iota(t.begin(), t.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(t.begin(), t.end(), rng);
    if (holes)
        for (int i = 0; i < kPages; i += 7) t[(size_t) i] = i % 2 == 0 ? -1 : kPages + i;   // not resident, and past the pool
    return t;
}
std::vector<int32_t> selection(int count, uint32_t seed) { return ascending_selection(count, seed, kCells); }   // ascending, with gaps

enum class Which { Engine, Lanes };
struct Case {
    Shape shape;
    int chunk = 64, cap = 1;
    float scale = 0.0625f;
    bool int8 = false, use_banks = false;
    uint64_t lead = 0;   // elements before the query, the selection and the table
};

// The partials of one call, guards included; empty when the op refused.
std::vector<float> run(VulkanDevice& dev, Which which, const Case& c, const DevPools& pools, const std::vector<float>& q, const std::vector<std::vector<int32_t>>& sels,
                       const std::vector<int32_t>& table) {
    const int n_q = (int) sels.size();
    std::vector<int32_t> sel(c.lead + (size_t) n_q * (1 + c.cap), 0), tab(c.lead, -9);
    for (int i = 0; i < n_q; ++i) {
        int32_t* row = &sel[c.lead + (size_t) i * (1 + c.cap)];
        row[0] = (int32_t) sels[(size_t) i].size();
        std::copy(sels[(size_t) i].begin(), sels[(size_t) i].end(), row + 1);
    }
    tab.insert(tab.end(), table.begin(), table.end());
    std::vector<float> lead_q(c.lead, NAN);
    lead_q.insert(lead_q.end(), q.begin(), q.end());
    const uint64_t need = qsa_attend_scratch_floats(n_q, c.cap, c.chunk, c.shape.heads, c.shape.hd);
    Span sq = upload_floats(dev, lead_q), ss = upload_ints(dev, sel), st = upload_ints(dev, tab), part = upload_floats(dev, std::vector<float>(need + 2 * kGuard, kFill));
    KvBanks banks;
    banks.k = pools.k;
    banks.v = pools.v;
    banks.pages_per_bank = pools.pages_per_bank;
    QsaAttendArgs a;
    a.q = shifted(sq, c.lead); a.sel = shifted(ss, c.lead); a.page_table = shifted(st, c.lead); a.partials = shifted(part, kGuard);
    a.k = pools.k[0]; a.v = pools.v[0]; a.k_scale = pools.ks; a.v_scale = pools.vs;
    a.banks = c.use_banks ? &banks : nullptr;
    a.n_q = n_q; a.n_head = c.shape.heads; a.n_head_kv = c.shape.kv_heads; a.head_dim = c.shape.hd; a.page_size = kPage; a.cap = c.cap; a.chunk = c.chunk; a.scale = c.scale; a.int8 = c.int8;
    const Outcome o = which == Which::Lanes ? qsa_attend_splitk_lanes(dev, dev.queue(), a) : dev.ops().qsa_attend_splitk(dev, dev.queue(), a);
    CHECK_MSG(o.ok, "%s: %s", which == Which::Lanes ? "lanes" : "engine", o.why.c_str());
    std::vector<float> got = o.ok ? download_floats(dev, part) : std::vector<float>();
    (void) dev.sync();
    for (Span* s : {&sq, &ss, &st, &part}) dev.free(s->buf);
    return got;
}

size_t bits_apart(const std::vector<float>& a, const std::vector<float>& b, size_t from, size_t to, size_t* first = nullptr) {
    size_t n = 0;
    for (size_t i = from; i < to; ++i)
        if (std::memcmp(&a[i], &b[i], 4) != 0 && n++ == 0 && first != nullptr) *first = i;
    return n;
}

size_t g_floats = 0, g_cases = 0;

// both shaders over one case; what differs is named: the values, the maxima or the sums, of which row, chunk and head
std::vector<float> compare(VulkanDevice& dev, const std::string& what, const Case& c, const DevPools& pools, const std::vector<float>& q, const std::vector<std::vector<int32_t>>& sels,
                           const std::vector<int32_t>& table) {
    const std::vector<float> want = run(dev, Which::Engine, c, pools, q, sels, table), got = run(dev, Which::Lanes, c, pools, q, sels, table);
    if (want.empty() || got.size() != want.size()) { ++g_fail; return want; }
    ++g_cases;
    g_floats += want.size() - 2 * kGuard;
    const size_t chunks = (size_t) qsa_attend_chunks(c.cap, c.chunk), marks = chunks * c.shape.heads, values = marks * c.shape.hd, block = values + 2 * marks;
    size_t apart[3] = {0, 0, 0}, first = 0;
    for (size_t row = 0; row < sels.size(); ++row) {
        const size_t at = kGuard + row * block, edge[4] = {at, at + values, at + values + marks, at + block};
        for (int part = 0; part < 3; ++part) apart[part] += bits_apart(want, got, edge[part], edge[part + 1], first == 0 ? &first : nullptr);
    }
    // the guards: no shader may write outside the partials, the engine's nor the lanes'
    const std::vector<float> fill(want.size(), kFill);
    const bool lanes_guards = bits_apart(got, fill, 0, kGuard) == 0 && bits_apart(got, fill, got.size() - kGuard, got.size()) == 0;
    const bool engine_guards = bits_apart(want, fill, 0, kGuard) == 0 && bits_apart(want, fill, want.size() - kGuard, want.size()) == 0;
    CHECK_MSG(lanes_guards, "%s: a float outside the partials was written (the lanes')", what.c_str());
    CHECK_MSG(engine_guards, "%s: a float outside the partials was written (the engine's)", what.c_str());
    CHECK_MSG(apart[0] + apart[1] + apart[2] == 0, "%s: %zu of %zu floats differ (values %zu, maxima %zu, sums %zu); the first, at %zu: %.9g for the engine's %.9g", what.c_str(),
              apart[0] + apart[1] + apart[2], want.size() - 2 * kGuard, apart[0], apart[1], apart[2], first - kGuard, got[first], want[first]);
    return want;
}

std::string name_of(const Case& c, const char* what) {
    return std::string(c.int8 ? "int8 " : "f16 ") + std::to_string(c.shape.heads) + "/" + std::to_string(c.shape.kv_heads) + " heads x " + std::to_string(c.shape.hd) + ", chunk " +
           std::to_string(c.chunk) + ", " + what;
}

void parity(VulkanDevice& dev, const Shape& shape, bool int8, bool model_shape) {
    Case c;
    c.shape = shape;
    c.int8 = int8;
    c.scale = 1.0f / std::sqrt((float) shape.hd);
    const size_t q_row = (size_t) shape.heads * shape.hd;
    const Pools host = make_pools(shape, int8, 11 + (uint32_t) shape.heads);
    DevPools pools = upload_pools(dev, shape, host, 1, 0);
    const std::vector<int32_t> table = page_table(5, false);
    for (const int chunk : {64, 128}) {
        c.chunk = chunk;
        // one row a count, in one call: every count up to two chunks and past them
        std::vector<std::vector<int32_t>> sels;
        for (int n = 0; n <= 130; n += model_shape ? 1 : 13) sels.push_back(selection(n, 1000 + (uint32_t) n));
        c.cap = 130;
        compare(dev, name_of(c, "a row a count from 0 to 130"), c, pools, random_floats(sels.size() * q_row, -1.0f, 1.0f, 21), sels, table);
        // one row, the counts of a decode step
        c.cap = 2051;
        for (const int n : model_shape ? std::vector<int>{1, 2, 63, 64, 65, 70, 256, 1024, 1025, 2050, 2051} : std::vector<int>{70, 2051})
            compare(dev, name_of(c, (std::to_string(n) + " cells").c_str()), c, pools, random_floats(q_row, -1.0f, 1.0f, 22 + (uint32_t) n), {selection(n, (uint32_t) n)}, table);
    }
    c.chunk = 64;
    // four rows of wide selections, one empty; then scores in the hundreds, whose weights reach 0
    const std::vector<std::vector<int32_t>> four = {selection(2051, 31), {}, selection(1, 32), selection(777, 33)};
    compare(dev, name_of(c, "four rows of 2051, 0, 1 and 777 cells"), c, pools, random_floats(4 * q_row, -1.0f, 1.0f, 34), four, table);
    compare(dev, name_of(c, "scores in the hundreds"), c, pools, random_floats(4 * q_row, -400.0f, 400.0f, 35), four, table);
    compare(dev, name_of(c, "pages that are not resident"), c, pools, random_floats(4 * q_row, -1.0f, 1.0f, 36), four, page_table(6, true));
    free_pools(dev, pools);
    // three banks, and every span starting inside its buffer (at an odd element of a word)
    for (const uint64_t lead : {(uint64_t) 0, (uint64_t) 1, (uint64_t) 3}) {
        Case b = c;
        b.use_banks = true;
        b.lead = lead;
        pools = upload_pools(dev, shape, host, 3, lead);
        compare(dev, name_of(b, ("three banks, " + std::to_string(lead) + " elements before each span").c_str()), b, pools, random_floats(4 * q_row, -1.0f, 1.0f, 37), four, page_table(7, true));
        free_pools(dev, pools);
    }
}

// Sums in another order give other bits on these inputs, so a reordered sum in the shader cannot pass by luck.
void falsifiers(VulkanDevice& dev, bool int8) {
    Case c;
    c.shape = {16, 2, 256};
    c.int8 = int8;
    c.cap = 70;
    const size_t q_row = (size_t) c.shape.heads * c.shape.hd, marks = (size_t) qsa_attend_chunks(c.cap, c.chunk) * c.shape.heads, values = marks * c.shape.hd;
    Pools host = make_pools(c.shape, int8, 41);
    std::vector<float> q = random_floats(q_row, -1.0f, 1.0f, 42);
    const std::vector<int32_t> cells = selection(64, 43);   // one chunk: a shuffled selection has the same cells in it
    const std::vector<int32_t> table = page_table(44, false);
    DevPools pools = upload_pools(dev, c.shape, host, 1, 0);
    const std::vector<float> base = run(dev, Which::Lanes, c, pools, q, {cells}, table);
    std::vector<int32_t> mixed = cells;
    std::mt19937 rng(45);
    std::shuffle(mixed.begin(), mixed.end(), rng);
    const std::vector<float> back = run(dev, Which::Lanes, c, pools, q, {mixed}, table);
    free_pools(dev, pools);
    reverse_dims(host.k, (size_t) c.shape.hd, int8 ? 1 : 2);
    if (int8) reverse_dims(host.ks, (size_t) c.shape.hd / 64, 2);
    reverse_dims(host.v, (size_t) c.shape.hd, int8 ? 1 : 2);
    if (int8) reverse_dims(host.vs, (size_t) c.shape.hd / 64, 2);
    for (size_t h = 0; h < (size_t) c.shape.heads; ++h) std::reverse(q.begin() + (long) (h * c.shape.hd), q.begin() + (long) ((h + 1) * c.shape.hd));
    pools = upload_pools(dev, c.shape, host, 1, 0);
    const std::vector<float> dims = run(dev, Which::Lanes, c, pools, q, {cells}, table);
    free_pools(dev, pools);
    if (base.empty() || back.empty() || dims.empty()) return;
    const size_t at = kGuard, heads = (size_t) c.shape.heads;
    const size_t scores = bits_apart(base, dims, at + values, at + values + heads);                               // the maxima of chunk 0
    const size_t sums = bits_apart(base, back, at + values + marks, at + values + marks + heads);                 // the softmax sums
    const size_t vals = bits_apart(base, back, at, at + heads * c.shape.hd);                                      // the value sums
    std::printf("falsifiers, %s: the score chain backwards moves %zu of %zu maxima, the cells shuffled %zu of %zu softmax sums and %zu of %zu value sums\n", int8 ? "int8" : "f16", scores, heads,
                sums, heads, vals, heads * c.shape.hd);
    CHECK(scores > 0);
    CHECK(sums > 0);
    CHECK(vals > heads * c.shape.hd / 4);
    CHECK_MSG(bits_apart(base, back, at + values, at + values + heads) == 0, "the maxima do not depend on the cells' order");
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (!op_present(dev, dev.ops().qsa_attend_splitk != nullptr, "qsa_attend_splitk")) return 1;
    const std::string why = qsa_attend_lanes_refusal(dev);
    if (!why.empty()) {
        std::printf("SKIP: %s\n", why.c_str());
        return kSkipExit;
    }
    // Qwen4-35B-A3B's shape first; then more than 8 heads to a kv head, one head to one, and the other widths
    const std::vector<Shape> shapes = {{16, 2, 256}, {24, 2, 256}, {16, 1, 128}, {6, 2, 192}, {2, 2, 64}};
    for (const bool int8 : {false, true}) {
        for (size_t i = 0; i < shapes.size(); ++i) parity(dev, shapes[i], int8, i == 0);
        falsifiers(dev, int8);
    }
    std::printf("%zu cases, %zu floats compared bit for bit\n", g_cases, g_floats);
    return finish("vulkan_attend_lanes_test");
}

// tests/backend/moe_experts_checks.hpp - what the coded NVFP4 experts (moe_code.comp, moe_experts_mma.comp) must do, as checks on a Runner: the backend's own op, or the shaders on a bare Vulkan
// device. No device code here. Each check returns the number of failures and prints one line; `check_all` runs them in this order:
//   grouping  every (row, expert) pair's hidden row and output byte for byte the same alone and in windows of 2, 4, 5, 8, 16 and 64 rows, and with the rows in another order; the experts lie in two
//             banks. The comparison itself is tried on a result with one bit changed.
//   codes     a code is an integer of -127 to 127; code x scale is the engine's rounded activation bit for bit; a rounded row coded again gives the same codes and scales
//   decode    all 256 scale codes x all 16 weight codes, in gate, up and down: down exact against the table in double, gate and up the plain form's bits (one product an output: nothing to round)
//   error     against the same product in double: the root mean square at most kRmsRatio of the plain form's, the largest error at most kWorstRatio of it. The measure itself is tried on a run
//             whose experts are swapped.
//   exact     sixteen products under one weight scale are summed without a rounding, for every scale code, the largest weight and activation codes and every kind of signs: against integers
//   wide      jobs of 1 to the most pairs the kernel takes, and one more pair than that: every pair's bits are the pair's alone; with a small job last in the buffers and jobs that start at any pair
//   guards    a bad expert id, a bank or an offset outside, a row past the activation, an infinity in a row: NaN (not finite) for those pairs and the others' bits untouched
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace moe_experts_check {

inline constexpr int kTopK = 8, kGroupMax = 16;   // kGroupMax: the plain kernels' widest group, and that of every check but `wide`
inline constexpr double kRmsRatio = 2.0, kWorstRatio = 2.0;   // the rule for the matrix kernel, whose one accumulator adds 32 terms in a chain where the plain kernel has a tree: at most twice its error

/// One layer's call: the banks of blobs, the experts' table, moe_plan's integers and the rows.
struct Layer {
    int n_embd = 0, n_ff = 0, rows = 0, pairs = 0;
    const std::vector<std::vector<uint8_t>>* banks = nullptr;
    std::vector<int32_t> table;   ///< [experts][2]: bank, byte offset
    uint64_t blob_bytes = 0;
    std::vector<int32_t> plan;    ///< moe_plan's layout: [P] expert, [P][2] job (first, count), [P][2] (row, pair)
    std::vector<float> x;         ///< [rows][n_embd]
    float limit = 0.0f;
    int group_max = kGroupMax;
    int experts() const { return (int) table.size() / 2; }
};
struct Result {
    std::vector<float> h, y;   ///< h [sorted place][n_ff], y [pair][n_embd]
};
enum class Form { Plain, Coded };

struct Runner {
    virtual ~Runner() = default;
    /// The most pairs of a group the coded kernel takes.
    virtual int widest() const = 0;
    /// The layer in one form: every output buffer is filled with NaN before it.
    virtual bool run(Form form, const Layer& layer, Result& out, std::string& why) = 0;
    /// `rows` rows of n values: the engine's rounded f32 values, and the coding pass's codes and block scales as f32.
    virtual bool code(const std::vector<float>& x, int rows, int n, std::vector<float>& rounded, std::vector<float>& codes, std::vector<float>& scales, std::string& why) = 0;
};

inline int fail(const char* what, const std::string& why) {
    std::printf("FAIL %s: %s\n", what, why.c_str());
    return 1;
}
inline bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// ---- the blobs
struct Geometry {
    int n_embd, n_ff;
    size_t gu_row() const { return (size_t) n_embd / 64 * 36; }
    size_t d_row() const { return (size_t) n_ff / 64 * 36; }
    size_t at(int mat) const { return (size_t) mat * gu_row() * (size_t) n_ff; }   ///< gate, up, down
    size_t tail() const { return at(2) + d_row() * (size_t) n_embd; }
    size_t bytes() const { return tail() + 16; }
};

inline double ue4m3(uint32_t code) {
    code &= 0x7F;
    if (code == 0 || code == 0x7F) return 0.0;
    const uint32_t e = (code >> 3) & 15, m = code & 7;
    return (e == 0 ? m * 0.001953125 : std::ldexp(1.0 + m / 8.0, (int) e - 7)) * 0.5;
}
inline double fp4_twice(uint32_t n) {
    static const double v[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    return (n & 8) != 0 ? -v[n & 7] : v[n & 7];
}
/// The weight at value i of a matrix row.
inline double weight(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i / 64) * 36;
    const int sub = i % 64 / 16, j = i % 16;
    const uint8_t byte = blk[4 + sub * 8 + j % 8];
    return fp4_twice(j < 8 ? byte & 15u : byte >> 4) * ue4m3(blk[sub]);
}
inline void set_weight(uint8_t* row, int i, uint8_t code) {
    uint8_t& byte = row[(size_t) (i / 64) * 36 + 4 + (size_t) (i % 64 / 16) * 8 + (size_t) (i % 16 % 8)];
    byte = i % 16 < 8 ? (uint8_t) ((byte & 0xF0) | code) : (uint8_t) ((byte & 0x0F) | (code << 4));
}
inline void set_scales(uint8_t* row, int n, uint8_t code) {
    for (int b = 0; b < n / 64; ++b)
        for (int s = 0; s < 4; ++s) row[(size_t) b * 36 + (size_t) s] = code;
}
inline void set_tail(uint8_t* blob, const Geometry& g, float gate, float up, float down) {
    const float t[4] = {gate, up, down, 0.0f};
    std::memcpy(blob + g.tail(), t, sizeof t);
}
/// Random codes; a block's scales within a few binades of each other, as a pack's are, and tails like a pack's.
inline void random_blob(uint8_t* blob, const Geometry& g, std::mt19937& rng) {
    for (size_t o = 0; o < g.tail(); o += 36) {
        const uint32_t e = 9 + rng() % 5;
        for (int s = 0; s < 4; ++s) blob[o + (size_t) s] = (uint8_t) (((e + rng() % 2) << 3) | (rng() % 8));
        for (size_t i = 4; i < 36; ++i) blob[o + i] = (uint8_t) rng();
    }
    std::uniform_real_distribution<float> t(5e-5f, 3e-4f);
    set_tail(blob, g, t(rng), t(rng), t(rng));
}

/// `blobs` random blobs, the even ones in bank 0 and the odd ones in bank 1.
struct Pool {
    Geometry g;
    std::vector<std::vector<uint8_t>> banks = std::vector<std::vector<uint8_t>>(2);
    std::vector<int32_t> table;
    Pool(Geometry geometry, int blobs, uint32_t seed) : g(geometry) {
        std::mt19937 rng(seed);
        for (int b = 0; b < blobs; ++b) {
            std::vector<uint8_t>& bank = banks[(size_t) b % 2];
            table.push_back(b % 2);
            table.push_back((int32_t) bank.size());
            bank.resize(bank.size() + g.bytes());
            random_blob(blob(b), g, rng);
        }
    }
    uint8_t* blob(int b) { return &banks[(size_t) table[(size_t) b * 2]][(size_t) table[(size_t) b * 2 + 1]]; }
    const uint8_t* blob(int b) const { return &banks[(size_t) table[(size_t) b * 2]][(size_t) table[(size_t) b * 2 + 1]]; }
};

// ---- the plan: moe_plan's integers (offload/pair_plan.hpp): the pairs sorted stably by expert, jobs of at most 16
struct Plan {
    std::vector<int32_t> ints;
    std::vector<int> order;   ///< sorted place -> pair
    std::map<int, int> sizes;
};
inline Plan plan_of(const std::vector<int>& expert, int group_max = kGroupMax) {
    const size_t P = expert.size();
    Plan p;
    p.ints.assign(5 * P, 0);
    for (size_t i = 0; i < P; ++i) p.order.push_back((int) i);
    std::stable_sort(p.order.begin(), p.order.end(), [&](int a, int b) { return expert[(size_t) a] < expert[(size_t) b]; });
    size_t room = 0;
    for (size_t s = 0; s < P;) {
        size_t t = s;
        while (t < P && expert[(size_t) p.order[t]] == expert[(size_t) p.order[s]] && t - s < (size_t) group_max) ++t;
        p.ints[P + 2 * room] = (int32_t) s;
        p.ints[P + 2 * room + 1] = (int32_t) (t - s);
        ++room;
        ++p.sizes[(int) (t - s)];
        for (; s < t; ++s) {
            p.ints[s] = expert[(size_t) p.order[s]];
            p.ints[3 * P + 2 * s] = p.order[s] / kTopK;
            p.ints[3 * P + 2 * s + 1] = p.order[s];
        }
    }
    return p;
}

// ---- 64 rows of activations and their experts: two experts nearly every row takes, the others by chance, so that groups of 1 to 16 pairs occur
struct Rows {
    static constexpr int kRows = 64;
    int n;
    std::vector<float> x;
    std::vector<int> expert;   ///< [64][8]
    Rows(int n_embd, int blobs, uint32_t seed) : n(n_embd) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        x.resize((size_t) kRows * (size_t) n);
        for (int r = 0; r < kRows; ++r) {
            const float size = std::exp(0.7f * normal(rng));
            for (int i = 0; i < n; ++i) x[(size_t) r * (size_t) n + (size_t) i] = size * normal(rng) * (rng() % 200 == 0 ? 12.0f : 1.0f);
            std::vector<int> e;
            if (rng() % 6 != 0) e.push_back(3);
            if (rng() % 6 != 0) e.push_back(blobs - 2);
            while (e.size() < (size_t) kTopK) {
                const int c = (int) (rng() % (uint32_t) (rng() % 2 ? blobs / 3 : blobs));
                if (std::find(e.begin(), e.end(), c) == e.end()) e.push_back(c);
            }
            std::shuffle(e.begin(), e.end(), rng);
            expert.insert(expert.end(), e.begin(), e.end());
        }
    }
    static int other(int r) { return (r * 37 + 11) % kRows; }   ///< a second order of the rows
    Layer window(const Pool& p, int first, int rows, bool shuffled, Plan& plan) const {
        Layer l;
        std::vector<int> e;
        for (int r = first; r < first + rows; ++r) {
            const int at = shuffled ? other(r) : r;
            l.x.insert(l.x.end(), x.begin() + (ptrdiff_t) at * n, x.begin() + (ptrdiff_t) (at + 1) * n);
            e.insert(e.end(), expert.begin() + (ptrdiff_t) at * kTopK, expert.begin() + (ptrdiff_t) (at + 1) * kTopK);
        }
        plan = plan_of(e);
        l.n_embd = p.g.n_embd; l.n_ff = p.g.n_ff; l.rows = rows; l.pairs = rows * kTopK;
        l.banks = &p.banks; l.table = p.table; l.blob_bytes = p.g.bytes(); l.plan = plan.ints;
        return l;
    }
};

inline bool finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(v[i])) return false;
    return true;
}

// ---- grouping
struct Alone {   // every pair's results computed in a window of one row
    std::vector<float> h, y;
};
/// The pairs of a window whose bytes are not those of `alone`, or that are not finite.
inline int differing(const Layer& l, const Plan& p, const Result& r, const Alone& alone, int first, bool shuffled) {
    int bad = 0;
    const size_t F = (size_t) l.n_ff, H = (size_t) l.n_embd;
    for (size_t s = 0; s < (size_t) l.pairs; ++s) {
        const size_t pair = (size_t) p.order[s], row = (size_t) first + pair / kTopK;
        const size_t at = (shuffled ? (size_t) Rows::other((int) row) : row) * kTopK + pair % kTopK;
        const float *h = &r.h[s * F], *y = &r.y[pair * H];
        bad += !(finite(h, F) && finite(y, H) && same_bits(h, &alone.h[at * F], F) && same_bits(y, &alone.y[at * H], H));
    }
    return bad;
}
inline int check_grouping(Runner& run, const Pool& pool, const Rows& rows, float limit) {
    const size_t F = (size_t) pool.g.n_ff, H = (size_t) pool.g.n_embd;
    Alone alone{std::vector<float>(Rows::kRows * kTopK * F), std::vector<float>(Rows::kRows * kTopK * H)};
    std::string why;
    Plan p;
    Result r;
    for (int first = 0; first < Rows::kRows; ++first) {
        Layer l = rows.window(pool, first, 1, false, p);
        l.limit = limit;
        if (!run.run(Form::Coded, l, r, why)) return fail("grouping", why);
        for (size_t s = 0; s < kTopK; ++s) {
            const size_t at = (size_t) first * kTopK + (size_t) p.order[s];
            std::memcpy(&alone.h[at * F], &r.h[s * F], F * 4);
            std::memcpy(&alone.y[at * H], &r.y[(size_t) p.order[s] * H], H * 4);
        }
    }
    struct Window { int rows; bool shuffled; };
    int bad = 0, compared = 0;
    std::map<int, int> sizes;
    for (const Window w : {Window{1, false}, Window{2, false}, Window{4, false}, Window{5, false}, Window{8, false}, Window{16, false}, Window{64, false}, Window{16, true}, Window{64, true}})
        for (int first = 0; first + w.rows <= Rows::kRows; first += w.rows == 1 ? 16 : w.rows) {   // (a window of one row again: the same bits twice)
            Layer l = rows.window(pool, first, w.rows, w.shuffled, p);
            l.limit = limit;
            if (!run.run(Form::Coded, l, r, why)) return fail("grouping", why);
            const int d = differing(l, p, r, alone, first, w.shuffled);
            if (d != 0 && bad == 0) std::printf("  grouping: the first difference is in a window of %d rows from row %d%s\n", w.rows, first, w.shuffled ? ", in another order" : "");
            bad += d;
            compared += l.pairs;
            for (const auto& s : p.sizes) sizes[s.first] += s.second;
        }
    // the comparison sees one bit
    Layer l = rows.window(pool, 0, 64, true, p);
    uint32_t bits;
    float& v = r.y[(size_t) 77 * H + 5];
    std::memcpy(&bits, &v, 4);
    bits ^= 1u;
    std::memcpy(&v, &bits, 4);
    const int seen = differing(l, p, r, alone, 0, true);
    std::printf("%s grouping: %d of %d pairs differ from the pair alone (groups of %d sizes, 1 to %d pairs; two banks); one bit changed: %d pair seen\n", bad == 0 && seen == 1 ? "ok  " : "FAIL", bad, compared, (int) sizes.size(),
                sizes.rbegin()->first, seen);
    return (bad != 0) + (seen != 1) + (sizes.size() < 8 || sizes.rbegin()->first != kGroupMax ? fail("grouping", "the windows do not hold enough group sizes") : 0);
}

// ---- wide groups: pairs of one row each, so that a run may be longer than a row has experts
/// `runs`: how many pairs each expert has, in the order of the experts.
inline int check_wide_runs(Runner& run, const Pool& pool, const std::vector<int>& runs, uint32_t seed, int& pairs_seen) {
    const size_t F = (size_t) pool.g.n_ff, H = (size_t) pool.g.n_embd;
    std::vector<int> expert;
    for (size_t e = 0; e < runs.size(); ++e) expert.insert(expert.end(), (size_t) runs[e], (int) e);
    const size_t P = expert.size();
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::shuffle(expert.begin(), expert.end(), rng);
    std::vector<float> x(P * H);
    for (float& v : x) v = normal(rng);
    const auto layer = [&](const std::vector<int>& e, size_t first, int group_max, Plan& p) {
        p = plan_of(e, group_max);
        Layer l;
        l.n_embd = pool.g.n_embd; l.n_ff = pool.g.n_ff; l.rows = l.pairs = (int) e.size();
        l.banks = &pool.banks; l.table = pool.table; l.blob_bytes = pool.g.bytes(); l.plan = p.ints; l.group_max = group_max;
        for (size_t s = 0; s < e.size(); ++s) l.plan[3 * e.size() + 2 * s] = p.order[s];   // here a pair is a row of its own
        l.x.assign(x.begin() + (ptrdiff_t) (first * H), x.begin() + (ptrdiff_t) ((first + e.size()) * H));
        return l;
    };
    Plan p, one;
    Result r, a;
    std::string why;
    if (!run.run(Form::Coded, layer(expert, 0, run.widest(), p), r, why)) return fail("wide", why);
    std::vector<size_t> place(P);
    for (size_t s = 0; s < P; ++s) place[(size_t) p.order[s]] = s;
    int bad = 0;
    for (size_t i = 0; i < P; ++i) {
        if (!run.run(Form::Coded, layer({expert[i]}, i, 1, one), a, why)) return fail("wide", why);
        bad += !(finite(a.y.data(), H) && same_bits(&r.h[place[i] * F], a.h.data(), F) && same_bits(&r.y[i * H], a.y.data(), H));
    }
    pairs_seen += (int) P;
    return bad;
}
inline int check_wide(Runner& run, const Pool& pool) {
    const int W = run.widest();
    int bad = 0, pairs = 0;
    // each width at a run's start that is no multiple of 4 (after a run of 1), the last job of the buffers a small one
    for (const std::vector<int>& runs : {std::vector<int>{1, 15, 16, 17, 3}, std::vector<int>{1, W - 1, 3}, std::vector<int>{1, W, 3}, std::vector<int>{1, W + 1, 3}, std::vector<int>{2, 2 * W + 5, 1}})
        bad += check_wide_runs(run, pool, runs, 31u + (uint32_t) runs.size() + (uint32_t) runs[1], pairs);
    std::printf("%s wide: %d of %d pairs differ from the pair alone, in jobs of up to %d pairs\n", bad == 0 ? "ok  " : "FAIL", bad, pairs, W);
    return bad != 0;
}

// ---- exact: gate is 64 in every output, so SwiGLU gives 64 x up without a rounding (exp(-64) vanishes beside 1); up is sixteen products of a weight of +-6 (twice-E2M1 12) and a code of +-127
/// The product of a row that is the first or the second of block 0.
inline int exact_group(int r) { return r % 2 * 16; }
/// The sign the i-th product of row r takes, by the kind of the row.
inline int exact_sign(int r, int i, std::mt19937& rng) {
    const int kind = r / 128 % 4;
    if (kind == 0) return 1;
    if (kind == 1) return i % 2 ? -1 : 1;
    if (kind == 2) return i < 8 ? 1 : -1;
    return rng() % 2 ? 1 : -1;
}
/// The blob of the exact case: the gate's scales are 1.0, the up's a code, and the signs the products take.
inline void exact_blob(const Geometry& g, uint8_t* blob, std::vector<int>& sign, std::mt19937& rng) {
    for (int r = 0; r < g.n_ff; ++r) {
        uint8_t *gate = blob + g.at(0) + (size_t) r * g.gu_row(), *up = blob + g.at(1) + (size_t) r * g.gu_row();
        set_scales(gate, g.n_embd, 0x40);   // 1.0
        set_weight(gate, 32, 1);            // twice-E2M1 1 times the halved scale 1.0: a weight of 1 at the first value of block 1
        set_scales(up, g.n_embd, (uint8_t) (r % 128));
        for (int i = 0; i < 16; ++i) {
            const int s = exact_sign(r, i, rng);
            sign[(size_t) r * 16 + (size_t) i] = s;
            set_weight(up, exact_group(r) + i, s > 0 ? 7 : 15);
        }
    }
    set_tail(blob, g, 1.0f, 1.0f, 1.0f);
}
/// The layer of the exact case: one group of kGroupMax pairs of one expert.
inline void exact_layer(const Geometry& g, const std::vector<std::vector<uint8_t>>& banks, Layer& l) {
    const int P = kGroupMax;
    l.n_embd = g.n_embd; l.n_ff = g.n_ff; l.rows = l.pairs = P;
    l.banks = &banks; l.table = {0, 0}; l.blob_bytes = g.bytes();
    l.plan = plan_of(std::vector<int>((size_t) P, 0)).ints;
    for (int s = 0; s < P; ++s) l.plan[(size_t) (3 * P + 2 * s)] = s;
    l.x.assign((size_t) P * (size_t) g.n_embd, 0.0f);
}
/// The codes of the exact case: 127 in every block (its scale is 1), and the gate's 64 at the end of every row.
inline void exact_codes(Layer& l, std::vector<int>& code, std::mt19937& rng) {
    const int P = kGroupMax;
    code.assign((size_t) P * 32, 0);
    for (int p = 0; p < P; ++p) {
        float* x = &l.x[(size_t) p * (size_t) l.n_embd];
        for (int i = 0; i < 32; ++i) {
            code[(size_t) p * 32 + (size_t) i] = p == 0 ? 127 : p == 1 ? -127 : p == 2 ? (i % 2 ? -127 : 127) : i == p ? 127 : (int) (rng() % 255) - 127;   // 127 in every block: its scale is 1
            x[i] = (float) code[(size_t) p * 32 + (size_t) i];
        }
        x[32] = 64.0f;
        x[33] = 127.0f;   // block 1's largest value, under a weight of 0: its scale is 1 too
    }
}
/// The sums of the exact case: the products of the codes, against what the kernel wrote.
inline int exact_sums(const Geometry& g, const Result& r, const std::vector<int>& sign, const std::vector<int>& code, int& largest) {
    const int P = kGroupMax;
    int bad = 0;
    largest = 0;
    for (int p = 0; p < P; ++p)
        for (int o = 0; o < g.n_ff; ++o) {
            int sum = 0;   // in units of half the scale: twice-E2M1 is 12
            for (int i = 0; i < 16; ++i) sum += 12 * sign[(size_t) o * 16 + (size_t) i] * code[(size_t) p * 32 + (size_t) (exact_group(o) + i)];
            const double scale = ue4m3((uint32_t) (o % 128)), want = 64.0 * sum * scale;
            if (scale != 0.0) largest = std::max(largest, std::abs(sum));
            bad += !((double) r.h[(size_t) p * (size_t) g.n_ff + (size_t) o] == want);
        }
    return bad;
}
inline int check_exact(Runner& run, Geometry g) {
    std::vector<std::vector<uint8_t>> banks(1, std::vector<uint8_t>(g.bytes()));
    uint8_t* blob = banks[0].data();
    std::mt19937 rng(77);
    std::vector<int> sign((size_t) g.n_ff * 16);
    exact_blob(g, blob, sign, rng);
    Layer l;
    exact_layer(g, banks, l);
    std::vector<int> code;
    exact_codes(l, code, rng);
    Result r;
    std::string why;
    if (!run.run(Form::Coded, l, r, why)) return fail("exact", why);
    int largest = 0;
    const int bad = exact_sums(g, r, sign, code, largest);
    const bool good = bad == 0 && largest == 12 * 127 * 16;
    std::printf("%s exact: %d of %d sums of sixteen products differ from the integers' (128 scale codes, sums up to %d units)\n", good ? "ok  " : "FAIL", bad, kGroupMax * g.n_ff, largest);
    return !good;
}

// ---- codes
inline int check_codes(Runner& run) {
    const int rows = 24, n = 512;
    std::mt19937 rng(8);
    std::normal_distribution<float> normal;
    std::vector<float> x((size_t) rows * (size_t) n);
    for (size_t i = 0; i < x.size(); ++i) {
        const int kind = (int) (i / 32 % 6);
        x[i] = kind == 0 ? 0.0f : kind == 1 ? std::ldexp(normal(rng), -9) : kind == 2 ? std::ldexp(normal(rng), 14) : kind == 3 ? (rng() % 9 == 0 ? normal(rng) : 0.0f) : normal(rng);
    }
    std::vector<float> rounded, codes, scales, again, codes2, scales2;
    std::string why;
    if (!run.code(x, rows, n, rounded, codes, scales, why) || !run.code(rounded, rows, n, again, codes2, scales2, why)) return fail("codes", why);
    int range = 0, product = 0, twice = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        range += !(std::fabs(codes[i]) <= 127.0f && codes[i] == std::rint(codes[i]));
        const float v = codes[i] == 0.0f ? 0.0f : codes[i] * scales[i / 32];
        product += !same_bits(&v, &rounded[i], 1);
        twice += codes2[i] != codes[i] || !same_bits(&scales2[i / 32], &scales[i / 32], 1);
    }
    const bool good = range == 0 && product == 0 && twice == 0;
    std::printf("%s codes: of %zu values %d are not integers of -127 to 127, %d times their scale are not the rounded activation, %d change when a rounded row is coded again\n", good ? "ok  " : "FAIL", x.size(), range, product, twice);
    return !good;
}

// ---- decode: 16 pairs of one expert, pair p with one value alone in its row (at 17 p: every place in a 16-value group, and both groups of a block), one product an output
inline int lone(int p) { return 17 * p; }
/// `all` names the matrix that holds every scale code (row r: r % 256) with every weight code (value i: (i + r / 256) % 16); the others are plain: gate 4 x 1.0 and an up that leaves pair p's hidden
/// row one value alone, at lone(p), when it is down's turn.
inline void decode_blob(uint8_t* blob, const Geometry& g, int all) {
    std::memset(blob, 0, g.bytes());
    for (int mat = 0; mat < 3; ++mat) {
        const int n_in = mat == 2 ? g.n_ff : g.n_embd, n_out = mat == 2 ? g.n_embd : g.n_ff;
        for (int r = 0; r < n_out; ++r) {
            uint8_t* row = blob + g.at(mat) + (size_t) r * (mat == 2 ? g.d_row() : g.gu_row());
            set_scales(row, n_in, mat == all ? (uint8_t) r : (uint8_t) 0x40);   // 0x40: 1.0
            for (int i = 0; i < n_in; ++i) {
                uint8_t c = 4;
                if (mat == all) c = (uint8_t) ((i + r / 256) % 16);
                else if (mat == 1 && all == 2) c = i == r && i % 17 == 0 && i < lone(kGroupMax) ? 5 : 0;
                set_weight(row, i, c);
            }
        }
    }
    set_tail(blob, g, 0.0625f, 1.0f, 1.0f);
}
inline int check_decode(Runner& run, Geometry g) {
    int bad = 0;
    long long products = 0;
    for (int all = 0; all < 3; ++all) {
        std::vector<std::vector<uint8_t>> banks(1, std::vector<uint8_t>(g.bytes()));
        decode_blob(banks[0].data(), g, all);
        Layer l;
        l.n_embd = g.n_embd; l.n_ff = g.n_ff; l.rows = kGroupMax; l.pairs = kGroupMax;
        l.banks = &banks; l.table = {0, 0}; l.blob_bytes = g.bytes();
        const Plan p = plan_of(std::vector<int>(kGroupMax, 0));
        l.plan = p.ints;
        for (int s = 0; s < kGroupMax; ++s) l.plan[(size_t) (3 * kGroupMax + 2 * s)] = s;   // here a pair is a row of its own
        l.x.assign((size_t) kGroupMax * (size_t) g.n_embd, 0.0f);
        for (int r = 0; r < kGroupMax; ++r) l.x[(size_t) r * (size_t) g.n_embd + (size_t) lone(r)] = 1.0f;
        Result plain, coded;
        std::string why;
        if (!run.run(Form::Plain, l, plain, why) || !run.run(Form::Coded, l, coded, why)) return fail("decode", why);
        if (all < 2) {
            for (size_t i = 0; i < coded.h.size(); ++i) bad += !(std::isfinite(coded.h[i]) && coded.h[i] == plain.h[i]);
            products += (long long) coded.h.size();
            continue;
        }
        std::vector<float> rounded, codes, scales;
        if (!run.code(coded.h, kGroupMax, g.n_ff, rounded, codes, scales, why)) return fail("decode", why);
        for (int s = 0; s < kGroupMax; ++s)
            for (int r = 0; r < g.n_embd; ++r) {
                const int at = lone(s);
                const double want = fp4_twice((uint32_t) (at + r / 256) % 16) * ue4m3((uint32_t) r % 256) * (double) rounded[(size_t) s * (size_t) g.n_ff + (size_t) at];
                bad += !((double) coded.y[(size_t) s * (size_t) g.n_embd + (size_t) r] == want && (rounded[(size_t) s * (size_t) g.n_ff + (size_t) at] != 0.0f));
            }
        products += (long long) kGroupMax * g.n_embd;
    }
    std::printf("%s decode: 256 scale codes x 16 weight codes in gate, up and down: %d of %lld outputs wrong\n", bad == 0 ? "ok  " : "FAIL", bad, products);
    return bad != 0;
}

// ---- error
struct Error {
    double rms[2] = {0, 0}, worst[2] = {0, 0};   ///< gate/up and down, relative to the root mean square of the reference row
    bool finite = true;
};
/// The activation row a pair's reference reads: the pair's own row (a window of rows) or the one row every pair reads (one token).
enum class ActivationRow { Own, Single };
/// The reference's pairs: every pair of a single token's layer, and every seventh pair of a window (its pairs are the plan's order, one row each).
inline constexpr int kEveryPair = 1, kEverySeventhPair = 7;
/// How a result's reference is made: of which pairs, and the activation row each of them reads.
struct Reference {
    int stride = kEverySeventhPair;            ///< how many pairs apart the reference is made
    ActivationRow row = ActivationRow::Own;    ///< the activation row a pair reads
};
/// The reference of a window of rows (the wide case): every seventh pair, each reading its own row.
inline constexpr Reference kWindowReference{kEverySeventhPair, ActivationRow::Own};
/// The reference of a single token's layer: every pair, each reading the one row.
inline constexpr Reference kOneTokenReference{kEveryPair, ActivationRow::Single};
/// The row of the rounded activations a pair reads: its own row in the window, or the one row of a single token.
inline const float* pair_row(const std::vector<float>& xr, const Plan& p, int s, int n_embd, ActivationRow row) {
    if (row == ActivationRow::Own) return &xr[(size_t) (p.order[(size_t) s] / kTopK) * (size_t) n_embd];
    return &xr[0];
}
inline double swiglu(double gate, double up, double limit) {
    if (limit > 0) { gate = std::min(gate, limit); up = std::max(std::min(up, limit), -limit); }
    return gate / (1.0 + std::exp(-gate)) * up;
}
/// The reference is made with the blobs of `truth` (the pool's own table), from the rounded activations of the layer and of the result's own hidden rows.
/// `ref` says of which pairs the reference is made and the activation row each of them reads.
inline bool error_of(Runner& run, const Pool& truth, const Layer& l, const Plan& p, const Result& r, Error& e, std::string& why,
                     Reference ref = kWindowReference) {
    std::vector<float> xr, hr, codes, scales;
    if (!run.code(l.x, l.rows, l.n_embd, xr, codes, scales, why) || !run.code(r.h, l.pairs, l.n_ff, hr, codes, scales, why)) return false;
    const Geometry& g = truth.g;
    double sum[2] = {0, 0}, n[2] = {0, 0};
    for (int s = 0; s < l.pairs; s += ref.stride) {
        const uint8_t* blob = truth.blob(l.plan[(size_t) s]);
        float tail[3];
        std::memcpy(tail, blob + g.tail(), sizeof tail);
        for (int down = 0; down < 2; ++down) {
            const int n_in = down ? g.n_ff : g.n_embd, n_out = down ? g.n_embd : g.n_ff;
            const float* a = down ? &hr[(size_t) s * (size_t) g.n_ff] : pair_row(xr, p, s, g.n_embd, ref.row);
            const float* got = down ? &r.y[(size_t) p.order[(size_t) s] * (size_t) g.n_embd] : &r.h[(size_t) s * (size_t) g.n_ff];
            std::vector<double> want((size_t) n_out);
            double size = 0;
            for (int o = 0; o < n_out; ++o) {
                double v[2] = {0, 0};
                for (int m = 0; m < (down ? 1 : 2); ++m) {
                    const uint8_t* row = blob + g.at(down ? 2 : m) + (size_t) o * (down ? g.d_row() : g.gu_row());
                    for (int i = 0; i < n_in; ++i) v[m] += weight(row, i) * (double) a[i];
                }
                want[(size_t) o] = down ? v[0] * (double) tail[2] : swiglu(v[0] * (double) tail[0], v[1] * (double) tail[1], (double) l.limit);
                size += want[(size_t) o] * want[(size_t) o];
            }
            size = std::sqrt(size / n_out);
            for (int o = 0; o < n_out; ++o) {
                e.finite = e.finite && std::isfinite(got[o]);
                const double d = size > 0 ? std::fabs((double) got[o] - want[(size_t) o]) / size : 0.0;
                sum[down] += d * d;
                e.worst[down] = std::max(e.worst[down], d);
            }
            n[down] += n_out;
        }
    }
    for (int d = 0; d < 2; ++d) e.rms[d] = std::sqrt(sum[d] / n[d]);
    return true;
}
inline bool not_worse(const Error& e, const Error& plain) {
    bool good = e.finite;
    for (int d = 0; d < 2; ++d) good = good && e.rms[d] <= kRmsRatio * plain.rms[d] && e.worst[d] <= kWorstRatio * plain.worst[d];
    return good;
}
inline int check_error(Runner& run, const Pool& pool, const Rows& rows, float limit) {
    Plan p;
    Layer l = rows.window(pool, 0, Rows::kRows, false, p);
    l.limit = limit;
    Layer swapped = l;   // experts 0 and 1, 2 and 3, ... change places in the table
    for (size_t e = 0; e + 3 < swapped.table.size(); e += 4) {
        std::swap(swapped.table[e], swapped.table[e + 2]);
        std::swap(swapped.table[e + 1], swapped.table[e + 3]);
    }
    Result plain, coded, wrong;
    Error ep, ec, ew;
    std::string why;
    if (!run.run(Form::Plain, l, plain, why) || !run.run(Form::Coded, l, coded, why) || !run.run(Form::Coded, swapped, wrong, why) || !error_of(run, pool, l, p, plain, ep, why) ||
        !error_of(run, pool, l, p, coded, ec, why) || !error_of(run, pool, l, p, wrong, ew, why)) return fail("error", why);
    const bool sane = ep.finite && ep.worst[0] < 1e-3 && ep.worst[1] < 1e-3, good = not_worse(ec, ep), caught = !not_worse(ew, ep);
    std::printf("%s error (%d x %d, limit %g): gate/up rms %.3e (plain %.3e) largest %.3e (%.3e); down rms %.3e (%.3e) largest %.3e (%.3e); swapped experts %s\n", sane && good && caught ? "ok  " : "FAIL", l.n_embd, l.n_ff, (double) limit,
                ec.rms[0], ep.rms[0], ec.worst[0], ep.worst[0], ec.rms[1], ep.rms[1], ec.worst[1], ep.worst[1], caught ? "caught" : "NOT CAUGHT");
    return !sane + !good + !caught;
}

// ---- guards
inline int check_guards(Runner& run, const Pool& pool, const Rows& rows) {
    Plan p;
    const Layer clean = rows.window(pool, 0, 16, false, p);
    const size_t F = (size_t) clean.n_ff, H = (size_t) clean.n_embd, P = (size_t) clean.pairs;
    const int32_t victim = 3;   // an expert nearly every row has: groups of several pairs
    Result want;
    std::string why;
    if (!run.run(Form::Coded, clean, want, why)) return fail("guards", why);
    struct Case { const char* name; Layer l; std::vector<bool> hit; };
    std::vector<Case> cases;
    std::vector<bool> of_victim(P), of_row(P), of_place(P);
    size_t place = 0;
    for (size_t s = 0; s < P; ++s) {
        of_victim[s] = clean.plan[s] == victim;
        of_row[s] = p.order[s] / kTopK == 5;
        if (of_victim[s]) place = s;
    }
    of_place[place] = true;
    const int32_t good_bank = clean.table[(size_t) victim * 2];
    const auto add = [&](const char* name, const std::vector<bool>& hit) -> Layer& { cases.push_back({name, clean, hit}); return cases.back().l; };
    Layer& a = add("an expert id outside the blobs", of_victim);
    for (size_t s = 0; s < P; ++s) if (of_victim[s]) a.plan[s] = a.experts();
    add("a bank outside the banks", of_victim).table[(size_t) victim * 2] = 2;
    add("a blob past the end of its bank", of_victim).table[(size_t) victim * 2 + 1] = (int32_t) ((*clean.banks)[(size_t) good_bank].size() - clean.blob_bytes + 16);
    add("a row past the activation", of_place).plan[3 * P + 2 * place] = clean.rows;
    add("an infinity in a row", of_row).x[5 * H + 100] = INFINITY;
    add("a NaN in a row", of_row).x[5 * H + 100] = NAN;
    int bad = 0;
    for (const Case& c : cases) {
        Result r;
        if (!run.run(Form::Coded, c.l, r, why)) return fail("guards", why);
        int silent = 0, touched = 0;
        for (size_t s = 0; s < P; ++s) {
            const float *h = &r.h[s * F], *y = &r.y[(size_t) p.order[s] * H];
            if (c.hit[s]) {
                for (size_t i = 0; i < H; ++i) silent += std::isfinite(y[i]);
                for (size_t i = 0; i < F; ++i) silent += std::isfinite(h[i]);
            } else touched += !(same_bits(h, &want.h[s * F], F) && same_bits(y, &want.y[(size_t) p.order[s] * H], H));
        }
        std::printf("%s guards: %s: %d finite values in its pairs, %d other pairs changed\n", silent == 0 && touched == 0 ? "ok  " : "FAIL", c.name, silent, touched);
        bad += silent != 0 || touched != 0;
    }
    return bad;
}

inline int check_all(Runner& run) {
    int bad = 0;
    {   // Qwen4-35B-A3B's experts. The grouping needs this width: with 2048 values there are four steps to add, with 1024 only two, and two have one order
        const Geometry g{2048, 512};
        const Pool pool(g, 24, 43);
        const Rows rows(g.n_embd, 24, 101);
        bad += check_grouping(run, pool, rows, 0.0f);
        bad += check_error(run, pool, rows, 0.0f);
        bad += check_wide(run, pool);
    }
    {
        const Geometry g{1024, 512};
        const Pool pool(g, 24, 41);
        const Rows rows(g.n_embd, 24, 99);
        bad += check_codes(run);
        bad += check_decode(run, g);
        bad += check_exact(run, g);
        bad += check_error(run, pool, rows, 0.0f);
        bad += check_error(run, pool, rows, 1.5f);
        bad += check_guards(run, pool, rows);
    }
    std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAILED", bad);
    return bad;
}

}  // namespace moe_experts_check

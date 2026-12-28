// tests/backend/vulkan_qsa_select_test.cpp - the sparse-attention (QSA) layer's cache and block selection on the Vulkan backend (T6d part 1): kv_append (FP16 and
// int8 pools paged by 4 cells), idx_key_append_pool (the raw tail, the pooling, the weighted norm and the rotation), qsa_block_scores and qsa_block_topk.
//
// The references are written here, apart from the shaders, from the engine's semantics (qsa.hpp, kv_q8.hpp, native_qsa_indexer.hpp, qsa_select.hpp and the CUDA
// kernels they describe). What is exact is asserted exact: the cache's bytes, the tail and the selected cell ids (the ids themselves, not their values: a
// different selected cell is a different attention input); the pooled keys and the scores carry a named relative tolerance (f32 against double). Each rule the
// layer must not break is a second reference the device must not match: descending output, ties to the highest index, the unfinished block ranked by its
// score, a budget in cells, an int8 scale per 32 values, a page table read one entry off, the block rotated at its last cell, an unweighted norm, a norm of the unrounded key.
//
//   vulkan_qsa_select_test kv | idx | scores | topk | chain
#include "vulkan_test_util.hpp"

#include "kvqsa_shared.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4a3b/qsa_shape.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
using basalt::kernels::f16_from_f32;
using basalt::kernels::f32_from_f16;

static constexpr double kPoolTol = 3e-6;        // a pooled key or a score: |got - ref| over the tensor's largest |ref|, f32 against double (observed value is printed)
static constexpr double kFalsifierFactor = 20.0;  // a wrong rule must be this many tolerances away on the constructed input
static constexpr float kEps = 1e-6f;
static constexpr float kHalfMax = 65504.0f;

namespace {

constexpr q4::QsaShape kS = q4::kQsaShape;

struct Lcg {
    uint64_t s;
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 33); }
    double uniform() { return (next() + 1.0) / 2147483649.0; }
    double normal() { const double u = uniform(), v = uniform(); return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v); }
};

float finite_half(float v) { return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v; }

// ------------------------------------------------------------------------------------------------------------------ kv_append

struct KvRef {
    std::vector<uint8_t> k16, v16;               // FP16 pools, bytes
    std::vector<uint8_t> kq, vq, ks, vs;         // int8 pools: codes and the half scales
};

// the engine's append into freshly zero-initialised pools of the sentinel byte: `group` values to a scale, `table_shift` the page table read that many entries on
void kv_ref_append(KvRef& r, const std::vector<int32_t>& table, int cell, const float* kcur, const float* vcur, int group, int table_shift, bool q8) {
    const int heads = kS.n_head_kv, hd = kS.head_dim, ps = kS.page_size;
    const size_t ti = (size_t) (cell / ps + table_shift);
    if (ti >= table.size()) return;
    const int64_t page = table[ti];
    if (page < 0) return;
    for (int kv = 0; kv < 2; ++kv)
        for (int h = 0; h < heads; ++h) {
            const float* x = (kv ? vcur : kcur) + (size_t) h * hd;
            const int64_t row = (page * heads + h) * ps + cell % ps;
            if (!q8) {
                std::vector<uint8_t>& pool = kv ? r.v16 : r.k16;
                for (int d = 0; d < hd; ++d) {
                    const uint16_t bits = f16_from_f32(finite_half(x[d]));
                    std::memcpy(&pool[(size_t) (row * hd + d) * 2], &bits, 2);
                }
                continue;
            }
            std::vector<uint8_t>& codes = kv ? r.vq : r.kq;
            std::vector<uint8_t>& scales = kv ? r.vs : r.ks;
            const int groups = hd / group;
            for (int g = 0; g < groups; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < group; ++i) amax = std::max(amax, std::fabs(finite_half(x[g * group + i])));
                const uint16_t sbits = amax > 0.0f ? f16_from_f32(std::min(amax / 127.0f, kHalfMax)) : 0;
                const float sf = f32_from_f16(sbits);
                const int qcap = sf > 0.0f ? (int) std::min(127.0f, std::floor(kHalfMax / sf)) : 0;
                for (int i = 0; i < group; ++i) {
                    int qv = 0;
                    if (sf > 0.0f) {
                        qv = (int) std::nearbyint(finite_half(x[g * group + i]) / sf);
                        qv = std::max(-qcap, std::min(qcap, qv));
                    }
                    codes[(size_t) (row * hd + g * group + i)] = (uint8_t) (int8_t) qv;
                }
                std::memcpy(&scales[(size_t) (row * groups + g) * 2], &sbits, 2);
            }
        }
}

// the geometry of the append test: a permuted page table (one page not resident) over `cells` cells
struct KvCase {
    int heads, hd, ps, n_pages, cells;
    std::vector<int32_t> table;
    size_t pool_halves, scale_halves;
};

// the device's pools, the page table, and the reference's copies of them
struct KvPools {
    Span dk, dv, dks, dvs, dt;
};
struct KvRefs {
    KvRef sent, ref, alt32, altpage;
};

KvCase kv_case(Lcg& rng) {
    KvCase s;
    s.heads = kS.n_head_kv; s.hd = kS.head_dim; s.ps = kS.page_size; s.n_pages = 64; s.cells = 120;
    s.table.resize((size_t) s.n_pages);
    std::iota(s.table.begin(), s.table.end(), 0);
    for (int i = s.n_pages - 1; i > 0; --i) std::swap(s.table[(size_t) i], s.table[rng.next() % (uint32_t) (i + 1)]);   // not the identity
    s.table[17] = -1;   // a page that is not resident: its cells are not written
    s.pool_halves = (size_t) s.n_pages * s.heads * s.ps * s.hd;
    s.scale_halves = (size_t) s.n_pages * s.heads * s.ps * (s.hd / q4::kKvQ8Group);
    return s;
}

// the cells: a few huge values (held to the finite half range), a zero group, and ordinary ones
void kv_cells(Lcg& rng, const KvCase& s, std::vector<float>& kc, std::vector<float>& vc) {
    const int heads = s.heads;
    const int hd = s.hd;
    const int cells = s.cells;
    kc.assign((size_t) cells * heads * hd, 0.0f);
    vc.assign(kc.size(), 0.0f);
    for (float& v : kc) v = (float) rng.normal() * 3.0f;
    for (float& v : vc) v = (float) rng.normal() * 0.7f;
    kc[5 * (size_t) heads * hd + 3] = 1e7f;
    vc[9 * (size_t) heads * hd + 100] = -3e9f;
    for (int i = 0; i < 64; ++i) kc[11 * (size_t) heads * hd + 64 + (size_t) i] = 0.0f;   // an all-zero group
}

// the sentinel-filled copies the reference appends into (the alt32 one holds a scale per 32 values)
KvRefs kv_refs() {
    // the pools of kv_case's geometry, from the constants (not from its fields: g++ 14 cannot see the sizes are small and warns about the assign)
    constexpr size_t pool_halves = (size_t) 64 * kS.n_head_kv * kS.page_size * kS.head_dim;
    constexpr size_t scale_halves = (size_t) 64 * kS.n_head_kv * kS.page_size * (kS.head_dim / q4::kKvQ8Group);
    KvRefs r;
    KvRef& sent = r.sent; KvRef& ref = r.ref; KvRef& alt32 = r.alt32; KvRef& altpage = r.altpage;
    const uint8_t kSent = 0x7A;
    for (KvRef* x : {&sent, &ref, &alt32, &altpage}) {
        x->k16.assign(pool_halves * 2, kSent); x->v16 = x->k16;
        x->kq.assign(pool_halves, kSent); x->vq = x->kq;
        x->ks.assign(scale_halves * 2, kSent); x->vs = x->ks;
    }
    alt32.ks.assign(scale_halves * 4, kSent);   // twice the scales a row holds: a scale per 32 values
    alt32.vs = alt32.ks;
    return r;
}

// the device pools, as the sentinel bytes
KvPools kv_pools(Device& dev, const KvCase& s, const KvRefs& r, int q8) {
    const std::vector<int32_t>& table = s.table;
    const size_t pool_halves = s.pool_halves;
    const size_t scale_halves = s.scale_halves;
    const KvRef& sent = r.sent;
    Span dk = upload_bytes(dev, q8 ? sent.kq : sent.k16), dv = upload_bytes(dev, q8 ? sent.vq : sent.v16);
    Span dks = upload_bytes(dev, sent.ks), dvs = upload_bytes(dev, sent.vs);
    if (q8) { dks.dtype = dvs.dtype = Dtype::F16; dks.count = dvs.count = scale_halves; }
    else { dk.dtype = dv.dtype = Dtype::F16; dk.count = dv.count = pool_halves; dks.count = dvs.count = 0; }
    Span dt = upload_ints(dev, table);
    return KvPools{dk, dv, dks, dvs, dt};
}

// the cells appended in windows of 1 to 16 rows; one row carries a negative position (skipped)
void kv_append_windows(Device& dev, const KvCase& s, const KvPools& p, const std::vector<float>& kc, const std::vector<float>& vc, int q8) {
    const int heads = s.heads;
    const int hd = s.hd;
    const int ps = s.ps;
    const int cells = s.cells;
    Span dk = p.dk;
    Span dv = p.dv;
    Span dks = p.dks;
    Span dvs = p.dvs;
    Span dt = p.dt;
    // windows of 1, 3, 16, 16, ... rows; one row carries a negative position (skipped)
    int cell = 0;
    const int plan[] = {1, 3, 16, 16, 7, 16, 16, 16, 16, 9, 4};   // 120 cells in all
    for (int rows : plan) {
        std::vector<int32_t> pos((size_t) rows);
        for (int t = 0; t < rows; ++t) pos[(size_t) t] = cell + t < cells ? cell + t : -1;
        Span sp = upload_ints(dev, pos);
        std::vector<float> kw((size_t) rows * heads * hd, 0.0f), vw = kw;
        for (int t = 0; t < rows && cell + t < cells; ++t) {
            std::copy(kc.begin() + (size_t) (cell + t) * heads * hd, kc.begin() + (size_t) (cell + t + 1) * heads * hd, kw.begin() + (size_t) t * heads * hd);
            std::copy(vc.begin() + (size_t) (cell + t) * heads * hd, vc.begin() + (size_t) (cell + t + 1) * heads * hd, vw.begin() + (size_t) t * heads * hd);
        }
        Span sk = upload_floats(dev, kw), sv = upload_floats(dev, vw);
        const Outcome o = dev.ops().kv_append(dev, dev.queue(), {.k_pool = dk, .v_pool = dv, .k_scale = q8 ? dks : Span{dks.buf, 0, 0, Dtype::F16}, .v_scale = q8 ? dvs : Span{dvs.buf, 0, 0, Dtype::F16}, .page_table = dt, .pos = sp, .kcur = sk, .vcur = sv, .rows = rows, .n_head_kv = heads, .head_dim = hd, .page_size = ps, .banks = nullptr});
        CHECK_MSG(o.ok, "kv_append %s: %s", q8 ? "int8" : "fp16", o.why.c_str());
        for (Span* t : {&sp, &sk, &sv}) dev.free(t->buf);
        if (!o.ok) break;
        cell += rows;
    }
}

// the pools against the reference, byte for byte, and the variants that must not match
void kv_check(Device& dev, const KvCase& s, const KvPools& p, KvRefs& r, const std::vector<float>& kc, const std::vector<float>& vc, int q8) {
    const int heads = s.heads;
    const int hd = s.hd;
    const int cells = s.cells;
    const std::vector<int32_t>& table = s.table;
    const size_t pool_halves = s.pool_halves;
    const size_t scale_halves = s.scale_halves;
    Span dk = p.dk;
    Span dv = p.dv;
    Span dks = p.dks;
    Span dvs = p.dvs;
    Span dt = p.dt;
    KvRef& ref = r.ref;
    KvRef& alt32 = r.alt32;
    KvRef& altpage = r.altpage;
    for (int c = 0; c < cells; ++c) {
        kv_ref_append(ref, table, c, &kc[(size_t) c * heads * hd], &vc[(size_t) c * heads * hd], q4::kKvQ8Group, 0, q8 != 0);
        if (q8) kv_ref_append(alt32, table, c, &kc[(size_t) c * heads * hd], &vc[(size_t) c * heads * hd], 32, 0, true);
        kv_ref_append(altpage, table, c, &kc[(size_t) c * heads * hd], &vc[(size_t) c * heads * hd], q4::kKvQ8Group, 1, q8 != 0);
    }
    const std::vector<uint8_t> gk = download_bytes(dev, dk, q8 ? pool_halves : pool_halves * 2), gv = download_bytes(dev, dv, q8 ? pool_halves : pool_halves * 2);
    const std::vector<uint8_t>& rk = q8 ? ref.kq : ref.k16;
    const std::vector<uint8_t>& rv = q8 ? ref.vq : ref.v16;
    CHECK_MSG(gk == rk && gv == rv, "kv_append %s: the pool's bytes differ from the reference (K %s, V %s)", q8 ? "int8" : "fp16", gk == rk ? "same" : "differ", gv == rv ? "same" : "differ");
    if (q8) {
        const std::vector<uint8_t> gks = download_bytes(dev, dks, scale_halves * 2), gvs = download_bytes(dev, dvs, scale_halves * 2);
        CHECK_MSG(gks == ref.ks && gvs == ref.vs, "kv_append int8: the scales differ from the reference");
        // a scale per 32 values reads other codes: the device's are not them
        CHECK_MSG(gk != alt32.kq, "an int8 scale per 32 values is not told apart from per 64");
    }
    CHECK_MSG(gk != (q8 ? altpage.kq : altpage.k16), "a page table read one entry off is not told apart");
    // the not-resident page (17) holds what it held, and so does every cell not written
    std::printf("kv_append %s: %d cells in windows of 1 to 16 rows over a permuted page table: every byte of both pools is the reference's%s\n", q8 ? "int8" : "fp16", cells,
                q8 ? ", the scales too (per 64 values)" : "");
    for (Span* t : {&dk, &dv, &dks, &dvs, &dt}) dev.free(t->buf);
}

int mode_kv(Device& dev) {
    if (!op_present(dev, dev.ops().kv_append != nullptr, "kv_append")) return 1;
    Lcg rng{91};
    const KvCase s = kv_case(rng);
    for (int q8 = 0; q8 < 2; ++q8) {
        std::vector<float> kc, vc;
        kv_cells(rng, s, kc, vc);
        KvRefs r = kv_refs();
        const KvPools p = kv_pools(dev, s, r, q8);
        kv_append_windows(dev, s, p, kc, vc, q8);
        kv_check(dev, s, p, r, kc, vc, q8);
    }
    {   // refusals
        Span x = scratch_floats(dev, 4096), ids = upload_ints(dev, {0, 1});
        Span halves = x;
        halves.dtype = Dtype::F16;
        Span none = halves;
        none.count = 0;
        KvAppendArgs a{.k_pool = halves, .v_pool = halves, .k_scale = none, .v_scale = none, .page_table = ids, .pos = ids, .kcur = x, .vcur = x, .rows = 0, .n_head_kv = 2, .head_dim = 256, .page_size = 4, .banks = nullptr};
        expect_refusal(dev.ops().kv_append(dev, dev.queue(), a), "rows");
        a.rows = 1;
        a.head_dim = 255;
        expect_refusal(dev.ops().kv_append(dev, dev.queue(), a), "head_dim");
        dev.free(x.buf);
        dev.free(ids.buf);
    }
    return 0;
}

// -------------------------------------------------------------------------------------------------------- idx_key_append_pool

constexpr int kD = 128, kR = 4, kRot = 64, kMaxCells = 128, kPosBase = 100;

enum class IdxVariant { Right, RotateAtLastCell, NoGamma, NoHalfRounding };

// the buffers of the pooled index keys: the tail, the dead key, the pooled keys, the block position, the rope table and the gamma
struct IdxBufs {
    Span tail, dead, pooled, block_pos, table, gamma;
};

// idx_key_append_pool of `rows` rows of raw keys at `pos`, over the buffers, a failure reported under `what`
bool append_idx(Device& dev, const IdxBufs& b, const Span& raw, const Span& pos, int rows, int max_cells, const char* what) {
    const Outcome o = dev.ops().idx_key_append_pool(dev, dev.queue(), {.raw = raw, .pos = pos, .pos_base = kPosBase, .gamma = b.gamma, .eps = kEps, .tail = b.tail, .dead = b.dead, .pooled = b.pooled, .block_pos = b.block_pos, .rope_table = b.table, .rows = rows, .idx_dim = kD, .idx_block = kR, .n_rot = kRot, .max_cells = max_cells});
    CHECK_MSG(o.ok, "%s: %s", what, o.why.c_str());
    return o.ok;
}

struct IdxRef {
    std::vector<double> tail, dead, pooled;
    int block_pos = -1;   // untouched until a block completes
    IdxRef() : tail((size_t) (kR - 1) * kD, 0.0), dead((size_t) kD, 0.0), pooled((size_t) (kMaxCells / kR + 1) * kD, 0.0) {}
};

// the key as the cache holds it: rounded through half (the NoHalfRounding variant keeps the raw one)
std::vector<double> idx_incoming(const float* raw, IdxVariant var) {
    std::vector<double> incoming((size_t) kD);
    for (int d = 0; d < kD; ++d) incoming[(size_t) d] = var == IdxVariant::NoHalfRounding ? (double) raw[d] : (double) f32_from_f16(f16_from_f32(raw[d]));
    return incoming;
}

// the block's mean over the tail rows and the incoming one, scaled by the reciprocal rms and by gamma (the NoGamma variant leaves gamma out)
std::vector<double> idx_block_values(const IdxRef& s, const std::vector<double>& incoming, int p, const std::vector<float>& gamma, IdxVariant var) {
    std::vector<double> mean((size_t) kD), values((size_t) kD);
    double ss = 0;
    for (int d = 0; d < kD; ++d) {
        double sum = p == 0 ? incoming[(size_t) d] : s.tail[(size_t) d];
        for (int j = 1; j < kR; ++j) sum += (p == 0 || j == kR - 1) ? incoming[(size_t) d] : s.tail[(size_t) j * kD + d];
        mean[(size_t) d] = sum / kR;
        ss += mean[(size_t) d] * mean[(size_t) d];
    }
    const double scale = 1.0 / std::sqrt(ss / kD + (double) kEps);
    for (int d = 0; d < kD; ++d) values[(size_t) d] = scale * mean[(size_t) d] * (var == IdxVariant::NoGamma ? 1.0 : (double) gamma[(size_t) d]);
    return values;
}

// the first kRot values rotated by the table's row `rope_pos`
std::vector<double> idx_rotate(const std::vector<double>& values, const std::vector<float>& table, int rope_pos) {
    std::vector<double> y(values);
    for (int d = 0; d < kRot; ++d) {
        const int pair = d % (kRot / 2);
        const double c = table[(size_t) rope_pos * kRot + pair], sn = table[(size_t) rope_pos * kRot + kRot / 2 + pair];
        const double a = values[(size_t) pair], z = values[(size_t) pair + kRot / 2];
        y[(size_t) d] = d < kRot / 2 ? a * c - z * sn : a * sn + z * c;
    }
    return y;
}

void idx_ref_append(IdxRef& s, int p, const float* raw, const std::vector<float>& gamma, const std::vector<float>& table, IdxVariant var) {
    if (p < 0 || p >= kMaxCells) return;
    const std::vector<double> incoming = idx_incoming(raw, var);
    const int slot = p % kR;
    if (slot < kR - 1)
        for (int d = 0; d < kD; ++d) s.tail[(size_t) slot * kD + d] = incoming[(size_t) d];
    if (p != 0 && slot != kR - 1) return;
    const std::vector<double> values = idx_block_values(s, incoming, p, gamma, var);
    const int b = p / kR;
    const int rope_pos = p == 0 ? 0 : kPosBase + kR * b + (var == IdxVariant::RotateAtLastCell ? kR - 1 : 0);
    const std::vector<double> y = idx_rotate(values, table, rope_pos);
    for (int d = 0; d < kD; ++d) s.pooled[(size_t) b * kD + d] = y[(size_t) d];
    if (p == 0) for (int d = 0; d < kD; ++d) s.dead[(size_t) d] = y[(size_t) d];
    else for (int d = 0; d < kD; ++d) s.pooled[(size_t) (b + 1) * kD + d] = s.dead[(size_t) d];
    if (p != 0) s.block_pos = rope_pos;
}

std::vector<float> rope_table(int positions) {
    std::vector<float> t((size_t) positions * kRot);
    for (int p = 0; p < positions; ++p)
        for (int pair = 0; pair < kRot / 2; ++pair) {
            const double ang = p * std::pow(1e7, -(double) pair / (kRot / 2));
            t[(size_t) p * kRot + pair] = (float) std::cos(ang);
            t[(size_t) p * kRot + kRot / 2 + pair] = (float) std::sin(ang);
        }
    return t;
}

// The block's mean is over the four cells of the block: the tail's three and the incoming one. The known values 1, 2, 3 and 4 give the mean 2.5.
void check_block_mean() {
    IdxRef s;
    for (int j = 0; j < kR - 1; ++j) s.tail[(size_t) j * kD] = (double) (j + 1);   // the tail's cells: 1, 2, 3
    std::vector<double> incoming((size_t) kD, 0.0);   // the cell that completes the block, in the first dimension only
    incoming[0] = 4.0;
    const std::vector<float> gamma((size_t) kD, 1.0f);
    const std::vector<double> values = idx_block_values(s, incoming, 3, gamma, IdxVariant::Right);
    const double mean = 2.5, scale = 1.0 / std::sqrt(mean * mean / (double) kD + (double) kEps);
    CHECK_MSG(std::fabs(values[0] - scale * mean) <= 1e-12 * std::fabs(scale * mean), "the block's mean is %.9g, not %.9g (the four cells' mean)", values[0] / scale, mean);
    std::printf("the index key's block mean over the four cells (1, 2, 3, 4): %.9g\n", values[0] / scale);
}

int mode_idx(Device& dev) {
    if (!op_present(dev, dev.ops().idx_key_append_pool != nullptr, "idx_key_append_pool")) return 1;
    check_block_mean();
    Lcg rng{92};
    const std::vector<float> table = rope_table(kPosBase + kMaxCells + 8);
    std::vector<float> gamma((size_t) kD);
    for (float& g : gamma) g = 1.0f + (float) rng.normal() * 0.3f;
    std::vector<float> raw((size_t) kMaxCells * kD);
    for (float& v : raw) v = (float) rng.normal() * 2.0f;
    Span st = scratch_floats(dev, (size_t) (kR - 1) * kD, 0.0f), sd = scratch_floats(dev, kD, 0.0f), sp = scratch_floats(dev, (size_t) (kMaxCells / kR + 1) * kD, 0.0f);
    Span sbp = upload_ints(dev, {-1}), sg = upload_floats(dev, gamma), stab = upload_floats(dev, table);
    IdxRef ref, alt_last, alt_gamma, alt_half;
    double worst = 0;
    int cell = 0;
    for (int rows : {1, 1, 3, 4, 16, 5, 16, 16, 16, 16, 16, 9, 9}) {   // 128 cells in all
        std::vector<int32_t> pos((size_t) rows);
        for (int t = 0; t < rows; ++t) pos[(size_t) t] = cell + t < kMaxCells ? cell + t : -1;
        Span spos = upload_ints(dev, pos);
        std::vector<float> rw((size_t) rows * kD, 0.0f);
        for (int t = 0; t < rows && cell + t < kMaxCells; ++t) std::copy(raw.begin() + (size_t) (cell + t) * kD, raw.begin() + (size_t) (cell + t + 1) * kD, rw.begin() + (size_t) t * kD);
        Span sraw = upload_floats(dev, rw);
        const bool appended = append_idx(dev, {st, sd, sp, sbp, stab, sg}, sraw, spos, rows, kMaxCells, "idx_key_append_pool");
        dev.free(sraw.buf);
        dev.free(spos.buf);
        if (!appended) break;
        for (int t = 0; t < rows && cell + t < kMaxCells; ++t) {
            idx_ref_append(ref, cell + t, &raw[(size_t) (cell + t) * kD], gamma, table, IdxVariant::Right);
            idx_ref_append(alt_last, cell + t, &raw[(size_t) (cell + t) * kD], gamma, table, IdxVariant::RotateAtLastCell);
            idx_ref_append(alt_gamma, cell + t, &raw[(size_t) (cell + t) * kD], gamma, table, IdxVariant::NoGamma);
            idx_ref_append(alt_half, cell + t, &raw[(size_t) (cell + t) * kD], gamma, table, IdxVariant::NoHalfRounding);
        }
        cell += rows;
        // after every window: the state is the reference's
        const std::vector<float> gp = download_floats(dev, sp), gt = download_floats(dev, st), gdead = download_floats(dev, sd);
        worst = std::max(worst, worst_rel(gp, ref.pooled));
        CHECK_MSG(worst <= kPoolTol, "idx_key_append_pool after %d cells: pooled keys %.3g > %.3g", cell, worst, kPoolTol);
        CHECK_MSG(worst_rel(gt, ref.tail) <= 1e-7, "the raw tail after %d cells is not the half-rounded keys", cell);
        CHECK_MSG(worst_rel(gdead, ref.dead) <= kPoolTol, "the spare key after %d cells", cell);
        CHECK_MSG(download_ints(dev, sbp)[0] == ref.block_pos, "block_pos after %d cells: %d, want %d", cell, download_ints(dev, sbp)[0], ref.block_pos);
    }
    const std::vector<float> gp = download_floats(dev, sp);
    // the structure: the spare row follows the last completed block and holds the dead key
    const int n_bid = kMaxCells / kR;
    CHECK(same_bits(&gp[(size_t) n_bid * kD], download_floats(dev, sd).data(), kD));
    const double wl = worst_rel(gp, alt_last.pooled), wg = worst_rel(gp, alt_gamma.pooled), wh = worst_rel(gp, alt_half.pooled);
    CHECK_MSG(wl > kFalsifierFactor * kPoolTol, "rotating at the block's last cell is not told apart (%.3g)", wl);
    CHECK_MSG(wg > kFalsifierFactor * kPoolTol, "an unweighted norm is not told apart (%.3g)", wg);
    CHECK_MSG(wh > kFalsifierFactor * kPoolTol, "a key not rounded through half is not told apart (%.3g)", wh);
    std::printf("idx_key_append_pool: %d cells at pos_base %d: pooled keys worst rel %.3g (tolerance %.3g), tail, spare and block_pos as the reference; last-cell rotation %.3g, no gamma %.3g, no half rounding %.3g away\n",
                kMaxCells, kPosBase, worst, kPoolTol, wl, wg, wh);
    for (Span* t : {&st, &sd, &sp, &sbp, &sg, &stab}) dev.free(t->buf);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------- scores and select

struct Step { int32_t pos, n_kv, n_bid, width; };
Step make_step(int64_t n_kv) { return {(int32_t) (n_kv - 1), (int32_t) n_kv, (int32_t) (n_kv / kS.idx_block), (int32_t) kS.selection_width(n_kv)}; }

// the selection, written apart from the kernel and from the width it is given: the idx_top_k / idx_block complete blocks with the largest scores, ties to the lowest index, and every cell of the
// unfinished block; ascending. The other rules are those the kernel must not follow: the cells in the order of the scores, ties to the highest index, the unfinished block ranked by its score among the
// others, and a budget in cells (the unfinished block's missing cells filled from one more block).
enum class SelVariant { Right, Descending, HighestTie, TailRanked, CellBudget };

std::vector<int32_t> select_ref(const std::vector<float>& scores, const Step& st, SelVariant var) {
    const int R = kS.idx_block, tail = st.n_kv % R, budget = kS.idx_top_k / R;
    const bool ranked = var == SelVariant::TailRanked && tail != 0;
    std::vector<int> blocks((size_t) st.n_bid + (ranked ? 1 : 0));
    std::iota(blocks.begin(), blocks.end(), 0);
    if (var == SelVariant::HighestTie) std::reverse(blocks.begin(), blocks.end());
    std::stable_sort(blocks.begin(), blocks.end(), [&](int a, int b) { return scores[(size_t) a] > scores[(size_t) b]; });
    const bool cut = blocks.size() > (size_t) budget;
    const int next = cut ? blocks[(size_t) budget] : 0;
    if (cut) blocks.resize((size_t) budget);
    if (var != SelVariant::Descending) std::sort(blocks.begin(), blocks.end());
    std::vector<int32_t> out;
    if (!ranked)   // the unfinished block has the largest key: first in the order of the scores
        for (int c = st.n_bid * R; c < st.n_kv; ++c) out.push_back(c);
    for (int b : blocks)
        for (int c = 0; c < R && b * R + c < st.n_kv; ++c) out.push_back(b * R + c);
    if (var == SelVariant::CellBudget && cut)
        for (int c = 0; c < R - 1 - tail; ++c) out.push_back(next * R + c);
    if (var != SelVariant::Descending) std::sort(out.begin(), out.end());
    return out;
}

// scores for the queries' blocks: ties on purpose (a few distinct values), the tail forced with +1e9 when it has cells
std::vector<float> make_scores(const Step& st, Lcg& rng, int levels, bool force_tail) {
    std::vector<float> sc((size_t) st.n_bid + 1);
    for (float& v : sc) v = levels > 0 ? (float) (rng.next() % (uint32_t) levels) : (float) (rng.uniform() * 40.0);
    if (force_tail && st.n_kv % kS.idx_block != 0) sc[(size_t) st.n_bid] += q4::kQsaTailBonus;
    return sc;
}

struct ScoresCase {
    int heads, D, R, nq, max_blocks, stride;
    std::vector<Step> steps;
    std::vector<float> pooled, dead, q;
};

// the reference scores of query `qi`: the sum over the heads of relu(dot), and the other reading (relu of the summed dots)
void reference_scores(const ScoresCase& k, int qi, std::vector<double>& ref, std::vector<double>& rival) {
    const Step& st = k.steps[(size_t) qi];
    ref.assign((size_t) st.n_bid + 1, 0.0);
    rival.assign(ref.size(), 0.0);
    for (int b = 0; b <= st.n_bid; ++b) {
        const float* key = b == st.n_bid ? k.dead.data() : &k.pooled[(size_t) b * k.stride];
        double sum = 0, dots = 0;
        for (int h = 0; h < k.heads; ++h) {
            double d = 0;
            for (int i = 0; i < k.D; ++i) d += (double) key[i] * k.q[((size_t) qi * k.heads + h) * k.D + i];
            sum += d > 0 ? d : 0;   // relu per head, then the sum
            dots += d;
        }
        const bool tail = b == st.n_bid && st.n_kv % k.R != 0;
        ref[(size_t) b] = sum + (tail ? 1e9 : 0.0);
        rival[(size_t) b] = (dots > 0 ? dots : 0) + (tail ? 1e9 : 0.0);   // relu of the summed dots: the other reading
    }
}

// the tail block (1e9 and a score under 100 in f32: the bonus alone) is compared to the float the kernel forms; the rest to the tolerance
void take_tail_as_formed(const ScoresCase& k, int qi, const std::vector<float>& g, std::vector<double>& ref, std::vector<double>& rival) {
    const Step& st = k.steps[(size_t) qi];
    for (int b = 0; b <= st.n_bid; ++b) {
        const bool tail = b == st.n_bid && st.n_kv % k.R != 0;
        if (tail) { CHECK_MSG(g[(size_t) b] >= 9.99e8f, "query %d: the tail block %d is not forced (%.3g)", qi, b, g[(size_t) b]); ref[(size_t) b] = g[(size_t) b]; rival[(size_t) b] = g[(size_t) b]; }
    }
}

// the device's scores against the reference: within the tolerance, nothing past n_bid written, and the other reading far away
void check_scores(const ScoresCase& k, const std::vector<float>& got) {
    double worst = 0, worst_rival = 0;
    int unwritten_bad = 0;
    for (int qi = 0; qi < k.nq; ++qi) {
        const Step& st = k.steps[(size_t) qi];
        std::vector<double> ref, rival;
        reference_scores(k, qi, ref, rival);
        std::vector<float> g(ref.size());
        for (int b = 0; b <= st.n_bid; ++b) g[(size_t) b] = got[(size_t) qi * k.max_blocks + b];
        take_tail_as_formed(k, qi, g, ref, rival);
        worst = std::max(worst, worst_rel(g, ref));
        worst_rival = std::max(worst_rival, worst_rel(g, rival));
        for (int b = st.n_bid + 1; b < k.max_blocks; ++b) unwritten_bad += got[(size_t) qi * k.max_blocks + b] != -5.0f;
    }
    CHECK_MSG(worst <= kPoolTol, "stride %d: scores worst %.3g > %.3g", k.stride, worst, kPoolTol);
    CHECK_MSG(unwritten_bad == 0, "stride %d: %d blocks past n_bid were written", k.stride, unwritten_bad);
    CHECK_MSG(worst_rival > kFalsifierFactor * kPoolTol, "relu of the summed dots is not told apart (%.3g)", worst_rival);
    std::printf("qsa_block_scores: %d queries (n_kv 1 to 20000), pooled stride %d: worst rel %.3g (tolerance %.3g); relu after the sum %.3g away\n", k.nq, k.stride, worst, kPoolTol, worst_rival);
}

int mode_scores(Device& dev) {
    if (!op_present(dev, dev.ops().qsa_block_scores != nullptr, "qsa_block_scores")) return 1;
    Lcg rng{93};
    ScoresCase k;
    k.heads = kS.idx_n_head; k.D = kS.idx_dim; k.R = kS.idx_block;
    const int64_t kvs[] = {1, 7, 8, 2051, 2052, 5003, 20000};
    k.nq = (int) (sizeof kvs / sizeof kvs[0]);
    k.max_blocks = 0;
    for (int64_t n : kvs) { k.steps.push_back(make_step(n)); k.max_blocks = std::max(k.max_blocks, (int) k.steps.back().n_bid + 1); }
    for (const int stride : {k.D, k.D + 32}) {   // the pooled rows contiguous, then at a wider stride (a session's interleaved layers)
        k.stride = stride;
        k.pooled.assign((size_t) k.max_blocks * stride, 0.0f);
        k.dead.assign((size_t) k.D, 0.0f);
        k.q.assign((size_t) k.nq * k.heads * k.D, 0.0f);
        for (float& v : k.pooled) v = (float) rng.normal();
        for (float& v : k.dead) v = (float) rng.normal();
        for (float& v : k.q) v = (float) rng.normal();
        std::vector<int32_t> stepv;
        for (const Step& s : k.steps) { stepv.push_back(s.pos); stepv.push_back(s.n_kv); stepv.push_back(s.n_bid); stepv.push_back(s.width); }
        Span sp = upload_floats(dev, k.pooled), sdead = upload_floats(dev, k.dead), sq = upload_floats(dev, k.q), sst = upload_ints(dev, stepv), sout = scratch_floats(dev, (size_t) k.nq * k.max_blocks, -5.0f);
        const Outcome o = dev.ops().qsa_block_scores(dev, dev.queue(), {.pooled = sp, .dead = sdead, .q_idx = sq, .steps = sst, .scores = sout, .nq = k.nq, .max_blocks = k.max_blocks, .pooled_stride = stride, .idx_n_head = k.heads, .idx_dim = k.D, .idx_block = k.R});
        CHECK_MSG(o.ok, "qsa_block_scores: %s", o.why.c_str());
        if (o.ok) check_scores(k, download_floats(dev, sout));
        for (Span* t : {&sp, &sdead, &sq, &sst, &sout}) dev.free(t->buf);
    }
    return 0;
}

int mode_topk(Device& dev) {
    if (!op_present(dev, dev.ops().qsa_block_topk != nullptr, "qsa_block_topk")) return 1;
    Lcg rng{94};
    struct Case { const char* name; std::vector<int64_t> n_kv; int levels; bool bonus = true; };   // bonus: the unfinished block's score has the scores kernel's addition
    const std::vector<Case> cases = {
        {"short, at the budget of complete blocks, one block above", {1, 6, 100, 2047, 2048, 2049, 2051, 2052, 2053, 2055, 2056}, 7},
        {"long, ties everywhere (a few distinct scores)", {2400, 5003, 20003, 100003}, 5},
        {"long, continuous scores", {8191, 30000, 100002}, 0},
        {"the unfinished block without its addition", {2053, 2055, 5003, 8190}, 5, false},
    };
    for (const Case& c : cases) {
        const int nq = (int) c.n_kv.size();
        int max_blocks = 0;
        std::vector<Step> steps;
        for (int64_t n : c.n_kv) { steps.push_back(make_step(n)); max_blocks = std::max(max_blocks, (int) steps.back().n_bid + 1); }
        const int cap = (int) kS.selection_capacity();
        std::vector<float> all((size_t) nq * max_blocks, -5.0f);
        std::vector<std::vector<float>> per, per_untailed;
        std::vector<int32_t> stepv;
        for (int qi = 0; qi < nq; ++qi) {
            per.push_back(make_scores(steps[(size_t) qi], rng, c.levels, true));
            per_untailed.push_back(per.back());
            if (steps[(size_t) qi].n_kv % kS.idx_block != 0) per_untailed.back()[(size_t) steps[(size_t) qi].n_bid] -= q4::kQsaTailBonus;   // the tail not forced
            const std::vector<float>& given = c.bonus ? per.back() : per_untailed.back();
            std::copy(given.begin(), given.end(), all.begin() + (size_t) qi * max_blocks);
            const Step& s = steps[(size_t) qi];
            stepv.insert(stepv.end(), {s.pos, s.n_kv, s.n_bid, s.width});
        }
        Span sc = upload_floats(dev, all), sst = upload_ints(dev, stepv), sids = upload_ints(dev, std::vector<int32_t>((size_t) nq * cap, -1));
        const Outcome o = dev.ops().qsa_block_topk(dev, dev.queue(), {.scores = sc, .steps = sst, .ids = sids, .nq = nq, .max_blocks = max_blocks, .cap = cap, .idx_block = kS.idx_block, .counts = Span{}});
        CHECK_MSG(o.ok, "qsa_block_topk (%s): %s", c.name, o.why.c_str());
        if (o.ok) {
            const std::vector<int32_t> got = download_ints(dev, sids);
            int bad = 0, told_apart[4] = {0, 0, 0, 0};
            for (int qi = 0; qi < nq; ++qi) {
                const Step& s = steps[(size_t) qi];
                const std::vector<int32_t> want = select_ref(per[(size_t) qi], s, SelVariant::Right);
                std::vector<int32_t> have(got.begin() + (size_t) qi * cap, got.begin() + (size_t) qi * cap + want.size());
                const bool exact = have == want;
                bad += !exact;
                CHECK_MSG(exact, "%s: query %d (n_kv %d, width %d): the selected ids differ from the reference", c.name, qi, s.n_kv, s.width);
                CHECK_MSG(static_cast<int64_t>(want.size()) == s.width && std::is_sorted(have.begin(), have.end()), "%s: query %d: %zu ids, ascending %d", c.name, qi, want.size(), (int) std::is_sorted(have.begin(), have.end()));
                // nothing past the selection's width was written: every slot from the width to the end of the row is still the sentinel (a row that is full has no slot past it)
                bool past = false;
                for (size_t slot = want.size(); slot < (size_t) cap; ++slot) past = past || got[(size_t) qi * cap + slot] != -1;
                CHECK_MSG(!past, "%s: query %d wrote past its width", c.name, qi);
                if (s.n_kv > s.width) {   // the falsifiers apply where a selection is made
                    told_apart[0] += select_ref(per[(size_t) qi], s, SelVariant::Descending) != have;
                    told_apart[1] += select_ref(per[(size_t) qi], s, SelVariant::HighestTie) != have;
                    told_apart[2] += select_ref(per_untailed[(size_t) qi], s, SelVariant::TailRanked) != have;
                    told_apart[3] += select_ref(per[(size_t) qi], s, SelVariant::CellBudget) != have;
                }
            }
            int selecting = 0;
            for (const Step& s : steps) selecting += s.n_kv > s.width;
            if (selecting > 0) {
                CHECK_MSG(told_apart[0] == selecting, "%s: descending order not told apart on %d of %d queries", c.name, told_apart[0], selecting);
                CHECK_MSG(told_apart[1] > 0 || c.levels == 0, "%s: ties to the highest index not told apart", c.name);
                CHECK_MSG(told_apart[2] > 0, "%s: the unfinished block ranked by its score is not told apart", c.name);
                CHECK_MSG(told_apart[3] > 0, "%s: a budget in cells is not told apart", c.name);
            }
            std::printf("qsa_block_topk %s: %d queries, ids exact (%d differ); other rules differ on descending %d, highest-tie %d, tail ranked %d, budget in cells %d of %d selecting queries\n", c.name, nq, bad,
                        told_apart[0], told_apart[1], told_apart[2], told_apart[3], selecting);
        }
        for (Span* t : {&sc, &sst, &sids}) dev.free(t->buf);
    }
    {   // refusals
        Span x = scratch_floats(dev, 4096), ids = upload_ints(dev, std::vector<int32_t>(4096, 0));
        expect_refusal(dev.ops().qsa_block_topk(dev, dev.queue(), {.scores = x, .steps = ids, .ids = ids, .nq = 1, .max_blocks = 100, .cap = 0, .idx_block = kS.idx_block, .counts = Span{}}), "cap");
        dev.free(x.buf);
        dev.free(ids.buf);
    }
    return 0;
}

// qsa_topk_sel: the selections of nq queries into the attention's rows in one dispatch, against nq calls of qsa_block_topk each into its sub-span of the row (as the batched prefill made them):
// the whole buffer equal byte for byte, the sentinel past each row's cells included (nothing is written outside a row's count and cells)
int mode_sel(Device& dev) {
    if (!op_present(dev, dev.ops().qsa_topk_sel != nullptr && dev.ops().qsa_block_topk != nullptr, "qsa_topk_sel, qsa_block_topk")) return 1;
    Lcg rng{96};
    const int cap = (int) kS.selection_capacity();
    const auto sub = [](const Span& s, uint64_t at, uint64_t n) { Span r = s; r.offset += at; r.count = n; return r; };
    const std::vector<std::vector<int64_t>> sets = {{1}, {6, 2051, 2052}, {2053, 2400, 5003, 20003, 100003, 8191, 30000}, {1, 6, 100, 2051, 2052, 2053, 2400, 5003, 20003, 100003, 8191, 30000, 100002, 77, 4096, 4097}};
    for (const std::vector<int64_t>& n_kv : sets) {
        const int nq = (int) n_kv.size();
        int max_blocks = 0;
        std::vector<int32_t> stepv;
        for (int64_t n : n_kv) { const Step s = make_step(n); max_blocks = std::max(max_blocks, (int) s.n_bid + 1); stepv.insert(stepv.end(), {s.pos, s.n_kv, s.n_bid, s.width}); }
        std::vector<float> all((size_t) nq * max_blocks, -5.0f);
        for (int qi = 0; qi < nq; ++qi) {
            const std::vector<float> row = make_scores(make_step(n_kv[(size_t) qi]), rng, qi % 3 == 0 ? 5 : 0, true);
            std::copy(row.begin(), row.end(), all.begin() + (size_t) qi * max_blocks);
        }
        const size_t row_len = (size_t) cap + 1;
        Span sc = upload_floats(dev, all), sst = upload_ints(dev, stepv);
        Span want = upload_ints(dev, std::vector<int32_t>((size_t) nq * row_len, -7)), got = upload_ints(dev, std::vector<int32_t>((size_t) nq * row_len, -7));
        bool ok = true;
        for (int qi = 0; qi < nq && ok; ++qi)
            ok = dev.ops().qsa_block_topk(dev, dev.queue(), {.scores = sub(sc, (uint64_t) qi * max_blocks, max_blocks), .steps = sub(sst, (uint64_t) qi * 4, 4), .ids = sub(want, (uint64_t) qi * row_len + 1, (uint64_t) cap), .nq = 1, .max_blocks = max_blocks, .cap = cap, .idx_block = kS.idx_block, .counts = sub(want, (uint64_t) qi * row_len, 1)}).ok;
        CHECK_MSG(ok, "the per-query calls failed (nq %d)", nq);
        QsaTopkSelArgs a;
        a.scores = sc; a.steps = sst; a.sel = got; a.nq = nq; a.max_blocks = max_blocks; a.cap = cap; a.idx_block = kS.idx_block;
        const Outcome o = dev.ops().qsa_topk_sel(dev, dev.queue(), a);
        CHECK_MSG(o.ok, "qsa_topk_sel (nq %d): %s", nq, o.why.c_str());
        if (ok && o.ok) {
            const std::vector<int32_t> w = download_ints(dev, want), g = download_ints(dev, got);
            const bool same = w == g;
            CHECK_MSG(same, "qsa_topk_sel with %d queries is not what %d calls of qsa_block_topk wrote", nq, nq);
            std::printf("qsa_topk_sel: %d queries (n_kv %lld .. %lld): the rows equal %d calls of qsa_block_topk byte for byte, the sentinel past each row untouched\n", nq, (long long) n_kv.front(), (long long) n_kv.back(), nq);
        }
        for (Span* s : {&sc, &sst, &want, &got}) dev.free(s->buf);
    }
    return 0;
}

// the whole path: keys appended cell by cell on the device, scored and selected on the device, against the reference over the pooled keys the device holds
int mode_chain(Device& dev) {
    if (!op_present(dev, dev.ops().idx_key_append_pool != nullptr, "idx_key_append_pool") || !op_present(dev, dev.ops().qsa_block_scores != nullptr, "qsa_block_scores") ||
        !op_present(dev, dev.ops().qsa_block_topk != nullptr, "qsa_block_topk"))
        return 1;
    constexpr int kCells = 2600, kCap = 4096;
    Lcg rng{95};
    const std::vector<float> table = rope_table(kPosBase + kCells + 8);
    std::vector<float> gamma((size_t) kD);
    for (float& g : gamma) g = 1.0f + (float) rng.normal() * 0.3f;
    const int pooled_rows = kCells / kR + 1;
    Span st = scratch_floats(dev, (size_t) (kR - 1) * kD, 0.0f), sd = scratch_floats(dev, kD, 0.0f), sp = scratch_floats(dev, (size_t) pooled_rows * kD, 0.0f);
    Span sbp = upload_ints(dev, {-1}), sg = upload_floats(dev, gamma), stab = upload_floats(dev, table);
    for (int cell = 0; cell < kCells; cell += 16) {
        const int rows = std::min(16, kCells - cell);
        std::vector<int32_t> pos((size_t) rows);
        std::iota(pos.begin(), pos.end(), cell);
        std::vector<float> rw((size_t) rows * kD);
        for (float& v : rw) v = (float) rng.normal() * 2.0f;
        Span spos = upload_ints(dev, pos), sraw = upload_floats(dev, rw);
        const bool appended = append_idx(dev, {st, sd, sp, sbp, stab, sg}, sraw, spos, rows, kCells, ("chain append at cell " + std::to_string(cell)).c_str());
        dev.free(spos.buf);
        dev.free(sraw.buf);
        if (!appended) return 0;
    }
    // one query at n_kv = kCells (a whole number of blocks, no tail) and one with a tail: the last cells are not appended past kCells, so the tail query
    // reads the pooled rows of an earlier length: n_kv = kCells - 2 has a tail of 2 cells and its spare is the dead key
    const std::vector<float> pooled = download_floats(dev, sp), dead = download_floats(dev, sd);
    std::vector<Step> steps = {make_step(kCells), make_step(kCells - 2), make_step(2055)};
    const int nq = (int) steps.size();
    int max_blocks = 0;
    for (const Step& s : steps) max_blocks = std::max(max_blocks, (int) s.n_bid + 1);
    std::vector<float> qv((size_t) nq * kS.idx_n_head * kD);
    for (float& v : qv) v = (float) rng.normal();
    std::vector<int32_t> stepv;
    for (const Step& s : steps) stepv.insert(stepv.end(), {s.pos, s.n_kv, s.n_bid, s.width});
    Span sq = upload_floats(dev, qv), sst = upload_ints(dev, stepv), ssc = scratch_floats(dev, (size_t) nq * max_blocks), sids = upload_ints(dev, std::vector<int32_t>((size_t) nq * kCap, -1));
    CHECK(dev.ops().qsa_block_scores(dev, dev.queue(), {.pooled = sp, .dead = sd, .q_idx = sq, .steps = sst, .scores = ssc, .nq = nq, .max_blocks = max_blocks, .pooled_stride = kD, .idx_n_head = kS.idx_n_head, .idx_dim = kD, .idx_block = kR}).ok);
    CHECK(dev.ops().qsa_block_topk(dev, dev.queue(), {.scores = ssc, .steps = sst, .ids = sids, .nq = nq, .max_blocks = max_blocks, .cap = kCap, .idx_block = kR, .counts = Span{}}).ok);
    const std::vector<float> dsc = download_floats(dev, ssc);
    const std::vector<int32_t> ids = download_ints(dev, sids);
    for (int qi = 0; qi < nq; ++qi) {
        const Step& s = steps[(size_t) qi];
        // the scores in double from the keys the device holds, rounded to float as the kernel's would be (the selection compares floats)
        std::vector<float> sc((size_t) s.n_bid + 1);
        for (int b = 0; b <= s.n_bid; ++b) {
            const float* key = b == s.n_bid ? dead.data() : &pooled[(size_t) b * kD];
            double sum = 0;
            for (int h = 0; h < kS.idx_n_head; ++h) {
                double d = 0;
                for (int i = 0; i < kD; ++i) d += (double) key[i] * qv[((size_t) qi * kS.idx_n_head + h) * kD + i];
                sum += d > 0 ? d : 0;
            }
            sc[(size_t) b] = (float) sum;
        }
        if (s.n_kv % kR != 0) sc[(size_t) s.n_bid] = dsc[(size_t) qi * max_blocks + s.n_bid];   // the forced tail: the kernel's float
        std::vector<float> dev_scores(dsc.begin() + (size_t) qi * max_blocks, dsc.begin() + (size_t) qi * max_blocks + s.n_bid + 1);
        CHECK_MSG(worst_rel(dev_scores, std::vector<double>(sc.begin(), sc.end())) <= kPoolTol, "chain: query %d scores differ", qi);
        // the ids: the reference over the device's own scores (the comparison of the selection alone), then over the double scores (a near tie could differ: it must not)
        const std::vector<int32_t> want = select_ref(dev_scores, s, SelVariant::Right), want2 = select_ref(sc, s, SelVariant::Right);
        const std::vector<int32_t> have(ids.begin() + (size_t) qi * kCap, ids.begin() + (size_t) qi * kCap + want.size());
        CHECK_MSG(have == want, "chain: query %d (n_kv %d): the selected ids differ from the reference over the device's scores", qi, s.n_kv);
        CHECK_MSG(have == want2, "chain: query %d (n_kv %d): the selected ids differ from the reference over the double scores", qi, s.n_kv);
        std::printf("chain: query %d, n_kv %d, width %d: %zu ids exactly the reference's\n", qi, s.n_kv, s.width, want.size());
    }
    for (Span* t : {&st, &sd, &sp, &sbp, &sg, &stab, &sq, &sst, &ssc, &sids}) dev.free(t->buf);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    static const vkt::Mode modes[] = {
        {"kv", mode_kv},
        {"idx", mode_idx},
        {"scores", mode_scores},
        {"topk", mode_topk},
        {"chain", mode_chain},
        {"sel", mode_sel},
    };
    return vkt::run_modes(argc, argv, "vulkan_qsa_select_test", "usage: vulkan_qsa_select_test kv | idx | scores | topk | sel | chain\n", modes);
}

// tests/offload/ple_rows_test.cpp - the n-gram embedding's host side: the hash against golden values (restated independently from the
// engine's header, with each of its five traps asserted observable), the hash constants read from the pack's metadata, the right
// rows read from a synthetic pack's table range through both I/O paths (direct reads and the memory fallback), a range the file does not
// hold refused with both sizes, and the row decode against the formulas. No device, no model.
#include "synthetic_pack.hpp"
#include "values_checksum.hpp"
#include "basalt/offload/ple_rows.hpp"

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt::offload;
using namespace synth;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int32_t kEos = 248044;

// the hash restated for the test, with one switch for each rival reading the engine's header warns of (ngram.hpp:12-22)
struct Rival {
    bool sum = false;          // + instead of ^
    bool mask = false;         // & (vocab - 1) instead of % vocab
    bool no_propagate = false; // an EOS replaces its own position only
    bool null_is_zero = false; // a missing predecessor is token 0
    bool own_cuts = false;     // the token's own EOS cuts its context
    bool backwards = false;    // the window read newest-last
};

void reference_rows(int32_t tok, int32_t oldest, int32_t newest, const PleConsts& c, const Rival& r, uint32_t* out) {
    int64_t ctx[3] = {tok, 0, 0};
    const int32_t pred[2] = {r.backwards ? oldest : newest, r.backwards ? newest : oldest};
    bool cut = r.own_cuts && tok == c.eos;
    for (int s = 1; s <= 2; ++s) {
        int32_t t = pred[s - 1];
        if (r.null_is_zero && t < 0) t = 0;
        const bool is_cut = t < 0 || t == c.eos;
        cut = r.no_propagate ? is_cut : (cut || is_cut);
        ctx[s] = cut ? c.eos : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * c.mult[0];
        for (int j = 1; j < n; ++j) {
            const uint64_t term = (uint64_t) ctx[j] * c.mult[j];
            mixed = r.sum ? mixed + term : mixed ^ term;
        }
        for (int g = 0; g < 8; ++g) {
            const int h = (n - 2) * 8 + g;
            out[h] = (uint32_t) ((r.mask ? mixed & (c.vocab[h] - 1) : mixed % c.vocab[h]) + c.offset[h]);
        }
    }
}

struct Golden { int32_t tok, oldest, newest; uint32_t rows[16]; const char* what; };
// from an independent python restatement of the same description, with the published constants
const Golden kGolden[] = {
    {5, 7, 9, {646423, 32702002, 58729993, 79169364, 82403257, 116814693, 128431763, 157254641, 178138521, 191841642, 217828929, 223508045, 240360222, 277212612, 289496756, 310917244}, "plain"},
    {100, 100, 100, {9407094, 20173042, 45559279, 69103631, 83573577, 101730957, 128967681, 145284460, 164048289, 191371501, 216585384, 234359725, 248028597, 261698159, 299588434, 309039520}, "equal tokens"},
    {11, kEos, 33, {14337152, 30528389, 48624599, 73959951, 95676579, 102915579, 133774262, 148252638, 175958839, 193735527, 202959879, 231533456, 244198236, 277222833, 288310958, 304350691}, "eos at the oldest"},
    {11, 33, kEos, {13555483, 24877159, 54278900, 63631058, 98394898, 117447587, 136774765, 157274238, 173487882, 192109366, 213364329, 236577563, 258758149, 262164274, 283572184, 312653920}, "eos at the newest cuts the older one too"},
    {kEos, 5, 6, {14335253, 31790438, 54927662, 68258502, 92842377, 101977718, 126562683, 147655513, 179956454, 199940401, 205271818, 232253011, 243356986, 275519406, 299808830, 303018794}, "the token's own eos cuts nothing"},
    {11, -1, 4, {11059884, 30688394, 40502789, 74243143, 86020705, 109946650, 135835572, 143687432, 163420230, 187342542, 217069708, 232790880, 248527458, 264623598, 290069041, 317894731}, "no predecessor before the newest"},
    {0, 0, 0, {0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275}, "token 0 is a real token"},
    {11, 4, -1, {13555483, 24877159, 54278900, 63631058, 98394898, 117447587, 136774765, 157274238, 173487882, 192109366, 213364329, 236577563, 258758149, 262164274, 283572184, 312653920}, "no newest predecessor"},
};

bool same_rows(const uint32_t* a, const uint32_t* b) { return std::memcmp(a, b, 16 * sizeof(uint32_t)) == 0; }

const int8_t kCodebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp(1.0f + (float) m / 1024.0f, e - 15);
    return (h & 0x8000) ? -v : v;
}
// what the table's row r decodes to, from the formula, not from the library
void expected_row(int r, float* out) {
    uint8_t raw[kPleRowBytes];
    ple_row_bytes(r, raw);
    const float d = half_to_float((uint16_t) (raw[0] | (raw[1] << 8)));
    for (int j = 0; j < 16; ++j) {
        out[j] = d * (float) kCodebook[raw[2 + j] & 15];
        out[j + 16] = d * (float) kCodebook[raw[2 + j] >> 4];
    }
}

PleConsts tiny_consts() {
    PleConsts c;
    for (int i = 0; i < 3; ++i) c.mult[i] = kPleMult[i];
    for (int h = 0; h < 16; ++h) {
        c.vocab[h] = ple_vocab_of(h);
        c.offset[h] = ple_offset_of(h);
    }
    c.eos = kPleEos;
    return c;
}

struct Way { const char* name; PleIo mode; bool deny; bool expect_ram; };

// the path in use is the one that was asked for: a direct request is served by direct reads, and a request that fell back to memory says why
bool mode_as_asked(const Way& w, PleIo mode, const std::string& note) {
    if (w.expect_ram) return mode == PleIo::Ram;
    if (w.mode == PleIo::Direct) return mode == PleIo::Direct;
    return mode == PleIo::Direct || (mode == PleIo::Ram && !note.empty());
}

}  // namespace

// ---- the hash against golden values, and each trap observable
static void test_hash_golden() {
    const PleConsts c = ple_published_consts();
    CHECK(c.mult[0] == 23703573157769ull && c.mult[2] == 8052911324071ull && c.vocab[0] == 20000003 && c.vocab[15] == 20000171 &&
          c.offset[15] == 300001275 && c.eos == kEos);
    for (int h = 0; h < 16; ++h) {   // the offsets are the running sum of the vocabularies
        uint64_t sum = 0;
        for (int i = 0; i < h; ++i) sum += c.vocab[i];
        CHECK(c.offset[h] == sum);
    }
    for (const Golden& g : kGolden) {
        const int32_t prev[2] = {g.oldest, g.newest};
        uint32_t got[16], ref[16];
        ple_rows(&g.tok, prev, 1, c, got);
        reference_rows(g.tok, g.oldest, g.newest, c, Rival{}, ref);
        if (!same_rows(got, g.rows)) std::fprintf(stderr, "golden mismatch: %s\n", g.what);
        CHECK(same_rows(got, g.rows));
        CHECK(same_rows(ref, g.rows));   // the restatement in this test agrees too, so the rivals below differ from a true reading
    }
    // each rival reading gives a valid index in range and a different row on the case built for it
    const auto differs = [&](const Golden& g, const Rival& r) {
        uint32_t got[16];
        reference_rows(g.tok, g.oldest, g.newest, c, r, got);
        for (int i = 0; i < 16; ++i) CHECK(got[i] < 320001536u);
        return !same_rows(got, g.rows);
    };
    Rival r;
    r = {}; r.sum = true;           CHECK(differs(kGolden[0], r));
    r = {}; r.mask = true;          CHECK(differs(kGolden[0], r));
    r = {}; r.no_propagate = true;  CHECK(differs(kGolden[3], r));
    r = {}; r.null_is_zero = true;  CHECK(differs(kGolden[5], r));
    r = {}; r.own_cuts = true;      CHECK(differs(kGolden[4], r));
    r = {}; r.backwards = true;     CHECK(differs(kGolden[0], r));
    // the sequence form takes the predecessors from the sequence itself
    const int32_t seq[4] = {kEos, 5, 6, 7};
    uint32_t rows4[4 * 16], one[16];
    ple_rows_of_sequence(seq, 4, c, rows4);
    const int32_t first[2] = {-1, -1};
    ple_rows(&seq[0], first, 1, c, one);
    CHECK(same_rows(rows4, one));
    const int32_t third[2] = {5, 6};
    ple_rows(&seq[3], third, 1, c, one);
    CHECK(same_rows(rows4 + 3 * 16, one));
    const int64_t ctx[3] = {3, 5, 9};
    CHECK(ple_mixed(ctx, c.mult, 2) == ((3 * c.mult[0]) ^ (5 * c.mult[1])));
}

// ---- the hash constants come from the pack's metadata
static void test_hash_constants(TempDir& d) {
    Pack pack;
    std::string err;
    const bool ok = open_spec(d.path, Spec{}, kTiny, pack, err);
    if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
    CHECK(ok);
    const PleConsts want = tiny_consts();
    CHECK(std::memcmp(pack.ple_consts.mult, want.mult, sizeof want.mult) == 0 && std::memcmp(pack.ple_consts.vocab, want.vocab, sizeof want.vocab) == 0 &&
          std::memcmp(pack.ple_consts.offset, want.offset, sizeof want.offset) == 0 && pack.ple_consts.eos == kPleEos);
    Spec bad;
    bad.ple_consts_heads = 15;
    Pack p2;
    CHECK(!open_spec(d.path, bad, kTiny, p2, err));
    CHECK(has(err, "head_vocab_sizes") && has(err, "15") && has(err, "16"));
    Spec none;
    none.ple_consts = false;
    CHECK(!open_spec(d.path, none, kTiny, p2, err));
    CHECK(has(err, "layer_multipliers"));
    // a small span of the pack, read whole
    std::vector<uint8_t> bytes;
    CHECK(read_span(pack.ple.span, 0, 3 * kPleRowBytes, bytes, err) && bytes.size() == 3 * kPleRowBytes);
    uint8_t row1[kPleRowBytes];
    ple_row_bytes(1, row1);
    CHECK(bytes.size() == 54 && std::memcmp(bytes.data() + kPleRowBytes, row1, kPleRowBytes) == 0);
    CHECK(!read_span(pack.ple.span, pack.ple.span.bytes - 4, 8, bytes, err) && has(err, "past"));
}

// ---- the right rows through each I/O path
static void test_rows_each_path(TempDir& d) {
    Pack pack;
    std::string err;
    CHECK(open_spec(d.path, Spec{}, kTiny, pack, err));
    const PleConsts c = tiny_consts();
    const int32_t toks[3] = {5, 200, 7};
    const int32_t prev[6] = {1, 2, 3, 4, kPleNullToken, 6};
    // the rows the hash picks, and what each decodes to, from the formulas
    std::vector<uint32_t> want_rows(3 * 16);
    std::vector<float> want((size_t) 3 * 16 * 32);
    for (int t = 0; t < 3; ++t) {
        reference_rows(toks[t], prev[2 * t], prev[2 * t + 1], c, Rival{}, &want_rows[(size_t) t * 16]);
        for (int h = 0; h < 16; ++h) {
            CHECK(want_rows[(size_t) t * 16 + h] < (uint32_t) kPleRows);
            expected_row((int) want_rows[(size_t) t * 16 + h], &want[((size_t) t * 16 + h) * 32]);
        }
    }
    const Way ways[] = {{"ram", PleIo::Ram, false, true}, {"direct", PleIo::Direct, false, false},
                        {"auto", PleIo::Auto, false, false}, {"auto with direct reads denied", PleIo::Auto, true, true}};
    for (const Way& w : ways) {
        PleRows rows;
        PleRowsOptions opt;
        opt.mode = w.mode;
        opt.deny_direct = w.deny;
        std::string e;
        const bool opened = rows.open(pack, opt, e);
        if (!opened && w.mode == PleIo::Direct) {   // this file system or platform refuses direct reads: the fallback below is what runs
            std::printf("direct reads not available here (%s): the memory path is the one this host runs\n", e.c_str());
            continue;
        }
        if (!opened) std::fprintf(stderr, "%s: %s\n", w.name, e.c_str());
        CHECK(opened);
        if (!opened) continue;
        CHECK(rows.rows() == (uint64_t) kPleRows && rows.row_bytes() == (uint32_t) kPleRowBytes && rows.dim() == 32 && rows.type_id() == 20);
        if (w.deny) CHECK(rows.mode() == PleIo::Ram && !rows.note().empty());
        if (w.mode == PleIo::Ram) CHECK(rows.mode() == PleIo::Ram && rows.note().empty());
        CHECK(mode_as_asked(w, rows.mode(), rows.note()));
        std::vector<uint8_t> raw(3 * kPleRowBytes);
        const uint32_t ids[3] = {0, 999, 500};
        CHECK(rows.read(ids, 3, raw.data(), e));
        for (int i = 0; i < 3; ++i) {
            uint8_t exp[kPleRowBytes];
            ple_row_bytes((int) ids[i], exp);
            CHECK(std::memcmp(raw.data() + i * kPleRowBytes, exp, kPleRowBytes) == 0);
        }
        const uint32_t past[1] = {1000};
        CHECK(!rows.read(past, 1, raw.data(), e) && has(e, "1000"));
        std::vector<float> got(want.size());
        CHECK(rows.embed(toks, prev, 3, c, got.data(), e));
        CHECK(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0);
        std::printf("ple rows via %s: %s\n", w.name, rows.mode() == PleIo::Ram ? "memory" : "direct reads");
    }
}

// ---- a range the file does not hold is refused with both sizes, on every path
static void test_range_refused(TempDir& d) {
    Pack pack;
    std::string err;
    const std::string path = write_pack(d.path / "cut.basalt", sections(Spec{}));
    CHECK(basalt::offload::read_pack(path, kTiny, pack, err));
    const uint64_t need = pack.ple.span.offset + pack.ple.span.bytes;
    fs::resize_file(path, need - 5000);   // the file is cut after the pack was read
    for (PleIo mode : {PleIo::Ram, PleIo::Direct, PleIo::Auto}) {
        PleRows rows;
        PleRowsOptions opt;
        opt.mode = mode;
        std::string e;
        CHECK(!rows.open(pack, opt, e));
        CHECK(has(e, "truncated") && has(e, std::to_string(need).c_str()) && has(e, std::to_string(need - 5000).c_str()));
        CHECK(!rows.is_open());
    }
    PleRows closed;
    std::string e;
    uint8_t b[18];
    const uint32_t id = 0;
    CHECK(!closed.read(&id, 1, b, e));
}

// ---- the row decode against the formulas
static void test_row_decode() {
    uint8_t raw[kPleRowBytes];
    float got[32], want[32];
    ple_row_bytes(9, raw);
    CHECK(ple_decode_row(20, raw, 32, got));
    expected_row(9, want);
    CHECK(std::memcmp(got, want, sizeof want) == 0);
    // Q8_0: fp16 scale then 32 int8 codes
    uint8_t q8[34];
    const uint16_t sc = to_half_bits(0.25f);
    q8[0] = (uint8_t) sc;
    q8[1] = (uint8_t) (sc >> 8);
    for (int j = 0; j < 32; ++j) q8[2 + j] = (uint8_t) (int8_t) (j * 7 - 100);
    CHECK(ple_decode_row(8, q8, 32, got));
    for (int j = 0; j < 32; ++j) CHECK(got[j] == 0.25f * (float) (j * 7 - 100));
    // BF16: the high half of an f32
    uint16_t bf[4] = {0x3f80, 0xc000, 0x0000, 0x4048};
    CHECK(ple_decode_row(30, (const uint8_t*) bf, 4, got));
    CHECK(got[0] == 1.0f && got[1] == -2.0f && got[2] == 0.0f && std::fabs(got[3] - 3.125f) < 1e-6f);
    CHECK(!ple_decode_row(1, raw, 32, got));   // F16 rows are not a table form
}

// ---- the fingerprint of the decoded values is order-sensitive: the sums alone cannot tell two vectors of values apart
static void test_values_checksum() {
    const std::vector<float> a = {1.0f, 2.0f}, b = {2.0f, 1.0f};
    double sum_a = 0, abs_a = 0, sum_b = 0, abs_b = 0;
    for (float v : a) { sum_a += v; abs_a += std::fabs((double) v); }
    for (float v : b) { sum_b += v; abs_b += std::fabs((double) v); }
    CHECK(sum_a == sum_b && abs_a == abs_b);   // the two aggregates the inspector printed are the same
    CHECK(values::fnv1a_f32(a) != values::fnv1a_f32(b));   // the checksum is not
    CHECK(values::fnv1a_f32(a) == values::fnv1a_f32(a));   // and the same values have the same checksum
    CHECK(values::fnv1a_f32({}) == values::fnv1a_f32(std::vector<float>{}));
}

int main() {
    TempDir d;
    test_hash_golden();
    test_hash_constants(d);
    test_rows_each_path(d);
    test_range_refused(d);
    test_row_decode();
    test_values_checksum();
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("ple_rows_test: ok\n");
    return 0;
}

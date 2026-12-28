// tests/offload/trace_compare_test.cpp - teacher-forced parity tooling (tests/offload/trace_compare.hpp): the engine's trace format, the per-step comparison (KL, top-1, largest
// logit difference, the first step above a threshold) against hand-computed values, and the recorder's teacher forcing. No device.
#include "trace_compare.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

using namespace tracecmp;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

static Trace make(int64_t V, const std::vector<std::vector<float>>& rows) {
    Trace t;
    t.n_vocab = V;
    for (const auto& r : rows) {
        t.tokens.push_back(argmax_of(r.data(), V));
        t.logits.insert(t.logits.end(), r.begin(), r.end());
    }
    return t;
}

// identical traces: nothing differs
static void test_identical() {
    const Trace a = make(4, {{1, 2, 3, 4}, {4, 3, 2, 1}, {0, 0, 5, 0}});
    const Summary s = compare(a, a, 1e-3);
    CHECK(s.why.empty() && s.steps == 3 && s.bitwise == 3 && s.top1_agree == 3 && s.mean_kl == 0 && s.max_kl == 0 && s.max_abs == 0 && s.first_above == -1);
}

// KL by hand: p = (1/2, 1/2), q = (1/4, 3/4): KL(p || q) = 1/2 ln 2 + 1/2 ln(2/3) = 0.14384103622589045
static void test_kl_by_hand() {
    const Trace ref = make(2, {{0, 0}, {1, 3}, {2, 2}});
    const Trace run = make(2, {{0, std::log(3.0f)}, {1 + 7, 3 + 7}, {2, 5}});   // step 1: a shift of every logit changes nothing; step 2: p = 1/2, 1/2 against q = (1/(1+e^3), ...)
    const Summary s = compare(ref, run, 0.1);
    CHECK(s.why.empty() && s.steps == 3);
    CHECK(std::fabs(s.per_step[0].kl - 0.14384103622589045) < 1e-6);
    CHECK(!s.per_step[0].top1);            // ref ties at index 0, run picks index 1
    CHECK(s.per_step[1].kl < 1e-6 && s.per_step[1].top1 && std::fabs(s.per_step[1].max_abs - 7.0) < 1e-6);   // the shift is a large logit difference and no KL
    const double q1 = 1.0 / (1.0 + std::exp(3.0)), want2 = 0.5 * std::log(0.5 / q1) + 0.5 * std::log(0.5 / (1.0 - q1));
    CHECK(std::fabs(s.per_step[2].kl - want2) < 1e-5);
    CHECK(s.first_above == 0 || s.first_above == 2);
    CHECK(s.first_above == 0);               // step 0's KL 0.1438 is above 0.1 and is the first
    CHECK(compare(ref, run, 0.2).first_above == 2);   // the threshold names the step: 0.1438 is under it, step 2's is over it
    CHECK(compare(ref, run, 100.0).first_above == -1);
    CHECK(s.max_kl_step == 2 && std::fabs(s.max_kl - want2) < 1e-5);
    CHECK(std::fabs(s.mean_kl - (s.per_step[0].kl + s.per_step[1].kl + s.per_step[2].kl) / 3.0) < 1e-12);
    CHECK(s.top1_agree == 1);   // only step 1 agrees: steps 0 and 2 tie in the reference and the run picks the other
    const std::string t = text(s);
    CHECK(t.find("summary: 3 steps") != std::string::npos && t.find("first step with KL above 0.1: step 0") != std::string::npos && t.find("DIFFERENT") != std::string::npos);
}

// the detail of one step: is the difference a SCALE (a temperature, a softcap), a SHIFT, a few tokens, or noise? A run whose logits are 1.3 times the reference's, shifted by 7
static void test_detail() {
    constexpr int V = 64;
    std::vector<float> a(V), b(V);
    for (int i = 0; i < V; ++i) { a[(size_t) i] = -0.37f * (float) i + 0.8f * std::sin((float) i); b[(size_t) i] = 1.3f * a[(size_t) i] + 7.0f; }
    const Trace ref = make(V, {a}), run = make(V, {b});
    const Detail d = detail(ref, run, 0, 20, 8);
    CHECK(d.why.empty());
    CHECK(std::fabs(d.slope - 1.3) < 1e-3 && std::fabs(d.correlation - 1.0) < 1e-6);        // a pure scale: the fit finds it
    CHECK(d.kl_after_fit < 1e-9 && d.kl > 1e-3);                                             // and the KL is all of it
    CHECK(d.ref_top.size() == 8 && d.run_top.size() == 8 && d.ref_top[0].first == argmax_of(a.data(), V) && d.ref_top[0].second >= d.ref_top[1].second);
    CHECK(d.tail_mass_ref == 0.0 || d.tail_from == 20);
    // a run that differs in the tail only: ids from 20 up get extra logit, the head is the reference's
    std::vector<float> c = a;
    for (int i = 20; i < V; ++i) c[(size_t) i] += 6.0f;
    const Detail t = detail(ref, make(V, {c}), 0, 20, 8);
    CHECK(t.tail_mass_run > 100.0 * t.tail_mass_ref && t.kl_after_fit > 0.3 * t.kl);   // the mass moved to the tail ids, and no line explains it
    CHECK(detail(ref, make(V, {a}), 5, 20, 8).why.find("step") != std::string::npos);      // no such step
}

// different vocabularies cannot be compared
static void test_vocabularies() {
    const Summary s = compare(make(2, {{0, 1}}), make(3, {{0, 1, 2}}), 1e-3);
    CHECK(!s.why.empty() && s.steps == 0);
}

// the file: the engine's header, the sizes, a round trip
static void test_file() {
    const Trace a = make(5, {{1, 2, 3, 4, 5}, {5, 4, 3, 2, 1}});
    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : ".") + "/trace_compare_test.bin";
    std::string err;
    CHECK(write_trace(path, a, err));
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK((size_t) f.tellg() == 8 + 16 + 4 * 2 + 4 * 2 * 5);
    f.seekg(0);
    char magic[8];
    f.read(magic, 8);
    CHECK(std::memcmp(magic, "BGPUTR1\0", 8) == 0);
    Trace b;
    CHECK(read_trace(path, b, err) && b.n_vocab == 5 && b.tokens == a.tokens && b.logits == a.logits);
    Trace bad;
    CHECK(!read_trace(path + ".absent", bad, err) && err.find("cannot read") != std::string::npos);
    std::remove(path.c_str());
}

// a malformed header is refused before anything is allocated: a vocabulary that wraps the size of the logits, one that asks for an enormous
// allocation, and a file shorter than the header says
static void test_bad_header() {
    const std::string dir = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : ".") + "/trace_compare_test_bad_";
    const auto header = [&](const std::string& path, int64_t n_vocab, int64_t steps, int n_tokens) {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        std::fwrite(kMagic, 1, 8, f);
        const int64_t head[2] = {n_vocab, steps};
        std::fwrite(head, sizeof head[0], 2, f);
        const int32_t tok[4] = {1, 2, 3, 4};
        if (n_tokens > 0) std::fwrite(tok, 4, (size_t) n_tokens, f);
        std::fclose(f);
    };
    Trace t;
    std::string err;
    header(dir + "wrap", (int64_t) 1 << 62, 4, 4);   // 4 steps of 2^62 ids: the size of the logits wraps to zero
    CHECK(!read_trace(dir + "wrap", t, err) && err.find("vocabulary") != std::string::npos);
    header(dir + "huge", INT64_MAX, 1, 0);          // one step of INT64_MAX ids: an enormous allocation
    CHECK(!read_trace(dir + "huge", t, err) && err.find("vocabulary") != std::string::npos);
    header(dir + "short", 1024, 8, 0);              // a vocabulary within the bound, a file that holds none of the logits
    CHECK(!read_trace(dir + "short", t, err) && err.find("bytes") != std::string::npos);
    header(dir + "steps", 8, (int64_t) 1 << 20, 0); // as many steps as the bound allows, and no file for them
    CHECK(!read_trace(dir + "steps", t, err));
    for (const char* n : {"wrap", "huge", "short", "steps"}) std::remove((dir + n).c_str());
}

// the recorder: the prompt but its last token is fed without logits; free-running follows its own picks, teacher-forced follows the reference's
static void test_recorder() {
    constexpr int V = 16;
    std::vector<int> fed;
    const auto step = [&](int token, std::vector<float>* logits, int& pick, std::string&) {
        fed.push_back(token);
        pick = (token * 7 + 3) % V;
        if (logits) {
            logits->assign((size_t) V, 0.0f);
            (*logits)[(size_t) pick] = 5.0f;
        }
        return true;
    };
    Trace free_run;
    std::string err;
    CHECK(record(step, {2, 4, 6}, 4, V, nullptr, free_run, err));
    CHECK(fed.size() == 2 + 4 && fed[0] == 2 && fed[1] == 4 && fed[2] == 6);   // 2 prompt tokens without logits, then the last prompt token and 3 of the picks
    CHECK(free_run.steps() == 4 && free_run.n_vocab == V && free_run.tokens[0] == (6 * 7 + 3) % V);
    CHECK(fed[3] == free_run.tokens[0] && fed[4] == free_run.tokens[1] && fed[5] == free_run.tokens[2]);
    fed.clear();
    const std::vector<int32_t> teacher = {9, 1, 5, 12, 8};
    Trace forced_run;
    CHECK(record(step, {2, 4, 6}, 4, V, &teacher, forced_run, err));
    CHECK(fed.size() == 6 && fed[3] == 9 && fed[4] == 1 && fed[5] == 5);       // the reference's tokens, not this run's picks
    CHECK(forced_run.tokens[1] == (9 * 7 + 3) % V && forced_run.tokens[1] != free_run.tokens[1]);
    CHECK(record(step, {2}, 1, V, nullptr, forced_run, err) == false && err.find("two tokens") != std::string::npos);
    const auto bad = [&](int, std::vector<float>* l, int& p, std::string&) { p = 0; if (l) l->assign(3, 0.0f); return true; };
    CHECK(!record(bad, {1, 2}, 1, V, nullptr, forced_run, err) && err.find("logits") != std::string::npos);
}

int main() {
    test_identical();
    test_kl_by_hand();
    test_detail();
    test_vocabularies();
    test_file();
    test_bad_header();
    test_recorder();
    if (g_fail == 0) std::printf("trace_compare_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}

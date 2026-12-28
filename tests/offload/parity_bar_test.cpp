// tests/offload/parity_bar_test.cpp - the parity bar's checker (tests/offload/parity_bar.hpp) on FAKE traces built to break each clause in turn: the median-KL limit against
// the engine's own spread, the perplexity limit, the clauses that cannot be computed, and a manifest read from files. No device.
#include "parity_bar.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

using tracecmp::Trace;

constexpr int V = 32, STEPS = 40;

// a trace of STEPS steps of V logits: the reference's, or the reference's plus noise of the given size
static Trace make(const Trace* base, double noise, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0f, 1.0f);
    Trace t;
    t.n_vocab = V;
    for (int s = 0; s < STEPS; ++s) {
        for (int i = 0; i < V; ++i) {
            const float v = base ? base->logits[(size_t) s * V + i] + (float) noise * n(rng) : 2.0f * n(rng);
            t.logits.push_back(v);
        }
        t.tokens.push_back(tracecmp::argmax_of(&t.logits[(size_t) s * V], V));
    }
    return t;
}

static const parity::Clause* find(const std::vector<parity::Clause>& cs, const char* name) {
    for (const parity::Clause& c : cs)
        if (c.name.rfind(name, 0) == 0) return &c;
    return nullptr;
}

static std::vector<double> logprobs(double each, int n) { return std::vector<double>((size_t) n, each); }

// the numbers behind it
static void test_numbers() {
    CHECK(std::fabs(parity::quantile({1, 2, 3, 4, 5}, 0.5) - 3.0) < 1e-12 && std::fabs(parity::quantile({1, 2, 3, 4}, 0.5) - 2.5) < 1e-12);
    CHECK(std::fabs(parity::quantile({0, 10}, 0.9) - 9.0) < 1e-12 && parity::quantile({}, 0.5) == 0);
    CHECK(std::fabs(parity::perplexity(logprobs(std::log(0.5), 4)) - 2.0) < 1e-12);
}

// (a) Vulkan as close to CUDA N256 as CUDA's own placements are: PASS; ten times as far: FAIL; (b) is reported either way
static void test_median_clause(const Trace& c256, const Trace& c128) {
    const Trace near = make(&c256, 0.20, 3);
    const auto cs = parity::check_prompt("p", c256, c128, near);
    const parity::Clause* a = find(cs, "a median");
    const parity::Clause* b = find(cs, "b top-1");
    CHECK(a != nullptr && a->pass && b != nullptr && b->pass);
    CHECK(a->text.find("median KL") != std::string::npos && a->text.find("limit 2x") != std::string::npos && b->text.find("top-1 agreement") != std::string::npos);
    const Trace far = make(&c256, 3.0, 4);
    const auto fs = parity::check_prompt("p", c256, c128, far);
    CHECK(find(fs, "a median") != nullptr && !find(fs, "a median")->pass);
    CHECK(find(fs, "b top-1") != nullptr && find(fs, "b top-1")->pass);   // reported, never a limit
    bool ok = false;
    const std::string text = parity::text_of(fs, ok);
    CHECK(!ok && text.find("FAIL  p  a median KL") != std::string::npos && text.find("PASS  p  b top-1") != std::string::npos && text.find("parity bar: FAIL") != std::string::npos);
    // the limit is the median, not the mean: a Vulkan run with ONE wild step among good ones passes (a), as a median should
    Trace one = near;
    for (int i = 0; i < V; ++i) one.logits[(size_t) 5 * V + i] += 20.0f * (float) (i % 3);
    CHECK(find(parity::check_prompt("p", c256, c128, one), "a median")->pass);
}

// the limit is exactly 2x: a Vulkan run 2x the spread's noise passes only when its median does
static void test_limit_is_2x(const Trace& c256, const Trace& c128) {
    const parity::Spread e = parity::spread_of(c256, c128);
    Trace mid = make(&c256, 0.30 * 1.2, 5);   // a little farther than CUDA's own: under 2x of the median KL (KL grows with noise squared: 1.44x)
    const parity::Spread m = parity::spread_of(c256, mid);
    CHECK(m.median > e.median * 0.5 && m.median < 2.0 * e.median);
    CHECK(find(parity::check_prompt("p", c256, c128, mid), "a median")->pass);
    Trace beyond = make(&c256, 0.30 * 1.8, 6);   // 3.2x in KL
    CHECK(!find(parity::check_prompt("p", c256, c128, beyond), "a median")->pass);
}

// traces that cannot be compared (another vocabulary, no steps) FAIL both clauses by saying so, never pass silently
static void test_incomparable(const Trace& c256, const Trace& c128) {
    Trace other;
    other.n_vocab = 7;
    const auto cs = parity::check_prompt("p", c256, c128, other);
    CHECK(!find(cs, "a median")->pass && !find(cs, "b top-1")->pass && find(cs, "a median")->text.find("cannot compare") != std::string::npos);
}

// (c) perplexity: Vulkan equal, 0.5 percent off, 2 percent off, and a different length
static void test_perplexity() {
    const std::vector<double> ref = logprobs(std::log(0.25), 300), half = logprobs(std::log(0.25) - 0.03, 300);
    CHECK(parity::check_perplexity("heldout", ref, half, ref).pass);
    CHECK(parity::check_perplexity("heldout", ref, half, logprobs(std::log(0.25) - 0.005, 300)).pass);       // +0.5 percent
    const parity::Clause bad = parity::check_perplexity("heldout", ref, half, logprobs(std::log(0.25) - 0.02, 300));   // +2 percent
    CHECK(!bad.pass && bad.text.find("CUDA N128") != std::string::npos && bad.text.find("limit 1%") != std::string::npos);
    CHECK(!parity::check_perplexity("heldout", ref, half, logprobs(std::log(0.25), 299)).pass);
    CHECK(!parity::check_perplexity("heldout", {}, half, ref).pass);
    // the memorisation guard prints and changes no verdict: a CUDA N256 perplexity of 1.02 warns, one of 4 does not
    const std::vector<double> mem = logprobs(std::log(1.0 / 1.02), 300);
    const parity::Clause w = parity::check_perplexity("heldout", mem, mem, mem);
    CHECK(w.pass && w.text.find("WARNING") != std::string::npos && w.text.find("may be memorised") != std::string::npos);
    CHECK(parity::check_perplexity("heldout", ref, half, ref).text.find("WARNING") == std::string::npos);
    // a lower perplexity (better) by more than 1 percent also fails: the bar is closeness, not a floor
    CHECK(!parity::check_perplexity("heldout", ref, half, logprobs(std::log(0.25) + 0.02, 300)).pass);
}

static std::string manifest_dir() { return std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : ".") + "/parity_bar_test_"; }

static void write_manifest(const std::string& dir, const std::string& body) { std::ofstream(dir + "m.txt") << body; }

// a manifest read from files, through run_manifest
static void test_manifest_runs(const Trace& c256, const Trace& c128) {
    const std::string dir = manifest_dir();
    std::string err;
    const Trace near = make(&c256, 0.20, 3), far = make(&c256, 3.0, 4);
    CHECK(tracecmp::write_trace(dir + "c256", c256, err) && tracecmp::write_trace(dir + "c128", c128, err) && tracecmp::write_trace(dir + "near", near, err) &&
          tracecmp::write_trace(dir + "far", far, err));
    const auto rows = [&](const std::string& path, double lp) {
        std::ofstream f(path);
        for (int i = 0; i < 50; ++i) f << (63 + i) << "\t" << (100 + i) << "\t" << lp << "\t4.1\t5:-1.0\n";
    };
    rows(dir + "r256", std::log(0.25));
    rows(dir + "r128", std::log(0.25) - 0.03);
    rows(dir + "rv", std::log(0.25) - 0.004);
    rows(dir + "rbad", std::log(0.25) - 0.05);
    write_manifest(dir, "# a good run\nprompt prose cuda256=" + dir + "c256 cuda128=" + dir + "c128 vulkan=" + dir + "near\nppl heldout cuda256=" + dir + "r256 cuda128=" + dir + "r128 vulkan=" + dir + "rv\n");
    auto cs = parity::run_manifest(dir + "m.txt", err);
    bool ok = false;
    std::string text = parity::text_of(cs, ok);
    CHECK(err.empty() && cs.size() == 3 && ok && text.find("parity bar: PASS") != std::string::npos);
    write_manifest(dir, "prompt prose cuda256=" + dir + "c256 cuda128=" + dir + "c128 vulkan=" + dir + "far\nppl heldout cuda256=" + dir + "r256 cuda128=" + dir + "r128 vulkan=" + dir + "rv\n");
    cs = parity::run_manifest(dir + "m.txt", err);
    text = parity::text_of(cs, ok);
    CHECK(!ok && text.find("FAIL  prose  a median KL") != std::string::npos && text.find("PASS  heldout  c perplexity") != std::string::npos);
    write_manifest(dir, "prompt prose cuda256=" + dir + "c256 cuda128=" + dir + "c128 vulkan=" + dir + "near\nppl heldout cuda256=" + dir + "r256 cuda128=" + dir + "r128 vulkan=" + dir + "rbad\n");
    cs = parity::run_manifest(dir + "m.txt", err);
    text = parity::text_of(cs, ok);
    CHECK(!ok && text.find("FAIL  heldout  c perplexity") != std::string::npos && text.find("PASS  prose  a median KL") != std::string::npos);
}

// the perplexity clause compares texts: rows with the same probabilities but another target (or another position) are not the same text, and the clause says so
static void test_rows_must_match() {
    const std::string dir = manifest_dir();
    std::string err;
    const auto rows = [&](const std::string& path, double lp, long target_of) {
        std::ofstream f(path);
        for (int i = 0; i < 50; ++i) f << (63 + i) << "\t" << target_of + i << "\t" << lp << "\t4.1\t5:-1.0\n";
    };
    rows(dir + "r256", std::log(0.25), 100);
    rows(dir + "r128", std::log(0.25) - 0.03, 100);
    rows(dir + "rv_other_target", std::log(0.25) - 0.004, 900);   // the same probabilities, other targets
    {   // the same targets, other positions
        std::ofstream f(dir + "rv_other_pos");
        for (int i = 0; i < 50; ++i) f << (963 + i) << "\t" << (100 + i) << "\t" << std::log(0.25) - 0.004 << "\t4.1\t5:-1.0\n";
    }
    write_manifest(dir, "ppl heldout cuda256=" + dir + "r256 cuda128=" + dir + "r128 vulkan=" + dir + "rv_other_target\n");
    auto cs = parity::run_manifest(dir + "m.txt", err);
    bool ok = false;
    std::string text = parity::text_of(cs, ok);
    CHECK(err.empty() && cs.size() == 1 && !ok && text.find("FAIL  heldout  c perplexity") != std::string::npos && text.find("different texts") != std::string::npos);
    write_manifest(dir, "ppl heldout cuda256=" + dir + "r256 cuda128=" + dir + "r128 vulkan=" + dir + "rv_other_pos\n");
    cs = parity::run_manifest(dir + "m.txt", err);
    text = parity::text_of(cs, ok);
    CHECK(err.empty() && !ok && text.find("different texts") != std::string::npos);
    for (const char* n : {"rv_other_target", "rv_other_pos", "m.txt"}) std::remove((dir + n).c_str());
}

// the manifest itself: a missing key, an unknown line, an unreadable file, a row that is not a number, an empty manifest
static void test_manifest_errors() {
    const std::string dir = manifest_dir();
    std::string err;
    write_manifest(dir, "prompt prose cuda256=" + dir + "c256 vulkan=" + dir + "near\n");
    CHECK(parity::run_manifest(dir + "m.txt", err).empty() && err.find("cuda128=") != std::string::npos);
    write_manifest(dir, "check prose a=b\n");
    CHECK(parity::run_manifest(dir + "m.txt", err).empty() && err.find("not prompt or ppl") != std::string::npos);
    write_manifest(dir, "prompt prose cuda256=" + dir + "nope cuda128=" + dir + "c128 vulkan=" + dir + "near\n");
    CHECK(parity::run_manifest(dir + "m.txt", err).empty() && err.find("cannot read") != std::string::npos);
    { std::ofstream(dir + "rtext") << "63\t100\tabc\n"; }
    write_manifest(dir, "ppl heldout cuda256=" + dir + "rtext cuda128=" + dir + "r128 vulkan=" + dir + "rv\n");
    CHECK(parity::run_manifest(dir + "m.txt", err).empty() && err.find("not a number") != std::string::npos);
    write_manifest(dir, "# nothing\n");
    CHECK(parity::run_manifest(dir + "m.txt", err).empty() && err.find("no prompt or ppl") != std::string::npos);
    CHECK(parity::run_manifest(dir + "absent.txt", err).empty() && err.find("cannot read") != std::string::npos);
    for (const char* n : {"c256", "c128", "near", "far", "r256", "r128", "rv", "rbad", "rtext", "m.txt"}) std::remove((dir + n).c_str());
}

int main() {
    test_numbers();
    const Trace c256 = make(nullptr, 0, 1);
    const Trace c128 = make(&c256, 0.30, 2);   // the engine's own spread: a placement
    test_median_clause(c256, c128);
    test_limit_is_2x(c256, c128);
    test_incomparable(c256, c128);
    test_perplexity();
    test_manifest_runs(c256, c128);
    test_rows_must_match();
    test_manifest_errors();
    if (g_fail == 0) std::printf("parity_bar_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}

// tests/offload/parity_bar.hpp - the parity bar between the Vulkan model and the CUDA engine, checked (#2901), not remembered. Teacher-forced runs of the fixed inputs of
// tests/parity/qwen4/ (four natural-text prompts of 64 ids with 64 scored steps each, and a held-out text for perplexity) give, for each prompt, three traces: the CUDA engine
// with every expert on the card (N256), the CUDA engine with half of them (N128) and the Vulkan model. A KL of 0.5 between two correct implementations is the noise floor of
// this model on a high-entropy stream (a Q8_0 code that flips under float noise perturbs a layer by 6e-4, noise-floor.md), so the bar is relative, per prompt:
//   (a) the median KL of Vulkan against CUDA N256 is at most FACTOR (2) times the median KL of CUDA N256 against CUDA N128, the engine's own spread;
//   (b) the top-1 agreement of both pairs is reported beside it (no limit: it is what a reader asks next);
//   (c) on the held-out text, the perplexity of Vulkan is within 1 percent of CUDA N256's, and CUDA N128's is reported for scale.
// Each clause prints PASS or FAIL; the process exits non-zero on any FAIL (model_run --parity-bar MANIFEST).
//
// The manifest is lines of `prompt NAME cuda256=TRACE cuda128=TRACE vulkan=TRACE` and `ppl NAME cuda256=ROWS cuda128=ROWS vulkan=ROWS`, `#` for a comment; a TRACE is the
// BGPUTR1 file of trace_compare.hpp, ROWS a text file with `position TAB target TAB log probability ...` a line (the engine's score_top rows and model_run --ppl-out).
#pragma once

#include "trace_compare.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace parity {

inline constexpr double kMedianFactor = 2.0;    // clause (a)
inline constexpr double kPerplexityTolerance = 0.01;   // clause (c)
inline constexpr double kMemorisedPerplexity = 1.10;   // the report warns below this (print only)

struct Clause {
    std::string who, name;   // the prompt or text, and the clause: "a median KL", "b top-1", "c perplexity"
    bool pass = false;
    std::string text;
};

inline double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double at = q * (double) (v.size() - 1);
    const size_t lo = (size_t) std::floor(at), hi = (size_t) std::ceil(at);
    return v[lo] + (v[hi] - v[lo]) * (at - (double) lo);
}

struct Spread {
    int steps = 0, top1 = 0;
    double median = 0, mean = 0, p90 = 0;
    std::string why;
};

inline Spread spread_of(const tracecmp::Trace& ref, const tracecmp::Trace& run) {
    Spread s;
    const tracecmp::Summary c = tracecmp::compare(ref, run, 0.0);
    if (!c.why.empty() || c.steps == 0) { s.why = c.why.empty() ? "no steps" : c.why; return s; }
    std::vector<double> kl;
    for (const tracecmp::StepStat& st : c.per_step) kl.push_back(st.kl);
    s.steps = c.steps;
    s.top1 = c.top1_agree;
    s.median = quantile(kl, 0.5);
    s.mean = c.mean_kl;
    s.p90 = quantile(kl, 0.9);
    return s;
}

/// Clauses (a) and (b) of one prompt.
inline std::vector<Clause> check_prompt(const std::string& name, const tracecmp::Trace& c256, const tracecmp::Trace& c128, const tracecmp::Trace& vk) {
    std::vector<Clause> out;
    const Spread v = spread_of(c256, vk), e = spread_of(c256, c128);
    char b[512];
    Clause a{name, "a median KL", false, ""};
    if (!v.why.empty() || !e.why.empty()) {
        a.text = "cannot compare: " + (v.why.empty() ? e.why : v.why);
    } else {
        const double limit = kMedianFactor * e.median;
        a.pass = v.median <= limit;
        std::snprintf(b, sizeof b, "Vulkan against CUDA N256: median KL %.4g (mean %.4g, p90 %.4g) over %d steps; CUDA N256 against N128: median %.4g (mean %.4g, p90 %.4g); limit %gx = %.4g",
                      v.median, v.mean, v.p90, v.steps, e.median, e.mean, e.p90, kMedianFactor, limit);
        a.text = b;
    }
    out.push_back(a);
    Clause t{name, "b top-1", false, ""};
    if (!v.why.empty() || !e.why.empty()) {
        t.text = "cannot compare";
    } else {
        t.pass = true;   // reported, not limited
        std::snprintf(b, sizeof b, "top-1 agreement: Vulkan with CUDA N256 %d of %d (%.1f%%); CUDA N128 with CUDA N256 %d of %d (%.1f%%)", v.top1, v.steps, 100.0 * v.top1 / v.steps, e.top1, e.steps,
                      100.0 * e.top1 / e.steps);
        t.text = b;
    }
    out.push_back(t);
    return out;
}

/// The perplexity of a run's log probabilities of the targets: exp(-mean).
inline double perplexity(const std::vector<double>& logprobs) {
    if (logprobs.empty()) return 0;
    double s = 0;
    for (double x : logprobs) s += x;
    return std::exp(-s / (double) logprobs.size());
}

/// Clause (c) of one text.
inline Clause check_perplexity(const std::string& name, const std::vector<double>& c256, const std::vector<double>& c128, const std::vector<double>& vk) {
    Clause c{name, "c perplexity", false, ""};
    char b[400];
    if (c256.empty() || c128.empty() || vk.empty() || c256.size() != vk.size() || c256.size() != c128.size()) {
        std::snprintf(b, sizeof b, "cannot compare: %zu, %zu and %zu scored positions (CUDA N256, CUDA N128, Vulkan)", c256.size(), c128.size(), vk.size());
        c.text = b;
        return c;
    }
    const double p256 = perplexity(c256), p128 = perplexity(c128), pv = perplexity(vk);
    const double off = std::fabs(pv / p256 - 1.0), off128 = std::fabs(p128 / p256 - 1.0);
    c.pass = off <= kPerplexityTolerance;
    std::snprintf(b, sizeof b, "perplexity over %zu positions: CUDA N256 %.4f, Vulkan %.4f (%+.2f%%, limit %g%%); CUDA N128 %.4f (%+.2f%%, for scale)", c256.size(), p256, pv,
                  100.0 * (pv / p256 - 1.0), 100.0 * kPerplexityTolerance, p128, 100.0 * (p128 / p256 - 1.0));
    (void) off128;
    c.text = b;
    // not a clause: a perplexity this close to 1 means the text is probably memorised, and then the clause cannot tell implementations apart
    if (p256 < kMemorisedPerplexity) c.text += " -- WARNING: CUDA N256's perplexity is below " + std::to_string(kMemorisedPerplexity).substr(0, 4) + ": the text may be memorised, so this clause may not discriminate";
    return c;
}

/// One scored row of a rows file: the position, the target token and the log probability of that target.
struct Row {
    long position = 0;
    long target = 0;
    double logprob = 0;
};

/// The log probabilities of the targets in a rows file (`position TAB target TAB log probability ...`).
inline bool read_rows(const std::string& path, std::vector<Row>& out, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = path + ": cannot read"; return false; }
    std::string line;
    out.clear();
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream in(line);
        std::string pos, tgt, lp;
        if (!std::getline(in, pos, '\t') || !std::getline(in, tgt, '\t') || !std::getline(in, lp, '\t')) { err = path + ": a row has fewer than three columns: " + line.substr(0, 60); return false; }
        char* end = nullptr;
        const long p = std::strtol(pos.c_str(), &end, 10);
        if (end == pos.c_str()) { err = path + ": the first column is not a position: " + pos; return false; }
        end = nullptr;
        const long t = std::strtol(tgt.c_str(), &end, 10);
        if (end == tgt.c_str()) { err = path + ": the second column is not a target: " + tgt; return false; }
        end = nullptr;
        const double v = std::strtod(lp.c_str(), &end);
        if (end == lp.c_str()) { err = path + ": the third column is not a number: " + lp; return false; }
        out.push_back({p, t, v});
    }
    if (out.empty()) { err = path + ": no rows"; return false; }
    return true;
}

/// The log probabilities of the rows, for the perplexity.
inline std::vector<double> logprobs_of(const std::vector<Row>& rows) {
    std::vector<double> out;
    out.reserve(rows.size());
    for (const Row& r : rows) out.push_back(r.logprob);
    return out;
}

/// The two row files describe the same text: the same positions and the same targets, or their perplexities are of different sequences.
inline bool same_rows(const std::vector<Row>& a, const std::vector<Row>& b, std::string& why) {
    if (a.size() != b.size()) {
        why = "one file holds " + std::to_string(a.size()) + " rows and the other " + std::to_string(b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].position != b[i].position || a[i].target != b[i].target) {
            why = "row " + std::to_string(i) + " is the position " + std::to_string(a[i].position) + " and the target " + std::to_string(a[i].target) +
                  " in one file, and the position " + std::to_string(b[i].position) + " and the target " + std::to_string(b[i].target) + " in the other";
            return false;
        }
    return true;
}

/// One manifest line (line number `no`): its clauses are appended to `all`. False, with `err` set, when the line or a file in it is unreadable.
inline bool run_manifest_line(const std::string& manifest, int no, const std::string& line, std::vector<Clause>& all, std::string& err) {
    std::istringstream in(line);
    std::string kind, name, kv;
    in >> kind >> name;
    std::map<std::string, std::string> files;
    while (in >> kv) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) { err = manifest + ":" + std::to_string(no) + ": not key=value: " + kv; return false; }
        files[kv.substr(0, eq)] = kv.substr(eq + 1);
    }
    if (kind != "prompt" && kind != "ppl") {
        err = manifest + ":" + std::to_string(no) + ": the line starts with " + kind + ", not prompt or ppl";
        return false;
    }
    for (const char* key : {"cuda256", "cuda128", "vulkan"})
        if (files.count(key) == 0) { err = manifest + ":" + std::to_string(no) + ": " + kind + " " + name + " needs " + key + "="; return false; }
    if (kind == "prompt") {
        tracecmp::Trace a, b, c;
        if (!tracecmp::read_trace(files["cuda256"], a, err) || !tracecmp::read_trace(files["cuda128"], b, err) || !tracecmp::read_trace(files["vulkan"], c, err)) return false;
        for (const Clause& cl : check_prompt(name, a, b, c)) all.push_back(cl);
    } else if (kind == "ppl") {
        std::vector<Row> a, b, c;
        if (!read_rows(files["cuda256"], a, err) || !read_rows(files["cuda128"], b, err) || !read_rows(files["vulkan"], c, err)) return false;
        std::string why;
        if (!same_rows(a, b, why) || !same_rows(a, c, why)) {
            all.push_back(Clause{name, "c perplexity", false, "the rows are of different texts: " + why});
        } else {
            all.push_back(check_perplexity(name, logprobs_of(a), logprobs_of(b), logprobs_of(c)));
        }
    } else {
        err = manifest + ":" + std::to_string(no) + ": the line starts with " + kind + ", not prompt or ppl";
        return false;
    }
    return true;
}

/// Runs a manifest: every clause, in order. `err` is set (and the result empty) when the manifest or a file in it is unreadable.
inline std::vector<Clause> run_manifest(const std::string& manifest, std::string& err) {
    std::vector<Clause> all;
    std::ifstream f(manifest);
    if (!f) { err = manifest + ": cannot read"; return all; }
    std::string line;
    int no = 0;
    while (std::getline(f, line)) {
        ++no;
        if (line.empty() || line[0] == '#') continue;
        if (!run_manifest_line(manifest, no, line, all, err)) return {};
    }
    if (all.empty()) err = manifest + ": no prompt or ppl lines";
    return all;
}

inline std::string text_of(const std::vector<Clause>& cs, bool& all_pass) {
    all_pass = !cs.empty();
    std::string out;
    for (const Clause& c : cs) {
        out += (c.pass ? "PASS  " : "FAIL  ") + c.who + "  " + c.name + ": " + c.text + "\n";
        all_pass = all_pass && c.pass;
    }
    out += all_pass ? "parity bar: PASS\n" : "parity bar: FAIL\n";
    return out;
}

}  // namespace parity

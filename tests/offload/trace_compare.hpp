// tests/offload/trace_compare.hpp - teacher-forced parity (#2901). Greedy decoding forks at the first near-tie, and after a fork two runs read different texts, so equal tokens
// over 64 steps is the wrong test of two implementations (the CUDA engine itself changes tokens with the expert placement). The right one feeds BOTH runs the same tokens and
// compares the distribution each makes at every step: KL divergence, top-1 agreement, the largest logit difference.
//
// The trace format is the engine's own (include/basalt/model/gpu_check.hpp, `basalt --diag-gpu-check --diag-gpu-trace FILE`): the magic "BGPUTR1\0", n_vocab and the step count as
// int64, the pick of each step as int32, then the logits of each step as f32 [steps][n_vocab]. Step 0 is the logits after the prompt (its last token fed), step i the logits after the
// token the reference picked at step i - 1. So a trace written here and one written by the CUDA engine compare with the same code, and a Vulkan run can be teacher-forced by the
// CUDA engine's trace (its picks are the tokens fed) and the reverse.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace tracecmp {

struct Trace {
    int64_t n_vocab = 0;
    std::vector<int32_t> tokens;   ///< the pick of each step (the argmax of its logits)
    std::vector<float> logits;     ///< [steps][n_vocab]
    int steps() const { return (int) tokens.size(); }
};

inline constexpr char kMagic[8] = {'B', 'G', 'P', 'U', 'T', 'R', '1', 0};

inline constexpr int64_t kMaxVocab = 1 << 20;        ///< a vocabulary of at most a million ids
inline constexpr int64_t kMaxSteps = 1 << 20;        ///< a trace of at most a million steps
inline constexpr uint64_t kMaxTraceBytes = 1ull << 32;   ///< a trace of at most 4 GiB

inline bool write_trace(const std::string& path, const Trace& t, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = path + ": cannot write"; return false; }
    const int64_t head[2] = {t.n_vocab, t.steps()};
    bool ok = std::fwrite(kMagic, 1, 8, f) == 8 && std::fwrite(head, sizeof head[0], 2, f) == 2 && std::fwrite(t.tokens.data(), 4, t.tokens.size(), f) == t.tokens.size() &&
              std::fwrite(t.logits.data(), 4, t.logits.size(), f) == t.logits.size();
    ok = std::fclose(f) == 0 && ok;
    if (!ok) err = path + ": write failed";
    return ok;
}

inline bool read_trace(const std::string& path, Trace& t, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = path + ": cannot read"; return false; }
    uint64_t have = 0;   // the file's own size: a header that asks for more than the file holds is refused before a byte is allocated
    if (std::fseek(f, 0, SEEK_END) == 0) {
        const long end = std::ftell(f);
        if (end > 0) have = (uint64_t) end;
        std::rewind(f);
    }
    char magic[8];
    int64_t head[2];
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, kMagic, 8) == 0 && std::fread(head, sizeof head[0], 2, f) == 2 && head[0] > 0 && head[1] >= 0 && head[1] < kMaxSteps;
    if (ok) {
        const int64_t V = head[0], S = head[1];
        const uint64_t ids = (uint64_t) S * (uint64_t) V;   // both are bounded above, so this cannot wrap
        const uint64_t want = 8 + 2 * sizeof(int64_t) + (uint64_t) S * sizeof(int32_t) + ids * sizeof(float);
        if (V > kMaxVocab) {
            err = path + ": the header says a vocabulary of " + std::to_string(V) + " ids; at most " + std::to_string(kMaxVocab) + " are read";
            ok = false;
        } else if (ids > kMaxTraceBytes / sizeof(float)) {
            err = path + ": the header says " + std::to_string(S) + " steps of " + std::to_string(V) + " logits: more than " + std::to_string(kMaxTraceBytes) + " bytes";
            ok = false;
        } else if (have != 0 && have < want) {
            err = path + ": the header says " + std::to_string(want) + " bytes; the file holds " + std::to_string(have);
            ok = false;
        }
    }
    if (ok) {
        t.n_vocab = head[0];
        t.tokens.resize((size_t) head[1]);
        t.logits.resize((size_t) head[1] * (size_t) head[0]);
        ok = t.tokens.size() == (size_t) head[1] && t.logits.size() == (size_t) head[1] * (size_t) head[0] &&
             std::fread(t.tokens.data(), 4, t.tokens.size(), f) == t.tokens.size() && std::fread(t.logits.data(), 4, t.logits.size(), f) == t.logits.size();
    }
    std::fclose(f);
    if (!ok && err.empty()) err = path + ": not a trace file (BGPUTR1) or cut short";
    return ok;
}

/// One step of a comparison.
struct StepStat {
    double kl = 0;          ///< KL(reference || run) in nats
    double max_abs = 0;     ///< the largest |logit difference|
    bool top1 = false;      ///< the argmax is the reference's
    bool bitwise = false;
};

struct Summary {
    int steps = 0;
    int bitwise = 0, top1_agree = 0;
    double mean_kl = 0, max_kl = 0, max_abs = 0;
    int max_kl_step = -1;
    int first_above = -1;       ///< the first step whose KL is above the threshold (-1: none)
    double threshold = 0;
    std::vector<StepStat> per_step;
    std::string why;            ///< not empty: the traces cannot be compared
};

inline int argmax_of(const float* p, int64_t n) {
    int best = 0;
    for (int64_t i = 1; i < n; ++i)
        if (p[i] > p[best]) best = (int) i;
    return best;
}

/// The run against the reference over the steps both hold; the logits of the same step are the same context (teacher-forced), so each step is compared on its own.
inline Summary compare(const Trace& ref, const Trace& run, double kl_threshold) {
    Summary s;
    s.threshold = kl_threshold;
    if (ref.n_vocab <= 0 || ref.n_vocab != run.n_vocab) { s.why = "the vocabularies differ (" + std::to_string(ref.n_vocab) + " and " + std::to_string(run.n_vocab) + ")"; return s; }
    const int64_t V = ref.n_vocab;
    s.steps = std::min(ref.steps(), run.steps());
    for (int i = 0; i < s.steps; ++i) {
        const float* a = ref.logits.data() + (size_t) i * (size_t) V;
        const float* b = run.logits.data() + (size_t) i * (size_t) V;
        StepStat st;
        st.bitwise = std::memcmp(a, b, (size_t) V * 4) == 0;
        double ma = -1e300, mb = -1e300;
        for (int64_t v = 0; v < V; ++v) {
            st.max_abs = std::max(st.max_abs, (double) std::fabs((double) a[v] - (double) b[v]));
            ma = std::max(ma, (double) a[v]);
            mb = std::max(mb, (double) b[v]);
        }
        double za = 0, zb = 0;
        for (int64_t v = 0; v < V; ++v) {
            za += std::exp((double) a[v] - ma);
            zb += std::exp((double) b[v] - mb);
        }
        const double la = std::log(za), lb = std::log(zb);
        for (int64_t v = 0; v < V; ++v) {
            const double lpa = (double) a[v] - ma - la;
            st.kl += std::exp(lpa) * (lpa - ((double) b[v] - mb - lb));
        }
        st.top1 = argmax_of(a, V) == argmax_of(b, V);
        s.bitwise += st.bitwise ? 1 : 0;
        s.top1_agree += st.top1 ? 1 : 0;
        s.mean_kl += st.kl;
        if (st.kl > s.max_kl) { s.max_kl = st.kl; s.max_kl_step = i; }
        s.max_abs = std::max(s.max_abs, st.max_abs);
        if (s.first_above < 0 && st.kl > kl_threshold) s.first_above = i;
        s.per_step.push_back(st);
    }
    if (s.steps > 0) s.mean_kl /= s.steps;
    return s;
}


/// One step looked at closely, to tell what kind of difference it is.
struct Detail {
    std::string why;
    double kl = 0;
    double slope = 0, intercept = 0, correlation = 0;   ///< run logit = slope * reference logit + intercept, fitted over the tokens the reference gives probability above 1e-9
    double kl_after_fit = 0;                              ///< the KL once that line is taken out: what is left is not a scale or a shift
    double tail_mass_ref = 0, tail_mass_run = 0;          ///< probability on the ids from `tail_from` up (special and padding ids)
    int tail_from = 0;
    std::vector<std::pair<int, float>> ref_top, run_top;  ///< token and log probability, the largest first
};

/// log of the softmax of the V logits `x`
inline void log_softmax_of(const float* x, int64_t V, std::vector<double>& lp) {
    double m = -1e300;
    for (int64_t i = 0; i < V; ++i) m = std::max(m, (double) x[i]);
    double z = 0;
    for (int64_t i = 0; i < V; ++i) z += std::exp((double) x[i] - m);
    const double l = m + std::log(z);
    lp.resize((size_t) V);
    for (int64_t i = 0; i < V; ++i) lp[(size_t) i] = (double) x[i] - l;
}

/// the KL and the mass on the tail ids, from the two log probabilities
inline void kl_and_tail(Detail& d, const std::vector<double>& la, const std::vector<double>& lb, int64_t V, int tail_from) {
    for (int64_t i = 0; i < V; ++i) {
        const double p = std::exp(la[(size_t) i]);
        d.kl += p * (la[(size_t) i] - lb[(size_t) i]);
        if (i >= tail_from) { d.tail_mass_ref += p; d.tail_mass_run += std::exp(lb[(size_t) i]); }
    }
}

/// the KL once the fitted line is taken out of the run's log probabilities
inline void kl_after_line(Detail& d, const std::vector<double>& la, const std::vector<double>& lb, int64_t V) {
    std::vector<float> fixed((size_t) V);
    for (int64_t i = 0; i < V; ++i) fixed[(size_t) i] = (float) ((lb[(size_t) i] - d.intercept) / d.slope);
    std::vector<double> lf;
    log_softmax_of(fixed.data(), V, lf);
    for (int64_t i = 0; i < V; ++i) d.kl_after_fit += std::exp(la[(size_t) i]) * (la[(size_t) i] - lf[(size_t) i]);
}

/// the line run = slope * reference + intercept over the log probabilities of the tokens the reference gives any weight
inline void fit_line(Detail& d, const std::vector<double>& la, const std::vector<double>& lb, int64_t V) {
    double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
    for (int64_t i = 0; i < V; ++i)
        if (std::exp(la[(size_t) i]) > 1e-9) {
            const double x = la[(size_t) i], y = lb[(size_t) i];
            n += 1; sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y;
        }
    const double vx = sxx - sx * sx / n, vy = syy - sy * sy / n, cxy = sxy - sx * sy / n;
    if (n >= 2 && vx > 0) {
        d.slope = cxy / vx;
        d.intercept = (sy - d.slope * sx) / n;
        d.correlation = vy > 0 ? cxy / std::sqrt(vx * vy) : 0.0;
        if (std::fabs(d.slope) > 1e-9) kl_after_line(d, la, lb, V);
    }
}

/// the `top_n` most probable ids with their log probabilities, the largest first (ties by id)
inline void top_of(const std::vector<double>& lp, int64_t V, int top_n, std::vector<std::pair<int, float>>& out) {
    std::vector<int> ids((size_t) V);
    for (int64_t i = 0; i < V; ++i) ids[(size_t) i] = (int) i;
    const size_t k = (size_t) std::min<int64_t>(top_n, V);
    std::partial_sort(ids.begin(), ids.begin() + (long) k, ids.end(), [&](int x, int y) { return lp[(size_t) x] > lp[(size_t) y] || (lp[(size_t) x] == lp[(size_t) y] && x < y); });
    for (size_t j = 0; j < k; ++j) out.push_back({ids[j], (float) lp[(size_t) ids[j]]});
}

inline Detail detail(const Trace& ref, const Trace& run, int step, int tail_from, int top_n) {
    Detail d;
    d.tail_from = tail_from;
    if (ref.n_vocab <= 0 || ref.n_vocab != run.n_vocab) { d.why = "the vocabularies differ"; return d; }
    if (step < 0 || step >= ref.steps() || step >= run.steps()) { d.why = "no step " + std::to_string(step) + " (the traces hold " + std::to_string(std::min(ref.steps(), run.steps())) + ")"; return d; }
    const int64_t V = ref.n_vocab;
    std::vector<double> la, lb;
    log_softmax_of(ref.logits.data() + (size_t) step * (size_t) V, V, la);
    log_softmax_of(run.logits.data() + (size_t) step * (size_t) V, V, lb);
    kl_and_tail(d, la, lb, V, tail_from);
    fit_line(d, la, lb, V);
    top_of(la, V, top_n, d.ref_top);
    top_of(lb, V, top_n, d.run_top);
    return d;
}

inline std::string text(const Detail& d, int step) {
    if (!d.why.empty()) return "detail: " + d.why + "\n";
    char b[400];
    std::string out;
    std::snprintf(b, sizeof b, "step %d in detail: KL %.4e; run log-prob = %.4f * reference + %.4f (correlation %.6f); KL once that line is taken out %.4e\n", step, d.kl, d.slope, d.intercept, d.correlation, d.kl_after_fit);
    out += b;
    std::snprintf(b, sizeof b, "  probability on ids from %d up (special and padding ids): reference %.3e, run %.3e\n", d.tail_from, d.tail_mass_ref, d.tail_mass_run);
    out += b;
    out += "  reference top:";
    for (const auto& t : d.ref_top) { std::snprintf(b, sizeof b, " %d:%.3f", t.first, (double) t.second); out += b; }
    out += "\n  run top:      ";
    for (const auto& t : d.run_top) { std::snprintf(b, sizeof b, " %d:%.3f", t.first, (double) t.second); out += b; }
    out += "\n  (a slope far from 1 with a small KL after the fit is a SCALE: a temperature, a softcap or a head scale; a slope near 1 and a large KL after the fit is a different\n   function: a wrong tensor or op upstream; mass on the tail ids is the head reading rows the reference masks)\n";
    return out;
}

inline std::string text(const Summary& s) {
    if (!s.why.empty()) return "traces cannot be compared: " + s.why + "\n";
    std::string out;
    char b[256];
    for (int i = 0; i < s.steps; ++i) {
        const StepStat& st = s.per_step[(size_t) i];
        std::snprintf(b, sizeof b, "step %3d  KL %.3e  max|dlogit| %.3e  top-1 %s%s\n", i, st.kl, st.max_abs, st.top1 ? "same" : "DIFFERENT", st.bitwise ? "  bitwise" : "");
        out += b;
    }
    std::snprintf(b, sizeof b, "summary: %d steps, %d bitwise equal, top-1 agreement %d of %d (%.1f%%), KL mean %.3e max %.3e (at step %d), max |dlogit| %.3e\n", s.steps, s.bitwise, s.top1_agree, s.steps,
                  s.steps ? 100.0 * s.top1_agree / s.steps : 0.0, s.mean_kl, s.max_kl, s.max_kl_step, s.max_abs);
    out += b;
    if (s.first_above < 0) std::snprintf(b, sizeof b, "no step has KL above %.3g\n", s.threshold);
    else std::snprintf(b, sizeof b, "first step with KL above %.3g: step %d (KL %.3e)\n", s.threshold, s.first_above, s.per_step[(size_t) s.first_above].kl);
    out += b;
    return out;
}

/// Records a trace through `step(token, logits, pick, err)` (one token in, the logits and the argmax out): the prompt but its last token without logits, then `steps` steps; with
/// `forced` (the reference's picks) step i + 1 is fed forced[i] instead of this run's own pick, so the run reads the reference's text. Returns false with `err` on a failed step.
inline bool record(const std::function<bool(int token, std::vector<float>* logits, int& pick, std::string& err)>& step, const std::vector<int>& prompt, int steps, int64_t n_vocab,
                   const std::vector<int32_t>* forced, Trace& out, std::string& err) {
    if (prompt.size() < 2) { err = "a trace needs a prompt of two tokens or more"; return false; }
    out = Trace{};
    out.n_vocab = n_vocab;
    if (forced) steps = std::min(steps, (int) forced->size());
    std::vector<float> lg;
    int pick = 0;
    for (size_t i = 0; i + 1 < prompt.size(); ++i)
        if (!step(prompt[i], nullptr, pick, err)) return false;
    int token = prompt.back();
    for (int i = 0; i < steps; ++i) {
        if (!step(token, &lg, pick, err)) return false;
        if ((int64_t) lg.size() != n_vocab) { err = "a step returned " + std::to_string(lg.size()) + " logits, the trace holds " + std::to_string(n_vocab); return false; }
        out.tokens.push_back(pick);
        out.logits.insert(out.logits.end(), lg.begin(), lg.end());
        token = forced ? (*forced)[(size_t) i] : pick;
    }
    return true;
}

}  // namespace tracecmp

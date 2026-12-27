// src/backend/sampler_reference.cpp - the host sampler.
#include "basalt/backend/sampler_reference.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace basalt::backend {

namespace {

constexpr int kNarrowMax = 64;                       // the longest kept list (the engine's narrow path)
constexpr uint32_t kPhiloxRounds = 10;
constexpr uint32_t kMulHi0 = 0x9E3779B9u, kMulHi1 = 0xBB67AE85u;   // the Philox multipliers, as the engine's GPU Philox has them
constexpr float kUniformScale = 1.0f / 16777216.0f;

uint32_t mulhi(uint32_t a, uint32_t b) { return (uint32_t) (((uint64_t) a * (uint64_t) b) >> 32); }

}  // namespace

float philox_uniform(uint64_t seed, uint64_t counter, uint32_t purpose) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32), c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t i = 0; i < kPhiloxRounds; ++i) {
        const uint32_t hi0 = mulhi(kMulHi0, c0), hi1 = mulhi(kMulHi1, c2), lo0 = kMulHi0 * c0, lo1 = kMulHi1 * c2;
        const uint32_t n0 = hi1 ^ c1 ^ i, n1 = lo1, n2 = hi0 ^ c3 ^ purpose, n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * kUniformScale;   // 24 bits of mantissa
}

namespace {

constexpr uint32_t kPhiloxXtc = 3;   // the xtc drop test: a stream of its own, so toggling xtc does not move the pick's draws

// the list's softmax, the maximum first: exp(x - x0) over the n first entries, summed in order, then each divided by the sum
void list_softmax(const float* x, int n, float* out) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { out[i] = std::exp(x[i] - x[0]); sum += out[i]; }
    for (int i = 0; i < n; ++i) out[i] = out[i] / sum;
}

// the list's working state through the stages: the logits and ids best first, the softmax scratch, and how many entries are still in
struct Stages {
    std::vector<float>& x;
    std::vector<int>& ids;
    std::vector<float>& s;
    int k;
    int n_keep;
    const SamplerParams& p;
    uint64_t row;
};

constexpr float kFarScore = 1e30f;   // the typical stage's score of a token whose probability is 0 in f32: behind every other

// a probability's share of an entropy; one that is 0 in f32 has none (0 * log(0) is not a number)
float entropy_term(float s) { return s > 0.0f ? -s * std::log(s) : 0.0f; }

// top_a: keep p >= top_a * p_max^2
void stage_top_a(Stages& st) {
    std::vector<float>& x = st.x;
    std::vector<float>& s = st.s;
    int& n_keep = st.n_keep;
    const SamplerParams& p = st.p;
    if (p.top_a > 0.0f && n_keep > 1) {
        list_softmax(x.data(), n_keep, s.data());
        const float thresh = p.top_a * s[0] * s[0];
        for (int i = p.min_keep; i < n_keep; ++i)
            if (s[i] < thresh) { n_keep = std::max(i, 1); break; }   // one token at least, with min_keep 0 too
    }
}

// tail-free sampling
void stage_tfs(Stages& st) {
    std::vector<float>& x = st.x;
    std::vector<float>& s = st.s;
    int& n_keep = st.n_keep;
    const SamplerParams& p = st.p;
    if (p.tfs_z > 0.0f && p.tfs_z < 1.0f && n_keep > 2) {
        list_softmax(x.data(), n_keep, s.data());
        float dsum = 0.0f;
        for (int i = 0; i + 2 < n_keep; ++i) dsum += std::fabs((s[i] - s[i + 1]) - (s[i + 1] - s[i + 2]));
        if (dsum > 1e-6f) {
            float cum = 0.0f;
            for (int i = 0; i + 2 < n_keep; ++i) {
                cum += std::fabs((s[i] - s[i + 1]) - (s[i + 1] - s[i + 2])) / dsum;
                if (cum > p.tfs_z && i >= p.min_keep) { n_keep = std::max(i, 1); break; }
            }
        }
    }
}

// locally typical
void stage_typical(Stages& st) {
    std::vector<float>& x = st.x;
    std::vector<int>& ids = st.ids;
    std::vector<float>& s = st.s;
    int& n_keep = st.n_keep;
    const SamplerParams& p = st.p;
    if (p.typical_p > 0.0f && p.typical_p < 1.0f && n_keep > 1) {
        list_softmax(x.data(), n_keep, s.data());
        float entropy = 0.0f;
        for (int i = 0; i < n_keep; ++i) entropy += entropy_term(s[i]);
        float score[kNarrowMax];
        int order[kNarrowMax];
        for (int i = 0; i < n_keep; ++i) { score[i] = s[i] > 0.0f ? std::fabs(-std::log(s[i]) - entropy) : kFarScore; order[i] = i; }
        for (int i = 1; i < n_keep; ++i) {   // insertion sort by score, ascending, stable
            const float sc = score[i];
            const int d = order[i];
            int j = i - 1;
            while (j >= 0 && score[j] > sc) { score[j + 1] = score[j]; order[j + 1] = order[j]; --j; }
            score[j + 1] = sc;
            order[j + 1] = d;
        }
        float cum = 0.0f;
        int last = n_keep;
        for (int i = 0; i < n_keep; ++i) {
            cum += s[order[i]];
            if (cum > p.typical_p && (p.min_keep == 0 || i >= p.min_keep - 1)) { last = i + 1; break; }
        }
        bool kept[kNarrowMax] = {};
        for (int i = 0; i < last; ++i) kept[order[i]] = true;
        int j = 0;   // the kept tokens, in their list order, to the front
        for (int i = 0; i < n_keep; ++i)
            if (kept[i]) { x[j] = x[i]; ids[j] = ids[i]; ++j; }
        n_keep = j;
    }
}

// top_p over the list's softmax at temperature 1
void stage_top_p(Stages& st) {
    std::vector<float>& x = st.x;
    std::vector<float>& s = st.s;
    int& n_keep = st.n_keep;
    const int k = st.k;
    const SamplerParams& p = st.p;
    if (p.top_p < 1.0f) {   // top_p over the list's softmax at temperature 1
        list_softmax(x.data(), n_keep, s.data());
        int cut = k;
        float cum = 0.0f;
        for (int i = 0; i < n_keep; ++i) {
            cum += s[i];
            if (cum >= p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = std::min(cut, n_keep);
    }
}

// min_p: a prefix of the list within min_p of the best
void stage_min_p(Stages& st) {
    std::vector<float>& x = st.x;
    int& n_keep = st.n_keep;
    const SamplerParams& p = st.p;
    if (p.min_p > 0.0f) {   // min_p: a prefix of the list within min_p of the best
        const float thresh = x[0] + std::log(std::min(p.min_p, 1.0f));
        for (int i = 0; i < n_keep; ++i)
            if (x[i] < thresh) { n_keep = i; break; }
        if (n_keep == 0) n_keep = 1;
    }
}

// the temperature stage: the logits divided, by the dynamic temperature when its range is set, then smoothed
void stage_temperature(Stages& st, bool tail_stages) {
    std::vector<float>& x = st.x;
    std::vector<float>& s = st.s;
    int& n_keep = st.n_keep;
    const SamplerParams& p = st.p;
    if (n_keep > 1) {
        float scale = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
        if (tail_stages && p.dyna_low != p.dyna_high) {
            list_softmax(x.data(), n_keep, s.data());   // the survivors' probabilities; their entropy
            float entropy = 0.0f;
            for (int i = 0; i < n_keep; ++i) entropy += entropy_term(s[i]);
            const float normalized = entropy / std::log((float) n_keep);
            const float dyn = p.dyna_low + (p.dyna_high - p.dyna_low) * std::pow(normalized, p.dyna_exp);
            scale = 1.0f / std::max(dyn, 1e-6f);
        }
        if (scale != 1.0f)
            for (int i = 0; i < n_keep; ++i) x[i] *= scale;
        if (tail_stages && p.smooth_factor > 0.0f) {
            const float h = x[0];
            const float kq = (3.0f - p.smooth_curve) * 0.5f, sq = (p.smooth_curve - 1.0f) * 0.5f;
            for (int i = 0; i < n_keep; ++i) {
                const float d = x[i] - h;
                x[i] = -(kq * p.smooth_factor * d * d) + (sq * p.smooth_factor * d * d * d) + h;
            }
        }
    }
}

// with chance xtc_prob drop the top tokens at or above the threshold
void stage_xtc(Stages& st) {
    std::vector<float>& x = st.x;
    std::vector<int>& ids = st.ids;
    std::vector<float>& s = st.s;
    int& n_keep = st.n_keep;
    const SamplerParams& p = st.p;
    const uint64_t row = st.row;
    if (p.xtc_prob > 0.0f && p.xtc_thresh <= 0.5f && n_keep >= 2) {   // with chance xtc_prob drop the top tokens at or above the threshold
        const float u = philox_uniform(p.seed, p.counter + row, kPhiloxXtc);
        if (u <= p.xtc_prob) {
            list_softmax(x.data(), n_keep, s.data());
            int pos_last = 0;
            for (int i = 0; i < n_keep; ++i) {
                if (s[i] >= p.xtc_thresh) pos_last = i;
                else break;
            }
            if (n_keep - pos_last >= p.min_keep && pos_last > 0) {
                for (int i = 0; i < n_keep - pos_last; ++i) { x[i] = x[i + pos_last]; ids[i] = ids[i + pos_last]; }
                n_keep -= pos_last;
            }
        }
    }
}

// the pick: one draw against the running sum of the survivors' softmax
int stage_pick(Stages& st) {
    std::vector<float>& x = st.x;
    std::vector<int>& ids = st.ids;
    std::vector<float>& s = st.s;
    const int n_keep = st.n_keep;
    const SamplerParams& p = st.p;
    const uint64_t row = st.row;
    float mx = x[0];
    for (int i = 1; i < n_keep; ++i) mx = std::max(mx, x[i]);
    float sum = 0.0f;
    for (int i = 0; i < n_keep; ++i) { s[i] = std::exp(x[i] - mx); sum += s[i]; }
    const float u = philox_uniform(p.seed, p.counter + row);
    float cum = 0.0f;
    for (int i = 0; i < n_keep; ++i) {
        cum += s[i] / sum;
        if (u < cum) return ids[i];
    }
    return ids[n_keep - 1];
}

// the stages from top_a to the pick over the sorted list x / ids of k entries (k up to the vocabulary: the sort route has the same list)
int finish_list(std::vector<float>& x, std::vector<int>& ids, int k, const SamplerParams& p, uint64_t row, bool tail_stages) {
    std::vector<float> s(k);
    Stages st{x, ids, s, k, k, p, row};
    if (tail_stages) {
        stage_top_a(st);
        stage_tfs(st);
        stage_typical(st);
    }
    stage_top_p(st);
    stage_min_p(st);
    stage_temperature(st, tail_stages);
    if (tail_stages) stage_xtc(st);
    return stage_pick(st);
}

}  // namespace

namespace {

// 1. penalties over the last penalty_last_n tokens of the history: the repeat penalty, then frequency and presence
void apply_penalties(std::vector<float>& l, const int32_t* history, int n_history, int n, const SamplerParams& p) {
    if (!(p.penalty_last_n > 0 && n_history > 0)) return;
    const int w = std::min(p.penalty_last_n, n_history);
    const int32_t* win = history + (n_history - w);
    for (int i = 0; i < w; ++i) {
        const int32_t tok = win[i];
        bool first = true;
        for (int j = 0; j < i; ++j) first = first && win[j] != tok;
        if (!first || tok < 0 || tok >= n) continue;
        int count = 0;
        for (int j = 0; j < w; ++j) count += win[j] == tok;
        float v = l[tok];
        if (p.penalty_repeat != 1.0f) v = v > 0.0f ? v / p.penalty_repeat : v * p.penalty_repeat;
        float pen = (float) count * p.penalty_freq;   // a statement of its own: no multiply-add fused into the next
        pen = pen + p.penalty_present;
        v -= pen;
        l[tok] = v;
    }
}

// greedy: the largest, the lowest index among equals; -1 where the row holds no number
int greedy_pick(const std::vector<float>& l, int n) {
    int best = -1;
    for (int i = 0; i < n; ++i)
        if (!std::isnan(l[i]) && (best < 0 || l[i] > l[best])) best = i;
    return best;
}

// 2. top_k: the k largest, best first, the lowest index first among equals. A NaN is never in the list, so a row with fewer numbers than k gives a shorter one
void select_top_k(const std::vector<float>& l, bool wide, int k, std::vector<float>& x, std::vector<int>& ids) {
    const int n = (int) l.size();
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    const auto before = [&](int a, int b) {   // a NaN after every number: a sort needs an order over all of them
        if (std::isnan(l[a]) || std::isnan(l[b])) return !std::isnan(l[a]) || (std::isnan(l[b]) && a < b);
        return l[a] > l[b] || (l[a] == l[b] && a < b);
    };
    if (wide) std::sort(order.begin(), order.end(), before);
    else std::partial_sort(order.begin(), order.begin() + k, order.end(), before);
    k = std::min(k, n - (int) std::count_if(l.begin(), l.end(), [](float v) { return std::isnan(v); }));
    x.resize(k);
    ids.resize(k);
    for (int i = 0; i < k; ++i) { x[i] = l[order[i]]; ids[i] = order[i]; }
}

constexpr const char* kNoNumber = "no number among the logits";

// why a row cannot be sampled; null when it can
const char* refusal(const float* logits, int n, const int32_t* history, int n_history, const SamplerParams& p) {
    if (logits == nullptr || n <= 0) return "no logits";
    if (n_history < 0 || (history == nullptr && n_history > 0)) return "a history of a length with no tokens";
    if (p.min_keep < 0) return "min_keep below 0";
    return nullptr;
}

}  // namespace

int sample_reference(const float* logits, int n, const int32_t* history, int n_history, const SamplerParams& p, uint64_t row, std::string* why) {
    auto refuse = [&](const char* m) { if (why != nullptr) *why = m; return -1; };
    if (const char* m = refusal(logits, n, history, n_history, p); m != nullptr) return refuse(m);
    std::vector<float> l(logits, logits + n);
    apply_penalties(l, history, n_history, n, p);
    if (p.temperature <= 0.0f) {
        const int best = greedy_pick(l, n);
        return best >= 0 ? best : refuse(kNoNumber);
    }
    const bool wide = p.top_k < 1 || p.top_k > kNarrowMax;
    const bool tails = p.top_a > 0.0f || (p.tfs_z > 0.0f && p.tfs_z < 1.0f) || (p.typical_p > 0.0f && p.typical_p < 1.0f) || p.xtc_prob > 0.0f ||
                       p.dyna_low != p.dyna_high || p.smooth_factor > 0.0f;
    if (wide && tails) return refuse("top_a, tfs, typical, xtc, dynamic temperature and smoothing need top_k 1 to 64 (the narrow path)");
    const int k = wide ? (p.top_k >= 1 ? std::min(p.top_k, n) : n) : std::min(p.top_k, n);
    std::vector<float> x;
    std::vector<int> ids;
    select_top_k(l, wide, k, x, ids);
    if (ids.empty()) return refuse(kNoNumber);
    return finish_list(x, ids, (int) ids.size(), p, row, !wide);
}

}  // namespace basalt::backend

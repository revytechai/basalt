// src/offload/predictor.cpp - the next-layer expert prediction and the file prefetch (see predictor.hpp).
#include "basalt/offload/predictor.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/memory.hpp"
#ifdef BASALT_PREDICTOR_NEON
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/neon.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::offload {

namespace {
constexpr uint64_t kPlaceAlign = platform::DirectFile::alignment();
}

// ---- the 4-bit router ------------------------------------------------------------------------------------------------------------

RouterCopy make_router_copy(const float* rows, int n_layers, int n_expert, int n_embd) {
    RouterCopy rc;
    if (rows == nullptr || n_layers <= 0 || n_expert <= 0 || n_embd <= 0 || n_embd % kRouterBlock != 0) return rc;
    rc.n_layers = n_layers;
    rc.n_expert = n_expert;
    rc.n_embd = n_embd;
    const int nb = n_embd / kRouterBlock;
    rc.q.assign((size_t) n_layers * n_expert * (n_embd / 2), 0);
    rc.s.assign((size_t) n_layers * n_expert * nb, 0.0f);
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_expert; ++e)
            for (int b = 0; b < nb; ++b) {
                // cpu_warm.cpp:184-191: scale amax / 7, code lrintf(v / scale) clamped to +-7 plus 8, value i in the low nibble of byte i and
                // value i + 16 in its high nibble
                const float* v = rows + ((size_t) l * n_expert + e) * n_embd + (size_t) b * kRouterBlock;
                float amax = 0.0f;
                for (int i = 0; i < kRouterBlock; ++i) amax = std::max(amax, std::fabs(v[i]));
                const size_t blk = ((size_t) l * n_expert + e) * nb + b;
                const float d = amax / 7.0f;
                rc.s[blk] = d;
                uint8_t* out = rc.q.data() + blk * 16;
                for (int i = 0; i < 16; ++i) {
                    const long c0 = d > 0.0f ? std::lrintf(v[i] / d) : 0, c1 = d > 0.0f ? std::lrintf(v[i + 16] / d) : 0;
                    out[i] = (uint8_t) ((std::clamp<long>(c0, -7, 7) + 8) | ((std::clamp<long>(c1, -7, 7) + 8) << 4));
                }
            }
    return rc;
}

namespace {
constexpr int kQ81Block = 36;   // block_q8_1: half d, half s, 32 x int8

inline float h2f_(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return kernels::f32_from_f16(h);
}
}  // namespace

void quantize_rows_q8_1(const float* x, int n_tok, int n_embd, uint8_t* blocks) {
    const int nb = n_embd / kRouterBlock;
    for (int t = 0; t < n_tok; ++t)
        for (int b = 0; b < nb; ++b) {
            const float* v = x + (size_t) t * n_embd + (size_t) b * kRouterBlock;
            uint8_t* blk = blocks + ((size_t) t * nb + b) * kQ81Block;
            float amax = 0.0f;
            for (int i = 0; i < kRouterBlock; ++i) amax = std::max(amax, std::fabs(v[i]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            int sum = 0;
            for (int i = 0; i < kRouterBlock; ++i) {
                const int q = (int) std::lrintf(v[i] * id);   // nearest, a tie to even: the NEON build's vcvtnq
                reinterpret_cast<int8_t*>(blk + 4)[i] = (int8_t) q;
                sum += q;
            }
            const uint16_t dh = kernels::f16_from_f32(d), sh = kernels::f16_from_f32(d * (float) sum);
            std::memcpy(blk, &dh, 2);
            std::memcpy(blk + 2, &sh, 2);
        }
}

void score_router_scalar(const RouterCopy& rc, int layer, const float* x, int n_tok, float* logits) {
    if (!rc.ok() || layer < 0 || layer >= rc.n_layers || x == nullptr || logits == nullptr) return;
    const int nb = rc.n_embd / kRouterBlock;
    std::vector<uint8_t> xq((size_t) n_tok * nb * kQ81Block);
    quantize_rows_q8_1(x, n_tok, rc.n_embd, xq.data());
    for (int t = 0; t < n_tok; ++t)
        for (int e = 0; e < rc.n_expert; ++e) {
            const size_t base = ((size_t) layer * rc.n_expert + e) * nb;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < nb; ++b) {   // router_q4_dot_neon's block: four lanes of 4 low-half and 4 high-half values, an fma a lane
                const uint8_t* w = rc.q.data() + (base + b) * 16;
                const uint8_t* blk = xq.data() + ((size_t) t * nb + b) * kQ81Block;
                const int8_t* a = reinterpret_cast<const int8_t*>(blk + 4);
                const float sd = rc.s[base + b] * h2f_(blk);
                for (int j = 0; j < 4; ++j) {
                    int p = 0;
                    for (int i = 4 * j; i < 4 * j + 4; ++i) p += ((int) (w[i] & 15) - 8) * a[i] + ((int) (w[i] >> 4) - 8) * a[16 + i];
                    acc[j] = std::fmaf((float) p, sd, acc[j]);
                }
            }
            logits[(size_t) t * rc.n_expert + e] = (acc[0] + acc[1]) + (acc[2] + acc[3]);   // vaddvq_f32's order
        }
}

bool score_router_neon_available() {
#ifdef BASALT_PREDICTOR_NEON
    return kernels::cpu::cpu_neon_ok();
#else
    return false;
#endif
}

bool score_router_neon(const RouterCopy& rc, int layer, const float* x, int n_tok, float* logits) {
#ifdef BASALT_PREDICTOR_NEON
    if (!score_router_neon_available() || !rc.ok() || layer < 0 || layer >= rc.n_layers || x == nullptr || logits == nullptr) return false;
    const int nb = rc.n_embd / kRouterBlock;
    std::vector<uint8_t> xq((size_t) n_tok * nb * kQ81Block);
    quantize_rows_q8_1(x, n_tok, rc.n_embd, xq.data());
    for (int e = 0; e < rc.n_expert; ++e) {
        const size_t base = ((size_t) layer * rc.n_expert + e) * nb;
        float out[kernels::cpu::MAXT];
        for (int t0 = 0; t0 < n_tok; t0 += kernels::cpu::MAXT) {   // the dot takes MAXT tokens
            const int nt = std::min(n_tok - t0, (int) kernels::cpu::MAXT);
            kernels::cpu::router_q4_dot_neon(rc.q.data() + base * 16, rc.s.data() + base, nb, xq.data() + (size_t) t0 * nb * kQ81Block, nt, out);
            for (int t = 0; t < nt; ++t) logits[(size_t) (t0 + t) * rc.n_expert + e] = out[t];
        }
    }
    return true;
#else
    (void) rc; (void) layer; (void) x; (void) n_tok; (void) logits;
    return false;
#endif
}

void score_router(const RouterCopy& rc, int layer, const float* x, int n_tok, float* logits) {
    if (!score_router_neon(rc, layer, x, n_tok, logits)) score_router_scalar(rc, layer, x, n_tok, logits);
}

std::vector<Predicted> rank_experts(const float* logits, int n_tok, int n_expert, int k, const uint8_t* skip) {
    std::vector<Predicted> out;
    if (logits == nullptr || n_tok <= 0 || n_expert <= 0 || k <= 0) return out;
    const int K = std::min(k, std::min(kPredictMaxK, n_expert));
    std::vector<float> score((size_t) n_expert, 0.0f);
    for (int t = 0; t < n_tok; ++t) {   // cpu_warm.cpp:98-120: the token's top K by insertion (equal values: the lower index first)
        const float* lg = logits + (size_t) t * n_expert;
        int top[kPredictMaxK];
        float val[kPredictMaxK];
        int m = 0;
        for (int e = 0; e < n_expert; ++e) {
            const float v = lg[e];
            if (m == K && v <= val[K - 1]) continue;
            int j = m < K ? m++ : K - 1;
            while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; top[j] = top[j - 1]; --j; }
            val[j] = v;
            top[j] = e;
        }
        float w[kPredictMaxK], sum = 0.0f;
        for (int j = 0; j < m; ++j) sum += (w[j] = std::exp(val[j] - val[0]));
        for (int j = 0; j < m; ++j)
            if (skip == nullptr || skip[top[j]] == 0) score[(size_t) top[j]] += w[j] / sum;
    }
    for (int e = 0; e < n_expert; ++e)
        if (score[(size_t) e] > 0.0f) out.push_back({e, score[(size_t) e]});
    std::stable_sort(out.begin(), out.end(), [](const Predicted& a, const Predicted& b) { return a.weight > b.weight; });   // stable: ties keep the lower index first
    return out;
}

Predictor::Predictor(RouterCopy rc, int k) : rc_(std::move(rc)), k_(k) {}

std::vector<Predicted> Predictor::predict(int layer, const float* x, int n_tok) const {
    if (!ok() || layer < 0 || layer >= rc_.n_layers || n_tok <= 0) return {};
    std::vector<float> logits((size_t) n_tok * rc_.n_expert);
    score_router(rc_, layer, x, n_tok, logits.data());
    return rank_experts(logits.data(), n_tok, rc_.n_expert, k_);
}

// ---- the prefetch ----------------------------------------------------------------------------------------------------------------

Prefetcher::Prefetcher(const FileLayout& layout, int places) : layout_(layout), places_(std::max(places, 0)) {
    if (!layout_.ok() || places_ == 0) return;
    uint64_t most = 0;
    for (uint64_t b : layout_.bytes) most = std::max(most, b);
    place_bytes_ = (most + kPlaceAlign - 1) / kPlaceAlign * kPlaceAlign;
    if (place_bytes_ == 0) return;
    base_ = static_cast<uint8_t*>(platform::alloc_aligned((size_t) place_bytes_ * (size_t) places_, kPlaceAlign));
    place_.assign((size_t) places_, Place{});
    place_of_.assign(layout_.offset.size(), -1);
    named_.assign((size_t) layout_.n_layers, {});
}

Prefetcher::~Prefetcher() {
    std::string err;
    settle(err);
    reads_io_.is_open();   // (FileReads waits for its own batch and stops its thread in its destructor)
    platform::free_aligned(base_);
}

bool Prefetcher::open(const std::string& path, int fd, std::string& err) {
    if (!ok()) {
        err = "the prefetcher has no layout or no places";
        return false;
    }
    return reads_io_.open(path, fd, err);
}

int Prefetcher::pick_place() {
    int best = -1;
    for (int p = 0; p < places_; ++p)
        if (place_[(size_t) p].st == State::None) return p;
    for (int p = 0; p < places_; ++p)   // else the least recently used place that is read and not planned or reading
        if (place_[(size_t) p].st == State::Ready && (best < 0 || place_[(size_t) p].stamp < place_[(size_t) best].stamp)) best = p;
    if (best >= 0) drop_place(best);
    return best;
}

void Prefetcher::drop_place(int p) {
    Place& pl = place_[(size_t) p];
    if (pl.layer >= 0) place_of_[key(pl.layer, pl.expert)] = -1;
    pl = Place{};
}

int Prefetcher::plan(const ExpertHomes& homes, int layer, const std::vector<Predicted>& ranked, int budget) {
    if (!ok() || layer < 0 || layer >= layout_.n_layers) return 0;
    std::vector<int>& named = named_[(size_t) layer];
    named.clear();
    int planned = 0;
    for (size_t i = 0; i < ranked.size() && (int) named.size() < kPredictTop; ++i) {
        const int e = ranked[i].expert;
        if (e < 0 || e >= layout_.n_expert || std::find(named.begin(), named.end(), e) != named.end()) continue;
        named.push_back(e);
        ++c_.predicted;
        if (homes.where(layer, e).where != Where::File || place_of_[key(layer, e)] >= 0) {   // on the card, in RAM, or already read ahead
            ++c_.skipped_resident;
            continue;
        }
        const int p = planned < budget ? pick_place() : -1;
        if (p < 0) {
            ++c_.skipped_budget;
            continue;
        }
        place_[(size_t) p] = Place{layer, e, State::Planned, ++clock_, false};
        place_of_[key(layer, e)] = p;
        queue_.push_back(p);
        ++planned;
        ++c_.planned;
    }
    return planned;
}

bool Prefetcher::pump(std::string& err) {
    (void) err;
    if (!inflight_.empty() || queue_.empty()) return false;
    std::vector<core::FileReads::Blob> blobs;
    const size_t n = std::min<size_t>(queue_.size(), (size_t) kPrefetchBatch);
    for (size_t i = 0; i < n; ++i) {
        const int p = queue_[i];
        Place& pl = place_[(size_t) p];
        const size_t k = key(pl.layer, pl.expert);
        blobs.push_back({layout_.offset[k], layout_.bytes[k], place_ptr(p)});
        pl.st = State::Reading;
        inflight_.push_back(p);
        reads_.emplace_back(pl.layer, pl.expert);
        ++c_.issued;
        c_.read_bytes += (int64_t) layout_.bytes[k];
    }
    queue_.erase(queue_.begin(), queue_.begin() + (std::ptrdiff_t) n);
    reads_io_.start(blobs);
    return true;
}

bool Prefetcher::settle(std::string& err) {
    if (inflight_.empty()) return true;
    const bool ok = reads_io_.wait(err);
    for (int p : inflight_) {
        Place& pl = place_[(size_t) p];
        if (!ok || pl.drop) drop_place(p);
        else pl.st = State::Ready;
    }
    inflight_.clear();
    return ok;
}

void Prefetcher::resolve(int layer, const int32_t* ids, int k) {
    if (!ok() || layer < 0 || layer >= layout_.n_layers) return;
    std::vector<int> truth;
    for (int i = 0; i < k; ++i)
        if (ids[i] >= 0 && ids[i] < layout_.n_expert && std::find(truth.begin(), truth.end(), (int) ids[i]) == truth.end()) truth.push_back(ids[i]);
    const auto routed = [&](int e) { return std::find(truth.begin(), truth.end(), e) != truth.end(); };
    std::vector<int>& named = named_[(size_t) layer];
    for (int e : named) (routed(e) ? c_.used : c_.unused) += 1;
    for (int e : truth)
        if (std::find(named.begin(), named.end(), e) == named.end()) ++c_.unpredicted;
    named.clear();
    // the reads not yet started and not wanted are dropped; one in flight is freed when it lands
    for (size_t i = 0; i < queue_.size();) {
        Place& pl = place_[(size_t) queue_[i]];
        if (pl.layer == layer && !routed(pl.expert)) {
            drop_place(queue_[i]);
            queue_.erase(queue_.begin() + (std::ptrdiff_t) i);
            ++c_.cancelled;
        } else {
            ++i;
        }
    }
    for (int p = 0; p < places_; ++p) {
        Place& pl = place_[(size_t) p];
        if (pl.layer != layer || routed(pl.expert)) continue;
        if (pl.st == State::Reading) pl.drop = true;
        else if (pl.st == State::Ready) drop_place(p);
    }
}

Prefetcher::State Prefetcher::find(int layer, int expert, const uint8_t*& blob, std::string& err) {
    blob = nullptr;
    if (!ok() || layer < 0 || layer >= layout_.n_layers || expert < 0 || expert >= layout_.n_expert || place_of_[key(layer, expert)] < 0) {
        ++c_.missed;
        return State::None;
    }
    const int p = place_of_[key(layer, expert)];
    const State found = place_[(size_t) p].st;
    if (found == State::Ready) {
        ++c_.served;
    } else {
        ++c_.found_reading;   // planned or in flight: waited for, no read of the lookup's own
        while (place_[(size_t) p].st == State::Planned) {   // only planned: start the batches ahead of it and its own
            if (!settle(err)) break;
            pump(err);
        }
        settle(err);
    }
    const Place& pl = place_[(size_t) p];
    if (pl.layer != layer || pl.expert != expert || pl.st != State::Ready) {
        ++c_.missed;
        return State::None;
    }
    place_[(size_t) p].stamp = ++clock_;
    blob = place_ptr(p);
    return found;
}

void Prefetcher::release(int layer, int expert) {
    if (!ok() || layer < 0 || layer >= layout_.n_layers || expert < 0 || expert >= layout_.n_expert) return;
    const int p = place_of_[key(layer, expert)];
    if (p >= 0 && place_[(size_t) p].st == State::Ready) drop_place(p);
}

std::string prefetch_report(const PrefetchCounters& c) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "predicted %lld used %lld unused %lld unpredicted %lld (recall %.2f, precision %.2f); reads %lld cancelled %lld served %lld waited %lld missed %lld",
                  (long long) c.predicted, (long long) c.used, (long long) c.unused, (long long) c.unpredicted, c.recall(), c.precision(), (long long) c.issued,
                  (long long) c.cancelled, (long long) c.served, (long long) c.found_reading, (long long) c.missed);
    return buf;
}

}  // namespace basalt::offload

// include/basalt/offload/predictor.hpp - the next-layer expert prediction and the file prefetch it drives: the offload layer's answer to
// "the predictor and the async O_DIRECT reader both exist and aren't connected".
//
// The method is the engine's CpuWarm (cpu_warm.hpp:14-22 and cpu_warm.cpp:98-120 under the model's decode/verify folder): layer l's FFN input rows are
// scored against layer l + 1's router held in 4 bits (value i in the low nibble of byte i and value i + 16 in the high nibble of a 16-byte
// block of 32, each the code plus 8, one scale per 32 values: router_codes, cpu_warm.cpp:184-191), every token's top k is taken
// (warm_select, cpu_warm.cpp:98-120: softmax weights over the k, summed per expert), and the experts are ranked by summed weight. The
// activation rows are rounded to int8 with one scale per 32 values as the q8_1 rows of the ring are (cpu_warm.cpp:178-183 for the rule).
// CpuWarm reads the likeliest CPU-held expert into the pool's caches and never issues a file read; here the ranked experts whose home is the
// FILE are read into RAM places through a second core::FileReads instance (zero change to the class), as prefill/ahead.cpp:14-20 copies
// predicted RAM experts ahead for prompts. A wrong prediction costs bandwidth and nothing else: a blob is found by its (layer, expert) key
// only, so no routing ever reads another expert's bytes, and a place whose expert was not routed to is freed.
//
// All of it is host code: scalar scoring (NEON and AVX2 versions come after, with the same bits), no device, no model type.
#pragma once

#include "basalt/core/file_reads.hpp"
#include "basalt/offload/expert_homes.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::offload {

inline constexpr int kRouterBlock = 32;          ///< values to a router scale and to an activation scale (cpu_warm.hpp:20-22)
inline constexpr int kPredictMaxK = 16;          ///< the most experts a token names (warm_select's K clamp, cpu_warm.cpp:98)
inline constexpr int kPredictTop = 16;           ///< experts a layer's prediction names for the hit rate: twice Qwen4's routing of 8
/// The recall (routed experts that were named) a predictor must reach on the test's constructed stream, whose next-layer input is a known
/// function of this one (correlation kStreamCorrelation); a predictor at chance (kPredictTop / n_expert) is refused below it.
inline constexpr double kPredictHitFloor = 0.50;
/// A random control's recall is within this factor of chance.
inline constexpr double kPredictChanceBand = 3.0;
/// The 4-bit scores against a double router on the same rows: the rms of the difference over the rms of the logits.
inline constexpr double kRouter4BitRmsTol = 0.20;
inline constexpr int kPrefetchBudget = 8;        ///< file experts read ahead per layer, at most
inline constexpr int kPrefetchBatch = 2;         ///< experts in one FileReads batch: a cancellation point lies between batches

/// One layer's router (or every layer's) in 4 bits: [layer][expert][n_embd / 2] code bytes and [layer][expert][n_embd / 32] scales.
struct RouterCopy {
    int n_layers = 0, n_expert = 0, n_embd = 0;
    std::vector<uint8_t> q;
    std::vector<float> s;
    bool ok() const { return n_layers > 0 && n_expert > 0 && n_embd > 0 && n_embd % kRouterBlock == 0 && q.size() == (size_t) n_layers * n_expert * (n_embd / 2) &&
                                  s.size() == (size_t) n_layers * n_expert * (n_embd / kRouterBlock); }
};
/// The 4-bit copy of `rows` ([layer][expert][n_embd] f32): scale amax / 7 per 32 values, code lrintf(v / scale) clamped to +-7, plus 8.
/// Empty (ok() false) when n_embd is not a multiple of 32.
RouterCopy make_router_copy(const float* rows, int n_layers, int n_expert, int n_embd);
/// The activation rows as the ring's q8_1 blocks (36 bytes per 32 values: fp16 d, fp16 s, 32 int8; ggml's quantize_row_q8_1 of the NEON build):
/// d = amax / 127 in f32, q = x * (1 / d) rounded to nearest with a tie to even, s = d * (sum of q); `blocks` holds n_tok * n_embd / 32 of them.
/// (The clamp of an overflowing scale and the NaN block are not reproduced: a router input is finite and small.)
void quantize_rows_q8_1(const float* x, int n_tok, int n_embd, uint8_t* blocks);
/// logits[t][e] = layer's 4-bit router row e . the row of x (n_tok rows of n_embd f32, rounded as quantize_rows_q8_1 does). The arithmetic is
/// router_q4_dot_neon's (q2_neon.cpp:136-153), written out: per 32-value block the exact integer sums of four lanes (each lane 4 values of the low
/// half of the row's block and 4 of the high half), each lane accumulated acc = fma((float) sum, scale * d, acc) in block order, then
/// (acc0 + acc1) + (acc2 + acc3). So the scalar and the NEON scorer return the same bits, on every host.
void score_router_scalar(const RouterCopy& rc, int layer, const float* x, int n_tok, float* logits);
/// The same through router_q4_dot_neon (include/basalt/kernels/cpu/neon.hpp) where it is built and this CPU runs it (an Arm64 build with the
/// CPU kernels linked); false, with logits untouched, where it is not.
bool score_router_neon(const RouterCopy& rc, int layer, const float* x, int n_tok, float* logits);
/// Whether score_router_neon runs here.
bool score_router_neon_available();
/// score_router_neon where it runs, else score_router_scalar: the same bits either way.
void score_router(const RouterCopy& rc, int layer, const float* x, int n_tok, float* logits);

struct Predicted {
    int expert = 0;
    float weight = 0.0f;   ///< the summed softmax weight over the tokens that named it
};
/// Every token's top `k` (k <= kPredictMaxK) with softmax weights over the k, summed per expert, ranked by weight (ties: the lower index);
/// experts with skip[e] != 0 are left out (skip may be null).
std::vector<Predicted> rank_experts(const float* logits, int n_tok, int n_expert, int k, const uint8_t* skip = nullptr);

class Predictor {
public:
    /// `k` experts named per token (1..kPredictMaxK).
    Predictor(RouterCopy rc, int k);
    bool ok() const { return rc_.ok() && k_ >= 1 && k_ <= kPredictMaxK; }
    /// The experts of `layer` the rows `x` (the previous layer's FFN input, n_tok rows) are likely to route to, likeliest first.
    std::vector<Predicted> predict(int layer, const float* x, int n_tok) const;
    const RouterCopy& router() const { return rc_; }

private:
    RouterCopy rc_;
    int k_;
};

/// Where every blob of the pack is in its file, [layer * n_expert + e].
struct FileLayout {
    int n_layers = 0, n_expert = 0;
    std::vector<uint64_t> offset, bytes;
    bool ok() const { return n_layers > 0 && n_expert > 0 && offset.size() == (size_t) n_layers * n_expert && bytes.size() == offset.size(); }
};

struct PrefetchCounters {
    int64_t predicted = 0;          ///< experts a prediction named (its top kPredictTop), whatever their home
    int64_t used = 0;               ///< named and routed to
    int64_t unused = 0;             ///< named and not routed to
    int64_t unpredicted = 0;        ///< routed to and not named
    int64_t planned = 0;            ///< file reads planned
    int64_t issued = 0;             ///< file reads started
    int64_t cancelled = 0;          ///< planned reads dropped before they started, the true routing having arrived
    int64_t skipped_resident = 0;   ///< named experts left alone: on the card, in RAM, or already read ahead
    int64_t skipped_budget = 0;     ///< named file experts past the budget or without a place
    int64_t read_bytes = 0;
    int64_t served = 0;             ///< lookups that found the blob ready
    int64_t found_reading = 0;      ///< lookups that found it planned or still reading and waited for it, instead of reading it themselves
    int64_t missed = 0;             ///< lookups that found nothing (the caller reads the blob itself)
    /// Routed experts that were named, over all routed experts; 0 when none were routed.
    double recall() const { return used + unpredicted > 0 ? (double) used / (double) (used + unpredicted) : 0.0; }
    /// Named experts that were routed to, over all named; 0 when none were named.
    double precision() const { return predicted > 0 ? (double) used / (double) predicted : 0.0; }
};

/// The RAM places and the second FileReads of the prefetch.
class Prefetcher {
public:
    enum class State { None, Planned, Reading, Ready };

    /// `places` RAM places of the layout's largest blob each.
    Prefetcher(const FileLayout& layout, int places);
    ~Prefetcher();
    Prefetcher(const Prefetcher&) = delete;
    Prefetcher& operator=(const Prefetcher&) = delete;

    /// `path` is the pack, `fd` a descriptor of it (core::FileReads::open's arguments).
    bool open(const std::string& path, int fd, std::string& err);
    bool ok() const { return layout_.ok() && places_ > 0 && base_ != nullptr; }

    /// Names `ranked`'s first kPredictTop experts as `layer`'s prediction and plans a read for each whose home (in `homes`) is the file and
    /// that is not already planned, reading or read: at most `budget` of them, each into a free place or the least recently used read-ahead
    /// place that is neither planned nor reading. Returns the reads planned. No read starts until `pump`.
    int plan(const ExpertHomes& homes, int layer, const std::vector<Predicted>& ranked, int budget = kPrefetchBudget);
    /// Starts the next batch (kPrefetchBatch planned reads) when the reader is idle; true when a batch started.
    bool pump(std::string& err);
    /// Waits for the batch in flight; its blobs are then ready. False (with `err`) when a read failed (those places are freed).
    bool settle(std::string& err);
    /// `layer`'s true routing arrived (`ids[0..k)`): counts used, unused and unpredicted against the prediction, cancels the reads not yet
    /// started, and frees the places of experts that were not routed to (one still reading is freed when it lands).
    void resolve(int layer, const int32_t* ids, int k);
    /// The blob of (layer, expert) if it was read ahead: Ready (or Planned/Reading, which find waits out first, starting the read itself when
    /// it was only planned) with `blob` set; None with `blob` null when nothing was read ahead. Counts served / found_reading / missed.
    State find(int layer, int expert, const uint8_t*& blob, std::string& err);
    /// The caller has copied (layer, expert) out: its place is free.
    void release(int layer, int expert);

    const PrefetchCounters& counters() const { return c_; }
    /// Every read started, in order: (layer, expert).
    const std::vector<std::pair<int, int>>& reads() const { return reads_; }
    int places() const { return places_; }
    uint64_t place_bytes() const { return place_bytes_; }

private:
    struct Place {
        int layer = -1, expert = -1;
        State st = State::None;   ///< None: free
        uint64_t stamp = 0;
        bool drop = false;        ///< the true routing arrived and did not want it: free it when it lands
    };
    int pick_place();
    void drop_place(int p);
    uint8_t* place_ptr(int p) const { return base_ + (size_t) p * place_bytes_; }
    size_t key(int layer, int expert) const { return (size_t) layer * layout_.n_expert + (size_t) expert; }

    FileLayout layout_;
    int places_ = 0;
    uint64_t place_bytes_ = 0;
    uint8_t* base_ = nullptr;
    core::FileReads reads_io_;
    std::vector<Place> place_;
    std::vector<int32_t> place_of_;                  ///< [layer * n_expert + e] place, -1
    std::vector<int> queue_;                         ///< planned places in plan order, not yet started
    std::vector<int> inflight_;                      ///< places of the batch the reader holds
    std::vector<std::vector<int>> named_;            ///< [layer] the experts the current prediction named
    std::vector<std::pair<int, int>> reads_;
    uint64_t clock_ = 0;                             ///< the LRU stamps
    PrefetchCounters c_;
};

/// "predicted 16 used 11 unused 5 unpredicted 3 (recall 0.79, precision 0.69); reads 8 cancelled 2 served 6 waited 1 missed 2": the
/// startup / report line's prefetch part.
std::string prefetch_report(const PrefetchCounters& c);

}  // namespace basalt::offload

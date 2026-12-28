// include/basalt/backend/backend.hpp - the backend-neutral device layer: what a compute backend offers the engine.
//
// A backend is one way to run on a device (a vendor runtime, a portable graphics API). This header names no vendor type,
// no vendor error code and no kernel or shader object: a backend maps these classes onto its own API inside its own
// directory (src/backend/<name>). tests/backend/neutral_headers_test keeps the vendor words out of this directory.
// Ops are a plain struct of function pointers filled when a device opens, so a recorded or captured replay pays the
// dispatch once per shape and never per token (docs/backends.md).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::backend {

/// Who made the device; the policy table orders the backends by it.
enum class Vendor { Nvidia, Amd, Intel, Apple, Software, Other };   // Software: a CPU implementation of a device API
const char* vendor_name(Vendor v);
/// The vendor of a PCI vendor id (the ids are named in policy.hpp); Other for an id this table does not know.
Vendor vendor_of_id(uint32_t pci_vendor_id);

/// Where Capabilities::free_bytes comes from.
enum class FreeBytesSource {
    Unknown,          ///< free_bytes is not known
    Budget,           ///< the driver's own budget for this process, or the runtime's free-memory query
    OwnAllocations,   ///< the total minus what this backend has allocated itself: the driver has no budget to ask
};

struct Capabilities {
    bool unified_memory = false;      ///< the device reads host memory at full speed (an integrated GPU, Apple silicon)
    bool f16_arith = false, f16_storage = false, int8_dot = false;
    std::string int8_dot_note;        ///< why the integer-dot fast path of this build is absent on a device that has the hardware (a shader the build did not make); empty when it is there
    uint32_t subgroup_size = 0;       ///< lanes that run in lockstep; 0 when unknown
    uint64_t shared_bytes = 0;        ///< per workgroup or block
    uint64_t max_buffer_bytes = 0;    ///< one allocation
    uint64_t max_storage_range_bytes = 0;   ///< the most one buffer binding of a shader may span; 0 when the API has no such limit
    uint32_t max_storage_buffers = 0;       ///< the most storage buffers one shader may bind (the smaller of the per-stage and per-set limits); 0 when unknown. The Vulkan minimum is 4
    uint64_t total_bytes = 0, free_bytes = 0;
    uint64_t host_visible_device_bytes = 0;   ///< the largest device-local heap the host can map (a resizable BAR); 0 when none or unknown
    FreeBytesSource free_source = FreeBytesSource::Unknown;   ///< said in the caps line
    bool budget_ignored = false;      ///< the driver has a budget and its numbers contradict each other (backend/memory_budget.hpp), so free_bytes is not from it
};

/// The most one buffer of a bank can hold: the smaller of what one binding may span and what one allocation may hold (a bank is one allocation, bound whole), and the words
/// for the limit that binds, both when they are equal; 0 bytes: neither is known.
struct BindingLimit {
    uint64_t bytes = 0;
    std::string names;
};
inline BindingLimit binding_limit(uint64_t range_bytes, uint64_t allocation_bytes) {
    BindingLimit l;
    if (range_bytes == 0 && allocation_bytes == 0) return l;
    const auto range_text = [&] { return "binding range (" + std::to_string(range_bytes) + " bytes)"; };
    const auto alloc_text = [&] { return "allocation size (" + std::to_string(allocation_bytes) + " bytes)"; };
    if (allocation_bytes == 0 || (range_bytes != 0 && range_bytes < allocation_bytes)) { l.bytes = range_bytes; l.names = range_text(); }
    else if (range_bytes == 0 || allocation_bytes < range_bytes) { l.bytes = allocation_bytes; l.names = alloc_text(); }
    else { l.bytes = range_bytes; l.names = range_text() + " and " + alloc_text(); }
    return l;
}
inline BindingLimit binding_limit(const Capabilities& c) { return binding_limit(c.max_storage_range_bytes, c.max_buffer_bytes); }

/// What kind of device: a discrete card, one that shares the host's memory (an iGPU, a SoC), a virtual one, or a CPU implementation.
enum class DeviceKind { Unknown, Discrete, Integrated, Virtual, Cpu };
const char* device_kind_name(DeviceKind k);   ///< "unknown", "discrete", "integrated", "virtual", "cpu"

struct DeviceDesc {
    int index = -1;                   ///< within this backend's own enumeration
    Vendor vendor = Vendor::Other;
    uint32_t vendor_id = 0;           ///< PCI id when known
    std::string name, driver;         ///< "NVIDIA GB10", "Mesa 26.2 llvmpipe"
    std::string bus_id;               ///< "0000:01:00.0" (PCI domain:bus:device.function, lower case) when the API gives one, to pair a device across backends
    std::string uuid;                 ///< the device UUID as 32 lower-case hex digits when the API gives one: the first key of a pairing
    std::string luid;                 ///< the locally unique id as 16 hex digits where the platform has one (Windows)
    DeviceKind kind = DeviceKind::Unknown;
    Capabilities caps;
};

/// The result of a call that can fail: the reason names the step and carries the API's own text.
struct Outcome {
    bool ok = true;
    std::string why;
};

/// An opaque device allocation; the backend owns the map from `id` to its object.
struct Buffer {
    uint64_t id = 0;
    uint64_t bytes = 0;
    void* host = nullptr;             ///< non-null only when caps.unified_memory or the buffer was asked host-visible
};

/// Page-locked host memory the device can read by DMA.
struct HostBuffer {
    void* ptr = nullptr;
    uint64_t bytes = 0;
    bool device_readable = false;     ///< registered with the device: a copy from it runs at bus speed, or is a no-op
};

/// Q8_0: ggml's block_q8_0 rows, 34 bytes per 32 elements ({ fp16 d; int8 qs[32] }); a span of it counts elements, a multiple
/// of 32, and starts at a multiple of 32.
enum class Dtype { F32, F16, BF16, I32, U8, Q8_0 };
struct Span {
    Buffer buf;
    uint64_t offset = 0;              ///< in elements
    uint64_t count = 0;
    Dtype dtype = Dtype::F32;
};

/// How urgently a queue's work is scheduled against the device's other queues; a hint, never a correctness matter. A copy a layer is
/// waiting for is High, a promotion that only has to land before the layer is next used is Normal, a background read ahead Low.
enum class QueuePriority { Normal, Low, High };

/// Ordered work on one device; a device has one by default and may make more (a copy queue beside the compute queue).
class Queue {
public:
    virtual ~Queue() = default;
};
/// A replayable record of ops; an optional capability (can_record).
class Recording {
public:
    virtual ~Recording() = default;
};
/// A point in a queue's order, or one the host completes.
///
/// Failure: a submit that fails or is lost marks every event after it in its queue failed, and an event chained to a failed
/// one (a queue that waited on it) fails the same way, with the reason. `ready()` is true once an event is settled, completed or
/// failed, so a poll never waits on a failure; `wait()` and `wait_for()` on a failed event return its error, never success and
/// never a hang. (An event that no one will complete, a host event nobody fires, is the caller's to bound with wait_for.)
class Event {
public:
    virtual ~Event() = default;
    virtual bool ready() const = 0;   ///< polls the driver, never memory; true once settled
    virtual Outcome wait() = 0;       ///< blocks the host
    /// Blocks the host for at most `ns` nanoseconds; a timeout is ok = false with a reason that names the bound. The default polls
    /// ready() and sleeps a little between looks; a backend with a bounded wait of its own overrides it.
    virtual Outcome wait_for(uint64_t ns);
    virtual Outcome fire() { return {false, "not an event the host completes"}; }   ///< completes a signal_from_host event
};

/// The sampler's settings, a subset of the engine's sampler chain (kernels/sampler.hpp) in its order of stages: penalties, top_k,
/// top_p, min_p, temperature, then the pick. top_k is 1 to 64 (the narrow path); temperature <= 0 is greedy. The pick is a draw of
/// the counter-based Philox 4x32-10 stream at (seed, counter + row), so a seed gives the same token on any backend.
struct SamplerParams {
    int top_k = 40;
    float top_p = 0.95f;           ///< 1 disables
    float min_p = 0.0f;            ///< 0 disables: keeps tokens with p >= min_p * p_max
    float temperature = 1.0f;
    int min_keep = 1;              ///< top_p and the list stages keep at least this many; min_p does not look at it, as in the engine's sampler
    int penalty_last_n = 0;        ///< 0 disables: the window over the history the penalties count in
    float penalty_repeat = 1.0f;   ///< 1 disables: a logit above 0 is divided by it, below 0 multiplied
    float penalty_freq = 0.0f;     ///< subtracted once per occurrence in the window
    float penalty_present = 0.0f;  ///< subtracted once if the token occurs in the window
    uint64_t seed = 0;
    uint64_t counter = 0;          ///< the draw index of row 0; row r draws at counter + r
    // The list-scoped filters, on the top_k list (narrow path, top_k 1 to 64) in the engine's order: top_a, tfs and typical before top_p; the
    // temperature stage (dynamic temperature, smoothing) and xtc after min_p. All off at 0 (typical and tfs also at 1 or more).
    float top_a = 0.0f;            ///< keep p >= top_a * p_max^2
    float tfs_z = 0.0f;            ///< tail-free sampling: cut where the normalised second-derivative mass passes z
    float typical_p = 0.0f;        ///< locally typical: keep the tokens nearest the list's entropy holding this much mass
    float xtc_prob = 0.0f;         ///< the chance of dropping the top tokens at or above xtc_thresh (0 to 0.5)
    float xtc_thresh = 0.1f;
    float dyna_low = 0.0f, dyna_high = 0.0f, dyna_exp = 1.0f;   ///< dynamic temperature: off when low == high
    float smooth_factor = 0.0f;    ///< 0 disables the smoothing transform of the divided logits
    float smooth_curve = 1.0f;
};

class Device;

/// The expert formats: the packed 4-bit and 8-bit blocks the moe_*_fp4 ops read (ggml's NVFP4 and MXFP8), and the STQ-Trellis (PAIR1) blobs the stq_*
/// ops read, whose rate is per expert (a type 192 + (n - 24) / 2 each), so an Stq layer is not a bank of one format: the hand-off dispatches each
/// expert to the four stq ops, and the moe_*_fp4 ops refuse the value.
enum class ExpertFormat { Nvfp4, Mxfp8, Stq };

/// Expert blobs spread over several buffers (banks), each within one binding, and where each expert's blob is: a host-built table
/// `table` (I32, two words an expert) of the bank number and the byte offset of the blob inside that bank's span; or, when `addresses`, of
/// the low and the high word of the blob's device address (Device::buffer_address plus the offset), which the op reads in one dispatch
/// where it runs by bank in one dispatch per bank. The experts are numbered as the routing ids number them.
struct ExpertBanks {
    std::vector<Span> banks;      ///< U8 spans of whole blobs, each within one binding; a blob never straddles two
    Span table;                   ///< I32 [n_experts][2]
    int n_experts = 0;
    uint64_t blob_bytes = 0;      ///< one blob, the same for every expert
    bool addresses = false;       ///< the table holds device addresses, not (bank, offset)
    /// Pairs grouped by expert: `n_groups` > 0 says the pairs are sorted so that each group is a run of consecutive pairs of ONE expert (`ids` at the run's first pair),
    /// `groups` (I32) the first pair and the pair count of each group ([n_groups][2], at most `group_max` (1 to 16) pairs), then for each pair [pairs][2] the activation row it reads
    /// (gate/up: a row of x, so the rows need no gathering; k must be 1) and the row of the output it writes (down: a row of y, so no copy places it; gate/up writes row = its place in
    /// the sorted order, down reads its activation in the sorted order). A workgroup decodes a weight row once for all the pairs of its group, and each pair's sum is the one the
    /// per-pair form makes, the same ops in the same order, so the bits are the same. By bank only (not with `addresses`).
    Span groups;
    int n_groups = 0, group_max = 0;
    /// The groups a kernel is started for, the first ones: 0 is all of them. For a table made on the device, whose rooms past the jobs are empty: moe_plan_most_jobs. n_groups stays the table's size, for
    /// the pairs' rows lie behind it. The stq ops start every group.
    int n_rooms = 0;
};

/// The hyper-connection read of one half layer: the residual is a stack of `hc` streams of `n_embd`; the read collapses it to the one vector
/// the block consumes and gives each stream an injection (the stream-mixing step of the model's gated residual).
///   xn[c] = R[c] * rsqrt(mean(R[c]^2) + eps) * w_norm[c]                       per stream c, w_norm [hc][n_embd]
///   lo[k] = silu(scale_k * (down[k] . xn) / hc)                                k < hc_lr; the division by hc is inside the silu
///   mixed[d] = (1 / hc) * sum_c xn[c][d] * sigmoid(scale_(c*n_embd+d) * (up[c*n_embd+d] . lo))
///   inject[c] = w_inject[c] . xn                                               when w_inject is given
/// down and up are E4M3 codes with one BF16 scale a row (the pack's hc_fp8 form), f32 accumulation and activations; w_inject is BF16.
/// `scratch` holds xn, lo and the up projection's rows (hc_read_scratch_floats f32); it is the caller's so the op allocates nothing.
struct HcReadArgs {
    Span R;                 ///< f32 [hc][n_embd]
    Span w_norm;            ///< f32 [hc * n_embd]
    Span down_codes;        ///< u8 [hc_lr][hc * n_embd]
    Span down_scales;       ///< bf16 [hc_lr]
    Span up_codes;          ///< u8 [hc * n_embd][hc_lr]
    Span up_scales;         ///< bf16 [hc * n_embd]
    Span w_inject;          ///< bf16 [hc][hc * n_embd]; count 0: no injection (the final mixer)
    Span scratch;           ///< f32 [hc_read_scratch_floats]
    Span mixed;             ///< f32 [n_embd]
    Span inject;            ///< f32 [hc]; not written when w_inject is empty
    int n_embd = 0, hc = 0, hc_lr = 0;
    float eps = 1e-6f;
    /// a diagnostic, off by default: the two matrix products read E4M3-rounded activations as the engine's FP8 read does (the normed rows in segments of 512 values, each with the
    /// scale max / 448; the rank vector with one scale max / 448), through the host (slow). The mixed row still uses the unrounded normed rows.
    bool act_e4m3 = false;
    /// true (the default): the four per-stream norms are one dispatch and the scale and the silu of the rank vector are one (the batched read's own form for the norms). false: the read as it was, one
    /// dispatch each. The same bits either way (the values and the order of every operation are the same); the unfused form is the A/B of the tests and `model_run --no-fusion`.
    bool fuse = true;
    /// `tokens` consecutive rows in one call (1: the single-token read, unchanged): R [tokens][hc * n_embd], mixed [tokens][n_embd], inject [tokens][hc], and the scratch of
    /// hc_read_scratch_floats(.., tokens) laid out as the normed rows of every token, then the rank vectors, then the up projections. Every row's bits are the single-token read's.
    /// Needs matvec_tokens; not with act_e4m3.
    int tokens = 1;
};
inline uint64_t hc_read_scratch_floats(int n_embd, int hc, int hc_lr, int tokens = 1) { return (uint64_t) tokens * (2ull * hc * n_embd + (uint64_t) hc_lr); }

/// The hyper-connection write: out[c][d] = R[c][d] + block_out[d] * w[c], w[c] = 2 * sigmoid(inject[c] / hc) (so a zero injection is a plain
/// residual add). `out` may be R.
struct HcWriteArgs {
    Span R;                 ///< f32 [hc][n_embd]
    Span block_out;         ///< f32 [n_embd]
    Span inject;            ///< f32 [hc]
    Span out;               ///< f32 [hc][n_embd]
    int n_embd = 0, hc = 0;
    int tokens = 1;         ///< consecutive rows in one call: R and out [tokens][hc][n_embd], block_out [tokens][n_embd], inject [tokens][hc]
};

/// The tail of a layer's second half, the shared expert's gated output added to the routed experts' and written into the stack, in ONE dispatch where it was four (scale, hc_write, add,
/// hc_write). For each token t, stream c, element d (the same operations in the same order as the four, each rounded to f32; the 0.0 base of the second is kept):
///   a = (sh[t][d] * 0.5) * w1   with w1 = 2 / (1 + exp(-sl[t] / 1))   (the shared expert's scalar gate: hc_write with one stream, its base a zero row)
///   shg = (0.0 + a) + experts[t][d]
///   out[t][c][d] = R[t][c][d] + shg * w[t][c]   with w = 2 / (1 + exp(-inject[t][c] / hc))   (the stack's write)
/// `out` may be R. The shared expert's own result (shg) is not stored: the unfused path serves a per-op trace.
struct SharedWriteArgs {
    Span R;          ///< f32 [tokens][hc][n_embd]
    Span sh;         ///< f32 [tokens][n_embd]: the shared expert's down projection, before the 0.5
    Span sl;         ///< f32 [tokens]: the shared expert's gate logit
    Span experts;    ///< f32 [tokens][n_embd]: the routed experts' combined output
    Span inject;     ///< f32 [tokens][hc]
    Span out;        ///< f32 [tokens][hc][n_embd]
    int n_embd = 0, hc = 0, tokens = 1;
};

/// The per-layer n-gram embedding block of one token: sixteen gathered rows (`emb`, n_embd values) and the residual stack `hidden` [hc][n_embd]:
///   key = grouped_norm(key_w . emb, norm_key)        value = value_w . emb        query = grouped_norm(hidden, norm_query)
///   s[c] = sum_d key[c][d] * query[c][d] / sqrt(n_embd);  gate[c] = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
///   gated[c][d] = value[d] * gate[c];  normalized = grouped_norm(gated, norm_conv)   <- this, not `gated`, is what the convolution reads
///   conv[c][d] = silu(sum_k conv_w[c*n_embd+d][k] * tap_k),  taps 0..2 = history rows 0, 3, 6 of channel (c, d) and tap 3 = normalized
///   result = hidden + gated + conv
/// grouped_norm is a per-stream RMS norm (eps 1e-6) times a gamma of [hc][n_embd]. The history is hist[channel * 9 + row], oldest row first
/// (row fastest); with `advance` it moves one row on (row r takes row r+1, the last takes `normalized`) after the taps are read. key_w and
/// value_w are BF16 rows [out][n_embd]; conv_w is F16 [channel][4]. `scratch` (ple_scratch_floats f32) holds, in this order and as
/// intermediates the tests read: key [D], value [n_embd], gate [hc], gated [D], normalized [D], conv [D], with D = hc * n_embd.
/// `tokens` rows in one call (more than one needs `advance`): emb, hidden, result and each part of the scratch hold the rows one after another, and row t reads the history row t - 1 left.
/// Every row's bits are the single-row call's.
struct PleBlockArgs {
    Span emb;               ///< f32 [tokens][n_embd]
    Span hidden;            ///< f32 [tokens][D]
    Span hist;              ///< f32 [D][9]
    Span key_w, value_w;    ///< bf16 [D][n_embd], bf16 [n_embd][n_embd]
    Span norm_key, norm_query, norm_conv;   ///< f32 [D] each
    Span conv_w;            ///< f16 [D][4]
    Span scratch;           ///< f32 [ple_scratch_floats]
    Span result;            ///< f32 [tokens][D]; may be `hidden`
    int n_embd = 0, hc = 0;
    bool advance = false;
    int tokens = 1;
};
inline constexpr int kPleHistoryRows = 9;
inline uint64_t ple_scratch_floats(int n_embd, int hc) { return 4ull * hc * n_embd + n_embd + hc; }
inline uint64_t ple_scratch_key(int, int) { return 0; }
inline uint64_t ple_scratch_value(int n_embd, int hc) { return (uint64_t) hc * n_embd; }
inline uint64_t ple_scratch_gate(int n_embd, int hc) { return (uint64_t) hc * n_embd + n_embd; }
inline uint64_t ple_scratch_gated(int n_embd, int hc) { return ple_scratch_gate(n_embd, hc) + hc; }
inline uint64_t ple_scratch_normalized(int n_embd, int hc) { return ple_scratch_gated(n_embd, hc) + (uint64_t) hc * n_embd; }
inline uint64_t ple_scratch_conv(int n_embd, int hc) { return ple_scratch_normalized(n_embd, hc) + (uint64_t) hc * n_embd; }

/// Decode attention over a SELECTION of cells of a paged cache, in two ops: qsa_attend_splitk writes per-chunk partials, qsa_merge combines them.
/// The cache is the pools of `n_head_kv` key/value heads in pages of `page_size` cells, [page][kv_head][page_size][head_dim], and a cell's page is
/// page_table[cell / page_size] (a logical page to a physical one), so the cells are read where the table says, never by their number. The selection
/// is ascending logical cells: sel [n_q][1 + cap] I32, the count first and then up to `cap` cells; a count above cap is cut to cap, and a query with
/// no cell gets zeros. Per query row and kv head, the `n_head / n_head_kv` query heads that share it are served from one read of each chunk of
/// `chunk` selected cells (64 or 128): s = scale * q . k, the chunk's max m and sum l of exp(s - m), and acc = sum exp(s - m) v, in the cells'
/// order; qsa_merge then takes M = the largest m, rescales each chunk by exp(m - M) (the log-sum-exp shift: without it a score above 88 overflows
/// f32) and gives out = sum acc / sum l. The pools are f16 spans (F16) or, with `int8`, U8 spans of int8 codes with an F16 scale per 64 values
/// ([page][kv_head][page_size][head_dim / 64]); an int8 value is read as the f16 nearest code * scale, as the cache's own dequantiser reads it.
/// The partials are the caller's scratch (qsa_attend_scratch_floats f32), so the ops allocate nothing. The sums over a chunk run in the cells' order
/// and the merge in the chunks' order, so one chunk size always gives the same bits; two chunk sizes group the sums differently and agree only to
/// rounding.
/// A paged cache's K and V pools in several banks (buffers), each within one binding, of whole pages: bank b holds the physical pages
/// [b * pages_per_bank, (b + 1) * pages_per_bank), the page table still naming a page by its number in the whole pool, so a cell's place is
/// (bank = page / pages_per_bank, page in the bank = page % pages_per_bank). k[b] and v[b] are spans of the same shape as the single pools (F16 elements,
/// or U8 codes with an int8 cache); the int8 scales (a page's are small) stay in one span each, indexed by the whole-pool page. At most kMaxKvBanks banks;
/// the last bank may hold fewer pages (its span says), and a page past the banks is not resident (nothing is written, a read gives zeros).
inline constexpr int kMaxKvBanks = 4;
struct KvBanks {
    std::vector<Span> k, v;
    int pages_per_bank = 0;
};

/// qsa_topk_sel: the selections of nq queries into the attention's rows (see OpTable::qsa_topk_sel).
struct QsaTopkSelArgs {
    Span scores;            ///< f32 [nq][max_blocks]
    Span steps;             ///< I32 [nq][4] (the steps table of the layer)
    Span sel;               ///< I32 [nq][1 + cap]: row q = [count | cells ascending], written
    int nq = 0, max_blocks = 0, cap = 0, idx_block = 0;
};

/// kv_append (see OpTable::kv_append): the old parameter list, in the same order.
struct KvAppendArgs {
    Span k_pool, v_pool, k_scale, v_scale, page_table, pos, kcur, vcur;
    int rows = 0, n_head_kv = 0, head_dim = 0, page_size = 0;
    const KvBanks* banks = nullptr;
};
/// idx_key_append_pool (see OpTable::idx_key_append_pool): the old parameter list, in the same order.
struct IdxKeyAppendPoolArgs {
    Span raw, pos;
    int pos_base = 0;
    Span gamma;
    float eps = 0.0f;
    Span tail, dead, pooled, block_pos, rope_table;
    int rows = 0, idx_dim = 0, idx_block = 0, n_rot = 0, max_cells = 0;
};
/// qsa_block_scores (see OpTable::qsa_block_scores): the old parameter list, in the same order.
struct QsaBlockScoresArgs {
    Span pooled, dead, q_idx, steps, scores;
    int nq = 0, max_blocks = 0, pooled_stride = 0, idx_n_head = 0, idx_dim = 0, idx_block = 0;
};
/// qsa_block_topk (see OpTable::qsa_block_topk): the old parameter list, in the same order.
struct QsaBlockTopkArgs {
    Span scores, steps, ids;
    int nq = 0, max_blocks = 0, cap = 0, idx_block = 0;
    Span counts;
};

/// rope (see OpTable::rope): the old parameter list, in the same order.
struct RopeArgs {
    Span x, table, positions;
    int rows = 0, n_heads = 0, head_dim = 0, n_rot = 0;
    bool neox = false;
};
/// attention (see OpTable::attention): the old parameter list, in the same order.
struct AttentionArgs {
    Span q, k_cache, v_cache, positions, out;
    int rows = 0, n_head = 0, n_kv = 0, head_dim = 0;
    float scale = 0.0f;
};
/// add_rms_norm (see OpTable::add_rms_norm): the old parameter list, in the same order.
struct AddRmsNormArgs {
    Span x, y, w;
    int rows = 0, n = 0;
    float eps = 0.0f;
    Span sum, out;
};
/// sample (see OpTable::sample): the old parameter list, in the same order.
struct SampleArgs {
    Span logits, history, out;
    int rows = 0, n_vocab = 0, n_history = 0;
    SamplerParams params;
};
/// dyn_conv2 (see OpTable::dyn_conv2): the old parameter list, in the same order.
struct DynConv2Args {
    Span x, dyn;
    int ld_dyn = 0;
    Span base, out;
    int rows = 0, n = 0, group = 0;
    bool add = false;
};
/// row_topk (see OpTable::row_topk): the old parameter list, in the same order.
struct RowTopkArgs {
    Span logits, scratch, ids, scores;
    int rows = 0, n = 0, top = 0;
};

struct QsaAttendArgs {
    Span q;                 ///< f32 [n_q][n_head][head_dim]
    Span k, v;              ///< the pools: F16 (fp16 cache) or U8 (int8 codes); unused (ignored) when `banks` is set
    const KvBanks* banks = nullptr;   ///< the pools in banks instead of k and v
    Span k_scale, v_scale;  ///< F16, int8 only
    Span page_table;        ///< I32 [pages]
    Span sel;               ///< I32 [n_q][1 + cap]
    Span partials;          ///< f32 [qsa_attend_scratch_floats]
    Span out;               ///< f32 [n_q][n_head][head_dim]
    int n_q = 1, n_head = 0, n_head_kv = 0, head_dim = 0, page_size = 0, cap = 0, chunk = 64;
    float scale = 1.0f;
    bool int8 = false;
};
inline int qsa_attend_chunks(int cap, int chunk) { return chunk > 0 ? (cap + chunk - 1) / chunk : 0; }
inline uint64_t qsa_attend_scratch_floats(int n_q, int cap, int chunk, int n_head, int head_dim) {
    return (uint64_t) n_q * qsa_attend_chunks(cap, chunk) * n_head * (head_dim + 2);
}

/// The most tokens one STQ-Trellis op takes in a group.
inline constexpr int kStqMaxTokens = 16;

/// The STQ-Trellis (PAIR1) experts of a whole layer in one call, ONE dispatch an op across every expert (each expert's rate and blob read from tables on the device, so a layer of eight
/// experts at mixed rates runs the same seven dispatches as one): the chain stq_prep, stq_rows, stq_finish of gate and up, stq_swiglu, then prep, rows and finish of down, each op's
/// arithmetic the stq_* ops' (a pair's bits are the ones the chain of those ops gives it alone, at any group size).
/// The pairs are sorted by expert: `ids` (I32 [pairs]) the expert of each, `types` (I32 [pairs]) its PAIR1 type (192 + (n - 24) / 2), and `banks` says where each expert's blob is
/// (`banks.table` I32 [n_experts][2]: the bank and the byte offset of the blob in it; `banks.banks` U8 spans of whole banks). `banks.groups` (I32) holds the jobs (`n_groups` of
/// [first pair, pair count], at most 16 pairs of one expert each: the rows of a job share a weight decode) and then for each pair [src row, dst row]: the pair reads row `src` of `x`
/// and writes its result at row `dst` of `out`. Scratch, all of `pairs` rows: qgu I32 [2][pairs][n_embd] and dgu f32 [2][pairs][n_embd / 128] (the gate's and the up's prepared input),
/// gu f32 [2][pairs][n_ff] (their rows), hid f32 [pairs][n_ff], qd I32 [pairs][n_ff], dd f32 [pairs][n_ff / 128], y f32 [pairs][n_embd].
struct StqExpertsArgs {
    ExpertBanks banks;
    Span ids, types;
    Span x, out;
    Span qgu, dgu, gu, hid, qd, dd, y;
    int pairs = 0, n_embd = 0, n_ff = 0;
    float limit = 0.0f;   ///< the SwiGLU's limit: above zero caps gate above at it and clamps up to +-limit first
};

/// The dense matrix formats matvec_tokens reads.
enum class MatvecKind { I8, Fp8, Bf16 };

/// The routing plan of a layer built on the device from the router's choices, so the experts' tables need no host: the pairs of the layer (pair = row * k + j, `pairs` of them, at most kMoePlanMaxPairs: up to 128 by moe_plan.comp, to 2048 by moe_plan_big.comp, more by moe_plan_blocks.comp, the same plan)
/// sorted STABLY by expert (pairs of one expert keep their pair order), cut into jobs of at most `group_max` (1 to 16) consecutive sorted pairs of one expert, exactly as the host does it
/// (offload/pair_plan.hpp). `plan` is one I32 buffer of moe_plan_ints(pairs) = 6 pairs + 1 ints, in this order:
///   [0, P)        the expert at each sorted place
///   [P, 3P)       the jobs, (first sorted pair, count) each, P rooms of which the first n_jobs are used (the rest zero)
///   [3P, 5P)      for each sorted place, (the pair's row: pair / k, the pair's index): where its input is read and where its result is written
///   [5P, 6P)      for each sorted place, the PAIR1 type of its expert, from `types` (zero when `types` is not given)
///   [6P]          n_jobs
/// so [P, 5P) is the groups table of an ExpertBanks (n_groups = P: the rooms past the real jobs are zero, count 0, and the shaders do nothing for them), [0, P) its `ids`, [5P, 6P) the STQ experts' `types`.
struct MoePlanArgs {
    Span ids;        ///< I32 [pairs], the expert of each pair (the router's output)
    Span types;      ///< I32 [n_expert]: the PAIR1 type of each expert; count 0: none
    Span plan;       ///< I32 out, moe_plan_ints(pairs) long
    int pairs = 0, k = 0, n_expert = 0, group_max = 16;
    /// I32 [kMoePlanFaults], count 0: none. What is wrong with the ids, for a host that never sees the plan: [0] the jobs of a plan with more than moe_plan_most_jobs and [1] that bound, [2] the pairs whose
    /// expert is outside 0 .. n_expert - 1, added to what is there. Written only when there is something to say, so the host sets it to 0 once and reads it when it has waited anyway.
    Span faults;
};
inline constexpr int kMoePlanFaults = 3;
inline constexpr int kMoePlanMaxPairs = 16384;   ///< the pairs of the largest prompt chunk: 2048 rows of 8 experts
inline constexpr int moe_plan_ints(int pairs) { return 6 * pairs + 1; }
/// The most jobs a plan of `pairs` pairs over `n_expert` experts can have, so that who starts the experts' kernels without knowing n_jobs need not start a room for every pair (16,384 for a chunk of 2048 rows, where
/// this gives 1,264 of 16 pairs). Proof: an expert with n pairs makes ceil(n / W) jobs of at most W = group_max pairs, and ceil(n / W) <= (n + W - 1) / W, also for n = 0. Summed over the E experts:
/// n_jobs <= (P + E (W - 1)) / W, and n_jobs is whole, so the division may round down. It is reached when every expert has a pair more than a multiple of W. A job has a pair: n_jobs <= P.
/// It holds for experts in 0 .. n_expert - 1, the router's. A plan of other ids may break it: its pairs' results are NaN or not written, and MoePlanArgs::faults says so, so no job is left out in silence.
inline constexpr int moe_plan_most_jobs(int pairs, int n_expert, int group_max) {
    const int64_t most = ((int64_t) pairs + (int64_t) n_expert * (group_max - 1)) / group_max;
    return most < pairs ? (int) most : pairs;
}

/// The rows of padding behind the codes: a matrix tile of the experts may load past the last pair's row.
inline constexpr int kMoeCodePadRows = 16;

/// The coding pass of the coded experts: f32 rows as their Q8_0 codes in fp16 and their block scales in f32 (quantize_q8_0's rounded values are code x scale, bit for bit).
struct MoeCodeArgs {
    Span x;                  ///< f32 [rows][n], n a multiple of 32
    Span order;              ///< I32 [out_rows][2] of a routing plan: the row of x that output row p holds is order[2 p]; count 0: row p is row p. A row past `rows` codes to the scale NaN
    Span codes;              ///< F16 [out_rows + kMoeCodePadRows][n], offset 0
    Span scales;             ///< f32 [out_rows][n / 32], offset 0
    int rows = 0, out_rows = 0, n = 0;
};

/// The NVFP4 experts of a layer from the f32 rows to y, in the kernel form the device selected (KernelChoices::expert_kernel): code the rows in the plan's order, gate and up with SwiGLU, code the
/// hidden rows, down. The same inputs and outputs as quantize_q8_0 + moe_gate_up_banked + quantize_q8_0 + moe_down_banked over grouped pairs. A pair's result is the same bits in any grouping; they
/// are not the plain kernels' bits (another order of the sum).
/// NVFP4 only; n_embd and n_ff multiples of 512, at most 2048; `banks` grouped, by bank (not by address). Refused where the device selected no such form.
struct MoeExpertsArgs {
    ExpertBanks banks;
    Span ids;                ///< I32 [pairs]: the expert at each sorted place
    Span x;                  ///< f32 [rows][n_embd]
    Span h;                  ///< f32 [pairs][n_ff], in sorted order
    Span y;                  ///< f32 [pairs or more][n_embd], where the plan says
    Span codes_x, scales_x;  ///< scratch: F16 [pairs + kMoeCodePadRows][n_embd], f32 [pairs][n_embd / 32]
    Span codes_h, scales_h;  ///< scratch: F16 [pairs + kMoeCodePadRows][n_ff], f32 [pairs][n_ff / 32]
    int rows = 0, pairs = 0, n_embd = 0, n_ff = 0;
    float limit = 0.0f;      ///< the SwiGLU's limit, as moe_gate_up_banked's
};

/// The arguments of the gated delta-net ops (the contract is on the table's fields below): the old parameter lists, in the same order. Sizes start at 0 so an op refuses one that was not set.
/// `history_out` and `state_out` (count 0: in place): the history and the state after the rows are written there, and `history` and `state` stay as they were. As large as
/// the input and apart from it; the same bits as in place.
struct GdnConvSiluL2Args {
    Span history, qkv, conv_w, h;
    Span history_out = {};
    int rows = 0, channels = 0, head_dim = 0, l2_groups = 0;
    float eps = 0.0f;
};
struct GdnAlphaBetaArgs {
    Span x, w_alpha, w_beta, dt, ssm_a, gate, beta;
    int rows = 0, n_embd = 0, h_v = 0;
};
struct GdnStepNormArgs {
    Span state, h, gate, beta, z, gamma, y;
    Span state_out = {};
    int rows = 0, h_k = 0, h_v = 0, head_dim = 0;
    float eps = 0.0f;
};

/// The arguments of the ops whose parameter lists are long: the old parameter lists, in the same order, one field per parameter, the
/// names the parameters had. A field that has to be given has no default here.
struct MatmulArgs {
    Span a;             ///< A[M][K]
    Span b;             ///< B[N][K]
    Span c;             ///< out C[M][N]
    int M, N, K;
    Dtype acc;
};
struct MoeRouteArgs {
    Span logits;        ///< f32 [rows][n_expert]
    Span ids;           ///< I32 out [rows][k]
    Span weights;       ///< f32 out [rows][k]
    int rows, n_expert, k;
    bool renorm;
    float renorm_floor;
};
struct MoeGateUpFp4Args {
    ExpertFormat fmt;
    Span blobs;         ///< U8, whole blobs of `blob_bytes` each
    uint64_t blob_bytes;
    Span ids;           ///< I32 [pairs]
    Span x;             ///< f32 [rows][n_embd]
    Span h;             ///< f32 out [pairs][n_ff]
    int pairs, k, n_embd, n_ff;
    float swiglu_limit;
};
struct MoeDownFp4Args {
    ExpertFormat fmt;
    Span blobs;         ///< U8, whole blobs of `blob_bytes` each
    uint64_t blob_bytes;
    Span ids;           ///< I32 [pairs]
    Span h;             ///< f32 [pairs][n_ff]
    Span y;             ///< f32 out [pairs][n_embd]
    int pairs, n_embd, n_ff;
};
struct MoeCombineArgs {
    Span parts;         ///< f32 [rows][k][n_embd]
    Span weights;       ///< f32 [rows][k]
    Span shared;        ///< f32 [rows][n_embd]; count 0: none
    Span out;           ///< f32 out [rows][n_embd]
    int rows, k, n_embd;
};
struct MatvecTokensArgs {
    MatvecKind kind;
    Span w;             ///< the weights [rows][K]
    Span scales;        ///< BF16 [rows] for Fp8; ignored by the others
    Span x;             ///< f32 [tokens][K]
    Span y;             ///< f32 out [tokens][rows]
    int rows, K, tokens;
};
struct MoeGateUpBankedArgs {
    ExpertFormat fmt;
    const ExpertBanks& banks;
    Span ids;           ///< I32 [pairs]
    Span x;             ///< f32 [rows][n_embd]
    Span h;             ///< f32 out [pairs][n_ff]
    int pairs, k, n_embd, n_ff;
    float swiglu_limit;
};
struct MoeDownBankedArgs {
    ExpertFormat fmt;
    const ExpertBanks& banks;
    Span ids;           ///< I32 [pairs]
    Span h;             ///< f32 [pairs][n_ff]
    Span y;             ///< f32 out [pairs][n_embd]
    int pairs, n_embd, n_ff;
};
struct StqRowsArgs {
    int type;
    Span trellis;       ///< U8, the pair-major trellis
    Span qi;            ///< I32 [nt][n_in]
    Span d;             ///< f32 [nt][n_in / 128]
    Span out;           ///< f32 out [nt][n_out]
    int n_in, n_out, nt;
};

/// An operation of the table: what it takes besides the device and the queue. The table's fields are these, so a line says the
/// operation and its arguments only; where they are not one struct, the comment behind it names them in order.
template <typename... Args>
using Op = Outcome (*)(Device&, Queue&, Args...);

/// One field per op; a null field is "not implemented", listed by name in --list-backends and refused by the tests.
struct OpTable {
    Op<Span, float> scale = nullptr;   ///< x, s
    Op<Span, Span> add = nullptr;   ///< dst, src
    Op<Span, Span> mul = nullptr;   ///< dst, src
    Op<Span> silu = nullptr;   ///< x
    Op<Span, Span, int, int, float, Span> rms_norm_rows = nullptr;   ///< x, w, rows, n, eps, out
    Op<Span, int, int, Span> softmax_rows = nullptr;   ///< x, rows, n, out
    /// C[M][N] = A[M][K] * B[N][K]^T, accumulated in `acc`
    Op<const MatmulArgs&> matmul = nullptr;
    Op<Span, Span, Span, int, int> matvec = nullptr;   ///< w, x, y, rows, K
    /// The first real model: the ops a decoder step needs beyond the eight above.
    /// Rotary embedding in place: x [rows][n_heads][head_dim] f32; the first n_rot dims of each head turn, by the angles of
    /// `table` ([position][n_rot] f32: cos of the n_rot/2 pairs, then their sin; built on the host, scaling and mscale folded
    /// in) at positions[row] (I32). neox pairs (i, i + n_rot/2), else (2i, 2i + 1).
    Op<const RopeArgs&> rope = nullptr;
    /// Writes `rows` f32 rows of `row_elems` into an f16 cache [position][row_elems] at positions[row] (I32). row_elems is even.
    Op<Span, Span, Span, int, int> kv_write = nullptr;   ///< in, cache, positions, rows, row_elems
    /// Causal grouped-query attention over an f16 KV cache: q and out [rows][n_head][head_dim] f32, caches [position][n_kv *
    /// head_dim] f16; row r attends to positions 0..positions[r]. 1 to 16 rows, head_dim 64, 128 or 256, n_head a multiple of n_kv.
    Op<const AttentionArgs&> attention = nullptr;
    /// y[r] = w[r] . x with w Q8_0 rows of K (a multiple of 32), x and y f32.
    Op<Span, Span, Span, int, int> matvec_q8_0 = nullptr;   ///< w, x, y, rows, K
    /// out[i] = row ids[i] (I32) of `table` (f16 or Q8_0 rows of `dim`), widened to f32.
    Op<Span, Span, Span, int, int> embed_gather = nullptr;   ///< table, ids, out, n_ids, dim; an id outside the table gives a row of zeros, a table without a row is refused
    /// sum = x + y; out = rms_norm(sum) * w, per row of n (the residual add fused with the norm that follows it).
    Op<const AddRmsNormArgs&> add_rms_norm = nullptr;
    /// out[i] = silu(gate[i]) * up[i] over n; out may be gate.
    Op<Span, Span, Span, int> swiglu = nullptr;   ///< gate, up, out, n
    /// out (I32, one element) = the index of the largest of n f32 values; the lowest index among equals.
    Op<Span, Span, int> argmax = nullptr;   ///< x, out, n
    /// Samples one token per row of `logits` [rows][n_vocab] f32 into `out` (I32, rows entries); `history` (I32, n_history) is what the
    /// penalties count in, shared by the rows.
    Op<const SampleArgs&> sample = nullptr;
    /// Mixture-of-experts, the routed half (an expert blob is ggml's [gate rows | up rows | down rows | tail] with an NVFP4 tail
    /// of three f32 scales {gate, up, down}; MXFP8 has none).
    /// Router: per row of `logits` [rows][n_expert] f32, softmax over all experts, the top k by probability (the lower index wins
    /// an exact tie), renormalised by the sum of the k clamped below at `renorm_floor` (the model's 2^-14) when `renorm`; else the
    /// weights stay the probabilities. ids (I32) and weights (f32) are [rows][k] in rank order. 1 <= k <= 16, k <= n_expert <= 512.
    Op<const MoeRouteArgs&> moe_route = nullptr;
    /// Gate and up rows of the routed pairs. `blobs` is a U8 span of whole blobs of `blob_bytes` each; pair p reads blob ids[p]
    /// (I32 [pairs]) and the activation row p / k of x [rows][n_embd] f32 (the caller rounds it to Q8_0 first when it wants ggml's
    /// arithmetic), and writes h[p][n_ff] = swiglu(gate . x, up . x) in f32 accumulation (NVFP4: each dot times its tail scale).
    /// swiglu_limit > 0 caps the gate above and clamps the up value to +-limit first. Every pair is its own reduction: its bits
    /// do not depend on the other pairs. n_embd a multiple of 64 (NVFP4) or 128 (MXFP8), as n_ff.
    Op<const MoeGateUpFp4Args&> moe_gate_up_fp4 = nullptr;
    /// Down rows of the routed pairs: y[p][n_embd] = down(blob ids[p]) . h[p] (NVFP4: times the tail's down scale); h [pairs][n_ff].
    Op<const MoeDownFp4Args&> moe_down_fp4 = nullptr;
    /// out[r] = sum over the k pairs of row r of weights[r][j] * parts[r][j], in expert order: the first product rounds to f32,
    /// each later one is fused into the sum (fma), then `shared` [rows][n_embd] (count 0: none) is added once, unweighted.
    /// parts [rows][k][n_embd], weights [rows][k], 1 <= k <= 15.
    Op<const MoeCombineArgs&> moe_combine = nullptr;
    /// The dense formats of Qwen4-class packs, and the activation rounding the routed rows read.
    /// ggml's quantize_row_q8_0, bit for bit, of x [rows][n] f32 (n a multiple of 32): `q` (a Q8_0 span, its offset a multiple of 64
    /// elements; count 0: skip) receives the blocks, `rounded` (f32 [rows][n]; count 0: skip) the values d * q a Q8_0 dot reads back,
    /// the f32 form the moe_*_fp4 ops take. At least one of the two is given.
    Op<Span, Span, Span, int, int> quantize_q8_0 = nullptr;   ///< x, q, rounded, rows, n
    /// y[r] = scale[r] * (codes[r] . x): `w` is a U8 span of int8 codes [rows][K] (K a multiple of 4) and, right after them, f32
    /// scales [rows] (the pack's dense_i8 form); x and y f32, f32 accumulation.
    Op<Span, Span, Span, int, int> matvec_i8_rows = nullptr;   ///< w, x, y, rows, K
    /// y[r] = scale[r] * (e4m3(codes[r]) . x): `codes` a U8 span [rows][K] (K a multiple of 4), `scales` BF16 [rows] (the pack's hc_fp8
    /// form), decoded by arithmetic with no FP8 hardware (the NaN code reads as 0); x and y f32, f32 accumulation.
    Op<Span, Span, Span, Span, int, int> matvec_fp8_rows = nullptr;   ///< codes, scales, x, y, rows, K
    /// y[r] = w[r] . x with w a BF16 span [rows][K] widened by a 16-bit shift (no BF16 extension), f32 FMA accumulation.
    Op<Span, Span, Span, int, int> matvec_bf16 = nullptr;   ///< w, x, y, rows, K
    /// The three dense matvecs above over `tokens` activation rows in one op: x [tokens][K] and y [tokens][rows] f32, y[t][r] bit for bit what the single-row op (matvec_i8_rows for
    /// `I8`, matvec_fp8_rows for `Fp8`, matvec_bf16 for `Bf16`) gives row r against x[t]: the weights are read once for the tokens, not once a token. `scales` is the BF16 scales of `Fp8`
    /// (ignored by the others). tokens >= 1.
    Op<const MatvecTokensArgs&> matvec_tokens = nullptr;
    /// The W8A8 head: every column of x [ncols][n_in] f32 is rounded to int8 with one scale (s = amax / 127, q = clamp(rint(x / s),
    /// +-127)), then y[t][r] = (float) (sum q . codes[r]) * s * scale[r] with the int32 sum exact and the two products rounded in
    /// that order, bit for bit the int8 head's. `w` is the U8 plane of int8 codes [rows][n_in] and then f32 scales [rows]; n_in a
    /// multiple of 4 and at most 8192; y is [ncols][rows].
    Op<Span, Span, Span, int, int, int> head_i8_w8a8 = nullptr;   ///< w, x, y, rows, n_in, ncols
    /// out[i] = row ids[i] (I32) of an IQ4_NL table (a U8 span of 18-byte blocks, 32 values each: fp16 d, then 16 bytes holding value
    /// j in the low nibble and value j + 16 in the high one) of `dim` values (a multiple of 32), dequantised as ggml does: d * the
    /// codebook entry. An id past the table writes NaN.
    Op<Span, Span, Span, int, int> iq4nl_dequant_rows = nullptr;   ///< table, ids, out, n_ids, dim
    /// moe_gate_up_fp4 and moe_down_fp4 over experts held in several banks (ExpertBanks) instead of one span: pair p reads the blob of expert
    /// ids[p] wherever the table says it is. By bank, one dispatch per bank (each pair is done by its blob's bank); by address, one dispatch.
    /// A blob that does not lie wholly inside its bank, an id past the table, or a bank number past the banks writes
    /// NaN for its pair. The arithmetic and the pair independence are the single-span ops'.
    Op<const MoeGateUpBankedArgs&> moe_gate_up_banked = nullptr;
    Op<const MoeDownBankedArgs&> moe_down_banked = nullptr;
    /// The hyper-connections (see HcReadArgs and HcWriteArgs) and the per-layer n-gram block (PleBlockArgs); each is a short chain of the ops
    /// above and two or three shaders of its own, so a device that has those has these once the chain is written.
    Op<const HcReadArgs&> hc_read = nullptr;
    Op<const HcWriteArgs&> hc_write = nullptr;
    Op<const PleBlockArgs&> ple_block = nullptr;
    /// The STQ-Trellis (PAIR1) routed experts, each the CPU kernel of the same name float for float (the integer parts bit-exact).
    /// stq_prep: x f32 [nt][n_in] -> `qi` I32 [nt][n_in] (signed 15-bit codes of H (suh * x), one block of 128 inputs at a time) and `d` f32
    /// [nt][n_in / 128] (amax / 16384; zero for a block whose amax is below 2^-100, whose codes are zero); `suh` is F16 [n_in].
    /// stq_rows: out f32 [nt][n_out] = the rows of the pair-major trellis `trellis` (U8, n_in * n_out * n / 128 bytes, `type` 192 + (n - 24) / 2
    /// for n = 24, 26 .. 64) against the prepared `qi` and `d`; n_in a multiple of 128, n_out of 16. stq_finish: in place over v f32 [nt][n]:
    /// v = H (v) * svh per block of 128 (`svh` F16 [n]). stq_swiglu: out = silu(gate) * up, a `limit` above zero capping gate above at it and
    /// clamping up to +-limit first; out may be gate or up. nt (tokens) is 1 to kStqMaxTokens.
    Op<Span, Span, Span, Span, int, int> stq_prep = nullptr;   ///< x, suh, qi, d, n_in, nt
    Op<const StqRowsArgs&> stq_rows = nullptr;
    Op<Span, Span, int, int> stq_finish = nullptr;   ///< v, svh, n, nt
    Op<Span, Span, Span, int, float> stq_swiglu = nullptr;   ///< gate, up, out, count, limit
    /// The gated delta-net (GDN) layer's recurrence between its projections, for a window of `rows` (1 to 16) consecutive tokens of one sequence:
    /// row t sees the history and the state row t - 1 left, and what the window leaves is the state after its last row (every row written back).
    /// Channels C = (2 h_k + h_v) S, S the head width (at most 128), q then k then v in that order.
    ///
    /// The conv: `history` (f32 [C][3], oldest first; updated in place) and the new columns qkv [rows][C] through the 4 taps of `conv_w`
    /// ([C][4], tap 3 the new input) and SiLU over ALL C channels, h [rows][C]; then, for the first `l2_groups` groups of S channels (the q heads and
    /// the k heads: 2 h_k), x / sqrt(sum of squares + eps) over the group (a floor on the squared norm, no division by the width); v is not normalised.
    Op<const GdnConvSiluL2Args&> gdn_conv_silu_l2 = nullptr;
    /// alpha and beta, BF16 [h_v][n_embd] against x [rows][n_embd] f32 (f32 accumulation), with their epilogues: gate = softplus(alpha + dt) * ssm_a
    /// (softplus x = x above 20, else log(1 + exp x)) and beta = sigmoid(beta); gate and beta [rows][h_v].
    Op<const GdnAlphaBetaArgs&> gdn_alpha_beta = nullptr;
    /// The delta rule and the closing norm, one head at a time: state f32 [S rows][h_v][S cols] (updated in place, by row), h the conv's output
    /// (q at 0, k at h_k S, v at 2 h_k S of each row; q and k L2-normalised; value head h meets key head h % h_k). Per row and head:
    ///   S <- g S + k (beta (v - g S^T k))^T   (g = exp(gate): the decay is applied BEFORE the rank-1 update)
    ///   o = (S^T q) / sqrt(S);  y = rms_norm(o, eps) * gamma * sigmoid(z)       (the norm over the head's S values; gamma [S], shared by the heads)
    /// y and z are [rows][h_v S]; gate and beta [rows][h_v].
    Op<const GdnStepNormArgs&> gdn_step_norm = nullptr;
    /// Decode attention over a selection of a paged cache (see QsaAttendArgs): the per-chunk partials, their merge, and the output gate
    /// out[h][d] = attn[h][d] * sigmoid(q_full[h][head_dim + d]) (q_full [n_head][2 head_dim] is the query projection: the query channels, then the
    /// gate channels; the gate is the SECOND half; `out` may be `attn`).
    Op<const QsaAttendArgs&> qsa_attend_splitk = nullptr;
    Op<const QsaAttendArgs&> qsa_merge = nullptr;
    Op<Span, Span, Span, int, int> qsa_gate_apply = nullptr;   ///< attn, q_full, out, n_head, head_dim
    // ---- the sparse-attention (QSA) layer's cache and block selection ----
    /// The new cells' K and V into a paged cache, for `rows` (1 to 16) cells: row t goes to logical cell pos[t] (I32; negative: skipped) of the layer's
    /// pool, [page][kv_head][page_size][head_dim], physical page = page_table[cell / page_size] (I32; a negative page: not resident, nothing written), row
    /// (page * n_head_kv + h) * page_size + cell % page_size. kcur and vcur are f32 [rows][n_head_kv * head_dim]; a value past the finite half range is
    /// held to it. FP16 pools (k_pool and v_pool F16, k_scale and v_scale empty): each value rounded to half. Int8 pools (k_pool and v_pool U8 codes;
    /// k_scale and v_scale F16, [page][kv_head][page_size][head_dim / 64]): per 64 values the scale half(max|x| / 127, at most 65504) and the code
    /// clamp(rint(x / scale), +-qcap), qcap = min(127, floor(65504 / scale)); head_dim a multiple of 64 there, even in the FP16 pool.
    /// With `banks` (not null; k_pool and v_pool are then ignored) the pools are KvBanks: one dispatch a bank, each writing the cells whose page it holds.
    Op<const KvAppendArgs&> kv_append = nullptr;
    /// The indexer's raw keys (f32 [rows][idx_dim], never normed or rotated) into the pooled keys, for `rows` (1 to 16) consecutive cells: row t is cell pos[t]
    /// (I32, relative to the sequence's first cell; negative: skipped). The raw key, rounded through half, goes to slot pos % idx_block of `tail`
    /// ([idx_block - 1][idx_dim] f32); the cell that completes a block pools it: the mean of the block's four keys summed in cell order, a weighted RMS norm
    /// (gamma [idx_dim], eps), and the NEOX rotation of the first n_rot dims by the row pos_base + idx_block * block of `rope_table` ([position][n_rot]: the
    /// cos of the n_rot / 2 pairs, then their sin) into pooled row `block` ([max_cells / idx_block + 1][idx_dim]); the spare row after it holds `dead`
    /// (the norm of cell 0's key rotated by row 0). block_pos (I32, 1) records the rotation row of the last completed block.
    Op<const IdxKeyAppendPoolArgs&> idx_key_append_pool = nullptr;
    /// One score per pooled block, for nq queries: scores [nq][max_blocks] f32 for blocks 0..n_bid of each (steps I32 [nq][4] = {pos, n_kv, n_bid, width});
    /// q_idx f32 [nq][idx_n_head][idx_dim] already normed and rotated; pooled rows at pooled + b * pooled_stride, the incomplete tail block n_bid scoring the
    /// `dead` key. score = sum over the heads of relu(dot(key, q_h)), and the tail block, when it has cells (n_kv % idx_block != 0), adds 1e9.
    Op<const QsaBlockScoresArgs&> qsa_block_scores = nullptr;
    /// The selection: for each query the `width` cells (steps[3]) of the blocks with the largest scores, each block counting its cells (idx_block, the tail
    /// block n_kv - n_bid * idx_block; it is always selected, whatever its score), ties between blocks to the lowest index and the cells of the boundary block lowest first; the cells are written
    /// ASCENDING into ids [nq][cap] (cap >= the largest width). A query with n_kv <= width selects every cell.
    /// `counts` (I32 [nq], or an empty span: not written) gets each query's number of selected cells, min(n_kv, width), which is the count the attention reads
    /// at the head of its selection row, so a step needs no write of it from the host (for one query, counts is the selection row's first word and ids the rest).
    Op<const QsaBlockTopkArgs&> qsa_block_topk = nullptr;
    /// qsa_block_topk for nq queries into the attention's rows, in ONE dispatch: `sel` is I32 [nq][1 + cap], row q = [its cell count | its selected cells ascending] (the layout qsa_attend_splitk reads).
    /// The same shader as qsa_block_topk, so the cells and counts are those of nq calls of it with ids = sub(sel, q * (1 + cap) + 1) and counts = sub(sel, q * (1 + cap)).
    Op<const QsaTopkSelArgs&> qsa_topk_sel = nullptr;
    /// A layer's STQ-Trellis experts, one dispatch an op across all of them (see StqExpertsArgs).
    Op<const StqExpertsArgs&> stq_experts = nullptr;
    /// A layer's routing plan built on the device (see MoePlanArgs): the experts' tables without the host.
    Op<const MoePlanArgs&> moe_plan = nullptr;
    /// The coded experts of a layer (see MoeExpertsArgs), and the coding pass they start with (see MoeCodeArgs).
    Op<const MoeCodeArgs&> moe_code = nullptr;
    Op<const MoeExpertsArgs&> moe_experts = nullptr;
    /// A block drafter's two-tap grouped dynamic convolution along a block's rows (DFlash 2): with groups = n / group,
    ///   out[t][c] = (base[0][c] + dyn[t][c / group]) * x[t][c] + (base[1][c] + dyn[t][groups + c / group]) * x[t - 1][c]     (the second term is absent at t = 0)
    /// x and out f32 [rows][n]; dyn f32, rows `ld_dyn` floats apart (at least 2 * groups); base f32 [2][n]. Every sum and every product is rounded in turn (no fused
    /// multiply-add): the drafts it shapes are verified exactly, so only the repeatability across devices matters. `add`: out += that (the sum after the result's own rounding).
    /// n is a multiple of group.
    Op<const DynConv2Args&> dyn_conv2 = nullptr;
    /// The `top` (1 to 16) largest of each row of f32 logits [rows][n], best first, the lower index first among equals, a NaN never listed: ids (I32) and scores (f32), [rows][top];
    /// a row with fewer entries than `top` ends with id -1 and score -inf. `scratch` is f32 [row_topk_scratch_floats]: the ops allocate nothing.
    Op<const RowTopkArgs&> row_topk = nullptr;
    /// dst[r * dst_stride + i] = src[r * src_stride + i] for r < rows, i < n (f32): a strided copy in ONE dispatch, where a copy of each row was a command each (the first half of each head's row of the
    /// gated query, rows x 2 head_dim, is rows copies a layer). The values are moved, not computed: exact. The spans may start anywhere; dst and src must not overlap.
    Op<Span, Span, int, int, int, int> copy_rows = nullptr;   ///< dst, src, rows, n, dst_stride, src_stride
    /// The shared expert's tail and the stack write in one dispatch (see SharedWriteArgs): four ops (scale, hc_write, add, hc_write) of a layer's second half, the same bits.
    Op<const SharedWriteArgs&> shared_write = nullptr;
};

/// The scratch of row_topk, in f32 elements: each row is cut in chunks whose best `top` are kept, then merged.
size_t row_topk_scratch_floats(int rows, int n, int top);

/// How much of the op table a backend fills.
struct OpsSummary {
    int implemented = 0;
    int total = 0;
    std::vector<std::string> missing;   ///< the names of the null fields, in table order
    std::string note;                   ///< Backend::ops_note: said in place of the missing names
};
OpsSummary summarize_ops(const OpTable& t);
/// The names of every field of the op table, in table order: the vocabulary a workload names its ops in.
const std::vector<std::string>& op_table_names();
int ops_implemented(const OpTable& t);
std::vector<const char*> ops_missing(const OpTable& t);

/// One opened device. Every call returns an Outcome; none throws.
///
/// Three contracts hold for every backend; tests/backend/device_contract_test.cpp states each as a test on the recording device
/// (tests/backend/recording_backend.hpp), which counts a breach of each.
///
/// Buffer lifetime. A Buffer or HostBuffer must outlive all queued work that uses it, and the CALLER guarantees it: it holds the
/// buffer until an Event recorded after that work, on the queue that runs it, has completed, then frees it. A device does not defer
/// a free and does not check one; freeing under queued work is a defect of the caller, and work still queued then fails.
///
/// Event failure. See Event: a failed submit fails its events and everything chained to them; a wait returns the error.
///
/// Destroy order. Events are destroyed before the queue they were recorded on, queues before the device. (A queue's destructor does
/// not wait for its work: the caller waits on an event first.) The reverse is a defect, not a supported order.

/// The NVFP4 experts' kernel. Plain: the grouped shaders, with expert_rows and shuffle_tree. Fp16: cooperative matrices of fp16 with f32 sums (moe_experts). Tile: the same decomposition without
/// matrix hardware, not built yet. Auto: Fp16 where the device and the experts' shape allow it, else Plain, and the report says why. Fp16 and Tile add in another order than Plain: a pair's bits do
/// not depend on its group, but they are not Plain's. Asked for by name and not possible: refused with the reason, never another kernel.
enum class ExpertKernel { Plain, Auto, Fp16, Tile };

/// Kernel forms a device may run in place of its plain ones for a few ops: different work decompositions with the SAME arithmetic, so every output is the plain form's bit for bit (the tests hold
/// it), except for expert_kernel. All off by default: which are faster is a measurement on the device (tests/backend/vulkan_microbench.cpp), not a property of the format. A device that has none of
/// them refuses.
struct KernelChoices {
    /// NVFP4 expert gate/up and down: several weight rows a workgroup (4 or 8; 0 = one row, the plain form), a group of one pair run as the per-pair kernel, the FP4 value by arithmetic, and the
    /// activation row staged once in shared memory. The plain form for a shape the variant does not suit (MXFP8, a workgroup the device cannot run).
    int expert_rows = 0;
    bool dense_rows = false;     ///< the BF16 matvec: four rows a workgroup
    /// The dense matvecs of a window (matvec_i8_rows, matvec_fp8_rows, matvec_bf16 through matvec_tokens, and the int8 head) with a workgroup a matrix row for 16 tokens instead of a (row, token):
    /// a weight word is loaded and decoded once for the 16 tokens, which keep an accumulator each, the same split of the words, the same order of additions and the same tree as the plain form, so
    /// every token's result is the plain form's bit for bit. One token still runs the plain form. A device whose workgroup or shared memory is smaller refuses it by name. Not combined with dense_rows.
    /// MEASURED on the GB10 (4191 ids, option off against on): chunk 16 62.45 against 64.80 tok/s (a loss of 9 ms a window), chunk 128 82.01 against 70.46 (a gain of 256 ms a window), and a window of 2 to 8 rows
    /// (a drafting window) 16 to 19 ms slower. So this is a form for WHOLE BLOCKS of 16 tokens from a measured number of rows on, never for a remainder or a drafting window (they run the plain form better); until
    /// the planner does that (the least rows from the bench of tests/backend/vulkan_dense_tokens_test.cpp) it stays an option, off, and is not to be given to a window of fewer than 128 rows.
    bool dense_tokens = false;
    /// The 64-lane reduction tree's low levels through subgroup shuffles instead of shared memory and barriers, in the expert and BF16 variants above. Used only on a device whose compute subgroups
    /// are always 32 lanes wide with relative shuffles; elsewhere (8, 16 or 64 lanes, or a width that varies) the shared-memory tree runs: the same bits.
    bool shuffle_tree = false;
    /// Decode attention's partials with an invocation a (cell, query head) instead of a cell (a 512-lane workgroup, ~31 KiB of shared memory): the same sums in the same order. A device whose
    /// workgroups or shared memory are smaller runs the plain attention, and the report says which limit.
    bool attend_lanes = false;
    /// In a command batch, a command is ordered after the ones before it only where it conflicts with them (it reads or writes what one wrote, or writes what one read), not after every one of them:
    /// independent commands overlap on the device. The same results bit for bit. Needs command batching (without it every command is its own submit and its barrier stays).
    bool hazard_barriers = false;
    /// The argmax over a long row (the vocabulary) in two stages on many workgroups instead of one: the same index (the lowest of the greatest value, NaN never), a shorter scan.
    bool argmax_split = false;
    /// The router's top-k by rank (every expert counts the ones that beat it) instead of k passes of a barrier tree: the same ids and weights bit for bit, a far shorter dependent chain.
    bool route_rank = false;
    /// The experts' activation rounding (quantize_q8_0's f32 output) with a lane an element instead of a thread a block of 32: the same bits for every finite input.
    bool act_lanes = false;
    /// The fused forms of ops that were several dispatches: hc_read's four norms as one and its scale + silu as one (HcReadArgs::fuse), and the shared expert's tail (scale, hc_write over zero, add,
    /// hc_write) as the one op shared_write. Every element's operations keep their order and rounding, so the output is the unfused ops' bit for bit; the unfused forms are the A/B of the same build.
    bool fusion = false;
    /// The decode step submits what it has recorded after every this many layers (0: one submit a step), so the device starts on the first layers while the host records the rest: the commands, their
    /// order and the results are the same. Needs command batching.
    int flush_layers = 0;
    /// The token's n-gram rows are read while the first layers run (the step is submitted up to the n-gram block, the host hashes and reads the rows meanwhile): the same commands and bits. Needs batching.
    bool ple_late = false;
    /// dense_tokens runs only for a matvec over at least this many activation rows (a prompt chunk), never for fewer (a decode step is one row, a drafting window 2 to 16): measured on the GB10 the
    /// 16-token form loses below about 64 rows and wins from 128. 2 is "every window of more than one token". The same bits either way; the plain form runs for the fewer rows.
    int dense_tokens_min_rows = 2;
    /// The dense products of a window (the int8, the FP8 and the BF16 rows of a matrix against the window's activation rows) on fp16 cooperative matrices: the activations are coded into fp16
    /// values and one scale a token, the weights are decoded to fp16 once a workgroup (the BF16 rows are divided by the scale the workgroup makes), and the product is a workgroup a 64
    /// matrix rows and 128 tokens. NOT exact: the cooperative matrix adds the K values in the order the hardware chooses, so a row's bits are not the plain matvec's. Grouping-invariant: a
    /// token's result does not depend on the other tokens of its window or on its place in it. A device without a usable fp16 cooperative-matrix shape runs the plain form, and the report says
    /// why. Needs a K a multiple of 128; other K runs the plain form.
    bool dense_matrix = false;
    /// dense_matrix runs only for a matvec over at least this many activation rows (a prompt chunk), never for fewer (a decode step is one row, a drafting window 2 to 16): the plain form
    /// runs for the fewer rows. 32 is the least number of rows the form is meant for.
    int dense_matrix_min_rows = 32;
    /// The head's whole-number product on int8 cooperative matrices (head_i8_matrix.comp): the activations are rounded to int8 a token (w8a8_quantize.comp), the weights are the int8 codes of the head's plane,
    /// and the sum of a row and a token is an int32 the cooperative matrices compute. EXACT: an int32 sum is the same in any order, so every result is the plain kernel's bit for bit, and the two float
    /// products at the end are the plain kernel's, in its order. A device without an int8 matrix shape with an int32 result runs the plain form, and the report says why. Needs a K a multiple of the
    /// shape's K; other K runs the plain form.
    bool int8_matrix = false;
    /// int8_matrix runs only for a head over at least this many activation rows (a prompt chunk), never for fewer (a decode step is one row): the plain form runs for the fewer rows. 32 is the least number of
    /// rows the form is meant for.
    int int8_matrix_min_rows = 32;
    ExpertKernel expert_kernel = ExpertKernel::Plain;
    /// The fp16 expert kernel: a tile's products start only when the tile before has its sum, instead of in the order the driver likes. The same bits; for timing. Not used by the plain kernel.
    bool expert_ordered = false;
    /// The coded experts of ONE TOKEN (moe_experts_one.comp): a workgroup reads a row's whole weight in one round trip (an invocation a block of 64 values of it), where the fp16 kernel walks the
    /// n_in values in steps of 128 with a load, a barrier and a product each. Only for a call with ONE activation row (a decode step): the activation of a pair is its own row of the codes, so a
    /// group of several pairs would read the weights once a pair. NOT exact: the sums are added in another order, so the last bits are the other kernels' no (the error against double is no larger).
    /// Off by default: which is faster is a measurement on the device.
    bool expert_one_token = false;
    /// The experts the kernel would run on, for expert_kernel's check: 0 and 0 when the caller has none yet (the op then checks them).
    ExpertFormat expert_format = ExpertFormat::Nvfp4;
    int expert_n_embd = 0, expert_n_ff = 0;
};

/// Sets the field of KernelChoices called `name` (the names in its table, or "all" of them with value 0; expert_kernel is not one: it has an option of its own) to `value` (a switch: 0 off, anything else on; expert_rows takes 0, 4 or 8 and flush_layers
/// a count). False for a name that is not a field; `valid` then holds the names that are.
inline bool set_kernel_field(KernelChoices& c, const std::string& name, int value, std::string* valid = nullptr) {
    struct Field { const char* name; bool* flag; int* count; };
    const Field fields[] = {{"expert_rows", nullptr, &c.expert_rows}, {"dense_rows", &c.dense_rows, nullptr}, {"dense_tokens", &c.dense_tokens, nullptr}, {"shuffle_tree", &c.shuffle_tree, nullptr},
                            {"attend_lanes", &c.attend_lanes, nullptr}, {"hazard_barriers", &c.hazard_barriers, nullptr}, {"argmax_split", &c.argmax_split, nullptr}, {"route_rank", &c.route_rank, nullptr},
                            {"act_lanes", &c.act_lanes, nullptr}, {"fusion", &c.fusion, nullptr}, {"flush_layers", nullptr, &c.flush_layers}, {"ple_late", &c.ple_late, nullptr},
                            {"expert_ordered", &c.expert_ordered, nullptr}, {"dense_matrix", &c.dense_matrix, nullptr}, {"expert_one_token", &c.expert_one_token, nullptr},
                            {"int8_matrix", &c.int8_matrix, nullptr}};
    std::string names;
    bool found = false;
    for (const Field& f : fields) {
        names += std::string(names.empty() ? "" : ", ") + f.name;
        if (name != f.name && !(name == "all" && value == 0)) continue;   // "all" with 0: every field off
        if (f.count != nullptr) *f.count = value;
        else *f.flag = value != 0;
        found = true;
    }
    if (!found && valid != nullptr) *valid = names + ", all";
    return found;
}

/// The diagnostic switch (model_run --kernels-off): `list` is comma-separated names of KernelChoices fields, or "all"; each is turned off. An unknown name is an error that lists the valid ones.
inline Outcome kernel_choices_off(KernelChoices& c, const std::string& list) {
    size_t from = 0;
    while (from <= list.size() && !list.empty()) {
        size_t to = list.find(',', from);
        if (to == std::string::npos) to = list.size();
        const std::string name = list.substr(from, to - from);
        std::string valid;
        if (!set_kernel_field(c, name, 0, &valid)) return {false, "--kernels-off: '" + name + "' is not a kernel choice; the names are: " + valid};
        from = to + 1;
    }
    return {};
}

/// The least time the host waits for an event of a device before it calls the work stuck (Device::host_wait_bound_ns).
inline constexpr uint64_t kHostWaitLeastNs = 10'000'000'000ull;

class Device {
public:
    virtual ~Device() = default;
    virtual const DeviceDesc& desc() const = 0;
    /// How long the host waits for one of this device's events before it is an error (the hand-off, the expert stream, the layer ring): THE one value for all of them. As long as the device's own
    /// sync() waits and never under kHostWaitLeastNs, so that a slow device that is working is not given up by one wait while another would still wait for it. A lost device does not take this
    /// long: its driver says so and the wait returns at once.
    virtual uint64_t host_wait_bound_ns() const { return kHostWaitLeastNs; }
    /// Selects kernel forms (see KernelChoices); returns what the device will run, in words, in `report` (the fallbacks named). A device without any refuses.
    virtual Outcome select_kernels(const KernelChoices&, std::string* report = nullptr) { (void) report; return {false, "this device has no alternative kernel forms"}; }
    /// The forms this device runs by default, with no option given: those a table of proven forms names, as far as the device's own limits and features take them. `why` says, for each form that is
    /// not on, why not (not proven yet, or the limit that stops it). Chosen by what the device reports, never by its name. A device without alternative forms returns none.
    virtual KernelChoices default_kernels(std::string* why = nullptr) const { if (why != nullptr) why->clear(); return {}; }
    /// Whether the selected plan runs the NVFP4 experts through moe_experts (KernelChoices::expert_kernel Fp16, or Auto where it was possible).
    virtual bool coded_experts() const { return false; }
    /// The most pairs of one expert that kernel takes in a group (ExpertBanks::group_max); 0 where it is not selected. A group's weights are read and decoded once, so wide groups are what a long
    /// prompt chunk gains by; the plain kernels take 16.
    virtual int coded_group_max() const { return 0; }
    /// What really ran since the device was opened (or since the counts were cleared): one line `ran: <shader module> <dispatches>` for every shader that was dispatched, and a last line `ran: total <n>`.
    /// A device that does not count says so by an empty text. A script compares it with the plan (`kernels:` line) so that a form that fell back silently shows as the plain shader's count.
    virtual std::string kernels_ran() const { return {}; }
    virtual Outcome alloc(uint64_t bytes, bool host_visible, Buffer& out) = 0;
    virtual void free(Buffer&) = 0;
    virtual Outcome upload(const Buffer&, uint64_t offset, const void* src, uint64_t bytes, Queue&) = 0;
    virtual Outcome download(const Buffer&, uint64_t offset, void* dst, uint64_t bytes, Queue&) = 0;
    virtual Queue& queue() = 0;
    virtual Outcome sync() = 0;       ///< every queued op done
    /// Command batching: with it on, the dispatches, copies and fills queued on the device's own queue are not submitted one by one but gathered into one command buffer (a barrier
    /// between commands), and an event recorded on the queue rides on the batch's submission; the batch is submitted by flush(), and by anything that makes the host wait for the device
    /// (sync, a download or upload, an event's wait or poll) or a wait the queue itself makes for an event. The results are the immediate ones, bit for bit. A device that does not
    /// batch refuses, and its ops run as before.
    virtual Outcome set_batching(bool) { return {false, "this device does not batch commands"}; }
    /// Submits what batching has gathered on `queue` now, so the device starts on it while the host does other work. No work gathered, or no batching: nothing happens.
    virtual Outcome flush(Queue&) { return {}; }
    virtual const OpTable& ops() const = 0;
    virtual bool can_record() const { return false; }
    virtual Outcome record_begin(Queue&) { return {false, "this backend records nothing"}; }
    virtual Outcome record_end(Queue&, std::unique_ptr<Recording>&) { return {false, "this backend records nothing"}; }
    /// Submits a recording once: the same ops on the buffers' current contents. A recording holds the buffers, not their values.
    virtual Outcome replay(Queue&, Recording&) { return {false, "this backend records nothing"}; }

    /// A copy queue beside the compute queue.
    virtual Outcome make_queue(std::unique_ptr<Queue>& out, QueuePriority priority = QueuePriority::Normal) = 0;
    /// Pinned host memory; falls back with device_readable = false and says why.
    virtual Outcome alloc_host(uint64_t bytes, HostBuffer& out) = 0;
    /// An existing host arena made device-readable.
    virtual Outcome register_host(void* ptr, uint64_t bytes, HostBuffer& out) = 0;
    virtual void free_host(HostBuffer&) = 0;
    virtual Outcome copy_async(Queue&, const Buffer& dst, uint64_t off, const HostBuffer& src, uint64_t src_off, uint64_t bytes) = 0;
    virtual Outcome copy_async(Queue&, const HostBuffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) = 0;
    virtual Outcome copy_async(Queue&, const Buffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) = 0;
    /// Fills `bytes` of the buffer from `off` with the 32-bit `value` repeated; `off` and `bytes` are multiples of 4. The work is in the
    /// queue's order. The default writes the pattern through upload; a backend with a fill command overrides it.
    virtual Outcome fill_async(Queue&, const Buffer& dst, uint64_t off, uint64_t bytes, uint32_t value);
    /// A host buffer as a device operand of the ops, with no copy: the memory the device reads and writes where it is. A backend over a
    /// vendor runtime maps a registered host allocation to the device's pointer for it; one over a portable graphics API uses its
    /// imported or host-visible memory. `out` is released through free_host of the host buffer, never free().
    virtual Outcome host_as_buffer(const HostBuffer&, Buffer&) { return {false, "this backend cannot use host memory as an operand"}; }
    /// Whether a buffer's device address can be had (and an op can read a buffer by it): the one-dispatch form of the banked expert ops.
    virtual bool can_address_buffers() const { return false; }
    /// The device address of the first byte of a buffer; only when can_address_buffers.
    virtual Outcome buffer_address(const Buffer&, uint64_t& /*address*/) { return {false, "this backend cannot give a buffer's device address"}; }
    /// A point in the queue's order.
    virtual Outcome record(Queue&, std::unique_ptr<Event>& out) = 0;
    /// The queue's later work waits for the event on the device side, without blocking the host.
    virtual Outcome wait(Queue& q, const Event&) = 0;
    /// An event the host completes later and the queue waits on.
    virtual Outcome signal_from_host(Queue& q, std::unique_ptr<Event>& out) = 0;
};

/// One way to run on devices: it lists them cheaply and opens one.
class Backend {
public:
    virtual ~Backend() = default;
    virtual const char* name() const = 0;                          ///< the word the switch takes
    virtual Outcome enumerate(std::vector<DeviceDesc>& out) = 0;   ///< cheap: no device object, no memory
    virtual Outcome open(int index, std::unique_ptr<Device>& out) = 0;
    /// The element formats the ops of this backend take, by name ("f32", "f16", "q8_0", "i32"): what a model's weights and caches may be.
    virtual std::vector<std::string> supported_formats() const { return {}; }
    /// What a real model pack still needs on this backend beyond its ops, in words for the refusal that says no model runs
    /// on it yet; empty when the backend has nothing to add.
    virtual std::string real_pack_needs() const { return ""; }
    /// Why the ops this backend lacks are no gap, where its models do not run on the table; empty: the list names them.
    virtual std::string ops_note() const { return ""; }
};

}  // namespace basalt::backend

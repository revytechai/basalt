// src/backend/vulkan/vk_ops_common.hpp - what the op files share: argument checks, tensors bound as windows, dispatch sizes.
//
// Element offsets travel in the push constants, so a span may start anywhere in its buffer and no descriptor offset has to meet the
// device's alignment; a tensor above one binding's range is bound as windows of whole rows (Rows, window_of).
#pragma once

#include "vk_common.hpp"
#include "vk_device.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::backend::vulkan_detail::ops_detail {

constexpr uint32_t kBytesPerF32 = 4;
constexpr uint32_t kBytesPerF16 = 2;
constexpr uint32_t kBytesPerI32 = 4;
constexpr uint64_t kQ8BlockElems = 32, kQ8BlockBytes = 34;   // ggml's block_q8_0
constexpr uint64_t kWordBytes = 4;                            // a window starts and ends on whole words (f16 and Q8_0 are read in words)

/// The dtypes an argument may be, as bits.
enum Allow : uint32_t { kF32 = 1, kF16 = 2, kI32 = 4, kQ8 = 8 };
inline uint32_t allow_bit(Dtype t) {
    switch (t) {
    case Dtype::F32: return kF32;
    case Dtype::F16: return kF16;
    case Dtype::I32: return kI32;
    case Dtype::Q8_0: return kQ8;
    default: return 0;
    }
}
inline const char* dtype_name(Dtype t) {
    switch (t) {
    case Dtype::F32: return "f32";
    case Dtype::F16: return "f16";
    case Dtype::I32: return "i32";
    case Dtype::Q8_0: return "q8_0";
    case Dtype::BF16: return "bf16";
    case Dtype::U8: return "u8";
    }
    return "?";
}
/// Bytes of `elements` of a dtype (Q8_0: whole blocks).
inline uint64_t bytes_of(Dtype t, uint64_t elements) {
    switch (t) {
    case Dtype::U8: return elements;
    case Dtype::F16:
    case Dtype::BF16: return elements * kBytesPerF16;
    case Dtype::Q8_0: return elements / kQ8BlockElems * kQ8BlockBytes;
    default: return elements * kBytesPerF32;
    }
}

inline VulkanDevice& vk(Device& d) { return static_cast<VulkanDevice&>(d); }
inline VulkanQueue& vq(Queue& q) { return static_cast<VulkanQueue&>(q); }
inline uint32_t ceil_div(uint64_t a, uint64_t b) { return (uint32_t) ((a + b - 1) / b); }

/// `need` elements from the span's offset on do not end inside the buffer. An element takes a byte or more, so neither number may be above the bytes; the sums made of them afterwards cannot wrap.
inline bool past_buffer(const Span& s, uint64_t need) {
    return s.offset > s.buf.bytes || need > s.buf.bytes || bytes_of(s.dtype, s.offset + need) > s.buf.bytes;
}

/// The span holds `need` elements, they lie inside its buffer, and the buffer is a live one of this device: its binding.
inline Outcome bind_inside(VulkanDevice& dev, const char* op, const char* arg, const Span& s, uint64_t need, Binding& out) {
    const std::string who = std::string(op) + ": " + arg;
    if (s.count < need) return {false, who + " holds " + std::to_string(s.count) + (s.dtype == Dtype::U8 ? " bytes, needs " : " elements, needs ") + std::to_string(need)};
    if (past_buffer(s, need)) return {false, who + " reaches past its buffer"};
    const Outcome o = dev.binding_of(s.buf, out);
    return o.ok ? o : Outcome{false, who + ": " + o.why};
}

/// A span must be of an allowed dtype, inside its buffer, and a live buffer of this device that one binding can hold (a tensor
/// above maxStorageBufferRange is only taken by the ops that bind it in windows); the reason names the op and the argument.
inline Outcome check_span(VulkanDevice& dev, const char* op, const char* arg, const Span& s, uint64_t need_count, Binding& out,
                          uint32_t allow = kF32, bool windowed = false) {
    if (!(allow & allow_bit(s.dtype))) {
        std::string names;
        for (const auto& p : {std::pair<uint32_t, Dtype>{kF32, Dtype::F32}, {kF16, Dtype::F16}, {kI32, Dtype::I32}, {kQ8, Dtype::Q8_0}})
            if (allow & p.first) names += (names.empty() ? "" : " or ") + std::string(dtype_name(p.second));
        return {false, std::string(op) + ": " + arg + " is " + dtype_name(s.dtype) + ", not " + names};
    }
    if (s.dtype == Dtype::Q8_0 && (s.offset % kQ8BlockElems != 0 || need_count % kQ8BlockElems != 0))
        return {false, std::string(op) + ": " + arg + " is Q8_0: its offset and length must be multiples of 32"};
    if (Outcome o = bind_inside(dev, op, arg, s, need_count, out); !o.ok) return o;
    if (!windowed) {
        if (s.offset + need_count > UINT32_MAX) return {false, std::string(op) + ": " + arg + " is past the 32-bit element index of the shaders"};
        if (bytes_of(s.dtype, s.offset + need_count) > dev.limits().maxStorageBufferRange)
            return {false, std::string(op) + ": " + arg + " is above maxStorageBufferRange (" + std::to_string(dev.limits().maxStorageBufferRange) +
                               " bytes); this op does not bind a tensor in windows"};
    }
    return {};
}

/// A U8 span of whole bytes the shaders read as 32-bit words: it starts on a word and one binding can hold all of it (no windows).
inline Outcome check_bytes(VulkanDevice& dev, const char* op, const char* arg, const Span& s, uint64_t need, Binding& out) {
    if (s.dtype != Dtype::U8) return {false, std::string(op) + ": " + arg + " is " + dtype_name(s.dtype) + ", not u8"};
    if (s.offset % kWordBytes != 0) return {false, std::string(op) + ": " + arg + " must start on a multiple of 4 bytes"};
    if (Outcome o = bind_inside(dev, op, arg, s, need, out); !o.ok) return o;
    if (s.offset + need > dev.limits().maxStorageBufferRange || s.offset + need > UINT32_MAX)
        return {false, std::string(op) + ": " + arg + " is above one binding's range (" + std::to_string(dev.limits().maxStorageBufferRange) +
                           " bytes): hand the op a bank of fewer blobs"};
    return {};
}

/// The shape of a paged cache's banks (KvBanks): at most kMaxKvBanks, as many of k as of v, whole pages, every bank but the last holding exactly
/// pages_per_bank of them (so a page's bank is page / pages_per_bank). Each bank's own dtype and binding are checked where it is bound.
inline Outcome check_banks(const char* op, const KvBanks& kb, uint64_t page_vals) {
    const std::string who = op;
    if (kb.k.empty() || kb.k.size() != kb.v.size()) return {false, who + ": the banks need as many v banks as k banks, at least one (k " + std::to_string(kb.k.size()) + ", v " + std::to_string(kb.v.size()) + ")"};
    if (kb.k.size() > (size_t) kMaxKvBanks) return {false, who + ": " + std::to_string(kb.k.size()) + " banks, at most " + std::to_string(kMaxKvBanks) + " (use larger banks)"};
    if (kb.pages_per_bank < 1) return {false, who + ": pages_per_bank must be positive"};
    for (size_t b = 0; b < kb.k.size(); ++b) {
        const uint64_t want = (uint64_t) kb.pages_per_bank * page_vals, n = kb.k[b].count;
        const bool last = b + 1 == kb.k.size();
        if (kb.v[b].count != n || n == 0 || n % page_vals != 0 || n > want || (!last && n != want))
            return {false, who + ": bank " + std::to_string(b) + " holds " + std::to_string(n) + " values (v " + std::to_string(kb.v[b].count) + "), pages_per_bank " + std::to_string(kb.pages_per_bank) +
                               " of " + std::to_string(page_vals) + " values needs " + (last ? "a whole number of pages up to that" : "exactly that many") + " per bank"};
    }
    return {};
}

/// A BF16 span (16-bit halves the shaders read out of 32-bit words, an element offset of any parity): inside its buffer, one binding.
inline Outcome check_bf16(VulkanDevice& dev, const char* op, const char* arg, const Span& s, uint64_t need, Binding& out) {
    if (s.dtype != Dtype::BF16) return {false, std::string(op) + ": " + arg + " is " + dtype_name(s.dtype) + ", not bf16"};
    if (Outcome o = bind_inside(dev, op, arg, s, need, out); !o.ok) return o;
    const uint64_t end_bytes = (s.offset + need) * 2;
    if (end_bytes > dev.limits().maxStorageBufferRange || s.offset + need > UINT32_MAX)
        return {false, std::string(op) + ": " + arg + " is above one binding's range (" + std::to_string(dev.limits().maxStorageBufferRange) + " bytes)"};
    return {};
}

/// A tensor of `rows` rows of `row_len` elements that the op may bind as several windows of whole rows: when it fits one
/// binding there is one window, the whole tensor.
struct Rows {
    Span s;
    uint64_t rows = 0, row_len = 0;
    uint64_t base_bytes = 0, row_bytes = 0, unit = 1;   ///< `unit`: bytes per element (f32, f16), or 1 for Q8_0 whose offsets are bytes
    bool whole = true;                                   ///< fits one binding
    Binding binding;
    uint64_t rows_per_window = 0;
};

inline uint64_t base_end_bytes(const Rows& r, uint64_t rows) { return r.base_bytes + rows * r.row_bytes; }

struct Window {
    Binding b;
    uint64_t delta = 0;   ///< from the window's start to the first row asked for: elements, or bytes for Q8_0
};

/// Whether the rows fit one binding (`whole`), and else how many whole rows a window holds; out.base_bytes, row_bytes and rows are set
inline Outcome plan_windows(VulkanDevice& dev, const char* op, const char* arg, uint64_t rows, Rows& out) {
    const uint64_t range = dev.limits().maxStorageBufferRange;
    const uint64_t align = std::max<uint64_t>(dev.limits().minStorageBufferOffsetAlignment, kWordBytes);
    out.whole = base_end_bytes(out, rows) <= range;
    if (out.whole) {
        out.rows_per_window = std::max<uint64_t>(rows, 1);
        return {};
    }
    // a window holds whole rows and starts on the device's offset alignment, which may put it up to `align` bytes early
    out.rows_per_window = out.row_bytes == 0 || range <= align ? 0 : (range - align) / out.row_bytes;
    if (out.rows_per_window == 0)
        return {false, std::string(op) + ": " + arg + ": one row is " + std::to_string(out.row_bytes) + " bytes, above maxStorageBufferRange (" + std::to_string(range) + ")"};
    return {};
}

inline Outcome plan_rows(VulkanDevice& dev, const char* op, const char* arg, const Span& s, uint64_t rows, uint64_t row_len, Rows& out,
                         uint32_t allow = kF32 | kF16) {
    out.s = s;
    out.rows = rows;
    out.row_len = row_len;
    out.base_bytes = bytes_of(s.dtype, s.offset);
    out.row_bytes = bytes_of(s.dtype, row_len);
    out.unit = s.dtype == Dtype::Q8_0 ? 1 : bytes_of(s.dtype, 1);
    Outcome o = check_span(dev, op, arg, s, rows * row_len, out.binding, allow, true);
    if (!o.ok) return o;
    return plan_windows(dev, op, arg, rows, out);
}

inline Outcome window_of(VulkanDevice& dev, const Rows& r, uint64_t first_row, uint64_t n_rows, Window& out) {
    if (r.whole) {   // the whole tensor is one binding
        out.b = r.binding;
        out.delta = (r.base_bytes + first_row * r.row_bytes) / r.unit;
        return {};
    }
    const uint64_t range = dev.limits().maxStorageBufferRange;
    const uint64_t align = std::max<uint64_t>(dev.limits().minStorageBufferOffsetAlignment, kWordBytes);
    const uint64_t byte_start = r.base_bytes + first_row * r.row_bytes;
    const uint64_t byte_end = byte_start + n_rows * r.row_bytes;
    const uint64_t win_start = byte_start / align * align;
    const uint64_t len = align_up(byte_end, kWordBytes) - win_start;
    if (len > range) return {false, "a window of " + std::to_string(len) + " bytes is above maxStorageBufferRange"};
    out.b = r.binding;
    out.b.offset += win_start;
    out.b.range = len;
    out.delta = (byte_start - win_start) / r.unit;
    return {};
}

/// Rows of a U8 span (unit one byte) or of a BF16 span (unit two bytes: a window starts on a half, any parity) bound as windows of whole rows
/// when they are above one binding, as plan_rows does for f32, f16 and Q8_0: fills the Rows that window_of reads. U8 rows start and end on
/// whole words (the shaders read words).
inline Outcome plan_raw_rows(VulkanDevice& dev, const char* op, const char* arg, const Span& s, Dtype want, uint64_t rows, uint64_t row_len, Rows& out) {
    if (s.dtype != want) return {false, std::string(op) + ": " + arg + " is " + dtype_name(s.dtype) + ", not " + dtype_name(want)};
    out.s = s;
    out.rows = rows;
    out.row_len = row_len;
    out.unit = want == Dtype::BF16 ? 2 : 1;
    out.base_bytes = s.offset * out.unit;
    out.row_bytes = row_len * out.unit;
    if (want == Dtype::U8 && (s.offset % kWordBytes != 0 || row_len % kWordBytes != 0))
        return {false, std::string(op) + ": " + arg + " must start on a multiple of 4 bytes and have rows of a multiple of 4"};
    if (s.count < rows * row_len) return {false, std::string(op) + ": " + arg + " holds " + std::to_string(s.count) + " elements, needs " + std::to_string(rows * row_len)};
    if (base_end_bytes(out, rows) > s.buf.bytes) return {false, std::string(op) + ": " + arg + " reaches past its buffer"};
    Outcome o = dev.binding_of(s.buf, out.binding);
    if (!o.ok) return {false, std::string(op) + ": " + arg + ": " + o.why};
    return plan_windows(dev, op, arg, rows, out);
}

/// One span of an op and the number of elements it must hold, by the name of the argument
struct SpanCheck {
    const char* arg;
    const Span& span;
    uint64_t count;
};

/// The spans of an op bound in order into b[0..], each checked for its count; the first refusal is returned
inline Outcome check_spans(VulkanDevice& dev, const char* op, std::initializer_list<SpanCheck> spans, Binding* b) {
    Outcome o;
    size_t i = 0;
    for (const SpanCheck& c : spans) {
        if (o.ok) o = check_span(dev, op, c.arg, c.span, c.count, b[i]);
        ++i;
    }
    return o;
}

/// The three spans of a swiglu (gate, up and out, `n` floats each) bound, in b[0..2]
inline Outcome check_swiglu_spans(VulkanDevice& dev, const char* op, const Span& gate, const Span& up, const Span& out, uint64_t n, Binding* b) {
    Outcome o = check_span(dev, op, "gate", gate, n, b[0]);
    if (o.ok) o = check_span(dev, op, "up", up, n, b[1]);
    if (o.ok) o = check_span(dev, op, "out", out, n, b[2]);
    return o;
}

/// A small region of a buffer: bytes [first, first + len) of `buf` (the per-row scales after a matrix's codes). `unit` is the bytes of
/// one element of the region.
struct Region {
    Buffer buf;
    uint64_t first = 0, len = 0, unit = 1;
};

/// A small region of a buffer (bytes [first, first + len) of a span's buffer, the per-row scales after a matrix's codes) bound on its own: the
/// binding starts on the device's offset alignment at or before `first`; `delta_elems` is the distance to `first` in elements of `unit` bytes.
inline Outcome region_binding(VulkanDevice& dev, const char* op, const char* arg, const Region& region, Binding& out,
                              uint64_t& delta_elems) {
    Outcome o = dev.binding_of(region.buf, out);
    if (!o.ok) return {false, std::string(op) + ": " + arg + ": " + o.why};
    const uint64_t align = std::max<uint64_t>(dev.limits().minStorageBufferOffsetAlignment, kWordBytes);
    const uint64_t start = region.first / align * align, end = align_up(region.first + region.len, kWordBytes);
    if (end - start > dev.limits().maxStorageBufferRange) return {false, std::string(op) + ": " + arg + " is above maxStorageBufferRange"};
    out.offset += start;
    out.range = end - start;
    delta_elems = (region.first - start) / region.unit;
    return {};
}

/// Workgroups for a grid-stride loop over `count` elements.
inline uint32_t groups_for(uint64_t count) { return std::min<uint32_t>(std::max<uint32_t>(ceil_div(count, kWorkgroupSize), 1), kMaxGroupsPerAxis); }

/// One workgroup per row, spread over two axes when the rows outnumber one axis.
inline void row_groups(uint64_t rows, uint32_t& x, uint32_t& y) {
    x = (uint32_t) std::min<uint64_t>(rows, kMaxGroupsPerAxis);
    y = ceil_div(rows, x);
}

/// The `n` rows from row `first` of a span laid out as rows of `stride` values.
inline Span row_window(const Span& s, int first, int n, uint64_t stride) {
    Span r = s;
    r.offset += (uint64_t) first * stride;
    r.count = (uint64_t) n * stride;
    return r;
}

/// The most rows one dispatch of the recurrences and the appends takes: the largest prompt chunk's. Their shaders hold no row in shared memory or registers (a workgroup a row, or a loop over the rows
/// with the state in its buffer), so nothing in them bounds it; it bounds how long one dispatch runs.
constexpr int kMaxDispatchRows = 2048;

/// `each(first, n)` for consecutive windows of at most `limit` rows that cover `rows`, in order; the first failure ends it. The ops that carry state from row to row (the recurrences and the
/// appends) run calls of more rows as windows: the state a window leaves is what the next one reads, so the result is the one dispatch of all the rows.
template <typename Each>
Outcome in_windows(int rows, int limit, Each each) {
    for (int first = 0; first < rows; first += limit) {
        const Outcome o = each(first, std::min(limit, rows - first));
        if (!o.ok) return o;
    }
    return {};
}

}  // namespace basalt::backend::vulkan_detail::ops_detail

namespace basalt::backend::vulkan_detail {
/// Fills the table's fields for the ops of a decoder step (rope, kv_write, attention, matvec_q8_0, embed_gather, add_rms_norm,
/// swiglu, argmax): vk_ops_model.cpp.
void fill_model_ops(OpTable& t);
/// Fills the table's fields for the routed half of a mixture-of-experts layer (moe_route, moe_gate_up_fp4, moe_down_fp4,
/// moe_combine): vk_ops_moe.cpp.
void fill_moe_ops(OpTable& t);
/// Fills the table's fields for the coded NVFP4 experts (moe_code, moe_experts): vk_ops_moe_coded.cpp.
void fill_moe_coded_ops(OpTable& t);
/// "" where the coded experts take blobs of this format and shape, else what does not fit.
std::string coded_experts_shape_refusal(ExpertFormat fmt, int n_embd, int n_ff);
/// Fills the table's fields for the dense formats and the activation rounding (quantize_q8_0, matvec_i8_rows, matvec_fp8_rows,
/// matvec_bf16, head_i8_w8a8, iq4nl_dequant_rows): vk_ops_dense.cpp.
void fill_dense_ops(OpTable& t);
/// The FP8 matvec's arguments: the codes of the matrix, their bf16 scales a row, the activation and the result. The plain form and the
/// cooperative-matrix form both take it.
struct Fp8MatvecArgs {
    Span codes;         ///< U8 [rows][K]
    Span scales;        ///< bf16 [rows]
    Span x;             ///< f32 [tokens][K]
    Span y;             ///< f32 [tokens][rows]
    int rows, K, tokens;
};

/// The dense products of a window of activation rows on fp16 cooperative matrices (KernelChoices::dense_matrix): the int8 rows of a matrix, the
/// FP8 ones and the BF16 ones (vk_ops_dense_matrix.cpp). They are not in the op table: the plain dense matvecs run them when the plan names them.
Outcome dense_matrix_i8_rows(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K, int tokens);
Outcome dense_matrix_fp8_rows(Device& d, Queue& q, const Fp8MatvecArgs& a);
Outcome dense_matrix_bf16_rows(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K, int tokens);
/// What the head's product on int8 cooperative matrices needs of a call: the codes of the weights in windows of whole rows, the row's scales bound apart, the coded activations and the tokens' scales (the
/// scratch the op made), and the results.
struct HeadMatrixCall {
    ops_detail::Rows weights;                            // the codes of the weights, in windows of whole rows
    Binding scales, values, token_scales, y; // the row's scales, the coded activations, the tokens' scales, the results
    uint64_t scales_at = 0;                  // the first row's scale, in elements
    uint64_t y_offset = 0;                   // the first element of the results
    int rows = 0, K = 0, tokens = 0;
};
/// The head's product on int8 cooperative matrices (KernelChoices::int8_matrix, vk_ops_dense_matrix.cpp): the codes of the head's rows in windows of whole rows, the row's scales, the coded
/// activations and the tokens' scales (the scratch the op made) and the results. Not in the op table: the plain head runs it when the plan names the kernel.
Outcome head_i8_matrix_rows(Device& d, Queue& q, const HeadMatrixCall& c);
/// Fills the table's fields for the hyper-connections and the per-layer n-gram block (hc_read, hc_write, ple_block): vk_ops_hc.cpp.
void fill_hc_ops(OpTable& t);
/// Fills the table's fields for the attention half of a sparse-attention layer (qsa_attend_splitk, qsa_merge, qsa_gate_apply): vk_ops_qsa_attend.cpp.
void fill_qsa_attend_ops(OpTable& t);
/// qsa_attend_splitk with an invocation a (cell, query head) (qsa_attend_lanes.comp): the same arguments, bindings and partials, bit for bit. NOT in the op table: no engine path uses it, it is
/// there to be measured against the table's op. Refused on a device whose workgroups are too small for it (qsa_attend_lanes_refusal says which limit; "" where it runs).
Outcome qsa_attend_splitk_lanes(Device& d, Queue& q, const QsaAttendArgs& a);
std::string qsa_attend_lanes_refusal(const VulkanDevice& dev);
/// Fills the table's fields for the gated delta-net's recurrence (gdn_conv_silu_l2, gdn_alpha_beta, gdn_step_norm): vk_ops_gdn.cpp.
void fill_gdn_ops(OpTable& t);
/// Fills the table's fields for the STQ-Trellis experts (stq_prep, stq_rows, stq_finish, stq_swiglu): vk_ops_stq.cpp.
void fill_stq_ops(OpTable& t);
/// Fills the table's fields for a block drafter (dyn_conv2, row_topk): vk_ops_draft.cpp.
void fill_draft_ops(OpTable& t);
/// Fills the table's fields for the sparse-attention layer's cache and block selection (kv_append, idx_key_append_pool, qsa_block_scores, qsa_block_topk):
/// vk_ops_qsa_select.cpp.
void fill_qsa_select_ops(OpTable& t);
}  // namespace basalt::backend::vulkan_detail

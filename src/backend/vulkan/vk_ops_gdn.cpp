// src/backend/vulkan/vk_ops_gdn.cpp - the gated delta-net's recurrence between its projections: the conv with SiLU and the L2 norm, the gates, and the
// delta rule with its closing norm. Each checks its arguments, then makes one dispatch; the arithmetic is in shaders/gdn_*.comp. A window of 1 to 16 rows
// is one call: the rows go in order inside the shader, each seeing what the row before left in the history and the state, and the state is left as the
// last row made it.
#include "vk_ops_common.hpp"

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr int kMaxHeadDim = 128;   // the state's width: one invocation a column

// The last word of ConvPush and StepPush is the variant's that leaves the history or the state in another buffer; the plain shader is given the words before it.
struct ConvPush { uint32_t rows, channels, s, l2_groups, hist_offset, qkv_offset, w_offset, h_offset; float eps; uint32_t out_offset; };
struct AbPush { uint32_t rows, n_embd, h_v, x_offset, wa_offset, wb_offset, dt_offset, a_offset, gate_offset, beta_offset; };
struct StepPush {
    uint32_t rows, h_k, h_v, s, channels, h_offset, gate_offset, beta_offset, z_offset, gamma_offset, y_offset, state_offset;
    float eps;
    uint32_t out_offset;
};
constexpr uint32_t kOutWord = sizeof(uint32_t);

// The span the rows leave what they carry on in, when it is not the one they read it from: as large, and no byte of it the input's.
Outcome check_out(VulkanDevice& dev, const char* op, const char* arg, const Span& out, uint64_t need, const Span& in, Binding& b) {
    const Outcome o = check_span(dev, op, arg, out, need, b);
    if (!o.ok) return o;
    if (out.buf.id == in.buf.id && out.offset < in.offset + need && in.offset < out.offset + need) return {false, std::string(op) + ": " + arg + " overlaps the input it is to leave as it was"};
    return {};
}

Outcome conv_window(Device& d, Queue& q, const GdnConvSiluL2Args& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 1 || a.rows > kMaxDispatchRows) return {false, "gdn_conv_silu_l2: rows must be 1 to " + std::to_string(kMaxDispatchRows)};
    if (a.head_dim < 1 || a.head_dim > kMaxHeadDim) return {false, "gdn_conv_silu_l2: head_dim must be 1 to " + std::to_string(kMaxHeadDim)};
    if (a.channels <= 0 || a.channels % a.head_dim != 0) return {false, "gdn_conv_silu_l2: channels must be a positive multiple of head_dim"};
    if (a.l2_groups < 0 || a.l2_groups > a.channels / a.head_dim) return {false, "gdn_conv_silu_l2: l2_groups must be 0 to channels / head_dim"};
    if (!(a.eps >= 0.0f)) return {false, "gdn_conv_silu_l2: eps must not be negative"};
    const uint64_t C = (uint64_t) a.channels;
    const bool apart = a.history_out.count != 0;
    Binding b[5];
    Outcome o = check_span(dev, "gdn_conv_silu_l2", "history", a.history, C * 3, b[0]);
    if (o.ok) o = check_span(dev, "gdn_conv_silu_l2", "qkv", a.qkv, (uint64_t) a.rows * C, b[1]);
    if (o.ok) o = check_span(dev, "gdn_conv_silu_l2", "conv_w", a.conv_w, C * 4, b[2]);
    if (o.ok) o = check_span(dev, "gdn_conv_silu_l2", "h", a.h, (uint64_t) a.rows * C, b[3]);
    if (o.ok && apart) o = check_out(dev, "gdn_conv_silu_l2", "history_out", a.history_out, C * 3, a.history, b[4]);
    if (!o.ok) return o;
    const ConvPush pc{(uint32_t) a.rows, (uint32_t) a.channels, (uint32_t) a.head_dim, (uint32_t) a.l2_groups, (uint32_t) a.history.offset, (uint32_t) a.qkv.offset,
                      (uint32_t) a.conv_w.offset, (uint32_t) a.h.offset, a.eps, (uint32_t) a.history_out.offset};
    const uint32_t groups = (uint32_t) (a.channels / a.head_dim);
    if (apart) return dev.dispatch(vq(q), ShaderId::GdnConvSiluL2Out, b, 5, &pc, sizeof pc, groups, 1);
    return dev.dispatch(vq(q), ShaderId::GdnConvSiluL2, b, 4, &pc, sizeof pc - kOutWord, groups, 1);
}

Outcome alpha_beta_window(Device& d, Queue& q, const GdnAlphaBetaArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 1 || a.rows > kMaxDispatchRows) return {false, "gdn_alpha_beta: rows must be 1 to " + std::to_string(kMaxDispatchRows)};
    if (a.n_embd <= 0 || a.h_v <= 0) return {false, "gdn_alpha_beta: n_embd and h_v must be positive"};
    if ((uint64_t) a.rows * (uint64_t) a.h_v > (uint64_t) kMaxGroupsPerAxis * kMaxGroupsPerAxis) return {false, "gdn_alpha_beta: too many rows and heads"};
    const uint64_t R = (uint64_t) a.rows;
    Binding b[7];
    Outcome o = check_span(dev, "gdn_alpha_beta", "x", a.x, R * (uint64_t) a.n_embd, b[0]);
    if (o.ok) o = check_bf16(dev, "gdn_alpha_beta", "w_alpha", a.w_alpha, (uint64_t) a.h_v * a.n_embd, b[1]);
    if (o.ok) o = check_bf16(dev, "gdn_alpha_beta", "w_beta", a.w_beta, (uint64_t) a.h_v * a.n_embd, b[2]);
    if (o.ok) o = check_span(dev, "gdn_alpha_beta", "dt", a.dt, (uint64_t) a.h_v, b[3]);
    if (o.ok) o = check_span(dev, "gdn_alpha_beta", "ssm_a", a.ssm_a, (uint64_t) a.h_v, b[4]);
    if (o.ok) o = check_span(dev, "gdn_alpha_beta", "gate", a.gate, R * (uint64_t) a.h_v, b[5]);
    if (o.ok) o = check_span(dev, "gdn_alpha_beta", "beta", a.beta, R * (uint64_t) a.h_v, b[6]);
    if (!o.ok) return o;
    const AbPush pc{(uint32_t) a.rows, (uint32_t) a.n_embd, (uint32_t) a.h_v, (uint32_t) a.x.offset, (uint32_t) a.w_alpha.offset, (uint32_t) a.w_beta.offset,
                    (uint32_t) a.dt.offset, (uint32_t) a.ssm_a.offset, (uint32_t) a.gate.offset, (uint32_t) a.beta.offset};
    uint32_t gx = 0, gy = 0;
    row_groups(R * (uint64_t) a.h_v, gx, gy);
    return dev.dispatch(vq(q), ShaderId::GdnAlphaBeta, b, 7, &pc, sizeof pc, gx, gy);
}

Outcome step_norm_window(Device& d, Queue& q, const GdnStepNormArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 1 || a.rows > kMaxDispatchRows) return {false, "gdn_step_norm: rows must be 1 to " + std::to_string(kMaxDispatchRows)};
    if (a.head_dim < 1 || a.head_dim > kMaxHeadDim) return {false, "gdn_step_norm: head_dim must be 1 to " + std::to_string(kMaxHeadDim)};
    if (a.h_k <= 0 || a.h_v <= 0 || a.h_v % a.h_k != 0) return {false, "gdn_step_norm: h_v must be a positive multiple of h_k"};
    if ((uint32_t) a.h_v > kMaxGroupsPerAxis) return {false, "gdn_step_norm: h_v must be at most " + std::to_string(kMaxGroupsPerAxis)};
    if (!(a.eps >= 0.0f)) return {false, "gdn_step_norm: eps must not be negative"};
    const uint64_t S = (uint64_t) a.head_dim, R = (uint64_t) a.rows, C = (2 * (uint64_t) a.h_k + (uint64_t) a.h_v) * S;
    const bool apart = a.state_out.count != 0;
    Binding b[8];
    Outcome o = check_span(dev, "gdn_step_norm", "state", a.state, S * (uint64_t) a.h_v * S, b[0]);
    if (o.ok) o = check_span(dev, "gdn_step_norm", "h", a.h, R * C, b[1]);
    if (o.ok) o = check_span(dev, "gdn_step_norm", "gate", a.gate, R * (uint64_t) a.h_v, b[2]);
    if (o.ok) o = check_span(dev, "gdn_step_norm", "beta", a.beta, R * (uint64_t) a.h_v, b[3]);
    if (o.ok) o = check_span(dev, "gdn_step_norm", "z", a.z, R * (uint64_t) a.h_v * S, b[4]);
    if (o.ok) o = check_span(dev, "gdn_step_norm", "gamma", a.gamma, S, b[5]);
    if (o.ok) o = check_span(dev, "gdn_step_norm", "y", a.y, R * (uint64_t) a.h_v * S, b[6]);
    if (o.ok && apart) o = check_out(dev, "gdn_step_norm", "state_out", a.state_out, S * (uint64_t) a.h_v * S, a.state, b[7]);
    if (!o.ok) return o;
    const StepPush pc{(uint32_t) a.rows, (uint32_t) a.h_k, (uint32_t) a.h_v, (uint32_t) a.head_dim, (uint32_t) C, (uint32_t) a.h.offset, (uint32_t) a.gate.offset,
                      (uint32_t) a.beta.offset, (uint32_t) a.z.offset, (uint32_t) a.gamma.offset, (uint32_t) a.y.offset, (uint32_t) a.state.offset, a.eps, (uint32_t) a.state_out.offset};
    if (apart) return dev.dispatch(vq(q), ShaderId::GdnStepNormOut, b, 8, &pc, sizeof pc, (uint32_t) a.h_v, 1);
    return dev.dispatch(vq(q), ShaderId::GdnStepNorm, b, 7, &pc, sizeof pc - kOutWord, (uint32_t) a.h_v, 1);
}

// More rows than one dispatch takes run as windows in order: the history and the state a window leaves are what the next one reads, so the result is the all-rows call's.
Outcome op_gdn_conv_silu_l2(Device& d, Queue& q, const GdnConvSiluL2Args& a) {
    if (a.rows < 1) return {false, "gdn_conv_silu_l2: rows must be at least 1"};
    const uint64_t C = (uint64_t) a.channels;
    return in_windows(a.rows, kMaxDispatchRows, [&](int first, int n) {
        GdnConvSiluL2Args w = a;
        w.qkv = row_window(a.qkv, first, n, C);
        w.h = row_window(a.h, first, n, C);
        w.rows = n;
        if (first > 0 && a.history_out.count != 0) w.history = a.history_out, w.history_out = Span{};   // the rows before left theirs there
        return conv_window(d, q, w);
    });
}

Outcome op_gdn_alpha_beta(Device& d, Queue& q, const GdnAlphaBetaArgs& a) {
    if (a.rows < 1) return {false, "gdn_alpha_beta: rows must be at least 1"};
    return in_windows(a.rows, kMaxDispatchRows, [&](int first, int n) {
        GdnAlphaBetaArgs w = a;
        w.x = row_window(a.x, first, n, (uint64_t) a.n_embd);
        w.gate = row_window(a.gate, first, n, (uint64_t) a.h_v);
        w.beta = row_window(a.beta, first, n, (uint64_t) a.h_v);
        w.rows = n;
        return alpha_beta_window(d, q, w);
    });
}

Outcome op_gdn_step_norm(Device& d, Queue& q, const GdnStepNormArgs& a) {
    if (a.rows < 1) return {false, "gdn_step_norm: rows must be at least 1"};
    const uint64_t S = (uint64_t) a.head_dim, C = (2 * (uint64_t) a.h_k + (uint64_t) a.h_v) * S, V = (uint64_t) a.h_v;
    return in_windows(a.rows, kMaxDispatchRows, [&](int first, int n) {
        GdnStepNormArgs w = a;
        w.h = row_window(a.h, first, n, C);
        w.gate = row_window(a.gate, first, n, V);
        w.beta = row_window(a.beta, first, n, V);
        w.z = row_window(a.z, first, n, V * S);
        w.y = row_window(a.y, first, n, V * S);
        w.rows = n;
        if (first > 0 && a.state_out.count != 0) w.state = a.state_out, w.state_out = Span{};   // the rows before left theirs there
        return step_norm_window(d, q, w);
    });
}

}  // namespace

void fill_gdn_ops(OpTable& t) {
    t.gdn_conv_silu_l2 = op_gdn_conv_silu_l2;
    t.gdn_alpha_beta = op_gdn_alpha_beta;
    t.gdn_step_norm = op_gdn_step_norm;
}

}  // namespace basalt::backend::vulkan_detail

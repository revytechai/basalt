// src/models/qwen4a3b/vulkan_model_step1.cpp - one token through the model: the n-gram rows on the host, the embedding on every stream, each layer (the block of its kind, then the
// router, the experts and the shared expert), the final mixer, the int8 head and the pick. The token path is described in vulkan_model.cpp.
#include "vulkan_model_core.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::qwen4a3b {

namespace {

/// One token's pass over the model for the sequence `s`.
struct OneStep {
    Core& m;
    Seq& s;
    const Geo& G;
    backend::Device& dev;
    const backend::OpTable& t;
    backend::Queue& q;
    StepTrace* trace;
    bool want_ops = false;
    const Scratch1& u;
    int pos = 0;
    int token = 0;
    int32_t steps_v[4] = {0, 0, 0, 0};
    // the host's time (StepTimes), and ple_late: the n-gram rows are read while the first layers run
    using Clock = std::chrono::steady_clock;
    Clock::time_point tm0 = Clock::now(), tm1{}, tm2{}, tm3{}, tm4{}, t_submit{};
    bool ple_late = false;
    double ple_late_ms = 0;
    std::vector<float> emb16;
    int32_t prev[2] = {0, 0};
    static double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

    OneStep(Core& core, Seq& seq, StepTrace* tr) : m(core), s(seq), G(*core.g), dev(*core.dev), t(core.dev->ops()), q(core.dev->queue()), trace(tr), u(core.one) {}

    std::vector<float> grab(const Span& sp, size_t n) {
        std::vector<float> v(n);
        (void) dev.sync();
        (void) dev.download(sp.buf, sp.offset * 4, v.data(), n * 4, q);
        return v;
    }
    void keep(const char* name, int layer, const Span& sp, size_t n) {
        if (m.opt.serialize) (void) dev.sync();
        if (want_ops && (trace->only_op.empty() || trace->only_op == name)) trace->ops.push_back(TracedOp{name, layer, grab(sp, n)});
    }

    bool check(int token, std::string& err) const;
    bool host_rows(int token, std::string& err);
    Outcome upload_inputs(int token, const std::vector<float>& emb16);
    Outcome embed();
    bool layer(int l, std::string& err);
    bool late_rows(std::string& err);
    bool flush_after(int l, std::string& err);
    void account(Clock::time_point tm5);
    bool finish(std::vector<float>* logits_out, int& greedy, std::string& err);
};

/// One layer of the pass: the weights of the layer's bundle and the ops of its blocks.
struct Lay : Layer<OneStep> {
    Lay(OneStep& step, int layer) : Layer<OneStep>{step, layer, Buffer{}} {}
    Outcome hc_read(int half, const Span& mixed_out) const;
    Outcome hc_write(const Span& base, const Span& block, const Span& inject, const Span& dst, int n, int hcn) const;
    Outcome i8(const char* name, const Span& x, const Span& out, int rows, int K) const;
    Outcome ple_block() const;
    Outcome delta_net(const Span& mixed0) const;
    Outcome attention(const Span& mixed0) const;
    Outcome route(const Span& mixed1) const;
    Outcome shared_expert(const Span& mixed1) const;
    bool fused_shared() const { return st.m.opt.fusion && !st.want_ops && !st.m.opt.serialize; }   // the shared expert's tail and the stack write as one op (the per-op trace and --serialize need the shared expert's own row)
    Outcome body() const;
};

Outcome Lay::hc_read(int half, const Span& mixed_out) const {
    const Scratch1& u = st.u;
    const char* pre = half ? "hc_ffn" : "hc_attn";
    backend::HcReadArgs a;
    a.R = u.R;
    hc_read_weights(a, pre, [this](const char* s) { return weight(s); });
    a.scratch = st.m.hc[(size_t) l * 2 + half].scratch;
    a.mixed = mixed_out;
    a.inject = st.m.hc[(size_t) l * 2 + half].inject;
    a.n_embd = st.G.N; a.hc = st.G.HC; a.hc_lr = st.G.LR; a.eps = kEps; a.fuse = st.m.opt.fusion; a.act_e4m3 = st.m.opt.hc_act_e4m3;
    return st.t.hc_read(st.dev, st.q, a);
}

Outcome Lay::hc_write(const Span& base, const Span& block, const Span& inject, const Span& dst, int n, int hcn) const {
    backend::HcWriteArgs a;
    a.R = base; a.block_out = block; a.inject = inject; a.out = dst; a.n_embd = n; a.hc = hcn;
    return st.t.hc_write(st.dev, st.q, a);
}

Outcome Lay::i8(const char* name, const Span& x, const Span& out, int rows, int K) const {
    // the diagnostic: the engine's int8 product rounds the activation to int8 with one scale a token first (include/basalt/prefill/i8_gemm.hpp:1-5); the head op is that product
    if (st.m.opt.dense_act_w8a8) return st.t.head_i8_w8a8(st.dev, st.q, W(N(name)), x, out, rows, K, 1);
    return st.t.matvec_i8_rows(st.dev, st.q, W(N(name)), x, out, rows, K);
}

// the n-gram block on the stack (on the layer that has it)
Outcome Lay::ple_block() const {
    if (l != st.G.ple_layer) return {};
    const Scratch1& u = st.u;
    backend::PleBlockArgs a;
    a.emb = u.ple_emb; a.hidden = u.R; a.hist = st.s.phist;
    a.key_w = W(N("ple_key.weight")); a.value_w = W(N("ple_value.weight"));
    a.norm_key = W(N("ple_norm_key.weight")); a.norm_query = W(N("ple_norm_query.weight")); a.norm_conv = W(N("ple_norm_conv.weight"));
    a.conv_w = W(N("ple_conv1d.weight")); a.scratch = u.pscratch; a.result = u.R; a.n_embd = st.G.N; a.hc = st.G.HC; a.advance = true;
    return st.t.ple_block(st.dev, st.q, a);
}

Outcome Lay::delta_net(const Span& mixed0) const {
    const Geo& G = st.G;
    const Scratch1& u = st.u;
    const RewindLog::Place d = st.s.rewind.place(l);
    const auto& t = st.t;
    Outcome o = i8("attn_qkv.weight", mixed0, u.qkv, G.C, G.N);
    if (o.ok) o = i8("attn_gate.weight", mixed0, u.z, G.VD, G.N);
    if (o.ok) { st.keep("gdn_qkv", l, u.qkv, (size_t) G.C); st.keep("gdn_z", l, u.z, (size_t) G.VD); }
    if (o.ok) o = t.gdn_alpha_beta(st.dev, st.q, {.x = mixed0, .w_alpha = W(N("ssm_alpha.weight")), .w_beta = W(N("ssm_beta.weight")), .dt = W(N("ssm_dt.bias")), .ssm_a = W(N("ssm_a")),
                                  .gate = u.gate, .beta = u.beta, .rows = 1, .n_embd = G.N, .h_v = G.HV});
    if (o.ok) o = t.gdn_conv_silu_l2(st.dev, st.q, {.history = d.hist, .qkv = u.qkv, .conv_w = W(N("ssm_conv1d.weight")), .h = u.hh, .history_out = d.hist_out, .rows = 1, .channels = G.C, .head_dim = G.S,
                                     .l2_groups = 2 * G.HK, .eps = kEps});
    if (o.ok) { st.keep("gdn_conv_l2", l, u.hh, (size_t) G.C); st.keep("gdn_gate", l, u.gate, (size_t) G.HV); st.keep("gdn_beta", l, u.beta, (size_t) G.HV); }
    if (o.ok) o = t.gdn_step_norm(st.dev, st.q, {.state = d.state, .h = u.hh, .gate = u.gate, .beta = u.beta, .z = u.z, .gamma = W(N("ssm_norm.weight")), .y = u.y, .state_out = d.state_out, .rows = 1, .h_k = G.HK,
                                  .h_v = G.HV, .head_dim = G.S, .eps = kEps});
    if (o.ok) st.keep("gdn_y", l, u.y, (size_t) G.VD);
    if (o.ok) o = i8("ssm_out.weight", u.y, u.blockout, G.N, G.VD);
    return o;
}

// the sparse-attention layer: the new key and value into the cells, the indexer's key into the pooled keys, then the query, the indexer's query, the blocks' scores, the selection and the
// attention over it
Outcome Lay::attention(const Span& mixed0) const {
    const Geo& G = st.G;
    const QsaState& d = st.s.qsa[(size_t) l];
    const QsaScratch& x = st.m.qsa_scratch[(size_t) l];
    const QsaRows r{.mixed = mixed0, .idx_raw = st.u.idx_raw, .kcur = st.u.kcur, .kn = st.u.kn, .vcur = st.u.vcur,
                    .qfull = st.u.qfull, .qcur = st.u.qcur, .qn = st.u.qn, .qi_raw = st.u.qi_raw, .qi = st.u.qi,
                    .attn = st.u.attn, .attn_g = st.u.attn_g, .blockout = st.u.blockout, .pos = st.u.pos_id,
                    .sel = x.sel, .steps = x.steps, .scores = x.scores, .partials = x.partials, .rows = 1};
    const int max_blocks = st.m.opt.max_cells / G.IBLK + 2;
    // the first half of each head's row, a copy a head
    const auto copy_heads = [&] {
        Outcome copied;
        for (int h = 0; h < G.NH && copied.ok; ++h)
            copied = st.dev.copy_async(st.q, st.u.qcur.buf, (uint64_t) h * G.HD * 4, st.u.qfull.buf, (uint64_t) h * 2 * G.HD * 4, (uint64_t) G.HD * 4);
        return copied;
    };
    const StepCtx c = ctx([this](const char* name, const Span& x, const Span& out, int rows, int K) { return i8(name, x, out, rows, K); });
    Outcome o = qsa_keys_and_values(c, d, r);
    if (o.ok) o = qsa_queries(c, r, copy_heads);
    if (o.ok) o = st.dev.upload(x.steps.buf, 0, st.steps_v, 16, st.q);
    if (o.ok) o = qsa_block_scores(c, d, r, max_blocks);
    if (o.ok) o = st.t.qsa_block_topk(st.dev, st.q, {.scores = x.scores, .steps = x.steps, .ids = sub(x.sel, 1, G.WIDTH), .nq = 1, .max_blocks = max_blocks, .cap = G.WIDTH, .idx_block = G.IBLK, .counts = sub(x.sel, 0, 1)});   // the count at the head of the selection row is written here too: no host write per step
    if (o.ok) o = qsa_attend(c, d, r);
    return o;
}

// the router, the experts the card or the host serves
Outcome Lay::route(const Span& mixed1) const {
    const Geo& G = st.G;
    const Scratch1& u = st.u;
    Outcome o = hc_read(1, mixed1);
    if (o.ok && st.trace != nullptr) st.trace->expert_input.push_back(st.grab(mixed1, (size_t) G.N));
    if (o.ok) st.keep("hc_ffn_read", l, mixed1, (size_t) G.N);
    if (o.ok) o = st.t.matvec_bf16(st.dev, st.q, W(N("ffn_gate_inp.weight")), mixed1, u.logits_r, G.E, G.N);
    if (o.ok) st.keep("router_logits", l, u.logits_r, (size_t) G.E);
    if (o.ok) o = st.m.handoff->begin(l, u.logits_r, mixed1, 1);
    if (o.ok) o = st.m.handoff->serve(l, st.m.hooks);
    if (o.ok) o = st.m.handoff->finish();
    if (o.ok && st.trace != nullptr && st.trace->want_experts_hidden) st.keep("experts_hidden", l, st.m.handoff->hidden_rows(), (size_t) st.m.handoff->hidden_rows().count);
    if (o.ok) st.keep("experts_out", l, st.m.handoff->output(), (size_t) G.N);
    return o;
}

// the shared expert, gated, added to the routed experts' output
Outcome Lay::shared_expert(const Span& mixed1) const {
    const Geo& G = st.G;
    const Scratch1& u = st.u;
    const auto& t = st.t;
    Outcome o = i8("ffn_gate_shexp.weight", mixed1, u.g1, G.FF, G.N);
    if (o.ok) o = i8("ffn_up_shexp.weight", mixed1, u.u1, G.FF, G.N);
    if (o.ok) o = t.swiglu(st.dev, st.q, u.g1, u.u1, u.hsh, G.FF);
    if (o.ok) o = i8("ffn_down_shexp.weight", u.hsh, u.sh, G.N, G.FF);
    if (o.ok) o = t.matvec_bf16(st.dev, st.q, W(N("ffn_gate_inp_shexp.weight")), mixed1, u.sl, 1, G.N);
    if (o.ok && fused_shared()) {   // scale, hc_write over zero, add and the stack's hc_write in one dispatch, the same bits (SharedWriteArgs); body() does not write the stack again
        backend::SharedWriteArgs a;
        a.R = u.R; a.sh = u.sh; a.sl = u.sl; a.experts = st.m.handoff->output(); a.inject = st.m.hc[(size_t) l * 2 + 1].inject; a.out = u.R; a.n_embd = G.N; a.hc = G.HC; a.tokens = 1;
        return t.shared_write(st.dev, st.q, a);
    }
    if (o.ok) o = t.scale(st.dev, st.q, u.sh, 0.5f);   // exact: hc_write's 2 sigmoid(x) then gives sh * sigmoid(x), the shared expert's scalar gate
    if (o.ok) o = hc_write(u.zero_n, u.sh, u.sl, u.shg, G.N, 1);
    if (o.ok) st.keep("shared_expert", l, u.shg, (size_t) G.N);
    if (o.ok) o = t.add(st.dev, st.q, u.shg, st.m.handoff->output());
    return o;
}

// the layer after its prefix: the n-gram block, the first half (the block of its kind), the second half (the router, the experts and the shared expert)
Outcome Lay::body() const {
    const Geo& G = st.G;
    const Scratch1& u = st.u;
    Outcome o = ple_block();
    // ---- the first half: the read's output goes straight into the block
    const Span mixed0 = st.m.hc[(size_t) l * 2].mixed;
    if (o.ok) o = hc_read(0, mixed0);
    if (o.ok) o = st.m.keep_hidden(l, mixed0, 1);
    if (o.ok) st.keep("hc_attn_read", l, mixed0, (size_t) G.N);
    if (o.ok) o = G.qsa(l) ? attention(mixed0) : delta_net(mixed0);
    if (o.ok) st.keep(G.qsa(l) ? "attention_block" : "deltanet_block", l, u.blockout, (size_t) G.N);
    if (o.ok) o = hc_write(u.R, u.blockout, st.m.hc[(size_t) l * 2].inject, u.R, G.N, G.HC);
    if (o.ok) st.keep("after_first_half", l, u.R, (size_t) G.D);
    // ---- the second half: the router, the experts, the shared expert
    const Span mixed1 = st.m.hc[(size_t) l * 2 + 1].mixed;
    if (o.ok) o = route(mixed1);
    if (o.ok) o = shared_expert(mixed1);
    if (o.ok && !fused_shared()) o = hc_write(u.R, u.shg, st.m.hc[(size_t) l * 2 + 1].inject, u.R, G.N, G.HC);
    if (o.ok) st.keep("layer_out", l, u.R, (size_t) G.D);
    if (o.ok && st.trace != nullptr) st.trace->stacks.push_back(st.grab(u.R, (size_t) G.D));
    return o;
}

bool OneStep::check(int token, std::string& err) const {
    if (token < 0 || token >= G.V) { err = "token " + std::to_string(token) + " is outside the vocabulary of " + std::to_string(G.V); return false; }
    if (s.pos >= m.opt.max_cells) { err = "position " + std::to_string(s.pos) + " is past the " + std::to_string(m.opt.max_cells) + " cells of the cache"; return false; }
    return true;
}

// the n-gram rows of the token (the hash reads the two tokens before it), and the trace's start
bool OneStep::host_rows(int token, std::string& err) {
    this->token = token;
    emb16.assign((size_t) G.N, 0.0f);
    prev[0] = pos >= 2 ? s.tokens[(size_t) pos - 2] : offload::kPleNullToken;
    prev[1] = pos >= 1 ? s.tokens[(size_t) pos - 1] : offload::kPleNullToken;
    ple_late = m.opt.ple_late && m.batched && G.ple_layer > 0;   // the rows are read while the first layers run (late_rows)
    if (!ple_late && !m.ple.embed(&token, prev, 1, m.pack.ple_consts, emb16.data(), err)) return false;
    tm1 = Clock::now();
    want_ops = trace != nullptr && trace->want_ops;
    if (trace != nullptr) { const std::string only = trace->only_op; const bool hidden = trace->want_experts_hidden; *trace = StepTrace{}; trace->want_ops = want_ops; trace->only_op = only; trace->want_experts_hidden = hidden; trace->ple_rows = emb16; }
    steps_v[0] = pos; steps_v[1] = pos + 1; steps_v[2] = (pos + 1) / G.IBLK; steps_v[3] = std::min(pos + 1, G.WIDTH);
    const Outcome o = upload_inputs(token, emb16);
    if (!o.ok) { err = "the embedding: " + o.why; return false; }
    return true;
}

Outcome OneStep::upload_inputs(int token, const std::vector<float>& emb16) {
    const int32_t one_pos = pos;
    Outcome o = s.rewind.begin(pos, 1);
    if (o.ok && !ple_late) o = dev.upload(u.ple_emb.buf, 0, emb16.data(), (size_t) G.N * 4, q);
    if (o.ok) o = dev.upload(u.tok_id.buf, 0, &token, 4, q);
    if (o.ok) o = dev.upload(u.pos_id.buf, 0, &one_pos, 4, q);
    return o;
}

// the embedding on every stream
Outcome OneStep::embed() {
    const Groups gr(G);
    Span embedding = m.bundles->span(gr.embed, "token_embd.weight", m.glob.embed);
    Outcome o = t.embed_gather(dev, q, embedding, u.tok_id, u.emb_row, 1, G.N);
    for (int h = 0; h < G.HC && o.ok; ++h) o = dev.copy_async(q, u.R.buf, (uint64_t) h * G.N * 4, u.emb_row.buf, 0, (uint64_t) G.N * 4);
    return o;
}

bool OneStep::layer(int l, std::string& err) {
    Lay L(*this, l);
    Outcome o = m.ring->acquire(l, L.wb);
    if (!o.ok) return failed(err, "layer " + std::to_string(l) + " weights", o);
    o = s.rewind.layer(q, l, nullptr);
    if (l == G.ple_layer && o.ok) o = s.rewind.ngram(q, 0);
    if (!o.ok) return failed(err, "layer " + std::to_string(l), o);
    if (l == G.ple_layer && ple_late && !late_rows(err)) return false;
    o = L.body();
    if (!o.ok) { (void) m.ring->release(l); return failed(err, "layer " + std::to_string(l), o); }
    o = m.ring->release(l);
    if (!o.ok) return failed(err, "layer " + std::to_string(l) + " release", o);
    return flush_after(l, err);
}

// ple_late: everything recorded so far goes to the GPU; the host then reads the rows (the hash and the table reads) while it runs. ple_emb is written by a copy queued behind that work, and
// the block that reads it is recorded after the copy: nothing else rewrites it in the step, and the step before has been read back, so it is no longer in use
bool OneStep::late_rows(std::string& err) {
    Outcome o = dev.flush(q);
    if (t_submit == Clock::time_point{}) t_submit = Clock::now();
    const Clock::time_point tp0 = Clock::now();
    if (o.ok && !m.ple.embed(&token, prev, 1, m.pack.ple_consts, emb16.data(), err)) return false;
    if (o.ok) o = dev.upload(u.ple_emb.buf, 0, emb16.data(), (size_t) G.N * 4, q);
    if (trace != nullptr) trace->ple_rows = emb16;
    ple_late_ms = ms_between(tp0, Clock::now());
    if (!o.ok) return failed(err, "the n-gram rows", o);
    return true;
}

// submit what is recorded so far every flush_layers layers: the GPU runs the first layers while the host records the rest (the commands and their order are the same)
bool OneStep::flush_after(int l, std::string& err) {
    if (m.opt.flush_layers <= 0 || (l + 1) % m.opt.flush_layers != 0 || l + 1 >= G.L) return true;
    const Outcome o = dev.flush(q);
    if (t_submit == Clock::time_point{}) t_submit = Clock::now();
    if (!o.ok) return failed(err, "layer " + std::to_string(l) + " flush", o);
    return true;
}

void OneStep::account(Clock::time_point tm5) {
    ++m.times.steps;
    m.times.ple_ms += ms_between(tm0, tm1) + ple_late_ms;
    m.times.upload_ms += ms_between(tm1, tm2);
    m.times.layers_ms += ms_between(tm2, tm3) - ple_late_ms;
    m.times.lead_ms += ms_between(tm0, t_submit == Clock::time_point{} ? tm4 : t_submit);
    m.times.head_ms += ms_between(tm3, tm4);
    m.times.wait_ms += ms_between(tm4, tm5);
    m.times.total_ms += ms_between(tm0, tm5);
}

// the final mixer, the int8 head on its output and the pick
bool OneStep::finish(std::vector<float>* logits_out, int& greedy, std::string& err) {
    const Groups gr(G);
    backend::HcReadArgs a;
    const auto M = [&](const std::string& name) { return m.bundles->span(gr.mixer, name, m.glob.mixer); };
    a.R = u.R; a.w_norm = M("output_hc_norm.weight");
    a.down_codes = M("output_hc_down.weight"); a.down_scales = M("output_hc_down.weight#scales");
    a.up_codes = M("output_hc_up.weight"); a.up_scales = M("output_hc_up.weight#scales");
    a.scratch = m.hc.back().scratch; a.mixed = u.mixed_f; a.inject = m.hc.back().inject; a.n_embd = G.N; a.hc = G.HC; a.hc_lr = G.LR; a.eps = kEps; a.fuse = m.opt.fusion;
    Outcome o = t.hc_read(dev, q, a);
    if (o.ok) keep("final_mixer", -1, u.mixed_f, (size_t) G.N);
    if (o.ok && trace != nullptr) trace->head_input = grab(u.mixed_f, (size_t) G.N);
    if (o.ok) o = t.head_i8_w8a8(dev, q, m.bundles->span(gr.head, "head_i8", m.glob.head), u.mixed_f, u.logits, G.V, G.N, 1);
    if (o.ok) o = t.argmax(dev, q, u.logits, u.tok_out, G.V);
    if (!o.ok) return failed(err, "the head", o);
    tm4 = Clock::now();
    keep("logits", -1, u.logits, (size_t) G.V);
    if (logits_out != nullptr) {
        logits_out->assign((size_t) G.V, 0.0f);
        o = dev.download(u.logits.buf, 0, logits_out->data(), (size_t) G.V * 4, q);   // the download is a copy gathered behind the step's commands, then one wait: no sync of its own first
        if (!o.ok) return failed(err, "reading the logits", o);
    }
    int32_t pick = 0;
    o = dev.download(u.tok_out.buf, 0, &pick, 4, q);
    if (!o.ok) return failed(err, "reading the pick", o);
    account(Clock::now());
    greedy = pick;
    return true;
}

}  // namespace

bool run_step(Core& m, Seq& s, int token, std::vector<float>* logits_out, int& greedy, std::string& err, StepTrace* trace) {
    s.logits_fresh = false;
    m.pass.forget();
    OneStep st(m, s, trace);
    if (!st.check(token, err)) return false;
    st.pos = s.pos;
    s.tokens.resize((size_t) st.pos);   // (a call that failed left its token)
    s.tokens.push_back(token);
    if (!st.host_rows(token, err)) return false;
    Outcome o = st.embed();
    if (!o.ok) return failed(err, "the embedding", o);
    st.keep("embedding", -1, m.one.R, (size_t) st.G.D);
    st.tm2 = OneStep::Clock::now();
    for (int l = 0; l < st.G.L; ++l)
        if (!st.layer(l, err)) return false;
    st.tm3 = OneStep::Clock::now();
    if (!st.finish(logits_out, greedy, err)) return false;
    if (o = m.handoff->check_plans(); !o.ok) return failed(err, "the experts", o);
    s.logits_fresh = true;
    m.pass.tokens.assign(1, token);
    m.pass.logits = sub(m.one.logits, 0, (uint64_t) st.G.V);
    s.rewind.end();
    ++s.pos;
    return true;
}

}  // namespace basalt::models::qwen4a3b

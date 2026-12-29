// src/models/qwen4a3b/vulkan_model_stepn.cpp - a window of T rows (1 to prefill_chunk) through the model in ONE pass over the layers: the dense products over T rows, the delta-net
// recurrence over the rows in order, the T new keys written and each query attending causally, the experts over T rows, the n-gram block and the hash over T tokens. Each row's
// arithmetic is the one-token step's (vulkan_model_step1.cpp): the ops are the same per row.
#include "vulkan_model_core.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <memory>

namespace basalt::models::qwen4a3b {

namespace {

/// One window's pass over the model for the sequence `s`.
struct WindowStep {
    Core& m;
    Seq& s;
    const Geo& G;
    backend::Device& dev;
    const backend::OpTable& t;
    backend::Queue& q;
    const BatchArgs& a;
    BatchDev b;   // the spans, not the buffers: while the rewind log records, each layer's rows go to the log's own (RewindLog::layer)
    RewindLog::Rows kept_rows;
    int T;
    uint64_t Tn;
    int pos0 = 0;
    uint64_t max_blocks;

    WindowStep(Core& core, Seq& seq, const BatchArgs& args)
        : m(core), s(seq), G(*core.g), dev(*core.dev), t(core.dev->ops()), q(core.dev->queue()), a(args), b(core.bt),
          kept_rows{&b.qkv, &b.hh, &b.gate, &b.beta, &b.idx_raw}, T(args.rows), Tn((uint64_t) args.rows), max_blocks((uint64_t) core.opt.max_cells / core.g->IBLK + 2) {}

    std::vector<float> grab(const Span& sp, size_t n) {
        std::vector<float> v(n);
        (void) dev.sync();
        (void) dev.download(sp.buf, sp.offset * 4, v.data(), n * 4, q);
        return v;
    }

    bool check(std::string& err) const;
    bool host_rows(std::string& err);
    Outcome upload_inputs(const std::vector<float>& emb16, const std::vector<int32_t>& pos_v, const std::vector<int32_t>& steps_v);
    Outcome embed();
    bool layer(int l, std::string& err);
    bool layers(std::string& err);
    Outcome leave_before(int l);
    Outcome settle();
    bool head_last(const Span& head_w, std::string& err);
    bool head_all(const Span& head_w, std::string& err);
    bool heads(std::string& err);
    backend::HcReadArgs mixer_args(const Span& R, const Span& scratch, const Span& mixed, const Span& inject, int tok) const;
};

/// One layer of the window.
struct LayN : Layer<WindowStep> {
    LayN(WindowStep& step, int layer) : Layer<WindowStep>{step, layer, Buffer{}} {}
    Outcome hc_read(int half, const Span& mixed_out, const Span& inject_out) const;
    Outcome hc_write(const Span& base, const Span& block, const Span& inject, const Span& dst, int n, int hcn) const;
    Outcome i8(const char* name, const Span& x, const Span& out, int rows, int K) const;
    Outcome ple_block() const;
    Outcome delta_net() const;
    Outcome attention() const;
    Outcome route() const;
    Outcome shared_expert() const;
    Outcome body() const;
};

Outcome LayN::hc_read(int half, const Span& mixed_out, const Span& inject_out) const {
    const char* pre = half ? "hc_ffn" : "hc_attn";
    backend::HcReadArgs a;
    a.R = st.b.R;
    hc_read_weights(a, pre, [this](const char* s) { return weight(s); });
    a.scratch = st.b.hcs;
    a.mixed = mixed_out;
    a.inject = inject_out;
    a.n_embd = st.G.N; a.hc = st.G.HC; a.hc_lr = st.G.LR; a.eps = kEps; a.fuse = st.m.opt.fusion; a.tokens = st.T;
    return st.t.hc_read(st.dev, st.q, a);
}

Outcome LayN::hc_write(const Span& base, const Span& block, const Span& inject, const Span& dst, int n, int hcn) const {
    backend::HcWriteArgs a;
    a.R = base; a.block_out = block; a.inject = inject; a.out = dst; a.n_embd = n; a.hc = hcn; a.tokens = st.T;
    return st.t.hc_write(st.dev, st.q, a);
}

Outcome LayN::i8(const char* name, const Span& x, const Span& out, int rows, int K) const {
    if (st.m.opt.rounds_dense_act(st.T)) return st.t.head_i8_w8a8(st.dev, st.q, W(N(name)), x, out, rows, K, st.T);
    return st.t.matvec_tokens(st.dev, st.q, backend::MatvecTokensArgs{.kind = backend::MatvecKind::I8, .w = W(N(name)), .scales = Span{}, .x = x, .y = out, .rows = rows, .K = K, .tokens = st.T});
}

// the n-gram block, whose convolution runs over the rows in order: a row at a time in a pass no longer than a decode window (the log keeps the history before each), in windows of rows above that
Outcome LayN::ple_block() const {
    Outcome o;
    if (l != st.G.ple_layer) return o;
    const Geo& G = st.G;
    const int most = st.T > kDecodeWindowRows ? ngram_rows(st.T) : 1;
    for (int i = 0; i < st.T && o.ok; i += most) {
        const int n = std::min(most, st.T - i);
        if (most == 1 && !(o = st.s.rewind.ngram(st.q, i)).ok) break;
        backend::PleBlockArgs a;
        a.emb = sub(st.b.ple_emb, (uint64_t) i * G.N, (uint64_t) n * G.N); a.hidden = sub(st.b.R, (uint64_t) i * G.D, (uint64_t) n * G.D); a.hist = st.s.phist;
        a.key_w = W(N("ple_key.weight")); a.value_w = W(N("ple_value.weight"));
        a.norm_key = W(N("ple_norm_key.weight")); a.norm_query = W(N("ple_norm_query.weight")); a.norm_conv = W(N("ple_norm_conv.weight"));
        a.conv_w = W(N("ple_conv1d.weight")); a.scratch = most == 1 ? st.m.one.pscratch : st.b.ngram; a.result = a.hidden; a.n_embd = G.N; a.hc = G.HC; a.advance = true; a.tokens = n;
        o = st.t.ple_block(st.dev, st.q, a);
    }
    return o;
}

Outcome LayN::delta_net() const {
    const Geo& G = st.G;
    const BatchDev& b = st.b;
    const RewindLog::Place d = st.s.rewind.place(l);
    const auto& t = st.t;
    Outcome o = i8("attn_qkv.weight", b.mixed, b.qkv, G.C, G.N);
    if (o.ok) o = i8("attn_gate.weight", b.mixed, b.z, G.VD, G.N);
    if (o.ok) o = t.gdn_alpha_beta(st.dev, st.q, {.x = b.mixed, .w_alpha = W(N("ssm_alpha.weight")), .w_beta = W(N("ssm_beta.weight")), .dt = W(N("ssm_dt.bias")), .ssm_a = W(N("ssm_a")),
                                  .gate = b.gate, .beta = b.beta, .rows = st.T, .n_embd = G.N, .h_v = G.HV});
    if (o.ok) o = t.gdn_conv_silu_l2(st.dev, st.q, {.history = d.hist, .qkv = b.qkv, .conv_w = W(N("ssm_conv1d.weight")), .h = b.hh, .history_out = d.hist_out, .rows = st.T, .channels = G.C, .head_dim = G.S,
                                     .l2_groups = 2 * G.HK, .eps = kEps});
    if (o.ok) o = t.gdn_step_norm(st.dev, st.q, {.state = d.state, .h = b.hh, .gate = b.gate, .beta = b.beta, .z = b.z, .gamma = W(N("ssm_norm.weight")), .y = b.y, .state_out = d.state_out, .rows = st.T, .h_k = G.HK,
                                  .h_v = G.HV, .head_dim = G.S, .eps = kEps});
    if (o.ok) o = i8("ssm_out.weight", b.y, b.blockout, G.N, G.VD);
    return o;
}

// the sparse-attention layer: the T new keys and values into the cells, the indexer's keys into the pooled keys, then the queries, the indexer's queries, the blocks' scores, each query's
// selection and the attention over them
Outcome LayN::attention() const {
    const Geo& G = st.G;
    const BatchDev& b = st.b;
    const QsaState& d = st.s.qsa[(size_t) l];
    const QsaRows r{.mixed = b.mixed, .idx_raw = b.idx_raw, .kcur = b.kcur, .kn = b.kn, .vcur = b.vcur,
                    .qfull = b.qfull, .qcur = b.qcur, .qn = b.qn, .qi_raw = b.qi_raw, .qi = b.qi,
                    .attn = b.attn, .attn_g = b.attn_g, .blockout = b.blockout, .pos = b.pos,
                    .sel = b.sel, .steps = b.steps, .scores = b.scores, .partials = b.partials, .rows = st.T};
    const int max_blocks = (int) st.max_blocks;
    // the first half of each head's row, one dispatch
    const auto copy_heads = [&] { return st.t.copy_rows(st.dev, st.q, b.qcur, b.qfull, st.T * G.NH, G.HD, G.HD, 2 * G.HD); };
    const StepCtx c = ctx([this](const char* name, const Span& x, const Span& out, int rows, int K) { return i8(name, x, out, rows, K); });
    Outcome o = qsa_keys_and_values(c, d, r);
    if (o.ok) o = qsa_queries(c, r, copy_heads);
    if (o.ok) o = qsa_block_scores(c, d, r, max_blocks);
    // every query's selection into its row of `sel` ([count | cells] in place, the count written by the selection itself, as the one-token step has it), in one dispatch
    if (o.ok) {
        backend::QsaTopkSelArgs sa;
        sa.scores = b.scores; sa.steps = b.steps; sa.sel = b.sel; sa.nq = st.T; sa.max_blocks = max_blocks; sa.cap = G.WIDTH; sa.idx_block = G.IBLK;
        o = st.t.qsa_topk_sel(st.dev, st.q, sa);
    }
    if (o.ok) o = qsa_attend(c, d, r);
    return o;
}

// the router and the experts of the window
Outcome LayN::route() const {
    const Geo& G = st.G;
    const BatchDev& b = st.b;
    Outcome o = hc_read(1, b.mixed, b.inj1);
    if (o.ok && st.a.trace != nullptr) st.a.trace->expert_input.push_back(st.grab(b.mixed, (size_t) st.T * G.N));
    if (o.ok) o = st.t.matvec_tokens(st.dev, st.q, backend::MatvecTokensArgs{.kind = backend::MatvecKind::Bf16, .w = W(N("ffn_gate_inp.weight")), .scales = Span{}, .x = b.mixed, .y = b.logits_r, .rows = G.E, .K = G.N, .tokens = st.T});
    if (o.ok) o = st.m.handoff->begin(l, b.logits_r, b.mixed, st.T);
    if (o.ok) o = st.m.handoff->serve(l, st.m.hooks);
    if (o.ok) o = st.m.handoff->finish();
    return o;
}

// the shared expert, gated, added to the routed experts' output
Outcome LayN::shared_expert() const {
    const Geo& G = st.G;
    const BatchDev& b = st.b;
    const auto& t = st.t;
    Outcome o = i8("ffn_gate_shexp.weight", b.mixed, b.g1, G.FF, G.N);
    if (o.ok) o = i8("ffn_up_shexp.weight", b.mixed, b.u1, G.FF, G.N);
    if (o.ok) o = t.swiglu(st.dev, st.q, b.g1, b.u1, b.hsh, st.T * G.FF);
    if (o.ok) o = i8("ffn_down_shexp.weight", b.hsh, b.sh, G.N, G.FF);
    if (o.ok) o = t.matvec_tokens(st.dev, st.q, backend::MatvecTokensArgs{.kind = backend::MatvecKind::Bf16, .w = W(N("ffn_gate_inp_shexp.weight")), .scales = Span{}, .x = b.mixed, .y = b.sl, .rows = 1, .K = G.N, .tokens = st.T});
    if (o.ok && st.m.opt.fusion) {   // the four ops below and the stack's hc_write in one dispatch, the same bits (SharedWriteArgs); body() does not write the stack again
        backend::SharedWriteArgs a;
        a.R = b.R; a.sh = b.sh; a.sl = b.sl; a.experts = sub(st.m.handoff->output(), 0, st.Tn * G.N); a.inject = b.inj1; a.out = b.R; a.n_embd = G.N; a.hc = G.HC; a.tokens = st.T;
        return t.shared_write(st.dev, st.q, a);
    }
    if (o.ok) o = t.scale(st.dev, st.q, sub(b.sh, 0, st.Tn * G.N), 0.5f);   // exact: hc_write's 2 sigmoid(x) then gives sh * sigmoid(x), the shared expert's scalar gate
    if (o.ok) o = hc_write(b.zero, b.sh, b.sl, b.shg, G.N, 1);
    if (o.ok) o = t.add(st.dev, st.q, sub(b.shg, 0, st.Tn * G.N), sub(st.m.handoff->output(), 0, st.Tn * G.N));
    return o;
}

// the layer after its prefix (the log's copy of the state, which the caller made): the n-gram block, the first half, the second half
Outcome LayN::body() const {
    const Geo& G = st.G;
    const BatchDev& b = st.b;
    Outcome o = ple_block();
    // ---- the first half
    if (o.ok) o = hc_read(0, b.mixed, b.inj0);
    if (o.ok) o = st.m.keep_hidden(l, b.mixed, st.T);
    if (o.ok) o = G.qsa(l) ? attention() : delta_net();
    if (o.ok) o = hc_write(b.R, b.blockout, b.inj0, b.R, G.N, G.HC);
    // ---- the second half: the router, the experts, the shared expert
    if (o.ok) o = route();
    if (o.ok) o = shared_expert();
    if (o.ok && !st.m.opt.fusion) o = hc_write(b.R, b.shg, b.inj1, b.R, G.N, G.HC);
    if (o.ok && st.a.trace != nullptr) st.a.trace->stacks.push_back(st.grab(b.R, (size_t) st.T * G.D));
    return o;
}

bool WindowStep::check(std::string& err) const {
    if (T < 1 || T > m.opt.prefill_chunk || m.opt.prefill_chunk < 2) {
        err = "step_batch: " + std::to_string(T) + " rows, the options hold " + std::to_string(m.opt.prefill_chunk) + " (prefill_chunk must be 2 or more to batch)";
        return false;
    }
    if (m.opt.hc_act_e4m3) { err = "step_batch: the hc_act_e4m3 diagnostic is single-token"; return false; }
    if (a.trace != nullptr && a.trace->want_ops) {
        err = "step_batch: want_ops, the ops' outputs, are not traced in a batched step (one row a step traces them)";
        return false;
    }
    for (int i = 0; i < T; ++i)
        if (a.tokens[i] < 0 || a.tokens[i] >= G.V) { err = "token " + std::to_string(a.tokens[i]) + " is outside the vocabulary of " + std::to_string(G.V); return false; }
    if (s.pos + T > m.opt.max_cells) { err = "positions " + std::to_string(s.pos) + " to " + std::to_string(s.pos + T - 1) + " are past the " + std::to_string(m.opt.max_cells) + " cells of the cache"; return false; }
    return true;
}

// the n-gram rows of the T tokens (the hash reads the two tokens before each, across the chunk's edge too), the trace's start, the inputs on the device
bool WindowStep::host_rows(std::string& err) {
    std::vector<float> emb16((size_t) T * G.N);
    std::vector<int32_t> prev((size_t) T * 2), pos_v((size_t) T), steps_v((size_t) T * 4);
    for (int i = 0; i < T; ++i) {
        const int p = pos0 + i;
        prev[(size_t) i * 2] = p >= 2 ? s.tokens[(size_t) p - 2] : offload::kPleNullToken;
        prev[(size_t) i * 2 + 1] = p >= 1 ? s.tokens[(size_t) p - 1] : offload::kPleNullToken;
        pos_v[(size_t) i] = p;
        steps_v[(size_t) i * 4] = p; steps_v[(size_t) i * 4 + 1] = p + 1; steps_v[(size_t) i * 4 + 2] = (p + 1) / G.IBLK; steps_v[(size_t) i * 4 + 3] = G.selected(p + 1);
    }
    if (!m.ple.embed(a.tokens, prev.data(), T, m.pack.ple_consts, emb16.data(), err)) return false;
    if (a.trace != nullptr) {   // the caller's trace options are kept (the one-token step keeps them too)
        const bool want_ops = a.trace->want_ops, hidden = a.trace->want_experts_hidden;
        const std::string only = a.trace->only_op;
        *a.trace = StepTrace{};
        a.trace->want_ops = want_ops;
        a.trace->want_experts_hidden = hidden;
        a.trace->only_op = only;
        a.trace->ple_rows = emb16;
    }
    const Outcome o = upload_inputs(emb16, pos_v, steps_v);
    if (!o.ok) { err = "the embedding: " + o.why; return false; }
    return true;
}

Outcome WindowStep::upload_inputs(const std::vector<float>& emb16, const std::vector<int32_t>& pos_v, const std::vector<int32_t>& steps_v) {
    Outcome o = s.rewind.begin(pos0, T);
    if (o.ok) o = dev.upload(b.ple_emb.buf, 0, emb16.data(), emb16.size() * 4, q);
    if (o.ok) o = dev.upload(b.tok.buf, 0, a.tokens, Tn * 4, q);
    if (o.ok) o = dev.upload(b.pos.buf, 0, pos_v.data(), Tn * 4, q);
    if (o.ok) o = dev.upload(b.steps.buf, 0, steps_v.data(), Tn * 16, q);
    return o;
}

// the embeddings, each on every stream
Outcome WindowStep::embed() {
    const Groups gr(G);
    Span embedding = m.bundles->span(gr.embed, "token_embd.weight", m.glob.embed);
    Outcome o = t.embed_gather(dev, q, embedding, sub(b.tok, 0, Tn), sub(b.emb, 0, Tn * G.N), T, G.N);
    const uint64_t last = (Tn - 1) * (uint64_t) G.D + (uint64_t) G.N;   // from a stream's place in the first row to its end in the last
    for (int h = 0; h < G.HC && o.ok; ++h) o = t.copy_rows(dev, q, sub(b.R, (uint64_t) h * G.N, last), sub(b.emb, 0, Tn * G.N), T, G.N, G.D, G.N);   // one dispatch a stream
    return o;
}

bool WindowStep::layer(int l, std::string& err) {
    LayN L(*this, l);
    Outcome o = m.ring->acquire(l, L.wb);
    if (!o.ok) return failed(err, "layer " + std::to_string(l) + " weights", o);
    o = s.rewind.layer(q, l, &kept_rows);
    if (o.ok) o = L.body();
    if (!o.ok) { (void) m.ring->release(l); return failed(err, "layer " + std::to_string(l), o); }
    o = m.ring->release(l);
    if (!o.ok) return failed(err, "layer " + std::to_string(l) + " release", o);
    return true;
}

// a wait with no readback: an event's barrier makes what the shaders wrote visible to the host (the plans' faults), a fence alone does not
Outcome WindowStep::settle() {
    std::unique_ptr<backend::Event> done;
    const Outcome o = dev.record(q, done);
    return o.ok ? dev.sync() : o;
}

// ends the pass before layer l: what is queued runs out, and the ring, which hands the layers out in order, is taken past the ones left (nothing for resident layers; streamed ones are copied and not
// read), so that the next pass begins at layer 0
Outcome WindowStep::leave_before(int l) {
    Outcome o = settle();
    (void) m.handoff->check_plans();   // the pass gives no result: what its plans had to say must not be held against the next one
    for (; l < G.L && o.ok; ++l) {
        Buffer unread;
        o = m.ring->acquire(l, unread);
        if (o.ok) o = m.ring->release(l);
    }
    return o;
}

// every layer in order. A long prompt pass with someone to ask is submitted a layer at a time and asks before each: the queue then holds no more than kLayersAhead layers behind the running one,
// which is what a stop has to wait for. The commands and their order are the same with and without it.
bool WindowStep::layers(std::string& err) {
    const bool asks = s.stop && a.head == backend::HeadRows::None && T > kUnstoppedRows;
    std::deque<std::unique_ptr<backend::Event>> queued;
    for (int l = 0; l < G.L; ++l) {
        for (; queued.size() > (size_t) kLayersAhead; queued.pop_front())
            if (const Outcome o = queued.front()->wait_for(dev.host_wait_bound_ns()); !o.ok) return failed(err, "waiting for a layer of the chunk", o);
        if (asks && s.stop()) {
            if (const Outcome o = leave_before(l); !o.ok) return failed(err, "ending a stopped chunk", o);
            s.stopped = true;
            err = "stopped before layer " + std::to_string(l) + " of " + std::to_string(G.L);
            return false;
        }
        if (!layer(l, err)) return false;
        if (!asks) continue;
        Outcome o = dev.record(q, queued.emplace_back());
        if (o.ok) o = dev.flush(q);
        if (!o.ok) return failed(err, "submitting a layer of the chunk", o);
    }
    return true;
}

backend::HcReadArgs WindowStep::mixer_args(const Span& R, const Span& scratch, const Span& mixed, const Span& inject, int tok) const {
    const Groups gr(G);
    const auto M = [&](const std::string& name) { return m.bundles->span(gr.mixer, name, m.glob.mixer); };
    backend::HcReadArgs h;
    h.R = R; h.w_norm = M("output_hc_norm.weight");
    h.down_codes = M("output_hc_down.weight"); h.down_scales = M("output_hc_down.weight#scales");
    h.up_codes = M("output_hc_up.weight"); h.up_scales = M("output_hc_up.weight#scales");
    h.scratch = scratch; h.mixed = mixed; h.inject = inject; h.n_embd = G.N; h.hc = G.HC; h.hc_lr = G.LR; h.eps = kEps; h.fuse = m.opt.fusion; h.tokens = tok;
    return h;
}

// the one-token tail on the last row's stack, as step() ends
bool WindowStep::head_last(const Span& head_w, std::string& err) {
    const Scratch1& u = m.one;
    Outcome o = t.hc_read(dev, q, mixer_args(sub(b.R, (Tn - 1) * G.D, G.D), m.hc.back().scratch, u.mixed_f, m.hc.back().inject, 1));
    if (o.ok) o = t.head_i8_w8a8(dev, q, head_w, u.mixed_f, u.logits, G.V, G.N, 1);
    if (o.ok) o = t.argmax(dev, q, u.logits, u.tok_out, G.V);
    if (!o.ok) return failed(err, "the head", o);
    if (a.trace != nullptr) a.trace->head_input = grab(u.mixed_f, (size_t) G.N);
    if (a.logits_out != nullptr) {
        a.logits_out->assign((size_t) G.V, 0.0f);
        o = dev.sync();
        if (o.ok) o = dev.download(u.logits.buf, 0, a.logits_out->data(), (size_t) G.V * 4, q);
        if (!o.ok) return failed(err, "reading the logits", o);
    }
    int32_t pick = 0;
    o = dev.sync();
    if (o.ok) o = dev.download(u.tok_out.buf, 0, &pick, 4, q);
    if (!o.ok) return failed(err, "reading the pick", o);
    if (a.greedy_out != nullptr) a.greedy_out->assign(1, (int) pick);
    return true;
}

// every row's head
bool WindowStep::head_all(const Span& head_w, std::string& err) {
    // the rows' logits [rows][vocab] are allocated when a window first asks for every row's head (a prompt chunk does not: it was 0.95 MiB a row of scratch for nothing)
    const int most = std::max(T, std::min(m.opt.prefill_chunk, kDecodeWindowRows));   // at once for the widest window: a buffer outgrown would stay until the model closes, one for each sequence
    if (m.bt.logits.count < (uint64_t) T * G.V) m.bt.logits = m.shared.fresh_f32((size_t) most * G.V);
    b.logits = m.bt.logits;
    Outcome o = t.hc_read(dev, q, mixer_args(b.R, b.hcs, b.mixed_f, b.inj1, T));
    if (o.ok) o = t.head_i8_w8a8(dev, q, head_w, b.mixed_f, b.logits, G.V, G.N, T);
    for (int i = 0; i < T && o.ok; ++i) o = t.argmax(dev, q, sub(b.logits, (uint64_t) i * G.V, G.V), sub(b.tok_out, (uint64_t) i, 1), G.V);
    if (!o.ok) return failed(err, "the head", o);
    if (a.trace != nullptr) a.trace->head_input = grab(b.mixed_f, (size_t) T * G.N);
    if (a.logits_out != nullptr) {
        a.logits_out->assign((size_t) T * G.V, 0.0f);
        o = dev.sync();
        if (o.ok) o = dev.download(b.logits.buf, 0, a.logits_out->data(), (size_t) T * G.V * 4, q);
        if (!o.ok) return failed(err, "reading the logits", o);
    }
    std::vector<int32_t> picks((size_t) T);
    o = dev.sync();
    if (o.ok) o = dev.download(b.tok_out.buf, 0, picks.data(), (size_t) T * 4, q);
    if (!o.ok) return failed(err, "reading the picks", o);
    if (a.greedy_out != nullptr) a.greedy_out->assign(picks.begin(), picks.end());
    return true;
}

// the heads of the rows asked for
bool WindowStep::heads(std::string& err) {
    const Groups gr(G);
    const Span head_w = m.bundles->span(gr.head, "head_i8", m.glob.head);
    if (a.head == backend::HeadRows::Last) return head_last(head_w, err);
    if (a.head == backend::HeadRows::All) return head_all(head_w, err);
    const Outcome o = settle();
    if (!o.ok) return failed(err, "the chunk", o);
    return true;
}

}  // namespace

bool run_step_batch(Core& m, Seq& s, const BatchArgs& a, std::string& err) {
    s.logits_fresh = false;
    s.stopped = false;
    m.pass.forget();
    WindowStep st(m, s, a);
    if (!st.check(err)) return false;
    st.pos0 = s.pos;
    s.tokens.resize((size_t) st.pos0);   // (a call that failed left its tokens)
    for (int i = 0; i < st.T; ++i) s.tokens.push_back(a.tokens[i]);
    if (!st.host_rows(err)) return false;
    Outcome o = st.embed();
    if (!o.ok) return failed(err, "the embedding", o);
    if (!st.layers(err)) return false;
    if (!st.heads(err)) return false;
    if (o = m.handoff->check_plans(); !o.ok) return failed(err, "the experts", o);
    m.pass.tokens.assign(a.tokens, a.tokens + st.T);
    if (a.head == backend::HeadRows::All) m.pass.logits = sub(m.bt.logits, 0, st.Tn * (uint64_t) st.G.V);
    s.rewind.end();
    s.pos += st.T;
    return true;
}

}  // namespace basalt::models::qwen4a3b

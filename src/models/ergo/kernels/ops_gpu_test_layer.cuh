// ops_gpu_test_layer.cuh - the part of ops_gpu_test.cu that checks one layer, the embedding, the head, the caches and a decode
// step. Only ops_gpu_test.cu includes it, inside its unnamed namespace and after the helpers it uses.
#pragma once

/// Device buffers for a seeded layer, freed together.
struct DevPool {
    std::vector<void*> ptrs;
    DevPool() = default;
    DevPool(const DevPool&) = delete;
    DevPool& operator=(const DevPool&) = delete;
    ~DevPool() {
        for (void* p : ptrs) cudaFree(p);
    }
    template <class T>
    T* put(const std::vector<T>& v) {
        void* p = nullptr;
        check(cudaMalloc(&p, sizeof(T) * v.size()), "cudaMalloc");
        ptrs.push_back(p);
        check(cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice), "cudaMemcpy host to device");
        return static_cast<T*>(p);
    }
};

/// The layer test's geometry: hidden 64 (the golden expert's), 4 query heads over 2 KV heads of 16.
constexpr int kLNh = 4, kLNkv = 2, kLHd = 16, kLSteps = 6, kLDenseFf = 256, kLExperts = 16, kLTopK = 4,
              kLSharedFf = 128;
constexpr uint64_t kLStride = 8192;
constexpr double kLTheta = 1e6;   // not the default, so a dropped theta fails
const double kLScaling = std::sqrt(8.0);   // Ergo's routed scaling, the same on both sides
enum LayerNormIdx { kAttnNorm, kAttnPostNorm, kAttnGate, kFfnNorm, kFfnPostNorm, kFfnGate, kNormCount };

/// A seeded layer, host vectors with ref::LayerWeights and ergo::LayerDevice pointing at them and at their copies.
struct SeededLayer {
    std::vector<float> norm[kNormCount], qn, kn, bias, out_norm, shn;
    std::vector<uint16_t> qkv, wo, up, down, gate, up_sh, down_sh;
    std::vector<uint8_t> blobs;
    ref::LayerWeights hl;
    ergo::LayerDevice dl;
};

std::vector<uint16_t> seeded_bf16(std::mt19937& gen, size_t n, float scale) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> v(n);
    for (uint16_t& w : v) w = bf16_truncate(dist(gen) * scale);
    return v;
}

std::vector<float> seeded_floats(std::mt19937& gen, size_t n, float centre, float spread) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (float& f : v) f = centre + dist(gen) * spread;
    return v;
}

void seed_attention(SeededLayer& s, std::mt19937& gen, DevPool& pool, int window) {
    const int nq = kLNh * kLHd, nk = kLNkv * kLHd;
    s.qkv = seeded_bf16(gen, (size_t) (nq + 2 * nk) * kHidden, 0.25f);
    s.wo = seeded_bf16(gen, (size_t) kHidden * nq, 0.25f);
    s.qn = seeded_floats(gen, kLHd, 1.0f, 0.5f);
    s.kn = seeded_floats(gen, kLHd, 1.0f, 0.5f);
    ref::AttnWeights& ha = s.hl.attn;
    ha.hidden = kHidden; ha.n_heads = kLNh; ha.n_kv = kLNkv; ha.head_dim = kLHd; ha.window = window;
    ha.rope = window > 0; ha.eps = kEps; ha.theta = kLTheta;
    ha.qkv = s.qkv.data(); ha.wo = s.wo.data(); ha.q_norm = s.qn.data(); ha.k_norm = s.kn.data();
    ergo::AttnDevice& da = s.dl.attn;
    da.hidden = kHidden; da.n_heads = kLNh; da.n_kv = kLNkv; da.head_dim = kLHd; da.window = window;
    da.rope = window > 0; da.n_pos = kLSteps; da.eps = kEps; da.theta = kLTheta;
    da.qkv = pool.put(s.qkv); da.wo = pool.put(s.wo); da.q_norm = pool.put(s.qn); da.k_norm = pool.put(s.kn);
}

void seed_moe(SeededLayer& s, std::mt19937& gen, DevPool& pool) {
    std::uniform_int_distribution<int> byte(0, 255), scale(118, 124);
    s.blobs.assign((size_t) (kLStride * kLExperts), 0);
    for (int e = 0; e < kLExperts; ++e)
        for (int b = 0; b < kBlobBytes / ref::kBlockBytes; ++b) {
            uint8_t* blk = s.blobs.data() + (size_t) e * kLStride + (size_t) b * ref::kBlockBytes;
            blk[0] = (uint8_t) scale(gen);
            for (int j = 1; j < ref::kBlockBytes; ++j) blk[j] = (uint8_t) byte(gen);
        }
    s.gate = seeded_bf16(gen, (size_t) kLExperts * kHidden, 0.3f);
    s.up_sh = seeded_bf16(gen, (size_t) kLSharedFf * kHidden, 0.2f);
    s.down_sh = seeded_bf16(gen, (size_t) kHidden * kLSharedFf, 0.2f);
    s.bias = seeded_floats(gen, kLExperts, 0.0f, 0.01f);
    s.out_norm = seeded_floats(gen, (size_t) kLExperts * kHidden, 1.0f, 0.5f);
    s.shn = seeded_floats(gen, kHidden, 1.0f, 0.5f);
    ref::MoeWeights& hm = s.hl.moe;
    hm.hidden = kHidden; hm.ff = kFf; hm.shared_ff = kLSharedFf; hm.n_expert = kLExperts; hm.top_k = kLTopK;
    hm.scaling = kLScaling; hm.eps = kEps;
    hm.gate = s.gate.data(); hm.bias = s.bias.data(); hm.blobs = s.blobs.data(); hm.blob_stride = kLStride;
    hm.out_norm = s.out_norm.data(); hm.up_sh = s.up_sh.data(); hm.down_sh = s.down_sh.data(); hm.sh_norm = s.shn.data();
    ergo::MoeDevice& dm = s.dl.moe;
    dm.hidden = kHidden; dm.ff = kFf; dm.shared_ff = kLSharedFf; dm.n_expert = kLExperts; dm.top_k = kLTopK;
    dm.scaling = (float) kLScaling; dm.eps = kEps;
    dm.gate = pool.put(s.gate); dm.bias = pool.put(s.bias); dm.blobs = pool.put(s.blobs); dm.blob_stride = kLStride;
    dm.out_norm = pool.put(s.out_norm); dm.up_sh = pool.put(s.up_sh); dm.down_sh = pool.put(s.down_sh);
    dm.sh_norm = pool.put(s.shn);
}

/// A seeded layer: a dense one (FFN of kLDenseFf) or an MoE one, with the attention of window (RoPE when local).
void seed_layer(SeededLayer& s, std::mt19937& gen, DevPool& pool, bool dense, int window) {
    for (std::vector<float>& v : s.norm) v = seeded_floats(gen, kHidden, 1.0f, 0.5f);
    for (int g : {kAttnGate, kFfnGate}) s.norm[g] = seeded_floats(gen, kHidden, 0.0f, 2.0f);   // the gates' logits
    s.hl.hidden = kHidden; s.hl.eps = kEps;
    s.hl.norms = {s.norm[kAttnNorm].data(), s.norm[kAttnPostNorm].data(), s.norm[kAttnGate].data(),
                  s.norm[kFfnNorm].data(), s.norm[kFfnPostNorm].data(), s.norm[kFfnGate].data()};
    s.dl.hidden = kHidden; s.dl.eps = kEps;
    s.dl.attn_norm = pool.put(s.norm[kAttnNorm]); s.dl.attn_post_norm = pool.put(s.norm[kAttnPostNorm]);
    s.dl.attn_gate = pool.put(s.norm[kAttnGate]); s.dl.ffn_norm = pool.put(s.norm[kFfnNorm]);
    s.dl.ffn_post_norm = pool.put(s.norm[kFfnPostNorm]); s.dl.ffn_gate = pool.put(s.norm[kFfnGate]);
    seed_attention(s, gen, pool, window);
    if (dense) {
        s.up = seeded_bf16(gen, (size_t) kLDenseFf * kHidden, 0.1f);
        s.down = seeded_bf16(gen, (size_t) kHidden * kLDenseFf, 0.1f);
        s.hl.dense_ff = s.dl.dense_ff = kLDenseFf;
        s.hl.up = s.up.data(); s.hl.down = s.down.data();
        s.dl.up = pool.put(s.up); s.dl.down = pool.put(s.down);
    } else {
        seed_moe(s, gen, pool);
    }
}

/// One layer's caches on both sides; after each step the reference's new rows are copied to the device so the next
/// step starts equal.
struct LayerCaches {
    std::vector<float> k, v;
    Dev<float> dk, dv;
    LayerCaches() : k((size_t) kLSteps * kLNkv * kLHd), v(k.size()), dk(k.size()), dv(k.size()) {}
    void sync_row(int pos) {
        const size_t nk = (size_t) kLNkv * kLHd, at = (size_t) pos * nk;
        check(cudaMemcpy(dk.p + at, k.data() + at, sizeof(float) * nk, cudaMemcpyHostToDevice), "k sync");
        check(cudaMemcpy(dv.p + at, v.data() + at, sizeof(float) * nk, cudaMemcpyHostToDevice), "v sync");
    }
};

/// The largest distance, in BF16 ulps, between got and want, after expect_ulps holds each within kUlpTol.
double max_ulps(const std::vector<float>& got, const std::vector<float>& want, const std::string& tag) {
    expect_ulps(got, want, tag);
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) m = std::fmax(m, ulps(got[i], want[i], kBf16MantBits));
    return m;
}

/// One refused layer_step_launch: cudaErrorInvalidValue, and h on the device still bit-identical to what it was.
struct LayerRefusal {
    float* h;
    const std::vector<float>& h0;
    void operator()(cudaError_t e, const char* what) const {
        expect_refused(e, what);
        std::vector<float> after(h0.size());
        check(cudaMemcpy(after.data(), h, sizeof(float) * after.size(), cudaMemcpyDeviceToHost), "h after refusal");
        expect(std::memcmp(after.data(), h0.data(), sizeof(float) * after.size()) == 0, std::string(what) + ": h changed");
    }
};

/// Every input layer_valid checks, each broken alone, on a known h that must come back untouched.
void check_layer_refusals(const SeededLayer& l0, const SeededLayer& l1, LayerCaches& c0, LayerCaches& c1, float* h,
                          const ergo::DeviceSpan& ws, const ergo::MoePicks& picks) {
    std::vector<float> h0((size_t) kHidden);
    for (int i = 0; i < kHidden; ++i) h0[(size_t) i] = 0.25f * (float) (i % 7) - 0.5f;
    check(cudaMemcpy(h, h0.data(), sizeof(float) * h0.size(), cudaMemcpyHostToDevice), "h0");
    const LayerRefusal refused{h, h0};
    const ergo::DeviceSpan short_ws{ws.p, ergo::layer_workspace_floats(l1.dl) - 1};
    expect_refused(ergo::layer_step_launch(l1.dl, nullptr, c1.dk.p, c1.dv.p, 0, ws, picks, nullptr), "layer_step_launch(null h)");
    refused(ergo::layer_step_launch(l1.dl, h, nullptr, c1.dv.p, 0, ws, picks, nullptr), "layer_step_launch(null k_cache)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, nullptr, 0, ws, picks, nullptr), "layer_step_launch(null v_cache)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, {nullptr, ws.floats}, picks, nullptr), "layer_step_launch(null workspace)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, short_ws, picks, nullptr), "layer_step_launch(workspace one short)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, -1, ws, picks, nullptr), "layer_step_launch(pos -1)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, kLSteps, ws, picks, nullptr), "layer_step_launch(pos n_pos)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, ws, {}, nullptr), "layer_step_launch(MoE without picks)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, ws, {picks.idx, nullptr, picks.capacity}, nullptr), "layer_step_launch(MoE, null pick weights)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, ws, {nullptr, picks.weight, picks.capacity}, nullptr), "layer_step_launch(MoE, null pick indices)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, ws, {picks.idx, picks.weight, kLTopK - 1}, nullptr), "layer_step_launch(MoE, picks one short)");
    const auto broken = [&](const SeededLayer& l, LayerCaches& c, const ergo::MoePicks& p, void (*edit)(ergo::LayerDevice&),
                            const char* what) {
        ergo::LayerDevice bad = l.dl;
        edit(bad);
        refused(ergo::layer_step_launch(bad, h, c.dk.p, c.dv.p, 0, ws, p, nullptr), what);
    };
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.hidden = 0; }, "layer_step_launch(hidden 0)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.attn.hidden = kHidden / 2; }, "layer_step_launch(attention hidden mismatch)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.dense_ff = -1; }, "layer_step_launch(dense_ff -1)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.up = nullptr; }, "layer_step_launch(dense, null up)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.down = nullptr; }, "layer_step_launch(dense, null down)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.attn_norm = nullptr; }, "layer_step_launch(null attn_norm)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.attn_post_norm = nullptr; }, "layer_step_launch(null attn_post_norm)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.attn_gate = nullptr; }, "layer_step_launch(null attn_gate)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.ffn_norm = nullptr; }, "layer_step_launch(null ffn_norm)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.ffn_post_norm = nullptr; }, "layer_step_launch(null ffn_post_norm)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.ffn_gate = nullptr; }, "layer_step_launch(null ffn_gate)");
    broken(l1, c1, picks, [](ergo::LayerDevice& d) { d.moe.hidden = kHidden / 2; }, "layer_step_launch(MoE hidden mismatch)");
}

/// layer_step_launch against ref::layer_step over kLSteps decode steps of a dense, global layer 0 and an MoE, local
/// layer 1 (window 3, RoPE), on a fresh residual stream each step.  Each layer is checked on equal inputs (layer 1
/// gets the reference's layer 0 output), and the same step also runs end to end on the device (layer 0 into layer 1,
/// its own caches, no resync) against the reference's chain.  The residual stream is float on both sides (the device
/// norms and gates in float, the reference's in double), so it is held to kUlpTol BF16 ulps, not to exactness.
void test_layer_step() {
    std::mt19937 gen(kSeed + 501u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    DevPool pool;
    SeededLayer l0, l1;
    seed_layer(l0, gen, pool, true, 0);
    seed_layer(l1, gen, pool, false, 3);
    LayerCaches c0, c1, e0, e1;   // e0, e1: the device's own caches for the end-to-end chain
    const int64_t ws = std::max(ergo::layer_workspace_floats(l0.dl), ergo::layer_workspace_floats(l1.dl));
    Dev<float> d_h((size_t) kHidden), d_e((size_t) kHidden), d_ws((size_t) ws);
    const ergo::DeviceSpan wsp{d_ws.p, ws};
    std::vector<float> h((size_t) kHidden), want(h.size()), got(h.size()), chain(h.size());
    std::vector<int> wi((size_t) kLTopK);
    std::vector<float> ww((size_t) kLTopK), gw((size_t) kLTopK), ew((size_t) kLTopK);
    std::vector<int32_t> gi((size_t) kLTopK, -7), ei((size_t) kLTopK, -7);
    double worst0 = 0.0, worst1 = 0.0, worst_chain = 0.0;
    for (int pos = 0; pos < kLSteps; ++pos) {
        for (float& v : h) v = dist(gen) * 2.0f;
        const std::string tag = "layer_step pos " + std::to_string(pos);
        want = h;
        d_h.put(h.data(), h.size());
        d_e.put(h.data(), h.size());
        check(ergo::layer_step_launch(l0.dl, d_h.p, c0.dk.p, c0.dv.p, pos, wsp, {}, nullptr), "layer_step_launch 0");
        check(ergo::layer_step_launch(l0.dl, d_e.p, e0.dk.p, e0.dv.p, pos, wsp, {}, nullptr), "layer_step_launch e0");
        ref::layer_step(l0.hl, want.data(), c0.k.data(), c0.v.data(), pos, nullptr, nullptr);
        d_h.get(got.data(), got.size());
        worst0 = std::fmax(worst0, max_ulps(got, want, tag + " layer 0"));
        d_h.put(want.data(), want.size());
        c0.sync_row(pos);
        check(ergo::layer_step_launch(l1.dl, d_h.p, c1.dk.p, c1.dv.p, pos, wsp, {gi.data(), gw.data(), kLTopK}, nullptr),
              "layer_step_launch 1");
        check(ergo::layer_step_launch(l1.dl, d_e.p, e1.dk.p, e1.dv.p, pos, wsp, {ei.data(), ew.data(), kLTopK}, nullptr),
              "layer_step_launch e1");
        ref::layer_step(l1.hl, want.data(), c1.k.data(), c1.v.data(), pos, wi.data(), ww.data());
        d_h.get(got.data(), got.size());
        d_e.get(chain.data(), chain.size());
        for (int k = 0; k < kLTopK; ++k)
            expect(gi[(size_t) k] == wi[(size_t) k] && ei[(size_t) k] == wi[(size_t) k], where((tag + " layer 1 pick").c_str(), k));
        worst1 = std::fmax(worst1, max_ulps(got, want, tag + " layer 1"));
        worst_chain = std::fmax(worst_chain, max_ulps(chain, want, tag + " end to end"));
        c1.sync_row(pos);
    }
    std::printf("layer_step: dense layer 0 worst %s ulps, MoE layer 1 worst %s, end to end worst %s over %d steps\n",
                num(worst0).c_str(), num(worst1).c_str(), num(worst_chain).c_str(), kLSteps);
    check_layer_refusals(l0, l1, c0, c1, d_h.p, wsp, {gi.data(), gw.data(), kLTopK});
}


/// The decode head's test geometry: hidden 64, an odd vocabulary past one argmax block's stride.
constexpr int kHVocab = 4099;

/// embed_launch against ref::embed: the first, a middle and the last token, bit-exact (a BF16 widening), and refusals.
void test_embed() {
    std::mt19937 gen(kSeed + 601u);
    const std::vector<uint16_t> embd = seeded_bf16(gen, (size_t) kHVocab * kHidden, 1.0f);
    Dev<uint16_t> d_embd(embd.size());
    d_embd.put(embd.data(), embd.size());
    Dev<float> d_h((size_t) kHidden);
    std::vector<float> got((size_t) kHidden), want((size_t) kHidden);
    for (const int id : {0, 7, kHVocab - 1}) {
        check(ergo::embed_launch(d_embd.p, kHidden, kHVocab, id, d_h.p, nullptr), "embed_launch");
        d_h.get(got.data(), got.size());
        ref::embed(embd.data(), kHidden, id, want.data());
        expect(std::memcmp(got.data(), want.data(), sizeof(float) * got.size()) == 0, "embed id " + std::to_string(id));
    }
    // several blocks and a ragged tail, with a sentinel past the end that must stay put
    constexpr int kWide = 256 * 2 + 3;   // ops.cu's kThreads (256) times two plus a ragged tail
    const std::vector<uint16_t> wide = seeded_bf16(gen, (size_t) 4 * kWide, 1.0f);
    Dev<uint16_t> d_wide(wide.size());
    d_wide.put(wide.data(), wide.size());
    std::vector<float> wgot((size_t) kWide + 1, 12345.0f), wwant((size_t) kWide);
    Dev<float> d_wh(wgot.size());
    d_wh.put(wgot.data(), wgot.size());
    check(ergo::embed_launch(d_wide.p, kWide, 4, 3, d_wh.p, nullptr), "embed_launch wide");
    d_wh.get(wgot.data(), wgot.size());
    ref::embed(wide.data(), kWide, 3, wwant.data());
    expect(std::memcmp(wgot.data(), wwant.data(), sizeof(float) * kWide) == 0, "embed hidden 515");
    expect(wgot[(size_t) kWide] == 12345.0f, "embed hidden 515: the sentinel past the row is untouched");
    expect_refused(ergo::embed_launch(d_embd.p, kHidden, kHVocab, -1, d_h.p, nullptr), "embed_launch(id -1)");
    expect_refused(ergo::embed_launch(d_embd.p, kHidden, kHVocab, kHVocab, d_h.p, nullptr), "embed_launch(id vocab)");
    expect_refused(ergo::embed_launch(nullptr, kHidden, kHVocab, 0, d_h.p, nullptr), "embed_launch(null embd)");
    expect_refused(ergo::embed_launch(d_embd.p, kHidden, kHVocab, 0, nullptr, nullptr), "embed_launch(null h)");
    expect_refused(ergo::embed_launch(d_embd.p, 0, kHVocab, 0, d_h.p, nullptr), "embed_launch(hidden 0)");
}

/// argmax_launch on v, read back.
int device_argmax(const std::vector<float>& v) {
    Dev<float> d_v(v.size());
    Dev<int32_t> d_out(1);
    d_v.put(v.data(), v.size());
    check(ergo::argmax_launch(d_v.p, (int) v.size(), d_out.p, nullptr), "argmax_launch");
    int32_t got = -7;
    d_out.get(&got, 1);
    return got;
}

/// argmax_launch on crafted vectors against ref::argmax: ties inside a thread's stride and across threads, NaNs,
/// all NaN, one value, the winner last.
void test_argmax() {
    const float nan = std::nanf("");
    std::vector<float> big((size_t) 5000, -1.0f);
    big.back() = 3.0f;
    std::vector<float> ties((size_t) 3000, 0.0f);
    ties[1500] = ties[2500] = 0.5f;   // two threads' strides: the reduction must keep the lower index
    constexpr int kA = ergo::kArgmaxThreads;
    std::vector<float> lanes((size_t) 2 * kA, -2.0f);
    lanes[kA - 1] = lanes[3] = 9.0f;          // two lanes of the first stride
    std::vector<float> lanes_rev((size_t) 2 * kA, -2.0f);
    lanes_rev[kA + 3] = lanes_rev[kA - 1] = 9.0f;   // thread 3's second element against thread kA-1's first
    const std::vector<std::vector<float>> cases = {
        {1.0f}, {2.0f, 2.0f, 1.0f}, {nan, 1.0f, 3.0f, 3.0f}, {nan, nan}, {-INFINITY, -5.0f}, big, ties, lanes, lanes_rev};
    for (size_t c = 0; c < cases.size(); ++c) {
        const int got = device_argmax(cases[c]), want = ref::argmax(cases[c].data(), (int) cases[c].size());
        expect(got == want, "argmax case " + std::to_string(c) + " is " + std::to_string(got) + ", want " + std::to_string(want));
    }
    expect(ref::argmax(cases[3].data(), 2) == -1, "ref argmax all NaN");
    expect(ref::argmax(ties.data(), (int) ties.size()) == 1500, "ref argmax tie goes to the lower index");
    expect(device_argmax(ties) == 1500 && device_argmax(lanes) == 3 && device_argmax(lanes_rev) == kA - 1, "device argmax ties");
    Dev<float> d_v(4);
    Dev<int32_t> d_out(1);
    expect_refused(ergo::argmax_launch(nullptr, 4, d_out.p, nullptr), "argmax_launch(null v)");
    expect_refused(ergo::argmax_launch(d_v.p, 4, nullptr, nullptr), "argmax_launch(null out)");
    expect_refused(ergo::argmax_launch(d_v.p, 0, d_out.p, nullptr), "argmax_launch(n 0)");
    expect_refused(ergo::argmax_launch(d_v.p, INT_MAX, d_out.p, nullptr), "argmax_launch(n INT_MAX)");
    expect_refused(ergo::argmax_launch(d_v.p, INT_MAX - ergo::kArgmaxThreads + 1, d_out.p, nullptr), "argmax_launch(n one past the bound)");
}

/// lm_head_launch against ref::lm_head on a seeded head (hidden 64, vocab 4099): every logit within kUlpTol BF16
/// ulps (the device sums in float, the reference in double), and greedy picks the same token on the device logits
/// as the reference's argmax of them.
void test_lm_head() {
    std::mt19937 gen(kSeed + 602u);
    const std::vector<uint16_t> out_w = seeded_bf16(gen, (size_t) kHVocab * kHidden, 0.2f);
    const std::vector<float> norm_w = seeded_floats(gen, kHidden, 1.0f, 0.5f), h = seeded_floats(gen, kHidden, 0.0f, 3.0f);
    Dev<uint16_t> d_w(out_w.size());
    Dev<float> d_n(norm_w.size()), d_h(h.size()), d_logits((size_t) kHVocab), d_ws((size_t) kHidden);
    Dev<int32_t> d_pick(1);
    d_w.put(out_w.data(), out_w.size()); d_n.put(norm_w.data(), norm_w.size()); d_h.put(h.data(), h.size());
    ergo::HeadDevice hd;
    hd.hidden = kHidden; hd.vocab = kHVocab; hd.eps = kEps; hd.out_w = d_w.p; hd.norm_w = d_n.p;
    const ergo::DeviceSpan ws{d_ws.p, ergo::head_workspace_floats(hd)};
    check(ergo::lm_head_launch(hd, d_h.p, d_logits.p, ws, nullptr), "lm_head_launch");
    check(ergo::argmax_launch(d_logits.p, kHVocab, d_pick.p, nullptr), "argmax_launch logits");
    std::vector<float> got((size_t) kHVocab), want((size_t) kHVocab);
    d_logits.get(got.data(), got.size());
    int32_t pick = -7;
    d_pick.get(&pick, 1);
    ref::lm_head(out_w.data(), norm_w.data(), kHidden, kHVocab, kEps, h.data(), want.data());
    expect_ulps(got, want, "lm_head");
    expect(pick == ref::argmax(got.data(), kHVocab), "greedy pick on the device logits");
    expect(pick == ref::argmax(want.data(), kHVocab), "greedy pick matches the reference's logits");
    std::printf("lm_head vocab %d: greedy pick %d (reference %d)\n", kHVocab, pick, ref::argmax(want.data(), kHVocab));
    expect_refused(ergo::lm_head_launch(hd, nullptr, d_logits.p, ws, nullptr), "lm_head_launch(null h)");
    expect_refused(ergo::lm_head_launch(hd, d_h.p, nullptr, ws, nullptr), "lm_head_launch(null logits)");
    expect_refused(ergo::lm_head_launch(hd, d_h.p, d_logits.p, {d_ws.p, kHidden - 1}, nullptr), "lm_head_launch(workspace one short)");
    ergo::HeadDevice bad = hd;
    bad.norm_w = nullptr;
    expect_refused(ergo::lm_head_launch(bad, d_h.p, d_logits.p, ws, nullptr), "lm_head_launch(null norm)");
    bad = hd;
    bad.vocab = 0;
    expect_refused(ergo::lm_head_launch(bad, d_h.p, d_logits.p, ws, nullptr), "lm_head_launch(vocab 0)");
}

/// KvCache: layer slices are contiguous and disjoint, out-of-range layers and unset caches give null, and the
/// size helper refuses non-positive counts and int64 overflow.
void test_kv_cache() {
    constexpr int kLayers = 3, kPos = 5, kRow = 32;
    const int64_t n = ergo::kv_cache_floats(kLayers, kPos, kRow);
    expect(n == (int64_t) kLayers * kPos * kRow, "kv_cache_floats");
    expect(ergo::kv_cache_floats(0, kPos, kRow) == 0 && ergo::kv_cache_floats(kLayers, -1, kRow) == 0, "kv_cache_floats refuses");
    expect(ergo::kv_cache_floats(INT_MAX, INT_MAX, INT_MAX) == 0, "kv_cache_floats overflow");
    std::vector<float> k((size_t) n), v((size_t) n);
    const ergo::KvCache c{k.data(), v.data(), kLayers, kPos, kRow};
    for (int l = 0; l < kLayers; ++l) {
        expect(ergo::kv_layer_k(c, l) == k.data() + (size_t) l * kPos * kRow, "kv_layer_k " + std::to_string(l));
        expect(ergo::kv_layer_v(c, l) == v.data() + (size_t) l * kPos * kRow, "kv_layer_v " + std::to_string(l));
    }
    expect(ergo::kv_layer_k(c, kLayers - 1) + (size_t) kPos * kRow == k.data() + n, "last layer ends at the cache end");
    expect(!ergo::kv_layer_k(c, -1) && !ergo::kv_layer_k(c, kLayers) && !ergo::kv_layer_v(c, kLayers), "out-of-range layer");
    expect(!ergo::kv_layer_k(ergo::KvCache{}, 0) && !ergo::kv_layer_v(ergo::KvCache{}, 0), "unset cache");
    const ergo::KvCache no_rows{k.data(), v.data(), kLayers, 0, kRow};
    expect(!ergo::kv_layer_k(no_rows, 0) && ergo::kv_layer_offset(no_rows, 0) == -1, "a cache of 0 positions");
    const ergo::KvCache huge{k.data(), v.data(), INT_MAX, INT_MAX, INT_MAX};
    expect(ergo::kv_layer_offset(huge, 1) == -1 && !ergo::kv_layer_v(huge, 1), "a cache past int64");
}


/// Every input decode_step_launch checks, each broken alone; nothing may be launched, so the sentinel logits and
/// pick, the KV caches and the workspace must all come back untouched.
void check_decode_refusals(const ergo::ModelDevice& m, const ergo::DeviceSpan& ws, const ergo::MoePicks& picks,
                           float* logits, int32_t* pick) {
    const std::vector<float> sentinel((size_t) m.vocab, 7.5f);
    check(cudaMemcpy(logits, sentinel.data(), sizeof(float) * sentinel.size(), cudaMemcpyHostToDevice), "sentinel");
    const int32_t pick0 = -3;
    check(cudaMemcpy(pick, &pick0, sizeof pick0, cudaMemcpyHostToDevice), "sentinel pick");
    const size_t kv_floats = (size_t) m.kv.n_layers * (size_t) m.kv.n_pos * (size_t) m.kv.row_floats;
    const auto snapshot = [&]() {
        std::vector<float> s(2 * kv_floats + (size_t) ws.floats);
        check(cudaMemcpy(s.data(), m.kv.k, sizeof(float) * kv_floats, cudaMemcpyDeviceToHost), "snapshot k");
        check(cudaMemcpy(s.data() + kv_floats, m.kv.v, sizeof(float) * kv_floats, cudaMemcpyDeviceToHost), "snapshot v");
        check(cudaMemcpy(s.data() + 2 * kv_floats, ws.p, sizeof(float) * (size_t) ws.floats, cudaMemcpyDeviceToHost),
              "snapshot ws");
        return s;
    };
    const std::vector<float> state0 = snapshot();
    const auto refused = [&](const ergo::ModelDevice& mm, int token, int pos, const ergo::DeviceSpan& w, const char* what) {
        expect_refused(ergo::decode_step_launch(mm, token, pos, w, picks, logits, pick, nullptr), what);
    };
    refused(m, -1, 0, ws, "decode_step_launch(token -1)");
    refused(m, m.vocab, 0, ws, "decode_step_launch(token vocab)");
    refused(m, 0, -1, ws, "decode_step_launch(pos -1)");
    refused(m, 0, m.kv.n_pos, ws, "decode_step_launch(pos n_pos)");
    refused(m, 0, 0, {ws.p, ws.floats - 1}, "decode_step_launch(workspace one short)");
    refused(m, 0, 0, {nullptr, ws.floats}, "decode_step_launch(null workspace)");
    expect_refused(ergo::decode_step_launch(m, 0, 0, ws, picks, nullptr, pick, nullptr), "decode_step_launch(null logits)");
    expect_refused(ergo::decode_step_launch(m, 0, 0, ws, picks, logits, nullptr, nullptr), "decode_step_launch(null pick)");
    const auto broken = [&](void (*edit)(ergo::ModelDevice&), const char* what) {
        ergo::ModelDevice bad = m;
        edit(bad);
        refused(bad, 0, 0, ws, what);
    };
    broken([](ergo::ModelDevice& d) { d.kv.n_layers = d.n_layers - 1; }, "decode_step_launch(kv layers mismatch)");
    broken([](ergo::ModelDevice& d) { d.kv.row_floats += 1; }, "decode_step_launch(kv rows mismatch)");
    broken([](ergo::ModelDevice& d) { d.kv.k = nullptr; }, "decode_step_launch(null kv k)");
    broken([](ergo::ModelDevice& d) { d.head.vocab -= 1; }, "decode_step_launch(head vocab mismatch)");
    broken([](ergo::ModelDevice& d) { d.layers = nullptr; }, "decode_step_launch(null layers)");
    broken([](ergo::ModelDevice& d) { d.embd = nullptr; }, "decode_step_launch(null embd)");
    broken([](ergo::ModelDevice& d) { d.kv.v = nullptr; }, "decode_step_launch(null kv v)");
    broken([](ergo::ModelDevice& d) { d.head.hidden -= 1; }, "decode_step_launch(head hidden mismatch)");
    // the head is the last launch: a head lm_head_launch would refuse must be refused before the layers write
    broken([](ergo::ModelDevice& d) { d.head.out_w = nullptr; }, "decode_step_launch(null head weight)");
    broken([](ergo::ModelDevice& d) { d.head.norm_w = nullptr; }, "decode_step_launch(null head norm)");
    // model and head agree, so only the matvec grid limit in head_valid can refuse this before the layers run
    broken([](ergo::ModelDevice& d) { d.vocab = INT_MAX; d.head.vocab = INT_MAX; }, "decode_step_launch(head vocab past the matvec grid)");
    broken([](ergo::ModelDevice& d) { d.n_layers = 0; d.kv.n_layers = 0; }, "decode_step_launch(0 layers)");
    broken([](ergo::ModelDevice& d) { d.kv.n_pos = INT_MAX; d.kv.row_floats = INT_MAX; }, "decode_step_launch(kv past int64)");
    expect_refused(ergo::decode_step_launch(m, 0, 0, ws, {picks.idx, picks.weight, picks.capacity - 1}, logits, pick, nullptr),
                   "decode_step_launch(picks one short)");
    // the last layer alone disagreeing with the model: a check that stops at the first layer misses these
    std::vector<ergo::LayerDevice> copy(m.layers, m.layers + m.n_layers);
    const auto last_broken = [&](void (*edit)(ergo::LayerDevice&), const char* what) {
        std::vector<ergo::LayerDevice> c = copy;
        edit(c.back());
        ergo::ModelDevice bad = m;
        bad.layers = c.data();
        refused(bad, 0, 0, ws, what);
    };
    last_broken([](ergo::LayerDevice& L) { L.hidden -= 1; }, "decode_step_launch(last layer hidden)");
    last_broken([](ergo::LayerDevice& L) { L.attn.n_pos -= 1; }, "decode_step_launch(last layer n_pos)");
    last_broken([](ergo::LayerDevice& L) { L.attn.n_kv *= 2; }, "decode_step_launch(last layer n_kv)");
    last_broken([](ergo::LayerDevice& L) { L.moe.hidden -= 1; }, "decode_step_launch(last layer moe hidden)");
    last_broken([](ergo::LayerDevice& L) { L.ffn_gate = nullptr; }, "decode_step_launch(last layer null ffn gate)");
    expect_refused(ergo::decode_step_launch(m, 0, 0, ws, {picks.idx, nullptr, picks.capacity}, logits, pick, nullptr),
                   "decode_step_launch(null pick weights)");
    check(cudaDeviceSynchronize(), "refusals sync");
    expect(snapshot() == state0, "decode_step refusals left the KV caches and the workspace untouched");
    std::vector<float> after((size_t) m.vocab);
    int32_t pick_after = 0;
    check(cudaMemcpy(after.data(), logits, sizeof(float) * after.size(), cudaMemcpyDeviceToHost), "after");
    check(cudaMemcpy(&pick_after, pick, sizeof pick_after, cudaMemcpyDeviceToHost), "pick after");
    expect(after == sentinel && pick_after == pick0, "decode_step refusals left logits and pick untouched");
}

/// decode_step_launch against ref::decode_step on a seeded 3-layer model (a dense global layer, an MoE local layer
/// with RoPE, an MoE global layer; hidden 64, vocab 4099) over kLSteps greedy steps.  Each side keeps its own KV
/// caches for the whole run (no resync), and the next token is the device's pick fed to both: every logit within
/// kUlpTol BF16 ulps and the same pick at every step.
void test_decode_step() {
    constexpr int kLayers = 3;
    std::mt19937 gen(kSeed + 701u);
    DevPool pool;
    SeededLayer layers[kLayers];
    seed_layer(layers[0], gen, pool, true, 0);
    seed_layer(layers[1], gen, pool, false, 3);
    seed_layer(layers[2], gen, pool, false, 0);
    const std::vector<uint16_t> embd = seeded_bf16(gen, (size_t) kHVocab * kHidden, 1.0f);
    const std::vector<uint16_t> out_w = seeded_bf16(gen, (size_t) kHVocab * kHidden, 0.2f);
    const std::vector<float> out_norm = seeded_floats(gen, kHidden, 1.0f, 0.5f);
    std::vector<ref::LayerWeights> hl;
    std::vector<ergo::LayerDevice> dl;
    for (const SeededLayer& s : layers) {
        hl.push_back(s.hl);
        dl.push_back(s.dl);
    }
    const ref::ModelWeights hm{kHidden, kHVocab, kEps, embd.data(), hl.data(), kLayers, out_w.data(), out_norm.data()};
    constexpr int kRow = kLNkv * kLHd;
    const int64_t kvn = ergo::kv_cache_floats(kLayers, kLSteps, kRow);
    Dev<float> d_k((size_t) kvn), d_v((size_t) kvn);
    ergo::ModelDevice dm;
    dm.hidden = kHidden; dm.vocab = kHVocab; dm.embd = pool.put(embd); dm.layers = dl.data(); dm.n_layers = kLayers;
    dm.head = ergo::HeadDevice{kHidden, kHVocab, kEps, pool.put(out_w), pool.put(out_norm)};
    dm.kv = ergo::KvCache{d_k.p, d_v.p, kLayers, kLSteps, kRow};
    std::vector<std::vector<float>> hk((size_t) kLayers, std::vector<float>((size_t) kLSteps * kRow)), hv = hk;
    std::vector<float*> kp, vp;
    for (int l = 0; l < kLayers; ++l) {
        kp.push_back(hk[(size_t) l].data());
        vp.push_back(hv[(size_t) l].data());
    }
    const int64_t ws_floats = ergo::decode_workspace_floats(dm);
    Dev<float> d_ws((size_t) ws_floats), d_logits((size_t) kHVocab);
    const ergo::DeviceSpan wsp{d_ws.p, ws_floats};
    Dev<int32_t> d_pick(1);
    std::vector<int32_t> gi((size_t) kLTopK);
    std::vector<float> gw((size_t) kLTopK), got((size_t) kHVocab), want((size_t) kHVocab);
    int token = 17;
    std::string seq;
    for (int pos = 0; pos < kLSteps; ++pos) {
        const std::string tag = "decode_step pos " + std::to_string(pos);
        check(ergo::decode_step_launch(dm, token, pos, wsp, {gi.data(), gw.data(), kLTopK}, d_logits.p, d_pick.p, nullptr), tag.c_str());
        int32_t pick = -7;
        d_logits.get(got.data(), got.size());
        d_pick.get(&pick, 1);
        const int want_pick = ref::decode_step(hm, token, pos, kp.data(), vp.data(), want.data());
        expect_ulps(got, want, tag);
        expect(pick == want_pick, tag + ": pick " + std::to_string(pick) + ", reference " + std::to_string(want_pick));
        token = pick;
        seq += " " + std::to_string(pick);
    }
    std::printf("decode_step: %d layers, %d greedy steps, picks%s\n", kLayers, kLSteps, seq.c_str());
    check_decode_refusals(dm, wsp, {gi.data(), gw.data(), kLTopK}, d_logits.p, d_pick.p);
}

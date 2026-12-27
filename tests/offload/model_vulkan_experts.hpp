// tests/offload/model_vulkan_experts.hpp - the modes of model_vulkan_test about the coded expert kernel (VulkanOptions::expert_kernel): through the whole model, and refused where it cannot run.
#pragma once

#include "basalt/kernels/f16_bits.hpp"
#include "model_vulkan_common.hpp"

namespace {

struct ExpertModes {
    const std::string& path;          // the pack on disk
    const q4::VulkanOptions& base;

    q4::VulkanOptions with_kernel(backend::ExpertKernel k, int card_slots = E) const {
        q4::VulkanOptions o = base;
        o.expert_kernel = k;
        o.expert_card_slots = card_slots;
        return o;
    }
    static bool same_logits(const Trace& a, const Trace& b) { return a.ok && b.ok && !a.logits.empty() && a.logits == b.logits; }

    // KernelChoices::expert_kernel where the experts are too narrow for it: refused by name before anything is loaded, and auto runs the plain kernel's bits
    int mode_expert_kernel_refused() {
        for (const auto& r : {std::pair<backend::ExpertKernel, const char*>{backend::ExpertKernel::Fp16, "n_ff 128"}, {backend::ExpertKernel::Tile, "not built"}}) {
            const Trace t = run_model(path, with_kernel(r.first));
            CHECK_MSG(!t.ok && has(t.why, "the kernel choices") && has(t.why, r.second) && t.logits.empty(), "want a refusal with \"%s\": %s", r.second, t.ok ? "it ran" : t.why.c_str());
            std::printf("refused: %s\n", t.why.c_str());
        }
        const Trace plain = run_model(path, with_kernel(backend::ExpertKernel::Plain)), fallback = run_model(path, with_kernel(backend::ExpertKernel::Auto));
        CHECK_MSG(same_logits(plain, fallback), "auto is not the plain kernel's bits: %s %s", plain.why.c_str(), fallback.why.c_str());
        CHECK_MSG(has(fallback.ran, "moe_gate_up_grouped_nvfp4 ") && !has(fallback.ran, "moe_experts_mma"), "auto: %s", fallback.ran.c_str());
        return finish("model_vulkan_test expert_kernel (refused)");
    }

    // the fp16 kernel through the model: a prompt read in chunks and then a window, or token by token, leaves the same bytes; it is near the plain kernel; the matrix shaders ran and the plain ones did not
    int mode_expert_kernel() {
        q8_flips_selftest();   // the quantizer's own arithmetic, on the host, before any device
        const Trace fp16 = run_model(path, with_kernel(backend::ExpertKernel::Fp16));
        if (!fp16.ok && std::getenv("BASALT_TEST_EXPECT_COOPMAT") == nullptr) {
            std::printf("SKIP: %s\n", fp16.why.c_str());
            return kSkipExit;
        }
        fp16_against_plain(fp16);
        fp16_groupings();
        fp16_refusals();
        return finish("model_vulkan_test expert_kernel");
    }

    void fp16_against_plain(const Trace& fp16) {
        const Trace chosen = run_model(path, with_kernel(backend::ExpertKernel::Auto)), plain = run_model(path, with_kernel(backend::ExpertKernel::Plain), &fp16.tokens);
        CHECK_MSG(fp16.ok && same_logits(fp16, chosen), "fp16 by name and by auto: %s %s", fp16.why.c_str(), chosen.why.c_str());
        CHECK_MSG(has(fp16.ran, "ran: moe_experts_mma_gate_up ") && has(fp16.ran, "ran: moe_experts_mma_down ") && !has(fp16.ran, "grouped_nvfp4"), "fp16: %s", fp16.ran.c_str());
        CHECK_MSG(plain.ok && !has(plain.ran, "moe_experts_mma") && !same_logits(fp16, plain), "plain: %s %s", plain.why.c_str(), plain.ran.c_str());
        against_plain_steps("fp16", fp16, with_kernel(backend::ExpertKernel::Fp16));
        q4::VulkanOptions one = with_kernel(backend::ExpertKernel::Fp16);   // KernelChoices::expert_one_token: a decode step's experts through their own kernel, the same tokens
        one.expert_one_token = true;
        const Trace single = run_model(path, one, &fp16.tokens);
        CHECK_MSG(single.ok && has(single.ran, "ran: moe_experts_one_gate_up ") && has(single.ran, "ran: moe_experts_one_down ") && !has(single.ran, "moe_experts_mma"), "one token: %s %s", single.why.c_str(), single.ran.c_str());
        CHECK_MSG(single.tokens == fp16.tokens, "one token: other picks than the fp16 kernel's");
        if (single.ok) against_plain_steps("one token", single, one);
    }

    // The router's scores of every step and layer, the same tokens through one kernel, and the experts' input of every layer (the row the quantizer reads).
    struct Scores {
        bool ok = false;
        std::string why;
        std::vector<std::vector<std::vector<float>>> of;    // [step][layer][expert]: the router's scores
        std::vector<std::vector<std::vector<float>>> in;    // [step][layer][value]: the experts' input, the row the Q8_0 quantizer reads
        std::vector<std::vector<std::vector<float>>> hid;   // [step][layer][value]: the experts' hidden rows, which it reads before down
        std::vector<std::vector<float>> logits;
        uint32_t q8_rule = 0;                               // the rule of the device that ran the kernel (VulkanDevice::q8_rule)
    };
    Scores router_scores(const q4::VulkanOptions& opt, const std::vector<int>& tokens) {
        Scores out;
        Env e;
        open_or_skip(e);
        out.q8_rule = e.dev->q8_rule();
        q4::VulkanModel model;
        if (!model.open(*e.dev, modelpack::kProfile, path, opt, out.why)) return out;
        for (const int token : tokens) {
            q4::StepTrace t;
            t.want_ops = true;
            t.want_experts_hidden = true;
            t.only_op = "";   // every op is kept, and the two this test wants are picked out of them: the router's scores and the experts' input
            std::vector<float> lg;
            int greedy = 0;
            if (!model.step(token, &lg, greedy, out.why, &t)) return out;
            out.logits.push_back(lg);
            out.of.emplace_back();
            out.in.emplace_back();
            out.hid.emplace_back();
            for (const q4::TracedOp& o : t.ops) {
                if (o.name == "router_logits") out.of.back().push_back(o.values);
                else if (o.name == "hc_ffn_read") out.in.back().push_back(o.values);
                else if (o.name == "experts_hidden") out.hid.back().push_back(o.values);
            }
        }
        out.ok = true;
        return out;
    }

    // fp16 adds in another order than the plain kernel, so the router's scores move in their last bits, and where the last expert taken and the first one left out are closer than that, the other one is
    // taken: another expert, another output. So a step is compared in three kinds. (a) Every layer takes the same experts and the quantizer's bytes of the experts' input are the same: the logits are
    // the plain kernel's within kQuietLogits. (b) The same experts, but the quantizer's bytes of the experts' input or of their hidden rows flipped: both go through the Q8_0 quantizer (one fp16 scale for 32
    // values, the code of every value round to even), and a last-bit change of the input can move one block's scale over an fp16 rounding edge. That is allowed only where the two values before the
    // rounding were closer than kFlipDistance relative, at the FIRST layer that flips (the flips after it are a consequence of that one); such a step's logits are within kFlipLogitsALayer for each layer from there on, and there are
    // few such steps. (c) Another expert: at the FIRST layer that does, the two experts' scores are closer than what the scores moved there (a near-tie, shown and counted), and there are few such
    // steps.
    // The logits of a step whose experts and quantizer's bytes are the plain kernel's. Both kernels round their sums, each by at most kExpertError of the row (the largest that
    // vulkan_moe_experts_test measured on a GB10, 4.2e-6, gate and up of 2048 x 512), and the layers pass it on: two kernels, LAYERS layers.
    static constexpr double kExpertError = 4.3e-6;
    static constexpr double kQuietLogits = 2 * kExpertError * LAYERS;
    static constexpr double kFlipDistance = 1e-6;   // how close the two values before the rounding must be, relative, for a flip to be allowed: a last-bit difference of the input
    static constexpr double kFlipLogitsALayer = 0.005;   // the logits of a step with a flip, for each layer the flip passes through: the block's scale moved by a part in a thousand, and each layer makes more of it
    static constexpr int kFlipSteps = 2;           // at most this many of the steps may have a flip of the quantizer's bytes
    static constexpr int kOtherSteps = 2;          // at most this many of the steps may take another expert
    static constexpr double kNearTieFactor = 2;    // a near-tie: the gap between the last taken and the first left out is at most this times what the scores moved
    static constexpr int kQ8Block = 32;            // the Q8_0 quantizer's block: one scale for 32 values
    static constexpr int kQ8Levels = 127;          // the Q8_0 quantizer's levels: the scale of a block is its largest value / 127

    // The Q8_0 quantizer's own arithmetic, on the host: a block of 32 values, the scale it stores (the largest value / 127, rounded to fp16) and the code of every value (the value times the
    // multiplier, rounded to the nearest even). `rule` is the rule of the device that ran the kernel (VulkanDevice::q8_rule), which this test takes as it is: the shader's divisions are
    // exact (div_rne) and a host division is that same single rounding, so the scales and the codes here are the shader's.
    struct Q8Block {
        float amax = 0;    // the largest value of the block, in absolute value
        float d = 0;       // the scale before its fp16 rounding
        float id = 0;      // the multiplier of the codes
        uint16_t d16 = 0;  // the scale as the shader stores it
    };
    static Q8Block q8_block(const float* x, uint32_t rule) {
        Q8Block b;
        for (int j = 0; j < kQ8Block; ++j) b.amax = std::max(b.amax, std::fabs(x[j]));
        b.d = b.amax / (float) kQ8Levels;
        b.id = rule == VulkanDevice::kQ8RuleRatio ? (b.amax != 0.0f ? (float) kQ8Levels / b.amax : 0.0f) : (b.d != 0.0f ? 1.0f / b.d : 0.0f);
        b.d16 = basalt::kernels::f16_from_f32(b.d);
        return b;
    }

    // A place where the two inputs of a layer give the quantizer other bytes: the scale of a block (its fp16 bits differ) or the code of a value (the two values, before the rounding, fall on
    // other sides of an edge). `distance` is how close the two values were before the rounding, relative to the larger one.
    struct Q8Flip {
        bool scale = false;            // the block's scale, not a value's code
        size_t block = 0;              // the block of 32 values
        size_t value = 0;              // the value's place in the row (a code flip)
        double distance = 0;           // the relative distance of the two values before the rounding
        double a = 0, b = 0;           // the two values before the rounding
        uint16_t bits_a = 0, bits_b = 0;   // the two fp16 scales (a scale flip)
    };
    // the nearest integer, a tie to the even one: the shader's roundEven, which the floating point mode does not change
    static double round_even(float v) {
        const double f = std::floor((double) v), rest = (double) v - f;
        if (rest > 0.5) return f + 1;
        if (rest < 0.5) return f;
        return std::fmod(f, 2.0) == 0.0 ? f : f + 1;
    }
    // how far two values are from each other, relative to the larger one
    static double rel_dist(double a, double b) {
        const double m = std::max(std::fabs(a), std::fabs(b));
        return m > 0 ? std::fabs(a - b) / m : 0;
    }
    // the flips of one layer's two inputs: the scales and the codes of the blocks of 32 values, and where the two differ
    static std::vector<Q8Flip> q8_flips(const std::vector<float>& x, const std::vector<float>& y, uint32_t rule) {
        std::vector<Q8Flip> out;
        if (x.size() != y.size()) return out;
        for (size_t at = 0; at + kQ8Block <= x.size(); at += kQ8Block) {
            const Q8Block p = q8_block(x.data() + at, rule), q = q8_block(y.data() + at, rule);
            const size_t block = at / kQ8Block;
            if (p.d16 != q.d16) out.push_back({true, block, 0, rel_dist(p.d, q.d), p.d, q.d, p.d16, q.d16});
            for (int j = 0; j < kQ8Block; ++j) {
                const float ta = x[at + (size_t) j] * p.id, tb = y[at + (size_t) j] * q.id;
                if (round_even(ta) != round_even(tb)) out.push_back({false, block, at + (size_t) j, rel_dist(ta, tb), ta, tb, 0, 0});
            }
        }
        return out;
    }

    // the experts the two kernels take at one layer, by falling score: the same set or not, and, when not, the plain kernel's last taken and first left out and how far the scores moved
    struct Routes {
        bool same = true;
        int last = 0, first = 0;    // the plain kernel's last taken and first left out
        double gap = 0, moved = 0;   // their distance, and how far the scores moved
    };
    static Routes routes_of(const std::vector<float>& x, const std::vector<float>& y) {
        const auto best = [](const std::vector<float>& v) {   // the experts by falling score, the lower number among equals
            std::vector<int> id(v.size());
            for (size_t i = 0; i < id.size(); ++i) id[i] = (int) i;
            std::stable_sort(id.begin(), id.end(), [&](int p, int q) { return v[(size_t) p] > v[(size_t) q]; });
            return id;
        };
        Routes r;
        const std::vector<int> ia = best(x), ib = best(y);
        std::vector<int> ta(ia.begin(), ia.begin() + TOP), tb(ib.begin(), ib.begin() + TOP);
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        if (ta == tb) return r;
        r.same = false;
        r.last = ib[TOP - 1];
        r.first = ib[TOP];
        r.gap = (double) y[(size_t) r.last] - (double) y[(size_t) r.first];
        for (size_t e = 0; e < x.size(); ++e) r.moved = std::max(r.moved, std::fabs((double) x[e] - (double) y[e]));
        return r;
    }

    // The three kinds of step: the same experts and the same quantizer's bytes, the same experts and a flip of the quantizer's bytes, and another expert.
    enum Kind { kSameBytes = 0, kFlipBytes = 1, kOtherExpert = 2 };
    // What one step of the two runs showed: the first layer that differs at all, the flips of that layer, and the near-tie of the layer that took another expert.
    struct Step {
        Kind kind = kSameBytes;
        size_t layer = 0;              // the first layer that differs at all
        std::vector<Q8Flip> flips;     // the flips of that layer
        int last = 0, first = 0;       // the plain kernel's last taken and first left out
        double gap = 0, moved = 0;     // their distance, and how far the scores moved
        double off = 0;                // the logits of the step against the plain kernel's
    };
    // one step of the two runs: the first layer that differs (the experts taken, or the quantizer's bytes of the experts' input), and the near-tie where another expert is taken
    static Step step_of(const Scores& a, const Scores& b, size_t s) {
        Step k;
        k.off = worst_rel(a.logits[s], b.logits[s]);
        for (size_t l = 0; l < a.of[s].size(); ++l) {
            const Routes r = routes_of(a.of[s][l], b.of[s][l]);
            const std::vector<Q8Flip> f = q8_flips(a.in[s][l], b.in[s][l], a.q8_rule);
            if (k.flips.empty() && (!f.empty() || !r.same)) { k.layer = l; k.flips = f; }   // the first layer that flips stays: the flips after it follow from it
            if (r.same) {
                if (k.flips.empty()) { k.flips = q8_flips(a.hid[s][l], b.hid[s][l], a.q8_rule); k.layer = l; }   // the same quantizer again, over the hidden rows before down
                continue;
            }
            k.kind = kOtherExpert;
            k.last = r.last;
            k.first = r.first;
            k.gap = r.gap;
            k.moved = r.moved;
            std::printf("step %zu, layer %zu of %zu: another expert; the plain kernel's last taken (%d) and first left out (%d) are %.3g apart, the scores moved by up to %.3g; the step's logits %.3g\n", s, l, a.of[s].size(),
                        r.last, r.first, r.gap, r.moved, k.off);
            CHECK_MSG(r.gap <= kNearTieFactor * r.moved, "step %zu, layer %zu: another expert is taken, and that is no near-tie: the scores are %.3g apart and moved by %.3g", s, l, r.gap, r.moved);
            break;   // the layers after it are a consequence of this one
        }
        if (k.kind == kSameBytes && !k.flips.empty()) k.kind = kFlipBytes;
        return k;
    }

    // what a flip is: the block's scale, or a value's code
    static const char* q8_flip_name(const Q8Flip& f) { return f.scale ? "scale" : "code"; }

    // the steps of `run`, made with `opt`, against the plain kernel's over the same tokens
    void against_plain_steps(const char* name, const Trace& run, const q4::VulkanOptions& opt) {
        const Scores a = router_scores(opt, run.tokens), b = router_scores(with_kernel(backend::ExpertKernel::Plain), run.tokens);
        const bool have = a.ok && b.ok && a.of.size() == b.of.size() && !a.of.empty();
        CHECK_MSG(have, "the router's scores: %s %s", a.why.c_str(), b.why.c_str());
        if (!have) return;   // no scores to compare: the failure above is the finding
        CHECK_MSG(a.q8_rule == b.q8_rule, "the two runs used other quantizer rules: %u against %u", a.q8_rule, b.q8_rule);
        int other = 0, flipped = 0;
        double quiet = 0, flip_off = 0;
        for (size_t s = 0; s < a.of.size(); ++s) {
            CHECK_MSG(a.logits[s] == run.logits[s], "step %zu: tracing changed the logits", s);
            const bool layers = a.of[s].size() == b.of[s].size() && a.in[s].size() == a.of[s].size() && a.hid[s].size() == a.of[s].size() && b.hid[s].size() == a.of[s].size();
            CHECK_MSG(layers, "step %zu: the layers of the two runs do not line up", s);
            if (!layers) continue;   // the layers of this step do not line up: the failure above is the finding
            const Step k = step_of(a, b, s);
            for (const Q8Flip& f : k.flips) {
                if (f.scale)
                    std::printf("step %zu, layer %zu of %zu: the quantizer's scale of block %zu: %.9g against %.9g (fp16 %04x against %04x), %.3g apart before the rounding\n", s, k.layer, a.of[s].size(), f.block, f.a, f.b,
                                (int) f.bits_a, (int) f.bits_b, f.distance);
                else
                    std::printf("step %zu, layer %zu of %zu: the quantizer's code of value %zu: %.9g against %.9g, %.3g apart before the rounding\n", s, k.layer, a.of[s].size(), f.value, f.a, f.b, f.distance);
                CHECK_MSG(f.distance < kFlipDistance, "step %zu, layer %zu: the quantizer's %s flipped, and the two values were %.3g apart before the rounding (bound %.3g)", s, k.layer, q8_flip_name(f), f.distance, kFlipDistance);
            }
            if (k.kind == kOtherExpert) ++other;
            else if (k.kind == kFlipBytes) {
                ++flipped;
                flip_off = std::max(flip_off, k.off);
                const double bound = kFlipLogitsALayer * (double) (a.of[s].size() - k.layer);
                CHECK_MSG(k.off <= bound, "step %zu: a flip of the quantizer's bytes in layer %zu of %zu: the logits are %.3g apart (bound %.3g)", s, k.layer, a.of[s].size(), k.off, bound);
            }
            else quiet = std::max(quiet, k.off);
        }
        CHECK_MSG(quiet <= kQuietLogits, "steps with the same experts and the same quantizer's bytes: the logits are %.3g apart", quiet);
        CHECK_MSG(other <= kOtherSteps, "%d of %zu steps take another expert", other, a.of.size());
        CHECK_MSG(flipped <= kFlipSteps, "%d of %zu steps have a flip of the quantizer's bytes", flipped, a.of.size());
        std::printf("%s against plain over %zu steps of the same tokens: %d take another expert, %d have a flip of the quantizer's bytes; the logits of the others at most %.3g apart (bound %.3g), the steps with a flip at most %.3g apart (bound %.3g a layer it passes)\n",
                    name, a.of.size(), other, flipped, quiet, kQuietLogits, flip_off, kFlipLogitsALayer);
    }

    // The block's largest value whose scale lies on an fp16 edge: the next float above it has a scale that rounds to the other fp16 value
    static constexpr uint32_t kFloatOneBits = 0x3F800000u;   // the bits of 1.0f, where the search starts
    static constexpr int kEdgeSearch = 100000;               // how many floats to look at for such an edge: one in about 3500 of them is on one
    static float edge_amax() {
        for (uint32_t bits = kFloatOneBits; bits < kFloatOneBits + (uint32_t) kEdgeSearch; ++bits) {
            float a;
            std::memcpy(&a, &bits, sizeof a);
            if (basalt::kernels::f16_from_f32(a / (float) kQ8Levels) != basalt::kernels::f16_from_f32(std::nextafterf(a, INFINITY) / (float) kQ8Levels)) return a;
        }
        return 0.0f;
    }
    // One rule of the quantizer, on the host and without a device: the same input gives the same bytes; a scale on an fp16 edge flips; a value on a .5 edge flips its code; two inputs far apart
    // give a flip with a distance that rule (b) refuses.
    void q8_flips_selftest_rule(uint32_t rule) {
        const std::vector<float> same((size_t) kQ8Block, 0.5f);
        CHECK_MSG(q8_flips(same, same, rule).empty(), "the same input: a flip");
        const float amax = edge_amax();
        CHECK_MSG(amax > 0.0f, "no scale on an fp16 edge was found");
        std::vector<float> edge((size_t) kQ8Block, 0.0f), edge_up((size_t) kQ8Block, 0.0f);
        edge[0] = amax;
        edge_up[0] = std::nextafterf(amax, INFINITY);
        const std::vector<Q8Flip> fe = q8_flips(edge, edge_up, rule);
        CHECK_MSG(fe.size() == 1 && fe[0].scale, "a scale on an fp16 edge: %zu flips, and the first is %s", fe.size(), fe.empty() ? "none" : (fe[0].scale ? "the scale" : "a code"));
        CHECK_MSG(!fe.empty() && fe[0].distance < kFlipDistance, "a scale on an fp16 edge: the values were %.3g apart before the rounding", fe.empty() ? 0.0 : fe[0].distance);
        std::vector<float> half((size_t) kQ8Block, 0.0f), half_up((size_t) kQ8Block, 0.0f);
        half[0] = (float) kQ8Levels;
        half[1] = 0.5f;
        half_up[0] = (float) kQ8Levels;
        half_up[1] = std::nextafterf(0.5f, INFINITY);
        const std::vector<Q8Flip> fh = q8_flips(half, half_up, rule);
        CHECK_MSG(fh.size() == 1 && !fh[0].scale, "a value on a .5 edge: %zu flips, and the first is %s", fh.size(), fh.empty() ? "none" : (fh[0].scale ? "the scale" : "a code"));
        const std::vector<float> near_((size_t) kQ8Block, 1.0f), far_((size_t) kQ8Block, 2.0f);
        const std::vector<Q8Flip> ff = q8_flips(near_, far_, rule);
        CHECK_MSG(ff.size() == 1 && ff[0].scale && !(ff[0].distance < kFlipDistance), "two inputs far apart: %zu flips, and the first is %s %.3g apart before the rounding", ff.size(),
                  ff.empty() ? "none" : (ff[0].scale ? "the scale" : "a code"), ff.empty() ? 0.0 : ff[0].distance);
    }
    // A step with a last-bit flip in layer 1 and a far one in layer 2, which follows from it: the step is judged by layer 1.
    void first_flip_selftest() {
        const std::vector<float> scores = {8, 7, 6, 5, 4, 3, 2, 1}, quiet((size_t) kQ8Block, 0.5f);
        std::vector<float> edge((size_t) kQ8Block, 0.0f), edge_up((size_t) kQ8Block, 0.0f);
        edge[0] = edge_amax();
        edge_up[0] = std::nextafterf(edge[0], INFINITY);
        Scores a, b;
        a.of = b.of = {{scores, scores, scores}};
        a.logits = b.logits = {{1.0f}};
        a.in = {{quiet, edge, std::vector<float>((size_t) kQ8Block, 1.0f)}};
        b.in = {{quiet, edge_up, std::vector<float>((size_t) kQ8Block, 2.0f)}};
        a.hid = b.hid = {{quiet, quiet, quiet}};
        const Step k = step_of(a, b, 0);
        CHECK_MSG(k.kind == kFlipBytes && k.layer == 1 && k.flips.size() == 1 && k.flips[0].distance < kFlipDistance, "two layers flip: the step is judged by layer %zu, not by the first", k.layer);
        a.hid = {{edge, quiet, quiet}};   // the hidden rows of layer 0 flip: they come before the input of layer 1
        b.hid = {{edge_up, quiet, quiet}};
        const Step h = step_of(a, b, 0);
        CHECK_MSG(h.kind == kFlipBytes && h.layer == 0 && h.flips.size() == 1, "the hidden rows of layer 0 flip: the step is judged by layer %zu", h.layer);
    }
    // The quantizer's own arithmetic on the host, without a device, under both rules the engine has.
    void q8_flips_selftest() {
        for (const uint32_t rule : {VulkanDevice::kQ8RuleRatio, VulkanDevice::kQ8RuleReciprocal}) q8_flips_selftest_rule(rule);
        first_flip_selftest();
        std::printf("the quantizer's own arithmetic on the host: the same bytes, a scale on an fp16 edge, a value on a .5 edge and two inputs far apart, under both rules\n");
    }

    // every way to read the same tokens leaves the same bytes: token by token, chunks, a verify window; every expert on the card and half of them on the host
    void fp16_groupings() {
        for (const int card : {E, E / 2})
            for (const int n : {17, 129}) {
                q4::VulkanOptions o = with_kernel(backend::ExpertKernel::Fp16, card);
                o.max_cells = 160;
                const Snapshot ref = prefill_snapshot(path, o, 1, n);
                CHECK_MSG(ref.ok, "token by token (n %d): %s", n, ref.why.c_str());
                for (const int chunk : {5, 16, 128}) {
                    const Snapshot got = prefill_snapshot(path, o, chunk, n);
                    CHECK_MSG(got.ok && got.logits == ref.logits && got.running == ref.running && got.cells == ref.cells, "chunk %d, n %d, card slots %d: not the bytes of token by token: %s", chunk, n, card, got.why.c_str());
                }
                std::printf("fp16, n=%d, card slots %d: chunks of 5, 16 and 128 equal token by token (logits, running state, cells)\n", n, card);
            }
        q4::VulkanOptions o = with_kernel(backend::ExpertKernel::Fp16);
        o.max_cells = 64;
        const Snapshot window = window_snapshot(path, o, 16, 21, 8), steps = prefill_snapshot(path, o, 1, 29);
        CHECK_MSG(window.ok && steps.ok && window.running == steps.running && window.cells == steps.cells && window.logits.size() == 8 * steps.logits.size() &&
                      std::memcmp(window.logits.data() + 7 * steps.logits.size(), steps.logits.data(), steps.logits.size() * 4) == 0, "a verify window of 8: not the bytes of token by token: %s %s", window.why.c_str(), steps.why.c_str());
    }

    // the f16 activations go with the plain kernel only; a pack with a matrix scale that is not finite is not started (this breaks the pack: last)
    void fp16_refusals() {
        q4::VulkanOptions f16_act = with_kernel(backend::ExpertKernel::Fp16);
        f16_act.expert_act_f16 = true;
        const Trace refused = run_model(path, f16_act);
        CHECK_MSG(!refused.ok && has(refused.why, "coded experts") && has(refused.why, "act_f16"), "fp16 with f16 activations: %s", refused.ok ? "it ran" : refused.why.c_str());
        f16_act.expert_kernel = backend::ExpertKernel::Auto;
        const Trace fallback = run_model(path, f16_act);
        CHECK_MSG(fallback.ok && !has(fallback.ran, "moe_experts_mma"), "auto with f16 activations: %s %s", fallback.why.c_str(), fallback.ran.c_str());
        off::Pack pack;
        std::string err;
        CHECK_MSG(off::read_pack(path, modelpack::kProfile, pack, err), "the pack on disk: %s", err.c_str());
        const off::PackSection* sec = pack.section("experts");   // the down scale of layer 2's expert 5 becomes infinity in the file
        std::fstream file(sec->span.path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp((std::streamoff) (sec->span.offset + pack.experts.blob_offset(2, 5) + pack.experts.blob_size(2, 5) - 8));
        const float inf = INFINITY;
        file.write((const char*) &inf, sizeof inf);
        file.close();
        CHECK(file.good());
        const Trace broken = run_model(path, with_kernel(backend::ExpertKernel::Fp16));
        CHECK_MSG(!broken.ok && has(broken.why, "layer 2 expert 5") && has(broken.why, "not finite") && broken.logits.empty(), "a scale of infinity: %s", broken.ok ? "it ran" : broken.why.c_str());
    }
};

}  // namespace

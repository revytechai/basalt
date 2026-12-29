// tests/offload/model_vulkan_common.hpp - what the model adapter's Vulkan test (model_vulkan_test.cpp) shares between its sections: the tolerances, the traces a run
// of the adapter leaves (run_model, run_prompt, the snapshots), the reference's expert pool and the comparison helpers. Moved out of model_vulkan_test.cpp with no change to a
// function; it is included by that one file.
#pragma once

#include "rounding_tie.hpp"
#include "basalt/backend/rope_table.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/rope_scaling.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include "basalt/offload/host_experts.hpp"
#include "basalt/platform/clock.hpp"
#include "model_pack.hpp"
#include "nvfp4_blobs.hpp"
#include "profile_table.hpp"
#include "ref_experts.hpp"
#include "speed_bench.hpp"
#include "stq_blobs.hpp"
#include "trace_compare.hpp"

#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace off = basalt::offload;
namespace q4 = basalt::models::qwen4a3b;
namespace backend = basalt::backend;
using namespace tiny;

namespace {

constexpr double kLogitTol = 1e-4;
constexpr double kStackTol = 1e-4;
// STQ experts, run against run (the experts on the card against the host's): the card's chain and the CPU's differ by the rounding of the SwiGLU's exponential, ~1e-6 of a step's logits,
// and a router near-tie can take the other expert on such a difference: one step of fourteen showed 7.7e-4 (every other step 1e-5 or less). So a step is quiet within kQuietStep, at most one
// step may not be, and the run's worst is bounded by kLogitTolStqRuns (a wrong expert, as the falsifiers show, moves the logits by 0.1 and more).
constexpr double kLogitTolStqRuns = 2e-3;
constexpr double kQuietStep = 2e-5;
constexpr double kOpTierTolStq = 3e-4;   // the per-op dump's tier agreement with STQ experts, ten times the first op that differs (3.1e-5); the worst op is printed
constexpr double kFalsifierFactor = 20;
constexpr int kPrompt = 4, kGenerate = 10, kSteps = kPrompt + kGenerate, kOpsStep = 5;
constexpr int kPromptIds[kPrompt] = {17, 201, 33, 5};
bool g_stq = false;   // argument "stq": the pack's experts are STQ-Trellis blobs, a rate each (layout v8 per-expert types), not NVFP4


struct Trace {
    bool ok = true;
    std::string why;
    std::vector<int> tokens;
    std::vector<std::vector<float>> logits, head_in, ple_rows;
    std::vector<std::vector<std::vector<float>>> expert_in, stacks;   // [step][layer]
    std::vector<q4::TracedOp> ops;                                    // every op's output at step kOpsStep
    off::HandoffReport report;
    off::RingCounters ring;
    q4::MemoryReport memory;
    std::string startup;
    q4::StepTimes times;   // the host's time in the steps, by phase
    std::string ran;       // VulkanDevice::kernels_ran
};

// `forced`: the tokens to feed (a step's own greedy pick is then not what the next step reads), so two runs whose answers differ still read the same tokens and their per-op dumps line up
// `proven`: a table of proven kernel forms the device takes as its own for this run (the device's real table names none yet); `forced`: see above
struct ProvenTable { const VulkanDevice::ProvenForm* rows = nullptr; size_t n = 0; bool device_own = false; };   // no rows: the plain forms (open_or_skip), or the device's own defaults
Trace run_model(const std::string& path, const q4::VulkanOptions& opt, const std::vector<int>* forced = nullptr, ProvenTable proven = {}) {
    Trace tr;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    if (proven.rows != nullptr || proven.device_own) dev.set_proven_forms_for_test(proven.rows, proven.n);
    {
        q4::VulkanModel model;
        if (!model.open(dev, modelpack::kProfile, path, opt, tr.why)) { tr.ok = false; return tr; }
        tr.memory = model.memory();
        tr.startup = model.startup();
        int token = kPromptIds[0];
        for (int step = 0; step < kSteps && tr.ok; ++step) {
            if (step < kPrompt) token = kPromptIds[step];
            tr.tokens.push_back(token);
            std::vector<float> lg;
            int greedy = 0;
            q4::StepTrace st;
            st.want_ops = step == kOpsStep;
            if (!model.step(token, &lg, greedy, tr.why, &st)) { tr.ok = false; break; }
            tr.logits.push_back(lg);
            tr.head_in.push_back(st.head_input);
            tr.ple_rows.push_back(st.ple_rows);
            tr.expert_in.push_back(st.expert_input);
            tr.stacks.push_back(st.stacks);
            if (step == kOpsStep) tr.ops = st.ops;
            if (step >= kPrompt - 1) token = forced != nullptr && (size_t) step + 1 < forced->size() ? (*forced)[(size_t) step + 1] : greedy;
        }
        tr.report = model.handoff_report();
        tr.ring = model.ring_counters();
        tr.times = model.step_times();
        tr.ran = dev.kernels_ran();
    }
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return tr;
}

// the host's time by phase over kSteps decode steps WITHOUT a trace (a trace downloads the stack of every layer, which submits and waits each time): the first kPrompt steps are the prompt
q4::StepTimes untraced_times(const std::string& path, const q4::VulkanOptions& opt, std::vector<float>* last_logits = nullptr) {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    q4::VulkanModel model;
    std::string why;
    if (!model.open(dev, modelpack::kProfile, path, opt, why)) { std::printf("FAIL: untraced run: %s\n", why.c_str()); ++g_fail; return {}; }
    int token = kPromptIds[0];
    std::vector<float> lg;
    q4::StepTimes warm;   // the first steps build the pipelines (lavapipe compiles each shader on first use): not counted
    for (int step = 0; step < kSteps; ++step) {
        if (step < kPrompt) token = kPromptIds[step];
        int greedy = 0;
        if (!model.step(token, step == kSteps - 1 ? &lg : nullptr, greedy, why, nullptr)) { std::printf("FAIL: untraced step %d: %s\n", step, why.c_str()); ++g_fail; break; }
        if (step >= kPrompt - 1) token = greedy;
        if (step == kPrompt) warm = model.step_times();
    }
    if (last_logits != nullptr) *last_logits = lg;
    q4::StepTimes t = model.step_times();
    t.steps -= warm.steps;
    t.ple_ms -= warm.ple_ms; t.upload_ms -= warm.upload_ms; t.layers_ms -= warm.layers_ms; t.head_ms -= warm.head_ms; t.wait_ms -= warm.wait_ms; t.total_ms -= warm.total_ms; t.lead_ms -= warm.lead_ms;
    return t;
}

// the timed protocol of `model_run --speed` over the adapter itself: a warm-up, three timed runs of the prompt and the generated tokens, each from a reset sequence
// one decode step of the adapter between the device's profile_begin and profile_end (what `model_run --profile` does): its samples, counters and the table made of them
struct Profiled {
    bool ok = false;
    VulkanDevice::ProfReport rep;
    profiletab::Table table;
    double wall_ms = 0;
};
Profiled profile_one_step(const std::string& path, const q4::VulkanOptions& opt, std::string& why, ProvenTable proven = {}) {
    Profiled p;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (proven.rows != nullptr || proven.device_own) dev.set_proven_forms_for_test(proven.rows, proven.n);
    q4::VulkanModel model;
    if (!model.open(dev, modelpack::kProfile, path, opt, why)) return p;
    int pick = 0;
    for (int i = 0; i < kPrompt; ++i)
        if (!model.step(kPromptIds[i], nullptr, pick, why)) return p;
    Outcome o = dev.profile_begin(512);   // the tiny model's step makes ~225 commands; a software driver pays for the pool's size on every submit
    if (!o.ok) { why = o.why; return p; }
    const auto t0 = std::chrono::steady_clock::now();
    const bool stepped = model.step(pick, nullptr, pick, why);
    p.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    o = dev.profile_end(p.rep);
    if (!stepped) return p;
    if (!o.ok) { why = o.why; return p; }
    profiletab::Counters c;
    c.submits = p.rep.submits;
    c.dispatches = p.rep.dispatches;
    c.copies = p.rep.copies;
    c.fence_waits = p.rep.fence_waits;
    c.sem_waits = p.rep.sem_waits;
    c.readbacks = p.rep.readbacks;
    c.host_dispatch_ms = p.rep.host_dispatch_ms;
    c.host_submit_ms = p.rep.host_submit_ms;
    c.host_wait_ms = p.rep.host_wait_ms;
    c.host_readback_ms = p.rep.host_readback_ms;
    c.gpu_gap_ms = p.rep.gpu_gap_ms;
    std::vector<profiletab::Sample> s;
    for (const auto& x : p.rep.samples) s.push_back({x.label, x.gpu_ns});
    p.table = profiletab::make_table(s, c, p.wall_ms, 1);
    p.ok = true;
    return p;
}

/// What the start's line says is what runs: a step of the device's own defaults takes no more commands than one with fusion alone, which takes fewer than the plain step.
inline void defaults_run_what_they_say(const std::string& path, const q4::VulkanOptions& plain) {
    q4::VulkanOptions fused = plain;
    fused.fusion = true;
    std::string w0, w1, w2;
    const Profiled p = profile_one_step(path, plain, w0), f = profile_one_step(path, fused, w1), own = profile_one_step(path, plain, w2, {nullptr, 0, true});
    const uint64_t most = f.rep.dispatches + 1;   // + 1: the argmax in two stages
    CHECK_MSG(p.ok && f.ok && own.ok && f.rep.dispatches < p.rep.dispatches && own.rep.dispatches <= most, "dispatches a step: plain %llu, fused %llu, the device's own defaults %llu %s%s%s",
              (unsigned long long) p.rep.dispatches, (unsigned long long) f.rep.dispatches, (unsigned long long) own.rep.dispatches, w0.c_str(), w1.c_str(), w2.c_str());
}

// what the timed protocol (speed::run) takes of the adapter: one step, a reset of the sequence, and a clock
template <class Model>
auto speed_step(Model& model) {
    return [&model](int token, int& pick, std::string& w) { return model.step(token, nullptr, pick, w); };
}
template <class Model>
auto speed_reset(Model& model) {
    return [&model](std::string& w) { return model.reset(w); };
}
inline auto speed_clock() {
    return [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
}

speed::Result run_speed(const std::string& path, const q4::VulkanOptions& opt, std::string& why) {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    speed::Result r;
    q4::VulkanModel model;
    if (!model.open(dev, modelpack::kProfile, path, opt, why)) return r;
    speed::Params p;
    p.prompt_len = kPrompt;
    p.gen = kGenerate;
    p.runs = 3;
    p.warmup = 2;
    r = speed::run(std::vector<int>(kPromptIds, kPromptIds + kPrompt), p, speed_step(model), speed_reset(model), speed_clock());
    why = r.why;
    return r;
}

// the engine's CPU expert pool over the device's own normed rows, every expert of every layer in RAM: the routed rows of the reference
struct RefExperts : RefExpertsBase {
    RefExperts(const Weights& w, const cpu::NativeFmt&) {   // the blobs say their own sizes
        open_or_skip(env);
        off::HostExpertsSpec hs;
        hs.fmt = g_stq ? ExpertFormat::Stq : ExpertFormat::Nvfp4;
        hs.n_expert = E;
        hs.expert_types = w.expert_types;
        hs.n_embd = N;
        hs.n_ff = FF;
        hs.rows_max = 1;
        hs.workers = 2;
        open_all_in_ram(LAYERS, E, [&](int l, int x) { return w.layer[(size_t) l].blobs[(size_t) x].size(); }, [&](int l, int x) -> const std::vector<uint8_t>& { return w.layer[(size_t) l].blobs[(size_t) x]; }, hs);
    }
};

// at how many steps the logits of the run differ, in any bit, from the reference run's
inline int differing_steps(const Trace& t, const Trace& ref) {
    int differ = 0;
    for (size_t i = 0; i < t.logits.size(); ++i)
        if (std::memcmp(t.logits[i].data(), ref.logits[i].data(), t.logits[i].size() * 4) != 0) ++differ;
    return differ;
}

// one op's worst difference between two dumps over its largest value
inline double op_ratio(const basalt::models::qwen4a3b::TracedOp& x, const basalt::models::qwen4a3b::TracedOp& y) {
    double mx = 1e-30, worst = 0;
    for (float v : x.values) mx = std::max(mx, (double) std::fabs(v));
    for (size_t k = 0; k < x.values.size(); ++k) worst = std::max(worst, std::fabs((double) x.values[k] - (double) y.values[k]));
    return worst / mx;
}

struct Result {
    double worst_logit = 0, worst_stack = 0, min_margin = 1e30;
    int argmax_wrong = 0;
};

Result reference_run(const Weights& w, const std::vector<float>& rope, RefExperts& ex, const Trace& dev, bool kv_int8 = false) {
    Result r;
    RefModel m(w, rope);
    m.kv_int8 = kv_int8;
    int step = 0;
    m.experts = experts_on_device_rows(ex, step, dev.expert_in);
    for (step = 0; step < kSteps; ++step) {
        const std::vector<double> lg = forward_ref(m, dev.tokens[(size_t) step], step, dev.ple_rows[(size_t) step], nullptr, &dev.head_in[(size_t) step]);
        r.worst_logit = std::max(r.worst_logit, rel_err(dev.logits[(size_t) step], lg));
        for (int l = 0; l < LAYERS; ++l) r.worst_stack = std::max(r.worst_stack, rel_err(dev.stacks[(size_t) step][(size_t) l], m.after_layer[(size_t) l]));
        int best = 0;
        r.min_margin = std::min(r.min_margin, greedy_margin(lg, best));
        if (step >= kPrompt - 1 && step + 1 < kSteps && dev.tokens[(size_t) step + 1] != best) ++r.argmax_wrong;
    }
    return r;
}

double logits_distance(const Trace& a, const Trace& b) {
    double d = 0;
    for (size_t i = 0; i < std::min(a.logits.size(), b.logits.size()); ++i) d = std::max(d, rel_err(a.logits[i], std::vector<double>(b.logits[i].begin(), b.logits[i].end())));
    return d;
}

// each step's logits against another run's, to kLogitTol; from the step on where the two part at a rounding tie, to the tie's limit (rounding_tie.hpp)
void check_up_to_a_tie(const Trace& t, const Trace& against) {
    const size_t first = tie::first_tie(against.expert_in, t.expert_in), steps = std::min(t.logits.size(), against.logits.size());
    if (first < steps) std::printf("  an input of the experts sits on the edge of two codes in step %zu, and the runs take one each: from there the logits are held to %.0e\n", first, tie::kAfterTie);
    for (size_t i = 0; i < steps; ++i) {
        const double at = rel_err(t.logits[i], std::vector<double>(against.logits[i].begin(), against.logits[i].end()));
        CHECK_MSG(at <= tie::limit(i, first, kLogitTol), "step %zu: logits differ by %.3g", i, at);
    }
}

// the teacher-forced trace (model_run --trace-out / --teacher): the prompt but its last token without logits, then `steps` steps, the reference's tokens fed when `forced` is given
bool trace_run(const std::string& path, const q4::VulkanOptions& opt, int steps, const std::vector<int32_t>* forced, tracecmp::Trace& out, std::string& why) {
    Env e;
    open_or_skip(e);
    q4::VulkanModel model;
    if (!model.open(*e.dev, modelpack::kProfile, path, opt, why)) return false;
    const auto one = [&](int token, std::vector<float>* logits, int& pick, std::string& err) { return model.step(token, logits, pick, err); };
    const std::vector<int> prompt(kPromptIds, kPromptIds + kPrompt);
    return tracecmp::record(one, prompt, steps, (int64_t) model.vocab(), forced, out, why);
}

// ---- batched prefill: the same prompt fed one token a step and in chunks of `chunk` rows through step_batch; every prompt row's logits and per-layer stack, then `gen` greedy decode steps
struct PromptRun {
    bool ok = true;
    std::string why;
    std::vector<std::vector<float>> logits;                       // [row]
    std::vector<std::vector<std::vector<float>>> stacks, expert_in;   // [row][layer]
    std::vector<int> picks;                                       // the device's pick after each prompt row
    std::vector<int> next;                                        // the generated tokens after the prompt
    std::vector<std::vector<float>> next_logits;                  // the logits of each decode step
    int batched_rows = 0;                                         // rows that went through step_batch
};

PromptRun run_prompt(const std::string& path, const q4::VulkanOptions& opt, const std::vector<int32_t>& prompt, int chunk, int gen) {
    PromptRun r;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    {
        q4::VulkanOptions o = opt;
        o.prefill_chunk = std::max(1, chunk);
        q4::VulkanModel model;
        if (!model.open(dev, modelpack::kProfile, path, o, r.why)) { r.ok = false; return r; }
        const int n = (int) prompt.size();
        int greedy = 0;
        for (int at = 0; at < n && r.ok;) {
            const int T = std::min(std::max(1, chunk), n - at);
            if (T == 1) {
                std::vector<float> lg;
                q4::StepTrace st;
                if (!model.step(prompt[(size_t) at], &lg, greedy, r.why, &st)) { r.ok = false; break; }
                r.logits.push_back(lg);
                r.stacks.push_back(st.stacks);
                r.expert_in.push_back(st.expert_input);
                r.picks.push_back(greedy);
            } else {
                std::vector<float> lg;
                std::vector<int> pick;
                q4::StepTrace st;
                if (!model.step_batch(prompt.data() + at, T, q4::HeadRows::All, &lg, &pick, r.why, &st)) { r.ok = false; break; }
                const size_t V = (size_t) model.vocab();
                for (int t = 0; t < T; ++t) {
                    r.logits.emplace_back(lg.begin() + (long) (t * V), lg.begin() + (long) ((t + 1) * V));
                    r.picks.push_back(pick[(size_t) t]);
                    std::vector<std::vector<float>> sk, ei;
                    for (const std::vector<float>& s : st.stacks) sk.emplace_back(s.begin() + (long) (t * D), s.begin() + (long) ((t + 1) * D));
                    for (const std::vector<float>& s : st.expert_input) ei.emplace_back(s.begin() + (long) (t * N), s.begin() + (long) ((t + 1) * N));
                    r.stacks.push_back(sk);
                    r.expert_in.push_back(ei);
                }
                greedy = pick[(size_t) T - 1];
                r.batched_rows += T;
            }
            at += T;
        }
        int token = greedy;
        for (int g = 0; g < gen && r.ok; ++g) {
            std::vector<float> lg;
            int pick = 0;
            if (!model.step(token, &lg, pick, r.why)) { r.ok = false; break; }
            r.next.push_back(token);
            r.next_logits.push_back(lg);
            token = pick;
        }
    }
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return r;
}

size_t differing_values(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], 4) != 0) ++n;
    return n;
}

double worst_rel(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    double scale = 1e-30, worst = 0;
    for (float v : b) scale = std::max(scale, (double) std::fabs(v));
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs((double) a[i] - (double) b[i]) / scale);
    return worst;
}

// ---- the prompt in chunks of more rows (mode `chunks`): what a prompt leaves behind, to be compared byte for byte with the token-by-token prompt's
struct Snapshot {
    bool ok = true;
    std::string why;
    std::vector<float> logits;
    std::vector<int> picks;                     // the verify window's pick of every row (window_snapshot)
    int greedy = -1;                            // the prompt's last row's pick (prefill_snapshot)
    std::vector<uint8_t> running;               // the running state: the delta-net layers' state and the n-gram block's history
    std::vector<std::vector<uint8_t>> cells;    // [layer * 5 + part]: K, V, their scales, the pooled keys of every attention layer
    std::string ran;                            // VulkanDevice::kernels_ran: the shaders that ran, to see which forms the run took
    std::string startup;                        // the model's startup line: the plan the device took ("kernels: ...")
};

// says where two snapshots part first, part by part, with the values: the bytes of a part are read as f32
void say_first_difference(const char* part, const void* got, size_t got_bytes, const void* ref, size_t ref_bytes) {
    if (got_bytes != ref_bytes) { std::printf("  %s: %zu bytes against %zu\n", part, got_bytes, ref_bytes); return; }
    size_t first = 0, values = 0;
    for (size_t i = 0; i + 4 <= ref_bytes; i += 4)
        if (std::memcmp((const char*) got + i, (const char*) ref + i, 4) != 0 && values++ == 0) first = i;
    if (values == 0) return;
    float g, r;
    std::memcpy(&g, (const char*) got + first, 4);
    std::memcpy(&r, (const char*) ref + first, 4);
    std::printf("  %s: %zu of %zu values differ, the first at %zu: %.9g against %.9g\n", part, values, ref_bytes / 4, first / 4, (double) g, (double) r);
}
void say_first_difference(const Snapshot& got, const Snapshot& ref) {
    say_first_difference("the last logits", got.logits.data(), got.logits.size() * 4, ref.logits.data(), ref.logits.size() * 4);
    say_first_difference("the running state", got.running.data(), got.running.size(), ref.running.data(), ref.running.size());
    for (size_t p = 0; p < std::min(got.cells.size(), ref.cells.size()); ++p)
        say_first_difference(("cells, layer * 5 + part = " + std::to_string(p)).c_str(), got.cells[p].data(), got.cells[p].size(), ref.cells[p].data(), ref.cells[p].size());
}

// the running state and the attention layers' cells of a model that has read `n` tokens
void read_state(q4::VulkanModel& model, int n, Snapshot& s) {
    s.running.resize((size_t) model.running_bytes());
    if (!model.save_running(s.running.data(), s.running.size(), s.why)) { s.ok = false; return; }
    using Part = backend::OpModel::CellPart;
    const std::vector<backend::OpModel::CellLayer> layers = model.cell_layers();
    for (size_t l = 0; l < layers.size() && s.ok; ++l) {
        const backend::OpModel::CellLayer& L = layers[l];
        const uint64_t pages = (uint64_t) (n + L.page - 1) / (uint64_t) L.page;
        const uint64_t sizes[5] = {pages * L.page_bytes, pages * L.page_bytes, pages * L.scale_page_bytes, pages * L.scale_page_bytes, (uint64_t) (n / std::max(L.index_block, 1) + 1) * (uint64_t) L.index_dim * 4};
        for (int part = 0; part < 5; ++part) {
            std::vector<uint8_t> bytes((size_t) sizes[part]);
            if (sizes[part] != 0 && !model.read_cells((int) l, (Part) part, 0, bytes.data(), sizes[part], s.why)) { s.ok = false; break; }
            s.cells.push_back(std::move(bytes));
        }
    }
}

// whether one of the program's arguments is `word`
[[maybe_unused]] bool has_arg(int argc, char** argv, const char* word) {
    return std::any_of(argv + 1, argv + argc, [word](const char* a) { return std::string(a) == word; });
}

Snapshot prefill_snapshot(const std::string& path, q4::VulkanOptions opt, int chunk, int n) {
    Snapshot s;
    opt.prefill_chunk = chunk;
    Env e;
    open_or_skip(e);
    q4::VulkanModel model;
    if (!model.open(*e.dev, modelpack::kProfile, path, opt, s.why)) { s.ok = false; return s; }
    std::vector<int32_t> tokens((size_t) n);
    for (int i = 0; i < n; ++i) tokens[(size_t) i] = (i * 37 + 11) % VOCAB;
    int greedy = 0;
    if (!model.prefill(tokens.data(), n, &s.logits, greedy, s.why)) { s.ok = false; return s; }
    s.greedy = greedy;   // the prompt's last row's pick: the dense form's against the plain form's
    read_state(model, n, s);
    s.ran = e.dev->kernels_ran();
    s.startup = model.startup();
    // the dense products (KernelChoices::dense_matrix) are one a format: where they ran at all, the BF16 module is among the shaders that ran
    const bool dense_ran = s.ran.find("dense_matrix_i8") != std::string::npos || s.ran.find("dense_matrix_fp8") != std::string::npos;
    CHECK_MSG(!dense_ran || s.ran.find("dense_matrix_bf16") != std::string::npos, "the dense products ran without the BF16 ones:\n%s", s.ran.c_str());
    if (dense_ran) std::printf("the dense products that ran: %s%s", s.startup.c_str(), s.ran.c_str());
    return s;
}

// a prompt of `n` tokens in chunks, then a verify window of `window` more tokens through step_batch with the head on every row: the window's logits and picks, and the state after it
Snapshot window_snapshot(const std::string& path, q4::VulkanOptions opt, int chunk, int n, int window) {
    Snapshot s;
    opt.prefill_chunk = chunk;
    Env e;
    open_or_skip(e);
    q4::VulkanModel model;
    if (!model.open(*e.dev, modelpack::kProfile, path, opt, s.why)) { s.ok = false; return s; }
    std::vector<int32_t> tokens((size_t) (n + window));
    for (int i = 0; i < n + window; ++i) tokens[(size_t) i] = (i * 37 + 11) % VOCAB;
    int greedy = 0;
    std::vector<float> last;
    if (!model.prefill(tokens.data(), n, &last, greedy, s.why)) { s.ok = false; return s; }
    s.greedy = greedy;   // the prompt's last row's pick
    if (!model.step_batch(tokens.data() + n, window, q4::HeadRows::All, &s.logits, &s.picks, s.why, nullptr)) { s.ok = false; return s; }
    read_state(model, n + window, s);
    return s;
}

// ---- the two runs' logits and tokens, step by step: how many steps differ, the first one, and the worst
struct Same {
    int differ = 0, first_step = -1;
    double worst = 0;
    bool tokens_same = true;
};
Same compare_runs(const Trace& a, const Trace& b) {
    Same s;
    s.tokens_same = a.tokens == b.tokens;
    s.differ = (int) (std::max(a.logits.size(), b.logits.size()) - std::min(a.logits.size(), b.logits.size()));   // a step one of them has not
    const int absent = s.differ != 0 ? (int) std::min(a.logits.size(), b.logits.size()) : -1;
    for (size_t i = 0; i < std::min(a.logits.size(), b.logits.size()); ++i)
        if (a.logits[i].size() != b.logits[i].size() || differing_values(b.logits[i], a.logits[i]) != 0) {
            ++s.differ;
            if (s.first_step < 0) s.first_step = (int) i;
            s.worst = std::max(s.worst, worst_rel(b.logits[i], a.logits[i]));
        }
    if (s.first_step < 0) s.first_step = absent;
    return s;
}

// The negative control of the comparison above: a run whose one logit differs by a bit must be told from the first run, and two the same runs must not differ.
void check_determinism_control() {
    Trace first;
    first.logits.push_back({1.0f, 2.0f});
    first.tokens.push_back(7);
    const Same same = compare_runs(first, first);
    CHECK_MSG(same.differ == 0 && same.tokens_same, "the negative control: a run against itself differs");
    Trace one_bit = first;
    one_bit.logits[0][1] = std::nextafter(one_bit.logits[0][1], 3.0f);   // one bit changed
    const Same s = compare_runs(first, one_bit);
    CHECK_MSG(s.differ == 1 && s.first_step == 0 && s.worst > 0, "the negative control: a run with one changed bit was called the same");
    Trace no_row = first, narrow = first;
    no_row.logits.clear();
    narrow.logits[0].pop_back();
    CHECK_MSG(compare_runs(first, no_row).differ == 1 && compare_runs(first, no_row).first_step == 0 && compare_runs(first, narrow).differ == 1, "the negative control: a run with fewer logits was called the same");
    Trace other_token = first;
    other_token.tokens.push_back(8);
    CHECK_MSG(!compare_runs(first, other_token).tokens_same, "the negative control: a run with another token was called the same");
}

// The prompt's last row's pick: the dense form's against the plain form's.
bool same_pick(const Snapshot& a, const Snapshot& b) { return a.greedy == b.greedy; }

// The negative control of that comparison: a snapshot whose last row's pick differs must not pass it.
void check_pick_control() {
    Snapshot a;
    a.greedy = 5;
    Snapshot b = a;
    CHECK_MSG(same_pick(a, b), "the negative control: the same pick did not pass");
    b.greedy = 6;
    CHECK_MSG(!same_pick(a, b), "the negative control: a pick that differs passed");
}

}  // namespace
